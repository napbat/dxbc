use alloc::vec::Vec;

use miniz_oxide::deflate::compress_to_vec_zlib;

use super::{
    FSSM_MAGIC, InflateFailure, MAX_FSSM_LEN, NativeCode, NativeError, NativePart, NativeStageKind,
    XBCH_MAGIC, XDAT_MAGIC, XdatKind,
};

/// The zlib level of the test streams.
const LEVEL: u8 = 6;

/// The offset of the descriptor of the stage in the test payload.
const DESCRIPTOR_AT: u64 = 0x80;

/// The offset of the code of the stage in the test payload.
const CODE_AT: u64 = 0x100;

/// The machine code of the test stage: two words and `s_endpgm`.
const CODE: [u8; 12] = [1, 2, 3, 4, 5, 6, 7, 8, 0x00, 0x00, 0x81, 0xBF];

fn put32(out: &mut Vec<u8>, value: u32) {
    out.extend_from_slice(&value.to_le_bytes());
}

fn put64(out: &mut Vec<u8>, value: u64) {
    out.extend_from_slice(&value.to_le_bytes());
}

fn set64(out: &mut [u8], at: u64, value: u64) {
    let at = usize::try_from(at).expect("a small offset");
    out[at..at + 8].copy_from_slice(&value.to_le_bytes());
}

fn set32(out: &mut [u8], at: u64, value: u32) {
    let at = usize::try_from(at).expect("a small offset");
    out[at..at + 4].copy_from_slice(&value.to_le_bytes());
}

/// Build an `FSSM` blob with one compute stage.
fn fssm() -> Vec<u8> {
    let mut payload = alloc::vec![0xEF_u8; 0x100];
    for slot in (0..0x68).step_by(8) {
        payload[slot..slot + 8].copy_from_slice(&0xDEAD_BEEF_DEAD_BEEF_u64.to_le_bytes());
    }
    set64(&mut payload, 0x60, DESCRIPTOR_AT);
    payload[0x80..0x100].fill(0);
    set64(&mut payload, DESCRIPTOR_AT, CODE_AT);
    set64(&mut payload, DESCRIPTOR_AT + 8, CODE.len() as u64);
    set32(&mut payload, DESCRIPTOR_AT + 0x14, 1 << 5);
    set64(&mut payload, DESCRIPTOR_AT + 0x28, 0xC0);
    set32(&mut payload, DESCRIPTOR_AT + 0x38, 2);
    set32(&mut payload, DESCRIPTOR_AT + 0x4C, 4096);
    set32(&mut payload, DESCRIPTOR_AT + 0x50, (34 << 20) | 0x18);
    payload.extend_from_slice(&CODE);
    let mut blob = FSSM_MAGIC.to_vec();
    put32(&mut blob, 0x101);
    put64(&mut blob, payload.len() as u64);
    blob.extend_from_slice(&payload);
    blob
}

/// Build an `XBCH` block around `blob`, with `declared` as its inflated length.
fn xbch(blob: &[u8], declared: u64) -> Vec<u8> {
    let stream = compress_to_vec_zlib(blob, LEVEL);
    let mut block = XBCH_MAGIC.to_vec();
    put32(&mut block, 3);
    put64(&mut block, stream.len() as u64);
    put64(&mut block, declared);
    block.extend_from_slice(&stream);
    block
}

/// Build a `DXIL` chunk with an `XDAT` table of a fingerprint, `block` and a
/// stub program, and the bitcode `NOBC`.
fn chunk(block: &[u8]) -> Vec<u8> {
    let fingerprint = [0xAB_u8; 16];
    let mut stub = Vec::new();
    put32(&mut stub, (5 << 16) | 0x66);
    put32(&mut stub, 7);
    stub.extend_from_slice(b"DXIL");
    put32(&mut stub, 0x106);
    put32(&mut stub, 16);
    put32(&mut stub, 4);
    stub.extend_from_slice(b"NOBC");
    let data_at = 0x24 + 3 * 12;
    let parts: [(u32, &[u8]); 3] = [(0x12, &fingerprint), (0x0D, block), (7, &stub)];
    let mut table = XDAT_MAGIC.to_vec();
    put32(&mut table, 3);
    put32(&mut table, 0x24);
    let mut data = Vec::new();
    for (kind, bytes) in parts {
        put32(&mut table, kind);
        put32(
            &mut table,
            u32::try_from(data_at + data.len()).expect("small"),
        );
        put32(&mut table, u32::try_from(bytes.len()).expect("small"));
        data.extend_from_slice(bytes);
        while data.len() % 4 != 0 {
            data.push(0);
        }
    }
    let bitcode_at = data_at + data.len();
    let mut out = Vec::new();
    put32(&mut out, (5 << 16) | 0x66);
    put32(
        &mut out,
        u32::try_from((bitcode_at + 4) / 4).expect("small"),
    );
    out.extend_from_slice(b"DXIL");
    put32(&mut out, 0x106);
    put32(&mut out, u32::try_from(bitcode_at - 8).expect("small"));
    put32(&mut out, 4);
    out.extend_from_slice(&table);
    out.extend_from_slice(&data);
    out.extend_from_slice(b"NOBC");
    out
}

#[test]
fn a_dxil_chunk_with_an_xdat_table_gives_its_entries_and_its_inflated_program() {
    let blob = fssm();
    let bytes = chunk(&xbch(&blob, blob.len() as u64));

    let native = NativeCode::parse(&bytes)
        .expect("the table reads")
        .expect("the chunk holds a table");

    let kinds: Vec<_> = native
        .entries()
        .iter()
        .map(super::XdatEntry::kind)
        .collect();
    assert_eq!(
        kinds,
        [
            XdatKind::Fingerprint,
            XdatKind::NativeProgram,
            XdatKind::Stub
        ]
    );
    assert_eq!(&bytes[native.entries()[0].range()], &[0xAB; 16]);
    let [program] = native.programs() else {
        panic!("the table lists one program");
    };
    assert_eq!(program.entry(), 1);
    assert_eq!(program.packed_version(), 3);
    assert_eq!(program.version(), 0x101);
    assert_eq!(program.bytes(), blob.as_slice());
    let [stage] = program.stages() else {
        panic!("the program holds one stage");
    };
    assert_eq!(stage.kind(), NativeStageKind::Compute);
    assert_eq!(&program.bytes()[stage.code()], &CODE);
    assert!(stage.wave32());
    assert_eq!(stage.root_layout(), (0xC0, 2));
    assert_eq!(stage.lds_bytes(), 4096);
    assert_eq!((stage.vgpr_field(), stage.sgpr_field()), (24, 34));
}

#[test]
fn a_dxil_chunk_without_an_xdat_table_holds_no_native_code() {
    let mut bytes = chunk(&xbch(&fssm(), 0));
    bytes[0x18..0x1C].copy_from_slice(b"BC\xC0\xDE");

    assert_eq!(NativeCode::parse(&bytes), Ok(None));
}

#[test]
fn a_malformed_native_part_fails_with_the_error_of_its_defect() {
    let blob = fssm();
    let len = blob.len() as u64;
    let mut bad_magic = blob.clone();
    bad_magic[0] = b'X';
    let mut bad_code = blob.clone();
    set64(&mut bad_code, 0x10 + DESCRIPTOR_AT + 8, 0x1_0000);
    let rows: [(&str, Vec<u8>, NativeError); 5] = [
        (
            "declared above the limit",
            chunk(&xbch(&blob, MAX_FSSM_LEN as u64 + 1)),
            NativeError::InflatedLen {
                entry: 1,
                declared: MAX_FSSM_LEN as u64 + 1,
            },
        ),
        (
            "declared shorter than the stream",
            chunk(&xbch(&blob, len - 1)),
            NativeError::Inflate {
                entry: 1,
                failure: InflateFailure::Longer,
            },
        ),
        (
            "FSSM magic",
            chunk(&xbch(&bad_magic, len)),
            NativeError::Magic {
                part: NativePart::Blob(1),
                found: *b"XSSM",
            },
        ),
        (
            "code past the blob",
            chunk(&xbch(&bad_code, len)),
            NativeError::Bounds {
                part: NativePart::Stage(1, NativeStageKind::Compute),
                offset: CODE_AT,
                len: 0x1_0000,
                available: usize::try_from(len).expect("small") - 0x10,
            },
        ),
        (
            "entry past the chunk",
            {
                let mut bytes = chunk(&xbch(&blob, len));
                set32(&mut bytes, 0x24 + 12 + 8, 0x10_0000);
                bytes
            },
            NativeError::Bounds {
                part: NativePart::Entry(1),
                offset: 0x58,
                len: 0x10_0000,
                available: chunk(&xbch(&blob, len)).len(),
            },
        ),
    ];
    for (name, bytes, expected) in rows {
        let error = NativeCode::parse(&bytes).expect_err(name);

        assert_eq!(error, expected, "{name}");
    }
}
