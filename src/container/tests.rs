use alloc::format;
use alloc::vec::Vec;

use super::{Container, ContainerVersion, encode, encode_with_header, scan};
use crate::chunk::WritableChunk;
use crate::error::ContainerError;

/// Return a writable chunk of the code `fourcc` and the payload `data`.
fn chunk(fourcc: [u8; 4], data: &[u8]) -> WritableChunk {
    WritableChunk {
        fourcc,
        data: data.to_vec(),
    }
}

/// A container gives back each chunk with its code and its exact payload,
/// and a write of the parsed chunks with its header gives its bytes again.
#[test]
fn a_container_gives_its_chunks_and_writes_back_byte_for_byte() {
    let chunks = [
        chunk(*b"RDEF", &[1; 32]),
        chunk(*b"ISGN", &[2; 24]),
        chunk(*b"TEST", &(0..=127).collect::<Vec<u8>>()),
        chunk(*b"SHEX", &[]),
    ];
    let bytes = encode(&chunks).expect("the chunks are small");
    let container = Container::parse(&bytes).expect("the bytes are a container");
    assert_eq!(container.bytes, bytes.as_slice());
    assert!(container.checksum_matches());
    let parsed: Vec<WritableChunk> = container
        .chunks
        .iter()
        .map(|chunk| WritableChunk {
            fourcc: chunk.fourcc,
            data: chunk.data.to_vec(),
        })
        .collect();
    assert_eq!(parsed, chunks);
    let again = encode_with_header(&parsed, container.version, container.digest)
        .expect("the chunks are small");
    assert_eq!(again, bytes);
}

/// A layout places each payload after its 8-byte header, from the end of
/// the chunk table.
#[test]
fn a_layout_places_each_payload() {
    let bytes = encode(&[chunk(*b"SHDR", &[9; 12]), chunk(*b"PRIV", &[7; 4])])
        .expect("the chunks are small");
    let mut input = Vec::from([0xAA; 5]);
    input.extend_from_slice(&bytes);
    let container = scan(&input).next().expect("the input holds a container");
    let layout = container.layout();
    assert_eq!(layout.range(), 5..5 + bytes.len() as u64);
    assert_eq!(layout.header(), 5..5 + 0x28);
    let ranges: Vec<_> = layout.chunks.iter().map(super::ChunkRange::range).collect();
    assert_eq!(ranges, [5 + 0x30..5 + 0x3C, 5 + 0x44..5 + 0x48]);
    assert_eq!(layout.shader().map(super::ChunkRange::name), Some("SHDR"));
}

/// A scan finds containers back to back and after a false magic number in
/// other bytes.
#[test]
fn a_scan_finds_each_container_past_false_magic_numbers() {
    let first = encode(&[chunk(*b"SHEX", &[0; 8])]).expect("the chunk is small");
    let second = encode(&[chunk(*b"SHDR", &[1; 8])]).expect("the chunk is small");
    let mut input = first.clone();
    input.extend_from_slice(b"text with DXBC in it");
    input.extend_from_slice(&second);
    let codes: Vec<[u8; 4]> = scan(&input).map(|c| c.chunks[0].fourcc).collect();
    assert_eq!(codes, [*b"SHEX", *b"SHDR"]);
    for bytes in [&b""[..], b"not a container", b"DXBC"] {
        assert_eq!(scan(bytes).count(), 0, "{bytes:?}");
    }
}

/// Each defect of the header or the chunk table gives its error.
#[test]
fn a_defect_of_the_header_or_the_table_gives_its_error() {
    let valid = encode(&[chunk(*b"SHEX", &[0; 8])]).expect("the chunk is small");
    let set = |at: usize, value: u32| {
        let mut bytes = valid.clone();
        bytes[at..at + 4].copy_from_slice(&value.to_le_bytes());
        bytes
    };
    let rows: [(&str, Vec<u8>, ContainerError); 6] = [
        (
            "wrong magic",
            b"DXBX and more".to_vec(),
            ContainerError::Magic { found: *b"DXBX" },
        ),
        (
            "cut header",
            b"DXBC short".to_vec(),
            ContainerError::Truncated {
                field: "header",
                offset: 0,
                len: 0x20,
                available: 10,
            },
        ),
        (
            "major version 2",
            set(20, 2),
            ContainerError::Version { major: 2 },
        ),
        (
            "size past the input",
            set(24, 0x100),
            ContainerError::Truncated {
                field: "container",
                offset: 0,
                len: 0x100,
                available: valid.len(),
            },
        ),
        (
            "gap before the chunk",
            set(32, 0x28),
            ContainerError::Invalid {
                field: "chunk offset",
                rule: "each chunk must follow the one before it with no gap",
            },
        ),
        (
            "chunk past the container",
            set(40, 9),
            ContainerError::Truncated {
                field: "chunk payload",
                offset: 0x2C,
                len: 9,
                available: valid.len(),
            },
        ),
    ];
    for (name, bytes, expected) in rows {
        assert_eq!(Container::parse(&bytes), Err(expected), "{name}");
    }
}

/// A container states its offset, its size and its chunk count as text.
#[test]
fn a_container_displays_its_place_and_size() {
    let bytes = encode(&[chunk(*b"SHEX", &[0; 8])]).expect("the chunk is small");
    let container = Container::parse(&bytes).expect("the bytes are a container");
    assert_eq!(
        format!("{container}"),
        format!("DXBC at 0x0, {} bytes, 1 chunks", bytes.len())
    );
    assert_eq!(container.version, ContainerVersion::CURRENT);
}
