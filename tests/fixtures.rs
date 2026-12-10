//! The containers that `fxc` and `dxc` wrote (`tests/fixtures`): each one
//! parses, carries the checksum that the crate computes, parses each chunk
//! to typed data, and writes back byte for byte. No cut or changed copy of
//! them makes the reader panic.

use dxbc::{
    ChunkData, Container, Shader, ShaderStage, WritableChunk, checksum, encode_with_header, scan,
};

/// The fixtures, by name, with the profile of their Shader Model 4 or 5
/// program, or `None` for a Shader Model 6 container.
const FIXTURES: [(&str, &[u8], Option<&str>); 14] = [
    ("cs", include_bytes!("fixtures/cs.dxbc"), Some("cs_5_0")),
    ("ds", include_bytes!("fixtures/ds.dxbc"), Some("ds_5_0")),
    ("gs", include_bytes!("fixtures/gs.dxbc"), Some("gs_5_0")),
    ("hs", include_bytes!("fixtures/hs.dxbc"), Some("hs_5_0")),
    ("ps", include_bytes!("fixtures/ps.dxbc"), Some("ps_5_0")),
    (
        "ps_loop",
        include_bytes!("fixtures/ps_loop.dxbc"),
        Some("ps_5_0"),
    ),
    (
        "ps_sm4",
        include_bytes!("fixtures/ps_sm4.dxbc"),
        Some("ps_4_0"),
    ),
    (
        "ps_sm41",
        include_bytes!("fixtures/ps_sm41.dxbc"),
        Some("ps_4_1"),
    ),
    (
        "ps_sm51",
        include_bytes!("fixtures/ps_sm51.dxbc"),
        Some("ps_5_1"),
    ),
    ("vs", include_bytes!("fixtures/vs.dxbc"), Some("vs_5_0")),
    ("lib", include_bytes!("fixtures/lib.dxbc"), None),
    ("ps_sm6", include_bytes!("fixtures/ps_sm6.dxbc"), None),
    (
        "ps_sm6_debug",
        include_bytes!("fixtures/ps_sm6_debug.dxbc"),
        None,
    ),
    (
        "ps_sm6_rootsig",
        include_bytes!("fixtures/ps_sm6_rootsig.dxbc"),
        None,
    ),
];

/// Each fixture parses with a valid checksum, each chunk parses to typed
/// data and writes back its bytes, and the chunks with the header write the
/// whole container again.
#[test]
fn each_compiled_container_parses_and_writes_back_byte_for_byte() {
    for (name, bytes, profile) in FIXTURES {
        let container = Container::parse(bytes).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(container.bytes, bytes, "{name}");
        assert!(container.checksum_matches(), "{name}");
        assert_eq!(
            checksum(bytes).map(|d| d == container.digest),
            Ok(true),
            "{name}"
        );

        let mut written = Vec::new();
        for chunk in &container.chunks {
            let code = String::from_utf8_lossy(&chunk.fourcc);
            let data = chunk
                .parse()
                .unwrap_or_else(|e| panic!("{name} {code}: {e}"));
            assert!(
                !matches!(data, ChunkData::Opaque { .. }),
                "{name} {code} is not read"
            );
            let chunk_bytes = data
                .to_writable()
                .unwrap_or_else(|e| panic!("{name} {code}: {e}"));
            assert_eq!(chunk_bytes.data, chunk.data, "{name} {code}");
            written.push(chunk_bytes);
        }
        let again = encode_with_header(&written, container.version, container.digest)
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(again, bytes, "{name}");

        let shader = Shader::new(container);
        let code = shader.code().unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(code.map(|code| code.profile), profile, "{name}");
        assert!(!shader.to_string().is_empty(), "{name}");
    }
}

/// A Shader Model 6 container states its stage in the header of its `DXIL`
/// program.
#[test]
fn a_shader_model_6_container_states_its_stage() {
    let rows = [
        ("ps_sm6", &FIXTURES[11].1, Some(ShaderStage::Pixel)),
        ("lib", &FIXTURES[10].1, Some(ShaderStage::Library)),
    ];
    for (name, bytes, stage) in rows {
        let shader = Shader::parse(bytes).unwrap_or_else(|e| panic!("{name}: {e}"));
        let program = shader
            .dxil()
            .unwrap_or_else(|e| panic!("{name}: {e}"))
            .unwrap_or_else(|| panic!("{name} holds a DXIL chunk"));
        assert_eq!(program.header().stage(), stage, "{name}");
    }
}

/// An edit of one chunk gives a container with a valid checksum, which the
/// reader parses back with the edit.
#[test]
fn an_edited_container_carries_a_fresh_checksum() {
    let container = Container::parse(FIXTURES[4].1).expect("ps parses");
    let chunks: Vec<WritableChunk> = container
        .chunks
        .iter()
        .filter(|chunk| &chunk.fourcc != b"STAT")
        .map(|chunk| WritableChunk {
            fourcc: chunk.fourcc,
            data: chunk.data.to_vec(),
        })
        .collect();
    let edited = dxbc::encode(&chunks).expect("the chunks are small");
    let parsed = Container::parse(&edited).expect("the edit parses");
    assert!(parsed.checksum_matches());
    assert!(parsed.chunk(*b"STAT").is_none());
    assert_eq!(parsed.chunks.len(), container.chunks.len() - 1);
}

/// A scan finds each fixture in one file of all of them, past the bytes
/// between them.
#[test]
fn a_scan_finds_each_fixture_in_one_file() {
    let mut file = Vec::new();
    for (_, bytes, _) in FIXTURES {
        file.extend_from_slice(bytes);
        file.extend_from_slice(b"DXBC but no container");
    }
    let found: Vec<usize> = scan(&file).map(|container| container.bytes.len()).collect();
    let expected: Vec<usize> = FIXTURES.iter().map(|(_, bytes, _)| bytes.len()).collect();
    assert_eq!(found, expected);
}

/// The state of a deterministic xorshift generator.
struct Xorshift(u64);

impl Xorshift {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    /// Return a value below `bound`.
    fn below(&mut self, bound: usize) -> usize {
        let bound = u64::try_from(bound).expect("the bound fits in u64");
        usize::try_from(self.next() % bound).expect("the value is below the bound")
    }
}

/// The number of changed copies of each fixture that the test reads.
const MUTATIONS: usize = 200;

/// Each cut of a fixture fails to parse as a container, and no cut or
/// changed copy makes a read of the container or of a chunk panic.
#[test]
fn no_cut_or_changed_container_makes_a_read_panic() {
    let read = |bytes: &[u8]| {
        if let Ok(container) = Container::parse(bytes) {
            let shader = Shader::new(container);
            let _ = shader.to_string();
            for chunk in shader.chunks().flatten() {
                let _ = chunk.to_writable();
            }
        }
    };
    let mut random = Xorshift(0x9E37_79B9_7F4A_7C15);
    for (name, bytes, _) in FIXTURES {
        for len in 0..bytes.len() {
            assert!(
                Container::parse(&bytes[..len]).is_err(),
                "{name} cut at {len}"
            );
            read(&bytes[..len]);
        }
        let mut copy = bytes.to_vec();
        for _ in 0..MUTATIONS {
            copy.copy_from_slice(bytes);
            for _ in 0..4 {
                let at = random.below(bytes.len());
                copy[at] = random.next().to_le_bytes()[0];
            }
            read(&copy);
        }
    }
}
