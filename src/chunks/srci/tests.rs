use alloc::borrow::Cow;
use alloc::vec;

use super::*;
use crate::{ChunkParseError, ChunkWriter};

#[test]
fn published_sections_roundtrip() {
    let source_info = SourceInfo::new(
        0,
        vec![
            Section {
                flags: 0,
                data: SectionData::SourceNames(SourceNames {
                    flags: 0,
                    entries: vec![SourceName {
                        flags: 0,
                        name: Cow::Borrowed("shader.hlsl"),
                        content_size_in_bytes: 14,
                    }],
                }),
            },
            Section {
                flags: 0,
                data: SectionData::SourceContents(SourceContents {
                    aligned_size_in_bytes: 0,
                    flags: 0,
                    data: SourceContentData::Uncompressed(vec![SourceContent {
                        flags: 0,
                        content: Cow::Borrowed("float4 main()"),
                    }]),
                }),
            },
            Section {
                flags: 0,
                data: SectionData::Arguments(SourceArguments {
                    flags: 0,
                    arguments: vec![SourceArgument {
                        name: Cow::Borrowed("T"),
                        value: Cow::Borrowed("ps_6_0"),
                    }],
                }),
            },
        ],
    );
    let bytes = source_info.write_payload().expect("the chunk writes");
    let parsed = SourceInfo::parse(&bytes).expect("valid SRCI");
    assert_eq!(parsed.write_payload().expect("the chunk writes"), bytes);
    assert_eq!(parsed.sections.len(), 3);
}

#[test]
fn a_malformed_payload_gives_its_error() {
    let cases: [(&str, &[u8], ChunkParseError); 4] = [
        (
            "truncated header",
            &[8, 0, 0, 0],
            ChunkParseError::Truncated {
                chunk: CHUNK,
                field: "header",
                offset: 0,
                len: MAIN_HEADER_LEN,
                available: 4,
            },
        ),
        (
            "reserved flags",
            &[8, 0, 0, 0, 1, 0, 0, 0],
            ChunkParseError::Invalid {
                chunk: CHUNK,
                field: "flags",
                rule: "the reserved field is not zero",
            },
        ),
        (
            "aligned size not the payload size",
            &[12, 0, 0, 0, 0, 0, 0, 0],
            ChunkParseError::Invalid {
                chunk: CHUNK,
                field: "aligned size",
                rule: "the size is not the aligned size of the payload",
            },
        ),
        (
            "section smaller than its header",
            &[12, 0, 0, 0, 0, 0, 1, 0, 4, 0, 0, 0],
            ChunkParseError::Invalid {
                chunk: CHUNK,
                field: "section size",
                rule: "the size is not an aligned size that holds the section header",
            },
        ),
    ];
    for (name, bytes, expected) in cases {
        assert_eq!(SourceInfo::parse(bytes).err(), Some(expected), "row {name}");
    }
}

#[test]
fn empty_payload_parses() {
    let bytes = [8, 0, 0, 0, 0, 0, 0, 0];
    let parsed = SourceInfo::parse(&bytes).expect("valid SRCI");
    assert_eq!(parsed.write_payload().expect("the chunk writes"), bytes);
}
