use alloc::borrow::Cow;
use alloc::vec::Vec;

use super::*;
use crate::chunks::words;
use crate::{ChunkParseError, ChunkWriter};

/// Return an element `A` of `float4` in register 0 with `stream` and
/// `min_precision`.
fn element(stream: Option<u32>, min_precision: Option<MinPrecision>) -> Element<'static> {
    Element {
        semantic_name: Cow::Borrowed("A"),
        semantic_index: 0,
        system_value: SystemValue::Undefined,
        component_type: 3,
        register: 0,
        mask: 0xf,
        rw_mask: 0xf,
        padding: 0,
        stream,
        min_precision,
    }
}

/// Return the payload of a signature of `fourcc` with the one element
/// `element`.
fn written(fourcc: [u8; 4], element: Element<'static>) -> Vec<u8> {
    Signature::new(fourcc, alloc::vec![element])
        .write_payload()
        .expect("the signature writes")
}

#[test]
fn signature_system_values_match_the_container_enum() {
    let cases = [
        (11, SystemValue::FinalQuadEdgeTessFactor),
        (16, SystemValue::FinalLineDensityTessFactor),
        (23, SystemValue::Barycentrics),
        (25, SystemValue::CullPrimitive),
        (64, SystemValue::Target),
        (70, SystemValue::InnerCoverage),
    ];
    for (raw, expected) in cases {
        assert_eq!(SystemValue::from_u32(raw), expected);
        assert_eq!(expected.to_u32(), raw);
    }
}

#[test]
fn compiler_specific_string_padding_roundtrips() {
    let mut bytes = written(*b"ISG1", element(Some(0), Some(MinPrecision::Default)));
    let len = bytes.len();
    bytes[len - 2..].copy_from_slice(&[0xab, 0xcd]);

    let parsed = Signature::parse(*b"ISG1", &bytes).expect("valid signature");
    assert_eq!(parsed.trailing_data, [0xab, 0xcd]);
    assert_eq!(parsed.write_payload().expect("the chunk writes"), bytes);
}

#[test]
fn accepted_parameter_offset_is_preserved_until_edited() {
    let canonical = written(*b"ISGN", element(None, None));
    let mut noncanonical = canonical.clone();
    noncanonical[4..8].copy_from_slice(&12u32.to_le_bytes());
    noncanonical.splice(8..8, [0xde, 0xad, 0xbe, 0xef]);
    noncanonical[12..16].copy_from_slice(&36u32.to_le_bytes());

    let mut parsed =
        Signature::parse(*b"ISGN", &noncanonical).expect("valid offset-based signature");
    assert_eq!(
        parsed.write_payload().expect("the chunk writes"),
        noncanonical
    );
    assert_eq!(
        parsed.element_range(0),
        Some(12..36),
        "the record follows the header field"
    );
    assert_eq!(parsed.element_range(1), None, "one element");
    assert_eq!(
        Signature::new(*b"ISGN", parsed.elements.clone()).element_range(0),
        Some(8..32),
        "a new signature writes its records after the header"
    );
    parsed.elements[0].semantic_index = 1;
    let edited = parsed.write_payload().expect("the chunk writes");
    assert_ne!(edited, noncanonical);
    assert_eq!(
        Signature::parse(*b"ISGN", &edited)
            .expect("canonical edited signature")
            .elements[0]
            .semantic_index,
        1
    );
}

/// Return an `ISGN` payload of one element whose record fields are
/// `record` and whose name `A` follows the record.
fn isgn(parameter_offset: u32, record: [u32; 6]) -> Vec<u8> {
    let mut bytes = words(&[1, parameter_offset]);
    bytes.extend_from_slice(&words(&record));
    bytes.extend_from_slice(b"A\0\0\0");
    bytes
}

#[test]
fn a_malformed_payload_gives_its_error() {
    let valid = [32, 0, 0, 3, 0, 0x0f0f];
    let invalid = |field, rule| ChunkParseError::Invalid {
        chunk: *b"ISGN",
        field,
        rule,
    };
    let mut unterminated = isgn(8, valid);
    unterminated.truncate(33);
    let mut huge_count = isgn(8, valid);
    huge_count[..4].copy_from_slice(&u32::MAX.to_le_bytes());
    let cases = [
        (
            "truncated header",
            alloc::vec![0; 6],
            *b"ISGN",
            ChunkParseError::Truncated {
                chunk: *b"ISGN",
                field: "parameter offset",
                offset: 4,
                len: 4,
                available: 6,
            },
        ),
        (
            "unknown fourcc",
            isgn(8, valid),
            *b"XSGN",
            ChunkParseError::Unsupported {
                chunk: *b"XSGN",
                field: "fourcc",
                value: u64::from(u32::from_le_bytes(*b"XSGN")),
            },
        ),
        (
            "offset in header",
            isgn(4, valid),
            *b"ISGN",
            invalid(
                "parameter offset",
                "the offset points into the header or is not a multiple of 4",
            ),
        ),
        (
            "unaligned offset",
            isgn(9, valid),
            *b"ISGN",
            invalid(
                "parameter offset",
                "the offset points into the header or is not a multiple of 4",
            ),
        ),
        (
            "lying count",
            huge_count,
            *b"ISGN",
            ChunkParseError::Truncated {
                chunk: *b"ISGN",
                field: "elements",
                offset: 8,
                len: usize::try_from(u32::MAX).unwrap_or(usize::MAX) * 24,
                available: 36,
            },
        ),
        (
            "mask",
            isgn(8, [32, 0, 0, 3, 0, 0x0f1f]),
            *b"ISGN",
            invalid("mask", "the mask sets a bit above w"),
        ),
        (
            "read-write mask",
            isgn(8, [32, 0, 0, 3, 0, 0x1f0f]),
            *b"ISGN",
            invalid("read-write mask", "the mask sets a bit above w"),
        ),
        (
            "name in records",
            isgn(8, [16, 0, 0, 3, 0, 0x0f0f]),
            *b"ISGN",
            invalid(
                "semantic name offset",
                "the name points into the header or the element records",
            ),
        ),
        (
            "unterminated name",
            unterminated,
            *b"ISGN",
            invalid("semantic name", "the string has no null byte"),
        ),
        (
            "stream above three",
            written(*b"OSG5", element(Some(4), None)),
            *b"OSG5",
            ChunkParseError::Invalid {
                chunk: *b"OSG5",
                field: "stream",
                rule: "the stream is above 3",
            },
        ),
    ];
    for (name, bytes, fourcc, expected) in cases {
        assert_eq!(
            Signature::parse(fourcc, &bytes).map(|_| ()),
            Err(expected),
            "row {name}"
        );
    }
}
