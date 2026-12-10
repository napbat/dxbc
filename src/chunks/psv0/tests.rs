use alloc::vec::Vec;

use super::{CHUNK, PipelineStateValidation};
use crate::util::write_u32;
use crate::{ChunkParseError, ChunkWriter};

/// Return a version 0 runtime info of zeros, without the resource count.
fn v0() -> Vec<u8> {
    let mut bytes = Vec::new();
    write_u32(&mut bytes, 24);
    bytes.resize(28, 0);
    bytes
}

/// Return a version 1 runtime info for the shader kind `stage`, followed by
/// a resource count of zero.
fn v1(
    stage: u8,
    uses_view_id: u8,
    stage_union: u16,
    elements: [u8; 3],
    input_vectors: u8,
    output_vectors: [u8; 4],
) -> Vec<u8> {
    let mut bytes = Vec::new();
    write_u32(&mut bytes, 36);
    bytes.extend_from_slice(&[0; 16]);
    write_u32(&mut bytes, 0);
    write_u32(&mut bytes, 0);
    bytes.extend_from_slice(&[stage, uses_view_id]);
    bytes.extend_from_slice(&stage_union.to_le_bytes());
    bytes.extend_from_slice(&elements);
    bytes.push(input_vectors);
    bytes.extend_from_slice(&output_vectors);
    write_u32(&mut bytes, 0);
    bytes
}

/// Return `bytes` followed by `words` and `tail`.
fn with(mut bytes: Vec<u8>, words: &[u32], tail: &[u8]) -> Vec<u8> {
    for &word in words {
        write_u32(&mut bytes, word);
    }
    bytes.extend_from_slice(tail);
    bytes
}

#[test]
fn additive_record_extensions_roundtrip_verbatim() {
    let mut bytes = Vec::new();

    // RuntimeInfo4 (56 bytes), followed by a future four-byte extension.
    write_u32(&mut bytes, 60);
    bytes.extend_from_slice(&[0x10; 16]);
    write_u32(&mut bytes, 0);
    write_u32(&mut bytes, u32::MAX);
    bytes.extend_from_slice(&[5, 0]); // compute, UsesViewID=false
    bytes.extend_from_slice(&0xbeefu16.to_le_bytes());
    bytes.extend_from_slice(&[1, 0, 0, 0]); // one input element, no vectors
    bytes.extend_from_slice(&[0; 4]);
    write_u32(&mut bytes, 1);
    write_u32(&mut bytes, 2);
    write_u32(&mut bytes, 3);
    write_u32(&mut bytes, 0); // entry-function name offset
    write_u32(&mut bytes, 64); // group-shared bytes
    bytes.extend_from_slice(&[0xde, 0xad, 0xbe, 0xef]);

    // ResourceBindInfo1 (24 bytes), followed by a future four-byte extension.
    write_u32(&mut bytes, 1);
    write_u32(&mut bytes, 28);
    write_u32(&mut bytes, 1); // sampler
    write_u32(&mut bytes, 0);
    write_u32(&mut bytes, 0);
    write_u32(&mut bytes, 0);
    write_u32(&mut bytes, 14); // sampler resource kind
    write_u32(&mut bytes, 0);
    bytes.extend_from_slice(&[1, 2, 3, 4]);

    // One signature element with a four-byte future extension.
    write_u32(&mut bytes, 4);
    bytes.extend_from_slice(b"X\0\0\0");
    write_u32(&mut bytes, 1);
    write_u32(&mut bytes, 0);
    write_u32(&mut bytes, 20);
    write_u32(&mut bytes, 0); // semantic name
    write_u32(&mut bytes, 0); // semantic indexes
    bytes.extend_from_slice(&[1, 0, 0x41, 0, 3, 0, 0, 0]);
    bytes.extend_from_slice(&[5, 6, 7, 8]);

    let parsed = PipelineStateValidation::parse(&bytes).expect("valid additive PSV0");
    assert_eq!(parsed.runtime_info_extra, [0xde, 0xad, 0xbe, 0xef]);
    assert_eq!(parsed.resources[0].extra, [1, 2, 3, 4]);
    assert_eq!(parsed.sig_input_elements[0].extra, [5, 6, 7, 8]);
    assert_eq!(parsed.write_payload().expect("the chunk writes"), bytes);
}

#[test]
fn unknown_fixed_field_values_roundtrip_verbatim() {
    let mut bytes = Vec::new();

    write_u32(&mut bytes, 36);
    bytes.extend_from_slice(&[0x10; 16]);
    write_u32(&mut bytes, 0);
    write_u32(&mut bytes, u32::MAX);
    bytes.extend_from_slice(&[0xfe, 2]); // future stage and non-zero bool
    bytes.extend_from_slice(&0xbeefu16.to_le_bytes());
    bytes.extend_from_slice(&[1, 0, 0, 0]);
    bytes.extend_from_slice(&[0; 4]);

    write_u32(&mut bytes, 1);
    write_u32(&mut bytes, 24);
    write_u32(&mut bytes, 0xffff_fffe); // future resource type
    write_u32(&mut bytes, 0);
    write_u32(&mut bytes, 9);
    write_u32(&mut bytes, 1); // retain even a non-canonical range
    write_u32(&mut bytes, 0xffff_fffd); // future resource kind
    write_u32(&mut bytes, 0x8000_0000); // future resource flag

    write_u32(&mut bytes, 4);
    bytes.extend_from_slice(b"X\0\0\0");
    write_u32(&mut bytes, 1);
    write_u32(&mut bytes, 0);
    write_u32(&mut bytes, 16);
    write_u32(&mut bytes, 0);
    write_u32(&mut bytes, 0);
    bytes.extend_from_slice(&[1, 0, 0xc1, 0xfe, 0xfd, 0xfc, 0xc0, 0xaa]);

    let parsed = PipelineStateValidation::parse(&bytes).expect("structurally valid additive PSV0");
    assert_eq!(
        parsed.runtime_info_1.as_ref().map(|info| info.shader_stage),
        Some(0xfe)
    );
    assert_eq!(parsed.resources[0].res_type, 0xffff_fffe);
    assert_eq!(parsed.sig_input_elements[0].semantic_kind, 0xfe);
    assert_eq!(parsed.write_payload().expect("the chunk writes"), bytes);
}

#[test]
fn hull_dependency_tables_roundtrip() {
    // A hull shader that uses ViewID, with one input, one output and one
    // patch-constant vector: a one-word output mask, a one-word patch
    // constant mask, and two four-word dependency tables.
    let mut bytes = v1(3, 1, 1, [0; 3], 1, [1, 0, 0, 0]);
    write_u32(&mut bytes, 0); // string table size
    write_u32(&mut bytes, 0); // semantic index count
    for word in 1..=10 {
        write_u32(&mut bytes, word);
    }

    let parsed = PipelineStateValidation::parse(&bytes).expect("valid hull PSV0");
    assert_eq!(parsed.view_id_output_masks, [[1]]);
    assert_eq!(parsed.view_id_pc_or_prim_output_mask, [2]);
    assert_eq!(parsed.input_to_output_tables, [[3, 4, 5, 6]]);
    assert_eq!(parsed.input_to_pc_output_table, [7, 8, 9, 10]);
    assert_eq!(parsed.write_payload().expect("the chunk writes"), bytes);
}

#[test]
fn a_malformed_payload_gives_its_error() {
    let invalid = |field, rule| ChunkParseError::Invalid {
        chunk: CHUNK,
        field,
        rule,
    };
    let truncated = |field, offset, len, available| ChunkParseError::Truncated {
        chunk: CHUNK,
        field,
        offset,
        len,
        available,
    };
    let compute = |elements| v1(5, 0, 0, elements, 0, [0; 4]);
    // One element of 16 bytes: the semantic name offset, the semantic
    // index offset, then one row.
    let element = |name: u32| {
        let mut bytes = Vec::new();
        write_u32(&mut bytes, name);
        write_u32(&mut bytes, 0);
        bytes.extend_from_slice(&[1, 0, 0, 0, 0, 0, 0, 0]);
        bytes
    };
    let rows: [(&str, Vec<u8>, ChunkParseError); 13] = [
        ("empty", Vec::new(), truncated("runtime info size", 0, 4, 0)),
        (
            "info_below_v0",
            with(Vec::new(), &[20], &[0; 20]),
            invalid(
                "runtime info size",
                "the runtime info is shorter than version 0",
            ),
        ),
        (
            "info_past_payload",
            with(Vec::new(), &[28], &[0; 24]),
            truncated("runtime info", 4, 28, 28),
        ),
        (
            "no_resource_count",
            v0(),
            truncated("resource count", 28, 4, 28),
        ),
        (
            "short_resource_record",
            with(v0(), &[1, 12], &[0; 12]),
            invalid(
                "resource bind info size",
                "a resource record is shorter than 16 bytes",
            ),
        ),
        (
            "resources_past_payload",
            with(v0(), &[2, 16], &[0; 16]),
            truncated("resources", 36, 32, 52),
        ),
        (
            "trailing_bytes",
            with(v0(), &[0], &[0; 4]),
            invalid("payload", "bytes follow the last table"),
        ),
        (
            "string_size_unaligned",
            with(compute([0; 3]), &[3], b"ab\0"),
            invalid(
                "string table size",
                "the string table size is not a multiple of four",
            ),
        ),
        (
            "string_unterminated",
            with(compute([0; 3]), &[4], b"ABCD"),
            invalid(
                "string table",
                "the string table does not end with a null byte",
            ),
        ),
        (
            "element_short",
            with(compute([1, 0, 0]), &[0, 0, 12], &[0; 12]),
            invalid(
                "signature element size",
                "a signature element is shorter than 16 bytes",
            ),
        ),
        (
            "semantic_name_outside",
            with(
                with(compute([1, 0, 0]), &[4], b"X\0\0\0"),
                &[1, 0, 16],
                &element(8),
            ),
            invalid(
                "semantic name",
                "the semantic name is no null-terminated string of the string table",
            ),
        ),
        (
            "semantic_indexes_past",
            with(
                with(compute([1, 0, 0]), &[4], b"X\0\0\0"),
                &[0, 16],
                &element(0),
            ),
            invalid(
                "semantic indexes",
                "the semantic indexes reach past the semantic index table",
            ),
        ),
        (
            "view_id_mask_truncated",
            with(v1(5, 1, 0, [0; 3], 0, [1, 0, 0, 0]), &[0, 0], &[]),
            truncated("view ID output mask", 52, 4, 52),
        ),
    ];
    for (name, data, expected) in rows {
        assert_eq!(
            PipelineStateValidation::parse(&data).map(|_| ()),
            Err(expected),
            "row {name}"
        );
    }
}
