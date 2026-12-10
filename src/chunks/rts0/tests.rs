use alloc::vec::Vec;

use super::types::{HEADER_LEN, valid_static_sampler};
use super::*;
use crate::chunks::words;
use crate::{ChunkParseError, ChunkWriter};

#[test]
fn version_1_1_uses_flagged_descriptor_strides() {
    let root = RootSignature::new(
        RootSignatureVersion::V1_1,
        1,
        alloc::vec![
            RootParameter {
                visibility: ShaderVisibility::Pixel,
                param_type: RootParameterType::DescriptorTable {
                    ranges: alloc::vec![DescriptorRange {
                        range_type: DescriptorRangeType::Srv,
                        descriptor_count: 4,
                        base_shader_register: 2,
                        register_space: 3,
                        flags: 1,
                        offset_in_descriptors_from_table_start: u32::MAX,
                    }],
                },
            },
            RootParameter {
                visibility: ShaderVisibility::All,
                param_type: RootParameterType::Cbv {
                    register: 1,
                    space: 2,
                    flags: 4,
                },
            },
        ],
        Vec::new(),
    );
    let bytes = root.write_payload().expect("the chunk writes");
    let parsed = RootSignature::parse(&bytes).expect("valid root signature 1.1");
    let RootParameterType::DescriptorTable { ranges } = &parsed.parameters[0].param_type else {
        panic!("descriptor table expected");
    };
    assert_eq!(ranges[0].flags, 1);
    assert_eq!(ranges[0].offset_in_descriptors_from_table_start, u32::MAX);
    let RootParameterType::Cbv { flags, .. } = parsed.parameters[1].param_type else {
        panic!("CBV expected");
    };
    assert_eq!(flags, 4);
    assert_eq!(parsed.write_payload().expect("the chunk writes"), bytes);
}

#[test]
fn version_1_2_appends_static_sampler_flags() {
    let root = RootSignature::new(
        RootSignatureVersion::V1_2,
        0,
        Vec::new(),
        alloc::vec![StaticSampler {
            filter: 0,
            address_u: 1,
            address_v: 1,
            address_w: 1,
            mip_lod_bias: 0.0,
            max_anisotropy: 1,
            comparison_func: 0,
            border_color: 0,
            min_lod: 0.0,
            max_lod: 16.0,
            shader_register: 0,
            register_space: 0,
            visibility: ShaderVisibility::Mesh,
            flags: 2,
        }],
    );
    let bytes = root.write_payload().expect("the chunk writes");
    assert_eq!(bytes.len(), HEADER_LEN + 56);
    let parsed = RootSignature::parse(&bytes).expect("valid root signature 1.2");
    assert_eq!(parsed.static_samplers[0].flags, 2);
    assert_eq!(parsed.write_payload().expect("the chunk writes"), bytes);
}

#[test]
fn static_sampler_validation_matches_dxc_lod_rules() {
    let sampler = StaticSampler {
        filter: 0,
        address_u: 1,
        address_v: 1,
        address_w: 1,
        mip_lod_bias: -16.0,
        max_anisotropy: 16,
        // Ignored for a non-comparison filter, as in DXC's validator.
        comparison_func: u32::MAX,
        border_color: 4,
        min_lod: f32::NEG_INFINITY,
        max_lod: f32::INFINITY,
        shader_register: 0,
        register_space: 0,
        visibility: ShaderVisibility::All,
        flags: 0,
    };
    assert!(valid_static_sampler(&sampler));

    let comparison = StaticSampler {
        filter: 0x80,
        comparison_func: 0,
        ..sampler
    };
    assert!(!valid_static_sampler(&comparison));
}

#[test]
fn accepted_trailing_layout_is_preserved_until_edited() {
    let root = RootSignature::new(RootSignatureVersion::V1_1, 0, Vec::new(), Vec::new());
    let mut noncanonical = root.write_payload().expect("the chunk writes");
    noncanonical.extend_from_slice(&[0xde, 0xad, 0xbe, 0xef]);

    let mut parsed =
        RootSignature::parse(&noncanonical).expect("valid root signature with trailing data");
    assert_eq!(
        parsed.write_payload().expect("the chunk writes"),
        noncanonical
    );
    parsed.flags = 1;
    let edited = parsed.write_payload().expect("the chunk writes");
    assert_ne!(edited, noncanonical);
    assert_eq!(
        RootSignature::parse(&edited)
            .expect("canonical edited root signature")
            .flags,
        1
    );
}

/// Return a version 1.1 header with `parameters` parameters at offset 24 and
/// no static sampler.
fn header(version: u32, parameters: u32, flags: u32) -> Vec<u8> {
    words(&[version, parameters, 24, 0, 24, flags])
}

#[test]
fn a_malformed_payload_gives_its_error() {
    let mut odd_size = header(2, 0, 0);
    odd_size.push(0);
    let mut bad_visibility = header(2, 1, 0);
    bad_visibility.extend_from_slice(&words(&[1, 9, 36, 0, 0, 0]));
    let mut bad_parameter_type = header(2, 1, 0);
    bad_parameter_type.extend_from_slice(&words(&[7, 0, 36, 0, 0, 0]));
    let cases: [(&str, Vec<u8>, ChunkParseError); 7] = [
        (
            "truncated header",
            alloc::vec![0; 8],
            ChunkParseError::Truncated {
                chunk: CHUNK,
                field: "header",
                offset: 0,
                len: HEADER_LEN,
                available: 8,
            },
        ),
        (
            "size not a multiple of four",
            odd_size,
            ChunkParseError::Invalid {
                chunk: CHUNK,
                field: "payload",
                rule: "the size is not a multiple of four bytes",
            },
        ),
        (
            "unknown version",
            header(9, 0, 0),
            ChunkParseError::Unsupported {
                chunk: CHUNK,
                field: "version",
                value: 9,
            },
        ),
        (
            "invalid flags",
            header(2, 0, 0x1000),
            ChunkParseError::Invalid {
                chunk: CHUNK,
                field: "flags",
                rule: "the root-signature flags are not valid",
            },
        ),
        (
            "unknown visibility",
            bad_visibility,
            ChunkParseError::Unsupported {
                chunk: CHUNK,
                field: "parameter visibility",
                value: 9,
            },
        ),
        (
            "unknown parameter type",
            bad_parameter_type,
            ChunkParseError::Unsupported {
                chunk: CHUNK,
                field: "parameter type",
                value: 7,
            },
        ),
        (
            "lying parameter count",
            header(2, u32::MAX, 0),
            ChunkParseError::Truncated {
                chunk: CHUNK,
                field: "parameters",
                offset: HEADER_LEN,
                len: usize::try_from(u32::MAX).unwrap_or(usize::MAX) * 12,
                available: HEADER_LEN,
            },
        ),
    ];
    for (name, bytes, expected) in cases {
        assert_eq!(
            RootSignature::parse(&bytes).err(),
            Some(expected),
            "row {name}"
        );
    }
}
