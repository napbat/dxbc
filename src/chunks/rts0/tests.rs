use super::*;

#[test]
fn version_1_1_uses_flagged_descriptor_strides() {
    let root = RootSignature {
        version: RootSignatureVersion::V1_1,
        flags: 1,
        parameters: alloc::vec![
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
        static_samplers: Vec::new(),
        original_data: None,
        original_canonical: None,
    };
    let bytes = root.write_payload().expect("the chunk writes");
    let parsed = parse_rts0(&bytes).expect("valid root signature 1.1");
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
    let root = RootSignature {
        version: RootSignatureVersion::V1_2,
        flags: 0,
        parameters: Vec::new(),
        static_samplers: alloc::vec![StaticSampler {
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
        original_data: None,
        original_canonical: None,
    };
    let bytes = root.write_payload().expect("the chunk writes");
    assert_eq!(bytes.len(), HEADER_SIZE + 56);
    let parsed = parse_rts0(&bytes).expect("valid root signature 1.2");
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
    let root = RootSignature {
        version: RootSignatureVersion::V1_1,
        flags: 0,
        parameters: Vec::new(),
        static_samplers: Vec::new(),
        original_data: None,
        original_canonical: None,
    };
    let mut noncanonical = root.write_payload().expect("the chunk writes");
    noncanonical.extend_from_slice(&[0xde, 0xad, 0xbe, 0xef]);

    let mut parsed = parse_rts0(&noncanonical).expect("valid root signature with trailing data");
    assert_eq!(
        parsed.write_payload().expect("the chunk writes"),
        noncanonical
    );
    parsed.flags = 1;
    let edited = parsed.write_payload().expect("the chunk writes");
    assert_ne!(edited, noncanonical);
    assert_eq!(
        parse_rts0(&edited)
            .expect("canonical edited root signature")
            .flags,
        1
    );
}
