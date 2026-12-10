use super::write::canonical;
use super::*;
use crate::chunks::words;
use crate::{ChunkParseError, ChunkWriter};

fn binding(dimension: u32, flags: u32) -> ResourceBinding<'static> {
    ResourceBinding {
        name: Cow::Borrowed("t"),
        input_type: 2, // texture
        return_type: 5,
        dimension,
        sample_count: 0,
        bind_point: 0,
        bind_count: 1,
        flags,
        space: 0,
        id: 0,
    }
}

#[test]
fn parsed_layout_is_reused_only_until_semantics_change() {
    let source = ResourceDef::new(
        Vec::new(),
        Vec::new(),
        Cow::Borrowed("x"),
        0xffff_0400,
        0,
        None,
    );
    let mut noncanonical = canonical(&source).expect("the chunk writes");
    assert_eq!(&noncanonical[noncanonical.len() - 2..], &[0xab, 0xab]);
    let len = noncanonical.len();
    noncanonical[len - 2..].fill(0);

    let mut parsed = ResourceDef::parse(&noncanonical).expect("valid RDEF layout");
    assert_eq!(
        parsed.write_payload().expect("the chunk writes"),
        noncanonical
    );

    parsed.creator = Cow::Borrowed("y");
    let edited = parsed.write_payload().expect("the chunk writes");
    assert_ne!(edited, noncanonical);
    assert_eq!(
        ResourceDef::parse(&edited)
            .expect("canonical edited RDEF")
            .creator,
        "y"
    );
}

#[test]
fn srv_dimension_numbering() {
    // The RDEF binding dimension is a D3D_SRV_DIMENSION, which numbers
    // Texture2D=4, Texture2DArray=5, Texture2DMS=6, Texture3D=8 — distinct
    // from the SHEX (SB) enum. Regression for the SB/SRV mix-up.
    assert_eq!(ResourceDimension::from_u32(4).unwrap().name(), "2d");
    assert_eq!(ResourceDimension::from_u32(5).unwrap().name(), "2darray");
    assert_eq!(ResourceDimension::from_u32(6).unwrap().name(), "2dMS");
    assert_eq!(ResourceDimension::from_u32(8).unwrap().name(), "3d");
}

#[test]
fn hlsl_stem_roundtrips() {
    for v in 1..=10 {
        let d = ResourceDimension::from_u32(v).unwrap();
        assert_eq!(ResourceDimension::from_hlsl_stem(d.hlsl_stem()), Some(d));
        assert_eq!(d as u32, v);
    }
    assert_eq!(
        ResourceDimension::from_u32(5).unwrap().hlsl_stem(),
        "Texture2DArray"
    );
    assert_eq!(
        ResourceDimension::from_u32(8).unwrap().hlsl_stem(),
        "Texture3D"
    );
}

#[test]
fn binding_flags_are_input_flags() {
    // A plain float4 texture has flags 0xC = TEXTURE_COMPONENT_0|_1. It must
    // render as the component bits, never as `comparisonSampler` (the old
    // table had a bogus `used` bit that shifted everything up one).
    let s = alloc::format!("{}", binding(4, SIF_TEX_COMPONENTS));
    assert!(s.contains("texComp0;texComp1"), "got: {s}");
    assert!(!s.contains("comparisonSampler"), "got: {s}");

    let cmp = alloc::format!("{}", binding(4, SIF_COMPARISON_SAMPLER));
    assert!(cmp.contains("comparisonSampler"), "got: {cmp}");
    assert!(!cmp.contains("texComp"), "got: {cmp}");
}

/// Return an SM4 RDEF with one texture binding and the creator `x`, with
/// one header dword and one binding dword replaced, each as its index and
/// its value.
fn sm4(header: [(usize, u32); 1], binding_field: (usize, u32)) -> Vec<u8> {
    let mut values = [0, 0, 1, 28, 0xffff_0400, 0, 60, 60, 2, 5, 4, 0, 0, 1, 0];
    let [(index, value)] = header;
    values[index] = value;
    values[7 + binding_field.0] = binding_field.1;
    let mut bytes = words(&values);
    bytes.extend_from_slice(b"x\0\xab\xab");
    bytes
}

/// Return an SM4 RDEF of one constant buffer whose variable has a struct
/// type with one member of the struct type itself.
fn cyclic_type() -> Vec<u8> {
    words(&[
        // Header: one constant buffer at 64, no bindings, creator at 60.
        1,
        64,
        0,
        28,
        0xffff_0400,
        0,
        60, // Padding up to the creator.
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,           // Creator `x`.
        0x0000_0078, // Constant buffer at 64.
        60,
        1,
        88,
        16,
        0,
        0, // Variable at 88.
        60,
        0,
        16,
        0,
        112,
        0, // Type at 112, one member at 128.
        0x0001_0005,
        0x0001_0001,
        0x0001_0000,
        128, // Member at 128.
        60,
        112,
        0,
        0,
    ])
}

#[test]
fn a_malformed_payload_gives_its_error() {
    let unchanged = (7, 0);
    let invalid = |field, rule| ChunkParseError::Invalid {
        chunk: *b"RDEF",
        field,
        rule,
    };
    let unsupported = |field, value| ChunkParseError::Unsupported {
        chunk: *b"RDEF",
        field,
        value,
    };
    let truncated = |field, offset, len, available| ChunkParseError::Truncated {
        chunk: *b"RDEF",
        field,
        offset,
        len,
        available,
    };
    let cases = [
        (
            "truncated header",
            sm4([(0, 0)], unchanged)[..20].to_vec(),
            truncated("compile flags", 20, 4, 20),
        ),
        (
            "shader model 3",
            sm4([(4, 0xffff_0300)], unchanged),
            unsupported("target version", 3),
        ),
        (
            "creator past payload",
            sm4([(6, 100)], unchanged),
            truncated("creator", 100, 0, 64),
        ),
        (
            "shader model 5 without RD11",
            sm4([(4, 0xffff_0500)], unchanged),
            unsupported("RD11 identifier", 60),
        ),
        (
            "bindings past payload",
            sm4([(3, 0x1000)], unchanged),
            truncated("resource bindings", 0x1000, 32, 64),
        ),
        (
            "input type",
            sm4([(0, 0)], (1, 99)),
            unsupported("resource input type", 99),
        ),
        (
            "dimension",
            sm4([(0, 0)], (3, 99)),
            unsupported("resource dimension", 99),
        ),
        (
            "binding flags",
            sm4([(0, 0)], (7, 0x20)),
            invalid(
                "resource binding flags",
                "the flags set a bit that names no input flag",
            ),
        ),
        (
            "cyclic type",
            cyclic_type(),
            invalid("member type offset", "a type contains itself"),
        ),
    ];
    for (name, bytes, expected) in cases {
        assert_eq!(
            ResourceDef::parse(&bytes).map(|_| ()),
            Err(expected),
            "row {name}"
        );
    }
}
