use super::write::write_rdef_canonical;
use super::*;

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
    let source = ResourceDef {
        constant_buffers: Vec::new(),
        bindings: Vec::new(),
        creator: Cow::Borrowed("x"),
        target_version: 0xffff_0400,
        compile_flags: 0,
        rd11: None,
        original_data: None,
        original_canonical: None,
    };
    let mut noncanonical = write_rdef_canonical(&source).expect("the chunk writes");
    assert_eq!(&noncanonical[noncanonical.len() - 2..], &[0xab, 0xab]);
    let len = noncanonical.len();
    noncanonical[len - 2..].fill(0);

    let mut parsed = parse_rdef(&noncanonical).expect("valid RDEF layout");
    assert_eq!(
        parsed.write_payload().expect("the chunk writes"),
        noncanonical
    );

    parsed.creator = Cow::Borrowed("y");
    let edited = parsed.write_payload().expect("the chunk writes");
    assert_ne!(edited, noncanonical);
    assert_eq!(
        parse_rdef(&edited).expect("canonical edited RDEF").creator,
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
