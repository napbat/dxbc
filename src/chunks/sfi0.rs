//! The `SFI0` chunk: the feature flags of a shader, the device features that
//! it requires or may use.
//!
//! The layout is `DxilShaderFeatureInfo` of DXC's `DxilContainer.h`: one
//! `u64` of flags, whose bits are the `ShaderFeatureInfo_*` values of DXC's
//! `DxilConstants.h` and the `D3D_SHADER_FEATURE_*` values of `d3dcommon.h`.

use alloc::vec::Vec;
use core::fmt;

use crate::chunks::Reader;
use crate::{ChunkParseError, ChunkWriteError, ChunkWriter};

/// The `FourCC` of the chunk.
const CHUNK: [u8; 4] = *b"SFI0";

/// The length of an `SFI0` payload in bytes: one `u64` of flags.
const PAYLOAD_LEN: usize = 8;

/// Shader uses double-precision floating point.
pub const DOUBLES: u64 = 0x0001;
/// CS uses raw and/or structured buffers.
pub const CS_RAW_STRUCTURED_BUFS: u64 = 0x0002;
/// UAVs bound at every shader stage.
pub const UAVS_AT_EVERY_STAGE: u64 = 0x0004;
/// Shader uses 64 or more UAV slots (`D3D_SHADER_FEATURE_64_UAVS`).
pub const UAVS_64: u64 = 0x0008;
/// Shader uses minimum-precision types.
pub const MINIMUM_PRECISION: u64 = 0x0010;
/// Shader uses DX11.1 double-precision extensions
/// (`D3D_SHADER_FEATURE_11_1_DOUBLE_EXTENSIONS`).
pub const DOUBLE_EXTENSIONS_11_1: u64 = 0x0020;
/// Shader uses DX11.1 shader extensions
/// (`D3D_SHADER_FEATURE_11_1_SHADER_EXTENSIONS`).
pub const SHADER_EXTENSIONS_11_1: u64 = 0x0040;
/// Shader requires Level-9 comparison filtering.
pub const LEVEL_9_COMPARISON_FILTERING: u64 = 0x0080;
/// Shader uses tiled resources.
pub const TILED_RESOURCES: u64 = 0x0100;
/// Shader outputs a stencil reference value.
pub const STENCIL_REF: u64 = 0x0200;
/// Shader uses inner coverage (conservative rasterization).
pub const INNER_COVERAGE: u64 = 0x0400;
/// Shader uses typed UAV loads with additional formats.
pub const TYPED_UAV_LOAD_ADDITIONAL_FORMATS: u64 = 0x0800;
/// Shader uses rasterizer-ordered views (ROVs).
pub const ROVS: u64 = 0x1000;
/// Shader uses `SV_RenderTargetArrayIndex` / `SV_ViewportArrayIndex` from any stage.
pub const VP_RT_ARRAY_INDEX_ANY_SHADER: u64 = 0x2000;
/// Shader uses SM6.0 wave intrinsics.
pub const WAVE_OPS: u64 = 0x4000;
/// Shader uses 64-bit integer operations.
pub const INT64_OPS: u64 = 0x8000;
/// Shader uses `SV_ViewID`.
pub const VIEW_ID: u64 = 0x0001_0000;
/// Shader uses barycentric coordinates.
pub const BARYCENTRICS: u64 = 0x0002_0000;
/// Shader uses native 16-bit (low-precision) types.
pub const NATIVE_LOW_PRECISION: u64 = 0x0004_0000;
/// Shader uses variable-rate shading.
pub const SHADING_RATE: u64 = 0x0008_0000;
/// Shader uses DXR tier 1.1 features.
pub const RAYTRACING_TIER_1_1: u64 = 0x0010_0000;
/// Shader uses sampler feedback.
pub const SAMPLER_FEEDBACK: u64 = 0x0020_0000;
/// Shader uses 64-bit atomics on typed resources.
pub const ATOMIC_INT64_ON_TYPED_RESOURCE: u64 = 0x0040_0000;
/// Shader uses 64-bit atomics on group-shared memory.
pub const ATOMIC_INT64_ON_GROUP_SHARED: u64 = 0x0080_0000;
/// Shader uses derivatives in mesh/amplification shaders.
pub const DERIVS_IN_MESH_AMP_SHADERS: u64 = 0x0100_0000;
/// Shader uses resource descriptor heap indexing.
pub const RESOURCE_DESC_HEAP_INDEXING: u64 = 0x0200_0000;
/// Shader uses sampler descriptor heap indexing.
pub const SAMPLER_DESC_HEAP_INDEXING: u64 = 0x0400_0000;
/// Reserved experimental SM 6.9 feature bit.
pub const RESERVED_EXPERIMENTAL: u64 = 0x0800_0000;
/// Shader uses 64-bit atomics on heap resources.
pub const ATOMIC_INT64_ON_HEAP_RESOURCE: u64 = 0x1000_0000;
/// Shader uses advanced texture operations.
pub const ADVANCED_TEXTURE_OPS: u64 = 0x2000_0000;
/// Shader uses writable multisampled textures.
pub const WRITEABLE_MSAA_TEXTURES: u64 = 0x4000_0000;
/// Shader uses sample comparison with gradient or bias.
pub const SAMPLE_CMP_GRADIENT_OR_BIAS: u64 = 0x8000_0000;
/// Shader carries extended command information.
pub const EXTENDED_COMMAND_INFO: u64 = 0x0000_0001_0000_0000;
/// Optional call-graph flag: the shader or function uses derivatives.
pub const USES_DERIVATIVES: u64 = 0x0000_0100_0000_0000;
/// Optional call-graph flag: the shader or function requires a visible group.
pub const REQUIRES_GROUP: u64 = 0x0000_0200_0000_0000;

/// The feature flags of an `SFI0` chunk.
#[derive(Debug, Clone, Copy, Default)]
pub struct ShaderFeatureInfo {
    /// The flags.
    pub flags: u64,
}

impl ChunkWriter for ShaderFeatureInfo {
    fn fourcc(&self) -> [u8; 4] {
        CHUNK
    }

    fn write_payload(&self) -> Result<Vec<u8>, ChunkWriteError> {
        Ok(self.flags.to_le_bytes().to_vec())
    }
}

impl ShaderFeatureInfo {
    /// Parse an `SFI0` payload.
    ///
    /// # Errors
    ///
    /// Returns [`ChunkParseError::Invalid`] when the payload is not 8 bytes.
    pub fn parse(data: &[u8]) -> Result<Self, ChunkParseError> {
        let reader = Reader::new(CHUNK, data);
        if reader.len() != PAYLOAD_LEN {
            return Err(reader.invalid("payload", "the payload is not 8 bytes"));
        }
        Ok(Self {
            flags: reader.u64("flags", 0)?,
        })
    }

    /// Returns true if the given flag bit is set.
    #[must_use]
    pub fn has(&self, flag: u64) -> bool {
        self.flags & flag != 0
    }
}

/// All known flag names in bit order.
const FLAG_NAMES: &[(u64, &str)] = &[
    (DOUBLES, "Doubles"),
    (CS_RAW_STRUCTURED_BUFS, "CS+Raw/StructuredBuffers"),
    (UAVS_AT_EVERY_STAGE, "UAVsAtEveryStage"),
    (UAVS_64, "64UAVs"),
    (MINIMUM_PRECISION, "MinimumPrecision"),
    (DOUBLE_EXTENSIONS_11_1, "11.1DoubleExtensions"),
    (SHADER_EXTENSIONS_11_1, "11.1ShaderExtensions"),
    (LEVEL_9_COMPARISON_FILTERING, "Level9ComparisonFiltering"),
    (TILED_RESOURCES, "TiledResources"),
    (STENCIL_REF, "StencilRef"),
    (INNER_COVERAGE, "InnerCoverage"),
    (
        TYPED_UAV_LOAD_ADDITIONAL_FORMATS,
        "TypedUAVLoadAdditionalFormats",
    ),
    (ROVS, "ROVs"),
    (
        VP_RT_ARRAY_INDEX_ANY_SHADER,
        "VPAndRTArrayIndexFromAnyShader",
    ),
    (WAVE_OPS, "WaveOps"),
    (INT64_OPS, "Int64Ops"),
    (VIEW_ID, "ViewID"),
    (BARYCENTRICS, "Barycentrics"),
    (NATIVE_LOW_PRECISION, "NativeLowPrecision"),
    (SHADING_RATE, "ShadingRate"),
    (RAYTRACING_TIER_1_1, "RaytracingTier1_1"),
    (SAMPLER_FEEDBACK, "SamplerFeedback"),
    (ATOMIC_INT64_ON_TYPED_RESOURCE, "AtomicInt64OnTypedResource"),
    (ATOMIC_INT64_ON_GROUP_SHARED, "AtomicInt64OnGroupShared"),
    (DERIVS_IN_MESH_AMP_SHADERS, "DerivativesInMeshAndAmpShaders"),
    (
        RESOURCE_DESC_HEAP_INDEXING,
        "ResourceDescriptorHeapIndexing",
    ),
    (SAMPLER_DESC_HEAP_INDEXING, "SamplerDescriptorHeapIndexing"),
    (RESERVED_EXPERIMENTAL, "ReservedExperimental"),
    (ATOMIC_INT64_ON_HEAP_RESOURCE, "AtomicInt64OnHeapResource"),
    (ADVANCED_TEXTURE_OPS, "AdvancedTextureOps"),
    (WRITEABLE_MSAA_TEXTURES, "WriteableMSAATextures"),
    (SAMPLE_CMP_GRADIENT_OR_BIAS, "SampleCmpGradientOrBias"),
    (EXTENDED_COMMAND_INFO, "ExtendedCommandInfo"),
    (USES_DERIVATIVES, "UsesDerivatives"),
    (REQUIRES_GROUP, "RequiresGroup"),
];

impl fmt::Display for ShaderFeatureInfo {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.flags == 0 {
            return writeln!(f, "// Shader Feature Info: (none)");
        }
        writeln!(f, "// Shader Feature Info: 0x{:016X}", self.flags)?;
        for &(bit, name) in FLAG_NAMES {
            if self.flags & bit != 0 {
                writeln!(f, "//   {name}")?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_and_round_trips_flags() {
        let bytes = (DOUBLES | EXTENDED_COMMAND_INFO).to_le_bytes();
        let info = ShaderFeatureInfo::parse(&bytes).expect("valid SFI0");
        assert!(info.has(DOUBLES) && info.has(EXTENDED_COMMAND_INFO));
        assert_eq!(info.write_payload().expect("the chunk writes"), bytes);
    }

    #[test]
    fn a_malformed_payload_gives_its_error() {
        for (name, data) in [
            ("empty", &[][..]),
            ("short", &[0; 4][..]),
            ("long", &[0; 12][..]),
        ] {
            assert_eq!(
                ShaderFeatureInfo::parse(data).map(|_| ()),
                Err(ChunkParseError::Invalid {
                    chunk: CHUNK,
                    field: "payload",
                    rule: "the payload is not 8 bytes",
                }),
                "row {name}"
            );
        }
    }
}
