//! The types of a root signature, and the rules that both the parser and the
//! writer check.

use alloc::vec::Vec;

use crate::chunks::Original;

/// The size in bytes of the root-signature header: six `u32` fields.
pub(super) const HEADER_LEN: usize = 24;
/// The size in bytes of one root-parameter record: type, visibility, offset.
pub(super) const PARAMETER_LEN: usize = 12;
/// The bits of `D3D12_ROOT_SIGNATURE_FLAGS` that DXC accepts.
pub(super) const ROOT_SIGNATURE_VALID_FLAGS: u32 = 0x8000_0fff;
/// The bits of `D3D12_DESCRIPTOR_RANGE_FLAGS` that DXC accepts for a
/// non-sampler range.
pub(super) const DESCRIPTOR_RANGE_VALID_FLAGS: u32 = 0x0001_000f;
/// The bits of `D3D12_DESCRIPTOR_RANGE_FLAGS` that DXC accepts for a sampler
/// range.
pub(super) const SAMPLER_RANGE_VALID_FLAGS: u32 = 0x1;
/// The bits of `D3D12_ROOT_DESCRIPTOR_FLAGS` that DXC accepts.
pub(super) const ROOT_DESCRIPTOR_VALID_FLAGS: u32 = 0xe;
/// The bits of `D3D12_SAMPLER_FLAGS` that DXC accepts.
pub(super) const STATIC_SAMPLER_VALID_FLAGS: u32 = 0x3;

/// Serialized root-signature version.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum RootSignatureVersion {
    /// D3D12 root signature 1.0.
    V1_0 = 1,
    /// D3D12 root signature 1.1 (descriptor flags).
    V1_1 = 2,
    /// D3D12 root signature 1.2 (static sampler flags).
    V1_2 = 3,
}

impl RootSignatureVersion {
    pub(super) const fn from_u32(value: u32) -> Option<Self> {
        Some(match value {
            1 => Self::V1_0,
            2 => Self::V1_1,
            3 => Self::V1_2,
            _ => return None,
        })
    }

    pub(super) const fn has_descriptor_flags(self) -> bool {
        matches!(self, Self::V1_1 | Self::V1_2)
    }

    pub(super) const fn has_static_sampler_flags(self) -> bool {
        matches!(self, Self::V1_2)
    }

    /// Return the size in bytes of one descriptor-range record.
    pub(super) const fn range_stride(self) -> usize {
        if self.has_descriptor_flags() { 24 } else { 20 }
    }

    /// Return the size in bytes of one root-descriptor payload.
    pub(super) const fn descriptor_stride(self) -> usize {
        if self.has_descriptor_flags() { 12 } else { 8 }
    }

    /// Return the size in bytes of one static-sampler record.
    pub(super) const fn sampler_stride(self) -> usize {
        if self.has_static_sampler_flags() {
            56
        } else {
            52
        }
    }

    pub(super) const fn label(self) -> &'static str {
        match self {
            Self::V1_0 => "1.0",
            Self::V1_1 => "1.1",
            Self::V1_2 => "1.2",
        }
    }
}

/// The root signature of an `RTS0` chunk.
#[derive(Debug, Clone)]
pub struct RootSignature {
    /// Version controlling the descriptor and sampler record strides.
    pub version: RootSignatureVersion,
    /// `D3D12_ROOT_SIGNATURE_FLAGS`.
    pub flags: u32,
    /// Root parameters.
    pub parameters: Vec<RootParameter>,
    /// Static samplers.
    pub static_samplers: Vec<StaticSampler>,
    pub(super) original: Option<Original<'static>>,
}

impl RootSignature {
    /// Return the root signature of these fields, which writes in the
    /// canonical layout.
    #[must_use]
    pub fn new(
        version: RootSignatureVersion,
        flags: u32,
        parameters: Vec<RootParameter>,
        static_samplers: Vec<StaticSampler>,
    ) -> Self {
        Self {
            version,
            flags,
            parameters,
            static_samplers,
            original: None,
        }
    }
}

/// One root parameter and its shader visibility.
#[derive(Debug, Clone)]
pub struct RootParameter {
    /// Parameter payload.
    pub param_type: RootParameterType,
    /// Shader stages that can access the parameter.
    pub visibility: ShaderVisibility,
}

/// Root parameter payload (`D3D12_ROOT_PARAMETER_TYPE`).
#[derive(Debug, Clone)]
pub enum RootParameterType {
    /// Descriptor table.
    DescriptorTable {
        /// Ordered descriptor ranges.
        ranges: Vec<DescriptorRange>,
    },
    /// Inline 32-bit constants.
    Constants32Bit {
        /// Base constant-buffer register.
        register: u32,
        /// Register space.
        space: u32,
        /// Number of 32-bit constants.
        value_count: u32,
    },
    /// Inline constant-buffer descriptor.
    Cbv {
        /// Shader register.
        register: u32,
        /// Register space.
        space: u32,
        /// `D3D12_ROOT_DESCRIPTOR_FLAGS` (zero in version 1.0).
        flags: u32,
    },
    /// Inline shader-resource descriptor.
    Srv {
        /// Shader register.
        register: u32,
        /// Register space.
        space: u32,
        /// `D3D12_ROOT_DESCRIPTOR_FLAGS` (zero in version 1.0).
        flags: u32,
    },
    /// Inline unordered-access descriptor.
    Uav {
        /// Shader register.
        register: u32,
        /// Register space.
        space: u32,
        /// `D3D12_ROOT_DESCRIPTOR_FLAGS` (zero in version 1.0).
        flags: u32,
    },
}

/// One serialized descriptor range.
#[derive(Debug, Clone)]
pub struct DescriptorRange {
    /// SRV, UAV, CBV, or sampler range.
    pub range_type: DescriptorRangeType,
    /// Number of descriptors (`u32::MAX` means unbounded).
    pub descriptor_count: u32,
    /// First shader register.
    pub base_shader_register: u32,
    /// Register space.
    pub register_space: u32,
    /// `D3D12_DESCRIPTOR_RANGE_FLAGS` (zero in version 1.0).
    pub flags: u32,
    /// Table offset (`u32::MAX` means append).
    pub offset_in_descriptors_from_table_start: u32,
}

/// `D3D12_DESCRIPTOR_RANGE_TYPE`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum DescriptorRangeType {
    /// Shader resource views.
    Srv = 0,
    /// Unordered access views.
    Uav = 1,
    /// Constant buffer views.
    Cbv = 2,
    /// Samplers.
    Sampler = 3,
}

impl DescriptorRangeType {
    pub(super) const fn from_u32(value: u32) -> Option<Self> {
        Some(match value {
            0 => Self::Srv,
            1 => Self::Uav,
            2 => Self::Cbv,
            3 => Self::Sampler,
            _ => return None,
        })
    }

    /// Return the HLSL register prefix for this range.
    #[must_use]
    pub const fn prefix(self) -> char {
        match self {
            Self::Srv => 't',
            Self::Uav => 'u',
            Self::Cbv => 'b',
            Self::Sampler => 's',
        }
    }
}

/// `D3D12_SHADER_VISIBILITY`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum ShaderVisibility {
    /// All stages.
    All = 0,
    /// Vertex stage.
    Vertex = 1,
    /// Hull stage.
    Hull = 2,
    /// Domain stage.
    Domain = 3,
    /// Geometry stage.
    Geometry = 4,
    /// Pixel stage.
    Pixel = 5,
    /// Amplification stage.
    Amplification = 6,
    /// Mesh stage.
    Mesh = 7,
}

impl ShaderVisibility {
    pub(super) const fn from_u32(value: u32) -> Option<Self> {
        Some(match value {
            0 => Self::All,
            1 => Self::Vertex,
            2 => Self::Hull,
            3 => Self::Domain,
            4 => Self::Geometry,
            5 => Self::Pixel,
            6 => Self::Amplification,
            7 => Self::Mesh,
            _ => return None,
        })
    }
}

/// Static sampler record. Version 1.2 appends `flags` to the older 52-byte form.
#[derive(Debug, Clone)]
pub struct StaticSampler {
    /// `D3D12_FILTER`.
    pub filter: u32,
    /// U address mode.
    pub address_u: u32,
    /// V address mode.
    pub address_v: u32,
    /// W address mode.
    pub address_w: u32,
    /// Mip LOD bias.
    pub mip_lod_bias: f32,
    /// Maximum anisotropy.
    pub max_anisotropy: u32,
    /// `D3D12_COMPARISON_FUNC`.
    pub comparison_func: u32,
    /// `D3D12_STATIC_BORDER_COLOR`.
    pub border_color: u32,
    /// Minimum LOD.
    pub min_lod: f32,
    /// Maximum LOD.
    pub max_lod: f32,
    /// Sampler shader register.
    pub shader_register: u32,
    /// Register space.
    pub register_space: u32,
    /// Shader visibility.
    pub visibility: ShaderVisibility,
    /// `D3D12_SAMPLER_FLAGS` (serialized only in version 1.2).
    pub flags: u32,
}

/// Return whether `flags` holds only the bits that DXC accepts for a range of
/// `range_type`.
pub(super) fn valid_descriptor_flags(range_type: DescriptorRangeType, flags: u32) -> bool {
    let mask = if range_type == DescriptorRangeType::Sampler {
        SAMPLER_RANGE_VALID_FLAGS
    } else {
        DESCRIPTOR_RANGE_VALID_FLAGS
    };
    flags & !mask == 0
}

/// Return whether a serialized `D3D12_FILTER` is one of the values accepted by
/// DXC's root-signature validator, and whether it is a comparison filter.
const fn filter_is_comparison(filter: u32) -> Option<bool> {
    Some(match filter {
        0x00 | 0x01 | 0x04 | 0x05 | 0x10 | 0x11 | 0x14 | 0x15 | 0x55 | 0x100 | 0x101 | 0x104
        | 0x105 | 0x110 | 0x111 | 0x114 | 0x115 | 0x155 | 0x180 | 0x181 | 0x184 | 0x185 | 0x190
        | 0x191 | 0x194 | 0x195 | 0x1d5 => false,
        0x80 | 0x81 | 0x84 | 0x85 | 0x90 | 0x91 | 0x94 | 0x95 | 0xd5 => true,
        _ => return None,
    })
}

/// Return whether DXC's root-signature validator accepts `sampler`.
pub(super) fn valid_static_sampler(sampler: &StaticSampler) -> bool {
    let Some(is_comparison) = filter_is_comparison(sampler.filter) else {
        return false;
    };
    (1..=5).contains(&sampler.address_u)
        && (1..=5).contains(&sampler.address_v)
        && (1..=5).contains(&sampler.address_w)
        && !sampler.mip_lod_bias.is_nan()
        && (-16.0..=15.99).contains(&sampler.mip_lod_bias)
        && sampler.max_anisotropy <= 16
        && (!is_comparison || (1..=8).contains(&sampler.comparison_func))
        && sampler.border_color <= 4
        // DXC explicitly permits both infinities for the LOD bounds.
        && !sampler.min_lod.is_nan()
        && !sampler.max_lod.is_nan()
        && sampler.flags & !STATIC_SAMPLER_VALID_FLAGS == 0
}
