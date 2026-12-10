//! The signature chunks: the input (`ISGN`, `ISG1`), the output (`OSGN`,
//! `OSG1`, `OSG5`) and the patch constant (`PCSG`, `PSG1`) signature of a
//! shader, one element for each register that a stage passes to the next.
//!
//! The layout of `ISG1`, `OSG1` and `PSG1` is `DxilProgramSignature` and
//! `DxilProgramSignatureElement` of DXC's `DxilContainer.h`. The elements of
//! `ISGN`, `OSGN` and `PCSG` lack the stream and the minimum precision, and
//! those of `OSG5` lack the minimum precision; their layout follows the
//! output of `fxc` and the reader of vkd3d-shader (`dxbc.c`).

mod display;
mod parse;
#[cfg(test)]
mod tests;
mod write;

use alloc::borrow::Cow;
use alloc::vec::Vec;

use crate::chunks::Original;

/// A signature chunk, with the `FourCC` that states its layout.
///
/// The `FourCCs` differ in the layout of their elements, so the writer keeps
/// `ISG1` an `ISG1` and does not write it as an `ISGN`.
#[derive(Debug, Clone)]
pub struct Signature<'a> {
    /// Original `FourCC` (e.g. `ISGN`, `ISG1`, `OSG5`, `OSGN`, `PCSG`, `PSG1`).
    pub fourcc: [u8; 4],
    /// Parsed signature elements.
    pub elements: Vec<Element<'a>>,
    /// Opaque bytes after the last referenced semantic string.
    ///
    /// The format has no string-table length field. In practice these bytes
    /// include compiler-specific DWORD padding and may also contain unreferenced
    /// strings, so they must be retained verbatim.
    pub trailing_data: Vec<u8>,
    /// The offset of the first element record in the payload.
    records_at: usize,
    original: Option<Original<'a>>,
}

/// Which binary layout variant was used in the DXBC chunk.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Version {
    /// ISGN / OSGN / PCSG — 24 bytes per element.
    V0,
    /// OSG5 — 28 bytes per element (prepends `stream`).
    V5,
    /// ISG1 / OSG1 / PSG1 — 32 bytes per element (prepends `stream`, appends `min_precision`).
    V1,
}

impl Version {
    /// Return the version of the `FourCC` of a signature chunk, or `None`
    /// when the `FourCC` names no signature.
    #[must_use]
    pub fn from_fourcc(fourcc: [u8; 4]) -> Option<Self> {
        Some(match &fourcc {
            b"ISGN" | b"OSGN" | b"PCSG" => Self::V0,
            b"OSG5" => Self::V5,
            b"ISG1" | b"OSG1" | b"PSG1" => Self::V1,
            _ => return None,
        })
    }

    /// Return the length in bytes of one element record of this layout.
    #[must_use]
    pub const fn stride(self) -> usize {
        match self {
            Self::V0 => 24,
            Self::V5 => 28,
            Self::V1 => 32,
        }
    }

    /// Whether this layout carries a per-element GS output `stream`.
    #[must_use]
    pub fn has_stream(self) -> bool {
        matches!(self, Self::V5 | Self::V1)
    }

    /// Whether this layout carries a per-element `min_precision` field.
    #[must_use]
    pub fn has_min_precision(self) -> bool {
        matches!(self, Self::V1)
    }
}

/// Minimum precision hint (ISG1 / OSG1 / PSG1 only).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MinPrecision {
    /// Default (full) precision.
    Default,
    /// 16-bit float minimum precision.
    Float16,
    /// 2.8 fixed-point float minimum precision.
    Float2_8,
    /// Reserved value.
    Reserved,
    /// 16-bit signed integer minimum precision.
    SInt16,
    /// 16-bit unsigned integer minimum precision.
    UInt16,
    /// Any 16-bit precision.
    Any16,
    /// Any 10-bit precision.
    Any10,
    /// Unrecognized minimum precision (raw value preserved).
    Unknown(u32),
}

impl MinPrecision {
    /// Converts a raw `D3D_MIN_PRECISION` value to the corresponding variant.
    #[must_use]
    pub fn from_u32(v: u32) -> Self {
        match v {
            0 => Self::Default,
            1 => Self::Float16,
            2 => Self::Float2_8,
            3 => Self::Reserved,
            4 => Self::SInt16,
            5 => Self::UInt16,
            0xf0 => Self::Any16,
            0xf1 => Self::Any10,
            x => Self::Unknown(x),
        }
    }

    /// The raw `D3D_MIN_PRECISION` value for this variant.
    #[must_use]
    pub fn to_u32(self) -> u32 {
        match self {
            Self::Default => 0,
            Self::Float16 => 1,
            Self::Float2_8 => 2,
            Self::Reserved => 3,
            Self::SInt16 => 4,
            Self::UInt16 => 5,
            Self::Any16 => 0xf0,
            Self::Any10 => 0xf1,
            Self::Unknown(x) => x,
        }
    }
}

/// Component data type for signature elements (`D3D_REGISTER_COMPONENT_TYPE`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum ComponentType {
    /// Unknown / unspecified.
    Unknown = 0,
    /// 32-bit unsigned integer.
    UInt = 1,
    /// 32-bit signed integer.
    Int = 2,
    /// 32-bit IEEE float.
    Float = 3,
    /// 16-bit unsigned integer.
    UInt16 = 4,
    /// 16-bit signed integer.
    Int16 = 5,
    /// 16-bit IEEE float (half).
    Float16 = 6,
    /// 64-bit unsigned integer.
    UInt64 = 7,
    /// 64-bit signed integer.
    Int64 = 8,
    /// 64-bit double-precision float.
    Float64 = 9,
}

impl ComponentType {
    /// Converts a raw `D3D_REGISTER_COMPONENT_TYPE` value to the corresponding variant.
    #[must_use]
    pub fn from_u32(v: u32) -> Option<Self> {
        Some(match v {
            0 => Self::Unknown,
            1 => Self::UInt,
            2 => Self::Int,
            3 => Self::Float,
            4 => Self::UInt16,
            5 => Self::Int16,
            6 => Self::Float16,
            7 => Self::UInt64,
            8 => Self::Int64,
            9 => Self::Float64,
            _ => return None,
        })
    }

    /// Returns the lowercase type name used in disassembly output.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::Unknown => "unknown",
            Self::UInt => "uint",
            Self::Int => "int",
            Self::Float => "float",
            Self::UInt16 => "uint16",
            Self::Int16 => "int16",
            Self::Float16 => "float16",
            Self::UInt64 => "uint64",
            Self::Int64 => "int64",
            Self::Float64 => "float64",
        }
    }
}

/// Signature system value (`D3D_NAME` / `DxilProgramSigSemantic`).
///
/// This wire enum is intentionally separate from SHEX's `D3D10_SB_NAME`:
/// signature chunks use aggregate tessellation-factor values 11–16 and the
/// pixel-output range 64–70, while SHEX uses per-edge values 11–22.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SystemValue {
    /// No system-value interpretation.
    Undefined,
    /// `SV_Position`.
    Position,
    /// `SV_ClipDistance`.
    ClipDistance,
    /// `SV_CullDistance`.
    CullDistance,
    /// `SV_RenderTargetArrayIndex`.
    RenderTargetArrayIndex,
    /// `SV_ViewportArrayIndex`.
    ViewportArrayIndex,
    /// `SV_VertexID`.
    VertexId,
    /// `SV_PrimitiveID`.
    PrimitiveId,
    /// `SV_InstanceID`.
    InstanceId,
    /// `SV_IsFrontFace`.
    IsFrontFace,
    /// `SV_SampleIndex`.
    SampleIndex,
    /// Quad-domain edge tessellation factors.
    FinalQuadEdgeTessFactor,
    /// Quad-domain inside tessellation factors.
    FinalQuadInsideTessFactor,
    /// Triangle-domain edge tessellation factors.
    FinalTriEdgeTessFactor,
    /// Triangle-domain inside tessellation factor.
    FinalTriInsideTessFactor,
    /// Isoline detail tessellation factor.
    FinalLineDetailTessFactor,
    /// Isoline density tessellation factor.
    FinalLineDensityTessFactor,
    /// `SV_Barycentrics`.
    Barycentrics,
    /// `SV_ShadingRate`.
    ShadingRate,
    /// `SV_CullPrimitive`.
    CullPrimitive,
    /// `SV_Target`.
    Target,
    /// `SV_Depth`.
    Depth,
    /// `SV_Coverage`.
    Coverage,
    /// `SV_DepthGreaterEqual`.
    DepthGreaterEqual,
    /// `SV_DepthLessEqual`.
    DepthLessEqual,
    /// `SV_StencilRef`.
    StencilRef,
    /// `SV_InnerCoverage`.
    InnerCoverage,
    /// Unrecognized raw system-value ID.
    Unknown(u32),
}

impl SystemValue {
    /// Decode a raw signature system-value ID.
    #[must_use]
    pub fn from_u32(value: u32) -> Self {
        match value {
            0 => Self::Undefined,
            1 => Self::Position,
            2 => Self::ClipDistance,
            3 => Self::CullDistance,
            4 => Self::RenderTargetArrayIndex,
            5 => Self::ViewportArrayIndex,
            6 => Self::VertexId,
            7 => Self::PrimitiveId,
            8 => Self::InstanceId,
            9 => Self::IsFrontFace,
            10 => Self::SampleIndex,
            11 => Self::FinalQuadEdgeTessFactor,
            12 => Self::FinalQuadInsideTessFactor,
            13 => Self::FinalTriEdgeTessFactor,
            14 => Self::FinalTriInsideTessFactor,
            15 => Self::FinalLineDetailTessFactor,
            16 => Self::FinalLineDensityTessFactor,
            23 => Self::Barycentrics,
            24 => Self::ShadingRate,
            25 => Self::CullPrimitive,
            64 => Self::Target,
            65 => Self::Depth,
            66 => Self::Coverage,
            67 => Self::DepthGreaterEqual,
            68 => Self::DepthLessEqual,
            69 => Self::StencilRef,
            70 => Self::InnerCoverage,
            value => Self::Unknown(value),
        }
    }

    /// Encode this value to its raw signature system-value ID.
    #[must_use]
    pub fn to_u32(self) -> u32 {
        match self {
            Self::Undefined => 0,
            Self::Position => 1,
            Self::ClipDistance => 2,
            Self::CullDistance => 3,
            Self::RenderTargetArrayIndex => 4,
            Self::ViewportArrayIndex => 5,
            Self::VertexId => 6,
            Self::PrimitiveId => 7,
            Self::InstanceId => 8,
            Self::IsFrontFace => 9,
            Self::SampleIndex => 10,
            Self::FinalQuadEdgeTessFactor => 11,
            Self::FinalQuadInsideTessFactor => 12,
            Self::FinalTriEdgeTessFactor => 13,
            Self::FinalTriInsideTessFactor => 14,
            Self::FinalLineDetailTessFactor => 15,
            Self::FinalLineDensityTessFactor => 16,
            Self::Barycentrics => 23,
            Self::ShadingRate => 24,
            Self::CullPrimitive => 25,
            Self::Target => 64,
            Self::Depth => 65,
            Self::Coverage => 66,
            Self::DepthGreaterEqual => 67,
            Self::DepthLessEqual => 68,
            Self::StencilRef => 69,
            Self::InnerCoverage => 70,
            Self::Unknown(value) => value,
        }
    }

    /// Canonical editable name for a published value.
    #[must_use]
    pub fn name(self) -> Option<&'static str> {
        Some(match self {
            Self::Undefined => "undefined",
            Self::Position => "position",
            Self::ClipDistance => "clip_distance",
            Self::CullDistance => "cull_distance",
            Self::RenderTargetArrayIndex => "render_target_array_index",
            Self::ViewportArrayIndex => "viewport_array_index",
            Self::VertexId => "vertex_id",
            Self::PrimitiveId => "primitive_id",
            Self::InstanceId => "instance_id",
            Self::IsFrontFace => "is_front_face",
            Self::SampleIndex => "sample_index",
            Self::FinalQuadEdgeTessFactor => "finalQuadEdgeTessFactor",
            Self::FinalQuadInsideTessFactor => "finalQuadInsideTessFactor",
            Self::FinalTriEdgeTessFactor => "finalTriEdgeTessFactor",
            Self::FinalTriInsideTessFactor => "finalTriInsideTessFactor",
            Self::FinalLineDetailTessFactor => "finalLineDetailTessFactor",
            Self::FinalLineDensityTessFactor => "finalLineDensityTessFactor",
            Self::Barycentrics => "barycentrics",
            Self::ShadingRate => "shading_rate",
            Self::CullPrimitive => "cull_primitive",
            Self::Target => "target",
            Self::Depth => "depth",
            Self::Coverage => "coverage",
            Self::DepthGreaterEqual => "depth_greater_equal",
            Self::DepthLessEqual => "depth_less_equal",
            Self::StencilRef => "stencil_ref",
            Self::InnerCoverage => "inner_coverage",
            Self::Unknown(_) => return None,
        })
    }

    /// Parse a canonical published name.
    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        const VALUES: &[u32] = &[
            0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 23, 24, 25, 64, 65, 66, 67,
            68, 69, 70,
        ];
        VALUES
            .iter()
            .copied()
            .map(Self::from_u32)
            .find(|value| value.name() == Some(name))
    }
}

/// A parsed input or output signature element.
#[derive(Debug, Clone)]
pub struct Element<'a> {
    /// Semantic name (e.g. `"POSITION"`, `"TEXCOORD"`).
    pub semantic_name: Cow<'a, str>,
    /// Semantic index (e.g. `0` for `TEXCOORD0`, `1` for `TEXCOORD1`).
    pub semantic_index: u32,
    /// System-value semantic (`D3D_NAME`).
    pub system_value: SystemValue,
    /// Component data type (`D3D_REGISTER_COMPONENT_TYPE` value).
    pub component_type: u32,
    /// Register number (`v#` for inputs, `o#` for outputs).
    pub register: u32,
    /// Write mask — which `.xyzw` components are written.
    pub mask: u8,
    /// Read/write mask — which components are actually read or written.
    pub rw_mask: u8,
    /// Opaque two-byte alignment padding at the end of the base parameter.
    ///
    /// The Microsoft structure leaves these bytes unspecified. Compiler and
    /// assembler output does not consistently zero them, so preserving the
    /// value is required for byte-exact round trips.
    pub padding: u16,
    /// GS output stream index (OSG5 / ISG1 / OSG1 / PSG1 only).
    pub stream: Option<u32>,
    /// Minimum precision hint (ISG1 / OSG1 / PSG1 only).
    pub min_precision: Option<MinPrecision>,
}

/// The length of the signature header in bytes: the element count and the
/// offset of the element records.
const HEADER_LEN: usize = 8;

impl<'a> Signature<'a> {
    /// Return a signature of `fourcc` with `elements` and no trailing data,
    /// which writes in the canonical layout.
    #[must_use]
    pub fn new(fourcc: [u8; 4], elements: Vec<Element<'a>>) -> Self {
        Self {
            fourcc,
            elements,
            trailing_data: Vec::new(),
            records_at: HEADER_LEN,
            original: None,
        }
    }

    /// Return the byte range of the record of the element `index` in the
    /// payload: where the parsed payload holds it, or, for a signature that
    /// [`Signature::new`] made, where the write puts it. Returns `None` when
    /// the signature has no element `index` or names no layout.
    #[must_use]
    pub fn element_range(&self, index: usize) -> Option<core::ops::Range<usize>> {
        if index >= self.elements.len() {
            return None;
        }
        let stride = Version::from_fourcc(self.fourcc)?.stride();
        let start = self.records_at.checked_add(index.checked_mul(stride)?)?;
        Some(start..start.checked_add(stride)?)
    }
}
