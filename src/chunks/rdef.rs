//! The `RDEF` chunk: the resource definitions of a Shader Model 4 or 5
//! program, its constant buffers, its resource bindings and the name of its
//! compiler.
//!
//! No Microsoft document states the layout. It follows the output of `fxc`
//! and the reader of Wine's `d3dcompiler` (`reflection.c`); its records hold
//! the fields of `D3D11_SHADER_BUFFER_DESC`, `D3D11_SHADER_INPUT_BIND_DESC`,
//! `D3D11_SHADER_VARIABLE_DESC` and `D3D11_SHADER_TYPE_DESC`
//! (`d3d11shader.h`). The header of 28 bytes holds:
//!
//! - `0x00`: the constant buffer count;
//! - `0x04`: the constant buffer offset;
//! - `0x08`: the resource binding count;
//! - `0x0C`: the resource binding offset;
//! - `0x10`: the target version (`minor | major << 8 | type << 16`);
//! - `0x14`: the compile flags;
//! - `0x18`: the offset of the creator string.
//!
//! A Shader Model 5 chunk follows it with the `RD11` header ([`Rd11Header`]).

mod parse;
#[cfg(test)]
mod tests;
mod write;

use alloc::borrow::Cow;
use alloc::vec::Vec;
use core::fmt;

use crate::chunks::Original;

/// The `FourCC` of the chunk.
const CHUNK: [u8; 4] = *b"RDEF";

/// The length of the `RDEF` header in bytes, before the RD11 header.
const HEADER_LEN: usize = 28;

/// The length of the RD11 header in bytes: eight words.
const RD11_LEN: usize = 32;

/// Return the major version of the shader model that `target_version`
/// names.
const fn major_version(target_version: u32) -> u32 {
    (target_version >> 8) & 0xFF
}

/// The resource definitions of an `RDEF` chunk.
#[derive(Debug, Clone)]
pub struct ResourceDef<'a> {
    /// Constant buffer definitions (layouts and variables).
    pub constant_buffers: Vec<CBufferDef<'a>>,
    /// Shader resource bindings (textures, samplers, UAVs, etc.).
    pub bindings: Vec<ResourceBinding<'a>>,
    /// Compiler identification string (e.g. `"Microsoft (R) HLSL Shader Compiler 10.1"`).
    pub creator: Cow<'a, str>,
    /// Target version (minor | major<<8 | type<<16).
    pub target_version: u32,
    /// Compile flags.
    pub compile_flags: u32,
    /// SM5 RD11 layout descriptor (32 bytes after the main header). None for SM4.
    pub rd11: Option<Rd11Header>,
    original: Option<Original<'a>>,
}

/// The SM5 RD11 layout descriptor embedded after the 28-byte RDEF header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Rd11Header {
    /// Format identifier (`RD11` for SM5.0, `0x2544_1313` for SM5.1).
    pub identifier: u32,
    /// Total RDEF+RD11 header size (currently 60 bytes).
    pub header_size: u32,
    /// Constant-buffer record stride.
    pub constant_buffer_stride: u32,
    /// Resource-binding record stride (32 for SM5.0, 40 for SM5.1).
    pub resource_binding_stride: u32,
    /// Constant-buffer variable record stride.
    pub variable_stride: u32,
    /// Type descriptor stride.
    pub type_stride: u32,
    /// Structure-member record stride.
    pub member_stride: u32,
    /// Number of interface slots reported by reflection.
    pub interface_slot_count: u32,
}

impl<'a> ResourceDef<'a> {
    /// Return the resource definitions of these fields, which write in the
    /// canonical layout.
    #[must_use]
    pub fn new(
        constant_buffers: Vec<CBufferDef<'a>>,
        bindings: Vec<ResourceBinding<'a>>,
        creator: Cow<'a, str>,
        target_version: u32,
        compile_flags: u32,
        rd11: Option<Rd11Header>,
    ) -> Self {
        Self {
            constant_buffers,
            bindings,
            creator,
            target_version,
            compile_flags,
            rd11,
            original: None,
        }
    }
}

impl Rd11Header {
    /// Return whether the header states the record sizes of the RD11
    /// layout, which the parser and the writer require.
    const fn has_rd11_sizes(self) -> bool {
        self.header_size == 60
            && self.constant_buffer_stride == 24
            && matches!(self.resource_binding_stride, 32 | 40)
            && self.variable_stride == 40
            && self.type_stride == 36
            && self.member_stride == 12
    }

    /// Return the serialized dwords in order.
    #[must_use]
    pub const fn to_words(self) -> [u32; 8] {
        [
            self.identifier,
            self.header_size,
            self.constant_buffer_stride,
            self.resource_binding_stride,
            self.variable_stride,
            self.type_stride,
            self.member_stride,
            self.interface_slot_count,
        ]
    }

    /// Decode the eight serialized dwords.
    #[must_use]
    pub const fn from_words(words: [u32; 8]) -> Self {
        Self {
            identifier: words[0],
            header_size: words[1],
            constant_buffer_stride: words[2],
            resource_binding_stride: words[3],
            variable_stride: words[4],
            type_stride: words[5],
            member_stride: words[6],
            interface_slot_count: words[7],
        }
    }
}

/// A single constant buffer and its variable layout.
#[derive(Debug, Clone)]
pub struct CBufferDef<'a> {
    /// Constant buffer name (e.g. `"$Globals"`, `"cb0"`).
    pub name: Cow<'a, str>,
    /// Variables declared inside the buffer.
    pub variables: Vec<CBufferVariable<'a>>,
    /// Total buffer size in bytes.
    pub size: u32,
    /// Buffer flags.
    pub flags: u32,
    /// Buffer type (0=cbuffer, 1=tbuffer, etc.).
    pub cb_type: u32,
}

/// A variable inside a constant buffer.
#[derive(Debug, Clone)]
pub struct CBufferVariable<'a> {
    /// Variable name.
    pub name: Cow<'a, str>,
    /// Byte offset within the constant buffer.
    pub offset: u32,
    /// Size in bytes.
    pub size: u32,
    /// Variable flags.
    pub flags: u32,
    /// Parsed type descriptor for this variable.
    pub var_type: TypeDesc<'a>,
    /// Default value bytes (empty if none).
    pub default_value: Cow<'a, [u8]>,
    /// SM5 extra: start texture slot (-1 if unused).
    pub texture_start: Option<u32>,
    /// SM5 extra: texture bind count.
    pub texture_size: Option<u32>,
    /// SM5 extra: start sampler slot (-1 if unused).
    pub sampler_start: Option<u32>,
    /// SM5 extra: sampler bind count.
    pub sampler_size: Option<u32>,
}

/// HLSL type descriptor (`D3D11_SHADER_TYPE_DESC`).
///
/// Binary layout (all u32):
///   0: `[class:16 | type:16]`
///   4: `[rows:16 | columns:16]`
///   8: `[elements:16 | members:16]`
///  12: member descriptor offset
/// SM5 adds 4 unknown u32s + 1 name offset u32.
#[derive(Debug, Clone, PartialEq)]
pub struct TypeDesc<'a> {
    /// Variable class (scalar, vector, matrix, object, struct).
    pub class: u16,
    /// Variable type (void, bool, int, float, etc.).
    pub var_type: u16,
    /// Number of rows (1 for scalars/vectors, >1 for matrices).
    pub rows: u16,
    /// Number of columns.
    pub columns: u16,
    /// Array element count (0 if not an array).
    pub elements: u16,
    /// Struct member descriptors (empty if not a struct).
    pub members: Vec<MemberDesc<'a>>,
    /// SM5 extra: 4 unknown u32 values preserved for round-trip.
    pub sm5_extra: Option<[u32; 4]>,
    /// Type name (SM5 interface types only, empty otherwise).
    pub name: Cow<'a, str>,
}

/// A struct member descriptor inside a type.
///
/// Binary layout (12 bytes):
///   0: u32 name offset
///   4: u32 type offset (recursive)
///   8: u32 byte offset within parent
#[derive(Debug, Clone, PartialEq)]
pub struct MemberDesc<'a> {
    /// Member name.
    pub name: Cow<'a, str>,
    /// Parsed type for this member.
    pub member_type: TypeDesc<'a>,
    /// Byte offset within the parent structure.
    pub offset: u32,
}

/// Resource input type (`D3D_SHADER_INPUT_TYPE`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum ResourceInputType {
    /// Constant buffer.
    CBuffer = 0,
    /// Texture buffer.
    TBuffer = 1,
    /// Texture (SRV).
    Texture = 2,
    /// Sampler state.
    Sampler = 3,
    /// Read-write typed UAV.
    UavRwTyped = 4,
    /// Structured buffer (SRV).
    Structured = 5,
    /// Read-write structured buffer (UAV).
    UavRwStructured = 6,
    /// Byte-address buffer (SRV).
    ByteAddress = 7,
    /// Read-write byte-address buffer (UAV).
    UavRwByteAddress = 8,
    /// Append structured buffer (UAV).
    UavAppendStructured = 9,
    /// Consume structured buffer (UAV).
    UavConsumeStructured = 10,
    /// Read-write structured buffer with hidden counter (UAV).
    UavRwStructuredWithCounter = 11,
    /// Ray-tracing acceleration structure.
    RtAccelerationStructure = 12,
    /// Sampler-feedback texture UAV.
    UavFeedbackTexture = 13,
}

impl ResourceInputType {
    /// Converts a raw `D3D_SHADER_INPUT_TYPE` value to the corresponding variant.
    #[must_use]
    pub fn from_u32(v: u32) -> Option<Self> {
        Some(match v {
            0 => Self::CBuffer,
            1 => Self::TBuffer,
            2 => Self::Texture,
            3 => Self::Sampler,
            4 => Self::UavRwTyped,
            5 => Self::Structured,
            6 => Self::UavRwStructured,
            7 => Self::ByteAddress,
            8 => Self::UavRwByteAddress,
            9 => Self::UavAppendStructured,
            10 => Self::UavConsumeStructured,
            11 => Self::UavRwStructuredWithCounter,
            12 => Self::RtAccelerationStructure,
            13 => Self::UavFeedbackTexture,
            _ => return None,
        })
    }

    /// Returns the lowercase name used in disassembly output.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::CBuffer => "cbuffer",
            Self::TBuffer => "tbuffer",
            Self::Texture => "texture",
            Self::Sampler => "sampler",
            Self::UavRwTyped => "uav_rwtyped",
            Self::Structured => "structured",
            Self::UavRwStructured => "uav_rwstructured",
            Self::ByteAddress => "byteaddress",
            Self::UavRwByteAddress => "uav_rwbyteaddress",
            Self::UavAppendStructured => "uav_append_structured",
            Self::UavConsumeStructured => "uav_consume_structured",
            Self::UavRwStructuredWithCounter => "uav_rwstructured_with_counter",
            Self::RtAccelerationStructure => "rt_acceleration_structure",
            Self::UavFeedbackTexture => "uav_feedback_texture",
        }
    }
}

/// Resource dimension (`D3D_SRV_DIMENSION`).
///
/// NOTE: this enum's numbering is **not** the same as the shader-bytecode
/// resource-dimension enum (`D3D10_SB_RESOURCE_DIMENSION`) used by `dcl_resource`
/// in the SHEX chunk — e.g. SRV `Texture2DArray` is 5 here but 8 there. The RDEF
/// binding's dimension field is an SRV dimension, so it must be decoded with
/// this table; mixing the two mislabels every texture.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum ResourceDimension {
    /// Dimension is not applicable or unknown.
    Unknown = 0,
    /// Buffer resource.
    Buffer = 1,
    /// 1D texture.
    Texture1D = 2,
    /// 1D texture array.
    Texture1DArray = 3,
    /// 2D texture.
    Texture2D = 4,
    /// 2D texture array.
    Texture2DArray = 5,
    /// 2D multisampled texture.
    Texture2DMS = 6,
    /// 2D multisampled texture array.
    Texture2DMSArray = 7,
    /// 3D (volume) texture.
    Texture3D = 8,
    /// Cube-map texture.
    TextureCube = 9,
    /// Cube-map texture array.
    TextureCubeArray = 10,
    /// Extended buffer dimension.
    BufferEx = 11,
}

impl ResourceDimension {
    /// Converts a raw `D3D_SRV_DIMENSION` value to the corresponding variant.
    #[must_use]
    pub fn from_u32(v: u32) -> Option<Self> {
        Some(match v {
            0 => Self::Unknown,
            1 => Self::Buffer,
            2 => Self::Texture1D,
            3 => Self::Texture1DArray,
            4 => Self::Texture2D,
            5 => Self::Texture2DArray,
            6 => Self::Texture2DMS,
            7 => Self::Texture2DMSArray,
            8 => Self::Texture3D,
            9 => Self::TextureCube,
            10 => Self::TextureCubeArray,
            11 => Self::BufferEx,
            _ => return None,
        })
    }

    /// Returns the short dimension name used in disassembly output.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::Unknown => "NA",
            Self::Buffer => "buf",
            Self::Texture1D => "1d",
            Self::Texture1DArray => "1darray",
            Self::Texture2D => "2d",
            Self::Texture2DArray => "2darray",
            Self::Texture2DMS => "2dMS",
            Self::Texture2DMSArray => "2dMSarray",
            Self::Texture3D => "3d",
            Self::TextureCube => "cube",
            Self::TextureCubeArray => "cubearray",
            Self::BufferEx => "bufex",
        }
    }

    /// The HLSL type stem for this dimension (`Texture2DArray`, etc.). Used when
    /// reconstructing editable resource declarations.
    #[must_use]
    pub fn hlsl_stem(self) -> &'static str {
        match self {
            Self::Unknown => "Unknown",
            Self::Buffer => "Buffer",
            Self::Texture1D => "Texture1D",
            Self::Texture1DArray => "Texture1DArray",
            Self::Texture2D => "Texture2D",
            Self::Texture2DArray => "Texture2DArray",
            Self::Texture2DMS => "Texture2DMS",
            Self::Texture2DMSArray => "Texture2DMSArray",
            Self::Texture3D => "Texture3D",
            Self::TextureCube => "TextureCube",
            Self::TextureCubeArray => "TextureCubeArray",
            Self::BufferEx => "BufferEx",
        }
    }

    /// Inverse of [`hlsl_stem`](Self::hlsl_stem).
    #[must_use]
    pub fn from_hlsl_stem(s: &str) -> Option<Self> {
        Some(match s {
            "Unknown" => Self::Unknown,
            "Buffer" => Self::Buffer,
            "Texture1D" => Self::Texture1D,
            "Texture1DArray" => Self::Texture1DArray,
            "Texture2D" => Self::Texture2D,
            "Texture2DArray" => Self::Texture2DArray,
            "Texture2DMS" => Self::Texture2DMS,
            "Texture2DMSArray" => Self::Texture2DMSArray,
            "Texture3D" => Self::Texture3D,
            "TextureCube" => Self::TextureCube,
            "TextureCubeArray" => Self::TextureCubeArray,
            "BufferEx" => Self::BufferEx,
            _ => return None,
        })
    }
}

// The flags of a constant-buffer variable are another field with other bit
// meanings: there, bit `0x2` is `D3D_SVF_USED`, not a comparison sampler.

/// `D3D_SHADER_INPUT_FLAGS` — the flags field of a *resource binding*.
pub const SIF_USER_PACKED: u32 = 0x1;
/// Binding is a comparison sampler.
pub const SIF_COMPARISON_SAMPLER: u32 = 0x2;
/// Texture return-component bit 0. Together with bit 1 encodes (components − 1).
pub const SIF_TEXTURE_COMPONENT_0: u32 = 0x4;
/// Texture return-component bit 1.
pub const SIF_TEXTURE_COMPONENT_1: u32 = 0x8;
/// Both texture-component bits set → a 4-component return type.
pub const SIF_TEX_COMPONENTS: u32 = SIF_TEXTURE_COMPONENT_0 | SIF_TEXTURE_COMPONENT_1;
/// Binding is declared but not used by the shader.
pub const SIF_UNUSED: u32 = 0x10;

/// Sentinel value for unused texture/sampler start slots.
pub const SLOT_UNUSED: u32 = 0xFFFF_FFFF;

/// A shader resource binding (texture, sampler, cbuffer, UAV, etc.).
#[derive(Debug, Clone)]
pub struct ResourceBinding<'a> {
    /// Binding name.
    pub name: Cow<'a, str>,
    /// Resource type (0=cbuffer, 2=texture, 3=sampler, `4=uav_rwtyped`, …).
    pub input_type: u32,
    /// Return type for typed resources.
    pub return_type: u32,
    /// Resource dimension (1=buffer, 2=1d, 3=2d, …).
    pub dimension: u32,
    /// Number of samples (for multisampled resources).
    pub sample_count: u32,
    /// Register slot (e.g. `t0`, `s1`, `b2`).
    pub bind_point: u32,
    /// Number of contiguous registers bound.
    pub bind_count: u32,
    /// Binding flags (`D3D_SHADER_INPUT_FLAGS`: userPacked, comparisonSampler,
    /// texComp0/1, unused).
    pub flags: u32,
    /// Register space (SM5.1 binding records; zero for older layouts).
    pub space: u32,
    /// Resource range ID in shader bytecode (SM5.1; zero for older layouts).
    pub id: u32,
}

impl ResourceBinding<'_> {
    fn type_name(&self) -> &'static str {
        match ResourceInputType::from_u32(self.input_type) {
            Some(t) => t.name(),
            None => "unknown",
        }
    }

    fn dim_name(&self) -> &'static str {
        match ResourceDimension::from_u32(self.dimension) {
            Some(d) => d.name(),
            None => "NA",
        }
    }

    fn write_flags(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.flags == 0 {
            return Ok(());
        }
        let parts: &[(&str, u32)] = &[
            ("userPacked", SIF_USER_PACKED),
            ("comparisonSampler", SIF_COMPARISON_SAMPLER),
            ("texComp0", SIF_TEXTURE_COMPONENT_0),
            ("texComp1", SIF_TEXTURE_COMPONENT_1),
            ("unused", SIF_UNUSED),
        ];
        let mut first = true;
        let mut matched = false;
        for &(name, bit) in parts {
            if self.flags & bit != 0 {
                if !first {
                    f.write_str(";")?;
                }
                f.write_str(name)?;
                first = false;
                matched = true;
            }
        }
        if !matched {
            write!(f, "0x{:x}", self.flags)?;
        }
        Ok(())
    }

    /// Write the type, dimension, slot, bind count, and flags columns.
    fn fmt_columns(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{:<12} {:<8} {:<4} {:<5}",
            self.type_name(),
            self.dim_name(),
            self.bind_point,
            self.bind_count,
        )?;
        if self.flags != 0 {
            f.write_str(" ")?;
            self.write_flags(f)?;
        }
        Ok(())
    }
}

impl fmt::Display for ResourceBinding<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:<20} ", self.name)?;
        self.fmt_columns(f)
    }
}

impl fmt::Display for ResourceDef<'_> {
    /// Write the creator, the bindings and the constant buffers as a
    /// commented table, as `fxc /dumpbin` does.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if !self.creator.is_empty() {
            writeln!(f, "// Compiled with: {}", self.creator)?;
        }
        if !self.bindings.is_empty() {
            let width = column_width(self.bindings.iter().map(|binding| binding.name.len()));
            writeln!(f, "//")?;
            writeln!(f, "// Resource Bindings:")?;
            writeln!(
                f,
                "// {:<width$} {:<12} {:<8} {:<4} {:<5} Flags",
                "Name", "Type", "Dim", "Slot", "Count"
            )?;
            writeln!(
                f,
                "// {:-<width$} {:-<12} {:-<8} {:-<4} {:-<5} -----",
                "", "", "", "", ""
            )?;
            for binding in &self.bindings {
                write!(f, "// {:<width$} ", binding.name)?;
                binding.fmt_columns(f)?;
                writeln!(f)?;
            }
        }
        for buffer in &self.constant_buffers {
            let width = column_width(buffer.variables.iter().map(|variable| variable.name.len()));
            writeln!(f, "//")?;
            writeln!(f, "// cbuffer {} ({} bytes)", buffer.name, buffer.size)?;
            writeln!(f, "//   {:<width$} {:<6}  Size", "Name", "Offset")?;
            writeln!(f, "//   {:-<width$} {:-<6}  ----", "", "")?;
            for variable in &buffer.variables {
                writeln!(
                    f,
                    "//   {:<width$} {:<6}  {}",
                    variable.name, variable.offset, variable.size
                )?;
            }
        }
        writeln!(f, "//")
    }
}

/// The narrowest name column of a table: the longest name, and at least the
/// width of the heading `Name`.
fn column_width(lengths: impl Iterator<Item = usize>) -> usize {
    lengths.max().unwrap_or(0).max(NAME_HEADING_LEN)
}

/// The width of the heading `Name` of a name column.
const NAME_HEADING_LEN: usize = 4;
