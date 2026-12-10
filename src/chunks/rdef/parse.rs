//! The parser of an `RDEF` payload.

use alloc::borrow::Cow;
use alloc::vec::Vec;

use super::write::canonical;
use super::{
    CBufferDef, CBufferVariable, CHUNK, HEADER_LEN, MemberDesc, RD11_LEN, Rd11Header,
    ResourceBinding, ResourceDef, ResourceDimension, ResourceInputType, TypeDesc, major_version,
};
use crate::ChunkParseError;
use crate::chunks::{Original, Reader, WORD_LEN};
use crate::util::widen;

/// The identifiers of the RD11 header that `fxc` writes: `RD11` and the
/// variant of the Direct3D 11 effects compiler.
const RD11_IDENTIFIERS: [u32; 2] = [0x3131_4452, 0x2544_1313];

/// The deepest nesting of member types that the parser follows. `fxc`
/// nests a struct type once per level of the HLSL source, so real shaders
/// stay far below this bound; it stops a crafted chain of types from
/// exhausting the stack.
const MAX_TYPE_DEPTH: usize = 64;

/// The bits of the input flags of a resource binding (`D3D_SHADER_INPUT_FLAGS`).
const BINDING_FLAG_BITS: u32 = 0x1f;

/// The record sizes of one RDEF layout, in bytes.
#[derive(Clone, Copy)]
struct Layout {
    constant_buffer_stride: usize,
    resource_binding_stride: usize,
    variable_stride: usize,
    type_stride: usize,
    member_stride: usize,
    is_sm5: bool,
}

impl Layout {
    /// The Shader Model 4 layout, which has no RD11 header.
    const SM4: Self = Self {
        constant_buffer_stride: 24,
        resource_binding_stride: 32,
        variable_stride: 24,
        type_stride: 16,
        member_stride: 12,
        is_sm5: false,
    };

    /// The Shader Model 5 layout with the resource binding stride of its
    /// RD11 header.
    const fn sm5(resource_binding_stride: usize) -> Self {
        Self {
            constant_buffer_stride: 24,
            resource_binding_stride,
            variable_stride: 40,
            type_stride: 36,
            member_stride: 12,
            is_sm5: true,
        }
    }
}

/// Check that `count` records of `stride` bytes from `offset` fit in the
/// payload. An empty array fits at any offset: `fxc` leaves the offset of an
/// empty array as it is.
fn records(
    reader: Reader<'_>,
    field: &'static str,
    offset: usize,
    count: usize,
    stride: usize,
) -> Result<(), ChunkParseError> {
    if count != 0 {
        reader.records(field, offset, count, stride)?;
    }
    Ok(())
}

impl<'a> ResourceDef<'a> {
    /// Parse an `RDEF` payload.
    ///
    /// # Errors
    ///
    /// Returns [`ChunkParseError::Truncated`] when a header, a record, a
    /// string or a default value does not fit,
    /// [`ChunkParseError::Unsupported`] when the target version is neither
    /// Shader Model 4 nor 5 or the RD11 identifier is unknown, and
    /// [`ChunkParseError::Invalid`] when a field breaks a rule of the
    /// format.
    pub fn parse(data: &'a [u8]) -> Result<Self, ChunkParseError> {
        let reader = Reader::new(CHUNK, data);
        let cb_count = reader.size("constant buffer count", 0)?;
        let cb_offset = reader.size("constant buffer offset", 4)?;
        let binding_count = reader.size("resource binding count", 8)?;
        let binding_offset = reader.size("resource binding offset", 12)?;
        let target_version = reader.u32("target version", 16)?;
        let compile_flags = reader.u32("compile flags", 20)?;
        let creator_offset = reader.size("creator offset", 24)?;

        let major_version = major_version(target_version);
        if !matches!(major_version, 4 | 5) {
            return Err(reader.unsupported("target version", u64::from(major_version)));
        }
        let creator = Cow::Borrowed(reader.c_str("creator", creator_offset)?);

        let rd11 = if major_version == 5 {
            Some(parse_rd11(reader)?)
        } else {
            None
        };
        let layout = match rd11 {
            None => Layout::SM4,
            Some(header) if header.resource_binding_stride == 40 => Layout::sm5(40),
            Some(_) => Layout::sm5(32),
        };

        let bindings = parse_bindings(reader, binding_count, binding_offset, layout)?;
        let constant_buffers = parse_constant_buffers(reader, cb_count, cb_offset, layout)?;

        let mut resource_def = ResourceDef {
            constant_buffers,
            bindings,
            creator,
            target_version,
            compile_flags,
            rd11,
            original: None,
        };
        resource_def.original = Some(Original::new(&reader, canonical(&resource_def))?);
        Ok(resource_def)
    }
}

/// Parse the RD11 header of a Shader Model 5 RDEF and check that it states
/// the sizes of the RD11 layout.
fn parse_rd11(reader: Reader<'_>) -> Result<Rd11Header, ChunkParseError> {
    let bytes = reader.bytes("RD11 header", HEADER_LEN, RD11_LEN)?;
    let mut words = [0u32; 8];
    for (word, chunk) in words.iter_mut().zip(bytes.as_chunks::<WORD_LEN>().0) {
        *word = u32::from_le_bytes(*chunk);
    }
    let header = Rd11Header::from_words(words);
    if !RD11_IDENTIFIERS.contains(&header.identifier) {
        return Err(reader.unsupported("RD11 identifier", u64::from(header.identifier)));
    }
    if !header.has_rd11_sizes() {
        return Err(reader.invalid(
            "RD11 header",
            "a size or a stride differs from the RD11 layout",
        ));
    }
    Ok(header)
}

fn parse_bindings(
    reader: Reader<'_>,
    count: usize,
    offset: usize,
    layout: Layout,
) -> Result<Vec<ResourceBinding<'_>>, ChunkParseError> {
    let stride = layout.resource_binding_stride;
    records(reader, "resource bindings", offset, count, stride)?;
    let mut bindings = Vec::with_capacity(count);
    for record in 0..count {
        let base = offset + record * stride;
        let name_offset = reader.size("resource binding name offset", base)?;
        let input_type = reader.u32("resource input type", base + 4)?;
        let dimension = reader.u32("resource dimension", base + 12)?;
        let flags = reader.u32("resource binding flags", base + 28)?;
        if ResourceInputType::from_u32(input_type).is_none() {
            return Err(reader.unsupported("resource input type", u64::from(input_type)));
        }
        if ResourceDimension::from_u32(dimension).is_none() {
            return Err(reader.unsupported("resource dimension", u64::from(dimension)));
        }
        if flags & !BINDING_FLAG_BITS != 0 {
            return Err(reader.invalid(
                "resource binding flags",
                "the flags set a bit that names no input flag",
            ));
        }
        let (space, id) = if stride >= 40 {
            (
                reader.u32("register space", base + 32)?,
                reader.u32("resource id", base + 36)?,
            )
        } else {
            (0, 0)
        };
        bindings.push(ResourceBinding {
            name: Cow::Borrowed(reader.c_str("resource binding name", name_offset)?),
            input_type,
            return_type: reader.u32("resource return type", base + 8)?,
            dimension,
            sample_count: reader.u32("sample count", base + 16)?,
            bind_point: reader.u32("bind point", base + 20)?,
            bind_count: reader.u32("bind count", base + 24)?,
            flags,
            space,
            id,
        });
    }
    Ok(bindings)
}

fn parse_variables(
    reader: Reader<'_>,
    count: usize,
    offset: usize,
    layout: Layout,
) -> Result<Vec<CBufferVariable<'_>>, ChunkParseError> {
    let stride = layout.variable_stride;
    records(reader, "variables", offset, count, stride)?;
    let mut variables = Vec::with_capacity(count);
    for record in 0..count {
        let base = offset + record * stride;
        let name_offset = reader.size("variable name offset", base)?;
        let size = reader.u32("variable size", base + 8)?;
        let type_offset = reader.size("variable type offset", base + 16)?;
        let default_offset = reader.size("default value offset", base + 20)?;
        let (texture_start, texture_size, sampler_start, sampler_size) = if layout.is_sm5 {
            (
                Some(reader.u32("texture start", base + 24)?),
                Some(reader.u32("texture size", base + 28)?),
                Some(reader.u32("sampler start", base + 32)?),
                Some(reader.u32("sampler size", base + 36)?),
            )
        } else {
            (None, None, None, None)
        };
        let default_value = if default_offset == 0 {
            &[][..]
        } else {
            reader.bytes("default value", default_offset, widen(size))?
        };
        let mut path = Vec::new();
        variables.push(CBufferVariable {
            name: Cow::Borrowed(reader.c_str("variable name", name_offset)?),
            offset: reader.u32("variable offset", base + 4)?,
            size,
            flags: reader.u32("variable flags", base + 12)?,
            var_type: parse_type_desc(reader, type_offset, layout, &mut path)?,
            default_value: Cow::Borrowed(default_value),
            texture_start,
            texture_size,
            sampler_start,
            sampler_size,
        });
    }
    Ok(variables)
}

fn parse_constant_buffers(
    reader: Reader<'_>,
    count: usize,
    offset: usize,
    layout: Layout,
) -> Result<Vec<CBufferDef<'_>>, ChunkParseError> {
    let stride = layout.constant_buffer_stride;
    records(reader, "constant buffers", offset, count, stride)?;
    let mut buffers = Vec::with_capacity(count);
    for record in 0..count {
        let base = offset + record * stride;
        let name_offset = reader.size("constant buffer name offset", base)?;
        let variable_count = reader.size("variable count", base + 4)?;
        let variable_offset = reader.size("variable offset", base + 8)?;
        let size = reader.u32("constant buffer size", base + 12)?;
        let flags = reader.u32("constant buffer flags", base + 16)?;
        let buffer_type = reader.u32("constant buffer type", base + 20)?;
        let variables = parse_variables(reader, variable_count, variable_offset, layout)?;
        buffers.push(CBufferDef {
            name: Cow::Borrowed(reader.c_str("constant buffer name", name_offset)?),
            variables,
            size,
            flags,
            cb_type: buffer_type,
        });
    }
    Ok(buffers)
}

/// Parse a type descriptor at `offset`. `path` holds the offsets of the
/// types that contain it, so a type that contains itself is an error.
fn parse_type_desc<'a>(
    reader: Reader<'a>,
    offset: usize,
    layout: Layout,
    path: &mut Vec<usize>,
) -> Result<TypeDesc<'a>, ChunkParseError> {
    if path.len() > MAX_TYPE_DEPTH {
        return Err(reader.invalid("member type offset", "the types nest deeper than 64 levels"));
    }
    if path.contains(&offset) {
        return Err(reader.invalid("member type offset", "a type contains itself"));
    }
    reader.bytes("type", offset, layout.type_stride)?;
    path.push(offset);
    let [class, var_type] = halves(reader.u32("type class", offset)?);
    let [rows, columns] = halves(reader.u32("type rows and columns", offset + 4)?);
    let [elements, member_count] = halves(reader.u32("type elements and members", offset + 8)?);
    let member_offset = reader.size("member offset", offset + 12)?;

    let sm5_extra = if layout.is_sm5 {
        Some([
            reader.u32("type extra", offset + 16)?,
            reader.u32("type extra", offset + 20)?,
            reader.u32("type extra", offset + 24)?,
            reader.u32("type extra", offset + 28)?,
        ])
    } else {
        None
    };

    // Member descriptors: name offset, type offset, byte offset.
    let member_count = usize::from(member_count);
    let stride = layout.member_stride;
    records(reader, "members", member_offset, member_count, stride)?;
    let mut members = Vec::with_capacity(member_count);
    for member in 0..member_count {
        let base = member_offset + member * stride;
        let name_offset = reader.size("member name offset", base)?;
        let type_offset = reader.size("member type offset", base + 4)?;
        members.push(MemberDesc {
            name: Cow::Borrowed(reader.c_str("member name", name_offset)?),
            member_type: parse_type_desc(reader, type_offset, layout, path)?,
            offset: reader.u32("member byte offset", base + 8)?,
        });
    }

    // SM5: the name offset follows the four extra dwords.
    let name = if layout.is_sm5 {
        let name_offset = reader.size("type name offset", offset + 32)?;
        if name_offset == 0 {
            ""
        } else {
            reader.c_str("type name", name_offset)?
        }
    } else {
        ""
    };

    path.pop();
    Ok(TypeDesc {
        class,
        var_type,
        rows,
        columns,
        elements,
        members,
        sm5_extra,
        name: Cow::Borrowed(name),
    })
}

/// Split a dword into its low and its high 16 bits.
fn halves(value: u32) -> [u16; 2] {
    let [b0, b1, b2, b3] = value.to_le_bytes();
    [u16::from_le_bytes([b0, b1]), u16::from_le_bytes([b2, b3])]
}
