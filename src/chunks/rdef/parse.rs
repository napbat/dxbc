//! Strict parser for the versioned RDEF binary layout.

use alloc::borrow::Cow;
use alloc::vec::Vec;

use crate::util::{read_cstring_checked, read_u32};

use super::write::write_rdef_canonical;
use super::{
    CBufferDef, CBufferVariable, MemberDesc, Rd11Header, ResourceBinding, ResourceDef,
    ResourceDimension, ResourceInputType, TypeDesc,
};

fn record_base(data: &[u8], offset: usize, index: usize, stride: usize) -> Option<usize> {
    let base = offset.checked_add(index.checked_mul(stride)?)?;
    let end = base.checked_add(stride)?;
    (end <= data.len()).then_some(base)
}

#[derive(Clone, Copy)]
struct RdefLayout {
    constant_buffer_stride: usize,
    resource_binding_stride: usize,
    variable_stride: usize,
    type_stride: usize,
    member_stride: usize,
    is_sm5: bool,
}

fn parse_bindings(
    data: &[u8],
    count: usize,
    offset: usize,
    stride: usize,
) -> Option<Vec<ResourceBinding<'_>>> {
    if stride < 32 || !stride.is_multiple_of(4) || matches!(stride, 33..=39) {
        return None;
    }
    let mut bindings = Vec::new();
    for index in 0..count {
        let base = record_base(data, offset, index, stride)?;
        let name_offset = usize::try_from(read_u32(data, base)?).ok()?;
        let input_type = read_u32(data, base + 4)?;
        let dimension = read_u32(data, base + 12)?;
        let flags = read_u32(data, base + 28)?;
        if ResourceInputType::from_u32(input_type).is_none()
            || ResourceDimension::from_u32(dimension).is_none()
            || flags & !0x1f != 0
        {
            return None;
        }
        bindings.push(ResourceBinding {
            name: Cow::Borrowed(read_cstring_checked(data, name_offset)?),
            input_type,
            return_type: read_u32(data, base + 8)?,
            dimension,
            sample_count: read_u32(data, base + 16)?,
            bind_point: read_u32(data, base + 20)?,
            bind_count: read_u32(data, base + 24)?,
            flags,
            space: if stride >= 40 {
                read_u32(data, base + 32)?
            } else {
                0
            },
            id: if stride >= 40 {
                read_u32(data, base + 36)?
            } else {
                0
            },
        });
    }
    Some(bindings)
}

fn parse_variables(
    data: &[u8],
    count: usize,
    offset: usize,
    layout: RdefLayout,
) -> Option<Vec<CBufferVariable<'_>>> {
    if layout.variable_stride < if layout.is_sm5 { 40 } else { 24 }
        || !layout.variable_stride.is_multiple_of(4)
    {
        return None;
    }
    let mut variables = Vec::new();
    for index in 0..count {
        let base = record_base(data, offset, index, layout.variable_stride)?;
        let name_offset = usize::try_from(read_u32(data, base)?).ok()?;
        let variable_offset = read_u32(data, base + 4)?;
        let size = read_u32(data, base + 8)?;
        let flags = read_u32(data, base + 12)?;
        let type_offset = usize::try_from(read_u32(data, base + 16)?).ok()?;
        let default_offset = usize::try_from(read_u32(data, base + 20)?).ok()?;
        let (texture_start, texture_size, sampler_start, sampler_size) = if layout.is_sm5 {
            (
                Some(read_u32(data, base + 24)?),
                Some(read_u32(data, base + 28)?),
                Some(read_u32(data, base + 32)?),
                Some(read_u32(data, base + 36)?),
            )
        } else {
            (None, None, None, None)
        };
        let default_value = if default_offset == 0 {
            Cow::Borrowed(&[][..])
        } else {
            let default_size = usize::try_from(size).ok()?;
            let default_end = default_offset.checked_add(default_size)?;
            Cow::Borrowed(data.get(default_offset..default_end)?)
        };
        let mut path = Vec::new();
        variables.push(CBufferVariable {
            name: Cow::Borrowed(read_cstring_checked(data, name_offset)?),
            offset: variable_offset,
            size,
            flags,
            var_type: parse_type_desc(data, type_offset, layout, &mut path, 0)?,
            default_value,
            texture_start,
            texture_size,
            sampler_start,
            sampler_size,
        });
    }
    Some(variables)
}

fn parse_constant_buffers(
    data: &[u8],
    count: usize,
    offset: usize,
    layout: RdefLayout,
) -> Option<Vec<CBufferDef<'_>>> {
    if layout.constant_buffer_stride < 24 || !layout.constant_buffer_stride.is_multiple_of(4) {
        return None;
    }
    let mut buffers = Vec::new();
    for index in 0..count {
        let base = record_base(data, offset, index, layout.constant_buffer_stride)?;
        let name_offset = usize::try_from(read_u32(data, base)?).ok()?;
        let variable_count = usize::try_from(read_u32(data, base + 4)?).ok()?;
        let variable_offset = usize::try_from(read_u32(data, base + 8)?).ok()?;
        let size = read_u32(data, base + 12)?;
        let flags = read_u32(data, base + 16)?;
        let buffer_type = read_u32(data, base + 20)?;
        let variables = parse_variables(data, variable_count, variable_offset, layout)?;
        buffers.push(CBufferDef {
            name: Cow::Borrowed(read_cstring_checked(data, name_offset)?),
            variables,
            size,
            flags,
            cb_type: buffer_type,
        });
    }
    Some(buffers)
}

/// Parse an RDEF chunk.
///
/// RDEF header layout (28 bytes):
///   0: u32 `constant_buffer_count`
///   4: u32 `constant_buffer_offset`
///   8: u32 `bound_resource_count`
///  12: u32 `bound_resource_offset`
///  16: u32 `target_version`  (minor | major<<8 | type<<16)
///  20: u32 flags
///  24: u32 `creator_offset`
#[must_use]
pub fn parse_rdef(data: &[u8]) -> Option<ResourceDef<'_>> {
    if data.len() < 28 {
        return None;
    }

    let cb_count = usize::try_from(read_u32(data, 0)?).ok()?;
    let cb_offset = usize::try_from(read_u32(data, 4)?).ok()?;
    let binding_count = usize::try_from(read_u32(data, 8)?).ok()?;
    let binding_offset = usize::try_from(read_u32(data, 12)?).ok()?;
    let target_version = read_u32(data, 16)?;
    let compile_flags = read_u32(data, 20)?;

    // SM5 uses 40-byte variable descriptors; SM4 uses 24-byte.
    let major_version = (target_version >> 8) & 0xFF;
    let is_sm5 = major_version == 5;
    if !matches!(major_version, 4 | 5) {
        return None;
    }

    // Creator string (at offset 24 in the RDEF header)
    let creator_off = usize::try_from(read_u32(data, 24)?).ok()?;
    let creator = Cow::Borrowed(read_cstring_checked(data, creator_off)?);

    // SM5 has an RD11 sub-header (8 u32s = 32 bytes) after the main header.
    let rd11 = if is_sm5 {
        if data.len() < 60 {
            return None;
        }
        let mut words = [0u32; 8];
        for (index, word) in words.iter_mut().enumerate() {
            *word = read_u32(data, 28 + index * 4)?;
        }
        let header = Rd11Header::from_words(words);
        if !matches!(header.identifier, 0x3131_4452 | 0x2544_1313)
            || header.header_size != 60
            || header.constant_buffer_stride != 24
            || !matches!(header.resource_binding_stride, 32 | 40)
            || header.variable_stride != 40
            || header.type_stride != 36
            || header.member_stride != 12
        {
            return None;
        }
        Some(header)
    } else {
        None
    };

    let layout = match rd11 {
        None => RdefLayout {
            constant_buffer_stride: 24,
            resource_binding_stride: 32,
            variable_stride: 24,
            type_stride: 16,
            member_stride: 12,
            is_sm5: false,
        },
        Some(header) => RdefLayout {
            constant_buffer_stride: usize::try_from(header.constant_buffer_stride).ok()?,
            resource_binding_stride: usize::try_from(header.resource_binding_stride).ok()?,
            variable_stride: usize::try_from(header.variable_stride).ok()?,
            type_stride: usize::try_from(header.type_stride).ok()?,
            member_stride: usize::try_from(header.member_stride).ok()?,
            is_sm5: true,
        },
    };

    let bindings = parse_bindings(
        data,
        binding_count,
        binding_offset,
        layout.resource_binding_stride,
    )?;
    let constant_buffers = parse_constant_buffers(data, cb_count, cb_offset, layout)?;

    let mut resource_def = ResourceDef {
        constant_buffers,
        bindings,
        creator,
        target_version,
        compile_flags,
        rd11,
        original_data: None,
        original_canonical: None,
    };
    // The parser checks the rules of the writer, so a parsed value always
    // writes. A value that does not write is no valid chunk.
    resource_def.original_canonical = Some(write_rdef_canonical(&resource_def).ok()?);
    resource_def.original_data = Some(Cow::Borrowed(data));
    Some(resource_def)
}

/// Parse a type descriptor at `offset` within the RDEF chunk data.
fn parse_type_desc<'a>(
    data: &'a [u8],
    offset: usize,
    layout: RdefLayout,
    path: &mut Vec<usize>,
    depth: usize,
) -> Option<TypeDesc<'a>> {
    if depth > 64 || path.contains(&offset) {
        return None;
    }
    let end = offset.checked_add(layout.type_stride)?;
    if end > data.len() {
        return None;
    }
    path.push(offset);
    let class_type = read_u32(data, offset)?;
    let rows_cols = read_u32(data, offset + 4)?;
    let elems_members = read_u32(data, offset + 8)?;
    let member_offset = usize::try_from(read_u32(data, offset + 12)?).ok()?;

    let class = (class_type & 0xFFFF) as u16;
    let var_type = (class_type >> 16) as u16;
    let rows = (rows_cols & 0xFFFF) as u16;
    let columns = (rows_cols >> 16) as u16;
    let elements = (elems_members & 0xFFFF) as u16;
    let member_count = (elems_members >> 16) as u16;

    let sm5_extra = if layout.is_sm5 {
        Some([
            read_u32(data, offset + 16)?,
            read_u32(data, offset + 20)?,
            read_u32(data, offset + 24)?,
            read_u32(data, offset + 28)?,
        ])
    } else {
        None
    };

    // Parse member descriptors (12 bytes each: name_off, type_off, byte_offset)
    let mut members = Vec::new();
    if member_count > 0 {
        for member_index in 0..usize::from(member_count) {
            let mbase = record_base(data, member_offset, member_index, layout.member_stride)?;
            let mname_off = usize::try_from(read_u32(data, mbase)?).ok()?;
            let mtype_off = usize::try_from(read_u32(data, mbase + 4)?).ok()?;
            let moffset = read_u32(data, mbase + 8)?;
            members.push(MemberDesc {
                name: Cow::Borrowed(read_cstring_checked(data, mname_off)?),
                member_type: parse_type_desc(data, mtype_off, layout, path, depth + 1)?,
                offset: moffset,
            });
        }
    }

    // SM5: name offset comes after the 4 unknowns in the type descriptor body
    let name = if layout.is_sm5 {
        let name_offset = usize::try_from(read_u32(data, offset + 32)?).ok()?;
        if name_offset == 0 {
            Cow::Borrowed("")
        } else {
            Cow::Borrowed(read_cstring_checked(data, name_offset)?)
        }
    } else {
        Cow::Borrowed("")
    };

    let result = TypeDesc {
        class,
        var_type,
        rows,
        columns,
        elements,
        members,
        sm5_extra,
        name,
    };
    path.pop();
    Some(result)
}
