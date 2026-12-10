//! The writer of an `RDEF` payload, which lays out the records and shares
//! the strings and the types as `fxc` does.

use alloc::collections::BTreeMap;
use alloc::string::String;
use alloc::vec::Vec;

use super::{
    CBufferDef, CHUNK, HEADER_LEN, RD11_LEN, ResourceBinding, ResourceDef, SLOT_UNUSED, TypeDesc,
    major_version,
};
use crate::chunks::{WORD_LEN, no_null, pad_words, require, reserved, wire_u16, wire_u32};
use crate::util::write_u32;
use crate::{ChunkWriteError, ChunkWriter};

/// The byte with which `fxc` pads the records of an `RDEF` to a word.
const FXC_PADDING: u8 = 0xAB;

/// Write `value` over the word at `position` of `out`.
fn patch_u32(out: &mut [u8], position: usize, value: u32) {
    out[position..position + WORD_LEN].copy_from_slice(&value.to_le_bytes());
}

/// Intern a null-terminated string into a single content-deduped pool,
/// appending it at the current end of `out` on first use.
fn intern(
    out: &mut Vec<u8>,
    pool: &mut BTreeMap<String, u32>,
    field: &'static str,
    s: &str,
) -> Result<u32, ChunkWriteError> {
    if let Some(&off) = pool.get(s) {
        return Ok(off);
    }
    no_null(CHUNK, field, s.as_bytes())?;
    let off = wire_u32(CHUNK, field, out.len())?;
    out.extend_from_slice(s.as_bytes());
    out.push(0);
    pool.insert(String::from(s), off);
    Ok(off)
}

/// Resolve a variable's type to a descriptor offset, reproducing fxc's sharing:
/// non-array types (`elements == 0`) are de-duplicated by value; array types
/// always get a fresh descriptor. Returns the assigned offset, placing the
/// type's name string + descriptor at the current cursor on first emission.
fn place_type<'a>(
    out: &mut Vec<u8>,
    pool: &mut BTreeMap<String, u32>,
    placed: &mut Vec<(TypeDesc<'a>, u32)>,
    member_pool: &mut Vec<(TypeDesc<'a>, u32)>,
    td: &TypeDesc<'a>,
    is_sm5: bool,
    dedup: bool,
) -> Result<u32, ChunkWriteError> {
    if dedup
        && td.elements == 0
        && let Some((_, off)) = placed.iter().find(|(t, _)| t == td)
    {
        return Ok(*off);
    }
    // Type name first (struct/object types reference an interned name string).
    let name_off = if td.name.is_empty() {
        0
    } else {
        intern(out, pool, "type.name", &td.name)?
    };
    // For struct types: lay out member names + member type descriptors, then
    // the member-descriptor array, before the struct descriptor itself.
    let member_off = if td.members.is_empty() {
        0u32
    } else {
        // Member type descriptors dedup in a pool shared across all structs,
        // but separate from top-level types (fxc never shares the two).
        let mut child_offsets = Vec::with_capacity(td.members.len());
        for m in &td.members {
            intern(out, pool, "member.name", &m.name)?;
            let mut nested: Vec<(TypeDesc<'_>, u32)> = Vec::new();
            child_offsets.push(place_type(
                out,
                pool,
                member_pool,
                &mut nested,
                &m.member_type,
                is_sm5,
                true,
            )?);
        }
        pad_words(out, FXC_PADDING);
        let moff = wire_u32(CHUNK, "type.members", out.len())?;
        for (m, child) in td.members.iter().zip(child_offsets) {
            let mn = intern(out, pool, "member.name", &m.name)?;
            write_u32(out, mn);
            write_u32(out, child);
            write_u32(out, m.offset);
        }
        moff
    };
    pad_words(out, FXC_PADDING);
    let off = wire_u32(CHUNK, "type", out.len())?;
    let member_count = wire_u16(CHUNK, "type.members", td.members.len())?;
    write_u32(out, u32::from(td.class) | (u32::from(td.var_type) << 16));
    write_u32(out, u32::from(td.rows) | (u32::from(td.columns) << 16));
    write_u32(
        out,
        u32::from(td.elements) | (u32::from(member_count) << 16),
    );
    write_u32(out, member_off);
    if is_sm5 {
        match &td.sm5_extra {
            Some(e) => {
                for x in e {
                    write_u32(out, *x);
                }
            }
            None => out.extend_from_slice(&[0u8; 16]),
        }
        write_u32(out, name_off);
    }
    if dedup {
        placed.push((td.clone(), off));
    }
    Ok(off)
}

#[derive(Default)]
struct RdefPools<'a> {
    binding_names: BTreeMap<String, u32>,
    variable_names: BTreeMap<String, u32>,
    default_values: BTreeMap<Vec<u8>, u32>,
    placed_types: Vec<(TypeDesc<'a>, u32)>,
    member_types: Vec<(TypeDesc<'a>, u32)>,
}

fn write_bindings(
    out: &mut Vec<u8>,
    names: &mut BTreeMap<String, u32>,
    bindings: &[ResourceBinding<'_>],
    stride: usize,
) -> Result<(), ChunkWriteError> {
    let mut name_positions = Vec::with_capacity(bindings.len());
    for binding in bindings {
        name_positions.push(out.len());
        write_u32(out, 0);
        write_u32(out, binding.input_type);
        write_u32(out, binding.return_type);
        write_u32(out, binding.dimension);
        write_u32(out, binding.sample_count);
        write_u32(out, binding.bind_point);
        write_u32(out, binding.bind_count);
        write_u32(out, binding.flags);
        if stride == 40 {
            write_u32(out, binding.space);
            write_u32(out, binding.id);
        } else {
            // A 32-byte binding stores no register space and no range ID.
            reserved(CHUNK, "binding.space", binding.space)?;
            reserved(CHUNK, "binding.id", binding.id)?;
        }
    }
    for (position, binding) in name_positions.into_iter().zip(bindings) {
        let offset = intern(out, names, "binding.name", &binding.name)?;
        patch_u32(out, position, offset);
    }
    Ok(())
}

fn write_constant_buffer_headers(
    out: &mut Vec<u8>,
    names: &mut BTreeMap<String, u32>,
    buffers: &[CBufferDef<'_>],
    section_position: usize,
) -> Result<Vec<usize>, ChunkWriteError> {
    if !buffers.is_empty() {
        pad_words(out, FXC_PADDING);
    }
    let section_offset = if buffers.is_empty() {
        0
    } else {
        wire_u32(CHUNK, "constant_buffers", out.len())?
    };
    patch_u32(out, section_position, section_offset);

    let mut name_positions = Vec::with_capacity(buffers.len());
    let mut variable_positions = Vec::with_capacity(buffers.len());
    for buffer in buffers {
        name_positions.push(out.len());
        write_u32(out, 0);
        write_u32(out, wire_u32(CHUNK, "variables", buffer.variables.len())?);
        variable_positions.push(out.len());
        write_u32(out, 0);
        write_u32(out, buffer.size);
        write_u32(out, buffer.flags);
        write_u32(out, buffer.cb_type);
    }
    for (position, buffer) in name_positions.into_iter().zip(buffers) {
        let offset = intern(out, names, "constant_buffer.name", &buffer.name)?;
        patch_u32(out, position, offset);
    }
    Ok(variable_positions)
}

fn write_variable_sections<'a>(
    out: &mut Vec<u8>,
    pools: &mut RdefPools<'a>,
    buffers: &[CBufferDef<'a>],
    section_positions: &[usize],
    is_sm5: bool,
) -> Result<(), ChunkWriteError> {
    for (buffer, &section_position) in buffers.iter().zip(section_positions) {
        pad_words(out, FXC_PADDING);
        let section_offset = wire_u32(CHUNK, "variables", out.len())?;
        patch_u32(out, section_position, section_offset);

        let mut name_positions = Vec::with_capacity(buffer.variables.len());
        let mut type_positions = Vec::with_capacity(buffer.variables.len());
        let mut default_positions = Vec::with_capacity(buffer.variables.len());
        for variable in &buffer.variables {
            name_positions.push(out.len());
            write_u32(out, 0);
            write_u32(out, variable.offset);
            write_u32(out, variable.size);
            write_u32(out, variable.flags);
            type_positions.push(out.len());
            write_u32(out, 0);
            default_positions.push(out.len());
            write_u32(out, 0);
            if is_sm5 {
                write_u32(out, variable.texture_start.unwrap_or(SLOT_UNUSED));
                write_u32(out, variable.texture_size.unwrap_or(0));
                write_u32(out, variable.sampler_start.unwrap_or(SLOT_UNUSED));
                write_u32(out, variable.sampler_size.unwrap_or(0));
            }
        }
        write_variable_data(
            out,
            pools,
            buffer,
            &name_positions,
            &type_positions,
            &default_positions,
            is_sm5,
        )?;
    }
    Ok(())
}

fn write_variable_data<'a>(
    out: &mut Vec<u8>,
    pools: &mut RdefPools<'a>,
    buffer: &CBufferDef<'a>,
    name_positions: &[usize],
    type_positions: &[usize],
    default_positions: &[usize],
    is_sm5: bool,
) -> Result<(), ChunkWriteError> {
    for (index, variable) in buffer.variables.iter().enumerate() {
        let name_offset = intern(
            out,
            &mut pools.variable_names,
            "variable.name",
            &variable.name,
        )?;
        patch_u32(out, name_positions[index], name_offset);
        let type_offset = place_type(
            out,
            &mut pools.variable_names,
            &mut pools.placed_types,
            &mut pools.member_types,
            &variable.var_type,
            is_sm5,
            buffer.cb_type == 0,
        )?;
        patch_u32(out, type_positions[index], type_offset);
        let default_position = default_positions[index];
        if variable.default_value.is_empty() {
            patch_u32(out, default_position, 0);
        } else if let Some(&offset) = pools.default_values.get(variable.default_value.as_ref()) {
            patch_u32(out, default_position, offset);
        } else {
            pad_words(out, FXC_PADDING);
            let offset = wire_u32(CHUNK, "variable.default_value", out.len())?;
            out.extend_from_slice(&variable.default_value);
            pools
                .default_values
                .insert(variable.default_value.to_vec(), offset);
            patch_u32(out, default_position, offset);
        }
    }
    Ok(())
}

/// Serialize an `RDEF` payload in the layout of `fxc`.
pub(super) fn canonical(rdef: &ResourceDef<'_>) -> Result<Vec<u8>, ChunkWriteError> {
    let is_sm5 = major_version(rdef.target_version) >= 5;
    require(
        CHUNK,
        "rd11",
        is_sm5 == rdef.rd11.is_some(),
        "a shader model 5 chunk has an RD11 header, and only such a chunk",
    )?;
    let rd11_len = if rdef.rd11.is_some() { RD11_LEN } else { 0 };
    let binding_stride = match rdef.rd11 {
        None => 32,
        Some(header) => {
            require(
                CHUNK,
                "rd11",
                header.has_rd11_sizes(),
                "the RD11 header states the sizes of the RD11 layout",
            )?;
            if header.resource_binding_stride == 40 {
                40
            } else {
                32
            }
        }
    };
    let mut out: Vec<u8> = Vec::new();
    let mut pools = RdefPools::default();

    write_u32(
        &mut out,
        wire_u32(CHUNK, "constant_buffers", rdef.constant_buffers.len())?,
    );
    let buffer_section_position = out.len();
    write_u32(&mut out, 0);
    write_u32(&mut out, wire_u32(CHUNK, "bindings", rdef.bindings.len())?);
    write_u32(
        &mut out,
        wire_u32(CHUNK, "bindings", HEADER_LEN + rd11_len)?,
    );
    write_u32(&mut out, rdef.target_version);
    write_u32(&mut out, rdef.compile_flags);
    let creator_position = out.len();
    write_u32(&mut out, 0);
    if let Some(rd11) = rdef.rd11 {
        for value in rd11.to_words() {
            write_u32(&mut out, value);
        }
    }

    write_bindings(
        &mut out,
        &mut pools.binding_names,
        &rdef.bindings,
        binding_stride,
    )?;
    let variable_positions = write_constant_buffer_headers(
        &mut out,
        &mut pools.binding_names,
        &rdef.constant_buffers,
        buffer_section_position,
    )?;
    write_variable_sections(
        &mut out,
        &mut pools,
        &rdef.constant_buffers,
        &variable_positions,
        is_sm5,
    )?;
    let creator_offset = intern(
        &mut out,
        &mut pools.variable_names,
        "creator",
        &rdef.creator,
    )?;
    patch_u32(&mut out, creator_position, creator_offset);
    pad_words(&mut out, FXC_PADDING);
    Ok(out)
}

impl ChunkWriter for ResourceDef<'_> {
    fn fourcc(&self) -> [u8; 4] {
        CHUNK
    }

    fn write_payload(&self) -> Result<Vec<u8>, ChunkWriteError> {
        let canonical = canonical(self)?;
        Ok(match &self.original {
            Some(original) => original.write(canonical),
            None => canonical,
        })
    }
}
