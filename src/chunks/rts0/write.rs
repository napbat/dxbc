//! The writer of an `RTS0` payload.

use alloc::vec::Vec;

use super::CHUNK;
use super::types::{
    DescriptorRange, HEADER_LEN, PARAMETER_LEN, ROOT_DESCRIPTOR_VALID_FLAGS,
    ROOT_SIGNATURE_VALID_FLAGS, RootParameterType, RootSignature, RootSignatureVersion,
    valid_descriptor_flags, valid_static_sampler,
};
use crate::chunks::{require, sized, wire_u32};
use crate::util::write_u32;
use crate::{ChunkWriteError, ChunkWriter};

fn checked_add(field: &'static str, left: usize, right: usize) -> Result<usize, ChunkWriteError> {
    sized(CHUNK, field, left.checked_add(right))
}

fn table_size(field: &'static str, count: usize, stride: usize) -> Result<usize, ChunkWriteError> {
    sized(CHUNK, field, count.checked_mul(stride))
}

struct Layout {
    payload_offsets: Vec<usize>,
    samplers_offset: usize,
    total_size: usize,
}

fn serialized_layout(root: &RootSignature) -> Result<Layout, ChunkWriteError> {
    let range_stride = root.version.range_stride();
    let descriptor_stride = root.version.descriptor_stride();
    let payloads_start = checked_add(
        "parameters",
        HEADER_LEN,
        table_size("parameters", root.parameters.len(), PARAMETER_LEN)?,
    )?;
    let mut payload_offsets = Vec::with_capacity(root.parameters.len());
    let mut next_offset = payloads_start;
    for parameter in &root.parameters {
        payload_offsets.push(next_offset);
        let payload_size = match &parameter.param_type {
            RootParameterType::DescriptorTable { ranges } => checked_add(
                "ranges",
                8,
                table_size("ranges", ranges.len(), range_stride)?,
            )?,
            RootParameterType::Constants32Bit { .. } => 12,
            RootParameterType::Cbv { .. }
            | RootParameterType::Srv { .. }
            | RootParameterType::Uav { .. } => descriptor_stride,
        };
        next_offset = checked_add("parameters", next_offset, payload_size)?;
    }
    let sampler_stride = root.version.sampler_stride();
    let total_size = checked_add(
        "static_samplers",
        next_offset,
        table_size(
            "static_samplers",
            root.static_samplers.len(),
            sampler_stride,
        )?,
    )?;
    Ok(Layout {
        payload_offsets,
        samplers_offset: next_offset,
        total_size,
    })
}

fn parameter_type_tag(parameter: &RootParameterType) -> u32 {
    match parameter {
        RootParameterType::DescriptorTable { .. } => 0,
        RootParameterType::Constants32Bit { .. } => 1,
        RootParameterType::Cbv { .. } => 2,
        RootParameterType::Srv { .. } => 3,
        RootParameterType::Uav { .. } => 4,
    }
}

fn write_parameter_headers(
    root: &RootSignature,
    layout: &Layout,
    out: &mut Vec<u8>,
) -> Result<(), ChunkWriteError> {
    for (parameter, &payload_offset) in root.parameters.iter().zip(&layout.payload_offsets) {
        write_u32(out, parameter_type_tag(&parameter.param_type));
        write_u32(out, parameter.visibility as u32);
        write_u32(out, wire_u32(CHUNK, "parameters", payload_offset)?);
    }
    Ok(())
}

fn write_descriptor_ranges(
    version: RootSignatureVersion,
    ranges: &[DescriptorRange],
    out: &mut Vec<u8>,
) -> Result<(), ChunkWriteError> {
    write_u32(out, wire_u32(CHUNK, "ranges", ranges.len())?);
    let ranges_offset = checked_add("ranges", out.len(), 4)?;
    write_u32(out, wire_u32(CHUNK, "ranges", ranges_offset)?);
    for range in ranges {
        require(
            CHUNK,
            "range.flags",
            valid_descriptor_flags(range.range_type, range.flags),
            "the flags are not valid for the range type",
        )?;
        if !version.has_descriptor_flags() {
            require(
                CHUNK,
                "range.flags",
                range.flags == 0,
                "version 1.0 stores no range flags",
            )?;
        }
        write_u32(out, range.range_type as u32);
        write_u32(out, range.descriptor_count);
        write_u32(out, range.base_shader_register);
        write_u32(out, range.register_space);
        if version.has_descriptor_flags() {
            write_u32(out, range.flags);
        }
        write_u32(out, range.offset_in_descriptors_from_table_start);
    }
    Ok(())
}

fn write_parameter_payloads(
    root: &RootSignature,
    out: &mut Vec<u8>,
) -> Result<(), ChunkWriteError> {
    for parameter in &root.parameters {
        match &parameter.param_type {
            RootParameterType::DescriptorTable { ranges } => {
                write_descriptor_ranges(root.version, ranges, out)?;
            }
            RootParameterType::Constants32Bit {
                register,
                space,
                value_count,
            } => {
                write_u32(out, *register);
                write_u32(out, *space);
                write_u32(out, *value_count);
            }
            RootParameterType::Cbv {
                register,
                space,
                flags,
            }
            | RootParameterType::Srv {
                register,
                space,
                flags,
            }
            | RootParameterType::Uav {
                register,
                space,
                flags,
            } => {
                require(
                    CHUNK,
                    "parameter.flags",
                    flags & !ROOT_DESCRIPTOR_VALID_FLAGS == 0,
                    "the root-descriptor flags are not valid",
                )?;
                if !root.version.has_descriptor_flags() {
                    require(
                        CHUNK,
                        "parameter.flags",
                        *flags == 0,
                        "version 1.0 stores no descriptor flags",
                    )?;
                }
                write_u32(out, *register);
                write_u32(out, *space);
                if root.version.has_descriptor_flags() {
                    write_u32(out, *flags);
                }
            }
        }
    }
    Ok(())
}

fn write_static_samplers(root: &RootSignature, out: &mut Vec<u8>) -> Result<(), ChunkWriteError> {
    for sampler in &root.static_samplers {
        require(
            CHUNK,
            "static_sampler",
            valid_static_sampler(sampler),
            "the static sampler is not valid",
        )?;
        if !root.version.has_static_sampler_flags() {
            require(
                CHUNK,
                "static_sampler.flags",
                sampler.flags == 0,
                "only version 1.2 stores sampler flags",
            )?;
        }
        write_u32(out, sampler.filter);
        write_u32(out, sampler.address_u);
        write_u32(out, sampler.address_v);
        write_u32(out, sampler.address_w);
        write_u32(out, sampler.mip_lod_bias.to_bits());
        write_u32(out, sampler.max_anisotropy);
        write_u32(out, sampler.comparison_func);
        write_u32(out, sampler.border_color);
        write_u32(out, sampler.min_lod.to_bits());
        write_u32(out, sampler.max_lod.to_bits());
        write_u32(out, sampler.shader_register);
        write_u32(out, sampler.register_space);
        write_u32(out, sampler.visibility as u32);
        if root.version.has_static_sampler_flags() {
            write_u32(out, sampler.flags);
        }
    }
    Ok(())
}

/// Serialize an `RTS0` payload in the canonical layout: the header, the
/// parameter records, the payload of each parameter, then the static
/// samplers.
pub(super) fn canonical(root: &RootSignature) -> Result<Vec<u8>, ChunkWriteError> {
    require(
        CHUNK,
        "flags",
        root.flags & !ROOT_SIGNATURE_VALID_FLAGS == 0,
        "the root-signature flags are not valid",
    )?;
    let layout = serialized_layout(root)?;
    let mut out = Vec::with_capacity(layout.total_size);
    write_u32(&mut out, root.version as u32);
    write_u32(
        &mut out,
        wire_u32(CHUNK, "parameters", root.parameters.len())?,
    );
    write_u32(&mut out, wire_u32(CHUNK, "parameters", HEADER_LEN)?);
    write_u32(
        &mut out,
        wire_u32(CHUNK, "static_samplers", root.static_samplers.len())?,
    );
    write_u32(
        &mut out,
        wire_u32(CHUNK, "static_samplers", layout.samplers_offset)?,
    );
    write_u32(&mut out, root.flags);
    write_parameter_headers(root, &layout, &mut out)?;
    write_parameter_payloads(root, &mut out)?;
    write_static_samplers(root, &mut out)?;
    debug_assert_eq!(out.len(), layout.total_size);
    Ok(out)
}

impl ChunkWriter for RootSignature {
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
