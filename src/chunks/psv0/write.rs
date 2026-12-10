//! PSV0 chunk writer — reconstruct PSV0 binary from parsed fields.

use alloc::vec::Vec;

use super::types::{
    PSVRuntimeInfo1Union, PSVSignatureElement, PipelineStateValidation, ShaderStageInfo,
};
use crate::chunks::{ChunkWriteError, require, sized, wire_u32};
use crate::util::write_u32;

/// The `FourCC` of the chunk, for the errors of the writer.
const CHUNK: [u8; 4] = *b"PSV0";

/// Pads the record that starts at `start` to `stride` bytes.
fn pad_record(
    out: &mut Vec<u8>,
    field: &'static str,
    start: usize,
    stride: u32,
) -> Result<(), ChunkWriteError> {
    let end = sized(
        CHUNK,
        field,
        usize::try_from(stride)
            .ok()
            .and_then(|stride| start.checked_add(stride)),
    )?;
    require(
        CHUNK,
        field,
        out.len() <= end,
        "the record exceeds its stated size",
    )?;
    out.resize(end, 0);
    Ok(())
}

fn write_u16(out: &mut Vec<u8>, v: u16) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn write_u8(out: &mut Vec<u8>, v: u8) {
    out.push(v);
}

fn write_stage_info(out: &mut Vec<u8>, info: &ShaderStageInfo) {
    match info {
        ShaderStageInfo::Vertex {
            output_position_present,
            padding,
        } => {
            write_u8(out, *output_position_present);
            out.extend_from_slice(padding);
        }
        ShaderStageInfo::Hull {
            input_control_point_count,
            output_control_point_count,
            tessellator_domain,
            tessellator_output_primitive,
        } => {
            write_u32(out, *input_control_point_count);
            write_u32(out, *output_control_point_count);
            write_u32(out, *tessellator_domain);
            write_u32(out, *tessellator_output_primitive);
        }
        ShaderStageInfo::Domain {
            input_control_point_count,
            output_position_present,
            field_padding,
            tessellator_domain,
            union_padding,
        } => {
            write_u32(out, *input_control_point_count);
            write_u8(out, *output_position_present);
            out.extend_from_slice(field_padding);
            write_u32(out, *tessellator_domain);
            out.extend_from_slice(union_padding);
        }
        ShaderStageInfo::Geometry {
            input_primitive,
            output_topology,
            output_stream_mask,
            output_position_present,
            padding,
        } => {
            write_u32(out, *input_primitive);
            write_u32(out, *output_topology);
            write_u32(out, *output_stream_mask);
            write_u8(out, *output_position_present);
            out.extend_from_slice(padding);
        }
        ShaderStageInfo::Pixel {
            depth_output,
            sample_frequency,
            padding,
        } => {
            write_u8(out, *depth_output);
            write_u8(out, *sample_frequency);
            out.extend_from_slice(padding);
        }
        ShaderStageInfo::Mesh {
            group_shared_bytes_used,
            group_shared_bytes_dependent_on_view_id,
            payload_size_in_bytes,
            max_output_vertices,
            max_output_primitives,
        } => {
            write_u32(out, *group_shared_bytes_used);
            write_u32(out, *group_shared_bytes_dependent_on_view_id);
            write_u32(out, *payload_size_in_bytes);
            write_u32(
                out,
                u32::from(*max_output_vertices) | (u32::from(*max_output_primitives) << 16),
            );
        }
        ShaderStageInfo::Amplification {
            payload_size_in_bytes,
            padding,
        } => {
            write_u32(out, *payload_size_in_bytes);
            out.extend_from_slice(padding);
        }
        ShaderStageInfo::Compute { raw } => out.extend_from_slice(raw),
        ShaderStageInfo::Other { raw } => {
            out.extend_from_slice(raw);
        }
    }
}

fn write_sig_element(
    out: &mut Vec<u8>,
    e: &PSVSignatureElement,
    stride: u32,
) -> Result<(), ChunkWriteError> {
    let start = out.len();
    write_u32(out, e.semantic_name);
    write_u32(out, e.semantic_indexes);
    write_u8(out, e.rows);
    write_u8(out, e.start_row);
    write_u8(out, e.cols_and_start);
    write_u8(out, e.semantic_kind);
    write_u8(out, e.component_type);
    write_u8(out, e.interpolation_mode);
    write_u8(out, e.dynamic_mask_and_stream);
    write_u8(out, e.reserved);
    out.extend_from_slice(&e.extra);
    pad_record(out, "sig_element_size", start, stride)
}

fn write_versioned_sections(
    out: &mut Vec<u8>,
    psv: &PipelineStateValidation,
) -> Result<(), ChunkWriteError> {
    let Some(runtime_info) = &psv.runtime_info_1 else {
        return Ok(());
    };

    write_u32(
        out,
        wire_u32(CHUNK, "string_table", psv.string_table.len())?,
    );
    out.extend_from_slice(&psv.string_table);

    write_u32(
        out,
        wire_u32(
            CHUNK,
            "semantic_index_table",
            psv.semantic_index_table.len(),
        )?,
    );
    for &index in &psv.semantic_index_table {
        write_u32(out, index);
    }

    let signature_count = psv.sig_input_elements.len()
        + psv.sig_output_elements.len()
        + psv.sig_patch_const_or_prim_elements.len();
    if signature_count > 0 {
        write_u32(out, psv.sig_element_size);
        for element in &psv.sig_input_elements {
            write_sig_element(out, element, psv.sig_element_size)?;
        }
        for element in &psv.sig_output_elements {
            write_sig_element(out, element, psv.sig_element_size)?;
        }
        for element in &psv.sig_patch_const_or_prim_elements {
            write_sig_element(out, element, psv.sig_element_size)?;
        }
    }

    if runtime_info.uses_view_id != 0 {
        for mask in &psv.view_id_output_masks {
            for &value in mask {
                write_u32(out, value);
            }
        }
        for &value in &psv.view_id_pc_or_prim_output_mask {
            write_u32(out, value);
        }
    }

    for table in &psv.input_to_output_tables {
        for &value in table {
            write_u32(out, value);
        }
    }
    for &value in &psv.input_to_pc_output_table {
        write_u32(out, value);
    }
    for &value in &psv.pc_input_to_output_table {
        write_u32(out, value);
    }
    Ok(())
}

/// Reconstruct a PSV0 chunk payload from parsed fields.
///
/// # Errors
///
/// Returns [`ChunkWriteError`] when a collection length or an encoded
/// section size exceeds its 32-bit PSV field, or when a record exceeds the
/// stride that `info_size`, `sig_element_size` or `resource_bind_info_size`
/// states.
pub fn write_psv0(psv: &PipelineStateValidation) -> Result<Vec<u8>, ChunkWriteError> {
    let mut out = Vec::new();

    // info_size
    write_u32(&mut out, psv.info_size);

    // RuntimeInfo0: union (16 bytes) + wave lane counts (8 bytes) = 24 bytes
    write_stage_info(&mut out, &psv.stage_info);
    write_u32(&mut out, psv.min_wave_lane_count);
    write_u32(&mut out, psv.max_wave_lane_count);

    // RuntimeInfo1 (12 bytes)
    if let Some(ref ri1) = psv.runtime_info_1 {
        write_u8(&mut out, ri1.shader_stage);
        write_u8(&mut out, ri1.uses_view_id);
        let raw_union = match ri1.stage_union {
            PSVRuntimeInfo1Union::MaxVertexCount(value) | PSVRuntimeInfo1Union::Reserved(value) => {
                value
            }
            PSVRuntimeInfo1Union::PatchConstantVectors { vectors, padding } => {
                u16::from(vectors) | (u16::from(padding) << 8)
            }
            PSVRuntimeInfo1Union::Mesh {
                signature_primitive_vectors,
                output_topology,
            } => u16::from(signature_primitive_vectors) | (u16::from(output_topology) << 8),
        };
        write_u16(&mut out, raw_union);
        write_u8(&mut out, ri1.sig_input_elements);
        write_u8(&mut out, ri1.sig_output_elements);
        write_u8(&mut out, ri1.sig_patch_const_or_prim_elements);
        write_u8(&mut out, ri1.sig_input_vectors);
        for &v in &ri1.sig_output_vectors {
            write_u8(&mut out, v);
        }
    }

    // RuntimeInfo2 (12 bytes)
    if let Some(ref ri2) = psv.runtime_info_2 {
        write_u32(&mut out, ri2.x_thread_count);
        write_u32(&mut out, ri2.y_thread_count);
        write_u32(&mut out, ri2.z_thread_count);
    }

    // v3: entry function name
    if let Some(efn) = psv.entry_function_name {
        write_u32(&mut out, efn);
    }

    // v4: group shared memory bytes
    if let Some(gsm) = psv.group_shared_memory_byte_count {
        write_u32(&mut out, gsm);
    }

    out.extend_from_slice(&psv.runtime_info_extra);
    pad_record(&mut out, "info_size", 4, psv.info_size)?;

    // Resource count
    write_u32(&mut out, wire_u32(CHUNK, "resources", psv.resources.len())?);
    if !psv.resources.is_empty() {
        write_u32(&mut out, psv.resource_bind_info_size);
        for r in &psv.resources {
            let rstart = out.len();
            write_u32(&mut out, r.res_type);
            write_u32(&mut out, r.space);
            write_u32(&mut out, r.lower_bound);
            write_u32(&mut out, r.upper_bound);
            if let Some(kind) = r.res_kind {
                write_u32(&mut out, kind);
            }
            if let Some(flags) = r.res_flags {
                write_u32(&mut out, flags);
            }
            out.extend_from_slice(&r.extra);
            pad_record(
                &mut out,
                "resource_bind_info_size",
                rstart,
                psv.resource_bind_info_size,
            )?;
        }
    }

    write_versioned_sections(&mut out, psv)?;

    Ok(out)
}
