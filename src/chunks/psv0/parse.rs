//! The parser of a `PSV0` payload.

use alloc::vec::Vec;
use core::ffi::CStr;
use core::mem::{offset_of, size_of};

use super::CHUNK;
use super::types::{
    PipelineStateValidation, ResourceBinding, RuntimeInfo1, RuntimeInfo2, ShaderKind,
    ShaderStageInfo, SignatureElement, StageInfo1,
};
use crate::ChunkParseError;
use crate::chunks::{Reader, WORD_LEN};
use crate::util::{field, le_u16, le_u32, widen};

/// The number of output streams of a geometry shader. Each stream has its
/// own output vectors, `ViewID` mask and dependency table.
const GS_MAX_STREAMS: usize = 4;

/// The offset of the runtime info in the payload, after its `u32` size.
const INFO_AT: usize = 4;

/// The length in bytes of the stage info union at the start of the runtime
/// info.
const STAGE_INFO_LEN: usize = 16;

/// The number of signature vectors that one 32-bit mask word covers: one bit
/// for each of the four components of eight vectors.
const VECTORS_PER_MASK_WORD: usize = 8;

/// The number of components of a signature vector. A dependency table holds
/// one mask per input component.
const COMPONENTS_PER_VECTOR: usize = 4;

/// The layout of `PSVRuntimeInfo4`. Each older runtime info is a prefix of it.
#[repr(C)]
struct RuntimeInfoLayout {
    stage_info: [u8; STAGE_INFO_LEN],
    min_wave_lane_count: u32,
    max_wave_lane_count: u32,
    shader_stage: u8,
    uses_view_id: u8,
    stage_union: u16,
    sig_input_elements: u8,
    sig_output_elements: u8,
    sig_patch_const_or_prim_elements: u8,
    sig_input_vectors: u8,
    sig_output_vectors: [u8; 4],
    x_thread_count: u32,
    y_thread_count: u32,
    z_thread_count: u32,
    entry_function_name: u32,
    group_shared_memory_byte_count: u32,
}

/// The length of `PSVRuntimeInfo0` in bytes.
const INFO_V0_LEN: usize = offset_of!(RuntimeInfoLayout, shader_stage);
/// The length of `PSVRuntimeInfo1` in bytes.
const INFO_V1_LEN: usize = offset_of!(RuntimeInfoLayout, x_thread_count);
/// The length of `PSVRuntimeInfo2` in bytes.
const INFO_V2_LEN: usize = offset_of!(RuntimeInfoLayout, entry_function_name);
/// The length of `PSVRuntimeInfo3` in bytes.
const INFO_V3_LEN: usize = offset_of!(RuntimeInfoLayout, group_shared_memory_byte_count);
/// The length of `PSVRuntimeInfo4` in bytes.
const INFO_V4_LEN: usize = size_of::<RuntimeInfoLayout>();

/// The layout of `PSVResourceBindInfo1`. `PSVResourceBindInfo0` is a prefix
/// of it.
#[repr(C)]
struct ResourceLayout {
    res_type: u32,
    space: u32,
    lower_bound: u32,
    upper_bound: u32,
    res_kind: u32,
    res_flags: u32,
}

/// The length of `PSVResourceBindInfo0` in bytes.
const RESOURCE_V0_LEN: usize = offset_of!(ResourceLayout, res_kind);
/// The length of `PSVResourceBindInfo1` in bytes.
const RESOURCE_V1_LEN: usize = size_of::<ResourceLayout>();

/// The layout of `PSVSignatureElement0`.
#[repr(C)]
struct ElementLayout {
    semantic_name: u32,
    semantic_indexes: u32,
    rows: u8,
    start_row: u8,
    cols_and_start: u8,
    semantic_kind: u8,
    component_type: u8,
    interpolation_mode: u8,
    dynamic_mask_and_stream: u8,
    reserved: u8,
}

/// The length of `PSVSignatureElement0` in bytes.
const ELEMENT_LEN: usize = size_of::<ElementLayout>();

const _: () = {
    assert!(offset_of!(RuntimeInfoLayout, min_wave_lane_count) == 16);
    assert!(offset_of!(RuntimeInfoLayout, stage_union) == 26);
    assert!(offset_of!(RuntimeInfoLayout, sig_output_vectors) == 32);
    assert!(INFO_V0_LEN == 24);
    assert!(INFO_V1_LEN == 36);
    assert!(INFO_V2_LEN == 48);
    assert!(INFO_V3_LEN == 52);
    assert!(INFO_V4_LEN == 56);
    assert!(RESOURCE_V0_LEN == 16);
    assert!(RESOURCE_V1_LEN == 24);
    assert!(ELEMENT_LEN == 16);
    assert!(offset_of!(ElementLayout, reserved) == 15);
};

/// Return the stage info of the shader kind `kind` from the 16-byte union
/// `raw` at the start of the runtime info.
///
/// The kind is not part of the union: it is the `ShaderStage` of
/// `PSVRuntimeInfo1`. A version 0 runtime info has no kind, so its union
/// stays raw.
fn stage_info(raw: [u8; STAGE_INFO_LEN], kind: ShaderKind) -> ShaderStageInfo {
    let b0 = le_u32::<STAGE_INFO_LEN, 0>(&raw);
    let b4 = le_u32::<STAGE_INFO_LEN, 4>(&raw);
    let b8 = le_u32::<STAGE_INFO_LEN, 8>(&raw);
    let b12 = le_u32::<STAGE_INFO_LEN, 12>(&raw);
    match kind {
        ShaderKind::Vertex => ShaderStageInfo::Vertex {
            output_position_present: raw[0],
            padding: field::<STAGE_INFO_LEN, 1, 15>(&raw),
        },
        ShaderKind::Hull => ShaderStageInfo::Hull {
            input_control_point_count: b0,
            output_control_point_count: b4,
            tessellator_domain: b8,
            tessellator_output_primitive: b12,
        },
        ShaderKind::Domain => ShaderStageInfo::Domain {
            input_control_point_count: b0,
            output_position_present: raw[4],
            field_padding: field::<STAGE_INFO_LEN, 5, 3>(&raw),
            tessellator_domain: b8,
            union_padding: field::<STAGE_INFO_LEN, 12, 4>(&raw),
        },
        ShaderKind::Geometry => ShaderStageInfo::Geometry {
            input_primitive: b0,
            output_topology: b4,
            output_stream_mask: b8,
            output_position_present: raw[12],
            padding: field::<STAGE_INFO_LEN, 13, 3>(&raw),
        },
        ShaderKind::Pixel => ShaderStageInfo::Pixel {
            depth_output: raw[0],
            sample_frequency: raw[1],
            padding: field::<STAGE_INFO_LEN, 2, 14>(&raw),
        },
        ShaderKind::Mesh => ShaderStageInfo::Mesh {
            group_shared_bytes_used: b0,
            group_shared_bytes_dependent_on_view_id: b4,
            payload_size_in_bytes: b8,
            max_output_vertices: le_u16::<STAGE_INFO_LEN, 12>(&raw),
            max_output_primitives: le_u16::<STAGE_INFO_LEN, 14>(&raw),
        },
        ShaderKind::Amplification => ShaderStageInfo::Amplification {
            payload_size_in_bytes: b0,
            padding: field::<STAGE_INFO_LEN, 4, 12>(&raw),
        },
        ShaderKind::Compute => ShaderStageInfo::Compute { raw },
        _ => ShaderStageInfo::Other { raw },
    }
}

/// The runtime info at the start of the payload.
struct RuntimeInfo {
    info_size: u32,
    stage_info: ShaderStageInfo,
    min_wave_lane_count: u32,
    max_wave_lane_count: u32,
    version_1: Option<RuntimeInfo1>,
    version_2: Option<RuntimeInfo2>,
    entry_function_name: Option<u32>,
    group_shared_memory_byte_count: Option<u32>,
    extra: Vec<u8>,
    /// The offset of the first byte after the runtime info.
    end: usize,
}

/// Return the `u32` field `field` at offset `offset` of the runtime info.
fn info_u32(
    reader: &Reader<'_>,
    field: &'static str,
    offset: usize,
) -> Result<u32, ChunkParseError> {
    reader.u32(field, INFO_AT + offset)
}

/// Return the `u8` field `field` at offset `offset` of the runtime info.
fn info_u8(reader: &Reader<'_>, field: &'static str, offset: usize) -> Result<u8, ChunkParseError> {
    reader.u8(field, INFO_AT + offset)
}

/// Read the `PSVRuntimeInfo1` fields of a runtime info of version 1 or later.
fn runtime_info_1(reader: &Reader<'_>) -> Result<RuntimeInfo1, ChunkParseError> {
    let shader_stage = info_u8(
        reader,
        "shader stage",
        offset_of!(RuntimeInfoLayout, shader_stage),
    )?;
    let raw_union = reader.u16(
        "stage union",
        INFO_AT + offset_of!(RuntimeInfoLayout, stage_union),
    )?;
    let [low, high] = raw_union.to_le_bytes();
    let stage_union = match ShaderKind::from_u8(shader_stage) {
        ShaderKind::Geometry => StageInfo1::MaxVertexCount(raw_union),
        ShaderKind::Hull | ShaderKind::Domain => StageInfo1::PatchConstantVectors {
            vectors: low,
            padding: high,
        },
        ShaderKind::Mesh => StageInfo1::Mesh {
            signature_primitive_vectors: low,
            output_topology: high,
        },
        _ => StageInfo1::Reserved(raw_union),
    };
    Ok(RuntimeInfo1 {
        shader_stage,
        uses_view_id: info_u8(
            reader,
            "uses view ID",
            offset_of!(RuntimeInfoLayout, uses_view_id),
        )?,
        stage_union,
        sig_input_elements: info_u8(
            reader,
            "input element count",
            offset_of!(RuntimeInfoLayout, sig_input_elements),
        )?,
        sig_output_elements: info_u8(
            reader,
            "output element count",
            offset_of!(RuntimeInfoLayout, sig_output_elements),
        )?,
        sig_patch_const_or_prim_elements: info_u8(
            reader,
            "patch constant or primitive element count",
            offset_of!(RuntimeInfoLayout, sig_patch_const_or_prim_elements),
        )?,
        sig_input_vectors: info_u8(
            reader,
            "input vector count",
            offset_of!(RuntimeInfoLayout, sig_input_vectors),
        )?,
        sig_output_vectors: reader.array(
            "output vector counts",
            INFO_AT + offset_of!(RuntimeInfoLayout, sig_output_vectors),
        )?,
    })
}

/// Read the `PSVRuntimeInfo2` fields of a runtime info of version 2 or later.
fn runtime_info_2(reader: &Reader<'_>) -> Result<RuntimeInfo2, ChunkParseError> {
    Ok(RuntimeInfo2 {
        x_thread_count: info_u32(
            reader,
            "thread count x",
            offset_of!(RuntimeInfoLayout, x_thread_count),
        )?,
        y_thread_count: info_u32(
            reader,
            "thread count y",
            offset_of!(RuntimeInfoLayout, y_thread_count),
        )?,
        z_thread_count: info_u32(
            reader,
            "thread count z",
            offset_of!(RuntimeInfoLayout, z_thread_count),
        )?,
    })
}

impl RuntimeInfo {
    /// Read the runtime info at the start of the payload.
    fn read(reader: &Reader<'_>) -> Result<Self, ChunkParseError> {
        let info_size = reader.u32("runtime info size", 0)?;
        let info_len = widen(info_size);
        if info_len < INFO_V0_LEN {
            return Err(reader.invalid(
                "runtime info size",
                "the runtime info is shorter than version 0",
            ));
        }
        reader.bytes("runtime info", INFO_AT, info_len)?;
        let version_1 = if info_len >= INFO_V1_LEN {
            Some(runtime_info_1(reader)?)
        } else {
            None
        };
        let kind = version_1.as_ref().map_or(ShaderKind::Invalid, |info| {
            ShaderKind::from_u8(info.shader_stage)
        });
        let version_2 = if info_len >= INFO_V2_LEN {
            Some(runtime_info_2(reader)?)
        } else {
            None
        };
        let entry_function_name = if info_len >= INFO_V3_LEN {
            Some(info_u32(
                reader,
                "entry function name",
                offset_of!(RuntimeInfoLayout, entry_function_name),
            )?)
        } else {
            None
        };
        let group_shared_memory_byte_count = if info_len >= INFO_V4_LEN {
            Some(info_u32(
                reader,
                "group shared memory size",
                offset_of!(RuntimeInfoLayout, group_shared_memory_byte_count),
            )?)
        } else {
            None
        };
        let known_len = [INFO_V4_LEN, INFO_V3_LEN, INFO_V2_LEN, INFO_V1_LEN]
            .into_iter()
            .find(|&len| info_len >= len)
            .unwrap_or(INFO_V0_LEN);
        Ok(Self {
            info_size,
            stage_info: stage_info(reader.array("stage info", INFO_AT)?, kind),
            min_wave_lane_count: info_u32(
                reader,
                "min wave lane count",
                offset_of!(RuntimeInfoLayout, min_wave_lane_count),
            )?,
            max_wave_lane_count: info_u32(
                reader,
                "max wave lane count",
                offset_of!(RuntimeInfoLayout, max_wave_lane_count),
            )?,
            version_1,
            version_2,
            entry_function_name,
            group_shared_memory_byte_count,
            extra: Vec::from(reader.bytes(
                "runtime info extension",
                INFO_AT + known_len,
                info_len - known_len,
            )?),
            end: INFO_AT + info_len,
        })
    }
}

/// Read the resource count and the resource bindings at `at`, advance `at`
/// past them, and return the record size with the bindings.
fn resources(
    reader: &Reader<'_>,
    at: &mut usize,
) -> Result<(u32, Vec<ResourceBinding>), ChunkParseError> {
    let count = reader.size("resource count", *at)?;
    *at += WORD_LEN;
    if count == 0 {
        return Ok((0, Vec::new()));
    }
    let bind_info_size = reader.u32("resource bind info size", *at)?;
    *at += WORD_LEN;
    let stride = widen(bind_info_size);
    if stride < RESOURCE_V0_LEN {
        return Err(reader.invalid(
            "resource bind info size",
            "a resource record is shorter than 16 bytes",
        ));
    }
    let start = *at;
    *at += reader.records("resources", start, count, stride)?.len();
    let known_len = if stride >= RESOURCE_V1_LEN {
        RESOURCE_V1_LEN
    } else {
        RESOURCE_V0_LEN
    };
    let mut resources = Vec::with_capacity(count);
    for index in 0..count {
        let at = start + index * stride;
        let (res_kind, res_flags) = if known_len == RESOURCE_V1_LEN {
            (
                Some(reader.u32("resource kind", at + offset_of!(ResourceLayout, res_kind))?),
                Some(reader.u32("resource flags", at + offset_of!(ResourceLayout, res_flags))?),
            )
        } else {
            (None, None)
        };
        resources.push(ResourceBinding {
            res_type: reader.u32("resource type", at + offset_of!(ResourceLayout, res_type))?,
            space: reader.u32("resource space", at + offset_of!(ResourceLayout, space))?,
            lower_bound: reader.u32(
                "resource lower bound",
                at + offset_of!(ResourceLayout, lower_bound),
            )?,
            upper_bound: reader.u32(
                "resource upper bound",
                at + offset_of!(ResourceLayout, upper_bound),
            )?,
            res_kind,
            res_flags,
            extra: Vec::from(reader.bytes(
                "resource extension",
                at + known_len,
                stride - known_len,
            )?),
        });
    }
    Ok((bind_info_size, resources))
}

/// Read the signature element of `stride` bytes at `at`.
fn element(
    reader: &Reader<'_>,
    at: usize,
    stride: usize,
) -> Result<SignatureElement, ChunkParseError> {
    let byte = |field, offset| reader.u8(field, at + offset);
    Ok(SignatureElement {
        semantic_name: reader.u32(
            "semantic name",
            at + offset_of!(ElementLayout, semantic_name),
        )?,
        semantic_indexes: reader.u32(
            "semantic indexes",
            at + offset_of!(ElementLayout, semantic_indexes),
        )?,
        rows: byte("rows", offset_of!(ElementLayout, rows))?,
        start_row: byte("start row", offset_of!(ElementLayout, start_row))?,
        cols_and_start: byte("columns", offset_of!(ElementLayout, cols_and_start))?,
        semantic_kind: byte("semantic kind", offset_of!(ElementLayout, semantic_kind))?,
        component_type: byte("component type", offset_of!(ElementLayout, component_type))?,
        interpolation_mode: byte(
            "interpolation mode",
            offset_of!(ElementLayout, interpolation_mode),
        )?,
        dynamic_mask_and_stream: byte(
            "dynamic mask and stream",
            offset_of!(ElementLayout, dynamic_mask_and_stream),
        )?,
        reserved: byte("element reserved", offset_of!(ElementLayout, reserved))?,
        extra: Vec::from(reader.bytes(
            "signature element extension",
            at + ELEMENT_LEN,
            stride - ELEMENT_LEN,
        )?),
    })
}

/// Return the number of 32-bit mask words that cover `vectors` vectors.
fn mask_words(vectors: u8) -> usize {
    usize::from(vectors).div_ceil(VECTORS_PER_MASK_WORD)
}

/// Return the number of 32-bit words of a dependency table from
/// `input_vectors` vectors to `output_vectors` vectors.
fn io_table_words(input_vectors: u8, output_vectors: u8) -> usize {
    mask_words(output_vectors) * usize::from(input_vectors) * COMPONENTS_PER_VECTOR
}

/// The `ViewID` masks and the dependency tables after the signature
/// elements.
#[derive(Default)]
struct DependencyTables {
    view_id_output_masks: Vec<Vec<u32>>,
    view_id_pc_or_prim_output_mask: Vec<u32>,
    input_to_output_tables: Vec<Vec<u32>>,
    input_to_pc_output_table: Vec<u32>,
    pc_input_to_output_table: Vec<u32>,
}

/// Read the `words` values of `u32` of the table `field` at `at`, and
/// advance `at` past them.
fn read_table(
    reader: &Reader<'_>,
    at: &mut usize,
    field: &'static str,
    words: usize,
) -> Result<Vec<u32>, ChunkParseError> {
    let table = reader.u32s(field, *at, words)?;
    *at += table.len() * WORD_LEN;
    Ok(table)
}

impl DependencyTables {
    /// Read the tables that the runtime info `info` sizes at `at`, and
    /// advance `at` past them.
    fn read(
        reader: &Reader<'_>,
        at: &mut usize,
        info: &RuntimeInfo1,
    ) -> Result<Self, ChunkParseError> {
        let kind = ShaderKind::from_u8(info.shader_stage);
        let is_hull = kind == ShaderKind::Hull;
        let is_mesh = kind == ShaderKind::Mesh;
        let patch_vectors = info.patch_constant_or_primitive_vectors();
        let stream_count = if kind == ShaderKind::Geometry {
            GS_MAX_STREAMS
        } else {
            1
        };
        let streams = info.sig_output_vectors.iter().take(stream_count);
        let mut tables = Self::default();

        if info.uses_view_id != 0 {
            for &output_vectors in streams.clone() {
                tables.view_id_output_masks.push(read_table(
                    reader,
                    at,
                    "view ID output mask",
                    mask_words(output_vectors),
                )?);
            }
            if (is_hull || is_mesh) && patch_vectors > 0 {
                tables.view_id_pc_or_prim_output_mask = read_table(
                    reader,
                    at,
                    "view ID patch constant or primitive mask",
                    mask_words(patch_vectors),
                )?;
            }
        }

        for &output_vectors in streams {
            let table = if !is_mesh && output_vectors > 0 && info.sig_input_vectors > 0 {
                read_table(
                    reader,
                    at,
                    "input to output table",
                    io_table_words(info.sig_input_vectors, output_vectors),
                )?
            } else {
                Vec::new()
            };
            tables.input_to_output_tables.push(table);
        }
        if is_hull && patch_vectors > 0 && info.sig_input_vectors > 0 {
            tables.input_to_pc_output_table = read_table(
                reader,
                at,
                "input to patch constant table",
                io_table_words(info.sig_input_vectors, patch_vectors),
            )?;
        }
        let first_output_vectors = info.sig_output_vectors[0];
        if kind == ShaderKind::Domain && first_output_vectors > 0 && patch_vectors > 0 {
            tables.pc_input_to_output_table = read_table(
                reader,
                at,
                "patch constant to output table",
                io_table_words(patch_vectors, first_output_vectors),
            )?;
        }
        Ok(tables)
    }
}

/// The sections of a runtime info of version 1 or later, after the
/// resources.
#[derive(Default)]
struct VersionedSections {
    string_table: Vec<u8>,
    semantic_index_table: Vec<u32>,
    sig_element_size: u32,
    sig_input_elements: Vec<SignatureElement>,
    sig_output_elements: Vec<SignatureElement>,
    sig_patch_const_or_prim_elements: Vec<SignatureElement>,
    tables: DependencyTables,
}

/// Check that the semantic name of `element` is a string of `string_table`
/// and that its semantic indexes are in a table of `semantic_count` entries.
fn check_element(
    reader: &Reader<'_>,
    string_table: &[u8],
    semantic_count: usize,
    element: &SignatureElement,
) -> Result<(), ChunkParseError> {
    let name_at = widen(element.semantic_name);
    let name = string_table.get(name_at..).unwrap_or_default();
    CStr::from_bytes_until_nul(name)
        .map_err(|_| {
            reader.invalid(
                "semantic name",
                "the semantic name is no null-terminated string of the string table",
            )
        })?
        .to_str()
        .map_err(|_| reader.invalid("semantic name", "the semantic name is not UTF-8"))?;
    let indexes_at = widen(element.semantic_indexes);
    if indexes_at
        .checked_add(usize::from(element.rows))
        .is_none_or(|end| end > semantic_count)
    {
        return Err(reader.invalid(
            "semantic indexes",
            "the semantic indexes reach past the semantic index table",
        ));
    }
    Ok(())
}

impl VersionedSections {
    /// Read the sections at `at` that follow the resources of a runtime info
    /// of version 1 or later, and advance `at` past them.
    fn read(
        reader: &Reader<'_>,
        at: &mut usize,
        info: &RuntimeInfo1,
    ) -> Result<Self, ChunkParseError> {
        let string_size = reader.size("string table size", *at)?;
        *at += WORD_LEN;
        if !string_size.is_multiple_of(WORD_LEN) {
            return Err(reader.invalid(
                "string table size",
                "the string table size is not a multiple of four",
            ));
        }
        let string_table = reader.bytes("string table", *at, string_size)?;
        *at += string_size;
        if string_table.last().is_some_and(|&byte| byte != 0) {
            return Err(reader.invalid(
                "string table",
                "the string table does not end with a null byte",
            ));
        }
        let semantic_count = reader.size("semantic index count", *at)?;
        *at += WORD_LEN;
        let semantic_index_table = read_table(reader, at, "semantic index table", semantic_count)?;

        let input_count = usize::from(info.sig_input_elements);
        let output_count = usize::from(info.sig_output_elements);
        let element_count =
            input_count + output_count + usize::from(info.sig_patch_const_or_prim_elements);
        let mut elements = Vec::with_capacity(element_count);
        let mut sig_element_size = 0;
        if element_count > 0 {
            sig_element_size = reader.u32("signature element size", *at)?;
            *at += WORD_LEN;
            let stride = widen(sig_element_size);
            if stride < ELEMENT_LEN {
                return Err(reader.invalid(
                    "signature element size",
                    "a signature element is shorter than 16 bytes",
                ));
            }
            let start = *at;
            *at += reader
                .records("signature elements", start, element_count, stride)?
                .len();
            for index in 0..element_count {
                elements.push(element(reader, start + index * stride, stride)?);
            }
        }
        let tables = DependencyTables::read(reader, at, info)?;
        for element in &elements {
            check_element(reader, string_table, semantic_count, element)?;
        }
        let sig_patch_const_or_prim_elements = elements.split_off(input_count + output_count);
        let sig_output_elements = elements.split_off(input_count);
        Ok(Self {
            string_table: Vec::from(string_table),
            semantic_index_table,
            sig_element_size,
            sig_input_elements: elements,
            sig_output_elements,
            sig_patch_const_or_prim_elements,
            tables,
        })
    }
}

impl PipelineStateValidation {
    /// Parse a `PSV0` payload.
    ///
    /// # Errors
    ///
    /// Returns [`ChunkParseError::Truncated`] when a section reaches past
    /// the payload, and [`ChunkParseError::Invalid`] when the runtime info
    /// is shorter than version 0, a resource record or a signature element
    /// is shorter than its first version, the string table is not aligned or
    /// does not end with a null byte, a signature element names a semantic
    /// that is not in the string table or the semantic index table, or bytes
    /// follow the last table.
    pub fn parse(data: &[u8]) -> Result<Self, ChunkParseError> {
        let reader = Reader::new(CHUNK, data);
        let runtime = RuntimeInfo::read(&reader)?;
        let mut at = runtime.end;
        let (resource_bind_info_size, resources) = resources(&reader, &mut at)?;
        let sections = match &runtime.version_1 {
            Some(info) => VersionedSections::read(&reader, &mut at, info)?,
            None => VersionedSections::default(),
        };
        if at != reader.len() {
            return Err(reader.invalid("payload", "bytes follow the last table"));
        }
        Ok(Self {
            info_size: runtime.info_size,
            stage_info: runtime.stage_info,
            min_wave_lane_count: runtime.min_wave_lane_count,
            max_wave_lane_count: runtime.max_wave_lane_count,
            runtime_info_1: runtime.version_1,
            runtime_info_2: runtime.version_2,
            entry_function_name: runtime.entry_function_name,
            group_shared_memory_byte_count: runtime.group_shared_memory_byte_count,
            runtime_info_extra: runtime.extra,
            resource_bind_info_size,
            resources,
            string_table: sections.string_table,
            semantic_index_table: sections.semantic_index_table,
            sig_element_size: sections.sig_element_size,
            sig_input_elements: sections.sig_input_elements,
            sig_output_elements: sections.sig_output_elements,
            sig_patch_const_or_prim_elements: sections.sig_patch_const_or_prim_elements,
            view_id_output_masks: sections.tables.view_id_output_masks,
            view_id_pc_or_prim_output_mask: sections.tables.view_id_pc_or_prim_output_mask,
            input_to_output_tables: sections.tables.input_to_output_tables,
            input_to_pc_output_table: sections.tables.input_to_pc_output_table,
            pc_input_to_output_table: sections.tables.pc_input_to_output_table,
        })
    }
}
