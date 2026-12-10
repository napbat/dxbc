//! RDAT writer for the versioned 1.0 container layout.

use alloc::vec::Vec;

use super::types::{PartType, RdatPart, RuntimeData};
use crate::chunks::{ChunkWriteError, require, sized};
use crate::util::write_u32;

/// The `FourCC` of the chunk, for the errors of the writer.
const CHUNK: [u8; 4] = *b"RDAT";

fn wire(field: &'static str, value: usize) -> Result<u32, ChunkWriteError> {
    crate::chunks::wire_u32(CHUNK, field, value)
}

fn align_part(mut data: Vec<u8>) -> Result<Vec<u8>, ChunkWriteError> {
    let aligned = sized(CHUNK, "parts", data.len().checked_add(3))? & !3;
    data.resize(aligned, 0);
    Ok(data)
}

fn write_part_data(part: &RdatPart) -> Result<Vec<u8>, ChunkWriteError> {
    let data = match part {
        RdatPart::StringBuffer(buffer) => {
            require(
                CHUNK,
                "string_buffer",
                buffer.is_empty() || buffer.last() == Some(&0),
                "a string buffer that is not empty ends with a null byte",
            )?;
            buffer.clone()
        }
        RdatPart::RawBytes(buffer) | RdatPart::Unknown { data: buffer, .. } => buffer.clone(),
        RdatPart::IndexArrays(indices) => {
            let capacity = sized(CHUNK, "index_arrays", indices.len().checked_mul(4))?;
            let mut out = Vec::with_capacity(capacity);
            for value in indices {
                write_u32(&mut out, *value);
            }
            out
        }
        RdatPart::RecordTable {
            record_stride,
            records,
            ..
        } => {
            let stride = sized(CHUNK, "record_stride", usize::try_from(*record_stride).ok())?;
            require(
                CHUNK,
                "record_stride",
                stride > 0 && stride % 4 == 0,
                "the record stride is a positive multiple of four",
            )?;
            let capacity = sized(
                CHUNK,
                "records",
                records
                    .len()
                    .checked_mul(stride)
                    .and_then(|size| size.checked_add(8)),
            )?;
            let mut out = Vec::with_capacity(capacity);
            write_u32(&mut out, wire("records", records.len())?);
            write_u32(&mut out, *record_stride);
            for record in records {
                require(
                    CHUNK,
                    "records",
                    record.len() == stride,
                    "each record has the record stride",
                )?;
                out.extend_from_slice(record);
            }
            out
        }
    };
    align_part(data)
}

fn part_type_id(part: &RdatPart) -> u32 {
    match part {
        RdatPart::StringBuffer(_) => PartType::StringBuffer as u32,
        RdatPart::IndexArrays(_) => PartType::IndexArrays as u32,
        RdatPart::RawBytes(_) => PartType::RawBytes as u32,
        RdatPart::RecordTable { part_type, .. } | RdatPart::Unknown { part_type, .. } => *part_type,
    }
}

/// Serialize an RDAT payload.
pub(super) fn write_rdat_canonical(rdat: &RuntimeData) -> Result<Vec<u8>, ChunkWriteError> {
    require(
        CHUNK,
        "version",
        rdat.version.to_u32() >= 0x10,
        "the version has the versioned layout",
    )?;
    let payloads = rdat
        .parts
        .iter()
        .map(write_part_data)
        .collect::<Result<Vec<_>, _>>()?;
    let part_count = rdat.parts.len();
    let header_size = sized(
        CHUNK,
        "parts",
        part_count
            .checked_mul(4)
            .and_then(|size| size.checked_add(8)),
    )?;
    let mut offsets = Vec::with_capacity(part_count);
    let mut total_size = header_size;
    for payload in &payloads {
        offsets.push(wire("parts", total_size)?);
        total_size = sized(
            CHUNK,
            "parts",
            total_size
                .checked_add(8)
                .and_then(|size| size.checked_add(payload.len())),
        )?;
    }

    let mut out = Vec::with_capacity(total_size);
    write_u32(&mut out, rdat.version.to_u32());
    write_u32(&mut out, wire("parts", part_count)?);
    for offset in offsets {
        write_u32(&mut out, offset);
    }
    for (part, payload) in rdat.parts.iter().zip(payloads) {
        write_u32(&mut out, part_type_id(part));
        // The specification requires the declared size itself to be aligned.
        write_u32(&mut out, wire("parts", payload.len())?);
        out.extend_from_slice(&payload);
    }
    Ok(out)
}

/// Serialize an RDAT payload, preserving an accepted non-canonical source
/// layout until its semantic fields are edited.
///
/// # Errors
///
/// Returns [`ChunkWriteError`] when the version predates the versioned
/// layout, when a string buffer or a record table breaks a rule of the
/// format, or when a part, a table, an offset or the completed payload
/// exceeds its wire field.
pub fn write_rdat(rdat: &RuntimeData) -> Result<Vec<u8>, ChunkWriteError> {
    let canonical = write_rdat_canonical(rdat)?;
    if rdat.original_canonical.as_deref() == Some(canonical.as_slice())
        && let Some(original) = &rdat.original_data
    {
        return Ok(original.clone());
    }
    Ok(canonical)
}
