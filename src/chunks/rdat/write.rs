//! The writer of an `RDAT` payload.

use alloc::vec::Vec;

use super::types::{Part, PartType, RuntimeData};
use super::{CHUNK, HEADER_LEN, PART_HEADER_LEN, TABLE_HEADER_LEN};
use crate::chunks::{WORD_LEN, pad_words, require, sized, wire_u32};
use crate::util::write_u32;
use crate::{ChunkWriteError, ChunkWriter};

/// Return the data of `part`, padded with zeros to a word.
fn write_part_data(part: &Part) -> Result<Vec<u8>, ChunkWriteError> {
    let mut data = match part {
        Part::StringBuffer(buffer) => {
            require(
                CHUNK,
                "string_buffer",
                buffer.is_empty() || buffer.last() == Some(&0),
                "a string buffer that is not empty ends with a null byte",
            )?;
            buffer.clone()
        }
        Part::RawBytes(buffer) | Part::Unknown { data: buffer, .. } => buffer.clone(),
        Part::IndexArrays(indices) => {
            let capacity = sized(CHUNK, "index_arrays", indices.len().checked_mul(WORD_LEN))?;
            let mut out = Vec::with_capacity(capacity);
            for value in indices {
                write_u32(&mut out, *value);
            }
            out
        }
        Part::RecordTable {
            record_stride,
            records,
            ..
        } => {
            let stride = sized(CHUNK, "record_stride", usize::try_from(*record_stride).ok())?;
            require(
                CHUNK,
                "record_stride",
                stride > 0 && stride.is_multiple_of(WORD_LEN),
                "the record stride is a positive multiple of four",
            )?;
            let capacity = sized(
                CHUNK,
                "records",
                records
                    .len()
                    .checked_mul(stride)
                    .and_then(|size| size.checked_add(TABLE_HEADER_LEN)),
            )?;
            let mut out = Vec::with_capacity(capacity);
            write_u32(&mut out, wire_u32(CHUNK, "records", records.len())?);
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
    pad_words(&mut data, 0);
    Ok(data)
}

fn part_type_id(part: &Part) -> u32 {
    match part {
        Part::StringBuffer(_) => PartType::StringBuffer as u32,
        Part::IndexArrays(_) => PartType::IndexArrays as u32,
        Part::RawBytes(_) => PartType::RawBytes as u32,
        Part::RecordTable { part_type, .. } | Part::Unknown { part_type, .. } => *part_type,
    }
}

/// Serialize an RDAT payload in the canonical layout: the parts in order,
/// each right after the one before it.
pub(super) fn canonical(rdat: &RuntimeData) -> Result<Vec<u8>, ChunkWriteError> {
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
            .checked_mul(WORD_LEN)
            .and_then(|size| size.checked_add(HEADER_LEN)),
    )?;
    let mut offsets = Vec::with_capacity(part_count);
    let mut total_size = header_size;
    for payload in &payloads {
        offsets.push(wire_u32(CHUNK, "parts", total_size)?);
        total_size = sized(
            CHUNK,
            "parts",
            total_size
                .checked_add(PART_HEADER_LEN)
                .and_then(|size| size.checked_add(payload.len())),
        )?;
    }

    let mut out = Vec::with_capacity(total_size);
    write_u32(&mut out, rdat.version.to_u32());
    write_u32(&mut out, wire_u32(CHUNK, "parts", part_count)?);
    for offset in offsets {
        write_u32(&mut out, offset);
    }
    for (part, payload) in rdat.parts.iter().zip(payloads) {
        write_u32(&mut out, part_type_id(part));
        // The specification requires the declared size itself to be aligned.
        write_u32(&mut out, wire_u32(CHUNK, "parts", payload.len())?);
        out.extend_from_slice(&payload);
    }
    Ok(out)
}

impl ChunkWriter for RuntimeData {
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
