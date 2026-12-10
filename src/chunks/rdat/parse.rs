//! The parser of an `RDAT` payload.

use alloc::vec::Vec;

use super::types::{Part, PartType, RuntimeData, RuntimeDataVersion};
use super::write::canonical;
use super::{CHUNK, HEADER_LEN, PART_HEADER_LEN, TABLE_HEADER_LEN};
use crate::ChunkParseError;
use crate::chunks::{Original, Reader, WORD_LEN};
use crate::util::widen;

impl RuntimeData {
    /// Parse an `RDAT` payload.
    ///
    /// Gaps between the parts are allowed; the writer keeps them until a
    /// part is edited.
    ///
    /// # Errors
    ///
    /// Returns [`ChunkParseError::Unsupported`] for a version before 1.0,
    /// [`ChunkParseError::Truncated`] when the part offsets, a part header or
    /// a part reach past the payload, and [`ChunkParseError::Invalid`] when
    /// the payload, a part offset or a part size is not a multiple of four,
    /// a part starts inside the header or overlaps the part before it, a
    /// part has the invalid type, a string buffer does not end with a null
    /// byte, or a record table breaks its layout.
    pub fn parse(data: &[u8]) -> Result<Self, ChunkParseError> {
        let reader = Reader::new(CHUNK, data);
        if !reader.len().is_multiple_of(WORD_LEN) {
            return Err(reader.invalid("payload", "the payload size is not a multiple of four"));
        }
        let raw_version = reader.u32("version", 0)?;
        let version = RuntimeDataVersion::from_u32(raw_version)
            .ok_or(reader.unsupported("version", u64::from(raw_version)))?;
        let part_count = reader.size("part count", 4)?;
        let offsets = reader.records("part offsets", HEADER_LEN, part_count, WORD_LEN)?;
        let header_end = HEADER_LEN + offsets.len();

        let mut parts = Vec::with_capacity(part_count);
        let mut previous_end = header_end;
        for offset in offsets.as_chunks::<WORD_LEN>().0 {
            let part_offset = widen(u32::from_le_bytes(*offset));
            let (part, part_end) = read_part(&reader, header_end, previous_end, part_offset)?;
            parts.push(part);
            previous_end = part_end;
        }

        let mut runtime = Self {
            version,
            parts,
            original: None,
        };
        runtime.original = Some(Original::new(&reader, canonical(&runtime))?.into_owned());
        Ok(runtime)
    }
}

/// Read the part at `part_offset`, which follows the header that ends at
/// `header_end` and the part that ends at `previous_end`, and return it with
/// its end.
fn read_part(
    reader: &Reader<'_>,
    header_end: usize,
    previous_end: usize,
    part_offset: usize,
) -> Result<(Part, usize), ChunkParseError> {
    if part_offset < header_end {
        return Err(reader.invalid("part offset", "the part starts inside the header"));
    }
    if !part_offset.is_multiple_of(WORD_LEN) {
        return Err(reader.invalid("part offset", "the part offset is not a multiple of four"));
    }
    reader.bytes("part header", part_offset, PART_HEADER_LEN)?;
    // DXC's CheckedReader advances monotonically through offsets in table
    // order. Gaps are allowed, overlaps and backwards offsets are not.
    if part_offset < previous_end {
        return Err(reader.invalid("part offset", "the part overlaps the part before it"));
    }
    let part_type_value = reader.u32("part type", part_offset)?;
    let part_type = PartType::from_u32(part_type_value);
    if part_type == Some(PartType::Invalid) {
        return Err(reader.invalid("part type", "the part type is invalid"));
    }
    let part_size = reader.size("part size", part_offset + WORD_LEN)?;
    if !part_size.is_multiple_of(WORD_LEN) {
        return Err(reader.invalid("part size", "the part size is not a multiple of four"));
    }
    let data_start = part_offset + PART_HEADER_LEN;
    let part_data = reader.bytes("part data", data_start, part_size)?;

    let part = match part_type {
        Some(PartType::StringBuffer) => {
            if part_data.last().is_some_and(|&byte| byte != 0) {
                return Err(reader.invalid(
                    "string buffer",
                    "the string buffer does not end with a null byte",
                ));
            }
            Part::StringBuffer(Vec::from(part_data))
        }
        Some(PartType::IndexArrays) => {
            Part::IndexArrays(reader.u32s("index arrays", data_start, part_size / WORD_LEN)?)
        }
        Some(PartType::RawBytes) => Part::RawBytes(Vec::from(part_data)),
        Some(kind) if kind.is_record_table() => {
            record_table(reader, data_start, part_data, part_type_value)?
        }
        _ => Part::Unknown {
            part_type: part_type_value,
            data: Vec::from(part_data),
        },
    };
    Ok((part, data_start + part_size))
}

/// Read the record table `data` at `data_start` of the part type `part_type`.
fn record_table(
    reader: &Reader<'_>,
    data_start: usize,
    data: &[u8],
    part_type: u32,
) -> Result<Part, ChunkParseError> {
    if data.len() < TABLE_HEADER_LEN {
        return Err(reader.invalid(
            "record table",
            "the record table is shorter than its header",
        ));
    }
    let record_count = reader.size("record count", data_start)?;
    let record_stride = reader.u32("record stride", data_start + WORD_LEN)?;
    let stride = widen(record_stride);
    if stride == 0 || !stride.is_multiple_of(WORD_LEN) {
        return Err(reader.invalid(
            "record stride",
            "the record stride is not a positive multiple of four",
        ));
    }
    let records_len = data.len() - TABLE_HEADER_LEN;
    if record_count.checked_mul(stride) != Some(records_len) {
        return Err(reader.invalid("record count", "the records do not fill the part"));
    }
    let records = reader.bytes("records", data_start + TABLE_HEADER_LEN, records_len)?;
    Ok(Part::RecordTable {
        part_type,
        record_stride,
        records: records.chunks_exact(stride).map(Vec::from).collect(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ChunkWriter;
    use crate::chunks::words;

    fn runtime(version: RuntimeDataVersion, part: Part) -> RuntimeData {
        RuntimeData::new(version, alloc::vec![part])
    }

    #[test]
    fn the_writer_pads_a_part_to_a_word() {
        let runtime = runtime(
            RuntimeDataVersion::V1_0,
            Part::RawBytes(alloc::vec![1, 2, 3]),
        );
        let bytes = runtime.write_payload().expect("the chunk writes");
        assert_eq!(bytes.get(16..20), Some(&4u32.to_le_bytes()[..]));
        assert_eq!(
            RuntimeData::parse(&bytes)
                .expect("aligned RDAT")
                .parts
                .len(),
            1
        );
    }

    #[test]
    fn accepts_additive_versions_and_non_utf8_string_bytes() {
        let runtime = runtime(
            RuntimeDataVersion::Newer(0x11),
            Part::StringBuffer(alloc::vec![0xff, 0]),
        );
        let bytes = runtime.write_payload().expect("the chunk writes");
        let parsed = RuntimeData::parse(&bytes).expect("additive RDAT version");
        assert_eq!(parsed.version, RuntimeDataVersion::Newer(0x11));
        assert_eq!(parsed.write_payload().expect("the chunk writes"), bytes);
    }

    #[test]
    fn record_table_round_trips() {
        let bytes = words(&[0x10, 1, 12, 3, 16, 2, 4, 0xa, 0xb]);
        let parsed = RuntimeData::parse(&bytes).expect("valid record table");
        let Some(Part::RecordTable { records, .. }) = parsed.parts.first() else {
            panic!("record table expected");
        };
        assert_eq!(records.len(), 2);
        assert_eq!(parsed.write_payload().expect("the chunk writes"), bytes);
    }

    #[test]
    fn valid_noncanonical_offsets_are_preserved_until_edited() {
        let runtime = runtime(
            RuntimeDataVersion::V1_0,
            Part::RawBytes(alloc::vec![1, 2, 3, 4]),
        );
        let canonical = runtime.write_payload().expect("the chunk writes");
        let mut noncanonical = canonical.clone();
        noncanonical[8..12].copy_from_slice(&16u32.to_le_bytes());
        noncanonical.splice(12..12, [0xde, 0xad, 0xbe, 0xef]);

        let mut parsed = RuntimeData::parse(&noncanonical).expect("valid offset-based RDAT");
        assert_eq!(
            parsed.write_payload().expect("the chunk writes"),
            noncanonical
        );
        let Some(Part::RawBytes(data)) = parsed.parts.first_mut() else {
            panic!("raw bytes expected");
        };
        data[0] = 9;
        let edited = parsed.write_payload().expect("the chunk writes");
        assert_ne!(edited, noncanonical);
        assert_eq!(
            RuntimeData::parse(&edited)
                .expect("canonical edited RDAT")
                .parts
                .len(),
            1
        );
    }

    #[test]
    fn a_malformed_payload_gives_its_error() {
        let invalid = |field, rule| ChunkParseError::Invalid {
            chunk: CHUNK,
            field,
            rule,
        };
        let rows: [(&str, Vec<u8>, ChunkParseError); 13] = [
            (
                "unaligned_payload",
                alloc::vec![0x10, 0, 0, 0, 0, 0],
                invalid("payload", "the payload size is not a multiple of four"),
            ),
            (
                "prerelease_version",
                words(&[1, 0]),
                ChunkParseError::Unsupported {
                    chunk: CHUNK,
                    field: "version",
                    value: 1,
                },
            ),
            (
                "no_part_count",
                words(&[0x10]),
                ChunkParseError::Truncated {
                    chunk: CHUNK,
                    field: "part count",
                    offset: 4,
                    len: 4,
                    available: 4,
                },
            ),
            (
                "offsets_past_payload",
                words(&[0x10, 2, 16]),
                ChunkParseError::Truncated {
                    chunk: CHUNK,
                    field: "part offsets",
                    offset: 8,
                    len: 8,
                    available: 12,
                },
            ),
            (
                "part_in_header",
                words(&[0x10, 1, 8, 5, 0]),
                invalid("part offset", "the part starts inside the header"),
            ),
            (
                "unaligned_offset",
                words(&[0x10, 1, 14, 5, 0, 0]),
                invalid("part offset", "the part offset is not a multiple of four"),
            ),
            (
                "part_header_past_payload",
                words(&[0x10, 1, 12, 5]),
                ChunkParseError::Truncated {
                    chunk: CHUNK,
                    field: "part header",
                    offset: 12,
                    len: 8,
                    available: 16,
                },
            ),
            (
                "overlapping_parts",
                words(&[0x10, 2, 16, 20, 5, 4, 0, 5]),
                invalid("part offset", "the part overlaps the part before it"),
            ),
            (
                "invalid_part_type",
                words(&[0x10, 1, 12, 0, 0]),
                invalid("part type", "the part type is invalid"),
            ),
            (
                "unaligned_part_size",
                words(&[0x10, 1, 12, 5, 3, 0]),
                invalid("part size", "the part size is not a multiple of four"),
            ),
            (
                "string_unterminated",
                words(&[0x10, 1, 12, 1, 4, 0x4142_4344]),
                invalid(
                    "string buffer",
                    "the string buffer does not end with a null byte",
                ),
            ),
            (
                "zero_stride",
                words(&[0x10, 1, 12, 3, 8, 0, 0]),
                invalid(
                    "record stride",
                    "the record stride is not a positive multiple of four",
                ),
            ),
            (
                "records_short_of_part",
                words(&[0x10, 1, 12, 3, 12, 2, 4, 0]),
                invalid("record count", "the records do not fill the part"),
            ),
        ];
        for (name, data, expected) in rows {
            assert_eq!(
                RuntimeData::parse(&data).map(|_| ()),
                Err(expected),
                "row {name}"
            );
        }
    }
}
