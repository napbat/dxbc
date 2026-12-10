//! The parser of a signature chunk.

use alloc::borrow::Cow;
use alloc::vec::Vec;

use super::write::canonical;
use super::{Element, HEADER_LEN, MinPrecision, Signature, SystemValue, Version};
use crate::ChunkParseError;
use crate::chunks::{Original, Reader, WORD_LEN};

/// The highest geometry-shader output stream that an element names.
const MAX_STREAM: u32 = 3;

/// The bits of a component mask: one bit for each of `x`, `y`, `z`, `w`.
const COMPONENT_BITS: u8 = 0xf;

impl<'a> Signature<'a> {
    /// Parse a signature chunk of `fourcc`, with the bytes after its last
    /// semantic name.
    ///
    /// # Errors
    ///
    /// Returns [`ChunkParseError::Unsupported`] when `fourcc` names no
    /// signature, [`ChunkParseError::Truncated`] when the header, the
    /// element records or a semantic name do not fit, and
    /// [`ChunkParseError::Invalid`] when a field breaks a rule of the
    /// format.
    pub fn parse(fourcc: [u8; 4], data: &'a [u8]) -> Result<Self, ChunkParseError> {
        let reader = Reader::new(fourcc, data);
        let version = Version::from_fourcc(fourcc)
            .ok_or(reader.unsupported("fourcc", u64::from(u32::from_le_bytes(fourcc))))?;
        let (elements, trailing_data, records_at) = parse_elements(reader, version)?;
        let mut signature = Self {
            fourcc,
            elements,
            trailing_data,
            records_at,
            original: None,
        };
        signature.original = Some(Original::new(&reader, canonical(&signature))?);
        Ok(signature)
    }
}

/// Parse the element records of `version`, the bytes after the last
/// referenced semantic name, and the offset of the first record.
fn parse_elements(
    reader: Reader<'_>,
    version: Version,
) -> Result<(Vec<Element<'_>>, Vec<u8>, usize), ChunkParseError> {
    let count = reader.size("element count", 0)?;
    let parameter_offset = reader.size("parameter offset", 4)?;
    if parameter_offset < HEADER_LEN || !parameter_offset.is_multiple_of(WORD_LEN) {
        return Err(reader.invalid(
            "parameter offset",
            "the offset points into the header or is not a multiple of 4",
        ));
    }
    let stride = version.stride();
    let records = reader.records("elements", parameter_offset, count, stride)?;
    let parameters_end = parameter_offset + records.len();

    let mut elements = Vec::with_capacity(count);
    let mut strings_end = parameters_end;
    for index in 0..count {
        let mut field = parameter_offset + index * stride;
        let stream = if version.has_stream() {
            let value = reader.u32("stream", field)?;
            field += WORD_LEN;
            if value > MAX_STREAM {
                return Err(reader.invalid("stream", "the stream is above 3"));
            }
            Some(value)
        } else {
            None
        };
        let name_offset = reader.size("semantic name offset", field)?;
        let semantic_index = reader.u32("semantic index", field + 4)?;
        let system_value = SystemValue::from_u32(reader.u32("system value", field + 8)?);
        let component_type = reader.u32("component type", field + 12)?;
        let register = reader.u32("register", field + 16)?;
        let mask = reader.u8("mask", field + 20)?;
        let rw_mask = reader.u8("read-write mask", field + 21)?;
        let padding = reader.u16("padding", field + 22)?;
        if mask & !COMPONENT_BITS != 0 {
            return Err(reader.invalid("mask", "the mask sets a bit above w"));
        }
        if rw_mask & !COMPONENT_BITS != 0 {
            return Err(reader.invalid("read-write mask", "the mask sets a bit above w"));
        }
        let min_precision = if version.has_min_precision() {
            Some(MinPrecision::from_u32(
                reader.u32("min precision", field + 24)?,
            ))
        } else {
            None
        };

        if name_offset < parameters_end {
            return Err(reader.invalid(
                "semantic name offset",
                "the name points into the header or the element records",
            ));
        }
        let semantic_name = reader.c_str("semantic name", name_offset)?;
        strings_end = strings_end.max(name_offset + semantic_name.len() + 1);

        elements.push(Element {
            semantic_name: Cow::Borrowed(semantic_name),
            semantic_index,
            system_value,
            component_type,
            register,
            mask,
            rw_mask,
            padding,
            stream,
            min_precision,
        });
    }

    let trailing = reader.data().get(strings_end..).unwrap_or_default();
    Ok((elements, Vec::from(trailing), parameter_offset))
}
