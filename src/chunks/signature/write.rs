//! The writer of a signature chunk.

use alloc::vec::Vec;

use super::{HEADER_LEN, MinPrecision, Signature, Version};
use crate::chunks::{no_null, pad_words, sized, wire_u32};
use crate::util::{StringTableWriter, write_u32};
use crate::{ChunkWriteError, ChunkWriter};

impl ChunkWriter for Signature<'_> {
    fn fourcc(&self) -> [u8; 4] {
        self.fourcc
    }

    fn write_payload(&self) -> Result<Vec<u8>, ChunkWriteError> {
        let canonical = canonical(self)?;
        Ok(match &self.original {
            Some(original) => original.write(canonical),
            None => canonical,
        })
    }
}

/// Serialize a signature in the canonical layout: the header, the element
/// records, the semantic names, then the trailing data and zero padding to a
/// word.
///
/// # Errors
///
/// Returns [`ChunkWriteError`] when the `FourCC` is no signature tag, when a
/// semantic name holds a null byte, or when an element count, a
/// semantic-name offset or the serialized size exceeds its 32-bit wire
/// field.
pub(super) fn canonical(signature: &Signature<'_>) -> Result<Vec<u8>, ChunkWriteError> {
    let fourcc = signature.fourcc;
    let elements = &signature.elements;
    let version = Version::from_fourcc(fourcc).ok_or(ChunkWriteError::Invalid {
        chunk: fourcc,
        field: "fourcc",
        rule: "the tag is no signature tag",
    })?;

    let strings_start = sized(
        fourcc,
        "elements",
        elements
            .len()
            .checked_mul(version.stride())
            .and_then(|size| size.checked_add(HEADER_LEN)),
    )?;
    let mut strings = StringTableWriter::new(strings_start);
    let mut name_offsets = Vec::with_capacity(elements.len());
    for element in elements {
        no_null(fourcc, "semantic_name", element.semantic_name.as_bytes())?;
        name_offsets.push(strings.add(&element.semantic_name).ok_or(
            ChunkWriteError::TooLarge {
                chunk: fourcc,
                field: "semantic_name",
            },
        )?);
    }

    let total = sized(
        fourcc,
        "semantic_name",
        strings_start.checked_add(strings.len()),
    )?;
    let mut buf = Vec::with_capacity(total);
    write_u32(&mut buf, wire_u32(fourcc, "elements", elements.len())?);
    // The element records follow the header.
    write_u32(&mut buf, wire_u32(fourcc, "elements", HEADER_LEN)?);
    for (element, name_offset) in elements.iter().zip(name_offsets) {
        if version.has_stream() {
            write_u32(&mut buf, element.stream.unwrap_or(0));
        }
        write_u32(&mut buf, name_offset);
        write_u32(&mut buf, element.semantic_index);
        write_u32(&mut buf, element.system_value.to_u32());
        write_u32(&mut buf, element.component_type);
        write_u32(&mut buf, element.register);
        buf.push(element.mask);
        buf.push(element.rw_mask);
        buf.extend_from_slice(&element.padding.to_le_bytes());
        if version.has_min_precision() {
            write_u32(
                &mut buf,
                element.min_precision.map_or(0, MinPrecision::to_u32),
            );
        }
    }
    buf.extend_from_slice(&strings.finish());
    // A parsed signature keeps the padding of its compiler in the trailing
    // data; a new signature gets zero padding.
    buf.extend_from_slice(&signature.trailing_data);
    pad_words(&mut buf, 0);
    Ok(buf)
}
