//! The `ILDN` chunk: the debug name of a shader, the name of its source file
//! or of its debug data.
//!
//! The layout is `DxilShaderDebugName` of DXC's `DxilContainer.h`: the
//! reserved `u16` flags and the `u16` length of the name, then the UTF-8 name,
//! its null byte, and zero padding to a word.

use alloc::borrow::Cow;
use alloc::vec::Vec;
use core::fmt;

use crate::chunks::{Reader, WORD_LEN, no_null, pad_words, reserved, wire_u16};
use crate::{ChunkParseError, ChunkWriteError, ChunkWriter};

/// The `FourCC` of the chunk.
const CHUNK: [u8; 4] = *b"ILDN";

/// The offset of the name in the payload: after the `u16` flags and the
/// `u16` name length.
const NAME_OFFSET: usize = 4;

/// The debug name of an `ILDN` chunk.
#[derive(Debug, Clone)]
pub struct DebugName<'a> {
    /// Reserved flags field. A conforming ILDN chunk always stores zero.
    pub flags: u16,
    /// The debug name / original file path.
    pub name: Cow<'a, str>,
}

impl<'a> DebugName<'a> {
    /// Parse an `ILDN` payload. The name borrows `data`.
    ///
    /// # Errors
    ///
    /// Returns [`ChunkParseError::Truncated`] when the payload is shorter
    /// than its 4-byte header, and [`ChunkParseError::Invalid`] when the
    /// flags are not zero, the payload is not the name padded to four bytes,
    /// the name holds a null byte or is not UTF-8, or the padding is not
    /// zero.
    pub fn parse(data: &'a [u8]) -> Result<Self, ChunkParseError> {
        let reader = Reader::new(CHUNK, data);
        let flags = reader.u16("flags", 0)?;
        let name_len = usize::from(reader.u16("name length", 2)?);
        reader.reserved("flags", flags)?;
        let terminator = NAME_OFFSET + name_len;
        let unpadded_size = terminator + 1;
        if unpadded_size.next_multiple_of(WORD_LEN) != reader.len() {
            return Err(reader.invalid(
                "name length",
                "the payload is not the name and its null byte padded to four bytes",
            ));
        }
        let name = reader.bytes("name", NAME_OFFSET, name_len)?;
        if name.contains(&0) {
            return Err(reader.invalid("name", "the name holds a null byte"));
        }
        if reader.u8("name terminator", terminator)? != 0 {
            return Err(reader.invalid("name terminator", "the name ends without a null byte"));
        }
        reader.padding("padding", unpadded_size, reader.len() - unpadded_size)?;
        let name = core::str::from_utf8(name)
            .map_err(|_| reader.invalid("name", "the name is not UTF-8"))?;
        Ok(Self {
            flags,
            name: Cow::Borrowed(name),
        })
    }
}

impl ChunkWriter for DebugName<'_> {
    fn fourcc(&self) -> [u8; 4] {
        CHUNK
    }

    fn write_payload(&self) -> Result<Vec<u8>, ChunkWriteError> {
        reserved(CHUNK, "flags", self.flags)?;
        no_null(CHUNK, "name", self.name.as_bytes())?;
        let name = self.name.as_bytes();
        let name_len = wire_u16(CHUNK, "name", name.len())?;
        let mut buf = Vec::with_capacity((NAME_OFFSET + name.len() + 1).next_multiple_of(WORD_LEN));
        buf.extend_from_slice(&self.flags.to_le_bytes());
        buf.extend_from_slice(&name_len.to_le_bytes());
        buf.extend_from_slice(name);
        buf.push(0);
        pad_words(&mut buf, 0);
        Ok(buf)
    }
}

impl fmt::Display for DebugName<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "// Debug Name: {}", self.name)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn name_round_trips_with_its_padding() {
        let bytes = *b"\0\0\x06\0a.hlsl\0\0";
        let parsed = DebugName::parse(&bytes).expect("valid ILDN");
        assert_eq!(parsed.name, "a.hlsl");
        assert_eq!(parsed.write_payload().expect("the chunk writes"), bytes);
    }

    #[test]
    fn a_malformed_payload_gives_its_error() {
        let invalid = |field, rule| ChunkParseError::Invalid {
            chunk: CHUNK,
            field,
            rule,
        };
        let size_rule = "the payload is not the name and its null byte padded to four bytes";
        let rows: [(&str, &[u8], ChunkParseError); 8] = [
            (
                "empty",
                b"",
                ChunkParseError::Truncated {
                    chunk: CHUNK,
                    field: "flags",
                    offset: 0,
                    len: 2,
                    available: 0,
                },
            ),
            (
                "flags",
                b"\x01\0\x01\0a\0\0\0",
                invalid("flags", "the reserved field is not zero"),
            ),
            (
                "unpadded",
                b"\0\0\x01\0a\0",
                invalid("name length", size_rule),
            ),
            (
                "long_length",
                b"\0\0\x04\0a\0\0\0",
                invalid("name length", size_rule),
            ),
            (
                "inner_null",
                b"\0\0\x03\0a\0b\0",
                invalid("name", "the name holds a null byte"),
            ),
            (
                "no_terminator",
                b"\0\0\x03\0abcd",
                invalid("name terminator", "the name ends without a null byte"),
            ),
            (
                "padding",
                b"\0\0\x01\0a\0\0\x01",
                invalid("padding", "the padding is not zero"),
            ),
            (
                "not_utf8",
                b"\0\0\x01\0\xff\0\0\0",
                invalid("name", "the name is not UTF-8"),
            ),
        ];
        for (name, data, expected) in rows {
            assert_eq!(
                DebugName::parse(data).map(|_| ()),
                Err(expected),
                "row {name}"
            );
        }
    }
}
