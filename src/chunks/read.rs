//! The error of a chunk parser, and the bounded reader that the parsers share.
//!
//! A chunk payload is untrusted input. A parser reads each field through a
//! [`Reader`], which checks the bounds of the read and names the field in the
//! error. A parser returns a [`ChunkParseError`] when a payload does not hold
//! the layout of its chunk.

use alloc::vec::Vec;
use core::fmt;

use crate::chunks::WORD_LEN;
use crate::util::{Fourcc, widen};

/// Why a parser cannot read a chunk.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ChunkParseError {
    /// A field reaches past the end of the payload.
    Truncated {
        /// The `FourCC` of the chunk.
        chunk: [u8; 4],
        /// The name of the field.
        field: &'static str,
        /// The offset of the field in the payload.
        offset: usize,
        /// The length of the field in bytes.
        len: usize,
        /// The length of the payload in bytes.
        available: usize,
    },
    /// A field breaks a rule of the chunk format.
    Invalid {
        /// The `FourCC` of the chunk.
        chunk: [u8; 4],
        /// The name of the field.
        field: &'static str,
        /// The rule that the field breaks.
        rule: &'static str,
    },
    /// A field holds a value that names a layout this crate does not read,
    /// such as a version.
    Unsupported {
        /// The `FourCC` of the chunk.
        chunk: [u8; 4],
        /// The name of the field.
        field: &'static str,
        /// The value of the field.
        value: u64,
    },
}

impl ChunkParseError {
    /// Return the `FourCC` of the chunk that the error is about.
    #[must_use]
    pub const fn chunk(&self) -> [u8; 4] {
        match self {
            Self::Truncated { chunk, .. }
            | Self::Invalid { chunk, .. }
            | Self::Unsupported { chunk, .. } => *chunk,
        }
    }

    /// Return the name of the field that the error is about.
    #[must_use]
    pub const fn field(&self) -> &'static str {
        match self {
            Self::Truncated { field, .. }
            | Self::Invalid { field, .. }
            | Self::Unsupported { field, .. } => field,
        }
    }
}

impl fmt::Display for ChunkParseError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "{} field {}: ",
            Fourcc(self.chunk()),
            self.field()
        )?;
        match self {
            Self::Truncated {
                offset,
                len,
                available,
                ..
            } => write!(
                formatter,
                "{len} bytes at offset {offset:#x} reach past the {available}-byte payload"
            ),
            Self::Invalid { rule, .. } => formatter.write_str(rule),
            Self::Unsupported { value, .. } => {
                write!(formatter, "the value {value:#x} is not supported")
            }
        }
    }
}

impl core::error::Error for ChunkParseError {}

/// A bounded reader of the payload of one chunk.
///
/// Each read takes the offset from the start of the payload and the name of
/// the field, and returns [`ChunkParseError::Truncated`] when the field does
/// not fit in the payload.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Reader<'a> {
    chunk: [u8; 4],
    data: &'a [u8],
}

impl<'a> Reader<'a> {
    /// Create a reader of the payload `data` of the chunk `chunk`.
    pub(crate) const fn new(chunk: [u8; 4], data: &'a [u8]) -> Self {
        Self { chunk, data }
    }

    /// Return the payload.
    pub(crate) const fn data(&self) -> &'a [u8] {
        self.data
    }

    /// Return the length of the payload.
    pub(crate) const fn len(&self) -> usize {
        self.data.len()
    }

    /// Return the `len` bytes of the field `field` at `offset`.
    pub(crate) fn bytes(
        &self,
        field: &'static str,
        offset: usize,
        len: usize,
    ) -> Result<&'a [u8], ChunkParseError> {
        offset
            .checked_add(len)
            .and_then(|end| self.data.get(offset..end))
            .ok_or(ChunkParseError::Truncated {
                chunk: self.chunk,
                field,
                offset,
                len,
                available: self.data.len(),
            })
    }

    /// Return the `N` bytes of the field `field` at `offset`.
    pub(crate) fn array<const N: usize>(
        &self,
        field: &'static str,
        offset: usize,
    ) -> Result<[u8; N], ChunkParseError> {
        let bytes = self.bytes(field, offset, N)?;
        let mut out = [0; N];
        out.copy_from_slice(bytes);
        Ok(out)
    }

    /// Return the byte of the field `field` at `offset`.
    pub(crate) fn u8(&self, field: &'static str, offset: usize) -> Result<u8, ChunkParseError> {
        Ok(self.array::<1>(field, offset)?[0])
    }

    /// Return the little-endian `u16` of the field `field` at `offset`.
    pub(crate) fn u16(&self, field: &'static str, offset: usize) -> Result<u16, ChunkParseError> {
        Ok(u16::from_le_bytes(self.array(field, offset)?))
    }

    /// Return the little-endian `u32` of the field `field` at `offset`.
    pub(crate) fn u32(&self, field: &'static str, offset: usize) -> Result<u32, ChunkParseError> {
        Ok(u32::from_le_bytes(self.array(field, offset)?))
    }

    /// Return the little-endian `u64` of the field `field` at `offset`.
    pub(crate) fn u64(&self, field: &'static str, offset: usize) -> Result<u64, ChunkParseError> {
        Ok(u64::from_le_bytes(self.array(field, offset)?))
    }

    /// Return the little-endian `f32` of the field `field` at `offset`.
    pub(crate) fn f32(&self, field: &'static str, offset: usize) -> Result<f32, ChunkParseError> {
        Ok(f32::from_le_bytes(self.array(field, offset)?))
    }

    /// Return the little-endian `u32` of the field `field` at `offset`, a
    /// size, a count or an offset, as a `usize`. A value above `usize::MAX`
    /// saturates, so the bounds check that uses it refuses it.
    pub(crate) fn size(
        &self,
        field: &'static str,
        offset: usize,
    ) -> Result<usize, ChunkParseError> {
        self.u32(field, offset).map(widen)
    }

    /// Return the `count` little-endian `u32` values of the table `field` at
    /// `offset`.
    pub(crate) fn u32s(
        &self,
        field: &'static str,
        offset: usize,
        count: usize,
    ) -> Result<Vec<u32>, ChunkParseError> {
        let bytes = self.records(field, offset, count, WORD_LEN)?;
        Ok(bytes
            .as_chunks::<WORD_LEN>()
            .0
            .iter()
            .map(|word| u32::from_le_bytes(*word))
            .collect())
    }

    /// Check that the `len` bytes of the padding `field` at `offset` are
    /// zero.
    pub(crate) fn padding(
        &self,
        field: &'static str,
        offset: usize,
        len: usize,
    ) -> Result<(), ChunkParseError> {
        if self
            .bytes(field, offset, len)?
            .iter()
            .all(|&byte| byte == 0)
        {
            Ok(())
        } else {
            Err(self.invalid(field, "the padding is not zero"))
        }
    }

    /// Check that the reserved field `field` holds zero.
    pub(crate) fn reserved<T: Copy + Default + PartialEq>(
        &self,
        field: &'static str,
        value: T,
    ) -> Result<(), ChunkParseError> {
        if value == T::default() {
            Ok(())
        } else {
            Err(self.invalid(field, "the reserved field is not zero"))
        }
    }

    /// Return the null-terminated UTF-8 string of the field `field` at
    /// `offset`, without its null byte.
    pub(crate) fn c_str(
        &self,
        field: &'static str,
        offset: usize,
    ) -> Result<&'a str, ChunkParseError> {
        let tail = self.bytes(field, offset, 0).map(|_| &self.data[offset..])?;
        let end = tail
            .iter()
            .position(|&byte| byte == 0)
            .ok_or(self.invalid(field, "the string has no null byte"))?;
        core::str::from_utf8(&tail[..end])
            .map_err(|_| self.invalid(field, "the string is not UTF-8"))
    }

    /// Return the error of the field `field` that breaks the rule `rule`.
    pub(crate) const fn invalid(&self, field: &'static str, rule: &'static str) -> ChunkParseError {
        ChunkParseError::Invalid {
            chunk: self.chunk,
            field,
            rule,
        }
    }

    /// Return the error of the field `field` with the value `value`, which
    /// names a layout that the crate does not read.
    pub(crate) const fn unsupported(&self, field: &'static str, value: u64) -> ChunkParseError {
        ChunkParseError::Unsupported {
            chunk: self.chunk,
            field,
            value,
        }
    }

    /// Return the bytes of `count` records of `size` bytes each from
    /// `offset`, or the truncation of the field `field` when they do not fit
    /// in the payload. Call it before a count from the payload sizes an
    /// allocation.
    pub(crate) fn records(
        &self,
        field: &'static str,
        offset: usize,
        count: usize,
        size: usize,
    ) -> Result<&'a [u8], ChunkParseError> {
        let len = count.saturating_mul(size);
        self.bytes(field, offset, len)
    }
}

#[cfg(test)]
mod tests {
    use super::{ChunkParseError, Reader};

    /// A read inside the payload gives its little-endian value, and a read
    /// that reaches past the end, also through an overflow of its offset,
    /// names the field.
    #[test]
    fn a_read_gives_its_value_or_the_truncation_of_its_field() {
        let reader = Reader::new(*b"TEST", &[0x34, 0x12, 0x78, 0x56, b'a', 0, 0xFF]);
        assert_eq!(reader.u16("half", 0), Ok(0x1234));
        assert_eq!(reader.u32("word", 0), Ok(0x5678_1234));
        assert_eq!(reader.c_str("name", 4), Ok("a"));
        let truncated = |field, offset, len| ChunkParseError::Truncated {
            chunk: *b"TEST",
            field,
            offset,
            len,
            available: 7,
        };
        assert_eq!(reader.u32("word", 4), Err(truncated("word", 4, 4)));
        assert_eq!(
            reader.u32("word", usize::MAX),
            Err(truncated("word", usize::MAX, 4))
        );
        assert_eq!(
            reader.records("records", 0, usize::MAX, 8),
            Err(truncated("records", 0, usize::MAX))
        );
        assert_eq!(
            reader.c_str("name", 6),
            Err(reader.invalid("name", "the string has no null byte"))
        );
        assert_eq!(
            Reader::new(*b"TEST", &[0xFF, 0]).c_str("name", 0),
            Err(reader.invalid("name", "the string is not UTF-8"))
        );
    }
}
