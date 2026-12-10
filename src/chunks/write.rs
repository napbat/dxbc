//! The error of a chunk writer, and the checks and the helpers that the
//! writers share.
//!
//! A chunk value has public fields, so a caller can set a value that the
//! wire format cannot store. A writer checks each such field and returns a
//! [`ChunkWriteError`] instead of a chunk that a reader refuses.

use alloc::vec::Vec;
use core::fmt;

use crate::chunks::WORD_LEN;
use crate::util::Fourcc;

/// Why a [`ChunkWriter`](crate::ChunkWriter) cannot write a chunk.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ChunkWriteError {
    /// A reserved field holds a value other than zero.
    Reserved {
        /// The `FourCC` of the chunk.
        chunk: [u8; 4],
        /// The name of the field.
        field: &'static str,
    },
    /// A string holds a null byte. The chunk ends each string with a null
    /// byte, so a reader would read a shorter string.
    NullByte {
        /// The `FourCC` of the chunk.
        chunk: [u8; 4],
        /// The name of the field.
        field: &'static str,
    },
    /// A size, a count or an offset does not fit in its wire field.
    TooLarge {
        /// The `FourCC` of the chunk.
        chunk: [u8; 4],
        /// The name of the field.
        field: &'static str,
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
}

impl fmt::Display for ChunkWriteError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (Self::Reserved { chunk, field }
        | Self::NullByte { chunk, field }
        | Self::TooLarge { chunk, field }
        | Self::Invalid { chunk, field, .. }) = self;
        write!(formatter, "{} field {field}: ", Fourcc(*chunk))?;
        match self {
            Self::Reserved { .. } => formatter.write_str("a reserved field must be zero"),
            Self::NullByte { .. } => formatter.write_str("the string holds a null byte"),
            Self::TooLarge { .. } => formatter.write_str("the value exceeds its wire field"),
            Self::Invalid { rule, .. } => formatter.write_str(rule),
        }
    }
}

impl core::error::Error for ChunkWriteError {}

/// Returns `value` as the `u32` of the wire field `field`.
pub(crate) fn wire_u32(
    chunk: [u8; 4],
    field: &'static str,
    value: usize,
) -> Result<u32, ChunkWriteError> {
    u32::try_from(value).map_err(|_| ChunkWriteError::TooLarge { chunk, field })
}

/// Returns `value` as the `u16` of the wire field `field`.
pub(crate) fn wire_u16(
    chunk: [u8; 4],
    field: &'static str,
    value: usize,
) -> Result<u16, ChunkWriteError> {
    u16::try_from(value).map_err(|_| ChunkWriteError::TooLarge { chunk, field })
}

/// Returns the result of a checked size computation of the field `field`.
pub(crate) fn sized(
    chunk: [u8; 4],
    field: &'static str,
    value: Option<usize>,
) -> Result<usize, ChunkWriteError> {
    value.ok_or(ChunkWriteError::TooLarge { chunk, field })
}

/// Checks that the reserved field `field` holds zero.
pub(crate) fn reserved<T: Copy + Default + PartialEq>(
    chunk: [u8; 4],
    field: &'static str,
    value: T,
) -> Result<(), ChunkWriteError> {
    if value == T::default() {
        Ok(())
    } else {
        Err(ChunkWriteError::Reserved { chunk, field })
    }
}

/// Checks that the string field `field` holds no null byte.
pub(crate) fn no_null(
    chunk: [u8; 4],
    field: &'static str,
    value: &[u8],
) -> Result<(), ChunkWriteError> {
    if value.contains(&0) {
        Err(ChunkWriteError::NullByte { chunk, field })
    } else {
        Ok(())
    }
}

/// Checks that `holds` is true, or returns the rule `rule` of the field
/// `field` as the error.
pub(crate) fn require(
    chunk: [u8; 4],
    field: &'static str,
    holds: bool,
    rule: &'static str,
) -> Result<(), ChunkWriteError> {
    if holds {
        Ok(())
    } else {
        Err(ChunkWriteError::Invalid { chunk, field, rule })
    }
}

/// Appends `fill` bytes to `output` until its length is a multiple of a
/// word.
pub(crate) fn pad_words(output: &mut Vec<u8>, fill: u8) {
    output.resize(output.len().next_multiple_of(WORD_LEN), fill);
}

#[cfg(test)]
mod tests {
    use alloc::borrow::Cow;
    use alloc::vec::Vec;

    use super::ChunkWriteError;
    use crate::ChunkWriter;
    use crate::chunks::{dxil::Program, ildn::DebugName, vers::CompilerVersion};

    fn dxil(major_version: u8) -> Program<'static> {
        Program {
            fourcc: *b"DXIL",
            shader_kind: 0,
            major_version,
            minor_version: 0,
            version_reserved: 0,
            dxil_version: 0x106,
            bitcode_prefix: Cow::Borrowed(&[]),
            bitcode: Cow::Borrowed(&[0x42, 0x43, 0xc0, 0xde]),
            program_suffix: Cow::Borrowed(&[]),
            chunk_suffix: Cow::Borrowed(&[]),
        }
    }

    #[test]
    fn a_writer_refuses_a_field_that_the_wire_format_cannot_store() {
        let version = |sha: &'static [u8]| CompilerVersion {
            major: 1,
            minor: 8,
            flags: 0,
            commit_count: 0,
            commit_sha: Some(Cow::Borrowed(sha)),
            custom_version: None,
        };
        let rows: [(&str, &dyn ChunkWriter, Option<ChunkWriteError>); 6] = [
            (
                "ildn_reserved",
                &DebugName {
                    flags: 1,
                    name: Cow::Borrowed("a.hlsl"),
                },
                Some(ChunkWriteError::Reserved {
                    chunk: *b"ILDN",
                    field: "flags",
                }),
            ),
            (
                "ildn_null",
                &DebugName {
                    flags: 0,
                    name: Cow::Borrowed("a\0.hlsl"),
                },
                Some(ChunkWriteError::NullByte {
                    chunk: *b"ILDN",
                    field: "name",
                }),
            ),
            (
                "ildn_valid",
                &DebugName {
                    flags: 0,
                    name: Cow::Borrowed("a.hlsl"),
                },
                None,
            ),
            (
                "vers_null",
                &version(b"ab\0c"),
                Some(ChunkWriteError::NullByte {
                    chunk: *b"VERS",
                    field: "commit_sha",
                }),
            ),
            (
                "dxil_major_nibble",
                &dxil(16),
                Some(ChunkWriteError::Invalid {
                    chunk: *b"DXIL",
                    field: "major_version",
                    rule: "the version has four bits",
                }),
            ),
            ("dxil_valid", &dxil(6), None),
        ];
        for (row, writer, expected) in rows {
            let written: Result<Vec<u8>, ChunkWriteError> = writer.write_payload();
            assert_eq!(written.err(), expected, "row {row}");
        }
    }
}
