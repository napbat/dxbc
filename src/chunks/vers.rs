//! The `VERS` chunk: the version of the DXC compiler that wrote the
//! container.
//!
//! The layout is `DxilCompilerVersion` of DXC's `DxilContainer.h`: the major
//! and the minor version, the flags, the commit count, and the size of a list
//! of up to two null-terminated strings, the commit identifier and the custom
//! version, then zero padding to a word.

use alloc::borrow::Cow;
use alloc::vec::Vec;
use core::fmt;

use crate::chunks::{Reader, WORD_LEN, no_null, pad_words, wire_u32};
use crate::util::write_u32;
use crate::{ChunkParseError, ChunkWriteError, ChunkWriter};

/// The `FourCC` of the chunk.
const CHUNK: [u8; 4] = *b"VERS";

/// The compiler version of a `VERS` chunk.
#[derive(Debug, Clone)]
pub struct CompilerVersion<'a> {
    /// DXC major version.
    pub major: u16,
    /// DXC minor version.
    pub minor: u16,
    /// `DxcVersionInfoFlags` bitmask.
    pub flags: u32,
    /// Source-control commit count.
    pub commit_count: u32,
    /// Source-control commit identifier bytes, when present.
    ///
    /// The published structure promises a null-terminated byte string but
    /// does not require UTF-8, so the raw bytes are retained.
    pub commit_sha: Option<Cow<'a, [u8]>>,
    /// Custom compiler version bytes, when present.
    pub custom_version: Option<Cow<'a, [u8]>>,
}

/// The length of the fixed header of a `VERS` payload in bytes, before the
/// list of strings.
const HEADER_LEN: usize = 16;

/// The number of strings that the list of a `VERS` payload holds at most:
/// the commit identifier and the custom version.
const STRING_COUNT: usize = 2;

impl<'a> CompilerVersion<'a> {
    /// Parse a `VERS` payload.
    ///
    /// # Errors
    ///
    /// Returns [`ChunkParseError::Truncated`] when the header does not fit,
    /// and [`ChunkParseError::Invalid`] when the payload is not padded to
    /// four bytes, the list size disagrees with the payload, the padding is
    /// not zero, or the list holds a string without a null byte or more than
    /// two strings.
    pub fn parse(data: &'a [u8]) -> Result<Self, ChunkParseError> {
        let reader = Reader::new(CHUNK, data);
        let major = reader.u16("major", 0)?;
        let minor = reader.u16("minor", 2)?;
        let flags = reader.u32("flags", 4)?;
        let commit_count = reader.u32("commit count", 8)?;
        let list_size = reader.size("string list size", 12)?;
        if !reader.len().is_multiple_of(WORD_LEN) {
            return Err(reader.invalid("payload", "the payload is not a multiple of 4 bytes"));
        }
        let list = reader
            .bytes("string list", HEADER_LEN, list_size)
            .map_err(|_| {
                reader.invalid(
                    "string list size",
                    "the string list reaches past the payload",
                )
            })?;
        let list_end = HEADER_LEN + list.len();
        let padding_len = reader.len() - list_end;
        if padding_len >= WORD_LEN {
            return Err(reader.invalid(
                "string list size",
                "the payload holds more than the padded string list",
            ));
        }
        reader.padding("padding", list_end, padding_len)?;

        let mut strings: [Option<Cow<'a, [u8]>>; STRING_COUNT] = [None, None];
        let mut rest = list;
        for slot in &mut strings {
            if rest.is_empty() {
                break;
            }
            let end = rest
                .iter()
                .position(|&byte| byte == 0)
                .ok_or(reader.invalid("string list", "a string has no null byte"))?;
            let (value, tail) = rest.split_at(end);
            *slot = Some(Cow::Borrowed(value));
            rest = tail.get(1..).unwrap_or_default();
        }
        if !rest.is_empty() {
            return Err(reader.invalid("string list", "the list holds more than two strings"));
        }

        let [commit_sha, custom_version] = strings;
        Ok(Self {
            major,
            minor,
            flags,
            commit_count,
            commit_sha,
            custom_version,
        })
    }
}

impl ChunkWriter for CompilerVersion<'_> {
    fn fourcc(&self) -> [u8; 4] {
        CHUNK
    }

    fn write_payload(&self) -> Result<Vec<u8>, ChunkWriteError> {
        let mut strings = Vec::new();
        if let Some(commit_sha) = &self.commit_sha {
            no_null(CHUNK, "commit_sha", commit_sha)?;
            strings.extend_from_slice(commit_sha);
            strings.push(0);
        }
        if let Some(custom_version) = &self.custom_version {
            if self.commit_sha.is_none() {
                // The custom string is the second item in the ordered list.
                strings.push(0);
            }
            no_null(CHUNK, "custom_version", custom_version)?;
            strings.extend_from_slice(custom_version);
            strings.push(0);
        }

        let list_size = wire_u32(CHUNK, "strings", strings.len())?;
        let mut out = Vec::with_capacity((HEADER_LEN + strings.len()).next_multiple_of(WORD_LEN));
        out.extend_from_slice(&self.major.to_le_bytes());
        out.extend_from_slice(&self.minor.to_le_bytes());
        write_u32(&mut out, self.flags);
        write_u32(&mut out, self.commit_count);
        write_u32(&mut out, list_size);
        out.extend_from_slice(&strings);
        pad_words(&mut out, 0);
        Ok(out)
    }
}

impl fmt::Display for CompilerVersion<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "// DXC Version: {}.{} (commit count {}",
            self.major, self.minor, self.commit_count
        )?;
        if let Some(sha) = &self.commit_sha {
            write!(f, ", {}", StringBytes(sha))?;
        }
        if let Some(custom) = &self.custom_version {
            write!(f, ", {}", StringBytes(custom))?;
        }
        writeln!(f, ", flags=0x{:08X})", self.flags)
    }
}

struct StringBytes<'a>(&'a [u8]);

impl fmt::Display for StringBytes<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if let Ok(value) = core::str::from_utf8(self.0) {
            f.write_str(value)
        } else {
            for byte in self.0 {
                write!(f, "\\x{byte:02X}")?;
            }
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_and_round_trips_current_dxc_layout() {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&1u16.to_le_bytes());
        bytes.extend_from_slice(&9u16.to_le_bytes());
        bytes.extend_from_slice(&0u32.to_le_bytes());
        bytes.extend_from_slice(&5402u32.to_le_bytes());
        bytes.extend_from_slice(&20u32.to_le_bytes());
        bytes.extend_from_slice(b"0d3ee6b5\0");
        bytes.extend_from_slice(b"1.9.0.5402\0");

        let version = CompilerVersion::parse(&bytes).expect("valid VERS");
        assert_eq!(version.commit_sha.as_deref(), Some(b"0d3ee6b5".as_slice()));
        assert_eq!(
            version.custom_version.as_deref(),
            Some(b"1.9.0.5402".as_slice())
        );
        assert_eq!(version.write_payload().expect("the chunk writes"), bytes);
    }

    #[test]
    fn non_utf8_version_bytes_are_preserved() {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&1u16.to_le_bytes());
        bytes.extend_from_slice(&9u16.to_le_bytes());
        bytes.extend_from_slice(&0u32.to_le_bytes());
        bytes.extend_from_slice(&0u32.to_le_bytes());
        bytes.extend_from_slice(&4u32.to_le_bytes());
        bytes.extend_from_slice(&[0xff, 0, 0x80, 0]);

        let version = CompilerVersion::parse(&bytes).expect("byte strings are valid VERS data");
        assert_eq!(version.commit_sha.as_deref(), Some([0xff].as_slice()));
        assert_eq!(version.custom_version.as_deref(), Some([0x80].as_slice()));
        assert_eq!(version.write_payload().expect("the chunk writes"), bytes);
    }

    fn header(list_size: u32) -> Vec<u8> {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&[1, 0, 9, 0]);
        bytes.extend_from_slice(&[0; 8]);
        bytes.extend_from_slice(&list_size.to_le_bytes());
        bytes
    }

    #[test]
    fn a_malformed_payload_gives_its_error() {
        let with = |list_size: u32, tail: &[u8]| {
            let mut bytes = header(list_size);
            bytes.extend_from_slice(tail);
            bytes
        };
        let invalid = |field, rule| ChunkParseError::Invalid {
            chunk: *b"VERS",
            field,
            rule,
        };
        let cases = [
            (
                "truncated header",
                header(0)[..14].to_vec(),
                ChunkParseError::Truncated {
                    chunk: *b"VERS",
                    field: "string list size",
                    offset: 12,
                    len: 4,
                    available: 14,
                },
            ),
            (
                "unaligned",
                with(1, b"\0\0"),
                invalid("payload", "the payload is not a multiple of 4 bytes"),
            ),
            (
                "list past payload",
                with(8, b"ab\0\0"),
                invalid(
                    "string list size",
                    "the string list reaches past the payload",
                ),
            ),
            (
                "extra bytes",
                with(0, b"\0\0\0\0"),
                invalid(
                    "string list size",
                    "the payload holds more than the padded string list",
                ),
            ),
            (
                "nonzero padding",
                with(2, b"a\0\x01\0"),
                invalid("padding", "the padding is not zero"),
            ),
            (
                "unterminated",
                with(4, b"abcd"),
                invalid("string list", "a string has no null byte"),
            ),
            (
                "three strings",
                with(4, b"a\0\0\0"),
                invalid("string list", "the list holds more than two strings"),
            ),
        ];
        for (name, bytes, expected) in cases {
            assert_eq!(
                CompilerVersion::parse(&bytes).map(|_| ()),
                Err(expected),
                "row {name}"
            );
        }
    }
}
