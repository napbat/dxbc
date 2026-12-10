//! The `PDBI` chunk of a DXC program database: the runtime data (`RDAT`)
//! that states how the shader was compiled.
//!
//! The layout is `DxilShaderPDBInfo` of DXC's `DxilContainer.h`: the `u16`
//! version, the `u16` compression type, the `u32` stored size and the `u32`
//! uncompressed size, then the stored `RDAT` stream, compressed with zlib or
//! not. The crate keeps the stored bytes and does not decompress them.

use alloc::borrow::Cow;
use alloc::vec::Vec;
use core::fmt;

use crate::chunks::{Reader, require, wire_u32};
use crate::util::write_u32;
use crate::{ChunkParseError, ChunkWriteError, ChunkWriter};

/// The size in bytes of the header: two `u16` and two `u32` fields.
const HEADER_LEN: usize = 12;

/// The `FourCC` of the chunk.
const CHUNK: [u8; 4] = *b"PDBI";

/// Published `DxilShaderPDBInfoVersion` values.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Version {
    /// Initial and currently latest PDB-info layout.
    V0,
}

impl Version {
    fn from_u16(value: u16) -> Option<Self> {
        (value == 0).then_some(Self::V0)
    }

    const fn to_u16(self) -> u16 {
        match self {
            Self::V0 => 0,
        }
    }
}

/// Published `DxilShaderPDBInfoCompressionType` values.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Compression {
    /// The RDAT bytes are stored directly.
    Uncompressed,
    /// The RDAT bytes are stored as a zlib stream.
    Zlib,
}

impl Compression {
    fn from_u16(value: u16) -> Option<Self> {
        match value {
            0 => Some(Self::Uncompressed),
            1 => Some(Self::Zlib),
            _ => None,
        }
    }

    const fn to_u16(self) -> u16 {
        match self {
            Self::Uncompressed => 0,
            Self::Zlib => 1,
        }
    }
}

/// Published `DxilShaderPDBInfo` header and its stored RDAT bytes.
#[derive(Debug, Clone)]
pub struct ShaderPdbInfo<'a> {
    /// PDB-info format version.
    pub version: Version,
    /// Storage compression applied to `data`.
    pub compression: Compression,
    /// Size of the RDAT stream after decompression.
    pub uncompressed_size_in_bytes: u32,
    /// Stored RDAT bytes (raw or zlib-compressed according to `compression`).
    pub data: Cow<'a, [u8]>,
}

impl<'a> ShaderPdbInfo<'a> {
    /// Parse a published `DxilShaderPDBInfo` payload.
    ///
    /// # Errors
    ///
    /// Return a [`ChunkParseError`] when the header reaches past the payload,
    /// when the version or the compression is not a published value, when the
    /// stored size is not the size of the bytes after the header, or when an
    /// uncompressed stream states another uncompressed size.
    pub fn parse(data: &'a [u8]) -> Result<Self, ChunkParseError> {
        let reader = Reader::new(CHUNK, data);
        let version = reader.u16("version", 0)?;
        let version =
            Version::from_u16(version).ok_or(reader.unsupported("version", version.into()))?;
        let compression = reader.u16("compression type", 2)?;
        let compression = Compression::from_u16(compression)
            .ok_or(reader.unsupported("compression type", compression.into()))?;
        let stored_size = reader.u32("size in bytes", 4)?;
        let uncompressed_size_in_bytes = reader.u32("uncompressed size in bytes", 8)?;
        let stored = data.get(HEADER_LEN..).unwrap_or_default();
        if usize::try_from(stored_size).ok() != Some(stored.len()) {
            return Err(reader.invalid(
                "size in bytes",
                "the size is not the size of the bytes after the header",
            ));
        }
        if compression == Compression::Uncompressed && stored_size != uncompressed_size_in_bytes {
            return Err(reader.invalid(
                "uncompressed size in bytes",
                "uncompressed data must have the stated size",
            ));
        }
        Ok(Self {
            version,
            compression,
            uncompressed_size_in_bytes,
            data: Cow::Borrowed(stored),
        })
    }
}

impl ChunkWriter for ShaderPdbInfo<'_> {
    fn fourcc(&self) -> [u8; 4] {
        CHUNK
    }

    fn write_payload(&self) -> Result<Vec<u8>, ChunkWriteError> {
        if self.compression == Compression::Uncompressed {
            require(
                CHUNK,
                "uncompressed_size_in_bytes",
                usize::try_from(self.uncompressed_size_in_bytes).ok() == Some(self.data.len()),
                "uncompressed data must have the stated size",
            )?;
        }
        let stored_size = wire_u32(CHUNK, "data", self.data.len())?;
        let mut output = Vec::with_capacity(HEADER_LEN + self.data.len());
        output.extend_from_slice(&self.version.to_u16().to_le_bytes());
        output.extend_from_slice(&self.compression.to_u16().to_le_bytes());
        write_u32(&mut output, stored_size);
        write_u32(&mut output, self.uncompressed_size_in_bytes);
        output.extend_from_slice(&self.data);
        Ok(output)
    }
}

impl fmt::Display for ShaderPdbInfo<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let compression = match self.compression {
            Compression::Uncompressed => "uncompressed",
            Compression::Zlib => "zlib",
        };
        writeln!(
            f,
            "// Shader PDB Info: {compression}, stored={} bytes, uncompressed={} bytes",
            self.data.len(),
            self.uncompressed_size_in_bytes
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn published_header_roundtrips() {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&0u16.to_le_bytes());
        bytes.extend_from_slice(&0u16.to_le_bytes());
        bytes.extend_from_slice(&4u32.to_le_bytes());
        bytes.extend_from_slice(&4u32.to_le_bytes());
        bytes.extend_from_slice(b"RDAT");
        let parsed = ShaderPdbInfo::parse(&bytes).expect("valid PDBI");
        assert_eq!(parsed.write_payload().expect("the chunk writes"), bytes);
    }

    #[test]
    fn a_malformed_payload_gives_its_error() {
        let header = |version: u16, compression: u16, stored: u32, uncompressed: u32| {
            let mut bytes = Vec::new();
            bytes.extend_from_slice(&version.to_le_bytes());
            bytes.extend_from_slice(&compression.to_le_bytes());
            bytes.extend_from_slice(&stored.to_le_bytes());
            bytes.extend_from_slice(&uncompressed.to_le_bytes());
            bytes
        };
        let cases = [
            (
                "truncated header",
                alloc::vec![0; 6],
                ChunkParseError::Truncated {
                    chunk: CHUNK,
                    field: "size in bytes",
                    offset: 4,
                    len: 4,
                    available: 6,
                },
            ),
            (
                "future version",
                header(1, 0, 0, 0),
                ChunkParseError::Unsupported {
                    chunk: CHUNK,
                    field: "version",
                    value: 1,
                },
            ),
            (
                "unknown compression",
                header(0, 2, 0, 0),
                ChunkParseError::Unsupported {
                    chunk: CHUNK,
                    field: "compression type",
                    value: 2,
                },
            ),
            (
                "stored size past the payload",
                header(0, 1, 4, 0),
                ChunkParseError::Invalid {
                    chunk: CHUNK,
                    field: "size in bytes",
                    rule: "the size is not the size of the bytes after the header",
                },
            ),
            (
                "inconsistent uncompressed size",
                header(0, 0, 0, 1),
                ChunkParseError::Invalid {
                    chunk: CHUNK,
                    field: "uncompressed size in bytes",
                    rule: "uncompressed data must have the stated size",
                },
            ),
        ];
        for (name, bytes, expected) in cases {
            assert_eq!(
                ShaderPdbInfo::parse(&bytes).err(),
                Some(expected),
                "row {name}"
            );
        }
    }
}
