//! The `HASH` chunk: the digest of a Shader Model 6 program.
//!
//! The layout is `DxilShaderHash` of DXC's `DxilContainer.h`: the `u32`
//! flags (`DxilShaderHashFlags`) and the 16-byte digest.

use alloc::vec::Vec;
use core::fmt;

use crate::chunks::Reader;
use crate::util::write_u32;
use crate::{ChunkParseError, ChunkWriteError, ChunkWriter};

/// The `FourCC` of the chunk.
const CHUNK: [u8; 4] = *b"HASH";

/// The length of a `HASH` payload in bytes: the `u32` flags and the 16-byte
/// digest.
const PAYLOAD_LEN: usize = 20;

/// The digest of a `HASH` chunk.
#[derive(Debug, Clone)]
pub struct ShaderDigest {
    /// The flags (`DxilShaderHashFlags`).
    pub flags: u32,
    /// The 16-byte digest.
    pub bytes: [u8; 16],
}

impl ShaderDigest {
    /// Parse a `HASH` payload.
    ///
    /// # Errors
    ///
    /// Returns [`ChunkParseError::Invalid`] when the payload is not 20 bytes.
    pub fn parse(data: &[u8]) -> Result<Self, ChunkParseError> {
        let reader = Reader::new(CHUNK, data);
        if reader.len() != PAYLOAD_LEN {
            return Err(reader.invalid("payload", "the payload is not 20 bytes"));
        }
        Ok(Self {
            flags: reader.u32("flags", 0)?,
            bytes: reader.array("digest", 4)?,
        })
    }
}

impl ChunkWriter for ShaderDigest {
    fn fourcc(&self) -> [u8; 4] {
        CHUNK
    }

    fn write_payload(&self) -> Result<Vec<u8>, ChunkWriteError> {
        let mut buf = Vec::with_capacity(PAYLOAD_LEN);
        write_u32(&mut buf, self.flags);
        buf.extend_from_slice(&self.bytes);
        Ok(buf)
    }
}

impl fmt::Display for ShaderDigest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "// Hash: ")?;
        for byte in self.bytes {
            write!(f, "{byte:02x}")?;
        }

        if self.flags != 0 {
            write!(f, " (flags=0x{:08X})", self.flags)?;
        }
        writeln!(f)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_published_dxil_shader_hash_layout() {
        let mut bytes = [0u8; 20];
        bytes[..4].copy_from_slice(&1u32.to_le_bytes());
        bytes[4..].copy_from_slice(&[0x5a; 16]);

        let parsed = ShaderDigest::parse(&bytes).expect("valid HASH");
        assert_eq!(parsed.flags, 1);
        assert_eq!(parsed.bytes, [0x5a; 16]);
        assert_eq!(parsed.write_payload().expect("the chunk writes"), bytes);
    }

    #[test]
    fn a_malformed_payload_gives_its_error() {
        let bytes = [0u8; 21];
        for (name, data) in [("short", &bytes[..8]), ("long", &bytes[..])] {
            assert_eq!(
                ShaderDigest::parse(data).map(|_| ()),
                Err(ChunkParseError::Invalid {
                    chunk: CHUNK,
                    field: "payload",
                    rule: "the payload is not 20 bytes",
                }),
                "row {name}"
            );
        }
    }
}
