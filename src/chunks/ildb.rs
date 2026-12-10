//! ILDB chunk parser — embedded debug data blob.
//!
//! The ILDB chunk contains an embedded PDB or debug info blob.
//! We don't parse the PDB contents — just expose the raw bytes via
//! `Cow<'a, [u8]>` (zero-copy borrow on read, owned on mutation).

use alloc::borrow::Cow;
use alloc::vec::Vec;
use core::fmt;

use super::{ChunkWriteError, ChunkWriter};

/// Parsed ILDB (debug data) chunk.
#[derive(Debug, Clone)]
pub struct DebugData<'a> {
    /// Raw chunk payload for round-trip serialization.
    pub raw: Cow<'a, [u8]>,
}

/// Parse an ILDB chunk.
#[must_use]
pub fn parse_ildb(data: &[u8]) -> Option<DebugData<'_>> {
    Some(DebugData {
        raw: Cow::Borrowed(data),
    })
}

impl ChunkWriter for DebugData<'_> {
    fn fourcc(&self) -> [u8; 4] {
        *b"ILDB"
    }

    fn write_payload(&self) -> Result<Vec<u8>, ChunkWriteError> {
        Ok(self.raw.to_vec())
    }
}

impl fmt::Display for DebugData<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "// Debug Data: {} bytes", self.raw.len())
    }
}
