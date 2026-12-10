//! The payload of a parsed chunk, kept so that a write of the unchanged value
//! gives the payload again.
//!
//! The layout of some chunks lets a value have more than one encoding: gaps
//! between records, the order of records, the padding. A parser of such a
//! chunk keeps the payload with the canonical encoding of the parsed value,
//! and the writer gives the payload again until the value changes.

use alloc::borrow::Cow;
use alloc::vec::Vec;

use crate::chunks::Reader;
use crate::{ChunkParseError, ChunkWriteError};

/// The payload of a parsed chunk and the canonical encoding of its value.
#[derive(Debug, Clone)]
pub(crate) struct Original<'a> {
    bytes: Cow<'a, [u8]>,
    canonical: Vec<u8>,
}

impl<'a> Original<'a> {
    /// Keep the payload of `reader`, whose parsed value has the canonical
    /// encoding `canonical`.
    ///
    /// The parser checks the rules of the writer, so a parsed value writes.
    /// A payload whose value does not write is no valid chunk.
    pub(crate) fn new(
        reader: &Reader<'a>,
        canonical: Result<Vec<u8>, ChunkWriteError>,
    ) -> Result<Self, ChunkParseError> {
        Ok(Self {
            bytes: Cow::Borrowed(reader.data()),
            canonical: canonical
                .map_err(|_| reader.invalid("payload", "the value does not write back"))?,
        })
    }

    /// Return the original with a copy of the payload, for a value that does
    /// not borrow its payload.
    pub(crate) fn into_owned(self) -> Original<'static> {
        Original {
            bytes: Cow::Owned(self.bytes.into_owned()),
            canonical: self.canonical,
        }
    }

    /// Return the payload when the value still has the canonical encoding
    /// `canonical` of the parse, and `canonical` otherwise.
    pub(crate) fn write(&self, canonical: Vec<u8>) -> Vec<u8> {
        if canonical == self.canonical {
            self.bytes.to_vec()
        } else {
            canonical
        }
    }
}
