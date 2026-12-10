//! The typed data of each chunk kind that the crate recognizes.
//!
//! Each module reads and writes one chunk kind, or one family of related
//! kinds, by its four-character code. [`ChunkData::parse`](crate::ChunkData::parse)
//! dispatches on the code, so a caller does not match on raw codes.

pub mod dxil;
pub mod hash;
pub mod ildn;
pub mod pdbi;
pub mod psv0;
pub mod rdat;
pub mod rdef;
pub mod rts0;
pub mod sfi0;
pub mod signature;
pub mod srci;
pub mod stat;
pub mod vers;

mod preserve;
pub(crate) mod read;
pub(crate) mod write;

use preserve::Original;
pub(crate) use read::Reader;
use write::{no_null, pad_words, require, reserved, sized, wire_u16, wire_u32};

/// The length in bytes of a word: the `u32` unit of the chunk layouts. The
/// chunks align their records, their sizes and their padding to it.
const WORD_LEN: usize = 4;

/// Return the little-endian bytes of `values`, the words of a test payload.
#[cfg(test)]
fn words(values: &[u32]) -> alloc::vec::Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}
