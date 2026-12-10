//! Shared low-level helpers for reading and writing binary data.

use alloc::collections::BTreeMap;
use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;

/// Return the `W` bytes at offset `O` of the fixed-size structure `raw`.
///
/// A compile-time assertion proves that the field is in `raw`, so the
/// fallback never runs.
pub(crate) fn field<const N: usize, const O: usize, const W: usize>(raw: &[u8; N]) -> [u8; W] {
    const { assert!(O + W <= N) }
    raw.get(O..)
        .and_then(<[u8]>::first_chunk::<W>)
        .copied()
        .unwrap_or([0; W])
}

/// Return the little-endian `u16` at offset `O` of the fixed-size structure `raw`.
pub(crate) fn le_u16<const N: usize, const O: usize>(raw: &[u8; N]) -> u16 {
    u16::from_le_bytes(field::<N, O, 2>(raw))
}

/// Return the little-endian `u32` at offset `O` of the fixed-size structure `raw`.
pub(crate) fn le_u32<const N: usize, const O: usize>(raw: &[u8; N]) -> u32 {
    u32::from_le_bytes(field::<N, O, 4>(raw))
}

/// Return the little-endian `u64` at offset `O` of the fixed-size structure `raw`.
pub(crate) fn le_u64<const N: usize, const O: usize>(raw: &[u8; N]) -> u64 {
    u64::from_le_bytes(field::<N, O, 8>(raw))
}

/// Return the 4-byte tag at offset `O` of the fixed-size structure `raw`.
pub(crate) fn tag<const N: usize, const O: usize>(raw: &[u8; N]) -> [u8; 4] {
    field::<N, O, 4>(raw)
}

/// A four-character code as text: each byte that is not printable ASCII
/// is escaped.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Fourcc(pub(crate) [u8; 4]);

impl fmt::Display for Fourcc {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0
            .iter()
            .try_for_each(|byte| write!(f, "{}", char::from(*byte).escape_default()))
    }
}

/// Return the first four bytes of `bytes`, padded with zeros when the input
/// is shorter, as the magic number that an error names.
pub(crate) fn leading_magic(bytes: &[u8]) -> [u8; 4] {
    let mut found = [0; 4];
    found
        .iter_mut()
        .zip(bytes)
        .for_each(|(slot, byte)| *slot = *byte);
    found
}

/// Widen a 32-bit size, count or offset of the input to `usize`. A value
/// above `usize::MAX` saturates, so the bounds check that follows refuses it.
pub(crate) fn widen(value: u32) -> usize {
    usize::try_from(value).unwrap_or(usize::MAX)
}

/// Append a little-endian `u32` to a byte buffer.
pub(crate) fn write_u32(output: &mut Vec<u8>, value: u32) {
    output.extend_from_slice(&value.to_le_bytes());
}

/// A write-side string table that collects null-terminated strings,
/// deduplicates them, and produces a compact byte blob.
///
/// Strings are stored in insertion order. Duplicate strings reuse the
/// offset of the first occurrence.
pub(crate) struct StringTableWriter {
    /// Absolute byte offset where the string table will be placed
    /// in the final chunk payload.
    base: usize,
    /// Maps string content → relative offset within the table.
    map: BTreeMap<String, usize>,
    /// The raw bytes of the string table built so far.
    buf: Vec<u8>,
}

impl StringTableWriter {
    /// Create a new writer. `base_offset` is the absolute position in the
    /// chunk payload where the string table blob will be written.
    #[must_use]
    pub(crate) fn new(base_offset: usize) -> Self {
        Self {
            base: base_offset,
            map: BTreeMap::new(),
            buf: Vec::new(),
        }
    }

    /// Insert a string into the table and return its **absolute** offset
    /// (i.e. `base_offset + relative_position`).
    ///
    /// If the string was already added, the previous offset is returned.
    /// Returns `None`, and adds nothing, when the absolute offset does not
    /// fit in the 32-bit field of the format.
    pub(crate) fn add(&mut self, s: &str) -> Option<u32> {
        if let Some(&rel) = self.map.get(s) {
            return u32::try_from(self.base.checked_add(rel)?).ok();
        }
        let rel = self.buf.len();
        let offset = u32::try_from(self.base.checked_add(rel)?).ok()?;
        self.buf.extend_from_slice(s.as_bytes());
        self.buf.push(0); // null terminator
        self.map.insert(String::from(s), rel);
        Some(offset)
    }

    /// Consume the writer and return the serialized string table bytes.
    #[must_use]
    pub(crate) fn finish(self) -> Vec<u8> {
        self.buf
    }

    /// Current size of the string table in bytes.
    #[must_use]
    pub(crate) fn len(&self) -> usize {
        self.buf.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn string_table_dedup() {
        let mut st = StringTableWriter::new(100);
        let a = st.add("POSITION");
        let b = st.add("TEXCOORD");
        let a2 = st.add("POSITION");
        assert_eq!(a, a2);
        assert_ne!(a, b);
        // "POSITION\0" = 9 bytes, starts at relative 0 → absolute 100
        assert_eq!(a, Some(100));
        // "TEXCOORD\0" = 9 bytes, starts at relative 9 → absolute 109
        assert_eq!(b, Some(109));
        assert_eq!(StringTableWriter::new(usize::MAX).add("A"), None);
        let blob = st.finish();
        assert_eq!(blob.len(), 18); // 9 + 9
        assert_eq!(&blob[0..9], b"POSITION\0");
        assert_eq!(&blob[9..18], b"TEXCOORD\0");

        let empty = StringTableWriter::new(0);
        assert_eq!(empty.len(), 0);
        assert_eq!(empty.finish().len(), 0);
    }
}
