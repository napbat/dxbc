//! Shared low-level helpers for reading and writing binary data.

use alloc::collections::BTreeMap;
use alloc::string::String;
use alloc::vec::Vec;

/// Return the `W` bytes at offset `O` of the fixed-size structure `raw`.
///
/// A compile-time assertion proves that the field is in `raw`, so the
/// fallback never runs.
fn field<const N: usize, const O: usize, const W: usize>(raw: &[u8; N]) -> [u8; W] {
    const { assert!(O + W <= N) }
    raw.get(O..)
        .and_then(<[u8]>::first_chunk::<W>)
        .copied()
        .unwrap_or([0; W])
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

/// Read a little-endian `u16` at `offset`, returning `None` on overflow or
/// truncation.
pub(crate) fn read_u16(data: &[u8], offset: usize) -> Option<u16> {
    let end = offset.checked_add(2)?;
    Some(u16::from_le_bytes(data.get(offset..end)?.try_into().ok()?))
}

/// Read a little-endian `u32` at `offset`, returning `None` on overflow or
/// truncation.
pub(crate) fn read_u32(data: &[u8], offset: usize) -> Option<u32> {
    let end = offset.checked_add(4)?;
    Some(u32::from_le_bytes(data.get(offset..end)?.try_into().ok()?))
}

/// Read a required null-terminated UTF-8 string at `offset`.
pub(crate) fn read_cstring_checked(data: &[u8], offset: usize) -> Option<&str> {
    let tail = data.get(offset..)?;
    let end = tail.iter().position(|&byte| byte == 0)?;
    core::str::from_utf8(&tail[..end]).ok()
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
///
/// # Usage
/// ```ignore
/// let mut st = StringTableWriter::new(base_offset);
/// let off_a = st.add("POSITION");
/// let off_b = st.add("TEXCOORD");
/// let off_a2 = st.add("POSITION"); // returns same offset as off_a
/// let blob = st.finish();
/// ```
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

    #[test]
    fn fixed_width_reads_reject_truncation_and_offset_overflow() {
        let data = [0x34, 0x12, 0x78, 0x56];
        assert_eq!(read_u16(&data, 0), Some(0x1234));
        assert_eq!(read_u32(&data, 0), Some(0x5678_1234));
        assert_eq!(read_u32(&data, 1), None);
        assert_eq!(read_u32(&data, usize::MAX), None);
    }

    #[test]
    fn checked_cstring_requires_a_valid_terminator() {
        assert_eq!(read_cstring_checked(b"name\0tail", 0), Some("name"));
        assert_eq!(read_cstring_checked(b"unterminated", 0), None);
        assert_eq!(read_cstring_checked(&[0xff, 0], 0), None);
    }

    #[test]
    fn integers_are_written_little_endian() {
        let mut output = Vec::new();
        write_u32(&mut output, 0x1234_5678);
        assert_eq!(output, [0x78, 0x56, 0x34, 0x12]);
    }
}
