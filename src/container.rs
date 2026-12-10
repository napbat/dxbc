//! The container: its header, its chunk table, and the walk and the write of
//! both.

use alloc::vec::Vec;
use core::fmt;
use core::mem::offset_of;
use core::ops::Range;

use crate::checksum::checksum_of_body;
use crate::chunk::{Chunk, WritableChunk};
use crate::error::ContainerError;
use crate::util::{le_u16, le_u32, leading_magic, tag, widen};

/// The magic number at the start of each container.
pub const MAGIC: [u8; 4] = *b"DXBC";

/// The four-character codes of the chunk that holds Shader Model 4 or 5
/// bytecode. Direct3D 10 writes `SHDR`, and Direct3D 11 and 12 write `SHEX`.
pub const SHADER_FOURCC: [[u8; 4]; 2] = [*b"SHEX", *b"SHDR"];

/// The largest container, in bytes, that a read accepts. The chunk table
/// addresses the container with 32-bit offsets, and the DirectX shader
/// compiler refuses containers of 2 GiB or more.
const MAX_CONTAINER_LEN: usize = 0x8000_0000;

/// The layout of the container header.
///
/// The crate does not read the header through this type. The type gives the
/// offset and the width of each field.
#[repr(C)]
struct HeaderLayout {
    magic: [u8; 4],
    digest: [u8; 16],
    major: u16,
    minor: u16,
    size: u32,
    chunk_count: u32,
}

/// The length of the container header in bytes.
const HEADER_LEN: usize = size_of::<HeaderLayout>();

/// The bytes of the digest in the container header. The checksum covers
/// each byte after the digest.
pub const DIGEST: Range<usize> = offset_of!(HeaderLayout, digest)..offset_of!(HeaderLayout, major);

/// The length of one entry of the chunk table: the offset of a chunk.
const TABLE_ENTRY_LEN: usize = 4;

/// The length of the header of one chunk: its four-character code and the
/// length of its payload.
const CHUNK_HEADER_LEN: usize = 8;

// Anchors from the DirectX container specification that the layout keeps.
const _: () = {
    assert!(HEADER_LEN == 0x20);
    assert!(DIGEST.start == 4 && DIGEST.end == 20);
    assert!(offset_of!(HeaderLayout, size) == 24);
};

/// The format version of a container, the two 16-bit fields after the
/// digest.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ContainerVersion {
    /// The major version. Direct3D reads version 1 only.
    pub major: u16,
    /// The minor version.
    pub minor: u16,
}

impl ContainerVersion {
    /// The version that `fxc` and `dxc` write: 1.0.
    pub const CURRENT: Self = Self { major: 1, minor: 0 };
}

impl Default for ContainerVersion {
    fn default() -> Self {
        Self::CURRENT
    }
}

/// One container: its header and its chunks, which borrow the input.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Container<'a> {
    /// The offset of the container in the bytes that [`scan`] read, or 0
    /// for [`Container::parse`].
    pub offset: usize,
    /// The bytes of the whole container, from its magic number to its end.
    pub bytes: &'a [u8],
    /// The 16-byte digest of the header. [`checksum`](crate::checksum)
    /// computes the value that `fxc` and `dxc` write.
    pub digest: [u8; 16],
    /// The format version.
    pub version: ContainerVersion,
    /// The chunks in container order.
    pub chunks: Vec<Chunk<'a>>,
}

impl<'a> Container<'a> {
    /// Parse the container at the start of `bytes`. The bytes after the end
    /// that the header states are not read.
    ///
    /// # Errors
    ///
    /// Returns a [`ContainerError`] when the bytes do not start with the
    /// magic number, the header or the chunk table is cut or invalid, or the
    /// major version is not 1. The chunks must follow the table with no gap,
    /// as the DirectX shader compiler requires.
    pub fn parse(bytes: &'a [u8]) -> Result<Self, ContainerError> {
        Self::parse_at(bytes, 0)
    }

    /// Parse the container that starts at `offset` of `input`, such as a
    /// container that a [`scan`] found or a [`ContainerLayout`] placed.
    /// [`Container::offset`] is `offset`, and the offsets of each error count
    /// from it.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Container::parse`].
    pub fn parse_at(input: &'a [u8], offset: usize) -> Result<Self, ContainerError> {
        parse_at(input, offset)
    }

    /// Return the first chunk with the four-character code `fourcc`.
    #[must_use]
    pub fn chunk(&self, fourcc: [u8; 4]) -> Option<&Chunk<'a>> {
        self.chunks.iter().find(|chunk| chunk.fourcc == fourcc)
    }

    /// Return whether the digest of the header is the checksum of the
    /// container. A container that a tool edited without an update of the
    /// digest gives `false`.
    #[must_use]
    pub fn checksum_matches(&self) -> bool {
        self.bytes
            .get(DIGEST.end..)
            .and_then(|body| checksum_of_body(body).ok())
            .is_some_and(|digest| digest == self.digest)
    }

    /// Return where the header, the chunk table and each payload stand in the
    /// bytes that the container came from.
    #[must_use]
    pub fn layout(&self) -> ContainerLayout {
        let start = self.offset as u64;
        let body = start + (HEADER_LEN + self.chunks.len() * TABLE_ENTRY_LEN) as u64;
        let mut at = body;
        let chunks = self
            .chunks
            .iter()
            .map(|chunk| {
                let payload = at + CHUNK_HEADER_LEN as u64;
                at = payload + chunk.data.len() as u64;
                ChunkRange {
                    fourcc: chunk.fourcc,
                    start: payload,
                    end: at,
                }
            })
            .collect();
        ContainerLayout {
            start,
            end: start + self.bytes.len() as u64,
            body,
            chunks,
        }
    }
}

impl fmt::Display for Container<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "DXBC at {:#x}, {} bytes, {} chunks",
            self.offset,
            self.bytes.len(),
            self.chunks.len()
        )
    }
}

/// One chunk of a container, placed in the bytes that the container came
/// from.
///
/// [`Chunk`] borrows the payload. This type states where the payload stands,
/// which a consumer that addresses the input by byte offset needs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChunkRange {
    /// The four-character code of the chunk.
    pub fourcc: [u8; 4],
    /// The first byte of the payload.
    pub start: u64,
    /// The first byte after the payload.
    pub end: u64,
}

impl ChunkRange {
    /// Return the four-character code as text. A code that is not text reads
    /// as `????`.
    #[must_use]
    pub fn name(&self) -> &str {
        core::str::from_utf8(&self.fourcc).unwrap_or("????")
    }

    /// Return the half-open byte range of the payload.
    #[must_use]
    pub const fn range(&self) -> Range<u64> {
        self.start..self.end
    }

    /// Return whether the chunk holds Shader Model 4 or 5 bytecode.
    #[must_use]
    pub fn is_shader(&self) -> bool {
        SHADER_FOURCC.contains(&self.fourcc)
    }
}

/// Where the parts of one container stand in the bytes that it came from.
/// [`Container::layout`] creates it.
///
/// A container admits one layout only: the chunk table follows the 32-byte
/// header, and the chunks follow the table with no gap and no padding.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ContainerLayout {
    /// The first byte of the container.
    pub start: u64,
    /// The first byte after the container.
    pub end: u64,
    /// The first byte after the header and the chunk table.
    pub body: u64,
    /// The chunks in container order.
    pub chunks: Vec<ChunkRange>,
}

impl ContainerLayout {
    /// Return the half-open byte range of the container.
    #[must_use]
    pub const fn range(&self) -> Range<u64> {
        self.start..self.end
    }

    /// Return the range of the header and the chunk table.
    #[must_use]
    pub const fn header(&self) -> Range<u64> {
        self.start..self.body
    }

    /// Return the chunk that holds Shader Model 4 or 5 bytecode, or `None`
    /// for a container of Shader Model 6, which holds a `DXIL` chunk instead.
    #[must_use]
    pub fn shader(&self) -> Option<&ChunkRange> {
        self.chunks.iter().find(|chunk| chunk.is_shader())
    }
}

/// Find each container in `bytes`, in order.
///
/// The scan finds each magic number and parses the container there. A magic
/// number that starts no valid container, such as the text `DXBC` inside a
/// payload, is skipped, so it does not hide a container after it.
#[must_use]
pub fn scan(bytes: &[u8]) -> Scan<'_> {
    Scan { bytes, at: 0 }
}

/// The iterator of [`scan`].
#[derive(Debug, Clone)]
pub struct Scan<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl<'a> Iterator for Scan<'a> {
    type Item = Container<'a>;

    fn next(&mut self) -> Option<Container<'a>> {
        loop {
            let rest = self.bytes.get(self.at..)?;
            let found = self.at + memchr::memmem::find(rest, &MAGIC)?;
            if let Ok(container) = parse_at(self.bytes, found) {
                self.at = found + container.bytes.len();
                return Some(container);
            }
            self.at = found + MAGIC.len();
        }
    }
}

/// Parse the container that starts at `offset` of `input`.
fn parse_at(input: &[u8], offset: usize) -> Result<Container<'_>, ContainerError> {
    let bytes = input.get(offset..).unwrap_or_default();
    let truncated = |field, at: usize, len| ContainerError::Truncated {
        field,
        offset: at,
        len,
        available: bytes.len(),
    };
    let Some(header) = bytes.first_chunk::<HEADER_LEN>() else {
        let found = leading_magic(bytes);
        return Err(if found == MAGIC {
            truncated("header", 0, HEADER_LEN)
        } else {
            ContainerError::Magic { found }
        });
    };

    /// Read `$field` of the header with `$read`.
    macro_rules! field {
        ($read:ident, $field:ident) => {
            $read::<HEADER_LEN, { offset_of!(HeaderLayout, $field) }>(header)
        };
    }

    let found = field!(tag, magic);
    if found != MAGIC {
        return Err(ContainerError::Magic { found });
    }
    let mut digest = [0; 16];
    digest.copy_from_slice(&header[DIGEST]);
    let version = ContainerVersion {
        major: field!(le_u16, major),
        minor: field!(le_u16, minor),
    };
    if version.major != ContainerVersion::CURRENT.major {
        return Err(ContainerError::Version {
            major: version.major,
        });
    }
    let size = widen(field!(le_u32, size));
    if !(HEADER_LEN..MAX_CONTAINER_LEN).contains(&size) {
        return Err(ContainerError::Invalid {
            field: "container size",
            rule: "the size must hold the header and stay below 2 GiB",
        });
    }
    let bytes = bytes.get(..size).ok_or(truncated("container", 0, size))?;
    let count = widen(field!(le_u32, chunk_count));
    let table_len = count.saturating_mul(TABLE_ENTRY_LEN);
    let table = HEADER_LEN
        .checked_add(table_len)
        .and_then(|end| bytes.get(HEADER_LEN..end))
        .ok_or(truncated("chunk table", HEADER_LEN, table_len))?;

    let mut chunks = Vec::with_capacity(count);
    let mut expected = HEADER_LEN + table_len;
    for entry in table.as_chunks::<TABLE_ENTRY_LEN>().0 {
        let at = widen(u32::from_le_bytes(*entry));
        if at != expected {
            return Err(ContainerError::Invalid {
                field: "chunk offset",
                rule: "each chunk must follow the one before it with no gap",
            });
        }
        let head = bytes
            .get(at..)
            .and_then(<[u8]>::first_chunk::<CHUNK_HEADER_LEN>)
            .ok_or(truncated("chunk header", at, CHUNK_HEADER_LEN))?;
        let fourcc = [head[0], head[1], head[2], head[3]];
        let len = widen(u32::from_le_bytes([head[4], head[5], head[6], head[7]]));
        let start = at + CHUNK_HEADER_LEN;
        let data = start
            .checked_add(len)
            .and_then(|end| bytes.get(start..end))
            .ok_or(truncated("chunk payload", start, len))?;
        chunks.push(Chunk { fourcc, data });
        expected = start + len;
    }
    if expected != size {
        return Err(ContainerError::Invalid {
            field: "container size",
            rule: "the size must end where the last chunk ends",
        });
    }
    Ok(Container {
        offset,
        bytes,
        digest,
        version,
        chunks,
    })
}

/// Write a container of `chunks` with the current version and the checksum
/// of its bytes in its header.
///
/// # Errors
///
/// Returns [`ContainerError::TooLarge`] when the container would reach
/// 2 GiB, the size that its 32-bit offsets and the DirectX shader compiler
/// accept.
pub fn encode(chunks: &[WritableChunk]) -> Result<Vec<u8>, ContainerError> {
    let mut bytes = encode_with_header(chunks, ContainerVersion::CURRENT, [0; 16])?;
    crate::checksum::update_checksum(&mut bytes)?;
    Ok(bytes)
}

/// Write a container of `chunks` with the version `version` and the digest
/// `digest` as they are. With the chunks, the version and the digest of a
/// parsed container, the write gives the bytes of that container again.
///
/// # Errors
///
/// Returns [`ContainerError::TooLarge`] when the container would reach
/// 2 GiB, the size that its 32-bit offsets and the DirectX shader compiler
/// accept.
pub fn encode_with_header(
    chunks: &[WritableChunk],
    version: ContainerVersion,
    digest: [u8; 16],
) -> Result<Vec<u8>, ContainerError> {
    let too_large = |field| ContainerError::TooLarge { field };
    let body = chunks
        .len()
        .checked_mul(TABLE_ENTRY_LEN)
        .and_then(|table| table.checked_add(HEADER_LEN))
        .ok_or(too_large("chunk table"))?;
    let size = chunks
        .iter()
        .try_fold(body, |size, chunk| {
            size.checked_add(CHUNK_HEADER_LEN)?
                .checked_add(chunk.data.len())
        })
        .filter(|&size| size < MAX_CONTAINER_LEN)
        .ok_or(too_large("container size"))?;
    let wire = |value: usize, field| u32::try_from(value).map_err(|_| too_large(field));

    let mut out = Vec::with_capacity(size);
    out.extend_from_slice(&MAGIC);
    out.extend_from_slice(&digest);
    out.extend_from_slice(&version.major.to_le_bytes());
    out.extend_from_slice(&version.minor.to_le_bytes());
    out.extend_from_slice(&wire(size, "container size")?.to_le_bytes());
    out.extend_from_slice(&wire(chunks.len(), "chunk count")?.to_le_bytes());
    let mut at = body;
    for chunk in chunks {
        out.extend_from_slice(&wire(at, "chunk offset")?.to_le_bytes());
        at += CHUNK_HEADER_LEN + chunk.data.len();
    }
    for chunk in chunks {
        out.extend_from_slice(&chunk.fourcc);
        out.extend_from_slice(&wire(chunk.data.len(), "chunk size")?.to_le_bytes());
        out.extend_from_slice(&chunk.data);
    }
    Ok(out)
}

#[cfg(test)]
mod tests;
