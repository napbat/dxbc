//! Native console programs in the `DXIL` chunk of an Xbox Series container.
//!
//! An Xbox Series container keeps precompiled GPU code in its `DXIL` chunk
//! instead of LLVM bitcode. The bitcode header of the chunk points past an
//! `XDAT` table to the four bytes `NOBC` ("no bitcode"). The table lists the
//! parts of the native code, each as a kind, an offset from the start of the
//! chunk, and a length:
//!
//! - [`XdatKind::NativeProgram`]: an `XBCH` block. It holds one zlib stream,
//!   which inflates to an `FSSM` blob with the machine code of one program
//!   ([`NativeProgram`]).
//! - [`XdatKind::Fingerprint`]: a 16-byte identity of the program.
//! - [`XdatKind::Stub`]: a small `DXIL` program header that names the stage.
//!
//! The layouts follow public reverse-engineering notes of these containers,
//! and a corpus of containers confirms them. The crate keeps each field that
//! no note explains as bytes, and decodes no instruction.

use alloc::vec::Vec;
use core::fmt;
use core::ops::Range;

use miniz_oxide::inflate::TINFLStatus;
use miniz_oxide::inflate::core::inflate_flags::{
    TINFL_FLAG_PARSE_ZLIB_HEADER, TINFL_FLAG_USING_NON_WRAPPING_OUTPUT_BUF,
};
use miniz_oxide::inflate::core::{DecompressorOxide, decompress};

use crate::chunks::dxil;
use crate::util::widen;

mod fssm;
mod layout;

use layout::{
    XBCH_HEADER_LEN, XDAT_HEADER_LEN, XDAT_RECORD_LEN, XbchHeader, XdatHeader, XdatRecord,
};

#[doc(inline)]
pub use fssm::{NativeStage, NativeStageKind};

/// The magic number of the table of native parts.
pub const XDAT_MAGIC: [u8; 4] = *b"XDAT";

/// The magic number of a packed native program.
pub const XBCH_MAGIC: [u8; 4] = *b"XBCH";

/// The magic number of an inflated native program.
pub const FSSM_MAGIC: [u8; 4] = *b"FSSM";

/// The offset of the `XDAT` table in a `DXIL` chunk: right after the program
/// header (8 bytes) and the bitcode header (16 bytes).
const XDAT_AT: usize = 0x18;

/// The largest inflated `FSSM` blob, in bytes, that a load accepts. The
/// loader allocates the declared length before it inflates, so this bounds an
/// allocation that the file controls. The largest blob of the corpus holds
/// about 22 KiB; the limit leaves room for 700 times that.
pub const MAX_FSSM_LEN: usize = 16 * 1024 * 1024;

/// The kind of one entry of an `XDAT` table.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum XdatKind {
    /// A 16-byte identity of the program (kind `0x12`).
    Fingerprint,
    /// An `XBCH` block with one native program (kind `0x0D`).
    NativeProgram,
    /// A `DXIL` program header without bitcode that names the stage (kind 7).
    Stub,
    /// A kind that no note explains.
    Other(u32),
}

impl XdatKind {
    /// Return the kind of the raw value `raw`.
    #[must_use]
    pub const fn from_raw(raw: u32) -> Self {
        match raw {
            0x12 => Self::Fingerprint,
            0x0D => Self::NativeProgram,
            7 => Self::Stub,
            other => Self::Other(other),
        }
    }

    /// Return the raw value of the kind.
    #[must_use]
    pub const fn raw(self) -> u32 {
        match self {
            Self::Fingerprint => 0x12,
            Self::NativeProgram => 0x0D,
            Self::Stub => 7,
            Self::Other(raw) => raw,
        }
    }

    /// Return a short name of the kind for listings.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Fingerprint => "fingerprint",
            Self::NativeProgram => "XBCH",
            Self::Stub => "stub program",
            Self::Other(_) => "unknown entry",
        }
    }
}

/// One entry of an `XDAT` table.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct XdatEntry {
    kind: XdatKind,
    range: Range<usize>,
}

impl XdatEntry {
    /// Return the kind of the entry.
    #[must_use]
    pub const fn kind(&self) -> XdatKind {
        self.kind
    }

    /// Return the bytes of the entry, as offsets from the start of the
    /// `DXIL` chunk.
    #[must_use]
    pub fn range(&self) -> Range<usize> {
        self.range.clone()
    }
}

/// The native code of one `DXIL` chunk: its `XDAT` table and each program
/// that the table lists, inflated.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NativeCode {
    table: Range<usize>,
    entries: Vec<XdatEntry>,
    programs: Vec<NativeProgram>,
}

impl NativeCode {
    /// Read the native code of the `DXIL` chunk payload `chunk`.
    ///
    /// Returns `Ok(None)` when the chunk holds no `XDAT` table, as the
    /// `DXIL` chunk of a PC compiler does.
    ///
    /// # Errors
    ///
    /// Returns a [`NativeError`] when the table, an entry, an `XBCH` block
    /// or an `FSSM` blob is cut, has a wrong magic number, or does not
    /// inflate.
    pub fn parse(chunk: &[u8]) -> Result<Option<Self>, NativeError> {
        parse_native(chunk)
    }

    /// Return the bytes of the `XDAT` table itself (header and entries), as
    /// offsets from the start of the `DXIL` chunk.
    #[must_use]
    pub fn table(&self) -> Range<usize> {
        self.table.clone()
    }

    /// Return the entries of the table in the order of the file.
    #[must_use]
    pub fn entries(&self) -> &[XdatEntry] {
        &self.entries
    }

    /// Return the native programs in the order of their entries.
    #[must_use]
    pub fn programs(&self) -> &[NativeProgram] {
        &self.programs
    }
}

/// One native program: an `FSSM` blob, inflated from its `XBCH` block.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NativeProgram {
    entry: usize,
    packed_version: u32,
    version: u32,
    bytes: Vec<u8>,
    stages: Vec<NativeStage>,
}

impl NativeProgram {
    /// Return the index of the `XDAT` entry of the program.
    #[must_use]
    pub const fn entry(&self) -> usize {
        self.entry
    }

    /// Return the version field of the `XBCH` block.
    #[must_use]
    pub const fn packed_version(&self) -> u32 {
        self.packed_version
    }

    /// Return the version field of the `FSSM` blob.
    #[must_use]
    pub const fn version(&self) -> u32 {
        self.version
    }

    /// Return the inflated `FSSM` blob.
    #[must_use]
    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// Return the stages that the blob holds code for.
    #[must_use]
    pub fn stages(&self) -> &[NativeStage] {
        &self.stages
    }
}

/// A part of the native code that a [`NativeError`] names.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum NativePart {
    /// The `XDAT` table and its entries.
    Table,
    /// The bytes of the entry with this index.
    Entry(usize),
    /// The `XBCH` block of the entry with this index.
    Packed(usize),
    /// The `FSSM` blob of the entry with this index.
    Blob(usize),
    /// A stage of the `FSSM` blob of the entry with this index.
    Stage(usize, NativeStageKind),
}

impl fmt::Display for NativePart {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Table => f.write_str("the XDAT table"),
            Self::Entry(entry) => write!(f, "XDAT entry {entry}"),
            Self::Packed(entry) => write!(f, "the XBCH block of XDAT entry {entry}"),
            Self::Blob(entry) => write!(f, "the FSSM blob of XDAT entry {entry}"),
            Self::Stage(entry, kind) => {
                write!(f, "the {kind} stage of the FSSM blob of XDAT entry {entry}")
            }
        }
    }
}

/// The reason why an inflation of an `XBCH` stream failed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum InflateFailure {
    /// The stream is not valid zlib data, or its checksum is wrong.
    Corrupt,
    /// The stream ends before its last block.
    Truncated,
    /// The stream holds more bytes than the declared length.
    Longer,
    /// The stream ends after `written` bytes, fewer than declared.
    Shorter {
        /// The count of bytes that the stream holds.
        written: usize,
    },
}

impl fmt::Display for InflateFailure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Corrupt => f.write_str("the stream is not valid zlib data"),
            Self::Truncated => f.write_str("the stream ends before its last block"),
            Self::Longer => f.write_str("the stream holds more bytes than declared"),
            Self::Shorter { written } => {
                write!(
                    f,
                    "the stream ends after {written} bytes, fewer than declared"
                )
            }
        }
    }
}

/// An error of a read of the native code of a `DXIL` chunk.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum NativeError {
    /// A part reaches past the bytes that hold it.
    Bounds {
        /// The part.
        part: NativePart,
        /// The offset of the part in the bytes that hold it.
        offset: u64,
        /// The length that the part needs.
        len: u64,
        /// The length of the bytes that hold it.
        available: usize,
    },
    /// A part does not start with its magic number.
    Magic {
        /// The part.
        part: NativePart,
        /// The first four bytes of the part.
        found: [u8; 4],
    },
    /// An `XBCH` block declares an inflated length above [`MAX_FSSM_LEN`].
    InflatedLen {
        /// The index of the entry of the block.
        entry: usize,
        /// The declared length.
        declared: u64,
    },
    /// The zlib stream of an `XBCH` block does not inflate to its declared
    /// length.
    Inflate {
        /// The index of the entry of the block.
        entry: usize,
        /// The reason.
        failure: InflateFailure,
    },
}

impl fmt::Display for NativeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Bounds {
                part,
                offset,
                len,
                available,
            } => write!(
                f,
                "{part} needs {len} bytes at offset {offset:#x}, but only {available} bytes hold it"
            ),
            Self::Magic { part, found } => {
                write!(
                    f,
                    "{part} does not start with its magic number (found {found:02x?})"
                )
            }
            Self::InflatedLen { entry, declared } => write!(
                f,
                "the XBCH block of XDAT entry {entry} declares {declared} inflated bytes, \
                 above the limit of {MAX_FSSM_LEN}"
            ),
            Self::Inflate { entry, failure } => write!(
                f,
                "the XBCH block of XDAT entry {entry} does not inflate: {failure}"
            ),
        }
    }
}

impl core::error::Error for NativeError {}

/// Read the native code of the `DXIL` chunk `chunk` ([`NativeCode::parse`]).
fn parse_native(chunk: &[u8]) -> Result<Option<NativeCode>, NativeError> {
    let has_table = dxil::Program::holds(chunk)
        && chunk.get(XDAT_AT..XDAT_AT + 4) == Some(XDAT_MAGIC.as_slice());
    if !has_table {
        return Ok(None);
    }
    let header = XdatHeader::read(chunk, XDAT_AT, NativePart::Table)?;
    let count = widen(header.count);
    let entries_at = widen(header.entries_at);
    let entries_len = count.saturating_mul(XDAT_RECORD_LEN);
    bounds(chunk, entries_at, entries_len, NativePart::Table)?;
    let mut entries = Vec::with_capacity(count);
    let mut programs = Vec::new();
    for index in 0..count {
        let at = entries_at + index * XDAT_RECORD_LEN;
        let record = XdatRecord::read(chunk, at, NativePart::Table)?;
        let kind = XdatKind::from_raw(record.kind);
        let offset = widen(record.offset);
        let len = widen(record.len);
        let bytes = bounds(chunk, offset, len, NativePart::Entry(index))?;
        if kind == XdatKind::NativeProgram {
            programs.push(inflate_program(index, bytes)?);
        }
        entries.push(XdatEntry {
            kind,
            range: offset..offset + len,
        });
    }
    let table_end = (entries_at + entries_len).max(XDAT_AT + XDAT_HEADER_LEN);
    Ok(Some(NativeCode {
        table: XDAT_AT..table_end,
        entries,
        programs,
    }))
}

/// Inflate and read the `XBCH` block `block` of the entry `entry`.
fn inflate_program(entry: usize, block: &[u8]) -> Result<NativeProgram, NativeError> {
    let part = NativePart::Packed(entry);
    let header = XbchHeader::read(block, part)?;
    magic(header.magic, XBCH_MAGIC, part)?;
    let compressed_len = usize::try_from(header.compressed).unwrap_or(usize::MAX);
    let stream = bounds(block, XBCH_HEADER_LEN, compressed_len, part)?;
    let declared = header.inflated;
    let len = usize::try_from(declared)
        .ok()
        .filter(|&len| len <= MAX_FSSM_LEN)
        .ok_or(NativeError::InflatedLen { entry, declared })?;
    let bytes = inflate(entry, stream, len)?;
    let (version, stages) = fssm::parse(entry, &bytes)?;
    Ok(NativeProgram {
        entry,
        packed_version: header.version,
        version,
        bytes,
        stages,
    })
}

/// Inflate the zlib stream `stream` of the entry `entry` to exactly `len`
/// bytes.
fn inflate(entry: usize, stream: &[u8], len: usize) -> Result<Vec<u8>, NativeError> {
    let mut out = alloc::vec![0; len];
    let mut state = alloc::boxed::Box::<DecompressorOxide>::default();
    let (status, _, written) = decompress(
        &mut state,
        stream,
        &mut out,
        0,
        TINFL_FLAG_PARSE_ZLIB_HEADER | TINFL_FLAG_USING_NON_WRAPPING_OUTPUT_BUF,
    );
    let failure = match status {
        TINFLStatus::Done if written == len => return Ok(out),
        TINFLStatus::Done => InflateFailure::Shorter { written },
        TINFLStatus::HasMoreOutput => InflateFailure::Longer,
        TINFLStatus::FailedCannotMakeProgress | TINFLStatus::NeedsMoreInput => {
            InflateFailure::Truncated
        }
        _ => InflateFailure::Corrupt,
    };
    Err(NativeError::Inflate { entry, failure })
}

/// Return `len` bytes of `bytes` at `offset`, or the bounds error of `part`.
pub(crate) fn bounds(
    bytes: &[u8],
    offset: usize,
    len: usize,
    part: NativePart,
) -> Result<&[u8], NativeError> {
    offset
        .checked_add(len)
        .and_then(|end| bytes.get(offset..end))
        .ok_or(NativeError::Bounds {
            part,
            offset: offset as u64,
            len: len as u64,
            available: bytes.len(),
        })
}

/// Check that the magic number `found` of `part` is `expected`.
fn magic(found: [u8; 4], expected: [u8; 4], part: NativePart) -> Result<(), NativeError> {
    if found == expected {
        Ok(())
    } else {
        Err(NativeError::Magic { part, found })
    }
}

#[cfg(test)]
mod tests;
