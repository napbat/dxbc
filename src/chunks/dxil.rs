//! DXIL chunk — SM6.0+ shader bytecode (LLVM IR bitcode).
//!
//! The DXIL chunk replaces SHEX/SHDR for Shader Model 6.0 and above.
//! Binary layout (`DxilProgramHeader`):
//!
//!   0x00: u32 — `ProgramVersion`: (`shader_kind` << 16) | (major << 4) | minor
//!   0x04: u32 — `SizeInUint32`: total size including header, in u32 units
//!   `DxilBitcodeHeader`:
//!     0x08: u32 — `DxilMagic` ('DXIL' = 0x4C495844)
//!     0x0C: u32 — `DxilVersion`
//!     0x10: u32 — `BitcodeOffset` (from start of `DxilBitcodeHeader`, typically 16)
//!     0x14: u32 — `BitcodeSize`
//!   0x18..BitcodeOffset: optional padding
//!   bitcode payload
//!
//! The LLVM bitcode itself is not decoded. The `bitcode` field is exposed as a
//! `Cow<[u8]>` so users can replace the IL without forcing an allocation when
//! merely inspecting it. The writer reconstructs the header with correct sizes.

use alloc::borrow::Cow;
use alloc::vec::Vec;
use core::fmt;

use super::{ChunkWriteError, ChunkWriter, require, sized, wire_u32};
use crate::version::ShaderStage;
use nostdio::{Cursor, ReadLe};

/// Magic value for the `DxilBitcodeHeader` (`'DXIL'` as little-endian u32).
const DXIL_MAGIC: u32 = 0x4C49_5844;

/// Parsed DXIL chunk — header fields + raw LLVM bitcode.
///
/// The bitcode blob borrows from the input on read (zero-copy). Assign
/// `Cow::Owned(...)` to replace the IL for patching, and the writer will
/// reconstruct the surrounding header with correct sizes.
#[derive(Debug, Clone)]
pub struct DxilData<'a> {
    /// Container part type. `DXIL` is executable IL; `STAT` is reflection IL.
    pub fourcc: [u8; 4],
    /// Shader kind from `ProgramVersion` (e.g. 0=Pixel, 1=Vertex, …).
    pub shader_kind: u16,
    /// Shader Model major version (e.g. 6).
    pub major_version: u8,
    /// Shader Model minor version (e.g. 0, 1, 2, …).
    pub minor_version: u8,
    /// Uninterpreted `ProgramVersion` bits 8..15.
    ///
    /// Microsoft's validator does not require these bits to be zero, so they
    /// are retained rather than normalized during a rewrite.
    pub version_reserved: u8,
    /// DXIL version field from the bitcode header.
    pub dxil_version: u32,
    /// Bytes between the fixed bitcode header and the bitcode offset.
    pub bitcode_prefix: Cow<'a, [u8]>,
    /// LLVM bitcode payload. Replace this to swap the IL.
    pub bitcode: Cow<'a, [u8]>,
    /// Bytes after the bitcode but still inside `SizeInUint32`.
    pub program_suffix: Cow<'a, [u8]>,
    /// Any part bytes after the declared DXIL program size.
    pub chunk_suffix: Cow<'a, [u8]>,
}

/// Parse a DXIL chunk.
#[must_use]
pub fn parse_dxil(data: &[u8]) -> Option<DxilData<'_>> {
    parse_dxil_with_fourcc(data, *b"DXIL")
}

/// Parse a `DxilProgramHeader` from either a DXIL or STAT container part.
#[must_use]
pub fn parse_dxil_with_fourcc(data: &[u8], fourcc: [u8; 4]) -> Option<DxilData<'_>> {
    if !matches!(&fourcc, b"DXIL" | b"STAT") {
        return None;
    }
    if data.len() < 0x18 {
        return None;
    }
    let mut c = Cursor::new(data);

    let program_version = c.read_u32_le().ok()?;
    let size_in_u32 = usize::try_from(c.read_u32_le().ok()?).ok()?;
    let program_size = size_in_u32.checked_mul(4)?;
    if program_size < 0x18 || program_size > data.len() {
        return None;
    }

    let dxil_magic = c.read_u32_le().ok()?;
    if dxil_magic != DXIL_MAGIC {
        return None;
    }
    let dxil_version = c.read_u32_le().ok()?;
    let bitcode_offset = usize::try_from(c.read_u32_le().ok()?).ok()?;
    let bitcode_size = usize::try_from(c.read_u32_le().ok()?).ok()?;
    if bitcode_offset < 16 || bitcode_size == 0 {
        return None;
    }

    // Bitcode starts at &DxilBitcodeHeader + bitcode_offset.
    // DxilBitcodeHeader starts at offset 8 in the chunk data.
    let bc_start = 8usize.checked_add(bitcode_offset)?;
    let bc_end = bc_start.checked_add(bitcode_size)?;
    if bc_start < 0x18 || bc_end > program_size {
        return None;
    }

    let shader_kind = ((program_version >> 16) & 0xFFFF) as u16;
    let major = ((program_version >> 4) & 0xF) as u8;
    let minor = (program_version & 0xF) as u8;
    let version_reserved = ((program_version >> 8) & 0xff) as u8;

    Some(DxilData {
        fourcc,
        shader_kind,
        major_version: major,
        minor_version: minor,
        version_reserved,
        dxil_version,
        bitcode_prefix: Cow::Borrowed(&data[0x18..bc_start]),
        bitcode: Cow::Borrowed(&data[bc_start..bc_end]),
        program_suffix: Cow::Borrowed(&data[bc_end..program_size]),
        chunk_suffix: Cow::Borrowed(&data[program_size..]),
    })
}

/// The program header of one `DXIL` chunk, without its bitcode.
///
/// The header states the stage and the shader model of the program, the
/// version of the bitcode envelope, and the length of the bitcode. It is
/// `Copy`, so a reader can keep it and not parse the chunk again.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DxilHeader {
    shader_kind: u16,
    major: u8,
    minor: u8,
    dxil_version: u32,
    bitcode_length: usize,
}

impl DxilHeader {
    /// Returns the stage that the shader kind names.
    ///
    /// Returns `None` for a kind that is not one of the stages of
    /// [`ShaderStage`], for example a ray-tracing kind.
    #[must_use]
    pub const fn stage(self) -> Option<ShaderStage> {
        ShaderStage::from_program_type(self.shader_kind)
    }

    /// Returns the shader model major version.
    #[must_use]
    pub const fn major(self) -> u8 {
        self.major
    }

    /// Returns the shader model minor version.
    #[must_use]
    pub const fn minor(self) -> u8 {
        self.minor
    }

    /// Returns the version field of the bitcode header.
    #[must_use]
    pub const fn dxil_version(self) -> u32 {
        self.dxil_version
    }

    /// Returns the length of the bitcode in bytes.
    #[must_use]
    pub const fn bitcode_length(self) -> usize {
        self.bitcode_length
    }
}

impl DxilData<'_> {
    /// Returns the program header of the chunk.
    #[must_use]
    pub fn header(&self) -> DxilHeader {
        DxilHeader {
            shader_kind: self.shader_kind,
            major: self.major_version,
            minor: self.minor_version,
            dxil_version: self.dxil_version,
            bitcode_length: self.bitcode.len(),
        }
    }
}

impl ChunkWriter for DxilData<'_> {
    fn fourcc(&self) -> [u8; 4] {
        self.fourcc
    }

    fn write_payload(&self) -> Result<Vec<u8>, ChunkWriteError> {
        let chunk = self.fourcc;
        let nibble = "the version has four bits";
        require(chunk, "major_version", self.major_version <= 0x0f, nibble)?;
        require(chunk, "minor_version", self.minor_version <= 0x0f, nibble)?;
        let bc_size = wire_u32(chunk, "bitcode", self.bitcode.len())?;
        let bitcode_offset = sized(
            chunk,
            "bitcode_prefix",
            16usize.checked_add(self.bitcode_prefix.len()),
        )?;
        let bitcode_offset_u32 = wire_u32(chunk, "bitcode_prefix", bitcode_offset)?;
        let unaligned_program_size = sized(
            chunk,
            "program",
            24usize
                .checked_add(self.bitcode_prefix.len())
                .and_then(|size| size.checked_add(self.bitcode.len()))
                .and_then(|size| size.checked_add(self.program_suffix.len())),
        )?;
        let total_bytes = sized(chunk, "program", unaligned_program_size.checked_add(3))? & !3;
        let size_in_u32 = wire_u32(chunk, "program", total_bytes / 4)?;

        let program_version = (u32::from(self.shader_kind) << 16)
            | (u32::from(self.version_reserved) << 8)
            | (u32::from(self.major_version) << 4)
            | u32::from(self.minor_version);

        let capacity = sized(
            chunk,
            "chunk_suffix",
            total_bytes.checked_add(self.chunk_suffix.len()),
        )?;
        let mut out = Vec::with_capacity(capacity);
        out.extend_from_slice(&program_version.to_le_bytes());
        out.extend_from_slice(&size_in_u32.to_le_bytes());
        out.extend_from_slice(&DXIL_MAGIC.to_le_bytes());
        out.extend_from_slice(&self.dxil_version.to_le_bytes());
        out.extend_from_slice(&bitcode_offset_u32.to_le_bytes());
        out.extend_from_slice(&bc_size.to_le_bytes());
        out.extend_from_slice(&self.bitcode_prefix);
        out.extend_from_slice(&self.bitcode);
        out.extend_from_slice(&self.program_suffix);
        while out.len() < total_bytes {
            out.push(0);
        }
        out.extend_from_slice(&self.chunk_suffix);
        Ok(out)
    }
}

impl fmt::Display for DxilData<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(
            f,
            "// {} program: SM{}.{}, kind={}, bitcode={} bytes",
            core::str::from_utf8(&self.fourcc).unwrap_or("????"),
            self.major_version,
            self.minor_version,
            self.shader_kind,
            self.bitcode.len()
        )
    }
}
