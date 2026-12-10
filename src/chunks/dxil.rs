//! The `DXIL`, `ILDB` and Shader Model 6 `STAT` chunks: a program of LLVM
//! bitcode with its header.
//!
//! `DXIL` holds the program, `ILDB` the program with its debug information,
//! and `STAT` the reflection of the program. The layout is
//! `DxilProgramHeader` of DXC's `DxilContainer.h`, which ends with a
//! `DxilBitcodeHeader`:
//!
//! - `ProgramVersion`: the shader kind, the major and the minor version;
//! - `SizeInUint32`: the size of the program in words, with its header;
//! - `DxilMagic` (`DXIL`) and `DxilVersion`;
//! - `BitcodeOffset`, from the start of the bitcode header, and
//!   `BitcodeSize`.
//!
//! The crate does not decode the bitcode. [`Program`] borrows it, and the
//! writer states the sizes and the offset of the bitcode that a caller sets.

use alloc::borrow::Cow;
use alloc::vec::Vec;
use core::fmt;
use core::mem::{offset_of, size_of};

use crate::chunks::{Reader, WORD_LEN, require, sized, wire_u32};
use crate::util::write_u32;
use crate::version::ShaderStage;
use crate::{ChunkParseError, ChunkWriteError, ChunkWriter};

/// The four-character codes of the chunks that hold a program.
const PROGRAM_FOURCC: [[u8; 4]; 3] = [*b"DXIL", *b"ILDB", *b"STAT"];
/// Magic value for the `DxilBitcodeHeader` (`'DXIL'` as little-endian u32).
const DXIL_MAGIC: u32 = 0x4C49_5844;

/// The layout of the program header (`DxilProgramHeader`), which holds the
/// bitcode header (`DxilBitcodeHeader`) from the field `magic` on.
#[repr(C)]
struct HeaderLayout {
    program_version: u32,
    size_in_words: u32,
    magic: u32,
    dxil_version: u32,
    bitcode_offset: u32,
    bitcode_size: u32,
}

/// The length of the program header in bytes.
const HEADER_LEN: usize = size_of::<HeaderLayout>();

/// The offset of the bitcode header in the payload. The bitcode offset of
/// the header counts from here.
const BITCODE_HEADER_AT: usize = offset_of!(HeaderLayout, magic);

/// The length of the bitcode header in bytes: the smallest bitcode offset.
const BITCODE_HEADER_LEN: usize = HEADER_LEN - BITCODE_HEADER_AT;

const _: () = {
    assert!(HEADER_LEN == 0x18);
    assert!(BITCODE_HEADER_AT == 0x08);
    assert!(offset_of!(HeaderLayout, size_in_words) == 0x04);
    assert!(offset_of!(HeaderLayout, bitcode_offset) == 0x10);
    assert!(offset_of!(HeaderLayout, bitcode_size) == 0x14);
};

/// The program of a `DXIL`, `ILDB` or `STAT` chunk, with the bytes around
/// its bitcode.
#[derive(Debug, Clone)]
pub struct Program<'a> {
    /// The four-character code of the chunk: `DXIL` for the program,
    /// `ILDB` for the program with its debug information, `STAT` for the
    /// reflection program.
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

impl<'a> Program<'a> {
    /// Parse the program of a `DXIL` chunk, the debug program of an `ILDB`
    /// chunk, or the reflection program of a Shader Model 6 `STAT` chunk,
    /// from its payload `data`.
    ///
    /// # Errors
    ///
    /// Returns [`ChunkParseError::Invalid`] when `fourcc` is not `DXIL`,
    /// `ILDB` or `STAT`, when the program size is smaller than the header, when the
    /// magic of the bitcode header is not `DXIL`, or when the bitcode is
    /// empty, starts inside the bitcode header or reaches past the program;
    /// and [`ChunkParseError::Truncated`] when the header or the program
    /// reaches past the payload.
    pub fn parse(fourcc: [u8; 4], data: &'a [u8]) -> Result<Self, ChunkParseError> {
        let reader = Reader::new(fourcc, data);
        if !PROGRAM_FOURCC.contains(&fourcc) {
            return Err(reader.invalid("fourcc", "a program is a DXIL, ILDB or STAT chunk"));
        }
        reader.bytes("program header", 0, HEADER_LEN)?;
        let program_version =
            reader.u32("program version", offset_of!(HeaderLayout, program_version))?;
        let program_size = reader
            .size("program size", offset_of!(HeaderLayout, size_in_words))?
            .checked_mul(WORD_LEN)
            .ok_or(reader.invalid("program size", "the program size exceeds the address space"))?;
        if program_size < HEADER_LEN {
            return Err(reader.invalid("program size", "the program is shorter than its header"));
        }
        reader.bytes("program", 0, program_size)?;
        if reader.u32("magic", BITCODE_HEADER_AT)? != DXIL_MAGIC {
            return Err(reader.invalid("magic", "the bitcode header magic is not DXIL"));
        }
        let dxil_version = reader.u32("dxil version", offset_of!(HeaderLayout, dxil_version))?;
        let bitcode_offset =
            reader.u32("bitcode offset", offset_of!(HeaderLayout, bitcode_offset))?;
        let bitcode_size = reader.u32("bitcode size", offset_of!(HeaderLayout, bitcode_size))?;
        let past_program = reader.invalid("bitcode size", "the bitcode reaches past the program");
        let offset = usize::try_from(bitcode_offset).map_err(|_| past_program)?;
        let len = usize::try_from(bitcode_size).map_err(|_| past_program)?;
        if offset < BITCODE_HEADER_LEN {
            return Err(reader.invalid(
                "bitcode offset",
                "the bitcode starts inside the bitcode header",
            ));
        }
        if len == 0 {
            return Err(reader.invalid("bitcode size", "the bitcode is empty"));
        }
        let start = BITCODE_HEADER_AT.checked_add(offset).ok_or(past_program)?;
        let end = start
            .checked_add(len)
            .filter(|&end| end <= program_size)
            .ok_or(past_program)?;

        let [minor_major, version_reserved, kind_low, kind_high] = program_version.to_le_bytes();
        Ok(Self {
            fourcc,
            shader_kind: u16::from_le_bytes([kind_low, kind_high]),
            major_version: minor_major >> 4,
            minor_version: minor_major & 0x0f,
            version_reserved,
            dxil_version,
            bitcode_prefix: Cow::Borrowed(reader.bytes(
                "bitcode prefix",
                HEADER_LEN,
                start - HEADER_LEN,
            )?),
            bitcode: Cow::Borrowed(reader.bytes("bitcode", start, len)?),
            program_suffix: Cow::Borrowed(reader.bytes(
                "program suffix",
                end,
                program_size - end,
            )?),
            chunk_suffix: Cow::Borrowed(reader.bytes(
                "chunk suffix",
                program_size,
                reader.len() - program_size,
            )?),
        })
    }

    /// Return whether the payload `data` starts with a program header whose
    /// bitcode header has the magic `DXIL`.
    ///
    /// This tells the reflection program of a Shader Model 6 `STAT` chunk
    /// from the statistics of a Shader Model 4 or 5 `STAT` chunk, and a
    /// `DXIL` chunk that holds a program from one that does not.
    #[must_use]
    pub fn holds(data: &[u8]) -> bool {
        let reader = Reader::new(*b"DXIL", data);
        reader.len() >= HEADER_LEN && reader.u32("magic", BITCODE_HEADER_AT) == Ok(DXIL_MAGIC)
    }

    /// Return the program header of the chunk.
    #[must_use]
    pub fn header(&self) -> ProgramHeader {
        ProgramHeader {
            shader_kind: self.shader_kind,
            major: self.major_version,
            minor: self.minor_version,
            dxil_version: self.dxil_version,
            bitcode_length: self.bitcode.len(),
        }
    }
}

/// The program header of one `DXIL` chunk, without its bitcode.
///
/// The header states the stage and the shader model of the program, the
/// version of the bitcode envelope, and the length of the bitcode. It is
/// `Copy`, so a reader can keep it and not parse the chunk again.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ProgramHeader {
    shader_kind: u16,
    major: u8,
    minor: u8,
    dxil_version: u32,
    bitcode_length: usize,
}

impl ProgramHeader {
    /// Return the stage that the shader kind names.
    ///
    /// Returns `None` for a kind that is not one of the stages of
    /// [`ShaderStage`], for example a ray-tracing kind.
    #[must_use]
    pub const fn stage(self) -> Option<ShaderStage> {
        ShaderStage::from_program_type(self.shader_kind)
    }

    /// Return the shader model major version.
    #[must_use]
    pub const fn major(self) -> u8 {
        self.major
    }

    /// Return the shader model minor version.
    #[must_use]
    pub const fn minor(self) -> u8 {
        self.minor
    }

    /// Return the version field of the bitcode header.
    #[must_use]
    pub const fn dxil_version(self) -> u32 {
        self.dxil_version
    }

    /// Return the length of the bitcode in bytes.
    #[must_use]
    pub const fn bitcode_length(self) -> usize {
        self.bitcode_length
    }
}

impl ChunkWriter for Program<'_> {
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
            BITCODE_HEADER_LEN.checked_add(self.bitcode_prefix.len()),
        )?;
        let bitcode_offset_u32 = wire_u32(chunk, "bitcode_prefix", bitcode_offset)?;
        let unaligned_program_size = sized(
            chunk,
            "program",
            HEADER_LEN
                .checked_add(self.bitcode_prefix.len())
                .and_then(|size| size.checked_add(self.bitcode.len()))
                .and_then(|size| size.checked_add(self.program_suffix.len())),
        )?;
        let total_bytes = sized(
            chunk,
            "program",
            unaligned_program_size.checked_next_multiple_of(WORD_LEN),
        )?;
        let size_in_u32 = wire_u32(chunk, "program", total_bytes / WORD_LEN)?;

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
        write_u32(&mut out, program_version);
        write_u32(&mut out, size_in_u32);
        write_u32(&mut out, DXIL_MAGIC);
        write_u32(&mut out, self.dxil_version);
        write_u32(&mut out, bitcode_offset_u32);
        write_u32(&mut out, bc_size);
        out.extend_from_slice(&self.bitcode_prefix);
        out.extend_from_slice(&self.bitcode);
        out.extend_from_slice(&self.program_suffix);
        out.resize(total_bytes, 0);
        out.extend_from_slice(&self.chunk_suffix);
        Ok(out)
    }
}

impl fmt::Display for Program<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(
            f,
            "// {} program: SM{}.{}, kind={}, bitcode={} bytes",
            crate::util::Fourcc(self.fourcc),
            self.major_version,
            self.minor_version,
            self.shader_kind,
            self.bitcode.len()
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chunks::words;

    /// Return a program of `size_in_words` words with the bitcode header
    /// fields `magic`, `bitcode_offset` and `bitcode_size`, padded with
    /// `0xab` to `len` bytes.
    fn program(
        size_in_words: u32,
        magic: u32,
        bitcode_offset: u32,
        bitcode_size: u32,
        len: usize,
    ) -> Vec<u8> {
        let mut bytes = words(&[
            0x0001_0065,
            size_in_words,
            magic,
            0x106,
            bitcode_offset,
            bitcode_size,
        ]);
        bytes.resize(len, 0xab);
        bytes
    }

    #[test]
    fn program_round_trips_with_prefix_and_suffixes() {
        // 4 prefix bytes, 8 bitcode bytes, 4 program-suffix bytes, then 4
        // bytes after the program.
        let bytes = program(10, DXIL_MAGIC, 20, 8, 44);
        let parsed = Program::parse(*b"DXIL", &bytes).expect("valid DXIL");
        let header = parsed.header();
        assert_eq!(header.stage(), Some(ShaderStage::Vertex));
        assert_eq!((header.major(), header.minor()), (6, 5));
        assert_eq!(header.bitcode_length(), 8);
        assert_eq!(parsed.bitcode_prefix.len(), 4);
        assert_eq!(parsed.program_suffix.len(), 4);
        assert_eq!(parsed.chunk_suffix.len(), 4);
        assert_eq!(parsed.write_payload().expect("the chunk writes"), bytes);
    }

    #[test]
    fn holds_tells_a_program_from_other_payloads() {
        let rows: [(&str, Vec<u8>, bool); 4] = [
            ("program", program(10, DXIL_MAGIC, 16, 8, 40), true),
            (
                "short",
                program(10, DXIL_MAGIC, 16, 8, 40)[..20].to_vec(),
                false,
            ),
            ("other_magic", program(10, 0, 16, 8, 40), false),
            ("empty", Vec::new(), false),
        ];
        for (name, data, expected) in rows {
            assert_eq!(Program::holds(&data), expected, "row {name}");
        }
    }

    #[test]
    fn a_malformed_payload_gives_its_error() {
        let invalid = |field, rule| ChunkParseError::Invalid {
            chunk: *b"DXIL",
            field,
            rule,
        };
        let past = invalid("bitcode size", "the bitcode reaches past the program");
        let rows: [(&str, [u8; 4], Vec<u8>, ChunkParseError); 9] = [
            (
                "fourcc",
                *b"SHEX",
                program(10, DXIL_MAGIC, 16, 8, 40),
                ChunkParseError::Invalid {
                    chunk: *b"SHEX",
                    field: "fourcc",
                    rule: "a program is a DXIL, ILDB or STAT chunk",
                },
            ),
            (
                "short_header",
                *b"DXIL",
                program(10, DXIL_MAGIC, 16, 8, 40)[..20].to_vec(),
                ChunkParseError::Truncated {
                    chunk: *b"DXIL",
                    field: "program header",
                    offset: 0,
                    len: HEADER_LEN,
                    available: 20,
                },
            ),
            (
                "program_below_header",
                *b"DXIL",
                program(5, DXIL_MAGIC, 16, 8, 40),
                invalid("program size", "the program is shorter than its header"),
            ),
            (
                "program_past_payload",
                *b"DXIL",
                program(11, DXIL_MAGIC, 16, 8, 40),
                ChunkParseError::Truncated {
                    chunk: *b"DXIL",
                    field: "program",
                    offset: 0,
                    len: 44,
                    available: 40,
                },
            ),
            (
                "magic",
                *b"DXIL",
                program(10, 0, 16, 8, 40),
                invalid("magic", "the bitcode header magic is not DXIL"),
            ),
            (
                "offset_in_header",
                *b"DXIL",
                program(10, DXIL_MAGIC, 12, 8, 40),
                invalid(
                    "bitcode offset",
                    "the bitcode starts inside the bitcode header",
                ),
            ),
            (
                "empty_bitcode",
                *b"DXIL",
                program(10, DXIL_MAGIC, 16, 0, 40),
                invalid("bitcode size", "the bitcode is empty"),
            ),
            (
                "bitcode_past_program",
                *b"DXIL",
                program(10, DXIL_MAGIC, 16, 20, 44),
                past,
            ),
            (
                "offset_past_program",
                *b"DXIL",
                program(10, DXIL_MAGIC, u32::MAX, 1, 40),
                past,
            ),
        ];
        for (name, fourcc, data, expected) in rows {
            assert_eq!(
                Program::parse(fourcc, &data).map(|_| ()),
                Err(expected),
                "row {name}"
            );
        }
    }
}
