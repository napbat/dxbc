//! The Shader Model 4 and 5 bytecode of a `SHEX` or `SHDR` chunk: its
//! version token, without its instructions.

use crate::chunk::ChunkParseError;
use crate::chunks::Reader;
use crate::version::{ShaderStage, ShaderVersion};

/// The bytecode of a `SHEX` or `SHDR` chunk.
///
/// The crate reads the version token and the length token of the program
/// only. An instruction decoder, such as `dasm-dxbc`, reads the rest.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ShaderBytecode<'a> {
    /// `SHEX` or `SHDR`.
    pub fourcc: [u8; 4],
    /// The payload bytes, from the version token to the end of the chunk.
    pub bytes: &'a [u8],
    /// The profile that the version token names, for example `ps_5_0`.
    pub profile: &'static str,
    /// The stage and the shader model version of the version token.
    pub version: ShaderVersion,
}

impl<'a> ShaderBytecode<'a> {
    /// Read the version token of the payload `bytes` of the chunk `fourcc`.
    ///
    /// The version token holds the minor version in bits 0 to 3, the major
    /// version in bits 4 to 7 and the program type in bits 16 to 31. The
    /// token after it states the length of the program in 32-bit tokens.
    ///
    /// # Errors
    ///
    /// Returns a [`ChunkParseError`] when the payload is shorter than its two
    /// tokens or than the length it states, or when the version token names
    /// no Shader Model 4.0, 4.1, 5.0 or 5.1 profile.
    pub fn parse(fourcc: [u8; 4], bytes: &'a [u8]) -> Result<Self, ChunkParseError> {
        let reader = Reader::new(fourcc, bytes);
        let token = reader.u32("version token", 0)?;
        let length = reader.u32("length token", 4)?;
        if length < 2 {
            return Err(reader.invalid("length token", "the program holds its two tokens"));
        }
        reader.records(
            "program",
            0,
            usize::try_from(length).unwrap_or(usize::MAX),
            4,
        )?;
        let [low, _, kind_low, kind_high] = token.to_le_bytes();
        let (minor, major) = (low & 0xF, low >> 4);
        let unsupported = || reader.unsupported("version token", u64::from(token));
        let stage = ShaderStage::from_program_type(u16::from_le_bytes([kind_low, kind_high]))
            .ok_or_else(unsupported)?;
        let profile = profile(stage, major, minor).ok_or_else(unsupported)?;
        Ok(Self {
            fourcc,
            bytes,
            profile,
            version: ShaderVersion::new(stage, major, minor),
        })
    }
}

/// Returns the name of the Shader Model 4 or 5 profile of `stage` at version
/// `major.minor`, or `None` when no such profile exists.
const fn profile(stage: ShaderStage, major: u8, minor: u8) -> Option<&'static str> {
    use ShaderStage::{Compute, Domain, Geometry, Hull, Library, Pixel, Vertex};
    Some(match (stage, major, minor) {
        (Pixel, 4, 0) => "ps_4_0",
        (Pixel, 4, 1) => "ps_4_1",
        (Pixel, 5, 0) => "ps_5_0",
        (Pixel, 5, 1) => "ps_5_1",
        (Vertex, 4, 0) => "vs_4_0",
        (Vertex, 4, 1) => "vs_4_1",
        (Vertex, 5, 0) => "vs_5_0",
        (Vertex, 5, 1) => "vs_5_1",
        (Geometry, 4, 0) => "gs_4_0",
        (Geometry, 4, 1) => "gs_4_1",
        (Geometry, 5, 0) => "gs_5_0",
        (Geometry, 5, 1) => "gs_5_1",
        (Hull, 4, 0) => "hs_4_0",
        (Hull, 4, 1) => "hs_4_1",
        (Hull, 5, 0) => "hs_5_0",
        (Hull, 5, 1) => "hs_5_1",
        (Domain, 4, 0) => "ds_4_0",
        (Domain, 4, 1) => "ds_4_1",
        (Domain, 5, 0) => "ds_5_0",
        (Domain, 5, 1) => "ds_5_1",
        (Compute, 4, 0) => "cs_4_0",
        (Compute, 4, 1) => "cs_4_1",
        (Compute, 5, 0) => "cs_5_0",
        (Compute, 5, 1) => "cs_5_1",
        (Library | Pixel | Vertex | Geometry | Hull | Domain | Compute, _, _) => return None,
    })
}
