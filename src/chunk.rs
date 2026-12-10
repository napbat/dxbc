//! The chunks of a container: the raw chunk, its typed data, and the writer
//! of a chunk.

use alloc::boxed::Box;
use alloc::vec::Vec;

use crate::bytecode::ShaderBytecode;
use crate::chunks::{
    dxil, hash, ildn, pdbi, psv0, rdat, rdef, rts0, sfi0, signature, srci, stat, vers,
};

#[doc(inline)]
pub use crate::chunks::read::ChunkParseError;
#[doc(inline)]
pub use crate::chunks::write::ChunkWriteError;

/// One chunk of a container, as its four-character code and its payload.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Chunk<'a> {
    /// The four-character code of the chunk, such as `RDEF` or `SHEX`.
    pub fourcc: [u8; 4],
    /// The payload, after the 8-byte chunk header.
    pub data: &'a [u8],
}

impl<'a> Chunk<'a> {
    /// Parse the payload into the typed data of its four-character code.
    ///
    /// A chunk whose layout the crate does not read gives
    /// [`ChunkData::Opaque`] with its bytes.
    ///
    /// # Errors
    ///
    /// Returns a [`ChunkParseError`] when the payload of a recognized chunk
    /// does not hold the layout of the chunk.
    pub fn parse(&self) -> Result<ChunkData<'a>, ChunkParseError> {
        ChunkData::parse(*self)
    }
}

/// A chunk payload serialized to bytes, ready for [`encode`](crate::encode).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WritableChunk {
    /// The four-character code of the chunk.
    pub fourcc: [u8; 4],
    /// The payload, after the 8-byte chunk header.
    pub data: Vec<u8>,
}

/// Write a typed chunk back to its bytes.
pub trait ChunkWriter {
    /// Return the four-character code of the chunk.
    fn fourcc(&self) -> [u8; 4];

    /// Serialize the payload of the chunk, after the 8-byte chunk header.
    ///
    /// # Errors
    ///
    /// Returns a [`ChunkWriteError`] when a field holds a value that the wire
    /// format cannot store: a reserved field that is not zero, a string with
    /// a null byte, a value that exceeds its wire field, or a value that
    /// breaks a rule of the format.
    fn write_payload(&self) -> Result<Vec<u8>, ChunkWriteError>;

    /// Serialize the chunk with its four-character code.
    ///
    /// # Errors
    ///
    /// Returns the error of [`Self::write_payload`].
    fn to_writable(&self) -> Result<WritableChunk, ChunkWriteError> {
        Ok(WritableChunk {
            fourcc: self.fourcc(),
            data: self.write_payload()?,
        })
    }
}

/// The typed data of one chunk.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum ChunkData<'a> {
    /// `RDEF`: resource definitions (constant buffers, bindings, creator).
    ResourceDef(rdef::ResourceDef<'a>),
    /// `ISGN` or `ISG1`: the input signature.
    InputSignature(signature::Signature<'a>),
    /// `OSGN`, `OSG1` or `OSG5`: the output signature.
    OutputSignature(signature::Signature<'a>),
    /// `PCSG` or `PSG1`: the patch constant signature of a hull or domain
    /// shader.
    PatchConstantSignature(signature::Signature<'a>),
    /// `SHEX` or `SHDR`: Shader Model 4 or 5 bytecode, with the profile that
    /// its version token names.
    Shader(ShaderBytecode<'a>),
    /// `STAT`: the statistics of a Shader Model 4 or 5 program.
    Stats(stat::ShaderStats),
    /// `STAT`: the reflection of a Shader Model 6 program, as a `DXIL`
    /// program.
    DxilReflection(dxil::Program<'a>),
    /// `RTS0`: a Direct3D 12 root signature.
    RootSignature(rts0::RootSignature),
    /// `SFI0`: the feature flags of the shader.
    FeatureInfo(sfi0::ShaderFeatureInfo),
    /// `HASH`: the hash of a Shader Model 6 program.
    Hash(hash::ShaderDigest),
    /// `ILDN`: the debug name.
    DebugName(ildn::DebugName<'a>),
    /// `ILDB`: the Shader Model 6 program with its debug information.
    DebugProgram(dxil::Program<'a>),
    /// `SRCI`: the source names, contents and compiler arguments.
    SourceInfo(srci::SourceInfo<'a>),
    /// `PDBI`: the program database metadata, compressed or not.
    ShaderPdbInfo(pdbi::ShaderPdbInfo<'a>),
    /// `DXIL`: a Shader Model 6 program.
    Dxil(dxil::Program<'a>),
    /// `PSV0`: the pipeline state validation data.
    PipelineStateValidation(Box<psv0::PipelineStateValidation>),
    /// `RDAT`: the runtime data tables.
    RuntimeData(rdat::RuntimeData),
    /// `VERS`: the version of the compiler.
    CompilerVersion(vers::CompilerVersion<'a>),
    /// A chunk that the crate keeps as bytes: the tool data of `PRIV`, the
    /// Direct3D 11 library chunks `LIBF`, `LIBH` and `LFS0`, whose layouts
    /// no public source states, and each code that the crate does not
    /// recognize.
    Opaque {
        /// The four-character code of the chunk.
        fourcc: [u8; 4],
        /// The payload.
        data: &'a [u8],
    },
}

impl<'a> ChunkData<'a> {
    /// Parse the payload of `chunk` into the typed data of its
    /// four-character code.
    ///
    /// # Errors
    ///
    /// Returns a [`ChunkParseError`] when the payload of a recognized chunk
    /// does not hold the layout of the chunk.
    pub fn parse(chunk: Chunk<'a>) -> Result<Self, ChunkParseError> {
        let Chunk { fourcc, data } = chunk;
        Ok(match &fourcc {
            b"RDEF" => Self::ResourceDef(rdef::ResourceDef::parse(data)?),
            b"ISGN" | b"ISG1" => Self::InputSignature(signature::Signature::parse(fourcc, data)?),
            b"OSGN" | b"OSG1" | b"OSG5" => {
                Self::OutputSignature(signature::Signature::parse(fourcc, data)?)
            }
            b"PCSG" | b"PSG1" => {
                Self::PatchConstantSignature(signature::Signature::parse(fourcc, data)?)
            }
            b"SHEX" | b"SHDR" => Self::Shader(ShaderBytecode::parse(fourcc, data)?),
            b"STAT" if dxil::Program::holds(data) => {
                Self::DxilReflection(dxil::Program::parse(fourcc, data)?)
            }
            b"STAT" => Self::Stats(stat::ShaderStats::parse(data)?),
            b"RTS0" => Self::RootSignature(rts0::RootSignature::parse(data)?),
            b"SFI0" => Self::FeatureInfo(sfi0::ShaderFeatureInfo::parse(data)?),
            b"HASH" => Self::Hash(hash::ShaderDigest::parse(data)?),
            b"ILDN" => Self::DebugName(ildn::DebugName::parse(data)?),
            b"ILDB" => Self::DebugProgram(dxil::Program::parse(fourcc, data)?),
            b"SRCI" => Self::SourceInfo(srci::SourceInfo::parse(data)?),
            b"PDBI" => Self::ShaderPdbInfo(pdbi::ShaderPdbInfo::parse(data)?),
            b"DXIL" => Self::Dxil(dxil::Program::parse(fourcc, data)?),
            b"PSV0" => {
                Self::PipelineStateValidation(Box::new(psv0::PipelineStateValidation::parse(data)?))
            }
            b"RDAT" => Self::RuntimeData(rdat::RuntimeData::parse(data)?),
            b"VERS" => Self::CompilerVersion(vers::CompilerVersion::parse(data)?),
            _ => Self::Opaque { fourcc, data },
        })
    }

    /// Serialize the chunk back to bytes.
    ///
    /// # Errors
    ///
    /// Returns the error of [`ChunkWriter::write_payload`] of the typed
    /// chunk.
    pub fn to_writable(&self) -> Result<WritableChunk, ChunkWriteError> {
        match self {
            Self::ResourceDef(chunk) => chunk.to_writable(),
            Self::InputSignature(chunk)
            | Self::OutputSignature(chunk)
            | Self::PatchConstantSignature(chunk) => chunk.to_writable(),
            Self::Shader(code) => Ok(WritableChunk {
                fourcc: code.fourcc,
                data: code.bytes.to_vec(),
            }),
            Self::Stats(chunk) => chunk.to_writable(),
            Self::DxilReflection(chunk) | Self::Dxil(chunk) | Self::DebugProgram(chunk) => {
                chunk.to_writable()
            }
            Self::RootSignature(chunk) => chunk.to_writable(),
            Self::FeatureInfo(chunk) => chunk.to_writable(),
            Self::Hash(chunk) => chunk.to_writable(),
            Self::DebugName(chunk) => chunk.to_writable(),
            Self::SourceInfo(chunk) => chunk.to_writable(),
            Self::ShaderPdbInfo(chunk) => chunk.to_writable(),
            Self::PipelineStateValidation(chunk) => chunk.to_writable(),
            Self::RuntimeData(chunk) => chunk.to_writable(),
            Self::CompilerVersion(chunk) => chunk.to_writable(),
            Self::Opaque { fourcc, data } => Ok(WritableChunk {
                fourcc: *fourcc,
                data: data.to_vec(),
            }),
        }
    }
}
