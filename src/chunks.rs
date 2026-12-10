//! Typed parsers for recognized DXBC chunk types.
//!
//! Each sub-module handles one (or a family of related) chunk FourCCs.
//! [`DxbcChunk::parse`](crate::DxbcChunk::parse) dispatches on the
//! FourCC and returns a typed [`ChunkData`](crate::chunks::ChunkData) variant so callers never need to
//! match on raw strings themselves.

pub mod dxil;
pub mod hash;
pub mod ildb;
pub mod ildn;
pub mod lfs0;
pub mod libf;
pub mod libh;
pub mod pdbi;
pub mod priv_;
pub mod psv0;
pub mod rdat;
pub mod rdef;
pub mod rts0;
pub mod sfi0;
pub mod signature;
pub mod srci;
pub mod stat;
pub mod vers;
mod write_error;

use alloc::vec::Vec;

use crate::bytecode::ShaderBytecode;
use crate::container::DxbcChunk;

/// A chunk payload serialized to bytes, ready for container assembly.
#[derive(Debug, Clone)]
pub struct WritableChunk {
    /// `FourCC` identifying this chunk type.
    pub fourcc: [u8; 4],
    /// Serialized chunk payload (everything after the 8-byte fourcc+size header).
    pub data: Vec<u8>,
}

/// Trait for chunk types that support serialization back to binary.
///
/// Not all chunk types implement this — only those with fully understood
/// binary layouts. Implement incrementally as needed.
pub trait ChunkWriter {
    /// The `FourCC` code to use when writing this chunk.
    fn fourcc(&self) -> [u8; 4];

    /// Serialize the chunk payload (everything after the 8-byte fourcc+size header).
    ///
    /// # Errors
    ///
    /// Returns [`ChunkWriteError`] when a field holds a value that the wire
    /// format cannot store: a reserved field that is not zero, a string with
    /// a null byte, a value that exceeds its wire field, or a value that
    /// breaks a rule of the format.
    fn write_payload(&self) -> Result<Vec<u8>, ChunkWriteError>;

    /// Produce a complete [`WritableChunk`] (fourcc + payload).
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

pub use write_error::ChunkWriteError;
pub(crate) use write_error::{no_null, require, reserved, sized, wire_u16, wire_u32};

/// Parsed payload for any known DXBC chunk.
///
/// Adding a new chunk type:
/// 1. Create `chunks/<name>.rs` — struct + `parse_<name>()` returning `Option<T>` + `Display`.
/// 2. Add a variant here.
/// 3. Add a `try_parse!` arm in [`parse_chunk`].
#[derive(Debug)]
pub enum ChunkData<'a> {
    /// RDEF — resource definitions (constant buffers, bindings, creator).
    Rdef(rdef::ResourceDef<'a>),
    /// ISGN / ISG1 — input signature.
    InputSignature(signature::Signature<'a>),
    /// OSGN / OSG1 / OSG5 — output signature.
    OutputSignature(signature::Signature<'a>),
    /// PCSG / PSG1 — patch constant signature (hull/domain shaders).
    PatchConstantSignature(signature::Signature<'a>),
    /// SHEX / SHDR — Shader Model 4 or 5 bytecode, with the profile its
    /// version token names.
    Shader(ShaderBytecode<'a>),
    /// STAT — shader statistics.
    Stats(stat::ShaderStats),
    /// RTS0 — D3D12 root signature.
    RootSignature(rts0::RootSignature),
    /// SFI0 — shader feature info flags.
    FeatureInfo(sfi0::ShaderFeatureInfo),
    /// HASH — published DXIL shader hash.
    Hash(hash::ShaderHash),
    /// ILDN — debug name.
    DebugName(ildn::DebugName<'a>),
    /// ILDB — embedded debug data blob.
    DebugData(ildb::DebugData<'a>),
    /// SRCI — embedded source names, contents, and compiler arguments.
    SourceInfo(srci::SourceInfo<'a>),
    /// PDBI — compressed or uncompressed RDAT-formatted PDB metadata.
    ShaderPdbInfo(pdbi::ShaderPdbInfo<'a>),
    /// PRIV — private / tool-specific data.
    PrivateData(priv_::PrivateData<'a>),
    /// DXIL — SM6.0+ shader bytecode (LLVM IR).
    Dxil(dxil::DxilData<'a>),
    /// STAT — SM6 reflection data encoded as a DXIL program.
    DxilReflection(dxil::DxilData<'a>),
    /// PSV0 — pipeline state validation.
    PipelineStateValidation(alloc::boxed::Box<psv0::PipelineStateValidation>),
    /// RDAT — runtime data tables.
    RuntimeData(rdat::RuntimeData),
    /// VERS — compiler version metadata.
    CompilerVersion(vers::CompilerVersion<'a>),
    /// LIBF — library function table.
    LibraryFunction(libf::LibraryFunction),
    /// LFS0 — library function signatures.
    LibraryFunctionSignatures(lfs0::LibraryFunctionSignatures),
    /// LIBH — library header.
    LibraryHeader(libh::LibraryHeader),
    /// Unrecognized chunk — preserved so nothing is silently dropped.
    Unknown {
        /// `FourCC` identifier of the unknown chunk.
        fourcc: [u8; 4],
        /// Raw chunk data.
        data: &'a [u8],
    },
}

/// Call a chunk parser and fall back to `Unknown` on `None`.
macro_rules! try_parse {
    ($data:expr, $fourcc:expr, $variant:ident, $parse:path) => {
        match $parse($data) {
            Some(v) => ChunkData::$variant(v),
            None => ChunkData::Unknown {
                fourcc: $fourcc,
                data: $data,
            },
        }
    };
}

/// Parse a raw [`DxbcChunk`] into a typed [`ChunkData`].
#[must_use]
pub fn parse_chunk<'a>(chunk: &DxbcChunk<'a>) -> ChunkData<'a> {
    let d = chunk.data;
    let cc = chunk.fourcc;
    match chunk.fourcc_str() {
        "RDEF" => match rdef::parse_rdef(d) {
            Some(rd) => ChunkData::Rdef(rd),
            None => ChunkData::Unknown {
                fourcc: cc,
                data: d,
            },
        },
        "ISGN" | "ISG1" => match signature::parse_signature_chunk(cc, d) {
            Some(signature) => ChunkData::InputSignature(signature),
            None => ChunkData::Unknown {
                fourcc: cc,
                data: d,
            },
        },
        "OSGN" | "OSG1" | "OSG5" => match signature::parse_signature_chunk(cc, d) {
            Some(signature) => ChunkData::OutputSignature(signature),
            None => ChunkData::Unknown {
                fourcc: cc,
                data: d,
            },
        },
        "PCSG" | "PSG1" => match signature::parse_signature_chunk(cc, d) {
            Some(signature) => ChunkData::PatchConstantSignature(signature),
            None => ChunkData::Unknown {
                fourcc: cc,
                data: d,
            },
        },
        "SHEX" | "SHDR" => match ShaderBytecode::parse(cc, d) {
            Some(code) => ChunkData::Shader(code),
            None => ChunkData::Unknown {
                fourcc: cc,
                data: d,
            },
        },

        "RTS0" => try_parse!(d, cc, RootSignature, rts0::parse_rts0),
        "STAT" => match dxil::parse_dxil_with_fourcc(d, cc) {
            Some(program) => ChunkData::DxilReflection(program),
            None => try_parse!(d, cc, Stats, stat::parse_stat),
        },
        "SFI0" => try_parse!(d, cc, FeatureInfo, sfi0::parse_sfi0),
        "HASH" => match hash::parse_hash(d, cc) {
            Some(h) => ChunkData::Hash(h),
            None => ChunkData::Unknown {
                fourcc: cc,
                data: d,
            },
        },
        "ILDN" => try_parse!(d, cc, DebugName, ildn::parse_ildn),
        "ILDB" => try_parse!(d, cc, DebugData, ildb::parse_ildb),
        "SRCI" => try_parse!(d, cc, SourceInfo, srci::parse_srci),
        "PDBI" => try_parse!(d, cc, ShaderPdbInfo, pdbi::parse_pdbi),
        "PRIV" => try_parse!(d, cc, PrivateData, priv_::parse_priv),
        "DXIL" => try_parse!(d, cc, Dxil, dxil::parse_dxil),
        "PSV0" => match psv0::parse::parse_psv0(d) {
            Some(v) => ChunkData::PipelineStateValidation(alloc::boxed::Box::new(v)),
            None => ChunkData::Unknown {
                fourcc: cc,
                data: d,
            },
        },
        "RDAT" => try_parse!(d, cc, RuntimeData, rdat::parse::parse_rdat),
        "VERS" => try_parse!(d, cc, CompilerVersion, vers::parse_vers),
        "LIBF" => try_parse!(d, cc, LibraryFunction, libf::parse_libf),
        "LFS0" => try_parse!(d, cc, LibraryFunctionSignatures, lfs0::parse_lfs0),
        "LIBH" => try_parse!(d, cc, LibraryHeader, libh::parse_libh),

        _ => ChunkData::Unknown {
            fourcc: cc,
            data: d,
        },
    }
}

impl ChunkData<'_> {
    /// Serialize this chunk back to binary.
    ///
    /// # Errors
    ///
    /// Returns the error of [`ChunkWriter::write_payload`] of the typed
    /// chunk.
    pub fn to_writable(&self) -> Result<WritableChunk, ChunkWriteError> {
        match self {
            ChunkData::Stats(s) => s.to_writable(),
            ChunkData::FeatureInfo(fi) => fi.to_writable(),
            ChunkData::Hash(h) => h.to_writable(),
            ChunkData::DebugName(dn) => dn.to_writable(),
            ChunkData::RootSignature(rs) => rs.to_writable(),
            ChunkData::InputSignature(sig)
            | ChunkData::OutputSignature(sig)
            | ChunkData::PatchConstantSignature(sig) => sig.to_writable(),
            ChunkData::DebugData(dd) => dd.to_writable(),
            ChunkData::SourceInfo(si) => si.to_writable(),
            ChunkData::ShaderPdbInfo(pi) => pi.to_writable(),
            ChunkData::PrivateData(pd) => pd.to_writable(),
            ChunkData::Dxil(d) | ChunkData::DxilReflection(d) => d.to_writable(),
            ChunkData::PipelineStateValidation(p) => p.to_writable(),
            ChunkData::RuntimeData(r) => r.to_writable(),
            ChunkData::CompilerVersion(v) => v.to_writable(),
            ChunkData::LibraryFunction(lf) => lf.to_writable(),
            ChunkData::LibraryFunctionSignatures(ls) => ls.to_writable(),
            ChunkData::LibraryHeader(lh) => lh.to_writable(),
            ChunkData::Rdef(rd) => rd.to_writable(),
            ChunkData::Shader(code) => Ok(WritableChunk {
                fourcc: code.fourcc,
                data: code.bytes.to_vec(),
            }),
            ChunkData::Unknown { fourcc, data } => Ok(WritableChunk {
                fourcc: *fourcc,
                data: data.to_vec(),
            }),
        }
    }
}
