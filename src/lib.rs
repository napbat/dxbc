//! Read and write DirectX shader containers.
//!
//! A DirectX shader container (`DXContainer`, magic `DXBC`) is the file that
//! `fxc` and `dxc` write and Direct3D 10 to 12 read. This crate owns the
//! container header, the chunk table, the checksum ([`dxbc_checksum`]), and
//! every chunk that it recognizes: signatures, resource definitions,
//! statistics, feature flags, root signatures, pipeline-state validation,
//! runtime data, debug and source data, and the `DXIL` envelope with its
//! program header. It reads the native programs that an Xbox Series
//! container keeps in its `DXIL` chunk ([`NativeCode`]).
//!
//! The crate decodes no instruction. Of the Shader Model 4 and 5 bytecode
//! it reads the version token only ([`ShaderBytecode`]), and it keeps LLVM
//! bitcode and native machine code as bytes.
//!
//! Metadata strings and raw blobs borrow from the input buffer through
//! `Cow<'a, T>`: reads do not allocate, and a mutation takes ownership.
//!
//! # Quick start
//!
//! ```
//! for shader in dxbc::parse(b"no container") {
//!     print!("{shader}");
//! }
//! ```
//!
//! Every module of this crate uses safe Rust.

extern crate alloc;

mod bytecode;
/// DXBC container checksum (the modified-MD5 header digest).
mod checksum;
/// Typed parsers for recognized DXBC chunk FourCCs; unknown data stays opaque.
pub mod chunks;
/// DXBC container (header + chunk table) parser and writer.
mod container;
mod native;
mod shader;
mod util;
mod version;

#[doc(inline)]
pub use bytecode::ShaderBytecode;
#[doc(inline)]
pub use checksum::dxbc_checksum;
#[doc(inline)]
pub use container::{
    ChunkRange, ContainerLayout, ContainerVersion, DXBC_MAGIC, DxbcChunk, DxbcContainer,
    SHADER_FOURCC, encode_dxbc, encode_dxbc_with_header, scan_dxbc,
};
#[doc(inline)]
pub use native::{
    FSSM_MAGIC, InflateFailure, MAX_FSSM_LEN, NativeCode, NativeError, NativePart, NativeProgram,
    NativeStage, NativeStageKind, XBCH_MAGIC, XDAT_MAGIC, XdatEntry, XdatKind, parse_native,
};
#[doc(inline)]
pub use shader::{Description, Shader, parse};
#[doc(inline)]
pub use version::{ShaderStage, ShaderVersion};
