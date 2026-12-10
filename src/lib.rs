//! Read and write DirectX shader containers.
//!
//! A DirectX shader container (`DXContainer`, magic `DXBC`) is the file that
//! `fxc` and `dxc` write and Direct3D 10 to 12 read. This crate reads and
//! writes the container header, the chunk table, the checksum, and each chunk
//! that it recognizes: signatures, resource definitions, statistics, feature
//! flags, root signatures, pipeline state validation, runtime data, debug and
//! source data, and the `DXIL` program header. It also reads the native
//! programs that an Xbox Series container keeps in its `DXIL` chunk
//! ([`NativeCode`]).
//!
//! The crate decodes no instruction. Of Shader Model 4 and 5 bytecode it
//! reads the version token only ([`ShaderBytecode`]), and it keeps LLVM
//! bitcode and native machine code as bytes.
//!
//! The crate is `no_std` with `alloc`, uses no `unsafe` code, and treats each
//! input as untrusted: a read never panics, and each failure is a typed
//! error ([`ContainerError`], [`ChunkParseError`]).
//!
//! # Read a container
//!
//! [`Container::parse`] reads the container at the start of the bytes, and
//! [`scan`] finds each container in a larger file. [`Shader`] gives typed
//! access to the chunks and writes the metadata as text.
//!
//! ```
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! # let bytes = dxbc::encode(&[dxbc::WritableChunk { fourcc: *b"SHDR", data: vec![0x40, 0, 0, 0, 2, 0, 0, 0] }])?;
//! let shader = dxbc::Shader::parse(&bytes)?;
//! if let Some(code) = shader.code()? {
//!     assert_eq!(code.profile, "ps_4_0");
//! }
//! assert!(shader.container().checksum_matches());
//! # Ok(())
//! # }
//! ```
//!
//! # Edit a container
//!
//! Each chunk writes back to its bytes ([`ChunkData::to_writable`]), and
//! [`encode`] writes a container with a fresh checksum.
//!
//! ```
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! # let bytes = dxbc::encode(&[dxbc::WritableChunk { fourcc: *b"PRIV", data: vec![1, 2, 3] }])?;
//! let container = dxbc::Container::parse(&bytes)?;
//! let mut chunks = Vec::new();
//! for chunk in &container.chunks {
//!     chunks.push(chunk.parse()?.to_writable()?);
//! }
//! chunks.retain(|chunk| &chunk.fourcc != b"PRIV");
//! let edited = dxbc::encode(&chunks)?;
//! assert!(dxbc::Container::parse(&edited)?.checksum_matches());
//! # Ok(())
//! # }
//! ```

#![no_std]

extern crate alloc;

mod bytecode;
mod checksum;
mod chunk;
pub mod chunks;
mod container;
mod error;
mod native;
mod shader;
mod util;
mod version;

#[doc(inline)]
pub use bytecode::ShaderBytecode;
#[doc(inline)]
pub use checksum::{checksum, update_checksum};
#[doc(inline)]
pub use chunk::{Chunk, ChunkData, ChunkParseError, ChunkWriteError, ChunkWriter, WritableChunk};
#[doc(inline)]
pub use container::{
    ChunkRange, Container, ContainerLayout, ContainerVersion, DIGEST, MAGIC, SHADER_FOURCC, Scan,
    encode, encode_with_header, scan,
};
#[doc(inline)]
pub use error::ContainerError;
#[doc(inline)]
pub use native::{
    FSSM_MAGIC, InflateFailure, MAX_FSSM_LEN, NativeCode, NativeError, NativePart, NativeProgram,
    NativeStage, NativeStageKind, XBCH_MAGIC, XDAT_MAGIC, XdatEntry, XdatKind,
};
#[doc(inline)]
pub use shader::{Description, Shader};
#[doc(inline)]
pub use version::{ShaderStage, ShaderVersion};
