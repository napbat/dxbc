//! Typed access to the chunks of one container, and its metadata as text.

use alloc::vec::Vec;
use core::cell::OnceCell;
use core::fmt;

use crate::bytecode::ShaderBytecode;
use crate::chunk::{ChunkData, ChunkParseError};
use crate::chunks::{dxil, hash, ildn, rdef, rts0, sfi0, signature, stat};
use crate::container::{Container, SHADER_FOURCC};
use crate::error::ContainerError;
use crate::util::Fourcc;

/// One container with typed access to its chunks, and its metadata as text.
///
/// [`Shader::parse`] and [`Shader::new`] create it. A chunk is parsed on the
/// first access and kept, so a `Shader` is cheap to create.
pub struct Shader<'a> {
    container: Container<'a>,
    /// The parsed chunks, one cell for each chunk of the container.
    parsed: Vec<OnceCell<Result<ChunkData<'a>, ChunkParseError>>>,
}

impl fmt::Debug for Shader<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Shader")
            .field("container", &self.container)
            .field(
                "parsed",
                &self
                    .parsed
                    .iter()
                    .filter(|cell| cell.get().is_some())
                    .count(),
            )
            .finish()
    }
}

/// Return the typed data `$variant` of the first chunk with one of the codes
/// `$codes`.
macro_rules! typed {
    ($shader:expr, [$($code:literal),+], $variant:ident) => {
        match $shader.find(&[$(*$code),+])? {
            Some(ChunkData::$variant(data)) => Ok(Some(data)),
            _ => Ok(None),
        }
    };
}

impl<'a> Shader<'a> {
    /// Parse the container at the start of `bytes`.
    ///
    /// # Errors
    ///
    /// Returns the [`ContainerError`] of [`Container::parse`].
    pub fn parse(bytes: &'a [u8]) -> Result<Self, ContainerError> {
        Container::parse(bytes).map(Self::new)
    }

    /// Wrap the container `container`. No chunk is parsed yet.
    #[must_use]
    pub fn new(container: Container<'a>) -> Self {
        let parsed = container.chunks.iter().map(|_| OnceCell::new()).collect();
        Self { container, parsed }
    }

    /// Return the container.
    #[must_use]
    pub const fn container(&self) -> &Container<'a> {
        &self.container
    }

    /// Return the parse of the chunk at `index`, parsed on the first call.
    fn chunk_at(&self, index: usize) -> Result<&ChunkData<'a>, ChunkParseError> {
        self.parsed[index]
            .get_or_init(|| self.container.chunks[index].parse())
            .as_ref()
            .map_err(|error| *error)
    }

    /// Return the parse of the first chunk with one of the codes `codes`.
    fn find(&self, codes: &[[u8; 4]]) -> Result<Option<&ChunkData<'a>>, ChunkParseError> {
        self.container
            .chunks
            .iter()
            .position(|chunk| codes.contains(&chunk.fourcc))
            .map(|index| self.chunk_at(index))
            .transpose()
    }

    /// Return each chunk, parsed, in container order.
    pub fn chunks(&self) -> impl Iterator<Item = Result<&ChunkData<'a>, ChunkParseError>> {
        (0..self.parsed.len()).map(|index| self.chunk_at(index))
    }

    /// Return the Shader Model 4 or 5 bytecode of the `SHEX` or `SHDR`
    /// chunk, or `None` when the container holds neither.
    ///
    /// # Errors
    ///
    /// Returns the [`ChunkParseError`] of the chunk.
    pub fn code(&self) -> Result<Option<ShaderBytecode<'a>>, ChunkParseError> {
        match self.find(&SHADER_FOURCC)? {
            Some(ChunkData::Shader(code)) => Ok(Some(*code)),
            _ => Ok(None),
        }
    }

    /// Return the resource definitions of the `RDEF` chunk.
    ///
    /// # Errors
    ///
    /// Returns the [`ChunkParseError`] of the chunk.
    pub fn resource_def(&self) -> Result<Option<&rdef::ResourceDef<'a>>, ChunkParseError> {
        typed!(self, [b"RDEF"], ResourceDef)
    }

    /// Return the input signature of the `ISGN` or `ISG1` chunk.
    ///
    /// # Errors
    ///
    /// Returns the [`ChunkParseError`] of the chunk.
    pub fn input_signature(&self) -> Result<Option<&signature::Signature<'a>>, ChunkParseError> {
        typed!(self, [b"ISGN", b"ISG1"], InputSignature)
    }

    /// Return the output signature of the `OSGN`, `OSG1` or `OSG5` chunk.
    ///
    /// # Errors
    ///
    /// Returns the [`ChunkParseError`] of the chunk.
    pub fn output_signature(&self) -> Result<Option<&signature::Signature<'a>>, ChunkParseError> {
        typed!(self, [b"OSGN", b"OSG1", b"OSG5"], OutputSignature)
    }

    /// Return the patch constant signature of the `PCSG` or `PSG1` chunk of
    /// a hull or domain shader.
    ///
    /// # Errors
    ///
    /// Returns the [`ChunkParseError`] of the chunk.
    pub fn patch_constant_signature(
        &self,
    ) -> Result<Option<&signature::Signature<'a>>, ChunkParseError> {
        typed!(self, [b"PCSG", b"PSG1"], PatchConstantSignature)
    }

    /// Return the statistics of the `STAT` chunk of a Shader Model 4 or 5
    /// program.
    ///
    /// # Errors
    ///
    /// Returns the [`ChunkParseError`] of the chunk.
    pub fn stats(&self) -> Result<Option<&stat::ShaderStats>, ChunkParseError> {
        typed!(self, [b"STAT"], Stats)
    }

    /// Return the hash of the `HASH` chunk.
    ///
    /// # Errors
    ///
    /// Returns the [`ChunkParseError`] of the chunk.
    pub fn hash(&self) -> Result<Option<&hash::ShaderDigest>, ChunkParseError> {
        typed!(self, [b"HASH"], Hash)
    }

    /// Return the root signature of the `RTS0` chunk.
    ///
    /// # Errors
    ///
    /// Returns the [`ChunkParseError`] of the chunk.
    pub fn root_signature(&self) -> Result<Option<&rts0::RootSignature>, ChunkParseError> {
        typed!(self, [b"RTS0"], RootSignature)
    }

    /// Return the feature flags of the `SFI0` chunk.
    ///
    /// # Errors
    ///
    /// Returns the [`ChunkParseError`] of the chunk.
    pub fn feature_info(&self) -> Result<Option<&sfi0::ShaderFeatureInfo>, ChunkParseError> {
        typed!(self, [b"SFI0"], FeatureInfo)
    }

    /// Return the debug name of the `ILDN` chunk.
    ///
    /// # Errors
    ///
    /// Returns the [`ChunkParseError`] of the chunk.
    pub fn debug_name(&self) -> Result<Option<&ildn::DebugName<'a>>, ChunkParseError> {
        typed!(self, [b"ILDN"], DebugName)
    }

    /// Return the Shader Model 6 program of the `DXIL` chunk.
    ///
    /// # Errors
    ///
    /// Returns the [`ChunkParseError`] of the chunk.
    pub fn dxil(&self) -> Result<Option<&dxil::Program<'a>>, ChunkParseError> {
        typed!(self, [b"DXIL"], Dxil)
    }

    /// Format the metadata of the container as commented disassembly text.
    ///
    /// `code` writes the shader bytecode at its place between the metadata
    /// blocks, for example as an instruction listing. The
    /// [`Display`](fmt::Display) of [`Shader`] writes the metadata only. A
    /// chunk that does not parse writes its error as a comment.
    pub fn describe<F>(&self, code: F) -> Description<'_, 'a, F>
    where
        F: Fn(&ShaderBytecode<'a>, &mut fmt::Formatter<'_>) -> fmt::Result,
    {
        Description { shader: self, code }
    }
}

impl<'a> From<Container<'a>> for Shader<'a> {
    fn from(container: Container<'a>) -> Self {
        Self::new(container)
    }
}

/// The metadata text of one container, with the shader bytecode written by
/// a caller. [`Shader::describe`] creates it.
pub struct Description<'s, 'a, F> {
    shader: &'s Shader<'a>,
    code: F,
}

impl<F> fmt::Debug for Description<'_, '_, F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Description")
            .field("shader", self.shader)
            .finish_non_exhaustive()
    }
}

impl fmt::Display for Shader<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.describe(|_, _| Ok(())).fmt(f)
    }
}

impl<'a, F> fmt::Display for Description<'_, 'a, F>
where
    F: Fn(&ShaderBytecode<'a>, &mut fmt::Formatter<'_>) -> fmt::Result,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let shader = self.shader;
        write_part(f, shader.root_signature(), |f, rs| write!(f, "{rs}"))?;
        write_part(f, shader.resource_def(), |f, def| write!(f, "{def}"))?;
        write_part(f, shader.input_signature(), |f, sig| write!(f, "{sig}"))?;
        write_part(f, shader.output_signature(), |f, sig| write!(f, "{sig}"))?;
        write_part(f, shader.patch_constant_signature(), |f, sig| {
            write!(f, "{sig}")
        })?;
        write_part(f, shader.debug_name(), |f, name| write!(f, "{name}"))?;
        write_part(f, shader.feature_info(), |f, info| writeln!(f, "{info}//"))?;
        write_part(f, shader.hash(), |f, hash| writeln!(f, "{hash}//"))?;
        write_part(f, shader.code(), |f, code| (self.code)(&code, f))?;
        write_part(f, shader.stats(), |f, stats| write!(f, "{stats}"))?;
        write_part(f, shader.dxil(), |f, program| write!(f, "{program}"))?;

        // The other chunks: validation, runtime, source, debug and opaque
        // data.
        for chunk in shader.chunks() {
            match chunk {
                Ok(ChunkData::PipelineStateValidation(chunk)) => write!(f, "{chunk}")?,
                Ok(ChunkData::RuntimeData(chunk)) => write!(f, "{chunk}")?,
                Ok(ChunkData::SourceInfo(chunk)) => write!(f, "{chunk}")?,
                Ok(ChunkData::ShaderPdbInfo(chunk)) => write!(f, "{chunk}")?,
                Ok(ChunkData::DxilReflection(chunk) | ChunkData::DebugProgram(chunk)) => {
                    write!(f, "{chunk}")?;
                }
                Ok(ChunkData::CompilerVersion(chunk)) => write!(f, "{chunk}")?,
                Ok(ChunkData::Opaque { fourcc, data }) => {
                    writeln!(f, "// {}: {} bytes", Fourcc(*fourcc), data.len())?;
                }
                _ => {}
            }
        }
        Ok(())
    }
}

/// Write the chunk `part` with `write`, its error as a comment, or nothing
/// when the container does not hold it.
fn write_part<T>(
    f: &mut fmt::Formatter<'_>,
    part: Result<Option<T>, ChunkParseError>,
    write: impl FnOnce(&mut fmt::Formatter<'_>, T) -> fmt::Result,
) -> fmt::Result {
    match part {
        Ok(Some(value)) => write(f, value),
        Ok(None) => Ok(()),
        Err(error) => writeln!(f, "// {error}\n//"),
    }
}
