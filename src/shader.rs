//! High-level Direct3D shader container access and formatting.

use alloc::vec::Vec;
use core::cell::OnceCell;
use core::fmt;

use crate::bytecode::ShaderBytecode;
use crate::chunks::ChunkData;
use crate::container::DxbcContainer;

/// A parsed DXBC shader container with typed chunk access and formatting.
///
/// Created by [`parse`] or [`Shader::from_container`]. Chunks are parsed
/// lazily on first access through the typed accessor methods, so
/// constructing a `Shader` is cheap.
pub struct Shader<'a> {
    /// The underlying DXBC container (chunk table + raw data).
    container: DxbcContainer<'a>,
    /// Lazily parsed chunks, one cell per container chunk index.
    parsed: Vec<OnceCell<ChunkData<'a>>>,
}

impl fmt::Debug for Shader<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Shader")
            .field("container", &self.container)
            .field(
                "parsed_count",
                &self.parsed.iter().filter(|c| c.get().is_some()).count(),
            )
            .field("total_chunks", &self.container.chunks.len())
            .finish()
    }
}

impl<'a> Shader<'a> {
    /// Wrap a [`DxbcContainer`]. No chunks are parsed until accessed.
    #[must_use]
    pub fn from_container(container: DxbcContainer<'a>) -> Self {
        let parsed = (0..container.chunks.len())
            .map(|_| OnceCell::new())
            .collect();
        Self { container, parsed }
    }

    /// Parse and return the chunk at `index`, caching the result.
    fn chunk_at(&self, index: usize) -> &ChunkData<'a> {
        self.parsed[index].get_or_init(|| self.container.chunks[index].parse())
    }

    /// Find the first chunk whose fourcc matches, parsing it on demand.
    fn find_by_fourcc(&self, fourccs: &[&[u8; 4]]) -> Option<&ChunkData<'a>> {
        for (i, raw) in self.container.chunks.iter().enumerate() {
            if fourccs.iter().any(|f| raw.fourcc == **f) {
                return Some(self.chunk_at(i));
            }
        }
        None
    }

    /// Byte offset of this container in the source file.
    #[must_use]
    pub fn offset(&self) -> usize {
        self.container.offset_in_file
    }

    /// Total size of the DXBC container in bytes.
    #[must_use]
    pub fn size(&self) -> u32 {
        self.container.total_size
    }

    /// The Shader Model 4 or 5 bytecode of the `SHEX` or `SHDR` chunk, when
    /// its version token names a profile.
    #[must_use]
    pub fn code(&self) -> Option<ShaderBytecode<'a>> {
        match self.find_by_fourcc(&[b"SHEX", b"SHDR"])? {
            ChunkData::Shader(code) => Some(*code),
            _ => None,
        }
    }

    /// Resource definitions (constant buffers, bindings, creator string).
    #[must_use]
    pub fn resource_def(&self) -> Option<&crate::chunks::rdef::ResourceDef<'a>> {
        match self.find_by_fourcc(&[b"RDEF"])? {
            ChunkData::Rdef(rd) => Some(rd),
            _ => None,
        }
    }

    /// Input signature elements.
    #[must_use]
    pub fn input_signature(&self) -> Option<&crate::chunks::signature::Signature<'a>> {
        match self.find_by_fourcc(&[b"ISGN", b"ISG1"])? {
            ChunkData::InputSignature(s) => Some(s),
            _ => None,
        }
    }

    /// Output signature elements.
    #[must_use]
    pub fn output_signature(&self) -> Option<&crate::chunks::signature::Signature<'a>> {
        match self.find_by_fourcc(&[b"OSGN", b"OSG1", b"OSG5"])? {
            ChunkData::OutputSignature(s) => Some(s),
            _ => None,
        }
    }

    /// Patch constant signature elements (hull/domain shaders).
    #[must_use]
    pub fn patch_constant_signature(&self) -> Option<&crate::chunks::signature::Signature<'a>> {
        match self.find_by_fourcc(&[b"PCSG", b"PSG1"])? {
            ChunkData::PatchConstantSignature(s) => Some(s),
            _ => None,
        }
    }

    /// Shader statistics (instruction counts, register usage, etc.).
    #[must_use]
    pub fn stats(&self) -> Option<&crate::chunks::stat::ShaderStats> {
        match self.find_by_fourcc(&[b"STAT"])? {
            ChunkData::Stats(s) => Some(s),
            _ => None,
        }
    }

    /// DXIL shader hash (HASH chunk).
    #[must_use]
    pub fn hash(&self) -> Option<&crate::chunks::hash::ShaderHash> {
        match self.find_by_fourcc(&[b"HASH"])? {
            ChunkData::Hash(h) => Some(h),
            _ => None,
        }
    }

    /// D3D12 root signature (RTS0 chunk).
    #[must_use]
    pub fn root_signature(&self) -> Option<&crate::chunks::rts0::RootSignature> {
        match self.find_by_fourcc(&[b"RTS0"])? {
            ChunkData::RootSignature(rs) => Some(rs),
            _ => None,
        }
    }

    /// Shader feature info flags (SFI0 chunk).
    #[must_use]
    pub fn feature_info(&self) -> Option<&crate::chunks::sfi0::ShaderFeatureInfo> {
        match self.find_by_fourcc(&[b"SFI0"])? {
            ChunkData::FeatureInfo(fi) => Some(fi),
            _ => None,
        }
    }

    /// Debug name (ILDN chunk).
    #[must_use]
    pub fn debug_name(&self) -> Option<&crate::chunks::ildn::DebugName<'_>> {
        match self.find_by_fourcc(&[b"ILDN"])? {
            ChunkData::DebugName(dn) => Some(dn),
            _ => None,
        }
    }

    /// DXIL bytecode (SM6.0+, DXIL chunk).
    #[must_use]
    pub fn dxil(&self) -> Option<&crate::chunks::dxil::DxilData<'_>> {
        match self.find_by_fourcc(&[b"DXIL"])? {
            ChunkData::Dxil(d) => Some(d),
            _ => None,
        }
    }

    /// Access to the underlying [`DxbcContainer`] for advanced use.
    #[must_use]
    pub fn container(&self) -> &DxbcContainer<'a> {
        &self.container
    }

    /// Iterate over all parsed chunks, parsing any that haven't been yet.
    pub fn chunks(&self) -> impl Iterator<Item = &ChunkData<'a>> {
        (0..self.container.chunks.len()).map(move |i| self.chunk_at(i))
    }

    /// Formats the metadata of the container as commented disassembly text.
    ///
    /// `code` writes the shader bytecode at its place between the metadata
    /// blocks, for example as an instruction listing. [`Shader`]'s
    /// [`Display`](fmt::Display) writes the metadata only.
    pub fn describe<F>(&self, code: F) -> Description<'_, 'a, F>
    where
        F: Fn(&ShaderBytecode<'a>, &mut fmt::Formatter<'_>) -> fmt::Result,
    {
        Description { shader: self, code }
    }
}

/// Parse all DXBC shaders found in a raw byte buffer.
///
/// Scans for DXBC container headers and parses each one into a
/// [`Shader`]. Returns an empty `Vec` if no containers are found.
///
/// # Example
///
/// ```rust,ignore
/// let data = std::fs::read("shader.bin").unwrap();
/// for shader in dxbc::parse(&data) {
///     print!("{shader}");
/// }
/// ```
#[must_use]
pub fn parse(data: &[u8]) -> Vec<Shader<'_>> {
    crate::scan_dxbc(data)
        .into_iter()
        .map(Shader::from_container)
        .collect()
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
        if let Some(rs) = shader.root_signature() {
            write!(f, "{rs}")?;
        }

        if let Some(rd) = shader.resource_def() {
            fmt_resource_def(f, rd)?;
        }

        if let Some(sig) = shader.input_signature() {
            fmt_signature(f, "Input Signature", &sig.elements)?;
        }
        if let Some(sig) = shader.output_signature() {
            fmt_signature(f, "Output Signature", &sig.elements)?;
        }
        if let Some(sig) = shader.patch_constant_signature() {
            fmt_signature(f, "Patch Constant Signature", &sig.elements)?;
        }

        if let Some(dn) = shader.debug_name() {
            write!(f, "{dn}")?;
        }
        if let Some(fi) = shader.feature_info() {
            write!(f, "{fi}")?;
            writeln!(f, "//")?;
        }
        if let Some(h) = shader.hash() {
            write!(f, "{h}")?;
            writeln!(f, "//")?;
        }
        if let Some(code) = shader.code() {
            (self.code)(&code, f)?;
        }
        if let Some(stats) = shader.stats() {
            write!(f, "{stats}")?;
        }
        if let Some(d) = shader.dxil() {
            write!(f, "{d}")?;
        }

        // Remaining chunks: validation/runtime/source/debug/private/library metadata.
        for chunk in shader.chunks() {
            match chunk {
                ChunkData::PipelineStateValidation(p) => write!(f, "{p}")?,
                ChunkData::RuntimeData(r) => write!(f, "{r}")?,
                ChunkData::DebugData(dd) => write!(f, "{dd}")?,
                ChunkData::SourceInfo(si) => write!(f, "{si}")?,
                ChunkData::ShaderPdbInfo(pi) => write!(f, "{pi}")?,
                ChunkData::PrivateData(pd) => write!(f, "{pd}")?,
                ChunkData::LibraryHeader(lh) => write!(f, "{lh}")?,
                ChunkData::LibraryFunction(lf) => write!(f, "{lf}")?,
                ChunkData::LibraryFunctionSignatures(ls) => write!(f, "{ls}")?,
                ChunkData::DxilReflection(d) => write!(f, "{d}")?,
                ChunkData::CompilerVersion(v) => write!(f, "{v}")?,
                _ => {}
            }
        }

        Ok(())
    }
}

/// Format resource definitions as commented disassembly text.
pub(crate) fn fmt_resource_def(
    f: &mut fmt::Formatter<'_>,
    rd: &crate::chunks::rdef::ResourceDef<'_>,
) -> fmt::Result {
    if !rd.creator.is_empty() {
        writeln!(f, "// Compiled with: {}", rd.creator)?;
    }
    if !rd.bindings.is_empty() {
        let nw = rd
            .bindings
            .iter()
            .map(|b| b.name.len())
            .max()
            .unwrap_or(4)
            .max(4);
        writeln!(f, "//")?;
        writeln!(f, "// Resource Bindings:")?;
        writeln!(
            f,
            "// {:<nw$} {:<12} {:<8} {:<4} {:<5} Flags",
            "Name", "Type", "Dim", "Slot", "Count"
        )?;
        writeln!(
            f,
            "// {:-<nw$} {:-<12} {:-<8} {:-<4} {:-<5} -----",
            "", "", "", "", ""
        )?;
        for b in &rd.bindings {
            write!(f, "// {:<nw$} ", b.name)?;
            b.fmt_columns(f)?;
            writeln!(f)?;
        }
    }
    for cb in &rd.constant_buffers {
        let nw = cb
            .variables
            .iter()
            .map(|v| v.name.len())
            .max()
            .unwrap_or(4)
            .max(4);
        writeln!(f, "//")?;
        writeln!(f, "// cbuffer {} ({} bytes)", cb.name, cb.size)?;
        writeln!(f, "//   {:<nw$} {:<6}  Size", "Name", "Offset")?;
        writeln!(f, "//   {:-<nw$} {:-<6}  ----", "", "")?;
        for v in &cb.variables {
            writeln!(f, "//   {:<nw$} {:<6}  {}", v.name, v.offset, v.size)?;
        }
    }
    writeln!(f, "//")?;
    Ok(())
}

/// Format a signature block as commented disassembly text.
pub(crate) fn fmt_signature(
    f: &mut fmt::Formatter<'_>,
    header: &str,
    elements: &[crate::chunks::signature::SignatureElement<'_>],
) -> fmt::Result {
    if elements.is_empty() {
        return Ok(());
    }
    let nw = elements
        .iter()
        .map(crate::chunks::signature::SignatureElement::name_with_index_len)
        .max()
        .unwrap_or(4)
        .max(4);
    writeln!(f, "// {header}:")?;
    for e in elements {
        write!(f, "//   ")?;
        // Pad the name+index to nw columns, then columns.
        let name_len = e.name_with_index_len();
        e.fmt_name_with_index(f)?;
        for _ in name_len..nw {
            f.write_str(" ")?;
        }
        write!(f, " ")?;
        e.fmt_columns(f)?;
        writeln!(f)?;
    }
    writeln!(f, "//")?;
    Ok(())
}
