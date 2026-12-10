//! The `PSV0` chunk: the pipeline state validation data of a Shader Model 6
//! program, which the Direct3D 12 runtime checks a pipeline state against.
//!
//! The layout is the one of DXC's `DxilPipelineStateValidation.h`: the size
//! of the runtime info, the runtime info, the resource bindings, then from
//! version 1 on the string table, the semantic index table, the signature
//! elements, and the `ViewID` and dependency tables. The size of the runtime
//! info states its version:
//!
//! - version 0: 24 bytes, without signature data;
//! - version 1: 36 bytes, with the signature data;
//! - version 2: 48 bytes, with the thread counts, and resource bindings of
//!   24 bytes;
//! - version 3: 52 bytes, with the name of the entry function;
//! - version 4: 56 bytes, with the size of the group shared memory.

mod parse;
mod types;
mod write;

#[cfg(test)]
mod tests;

use core::fmt;

#[doc(inline)]
pub use types::{
    PipelineStateValidation, ResourceBinding, RuntimeInfo1, RuntimeInfo2, ShaderKind,
    ShaderStageInfo, SignatureElement, StageInfo1,
};

/// The `FourCC` of the chunk.
const CHUNK: [u8; 4] = *b"PSV0";

impl fmt::Display for PipelineStateValidation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let ver = match self.info_size {
            24..=35 => "v0+",
            36..=47 => "v1+",
            48..=51 => "v2+",
            52..=55 => "v3+",
            56.. => "v4+",
            _ => "invalid",
        };
        let kind_name = if let Some(ri1) = &self.runtime_info_1 {
            ShaderKind::from_u8(ri1.shader_stage).name()
        } else {
            match &self.stage_info {
                ShaderStageInfo::Vertex { .. } => "VS",
                ShaderStageInfo::Pixel { .. } => "PS",
                ShaderStageInfo::Geometry { .. } => "GS",
                ShaderStageInfo::Hull { .. } => "HS",
                ShaderStageInfo::Domain { .. } => "DS",
                ShaderStageInfo::Compute { .. } => "CS",
                ShaderStageInfo::Mesh { .. } => "MS",
                ShaderStageInfo::Amplification { .. } => "AS",
                ShaderStageInfo::Other { .. } => "Unknown",
            }
        };
        writeln!(
            f,
            "// Pipeline State Validation ({ver}): shader={kind_name}, resources={}, sigs=({},{},{})",
            self.resources.len(),
            self.sig_input_elements.len(),
            self.sig_output_elements.len(),
            self.sig_patch_const_or_prim_elements.len(),
        )?;
        if self
            .runtime_info_1
            .as_ref()
            .is_some_and(|info| info.uses_view_id != 0)
        {
            writeln!(f, "//   uses ViewID")?;
        }
        Ok(())
    }
}
