//! The `RTS0` chunk: a Direct3D 12 root signature, the parameters and the
//! static samplers that the shader binds.
//!
//! The layout and the validation rules follow `D3D12_VERSIONED_ROOT_SIGNATURE_DESC`
//! and the root-signature serializer and validator of DXC
//! (`DxilRootSignatureSerializer.cpp`, `DxilRootSignatureValidator.cpp`).

mod display;
mod parse;
mod types;
mod write;

#[doc(inline)]
pub use types::{
    DescriptorRange, DescriptorRangeType, RootParameter, RootParameterType, RootSignature,
    RootSignatureVersion, ShaderVisibility, StaticSampler,
};

/// The `FourCC` of the chunk.
const CHUNK: [u8; 4] = *b"RTS0";

#[cfg(test)]
mod tests;
