//! The text form of a root signature.

use core::fmt;

use super::types::{
    DescriptorRange, DescriptorRangeType, RootParameter, RootParameterType, RootSignature,
    ShaderVisibility, StaticSampler,
};

impl fmt::Display for ShaderVisibility {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::All => "ALL",
            Self::Vertex => "VS",
            Self::Hull => "HS",
            Self::Domain => "DS",
            Self::Geometry => "GS",
            Self::Pixel => "PS",
            Self::Amplification => "AS",
            Self::Mesh => "MS",
        })
    }
}

impl fmt::Display for DescriptorRangeType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Srv => "SRV",
            Self::Uav => "UAV",
            Self::Cbv => "CBV",
            Self::Sampler => "SAMPLER",
        })
    }
}

impl fmt::Display for DescriptorRange {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let count = if self.descriptor_count == u32::MAX {
            alloc::string::String::from("unbounded")
        } else {
            alloc::format!("{}", self.descriptor_count)
        };
        let offset = if self.offset_in_descriptors_from_table_start == u32::MAX {
            alloc::string::String::from("APPEND")
        } else {
            alloc::format!("{}", self.offset_in_descriptors_from_table_start)
        };
        write!(
            f,
            "{}({count}) {}{} space={} offset={offset} flags=0x{:X}",
            self.range_type,
            self.range_type.prefix(),
            self.base_shader_register,
            self.register_space,
            self.flags
        )
    }
}

impl fmt::Display for RootParameter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.param_type {
            RootParameterType::DescriptorTable { ranges } => {
                write!(f, "DescriptorTable vis={}", self.visibility)?;
                for range in ranges {
                    write!(f, "\n  {range}")?;
                }
                Ok(())
            }
            RootParameterType::Constants32Bit {
                register,
                space,
                value_count,
            } => write!(
                f,
                "32BitConstants vis={} b{register} space={space} num32BitValues={value_count}",
                self.visibility
            ),
            RootParameterType::Cbv {
                register,
                space,
                flags,
            } => write!(
                f,
                "CBV vis={} b{register} space={space} flags=0x{flags:X}",
                self.visibility
            ),
            RootParameterType::Srv {
                register,
                space,
                flags,
            } => write!(
                f,
                "SRV vis={} t{register} space={space} flags=0x{flags:X}",
                self.visibility
            ),
            RootParameterType::Uav {
                register,
                space,
                flags,
            } => write!(
                f,
                "UAV vis={} u{register} space={space} flags=0x{flags:X}",
                self.visibility
            ),
        }
    }
}

impl fmt::Display for StaticSampler {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "StaticSampler s{} space={} vis={} filter={} addr=({},{},{}) lod=[{},{}] flags=0x{:X}",
            self.shader_register,
            self.register_space,
            self.visibility,
            self.filter,
            self.address_u,
            self.address_v,
            self.address_w,
            self.min_lod,
            self.max_lod,
            self.flags
        )
    }
}

impl fmt::Display for RootSignature {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(
            f,
            "// Root Signature v{} — {} parameter(s), {} static sampler(s), flags=0x{:X}",
            self.version.label(),
            self.parameters.len(),
            self.static_samplers.len(),
            self.flags
        )?;
        for (index, parameter) in self.parameters.iter().enumerate() {
            writeln!(f, "//   [{index:2}] {parameter}")?;
        }
        for (index, sampler) in self.static_samplers.iter().enumerate() {
            writeln!(f, "//   StaticSampler[{index}] {sampler}")?;
        }
        Ok(())
    }
}
