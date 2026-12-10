//! The parser of an `RTS0` payload.

use alloc::vec::Vec;

use super::CHUNK;
use super::types::{
    DescriptorRange, DescriptorRangeType, HEADER_LEN, PARAMETER_LEN, ROOT_DESCRIPTOR_VALID_FLAGS,
    ROOT_SIGNATURE_VALID_FLAGS, RootParameter, RootParameterType, RootSignature,
    RootSignatureVersion, ShaderVisibility, StaticSampler, valid_descriptor_flags,
    valid_static_sampler,
};
use super::write::canonical;
use crate::ChunkParseError;
use crate::chunks::{Original, Reader, WORD_LEN};

/// Return the offset of the field `field` at `offset`, which must be aligned
/// to a word.
fn read_offset(
    reader: &Reader<'_>,
    field: &'static str,
    offset: usize,
) -> Result<usize, ChunkParseError> {
    let value = reader.size(field, offset)?;
    if value.is_multiple_of(WORD_LEN) {
        Ok(value)
    } else {
        Err(reader.invalid(field, "the offset is not aligned to four bytes"))
    }
}

fn read_visibility(
    reader: &Reader<'_>,
    field: &'static str,
    offset: usize,
) -> Result<ShaderVisibility, ChunkParseError> {
    let value = reader.u32(field, offset)?;
    ShaderVisibility::from_u32(value).ok_or(reader.unsupported(field, value.into()))
}

/// The fields of the RTS0 header.
struct Header {
    version: RootSignatureVersion,
    parameter_count: usize,
    parameters_offset: usize,
    sampler_count: usize,
    samplers_offset: usize,
    flags: u32,
}

fn parse_header(reader: &Reader<'_>) -> Result<Header, ChunkParseError> {
    reader.bytes("header", 0, HEADER_LEN)?;
    if !reader.len().is_multiple_of(WORD_LEN) {
        return Err(reader.invalid("payload", "the size is not a multiple of four bytes"));
    }
    let version = reader.u32("version", 0)?;
    let version = RootSignatureVersion::from_u32(version)
        .ok_or(reader.unsupported("version", version.into()))?;
    let header = Header {
        version,
        parameter_count: reader.size("parameter count", 4)?,
        parameters_offset: read_offset(reader, "parameters offset", 8)?,
        sampler_count: reader.size("static sampler count", 12)?,
        samplers_offset: read_offset(reader, "static samplers offset", 16)?,
        flags: reader.u32("flags", 20)?,
    };
    if header.flags & !ROOT_SIGNATURE_VALID_FLAGS != 0 {
        return Err(reader.invalid("flags", "the root-signature flags are not valid"));
    }
    Ok(header)
}

fn parse_descriptor_ranges(
    reader: &Reader<'_>,
    version: RootSignatureVersion,
    payload_offset: usize,
) -> Result<Vec<DescriptorRange>, ChunkParseError> {
    let range_count = reader.size("range count", payload_offset)?;
    let ranges_offset = read_offset(reader, "ranges offset", payload_offset.saturating_add(4))?;
    let stride = version.range_stride();
    reader.records("descriptor ranges", ranges_offset, range_count, stride)?;
    let mut ranges = Vec::with_capacity(range_count);
    for index in 0..range_count {
        // The records fit in the payload, so the offset does not overflow.
        let base = ranges_offset + index * stride;
        let value = reader.u32("range type", base)?;
        let range_type = DescriptorRangeType::from_u32(value)
            .ok_or(reader.unsupported("range type", value.into()))?;
        let (flags, table_offset) = if version.has_descriptor_flags() {
            (reader.u32("range flags", base + 16)?, base + 20)
        } else {
            (0, base + 16)
        };
        if !valid_descriptor_flags(range_type, flags) {
            return Err(reader.invalid("range flags", "the flags are not valid for the range type"));
        }
        ranges.push(DescriptorRange {
            range_type,
            descriptor_count: reader.u32("descriptor count", base + 4)?,
            base_shader_register: reader.u32("base shader register", base + 8)?,
            register_space: reader.u32("register space", base + 12)?,
            flags,
            offset_in_descriptors_from_table_start: reader
                .u32("offset in descriptors from table start", table_offset)?,
        });
    }
    Ok(ranges)
}

fn parse_parameter_type(
    reader: &Reader<'_>,
    version: RootSignatureVersion,
    parameter_type: u32,
    payload_offset: usize,
) -> Result<RootParameterType, ChunkParseError> {
    let second = payload_offset.saturating_add(4);
    let third = payload_offset.saturating_add(8);
    Ok(match parameter_type {
        0 => RootParameterType::DescriptorTable {
            ranges: parse_descriptor_ranges(reader, version, payload_offset)?,
        },
        1 => RootParameterType::Constants32Bit {
            register: reader.u32("constants register", payload_offset)?,
            space: reader.u32("constants space", second)?,
            value_count: reader.u32("constants value count", third)?,
        },
        descriptor_type @ 2..=4 => {
            let register = reader.u32("descriptor register", payload_offset)?;
            let space = reader.u32("descriptor space", second)?;
            let flags = if version.has_descriptor_flags() {
                reader.u32("descriptor flags", third)?
            } else {
                0
            };
            if flags & !ROOT_DESCRIPTOR_VALID_FLAGS != 0 {
                return Err(reader.invalid(
                    "descriptor flags",
                    "the root-descriptor flags are not valid",
                ));
            }
            match descriptor_type {
                2 => RootParameterType::Cbv {
                    register,
                    space,
                    flags,
                },
                3 => RootParameterType::Srv {
                    register,
                    space,
                    flags,
                },
                _ => RootParameterType::Uav {
                    register,
                    space,
                    flags,
                },
            }
        }
        _ => return Err(reader.unsupported("parameter type", parameter_type.into())),
    })
}

fn parse_parameters(
    reader: &Reader<'_>,
    version: RootSignatureVersion,
    count: usize,
    offset: usize,
) -> Result<Vec<RootParameter>, ChunkParseError> {
    reader.records("parameters", offset, count, PARAMETER_LEN)?;
    let mut parameters = Vec::with_capacity(count);
    for index in 0..count {
        // The records fit in the payload, so the offset does not overflow.
        let base = offset + index * PARAMETER_LEN;
        let parameter_type = reader.u32("parameter type", base)?;
        let visibility = read_visibility(reader, "parameter visibility", base + 4)?;
        let payload_offset = read_offset(reader, "parameter payload offset", base + 8)?;
        parameters.push(RootParameter {
            param_type: parse_parameter_type(reader, version, parameter_type, payload_offset)?,
            visibility,
        });
    }
    Ok(parameters)
}

fn parse_static_samplers(
    reader: &Reader<'_>,
    version: RootSignatureVersion,
    count: usize,
    offset: usize,
) -> Result<Vec<StaticSampler>, ChunkParseError> {
    let stride = version.sampler_stride();
    reader.records("static samplers", offset, count, stride)?;
    let mut samplers = Vec::with_capacity(count);
    for index in 0..count {
        // The records fit in the payload, so the offset does not overflow.
        let base = offset + index * stride;
        let flags = if version.has_static_sampler_flags() {
            reader.u32("sampler flags", base + 52)?
        } else {
            0
        };
        let sampler = StaticSampler {
            filter: reader.u32("sampler filter", base)?,
            address_u: reader.u32("sampler address u", base + 4)?,
            address_v: reader.u32("sampler address v", base + 8)?,
            address_w: reader.u32("sampler address w", base + 12)?,
            mip_lod_bias: reader.f32("sampler mip lod bias", base + 16)?,
            max_anisotropy: reader.u32("sampler max anisotropy", base + 20)?,
            comparison_func: reader.u32("sampler comparison func", base + 24)?,
            border_color: reader.u32("sampler border color", base + 28)?,
            min_lod: reader.f32("sampler min lod", base + 32)?,
            max_lod: reader.f32("sampler max lod", base + 36)?,
            shader_register: reader.u32("sampler shader register", base + 40)?,
            register_space: reader.u32("sampler register space", base + 44)?,
            visibility: read_visibility(reader, "sampler visibility", base + 48)?,
            flags,
        };
        if !valid_static_sampler(&sampler) {
            return Err(reader.invalid("static sampler", "the static sampler is not valid"));
        }
        samplers.push(sampler);
    }
    Ok(samplers)
}

impl RootSignature {
    /// Parse an `RTS0` payload.
    ///
    /// # Errors
    ///
    /// Return a [`ChunkParseError`] when a record reaches past the payload,
    /// when the version, a parameter type, a range type or a visibility is
    /// not a published value, or when a field breaks a rule of DXC's
    /// root-signature validator.
    pub fn parse(data: &[u8]) -> Result<Self, ChunkParseError> {
        let reader = Reader::new(CHUNK, data);
        let header = parse_header(&reader)?;
        let parameters = parse_parameters(
            &reader,
            header.version,
            header.parameter_count,
            header.parameters_offset,
        )?;
        let static_samplers = parse_static_samplers(
            &reader,
            header.version,
            header.sampler_count,
            header.samplers_offset,
        )?;
        let mut root = Self {
            version: header.version,
            flags: header.flags,
            parameters,
            static_samplers,
            original: None,
        };
        root.original = Some(Original::new(&reader, canonical(&root))?.into_owned());
        Ok(root)
    }
}
