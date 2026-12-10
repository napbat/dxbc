//! The `RDAT` chunk: the runtime data of a Shader Model 6 program, tables
//! of the resources, the functions and the subobjects that the runtime reads.
//!
//! The layout is the one of DXC's `DxilRuntimeReflection.h`: the header
//! `RuntimeDataHeader` (the version and the part count) and the offsets of
//! the parts, then each part as a `RuntimeDataPartHeader` (the type and the
//! size) and its data. A part of records starts with a
//! `RuntimeDataTableHeader` (the record count and the record stride). The
//! crate keeps each record as bytes.

mod parse;
mod types;
mod write;

use core::fmt;

#[doc(inline)]
pub use types::{Part, PartType, RuntimeData, RuntimeDataVersion};

/// The `FourCC` of the chunk.
const CHUNK: [u8; 4] = *b"RDAT";

/// The length in bytes of the header (`RuntimeDataHeader`): the version and
/// the part count. The part offsets follow it.
const HEADER_LEN: usize = 8;

/// The length in bytes of a part header (`RuntimeDataPartHeader`): the part
/// type and the part size.
const PART_HEADER_LEN: usize = 8;

/// The length in bytes of a record table header (`RuntimeDataTableHeader`):
/// the record count and the record stride.
const TABLE_HEADER_LEN: usize = 8;

impl fmt::Display for RuntimeData {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.version {
            RuntimeDataVersion::V1_0 => {
                writeln!(f, "// Runtime Data (v1.0): {} part(s)", self.parts.len())?;
            }
            RuntimeDataVersion::Newer(raw) => {
                writeln!(
                    f,
                    "// Runtime Data (0x{raw:08X}): {} part(s)",
                    self.parts.len()
                )?;
            }
        }
        for (i, part) in self.parts.iter().enumerate() {
            match part {
                Part::StringBuffer(buf) => {
                    writeln!(f, "//   [{i}] StringBuffer ({} bytes)", buf.len())?;
                }
                Part::IndexArrays(indices) => {
                    writeln!(f, "//   [{i}] IndexArrays ({} u32s)", indices.len())?;
                }
                Part::RawBytes(buf) => {
                    writeln!(f, "//   [{i}] RawBytes ({} bytes)", buf.len())?;
                }
                Part::RecordTable {
                    part_type,
                    record_stride,
                    records,
                } => {
                    let name = PartType::from_u32(*part_type).map_or("Unknown", PartType::name);
                    writeln!(
                        f,
                        "//   [{i}] {name} ({} records, stride {})",
                        records.len(),
                        record_stride,
                    )?;
                }
                Part::Unknown { part_type, data } => {
                    writeln!(
                        f,
                        "//   [{i}] Unknown(0x{part_type:08X}) ({} bytes)",
                        data.len()
                    )?;
                }
            }
        }
        Ok(())
    }
}
