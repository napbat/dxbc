//! The fixed-size records of the native code.
//!
//! Each `#[repr(C)]` type states the layout of one record: the offset and
//! the width of each field. The crate does not read a record through these
//! types. It takes the bytes of a whole record once, and reads each field at
//! its `offset_of!` position with the readers of `crate::util`, which a
//! compile-time assertion keeps inside the record.

use core::mem::offset_of;

use super::{NativeError, NativePart};
use crate::util::{le_u32, le_u64, tag};

/// The layout of the header of an `XDAT` table, at offset `0x18` of a
/// `DXIL` chunk.
#[repr(C)]
pub(super) struct XdatHeaderLayout {
    magic: [u8; 4],
    count: u32,
    entries_at: u32,
}

/// The layout of one entry of an `XDAT` table.
#[repr(C)]
pub(super) struct XdatRecordLayout {
    kind: u32,
    offset: u32,
    len: u32,
}

/// The layout of the header of an `XBCH` block. The zlib stream follows it.
#[repr(C)]
pub(super) struct XbchHeaderLayout {
    magic: [u8; 4],
    version: u32,
    compressed: u64,
    inflated: u64,
}

/// The layout of the header of an `FSSM` blob. The payload follows it.
#[repr(C)]
pub(super) struct FssmHeaderLayout {
    magic: [u8; 4],
    version: u32,
    payload_len: u64,
}

/// The layout of the part of the descriptor of a stage that public notes
/// explain. The descriptor does not align its 64-bit fields to its end, so
/// the layout is packed.
#[repr(C, packed)]
pub(super) struct StageDescriptorLayout {
    code_at: u64,
    code_len: u64,
    unknown_10: [u8; 4],
    flags: u32,
    unknown_18: [u8; 16],
    root_layout_at: u64,
    resource_usage_at: u64,
    root_layout_count: u32,
    resource_usage_count: u32,
    unknown_40: [u8; 12],
    lds_bytes: u32,
    registers: u32,
}

/// The length of the `XDAT` header.
pub(super) const XDAT_HEADER_LEN: usize = size_of::<XdatHeaderLayout>();
/// The length of one `XDAT` entry.
pub(super) const XDAT_RECORD_LEN: usize = size_of::<XdatRecordLayout>();
/// The length of the `XBCH` header.
pub(super) const XBCH_HEADER_LEN: usize = size_of::<XbchHeaderLayout>();
/// The length of the `FSSM` header.
pub(super) const FSSM_HEADER_LEN: usize = size_of::<FssmHeaderLayout>();
/// The length of the explained part of a stage descriptor.
pub(super) const STAGE_DESCRIPTOR_LEN: usize = size_of::<StageDescriptorLayout>();

// Anchors from the public notes that the layouts must keep.
const _: () = {
    assert!(XDAT_HEADER_LEN == 12);
    assert!(XDAT_RECORD_LEN == 12);
    assert!(XBCH_HEADER_LEN == 0x18);
    assert!(FSSM_HEADER_LEN == 0x10);
    assert!(STAGE_DESCRIPTOR_LEN == 0x54);
    assert!(offset_of!(StageDescriptorLayout, flags) == 0x14);
    assert!(offset_of!(StageDescriptorLayout, root_layout_at) == 0x28);
    assert!(offset_of!(StageDescriptorLayout, root_layout_count) == 0x38);
    assert!(offset_of!(StageDescriptorLayout, lds_bytes) == 0x4C);
    assert!(offset_of!(StageDescriptorLayout, registers) == 0x50);
};

/// Return the `N` bytes at `offset` of `bytes`, or the bounds error of `part`.
fn record<const N: usize>(
    bytes: &[u8],
    offset: usize,
    part: NativePart,
) -> Result<&[u8; N], NativeError> {
    bytes
        .get(offset..)
        .and_then(<[u8]>::first_chunk::<N>)
        .ok_or(NativeError::Bounds {
            part,
            offset: offset as u64,
            len: N as u64,
            available: bytes.len(),
        })
}

/// Read `$field` of `$layout` from `$raw` with `$read`.
macro_rules! field {
    ($read:ident, $raw:expr, $layout:ident, $len:expr, $field:ident) => {
        $read::<{ $len }, { offset_of!($layout, $field) }>($raw)
    };
}

/// The header of an `XDAT` table, after its magic number, which the caller
/// checks to tell a native `DXIL` chunk from a PC one.
#[derive(Debug, Clone, Copy)]
pub(super) struct XdatHeader {
    pub(super) count: u32,
    pub(super) entries_at: u32,
}

impl XdatHeader {
    pub(super) fn read(bytes: &[u8], at: usize, part: NativePart) -> Result<Self, NativeError> {
        let raw = record::<XDAT_HEADER_LEN>(bytes, at, part)?;
        Ok(Self {
            count: field!(le_u32, raw, XdatHeaderLayout, XDAT_HEADER_LEN, count),
            entries_at: field!(le_u32, raw, XdatHeaderLayout, XDAT_HEADER_LEN, entries_at),
        })
    }
}

/// One entry of an `XDAT` table.
#[derive(Debug, Clone, Copy)]
pub(super) struct XdatRecord {
    pub(super) kind: u32,
    pub(super) offset: u32,
    pub(super) len: u32,
}

impl XdatRecord {
    pub(super) fn read(bytes: &[u8], at: usize, part: NativePart) -> Result<Self, NativeError> {
        let raw = record::<XDAT_RECORD_LEN>(bytes, at, part)?;
        Ok(Self {
            kind: field!(le_u32, raw, XdatRecordLayout, XDAT_RECORD_LEN, kind),
            offset: field!(le_u32, raw, XdatRecordLayout, XDAT_RECORD_LEN, offset),
            len: field!(le_u32, raw, XdatRecordLayout, XDAT_RECORD_LEN, len),
        })
    }
}

/// The header of an `XBCH` block.
#[derive(Debug, Clone, Copy)]
pub(super) struct XbchHeader {
    pub(super) magic: [u8; 4],
    pub(super) version: u32,
    pub(super) compressed: u64,
    pub(super) inflated: u64,
}

impl XbchHeader {
    pub(super) fn read(bytes: &[u8], part: NativePart) -> Result<Self, NativeError> {
        let raw = record::<XBCH_HEADER_LEN>(bytes, 0, part)?;
        Ok(Self {
            magic: field!(tag, raw, XbchHeaderLayout, XBCH_HEADER_LEN, magic),
            version: field!(le_u32, raw, XbchHeaderLayout, XBCH_HEADER_LEN, version),
            compressed: field!(le_u64, raw, XbchHeaderLayout, XBCH_HEADER_LEN, compressed),
            inflated: field!(le_u64, raw, XbchHeaderLayout, XBCH_HEADER_LEN, inflated),
        })
    }
}

/// The header of an `FSSM` blob.
#[derive(Debug, Clone, Copy)]
pub(super) struct FssmHeader {
    pub(super) magic: [u8; 4],
    pub(super) version: u32,
    pub(super) payload_len: u64,
}

impl FssmHeader {
    pub(super) fn read(bytes: &[u8], part: NativePart) -> Result<Self, NativeError> {
        let raw = record::<FSSM_HEADER_LEN>(bytes, 0, part)?;
        Ok(Self {
            magic: field!(tag, raw, FssmHeaderLayout, FSSM_HEADER_LEN, magic),
            version: field!(le_u32, raw, FssmHeaderLayout, FSSM_HEADER_LEN, version),
            payload_len: field!(le_u64, raw, FssmHeaderLayout, FSSM_HEADER_LEN, payload_len),
        })
    }
}

/// The explained part of the descriptor of a stage. Each offset counts from
/// the start of the payload.
#[derive(Debug, Clone, Copy)]
pub(super) struct StageDescriptor {
    pub(super) code_at: u64,
    pub(super) code_len: u64,
    pub(super) flags: u32,
    pub(super) root_layout_at: u64,
    pub(super) resource_usage_at: u64,
    pub(super) root_layout_count: u32,
    pub(super) resource_usage_count: u32,
    pub(super) lds_bytes: u32,
    pub(super) registers: u32,
}

impl StageDescriptor {
    pub(super) fn read(bytes: &[u8], at: usize, part: NativePart) -> Result<Self, NativeError> {
        let raw = record::<STAGE_DESCRIPTOR_LEN>(bytes, at, part)?;
        Ok(Self {
            code_at: field!(
                le_u64,
                raw,
                StageDescriptorLayout,
                STAGE_DESCRIPTOR_LEN,
                code_at
            ),
            code_len: field!(
                le_u64,
                raw,
                StageDescriptorLayout,
                STAGE_DESCRIPTOR_LEN,
                code_len
            ),
            flags: field!(
                le_u32,
                raw,
                StageDescriptorLayout,
                STAGE_DESCRIPTOR_LEN,
                flags
            ),
            root_layout_at: field!(
                le_u64,
                raw,
                StageDescriptorLayout,
                STAGE_DESCRIPTOR_LEN,
                root_layout_at
            ),
            resource_usage_at: field!(
                le_u64,
                raw,
                StageDescriptorLayout,
                STAGE_DESCRIPTOR_LEN,
                resource_usage_at
            ),
            root_layout_count: field!(
                le_u32,
                raw,
                StageDescriptorLayout,
                STAGE_DESCRIPTOR_LEN,
                root_layout_count
            ),
            resource_usage_count: field!(
                le_u32,
                raw,
                StageDescriptorLayout,
                STAGE_DESCRIPTOR_LEN,
                resource_usage_count
            ),
            lds_bytes: field!(
                le_u32,
                raw,
                StageDescriptorLayout,
                STAGE_DESCRIPTOR_LEN,
                lds_bytes
            ),
            registers: field!(
                le_u32,
                raw,
                StageDescriptorLayout,
                STAGE_DESCRIPTOR_LEN,
                registers
            ),
        })
    }
}

/// Read the little-endian `u64` at `offset` of `bytes`.
pub(super) fn read_u64(bytes: &[u8], offset: usize, part: NativePart) -> Result<u64, NativeError> {
    let raw = record::<8>(bytes, offset, part)?;
    Ok(u64::from_le_bytes(*raw))
}
