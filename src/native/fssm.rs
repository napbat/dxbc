//! The `FSSM` blob of a native program: its stage slots and the descriptor
//! of each stage.
//!
//! The blob starts with the magic number, a `u32` version and the `u64`
//! length of its payload. Each offset in the payload counts from the start
//! of the payload, 16 bytes into the blob. The payload starts with a slot
//! for each stage. An empty slot holds `0xDEADBEEFDEADBEEF`. A full slot holds
//! the offset of the descriptor of the stage.

use alloc::vec::Vec;
use core::fmt;
use core::ops::Range;

use super::layout::{FSSM_HEADER_LEN, FssmHeader, STAGE_DESCRIPTOR_LEN, StageDescriptor, read_u64};
use super::{FSSM_MAGIC, NativeError, NativePart, bounds, magic};

/// The offset of the payload in an `FSSM` blob.
const PAYLOAD_AT: usize = FSSM_HEADER_LEN;

/// The value of an empty stage slot.
const EMPTY_SLOT: u64 = 0xDEAD_BEEF_DEAD_BEEF;

/// The kind of one stage of a native program, by the hardware stage that its
/// slot names.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum NativeStageKind {
    /// The local stage (LS), which feeds the hull stage.
    Local,
    /// The hull stage (HS).
    Hull,
    /// The export stage (ES), which feeds the geometry stage.
    Export,
    /// The geometry stage (GS).
    Geometry,
    /// The vertex stage (VS).
    Vertex,
    /// The pixel stage (PS).
    Pixel,
    /// The mesh stage.
    Mesh,
    /// The compute stage (CS).
    Compute,
}

impl NativeStageKind {
    /// The stages with the offset of their slot in the payload, in the order
    /// of the slots.
    const SLOTS: [(Self, usize); 8] = [
        (Self::Local, 0x08),
        (Self::Hull, 0x10),
        (Self::Export, 0x18),
        (Self::Geometry, 0x20),
        (Self::Vertex, 0x28),
        (Self::Pixel, 0x30),
        (Self::Mesh, 0x48),
        (Self::Compute, 0x60),
    ];

    /// Return the short name of the stage: `ls`, `hs`, `es`, `gs`, `vs`,
    /// `ps`, `ms` or `cs`.
    #[must_use]
    pub const fn short_name(self) -> &'static str {
        match self {
            Self::Local => "ls",
            Self::Hull => "hs",
            Self::Export => "es",
            Self::Geometry => "gs",
            Self::Vertex => "vs",
            Self::Pixel => "ps",
            Self::Mesh => "ms",
            Self::Compute => "cs",
        }
    }
}

impl fmt::Display for NativeStageKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.short_name())
    }
}

/// One stage of a native program: its descriptor and its machine code.
///
/// Each range counts in bytes from the start of the `FSSM` blob.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NativeStage {
    kind: NativeStageKind,
    descriptor: Range<usize>,
    code: Range<usize>,
    flags: u32,
    root_layout: (u64, u32),
    resource_usage: (u64, u32),
    lds_bytes: u32,
    registers: u32,
}

impl NativeStage {
    /// Return the hardware stage of the slot.
    #[must_use]
    pub const fn kind(&self) -> NativeStageKind {
        self.kind
    }

    /// Return the bytes of the part of the descriptor that a note explains.
    #[must_use]
    pub fn descriptor(&self) -> Range<usize> {
        self.descriptor.clone()
    }

    /// Return the bytes of the machine code of the stage.
    #[must_use]
    pub fn code(&self) -> Range<usize> {
        self.code.clone()
    }

    /// Return the flag word of the descriptor. Bit 5 selects wave32; the other
    /// bits are not explained.
    #[must_use]
    pub const fn flags(&self) -> u32 {
        self.flags
    }

    /// Return whether the code runs in waves of 32 lanes. Otherwise it runs
    /// in waves of 64 lanes.
    #[must_use]
    pub const fn wave32(&self) -> bool {
        self.flags & (1 << 5) != 0
    }

    /// Return the offset (from the start of the payload) and the count of
    /// the entries of the root-layout table, as the descriptor states them.
    #[must_use]
    pub const fn root_layout(&self) -> (u64, u32) {
        self.root_layout
    }

    /// Return the offset (from the start of the payload) and the count of
    /// the entries of the used-resource table, as the descriptor states them.
    /// The length of one entry is not confirmed.
    #[must_use]
    pub const fn resource_usage(&self) -> (u64, u32) {
        self.resource_usage
    }

    /// Return the bytes of local data share (LDS) that the stage uses.
    #[must_use]
    pub const fn lds_bytes(&self) -> u32 {
        self.lds_bytes
    }

    /// Return the register word of the descriptor. Bits 0 to 9 hold the
    /// vector register (VGPR) field and bits 20 to 27 the scalar register
    /// (SGPR) field; whether the fields count registers or granules is not
    /// confirmed.
    #[must_use]
    pub const fn registers(&self) -> u32 {
        self.registers
    }

    /// Return the vector register (VGPR) field of the register word.
    #[must_use]
    pub const fn vgpr_field(&self) -> u32 {
        self.registers & 0x3FF
    }

    /// Return the scalar register (SGPR) field of the register word.
    #[must_use]
    pub const fn sgpr_field(&self) -> u32 {
        (self.registers >> 20) & 0xFF
    }
}

/// Read the `FSSM` blob `blob` of the entry `entry`: its version and its
/// stages.
pub(super) fn parse(entry: usize, blob: &[u8]) -> Result<(u32, Vec<NativeStage>), NativeError> {
    let part = NativePart::Blob(entry);
    let header = FssmHeader::read(blob, part)?;
    magic(header.magic, FSSM_MAGIC, part)?;
    let payload_len = usize::try_from(header.payload_len).unwrap_or(usize::MAX);
    let payload = bounds(blob, PAYLOAD_AT, payload_len, part)?;
    let mut stages = Vec::new();
    for (kind, slot) in NativeStageKind::SLOTS {
        let at = read_u64(payload, slot, part)?;
        if at == EMPTY_SLOT || at == 0 {
            continue;
        }
        stages.push(stage(entry, kind, payload, at)?);
    }
    Ok((header.version, stages))
}

/// Read the descriptor at `at` of the payload `payload` and the code that it
/// names.
fn stage(
    entry: usize,
    kind: NativeStageKind,
    payload: &[u8],
    at: u64,
) -> Result<NativeStage, NativeError> {
    let part = NativePart::Stage(entry, kind);
    let at = usize::try_from(at).unwrap_or(usize::MAX);
    let descriptor = StageDescriptor::read(payload, at, part)?;
    let code_at = usize::try_from(descriptor.code_at).unwrap_or(usize::MAX);
    let code_len = usize::try_from(descriptor.code_len).unwrap_or(usize::MAX);
    bounds(payload, code_at, code_len, part)?;
    Ok(NativeStage {
        kind,
        descriptor: PAYLOAD_AT + at..PAYLOAD_AT + at + STAGE_DESCRIPTOR_LEN,
        code: PAYLOAD_AT + code_at..PAYLOAD_AT + code_at + code_len,
        flags: descriptor.flags,
        root_layout: (descriptor.root_layout_at, descriptor.root_layout_count),
        resource_usage: (
            descriptor.resource_usage_at,
            descriptor.resource_usage_count,
        ),
        lds_bytes: descriptor.lds_bytes,
        registers: descriptor.registers,
    })
}
