//! The `SRCI` chunk of a DXC program database: the names and the contents
//! of the source files, and the arguments of the compiler.
//!
//! The layout is `DxilSourceInfo` and its sections (`DxilSourceInfoSection`,
//! `DxilSourceInfo_Args`, `DxilSourceInfo_SourceNames`,
//! `DxilSourceInfo_SourceContents`) of DXC's `DxilContainer.h`. The crate
//! keeps zlib-compressed contents as their stored bytes and does not
//! decompress them.

mod parse;
#[cfg(test)]
mod tests;
mod write;

use alloc::borrow::Cow;
use alloc::vec::Vec;
use core::fmt;

use crate::chunks::Original;

/// The `FourCC` of the chunk.
const CHUNK: [u8; 4] = *b"SRCI";

/// The size in bytes of the header of `DxilSourceInfo`: aligned size, flags, section count.
const MAIN_HEADER_LEN: usize = 8;
/// The size in bytes of the header of `DxilSourceInfoSection`: aligned size, flags, type.
const SECTION_HEADER_LEN: usize = 8;
/// The size in bytes of the header of `DxilSourceInfo_Args`: flags, size, count.
const ARGS_HEADER_LEN: usize = 12;
/// The size in bytes of the header of `DxilSourceInfo_SourceNames`: flags, count, entries size.
const NAMES_HEADER_LEN: usize = 10;
/// The size in bytes of the header of `DxilSourceInfo_SourceNamesEntry`: aligned size, flags, name size, content size.
const NAME_ENTRY_HEADER_LEN: usize = 16;
/// The size in bytes of the header of `DxilSourceInfo_SourceContents`: aligned size, flags, compress type, entries size, uncompressed size, count.
const CONTENTS_HEADER_LEN: usize = 20;
/// The size in bytes of the header of `DxilSourceInfo_SourceContentsEntry`: aligned size, flags, content size.
const CONTENT_ENTRY_HEADER_LEN: usize = 12;

/// Published `DxilSourceInfoSectionType` values.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SectionKind {
    /// Compressed or uncompressed source-file contents.
    SourceContents,
    /// Source-file names and corresponding content sizes.
    SourceNames,
    /// Compiler argument name/value pairs.
    Arguments,
    /// Additive section type not known by this version of the crate.
    Unknown(u16),
}

impl SectionKind {
    /// Decode the raw section tag.
    #[must_use]
    pub const fn from_u16(value: u16) -> Self {
        match value {
            0 => Self::SourceContents,
            1 => Self::SourceNames,
            2 => Self::Arguments,
            value => Self::Unknown(value),
        }
    }

    /// Encode the raw section tag.
    #[must_use]
    pub const fn to_u16(self) -> u16 {
        match self {
            Self::SourceContents => 0,
            Self::SourceNames => 1,
            Self::Arguments => 2,
            Self::Unknown(value) => value,
        }
    }
}

/// Published `DxilSourceInfo_SourceContentsCompressType` values.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SourceCompression {
    /// Entry records are stored directly in the section.
    None,
    /// Entry records are stored as a zlib stream.
    Zlib,
}

impl SourceCompression {
    fn from_u16(value: u16) -> Option<Self> {
        match value {
            0 => Some(Self::None),
            1 => Some(Self::Zlib),
            _ => None,
        }
    }

    const fn to_u16(self) -> u16 {
        match self {
            Self::None => 0,
            Self::Zlib => 1,
        }
    }
}

/// One compiler option represented by two null-terminated strings.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SourceArgument<'a> {
    /// Option name without a leading `-` or `/`; empty for an input file.
    pub name: Cow<'a, str>,
    /// Option value; empty for a flag without an argument.
    pub value: Cow<'a, str>,
}

/// `DxilSourceInfo_Args` and its argument pairs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SourceArguments<'a> {
    /// Reserved flags. Conforming data stores zero.
    pub flags: u32,
    /// Ordered compiler argument pairs.
    pub arguments: Vec<SourceArgument<'a>>,
}

/// One `DxilSourceInfo_SourceNamesEntry`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SourceName<'a> {
    /// Reserved flags. Conforming data stores zero.
    pub flags: u32,
    /// UTF-8 source-file name, excluding the wire null terminator.
    pub name: Cow<'a, str>,
    /// Size of the corresponding source contents, including its null terminator.
    pub content_size_in_bytes: u32,
}

/// `DxilSourceInfo_SourceNames` and its entries.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SourceNames<'a> {
    /// Reserved flags. Conforming data stores zero.
    pub flags: u32,
    /// Ordered source-file descriptors.
    pub entries: Vec<SourceName<'a>>,
}

/// One uncompressed `DxilSourceInfo_SourceContentsEntry`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SourceContent<'a> {
    /// Reserved flags. Conforming data stores zero.
    pub flags: u32,
    /// UTF-8 source contents, excluding the wire null terminator.
    pub content: Cow<'a, str>,
}

/// Source-content entry storage.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SourceContentData<'a> {
    /// Parsed uncompressed content records.
    Uncompressed(Vec<SourceContent<'a>>),
    /// A zlib stream containing `count` records when decompressed.
    Zlib {
        /// Compressed entry bytes.
        data: Cow<'a, [u8]>,
        /// Number of uncompressed content records.
        count: u32,
        /// Size of the complete uncompressed entry stream.
        uncompressed_size_in_bytes: u32,
    },
}

/// `DxilSourceInfo_SourceContents` and its entry storage.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SourceContents<'a> {
    /// Header field retained verbatim. DXC currently emits zero and its reader
    /// does not use this field; the enclosing section owns the actual size.
    pub aligned_size_in_bytes: u32,
    /// Reserved flags. Conforming data stores zero.
    pub flags: u16,
    /// Parsed or compressed content records.
    pub data: SourceContentData<'a>,
}

/// Typed payload of one `DxilSection`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SectionData<'a> {
    /// Source-content section.
    SourceContents(SourceContents<'a>),
    /// Source-name section.
    SourceNames(SourceNames<'a>),
    /// Compiler-arguments section.
    Arguments(SourceArguments<'a>),
    /// Additive section whose payload is not yet published.
    Unknown {
        /// Raw section type.
        section_type: u16,
        /// Bytes after the section header, including any section-local padding.
        data: Cow<'a, [u8]>,
    },
}

impl SectionData<'_> {
    fn kind(&self) -> SectionKind {
        match self {
            Self::SourceContents(_) => SectionKind::SourceContents,
            Self::SourceNames(_) => SectionKind::SourceNames,
            Self::Arguments(_) => SectionKind::Arguments,
            Self::Unknown { section_type, .. } => SectionKind::Unknown(*section_type),
        }
    }
}

/// One source-info section and its reserved section flags.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Section<'a> {
    /// Reserved flags. Conforming data stores zero.
    pub flags: u16,
    /// Section payload.
    pub data: SectionData<'a>,
}

/// The source info of an `SRCI` chunk.
#[derive(Debug, Clone)]
pub struct SourceInfo<'a> {
    /// Reserved flags. Conforming data stores zero.
    pub flags: u16,
    /// Sequential source-info sections.
    pub sections: Vec<Section<'a>>,
    original: Option<Original<'a>>,
}

impl<'a> SourceInfo<'a> {
    /// Return the source info of `sections`, which writes in the canonical
    /// layout.
    #[must_use]
    pub fn new(flags: u16, sections: Vec<Section<'a>>) -> Self {
        Self {
            flags,
            sections,
            original: None,
        }
    }
}

impl fmt::Display for SourceInfo<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(
            f,
            "// Shader Source Info: {} section(s)",
            self.sections.len()
        )?;
        for (index, section) in self.sections.iter().enumerate() {
            match &section.data {
                SectionData::SourceNames(names) => {
                    writeln!(
                        f,
                        "//   [{index}] SourceNames: {} file(s)",
                        names.entries.len()
                    )?;
                }
                SectionData::SourceContents(contents) => match &contents.data {
                    SourceContentData::Uncompressed(entries) => {
                        writeln!(
                            f,
                            "//   [{index}] SourceContents: {} uncompressed file(s)",
                            entries.len()
                        )?;
                    }
                    SourceContentData::Zlib { data, count, .. } => {
                        writeln!(
                            f,
                            "//   [{index}] SourceContents: {count} zlib file(s), {} bytes",
                            data.len()
                        )?;
                    }
                },
                SectionData::Arguments(arguments) => {
                    writeln!(
                        f,
                        "//   [{index}] Arguments: {} pair(s)",
                        arguments.arguments.len()
                    )?;
                }
                SectionData::Unknown { section_type, data } => {
                    writeln!(
                        f,
                        "//   [{index}] Unknown(0x{section_type:04X}): {} bytes",
                        data.len()
                    )?;
                }
            }
        }
        Ok(())
    }
}
