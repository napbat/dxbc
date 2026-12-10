//! The parser of an `SRCI` payload.

use alloc::borrow::Cow;
use alloc::vec::Vec;

use super::write::canonical;
use super::{
    ARGS_HEADER_LEN, CHUNK, CONTENT_ENTRY_HEADER_LEN, CONTENTS_HEADER_LEN, MAIN_HEADER_LEN,
    NAME_ENTRY_HEADER_LEN, NAMES_HEADER_LEN, SECTION_HEADER_LEN, Section, SectionData, SectionKind,
    SourceArgument, SourceArguments, SourceCompression, SourceContent, SourceContentData,
    SourceContents, SourceInfo, SourceName, SourceNames,
};
use crate::ChunkParseError;
use crate::chunks::{Original, Reader, WORD_LEN};
use crate::util::widen;

/// Check that the record from `start` to `end`, whose content ends at
/// `used`, ends with the zero padding that aligns its size to a word.
fn check_padding(
    reader: &Reader<'_>,
    field: &'static str,
    start: usize,
    used: Option<usize>,
    end: usize,
) -> Result<(), ChunkParseError> {
    let used = used
        .filter(|&used| {
            used >= start && (used - start).checked_next_multiple_of(WORD_LEN) == Some(end - start)
        })
        .ok_or(reader.invalid(field, "the size does not fill the record"))?;
    reader.padding("padding", used, end - used)
}

/// Return the string of `len` bytes at `offset`, whose last byte is its null
/// terminator.
fn terminated_utf8<'a>(
    reader: &Reader<'a>,
    field: &'static str,
    offset: usize,
    len: usize,
) -> Result<&'a str, ChunkParseError> {
    let (&terminator, text) = reader
        .bytes(field, offset, len)?
        .split_last()
        .ok_or(reader.invalid(field, "the string is empty"))?;
    if terminator != 0 {
        return Err(reader.invalid(field, "the string has no null terminator"));
    }
    core::str::from_utf8(text).map_err(|_| reader.invalid(field, "the string is not UTF-8"))
}

fn parse_arguments<'a>(
    reader: &Reader<'a>,
    start: usize,
    end: usize,
) -> Result<SourceArguments<'a>, ChunkParseError> {
    reader.bytes("arguments header", start, ARGS_HEADER_LEN)?;
    let flags = reader.u32("arguments flags", start)?;
    reader.reserved("arguments flags", flags)?;
    let size = reader.size("arguments size in bytes", start + 4)?;
    let count = reader.size("argument count", start + 8)?;
    let pairs_start = start + ARGS_HEADER_LEN;
    check_padding(
        reader,
        "arguments size in bytes",
        start - SECTION_HEADER_LEN,
        pairs_start.checked_add(size),
        end,
    )?;
    // The strings of the pairs end inside the pairs.
    let pairs = Reader::new(CHUNK, reader.bytes("arguments", pairs_start, size)?);

    let mut position = 0;
    let mut arguments = Vec::new();
    for _ in 0..count {
        let name = pairs.c_str("argument name", position)?;
        position += name.len() + 1;
        let value = pairs.c_str("argument value", position)?;
        position += value.len() + 1;
        arguments.push(SourceArgument {
            name: Cow::Borrowed(name),
            value: Cow::Borrowed(value),
        });
    }
    if position != pairs.len() {
        return Err(reader.invalid(
            "arguments size in bytes",
            "the size is not the size of the argument pairs",
        ));
    }
    Ok(SourceArguments { flags, arguments })
}

fn parse_names<'a>(
    reader: &Reader<'a>,
    start: usize,
    end: usize,
) -> Result<SourceNames<'a>, ChunkParseError> {
    reader.bytes("names header", start, NAMES_HEADER_LEN)?;
    let flags = reader.u32("names flags", start)?;
    reader.reserved("names flags", flags)?;
    let count = reader.size("name count", start + 4)?;
    let entries_size = usize::from(reader.u16("names size in bytes", start + 8)?);
    let entries_start = start + NAMES_HEADER_LEN;
    let entries_end = entries_start + entries_size;
    check_padding(
        reader,
        "names size in bytes",
        start - SECTION_HEADER_LEN,
        Some(entries_end),
        end,
    )?;

    let mut position = entries_start;
    let mut entries = Vec::new();
    for _ in 0..count {
        if entries_end - position < NAME_ENTRY_HEADER_LEN {
            return Err(reader.invalid("name entry", "the entry reaches past the names"));
        }
        let aligned_size = reader.size("name entry aligned size", position)?;
        let entry_flags = reader.u32("name entry flags", position + 4)?;
        reader.reserved("name entry flags", entry_flags)?;
        let name_size = reader.size("name size in bytes", position + 8)?;
        let content_size_in_bytes = reader.u32("name content size in bytes", position + 12)?;
        if aligned_size > entries_end - position {
            return Err(reader.invalid("name entry", "the entry reaches past the names"));
        }
        let entry_end = position + aligned_size;
        check_padding(
            reader,
            "name entry aligned size",
            position,
            (position + NAME_ENTRY_HEADER_LEN).checked_add(name_size),
            entry_end,
        )?;
        let name = terminated_utf8(reader, "name", position + NAME_ENTRY_HEADER_LEN, name_size)?;
        entries.push(SourceName {
            flags: entry_flags,
            name: Cow::Borrowed(name),
            content_size_in_bytes,
        });
        position = entry_end;
    }
    if position != entries_end {
        return Err(reader.invalid(
            "names size in bytes",
            "the size is not the size of the entries",
        ));
    }
    Ok(SourceNames { flags, entries })
}

fn parse_content_entries<'a>(
    reader: &Reader<'a>,
    start: usize,
    end: usize,
    count: usize,
) -> Result<Vec<SourceContent<'a>>, ChunkParseError> {
    let mut position = start;
    let mut entries = Vec::new();
    for _ in 0..count {
        if end - position < CONTENT_ENTRY_HEADER_LEN {
            return Err(reader.invalid("content entry", "the entry reaches past the contents"));
        }
        let aligned_size = reader.size("content entry aligned size", position)?;
        let flags = reader.u32("content entry flags", position + 4)?;
        reader.reserved("content entry flags", flags)?;
        let content_size = reader.size("content size in bytes", position + 8)?;
        if aligned_size > end - position {
            return Err(reader.invalid("content entry", "the entry reaches past the contents"));
        }
        let entry_end = position + aligned_size;
        check_padding(
            reader,
            "content entry aligned size",
            position,
            (position + CONTENT_ENTRY_HEADER_LEN).checked_add(content_size),
            entry_end,
        )?;
        let content = terminated_utf8(
            reader,
            "content",
            position + CONTENT_ENTRY_HEADER_LEN,
            content_size,
        )?;
        entries.push(SourceContent {
            flags,
            content: Cow::Borrowed(content),
        });
        position = entry_end;
    }
    if position != end {
        return Err(reader.invalid(
            "contents size in bytes",
            "the size is not the size of the entries",
        ));
    }
    Ok(entries)
}

fn parse_contents<'a>(
    reader: &Reader<'a>,
    start: usize,
    end: usize,
) -> Result<SourceContents<'a>, ChunkParseError> {
    reader.bytes("contents header", start, CONTENTS_HEADER_LEN)?;
    let aligned_size_in_bytes = reader.u32("contents aligned size", start)?;
    let flags = reader.u16("contents flags", start + 4)?;
    reader.reserved("contents flags", flags)?;
    let compression = reader.u16("compress type", start + 6)?;
    let compression = SourceCompression::from_u16(compression)
        .ok_or(reader.unsupported("compress type", compression.into()))?;
    let entries_size = reader.size("contents size in bytes", start + 8)?;
    let uncompressed_size = reader.u32("contents uncompressed size in bytes", start + 12)?;
    let count = reader.u32("content count", start + 16)?;
    let entries_start = start + CONTENTS_HEADER_LEN;
    check_padding(
        reader,
        "contents size in bytes",
        start - SECTION_HEADER_LEN,
        entries_start.checked_add(entries_size),
        end,
    )?;
    let entries_end = entries_start + entries_size;
    let data = match compression {
        SourceCompression::None => {
            if usize::try_from(uncompressed_size).ok() != Some(entries_size) {
                return Err(reader.invalid(
                    "contents uncompressed size in bytes",
                    "uncompressed contents must have the stated size",
                ));
            }
            SourceContentData::Uncompressed(parse_content_entries(
                reader,
                entries_start,
                entries_end,
                widen(count),
            )?)
        }
        SourceCompression::Zlib => SourceContentData::Zlib {
            data: Cow::Borrowed(reader.bytes("contents", entries_start, entries_size)?),
            count,
            uncompressed_size_in_bytes: uncompressed_size,
        },
    };
    Ok(SourceContents {
        aligned_size_in_bytes,
        flags,
        data,
    })
}

impl<'a> Section<'a> {
    /// Parse the section from `start` to `end` of the payload.
    fn parse(reader: &Reader<'a>, start: usize, end: usize) -> Result<Self, ChunkParseError> {
        let flags = reader.u16("section flags", start + 4)?;
        reader.reserved("section flags", flags)?;
        let kind = SectionKind::from_u16(reader.u16("section type", start + 6)?);
        let body = start + SECTION_HEADER_LEN;
        let data = match kind {
            SectionKind::SourceContents => {
                SectionData::SourceContents(parse_contents(reader, body, end)?)
            }
            SectionKind::SourceNames => SectionData::SourceNames(parse_names(reader, body, end)?),
            SectionKind::Arguments => SectionData::Arguments(parse_arguments(reader, body, end)?),
            SectionKind::Unknown(section_type) => SectionData::Unknown {
                section_type,
                data: Cow::Borrowed(reader.bytes("section", body, end - body)?),
            },
        };
        Ok(Self { flags, data })
    }
}

impl<'a> SourceInfo<'a> {
    /// Parse an `SRCI` payload.
    ///
    /// # Errors
    ///
    /// Return a [`ChunkParseError`] when a record reaches past the payload or
    /// past its section, when a size does not match the records it states,
    /// when reserved flags or padding are not zero, when a string has no null
    /// terminator or is not UTF-8, or when the compression is not a published
    /// value.
    pub fn parse(data: &'a [u8]) -> Result<Self, ChunkParseError> {
        let reader = Reader::new(CHUNK, data);
        reader.bytes("header", 0, MAIN_HEADER_LEN)?;
        let aligned_size = reader.size("aligned size", 0)?;
        let flags = reader.u16("flags", 4)?;
        let section_count = usize::from(reader.u16("section count", 6)?);
        if aligned_size != data.len() || !aligned_size.is_multiple_of(WORD_LEN) {
            return Err(reader.invalid(
                "aligned size",
                "the size is not the aligned size of the payload",
            ));
        }
        reader.reserved("flags", flags)?;

        let mut position = MAIN_HEADER_LEN;
        let mut sections = Vec::new();
        for _ in 0..section_count {
            let size = reader.size("section size", position)?;
            if size < SECTION_HEADER_LEN || !size.is_multiple_of(WORD_LEN) {
                return Err(reader.invalid(
                    "section size",
                    "the size is not an aligned size that holds the section header",
                ));
            }
            reader.bytes("section", position, size)?;
            let end = position + size;
            sections.push(Section::parse(&reader, position, end)?);
            position = end;
        }
        if position != data.len() {
            return Err(reader.invalid("section count", "the sections do not fill the payload"));
        }

        let mut source_info = Self {
            flags,
            sections,
            original: None,
        };
        source_info.original = Some(Original::new(&reader, canonical(&source_info))?);
        Ok(source_info)
    }
}
