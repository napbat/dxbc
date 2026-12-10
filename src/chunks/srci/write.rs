//! The writer of an `SRCI` payload.

use alloc::vec::Vec;

use super::{
    CHUNK, CONTENT_ENTRY_HEADER_LEN, NAME_ENTRY_HEADER_LEN, Section, SectionData, SourceArguments,
    SourceCompression, SourceContent, SourceContentData, SourceContents, SourceInfo, SourceNames,
};
use crate::chunks::{WORD_LEN, no_null, pad_words, reserved, sized, wire_u16, wire_u32};
use crate::util::write_u32;
use crate::{ChunkWriteError, ChunkWriter};

impl ChunkWriter for SourceInfo<'_> {
    fn fourcc(&self) -> [u8; 4] {
        CHUNK
    }

    fn write_payload(&self) -> Result<Vec<u8>, ChunkWriteError> {
        let canonical = canonical(self)?;
        Ok(match &self.original {
            Some(original) => original.write(canonical),
            None => canonical,
        })
    }
}

fn write_arguments(arguments: &SourceArguments<'_>) -> Result<Vec<u8>, ChunkWriteError> {
    reserved(CHUNK, "arguments.flags", arguments.flags)?;
    let mut pairs = Vec::new();
    for argument in &arguments.arguments {
        no_null(CHUNK, "argument.name", argument.name.as_bytes())?;
        no_null(CHUNK, "argument.value", argument.value.as_bytes())?;
        pairs.extend_from_slice(argument.name.as_bytes());
        pairs.push(0);
        pairs.extend_from_slice(argument.value.as_bytes());
        pairs.push(0);
    }

    let mut output = Vec::new();
    write_u32(&mut output, arguments.flags);
    write_u32(&mut output, wire_u32(CHUNK, "arguments", pairs.len())?);
    write_u32(
        &mut output,
        wire_u32(CHUNK, "arguments", arguments.arguments.len())?,
    );
    output.extend_from_slice(&pairs);
    pad_words(&mut output, 0);
    Ok(output)
}

/// Returns the size of a string of `length` bytes with its null byte, and
/// the size of its entry with a header of `header` bytes, aligned to a word.
fn entry_sizes(
    field: &'static str,
    header: usize,
    length: usize,
) -> Result<(u32, u32), ChunkWriteError> {
    let string = sized(CHUNK, field, length.checked_add(1))?;
    let entry = sized(
        CHUNK,
        field,
        header
            .checked_add(string)
            .and_then(|size| size.checked_next_multiple_of(WORD_LEN)),
    )?;
    Ok((
        wire_u32(CHUNK, field, string)?,
        wire_u32(CHUNK, field, entry)?,
    ))
}

fn write_names(names: &SourceNames<'_>) -> Result<Vec<u8>, ChunkWriteError> {
    reserved(CHUNK, "names.flags", names.flags)?;
    let mut entries = Vec::new();
    for entry in &names.entries {
        reserved(CHUNK, "name.flags", entry.flags)?;
        no_null(CHUNK, "name.name", entry.name.as_bytes())?;
        let (name_size, aligned_size) =
            entry_sizes("name.name", NAME_ENTRY_HEADER_LEN, entry.name.len())?;
        write_u32(&mut entries, aligned_size);
        write_u32(&mut entries, entry.flags);
        write_u32(&mut entries, name_size);
        write_u32(&mut entries, entry.content_size_in_bytes);
        entries.extend_from_slice(entry.name.as_bytes());
        entries.push(0);
        pad_words(&mut entries, 0);
    }

    let mut output = Vec::new();
    write_u32(&mut output, names.flags);
    write_u32(&mut output, wire_u32(CHUNK, "names", names.entries.len())?);
    output.extend_from_slice(&wire_u16(CHUNK, "names", entries.len())?.to_le_bytes());
    output.extend_from_slice(&entries);
    pad_words(&mut output, 0);
    Ok(output)
}

fn write_content_entries(entries: &[SourceContent<'_>]) -> Result<Vec<u8>, ChunkWriteError> {
    let mut output = Vec::new();
    for entry in entries {
        reserved(CHUNK, "content.flags", entry.flags)?;
        no_null(CHUNK, "content.content", entry.content.as_bytes())?;
        let (content_size, aligned_size) = entry_sizes(
            "content.content",
            CONTENT_ENTRY_HEADER_LEN,
            entry.content.len(),
        )?;
        write_u32(&mut output, aligned_size);
        write_u32(&mut output, entry.flags);
        write_u32(&mut output, content_size);
        output.extend_from_slice(entry.content.as_bytes());
        output.push(0);
        pad_words(&mut output, 0);
    }
    Ok(output)
}

fn write_contents(contents: &SourceContents<'_>) -> Result<Vec<u8>, ChunkWriteError> {
    reserved(CHUNK, "contents.flags", contents.flags)?;
    let (compression, entries, count, uncompressed_size) = match &contents.data {
        SourceContentData::Uncompressed(entries) => {
            let data = write_content_entries(entries)?;
            let size = wire_u32(CHUNK, "contents", data.len())?;
            (
                SourceCompression::None,
                data,
                wire_u32(CHUNK, "contents", entries.len())?,
                size,
            )
        }
        SourceContentData::Zlib {
            data,
            count,
            uncompressed_size_in_bytes,
        } => (
            SourceCompression::Zlib,
            data.to_vec(),
            *count,
            *uncompressed_size_in_bytes,
        ),
    };

    let mut output = Vec::new();
    write_u32(&mut output, contents.aligned_size_in_bytes);
    output.extend_from_slice(&contents.flags.to_le_bytes());
    output.extend_from_slice(&compression.to_u16().to_le_bytes());
    write_u32(&mut output, wire_u32(CHUNK, "contents", entries.len())?);
    write_u32(&mut output, uncompressed_size);
    write_u32(&mut output, count);
    output.extend_from_slice(&entries);
    pad_words(&mut output, 0);
    Ok(output)
}

/// Append the section `section` to `output`, which ends on a word.
fn write_section(section: &Section<'_>, output: &mut Vec<u8>) -> Result<(), ChunkWriteError> {
    reserved(CHUNK, "section.flags", section.flags)?;
    let start = output.len();
    write_u32(output, 0);
    output.extend_from_slice(&section.flags.to_le_bytes());
    output.extend_from_slice(&section.data.kind().to_u16().to_le_bytes());
    let body = match &section.data {
        SectionData::SourceContents(contents) => write_contents(contents)?,
        SectionData::SourceNames(names) => write_names(names)?,
        SectionData::Arguments(arguments) => write_arguments(arguments)?,
        SectionData::Unknown { data, .. } => data.to_vec(),
    };
    output.extend_from_slice(&body);
    pad_words(output, 0);
    let size = wire_u32(CHUNK, "section", output.len() - start)?;
    output[start..start + WORD_LEN].copy_from_slice(&size.to_le_bytes());
    Ok(())
}

/// Serialize an `SRCI` payload: the header, then each section.
pub(super) fn canonical(source_info: &SourceInfo<'_>) -> Result<Vec<u8>, ChunkWriteError> {
    reserved(CHUNK, "flags", source_info.flags)?;
    let mut output = Vec::new();
    write_u32(&mut output, 0);
    output.extend_from_slice(&source_info.flags.to_le_bytes());
    output
        .extend_from_slice(&wire_u16(CHUNK, "sections", source_info.sections.len())?.to_le_bytes());
    for section in &source_info.sections {
        write_section(section, &mut output)?;
    }
    let size = wire_u32(CHUNK, "payload", output.len())?;
    output[..WORD_LEN].copy_from_slice(&size.to_le_bytes());
    Ok(output)
}
