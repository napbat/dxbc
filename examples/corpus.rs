//! Check each container of a set of files: the checksum, the parse and the
//! write of each chunk, and the write of the whole container.
//!
//! ```text
//! cargo run --release --example corpus -- [--extract DIR] PATH...
//! ```
//!
//! A path that names a directory stands for each file below it.
//!
//! Each container must carry the checksum of its bytes, each chunk must
//! parse and write back its own bytes, and the chunks with the header must
//! write the container again. The example prints each failure with its file,
//! offset and chunk, and the counts at the end; it exits with an error when
//! anything failed. With `--extract DIR`, it also writes each container to
//! `DIR/<file>.<offset>.dxbc`.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::{env, fs};

use dxbc::{ChunkData, Container, encode_with_header, scan};

/// The counts of one run.
#[derive(Default)]
struct Counts {
    files: usize,
    containers: usize,
    chunks: usize,
    failures: usize,
    /// The number of chunks of each code, and of them the opaque ones.
    codes: BTreeMap<[u8; 4], (usize, usize)>,
}

fn main() -> ExitCode {
    let mut args = env::args().skip(1);
    let mut extract = None;
    let mut files = Vec::new();
    while let Some(arg) = args.next() {
        if arg == "--extract" {
            extract = args.next().map(PathBuf::from);
        } else if let Err(error) = collect(PathBuf::from(&arg), &mut files) {
            eprintln!("{arg}: {error}");
            return ExitCode::FAILURE;
        }
    }
    if files.is_empty() {
        eprintln!("usage: corpus [--extract DIR] PATH...");
        return ExitCode::FAILURE;
    }
    if let Some(directory) = &extract
        && let Err(error) = fs::create_dir_all(directory)
    {
        eprintln!("{}: {error}", directory.display());
        return ExitCode::FAILURE;
    }

    let mut counts = Counts::default();
    for file in &files {
        match fs::read(file) {
            Ok(bytes) => check_file(file, &bytes, extract.as_deref(), &mut counts),
            Err(error) => {
                eprintln!("{}: {error}", file.display());
                counts.failures += 1;
            }
        }
    }

    for (code, (count, opaque)) in &counts.codes {
        println!(
            "{:<4} {count:>8} chunks, {opaque:>8} opaque",
            String::from_utf8_lossy(code)
        );
    }
    println!(
        "{} files, {} containers, {} chunks, {} failures",
        counts.files, counts.containers, counts.chunks, counts.failures
    );
    if counts.failures == 0 {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

/// Add `path` to `files`, or each file below it when it is a directory.
fn collect(path: PathBuf, files: &mut Vec<PathBuf>) -> std::io::Result<()> {
    if path.is_dir() {
        let mut entries = fs::read_dir(&path)?
            .map(|entry| entry.map(|entry| entry.path()))
            .collect::<std::io::Result<Vec<_>>>()?;
        entries.sort();
        for entry in entries {
            collect(entry, files)?;
        }
    } else {
        files.push(path);
    }
    Ok(())
}

/// Check each container of the file `file` with the bytes `bytes`.
fn check_file(file: &Path, bytes: &[u8], extract: Option<&Path>, counts: &mut Counts) {
    counts.files += 1;
    for container in scan(bytes) {
        counts.containers += 1;
        let mut failures = Vec::new();
        let mut fail = |what: String| failures.push(what);
        if !container.checksum_matches() {
            fail("the digest is not the checksum of the container".to_owned());
        }
        let mut written = Vec::with_capacity(container.chunks.len());
        for chunk in &container.chunks {
            let code = String::from_utf8_lossy(&chunk.fourcc).into_owned();
            let entry = counts.codes.entry(chunk.fourcc).or_default();
            entry.0 += 1;
            let data = match chunk.parse() {
                Ok(data) => data,
                Err(error) => {
                    fail(format!("{code}: {error}"));
                    continue;
                }
            };
            if matches!(data, ChunkData::Opaque { .. }) {
                entry.1 += 1;
            }
            match data.to_writable() {
                Ok(chunk_bytes) if chunk_bytes.data == chunk.data => written.push(chunk_bytes),
                Ok(_) => fail(format!("{code}: the chunk writes other bytes")),
                Err(error) => fail(format!("{code}: {error}")),
            }
        }
        counts.chunks += container.chunks.len();
        if written.len() == container.chunks.len() {
            match encode_with_header(&written, container.version, container.digest) {
                Ok(again) if again == container.bytes => {}
                Ok(_) => fail("the container writes other bytes".to_owned()),
                Err(error) => fail(error.to_string()),
            }
        }
        if let Some(directory) = extract {
            write_container(directory, file, &container, &mut fail);
        }
        for failure in &failures {
            eprintln!("{} @ {:#x}: {failure}", file.display(), container.offset);
        }
        counts.failures += failures.len();
    }
}

/// Write `container` of the file `file` to `directory`.
fn write_container(
    directory: &Path,
    file: &Path,
    container: &Container<'_>,
    fail: &mut impl FnMut(String),
) {
    let stem = file.file_name().map_or_else(
        || "input".into(),
        |name| name.to_string_lossy().into_owned(),
    );
    let path = directory.join(format!("{stem}.{:08x}.dxbc", container.offset));
    if let Err(error) = fs::write(&path, container.bytes) {
        fail(format!("{}: {error}", path.display()));
    }
}
