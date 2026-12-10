//! Read each container of the input, parse and write back each chunk, write
//! the container again, and read its native code.

#![no_main]

use dxbc::{NativeCode, Shader, WritableChunk, encode_with_header, scan};
use libfuzzer_sys::fuzz_target;

fuzz_target!(|bytes: &[u8]| {
    for container in scan(bytes) {
        let (version, digest) = (container.version, container.digest);
        let _ = container.checksum_matches();
        let _ = container.layout();
        for chunk in &container.chunks {
            if &chunk.fourcc == b"DXIL" {
                let _ = NativeCode::parse(chunk.data);
            }
        }
        let shader = Shader::new(container);
        let _ = shader.to_string();
        let written: Vec<WritableChunk> = shader
            .chunks()
            .filter_map(|chunk| chunk.ok()?.to_writable().ok())
            .collect();
        if let Ok(again) = encode_with_header(&written, version, digest) {
            assert!(scan(&again).next().is_some(), "a written container parses");
        }
    }
});
