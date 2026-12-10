# dxbc

Read and write DirectX shader containers (`DXContainer`, magic `DXBC`): the
files that `fxc` and `dxc` write and Direct3D 10 to 12 read.

- **Container:** the header, the chunk table, and the checksum (the modified
  MD5 digest in the header), with a byte-identical write back.
- **Chunks:** typed data for the signatures (`ISGN`, `OSGN`, `PCSG`, `ISG1`,
  `OSG1`, `OSG5`, `PSG1`), resource definitions (`RDEF`), statistics
  (`STAT`), feature flags (`SFI0`), root signatures (`RTS0`), pipeline state
  validation (`PSV0`), runtime data (`RDAT`), the shader hash (`HASH`), debug
  names and programs (`ILDN`, `ILDB`), source data (`SRCI`, `PDBI`), the
  compiler version (`VERS`), the Shader Model 6 program header (`DXIL`), and
  the version token of Shader Model 4 and 5 bytecode (`SHEX`, `SHDR`). Each
  chunk writes back to its bytes; a chunk whose layout no public source
  states stays as bytes.
- **Native code:** the precompiled programs that an Xbox Series container
  keeps in its `DXIL` chunk (`XDAT`, `XBCH`, `FSSM`).

The crate decodes no instruction. It is `no_std` with `alloc`, uses no
`unsafe` code, and treats each input as untrusted: a read never panics, and
each failure is a typed error that names the field.

## Use

```rust
let bytes = std::fs::read("shader.dxbc")?;
let shader = dxbc::Shader::parse(&bytes)?;
if let Some(code) = shader.code()? {
    println!("{}", code.profile); // for example ps_5_0
}
print!("{shader}"); // the signatures, resources and other metadata as text

// Edit a container: parse each chunk, change what you need, write it back.
let container = dxbc::Container::parse(&bytes)?;
let mut chunks = Vec::new();
for chunk in &container.chunks {
    chunks.push(chunk.parse()?.to_writable()?);
}
let edited = dxbc::encode(&chunks)?; // with a fresh checksum
```

[`scan`](https://docs.rs/dxbc/latest/dxbc/fn.scan.html) finds each container
in a larger file, such as a shader cache or an archive.

## Checks

```text
cargo fmt --all -- --check
cargo clippy --all-targets -- -D warnings
cargo test
RUSTDOCFLAGS="-D warnings" cargo doc --no-deps
```

`tests/fixtures` holds containers that `fxc` and `dxc` wrote, with their
sources and commands. `examples/corpus.rs` checks a set of files of your own:

```text
cargo run --release --example corpus -- path/to/shaders
```

`fuzz/` holds a `cargo fuzz` target over the reader and the writer.

## License

MIT.
