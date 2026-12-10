# dxbc

Read and write DirectX shader containers (`DXContainer`, magic `DXBC`): the
files that `fxc` and `dxc` write and Direct3D 10 to 12 read.

The crate owns the container header, the chunk table, the checksum and the
chunk parsers and writers (`SFI0`, `ISG1`/`OSG1`, `PSV0`, `RTS0`, `RDEF`,
`STAT`, `RDAT`, `HASH`, `DXIL`, ...). It decodes no instruction: an
instruction decoder such as `dasm-dxbc` reads the bytecode of `SHEX`/`SHDR`.

It also reads the native code of Xbox Series containers: the `XDAT` table in
the `DXIL` chunk, its `XBCH` blocks, and the `FSSM` blobs they inflate to,
with the stage descriptors of each program. Fields that no public note
explains stay raw bytes.

`no_std` with `alloc`. Fixed records are read as portex does: a `#[repr(C)]`
layout type with compile-time offset checks, and bounded field reads.

## Checks

```text
cargo fmt --all -- --check
cargo clippy --all-targets -- -D warnings
cargo test
RUSTDOCFLAGS="-D warnings" cargo doc --no-deps
```

## License

MIT.
