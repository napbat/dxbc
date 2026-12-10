# Agent rules

These rules apply to all agents that change this repository. Before you report a change as
complete, run these commands. Each must complete without warnings:

```sh
cargo fmt --all -- --check
cargo clippy --all-targets -- -D warnings
cargo test
RUSTDOCFLAGS="-D warnings" cargo doc --no-deps
cargo build --target thumbv7em-none-eabihf   # the crate stays no_std
cargo package --allow-dirty                   # the published files build
```

A change of the fuzz target also needs `cargo clippy --manifest-path fuzz/Cargo.toml -- -D warnings`.
A change of a parser also needs `cargo run --release --example corpus -- <files>` over the
containers you have; each container must check clean. `.github/workflows/ci.yml` runs these
checks, the minimum Rust version and one minute of fuzzing on each push.

Do not publish to crates.io without the owner's go-ahead.

## Scope

The crate reads and writes DirectX shader containers (`DXBC`): the header, the chunk table, the
checksum, and each chunk that it recognizes.

- Decode no instruction. An instruction decoder, such as `dasm-dxbc`, reads the bytecode.
- Depend on no image, loader, disassembler or analysis crate. `elevator-direct3d` and other
  tools depend on this crate, not the reverse.
- Parse a field only with evidence: a public specification, the output of `fxc` or `dxc`, or a
  public note on the format. State the source in the doc comment of the type. Keep each field
  that no source explains as raw bytes.
- A chunk whose layout no public source states stays `ChunkData::Opaque`, with its bytes.
- A parse and a write of a chunk give its bytes again. Test this round trip for each writer.

## Rust guidelines

The crate follows the [Pragmatic Rust Guidelines](https://microsoft.github.io/rust-guidelines/)
of Microsoft. It is `no_std` with `alloc`.

- Treat each container as untrusted input. Do not panic on input data. Use checked reads, and
  return a typed error.
- Bound each allocation that a value from the file controls, with a named limit or with the
  length of the bytes that hold the records.
- Read a fixed-size record as portex does. Declare a `#[repr(C)]` layout type that states the
  offset and the width of each field, and pin its size and offsets with a `const` assertion.
  Take the bytes of the whole record once, then read each field with the readers of
  `src/util.rs` (`le_u32::<LEN, { offset_of!(Layout, field) }>`). Do not add a dependency for
  typed views of bytes.
- A fallible function returns a typed error that implements `core::error::Error`. Do not return
  a `String`.
- Give each public type a `Debug` implementation.
- Each public item has one path. Re-export the public items of a private module at the crate
  root with `#[doc(inline)]`. Do not re-export with a glob.
- Library code keeps no process-wide cache and no buffer pool.
- Do not use `unsafe` code.
- If a lint must not apply, put `#[expect(lint, reason = "...")]` on the smallest item. The
  manifest denies `#[allow]`. Do not lower a lint level.
- Do not write a tuning value inline. A limit, size or count is a named `const` with a doc
  comment that states its unit and why it has that value.

## File size

Each Rust file has at most 1,000 lines. Split a larger file by responsibility, not at a random
line. If you change a file near the limit, split it before it grows past the limit.

## Tests

- Test a behavior that a caller can see. Do not test a derive, a getter, or a constant.
- Write one table test for cases of one function that differ only in their input. Give each row
  a name, and put the name in the failure message.
- Build test containers from synthetic bytes, or compile them with `fxc` or `dxc` and state the
  command. Do not commit a container of a commercial title or bytes of one.
