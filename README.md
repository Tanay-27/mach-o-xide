# mach-o-xide

Fast, low-memory Mach-O and IPA indexing for iOS app analysis: a Rust core with a
PyO3 layer (`import machoxide`). It is the iOS counterpart of androxide. It replaces
whole-program Rizin analysis (`aa`/`aaa`) with per-binary indexes built once,
when the app is opened.

## Layout

| Path | What |
|---|---|
| `core/` | Rust library (`machoxide-core`): fat/thin Mach-O, load commands, symbols, chained fixups and dyld_info binds, ObjC metadata, string tables, code signature, linear-sweep reference index, CFG / complexity, disassembly, IPA access |
| `python/` | PyO3 extension and the `machoxide` package (abi3, Python 3.10+) |
| `spike/` | Development CLI: `spike stats|ipa|strx|dis` |
| `scripts/` | Parity and benchmark scripts against Rizin |

## Design rules

- Rust owns all data and does all computation. Python handles are per-query views.
- Each index is built once (in parallel across binaries) and never recomputed.
- References are only those an instruction actually computes (ADRP/ADD/LDR/ADR,
  BL/B). Register state is invalidated on every write, so stale pages never
  become references.
- Hostile input is an error, never a panic, hang, or unbounded allocation.
- Generic library: no consumer-specific APIs (consumers adapt it in their
  own code).

## Build

```sh
cargo test -p machoxide-core
cargo build --release && target/release/spike stats path/to/binary
cd python && uvx maturin develop --release   # or: uvx maturin build --release
```
