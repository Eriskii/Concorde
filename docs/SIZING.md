# Critical-path sizing (rustc 1.99.1, M5 Pro, 2026-12-08)

How much work a typical program really needs, and the times we race. Measured by building std from source with
`-Zbuild-std -Zcross-crate-inline-threshold=always -Zshare-generics=no` so `-Z print-mono-items` sees the full
call-graph closure, plus symbols kept in the dead-stripped binary for paths the collector doesn't follow (panic,
unwind, alloc shims). Scripts and raw data were in the session scratchpad and are not kept.

## Per program

| program | rustc ms O0 / O0+g / -O | mono items (std) | std bodies (collector / +panic closure) | std LOC (same) | rustc binary KB |
|---|---|---|---|---|---|
| hello | 51 / 91 / 55 | 2602 (2601) | 1.3k / 3.1k | 11.9k / 29.7k | 460 |
| int loop | 59 / 102 / 69 | 3008 (3003) | 1.5k / 3.3k | 14.3k / 31.9k | 505 |
| vec + sort | 84 / 150 / 162 | 3868 (3856) | 1.8k / 3.3k | 16.6k / 32.6k | 647 |
| strings | 79 / 141 / 159 | 3458 (3451) | 1.7k / 3.3k | 14.4k / 31.0k | 602 |
| hashmap | 83 / 157 / 186 | 3818 (3816) | 1.8k / 3.4k | 16.2k / 32.3k | 646 |
| trait objects | 79 / 140 / 127 | 3418 (3402) | 1.7k / 3.3k | 15.8k / 32.1k | 559 |
| generics | 84 / 153 / 144 | 4029 (3991) | 1.7k / 3.3k | 15.5k / 32.4k | 618 |
| 941-line calculator | 123 / 204 / 438 | 4765 (4714) | 2.1k / 3.6k | 19.2k / 36.0k | 791 |

rustc times use its precompiled std (median of 5, warm page cache). With std built from source, rustc's frontend
alone takes about 7.5 s serial for core + alloc + std.

## What it means

- **The number to beat is ~51 ms** for hello world, and rustc gets it with a precompiled std. 34 ms of that is the
  system linker; frontend is 6 ms and codegen 3 ms. We must beat it while compiling std from source.
- **Every program pays a floor of ~3.1k std bodies / ~30k lines**; user code adds only 0-0.6k bodies. `fn main(){}`
  alone reaches 3,055 bodies. `println!` adds only ~40.
- **About 70% of that floor is the panic path**: backtrace symbolization (gimli, addr2line, object, demangle) is
  25% of hello's bodies. With `-Cpanic=immediate-abort`, hello drops to 922 bodies and 8.2k lines. The backtrace
  machinery only runs when `RUST_BACKTRACE` is set, so it is cold code, but it must still be in the binary.
- **Header-level work covers all of std** and is the real fixed cost: ~36k fn bodies, ~40k fn items and ~16k impls
  must be expanded, resolved and coherence-checked. rustc takes ~2 s for that part. Macro expansion grows core
  from 174k to 496k lines (2.9x), mostly impls generated per integer type.
- **Body-level work is small**: typical programs reach 6.6-7.8% of std bodies. Median body is 6 lines and 38% are
  3 lines or less. Monomorphization makes about 2 instances per body.
- **The output links only libSystem**: 70 imports, including `_Unwind_*`. Writing our own Mach-O and signature
  removes the 34 ms linker cost outright.
- Debug assertions and overflow checks barely change the reached set (-3%).
