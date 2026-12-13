# Cargo corpus results

`crates/concorde-driver/tools/cargo_corpus.py --runs 3` on 2026-12-13: passed 16 / 32.

Wall ms of `cargo build` (a clean build; a no-op rebuild), medians, measured while other agents shared the machine.
Concorde compiles the whole std graph in every program build by design; rustc links its prebuilt std.

| program | result | rustc clean | concorde clean | rustc no-op | concorde no-op |
|---|---|---:|---:|---:|---:|
| b01_build_script | same output | 386 | 1341 | 16 | 15 |
| c01_itoa | same output | 275 | 532 | 20 | 19 |
| c02_ryu | same output | 243 | 570 | 17 | 19 |
| c03_memchr | same output | 452 | 579 | 17 | 20 |
| c04_smallvec | same output | 295 | 531 | 21 | 19 |
| c05_bitflags | same output | 343 | 474 | 26 | 19 |
| c07_arrayvec | same output | 265 | 563 | 22 | 20 |
| c08_fastrand | same output | 298 | 497 | 30 | 19 |
| c10_hashbrown | same output | 712 | 548 | 21 | 20 |
| c11_small_crates | same output | 222 | 580 | 20 | 19 |
| c12_hex_base64 | same output | 368 | 662 | 21 | 19 |
| c13_byteorder | same output | 275 | 521 | 18 | 19 |
| c14_strsim_heck | same output | 299 | 501 | 28 | 19 |
| c19_hashers | same output | 335 | 745 | 18 | 18 |
| c23_percent_encoding | same output | 221 | 703 | 18 | 17 |
| c24_humantime | same output | 264 | 635 | 18 | 17 |
| b02_crc32fast | RUN: stdout line 3: got '0defa067' want '6b22fdad' | | | | |
| b03_num_traits | BUILD failed: error: lowering autocfg::error::{impl#0}::cause: layout of core::option::Option<&{error}>: Unsupported("error type (error)") | | | | |
| b04_memoffset | BUILD failed: error: lowering autocfg::error::{impl#0}::cause: layout of core::option::Option<&{error}>: Unsupported("error type (error)") | | | | |
| b05_anyhow | BUILD failed: error: failed to run custom build command for `anyhow v1.0.105` | | | | |
| b06_libc | BUILD failed: error: failed to run custom build command for `libc v0.2.191` | | | | |
| b07_crossbeam_utils | BUILD failed: error: lowering crossbeam_utils::atomic::atomic_cell::lock: evaluating a const of crossbeam_utils::atomic::atomic_cell::lock::LOCKS: array length in the signature of crossbeam_utils::atomic::atomic_ce | | | | |
| c06_either | BUILD failed: error: lowering c06_either::main: cannot resolve core::iter::traits::iterator::Iterator::collect <core::iter::adapters::map::Map<core::slice::iter::Iter<str>, {closure def121718}>, alloc::vec::Vec<eit | | | | |
| c09_semver | BUILD failed: error: lowering c09_semver::main: cannot resolve core::iter::traits::iterator::Iterator::collect <core::iter::adapters::map::Map<core::slice::iter::Iter<str>, {closure def121481}>, alloc::vec::Vec<sem | | | | |
| c15_unicode | BUILD failed: error: lowering unicode_ident::tables::LEAF: layout of [_; 8064]: Unsupported("inference variable") [in E_ARRAY at byte [6197786, 6248189]] | | | | |
| c16_once_cell_lazy_static | BUILD failed: error: lowering c16_once_cell_lazy_static::main: layout of once_cell::unsync::Lazy<_, {closure def121567}>: Unsupported("inference variable") [in E_BLOCK at byte [209361, 209897]] | | | | |
| c17_indexmap | RUN: stdout line 1: got '{"\\0\\0\\0\\0\\0\\0": 15}' want '{"zeta": 5, "alpha": 4, "mid": 2, "beta": 4}' | | | | |
| c18_tinyvec | RUN: exit -5 vs 0 | | | | |
| c20_regex_syntax | RUN: exit -11 vs 0 | | | | |
| c21_aho_corasick | BUILD failed: error: lowering aho_corasick::packed::teddy::generic::{impl#15}::from_teddy: aho_corasick::packed::teddy::generic::{impl#15}::from_teddy: checker: associated item not found (instance <{invalid}, core: | | | | |
| c22_regex | BUILD failed: error: lowering aho_corasick::packed::teddy::generic::{impl#11}::new: aho_corasick::packed::teddy::generic::{impl#11}::new: checker: associated item not found (instance <{invalid}>) | | | | |
| c25_nom | BUILD failed: error: lowering tables still overflow after 4 retries | | | | |
| p01_proc_macro (added later by "pm2", one run) | same output | 373 | 1135 | 19 | 16 |

## What the failures are (2026-12-13)

The Cargo side works for all of them (manifests, dep-info, build scripts run, their cfgs and generated files reach the
crate); each failure is a compiler bug the crate exposes, with a small reproduction:

- c06_either, c09_semver (and likely c17_indexmap's garbage `&str` keys): an inferred `&&str` loses a reference in
  method probing: `let a = ["ab", "c"]; let s = &a[0]; println!("{}", s.len());` resolves `len` to
  `ExactSizeIterator::len::<&str>` (`for s in a.iter() { s.len() }` too; an annotated `let s: &&str` works). Checker,
  method probes.
- b03_num_traits, b04_memoffset: autocfg (their build scripts' dependency, edition 2015) has `fn cause(&self) ->
  Option<&error::Error>`: a bare trait object in a signature lowers to an error type (the header type lowering, on the GPU).
- c15_unicode: `unicode_ident::tables::LEAF`, a static array whose element type is inferred: "layout of [_; 8064]".
- c16_once_cell_lazy_static: `once_cell::unsync::Lazy::new(|| 6 * 7)`: the default type argument `F = fn() -> T` with a
  closure, "inference variable" in the layout.
- c21_aho_corasick, c22_regex: aho-corasick's packed Teddy (`generic::{impl#15}::from_teddy`): "associated item not found".
- c25_nom: "lowering tables still overflow after 4 retries".
- b07_crossbeam_utils: a const array length in a signature (`atomic_cell::lock::LOCKS`) is not evaluated.
- b02_crc32fast (wrong checksum with the aarch64 CRC intrinsics path its build script enables), c18_tinyvec (SIGTRAP),
  c20_regex_syntax (SIGSEGV), b05_anyhow (its build script segfaults), b06_libc (its build script panics in
  `[..].join(..)`: "attempt to join into collection with len > usize::MAX"): wrong code, not yet reduced.
