# Cargo corpus results

`crates/concorde-driver/tools/cargo_corpus.py --runs 3` on 2026-12-13 (agent "corpus"): passed 30 / 44 (16 / 32 before;
12 programs added: log, itertools, bytes, rand, serde_json, num-bigint/num-integer, chrono, clap's builder, uuid + sha2
+ md5, slab + lru, thiserror, serde with `derive`). Later the same day, on work/corpus ec5bd83 (`--runs 1`): passed
31 / 45 (c36_syn added: syn 3 parsing and printing as a library, which passes; the table below is the earlier run).

Wall ms of `cargo build` (a clean build; a no-op rebuild), medians, measured while other agents shared the machine
(several Concorde builds waited for the GPU lock: c12's 8.2 s). Concorde compiles the whole std graph in every program
build by design; rustc links its prebuilt std. Three programs (c07, c12, c19) timed out once in the full run while
the GPU was held by other agents and passed when run again; their rows are from that rerun.

| program | result | rustc clean | concorde clean | rustc no-op | concorde no-op |
|---|---|---:|---:|---:|---:|
| b01_build_script | same output | 347 | 921 | 16 | 15 |
| b02_crc32fast | same output | 817 | 1263 | 19 | 20 |
| b03_num_traits | same output | 775 | 1211 | 19 | 20 |
| b04_memoffset | same output | 484 | 1327 | 26 | 21 |
| b07_crossbeam_utils | same output | 625 | 1244 | 17 | 20 |
| c01_itoa | same output | 273 | 570 | 22 | 20 |
| c02_ryu | same output | 236 | 589 | 21 | 19 |
| c03_memchr | same output | 488 | 665 | 19 | 20 |
| c04_smallvec | same output | 308 | 554 | 44 | 20 |
| c05_bitflags | same output | 399 | 588 | 23 | 22 |
| c06_either | same output | 368 | 627 | 39 | 22 |
| c07_arrayvec | same output | 344 | 723 | 25 | 24 |
| c08_fastrand | same output | 326 | 661 | 24 | 21 |
| c09_semver | same output | 444 | 519 | 23 | 22 |
| c10_hashbrown | same output | 877 | 742 | 29 | 23 |
| c11_small_crates | same output | 270 | 704 | 20 | 22 |
| c12_hex_base64 | same output | 367 | 8226 | 20 | 19 |
| c13_byteorder | same output | 314 | 671 | 29 | 21 |
| c14_strsim_heck | same output | 342 | 645 | 24 | 22 |
| c15_unicode | same output | 516 | 747 | 21 | 22 |
| c16_once_cell_lazy_static | same output | 411 | 555 | 24 | 21 |
| c17_indexmap | same output | 995 | 636 | nan | 21 |
| c19_hashers | same output | 308 | 1026 | 18 | 20 |
| c23_percent_encoding | same output | 262 | 567 | 26 | 21 |
| c24_humantime | same output | 336 | 806 | 37 | 20 |
| c26_log | same output | 267 | 697 | 22 | 22 |
| c27_itertools | same output | 1189 | 527 | 20 | 21 |
| c28_bytes | same output | 517 | 733 | 20 | 22 |
| c32_chrono | same output | 1269 | 1543 | 30 | 23 |
| c35_slab_lru | same output | 646 | 686 | 22 | 20 |
| b05_anyhow | BUILD failed: error: lowering b05_anyhow::parse: b05_anyhow::parse: checker: unexpanded macro | | | | |
| b06_libc | BUILD failed: error: failed to run custom build command for `libc v0.2.191` | | | | |
| c18_tinyvec | RUN: exit -5 vs 0 | | | | |
| c20_regex_syntax | RUN: exit -11 vs 0 | | | | |
| c21_aho_corasick | RUN: exit 101 vs 0 | | | | |
| c22_regex | RUN: exit -11 vs 0 | | | | |
| c25_nom | BUILD failed: error: lowering tables still overflow after 4 retries | | | | |
| p01_proc_macro (added later by "pm2", one run) | same output | 373 | 1135 | 19 | 16 |
| c29_rand | BUILD failed: error: failed to run custom build command for `libc v0.2.191` | | | | |
| c30_serde_json | BUILD failed: error: lowering serde_json::ser::to_writer: serde_json::ser::to_writer: checker: method not found: .serialize on &T (instance <&mut alloc::vec::Vec<u8, alloc::alloc::Global>, alloc::vec::Vec<f64, allo | | | | |
| c31_num_bigint | BUILD failed: error: lowering c31_num_bigint::main: c31_num_bigint::main: checker: associated item not found | | | | |
| c33_clap | BUILD failed: error: lowering clap_builder::builder::command::{impl#0}::try_get_matches_from_mut: layout of [{unsupported:impl-trait}; 1]: Unsupported("error type (impl-trait)") [in E_ARRAY at byte [13048965, 13048 | | | | |
| c34_uuid_sha2 | BUILD failed: error: failed to run custom build command for `libc v0.2.191` | | | | |
| p01_thiserror | BUILD failed:    Compiling thiserror v2.0.21 | | | | |
| p02_serde_derive | BUILD failed: error: unexpected token, expected `}` (and 7 more) | | | | |

## What the failures are (2026-12-13, ec5bd83)

Each is a compiler bug the crate exposes (the Cargo side works for all of them):

- b06_libc: libc's build script runs now (lower5's promoted-array fix); the crate stops at
  `libc::new::apple::xnu::sys::ttycom::TIOCDSIMICROCODE` ("unresolved path", a macro-made constant).
- c29_rand: a parse error "in `ty`: expected one of gt" in rand 0.8's `distributions/float.rs`.
- c34_uuid_sha2: "array lengths of field sha2::core_api::Sha512VarCore::state do not match its type".
- p01_thiserror, p02_serde_derive: syn now parses and prints right (c36_syn), and the macro host builds; it stops at
  run time (SIGTRAP) in functions it could not compile: `<[T]>::last_chunk::<N>()` whose `N` only a slice pattern
  `[a, b]` decides, and `quote!`'s repetition probe (`RepToTokensExt` vs `RepAsIteratorExt`, `InferLeft` in
  thiserror-impl's `to_tokens`, `impl_enum`, `fields_pat`).
- b05_anyhow: "unexpanded macro" in the program's `parse` (`ensure!`'s `__parse_ensure!` tt-muncher).
- c30_serde_json: `value.serialize(&mut ser)` on `value: &T` with `T: ?Sized + Serialize` ("method not found";
  serde's root items come from a `crate_root!()` macro that re-exports `serde_core`).
- c31_num_bigint: `.unwrap()` on a generic `T` in `biguint_shl` ("method not found: .unwrap on T").
- c33_clap: nested argument-position `impl Trait` (clap_lex's `insert(.., items: impl IntoIterator<Item = impl
  Into<OsString>>)`): the inner one stays an error type (`CHECK.md`, "Not done").
- c25_nom: "lowering tables still overflow after 4 retries" (the header type lowering's tables).
- c18_tinyvec (SIGTRAP), c20_regex_syntax and c22_regex (SIGSEGV), c21_aho_corasick (a panic: "try_find_iter is
  not expected to fail: MatchError(InvalidInputUnanchored)"): wrong code at run time, not yet reduced.

Fixed by agent "corpus" (TYPES.md rules 460-465, EXPAND.md "Doc comments"): array literals without an expectation
(either, semver, indexmap's garbage keys), the deref obligation of `Lazy<T, F>` (once_cell), a static's array length
naming a const of its fn (crossbeam-utils), undecided projections in the solver's normalization (aho-corasick's
build), path compression of inference variables (unicode-ident's 8064-element `LEAF`), doc comments as `#[doc]`
attributes to `macro_rules!` (syn's `define_delimiters!`), the method probe that made every `BTreeMap` with an
internal split crash (`Command`'s environment under Cargo: the build scripts of anyhow, thiserror, proc-macro2), a
`let` without an initializer binding a struct pattern (memoffset), the `.dylib` name of a proc-macro crate's
output under Cargo; and for syn: `_ = place` moving nothing, one crate for a dependency's `.rlib` and `.rmeta`, an
object's supertrait bindings (rule 466), builtin paths among `concat!`'s arguments, proc_macro's `quote` no longer
hiding `quote::quote!`. b02_crc32fast passes since main's promoted-array fixes; b03/b04 since hrfn's bare trait objects.
