# Cargo corpus results

`crates/concorde-driver/tools/cargo_corpus.py --runs 1` on 2026-12-13 (agent "corpus3", work/corpus3 after merging main
91167fa): passed 54 / 69. corpus2 left 38 / 46; corpus3 added 23 programs (c37-c55, p03-p06: rayon, crossbeam-channel,
parking_lot, futures, indexmap with serde, toml, rand_chacha, sha1, blake3, url, unicode-segmentation with unicode-width
and textwrap, env_logger, tracing with tracing-subscriber, anyhow with thiserror, glob with walkdir, tempfile, smallvec
with arrayvec, num, petgraph with ordered-float, and the derives of bytemuck, zerocopy, strum and derive_more), of which
5 passed with main b1495c1 (smallvec with arrayvec too, once its program's own borrow error was fixed). Now passing that
did not: nom, toml, rand_chacha, zerocopy, blake3, petgraph with ordered-float (corpus3); libc, uuid with sha2,
parking_lot, sha1 (lower7's foreign statics, merged from main). The gate set (`--set gate`) now also builds c25_nom, c37_rayon, c43_rand_chacha, c45_blake3,
c55_petgraph_ordered_float, c53_smallvec_arrayvec and c48_env_logger.

Wall ms of `cargo build` (a clean build; a no-op rebuild), one run each, measured while other agents shared the machine
(the GPU lock: many Concorde builds of this run waited for other processes' GPU work, so their clean times are not
comparable). Concorde compiles the whole std graph in every program build by design (a program with proc macros also
compiles it for its macro host); rustc links its prebuilt std.

| program | result | rustc clean | concorde clean | rustc no-op | concorde no-op |
|---|---|---:|---:|---:|---:|
| b01_build_script | same output | 319 | 5439 | 20 | 16 |
| b02_crc32fast | same output | 696 | 4856 | 18 | 21 |
| b03_num_traits | same output | 572 | 7906 | 16 | 20 |
| b04_memoffset | same output | 311 | 6191 | 13 | 18 |
| b06_libc | same output | 502 | 5759 | 17 | 18 |
| b07_crossbeam_utils | same output | 420 | 5006 | 16 | 17 |
| c01_itoa | same output | 188 | 1398 | 13 | 17 |
| c02_ryu | same output | 178 | 3135 | 13 | 16 |
| c03_memchr | same output | 347 | 1872 | 13 | 17 |
| c04_smallvec | same output | 214 | 3093 | 13 | 17 |
| c05_bitflags | same output | 235 | 1376 | 12 | 17 |
| c06_either | same output | 246 | 3139 | 14 | 17 |
| c07_arrayvec | same output | 196 | 1227 | 14 | 19 |
| c08_fastrand | same output | 280 | 270 | 34 | 17 |
| c09_semver | same output | 328 | 269 | 18 | 20 |
| c10_hashbrown | same output | 678 | 421 | 17 | 18 |
| c11_small_crates | same output | 185 | 354 | 16 | 20 |
| c12_hex_base64 | same output | 333 | 440 | 19 | 20 |
| c13_byteorder | same output | 260 | 331 | 19 | 19 |
| c14_strsim_heck | same output | 281 | 291 | 25 | 18 |
| c15_unicode | same output | 422 | 410 | 17 | 20 |
| c16_once_cell_lazy_static | same output | 341 | 476 | 18 | 19 |
| c17_indexmap | same output | 740 | 319 | 20 | 18 |
| c18_tinyvec | same output | 391 | 408 | 17 | 21 |
| c19_hashers | same output | 325 | 1783 | 14 | 15 |
| c23_percent_encoding | same output | 184 | 2273 | 15 | 17 |
| c24_humantime | same output | 220 | 2362 | 14 | 16 |
| c25_nom | same output | 797 | 1816 | 14 | 21 |
| c26_log | same output | 237 | 2654 | 18 | 16 |
| c27_itertools | same output | 757 | 2030 | 16 | 17 |
| c28_bytes | same output | 346 | 2374 | 14 | 17 |
| c30_serde_json | same output | 1430 | 4429 | 19 | 20 |
| c31_num_bigint | same output | 1094 | 5710 | 17 | 18 |
| c32_chrono | same output | 886 | 4180 | 15 | 21 |
| c33_clap | same output | 1174 | 1730 | 16 | 19 |
| c34_uuid_sha2 | same output | 840 | 4930 | 24 | 23 |
| c35_slab_lru | same output | 503 | 1846 | 17 | 19 |
| c36_syn | same output | 1283 | 4272 | 17 | 21 |
| c37_rayon | same output | 1612 | 4276 | 18 | 21 |
| c39_parking_lot | same output | 766 | 4870 | 17 | 19 |
| c41_indexmap_serde | same output | 1296 | 10255 | 17 | 23 |
| c42_toml | same output | 3003 | 5231 | 20 | 21 |
| c43_rand_chacha | same output | 1500 | 4162 | 16 | 18 |
| c44_sha1 | same output | 663 | 5094 | 15 | 18 |
| c45_blake3 | same output | 761 | 4704 | 14 | 18 |
| c48_env_logger | same output | 339 | 2493 | 16 | 18 |
| c53_smallvec_arrayvec | same output | 248 | 2776 | 15 | 17 |
| c55_petgraph_ordered_float | same output | 1184 | 4545 | 16 | 20 |
| p01_proc_macro | same output | 234 | 2818 | 11 | 13 |
| p01_thiserror | same output | 1306 | 5174 | 15 | 21 |
| p02_serde_derive | same output | 2257 | 7551 | 25 | 24 |
| p03_bytemuck | same output | 1527 | 13506 | 16 | 21 |
| p04_zerocopy | same output | 2720 | 13325 | 15 | 20 |
| p05_strum | same output | 1401 | 4112 | 16 | 21 |
| b05_anyhow | same output (mc1) | 582 | 922 | 16 | 21 |
| c20_regex_syntax | same output (mc1) | 1232 | 385 | 27 | 23 |
| c21_aho_corasick | same output (mc1) | 1011 | 527 | 19 | 24 |
| c22_regex | same output (mc1) | 2375 | 419 | 19 | 22 |
| c29_rand | BUILD failed: error: lowering rand::rng::Rng::fill: cannot resolve rand::rng::Fill::try_fill <[u8; 8], rand::rngs::std::StdRng> (No, None) [in E_METHOD at byte [6694589, 6694608]] (instance <rand::rngs::std::StdRng | | | | |
| c38_crossbeam_channel | same output (mc1) | 841 | 849 | 16 | 15 |
| c40_futures | BUILD failed: error: lowering c40_futures::main: measuring the coroutine {closure def143555}: layout of c40_futures::main::__PrivResult<_, _>: Unsupported("inference variable") [in E_BLOCK at byte [2150165133, 2150 | | | | |
| c46_url | BUILD failed: error: lowering icu_properties::names::{impl#27}::SINGLETON: icu_properties::names::{impl#27}::SINGLETON: checker: associated item not found | | | | |
| c47_unicode_text | BUILD failed: error: lowering icu_provider::hello_world::{impl#7}::try_new: layout of {error}: Unsupported("error type (error)") | | | | |
| c49_tracing | BUILD failed: error: parse error: in `generic_args`: expected one of gt at /Users/eris/.cargo/registry/src/index.crates.io-1949cf8c6b5b557f/tracing-subscriber-0.3.23/src/registry/extensions.rs:142:39 (and 1 more) | | | | |
| c50_anyhow_thiserror | same output (mc1) | 1608 | 1796 | 21 | 18 |
| c51_glob_walkdir | BUILD failed: error: CPU worker panicked: worker 0: index out of bounds: the len is 1 but the index is 1 | | | | |
| c52_tempfile | BUILD failed: error: internal error: slice index starts at 2868821 but ends at 2862376 | | | | |
| c54_num | BUILD failed: error: could not compile `c54_num` (bin "c54_num") | | | | |
| p06_derive_more | BUILD failed: error: the proc-macro host stopped (signal: 5 (SIGTRAP)) at /Users/eris/Documents/Programming/Projects/Concorde/.worktrees/corpus3/crates/concorde-driver/tests/cargo/p06_derive_more/src/main.rs:3:1 (a | | | | |

Rerun by agent "mc1" (work/mc1 after merging main 7508bbc): passed 60 / 69. The six run-time failures run like
rustc's builds now (their rows above are from that run, one clean build each, under load): b05_anyhow,
c50_anyhow_thiserror, c20_regex_syntax, c21_aho_corasick, c22_regex and c38_crossbeam_channel were memory-corrupting
miscompiles (LOWER.md, "Memory-corrupting miscompiles of real crates"; TYPES.md rules 600-603). The nine left are
build failures, as listed below.

## What the failures are (2026-12-13, corpus3)

Each is a compiler bug the crate exposes (the Cargo side works for all of them):

- Since (agent "tail2", 2026-12-13): c29_rand behaves like rustc's build (TYPES.md rules 721-722: rand's
  `impl_fill_arrays!` lengths, getrandom's pointer constant pattern; one run: rustc 2411 ms, concorde 1250 ms clean);
  its row above is from before. b05_anyhow and c50_anyhow_thiserror also pass with rule 720 (a call's arguments
  coerce to the inputs its expected type gives) on its own, without mc1's fixes.
- c40_futures: `futures::select!` (futures-macro): `__PrivResult<_, _>` left open in `main`'s async block (the poll
  closures are `&mut dyn FnMut(&mut Context<'_>) -> Option<Poll<_>>`); the same shape without futures passes
  (scratch reductions), so not reduced yet. pin-project-lite and the empty-`vis` forwarding before it are fixed.
- c46_url: icu_properties `names::{impl#27}::SINGLETON`: "associated item not found"; before it, `icu_locale_core::
  subtags::script!("Zzzz")` (a `#[macro_export]` macro reached through `pub use subtags_script as script` in a module
  path) left "unexpanded macro" in `{impl#15}::from` (now behind the first error; macro paths through `use` re-exports
  are not resolved by the expander).
- c47_unicode_text: icu_provider `hello_world::{impl#7}::try_new`: "layout of {error}"; also zerovec's `impl
  RawBytesULE<{ size_of::<u16>() }>` (an inherent impl whose header has a const expression argument: only literal
  lengths and const items are rewritten there, TYPES.md 703).
- c49_tracing: tracing-subscriber's `Box<Any + 'static>` (a bare trait object with `+` in generic arguments, edition
  2018): the parser makes `+` after a path type a bound list only after `dyn` / `impl` (TYPES.md rule 440's "not done").
- c51_glob_walkdir: "CPU worker panicked: worker 0: index out of bounds: the len is 1 but the index is 1"; not
  investigated.
- c52_tempfile: "internal error: slice index starts at 2868821 but ends at 2862376"; not investigated.
- c54_num: the program's build passes the 10 GB memory limit (`concorde: memory .. passed the limit`); not
  investigated.
- p06_derive_more: the macro host traps: derive_more_impl's `fmt::parsing` combinators (`alt`, `map`: closures
  returning closures) leave inference variables (`Option<(&str, _)>`) and a rigid `Flatten<Scan<..>>`.

Fixed by agent "corpus3" (TYPES.md rules 700-705, concorde-ty FORMAT.md "Generics", EXPAND.md, AST.md): nom and toml
(identity argument lists of more than 32 parameters, placed by a scan), toml (open impl parameters ambiguous with
inference variables in the goal; `?` in a closure waits for its return type), zerocopy and rand_chacha (an opaque type's
supertrait bindings, autoderef through its `Deref` bound), blake3 (an impl header's const-item array length),
futures-util's pin-project-lite structs (an empty `vis` forwarded to another macro), petgraph (derive defaults after
bindings), ordered-float (`self.0.$method(..)`), url / unicode's displaydoc host (traits declared in a const's body; a
reference coercion waits for closures that decide their return types in phase 1).
