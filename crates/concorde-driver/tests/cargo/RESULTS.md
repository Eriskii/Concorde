# Cargo corpus results

`crates/concorde-driver/tools/cargo_corpus.py` on 2026-12-13 (agent "corpus4", work/corpus4 after merging main
b751ed1): passed 72 / 82, the gate set (`--set gate`, gates.sh) 32 / 32 and the other 50 programs 40 / 50 (`--runs 1`,
both runs in one sitting). Before: 60 / 69 (corpus3's 54, then mc1's and tail2's fixes from main). corpus4 fixed 5 of
the 9 failures (c40_futures, c46_url, c47_unicode_text, c52_tempfile, c54_num; c51_glob_walkdir no longer crashes the
compiler) and added 13 programs (c56-c67, p07: http with httparse, flate2 with miniz_oxide, crc with memmap2,
quick-xml, ron with serde, postcard with heapless, ahash with dashmap, png, time, half with bitvec,
unicode-normalization with encoding_rs, serde_with, paste), of which 6 pass. The gate set now also builds c40_futures,
c56_http_httparse and c57_flate2_miniz.

Wall ms of `cargo build` (a clean build; a no-op rebuild), one run each, measured while other agents shared the machine
(the GPU lock: Concorde builds wait for other processes' GPU work, so their clean times are not comparable). Concorde
compiles the whole std graph in every program build by design (a program with proc macros also compiles it for its
macro host); rustc links its prebuilt std.

| program | result | rustc clean | concorde clean | rustc no-op | concorde no-op |
|---|---|---:|---:|---:|---:|
| b01_build_script | same output (gate set) | 362 | 2579 | 14 | 16 |
| b02_crc32fast | same output | 860 | 3149 | 42 | 25 |
| b03_num_traits | same output | 949 | 2831 | 24 | 23 |
| b04_memoffset | same output (gate set) | 444 | 2627 | 24 | 24 |
| b05_anyhow | same output | 640 | 2666 | 19 | 23 |
| b06_libc | same output | 767 | 2918 | 51 | 22 |
| b07_crossbeam_utils | same output (gate set) | 700 | 1985 | 17 | 20 |
| c01_itoa | same output (gate set) | 326 | 1178 | 24 | 19 |
| c02_ryu | same output (gate set) | 238 | 1000 | 22 | 18 |
| c03_memchr | same output (gate set) | 479 | 1452 | 33 | 19 |
| c04_smallvec | same output | 353 | 1187 | 28 | 20 |
| c05_bitflags | same output (gate set) | 379 | 1335 | 32 | 19 |
| c06_either | same output (gate set) | 318 | 1365 | 20 | 19 |
| c07_arrayvec | same output | 285 | 1219 | 78 | 20 |
| c08_fastrand | same output | 355 | 1194 | 35 | 20 |
| c09_semver | same output | 444 | 940 | 21 | 21 |
| c10_hashbrown | same output (gate set) | 684 | 1257 | 27 | 19 |
| c11_small_crates | same output | 234 | 1098 | 30 | 20 |
| c12_hex_base64 | same output (gate set) | 362 | 1088 | 17 | 19 |
| c13_byteorder | same output | 280 | 1042 | 39 | 19 |
| c14_strsim_heck | same output | 338 | 1027 | 29 | 20 |
| c15_unicode | same output (gate set) | 454 | 1166 | 21 | 23 |
| c16_once_cell_lazy_static | same output (gate set) | 450 | 723 | 22 | 21 |
| c17_indexmap | same output | 955 | 1431 | 26 | 21 |
| c18_tinyvec | same output (gate set) | 471 | 927 | 21 | 20 |
| c19_hashers | same output | 448 | 1062 | 16 | 20 |
| c20_regex_syntax | same output | 1362 | 1398 | 19 | 19 |
| c21_aho_corasick | same output (gate set) | 1142 | 1204 | 21 | 20 |
| c22_regex | same output | 2395 | 1267 | 41 | 19 |
| c23_percent_encoding | same output | 265 | 1124 | 18 | 17 |
| c24_humantime | same output | 279 | 1086 | 18 | 18 |
| c25_nom | same output (gate set) | 1239 | 1267 | 57 | 21 |
| c26_log | same output (gate set) | 275 | 1028 | 40 | 18 |
| c27_itertools | same output | 1031 | 1546 | 54 | 18 |
| c28_bytes | same output | 460 | 1498 | 27 | 18 |
| c29_rand | same output | 2628 | 2409 | 28 | 23 |
| c30_serde_json | same output (gate set) | 1853 | 30869 | 17 | 16 |
| c31_num_bigint | same output (gate set) | 958 | 6978 | 14 | 21 |
| c32_chrono | same output | 1203 | 2339 | 18 | 20 |
| c33_clap | same output (gate set) | 1629 | 1121 | 20 | 22 |
| c34_uuid_sha2 | same output | 1077 | 2547 | 22 | 24 |
| c35_slab_lru | same output | 636 | 1034 | 20 | 19 |
| c36_syn | same output | 1770 | 2546 | 18 | 20 |
| c37_rayon | same output (gate set) | 2257 | 3815 | 22 | 26 |
| c38_crossbeam_channel | same output (gate set) | 969 | 2244 | 23 | 21 |
| c39_parking_lot | same output | 1085 | 2571 | 23 | 20 |
| c40_futures | same output (gate set) | 4012 | 3802 | 43 | 23 |
| c41_indexmap_serde | same output | 2102 | 2770 | 48 | 27 |
| c42_toml | same output | 4181 | 3375 | 27 | 29 |
| c43_rand_chacha | same output (gate set) | 2204 | 2398 | 21 | 20 |
| c44_sha1 | same output | 1068 | 2672 | 28 | 25 |
| c45_blake3 | same output (gate set) | 1088 | 2720 | 36 | 20 |
| c46_url | same output | 4360 | 4188 | 33 | 35 |
| c47_unicode_text | same output | 4228 | 3433 | 46 | 29 |
| c48_env_logger | same output (gate set) | 455 | 1072 | 23 | 19 |
| c49_tracing | BUILD failed: error: parse error: in `generic_args`: expected one of gt at /Users/eris/.cargo/registry/src/index.crates.io-1949cf8c6b5b557f/tracing-subscriber-0.3.23/src/registry/extensions.rs:142:39 (and 1 more) | | | | |
| c50_anyhow_thiserror | same output | 2042 | 3754 | 21 | 23 |
| c51_glob_walkdir | BUILD failed: error: parse error: in `generic_args`: expected one of gt at /Users/eris/.cargo/registry/src/index.crates.io-1949cf8c6b5b557f/same-file-1.0.6/src/lib.rs:389:57 | | | | |
| c52_tempfile | same output | 1461 | 3759 | 38 | 23 |
| c53_smallvec_arrayvec | same output (gate set) | 327 | 1042 | 22 | 18 |
| c54_num | same output | 1571 | 2386 | 27 | 28 |
| c55_petgraph_ordered_float | same output (gate set) | 1582 | 2231 | 21 | 19 |
| c56_http_httparse | same output (gate set) | 953 | 1848 | 22 | 22 |
| c57_flate2_miniz | same output (gate set) | 928 | 2632 | 16 | 19 |
| c58_crc_memmap | BUILD failed: error: lowering c58_crc_memmap::main: layout of crc::Crc<u32, crc::Table<{const-error}>>: Unsupported("array length") [in E_FORMAT_ARGS at byte [3628982, 3628987]] | | | | |
| c59_quick_xml | same output | 829 | 1325 | 17 | 23 |
| c60_ron_serde | same output | 3719 | 5954 | 26 | 23 |
| c61_postcard_heapless | same output | 2814 | 9186 | 21 | 26 |
| c62_ahash_dashmap | BUILD failed: error: lowering closure #181761 in ahash::random_state::get_src: unsize alloc::boxed::Box<ahash::random_state::DefaultRandomSource, alloc::alloc::Global> to alloc::boxed::Box<dyn ahash::random_state:: | | | | |
| c63_png | same output | 1666 | 3249 | 24 | 22 |
| c64_time | BUILD failed: error: lowering time::plain_date_time::{impl#8}::metadata: time::plain_date_time::{impl#8}::metadata: checker: unexpanded macro | | | | |
| c65_half_bitvec | BUILD failed: error: concorde-ty fuel: 2819856 kernel loops ran out of fuel (GPU safety rule 0), last site BND_SCAN (Nodes, budget 65536); the fuel pool of command buffer 0 (8701000 steps) is empty: one of its thre | | | | |
| c66_unicode_norm_encoding | BUILD failed: error: lowering encoding_rs::mem::convert_utf16_to_str_partial: layout of scopeguard::ScopeGuard<[u8], {closure def124005}, scopeguard::Always>: UnexpectedUnsized [in E_BLOCK at byte [9711182, 9712498 | | | | |
| c67_serde_with | BUILD failed: error: the proc-macro host stopped (signal: 5 (SIGTRAP)) at /Users/eris/Documents/Programming/Projects/Concorde/.worktrees/corpus4/crates/concorde-driver/tests/cargo/c67_serde_with/src/main.rs:6:1 | | | | |
| p01_proc_macro | same output (gate set) | 362 | 1176 | 22 | 14 |
| p01_thiserror | same output (gate set) | 1794 | 4185 | 34 | 20 |
| p02_serde_derive | same output (gate set) | 2765 | 3702 | 29 | 24 |
| p03_bytemuck | same output | 1578 | 24210 | 16 | 20 |
| p04_zerocopy | same output | 2932 | 14293 | 15 | 18 |
| p05_strum | same output | 1736 | 4251 | 16 | 22 |
| p06_derive_more | BUILD failed: error: the proc-macro host stopped (signal: 11 (SIGSEGV)) at /Users/eris/Documents/Programming/Projects/Concorde/.worktrees/corpus4/crates/concorde-driver/tests/cargo/p06_derive_more/src/main.rs:10:1  | | | | |
| p07_paste | BUILD failed: error: lowering p07_paste::main: p07_paste::main: checker: struct literal path | | | | |

## What the failures are (2026-12-13, corpus4)

Each is a compiler bug the crate exposes (the Cargo side works for all of them):

- c49_tracing, c51_glob_walkdir: a bare trait object with `+` in generic arguments (`Box<Any + 'static>`,
  `Box<error::Error + Send + Sync>`, edition 2018): the parser makes `+` after a path type a bound list only after `dyn`
  / `impl` (TYPES.md rule 440's "not done"; agent tail2's grammar work, not in main as of b751ed1).
- p06_derive_more: its macro host now compiles every function (the format parser's opaque combinators type: opaque
  environments canonicalized with the goal, TYPES.md 745-748), but stops with SIGSEGV on `#[derive(Display, From,
  IsVariant)]` of an enum (not reduced).
- c58_crc_memmap: `Crc<u32>`'s default `I = DefaultImpl` (`type DefaultImpl = Table<1>;`) is `Table<{const-error}>`:
  a const literal argument in a type alias used as a generic default loses its value (header kernels, `inst.metal`).
- c62_ahash_dashmap: `OnceBox::get_or_init(|| Box::new(Box::new(src)))`: the closure's return type is decided after
  the call `Box::new(..)` in its body fired, so the expectation does not reach the argument and the outer box is
  "unsized" (`Box<Box<D>>` to `Box<Box<dyn Tr>>`), which lowering rejects. rustc deduces the closure signature first.
- c64_time: `smart_display::padded_width_of!(..)` after `use powerfmt::smart_display::{self, ..};`: a macro path whose
  first segment is a module a `use` brought in from another crate is not followed into that crate, where `pub use
  __not_public_at_root__padded_width_of as padded_width_of;` names it ("unexpanded macro"). The expander's
  `path_crate` would follow the `use` (keyed by the `self` leaf's parent segment).
- c65_half_bitvec: concorde-ty fuel: 2.8M kernel loops ran out at `BND_SCAN` (a valid program; the type stage should
  redo with wider caps: GPU-SAFETY.md "Never a fuel error for a valid program"). Left for the GPU owners.
- c66_unicode_norm_encoding: encoding_rs `ScopeGuard<[u8], F, Always>` "UnexpectedUnsized" (not investigated).
- c67_serde_with: its macro host traps (a function it reaches failed to compile; not investigated).
- p07_paste: "struct literal path" in `main` (paste-generated `struct Point`; not investigated).

## Fixed by agent "corpus4" (TYPES.md rules 740-756, M4 `f91_*`, M10 `c14`, `c15`)

- c51_glob_walkdir, c52_tempfile, c54_num no longer crash the compiler: a file whose parse failed is left alone by the
  loader's passes (same-file's `#[cfg(test)]` module, a CPU worker's panic); a false `#[cfg]` that an expression macro's
  expansion starts with removes the call (bitflags' `FLAGS` array: "slice index starts at .. but ends at .."); an impl
  header match whose bindings are cyclic through the impl's parameters is no match (num-rational's `Mul<T> for
  &Ratio<T>` against `&?0: Mul<&?0>`: the check stage passed 10 GB). c52_tempfile and c54_num now behave like rustc's
  builds; c51 stops at the parse error of `Box<error::Error + Send + Sync>` (the bare `Tr + Send` grammar, agent tail2's).
- c46_url: icu's `subtags::script!` through `pub use subtags_script as script;` in the crate the path names; `pub use
  crate as properties;` (an import whose whole path names a module, kernel and CPU version); a block's `macro_rules!`
  visible in that block only (url's `check_invariants` `assert!`).
- c47_unicode_text: `{ size_of::<u16>() }` const arguments in item types are values (zerovec's impl headers); `<P>::Name`
  in item types through the bound of `P` (zerovec's `Tuple2ULE<<A>::ULE, <B>::ULE>`).
- c40_futures: `select!`'s projection on a variable-rooted alias is undecided, not failed; `Pin<Box<[T; N]>>` to
  `Pin<Box<[T]>>` (`JoinAll`); `futures::join!` and futures-util's `$crate::join_internal!` resolve through the crates'
  `use`s before the dependencies' exports (they were core's `join!`).
- p06_derive_more: the format parser's opaque combinators type (opaque environments canonicalized with the goal; a `dyn
  FnMut(..) -> R` binding of the supertrait `FnOnce` decides the unsized source's `Output`); its macro host now
  compiles every function, but crashes (SIGSEGV) on `#[derive(Display, From, IsVariant)]` of an enum (not reduced).
- New programs that pass: c56_http_httparse (pre-2021 `pat` fragments are `pat_param`; `m!(..);` gives the last
  statement of nested statement macros its semicolon), c57_flate2_miniz and c63_png (a header path with a leading `::`
  names an extern crate: miniz_oxide's `::core::fmt::Formatter` beside its `inflate::core` module), c59_quick_xml,
  c60_ron_serde (`extern crate serde as _serde;`'s `_serde::m!` is serde's), c61_postcard_heapless (macro path search
  bounded: it was exponential and the build never ended).

## Before

`crates/concorde-driver/tools/cargo_corpus.py --runs 1` on 2026-12-13 (agent "corpus3", work/corpus3 after merging main
91167fa): passed 54 / 69. corpus2 left 38 / 46; corpus3 added 23 programs (c37-c55, p03-p06: rayon, crossbeam-channel,
parking_lot, futures, indexmap with serde, toml, rand_chacha, sha1, blake3, url, unicode-segmentation with unicode-width
and textwrap, env_logger, tracing with tracing-subscriber, anyhow with thiserror, glob with walkdir, tempfile, smallvec
with arrayvec, num, petgraph with ordered-float, and the derives of bytemuck, zerocopy, strum and derive_more), of which
5 passed with main b1495c1 (smallvec with arrayvec too, once its program's own borrow error was fixed). Now passing that
did not: nom, toml, rand_chacha, zerocopy, blake3, petgraph with ordered-float (corpus3); libc, uuid with sha2,
parking_lot, sha1 (lower7's foreign statics, merged from main). The gate set (`--set gate`) now also builds c25_nom, c37_rayon, c43_rand_chacha, c45_blake3,
c55_petgraph_ordered_float, c53_smallvec_arrayvec and c48_env_logger.

Rerun by agent "mc1" (work/mc1 after merging main 7508bbc): passed 60 / 69. The six run-time failures run like
rustc's builds now: b05_anyhow,
c50_anyhow_thiserror, c20_regex_syntax, c21_aho_corasick, c22_regex and c38_crossbeam_channel were memory-corrupting
miscompiles (LOWER.md, "Memory-corrupting miscompiles of real crates"; TYPES.md rules 600-603). The nine left were
build failures (corpus4 took them on: see above).

Agent "tail2" (2026-12-13): c29_rand behaves like rustc's build (TYPES.md rules 721-722: rand's `impl_fill_arrays!`
lengths, getrandom's pointer constant pattern); b05_anyhow and c50_anyhow_thiserror also pass with rule 720 (a call's
arguments coerce to the inputs its expected type gives) on its own.

Fixed by agent "corpus3" (TYPES.md rules 700-705, concorde-ty FORMAT.md "Generics", EXPAND.md, AST.md): nom and toml
(identity argument lists of more than 32 parameters, placed by a scan), toml (open impl parameters ambiguous with
inference variables in the goal; `?` in a closure waits for its return type), zerocopy and rand_chacha (an opaque type's
supertrait bindings, autoderef through its `Deref` bound), blake3 (an impl header's const-item array length),
futures-util's pin-project-lite structs (an empty `vis` forwarded to another macro), petgraph (derive defaults after
bindings), ordered-float (`self.0.$method(..)`), url / unicode's displaydoc host (traits declared in a const's body; a
reference coercion waits for closures that decide their return types in phase 1).
