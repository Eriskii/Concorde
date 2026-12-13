# Cargo corpus results

`crates/concorde-driver/tools/cargo_corpus.py --runs 1` on 2026-12-13 (agent "corpus2", work/corpus2 b271d75): passed
38 / 46 (31 / 46 before, p01_proc_macro counted: thiserror, serde with serde_derive, serde_json, clap's builder, num-bigint, tinyvec, sha2's
field types and the proc-macro quote regressions fixed). The gate set (`--set gate`) now also builds p01_thiserror,
p02_serde_derive, c30_serde_json, c33_clap, c31_num_bigint and c18_tinyvec.

Wall ms of `cargo build` (a clean build; a no-op rebuild), one run each, measured while other agents shared the machine
(several Concorde builds may have waited for the GPU lock). Concorde compiles the whole std graph in every program build
by design (a program with proc macros also compiles it for its macro host); rustc links its prebuilt std.

| program | result | rustc clean | concorde clean | rustc no-op | concorde no-op |
|---|---|---:|---:|---:|---:|
| b01_build_script | same output | 286 | 737 | 13 | 14 |
| b02_crc32fast | same output | 722 | 758 | 29 | 17 |
| b03_num_traits | same output | 686 | 717 | 19 | 23 |
| b04_memoffset | same output | 391 | 791 | 17 | 19 |
| b07_crossbeam_utils | same output | 570 | 776 | 23 | 19 |
| c01_itoa | same output | 241 | 333 | 23 | 19 |
| c02_ryu | same output | 215 | 375 | 18 | 18 |
| c03_memchr | same output | 451 | 349 | 18 | 18 |
| c04_smallvec | same output | 292 | 289 | 19 | 19 |
| c05_bitflags | same output | 300 | 294 | 21 | 20 |
| c06_either | same output | 288 | 290 | 25 | 18 |
| c07_arrayvec | same output | 246 | 345 | 22 | 18 |
| c08_fastrand | same output | 283 | 321 | 18 | 19 |
| c09_semver | same output | 386 | 464 | 22 | 21 |
| c10_hashbrown | same output | 747 | 488 | 18 | 22 |
| c11_small_crates | same output | 231 | 396 | 27 | 23 |
| c12_hex_base64 | same output | 383 | 582 | 55 | 21 |
| c13_byteorder | same output | 298 | 404 | 28 | 22 |
| c14_strsim_heck | same output | 333 | 380 | 22 | 22 |
| c15_unicode | same output | 490 | 558 | 21 | 21 |
| c16_once_cell_lazy_static | same output | 435 | 494 | 22 | 21 |
| c17_indexmap | same output | 835 | 339 | 42 | 20 |
| c18_tinyvec | same output | 434 | 467 | 18 | 21 |
| c19_hashers | same output | 373 | 518 | 28 | 20 |
| c23_percent_encoding | same output | 292 | 491 | 21 | 19 |
| c24_humantime | same output | 288 | 325 | 19 | 19 |
| c26_log | same output | 249 | 392 | 17 | 20 |
| c27_itertools | same output | 979 | 345 | 23 | 20 |
| c28_bytes | same output | 437 | 393 | 18 | 20 |
| c30_serde_json | same output | 1684 | 1267 | 20 | 22 |
| c31_num_bigint | same output | 1263 | 724 | 21 | 21 |
| c32_chrono | same output | 1105 | 867 | 21 | 22 |
| c33_clap | same output | 1587 | 330 | 22 | 22 |
| c35_slab_lru | same output | 574 | 340 | 22 | 20 |
| c36_syn | same output | 1549 | 980 | 34 | 23 |
| p01_proc_macro | same output | 343 | 494 | 15 | 18 |
| p01_thiserror | same output | 1776 | 1465 | 29 | 23 |
| p02_serde_derive | same output | 2648 | 2390 | 22 | 24 |
| b05_anyhow | same output (mc1) | 510 | 4329 | 23 | 19 |
| b06_libc | BUILD failed: error: lowering libc::unix::bsd::apple::{extern#0}::mach_task_self_: no body for libc::unix::bsd::apple::{extern#0}::mach_task_self_ | | | | |
| c20_regex_syntax | same output (mc1) | 1010 | 2183 | 15 | 21 |
| c21_aho_corasick | same output (mc1) | 878 | 2486 | 17 | 19 |
| c22_regex | same output (mc1) | 1953 | 2198 | 15 | 18 |
| c25_nom | BUILD failed: error: lowering tables still overflow after 4 retries | | | | |
| c29_rand | BUILD failed (mc1 rerun): error: lowering rand::rng::Rng::fill: cannot resolve rand::rng::Fill::try_fill <[u8; 8], rand::rngs::std::StdRng> | | | | |
| c34_uuid_sha2 | BUILD failed: error: lowering libc::unix::bsd::apple::{extern#0}::mach_task_self_: no body for libc::unix::bsd::apple::{extern#0}::mach_task_self_ | | | | |

Rerun by agent "mc1" on 2026-12-13 (work/mc1 e0526a8, main 92bd3c4 merged): passed 44 / 46. b05_anyhow (which builds
since tail1's fragment fixes), c20_regex_syntax, c21_aho_corasick and c22_regex run like rustc's builds (their rows
above are from that run: one clean build each, under load). The four were memory-corrupting miscompiles (LOWER.md,
"Memory-corrupting miscompiles of real crates"): a by-value method receiver that is a part of a local was no move of
that part (aho-corasick's `self.start_bytes = self.start_bytes.ascii_case_insensitive(yes)` freed a `Vec` twice), and
three checker rules (TYPES.md 600-602: `mem::replace(&mut x.ast, ..)` through a `Box` field in regex-syntax, a raw
pointer coercion of two unknown pointees in anyhow's `object_ref`). Left: c25_nom (tables overflow) and c29_rand (now
`Fill::try_fill` for `[u8; 8]` is not resolved), both build errors.

## What the failures are (2026-12-13, b271d75)

Each is a compiler bug the crate exposes (the Cargo side works for all of them):

- b06_libc, c34_uuid_sha2 (and c29_rand's libc): libc's `mach_task_self()` reads the foreign static
  `mach_task_self_` (`extern { static mut mach_task_self_: mach_port_t; }`): lowering gives a static its own data and
  lowers its initializer ("no body for .."); a foreign static needs a data import (a bind fixup of an 8-byte slot in
  `__DATA` to the imported symbol, read through it). Before it, libc stopped at names of `crate::types`, a `mod
  types;` that libc's `prelude!()` macro declares (fixed: macro-written module files are loaded, EXPAND.md).
- c29_rand: rand 0.8's `float_impls!` writes `1 as $u_scalar << precision` with `$u_scalar:ty`: a plain path type is
  substituted without an invisible group, so the parser reads `u64 <<` as generic arguments ("in `ty`: expected one
  of gt"). rustc's interpolated `ty` ends the cast's type there (`plan/wrap.rs` `wrap_for`, which has a GPU twin in
  `plan.metal`).
- b05_anyhow: "unexpanded macro" in `parse` (`ensure!`, which anyhow defines through `__ensure![ #[macro_export]
  macro_rules! ensure { .. } ]`, an `$ensure:item` fragment, and whose arms call the `__parse_ensure!` tt-muncher);
  not reduced yet.
- c25_nom: "lowering tables still overflow after 4 retries" (the header type lowering's tables; `CONCORDE_TY_DEBUG=1`
  prints which); not investigated.
- c21_aho_corasick: the DFA that `build_auto` puts in an `Arc<dyn AcAutomaton>` reads correctly there (start state
  112) and as zeroes right after the caller's `match self.kind { None => self.build_auto(nfa), .. }`
  (`InvalidInputUnanchored`); builds with tracing added behave differently (a trap right after the first print), so
  it looks like a miscompile that corrupts memory (a drop of the moved `nfa`, a stack slot reused) rather than a
  type error; the reductions tried (unsizing in returned tuples, conditional moves into `Arc::new` in match arms,
  supertrait dispatch through `Arc<dyn AcAutomaton>`) all pass.
- c20_regex_syntax, c22_regex: SIGSEGV at run time, not reduced yet (regex uses aho-corasick).

Fixed by agent "corpus2" (TYPES.md rules 560-574, the body resolver's module scope in concorde-resolve FORMAT.md,
EXPAND.md): thiserror (a slice pattern's length decides `last_chunk::<N>`, bool const arguments of quote's
`HasIterator`, a `mod` declared in a fn body as a scope of its own, patterns under a peeled reference wait for their
type), num-bigint (`#[test]` fns removed outside `cfg(test)`, `T::from` takes the where-clause's `NumCast`), clap
(nested argument-position `impl Trait`, methods of a type parameter's where-clauses before other traits in scope,
arguments an obligation selects, phase-1 coercions decided in order), sha2's field types (aliases of arrays), serde
and serde_derive (array-ref `if` arms against their expectation, `f as fn(_) -> _`, `?` deciding its error type through
`From`), tinyvec (projection bindings normalized), proc_macro's `quote!` through `use proc_macro::*;` and nested
`quote!` repetitions (tests/ui proc-macro/quote/basic.rs, macro-quote-cond.rs, crate-var.rs, macros/proc_macro.rs).
The earlier agent "corpus" fixed the items its section listed (rules 460-466).
