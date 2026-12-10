# Driver: status of the body pipeline and lowering's top level

Working notes for whoever continues the "allstd" area: the front's body step (`concorde-front/src/bodies.rs`,
`early.rs`), the body side of `concorde-expand`, `concorde-syntax`, prep (`concorde-check/src/prep/bodies.rs`,
`flatten.rs`) and lowering's top level (`concorde-lower/src/{worklist,shards,merge,canon}.rs`). Numbers are std hello
world (`concorde scoreboard`), release build, on a machine shared with three other agents: GPU numbers in particular
swing by 2x when another process holds or shares the GPU (it shows as front `ctx`, the wait for the context).

## Checking that a change keeps the output

- `CONCORDE_BODY_HASH=1`: hashes of the expander's tokens, source, symbols, arena, body roots, hygiene contexts and
  expansions (printed by prep). Must be identical across runs and across the modes below.
- Modes that must give the same hashes and the same executable: `CONCORDE_EARLY_PARSE=0` (no early body batch),
  `CONCORDE_BODY_PARSE=cpu` (CPU twin of the GPU body parser), `CONCORDE_STAGE_SERIAL=1` (serial staging).
- Executable bytes: `concorde scoreboard hello.rs -o <same path>` twice, `shasum` (the code signature names the file).
- M1 30/30 (`tests/run_m1.py`), the oracle (AGENT-RULES.md) when front output changes.

## Where things stand (2026-12-10, second round)

After prog's M2 merge (compile-time const evaluation) lowering std hello took ~155-175 ms instead of ~50-75. Causes and
fixes, in order of size:

| step | before | after | how |
| ---- | ------ | ----- | --- |
| const evaluation | 1,853 evaluations, 105 ms of thread time serially; one of 8 shards spent 85 ms in 1,374 of them: the 30 `{ AO::Relaxed }` anonymous consts of every `atomic_compare_exchange::<T>` instance, each with a new scratch module (Metal buffers) and an 8 MiB interpreter stack (~45 us to allocate and free, VM work contended between shards) | 479 evaluations, 3.5 ms (635 and 5.9 ms over 8 shards) | `ceval.rs`: an anonymous const whose subtree mentions no generic parameter, anonymous const, const parameter or closure is keyed without its owner's arguments; scratch modules and stacks are pooled per `Cx` (`Scratch`; `State::with_stack`/`take_stack` in `interp.rs`); a lowerer panic inside an evaluation restores the shard's state |
| shard setup | `Solver::new` copied all 8,293 param envs (483k clauses): 5.0 ms per shard, and the checker's "solver copies" 66-68 ms summed | 2.3 ms per shard; solver copies 7-9 ms summed | `concorde-ty` `solve_cpu`: the world's envs are read in place (`env_clauses(world, own, id)`), a solver keeps only its own additions |
| merge | planned after the last shard: 8-9 ms | planned shard by shard as they finish (`Merger::add`), written at the end (`Merger::finish`): 3.5-4.7 ms after the last shard | `merge.rs`, `shards.rs`; imports by name in a map; keys moved, not cloned; each shard forks the base in its own thread |
| phase A | 10-12 ms serial before phase B | beside the shards, on the driver's thread (14-20 ms there, off the critical path) | `shards.rs` `phase_b`: phase A and the shards start from the same state; the merge seeds phase A's keys and statics first (3,941 functions lowered twice and kept once, was 1,499) |
| large-frame retry | a retry that panicked left the 3.5 KiB small-slot reserve on for the rest of the context: later functions' slots did not fit their fields, the back end rejected them, and which ones depended on order (2,096 rejected with 8 shards, 2,687 serially) | 1,647 either way (1,610 call symbols libSystem lacks); serial and sharded lowering now give the same roots, functions and ops | `fx.rs` `lower_key` (prog's file, a small fix); codegen needs fewer passes |
| shard balance | equal typed-node ranges: the std range took 1.75x the mean | a root also weighs the nodes of the distinct generic fns it calls: 1.42-1.47x | `shards.rs` `partition` (weights on the lowering threads, 1.2-1.9 ms "jobs ready") |
| codegen stage | 75-110 ms: between back-end runs (~5-7 ms each) every rejected op (1,178) scanned all 54k functions twice for its own (~70 ms); 2,456 libSystem lookups on one thread (19 ms; 2,309 miss, ~8 us each) | 22-29 ms | `driver/codegen.rs`: function starts sorted once per run, binary search; lookups on 8 threads; the scoreboard shows the import check and each back-end run |
| line starts | each context scanned every file it made a `Location` for byte by byte: 1.3-6.3 MB, 0.7-7.3 ms per shard | eight bytes per step: 0.35-1.2 ms | `caller.rs` `newlines` (prog's file; unit test against the byte scan) |
| late body parse | one GPU batch of the 757k late tokens: ~13 ms wall, 9 ms of GPU (depth of the longest units) | the longest pieces (30% of the tokens, `CONCORDE_LATE_CPU` in percent) on the CPU twin while the GPU parses the rest: GPU 4.6 ms, 7.9-9.5 ms wall; the round's parse 22-23 -> 17-19 ms | `concorde-front/src/early.rs` (three parts assembled piece by piece; identical arena and executable at every share) |

Main (ff3b837) against this branch, medians of 5 interleaved runs (min in brackets), load average 7-16:

| stage | main | this branch |
| ----- | ---- | ----------- |
| lower | 155.3 [150.0] | 56.8 [55.3] |
| lower: phase A | 20.6 [19.0] (serial) | 14-20 (beside phase B) |
| lower: phase B | 132.8 [128.0] | 56.1 [54.7] |
| largest shard / mean shard | 113-121 / 45-50 ms (2.4-2.6x) | 45-46 / 31 ms (1.42-1.47x) |
| type check (CPU; fewer solver copies) | 109.2 [107.3] | 98.2 [96.5] |
| codegen + link + sign | 143.1 [138.2] | 80.7 [79.8]; 22-29 after the codegen fix (below) |
| total | 772.8 [657.7] | 483.5 [476.7] |

Outputs: deterministic run to run for a given shard count; serial lowering (`CONCORDE_LOWER_SHARDS=1`) gives the same
roots, functions, ops and stubs as 8 shards (layout and the text of a few order-dependent error messages differ: see
open item 7). Check with `concorde scoreboard -o <fixed path>` and `shasum` (the code signature names the file).

### The previous round (2026-12-10), for reference

Roots owned by one shard (60,410 -> 53,306 functions lowered), the ADT table built during the type check, `macro_rules!`
calls in bodies planned on the pool, the `format_args!` width fix, and the early GPU body batch (the bodies of files
linked at `Expander::start`). `CONCORDE_FRONT_ROUNDS=1` prints each body round's parts and the early batch's stats;
`CONCORDE_LOWER_TRACE=1` prints each shard (roots, functions, ops, other shards' roots called, setup and time), phase
A's end, the last shard's end and the merge, and the functions left out of the merge by class.

The first body round, measured then (one run, loaded): stage 11.5 (leaf loop 2, deferred template plans 1.7, derived
bodies 5.5 = text 2.3 + lex 2.3 + serial adds 1.4, write 3), parse 24 (GPU 18, upload 1, copy-out 2.5), attach 4.5,
rules 6.5, builtins 4.2, parsing macro outputs 9.4 (13 dependent rounds: 3.9, 2.3, 2.2, then small), link 1.3 ms.

## Open, with what was measured

1. **The prep "bodies" stage is bounded by the param-env build, not by flatten.** The env table
   (`concorde_check::gpu::env::build`, gpucheck's) runs on threads alongside `prepare_batch` and takes ~39 ms;
   `prepare_batch` takes ~30 (flatten 22-24 of it). Moving flatten to the GPU saves no wall time until the env build is
   faster or moves. Flatten on the GPU is therefore not started. Its shape (from the previous round): the front's splice
   (`concorde-front/src/splice/body.rs`) already emits every body into the GPU-resident merged arena with macros
   replaced by their expansions; flatten from there is a per-node filter (cut items, `assert_unsafe_precondition` and
   UB-check statements, children of unexpanded macros), a scan for positions, synthetic `FN`/`PARAMS` nodes, and a CPU
   pass for literals, tuple fields and `$crate`. It only pays if the checker takes flat columns instead of 54k `Body`
   values (materializing them costs 11-12 ms on 8 threads): an interface to agree with gpucheck.
2. **The late part of the body parse.** The early batch hides 55% of the tokens; the rest (13,480 deferred template
   bodies, 2,985 derived bodies, 6,675 bodies of files linked by expansion) is now split between the GPU and the CPU
   twin (above), ~8-9 ms wall. Next: a second speculative batch during item expansion for the deferred bodies known by
   then, transcribed into a scratch buffer and reused when the staged piece's tokens are equal. The share (30%) was
   picked under load from 0/15/25/30/35/40/50% runs; it trades CPU contention against GPU contention.
3. **Derived bodies in staging (5.5 ms):** derives produce text that is lexed again (`lex_derived`); emitting tokens
   directly would remove the text and the lexer call.
4. **Shard balance.** Shards are now 1.42-1.47x the mean (the std range is still the largest). Per-root costs are lumpy:
   a root pays for the generic instances it is the first in its shard to need, so no per-root feature predicts them
   well (offline: ideal contiguous cut ~37.6 ms of attributed cost per shard; node counts 69; nodes x per-crate cost
   factor 50; direct generic callee keys did not correlate with shard times at all). More shards cost warm-up rather
   than setup now: 24 shards summed ~337 ms of thread time against ~270 for 8 (cold layout and solver caches,
   ~4 ms per extra shard), and their output differs per count. What would remove the imbalance: lowering generic
   instances in rounds across shards, deduplicated by canonical key (also removes the ~3.9k functions lowered twice),
   which needs keys re-interned from one shard's interner into another's. 8, 10 and 12 shards on 8 threads, 5
   interleaved runs at load 11-24: lower 70.9 / 69.4 / 66.3 ms median, inside the noise; 8 stays. A phase-B shard
   cannot skip what phase A lowers without making its module (data, rodata, ids) depend on timing.
5. **Lowering on the GPU:** designed in `docs/LOWER.md` ("GPU lowering"), with the per-activity profile. The CPU twin of
   the simplest kinds waits until prog's expression rules settle (it must reproduce the lowerer's slot and block
   numbering for an equality test to mean anything).
6. Builtins in bodies (4.2 ms serial: they intern symbols and add source text in node order) and the macro-output
   parse (9.4 ms in 13 dependent rounds, the biggest 260k tokens on the CPU pool) are what remains of the macro side.
7. **Order-dependent error messages in const evaluation / layouts** (prog's area): `fix_shapes` marks a type seen before
   evaluating its fields' array lengths, so the first failure reports the evaluation error and later ones report
   `Unsupported("array length")` from the layout; serial and sharded lowering differ in those texts only (6 stubs).
   Not a codegen difference, but it means a context's cache state can still change messages.
8. **Imports of core_arch intrinsics** (prog's area): 2,309 of the 2,456 imports are core_arch/SVE `extern "unadjusted"`
   functions imported by their Rust name (`__svclz_s64_m`, `__vmul_p8`; their `link_name` is an LLVM intrinsic), so
   1,610 functions are lowered only to be stubbed by the driver, and the driver spends 8-13 ms looking the names up.
   Recognizing them in lowering (unsupported intrinsics, stubbed there) would remove both.
