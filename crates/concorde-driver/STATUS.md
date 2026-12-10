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

## Where things stand (2026-12-10)

| step | before | after | how |
| ---- | ------ | ----- | --- |
| lowering phase B: other shards' roots | each shard lowered every non-generic fn its roots call: 60,410 functions lowered for 51,251 kept, 9,160 duplicates | a root is lowered only by its owner; callers declare it (`FnRec::ext`) and the merge points calls at the owner's copy: 53,306 lowered, 2,056 duplicates (generic instances) | `cx.rs` `owners`, `shards.rs`, `merge.rs`; shards done 54.6 -> 44.5 ms (medians of 10 interleaved runs) |
| lowering's ADT table | 12-13 ms at the start of lowering | built on a thread during the type check (`Env::adts`, `HeaderCx::with_adts`) | `pipeline.rs`; 'layout tables' 13 -> 1.7 ms |
| `macro_rules!` calls in bodies | serial, 6.5 ms | planned on the pool with predicted context bases, committed in node order (`driver/calls.rs`); a wrong prediction plans again (at most `PLAN_CHUNK`) | modest under load (rules 9.0-10.0 vs 9.8-13.1 ms); byte-identical |
| `format_args!` widths | `{:02x}` failed ("unknown format trait `2x`"): 18 calls, 15 bodies | fixed (`builtins/format.rs`) | 15,478 calls expand, 48,511 bodies check clean; oracle 10,225 / 98.61% / 795 |
| body parse | one GPU batch in the first body round (~24 ms, latency-bound) | the bodies of files linked at `Expander::start` (29,848 leaves, 942k tokens) are committed as a GPU batch before item expansion and taken by the first round; the rest (757k tokens) is parsed then; assembled per piece into the arena (`early.rs`) | front 'bodies' 91-107 vs 98-139 ms in interleaved pairs (heavy GPU contention); early start 2.4-3.2 ms, wait 0.5-1 ms |

Main (1ffd071) against this branch, medians of 9 interleaved runs (min in brackets), no GPU-lock waits in that set
but heavy GPU sharing (the type check, GPU-bound, swings by +-50 ms and dominates the total):

| stage | main | this branch |
| ----- | ---- | ----------- |
| front | 266.9 [251.5] | 254.3 [243.3] |
| front: expand (now includes the early batch's start) | 31.6 [31.1] | 35.5 [33.2] |
| front: bodies | 102.0 [84.0] | 79.7 [73.6] |
| bodies stage (bounded by the param-env build) | 42.6 [40.0] | 43.2 [41.6] |
| lower | 75.6 [66.5] | 51.6 [48.4] |
| lower: layout tables | 13.6 [12.9] | 1.4 [1.1] |
| lower: phase B | 60.8 [50.5] | 49.6 [46.2] |
| type check (not this area) | 314.7 [253.2] | 300.8 [257.1] |
| total | 730.7 [663.3] | 742.2 [643.7] |

`CONCORDE_FRONT_ROUNDS=1` prints each body round's parts (stage, parse, attach, item rounds, rules, builtins, parsing
the macro outputs, linking) and the early batch's stats. `CONCORDE_LOWER_TRACE=1` prints each shard (index, roots,
functions, ops, other shards' roots called, time) and the functions left out of the merge by class.

The first body round, before this round's work (one run, loaded): stage 11.5 (leaf loop 2, deferred template plans
1.7, derived bodies 5.5 = text 2.3 + lex 2.3 + serial adds 1.4, write 3), parse 24 (GPU 18, upload 1, copy-out 2.5),
attach 4.5, rules 6.5, builtins 4.2, parsing macro outputs 9.4 (13 dependent rounds: 3.9, 2.3, 2.2, then small), link
1.3 ms.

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
2. **The late part of the body parse.** The early batch hides 55% of the tokens, but the rest (13,480 deferred
   template bodies, 2,985 derived bodies, 6,675 bodies of files linked by expansion) still takes 14-27 ms of GPU time
   (latency-bound: depth, not size). Ideas: a second speculative batch during item expansion for the deferred bodies
   known by then, transcribed into a scratch buffer and reused when the staged piece's tokens are equal; or parse the
   late pieces' bodies on the CPU twin concurrently with the GPU batch (they are independent units).
3. **Derived bodies in staging (5.5 ms):** derives produce text that is lexed again (`lex_derived`); emitting tokens
   directly would remove the text and the lexer call.
4. **Shard balance.** Shards are 10-34 ms; the std range is the heaviest (generic instances: 21 of its 40 ms). Weights
   by body size plus the body sizes of distinct generic callees, and 12-24 shards with any schedule, were simulated from
   measured shard times (12 shards: makespan ~31 vs ~38 ms) but are not faster in wall time, because each shard's setup
   costs ~4.3-6.5 ms: `Solver::new` copies every param env (`World::envs`, 8,293 envs, 488k clauses; ~3.6 ms), the
   interner clone ~1.7 ms, the ADT table clone ~0.8 ms. A solver that reads the base envs from the `World` and keeps
   only its own additions (16 uses of `envs`/`def_envs` in `concorde-ty/src/solve_cpu`, gpucheck's) would make more
   shards cheap and would also save each checker worker the same copy. Output must stay a function of the shard count.
5. **Lowering on the GPU:** designed in `docs/LOWER.md` ("GPU lowering"), with the per-activity profile. The CPU twin of
   the simplest kinds waits until prog's expression rules settle (it must reproduce the lowerer's slot and block
   numbering for an equality test to mean anything).
6. Builtins in bodies (4.2 ms serial: they intern symbols and add source text in node order) and the macro-output
   parse (9.4 ms in 13 dependent rounds, the biggest 260k tokens on the CPU pool) are what remains of the macro side.
