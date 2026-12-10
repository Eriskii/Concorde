# Driver: status of the bodies stage

Working notes for whoever continues the "bodies" stage of `concorde build` (`prep::prepare_batch`, called from
`pipeline.rs`). Numbers are std hello world (`concorde scoreboard`), release build, medians of a few runs on a machine
shared with other agents.

Goal: the bodies stage (parse, expand, flatten, resolve every body of the std graph) from ~200 ms to tens of ms, on the
GPU. Outputs must stay identical: check with `CONCORDE_BODY_HASH=1` (hashes of the expander's tokens, source, symbols,
arena and body roots after the parse and after expansion) and compare the scoreboard counts and the executable bytes
(same `-o` path: the code signature names the file).

| step | before | after | how |
| ---- | ------ | ----- | --- |
| stage tokens (transcribe deferred bodies) | 81 ms serial | 11-12 ms | `concorde-expand/src/driver/stage.rs`; twin `stage_bodies_serial` (`CONCORDE_STAGE_SERIAL=1`), `tests/defer.rs` |
| parse bodies [gpu] | 38 ms (7 batches) | 25.8 ms (1 batch) | `concorde-syntax/src/deep.rs`: trees, units pass and nested body passes in one batch, buffers allocated and made resident during staging (`Parser::frag_scratch`); `CONCORDE_DEEP_PASSES=0` is the old path; `tests/frags.rs`, `examples/body_parse.rs` (all std bodies, GPU == CPU) |

Since main 57ecb4f the front parses and expands every body (`Options::bodies`, `concorde-front/src/bodies.rs`), so
prep's parse steps read 0 ms. The front's body rounds use the same batch path: `plan_stage`, `frag_scratch`,
`write_stage`, one `GpuSyn` call, `attach_bodies`, `expand_in_bodies`; rounds under 64k tokens (the nested ones) parse
on the CPU twin. Front "bodies": 93.8 -> 71.0 ms (first round 85.7 -> 62.8 ms; one run each, loaded machine).

The parse's GPU time itself is ~18-20 ms, latency-bound in the interpreter (level 0 ~4 ms, then ~2, 1.8, 1.6, 1.4,
1 ms); threadgroup sizes 128/512/1024 were measured and are not better than 256.

| attribute diagnostics + flatten | 28-34 ms | 22 ms | each body's 14 columns reserved ahead (`prep/flatten.rs`) |
| lowering output | 55,393 functions, 12.49 MB | 48,536 / 10.64 MB (pre-merge), 51,251 / 11.59 MB (after main 57ecb4f) | instances several shards lowered kept once (`concorde-lower/src/canon.rs`, `merge.rs`) |

Open, with what was measured:

1. **Flatten on the GPU.** Not started. Two findings shape it: materializing the 54k `Body` values (14 `Vec`s each)
   costs 11-12 ms on 8 threads by itself (cloning the finished 1.56M nodes), so a kernel only pays if the checker
   takes flat columns; and the front's splice (`concorde-front/src/splice/body.rs`) already emits every body into the
   GPU-resident merged arena with macros replaced by their expansion roots and the `m!(..);` fix-up done. Flatten from
   that arena is a per-node filter (cut items, `assert_unsafe_precondition` and UB-check statements, children of
   unexpanded macros: a difference array and a prefix sum), a scan for positions (sizes `P[end] - P[start]`,
   parents through `World::merged_old`), synthetic `FN`/`PARAMS` nodes, and a CPU pass for literals, tuple fields and
   `$crate` payloads. Its twin must equal `flatten_fn`/`flatten_const` on every std body.
2. **Macro calls inside bodies** (front, first round): builtins 3.6 ms (7,643), `macro_rules!` 5.7 ms (7,898), parsing
   the outputs 8.7 ms (CPU parser; the biggest round is 260k tokens, too small for the GPU call's fixed cost), linking
   1.3 ms. Planning the `macro_rules!` calls on the pool (as `jobs.rs` does for items) must keep hygiene contexts,
   symbols and source text in node order: builtins allocate contexts, intern symbols and add text as they go.
3. **Shard balance.** Shards take 10.6-32.8 ms; the slowest is std-heavy (3,430 roots, 8,653 functions). 10, 12, 14,
   16, 24 shards were measured: 12 is at best within noise of 8 (with the dedup the merged module is the same for 8 and
   12). A better weight needs an estimate of each root's instance work.
4. Timing note: other agents' processes hold the GPU lock for seconds at times; it shows up as front `ctx` (the wait
   for the context). Discard such runs.
