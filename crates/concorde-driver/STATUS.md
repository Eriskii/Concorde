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

Open, in order of expected gain:

1. Flatten on the GPU (`concorde-check/src/prep/flatten.rs`): count, scan, emit per node; kernel-shaped twin first.
2. Macro calls inside bodies (`expand_in_bodies`) on the GPU rule backend (`concorde-expand/src/gpu.rs`).
3. Lowering: deduplicate generic instances across the 8 shards, better shard balance (`concorde-lower` worklist,
   shards, merge).
