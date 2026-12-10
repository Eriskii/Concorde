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

Open, in order of expected gain:

1. Body parse in one GPU command buffer (`concorde-syntax/src/frags.rs`, `bodies.rs`): queue nested bodies straight
   from the record pool as further levels, relocate once, and reuse/prewarm the scratch buffers.
2. Flatten on the GPU (`concorde-check/src/prep/flatten.rs`): count, scan, emit per node; kernel-shaped twin first.
3. Macro calls inside bodies (`expand_in_bodies`) on the GPU rule backend (`concorde-expand/src/gpu.rs`).
4. Lowering: deduplicate generic instances across the 8 shards, better shard balance (`concorde-lower` worklist,
   shards, merge).
