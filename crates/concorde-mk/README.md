# concorde-mk: megakernel feasibility probes

What CPU/GPU communication this machine can do while a kernel runs, measured. The findings, the recommendation and
the safety design are in `docs/MEGAKERNEL.md`; this crate is how to rerun them. Nothing here is wired into a compiler
stage yet; `src/stage.rs` is the stage interpreter's core (a library: programs of kernels and GPU-checked loops,
run in leases, with a CPU twin; docs/MEGAKERNEL.md "The stage interpreter").

Every probe kernel is bounded by construction (`src/budget.rs`: fuel on every loop, a polling step charged 1 us,
leases of at most 25 ms, the worst case checked before every commit), every wait is watched by concorde-gpu's guard,
and every example refuses to start while the GPU tripwire is set. Run one at a time, first with
`CONCORDE_GPU_MAX_MS=100`, and check `ls "${TMPDIR}concorde-gpu.tripped"` before and after.

| example | probe | what it prints |
| --- | --- | --- |
| `mk_base` | 1 | a tiny command buffer from commit to the CPU knowing it is done: `waitUntilCompleted`, a completed handler, spinning on the kernel's last store, spinning on the status; raw and through `CommandBatch`; `awake=1` with the keep-awake lease |
| `mk_live` | 2, 3 | whether a running kernel sees CPU writes and the CPU sees a running kernel's writes, per shader variant (`src/live.rs`) and buffer kind (`rig::Mem`); `tick=1` adds a second queue committing tiny buffers |
| `mk_chain` | 4 | event-gated work committed ahead: a command buffer per step, one buffer of gated encoders, Metal 4 queue-level waits; `awake=1` |
| `mk_resident` | 5 | threadgroups alive at once (256 and 1,024 threads; 0, 16, 32 KiB), then a fueled grid barrier at and past that number |
| `mk_vm` | 6 | the tiny VM's cost per instruction and per cross-core wait, against dependent dispatches and command buffers; the VM without its fences or `coherent(device)` |
| `mk_clock` | 7 | whether the keep-awake lease holds the clocks up like the boot's pump |
| `mk_hybrid` | - | the hybrid runtime prototype (`src/hybrid.rs`): random graphs split between CPU workers and GPU leases, against the twin, per CPU share and layout, with and without the keep-awake lease |
| `mk_msl` | - | which memory-model features the OS's Metal compiler accepts (compile only) |

```
export PATH="$(dirname $(rustup which cargo)):$PATH"
CONCORDE_GPU_MAX_MS=100 cargo run --release -p concorde-mk --example mk_base -- runs=300 awake=1
cargo test --release -p concorde-mk -- --test-threads=1
```

`tests/vm.rs` checks the VM against its CPU twin (`vm::Program::run_cpu`) on chains and random graphs in both
schedules (per-core streams and one claimed queue), that the twin equals plain sequential evaluation, and that a
deadlock ends on fuel on both. `tests/hybrid.rs` checks the hybrid runtime against sequential evaluation, including
leases that run out of fuel and are relaunched. `tests/stage.rs` checks the stage interpreter against its CPU twin,
in one lease and across many. `base::Awake` is the keep-awake lease: a one-thread kernel kept
running on a queue of its own while its handle lives.
