# Quarantined: GPU trait-solver tests

These tests run the first GPU trait-solver kernels (`quarantine/src/solve/`, `quarantine/shaders/solve_*.metal`, removed from the build). One of those kernels
has an unbounded loop: running `solver_agrees_with_rustc` hung the GPU and rebooted the user's machine twice on
2026-12-09. Cargo does not discover tests in this directory, so they cannot run by accident.

Do not move them back. The solver is being rebuilt CPU-first (see "GPU safety" in `docs/ARCHITECTURE.md`); its GPU
kernels come back only after the CPU version is proven, with loop budgets from measured maxima.

## Why it ran away (found by reading the code, not by running it)

1. `sv_defs` (`solve_prep.metal`) and `find_child` (`common.metal`) walk arena children with `c += size[c]` and no
   fuel: a node of size 0 never advances.
2. Per-thread work has no real bound. `sv_step_trait` scans up to 2048 impls, each unified for up to 1024 pops, in
   two passes, then winnows O(MAXC²). A goal waiting on children redoes it all every round. A command buffer runs
   16 rounds over up to 16K goals with no per-buffer budget. Cycle detection only fires when nothing changes, so
   chains that create fresh goals each round run all 128 rounds at full width.
3. `ginsert` retries a CAS up to 16 times (bounded, minor).

The CPU solver (`src/solve_cpu/`) measured what real workloads need: at most 92 steps per root goal, queue depth
18, 14 rounds. The next GPU kernel derives its budgets from such numbers.
