# Concorde agent rules (read all of this before doing anything)

You are one of several Opus agents working in parallel on Concorde: a Rust compiler with rustc 1.99.1 semantics that
runs on the GPU (Metal, Apple M5 Pro, macOS ARM64, Mach-O output). The main checkout is
`/Users/eris/Documents/Programming/Projects/Concorde`. Do NOT touch it or the other agents' worktrees. You work only
in your own git worktree, `.worktrees/<name>` inside the main checkout, on its branch `work/<name>`. Commit there in
small, review-quality commits with plain messages (no attribution or Co-Authored-By lines). Never push, merge, rebase
onto main, or switch branches. **Never use `git stash`:** all worktrees share one stash, and on 2026-12-12 two agents'
concurrent stash push/pop swapped their uncommitted changes. To set work aside, make a temporary commit on your branch
or save `git diff` to a file in your scratch directory. The lead reviews your commits and merges them into main.

## The goal, in the user's words

- "rust in, program out, fast as fucking possible."
- "It needs to actually compile everything and do so quickly, and just compiling less stuff is not a valid answer."
- "and it needs to be using the GPU."

Read `docs/ARCHITECTURE.md` first (especially "The metric", "Speed strategy", "GPU safety"), then the docs for your
area (`docs/MIDDLE.md`, `docs/TYPES.md`, `docs/LOWER.md`, `docs/SPEED.md`, crate `FORMAT.md`s).

- **Everything:** every run compiles all crates the program links, the way `cargo -Zbuild-std` does. For a std
  program that is the whole std graph `concorde-load` already lists, including `core_arch` and `core_simd`. Every
  body is parsed, expanded, resolved and type-checked. Every non-generic function is lowered and code-generated, plus
  all generic instances that are needed. Never skip work for unreached code. Never reuse results across runs (no
  daemon, no prebuilt std image, no on-disk caches of compiler results).
- **Correct:** the produced program behaves exactly like rustc 1.99.1's build of it (stdout, exit code, panics,
  drop order). Internals may differ freely.
- **GPU first:** per-body and per-item stages run as Metal compute kernels where the GPU wins. CPU code is Rust only
  (never MSL compiled as C++). A CPU version exists as the twin each kernel is tested against (rule 0), and for
  serial glue.

## GPU safety

Runaway kernels rebooted the user's machine three times (2026-12-09 twice, 2026-12-11 once). These rules are
non-negotiable.

0. **Never run an unproven kernel.**
   - Write the stage first in Rust on the CPU, in kernel shape: flat arrays, one "thread" per loop iteration,
     explicitly bounded loops.
   - It must terminate on every input, the full std graph included, with measured per-thread iteration maxima.
   - Only then write the Metal kernel. Bound every loop with fuel derived from those maxima (`concorde_gpu::safety`
     has the step-cost model and `FUEL_MSL`). On overflow, write a status word; never write a `while` that relies only
     on convergence.
   - First GPU runs use tiny inputs and `CONCORDE_GPU_MAX_MS=100`.
   - A test checks that the GPU result equals the CPU twin's.
1. **Check for the tripwire before and after every GPU run:** `ls "${TMPDIR}concorde-gpu.tripped"`. If it exists, or
   any process of yours aborts from the GPU watchdog:
   - Stop all GPU work immediately and do not retry anything that touches the GPU.
   - Do not delete the file.
   - Finish only CPU-side work, then report exactly what ran.
2. **Keep each command buffer's worst case well under 100 ms of GPU time,** by construction (fuel x step cost x
   threads / parallelism), not only on the inputs you tried. Split work across several buffers.
3. **Never loosen the guard.** Never raise `CONCORDE_GPU_MAX_MS` or `CONCORDE_GPU_ABORT_MS` (60 s since 2026-12-12), never loosen guard code
   to make something pass, and never set `CONCORDE_GPU_LOCK=0`. (The lead changes the wait-abort, only after every
   kernel is time-bounded.)
4. **Run GPU tests serially** (`cargo test ... -- --test-threads=1`), one GPU process of yours at a time. Other agents
   and the user's own jobs share the GPU, so waiting for it is normal.
5. **Inputs on the GPU**: every default-path command buffer has a worst case within 50 ms in the
   conservative model (`docs/GPU-SAFETY.md`), and the wait-abort is 60 s, so any input may go through `concorde`,
   including the tests/ui sweep. Opt-in paths over that bound stay off except on known small inputs: the parser's
   `run_pass` test harness and the GPU expander gated behind `CONCORDE_GPU_UNBOUNDED=1`.
6. **Never attach debuggers or samplers** (lldb, gdb, sample, dtrace, Instruments, xctrace, spindump, leaks, vmmap).
   They pop a dialog on the user's screen. Never open apps or windows. Debug with logging, counters and status words.
7. **Keep Metal libraries small.** If one takes more than ~2 s to compile, stop and shrink it (use small kernels; check
   `MTLCompilerService` RSS with `ps`).

## Machine etiquette

- **Resources:** 18 cores and 48 GB, shared by the agents and the user (who also runs GPU jobs of their own). Build
  with `CARGO_BUILD_JOBS=6`. Keep every process under ~12 GB RSS (check with `/usr/bin/time -l`). Run only one
  full-std-world process of yours at a time.
- **cargo:** it is not on PATH, so run `export PATH="$(dirname $(rustup which cargo)):$PATH"` (this also gives the
  toolchain's rustc). Use release builds for anything timed.
- **The compiler binary:** `cargo build --release -p concorde-driver` builds `target/release/concorde`. Building only
  `--examples` or another package leaves a stale `concorde`; rebuild it before every M1-M3 run.
- **Launching programs from Python:** use `subprocess.run(..., close_fds=False)` (posix_spawn). Forked children can
  crash at launch from a thread injector on this machine that has nothing to do with Concorde.
- **Timing:** numbers are noisy while other agents run. Report medians of several runs, and say they were taken
  under load.
- **`ls` is aliased to `eza` in this shell, and `eza` can hang without a terminal** (twice on 2026-12-12, once for 38
  minutes). Use `/bin/ls` (or `find`) in commands.
- **Scratch files:** put them under your worktree's `target/` or `.worktrees/<name>-scratch/`, not `/tmp` (a reboot
  wipes `/private/tmp`).
- **`mv` and `rm` on paths built from variables:** check the variable is set and non-empty first (`${H:?}`). Never move
  or delete `$TMPDIR` itself or anything you did not create: on 2026-12-13 an empty variable made `mv $TMPDIR/$H` move
  the user's whole temporary directory, which every process on the machine uses.
- **Disk:** the disk filled up on 2026-12-13 (agents' scratch folders had reached ~180 GB; a gate run's binaries are
  1-2 GB, a full extra release build several GB). Reuse one gates directory (`gates.sh` now deletes the binaries of a
  passing run), delete probe and baseline builds when you have your numbers, and check `df -h /System/Volumes/Data`
  before making another full build. Never delete what another agent's process is using.
- **The user runs no commands.** Don't ask them to.

## Quality bar

- **Style:** match the surrounding code (naming, comment density, idiom). Run `cargo fmt` (repo `rustfmt.toml`) and
  keep clippy clean for the crates you touch.
- **Functionality, not bytes (the user, 2026-12-12).** What must be preserved is behavior: the programs Concorde
  builds behave like rustc's builds, and the test sets and the oracle do not get worse. Byte-identity with the
  previous version is NOT a requirement: arenas, hashes, digests, layouts and executables may change when a change
  needs it (say what changed and how you checked the behavior). One exception: two builds of the same input by the
  same compiler must match, because a difference there means a race.
- **No regressions.** Before every commit, check (with a freshly built `concorde`). `crates/concorde-driver/tools/gates.sh
  [OUT]` builds and runs all of these and prints one line each (2026-12-13, after fuzz: M1 30/30, M2 18/18, M3 9/9, M4 219/219, M5 15/15 (SIMD, f16, f128, i128), M6 24/24 (unwinding), M7 74/74 (drop order), M8 24/24 (coroutines, async), M10 17/17 (several crates), M11 14/14 (test programs, `--test`), M12 20/20 (proc macros), cargo 32/32, fuzz 24/24 (seeds 5024-5047) (real crates, `tools/cargo_corpus.py`), hello identical,
  flat 0 different, oracle 10724 / 99.52% / semantic 56, digest de4134c4cbfafdc5 (silicon: the digest hashes with AES rounds, the outputs it hashes unchanged, which FNV hashed to 9bac4be4b088a5a8; tail1: assert! messages printed as rustc's AST printer; before it corpus2's #[test] removal, expand3's format_args! flattening, corpus's doc attrs, hrfn's binder types, expand2's F_ALONE)):
  - **M1-M3:** `python3 crates/concorde-driver/tests/run_m1.py --out <scratch dir>` stays at 30/30, `run_m2.py` at
    18/18, `run_m3.py` at 9/9.
  - **Std hello:** `target/release/concorde build hello.rs -o <out> --timings` builds, the program prints its line,
    and two builds of it by the same compiler are byte-identical (determinism).
  - **Type checker against the oracle**, when you touch front, check or ty. Baseline (2026-12-12, after complete2): 10,717
    compared, 99.37% exact, 244 semantic. These must not get worse. The dumps live in
    `target/oracle/check-*` of the main checkout (`crates/concorde-oracle/mkstd.sh --check` rebuilds them in seconds):
    ```
    O=/Users/eris/Documents/Programming/Projects/Concorde/target/oracle
    cargo run --release -p concorde-check --example check -- --max-nodes 400 --limit 100000 --threads 8 \
      --oracle core=$O/check-core --oracle alloc=$O/check-alloc --oracle std=$O/check-std
    ```
  - **Front outputs**, when you touch the front: `cargo run --release -p concorde-front --example front_timing --
    --bodies --digest` prints the same hashes before and after unless the change is meant to alter them. A changed
    digest is fine when the change needs it: say why, and show the behavior is unchanged (gates, M4, oracle).
  - **Determinism** (gates.sh's `determinism:` line, 2026-12-13): m4 f12 and f34 built 4 times each on 16, 4, 1 and the
    default threads (`tools/determinism.py`: executables and every stage's hash equal, "0 of 2 program(s) differ"),
    std hello's check and lowering repeated under `CONCORDE_CHAOS` (one hash each) and the front repeated (one
    digest). For a change to threads, pools, shards or the boot: `tools/determinism.py --set m4 --runs 4` and
    `--launches 20000` (docs/SPEED.md, "Determinism").
  - **Optimized programs**, when you touch `concorde-opt`, `concorde-superopt` or what lowering gives them: gates.sh
    builds its programs unoptimized. `cargo run --release -p concorde-bench --bin optcheck -- --modes O2,O3` builds the
    same programs and the fuzzer's at -O2/-O3 with both compilers (ARM64, and x86-64 macOS under Rosetta) and compares
    what they print; `--bin perf` compares their speed with rustc's -O3 builds, `--bin perf -- --compile` times our
    builds.
    `cargo run --release -p concorde-bench --bin optfuzz -- --seeds 0:100 --modes O1,O3` does the same with random
    programs, each run several times over scribbled memory, and names the pass behind a failure (`--file F.rs`: for
    one program). The switches it uses are in `crates/concorde-opt/src/check.rs`.
    `optfuzz --passes --seeds 0:20 --modes O2,O3` runs nothing: the compiler interprets every function of the program
    and of std before and after each pass on made-up inputs and names the pass that changed what one does.
  - **Tests** of the crates you touch, run serially.
- **Docs:** when a design or contract changes, update `docs/*.md` or the crate's `FORMAT.md`. Edit
  `ARCHITECTURE.md` only for facts in your area.
- **Honesty:** report measured numbers, what fails, and what is unverified. Never call something done that isn't.

## Reporting

End with a report:

- what you built
- your commits (hash and one line each)
- before and after numbers
- test results
- open problems
- what you would do next

If you hit a decision only the user can make, stop and report the question instead of guessing.
