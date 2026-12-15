# GPU-first: the type check as bulk passes over the whole build

Design for running type checking, layout, lowering, and borrow checking as data-parallel whole-build passes over flat
unified-memory columns on Apple Silicon Metal GPUs. Read `TYPES.md` (the checker's rules), `MEGAKERNEL.md` (what a
round trip costs), and `FLOOR.md` (hardware primitive costs) first. The live GPU co-checker lives in
`crates/concorde-check/src/gpu2/` (alongside `gpu::punify` and `gpu::env`).

## Why this is different from what lost before

`FLOOR.md` measured branchy, interpreter-like code at ~1/4 of 16 CPU cores on this GPU, and the early lockstep GPU
checker (`TYPES.md`, since deleted) lost for two reasons:

- one thread per item ran CPU-shaped rule dispatch and stack walks, with long-tail lanes setting the time;
- every round crossed back to the CPU (0.25-0.55 ms each, up to 29 rounds per chunk), and per-round CPU apply/uploads
  cost more than the decisions moved to the GPU.

Data-parallel compilers (Co-dfns, Pareas, GPU Datalog, ECL-CC) avoid both: ASTs live as flat columns, tree walks become
scans / pointer-jumping fixed points / group-by joins, and dependent rounds stay inside one command buffer or
`concorde_gpu::stage` lease, meeting the CPU only at stage boundaries.

Hindley-Milner inference with traits is P-complete in the worst case, so its parallel depth is the length of the
variable-dependency chain, not the input size. On std, that chain is short: at most 16 links after compression, and 92%
of bodies finish phase-0 by round 3 (`TYPES.md`).

## Measured: core operations as bulk passes (std hello)

Measured on real std hello workloads (medians of 11 runs under load 14-17, GPU command-buffer time `GPUStartTime` to
`GPUEndTime`), each built Rule-0 twin-first and verified word-for-word identical to today's CPU code:

| operation, all of std hello | GPU kernel | CPU twin (16 thr) | CPU twin (1 thr) | CPU code (16 thr) | CPU code (1 thr) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **K1 bulk interning**: 801,282 term requests (2.39M words, 19 levels -> 31,788 new types) | **3.0 ms** (2.9) | 14.8 ms | 22.8 ms | 2.7 ms¹ | 6.8 ms |
| **K2 bulk method probing**: 42,966 calls (autoderef, inherent + trait cands, receiver match) | **0.87 ms** (0.85) | 2.3 ms | 9.6 ms | 2.8 ms² | 7.0 ms |
| **Unification (`punify`)**: 626,869 equality pairs, every chunk at once, exact | **0.60 ms** | - | - | - | ~11 ms³ |

1. 16 workers interning into private copies, excluding export and serial import (~28 ms). K1 produces one deterministic
   global table directly via level-by-level CAS + `atomic_min` representatives (identical IDs to serial `Tcx::mk`).
2. Today's hash-map lookup + receiver autoref + `xform_matches` (with pre-answered derefs). K2 runs at **2,700
   steps/us** (**2.6x** 16-thread CPU twin, **3.2x** CPU structures): 61.3% of calls (26,337) resolve via inherent picks
   directly; the remaining 16,618 trait candidates dedupe 3x build-wide to **7,079 distinct solver goals** (deref steps
   dedupe 3.4x to 4,524 distinct pairs).
3. All 33,209 CPU drains sum to 26 ms; `punify` runs the first drain in 0.60 ms (0.25-0.55 ms per later round with
   exact lane redo on marked bodies).

**Key takeaway:** lookup-shaped bulk kernels (binary searches, hash probes, table gathers) reach **2,700-3,100
steps/us**, beating 16 CPU cores by 2.6-3.2x because massive lane occupancy hides memory latency (3,850 dependent
loads/us on GPU).

## The design

### Data

- **Bodies as columns:** every prepared body concatenated into shared Metal buffers (`kind`, `flags`, `parent`, `size`,
  `payload`, `res`, `lit`) with a body table of node ranges.
- **Two-tier types:** the base interner (~45k entries) is uploaded once and hash-indexed; terms with inference
  variables live in a per-body arena without hash-consing; closed terms are bulk-interned when typed results finalize
  or canonical goal keys are formed.
- **Variables:** `base[b] + n` for node `n` of body `b`; fresh variables numbered by prefix sum in item order.
  Variables never cross bodies.

### Rounds without the CPU

Each round is a fixed dispatch sequence inside a `concorde_gpu::stage` lease (`Len::device` indirect counts, ~1.3 us
per dependent dispatch, `MEGAKERNEL.md`), crossing to the CPU only at lease boundaries (kept <= 50 ms worst case):

1. **Generation (once):** kind-sorted pass over all nodes emitting variable classes, child equalities, and deferred
   items via measure -> scan -> emit in node order.
2. **Unify (`punify`):** one lane per queued pair across all bodies (CAS binding, larger-key-to-smaller hooking, path
   compression). Order-dependent cases (mismatches, alias-through-var, loose equalities) mark the body for exact
   sequential lane redo in the same command buffer.
3. **Decide:** compact live items grouped by kind; each kind runs its lean kernel against the round's snapshot.
4. **Apply:** prefix sums over each item's counts emit equalities, binding modes, adjustments, new items, and fresh
   variables in exact CPU order without host round trips.
5. **Goals:** canonicalize and deduplicate trait/projection goals build-wide against a shared goal table; misses go to
   bulk solver passes (Datalog semi-naive join over the sorted impl index for the 88.4% non-cyclic class, with `solve_cpu`
   answering cycles/overflows/auto-object goals at lease boundaries).

Nothing couples bodies: each body tracks its own phase (`0 -> 1 -> 2`) via a per-body progress flag, advancing when its
own items go quiet (longest body takes <= 29 rounds; p50 9, p99 22).

### Expression typing as bulk passes

| construct | bulk formulation |
| --- | --- |
| literals, local paths | generation: class/suffix or equality with binding's variable |
| item paths | template copy of signature with fresh vars (measure -> scan -> emit); preds become obligation items |
| calls | callee known: coerce args + output = node; unknown: wait; `Fn*`: goal |
| method calls | K2 join on receiver; inherent picks instantiate directly; trait picks emit goals & resume on reject |
| fields, tuple fields | binary search on `Facts::fields` + module visibility + autoderef |
| operators, index, deref, `?` | scalar/builtin fast-path by kind, else trait goal |
| coercions, patterns | local table checks (`fire_coerce`) and pattern peels/binding modes |
| `if`, `match`, loops | `CoerceMany` arm order via per-item wait index; `break` coerces to loop var |
| closures | signature from `Fn*` obligations; captures computed per closure after rounds |

### Order-dependent rules preserved

| order-dependent rule (`TYPES.md`) | GPU preservation |
| --- | --- |
| ref coercion to `&?T` decides `?T` immediately (rule 17) | split round for affected body only (second apply pass) |
| expected inputs from expected output (rule 720) | generation records expectation edge from coercion target |
| `if`/`match` `CoerceMany` order (rules 327, 334) | arm `k` waits for arms `< k` |
| equality queue order & fresh variable IDs | prefix sums in item order; exact redo for marked bodies |
| pattern reading parent binding mode same round | re-decide affected patterns at end of round |

### CPU/GPU split, output columns, and verification

- **Routing & fallback:** a census pass routes GPU-supported bodies to `gpu2::co_check` while CPU `exec::run_typed`
  checks the rest concurrently. Any body hitting fuel, overflow, or an unsupported late construct is cleanly rechecked
  by the CPU from scratch at the next boundary (exact because bodies are independent).
- **Output:** per-body typed columns (node/pattern types, callees, sorted adjustments, coercions, binding modes,
  captures) in shared memory, consumable directly by lowering without per-body hash maps.
- **Verification:** Rule-0 CPU twin first, byte-identical output checked against CPU `Chk` (`tests/co_check.rs`),
  oracle parity, `CONCORDE_CHECK_REPEAT` / `CONCORDE_CHAOS` determinism, and `gates.sh`.

### Cost model (all of std hello)

| pass | items | steps/item | total steps |
| --- | ---: | ---: | ---: |
| generation | 1.56M nodes | 8 | 12.5M |
| signature instantiation | ~150k sites | 40 | 6.0M |
| unification (`punify`) | 1.44M steps | 2 | 3.0M |
| item attempts | 1.39M | 3 WAIT / 15 DONE / 40 solver | 22.0M |
| method probes (K2) | 43k calls | 55 | 2.5M |
| bulk solver | ~25k distinct roots | 150 | 4.0M |
| typed results + interning | 1.56M nodes / 801k terms | 3 / 30 / 7.5 | 15.0M |
| **total** | | | **~65M steps** |

At 2,700-3,850 steps/us, 65M steps is **17-24 ms** of GPU time (+ ~2 ms fixed compaction/dispatch overhead). Splitting
~65% GPU / ~35% CPU targets **12-15 ms** wall time for checking, overlapped with lowering and borrow checking.

### Reuse in `concorde-check`

- **Live:** `gpu::punify` (`shaders/check_punify.metal`), `gpu::env` (ahead-of-time param envs), and `gpu2::co_check`
  (data-parallel GPU co-checker).
- **Retired:** host-roundtrip `lockstep`/`resident`/`slots`/`driver`/`rules`/`resolve`/`dump` and standalone
  `gpu2::{intern, probe}` prototypes.

## Applying the same model to lowering and borrow checking

- **Build-wide layout & instance tables:** compute concrete layouts by type-DAG levels (prefix sums for struct fields,
  reductions for sizes/aligns/enum niches) and resolve each distinct `(callee, args)` once via sorted joins, then lower
  and emit over flat columns.
- **GPU borrow checking (`concorde-borrowck`, `docs/BORROWCK.md`):** NLL bitset dataflow over checker fact columns
  (90%+ of bodies fit in a single 64-bit word), running on the GPU in 2-5 ms off the critical path beside lowering.
