# GPU-first: the type check as bulk passes over the whole build

Agent "gpuarch", 2026-12-13. A design for a type checker that runs on the GPU the way data-parallel compilers do, and
the measurements on real std data that it rests on. Read `TYPES.md` (the checker's rules), `MEGAKERNEL.md` (what a
round trip costs) and `FLOOR.md` (the machine) first. The code is `crates/concorde-check/src/gpu2/` (off the build
path; the existing checker and `check/gpu` are unchanged).

## Why this is different from what lost before

`FLOOR.md` measured branchy, interpreter-like code at about a quarter of the CPU's 16-core rate on this GPU, and the
GPU checkers built so far (`TYPES.md`: the lockstep rounds, the resident drain) lost for two reasons:

- they ran one thread per item through CPU-shaped logic (a rule dispatcher, a stack walk per lane), with the
  long-tailed lanes setting the time;
- every round crossed to the CPU (0.25-0.55 ms each, up to 29 rounds per chunk), and the CPU's per-round work
  (applying records, uploads) cost more than the decisions the GPU took over.

The data-parallel compilers do neither. Hsu's Co-dfns (Indiana PhD thesis, 2019) keeps the AST as columns (a parent
vector, kinds, a depth vector), turns every tree walk into a scan, a pointer-jumping fixed point or a key (group-by),
and runs whole-program passes in which every lane does the same thing. Voetter, Huijben and Rietveld's Pareas
("Compilation on the GPU? A Feasibility Study", CF '22; Voetter's and Huijben's Leiden MSc theses, 2021) lexes with a
scan over composed automata, parses LLP(1,1) with bracket matching, resolves names with sorts and pointer jumping,
and type-checks a monomorphic language by giving every node a pointer to its type's source and pointer-jumping to the
nearest typed ancestor. Its front end runs about 12M lines per second on an RTX 3090, against 10.3 s for the same code
on 64 CPU threads. GPU Datalog engines (Sun, Shovon, Gilray, Micinski and Kumar, "Optimizing Datalog for the GPU",
ASPLOS 2025) run semi-naive fixed points as joins over sorted arrays with a hash index and dedup by sort, 35-45x
Soufflé on 32 cores. GPU connected components (ECL-CC, Jaiganesh and Burtscher, HPDC 2018) do union-find with CAS
hooking of the larger root to the smaller and path halving, about 10G edges per second.

What none of them has is Hindley-Milner-style inference with traits. No published GPU type inference exists that we
found, and unification is P-complete (Dwork, Kanellakis and Mitchell, J. Logic Programming 1984), so no
polylog-depth algorithm is expected. Its parallel depth is the length of the chain of variable dependencies, not the
input size. Our measurements say that chain is short: at most 16 links after compression, and a body's last item
finishes in phase-0 round 3 or earlier for 92% of bodies (`TYPES.md`, the census).

So the design takes the formulation, not the code: whole-build passes over flat columns, every pass a scan, sort,
join or pointer jump, every dependent round a dispatch inside a command buffer, and the CPU met at stage boundaries
only.

## Measured: the core operations as bulk passes (std hello, all of it)

Two operations formulated the data-parallel way and run over every instance in a std hello build at once
(`examples/gpu2_bench.rs` on the workloads `CONCORDE_GPU2_DUMP` writes from a real build; `tests/gpu2.rs`). Each was
written first as a CPU twin in kernel shape. The twin was compared with today's code on the same workload, and the
Metal kernel with the twin: equal on every result. Fuel caps came from the twin's measured maxima, first runs were
tiny and at `CONCORDE_GPU_MAX_MS=100`, and the tripwire was checked before and after every run (never set).

Medians of 11 runs (minimum in brackets), load 14-17 from other agents, the GPU shared with other processes. GPU
time is the command buffer's own (`GPUStartTime` to `GPUEndTime`), so the GPU lock's wait is not in it.

| operation, all of std hello | GPU kernel | CPU twin, 16 threads | CPU twin, 1 thread | today's code, 16 threads | today's code, 1 thread |
| --- | ---: | ---: | ---: | ---: | ---: |
| **K1 interning**: 801,282 term requests from 54,516 bodies (2.39M words, 19 levels) into one table | **3.0 ms** (2.9) | 14.8 ms (8.8) | 22.8 ms | 2.7 ms (1.8)¹ | 6.8 ms |
| **K2 method probing**: 42,966 method calls: autoderef chain, inherent and trait candidates, receiver match | **0.87 ms** (0.85) | 2.3 ms (2.1) | 9.6 ms | 2.8 ms (2.6)² | 7.0 ms |
| **unification** (agent gpucheck's `punify`): generation's 626,869 equality pairs, every chunk at once, exact | **0.60 ms** | - | - | - | about 11 ms summed, estimated³ |

1. Each of 16 workers interns its chunks into its own copy of the base, as the check's workers do today. The export
   and the serial import that follow today (18 ms summed and 9.7 ms serial in this build) are not counted.
2. Today's structures: the facts' hash maps (`inherent_methods`, `methods_by_name`), `Tcx::mk` for the autoref'd
   receivers, `canonicalize` and `unify_args` (`probe.rs`'s `xform_matches`). The deref answers come from a hash
   map, where today asks the solver (mostly root-cache hits), so this is cheaper than today's probe.
3. All 33,209 drains of the build take 26 ms of CPU summed; the first drain's share is estimated from its pair
   count (627k of 1.44M steps). The GPU number is `TYPES.md`'s ("The exact drain round on the GPU", median 0.60 ms
   for the first drain, 0.25-0.55 ms per later round with the exact redo of mismatching bodies).

What the two new kernels show:

- **K1, interning in bulk** (`gpu2::intern`, `shaders/gpu2_intern.metal`).
  - The workload: every type and list that a body's typed results hold and the base interner lacks, requested once
    per body, children first.
  - The kernel: levels of the term DAG; per level three dispatches (resolve the key words, hash and insert by
    compare-and-swap into an open-addressing table, take the slot's representative). The representative is the
    request's smallest index, by `atomic_min`, so ids do not depend on thread timing.
  - Then two scans number the representatives. The ids, new entries and pool words are **identical to `Tcx::mk` /
    `intern_list` interning the same stream one request at a time**: the test compares every word.
  - The data: 801,282 requests make 31,788 new types and 27,391 pool words, a 25x repeat factor across bodies, and
    97.5% of the requests are at level 0. One command buffer of 69 dispatches; the levels' dispatches are indirect,
    sized on the GPU from the level offsets. Fuel taken: 9.3M of a 23.8M pool. Worst case by construction 28.7 ms
    in the conservative class.
  - The GPU equals 16 workers each with its own copy, and replaces their export and serial import (one table, ids
    final at once). It is not a large win on its own: today's interner is fast (8.5 ns per request on one thread).
- **K2, method probing as a join** (`gpu2::probe`, `shaders/gpu2_probe.metal`). One thread per call:
  - the autoderef chain: builtin derefs, and `Deref::Target` read from a sorted table of solver answers keyed by
    `(env, type)`;
  - the inherent candidates of every step, by binary search of `(simplified type, name)`;
  - the trait candidates, by binary search of the name, each kept if a binary search finds its trait in the call's
    sorted traits in scope;
  - then the probe's order (step, by value / `&` / `&mut`, inherent before trait) with `xform_matches`'s one-way
    unification as a bounded matcher. The `&s` of an autoref is a virtual entry, so no type is made.

  The twin equals today's structures on every call. It leaves 11 to the CPU: receivers whose `dyn` step has an
  auto-trait list unlike an inherent impl's (`dyn Any + Send` against `impl dyn Any`). The twin gives up there
  instead of comparing the lists as sets, as `run_fuel` does. The GPU equals the twin on every word of every call,
  step counts included.

  The answer of the join alone:

  | outcome | calls |
  | --- | ---: |
  | an inherent pick | 26,337 (61.3%); today's pick for all but 25 |
  | trait candidates that need a solver goal | 16,618 (38.7%); the goals hold today's pick in 15,384 (a single goal in 11,007) |
  | the goal is rejected and the probe goes on to a later position (a second round) | 980 |
  | today's `param_cands` (not modelled) | 256 |
  | several goals | 23 |

  The goals are few once deduplicated build-wide: 21,488 asked, **7,079 distinct**; the deref steps 15,461, 4,524
  distinct `(env, type)`.
- **Rates.** K2's kernel completes about 2,700 of its steps per microsecond: halvings of a binary search, candidate
  tests, matcher steps. That is the same algorithm at **2.6x the CPU twin's rate on 16 threads** (1.0k per
  microsecond), and 3.2x today's structures on 16 threads.

  This is the point of the reformulation. Branchy interpreter code ran at about a quarter of the CPU's 16-core rate
  (`FLOOR.md`). Lookup-shaped code, many independent lanes each doing binary searches and table reads, runs at
  several times the CPU's rate, because the GPU hides memory latency with lanes (3,850 dependent loads per
  microsecond against the CPU's few hundred).

  K1 completes about 2,700-3,100 per microsecond (8-9M hashed words, probes and compares in 3 ms, plus filling a
  2^21-slot table).
- **Wall.** K2 1.6 ms (encode, wait, read back 43k records); K1 10.9 ms, because it uploads 801k requests and
  allocates its table per run. A GPU-resident checker has those on the GPU already, so its cost is the GPU time.

## The design

### Data

- **Bodies as columns.** Every prepared body of the build concatenated (std hello: 54,516 bodies, 1.56M nodes): kind,
  flags, parent, subtree size, payload, resolution, literal, with a body table of node ranges. The flat body
  (`ast::Body`) already has this shape per body; `prep` writes it once into shared Metal buffers instead of `Vec`s.
- **Types, two tiers.**
  - The base interner (collect's types and the env table's, 45,047 entries on std hello) is uploaded once and
    hash-indexed (K1's table).
  - Terms that contain inference variables live in a per-body arena and are never hash-consed. Unification decides
    their equality, and their ids only need to be unique (today they go through `Tcx::mk`: 899k calls, 429k new).
  - Closed terms made during the check are interned in bulk (K1) when typed results are made, and where a rule needs
    a closed id earlier (a solver goal's canonical key).
- **Variables**: variable `base[b] + n` for node `n` of body `b`, as today; fresh variables numbered by a prefix sum
  over the items that make them, in item order, which is the CPU's numbering. Variables never cross bodies (0 of
  1,138,572 bindings do).

### Rounds without the CPU

A round is a fixed sequence of dispatches inside a command buffer. Every count is on the GPU: live items, pairs, new
items and goals are compacted with scans, and the next dispatch is indirect (`Len::device`, about 1.3 us per
dependent dispatch, `MEGAKERNEL.md`). The CPU encodes `R` round slots up front. A slot whose live count is 0 costs
its empty dispatches, about 1.3 us each. The CPU reads back once, at the end, or after a command buffer if the work
is cut into several to keep each one's worst case within 50 ms.

1. **Generation** (once): one pass over all nodes, sorted by kind once (a permutation), so a dispatch's lanes do the
   same thing. Each node emits its variable's class, equalities with its children's variables (blocks take their
   tail, `if`/`match` arms meet the node, tuples and references of child variables), and its deferred items (calls,
   paths, methods, fields, operators, coercion sites, patterns, closures), by measure → scan → emit. Today's
   `gen_all` order is the node order, which the scan keeps.
2. **Unify**: every queued pair of every body at once. Each pair is unified on its own lane:
   - an unbound root is bound by compare-and-swap from `UNSET`;
   - of two unbound roots, the one with the larger key (class, then id) links to the other;
   - chains are compressed as they are walked;
   - composite pairs push their kids on the lane, or into the next pass.

   This is `punify` (`TYPES.md`). The order-dependent cases mark the body: a mismatch (which side the variable
   keeps), an alias pair through a variable, a loose equality. A marked body's pairs are redone exactly by the
   sequential lane kernel (`chk_drain_lanes`) in the same command buffer.
3. **Decide** every live item against the round's snapshot, compacted and grouped by kind. Each item kind is a
   kernel: the item rules `gpu::rules` and `rules_pat` already have, plus the solver-bound kinds below. Most attempts
   are `WAIT` (44%: an input is still a variable), a few steps each.
4. **Apply** the decisions in item order by prefix sums over each item's counts (equalities, binding modes,
   adjustments, new items, fresh variables). This gives the CPU's queue order, item order and variable numbers
   without the host (`TYPES.md`, the resident design).
5. **Goals**: each round's trait and projection goals are canonicalized, deduplicated build-wide (sort, or K1's table)
   and joined with the goal table. Misses go to the solver passes below, and answers come back as a join the next
   round.

**The fixed point without per-body serial order.** Rounds are global, but nothing couples bodies, so each body
advances on its own and stops when its items make no progress. A body's phase (0, then 1: coercion sites become
unification and patterns stop waiting, then the integer and float fallback, then 2) advances when its own live items
changed nothing in a round: a per-body progress flag, reduced on the GPU.

Today a chunk changes phase when the whole chunk is quiet, but a body's results no longer depend on its chunk-mates
(rules 31-35). A quiet body re-tries the same items against the same state, so it gives the same results whichever
round it leaves phase 0 in. The unit of exact equality is the body (`TYPES.md`, "Bodies are independent in their
variables, not in their results").

The global round count is the longest body's: at most 29 per chunk today (p50 9, p99 22).

### Expression typing as bulk passes

Each construct is a kernel over the nodes or items of its kind; what it reads is a gather, what it writes an emit.

| construct | how |
| --- | --- |
| literals | the node's class (`{integer}`, `{float}`) or its type from the suffix: generation |
| paths to locals | an equality with the binding's variable (the resolver's `LOCAL` payload): generation |
| paths to items | the item's signature instantiated with fresh variables: a template copy, measure → scan → emit of the signature's terms with parameters replaced (today's `inst_sig`, `register_preds`: the predicates become obligation items) |
| calls | callee resolved: inputs against arguments as coercion sites, output = node; callee unknown: an item that waits; overloaded calls (`Fn*`): a goal |
| method calls | K2's join on the receiver once its head is known; a pick instantiates like a path; trait candidates become goals (the 38.7%), and the probe resumes at the next position when the goal table says no |
| fields, tuple fields | a binary search of the struct's fields by name (`Facts::fields`), visibility by the module table; autoderef like the probe |
| operators | builtin when both sides are scalars (a kind check); otherwise a goal of the operator trait with a fresh `Rhs` |
| index, deref, `?` | builtin cases by kind; otherwise `Index`/`Deref`/`Try` goals |
| coercions | `fire_coerce`'s cases are local table checks once both sides are known; the waits are a per-item flag |
| closures | the signature from the `Fn*` obligations on its type (no separate deduction step, as today); captures after the rounds, per closure (a CPU pass beside, or a per-closure kernel later) |
| patterns | binding modes and peels per pattern node (`rules_pat`); the one cross-item effect, a pattern reading its parent's binding mode in the same round, is re-decided as `Stepper::end` does |
| `match` arms, `if` | arm types meet the node as coercion sites in rustc's `CoerceMany` order: arm `k`'s site waits for arms before it (an index in the item) |
| loops, `break` values | the `break` value is a coercion site to the loop's variable; `loop` without `break` is `!` |

### Trait and method resolution

- **The impl index as sorted tables.** Trait impls keyed by `(trait, simplified self type)` and blanket impls per
  trait (T2 has them); inherent methods by `(simplified type, name)`; trait methods by name. Candidate assembly is a
  binary search (K2) or a hash probe, for every goal or call of the round at once.
- **The goal table** is the solver's root cache made build-wide: canonical goal key → answer (status, term, the
  bindings it reports). One table instead of 16 per-worker caches. K2's goals dedupe 3x across the build, the deref
  goals 3.4x. Today: 223,747 root calls, of which 68,846 are solved, the rest hits in a worker's own cache.
- **Solving as a Datalog-style fixed point.** A missed goal is a row; each round:
  1. join the rows with the impl index;
  2. match each candidate's header against the goal with K2's matcher (impl parameters bind into the candidate's
     row);
  3. emit the nested obligations as new goal rows, deduplicated against the table (semi-naive: only new rows are
     joined);
  4. mark a row decided when its candidates and their nested rows are.

  Winnowing (several candidates, env before impl, specialization's most specific impl) is a segmented reduction
  over a goal's candidates.

  The class this covers is measured: 88.4% of non-cached roots use only trait, evaluation and projection goals with
  impl, env or builtin candidates and no cycle, within 32 steps (`TYPES.md`, "Next: T3 on the GPU"). Cycles,
  overflow, object and auto candidates and normalization chains go to the CPU solver.
- **The CPU solver beside.** Goals outside the class are answered between command buffers by `solve_cpu` on all
  threads, which inserts the answers into the table. A parked goal delays only its own body, by the rounds until the
  next boundary.

### Expectations and coercion sites: what is order-dependent

The CPU checker already replaced rustc's left-to-right order with rounds, phases and waits (`TYPES.md`, rules
16-23, 320-339, 720). The GPU reproduces the CPU checker, not rustc. What is still order-dependent inside a body:

| order-dependent bit | where | how the GPU keeps it |
| --- | --- | --- |
| a reference coercion to `&?T` decides `?T` at once for the later sites of the round (rule 17, `unify_now`) | arguments of one call | the item's body splits the round there: items of that body after it in item order see the binding (a second apply pass for those bodies only) |
| expected inputs from the expected output (rule 720) | calls with an expected type | generation passes the expectation down as an edge from the coercion site's target; the call item reads it when it fires |
| arms in `CoerceMany` order (rules 327, 334) | `if`/`match` | arm `k`'s site waits for arms `< k` (rounds, not order) |
| the equality queue's order | the drain | prefix sums in item order give the CPU's order; the drain's order-dependent outcomes mark the body (above) |
| a pattern's binding mode read in the same round | patterns | re-decided as `Stepper::end` does (4.4k of 73k attempts) |
| fresh variable numbers | items that instantiate | prefix sums in item order |

How few rounds this needs: the census (std hello): 20% of bodies finish in phase-0 round 0, 30% in round 1, 26% in
round 2, 16% in round 3, then a tail to 24; phases 1 and 2 add at most 8 and 4. The rule-17 splits are per body, so
they lengthen a body's round, not the number of rounds.

### What stays on the CPU, beside the GPU

The CPU and the GPU split the bodies before the check starts, and both run at once:

- **Routing by kinds.** A census pass over the node columns (a key by body: which item kinds and features a body
  uses) sends a body to the GPU when every kind it uses has a kernel, and to the CPU otherwise. The census measured
  the coverage step by step: the GPU decides all items of 22.5% of the bodies today, 61% after calls, methods and
  obligations are ported, 84% (64% of nodes) after projections and type-relative paths, and 95% (89% of nodes) with
  everything up to fields (`TYPES.md`, "What a resident round must reproduce").
- **The CPU's share** is today's checker (`exec::run_typed`) on the bodies routed to it, on all cores, during the GPU's
  rounds.
- **Handed back, never waited on.** A body the GPU cannot finish is checked again by the CPU from its start at the
  next command buffer boundary (bodies are independent, so this is exact): a marked drain whose lane overflows, a
  goal outside the solver class that times out, fuel, an unsupported construct met late.
- **Balance.** Bodies go to the GPU largest first until its predicted time (the cost model below, per kind) equals
  the CPU's predicted time for the rest. Early on, with few kinds ported, the CPU takes most; the GPU's share grows
  kernel by kernel, each step measured end to end.

### Output: what lowering reads

Per body, as columns in shared memory:

- node types and pattern types (global ids after K1);
- callee def and an args list per call and method node;
- adjustments as (node, kind, target) rows, sorted by node;
- `coerce_to`, binding modes, peels and deref-pattern bits;
- closure kinds and captures.

`TypedBody` is the same data in maps, so the first version builds `TypedBody`s from the columns on CPU threads, the
way `typed_run` finishes chunks today. Lowering then reads the columns directly: its walk asks per node, so a sorted
column with a binary search replaces each `FxMap`. Lowering can start on a body as soon as its body and every body
its instances need are done, and the typed results of a GPU round are final when it ends.

### Correctness against today's checker

The GPU checker is a twin of `exec::run_typed`, body for body:

- every kernel's CPU twin first, in kernel shape (rule 0), equal to today's code on the real workload before its
  kernel runs (as K1 and K2 are here);
- a verification mode (`CONCORDE_CHECK_GPU2_VERIFY=1`) checks every GPU body on the CPU too and compares the typed
  results field by field (`devaids::results_hash` per body);
- the gates: the oracle (no worse than 10,724 / 99.46% / semantic 115), M4, the check hashes of
  `CONCORDE_CHECK_REPEAT`, std hello byte-identical, determinism (ids by rank, never by timing: K1's `atomic_min`
  representatives).

Variable tables may differ from the CPU's (equivalent, not equal), as with `punify`: what must be equal are the typed
results and the interner they are in.

### The cost model

Counts are the std hello build's, from the census, the profile and K1/K2. Steps per item are anchored on the
measured kernels where there is one. The GPU's rate is K2's measured 2,700 steps per microsecond under load, up to the
load class's 3,850 for coherent lanes.

| pass | items | steps per item | steps |
| --- | ---: | --- | ---: |
| generation | 1.56M nodes | 8 (kind, child variables, counts, emit) | 12.5M |
| signature instantiation | about 150k sites (estimated from the census's call, method and type-relative path items) | 40 (about 10 terms copied and resolved; K1: 7.5 steps per interned term) | 6M |
| unification | 1.44M drain steps | 2 (`punify`: 627k pairs in 0.6 ms) | 3M |
| item attempts | 1.39M | 3 for a `WAIT` (610k), 15 for a cheap `DONE` (417k), 40 for a solver-bound kind (360k) | 22M |
| method probes | 43k calls and re-probes | 55 (K2: 2.36M steps for 42,966 calls) | 2.5M |
| solver | about 25k distinct root goals (68,846 solved today in 16 caches; 3x dedup measured) | 150 (assembly, header matches, nested rows) | 4M |
| typed results | 1.56M nodes, 143k folds, 801k terms interned | 3, 30, 7.5 | 15M |
| **all** | | | **about 65M** |

- **GPU work**: 65M steps at 2,700-3,850 per microsecond: **17-24 ms** for every body, against 37 ms of wall for
  today's check on 16 cores (529 ms of CPU, 340 ns per node).
- **Fixed costs**: about 30 rounds of about 15 dependent dispatches at 1.3 us (0.6 ms), the compaction scans over
  1.39M attempts in all (about 1.3 ms), and 2-3 command buffers at 30-55 us each with the keep-awake lease.
- **The target.** The check takes **12-15 ms of wall** with the GPU on about 65% of the nodes (11-16 ms of GPU time)
  and the CPU checking the rest at the same time (35% of 37 ms on 16 cores, 13 ms). Lowering overlaps the GPU's
  share: the CPU lowers the bodies the GPU finished, wave by wave, while the GPU checks the next. Check plus
  lowering, today 77 ms in a row (37 + 40), becomes about 53 ms (the CPU's 40 of lowering plus its 13 of
  checking), and less as lowering gets faster. That is the "every transistor" payoff: the GPU does the check's bulk
  while the CPU's cores do something else.
- **What it rests on**, each a measurement still to make:
  - (a) item rules at 15-40 steps per decided item, where today's CPU rules take hundreds of instructions each (340
    ns per node in all): the lean kernels must be written that way;
  - (b) about 2,700 steps per microsecond on kind-sorted kernels, which K2 reached with thread-local arrays that
    spill; leaner kernels may reach the load class;
  - (c) the goal table's dedup holding for all goals as for the probe's (3x);
  - (d) the marked drains' exact redo staying at 0.2-0.3 ms per round (`TYPES.md`).

  Below 8 ms needs about half these steps: leaner rules, generation and instantiation fused, typed results
  resolved in the last round.

### Reuse or replace `check/gpu`

Reuse the rules, replace the loop.

- **Reused**:
  - `gpu::rules` / `rules_pat` (the item rules as twins, and their kernels), as the starting point of step 3's
    per-kind kernels;
  - `punify` and `chk_drain_lanes` (unification and the exact redo);
  - `census` (routing and coverage);
  - `env` (param envs ahead of time, already on the build path).
- **Replaced**:
  - `lockstep`, `slots`, `driver::Stepper` and `run`: the per-round host apply that lost;
  - `resolve`: typed results come from the final round's columns.

## Applying the same thinking to lowering

- **Layout and instance tables built as bulk passes.** Lowering spends most of its 494 ms of CPU on per-shard world
  queries (`LOWER.md`; `FLOOR.md`: 17,416 layouts computed for 6,752 types, `resolve_instance` about 95k times for
  22k instances). As passes:
  - every concrete type the typed results and signatures name (K1's table already holds them) gets a layout by
    levels of the type DAG, children first, as K1 interns: field offsets by a prefix sum per struct, sizes and
    alignments by a reduction, enums' niches by a key over variants;
  - every `(callee, args)` of every typed body is resolved once: a join of call sites with the impl index and the
    goal table, deduplicated by sort.

  Both run while the check's last rounds finish. The shards then read them instead of computing them.
- **Emission per node in parallel.** The flat path (`CONCORDE_FLAT=gpu`) emits ops with measure → scan → emit for 64%
  of the functions and 38% of the ops; emission is 10-15% of lowering. It pays only once the queries above are
  tables: then a function's lowering is a walk of lookups, and the GPU emits the ops of every covered function in one
  command buffer while the CPU walks the rest.
- **The borrow checker as bitset dataflow.** The checker knows every place, adjustment, binding mode and move per node.
  Its facts are columns: loans by (node, place), uses, moves, scope ends. A structured dataflow over the body tree
  replaces the CFG:
  - `if` and `match` join by union, a reduction over the arms;
  - loops iterate twice;
  - a body's bitsets fit one 64-bit word for 90% of bodies.

  One lane per body, or per (body, place word) for the large ones, about 40 steps per node: 1.56M nodes in 2-5 ms
  of GPU beside lowering (`FLOOR.md`, "Borrow checking"). Its verdict must arrive before the executable is kept.

## What is proven, and what is not

Proven on real data, equal to today's code:

- the build-wide term stream interns in one GPU pass, with ids identical to today's interner, in 3 ms of GPU time,
  about as fast as 16 workers each with a copy (2.7 ms), without their merge;
- method probing is a join: 61% of calls are decided by tables alone, the rest become a 3x smaller set of goals, and
  the GPU runs it at 2.6x the CPU twin's 16-thread rate and 3.2x today's structures on 16 threads;
- unification over every body at once is about 1 ns per pair, exact with the redo of the marked bodies (`punify`).

Not proven:

- the item rules as lean, kind-sorted kernels: the cost model's largest line;
- signature instantiation as template copies;
- the GPU solver: the goal table's join and header match are K2's pieces, the semi-naive loop is not built;
- the rounds' fixed cost with all pieces in one command buffer: estimated from `MEGAKERNEL.md`'s 1.3 us per
  dependent dispatch;
- typed-result folding beyond interning;
- that lowering can consume columns without a copy;
- the CPU/GPU balance and the overlap with lowering, end to end.

The 12-15 ms target is a model built on these measurements, not a measurement.

## Steps to build (agent tasks)

Each is an agent task: twin first, GPU equal to the twin on the std workloads, the gates and the oracle unchanged.
The 820-839 rule range is gpuarch's; none is used yet.

1. **Columns and routing** (concorde-check `prep`, a new `gpu2/cols.rs`):
   - every prepared body written once into shared buffers;
   - the census pass that routes bodies by kind;
   - the CPU checking its share beside an empty GPU share;
   - the driver hook (`CONCORDE_CHECK_GPU2`, off by default) with the verify mode.

   Done when the CPU's share equals today's run, body for body. About one agent.
2. **Generation and unification on the GPU** for the bodies whose kinds are local:
   - literals, locals, blocks, tuples, references, `let`, `if`/`match`/`loop` without coercion waits;
   - `punify` and the exact redo over the whole build in one command buffer, rounds with GPU counts;
   - typed results by pointer jumping plus K1.

   Measure those bodies end to end against the CPU. One agent.
3. **Items engine**: the live list compacted and grouped by kind, the apply by prefix sums (equalities, new items,
   fresh variables in CPU order), the per-body phase flags, the cheap kinds from `gpu::rules` as lean kernels
   (coercions, fields, index, operators on scalars, patterns). One to two agents.
4. **Calls and paths**: `inst_sig` and `register_preds` as template instantiation (measure → scan → emit), turbofish
   arguments, constructors. One agent.
5. **Methods**: K2 on the rounds' receivers, with what it leaves out today (visibility, unstable items, the ambiguity
   waits, `param_cands`, `*const` and pinned receivers), resumed after a rejected goal. One agent.
6. **The goal table and the GPU solver** for the measured class:
   - canonical keys interned by K1;
   - candidate assembly as a join;
   - header match with K2's matcher;
   - nested goals as semi-naive rows, winnowing as a segmented reduction;
   - the CPU solver for the rest between buffers.

   One to two agents (`TYPES.md`'s v1 conditions apply).
7. **Output columns and lowering**: typed results as columns, `TypedBody` built from them, then lowering reading
   columns directly, and the pipelined overlap (GPU checks the next wave while the CPU lowers). One agent, with the
   lowering agent.
8. **Lowering's tables and the borrow checker** (the section above): separate tasks, after 7.

Order: 1 → 2 → 3 → (4, 5, 6 in parallel) → 7. The GPU's share is measured after each step; it is on by default only
when the check plus lowering gets faster end to end with identical outputs.
