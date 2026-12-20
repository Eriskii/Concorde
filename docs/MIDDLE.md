# The middle: from source files to codegen IR

Everything between reading the sources and the back end (`concorde-codegen`, its `IR.md`). Read `ARCHITECTURE.md`
first ("The metric", "Speed strategy", "GPU safety"); each stage's own document has its contracts. This page is the map:
the stages in order, what runs where today, the contracts between them, and the rules every stage follows.

## One build, stage by stage

Std hello (`concorde build examples/hello_m3.rs --timings`; medians of 7 runs at load 8-11 with other agents' jobs on the
machine, at `26211dcc`): 213 ms in all. Every crate of the std graph is compiled every run (`ARCHITECTURE.md`, "Compile
everything").

| stage | crate | where | ms | document |
| --- | --- | --- | --- | --- |
| boot: Metal device, shader libraries | `concorde-gpu` | CPU threads, from a process-start constructor | overlapped with the load | `ARCHITECTURE.md` |
| load: discover, read, lex, header-parse every file; cfg | `concorde-load` | CPU, all cores | 20 | `concorde-load/FORMAT.md` |
| adapt, item-position expansion | `concorde-front`, `concorde-expand` | CPU, all cores | 1 + 24 | `concorde-expand/EXPAND.md` |
| every body parsed and expanded | `concorde-front`, `concorde-expand`, `concorde-syntax` | GPU parse, CPU expansion and twin | 32 | `concorde-front/FRONT.md` |
| splice into one arena, upload | `concorde-front` | CPU | 9 | `FRONT.md` |
| resolve, header pass, collect (types, signatures, impl index) | `concorde-resolve`, `concorde-ty` | GPU, one chain of command buffers | 9 + 7 + 6 | `concorde-resolve/FORMAT.md`, `concorde-ty/FORMAT.md` |
| every body's paths | `concorde-resolve` | GPU behind collect, the largest bodies on the CPU twin | overlapped | `FRONT.md` |
| tables (the solver's world, facts, param envs) | `concorde-check` | CPU threads | 12 | `docs/TYPES.md` |
| body preparation (flatten, path records onto the bodies) | `concorde-check` `prep` | CPU, partly beside the front | 1 | `concorde-check/CHECK.md` |
| type check of every body (T4) | `concorde-check` | CPU, 16 threads | 38 | `docs/TYPES.md` |
| lowering: every non-generic body and every needed instance | `concorde-lower` | CPU, 16 shards | 40 | `docs/LOWER.md` |
| codegen, link, sign | `concorde-codegen` | CPU | 6 | `concorde-codegen/IR.md` |

Live GPU stages include the data-parallel GPU checker (`concorde_check::gpu::punify`, `concorde_check::gpu2::co_check`), the default GPU codegen back end (`concorde-codegen`, CPU twin via `--units no-gpu`), and the bounded GPU lexer (`concorde-lex`). NLL borrow checking (`concorde-borrowck`, enabled by default) runs CPU-only beside lowering. `concorde_gpu::awake` and single-command-buffer `CommandBatch` + `Len::device` indirect dispatches minimize host/GPU boundary latency.

## Crates and their contracts

### concorde-load (CPU, boot window)

The std crate graph for aarch64-apple-darwin is fixed and hard-coded (`graph.rs`: the crates, their dependency
edges, editions, features, the build scripts' cfgs and `STD_ENV_ARCH`), re-derived from `cargo -Zbuild-std -v` by a
test. Library crates and the user crate are added after it. Module discovery follows `mod` declarations, `#[path]`,
`cfg_if!` / `cfg_select!` branches and `include!` sites on tokens, so a file's children start before it is parsed;
the whole load is one pool job with no barrier between levels. Every module is read, `core_arch` and `core_simd`
included. Output: one token buffer and one header arena for all files, the crate, module and file tables, cfg marks
(dead and inert nodes and tokens), and the symbol table, numbered exactly as one lex and parse of the final file list
would number them.

### concorde-expand (CPU)

- **Macro definitions** compile once into bytecode: a matcher NFA over token trees whose fragment specifiers call
  flat recognizers, and a transcriber.
- **Rounds:** each round resolves the queued invocations (textual `macro_rules!` scope, `#[macro_export]`, paths),
  matches and transcribes them in parallel to plans, writes all outputs into the reserved end of the token buffer,
  parses them in one parser call and appends the arenas. Job order fixes the layout.
- **Hygiene:** every token carries a syntax context; `$crate` resolves through it.
- **Builtins** (`stringify!`, `concat!`, `cfg!`, `include*!`, `env!`, `format_args!` to a dedicated node, `assert!`,
  `panic!`, ...), the builtin **derives**, attribute and derive rules of `macro_rules!`, and **proc macros** (run by a
  host process built from the program's proc-macro crates).
- **Bodies:** after the item rounds every body is parsed and its macros expanded in rounds (`concorde-front` drives
  it); function bodies written in templates are deferred and staged in one batch.

### concorde-resolve (GPU)

- **Name tables:** per-module tables over three namespaces (types, values, macros), built by sort + segment.
- **Imports:** a fixpoint of bounded rounds in one command buffer, globs, `pub use` chains and the preludes included.
- **Output:** a `DefId` per item (items declared inside bodies included: the front puts every body into the arena
  first), and a `Res` per path in headers. Every path of every body is then resolved in one pass (one thread per body:
  locals with their scopes, block items and `use`s, the owner's generics, then the module scope as for headers); the
  type paths among them go into the header table so the headers of items inside bodies resolve before collection
  (`concorde-resolve/FORMAT.md`, "Body paths").

### concorde-ty (GPU): collection

- **Type interner:** a global hash-consed table; a `TyId` is unique, so type equality is id equality.
- **Collection** of every surviving item (generics, predicates, signatures, fields, variants, associated items) in
  parallel per item, and the **impl index**, keyed by (trait, self-type head). Every kernel loop has fuel from measured
  maxima (`concorde-ty/FORMAT.md`, "Fuel").
- The CPU trait solver (`concorde_ty::solve_cpu`) and its world, which the checker uses.

### concorde-check (CPU): body type checking

Every body of every linked crate is checked, generic bodies once, polymorphically, in parallel chunks with their own
inference tables (`docs/TYPES.md`, "T4"): constraint generation per node, pending items fired in rounds (method
probes, coercions, obligations, projections), fallback, closure captures. Its output is the typed bodies lowering
reads. A type error fails the build, as in rustc.

### concorde-lower (CPU): lowering and monomorphization

Typed bodies go straight to codegen IR per (body, substitution) instance: layouts (`concorde-layout`), drop glue,
unwinding cleanup, const evaluation; there is no MIR (`docs/LOWER.md`).

## Mono

Every non-generic function, assoc fn, const and static initializer of every linked crate is a root; the generic
instances, closures, drop glue and shims they need are lowered too. Today this is a CPU worklist over 16 shards that
claim instances from a shared dedup table keyed by (def, interned generic args), with no rounds (`docs/LOWER.md`,
"Monomorphization"). On the GPU it becomes a bounded worklist loop: each round emits calls as (callee def, argument
`TyId`s), a hash table dedups them into function ids, and the new keys are the next round's instances; a round
that does not converge reports it.

## No reachability pass

Every body is type-checked on every run, so no speculative reachable set is computed: bodies are checked in one
parallel wave, and mono walks the typed bodies from every root.

## GPU-driven loops

A fixpoint on the GPU is an unrolled loop of K iterations encoded into one command buffer. Counts stay in GPU buffers
and are read through indirect dispatch, so an empty iteration costs about 5 us. If the last iteration still has work, a
flag is set and the driver encodes another K: no CPU round trip per iteration. Stages that read each other's tables
only on the GPU are committed back to back and waited for afterwards (resolve, the header pass and collect:
`concorde-front` `chain.rs`).

## CPU versions of stages

All host and CPU code is Rust (never MSL compiled as C++). Every kernel has a CPU version, written first in kernel
shape and proven to terminate (GPU safety rule 0), which is also the reference the kernel is tested against. Two
forms:

- **Bytecode programs** (the parser, the macro matcher): one program, executed by a Metal interpreter and by a Rust
  one; the opcodes are one definition for both (`isa.rs`), so the two executors cannot drift.
- **A Rust twin** of a kernel, kept equal by differential tests on the std graph and on small inputs.

Choose per stage by which is faster on the critical path. Where the CPU version is faster today, it is the build's
path and the kernel stays behind a switch until it wins.
