# The middle: from parsed files to codegen IR

Design for everything between the parser (`concorde-syntax`) and the back end (`concorde-codegen`). Read
`ARCHITECTURE.md`, `SIZING.md` and `CENSUS.md` first; the numbers there drive every choice here.

## Timeline of one compile

```
t=0       process start: spawn the Metal device thread (25-30 ms), read the user crate
CPU       boot window, all cores:
          load: crate roots -> lex -> header parse -> cfg on `mod` -> next level of files   (concorde-load)
          strip: cfg-false items, doc comments, inert attributes
          (later, if it fits: item-position macro expansion, module/name tables)
t≈30 ms   GPU ready: wrap CPU buffers without copying, warm the clocks
GPU       one command buffer, GPU-driven loops, no CPU syncs unless a capacity overflows:
          expand item-position macros (bounded rounds)                                   (concorde-expand)
          resolve modules, imports, header paths                                         (concorde-resolve)
          collect signatures, intern types, build the impl index                         (concorde-ty)
          reachable bodies: parse -> expand -> resolve -> typecheck -> lower -> mono     (concorde-ty, concorde-mir)
          codegen IR -> machine code -> Mach-O -> signature                               (concorde-codegen)
off path  borrowck and lints of the user crate only (std is known-good)
```

## Crates and their contracts

### concorde-load (CPU, boot window)

The std crate graph for aarch64-apple-darwin is fixed and hard-coded: 18 crates (see `CENSUS.md`), their
dependency edges, editions, features, and the 8 cfgs plus `STD_ENV_ARCH` their build scripts emit. The user crate
is added on top.

Module discovery runs in levels. Each level:
1. Read files in parallel.
2. Lex and header-parse them.
3. Evaluate `#[cfg]` on every `mod name;` item.
4. Compute child file paths (`#[path]`, `mod.rs` versus `name.rs`, inline `mod {}` nesting).
5. Feed the next level.

`include!`/`include_str!` targets are loaded the same way.

Some modules are **lazy**: `core::arch`/stdarch and `core::simd`/portable-simd for now. They are recorded but not
read until resolution asks for a name inside them.

Output:
- One global token buffer and one arena, concatenated across all crates.
- A crate table and a module table: file, parent, cfg status, laziness.
- A `dead` bit per item for items stripped by cfg, plus doc comments and inert attributes marked stripped.

### concorde-expand (GPU)

- **Macro definitions:** `macro_rules` definitions are compiled once into matcher programs: a flat NFA over token
  trees, with fragment specifiers that call parser entry points.
- **Rounds:** each round finds the invocations whose macro resolves, matches them in parallel (one thread per
  invocation), and transcribes them. Big transcriptions are parallel per output token: a scan sizes the output,
  then each token is written in place.
- **Hygiene:** every token carries a syntax-context id. `$crate` resolves through the context.
- **Fragments:** produced tokens are appended to the global token buffer, then parsed with the right parser entry
  point (items, expression, statements, pattern, type) and merged into the arena under the invocation's parent.
- **Builtins:** `stringify!`, `concat!`, `cfg!`, `cfg_select!`/`cfg_if!`, `include*!`, `line!`/`column!`/`file!`,
  `module_path!`, `env!`/`option_env!`, `assert!`, `panic!`, `format_args!` (to a dedicated node kind rather than
  tokens), `const_format_args!`, `matches!`, `concat_idents!` and the rest of the `#[rustc_builtin_macro]` set.
  Derives (Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Default, ConstParamTy) emit impl items
  directly.
- **Positions:** item-position invocations expand eagerly. Expression, statement, pattern and type invocations
  inside bodies expand only when their body is reached.
- **Termination:** expansion is a bounded unrolled loop (97% done by round 5, max depth 33). Stragglers continue
  in a second batch, and a capacity overflow sets a flag that the driver reacts to.

### concorde-resolve (GPU)

- **Name tables:** per-module tables over three namespaces (types, values, macros), built by sort + segment.
- **Imports:** resolved as a fixpoint (at most ~7 rounds over ~6k edges), including globs, `pub use` chains and
  the prelude (`std::prelude::rust_2024`).
- **Macro names:** resolved with textual `macro_rules` scoping, `#[macro_export]` and `#[macro_use]`.
- **Output:** a `DefId` per item, and a `Res` per path in headers. Body paths are resolved later, on demand, by the
  same kernels.

### concorde-ty (GPU): signatures, impls, type checking

- **Type interner:** a global hash-consed table. A type is a kind plus up to N child type ids; longer argument lists
  are spilled. Each `TyId` is unique, so type equality is id equality.
- **Collection:** for every surviving item (generics, predicates, fn signatures, fields, variants, associated
  items), in parallel per item.
- **Impl index:** keyed by (trait, self-type head), with blanket impls in a separate list. Coherence is skipped for
  std and checked off the critical path for the user crate.
- **Type checking** is per body with its own inference table. Signatures of everything else are read-only.
  - **Method resolution:** autoderef steps, inherent impls first, then traits in scope.
  - **Trait solving:** select the impl by (trait, head), recurse over nested obligations with an explicit stack,
    and normalize associated types.
  - Coercions, closures, integer and float fallback, and patterns.
  - Generic bodies are checked once, polymorphically. Each body has a typed tree in a fixed format that later
    lowering consumes.
- **Const eval:** a typed-tree interpreter, for array lengths, consts and statics.

### concorde-mir (GPU): lowering and monomorphization

- **Lowering:** typed body to codegen IR per (body, substitution) instance, computing layouts and inserting drop
  glue and unwinding cleanup.
- **Mono:** collection is a GPU-driven worklist loop. Instances are deduplicated by hashing
  (DefId, substitution TyIds) into a table.

## Reachability without 30 rounds of type checking

The call depth from `main` through std is around 30. Type-checking one round at a time would cost 30 sequential
GPU waves. Instead:

1. **Speculative wave.** Compute a type-free over-approximation of reachable bodies by name: paths resolve exactly,
   and each method call pulls in every method with that name in impls of reachable types or traits. Iterate that
   cheap closure on the GPU, then parse, expand and type-check every candidate body in one parallel wave.
2. **Exact pass.** Mono collection walks the typed bodies exactly, starting from `main` and the lang-item roots
   (`lang_start`, panic handler, allocator shims). Any body it needs that the speculative wave missed goes through
   a small follow-up wave.

How large the over-approximation is decides whether this wins. Measure it early (`fmt` is the dangerous name).

## GPU-driven loops

Every fixpoint is an unrolled loop of K iterations encoded into one command buffer. Counts stay in GPU buffers and
are read through indirect dispatch, so an empty iteration costs about 5 µs. If the final iteration still has work,
a flag is set and the driver encodes another K. There is no CPU round trip per iteration.

## CPU versions of stages

All host and CPU code is Rust (the user rejected compiling MSL as C++ for the CPU). When a stage needs a CPU
version, there are two options:

- **Bytecode programs** (as the parser does): one program, executed by a Metal interpreter and by a Rust
  interpreter. Opcodes are an exhaustive enum, so the two executors can't drift.
- **A Rust twin**, kept byte-identical to the GPU kernel by exhaustive differential tests.

Choose per stage, by which is faster on the critical path.
