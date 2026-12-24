//! Constants shared by the host code and the shaders: `Res` encoding, def kinds, namespaces, path segment codes.
//! `msl_header` renders them (plus the AST kinds the shaders test) as `#define`s that start every shader library.

use concorde_syntax::ast;

/// "No index": an absent def, container, crate or symbol; also the visibility `pub` (visible everywhere).
pub const NONE: u32 = u32::MAX;
/// Visibility of `pub` items. Every other visibility is the container index of the module it is restricted to.
pub const PUBLIC: u32 = NONE;

pub const NS_TYPE: u32 = 0;
pub const NS_VALUE: u32 = 1;
pub const NS_MACRO: u32 = 2;

/// `Res`: `class << 28 | payload`. Zero means "not resolved yet" (in an entry) or "no resolution" (in an output).
pub mod res {
    pub const SHIFT: u32 = 28;
    pub const MASK: u32 = (1 << SHIFT) - 1;
    /// An item; payload = DefId. In the value namespace the DefId of a tuple or unit struct / variant is its
    /// constructor.
    pub const DEF: u32 = 1;
    /// A primitive type; payload = index into `PRIM_NAMES`.
    pub const PRIM: u32 = 2;
    /// `Self` inside a trait; payload = DefId of the trait.
    pub const SELF_TY_PARAM: u32 = 3;
    /// `Self` inside an impl or an ADT definition; payload = DefId of the impl or ADT.
    pub const SELF_TY_ALIAS: u32 = 4;
    /// A local variable; payload = arena node of its binding pattern (body results only).
    pub const LOCAL: u32 = 5;
    /// Resolution failed (unresolved name, privacy or ambiguity errors set bits in the path flags).
    pub const ERR: u32 = 6;
    /// `Self` as a value (tuple/unit struct constructor through `Self`); payload = DefId of the impl.
    pub const SELF_CTOR: u32 = 7;

    pub const fn make(class: u32, payload: u32) -> u32 {
        class << SHIFT | payload
    }
    pub const fn class(r: u32) -> u32 {
        r >> SHIFT
    }
    pub const fn payload(r: u32) -> u32 {
        r & MASK
    }
    pub const fn def(d: u32) -> u32 {
        make(DEF, d)
    }
}

/// Value of an entry whose import was resolved and found nothing in that namespace.
pub const ABSENT: u32 = NONE;

/// Primitive type names, in `Res::PRIM` order.
pub const PRIM_NAMES: [&str; 19] = [
    "i8", "i16", "i32", "i64", "i128", "isize", "u8", "u16", "u32", "u64", "u128", "usize", "f16", "f32", "f64",
    "f128", "bool", "char", "str",
];

/// Def kinds (`DefInfo` word 1, bits 0..8).
pub mod dk {
    pub const MOD: u32 = 1;
    pub const STRUCT: u32 = 2;
    pub const UNION: u32 = 3;
    pub const ENUM: u32 = 4;
    pub const VARIANT: u32 = 5;
    pub const TRAIT: u32 = 6;
    pub const TRAIT_ALIAS: u32 = 7;
    pub const TY_ALIAS: u32 = 8;
    pub const FOREIGN_TY: u32 = 9;
    pub const ASSOC_TY: u32 = 10;
    pub const TY_PARAM: u32 = 11;
    pub const FN: u32 = 12;
    pub const CONST: u32 = 13;
    pub const CONST_PARAM: u32 = 14;
    pub const STATIC: u32 = 15;
    pub const ASSOC_FN: u32 = 16;
    pub const ASSOC_CONST: u32 = 17;
    pub const IMPL: u32 = 18;
    pub const MACRO: u32 = 19;
    pub const EXTERN_CRATE: u32 = 20;
    pub const FIELD: u32 = 21;
    pub const FOREIGN_MOD: u32 = 22;
    /// Names for printing, indexed by kind.
    pub const NAMES: [&str; 23] = [
        "?",
        "mod",
        "struct",
        "union",
        "enum",
        "variant",
        "trait",
        "trait_alias",
        "ty_alias",
        "foreign_ty",
        "assoc_ty",
        "ty_param",
        "fn",
        "const",
        "const_param",
        "static",
        "assoc_fn",
        "assoc_const",
        "impl",
        "macro",
        "extern_crate",
        "field",
        "foreign_mod",
    ];
}

/// Attribute summary bits of a def (`DefInfo` word 1, bits 8..16).
pub mod da {
    pub const MACRO_EXPORT: u32 = 1;
    pub const MACRO_USE: u32 = 2;
    pub const PRELUDE_IMPORT: u32 = 4;
    pub const NON_EXHAUSTIVE: u32 = 8;
    pub const NO_IMPLICIT_PRELUDE: u32 = 16;
    pub const BUILTIN_MACRO: u32 = 32;
    /// Tuple or unit struct / variant: also defines a constructor in the value namespace.
    pub const HAS_CTOR: u32 = 64;
    /// The def lives at module level (it has an entry in a name table).
    pub const IN_TABLE: u32 = 128;
}

/// Path segment words of the import and query paths. Plain segments are symbol ids (< `SEG_SPECIAL`).
pub mod seg {
    pub const SPECIAL: u32 = 0xF000_0000;
    /// Leading `::`.
    pub const ROOT: u32 = 0xF000_0001;
    pub const CRATE: u32 = 0xF000_0002;
    pub const SELF_MOD: u32 = 0xF000_0003;
    pub const SUPER: u32 = 0xF000_0004;
    pub const SELF_TY: u32 = 0xF000_0005;
    /// `$crate` of crate `k` is `DOLLAR | k`.
    pub const DOLLAR: u32 = 0xF100_0000;
}

/// Flags of a resolved path (`PathTable::flags`), next to the number of unresolved trailing segments (bits 0..8).
pub mod pf {
    pub const REST_MASK: u32 = 0xFF;
    pub const UNRESOLVED: u32 = 1 << 8;
    pub const PRIVATE: u32 = 1 << 9;
    pub const AMBIGUOUS: u32 = 1 << 10;
    /// The path has a qualified self type (`<T as Trait>::Name`).
    pub const QSELF: u32 = 1 << 11;
    /// The path was not resolved because it lies inside a body (see `bodies`).
    pub const IN_BODY: u32 = 1 << 12;
}

/// Import record flags.
pub mod imp {
    pub const GLOB: u32 = 1;
    /// `use a::{self}`: imports the module `a` in the type namespace only.
    pub const SELF_IMPORT: u32 = 2;
    /// A glob that only sets the crate's prelude (`#[prelude_import]` or the injected prelude).
    pub const PRELUDE: u32 = 4;
    /// `as _`
    pub const UNDERSCORE: u32 = 8;
    /// The path of a 2015 edition crate (root-relative).
    pub const EDITION_2015: u32 = 16;
    /// A synthetic import that does nothing (the crate has no injected prelude).
    pub const INACTIVE: u32 = 32;
}

/// Well-known symbols the shaders compare against. Everything except `crate`, `self`, `super` and `Self` has to
/// be supplied by the caller (`input::WellKnown`) until `concorde-lex` pre-seeds them.
pub const N_WK: usize = 32;
pub mod wk {
    pub const MACRO_EXPORT: usize = 0;
    pub const MACRO_USE: usize = 1;
    pub const PRELUDE_IMPORT: usize = 2;
    pub const NON_EXHAUSTIVE: usize = 3;
    pub const NO_IMPLICIT_PRELUDE: usize = 4;
    pub const BUILTIN_MACRO: usize = 5;
    pub const DOLLAR_CRATE: usize = 6;
    pub const UNDERSCORE: usize = 7;
    /// 8..27: primitive type names, in `PRIM_NAMES` order.
    pub const PRIM0: usize = 8;
}

/// Counter slots (`counts` buffer). A slot is the item count of one list; `args` has the indirect dispatch record
/// of every slot.
pub mod slot {
    pub const NODES: usize = 0;
    pub const BLOCKS: usize = 1;
    pub const ITEMS: usize = 2;
    pub const PATHS: usize = 3;
    pub const DEFS: usize = 4;
    pub const CONTS: usize = 5;
    pub const IMPORTS: usize = 6;
    pub const GLOBS: usize = 7;
    pub const ENTRIES: usize = 8;
    pub const SEGS: usize = 9;
    pub const IMP_REAL: usize = 10;
    pub const N: usize = 16;
    /// Word stride of `Resolved::counts_aligned` (`64` `u32`s = `256` bytes, required by `MTLGPUFamilyMac2`
    /// `constant` buffer offset alignment).
    pub const STRIDE: usize = 64;
}

/// Counter / error words of the `status` buffer.
pub mod st {
    pub const OVERFLOW: usize = 0;
    pub const CHANGED0: usize = 8;
    pub const ROUNDS_MAX: usize = 16;
    /// Number of imports left unresolved after the fixpoint (and the lenient pass).
    pub const UNRESOLVED: usize = 1;
    pub const AMBIGUOUS: usize = 2;
    pub const DUPLICATES: usize = 3;
    pub const DEPTH_OVERFLOW: usize = 4;
    pub const PRIVATE: usize = 5;
    /// Number of `extern crate` items found in crate roots (rows of the dynamic extern prelude; past the table's
    /// `Params::dyn_cap` rows: `OVERFLOW` bit 32, and the run is repeated with a larger table).
    pub const DYN_EXT: usize = 6;
    /// Threads of the header kernels whose loop ran out of fuel (`fuel`); nonzero fails the resolution.
    pub const FUEL: usize = 7;
    /// Per round: imports that changed, imports still pending after the round.
    pub const PEND0: usize = 24;
    /// The lenient pass (`res_import_final`), resumable across command buffers: its pass, the next import, whether
    /// the pass changed something, and 1 once it is done.
    pub const FIN_PASS: usize = 40;
    pub const FIN_NEXT: usize = 41;
    pub const FIN_ANY: usize = 42;
    pub const FIN_DONE: usize = 43;
    /// The pools of the command buffers of one chain (`crate::gpu::Gpu`), one word each: command buffer `k` of the
    /// chain charges word `POOL0 + k % POOLS`. Its first dispatch arms it (`res_arm`) with the value the host wrote
    /// before committing it (in a buffer of the chain's own), if the word of the buffer before it is still alive, so a
    /// runaway stops the rest of the chain; the host reads what is left after it completed (0: a thread ran out).
    pub const POOL0: usize = 48;
    pub const POOLS: usize = 64;
    /// A word that is always 1: what the first command buffer of a chain arms its pool from.
    pub const ONE: usize = 44;
    pub const WORDS: usize = POOL0 + POOLS;
}

/// Loop budgets of the kernels (GPU safety rule 0). Every loop that walks the arena or the tables counts its steps and
/// stops at its budget, reporting through a status word (`ovf::FUEL`, `st::FUEL`, `bst::FUEL`) instead of relying on
/// the data to end it. The budgets come from the maxima the CPU twin measured on the std graph with every body in the
/// arena (`FORMAT.md`, "Fuel"), with a wide margin; the twin (`crate::twin`) uses the same constants.
pub mod fuel {
    /// Steps up the parent chain of one arena node (measured: 56, the deepest node of the std graph). A chain is as long
    /// as the program nests, and legal input nests deep: a left-associative `a + b + ...` of N terms is N binary nodes
    /// deep, and an item in a block at its bottom walks all of them (`concorde-front/tests/deep_nesting.rs`, 6,000
    /// terms).
    pub const UP: u32 = 1 << 16;
    /// Children of one node walked with `c += size[c]`, or the nodes of a small subtree (a `use` item, a parameter
    /// list) (measured: 3,668 children of one node, 128 in one loop of the body walk).
    pub const KIDS: u32 = 1 << 16;
    /// Nodes of one body, the body walk (measured: 4,467, the largest body).
    pub const WALK: u32 = 1 << 20;
    /// Steps up the def parent chain (measured: 10).
    pub const DEFS: u32 = 256;
    /// Steps up the module chain of a container (measured: 7).
    pub const CONTS: u32 = 256;
    /// Steps of one name lookup (measured: 135, a name that is nowhere looked up from every container).
    pub const LOOK: u32 = 1 << 14;
    /// Segments of one import path walked as module prefixes (`walk_prefix`; real paths have a handful).
    pub const SEGS: u32 = 1 << 12;
    /// Steps of one scan of a body's locals in scope (the first segment's lookup, the or-pattern check, the
    /// compaction of `add_local`): at most the body's locals.
    pub const LOCALS: u32 = 1 << 16;
}

/// Fuel in time (`docs/GPU-SAFETY.md`, `concorde_gpu::safety`), what bounds the GPU time of every command buffer
/// whatever the input. Each thread of a looping kernel has a cap (`RES_CAP_*`): the steps it may take in all its loops
/// together, where every step of every loop it runs, in the kernel or a helper, binary searches included, takes one on
/// top of that loop's own budget (`fuel`). All threads of a command buffer prepay their steps from the buffer's pool
/// (`CHUNK` at a time), with no free steps, so together they take at most the pool. A thread that runs out
/// empties the pool; the threads after it run with no fuel (every loop ends at its first step, as a spent budget ends
/// it, and every thread writes its outputs: nothing reads a slot nobody wrote), and the stage is redone (`pipeline.rs`: the
/// header resolution once more with the wide caps, the body resolver and the header pass on their CPU twin); only a run
/// that runs out with the wide caps, or a twin that runs out of a loop's budget, fails. The host checks every command
/// buffer against `safety::TARGET_MS` in the conservative class (`safety::branchy_buffer_ms`) before committing it
/// (`crate::bound`).
///
/// Each cap says the most steps one thread took (`twin::steps`, `concorde-front/examples/resolve_fuel.rs`: the std
/// graph with every body, and the 6,000-term chain of `concorde-front/tests/deep_nesting.rs`, legal input whose parent
/// chains are as long as it nests) and its margin over std's. `WIDE_*` are the caps of a wide run (`Params::wide`,
/// `Limits::wide`): as many steps as the loops' own budgets let a thread of legal input take (a walk to the root of
/// `fuel::UP`), each such dispatch in a command buffer of its own.
pub mod cap {
    /// The largest run a thread prepays from the pool at a time (runs double from 1 up to it, `FUEL_MSL`). The
    /// out-of-line helpers take the thread's fuel by value and return it: written through `thread` references it came
    /// back wrong now and then on this GPU (`common.metal`, docs/GPU-SAFETY.md "Out-of-line calls"; `res_paths` then
    /// flagged a std path PRIVATE in about 1 run of 25, which `tests/determinism.rs` catches).
    pub const CHUNK: u32 = 16;
    /// Four walks to the root per thread, only with dead nodes (the front has none: 0 steps); with them 56 deep on
    /// std's harness arena.
    pub const SEL: u32 = 1 << 10;
    pub const WIDE_SEL: u32 = 1 << 16;
    /// 23 on std (5.6x), 6,006 on the deep chain.
    pub const CLASSIFY: u32 = 1 << 7;
    pub const WIDE_CLASSIFY: u32 = (1 << 16) + (1 << 10);
    /// 33 (7.8x).
    pub const DEF_SCATTER: u32 = 1 << 8;
    pub const WIDE_DEF_SCATTER: u32 = 1 << 14;
    /// 49 on std (5.2x), 6,023 deep.
    pub const DEF_PARENT: u32 = 1 << 8;
    pub const WIDE_DEF_PARENT: u32 = (1 << 16) + (1 << 10);
    /// 24 (10x): module chains of at most `fuel::CONTS`.
    pub const DEF_MODULE: u32 = 1 << 8;
    pub const WIDE_DEF_MODULE: u32 = 1 << 10;
    /// 17 (15x).
    pub const CROOT: u32 = 1 << 8;
    pub const WIDE_CROOT: u32 = 1 << 10;
    /// 14 (73x; no wide cap: the kernel has no `Params`).
    pub const DEF_VIS: u32 = 1 << 10;
    /// 12 (21x).
    pub const ENT_ITEMS: u32 = 1 << 8;
    pub const WIDE_ENT_ITEMS: u32 = 1 << 16;
    /// 18 (57x; no wide cap).
    pub const IMP_COUNT: u32 = 1 << 10;
    /// 84 (6.1x).
    pub const IMP_EMIT: u32 = 1 << 9;
    pub const WIDE_IMP_EMIT: u32 = 1 << 14;
    /// 127 on std (21 crates); scales with `n_crates * log2(n_ext)` (~5k on 380-crate Bevy).
    pub const SYNTH: u32 = 1 << 13;
    pub const WIDE_SYNTH: u32 = 1 << 15;
    /// 1,042, an import's resolution on the final tables (3.9x).
    pub const ROUND: u32 = 1 << 12;
    pub const WIDE_ROUND: u32 = 1 << 14;
    /// The lenient pass's one thread per command buffer; it stops to resume in the next one when fewer than
    /// `WIDE_ROUND` steps are left, so one import never takes more than in a round.
    pub const FINAL: u32 = 1 << 16;
    /// 394 on std (5.2x), 6,008 deep.
    pub const PATHS: u32 = 1 << 11;
    pub const WIDE_PATHS: u32 = (1 << 16) + (1 << 11);
    /// Provisional: `resolve_segs` as in `res_paths` without the walk up (394 there).
    pub const QUERY: u32 = 1 << 14;
    /// 4,466 on std (3.7x), 12,030 deep.
    pub const BODY_COUNT: u32 = 1 << 14;
    /// 31,896 on std (2.1x), 33,673 deep: the longest body's walk; a body that needs more is resolved by the twin.
    pub const BODY_PATHS: u32 = 1 << 16;
    /// 363 on std, 12,020 deep; matches `BODY_COUNT` (`8.19 ms` worst case) so dense proc-macro `const _: () = { impl ... }`
    /// leaves do not trip the per-thread cap and force a full `collect` redo.
    pub const HEAD_COUNT: u32 = 1 << 14;
    /// 8,823 on std (3.7x), 12,253 deep (`16.38 ms` worst case, leaving `32.4M` pool steps/CB so `hello_m3` stays 1 CB).
    pub const HEAD_PATHS: u32 = 1 << 15;
    /// 18 (7x).
    pub const MERGE: u32 = 1 << 7;
    /// `#define` names and values (`RES_CAP_*`, and `RES_WIDE_*` of the kernels that have a wide cap), for
    /// `msl_header`.
    pub const ALL: [(&str, u32, u32); 20] = [
        ("SEL", SEL, WIDE_SEL),
        ("CLASSIFY", CLASSIFY, WIDE_CLASSIFY),
        ("DEF_SCATTER", DEF_SCATTER, WIDE_DEF_SCATTER),
        ("DEF_PARENT", DEF_PARENT, WIDE_DEF_PARENT),
        ("DEF_MODULE", DEF_MODULE, WIDE_DEF_MODULE),
        ("CROOT", CROOT, WIDE_CROOT),
        ("DEF_VIS", DEF_VIS, DEF_VIS),
        ("ENT_ITEMS", ENT_ITEMS, WIDE_ENT_ITEMS),
        ("IMP_COUNT", IMP_COUNT, IMP_COUNT),
        ("IMP_EMIT", IMP_EMIT, WIDE_IMP_EMIT),
        ("SYNTH", SYNTH, WIDE_SYNTH),
        ("ROUND", ROUND, WIDE_ROUND),
        ("FINAL", FINAL, FINAL),
        ("PATHS", PATHS, WIDE_PATHS),
        ("QUERY", QUERY, QUERY),
        ("BODY_COUNT", BODY_COUNT, BODY_COUNT),
        ("BODY_PATHS", BODY_PATHS, BODY_PATHS),
        ("HEAD_COUNT", HEAD_COUNT, HEAD_COUNT),
        ("HEAD_PATHS", HEAD_PATHS, HEAD_PATHS),
        ("MERGE", MERGE, MERGE),
    ];

    /// The cap of the kernel named `name` in `ALL` (`wide`: in a wide run).
    pub fn of(name: &str, wide: bool) -> u32 {
        let c = ALL.iter().find(|c| c.0 == name).unwrap_or_else(|| panic!("no resolver cap {name}"));
        if wide { c.2 } else { c.1 }
    }
}

/// Pools: what each dispatch adds to the pool of the command buffer it lands in (`crate::gpu::Gpu`), from what its
/// threads took on the std graph with every body (`twin::steps`, each thread prepaying in runs that double up to
/// `cap::CHUNK`: `safety::prepaid`) times
/// `MARGIN`, scaled by the arena's size (`share`). A dispatch whose share does not fit beside the
/// others starts a command buffer of its own; `res_paths` and the body resolver's paths are cut into parts so that
/// each part's share fits.
pub mod pool {
    /// What a pool holds over what the std graph took, and how much more a wide run's do.
    pub const MARGIN: u64 = 4;
    pub const WIDE: u64 = 4;
    /// The arena of the std graph with every body, which the steps below were measured on.
    pub const STD_NODES: u64 = 2_506_657;
    /// Steps the threads of each kernel took on the std graph (prepaid).
    /// The std graph's harness arena carries dead nodes (`cfg`), so its selection walks parent chains: 6.6M steps
    /// prepaid, unlike the front's dead-less input. `MARGIN` over the measured 4M raw steps keeps it under the cap's
    /// command-buffer room while paying for the walks.
    pub const SEL: u64 = 4_000_000;
    pub const CLASSIFY: u64 = 337_180;
    pub const DEF_SCATTER: u64 = 841_055;
    pub const DEF_PARENT: u64 = 5_103_304;
    pub const DEF_MODULE: u64 = 863_633;
    pub const CROOT: u64 = 651;
    pub const DEF_VIS: u64 = 1_035;
    pub const ENT_ITEMS: u64 = 4_234;
    pub const IMP_COUNT: u64 = 72_038;
    pub const IMP_EMIT: u64 = 572_166;
    pub const SYNTH: u64 = 127;
    /// One round with every import pending (a bound: std's rounds take a sixth of it).
    pub const ROUND: u64 = 783_389;
    pub const PATHS: u64 = 19_120_850;
    /// The body resolver: its counting pass 2.06M and its paths 14.6M for the 1.46M body nodes of the std graph (per
    /// body node, `BODY_NODES`), the merge 0.83M; the header pass 0.16M and 3.19M.
    pub const BODY_NODES: u64 = 1_459_743;
    pub const BODY_COUNT: u64 = 2_062_849;
    pub const BODY_PATHS: u64 = 14_615_601;
    pub const MERGE: u64 = 832_846;
    /// The body records of the std graph (what the merge's steps are over).
    pub const BODY_RECS: u64 = 387_594;
    pub const HEAD_COUNT: u64 = 159_825;
    pub const HEAD_PATHS: u64 = 3_187_937;
    /// The smallest share of a dispatch (a tiny input's).
    pub const MIN: u64 = 1 << 12;
    /// The largest pool of one command buffer: with a dispatch of the widest cap (2^16 steps, 32.8 ms) it stays under
    /// `safety::TARGET_MS` (13.1 ms).
    pub const MAX: u64 = 3 << 22;

    /// `MARGIN` times what a dispatch of std's `steps` takes on an arena of `nodes` nodes (at least `MIN`).
    pub fn share(steps: u64, nodes: u64) -> u64 {
        scaled(MARGIN * steps, nodes)
    }

    /// `steps` on the std graph scaled to an arena of `nodes` nodes (at least `MIN`).
    pub fn scaled(steps: u64, nodes: u64) -> u64 {
        steps.saturating_mul(nodes.max(1)).div_ceil(STD_NODES).max(MIN)
    }

    /// The share of one import round: `ROUND` is already a bound (every import pending in the round, where std's
    /// rounds take a sixth of it), so half again of it.
    pub fn round(nodes: u64) -> u64 {
        scaled(ROUND + ROUND / 2, nodes)
    }

    /// One command buffer of the lenient pass (one thread: twice its cap, so a thread that takes its whole cap does
    /// not empty it).
    pub const FINAL: u64 = 2 * super::cap::FINAL as u64;
    /// Provisional: 2,048 steps a query (std hello's took 235 on average), at most what fits beside the cap in one
    /// command buffer (`query::PART` queries at most: 613 each).
    pub const QUERY: u64 = 2048;
}

/// Bits of the `ovf` word the lookup and path helpers report through.
pub mod ovf {
    /// A glob chain deeper than the lookup's explicit stack.
    pub const DEPTH: u32 = 1;
    /// A loop ran out of fuel.
    pub const FUEL: u32 = 2;
}

/// Status bits of one body (`Resolved::resolve_bodies`).
pub mod bst {
    /// The locals slice overflowed (the call retries with a bigger one).
    pub const LOCALS: u32 = 1;
    /// More than `BODY_BLOCKS` nested blocks with items or `use`s.
    pub const BLOCKS: u32 = 2;
    /// A glob chain deeper than the lookup's explicit stack.
    pub const DEPTH: u32 = 4;
    /// A loop ran out of fuel.
    pub const FUEL: u32 = 8;
    /// More path records than the counting pass found.
    pub const OUT: u32 = 16;
    /// No def above the body leaf (nothing resolved; the body's records are zero).
    pub const OWNER: u32 = 32;
}

/// `#define`s of everything above and of the AST kinds, flags and token classes the shaders test.
pub fn msl_header() -> String {
    use std::fmt::Write;
    let mut s = String::from("#include <metal_stdlib>\nusing namespace metal;\n");
    macro_rules! defs {
        ($pfx:literal, $m:path : $($name:ident),+ $(,)?) => {
            $(let _ = writeln!(s, "#define {}{} {}u", $pfx, stringify!($name), { use $m as _m; _m::$name as u64 });)+
        };
        ($($name:ident = $val:expr),+ $(,)?) => {
            $(let _ = writeln!(s, "#define {} {}u", stringify!($name), $val as u64);)+
        };
    }
    defs!(NONE = NONE, PUBLIC = PUBLIC, NS_TYPE = 0, NS_VALUE = 1, NS_MACRO = 2, ABSENT = ABSENT, RES_SHIFT = res::SHIFT, RES_MASK = res::MASK);
    defs!("RC_", res: DEF, PRIM, SELF_TY_PARAM, SELF_TY_ALIAS, LOCAL, ERR, SELF_CTOR);
    for (i, n) in dk::NAMES.iter().enumerate().skip(1) {
        let _ = writeln!(s, "#define DK_{} {}u", n.to_uppercase(), i);
    }
    defs!("DA_", da: MACRO_EXPORT, MACRO_USE, PRELUDE_IMPORT, NON_EXHAUSTIVE, NO_IMPLICIT_PRELUDE, BUILTIN_MACRO, HAS_CTOR, IN_TABLE);
    defs!("SEG_", seg: SPECIAL, ROOT, CRATE, SELF_MOD, SUPER, SELF_TY, DOLLAR);
    defs!("PF_", pf: REST_MASK, UNRESOLVED, PRIVATE, AMBIGUOUS, QSELF, IN_BODY);
    defs!("IMP_", imp: GLOB, SELF_IMPORT, PRELUDE, UNDERSCORE, EDITION_2015, INACTIVE);
    defs!("WK_", wk: MACRO_EXPORT, MACRO_USE, PRELUDE_IMPORT, NON_EXHAUSTIVE, NO_IMPLICIT_PRELUDE, BUILTIN_MACRO, DOLLAR_CRATE, UNDERSCORE, PRIM0);
    defs!("ST_", st: OVERFLOW, CHANGED0, UNRESOLVED, AMBIGUOUS, DUPLICATES, DEPTH_OVERFLOW, PRIVATE, DYN_EXT, FUEL, PEND0, FIN_PASS, FIN_NEXT, FIN_ANY, FIN_DONE, POOL0, ONE);
    defs!("FUEL_", fuel: UP, KIDS, WALK, DEFS, CONTS, LOOK, SEGS, LOCALS);
    defs!(RES_CHUNK = cap::CHUNK);
    for (n, v, w) in cap::ALL {
        let _ = writeln!(s, "#define RES_CAP_{n} {v}u\n#define RES_WIDE_{n} {w}u");
    }
    defs!(OVF_DEPTH = ovf::DEPTH, OVF_FUEL = ovf::FUEL);
    defs!("BST_", bst: LOCALS, BLOCKS, DEPTH, FUEL, OUT, OWNER);
    defs!("SLOT_", slot: NODES, BLOCKS, ITEMS, PATHS, DEFS, CONTS, IMPORTS, GLOBS, ENTRIES, SEGS, STRIDE, IMP_REAL);
    for (name, k) in ast::ALL {
        let _ = writeln!(s, "#define K_{name} {}u", *k as u64);
    }
    defs!(
        "A_", ast:
        VIS_MASK, VIS_PRIV, VIS_PUB, VIS_CRATE, VIS_SELF, VIS_SUPER, VIS_IN,
        F_GLOBAL, F_QSELF, F_GLOB, F_GROUP, F_NAMED, F_TUPLE, F_TRAIT, F_ALIAS, F_INLINE,
        F_HAS_DEFAULT, F_HAS_BODY, F_PAT_REF, F_PAT_MUT, F_HAS_SUB, F_SHORTHAND, F_FI_SHORTHAND,
    );
    defs!(
        SYM_CRATE = concorde_lex::sym::KW_CRATE,
        SYM_SELF_LOWER = concorde_lex::sym::KW_SELF_LOWER,
        SYM_SELF_UPPER = concorde_lex::sym::KW_SELF_UPPER,
        SYM_SUPER = concorde_lex::sym::KW_SUPER,
        SYM_UNDERSCORE = concorde_lex::sym::UNDERSCORE,
    );
    s
}

/// WGSL constants equivalent to [`msl_header`]'s `#define`s, from the same Rust constants.
pub fn wgsl_header() -> String {
    use std::fmt::Write;
    let mut s = String::new();
    macro_rules! defs {
        ($pfx:literal, $m:path : $($name:ident),+ $(,)?) => {
            $(let _ = writeln!(s, "const {}{}: u32 = {}u;", $pfx, stringify!($name), { use $m as _m; _m::$name as u64 });)+
        };
        ($($name:ident = $val:expr),+ $(,)?) => {
            $(let _ = writeln!(s, "const {}: u32 = {}u;", stringify!($name), $val as u64);)+
        };
    }
    defs!(NONE = NONE, PUBLIC = PUBLIC, NS_TYPE = NS_TYPE, NS_VALUE = NS_VALUE, NS_MACRO = NS_MACRO, ABSENT = ABSENT, RES_SHIFT = res::SHIFT, RES_MASK = res::MASK);
    defs!("RC_", res: DEF, PRIM, SELF_TY_PARAM, SELF_TY_ALIAS, LOCAL, ERR, SELF_CTOR);
    for (i, n) in dk::NAMES.iter().enumerate().skip(1) {
        let _ = writeln!(s, "const DK_{}: u32 = {}u;", n.to_uppercase(), i);
    }
    defs!("DA_", da: MACRO_EXPORT, MACRO_USE, PRELUDE_IMPORT, NON_EXHAUSTIVE, NO_IMPLICIT_PRELUDE, BUILTIN_MACRO, HAS_CTOR, IN_TABLE);
    defs!("SEG_", seg: SPECIAL, ROOT, CRATE, SELF_MOD, SUPER, SELF_TY, DOLLAR);
    defs!("PF_", pf: REST_MASK, UNRESOLVED, PRIVATE, AMBIGUOUS, QSELF, IN_BODY);
    defs!("IMP_", imp: GLOB, SELF_IMPORT, PRELUDE, UNDERSCORE, EDITION_2015, INACTIVE);
    defs!("WK_", wk: MACRO_EXPORT, MACRO_USE, PRELUDE_IMPORT, NON_EXHAUSTIVE, NO_IMPLICIT_PRELUDE, BUILTIN_MACRO, DOLLAR_CRATE, UNDERSCORE, PRIM0);
    defs!("ST_", st: OVERFLOW, CHANGED0, UNRESOLVED, AMBIGUOUS, DUPLICATES, DEPTH_OVERFLOW, PRIVATE, DYN_EXT, FUEL, PEND0, FIN_PASS, FIN_NEXT, FIN_ANY, FIN_DONE, POOL0, ONE);
    defs!("FUEL_", fuel: UP, KIDS, WALK, DEFS, CONTS, LOOK, SEGS, LOCALS);
    defs!(RES_CHUNK = cap::CHUNK);
    for (n, v, w) in cap::ALL {
        let _ = writeln!(s, "const RES_CAP_{}: u32 = {}u;\nconst RES_WIDE_{}: u32 = {}u;", n, v, n, w);
    }
    defs!(OVF_DEPTH = ovf::DEPTH, OVF_FUEL = ovf::FUEL);
    defs!("BST_", bst: LOCALS, BLOCKS, DEPTH, FUEL, OUT, OWNER);
    defs!("SLOT_", slot: NODES, BLOCKS, ITEMS, PATHS, DEFS, CONTS, IMPORTS, GLOBS, ENTRIES, SEGS, IMP_REAL, STRIDE);
    for (name, k) in ast::ALL {
        let _ = writeln!(s, "const K_{}: u32 = {}u;", name, *k as u64);
    }
    defs!(
        "A_", ast:
        VIS_MASK, VIS_PRIV, VIS_PUB, VIS_CRATE, VIS_SELF, VIS_SUPER, VIS_IN,
        F_GLOBAL, F_QSELF, F_GLOB, F_GROUP, F_NAMED, F_TUPLE, F_TRAIT, F_ALIAS, F_INLINE,
        F_HAS_DEFAULT, F_HAS_BODY, F_PAT_REF, F_PAT_MUT, F_HAS_SUB, F_SHORTHAND, F_FI_SHORTHAND,
    );
    defs!(
        SYM_CRATE = concorde_lex::sym::KW_CRATE,
        SYM_SELF_LOWER = concorde_lex::sym::KW_SELF_LOWER,
        SYM_SELF_UPPER = concorde_lex::sym::KW_SELF_UPPER,
        SYM_SUPER = concorde_lex::sym::KW_SUPER,
        SYM_UNDERSCORE = concorde_lex::sym::UNDERSCORE,
    );
    s
}
