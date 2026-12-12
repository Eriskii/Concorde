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
    /// Number of `extern crate` items found in crate roots (rows of the dynamic extern prelude).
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
    /// The pools of the command buffers committed together (`cap`, `pool`), one word each: the host writes a pool
    /// before the commit and reads what is left after it (0: a thread ran out of fuel).
    pub const POOL0: usize = 44;
    pub const POOLS: usize = 4;
    pub const WORDS: usize = 48;
}

/// Loop budgets of the kernels (GPU safety rule 0). Every loop that walks the arena or the tables counts its steps and
/// stops at its budget, reporting through a status word (`ovf::FUEL`, `st::FUEL`, `bst::FUEL`) instead of relying on
/// the data to end it. The budgets come from the maxima the CPU twin measured on the std graph with every body in the
/// arena (`FORMAT.md`, "Fuel"), with a wide margin; the twin (`crate::twin`) uses the same constants.
pub mod fuel {
    /// Steps up the parent chain of one arena node (measured: 56, the deepest node of the std graph). A chain is as long
    /// as the program nests, and legal input nests deep: a left-associative `a + b + ...` of N terms is N binary nodes
    /// deep, and an item in a block at its bottom walks all of them (`concorde-front/tests/deep_nesting.rs`, 6,000
    /// terms). Was 1,024, which such input hit.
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
/// top of that loop's own budget (`fuel`). All threads of a command buffer prepay their steps `CHUNK` at a time from
/// the buffer's pool (`pool`), with no free steps, so together they take at most the pool. A thread that runs out
/// empties the pool, every thread that starts after that stops at once, and the host fails the stage (never a retry).
/// The host checks every command buffer against `safety::TARGET_MS` before committing it (`crate::bound`).
///
/// Each cap says the most steps one thread took (`twin::steps`, `concorde-front/examples/resolve_fuel.rs`: the std
/// graph with every body, and the 6,000-term chain of `concorde-front/tests/deep_nesting.rs`, legal input whose parent
/// chains are as long as it nests) and its margin over the larger (`FORMAT.md`, "Fuel").
pub mod cap {
    /// Steps a thread prepays from the pool at a time.
    pub const CHUNK: u32 = 16;
    /// Provisional: the front has no dead nodes (0 steps); with them, four walks to the root.
    pub const SEL: u32 = 1 << 13;
    /// 23 on std, 6,006 deep (5.5x).
    pub const CLASSIFY: u32 = 1 << 15;
    /// 33 (31x).
    pub const DEF_SCATTER: u32 = 1 << 10;
    /// 49 on std, 6,023 deep (5.4x).
    pub const DEF_PARENT: u32 = 1 << 15;
    /// 24 (42x).
    pub const DEF_MODULE: u32 = 1 << 10;
    /// 17 (15x).
    pub const CROOT: u32 = 1 << 8;
    /// 14 (73x).
    pub const DEF_VIS: u32 = 1 << 10;
    /// 12 (341x).
    pub const ENT_ITEMS: u32 = 1 << 12;
    /// 18 (113x).
    pub const IMP_COUNT: u32 = 1 << 11;
    /// 84 (48x).
    pub const IMP_EMIT: u32 = 1 << 12;
    /// 127 (32x).
    pub const SYNTH: u32 = 1 << 12;
    /// 1,042, an import's resolution on the final tables (15.7x).
    pub const ROUND: u32 = 1 << 14;
    /// The lenient pass's one thread per command buffer; it stops to resume in the next one when fewer than `ROUND`
    /// steps are left, so one import never takes more than in a round.
    pub const FINAL: u32 = 1 << 17;
    /// 394 on std, 6,008 deep (5.5x).
    pub const PATHS: u32 = 1 << 15;
    /// Provisional: `resolve_segs` as in `res_paths` without the walk up (394 there).
    pub const QUERY: u32 = 1 << 14;
    /// 4,466 on std, 12,030 deep (5.4x).
    pub const BODY_COUNT: u32 = 1 << 16;
    /// 31,896 on std, 33,673 deep (3.9x): as much as `safety::TARGET_MS` allows with its pool.
    pub const BODY_PATHS: u32 = 1 << 17;
    /// 363 on std, 12,020 deep (5.5x).
    pub const HEAD_COUNT: u32 = 1 << 16;
    /// 8,823 on std, 12,253 deep (5.3x).
    pub const HEAD_PATHS: u32 = 1 << 16;
    /// 18 (14x).
    pub const MERGE: u32 = 1 << 8;
    /// `#define` names and values, for `msl_header`.
    pub const ALL: [(&str, u32); 20] = [
        ("SEL", SEL),
        ("CLASSIFY", CLASSIFY),
        ("DEF_SCATTER", DEF_SCATTER),
        ("DEF_PARENT", DEF_PARENT),
        ("DEF_MODULE", DEF_MODULE),
        ("CROOT", CROOT),
        ("DEF_VIS", DEF_VIS),
        ("ENT_ITEMS", ENT_ITEMS),
        ("IMP_COUNT", IMP_COUNT),
        ("IMP_EMIT", IMP_EMIT),
        ("SYNTH", SYNTH),
        ("ROUND", ROUND),
        ("FINAL", FINAL),
        ("PATHS", PATHS),
        ("QUERY", QUERY),
        ("BODY_COUNT", BODY_COUNT),
        ("BODY_PATHS", BODY_PATHS),
        ("HEAD_COUNT", HEAD_COUNT),
        ("HEAD_PATHS", HEAD_PATHS),
        ("MERGE", MERGE),
    ];
}

/// The pool of each kind of command buffer: the steps all its threads may take together (`cap`), with what the threads
/// of that buffer took on the std graph (`twin::steps`, each thread rounding up to whole chunks) and the margin.
pub mod pool {
    /// Select, classify, defs, containers, visibility: 11.0M (6.1x).
    pub const DEFS: u64 = 1 << 26;
    /// Entries, import records, globs: 0.14M (58x); `res_imp_emit` has a pool of its own: 0.57M (14.7x).
    pub const ENTRIES: u64 = 1 << 23;
    pub const IMP_EMIT: u64 = 1 << 23;
    /// The 8 rounds of the import fixpoint of one command buffer: at most 6.3M, every import resolved in every round
    /// (5.3x).
    pub const ROUNDS: u64 = 1 << 25;
    /// The header paths (`res_paths`): 19.4M (5.2x).
    pub const PATHS: u64 = 3 << 25;
    /// One command buffer of the lenient pass (one thread: twice its cap, so a thread that takes its whole cap does
    /// not empty it).
    pub const FINAL: u64 = 2 * super::cap::FINAL as u64;
    /// Provisional: a command buffer of at most 2^16 queries (`query::PART`), 512 steps each.
    pub const QUERY: u64 = 1 << 25;
    /// The body resolver's counting pass: 2.2M (7.6x); the header pass's: 0.9M.
    pub const BODY_COUNT: u64 = 1 << 24;
    /// Its paths and the merge: 15.5M for the 1.46M body nodes of the std graph (4.3x); a part of the bodies has at
    /// most `bodies::PART_NODES` nodes.
    pub const BODY_PATHS: u64 = 1 << 26;
    /// The header pass's counting pass (0.9M, 4.7x) and its paths and merge (4.1M, 4.1x), one command buffer in the
    /// front's chain (`chained.rs`).
    pub const HEAD_COUNT: u64 = 1 << 22;
    pub const HEAD_PATHS: u64 = 1 << 24;
    /// A merge alone: 0.9M (19x).
    pub const MERGE: u64 = 1 << 24;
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
    let mut s = String::from("#include <metal_stdlib>\nusing namespace metal;\n");
    let mut def = |name: &str, v: u64| s.push_str(&format!("#define {name} {v}u\n"));
    def("NONE", NONE as u64);
    def("PUBLIC", PUBLIC as u64);
    def("NS_TYPE", 0);
    def("NS_VALUE", 1);
    def("NS_MACRO", 2);
    def("ABSENT", ABSENT as u64);
    def("RES_SHIFT", res::SHIFT as u64);
    def("RES_MASK", res::MASK as u64);
    for (n, v) in [
        ("DEF", res::DEF),
        ("PRIM", res::PRIM),
        ("SELF_TY_PARAM", res::SELF_TY_PARAM),
        ("SELF_TY_ALIAS", res::SELF_TY_ALIAS),
        ("LOCAL", res::LOCAL),
        ("ERR", res::ERR),
        ("SELF_CTOR", res::SELF_CTOR),
    ] {
        def(&format!("RC_{n}"), v as u64);
    }
    for (i, n) in dk::NAMES.iter().enumerate().skip(1) {
        def(&format!("DK_{}", n.to_uppercase()), i as u64);
    }
    for (n, v) in [
        ("MACRO_EXPORT", da::MACRO_EXPORT),
        ("MACRO_USE", da::MACRO_USE),
        ("PRELUDE_IMPORT", da::PRELUDE_IMPORT),
        ("NON_EXHAUSTIVE", da::NON_EXHAUSTIVE),
        ("NO_IMPLICIT_PRELUDE", da::NO_IMPLICIT_PRELUDE),
        ("BUILTIN_MACRO", da::BUILTIN_MACRO),
        ("HAS_CTOR", da::HAS_CTOR),
        ("IN_TABLE", da::IN_TABLE),
    ] {
        def(&format!("DA_{n}"), v as u64);
    }
    for (n, v) in [
        ("SPECIAL", seg::SPECIAL),
        ("ROOT", seg::ROOT),
        ("CRATE", seg::CRATE),
        ("SELF_MOD", seg::SELF_MOD),
        ("SUPER", seg::SUPER),
        ("SELF_TY", seg::SELF_TY),
        ("DOLLAR", seg::DOLLAR),
    ] {
        def(&format!("SEG_{n}"), v as u64);
    }
    for (n, v) in [
        ("REST_MASK", pf::REST_MASK),
        ("UNRESOLVED", pf::UNRESOLVED),
        ("PRIVATE", pf::PRIVATE),
        ("AMBIGUOUS", pf::AMBIGUOUS),
        ("QSELF", pf::QSELF),
        ("IN_BODY", pf::IN_BODY),
    ] {
        def(&format!("PF_{n}"), v as u64);
    }
    for (n, v) in [
        ("GLOB", imp::GLOB),
        ("SELF_IMPORT", imp::SELF_IMPORT),
        ("PRELUDE", imp::PRELUDE),
        ("UNDERSCORE", imp::UNDERSCORE),
        ("EDITION_2015", imp::EDITION_2015),
        ("INACTIVE", imp::INACTIVE),
    ] {
        def(&format!("IMP_{n}"), v as u64);
    }
    for (n, v) in [
        ("MACRO_EXPORT", wk::MACRO_EXPORT),
        ("MACRO_USE", wk::MACRO_USE),
        ("PRELUDE_IMPORT", wk::PRELUDE_IMPORT),
        ("NON_EXHAUSTIVE", wk::NON_EXHAUSTIVE),
        ("NO_IMPLICIT_PRELUDE", wk::NO_IMPLICIT_PRELUDE),
        ("BUILTIN_MACRO", wk::BUILTIN_MACRO),
        ("DOLLAR_CRATE", wk::DOLLAR_CRATE),
        ("UNDERSCORE", wk::UNDERSCORE),
        ("PRIM0", wk::PRIM0),
    ] {
        def(&format!("WK_{n}"), v as u64);
    }
    for (n, v) in [
        ("OVERFLOW", st::OVERFLOW),
        ("CHANGED0", st::CHANGED0),
        ("UNRESOLVED", st::UNRESOLVED),
        ("AMBIGUOUS", st::AMBIGUOUS),
        ("DUPLICATES", st::DUPLICATES),
        ("DEPTH_OVERFLOW", st::DEPTH_OVERFLOW),
        ("PRIVATE", st::PRIVATE),
        ("DYN_EXT", st::DYN_EXT),
        ("FUEL", st::FUEL),
        ("PEND0", st::PEND0),
        ("FIN_PASS", st::FIN_PASS),
        ("FIN_NEXT", st::FIN_NEXT),
        ("FIN_ANY", st::FIN_ANY),
        ("FIN_DONE", st::FIN_DONE),
    ] {
        def(&format!("ST_{n}"), v as u64);
    }
    for (n, v) in [
        ("UP", fuel::UP),
        ("KIDS", fuel::KIDS),
        ("WALK", fuel::WALK),
        ("DEFS", fuel::DEFS),
        ("CONTS", fuel::CONTS),
        ("LOOK", fuel::LOOK),
        ("SEGS", fuel::SEGS),
        ("LOCALS", fuel::LOCALS),
    ] {
        def(&format!("FUEL_{n}"), v as u64);
    }
    def("RES_CHUNK", cap::CHUNK as u64);
    for (n, v) in cap::ALL {
        def(&format!("RES_CAP_{n}"), v as u64);
    }
    def("OVF_DEPTH", ovf::DEPTH as u64);
    def("OVF_FUEL", ovf::FUEL as u64);
    for (n, v) in [
        ("LOCALS", bst::LOCALS),
        ("BLOCKS", bst::BLOCKS),
        ("DEPTH", bst::DEPTH),
        ("FUEL", bst::FUEL),
        ("OUT", bst::OUT),
        ("OWNER", bst::OWNER),
    ] {
        def(&format!("BST_{n}"), v as u64);
    }
    for (n, v) in [
        ("NODES", slot::NODES),
        ("BLOCKS", slot::BLOCKS),
        ("ITEMS", slot::ITEMS),
        ("PATHS", slot::PATHS),
        ("DEFS", slot::DEFS),
        ("CONTS", slot::CONTS),
        ("IMPORTS", slot::IMPORTS),
        ("GLOBS", slot::GLOBS),
        ("ENTRIES", slot::ENTRIES),
        ("SEGS", slot::SEGS),
        ("IMP_REAL", slot::IMP_REAL),
    ] {
        def(&format!("SLOT_{n}"), v as u64);
    }
    // AST kinds and flags the shaders test, generated from the single source of truth.
    for (name, k) in ast::ALL {
        def(&format!("K_{name}"), *k as u64);
    }
    for (n, v) in [
        ("VIS_MASK", ast::VIS_MASK),
        ("VIS_PRIV", ast::VIS_PRIV),
        ("VIS_PUB", ast::VIS_PUB),
        ("VIS_CRATE", ast::VIS_CRATE),
        ("VIS_SELF", ast::VIS_SELF),
        ("VIS_SUPER", ast::VIS_SUPER),
        ("VIS_IN", ast::VIS_IN),
        ("F_GLOBAL", ast::F_GLOBAL),
        ("F_QSELF", ast::F_QSELF),
        ("F_GLOB", ast::F_GLOB),
        ("F_GROUP", ast::F_GROUP),
        ("F_NAMED", ast::F_NAMED),
        ("F_TUPLE", ast::F_TUPLE),
        ("F_TRAIT", ast::F_TRAIT),
        ("F_ALIAS", ast::F_ALIAS),
        ("F_INLINE", ast::F_INLINE),
        ("F_HAS_DEFAULT", ast::F_HAS_DEFAULT),
        ("F_HAS_BODY", ast::F_HAS_BODY),
        ("F_PAT_REF", ast::F_PAT_REF),
        ("F_PAT_MUT", ast::F_PAT_MUT),
        ("F_HAS_SUB", ast::F_HAS_SUB),
        ("F_SHORTHAND", ast::F_SHORTHAND),
        ("F_FI_SHORTHAND", ast::F_FI_SHORTHAND),
    ] {
        def(&format!("A_{n}"), v as u64);
    }
    for (n, v) in [
        ("CRATE", concorde_lex::sym::KW_CRATE),
        ("SELF_LOWER", concorde_lex::sym::KW_SELF_LOWER),
        ("SELF_UPPER", concorde_lex::sym::KW_SELF_UPPER),
        ("SUPER", concorde_lex::sym::KW_SUPER),
        ("UNDERSCORE", concorde_lex::sym::UNDERSCORE),
    ] {
        def(&format!("SYM_{n}"), v as u64);
    }
    s
}
