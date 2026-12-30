//! The wave: flat per-node arrays over all bodies of a chunk, the variable table, the pending-item list and the
//! solver. Every pass in `gen*`, `fire*` and `round` reads and writes these arrays by node index.

use crate::ast::{Body, k};
use crate::facts::Facts;
use crate::infer::{CLASS_ANY, Infer};
use concorde_ty::consts::{UNSET, tk, ty};
use concorde_ty::solve_cpu::tcx::FxMap;
use concorde_ty::solve_cpu::{Solver, World};

pub use concorde_ty::consts::ty as T;

/// Well-known defs, looked up once by path.
#[derive(Default, Clone)]
pub struct Lang {
    pub ops: [u32; 18],
    pub ops_output: [u32; 10],
    pub ops_assign: [u32; 10],
    pub neg: u32,
    pub not: u32,
    pub deref: u32,
    pub deref_mut: u32,
    pub index: u32,
    pub index_mut: u32,
    pub iterator: u32,
    pub into_iterator: u32,
    pub fn_once: u32,
    pub fn_mut: u32,
    pub fn_: u32,
    pub fn_once_output: u32,
    /// `AsyncFn`, `AsyncFnMut`, `AsyncFnOnce`.
    pub async_fns: [u32; 3],
    /// `Fn::call`, `FnMut::call_mut`, `FnOnce::call_once`, `AsyncFn::async_call`, `AsyncFnMut::async_call_mut`,
    /// `AsyncFnOnce::async_call_once` (precomputed to avoid per-call string formatting + `DefPaths` lookup).
    pub fn_call_methods: [u32; 6],
    /// `AsyncFnMut::CallRefFuture`, `AsyncFnOnce::CallOnceFuture`.
    pub call_ref_future: u32,
    pub call_once_future: u32,
    pub iter_item: u32,
    pub deref_target: u32,
    pub receiver_target: u32,
    pub into_iter_into_iter: u32,
    pub option: u32,
    pub result: u32,
    pub range: [u32; 6],
    pub arguments: u32,
    /// `Display`, `Debug`, `LowerExp`, `UpperExp`, `Octal`, `Pointer`, `Binary`, `LowerHex`, `UpperHex`.
    pub fmt_traits: [u32; 9],
    pub try_: u32,
    pub from_residual: u32,
    pub residual_try_type: u32,
    pub from: u32,
    pub copy: u32,
    pub drop: u32,
    pub infallible: u32,
    pub string: u32,
    pub boxed: u32,
    pub sized: u32,
    /// `core::pin::Pin` (pin_ergonomics' `&pin` types, coercions and receivers).
    pub pin: u32,
    pub index_output: u32,
    pub neg_output: u32,
    pub not_output: u32,
    pub try_output: u32,
    pub coerce_shared: u32,
    pub unsize: u32,
    pub cstr: u32,
    /// Precomputed per-crate feature bitflags (`cf::*`), avoiding per-body linear scans of `Facts::crate_features`.
    pub crate_flags: std::sync::Arc<[u8]>,
    /// ADT defs with a `CoerceUnsized` impl (`fire_basic.rs`, `adt_coerces`), computed once per run.
    pub coerce_adts: std::sync::Arc<std::sync::OnceLock<Option<Vec<u32>>>>,
    /// ADT defs with a `Deref` impl (`fire_basic.rs`, `deref_step`), `None` if `Deref` has any blanket impl.
    pub deref_adts: std::sync::Arc<std::sync::OnceLock<Option<Vec<u32>>>>,
    /// ADT defs with a `Drop` impl (`capture_place.rs`, `has_drop_impl`), `None` if `Drop` has no impl table.
    pub drop_adts: std::sync::Arc<std::sync::OnceLock<Option<Vec<u32>>>>,
}

/// Per-crate feature bitflags precomputed on [`Lang::crate_flags`].
pub mod cf {
    pub const PIN_ERGONOMICS: u8 = 1 << 0;
    pub const ARBITRARY_SELF_TYPES: u8 = 1 << 1;
    pub const REF_PAT_2024: u8 = 1 << 2;
    pub const TRAIT_ALIAS: u8 = 1 << 3;
    pub const DEREF_PATTERNS: u8 = 1 << 4;
    pub const SPECIALIZATION: u8 = 1 << 5;
}

impl Lang {
    pub fn new(f: &Facts) -> Lang {
        const PATHS: [&str; 95] = [
            // 0..10: arithmetic & bitwise binary ops
            "core::ops::arith::Add",
            "core::ops::arith::Sub",
            "core::ops::arith::Mul",
            "core::ops::arith::Div",
            "core::ops::arith::Rem",
            "core::ops::bit::Shl",
            "core::ops::bit::Shr",
            "core::ops::bit::BitAnd",
            "core::ops::bit::BitXor",
            "core::ops::bit::BitOr",
            // 10..12: comparison traits
            "core::cmp::PartialEq",
            "core::cmp::PartialOrd",
            // 12..22: assign ops
            "core::ops::arith::AddAssign",
            "core::ops::arith::SubAssign",
            "core::ops::arith::MulAssign",
            "core::ops::arith::DivAssign",
            "core::ops::arith::RemAssign",
            "core::ops::bit::ShlAssign",
            "core::ops::bit::ShrAssign",
            "core::ops::bit::BitAndAssign",
            "core::ops::bit::BitXorAssign",
            "core::ops::bit::BitOrAssign",
            // 22..32: binary op Output assoc types
            "core::ops::arith::Add::Output",
            "core::ops::arith::Sub::Output",
            "core::ops::arith::Mul::Output",
            "core::ops::arith::Div::Output",
            "core::ops::arith::Rem::Output",
            "core::ops::bit::Shl::Output",
            "core::ops::bit::Shr::Output",
            "core::ops::bit::BitAnd::Output",
            "core::ops::bit::BitXor::Output",
            "core::ops::bit::BitOr::Output",
            // 32..61: unary, deref, index, iter, fn, option, result
            "core::ops::arith::Neg",
            "core::ops::bit::Not",
            "core::ops::deref::Deref",
            "core::ops::deref::DerefMut",
            "core::ops::index::Index",
            "core::ops::index::IndexMut",
            "core::iter::traits::iterator::Iterator",
            "core::iter::traits::collect::IntoIterator",
            "core::ops::function::FnOnce",
            "core::ops::function::FnMut",
            "core::ops::function::Fn",
            "core::ops::function::FnOnce::Output",
            "core::ops::async_function::AsyncFn",
            "core::ops::async_function::AsyncFnMut",
            "core::ops::async_function::AsyncFnOnce",
            "core::ops::function::Fn::call",
            "core::ops::function::FnMut::call_mut",
            "core::ops::function::FnOnce::call_once",
            "core::ops::async_function::AsyncFn::async_call",
            "core::ops::async_function::AsyncFnMut::async_call_mut",
            "core::ops::async_function::AsyncFnOnce::async_call_once",
            "core::ops::async_function::AsyncFnMut::CallRefFuture",
            "core::ops::async_function::AsyncFnOnce::CallOnceFuture",
            "core::iter::traits::iterator::Iterator::Item",
            "core::ops::deref::Deref::Target",
            "core::ops::deref::Receiver::Target",
            "core::iter::traits::collect::IntoIterator::IntoIter",
            "core::option::Option",
            "core::result::Result",
            // 61..67: ranges
            "core::ops::range::RangeFull",
            "core::ops::range::RangeFrom",
            "core::ops::range::RangeTo",
            "core::ops::range::Range",
            "core::ops::range::RangeInclusive",
            "core::ops::range::RangeToInclusive",
            // 67..77: fmt
            "core::fmt::Arguments",
            "core::fmt::Display",
            "core::fmt::Debug",
            "core::fmt::LowerExp",
            "core::fmt::UpperExp",
            "core::fmt::Octal",
            "core::fmt::Pointer",
            "core::fmt::Binary",
            "core::fmt::LowerHex",
            "core::fmt::UpperHex",
            // 77..95: try, convert, marker, alloc, pin, outputs, cstr
            "core::ops::try_trait::Try",
            "core::ops::try_trait::FromResidual",
            "core::ops::try_trait::Residual::TryType",
            "core::convert::From",
            "core::marker::Copy",
            "core::ops::drop::Drop",
            "core::convert::Infallible",
            "alloc::string::String",
            "alloc::boxed::Box",
            "core::marker::Sized",
            "core::pin::Pin",
            "core::ops::index::Index::Output",
            "core::ops::arith::Neg::Output",
            "core::ops::bit::Not::Output",
            "core::ops::try_trait::Try::Output",
            "core::marker::CoerceShared",
            "core::marker::Unsize",
            "core::ffi::c_str::CStr",
        ];
        let d = f.lookups_many(&PATHS);
        let ops = [
            d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7], d[8], d[9], d[10], d[10], d[11], d[11], d[11], d[11],
            u32::MAX, u32::MAX,
        ];
        let ops_assign = [d[12], d[13], d[14], d[15], d[16], d[17], d[18], d[19], d[20], d[21]];
        let ops_output = [d[22], d[23], d[24], d[25], d[26], d[27], d[28], d[29], d[30], d[31]];
        let crate_flags: Vec<u8> = f
            .crate_features
            .iter()
            .map(|feats| {
                let mut fl = 0u8;
                for x in feats {
                    match x.as_str() {
                        "pin_ergonomics" => fl |= cf::PIN_ERGONOMICS,
                        "arbitrary_self_types" | "arbitrary_self_types_pointers" => fl |= cf::ARBITRARY_SELF_TYPES,
                        "ref_pat_eat_one_layer_2024" | "ref_pat_eat_one_layer_2024_structural" => {
                            fl |= cf::REF_PAT_2024
                        }
                        "trait_alias" => fl |= cf::TRAIT_ALIAS,
                        "deref_patterns" => fl |= cf::DEREF_PATTERNS,
                        "specialization" => fl |= cf::SPECIALIZATION,
                        _ => {}
                    }
                }
                fl
            })
            .collect();
        Lang {
            ops,
            ops_output,
            ops_assign,
            neg: d[32],
            not: d[33],
            deref: d[34],
            deref_mut: d[35],
            index: d[36],
            index_mut: d[37],
            iterator: d[38],
            into_iterator: d[39],
            fn_once: d[40],
            fn_mut: d[41],
            fn_: d[42],
            fn_once_output: d[43],
            async_fns: [d[44], d[45], d[46]],
            fn_call_methods: [d[47], d[48], d[49], d[50], d[51], d[52]],
            call_ref_future: d[53],
            call_once_future: d[54],
            iter_item: d[55],
            deref_target: d[56],
            receiver_target: d[57],
            into_iter_into_iter: d[58],
            option: d[59],
            result: d[60],
            range: [d[61], d[62], d[63], d[64], d[65], d[66]],
            arguments: d[67],
            fmt_traits: [d[68], d[69], d[70], d[71], d[72], d[73], d[74], d[75], d[76]],
            try_: d[77],
            from_residual: d[78],
            residual_try_type: d[79],
            from: d[80],
            copy: d[81],
            drop: d[82],
            infallible: d[83],
            string: d[84],
            boxed: d[85],
            sized: d[86],
            pin: d[87],
            index_output: d[88],
            neg_output: d[89],
            not_output: d[90],
            try_output: d[91],
            coerce_shared: d[92],
            unsize: d[93],
            cstr: d[94],
            crate_flags: crate_flags.into(),
            coerce_adts: std::sync::Arc::new(std::sync::OnceLock::new()),
            deref_adts: std::sync::Arc::new(std::sync::OnceLock::new()),
            drop_adts: std::sync::Arc::new(std::sync::OnceLock::new()),
        }
    }
}

/// Pending item kinds.
pub mod pk {
    pub const CALL: u8 = 1;
    pub const METHOD: u8 = 2;
    pub const FIELD: u8 = 3;
    pub const INDEX: u8 = 4;
    pub const DEREF: u8 = 5;
    pub const BINOP: u8 = 6;
    pub const UNOP: u8 = 7;
    pub const COERCE: u8 = 8;
    pub const CAST: u8 = 9;
    pub const CLOSURE: u8 = 10;
    pub const TRY: u8 = 11;
    pub const OBLIG: u8 = 13;
    pub const PROJ: u8 = 14;
    pub const PAT: u8 = 15;
    pub const BLOCK: u8 = 17;
    pub const ASSIGN_OP: u8 = 18;
    pub const TUPLE_FIELD: u8 = 19;
    pub const PATHREL: u8 = 20;
    pub const NAMES: [&str; 21] = [
        "?",
        "call",
        "method",
        "field",
        "index",
        "deref",
        "binop",
        "unop",
        "coerce",
        "cast",
        "closure",
        "try",
        "for",
        "oblig",
        "proj",
        "pat",
        "bind",
        "block",
        "assign_op",
        "tuple_field",
        "pathrel",
    ];
}

/// Coercion site codes (`Pending::c` of a `pk::COERCE` item, `fire_coerce`): which wait the site takes for rustc's
/// order (docs/TYPES.md, "Waits stand for rustc's order").
pub mod cm {
    /// A plain site.
    pub const PLAIN: u32 = 0;
    /// Waits in phase 0 for its target when the source could coerce: a closure body's tail, a constructor's closure,
    /// a `&[T; N]` or fn item argument, an array or borrowed tuple element with an expectation, an `async` block's
    /// value (rules 16, 50, 79, 517).
    pub const EXPECT: u32 = 1;
    /// An argument `&?T` whose `?T` is in another input too (rules 17, 600).
    pub const SHARED_POINTEE: u32 = 2;
    /// An argument whose target an earlier argument or a method obligation decides: waits through the first half of
    /// phase 1 too (rules 34, 568).
    pub const DECIDED_EARLIER: u32 = 3;
    /// An `if` / `match` arm, a `break` value, an array element without an expectation: `CoerceMany` (rules 49, 259,
    /// 460).
    pub const ARM: u32 = 4;
    /// An input `&?T` whose `?T` is the output (rule 602).
    pub const POINTEE_OUT: u32 = 5;
    /// An input `&?T` whose `?T` is the output and in another input (rules 602, 782).
    pub const POINTEE_SHARED_OUT: u32 = 6;
    /// A block's tail in an expected position (rule 781).
    pub const TAIL: u32 = 7;
    /// An argument of a call in an expected position whose input is in the output (rule 782).
    pub const ARG_EXPECTED: u32 = 8;
    /// An assignment's value (rule 783).
    pub const ASSIGN: u32 = 9;
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Pending {
    pub kind: u8,
    pub alive: bool,
    pub body: u32,
    /// Global node (or `NONE`).
    pub node: u32,
    pub a: u32,
    pub b: u32,
    pub c: u32,
    /// Hash of the resolved inputs at the last failed attempt (an attempt is skipped when nothing changed).
    pub seen: u64,
}

#[derive(Clone, Debug)]
pub struct Callee {
    pub def: u32,
    pub args: Vec<u32>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Adj {
    NeverToAny,
    Deref { overloaded: bool },
    Borrow { mutable: bool },
    Unsize,
    Reify,
    ClosureFnPtr,
    MutToConst,
}

/// Sorted, deduped traits in scope for a body: borrows `Facts::scope_traits` directly when unchanged, or shares an
/// `Arc<[u32]>` across sibling methods of the same impl block (and warm single-body on-demand checks) in O(1).
#[derive(Clone)]
pub enum TraitScope<'w> {
    Borrowed(&'w [u32]),
    Shared(std::sync::Arc<[u32]>),
}

impl std::ops::Deref for TraitScope<'_> {
    type Target = [u32];
    #[inline]
    fn deref(&self) -> &[u32] {
        match self {
            TraitScope::Borrowed(s) => s,
            TraitScope::Shared(r) => r,
        }
    }
}

pub struct BodyInfo<'w> {
    pub base: u32,
    pub len: u32,
    pub env: u32,
    pub ret: u32,
    pub params: Vec<u32>,
    pub def: u32,
    pub unsupported: Option<String>,
    /// The node (global) being checked when the body became unsupported (`UNSET`: none).
    pub unsupported_node: u32,
    /// Sorted, deduped traits in scope + owner's bound traits.
    pub traits: TraitScope<'w>,
    pub edition: u16,
    pub pin_ergonomics: bool,
    pub arbitrary_self_types: bool,
    /// True if any node in the body is a closure or `async`/`gen` block (`coroutine::is_closure_like`).
    pub has_closure_like: bool,
    /// True if the body's `ParamEnv` (or its transitive supertraits / trait aliases) may contain a `Deref` bound.
    pub has_deref_pred: bool,
    /// Pending method call waiting on an open inherent receiver vs visible trait candidate so later expressions
    /// cannot prematurely unify the receiver before prior expressions finish. `probe_limit` is the last global node
    /// of the receiver (`NONE` once released).
    pub(crate) waiting_method: u32,
    pub(crate) probe_limit: u32,
}

/// Reusable scratch buffers for `Chk::probe`, pooled across method calls and waves via [`ChkTmp`].
#[derive(Default)]
pub(crate) struct ProbeScratch {
    pub(crate) inh: Vec<(u32, u32)>,
    pub(crate) param_cands: Vec<(u32, u32, u32)>,
    pub(crate) param_traits: Vec<u32>,
    pub(crate) tcands: Vec<(u32, u32)>,
    pub(crate) dyn_traits: Vec<u32>,
    pub(crate) hits: Vec<(u32, u32)>,
    pub(crate) unproven: Vec<u32>,
    pub(crate) pb: Vec<u32>,
    pub(crate) later_pb: Vec<u32>,
}

/// Reusable scratch buffers used during `Chk::new_with_scratch`, `Chk::probe`, and `Chk::typed_with_verdicts` (pooled in [`ChkScratch`]).
#[derive(Default)]
pub(crate) struct ChkTmp {
    pub(crate) extras: Vec<u32>,
    pub(crate) bound_traits: Vec<u32>,
    pub(crate) sig_list: Vec<u32>,
    pub(crate) vr_memo: Vec<u32>,
    pub(crate) vr_path: Vec<u32>,
    pub(crate) cc_has: Vec<bool>,
    pub(crate) cc_kids: Vec<u32>,
    pub(crate) cc_map: FxMap<u32, (u32, u32)>,
    pub(crate) cc_memo: FxMap<u32, u32>,
    pub(crate) probe_ustate: concorde_ty::solve_cpu::unify::UState,
    pub(crate) probe: ProbeScratch,
    /// Per-worker cache of `module -> scope_traits contains a dk::TRAIT_ALIAS`, avoiding repeated O(|scope|) scans
    /// across single-body `on_demand` checks.
    pub(crate) mod_has_alias: FxMap<u32, bool>,
    /// Per-worker cache of `(module, generics_parent) -> (Option<Arc<[u32]>>, has_deref_bound)` for sibling methods
    /// across warm single-body `on_demand` checks (`None` means `TraitScope::Borrowed(base_scope)`).
    pub(crate) sibling_scopes: FxMap<(u32, u32), (Option<std::sync::Arc<[u32]>>, bool)>,
    /// Per-worker cache of `inherent_impl_def -> has_non_implied_predicate`, avoiding repeated `implied_sized`
    /// scans and `xform_match_into` binding writes on ubiquitous `impl<T> Vec<T>`/`Option<T>`/`Result<T, E>` calls.
    pub(crate) inh_imp_bounded: FxMap<u32, bool>,
    /// Per-worker cache of `(krate, raw_env) -> normalized_env` across warm single-body `on_demand` checks.
    pub(crate) norm_envs: FxMap<(Option<u32>, u32), u32>,
    /// Per-round epoch & memoized `(target_var, coerce_mode) -> epoch` for `Many::Wait` in `coerce_many`,
    /// eliminating repeated O(P_body) scans across all arms of a waiting giant `match`.
    pub(crate) arm_wait_epoch: u64,
    pub(crate) arm_wait: FxMap<(u32, u32), u64>,
}

/// Per-worker reusable storage pooled across chunks (`Chk::new_with_scratch` / `Chk::into_parts`), eliminating
/// per-chunk heap allocations and frees of `Chk`'s dense arrays, union-find tables, and hash maps.
#[derive(Default)]
pub struct ChkScratch {
    pub(crate) inf: Infer,
    pub(crate) ty: Vec<u32>,
    pub(crate) pexp: Vec<u32>,
    pub(crate) bm: Vec<u8>,
    pub(crate) pend: Vec<Pending>,
    pub(crate) alive: Vec<u32>,
    pub(crate) by_body: Vec<Vec<u32>>,
    pub(crate) pend_org: Vec<u32>,
    pub(crate) callee: FxMap<u32, Callee>,
    pub(crate) adj: FxMap<u32, Vec<Adj>>,
    pub(crate) target: Vec<u32>,
    pub(crate) has_break: Vec<bool>,
    pub(crate) const_vars: Vec<u32>,
    pub(crate) closure_count: FxMap<u32, u32>,
    pub(crate) closure_path: FxMap<u32, String>,
    pub(crate) closure_g: FxMap<u32, u32>,
    pub(crate) closure_ret: FxMap<u32, u32>,
    pub(crate) async_ret: FxMap<u32, u32>,
    pub(crate) closures: Vec<(u32, String)>,
    pub(crate) tail_coerce: Vec<bool>,
    pub(crate) ref_expect: FxMap<u32, ()>,
    pub(crate) padj: FxMap<u32, u32>,
    pub(crate) pover: FxMap<u32, u32>,
    pub(crate) pmut: FxMap<u32, ()>,
    pub(crate) cl_info: FxMap<u32, crate::capture::ClosureInfo>,
    pub(crate) cap_copy: FxMap<(u32, u32), bool>,
    pub(crate) cl_expected: FxMap<u32, u8>,
    pub(crate) cl_required: FxMap<u32, (u8, u32)>,
    pub(crate) coro: FxMap<u32, crate::coroutine::CoroCk>,
    pub(crate) cl_upvars: FxMap<u32, bool>,
    pub(crate) never_to: FxMap<u32, u32>,
    pub(crate) diverging: Vec<(u32, u32)>,
    pub(crate) never_scrut: FxMap<u32, u32>,
    pub(crate) coerce_to: FxMap<u32, u32>,
    pub(crate) expect_at: FxMap<u32, (u32, bool)>,
    pub(crate) opaque_vars: Vec<u32>,
    pub(crate) opaque_opened: FxMap<(u32, u32), u32>,
    pub(crate) oblig_ok: FxMap<(u32, u32, u32, u32), ()>,
    pub(crate) deref_cache: FxMap<(u32, u32), u32>,
    pub(crate) proj_cache: FxMap<(u32, u32, u32, u32), (u32, bool)>,
    pub(crate) trait_eval_cache: FxMap<(u32, u32, u32, u32), u8>,
    /// Crate id for which the four concrete solver caches above remain valid on this worker's active `Solver`.
    pub(crate) warm_krate: Option<Option<u32>>,
    /// Per-worker self-validating caches mapping var id `v` -> `Tcx` id of `INFER(v, CLASS_ANY)` / `INFER(v, CLASS_INT)`.
    pub(crate) infer_ty0: Vec<u32>,
    pub(crate) infer_ty1: Vec<u32>,
    pub(crate) auto_obligs: Vec<(u32, u32, u32, u32)>,
    pub(crate) errs: Vec<crate::errors::RawErr>,
    pub(crate) err_msgs: Vec<String>,
    pub(crate) tmp: ChkTmp,
}

pub struct Chk<'w> {
    pub f: &'w Facts,
    pub w: &'w World,
    pub s: Solver<'w>,
    pub inf: Infer,
    pub lang: &'w Lang,
    pub bodies: Vec<&'w Body>,
    pub bi: Vec<BodyInfo<'w>>,
    /// Type of each node (a variable's type until resolved).
    pub ty: Vec<u32>,
    /// Pattern nodes: the type of the value matched (variable), the binding mode (0 move, 1 ref, 2 ref mut, 255 unknown).
    pub pexp: Vec<u32>,
    pub bm: Vec<u8>,
    pub pend: Vec<Pending>,
    /// Indices of currently alive items in `pend`, kept in exact push order so `rounds()` is O(live).
    pub alive: Vec<u32>,
    /// The pending items of each body (index in the wave), in push order: the scans for items of one body
    /// (`proj_decides`, `arm_sources`, `expected_of`, ..) read these instead of the whole wave's list.
    pub by_body: Vec<Vec<u32>>,
    /// Per pending item: the node (global) whose generation or item pushed it (`UNSET`: none).
    pub pend_org: Vec<u32>,
    pub callee: FxMap<u32, Callee>,
    pub adj: FxMap<u32, Vec<Adj>>,
    pub n_nodes: usize,
    pub stats: crate::stats::WaveStats,
    /// Per node: the nearest enclosing loop / closure / labeled block (computed by `gen`).
    pub target: Vec<u32>,
    pub has_break: Vec<bool>,
    /// 0 normal rounds; 1.. fallback phases (see `round`).
    pub phase: u8,
    /// Phase 1 runs twice: first with patterns of an unknown type still waiting (`true`), so that what phase 1
    /// decides about the expressions they match (a closure's return type, a coercion's) comes first, as rustc checks a
    /// scrutinee before its patterns; then with them released.
    pub pat_hold: bool,
    /// Variables of the const inference variables (`fresh_const`); unbound ones fall back to the error const.
    pub const_vars: Vec<u32>,
    pub closure_count: FxMap<u32, u32>,
    pub closure_path: FxMap<u32, String>,
    /// Closure stand-in def -> its `E_CLOSURE` node (global): closures are found by it, not by their path, which two
    /// crates of one name (two versions) share.
    pub closure_g: FxMap<u32, u32>,
    /// `solve_trait` evaluates nested obligations too (index and operator goals).
    pub use_eval: bool,
    /// `solve_trait` registers the where-clauses of the impl it selected that still hold inference variables as
    /// obligations of the body (`nested_obligations`; registered obligations set it).
    pub register_nested: bool,
    /// Closure stand-in defs are given out in order from this one (`Some`) by a check whose results no import renumbers
    /// (the signature consts', checked into the interner the chunks are imported into: its closures take the numbers
    /// the import would give next), else from the process-wide counter (`closure.rs`).
    pub closure_next: Option<u32>,
    /// Closure node -> its return type variable; fake closure defs and their printed paths.
    pub closure_ret: FxMap<u32, u32>,
    /// The body block of an `async` closure with a return type (`async |x| -> T { .. }`) -> `T`, its value's type.
    pub async_ret: FxMap<u32, u32>,
    pub closures: Vec<(u32, String)>,
    /// Blocks whose tail is a coercion site to the block's (expected) type.
    pub tail_coerce: Vec<bool>,
    /// Blocks, `if`s and `match`es checked against an expected type that a coercion site gives them later: the
    /// operand of a borrow (`&mut { Box::new(x) }`, rule 780), an argument, a field's value, an array element
    /// (`in_expected_position`, rule 781). Their tail or arms wait in phase 0 for that type when they could unsize
    /// (`fire_coerce`), and the site gives it to them first.
    pub ref_expect: FxMap<u32, ()>,
    /// Per node: pattern adjustments (references peeled by default binding modes).
    pub padj: FxMap<u32, u32>,
    /// Pattern nodes with deref-pattern derefs (`deref_patterns`): bit `i` set when peel step `i` is a smart pointer's
    /// deref (rustc's `PatAdjust::OverloadedDeref`); an explicit `deref!(p)` has an entry too (`docs/TYPES.md`, 260).
    pub pover: FxMap<u32, u32>,
    /// Binding pattern nodes that bind by `ref mut` (explicitly or by default binding mode): a deref pattern around
    /// one derefs with `DerefMut`.
    pub pmut: FxMap<u32, ()>,
    /// Closure node -> capture analysis result; `(body, type)` -> is `Copy`.
    pub cl_info: FxMap<u32, crate::capture::ClosureInfo>,
    pub cap_copy: FxMap<(u32, u32), bool>,
    /// Closure node -> kind its `Fn*` obligations demand (rustc deduces the kind from the expected type).
    pub cl_expected: FxMap<u32, u8>,
    /// Closure node -> strictest `(required_kind, err_node)` from any `Fn*` obligation on this closure (for E0525).
    pub cl_required: FxMap<u32, (u8, u32)>,
    /// Coroutine node (global) -> its flavor, resume and yield types (`coroutine.rs`).
    pub coro: FxMap<u32, crate::coroutine::CoroCk>,
    /// Closure def -> whether its body mentions a variable of an enclosing scope (rustc's `upvars_mentioned`): one
    /// that does not coerces to a fn pointer as an `if` / `match` arm (`arm_lub`).
    pub cl_upvars: FxMap<u32, bool>,
    /// Block nodes of type `!` coerced to a known type: rustc records that type for the block (the tail is what diverges).
    pub never_to: FxMap<u32, u32>,
    /// Targets of never-to-any coercions that were unknown then (rustc's diverging type variables), with their body:
    /// those still unknown at the integer fallback become `()`, or `!` in a body of edition 2024.
    pub diverging: Vec<(u32, u32)>,
    /// `match` / `let` / `let` condition node (global) whose scrutinee is `!` -> the diverging variable its top-level
    /// patterns are checked against (`fire_pat`, `never_scrutinee`; docs/TYPES.md rule 660).
    pub never_scrut: FxMap<u32, u32>,
    /// Node -> the type a coercion site converts it to (lowering needs the target of an unsize or a never-to-any).
    pub coerce_to: FxMap<u32, u32>,
    /// Node -> the type it is expected to have (rustc's `ExpectHasType`; with `true`, `ExpectRvalueLikeUnsized`): the
    /// target of a coercion site that is no `if` / `match` arm, the expected type an `if` / `match` was unified with, an
    /// argument's expected input. A call's arguments are checked against the inputs that expectation gives
    /// (`expect.rs`, `docs/TYPES.md` rule 720).
    pub expect_at: FxMap<u32, (u32, bool)>,
    /// The variables that stand for the opaque return types of the wave's bodies (`define_opaque_returns`): an expected
    /// type that holds one gives no expected inputs (rustc's opaque type in its defining body).
    pub opaque_vars: Vec<u32>,
    /// Per-body map `(body_idx, opaque_ty)` -> opened hidden-type infer var so multiple occurrences of a TAIT/RPIT in
    /// the same defining body (`ret`, `params`, struct fields) share one variable.
    pub(crate) opaque_opened: FxMap<(u32, u32), u32>,
    /// The interner's length when the chunk started: the types the chunk made have ids from here on.
    pub ents0: u32,
    /// Per-body cache of concrete trait obligations already proven `Status::Ok` with no side effects
    /// (`(body, trait_def, arg0_or_tagged_list, arg1_or_unset_or_len)`).
    pub(crate) oblig_ok: FxMap<(u32, u32, u32, u32), ()>,
    /// Per-body cache of concrete overloaded `deref_step` results (`(body, t) -> target`, or `NONE` for no `Deref`).
    pub(crate) deref_cache: FxMap<(u32, u32), u32>,
    /// Per-body cache of concrete `fire_proj` solver answers (`oblig_ok_key -> (term, rigid)`).
    pub(crate) proj_cache: FxMap<(u32, u32, u32, u32), (u32, bool)>,
    /// Per-body cache of read-only `probe::trait_applies` evaluations (`(scope, trait_def, concrete_self, concrete_arg1_or_unset) -> 0/1/2`).
    pub(crate) trait_eval_cache: FxMap<(u32, u32, u32, u32), u8>,
    /// Per-worker self-validating caches mapping var id `v` -> `Tcx` id of `INFER(v, CLASS_ANY)` / `INFER(v, CLASS_INT)`.
    pub(crate) infer_ty0: Vec<u32>,
    pub(crate) infer_ty1: Vec<u32>,
    /// True when every body in this chunk belongs to the same crate, allowing `ParamEnv`-keyed cross-body cache reuse.
    pub(crate) single_krate: bool,
    /// When true (on-demand std/registry bodies only — never eager/`own` user code), skips purely concrete non-closure
    /// `pk::OBLIG` checks which cannot bind any inference variable or change any node type, callee, or adjustment.
    pub(crate) skip_concrete_obligs: bool,
    /// Auto-trait obligations `(bi, node, trait_def, raw_self)` whose `Self` may hold a closure of this chunk:
    /// re-checked in `typed.rs` after `Completer` fills in real upvar tuples.
    pub(crate) auto_obligs: Vec<(u32, u32, u32, u32)>,
    /// Type errors found (`errors.rs`): a body with one is not clean.
    pub errs: Vec<crate::errors::RawErr>,
    /// Pre-formatted user error messages indexed by `RawErr::a` for `ek::NO_METHOD`/`UNRESOLVED`/`NO_FIELD`/`NO_STRUCT_FIELD`.
    pub(crate) err_msgs: Vec<String>,
    /// Reusable per-worker scratch buffers for setup & typed export.
    pub(crate) scratch_tmp: ChkTmp,
}

impl<'w> Chk<'w> {
    #[inline]
    pub fn body_of(&self, g: u32) -> usize {
        if self.bi.len() == 1 {
            return 0;
        }
        self.bi.partition_point(|b| b.base <= g) - 1
    }
    /// Cache scope key for concrete, opaque-free solver caches (`oblig_ok`, `proj_cache`, `deref_cache`,
    /// `trait_eval_cache`): shares answers across bodies in the same single-crate chunk with identical `ParamEnv`.
    #[inline]
    pub(crate) fn cache_scope(&self, bi: usize) -> u32 {
        if self.single_krate {
            self.bi.get(bi).map_or(bi as u32, |b| b.env)
        } else {
            0x8000_0000 | (bi as u32)
        }
    }
    #[inline]
    pub fn unify(&mut self, a: u32, b: u32) {
        self.inf.push(a, b);
    }
    /// Unifies now, draining the current body's queued pairs (never another body's).
    #[inline]
    pub fn unify_now(&mut self, a: u32, b: u32) -> bool {
        self.inf.unify_in(&mut self.s.tcx, a, b)
    }
    /// Interns `INFER(v, class)`, bypassing `Tcx`'s hash table for `CLASS_ANY` (`0`) and `CLASS_INT` (`1`) via
    /// per-worker self-validating tables.
    #[inline]
    pub(crate) fn vty_cached(&mut self, v: u32, class: u8) -> u32 {
        if class <= 1 {
            let table = if class == 0 { &self.infer_ty0 } else { &self.infer_ty1 };
            if let Some(&tid) = table.get(v as usize)
                && tid != 0
                && (tid as usize) < self.s.tcx.n_ents()
                && self.s.tcx.as_infer(tid) == Some((v, class as u32))
            {
                return tid;
            }
            let tid = self.s.tcx.infer(v, class as u32);
            let table = if class == 0 { &mut self.infer_ty0 } else { &mut self.infer_ty1 };
            let vu = v as usize;
            if table.len() <= vu {
                table.resize(vu + 1, 0);
            }
            table[vu] = tid;
            return tid;
        }
        self.s.tcx.infer(v, class as u32)
    }
    #[inline]
    pub fn fresh(&mut self) -> u32 {
        let v = self.inf.fresh_var(CLASS_ANY);
        self.vty_cached(v, CLASS_ANY)
    }
    #[inline]
    pub fn shallow(&mut self, t: u32) -> u32 {
        if t == UNSET || t & concorde_ty::consts::CONST_TAG != 0 {
            return t;
        }
        self.inf.shallow(&self.s.tcx, t)
    }
    #[inline]
    pub fn resolve(&mut self, t: u32) -> u32 {
        self.inf.resolve(&mut self.s.tcx, t)
    }
    /// Whether the const `c` (an array's length slot or a tagged const) is a const variable still unbound.
    pub fn const_is_var(&self, c: u32) -> bool {
        self.inf.const_unbound(&self.s.tcx, c)
    }
    #[inline]
    pub fn mk(&mut self, kind: u32, a: u32, b: u32) -> u32 {
        self.s.tcx.mk(kind, a, b)
    }
    #[inline]
    pub fn ref_(&mut self, t: u32, m: bool) -> u32 {
        self.s.tcx.mk(if m { tk::REF_MUT } else { tk::REF }, t, 0)
    }
    /// `Pin<r>`: `&pin mut T` is `Pin<&mut T>`, `&pin const T` `Pin<&T>` (pin_ergonomics).
    pub fn pin_(&mut self, r: u32) -> u32 {
        match self.lang.pin {
            u32::MAX => r,
            pin => self.adt(pin, &[r]),
        }
    }
    pub fn tuple(&mut self, e: &[u32]) -> u32 {
        self.s.tcx.tuple(e)
    }
    pub fn adt(&mut self, d: u32, a: &[u32]) -> u32 {
        self.s.tcx.adt(d, a)
    }
    #[inline]
    pub fn kind(&self, t: u32) -> u32 {
        if t == UNSET || t == 0 || t & concorde_ty::consts::CONST_TAG != 0 { 0 } else { self.s.tcx.kind(t) }
    }
    #[inline]
    pub fn ent(&self, t: u32) -> [u32; 4] {
        if t == UNSET || t == 0 || t & concorde_ty::consts::CONST_TAG != 0 { [0, 0, 0, 0] } else { self.s.tcx.ent(t) }
    }
    pub fn list(&self, l: u32) -> Vec<u32> {
        self.s.tcx.list(l).to_vec()
    }
    #[inline]
    pub fn list_ref(&self, l: u32) -> &[u32] {
        self.s.tcx.list(l)
    }
    /// Sets the solver's active crate to body `bi`'s crate so downstream trait impls do not leak into upstream crates.
    #[inline]
    pub(crate) fn set_body_krate(&mut self, bi: usize) {
        self.s.set_krate(self.f.krate.get(self.bi[bi].def as usize).copied());
    }

    /// Queues a pending item of `kind` for body `bi` at global node `node` (`NONE`: none), with its operands.
    pub fn push(&mut self, kind: u8, bi: usize, node: u32, a: u32, b: u32, c: u32) {
        if self.by_body.len() <= bi {
            self.by_body.resize_with(bi + 1, Vec::new);
        }
        let idx = self.pend.len() as u32;
        self.by_body[bi].push(idx);
        self.alive.push(idx);
        self.pend.push(Pending { kind, alive: true, body: bi as u32, node, a, b, c, seen: 0 });
        self.pend_org.push(self.inf.cur_node);
        self.stats.created[kind as usize] += 1;
    }

    /// The node an error of pending item `i` is reported at: its own, else the node whose generation or item made it.
    /// The index of body `body`'s `k`-th pending item, if it has that many (`by_body`).
    #[inline]
    pub fn body_item(&self, body: u32, k: usize) -> Option<usize> {
        self.by_body.get(body as usize).and_then(|v| v.get(k)).map(|&j| j as usize)
    }

    pub fn pend_node(&self, i: usize) -> u32 {
        let n = self.pend[i].node;
        if n != UNSET { n } else { self.pend_org.get(i).copied().unwrap_or(UNSET) }
    }
    pub fn unsupported(&mut self, bi: usize, why: &str) {
        if self.bi[bi].unsupported.is_none() {
            self.bi[bi].unsupported = Some(why.to_string());
            let g = self.inf.cur_node;
            self.bi[bi].unsupported_node = if g != UNSET && self.body_of(g) == bi { g } else { UNSET };
        }
    }
    #[inline]
    pub fn usize_ty() -> u32 {
        ty::UINT0 + 5
    }
    #[inline]
    pub fn is_infer(&self, t: u32) -> bool {
        self.kind(t) == tk::INFER
    }
    #[inline]
    pub fn node_kind(&self, g: u32) -> u16 {
        let b = self.body_of(g);
        self.bodies[b].kind[(g - self.bi[b].base) as usize]
    }
}

pub fn is_pat_kind(kd: u16) -> bool {
    (k::PAT_WILD..=k::PAT_CONST).contains(&kd)
}

/// Whether AST node kind `kd` carries a value/pattern/parameter type (`Chk::ty` / `TypedBody::ty`).
/// Structural/syntax-only nodes (`FN`, `PARAMS`, `STMT_*`, `ARM`, `PATH_SEG`, `TY_*`, `LIFETIME`, `ATTR`, etc.)
/// never participate in unification and stay `UNSET` / `0`, avoiding redundant `tk::INFER` interning and export/import.
#[inline(always)]
pub(crate) fn needs_node_ty(kd: u16) -> bool {
    ((k::E_LIT..=k::E_USE).contains(&kd) && kd != k::ARM)
        || (k::PAT_WILD..=k::PAT_CONST).contains(&kd)
        || matches!(kd, k::PARAM | k::SELF_PARAM)
}
