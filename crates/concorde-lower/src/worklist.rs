//! `lower_all`: every root (every non-generic fn, const and static of the program's crates, from the driver) and every
//! instance they need, each function once, on the shards (`shards.rs`) or on this thread (`lower_serial`), then the
//! entry wrapper (the static initializers that run before `main`) and the symbols (docs/LOWER.md, "Everything, once,
//! without rounds").
//!
//! A function that fails to lower (an error or a panic of the lowerer) becomes a trap stub: its partial ops are rolled
//! back and replaced by `Prologue; Trap`, so it aborts if it is ever called. Every stub is recorded with its reason and
//! whether `main` reaches it. A failure in the user crate is an error unless `Opts::keep_going` is set.

use crate::R;
use crate::cx::Cx;
use crate::fx::Fx;
use crate::inst::{Env, Key, kind};
use concorde_check::session::{Provider, Session};
use concorde_codegen::cpu::StencilCheck;
use concorde_codegen::ir::{FuncId, ModuleBuf};
use concorde_layout::HeaderCx;
use concorde_resolve::consts::dk;
use concorde_ty::dump::DefPaths;
use concorde_ty::solve_cpu::tcx::FxMap;
use std::time::Instant;

mod arg_promo;
mod const_spec;
mod devirt;
mod drain;
mod entry;
mod names;
pub(crate) mod ptr_tag_cert;

pub(crate) use drain::Drain;
use entry::{fn_entry_and_panic_attrs, imported_main};
use names::symbols;

/// Whole-world optimization mode (`Opts::opt_mode`, mapped to [`OptPolicy`] via [`OptPolicy::for_mode`]).
pub mod opt_mode {
    pub const DEFAULT: u8 = 0;
    pub const O1: u8 = 1;
    pub const O2: u8 = 2;
    pub const O3: u8 = 3;
    /// Post-release intense optimization tier (`-O4`, `-C opt-level=4..=250` / `max`); currently maps cleanly to the
    /// `O3` release policy.
    pub const INTENSE_MIN: u8 = 4;
    pub const OS: u8 = 253;
    pub const OZ: u8 = 254;
    pub const FAST: u8 = 255;
}

/// Centralized single-source-of-truth optimization pass policy derived from `(opt_mode, is_pm_host)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OptPolicy {
    /// IR peephole + `ICMP+JMP` fusion + `x12..x15` BB cache + frameless register-only leaf promotion.
    pub peephole: bool,
    /// Lift Pass-F BB/function size caps in peephole (`is_pm_host`).
    pub peephole_unlimited: bool,
    /// Whole-program bottom-up `nounwind` LSDA pruning (clears dead landing pads & unlocks more ICF).
    pub nounwind_lsda: bool,
    /// Parallel Safe IR Identical Code Folding (`concorde_codegen::strip::fold_identical`).
    pub icf: bool,
    /// Whole-program Virtual Function Elimination (dead-strips uncalled `dyn` vtable method slots & relocs).
    pub vfe: bool,
    /// Strip non-exported local function symbols (standalone proc-macro host binaries).
    pub strip_local_syms: bool,
    /// Max explicit `#[inline]` body tier (`0` = off, `1` = `<= 24`, `2` = `<= 64`, `3` = `<= 128`, `4` = `<= 224` nodes).
    pub inline_attr_tier: u8,
    /// Require explicit `#[inline]` bodies to be `LEAF_TINY_TAIL` (`<= 16`-node single-tail, loop/return-free, never
    /// `fold*`) outside user-crate combinators so Default & Size modes stay `<= 0 ms` compile-time and 100% `m9`-exact.
    pub inline_attr_tiny_only: bool,
    /// Allow panic-free, loop-free `<= 64`-node explicit `#[inline]` combinators (`LEAF_COMBINATOR`, e.g. `Iter::next`,
    /// `Option::map`/`and_then`/`unwrap_or`, `Range::next`) strictly inside user/Cargo crate callers (`0 ms` on `std`).
    pub inline_user_combinator: bool,
    /// Non-`#[inline]` auto-inlining level: `0` = off, `1` = `LEAF_PURE_GETTER` (`<= 10`-node call/branch/panic-free
    /// getter/wrapper), `2` = `<= 32`-node loop/panic-free Free Fat-LTO (`-O2`), `3` = `<= 56`-node loop/panic-free (`-O3`).
    pub inline_auto_mode: u8,
    /// Allow `#[inline]` inlining inside small (`<= 320`-node) non-generic `core`/`alloc` callers.
    pub inline_core_small: bool,
    /// Max nested inline depth (`0..=5`).
    pub inline_max_depth: u8,
    /// Max caller AST node count for user/library crates (`0` when inlining disabled).
    pub inline_user_max_caller: u16,
    /// Max caller AST node count for demand-instantiated generics (`0` when inlining disabled).
    pub inline_generic_max_caller: u16,
    /// Max AST node count for loop-containing `#[inline]`/`#[inline(always)]` callees (`0` = disallow loop callees).
    pub inline_loop_max_nodes: u16,
    /// When `true` (e.g. `-O2`), only `#[inline(always)]` callees may contain loops; `-O3`/`-O4` also allow `#[inline]`.
    pub inline_loop_always_only: bool,
    /// Size-first inlining (`-Os`/`-Oz`): restrict inlining strictly to shrinking tiny leaves/pure getters.
    pub inline_size_only: bool,
    /// Enable compact EH / LSDA deduplication (`-Oz`).
    pub compact_eh: bool,
    /// Parallel optimizing mid-end pipeline (`OptCfg::NONE` on `DEFAULT -O0` and `FAST` => zero overhead!).
    pub mid_opt: crate::opt::OptCfg,
}

impl OptPolicy {
    const OPT_BASE: Self = Self {
        peephole: true, peephole_unlimited: false, nounwind_lsda: true, icf: true, vfe: true,
        strip_local_syms: false, inline_attr_tier: 3, inline_attr_tiny_only: false, inline_user_combinator: false,
        inline_auto_mode: 2, inline_core_small: true, inline_max_depth: 4,
        inline_user_max_caller: 3072, inline_generic_max_caller: 3072,
        inline_loop_max_nodes: 96, inline_loop_always_only: false,
        inline_size_only: false, compact_eh: false, mid_opt: crate::opt::OptCfg::NONE,
    };

    /// This policy without the passes `CONCORDE_OPT_SKIP` names, for finding the one that breaks a program:
    /// `lower.inline`, `lower.peephole`, `lower.nounwind`, `lower.icf`, `lower.vfe`, `lower.opt` (all of `opt`), or one
    /// of its passes: `lower.sroa`, `lower.cfg`, `lower.tco`, `lower.gvn`, `lower.magic_div`, `lower.select`,
    /// `lower.licm`, `lower.bce`, `lower.size`.
    pub fn without_skipped(mut self) -> Self {
        static SKIP: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
        let skip = SKIP.get_or_init(|| {
            let all = std::env::var("CONCORDE_OPT_SKIP").unwrap_or_default();
            all.split(',').filter_map(|s| s.trim().strip_prefix("lower.")).map(String::from).collect()
        });
        for s in skip {
            let o = &mut self.mid_opt;
            match s.as_str() {
                "inline" => self.inline_max_depth = 0,
                "peephole" => self.peephole = false,
                "nounwind" => self.nounwind_lsda = false,
                "icf" => self.icf = false,
                "vfe" => self.vfe = false,
                "opt" => *o = crate::opt::OptCfg::NONE,
                "sroa" => o.enable_sroa = false,
                "cfg" => o.enable_cfg = false,
                "tco" => o.enable_tco = false,
                "gvn" => o.enable_gvn = false,
                "magic_div" => o.enable_magic_div = false,
                "select" => o.enable_select = false,
                "licm" => o.enable_licm = false,
                "bce" => o.enable_bce = false,
                "size" => o.enable_size_opt = false,
                _ => {}
            }
        }
        self
    }

    /// Derives the pass policy for `(mode, is_pm_host)`.
    #[inline(always)]
    pub const fn for_mode(mode: u8, is_pm_host: bool) -> Self {
        if is_pm_host {
            return Self { peephole_unlimited: true, strip_local_syms: true, ..Self::OPT_BASE };
        }
        let mid_opt = crate::opt::OptCfg::from_mode(mode, false);
        match mode {
            opt_mode::FAST => Self {
                peephole: false, peephole_unlimited: false, nounwind_lsda: false, icf: false, vfe: false,
                strip_local_syms: false, inline_attr_tier: 0, inline_attr_tiny_only: true,
                inline_user_combinator: false, inline_auto_mode: 0, inline_core_small: false,
                inline_max_depth: 0, inline_user_max_caller: 0, inline_generic_max_caller: 0,
                inline_loop_max_nodes: 0, inline_loop_always_only: true,
                inline_size_only: false, compact_eh: false, mid_opt,
            },
            opt_mode::DEFAULT => Self {
                inline_attr_tier: 1, inline_attr_tiny_only: true, inline_user_combinator: true,
                inline_auto_mode: 1, inline_core_small: false, inline_max_depth: 3,
                inline_user_max_caller: 1024, inline_generic_max_caller: 512,
                inline_loop_max_nodes: 0, inline_loop_always_only: true, mid_opt, ..Self::OPT_BASE
            },
            opt_mode::OS => Self {
                inline_attr_tier: 1, inline_attr_tiny_only: true, inline_auto_mode: 1,
                inline_max_depth: 3, inline_user_max_caller: 1024, inline_generic_max_caller: 512,
                inline_loop_max_nodes: 0, inline_loop_always_only: true,
                inline_size_only: true, compact_eh: true, mid_opt, ..Self::OPT_BASE
            },
            opt_mode::OZ => Self {
                inline_attr_tier: 1, inline_attr_tiny_only: true, inline_auto_mode: 1,
                inline_max_depth: 1, inline_user_max_caller: 512, inline_generic_max_caller: 256,
                inline_loop_max_nodes: 0, inline_loop_always_only: true,
                inline_size_only: true, compact_eh: true, mid_opt, ..Self::OPT_BASE
            },
            opt_mode::O1 => Self {
                inline_attr_tier: 2, inline_auto_mode: 1, inline_max_depth: 3,
                inline_user_max_caller: 2048, inline_generic_max_caller: 2048,
                inline_loop_max_nodes: 0, inline_loop_always_only: true, mid_opt, ..Self::OPT_BASE
            },
            opt_mode::O2 => Self {
                peephole_unlimited: true,
                inline_attr_tier: 3, inline_auto_mode: 2, inline_max_depth: 4,
                inline_user_max_caller: 4096, inline_generic_max_caller: 4096,
                inline_loop_max_nodes: 80, inline_loop_always_only: true, mid_opt, ..Self::OPT_BASE
            },
            // `O3` and post-release `INTENSE_MIN..=250` (`-O4`/`-Omax`): match `-O2`'s disciplined AST-level
            // pre-inlining (`tier 3`, `auto 2`, `depth 4`, `4096`-node callers, `#[inline(always)]`-only loops) so
            // blind AST pre-bloat never destroys canonical loops or inflates cold depth-0 functions before
            // `concorde-opt`'s loop-depth- & caller-count-aware SSA inliner + BCE + NEON vectorizer + unroller run.
            _ => Self {
                peephole_unlimited: true,
                inline_attr_tier: 3, inline_auto_mode: 2, inline_max_depth: 4,
                inline_user_max_caller: 4096, inline_generic_max_caller: 4096,
                inline_loop_max_nodes: 80, inline_loop_always_only: true, mid_opt, ..Self::OPT_BASE
            },
        }
    }
}

pub struct Opts {
    /// Defs to lower besides what `main` reaches: non-generic fns, assoc fns, consts and statics, in order.
    pub roots: Vec<u32>,
    /// Stub failures in the user crate too, instead of failing (for the scoreboard of a program that can't build yet).
    pub keep_going: bool,
    /// Phase B runs in this many shards (at most `threads`), each on a thread of its own (`shards`); 1 lowers
    /// everything on this thread. The output depends on neither this number nor timing (for more than one).
    pub shards: usize,
    /// Threads that run the shards.
    pub threads: usize,
    /// Which imports the system lacks (the code generator's question), asked on a thread of its own as soon as the
    /// merged module's imports are known (`Stats::missing_imports`).
    pub import_check: Option<ImportCheck>,
    /// Keep what a later lowering of the same world starts from (`Stats::prior`, `prior.rs`).
    pub keep: bool,
    /// Whole-world optimization mode (`opt_mode::DEFAULT` = `0`, `O1..=O3`, `INTENSE_MIN..=250`, `OS`, `OZ`, `FAST`).
    pub opt_mode: u8,
}

/// Which of the named imports the system lacks (`Opts::import_check`).
pub type ImportCheck = fn(&[String]) -> Vec<bool>;

/// What a lowered function is, for the counts.
pub mod class {
    /// A fn or assoc fn without generic arguments.
    pub const FN: usize = 0;
    /// The initializer of a const or static.
    pub const CONST: usize = 1;
    /// A generic fn instance (non-empty generic arguments).
    pub const INSTANCE: usize = 2;
    pub const CLOSURE: usize = 3;
    pub const DROP: usize = 4;
    /// Constructors and shims.
    pub const OTHER: usize = 5;
    pub const N: usize = 6;
    pub const NAMES: [&str; N] =
        ["fns", "const/static initializers", "generic instances", "closures", "drop glue", "ctors/shims"];
}

#[derive(Clone, Debug)]
pub struct Stub {
    pub class: usize,
    pub reason: String,
    /// Reached from `main` (phase A): calling it would abort the program.
    pub reachable: bool,
    pub user: bool,
    pub name: String,
    pub fid: u32,
}

/// What a function is, enough to name it (`What::name`): its instance kind and def (for drop glue, 32 bits of its type's
/// structural hash, `canon::type_hash`), and a closure's owner. Functions are
/// named only when a diagnostic needs it: naming all of them (60k for std hello, each path built and copied) cost
/// about 2 ms on the shards and the driver.
#[derive(Clone, Copy, Debug)]
pub struct What {
    pub kind: u8,
    pub def: u32,
    pub owner: u32,
}

impl What {
    /// A function lowering made itself (the entry wrapper): no name.
    pub const NONE: What = What { kind: u8::MAX, def: 0, owner: u32::MAX };

    pub fn name(&self, paths: &DefPaths) -> String {
        let path = |d: u32| paths.get(d as usize).cloned().unwrap_or_else(|| format!("def{d}"));
        match self.kind {
            u8::MAX => String::new(),
            kind::DROP => format!("drop glue #{:08x}", self.def),
            kind::CLOSURE | kind::REIFY | kind::CORO | kind::CORO_SHIM | kind::CORO_MOVE | kind::CORO_MOVE_SHIM
                if self.owner != u32::MAX =>
            {
                format!("closure #{} in {}", self.def, path(self.owner))
            }
            kind::CLOSURE | kind::REIFY => format!("closure #{}", self.def),
            _ => path(self.def),
        }
    }
}

#[derive(Default)]
pub struct Stats {
    /// `Opts::import_check` of the merged module's imports, under way (sharded lowering), with the merged module's
    /// `CallExt` ops (positions, in order) and its op count then.
    pub missing_imports: Option<(std::thread::JoinHandle<Vec<bool>>, Vec<u32>, usize)>,
    pub stages: Vec<(&'static str, f64)>,
    pub bodies: usize,
    /// Function id -> what it is (named on demand for diagnostics, `Stats::name`), and whether it comes from the user
    /// crate.
    pub what: Vec<What>,
    pub user: Vec<bool>,
    pub ok: [usize; class::N],
    pub stubbed: [usize; class::N],
    pub stubs: Vec<Stub>,
    /// Functions phase A found (what `main` reaches: function ids below this), and the statics it initializes before
    /// `main` (of all statics lowered).
    pub reach_funcs: usize,
    pub reach_statics: usize,
    pub all_statics: usize,
    /// Of the statics `main` reaches, those whose value is data (`Cx::static_value`): no initializer runs for them.
    pub data_statics: usize,
    /// Function ids of the roots (`Opts::roots`, in order), and how many of them were stubbed.
    pub root_fids: Vec<u32>,
    pub roots_stubbed: usize,
    /// Every function lowered, in order, with the ops and blocks it occupies (for the merge of phase-B shards).
    pub spans: Vec<Span>,
    /// Whether `main` reaches each function (merged ids): phase A's functions, or the replay of the shards' logs.
    pub reachable: Vec<bool>,
    /// Sharded lowering: instances claimed, claims a shard took from another, runs of roots taken.
    pub claims: [usize; 3],
    /// Sharded lowering: each shard's time lowering (not waiting for work).
    pub shard_ms: Vec<f64>,
    /// Thread-local statics whose initializer could not be evaluated (each thread starts with zeros): why.
    pub tls_zeroed: Vec<String>,
    /// The native libraries the user crate's `extern` blocks name (`#[link(name = "..")]`), in order, once each
    /// (`static=NAME` for `kind = "static"`).
    pub link_libs: Vec<String>,
    /// `Opts::keep`: what a later lowering of the same world takes (`Env::prior`), its module aside.
    pub prior: Option<Box<crate::prior::Prior>>,
    /// On a prior lowering (`Env::prior`): its functions in this module (every id below).
    pub prior_funcs: usize,
}

/// One lowered function: its id, its ops and blocks (`lo..hi` each), its class, whether it was stubbed, and the
/// references its lowering made (`lo..hi` in the shard's `refs` log; empty when not logging).
#[derive(Clone, Copy, Debug)]
pub struct Span {
    pub fid: u32,
    pub ops: (u32, u32),
    pub blocks: (u32, u32),
    pub class: u8,
    pub stubbed: bool,
    pub log: (u32, u32),
}

pub(crate) fn class_of(cx: &Cx, key: &Key) -> usize {
    match key.kind {
        kind::ITEM if !key.args.is_empty() => class::INSTANCE,
        kind::ITEM if matches!(cx.w.kind(key.def), dk::CONST | dk::ASSOC_CONST | dk::STATIC | dk::FIELD) => {
            class::CONST
        }
        kind::ITEM => class::FN,
        kind::CLOSURE => class::CLOSURE,
        kind::DROP => class::DROP,
        _ => class::OTHER,
    }
}

/// Whether the instance's source is in the user crate or a library compiled with it (drop glue and shims are
/// compiler-made: never).
pub(crate) fn is_user(cx: &Cx, key: &Key) -> bool {
    let def = match key.kind {
        kind::ITEM | kind::CTOR => key.def,
        kind::CLOSURE | kind::CORO | kind::CORO_MOVE => match cx.sess.closure(key.def) {
            Some((owner, _)) => owner,
            None => return false,
        },
        _ => return false,
    };
    cx.in_user_crates(def)
}

/// How `lower_all` preserves state for downstream consumers (`Prior` vs whole-module post-passes).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum KeepMode {
    /// Normal one-shot build: no `Prior` built; full VFE, peephole, nounwind LSDA pruning, and ICF.
    None,
    /// Standalone incremental `PatchMap` / resident JIT capture: builds `Prior` for `BodyOnly` delta patching while
    /// still running strictly intra-function peephole on the final executable (keeping VFE, cross-fn `nounwind_lsda`,
    /// and ICF disabled so future `BodyOnly` edits remain 100% sound).
    IncPatch,
    /// Shared-world proc-macro host reuse (`Env::prior`): builds `Prior` and leaves `m` unmutated for the target
    /// program's `lower_all`.
    HostShare,
}

/// Lowers `main` (and its static initializers) and every root in `opts.roots` into `m`, returning the module and its
/// stats.
pub fn lower_all<'a>(
    env: Env<'a>,
    sess: Session<'a>,
    prov: Provider<'a>,
    m: ModuleBuf,
    opts: &Opts,
) -> R<(ModuleBuf, Stats)> {
    let keep_mode = if opts.keep { KeepMode::HostShare } else { KeepMode::None };
    lower_all_inner(env, sess, prov, m, opts, keep_mode)
}

/// Like [`lower_all`], for standalone `--incremental` / `watch --in-memory` builds: captures `Stats::prior` for
/// `BodyOnly` delta patching while still running strictly intra-function peephole (`x19..x26` pinning, `x12..x15` BB
/// cache, frameless leaves, `ICMP+JMP`/`PTRIDX` fusion) on the executable instead of treating it as a shared-world
/// proc-macro host module.
pub fn lower_all_for_inc<'a>(
    env: Env<'a>,
    sess: Session<'a>,
    prov: Provider<'a>,
    m: ModuleBuf,
    opts: &Opts,
) -> R<(ModuleBuf, Stats)> {
    let keep_mode = if opts.keep { KeepMode::HostShare } else { KeepMode::IncPatch };
    lower_all_inner(env, sess, prov, m, opts, keep_mode)
}

fn lower_all_inner<'a>(
    env: Env<'a>,
    sess: Session<'a>,
    prov: Provider<'a>,
    mut m: ModuleBuf,
    opts: &Opts,
    keep_mode: KeepMode,
) -> R<(ModuleBuf, Stats)> {
    let build_prior = keep_mode != KeepMode::None;
    let host_share = keep_mode == KeepMode::HostShare;
    let t_h = Instant::now();
    let span = concorde_cpu::trace::span("lower: start (layout tables, main, entry)");
    let env_prior = env.prior;
    let crate::Ahead { shard_modules, scratch } = env.ahead.unwrap_or_default();
    let hcx = match env.adts {
        Some(t) => HeaderCx::with_adts(env.dump, env.sworld, env.tcx, t),
        None => HeaderCx::with_tcx(env.dump, env.sworld, env.tcx),
    };
    let hcx_ms = t_h.elapsed().as_secs_f64() * 1e3;
    let is_pm_host = !host_share
        && env.user_file.contains("concorde-pm-")
        && !std::env::var_os("CONCORDE_PM_DEBUG").is_some_and(|v| v == "1");
    let mut cx = Cx {
        user_krate: env.user_krate,
        libs: env.libs,
        target: env.target,
        user_file: env.user_file,
        panic_abort: env.panic_abort,
        user_ovf: env.overflow_checks,
        is_pm_host,
        opt_mode: opts.opt_mode,
        ceval: scratch.unwrap_or_default(),
        static_vals: Some(Default::default()),
        ..Cx::new(env.facts, env.sworld, sess, prov, hcx)
    };
    cx.init_krate_table();
    let is_lib = env.crate_kind.is_lib();
    let use_opt_layout = !build_prior
        && env_prior.is_none()
        && !is_pm_host
        && matches!(
            opts.opt_mode,
            opt_mode::O2 | opt_mode::O3 | opt_mode::INTENSE_MIN..=250 | opt_mode::OS | opt_mode::OZ
        )
        && std::env::var_os("CONCORDE_NO_LAYOUT_OPT").is_none();
    if use_opt_layout {
        cx.lc.set_policy(concorde_layout::LayoutPolicy::Optimized(Default::default()));
    }
    let tsp = concorde_cpu::trace::span("lower start: prepare ADT table");
    cx.prepare_adt_table()?;
    drop(tsp);
    if use_opt_layout
        && !is_lib
        && let Some(policy) = concorde_layout::optimize::PtrTagPolicy::resolve_closed_world_default()
    {
        let _s = concorde_cpu::trace::span("lower start: certify ptr-tagged enums");
        let certs = ptr_tag_cert::PtrTagCertTable::scan_closed_world(&mut cx, true);
        cx.lc.tcx.ptr_tag_certs = Some(certs.to_cert_map(&cx));
        let mut cfg = concorde_layout::optimize::OptimizeConfig::default();
        cfg.low_bit_ptr_tagging = true;
        cfg.ptr_tag_policy = policy;
        cx.lc.set_policy(concorde_layout::LayoutPolicy::Optimized(cfg));
    }
    let mut st = Stats::default();
    let tsp = concorde_cpu::trace::span("lower start: scan defs, main, handler");
    let t0 = Instant::now();
    // Single pass over `w.defs` collecting user/lib `#[link]` foreign mods, user `#[panic_handler]`, entry-point
    // candidates (`#[rustc_main]`, root `main`/`_start`, root module), export candidates (`#[no_mangle]`/
    // `#[export_name]`), `#[used]`/`#[link_section]` static candidates, `#[thread_local]` statics, and (for
    // `cdylib`/`staticlib`) user-crate `pub` non-generic fns — parallelized across `ShardWorkers` for large worlds
    // while preserving exact ascending `d` order.
    #[derive(Default)]
    struct ScanPart {
        fm: Vec<u32>,
        ec: Vec<u32>,
        td: Vec<u32>,
        uc: Vec<u32>,
        pc: Vec<u32>,
        ua: Vec<u32>,
        uco: Vec<u32>,
        ph: Option<u32>,
        ga: Option<u32>,
        rustc_main: Option<u32>,
        root_main: Option<u32>,
        root_start: Option<u32>,
        root_mod: Option<u32>,
    }
    let n_defs = cx.w.defs.len();
    let scan_range = |cx: &Cx<'_>, lo: usize, hi: usize| {
        use crate::shared::ab;
        const EXPORT_MASK: u32 = ab::H_NO_MANGLE | ab::H_EXPORT_NAME | ab::H_UNSAFE;
        const USED_MASK: u32 = ab::H_USED | ab::H_UNSAFE;
        let mut p = ScanPart::default();
        for d in lo as u32..hi as u32 {
            let kd = cx.w.kind(d);
            let mut static_hb = 0u32;
            let is_tls = if kd == dk::STATIC {
                static_hb = cx.header_bits(d);
                let tls = (static_hb & ab::H_THREAD_LOCAL) != 0;
                if tls {
                    p.td.push(d);
                }
                if p.ga.is_none() && (static_hb & ab::H_GLOBAL_ALLOC) != 0 {
                    p.ga = Some(d);
                }
                tls
            } else {
                false
            };
            if !cx.in_user_crates(d) {
                continue;
            }
            let in_user_krate = cx.f.krate.get(d as usize) == Some(&cx.user_krate);
            match kd {
                dk::FOREIGN_MOD => p.fm.push(d),
                dk::MOD if !is_lib && in_user_krate && p.root_mod.is_none() && cx.w.parent(d) == u32::MAX => {
                    p.root_mod = Some(d);
                }
                dk::STRUCT | dk::ENUM | dk::UNION if in_user_krate => p.ua.push(d),
                dk::CONST | dk::ASSOC_CONST if in_user_krate && !cx.is_foreign(d) && cx.w.gen_total[d as usize] == 0 => {
                    let parent = cx.w.parent(d);
                    if parent == concorde_ty::consts::NONE || cx.w.kind(parent) != dk::TRAIT {
                        p.uco.push(d);
                    }
                }
                dk::FN | dk::ASSOC_FN | dk::STATIC => {
                    if kd == dk::FN {
                        let want_ph = p.ph.is_none() && cx.w.gen_total[d as usize] == 0;
                        let want_rm = !is_lib && in_user_krate && p.rustc_main.is_none();
                        if want_ph || want_rm {
                            let (is_ph, is_rm) = fn_entry_and_panic_attrs(cx, d, want_ph, want_rm);
                            if is_ph {
                                p.ph = Some(d);
                            }
                            if is_rm {
                                p.rustc_main = Some(d);
                            }
                        }
                        if !is_lib && in_user_krate {
                            let parent = cx.w.parent(d);
                            if parent != u32::MAX && cx.w.kind(parent) == dk::MOD && cx.w.parent(parent) == u32::MAX {
                                let nm = cx.name_str(d);
                                if p.root_main.is_none() && nm == "main" {
                                    p.root_main = Some(d);
                                } else if p.root_start.is_none() && nm == "_start" {
                                    p.root_start = Some(d);
                                }
                            }
                        }
                    }
                    if !cx.is_foreign(d) {
                        let hb = if kd == dk::STATIC { static_hb } else { cx.header_bits(d) };
                        if (hb & EXPORT_MASK) != 0 {
                            p.ec.push(d);
                        }
                        if is_lib
                            && kd == dk::FN
                            && in_user_krate
                            && cx.w.gen_total[d as usize] == 0
                            && cx.prov_ref().refs.resolved.dvis.as_slice().get(d as usize)
                                == Some(&concorde_resolve::consts::PUBLIC)
                        {
                            p.pc.push(d);
                        }
                        if kd == dk::STATIC
                            && !is_tls
                            && ((hb & USED_MASK) != 0 || cx.item_attr(d, "link_section"))
                        {
                            p.uc.push(d);
                        }
                    }
                }
                _ => {}
            }
        }
        p
    };
    let scanned = if opts.shards > 1 && n_defs >= 8192 {
        struct ScanCx<'a, 'b>(&'b Cx<'a>);
        // SAFETY: `scan_range` only reads immutable world/facts/provider tables and atomic `Shared::attr_bits`.
        unsafe impl Sync for ScanCx<'_, '_> {}
        let scx = ScanCx(&cx);
        let scx_ref = &scx;
        let n = opts.shards.clamp(2, 16);
        let chunk = n_defs.div_ceil(n);
        let parts: std::sync::Mutex<Vec<Option<ScanPart>>> =
            std::sync::Mutex::new((0..n).map(|_| None).collect());
        let run_part = |scx: &ScanCx<'_, '_>, idx: usize| {
            let lo = (idx * chunk).min(n_defs);
            let hi = ((idx + 1) * chunk).min(n_defs);
            let res = scan_range(scx.0, lo, hi);
            parts.lock().unwrap_or_else(|e| e.into_inner())[idx] = Some(res);
        };
        crate::shards::run_workers(n - 1, &|tid| run_part(scx_ref, tid + 1), || run_part(scx_ref, 0));
        let mut merged = ScanPart::default();
        for part in parts.into_inner().unwrap_or_else(|e| e.into_inner()).into_iter().flatten() {
            merged.fm.extend(part.fm);
            merged.ec.extend(part.ec);
            merged.td.extend(part.td);
            merged.uc.extend(part.uc);
            merged.pc.extend(part.pc);
            merged.ua.extend(part.ua);
            merged.uco.extend(part.uco);
            if merged.ph.is_none() {
                merged.ph = part.ph;
            }
            if merged.ga.is_none() {
                merged.ga = part.ga;
            }
            if merged.rustc_main.is_none() {
                merged.rustc_main = part.rustc_main;
            }
            if merged.root_main.is_none() {
                merged.root_main = part.root_main;
            }
            if merged.root_start.is_none() {
                merged.root_start = part.root_start;
            }
            if merged.root_mod.is_none() {
                merged.root_mod = part.root_mod;
            }
        }
        merged
    } else {
        scan_range(&cx, 0, n_defs)
    };
    let ScanPart {
        fm: foreign_mods,
        ec: export_cands,
        td: tls_defs,
        uc: used_cands,
        pc: pub_c_cands,
        ua: user_adts,
        uco: user_consts,
        ph: user_ph,
        ga: global_alloc,
        rustc_main: user_rustc_main,
        root_main: user_root_main,
        root_start: user_root_start,
        root_mod: user_root_mod,
    } = scanned;
    cx.global_alloc = Some(global_alloc);
    st.link_libs = cx.link_libs_of(&foreign_mods);
    cx.init_exports(&export_cands);
    validate_user_adts_and_consts(&mut cx, &user_adts, &user_consts)?;
    let (main, is_bare_start) = if is_lib {
        (None, false)
    } else if let Some(d) = user_rustc_main
        .or(user_root_main)
        .or_else(|| user_root_mod.and_then(|root| imported_main(&cx, root)))
    {
        (Some(d), false)
    } else if let Some(d) = user_root_start.or_else(|| {
        cx.exports()
            .get("_start")
            .copied()
            .filter(|&d| cx.w.kind(d) == dk::FN && cx.f.krate.get(d as usize) == Some(&cx.user_krate))
    }) {
        (Some(d), true)
    } else {
        return Err("no `main` function in the user crate".into());
    };
    // The `#[panic_handler]` of the user crate or one of its libraries, else std's (`std::panicking::panic_handler`,
    // when std is linked).
    let ph = user_ph.or_else(|| {
        cx.f.paths
            .find("std::panicking::panic_handler")
            .find(|&d| cx.w.kind(d) == dk::FN && cx.has_attr(d, "panic_handler"))
    });
    // `panic_impl` (the `extern "Rust"` end of `core::panicking::panic_fmt`) is a call of the program's handler.
    cx.panic_handler = ph;
    // On a prior lowering of the same world (`prior.rs`): `m` is its module, its functions are this context's.
    let mut taken = crate::prior::take(&mut cx, &mut m, env_prior, env.ctx, opts)?;
    if let Some(p) = ph {
        cx.func_id(&mut m, Key::item(p, vec![]));
    }
    // A program that links std unwinds (`unwind.rs`): std's `rust_eh_personality` is the personality of its landing
    // pads (a prior's module has it already).
    if let Some(p) = cx.f.def("std::sys::personality::gcc::rust_eh_personality") {
        let f = cx.func_id(&mut m, Key::item(p, vec![]));
        if m.personality.map(|x| x.0) != Some(f) {
            m.set_personality(f);
        }
    }
    // Export `#[no_mangle]` / `#[export_name]` non-generic fns in user/lib crates so native C/static-archive
    // callbacks (e.g. `blake3_neon.c` -> `_blake3_compress_in_place_portable`) and `cdylib`/`staticlib` library roots
    // stay live and appear in the export table.
    let w = cx.w;
    let mut exported_fns: Vec<(String, u32)> = cx
        .exports()
        .iter()
        .filter(|&(sym, &d)| {
            matches!(w.kind(d), dk::FN | dk::ASSOC_FN)
                && w.gen_total[d as usize] == 0
                && main != Some(d)
                && ph != Some(d)
                && (is_lib || sym != "main")
                && sym != "rust_eh_personality"
        })
        .map(|(sym, &d)| (sym.clone(), d))
        .collect();
    exported_fns.sort_unstable_by(|a, b| a.0.cmp(&b.0));
    let mut exported_defs = concorde_cpu::FxSet::default();
    for (sym, d) in exported_fns {
        exported_defs.insert(d);
        let fid = cx.func_id(&mut m, Key::item(d, vec![]));
        let obj_sym = cx.fixed_symbol(d).map_or_else(|| cx.obj_symbol(&sym), String::from);
        m.add_export(&obj_sym, fid);
    }
    // For `cdylib`/`staticlib`, also root & export user-crate `pub extern "C"`/`"C-unwind"`/`"system"` non-generic fns.
    if is_lib {
        for d in pub_c_cands {
            if !exported_defs.insert(d) || ph == Some(d) {
                continue;
            }
            if matches!(cx.abi_name(d), Some("C" | "C-unwind" | "system" | "system-unwind")) {
                let key = Key::item(d, vec![]);
                let fid = cx.func_id(&mut m, key.clone());
                let obj_sym = cx.fixed_symbol(d).map_or_else(|| cx.symbol(&key).into_string(), String::from);
                m.add_export(&obj_sym, fid);
            }
        }
    }
    drop(tsp);
    let tsp = concorde_cpu::trace::span("lower start: thread locals");
    // Thread-locals, with their initial bytes, before anything addresses them.
    for (d, e) in cx.thread_locals_parallel(&mut m, env.dump, &tls_defs, opts.shards) {
        st.tls_zeroed.push(format!("{}: {e}", cx.path(d)));
    }
    // Root `#[used]` and custom `#[link_section]` statics in the base data image (outside `ModuleBuf::data_items`),
    // packing custom sections contiguously for `section$start$`/`section$end$` and `__start_`/`__stop_` bounds.
    let args_ctor = if is_lib { cx.args_constructor() } else { None };
    cx.layout_rooted_and_link_section_statics(&mut m, &used_cands, args_ctor);
    // Root `#[no_mangle]`/`#[export_name]` non-TLS statics in user/lib crates so native C/asm code (and `cdylib` /
    // `staticlib` exports) keeps them live even under reachability-driven (`main_only_lower`) lowering.
    {
        let mut exported_statics: Vec<(String, u32)> = cx
            .exports()
            .iter()
            .filter(|&(_, &d)| w.kind(d) == dk::STATIC)
            .map(|(sym, &d)| (sym.clone(), d))
            .collect();
        exported_statics.sort_unstable_by(|a, b| a.0.cmp(&b.0));
        for (sym, d) in exported_statics {
            if !cx.item_attr(d, "thread_local")
                && let Ok(t) = cx.static_ty(d)
                && let Ok(off) = cx.static_data(&mut m, d, t)
            {
                let obj_sym = cx.fixed_symbol(d).map_or_else(|| cx.obj_symbol(&sym), String::from);
                m.add_data_export(&obj_sym, off);
            }
        }
    }
    drop(tsp);
    let tsp = concorde_cpu::trace::span("lower start: lang_start");
    let entry: Option<FuncId> = if let Some(main) = main {
        let e = match cx.lang_start_for(main) {
            Some(start) => {
                let f = m.declare_func();
                Fx::with_far_retry(&mut cx, &mut m, |cx, m| Fx::build_start(cx, m, f, main, start))?;
                f
            }
            None => {
                let main_fid = cx.func_id(&mut m, Key::item(main, vec![]));
                let init_statics = cx.init_func_statics();
                if init_statics.is_empty() {
                    main_fid
                } else {
                    let f = m.declare_func();
                    Fx::with_far_retry(&mut cx, &mut m, |cx, m| {
                        Fx::build_no_main_ctors(cx, m, f, main_fid, &init_statics)
                    })?;
                    f
                }
            }
        };
        m.entry_func = e.0;
        Some(e)
    } else {
        m.entry_func = u32::MAX;
        None
    };
    drop(tsp);
    drop(span);
    let (shard_names, inits, namer, kept) = match env.ctx {
        // Every function lowered once, by the shards, without rounds (`shards::run`); on a prior lowering, the roots it
        // has not lowered.
        Some(ctx) if opts.shards > 1 => {
            let (mut roots, prior_roots) = crate::prior::own_roots(&cx, &opts.roots);
            if !roots.is_empty() && !build_prior && !is_lib && let Some(main_def) = main {
                let mut mandatory = Vec::with_capacity(4 + tls_defs.len() + used_cands.len());
                mandatory.push(main_def);
                if let Some(p) = ph {
                    mandatory.push(p);
                }
                if let Some(ga) = global_alloc {
                    mandatory.push(ga);
                }
                mandatory.extend_from_slice(&tls_defs);
                mandatory.extend_from_slice(&used_cands);
                roots = crate::reach_bfs::prune_unreachable_roots(&cx, Some(ctx), roots, &mandatory, &exported_defs);
            }
            let o = Opts { roots, import_check: opts.import_check, keep: build_prior, ..*opts };
            let lw = crate::shards::run(&mut cx, &mut m, env.dump, ctx, &o, &mut st, shard_modules)?;
            if let Some(t) = taken.as_mut() {
                crate::prior::finish(&cx, &mut m, &mut st, t, &prior_roots);
            }
            let mut inits = vec![];
            for (f, off, def) in lw.inits {
                inits.push((f, off, cx.static_ty(def)?));
            }
            st.stages.insert(0, ("  of which: layout tables (ADT table)", hcx_ms));
            (lw.names, inits, Some(lw.namer), lw.kept)
        }
        _ => {
            let inits = lower_serial(&mut cx, &mut m, opts, &mut st, t0)?;
            st.stages.insert(0, ("  of which: layout tables (ADT table)", hcx_ms));
            (vec![], inits, None, None)
        }
    };
    let span = concorde_cpu::trace::span("lower: entry, names");
    if !inits.is_empty()
        && let Some(entry) = entry
    {
        // Only the statics `main` reaches are initialized before it; the others are read only by code it can't reach.
        let wrapper = m.declare_func();
        Fx::with_far_retry(&mut cx, &mut m, |cx, m| Fx::build_entry(cx, m, wrapper, entry, &inits))?;
        m.entry_func = wrapper.0;
    }
    if is_lib {
        let ctors: Vec<u32> = args_ctor.into_iter().chain(cx.init_func_statics()).collect();
        if !inits.is_empty() || !ctors.is_empty() {
            let f = m.declare_func();
            Fx::with_far_retry(&mut cx, &mut m, |cx, m| Fx::build_library_init(cx, m, f, &inits, &ctors))?;
            // (Last in the data, and outside `data_items`: a root.)
            let at = m.add_data(&[0; 8], 8);
            m.add_reloc(at, concorde_codegen::ir::RelocTarget::Func(f), 0);
            m.init_array = Some(at);
        }
    }
    st.bodies = cx.sess.typed.len();
    st.roots_stubbed = if st.stubs.is_empty() {
        0
    } else {
        let mut is_root = vec![false; m.n_funcs];
        for &f in &st.root_fids {
            if let Some(r) = is_root.get_mut(f as usize) {
                *r = true;
            }
        }
        st.stubs.iter().filter(|s| is_root.get(s.fid as usize) == Some(&true)).count()
    };
    let tn = Instant::now();
    let mut what = vec![What::NONE; m.n_funcs];
    let mut user = vec![false; m.n_funcs];
    // A prior lowering's functions (none of them the user's: its world's user crates are not this one's).
    if let Some(p) = cx.prior {
        for (f, w) in what.iter_mut().enumerate().take(p.prior.n_funcs) {
            *w = p.what(f).unwrap_or(What::NONE);
        }
    }
    for (k, f) in cx.fids.iter() {
        what[f.0 as usize] = what_of(&cx, k);
        user[f.0 as usize] = is_user(&cx, k);
    }
    let total_shard_names: usize = shard_names.iter().map(|(n, _)| n.len()).sum();
    if shard_names.len() >= 2 && total_shard_names >= 8192 {
        #[derive(Clone, Copy)]
        struct ScatterPtr(*mut What, *mut bool);
        // SAFETY: every shard lowered strictly disjoint merged function IDs `mf = sh.func(f) < m.n_funcs`.
        unsafe impl Send for ScatterPtr {}
        unsafe impl Sync for ScatterPtr {}
        impl ScatterPtr {
            #[inline]
            unsafe fn set(self, mf: usize, w: What, u: bool) {
                // SAFETY: `mf < m.n_funcs` and disjoint across shards.
                unsafe {
                    *self.0.add(mf) = w;
                    *self.1.add(mf) = u;
                }
            }
        }
        let sp = ScatterPtr(what.as_mut_ptr(), user.as_mut_ptr());
        let sn_ref = &shard_names;
        concorde_cpu::shared_pool().for_each_claimed(sn_ref.len(), 1, |i| {
            let (ns, sh) = &sn_ref[i];
            for &(f, w, u) in ns {
                // SAFETY: `sh.func(f) < m.n_funcs` and disjoint across shards.
                unsafe { sp.set(sh.func(f) as usize, w, u) };
            }
        });
        drop(shard_names);
    } else {
        for (ns, sh) in shard_names {
            for (f, w, u) in ns {
                let mf = sh.func(f) as usize;
                what[mf] = w;
                user[mf] = u;
            }
        }
    }
    st.what = what;
    st.user = user;
    drop(span);
    let entry_sym = if is_bare_start { "_start" } else { "main" };
    symbols(&mut cx, &mut m, namer, entry, entry_sym, taken.map(|t| t.names), keep_mode);
    if m.n_funcs > st.what.len() {
        st.what.resize(m.n_funcs, What::NONE);
        st.user.resize(m.n_funcs, false);
    }
    st.stages.push(("  of which: function records, symbols", tn.elapsed().as_secs_f64() * 1e3));
    // What a later lowering of the same world takes: the kept parts, the main context's interner, the counts.
    if let Some(k) = kept.filter(|_| build_prior) {
        let settings = cx.settings();
        let spare = concorde_ty::solve_cpu::Tcx::from_view(
            concorde_ty::interner::TyView { ents: &[[0; 4]], pool: &[0], n_types: 1 },
            1,
        );
        let mut tcx = std::mem::replace(&mut cx.lc.tcx.solver.tcx, spare);
        // On a prior lowering of the same world: its functions too.
        let k = match cx.prior {
            Some(on) => crate::prior::chain(k, on, &mut tcx),
            None => k,
        };
        let adts = Some(cx.lc.tcx.table().clone());
        let attr_bits = cx.sh.snapshot_attr_bits();
        let sig_consts = std::sync::Arc::clone(&cx.sess.sig_consts);
        st.prior = Some(Box::new(crate::prior::Prior::of(
            k, tcx, &st, m.n_funcs, settings, adts, attr_bits, sig_consts,
        )));
    }
    // Free heavy owned `Cx` tables (`Arc<Shared>`, `Tcx`, `LayoutCx` cache, `BaseMap`s, `ceval` scratch):
    // synchronously on large `-O1+` builds or `<= 24 GiB` hosts so memory is reclaimed before `concorde-opt` +
    // `concorde-codegen`, and on a `Qos::Utility` thread on `-O0` (`> 24 GiB`) / small builds off the critical path.
    let sync_drop = crate::shards::need_sync_drop(cx.opt_policy().mid_opt.any(), cx.w.defs.len(), 0);
    let garbage = cx.take_garbage();
    if sync_drop {
        let _s = concorde_cpu::trace::span("lower: free main cx (sync)");
        drop(garbage);
    } else {
        std::thread::spawn(move || {
            concorde_cpu::Qos::Utility.set_current();
            let _s = concorde_cpu::trace::span("lower: free main cx");
            drop(garbage);
        });
    }
    Ok((m, st))
}

/// Lowering on this thread (one shard): phase A lowers what `main` reaches, transitively (the statics it uses are those
/// initialized before `main`), phase B every other root and what it needs. Returns the static initializers to run before
/// `main` (function, data offset, type), in dependency order.
fn lower_serial(
    cx: &mut Cx<'_>,
    m: &mut ModuleBuf,
    opts: &Opts,
    st: &mut Stats,
    t0: Instant,
) -> R<Vec<(FuncId, u32, u32)>> {
    let is_x86 = cx.target.arch == concorde_load::Arch::X86_64;
    let mut dr = Drain { qi: 0, statics_done: 0, phase_a: true, stencils: StencilCheck::for_arch(is_x86) };
    dr.run(cx, m, opts, st)?;
    let t_a = t0.elapsed().as_secs_f64() * 1e3;
    st.reach_funcs = cx.queue.len();
    st.reach_statics = cx.static_list.len();
    dr.phase_a = false;
    for &d in &opts.roots {
        let f = cx.func_id(m, Key::item(d, vec![]));
        st.root_fids.push(f.0);
    }
    dr.run(cx, m, opts, st)?;
    st.all_statics = cx.static_list.len();
    st.reachable = (0..m.n_funcs).map(|f| f < st.reach_funcs).collect();
    let total = t0.elapsed().as_secs_f64() * 1e3;
    st.stages =
        vec![("  of which: phase A (what main reaches)", t_a), ("  of which: phase B (everything else)", total - t_a)];
    let mut inits = vec![];
    let reached: Vec<u32> = cx.static_list[..st.reach_statics].iter().map(|s| s.0).collect();
    let mut deps: FxMap<u32, Vec<u32>> = FxMap::default();
    for &(f, d) in &cx.static_refs {
        deps.entry(f).or_default().push(d);
    }
    let fids: Vec<u32> = reached.iter().map(|&d| cx.func_id(m, Key::item(d, vec![])).0).collect();
    let fid_of: FxMap<u32, u32> = reached.iter().copied().zip(fids).collect();
    let order = crate::refs::init_order(&reached, |d| deps.get(&fid_of[&d]).cloned().unwrap_or_default());
    for def in order {
        if cx.static_vals.as_ref().is_some_and(|v| v.contains_key(&def)) {
            st.data_statics += 1;
            continue;
        }
        let &(_, off, t) = cx.static_list[..st.reach_statics].iter().find(|s| s.0 == def).unwrap();
        inits.push((FuncId(fid_of[&def]), off, t));
    }
    Ok(inits)
}

/// Validates user-crate ADTs (invalid `#[repr(...)]`, out-of-range enum discriminants, infinite-size / `TooDeep`
/// types, empty unions, size overflows) and non-generic `const` items (e.g. `const X: i32 = 1 / 0;`) eagerly so
/// invalid definitions fail compilation even when unreferenced by `main`.
fn validate_user_adts_and_consts(cx: &mut Cx<'_>, user_adts: &[u32], user_consts: &[u32]) -> R<()> {
    use concorde_layout::LayoutError;
    use concorde_ty::consts::{NONE, tf, ty as tyc};
    let mut poisoned = false;
    for &d in user_adts {
        if let Some(info) = cx.lc.tcx.table().adts.get(&d) {
            if let Err(e) = info.repr.validate() {
                return Err(format!("invalid `#[repr(...)]` on `{}`: {e}", cx.path(d)));
            }
            if let Err(ref msg) = info.discrs {
                return Err(format!("invalid enum discriminant on `{}`: {msg}", cx.path(d)));
            }
        }
        let n_gen = cx.w.gen_total[d as usize] as usize;
        let adt_ty = if n_gen == 0 {
            cx.tcx().adt(d, &[])
        } else {
            let args = vec![tyc::UNIT; n_gen];
            cx.tcx().adt(d, &args)
        };
        if let Err(e) = cx.lc.layout_of(adt_ty) {
            match e {
                LayoutError::TooDeep => {
                    return Err(format!("recursive type `{}` has infinite size", cx.path(d)));
                }
                LayoutError::ReprConflict | LayoutError::SizeOverflow | LayoutError::EmptyUnion => {
                    return Err(format!("invalid layout for `{}`: {e}", cx.path(d)));
                }
                _ => poisoned = true,
            }
        }
    }
    if poisoned {
        // `LayoutCx::layout_of` caches `Err(Unsupported("array length ..."))` on both `adt_ty` and nested field
        // ADTs before `prepare_compound_layout` evaluates const array lengths (e.g. `semver::Identifier`'s
        // `tail: [u8; TAIL_BYTES]`). Evict poisoned entries before eager `user_consts` evaluation so `Cx::tl`
        // recomputes layouts cleanly after `prepare_compound_layout` evaluates those shapes.
        cx.lc.clear_cache();
    }
    for &d in user_consts {
        let mut cur = cx.w.parent(d);
        let mut generic_ancestor = false;
        while cur != NONE && (cur as usize) < cx.w.gen_total.len() {
            if cx.w.gen_total[cur as usize] > 0 {
                generic_ancestor = true;
                break;
            }
            cur = cx.w.parent(cur);
        }
        if generic_ancestor || cx.body_of(d).is_err() {
            continue;
        }
        let t = cx.w.ty_of.get(d as usize).copied().unwrap_or(0);
        if t == 0 || cx.tcx().flags(t) & (tf::HAS_ERROR | tf::HAS_PARAM) != 0 {
            continue;
        }
        if let Err(e) = cx.eval_const(d, &[]) {
            return Err(format!("evaluation of constant `{}` failed: {e}", cx.path(d)));
        }
    }
    Ok(())
}

impl Stats {
    /// The readable name of function `f`, for diagnostics.
    pub fn name(&self, f: usize, paths: &DefPaths) -> String {
        self.what.get(f).map_or_else(String::new, |w| w.name(paths))
    }
}

/// What the instance `key` is (`What`).
pub(crate) fn what_of(cx: &Cx, key: &Key) -> What {
    let owner = match key.kind {
        kind::CLOSURE | kind::REIFY | kind::CORO | kind::CORO_SHIM | kind::CORO_MOVE | kind::CORO_MOVE_SHIM => {
            cx.sess.closure(key.def).map_or(u32::MAX, |(owner, _)| owner)
        }
        _ => u32::MAX,
    };
    // Drop glue is named by a hash of its type's structure: the type's id is the shard's own, which varies run to run.
    let def = match key.kind {
        kind::DROP => crate::canon::type_hash(&cx.lc.tcx.solver.tcx, key.def) as u32,
        _ => key.def,
    };
    What { kind: key.kind, def, owner }
}

pub(crate) fn describe(cx: &Cx, key: &Key) -> String {
    what_of(cx, key).name(&cx.f.paths)
}

#[cfg(test)]
mod tests {
    use super::{OptPolicy, opt_mode};

    #[test]
    fn opt_policy_maps_full_mode_ladder_cleanly() {
        let fast = OptPolicy::for_mode(opt_mode::FAST, false);
        assert!(!fast.peephole && !fast.nounwind_lsda && !fast.icf && !fast.vfe && fast.inline_max_depth == 0);

        let def = OptPolicy::for_mode(opt_mode::DEFAULT, false);
        assert!(def.peephole && def.nounwind_lsda && def.icf && def.vfe && !def.strip_local_syms);
        assert_eq!((def.inline_attr_tier, def.inline_attr_tiny_only, def.inline_auto_mode), (1, true, 1));

        let o1 = OptPolicy::for_mode(opt_mode::O1, false);
        assert_eq!((o1.inline_attr_tier, o1.inline_attr_tiny_only, o1.inline_auto_mode, o1.inline_max_depth), (2, false, 1, 3));
        assert_eq!((o1.inline_user_max_caller, o1.inline_loop_max_nodes), (2048, 0));
        assert!(o1.mid_opt.enable_sroa && o1.mid_opt.enable_cfg && o1.mid_opt.enable_gvn && !o1.mid_opt.enable_licm);

        let o2 = OptPolicy::for_mode(opt_mode::O2, false);
        let o3 = OptPolicy::for_mode(opt_mode::O3, false);
        let o4 = OptPolicy::for_mode(opt_mode::INTENSE_MIN, false);
        assert_eq!((o2.inline_attr_tier, o2.inline_auto_mode, o2.inline_max_depth, o2.inline_user_max_caller), (3, 2, 4, 4096));
        assert_eq!((o2.inline_loop_max_nodes, o2.inline_loop_always_only, o2.peephole_unlimited), (80, true, true));
        assert!(o2.mid_opt.enable_sroa && o2.mid_opt.enable_licm && o2.mid_opt.enable_magic_div && o2.mid_opt.enable_select && o2.mid_opt.unroll_factor == 1);
        assert!(o3.peephole_unlimited && o3.mid_opt.unroll_factor == 1);
        assert_eq!(o3, o4, "-O4+ maps cleanly to O3 release policy");
        assert_eq!((o3.inline_attr_tier, o3.inline_auto_mode, o3.inline_max_depth, o3.inline_user_max_caller), (3, 2, 4, 4096));
        assert_eq!((o3.inline_loop_max_nodes, o3.inline_loop_always_only), (80, true));

        let os = OptPolicy::for_mode(opt_mode::OS, false);
        let oz = OptPolicy::for_mode(opt_mode::OZ, false);
        assert!(os.inline_size_only && os.mid_opt.enable_size_opt && os.compact_eh);
        assert!(oz.inline_size_only && oz.mid_opt.enable_size_opt && oz.compact_eh && oz.inline_max_depth == 1);
        assert!(os.inline_attr_tiny_only && os.icf && os.nounwind_lsda);

        let pm = OptPolicy::for_mode(opt_mode::FAST, true);
        assert!(pm.peephole && pm.peephole_unlimited && pm.strip_local_syms && pm.inline_attr_tier == 3 && !pm.mid_opt.any());
        assert!(!def.mid_opt.any() && !fast.mid_opt.any(), "DEFAULT and FAST must have zero mid-end overhead");
    }

    #[test]
    fn inc_patch_keep_mode_runs_peephole_while_disabling_vfe_nounwind_and_icf() {
        use super::{KeepMode, names::post_passes_for};

        let def = OptPolicy::for_mode(opt_mode::DEFAULT, false);
        let fast = OptPolicy::for_mode(opt_mode::FAST, false);

        // One-shot DEFAULT build runs all four post-reachability passes.
        assert_eq!(post_passes_for(def, KeepMode::None, false), (true, true, true, true));
        // Incremental `PatchMap` / resident JIT capture runs intra-function peephole only (keeps `PatchMap`
        // slots unaliased, vtables unzeroed, and call LSDAs intact for future `BodyOnly` patches).
        assert_eq!(post_passes_for(def, KeepMode::IncPatch, false), (false, true, false, false));
        // FAST mode still skips peephole under `IncPatch`.
        assert_eq!(post_passes_for(fast, KeepMode::IncPatch, false), (false, false, false, false));
        // Shared-world proc-macro host reuse and prior-backed builds skip all four mutating passes.
        assert_eq!(post_passes_for(def, KeepMode::HostShare, false), (false, false, false, false));
        assert_eq!(post_passes_for(def, KeepMode::IncPatch, true), (false, false, false, false));
        assert_eq!(post_passes_for(def, KeepMode::None, true), (false, false, false, false));
    }
}
