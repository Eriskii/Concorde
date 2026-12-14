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

mod drain;
mod entry;
mod names;

pub(crate) use drain::Drain;
use entry::{imported_main, rustc_main, user_fn};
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
    /// Max explicit `#[inline]` body tier (`0` = off, `1` = `<= 24`, `2` = `<= 64`, `3` = `<= 96` nodes).
    pub inline_attr_tier: u8,
    /// Require explicit `#[inline]` bodies to be `LEAF_TINY_TAIL` (`<= 16`-node single-tail, loop/return-free, never
    /// `fold*`) outside user-crate combinators so Default & Size modes stay `<= 0 ms` compile-time and 100% `m9`-exact.
    pub inline_attr_tiny_only: bool,
    /// Allow panic-free, loop-free `<= 40`-node explicit `#[inline]` combinators (`LEAF_COMBINATOR`, e.g. `Iter::next`,
    /// `Option::map`/`and_then`/`unwrap_or`, `Range::next`) strictly inside user/Cargo crate callers (`0 ms` on `std`).
    pub inline_user_combinator: bool,
    /// Non-`#[inline]` auto-inlining level: `0` = off, `1` = `LEAF_PURE_GETTER` (`<= 10`-node call/branch/panic-free
    /// getter/wrapper), `2` = Tier-1 (`<= 24`-node) panic-free Free Fat-LTO.
    pub inline_auto_mode: u8,
    /// Allow `#[inline]` inlining inside small (`<= 320`-node) non-generic `core`/`alloc` callers.
    pub inline_core_small: bool,
    /// Max nested inline depth (`0..=4`).
    pub inline_max_depth: u8,
    /// Max caller AST node count for user/library crates (`0` when inlining disabled).
    pub inline_user_max_caller: u16,
    /// Max caller AST node count for demand-instantiated generics (`0` when inlining disabled).
    pub inline_generic_max_caller: u16,
}

impl OptPolicy {
    /// Derives the pass policy for `(mode, is_pm_host)`.
    pub const fn for_mode(mode: u8, is_pm_host: bool) -> Self {
        if is_pm_host {
            return Self {
                peephole: true,
                peephole_unlimited: true,
                nounwind_lsda: true,
                icf: true,
                vfe: true,
                strip_local_syms: true,
                inline_attr_tier: 3,
                inline_attr_tiny_only: false,
                inline_user_combinator: false,
                inline_auto_mode: 2,
                inline_core_small: true,
                inline_max_depth: 4,
                inline_user_max_caller: 3072,
                inline_generic_max_caller: 3072,
            };
        }
        match mode {
            opt_mode::FAST => Self {
                peephole: false,
                peephole_unlimited: false,
                nounwind_lsda: false,
                icf: false,
                vfe: false,
                strip_local_syms: false,
                inline_attr_tier: 0,
                inline_attr_tiny_only: true,
                inline_user_combinator: false,
                inline_auto_mode: 0,
                inline_core_small: false,
                inline_max_depth: 0,
                inline_user_max_caller: 0,
                inline_generic_max_caller: 0,
            },
            opt_mode::DEFAULT => Self {
                peephole: true,
                peephole_unlimited: false,
                nounwind_lsda: true,
                icf: true,
                vfe: true,
                strip_local_syms: false,
                inline_attr_tier: 1,
                inline_attr_tiny_only: true,
                inline_user_combinator: true,
                inline_auto_mode: 1,
                inline_core_small: false,
                inline_max_depth: 2,
                inline_user_max_caller: 1024,
                inline_generic_max_caller: 256,
            },
            opt_mode::OS | opt_mode::OZ => Self {
                peephole: true,
                peephole_unlimited: false,
                nounwind_lsda: true,
                icf: true,
                vfe: true,
                strip_local_syms: false,
                inline_attr_tier: 1,
                inline_attr_tiny_only: true,
                inline_user_combinator: false,
                inline_auto_mode: 1,
                inline_core_small: true,
                inline_max_depth: 2,
                inline_user_max_caller: 1024,
                inline_generic_max_caller: 512,
            },
            opt_mode::O1 => Self {
                peephole: true,
                peephole_unlimited: false,
                nounwind_lsda: true,
                icf: true,
                vfe: true,
                strip_local_syms: false,
                inline_attr_tier: 2,
                inline_attr_tiny_only: false,
                inline_user_combinator: false,
                inline_auto_mode: 2,
                inline_core_small: true,
                inline_max_depth: 3,
                inline_user_max_caller: 2048,
                inline_generic_max_caller: 2048,
            },
            // `O2`, `O3`, and post-release `INTENSE_MIN..=250` (`-O4+` maps cleanly to `O3` today).
            _ => Self {
                peephole: true,
                peephole_unlimited: false,
                nounwind_lsda: true,
                icf: true,
                vfe: true,
                strip_local_syms: false,
                inline_attr_tier: 3,
                inline_attr_tiny_only: false,
                inline_user_combinator: false,
                inline_auto_mode: 2,
                inline_core_small: true,
                inline_max_depth: 4,
                inline_user_max_caller: 3072,
                inline_generic_max_caller: 3072,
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
    /// The native libraries the user crate's `extern` blocks name (`#[link(name = "..")]`), in order, once each.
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
        kind::ITEM if matches!(cx.w.kind(key.def), dk::CONST | dk::ASSOC_CONST | dk::STATIC) => class::CONST,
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
        kind::CLOSURE | kind::CORO | kind::CORO_MOVE => match cx.sess.closures.get(&key.def) {
            Some(&(owner, _)) => owner,
            None => return false,
        },
        _ => return false,
    };
    cx.in_user_crates(def)
}

pub fn lower_all<'a>(
    env: Env<'a>,
    sess: Session<'a>,
    prov: Provider<'a>,
    mut m: ModuleBuf,
    opts: &Opts,
) -> R<(ModuleBuf, Stats)> {
    let t_h = Instant::now();
    let span = concorde_cpu::trace::span("lower: start (layout tables, main, entry)");
    let env_prior = env.prior;
    let crate::Ahead { shard_modules, scratch } = env.ahead.unwrap_or_default();
    let hcx = match env.adts {
        Some(t) => HeaderCx::with_adts(env.dump, env.sworld, env.tcx, t),
        None => HeaderCx::with_tcx(env.dump, env.sworld, env.tcx),
    };
    let hcx_ms = t_h.elapsed().as_secs_f64() * 1e3;
    let is_pm_host = !opts.keep && env.user_file.contains("concorde-pm-");
    let mut cx = Cx {
        user_krate: env.user_krate,
        libs: env.libs,
        user_file: env.user_file,
        panic_abort: env.panic_abort,
        user_ovf: env.overflow_checks,
        is_pm_host,
        opt_mode: opts.opt_mode,
        ceval: scratch.unwrap_or_default(),
        static_vals: Some(Default::default()),
        ..Cx::new(env.facts, env.sworld, sess, prov, hcx)
    };
    let tsp = concorde_cpu::trace::span("lower start: reveal field opaques");
    cx.reveal_field_opaques()?;
    drop(tsp);
    let tsp = concorde_cpu::trace::span("lower start: fix discriminants");
    cx.fix_discriminants()?;
    drop(tsp);
    let mut st = Stats::default();
    let tsp = concorde_cpu::trace::span("lower start: scan defs, main, handler");
    let t0 = Instant::now();
    // Single pass over `w.defs` collecting user/lib `#[link]` foreign mods, user `#[panic_handler]`, export candidates
    // (`#[no_mangle]`/`#[export_name]`), and `#[thread_local]` statics — parallelized across `ShardWorkers` for large
    // worlds while preserving exact ascending `d` order.
    let (mut foreign_mods, mut export_cands, mut tls_defs) = (vec![], vec![], vec![]);
    let mut user_ph = None;
    let n_defs = cx.w.defs.len();
    let scan_range = |cx: &Cx<'_>, lo: usize, hi: usize| {
        let (mut fm, mut ec, mut td) = (vec![], vec![], vec![]);
        let mut ph = None;
        for d in lo as u32..hi as u32 {
            let kd = cx.w.kind(d);
            if kd == dk::STATIC && cx.item_attr(d, "thread_local") {
                td.push(d);
            }
            if !cx.in_user_crates(d) {
                continue;
            }
            match kd {
                dk::FOREIGN_MOD => fm.push(d),
                dk::FN => {
                    if ph.is_none() && cx.has_attr(d, "panic_handler") {
                        ph = Some(d);
                    }
                    if !cx.is_foreign(d)
                        && (cx.item_attr(d, "no_mangle")
                            || cx.item_attr(d, "export_name")
                            || cx.item_attr(d, "unsafe"))
                    {
                        ec.push(d);
                    }
                }
                dk::ASSOC_FN | dk::STATIC
                    if !cx.is_foreign(d)
                        && (cx.item_attr(d, "no_mangle")
                            || cx.item_attr(d, "export_name")
                            || cx.item_attr(d, "unsafe")) =>
                {
                    ec.push(d);
                }
                _ => {}
            }
        }
        (fm, ec, td, ph)
    };
    if opts.shards > 1 && n_defs >= 8192 {
        struct ScanCx<'a, 'b>(&'b Cx<'a>);
        // SAFETY: `scan_range` only reads immutable world/facts/provider tables and atomic `Shared::attr_bits`.
        unsafe impl Sync for ScanCx<'_, '_> {}
        let scx = ScanCx(&cx);
        let scx_ref = &scx;
        let n = opts.shards.clamp(2, 16);
        let chunk = n_defs.div_ceil(n);
        let parts: std::sync::Mutex<Vec<Option<(Vec<u32>, Vec<u32>, Vec<u32>, Option<u32>)>>> =
            std::sync::Mutex::new((0..n).map(|_| None).collect());
        let run_part = |scx: &ScanCx<'_, '_>, idx: usize| {
            let lo = (idx * chunk).min(n_defs);
            let hi = ((idx + 1) * chunk).min(n_defs);
            let res = scan_range(scx.0, lo, hi);
            parts.lock().unwrap_or_else(|e| e.into_inner())[idx] = Some(res);
        };
        crate::shards::run_workers(n - 1, &|tid| run_part(scx_ref, tid + 1), || run_part(scx_ref, 0));
        for part in parts.into_inner().unwrap_or_else(|e| e.into_inner()).into_iter().flatten() {
            foreign_mods.extend(part.0);
            export_cands.extend(part.1);
            tls_defs.extend(part.2);
            if user_ph.is_none() {
                user_ph = part.3;
            }
        }
    } else {
        (foreign_mods, export_cands, tls_defs, user_ph) = scan_range(&cx, 0, n_defs);
    }
    st.link_libs = cx.link_libs_of(&foreign_mods);
    let main = rustc_main(&cx)
        .or_else(|| user_fn(&cx, "main"))
        .or_else(|| imported_main(&cx))
        .ok_or("no `main` function in the user crate")?;
    // The `#[panic_handler]` of the user crate or one of its libraries, else std's (`std::panicking::panic_handler`,
    // when std is linked).
    let ph = user_ph.or_else(|| {
        cx.f.paths
            .find("std::panicking::panic_handler")
            .find(|&d| cx.w.kind(d) == dk::FN && cx.has_attr(d, "panic_handler"))
    });
    // `panic_impl` (the `extern "Rust"` end of `core::panicking::panic_fmt`) is a call of the program's handler.
    cx.panic_handler = ph;
    cx.init_exports(&export_cands);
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
    // callbacks (e.g. `blake3_neon.c` -> `_blake3_compress_in_place_portable`) stay live and appear in
    // `LC_DYLD_EXPORTS_TRIE`.
    let w = cx.w;
    let mut exported_fns: Vec<(String, u32)> = cx
        .exports()
        .iter()
        .filter(|&(sym, &d)| {
            matches!(w.kind(d), dk::FN | dk::ASSOC_FN)
                && w.gen_total[d as usize] == 0
                && d != main
                && ph != Some(d)
                && sym != "main"
                && sym != "rust_eh_personality"
        })
        .map(|(sym, &d)| (sym.clone(), d))
        .collect();
    exported_fns.sort_unstable_by(|a, b| a.0.cmp(&b.0));
    for (sym, d) in exported_fns {
        let fid = cx.func_id(&mut m, Key::item(d, vec![]));
        m.add_export(&format!("_{sym}"), fid);
    }
    drop(tsp);
    let tsp = concorde_cpu::trace::span("lower start: thread locals");
    // Thread-locals, with their initial bytes, before anything addresses them.
    for (d, e) in cx.thread_locals_parallel(&mut m, env.dump, &tls_defs, opts.shards) {
        st.tls_zeroed.push(format!("{}: {e}", cx.path(d)));
    }
    drop(tsp);
    let tsp = concorde_cpu::trace::span("lower start: lang_start");
    let entry = match cx.lang_start_for(main) {
        Some(start) => {
            let f = m.declare_func();
            Fx::with_far_retry(&mut cx, &mut m, |cx, m| Fx::build_start(cx, m, f, main, start))?;
            f
        }
        None => cx.func_id(&mut m, Key::item(main, vec![])),
    };
    m.entry_func = entry.0;
    drop(tsp);
    drop(span);
    let (shard_names, inits, namer, kept) = match env.ctx {
        // Every function lowered once, by the shards, without rounds (`shards::run`); on a prior lowering, the roots it
        // has not lowered.
        Some(ctx) if opts.shards > 1 => {
            let (roots, prior_roots) = crate::prior::own_roots(&cx, &opts.roots);
            let o = Opts { roots, import_check: opts.import_check, ..*opts };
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
    if !inits.is_empty() {
        // Only the statics `main` reaches are initialized before it; the others are read only by code it can't reach.
        let wrapper = m.declare_func();
        Fx::with_far_retry(&mut cx, &mut m, |cx, m| Fx::build_entry(cx, m, wrapper, entry, &inits))?;
        m.entry_func = wrapper.0;
    }
    st.bodies = cx.sess.typed.len();
    let mut is_root = vec![false; m.n_funcs];
    for &f in &st.root_fids {
        if let Some(r) = is_root.get_mut(f as usize) {
            *r = true;
        }
    }
    st.roots_stubbed = st.stubs.iter().filter(|s| is_root.get(s.fid as usize) == Some(&true)).count();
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
    for (f, w, u) in shard_names {
        what[f as usize] = w;
        user[f as usize] = u;
    }
    st.what = what;
    st.user = user;
    drop(span);
    symbols(&mut cx, &mut m, namer, entry, taken.map(|t| t.names), opts.keep);
    st.stages.push(("  of which: function records, symbols", tn.elapsed().as_secs_f64() * 1e3));
    // What a later lowering of the same world takes: the kept parts, the main context's interner, the counts.
    if let Some(k) = kept.filter(|_| opts.keep) {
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
        st.prior = Some(Box::new(crate::prior::Prior::of(k, tcx, &st, m.n_funcs, settings)));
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
    let mut dr = Drain { qi: 0, statics_done: 0, phase_a: true, stencils: StencilCheck::new() };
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
            cx.sess.closures.get(&key.def).map_or(u32::MAX, |&(owner, _)| owner)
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
        assert_eq!((o1.inline_attr_tier, o1.inline_attr_tiny_only, o1.inline_auto_mode), (2, false, 2));

        let o2 = OptPolicy::for_mode(opt_mode::O2, false);
        let o3 = OptPolicy::for_mode(opt_mode::O3, false);
        let o4 = OptPolicy::for_mode(opt_mode::INTENSE_MIN, false);
        assert_eq!(o2, o3);
        assert_eq!(o3, o4, "-O4+ maps cleanly to O3 release policy until post-release intense passes");
        assert_eq!((o3.inline_attr_tier, o3.inline_auto_mode, o3.inline_max_depth), (3, 2, 4));

        let os = OptPolicy::for_mode(opt_mode::OS, false);
        let oz = OptPolicy::for_mode(opt_mode::OZ, false);
        assert_eq!(os, oz);
        assert!(os.inline_attr_tiny_only && os.icf && os.nounwind_lsda);

        let pm = OptPolicy::for_mode(opt_mode::FAST, true);
        assert!(pm.peephole && pm.peephole_unlimited && pm.strip_local_syms && pm.inline_attr_tier == 3);
    }
}
