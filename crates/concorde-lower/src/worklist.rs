//! The worklist driver (mono collection). Phase A lowers what the user's `main` (and `#[panic_handler]`) reach,
//! transitively, including the initializers of the statics they use; those statics are the ones initialized before
//! `main`. Phase B adds every other root (every non-generic fn, const and static of the program's crates, from the
//! driver) and keeps going until no new instance appears, so the generic instances all those bodies need are lowered
//! too.
//!
//! A function that fails to lower (an error or a panic of the lowerer) becomes a trap stub: its partial ops are rolled
//! back and replaced by `Prologue; Trap`, so it aborts if it is ever called. Every stub is recorded with its reason and
//! whether phase A reached it. A failure in the user crate is an error unless `Opts::keep_going` is set.

use crate::R;
use crate::cx::Cx;
use crate::fx::Fx;
use crate::inst::{Env, Key, kind};
use concorde_check::session::{Provider, Session};
use concorde_codegen::builder::FuncBuilder;
use concorde_codegen::cpu::StencilCheck;
use concorde_codegen::ir::{FuncId, ModuleBuf};
use concorde_layout::{HeaderCx, LayoutCx};
use concorde_resolve::consts::dk;
use concorde_ty::dump::DefPaths;
use concorde_ty::solve_cpu::tcx::FxMap;
use std::collections::HashMap;
use std::time::Instant;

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

/// What a function is, enough to name it (`What::name`): its instance kind and def, and a closure's owner. Functions are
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
            kind::DROP => format!("drop glue #{}", self.def),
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
    /// Functions and ops the flat path lowered (`flat`; kept and left-out copies both), and its mode.
    pub flat: (usize, usize, &'static str),
    /// Thread-local statics whose initializer could not be evaluated (each thread starts with zeros): why.
    pub tls_zeroed: Vec<String>,
    /// The native libraries the user crate's `extern` blocks name (`#[link(name = "..")]`), in order, once each.
    pub link_libs: Vec<String>,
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
    /// Lowered by the flat path (`flat`): `ops` and `blocks` are in the shard's flat output.
    pub flat: bool,
}

/// The fn `name` declared at the user crate's root (rustc's entry point is the root module's `main`, not one of a
/// nested module or an impl that happens to come first).
fn user_fn(cx: &Cx, name: &str) -> Option<u32> {
    let at_root = |d: u32| {
        let p = cx.w.parent(d);
        cx.w.kind(p) == dk::MOD && cx.w.parent(p) == u32::MAX
    };
    (0..cx.w.defs.len() as u32).find(|&d| {
        cx.w.kind(d) == dk::FN
            && cx.f.krate.get(d as usize) == Some(&cx.user_krate)
            && cx.name_of(d) == name
            && at_root(d)
    })
}

/// The user crate's fn with a live `#[rustc_main]`, rustc's entry point before any `main` (`rustc_passes::entry`): the
/// test harness's (`concorde_expand`'s `expand_test_harness`, which also removes the crate's own under `--test`).
fn rustc_main(cx: &Cx) -> Option<u32> {
    let a = &cx.prov.ex.arena;
    (0..cx.w.defs.len() as u32).find(|&d| {
        cx.w.kind(d) == dk::FN && cx.f.krate.get(d as usize) == Some(&cx.user_krate) && {
            let node = cx.w.defs[d as usize].node;
            let tl = cx.prov.refs.corpus.parsed.ast.tok_lo.as_slice()[node as usize];
            cx.prov.src.fn_by_tok.get(&tl).is_some_and(|&f| {
                a.children(f as usize).any(|c| {
                    a.kind(c) == concorde_syntax::ast::ATTR
                        && cx.f.syms.get(a.payload[c] as usize).is_some_and(|s| s == "rustc_main")
                        && !cx.prov.ex.is_dead(c)
                })
            })
        }
    })
}

/// The fn a `use` at the user crate's root brings in as `main` (`use foo::bar as main;`): a path from the crate root
/// (`crate::`, `self::` or, at the root, none), found by its def path. Globs and re-exports are not followed.
fn imported_main(cx: &Cx) -> Option<u32> {
    use concorde_syntax::ast as k;
    let user = |d: u32| cx.f.krate.get(d as usize) == Some(&cx.user_krate);
    let root =
        (0..cx.w.defs.len() as u32).find(|&d| cx.w.kind(d) == dk::MOD && cx.w.parent(d) == u32::MAX && user(d))?;
    let krate = cx.path(root);
    let ast = &cx.prov.refs.corpus.parsed.ast;
    let (head, size, payload) = (ast.head.as_slice(), ast.size.as_slice(), ast.payload.as_slice());
    let kind = |i: usize| k::kind_of(head[i]);
    let children = |i: usize| {
        let mut out = vec![];
        let mut c = i + 1;
        while c < i + size[i] as usize && c < ast.n_nodes {
            out.push(c);
            c += size[c].max(1) as usize;
        }
        out
    };
    let sym = |s: u32| cx.f.syms.get(s as usize).cloned().unwrap_or_default();
    let node = cx.w.defs[root as usize].node as usize;
    if node >= ast.n_nodes {
        return None;
    }
    // Use trees, depth first with their prefixes: `(path, name)` of every leaf.
    let mut leaves: Vec<(Vec<String>, String)> = vec![];
    let mut stack: Vec<(usize, Vec<String>)> = vec![];
    for u in children(node).into_iter().filter(|&c| kind(c) == k::USE) {
        stack.extend(children(u).into_iter().filter(|&c| kind(c) == k::USE_TREE).map(|t| (t, vec![])));
    }
    while let Some((t, mut prefix)) = stack.pop() {
        let flags = head[t] >> 16;
        let kids = children(t);
        prefix.extend(kids.iter().filter(|&&c| kind(c) == k::PATH_SEG).map(|&c| sym(payload[c])));
        if flags & k::F_GROUP != 0 {
            stack.extend(kids.into_iter().filter(|&c| kind(c) == k::USE_TREE).map(|c| (c, prefix.clone())));
        } else if flags & k::F_GLOB == 0 && !prefix.is_empty() {
            let name =
                if payload[t] != u32::MAX { sym(payload[t]) } else { prefix.last().cloned().unwrap_or_default() };
            leaves.push((prefix, name));
        }
    }
    // A path may also start at one of the crate's libraries (`pub use lib::f as main;`): by its extern name.
    let specs = &cx.prov.refs.corpus.specs;
    let deps = specs.get(cx.user_krate as usize).map_or(&[][..], |s| &s.deps[..]);
    leaves.into_iter().filter(|l| l.1 == "main").find_map(|(path, _)| {
        let segs: Vec<&str> = path.iter().map(String::as_str).skip_while(|s| matches!(*s, "crate" | "self")).collect();
        let mut fulls = vec![format!("{krate}::{}", segs.join("::"))];
        if let Some((_, lib)) = deps.iter().find(|d| Some(&d.0.as_str()) == segs.first())
            && let Some(s) = specs.get(*lib)
        {
            fulls.push(format!("{}::{}", s.name, segs[1..].join("::")));
        }
        fulls.iter().find_map(|full| cx.f.paths.find(full).find(|&d| cx.w.kind(d) == dk::FN && cx.in_user_crates(d)))
    })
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

/// `Prologue; Trap` (plus the empty trailing block every function ends with). With `CONCORDE_STUB_TRACE=1` (a debugging
/// aid, off by default) the stub first writes `concorde stub: <name>` to stderr.
fn stub(cx: &mut Cx, m: &mut ModuleBuf, fid: FuncId, name: &str) {
    static TRACE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let trace = *TRACE.get_or_init(|| std::env::var_os("CONCORDE_STUB_TRACE").is_some_and(|v| v == "1"));
    let msg = format!("concorde stub: {name}\n");
    let off = if trace { Some(cx.rodata(m, msg.as_bytes())) } else { None };
    let imp = if trace { Some(m.import("_write")) } else { None };
    let mut b = FuncBuilder::new(m, fid, 0);
    if let (Some(off), Some(imp)) = (off, imp) {
        use concorde_codegen::opcodes::*;
        let fd = b.konst_new(TY_I64, 2);
        let p = b.slot(TY_PTR);
        b.global_addr(p, true, off);
        let n = b.konst_new(TY_I64, msg.len() as u64);
        b.op(OP_ARG, TY_I64, 0, 0, fd, 0);
        b.op(OP_ARG, TY_PTR, 1, 0, p, 0);
        b.op(OP_ARG, TY_I64, 2, 0, n, 0);
        b.op(OP_CALLEXT, TY_I64, 0, 0, imp.0, 0);
    }
    b.trap();
    b.block();
    b.finish();
}

pub(crate) struct Drain {
    /// The slowest function lowered so far (ms, name), with `CONCORDE_LOWER_TRACE` set.
    pub slow: (f64, String),
    pub qi: usize,
    pub statics_done: usize,
    pub phase_a: bool,
    pub stencils: StencilCheck,
    /// The flat path of a shard of the rounds (`flat`), when `CONCORDE_FLAT` asks for it.
    pub flat: Option<Box<crate::flat::Shard>>,
}

impl Drain {
    /// Lowers queued instances (and the initializers of newly referenced statics) until the queue is empty.
    pub(crate) fn run(&mut self, cx: &mut Cx<'_>, m: &mut ModuleBuf, opts: &Opts, st: &mut Stats) -> R<()> {
        loop {
            while self.qi < cx.queue.len() {
                let key = cx.queue[self.qi].clone();
                self.qi += 1;
                let fid = cx.fids[&key];
                cx.cur_fn = fid.0;
                let saved = (m.n_ops, m.n_blocks, m.bound_words);
                let log_at = |cx: &Cx| cx.refs.as_ref().map_or(0, |r| r.log.len() as u32);
                let log0 = log_at(cx);
                let data0 = m.data.len();
                if let Some(fl) = self.flat.as_mut().filter(|f| f.mode.emits())
                    && let Some(i) = fl.try_build(cx, m, &key, fid.0)
                {
                    let c = class_of(cx, &key);
                    st.ok[c] += 1;
                    let (ops, blocks) = ((i, i), (0, 0));
                    let log = (log0, log_at(cx));
                    st.spans.push(Span { fid: fid.0, ops, blocks, class: c as u8, stubbed: false, log, flat: true });
                    continue;
                }
                let t_fn = Instant::now();
                let psp = crate::prof::span(crate::prof::sp::FN);
                let r =
                    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| Fx::lower_key(cx, m, key.clone(), fid)));
                drop(psp);
                let fn_ms = t_fn.elapsed().as_secs_f64() * 1e3;
                if fn_ms > self.slow.0 && trace_on() {
                    self.slow = (fn_ms, describe(cx, &key));
                }
                let psp = crate::prof::span(crate::prof::sp::STENCIL);
                let err = match r {
                    Ok(Ok(())) => self.stencils.first_missing(&m.ops()[saved.0..]).map(|i| {
                        let op = m.ops()[saved.0 + i];
                        format!("no stencil for op code {} type {} variant {}", op.code, op.ty, op.flags & 7)
                    }),
                    Ok(Err(e)) => Some(e),
                    Err(p) => {
                        let msg = p
                            .downcast_ref::<String>()
                            .cloned()
                            .or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string()));
                        Some(format!("lowerer panicked: {}", msg.unwrap_or_default()))
                    }
                };
                drop(psp);
                let c = class_of(cx, &key);
                let log = (log0, log_at(cx));
                let span = |m: &ModuleBuf, stubbed| Span {
                    fid: fid.0,
                    ops: (saved.0 as u32, m.n_ops as u32),
                    blocks: (saved.1 as u32, m.n_blocks as u32),
                    class: c as u8,
                    stubbed,
                    log,
                    flat: false,
                };
                let Some(e) = err else {
                    if let Some(fl) = self.flat.as_mut().filter(|f| f.mode == crate::flat::Mode::Check) {
                        fl.check(cx, m, &key, saved.0, saved.1, saved.2, data0, (fn_ms * 1e6) as u64);
                    }
                    st.ok[c] += 1;
                    st.spans.push(span(m, false));
                    continue;
                };
                let user = is_user(cx, &key);
                if user && !opts.keep_going {
                    return Err(format!("lowering {}: {e}", describe(cx, &key)));
                }
                (m.n_ops, m.n_blocks, m.bound_words) = saved;
                let name = describe(cx, &key);
                stub(cx, m, fid, &name);
                st.spans.push(span(m, true));
                st.stubbed[c] += 1;
                st.stubs.push(Stub {
                    class: c,
                    reason: e,
                    reachable: self.phase_a,
                    user,
                    name: describe(cx, &key),
                    fid: fid.0,
                });
            }
            if self.statics_done == cx.static_list.len() {
                return Ok(());
            }
            for i in self.statics_done..cx.static_list.len() {
                let def = cx.static_list[i].0;
                cx.func_id(m, Key::item(def, vec![]));
            }
            self.statics_done = cx.static_list.len();
        }
    }
}

/// `CONCORDE_LOWER_TRACE` is set.
pub(crate) fn trace_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("CONCORDE_LOWER_TRACE").is_some())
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
    let hcx = match env.adts {
        Some(t) => HeaderCx::with_adts(env.dump, env.sworld, env.tcx, t),
        None => HeaderCx::with_tcx(env.dump, env.sworld, env.tcx),
    };
    let hcx_ms = t_h.elapsed().as_secs_f64() * 1e3;
    let mut cx = Cx {
        f: env.facts,
        w: env.sworld,
        sess,
        prov,
        lc: LayoutCx::new(hcx),
        tls: FxMap::default(),
        nd: FxMap::default(),
        nad: FxMap::default(),
        fids: FxMap::default(),
        queue: vec![],
        strs: HashMap::new(),
        vtables: FxMap::default(),
        statics: FxMap::default(),
        static_list: vec![],
        user_krate: env.user_krate,
        libs: env.libs,
        small_reserve: 0,
        coro: Default::default(),
        mangle: Default::default(),
        user_file: env.user_file,
        panic_abort: env.panic_abort,
        user_ovf: env.overflow_checks,
        ovf: true,
        exported: None,
        panic_handler: None,
        tc: FxMap::default(),
        impl_trait: FxMap::default(),
        eii: None,
        locs: HashMap::new(),
        line_starts: FxMap::default(),
        const_vals: HashMap::new(),
        const_active: vec![],
        evald: FxMap::default(),
        shapes_seen: Default::default(),
        bodies: 0,
        check_ms: 0.0,
        global_alloc: None,
        zeroed_def: None,
        colour_retry: false,
        far_peak: 0,
        nounwind: FxMap::default(),
        owners: None,
        ext_funcs: vec![],
        deferred: None,
        refs: None,
        ceval: Default::default(),
        items: vec![],
        cur_fn: u32::MAX,
        static_refs: vec![],
        static_vals: std::env::var_os("CONCORDE_STATIC_DATA").is_none_or(|v| v != "0").then(FxMap::default),
    };
    let tsp = concorde_cpu::trace::span("lower start: reveal field opaques");
    cx.reveal_field_opaques()?;
    drop(tsp);
    let tsp = concorde_cpu::trace::span("lower start: fix discriminants");
    cx.fix_discriminants()?;
    drop(tsp);
    let mut st = Stats::default();
    let tsp = concorde_cpu::trace::span("lower start: link libs");
    st.link_libs = cx.link_libs();
    drop(tsp);
    let tsp = concorde_cpu::trace::span("lower start: main, handler");
    let t0 = Instant::now();
    let main = rustc_main(&cx)
        .or_else(|| user_fn(&cx, "main"))
        .or_else(|| imported_main(&cx))
        .ok_or("no `main` function in the user crate")?;
    // The `#[panic_handler]` of the user crate or one of its libraries, else std's (`std::panicking::panic_handler`,
    // when std is linked).
    let ph = (0..cx.w.defs.len() as u32)
        .find(|&d| cx.w.kind(d) == dk::FN && cx.in_user_crates(d) && cx.has_attr(d, "panic_handler"))
        .or_else(|| {
            cx.f.paths
                .find("std::panicking::panic_handler")
                .find(|&d| cx.w.kind(d) == dk::FN && cx.has_attr(d, "panic_handler"))
        });
    // `panic_impl` (the `extern "Rust"` end of `core::panicking::panic_fmt`) is a call of the program's handler.
    if let Some(p) = ph {
        cx.panic_handler = Some(p);
        cx.func_id(&mut m, Key::item(p, vec![]));
    }
    // A program that links std unwinds (`unwind.rs`): std's `rust_eh_personality` is the personality of its landing
    // pads.
    if let Some(p) = cx.f.def("std::sys::personality::gcc::rust_eh_personality") {
        let f = cx.func_id(&mut m, Key::item(p, vec![]));
        m.set_personality(f);
    }
    drop(tsp);
    let tsp = concorde_cpu::trace::span("lower start: thread locals");
    // Thread-locals, with their initial bytes, before anything addresses them.
    for (d, e) in cx.thread_locals(&mut m) {
        st.tls_zeroed.push(format!("{}: {e}", cx.path(d)));
    }
    drop(tsp);
    let tsp = concorde_cpu::trace::span("lower start: lang_start");
    let entry = match cx.lang_start_for(main) {
        Some(start) => {
            let f = m.declare_func();
            Fx::build_start(&mut cx, &mut m, f, main, start)?;
            f
        }
        None => cx.func_id(&mut m, Key::item(main, vec![])),
    };
    m.entry_func = entry.0;
    drop(tsp);
    drop(span);
    let (shard_names, inits, namer) = match env.ctx {
        // Every function lowered once, by the shards, without rounds (`shards::run`).
        Some(ctx) if opts.shards > 1 => {
            let lw = crate::shards::run(&mut cx, &mut m, env.dump, ctx, opts, &mut st)?;
            let mut inits = vec![];
            for (f, off, def) in lw.inits {
                inits.push((f, off, cx.static_ty(def)?));
            }
            st.stages.insert(0, ("  of which: layout tables (ADT table)", hcx_ms));
            (lw.names, inits, Some(lw.namer))
        }
        _ => {
            let mut dr = Drain {
                slow: Default::default(),
                qi: 0,
                statics_done: 0,
                phase_a: true,
                stencils: StencilCheck::new(),
                flat: None,
            };
            dr.run(&mut cx, &mut m, opts, &mut st)?;
            let t_a = t0.elapsed().as_secs_f64() * 1e3;
            st.reach_funcs = cx.queue.len();
            st.reach_statics = cx.static_list.len();
            dr.phase_a = false;
            for &d in &opts.roots {
                let f = cx.func_id(&mut m, Key::item(d, vec![]));
                st.root_fids.push(f.0);
            }
            dr.run(&mut cx, &mut m, opts, &mut st)?;
            st.all_statics = cx.static_list.len();
            st.reachable = (0..m.n_funcs).map(|f| f < st.reach_funcs).collect();
            let total = t0.elapsed().as_secs_f64() * 1e3;
            st.stages = vec![
                ("  of which: layout tables (ADT table)", hcx_ms),
                ("  of which: phase A (what main reaches)", t_a),
                ("  of which: phase B (everything else)", total - t_a),
            ];
            let mut inits = vec![];
            let reached: Vec<u32> = cx.static_list[..st.reach_statics].iter().map(|s| s.0).collect();
            let mut deps: FxMap<u32, Vec<u32>> = FxMap::default();
            for &(f, d) in &cx.static_refs {
                deps.entry(f).or_default().push(d);
            }
            let fids: Vec<u32> = reached.iter().map(|&d| cx.func_id(&mut m, Key::item(d, vec![])).0).collect();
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
            (vec![], inits, None)
        }
    };
    let span = concorde_cpu::trace::span("lower: entry, names");
    if !inits.is_empty() {
        // Only the statics `main` reaches are initialized before it; the others are read only by code it can't reach.
        let wrapper = m.declare_func();
        Fx::with_far_retry(&mut cx, &mut m, |cx, m| Fx::build_entry(cx, m, wrapper, entry, &inits))?;
        m.entry_func = wrapper.0;
    }
    if let Some(byte) = crate::item::poison_byte() {
        let (entry, w) = (FuncId(m.entry_func), m.declare_func());
        crate::item::build_poison(&mut m, w, entry, byte);
        m.entry_func = w.0;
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
    symbols(&mut cx, &mut m, namer, entry);
    let paths = &cx.f.paths;
    // Development aid: what `main` reaches and the statics initialized before it, by name (to compare phase A with the
    // replay of sharded lowering, `refs.rs`).
    if let Ok(path) = std::env::var("CONCORDE_LOWER_REACH") {
        let mut out = String::new();
        for (f, _, _) in &inits {
            out.push_str(&format!("static init {}\n", st.name(f.0 as usize, paths)));
        }
        let mut reached: Vec<String> =
            (0..st.what.len()).filter(|&f| st.reachable.get(f) == Some(&true)).map(|f| st.name(f, paths)).collect();
        reached.sort_unstable();
        for r in reached {
            out.push_str(&format!("reached {r}\n"));
        }
        let _ = std::fs::write(path, out);
    }
    // Development aid: every function of the module in id order (name, ops, hashes of its ops' shape and of the ops
    // themselves) and the images, to find what differs between two builds that should give the same bytes.
    if let Ok(path) = std::env::var("CONCORDE_LOWER_FUNCS") {
        let _ = std::fs::write(path, funcs_listing(&m, &st, paths));
    }
    st.stages.push(("  of which: function records, symbols", tn.elapsed().as_secs_f64() * 1e3));
    // The driver exits right after code generation: freeing the typed bodies and layout caches here would cost tens
    // of ms (39 ms measured for a std hello world) for nothing.
    std::mem::forget(cx);
    Ok((m, st))
}

/// The symbols of the functions the executable keeps (`mangle.rs`; `ModuleBuf::names`), each made by the context that
/// lowered it (the shards' by `namer`), and what the executable keeps (`ModuleBuf::strip_plan`, worked out here for
/// that). The C `main` (`entry`, rustc's `main`, which calls `lang_start`) is `_main`.
fn symbols(cx: &mut Cx, m: &mut ModuleBuf, namer: Option<crate::shards::Namer>, entry: FuncId) {
    let span = concorde_cpu::trace::span("lower: what the executable keeps");
    let plan = concorde_codegen::strip::Funcs::reachable(m);
    drop(span);
    // `CONCORDE_SYMBOLS=0`: no symbol table.
    if std::env::var_os("CONCORDE_SYMBOLS").is_some_and(|v| v == "0") {
        m.strip_plan = Some(Box::new(plan));
        return;
    }
    let mut kept = vec![false; m.n_funcs];
    for (k, &r) in kept.iter_mut().zip(&plan.of_id) {
        *k = r != u32::MAX && plan.live[r as usize];
    }
    let mut names: Vec<Box<str>> = vec![Box::default(); m.n_funcs];
    let mine: Vec<(Key, u32)> =
        cx.fids.iter().filter(|(_, f)| kept[f.0 as usize]).map(|(k, f)| (k.clone(), f.0)).collect();
    // This context's functions (the base's: few), then the shards'.
    for (k, f) in mine {
        names[f as usize] = cx.symbol(&k);
    }
    if let Some(n) = namer {
        n.name(cx, &kept, &mut names);
    }
    // The functions lowering made around the program's `main`.
    if let Some(n) = names.get_mut(entry.0 as usize) {
        *n = "_main".into();
    }
    if m.entry_func != entry.0
        && let Some(n) = names.get_mut(m.entry_func as usize)
    {
        *n = "__concorde_entry".into();
    }
    m.names = names;
    m.strip_plan = Some(Box::new(plan));
}

/// `CONCORDE_LOWER_FUNCS`: one line per function (id, name, op count, hash of the ops' codes, types and flags, hash of
/// the whole ops), then the sizes and hashes of the images.
fn funcs_listing(m: &ModuleBuf, st: &Stats, paths: &DefPaths) -> String {
    use std::hash::{DefaultHasher, Hash, Hasher};
    let ffo = &m.func_first_op.as_slice()[..m.n_funcs];
    let mut starts: Vec<u32> = ffo.to_vec();
    starts.sort_unstable();
    let ops = &m.ops.as_slice()[..m.n_ops];
    let mut out = String::new();
    for (f, &lo) in ffo.iter().enumerate() {
        let hi = starts.get(starts.partition_point(|&s| s <= lo)).map_or(m.n_ops, |&s| s as usize);
        let (mut shape, mut all) = (DefaultHasher::new(), DefaultHasher::new());
        for o in &ops[(lo as usize).min(hi)..hi] {
            (o.code, o.ty, o.flags).hash(&mut shape);
            (o.code, o.ty, o.flags, o.d, o.a, o.b).hash(&mut all);
        }
        let name = st.name(f, paths);
        let n = hi.saturating_sub(lo as usize);
        out.push_str(&format!("{f}\t{name}\t{n}\t{:016x}\t{:016x}\n", shape.finish(), all.finish()));
    }
    let h = |b: &[u8]| {
        let mut x = DefaultHasher::new();
        b.hash(&mut x);
        x.finish()
    };
    out.push_str(&format!(
        "rodata {} {:016x} data {} {:016x} tdata {} {:016x} imports {} relocs {} tlvs {}\n",
        m.rodata.len(),
        h(&m.rodata),
        m.data.len(),
        h(&m.data),
        m.tdata.len(),
        h(&m.tdata),
        m.imports.len(),
        m.relocs.len(),
        m.tlvs.len()
    ));
    out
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
    What { kind: key.kind, def: key.def, owner }
}

pub(crate) fn describe(cx: &Cx, key: &Key) -> String {
    what_of(cx, key).name(&cx.f.paths)
}
