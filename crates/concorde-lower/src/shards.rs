//! Phase B on several threads. The roots are cut into `Opts::shards` contiguous ranges of about equal size (typed body
//! nodes). Each shard gets its own lowering state, copied (in its thread) from the end of phase A (instance table and
//! worklist, statics, vtables, interned strings, the interner, the ADT table) with fresh layout caches, and its own copy
//! of the module; it lowers its roots and every instance they need, then hands its module to `merge`. `Opts::threads`
//! threads take shards as they go. The shard count is fixed, not the thread count, and each shard is sequential, so the
//! merged module is the same on every run.
//!
//! What shards share is read-only during phase B: facts, solver world, dump, expander arena, typed bodies. An instance
//! two shards both need (a generic instance, or a fn both call) is lowered by both, and the merge keeps the first
//! shard's copy (by canonical key, `canon.rs`); a static both reference exists once.

use crate::R;
use crate::canon::{Prefix, canon_key};
use crate::cx::Cx;
use crate::inst::Key;
use crate::merge::{self, Appendix, Base, FnRec};
use crate::worklist::{Drain, Opts, Stats, Stub, describe, is_user};
use concorde_check::facts::Facts;
use concorde_check::session::{Provider, Session};
use concorde_codegen::cpu::StencilCheck;
use concorde_codegen::ir::{Caps, FuncId, ModuleBuf};
use concorde_layout::{AdtTable, HeaderCx, LayoutCx};
use concorde_ty::dump::Dump;
use concorde_ty::solve_cpu::tcx::FxMap;
use concorde_ty::solve_cpu::{Tcx, World};
use std::collections::HashMap;

/// The end state of phase A, which every shard copies (in its own thread).
struct Phase<'a> {
    tcx: &'a Tcx,
    table: &'a AdtTable,
    fids: &'a FxMap<Key, FuncId>,
    queue: &'a [Key],
    strs: &'a HashMap<Vec<u8>, u32>,
    vtables: &'a FxMap<(u32, u32), u32>,
    statics: &'a FxMap<u32, u32>,
    static_list: &'a [(u32, u32, u32)],
    user_krate: u32,
    user_file: &'a str,
    panic_handler: Option<u32>,
    locs: &'a HashMap<(String, u32, u32), u32>,
}

/// Everything one shard starts from.
struct Job<'a> {
    f: &'a Facts,
    w: &'a World,
    dump: &'a Dump<'a>,
    sess: Session<'a>,
    prov: Provider<'a>,
    phase: &'a Phase<'a>,
    roots: Vec<u32>,
    m: ModuleBuf,
}

// SAFETY: a job moves to one shard thread and is used only there. What it shares with the other shards (facts, solver
// world, dump and the GPU buffers it views, expander arena, typed bodies behind `Arc`, the phase-A state it copies) is
// only read during phase B; its module is its own (Metal buffer retain counts are atomic).
unsafe impl Send for Job<'_> {}

struct Out {
    app: Appendix,
    st: Stats,
    /// Names and user flags of the shard's new functions, by shard function id.
    names: Vec<(u32, String, bool)>,
}

// SAFETY: as for `Job`: the module and everything else in it belong to this shard alone.
unsafe impl Send for Out {}

/// Contiguous ranges of `roots` with about equal total weight.
fn partition(roots: &[u32], weight: impl Fn(u32) -> usize, shards: usize) -> Vec<Vec<u32>> {
    let total: usize = roots.iter().map(|&d| weight(d)).sum();
    let per = total.div_ceil(shards.max(1)).max(1);
    let mut out = vec![vec![]];
    let mut acc = 0;
    for &d in roots {
        if acc >= per && out.len() < shards {
            out.push(vec![]);
            acc = 0;
        }
        acc += weight(d);
        out.last_mut().unwrap().push(d);
    }
    out
}

fn run_job(j: Job<'_>, opts: &Opts) -> R<Out> {
    let t0 = std::time::Instant::now();
    let base = Base::of(&j.m);
    let base_statics = j.phase.static_list.len();
    let ph = j.phase;
    let hcx = HeaderCx::with_table(j.dump, j.w, ph.tcx.clone(), ph.table.clone());
    let t_setup = t0.elapsed().as_secs_f64() * 1e3;
    let mut m = j.m;
    let mut cx = Cx {
        f: j.f,
        w: j.w,
        sess: j.sess,
        prov: j.prov,
        lc: LayoutCx::new(hcx),
        tls: FxMap::default(),
        nd: FxMap::default(),
        fids: ph.fids.clone(),
        queue: ph.queue.to_vec(),
        strs: ph.strs.clone(),
        vtables: ph.vtables.clone(),
        statics: ph.statics.clone(),
        static_list: ph.static_list.to_vec(),
        user_krate: ph.user_krate,
        small_reserve: 0,
        user_file: ph.user_file.to_string(),
        panic_handler: ph.panic_handler,
        tc: FxMap::default(),
        impl_trait: FxMap::default(),
        locs: ph.locs.clone(),
        line_starts: FxMap::default(),
        const_vals: HashMap::new(),
        const_active: vec![],
        evald: FxMap::default(),
        shapes_seen: Default::default(),
        bodies: 0,
        check_ms: 0.0,
        global_alloc: None,
    };
    let mut st = Stats::default();
    let mut dr =
        Drain { qi: cx.queue.len(), statics_done: cx.static_list.len(), phase_a: false, stencils: StencilCheck::new() };
    for &d in &j.roots {
        let f = cx.func_id(&mut m, Key::item(d, vec![]));
        st.root_fids.push(f.0);
    }
    dr.run(&mut cx, &mut m, opts, &mut st)?;
    if std::env::var_os("CONCORDE_LOWER_TRACE").is_some() {
        eprintln!(
            "[shard] {} roots from {}, setup {t_setup:.1} ms, lowered {} functions ({} stubs, {} panics) in {:.1} ms",
            j.roots.len(),
            j.roots.first().map_or(String::new(), |&d| cx.path(d)),
            cx.queue.len() - base.funcs,
            st.stubs.len(),
            st.stubs.iter().filter(|s| s.reason.starts_with("lowerer panicked")).count(),
            t0.elapsed().as_secs_f64() * 1e3 - t_setup
        );
    }
    let list: Vec<(u32, u32, u32)> = cx.static_list[base_statics..].to_vec();
    let mut statics = vec![];
    for (def, off, t) in list {
        let size = cx.tl(t).map_or(1, |l| l.size.max(1));
        statics.push((def, off, size));
    }
    let keys: Vec<(Key, u32)> =
        cx.fids.iter().filter(|(_, f)| f.0 as usize >= base.funcs).map(|(k, f)| (k.clone(), f.0)).collect();
    // The new functions, by id, with their canonical keys (types named in the prefix every shard shares).
    let prefix = Prefix::of(ph.tcx);
    let mut key_of: Vec<Option<&Key>> = vec![None; m.n_funcs - base.funcs];
    for (k, f) in &keys {
        key_of[*f as usize - base.funcs] = Some(k);
    }
    let mut spans = std::mem::take(&mut st.spans);
    spans.sort_by_key(|sp| sp.fid);
    let funcs = spans
        .iter()
        .map(|sp| FnRec {
            fid: sp.fid,
            ops: sp.ops,
            blocks: sp.blocks,
            key: key_of
                .get(sp.fid as usize - base.funcs)
                .copied()
                .flatten()
                .and_then(|k| canon_key(&cx.lc.tcx.solver.tcx, prefix, k)),
        })
        .collect();
    st.spans = spans;
    let names = keys.into_iter().map(|(k, f)| (f, describe(&cx, &k), is_user(&cx, &k))).collect();
    // The process ends soon: freeing the shard's caches and interner would only cost time.
    std::mem::forget(cx);
    Ok(Out { app: Appendix { m, statics, funcs }, st, names })
}

/// Lowers `roots` in `opts.shards` shards started from the phase-A state in `cx` and `m`, and merges their modules into
/// `m`. Adds the shards' counts, stubs and roots to `st`; returns the names of the new functions (merged ids).
pub(crate) fn phase_b<'a>(
    cx: &mut Cx<'a>,
    m: &mut ModuleBuf,
    dump: &'a Dump<'a>,
    ctx: &concorde_gpu::MetalContext,
    opts: &Opts,
    st: &mut Stats,
) -> R<Vec<(u32, String, bool)>> {
    let t0 = std::time::Instant::now();
    let base = Base::of(m);
    let typed = cx.sess.typed.clone();
    let parts = partition(&opts.roots, |d| typed.get(&d).map_or(1, |tb| tb.body.len().max(1)), opts.shards);
    // Each shard's module: the base plus room for its share (the whole program is far below these).
    let caps = Caps { ops: base.ops + (1 << 23), funcs: base.funcs + (1 << 18), blocks: base.blocks + (1 << 21) };
    let phase = Phase {
        tcx: &cx.lc.tcx.solver.tcx,
        table: cx.lc.tcx.table(),
        fids: &cx.fids,
        queue: &cx.queue,
        strs: &cx.strs,
        vtables: &cx.vtables,
        statics: &cx.statics,
        static_list: &cx.static_list,
        user_krate: cx.user_krate,
        user_file: &cx.user_file,
        panic_handler: cx.panic_handler,
        locs: &cx.locs,
    };
    let mut jobs = vec![];
    for roots in parts {
        let m = merge::fork(ctx, m, caps)?;
        jobs.push(Some(Job { f: cx.f, w: cx.w, dump, sess: cx.sess.share(), prov: cx.prov, phase: &phase, roots, m }));
    }
    let t_jobs = t0.elapsed().as_secs_f64() * 1e3;
    // Shards are taken by the threads as they go; results are kept by shard index, so the merge order is fixed.
    let n = jobs.len();
    let jobs = std::sync::Mutex::new(jobs);
    let outs: std::sync::Mutex<Vec<Option<R<Out>>>> = std::sync::Mutex::new((0..n).map(|_| None).collect());
    let next = std::sync::atomic::AtomicUsize::new(0);
    std::thread::scope(|s| {
        for _ in 0..opts.threads.clamp(1, n) {
            let (jobs, outs, next) = (&jobs, &outs, &next);
            std::thread::Builder::new()
                .stack_size(512 << 20)
                .spawn_scoped(s, move || {
                    loop {
                        let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if i >= n {
                            break;
                        }
                        let j = jobs.lock().unwrap()[i].take().expect("shard job");
                        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| run_job(j, opts)))
                            .unwrap_or_else(|_| Err("lowering shard panicked".into()));
                        outs.lock().unwrap()[i] = Some(r);
                    }
                })
                .expect("lowering shard thread");
        }
    });
    let outs: Vec<R<Out>> = outs.into_inner().unwrap().into_iter().map(|o| o.expect("shard result")).collect();
    let outs: Vec<Out> = outs.into_iter().collect::<R<Vec<_>>>()?;
    type Rest = (Stats, Vec<(u32, String, bool)>);
    let (apps, rest): (Vec<Appendix>, Vec<Rest>) = outs.into_iter().map(|o| (o.app, (o.st, o.names))).unzip();
    let t_run = t0.elapsed().as_secs_f64() * 1e3;
    let shifts = merge::merge(m, base, &apps)?;
    if std::env::var_os("CONCORDE_LOWER_TRACE").is_some() {
        eprintln!(
            "[shards] jobs ready {t_jobs:.1} ms, shards done {t_run:.1} ms, merged {:.1} ms",
            t0.elapsed().as_secs_f64() * 1e3
        );
    }
    let mut new_statics: std::collections::HashSet<u32> = Default::default();
    for a in &apps {
        new_statics.extend(a.statics.iter().filter(|s| (s.1 as usize) >= base.data).map(|s| s.0));
    }
    st.all_statics = cx.static_list.len() + new_statics.len();
    // The shards' modules are merged: their Metal buffers are no longer needed, but freeing them is not worth the time.
    std::mem::forget(apps);
    let mut names = vec![];
    let mut dropped = 0;
    for ((s, n), sh) in rest.into_iter().zip(&shifts) {
        // A function left out of the merge (an earlier shard has the same instance) is counted once, there.
        let mut ok = s.ok;
        let mut stubbed = s.stubbed;
        for sp in s.spans.iter().filter(|sp| sh.is_dropped(sp.fid)) {
            let c = sp.class as usize;
            if sp.stubbed {
                stubbed[c] -= 1
            } else {
                ok[c] -= 1
            }
            dropped += 1;
        }
        for c in 0..ok.len() {
            st.ok[c] += ok[c];
            st.stubbed[c] += stubbed[c];
        }
        st.stubs
            .extend(s.stubs.into_iter().filter(|x| !sh.is_dropped(x.fid)).map(|x| Stub { fid: sh.func(x.fid), ..x }));
        st.root_fids.extend(s.root_fids.iter().map(|&f| sh.func(f)));
        names.extend(n.into_iter().filter(|x| !sh.is_dropped(x.0)).map(|(f, name, user)| (sh.func(f), name, user)));
    }
    st.shared = dropped;
    Ok(names)
}
