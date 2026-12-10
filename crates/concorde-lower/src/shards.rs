//! Phase B on several threads. The roots are cut into blocks of consecutive roots, dealt to `Opts::shards` shards by
//! weight (typed body nodes, `partition`). Each shard gets its own lowering state, copied (in its thread) from the end of phase A (instance table and
//! worklist, statics, vtables, interned strings, the interner, the ADT table) with fresh layout caches, and its own copy
//! of the module; it lowers its roots and every instance they need, then hands its module to `merge`. `Opts::threads`
//! threads take shards as they go. The shard count is fixed, not the thread count, and each shard is sequential, so the
//! merged module is the same on every run.
//!
//! What shards share is read-only during phase B: facts, solver world, dump, expander arena, typed bodies. A root is
//! lowered by the shard that owns it only: another shard that calls it declares it without lowering it, and the merge
//! sends those references to the owner's copy (by canonical key, `canon.rs`). A generic instance two shards both need
//! is lowered by both, and the merge keeps the first shard's copy; a static both reference exists once.

use crate::R;
use crate::canon::{Prefix, canon_key};
use crate::cx::Cx;
use crate::inst::Key;
use crate::merge::{self, Appendix, Base, FnRec, Merger};
use crate::worklist::{Drain, Opts, Stats, Stub, describe, is_user};
use concorde_check::facts::Facts;
use concorde_check::session::{Provider, Session};
use concorde_codegen::cpu::StencilCheck;
use concorde_codegen::ir::{Caps, FuncId, ModuleBuf};
use concorde_cpu::trace;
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
    /// The shard of every root, and this job's index.
    owners: &'a FxMap<u32, u32>,
    index: u32,
    roots: Vec<u32>,
    /// The base module (phase A's), which the shard copies into a module of capacity `caps` (in its thread).
    base: &'a ModuleBuf,
    ctx: &'a concorde_gpu::MetalContext,
    caps: Caps,
}

// SAFETY: a job moves to one shard thread and is used only there. What it shares with the other shards (facts, solver
// world, dump and the GPU buffers it views, expander arena, typed bodies behind `Arc`, the phase-A state and base module
// it copies) is only read during phase B; its module is its own (Metal buffer retain counts are atomic, and the device
// allocates from any thread).
unsafe impl Send for Job<'_> {}

/// Names and user flags of functions, by function id.
type Names = Vec<(u32, String, bool)>;

struct Out {
    app: Appendix,
    st: Stats,
    /// Names and user flags of the shard's new functions, by shard function id.
    names: Names,
}

// SAFETY: as for `Job`: the module and everything else in it belong to this shard alone.
unsafe impl Send for Out {}

/// Roots per block of `partition` (`CONCORDE_LOWER_BLOCK` overrides; 0 = one contiguous range per shard).
const BLOCK: usize = 256;

/// The roots cut into blocks of `BLOCK` consecutive roots, each block dealt to the shard with the least weight so far
/// (the lowest index on a tie; the weights computed on `threads` threads), so every shard gets a share of every region of
/// the crate graph. Contiguous ranges of equal weight left one shard with about twice the mean time (std's range: a root
/// pays for the generic instances it is the first in its shard to need, which no weight predicts); dealt blocks of 256
/// bring the largest shard to 1.3-1.5x the mean, for more instances lowered by several shards (std hello, 16 shards).
fn partition(roots: &[u32], weight: impl Fn(u32) -> usize + Sync, shards: usize, threads: usize) -> Vec<Vec<u32>> {
    let chunk = roots.len().div_ceil(threads.max(1)).max(1);
    let weights: Vec<usize> = std::thread::scope(|s| {
        let hs: Vec<_> =
            roots.chunks(chunk).map(|c| s.spawn(|| c.iter().map(|&d| weight(d)).collect::<Vec<usize>>())).collect();
        hs.into_iter().flat_map(|h| h.join().expect("weights")).collect()
    });
    let shards = shards.max(1);
    let block = std::env::var("CONCORDE_LOWER_BLOCK").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(BLOCK);
    if block > 0 {
        let mut out = vec![vec![]; shards];
        let mut load = vec![0usize; shards];
        for (c, w) in roots.chunks(block).zip(weights.chunks(block)) {
            let i = (0..shards).min_by_key(|&i| (load[i], i)).unwrap_or(0);
            out[i].extend_from_slice(c);
            load[i] += w.iter().sum::<usize>();
        }
        return out;
    }
    let total: usize = weights.iter().sum();
    let per = total.div_ceil(shards).max(1);
    let mut out = vec![vec![]];
    let mut acc = 0;
    for (&d, &w) in roots.iter().zip(&weights) {
        if acc >= per && out.len() < shards {
            out.push(vec![]);
            acc = 0;
        }
        acc += w;
        out.last_mut().unwrap().push(d);
    }
    out
}

/// A lowering context started from the state `ph` (a shard's; phase A's when it runs beside the shards): copies of the
/// instance table, worklist, statics, vtables, strings, interner and ADT table, with fresh caches.
fn start_cx<'a>(
    f: &'a Facts,
    w: &'a World,
    sess: Session<'a>,
    prov: Provider<'a>,
    dump: &'a Dump<'a>,
    ph: &Phase<'_>,
    owners: Option<(&'a FxMap<u32, u32>, u32)>,
) -> Cx<'a> {
    let hcx = HeaderCx::with_table(dump, w, ph.tcx.clone(), ph.table.clone());
    Cx {
        f,
        w,
        sess,
        prov,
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
        owners,
        ext_funcs: vec![],
        ceval: Default::default(),
    }
}

fn run_job(j: Job<'_>, opts: &Opts) -> R<Out> {
    let t0 = std::time::Instant::now();
    let span = trace::span_with(|| format!("lower: shard {} setup", j.index));
    let mut m = merge::fork(j.ctx, j.base, j.caps)?;
    let base = Base::of(&m);
    let base_statics = j.phase.static_list.len();
    let ph = j.phase;
    let mut cx = start_cx(j.f, j.w, j.sess, j.prov, j.dump, ph, Some((j.owners, j.index)));
    let t_setup = t0.elapsed().as_secs_f64() * 1e3;
    drop(span);
    let span = trace::span_with(|| format!("lower: shard {} drain", j.index));
    let mut st = Stats::default();
    let mut dr =
        Drain { qi: cx.queue.len(), statics_done: cx.static_list.len(), phase_a: false, stencils: StencilCheck::new() };
    for &d in &j.roots {
        let f = cx.func_id(&mut m, Key::item(d, vec![]));
        st.root_fids.push(f.0);
    }
    dr.run(&mut cx, &mut m, opts, &mut st)?;
    drop(span);
    let _span = trace::span_with(|| format!("lower: shard {} keys", j.index));
    if std::env::var_os("CONCORDE_LOWER_TRACE").is_some() {
        eprintln!(
            "[shard {}] {} roots from {}, setup {t_setup:.1} ms, lowered {} functions ({} ops, {} stubs, {} panics, {} roots \
             of other shards called) in {:.1} ms",
            j.index,
            j.roots.len(),
            j.roots.first().map_or(String::new(), |&d| cx.path(d)),
            st.spans.len(),
            m.n_ops - base.ops,
            st.stubs.len(),
            st.stubs.iter().filter(|s| s.reason.starts_with("lowerer panicked")).count(),
            cx.ext_funcs.len(),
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
    let canon = |f: u32| {
        key_of.get(f as usize - base.funcs).copied().flatten().and_then(|k| canon_key(&cx.lc.tcx.solver.tcx, prefix, k))
    };
    // The lowered functions and, at their places in id order, the other shards' roots this one only declared (no ops
    // or blocks: they take the end of the previous function's).
    let mut funcs = Vec::with_capacity(spans.len() + cx.ext_funcs.len());
    let (mut ext, mut at) = (cx.ext_funcs.iter().peekable(), (base.ops as u32, base.blocks as u32));
    for sp in &spans {
        while let Some(&&e) = ext.peek().filter(|e| e.0 < sp.fid) {
            funcs.push(FnRec { fid: e.0, ops: (at.0, at.0), blocks: (at.1, at.1), key: canon(e.0), ext: true });
            ext.next();
        }
        funcs.push(FnRec { fid: sp.fid, ops: sp.ops, blocks: sp.blocks, key: canon(sp.fid), ext: false });
        at = (sp.ops.1, sp.blocks.1);
    }
    for e in ext {
        funcs.push(FnRec { fid: e.0, ops: (at.0, at.0), blocks: (at.1, at.1), key: canon(e.0), ext: true });
    }
    st.spans = spans;
    let names = keys.into_iter().map(|(k, f)| (f, describe(&cx, &k), is_user(&cx, &k))).collect();
    // The process ends soon: freeing the shard's caches and interner would only cost time.
    std::mem::forget(cx);
    Ok(Out { app: Appendix { m, statics, funcs }, st, names })
}

/// Lowers `opts.roots` in `opts.shards` shards started from the state in `cx` and `m` (`main` and the
/// `#[panic_handler]` declared, nothing lowered) while this thread runs phase A (`dr`) in a context of its own started
/// from the same state, then merges the shards' modules after phase A's in `m`; `cx` is left with phase A's state. A
/// root phase A lowered is lowered by its owner too, and a generic instance phase A and a shard both need by both: the
/// merge keeps phase A's copies. Adds phase A's and the shards' counts, stubs and roots to `st`; returns the names of
/// the shards' new functions (merged ids) and the time phase A took.
pub(crate) fn phase_b<'a>(
    cx: &mut Cx<'a>,
    m: &mut ModuleBuf,
    dump: &'a Dump<'a>,
    ctx: &concorde_gpu::MetalContext,
    opts: &Opts,
    st: &mut Stats,
    dr: &mut Drain,
) -> R<(Names, f64)> {
    let t0 = std::time::Instant::now();
    let base = Base::of(m);
    // What the shards copy, apart from `m`, which phase A writes meanwhile.
    let bm = merge::fork(ctx, m, Caps { ops: base.ops.max(1), funcs: base.funcs.max(1), blocks: base.blocks.max(1) })?;
    let typed = cx.sess.typed.clone();
    // A root's weight: its typed nodes plus those of the generic fns it calls (once each). Generic instances are most
    // of what makes a shard slow (std's range: 38 of its 61 ms), and the plain node count put 2-3x more work in it than
    // in others; this roughly halves that excess.
    let weight = |d: u32| -> usize {
        let Some(tb) = typed.get(&d) else { return 1 };
        let mut callees: Vec<u32> = tb.callee.values().filter(|(_, a)| !a.is_empty()).map(|(c, _)| *c).collect();
        callees.sort_unstable();
        callees.dedup();
        tb.body.len().max(1) + callees.iter().filter_map(|c| typed.get(c)).map(|t| t.body.len()).sum::<usize>()
    };
    let span = trace::span("lower: partition");
    let parts = partition(&opts.roots, weight, opts.shards, opts.threads);
    drop(span);
    let mut owners: FxMap<u32, u32> = FxMap::default();
    for (i, p) in parts.iter().enumerate() {
        owners.extend(p.iter().map(|&d| (d, i as u32)));
    }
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
    let (bm, owners, prefix) = (&bm, &owners, Prefix::of(phase.tcx));
    for (i, roots) in parts.into_iter().enumerate() {
        let sess = cx.sess.share();
        let (f, w, prov, phase, index) = (cx.f, cx.w, cx.prov, &phase, i as u32);
        jobs.push(Some(Job { f, w, dump, sess, prov, phase, owners, index, roots, base: bm, ctx, caps }));
    }
    let t_jobs = t0.elapsed().as_secs_f64() * 1e3;
    // Shards are taken by the threads as they go; results are kept by shard index, so the merge order is fixed. This
    // thread lays out each shard as soon as it and every earlier one are done (`Merger::add`), while later ones run.
    let n = jobs.len();
    let jobs = std::sync::Mutex::new(jobs);
    let outs: std::sync::Mutex<Vec<Option<R<Out>>>> = std::sync::Mutex::new((0..n).map(|_| None).collect());
    let (done, next) = (std::sync::Condvar::new(), std::sync::atomic::AtomicUsize::new(0));
    let (mut planned, mut err): (Vec<Out>, Option<String>) = (vec![], None);
    let (mut t_a, mut t_last, mut cxa, mut merger) = (0.0, 0.0, None, None);
    std::thread::scope(|s| {
        for _ in 0..opts.threads.clamp(1, n) {
            let (jobs, outs, next, done) = (&jobs, &outs, &next, &done);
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
                        done.notify_all();
                    }
                })
                .expect("lowering shard thread");
        }
        // Phase A, on this thread; its module is `m` itself, laid out before every shard's.
        let span = trace::span("lower: phase A");
        let mut a = start_cx(cx.f, cx.w, cx.sess.share(), cx.prov, dump, &phase, None);
        if let Err(e) = dr.run(&mut a, m, opts, st) {
            err = Some(e);
        }
        drop(span);
        (st.reach_funcs, st.reach_statics) = (a.queue.len(), a.static_list.len());
        t_a = t0.elapsed().as_secs_f64() * 1e3;
        let mg = merger.insert(Merger::new(m, base));
        let tcx = &a.lc.tcx.solver.tcx;
        let keys = a.fids.iter().filter(|(_, f)| f.0 as usize >= base.funcs);
        mg.seed(
            keys.filter_map(|(k, f)| Some((canon_key(tcx, prefix, k)?, f.0))),
            a.static_list.iter().map(|&(def, off, _)| (def, off)),
        );
        cxa = Some(a);
        for i in 0..n {
            let mut g = outs.lock().unwrap();
            let r = loop {
                match g[i].take() {
                    Some(r) => break r,
                    None => g = done.wait(g).unwrap(),
                }
            };
            drop(g);
            t_last = t0.elapsed().as_secs_f64() * 1e3;
            let _span = trace::span_with(|| format!("lower: merge plan shard {i}"));
            match r {
                Ok(mut o) if err.is_none() => {
                    if let Err(e) = mg.add(&mut o.app) {
                        err = Some(e);
                    }
                    planned.push(o);
                }
                Ok(_) => {}
                Err(e) => err = err.take().or(Some(e)),
            }
        }
    });
    if let Some(e) = err {
        return Err(e);
    }
    type Rest = (Stats, Names);
    let (apps, rest): (Vec<Appendix>, Vec<Rest>) = planned.into_iter().map(|o| (o.app, (o.st, o.names))).unzip();
    let t_run = t0.elapsed().as_secs_f64() * 1e3;
    let span = trace::span("lower: merge write");
    let shifts = merger.expect("merger").finish(m, &apps)?;
    drop(span);
    if std::env::var_os("CONCORDE_LOWER_TRACE").is_some() {
        eprintln!(
            "[shards] jobs ready {t_jobs:.1} ms, phase A done {t_a:.1} ms, last shard done {t_last:.1} ms, laid out \
             {t_run:.1} ms, merged {:.1} ms",
            t0.elapsed().as_secs_f64() * 1e3
        );
    }
    // From here on `cx` is phase A's context (the one it replaces is only the starting state: not worth freeing).
    std::mem::forget(std::mem::replace(cx, cxa.expect("phase A context")));
    let mut statics: std::collections::HashSet<u32> = cx.static_list.iter().map(|s| s.0).collect();
    for a in &apps {
        statics.extend(a.statics.iter().filter(|s| (s.1 as usize) >= base.data).map(|s| s.0));
    }
    st.all_statics = statics.len();
    // The shards' modules are merged: their Metal buffers are no longer needed, but freeing them is not worth the time.
    std::mem::forget(apps);
    let mut names = vec![];
    let mut dropped = 0;
    // Left out, by class (a generic instance several shards need, mostly).
    let mut by_class = [0usize; crate::worklist::class::N];
    for ((s, n), sh) in rest.into_iter().zip(&shifts) {
        // A function left out of the merge (an earlier shard has the same instance) is counted once, there.
        let mut ok = s.ok;
        let mut stubbed = s.stubbed;
        for sp in s.spans.iter().filter(|sp| sh.is_dropped(sp.fid)) {
            let c = sp.class as usize;
            by_class[c] += 1;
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
    if std::env::var_os("CONCORDE_LOWER_TRACE").is_some() {
        eprintln!("[shards] functions left out of the merge, by class: {by_class:?}");
    }
    Ok((names, t_a))
}
