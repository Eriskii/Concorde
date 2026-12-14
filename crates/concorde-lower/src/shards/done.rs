//! The end of sharded lowering (`shards.rs`): each shard's module and records handed to the merge (`Shard::finish`),
//! then the merge itself, the replay of what `main` reaches and the counts (`merged`).

use super::*;
use std::sync::OnceLock;

/// What a shard hands back when no work is left.
pub(super) struct Out {
    app: Appendix,
    st: Stats,
    /// Names and user flags of the shard's new functions, by shard function id.
    names: Names,
    /// The shard's interner and naming cache, kept to name the functions the executable keeps (`Namer`), and the
    /// instances it lowered (shard function id, key).
    tcx: Tcx,
    mangle: crate::mangle::Cache,
    keys: Vec<(u32, Key)>,
    refs: Refs,
    /// Each static the shard referenced, with the shard's function id of its initializer.
    inits: Vec<(u32, u32)>,
    /// The statics whose rooms hold their values (`Cx::static_value`).
    vals: Vec<u32>,
    base_roots: Vec<(u32, u32)>,
    ms: f64,
    counts: [usize; 3],
    /// The shard's const evaluator scratch, reused for the entry wrapper or freed on a background thread.
    ceval: crate::ceval::Scratch,
}

/// What the merge reads of a finished shard (`Out`) beside its module.
struct Finished {
    st: Stats,
    names: Names,
    refs: Refs,
    inits: Vec<(u32, u32)>,
    vals: Vec<u32>,
    ms: f64,
    counts: [usize; 3],
}

/// The shards' const-eval scratch, modules, reference logs and counts once merged, the claims and the base's copy,
/// sent to the thread that frees them.
struct Dead(Vec<crate::ceval::Scratch>, Vec<Appendix>, Vec<Refs>, Vec<Stats>, Pool, ClaimOrder, ModuleBuf);

impl Dead {
    fn dispose(self) {
        let Self(a, b, c, d, e, f, g) = self;
        drop((a, b, c, d, e, f, g));
    }
}

// SAFETY: plain memory and Metal buffers (whose release is thread-safe) that nothing references any more: the merge
// copied what it needed from the modules, and the graves were taken out of contexts that are never used again.
unsafe impl Send for Dead {}

// SAFETY: as for `Job`: the module, the context and everything else in it belong to this shard alone.
unsafe impl Send for Out {}

impl Shard<'_> {
    /// The shard's module and what the merge and the replay need: the functions it lowered in the order of their ops,
    /// those it only declared, each with what it is, and its data items.
    pub(super) fn finish(mut self) -> R<Out> {
        let _span = trace::span_with(|| format!("lower: shard {} keys", self.index));
        let (base, mut st) = (self.base, std::mem::take(&mut self.st));
        let (cx, m) = (&self.cx, &self.m);
        let inits: Vec<(u32, u32)> = cx
            .static_list
            .iter()
            .filter_map(|&(def, _, _)| Some((def, cx.fids.get(&Key::item(def, vec![]))?.0)))
            .collect();
        let mut vals: Vec<u32> = cx.static_vals.as_ref().map_or(vec![], |v| v.keys().copied().collect());
        vals.sort_unstable();
        let mut lowered = vec![false; m.n_funcs];
        for sp in &st.spans {
            lowered[sp.fid as usize] = true;
        }
        // What each new function is: an instance the shard claimed or took (by claim), a root, or one it lowered itself
        // for want of a canonical form.
        let owners = cx.owners.map(|o| o.0);
        let mut ident = vec![Ident::Local; m.n_funcs - base.funcs];
        let (mut names, mut decl, mut keys) = (vec![], vec![], vec![]);
        for (k, f) in cx.fids.own_iter().filter(|(_, f)| f.0 as usize >= base.funcs) {
            let root = (k.kind == kind::ITEM && k.args.is_empty()).then(|| owners.and_then(|o| o.get(k.def))).flatten();
            let id = match (self.of.get(&f.0), root) {
                (Some(&g), _) => Ident::Claim(g),
                (None, Some(i)) => Ident::Root(i),
                (None, None) => Ident::Local,
            };
            ident[f.0 as usize - base.funcs] = id;
            if lowered[f.0 as usize] {
                names.push((f.0, what_of(cx, k), is_user(cx, k)));
                keys.push((f.0, k.clone()));
            } else {
                decl.push((f.0, id));
            }
        }
        let funcs: Vec<FnRec> = st
            .spans
            .iter()
            .map(|sp| FnRec {
                fid: sp.fid,
                ops: sp.ops,
                blocks: sp.blocks,
                ident: if (sp.fid as usize) < base.funcs { Ident::Base } else { ident[sp.fid as usize - base.funcs] },
            })
            .collect();
        let refs = self.cx.refs.take().map(|r| *r).unwrap_or_default();
        st.stages.clear();
        let (ms, counts, base_roots) = (self.ms, self.counts, std::mem::take(&mut self.base_roots));
        let Shard { mut cx, m, .. } = self;
        let items = std::mem::take(&mut cx.items);
        let ceval = std::mem::take(&mut cx.ceval);
        let spare = Tcx::from_view(concorde_ty::interner::TyView { ents: &[[0; 4]], pool: &[0], n_types: 1 }, 1);
        let tcx = std::mem::replace(&mut cx.lc.tcx.solver.tcx, spare);
        let mangle = std::mem::take(&mut cx.mangle);
        drop(cx);
        let prep = crate::merge_data::prepare(&m, &base, &items)?;
        let app = Appendix { m, funcs, decl, items, prep };
        Ok(Out { app, st, names, tcx, mangle, keys, refs, inits, vals, base_roots, ms, counts, ceval })
    }
}

/// Merges the finished shards' modules after the base in `m`, replays what `main` reaches and adds the shards' counts,
/// stubs and roots to `st`.
#[allow(clippy::too_many_arguments)]
pub(super) fn merged(
    cx: &mut Cx<'_>,
    m: &mut ModuleBuf,
    ctx: &concorde_gpu::MetalContext,
    base: Base,
    opts: &Opts,
    st: &mut Stats,
    outs: Vec<Out>,
    pool: Pool,
    mut claim_order: ClaimOrder,
    bm: ModuleBuf,
    start: &[u32],
    keep_start: Option<(Prefix, Vec<(Key, u32)>)>,
    t0: Instant,
    t_work: f64,
) -> R<Lowered> {
    // The order of the functions the shards lowered: the roots in order (but the base's), the claims by canonical form.
    let span = trace::span("lower: merge order");
    let mut root_pos = vec![0u32; opts.roots.len()];
    let mut root_fids = vec![u32::MAX; opts.roots.len()];
    for o in &outs {
        for &(i, f) in &o.base_roots {
            root_pos[i as usize] = u32::MAX;
            root_fids[i as usize] = f;
        }
    }
    let mut n_roots = 0u32;
    for p in root_pos.iter_mut().filter(|p| **p != u32::MAX) {
        *p = n_roots;
        n_roots += 1;
    }
    let mut apps = vec![];
    let mut rest = vec![];
    let mut cevals = vec![];
    let mut named = vec![];
    for o in outs {
        apps.push(o.app);
        cevals.push(o.ceval);
        named.push((o.tcx, o.mangle, o.keys));
        rest.push(Finished {
            st: o.st,
            names: o.names,
            refs: o.refs,
            inits: o.inits,
            ms: o.ms,
            counts: o.counts,
            vals: o.vals,
        });
    }
    // The claims in order on one thread, the rodata strings merged on this one.
    claim_order.pull(&pool);
    if claim_order.forms.len() != pool.claims.len() {
        return Err("lowering: a claim's canonical form was not set".into());
    }
    let claim_pos = claim_order.positions();
    let ro = merge::rodata(m, &apps)?;
    drop(span);
    let span = trace::span("lower: merge write");
    let order = Order { roots: &root_pos, n_roots: n_roots as usize, claims: &claim_pos };
    // What `main` reaches, replayed from the shards' logs beside the merge's copy and data layout (it needs only where
    // each shard's functions went).
    let rest_ref = &rest;
    // On a prior lowering (`prior.rs`), what its functions reference comes from its logs, after the shards'.
    let prior = cx.prior.map(|p| &p.prior);
    let shared = SymShared::of(cx);
    let replay = move |shifts: &[Shift], n_funcs: usize| {
        // What the executable keeps is what `main` reaches but some 200 functions: their symbols are made from as soon
        // as the replay below has found them, by threads started now. (If the replay panics, the namer's drop lets them
        // go.)
        let namer = Namer::start(named, shifts, shared);
        let _span = trace::span("lower: what main reaches (replay, beside the merge)");
        let mut lowered: Vec<Option<(u32, u32, u32)>> = vec![None; n_funcs];
        if let Some(p) = prior {
            let n = shifts.len() as u32;
            for (x, y) in lowered.iter_mut().zip(&p.lowered) {
                *x = y.map(|(s, lo, hi)| (s + n, lo, hi));
            }
        }
        for (s, (r, sh)) in rest_ref.iter().zip(shifts).enumerate() {
            for sp in &r.st.spans {
                lowered[sh.func(sp.fid) as usize] = Some((s as u32, sp.log.0, sp.log.1));
            }
        }
        let prior_logs = prior.map_or(&[][..], |p| &p.logs[..]);
        let funcs: Vec<Box<dyn Fn(u32) -> u32 + '_>> =
            shifts.iter().chain(prior_logs.iter().map(|x| &x.1)).map(|sh| Box::new(move |f| sh.func(f)) as _).collect();
        let refs = rest_ref.iter().map(|r| &r.refs).chain(prior_logs.iter().map(|x| &x.0));
        let logs: Vec<ShardLog> = refs.zip(&funcs).map(|(refs, f)| ShardLog { refs, func: f.as_ref() }).collect();
        let mut init_of: FxMap<u32, u32> = FxMap::default();
        for (r, sh) in rest_ref.iter().zip(shifts) {
            for &(def, f) in &r.inits {
                init_of.entry(def).or_insert(sh.func(f));
            }
        }
        for (&def, &f) in prior.iter().flat_map(|p| &p.init_of) {
            init_of.entry(def).or_insert(f);
        }
        let (reached, statics) = crate::refs::replay(n_funcs, start, &lowered, &logs, |d| init_of.get(&d).copied());
        drop(_span);
        namer.reached(reached.clone());
        (reached, statics, init_of, lowered, namer)
    };
    let (merged, (reached, statics, init_of, lowered, namer)) =
        merge::merge(m, Some(ctx), base, &apps, &order, ro, opts.import_check, replay)?;
    let (shifts, merged_statics): (Vec<Shift>, FxMap<u32, u32>) = (merged.shifts, merged.statics);
    let mut ext_calls = merged.ext_calls;
    if let Some(p) = prior {
        ext_calls = p.ext_calls.iter().copied().chain(ext_calls).collect();
    }
    let keep_ext = keep_start.as_ref().map(|_| ext_calls.clone());
    st.missing_imports = merged.missing.map(|h| (h, ext_calls, m.n_ops));
    drop(span);
    let t_merge = t0.elapsed().as_secs_f64() * 1e3;
    // A static whose value is data has no initializer to run: the merge kept one shard's room, so every shard that gave
    // it room must have its value there (they all evaluate it the same way). Its initializer stays in the replay above:
    // what the value points at is what the initializer refers to.
    let mut val_of: FxMap<u32, bool> = FxMap::default();
    for r in &rest {
        for &(def, _) in &r.inits {
            let v = r.vals.binary_search(&def).is_ok();
            val_of.entry(def).and_modify(|x| *x &= v).or_insert(v);
        }
    }
    for (&def, &v) in prior.iter().flat_map(|p| &p.val_of) {
        val_of.entry(def).or_insert(v);
    }
    let mut inits = vec![];
    for &def in &statics {
        if val_of.get(&def) == Some(&true) {
            st.data_statics += 1;
            continue;
        }
        let off = cx.statics.get(&def).or_else(|| merged_statics.get(&def)).copied();
        let (Some(off), Some(&f)) = (off, init_of.get(&def)) else {
            return Err(format!("lowering: static {} reached from main has no data or initializer", cx.path(def)));
        };
        inits.push((FuncId(f), off, def));
    }
    st.reach_funcs = reached.iter().filter(|&&r| r).count();
    st.reach_statics = statics.len();
    let mut all_statics: concorde_cpu::FxSet<u32> = cx.static_list.iter().map(|s| s.0).collect();
    all_statics.extend(merged_statics.keys().copied());
    // (A prior lowering's, but its thread-locals.)
    all_statics.extend(prior.iter().flat_map(|p| &p.statics).filter(|x| x.1 & crate::item::TLV == 0).map(|x| *x.0));
    st.all_statics = all_statics.len();
    let t_reach = t0.elapsed().as_secs_f64() * 1e3;
    let mut names = Vec::with_capacity(rest.iter().map(|r| r.names.len()).sum());
    st.shard_ms = rest.iter().map(|r| r.ms).collect();
    st.claims = [0; 3];
    for r in &rest {
        for k in 0..3 {
            st.claims[k] += r.counts[k];
        }
    }
    let mut stubs = vec![];
    let (mut logs, mut spans) = (vec![], vec![]);
    for (Finished { st: mut s, names: n, refs, .. }, sh) in rest.into_iter().zip(&shifts) {
        for c in 0..s.ok.len() {
            st.ok[c] += s.ok[c];
            st.stubbed[c] += s.stubbed[c];
        }
        stubs.extend(std::mem::take(&mut s.stubs).into_iter().map(|x| {
            let fid = sh.func(x.fid);
            Stub { fid, reachable: reached[fid as usize], ..x }
        }));
        names.extend(n.into_iter().map(|(f, what, user)| (sh.func(f), what, user)));
        logs.push(refs);
        spans.push(s);
    }
    stubs.sort_by_key(|x| x.fid);
    st.stubs.extend(stubs);
    // The roots' ids, in the roots' order.
    for (f, &p) in root_fids.iter_mut().zip(&root_pos) {
        if p != u32::MAX {
            *f = base.funcs as u32 + p;
        }
    }
    st.root_fids.extend(root_fids);
    st.reachable = reached;
    st.stages = vec![
        ("  of which: shards (no rounds)", t_work),
        ("  of which: merge", t_merge - t_work),
        ("  of which: what main reaches (replayed)", t_reach - t_merge),
    ];
    // The entry wrapper is built next on this context, whose const evaluator has not run yet: it takes a shard's
    // scratch (modules and stacks already faulted in) instead of making its own (about 0.5 ms of page faults).
    if let Some(c) = cevals.iter_mut().find(|c| !c.is_empty()) {
        cx.ceval = c.reuse();
    }
    // What a later lowering of the same world takes (`Opts::keep`): the claims' forms, the logs, the statics.
    let kept = match keep_start {
        Some((prefix, start_keys)) => {
            let forms: Vec<Vec<u32>> = claim_order.forms.iter().map(|f| f.to_vec()).collect();
            let mut by_hash: FxMap<u64, Vec<u32>> = FxMap::default();
            for (g, f) in forms.iter().enumerate() {
                by_hash.entry(form_hash(f)).or_default().push(g as u32);
            }
            let claim_fid: Vec<u32> =
                (0..claim_pos.len() as u32).map(|g| (base.funcs as u32 + n_roots) + claim_pos[g as usize]).collect();
            let logs = std::mem::take(&mut logs).into_iter().zip(shifts.iter().cloned()).collect();
            let statics = cx.statics.iter().chain(&merged_statics).map(|(&d, &o)| (d, o)).collect();
            let roots: Vec<(u32, u32)> = opts.roots.iter().copied().zip(st.root_fids.iter().copied()).collect();
            let ext_calls = keep_ext.unwrap_or_default();
            Some(crate::prior::Kept {
                prefix,
                start_keys,
                claims: (forms, by_hash, claim_fid),
                roots,
                statics,
                init_of,
                val_of,
                logs,
                lowered,
                ext_calls,
            })
        }
        None => None,
    };
    let dead = Dead(cevals, apps, logs, spans, pool, claim_order, bm);
    std::thread::spawn(move || {
        // At the pool workers' class (`Utility`): at `Background` it often had not run when the process ended (code
        // generation takes about 6 ms), and what it had not freed went to the kernel's teardown at exit (docs/SPEED.md,
        // "Exit").
        concorde_cpu::Qos::Utility.set_current();
        let _s = trace::span("lower: free the shards' scratch and modules");
        dead.dispose();
    });
    Ok(Lowered { names, inits, namer, kept })
}

/// The shards' interners with the instances each lowered (merged function id, key): the symbols of those the
/// executable keeps are made with the interner that has their arguments (`mangle.rs`). Those of what `main` reaches
/// (all but a few of what the executable keeps) are made beside the merge, as soon as the replay has found them
/// (`Namer::start`); the rest when what the executable keeps is known (`name`).
pub(crate) struct Namer {
    /// The thread naming what `main` reaches, and what it reaches (by merged id).
    early: Option<std::thread::JoinHandle<Vec<(NamerShard, Symbols)>>>,
    reached: Arc<OnceLock<Vec<bool>>>,
    /// The shards, until that thread takes them: when it could not be started, `name` names everything from here.
    shards: Arc<Mutex<Option<Vec<NamerShard>>>>,
}

/// A shard's interner, its naming cache, the instances it lowered (merged id, key).
type NamerShard = (Tcx, crate::mangle::Cache, Vec<(u32, Key)>);

/// Symbols by merged function id.
type Symbols = Vec<(u32, Box<str>)>;

/// What naming reads besides a shard's interner and cache (`mangle::SymCx`): the tables every context shares, which
/// nothing writes while lowering runs.
#[derive(Clone)]
pub(super) struct SymShared<'a> {
    f: &'a Facts,
    w: &'a World,
    prov: Provider<'a>,
    closures: Arc<FxMap<u32, (u32, u32)>>,
    typed: Arc<FxMap<u32, Arc<concorde_check::typed::TypedBody>>>,
    lazy: Option<Arc<concorde_check::remap::LazyBodies>>,
    fn_once: u32,
    panic_handler: Option<u32>,
    user_krate: u32,
    libs: Arc<[crate::inst::LibKrate]>,
}

// SAFETY: read-only tables (see above); the provider's expander, arena and Metal context are only read.
unsafe impl Send for SymShared<'_> {}
unsafe impl Sync for SymShared<'_> {}

impl<'a> SymShared<'a> {
    pub(super) fn of(cx: &Cx<'a>) -> SymShared<'a> {
        SymShared {
            f: cx.f,
            w: cx.w,
            prov: cx.prov,
            closures: cx.sess.closures.clone(),
            typed: cx.sess.typed.clone(),
            lazy: cx.sess.lazy.clone(),
            fn_once: cx.sess.lang.fn_once,
            panic_handler: cx.panic_handler,
            user_krate: cx.user_krate,
            libs: cx.libs.clone(),
        }
    }

    /// The symbols of the instances `keys` that `want` marks (by merged id), made with a shard's interner and cache.
    fn name(&self, (tcx, mangle, keys): &mut NamerShard, want: impl Fn(u32) -> bool, out: &mut Symbols) {
        let mut sc = crate::mangle::SymCx {
            tcx,
            mangle,
            f: self.f,
            w: self.w,
            prov: self.prov,
            closures: &self.closures,
            typed: &self.typed,
            lazy: self.lazy.as_deref(),
            fn_once: self.fn_once,
            panic_handler: self.panic_handler,
            user_krate: self.user_krate,
            libs: &self.libs,
        };
        for (f, k) in keys.iter().filter(|(f, _)| want(*f)) {
            out.push((*f, sc.symbol(k)));
        }
    }
}

/// `n` jobs on as many threads (at most 16), each taking the next job: the results in job order. (A thread that cannot
/// be started leaves its share to the others: this thread works too.)
fn on_threads<T: Send>(jobs: Vec<T>, run: impl Fn(&mut T) + Sync) -> Vec<T> {
    let jobs: Vec<Mutex<T>> = jobs.into_iter().map(Mutex::new).collect();
    let next = AtomicUsize::new(0);
    std::thread::scope(|s| {
        let work = || {
            while let Some(j) = jobs.get(next.fetch_add(1, Ordering::Relaxed)) {
                run(&mut j.lock().unwrap_or_else(|e| e.into_inner()));
            }
        };
        for _ in 1..jobs.len().min(16) {
            let _ = std::thread::Builder::new().spawn_scoped(s, work);
        }
        work();
    });
    jobs.into_iter().map(|j| j.into_inner().unwrap_or_else(|e| e.into_inner())).collect()
}

impl Namer {
    /// Starts naming the instances in `shards` (their shard function ids mapped to merged ones by `shifts`) that `main`
    /// reaches, on threads of their own that wait for what it reaches (`reached`) and run on past this call: `name` (or
    /// dropping the namer) waits for them.
    pub(super) fn start(shards: Vec<NamerShard>, shifts: &[Shift], shared: SymShared<'_>) -> Namer {
        let shards: Vec<NamerShard> = shards
            .into_iter()
            .zip(shifts)
            .map(|((tcx, mangle, keys), sh)| (tcx, mangle, keys.into_iter().map(|(f, k)| (sh.func(f), k)).collect()))
            .collect();
        let reached: Arc<OnceLock<Vec<bool>>> = Arc::default();
        // SAFETY: the threads only read the tables `shared` borrows, which outlive every `Namer` (made and used up
        // within `lower_all`, whose caller owns them), and they are joined before the namer is gone (`name`, `Drop`).
        let shared: SymShared<'static> = unsafe { std::mem::transmute::<SymShared<'_>, SymShared<'static>>(shared) };
        let want = reached.clone();
        let slot = Arc::new(Mutex::new(Some(shards)));
        let take = slot.clone();
        // At the utility class: the merge's data layout and copies, beside, are what the build waits for.
        let early = std::thread::Builder::new()
            .name("concorde-names".into())
            .spawn(move || {
                let shards = take.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default();
                let jobs: Vec<(NamerShard, Symbols)> = shards.into_iter().map(|x| (x, vec![])).collect();
                on_threads(jobs, |(sh, out)| {
                    concorde_cpu::Qos::Utility.set_current();
                    let want = want.wait();
                    let _span = trace::span("lower: symbols of what main reaches (beside the merge)");
                    shared.name(sh, |f| want.get(f as usize) == Some(&true), out)
                })
            })
            .ok();
        Namer { early, reached, shards: slot }
    }

    /// What `main` reaches, by merged id (`start`'s threads wait for it); none if it is never given (the replay
    /// failed), so that they end.
    pub(super) fn reached(&self, reached: Vec<bool>) {
        let _ = self.reached.set(reached);
    }

    /// Sets `names[f]` for every function `f` that `kept` marks: those named beside the merge, then the others, one
    /// thread per shard (with its interner; `cx`, the lowering context, gives the tables they share). Then frees the
    /// interners on a thread of their own.
    pub(crate) fn name(mut self, cx: &Cx, kept: &[bool], names: &mut [Box<str>]) {
        let _span = trace::span("lower: symbols of what the executable keeps");
        // (Without the early thread nothing is named yet: every kept function is named below.)
        let none_early = self.early.is_none();
        let early = match self.early.take().map(|h| h.join()) {
            Some(Ok(done)) => done,
            Some(Err(p)) => std::panic::resume_unwind(p),
            None => {
                let shards = self.shards.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default();
                shards.into_iter().map(|x| (x, vec![])).collect()
            }
        };
        let mut shards = Vec::with_capacity(early.len());
        for (sh, out) in early {
            for (f, n) in out {
                if kept.get(f as usize) == Some(&true)
                    && let Some(x) = names.get_mut(f as usize)
                {
                    *x = n;
                }
            }
            shards.push(sh);
        }
        // What the executable keeps that `main` does not reach (some 200 functions: vtables' methods, say).
        let reached = self.reached.get().map_or(&[][..], |r| &r[..]);
        let want =
            |f: u32| kept.get(f as usize) == Some(&true) && (none_early || reached.get(f as usize) != Some(&true));
        let shared = SymShared::of(cx);
        let left: usize = shards.iter().map(|s| s.2.iter().filter(|(f, _)| want(*f)).count()).sum();
        let jobs: Vec<(NamerShard, Symbols)> = shards.into_iter().map(|x| (x, vec![])).collect();
        let done = if left < 32 {
            let mut jobs = jobs;
            for (sh, out) in &mut jobs {
                shared.name(sh, want, out);
            }
            jobs
        } else {
            on_threads(jobs, |(sh, out)| shared.name(sh, want, out))
        };
        let mut tcxs = Vec::with_capacity(done.len());
        for ((tcx, ..), out) in done {
            for (f, n) in out {
                if let Some(x) = names.get_mut(f as usize) {
                    *x = n;
                }
            }
            tcxs.push(tcx);
        }
        std::thread::spawn(move || {
            concorde_cpu::Qos::Utility.set_current();
            let _s = trace::span("lower: free the shards' interners");
            drop(tcxs)
        });
    }
}

impl Drop for Namer {
    fn drop(&mut self) {
        // (The early threads borrow the lowering context's tables: they end before the tables can.)
        if let Some(h) = self.early.take() {
            let _ = self.reached.set(vec![]);
            let _ = h.join();
        }
    }
}

/// The claims in the order of their canonical forms (by kind and def first: the instances of one generic function
/// together), kept up to date beside the work by the thread that waits for it (`pull`), so that little is left to order
/// once the work is done.
#[derive(Default)]
pub(super) struct ClaimOrder {
    forms: Vec<Arc<[u32]>>,
    key: Vec<u64>,
    sorted: Vec<u32>,
}

impl ClaimOrder {
    /// Takes in the claims made since the last call.
    pub(super) fn pull(&mut self, pool: &Pool) {
        let new = pool.forms_from(self.forms.len());
        if new.is_empty() {
            return;
        }
        let k0 = self.forms.len() as u32;
        for f in new {
            self.key.push((f.first().copied().unwrap_or(0) as u64) << 32 | f.get(1).copied().unwrap_or(0) as u64);
            self.forms.push(f);
        }
        let (forms, key) = (&self.forms, &self.key);
        let cmp = |a: &u32, b: &u32| {
            let (a, b) = (*a as usize, *b as usize);
            key[a].cmp(&key[b]).then_with(|| forms[a].cmp(&forms[b]))
        };
        let mut add: Vec<u32> = (k0..forms.len() as u32).collect();
        add.sort_unstable_by(cmp);
        let old = std::mem::take(&mut self.sorted);
        let mut out = Vec::with_capacity(old.len() + add.len());
        let (mut i, mut j) = (0, 0);
        while i < old.len() && j < add.len() {
            if cmp(&old[i], &add[j]).is_le() {
                out.push(old[i]);
                i += 1;
            } else {
                out.push(add[j]);
                j += 1;
            }
        }
        out.extend_from_slice(&old[i..]);
        out.extend_from_slice(&add[j..]);
        self.sorted = out;
    }

    /// The position of each claim (by index) among all claims.
    pub(super) fn positions(&self) -> Vec<u32> {
        let mut pos = vec![0u32; self.sorted.len()];
        for (k, &g) in self.sorted.iter().enumerate() {
            pos[g as usize] = k as u32;
        }
        pos
    }
}
