//! The end of sharded lowering (`shards.rs`): each shard's module and records handed to the merge (`Shard::finish`),
//! then the merge itself, the replay of what `main` reaches and the counts (`merged`).

use super::*;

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
    /// Heavy owned shard `Cx` maps/tables freed asynchronously with `Dead` instead of stalling `Shard::finish`
    /// (`None` on large worlds where `Shard::finish` drops them immediately on its own thread before merge).
    garbage: Option<crate::cx::CxGarbage>,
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

/// The shards' const-eval scratch, modules, reference logs, counts and `Cx` maps once merged, sent to the thread that
/// frees them.
#[allow(dead_code)]
struct Dead(
    Vec<crate::ceval::Scratch>,
    Vec<Appendix>,
    Vec<Refs>,
    Vec<Stats>,
    Vec<crate::cx::CxGarbage>,
    Option<Pool>,
    Option<ClaimOrder>,
    Option<ModuleBuf>,
);

// SAFETY: plain memory and Metal buffers (whose release is thread-safe) that nothing references any more.
unsafe impl Send for Dead {}
unsafe impl Send for Out {}

impl Shard<'_> {
    /// The shard's module and what the merge and the replay need: the functions it lowered in the order of their ops,
    /// those it only declared, each with what it is, and its data items.
    pub(super) fn finish(mut self) -> R<Out> {
        let _span = trace::span_with(|| format!("lower: shard {} keys", self.index));
        let (base, mut st) = (self.base, std::mem::take(&mut self.st));
        let (cx, m) = (&mut self.cx, &self.m);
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
        // for want of a canonical form. Drain `cx.fids.own` to move lowered `Key`s into `keys` with zero `Vec` clones.
        let owners = cx.owners.map(|o| o.0);
        let mut ident = vec![Ident::Local; m.n_funcs - base.funcs];
        let mut cold_flag = vec![false; m.n_funcs];
        let n_low = st.spans.len();
        let (mut names, mut decl, mut keys) = (
            Vec::with_capacity(n_low),
            Vec::with_capacity((m.n_funcs - base.funcs).saturating_sub(n_low)),
            Vec::with_capacity(n_low),
        );
        let own_fids = cx.fids.take_own();
        for (k, f) in own_fids.into_iter().filter(|(_, f)| f.0 as usize >= base.funcs) {
            let root = (k.kind == kind::ITEM && k.args.is_empty()).then(|| owners.and_then(|o| o.get(k.def))).flatten();
            let id = match (self.of.get(&f.0), root) {
                (Some(&g), _) => Ident::Claim(g),
                (None, Some(i)) => Ident::Root(i),
                (None, None) => Ident::Local,
            };
            ident[f.0 as usize - base.funcs] = id;
            if lowered[f.0 as usize] {
                if k.kind == kind::ITEM
                    && (crate::merge::is_cold_def_path(cx.path_str(k.def)) || cx.item_attr(k.def, "cold"))
                {
                    cold_flag[f.0 as usize] = true;
                }
                names.push((f.0, what_of(cx, &k), is_user(cx, &k)));
                keys.push((f.0, k));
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
                is_cold: cold_flag[sp.fid as usize],
            })
            .collect();
        let refs = self.cx.refs.take().map(|r| *r).unwrap_or_default();
        st.stages.clear();
        let (ms, counts, base_roots) = (self.ms, self.counts, std::mem::take(&mut self.base_roots));
        let Shard { mut cx, m, .. } = self;
        let items = std::mem::take(&mut cx.items);
        // Take only reusable scratch modules/stacks/generic (`reuse()`), keeping `ceval.installed`'s `Rc<CVal>`
        // clones inside `cx` so `cx.take_garbage()` clears them before asserting `Rc::strong_count == 1` and moving
        // `const_vals` into `CxGarbage: Send`.
        let ceval = cx.ceval.reuse();
        let spare = Tcx::from_view(concorde_ty::interner::TyView { ents: &[[0; 4]], pool: &[0], n_types: 1 }, 1);
        let tcx = std::mem::replace(&mut cx.lc.tcx.solver.tcx, spare);
        let eager_drop = cx.w.defs.len() > SYNC_DROP_MIN_DEFS;
        // On large worlds (`> 220k` defs), `Namer::name` creates per-worker fresh `mangle::Cache`s for chunked
        // parallel naming (`total_keys >= 8192`), so keeping per-shard `mangle::Cache`s through `merge` is pure waste.
        let mangle = if eager_drop && n_low >= 512 { crate::mangle::Cache::default() } else { std::mem::take(&mut cx.mangle) };
        let garbage = cx.take_garbage();
        drop(cx);
        let garbage = if eager_drop {
            // Reclaim this shard's `Cx` maps, layout cache, `const_vals`, and `inst_cache` immediately on this
            // worker thread BEFORE `merge::merge_for_arch` allocates the merged `ModuleBuf`!
            drop(garbage);
            None
        } else {
            Some(garbage)
        };
        let prep = crate::merge_data::prepare(&m, &base, &items)?;
        let app = Appendix { m, funcs, decl, items, prep };
        Ok(Out { app, st, names, tcx, mangle, keys, refs, inits, vals, base_roots, ms, counts, ceval, garbage })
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
    base_statics: &[u32],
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
    let mut garbages = vec![];
    for o in outs {
        apps.push(o.app);
        cevals.push(o.ceval);
        named.push((o.tcx, o.mangle, o.keys));
        if let Some(g) = o.garbage {
            garbages.push(g);
        }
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
    // The entry wrapper is built after merge on this context, whose const evaluator has not run yet: take one shard's
    // scratch now so the remaining `N - 1` shards' const-eval Metal buffers + stacks can be reclaimed BEFORE merge!
    if let Some(c) = cevals.iter_mut().find(|c| !c.is_empty()) {
        cx.ceval = c.reuse();
    }
    let shard_buf_bytes: usize = apps
        .iter()
        .map(|a| {
            caps_bytes(Caps {
                ops: a.m.ops.len(),
                funcs: a.m.func_first_op.len(),
                blocks: a.m.block_first_op.len(),
            })
        })
        .sum();
    let sync_drop = need_sync_drop(cx.opt_policy().mid_opt.any(), cx.w.defs.len(), shard_buf_bytes);
    // The claims in order on one thread, the rodata strings merged on this one.
    let (claim_res, ro_res) = std::thread::scope(|sc| {
        let h = sc.spawn(|| -> R<Vec<u32>> {
            claim_order.pull(&pool);
            if claim_order.forms.len() != pool.claims.len() {
                return Err("lowering: a claim's canonical form was not set".into());
            }
            Ok(claim_order.positions())
        });
        let ro = merge::rodata(m, &apps);
        let claim = h.join().unwrap_or_else(|p| {
            let msg = super::panic_payload_str(&*p);
            if msg.is_empty() {
                Err("lowering: claim order panicked".into())
            } else {
                Err(format!("lowering: claim order panicked: {msg}"))
            }
        });
        (claim, ro)
    });
    let claim_pos = claim_res?;
    let ro = ro_res?;
    // Reclaim dead pre-merge allocations (`bm`, `pool`, `N - 1` `ceval` Metal buffers, any remaining `garbages`, and
    // non-kept `claim_order`) BEFORE `merge_for_arch` allocates the merged `ModuleBuf`!
    let (mut pool_opt, mut claim_order_opt, mut bm_opt) = (Some(pool), Some(claim_order), Some(bm));
    if sync_drop {
        let _s = trace::span("lower: free pre-merge scratch (sync)");
        struct SendDrop<T>(T);
        // SAFETY: exclusive owned values with no remaining references before `merge_for_arch`.
        unsafe impl<T> Send for SendDrop<T> {}
        let mut tasks: Vec<Mutex<Option<SendDrop<Box<dyn FnOnce()>>>>> =
            Vec::with_capacity(cevals.len() + garbages.len() + 3);
        for c in std::mem::take(&mut cevals) {
            if !c.is_empty() {
                tasks.push(Mutex::new(Some(SendDrop(Box::new(move || drop(c))))));
            }
        }
        for g in std::mem::take(&mut garbages) {
            tasks.push(Mutex::new(Some(SendDrop(Box::new(move || drop(g))))));
        }
        let bm_drop = bm_opt.take();
        let pool_drop = pool_opt.take();
        let co_drop = if keep_start.is_none() { claim_order_opt.take() } else { None };
        tasks.push(Mutex::new(Some(SendDrop(Box::new(move || drop((bm_drop, pool_drop, co_drop)))))));
        if tasks.len() >= 2 {
            concorde_cpu::shared_pool().for_each_claimed(tasks.len(), 1, |i| {
                if let Some(SendDrop(f)) = tasks[i].lock().unwrap_or_else(|e| e.into_inner()).take() {
                    f();
                }
            });
        } else {
            for t in tasks {
                if let Some(SendDrop(f)) = t.into_inner().unwrap_or_else(|e| e.into_inner()) {
                    f();
                }
            }
        }
    }
    drop(span);
    let span = trace::span("lower: merge write");
    let order = Order { roots: &root_pos, n_roots: n_roots as usize, claims: &claim_pos };
    // What `main` reaches, replayed from the shards' logs beside the merge's copy and data layout (it needs only where
    // each shard's functions went).
    let rest_ref = &rest;
    // On a prior lowering (`prior.rs`), what its functions reference comes from its logs, after the shards'.
    let prior = cx.prior.map(|p| &p.prior);
    let replay = move |shifts: &[Shift], n_funcs: usize| {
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
        let (reached, statics) =
            crate::refs::replay(n_funcs, start, base_statics, &lowered, &logs, |d| init_of.get(&d).copied());
        (reached, statics, init_of, lowered)
    };
    let is_x86 = cx.target.arch == concorde_load::Arch::X86_64;
    let (merged, (reached, statics, init_of, lowered)) =
        merge::merge_for_arch(m, Some(ctx), is_x86, base, &apps, &order, ro, opts.import_check, replay)?;
    let (shifts, slot_mf, merged_statics): (Vec<Shift>, Vec<u32>, FxMap<u32, u32>) =
        (merged.shifts, merged.slot_mf, merged.statics);
    let mut ext_calls = merged.ext_calls;
    if let Some(p) = prior {
        ext_calls = p.ext_calls.iter().copied().chain(ext_calls).collect();
    }
    let keep_ext = keep_start.as_ref().map(|_| ext_calls.clone());
    st.missing_imports = merged.missing.map(|h| (h, ext_calls, m.n_ops));
    drop(span);
    // On large graphs (`> 220k` defs or `>= 256 MiB` of shard Metal buffers), release all shard `ModuleBuf`s
    // synchronously in parallel across `shared_pool()` right after merge so `1–3 GiB` of GPU/heap memory is
    // reclaimed BEFORE symbol mangling, `concorde-opt`, and `concorde-codegen` allocate their buffers.
    let bm = if sync_drop {
        let _s = trace::span("lower: free shard modules (sync)");
        struct SendDrop<T>(T);
        // SAFETY: exclusive owned values (`Appendix`, `CxGarbage`, `ModuleBuf`) whose Metal buffers release
        // thread-safely and have no remaining references after merge completes (same invariant as `Dead`).
        unsafe impl<T> Send for SendDrop<T> {}
        let mut pairs: Vec<Mutex<Option<SendDrop<(Option<Appendix>, Option<crate::cx::CxGarbage>, Option<ModuleBuf>)>>>> =
            Vec::with_capacity(apps.len().max(garbages.len()) + 1);
        let mut a_it = std::mem::take(&mut apps).into_iter();
        let mut g_it = std::mem::take(&mut garbages).into_iter();
        loop {
            let a = a_it.next();
            let g = g_it.next();
            if a.is_none() && g.is_none() {
                break;
            }
            pairs.push(Mutex::new(Some(SendDrop((a, g, None)))));
        }
        if let Some(bm) = bm_opt.take() {
            pairs.push(Mutex::new(Some(SendDrop((None, None, Some(bm))))));
        }
        if pairs.len() >= 2 {
            concorde_cpu::shared_pool().for_each_claimed(pairs.len(), 1, |i| {
                let _ = pairs[i].lock().unwrap_or_else(|e| e.into_inner()).take();
            });
        } else {
            drop(pairs);
        }
        None
    } else {
        bm_opt.take()
    };
    let t_merge = t0.elapsed().as_secs_f64() * 1e3;
    // A static whose value is data has no initializer to run: the merge kept one shard's room, so every shard that gave
    // it room must have its value there (they all evaluate it the same way). Its initializer stays in the replay above:
    // what the value points at is what the initializer refers to.
    let mut val_of: FxMap<u32, bool> = FxMap::default();
    if let Some(sv) = &cx.static_vals {
        for &def in sv.keys() {
            val_of.insert(def, true);
        }
    }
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
    let mut names: Vec<(Names, Shift)> = Vec::with_capacity(rest.len());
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
        if !n.is_empty() {
            names.push((n, sh.clone()));
        }
        logs.push(refs);
        spans.push(s);
    }
    stubs.sort_by_key(|x| x.fid);
    st.stubs.extend(stubs);
    // The roots' ids, in the roots' order (mapped through hot/cold `slot_mf`).
    for (f, &p) in root_fids.iter_mut().zip(&root_pos) {
        if p != u32::MAX {
            *f = slot_mf[p as usize];
        }
    }
    st.root_fids.extend(root_fids);
    st.reachable = reached;
    st.stages = vec![
        ("  of which: shards (no rounds)", t_work),
        ("  of which: merge", t_merge - t_work),
        ("  of which: what main reaches (replayed)", t_reach - t_merge),
    ];
    // What a later lowering of the same world takes (`Opts::keep`): the claims' forms, the logs, the statics.
    let kept = match keep_start {
        Some((prefix, start_keys)) => {
            let forms: Vec<Vec<u32>> =
                claim_order_opt.as_ref().map_or_else(Vec::new, |co| co.forms.iter().map(|f| f.to_vec()).collect());
            let mut by_hash: FxMap<u64, Vec<u32>> = FxMap::default();
            for (g, f) in forms.iter().enumerate() {
                by_hash.entry(form_hash(f)).or_default().push(g as u32);
            }
            let claim_fid: Vec<u32> = (0..claim_pos.len() as u32)
                .map(|g| slot_mf[n_roots as usize + claim_pos[g as usize] as usize])
                .collect();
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
    let namer = Namer::new(named, shifts);
    let dead = Dead(cevals, apps, logs, spans, garbages, pool_opt, claim_order_opt, bm);
    if sync_drop {
        let _s = trace::span("lower: free the shards' scratch and logs (sync)");
        let Dead(cevals, apps, logs, spans, garbages, pool, claim_order, bm) = dead;
        struct SendDrop<T>(T);
        // SAFETY: `Dead` is `Send`; each slot exclusively owns disjoint shard teardown payloads.
        unsafe impl<T> Send for SendDrop<T> {}
        let mut tasks: Vec<Mutex<Option<SendDrop<Box<dyn FnOnce()>>>>> =
            Vec::with_capacity(cevals.len().max(logs.len()).max(spans.len()) + 2);
        let mut c_it = cevals.into_iter();
        let mut l_it = logs.into_iter();
        let mut s_it = spans.into_iter();
        loop {
            let c = c_it.next();
            let l = l_it.next();
            let s = s_it.next();
            if c.is_none() && l.is_none() && s.is_none() {
                break;
            }
            tasks.push(Mutex::new(Some(SendDrop(Box::new(move || drop((c, l, s)))))));
        }
        tasks.push(Mutex::new(Some(SendDrop(Box::new(move || drop((pool, apps, garbages, bm)))))));
        tasks.push(Mutex::new(Some(SendDrop(Box::new(move || drop(claim_order))))));
        if tasks.len() >= 2 {
            concorde_cpu::shared_pool().for_each_claimed(tasks.len(), 1, |i| {
                if let Some(SendDrop(f)) = tasks[i].lock().unwrap_or_else(|e| e.into_inner()).take() {
                    f();
                }
            });
        } else {
            for t in tasks {
                if let Some(SendDrop(f)) = t.into_inner().unwrap_or_else(|e| e.into_inner()) {
                    f();
                }
            }
        }
    } else {
        std::thread::spawn(move || {
            concorde_cpu::Qos::Utility.set_current();
            let _s = trace::span("lower: free the shards' scratch and modules");
            drop(dead);
        });
    }
    Ok(Lowered { names, inits, namer, kept })
}

/// The shards' interners with the instances each lowered (shard function id, key) and each shard's `Shift`: once
/// reachability + ICF determine the exact `kept` set, `Namer::name` mangles every kept function in parallel on
/// `concorde_cpu::shared_pool()` (zero OS thread spawns, full P-core priority) and drops each shard's interner in
/// parallel inside its worker.
pub(crate) struct Namer {
    shards: Vec<(NamerShard, Shift)>,
}

/// A shard's interner, its naming cache, the instances it lowered (shard id, key).
type NamerShard = (Tcx, crate::mangle::Cache, Vec<(u32, Key)>);

/// Symbols by merged function id.
type Symbols = Vec<(u32, Box<str>)>;

/// What naming reads besides a shard's interner and cache (`mangle::SymCx`): the tables every context shares, which
/// nothing writes while lowering runs.
#[derive(Clone)]
pub(crate) struct SymShared<'a> {
    f: &'a Facts,
    w: &'a World,
    prov: Provider<'a>,
    closures: Arc<FxMap<u32, (u32, u32)>>,
    typed: Arc<FxMap<u32, Arc<concorde_check::typed::TypedBody>>>,
    lazy: Option<Arc<concorde_check::remap::LazyBodies>>,
    on_demand: Option<Arc<concorde_check::on_demand::OnDemand>>,
    fn_once: u32,
    panic_handler: Option<u32>,
    user_krate: u32,
    sym_prefix: &'static str,
    crate_dis: Arc<[u64]>,
    sh: Arc<crate::shared::Shared>,
}

// SAFETY: read-only tables (see above); the provider's expander, arena and Metal context are only read.
unsafe impl Send for SymShared<'_> {}
unsafe impl Sync for SymShared<'_> {}

impl<'a> SymShared<'a> {
    pub(crate) fn of(cx: &Cx<'a>) -> SymShared<'a> {
        SymShared {
            f: cx.f,
            w: cx.w,
            prov: *cx.prov_ref(),
            closures: cx.sess.closures.clone(),
            typed: cx.sess.typed.clone(),
            lazy: cx.sess.lazy.clone(),
            on_demand: cx.sess.on_demand.clone(),
            fn_once: cx.sess.lang.fn_once,
            panic_handler: cx.panic_handler,
            user_krate: cx.user_krate,
            sym_prefix: cx.sym_prefix(),
            crate_dis: crate::mangle::build_crate_dis(&cx.libs, cx.prov_ref().refs.corpus.specs.len()).into(),
            sh: cx.sh.clone(),
        }
    }

    fn sym_cx<'b>(&'b self, tcx: &'b mut Tcx, mangle: &'b mut crate::mangle::Cache) -> crate::mangle::SymCx<'b, 'a> {
        crate::mangle::SymCx {
            tcx,
            mangle,
            f: self.f,
            w: self.w,
            prov: self.prov,
            closures: &self.closures,
            typed: &self.typed,
            lazy: self.lazy.as_deref(),
            on_demand: self.on_demand.as_deref(),
            fn_once: self.fn_once,
            panic_handler: self.panic_handler,
            user_krate: self.user_krate,
            sym_prefix: self.sym_prefix,
            crate_dis: &self.crate_dis,
            sh: &self.sh,
        }
    }

    /// Mangled symbols for every `(f, k)` in `keys` where `map_want(f)` yields `Some(merged_fid)`.
    fn name_with(
        &self,
        (tcx, mangle, keys): &mut NamerShard,
        map_want: impl Fn(u32) -> Option<u32>,
        mut emit: impl FnMut(u32, Box<str>),
    ) {
        let mut sc = self.sym_cx(tcx, mangle);
        for (f, k) in keys.iter() {
            if let Some(mf) = map_want(*f) {
                emit(mf, sc.symbol(k));
            }
        }
    }

    /// Mangled symbols for prior-lowering functions in `missing`, parallelized across `concorde_cpu::shared_pool()`
    /// using O(1) clones of frozen `base_tcx` and per-worker `mangle::Cache`.
    pub(crate) fn mangle_prior(
        &self,
        p: &crate::prior::OnPrior,
        base_tcx: &Tcx,
        missing: &[u32],
        names: &mut [Box<str>],
    ) {
        let _span = trace::span("lower: prior symbols");
        let pool = concorde_cpu::shared_pool();
        if missing.len() < 64 || pool.threads() <= 1 {
            let mut tcx = base_tcx.clone();
            let mut mangle = crate::mangle::Cache::default();
            let mut sc = self.sym_cx(&mut tcx, &mut mangle);
            for &f in missing {
                if let Some(k) = p.key_of(f, sc.tcx) {
                    names[f as usize] = sc.symbol(&k);
                }
            }
            return;
        }
        struct SyncPrior<'b>(&'b crate::prior::OnPrior, &'b Tcx);
        // SAFETY: `OnPrior::key_of` only reads immutable `OnPrior` tables; `base_tcx` is frozen (O(1) shared clone).
        unsafe impl Sync for SyncPrior<'_> {}
        let sp = SyncPrior(p, base_tcx);
        let sp_ref = &sp;
        const CHUNK: usize = 64;
        let n_chunks = missing.len().div_ceil(CHUNK);
        let next = AtomicUsize::new(0);
        let batches: Mutex<Vec<Symbols>> = Mutex::new(Vec::new());
        pool.run(&|_| {
            let mut tcx = sp_ref.1.clone();
            let mut mangle = crate::mangle::Cache::default();
            let mut out = Symbols::new();
            {
                let mut sc = self.sym_cx(&mut tcx, &mut mangle);
                loop {
                    let ci = next.fetch_add(1, Ordering::Relaxed);
                    if ci >= n_chunks {
                        break;
                    }
                    let lo = ci * CHUNK;
                    let hi = (lo + CHUNK).min(missing.len());
                    for &f in &missing[lo..hi] {
                        if let Some(k) = sp_ref.0.key_of(f, sc.tcx) {
                            out.push((f, sc.symbol(&k)));
                        }
                    }
                }
            }
            drop((tcx, mangle));
            if !out.is_empty() {
                batches.lock().unwrap_or_else(|e| e.into_inner()).push(out);
            }
        });
        for batch in batches.into_inner().unwrap_or_else(|e| e.into_inner()) {
            for (f, n) in batch {
                names[f as usize] = n;
            }
        }
    }
}

impl Namer {
    pub(super) fn new(shards: Vec<NamerShard>, shifts: Vec<Shift>) -> Namer {
        Namer { shards: shards.into_iter().zip(shifts).collect() }
    }

    /// Sets `names[f]` for every function `f` that `kept` marks, mangling all shards in parallel on
    /// `concorde_cpu::shared_pool()` directly into disjoint `names[mf]` slots (zero intermediate `Symbols` buffers,
    /// zero serial scatter, zero `Tcx::freeze()` overhead) and freeing shard interners, mangle caches, and key tables
    /// asynchronously on a `Qos::Utility` background thread.
    pub(crate) fn name(mut self, cx: &Cx, kept: &[bool], names: &mut [Box<str>]) {
        let _span = trace::span("lower: symbols of what the executable keeps");
        let shards = std::mem::take(&mut self.shards);
        if shards.is_empty() {
            return;
        }
        #[derive(Clone, Copy)]
        struct NamesPtr(*mut Box<str>, usize);
        // SAFETY: every shard's `NamerShard.2` contains strictly functions with `f >= base.funcs` that this shard
        // lowered, each assigned a unique disjoint merged function id `mf = shift.func(f)` by `merge.rs`.
        unsafe impl Send for NamesPtr {}
        unsafe impl Sync for NamesPtr {}
        impl NamesPtr {
            #[inline]
            fn len(self) -> usize {
                self.1
            }
            #[inline]
            unsafe fn set(self, idx: usize, sym: Box<str>) {
                // SAFETY: caller guarantees `idx < self.1` and exclusive disjoint ownership of `idx`.
                unsafe { *self.0.add(idx) = sym };
            }
        }
        let names_ptr = NamesPtr(names.as_mut_ptr(), names.len());
        let sync_drop = need_sync_drop(cx.opt_policy().mid_opt.any(), cx.w.defs.len(), 0);
        let shared = SymShared::of(cx);
        let pool = concorde_cpu::shared_pool();
        let total_keys: usize = shards.iter().map(|s| s.0.2.len()).sum();

        // Free shard interners, mangle caches, and key tables off the critical path when `!sync_drop`.
        #[allow(dead_code)]
        struct DeadShards(Vec<(NamerShard, Shift)>);
        // SAFETY: `dead_vec` is exclusively owned and no references remain after parallel naming completes.
        unsafe impl Send for DeadShards {}

        let dead_vec = if total_keys >= 8192 && pool.threads() >= 2 {
            // Large builds (`rustc-main`, `selfhost`, `bevy`): freeze each shard's `Tcx` + filter kept `(mf, key_idx)`
            // in parallel, then dispatch `256`-key dynamic chunks across `shared_pool()` so all P-cores share the
            // heaviest shards evenly with zero single-shard straggler stalls while reusing one world-invariant
            // `mangle::Cache` per worker thread.
            let mut ranked = shards;
            ranked.sort_unstable_by(|a, b| b.0.2.len().cmp(&a.0.2.len()));
            let n_sh = ranked.len();
            let mut kept_lists: Vec<Vec<(u32, u32)>> = (0..n_sh).map(|_| Vec::new()).collect();
            #[derive(Clone, Copy)]
            struct ShardPtr(*mut (NamerShard, Shift));
            #[derive(Clone, Copy)]
            struct KeptPtr(*mut Vec<(u32, u32)>);
            // SAFETY: each worker accesses a disjoint shard index `i` during parallel freeze+filter.
            unsafe impl Send for ShardPtr {}
            unsafe impl Sync for ShardPtr {}
            unsafe impl Send for KeptPtr {}
            unsafe impl Sync for KeptPtr {}
            impl ShardPtr {
                #[inline]
                unsafe fn get_mut(self, i: usize) -> &'static mut (NamerShard, Shift) {
                    // SAFETY: caller guarantees `i < n_sh` and disjoint ownership for duration of closure.
                    unsafe { &mut *self.0.add(i) }
                }
            }
            impl KeptPtr {
                #[inline]
                unsafe fn set(self, i: usize, v: Vec<(u32, u32)>) {
                    // SAFETY: caller guarantees `i < n_sh` and disjoint ownership.
                    unsafe { *self.0.add(i) = v };
                }
            }
            let sp = ShardPtr(ranked.as_mut_ptr());
            let kp = KeptPtr(kept_lists.as_mut_ptr());
            pool.for_each_claimed(n_sh, 1, |i| {
                // SAFETY: `i < n_sh` is claimed exclusively by this worker.
                let ((tcx, _, keys), shift) = unsafe { sp.get_mut(i) };
                tcx.freeze();
                let mut out = Vec::new();
                for (ki, (f, _)) in keys.iter().enumerate() {
                    let mf = shift.func(*f);
                    if (mf as usize) < names_ptr.len() && kept.get(mf as usize) == Some(&true) {
                        out.push((mf, ki as u32));
                    }
                }
                // SAFETY: `i < n_sh` is claimed exclusively by this worker.
                unsafe { kp.set(i, out) };
            });

            const CHUNK: usize = 256;
            let mut order: Vec<usize> = (0..n_sh).filter(|&i| !kept_lists[i].is_empty()).collect();
            order.sort_unstable_by(|&a, &b| kept_lists[b].len().cmp(&kept_lists[a].len()));
            let mut work: Vec<(u32, u32, u32)> = Vec::new();
            for s in order {
                let len = kept_lists[s].len();
                let mut lo = 0usize;
                while lo < len {
                    let hi = (lo + CHUNK).min(len);
                    work.push((s as u32, lo as u32, hi as u32));
                    lo = hi;
                }
            }
            if !work.is_empty() {
                struct FrozenShards<'b>(&'b [(NamerShard, Shift)]);
                // SAFETY: every shard's `Tcx` was frozen above (O(1) shared `Arc` clone) and `keys` is read-only.
                unsafe impl Sync for FrozenShards<'_> {}
                let fsh = FrozenShards(&ranked);
                let fsh_ref = &fsh;
                let kept_ref = &kept_lists;
                let work_ref = &work;
                let next = AtomicUsize::new(0);
                pool.run(&|_| {
                    let mut mangle = crate::mangle::Cache::default();
                    let mut cur_shard = u32::MAX;
                    let mut cur_tcx: Option<Tcx> = None;
                    loop {
                        let wi = next.fetch_add(1, Ordering::Relaxed);
                        if wi >= work_ref.len() {
                            break;
                        }
                        let (si, lo, hi) = work_ref[wi];
                        let sh = &fsh_ref.0[si as usize].0;
                        if si != cur_shard {
                            cur_tcx = Some(sh.0.clone());
                            cur_shard = si;
                        }
                        let tcx = cur_tcx.as_mut().unwrap();
                        let mut sc = shared.sym_cx(tcx, &mut mangle);
                        for &(mf, ki) in &kept_ref[si as usize][lo as usize..hi as usize] {
                            let sym = sc.symbol(&sh.2[ki as usize].1);
                            // SAFETY: `mf < names_ptr.len()` and kept merged function ids are strictly disjoint.
                            unsafe { names_ptr.set(mf as usize, sym) };
                        }
                    }
                    drop((cur_tcx, mangle));
                });
            }
            drop(kept_lists);
            if sync_drop {
                let slots: Vec<Mutex<Option<(NamerShard, Shift)>>> =
                    ranked.into_iter().map(|s| Mutex::new(Some(s))).collect();
                pool.for_each_claimed(slots.len(), 1, |i| {
                    let _ = slots[i].lock().unwrap_or_else(|e| e.into_inner()).take();
                });
                return;
            }
            ranked
        } else {
            let mut ranked = shards;
            ranked.sort_unstable_by(|a, b| b.0.2.len().cmp(&a.0.2.len()));
            let slots: Vec<Mutex<Option<(NamerShard, Shift)>>> =
                ranked.into_iter().map(|s| Mutex::new(Some(s))).collect();
            pool.for_each_claimed(slots.len(), 1, |i| {
                let (mut sh, shift) = {
                    let mut g = slots[i].lock().unwrap_or_else(|e| e.into_inner());
                    let Some(pair) = g.take() else { return };
                    pair
                };
                shared.name_with(
                    &mut sh,
                    |f| {
                        let mf = shift.func(f);
                        ((mf as usize) < names_ptr.len() && kept.get(mf as usize) == Some(&true)).then_some(mf)
                    },
                    |mf, sym| {
                        // SAFETY: `mf < names_ptr.len()` and lowered merged function ids are strictly disjoint across shards.
                        unsafe { names_ptr.set(mf as usize, sym) };
                    },
                );
                if !sync_drop {
                    *slots[i].lock().unwrap_or_else(|e| e.into_inner()) = Some((sh, shift));
                }
            });
            if sync_drop {
                return;
            }
            let mut v = Vec::with_capacity(slots.len());
            for slot in slots {
                if let Some(pair) = slot.into_inner().unwrap_or_else(|e| e.into_inner()) {
                    v.push(pair);
                }
            }
            v
        };
        let dead = DeadShards(dead_vec);
        let _ = std::thread::Builder::new().name("concorde-lower-drop-namer".into()).spawn(move || {
            concorde_cpu::Qos::Utility.set_current();
            drop(dead);
        });
    }
}

impl Drop for Namer {
    fn drop(&mut self) {
        let shards = std::mem::take(&mut self.shards);
        if shards.len() >= 2 && !std::thread::panicking() {
            let slots: Vec<Mutex<Option<(NamerShard, Shift)>>> = shards.into_iter().map(|s| Mutex::new(Some(s))).collect();
            concorde_cpu::shared_pool().for_each_claimed(slots.len(), 2, |i| {
                let _ = slots[i].lock().unwrap_or_else(|e| e.into_inner()).take();
            });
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
    /// Background incremental pull while shards are running: only merges once enough new claims have accumulated
    /// (`>= max(4096, sorted.len() / 4)`), avoiding hundreds of quadratic `O(N)` full-vector merges every 1 ms.
    pub(super) fn pull_batch(&mut self, pool: &Pool) {
        let avail = pool.claims.len().saturating_sub(self.forms.len());
        if avail >= (self.sorted.len() / 4).max(4096) {
            self.pull(pool);
        }
    }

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
