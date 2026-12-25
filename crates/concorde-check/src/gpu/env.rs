//! Param envs for every def at once, before any body is checked (`docs/TYPES.md`, "Param envs ahead of time").
//!
//! A def's env (`Solver::env_clauses`) is the elaborated where-clauses of the defs on its `World::generics_parent` chain
//! (at most 8), and only some defs add clauses: traits (`Self: Trait`) and defs with predicate rows that become clauses.
//! So the env is a function of the chain's *contributors*: two defs with the same contributor list have the same clause list,
//! clause for clause. Pass 1 (a table pass, one thread per def) computes each def's contributor list; pass 2 builds one
//! clause list per distinct list (one solver call per list instead of per body) and interns the types into the base
//! interner; `install` puts the table on the `World`, so every `Solver::new` starts with it and `Chk::new` only
//! looks envs up.

use super::import::{Import, Memo};
use concorde_resolve::consts::dk;
use concorde_ty::consts::{CONST_TAG, NONE, UNSET, pk, tk};
use concorde_ty::solve_cpu::goal::Clause;
use concorde_ty::solve_cpu::tcx::FxMap;
use concorde_ty::solve_cpu::{Solver, Tcx, World};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, OnceLock};
use std::time::Instant;

/// `Solver::env_clauses` walks at most this many defs up the `generics_parent` chain.
pub const CHAIN: usize = 8;

/// Whether `d` adds clauses to the envs at and below it.
pub fn contributes(w: &World, tcx: &Tcx, d: u32) -> bool {
    if w.kind(d) == dk::TRAIT {
        return true;
    }
    if d as usize >= w.pred_first.len() {
        return false;
    }
    w.preds_of(d).iter().any(|pr| {
        pr.tags & (pk::TAG_PRED | pk::TAG_BOUND) != 0
            && !pr.neg
            && match pr.kind {
                pk::TRAIT => pr.a != 0,
                pk::PROJ => tcx.ent(pr.a)[0] == tk::ALIAS_PROJ,
                _ => false,
            }
    })
}

/// The contributors on `d`'s chain (innermost first), as `Solver::env_clauses` would visit them.
pub fn key(w: &World, contrib: &[bool], d: u32) -> ([u32; CHAIN], usize) {
    let (mut k, mut n) = ([NONE; CHAIN], 0);
    let mut x = d;
    for _ in 0..CHAIN {
        if x == NONE {
            break;
        }
        if contrib.get(x as usize).copied().unwrap_or(false) {
            k[n] = x;
            n += 1;
        }
        x = w.generics_parent(x);
    }
    (k, n)
}

#[derive(Default, Debug, Clone)]
pub struct EnvStats {
    pub defs: usize,
    pub contributors: usize,
    pub envs: usize,
    pub clauses: usize,
    pub max_clauses: usize,
    pub types_added: usize,
    pub keys_ms: f64,
    pub build_ms: f64,
}

pub struct EnvTable {
    pub envs: Vec<Vec<Clause>>,
    pub env_of: FxMap<u32, u32>,
    /// Precomputed [`concorde_ty::solve_cpu::solver::hash_env_table`] fingerprint so all check workers and
    /// `env::install` share it in O(1) without re-hashing every clause per worker.
    pub tag: u64,
    pub stats: EnvStats,
}

impl EnvTable {
    /// The table as a solver reads it (`Solver::with_envs`).
    pub fn view(&self) -> concorde_ty::solve_cpu::EnvTable<'_> {
        concorde_ty::solve_cpu::EnvTable { envs: &self.envs, env_of: &self.env_of, tag: self.tag }
    }
}

/// Builds the envs of `defs` on `threads` scoped threads and moves the resulting interner into `tcx`.
pub fn build(w: &World, tcx: &mut Tcx, defs: &[u32], threads: usize) -> EnvTable {
    let (new_tcx, tab) = build_beside(w, tcx, defs, threads);
    *tcx = new_tcx;
    tab
}

/// `build` without changing `base`: the types go into a copy of it (made beside the workers), which is returned. Every
/// solver of the copy may read the table (`Solver::with_envs`); solvers of `base` meanwhile build the envs they need
/// themselves. The copy is the interner `build` would have left.
pub fn build_beside(w: &World, base: &Tcx, defs: &[u32], threads: usize) -> (Tcx, EnvTable) {
    let out = Mutex::new(None);
    build_beside_then(w, base, defs, threads, &|| false, &|tcx, t| {
        *out.lock().unwrap_or_else(|e| e.into_inner()) = Some((tcx, t))
    });
    out.into_inner().unwrap_or_else(|e| e.into_inner()).expect("the env table")
}

/// `build_beside`, the interner and table handed to `publish` on the thread that finishes them, as soon as they are
/// made (the call returns once the other threads are gone too). While `low` says so, the workers run at the utility
/// class (they look between their blocks of envs), so that they take only cores the caller's threads leave idle.
///
/// With the check running beside on every core, each hand-over between threads here waited for a core (2-3 ms each
/// at load 15): so the workers take their envs in blocks (in env order, so that `fresh_clauses` still holds) rather
/// than every `threads`-th one, the last worker to finish imports, those that finished earlier wait for the import
/// and then rewrite the workers' clauses with it (the importer too, so that none of them has to be scheduled), and
/// whoever rewrites the last part assembles the table and publishes it.
pub fn build_beside_then(
    w: &World,
    base: &Tcx,
    defs: &[u32],
    threads: usize,
    low: &(dyn Fn() -> bool + Sync),
    publish: &(dyn Fn(Tcx, EnvTable) + Sync),
) {
    let t0 = Instant::now();
    let keys = keys_of(w, base, defs, threads);
    let keys_ms = t0.elapsed().as_secs_f64() * 1e3;
    let t1 = Instant::now();
    let (reps, n) = (&keys.reps[..], keys.reps.len());
    let (n0, p0) = (base.n_ents(), base.pool_len());
    // Envs claimed in LPT order (heaviest defs first, single-env steps for the head, blocks of 4 for the tail) so
    // huge `rustc_middle` traits/impls never land on a single straggler worker at the end. Original `reps` indices
    // are stored in `idx` -> `owner[i]`, keeping `import_clause`, `dst` type IDs, and `EnvTable` 100% bit-exact.
    const HEAD_SINGLE: usize = 256;
    const TAIL_BLOCK: usize = 4;
    let threads = threads.clamp(1, n.div_ceil(TAIL_BLOCK).max(1));
    if n == 0 {
        let mut dst = base.clone();
        dst.freeze();
        let stats = EnvStats {
            defs: defs.len(),
            contributors: keys.contributors,
            keys_ms,
            build_ms: t1.elapsed().as_secs_f64() * 1e3,
            ..Default::default()
        };
        let tag = concorde_ty::solve_cpu::solver::hash_env_table(&[]);
        publish(dst, EnvTable { envs: Vec::new(), env_of: keys.env_of, tag, stats });
        return;
    }
    if threads == 1 {
        let span = concorde_cpu::trace::span("param envs: inline");
        let mut class = low().then(|| concorde_cpu::Qos::Utility.set_current());
        let mut s = Solver::new(w, base.clone());
        let mut raw_envs: Vec<Vec<Clause>> = Vec::with_capacity(n);
        for &d in reps {
            if let Some(c) = class.filter(|_| !low()) {
                c.unwrap_or(concorde_cpu::Qos::Default).set_current();
                class = None;
            }
            raw_envs.push(s.env_clauses(d));
        }
        if let Some(c) = class {
            c.unwrap_or(concorde_cpu::Qos::Default).set_current();
        }
        let (tcx, rest) = s.split_tcx();
        drop(rest);
        let fresh = fresh_clauses(&raw_envs, n0 as u32, p0 as u32, tcx.n_ents(), tcx.pool_len());
        let mut dst = base.clone();
        if fresh.idx.is_empty() {
            // Every clause already uses base type/list IDs (< n0 / < p0): skip Import + rewrite completely.
            drop(tcx);
            dst.freeze();
        } else {
            let mut im = Import::new(&tcx, n0, p0);
            for (j, env) in raw_envs.iter().enumerate() {
                for &c in fresh.of(j) {
                    import_clause(&mut im, &mut dst, env[c as usize]);
                }
            }
            dst.freeze();
            let memo = im.into_memo();
            // Free the worker interner before rewriting `raw_envs` (peak RSS).
            drop(tcx);
            if !memo.is_empty() {
                for e in &mut raw_envs {
                    for c in e.iter_mut() {
                        *c = imported_clause(&memo, *c);
                    }
                }
            }
        }
        let envs = raw_envs;
        let stats = EnvStats {
            defs: defs.len(),
            contributors: keys.contributors,
            envs: envs.len(),
            clauses: envs.iter().map(|e| e.len()).sum(),
            max_clauses: envs.iter().map(|e| e.len()).max().unwrap_or(0),
            types_added: dst.n_ents() - n0,
            keys_ms,
            build_ms: t1.elapsed().as_secs_f64() * 1e3,
        };
        let tag = concorde_ty::solve_cpu::solver::hash_env_table(&envs);
        drop(span);
        publish(dst, EnvTable { envs, env_of: keys.env_of, tag, stats });
        return;
    }
    // LPT schedule by predicate count along `generics_parent` (fast O(1) heuristic: own preds + trait bonus + parent
    // preds) so the heaviest clause elaborations start immediately on turn 0 instead of straggling at the tail.
    let order: Option<Vec<u32>> = if n > threads * TAIL_BLOCK {
        let mut ord: Vec<u32> = (0..n as u32).collect();
        let mut weights: Vec<u32> = Vec::with_capacity(n);
        for &d in reps {
            let mut wt = if (d as usize) < w.pred_count.len() { w.pred_count[d as usize] } else { 0 };
            if w.kind(d) == dk::TRAIT {
                wt = wt.saturating_add(8);
            }
            let p = w.generics_parent(d);
            if p != NONE && (p as usize) < w.pred_count.len() {
                wt = wt.saturating_add(w.pred_count[p as usize]);
            }
            weights.push(wt);
        }
        ord.sort_unstable_by(|&a, &b| weights[b as usize].cmp(&weights[a as usize]).then_with(|| a.cmp(&b)));
        Some(ord)
    } else {
        None
    };
    let order = order.as_deref();
    let next = AtomicUsize::new(0);
    let left = AtomicUsize::new(threads);
    let slots: Vec<Mutex<Option<Part>>> = (0..threads).map(|_| Mutex::new(None)).collect();
    let copy: OnceLock<Mutex<Option<Tcx>>> = OnceLock::new();
    // The import's result: each worker's `(envs, optional memo)`, each env's `(part, index in it)`, and `dst`.
    // Worker `Tcx` clones, `FreshClauses`, and `idx` are freed immediately after serial import, before `rewrite`.
    let imported: OnceLock<Imported> = OnceLock::new();
    let gate = (Mutex::new(false), Condvar::new());
    let (jobs, done) = (AtomicUsize::new(0), AtomicUsize::new(0));
    let mine: Vec<Mutex<Option<Vec<Vec<Clause>>>>> = (0..threads).map(|_| Mutex::new(None)).collect();
    let env_of = Mutex::new(Some(keys.env_of));
    let contributors = keys.contributors;
    // (A panic on a worker lets the others go: the caller then has no table.)
    struct Open<'g>(&'g (Mutex<bool>, Condvar));
    impl Drop for Open<'_> {
        fn drop(&mut self) {
            if std::thread::panicking() {
                *self.0.0.lock().unwrap_or_else(|e| e.into_inner()) = true;
                self.0.1.notify_all();
            }
        }
    }
    let rewrite = |imp: &Imported| {
        loop {
            let t = jobs.fetch_add(1, Ordering::Relaxed);
            if t >= threads {
                break;
            }
            let _s = concorde_cpu::trace::span("param envs: rewrite");
            let (mut envs, memo) = imp.work[t].lock().unwrap().take().expect("an env part");
            if let Some(im) = memo {
                if !im.is_empty() {
                    for e in &mut envs {
                        for c in e.iter_mut() {
                            *c = imported_clause(&im, *c);
                        }
                    }
                }
                // Free this worker's import memo (`tys` + `args` + `lists`) before `publish`.
                drop(im);
            }
            *mine[t].lock().unwrap() = Some(envs);
            if done.fetch_add(1, Ordering::AcqRel) + 1 < threads {
                continue;
            }
            // The last part: assemble the table in env order and free temporary ownership arrays before `publish`.
            let mut parts: Vec<Vec<Vec<Clause>>> = mine.iter().map(|m| m.lock().unwrap().take().unwrap()).collect();
            let owner = imp.owner.lock().unwrap().take().expect("the import's owner map");
            let envs: Vec<Vec<Clause>> =
                owner.iter().map(|&(t, j)| std::mem::take(&mut parts[t as usize][j as usize])).collect();
            drop(owner);
            drop(parts);
            let dst = imp.dst.lock().unwrap().take().expect("the import's destination");
            let stats = EnvStats {
                defs: defs.len(),
                contributors,
                envs: envs.len(),
                clauses: envs.iter().map(|e| e.len()).sum(),
                max_clauses: envs.iter().map(|e| e.len()).max().unwrap_or(0),
                types_added: dst.n_ents() - n0,
                keys_ms,
                build_ms: t1.elapsed().as_secs_f64() * 1e3,
            };
            let env_of = env_of.lock().unwrap().take().unwrap_or_default();
            let tag = concorde_ty::solve_cpu::solver::hash_env_table(&envs);
            publish(dst, EnvTable { envs, env_of, tag, stats });
        }
    };
    let base_frozen = base.is_frozen();
    std::thread::scope(|sc| {
        if !base_frozen {
            sc.spawn(|| {
                let _s = concorde_cpu::trace::span("param envs: copy the interner");
                let _ = copy.set(Mutex::new(Some(base.clone())));
            });
        }
        let est_per_worker = n.div_ceil(threads);
        for t in 0..threads {
            let (next, left, slots, copy, imported, gate, rewrite) =
                (&next, &left, &slots, &copy, &imported, &gate, &rewrite);
            sc.spawn(move || {
                let _open = Open(gate);
                let span = concorde_cpu::trace::span("param envs: worker");
                let mut class = low().then(|| concorde_cpu::Qos::Utility.set_current());
                let mut s = Solver::new(w, base.clone());
                let (mut envs, mut idx) = (Vec::with_capacity(est_per_worker), Vec::with_capacity(est_per_worker));
                loop {
                    let cur = next.load(Ordering::Relaxed);
                    if cur >= n {
                        break;
                    }
                    let step = if cur < HEAD_SINGLE { 1 } else { TAIL_BLOCK };
                    let b = next.fetch_add(step, Ordering::Relaxed);
                    if b >= n {
                        break;
                    }
                    let hi = (b + step).min(n);
                    for pos in b..hi {
                        let orig_i = order.map_or(pos as u32, |o| o[pos]);
                        if let Some(c) = class.filter(|_| !low()) {
                            // Promote off E-cores immediately when type checking starts instead of finishing a block.
                            c.unwrap_or(concorde_cpu::Qos::Default).set_current();
                            class = None;
                        }
                        envs.push(s.env_clauses(reps[orig_i as usize]));
                        idx.push(orig_i);
                    }
                }
                if let Some(c) = class {
                    c.unwrap_or(concorde_cpu::Qos::Default).set_current();
                }
                // (The solver's caches are freed now, before the table is published: the check's workers then copy its
                // interner into memory the allocator has at hand. Freed after, each copy took 0.8 ms instead of 0.2.)
                let (tcx, rest) = s.split_tcx();
                drop(rest);
                let fresh = fresh_clauses(&envs, n0 as u32, p0 as u32, tcx.n_ents(), tcx.pool_len());
                // Drop `tcx` immediately on workers that interned zero fresh types/lists instead of holding it
                // across the barrier until all other workers finish and serial import completes.
                let tcx = (!fresh.idx.is_empty()).then_some(tcx);
                *slots[t].lock().unwrap() = Some(Part { tcx, envs, fresh, idx });
                drop(span);
                if left.fetch_sub(1, Ordering::AcqRel) == 1 {
                    // The last worker: every part is in.
                    let span = concorde_cpu::trace::span("param envs: import (serial)");
                    let parts: Vec<Part> =
                        slots.iter().map(|x| x.lock().unwrap().take().expect("an env part")).collect();
                    let mut owner = vec![(0u32, 0u32); n];
                    for (t, p) in parts.iter().enumerate() {
                        for (j, &i) in p.idx.iter().enumerate() {
                            owner[i as usize] = (t as u32, j as u32);
                        }
                    }
                    let mut dst = if base_frozen {
                        base.clone()
                    } else {
                        copy.wait().lock().unwrap().take().expect("the interner copy")
                    };
                    // Skip allocating `Import` flat maps for workers whose clauses reference zero fresh types/lists.
                    let mut ims: Vec<Option<Import>> =
                        parts.iter().map(|p| p.tcx.as_ref().map(|t| Import::new(t, n0, p0))).collect();
                    for &(t, j) in &owner {
                        let p = &parts[t as usize];
                        let fresh_c = p.fresh.of(j as usize);
                        if fresh_c.is_empty() {
                            continue;
                        }
                        let im = ims[t as usize].as_mut().expect("worker with fresh clauses has Import");
                        let env = &p.envs[j as usize];
                        for &c in fresh_c {
                            import_clause(im, &mut dst, env[c as usize]);
                        }
                    }
                    // Freeze `dst` in-place (moves `own` maps without deep-cloning them, and isolates a fresh
                    // `SharedGoalCache` whenever `base_ents`/`base_pool` grew so pre-switchover workers on `base`
                    // never see post-env type IDs while all post-switchover workers share one `SharedGoalCache`).
                    dst.freeze();
                    let memos: Vec<Option<Memo>> = ims.into_iter().map(|im| im.map(Import::into_memo)).collect();
                    // Immediately free all worker `Tcx` clones, `FreshClauses`, and `idx` vectors before `rewrite`
                    // and `publish` so peak RSS drops before type-check workers clone `dst`.
                    let work: Vec<Mutex<Option<(Vec<Vec<Clause>>, Option<Memo>)>>> = parts
                        .into_iter()
                        .zip(memos)
                        .map(|(p, memo)| Mutex::new(Some((p.envs, memo))))
                        .collect();
                    let _ = imported.set(Imported {
                        work,
                        owner: Mutex::new(Some(owner)),
                        dst: Mutex::new(Some(dst)),
                    });
                    drop(span);
                    *gate.0.lock().unwrap() = true;
                    gate.1.notify_all();
                } else {
                    let _s = concorde_cpu::trace::span("param envs: wait for the import");
                    let mut g = gate.0.lock().unwrap();
                    while !*g {
                        g = gate.1.wait(g).unwrap();
                    }
                }
                if let Some(imp) = imported.get() {
                    rewrite(imp);
                }
            });
        }
    });
}

/// The envs of `defs`: which def's env each one's is (`env_of`, into `reps`), one def per distinct env (`reps`, in the
/// order of `defs`), and how many defs contribute.
struct Keys {
    env_of: FxMap<u32, u32>,
    reps: Vec<u32>,
    contributors: usize,
}

fn keys_of(w: &World, base: &Tcx, defs: &[u32], threads: usize) -> Keys {
    if defs.len().saturating_mul(CHAIN * 4) < w.defs.len() {
        return keys_of_sparse(w, base, defs);
    }
    keys_of_dense(w, base, defs, threads)
}

/// Sparse `keys_of`: walks only the `<= CHAIN`-deep `generics_parent` chains of `defs`, avoiding a full ~220k-def
/// `contributes` scan and ~1.4 MB `by_first` allocation on small crates (`build.rs`) and on-demand builds.
fn keys_of_sparse(w: &World, base: &Tcx, defs: &[u32]) -> Keys {
    let _span = concorde_cpu::trace::span("param envs: keys (sparse)");
    let mut contrib: FxMap<u32, bool> = FxMap::with_capacity_and_hasher(defs.len() * 2, Default::default());
    let mut reps: Vec<u32> = Vec::new();
    let mut env_of = FxMap::with_capacity_and_hasher(defs.len(), Default::default());
    let mut by_first: FxMap<u32, u32> = FxMap::with_capacity_and_hasher(defs.len(), Default::default());
    for &d in defs {
        let (mut x, mut first) = (d, NONE);
        for _ in 0..CHAIN {
            if x == NONE {
                break;
            }
            if first == NONE && *contrib.entry(x).or_insert_with(|| contributes(w, base, x)) {
                first = x;
            }
            x = w.generics_parent(x);
        }
        if first != NONE && x != NONE {
            return keys_hashed_sparse(w, base, &mut contrib, defs);
        }
        let e = *by_first.entry(first).or_insert_with(|| {
            reps.push(d);
            reps.len() as u32 - 1
        });
        env_of.insert(d, e);
    }
    let contributors = contrib.values().filter(|&&c| c).count();
    Keys { env_of, reps, contributors }
}

/// Fallback for `keys_of_sparse` when a def's chain exceeds `CHAIN` above its innermost contributor.
fn keys_hashed_sparse(w: &World, base: &Tcx, contrib: &mut FxMap<u32, bool>, defs: &[u32]) -> Keys {
    let mut index: FxMap<([u32; CHAIN], usize), u32> = FxMap::default();
    let mut reps: Vec<u32> = Vec::new();
    let mut env_of = FxMap::with_capacity_and_hasher(defs.len(), Default::default());
    for &d in defs {
        let (mut k, mut n) = ([NONE; CHAIN], 0);
        let mut x = d;
        for _ in 0..CHAIN {
            if x == NONE {
                break;
            }
            if *contrib.entry(x).or_insert_with(|| contributes(w, base, x)) {
                k[n] = x;
                n += 1;
            }
            x = w.generics_parent(x);
        }
        let e = *index.entry((k, n)).or_insert_with(|| {
            reps.push(d);
            reps.len() as u32 - 1
        });
        env_of.insert(d, e);
    }
    let contributors = contrib.values().filter(|&&c| c).count();
    Keys { env_of, reps, contributors }
}

fn keys_of_dense(w: &World, base: &Tcx, defs: &[u32], threads: usize) -> Keys {
    let span = concorde_cpu::trace::span("param envs: contributors");
    let n_defs = w.defs.len();
    let pieces = if n_defs >= 32_768 && threads > 1 { threads.clamp(1, 4) } else { 1 };
    let (contrib, contributors) = if pieces == 1 {
        let mut c = Vec::with_capacity(n_defs);
        let mut count = 0usize;
        for d in 0..n_defs as u32 {
            let v = contributes(w, base, d);
            count += usize::from(v);
            c.push(v);
        }
        (c, count)
    } else {
        let mut c = vec![false; n_defs];
        let per = n_defs.div_ceil(pieces);
        let count: usize = std::thread::scope(|sc| {
            let mut it = c.chunks_mut(per).enumerate();
            let first = it.next().unwrap();
            let hs: Vec<_> = it
                .map(|(p, chunk)| {
                    sc.spawn(move || {
                        let base_d = (p * per) as u32;
                        let mut cnt = 0usize;
                        for (i, slot) in chunk.iter_mut().enumerate() {
                            let v = contributes(w, base, base_d + i as u32);
                            *slot = v;
                            cnt += usize::from(v);
                        }
                        cnt
                    })
                })
                .collect();
            let base_d = (first.0 * per) as u32;
            let mut total = 0usize;
            for (i, slot) in first.1.iter_mut().enumerate() {
                let v = contributes(w, base, base_d + i as u32);
                *slot = v;
                total += usize::from(v);
            }
            for h in hs {
                total += h.join().expect("keys_of_dense contributors thread");
            }
            total
        });
        (c, count)
    };
    drop(span);
    let _span = concorde_cpu::trace::span("param envs: keys");
    let mut reps: Vec<u32> = Vec::with_capacity(contributors.min(defs.len()) + 1);
    let mut env_of = FxMap::with_capacity_and_hasher(defs.len() + (defs.len() >> 2), Default::default());
    // When a def's whole chain is within `CHAIN`, its contributor list is its innermost contributor's (whose chain is
    // the rest of it), or empty: an env is named by that contributor (by `contrib.len()` for none) without hashing the
    // lists. A contributor on a chain `CHAIN` cuts short (none in std) makes every list hashed.
    let innermost = |d: u32| {
        let (mut x, mut first) = (d, None);
        for _ in 0..CHAIN {
            if x == NONE {
                break;
            }
            if first.is_none() && contrib.get(x as usize).copied().unwrap_or(false) {
                first = Some(x as usize);
            }
            x = w.generics_parent(x);
        }
        match first {
            None => Some(contrib.len()),
            Some(f) => (x == NONE).then_some(f),
        }
    };
    let mut by_first = vec![u32::MAX; contrib.len() + 1];
    for &d in defs {
        let Some(x) = innermost(d) else {
            // (A chain longer than `CHAIN` above its innermost contributor: the lists, hashed.)
            return keys_hashed(w, &contrib, defs, contributors);
        };
        let e = match by_first[x] {
            u32::MAX => {
                reps.push(d);
                by_first[x] = reps.len() as u32 - 1;
                reps.len() as u32 - 1
            }
            e => e,
        };
        env_of.insert(d, e);
    }
    Keys { env_of, reps, contributors }
}

/// `keys_of` by the contributor lists themselves.
fn keys_hashed(w: &World, contrib: &[bool], defs: &[u32], contributors: usize) -> Keys {
    let mut index: FxMap<([u32; CHAIN], usize), u32> =
        FxMap::with_capacity_and_hasher(contributors.min(defs.len()) + 1, Default::default());
    let mut reps: Vec<u32> = Vec::with_capacity(contributors.min(defs.len()) + 1);
    let mut env_of = FxMap::with_capacity_and_hasher(defs.len() + (defs.len() >> 2), Default::default());
    for &d in defs {
        let k = key(w, contrib, d);
        let e = *index.entry(k).or_insert_with(|| {
            reps.push(d);
            reps.len() as u32 - 1
        });
        env_of.insert(d, e);
    }
    Keys { env_of, reps, contributors }
}

/// What the last env worker's import made: every worker's `(envs, optional memo)` (with worker `Tcx`/`FreshClauses`/
/// `idx` already freed), each env's `(part, index in the part)` in env order, and the destination interner.
struct Imported {
    /// (Each taken by whoever rewrites it; `None` memo skips rewriting completely when a worker had 0 fresh clauses.)
    work: Vec<Mutex<Option<(Vec<Vec<Clause>>, Option<Memo>)>>>,
    owner: Mutex<Option<Vec<(u32, u32)>>>,
    dst: Mutex<Option<Tcx>>,
}

/// Compact CSR storage for `fresh_clauses`: 2 flat vectors instead of tens of thousands of tiny per-env `Vec<u32>`s.
struct FreshClauses {
    off: Vec<u32>,
    idx: Vec<u32>,
}

impl FreshClauses {
    #[inline]
    fn of(&self, env_idx: usize) -> &[u32] {
        &self.idx[self.off[env_idx] as usize..self.off[env_idx + 1] as usize]
    }
}

/// One env worker's optional interner (`None` when the worker produced zero fresh clauses), envs (in its order) and,
/// per env, the clauses `fresh_clauses` marked.
struct Part {
    tcx: Option<Tcx>,
    envs: Vec<Vec<Clause>>,
    fresh: FreshClauses,
    /// Each env's index among all.
    idx: Vec<u32>,
}

/// Per env (in order), the clauses with a top-level type or list (one the importer memoizes: argument lists, a
/// projection's term) newer than the base (`n0` types, `p0` pool words) and not met in an earlier clause. Importing
/// only these, in order, makes the same interner calls as importing every clause: a clause whose top-level items were
/// all met before is all memo hits. Uses compact L1-resident bitsets and flat CSR storage.
fn fresh_clauses(envs: &[Vec<Clause>], n0: u32, p0: u32, n_ents: usize, pool_len: usize) -> FreshClauses {
    // O(1) fast path when a worker interned zero new types and zero new pool words: every clause ID is already
    // `< n0` / `< p0`, so skip allocating bitsets and scanning all clauses.
    if n_ents <= n0 as usize && pool_len <= p0 as usize {
        return FreshClauses { off: vec![0; envs.len() + 1], idx: Vec::new() };
    }
    let mut seen_args = vec![0u64; pool_len.saturating_sub(p0 as usize).div_ceil(64)];
    let mut seen_ty = vec![0u64; n_ents.saturating_sub(n0 as usize).div_ceil(64)];
    let mut seen_const = vec![0u64; pool_len.saturating_sub(p0 as usize).div_ceil(64)];
    #[inline]
    fn mark(bits: &mut Vec<u64>, idx: usize) -> bool {
        let w = idx >> 6;
        if w >= bits.len() {
            bits.resize(w + 1, 0);
        }
        let m = 1u64 << (idx & 63);
        let fresh = (bits[w] & m) == 0;
        bits[w] |= m;
        fresh
    }
    let mut new_args = |l: u32| l != 0 && l != UNSET && l >= p0 && mark(&mut seen_args, (l - p0) as usize);
    let mut new_arg = |e: u32| {
        if e == 0 || e == UNSET {
            false
        } else if e & CONST_TAG != 0 {
            let l = e & !CONST_TAG;
            l >= p0 && mark(&mut seen_const, (l - p0) as usize)
        } else {
            e >= n0 && mark(&mut seen_ty, (e - n0) as usize)
        }
    };
    let mut off = Vec::with_capacity(envs.len() + 1);
    let mut idx = Vec::with_capacity(envs.len() * 2);
    off.push(0);
    for e in envs {
        for (i, c) in e.iter().enumerate() {
            let fresh = match *c {
                Clause::Trait { args: a, .. } => new_args(a),
                Clause::Proj { args: a, term, .. } => new_args(a) | new_arg(term),
            };
            if fresh {
                idx.push(i as u32);
            }
        }
        off.push(idx.len() as u32);
    }
    FreshClauses { off, idx }
}

/// A clause rewritten by memo lookups alone (every top-level item was imported before: `fresh_clauses`).
fn imported_clause(im: &Memo, c: Clause) -> Clause {
    let args = |l: u32| im.imported_args(l).expect("env clause arguments imported");
    match c {
        Clause::Trait { trait_def, args: a } => Clause::Trait { trait_def, args: args(a) },
        Clause::Proj { item, args: a, term } => {
            Clause::Proj { item, args: args(a), term: im.imported_arg(term).expect("env clause term imported") }
        }
    }
}

fn import_clause(im: &mut Import, dst: &mut Tcx, c: Clause) -> Clause {
    match c {
        Clause::Trait { trait_def, args } => Clause::Trait { trait_def, args: im.args(dst, args, 0) },
        Clause::Proj { item, args, term } => {
            Clause::Proj { item, args: im.args(dst, args, 0), term: im.arg(dst, term, 0) }
        }
    }
}

/// Puts the table on the world (every solver made afterwards starts with it).
pub fn install(w: &mut World, t: EnvTable) -> EnvStats {
    w.set_envs_with_tag(t.envs, t.env_of, t.tag);
    t.stats
}

#[cfg(test)]
mod tests {
    use super::{build, build_beside};
    use crate::test_util::{base_tcx, def, empty_world, impl_rec};
    use concorde_resolve::consts::dk;
    use concorde_ty::consts::{NONE, pk, tk, ty};
    use concorde_ty::solve_cpu::world::Pred;
    use concorde_ty::solve_cpu::{Solver, Status, Tcx, simp_of};

    #[test]
    fn build_beside_and_build_freeze_tcx_and_share_goal_cache_isolated_from_base() {
        let mut base = base_tcx();
        let u8_ty = ty::UINT0;
        let args_u8 = base.intern_list(&[u8_ty]);
        let self_param = base.mk(tk::PARAM, 0, 0);
        let ref_self = base.mk(tk::REF, self_param, 0);
        let args_ref_self = base.intern_list(&[ref_self]);
        base.freeze();
        let (n0, p0) = (base.n_ents(), base.pool_len());

        // Defs: 0=mod, 1=trait SupTr, 2=trait MyTr (super: &Self: SupTr), 3=impl MyTr for u8, 4=fn f where u8: MyTr.
        let u8_simp = simp_of(&base, u8_ty);
        let mut w = empty_world(5);
        w.defs = vec![def(dk::MOD, NONE, 0), def(dk::TRAIT, 0, 1), def(dk::TRAIT, 0, 2), def(dk::IMPL, 0, 0), def(dk::FN, 0, 3)];
        (w.gen_total[1], w.gen_total[2]) = (1, 1);
        (w.pred_first[2], w.pred_count[2], w.pred_first[4], w.pred_count[4]) = (0, 1, 1, 1);
        w.preds = vec![
            Pred { kind: pk::TRAIT, tags: pk::TAG_SUPER, neg: false, a: args_ref_self, b: 1 },
            Pred { kind: pk::TRAIT, tags: pk::TAG_PRED, neg: false, a: args_u8, b: 2 },
        ];
        w.impls.push(impl_rec(3, 2, u8_ty, u8_simp, args_u8));
        w.impl_trait[3] = 2;
        w.tent = vec![[2, u8_simp, 0]];
        w.tseg[2] = [0, NONE, 1];

        let (dst, table) = build_beside(&w, &base, &[4], 2);
        assert!(dst.n_ents() > n0, "elaborating `&Self: SupTr` for `u8: MyTr` must intern `&u8`");
        assert!(dst.pool_len() > p0, "elaborating `&Self: SupTr` must intern `[&u8]`");
        assert!(dst.is_base_ty(dst.n_ents() as u32 - 1));
        assert!(dst.is_base_list(dst.pool_len() as u32));

        let mut s1 = Solver::with_envs(&w, dst.clone(), table.view());
        let mut s2 = Solver::with_envs(&w, dst.clone(), table.view());
        let m1 = s1.eval(2, &[u8_ty], 0);
        assert_eq!(m1.ans.status, Status::Ok);
        let m2 = s2.eval(2, &[u8_ty], 0);
        assert_eq!(m2.ans, m1.ans);
        assert_eq!(s2.stats.root_hits, 1, "post-env clones must share SharedGoalCache");
        assert_eq!(s2.stats.goals, 0, "shared cache hit must not drive solver goals");

        let mut s_base = Solver::new(&w, base.clone());
        let mb = s_base.eval(2, &[u8_ty], 0);
        assert_eq!(mb.ans, m1.ans);
        assert_eq!(s_base.stats.root_hits, 0, "base SharedGoalCache must not read post-env cache");
        assert!(s_base.stats.goals > 0);

        let mut sync_tcx = base.clone();
        let sync_table = build(&w, &mut sync_tcx, &[4], 2);
        assert_eq!((sync_tcx.n_ents(), sync_tcx.pool_len()), (dst.n_ents(), dst.pool_len()));
        assert!(sync_tcx.is_base_ty(sync_tcx.n_ents() as u32 - 1));
        let mut ss1 = Solver::with_envs(&w, sync_tcx.clone(), sync_table.view());
        let mut ss2 = Solver::with_envs(&w, sync_tcx.clone(), sync_table.view());
        assert_eq!(ss1.eval(2, &[u8_ty], 0).ans.status, Status::Ok);
        assert_eq!(ss2.eval(2, &[u8_ty], 0).ans.status, Status::Ok);
        assert_eq!((ss2.stats.root_hits, ss2.stats.goals), (1, 0));
    }

    #[test]
    fn try_from_fn_env_clauses_match_solver_new_bit_for_bit() {
        use concorde_ty::solve_cpu::goal::Clause;

        let mut base = base_tcx();
        let (p_self, p_args) = (base.mk(tk::PARAM, 0, 0), base.mk(tk::PARAM, 1, 1));
        let (p_t, p_r, p_f) = (base.mk(tk::PARAM, 0, 10), base.mk(tk::PARAM, 2, 12), base.mk(tk::PARAM, 3, 13));
        let tup_usize = base.tuple(&[ty::UINT0 + 5]);

        let fnmut_super_args = base.intern_list(&[p_self, p_args]);
        let self_try_args = base.intern_list(&[p_self]);
        let self_res = base.mk(tk::ALIAS_PROJ, 7, self_try_args);
        let try_super_args = base.intern_list(&[p_self, self_res]);

        let f_fn_args = base.intern_list(&[p_f, tup_usize]);
        let f_out_proj = base.mk(tk::ALIAS_PROJ, 2, f_fn_args);
        let r_try_args = base.intern_list(&[p_r]);
        let r_out_proj = base.mk(tk::ALIAS_PROJ, 6, r_try_args);
        let r_res_proj = base.mk(tk::ALIAS_PROJ, 7, r_try_args);
        base.freeze();

        let mut w = empty_world(9);
        w.defs = vec![
            def(dk::MOD, NONE, 0),
            def(dk::TRAIT, 0, 1),
            def(dk::ASSOC_TY, 1, 2),
            def(dk::TRAIT, 0, 3),
            def(dk::TRAIT, 0, 4),
            def(dk::TRAIT, 0, 5),
            def(dk::ASSOC_TY, 5, 6),
            def(dk::ASSOC_TY, 5, 7),
            def(dk::FN, 0, 8),
        ];
        w.gen_total = vec![0, 2, 2, 2, 2, 1, 1, 1, 4];
        w.gen_own = vec![0, 2, 0, 2, 2, 1, 0, 0, 4];
        (w.pred_first[3], w.pred_count[3]) = (0, 1);
        (w.pred_first[5], w.pred_count[5]) = (1, 1);
        (w.pred_first[8], w.pred_count[8]) = (2, 4);
        w.preds = vec![
            Pred { kind: pk::TRAIT, tags: pk::TAG_SUPER, neg: false, a: fnmut_super_args, b: 1 },
            Pred { kind: pk::TRAIT, tags: pk::TAG_SUPER, neg: false, a: try_super_args, b: 4 },
            Pred { kind: pk::TRAIT, tags: pk::TAG_PRED, neg: false, a: f_fn_args, b: 3 },
            Pred { kind: pk::PROJ, tags: pk::TAG_PRED, neg: false, a: f_out_proj, b: p_r },
            Pred { kind: pk::TRAIT, tags: pk::TAG_PRED, neg: false, a: r_try_args, b: 5 },
            Pred { kind: pk::PROJ, tags: pk::TAG_PRED, neg: false, a: r_out_proj, b: p_t },
        ];

        let (dst, beside_tab) = build_beside(&w, &base, &[8], 2);
        let mut sync_tcx = base.clone();
        let sync_tab = build(&w, &mut sync_tcx, &[8], 2);
        assert_eq!((sync_tcx.n_ents(), sync_tcx.pool_len()), (dst.n_ents(), dst.pool_len()));
        assert_eq!(sync_tab.envs, beside_tab.envs);

        let mut s_new = Solver::new(&w, base.clone());
        let direct_clauses = s_new.env_clauses(8);
        let table_clauses = &beside_tab.envs[*beside_tab.env_of.get(&8).expect("try_from_fn env") as usize];
        assert_eq!(table_clauses.len(), direct_clauses.len());

        fn same_ty(ta: &Tcx, a: u32, tb: &Tcx, b: u32) -> bool {
            let (ea, eb) = (ta.ent(a), tb.ent(b));
            ea[0] == eb[0]
                && match ea[0] {
                    tk::TUPLE => ea[2] == eb[2] && same_list(ta, ea[1], tb, eb[1]),
                    tk::ADT | tk::ALIAS_PROJ | tk::FN_DEF | tk::CLOSURE => {
                        ea[1] == eb[1] && same_list(ta, ea[2], tb, eb[2])
                    }
                    tk::REF | tk::REF_MUT | tk::SLICE | tk::PTR_CONST | tk::PTR_MUT => {
                        ea[2] == eb[2] && same_ty(ta, ea[1], tb, eb[1])
                    }
                    _ => ea[1] == eb[1] && ea[2] == eb[2],
                }
        }
        fn same_list(ta: &Tcx, a: u32, tb: &Tcx, b: u32) -> bool {
            let (la, lb) = (ta.list(a), tb.list(b));
            la.len() == lb.len() && la.iter().zip(lb).all(|(&x, &y)| same_ty(ta, x, tb, y))
        }
        for (&tc, &dc) in table_clauses.iter().zip(&direct_clauses) {
            match (tc, dc) {
                (Clause::Trait { trait_def: ta, args: aa }, Clause::Trait { trait_def: tb, args: ab }) => {
                    assert_eq!(ta, tb);
                    assert!(same_list(&dst, aa, &s_new.tcx, ab));
                }
                (Clause::Proj { item: ia, args: aa, term: xa }, Clause::Proj { item: ib, args: ab, term: xb }) => {
                    assert_eq!(ia, ib);
                    assert!(same_list(&dst, aa, &s_new.tcx, ab));
                    assert!(same_ty(&dst, xa, &s_new.tcx, xb));
                }
                _ => panic!("clause kind mismatch: {tc:?} vs {dc:?}"),
            }
        }

        let mut s_env = Solver::with_envs(&w, dst.clone(), beside_tab.view());
        let (e_tab, e_new) = (s_env.env_of_def(8), s_new.env_of_def(8));
        for (item, args, expect) in [(6, &[p_r][..], p_t), (2, &[p_f, tup_usize][..], p_r)] {
            let s1 = s_env.project(item, args, e_tab);
            let s2 = s_new.project(item, args, e_new);
            assert_eq!((s_env.term(&s1), s_new.term(&s2)), (expect, expect));
        }
        for (tr, args) in [(5, &[p_r][..]), (4, &[p_r, r_res_proj][..]), (1, &[p_f, tup_usize][..])] {
            assert_eq!(s_env.eval(tr, args, e_tab).ans.status, Status::Ok);
            assert_eq!(s_new.eval(tr, args, e_new).ans.status, Status::Ok);
        }
    }

    #[test]
    fn sparse_keys_and_inline_build_match_dense_and_parallel_bit_for_bit() {
        let mut base = base_tcx();
        let u8_ty = ty::UINT0;
        let args_u8 = base.intern_list(&[u8_ty]);
        let self_param = base.mk(tk::PARAM, 0, 0);
        let ref_self = base.mk(tk::REF, self_param, 0);
        let args_ref_self = base.intern_list(&[ref_self]);
        base.freeze();

        // Large world (200 defs) with only 4 queried defs -> triggers `keys_of_sparse` AND inline `threads == 1`.
        let n_defs = 200usize;
        let mut w = empty_world(n_defs);
        w.defs = vec![def(dk::MOD, NONE, 0); n_defs];
        w.defs[1] = def(dk::TRAIT, 0, 1);
        w.defs[2] = def(dk::TRAIT, 0, 2);
        w.defs[3] = def(dk::FN, 0, 3); // no predicates -> empty env
        w.defs[4] = def(dk::FN, 0, 4); // has predicate -> distinct env
        w.defs[5] = def(dk::ASSOC_FN, 2, 5); // inherits trait 2's env
        w.defs[6] = def(dk::FN, 0, 6); // no predicates -> shares empty env with def 3
        (w.gen_total[1], w.gen_total[2], w.gen_total[5]) = (1, 1, 1);
        (w.pred_first[2], w.pred_count[2], w.pred_first[4], w.pred_count[4]) = (0, 1, 1, 1);
        w.preds = vec![
            Pred { kind: pk::TRAIT, tags: pk::TAG_SUPER, neg: false, a: args_ref_self, b: 1 },
            Pred { kind: pk::TRAIT, tags: pk::TAG_PRED, neg: false, a: args_u8, b: 2 },
        ];
        let queried = [3u32, 4, 5, 6];
        let ks = super::keys_of_sparse(&w, &base, &queried);
        let kd = super::keys_of_dense(&w, &base, &queried, 4);
        assert_eq!(ks.reps, kd.reps);
        assert_eq!(ks.env_of, kd.env_of);

        // Inline (threads=1, and threads=4 clamped to 1 since reps.len() <= BLOCK) matches parallel build bit-for-bit.
        let (t1, tab1) = build_beside(&w, &base, &queried, 1);
        let (t4, tab4) = build_beside(&w, &base, &queried, 4);
        assert_eq!((t1.n_ents(), t1.pool_len()), (t4.n_ents(), t4.pool_len()));
        assert_eq!(tab1.envs, tab4.envs);
        assert_eq!(tab1.env_of, tab4.env_of);
        assert_eq!(tab1.tag, tab4.tag);
        assert_eq!(tab1.env_of[&3], tab1.env_of[&6]);
        assert_ne!(tab1.env_of[&3], tab1.env_of[&4]);
        assert_ne!(tab1.env_of[&4], tab1.env_of[&5]);
    }

    #[test]
    fn wave116_import_flat_args_and_fresh_clauses_bitset() {
        use super::{Import, fresh_clauses};
        use concorde_ty::consts::{CONST_TAG, ck};
        use concorde_ty::solve_cpu::goal::Clause;

        let mut base = base_tcx();
        base.freeze();
        let (n0, p0) = (base.n_ents(), base.pool_len());

        let mut worker = base.clone();
        let t_new = worker.mk(tk::REF, ty::UINT0, 0);
        let l_args = worker.intern_list(&[t_new]);
        let c_list = worker.intern_list(&[ck::VALUE, t_new, 7, 0]);
        let c_arg = CONST_TAG | c_list;

        let envs = vec![
            vec![
                Clause::Trait { trait_def: 1, args: l_args },
                Clause::Trait { trait_def: 2, args: l_args }, // duplicate args -> not fresh
                Clause::Proj { item: 3, args: l_args, term: t_new }, // fresh ty term
                Clause::Proj { item: 4, args: l_args, term: t_new }, // duplicate -> not fresh
                Clause::Proj { item: 5, args: l_args, term: c_arg }, // fresh const term
                Clause::Proj { item: 6, args: l_args, term: c_arg }, // duplicate -> not fresh
            ],
        ];
        let fr = fresh_clauses(&envs, n0 as u32, p0 as u32, worker.n_ents(), worker.pool_len());
        assert_eq!(fr.of(0), &[0, 2, 4]);

        let mut dst = base.clone();
        let mut im = Import::new(&worker, n0, p0);
        let mapped_args = im.args(&mut dst, l_args, 0);
        let mapped_ty = im.arg(&mut dst, t_new, 0);
        let mapped_const = im.arg(&mut dst, c_arg, 0);
        let memo = im.into_memo();
        assert_eq!(memo.imported_args(l_args), Some(mapped_args));
        assert_eq!(memo.imported_arg(t_new), Some(mapped_ty));
        assert_eq!(memo.imported_arg(c_arg), Some(mapped_const));
        assert_eq!(memo.imported_args(0), Some(0));
    }

    #[test]
    fn wave125_env_zero_fresh_worker_and_early_drop_match_direct() {
        use super::fresh_clauses;
        use concorde_ty::solve_cpu::goal::Clause;

        let mut base = base_tcx();
        let u8_ty = ty::UINT0;
        let args_u8 = base.intern_list(&[u8_ty]);
        let self_param = base.mk(tk::PARAM, 0, 0);
        let args_self = base.intern_list(&[self_param]);
        base.freeze();
        let (n0, p0) = (base.n_ents(), base.pool_len());

        // 1. O(1) fast path in `fresh_clauses` when worker added 0 types and 0 pool words.
        let base_only_envs = vec![vec![Clause::Trait { trait_def: 1, args: args_u8 }], vec![]];
        let fr0 = fresh_clauses(&base_only_envs, n0 as u32, p0 as u32, n0, p0);
        assert!(fr0.idx.is_empty());
        assert_eq!(fr0.of(0), &[]);
        assert_eq!(fr0.of(1), &[]);

        // 2. Build 24 distinct envs across 4 threads (> TAIL_BLOCK * 4 = 16 so LPT + multi-thread early-drop
        //    AND zero-fresh-type worker skip both run) and verify bit-exact parity with threads=1 inline build.
        let n_defs = 40usize;
        let mut w = empty_world(n_defs);
        w.defs = vec![def(dk::MOD, NONE, 0); n_defs];
        w.defs[1] = def(dk::TRAIT, 0, 1);
        w.defs[2] = def(dk::TRAIT, 0, 2);
        w.gen_total[1] = 1;
        w.gen_total[2] = 1;
        w.pred_first[2] = 0;
        w.pred_count[2] = 1;
        w.preds.push(Pred { kind: pk::TRAIT, tags: pk::TAG_SUPER, neg: false, a: args_self, b: 1 });
        let mut queried = Vec::new();
        for d in 3..27u32 {
            w.defs[d as usize] = def(dk::FN, 0, d);
            w.gen_total[d as usize] = 1;
            w.pred_first[d as usize] = w.preds.len() as u32;
            w.pred_count[d as usize] = 1;
            // Alternate simple base-only trait predicates (0 fresh types) and super-trait predicates.
            let target = if d % 2 == 0 { 1 } else { 2 };
            w.preds.push(Pred { kind: pk::TRAIT, tags: pk::TAG_PRED, neg: false, a: args_u8, b: target });
            queried.push(d);
        }

        let (t1, tab1) = build_beside(&w, &base, &queried, 1);
        let (t4, tab4) = build_beside(&w, &base, &queried, 4);
        assert_eq!((t1.n_ents(), t1.pool_len()), (t4.n_ents(), t4.pool_len()));
        assert_eq!(tab1.envs, tab4.envs);
        assert_eq!(tab1.env_of, tab4.env_of);
        assert_eq!(tab1.tag, tab4.tag);
        assert_eq!(tab4.stats.envs, queried.len());
    }
}
