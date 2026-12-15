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
    pub stats: EnvStats,
}

impl EnvTable {
    /// The table as a solver reads it (`Solver::with_envs`).
    pub fn view(&self) -> concorde_ty::solve_cpu::EnvTable<'_> {
        concorde_ty::solve_cpu::EnvTable { envs: &self.envs, env_of: &self.env_of }
    }
}

/// Builds the envs of `defs` on `threads` scoped threads (each interns into its own clone of `tcx`), then imports the
/// new types into `tcx` (the base interner every solver starts from) in env order. The import is the same sequence of
/// interner calls as importing every clause in env order (so the ids do not depend on the thread count), split in
/// three: each worker marks the clauses with a top-level type or list it had not met in an earlier clause of its own
/// envs; this thread imports only those, in env order (every other clause would be memo hits only); then every worker
/// rewrites all of its clauses by memo lookups alone, in parallel.
pub fn build(w: &World, tcx: &mut Tcx, defs: &[u32], threads: usize) -> EnvTable {
    let sv = solve(w, tcx, defs, threads);
    finish(sv, tcx, defs.len())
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
    let keys = keys_of(w, base, defs);
    let keys_ms = t0.elapsed().as_secs_f64() * 1e3;
    let t1 = Instant::now();
    let (reps, n) = (&keys.reps[..], keys.reps.len());
    let (n0, p0) = (base.n_ents(), base.pool_len());
    let threads = threads.max(1);
    // Envs claimed in blocks: sizes vary from 1 to ~650 clauses, and a worker the scheduler put aside holds up no more
    // than its block.
    const BLOCK: usize = 8;
    let next = AtomicUsize::new(0);
    let left = AtomicUsize::new(threads);
    let slots: Vec<Mutex<Option<Part>>> = (0..threads).map(|_| Mutex::new(None)).collect();
    let copy: OnceLock<Mutex<Option<Tcx>>> = OnceLock::new();
    // The import's result: the parts, the workers' memos, each env's (part, index in it), the destination.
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
            let (p, im) = (imp.parts[t].lock().unwrap().take().expect("an env part"), &imp.memos[t]);
            let r: Vec<Vec<Clause>> =
                p.envs.iter().map(|e| e.iter().map(|&c| imported_clause(im, c)).collect()).collect();
            // (The worker's interner, freed before the table is published, as its solver's caches.)
            drop(p);
            *mine[t].lock().unwrap() = Some(r);
            if done.fetch_add(1, Ordering::AcqRel) + 1 < threads {
                continue;
            }
            // The last part: the table, in env order.
            let mut parts: Vec<Vec<Vec<Clause>>> = mine.iter().map(|m| m.lock().unwrap().take().unwrap()).collect();
            let envs: Vec<Vec<Clause>> =
                imp.owner.iter().map(|&(t, j)| std::mem::take(&mut parts[t as usize][j as usize])).collect();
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
            publish(dst, EnvTable { envs, env_of, stats });
        }
    };
    std::thread::scope(|sc| {
        sc.spawn(|| {
            let _s = concorde_cpu::trace::span("param envs: copy the interner");
            let _ = copy.set(Mutex::new(Some(base.clone())));
        });
        for t in 0..threads {
            let (next, left, slots, copy, imported, gate, rewrite) =
                (&next, &left, &slots, &copy, &imported, &gate, &rewrite);
            sc.spawn(move || {
                let _open = Open(gate);
                let span = concorde_cpu::trace::span("param envs: worker");
                let mut class = low().then(|| concorde_cpu::Qos::Utility.set_current());
                let mut s = Solver::new(w, base.clone());
                let (mut envs, mut idx) = (vec![], vec![]);
                loop {
                    if let Some(c) = class.filter(|_| !low()) {
                        // (The class it had.)
                        c.unwrap_or(concorde_cpu::Qos::Default).set_current();
                        class = None;
                    }
                    let b = next.fetch_add(BLOCK, Ordering::Relaxed);
                    if b >= n {
                        break;
                    }
                    for (i, &d) in reps.iter().enumerate().take((b + BLOCK).min(n)).skip(b) {
                        envs.push(s.env_clauses(d));
                        idx.push(i as u32);
                    }
                }
                if let Some(c) = class {
                    c.unwrap_or(concorde_cpu::Qos::Default).set_current();
                }
                let fresh = fresh_clauses(&envs, n0 as u32, p0 as u32);
                // (The solver's caches are freed now, before the table is published: the check's workers then copy its
                // interner into memory the allocator has at hand. Freed after, each copy took 0.8 ms instead of 0.2.)
                let (tcx, rest) = s.split_tcx();
                drop(rest);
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
                    let mut dst = copy.wait().lock().unwrap().take().expect("the interner copy");
                    let mut ims: Vec<Import> = parts.iter().map(|p| Import::new(&p.tcx, n0, p0)).collect();
                    for &(t, j) in &owner {
                        let p = &parts[t as usize];
                        let env = &p.envs[j as usize];
                        for &c in &p.fresh[j as usize] {
                            import_clause(&mut ims[t as usize], &mut dst, env[c as usize]);
                        }
                    }
                    // Freeze `dst` into an immutable snapshot with a fresh `SharedGoalCache` isolated from `base`'s
                    // (so pre-switchover workers on `base` never see post-env type IDs, while all post-switchover
                    // workers clone `dst` lock-free via `Arc::clone` and share one `SharedGoalCache`).
                    let dst = dst.clone();
                    let memos = ims.into_iter().map(Import::into_memo).collect();
                    let parts = parts.into_iter().map(|p| Mutex::new(Some(p))).collect();
                    let _ = imported.set(Imported { parts, memos, owner, dst: Mutex::new(Some(dst)) });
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

fn keys_of(w: &World, base: &Tcx, defs: &[u32]) -> Keys {
    let span = concorde_cpu::trace::span("param envs: contributors");
    let contrib: Vec<bool> = (0..w.defs.len() as u32).map(|d| contributes(w, base, d)).collect();
    drop(span);
    let _span = concorde_cpu::trace::span("param envs: keys");
    let contributors = contrib.iter().filter(|&&c| c).count();
    let mut reps: Vec<u32> = vec![];
    let mut env_of = FxMap::with_capacity_and_hasher(defs.len(), Default::default());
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
    let mut index: FxMap<([u32; CHAIN], usize), u32> = FxMap::default();
    let mut reps: Vec<u32> = vec![];
    let mut env_of = FxMap::default();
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

/// What the last env worker's import made: every worker's part and import memo, each env's (part, index in the part)
/// in env order, and the destination interner (taken by whoever assembles the table).
struct Imported {
    /// (Each taken by whoever rewrites it.)
    parts: Vec<Mutex<Option<Part>>>,
    memos: Vec<Memo>,
    owner: Vec<(u32, u32)>,
    dst: Mutex<Option<Tcx>>,
}

/// The envs to build and the workers' results (`build` step 1).
struct Solved {
    env_of: FxMap<u32, u32>,
    reps: usize,
    contributors: usize,
    parts: Vec<Part>,
    threads: usize,
    n0: usize,
    p0: usize,
    keys_ms: f64,
    t1: Instant,
}

/// The distinct envs of `defs`, each built by one of `threads` workers on its own copy of `base`.
fn solve(w: &World, base: &Tcx, defs: &[u32], threads: usize) -> Solved {
    let t0 = Instant::now();
    let Keys { env_of, reps, contributors } = keys_of(w, base, defs);
    let keys_ms = t0.elapsed().as_secs_f64() * 1e3;
    let t1 = Instant::now();
    let (n0, p0) = (base.n_ents(), base.pool_len());
    // One worker too goes through the import, so the interner is the same for every thread count.
    let threads = threads.max(1);
    // Env `i` is built by thread `i % threads` (sizes vary from 1 to ~650 clauses, so interleave).
    let reps_r = &reps;
    let parts: Vec<Part> = std::thread::scope(|sc| {
        let hs: Vec<_> = (0..threads)
            .map(|t| {
                sc.spawn(move || {
                    let _s = concorde_cpu::trace::span("param envs: worker");
                    let mut s = Solver::new(w, base.clone());
                    let envs: Vec<Vec<Clause>> =
                        reps_r.iter().skip(t).step_by(threads).map(|&d| s.env_clauses(d)).collect();
                    let fresh = fresh_clauses(&envs, n0 as u32, p0 as u32);
                    Part { tcx: s.tcx, envs, fresh, idx: vec![] }
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().expect("env worker")).collect()
    });
    Solved { env_of, reps: reps.len(), contributors, parts, threads, n0, p0, keys_ms, t1 }
}

/// Imports the workers' new types into `dst` (whose first entries are the workers' base) and rewrites their clauses
/// (`build` steps 2 and 3).
fn finish(sv: Solved, dst: &mut Tcx, defs: usize) -> EnvTable {
    let Solved { env_of, reps, contributors, parts, threads, n0, p0, keys_ms, t1 } = sv;
    let span = concorde_cpu::trace::span("param envs: import (serial)");
    let mut ims: Vec<Import> = parts.iter().map(|p| Import::new(&p.tcx, n0, p0)).collect();
    for i in 0..reps {
        let (t, j) = (i % threads, i / threads);
        let env = &parts[t].envs[j];
        for &c in &parts[t].fresh[j] {
            import_clause(&mut ims[t], dst, env[c as usize]);
        }
    }
    if dst.n_ents() > n0 || dst.pool_len() > p0 {
        // Freeze into an immutable snapshot with a fresh `SharedGoalCache` so worker clones are lock-free and share
        // cached base+env goals.
        *dst = dst.clone();
    }
    drop(span);
    let ims: Vec<Memo> = ims.into_iter().map(Import::into_memo).collect();
    let (parts, ims) = (&parts, &ims);
    let mut mine: Vec<Vec<Vec<Clause>>> = std::thread::scope(|sc| {
        let hs: Vec<_> = (0..threads)
            .map(|t| {
                sc.spawn(move || {
                    let _s = concorde_cpu::trace::span("param envs: rewrite");
                    let im = &ims[t];
                    parts[t]
                        .envs
                        .iter()
                        .map(|e| e.iter().map(|&c| imported_clause(im, c)).collect::<Vec<Clause>>())
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().expect("env rewrite")).collect()
    });
    let mut its: Vec<_> = mine.iter_mut().map(|v| v.drain(..)).collect();
    let envs: Vec<Vec<Clause>> = (0..reps).map(|i| its[i % threads].next().expect("env of thread")).collect();
    let stats = EnvStats {
        defs,
        contributors,
        envs: envs.len(),
        clauses: envs.iter().map(|e| e.len()).sum(),
        max_clauses: envs.iter().map(|e| e.len()).max().unwrap_or(0),
        types_added: dst.n_ents() - n0,
        keys_ms,
        build_ms: t1.elapsed().as_secs_f64() * 1e3,
    };
    EnvTable { envs, env_of, stats }
}

/// One env worker's interner, envs (in its order) and, per env, the clauses `fresh_clauses` marked.
struct Part {
    tcx: Tcx,
    envs: Vec<Vec<Clause>>,
    fresh: Vec<Vec<u32>>,
    /// Each env's index among all (`build_beside_then`; empty where env `i` is part `i % threads`'s).
    idx: Vec<u32>,
}

/// Per env (in order), the clauses with a top-level type or list (one the importer memoizes: argument lists, a
/// projection's term) newer than the base (`n0` types, `p0` pool words) and not met in an earlier clause. Importing
/// only these, in order, makes the same interner calls as importing every clause: a clause whose top-level items were
/// all met before is all memo hits.
fn fresh_clauses(envs: &[Vec<Clause>], n0: u32, p0: u32) -> Vec<Vec<u32>> {
    let mut seen: FxMap<u64, ()> = FxMap::default();
    let mut new = |key: Option<u64>| key.is_some_and(|k| seen.insert(k, ()).is_none());
    let args = |l: u32| (l != 0 && l != UNSET && l >= p0).then_some(1u64 << 32 | l as u64);
    let arg = |e: u32| {
        if e == 0 || e == UNSET {
            None
        } else if e & CONST_TAG != 0 {
            let l = e & !CONST_TAG;
            (l >= p0).then_some(2u64 << 32 | l as u64)
        } else {
            (e >= n0).then_some(e as u64)
        }
    };
    envs.iter()
        .map(|e| {
            let mut out = vec![];
            for (i, c) in e.iter().enumerate() {
                let fresh = match *c {
                    Clause::Trait { args: a, .. } => new(args(a)),
                    Clause::Proj { args: a, term, .. } => new(args(a)) | new(arg(term)),
                };
                if fresh {
                    out.push(i as u32);
                }
            }
            out
        })
        .collect()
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
    w.envs = t.envs;
    w.env_of = t.env_of;
    t.stats
}

#[cfg(test)]
mod tests {
    use super::{build, build_beside};
    use concorde_resolve::consts::dk;
    use concorde_ty::consts::{NONE, pk, tf, tk, ty};
    use concorde_ty::interner::TyView;
    use concorde_ty::solve_cpu::consts::LANG;
    use concorde_ty::solve_cpu::world::{DefInfo, ImplRec, LangDefs, Pred};
    use concorde_ty::solve_cpu::{Solver, Status, Tcx, World, simp_of};

    #[test]
    fn build_beside_and_build_freeze_tcx_and_share_goal_cache_isolated_from_base() {
        let mut ents = vec![[0u32; 4]];
        for k_ in [tk::BOOL, tk::CHAR, tk::STR, tk::NEVER] {
            ents.push([k_, 0, 0, 0]);
        }
        for i in 0..6 {
            ents.push([tk::INT, i, 0, 0]);
        }
        for i in 0..6 {
            ents.push([tk::UINT, i, 0, 0]);
        }
        for i in 0..4 {
            ents.push([tk::FLOAT, i, 0, 0]);
        }
        ents.push([tk::ERROR, 0, 0, tf::HAS_ERROR]);
        ents.push([tk::TUPLE, 1, 0, 0]);
        let pool = vec![0u32];
        let mut base = Tcx::from_view(TyView { ents: &ents, pool: &pool, n_types: ents.len() }, pool.len());
        let u8_ty = ty::UINT0;
        let args_u8 = base.intern_list(&[u8_ty]);
        let self_param = base.mk(tk::PARAM, 0, 0);
        let ref_self = base.mk(tk::REF, self_param, 0);
        let args_ref_self = base.intern_list(&[ref_self]);
        base.freeze();
        let (n0, p0) = (base.n_ents(), base.pool_len());

        // Defs: 0=mod, 1=trait SupTr, 2=trait MyTr (super: &Self: SupTr), 3=impl MyTr for u8, 4=fn f where u8: MyTr.
        let n_defs = 5usize;
        let u8_simp = simp_of(&base, u8_ty);
        let mut tseg = vec![[0, NONE, 0]; n_defs];
        tseg[2] = [0, NONE, 1];
        let mut pred_first = vec![0u32; n_defs];
        let mut pred_count = vec![0u32; n_defs];
        pred_first[2] = 0;
        pred_count[2] = 1;
        pred_first[4] = 1;
        pred_count[4] = 1;
        let w = World {
            defs: vec![
                DefInfo { kind: dk::MOD, parent: NONE, name: 0, node: 0 },
                DefInfo { kind: dk::TRAIT, parent: 0, name: 1, node: 0 },
                DefInfo { kind: dk::TRAIT, parent: 0, name: 2, node: 0 },
                DefInfo { kind: dk::IMPL, parent: 0, name: 0, node: 0 },
                DefInfo { kind: dk::FN, parent: 0, name: 3, node: 0 },
            ],
            gen_total: vec![0, 1, 1, 0, 0],
            gen_own: vec![0; n_defs],
            lang: vec![0; n_defs],
            dflags: vec![0; n_defs],
            ty_of: vec![0; n_defs],
            pred_first,
            pred_count,
            preds: vec![
                Pred { kind: pk::TRAIT, tags: pk::TAG_SUPER, neg: false, a: args_ref_self, b: 1 },
                Pred { kind: pk::TRAIT, tags: pk::TAG_PRED, neg: false, a: args_u8, b: 2 },
            ],
            impls: vec![ImplRec {
                def: 3,
                trait_def: 2,
                self_ty: u8_ty,
                flags: 0,
                simp: u8_simp,
                tref: args_u8,
                node: 0,
                reservation: false,
            }],
            impl_trait: vec![NONE, NONE, NONE, 2, NONE],
            tent: vec![[2, u8_simp, 0]],
            tseg,
            spec_parent: vec![NONE],
            lang_def: LangDefs([NONE; LANG.len()]),
            ..Default::default()
        };

        let (dst, table) = build_beside(&w, &base, &[4], 2);
        assert!(dst.n_ents() > n0, "elaborating `&Self: SupTr` for `u8: MyTr` must intern `&u8`");
        assert!(dst.pool_len() > p0, "elaborating `&Self: SupTr` must intern `[&u8]`");
        // Frozen invariant: every newly imported type and list lives in `dst`'s immutable base tables.
        assert!(dst.is_base_ty(dst.n_ents() as u32 - 1));
        assert!(dst.is_base_list(dst.pool_len() as u32));

        // Clones of `dst` share one `SharedGoalCache` lock-free.
        let mut s1 = Solver::with_envs(&w, dst.clone(), table.view());
        let mut s2 = Solver::with_envs(&w, dst.clone(), table.view());
        let m1 = s1.eval(2, &[u8_ty], 0);
        assert_eq!(m1.ans.status, Status::Ok);
        let m2 = s2.eval(2, &[u8_ty], 0);
        assert_eq!(m2.ans, m1.ans);
        assert_eq!(s2.stats.root_hits, 1, "post-env clones must share SharedGoalCache");
        assert_eq!(s2.stats.goals, 0, "shared cache hit must not drive solver goals");

        // Isolation invariant: `base`'s `SharedGoalCache` must remain isolated from `dst`'s.
        let mut s_base = Solver::new(&w, base.clone());
        let mb = s_base.eval(2, &[u8_ty], 0);
        assert_eq!(mb.ans, m1.ans);
        assert_eq!(s_base.stats.root_hits, 0, "base SharedGoalCache must not read post-env cache");
        assert!(s_base.stats.goals > 0);

        // Synchronous `build` likewise freezes `tcx` and shares `SharedGoalCache` across clones.
        let mut sync_tcx = base.clone();
        let sync_table = build(&w, &mut sync_tcx, &[4], 2);
        assert_eq!(sync_tcx.n_ents(), dst.n_ents());
        assert_eq!(sync_tcx.pool_len(), dst.pool_len());
        assert!(sync_tcx.is_base_ty(sync_tcx.n_ents() as u32 - 1));
        let mut ss1 = Solver::with_envs(&w, sync_tcx.clone(), sync_table.view());
        let mut ss2 = Solver::with_envs(&w, sync_tcx.clone(), sync_table.view());
        assert_eq!(ss1.eval(2, &[u8_ty], 0).ans.status, Status::Ok);
        assert_eq!(ss2.eval(2, &[u8_ty], 0).ans.status, Status::Ok);
        assert_eq!(ss2.stats.root_hits, 1);
        assert_eq!(ss2.stats.goals, 0);
    }

    #[test]
    fn try_from_fn_env_clauses_match_solver_new_bit_for_bit() {
        use concorde_ty::solve_cpu::goal::Clause;

        let mut ents = vec![[0u32; 4]];
        for k_ in [tk::BOOL, tk::CHAR, tk::STR, tk::NEVER] {
            ents.push([k_, 0, 0, 0]);
        }
        for i in 0..6 {
            ents.push([tk::INT, i, 0, 0]);
        }
        for i in 0..6 {
            ents.push([tk::UINT, i, 0, 0]);
        }
        for i in 0..4 {
            ents.push([tk::FLOAT, i, 0, 0]);
        }
        ents.push([tk::ERROR, 0, 0, tf::HAS_ERROR]);
        ents.push([tk::TUPLE, 1, 0, 0]);
        let pool = vec![0u32];
        let mut base = Tcx::from_view(TyView { ents: &ents, pool: &pool, n_types: ents.len() }, pool.len());

        // Defs:
        // 0: mod
        // 1: trait FnOnce<Args> { type Output; }
        // 2: assoc_ty FnOnce::Output
        // 3: trait FnMut<Args>: FnOnce<Args>
        // 4: trait FromResidual<R>
        // 5: trait Try: FromResidual<<Self as Try>::Residual> { type Output; type Residual; }
        // 6: assoc_ty Try::Output
        // 7: assoc_ty Try::Residual
        // 8: fn try_from_fn<T, N, R, F> where F: FnMut<(usize,)>, <F as FnOnce<(usize,)>>::Output = R,
        //                                     R: Try, <R as Try>::Output = T
        let p_self = base.mk(tk::PARAM, 0, 0);
        let p_args = base.mk(tk::PARAM, 1, 1);
        let p_t = base.mk(tk::PARAM, 0, 10);
        let p_r = base.mk(tk::PARAM, 2, 12);
        let p_f = base.mk(tk::PARAM, 3, 13);
        let usize_ty = ty::UINT0 + 5;
        let tup_usize_args = base.intern_list(&[usize_ty]);
        let tup_usize = base.mk(tk::TUPLE, tup_usize_args, 0);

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

        let n_defs = 9usize;
        let mut pred_first = vec![0u32; n_defs];
        let mut pred_count = vec![0u32; n_defs];
        pred_first[3] = 0;
        pred_count[3] = 1;
        pred_first[5] = 1;
        pred_count[5] = 1;
        pred_first[8] = 2;
        pred_count[8] = 4;
        let w = World {
            defs: vec![
                DefInfo { kind: dk::MOD, parent: NONE, name: 0, node: 0 },
                DefInfo { kind: dk::TRAIT, parent: 0, name: 1, node: 0 },
                DefInfo { kind: dk::ASSOC_TY, parent: 1, name: 2, node: 0 },
                DefInfo { kind: dk::TRAIT, parent: 0, name: 3, node: 0 },
                DefInfo { kind: dk::TRAIT, parent: 0, name: 4, node: 0 },
                DefInfo { kind: dk::TRAIT, parent: 0, name: 5, node: 0 },
                DefInfo { kind: dk::ASSOC_TY, parent: 5, name: 6, node: 0 },
                DefInfo { kind: dk::ASSOC_TY, parent: 5, name: 7, node: 0 },
                DefInfo { kind: dk::FN, parent: 0, name: 8, node: 0 },
            ],
            gen_total: vec![0, 2, 2, 2, 2, 1, 1, 1, 4],
            gen_own: vec![0, 2, 0, 2, 2, 1, 0, 0, 4],
            lang: vec![0; n_defs],
            dflags: vec![0; n_defs],
            ty_of: vec![0; n_defs],
            pred_first,
            pred_count,
            preds: vec![
                Pred { kind: pk::TRAIT, tags: pk::TAG_SUPER, neg: false, a: fnmut_super_args, b: 1 },
                Pred { kind: pk::TRAIT, tags: pk::TAG_SUPER, neg: false, a: try_super_args, b: 4 },
                Pred { kind: pk::TRAIT, tags: pk::TAG_PRED, neg: false, a: f_fn_args, b: 3 },
                Pred { kind: pk::PROJ, tags: pk::TAG_PRED, neg: false, a: f_out_proj, b: p_r },
                Pred { kind: pk::TRAIT, tags: pk::TAG_PRED, neg: false, a: r_try_args, b: 5 },
                Pred { kind: pk::PROJ, tags: pk::TAG_PRED, neg: false, a: r_out_proj, b: p_t },
            ],
            impl_trait: vec![NONE; n_defs],
            tseg: vec![[0, NONE, 0]; n_defs],
            lang_def: LangDefs([NONE; LANG.len()]),
            ..Default::default()
        };

        let (dst, beside_tab) = build_beside(&w, &base, &[8], 2);
        let mut sync_tcx = base.clone();
        let sync_tab = build(&w, &mut sync_tcx, &[8], 2);
        assert_eq!(sync_tcx.n_ents(), dst.n_ents());
        assert_eq!(sync_tcx.pool_len(), dst.pool_len());
        assert_eq!(sync_tab.envs, beside_tab.envs);

        let mut s_new = Solver::new(&w, base.clone());
        let direct_clauses = s_new.env_clauses(8);
        let env_idx = *beside_tab.env_of.get(&8).expect("try_from_fn env") as usize;
        let table_clauses = &beside_tab.envs[env_idx];
        assert_eq!(table_clauses.len(), direct_clauses.len());

        fn same_ty(ta: &Tcx, a: u32, tb: &Tcx, b: u32) -> bool {
            let ea = ta.ent(a);
            let eb = tb.ent(b);
            if ea[0] != eb[0] {
                return false;
            }
            match ea[0] {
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
            let la = ta.list(a);
            let lb = tb.list(b);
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

        // Both `Solver::with_envs` and `Solver::new` must normalize `<R as Try>::Output` -> `T`,
        // `<F as FnOnce<(usize,)>>::Output` -> `R`, and prove `R: Try`, `R: FromResidual<R::Residual>`, and `F: FnOnce`.
        let mut s_env = Solver::with_envs(&w, dst.clone(), beside_tab.view());
        let e_tab = s_env.env_of_def(8);
        let e_new = s_new.env_of_def(8);
        let sol = s_env.project(6, &[p_r], e_tab);
        assert_eq!(s_env.term(&sol), p_t);
        let sol = s_new.project(6, &[p_r], e_new);
        assert_eq!(s_new.term(&sol), p_t);
        let sol = s_env.project(2, &[p_f, tup_usize], e_tab);
        assert_eq!(s_env.term(&sol), p_r);
        let sol = s_new.project(2, &[p_f, tup_usize], e_new);
        assert_eq!(s_new.term(&sol), p_r);
        assert_eq!(s_env.eval(5, &[p_r], e_tab).ans.status, Status::Ok);
        assert_eq!(s_new.eval(5, &[p_r], e_new).ans.status, Status::Ok);
        assert_eq!(s_env.eval(4, &[p_r, r_res_proj], e_tab).ans.status, Status::Ok);
        assert_eq!(s_new.eval(4, &[p_r, r_res_proj], e_new).ans.status, Status::Ok);
        assert_eq!(s_env.eval(1, &[p_f, tup_usize], e_tab).ans.status, Status::Ok);
        assert_eq!(s_new.eval(1, &[p_f, tup_usize], e_new).ans.status, Status::Ok);
    }
}
