//! Param envs for every def at once, before any body is checked (`docs/TYPES.md`, "Param envs ahead of time").
//!
//! A def's env (`Solver::env_clauses`) is the elaborated where-clauses of the defs on its `World::generics_parent` chain
//! (at most 8), and only some defs add clauses: traits (`Self: Trait`) and defs with predicate rows that become clauses.
//! So the env is a function of the chain's *contributors*: two defs with the same contributor list have the same clause list,
//! clause for clause. Pass 1 (a table pass, one thread per def) computes each def's contributor list; pass 2 builds one
//! clause list per distinct list (one solver call per list instead of per body) and interns the types into the base
//! interner; `install` puts the table on the `World`, so every `Solver::new` starts with it and `Chk::new` only
//! looks envs up.

use super::import::Import;
use concorde_resolve::consts::dk;
use concorde_ty::consts::{CONST_TAG, NONE, UNSET, pk, tk};
use concorde_ty::solve_cpu::goal::Clause;
use concorde_ty::solve_cpu::tcx::FxMap;
use concorde_ty::solve_cpu::{Solver, Tcx, World};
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
    let (sv, mut copy) = std::thread::scope(|sc| {
        let copy = sc.spawn(|| {
            let _s = concorde_cpu::trace::span("param envs: copy the interner");
            base.clone()
        });
        let sv = solve(w, base, defs, threads);
        (sv, copy.join().expect("interner copy"))
    });
    let t = finish(sv, &mut copy, defs.len());
    (copy, t)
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
    let span = concorde_cpu::trace::span("param envs: contributors and keys");
    let contrib: Vec<bool> = (0..w.defs.len() as u32).map(|d| contributes(w, base, d)).collect();
    let mut index: FxMap<([u32; CHAIN], usize), u32> = FxMap::default();
    let mut reps: Vec<u32> = vec![];
    let mut env_of = FxMap::default();
    for &d in defs {
        let k = key(w, &contrib, d);
        let e = *index.entry(k).or_insert_with(|| {
            reps.push(d);
            reps.len() as u32 - 1
        });
        env_of.insert(d, e);
    }
    drop(span);
    let keys_ms = t0.elapsed().as_secs_f64() * 1e3;
    let t1 = Instant::now();
    let (n0, p0) = (base.ents.len(), base.pool.len());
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
                    Part { tcx: s.tcx, envs, fresh }
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().expect("env worker")).collect()
    });
    let contributors = contrib.iter().filter(|&&c| c).count();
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
    drop(span);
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
        types_added: dst.ents.len() - n0,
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
fn imported_clause(im: &Import, c: Clause) -> Clause {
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
