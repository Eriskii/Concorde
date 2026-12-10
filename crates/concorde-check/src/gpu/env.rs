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
use concorde_ty::interner::TyView;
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

/// Builds the envs of `defs` on `threads` scoped threads (each interns into its own clone of `tcx`), then imports the
/// new types into `tcx` (the base interner every solver starts from) in env order. The import is the same sequence of
/// interner calls as importing every clause in env order (so the ids do not depend on the thread count), split in
/// three: each worker marks the clauses with a top-level type or list it had not met in an earlier clause of its own
/// envs; this thread imports only those, in env order (every other clause would be memo hits only); then every worker
/// rewrites all of its clauses by memo lookups alone, in parallel.
pub fn build(w: &World, tcx: &mut Tcx, defs: &[u32], threads: usize) -> EnvTable {
    let t0 = Instant::now();
    let span = concorde_cpu::trace::span("param envs: contributors and keys");
    let contrib: Vec<bool> = (0..w.defs.len() as u32).map(|d| contributes(w, tcx, d)).collect();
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
    let (n0, p0) = (tcx.ents.len(), tcx.pool.len());
    let envs = if threads <= 1 {
        let spare = Tcx::from_view(TyView { ents: &[[0; 4]], pool: &[0], n_types: 1 }, 1);
        let mut s = Solver::new(w, std::mem::replace(tcx, spare));
        let envs: Vec<Vec<Clause>> = reps.iter().map(|&d| s.env_clauses(d)).collect();
        *tcx = s.tcx;
        envs
    } else {
        // Env `i` is built by thread `i % threads` (sizes vary from 1 to ~650 clauses, so interleave).
        let base: &Tcx = tcx;
        let reps = &reps;
        let parts: Vec<Part> = std::thread::scope(|sc| {
            let hs: Vec<_> = (0..threads)
                .map(|t| {
                    sc.spawn(move || {
                        let _s = concorde_cpu::trace::span("param envs: worker");
                        let mut s = Solver::new(w, base.clone());
                        let envs: Vec<Vec<Clause>> =
                            reps.iter().skip(t).step_by(threads).map(|&d| s.env_clauses(d)).collect();
                        let fresh = fresh_clauses(&envs, n0 as u32, p0 as u32);
                        Part { tcx: s.tcx, envs, fresh }
                    })
                })
                .collect();
            hs.into_iter().map(|h| h.join().expect("env worker")).collect()
        });
        let span = concorde_cpu::trace::span("param envs: import (serial)");
        let mut ims: Vec<Import> = parts.iter().map(|p| Import::new(&p.tcx, n0, p0)).collect();
        for i in 0..reps.len() {
            let (t, j) = (i % threads, i / threads);
            let env = &parts[t].envs[j];
            for &c in &parts[t].fresh[j] {
                import_clause(&mut ims[t], tcx, env[c as usize]);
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
        (0..reps.len()).map(|i| its[i % threads].next().expect("env of thread")).collect()
    };
    let stats = EnvStats {
        defs: defs.len(),
        contributors: contrib.iter().filter(|&&c| c).count(),
        envs: envs.len(),
        clauses: envs.iter().map(|e| e.len()).sum(),
        max_clauses: envs.iter().map(|e| e.len()).max().unwrap_or(0),
        types_added: tcx.ents.len() - n0,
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
