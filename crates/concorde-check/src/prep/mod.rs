//! Everything that needs the GPU front half: the std world's tables copied into owned Rust data, and the selected
//! bodies parsed, macro-expanded, flattened and name-resolved. After `prepare` the Metal context is not needed.

mod facts_build;
pub mod flatten;
pub mod locals;
mod synth;

use crate::ast::{Body, NONE, k};
use crate::facts::Facts;
use concorde_expand::syntax_glue::Syn;
use concorde_front::World;
use concorde_resolve::consts::{NS_VALUE, dk, res};
use concorde_resolve::query::Query;
use concorde_ty::dump::{DefPaths, Dump, OracleItems};
use concorde_ty::solve_cpu::{Tcx, World as SWorld};
use std::collections::HashMap;

pub struct Prepared {
    pub facts: Facts,
    pub sworld: SWorld,
    pub tcx: Tcx,
    pub bodies: Vec<Body>,
    /// Oracle path of each body's root.
    pub body_paths: Vec<String>,
    pub file_of: FileMap,
    pub stats: PrepStats,
}

#[derive(Default, Debug)]
pub struct PrepStats {
    pub wanted: usize,
    pub found: usize,
    pub macro_made: usize,
    pub not_fn: usize,
    pub no_body: usize,
    pub expand_invocations: usize,
    pub queries: usize,
    pub ms: Vec<(&'static str, f64)>,
}

/// Global byte offset -> (file path as the oracle spells it, offset in the file).
pub struct FileMap {
    pub starts: Vec<u32>,
    pub names: Vec<String>,
    pub base_len: u32,
}

impl FileMap {
    pub fn locate(&self, lo: u32) -> Option<(&str, u32)> {
        if lo >= self.base_len || lo == NONE {
            return None;
        }
        let f = self.starts.partition_point(|&s| s <= lo).checked_sub(1)?;
        Some((&self.names[f], lo - self.starts[f]))
    }
    /// `FILE:LO-HI` as the oracle prints spans.
    pub fn key(&self, sp: [u32; 2]) -> Option<String> {
        let (f, lo) = self.locate(sp[0])?;
        let (_, hi_loc) = self.locate(sp[1].saturating_sub(1))?;
        Some(format!("{f}:{lo}-{}", hi_loc + 1))
    }
}

pub fn dump_with_items<'a>(
    corpus: &'a concorde_resolve::harness::Corpus,
    resolved: &'a concorde_resolve::Resolved,
    lowered: &'a concorde_ty::Lowered,
    items: &[(&str, String, String)],
) -> Dump<'a> {
    let mut dump = Dump::new(corpus, resolved, lowered, Default::default());
    // The span join reads defs and spans only (no paths), so the overrides go into the same dump.
    let mut overrides = HashMap::new();
    for (krate, text, strip) in items {
        let oi = OracleItems::parse(text);
        if let Some(c) = corpus.specs.iter().position(|c| c.name == *krate) {
            overrides.extend(dump.join_paths(&oi, c as u32, strip));
        }
    }
    dump.path_override = overrides;
    dump
}

fn ms(t: std::time::Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1e3
}

/// Everything `prepare_defs` needs to find a fn's arena nodes again and parse more bodies (built once).
pub struct BodySrc {
    pub fn_by_tok: HashMap<u32, u32>,
    pub syn: Syn,
    pub n_file_toks: u32,
    pub base_len: u32,
}

impl BodySrc {
    pub fn new(w: &World) -> Result<BodySrc, String> {
        let ex = &w.ex;
        let mut fn_by_tok: HashMap<u32, u32> = HashMap::new();
        for i in 0..ex.arena.len() {
            if matches!(ex.arena.kind(i), k::FN | k::CONST | k::STATIC) {
                fn_by_tok.insert(ex.arena.tok_lo[i], i as u32);
            }
        }
        let n_file_toks = w.corpus.parsed.file_tok[w.corpus.parsed.file_tok.len() - 2];
        Ok(BodySrc { fn_by_tok, syn: Syn::new(8)?, n_file_toks, base_len: ex.src.base.len() as u32 })
    }
}

/// Hands `&T` to the scoped workers of `prepare_world`. The world's tables live in shared-storage Metal buffers of
/// completed batches: the workers only read their host memory (and `Dump`'s path cache is behind a lock); no Metal
/// object is retained, released or encoded with from these threads.
struct Ro<'a, T: ?Sized>(&'a T);
unsafe impl<T: ?Sized> Sync for Ro<'_, T> {}
unsafe impl<T: ?Sized> Send for Ro<'_, T> {}
impl<T: ?Sized> Clone for Ro<'_, T> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T: ?Sized> Copy for Ro<'_, T> {}

/// The tables only (no bodies): facts, solver world, interner, with the traits in scope of every module. Everything
/// that does not need the solver world runs on scoped threads next to `SWorld::build`: def paths, the traits in
/// scope, the interner copy, symbol texts, the file map, the impl-Trait scan and the facts the dump alone gives.
pub fn prepare_world(w: &World, dump: &Dump<'_>, strips: &[String]) -> Prepared {
    let mut st = PrepStats::default();
    let t = std::time::Instant::now();
    let (wr, dr) = (Ro(w), Ro(dump));
    let il = &w.lowered.interner;
    let (view, pool_words) = (il.view(), il.pool_words());
    let (facts, sworld, tcx, fm) = std::thread::scope(|sc| {
        let paths = sc.spawn(move || {
            let dump = dr;
            DefPaths::build(dump.0)
        });
        let scopes = sc.spawn(move || {
            let (w, dump) = (wr, dr);
            facts_build::scope_traits_all(&w.0.resolved, dump.0, facts_build::preludes(dump.0))
        });
        let tcx = sc.spawn(move || Tcx::from_view(view, pool_words));
        let syms = sc.spawn(move || {
            let w = wr;
            facts_build::sym_texts(&w.0.corpus)
        });
        let fm = sc.spawn(move || {
            let w = wr;
            file_map(w.0, strips)
        });
        let sites = sc.spawn(move || {
            let dump = dr;
            synth::impl_trait_sites(dump.0)
        });
        let facts = sc.spawn(move || {
            let dump = dr;
            facts_build::facts(dump.0)
        });
        let mut sworld = SWorld::build(dump);
        let mut facts = facts.join().unwrap();
        facts_build::facts_world(&mut facts, &sworld);
        facts.paths = paths.join().unwrap();
        facts.syms = syms.join().unwrap();
        let mut tcx = tcx.join().unwrap();
        ctor_sigs(&facts, &mut sworld, &mut tcx);
        let sites = sites.join().unwrap();
        synth::synth_params(dump, &w.resolved, &mut facts, &mut sworld, &mut tcx, &sites);
        facts.scope_traits = scopes.join().unwrap();
        let fm = fm.join().unwrap();
        (facts, sworld, tcx, fm)
    });
    st.ms.push(("tables", ms(t)));
    Prepared { facts, sworld, tcx, bodies: vec![], body_paths: vec![], file_of: fm, stats: st }
}

fn file_map(w: &World, strips: &[String]) -> FileMap {
    FileMap {
        starts: w.corpus.parsed.file_start[..w.corpus.parsed.paths.len().saturating_sub(1)].to_vec(),
        names: w.corpus.parsed.paths[..w.corpus.parsed.paths.len().saturating_sub(1)]
            .iter()
            .map(|p| {
                let mut t = p.to_string_lossy().to_string();
                for s in strips {
                    t = t.replace(s.as_str(), "");
                }
                t.replace("library/core/src/../../", "library/")
            })
            .collect(),
        base_len: w.ex.src.base.len() as u32,
    }
}

/// The parts of a `World` that body preparation reads (the expander is passed separately, mutably).
pub struct WorldRefs<'a> {
    pub corpus: &'a concorde_resolve::harness::Corpus,
    pub resolved: &'a concorde_resolve::Resolved,
    pub ctx: &'a concorde_gpu::MetalContext,
}

/// Parses, expands, flattens and name-resolves the bodies of the fn defs `defs` (those that have one, in order).
pub fn prepare_defs(
    ex: &mut concorde_expand::driver::Expander,
    w: &WorldRefs<'_>,
    dump: &Dump<'_>,
    src: &mut BodySrc,
    facts: &Facts,
    sworld: &SWorld,
    defs: &[u32],
) -> Result<Vec<Body>, String> {
    let mut picked: Vec<(u32, u32, u32)> = vec![];
    for &d in defs {
        if !matches!(sworld.kind(d), dk::FN | dk::ASSOC_FN | dk::CONST | dk::ASSOC_CONST | dk::STATIC) {
            continue;
        }
        let node = sworld.defs[d as usize].node;
        let tl = w.corpus.parsed.ast.tok_lo.as_slice()[node as usize];
        let Some(&fnode) = src.fn_by_tok.get(&tl) else { continue };
        let a = &ex.arena;
        let is_const = matches!(sworld.kind(d), dk::CONST | dk::ASSOC_CONST | dk::STATIC);
        let want_kind = if is_const { k::CONST_INIT } else { k::FN_BODY };
        let Some(leaf) = a.children(fnode as usize).find(|&c| a.kind(c) == want_kind) else { continue };
        picked.push((d, fnode, leaf as u32));
    }
    let leaves: Vec<u32> = picked.iter().map(|p| p.2).collect();
    ex.expand_bodies(&mut src.syn, &leaves)?;
    let mut bodies = vec![];
    for &(d, fnode, leaf) in &picked {
        let is_const = matches!(sworld.kind(d), dk::CONST | dk::ASSOC_CONST | dk::STATIC);
        let b = if is_const { flatten::flatten_const(ex, fnode, leaf, d) } else { flatten::flatten_fn(ex, fnode, leaf, d) };
        if let Some(b) = b {
            bodies.push(b);
        }
    }
    resolve_bodies(w, dump, facts, sworld, &mut bodies)?;
    Ok(bodies)
}

/// Query batches 1 and 2: identifier patterns that name items, then every other path of the bodies.
fn resolve_bodies(
    w: &WorldRefs<'_>,
    dump: &Dump<'_>,
    facts: &Facts,
    sworld: &SWorld,
    bodies: &mut [Body],
) -> Result<(), String> {
    let arena = w.corpus.input().arena;
    let scope_of = |d: u32| dump.defs[d as usize].module;
    let mut q1: Vec<Query> = vec![];
    let mut q1_at: Vec<(usize, u32)> = vec![];
    for (bi, b) in bodies.iter().enumerate() {
        for n in 0..b.len() as u32 {
            if b.kind[n as usize] == k::PAT_IDENT && b.fl(n) & (k::F_PAT_REF | k::F_PAT_MUT | k::F_HAS_SUB) == 0 {
                q1.push(Query { segs: vec![b.payload[n as usize]], scope: scope_of(b.def), def: b.def, ns: NS_VALUE });
                q1_at.push((bi, n));
            }
        }
    }
    let r1 = w.resolved.query(&w.ctx, &arena, &q1)?;
    let mut is_path: Vec<HashMap<u32, (u32, u32)>> = vec![HashMap::new(); bodies.len()];
    for (i, &(bi, n)) in q1_at.iter().enumerate() {
        let r = r1[i];
        if r.res != 0 && r.rest == 0 && res::class(r.res) == res::DEF {
            let kd = sworld.kind(res::payload(r.res));
            let unit = facts.ctor.get(res::payload(r.res) as usize).copied() == Some(0);
            if matches!(kd, dk::CONST | dk::ASSOC_CONST | dk::STATIC)
                || (matches!(kd, dk::VARIANT | dk::STRUCT) && unit)
            {
                is_path[bi].insert(n, (r.res, 0));
            }
        }
    }
    let mut q2: Vec<Query> = vec![];
    let mut q2_at: Vec<(usize, u32)> = vec![];
    for (bi, b) in bodies.iter_mut().enumerate() {
        let (def, ip) = (b.def, &is_path[bi]);
        let pi = |n: u32| ip.contains_key(&n);
        let mut wk = locals::Walker::new(b, &pi);
        wk.run();
        let qs = std::mem::take(&mut wk.queries);
        for q in qs {
            q2.push(Query { segs: q.segs, scope: scope_of(def), def, ns: q.ns });
            q2_at.push((bi, q.node));
        }
        for (&n, &(r, _)) in ip {
            b.res[n as usize] = r;
        }
    }
    let r2 = w.resolved.query(&w.ctx, &arena, &q2)?;
    for (i, &(bi, n)) in q2_at.iter().enumerate() {
        let b = &mut bodies[bi];
        if b.res[n as usize] == 0 {
            b.res[n as usize] = r2[i].res;
            b.rest[n as usize] = r2[i].rest;
        }
    }
    Ok(())
}

/// `items`: `(crate name, oracle items.txt text)` for the impl numbering; `strip`: the rust-src prefix to remove from
/// file names; `want`: oracle def paths of the bodies to prepare (only plain fns and assoc fns with a body).
pub fn prepare(
    w: &mut World,
    items: &[(&str, String, String)],
    strips: &[String],
    want: &[String],
) -> Result<Prepared, String> {
    let dump = dump_with_items(&w.corpus, &w.resolved, &w.lowered, items);
    let mut p = prepare_world(w, &dump, strips);
    let mut st = PrepStats { wanted: want.len(), ..Default::default() };
    let mut src = BodySrc::new(w)?;
    let mut defs = vec![];
    let mut paths = vec![];
    for pth in want {
        match p.facts.paths.find(pth).find(|&d| matches!(p.sworld.kind(d), dk::FN | dk::ASSOC_FN)) {
            Some(d) => {
                defs.push(d);
                paths.push(pth.clone());
            }
            None => st.not_fn += 1,
        }
    }
    let t = std::time::Instant::now();
    // The oracle comparison skips bodies defined inside macro output: rustc's spans for them point into the macro,
    // so span-keyed comparison is unreliable. (`prepare_defs` itself prepares them; the driver needs them.)
    let ast = &w.corpus.parsed.ast;
    let mut bodies = vec![];
    let mut body_paths = vec![];
    for (d, pth) in defs.iter().zip(paths) {
        let node = p.sworld.defs[*d as usize].node;
        if ast.tok_lo.as_slice()[node as usize] >= src.n_file_toks {
            st.macro_made += 1;
            continue;
        }
        let refs = WorldRefs { corpus: &w.corpus, resolved: &w.resolved, ctx: &w.ctx };
        let mut one = prepare_defs(&mut w.ex, &refs, &dump, &mut src, &p.facts, &p.sworld, &[*d])?;
        if let Some(b) = one.pop() {
            bodies.push(b);
            body_paths.push(pth);
        }
    }
    st.found = bodies.len();
    st.ms.push(("bodies", ms(t)));
    st.ms.extend(p.stats.ms.drain(..));
    p.bodies = bodies;
    p.body_paths = body_paths;
    p.stats = st;
    Ok(p)
}

/// Tuple-struct and tuple-variant constructors are functions: give their defs a fn-pointer type (the solver's
/// `Fn*` builtins and `inst_sig` read `ty_of`), over the ADT's identity arguments.
fn ctor_sigs(f: &Facts, w: &mut SWorld, tcx: &mut Tcx) {
    use concorde_ty::consts::{tk, ty};
    for d in 0..w.defs.len() as u32 {
        if f.ctor[d as usize] != 1 || !matches!(w.kind(d), dk::STRUCT | dk::VARIANT) {
            continue;
        }
        let adt = if w.kind(d) == dk::VARIANT { w.parent(d) } else { d };
        let Some(params) = f.param_defs.get(&adt) else {
            if w.gen_total[adt as usize] != 0 {
                continue;
            }
            // No generics.
            let fields = f.fields.get(&d).cloned().unwrap_or_default();
            let mut l = vec![0u32];
            l.extend(fields.iter().map(|&x| w.ty_of[x as usize]));
            l.push(tcx.adt(adt, &[]));
            let lid = tcx.intern_list(&l);
            w.ty_of[d as usize] = tcx.mk(tk::FN_PTR, lid, 0);
            continue;
        };
        if f.const_params.contains_key(&adt) || params.len() != w.gen_total[adt as usize] as usize {
            continue;
        }
        let ident: Vec<u32> =
            params.iter().map(|&p| tcx.mk(tk::PARAM, f.param_index[&p], w.defs[p as usize].name)).collect();
        let fields = f.fields.get(&d).cloned().unwrap_or_default();
        let mut l = vec![0u32];
        l.extend(fields.iter().map(|&x| w.ty_of[x as usize]));
        l.push(tcx.adt(adt, &ident));
        let lid = tcx.intern_list(&l);
        w.ty_of[d as usize] = tcx.mk(tk::FN_PTR, lid, 0);
    }
    let _ = ty::UNIT;
}
