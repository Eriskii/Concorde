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
use concorde_ty::dump::{Dump, OracleItems};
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
    let probe = Dump::new(corpus, resolved, lowered, Default::default());
    let mut overrides = HashMap::new();
    for (krate, text, strip) in items {
        let oi = OracleItems::parse(text);
        if let Some(c) = corpus.specs.iter().position(|c| c.name == *krate) {
            overrides.extend(probe.join_paths(&oi, c as u32, strip));
        }
    }
    Dump::new(corpus, resolved, lowered, overrides)
}

fn ms(t: std::time::Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1e3
}

/// `items`: `(crate name, oracle items.txt text)` for the impl numbering; `strip`: the rust-src prefix to remove from
/// file names; `want`: oracle def paths of the bodies to prepare (only plain fns and assoc fns with a body).
pub fn prepare(
    w: &mut World,
    items: &[(&str, String, String)],
    strips: &[String],
    want: &[String],
) -> Result<Prepared, String> {
    let mut st = PrepStats { wanted: want.len(), ..Default::default() };
    let t = std::time::Instant::now();
    let dump = dump_with_items(&w.corpus, &w.resolved, &w.lowered, items);
    let sworld = SWorld::build(&dump);
    let il = &w.lowered.interner;
    let mut tcx = Tcx::from_view(il.view(), il.pool_words());
    let mut sworld = sworld;
    let mut facts = facts_build::facts(&dump, &sworld, &w.resolved, &w.corpus);
    ctor_sigs(&facts, &mut sworld, &mut tcx);
    synth::synth_params(&dump, &w.resolved, &mut facts, &mut sworld, &mut tcx);
    st.ms.push(("tables", ms(t)));

    // Find the wanted fns and their arena nodes in the expander's arena (tokens are the stable identity).
    let t = std::time::Instant::now();
    let ex = &w.ex;
    let mut fn_by_tok: HashMap<u32, u32> = HashMap::new();
    for i in 0..ex.arena.len() {
        if ex.arena.kind(i) == k::FN {
            fn_by_tok.insert(ex.arena.tok_lo[i], i as u32);
        }
    }
    let ast = &w.corpus.parsed.ast;
    let base_len = ex.src.base.len() as u32;
    let n_file_toks = w.corpus.parsed.file_tok[w.corpus.parsed.file_tok.len() - 2];
    let mut picked: Vec<(u32, u32, u32, String)> = vec![]; // (def, fn node, leaf, path)
    for p in want {
        let Some(defs) = facts.by_path.get(p) else { continue };
        let Some(&d) = defs.iter().find(|&&d| matches!(sworld.kind(d), dk::FN | dk::ASSOC_FN)) else {
            st.not_fn += 1;
            continue;
        };
        let node = sworld.defs[d as usize].node;
        let tl = ast.tok_lo.as_slice()[node as usize];
        let Some(&fnode) = fn_by_tok.get(&tl) else { continue };
        if tl >= n_file_toks {
            st.macro_made += 1;
            continue;
        }
        let a = &ex.arena;
        let Some(leaf) = a.children(fnode as usize).find(|&c| a.kind(c) == k::FN_BODY) else {
            st.no_body += 1;
            continue;
        };
        picked.push((d, fnode, leaf as u32, p.clone()));
    }
    st.found = picked.len();
    st.ms.push(("select", ms(t)));

    // Parse and expand the bodies (the expander keeps the results in its arena).
    let t = std::time::Instant::now();
    let mut syn = Syn::new(8)?;
    let leaves: Vec<u32> = picked.iter().map(|p| p.2).collect();
    let bs = w.ex.expand_bodies(&mut syn, &leaves)?;
    st.expand_invocations = bs.invocations;
    st.ms.push(("expand_bodies", ms(t)));

    let t = std::time::Instant::now();
    let ex = &w.ex;
    let mut bodies = vec![];
    let mut body_paths = vec![];
    for (d, fnode, leaf, p) in &picked {
        if let Some(b) = flatten::flatten_fn(ex, *fnode, *leaf, *d) {
            bodies.push(b);
            body_paths.push(p.clone());
        }
    }
    st.ms.push(("flatten", ms(t)));

    // Query batch 1: identifier patterns (do they name a constant or unit item?).
    let t = std::time::Instant::now();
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
    st.queries += q1.len();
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
    // Local scopes, then query batch 2: every other path.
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
    st.queries += q2.len();
    for (i, &(bi, n)) in q2_at.iter().enumerate() {
        let b = &mut bodies[bi];
        if b.res[n as usize] == 0 {
            b.res[n as usize] = r2[i].res;
            b.rest[n as usize] = r2[i].rest;
        }
    }
    st.ms.push(("resolve", ms(t)));

    let t = std::time::Instant::now();
    facts_build::scope_traits(&mut facts, &w.resolved, &sworld, &bodies, &dump);
    st.ms.push(("scopes", ms(t)));
    let fm = FileMap {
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
        base_len,
    };
    Ok(Prepared { facts, sworld, tcx, bodies, body_paths, file_of: fm, stats: st })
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
