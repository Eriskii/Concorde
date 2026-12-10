//! Everything that needs the GPU front half: the std world's tables copied into owned Rust data, and the selected
//! bodies parsed, macro-expanded, flattened and name-resolved. After `prepare` the Metal context is not needed.

mod facts_build;
pub mod flatten;
pub mod locals;
pub mod synth;

use crate::ast::{Body, NONE, k};
use crate::facts::Facts;
use concorde_expand::syntax_glue::Syn;
use concorde_front::World;
use concorde_resolve::consts::{NS_VALUE, dk, res, seg};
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

/// Everything `prepare_defs` needs to find a fn's arena nodes again and parse more bodies (built once).
pub struct BodySrc {
    pub fn_by_tok: HashMap<u32, u32>,
    /// First token of each `macro` (2.0) definition -> its module container (built on first use).
    pub macro_scope: HashMap<u32, u32>,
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
        Ok(BodySrc {
            fn_by_tok,
            macro_scope: HashMap::new(),
            syn: Syn::new(8)?,
            n_file_toks,
            base_len: ex.src.base.len() as u32,
        })
    }
}

/// The tables only (no bodies): facts, solver world, interner, with the traits in scope of every module.
pub fn prepare_world(w: &World, dump: &Dump<'_>, strips: &[String]) -> Prepared {
    let mut st = PrepStats::default();
    let t = std::time::Instant::now();
    let sworld = SWorld::build(dump);
    let il = &w.lowered.interner;
    let mut tcx = Tcx::from_view(il.view(), il.pool_words());
    let mut sworld = sworld;
    let mut facts = facts_build::facts(dump, &sworld, &w.resolved, &w.corpus);
    ctor_sigs(&facts, &mut sworld, &mut tcx);
    synth::synth_params(dump, &w.resolved, &mut facts, &mut sworld, &mut tcx);
    synth::anon_array_lens(dump, &mut sworld, &mut tcx);
    st.ms.push(("tables", ms(t)));
    let t = std::time::Instant::now();
    facts_build::scope_traits_all(&mut facts, &w.resolved, &sworld, dump);
    st.ms.push(("scopes", ms(t)));
    let fm = file_map(w, strips);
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
        let b =
            if is_const { flatten::flatten_const(ex, fnode, leaf, d) } else { flatten::flatten_fn(ex, fnode, leaf, d) };
        if let Some(b) = b {
            bodies.push(b);
        }
    }
    resolve_bodies(ex, w, dump, src, facts, sworld, &mut bodies)?;
    Ok(bodies)
}

/// The anonymous const at the `ARRAY_LEN` node `len` (a node of the header arena) in the signature of fn `owner`,
/// parsed, expanded, flattened and resolved as `fn() -> usize { expr }` with `owner`'s scope and generics.
#[allow(clippy::too_many_arguments)]
pub fn prepare_sig_const(
    ex: &mut concorde_expand::driver::Expander,
    w: &WorldRefs<'_>,
    dump: &Dump<'_>,
    src: &mut BodySrc,
    facts: &Facts,
    sworld: &SWorld,
    owner: u32,
    len: u32,
) -> Result<Option<Body>, String> {
    let node = sworld.defs[owner as usize].node;
    let ast = &w.corpus.parsed.ast;
    let (ftl, ltl) = (ast.tok_lo.as_slice()[node as usize], ast.tok_lo.as_slice()[len as usize]);
    let a = &ex.arena;
    // A fn's subtree; for a field (`TypeId { data: [..; N] }`) the whole arena (rare).
    let (fnode, range) = match src.fn_by_tok.get(&ftl) {
        Some(&f) => (f, f as usize..a.end(f as usize)),
        None => (NONE, 0..a.len()),
    };
    let Some(leaf) = range.into_iter().find(|&i| a.kind(i) == k::ARRAY_LEN && a.tok_lo[i] == ltl) else {
        return Ok(None);
    };
    let fnode = if fnode == NONE { leaf as u32 } else { fnode };
    ex.expand_bodies(&mut src.syn, &[leaf as u32])?;
    let Some(mut b) = flatten::flatten_const(ex, fnode, leaf as u32, owner) else { return Ok(None) };
    b.ret_override = concorde_ty::consts::ty::UINT0 + 5;
    let mut one = [b];
    resolve_bodies(ex, w, dump, src, facts, sworld, &mut one)?;
    let [b] = one;
    Ok(Some(b))
}

/// Query batches 1 and 2: identifier patterns that name items, then every other path of the bodies.
fn resolve_bodies(
    ex: &concorde_expand::driver::Expander,
    w: &WorldRefs<'_>,
    dump: &Dump<'_>,
    src: &mut BodySrc,
    facts: &Facts,
    sworld: &SWorld,
    bodies: &mut [Body],
) -> Result<(), String> {
    let arena = w.corpus.input().arena;
    // A path inside a block that declares items resolves in that block's module (the innermost one); `self::` and
    // `super::` still start at the enclosing module.
    // `self::` / `super::` in a fn declared in a block (`fn runtime` of `const_eval_select!`) start at the module
    // around the outermost fn, as in rustc: anonymous block modules do not count.
    let mut block_mods: HashMap<u32, u32> = HashMap::new();
    if !facts.block_scope.is_empty() {
        let blocks: std::collections::HashSet<u32> = facts.block_scope.values().copied().collect();
        for x in dump.defs.iter().filter(|x| x.kind == dk::MOD && blocks.contains(&x.cidx)) {
            let mut p = x.parent;
            for _ in 0..64 {
                if p == NONE {
                    break;
                }
                let y = dump.defs[p as usize];
                if y.kind == dk::MOD && y.cidx != NONE && !dump.sym(y.name).starts_with("{block") {
                    block_mods.insert(x.cidx, y.cidx);
                    break;
                }
                p = y.parent;
            }
        }
    }
    let scope_at = |b: &Body, n: u32, first: u32| {
        let module = dump.defs[b.def as usize].module;
        if first == seg::SELF_MOD || first == seg::SUPER {
            return block_mods.get(&module).copied().unwrap_or(module);
        }
        if !facts.body_scope.contains_key(&b.def) {
            return module;
        }
        let mut x = n;
        for _ in 0..4096 {
            if x == NONE {
                break;
            }
            if b.kind[x as usize] == k::E_BLOCK {
                if let Some(&c) = facts.block_scope.get(&(b.def, b.tok[x as usize])) {
                    return c;
                }
            }
            x = b.parent[x as usize];
        }
        module
    };
    let mut q1: Vec<Query> = vec![];
    let mut q1_at: Vec<(usize, u32)> = vec![];
    for (bi, b) in bodies.iter().enumerate() {
        for n in 0..b.len() as u32 {
            if b.kind[n as usize] == k::PAT_IDENT && b.fl(n) & (k::F_PAT_REF | k::F_PAT_MUT | k::F_HAS_SUB) == 0 {
                q1.push(Query {
                    segs: vec![b.payload[n as usize]],
                    scope: scope_at(b, n, NONE),
                    def: b.def,
                    ns: NS_VALUE,
                });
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
        let qs = {
            let mut wk = locals::Walker::new(b, &pi);
            wk.run();
            std::mem::take(&mut wk.queries)
        };
        for q in qs {
            let scope = scope_at(b, q.node, q.segs.first().copied().unwrap_or(NONE));
            q2.push(Query { segs: q.segs, scope, def, ns: q.ns });
            q2_at.push((bi, q.node));
        }
        for (&n, &(r, _)) in ip {
            b.res[n as usize] = r;
        }
    }
    let mut r2 = w.resolved.query(&w.ctx, &arena, &q2)?;
    // Batch 3: a path a `macro` (2.0) wrote that is not found where the body is resolves at the macro's definition
    // (def-site hygiene: `const_eval_select(..)` inside `const_eval_select!`).
    let mut q3: Vec<Query> = vec![];
    let mut q3_at: Vec<usize> = vec![];
    for (i, &(bi, n)) in q2_at.iter().enumerate() {
        if (r2[i].res == 0 || res::class(r2[i].res) == res::ERR) && bodies[bi].res[n as usize] == 0 {
            if let Some(scope) = def_site_scope(ex, w, dump, src, bodies[bi].tok[n as usize]) {
                q3.push(Query { scope, ..q2[i].clone() });
                q3_at.push(i);
            }
        }
    }
    if !q3.is_empty() {
        let r3 = w.resolved.query(&w.ctx, &arena, &q3)?;
        for (j, &i) in q3_at.iter().enumerate() {
            if r3[j].res != 0 && res::class(r3[j].res) != res::ERR {
                r2[i] = r3[j];
            }
        }
    }
    for (i, &(bi, n)) in q2_at.iter().enumerate() {
        let b = &mut bodies[bi];
        if b.res[n as usize] == 0 {
            b.res[n as usize] = r2[i].res;
            b.rest[n as usize] = r2[i].rest;
        }
    }
    Ok(())
}

/// The module container of the `macro` (2.0) whose definition made token `tok` (its innermost opaque mark).
fn def_site_scope(
    ex: &concorde_expand::driver::Expander,
    w: &WorldRefs<'_>,
    dump: &Dump<'_>,
    src: &mut BodySrc,
    tok: u32,
) -> Option<u32> {
    let mut c = *ex.toks.ctx.get(tok as usize)?;
    let mut m = None;
    for _ in 0..256 {
        if c == 0 {
            break;
        }
        let d = ex.hyg.ctx[c as usize];
        if d.transp == concorde_expand::hygiene::TRANSP_OPAQUE {
            m = ex.hyg.expn.get(d.expn as usize).map(|x| x.macro_id);
            break;
        }
        c = d.parent;
    }
    let def_node = ex.macros.get(m? as usize)?.def_node;
    let key = *ex.arena.tok_lo.get(def_node as usize)?;
    if src.macro_scope.is_empty() {
        let tl = w.corpus.parsed.ast.tok_lo.as_slice();
        for d in dump.defs.iter().filter(|d| d.kind == dk::MACRO && d.node != NONE) {
            src.macro_scope.insert(tl[d.node as usize], d.module);
        }
    }
    src.macro_scope.get(&key).copied()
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
        match p
            .facts
            .by_path
            .get(pth)
            .and_then(|d| d.iter().find(|&&d| matches!(p.sworld.kind(d), dk::FN | dk::ASSOC_FN)))
        {
            Some(&d) => {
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
