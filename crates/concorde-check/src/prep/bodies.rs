//! The body side of preparation, batched: every requested body is parsed and macro-expanded in one expander call
//! (a front run with `Options::bodies` has done that already), flattened on worker threads, and given its paths: from
//! the front's GPU body resolver (`World::bodies`, mapped onto the flat bodies by `records`), or, for a body the front
//! has no records of (or a front run without `Options::bodies`), by the CPU locals walk and two batched query sets on
//! the GPU (`Resolved::query`, split into command buffers of at most `QUERY_CHUNK` queries). Nothing is prepared
//! twice.

use super::flat::{Flat, prepare_flat};
use super::flatten;
use super::locals;
use super::{PrepStats, Prepared, WorldRefs, dump_with_items, ms, prepare_world};
use crate::ast::{Body, k};
use crate::facts::Facts;
use concorde_cpu::{FxMap, FxSet};
use concorde_expand::driver::Expander;
use concorde_expand::syntax_glue::Syn;
use concorde_front::World;
use concorde_resolve::consts::{NS_VALUE, dk, res};
use concorde_resolve::query::{Query, QueryResult};
use concorde_ty::dump::Dump;
use concorde_ty::solve_cpu::World as SWorld;
use std::time::Instant;

/// Queries per command buffer: the query kernel takes well under a microsecond per path, so this stays far below the
/// GPU-time limit of one command buffer.
pub const QUERY_CHUNK: usize = 1 << 18;

/// Everything `prepare_batch` needs to find a fn's arena nodes again and parse more bodies (built once).
pub struct BodySrc {
    pub fn_by_tok: FxMap<u32, u32>,
    /// The CPU parser: macro outputs, and the bodies themselves when there is no GPU parser.
    pub syn: Syn,
    /// The GPU parser for the batch of body leaves (`GpuSyn`); `CONCORDE_BODY_PARSE=cpu` leaves it out.
    pub gpu: Option<concorde_syntax::parse::Parser>,
    pub n_file_toks: u32,
    pub base_len: u32,
    /// The index of each body leaf (expander node) in the front's body path records.
    pub leaf_rec: concorde_cpu::FxMap<u32, u32>,
    /// Bodies flattened while the front's last stages ran (`preflat.rs`), taken by `prepare_batch`.
    pub pre: Option<super::preflat::PreFlat>,
}

impl BodySrc {
    pub fn new(w: &World) -> Result<BodySrc, String> {
        BodySrc::with_items(w, None)
    }

    /// `new`, with the item nodes by first token (`items_by_tok`) made already (beside the front, `preflat`).
    pub fn with_items(w: &World, fn_by_tok: Option<FxMap<u32, u32>>) -> Result<BodySrc, String> {
        let ex = &w.ex;
        let fn_by_tok = fn_by_tok.unwrap_or_else(|| items_by_tok(ex));
        let n_file_toks = w.corpus.parsed.file_tok[w.corpus.parsed.file_tok.len() - 2];
        let front_parsed = w.bodies.is_some() || w.timings.bodies > 0.0;
        let gpu = if front_parsed || std::env::var("CONCORDE_BODY_PARSE").is_ok_and(|v| v == "cpu") {
            None
        } else {
            Some(concorde_syntax::parse::Parser::new(&w.ctx)?)
        };
        let leaf_rec = w.bodies.as_ref().map(|b| super::records::leaf_index(b, &w.merged_old)).unwrap_or_default();
        Ok(BodySrc {
            fn_by_tok,
            syn: Syn::shared()?,
            gpu,
            n_file_toks,
            base_len: ex.src.base.len() as u32,
            leaf_rec,
            pre: None,
        })
    }
}

/// The fn, const, static, struct, union, enum and type alias nodes of the expander's arena by their first token (the
/// last such node for a token): how a def's header node finds its arena node.
pub fn items_by_tok(ex: &Expander) -> FxMap<u32, u32> {
    let n = ex.arena.len();
    let scan = |lo: usize, hi: usize| -> Vec<(u32, u32)> {
        let mut out = Vec::with_capacity((hi - lo) / 32);
        for i in lo..hi {
            // A delegated fn's node is its `REUSE` or `REUSE_ITEM` (`prep/deleg.rs`).
            if matches!(
                ex.arena.kind(i),
                k::FN
                    | k::CONST
                    | k::STATIC
                    | k::STRUCT
                    | k::UNION
                    | k::ENUM
                    | k::TYPE_ALIAS
                    | k::REUSE
                    | k::REUSE_ITEM
            ) {
                out.push((ex.arena.tok_lo[i], i as u32));
            }
        }
        out
    };
    if n < 65_536 {
        let hits = scan(0, n);
        let mut fn_by_tok: FxMap<u32, u32> = FxMap::with_capacity_and_hasher(hits.len(), Default::default());
        for (tok, idx) in hits {
            fn_by_tok.insert(tok, idx);
        }
        return fn_by_tok;
    }
    const PIECES: usize = 4;
    let per = n.div_ceil(PIECES);
    let scan_ref = &scan;
    let parts: Vec<Vec<(u32, u32)>> = std::thread::scope(|sc| {
        let hs: Vec<_> = (1..PIECES)
            .map(|p| {
                let lo = (p * per).min(n);
                let hi = ((p + 1) * per).min(n);
                sc.spawn(move || scan_ref(lo, hi))
            })
            .collect();
        let mut out = Vec::with_capacity(PIECES);
        out.push(scan_ref(0, per.min(n)));
        out.extend(hs.into_iter().map(|h| h.join().expect("items_by_tok chunk")));
        out
    });
    let total: usize = parts.iter().map(|v| v.len()).sum();
    let mut fn_by_tok: FxMap<u32, u32> = FxMap::with_capacity_and_hasher(total, Default::default());
    for part in parts {
        for (tok, idx) in part {
            fn_by_tok.insert(tok, idx);
        }
    }
    fn_by_tok
}

/// Why a def with a body was not prepared.
pub mod why {
    pub const NO_NODE: &str = "parse: item node not found in the expander arena";
    pub const PARSE_ERROR: &str = "parse: syntax error in the body";
    pub const NOT_PARSED: &str = "parse: body was not parsed";
    pub const FLATTEN: &str = "prepare: flattening failed";
}

/// The result of preparing a batch of defs.
#[derive(Default)]
pub struct BodyBatch {
    /// Prepared bodies, in the order of the requested defs.
    pub bodies: Vec<Body>,
    /// Defs with a body that was not prepared, and why (`why::*`).
    pub fails: Vec<(u32, &'static str)>,
    /// Requested defs of a body kind with nothing to prepare: foreign fns, required trait methods, assoc consts
    /// without a default.
    pub no_body: usize,
    /// Defs that have a body (prepared or failed).
    pub with_body: usize,
    /// Bodies parsed without a syntax error.
    pub parsed: usize,
    /// Macro invocations expanded inside the bodies, and those that failed (the body is still prepared).
    pub invocations: usize,
    pub expand_failed: usize,
    pub queries: usize,
    /// Paths of the prepared bodies that resolved to nothing.
    pub unresolved: usize,
    /// Prepared bodies whose paths came from the front's GPU body resolver, and those resolved here on the CPU.
    pub gpu_resolved: usize,
    pub cpu_resolved: usize,
    /// Items declared inside the prepared bodies (fns, consts, `use`, extern blocks, ..), and how many bodies have
    /// some. With `Options::bodies` they have DefIds (their bodies are bodies of their own); without, they have none,
    /// so they are neither checked nor compiled and paths to them do not resolve.
    pub inner_items: usize,
    pub bodies_with_items: usize,
    /// Macro calls left unexpanded in the prepared bodies.
    pub unexpanded: usize,
    /// GPU time of the body parse (0 when the CPU parsed).
    pub parse_gpu_ms: f64,
    pub ms: Vec<(&'static str, f64)>,
}

/// Parses, expands, flattens and name-resolves the bodies of the defs `defs` (fns, assoc fns, consts, assoc consts and
/// statics that have one; a const initializer is wrapped as `fn() -> T { init }`), in one batch: `prepare_flat`, then
/// `resolve_flat`.
#[allow(clippy::too_many_arguments)]
pub fn prepare_batch(
    ex: &mut Expander,
    w: &WorldRefs<'_>,
    dump: &Dump<'_>,
    src: &mut BodySrc,
    facts: &Facts,
    sworld: &SWorld,
    defs: &[u32],
    threads: usize,
) -> Result<BodyBatch, String> {
    let flat = prepare_flat(ex, w, src, sworld, defs, threads)?;
    resolve_flat(flat, ex, w, dump, src, facts, sworld, threads)
}

/// The second half of `prepare_batch`: the paths of the flattened bodies, from the front's records (`w.bodies`, found
/// by `src.leaf_rec`, with the blocks' traits of `facts.block_traits`) where it has them, else resolved here.
#[allow(clippy::too_many_arguments)]
pub fn resolve_flat(
    flat: Flat,
    ex: &Expander,
    w: &WorldRefs<'_>,
    dump: &Dump<'_>,
    src: &BodySrc,
    facts: &Facts,
    sworld: &SWorld,
    threads: usize,
) -> Result<BodyBatch, String> {
    let Flat { mut out, leaf_of, deleg, applied } = flat;
    // Paths: the front's records where it has them, the CPU walk and query sets for the rest.
    let t = Instant::now();
    let _span = concorde_cpu::trace::span("prep: records onto the flat bodies");
    let mut cpu: Vec<usize> = Vec::new();
    let (mut q, mut unresolved) = (0usize, 0usize);
    let mut has_wk = false;
    let body_stats = |out: &mut BodyBatch, has_wk: &mut bool| {
        for b in &out.bodies {
            out.inner_items += b.n_items as usize;
            out.bodies_with_items += (b.n_items > 0) as usize;
            out.unexpanded += b.n_unexpanded as usize;
            *has_wk |= b.wk;
        }
    };
    match (applied, w.bodies) {
        // The records are on already: the block traits of the bodies that have records (few have any).
        (Some(got), _) => {
            body_stats(&mut out, &mut has_wk);
            // The bodies are in def order (`pick`), each def once.
            let by_def = |d: u32| out.bodies.binary_search_by_key(&d, |b| b.def).ok();
            let sorted = out.bodies.windows(2).all(|x| x[0].def < x[1].def);
            let mut with: Vec<usize> = match sorted {
                true => facts.block_traits.keys().filter_map(|&d| by_def(d)).collect(),
                false => {
                    (0..out.bodies.len()).filter(|&i| facts.block_traits.contains_key(&out.bodies[i].def)).collect()
                }
            };
            with.sort_unstable();
            for i in with {
                let b = &mut out.bodies[i];
                if got[i].is_some()
                    && let Some(blocks) = facts.block_traits.get(&b.def)
                {
                    super::records::add_blocks(b, blocks, w.merged_old);
                }
            }
            cpu = got.iter().enumerate().filter(|x| x.1.is_none()).map(|x| x.0).collect();
            for (n, u) in got.into_iter().flatten() {
                q += n;
                unresolved += u;
            }
            out.ms.push(("resolve: GPU body records onto the flat bodies [cpu, threads]", ms(t)));
        }
        // Fused pass: body stats + `wk` check + record/block-trait attachment on warm pool threads with one reusable
        // `by_old` scratch buffer per worker (zero per-body heap allocation, no intermediate `work`/`got` vecs).
        (None, Some(br)) => {
            const REC_CHUNK: usize = 128;
            let n = out.bodies.len();
            let leaf_rec = &src.leaf_rec;
            let merged_old = w.merged_old;
            let defs = &sworld.defs;
            let has_blocks = !facts.block_traits.is_empty();
            let n_chunks = n.div_ceil(REC_CHUNK);
            let n_threads = threads.max(1).min(n_chunks.max(1));
            if n_threads == 1 {
                let mut buf: Vec<(u32, u32)> = Vec::with_capacity(256);
                for (i, (b, &leaf)) in out.bodies.iter_mut().zip(leaf_of.iter()).enumerate() {
                    out.inner_items += b.n_items as usize;
                    out.bodies_with_items += (b.n_items > 0) as usize;
                    out.unexpanded += b.n_unexpanded as usize;
                    has_wk |= b.wk;
                    if let Some(&t) = leaf_rec.get(&leaf) {
                        let recs = br.of(t as usize);
                        let blocks = if has_blocks {
                            facts.block_traits.get(&b.def).map_or(&[][..], Vec::as_slice)
                        } else {
                            &[][..]
                        };
                        q += recs.len();
                        unresolved += super::records::apply_with_buf(b, recs, blocks, merged_old, defs, &mut buf);
                    } else {
                        cpu.push(i);
                    }
                }
            } else {
                #[derive(Default)]
                struct ChunkSummary {
                    inner_items: usize,
                    bodies_with_items: usize,
                    unexpanded: usize,
                    q: usize,
                    unresolved: usize,
                    has_wk: bool,
                    cpu: Vec<usize>,
                }
                let work =
                    std::sync::Mutex::new(out.bodies.chunks_mut(REC_CHUNK).zip(leaf_of.chunks(REC_CHUNK)).enumerate());
                let results: std::sync::Mutex<Vec<(usize, ChunkSummary)>> =
                    std::sync::Mutex::new(Vec::with_capacity(n_chunks));
                on_threads(false, n_threads, &|| {
                    let mut buf: Vec<(u32, u32)> = Vec::with_capacity(256);
                    let mut local: Vec<(usize, ChunkSummary)> = Vec::new();
                    loop {
                        let Some((ci, (bodies_c, leaves_c))) = work.lock().unwrap().next() else { break };
                        let base = ci * REC_CHUNK;
                        let mut sum = ChunkSummary::default();
                        for (j, (b, &leaf)) in bodies_c.iter_mut().zip(leaves_c.iter()).enumerate() {
                            sum.inner_items += b.n_items as usize;
                            sum.bodies_with_items += (b.n_items > 0) as usize;
                            sum.unexpanded += b.n_unexpanded as usize;
                            sum.has_wk |= b.wk;
                            if let Some(&t) = leaf_rec.get(&leaf) {
                                let recs = br.of(t as usize);
                                let blocks = if has_blocks {
                                    facts.block_traits.get(&b.def).map_or(&[][..], Vec::as_slice)
                                } else {
                                    &[][..]
                                };
                                sum.q += recs.len();
                                sum.unresolved +=
                                    super::records::apply_with_buf(b, recs, blocks, merged_old, defs, &mut buf);
                            } else {
                                sum.cpu.push(base + j);
                            }
                        }
                        local.push((ci, sum));
                    }
                    if !local.is_empty() {
                        results.lock().unwrap().extend(local);
                    }
                });
                let mut parts = results.into_inner().unwrap();
                parts.sort_unstable_by_key(|p| p.0);
                for (_, p) in parts {
                    out.inner_items += p.inner_items;
                    out.bodies_with_items += p.bodies_with_items;
                    out.unexpanded += p.unexpanded;
                    q += p.q;
                    unresolved += p.unresolved;
                    has_wk |= p.has_wk;
                    cpu.extend(p.cpu);
                }
            }
            out.ms.push(("resolve: GPU body records onto the flat bodies [cpu, threads]", ms(t)));
        }
        (None, None) => {
            body_stats(&mut out, &mut has_wk);
            cpu = (0..out.bodies.len()).collect();
        }
    }
    out.gpu_resolved = out.bodies.len() - cpu.len();
    out.cpu_resolved = cpu.len();
    // Delegated fns: their bodies, with the records of their target block (`prep/deleg.rs`). A delegation rustc
    // would reject, or one this compiler cannot make, fails the build with its reason.
    for d in deleg {
        let x = &facts.deleg[&d];
        let fail = |e: &str| format!("{}: {e}", facts.paths.get(d as usize).map_or("?", |s| s.as_str()));
        if !x.error.is_empty() {
            return Err(fail(&x.error));
        }
        let mut db = super::deleg_body::deleg_body(ex, w.merged_old, facts, d, x).map_err(|e| fail(&e))?;
        let leaf = ex.arena.children(w.merged_old[x.reuse as usize] as usize).find(|&c| ex.arena.kind(c) == k::FN_BODY);
        if let (Some(br), Some(&t)) = (w.bodies, leaf.and_then(|l| src.leaf_rec.get(&(l as u32)))) {
            let blocks = facts.block_traits.get(&d).map_or(&[][..], Vec::as_slice);
            unresolved += super::records::apply(&mut db.body, br.of(t as usize), blocks, w.merged_old, sworld);
        }
        super::deleg_body::finish(&mut db);
        out.parsed += 1;
        has_wk |= db.body.wk;
        out.bodies.push(db.body);
    }
    if !cpu.is_empty() {
        let mut rest: Vec<Body> = cpu.iter().map(|&i| std::mem::take(&mut out.bodies[i])).collect();
        let (q2, u2) = resolve_bodies(w, dump, facts, sworld, &mut rest, threads, &mut out.ms)?;
        for (&i, b) in cpu.iter().zip(rest) {
            out.bodies[i] = b;
        }
        q += q2;
        unresolved += u2;
    }
    // The well-known defs of `for await` loops (`prep/for_await.rs`).
    if has_wk {
        let wk = super::for_await::defs(facts, sworld);
        for b in out.bodies.iter_mut().filter(|b| b.wk) {
            super::for_await::resolve(b, &wk);
        }
    }
    out.queries = q;
    out.unresolved = unresolved;
    if let Ok(pat) = std::env::var("CONCORDE_DUMP_BODY") {
        for b in out.bodies.iter().filter(|b| facts.paths[b.def as usize].contains(&pat)) {
            super::records::dump(b, facts);
        }
    }
    Ok(out)
}

/// Development aid (`CONCORDE_BODY_HASH=1`): hashes of the expander's tokens, source, symbols, arena and body roots,
/// to check that a change to staging, parsing or expansion leaves them byte-identical.
pub(super) fn fingerprint(ex: &Expander, at: &str) {
    use std::hash::{Hash, Hasher};
    if std::env::var_os("CONCORDE_BODY_HASH").is_none() {
        return;
    }
    let h = |f: &dyn Fn(&mut std::collections::hash_map::DefaultHasher)| {
        let mut s = std::collections::hash_map::DefaultHasher::new();
        f(&mut s);
        s.finish()
    };
    let t = &ex.toks;
    let toks = h(&|s| (&t.kind, &t.flags, &t.lo, &t.hi, &t.aux, &t.ctx).hash(s));
    let src = h(&|s| ex.src.ext.hash(s));
    let syms = h(&|s| (&ex.syms.lo, &ex.syms.hi).hash(s));
    let a = &ex.arena;
    let arena = h(&|s| (&a.head, &a.parent, &a.size, &a.tok_lo, &a.tok_hi, &a.payload).hash(s));
    let mut roots: Vec<(u32, u32)> = ex.body_root.iter().map(|(&k, &v)| (k, v)).collect();
    roots.sort_unstable();
    let (n_roots, roots) = (roots.len(), h(&|s| roots.hash(s)));
    let hy = &ex.hyg;
    let hyg = h(&|s| {
        hy.ctx.iter().for_each(|c| (c.parent, c.expn, c.transp).hash(s));
        hy.expn.iter().for_each(|e| (e.macro_id, e.call_tok, e.call_ctx).hash(s));
    });
    let exps = h(&|s| ex.expansions.iter().for_each(|e| (e.node, e.macro_id, e.lo, e.hi, e.root, e.arm).hash(s)));
    eprintln!(
        "[hash] {at}: toks {} {toks:016x} src {} {src:016x} syms {} {syms:016x} arena {} {arena:016x} roots {} {roots:016x} \
         hygiene {} {hyg:016x} expansions {} {exps:016x}",
        t.len(),
        ex.src.ext.len(),
        ex.syms.lo.len(),
        a.len(),
        n_roots,
        hy.ctx.len(),
        ex.expansions.len()
    );
}

/// The anonymous consts of item types (`Facts::sig_consts`, `anon.rs`), each parsed, expanded, flattened and resolved
/// as `fn() -> usize { expr }` with its item's scope and generics (`Body::sig_len` names the header node). Those of the
/// items `skip` names are left out (another world checked them: a shared world's macro host, concorde-driver).
pub fn prepare_sig_consts(
    ex: &mut Expander,
    w: &WorldRefs<'_>,
    dump: &Dump<'_>,
    src: &mut BodySrc,
    facts: &Facts,
    sworld: &SWorld,
    skip: &(dyn Fn(u32) -> bool + Sync),
) -> Result<Vec<Body>, String> {
    let ast = &w.corpus.parsed.ast;
    let mut picked = vec![];
    for &(owner, len) in facts.sig_consts.iter().filter(|s| !skip(s.0)) {
        // A field's length is found in its struct, union or enum (through the variant).
        let mut item = owner;
        for _ in 0..2 {
            if matches!(sworld.kind(item), dk::FIELD | dk::VARIANT) {
                item = sworld.parent(item);
            }
        }
        let node = sworld.defs[item as usize].node;
        let (ftl, ltl) = (ast.tok_lo.as_slice()[node as usize], ast.tok_lo.as_slice()[len as usize]);
        let Some(&fnode) = src.fn_by_tok.get(&ftl) else { continue };
        let a = &ex.arena;
        let Some(leaf) = (fnode as usize..a.end(fnode as usize))
            .find(|&i| matches!(a.kind(i), k::ARRAY_LEN | k::CONST_ARG | k::DISCR) && a.tok_lo[i] == ltl)
        else {
            continue;
        };
        // A discriminant has the enum's discriminant type (`repr(int)`, else `isize`); an array length is `usize`;
        // a const generic argument (`CONST_ARG`) may have any const-param type (`u8`/`i8`/../`u128`), so infer it.
        let ret = match a.kind(leaf) {
            k::DISCR => discr_ty(dump, node),
            k::CONST_ARG => concorde_ty::consts::UNSET,
            _ => concorde_ty::consts::ty::UINT0 + 5,
        };
        picked.push((owner, len, fnode, leaf as u32, ret));
    }
    let leaves: Vec<u32> = picked.iter().map(|p| p.3).collect();
    ex.expand_bodies(&mut src.syn, &leaves)?;
    let mut bodies = vec![];
    for &(owner, len, fnode, leaf, ret) in &picked {
        if let Some(mut b) = flatten::flatten_const(ex, fnode, leaf, owner) {
            b.ret_override = ret;
            b.sig_len = len;
            bodies.push(b);
        }
    }
    progress(&format!(
        "sig consts: {} sites, {} found in the arena, {} flattened",
        facts.sig_consts.len(),
        picked.len(),
        bodies.len()
    ));
    let mut tm = vec![];
    resolve_bodies(w, dump, facts, sworld, &mut bodies, 1, &mut tm)?;
    block_item_paths(&mut bodies, facts, sworld);
    Ok(bodies)
}

/// A signature's anonymous const of an item declared in a body names the items declared beside it (crossbeam's `const
/// LEN: usize = 67; static LOCKS: [CachePadded<SeqLock>; LEN] = [L; LEN];` in a fn): the query sets resolve in the
/// module only, so a one-segment value path left unresolved there is looked up among the consts and statics of the
/// bodies that hold the item, the innermost first (rule 462).
fn block_item_paths(bodies: &mut [Body], facts: &Facts, sworld: &SWorld) {
    let holds = |d: u32| matches!(sworld.kind(d), dk::FN | dk::ASSOC_FN | dk::CONST | dk::ASSOC_CONST | dk::STATIC);
    // The holders of each body's item, innermost first (none for an item of a module).
    let holders: Vec<Vec<u32>> = bodies
        .iter()
        .map(|b| {
            let mut out = vec![];
            let mut d = sworld.parent(b.def);
            for _ in 0..64 {
                if d == u32::MAX || sworld.kind(d) == dk::MOD {
                    break;
                }
                if holds(d) {
                    out.push(d);
                }
                d = sworld.parent(d);
            }
            out
        })
        .collect();
    if holders.iter().all(|h| h.is_empty()) {
        return;
    }
    let wanted: FxSet<u32> = holders.iter().flatten().copied().collect();
    let mut by_name: FxMap<(u32, &str), u32> = FxMap::default();
    for d in 0..sworld.defs.len() as u32 {
        let p = sworld.parent(d);
        if matches!(sworld.kind(d), dk::CONST | dk::STATIC) && wanted.contains(&p) {
            let name = facts.paths[d as usize].rsplit("::").next().unwrap_or("");
            by_name.entry((p, name)).or_insert(d);
        }
    }
    for (b, hs) in bodies.iter_mut().zip(&holders) {
        if hs.is_empty() {
            continue;
        }
        for n in 0..b.len() as u32 {
            let r = b.res[n as usize];
            if b.kind[n as usize] != k::E_PATH || (r != 0 && res::class(r) != res::ERR) {
                continue;
            }
            let segs: Vec<u32> = b.children(n).filter(|&c| b.kind[c as usize] == k::PATH_SEG).collect();
            let [seg] = segs[..] else { continue };
            let Some(name) = facts.syms.get(b.payload[seg as usize] as usize) else { continue };
            if let Some(&d) = hs.iter().find_map(|&h| by_name.get(&(h, name.as_str()))) {
                b.res[n as usize] = res::def(d);
                b.rest[n as usize] = 0;
            }
        }
    }
}

/// The discriminant type of the enum at node `n`: its `repr(int)`, else `isize`.
fn discr_ty(dump: &Dump<'_>, n: u32) -> u32 {
    use concorde_ty::consts::ty;
    let names = ["i8", "i16", "i32", "i64", "i128", "isize", "u8", "u16", "u32", "u64", "u128", "usize"];
    let lists = concorde_ty::dump::repr::repr_lists(dump, n, |_, _| {});
    let found = lists.iter().flatten().find_map(|t| names.iter().position(|x| x == t));
    match found {
        Some(i) if i < 6 => ty::INT0 + i as u32,
        Some(i) => ty::UINT0 + i as u32 - 6,
        None => ty::INT0 + 5,
    }
}

pub(super) fn progress(msg: &str) {
    if std::env::var_os("CONCORDE_PROGRESS").is_some() {
        eprintln!("[progress] bodies: {msg}");
    }
}

/// Items per unit of work handed to a worker: bodies differ a lot in size (and big ones cluster, `core_arch`), so
/// workers take small blocks as they go instead of one contiguous share each.
const BLOCK: usize = 64;

/// Runs `work` on up to `threads` threads of the process's pool (`concorde_cpu::shared_pool`, the calling thread
/// included), each taking its part from a shared queue; workers that start after the calling thread's part is done
/// skip it (`Pool::run_claimed`). These helpers spawned scoped threads before: 15-30 us each to start, 0.3-0.5 ms for
/// 16 on the critical path of every call (the tables' anonymous consts, the body preparation's pick, take, move and
/// records), and the scope's end waited for the last of them.
/// `work` on `threads` threads: the process's pool's, or (`own`) scoped threads of its own, for work beside another
/// user of the pool that must not wait for it (the bodies' take beside the tables' serial tail).
pub(super) fn on_threads(own: bool, threads: usize, work: &(dyn Fn() + Sync)) {
    if !own {
        return on_pool(threads, work);
    }
    std::thread::scope(|s| {
        for _ in 1..threads {
            s.spawn(work);
        }
        work();
    });
}

fn on_pool(threads: usize, work: &(dyn Fn() + Sync)) {
    concorde_cpu::shared_pool().run_claimed(&|id| {
        if id < threads {
            work()
        }
    });
}

/// `f` over `items` on up to `threads` threads, results in order.
pub fn par_map<T: Sync, R: Send>(items: &[T], threads: usize, f: impl Fn(&T) -> R + Sync) -> Vec<R> {
    par_blocks(items, threads, BLOCK, f).into_iter().flatten().collect()
}

/// `par_map` on scoped threads of its own: for long jobs beside other users of the process's pool (the bodies
/// flattened ahead, beside the front's last stages), which a job on the pool would make wait.
pub fn par_map_threads<T: Sync, R: Send>(items: &[T], threads: usize, f: impl Fn(&T) -> R + Sync) -> Vec<R> {
    let threads = threads.max(1).min(items.len().div_ceil(BLOCK).max(1));
    if threads == 1 {
        return items.iter().map(f).collect();
    }
    let next = std::sync::atomic::AtomicUsize::new(0);
    let n_blocks = items.len().div_ceil(BLOCK);
    let (f, next) = (&f, &next);
    let mut parts: Vec<(usize, Vec<R>)> = std::thread::scope(|s| {
        let hs: Vec<_> = (0..threads)
            .map(|_| {
                s.spawn(move || {
                    let mut done = vec![];
                    loop {
                        let b = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if b >= n_blocks {
                            break;
                        }
                        let hi = ((b + 1) * BLOCK).min(items.len());
                        done.push((b, items[b * BLOCK..hi].iter().map(f).collect::<Vec<R>>()));
                    }
                    done
                })
            })
            .collect();
        hs.into_iter().flat_map(|h| h.join().expect("worker panicked")).collect()
    });
    parts.sort_unstable_by_key(|p| p.0);
    parts.into_iter().flat_map(|p| p.1).collect()
}

/// `f` over `items` (mutably) on up to `threads` threads, in blocks taken as workers go; results in order.
pub fn par_map_mut<T: Send, R: Send>(items: &mut [T], threads: usize, f: impl Fn(&mut T) -> R + Sync) -> Vec<R> {
    par_map_mut_on(false, items, threads, f)
}

/// `par_map_mut`, with `own` as `on_threads` takes it.
pub(super) fn par_map_mut_on<T: Send, R: Send>(
    own: bool,
    items: &mut [T],
    threads: usize,
    f: impl Fn(&mut T) -> R + Sync,
) -> Vec<R> {
    let n_blocks = items.len().div_ceil(BLOCK);
    let threads = threads.max(1).min(n_blocks.max(1));
    if threads == 1 {
        return items.iter_mut().map(f).collect();
    }
    let blocks = std::sync::Mutex::new(items.chunks_mut(BLOCK).enumerate());
    let slots: Vec<std::sync::Mutex<Vec<R>>> = (0..n_blocks).map(|_| Default::default()).collect();
    on_threads(own, threads, &|| {
        loop {
            let Some((b, c)) = blocks.lock().unwrap().next() else { break };
            *slots[b].lock().unwrap() = c.iter_mut().map(&f).collect();
        }
    });
    slots.into_iter().flat_map(|m| m.into_inner().unwrap()).collect()
}

/// `f` over `items` on up to `threads` threads, in blocks of `block` taken as workers go; the results of each block
/// in order, block by block.
fn par_blocks<T: Sync, R: Send>(items: &[T], threads: usize, block: usize, f: impl Fn(&T) -> R + Sync) -> Vec<Vec<R>> {
    par_blocks_on(false, items, threads, block, f)
}

/// `par_blocks`, with `own` as `on_threads` takes it.
pub(super) fn par_blocks_on<T: Sync, R: Send>(
    own: bool,
    items: &[T],
    threads: usize,
    block: usize,
    f: impl Fn(&T) -> R + Sync,
) -> Vec<Vec<R>> {
    let n_blocks = items.len().div_ceil(block);
    let threads = threads.max(1).min(n_blocks.max(1));
    let run = |b: usize| items[b * block..((b + 1) * block).min(items.len())].iter().map(&f).collect::<Vec<R>>();
    if threads == 1 {
        return (0..n_blocks).map(run).collect();
    }
    let next = std::sync::atomic::AtomicUsize::new(0);
    let slots: Vec<std::sync::Mutex<Vec<R>>> = (0..n_blocks).map(|_| Default::default()).collect();
    on_threads(own, threads, &|| {
        loop {
            let b = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if b >= n_blocks {
                break;
            }
            *slots[b].lock().unwrap() = run(b);
        }
    });
    slots.into_iter().map(|m| m.into_inner().unwrap()).collect()
}

fn query_chunked(w: &WorldRefs<'_>, qs: &[Query]) -> Result<Vec<QueryResult>, String> {
    let arena = w.corpus.input().arena;
    let mut out = Vec::with_capacity(qs.len());
    for c in qs.chunks(QUERY_CHUNK) {
        out.extend(w.resolved.query(w.ctx, &arena, c)?);
    }
    Ok(out)
}

/// Query batches 1 and 2: identifier patterns that name items, then every other path of the bodies. Returns the
/// number of queries and of paths that resolved to nothing.
fn resolve_bodies(
    w: &WorldRefs<'_>,
    dump: &Dump<'_>,
    facts: &Facts,
    sworld: &SWorld,
    bodies: &mut [Body],
    threads: usize,
    tm: &mut Vec<(&'static str, f64)>,
) -> Result<(usize, usize), String> {
    let t = Instant::now();
    let scope_of = |d: u32| dump.defs[d as usize].module;
    let pats: Vec<Vec<u32>> = par_map(bodies, threads, |b| {
        (0..b.len() as u32)
            .filter(|&n| {
                b.kind[n as usize] == k::PAT_IDENT && b.fl(n) & (k::F_PAT_REF | k::F_PAT_MUT | k::F_HAS_SUB) == 0
            })
            .collect()
    });
    let mut q1: Vec<Query> = vec![];
    let mut q1_at: Vec<(usize, u32)> = vec![];
    for (bi, ns) in pats.into_iter().enumerate() {
        let b = &bodies[bi];
        for n in ns {
            q1.push(Query { segs: vec![b.payload[n as usize]], scope: scope_of(b.def), def: b.def, ns: NS_VALUE });
            q1_at.push((bi, n));
        }
    }
    tm.push(("resolve: gather item-name patterns [cpu, threads]", ms(t)));
    let t = Instant::now();
    let r1 = query_chunked(w, &q1)?;
    tm.push(("resolve: query set 1 [gpu]", ms(t)));
    let t = Instant::now();
    let mut is_path: Vec<FxMap<u32, (u32, u32)>> = vec![FxMap::default(); bodies.len()];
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
    // The locals walk is per body: run it on worker threads, then gather the queries in body order.
    type Work<'a> = (&'a mut Body, &'a FxMap<u32, (u32, u32)>);
    let mut work: Vec<Work<'_>> = bodies.iter_mut().zip(is_path.iter()).collect();
    let walked: Vec<Vec<locals::PathQ>> = par_map_mut(&mut work, threads, |(b, ip)| {
        let pi = |n: u32| ip.contains_key(&n);
        let mut wk = locals::Walker::new(b, &pi);
        wk.run();
        let qs = std::mem::take(&mut wk.queries);
        for (&n, &(r, _)) in ip.iter() {
            b.res[n as usize] = r;
        }
        qs
    });
    let mut q2: Vec<Query> = vec![];
    let mut q2_at: Vec<(usize, u32)> = vec![];
    for (bi, qs) in walked.into_iter().enumerate() {
        let def = bodies[bi].def;
        for q in qs {
            q2.push(Query { segs: q.segs, scope: scope_of(def), def, ns: q.ns });
            q2_at.push((bi, q.node));
        }
    }
    tm.push(("resolve: locals walk [cpu, threads]", ms(t)));
    let t = Instant::now();
    let r2 = query_chunked(w, &q2)?;
    tm.push(("resolve: query set 2 [gpu]", ms(t)));
    let mut unresolved = 0;
    for (i, &(bi, n)) in q2_at.iter().enumerate() {
        let b = &mut bodies[bi];
        if b.res[n as usize] == 0 {
            b.res[n as usize] = r2[i].res;
            b.rest[n as usize] = r2[i].rest;
            if r2[i].res == 0 || r2[i].flags & concorde_resolve::consts::pf::UNRESOLVED != 0 {
                unresolved += 1;
            }
        }
    }
    Ok((q1.len() + q2.len(), unresolved))
}

/// `items`: `(crate name, oracle items.txt text)` for the impl numbering; `strip`: the rust-src prefix to remove from
/// file names; `want`: oracle def paths of the bodies to prepare (only plain fns and assoc fns with a body).
pub fn prepare(
    w: &mut World,
    items: &[(&str, String, String)],
    strips: &[String],
    want: &[String],
) -> Result<Prepared, String> {
    concorde_syntax::register(&mut w.ctx)?;
    let dump = dump_with_items(&w.corpus, &w.resolved, &w.lowered, items);
    let threads = std::thread::available_parallelism().map_or(8, |n| n.get()).min(8);
    let mut p = prepare_world(w, &dump, strips, threads);
    let mut st = PrepStats { wanted: want.len(), ..Default::default() };
    let mut src = BodySrc::new(w)?;
    let t = Instant::now();
    // The oracle comparison skips bodies defined inside macro output: rustc's spans for them point into the macro,
    // so span-keyed comparison is unreliable. (`prepare_batch` itself prepares them; the driver needs them.)
    let ast = &w.corpus.parsed.ast;
    let mut defs = vec![];
    let mut paths: FxMap<u32, String> = FxMap::default();
    for pth in want {
        match p.facts.paths.find(pth).find(|&d| matches!(p.sworld.kind(d), dk::FN | dk::ASSOC_FN)) {
            Some(d) => {
                if ast.tok_lo.as_slice()[p.sworld.defs[d as usize].node as usize] >= src.n_file_toks {
                    st.macro_made += 1;
                } else if paths.insert(d, pth.clone()).is_none() {
                    defs.push(d);
                }
            }
            None => st.not_fn += 1,
        }
    }
    let refs = WorldRefs {
        corpus: &w.corpus,
        resolved: &w.resolved,
        ctx: &w.ctx,
        bodies: w.bodies.as_ref(),
        merged_old: &w.merged_old,
    };
    let batch = prepare_batch(&mut w.ex, &refs, &dump, &mut src, &p.facts, &p.sworld, &defs, threads)?;
    st.queries = batch.queries;
    st.expand_invocations = batch.invocations;
    st.no_body = batch.no_body + batch.fails.len();
    let body_paths = batch.bodies.iter().map(|b| paths[&b.def].clone()).collect();
    st.found = batch.bodies.len();
    st.ms.push(("bodies", ms(t)));
    st.ms.extend(batch.ms.iter().map(|&(k, v)| (k, v)));
    st.ms.append(&mut p.stats.ms);
    p.bodies = batch.bodies;
    p.body_paths = body_paths;
    p.stats = st;
    Ok(p)
}
