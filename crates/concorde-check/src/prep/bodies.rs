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

/// Compile-time 256-bit kind mask for `items_by_tok` (skipping ~97% of 2M–10M arena nodes in 2 instructions).
/// Matches `k::CONST_INIT` instead of `k::FIELD` so struct/variant fields with default initializers
/// (`#![feature(default_field_values)]`) are resolved in O(1) via `parent[i]` without walking children of all
/// ~80k–400k non-default `k::FIELD` nodes.
const ITEM_KIND_MASK: [u64; 4] = {
    const KINDS: [u16; 10] = [
        k::FN,
        k::CONST,
        k::STATIC,
        k::STRUCT,
        k::UNION,
        k::ENUM,
        k::TYPE_ALIAS,
        k::REUSE,
        k::REUSE_ITEM,
        k::CONST_INIT,
    ];
    let mut m = [0u64; 4];
    let mut i = 0;
    while i < KINDS.len() {
        let kd = KINDS[i] as usize;
        assert!(kd < 256);
        m[kd >> 6] |= 1u64 << (kd & 63);
        i += 1;
    }
    m
};

/// The fn, const, static, struct, union, enum and type alias nodes of the expander's arena by their first token (the
/// last such node for a token): how a def's header node finds its arena node.
pub fn items_by_tok(ex: &Expander) -> FxMap<u32, u32> {
    items_by_tok_arena(&ex.arena)
}

fn items_by_tok_arena(arena: &concorde_expand::arena::Arena) -> FxMap<u32, u32> {
    let n = arena.len();
    let head = arena.head.as_slice();
    let parent = arena.parent.as_slice();
    let tok_lo = arena.tok_lo.as_slice();
    let scan = |lo: usize, hi: usize| -> Vec<(u32, u32)> {
        let mut out = Vec::with_capacity((hi - lo) / 32);
        for i in lo..hi {
            // A delegated fn's node is its `REUSE` or `REUSE_ITEM` (`prep/deleg.rs`); a struct/variant field with a
            // default initializer (`#![feature(default_field_values)]`) is the direct parent of a `CONST_INIT` child.
            let kd = concorde_syntax::ast::kind_of(head[i]);
            let kdu = kd as usize;
            if kdu >= 256 || (ITEM_KIND_MASK[kdu >> 6] >> (kdu & 63)) & 1 == 0 {
                continue;
            }
            if kd == k::CONST_INIT {
                let p = parent[i];
                if (p as usize) < n && concorde_syntax::ast::kind_of(head[p as usize]) == k::FIELD {
                    out.push((tok_lo[p as usize], p));
                }
            } else {
                out.push((tok_lo[i], i as u32));
            }
        }
        out
    };
    let cpu_threads = concorde_cpu::Capabilities::global().cpu_threads;
    let pieces = if n < 65_536 || cpu_threads <= 2 { 1 } else { cpu_threads.clamp(1, 4) };
    if pieces == 1 {
        let mut fn_by_tok: FxMap<u32, u32> = FxMap::with_capacity_and_hasher(n / 32, Default::default());
        for i in 0..n {
            let kd = concorde_syntax::ast::kind_of(head[i]);
            let kdu = kd as usize;
            if kdu >= 256 || (ITEM_KIND_MASK[kdu >> 6] >> (kdu & 63)) & 1 == 0 {
                continue;
            }
            if kd == k::CONST_INIT {
                let p = parent[i];
                if (p as usize) < n && concorde_syntax::ast::kind_of(head[p as usize]) == k::FIELD {
                    fn_by_tok.insert(tok_lo[p as usize], p);
                }
            } else {
                fn_by_tok.insert(tok_lo[i], i as u32);
            }
        }
        return fn_by_tok;
    }
    let per = n.div_ceil(pieces);
    let parts = par_index_on(true, pieces, pieces, |p| scan((p * per).min(n), ((p + 1) * per).min(n)));
    let total: usize = parts.iter().map(Vec::len).sum();
    // 1.25x headroom keeps hashbrown's load factor <= ~70% on ~200k item lookups during `pick`.
    let mut fn_by_tok: FxMap<u32, u32> =
        FxMap::with_capacity_and_hasher(total.saturating_add(total >> 2), Default::default());
    for part in parts {
        fn_by_tok.extend(part);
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
            const REC_CHUNK: usize = 256;
            let leaf_rec = &src.leaf_rec;
            let merged_old = w.merged_old;
            let defs = &sworld.defs;
            let has_blocks = !facts.block_traits.is_empty();
            let parts = par_body_leaf_chunks(false, &mut out.bodies, &leaf_of, REC_CHUNK, threads, |base, bs, ls, buf| {
                let mut sum = ChunkSummary::default();
                for (j, (b, &leaf)) in bs.iter_mut().zip(ls.iter()).enumerate() {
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
                        sum.unresolved += super::records::apply_with_buf(b, recs, blocks, merged_old, defs, buf);
                    } else {
                        sum.cpu.push(base + j);
                    }
                }
                sum
            });
            for p in parts {
                out.inner_items += p.inner_items;
                out.bodies_with_items += p.bodies_with_items;
                out.unexpanded += p.unexpanded;
                q += p.q;
                unresolved += p.unresolved;
                has_wk |= p.has_wk;
                cpu.extend(p.cpu);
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
        let end = a.end(fnode as usize);
        let mut i = fnode as usize;
        let mut leaf = None;
        while i < end {
            let kd = a.kind(i);
            if matches!(kd, k::ARRAY_LEN | k::CONST_ARG | k::DISCR) && a.tok_lo[i] == ltl {
                leaf = Some(i);
                break;
            }
            // Signature consts live in item/impl headers, never inside a nested function body.
            if i > fnode as usize && kd == k::FN_BODY {
                i = a.end(i).max(i + 1);
            } else {
                i += 1;
            }
        }
        let Some(leaf) = leaf else {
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
    if picked.is_empty() {
        return Ok(vec![]);
    }
    let leaves: Vec<u32> = picked.iter().map(|p| p.3).collect();
    let mut scan_from = ex.arena.len();
    ex.expand_bodies(&mut src.syn, &leaves)?;
    // An anonymous sig const (`static_assertions::const_assert!`) may declare block-local `const ASSERT: bool = ...;`
    // whose `CONST_INIT` leaf was created by `expand_bodies` above and has no DefId in `sworld`: expand those leaves
    // too so `flatten_const` can lower them to block-local `let` bindings.
    for _ in 0..4 {
        let a = &ex.arena;
        let inner: Vec<u32> = (scan_from..a.len())
            .filter(|&i| {
                a.kind(i) == k::CONST_INIT
                    && !ex.body_root.contains_key(&(i as u32))
                    && a.parent[i] != crate::ast::NONE
                    && a.kind(a.parent[i] as usize) == k::CONST
            })
            .map(|i| i as u32)
            .collect();
        if inner.is_empty() {
            break;
        }
        scan_from = a.len();
        ex.expand_bodies(&mut src.syn, &inner)?;
    }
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
    // Fast path: only bodies with an unresolved `E_PATH` need block-item lookup. On >99.9% of builds, zero sig
    // consts have unresolved paths, avoiding an O(sworld.defs.len()) scan and `DefPaths` string materializations.
    let mut needs_lookup: Vec<usize> = Vec::new();
    for (bi, b) in bodies.iter().enumerate() {
        let has_unres = (0..b.len() as u32).any(|n| {
            let r = b.res[n as usize];
            b.kind[n as usize] == k::E_PATH && (r == 0 || res::class(r) == res::ERR)
        });
        if has_unres {
            needs_lookup.push(bi);
        }
    }
    if needs_lookup.is_empty() {
        return;
    }
    let holds = |d: u32| matches!(sworld.kind(d), dk::FN | dk::ASSOC_FN | dk::CONST | dk::ASSOC_CONST | dk::STATIC | dk::FIELD);
    // The holders of each body's item, innermost first (including `b.def` itself for items declared inside its own
    // signature anonymous const, such as `static_assertions::const_assert!`).
    let holders: Vec<(usize, Vec<u32>)> = needs_lookup
        .into_iter()
        .filter_map(|bi| {
            let b = &bodies[bi];
            let mut out = vec![];
            let mut d = b.def;
            for _ in 0..64 {
                if d == u32::MAX || sworld.kind(d) == dk::MOD {
                    break;
                }
                if d == b.def || holds(d) {
                    out.push(d);
                }
                d = sworld.parent(d);
            }
            (!out.is_empty()).then_some((bi, out))
        })
        .collect();
    if holders.is_empty() {
        return;
    }
    let wanted: FxSet<u32> = holders.iter().flat_map(|(_, h)| h.iter().copied()).collect();
    let mut by_name: FxMap<(u32, &str), u32> = FxMap::default();
    for d in 0..sworld.defs.len() as u32 {
        let p = sworld.parent(d);
        if matches!(sworld.kind(d), dk::CONST | dk::STATIC) && wanted.contains(&p) {
            let raw = sworld.defs[d as usize].name;
            let name = if raw != u32::MAX {
                facts.syms.get((raw & 0x7FFF_FFFF) as usize).map(String::as_str)
            } else {
                None
            }
            .unwrap_or_else(|| facts.paths[d as usize].rsplit("::").next().unwrap_or(""));
            by_name.entry((p, name)).or_insert(d);
        }
    }
    for (bi, hs) in holders {
        let b = &mut bodies[bi];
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
        concorde_cpu::shared_pool().run_claimed(&|id| {
            if id < threads {
                work()
            }
        });
        return;
    }
    std::thread::scope(|s| {
        for _ in 1..threads {
            s.spawn(work);
        }
        work();
    });
}

/// Runs `f(block_idx)` over `0..n_blocks` on up to `threads` workers, returning results in block order.
pub(super) fn par_index_on<R: Send>(
    own: bool,
    n_blocks: usize,
    threads: usize,
    f: impl Fn(usize) -> R + Sync,
) -> Vec<R> {
    let n_th = threads.max(1).min(n_blocks.max(1));
    if n_th == 1 {
        return (0..n_blocks).map(f).collect();
    }
    let next = std::sync::atomic::AtomicUsize::new(0);
    let slots: Vec<std::sync::Mutex<Option<R>>> = (0..n_blocks).map(|_| std::sync::Mutex::new(None)).collect();
    on_threads(own, n_th, &|| {
        loop {
            let b = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if b >= n_blocks {
                break;
            }
            *slots[b].lock().unwrap() = Some(f(b));
        }
    });
    slots.into_iter().map(|m| m.into_inner().unwrap().unwrap()).collect()
}

/// Processes `(bodies, leaves)` in `chunk`-sized slices with a per-worker reusable scratch buffer, returning per-chunk
/// results in chunk order.
pub(super) fn par_body_leaf_chunks<R: Send>(
    own: bool,
    bodies: &mut [Body],
    leaves: &[u32],
    chunk: usize,
    threads: usize,
    f: impl Fn(usize, &mut [Body], &[u32], &mut Vec<(u32, u32)>) -> R + Sync,
) -> Vec<R> {
    let n_chunks = bodies.len().div_ceil(chunk);
    let n_threads = threads.max(1).min(n_chunks.max(1));
    if n_threads == 1 {
        let mut buf = Vec::with_capacity(256);
        return vec![f(0, bodies, leaves, &mut buf)];
    }
    let work = std::sync::Mutex::new(bodies.chunks_mut(chunk).zip(leaves.chunks(chunk)).enumerate());
    let results: std::sync::Mutex<Vec<(usize, R)>> = std::sync::Mutex::new(Vec::with_capacity(n_chunks));
    on_threads(own, n_threads, &|| {
        let mut buf: Vec<(u32, u32)> = Vec::with_capacity(256);
        let mut local = Vec::new();
        loop {
            let Some((ci, (bs, ls))) = work.lock().unwrap().next() else { break };
            local.push((ci, f(ci * chunk, bs, ls, &mut buf)));
        }
        if !local.is_empty() {
            results.lock().unwrap().extend(local);
        }
    });
    let mut parts = results.into_inner().unwrap();
    parts.sort_unstable_by_key(|p| p.0);
    parts.into_iter().map(|(_, p)| p).collect()
}

/// `f` over `items` on up to `threads` threads, results in order.
pub fn par_map<T: Sync, R: Send>(items: &[T], threads: usize, f: impl Fn(&T) -> R + Sync) -> Vec<R> {
    par_blocks_on(false, items, threads, BLOCK, f).into_iter().flatten().collect()
}

/// `par_map` on scoped threads of its own (beside other users of the process's pool).
pub fn par_map_threads<T: Sync, R: Send>(items: &[T], threads: usize, f: impl Fn(&T) -> R + Sync) -> Vec<R> {
    par_blocks_on(true, items, threads, BLOCK, f).into_iter().flatten().collect()
}

/// `f` over `items` (mutably) on up to `threads` threads, in blocks taken as workers go; results in order.
pub fn par_map_mut<T: Send, R: Send>(items: &mut [T], threads: usize, f: impl Fn(&mut T) -> R + Sync) -> Vec<R> {
    let n_blocks = items.len().div_ceil(BLOCK);
    let threads = threads.max(1).min(n_blocks.max(1));
    if threads == 1 {
        return items.iter_mut().map(f).collect();
    }
    let blocks = std::sync::Mutex::new(items.chunks_mut(BLOCK).enumerate());
    let slots: Vec<std::sync::Mutex<Vec<R>>> = (0..n_blocks).map(|_| Default::default()).collect();
    on_threads(false, threads, &|| {
        loop {
            let Some((b, c)) = blocks.lock().unwrap().next() else { break };
            *slots[b].lock().unwrap() = c.iter_mut().map(&f).collect();
        }
    });
    slots.into_iter().flat_map(|m| m.into_inner().unwrap()).collect()
}

/// `f` over `items` on up to `threads` threads, in blocks of `block` taken as workers go.
pub(super) fn par_blocks_on<T: Sync, R: Send>(
    own: bool,
    items: &[T],
    threads: usize,
    block: usize,
    f: impl Fn(&T) -> R + Sync,
) -> Vec<Vec<R>> {
    let n_blocks = items.len().div_ceil(block);
    par_index_on(own, n_blocks, threads, |b| {
        items[b * block..((b + 1) * block).min(items.len())].iter().map(&f).collect()
    })
}

fn query_chunked(w: &WorldRefs<'_>, qs: &[Query]) -> Result<Vec<QueryResult>, String> {
    if qs.is_empty() {
        return Ok(Vec::new());
    }
    let arena = w.corpus.input().arena;
    // Small query batches (e.g. `prepare_sig_consts` with ~20-500 queries) and CPU-only builds (`build.rs`) run
    // faster on CPU (`< 0.1 ms`) than acquiring `concorde-gpu.lock` and submitting a Metal command buffer (`~1-2 ms`).
    let cpu_only = !concorde_cpu::Capabilities::global().has_gpu()
        || std::env::var_os("CONCORDE_CHECK_CPU_ONLY").is_some_and(|v| v == "1");
    if qs.len() <= 2048 || cpu_only {
        return Ok(w.resolved.query_cpu(&arena, qs));
    }
    let mut out = Vec::with_capacity(qs.len());
    for c in qs.chunks(QUERY_CHUNK) {
        out.extend(w.resolved.query(w.ctx, &arena, c)?);
    }
    Ok(out)
}

/// Whether a query result for a bare `PAT_IDENT` names a const/static or unit struct/variant item (not a local binding).
pub(crate) fn is_pat_item_def(sworld: &SWorld, facts: &Facts, r: QueryResult) -> bool {
    if r.res == 0 || r.rest != 0 || res::class(r.res) != res::DEF {
        return false;
    }
    let d = res::payload(r.res);
    let kd = sworld.kind(d);
    matches!(kd, dk::CONST | dk::ASSOC_CONST | dk::STATIC)
        || (matches!(kd, dk::VARIANT | dk::STRUCT) && facts.ctor.get(d as usize).copied() == Some(0))
}

/// Walks locals in `b`, records item-pattern resolutions from `is_path`, and returns remaining path queries.
pub(crate) fn walk_body_locals(b: &mut Body, is_path: &FxMap<u32, u32>) -> Vec<locals::PathQ> {
    let pi = |n: u32| is_path.contains_key(&n);
    let mut wk = locals::Walker::new(b, &pi);
    wk.run();
    let qs = std::mem::take(&mut wk.queries);
    for (&n, &r) in is_path {
        b.res[n as usize] = r;
    }
    qs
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
    let r1 = if q1.is_empty() { vec![] } else { query_chunked(w, &q1)? };
    tm.push(("resolve: query set 1 [gpu]", ms(t)));
    let t = Instant::now();
    // The locals walk is per body: run it on worker threads, then gather the queries in body order.
    let walked = if r1.is_empty() {
        let empty: FxMap<u32, u32> = FxMap::default();
        par_map_mut(bodies, threads, |b| walk_body_locals(b, &empty))
    } else {
        let mut is_path: Vec<FxMap<u32, u32>> = vec![FxMap::default(); bodies.len()];
        for (i, &(bi, n)) in q1_at.iter().enumerate() {
            if is_pat_item_def(sworld, facts, r1[i]) {
                is_path[bi].insert(n, r1[i].res);
            }
        }
        let mut work: Vec<(&mut Body, &FxMap<u32, u32>)> = bodies.iter_mut().zip(is_path.iter()).collect();
        par_map_mut(&mut work, threads, |(b, ip)| walk_body_locals(b, ip))
    };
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
    if q2.is_empty() {
        tm.push(("resolve: query set 2 [gpu]", ms(t)));
        return Ok((q1.len(), 0));
    }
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
    let t = Instant::now();
    resolve_block_scoped_paths(w, dump, sworld, bodies)?;
    tm.push(("resolve: block scoped paths of local sig consts [gpu]", ms(t)));
    Ok((q1.len() + q2.len(), unresolved))
}

/// Paths in a signature anonymous const whose item is declared inside a body (`struct S([u8; N]);` inside a fn)
/// are resolved by the query sets in the module only. Rustc also has the enclosing block's items and `use`s in
/// scope there; this adds them for the synthetic sig-const body, whose owner def's AST node is inside the block.
fn resolve_block_scoped_paths(
    w: &WorldRefs<'_>,
    dump: &Dump<'_>,
    sworld: &SWorld,
    bodies: &mut [Body],
) -> Result<(), String> {
    use crate::ast::NONE;
    use concorde_lex::sym;
    use concorde_resolve::consts::{NS_TYPE, seg};
    use concorde_syntax::ast as syn;
    let ast = &w.corpus.parsed.ast;
    let (head, parent, size, payload) =
        (ast.head.as_slice(), ast.parent.as_slice(), ast.size.as_slice(), ast.payload.as_slice());
    let kind = |n: u32| syn::kind_of(head[n as usize]);
    let flags = |n: u32| syn::flags_of(head[n as usize]);
    for b in bodies.iter_mut().filter(|b| b.sig_len != 0) {
        let Some(owner) = dump.defs.get(b.def as usize) else { continue };
        let on = owner.node;
        if on == NONE || on as usize >= head.len() {
            continue;
        }
        // Enclosing blocks of the item declaring the const (stop at that item's fn/const/static boundary).
        let mut blocks = Vec::new();
        let mut q = parent[on as usize];
        let mut guard = 0;
        while q != NONE && guard < 128 {
            guard += 1;
            let kd = kind(q);
            if kd == k::E_BLOCK {
                blocks.push(q);
            } else if matches!(kd, k::FN | k::CONST | k::STATIC | k::FILE | k::MOD) {
                break;
            }
            q = parent[q as usize];
        }
        if blocks.is_empty() {
            continue;
        }
        let scope = owner.module;
        let mut bindings: FxMap<(u32, u32), u32> = FxMap::default();
        let mut queries: Vec<Query> = Vec::new();
        let mut qbind: Vec<(Option<u32>, u32)> = Vec::new(); // (binding name, ns)
        // Outer blocks first; inner blocks override.
        for &blk in blocks.iter().rev() {
            let end = blk.wrapping_add(size[blk as usize]);
            let mut c = blk + 1;
            while c < end {
                let kd = kind(c);
                if kd == k::USE {
                    // Every non-group `USE_TREE` in the use item is one imported path.
                    let uend = c.wrapping_add(size[c as usize]);
                    for leaf in c + 1..uend {
                        if kind(leaf) != k::USE_TREE || flags(leaf) & k::F_GROUP != 0 {
                            continue;
                        }
                        let mut chain = Vec::with_capacity(8);
                        let mut t = leaf;
                        for _ in 0..32 {
                            chain.push(t);
                            let p = parent[t as usize];
                            if p == NONE || kind(p) != k::USE_TREE {
                                break;
                            }
                            t = p;
                        }
                        let global = flags(*chain.last().unwrap()) & k::F_GLOBAL != 0;
                        let mut raw = Vec::new();
                        for &tn in chain.iter().rev() {
                            let te = tn.wrapping_add(size[tn as usize]);
                            let mut cc = tn + 1;
                            while cc < te {
                                if kind(cc) == k::PATH_SEG {
                                    raw.push(payload[cc as usize]);
                                }
                                cc += size[cc as usize].max(1);
                            }
                        }
                        let glob = flags(leaf) & k::F_GLOB != 0;
                        if !glob && raw.last() == Some(&sym::KW_SELF_LOWER) {
                            raw.pop();
                        }
                        if raw.is_empty() {
                            continue;
                        }
                        let alias = payload[leaf as usize];
                        let bind = if alias != NONE && alias != sym::UNDERSCORE {
                            Some(alias)
                        } else if glob {
                            None
                        } else {
                            raw.last().copied()
                        };
                        let mut segs = Vec::with_capacity(raw.len() + 1);
                        if global {
                            segs.push(seg::ROOT);
                        }
                        for &s in &raw {
                            segs.push(match s {
                                sym::KW_CRATE => seg::CRATE,
                                sym::KW_SELF_LOWER => seg::SELF_MOD,
                                sym::KW_SUPER => seg::SUPER,
                                sym::KW_SELF_UPPER => seg::SELF_TY,
                                s => s,
                            });
                        }
                        for ns in [NS_TYPE, NS_VALUE] {
                            queries.push(Query { segs: segs.clone(), scope, def: b.def, ns });
                            qbind.push((bind, ns));
                        }
                    }
                } else if kd != k::E_BLOCK {
                    if let Some(d) = dump.def_of(c) {
                        let name = dump.defs[d as usize].name;
                        if name != NONE {
                            let dk_ = sworld.kind(d);
                            let ty = matches!(
                                dk_,
                                dk::STRUCT
                                    | dk::UNION
                                    | dk::ENUM
                                    | dk::TRAIT
                                    | dk::TRAIT_ALIAS
                                    | dk::TY_ALIAS
                                    | dk::FOREIGN_TY
                                    | dk::ASSOC_TY
                                    | dk::MOD
                                    | dk::EXTERN_CRATE
                            );
                            let val = matches!(
                                dk_,
                                dk::STRUCT | dk::UNION | dk::VARIANT | dk::FN | dk::CONST | dk::STATIC
                            );
                            if ty {
                                bindings.insert((name, NS_TYPE), res::def(d));
                            }
                            if val {
                                bindings.insert((name, NS_VALUE), res::def(d));
                            }
                        }
                    }
                }
                c += size[c as usize].max(1);
            }
        }
        if !queries.is_empty() {
            let rs = query_chunked(w, &queries)?;
            for (&(bind, ns), r) in qbind.iter().zip(rs.iter()) {
                if let Some(bind) = bind
                    && r.rest == 0
                    && res::class(r.res) == res::DEF
                {
                    bindings.insert((bind, ns), r.res);
                }
            }
        }
        if bindings.is_empty() {
            continue;
        }
        for n in 1..b.len() as u32 {
            let kd = b.kind[n as usize];
            let ns = match kd {
                k::TY_PATH | k::TRAIT_BOUND => NS_TYPE,
                k::E_PATH | k::PAT_PATH => NS_VALUE,
                k::PAT_IDENT => NS_VALUE,
                _ => continue,
            };
            let cur = b.res[n as usize];
            if cur != 0 && res::class(cur) != res::ERR {
                continue;
            }
            let name = if kd == k::PAT_IDENT {
                b.payload[n as usize]
            } else {
                let mut segs = b.children(n).filter(|&c| b.kind[c as usize] == k::PATH_SEG);
                let (Some(s), None) = (segs.next(), segs.next()) else { continue };
                b.payload[s as usize]
            };
            if name == NONE || name >= seg::SPECIAL {
                continue;
            }
            if let Some(&r) = bindings.get(&(name, ns)) {
                b.res[n as usize] = r;
                b.rest[n as usize] = 0;
            }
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
    concorde_syntax::register(&mut w.ctx)?;
    let dump = dump_with_items(&w.corpus, &w.resolved, &w.lowered, items);
    let threads = concorde_cpu::Capabilities::global().cpu_threads.clamp(1, 8);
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

#[cfg(test)]
mod tests {
    use super::items_by_tok_arena;
    use crate::ast::k;
    use concorde_expand::arena::{Arena, NONE};

    #[test]
    fn items_by_tok_indexes_default_fields_via_const_init_parent() {
        let mut a = Arena::default();
        let push = |a: &mut Arena, kind: u16, parent: u32, size: u32, tok: u32| -> u32 {
            let id = a.head.len() as u32;
            a.head.push(kind as u32);
            a.parent.push(parent);
            a.size.push(size);
            a.tok_lo.push(tok);
            a.tok_hi.push(tok + 1);
            a.payload.push(0);
            id
        };
        // 0: STRUCT (tok 10)
        let s = push(&mut a, k::STRUCT, NONE, 5, 10);
        // 1: FIELD without default (tok 12) -> must NOT be indexed
        let f_plain = push(&mut a, k::FIELD, s, 2, 12);
        let _ty1 = push(&mut a, k::TY_PATH, f_plain, 1, 13);
        // 3: FIELD with default CONST_INIT (tok 15) -> must be indexed under tok 15 -> node 3
        let f_def = push(&mut a, k::FIELD, s, 2, 15);
        let _ci = push(&mut a, k::CONST_INIT, f_def, 1, 17);
        // 5: CONST with CONST_INIT (tok 20) -> CONST indexed at tok 20, CONST_INIT must NOT overwrite
        let c_item = push(&mut a, k::CONST, NONE, 2, 20);
        let _c_ci = push(&mut a, k::CONST_INIT, c_item, 1, 22);
        // 7: FN (tok 30) -> indexed at tok 30
        let fn_item = push(&mut a, k::FN, NONE, 1, 30);

        let m = items_by_tok_arena(&a);
        assert_eq!(m.get(&10), Some(&s));
        assert_eq!(m.get(&12), None, "plain FIELD without CONST_INIT must not be indexed");
        assert_eq!(m.get(&15), Some(&f_def), "default-value FIELD must be indexed via CONST_INIT parent");
        assert_eq!(m.get(&17), None, "CONST_INIT token itself must not be indexed");
        assert_eq!(m.get(&20), Some(&c_item));
        assert_eq!(m.get(&22), None, "CONST's CONST_INIT must not be indexed");
        assert_eq!(m.get(&30), Some(&fn_item));
    }
}
