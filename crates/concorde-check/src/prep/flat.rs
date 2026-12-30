//! The first half of body preparation (`prepare_batch`): every requested body picked by its def, the ones the front did
//! not parse staged, parsed and expanded, and all of them flattened (or taken from the bodies flattened ahead,
//! `preflat.rs`) into the batch. `prepare_flat_ahead` does the same with the expander read only, beside the tables'
//! serial tail, and can put the front's body records onto the bodies there too.

use super::bodies::{BodyBatch, BodySrc, fingerprint, on_threads, par_index_on, progress, why};
use super::{WorldRefs, flatten, ms};
use crate::ast::{Body, k};
use concorde_expand::driver::Expander;
use concorde_expand::parse::FragParser;
use concorde_resolve::bodies::BodyRes;
use concorde_resolve::consts::dk;
use concorde_ty::solve_cpu::World as SWorld;
use concorde_ty::solve_cpu::world::DefInfo;
use std::time::Instant;

/// Minimal per-def metadata (`kind`, `parent`, `node`) needed by body picking and flattening, implemented for both
/// `DefInfo` (`World::defs`) and `concorde_resolve::output::Def` (`Dump::defs`) so `prepare_flat_ahead` reads
/// `dump.defs` directly with zero `Vec<DefInfo>` cloning.
pub trait DefMeta: Sync {
    fn def_kind(&self) -> u32;
    fn def_parent(&self) -> u32;
    fn def_node(&self) -> u32;
}

impl DefMeta for DefInfo {
    #[inline]
    fn def_kind(&self) -> u32 { self.kind }
    #[inline]
    fn def_parent(&self) -> u32 { self.parent }
    #[inline]
    fn def_node(&self) -> u32 { self.node }
}

impl DefMeta for concorde_resolve::output::Def {
    #[inline]
    fn def_kind(&self) -> u32 { self.kind }
    #[inline]
    fn def_parent(&self) -> u32 { self.parent }
    #[inline]
    fn def_node(&self) -> u32 { self.node }
}

/// Where `prepare_world_tables_beside` puts, before the tables' serial tail, what its `pick` made of the solver world
/// and facts (whose kinds, parents and nodes already live immutably in `dump.defs`), for work the caller does beside
/// the tail (the bodies' take, `prepare_flat_ahead`). `None` if the tables' thread failed before.
pub type Picked<T> = std::sync::OnceLock<Option<T>>;

/// Sets a `Picked` cell to `None` unless it was set (a panic of the tables' thread must not leave a waiter blocked).
pub(super) struct PickedGuard<'a, T>(pub(super) Option<&'a Picked<T>>);

impl<T> Drop for PickedGuard<'_, T> {
    fn drop(&mut self) {
        if let Some(c) = self.0 {
            let _ = c.set(None);
        }
    }
}

/// The bodies of a batch parsed, expanded and flattened, before their paths are resolved (`resolve_flat`).
pub struct Flat {
    pub(super) out: BodyBatch,
    /// The body leaf of each prepared body.
    pub(super) leaf_of: Vec<u32>,
    /// Delegated fns (`prep/deleg.rs`): their bodies are made with the facts, by `resolve_flat`.
    pub(super) deleg: Vec<u32>,
    /// The front's records already put onto the bodies but the block traits (`prepare_flat_ahead`): per body, the
    /// number of records and of paths that resolved to nothing, `None` for a body without records.
    pub(super) applied: Option<Vec<Option<(usize, usize)>>>,
}

/// What `prepare_flat_ahead` puts onto the bodies when it has them: every body's paths (`World::bodies`) and
/// `World::merged_old`.
pub type Records<'r> = (&'r BodyRes, &'r [u32]);

/// The first half of `prepare_batch`: every body parsed, expanded and flattened. It needs neither the front's body path
/// records nor the facts' traits, so a caller can run it while the records are still being made.
pub fn prepare_flat(
    ex: &mut Expander,
    w: &WorldRefs<'_>,
    src: &mut BodySrc,
    sworld: &SWorld,
    defs: &[u32],
    threads: usize,
) -> Result<Flat, String> {
    let mut p = pick(false, ex, w, &src.fn_by_tok, &sworld.defs, defs, threads);
    let bad = stage(ex, w, src, &mut p)?;
    Ok(take(false, ex, src.pre.as_ref(), &sworld.defs, p, Some(&bad), threads))
}

/// `prepare_flat` with the expander read only, for a caller that runs it beside the tables' serial tail (which reads
/// the expander): `defs_info` is the solver world's defs as far as they are made (their kinds, parents and nodes are
/// final once the solver world is built). `None` when a body leaf is left that the front did not parse (none in a
/// build): staging, parsing and expanding it need the expander mutably, so the caller does all of it after the tables
/// with `prepare_flat`. Without such a leaf, that step of `prepare_flat` does nothing.
///
/// With `records`, the front's records are put onto the bodies too, all but the block traits, which need the facts
/// (`resolve_flat` adds them), and the record index of each body leaf comes back (`records::leaf_index`, made beside
/// the take, for `BodySrc::leaf_rec`).
#[allow(clippy::type_complexity)]
pub fn prepare_flat_ahead(
    ex: &Expander,
    w: &WorldRefs<'_>,
    src: &BodySrc,
    defs_info: &[impl DefMeta],
    defs: &[u32],
    threads: usize,
    records: Option<Records<'_>>,
) -> Option<(Flat, Option<concorde_cpu::FxMap<u32, u32>>)> {
    // On threads of its own: the tables' tail uses the pool meanwhile (`anon_consts`), and would wait for this.
    let p = pick(true, ex, w, &src.fn_by_tok, defs_info, defs, threads);
    if !p.leaves.is_empty() {
        return None;
    }
    fingerprint(ex, "parsed");
    fingerprint(ex, "expanded");
    let (mut flat, leaf_rec) = std::thread::scope(|s| {
        let ix = records.map(|(br, old)| s.spawn(move || super::records::leaf_index(br, old)));
        let flat = take(true, ex, src.pre.as_ref(), defs_info, p, None, threads);
        (flat, ix.map(|h| h.join().expect("leaf index thread")))
    });
    if let (Some((br, merged_old)), Some(leaf_rec)) = (records, leaf_rec.as_ref()) {
        let _span = concorde_cpu::trace::span("prep: records onto the flat bodies (beside the tables)");
        let t = Instant::now();
        let parts = par_body_leaf_lpt(&mut flat.out.bodies, &flat.leaf_of, threads, |bs, ls, buf| {
            bs.iter_mut()
                .zip(ls.iter().copied())
                .map(|(b, leaf)| {
                    let ti = *leaf_rec.get(&leaf)? as usize;
                    let recs = br.of(ti);
                    Some((recs.len(), super::records::apply_with_buf(b, recs, &[], merged_old, defs_info, buf)))
                })
                .collect::<Vec<_>>()
        });
        let mut flat_got = Vec::with_capacity(flat.out.bodies.len());
        for part in parts {
            flat_got.extend(part);
        }
        flat.applied = Some(flat_got);
        flat.out.ms.push(("resolve: GPU body records onto the flat bodies, beside the tables [cpu, threads]", ms(t)));
    }
    Some((flat, leaf_rec))
}

/// What `pick` found: the bodies picked, in def order (def, fn node, body leaf), the delegated fns, and the leaves the
/// front did not parse (what staging copies and parses).
struct Picks {
    out: BodyBatch,
    picked: Vec<(u32, u32, u32)>,
    deleg: Vec<u32>,
    leaves: Vec<u32>,
}

/// Each def's body leaf, found on threads (lookups only), kept in def order; and whether the front parsed it already
/// (it has a body root: every body, in a build). `defs_info`: the solver world's defs; `own` as `on_threads` takes it.
fn pick(
    own: bool,
    ex: &Expander,
    w: &WorldRefs<'_>,
    fn_by_tok: &concorde_cpu::FxMap<u32, u32>,
    defs_info: &[impl DefMeta],
    defs: &[u32],
    threads: usize,
) -> Picks {
    let mut out = BodyBatch::default();
    let t = Instant::now();
    #[derive(Default)]
    struct PickChunk {
        picked: Vec<(u32, u32, u32)>,
        deleg: Vec<u32>,
        leaves: Vec<u32>,
        fails: Vec<(u32, &'static str)>,
        no_body: usize,
    }
    let kind = |d: u32| defs_info.get(d as usize).map_or(0, DefMeta::def_kind);
    let (tok_lo, arena, roots) = (w.corpus.parsed.ast.tok_lo.as_slice(), &ex.arena, &ex.body_root);
    let n_blocks = defs.len().div_ceil(PICK_BLOCK);
    let chunks = par_index_on(own, n_blocks, threads, |bi| {
        let lo = bi * PICK_BLOCK;
        let hi = (lo + PICK_BLOCK).min(defs.len());
        let mut ch = PickChunk::default();
        for &d in &defs[lo..hi] {
            let kd = kind(d);
            let parent = defs_info.get(d as usize).map_or(crate::ast::NONE, DefMeta::def_parent);
            if !matches!(kd, dk::FN | dk::ASSOC_FN | dk::CONST | dk::ASSOC_CONST | dk::STATIC | dk::FIELD)
                || kind(parent) == dk::FOREIGN_MOD
            {
                ch.no_body += 1;
                continue;
            }
            let node = defs_info[d as usize].def_node();
            let Some(&fnode) = fn_by_tok.get(&tok_lo[node as usize]) else {
                if kd == dk::FIELD {
                    ch.no_body += 1;
                } else {
                    ch.fails.push((d, why::NO_NODE));
                }
                continue;
            };
            if matches!(arena.kind(fnode as usize), k::REUSE | k::REUSE_ITEM) {
                ch.deleg.push(d);
                continue;
            }
            let want_kind =
                if matches!(kd, dk::CONST | dk::ASSOC_CONST | dk::STATIC | dk::FIELD) { k::CONST_INIT } else { k::FN_BODY };
            match arena.children(fnode as usize).find(|&c| arena.kind(c) == want_kind) {
                Some(leaf) => {
                    let leaf = leaf as u32;
                    ch.picked.push((d, fnode, leaf));
                    if !roots.contains_key(&leaf) {
                        ch.leaves.push(leaf);
                    }
                }
                None => ch.no_body += 1,
            }
        }
        ch
    });
    let (mut n_picked, mut n_deleg, mut n_leaves, mut n_fails) = (0usize, 0usize, 0usize, 0usize);
    for ch in &chunks {
        n_picked += ch.picked.len();
        n_deleg += ch.deleg.len();
        n_leaves += ch.leaves.len();
        n_fails += ch.fails.len();
        out.no_body += ch.no_body;
    }
    let mut picked: Vec<(u32, u32, u32)> = Vec::with_capacity(n_picked);
    let mut deleg: Vec<u32> = Vec::with_capacity(n_deleg);
    let mut leaves: Vec<u32> = Vec::with_capacity(n_leaves);
    out.fails.reserve(n_fails);
    for ch in chunks {
        picked.extend_from_slice(&ch.picked);
        deleg.extend_from_slice(&ch.deleg);
        leaves.extend_from_slice(&ch.leaves);
        out.fails.extend_from_slice(&ch.fails);
    }
    out.with_body = picked.len() + deleg.len() + out.fails.len();
    out.ms.push(("pick [cpu]", ms(t)));
    progress(&format!("picked {} bodies of {} defs", picked.len(), defs.len()));
    Picks { out, picked, deleg, leaves }
}

/// Parse: copy (or transcribe) the tokens of every body the front did not parse, parse them all in one call (the GPU,
/// or its CPU twin), link the results under their leaves; then expand the macro calls found in them. Returns which
/// picks had a parse error.
fn stage(ex: &mut Expander, w: &WorldRefs<'_>, src: &mut BodySrc, p: &mut Picks) -> Result<Vec<bool>, String> {
    let (out, picked, leaves) = (&mut p.out, &p.picked, &p.leaves);
    // (Overlapping the GPU parse of the plain copies with the transcription of the deferred bodies was measured: no
    // gain, since the second GPU call pays its fixed costs again.)
    let t = Instant::now();
    let n_diags = ex.diags.len();
    let first_seg = ex.arena.len();
    // The parser's buffers are allocated as soon as the staged size is known and made resident by a batch of their
    // own while the tokens are written.
    let plan = ex.plan_stage(leaves)?;
    let mut g = src.gpu.as_ref().map(|gp| concorde_expand::syntax_glue::GpuSyn::new(w.ctx, gp));
    if let (Some(g), Some(gp), true) = (g.as_mut(), src.gpu.as_ref(), plan.units() > 0) {
        g.scratch = Some(gp.frag_scratch(w.ctx, plan.tokens(), plan.units())?);
    }
    let staged = ex.write_stage(plan);
    out.ms.push(("stage tokens (transcribe deferred bodies) [cpu]", ms(t)));
    let t = Instant::now();
    let (lo, hi) = (staged.lo, staged.hi);
    let parsed = match g.as_mut() {
        Some(g) => {
            let r = g.parse_fragments(&ex.toks, lo, hi, &staged.starts, &staged.entries)?;
            out.parse_gpu_ms = g.stats.gpu_ms;
            r
        }
        None => src.syn.parse_fragments(&ex.toks, lo, hi, &staged.starts, &staged.entries)?,
    };
    out.ms.push((if src.gpu.is_some() { "parse bodies [gpu]" } else { "parse bodies [cpu, parser pool]" }, ms(t)));
    let t = Instant::now();
    ex.attach_bodies(&staged, &parsed);
    drop(parsed);
    out.ms.push(("attach parsed bodies [cpu]", ms(t)));
    fingerprint(ex, "parsed");
    let t = Instant::now();
    let st = ex.expand_in_bodies(first_seg, &mut src.syn, Default::default())?;
    out.invocations = st.invocations;
    out.ms.push(("expand macro calls in bodies [cpu]", ms(t)));
    progress(&format!("expand {:.1} ms: {st:?}", ms(t)));
    fingerprint(ex, "expanded");

    // Attribute the new diagnostics to bodies: parse errors name the leaf, failed expansions a node inside it.
    let span = concorde_cpu::trace::span("prep: attribute diagnostics");
    // (No new diagnostics, as in a build where the front parsed and expanded every body: no index of the leaves.)
    let leaf_ix: concorde_cpu::FxMap<u32, usize> = if ex.diags.len() > n_diags {
        picked.iter().enumerate().map(|(i, p)| (p.2, i)).collect()
    } else {
        concorde_cpu::FxMap::default()
    };
    let mut bad = vec![false; picked.len()];
    let mut exp_failed = vec![false; picked.len()];
    for dg in &ex.diags[n_diags..] {
        let mut n = dg.node;
        let mut steps = 0;
        while n != crate::ast::NONE && steps < 100_000 {
            if let Some(&i) = leaf_ix.get(&n) {
                if dg.msg.starts_with("parse error in body") {
                    bad[i] = true;
                } else {
                    exp_failed[i] = true;
                }
                break;
            }
            n = ex.arena.parent[n as usize];
            steps += 1;
        }
    }
    out.expand_failed = exp_failed.iter().filter(|&&b| b).count();
    drop(span);
    Ok(bad)
}

/// Flatten on worker threads (the expander is read-only from here on), or take the body flattened ahead (`pre`): a
/// lookup and a move, on the same threads. `bad`: the picks with a parse error; `own` as `on_threads` takes it.
fn take(
    own: bool,
    exr: &Expander,
    pre: Option<&super::preflat::PreFlat>,
    defs_info: &[impl DefMeta],
    p: Picks,
    bad: Option<&[bool]>,
    threads: usize,
) -> Flat {
    let Picks { mut out, picked, deleg, .. } = p;
    let t = Instant::now();
    let span = concorde_cpu::trace::span("prep: flatten (or take)");
    let fresh = |&(d, fnode, leaf): &(u32, u32, u32)| {
        if matches!(defs_info.get(d as usize).map_or(0, DefMeta::def_kind), dk::CONST | dk::ASSOC_CONST | dk::STATIC | dk::FIELD) {
            flatten::flatten_const(exr, fnode, leaf, d)
        } else {
            flatten::flatten_fn(exr, fnode, leaf, d)
        }
    };
    // Write every flattened/taken `Body` directly into the output `Vec<Body>` buffer in parallel (faulting pages
    // as workers write and avoiding the 22+ MB `Vec<Vec<Option<Body>>>` staging buffer + second `move_kept` copy).
    let n = picked.len();
    let mut slots = InPlaceBodies::<Body>::new(n);
    // Fine 64-body blocks when flattening ASTs from scratch (`pre.is_none()`, e.g. `rustc-main`'s 76k workspace
    // bodies) prevent coarse-block tail stragglers; fast `PreFlat` moves keep the larger 512-body `TAKE_BLOCK`.
    let block = if pre.is_some() { TAKE_BLOCK } else { FLATTEN_BLOCK };
    let n_blocks = n.div_ceil(block);
    if n_blocks > 0 {
        let lpt = if pre.is_none() && n > 1 && threads > 1 {
            plan_flatten_lpt(exr, defs_info, &picked)
        } else {
            FlattenLpt::default()
        };
        let base = SendPtr(slots.buf.as_mut_ptr());
        let present = SendPtr(slots.present.as_mut_ptr());
        let next_split = std::sync::atomic::AtomicUsize::new(0);
        let next_giant = std::sync::atomic::AtomicUsize::new(0);
        let next = std::sync::atomic::AtomicUsize::new(0);
        let write_body = |i: usize, body: Body| {
            // SAFETY: each pick index `i < n == capacity` is claimed exclusively once across split/giant/block queues.
            unsafe {
                base.get().add(i).write(body);
                *present.get().add(i) = 1;
            }
        };
        let work = || {
            loop {
                let si = next_split.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if si >= lpt.split_tasks.len() {
                    break;
                }
                let (ji, gi) = lpt.split_tasks[si];
                let job = &lpt.split_jobs[ji];
                let sub = flatten::flatten_child_group(exr, job.def, &job.groups[gi]);
                job.done.lock().unwrap()[gi] = Some(sub);
                if job.remaining.fetch_sub(1, std::sync::atomic::Ordering::AcqRel) == 1 {
                    let subs: Vec<flatten::SubFlat> =
                        std::mem::take(&mut *job.done.lock().unwrap()).into_iter().map(Option::unwrap).collect();
                    if let Some(body) = flatten::flatten_fn_with_split(
                        exr,
                        job.fnode,
                        job.leaf,
                        job.def,
                        job.container,
                        job.first_child,
                        &subs,
                    ) {
                        write_body(job.pick_idx, body);
                    }
                }
            }
            loop {
                let gi = next_giant.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if gi >= lpt.giants.len() {
                    break;
                }
                let i = lpt.giants[gi];
                if let Some(body) = fresh(&picked[i]) {
                    write_body(i, body);
                }
            }
            loop {
                let bi = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if bi >= n_blocks {
                    break;
                }
                let lo = bi * block;
                let hi = (lo + block).min(n);
                let (mut taken_n, mut missed_n) = (0usize, 0usize);
                for (off, pk) in picked[lo..hi].iter().enumerate() {
                    let i = lo + off;
                    if lpt.is_special(i) {
                        continue;
                    }
                    let &(d, fnode, leaf) = pk;
                    let got = match pre {
                        Some(p) => match p.take_uncounted(fnode, leaf, d) {
                            Some(b) => {
                                taken_n += 1;
                                if p.check {
                                    let f = fresh(pk);
                                    let same = match (&b, &f) {
                                        (Some(x), Some(y)) => super::preflat::same(x, y),
                                        (None, None) => true,
                                        _ => false,
                                    };
                                    assert!(
                                        same,
                                        "CONCORDE_EARLY_FLATTEN=check: def {d} (leaf {leaf}) flattened ahead differs"
                                    );
                                }
                                b
                            }
                            None => {
                                missed_n += 1;
                                fresh(pk)
                            }
                        },
                        None => fresh(pk),
                    };
                    if let Some(body) = got {
                        write_body(i, body);
                    }
                }
                if let Some(p) = pre {
                    p.record_counts(taken_n, missed_n);
                }
            }
        };
        let total_units = n_blocks + lpt.giants.len() + lpt.split_tasks.len();
        if threads.max(1).min(total_units) > 1 {
            on_threads(own, threads, &work);
        } else {
            work();
        }
    }
    drop(span);
    let span = concorde_cpu::trace::span("prep: collect flat bodies");
    // Compact in place: on the normal zero-failure case every pick is kept at `i == w` with zero moves; failed or
    // `bad` picks drop/skip and shift surviving bodies left without allocating a second buffer.
    // `present` strictly implies `exr.body_root` contains `picked[i].2` (`flatten_fn`/`flatten_const`/`PreFlat`
    // all require a `body_root` entry), so checking `present` first skips 100% of serial hash probes on valid bodies.
    let mut flat_leaves = Vec::with_capacity(n);
    let bodies = slots.compact(|i, present| {
        let d = picked[i].0;
        let is_bad = bad.is_some_and(|b| b[i]);
        if present {
            if is_bad {
                out.fails.push((d, why::PARSE_ERROR));
                false
            } else {
                out.parsed += 1;
                flat_leaves.push(picked[i].2);
                true
            }
        } else if !exr.body_root.contains_key(&picked[i].2) {
            out.fails.push((d, why::NOT_PARSED));
            false
        } else if is_bad {
            out.fails.push((d, why::PARSE_ERROR));
            false
        } else {
            out.parsed += 1;
            out.fails.push((d, why::FLATTEN));
            false
        }
    });
    out.bodies = bodies;
    let leaf_of: Vec<u32> = flat_leaves;
    drop(span);
    out.ms.push(("attribute diagnostics, flatten [cpu, threads]", ms(t)));
    progress(&format!("flatten {:.1} ms", ms(t)));
    Flat { out, leaf_of, deleg, applied: None }
}

/// Picks per unit of work of the take (`prepare_flat`): a take is a lookup and a move, so blocks are larger than
/// `FLATTEN_BLOCK`.
const TAKE_BLOCK: usize = 512;

/// Picks per unit of work when flattening ASTs from scratch (`pre.is_none()`): fine enough to balance mega-bodies
/// across all workers without tail straggling.
const FLATTEN_BLOCK: usize = 64;

/// Defs per block of the pick (`prepare_flat`).
const PICK_BLOCK: usize = 2048;

/// Token-span prefilter before checking exact arena size for LPT giant flattening (`plan_flatten_lpt`).
const GIANT_FLATTEN_TOKS: u32 = 1024;
/// Minimum arena node count to isolate a body into the LPT giant flattening queue.
const GIANT_FLATTEN_NODES: u32 = 2048;

/// Multi-worker state for a single giant `E_MATCH` / `E_BLOCK` body whose child groups flatten in parallel.
struct SplitJob {
    pick_idx: usize,
    def: u32,
    fnode: u32,
    leaf: u32,
    container: u32,
    first_child: u32,
    groups: Vec<Vec<u32>>,
    remaining: std::sync::atomic::AtomicUsize,
    done: std::sync::Mutex<Vec<Option<flatten::SubFlat>>>,
}

/// LPT dispatch plan for from-scratch flattening: parallel giant-match/block child groups first, then LPT-sorted
/// solo giant bodies, then normal `FLATTEN_BLOCK` sweeps skipping already-claimed indices.
#[derive(Default)]
struct FlattenLpt {
    split_jobs: Vec<SplitJob>,
    split_tasks: Vec<(usize, usize)>,
    giants: Vec<usize>,
    special_bits: Vec<u64>,
}

impl FlattenLpt {
    #[inline]
    fn is_special(&self, i: usize) -> bool {
        let w = i >> 6;
        w < self.special_bits.len() && ((self.special_bits[w] >> (i & 63)) & 1) != 0
    }

    fn mark_special(&mut self, i: usize, n: usize) {
        if self.special_bits.is_empty() {
            self.special_bits.resize(n.div_ceil(64), 0);
        }
        self.special_bits[i >> 6] |= 1u64 << (i & 63);
    }
}

fn plan_flatten_lpt(exr: &Expander, defs_info: &[impl DefMeta], picked: &[(u32, u32, u32)]) -> FlattenLpt {
    let mut plan = FlattenLpt::default();
    let mut scored_giants: Vec<(u32, usize)> = Vec::new();
    let mut scored_splits: Vec<(u32, usize)> = Vec::new();
    let n = picked.len();
    for (i, &(d, fnode, leaf)) in picked.iter().enumerate() {
        let lo = exr.arena.tok_lo.get(leaf as usize).copied().unwrap_or(0);
        let hi = exr.arena.tok_hi.get(leaf as usize).copied().unwrap_or(0);
        if hi.saturating_sub(lo) < GIANT_FLATTEN_TOKS {
            continue;
        }
        let Some(&root) = exr.body_root.get(&leaf) else { continue };
        let sz = exr.arena.size.get(root as usize).copied().unwrap_or(0);
        if sz < GIANT_FLATTEN_NODES {
            continue;
        }
        let is_fn = !matches!(
            defs_info.get(d as usize).map_or(0, DefMeta::def_kind),
            dk::CONST | dk::ASSOC_CONST | dk::STATIC | dk::FIELD
        );
        if is_fn
            && sz >= flatten::SPLIT_MIN_ARENA_NODES
            && let Some(spec) = flatten::find_giant_split(exr, leaf)
        {
            let ng = spec.groups.len();
            let ji = plan.split_jobs.len();
            plan.split_jobs.push(SplitJob {
                pick_idx: i,
                def: d,
                fnode,
                leaf,
                container: spec.container,
                first_child: spec.first_child,
                groups: spec.groups,
                remaining: std::sync::atomic::AtomicUsize::new(ng),
                done: std::sync::Mutex::new((0..ng).map(|_| None).collect()),
            });
            scored_splits.push((sz, ji));
            plan.mark_special(i, n);
        } else {
            scored_giants.push((sz, i));
            plan.mark_special(i, n);
        }
    }
    scored_splits.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    for (_, ji) in scored_splits {
        let ng = plan.split_jobs[ji].groups.len();
        for gi in 0..ng {
            plan.split_tasks.push((ji, gi));
        }
    }
    scored_giants.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    plan.giants = scored_giants.into_iter().map(|x| x.1).collect();
    plan
}

/// Builds node-budgeted contiguous chunk ranges and an LPT dispatch order (largest total AST nodes first, giant
/// bodies `>= 2048` nodes isolated solo) for parallel GPU body record application.
fn plan_record_chunks_lpt(bodies: &[Body]) -> (Vec<std::ops::Range<usize>>, Vec<usize>) {
    const MAX_BODIES: usize = 128;
    const MAX_NODES: usize = 16_384;
    const GIANT_NODES: usize = 2048;
    let mut ranges: Vec<std::ops::Range<usize>> = Vec::with_capacity(bodies.len() / 64 + 8);
    let mut costs: Vec<(usize, usize)> = Vec::with_capacity(bodies.len() / 64 + 8);
    let (mut start, mut nodes) = (0usize, 0usize);
    for (i, b) in bodies.iter().enumerate() {
        let bl = b.len();
        if bl >= GIANT_NODES {
            if i > start {
                let ci = ranges.len();
                ranges.push(start..i);
                costs.push((nodes, ci));
            }
            let ci = ranges.len();
            ranges.push(i..i + 1);
            costs.push((bl, ci));
            start = i + 1;
            nodes = 0;
            continue;
        }
        if i > start && (i - start >= MAX_BODIES || nodes + bl > MAX_NODES) {
            let ci = ranges.len();
            ranges.push(start..i);
            costs.push((nodes, ci));
            start = i;
            nodes = 0;
        }
        nodes += bl;
    }
    if bodies.len() > start {
        let ci = ranges.len();
        ranges.push(start..bodies.len());
        costs.push((nodes, ci));
    }
    costs.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    let order = costs.into_iter().map(|x| x.1).collect();
    (ranges, order)
}

/// Applies `f` to node-budgeted `(bodies, leaves)` chunks dispatched in LPT descending-cost order while returning
/// per-chunk results in original chunk order.
fn par_body_leaf_lpt<R: Send>(
    bodies: &mut [Body],
    leaves: &[u32],
    threads: usize,
    f: impl Fn(&mut [Body], &[u32], &mut Vec<(u32, u32)>) -> R + Sync,
) -> Vec<R> {
    if bodies.is_empty() {
        return Vec::new();
    }
    let (ranges, order) = plan_record_chunks_lpt(bodies);
    let n_chunks = ranges.len();
    let n_threads = threads.max(1).min(n_chunks);
    if n_threads == 1 {
        let mut buf = Vec::with_capacity(256);
        return ranges
            .into_iter()
            .map(|r| f(&mut bodies[r.clone()], &leaves[r], &mut buf))
            .collect();
    }
    let bodies_ptr = SendPtr(bodies.as_mut_ptr());
    let mut slots: Vec<Option<R>> = (0..n_chunks).map(|_| None).collect();
    let slots_ptr = SendPtr(slots.as_mut_ptr());
    let next = std::sync::atomic::AtomicUsize::new(0);
    on_threads(true, n_threads, &|| {
        let mut buf: Vec<(u32, u32)> = Vec::with_capacity(256);
        loop {
            let oi = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if oi >= n_chunks {
                break;
            }
            let ci = order[oi];
            let r = ranges[ci].clone();
            // SAFETY: each `ci` is claimed strictly once via `order[oi]`, so `bodies[r]` and `slots[ci]` are disjoint.
            let res = unsafe {
                let bs = std::slice::from_raw_parts_mut(bodies_ptr.get().add(r.start), r.len());
                f(bs, &leaves[r], &mut buf)
            };
            unsafe { *slots_ptr.get().add(ci) = Some(res) };
        }
    });
    slots.into_iter().map(|s| s.expect("every LPT record chunk completed")).collect()
}

/// A raw pointer handed to a scoped thread.
struct SendPtr<T>(*mut T);

impl<T> Clone for SendPtr<T> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T> Copy for SendPtr<T> {}
// SAFETY: used only for memory that one thread at a time writes (see the users).
unsafe impl<T> Send for SendPtr<T> {}
unsafe impl<T> Sync for SendPtr<T> {}

impl<T> SendPtr<T> {
    /// The pointer (a method, so that a closure captures the whole `SendPtr`, not its field).
    fn get(self) -> *mut T {
        self.0
    }
}

/// Panic-safe in-place buffer for parallel direct writes into `Vec<T>` spare capacity with 1-byte presence flags.
/// Drops every initialized slot if unwound before [`Self::compact`], and performs zero moves when all slots are kept.
struct InPlaceBodies<T> {
    buf: Vec<T>,
    present: Vec<u8>,
}

impl<T> InPlaceBodies<T> {
    fn new(n: usize) -> Self {
        Self { buf: Vec::with_capacity(n), present: vec![0u8; n] }
    }

    fn compact(mut self, mut keep: impl FnMut(usize, bool) -> bool) -> Vec<T> {
        let n = self.present.len();
        let ptr = self.buf.as_mut_ptr();
        let mut w = 0usize;
        for i in 0..n {
            let is_present = self.present[i] != 0;
            if is_present {
                self.present[i] = 0;
                if keep(i, true) {
                    if w != i {
                        // SAFETY: `i` was initialized and `w < i` is vacant (`w` already moved or never filled).
                        unsafe {
                            let v = ptr.add(i).read();
                            ptr.add(w).write(v);
                        }
                    }
                    w += 1;
                } else {
                    // SAFETY: `i` was initialized and is no longer tracked in `present`.
                    unsafe { ptr.add(i).drop_in_place() };
                }
            } else {
                let _ = keep(i, false);
            }
        }
        let mut buf = std::mem::take(&mut self.buf);
        self.present.clear();
        // SAFETY: slots `0..w` are initialized and `w <= n <= buf.capacity()`.
        unsafe { buf.set_len(w) };
        buf
    }
}

impl<T> Drop for InPlaceBodies<T> {
    fn drop(&mut self) {
        let ptr = self.buf.as_mut_ptr();
        for (i, &p) in self.present.iter().enumerate() {
            if p != 0 {
                // SAFETY: slot `i` was written by a worker and not yet compacted out.
                unsafe { ptr.add(i).drop_in_place() };
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::InPlaceBodies;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct DropItem<'a> {
        id: usize,
        drops: &'a AtomicUsize,
    }

    impl Drop for DropItem<'_> {
        fn drop(&mut self) {
            self.drops.fetch_add(1, Ordering::Relaxed);
        }
    }

    #[test]
    fn wave118_in_place_bodies_compaction_and_drop_safety() {
        let drops = AtomicUsize::new(0);

        // 1. All kept: zero moves, exact order, exact drop count on Vec drop.
        {
            let mut s = InPlaceBodies::<DropItem>::new(6);
            for i in 0..6 {
                unsafe { s.buf.as_mut_ptr().add(i).write(DropItem { id: i * 10, drops: &drops }) };
                s.present[i] = 1;
            }
            let out = s.compact(|_, present| present);
            assert_eq!(out.iter().map(|x| x.id).collect::<Vec<_>>(), vec![0, 10, 20, 30, 40, 50]);
            assert_eq!(drops.load(Ordering::Relaxed), 0);
        }
        assert_eq!(drops.load(Ordering::Relaxed), 6);

        // 2. Mixed missing slots and rejected (`bad`) slots: rejected items dropped immediately, survivors compacted.
        drops.store(0, Ordering::Relaxed);
        {
            let mut s = InPlaceBodies::<DropItem>::new(6);
            for i in [0usize, 2, 3, 5] {
                unsafe { s.buf.as_mut_ptr().add(i).write(DropItem { id: i, drops: &drops }) };
                s.present[i] = 1;
            }
            let mut seen_missing = Vec::new();
            let out = s.compact(|i, present| {
                if !present {
                    seen_missing.push(i);
                    return false;
                }
                i != 2 // reject slot 2 as `bad`
            });
            assert_eq!(seen_missing, vec![1, 4]);
            assert_eq!(out.iter().map(|x| x.id).collect::<Vec<_>>(), vec![0, 3, 5]);
            assert_eq!(drops.load(Ordering::Relaxed), 1, "rejected slot 2 must be dropped during compact");
        }
        assert_eq!(drops.load(Ordering::Relaxed), 4);

        // 3. Unwind/drop before compact drops every initialized slot exactly once without touching vacant slots.
        drops.store(0, Ordering::Relaxed);
        {
            let mut s = InPlaceBodies::<DropItem>::new(5);
            for i in [1usize, 4] {
                unsafe { s.buf.as_mut_ptr().add(i).write(DropItem { id: i, drops: &drops }) };
                s.present[i] = 1;
            }
        }
        assert_eq!(drops.load(Ordering::Relaxed), 2);
    }

    #[test]
    fn wave136_record_chunks_lpt_isolates_giants_and_preserves_exact_order() {
        use super::{par_body_leaf_lpt, plan_record_chunks_lpt};
        use crate::ast::Body;

        let sized = |def: u32, n: usize| Body { def, kind: vec![0; n], ..Default::default() };
        let mut bodies = vec![
            sized(0, 100),
            sized(1, 200),
            sized(2, 3000), // giant solo
            sized(3, 150),
            sized(4, 5000), // largest giant solo
            sized(5, 50),
        ];
        let leaves: Vec<u32> = (10..16).collect();
        let (ranges, order) = plan_record_chunks_lpt(&bodies);
        assert_eq!(ranges, vec![0..2, 2..3, 3..4, 4..5, 5..6]);
        // Dispatch order: chunk 3 (5000) -> chunk 1 (3000) -> chunk 0 (300) -> chunk 2 (150) -> chunk 4 (50).
        assert_eq!(order, vec![3, 1, 0, 2, 4]);

        let parts = par_body_leaf_lpt(&mut bodies, &leaves, 4, |bs, ls, _buf| {
            bs.iter_mut()
                .zip(ls.iter().copied())
                .map(|(b, l)| {
                    b.n_items = l;
                    (b.def, l)
                })
                .collect::<Vec<_>>()
        });
        let flat: Vec<(u32, u32)> = parts.into_iter().flatten().collect();
        assert_eq!(flat, vec![(0, 10), (1, 11), (2, 12), (3, 13), (4, 14), (5, 15)]);
        assert_eq!(bodies.iter().map(|b| b.n_items).collect::<Vec<_>>(), leaves);
    }

    #[test]
    fn wave136_take_lpt_and_split_match_matches_single_thread_bit_exact() {
        use super::{Picks, plan_flatten_lpt, take};
        use crate::ast::{NONE, k};
        use concorde_expand::arena::Arena;
        use concorde_expand::driver::{ExpandInput, Expander};
        use concorde_expand::tok::{Source, Symbols, Toks};
        use concorde_resolve::consts::dk;
        use concorde_ty::solve_cpu::world::DefInfo;

        let push_a = |a: &mut Arena, kind: u16, parent: u32| -> usize {
            let i = a.len();
            a.head.push(kind as u32);
            a.parent.push(parent);
            a.size.push(1);
            a.tok_lo.push(0);
            a.tok_hi.push(0);
            a.payload.push(NONE);
            i
        };
        let close_a = |a: &mut Arena, i: usize| {
            a.size[i] = (a.len() - i) as u32;
        };

        let mut src_bytes = Vec::new();
        let mut toks = Toks::default();
        let mut push_tok = |kind: u8, s: &str| -> u32 {
            let idx = toks.kind.len() as u32;
            let lo = src_bytes.len() as u32;
            src_bytes.extend_from_slice(s.as_bytes());
            let hi = src_bytes.len() as u32;
            toks.kind.push(kind);
            toks.flags.push(0);
            toks.lo.push(lo);
            toks.hi.push(hi);
            toks.aux.push(NONE);
            toks.ctx.push(0);
            idx
        };
        let str_tok = push_tok(4, "\"hello\"");
        let int_tok = push_tok(2, "7");

        let mut a = Arena::default();
        let mut picked = Vec::new();
        let mut defs_info = Vec::new();
        let mut body_roots = Vec::new();

        // Body 0: small fn; Body 1: giant 72-arm E_MATCH (> 4096 arena nodes -> SplitJob); Body 2: small fn.
        for bi in 0..3u32 {
            let fnode = push_a(&mut a, k::FN, NONE);
            let ps = push_a(&mut a, k::PARAMS, fnode as u32);
            close_a(&mut a, ps);
            let leaf = push_a(&mut a, k::FN_BODY, fnode as u32);
            if bi == 1 {
                a.tok_lo[leaf] = 0;
                a.tok_hi[leaf] = 5000;
            }
            close_a(&mut a, leaf);
            close_a(&mut a, fnode);

            let root = push_a(&mut a, k::E_BLOCK, NONE);
            let st = push_a(&mut a, k::STMT_EXPR, root as u32);
            if bi == 1 {
                let m = push_a(&mut a, k::E_MATCH, st as u32);
                let sc = push_a(&mut a, k::E_LIT, m as u32);
                a.payload[sc] = int_tok;
                a.tok_lo[sc] = int_tok;
                a.tok_hi[sc] = int_tok + 1;
                close_a(&mut a, sc);
                // 72 arms * ~60 nodes each = ~4320 arena nodes (>= SPLIT_MIN_ARENA_NODES = 4096).
                for _ in 0..72 {
                    let arm = push_a(&mut a, k::ARM, m as u32);
                    let pat = push_a(&mut a, k::PAT_LIT, arm as u32);
                    a.tok_lo[pat] = int_tok;
                    a.tok_hi[pat] = int_tok + 1;
                    close_a(&mut a, pat);
                    let ablk = push_a(&mut a, k::E_BLOCK, arm as u32);
                    for _ in 0..28 {
                        let ast = push_a(&mut a, k::STMT_SEMI, ablk as u32);
                        let lit = push_a(&mut a, k::E_LIT, ast as u32);
                        a.payload[lit] = str_tok;
                        a.tok_lo[lit] = str_tok;
                        a.tok_hi[lit] = str_tok + 1;
                        close_a(&mut a, lit);
                        close_a(&mut a, ast);
                    }
                    close_a(&mut a, ablk);
                    close_a(&mut a, arm);
                }
                close_a(&mut a, m);
            } else {
                let lit = push_a(&mut a, k::E_LIT, st as u32);
                a.payload[lit] = int_tok;
                a.tok_lo[lit] = int_tok;
                a.tok_hi[lit] = int_tok + 1;
                close_a(&mut a, lit);
            }
            close_a(&mut a, st);
            close_a(&mut a, root);

            body_roots.push((leaf as u32, root as u32));
            picked.push((bi, fnode as u32, leaf as u32));
            defs_info.push(DefInfo { kind: dk::FN, parent: NONE, name: 0, node: fnode as u32 });
        }

        let mut ex = Expander::new(ExpandInput {
            src: Source::new(src_bytes),
            syms: Symbols::new(vec![], vec![]),
            toks,
            arena: a,
            crates: vec![],
        });
        for (leaf, root) in body_roots {
            ex.body_root.insert(leaf, root);
        }

        let lpt = plan_flatten_lpt(&ex, &defs_info, &picked);
        assert_eq!(lpt.split_jobs.len(), 1, "72-arm >4096-node E_MATCH must become a parallel SplitJob");
        assert!(lpt.split_tasks.len() >= 2, "must spawn >= 2 parallel arm groups");

        let seq = take(
            true,
            &ex,
            None,
            &defs_info,
            Picks { out: Default::default(), picked: picked.clone(), deleg: vec![], leaves: vec![] },
            None,
            1,
        );
        let par = take(
            true,
            &ex,
            None,
            &defs_info,
            Picks { out: Default::default(), picked, deleg: vec![], leaves: vec![] },
            None,
            4,
        );
        assert_eq!(seq.out.bodies.len(), 3);
        assert_eq!(par.out.bodies.len(), 3);
        assert_eq!(seq.leaf_of, par.leaf_of);
        for (i, (sb, pb)) in seq.out.bodies.iter().zip(&par.out.bodies).enumerate() {
            assert!(
                super::super::preflat::same(sb, pb),
                "body {i} differs between 1-thread and 4-thread LPT split take"
            );
        }
    }
}
