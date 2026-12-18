//! The first half of body preparation (`prepare_batch`): every requested body picked by its def, the ones the front did
//! not parse staged, parsed and expanded, and all of them flattened (or taken from the bodies flattened ahead,
//! `preflat.rs`) into the batch. `prepare_flat_ahead` does the same with the expander read only, beside the tables'
//! serial tail, and can put the front's body records onto the bodies there too.

use super::bodies::{BodyBatch, BodySrc, fingerprint, on_threads, par_blocks_on, progress, why};
use super::{WorldRefs, flatten, ms};
use crate::ast::{Body, k};
use concorde_expand::driver::Expander;
use concorde_expand::parse::FragParser;
use concorde_resolve::bodies::BodyRes;
use concorde_resolve::consts::dk;
use concorde_ty::dump::Dump;
use concorde_ty::solve_cpu::World as SWorld;
use concorde_ty::solve_cpu::world::DefInfo;
use std::time::Instant;

/// Where `prepare_world_tables_beside` puts, before the tables' serial tail, the solver world's defs as they are then
/// (their kinds, parents and nodes are final: the tail only appends stand-in defs) with what its `pick` made of them
/// and the facts (also final for `pick`: the crates, symbols and kinds), for work the caller does beside the tail (the
/// bodies' take, `prepare_flat_ahead`). `None` if the tables' thread failed before.
pub type Picked<T> = std::sync::OnceLock<Option<(Vec<concorde_ty::solve_cpu::world::DefInfo>, T)>>;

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
    Ok(take(false, ex, src.pre.as_ref(), &sworld.defs, p, &bad, threads))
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
    defs_info: &[DefInfo],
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
    let bad = vec![false; p.picked.len()];
    let (mut flat, leaf_rec) = std::thread::scope(|s| {
        let ix = records.map(|(br, old)| s.spawn(move || super::records::leaf_index(br, old)));
        let flat = take(true, ex, src.pre.as_ref(), defs_info, p, &bad, threads);
        (flat, ix.map(|h| h.join().expect("leaf index thread")))
    });
    if let (Some((br, merged_old)), Some(leaf_rec)) = (records, leaf_rec.as_ref()) {
        let _span = concorde_cpu::trace::span("prep: records onto the flat bodies (beside the tables)");
        let t = Instant::now();
        const REC_CHUNK: usize = 128;
        let n = flat.out.bodies.len();
        let n_chunks = n.div_ceil(REC_CHUNK);
        let n_threads = threads.max(1).min(n_chunks.max(1));
        let apply_slice = |bs: &mut [Body], ls: &[u32], buf: &mut Vec<(u32, u32)>| -> Vec<Option<(usize, usize)>> {
            bs.iter_mut()
                .zip(ls.iter().copied())
                .map(|(b, leaf)| {
                    let ti = *leaf_rec.get(&leaf)? as usize;
                    let recs = br.of(ti);
                    Some((recs.len(), super::records::apply_with_buf(b, recs, &[], merged_old, defs_info, buf)))
                })
                .collect()
        };
        let got: Vec<Option<(usize, usize)>> = if n_threads == 1 {
            apply_slice(&mut flat.out.bodies, &flat.leaf_of, &mut Vec::with_capacity(256))
        } else {
            let work = std::sync::Mutex::new(
                flat.out.bodies.chunks_mut(REC_CHUNK).zip(flat.leaf_of.chunks(REC_CHUNK)).enumerate(),
            );
            let results: std::sync::Mutex<Vec<(usize, Vec<Option<(usize, usize)>>)>> =
                std::sync::Mutex::new(Vec::with_capacity(n_chunks));
            on_threads(true, n_threads, &|| {
                let mut buf: Vec<(u32, u32)> = Vec::with_capacity(256);
                let mut local = Vec::new();
                loop {
                    let Some((ci, (bodies_c, leaves_c))) = work.lock().unwrap().next() else { break };
                    local.push((ci, apply_slice(bodies_c, leaves_c, &mut buf)));
                }
                if !local.is_empty() {
                    results.lock().unwrap().extend(local);
                }
            });
            let mut parts = results.into_inner().unwrap();
            parts.sort_unstable_by_key(|p| p.0);
            let mut flat_got = Vec::with_capacity(n);
            for (_, part) in parts {
                flat_got.extend(part);
            }
            flat_got
        };
        flat.applied = Some(got);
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
    defs_info: &[DefInfo],
    defs: &[u32],
    threads: usize,
) -> Picks {
    let mut out = BodyBatch::default();
    let t = Instant::now();
    enum Pick {
        NoBody,
        NoNode,
        /// A delegated fn (`reuse`): its body is built from the callee (`prep/deleg_body.rs`).
        Deleg,
        Leaf(u32, u32, bool),
    }
    let kind = |d: u32| defs_info.get(d as usize).map_or(0, |x| x.kind);
    let (tok_lo, arena, roots) = (w.corpus.parsed.ast.tok_lo.as_slice(), &ex.arena, &ex.body_root);
    let found = par_blocks_on(own, defs, threads, PICK_BLOCK, |&d| {
        let kd = kind(d);
        let parent = defs_info.get(d as usize).map_or(crate::ast::NONE, |x| x.parent);
        if !matches!(kd, dk::FN | dk::ASSOC_FN | dk::CONST | dk::ASSOC_CONST | dk::STATIC)
            || kind(parent) == dk::FOREIGN_MOD
        {
            return Pick::NoBody;
        }
        let node = defs_info[d as usize].node;
        let Some(&fnode) = fn_by_tok.get(&tok_lo[node as usize]) else { return Pick::NoNode };
        if matches!(arena.kind(fnode as usize), k::REUSE | k::REUSE_ITEM) {
            return Pick::Deleg;
        }
        let want_kind = if matches!(kd, dk::CONST | dk::ASSOC_CONST | dk::STATIC) { k::CONST_INIT } else { k::FN_BODY };
        match arena.children(fnode as usize).find(|&c| arena.kind(c) == want_kind) {
            Some(leaf) => Pick::Leaf(fnode, leaf as u32, roots.contains_key(&(leaf as u32))),
            None => Pick::NoBody,
        }
    });
    let mut picked: Vec<(u32, u32, u32)> = Vec::with_capacity(defs.len());
    let mut deleg = vec![];
    // The leaves the front did not parse, in pick order: what staging copies and parses (it skips the others).
    let mut leaves: Vec<u32> = vec![];
    for (&d, f) in defs.iter().zip(found.into_iter().flatten()) {
        match f {
            Pick::NoBody => out.no_body += 1,
            Pick::NoNode => out.fails.push((d, why::NO_NODE)),
            Pick::Deleg => deleg.push(d),
            Pick::Leaf(fnode, leaf, rooted) => {
                picked.push((d, fnode, leaf));
                if !rooted {
                    leaves.push(leaf);
                }
            }
        }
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
    defs_info: &[DefInfo],
    p: Picks,
    bad: &[bool],
    threads: usize,
) -> Flat {
    let Picks { mut out, picked, deleg, .. } = p;
    let t = Instant::now();
    let span = concorde_cpu::trace::span("prep: flatten (or take)");
    let fresh = |&(d, fnode, leaf): &(u32, u32, u32)| {
        if matches!(defs_info.get(d as usize).map_or(0, |x| x.kind), dk::CONST | dk::ASSOC_CONST | dk::STATIC) {
            flatten::flatten_const(exr, fnode, leaf, d)
        } else {
            flatten::flatten_fn(exr, fnode, leaf, d)
        }
    };
    // The batch's vector, at most one body per pick, faulted in on a thread of its own meanwhile.
    let mut bodies: Vec<Body> = Vec::with_capacity(picked.len());
    let flat: Vec<Vec<Option<Body>>> = std::thread::scope(|s| {
        let spare = SendPtr(bodies.as_mut_ptr().cast::<u8>());
        let bytes = picked.len() * std::mem::size_of::<Body>();
        // Up to four parts: on one thread the faults (22 MB on the std graph) took longer than the take itself on the
        // pool (2.2 ms each under load), and the scope waits for them.
        let parts = threads.clamp(1, 4);
        if parts > 1 && bytes > 0 {
            let page = concorde_cpu::page_size();
            let per = bytes.div_ceil(parts).next_multiple_of(page);
            for part in 0..parts {
                let (lo, hi) = ((part * per).min(bytes), ((part + 1) * per).min(bytes));
                s.spawn(move || {
                    // SAFETY: spare capacity of `bodies`, which nothing else touches until the scope ends; any byte
                    // may stand there.
                    for off in (lo..hi).step_by(page) {
                        unsafe { std::ptr::write_volatile(spare.get().add(off), 0) };
                    }
                });
            }
        }
        let n_blocks = picked.len().div_ceil(TAKE_BLOCK);
        let run_block = |bi: usize| -> Vec<Option<Body>> {
            let sl = &picked[bi * TAKE_BLOCK..((bi + 1) * TAKE_BLOCK).min(picked.len())];
            let (mut taken_n, mut missed_n) = (0usize, 0usize);
            let mut out_blk = Vec::with_capacity(sl.len());
            for pk in sl {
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
                out_blk.push(got);
            }
            if let Some(p) = pre {
                p.record_counts(taken_n, missed_n);
            }
            out_blk
        };
        let n_th = threads.max(1).min(n_blocks.max(1));
        if n_th == 1 {
            (0..n_blocks).map(run_block).collect()
        } else {
            let next = std::sync::atomic::AtomicUsize::new(0);
            let slots: Vec<std::sync::Mutex<Vec<Option<Body>>>> =
                (0..n_blocks).map(|_| Default::default()).collect();
            on_threads(own, n_th, &|| {
                loop {
                    let b = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if b >= n_blocks {
                        break;
                    }
                    *slots[b].lock().unwrap() = run_block(b);
                }
            });
            slots.into_iter().map(|m| m.into_inner().unwrap()).collect()
        }
    });
    drop(span);
    let span = concorde_cpu::trace::span("prep: collect flat bodies");
    // Which picks keep their body and where it goes (no body moves here), then one move of each into the batch.
    let mut flat_leaves = vec![];
    let mut dst: Vec<Vec<u32>> = Vec::with_capacity(flat.len());
    for (bi, blk) in flat.iter().enumerate() {
        let mut to = Vec::with_capacity(blk.len());
        for (j, b) in blk.iter().enumerate() {
            let i = bi * TAKE_BLOCK + j;
            let d = picked[i].0;
            let mut at = crate::ast::NONE;
            if !exr.body_root.contains_key(&picked[i].2) {
                out.fails.push((d, why::NOT_PARSED));
            } else if bad[i] {
                out.fails.push((d, why::PARSE_ERROR));
            } else if b.is_some() {
                out.parsed += 1;
                at = flat_leaves.len() as u32;
                flat_leaves.push(picked[i].2);
            } else {
                out.parsed += 1;
                out.fails.push((d, why::FLATTEN));
            }
            to.push(at);
        }
        dst.push(to);
    }
    move_kept(own, flat, &dst, &mut bodies, flat_leaves.len(), threads);
    out.bodies = bodies;
    let leaf_of: Vec<u32> = flat_leaves;
    drop(span);
    out.ms.push(("attribute diagnostics, flatten [cpu, threads]", ms(t)));
    progress(&format!("flatten {:.1} ms", ms(t)));
    Flat { out, leaf_of, deleg, applied: None }
}

/// Picks per unit of work of the take (`prepare_flat`): a take is a lookup and a move, so blocks are larger than
/// `BLOCK`.
const TAKE_BLOCK: usize = 512;

/// Defs per block of the pick (`prepare_flat`).
const PICK_BLOCK: usize = 2048;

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

/// Moves the bodies of `flat` whose `dst` is not `NONE` to that index of `out`, which is empty with room for `n`
/// (the `dst` indices are `0..n`, each once), on up to `threads` threads; `out` holds `n` bodies after.
fn move_kept(
    own: bool,
    mut flat: Vec<Vec<Option<Body>>>,
    dst: &[Vec<u32>],
    out: &mut Vec<Body>,
    n: usize,
    threads: usize,
) {
    assert!(out.is_empty() && out.capacity() >= n);
    let base = SendPtr(out.as_mut_ptr());
    let n_blocks = flat.len();
    let blocks = std::sync::Mutex::new(flat.iter_mut().zip(dst));
    let work = || {
        loop {
            let Some((blk, to)) = blocks.lock().unwrap().next() else { break };
            for (b, &at) in blk.iter_mut().zip(to) {
                if at != crate::ast::NONE {
                    let body = b.take().expect("a kept pick has its body");
                    // SAFETY: `at < n <= capacity`, and every index is written exactly once (the caller's `dst`).
                    unsafe { base.get().add(at as usize).write(body) };
                }
            }
        }
    };
    if threads.max(1).min(n_blocks) > 1 {
        on_threads(own, threads, &work);
    } else {
        work();
    }
    // SAFETY: all `n` slots were written above (a panic in a worker propagates before this point).
    unsafe { out.set_len(n) };
}

/// The `use`s in blocks of every body, from its records (`Tables::add_block_uses`), made on a thread of its own while
/// this one runs `f`. The thread only reads `dump`'s arrays (`Ro`).
pub fn block_uses_beside<R>(br: &BodyRes, dump: &Dump<'_>, f: impl FnOnce() -> R) -> (super::BlockUses, R) {
    let (dr, b) = (super::Ro(dump), super::Ro(br));
    std::thread::scope(|s| {
        let h = s.spawn(move || {
            let (dump, br) = (dr, b);
            let _sp = concorde_cpu::trace::span("tables: block uses from the body records (beside)");
            super::facts_build::block_uses(Some(br.0), dump.0)
        });
        let r = f();
        (h.join().expect("block uses thread"), r)
    })
}
