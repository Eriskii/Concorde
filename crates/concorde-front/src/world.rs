//! The world the front makes from the expanded crates (`world_of`: the splice, the inputs of the GPU stages,
//! resolve, the header pass, collect), and the `World` the caller gets from it (`Front::into_world`).

use crate::adapt::CrateMap;
use crate::inputs;
use crate::run::{Front, Options, Timings, ms};
use crate::splice;
use crate::upload;
use concorde_cpu::trace;
use concorde_expand::driver::Expander;
use concorde_gpu::{GpuBuffer, MetalContext};
use concorde_load::Loaded;
use concorde_resolve::Resolved;
use concorde_ty::Lowered;
use std::time::Instant;

/// The crates of a world shared by a program and its macro host (`run_shared`), by their index in `Options::libs`.
/// The libraries are ordered so that the host's crates come first: the host's own libraries, its proc-macro crates
/// (`Options::pm_host_crates`) and its root, then the program's libraries and the stub crates; the user crate is the
/// program's. The host's world is every crate up to and including its root.
#[derive(Clone, Debug)]
pub struct ShareOpts {
    pub host_root: usize,
    /// Per stub crate: its library index and the position of the proc-macro crate it stands for in `pm_host_crates`.
    pub stubs: Vec<(usize, usize)>,
    /// The program's world needs the paths and flat bodies of its own crates' bodies only (its check takes the host's
    /// typed bodies of the others): `World::body_paths` and the side job's second argument say so.
    pub own_bodies_only: bool,
}

/// What a shared world's host build gives back to the front (`run_shared`): the Metal context, the loader's output and
/// the expander, which the program's crates go on with.
pub type HostBack = (MetalContext, Loaded, Expander);

/// The buffers the splice and the GPU stages of a world take: the splice's columns, the token buffers, the type
/// stage's tables (made early and made resident during the expansion, for the first world) and the batches that make
/// them resident.
pub(crate) struct Tail {
    pub cols: splice::Cols,
    pub tb: upload::TokBufs,
    pub reserve: Option<concorde_ty::Reserve>,
    pub warm: Option<(concorde_gpu::PendingBatch, concorde_gpu::PendingBatch)>,
}

/// Upper bound on spliced column capacity for `ex`: includes headroom for synthesized `mod_root` `ITEM_LIST` nodes
/// and glob fn-delegation nodes so `splice` never fails when macro-heavy graphs exceed the initial estimate.
fn splice_need(ex: &Expander) -> usize {
    ex.arena.len() + ex.mod_root.len() + (ex.arena.len() / 16).max(4096)
}

impl Tail {
    /// Buffers for the expander's arena and tokens as they are now (the second world of a shared build).
    pub(crate) fn fresh(ctx: &MetalContext, ex: &Expander) -> Result<Tail, String> {
        let n = splice_need(ex);
        Ok(Tail {
            cols: splice::Cols::alloc(ctx, n)?,
            tb: upload::TokBufs::alloc(ctx, ex)?,
            reserve: Some(concorde_ty::Reserve::new(ctx, n)?),
            warm: None,
        })
    }
}

/// The buffers of the whole world of a shared build (`run_shared`), made while the host's back end runs: the splice's
/// columns, the token buffers and the type stage's tables, allocated for the host's world's size and a margin (the
/// program's crates and its proc macros' outputs come on top; a world that outgrows them allocates again, as
/// `Tail::fresh` does), their pages faulted in on threads of their own, and made resident once the context is back.
/// Made after the host's world instead (`Tail::fresh`), the splice faults the columns in and the type stage's first
/// command buffer waits for the driver to make its tables resident (about 4-7 ms each).
pub(crate) struct NextTail(std::thread::JoinHandle<Result<SendTail, String>>);

/// The parts of a `Tail` on their way from the thread that made them.
struct SendTail(splice::Cols, upload::TokBufs, concorde_ty::Reserve);

// SAFETY: Metal buffers (atomic reference counts, usable from any thread), moved whole; the context they were allocated
// with stays on the thread that made them.
unsafe impl Send for SendTail {}

impl NextTail {
    /// `(cap, touch)` for nodes, tokens, and source bytes after the host's world `ex`: generous virtual capacity
    /// covering proc-macro expansion outputs and `pm_dependent_crates` bodies so `world_of` never discards and
    /// cold-reallocates pre-faulted resident buffers, while only prefaulting `touch` pages.
    pub(crate) fn size_after(ex: &Expander, ld: &Loaded) -> ((usize, usize, usize, usize), (usize, usize, usize)) {
        let n_now = ex.arena.len();
        let nt_now = ex.toks.len();
        let ns_now = ex.src.base.len() + ex.src.ext.len();
        let n_cap = (n_now * 2 + (1 << 17)).max(ld.n_nodes * 6 + (1 << 17));
        let nt_cap = (nt_now * 2 + (1 << 17)).max(ld.n_tokens * 5 + (1 << 17));
        let ns_cap = (ns_now * 2 + (8 << 20)).max(ld.src_len * 4 + (8 << 20));
        let res_cap = (n_now + n_now / 2 + (1 << 16)).max(ld.n_nodes * 4 + (1 << 16));
        let n_touch = (n_now + n_now / 2 + (1 << 16)).max(ld.n_nodes * 3 + (1 << 16)).min(n_cap);
        let nt_touch = (nt_now + nt_now / 2 + (1 << 16)).max(ld.n_tokens * 2 + (1 << 16)).min(nt_cap);
        let ns_touch = (ns_now + ns_now / 2 + (2 << 20)).max(ld.src_len * 3 / 2 + (2 << 20)).min(ns_cap);
        ((n_cap, nt_cap, ns_cap, res_cap), (n_touch, nt_touch, ns_touch))
    }

    /// Starts making the buffers for `(cap, touch)` (`size_after`).
    pub(crate) fn start(size: ((usize, usize, usize, usize), (usize, usize, usize))) -> NextTail {
        let ((n_cap, nt_cap, ns_cap, res_cap), (n_touch, nt_touch, ns_touch)) = size;
        NextTail(std::thread::spawn(move || {
            let _span = trace::span("front: the whole world's buffers (beside the host's back end)");
            // A context of this thread's own (the device's, from the boot) to allocate with.
            let ctx = MetalContext::empty()?;
            let cols = splice::Cols::alloc(&ctx, n_cap)?.prefault_async(n_touch);
            let tb = upload::TokBufs::alloc_cap(&ctx, nt_cap, ns_cap)?.prefault_async(nt_touch, ns_touch);
            let reserve = concorde_ty::Reserve::new(&ctx, res_cap)?;
            let t = SendTail(cols.join(), tb.join(), reserve);
            Ok(t)
        }))
    }

    /// The buffers (their residency started on `ctx`), or `None` (`Tail::fresh` then).
    pub(crate) fn finish(self, ctx: &MetalContext) -> Option<Tail> {
        let SendTail(cols, tb, reserve) = self.0.join().ok()?.ok()?;
        let (tw, tbytes) = tb.columns();
        let words: Vec<&GpuBuffer<u32>> = cols.columns().into_iter().chain(tw).collect();
        let warm = upload::make_resident(ctx, &words, &tbytes, &[]).ok()?;
        let warm_tables = upload::make_resident(ctx, &[], &[], reserve.buffers()).ok()?;
        drop(words);
        Some(Tail { cols, tb, reserve: Some(reserve), warm: Some((warm, warm_tables)) })
    }
}

/// The rest of the front once the crates `..limit` (all with `None`) are expanded: the splice of those crates, the
/// inputs of the GPU stages, resolve, the header pass (or every body's paths) and collect, with `side` over the
/// expander beside them. `rounds`: the item rounds the expansion took.
#[allow(clippy::too_many_arguments)]
pub(crate) fn world_of<R: Send, S: Fn(&Expander, Option<u16>) -> R + Sync>(
    opts: &Options,
    t0: Instant,
    ctx: MetalContext,
    ld: Loaded,
    map: CrateMap,
    mut ex: Expander,
    mut tm: Timings,
    tail: Tail,
    rounds: usize,
    crates: (Option<usize>, Option<u16>),
    awake: Option<concorde_gpu::awake::Awake>,
    side: &S,
) -> Result<(Front, R), String> {
    // The crates spliced (`..limit`, all with `None`), and the first crate whose bodies get their paths (all with `None`).
    let (limit, own) = crates;
    let Tail { cols, tb, reserve, warm } = tail;
    let mut reserve = reserve;
    let unresolved_calls = ex.pending_calls();
    // The token columns and the sources are final: copy them into Metal buffers on worker threads while this thread
    // splices.
    let t = Instant::now();
    let span = trace::span("front: names, upload prep");
    let nm = inputs::intern_names(&mut ex);
    if let Some((warm, warm_tables)) = warm {
        warm.wait()?;
        warm_tables.wait()?;
    }
    // The resolver's limit-sized tables, for a tight upper bound of the spliced arena (`need`, not the oversized
    // pre-allocation `est`), made resident while the CPU splices (the GPU is idle then): otherwise the resolver's
    // first command buffer waits for them. Skipped when `CONCORDE_DEFER_GPU_LOCK=1` is set so the GPU lock isn't
    // acquired until `resolve`.
    let defer_gpu_lock = std::env::var_os("CONCORDE_DEFER_GPU_LOCK").is_some_and(|v| v == "1");
    let need = splice_need(&ex);
    let n_crates_res = limit.unwrap_or(ex.crates.len()).min(ex.crates.len()) + 1;
    let (resolve_reserve, resolve_warm) = if defer_gpu_lock {
        // Without residency overlap, let `resolve_headers_begin_reserved` allocate tight `merged.n`-sized tables once.
        (None, None)
    } else {
        let rr = concorde_resolve::reserve::Reserve::new(&ctx, need, n_crates_res)?;
        let rw = upload::make_resident(&ctx, &[], &[], rr.buffers())?;
        (Some(rr), Some(rw))
    };
    let mut tb = tb.fit(&ctx, &ex)?;
    let tasks = tb.tasks(&ex);
    let mut cols = cols;
    if cols.cap() < need {
        cols = splice::Cols::alloc(&ctx, need)?;
    }
    tm.stage = ms(t);
    drop(span);
    let (mut merged, cols) = upload::overlapped(tasks, || {
        let t = Instant::now();
        let _span = trace::span("front: splice");
        let r = splice::splice(&ex, &ld, &map, cols, limit);
        tm.splice = ms(t);
        r
    })?;
    let cfg_attr = merged.cfg_attr;
    tm.overlap_wait = ms(t) - tm.stage - tm.splice;
    let t = Instant::now();
    let span = trace::span("front: stage inputs");
    let staged = inputs::stage(&ctx, &ex, &nm, &merged, cols, tb)?;
    if let Some(rw) = resolve_warm {
        rw.wait()?;
    }
    drop(span);
    // From here on the expander is only read until it moves into `Front`, after the side job is joined; resolve, body
    // paths and collect mostly wait for the GPU meanwhile. (Started before the splice, the job slowed the splice down
    // from about 11 to 17-21 ms: both allocate and fault in memory.)
    let side = crate::side::Side::start(&ex, move |e: &Expander| side(e, own));
    // The bodies whose paths are made (`World::body_paths`): with `own`, those of its crates on (the last ones).
    let path_leaves: Option<Vec<u32>> = own.and_then(|c| merged.range.get(c as usize)).map(|r| {
        let lo = r.0;
        merged.body_leaves.iter().copied().filter(|&l| l >= lo).collect()
    });
    tm.stage += ms(t);

    // Every body's paths, and the records of type paths merged into the header path table, so the headers of items
    // declared inside bodies resolve in collect. With `Options::defer_body_paths` the caller makes them after collect
    // (`World::body_paths`), and the front runs only the header pass here: the records of the type paths and trait
    // bounds outside item-free body subtrees (all collect reads of the bodies), merged; resolve, the header pass and
    // collect then run as one chain of command buffers (`chain.rs`). Without the deferral the header pass would only
    // add its own time, so the full pass runs here, before collect. `CONCORDE_FRONT_BODY_PATHS=0` leaves both out (the
    // first runs of a changed body kernel on small inputs, GPU safety rule 0).
    let body_on = opts.bodies && std::env::var_os("CONCORDE_FRONT_BODY_PATHS").is_none_or(|v| v != "0");
    let body_paths_deferred = body_on && opts.defer_body_paths;
    let (resolved, lowered, body_paths, body_paths_pending) = if body_paths_deferred {
        let reserves = (resolve_reserve, reserve.take().unwrap());
        let c =
            crate::chain::resolve_and_collect(&ctx, &staged, &merged, path_leaves.as_deref(), reserves, awake, &mut tm)?;
        trace_resolve(&ex, &merged, &c.resolved, tm.resolve);
        (c.resolved, c.lowered, None, c.bodies)
    } else {
        drop(resolve_reserve);
        let t = Instant::now();
        let span = trace::span("front: resolve");
        let resolved = concorde_resolve::resolve_headers(&ctx, &staged.resolve_input())?;
        drop(span);
        tm.resolve = ms(t);
        trace_resolve(&ex, &merged, &resolved, tm.resolve);
        let mut body_paths = None;
        if body_on {
            let t = Instant::now();
            let _span = trace::span("front: body paths");
            let arena = staged.arena();
            let hyg = staged.resolve_input().hygiene;
            body_paths = Some(resolved.resolve_bodies(&ctx, &arena, hyg, &merged.body_leaves, true)?);
            tm.body_resolve = ms(t);
        }
        let t = Instant::now();
        let _span = trace::span("front: collect");
        let lowered = concorde_ty::lower_headers_reserved(&ctx, &staged.ty_input(&resolved), reserve.take().unwrap())?;
        tm.collect = ms(t);
        drop(awake);
        (resolved, lowered, body_paths, None)
    };
    // Under burst-locked `CONCORDE_DEFER_GPU_LOCK=1` (concurrent Cargo `build.rs` processes), release the cross-process
    // GPU lock the instant `resolve + collect` retires (when no GPU `body_paths_pending` flight remains) instead of
    // holding it across `side.join()`, `bg_drop.join()`, `duplicate_defs()`, and `Front::into_world()`.
    if defer_gpu_lock && body_paths_pending.as_ref().is_none_or(|b| b.ready_ref().is_some()) {
        concorde_gpu::release_lock_when_idle();
    }
    let w = Instant::now();
    let side = {
        let _span = trace::span("front: wait for the side job");
        match side.join() {
            Ok(s) => s,
            Err(e) => {
                if let Some(b) = body_paths_pending {
                    b.abandon();
                }
                return Err(e);
            }
        }
    };
    tm.side_wait = ms(w);
    // Join splice/expander background drop and prefault threads now (they ran during the 25+ ms resolve/collect/side
    // window, so joining costs ~0 ms and guarantees zero detached threads survive past `front`).
    merged.bg_drop.join();
    ex.join_bg_drops();
    if let Err(e) = crate::errors::duplicate_defs(&ex, &map, &staged, &resolved) {
        if let Some(b) = body_paths_pending {
            b.abandon();
        }
        return Err(e);
    }
    tm.total = ms(t0);
    let diags = ex.diags.clone();
    let front = Front {
        ctx,
        ld,
        map,
        ex,
        merged,
        staged,
        resolved,
        lowered,
        cfg_attr,
        rounds,
        body_paths,
        body_paths_deferred,
        body_paths_pending,
        path_leaves,
        unresolved_calls,
        diags,
        timings: tm,
    };
    Ok((front, side))
}

/// `CONCORDE_FRONT_TRACE`: the resolver's counts; with `imports`, the imports (not globs) that found nothing in any
/// namespace.
fn trace_resolve(ex: &Expander, merged: &splice::Merged, r: &Resolved, resolve_ms: f64) {
    use concorde_resolve::consts::{ABSENT, imp, slot, st};
    if !trace::front("") {
        return;
    }
    let sa = r.status.as_slice();
    eprintln!(
        "[front] resolve {resolve_ms:.1} ms; nodes {}, defs {}, imports {}, paths {}, unresolved {}, ambiguous {}, \
         duplicates {}, overflow {}",
        merged.n,
        r.n(slot::DEFS),
        r.n(slot::IMPORTS),
        r.n(slot::PATHS),
        sa[st::UNRESOLVED],
        sa[st::AMBIGUOUS],
        sa[st::DUPLICATES],
        sa[st::OVERFLOW]
    );
    if trace::front("imports") {
        let none = |i: &concorde_resolve::output::Import| i.res.iter().all(|&x| x == 0 || x == ABSENT);
        for i in r.imports().iter().filter(|i| i.flags & imp::GLOB == 0 && none(i)) {
            let segs: Vec<String> =
                i.segs.iter().map(|&s| String::from_utf8_lossy(ex.syms.text(&ex.src, s)).into_owned()).collect();
            eprintln!("[front] unresolved import {} in crate {}: {}", i.index, i.krate, segs.join("::"));
        }
    }
}

/// The world but its Metal context (`World::into_parts`): held to be freed, or (the host's world of a shared build,
/// `run_shared`) to give the expander and the loader's output back to the front.
pub struct WorldRest(Box<RestParts>);

type RestParts = (
    concorde_resolve::harness::Corpus,
    Resolved,
    Lowered,
    Expander,
    Loaded,
    Option<concorde_resolve::bodies::BodyRes>,
    Vec<u32>,
    Option<(Vec<u32>, crate::compat::HygieneCols)>,
);

/// A part of a `WorldRest` on its way to the thread that frees it.
struct Part<T>(T);

// SAFETY: the world is held only to be freed (`World::into_parts`): each part is dropped by one thread and touched by
// no other, and Metal objects may be released on any thread.
unsafe impl<T> Send for Part<T> {}

impl WorldRest {
    /// Frees the world, its parts at once on threads of their own (the staged corpus, the resolver's tables and the
    /// type stage's tables are mostly Metal buffers, whose release is the kernel's work; the expander and the loader
    /// are heap), and returns when all are freed: 4.6-6.6 ms instead of 7.6-10.5 ms one after the other (std hello,
    /// beside code generation and the other freeing threads, load 15; docs/SPEED.md, "Exit").
    pub fn free(self) {
        let (corpus, resolved, lowered, ex, ld, bodies, merged_old, deferred) = *self.0;
        let (a, b, c, d, e) = (Part(corpus), Part(resolved), Part(lowered), Part(ex), Part(ld));
        let rest = (bodies, merged_old, deferred);
        let caps = concorde_cpu::Capabilities::global();
        if caps.pinned && caps.cpu_threads <= 2 {
            std::thread::scope(|s| {
                s.spawn(move || drop((a, b, c)));
                drop((d, e, rest));
            });
        } else {
            std::thread::scope(|s| {
                s.spawn(move || drop(a));
                s.spawn(move || drop(b));
                s.spawn(move || drop(c));
                s.spawn(move || drop(d));
                s.spawn(move || drop(e));
                drop(rest);
            });
        }
    }

    /// The expander and the loader's output, which the front of a shared build goes on with (`run_shared`); the rest
    /// is freed on a tracked background thread joined when the program's `front` finishes.
    pub fn into_front(self) -> (Expander, Loaded) {
        let (corpus, resolved, lowered, mut ex, ld, bodies, merged_old, deferred) = *self.0;
        let rest = Part((corpus, resolved, lowered, bodies, merged_old, deferred));
        ex.push_bg_drop(std::thread::spawn(move || drop(rest)));
        (ex, ld)
    }
}

pub struct World {
    pub ctx: MetalContext,
    pub corpus: concorde_resolve::harness::Corpus,
    pub resolved: Resolved,
    pub lowered: Lowered,
    pub ex: Expander,
    pub ld: Loaded,
    pub timings: Timings,
    /// Milliseconds spent moving the buffers into the `Corpus` (`compat`).
    pub compat_ms: f64,
    /// The resolved paths of every body (`Options::bodies`), and the expander node of every arena node
    /// (`Merged::old`), which maps the records' arena nodes back to the expander's.
    pub bodies: Option<concorde_resolve::bodies::BodyRes>,
    pub merged_old: Vec<u32>,
    /// What `body_paths` reads with `Options::defer_body_paths`: the body leaves and the hygiene columns.
    deferred: Option<(Vec<u32>, crate::compat::HygieneCols)>,
    /// Every body's paths started in the front (`Front::body_paths_pending`), taken by `body_paths`.
    pending: std::cell::RefCell<Option<concorde_resolve::chained::BodiesBegun>>,
}

impl Front {
    /// The target platform this front build compiled for.
    pub fn target(&self) -> concorde_load::TargetSpec {
        self.ld.target()
    }

    pub fn into_world(self) -> Result<World, String> {
        let t = Instant::now();
        let (corpus, hyg) = crate::compat::corpus(&self.ctx, &self.ex, &self.ld, self.staged)?;
        let leaves = self.path_leaves.unwrap_or(self.merged.body_leaves);
        let deferred = self.body_paths_deferred.then_some((leaves, hyg));
        Ok(World {
            ctx: self.ctx,
            corpus,
            resolved: self.resolved,
            lowered: self.lowered,
            ex: self.ex,
            ld: self.ld,
            timings: self.timings,
            compat_ms: ms(t),
            bodies: self.body_paths,
            merged_old: self.merged.old,
            deferred,
            pending: std::cell::RefCell::new(self.body_paths_pending),
        })
    }
}

impl World {
    /// The target platform this world was compiled for.
    pub fn target(&self) -> concorde_load::TargetSpec {
        self.ld.target()
    }

    /// The Metal context, and the rest of the world to free, for a caller that still uses the context while another
    /// thread frees the rest: the expander's columns, the staged corpus and the resolver's and the type stage's tables
    /// are about 1 GB, which the kernel's teardown at exit would otherwise walk.
    pub fn into_parts(self) -> (MetalContext, WorldRest) {
        let World { ctx, corpus, resolved, lowered, ex, ld, bodies, merged_old, deferred, .. } = self;
        (ctx, WorldRest(Box::new((corpus, resolved, lowered, ex, ld, bodies, merged_old, deferred))))
    }

    /// With `Options::defer_body_paths`: every body's paths (`Resolved::resolve_bodies`, about 20 ms of GPU time), for
    /// `World::bodies`; `None` otherwise. Call it on the thread that owns the Metal context. It only reads the arena,
    /// the hygiene columns and the resolver's tables (no merge: the header path table keeps its `IN_BODY`
    /// placeholders for the type paths of item-free body subtrees, which collect skipped and nothing after the front
    /// reads), so other threads may read the world meanwhile (`concorde_check::prep::prepare_world_beside`).
    pub fn body_paths(&self) -> Result<Option<concorde_resolve::bodies::BodyRes>, String> {
        let Some((leaves, h)) = &self.deferred else { return Ok(None) };
        let _span = trace::span("front: body paths (deferred)");
        let hyg = concorde_resolve::Hygiene { tok_ctx: &h.tok_ctx, ctx_crate: &h.ctx_crate, n_ctx: h.n_ctx };
        let arena = self.corpus.input().arena;
        if let Some(b) = self.pending.borrow_mut().take() {
            return b.finish(&self.resolved, &arena, Some(hyg), leaves).map(Some);
        }
        self.resolved.resolve_bodies(&self.ctx, &arena, Some(hyg), leaves, false).map(Some)
    }
}
