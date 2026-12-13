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
    /// The splice's room: an upper bound of the arena it makes.
    pub est: usize,
}

impl Tail {
    /// Buffers for the expander's arena and tokens as they are now (the second world of a shared build).
    pub(crate) fn fresh(ctx: &MetalContext, ex: &Expander) -> Result<Tail, String> {
        let n = ex.arena.len();
        Ok(Tail {
            cols: splice::Cols::alloc(ctx, n)?,
            tb: upload::TokBufs::alloc(ctx, ex)?,
            reserve: Some(concorde_ty::Reserve::new(ctx, n)?),
            warm: None,
            est: n,
        })
    }
}

/// The buffers of the whole world of a shared build (`run_shared`), made while the host's back end runs: the splice's
/// columns, the token buffers and the type stage's tables, allocated for the host's world's size and a margin (the
/// program's crates and its proc macros' outputs come on top; a world that outgrows them allocates again, as
/// `Tail::fresh` does), their pages faulted in on threads of their own, and made resident once the context is back.
/// Made after the host's world instead (`Tail::fresh`, `CONCORDE_PM_NEXT_TAIL=0`), the splice faulted the columns in
/// and the type stage's first command buffer waited for the driver to make its tables resident (about 4-7 ms each).
pub(crate) struct NextTail(Option<std::thread::JoinHandle<Result<SendTail, String>>>);

/// The parts of a `Tail` on their way from the thread that made them.
struct SendTail(splice::Cols, upload::TokBufs, concorde_ty::Reserve, usize);

// SAFETY: Metal buffers (atomic reference counts, usable from any thread), moved whole; the context they were allocated
// with stays on the thread that made them.
unsafe impl Send for SendTail {}

impl NextTail {
    /// Nodes, tokens and source bytes to make room for after the host's world `ex`: an eighth more.
    pub(crate) fn size_after(ex: &Expander) -> (usize, usize, usize) {
        let more = |n: usize| n + n / 8 + (1 << 16);
        (more(ex.arena.len()), more(ex.toks.len()), more(ex.src.base.len() + ex.src.ext.len()))
    }

    /// Starts making the buffers for `size` (`size_after`).
    pub(crate) fn start(size: (usize, usize, usize)) -> NextTail {
        if std::env::var_os("CONCORDE_PM_NEXT_TAIL").is_some_and(|v| v == "0") {
            return NextTail(None);
        }
        let (n, nt, ns) = size;
        NextTail(Some(std::thread::spawn(move || {
            let _span = trace::span("front: the whole world's buffers (beside the host's back end)");
            // A context of this thread's own (the device's, from the boot) to allocate with.
            let ctx = MetalContext::empty()?;
            let cols = splice::Cols::alloc(&ctx, n)?.prefault_async(n);
            let tb = upload::TokBufs::alloc_cap(&ctx, nt, ns)?.prefault_async(nt, ns);
            let reserve = concorde_ty::Reserve::new(&ctx, n)?;
            let t = SendTail(cols.join(), tb.join(), reserve, n);
            std::mem::forget(ctx);
            Ok(t)
        })))
    }

    /// The buffers (their residency started on `ctx`), or `None` (`Tail::fresh` then).
    pub(crate) fn finish(self, ctx: &MetalContext) -> Option<Tail> {
        let SendTail(cols, tb, reserve, est) = self.0?.join().ok()?.ok()?;
        let (tw, tbytes) = tb.columns();
        let words: Vec<&GpuBuffer<u32>> = cols.columns().into_iter().chain(tw).collect();
        let warm = upload::make_resident(ctx, &words, &tbytes, &[]).ok()?;
        let warm_tables = upload::make_resident(ctx, &[], &[], reserve.buffers()).ok()?;
        drop(words);
        Some(Tail { cols, tb, reserve: Some(reserve), warm: Some((warm, warm_tables)), est })
    }
}

/// What the expansion made, for `Front`.
pub(crate) struct Made {
    pub rounds: usize,
    pub body_stats: Option<concorde_expand::driver::BodyStats>,
    pub header_types: concorde_expand::driver::BodyStats,
}

/// Expander ids of the libraries `libs` (indices in `Options::libs`) that were loaded.
pub(crate) fn ex_ids(map: &CrateMap, n_std: usize, libs: &[usize]) -> Vec<u16> {
    libs.iter().filter_map(|&i| map.to_ex.get(n_std + i).filter(|&&c| c != u32::MAX).map(|&c| c as u16)).collect()
}

/// The rest of the front once the crates `..limit` (all with `None`) are expanded: the splice of those crates, the
/// inputs of the GPU stages, resolve, the header pass (or every body's paths) and collect, with `side` over the
/// expander beside them.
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
    made: Made,
    crates: (Option<usize>, Option<u16>),
    side: &S,
) -> Result<(Front, R), String> {
    // The crates spliced (`..limit`, all with `None`), and the first crate whose bodies get their paths (all with `None`).
    let (limit, own) = crates;
    let Tail { cols, tb, reserve, warm, est } = tail;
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
    // The resolver's limit-sized tables, for an upper bound of the spliced arena (the splice's columns' room), made
    // resident while the CPU splices (the GPU is idle then): otherwise the resolver's first command buffer waits for
    // them. `CONCORDE_FRONT_RESOLVE_RESERVE=0` leaves them to the resolver.
    let resolve_reserve = if std::env::var_os("CONCORDE_FRONT_RESOLVE_RESERVE").is_none_or(|v| v != "0") {
        let r = concorde_resolve::reserve::Reserve::new(&ctx, est.max(ex.arena.len()), ex.crates.len() + 1)?;
        let warm = upload::make_resident(&ctx, &[], &[], r.buffers())?;
        Some((r, warm))
    } else {
        None
    };
    let mut tb = tb.fit(&ctx, &ex)?;
    let tasks = tb.tasks(&ex);
    let mut cols = cols;
    if cols.cap() < ex.arena.len() {
        cols = splice::Cols::alloc(&ctx, ex.arena.len())?;
    }
    tm.stage = ms(t);
    drop(span);
    let seq = std::env::var_os("CONCORDE_FRONT_SEQ").is_some();
    let (early, tasks) = if seq { (tasks, vec![]) } else { (vec![], tasks) };
    let (merged, cols) = upload::overlapped(tasks, || {
        let t = Instant::now();
        let _span = trace::span("front: splice");
        let r = splice::splice(&ex, &ld, &map, cols, limit);
        tm.splice = ms(t);
        r
    })?;
    let cfg_attr = merged.cfg_attr;
    let tw = Instant::now();
    upload::par(early);
    tm.overlap_wait = ms(tw) + ms(t) - tm.stage - tm.splice;
    let t = Instant::now();
    let span = trace::span("front: stage inputs");
    let staged = inputs::stage(&ctx, &ex, &nm, &merged, cols, tb)?;
    let resolve_reserve = match resolve_reserve {
        Some((r, warm)) => {
            warm.wait()?;
            Some(r)
        }
        None => None,
    };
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

    if std::env::var_os("CONCORDE_FRONT_CPU_RESOLVE").is_some() {
        // Measurement only: the single-threaded CPU twin on the same input, before the GPU run.
        let t = Instant::now();
        let c = concorde_resolve::cpu::resolve_cpu(&staged.resolve_input(), true);
        eprintln!("[front] CPU twin of resolve: {:.1} ms wall, {:?}", ms(t), c.times);
    }
    // Every body's paths, and the records of type paths merged into the header path table, so the headers of items
    // declared inside bodies resolve in collect. With `Options::defer_body_paths` the caller makes them after collect
    // (`World::body_paths`), and the front runs only the header pass here: the records of the type paths and trait
    // bounds outside item-free body subtrees (all collect reads of the bodies), merged; resolve, the header pass and
    // collect then run as one chain of command buffers (`chain.rs`). Without the deferral the header pass would only
    // add its own time, so the full pass runs here, before collect. `CONCORDE_FRONT_BODY_PATHS=0` leaves both out (the
    // first runs of a changed body kernel on small inputs).
    let body_on = opts.bodies && std::env::var_os("CONCORDE_FRONT_BODY_PATHS").is_none_or(|v| v != "0");
    let body_paths_deferred = body_on && opts.defer_body_paths;
    let twice = std::env::var_os("CONCORDE_FRONT_TWICE").is_some();
    let (mut chained, mut body_paths_pending) = (None, None);
    let resolved = if body_paths_deferred && !twice && crate::chain::enabled() {
        let reserves = (resolve_reserve, reserve.take().unwrap());
        let c = crate::chain::resolve_and_collect(&ctx, &staged, &merged, path_leaves.as_deref(), reserves, &mut tm)?;
        chained = Some(c.lowered);
        body_paths_pending = c.bodies;
        c.resolved
    } else {
        let t = Instant::now();
        let span = trace::span("front: resolve");
        let r = concorde_resolve::resolve_headers(&ctx, &staged.resolve_input())?;
        drop(span);
        tm.resolve = ms(t);
        r
    };
    if std::env::var_os("CONCORDE_FRONT_TRACE").is_some() {
        use concorde_resolve::consts::{slot, st};
        let (r, sa) = (&resolved, resolved.status.as_slice());
        eprintln!(
            "[front] {:.1} ms; nodes {}, defs {}, imports {}, paths {}, unresolved {}, ambiguous {}, duplicates {}, overflow {}",
            tm.resolve,
            merged.n,
            r.n(slot::DEFS),
            r.n(slot::IMPORTS),
            r.n(slot::PATHS),
            sa[st::UNRESOLVED],
            sa[st::AMBIGUOUS],
            sa[st::DUPLICATES],
            sa[st::OVERFLOW]
        );
        // `CONCORDE_FRONT_TRACE=imports`: the imports (not globs) that found nothing in any namespace.
        if std::env::var_os("CONCORDE_FRONT_TRACE").is_some_and(|v| v == "imports") {
            use concorde_resolve::consts::{ABSENT, imp};
            let none = |i: &concorde_resolve::output::Import| i.res.iter().all(|&x| x == 0 || x == ABSENT);
            for i in r.imports().iter().filter(|i| i.flags & imp::GLOB == 0 && none(i)) {
                let segs: Vec<String> =
                    i.segs.iter().map(|&s| String::from_utf8_lossy(ex.syms.text(&ex.src, s)).into_owned()).collect();
                eprintln!("[front] unresolved import {} in crate {}: {}", i.index, i.krate, segs.join("::"));
            }
        }
    }

    let mut body_paths = None;
    if chained.is_some() {
        // Done in the chain.
    } else if body_paths_deferred {
        let t = Instant::now();
        let _span = trace::span("front: header paths");
        let arena = staged.arena();
        let hyg = staged.resolve_input().hygiene;
        resolved.resolve_body_heads(&ctx, &arena, hyg, &staged.node_flags, &merged.body_leaves)?;
        tm.head_resolve = ms(t);
    } else if body_on {
        let t = Instant::now();
        let _span = trace::span("front: body paths");
        let arena = staged.arena();
        let br = resolved.resolve_bodies(&ctx, &arena, staged.resolve_input().hygiene, &merged.body_leaves, true)?;
        tm.body_resolve = ms(t);
        body_paths = Some(br);
    }

    let lowered = match chained {
        Some(l) => l,
        None => {
            if twice {
                let t = Instant::now();
                let l = concorde_ty::lower_headers(&ctx, &staged.ty_input(&resolved))?;
                eprintln!("[front] first collect {:.1} ms: {:?}", ms(t), l.stats);
            }
            let t = Instant::now();
            let _span = trace::span("front: collect");
            let l = concorde_ty::lower_headers_reserved(&ctx, &staged.ty_input(&resolved), reserve.take().unwrap())?;
            tm.collect = ms(t);
            l
        }
    };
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
        rounds: made.rounds,
        body_stats: made.body_stats,
        header_types: made.header_types,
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

impl WorldRest {
    /// Frees the world, its parts at once on threads of their own (the staged corpus, the resolver's tables and the
    /// type stage's tables are mostly Metal buffers, whose release is the kernel's work; the expander and the loader
    /// are heap), and returns when all are freed: 4.6-6.6 ms instead of 7.6-10.5 ms one after the other (std hello,
    /// beside code generation and the other freeing threads, load 15; docs/SPEED.md, "Exit").
    pub fn free(self) {
        /// A part on its way to the thread that frees it.
        struct Part<T>(T);
        // SAFETY: the world is held only to be freed (`World::into_parts`): each part is dropped by one thread and
        // touched by no other, and Metal objects may be released on any thread.
        unsafe impl<T> Send for Part<T> {}
        let (corpus, resolved, lowered, ex, ld, bodies, merged_old, deferred) = *self.0;
        let parts = (Part(corpus), Part(resolved), Part(lowered), Part(ex), Part(ld));
        let rest = (bodies, merged_old, deferred);
        std::thread::scope(|s| {
            let (a, b, c, d, e) = parts;
            s.spawn(move || drop(a));
            s.spawn(move || drop(b));
            s.spawn(move || drop(c));
            s.spawn(move || drop(d));
            s.spawn(move || drop(e));
            drop(rest);
        });
    }

    /// The expander and the loader's output, which the front of a shared build goes on with (`run_shared`); the rest
    /// is freed on a thread of its own.
    pub fn into_front(self) -> (Expander, Loaded) {
        /// The rest on its way to the thread that frees it.
        struct Part<T>(T);
        // SAFETY: as in `free`: each part is dropped by one thread and touched by no other.
        unsafe impl<T> Send for Part<T> {}
        let (corpus, resolved, lowered, ex, ld, bodies, merged_old, deferred) = *self.0;
        let rest = Part((corpus, resolved, lowered, bodies, merged_old, deferred));
        std::thread::spawn(move || {
            let rest = rest;
            drop(rest);
        });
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
    /// Drops everything but the Metal context, which is returned (it outlives every buffer made on it). The caller
    /// may do this on a thread of its own once nothing reads the world any more: the expander's columns, the staged
    /// corpus and the resolver's and the type stage's tables are about 1 GB, which the kernel's teardown at exit would
    /// otherwise walk.
    pub fn into_ctx(self) -> MetalContext {
        let World { ctx, .. } = self;
        ctx
    }

    /// The Metal context, and the rest of the world to free (`into_ctx`'s split, for a caller that still uses the
    /// context while another thread frees the rest).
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
