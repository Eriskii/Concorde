//! Borrow checking of every typed body, std included (docs/BORROWCK.md): the facts of each body (loans, uses, moves,
//! reborrows, two-phase borrows, scope ends) as points in blocks (`build`), loans carried between values by a flow
//! graph and signatures (`sig`), then bitset dataflow (`flow`: liveness, loans in scope, maybe-moved,
//! ever-initialized) and the checks at every point (`check`), with rustc's error codes.

pub mod build;
mod build_call;
mod build_closure;
mod build_ctl;
mod build_expr;
mod build_pat;
mod build_prom;
mod cache;
pub mod check;
pub mod flow;
pub mod ir;
pub mod show;
pub mod sig;
mod sig_adt;
mod sig_out;
mod trivial;
pub mod tyq;

use concorde_check::facts::Facts;
use concorde_check::typed::TypedBody;
use concorde_ty::solve_cpu::World;
use std::sync::Arc;

/// What every body's check reads.
pub struct Cx<'a> {
    pub tys: tyq::Tys<'a>,
    pub f: &'a Facts,
    pub w: &'a World,
    pub ar: sig::Arena<'a>,
    /// `CONCORDE_BORROWCK_SHOW`: print the bodies whose def path contains it, and their points.
    pub show: Option<String>,
    /// `Fn::call`, `FnMut::call_mut`, `FnOnce::call_once`, and `AsyncFn::async_call`, `AsyncFnMut::async_call_mut`,
    /// `AsyncFnOnce::async_call_once` (`idx % 3`: 0 shared borrow, 1 mutable borrow, 2 move).
    pub fn_calls: [u32; 6],
    /// Time the phases (`Stats::build_ns`, `flow_ns`, `check_ns`; a clock read costs about as much as a small body's
    /// whole check).
    pub timing: bool,
}

impl Cx<'_> {
    /// The defs of `Fn*` and `AsyncFn*` call methods (resolved in a single pass via `Facts::lookups_many`).
    pub fn fn_calls(f: &Facts) -> [u32; 6] {
        let d = f.lookups_many(&[
            "core::ops::function::Fn::call",
            "core::ops::function::FnMut::call_mut",
            "core::ops::function::FnOnce::call_once",
            "core::ops::async_function::AsyncFn::async_call",
            "core::ops::async_function::AsyncFnMut::async_call_mut",
            "core::ops::async_function::AsyncFnOnce::async_call_once",
        ]);
        [d[0], d[1], d[2], d[3], d[4], d[5]]
    }

    /// Resolves both [`Self::fn_calls`] and `alloc::boxed::Box` in one single `DefPaths` scan.
    pub fn fn_calls_and_boxed(f: &Facts) -> ([u32; 6], u32) {
        let d = f.lookups_many(&[
            "core::ops::function::Fn::call",
            "core::ops::function::FnMut::call_mut",
            "core::ops::function::FnOnce::call_once",
            "core::ops::async_function::AsyncFn::async_call",
            "core::ops::async_function::AsyncFnMut::async_call_mut",
            "core::ops::async_function::AsyncFnOnce::async_call_once",
            "alloc::boxed::Box",
        ]);
        ([d[0], d[1], d[2], d[3], d[4], d[5]], d[6])
    }
}

/// One error: rustc's code, the body node of its primary span, the message.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Error {
    pub code: u16,
    pub node: u32,
    pub msg: String,
    /// The binding node of the local the error is about (`ir::NONE`: none).
    pub subject: u32,
}

/// The errors of one body.
#[derive(Clone, Debug)]
pub struct BodyErrors {
    pub index: usize,
    pub def: u32,
    pub errors: Vec<Error>,
}

/// Counts over a run (the dataflow's iteration maxima are the GPU kernel's fuel).
#[derive(Clone, Default, Debug)]
pub struct Stats {
    pub bodies: usize,
    pub skipped: usize,
    pub points: usize,
    pub blocks: usize,
    pub loans: usize,
    pub vals: usize,
    pub paths: usize,
    pub max_blocks: usize,
    /// Most round-robin passes any problem took: liveness, loans, moves, inits.
    pub max_passes: [u32; 4],
    /// Bodies whose walk hit a construct it does not follow (their checks are skipped).
    pub gave_up: usize,
    pub build_ns: u64,
    pub flow_ns: u64,
    pub check_ns: u64,
}

impl Stats {
    pub fn add(&mut self, o: &Stats) {
        self.bodies += o.bodies;
        self.skipped += o.skipped;
        self.points += o.points;
        self.blocks += o.blocks;
        self.loans += o.loans;
        self.vals += o.vals;
        self.paths += o.paths;
        self.max_blocks = self.max_blocks.max(o.max_blocks);
        for (a, b) in self.max_passes.iter_mut().zip(o.max_passes) {
            *a = (*a).max(b);
        }
        self.gave_up += o.gave_up;
        self.build_ns += o.build_ns;
        self.flow_ns += o.flow_ns;
        self.check_ns += o.check_ns;
    }
}

/// A worker's reusable state.
#[derive(Default)]
pub struct Scratch {
    pub ir: ir::Ir,
    pub sigs: sig::Sigs,
    pub carry: concorde_ty::solve_cpu::tcx::FxMap<u32, bool>,
    pub copy: concorde_ty::solve_cpu::tcx::FxMap<u32, tyq::Copyness>,
    pub flow: flow::Scratch,
    pub keep: build::Keep,
    /// Shared lock-free per-build type/drop/sig cache (`type_bits`, `def_bits`, 64-stripe `sigs`, `all_drop_adts`,
    /// `unsafe_cell`, `sym_promotable`) reused across all borrowck workers on the same `Tcx` snapshot.
    pub shared: Option<Arc<build::SharedCache>>,
}

fn run_built(
    cx: &Cx<'_>,
    sc: &mut Scratch,
    st: &mut Stats,
    mut errors: Vec<Error>,
) -> Vec<Error> {
    st.blocks += sc.ir.blocks.len();
    st.max_blocks = st.max_blocks.max(sc.ir.blocks.len());
    st.loans += sc.ir.loans.len();
    st.vals += sc.ir.n_vals as usize;
    st.paths += sc.ir.paths.len();
    if cx.timing {
        st.points += sc.ir.blocks.iter().map(|b| b.len()).sum::<usize>();
    }
    let t1 = cx.timing.then(std::time::Instant::now);
    errors.extend(check::run(&sc.ir, &mut sc.flow, st, cx.timing));
    if let Some(b) = t1 {
        st.check_ns += b.elapsed().as_nanos() as u64;
    }
    errors
}

/// Checks body `tb` (including every closure / `async` / `gen` block body inside `tb.closures`).
pub fn check_body(cx: &Cx<'_>, tb: &TypedBody, sc: &mut Scratch, st: &mut Stats) -> Vec<Error> {
    if cx.show.is_none() && build::is_trivial_clean(cx, tb, sc) {
        st.bodies += 1;
        return vec![];
    }
    let show_match = cx.show.as_deref().is_some_and(|p| cx.f.paths.get(tb.def as usize).is_some_and(|x| x.contains(p)));
    // Check nested closure bodies bottom-up first so each closure's return-value capture flow summary
    // (`sc.keep.closure_summaries[ci]`) is available when building outer closures and the enclosing body.
    sc.keep.closure_summaries.clear();
    let mut closure_errors = Vec::new();
    if !tb.closures.is_empty() {
        sc.keep.closure_summaries.resize(tb.closures.len(), build::ClosureSummary::default());
        // Sort closures in post-order `(subtree_end asc, node desc)` so inner closures run before any
        // enclosing closure AND earlier sibling `let f = async { ... }` blocks are summarized before
        // later sibling `async { ... f.await }` blocks that capture them.
        let mut order: Vec<usize> = (0..tb.closures.len()).collect();
        let end = |ci: usize| {
            let n = tb.closures[ci].node;
            n.saturating_add(tb.body.size.get(n as usize).copied().unwrap_or(1))
        };
        order.sort_unstable_by(|&a, &b| end(a).cmp(&end(b)).then_with(|| tb.closures[b].node.cmp(&tb.closures[a].node)));
        for ci in order {
            let tc = cx.timing.then(std::time::Instant::now);
            let cbuilt = build::build_closure(cx, tb, ci, sc);
            if let Some(a) = tc {
                st.build_ns += a.elapsed().as_nanos() as u64;
            }
            if show_match {
                eprintln!("-- closure #{ci} (node {}) --", tb.closures[ci].node);
                match &cbuilt {
                    Ok(_) => eprint!("{}", show::ir(&sc.ir)),
                    Err(e) => eprintln!("closure gave up: {e}"),
                }
            }
            if let Ok(cerrs) = cbuilt {
                closure_errors.extend(run_built(cx, sc, st, cerrs));
            }
        }
    }
    let t0 = cx.timing.then(std::time::Instant::now);
    let built = build::build(cx, tb, sc);
    if let Some(a) = t0 {
        st.build_ns += a.elapsed().as_nanos() as u64;
    }
    if show_match {
        eprint!("{}", show::body(cx, tb));
        match &built {
            Ok(_) => eprint!("{}", show::ir(&sc.ir)),
            Err(e) => eprintln!("gave up: {e}"),
        }
    }
    let mut errors = match built {
        Ok(errs) => {
            st.bodies += 1;
            run_built(cx, sc, st, errs)
        }
        Err(_) => {
            st.gave_up += 1;
            return vec![];
        }
    };
    errors.extend(closure_errors);
    if errors.len() > 1 {
        group(&mut errors);
    }
    errors
}

/// Errors as rustc reports them: one per node and code; one use of a moved or uninitialized local, and one move out
/// of a borrow, per local (the first); one E0596 per local, at its binding when it has several.
pub fn group(errors: &mut Vec<Error>) {
    errors.sort_by_key(|e| (e.node, e.code));
    errors.dedup_by_key(|e| (e.node, e.code));
    let mut seen: Vec<(u16, u32)> = vec![];
    let mut many: Vec<u32> = vec![];
    for e in errors.iter() {
        if e.code == 596 && e.subject != ir::NONE {
            if seen.contains(&(596, e.subject)) {
                many.push(e.subject);
            } else {
                seen.push((596, e.subject));
            }
        }
    }
    seen.clear();
    errors.retain_mut(|e| {
        let key = match e.code {
            381 | 382 => (382, e.subject),
            507 | 508 => (507, e.subject),
            596 => (596, e.subject),
            _ => return true,
        };
        if e.subject == ir::NONE {
            return true;
        }
        if seen.contains(&key) {
            return false;
        }
        seen.push(key);
        if e.code == 596 && many.contains(&e.subject) {
            e.node = e.subject;
        }
        true
    });
    errors.sort_by_key(|e| (e.node, e.code));
}

/// Checks `bodies[i]` for every `i` with `which[i]`, on `threads` threads (bodies dealt in chunks by index, so the
/// result does not depend on timing).
pub fn check_all(cx: &Cx<'_>, bodies: &[Arc<TypedBody>], which: &[bool], threads: usize) -> (Vec<BodyErrors>, Stats) {
    check_all_qos(cx, bodies, which, threads, None)
}

/// Like [`check_all`], optionally running workers at `Qos::Default` until `promote_qos` becomes `true`, then promoting
/// to `Qos::UserInitiated`.
pub fn check_all_qos(
    cx: &Cx<'_>,
    bodies: &[Arc<TypedBody>],
    which: &[bool],
    threads: usize,
    promote_qos: Option<&std::sync::atomic::AtomicBool>,
) -> (Vec<BodyErrors>, Stats) {
    use concorde_cpu::Qos;
    use std::sync::atomic::Ordering;
    let threads = threads.max(1);
    const CHUNK: usize = 16;
    let mut shared_template: Option<Arc<build::SharedCache>> = None;
    if !bodies.is_empty() {
        build::SharedCache::ensure_slot(cx, &mut shared_template);
        if let Some(shared) = shared_template.as_ref() {
            shared.well_known(cx);
        }
    }
    let next = std::sync::atomic::AtomicUsize::new(0);
    let run_worker = || {
        let mut promoted = promote_qos.is_none_or(|f| f.load(Ordering::Acquire));
        if promote_qos.is_some() {
            if promoted { Qos::UserInitiated } else { Qos::Default }.set_current();
        }
        let mut sc = Scratch { shared: shared_template.clone(), ..Scratch::default() };
        let mut st = Stats::default();
        let mut out = vec![];
        loop {
            if !promoted && promote_qos.is_some_and(|f| f.load(Ordering::Acquire)) {
                Qos::UserInitiated.set_current();
                promoted = true;
            }
            let c = next.fetch_add(1, Ordering::Relaxed);
            let lo = c * CHUNK;
            if lo >= bodies.len() {
                break;
            }
            for i in lo..(lo + CHUNK).min(bodies.len()) {
                if !which.get(i).copied().unwrap_or(false) {
                    st.skipped += 1;
                    continue;
                }
                let tb = &bodies[i];
                let errors = check_body(cx, tb, &mut sc, &mut st);
                if !errors.is_empty() {
                    out.push(BodyErrors { index: i, def: tb.def, errors });
                }
            }
        }
        (out, st)
    };
    let parts: Vec<(Vec<BodyErrors>, Stats)> = if threads == 1 {
        vec![run_worker()]
    } else {
        std::thread::scope(|s| {
            let hs: Vec<_> = (1..threads).map(|_| s.spawn(&run_worker)).collect();
            let mut out = Vec::with_capacity(threads);
            out.push(run_worker());
            for h in hs {
                out.push(h.join().expect("borrowck worker"));
            }
            out
        })
    };
    let mut all = vec![];
    let mut st = Stats::default();
    for (o, s) in parts {
        all.extend(o);
        st.add(&s);
    }
    all.sort_by_key(|b| b.index);
    (all, st)
}

/// Checks only the body indices listed in `body_ids` (for incremental `BodyOnly` rebuilds), skipping all other bodies
/// without scanning `bodies`. Out-of-bounds indices are ignored, duplicates are checked once, and returned
/// `BodyErrors` are sorted by `index`. Runs inline on the calling thread when `body_ids` is small (`<= 4`) or
/// `threads <= 1` to avoid thread-spawn overhead (`< 0.3 ms` for single-body rebuilds).
pub fn check_subset(
    cx: &Cx<'_>,
    bodies: &[Arc<TypedBody>],
    body_ids: &[usize],
    threads: usize,
) -> (Vec<BodyErrors>, Stats) {
    if bodies.is_empty() || body_ids.is_empty() {
        return (Vec::new(), Stats::default());
    }
    let mut ids: Vec<usize> = body_ids.iter().copied().filter(|&i| i < bodies.len()).collect();
    if ids.is_empty() {
        return (Vec::new(), Stats::default());
    }
    ids.sort_unstable();
    ids.dedup();

    let mut shared_template: Option<Arc<build::SharedCache>> = None;
    build::SharedCache::ensure_slot(cx, &mut shared_template);
    if let Some(shared) = shared_template.as_ref() {
        shared.well_known(cx);
    }

    let threads = threads.max(1).min(ids.len());
    if threads == 1 || ids.len() <= 4 {
        let mut sc = Scratch { shared: shared_template, ..Scratch::default() };
        let mut st = Stats::default();
        let mut out = Vec::new();
        for i in ids {
            let tb = &bodies[i];
            let errors = check_body(cx, tb, &mut sc, &mut st);
            if !errors.is_empty() {
                out.push(BodyErrors { index: i, def: tb.def, errors });
            }
        }
        return (out, st);
    }

    const CHUNK: usize = 8;
    let next = std::sync::atomic::AtomicUsize::new(0);
    let ids_ref = ids.as_slice();
    let run_worker = || {
        let mut sc = Scratch { shared: shared_template.clone(), ..Scratch::default() };
        let mut st = Stats::default();
        let mut out = Vec::new();
        loop {
            let c = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let lo = c * CHUNK;
            if lo >= ids_ref.len() {
                break;
            }
            for &i in &ids_ref[lo..(lo + CHUNK).min(ids_ref.len())] {
                let tb = &bodies[i];
                let errors = check_body(cx, tb, &mut sc, &mut st);
                if !errors.is_empty() {
                    out.push(BodyErrors { index: i, def: tb.def, errors });
                }
            }
        }
        (out, st)
    };
    let parts: Vec<(Vec<BodyErrors>, Stats)> = std::thread::scope(|s| {
        let hs: Vec<_> = (1..threads).map(|_| s.spawn(&run_worker)).collect();
        let mut out = Vec::with_capacity(threads);
        out.push(run_worker());
        for h in hs {
            out.push(h.join().expect("borrowck subset worker"));
        }
        out
    });
    let mut all = Vec::new();
    let mut st = Stats::default();
    for (o, s) in parts {
        all.extend(o);
        st.add(&s);
    }
    all.sort_by_key(|b| b.index);
    (all, st)
}

/// Rustc's message head for an error code.
pub fn code_name(code: u16) -> &'static str {
    match code {
        373 => "closure may outlive the current function, but it borrows a local variable",
        381 => "used binding is possibly-uninitialized",
        382 => "use of moved value",
        384 => "cannot assign twice to immutable variable",
        499 => "cannot borrow as mutable more than once at a time",
        502 => "cannot borrow as mutable because it is also borrowed as immutable",
        503 => "cannot use because it was mutably borrowed",
        505 => "cannot move out because it is borrowed",
        506 => "cannot assign because it is borrowed",
        507 => "cannot move out of a reference",
        508 => "cannot move out of type, a non-copy array",
        509 => "cannot move out of type which implements the Drop trait",
        515 => "cannot return value referencing local data",
        594 => "cannot assign: the place is not mutable",
        596 => "cannot borrow as mutable: the place is not mutable",
        597 => "borrowed value does not live long enough",
        716 => "temporary value dropped while borrowed",
        _ => "borrow check error",
    }
}

/// Rustc's message head for a specific error (distinguishes the two directions of `E0502`).
pub fn headline(e: &Error) -> &'static str {
    if e.code == 502 && e.msg.starts_with("cannot borrow as immutable") {
        "cannot borrow as immutable because it is also borrowed as mutable"
    } else {
        code_name(e.code)
    }
}
