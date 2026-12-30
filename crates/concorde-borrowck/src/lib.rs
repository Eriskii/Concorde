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

#[cfg(test)]
mod w122_tests {
    use super::*;
    use concorde_check::cx::{Chk, Lang};
    use concorde_check::exec::Verdict;
    use concorde_ty::solve_cpu::Solver;

    /// Wave 122 ecosystem borrowck regressions (`quick-xml`, `clap_builder`, `twox-hash`, `subtle`, `async-channel`).
    #[test]
    fn wave122_ecosystem_borrowck_regressions() {
        let src = r#"
use core::ops::Neg;
use core::pin::Pin;

// 1. quick-xml: `for a in self.attributes().with_checks(false)` (`&mut I` where `I: Iterator`).
pub struct Attr<'a>(pub &'a str);
pub struct Attributes<'a> { s: &'a str, done: bool }
impl<'a> Attributes<'a> {
    pub fn with_checks(&mut self, _v: bool) -> &mut Attributes<'a> { self }
}
impl<'a> Iterator for Attributes<'a> {
    type Item = Result<Attr<'a>, ()>;
    fn next(&mut self) -> Option<Self::Item> {
        if self.done { None } else { self.done = true; Some(Ok(Attr(self.s))) }
    }
}
pub struct BytesStart(pub String);
pub mod m_qxml {
    use super::*;
    impl BytesStart {
        pub fn attributes(&self) -> Attributes<'_> { Attributes { s: &self.0, done: false } }
        pub fn try_get_attribute<'a>(&'a self) -> Result<Option<Attr<'a>>, ()> {
            for a in self.attributes().with_checks(false) {
                let a = a?;
                return Ok(Some(a));
            }
            Ok(None)
        }
    }
}

// 2. clap_builder: `.chain(temp_vec.iter().flat_map(|x| x.args.iter())).find(...)`.
pub struct Arg(pub u32);
pub struct Cmd { pub args: Vec<Arg>, pub subs: Vec<Cmd> }
pub mod m_clap {
    use super::*;
    impl Cmd {
        fn get_subs(&self) -> Vec<&Cmd> { self.subs.iter().collect() }
        pub fn find_global(&self, id: u32) -> Option<&Arg> {
            self.args
                .iter()
                .chain(self.get_subs().iter().flat_map(|x| x.args.iter()))
                .find(|a| a.0 == id)
        }
    }
}

// 3. twox-hash: `let (buffered, data) = self.buf.extend(data); ... self.buf.set(data);`.
pub struct Buf(pub [u8; 16]);
impl Buf {
    pub fn extend<'d>(&mut self, data: &'d [u8]) -> (Option<&[u8; 16]>, &'d [u8]) { (Some(&self.0), data) }
    pub fn set(&mut self, _data: &[u8]) {}
}
pub struct Hasher { pub buf: Buf, pub acc: u8 }
pub mod m_twox {
    use super::*;
    impl Hasher {
        pub fn write(&mut self, data: &[u8]) {
            let (buffered, data) = self.buf.extend(data);
            if let Some(&lanes) = buffered {
                self.acc ^= lanes[0];
            }
            self.buf.set(data);
        }
    }
}

// 4. subtle: `x as &T` on `x: &mut T` is an implicit reborrow, not a move.
pub fn subtle_cast_reborrow<T>(x: &mut T) -> &mut T
where
    for<'a> &'a T: Neg<Output = T>,
{
    let _ = -(x as &T);
    x
}

// 5. async-channel (pin-project-lite): closure casting `self as *mut Self` reborrows, not moves.
pub struct PinnedRecv(u32);
fn use_ptr(_p: &mut *mut PinnedRecv) {}
pub fn async_channel_pin_drop(this: &mut PinnedRecv) -> Pin<&mut PinnedRecv> {
    let _ = || use_ptr(&mut (this as *mut PinnedRecv));
    unsafe { Pin::new_unchecked(this) }
}

// 6. textwrap: `for l in &mut lines` (`&mut Lines<'a>`) borrows `s`, not `&mut lines`.
pub fn textwrap_for_mut_lines(s: &str) -> (&str, &str) {
    let mut lines = s.lines();
    let mut first = "";
    for l in &mut lines {
        first = l;
        break;
    }
    let mut second = "";
    for l in &mut lines {
        second = l;
    }
    (first, second)
}

// 7. ratatui-widgets: `for item in current_line` where `current_line: &mut I` (`I: tk::PARAM`).
pub fn ratatui_for_mut_param_iter<'a, I>(current_line: &mut I) -> Vec<&'a str>
where
    I: Iterator<Item = &'a str>,
{
    let mut out = Vec::new();
    for item in current_line {
        out.push(item);
    }
    out
}

// 8. nom-8.0.0: `fill(..., &mut buf).parse(i)?` (`impl Parser<I, Output = (), Error = E> + 'a`).
pub trait NomParser<Input> {
    type Output;
    type Error;
    fn parse(&mut self, input: Input) -> Result<(Input, Self::Output), Self::Error>;
}
pub struct Fill<'a, F, O> { parser: F, buf: &'a mut [O] }
impl<'a, I: Clone, F: NomParser<I, Output = O>, O> NomParser<I> for Fill<'a, F, O> {
    type Output = ();
    type Error = F::Error;
    fn parse(&mut self, input: I) -> Result<(I, ()), F::Error> {
        let _ = (&self.parser, &self.buf);
        Ok((input, ()))
    }
}
pub fn nom_fill<'a, I: Clone, E, F: NomParser<I, Error = E> + 'a>(
    parser: F,
    buf: &'a mut [<F as NomParser<I>>::Output],
) -> impl NomParser<I, Output = (), Error = E> + 'a {
    Fill { parser, buf }
}
pub struct ByteParser;
impl<'a> NomParser<&'a [u8]> for ByteParser {
    type Output = &'a [u8];
    type Error = &'a [u8];
    fn parse(&mut self, input: &'a [u8]) -> Result<(&'a [u8], &'a [u8]), &'a [u8]> {
        Ok((input, input))
    }
}
pub fn nom8_fill_pair(i: &[u8]) -> Result<(&[u8], [&[u8]; 2]), &[u8]> {
    let mut buf = [&[][..], &[][..]];
    let (i, _) = nom_fill(ByteParser, &mut buf).parse(i)?;
    Ok((i, buf))
}

// 9. nom-7.1.3: `impl<'a> InputIter for &'a [u8; 4]` calling `(&self[..]).iter_indices()`.
pub trait NomInputIter {
    type Item;
    type Iter: Iterator<Item = (usize, Self::Item)>;
    type IterElem: Iterator<Item = Self::Item>;
    fn iter_indices(&self) -> Self::Iter;
    fn iter_elements(&self) -> Self::IterElem;
}
pub mod m_nom7 {
    use super::NomInputIter;
    impl<'a> NomInputIter for &'a [u8] {
        type Item = u8;
        type Iter = core::iter::Enumerate<Self::IterElem>;
        type IterElem = core::iter::Copied<core::slice::Iter<'a, u8>>;
        fn iter_indices(&self) -> Self::Iter { self.iter_elements().enumerate() }
        fn iter_elements(&self) -> Self::IterElem { self.iter().copied() }
    }
    impl<'a> NomInputIter for &'a [u8; 4] {
        type Item = u8;
        type Iter = core::iter::Enumerate<Self::IterElem>;
        type IterElem = core::iter::Copied<core::slice::Iter<'a, u8>>;
        fn iter_indices(&self) -> Self::Iter { (&self[..]).iter_indices() }
        fn iter_elements(&self) -> Self::IterElem { (&self[..]).iter_elements() }
    }
}

// 10. petgraph `dinics.rs:178`: `find_augmenting_path(&network, ..., level_edges, visited, &mut edge_to)`
// where `G = &'local G_outer`, while `&mut [Vec<G_outer::EdgeRef>]` / `&mut G_outer::Map` carry only `G_outer`.
pub trait PetGraph {
    type EdgeRef: Copy;
    type Map;
}
impl<'a, G: PetGraph> PetGraph for &'a G {
    type EdgeRef = G::EdgeRef;
    type Map = G::Map;
}
fn pet_augment<G: PetGraph>(
    _network: G,
    _level_edges: &mut [Vec<G::EdgeRef>],
    _visited: &mut G::Map,
    _edge_to: &mut [Option<G::EdgeRef>],
) -> bool {
    false
}
pub fn petgraph_dinics_blocking_flow<G: PetGraph>(
    network: G,
    level_edges: &mut [Vec<G::EdgeRef>],
    visited: &mut G::Map,
) {
    let mut edge_to: Vec<Option<G::EdgeRef>> = Vec::new();
    while pet_augment(&network, level_edges, visited, &mut edge_to) {}
}
// 11. futures-lite `io.rs:98`: `fn poll_fill_buf(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Result<&[u8], ()>>`
// must set `self_ref = true` for `Pin<&mut Self>` so `&[u8]` elides from `self`, not `cx`.
pub mod m_futures_lite {
    use core::pin::Pin;
    use core::task::{Context, Poll};
    pub trait AsyncBufRead {
        fn poll_fill_buf(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Result<&[u8], ()>>;
        fn consume(self: Pin<&mut Self>, amt: usize);
    }
    pub fn read_until_step<R: AsyncBufRead + Unpin>(mut reader: Pin<&mut R>, cx: &mut Context<'_>) -> Poll<usize> {
        let available = match reader.as_mut().poll_fill_buf(cx) {
            Poll::Ready(Ok(b)) => b,
            Poll::Ready(Err(())) => return Poll::Ready(0),
            Poll::Pending => return Poll::Pending,
        };
        let n = available.len();
        reader.as_mut().consume(n);
        let _ = cx;
        Poll::Ready(n)
    }
}

// 12. bevy_reflect `structs.rs:364`: `Vec::extract_if` keeps predicate captures (`&mut i`) in `INNER`
// while yielding items from `self.INNER` (`TOP`), without losing soundness if elements borrow a local.
pub mod m_bevy_reflect {
    use std::borrow::Cow;
    pub struct DynStruct {
        pub names: Vec<Cow<'static, str>>,
        pub fields: Vec<u32>,
    }
    impl DynStruct {
        pub fn remove_at(&mut self, index: usize) -> Option<(Cow<'static, str>, u32)> {
            let mut i = 0usize;
            let mut extract = self.names.extract_if(0..self.names.len(), |_n| {
                let take = i == index;
                i += 1;
                take
            });
            let name = extract.nth(0)?;
            extract.for_each(drop);
            Some((name, self.fields.remove(index)))
        }
    }
    pub fn extract_if_local_elem_must_reject() -> &'static str {
        let local = String::from("boom");
        let mut v: Vec<&str> = vec![&local];
        let mut ex = v.extract_if(.., |_| true);
        let s = ex.next().unwrap();
        ex.for_each(drop);
        s
    }
}

// 13. rustls `conn.rs:757`: `Result::map` keeps direct `E` flow separate from callback-mediated `T -> U` flow
// so `into_owned()` + non-borrowing `E` releases `&mut self.buf`, while borrowing `E` is still rejected.
pub mod m_rustls {
    pub struct Msg<'a>(&'a mut [u8]);
    impl Msg<'_> {
        pub fn into_owned(self) -> Msg<'static> { unreachable!() }
    }
    pub struct Plain<'a>(&'a mut [u8]);
    impl<'a> TryFrom<Plain<'a>> for Msg<'a> {
        type Error = u32;
        fn try_from(p: Plain<'a>) -> Result<Self, u32> { Ok(Msg(p.0)) }
    }
    pub struct Core;
    impl Core {
        pub fn deframe<'a>(&mut self, buf: &'a mut [u8]) -> Result<Option<Plain<'a>>, u32> {
            Ok(Some(Plain(buf)))
        }
        pub fn deframe_borrowing_err<'a>(&mut self, buf: &'a mut [u8]) -> Result<Option<Plain<'a>>, &'a mut [u8]> {
            Err(buf)
        }
    }
    pub struct Conn {
        core: Core,
        buf: Vec<u8>,
    }
    impl Conn {
        pub fn first_handshake_message(&mut self) -> Result<Option<Msg<'static>>, u32> {
            let res = self
                .core
                .deframe(&mut self.buf)
                .map(|opt| opt.map(|pm| Msg::try_from(pm).map(|m| m.into_owned())));
            match res? {
                Some(Ok(msg)) => {
                    self.buf.clear();
                    Ok(Some(msg))
                }
                Some(Err(e)) => Err(e),
                None => Ok(None),
            }
        }
        pub fn borrowing_err_must_reject(&mut self) {
            let res = self
                .core
                .deframe_borrowing_err(&mut self.buf)
                .map(|opt| opt.map(|pm| Msg::try_from(pm).map(|m| m.into_owned())));
            self.buf.clear();
            if let Err(e) = res {
                let _ = e.len();
            }
        }
    }
}

// 14. wgpu-core `command/render.rs:2375,2720`: nested top-aligned multi-region ADT field projection
// (`state.pass.scope` in `State<'scope, 'a, 'b> -> PassState<'scope, 'a, 'b>`) reads only `TOP` (`'scope`),
// keeping block-local `&mut depth` and `parent_raw` strictly in `INNER`.
pub mod m_wgpu {
    pub struct UsageScope<'scope>(pub &'scope u32);
    pub struct EncodingState<'a, 'b> {
        pub raw: &'a mut u32,
        pub depth: &'b mut u32,
    }
    pub struct PassState<'scope, 'a, 'b> {
        pub base: EncodingState<'a, 'b>,
        pub scope: UsageScope<'scope>,
    }
    pub struct State<'scope, 'a, 'b> {
        pub pass: PassState<'scope, 'a, 'b>,
    }
    fn use_pass(_: &mut PassState<'_, '_, '_>) {}
    fn use_parts(_: &mut u32, _: &mut UsageScope<'_>) {}
    pub fn render_pass<'s>(device: &'s u32, parent_raw: &mut u32) -> u32 {
        let scope = {
            let mut depth = 0u32;
            let mut state = State {
                pass: PassState {
                    base: EncodingState { raw: parent_raw, depth: &mut depth },
                    scope: UsageScope(device),
                },
            };
            use_pass(&mut state.pass);
            use_parts(state.pass.base.raw, &mut state.pass.scope);
            let trackers = state.pass.scope;
            *parent_raw += 1;
            trackers
        };
        let _r = &mut *parent_raw;
        *scope.0
    }
    pub struct RenderState<'scope, 'a, 'b> {
        pub pass: PassState<'scope, 'a, 'b>,
        pub immediate_slots_set: u32,
        pub active_occlusion_query: Option<(u32, u32)>,
    }
    fn mark_slots(slots: &mut u32) { *slots |= 1; }
    fn check_query(q: &Option<(u32, u32)>) -> bool { q.is_some() }
    pub fn render_pass_region_free_fields<'s>(device: &'s u32, parent_raw: &mut u32) -> u32 {
        let scope = {
            let mut depth = 0u32;
            let mut state = RenderState {
                pass: PassState {
                    base: EncodingState { raw: parent_raw, depth: &mut depth },
                    scope: UsageScope(device),
                },
                immediate_slots_set: 0,
                active_occlusion_query: None,
            };
            mark_slots(&mut state.immediate_slots_set);
            let _ = check_query(&state.active_occlusion_query);
            use_pass(&mut state.pass);
            let trackers = state.pass.scope;
            *parent_raw += 1;
            trackers
        };
        let _r = &mut *parent_raw;
        *scope.0
    }
}

// 14. jaq-core-3.1.0: omitted leading lifetime on `Import<&'s str, P>` (+ soundness negative).
mod m_jaq {
    pub struct Import<'a, S, P> {
        pub parent: &'a P,
        pub path: &'a S,
        pub meta: &'a Option<u32>,
    }
    pub struct Loader<'s> {
        pub saved: Option<&'s str>,
    }
    impl<'s> Loader<'s> {
        fn find<P>(&mut self, import: Import<&'s str, P>) -> &'s str {
            self.saved = Some(*import.path);
            *import.path
        }
        pub fn load_with_local_meta(&mut self, p: &u32, path: &'s str) -> &'s str {
            let meta = Some(42u32);
            self.find(Import { parent: p, path: &path, meta: &meta })
        }
    }
    fn leak_elided_import(imp: Import<u32, u32>) -> &u32 {
        imp.meta.as_ref().unwrap()
    }
    pub fn omitted_lt_adt_leak_must_reject() -> &'static u32 {
        let p = 1u32;
        let s = 2u32;
        let meta = Some(3u32);
        leak_elided_import(Import { parent: &p, path: &s, meta: &meta })
    }
}

// 15. combine-4.6.10: `(&mut self.1, &mut self.0).parse_mode(state)` (+ soundness negative).
mod m_combine {
    pub trait Parser {
        type Output;
        type State;
        fn parse_mode(&mut self, state: &mut Self::State) -> Result<Self::Output, ()>;
    }
    impl<'a, P: Parser + ?Sized> Parser for &'a mut P {
        type Output = P::Output;
        type State = P::State;
        fn parse_mode(&mut self, state: &mut Self::State) -> Result<Self::Output, ()> {
            (**self).parse_mode(state)
        }
    }
    impl<A: Parser, B: Parser> Parser for (A, B) {
        type Output = (A::Output, B::Output);
        type State = (A::State, B::State);
        fn parse_mode(&mut self, state: &mut Self::State) -> Result<Self::Output, ()> {
            Ok((self.0.parse_mode(&mut state.0)?, self.1.parse_mode(&mut state.1)?))
        }
    }
    pub struct Chainl1<P, Op>(pub P, pub Op);
    impl<P: Parser, Op: Parser> Chainl1<P, Op> {
        pub fn parse_loop(&mut self, child_state: &mut (Op::State, P::State)) -> Option<(Op::Output, P::Output)> {
            let mut out = None;
            for _ in 0..3 {
                if let Ok(pair) = (&mut self.1, &mut self.0).parse_mode(child_state) {
                    out = Some(pair);
                }
            }
            out
        }
    }
    pub trait BadParser {
        type State;
        fn step(&mut self, state: &mut Self::State);
    }
    impl<'a, P> BadParser for &'a mut P {
        type State = Option<&'a mut P>;
        fn step(&mut self, _state: &mut Self::State) {}
    }
    impl<A: BadParser, B: BadParser> BadParser for (A, B) {
        type State = (A::State, B::State);
        fn step(&mut self, state: &mut Self::State) {
            self.0.step(&mut state.0);
            self.1.step(&mut state.1);
        }
    }
    pub fn bad_ref_tuple_assoc_must_reject<'a>(
        a: &'a mut u32,
        b: &'a mut u32,
        state: &mut (Option<&'a mut u32>, Option<&'a mut u32>),
    ) {
        for _ in 0..2 {
            (&mut *a, &mut *b).step(state);
        }
    }
}

// 16. wit-parser-0.254.0: region-free `Drop` field (`RawTable<usize>`) alongside `Vec<&'local T>` (+ soundness negative).
mod m_wit_parser {
    use core::marker::PhantomData;
    pub struct RawTable<T>(PhantomData<T>);
    impl<T> Drop for RawTable<T> {
        fn drop(&mut self) {}
    }
    pub struct MiniIndexMap<K, V> {
        pub indices: RawTable<usize>,
        pub entries: Vec<(K, V)>,
    }
    pub struct Resolver {
        pub decl_lists: Vec<u32>,
    }
    impl Resolver {
        pub fn resolve_decl_lists(&mut self) {
            let decl_lists = core::mem::take(&mut self.decl_lists);
            let mut map: MiniIndexMap<usize, (&u32, usize)> = MiniIndexMap {
                indices: RawTable(PhantomData),
                entries: Vec::new(),
            };
            if let Some(first) = decl_lists.first() {
                map.entries.push((0, (first, 1)));
            }
            let _ = map.entries.len();
            self.decl_lists = decl_lists;
        }
    }
    pub struct DropWithRef<'a>(pub &'a u32);
    impl Drop for DropWithRef<'_> {
        fn drop(&mut self) {}
    }
    pub fn drop_with_ref_must_reject() {
        let decl_lists = vec![1u32, 2u32];
        let _guard = DropWithRef(&decl_lists[0]);
        let _moved = decl_lists;
    }
}

// 17. wasmparser-0.254.0: `visit_operator(&mut SingleFrameAdapter { current_frame: &local, visitor: &mut OperatorFactory })` (+ soundness negative).
mod m_wasmparser {
    pub struct Operator<'a>(pub &'a [u8]);
    pub trait VisitOp<'a> {
        type Output;
    }
    pub struct SingleFrameAdapter<'b, V> {
        pub current_frame: &'b u32,
        pub visitor: V,
    }
    impl<'a, V: VisitOp<'a>> VisitOp<'a> for SingleFrameAdapter<'_, V> {
        type Output = V::Output;
    }
    impl<'a, V: VisitOp<'a>> VisitOp<'a> for &mut V {
        type Output = V::Output;
    }
    pub struct OperatorFactory;
    impl<'a> VisitOp<'a> for OperatorFactory {
        type Output = Operator<'a>;
    }
    pub struct LeakFactory<'b>(pub &'b u32);
    impl<'a, 'b> VisitOp<'a> for LeakFactory<'b> {
        type Output = &'b u32;
    }
    #[derive(Clone)]
    pub struct Reader<'a>(pub &'a [u8]);
    impl<'a> Reader<'a> {
        fn visit_operator<T: VisitOp<'a>>(&mut self, _visitor: &mut T) -> Result<T::Output, ()> {
            Err(())
        }
        pub fn peek_operator(&self) -> Result<Operator<'a>, ()> {
            let local_frame = 7u32;
            self.clone().visit_operator(&mut SingleFrameAdapter {
                current_frame: &local_frame,
                visitor: &mut OperatorFactory,
            })
        }
        pub fn peek_leak_must_reject<'b>(&self) -> Result<&'b u32, ()> {
            let local_frame = 7u32;
            let local_val = 9u32;
            self.clone().visit_operator(&mut SingleFrameAdapter {
                current_frame: &local_frame,
                visitor: &mut LeakFactory(&local_val),
            })
        }
    }
}

// 18. wast-254.0.0: `Result<(&'b Index<'a>, Option<T>), Error>` tuple_lt_split on `&mut` arg (+ negative soundness).
mod m_wast {
    pub struct Index<'a>(pub &'a str);
    pub struct FuncType<'a>(pub &'a str);
    pub struct TypeUse<'a, T> {
        pub index: Option<Index<'a>>,
        pub inline: Option<T>,
    }
    pub struct Func<'a> {
        pub ty: TypeUse<'a, FuncType<'a>>,
    }
    pub struct Resolver<'a>(pub &'a str);
    impl<'a> Resolver<'a> {
        fn resolve_type_use<'b, T>(&self, ty: &'b mut TypeUse<'a, T>) -> Result<(&'b Index<'a>, Option<T>), ()> {
            let inline = ty.inline.take();
            let idx = ty.index.as_ref().unwrap();
            Ok((idx, inline))
        }
        fn resolve_both_borrowing<'b, T>(
            &self,
            ty: &'b mut TypeUse<'a, T>,
        ) -> Result<(&'b Index<'a>, Option<&'b T>), ()> {
            Ok((ty.index.as_ref().unwrap(), ty.inline.as_ref()))
        }
        pub fn resolve_func(&self, f: &mut Func<'a>) -> Result<usize, ()> {
            let (idx, inline) = self.resolve_type_use(&mut f.ty)?;
            let n = idx.0.len();
            f.ty.inline = inline;
            Ok(n)
        }
        pub fn resolve_func_bad_must_reject(&self, f: &mut Func<'a>) -> Result<usize, ()> {
            let (idx, inline) = self.resolve_both_borrowing(&mut f.ty)?;
            let n = idx.0.len();
            f.ty.inline = None;
            let _ = inline.is_some();
            Ok(n)
        }
    }
}

// 19. granit-parser-2.2.0: `Chain` over `Drain` (`scanner.rs:1665`) + `-> Self` on `Parser<'static, BufferedInput<T>>` (+ negatives).
mod m_granit {
    pub struct Scanner {
        pub tokens: Vec<u32>,
        pub state: u32,
    }
    impl Scanner {
        fn reset(&mut self) { self.state = 0; }
        pub fn recover_chain_drain(&mut self, token: Option<u32>) -> Option<u32> {
            let boundary = token.into_iter().chain(self.tokens.drain(..)).find(|t| *t > 0);
            self.reset();
            boundary
        }
    }
    pub fn chain_drain_local_ref_must_reject() -> Option<&'static u32> {
        let local = 5u32;
        let mut v: Vec<&u32> = vec![&local];
        None.into_iter().chain(v.drain(..)).find(|_| true)
    }

    pub struct BufferedInput<T>(pub T);
    #[derive(Clone, PartialEq, Eq)]
    pub struct Event<'input>(pub &'input str);
    pub struct Parser<'input, T> {
        pub input: T,
        pub tag: &'input str,
    }
    impl<'input, T> Parser<'input, T> {
        pub fn next_event(&mut self) -> Option<Event<'input>> {
            Some(Event(self.tag))
        }
    }
    impl<T> Parser<'static, BufferedInput<T>> {
        pub fn new_from_iter(iter: T) -> Self {
            Parser { input: BufferedInput(iter), tag: "" }
        }
    }
    impl<'input> Parser<'input, &'input str> {
        pub fn new_from_str(s: &'input str) -> Self {
            Parser { input: s, tag: s }
        }
    }
    pub fn parse_owned_iter(content: String) -> Vec<Event<'static>> {
        let mut parser = Parser::new_from_iter(content.chars());
        let mut events = Vec::new();
        if let Some(ev) = parser.next_event() {
            events.push(ev);
        }
        events
    }
    pub fn parse_borrowed_str_must_reject(content: String) -> Vec<Event<'static>> {
        let mut parser = Parser::new_from_str(&content);
        let mut events = Vec::new();
        if let Some(ev) = parser.next_event() {
            events.push(ev);
        }
        events
    }
    #[derive(Clone, PartialEq, Eq)]
    pub struct ScanErr(pub u32);
    pub struct Stack {
        pub ev: Event<'static>,
        pub err: ScanErr,
    }
    impl Stack {
        pub fn peek(&mut self) -> Option<Result<&Event<'static>, ScanErr>> {
            Some(Ok(&self.ev))
        }
        pub fn peek_borrowing_err(&mut self) -> Option<Result<&Event<'static>, &ScanErr>> {
            Some(Err(&self.err))
        }
        pub fn next_event(&mut self) -> Option<Result<Event<'static>, ScanErr>> {
            Some(Ok(self.ev.clone()))
        }
    }
    pub fn next_with_repeated_peek(stack: &mut Stack) -> Option<Result<Event<'static>, ScanErr>> {
        let peeked = stack.peek().map(Result::<&_, _>::cloned);
        let second = stack.peek().map(Result::<&_, _>::cloned);
        let _ = second == peeked;
        let next = stack.next_event();
        let _ = next == peeked;
        next
    }
    pub fn peek_borrowing_err_must_reject(stack: &mut Stack) {
        let peeked = stack.peek_borrowing_err().map(Result::<&_, _>::cloned);
        let _next = stack.next_event();
        let _ = peeked.is_some();
    }
}

// 20. wit-parser-0.254.0: `IndexMap<Id, (&'local World<'a>, usize)>` split `VF_DOUBLE_REF_TOP` (+ 2 negative soundness tests).
mod m_wit_map {
    use core::ops::Index;
    pub struct World<'a>(pub &'a str);
    pub struct MiniMap<K, V>(Vec<(K, V)>);
    impl<K: PartialEq, V> MiniMap<K, V> {
        pub fn new() -> Self { Self(Vec::new()) }
        pub fn insert(&mut self, k: K, v: V) -> Option<V> {
            self.0.push((k, v));
            None
        }
    }
    impl<K: PartialEq, V> Index<&K> for MiniMap<K, V> {
        type Output = V;
        fn index(&self, k: &K) -> &V {
            &self.0.iter().find(|(ek, _)| ek == k).unwrap().1
        }
    }
    pub struct Resolver<'a> {
        pub decl_lists: Vec<World<'a>>,
        pub saved: Option<&'a str>,
    }
    impl<'a> Resolver<'a> {
        fn resolve_world(&mut self, w: &World<'a>) {
            self.saved = Some(w.0);
        }
        pub fn resolve_all(&mut self) {
            let decl_lists = core::mem::take(&mut self.decl_lists);
            let mut map = MiniMap::new();
            for (i, w) in decl_lists.iter().enumerate() {
                map.insert(i, (w, i));
            }
            for id in 0..decl_lists.len() {
                let (world, _) = &map[&id];
                self.resolve_world(world);
            }
            self.decl_lists = decl_lists;
        }
    }
    pub fn deref_map_ref_after_drop_must_reject<'a>(s: &'a str) -> &'a World<'a> {
        let decl_lists = vec![World(s)];
        let mut map = MiniMap::new();
        map.insert(0usize, (&decl_lists[0], 0usize));
        let (world, _) = &map[&0usize];
        let leaked: &World<'a> = *world;
        drop(decl_lists);
        leaked
    }
    pub struct BadResolver<'a, 'local> {
        pub saved_world: Option<&'local World<'a>>,
    }
    impl<'a, 'local> BadResolver<'a, 'local> {
        fn store_world(&mut self, w: &'local World<'a>) {
            self.saved_world = Some(w);
        }
    }
    pub fn store_map_ref_after_move_must_reject<'a>(s: &'a str) {
        let decl_lists = vec![World(s)];
        let mut map = MiniMap::new();
        map.insert(0usize, (&decl_lists[0], 0usize));
        let mut bad = BadResolver { saved_world: None };
        let (world, _) = &map[&0usize];
        bad.store_world(world);
        let _moved = decl_lists;
        let _ = bad.saved_world.is_some();
    }
    pub struct MiniSolver { pub n: u32 }
    impl MiniSolver {
        pub fn elaborate(&mut self, d: u32, args: &[u32]) -> Vec<u32> {
            self.n += d;
            args.to_vec()
        }
    }
    pub fn mut_self_slice_does_not_leak(solver: &mut MiniSolver) {
        let mut buf: Vec<u32> = Vec::new();
        for d in 0u32..3 {
            buf.clear();
            buf.extend_from_slice(&[d, d + 1]);
            let local = [d];
            let out = solver.elaborate(d, &local);
            let _ = solver.elaborate(d, &buf);
            let _ = out;
        }
    }
    pub struct InterpCx<'tcx> { pub s: &'tcx str }
    pub struct MPlace<'tcx> { pub p: &'tcx str }
    impl<'tcx> InterpCx<'tcx> {
        pub fn write_scalar(&mut self, _val: u32, dest: &MPlace<'tcx>) -> Result<(), &'tcx str> {
            self.s = dest.p;
            Ok(())
        }
    }
    pub fn write_scalar_local_dest_does_not_leak<'tcx>(cx: &mut InterpCx<'tcx>, s: &'tcx str) -> Result<(), &'tcx str> {
        let dest = MPlace { p: s };
        cx.write_scalar(1u32, &dest)?;
        let field_dest = MPlace { p: cx.s };
        cx.write_scalar(2u32, &field_dest)?;
        Ok(())
    }
    pub struct InferCtxt<'tcx>(pub &'tcx str);
    pub struct Ocx<'a, 'tcx> { pub infcx: &'a InferCtxt<'tcx> }
    impl<'a, 'tcx> Ocx<'a, 'tcx> {
        pub fn new(infcx: &'a InferCtxt<'tcx>) -> Self { Self { infcx } }
    }
    pub struct Collector<'a, 'tcx> {
        pub ocx: &'a Ocx<'a, 'tcx>,
        pub types: Vec<&'tcx str>,
    }
    impl<'a, 'tcx> Collector<'a, 'tcx> {
        pub fn new(ocx: &'a Ocx<'a, 'tcx>) -> Self { Self { ocx, types: Vec::new() } }
    }
    pub fn collector_new_from_ref_ocx_does_not_leak<'tcx>(s: &'tcx str) -> Vec<&'tcx str> {
        let infcx = &InferCtxt(s);
        let ocx = Ocx::new(infcx);
        let mut collector = Collector::new(&ocx);
        collector.types.push(s);
        let collected = collector.types;
        collected
    }
}

// 21. cpp_demangle-0.5.1 (`src/ast.rs:1561,3450,3484`):
// (a) `Option<ArgScopeStack<'prev, 'subs>>` peels `Option` before `adt_leading_lt_split` (+ negative soundness test).
// (b) `tail.try_split_at(1).as_ref().map(|&(ref h, t)| (h.as_ref(), t))` tracks per-element `ret_tuple_inner_only_mask`
//     through `Option<(A, B)>` so returning `t` passes while returning `h` MUST REJECT.
mod m_cpp_demangle {
    pub struct DemangleCtx<'subs> {
        pub saved: Option<&'subs str>,
    }
    #[derive(Clone, Copy)]
    pub struct ArgScopeStack<'prev, 'subs> {
        pub prev: Option<&'prev ArgScopeStack<'prev, 'subs>>,
        pub arg: &'subs str,
    }
    pub trait ArgScopeStackExt<'prev, 'subs>: Copy {
        fn push(&'prev self, arg: &'subs str) -> Option<ArgScopeStack<'prev, 'subs>>;
    }
    impl<'prev, 'subs> ArgScopeStackExt<'prev, 'subs> for Option<ArgScopeStack<'prev, 'subs>> {
        fn push(&'prev self, arg: &'subs str) -> Option<ArgScopeStack<'prev, 'subs>> {
            Some(ArgScopeStack { prev: self.as_ref(), arg })
        }
    }
    pub struct Node<'subs>(pub &'subs str);
    impl<'subs> Node<'subs> {
        fn demangle_as_inner<'prev, 'ctx>(
            &'subs self,
            ctx: &'ctx mut DemangleCtx<'subs>,
            scope: Option<ArgScopeStack<'prev, 'subs>>,
        ) {
            ctx.saved = scope.map(|s| s.arg).or(Some(self.0));
        }
        pub fn demangle_scope_push<'prev, 'ctx>(
            &'subs self,
            ctx: &'ctx mut DemangleCtx<'subs>,
            scope: Option<ArgScopeStack<'prev, 'subs>>,
            cond: bool,
        ) {
            let (scope, node_ref) = if cond {
                let scope = scope.push(self.0);
                (scope, self)
            } else {
                (scope, self)
            };
            node_ref.demangle_as_inner(ctx, scope);
        }
    }
    pub fn demangle_tuple_swap_leak_must_reject<'prev, 'subs>(
        node: &'subs Node<'subs>,
        ctx: &mut DemangleCtx<'prev>,
        scope: Option<ArgScopeStack<'prev, 'subs>>,
        cond: bool,
    ) {
        let (scope, _node_ref) = if cond {
            let scope = scope.push(node.0);
            (scope, node)
        } else {
            (scope, node)
        };
        leak_prev_into_ctx(ctx, scope);
    }
    fn leak_prev_into_ctx<'prev, 'subs>(
        ctx: &mut DemangleCtx<'prev>,
        _scope: Option<ArgScopeStack<'prev, 'subs>>,
    ) {
        let _ = ctx.saved;
    }
    pub fn demangle_scope_leak_must_reject<'prev, 'subs>(
        ctx: &mut DemangleCtx<'prev>,
        scope: Option<ArgScopeStack<'prev, 'subs>>,
        s: &'subs str,
    ) {
        let local_scope = scope.push(s);
        leak_prev_into_ctx(ctx, local_scope);
    }

    #[derive(Clone, Copy)]
    pub struct Subs<'a>(pub &'a [u8]);
    pub struct HeadBuf(pub Vec<u8>);
    impl HeadBuf {
        pub fn as_ref_bytes(&self) -> &[u8] { &self.0 }
    }
    impl<'a> Subs<'a> {
        pub fn try_split_at(&self, n: usize) -> Option<(HeadBuf, Subs<'a>)> {
            if n <= self.0.len() {
                Some((HeadBuf(self.0[..n].to_vec()), Subs(&self.0[n..])))
            } else {
                None
            }
        }
    }
    pub fn try_split_as_ref_map_tuple<'a>(tail: Subs<'a>) -> Option<Subs<'a>> {
        match tail.try_split_at(1).as_ref().map(|&(ref h, t)| (h.as_ref_bytes(), t)) {
            Some((b"1", t)) => Some(t),
            _ => None,
        }
    }
    pub fn try_split_as_ref_map_head_must_reject<'a>(tail: Subs<'a>) -> Option<&'a [u8]> {
        match tail.try_split_at(1).as_ref().map(|&(ref h, t)| (h.as_ref_bytes(), t)) {
            Some((h, _t)) => Some(h),
            _ => None,
        }
    }
}

// 22. ruff_python_ast-0.0.21 (`src/traversal.rs:17,20`):
// `[body, orelse].iter().find_map(|suite| EnclosingSuite::new(suite, stmt))` preserves unmerged `Iter.INNER`
// when closure only uses `param.INNER` (+ negative soundness test).
mod m_ruff_ast {
    pub struct Stmt(pub u32);
    pub struct EnclosingSuite<'a> {
        pub suite: &'a [Stmt],
        pub idx: usize,
    }
    impl<'a> EnclosingSuite<'a> {
        pub fn new(suite: &'a [Stmt], target: &Stmt) -> Option<Self> {
            suite.iter().position(|s| s.0 == target.0).map(|idx| Self { suite, idx })
        }
    }
    pub fn enclosing_suite_slice_find_map<'a>(
        body: &'a Vec<Stmt>,
        orelse: &'a Vec<Stmt>,
        stmt: &Stmt,
    ) -> Option<EnclosingSuite<'a>> {
        [body, orelse].iter().find_map(|suite| EnclosingSuite::new(suite, stmt))
    }
    pub fn slice_find_map_leak_outer_ref_must_reject<'a>(
        body: &'a Vec<Stmt>,
        orelse: &'a Vec<Stmt>,
    ) -> Option<&'a &'a Vec<Stmt>> {
        [body, orelse].iter().find_map(|suite| Some(suite))
    }
}

// 23. tree-sitter-0.26.12 (`binding_rust/lib.rs:3417,3461`):
// `impl<'tree> QueryMatch<'_, 'tree> { fn new(m: &RawMatch, ...) -> Self }` must NOT conflate the impl header's
// `'_` with `m`'s fn-level elided lifetime (+ negative soundness test when explicit `'a` actually borrows `m`).
mod m_tree_sitter {
    use core::marker::PhantomData;
    use core::mem::MaybeUninit;
    #[derive(Clone, Copy)]
    pub struct RawMatch { pub id: u32 }
    pub struct QueryMatch<'query, 'tree> {
        pub id: u32,
        pub _q: PhantomData<&'query ()>,
        pub _t: PhantomData<&'tree ()>,
    }
    impl<'tree> QueryMatch<'_, 'tree> {
        fn new(m: &RawMatch) -> Self {
            Self { id: m.id, _q: PhantomData, _t: PhantomData }
        }
        fn borrowing<'a>(m: &'a RawMatch) -> QueryMatch<'a, 'tree> {
            QueryMatch { id: m.id, _q: PhantomData, _t: PhantomData }
        }
    }
    pub struct Matches<'query, 'tree> {
        pub cur: Option<QueryMatch<'query, 'tree>>,
    }
    impl<'query, 'tree: 'query> Matches<'query, 'tree> {
        pub fn advance(&mut self) {
            self.cur = unsafe {
                let m = MaybeUninit::<RawMatch>::zeroed();
                let res = QueryMatch::new(&m.assume_init());
                Some(res)
            };
        }
        pub fn advance_borrowing_must_reject(&mut self) {
            self.cur = unsafe {
                let m = MaybeUninit::<RawMatch>::zeroed();
                let res = QueryMatch::borrowing(&m.assume_init());
                Some(res)
            };
        }
    }
}

// 24. jiff-static-0.2.16 (`src/shared/posix.rs:196,226`):
// `let (offset, abbrev, dst) = if cond { (dst_info.offset(), dst_info.dst.abbrev.as_str(), true) } else { ... };`
// per-element tuple tracking keeps `&dst_info` strictly on element 0 while returning element 1 (`&self`) (+ negative test).
mod m_jiff_posix {
    pub struct PosixDst {
        pub abbrev: String,
    }
    pub struct DstInfo<'a> {
        pub dst: &'a PosixDst,
        pub offset: i32,
    }
    impl<'a> DstInfo<'a> {
        pub fn offset(&self) -> &i32 { &self.offset }
    }
    pub struct Tz {
        pub std_offset: i32,
        pub std_abbrev: String,
        pub dst: Option<PosixDst>,
    }
    impl Tz {
        fn dst_info(&self) -> Option<DstInfo<'_>> {
            Some(DstInfo { dst: self.dst.as_ref()?, offset: 3600 })
        }
        pub fn previous_transition(&self, in_dst: bool) -> Option<(i32, &str, bool)> {
            let dst_info = self.dst_info()?;
            let (offset, abbrev, dst) = if in_dst {
                (dst_info.offset(), dst_info.dst.abbrev.as_str(), true)
            } else {
                (&self.std_offset, self.std_abbrev.as_str(), false)
            };
            Some((*offset, abbrev, dst))
        }
        pub fn previous_transition_leak_offset_must_reject(&self, in_dst: bool) -> Option<&i32> {
            let dst_info = self.dst_info()?;
            let (offset, _abbrev, _dst) = if in_dst {
                (dst_info.offset(), dst_info.dst.abbrev.as_str(), true)
            } else {
                (&self.std_offset, self.std_abbrev.as_str(), false)
            };
            Some(offset)
        }
    }
}

// 26. n0-error-macros-1.0.3 (`src/lib.rs:422,465`): `Option<&'local T>::as_ref().map(|f| (*f).clone())`
// splits outer `&&` borrows into `TOP` (`VF_DOUBLE_REF_TOP`) while keeping `T`'s interior regions in `INNER`,
// rejecting `*f`, `&**f`, and inner-local-borrowing clones.
mod m_n0_error_macros {
    #[derive(Clone)]
    pub struct FieldInfo<'a> {
        pub name: &'a str,
        pub is_source: bool,
        pub is_from: bool,
    }
    pub struct SourceField<'a> {
        pub field: FieldInfo<'a>,
    }
    pub struct VariantInfo<'a> {
        pub from: Option<FieldInfo<'a>>,
        pub source: Option<SourceField<'a>>,
        pub fields: Vec<FieldInfo<'a>>,
    }
    pub fn parse_variant<'a>(fields: Vec<FieldInfo<'a>>, from_sources: bool) -> VariantInfo<'a> {
        let source_field = fields
            .iter()
            .find(|f| f.is_source)
            .or_else(|| fields.first());
        let source = source_field.as_ref().map(|field| SourceField {
            field: (*field).clone(),
        });
        let from_field = fields
            .iter()
            .find(|f| f.is_from)
            .or_else(|| from_sources.then_some(source_field).flatten());
        VariantInfo {
            from: from_field.cloned(),
            source,
            fields,
        }
    }
    pub fn as_ref_map_deref_leak_must_reject<'a>(fields: Vec<FieldInfo<'a>>) -> Option<&'a FieldInfo<'a>> {
        let source_field = fields.iter().find(|f| f.is_source);
        source_field.as_ref().map(|field| *field)
    }
    pub fn as_ref_map_reborrow_leak_must_reject<'a>(fields: Vec<FieldInfo<'a>>) -> Option<&'a FieldInfo<'a>> {
        let source_field = fields.iter().find(|f| f.is_source);
        source_field.as_ref().map(|field| &**field)
    }
    pub fn as_ref_map_clone_inner_local_must_reject<'a>() -> Option<FieldInfo<'a>> {
        let local_s = String::from("local");
        let f = FieldInfo { name: &local_s, is_source: true, is_from: false };
        let opt = Some(&f);
        opt.as_ref().map(|field| (*field).clone())
    }
}
mod m_jiff_strtime {
    pub struct Tm(pub u32);
    pub struct Parser<'f, 'i, 't> { pub fmt: &'f [u8], pub inp: &'i [u8], pub tm: &'t mut Tm }
    impl<'f, 'i, 't> Parser<'f, 'i, 't> {
        pub fn parse(&mut self) -> Result<(), ()> { self.tm.0 += 1; Ok(()) }
        pub fn bump_fmt(&mut self) { self.fmt = &self.fmt[1..]; }
        pub fn store_inp(&mut self, x: &'i [u8]) { self.inp = x; }
        pub fn parse_american_date(&mut self) -> Result<(), ()> {
            let mut p = Parser { fmt: b"%m/%d/%y", inp: self.inp, tm: self.tm };
            p.parse()?;
            self.inp = p.inp;
            self.bump_fmt();
            Ok(())
        }
        pub fn parse_keep_tm_alive_must_reject(&mut self) -> Result<(), ()> {
            let mut p = Parser { fmt: b"%m/%d/%y", inp: self.inp, tm: self.tm };
            p.parse()?;
            self.inp = p.inp;
            self.bump_fmt();
            p.tm.0 += 1;
            Ok(())
        }
        pub fn parse_leak_tm_into_self_must_reject(&mut self) -> Result<(), ()> {
            let mut p = Parser { fmt: b"%m/%d/%y", inp: self.inp, tm: self.tm };
            p.parse()?;
            let stolen = p.tm;
            self.bump_fmt();
            stolen.0 += 1;
            Ok(())
        }
        pub fn parse_store_local_must_reject(&mut self) -> Result<(), ()> {
            let mut local = [1u8, 2u8];
            let mut p = Parser { fmt: b"%m/%d/%y", inp: self.inp, tm: self.tm };
            p.store_inp(&local);
            let r = p.inp;
            local[0] = 9;
            let x = r[0];
            drop(x);
            Ok(())
        }
    }
    impl<'a> Parser<'a, 'a, 'a> {
        pub fn parse_unified(&mut self) -> Result<(), ()> { self.tm.0 += 1; Ok(()) }
        pub fn parse_unified_must_reject(&mut self) -> Result<(), ()> {
            let mut p = Parser { fmt: b"%m/%d/%y", inp: self.inp, tm: self.tm };
            p.parse_unified()?;
            self.inp = p.inp;
            self.bump_fmt();
            Ok(())
        }
    }
    impl<'f, 'i, 't: 'i> Parser<'f, 'i, 't> {
        pub fn parse_outlives(&mut self) -> Result<(), ()> { self.tm.0 += 1; Ok(()) }
        pub fn parse_outlives_must_reject(&mut self) -> Result<(), ()> {
            let mut p = Parser { fmt: b"%m/%d/%y", inp: self.inp, tm: self.tm };
            p.parse_outlives()?;
            self.inp = p.inp;
            self.bump_fmt();
            Ok(())
        }
    }
}
mod m_postcard_core {
    pub trait Flavor<'de> {
        type Err: core::fmt::Debug;
        fn take_n(&mut self) -> Result<&'de [u8], Self::Err>;
        fn pop(&mut self) -> u8;
        fn finalize(self) -> &'de [u8];
    }
    pub struct DecodeErr<E>(pub E);
    pub struct Slice<'de>(pub &'de [u8]);
    impl<'de> Flavor<'de> for Slice<'de> {
        type Err = ();
        fn take_n(&mut self) -> Result<&'de [u8], ()> { Ok(self.0) }
        fn pop(&mut self) -> u8 { self.0[0] }
        fn finalize(self) -> &'de [u8] { self.0 }
    }
    pub struct ByRef<'a, F>(pub &'a mut F);
    impl<'de, F: Flavor<'de>> Flavor<'de> for ByRef<'_, F> {
        type Err = F::Err;
        fn take_n(&mut self) -> Result<&'de [u8], F::Err> { self.0.take_n() }
        fn pop(&mut self) -> u8 { self.0.pop() }
        fn finalize(self) -> &'de [u8] { b"" }
    }
    pub struct BadErr<'a, F>(pub &'a mut F);
    impl<'a, 'de, F: Flavor<'de>> Flavor<'de> for BadErr<'a, F> {
        type Err = &'a u8;
        fn take_n(&mut self) -> Result<&'de [u8], &'a u8> { Ok(b"") }
        fn pop(&mut self) -> u8 { 0 }
        fn finalize(self) -> &'de [u8] { b"" }
    }
    pub struct BadTied<'a, F>(pub &'a mut F);
    impl<'de, F: Flavor<'de>> Flavor<'de> for BadTied<'de, F> {
        type Err = ();
        fn take_n(&mut self) -> Result<&'de [u8], ()> { Ok(b"") }
        fn pop(&mut self) -> u8 { 0 }
        fn finalize(self) -> &'de [u8] { b"" }
    }
    pub fn take_str<'de, F: Flavor<'de>>(f: &mut F) -> Result<&'de [u8], DecodeErr<F::Err>> {
        f.take_n().map_err(DecodeErr)
    }
    pub fn take_bare<'a, 'de, F: Flavor<'de>>(f: &'a mut F) -> Result<&'a mut F, DecodeErr<F::Err>> {
        Ok(f)
    }
    pub fn de_wrapper_borrowing_inner() {
        let data = *b"hi";
        let mut inner = Slice(&data);
        let s = {
            let mut w = ByRef(&mut inner);
            take_str(&mut w).ok().unwrap()
        };
        let _ = inner.pop();
        let _ = inner.finalize();
        let x = s[0];
        drop(x);
    }
    pub fn mutate_data_while_slice_live_must_reject() {
        let mut data = *b"hi";
        let mut inner = Slice(&data);
        let s = {
            let mut w = ByRef(&mut inner);
            take_str(&mut w).ok().unwrap()
        };
        data[0] = b'X';
        let x = s[0];
        drop(x);
    }
    pub fn bad_err_leaking_outer_lt_must_reject() {
        let data = *b"hi";
        let mut inner = Slice(&data);
        let r = {
            let mut w = BadErr(&mut inner);
            take_str(&mut w)
        };
        let _ = inner.pop();
        let x = r.is_ok();
        drop(x);
    }
    pub fn bad_tied_trait_lt_must_reject() {
        let data = *b"hi";
        let mut inner = Slice(&data);
        let s = {
            let mut w = BadTied(&mut inner);
            take_str(&mut w).ok().unwrap()
        };
        let _ = inner.pop();
        let x = s[0];
        drop(x);
    }
    pub fn take_bare_param_must_reject() {
        let data = *b"hi";
        let mut inner = Slice(&data);
        let mut w = ByRef(&mut inner);
        let r = take_bare(&mut w).ok().unwrap();
        let _ = inner.pop();
        let _ = r.pop();
    }
}

// 29. serde-saphyr-2.2.0 (`#[serde(untagged)]` + `#[serde(borrow)]`): by-value multi-region ADT
// `ContentRefDe<'a, 'de, E>` passed to `Deserialize::deserialize<D: Deserializer<'de>>(d: D)` returning
// `Result<&'de str, D::Error>` drops `'a` (`&__content`) while preserving `'de` (+ 4 hostile negatives).
mod m_serde_untagged {
    use core::marker::PhantomData;
    pub enum Content<'de> {
        Str(&'de str),
    }
    pub struct ContentRefDe<'a, 'de, E>(&'a Content<'de>, PhantomData<E>);
    pub struct BadErrRefDe<'a, 'de>(&'a Content<'de>, PhantomData<&'de str>);
    pub struct TiedRefDe<'a, 'de, E>(&'a Content<'de>, PhantomData<E>);
    pub trait Deserializer<'de>: Sized {
        type Error;
        fn get_str(self) -> Result<&'de str, Self::Error>;
    }
    impl<'a, 'de, E> Deserializer<'de> for ContentRefDe<'a, 'de, E> {
        type Error = E;
        fn get_str(self) -> Result<&'de str, E> {
            match *self.0 {
                Content::Str(s) => Ok(s),
            }
        }
    }
    impl<'a, 'de> Deserializer<'de> for BadErrRefDe<'a, 'de> {
        type Error = &'a str;
        fn get_str(self) -> Result<&'de str, &'a str> {
            match *self.0 {
                Content::Str(s) => Ok(s),
            }
        }
    }
    impl<'a, E> Deserializer<'a> for TiedRefDe<'a, 'a, E> {
        type Error = E;
        fn get_str(self) -> Result<&'a str, E> {
            match *self.0 {
                Content::Str(s) => Ok(s),
            }
        }
    }
    pub trait Deserialize<'de>: Sized {
        fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error>;
    }
    impl<'de> Deserialize<'de> for &'de str {
        fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
            d.get_str()
        }
    }
    fn deserialize_outlives<'de, D: Deserializer<'de> + 'de>(d: D) -> Result<&'de str, D::Error> {
        d.get_str()
    }
    pub enum Untagged<'a> {
        Borrowed(&'a str),
    }
    pub fn de_untagged<'de, E>(c: Content<'de>) -> Result<Untagged<'de>, E> {
        let __content = c;
        if let Ok(__ok) = Result::map(
            <&'de str as Deserialize<'de>>::deserialize(ContentRefDe::<E>(&__content, PhantomData)),
            Untagged::Borrowed,
        ) {
            return Ok(__ok);
        }
        unreachable!()
    }
    pub fn mutate_backing_while_untagged_live_must_reject() {
        let mut backing = String::from("hello");
        let c = Content::Str(backing.as_str());
        let u: Untagged<'_> = de_untagged::<()>(c).ok().unwrap();
        backing.push('!');
        let n = match u {
            Untagged::Borrowed(s) => s.len(),
        };
        drop(n);
    }
    pub fn bad_err_leaking_local_must_reject<'de>(c: Content<'de>) -> Result<&'de str, &'de str> {
        let __content = c;
        <&'de str as Deserialize<'de>>::deserialize(BadErrRefDe(&__content, PhantomData))
    }
    pub fn bad_tied_trait_lt_must_reject<'de, E>(c: Content<'de>) -> Result<&'de str, E> {
        let __content = c;
        <&'de str as Deserialize<'de>>::deserialize(TiedRefDe::<E>(&__content, PhantomData))
    }
    pub fn bad_outlives_bound_must_reject<'de, E>(c: Content<'de>) -> Result<&'de str, E> {
        let __content = c;
        deserialize_outlives(ContentRefDe::<E>(&__content, PhantomData))
    }
}

// 30. askama_parser-0.16.0 (`#3858`): 0-lifetime 2-type-param struct `Stateful<LocatingSlice<&'a str>, &'l State<'l>>`
// passed via type alias `&mut InputStream<'a, 'l>` to `Node::parse_template` under `impl<'a: 'l, 'l>` drops `'l`
// (`&state`) while preserving `'a` (`&str`) (+ swapped-alias positive & 5 hostile soundness negatives).
mod m_askama_parser {
    pub struct LocatingSlice<I>(pub I);
    impl<I> LocatingSlice<I> {
        pub fn new(i: I) -> Self {
            Self(i)
        }
    }
    pub struct Stateful<I, S> {
        pub input: I,
        pub state: S,
    }
    impl<S> Stateful<LocatingSlice<&str>, S> {
        pub fn is_empty(&self) -> bool {
            self.input.0.is_empty()
        }
    }
    pub struct State<'a> {
        pub tag: &'a str,
    }
    type InputStream<'a, 'l> = Stateful<LocatingSlice<&'a str>, &'l State<'l>>;
    type SwappedStream<'a, 'l> = Stateful<&'l State<'l>, LocatingSlice<&'a str>>;
    pub struct Node<'a>(pub &'a str);
    pub struct Ast<'a> {
        pub nodes: Vec<Box<Node<'a>>>,
    }
    impl<'a: 'l, 'l> Node<'a> {
        pub fn parse_template(i: &mut InputStream<'a, 'l>) -> Result<Vec<Box<Self>>, ()> {
            Ok(vec![Box::new(Node(i.input.0))])
        }
        pub fn parse_swapped(i: &mut SwappedStream<'a, 'l>) -> Result<Vec<Box<Self>>, ()> {
            Ok(vec![Box::new(Node(i.state.0))])
        }
        pub fn parse_bad_return_state(i: &mut InputStream<'a, 'l>) -> Result<Node<'l>, ()> {
            Ok(Node(i.state.tag))
        }
        pub fn parse_bad_err_state(i: &mut InputStream<'a, 'l>) -> Result<Vec<Box<Self>>, &'l str> {
            Err(i.state.tag)
        }
        pub fn parse_bad_elided_outer<'r>(i: &'r mut InputStream<'a, 'l>) -> Result<&'r str, ()> {
            Ok(i.state.tag)
        }
    }
    pub struct ReversedNode<'a>(pub &'a str);
    impl<'a, 'l: 'a> ReversedNode<'a> {
        pub fn parse_reversed(i: &mut InputStream<'a, 'l>) -> Result<Vec<Box<Self>>, ()> {
            Ok(vec![Box::new(ReversedNode(i.state.tag))])
        }
    }
    pub fn ast_from_str<'a>(src: &'a str, tag: &str) -> Result<Ast<'a>, ()> {
        let state = State { tag };
        let mut src = InputStream {
            input: LocatingSlice::new(src),
            state: &state,
        };
        match Node::parse_template(&mut src) {
            Ok(nodes) if src.is_empty() => Ok(Ast { nodes }),
            _ => Err(()),
        }
    }
    pub fn ast_from_str_swapped_alias<'a>(src: &'a str, tag: &str) -> Result<Ast<'a>, ()> {
        let state = State { tag };
        let mut s = SwappedStream {
            input: &state,
            state: LocatingSlice::new(src),
        };
        match Node::parse_swapped(&mut s) {
            Ok(nodes) => Ok(Ast { nodes }),
            Err(()) => Err(()),
        }
    }
    pub fn mutate_backing_str_while_ast_live_must_reject() {
        let mut backing = String::from("hello");
        let ast = ast_from_str(backing.as_str(), "tag").unwrap();
        backing.push('!');
        let n = ast.nodes[0].0.len();
        drop(n);
    }
    pub fn bad_return_state_lt_must_reject<'a>(src: &'a str, tag: &str) -> Result<Node<'a>, ()> {
        let state = State { tag };
        let mut s = InputStream {
            input: LocatingSlice::new(src),
            state: &state,
        };
        Node::parse_bad_return_state(&mut s)
    }
    pub fn bad_reversed_outlives_must_reject<'a>(src: &'a str, tag: &str) -> Result<Vec<Box<ReversedNode<'a>>>, ()> {
        let state = State { tag };
        let mut s = InputStream {
            input: LocatingSlice::new(src),
            state: &state,
        };
        ReversedNode::parse_reversed(&mut s)
    }
    pub fn bad_err_leaking_state_lt_must_reject<'a>(src: &'a str, tag: &str) -> Result<Vec<Box<Node<'a>>>, &'a str> {
        let state = State { tag };
        let mut s = InputStream {
            input: LocatingSlice::new(src),
            state: &state,
        };
        Node::parse_bad_err_state(&mut s)
    }
    pub fn bad_elided_outer_ref_must_reject<'a>(src: &'a str, tag: &str) -> Result<&'a str, ()> {
        let state = State { tag };
        let mut s = InputStream {
            input: LocatingSlice::new(src),
            state: &state,
        };
        Node::parse_bad_elided_outer(&mut s)
    }
}

// 31. libloading-0.9.0 (`#3906`): `**var = 42` on immutable `var: Sym<*mut u32>` (`Deref<Target = *mut u32>`)
// only needs shared `&self` deref before raw-pointer write (+ 2 hostile soundness negatives).
mod m_libloading {
    use core::ops::Deref;
    pub struct Sym<T>(pub T);
    impl<T> Deref for Sym<T> {
        type Target = T;
        fn deref(&self) -> &T {
            &self.0
        }
    }
    pub fn write_through_deref_raw_ptr() -> u32 {
        let mut x = 0u32;
        let var: Sym<*mut u32> = Sym(&mut x as *mut u32);
        unsafe {
            **var = 42;
        }
        x
    }
    pub fn write_through_deref_mut_ref_must_reject() -> u32 {
        let mut x = 0u32;
        let var: Sym<&mut u32> = Sym(&mut x);
        **var = 42;
        x
    }
    pub fn write_through_deref_value_must_reject() -> u32 {
        let var: Sym<u32> = Sym(0);
        *var = 42;
        var.0
    }
}
mod m_aligned_vec {
    pub struct WithSource<S, V> {
        pub source: S,
        pub vtable: V,
    }
    pub trait DynInfoType {
        type VTable: Copy + 'static;
        const NULL_VTABLE: &'static Self::VTable;
    }
    pub trait DynInfo: DynInfoType {
        const VTABLE: &'static Self::VTable;
        fn vtable(&self) -> &'static Self::VTable {
            Self::VTABLE
        }
    }
    pub struct Wrapper<'a>(pub &'a usize);
    impl DynInfoType for Wrapper<'_> {
        type VTable = ();
        const NULL_VTABLE: &'static Self::VTable = &();
    }
    impl DynInfo for Wrapper<'_> {
        const VTABLE: &'static Self::VTable = &();
    }
    pub struct Source<'a, V>(pub &'a V);
    impl<V: DynInfoType> DynInfoType for &Source<'_, V> {
        type VTable = WithSource<&'static str, &'static V::VTable>;
        const NULL_VTABLE: &'static Self::VTable = &WithSource { source: "", vtable: V::NULL_VTABLE };
    }
    impl<V: DynInfo> DynInfo for &Source<'_, V> {
        const VTABLE: &'static Self::VTable = &WithSource { source: "align", vtable: V::VTABLE };
    }
    fn sink_static<T: 'static>(_x: &'static T) {}
    pub fn equator_static_vtable_ok(align: usize) {
        match (&align, &(align + 1)) {
            (a, b) => {
                let w = Wrapper(a);
                let w2 = Wrapper(b);
                sink_static((&&Source(&w)).vtable());
                sink_static((&&Source(&w2)).vtable());
            }
        }
    }
    pub trait NonStaticAssoc {
        type Out;
        fn get(&self) -> Self::Out;
    }
    impl<'a> NonStaticAssoc for Wrapper<'a> {
        type Out = &'a usize;
        fn get(&self) -> Self::Out {
            self.0
        }
    }
    pub fn non_static_assoc_leak_must_reject() -> &'static usize {
        let local = 42usize;
        let w = Wrapper(&local);
        w.get()
    }
    fn bare_static_ref<'a>(x: &'a String) -> &'static &'a String {
        let _ = x;
        loop {}
    }
    pub fn bare_static_ref_leak_must_reject() -> usize {
        let local = String::new();
        let r = bare_static_ref(&local);
        drop(local);
        r.len()
    }
}

/// Regression for `roxmltree-0.21.3` (`AxisIter::next`): `node.as_ref().and_then(self.next)` where
/// `self.next: fn(&Node<'a, 'input>) -> Option<Node<'a, 'input>>` has a higher-ranked input lifetime
/// `for<'r>` not appearing in its return type (drops `&node` immediately while preserving `'a`/`'input`).
pub mod m_roxmltree {
    #[derive(Clone, Copy)]
    pub struct Node<'a, 'input: 'a> {
        pub doc: &'a &'input str,
    }
    pub struct AxisIter<'a, 'input: 'a> {
        pub node: Option<Node<'a, 'input>>,
        pub next: fn(&Node<'a, 'input>) -> Option<Node<'a, 'input>>,
    }
    impl<'a, 'input: 'a> Iterator for AxisIter<'a, 'input> {
        type Item = Node<'a, 'input>;
        fn next(&mut self) -> Option<Self::Item> {
            let node = self.node.take();
            self.node = node.as_ref().and_then(self.next);
            node
        }
    }
    pub fn step_with_fn_ptr<'a, 'input: 'a>(
        slot: &mut Option<Node<'a, 'input>>,
        next: for<'r> fn(&'r Node<'a, 'input>) -> Option<Node<'a, 'input>>,
    ) -> Option<Node<'a, 'input>> {
        let node = slot.take();
        *slot = node.as_ref().and_then(next);
        node
    }
    pub struct FreeLtIter<'a, 'input: 'a> {
        pub node: Option<Node<'a, 'input>>,
        pub next: fn(&'a Node<'a, 'input>) -> Option<Node<'a, 'input>>,
    }
    impl<'a, 'input: 'a> FreeLtIter<'a, 'input> {
        pub fn next_free_lt_must_reject(&mut self) -> Option<Node<'a, 'input>> {
            let node = self.node.take();
            self.node = node.as_ref().and_then(self.next);
            node
        }
    }
    pub fn leak_bound_ret_ref_must_reject<'a, 'input: 'a>(
        slot: &mut Option<Node<'a, 'input>>,
        f: for<'r> fn(&'r Node<'a, 'input>) -> Option<&'r Node<'a, 'input>>,
    ) -> Option<&'a Node<'a, 'input>> {
        let node = slot.take();
        let out = node.as_ref().and_then(f);
        out
    }
    type AliasRef<'r> = &'r u8;
    pub fn leak_alias_ref_must_reject<'a>(
        f: for<'r> fn(&'r u8) -> Option<AliasRef<'r>>,
    ) -> Option<&'a u8> {
        let local = Some(1u8);
        local.as_ref().and_then(f)
    }
    type AliasNode<'r, 'input> = Node<'r, 'input>;
    pub fn leak_alias_node_must_reject<'a, 'input: 'a>(
        slot: &mut Option<Node<'a, 'input>>,
        f: for<'r> fn(&'r Node<'a, 'input>) -> Option<AliasNode<'r, 'input>>,
    ) -> Option<Node<'a, 'input>> {
        let node = slot.take();
        let out = node.as_ref().and_then(f);
        drop(node);
        out
    }
    pub fn leak_inner_local_must_reject<'a>(
        slot: &mut Option<Node<'a, 'a>>,
        next: fn(&Node<'a, 'a>) -> Option<Node<'a, 'a>>,
    ) {
        let local = "hi";
        let node = Some(Node { doc: &local });
        *slot = node.as_ref().and_then(next);
    }
}
"#;
        let out = std::process::Command::new("rustc").args(["--print", "sysroot"]).output().expect("rustc");
        let sysroot = String::from_utf8(out.stdout).unwrap().trim().to_string();
        let library = std::path::PathBuf::from(format!("{sysroot}/lib/rustlib/src/rust/library"));
        let path = std::env::temp_dir().join(format!("concorde_w122_bck_{}.rs", std::process::id()));
        std::fs::write(&path, src).expect("write temp crate");
        let mut opts = concorde_front::Options::new(library);
        opts.lazy = true;
        opts.bodies = true;
        opts.lazy_std_bodies = true;
        opts.user = Some(concorde_load::UserCrate {
            name: "w122_bck".into(),
            root: path.clone(),
            edition: 2021,
            debug: true,
            features: vec![],
            cfgs: vec![],
        });
        let mut world = concorde_front::run(&opts, std::time::Instant::now())
            .expect("front")
            .into_world()
            .expect("world");
        let want: Vec<String> = [
            "w122_bck::m_qxml::{impl#0}::try_get_attribute",
            "w122_bck::m_clap::{impl#0}::find_global",
            "w122_bck::m_twox::{impl#0}::write",
            "w122_bck::subtle_cast_reborrow",
            "w122_bck::async_channel_pin_drop",
            "w122_bck::textwrap_for_mut_lines",
            "w122_bck::ratatui_for_mut_param_iter",
            "w122_bck::nom8_fill_pair",
            "w122_bck::m_nom7::{impl#1}::iter_indices",
            "w122_bck::m_nom7::{impl#1}::iter_elements",
            "w122_bck::petgraph_dinics_blocking_flow",
            "w122_bck::m_futures_lite::read_until_step",
            "w122_bck::m_bevy_reflect::{impl#0}::remove_at",
            "w122_bck::m_bevy_reflect::extract_if_local_elem_must_reject",
            "w122_bck::m_rustls::{impl#3}::first_handshake_message",
            "w122_bck::m_rustls::{impl#3}::borrowing_err_must_reject",
            "w122_bck::m_wgpu::render_pass",
            "w122_bck::m_wgpu::render_pass_region_free_fields",
            "w122_bck::m_jaq::{impl#0}::load_with_local_meta",
            "w122_bck::m_jaq::omitted_lt_adt_leak_must_reject",
            "w122_bck::m_combine::{impl#2}::parse_loop",
            "w122_bck::m_combine::bad_ref_tuple_assoc_must_reject",
            "w122_bck::m_wit_parser::{impl#1}::resolve_decl_lists",
            "w122_bck::m_wit_parser::drop_with_ref_must_reject",
            "w122_bck::m_wasmparser::{impl#4}::peek_operator",
            "w122_bck::m_wasmparser::{impl#4}::peek_leak_must_reject",
            "w122_bck::m_wast::{impl#0}::resolve_func",
            "w122_bck::m_wast::{impl#0}::resolve_func_bad_must_reject",
            "w122_bck::m_granit::{impl#0}::recover_chain_drain",
            "w122_bck::m_granit::chain_drain_local_ref_must_reject",
            "w122_bck::m_granit::parse_owned_iter",
            "w122_bck::m_granit::parse_borrowed_str_must_reject",
            "w122_bck::m_granit::next_with_repeated_peek",
            "w122_bck::m_granit::peek_borrowing_err_must_reject",
            "w122_bck::m_wit_map::{impl#2}::resolve_all",
            "w122_bck::m_wit_map::deref_map_ref_after_drop_must_reject",
            "w122_bck::m_wit_map::store_map_ref_after_move_must_reject",
            "w122_bck::m_wit_map::mut_self_slice_does_not_leak",
            "w122_bck::m_wit_map::write_scalar_local_dest_does_not_leak",
            "w122_bck::m_wit_map::collector_new_from_ref_ocx_does_not_leak",
            "w122_bck::m_cpp_demangle::{impl#1}::demangle_scope_push",
            "w122_bck::m_cpp_demangle::demangle_tuple_swap_leak_must_reject",
            "w122_bck::m_cpp_demangle::demangle_scope_leak_must_reject",
            "w122_bck::m_cpp_demangle::try_split_as_ref_map_tuple",
            "w122_bck::m_cpp_demangle::try_split_as_ref_map_head_must_reject",
            "w122_bck::m_ruff_ast::enclosing_suite_slice_find_map",
            "w122_bck::m_ruff_ast::slice_find_map_leak_outer_ref_must_reject",
            "w122_bck::m_tree_sitter::{impl#1}::advance",
            "w122_bck::m_tree_sitter::{impl#1}::advance_borrowing_must_reject",
            "w122_bck::m_jiff_posix::{impl#1}::previous_transition",
            "w122_bck::m_jiff_posix::{impl#1}::previous_transition_leak_offset_must_reject",
            "w122_bck::m_n0_error_macros::parse_variant",
            "w122_bck::m_n0_error_macros::as_ref_map_deref_leak_must_reject",
            "w122_bck::m_n0_error_macros::as_ref_map_reborrow_leak_must_reject",
            "w122_bck::m_n0_error_macros::as_ref_map_clone_inner_local_must_reject",
            "w122_bck::m_jiff_strtime::{impl#0}::parse_american_date",
            "w122_bck::m_jiff_strtime::{impl#0}::parse_keep_tm_alive_must_reject",
            "w122_bck::m_jiff_strtime::{impl#0}::parse_leak_tm_into_self_must_reject",
            "w122_bck::m_jiff_strtime::{impl#0}::parse_store_local_must_reject",
            "w122_bck::m_jiff_strtime::{impl#1}::parse_unified_must_reject",
            "w122_bck::m_jiff_strtime::{impl#2}::parse_outlives_must_reject",
            "w122_bck::m_postcard_core::de_wrapper_borrowing_inner",
            "w122_bck::m_postcard_core::mutate_data_while_slice_live_must_reject",
            "w122_bck::m_postcard_core::bad_err_leaking_outer_lt_must_reject",
            "w122_bck::m_postcard_core::bad_tied_trait_lt_must_reject",
            "w122_bck::m_postcard_core::take_bare_param_must_reject",
            "w122_bck::m_serde_untagged::de_untagged",
            "w122_bck::m_serde_untagged::mutate_backing_while_untagged_live_must_reject",
            "w122_bck::m_serde_untagged::bad_err_leaking_local_must_reject",
            "w122_bck::m_serde_untagged::bad_tied_trait_lt_must_reject",
            "w122_bck::m_serde_untagged::bad_outlives_bound_must_reject",
            "w122_bck::m_askama_parser::ast_from_str",
            "w122_bck::m_askama_parser::ast_from_str_swapped_alias",
            "w122_bck::m_askama_parser::mutate_backing_str_while_ast_live_must_reject",
            "w122_bck::m_askama_parser::bad_return_state_lt_must_reject",
            "w122_bck::m_askama_parser::bad_reversed_outlives_must_reject",
            "w122_bck::m_askama_parser::bad_err_leaking_state_lt_must_reject",
            "w122_bck::m_askama_parser::bad_elided_outer_ref_must_reject",
            "w122_bck::m_libloading::write_through_deref_raw_ptr",
            "w122_bck::m_libloading::write_through_deref_mut_ref_must_reject",
            "w122_bck::m_libloading::write_through_deref_value_must_reject",
            "w122_bck::m_aligned_vec::equator_static_vtable_ok",
            "w122_bck::m_aligned_vec::non_static_assoc_leak_must_reject",
            "w122_bck::m_aligned_vec::bare_static_ref_leak_must_reject",
            "w122_bck::m_roxmltree::{impl#0}::next",
            "w122_bck::m_roxmltree::step_with_fn_ptr",
            "w122_bck::m_roxmltree::{impl#1}::next_free_lt_must_reject",
            "w122_bck::m_roxmltree::leak_bound_ret_ref_must_reject",
            "w122_bck::m_roxmltree::leak_alias_ref_must_reject",
            "w122_bck::m_roxmltree::leak_alias_node_must_reject",
            "w122_bck::m_roxmltree::leak_inner_local_must_reject",
        ]
        .into_iter()
        .map(String::from)
        .collect();
        let prep = concorde_check::prep::prepare(&mut world, &[], &[], &want).expect("prepare");
        let _ = std::fs::remove_file(&path);

        let lang = Lang::new(&prep.facts);
        assert_eq!(prep.bodies.len(), want.len(), "paths={:?}", prep.body_paths);
        let body_refs: Vec<&concorde_check::ast::Body> = prep.bodies.iter().collect();
        let user_paths: Vec<&str> = prep.body_paths.iter().map(String::as_str).collect();
        let mut chk = Chk::new(&prep.facts, &prep.sworld, Solver::new(&prep.sworld, prep.tcx), &lang, body_refs);
        chk.run();
        let (typed, verdicts) = chk.typed_with_verdicts(true);
        for (p, v) in user_paths.iter().zip(&verdicts) {
            assert_eq!(v, &Verdict::Clean, "typeck failed for {p}: {v:?}");
        }
        let snap = tyq::Snapshot::from_tcx(&chk.s.tcx);
        let (ents, pool) = (snap.ents(), snap.pool());
        let copy_impls = tyq::copy_impls(&prep.sworld, ents);
        let drop_adts = tyq::drop_adts(&prep.sworld, ents, &prep.facts.lifetimes);
        let (fn_calls, boxed) = Cx::fn_calls_and_boxed(&prep.facts);
        let tys = tyq::Tys {
            ents,
            pool,
            w: &prep.sworld,
            lifetimes: &prep.facts.lifetimes,
            boxed,
            copy_trait: prep.sworld.lang_def[concorde_ty::solve_cpu::consts::lk::COPY as usize - 1],
            copy_impls: &copy_impls,
            drop_adts: &drop_adts,
        };
        let ast = &world.corpus.parsed.ast;
        let ar = sig::Arena {
            head: ast.head.as_slice(),
            size: ast.size.as_slice(),
            payload: ast.payload.as_slice(),
            sym_static: prep.facts.sym_static,
            sym_anon: prep.facts.sym_anon,
            sym_self: sig::SYM_SELF,
        };
        let cx = Cx { tys, f: &prep.facts, w: &prep.sworld, ar, show: None, fn_calls, timing: false };
        let typed_arcs: Vec<Arc<TypedBody>> = typed.into_iter().map(Arc::new).collect();
        let which = vec![true; typed_arcs.len()];
        let (errs, _) = check_all(&cx, &typed_arcs, &which, 1);
        let must_reject = [
            "w122_bck::m_bevy_reflect::extract_if_local_elem_must_reject",
            "w122_bck::m_rustls::{impl#3}::borrowing_err_must_reject",
            "w122_bck::m_jaq::omitted_lt_adt_leak_must_reject",
            "w122_bck::m_combine::bad_ref_tuple_assoc_must_reject",
            "w122_bck::m_wit_parser::drop_with_ref_must_reject",
            "w122_bck::m_wasmparser::{impl#4}::peek_leak_must_reject",
            "w122_bck::m_wast::{impl#0}::resolve_func_bad_must_reject",
            "w122_bck::m_granit::chain_drain_local_ref_must_reject",
            "w122_bck::m_granit::parse_borrowed_str_must_reject",
            "w122_bck::m_granit::peek_borrowing_err_must_reject",
            "w122_bck::m_wit_map::deref_map_ref_after_drop_must_reject",
            "w122_bck::m_wit_map::store_map_ref_after_move_must_reject",
            "w122_bck::m_cpp_demangle::demangle_tuple_swap_leak_must_reject",
            "w122_bck::m_cpp_demangle::demangle_scope_leak_must_reject",
            "w122_bck::m_cpp_demangle::try_split_as_ref_map_head_must_reject",
            "w122_bck::m_ruff_ast::slice_find_map_leak_outer_ref_must_reject",
            "w122_bck::m_tree_sitter::{impl#1}::advance_borrowing_must_reject",
            "w122_bck::m_jiff_posix::{impl#1}::previous_transition_leak_offset_must_reject",
            "w122_bck::m_n0_error_macros::as_ref_map_deref_leak_must_reject",
            "w122_bck::m_n0_error_macros::as_ref_map_reborrow_leak_must_reject",
            "w122_bck::m_n0_error_macros::as_ref_map_clone_inner_local_must_reject",
            "w122_bck::m_jiff_strtime::{impl#0}::parse_keep_tm_alive_must_reject",
            "w122_bck::m_jiff_strtime::{impl#0}::parse_leak_tm_into_self_must_reject",
            "w122_bck::m_jiff_strtime::{impl#0}::parse_store_local_must_reject",
            "w122_bck::m_jiff_strtime::{impl#1}::parse_unified_must_reject",
            "w122_bck::m_jiff_strtime::{impl#2}::parse_outlives_must_reject",
            "w122_bck::m_postcard_core::mutate_data_while_slice_live_must_reject",
            "w122_bck::m_postcard_core::bad_err_leaking_outer_lt_must_reject",
            "w122_bck::m_postcard_core::bad_tied_trait_lt_must_reject",
            "w122_bck::m_postcard_core::take_bare_param_must_reject",
            "w122_bck::m_serde_untagged::mutate_backing_while_untagged_live_must_reject",
            "w122_bck::m_serde_untagged::bad_err_leaking_local_must_reject",
            "w122_bck::m_serde_untagged::bad_tied_trait_lt_must_reject",
            "w122_bck::m_serde_untagged::bad_outlives_bound_must_reject",
            "w122_bck::m_askama_parser::mutate_backing_str_while_ast_live_must_reject",
            "w122_bck::m_askama_parser::bad_return_state_lt_must_reject",
            "w122_bck::m_askama_parser::bad_reversed_outlives_must_reject",
            "w122_bck::m_askama_parser::bad_err_leaking_state_lt_must_reject",
            "w122_bck::m_askama_parser::bad_elided_outer_ref_must_reject",
            "w122_bck::m_libloading::write_through_deref_mut_ref_must_reject",
            "w122_bck::m_libloading::write_through_deref_value_must_reject",
            "w122_bck::m_aligned_vec::non_static_assoc_leak_must_reject",
            "w122_bck::m_aligned_vec::bare_static_ref_leak_must_reject",
            "w122_bck::m_roxmltree::{impl#1}::next_free_lt_must_reject",
            "w122_bck::m_roxmltree::leak_bound_ret_ref_must_reject",
            "w122_bck::m_roxmltree::leak_alias_ref_must_reject",
            "w122_bck::m_roxmltree::leak_alias_node_must_reject",
            "w122_bck::m_roxmltree::leak_inner_local_must_reject",
        ];
        let mut rejected = vec![];
        for be in &errs {
            let p = user_paths[be.index];
            if must_reject.contains(&p) {
                assert!(!be.errors.is_empty(), "soundness regression: {p} must fail borrowck!");
                rejected.push(p);
            } else {
                assert!(be.errors.is_empty(), "borrowck failed for {p}: {:?}", be.errors);
            }
        }
        assert_eq!(rejected.len(), must_reject.len(), "missing expected rejections: {rejected:?}");
    }
}
