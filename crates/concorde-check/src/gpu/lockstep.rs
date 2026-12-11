//! The check stage with the item rules on the GPU, at whole-build scale (`docs/TYPES.md`, "T4 on the GPU"):
//! `exec::run_typed` with every chunk's rounds split at the GPU.
//!
//! - **Workers** (CPU threads) each own a solver and keep up to `2 * window` chunks in flight, in two groups. A chunk
//!   lives on one worker (its types are in that worker's interner); new chunks are taken in order by whichever
//!   worker has room. The solver is swapped into a chunk's checker while the worker serves that chunk
//!   (`Solver::stand_in` holds its place otherwise).
//! - **A round of a group:** `Stepper::begin` for each of its chunks (the CPU drain, the live items), then the live
//!   items, the variables and binding modes of every chunk of the group go to the worker's slot for that group and
//!   are submitted to the GPU thread. While the GPU decides them the worker serves its other group. When the records
//!   are back, `Stepper::end` applies them in item order with the CPU fires and drains, and the group's next round
//!   begins.
//! - **The GPU thread** (the caller's) puts every submission that is ready into one command buffer: the three item
//!   kernels over each slot's items, slot by slot. Up to two buffers are in flight (`concorde_gpu::MAX_IN_FLIGHT`):
//!   submissions that arrive while one runs go into the next at once instead of waiting for it, and the buffers'
//!   completion handlers wake the thread.
//!
//! Results do not depend on which worker checks a chunk or on the interleaving of chunks on a worker's solver
//! (answers are a function of the goal: `check --sweep`), so they equal `run_typed`'s.

use super::driver::{Backend, Record, Stepper, Twin, WaveCx, prepare};
use super::flat::Statics;
use super::metal::ChunkD;
use super::out::{CPU, OUT_WORDS, Out};
use super::prof::{self, sp};
use super::resolve::{self, Pre};
pub use super::run::{no_def_digits, typed_text};
use super::slots::{self, Bye, Caps, Gpu, Nodes, Rep, Req, View};
pub use super::slots::{GpuStats, specs};
use crate::ast::Body;
use crate::cx::{Chk, Lang};
use crate::exec::{ChunkOut, TypedRun, check_chunk_cpu, chunks, finish_typed, part_of};
use crate::facts::Facts;
use crate::merge::Base;
use concorde_gpu::MAX_IN_FLIGHT;
use concorde_ty::solve_cpu::{Solver, Tcx, World};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::time::Instant;

/// Chunks per group of a worker (`CONCORDE_CHECK_GPU_WINDOW`).
pub const WINDOW: usize = 12;

#[derive(Clone, Copy, Debug)]
pub struct Opts {
    pub window: usize,
    /// Every record is also computed by the twin and compared (`Record::verify`).
    pub verify: bool,
    /// Command buffers in flight at most, 1 or 2 (`CONCORDE_CHECK_GPU_DEPTH`, default 2).
    pub depth: usize,
    /// A finished chunk's node types are resolved on the GPU (`gpu::resolve`) in its group's next command buffer
    /// before it retires (`CONCORDE_CHECK_GPU_RESOLVE`): 0 never, 1 while chunks keep coming (at the end of the work
    /// the round trip would only add latency), 2 always.
    pub resolve: u8,
}

impl Opts {
    pub fn from_env() -> Opts {
        let num = |k: &str| std::env::var(k).ok().and_then(|v| v.parse::<usize>().ok());
        let window = num("CONCORDE_CHECK_GPU_WINDOW").unwrap_or(WINDOW);
        let verify = std::env::var_os("CONCORDE_CHECK_GPU_VERIFY").is_some_and(|v| v == "1");
        let depth = num("CONCORDE_CHECK_GPU_DEPTH").unwrap_or(MAX_IN_FLIGHT);
        let resolve = num("CONCORDE_CHECK_GPU_RESOLVE").unwrap_or(0).min(2) as u8;
        Opts { window: window.max(1), verify, depth: depth.clamp(1, MAX_IN_FLIGHT), resolve }
    }
}

/// A chunk in flight on a worker.
struct Run<'w, 'a> {
    c: usize,
    chk: Chk<'w>,
    wave: WaveCx<'a>,
    step: Stepper,
    /// Where its items start in the slot of the round in flight (`None`: no items this round).
    at: Option<usize>,
    /// Finished and waiting for `chk_resolve`: the worker's delta length the GPU saw.
    res_delta: usize,
}

/// The worker's side of one slot: its view, and how much of the worker's type delta it holds.
struct Slot {
    id: usize,
    view: View,
    ed_len: usize,
    pd_len: usize,
    pending: bool,
}

struct Shared<'w, 'a> {
    f: &'w Facts,
    w: &'w World,
    base_tcx: &'a Tcx,
    lang: &'w Lang,
    st: &'a Statics,
    bodies: &'w [Body],
    cs: &'a [Vec<usize>],
    node_off: &'a [usize],
    body_off: &'a [usize],
    nodes: Nodes,
    next: &'a AtomicUsize,
    out: &'a Mutex<Vec<Option<ChunkOut>>>,
    panics: &'a AtomicUsize,
    opts: Opts,
}

/// The CPU drain inside a worker (`Stepper::begin`/`end` drain through a backend; fires come from the slot).
struct CpuDrain;

impl Backend for CpuDrain {
    fn drain(&mut self, chk: &mut Chk, rec: &mut Record) {
        Twin.drain(chk, rec)
    }
    fn fire(&mut self, _: &Chk, _: &super::driver::WaveCx, _: &[u32], _: &mut Record) -> Vec<Out> {
        unreachable!("the lockstep worker decides items through its slot")
    }
}

struct Worker<'w, 'a> {
    sh: &'a Shared<'w, 'a>,
    solver: Solver<'w>,
    runs: [Vec<Run<'w, 'a>>; 2],
    /// Finished chunks whose node types the slot's batch in flight resolves (`Opts::resolve`).
    parked: [Vec<Run<'w, 'a>>; 2],
    slots: [Slot; 2],
    tx: Sender<Req>,
    /// Replies per slot (a slot has at most one request outstanding).
    rx: [Receiver<Rep>; 2],
    rec: Record,
    wait_ms: f64,
    cpu_chunks: usize,
    /// Out of chunks to take.
    dry: bool,
}

impl<'w, 'a> Worker<'w, 'a> {
    fn ask(&self, g: usize, r: Req) -> Rep {
        self.tx.send(r).expect("GPU thread gone");
        self.rx[g].recv().expect("GPU thread gone")
    }

    /// Runs `f` on `run`'s checker with the worker's solver in it.
    fn with<R>(solver: &mut Solver<'w>, run: &mut Run<'w, 'a>, f: impl FnOnce(&mut Run<'w, 'a>) -> R) -> R {
        std::mem::swap(solver, &mut run.chk.s);
        let r = f(run);
        std::mem::swap(solver, &mut run.chk.s);
        r
    }

    /// Takes the next chunk (generation, flat tables, node tables uploaded). `None` when there is none.
    fn admit(&mut self) -> Option<Run<'w, 'a>> {
        let sh = self.sh;
        let c = sh.next.fetch_add(1, Ordering::Relaxed);
        if c >= sh.cs.len() {
            self.dry = true;
            return None;
        }
        let _p = prof::span(sp::ADMIT);
        let refs: Vec<&'w Body> = sh.cs[c].iter().map(|&i| &sh.bodies[i]).collect();
        let s = std::mem::replace(&mut self.solver, Solver::stand_in(sh.w));
        let mut chk = {
            let _p = prof::span(sp::SETUP);
            Chk::new(sh.f, sh.w, s, sh.lang, refs)
        };
        let ast = prepare(&mut chk);
        std::mem::swap(&mut self.solver, &mut chk.s);
        let wave = WaveCx { id: c as u64, ast, body_ret: chk.bi.iter().map(|b| b.ret).collect(), st: sh.st };
        // The chunk's node tables: written once, read by every later round.
        let _p = prof::span(sp::UPLOAD);
        let (no, n) = (sh.node_off[c], wave.ast.len());
        let a = &wave.ast;
        // SAFETY: chunk `c`'s node range belongs to this worker; the GPU reads it only in this chunk's rounds.
        unsafe {
            let dst = sh.nodes.ast.slice(10 * no, 10 * n);
            for g in 0..n {
                dst[10 * g..10 * g + 10].copy_from_slice(&[
                    a.kind[g],
                    a.flags[g],
                    a.payload[g],
                    a.size[g],
                    a.parent[g],
                    a.res[g],
                    a.rest[g],
                    a.lit[g],
                    a.litval[g],
                    a.lit_ty[g],
                ]);
            }
            sh.nodes.ty.slice(no, n).copy_from_slice(&chk.ty[..n]);
            sh.nodes.pexp.slice(no, n).copy_from_slice(&chk.pexp[..n]);
            sh.nodes.body_ret.slice(sh.body_off[c], wave.body_ret.len()).copy_from_slice(&wave.body_ret);
        }
        Some(Run { c, chk, wave, step: Stepper::new(), at: None, res_delta: 0 })
    }

    /// The chunk is done: its results, exported from the worker's interner. `gpu`: its node types were resolved by the
    /// batch that just completed (`gpu::resolve`).
    fn retire(&mut self, mut run: Run<'w, 'a>, gpu: bool) {
        let _p = prof::span(sp::RETIRE);
        let sh = self.sh;
        let base = Base::of(sh.base_tcx);
        let idx = sh.cs[run.c].clone();
        let (no, n) = (sh.node_off[run.c], run.wave.ast.len());
        // SAFETY: the batch that resolved the chunk is complete; its node range belongs to this worker.
        let pre = gpu.then(|| unsafe { Pre { ty: sh.nodes.rty.slice(no, n), pexp: sh.nodes.rpe.slice(no, n) } });
        if let Some(p) = &pre {
            let nb = sh.base_tcx.ents.len();
            let tcx = &self.solver.tcx;
            let v =
                resolve::View { eb: &sh.base_tcx.ents, ed: &tcx.ents[nb..nb + run.res_delta], ivar: &run.chk.inf.ivar };
            resolve::tally(&mut self.rec, &v, &run.chk.ty[..n], &run.chk.pexp[..n], p, sh.opts.verify);
        }
        let part = Self::with(&mut self.solver, &mut run, |r| part_of(&mut r.chk, &idx, base, pre.as_ref()));
        let st = run.chk.stats.clone();
        sh.out.lock().unwrap()[run.c] = Some((vec![part], st));
    }

    /// A solver panic: the worker's interner may be inconsistent and every chunk in flight holds its types, so all
    /// of them are checked again on the CPU path, and the worker starts over with a fresh solver.
    fn poisoned(&mut self, extra: Vec<usize>) {
        let sh = self.sh;
        for g in 0..2 {
            if self.slots[g].pending {
                let _ = self.rx[g].recv();
                self.slots[g].pending = false;
            }
            self.slots[g].ed_len = 0;
            self.slots[g].pd_len = 0;
        }
        let mut redo: Vec<usize> =
            self.runs.iter_mut().chain(self.parked.iter_mut()).flat_map(|v| v.drain(..)).map(|r| r.c).collect();
        redo.extend(extra);
        super::t3probe::collect(&mut self.solver);
        self.solver = Solver::new(sh.w, sh.base_tcx.clone());
        super::t3probe::attach(&mut self.solver);
        let mut s = None;
        for c in redo {
            let o = check_chunk_cpu(sh.f, sh.w, sh.base_tcx, None, sh.lang, sh.bodies, &mut s, &sh.cs[c], sh.panics);
            sh.out.lock().unwrap()[c] = Some(o);
            self.cpu_chunks += 1;
        }
    }

    /// Finishes group `g`'s round in flight with its records (if any), then begins the next round of each of its
    /// chunks (retiring finished ones, taking new ones) and submits their items. Returns false on a solver panic
    /// (the worker has been reset).
    fn advance(&mut self, g: usize) -> bool {
        let mut gpu_ok = true;
        if self.slots[g].pending {
            let t = Instant::now();
            let _p = prof::span(sp::WAIT);
            match self.rx[g].recv().expect("GPU thread gone") {
                Rep::Done => {}
                Rep::Failed(_) => gpu_ok = false,
                Rep::View(_) => unreachable!(),
            }
            self.wait_ms += t.elapsed().as_secs_f64() * 1e3;
            self.slots[g].pending = false;
        }
        for run in std::mem::take(&mut self.parked[g]) {
            self.retire(run, gpu_ok);
        }
        let view = self.slots[g].view;
        let verify = self.sh.opts.verify;
        let mut runs = std::mem::take(&mut self.runs[g]);
        let mut rec = std::mem::take(&mut self.rec);
        // End the round in flight (records from the GPU; from the twin if the GPU failed).
        let mut failed = None;
        for (k, run) in runs.iter_mut().enumerate() {
            let Some(at) = run.at.take() else { continue };
            let n = run.step.live.len();
            let outs: Vec<Out> = if gpu_ok {
                // SAFETY: the slot's batch is complete and only this worker uses the slot.
                let words = unsafe { view.outs.slice(OUT_WORDS * at, OUT_WORDS * n) };
                words.as_chunks::<OUT_WORDS>().0.iter().map(|&w| Out { w }).collect()
            } else {
                rec.gpu_fallbacks += 1;
                Self::with(&mut self.solver, run, |r| Twin.fire(&r.chk, &r.wave, &r.step.live, &mut Record::default()))
            };
            let ok = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                Self::with(&mut self.solver, run, |r| {
                    if verify && gpu_ok {
                        let twin = Twin.fire(&r.chk, &r.wave, &r.step.live, &mut Record::default());
                        rec.verify[0] += n as u64;
                        for (a, b) in outs.iter().zip(&twin) {
                            let same = a.verdict() == b.verdict() && (a.verdict() == CPU || a == b);
                            rec.verify[1] += !same as u64;
                        }
                    }
                    r.step.end(&mut r.chk, &r.wave, &outs, &mut CpuDrain, &mut rec);
                })
            }));
            if ok.is_err() {
                failed = Some(k);
                break;
            }
        }
        if let Some(k) = failed {
            let c = runs.remove(k).c;
            self.rec = rec;
            self.runs[g] = runs;
            self.poisoned(vec![c]);
            return false;
        }
        // Begin the next round of every chunk of the group; chunks without live items run their rounds on the spot.
        let mut keep = Vec::with_capacity(runs.len());
        let mut park = vec![];
        let mut queue: std::collections::VecDeque<Run> = runs.into();
        while keep.len() < self.sh.opts.window {
            let mut run = match queue.pop_front() {
                Some(r) => r,
                None if !self.dry => match self.admit() {
                    Some(r) => r,
                    None => break,
                },
                None => break,
            };
            let ok = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                Self::with(&mut self.solver, &mut run, |r| {
                    loop {
                        if r.step.finished {
                            return true;
                        }
                        r.step.begin(&mut r.chk, &mut CpuDrain, &mut rec);
                        if !r.step.live.is_empty() {
                            return false;
                        }
                        r.step.end(&mut r.chk, &r.wave, &[], &mut CpuDrain, &mut rec);
                    }
                })
            }));
            match ok {
                // The group's next batch resolves a finished chunk's node types (`Opts::resolve`).
                Ok(true) if self.sh.opts.resolve == 2 || (self.sh.opts.resolve == 1 && !self.dry) => park.push(run),
                Ok(true) => self.retire(run, false),
                Ok(false) => keep.push(run),
                Err(_) => {
                    let c = run.c;
                    self.rec = rec;
                    self.runs[g] = keep.into_iter().chain(queue).chain(park).collect();
                    self.poisoned(vec![c]);
                    return false;
                }
            }
        }
        debug_assert!(queue.is_empty());
        self.rec = rec;
        self.runs[g] = keep;
        self.parked[g] = park;
        self.submit(g);
        true
    }

    /// Writes group `g`'s live items, variables, binding modes and the worker's new types into slot `g` and submits.
    fn submit(&mut self, g: usize) {
        let _p = prof::span(sp::SUBMIT);
        let sh = self.sh;
        let runs = &self.runs[g];
        let parked = &self.parked[g];
        if runs.is_empty() && parked.is_empty() {
            return;
        }
        let nb = sh.base_tcx.ents.len();
        let pbl = sh.base_tcx.pool.len();
        let tcx = &self.solver.tcx;
        let need = Caps {
            items: runs.iter().map(|r| r.step.live.len()).sum(),
            chunks: runs.len() + parked.len(),
            ivar: runs.iter().chain(parked).map(|r| r.chk.inf.ivar.len()).sum(),
            ed: tcx.ents.len() - nb,
            pd: tcx.pool.len() - pbl,
        };
        if !self.slots[g].view.caps.covers(&need) {
            let sl = &self.slots[g];
            let (id, ed, pd) = (sl.id, sl.ed_len, sl.pd_len);
            match self.ask(g, Req::Grow { slot: id, need, ed, pd }) {
                Rep::View(v) => self.slots[g].view = v,
                Rep::Failed(e) => panic!("GPU slot allocation: {e}"),
                Rep::Done => unreachable!(),
            }
        }
        let tcx = &self.solver.tcx;
        let slot = &mut self.slots[g];
        let v = slot.view;
        // SAFETY: the slot is idle (its last batch completed) and belongs to this worker.
        unsafe {
            // The worker's new types since this slot's last submission (the interner only appends).
            v.ed.slice(slot.ed_len, need.ed - slot.ed_len).copy_from_slice(&tcx.ents[nb + slot.ed_len..]);
            v.pd.slice(slot.pd_len, need.pd - slot.pd_len).copy_from_slice(&tcx.pool[pbl + slot.pd_len..]);
        }
        slot.ed_len = need.ed;
        slot.pd_len = need.pd;
        let (mut at, mut var_at) = (0usize, 0usize);
        let mut descs = Vec::with_capacity(runs.len());
        let runs = &mut self.runs[g];
        for (ci, run) in runs.iter_mut().enumerate() {
            let chk = &run.chk;
            let (n, nv, live) = (run.wave.ast.len(), chk.inf.ivar.len(), &run.step.live);
            let no = sh.node_off[run.c];
            // SAFETY: as above; the chunk's node range belongs to this worker.
            unsafe {
                v.ivar.slice(var_at, nv).copy_from_slice(&chk.inf.ivar);
                sh.nodes.bm.slice(no, n).copy_from_slice(&chk.bm[..n]);
                let it = v.items.slice(8 * at, 8 * live.len());
                for (j, &i) in live.iter().enumerate() {
                    let p = chk.pend[i as usize];
                    it[8 * j..8 * j + 8].copy_from_slice(&[p.kind as u32, p.body, p.node, p.a, p.b, p.c, ci as u32, 0]);
                }
            }
            descs.push(ChunkD {
                node_off: no as u32,
                n_nodes: n as u32,
                var_off: var_at as u32,
                n_vars: nv as u32,
                body_off: sh.body_off[run.c] as u32,
                n_bodies: chk.bi.len() as u32,
                ent_off: 0,
                n_delta: need.ed as u32,
                pool_off: 0,
                pool_dlen: need.pd as u32,
                phase: chk.phase as u32,
                ..Default::default()
            });
            run.at = Some(at);
            at += live.len();
            var_at += nv;
        }
        let n_chunks = descs.len();
        let mut res = vec![];
        for run in self.parked[g].iter_mut() {
            let (n, nv) = (run.wave.ast.len(), run.chk.inf.ivar.len());
            // SAFETY: as above.
            unsafe { v.ivar.slice(var_at, nv).copy_from_slice(&run.chk.inf.ivar) };
            res.push((descs.len() as u32, n as u32));
            descs.push(ChunkD {
                node_off: sh.node_off[run.c] as u32,
                n_nodes: n as u32,
                var_off: var_at as u32,
                n_vars: nv as u32,
                n_delta: need.ed as u32,
                ..Default::default()
            });
            run.res_delta = need.ed;
            var_at += nv;
        }
        // SAFETY: as above.
        unsafe { v.chunks.slice(0, descs.len()).copy_from_slice(&descs) };
        let slot = &mut self.slots[g];
        self.tx.send(Req::Submit { slot: slot.id, n_items: at, n_chunks, res }).expect("GPU thread gone");
        slot.pending = true;
    }

    fn run(&mut self) {
        loop {
            for g in 0..2 {
                while !self.advance(g) {}
            }
            if self.dry && self.runs.iter().chain(&self.parked).all(|r| r.is_empty()) {
                break;
            }
        }
    }
}

/// `exec::run_typed` with the item rules on the GPU. When the GPU cannot be set up, the bodies come back with the
/// error (the caller checks them on the CPU); a GPU error later only moves the remaining rounds to the CPU.
#[allow(clippy::too_many_arguments)]
pub fn run_typed_gpu(
    f: &Facts,
    w: &World,
    tcx: &mut Tcx,
    bodies: Vec<Body>,
    threads: usize,
    max_nodes: usize,
    max_bodies: usize,
    opts: Opts,
) -> Result<(TypedRun, Record, GpuStats), (Vec<Body>, String)> {
    let _ = prof::enabled();
    let t0 = Instant::now();
    let lang = Lang::new(f);
    let st = Statics::new(f, w, &lang);
    if std::env::var_os("CONCORDE_CHECK_GPU_TRACE").is_some() {
        eprintln!("[lockstep] statics {:.1} ms", t0.elapsed().as_secs_f64() * 1e3);
    }
    let cs = chunks(&bodies, max_nodes, max_bodies);
    let threads = threads.clamp(1, cs.len().max(1));
    let (mut node_off, mut body_off) = (Vec::with_capacity(cs.len()), Vec::with_capacity(cs.len()));
    let (mut nn, mut nb) = (0usize, 0usize);
    for c in &cs {
        node_off.push(nn);
        body_off.push(nb);
        nn += c.iter().map(|&i| bodies[i].len()).sum::<usize>();
        nb += c.len();
    }
    let w0 = opts.window;
    let caps = Caps { items: w0 * 512, chunks: w0, ivar: w0 * 4096, ed: 1 << 15, pd: 1 << 16 };
    let mut gpu = match Gpu::new(tcx, &st, nn, nb, 2 * threads, caps) {
        Ok(g) => g,
        Err(e) => return Err((bodies, e)),
    };
    let mut gs = GpuStats { setup_ms: t0.elapsed().as_secs_f64() * 1e3, ..Default::default() };
    let nodes = gpu.nodes();
    let out: Mutex<Vec<Option<ChunkOut>>> = Mutex::new((0..cs.len()).map(|_| None).collect());
    let next = AtomicUsize::new(0);
    let panics = AtomicUsize::new(0);
    let recs: Mutex<Vec<(Record, f64, f64, usize)>> = Mutex::new(vec![]);
    let t1 = Instant::now();
    let mut err = None;
    {
        let shared: &Tcx = tcx;
        let sh = Shared {
            f,
            w,
            base_tcx: shared,
            lang: &lang,
            st: &st,
            bodies: &bodies,
            cs: &cs,
            node_off: &node_off,
            body_off: &body_off,
            nodes,
            next: &next,
            out: &out,
            panics: &panics,
            opts,
        };
        let (req_tx, req_rx) = channel::<Req>();
        let mut rep_tx = vec![];
        let views: Vec<View> = gpu.slots.iter_mut().map(|s| s.view()).collect();
        std::thread::scope(|sc| {
            for wi in 0..threads {
                let (tx0, rx0) = channel::<Rep>();
                let (tx1, rx1) = channel::<Rep>();
                rep_tx.push(tx0);
                rep_tx.push(tx1);
                let req_tx = req_tx.clone();
                let (sh, recs) = (&sh, &recs);
                let slot =
                    |g: usize| Slot { id: 2 * wi + g, view: views[2 * wi + g], ed_len: 0, pd_len: 0, pending: false };
                let slots = [slot(0), slot(1)];
                std::thread::Builder::new()
                    .stack_size(256 << 20)
                    .spawn_scoped(sc, move || {
                        let _bye = Bye(req_tx.clone());
                        let mut wk = Worker {
                            sh,
                            solver: Solver::new(sh.w, sh.base_tcx.clone()),
                            runs: [vec![], vec![]],
                            parked: [vec![], vec![]],
                            slots,
                            tx: req_tx,
                            rx: [rx0, rx1],
                            rec: Record::default(),
                            wait_ms: 0.0,
                            cpu_chunks: 0,
                            dry: false,
                        };
                        super::t3probe::attach(&mut wk.solver);
                        let t = Instant::now();
                        {
                            let _p = prof::span(sp::WORKER);
                            wk.run();
                        }
                        let busy = t.elapsed().as_secs_f64() * 1e3 - wk.wait_ms;
                        super::t3probe::collect(&mut wk.solver);
                        prof::flush();
                        recs.lock().unwrap().push((std::mem::take(&mut wk.rec), wk.wait_ms, busy, wk.cpu_chunks));
                    })
                    .expect("checker thread");
            }
            slots::serve(&mut gpu, &req_rx, &req_tx, &rep_tx, threads, opts.depth, &mut gs, &mut err);
        });
    }
    gs.error = err;
    let check_ms = t1.elapsed().as_secs_f64() * 1e3;
    let mut rec = Record::default();
    for (r, wait, busy, cpu) in recs.into_inner().unwrap() {
        rec.merge(&r);
        gs.wait_ms += wait;
        gs.cpu_ms += busy;
        gs.cpu_chunks += cpu;
    }
    rec.gpu_ms = gs.gpu_ms;
    rec.batches = gs.cmd_buffers;
    if opts.resolve > 0 && (opts.verify || std::env::var_os("CONCORDE_CHECK_GPU_TRACE").is_some()) {
        let [on, cpu, diff] = rec.resolve;
        eprintln!("[lockstep] resolve: {on} node types on the GPU, {cpu} on the CPU path, {diff} differ from the twin");
    }
    let all: Vec<ChunkOut> = out.into_inner().unwrap().into_iter().map(|s| s.expect("chunk not checked")).collect();
    let tr = finish_typed(w, tcx, bodies, all, threads, check_ms, gs.setup_ms, panics.load(Ordering::Relaxed));
    if super::t3probe::enabled() {
        eprint!("{}", super::t3probe::report(&super::t3probe::take(), lang.deref_target));
    }
    if prof::enabled() {
        eprint!("[check] lockstep {}", prof::take().report());
    }
    Ok((tr, rec, gs))
}
