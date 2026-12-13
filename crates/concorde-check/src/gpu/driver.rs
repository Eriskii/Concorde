//! The hybrid round loop: `Chk::run` with the drains and the decidable items moved to a backend (the GPU, or its CPU
//! twin), and `Chk::fire` for everything else. Within a round every item is decided against the round's snapshot, and
//! the host applies the records in item order, interleaved with the CPU fires, so the outcome is the CPU checker's.
//!
//! Two CPU effects cross items inside a round: a pattern item sets its sub-patterns' binding modes immediately, and
//! a later sub-pattern item sees them in the same round; and a CPU fire may drain its body's queued pairs
//! (`Infer::drain_own`: a coercion meeting an unknown target), which later items of that body see. A kernel decided
//! those items against the old state, so the host decides them again (with the twin rule).

use super::flat::{FlatAst, Statics};
use super::out::{self, CPU, DONE, Out};
use super::prof;
use super::rules;
use super::tys::{Fuel, Snap, Tys};
use super::unify::DrainOut;
use crate::cx::{Chk, pk};
use crate::fire::Fire;
use crate::round::MAX_ROUNDS;

/// Where the drains and the item rules run.
pub trait Backend {
    /// Applies `chk.inf.eqs` to `chk.inf.ivar` (the CPU's `Infer::drain`); deferred pairs go to `chk.inf.deferred`.
    fn drain(&mut self, chk: &mut Chk, rec: &mut Record);
    /// One record per item of `live`, decided against the current state.
    fn fire(&mut self, chk: &Chk, w: &WaveCx, live: &[u32], rec: &mut Record) -> Vec<Out>;
    /// The worker replaced its solver (after a panic): types the backend copied from the old interner are stale.
    fn new_solver(&mut self) {}
    /// Called once when the worker that owns the backend is done.
    fn finish(&mut self, _rec: &mut Record) {}
}

static WAVE_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The per-chunk tables the rules read besides `Chk` itself.
pub struct WaveCx<'a> {
    /// Distinct per chunk run (a backend keeps the chunk's nodes uploaded while it stays the same).
    pub id: u64,
    pub ast: FlatAst,
    pub body_ret: Vec<u32>,
    pub st: &'a Statics,
}

/// What the hybrid loop saw: verdicts per item kind, re-decided patterns, the maxima that size the kernels' fuel.
#[derive(Default, Clone, Debug)]
pub struct Record {
    /// `[kind][verdict]`: kernel `WAIT`, `DONE`, `CPU`.
    pub verdicts: [[u64; 3]; 21],
    pub redecided: u64,
    pub rounds: u64,
    pub drains: u64,
    pub max_item_iters: u32,
    pub max_drain_steps: u64,
    pub max_stack: usize,
    pub max_occurs: usize,
    pub max_chain: u32,
    pub max_vars: usize,
    pub max_live: usize,
    pub gpu_ms: f64,
    pub batches: u64,
    /// GPU time of the drains alone, and their number of steps on the GPU.
    pub gpu_drain_ms: f64,
    pub gpu_drain_steps: u64,
    /// GPU drains redone on the CPU (a status word was set).
    pub gpu_fallbacks: u64,
    /// GPU against the twin, when verified: items and drains compared, and how many differed.
    pub verify: [u64; 4],
    /// Node types of finished chunks resolved on the GPU (`gpu::resolve`), sent to the CPU path, and (verified)
    /// differing from the twin.
    pub resolve: [u64; 3],
}

impl Record {
    pub fn merge(&mut self, o: &Record) {
        for k in 0..21 {
            for v in 0..3 {
                self.verdicts[k][v] += o.verdicts[k][v];
            }
        }
        self.redecided += o.redecided;
        self.rounds += o.rounds;
        self.drains += o.drains;
        self.max_item_iters = self.max_item_iters.max(o.max_item_iters);
        self.max_drain_steps = self.max_drain_steps.max(o.max_drain_steps);
        self.max_stack = self.max_stack.max(o.max_stack);
        self.max_occurs = self.max_occurs.max(o.max_occurs);
        self.max_chain = self.max_chain.max(o.max_chain);
        self.max_vars = self.max_vars.max(o.max_vars);
        self.max_live = self.max_live.max(o.max_live);
        self.gpu_ms += o.gpu_ms;
        self.batches += o.batches;
        self.gpu_drain_ms += o.gpu_drain_ms;
        self.gpu_drain_steps += o.gpu_drain_steps;
        for k in 0..3 {
            self.resolve[k] += o.resolve[k];
        }
        self.gpu_fallbacks += o.gpu_fallbacks;
        for i in 0..4 {
            self.verify[i] += o.verify[i];
        }
    }

    pub fn report(&self) -> String {
        let (mut w, mut d, mut c) = (0u64, 0u64, 0u64);
        let mut per = vec![];
        for k in 1..21 {
            let v = self.verdicts[k];
            if v.iter().sum::<u64>() == 0 {
                continue;
            }
            w += v[0];
            d += v[1];
            c += v[2];
            per.push(format!("{} {}/{}/{}", pk::NAMES[k], v[1], v[0], v[2]));
        }
        let all = (w + d + c).max(1);
        format!(
            "item attempts {}: kernel decided {:.1}% ({} done, {} wait), CPU path {} ({:.1}%); re-decided patterns {}\n  \
             per kind done/wait/cpu: {}\n  rounds {}, drains {}, maxima: item loop iterations {}, drain steps {}, \
             stack {}, occurs stack {}, chain {}, variables {}, live items {}\n  GPU: {} batches, {:.1} ms ({:.1} ms in drains of {} steps), {} drains \
             redone on the CPU; verified against the twin: {} items ({} differ), {} drains ({} differ)",
            all,
            100.0 * (w + d) as f64 / all as f64,
            d,
            w,
            c,
            100.0 * c as f64 / all as f64,
            self.redecided,
            per.join(", "),
            self.rounds,
            self.drains,
            self.max_item_iters,
            self.max_drain_steps,
            self.max_stack,
            self.max_occurs,
            self.max_chain,
            self.max_vars,
            self.max_live,
            self.batches,
            self.gpu_ms,
            self.gpu_drain_ms,
            self.gpu_drain_steps,
            self.gpu_fallbacks,
            self.verify[0],
            self.verify[1],
            self.verify[2],
            self.verify[3]
        )
    }
}

/// The CPU twin of the kernels.
#[derive(Default)]
pub struct Twin;

pub fn snap<'a>(chk: &'a Chk, w: &'a WaveCx) -> Snap<'a> {
    Snap {
        tys: Tys { ents: &chk.s.tcx.ents, pool: &chk.s.tcx.pool },
        ivar: &chk.inf.ivar,
        ty: &chk.ty,
        pexp: &chk.pexp,
        bm: &chk.bm,
        ast: &w.ast,
        st: w.st,
        body_ret: &w.body_ret,
        phase: chk.phase,
    }
}

/// Folds one drain's counters into the chunk's (`Infer::drain` keeps the same ones).
pub fn note_drain(chk: &mut Chk, o: &DrainOut, rec: &mut Record) {
    let st = &mut chk.inf.st;
    st.passes += 1;
    st.steps += o.steps;
    st.mismatches += o.mismatches;
    st.max_chain = st.max_chain.max(o.max_chain);
    st.max_pass_len = st.max_pass_len.max(o.steps);
    if o.budget_hit {
        st.budget_hits += 1;
    }
    chk.inf.deferred.extend_from_slice(&o.deferred);
    rec.drains += 1;
    rec.max_drain_steps = rec.max_drain_steps.max(o.steps);
    rec.max_stack = rec.max_stack.max(o.max_stack);
    rec.max_occurs = rec.max_occurs.max(o.max_occurs);
    rec.max_chain = rec.max_chain.max(o.max_chain);
}

impl Backend for Twin {
    /// `Infer::drain` itself: the kernel-shaped drain (`unify::drain`, `chk_drain`) predates const variables.
    fn drain(&mut self, chk: &mut Chk, rec: &mut Record) {
        let _p = prof::span(prof::sp::DRAIN);
        chk.inf.drain(&mut chk.s.tcx);
        rec.drains += 1;
    }

    fn fire(&mut self, chk: &Chk, w: &WaveCx, live: &[u32], rec: &mut Record) -> Vec<Out> {
        let s = snap(chk, w);
        live.iter()
            .map(|&i| {
                let mut f = Fuel::default();
                let o = rules::fire_with(&s, &chk.pend[i as usize], &mut f);
                rec.max_item_iters = rec.max_item_iters.max(f.iters);
                o
            })
            .collect()
    }
}

/// `Chk::run`'s rounds and fallback phases as a state machine, so a caller can hold many chunks between the two
/// halves of a round: `begin` drains and lists the live items (the GPU decides them against the state right after
/// it), `end` applies their records in item order with the CPU fires, drains, and moves on to the next round, the next
/// phase, or the end of the chunk.
pub struct Stepper {
    /// Rounds run in the current phase.
    r: usize,
    total: usize,
    /// The live items of the round begun last, in order.
    pub live: Vec<u32>,
    n_live: u32,
    len: usize,
    bm0: Vec<u8>,
    pub finished: bool,
}

/// Item kinds whose CPU rule changed in a way the kernels do not decide yet: their records are ignored and the CPU rule
/// fires. Empty after the M2 rules were ported (`docs/TYPES.md`, "Equality after M2"); since the M4 rules (struct
/// unsizing, tuple elements as coercion sites, `.0` only on tuple structs: "Rules changed since the lockstep kernels",
/// 22-30) coercions and tuple fields again (on core's selection, 90 bodies differed from `exec::run` without them).
pub const STALE: [u8; 2] = [pk::COERCE, pk::TUPLE_FIELD];

impl Stepper {
    /// After `gen_all`: phase 0, no round begun.
    pub fn new() -> Stepper {
        Stepper { r: 0, total: 0, live: vec![], n_live: 0, len: 0, bm0: vec![], finished: false }
    }

    /// Starts a round: drains (on the CPU, the kernel-shaped drain) and lists the live items.
    pub fn begin(&mut self, chk: &mut Chk, be: &mut dyn Backend, rec: &mut Record) {
        let _p = prof::span(prof::sp::BEGIN);
        debug_assert!(!self.finished && self.r < MAX_ROUNDS);
        be.drain(chk, rec);
        self.live.clear();
        self.live.extend((0..chk.pend.len() as u32).filter(|&i| chk.pend[i as usize].alive));
        self.n_live = self.live.len() as u32;
        chk.stats.max_pending = chk.stats.max_pending.max(self.n_live);
        prof::round(chk.phase, self.n_live);
        rec.max_live = rec.max_live.max(self.live.len());
        self.len = chk.pend.len();
        self.bm0.clear();
        self.bm0.extend_from_slice(&chk.bm);
    }

    /// Finishes the round begun last with one record per live item.
    pub fn end(&mut self, chk: &mut Chk, w: &WaveCx, outs: &[Out], be: &mut dyn Backend, rec: &mut Record) {
        let _p = prof::span(prof::sp::END);
        let mut fired = 0u32;
        // Bodies whose queued pairs a CPU fire drained in this round (`Infer::drain_own`): their later items were
        // decided against a state that no longer holds.
        let mut drained: Vec<u32> = vec![];
        for (j, &i) in self.live.iter().enumerate() {
            let i = i as usize;
            let p = chk.pend[i];
            let mut o = outs[j];
            if STALE.contains(&p.kind) {
                o.cpu();
            }
            if o.verdict() != CPU
                && (p.kind == pk::PAT && chk.bm[p.node as usize] != self.bm0[p.node as usize]
                    || drained.contains(&p.body))
            {
                o = rules::fire(&snap(chk, w), &p);
                rec.redecided += 1;
            }
            rec.verdicts[p.kind as usize][o.verdict() as usize] += 1;
            let done = if o.verdict() == CPU {
                let n = chk.inf.own_drains;
                let d = chk.fire(i) == Fire::Done;
                if chk.inf.own_drains != n && !drained.contains(&p.body) {
                    drained.push(p.body);
                }
                d
            } else {
                out::apply(chk, i, &o);
                o.verdict() == DONE
            };
            if done {
                chk.pend[i].alive = false;
                fired += 1;
            }
        }
        let new_items = chk.pend.len() > self.len;
        be.drain(chk, rec);
        chk.deferred_unify();
        be.drain(chk, rec);
        chk.stats.pending_per_round.push(self.n_live);
        chk.stats.fired_per_round.push(fired);
        self.r += 1;
        rec.rounds += 1;
        let stop = (fired == 0 && !new_items) || self.n_live == 0 || self.r >= MAX_ROUNDS;
        if !stop {
            return;
        }
        if self.r >= MAX_ROUNDS {
            chk.stats.budget_overflow = true;
        }
        self.total += self.r;
        match chk.phase {
            0 => {
                chk.stats.rounds = self.r;
                chk.phase = 1;
                chk.pat_hold = true;
            }
            1 if chk.pat_hold => chk.pat_hold = false,
            1 => {
                chk.fallback();
                chk.phase = 2;
            }
            _ => {
                self.finish(chk, rec);
                return;
            }
        }
        self.r = 0;
    }

    fn finish(&mut self, chk: &mut Chk, rec: &mut Record) {
        self.finished = true;
        chk.stats.fallback_phases = 2;
        chk.stats.rounds_total = self.total;
        chk.settle_consts();
        for p in &chk.pend {
            if p.alive {
                chk.stats.stuck[p.kind as usize] += 1;
            }
        }
        chk.analyze_captures();
        rec.max_vars = rec.max_vars.max(chk.inf.ivar.len());
        let s = &chk.inf.st;
        chk.stats.unify_steps = s.steps;
        chk.stats.unify_passes = s.passes;
        chk.stats.max_chain = s.max_chain;
        chk.stats.max_pass_len = s.max_pass_len;
        chk.stats.mismatches += s.mismatches;
        if s.budget_hits > 0 {
            chk.stats.budget_overflow = true;
        }
    }
}

impl Default for Stepper {
    fn default() -> Self {
        Stepper::new()
    }
}

/// `gen_all` and the chunk's flat tables (what `Chk::run` does before its rounds).
pub fn prepare(chk: &mut Chk) -> FlatAst {
    prof::chunk();
    {
        let _p = prof::span(prof::sp::OPAQUE);
        chk.define_opaque_returns();
    }
    {
        let _p = prof::span(prof::sp::GEN);
        chk.gen_all();
    }
    let _p = prof::span(prof::sp::FLAT);
    let mut ast = FlatAst::default();
    for b in &chk.bodies {
        ast.push_body(chk.f, b);
    }
    ast
}

/// `Chk::run` with the hybrid rounds.
pub fn run_chunk(chk: &mut Chk, st: &Statics, be: &mut dyn Backend, rec: &mut Record) {
    let ast = prepare(chk);
    let id = WAVE_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let w = WaveCx { id, ast, body_ret: chk.bi.iter().map(|b| b.ret).collect(), st };
    let mut s = Stepper::new();
    while !s.finished {
        s.begin(chk, be, rec);
        let outs = if s.live.is_empty() { vec![] } else { be.fire(chk, &w, &s.live, rec) };
        s.end(chk, &w, &outs, be, rec);
    }
}
