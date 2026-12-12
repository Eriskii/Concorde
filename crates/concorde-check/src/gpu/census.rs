//! What a GPU-resident round has to reproduce, measured on the CPU path (`ECHK_CENSUS=1`; docs/TYPES.md, "The
//! GPU-resident round"). Off by default; on, every chunk of `exec::run` / `run_typed` records:
//!
//! - its rounds per phase, and per body the last round of phase 0 in which one of its items finished;
//! - per round, how the kernels' twin rule (`rules::fire_with`, against the state just before the CPU fires the item)
//!   would decide each live item: `WAIT`, `DONE`, or `CPU` (the rule would intern, ask the solver, or report), and
//!   whether the round had any `CPU` item at all;
//! - whether inference variables cross bodies: at the chunk's end, every bound variable's binding is walked and the
//!   bodies of the variables in it compared with the variable's own (fresh variables belong to the body whose item or
//!   generation made them);
//! - every drain's steps per body (a pair belongs to the body of the first variable in it, the pairs a step pushes to
//!   its own), so the longest serial chain of a per-body drain is known;
//! - fresh variables and new interner entries per chunk.
//!
//! The counters are thread-local and merged by `flush` (each worker, when it ends); `report` prints them.

use super::flat::{FlatAst, Statics};
use super::out::CPU;
use super::tys::Fuel;
use crate::cx::{Chk, Pending, pk};
use crate::dbg;
use crate::infer::Infer;
use concorde_ty::consts::{CONST_TAG, NONE, UNSET, tf};
use concorde_ty::solve_cpu::Tcx;
use std::cell::RefCell;
use std::sync::{Mutex, OnceLock};

pub fn enabled() -> bool {
    dbg::on(dbg::CENSUS)
}

/// The per-chunk state the census keeps beside a checker.
pub struct ChunkCensus {
    ast: FlatAst,
    round: u32,
    /// Phase-0 round in which an item of each body last finished.
    body_last: Vec<u32>,
    rounds: [u32; 3],
    /// Twin verdicts of the round in progress: `[wait, done, cpu]`.
    cur: [u32; 3],
    ents0: usize,
    /// Per body: the item kinds that had a `CPU` verdict, and its item attempts.
    body_cpu: Vec<u32>,
    body_attempts: Vec<u32>,
}

/// Variable ownership and drain accounting inside `Infer` (census only).
#[derive(Default)]
pub struct InferCensus {
    /// Body of every variable (`NONE`: made outside any body's generation or item).
    pub owner: Vec<u32>,
    pub cur_body: u32,
}

#[derive(Default, Clone)]
pub struct Totals {
    pub chunks: u64,
    pub bodies: u64,
    /// Rounds per chunk `[phase 0, 1, 2]`.
    pub chunk_rounds: Vec<[u32; 3]>,
    /// Per body: last phase-0 round with a finished item; per chunk: phase-0 rounds (to compare).
    pub body_last_hist: Vec<u64>,
    /// `[kind][wait, done, cpu]` over all attempts.
    pub verdicts: [[u64; 3]; 21],
    pub rounds: u64,
    pub rounds_without_cpu: u64,
    /// Rounds by the number of `CPU` items in them: 0, 1, 2-3, 4-7, .., 512+.
    pub cpu_per_round: [u64; 11],
    pub bound_vars: u64,
    pub cross_body: u64,
    pub ownerless: u64,
    pub drains: u64,
    pub drain_steps: u64,
    /// Steps of pairs that hold no variable (closed against closed).
    pub drain_steps_closed: u64,
    pub max_chunk_drain: u64,
    pub max_body_drain: u64,
    /// Per (body, drain) step counts: 1, 2-3, 4-7, ..
    pub body_drain_hist: [u64; 16],
    pub fresh_vars: u64,
    pub max_fresh_chunk: u64,
    pub new_ents: u64,
    pub max_vars_chunk: u64,
    /// Per body: (kinds with a `CPU` verdict as a bit set, nodes, item attempts); the same per chunk.
    pub body_kinds: Vec<(u32, u32, u32)>,
    pub chunk_kinds: Vec<(u32, u32, u32)>,
}

thread_local! {
    static LOCAL: RefCell<Totals> = RefCell::default();
}
static TOTAL: Mutex<Option<Totals>> = Mutex::new(None);
static STATICS: OnceLock<Statics> = OnceLock::new();

fn log2_bucket(x: u64, n: usize) -> usize {
    if x == 0 { 0 } else { ((64 - x.leading_zeros()) as usize).min(n - 1) }
}

impl Chk<'_> {
    /// After `gen_all`: starts the chunk's census.
    pub(crate) fn census_begin(&mut self) {
        let mut ast = FlatAst::default();
        for b in &self.bodies {
            ast.push_body(self.f, b);
        }
        STATICS.get_or_init(|| Statics::new(self.f, self.w, self.lang));
        self.census = Some(Box::new(ChunkCensus {
            ast,
            round: 0,
            body_last: vec![0; self.bodies.len()],
            rounds: [0; 3],
            cur: [0; 3],
            ents0: self.s.tcx.ents.len(),
            body_cpu: vec![0; self.bodies.len()],
            body_attempts: vec![0; self.bodies.len()],
        }));
    }

    /// Before item `i` fires: the twin rule's verdict against the state right now.
    pub(crate) fn census_item(&mut self, i: usize) {
        let Some(c) = self.census.as_ref() else { return };
        let p: Pending = self.pend[i];
        let body_ret: Vec<u32> = self.bi.iter().map(|b| b.ret).collect();
        let s = super::tys::Snap {
            tys: super::tys::Tys { ents: &self.s.tcx.ents, pool: &self.s.tcx.pool },
            ivar: &self.inf.ivar,
            ty: &self.ty,
            pexp: &self.pexp,
            bm: &self.bm,
            ast: &c.ast,
            st: STATICS.get().expect("census statics"),
            body_ret: &body_ret,
            phase: self.phase,
        };
        let v = super::rules::fire_with(&s, &p, &mut Fuel::default()).verdict().min(CPU) as usize;
        let c = self.census.as_mut().unwrap();
        c.cur[v] += 1;
        c.body_attempts[p.body as usize] += 1;
        if v == CPU as usize {
            c.body_cpu[p.body as usize] |= 1 << p.kind;
        }
        LOCAL.with(|l| l.borrow_mut().verdicts[p.kind as usize][v] += 1);
    }

    /// After item `i` fired: whether it finished (for the body's last active round).
    pub(crate) fn census_fired(&mut self, i: usize, done: bool) {
        let body = self.pend[i].body as usize;
        if let Some(c) = self.census.as_mut()
            && done
            && self.phase == 0
        {
            c.body_last[body] = c.round;
        }
    }

    pub(crate) fn census_round_end(&mut self) {
        let Some(c) = self.census.as_mut() else { return };
        let cpu = c.cur[2] as u64;
        LOCAL.with(|l| {
            let mut l = l.borrow_mut();
            l.rounds += 1;
            l.rounds_without_cpu += (cpu == 0) as u64;
            l.cpu_per_round[log2_bucket(cpu, 11)] += 1;
        });
        c.cur = [0; 3];
        c.rounds[(self.phase as usize).min(2)] += 1;
        if self.phase == 0 {
            c.round += 1;
        }
    }

    /// At the chunk's end (after the last phase): ownership of every binding, the chunk's counters.
    pub(crate) fn census_end(&mut self) {
        let Some(c) = self.census.take() else { return };
        let ic = self.inf.census.as_ref().expect("census in Infer");
        let (mut bound, mut cross, mut ownerless) = (0u64, 0u64, 0u64);
        let mut kids = vec![];
        let mut stack = vec![];
        for v in 0..self.inf.ivar.len() {
            let b = self.inf.ivar[v];
            if b == UNSET || b & CONST_TAG != 0 {
                continue;
            }
            bound += 1;
            let ov = ic.owner.get(v).copied().unwrap_or(NONE);
            if ov == NONE {
                ownerless += 1;
                continue;
            }
            stack.clear();
            stack.push(b);
            let mut n = 0;
            while let Some(x) = stack.pop() {
                n += 1;
                if n > 4096 || x == UNSET || x == 0 || x & CONST_TAG != 0 {
                    continue;
                }
                if self.s.tcx.flags(x) & tf::HAS_INFER == 0 {
                    continue;
                }
                if let Some((w, _)) = self.s.tcx.as_infer(x) {
                    let ow = ic.owner.get(w as usize).copied().unwrap_or(NONE);
                    if ow != ov {
                        cross += 1;
                        if dbg::on(dbg::DEBUG) {
                            eprintln!("census: variable {v} (body {ov}) bound to a type with variable {w} (body {ow})");
                        }
                        break;
                    }
                    continue;
                }
                kids.clear();
                self.s.tcx.kids(x, &mut kids);
                stack.extend_from_slice(&kids);
            }
        }
        let nn = self.n_nodes as u64;
        let fresh = self.inf.ivar.len() as u64 - nn;
        let ents = (self.s.tcx.ents.len() - c.ents0) as u64;
        LOCAL.with(|l| {
            let mut l = l.borrow_mut();
            l.chunks += 1;
            l.bodies += self.bodies.len() as u64;
            l.chunk_rounds.push(c.rounds);
            for &r in &c.body_last {
                let r = r as usize;
                if l.body_last_hist.len() <= r {
                    l.body_last_hist.resize(r + 1, 0);
                }
                l.body_last_hist[r] += 1;
            }
            l.bound_vars += bound;
            l.cross_body += cross;
            l.ownerless += ownerless;
            l.fresh_vars += fresh;
            l.max_fresh_chunk = l.max_fresh_chunk.max(fresh);
            l.max_vars_chunk = l.max_vars_chunk.max(self.inf.ivar.len() as u64);
            l.new_ents += ents;
            let mut ck = (0, 0, 0);
            for (i, b) in self.bi.iter().enumerate() {
                l.body_kinds.push((c.body_cpu[i], b.len, c.body_attempts[i]));
                ck = (ck.0 | c.body_cpu[i], ck.1 + b.len, ck.2 + c.body_attempts[i]);
            }
            l.chunk_kinds.push(ck);
        });
    }
}

impl InferCensus {
    /// The body of the first variable in `a` or `b` (`NONE` if neither holds one).
    fn pair_owner(&self, tcx: &Tcx, a: u32, b: u32) -> u32 {
        let mut stack = vec![a, b];
        let mut kids = vec![];
        let mut n = 0;
        while let Some(x) = stack.pop() {
            n += 1;
            if n > 256 || x == UNSET || x == 0 || x & CONST_TAG != 0 || tcx.flags(x) & tf::HAS_INFER == 0 {
                continue;
            }
            if let Some((w, _)) = tcx.as_infer(x) {
                return self.owner.get(w as usize).copied().unwrap_or(NONE);
            }
            kids.clear();
            tcx.kids(x, &mut kids);
            stack.extend(kids.iter().rev());
        }
        NONE
    }
}

impl Infer {
    /// `drain` with every step attributed to a body (census only): the same steps in the same order.
    pub(crate) fn drain_census(&mut self, tcx: &mut Tcx) -> bool {
        let c = self.census.take().expect("census");
        let mut own: Vec<u32> = self.eqs.iter().map(|&(a, b)| c.pair_owner(tcx, a, b)).collect();
        let mut per: concorde_ty::solve_cpu::tcx::FxMap<u32, u64> = Default::default();
        self.st.passes += 1;
        let mut ok = true;
        let mut kp = vec![];
        let mut kt = vec![];
        let mut n = 0u64;
        let mut closed = 0u64;
        while let Some((p, t)) = self.eqs.pop() {
            let o = own.pop().unwrap_or(NONE);
            n += 1;
            self.st.steps += 1;
            if n > self.step_budget {
                self.st.budget_hits += 1;
                self.eqs.clear();
                self.census = Some(c);
                return false;
            }
            if o == NONE {
                closed += 1;
            } else {
                *per.entry(o).or_insert(0) += 1;
            }
            let before = self.eqs.len();
            if !self.step(tcx, p, t, &mut kp, &mut kt) {
                ok = false;
                self.st.mismatches += 1;
                self.last_fail = Some((p, t));
            }
            for _ in before..self.eqs.len() {
                own.push(o);
            }
        }
        self.st.max_pass_len = self.st.max_pass_len.max(n);
        self.census = Some(c);
        LOCAL.with(|l| {
            let mut l = l.borrow_mut();
            l.drains += 1;
            l.drain_steps += n;
            l.drain_steps_closed += closed;
            l.max_chunk_drain = l.max_chunk_drain.max(n);
            for &s in per.values() {
                l.max_body_drain = l.max_body_drain.max(s);
                l.body_drain_hist[log2_bucket(s, 16)] += 1;
            }
        });
        ok
    }
}

/// Moves this thread's counters into the global total.
pub fn flush() {
    if !enabled() {
        return;
    }
    let p = LOCAL.with(|l| std::mem::take(&mut *l.borrow_mut()));
    let mut t = TOTAL.lock().unwrap_or_else(|e| e.into_inner());
    let t = t.get_or_insert_with(Totals::default);
    t.chunks += p.chunks;
    t.bodies += p.bodies;
    t.chunk_rounds.extend_from_slice(&p.chunk_rounds);
    if t.body_last_hist.len() < p.body_last_hist.len() {
        t.body_last_hist.resize(p.body_last_hist.len(), 0);
    }
    for (i, &v) in p.body_last_hist.iter().enumerate() {
        t.body_last_hist[i] += v;
    }
    for k in 0..21 {
        for v in 0..3 {
            t.verdicts[k][v] += p.verdicts[k][v];
        }
    }
    t.rounds += p.rounds;
    t.rounds_without_cpu += p.rounds_without_cpu;
    for i in 0..11 {
        t.cpu_per_round[i] += p.cpu_per_round[i];
    }
    t.bound_vars += p.bound_vars;
    t.cross_body += p.cross_body;
    t.ownerless += p.ownerless;
    t.drains += p.drains;
    t.drain_steps += p.drain_steps;
    t.drain_steps_closed += p.drain_steps_closed;
    t.max_chunk_drain = t.max_chunk_drain.max(p.max_chunk_drain);
    t.max_body_drain = t.max_body_drain.max(p.max_body_drain);
    for i in 0..16 {
        t.body_drain_hist[i] += p.body_drain_hist[i];
    }
    t.fresh_vars += p.fresh_vars;
    t.max_fresh_chunk = t.max_fresh_chunk.max(p.max_fresh_chunk);
    t.new_ents += p.new_ents;
    t.max_vars_chunk = t.max_vars_chunk.max(p.max_vars_chunk);
    t.body_kinds.extend_from_slice(&p.body_kinds);
    t.chunk_kinds.extend_from_slice(&p.chunk_kinds);
}

/// Takes the global total (and resets it) as a printable report.
pub fn report() -> String {
    let t = TOTAL.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default();
    let mut tot: Vec<u32> = t.chunk_rounds.iter().map(|r| r[0] + r[1] + r[2]).collect();
    tot.sort_unstable();
    let q = |v: &[u32], p: f64| if v.is_empty() { 0 } else { v[((v.len() - 1) as f64 * p) as usize] };
    let mut r0: Vec<u32> = t.chunk_rounds.iter().map(|r| r[0]).collect();
    r0.sort_unstable();
    let max_ph = |i: usize| t.chunk_rounds.iter().map(|r| r[i]).max().unwrap_or(0);
    let mut out = format!(
        "census: {} chunks, {} bodies\n  rounds per chunk: total p50 {} p90 {} p99 {} max {}; phase 0 p50 {} p99 {} max {}; \
         phase 1 max {}, phase 2 max {}\n",
        t.chunks,
        t.bodies,
        q(&tot, 0.5),
        q(&tot, 0.9),
        q(&tot, 0.99),
        q(&tot, 1.0),
        q(&r0, 0.5),
        q(&r0, 0.99),
        q(&r0, 1.0),
        max_ph(1),
        max_ph(2)
    );
    out += &format!("  bodies by their last phase-0 round with a finished item: {:?}\n", t.body_last_hist);
    let (mut w, mut d, mut c) = (0, 0, 0);
    let mut per = vec![];
    for k in 1..21 {
        let v = t.verdicts[k];
        if v.iter().sum::<u64>() == 0 {
            continue;
        }
        (w, d, c) = (w + v[0], d + v[1], c + v[2]);
        per.push(format!("{} {}/{}/{}", pk::NAMES[k], v[0], v[1], v[2]));
    }
    out += &format!(
        "  twin verdicts (wait/done/cpu) {w}/{d}/{c}: {}\n  rounds {}: {} without a CPU item ({:.1}%); by CPU items \
         (0, 1, 2-3, 4-7, ..): {:?}\n",
        per.join(", "),
        t.rounds,
        t.rounds_without_cpu,
        100.0 * t.rounds_without_cpu as f64 / t.rounds.max(1) as f64,
        t.cpu_per_round
    );
    out += &format!(
        "  bindings {}: {} cross bodies, {} of variables without a body\n  drains {}: {} steps ({} on closed pairs), \
         longest drain {} steps, longest per body {}; per (body, drain) steps (0, 1, 2-3, 4-7, ..): {:?}\n  fresh \
         variables {} (max {} per chunk, {} variables per chunk at most), new interner entries {}\n",
        t.bound_vars,
        t.cross_body,
        t.ownerless,
        t.drains,
        t.drain_steps,
        t.drain_steps_closed,
        t.max_chunk_drain,
        t.max_body_drain,
        t.body_drain_hist,
        t.fresh_vars,
        t.max_fresh_chunk,
        t.max_vars_chunk,
        t.new_ents
    );
    // Whole bodies a kernel-only checker could take: those whose items never needed the CPU, then greedily the kind
    // that frees the most nodes when its CPU verdicts are ported.
    for (unit, all) in [("bodies", &t.body_kinds), ("chunks", &t.chunk_kinds)] {
        let nodes: u64 = all.iter().map(|b| b.1 as u64).sum();
        let atts: u64 = all.iter().map(|b| b.2 as u64).sum();
        let mut ported = 0u32;
        let free = |m: u32| all.iter().filter(move |b| b.0 & !m == 0);
        let line = |m: u32, what: &str| {
            let (n, nn, aa) = free(m).fold((0u64, 0u64, 0u64), |a, b| (a.0 + 1, a.1 + b.1 as u64, a.2 + b.2 as u64));
            format!(
                "    {what:<28} {n:>6} {unit} ({:.1}%), {:.1}% of nodes, {:.1}% of attempts\n",
                100.0 * n as f64 / all.len().max(1) as f64,
                100.0 * nn as f64 / nodes.max(1) as f64,
                100.0 * aa as f64 / atts.max(1) as f64
            )
        };
        out +=
            &format!("  {unit} whose items never need the CPU (twin rule), as kinds are ported (greedy by nodes):\n");
        out += &line(0, "none ported");
        for _ in 0..8 {
            let best = (1..21u32)
                .filter(|k| ported & (1 << k) == 0)
                .max_by_key(|&k| free(ported | 1 << k).map(|b| b.1 as u64).sum::<u64>());
            let Some(k) = best else { break };
            ported |= 1 << k;
            out += &line(ported, &format!("+ {}", pk::NAMES[k as usize]));
        }
    }
    out
}
