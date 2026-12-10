//! In-process profile of the checker (`CONCORDE_CHECK_PROF=1`): exclusive and inclusive time per span kind, fire
//! attempts and successes per item kind and phase. Spans nest (a solver call inside a method probe inside a fire), so
//! the exclusive times add up to the wall time of the instrumented code. Off by default: a disabled span is one
//! relaxed load.
//!
//! Counters are thread-local and merged into a global total by `flush` (called by each `exec` worker when it ends).

use crate::cx::pk;
use std::cell::RefCell;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU8, Ordering};
use std::time::Instant;

/// Span kinds. `FIRE + item kind` covers one `Chk::fire` call of that kind.
pub mod sp {
    pub const SETUP: usize = 0;
    pub const OPAQUE: usize = 1;
    pub const GEN: usize = 2;
    pub const DRAIN: usize = 3;
    pub const DEFER: usize = 4;
    pub const FALLBACK: usize = 5;
    pub const CAPTURES: usize = 6;
    pub const RESULTS: usize = 7;
    pub const SOLVE_SELECT: usize = 8;
    pub const SOLVE_EVAL: usize = 9;
    pub const SOLVE_PROJ: usize = 10;
    pub const NORMALIZE: usize = 11;
    pub const PROBE: usize = 12;
    pub const AUTODEREF: usize = 13;
    pub const INST_SIG: usize = 14;
    pub const REG_PREDS: usize = 15;
    pub const NORM_ALIASES: usize = 16;
    pub const ROUND_LOOP: usize = 17;
    pub const ENV: usize = 18;
    pub const SCOPE: usize = 19;
    pub const FIRE: usize = 20;
    pub const N: usize = FIRE + 21;
    pub const NAMES: [&str; FIRE] = [
        "setup (Chk::new)",
        "opaque returns",
        "gen_all",
        "unify drain",
        "deferred aliases",
        "int fallback",
        "captures",
        "results",
        "solver select",
        "solver eval",
        "solver project",
        "solver normalize",
        "method probe",
        "autoderef",
        "inst_sig",
        "register_preds",
        "norm_aliases",
        "round loop",
        "param env",
        "scope/bound traits",
    ];
}

#[derive(Clone)]
pub struct Prof {
    pub excl_ns: [u64; sp::N],
    pub incl_ns: [u64; sp::N],
    pub calls: [u64; sp::N],
    /// Per item kind and phase (0, 1, 2): `fire` attempts and those that returned `Done`.
    pub attempts: [[u64; 3]; 21],
    pub done: [[u64; 3]; 21],
    /// Rounds run per phase, summed over chunks; live items summed over rounds (the work a round loop scans).
    pub rounds: [u64; 3],
    pub live_items: [u64; 3],
    pub chunks: u64,
    /// Root solver goals by entry point (`sp::SOLVE_*`) and trait or item def.
    pub goals: std::collections::HashMap<(usize, u32), u64>,
    /// Steps, queue depth and rounds per root goal, as the solver recorded them (`Stats::log`).
    pub roots: Vec<[u32; 4]>,
}

impl Default for Prof {
    fn default() -> Prof {
        Prof {
            excl_ns: [0; sp::N],
            incl_ns: [0; sp::N],
            calls: [0; sp::N],
            attempts: [[0; 3]; 21],
            done: [[0; 3]; 21],
            rounds: [0; 3],
            live_items: [0; 3],
            chunks: 0,
            goals: Default::default(),
            roots: vec![],
        }
    }
}

struct Frame {
    kind: usize,
    start: Instant,
    child_ns: u64,
}

#[derive(Default)]
struct Local {
    p: Prof,
    stack: Vec<Frame>,
}

thread_local! {
    static LOCAL: RefCell<Local> = RefCell::default();
}

static TOTAL: Mutex<Option<Prof>> = Mutex::new(None);
/// 0 unknown, 1 off, 2 on.
static ON: AtomicU8 = AtomicU8::new(0);

pub fn enabled() -> bool {
    match ON.load(Ordering::Relaxed) {
        0 => {
            let on = std::env::var_os("CONCORDE_CHECK_PROF").is_some_and(|v| v != "0");
            ON.store(if on { 2 } else { 1 }, Ordering::Relaxed);
            on
        }
        v => v == 2,
    }
}

/// A timed region; ends when dropped.
pub struct Span(bool);

pub fn span(kind: usize) -> Span {
    if !enabled() {
        return Span(false);
    }
    LOCAL.with(|l| l.borrow_mut().stack.push(Frame { kind, start: Instant::now(), child_ns: 0 }));
    Span(true)
}

impl Drop for Span {
    fn drop(&mut self) {
        if !self.0 {
            return;
        }
        LOCAL.with(|l| {
            let mut l = l.borrow_mut();
            let f = l.stack.pop().expect("span stack");
            let ns = f.start.elapsed().as_nanos() as u64;
            l.p.incl_ns[f.kind] += ns;
            l.p.excl_ns[f.kind] += ns.saturating_sub(f.child_ns);
            l.p.calls[f.kind] += 1;
            if let Some(parent) = l.stack.last_mut() {
                parent.child_ns += ns;
            }
        });
    }
}

/// Records one `fire` attempt of `kind` in `phase` and whether it finished the item.
pub fn attempt(kind: u8, phase: u8, done: bool) {
    if !enabled() {
        return;
    }
    LOCAL.with(|l| {
        let mut l = l.borrow_mut();
        let ph = (phase as usize).min(2);
        l.p.attempts[kind as usize][ph] += 1;
        l.p.done[kind as usize][ph] += done as u64;
    });
}

/// Records one round of `phase` that scanned `live` items.
pub fn round(phase: u8, live: u32) {
    if !enabled() {
        return;
    }
    LOCAL.with(|l| {
        let mut l = l.borrow_mut();
        let ph = (phase as usize).min(2);
        l.p.rounds[ph] += 1;
        l.p.live_items[ph] += live as u64;
    });
}

/// Records one root goal of entry point `op` on `def`.
pub fn goal(op: usize, def: u32) {
    if enabled() {
        LOCAL.with(|l| *l.borrow_mut().p.goals.entry((op, def)).or_insert(0) += 1);
    }
}

/// Adds a solver's per-root log (`Stats::log`) to this thread's counters.
pub fn roots(log: &[[u32; 4]]) {
    if enabled() {
        LOCAL.with(|l| l.borrow_mut().p.roots.extend_from_slice(log));
    }
}

pub fn chunk() {
    if enabled() {
        LOCAL.with(|l| l.borrow_mut().p.chunks += 1);
    }
}

/// Moves this thread's counters into the global total.
pub fn flush() {
    if !enabled() {
        return;
    }
    let p = LOCAL.with(|l| std::mem::take(&mut l.borrow_mut().p));
    let mut t = TOTAL.lock().unwrap_or_else(|e| e.into_inner());
    let t = t.get_or_insert_with(Prof::default);
    for i in 0..sp::N {
        t.excl_ns[i] += p.excl_ns[i];
        t.incl_ns[i] += p.incl_ns[i];
        t.calls[i] += p.calls[i];
    }
    for k in 0..21 {
        for ph in 0..3 {
            t.attempts[k][ph] += p.attempts[k][ph];
            t.done[k][ph] += p.done[k][ph];
        }
    }
    for ph in 0..3 {
        t.rounds[ph] += p.rounds[ph];
        t.live_items[ph] += p.live_items[ph];
    }
    t.chunks += p.chunks;
    for (k, v) in p.goals {
        *t.goals.entry(k).or_insert(0) += v;
    }
    t.roots.extend_from_slice(&p.roots);
}

/// Takes the global total (and resets it).
pub fn take() -> Prof {
    TOTAL.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default()
}

fn name(i: usize) -> String {
    if i < sp::FIRE { sp::NAMES[i].to_string() } else { format!("fire {}", pk::NAMES[i - sp::FIRE]) }
}

impl Prof {
    /// Root goals by entry point and def (top `n`, named by `name`), and percentiles of the per-root solver work.
    pub fn goal_report(&self, n: usize, name: &dyn Fn(u32) -> String) -> String {
        let total: u64 = self.goals.values().sum();
        let mut v: Vec<(&(usize, u32), &u64)> = self.goals.iter().collect();
        v.sort_by_key(|x| std::cmp::Reverse(*x.1));
        let mut out = format!("root goals {total}, {} distinct (entry point, def):\n", v.len());
        let mut acc = 0;
        for ((op, d), c) in v.into_iter().take(n) {
            acc += c;
            out += &format!(
                "  {:>6} {:>5.1}% (cum {:>5.1}%) {:<16} {}\n",
                c,
                100.0 * *c as f64 / total.max(1) as f64,
                100.0 * acc as f64 / total.max(1) as f64,
                sp::NAMES[*op],
                name(*d)
            );
        }
        let q = |col: usize, p: f64| {
            let mut x: Vec<u32> = self.roots.iter().map(|r| r[col]).collect();
            x.sort_unstable();
            if x.is_empty() { 0 } else { x[((x.len() - 1) as f64 * p) as usize] }
        };
        out += &format!(
            "  per root ({} roots): steps p50 {} p90 {} p99 {} max {} | queue p50 {} p99 {} max {} | rounds p99 {} max {} \
             | goals p99 {} max {}\n",
            self.roots.len(),
            q(0, 0.5),
            q(0, 0.9),
            q(0, 0.99),
            q(0, 1.0),
            q(1, 0.5),
            q(1, 0.99),
            q(1, 1.0),
            q(2, 0.99),
            q(2, 1.0),
            q(3, 0.99),
            q(3, 1.0)
        );
        out
    }

    pub fn report(&self) -> String {
        let total: u64 = self.excl_ns.iter().sum();
        let mut out = format!(
            "profile: {:.1} ms instrumented (summed over threads), {} chunks\n",
            total as f64 / 1e6,
            self.chunks
        );
        let mut idx: Vec<usize> = (0..sp::N).filter(|&i| self.calls[i] > 0).collect();
        idx.sort_by_key(|&i| std::cmp::Reverse(self.excl_ns[i]));
        out += &format!(
            "  {:<22} {:>9} {:>6} {:>9} {:>10} {:>8}\n",
            "span", "excl ms", "%", "incl ms", "calls", "ns/call"
        );
        for i in idx {
            out += &format!(
                "  {:<22} {:>9.2} {:>5.1}% {:>9.2} {:>10} {:>8.0}\n",
                name(i),
                self.excl_ns[i] as f64 / 1e6,
                100.0 * self.excl_ns[i] as f64 / total.max(1) as f64,
                self.incl_ns[i] as f64 / 1e6,
                self.calls[i],
                self.incl_ns[i] as f64 / self.calls[i].max(1) as f64
            );
        }
        out += "  fire attempts / done per kind (phase 0 | 1 | 2):\n";
        for k in 1..21 {
            let a = self.attempts[k];
            if a.iter().sum::<u64>() == 0 {
                continue;
            }
            let d = self.done[k];
            out += &format!(
                "    {:<12} {:>8}/{:<8} | {:>6}/{:<6} | {:>6}/{:<6}\n",
                pk::NAMES[k],
                a[0],
                d[0],
                a[1],
                d[1],
                a[2],
                d[2]
            );
        }
        out += &format!(
            "  rounds per phase (summed over chunks) {:?}, live items scanned per phase {:?}\n",
            self.rounds, self.live_items
        );
        out
    }
}
