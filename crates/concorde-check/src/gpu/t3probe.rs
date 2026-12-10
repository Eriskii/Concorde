//! The root-goal work log of the CPU solver (`concorde_ty::solve_cpu::probe`) gathered from every solver of a run and
//! summarized for the T3-on-GPU v1 class (`docs/TYPES.md`, "Next: T3 on the GPU"). `CONCORDE_T3_PROBE=1` turns it on.

use concorde_ty::solve_cpu::Solver;
use concorde_ty::solve_cpu::goal::op;
use concorde_ty::solve_cpu::probe::{Probe, RootRec, rf, unit};
use std::sync::Mutex;
use std::sync::OnceLock;

static LOG: Mutex<(Vec<RootRec>, Vec<u32>)> = Mutex::new((Vec::new(), Vec::new()));

pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("CONCORDE_T3_PROBE").is_some_and(|v| v == "1"))
}

/// Starts logging `s`'s root goals (when enabled).
pub fn attach(s: &mut Solver) {
    if enabled() {
        concorde_ty::solve_cpu::probe::enable();
        s.probe = Some(Box::default());
    }
}

/// Moves `s`'s log into the run's log.
pub fn collect(s: &mut Solver) {
    if let Some(p) = s.probe.as_mut() {
        let p = std::mem::take(&mut **p);
        let mut g = LOG.lock().unwrap();
        g.0.extend(p.log);
        g.1.extend(p.hits.iter().map(|k| k.0[0]));
    }
}

/// Takes the run's log.
pub fn take() -> (Vec<RootRec>, Vec<u32>) {
    std::mem::take(&mut *LOG.lock().unwrap())
}

/// Subtree features outside v1 (`Deref::Target` with its own TRAIT goal, impl/env candidates, one candidate).
pub const NOT_V1: u32 = rf::CANDEVAL
    | rf::NORM
    | rf::SPEC
    | rf::OTHER
    | rf::OBJECT
    | rf::AUTO
    | rf::BUILTIN
    | rf::CYCLE
    | rf::OVER
    | rf::OPAQUE
    | rf::SPEC_CHAIN
    | rf::MULTI;

fn quant(v: &mut [u32], p: f64) -> u32 {
    v.sort_unstable();
    if v.is_empty() { 0 } else { v[((v.len() - 1) as f64 * p) as usize] }
}

/// The summary for the roots of `PROJ deref_target`.
pub fn report(log: &(Vec<RootRec>, Vec<u32>), deref_target: u32) -> String {
    let w0 = op::PROJ << 24 | deref_target & 0xFF_FFFF;
    let all_roots = log.0.len() + log.1.len();
    let hits = log.1.iter().filter(|&&k| k == w0).count();
    let d: Vec<&RootRec> = log.0.iter().filter(|r| r.key.0[0] == w0).collect();
    let pct = |n: usize, of: usize| 100.0 * n as f64 / of.max(1) as f64;
    let mut out = format!(
        "[t3] roots {} (solved {}), Deref::Target roots {} ({} root-cache hits, {} solved = {:.1}% of solved roots)\n",
        all_roots,
        log.0.len(),
        hits + d.len(),
        hits,
        d.len(),
        pct(d.len(), log.0.len())
    );
    let ms = |v: &mut dyn Iterator<Item = &RootRec>| v.map(|r| r.ns as f64).sum::<f64>() / 1e6;
    out += &format!(
        "[t3]   time in solved roots (drive, summed over solvers): all {:.1} ms, Deref::Target {:.1} ms\n",
        ms(&mut log.0.iter()),
        ms(&mut d.iter().copied())
    );
    let names = ["none", "ok", "ambig", "no", "err", "rigid"];
    let mut st = [0usize; 6];
    for r in &d {
        st[r.status as usize % 6] += 1;
    }
    out += &format!(
        "[t3]   status: {}\n",
        (0..6).filter(|&i| st[i] > 0).map(|i| format!("{} {}", names[i], st[i])).collect::<Vec<_>>().join(", ")
    );
    let flag_names = [
        "candeval",
        "norm",
        "spec",
        "other-goal",
        "object",
        "auto",
        "builtin",
        "cycle",
        "over",
        "opaque",
        "spec-chain",
        "env-cand",
        "multi",
        "binds",
        "new-term",
        "grew",
    ];
    let mut fl = vec![];
    for (b, n) in flag_names.iter().enumerate() {
        let c = d.iter().filter(|r| r.flags & (1 << b) != 0).count();
        if c > 0 {
            fl.push(format!("{n} {c} ({:.2}%)", pct(c, d.len())));
        }
    }
    out += &format!("[t3]   subtree features: {}\n", fl.join(", "));
    let v1: Vec<&&RootRec> = d.iter().filter(|r| r.flags & NOT_V1 == 0).collect();
    let nb = v1.iter().filter(|r| r.flags & rf::BINDS == 0).count();
    let nt = v1.iter().filter(|r| r.flags & (rf::BINDS | rf::NEW_TERM) == 0).count();
    let ng = v1.iter().filter(|r| r.flags & rf::GREW == 0).count();
    out += &format!(
        "[t3]   v1 class: {} ({:.2}% of solved Deref roots); without binds {}; answer needs no new type (term existed, no binds) {} ({:.2}% of solved Deref roots); interner did not grow {}\n",
        v1.len(),
        pct(v1.len(), d.len()),
        nb,
        nt,
        pct(nt, d.len()),
        ng
    );
    let mut tot: Vec<u32> = v1.iter().map(|r| r.total()).collect();
    let mx = tot.iter().copied().max().unwrap_or(0);
    out += &format!(
        "[t3]   v1 total work: p50 {} p90 {} p99 {} max {}",
        quant(&mut tot, 0.5),
        quant(&mut tot, 0.9),
        quant(&mut tot, 0.99),
        mx
    );
    for u in 0..unit::N {
        let mut v: Vec<u32> = v1.iter().map(|r| r.work[u]).collect();
        out += &format!("; {} p99 {} max {}", unit::NAMES[u], quant(&mut v, 0.99), v.iter().max().unwrap_or(&0));
    }
    let mut all: Vec<u32> = d.iter().map(|r| r.total()).collect();
    out += &format!(
        "\n[t3]   all solved Deref roots, total work: p99 {} max {}\n",
        quant(&mut all, 0.99),
        all.iter().max().unwrap_or(&0)
    );
    out
}

/// A fresh, empty probe (for tests that log one solver).
pub fn fresh() -> Box<Probe> {
    Box::default()
}
