//! Parallel NLL borrow checking of every typed body (`concorde-borrowck`, `docs/BORROWCK.md`) scheduled beside
//! lowering via `PhaseSched`: started once the type check finishes (`start`), joined before codegen (`finish`).
//!
//! `CONCORDE_BORROWCK`:
//! - unset / `silent` (default): runs borrowck across all clean bodies beside lowering and records stats/timings in
//!   `--timings` notes without printing to stderr or failing the build (preserves `rustc` stderr parity in gate suites);
//! - `report`: prints user-crate errors to stderr with a warning without failing the build;
//! - `on` / `1`: prints user-crate errors and fails the build;
//! - `off` / `0`: skips borrowck.
//!
//! Other knobs: `CONCORDE_BORROWCK_THREADS` (default `cpu_threads / 4` clamped to `2..=6`), `CONCORDE_BORROWCK_GPU`
//! (`1` or `check`), `CONCORDE_BORROWCK_SHOW=<def path part>`, `CONCORDE_BORROWCK_LIST=<file>`,
//! `CONCORDE_BORROWCK_REPEAT=N`.

use crate::sched::PhaseSched;
use concorde_borrowck::{BodyErrors, Cx, Scratch, Stats, sig, tyq};
use concorde_check::exec::Verdict;
use concorde_check::facts::Facts;
use concorde_check::typed::TypedBody;
use concorde_cpu::{Qos, trace};
use concorde_ty::solve_cpu::World;
use concorde_ty::solve_cpu::tcx::FxMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Instant;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Mode {
    Off,
    Silent,
    Report,
    On,
}

pub(crate) fn mode() -> Mode {
    match std::env::var("CONCORDE_BORROWCK").as_deref() {
        Ok("0" | "off") => Mode::Off,
        Ok("on" | "1") => Mode::On,
        Ok("report") => Mode::Report,
        _ => Mode::Silent,
    }
}

/// Whether borrow checking runs across all linked crates (including `std` and registry crates) instead of only `own`
/// crates (user crate + non-registry local path crates). Enabled by `--keep-going` / `scoreboard` or
/// `CONCORDE_BORROWCK_ALL=1`.
pub(crate) fn check_all_bodies(keep_going: bool) -> bool {
    check_all_bodies_with(
        keep_going,
        std::env::var_os("CONCORDE_BORROWCK_ALL").as_deref() == Some(std::ffi::OsStr::new("1")),
    )
}

fn check_all_bodies_with(keep_going: bool, env_all: bool) -> bool {
    keep_going || env_all
}

struct Done {
    errors: Vec<BodyErrors>,
    /// All typed bodies returned intact so their `Arc` strong count stays `>= 2` while `lower_all` drops `Session`
    /// (avoiding ~20 ms of serial main-thread teardown inside `lower_all`), then parallel-dropped beside codegen.
    bodies: Vec<Arc<TypedBody>>,
    stats: Stats,
    snap_ms: f64,
    check_ms: f64,
    gpu: Option<Result<concorde_borrowck::batch::GpuStats, String>>,
}

/// A borrow check running concurrently beside session setup and lowering.
pub(crate) struct Running {
    handle: Option<std::thread::JoinHandle<Done>>,
    lower_done: Arc<AtomicBool>,
    /// Crates whose borrow errors count as user errors.
    own: Vec<u32>,
    mode: Mode,
    t0: Instant,
}

impl Running {
    /// Signals that lowering has finished so any still-running borrowck workers promote from `Qos::Default` to
    /// `Qos::UserInitiated`.
    pub(crate) fn promote(&self) {
        self.lower_done.store(true, Ordering::Release);
    }

    /// Whether the borrowck thread has already finished (joining it will not block).
    pub(crate) fn is_finished(&self) -> bool {
        self.handle.as_ref().is_none_or(|h| h.is_finished())
    }
}

impl Drop for Running {
    fn drop(&mut self) {
        // The worker reads the world by reference: promote and join before the world drops on any early return/unwind.
        self.promote();
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

/// World tables borrowed by the borrowck worker past `start`; `Running` always joins before any of them moves or drops.
struct Refs {
    facts: &'static Facts,
    sw: &'static World,
    head: &'static [u32],
    size: &'static [u32],
    payload: &'static [u32],
}

/// Starts the borrow check of `ordered` (clean bodies; `verdicts` in matching order) beside lowering using a zero-copy
/// `tyq::Snapshot::from_tcx(tcx)` snapshot. Returns `(Some(running), vec![])` when started, or `(None, ordered)` when
/// skipped so the caller can keep `ordered` alive across `lower_all` and parallel-drop it beside codegen.
#[allow(clippy::too_many_arguments)]
pub(crate) fn start(
    cfg: &crate::pipeline::Cfg,
    sched: PhaseSched,
    ordered: Vec<Arc<TypedBody>>,
    verdicts: &[Verdict],
    facts: &Facts,
    sw: &World,
    tcx: &concorde_ty::solve_cpu::Tcx,
    dump: &concorde_ty::dump::Dump<'_>,
    own: Vec<u32>,
) -> (Option<Running>, Vec<Arc<TypedBody>>) {
    let mode = mode();
    if mode == Mode::Off {
        return (None, ordered);
    }
    let check_all = check_all_bodies(cfg.keep_going);
    let which: Vec<bool> = if check_all {
        verdicts.iter().map(|v| matches!(v, Verdict::Clean)).collect()
    } else {
        ordered
            .iter()
            .zip(verdicts)
            .map(|(tb, v)| {
                matches!(v, Verdict::Clean) && facts.krate.get(tb.def as usize).is_some_and(|k| own.contains(k))
            })
            .collect()
    };
    let n_active = if check_all { ordered.len() } else { which.iter().filter(|&&b| b).count() };
    if !check_all && n_active == 0 {
        return (None, ordered);
    }
    let t0 = Instant::now();
    let _s = trace::span("borrowck: start (zero-copy Tcx snapshot)");
    let snap = tyq::Snapshot::from_tcx(tcx);
    let snap_ms = crate::pipeline::ms(t0);
    let ast = &dump.c.parsed.ast;
    // SAFETY: `Running` joins the thread (in `finish` or `Drop`) before the caller moves or frees `facts`, `sw`, or
    // `dump`'s arena (`back.rs` declares `bck` after `world`, `dump`, and `p`, and calls `finish` before `drop(dump)`).
    let refs = unsafe {
        Refs {
            facts: std::mem::transmute::<&Facts, &'static Facts>(facts),
            sw: std::mem::transmute::<&World, &'static World>(sw),
            head: std::mem::transmute::<&[u32], &'static [u32]>(ast.head.as_slice()),
            size: std::mem::transmute::<&[u32], &'static [u32]>(ast.size.as_slice()),
            payload: std::mem::transmute::<&[u32], &'static [u32]>(ast.payload.as_slice()),
        }
    };
    let threads = std::env::var("CONCORDE_BORROWCK_THREADS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or_else(|| {
            if !check_all && n_active <= 64 {
                1
            } else if !check_all && n_active <= 256 {
                2.min(sched.threads.max(1))
            } else if cfg.check_only {
                sched.threads.clamp(1, 8)
            } else {
                sched.borrowck_threads()
            }
        })
        .clamp(1, sched.threads.max(1));
    let has_gpu = sched.caps.has_gpu();
    let timings = cfg.timings;
    let check_only = cfg.check_only;
    let list = ordered;
    let lower_done = Arc::new(AtomicBool::new(check_only));
    let done_flag = lower_done.clone();
    let Ok(handle) = std::thread::Builder::new()
        .name("borrowck".into())
        .spawn(move || {
            // Run at `Default` QoS while lowering shards are active (uses idle P-cores during single-threaded session
            // setup / merge tails without preempting `UserInitiated` lowering), promoting to `UserInitiated` once
            // lowering finishes (or immediately on `check_only` where no lowering runs).
            if check_only {
                Qos::UserInitiated.set_current();
            } else {
                Qos::Default.set_current();
            }
            let t = Instant::now();
            let _s = trace::span("borrowck");
            let (ents, pool) = (snap.ents(), snap.pool());
            let copy_impls = tyq::copy_impls(refs.sw, ents);
            let drop_adts = tyq::drop_adts(refs.sw, ents, &refs.facts.lifetimes);
            let boxed = refs.facts.def("alloc::boxed::Box").unwrap_or(u32::MAX);
            let tys = tyq::Tys {
                ents,
                pool,
                w: refs.sw,
                lifetimes: &refs.facts.lifetimes,
                boxed,
                copy_trait: refs.sw.lang_def[concorde_ty::solve_cpu::consts::lk::COPY as usize - 1],
                copy_impls: &copy_impls,
                drop_adts: &drop_adts,
            };
            let ar = sig::Arena {
                head: refs.head,
                size: refs.size,
                payload: refs.payload,
                sym_static: refs.facts.sym_static,
                sym_anon: refs.facts.sym_anon,
                sym_self: sig::SYM_SELF,
            };
            let show = std::env::var("CONCORDE_BORROWCK_SHOW").ok();
            let timing = timings || std::env::var_os("CONCORDE_BORROWCK_REPEAT").is_some();
            let cx = Cx { tys, f: refs.facts, w: refs.sw, ar, show, fn_calls: Cx::fn_calls(refs.facts), timing };
            let gpu_mode = has_gpu.then(|| std::env::var("CONCORDE_BORROWCK_GPU").ok().filter(|v| v != "0")).flatten();
            let (errors, stats, gpu) = if let Some(m) = gpu_mode {
                match concorde_borrowck::batch::check_all_gpu(&cx, &list, &which, threads, m == "check") {
                    Ok((mut errors, stats, mut gs)) => {
                        if m == "check" {
                            let (cpu, _) = check_all_qos(&cx, &list, &which, threads, &done_flag);
                            let key = |v: &[BodyErrors]| -> Vec<(usize, u16, u32)> {
                                v.iter().flat_map(|b| b.errors.iter().map(move |e| (b.index, e.code, e.node))).collect()
                            };
                            if key(&cpu) != key(&errors) {
                                gs.mismatches += 1;
                            }
                        }
                        errors.sort_by_key(|b| b.index);
                        (errors, stats, Some(Ok(gs)))
                    }
                    Err(e) => {
                        let (errors, stats) = check_all_qos(&cx, &list, &which, threads, &done_flag);
                        (errors, stats, Some(Err(e)))
                    }
                }
            } else {
                if let Some(n) = std::env::var("CONCORDE_BORROWCK_REPEAT").ok().and_then(|v| v.parse::<usize>().ok()) {
                    for i in 0..n {
                        let t = Instant::now();
                        let (_, s) = concorde_borrowck::check_all(&cx, &list, &which, 1);
                        eprintln!(
                            "[borrowck repeat {i}] {:.1} ms on 1 thread: build {:.1}, flow {:.1}, walk {:.1}",
                            crate::pipeline::ms(t),
                            s.build_ns as f64 / 1e6,
                            s.flow_ns as f64 / 1e6,
                            s.check_ns.saturating_sub(s.flow_ns) as f64 / 1e6
                        );
                    }
                }
                let (errors, stats) = check_all_qos(&cx, &list, &which, threads, &done_flag);
                (errors, stats, None)
            };
            Done { errors, bodies: list, stats, snap_ms, check_ms: crate::pipeline::ms(t), gpu }
        })
    else {
        return (None, vec![]);
    };
    (Some(Running { handle: Some(handle), lower_done, own, mode, t0 }), vec![])
}

/// Runs `concorde_borrowck::check_body` across `threads` work-stealing workers (64-body chunks with reusable `Scratch`),
/// starting at `Qos::Default` (avoiding throttled E-core pinning) and promoting to `Qos::UserInitiated` as soon as
/// `lower_done` is set.
fn check_all_qos(
    cx: &Cx<'_>,
    bodies: &[Arc<TypedBody>],
    which: &[bool],
    threads: usize,
    lower_done: &AtomicBool,
) -> (Vec<BodyErrors>, Stats) {
    let threads = threads.max(1);
    const CHUNK: usize = 64;
    let next = AtomicUsize::new(0);
    let run_worker = || {
        let mut promoted = lower_done.load(Ordering::Acquire);
        if promoted {
            Qos::UserInitiated.set_current();
        } else {
            Qos::Default.set_current();
        }
        let mut sc = Scratch::default();
        let mut st = Stats::default();
        let mut out = vec![];
        loop {
            if !promoted && lower_done.load(Ordering::Acquire) {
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
                let errors = concorde_borrowck::check_body(cx, tb, &mut sc, &mut st);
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

/// Joins the parallel borrow check, records scoreboard notes/timings, reports/fails according to `Mode`, and returns
/// the owned `TypedBody` vector so the caller can parallel-drop it beside codegen.
pub(crate) fn finish(
    r: Option<Running>,
    sc: &mut crate::score::Score,
    ex: &concorde_expand::driver::Expander,
    facts: &Facts,
    user_file: &str,
    json_errors: bool,
) -> Result<Vec<Arc<TypedBody>>, String> {
    let Some(mut r) = r else { return Ok(vec![]) };
    r.promote();
    let waited = Instant::now();
    let span = trace::span("borrowck: join");
    let done = r.handle.take().and_then(|h| h.join().ok());
    drop(span);
    let wait_ms = crate::pipeline::ms(waited);
    let Some(done) = done else { return Err("internal error: the borrow checker's thread panicked".into()) };
    let st = &done.stats;
    let krate = |d: u32| facts.krate.get(d as usize).copied().unwrap_or(u32::MAX);
    let places = crate::errors::Places { ex, merged_old: &[], user_file };
    let mut own_errors = vec![];
    let mut other: FxMap<u16, usize> = FxMap::default();
    let list_path = std::env::var_os("CONCORDE_BORROWCK_LIST");
    let mut lines = vec![];
    for be in &done.errors {
        let tb = &done.bodies[be.index];
        let k = krate(be.def);
        let is_own = r.own.contains(&k);
        let item = facts.paths.get(be.def as usize).map_or("", |s| s.as_str());
        for e in &be.errors {
            if !is_own {
                *other.entry(e.code).or_default() += 1;
                if list_path.is_none() {
                    continue;
                }
            }
            let name = (e.subject != concorde_borrowck::ir::NONE)
                .then(|| facts.syms.get(tb.body.payload[e.subject as usize] as usize))
                .flatten();
            let what = concorde_borrowck::code_name(e.code);
            let code_s = format!("E{:04}", e.code);
            let msg = match name {
                Some(n) => format!("{what} (`{n}`)"),
                None => what.to_string(),
            };
            let at = places.node_span(&tb.body, e.node);
            if list_path.is_some() {
                let at_s = at.as_ref().map_or_else(|| "?".to_string(), crate::errors::SpanLoc::display_at);
                lines.push(format!("{k}\t{}\t{item}\t{at_s}\terror[{code_s}]: {msg}\t{} (node {})", e.code, e.msg, e.node));
            }
            if is_own {
                own_errors.push((code_s, msg, at, item.to_string()));
            }
        }
    }
    if let Some(path) = list_path {
        let _ = std::fs::write(path, lines.join("\n") + "\n");
    }
    sc.stage_sub(
        &format!("borrow check of {} bodies, beside lowering [cpu, threads] (joined after {wait_ms:.1} ms of wait)", st.bodies),
        crate::pipeline::ms(r.t0),
    );
    let mut codes: Vec<(u16, usize)> = other.into_iter().collect();
    codes.sort();
    sc.notes.push(format!(
        "borrowck: {} bodies ({} not clean skipped, {} not followed), {} points, {} blocks (largest {}), {} loans; \
         passes max {:?}; snap {:.2} ms, check {:.1} ms wall (build {:.1}, flow {:.1}, check {:.1} ms summed); \
         user errors {}, other crates {:?}",
        st.bodies, st.skipped, st.gave_up, st.points, st.blocks, st.max_blocks, st.loans, st.max_passes,
        done.snap_ms, done.check_ms, st.build_ns as f64 / 1e6, st.flow_ns as f64 / 1e6,
        (st.check_ns.saturating_sub(st.flow_ns)) as f64 / 1e6, own_errors.len(), codes
    ));
    match &done.gpu {
        Some(Ok(g)) => sc.notes.push(format!(
            "borrowck on the GPU: {} + {} items, {:.2} ms of GPU in {} command buffers, {} problems on the CPU, {} out \
             of fuel, {} mismatches; stages {:?} ms",
            g.items[0], g.items[1], g.gpu_ms, g.buffers, g.cpu_problems, g.fuel_out, g.mismatches,
            g.stage_ms.map(|x| (x * 10.0).round() / 10.0)
        )),
        Some(Err(e)) => sc.notes.push(format!("borrowck on the GPU did not run: {e}")),
        None => {}
    }
    if own_errors.is_empty() || r.mode == Mode::Silent {
        return Ok(done.bodies);
    }
    for (code_s, msg, at, item) in &own_errors {
        crate::errors::emit_diagnostic(json_errors, Some(code_s), msg, at.as_ref(), item);
    }
    if r.mode == Mode::Report {
        eprintln!(
            "concorde: warning: {} borrow check errors (CONCORDE_BORROWCK=report: not failing the build)",
            own_errors.len()
        );
        return Ok(done.bodies);
    }
    let s = if own_errors.len() == 1 { "" } else { "s" };
    Err(format!("could not compile: {} borrow check error{s}", own_errors.len()))
}

#[cfg(test)]
mod tests {
    use super::check_all_bodies_with;

    #[test]
    fn borrowck_defaults_to_own_crates_unless_keep_going_or_env_all() {
        assert!(!check_all_bodies_with(false, false));
        assert!(check_all_bodies_with(true, false));
        assert!(check_all_bodies_with(false, true));
        assert!(check_all_bodies_with(true, true));
    }
}
