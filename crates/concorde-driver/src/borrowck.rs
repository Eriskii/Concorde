//! Parallel NLL borrow checking of every typed body (`concorde-borrowck`, `docs/BORROWCK.md`) scheduled beside
//! lowering via `PhaseSched`: started once the type check finishes (`start`), joined before codegen (`finish`).
//!
//! `CONCORDE_BORROWCK`:
//! - unset / `on` / `1` (default): runs borrowck on own crates (`check_all` under `--keep-going` /
//!   `CONCORDE_BORROWCK_ALL=1`), prints user-crate errors and fails the build (exit 1);
//! - `report`: prints user-crate errors to stderr with a warning without failing the build;
//! - `silent`: runs borrowck and records stats/timings in `--timings` notes without printing or failing;
//! - `off` / `0`: skips borrowck (same as `--no-borrowck`).
//!
//! Other knobs: `CONCORDE_BORROWCK_THREADS` (default `cpu_threads / 4` clamped to `2..=6`),
//! `CONCORDE_BORROWCK_SHOW=<def path part>`, `CONCORDE_BORROWCK_LIST=<file>`, `CONCORDE_BORROWCK_REPEAT=N`.

use crate::sched::PhaseSched;
use concorde_borrowck::{BodyErrors, Cx, Stats, sig, tyq};
use concorde_check::exec::Verdict;
use concorde_check::facts::Facts;
use concorde_check::typed::TypedBody;
use concorde_cpu::{Qos, trace};
use concorde_ty::solve_cpu::World;
use concorde_ty::solve_cpu::tcx::FxMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

/// Chunk size used by `concorde_borrowck::check_all_qos` for atomic work claiming.
const BORROWCK_CHUNK: usize = 16;

/// Plans a strided-LPT ordering over active `(orig_index, weight)` bodies so `concorde_borrowck::check_all_qos`'s
/// fixed 16-body chunks distribute mega-bodies evenly across all `threads` workers first while pushing tiny bodies to
/// the dynamic tail (eliminating both single-thread tail stragglers and naive chunk-0 heavy pileup).
pub(crate) fn plan_strided_lpt_indices(
    active: &[(usize, usize)],
    threads: usize,
    chunk: usize,
) -> Vec<usize> {
    let n = active.len();
    if n == 0 {
        return Vec::new();
    }
    let mut ranked: Vec<(usize, usize)> = active.to_vec();
    ranked.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let chunk = chunk.max(1);
    let lanes = threads.max(1).min(n.div_ceil(chunk));
    if lanes <= 1 {
        return ranked.into_iter().map(|(idx, _)| idx).collect();
    }
    let band = (lanes * chunk).min(n);
    let mut out = vec![0usize; n];
    // Deal the heaviest `band` bodies round-robin across the leading `lanes` chunks (so every worker's first chunk
    // receives 1 of the top-`lanes` mega-bodies and near-identical total AST node weight).
    let mut sizes = vec![0usize; lanes];
    for r in 0..band {
        sizes[r % lanes] += 1;
    }
    let mut offs = vec![0usize; lanes];
    let mut acc = 0usize;
    for l in 0..lanes {
        offs[l] = acc;
        acc += sizes[l];
    }
    for (r, &(orig_idx, _)) in ranked[..band].iter().enumerate() {
        let l = r % lanes;
        out[offs[l]] = orig_idx;
        offs[l] += 1;
    }
    for (k, &(orig_idx, _)) in ranked[band..].iter().enumerate() {
        out[band + k] = orig_idx;
    }
    out
}

/// Runs `check_all_qos` with compacted strided-LPT ordering when multiple threads or sparse `which` masks benefit,
/// remapping `BodyErrors::index` and `Stats::skipped` back to exact original `list` coordinates.
fn run_borrowck_lpt(
    cx: &Cx<'_>,
    list: &[Arc<TypedBody>],
    which: &[bool],
    threads: usize,
    done_flag: &AtomicBool,
) -> (Vec<BodyErrors>, Stats) {
    let active: Vec<(usize, usize)> = list
        .iter()
        .enumerate()
        .filter(|&(i, _)| which.get(i).copied().unwrap_or(false))
        .map(|(i, tb)| (i, tb.body.kind.len()))
        .collect();
    let compact_or_lpt = (threads > 1 && active.len() > BORROWCK_CHUNK) || active.len() * 2 < list.len();
    if !compact_or_lpt {
        return concorde_borrowck::check_all_qos(cx, list, which, threads, Some(done_flag));
    }
    let orig_idx = plan_strided_lpt_indices(&active, threads, BORROWCK_CHUNK);
    let ordered_bodies: Vec<Arc<TypedBody>> = orig_idx.iter().map(|&i| list[i].clone()).collect();
    let all_true = vec![true; ordered_bodies.len()];
    let (mut errors, mut stats) =
        concorde_borrowck::check_all_qos(cx, &ordered_bodies, &all_true, threads, Some(done_flag));
    for be in &mut errors {
        be.index = orig_idx[be.index];
    }
    errors.sort_by_key(|e| e.index);
    stats.skipped += list.len().saturating_sub(ordered_bodies.len());
    (errors, stats)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    Off,
    Silent,
    Report,
    On,
}

fn mode_from(val: Option<&str>, keep_going: bool) -> Mode {
    match val {
        Some("0" | "off") => Mode::Off,
        Some("silent") => Mode::Silent,
        Some("report") => Mode::Report,
        Some("1" | "on") => Mode::On,
        _ if keep_going => Mode::Report,
        _ => Mode::On,
    }
}

pub(crate) fn mode(keep_going: bool) -> Mode {
    let v = std::env::var("CONCORDE_BORROWCK").ok();
    mode_from(v.as_deref(), keep_going)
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
    let mode = mode(cfg.keep_going);
    if mode == Mode::Off {
        return (None, ordered);
    }
    let check_all = check_all_bodies(cfg.keep_going);
    let which: Vec<bool> = if check_all {
        verdicts.iter().map(|v| matches!(v, Verdict::Clean)).collect()
    } else {
        let max_k = own.iter().copied().max().map_or(0, |k| k as usize + 1);
        let mut own_mask = vec![false; max_k];
        for &k in &own {
            own_mask[k as usize] = true;
        }
        ordered
            .iter()
            .zip(verdicts)
            .map(|(tb, v)| {
                matches!(v, Verdict::Clean)
                    && facts.krate.get(tb.def as usize).is_some_and(|&k| own_mask.get(k as usize).copied().unwrap_or(false))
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
            let (copy_impls, drop_adts, (fn_calls, boxed)) = if threads >= 2 {
                std::thread::scope(|sc| {
                    let h_copy = sc.spawn(|| tyq::copy_impls(refs.sw, ents));
                    let h_drop = sc.spawn(|| tyq::drop_adts(refs.sw, ents, &refs.facts.lifetimes));
                    let fns = Cx::fn_calls_and_boxed(refs.facts);
                    (
                        h_copy.join().expect("borrowck copy_impls thread"),
                        h_drop.join().expect("borrowck drop_adts thread"),
                        fns,
                    )
                })
            } else {
                (
                    tyq::copy_impls(refs.sw, ents),
                    tyq::drop_adts(refs.sw, ents, &refs.facts.lifetimes),
                    Cx::fn_calls_and_boxed(refs.facts),
                )
            };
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
            let cx = Cx { tys, f: refs.facts, w: refs.sw, ar, show, fn_calls, timing };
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
            let (errors, stats) = run_borrowck_lpt(&cx, &list, &which, threads, &done_flag);
            Done { errors, bodies: list, stats, snap_ms, check_ms: crate::pipeline::ms(t) }
        })
    else {
        return (None, vec![]);
    };
    (Some(Running { handle: Some(handle), lower_done, own, mode, t0 }), vec![])
}

/// Joins the parallel borrow check, records scoreboard notes/timings, reports/fails according to `Mode`, and returns
/// the owned `TypedBody` vector so the caller can parallel-drop it beside codegen.
pub(crate) fn finish(
    r: Option<Running>,
    sc: &mut crate::score::Score,
    ex: &concorde_expand::driver::Expander,
    facts: &Facts,
    user_file: &str,
    remap: &[(String, String)],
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
    let places = crate::errors::Places { ex, merged_old: &[], user_file, remap };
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
            let what = concorde_borrowck::headline(e);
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
    Err(format!("{}could not compile: {} borrow check error{s}", crate::errors::ALREADY_REPORTED_PREFIX, own_errors.len()))
}

#[cfg(test)]
mod tests {
    use super::{Mode, check_all_bodies_with, mode_from, plan_strided_lpt_indices};

    #[test]
    fn borrowck_defaults_to_own_crates_unless_keep_going_or_env_all() {
        assert!(!check_all_bodies_with(false, false));
        assert!(check_all_bodies_with(true, false));
        assert!(check_all_bodies_with(false, true));
        assert!(check_all_bodies_with(true, true));
    }

    #[test]
    fn borrowck_mode_defaults_on_with_explicit_opt_outs() {
        assert_eq!(mode_from(None, false), Mode::On);
        assert_eq!(mode_from(Some("1"), false), Mode::On);
        assert_eq!(mode_from(Some("on"), false), Mode::On);
        assert_eq!(mode_from(Some("0"), false), Mode::Off);
        assert_eq!(mode_from(Some("off"), false), Mode::Off);
        assert_eq!(mode_from(Some("report"), false), Mode::Report);
        assert_eq!(mode_from(Some("silent"), false), Mode::Silent);
        assert_eq!(mode_from(None, true), Mode::Report);
        assert_eq!(mode_from(Some("1"), true), Mode::On);
    }

    #[test]
    fn strided_lpt_borrowck_distributes_mega_bodies_evenly_and_pushes_tiny_to_tail() {
        // 80 active bodies with 4 mega-bodies (weights 10_000..10_003) deliberately placed at the END of the list.
        let mut active: Vec<(usize, usize)> = (0..76).map(|i| (i * 2, 10 + (i % 20))).collect();
        active.push((200, 10_000));
        active.push((201, 10_003));
        active.push((202, 10_001));
        active.push((203, 10_002));
        let order = plan_strided_lpt_indices(&active, 4, 16);
        assert_eq!(order.len(), active.len());
        // Exact 1-to-1 permutation of original active indices.
        let mut got_sorted = order.clone();
        got_sorted.sort_unstable();
        let mut want_sorted: Vec<usize> = active.iter().map(|&(idx, _)| idx).collect();
        want_sorted.sort_unstable();
        assert_eq!(got_sorted, want_sorted);
        // Each of the 4 leading chunks (`0..16`, `16..32`, `32..48`, `48..64`) starts with exactly 1 mega-body!
        assert_eq!(order[0], 201);
        assert_eq!(order[16], 203);
        assert_eq!(order[32], 202);
        assert_eq!(order[48], 200);
        // Tail chunk (`64..80`) contains only small bodies (weight <= 29).
        let weight_of = |idx: usize| active.iter().find(|&&(i, _)| i == idx).unwrap().1;
        assert!(order[64..].iter().all(|&idx| weight_of(idx) <= 29));
        // Partial band (`n < lanes * chunk`) also preserves 1-to-1 permutation without holes.
        let partial = plan_strided_lpt_indices(&active[..25], 4, 16);
        let mut p_sorted = partial.clone();
        p_sorted.sort_unstable();
        let mut pw_sorted: Vec<usize> = active[..25].iter().map(|&(idx, _)| idx).collect();
        pw_sorted.sort_unstable();
        assert_eq!(p_sorted, pw_sorted);
    }
}
