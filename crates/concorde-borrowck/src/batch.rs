//! The check of every body with the dataflow solved on the GPU (`CONCORDE_BORROWCK_GPU`): the bodies are walked and
//! their problems readied on CPU threads, every body's liveness, moves and initializations solved in one batch on the
//! GPU (`gpu::Gpu::solve`), the loans' transfer made on the CPU from the liveness, the loans solved in a second batch,
//! then every body's points checked on CPU threads. A problem beyond the kernel's caps (more than `gpu::NB_CAP`
//! blocks, the longest lanes, which one CPU thread runs faster) or out of fuel is solved on the CPU. With `compare`,
//! every item's GPU result is checked against the twin's (`gpu::twin`).

use crate::check::{self, State};
use crate::{BodyErrors, Cx, Error, Scratch, Stats, flow, gpu};
use concorde_check::typed::TypedBody;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

/// A body kept between the stages.
struct Kept {
    index: usize,
    def: u32,
    ir: crate::ir::Ir,
    fs: flow::Scratch,
    errors: Vec<Error>,
}

/// What the GPU did.
#[derive(Default, Debug, Clone)]
pub struct GpuStats {
    pub items: [usize; 2],
    pub cpu_problems: usize,
    pub gpu_ms: f64,
    pub buffers: usize,
    pub fuel_out: usize,
    pub mismatches: usize,
    /// Wall ms: the walk (with the GPU's setup beside), the first batch, the loans' transfer, the second batch, the
    /// checks; the GPU's setup alone.
    pub stage_ms: [f64; 6],
}

/// Runs `f` on every element of `v` on `threads` threads (chunks of 32 claimed in order), each thread with state of
/// its own (`init`).
fn par_with<T: Send, S>(v: &mut [T], threads: usize, init: impl Fn() -> S + Sync, f: impl Fn(&mut S, &mut T) + Sync) {
    let next = AtomicUsize::new(0);
    let chunks: Vec<std::sync::Mutex<&mut [T]>> = v.chunks_mut(32).map(std::sync::Mutex::new).collect();
    std::thread::scope(|s| {
        for _ in 0..threads.max(1) {
            s.spawn(|| {
                let mut st = init();
                loop {
                    let c = next.fetch_add(1, Relaxed);
                    let Some(m) = chunks.get(c) else { break };
                    let mut g = m.lock().unwrap_or_else(|e| e.into_inner());
                    for x in g.iter_mut() {
                        f(&mut st, x);
                    }
                }
            });
        }
    });
}

fn par<T: Send>(v: &mut [T], threads: usize, f: impl Fn(&mut T) + Sync) {
    par_with(v, threads, || (), |_, x| f(x));
}

/// Solves the problems `(kept, analysis)` of `jobs` on the GPU (those within its caps) and the CPU (the rest).
fn solve_batch(
    kept: &mut [Kept],
    jobs: &[(usize, u8)],
    g: &gpu::Gpu,
    compare: bool,
    gs: &mut GpuStats,
    round: usize,
) -> Result<(), String> {
    let mut b = gpu::Batch::default();
    let mut on_gpu: Vec<(usize, u8, u32)> = vec![];
    let mut on_cpu: Vec<(usize, u8)> = vec![];
    for &(k, a) in jobs {
        let kp = &kept[k];
        let (s, fs) = (&kp.fs.state, &kp.fs);
        let (gen_, kill) = check::gen_kill(s, a);
        let w = match a {
            0 => s.lw,
            1 => s.lfw,
            2 => s.mfw,
            _ => s.iw,
        };
        let (off, adj) = if a == 0 { (&fs.succ_off, &fs.succ) } else { (&fs.pred_off, &fs.pred) };
        match b.add(s.nb, off, adj, w, gen_, kill, a == 0) {
            Some(p) => on_gpu.push((k, a, p)),
            None => on_cpu.push((k, a)),
        }
    }
    let items = b.items();
    gs.items[round] += items.len();
    let (out, status, ms, bufs) = g.solve(&b, &items, gpu::PASS_CAP)?;
    gs.gpu_ms += ms;
    gs.buffers += bufs;
    if compare {
        let (tout, tstatus) = gpu::twin(&b, &items, gpu::PASS_CAP);
        if tout != out || tstatus != status {
            gs.mismatches += 1;
        }
    }
    // A problem with an item out of fuel goes to the CPU.
    let mut fuel_out = vec![false; b.probs.len()];
    for (&it, &st) in items.iter().zip(&status) {
        if st == gpu::FUEL {
            fuel_out[(it >> 8) as usize] = true;
        }
    }
    for &(k, a, p) in &on_gpu {
        if fuel_out[p as usize] {
            gs.fuel_out += 1;
            on_cpu.push((k, a));
            continue;
        }
        let pr = b.probs[p as usize];
        let (nb, w, w0) = (pr[1] as usize, pr[2] as usize, pr[3] as usize);
        let kp = &mut kept[k];
        let mut s = std::mem::take(&mut kp.fs.state);
        check::take_solution(&kp.fs, &mut s, a, &out[w0..w0 + nb * w]);
        kp.fs.state = s;
    }
    gs.cpu_problems += on_cpu.len();
    let mut st = Stats::default();
    for &(k, a) in &on_cpu {
        let kp = &mut kept[k];
        let mut s = std::mem::take(&mut kp.fs.state);
        if a == 1 {
            check::solve_loans(&mut kp.fs, &mut s, &mut st);
        } else {
            // (Solves all of the body's first problems; the GPU's are the same values.)
            check::solve_first(&mut kp.fs, &mut s, &mut st);
        }
        kp.fs.state = s;
    }
    Ok(())
}

/// `check_all` with the dataflow on the GPU (falls back cleanly to the CPU twin when `!Capabilities::global().has_gpu()`).
pub fn check_all_gpu(
    cx: &Cx<'_>,
    bodies: &[Arc<TypedBody>],
    which: &[bool],
    threads: usize,
    compare: bool,
) -> Result<(Vec<BodyErrors>, Stats, GpuStats), String> {
    if !concorde_cpu::Capabilities::global().has_gpu() {
        let (errors, stats) = crate::check_all(cx, bodies, which, threads);
        return Ok((errors, stats, GpuStats::default()));
    }
    let mut st = Stats::default();
    let mut gs = GpuStats::default();
    // Walk and ready every body (parallel); keep those with problems. Meanwhile this thread makes the GPU's context
    // and pipeline.
    let mut slots: Vec<(usize, Option<Kept>, Stats)> = (0..bodies.len()).map(|i| (i, None, Stats::default())).collect();
    let mut made = None;
    let t0 = std::time::Instant::now();
    let mut gpu_ms = 0.0;
    std::thread::scope(|scope| {
        let slots = &mut slots;
        scope.spawn(move || walk_all(cx, bodies, which, threads, slots));
        made = Some(gpu::Gpu::new().and_then(|g| g.warm().map(|_| g)));
        gpu_ms = t0.elapsed().as_secs_f64() * 1e3;
    });
    gs.stage_ms[0] = t0.elapsed().as_secs_f64() * 1e3;
    gs.stage_ms[5] = gpu_ms;
    let g = made.expect("the GPU's context")?;
    let mut kept: Vec<Kept> = vec![];
    for (_, k, s) in slots {
        st.add(&s);
        if let Some(k) = k {
            kept.push(k);
        }
    }
    kept_rest(kept, &g, threads, compare, st, gs)
}

/// Walks and readies every body (parallel).
fn walk_all(
    cx: &Cx<'_>,
    bodies: &[Arc<TypedBody>],
    which: &[bool],
    threads: usize,
    slots: &mut [(usize, Option<Kept>, Stats)],
) {
    par_with(slots, threads, Scratch::default, |sc, (i, out, st)| {
        if !which.get(*i).copied().unwrap_or(false) {
            st.skipped += 1;
            return;
        }
        let tb = &bodies[*i];
        let Ok(errors) = crate::build::build(cx, tb, sc) else {
            st.gave_up += 1;
            return;
        };
        st.bodies += 1;
        let mut fs = flow::Scratch::default();
        let mut s = State::default();
        if check::prepare(&sc.ir, &mut fs, &mut s) {
            fs.state = s;
            let ir = std::mem::take(&mut sc.ir);
            *out = Some(Kept { index: *i, def: tb.def, ir, fs, errors });
        } else if !errors.is_empty() {
            *out = Some(Kept { index: *i, def: tb.def, ir: crate::ir::Ir::default(), fs, errors });
        }
    });
}

/// The stages after the walk: the batches on the GPU, the loans' transfer, the checks.
fn kept_rest(
    mut kept: Vec<Kept>,
    g: &gpu::Gpu,
    threads: usize,
    compare: bool,
    st: Stats,
    mut gs: GpuStats,
) -> Result<(Vec<BodyErrors>, Stats, GpuStats), String> {
    // Liveness, moves, initializations.
    let jobs: Vec<(usize, u8)> = kept
        .iter()
        .enumerate()
        .flat_map(|(k, kp)| check::first_problems(&kp.fs.state).into_iter().map(move |(a, _, _)| (k, a)))
        .collect();
    let t = std::time::Instant::now();
    solve_batch(&mut kept, &jobs, g, compare, &mut gs, 0)?;
    gs.stage_ms[1] = t.elapsed().as_secs_f64() * 1e3;
    let t = std::time::Instant::now();
    // The loans' transfer (parallel), then the loans.
    par(&mut kept, threads, |kp| {
        if kp.fs.state.needs.loans {
            let mut s = std::mem::take(&mut kp.fs.state);
            check::loan_transfer(&kp.ir, &mut kp.fs, &mut s);
            kp.fs.state = s;
        }
    });
    let jobs: Vec<(usize, u8)> =
        kept.iter().enumerate().filter(|(_, kp)| kp.fs.state.needs.loans).map(|(k, _)| (k, 1)).collect();
    gs.stage_ms[2] = t.elapsed().as_secs_f64() * 1e3;
    let t = std::time::Instant::now();
    solve_batch(&mut kept, &jobs, g, compare, &mut gs, 1)?;
    gs.stage_ms[3] = t.elapsed().as_secs_f64() * 1e3;
    let t = std::time::Instant::now();
    // The walk (parallel).
    par(&mut kept, threads, |kp| {
        if kp.fs.state.nb > 0 && (kp.fs.state.needs.loans || kp.fs.state.needs.moves || kp.fs.state.needs.inits) {
            let mut e = check::walk(&kp.ir, &kp.fs, &kp.fs.state);
            kp.errors.append(&mut e);
        }
        crate::group(&mut kp.errors);
    });
    gs.stage_ms[4] = t.elapsed().as_secs_f64() * 1e3;
    let out = kept
        .into_iter()
        .filter(|k| !k.errors.is_empty())
        .map(|k| BodyErrors { index: k.index, def: k.def, errors: k.errors })
        .collect();
    Ok((out, st, gs))
}
