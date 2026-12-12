//! The clock pump: keeps the GPU busy while the CPU prepares the real work.
//!
//! The GPU's clocks ramp up over about 25 ms of continuous load, and the first 8 ms run at roughly a fifth of the
//! speed, so a few milliseconds of real work submitted to an idle GPU run several times slower than the same work
//! submitted to a warm one. The pump submits full-width FMA dispatches (about 0.1 ms each at full clocks, two in
//! flight at a time) from the moment its pipeline exists until the caller hands over real work, which recovers
//! most of the lost speed when the CPU still has about 4 ms or more of other work to do after the pipeline is ready.
//!
//! What did not work, measured: one long burn (it blocks the queue when it overshoots), a stop flag the kernel
//! reads from CPU memory (never observed in time), and a second queue (it does not run concurrently with the
//! first, so it adds nothing).
//!
//! Handing over: `pump_stop()` returns once no more pump work will ever be committed; the at most two buffers
//! already queued run first, so the real work waits behind at most about 0.1 to 0.2 ms of pump work at full clocks.
//! Measured (`bench_pump handover=1`): a one-thread kernel committed right after `pump_stop` starts on the GPU
//! 0.22 ms after the commit, against 0.5 to 0.6 ms on an idle GPU with no pump, so handing over costs nothing.
//! `CommandBatch::commit` calls it, so real work stops the pump by itself; call `pump_start` again to resume.
//! The pump also ends on its own after `PumpConfig::max_ms`, so a forgotten stop cannot go on forever.

use std::collections::VecDeque;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{
    MTLBuffer, MTLCommandBuffer, MTLCommandEncoder, MTLCommandQueue, MTLComputeCommandEncoder, MTLComputePipelineState,
    MTLDevice, MTLResourceOptions, MTLSize,
};

use super::prewarm::{LibBuild, register};
use super::{BootGpu, threads};
use crate::build::LibrarySpec;
use crate::sendable::Shared;

const SOURCE: &str = "#include <metal_stdlib>
using namespace metal;
kernel void boot_pump_fma(device float* out [[buffer(0)]], constant uint& iters [[buffer(1)]],
                          uint gid [[thread_position_in_grid]]) {
    float x = float(gid) * 1e-7f + 1.0f;
    float y = 0.5f;
    for (uint i = 0; i < iters; i++) {
        x = fma(x, 1.0000001f, y);
        y = fma(y, 0.9999999f, x * 1e-9f);
    }
    out[gid] = x + y;
}
";

const SPEC: LibrarySpec<'static> =
    LibrarySpec { label: "boot_pump", sources: &[("boot_pump.metal", SOURCE)], kernels: &["boot_pump_fma"] };

/// Threads of every pump dispatch (a full-width grid: 4 MiB of output).
const GRID: usize = 1 << 20;

/// Pump parameters. The defaults are the best measured on an M5 Pro.
#[derive(Clone, Copy, Debug)]
pub struct PumpConfig {
    /// FMA loop iterations per thread: 90 is about 0.1 ms of GPU time at full clocks.
    pub iters: u32,
    /// Command buffers kept queued: the one running and `inflight - 1` behind it.
    pub inflight: usize,
    /// The pump ends itself after this long.
    pub max_ms: u64,
}

impl Default for PumpConfig {
    fn default() -> Self {
        Self { iters: 90, inflight: 2, max_ms: 250 }
    }
}

/// What a pump run did.
#[derive(Clone, Copy, Debug, Default)]
pub struct PumpStats {
    /// Command buffers committed.
    pub command_buffers: u32,
    /// Milliseconds from `pump_start` until the first commit (device, library and pipeline were not ready before).
    pub first_commit_ms: f64,
    /// Milliseconds from `pump_start` until the last commit or the stop, whichever came last.
    pub ran_ms: f64,
}

#[derive(Default)]
struct Ctl {
    running: bool,
    epoch: u64,
    started: Option<Instant>,
    stats: PumpStats,
}

static CTL: Mutex<Ctl> = Mutex::new(Ctl {
    running: false,
    epoch: 0,
    started: None,
    stats: PumpStats { command_buffers: 0, first_commit_ms: 0.0, ran_ms: 0.0 },
});
/// Mirrors `Ctl::running`, so `pump_handover` costs one load when no pump runs.
static ACTIVE: AtomicBool = AtomicBool::new(false);

fn ctl() -> std::sync::MutexGuard<'static, Ctl> {
    CTL.lock().unwrap_or_else(|e| e.into_inner())
}

/// Starts pumping with the default configuration. Returns immediately; the pump thread waits for the device,
/// builds its pipeline (starting boot first if needed) and submits until `pump_stop`. Does nothing if running.
pub fn pump_start() {
    pump_start_with(PumpConfig::default());
}

pub fn pump_start_with(cfg: PumpConfig) {
    super::start();
    let started = Instant::now();
    let epoch = {
        let mut c = ctl();
        if c.running {
            return;
        }
        c.running = true;
        c.epoch += 1;
        c.started = Some(started);
        c.stats = PumpStats::default();
        ACTIVE.store(true, Ordering::Release);
        c.epoch
    };
    let build = register(&[SPEC]).remove(0);
    threads::spawn(move || run(epoch, started, cfg, build));
}

/// Ends the pump: after this returns it never commits again. Returns what the run did (all zero if none ran).
/// Does not wait for the queued pump buffers, which run ahead of anything committed afterwards.
pub fn pump_stop() -> PumpStats {
    let mut c = ctl();
    if c.running {
        c.running = false;
        ACTIVE.store(false, Ordering::Release);
        finish_stats(&mut c);
    }
    c.stats
}

/// The statistics of the current or most recent run.
pub fn pump_stats() -> PumpStats {
    let mut c = ctl();
    if c.running {
        finish_stats(&mut c);
    }
    c.stats
}

fn finish_stats(c: &mut Ctl) {
    if let Some(t) = c.started {
        c.stats.ran_ms = t.elapsed().as_secs_f64() * 1000.0;
    }
}

/// Called when real work is committed: stops a running pump.
pub(crate) fn pump_handover() {
    if ACTIVE.load(Ordering::Acquire) {
        pump_stop();
    }
}

/// The pump's pipeline and output buffer, built once per process.
struct Kit {
    pso: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    out: Retained<ProtocolObject<dyn MTLBuffer>>,
}

fn kit(gpu: &BootGpu, build: &Arc<LibBuild>) -> Option<&'static Shared<Kit>> {
    static KIT: OnceLock<Option<Shared<Kit>>> = OnceLock::new();
    KIT.get_or_init(|| {
        let built = build.wait().ok()?;
        let pso = built.psos.into_iter().next()?.1;
        let out = gpu.device().newBufferWithLength_options(GRID * 4, MTLResourceOptions::StorageModeShared)?;
        Some(Shared(Kit { pso, out }))
    })
    .as_ref()
}

fn encode(gpu: &BootGpu, kit: &Kit, iters: u32) -> Option<Retained<ProtocolObject<dyn MTLCommandBuffer>>> {
    let cmd = gpu.queue().commandBuffer()?;
    let enc = cmd.computeCommandEncoder()?;
    enc.setComputePipelineState(&kit.pso);
    unsafe {
        enc.setBuffer_offset_atIndex(Some(&kit.out), 0, 0);
        enc.setBytes_length_atIndex(NonNull::from(&iters).cast(), 4, 1);
    }
    enc.dispatchThreads_threadsPerThreadgroup(
        MTLSize { width: GRID, height: 1, depth: 1 },
        MTLSize { width: 256, height: 1, depth: 1 },
    );
    enc.endEncoding();
    Some(cmd)
}

/// The pump thread: wait for the device and pipeline, then commit buffers, keeping `inflight` queued.
fn run(epoch: u64, started: Instant, cfg: PumpConfig, build: Arc<LibBuild>) {
    let Ok(gpu) = super::device() else { return };
    let Some(kit) = kit(gpu, &build) else { return };
    // No GPU work without the cross-process lock (and the tripwire check), the pump's included.
    crate::guard::acquire_process_lock();
    let deadline = started + Duration::from_millis(cfg.max_ms);
    let mut queued: VecDeque<(Retained<ProtocolObject<dyn MTLCommandBuffer>>, u64)> = VecDeque::new();
    while Instant::now() < deadline {
        let Some(cmd) = encode(gpu, &kit.0, cfg.iters) else { break };
        let flight = {
            // The commit happens under the lock `pump_stop` takes, so after a stop returns nothing more follows.
            let mut c = ctl();
            if !c.running || c.epoch != epoch {
                break;
            }
            let kernels = vec![crate::flight::pipeline_addr(&kit.0.pso)];
            let flight = crate::flight::register(&cmd, kernels, "pump", None);
            cmd.commit();
            if c.stats.command_buffers == 0 {
                c.stats.first_commit_ms = started.elapsed().as_secs_f64() * 1000.0;
            }
            c.stats.command_buffers += 1;
            flight
        };
        queued.push_back((cmd, flight));
        while queued.len() > cfg.inflight.max(1) {
            if let Some((oldest, flight)) = queued.pop_front() {
                let _watch = crate::guard::WaitWatch::start(flight);
                oldest.waitUntilCompleted();
            }
        }
    }
    {
        let mut c = ctl();
        if c.running && c.epoch == epoch {
            c.running = false;
            ACTIVE.store(false, Ordering::Release);
            finish_stats(&mut c);
        }
    }
    for (cmd, flight) in queued {
        let _watch = crate::guard::WaitWatch::start(flight);
        cmd.waitUntilCompleted();
    }
}
