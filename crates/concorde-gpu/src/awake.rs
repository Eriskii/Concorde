//! GPU keep-awake lease: keeps a tiny bounded one-thread kernel (`mk_count_0`: 10,000 steps, 10 ms worst case by
//! construction, ~4 ms in practice) running back to back on its own command queue, two in flight, until dropped.
//! Keeps the GPU awake without saturating compute cores or interfering with real work, and checks a shared-memory
//! cancel flag every 32 steps (~12 us) so `Awake::drop` / `finish` drains in `< 0.1 ms`.

use std::collections::VecDeque;
use std::ffi::c_void;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;

use objc2::Message;
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{
    MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandEncoder, MTLCommandQueue, MTLComputeCommandEncoder,
    MTLDevice, MTLSize,
};

use crate::buffer::GpuBuffer;
use crate::build::LibrarySpec;
use crate::context::MetalContext;
use crate::guard::{self, WaitWatch};
use crate::safety;
use crate::sendable::Shared;

pub const MSL: &str = r#"#include <metal_stdlib>
using namespace metal;

struct AwakeParams {
    uint steps;
    uint burn;
};

kernel void mk_count_0(device atomic_uint* outbox [[buffer(0)]], device uint* log [[buffer(1)]],
                       constant AwakeParams& p [[buffer(2)]], uint tid [[thread_position_in_grid]]) {
    if (tid != 0u) {
        return;
    }
    float x = 1.0f, y = 0.5f;
    uint burn = min(p.burn, 32u);
    uint ran = 0u;
    for (uint i = 1u; i <= p.steps; i++) {
        if ((i & 7u) == 1u && atomic_fetch_or_explicit(&outbox[32], 0u, memory_order_relaxed) != 0u) {
            break;
        }
        for (uint k = 0u; k < burn; k++) {
            x = fma(x, 1.0000001f, y);
        }
        atomic_store_explicit(&outbox[0], i, memory_order_relaxed);
        ran = i;
    }
    log[0] = ran;
    log[1] = as_type<uint>(x);
}
"#;

pub const SPEC: LibrarySpec<'static> =
    LibrarySpec { label: "awake", sources: &[("awake", MSL)], kernels: &["mk_count_0"] };

const STEPS: u32 = 1_500;
const BURN: u32 = 32;
/// Grace period after real GPU work completes before resuming keep-awake commits: keeps GPU clocks warm during long
/// CPU phases (`bodies`, `tables`, `lower`) while preventing spurious leases during short gaps (`resolve -> collect`,
/// `codegen GPU -> write_file -> Awake::drop`, saving ~1.2 ms at exit).
const RESUME_GRACE: std::time::Duration = std::time::Duration::from_millis(2);
/// Separate 128-byte cache line for the CPU->GPU cancel flag (`outbox[32]`) so GPU writes to `outbox[0]` never hold
/// the cancel line dirty in L1 cache.
const CANCEL_SLOT: usize = 32;

#[derive(Default)]
struct AwakeState {
    stopped: bool,
    paused: bool,
}

struct AwakeControl {
    out: Shared<GpuBuffer<u32>>,
    state: Mutex<AwakeState>,
    cv: Condvar,
}

impl AwakeControl {
    #[inline]
    fn write_cancel(&self, v: u32) {
        // SAFETY: `out` is a 64-element `StorageModeShared` `MTLBuffer` kept alive by `Arc` past GPU completion;
        // `CANCEL_SLOT` lives on its own 128-byte cache line and is checked via device-coherent atomic RMW every 8 steps.
        let cancel = unsafe { &*(self.out.0.as_ptr().cast::<AtomicU32>().add(CANCEL_SLOT)) };
        cancel.store(v, Ordering::Release);
    }

    fn pause(&self) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.paused = true;
        self.write_cancel(1);
    }

    fn resume(&self) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.paused = false;
        if !st.stopped {
            self.write_cancel(0);
        }
        self.cv.notify_all();
    }

    fn stop(&self) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.stopped = true;
        self.write_cancel(1);
        self.cv.notify_all();
    }
}

static ACTIVE_COUNT: AtomicUsize = AtomicUsize::new(0);
static ACTIVE_CONTROLS: Mutex<Vec<Arc<AwakeControl>>> = Mutex::new(Vec::new());

/// Called by `flight::register` when real (non-awake) GPU work begins: cancels any running keep-awake kernel within
/// ~3 us and pauses new lease commits so real batches never stall behind keep-awake spinning.
pub(crate) fn pause_for_real_work() {
    if ACTIVE_COUNT.load(Ordering::Acquire) == 0 {
        return;
    }
    let ctrls = ACTIVE_CONTROLS.lock().unwrap_or_else(|e| e.into_inner());
    for c in ctrls.iter() {
        c.pause();
    }
}

/// Called by `guard::release_lock_when_idle` so running keep-awake leases cancel in ~12 us and never re-acquire `flock`.
pub(crate) fn pause_for_lock_release() {
    pause_for_real_work();
}

/// Called by `flight::retire` when the last real GPU command buffer completes: resumes keep-awake leases so GPU
/// clocks stay warm across CPU-only compilation phases. Re-checks `has_real_flights()` and `lock_is_held()` under
/// `ACTIVE_CONTROLS` so a delayed GCD completion callback cannot race ahead of a newly-committed real batch or a
/// released/deferred GPU lock.
pub(crate) fn resume_when_idle() {
    if ACTIVE_COUNT.load(Ordering::Acquire) == 0 {
        return;
    }
    let ctrls = ACTIVE_CONTROLS.lock().unwrap_or_else(|e| e.into_inner());
    if crate::flight::has_real_flights() || !crate::guard::lock_is_held() {
        return;
    }
    for c in ctrls.iter() {
        c.resume();
    }
}

struct ActiveGuard(Arc<AwakeControl>);

impl Drop for ActiveGuard {
    fn drop(&mut self) {
        let mut ctrls = ACTIVE_CONTROLS.lock().unwrap_or_else(|e| e.into_inner());
        ctrls.retain(|c| !Arc::ptr_eq(c, &self.0));
        ACTIVE_COUNT.store(ctrls.len(), Ordering::Release);
    }
}

/// Keeps a bounded one-thread keep-awake lease (`mk_count_0`) running back to back on a dedicated command queue,
/// two command buffers in flight, while the GPU is otherwise idle (yielding in ~3 us whenever real GPU work starts)
/// until [`Awake::finish`] or drop. Becomes a zero-cost no-op when no Metal device is active or
/// `Capabilities::global().has_gpu()` is false (e.g. paravirtualized/headless CI VMs).
pub struct Awake {
    ctrl: Option<Arc<AwakeControl>>,
    thread: Option<JoinHandle<Result<usize, String>>>,
}

impl Awake {
    pub fn start(ctx: &mut MetalContext) -> Result<Self, String> {
        if !ctx.has_device() || !concorde_cpu::Capabilities::global().has_gpu() {
            return Ok(Self { ctrl: None, thread: None });
        }
        if !ctx.has_library(SPEC.label) {
            ctx.add_libraries(&[SPEC])?;
        }
        let pso = ctx.pipeline("mk_count_0").retain();
        let queue = ctx.metal_device().newCommandQueue().ok_or_else(|| "no command queue".to_string())?;
        let out = ctx.alloc_zeroed::<u32>(64)?;
        let log = ctx.alloc_zeroed::<u32>(4)?;
        safety::check_budget("awake lease", STEPS as f64 * safety::POLL_STEP_NS / 1e6)?;
        let initially_paused = crate::flight::has_real_flights() || !crate::guard::lock_is_held();
        let ctrl = Arc::new(AwakeControl {
            out: Shared(out),
            state: Mutex::new(AwakeState { stopped: false, paused: initially_paused }),
            cv: Condvar::new(),
        });
        if initially_paused {
            ctrl.write_cancel(1);
        }
        {
            let mut ctrls = ACTIVE_CONTROLS.lock().unwrap_or_else(|e| e.into_inner());
            ctrls.push(ctrl.clone());
            ACTIVE_COUNT.store(ctrls.len(), Ordering::Release);
            // Re-check after registration so we cannot miss a 0->1 or 1->0 transition or lock release that raced push.
            if crate::flight::has_real_flights() || !crate::guard::lock_is_held() {
                ctrl.pause();
            } else {
                ctrl.resume();
            }
        }
        let ctrl_bg = ctrl.clone();
        let kit = Shared((pso, queue, log));
        let thread = std::thread::Builder::new()
            .name("concorde-gpu-awake".into())
            .spawn(move || {
                let _active = ActiveGuard(ctrl_bg.clone());
                let kit = kit;
                let (pso, queue, log) = &kit.0;
                let out = &ctrl_bg.out.0;
                let mut live: VecDeque<(Retained<ProtocolObject<dyn MTLCommandBuffer>>, u64)> = VecDeque::new();
                let mut leases = 0usize;
                let params = [STEPS, BURN];
                loop {
                    let paused = {
                        let st = ctrl_bg.state.lock().unwrap_or_else(|e| e.into_inner());
                        if st.stopped {
                            break;
                        }
                        st.paused
                    };
                    if paused {
                        while let Some((old, id)) = live.pop_front() {
                            wait_cmd(&old, id)?;
                        }
                        let mut st = ctrl_bg.state.lock().unwrap_or_else(|e| e.into_inner());
                        while st.paused && !st.stopped {
                            st = ctrl_bg.cv.wait(st).unwrap_or_else(|e| e.into_inner());
                        }
                        if st.stopped {
                            break;
                        }
                        // Wait a short grace window after real GPU work completes so rapid back-to-back batches
                        // (`resolve -> collect`) and `codegen -> write_file -> Awake::drop` never launch a fresh
                        // keep-awake kernel right before stopping.
                        let deadline = std::time::Instant::now() + RESUME_GRACE;
                        while !st.paused && !st.stopped {
                            let Some(rem) = deadline.checked_duration_since(std::time::Instant::now()) else {
                                break;
                            };
                            let (guard, res) = ctrl_bg.cv.wait_timeout(st, rem).unwrap_or_else(|e| e.into_inner());
                            st = guard;
                            if res.timed_out() {
                                break;
                            }
                        }
                        if st.stopped {
                            break;
                        }
                        continue;
                    }
                    let cmd = queue.commandBuffer().ok_or_else(|| "no command buffer".to_string())?;
                    let enc = cmd.computeCommandEncoder().ok_or_else(|| "no compute encoder".to_string())?;
                    enc.setComputePipelineState(pso);
                    // SAFETY: buffers are retained by the command buffer once bound; params is 8 bytes.
                    unsafe {
                        enc.setBuffer_offset_atIndex(Some(out.raw()), 0, 0);
                        enc.setBuffer_offset_atIndex(Some(log.raw()), 0, 1);
                        enc.setBytes_length_atIndex(
                            NonNull::from(&params).cast::<c_void>(),
                            std::mem::size_of_val(&params),
                            2,
                        );
                    }
                    enc.dispatchThreadgroups_threadsPerThreadgroup(
                        MTLSize { width: 1, height: 1, depth: 1 },
                        MTLSize { width: 32, height: 1, depth: 1 },
                    );
                    enc.endEncoding();
                    let Some(flight) = crate::flight::register_awake(&cmd) else {
                        let mut st = ctrl_bg.state.lock().unwrap_or_else(|e| e.into_inner());
                        if !st.stopped {
                            st.paused = true;
                        }
                        continue;
                    };
                    cmd.commit();
                    leases += 1;
                    live.push_back((cmd, flight));
                    while !live.is_empty() {
                        let (old, id) = live.pop_front().unwrap();
                        wait_cmd(&old, id)?;
                    }
                }
                for (cmd, id) in live {
                    wait_cmd(&cmd, id)?;
                }
                Ok(leases)
            })
            .map_err(|e| format!("failed to spawn awake thread: {e}"))?;
        Ok(Self { ctrl: Some(ctrl), thread: Some(thread) })
    }

    fn signal_stop(&self) {
        if let Some(ctrl) = &self.ctrl {
            ctrl.stop();
        }
    }

    /// Stops the keep-awake thread, waits for in-flight leases to finish, and returns how many leases ran.
    pub fn finish(mut self) -> Result<usize, String> {
        self.signal_stop();
        match self.thread.take() {
            Some(t) => t.join().map_err(|_| "the awake thread panicked".to_string())?,
            None => Ok(0),
        }
    }
}

impl Drop for Awake {
    fn drop(&mut self) {
        self.signal_stop();
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

fn wait_cmd(cmd: &ProtocolObject<dyn MTLCommandBuffer>, flight: u64) -> Result<(), String> {
    let _watch = WaitWatch::start(flight);
    cmd.waitUntilCompleted();
    crate::flight::retire(flight);
    if cmd.status() == MTLCommandBufferStatus::Error {
        let msg = cmd.error().map(|e| e.localizedDescription().to_string()).unwrap_or_default();
        return Err(format!("Metal command buffer failed: {msg}"));
    }
    let (start, end) = (cmd.GPUStartTime(), cmd.GPUEndTime());
    let ms = if end > start { (end - start) * 1000.0 } else { 0.0 };
    if ms > guard::max_gpu_ms() {
        return Err(format!("awake lease ran {ms:.1} ms on the GPU, over CONCORDE_GPU_MAX_MS"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs::OpenOptions;
    use std::os::fd::AsRawFd;
    use std::time::{Duration, Instant};

    #[test]
    fn awake_respects_release_lock_when_idle_and_drop_never_hangs_on_external_flock() {
        let mut ctx = MetalContext::empty().unwrap();
        if !ctx.has_device() || !concorde_cpu::Capabilities::global().has_gpu() {
            return;
        }
        guard::acquire_process_lock();
        let awake = Awake::start(&mut ctx).unwrap();
        // Let at least one lease start, then release the cross-process lock.
        std::thread::sleep(Duration::from_millis(5));
        guard::release_lock_when_idle();

        let lock_path = std::env::temp_dir().join("concorde-gpu.lock");
        let probe = OpenOptions::new().create(true).truncate(false).write(true).open(&lock_path).unwrap();
        // Wait briefly for any in-flight awake lease to drain via cancel flag and release the flock.
        let deadline = Instant::now() + Duration::from_secs(2);
        let mut acquired = false;
        while Instant::now() < deadline {
            // SAFETY: valid open file descriptor.
            if unsafe { libc::flock(probe.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } == 0 {
                acquired = true;
                break;
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        if std::env::var_os("CONCORDE_GPU_LOCK").is_none_or(|v| v != "0") {
            // (Another process may have been faster. For what follows that is the same: somebody else has the lock.)
            assert!(acquired || !guard::holds_flock(), "Awake must yield and allow release_lock_when_idle() to unlock flock");
        }
        // Hold the external flock across RESUME_GRACE and across Awake::finish() — must stay unlocked and never hang!
        std::thread::sleep(Duration::from_millis(10));
        let t0 = Instant::now();
        let _ = awake.finish();
        assert!(t0.elapsed() < Duration::from_secs(1), "Awake::finish() must never block on another process's flock");
        if acquired {
            // SAFETY: valid open file descriptor we locked above.
            unsafe { libc::flock(probe.as_raw_fd(), libc::LOCK_UN) };
        }
    }
}
