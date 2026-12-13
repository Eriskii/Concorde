//! The probe rig: a `MetalContext` (it takes the cross-process GPU lock, refuses to start while the tripwire is set,
//! and starts the watchdog), a raw command queue of our own beside it, buffers of every kind the probes compare, and
//! watched waits for command buffers made outside `CommandBatch`.

use std::sync::atomic::AtomicU32;

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{
    MTLBuffer, MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandEncoder, MTLCommandQueue, MTLComputeCommandEncoder,
    MTLComputePipelineState, MTLDevice, MTLResourceOptions, MTLSize,
};

use concorde_gpu::{GpuBuffer, MetalContext, WaitWatch};

use crate::clock::{gpu_ns, now_ns};

pub type Cmd = Retained<ProtocolObject<dyn MTLCommandBuffer>>;
pub type Queue = Retained<ProtocolObject<dyn MTLCommandQueue>>;
pub type Pso = ProtocolObject<dyn MTLComputePipelineState>;

/// How a buffer the CPU and GPU share is made (`Rig::buffer`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mem {
    /// `newBufferWithLength`, `StorageModeShared`, hazard tracking on (what `MetalContext::alloc_buffer` makes).
    Shared,
    /// The same with `HazardTrackingModeUntracked`.
    Untracked,
    /// Shared and untracked with `CPUCacheModeWriteCombined`: the CPU's stores bypass its caches.
    WriteCombined,
    /// CPU pages (`concorde_cpu::PageBuf`) wrapped without a copy (`MetalContext::wrap_pages`).
    Wrapped,
}

impl Mem {
    pub const ALL: [Mem; 4] = [Mem::Shared, Mem::Untracked, Mem::WriteCombined, Mem::Wrapped];

    pub fn name(self) -> &'static str {
        match self {
            Mem::Shared => "shared",
            Mem::Untracked => "shared untracked",
            Mem::WriteCombined => "write-combined",
            Mem::Wrapped => "wrapped pages",
        }
    }
}

pub struct Rig {
    pub ctx: MetalContext,
    /// A queue of our own for raw command buffers (`CommandBatch` uses the context's).
    pub queue: Queue,
}

/// Panics if the tripwire is set: no probe touches the GPU after a watchdog abort.
pub fn refuse_if_tripped() {
    let path = std::env::temp_dir().join("concorde-gpu.tripped");
    assert!(!path.exists(), "the GPU tripwire {} is set: stop all GPU work and report", path.display());
}

impl Rig {
    pub fn new() -> Result<Self, String> {
        refuse_if_tripped();
        let ctx = MetalContext::empty()?;
        let queue = ctx.metal_device().newCommandQueue().ok_or("no command queue")?;
        Ok(Self { ctx, queue })
    }

    pub fn device(&self) -> &ProtocolObject<dyn MTLDevice> {
        self.ctx.metal_device()
    }

    /// Compiles one library now (every kernel's pipeline made) and returns nothing; `pso` gives the pipelines.
    pub fn library(&mut self, label: &str, source: &str, kernels: &[&str]) -> Result<(), String> {
        if self.ctx.has_library(label) {
            return Ok(());
        }
        self.ctx.add_library(label, &[(label, source)], kernels)
    }

    pub fn pso(&self, kernel: &str) -> &Pso {
        self.ctx.pipeline(kernel)
    }

    /// A zeroed buffer of `words` u32 words, made the `mem` way.
    pub fn buffer(&self, mem: Mem, words: usize) -> Result<GpuBuffer<u32>, String> {
        let bytes = (words * 4).max(16);
        let opts = |o: MTLResourceOptions| {
            self.device()
                .newBufferWithLength_options(bytes, o)
                .map(|raw| GpuBuffer::from_metal_buffer(raw, words))
                .ok_or_else(|| format!("Metal failed to allocate {bytes} bytes"))
        };
        match mem {
            Mem::Shared => self.ctx.alloc_zeroed(words),
            Mem::Untracked => {
                opts(MTLResourceOptions::StorageModeShared | MTLResourceOptions::HazardTrackingModeUntracked)
            }
            Mem::WriteCombined => opts(
                MTLResourceOptions::StorageModeShared
                    | MTLResourceOptions::HazardTrackingModeUntracked
                    | MTLResourceOptions::CPUCacheModeWriteCombined,
            ),
            Mem::Wrapped => {
                let pages = concorde_cpu::PageBuf::<u32>::zeroed(words.max(4))?;
                let ptr = pages.as_ptr();
                // SAFETY: a `PageBuf` is page-aligned, whole pages, and stays in place until the keepalive drops.
                unsafe { self.ctx.wrap_pages(ptr, words.max(4), pages) }
            }
        }
    }

    /// A raw command buffer on our own queue.
    pub fn command_buffer(&self) -> Result<Cmd, String> {
        self.queue.commandBuffer().ok_or_else(|| "no command buffer".to_string())
    }
}

/// The CPU's view of word `i` of `buf` as an atomic (the GPU may write it while a command buffer runs).
pub fn word(buf: &GpuBuffer<u32>, i: usize) -> &AtomicU32 {
    assert!(i < buf.len());
    // SAFETY: in bounds, 4-byte aligned, and the buffer outlives the reference; all CPU access goes through atomics.
    unsafe { AtomicU32::from_ptr((buf.raw().contents().as_ptr() as *mut u32).add(i)) }
}

/// Encodes one compute dispatch into `cmd`: `buffers` at slots 0.., `params` (if any) as bytes at the next slot,
/// `groups` threadgroups of `tg` threads.
pub fn encode<P: Copy>(
    cmd: &Cmd,
    pso: &Pso,
    buffers: &[&GpuBuffer<u32>],
    params: Option<&P>,
    groups: usize,
    tg: usize,
) {
    let enc = cmd.computeCommandEncoder().expect("compute encoder");
    encode_into(&enc, pso, buffers, params, groups, tg);
    enc.endEncoding();
}

/// `encode` into an open encoder (several dispatches in one encoder run in order).
pub fn encode_into<P: Copy>(
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    pso: &Pso,
    buffers: &[&GpuBuffer<u32>],
    params: Option<&P>,
    groups: usize,
    tg: usize,
) {
    enc.setComputePipelineState(pso);
    for (i, b) in buffers.iter().enumerate() {
        // SAFETY: the buffer is retained by the command buffer once bound.
        unsafe { enc.setBuffer_offset_atIndex(Some(b.raw()), 0, i) };
    }
    if let Some(p) = params {
        let ptr = std::ptr::NonNull::from(p).cast();
        // SAFETY: `P` is plain data of at most 4 KiB (checked by Metal).
        unsafe { enc.setBytes_length_atIndex(ptr, std::mem::size_of::<P>(), buffers.len()) };
    }
    enc.dispatchThreadgroups_threadsPerThreadgroup(
        MTLSize { width: groups, height: 1, depth: 1 },
        MTLSize { width: tg, height: 1, depth: 1 },
    );
}

/// The limit of one command buffer's GPU time (`CONCORDE_GPU_MAX_MS`, 1,000 ms by default), as the guard reads it.
pub fn max_gpu_ms() -> f64 {
    std::env::var("CONCORDE_GPU_MAX_MS").ok().and_then(|v| v.parse().ok()).unwrap_or(1000.0)
}

/// GPU start and end (ns on the uptime clock) of a completed command buffer, or its error. Over
/// `CONCORDE_GPU_MAX_MS` of GPU time is an error, as for `PendingBatch::wait`.
pub fn finished(cmd: &Cmd) -> Result<(u64, u64), String> {
    if cmd.status() == MTLCommandBufferStatus::Error {
        let msg = cmd.error().map(|e| e.localizedDescription().to_string()).unwrap_or_default();
        return Err(format!("Metal command buffer failed: {msg}"));
    }
    let (s, e) = (gpu_ns(cmd.GPUStartTime()), gpu_ns(cmd.GPUEndTime()));
    let ms = e.saturating_sub(s) as f64 / 1e6;
    if ms > max_gpu_ms() {
        return Err(format!("command buffer ran {ms:.1} ms on the GPU, over CONCORDE_GPU_MAX_MS"));
    }
    Ok((s, e))
}

/// Blocks in `waitUntilCompleted`, watched by the guard (`flight`: the id from `register_command_buffer`, or 0).
pub fn wait(cmd: &Cmd, flight: u64) -> Result<(u64, u64), String> {
    let _watch = WaitWatch::start(flight);
    cmd.waitUntilCompleted();
    finished(cmd)
}

/// Spins on the command buffer's status until it completes, watched by the guard.
pub fn wait_spin(cmd: &Cmd, flight: u64) -> Result<(u64, u64), String> {
    let _watch = WaitWatch::start(flight);
    while !done(cmd) {
        std::hint::spin_loop();
    }
    finished(cmd)
}

pub fn done(cmd: &Cmd) -> bool {
    matches!(cmd.status(), MTLCommandBufferStatus::Completed | MTLCommandBufferStatus::Error)
}

/// Spins until `f` holds or `until_ns` passes; returns the time it held (uptime ns), or `None`. Bounded by the
/// deadline: a GPU write that never becomes visible ends the spin there.
pub fn spin_for(until_ns: u64, mut f: impl FnMut() -> bool) -> Option<u64> {
    loop {
        if f() {
            return Some(now_ns());
        }
        let t = now_ns();
        if t >= until_ns {
            return None;
        }
        std::hint::spin_loop();
    }
}
