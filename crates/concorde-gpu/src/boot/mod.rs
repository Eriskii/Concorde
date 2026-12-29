//! Process-start GPU boot: create the Metal device while the rest of the process does useful work.
//!
//! Device creation is the largest fixed cost of a cold run (about 6 ms hot and 13 ms on an idle machine with
//! `select_device`; 20 and 38 ms with `MTLCreateSystemDefaultDevice`) and the GPU can do nothing before it. This
//! module makes a thread for it in a constructor that runs right after dyld's image initializers, before `main`, and
//! the thread starts at `main` (`main_entered`: work on another thread while dyld still runs initializers races it,
//! `threads.rs`), together with:
//!
//! - four helper threads that prime system services device creation would otherwise wait for in turn (`helpers`:
//!   1.7 ms hot, 3 ms idle),
//! - `prewarm`: library and pipeline builds that start the moment the device exists,
//! - a one-kilobyte blit fill committed right after queue creation, which wakes the GPU (0.15 ms hot, 0.7 ms idle).
//!
//! # Use
//!
//! The constructor is opt-in per binary: invoke [`boot_at_start!`](crate::boot_at_start) once at the top level of
//! the driver. Libraries, tests and other binaries are not affected. `CONCORDE_BOOT=0` in the environment turns the
//! constructor off at run time (for A/B timing). Everything else works with or without the constructor:
//! `MetalContext::empty()` takes the boot device whenever boot was started, and the first call of `device()` or
//! `prewarm` starts it if the constructor did not.
//!
//! ```ignore
//! concorde_gpu::boot_at_start!(concorde_gpu::all_specs); // top level of the binary; the argument is optional
//! fn main() {
//!     concorde_gpu::boot::main_entered(); // the boot threads start their work
//!     // ... read files, lex on the CPU: the device is being created meanwhile ...
//!     let mut ctx = concorde_gpu::MetalContext::empty()?; // blocks until the boot device exists
//!     concorde_gpu::register_all(&mut ctx)?;
//!     ctx.prewarm(&["ops_fill_u32"])?; // adopts the library the boot threads compiled
//! }
//! ```

mod helpers;
mod prewarm;
mod threads;

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSRange;
use objc2_metal::{
    MTLBlitCommandEncoder, MTLCommandBuffer, MTLCommandEncoder, MTLCommandQueue, MTLDevice, MTLResourceOptions,
};

pub(crate) use prewarm::{Built, LibBuild, find_build};
pub use prewarm::{is_spec_ready, prewarm};

use crate::build::LibrarySpec;
use crate::context::MetalContext;
use crate::device::select_device;

/// The libraries to prewarm: the optional argument of `boot_at_start!`, called once on a helper thread.
pub type SpecsFn = fn() -> Vec<LibrarySpec<'static>>;

/// The device and queue the boot thread created.
pub struct BootGpu {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    device_ms: f64,
    queue_ms: f64,
    /// Milliseconds from boot start to the queue existing.
    ready_ms: f64,
}

// SAFETY: `MTLDevice` and `MTLCommandQueue` are documented thread-safe.
unsafe impl Send for BootGpu {}
unsafe impl Sync for BootGpu {}

impl BootGpu {
    pub fn device(&self) -> &Retained<ProtocolObject<dyn MTLDevice>> {
        &self.device
    }

    pub fn queue(&self) -> &Retained<ProtocolObject<dyn MTLCommandQueue>> {
        &self.queue
    }

    /// Time `select_device` took on the boot thread.
    pub fn device_ms(&self) -> f64 {
        self.device_ms
    }

    pub fn queue_ms(&self) -> f64 {
        self.queue_ms
    }

    /// Time from the start of boot (the constructor, normally) until the queue existed.
    pub fn ready_ms(&self) -> f64 {
        self.ready_ms
    }
}

static GPU: OnceLock<Result<BootGpu, String>> = OnceLock::new();
static STARTED: AtomicBool = AtomicBool::new(false);
static READY: AtomicBool = AtomicBool::new(false);

pub(crate) fn gpu() -> Option<&'static Result<BootGpu, String>> {
    GPU.get()
}

pub(crate) fn note_device_ready() {
    READY.store(true, Ordering::Release);
}

/// Whether boot was started in this process.
pub fn is_started() -> bool {
    STARTED.load(Ordering::Acquire)
}

/// Lock-free readiness probe: returns `true` once the Metal device has been created (by the background boot thread or
/// an earlier `device()` / `MetalContext` call), and `false` immediately without blocking or starting boot while still
/// warming up or when GPU is disabled via `Capabilities` (`CONCORDE_UNITS=cpu`).
#[inline]
pub fn is_ready() -> bool {
    concorde_cpu::Capabilities::global().has_gpu() && READY.load(Ordering::Acquire)
}

/// Starts boot if nobody has: the device thread first, then the helper tasks. Returns immediately. Idempotent. Also
/// lets the threads the constructor made run (`main_entered`): it is only called after `main`.
pub fn start() {
    threads::open_gate();
    start_with(None);
}

/// Called first thing in `main` by a binary with `boot_at_start!`: the threads the constructor made start their work
/// (device creation, the helper tasks) now, when dyld has finished starting the process (`threads.rs`, "The gate").
/// Without the call they start at the first `start`, `device`, or `prewarm`.
pub fn main_entered() {
    threads::open_gate();
}

/// The constructor entry point of `boot_at_start!`: boots unless `CONCORDE_BOOT=0`, GPU is disabled via
/// `Capabilities` (`CONCORDE_UNITS=cpu`), or `when` says the run will not use the GPU. The boot threads are made here
/// but do their work only from `main` on (`main_entered`; `threads.rs`, "The gate").
#[doc(hidden)]
pub fn __ctor(specs: Option<SpecsFn>, when: Option<fn() -> bool>) {
    concorde_cpu::crash::install_early();
    if !env_is_zero() && concorde_cpu::Capabilities::global().has_gpu() && when.is_none_or(|f| f()) {
        start_with(specs);
    }
}

fn env_is_zero() -> bool {
    let v = unsafe { libc::getenv(c"CONCORDE_BOOT".as_ptr()) };
    !v.is_null() && unsafe { std::ffi::CStr::from_ptr(v) }.to_bytes() == b"0"
}

fn start_with(specs: Option<SpecsFn>) {
    if !concorde_cpu::Capabilities::global().has_gpu() {
        return;
    }
    if STARTED.swap(true, Ordering::AcqRel) {
        return;
    }
    concorde_cpu::trace::mark("boot: start");
    let t0 = Instant::now();
    threads::spawn(move || device_thread(t0));
    helpers::start(move || {
        if let Some(f) = specs {
            prewarm::register(&f());
        }
    });
}

/// Blocks until the boot thread created the device and queue, and returns them (starting boot first if needed).
pub fn device() -> Result<&'static BootGpu, String> {
    if !is_started() && !concorde_cpu::Capabilities::global().has_gpu() {
        return Err("Metal GPU disabled by Capabilities (CONCORDE_UNITS)".to_string());
    }
    start();
    let res = GPU.wait().as_ref().map_err(|e| e.clone());
    if res.is_ok() {
        note_device_ready();
    }
    res
}

/// `device()` as a `MetalContext`. Calling it again gives another context on the same device and queue.
pub fn context() -> Result<MetalContext, String> {
    Ok(MetalContext::from_boot(device()?))
}

/// Publishes an error if the device thread unwinds, so `device()` never waits forever.
struct PublishOnUnwind;

impl Drop for PublishOnUnwind {
    fn drop(&mut self) {
        if std::thread::panicking() {
            let _ = GPU.set(Err("the boot device thread panicked".to_string()));
            prewarm::device_failed("the boot device thread panicked");
        }
    }
}

fn device_thread(t0: Instant) {
    let _guard = PublishOnUnwind;
    concorde_cpu::trace::name_thread("boot-device");
    let span = concorde_cpu::trace::span("boot: device + queue");
    let made = (|| {
        let t = Instant::now();
        let device = select_device()?;
        crate::device::apply_device_policy(&device);
        let device_ms = t.elapsed().as_secs_f64() * 1000.0;
        let t = Instant::now();
        let queue = device.newCommandQueue().ok_or_else(|| "Failed to create Metal command queue".to_string())?;
        let queue_ms = t.elapsed().as_secs_f64() * 1000.0;
        Ok(BootGpu { device, queue, device_ms, queue_ms, ready_ms: t0.elapsed().as_secs_f64() * 1000.0 })
    })();
    drop(span);
    let published = GPU.get_or_init(|| made);
    match published {
        Ok(gpu) => {
            note_device_ready();
            prewarm::device_ready(gpu);
            if !crate::guard::defer_process_lock()
                && (!crate::device::is_paravirtual_device(&gpu.device) || concorde_cpu::Capabilities::global().has_gpu())
            {
                wake(gpu);
            }
        }
        Err(e) => {
            concorde_cpu::note_boot_done();
            prewarm::device_failed(e);
        }
    }
}

/// Commits a one-kilobyte blit fill so the GPU starts waking up now instead of at the first real command buffer
/// (saves 0.65 ms of the first dispatch). Not waited for; errors are ignored, it is only a nudge.
fn wake(gpu: &BootGpu) {
    const BYTES: usize = 1024;
    let Some(buf) = gpu.device.newBufferWithLength_options(BYTES, MTLResourceOptions::StorageModeShared) else {
        return;
    };
    let Some(cmd) = gpu.queue.commandBuffer() else { return };
    let Some(enc) = cmd.blitCommandEncoder() else { return };
    enc.fillBuffer_range_value(&buf, NSRange { location: 0, length: BYTES }, 1);
    enc.endEncoding();
    crate::flight::register(&cmd, Vec::new(), "boot wake (1 KiB blit)", None);
    cmd.commit();
}
