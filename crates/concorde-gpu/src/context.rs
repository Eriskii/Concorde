//! Pure-Rust Apple Metal compute runtime over `objc2-metal`.
//!
//! Uses `MTLResourceStorageModeShared` unified memory buffers on Apple Silicon for zero-copy CPU/GPU access and
//! hardware GPU timestamping. Every library and pipeline compile is timed (see `registry`), and scratch memory is
//! pooled (see `scratch`).

use std::cell::{Cell, RefCell};
use std::ffi::c_void;
use std::ptr::NonNull;
use std::rc::Rc;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::time::Instant;

use block2::RcBlock;
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{
    MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandEncoder, MTLCommandQueue, MTLComputeCommandEncoder,
    MTLComputePipelineState, MTLDevice, MTLResourceOptions, MTLSize,
};

use crate::boot::{self, BootGpu};
pub use crate::buffer::GpuBuffer;
use crate::build::{Libraries, LibrarySpec};
use crate::device::{GpuCaps, select_device};
use crate::flight::{self, MarkPool, StartMark};
use crate::guard;
use crate::registry::{LibraryReport, format_report};
use crate::scratch::{BatchLeases, RawBuffer, SharedPool};

/// One-time costs paid when the context is created.
#[derive(Debug, Clone, Copy, Default)]
pub struct StartupReport {
    pub device_ms: f64,
    pub queue_ms: f64,
    /// The device came from `boot` (created on a thread started at process start), so the times above ran
    /// concurrently with the caller's own work.
    pub boot: bool,
}

/// How many batches committed with `CommandBatch::commit_notify` may be in flight at once in the process, over all its
/// contexts (a guard: the GPU never holds more than this many of them queued, nor any other work of the process beside
/// them, and each still counts against `CONCORDE_GPU_MAX_MS` alone).
pub const MAX_IN_FLIGHT: usize = 2;

/// `commit_notify` batches committed and not yet waited on (or dropped).
static IN_FLIGHT: AtomicUsize = AtomicUsize::new(0);

/// One of the `MAX_IN_FLIGHT` places. A batch committed with it (`CommandBatch::commit_queued`) has it until it was waited
/// on or dropped, and a drop waits for the GPU too. The one exception: a batch dropped while its thread panics is not waited
/// for, so its place is free while the GPU may still run it. Its turn (`flight::take_turn`) lasts until the GPU has ended it
/// all the same: nothing but at most one more bounded batch of a search can be queued beside it.
pub struct Place(());

impl Place {
    /// A free place; `None` while the process has `MAX_IN_FLIGHT` such batches.
    pub fn take() -> Option<Place> {
        IN_FLIGHT.try_update(Relaxed, Relaxed, |n| (n < MAX_IN_FLIGHT).then_some(n + 1)).ok().map(|_| Place(()))
    }
}

impl Drop for Place {
    fn drop(&mut self) {
        IN_FLIGHT.fetch_sub(1, Relaxed);
    }
}

pub struct MetalContext {
    device: Option<Retained<ProtocolObject<dyn MTLDevice>>>,
    queue: Option<Retained<ProtocolObject<dyn MTLCommandQueue>>>,
    libs: Libraries,
    startup: StartupReport,
    pub(crate) pool: SharedPool,
    /// Start events no batch uses (`flight`).
    marks: MarkPool,
}

/// An open command buffer with one compute encoder. Dispatches run in encode order.
pub struct CommandBatch {
    cmd: Retained<ProtocolObject<dyn MTLCommandBuffer>>,
    enc: Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>,
    pool: SharedPool,
    pub(crate) leases: RefCell<BatchLeases>,
    dispatches: Cell<u32>,
    committed: Cell<bool>,
    /// The pipelines bound so far, by address (`flight`: the watchdog's report names them).
    kernels: RefCell<Vec<usize>>,
    /// The event this command buffer signals when the GPU starts it, and the pool it goes back to.
    mark: RefCell<Option<StartMark>>,
    marks: MarkPool,
}

impl Drop for CommandBatch {
    /// A batch dropped without `commit` (an encode error, say) is abandoned: its encoder is ended, since Metal
    /// aborts on a command buffer released with an open encoder, and nothing is submitted.
    fn drop(&mut self) {
        if !self.committed.get() {
            self.enc.endEncoding();
        }
        if let Some(m) = self.mark.take() {
            flight::return_mark(&self.marks, m);
        }
    }
}

/// A committed batch. `wait` blocks until the GPU finished and returns the GPU execution time in ms.
#[must_use = "a committed batch must be waited on before its results are read"]
pub struct PendingBatch {
    cmd: Retained<ProtocolObject<dyn MTLCommandBuffer>>,
    pool: SharedPool,
    leases: BatchLeases,
    dispatches: u32,
    /// `commit_notify` batches: watched from the commit on, and counted in the context's in-flight depth.
    watch: Option<guard::WaitWatch>,
    in_flight: Option<Place>,
    /// Its record in `flight` (what the watchdog names), and its start event (back to the pool when dropped).
    pub(crate) flight: u64,
    mark: Option<StartMark>,
    marks: MarkPool,
    finished: bool,
}

impl Drop for PendingBatch {
    fn drop(&mut self) {
        if !self.finished && !self.is_complete() {
            if std::thread::panicking() {
                // Do not block unwinding or recycle `StartMark` while the GPU has not yet signaled it.
                self.mark = None;
            } else {
                let _watch = if self.watch.is_none() { Some(guard::WaitWatch::start(self.flight)) } else { None };
                self.cmd.waitUntilCompleted();
                flight::retire(self.flight);
            }
        }
        self.in_flight = None;
        if let Some(m) = self.mark.take() {
            if self.finished || self.is_complete() {
                flight::return_mark(&self.marks, m);
            }
        }
    }
}

impl CommandBatch {
    /// Makes `pso` the pipeline of the following dispatches (get it from `MetalContext::pipeline`).
    pub fn bind_pipeline(&self, pso: &ProtocolObject<dyn MTLComputePipelineState>) {
        self.enc.setComputePipelineState(pso);
        let addr = flight::pipeline_addr(pso);
        let mut k = self.kernels.borrow_mut();
        if k.last() != Some(&addr) {
            k.push(addr);
        }
    }

    /// Binds `buf` at buffer slot `index` for the following dispatches. The command buffer retains it.
    pub fn set_buffer<T: Copy>(&self, index: usize, buf: &GpuBuffer<T>) {
        self.set_buffer_offset(index, buf, 0);
    }

    /// Binds `buf` starting `byte_offset` bytes in (must be a multiple of 4; 16 or more is safest for vectors).
    pub fn set_buffer_offset<T: Copy>(&self, index: usize, buf: &GpuBuffer<T>, byte_offset: usize) {
        unsafe {
            self.enc.setBuffer_offset_atIndex(Some(buf.raw()), byte_offset, index);
        }
    }

    /// Binds a copy of `val` (at most 4 KiB) at buffer slot `index`; a kernel reads it as `constant T&`.
    pub fn set_bytes<T: Copy>(&self, index: usize, val: &T) {
        let ptr = NonNull::from(val).cast::<c_void>();
        unsafe {
            self.enc.setBytes_length_atIndex(ptr, std::mem::size_of::<T>(), index);
        }
    }

    /// Number of dispatches encoded so far.
    pub fn dispatch_count(&self) -> u32 {
        self.dispatches.get()
    }

    /// Dispatch exact total threads (`threads_per_grid`) with 1D threadgroup size. Does nothing for 0 threads.
    pub fn dispatch_threads(&self, total_threads: usize, tg_size: usize) {
        if total_threads == 0 {
            return;
        }
        let tg = tg_size.min(total_threads).max(1);
        self.dispatches.set(self.dispatches.get() + 1);
        self.enc.dispatchThreads_threadsPerThreadgroup(
            MTLSize { width: total_threads, height: 1, depth: 1 },
            MTLSize { width: tg, height: 1, depth: 1 },
        );
    }

    /// Dispatch exact number of threadgroups (for block scans / threadgroup-cooperative kernels). Does nothing for
    /// 0 groups.
    pub fn dispatch_threadgroups(&self, num_groups: usize, tg_size: usize) {
        if num_groups == 0 {
            return;
        }
        self.dispatches.set(self.dispatches.get() + 1);
        self.enc.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize { width: num_groups, height: 1, depth: 1 },
            MTLSize { width: tg_size, height: 1, depth: 1 },
        );
    }

    /// Dispatch with the threadgroup count read on the GPU from `args[at..at + 3]` (`[x, y, z]` as `u32`).
    /// `args` is retained by the command buffer. The dispatch sees writes of all earlier dispatches.
    pub fn dispatch_threadgroups_indirect(&self, args: &GpuBuffer<u32>, at: usize, tg_size: usize) {
        assert!(args.len() >= at + 3, "indirect args buffer too small");
        self.dispatches.set(self.dispatches.get() + 1);
        unsafe {
            self.enc.dispatchThreadgroupsWithIndirectBuffer_indirectBufferOffset_threadsPerThreadgroup(
                args.raw(),
                at * 4,
                MTLSize { width: tg_size, height: 1, depth: 1 },
            );
        }
    }

    /// Ends encoding and submits to the GPU without waiting; the CPU is free until `PendingBatch::wait`. Scratch
    /// buffers of the batch stay leased until then.
    pub fn commit(self) -> PendingBatch {
        self.submit(None)
    }

    fn submit(self, in_flight: Option<Place>) -> PendingBatch {
        self.enc.endEncoding();
        let mark = self.mark.take();
        let flight = match in_flight {
            Some(_) => flight::register_queued(&self.cmd, self.kernels.take(), mark.as_ref()),
            None => flight::register(&self.cmd, self.kernels.take(), "", mark.as_ref()),
        };
        self.cmd.commit();
        self.committed.set(true);
        PendingBatch {
            cmd: self.cmd.clone(),
            pool: self.pool.clone(),
            leases: self.leases.take(),
            dispatches: self.dispatches.get(),
            watch: None,
            in_flight,
            flight,
            mark,
            marks: self.marks.clone(),
            finished: false,
        }
    }

    /// Like `commit`, and calls `done` (on a Metal thread) once the GPU has finished the batch or failed it, so a
    /// caller can keep several batches queued and sleep on its own channel instead of in `wait`. Guard semantics:
    ///
    /// - The batch is watched from the commit on, as if it were waited on all the while: if it is still in flight
    ///   after `CONCORDE_GPU_ABORT_MS`, the watchdog aborts the process (and sets the tripwire) like any wait.
    /// - `wait` (immediate once `done` ran, and watched too) still turns more than `CONCORDE_GPU_MAX_MS` of this
    ///   batch's own GPU time into an error.
    /// - At most `MAX_IN_FLIGHT` such batches of the process may be pending (committed and not yet waited on or
    ///   dropped); one more is an error and is not submitted.
    /// - They take turns with everything else the process commits, from any context: this waits while other command
    ///   buffers are in flight, and a `commit` waits while such batches are (`flight::take_turn`).
    pub fn commit_notify(self, done: impl FnOnce() + Send + 'static) -> Result<PendingBatch, String> {
        let Some(place) = Place::take() else {
            return Err(format!("{MAX_IN_FLIGHT} batches are in flight already (MAX_IN_FLIGHT)"));
        };
        Ok(self.commit_queued(place, done))
    }

    /// `commit_notify` with a place taken before.
    pub fn commit_queued(self, place: Place, done: impl FnOnce() + Send + 'static) -> PendingBatch {
        let done = Mutex::new(Some(done));
        let handler = RcBlock::new(move |_: NonNull<ProtocolObject<dyn MTLCommandBuffer>>| {
            if let Some(f) = done.lock().unwrap_or_else(|e| e.into_inner()).take() {
                f();
            }
        });
        // SAFETY: Metal copies (retains) the block; it only captures `Send` state and is called once.
        unsafe { self.cmd.addCompletedHandler(RcBlock::as_ptr(&handler)) };
        let mut p = self.submit(Some(place));
        p.watch = Some(guard::WaitWatch::start(p.flight));
        p
    }

    /// Commit to GPU, block until completion, and return hardware GPU execution time in milliseconds.
    pub fn commit_and_wait(self) -> Result<f64, String> {
        self.commit().wait()
    }
}

impl PendingBatch {
    /// Number of dispatches in the batch.
    pub fn dispatch_count(&self) -> u32 {
        self.dispatches
    }

    /// Whether the GPU has finished the batch (or failed it), without blocking. `wait` is immediate afterwards.
    pub fn is_complete(&self) -> bool {
        matches!(self.cmd.status(), MTLCommandBufferStatus::Completed | MTLCommandBufferStatus::Error)
    }

    /// Blocks until the GPU finished. Returns GPU execution time in ms, or the GPU error. Scratch buffers return
    /// to the pool here, even on error.
    pub fn wait(self) -> Result<f64, String> {
        let watch = guard::WaitWatch::start(self.flight);
        self.cmd.waitUntilCompleted();
        drop(watch);
        self.finish()
    }

    /// Like `wait`, but polls the command buffer status in a busy loop instead of sleeping in the kernel. Burns
    /// one CPU core while waiting; useful when the GPU work is short and wake-up latency matters.
    pub fn wait_spin(self) -> Result<f64, String> {
        let watch = guard::WaitWatch::start(self.flight);
        while !matches!(self.cmd.status(), MTLCommandBufferStatus::Completed | MTLCommandBufferStatus::Error) {
            std::hint::spin_loop();
        }
        drop(watch);
        self.finish()
    }

    fn finish(mut self) -> Result<f64, String> {
        self.finished = true;
        self.watch = None;
        // Retire synchronously now that the command buffer has completed so `release_lock_when_idle()` does not wait
        // on Metal's async completion-handler GCD queue (`flight::retire` is idempotent).
        flight::retire(self.flight);
        self.pool.borrow_mut().release(self.leases.take_all());
        if self.cmd.status() == MTLCommandBufferStatus::Error {
            let msg = self.cmd.error().map(|e| e.localizedDescription().to_string()).unwrap_or_default();
            return Err(format!("Metal command buffer failed: {msg}"));
        }
        let (start, end) = (self.cmd.GPUStartTime(), self.cmd.GPUEndTime());
        let gpu_ms = if end > start { (end - start) * 1000.0 } else { 0.0 };
        if gpu_ms > guard::max_gpu_ms() {
            // The completed handler may still be recording it: the kernels are in the flight record either way.
            let kernels = flight::kernels_of(self.flight).unwrap_or_else(|| "unknown".to_string());
            return Err(format!(
                "command buffer ran {gpu_ms:.0} ms on the GPU, over CONCORDE_GPU_MAX_MS ({:.0} ms); split the work or \
                 bound the kernel's loops (kernels: {kernels})",
                guard::max_gpu_ms()
            ));
        }
        Ok(gpu_ms)
    }
}

const NO_METAL_DEVICE_MSG: &str =
    "Metal GPU device required for front-end resolve/ty kernels, and no Metal device is available in this headless VM";

impl MetalContext {
    /// A context on the best Metal device (see `device::select_device`). If `boot` was started (by `boot_at_start!`
    /// or `boot::start`), takes its device and queue, blocking until they exist; otherwise creates them here.
    ///
    /// On a headless VM with zero Metal devices (or `CONCORDE_SIMULATE_HEADLESS_VM=1`), automatically disables
    /// `Units::METAL_GPU` via [`concorde_cpu::Capabilities::disable_gpu`] and falls back to [`MetalContext::host_only`]
    /// unless GPU was explicitly pinned (`--units gpu` / `CONCORDE_UNITS=gpu`).
    pub fn empty() -> Result<Self, String> {
        let caps = concorde_cpu::Capabilities::global();
        if boot::is_started() {
            return match boot::device() {
                Ok(gpu) => Ok(Self::from_boot(gpu)),
                Err(_) if !(caps.pinned && caps.has_gpu()) => {
                    concorde_cpu::Capabilities::disable_gpu();
                    Ok(Self::host_only())
                }
                Err(e) => Err(e),
            };
        }
        let t0 = Instant::now();
        let device = match select_device() {
            Ok(d) => d,
            Err(_) if !(caps.pinned && caps.has_gpu()) => {
                concorde_cpu::Capabilities::disable_gpu();
                return Ok(Self::host_only());
            }
            Err(e) => return Err(e),
        };
        crate::device::apply_device_policy(&device);
        let device_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let t1 = Instant::now();
        let queue = device.newCommandQueue().ok_or_else(|| "Failed to create Metal command queue".to_string())?;
        let queue_ms = t1.elapsed().as_secs_f64() * 1000.0;
        Ok(Self::from_parts(device, queue, StartupReport { device_ms, queue_ms, boot: false }))
    }

    /// Creates a zero-Metal host-memory context (makes zero Metal API calls and does not acquire the GPU lock).
    /// All buffer operations (`alloc_buffer`, `alloc_zeroed`, `upload_slice`, `wrap_pages`, `map_file`,
    /// `create_output_file`, `load_files`, `ensure_cap`, `reinterpret`) work seamlessly over 16-KiB page-aligned host
    /// memory; `begin_batch()` and `pipeline()` report that no Metal device is available.
    pub fn host_only() -> Self {
        Self {
            device: None,
            queue: None,
            libs: Libraries::default(),
            startup: StartupReport::default(),
            pool: Rc::default(),
            marks: Rc::default(),
        }
    }

    /// True if this context is backed by a real Metal `MTLDevice`, false for a host-only fallback context.
    #[inline]
    pub fn has_device(&self) -> bool {
        self.device.is_some()
    }

    /// A context on a device and queue you created yourself.
    pub fn from_parts(
        device: Retained<ProtocolObject<dyn MTLDevice>>,
        queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
        startup: StartupReport,
    ) -> Self {
        boot::note_device_ready();
        // (With `--units no-gpu` most of a build uses the device for memory only. What has no CPU version, the front end's
        // names, takes the lock with its first command buffer.)
        if concorde_cpu::Capabilities::global().has_gpu() && !guard::defer_process_lock() {
            guard::acquire_process_lock();
        }
        Self {
            device: Some(device),
            queue: Some(queue),
            libs: Libraries::default(),
            startup,
            pool: Rc::default(),
            marks: Rc::default(),
        }
    }

    pub(crate) fn from_boot(gpu: &BootGpu) -> Self {
        let startup = StartupReport { device_ms: gpu.device_ms(), queue_ms: gpu.queue_ms(), boot: true };
        Self::from_parts(gpu.device().clone(), gpu.queue().clone(), startup)
    }

    /// Renames every kernel of every library declared from now on to `<name>__<salt>` (through `#define`s), which
    /// changes the compiled code and so defeats Metal's on-disk shader cache: compile times become cold. A mere
    /// comment does not work, the cache ignores it. Only for measurements; `salt` must be `[A-Za-z0-9_]+`.
    pub fn set_source_salt(&mut self, salt: Option<String>) {
        assert!(salt.as_ref().is_none_or(|s| s.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')));
        self.libs.set_salt(salt);
    }

    /// Registers libraries **lazily**: records the source and kernel names, compiles nothing (see `build`).
    ///
    /// Idempotent per label (a registered label is skipped). Kernel names are global: a name already used, or
    /// repeated within `specs`, is an error and nothing is registered. Compile errors surface later, from
    /// `prewarm`/`prewarm_all` (as `Err`) or from the first use of a kernel (as a panic).
    pub fn declare_libraries(&mut self, specs: &[LibrarySpec]) -> Result<(), String> {
        self.libs.declare(specs)
    }

    /// Registers one library and builds all its kernels now, in parallel. Compile errors are returned here.
    pub fn add_library(
        &mut self,
        lib_label: &str,
        shader_sources: &[(&str, &str)],
        kernel_names: &[&str],
    ) -> Result<(), String> {
        self.add_libraries(&[LibrarySpec { label: lib_label, sources: shader_sources, kernels: kernel_names }])
    }

    /// Registers several libraries and builds all their kernels now, all in parallel. Compile errors are returned.
    pub fn add_libraries(&mut self, specs: &[LibrarySpec]) -> Result<(), String> {
        self.declare_libraries(specs)?;
        let names: Vec<&str> = specs.iter().flat_map(|s| s.kernels.iter().copied()).collect();
        self.prewarm(&names)
    }

    /// Builds the named kernels now: compiles their libraries in parallel, then creates their pipelines in
    /// parallel. Call it with the kernels a stage is about to use (ideally while the CPU does file I/O). Kernels
    /// already built cost nothing. Instant no-op on a host-only context.
    pub fn prewarm(&self, kernels: &[&str]) -> Result<(), String> {
        let Some(device) = self.device.as_deref() else {
            return Ok(());
        };
        self.libs.prewarm(device, kernels)
    }

    /// Builds every registered kernel, in parallel. Mostly for tests and for reporting compile times.
    /// Instant no-op on a host-only context.
    pub fn prewarm_all(&self) -> Result<(), String> {
        let Some(device) = self.device.as_deref() else {
            return Ok(());
        };
        self.libs.prewarm_all(device)
    }

    /// Whether a library with this label was registered.
    pub fn has_library(&self, label: &str) -> bool {
        self.libs.has_library(label)
    }

    /// Timing of every library compiled so far, with the pipelines created so far, in registration order.
    pub fn libraries(&self) -> Vec<LibraryReport> {
        self.libs.reports()
    }

    /// Total wall time spent building libraries and pipelines (they build in parallel, so this is less than the sum
    /// of the per-library times).
    pub fn registration_ms(&self) -> f64 {
        self.libs.build_ms()
    }

    /// Device and queue creation times.
    pub fn startup(&self) -> StartupReport {
        self.startup
    }

    /// Text table of device/queue creation and every library and pipeline built so far.
    pub fn report(&self) -> String {
        format!(
            "device creation {:.2} ms, queue creation {:.2} ms{}, library+pipeline build wall {:.1} ms (parallel)\n{}",
            self.startup.device_ms,
            self.startup.queue_ms,
            if self.startup.boot { " (boot thread)" } else { "" },
            self.registration_ms(),
            format_report(&self.libraries())
        )
    }

    pub fn device_name(&self) -> String {
        match &self.device {
            Some(d) => d.name().to_string(),
            None => "CPU host-only (no Metal GPU)".to_string(),
        }
    }

    pub fn has_unified_memory(&self) -> bool {
        self.device.as_ref().is_some_and(|d| d.hasUnifiedMemory())
    }

    /// Queries the active Metal device's runtime capabilities (working set size, unified memory, max threadgroup size).
    pub fn gpu_caps(&self) -> GpuCaps {
        match &self.device {
            Some(d) => GpuCaps::query(d),
            None => GpuCaps {
                name: "CPU host-only (no Metal GPU)".to_string(),
                recommended_max_working_set_bytes: concorde_cpu::host_memory_bytes(),
                max_buffer_bytes: usize::MAX / 2,
                has_unified_memory: false,
                max_threads_per_threadgroup: 0,
            },
        }
    }

    pub(crate) fn device_opt(&self) -> Option<&ProtocolObject<dyn MTLDevice>> {
        self.device.as_deref()
    }

    pub(crate) fn device(&self) -> &ProtocolObject<dyn MTLDevice> {
        self.device.as_deref().expect(NO_METAL_DEVICE_MSG)
    }

    #[cfg(test)]
    pub(crate) fn queue(&self) -> &ProtocolObject<dyn MTLCommandQueue> {
        self.queue.as_deref().expect(NO_METAL_DEVICE_MSG)
    }

    /// The compute pipeline of kernel `name`, built on first use if it was not prewarmed. Panics if the kernel is
    /// not registered, does not build, or no Metal device is available.
    pub fn pipeline(&self, name: &str) -> &ProtocolObject<dyn MTLComputePipelineState> {
        let device = self.device.as_deref().unwrap_or_else(|| panic!("{NO_METAL_DEVICE_MSG} (kernel '{name}')"));
        self.libs.pipeline(device, name)
    }

    /// Allocates a raw shared buffer of at least `bytes` bytes (or a 16-KiB page-aligned host mapping without Metal).
    pub(crate) fn alloc_raw(&self, bytes: usize) -> Result<RawBuffer, String> {
        match &self.device {
            Some(device) => device
                .newBufferWithLength_options(bytes.max(16), MTLResourceOptions::StorageModeShared)
                .map(RawBuffer::Metal)
                .ok_or_else(|| format!("Metal failed to allocate {bytes} bytes")),
            None => RawBuffer::alloc_host(bytes),
        }
    }

    pub fn alloc_buffer<T: Copy>(&self, len: usize) -> Result<GpuBuffer<T>, String> {
        let bytes = len.checked_mul(std::mem::size_of::<T>()).ok_or("buffer size overflow")?;
        Ok(GpuBuffer::from_raw(self.alloc_raw(bytes)?, len))
    }

    pub fn alloc_zeroed<T: Copy>(&self, len: usize) -> Result<GpuBuffer<T>, String> {
        // `newBufferWithLength` documents zero-filled storage; a memset here would only fault every page in on the CPU
        // (about 1.7 ms for the 30 MB of concorde-ty's tables) before the GPU touches it.
        self.alloc_buffer::<T>(len)
    }

    pub fn upload_slice<T: Copy>(&self, data: &[T]) -> Result<GpuBuffer<T>, String> {
        if data.is_empty() {
            return self.alloc_zeroed::<T>(0);
        }
        let byte_len = std::mem::size_of_val(data);
        let raw = match &self.device {
            Some(device) => {
                let ptr = NonNull::new(data.as_ptr() as *mut c_void).unwrap();
                unsafe {
                    device.newBufferWithBytes_length_options(ptr, byte_len, MTLResourceOptions::StorageModeShared)
                }
                .map(RawBuffer::Metal)
                .ok_or_else(|| format!("Metal failed to upload {} bytes", byte_len))?
            }
            None => {
                let raw = RawBuffer::alloc_host(byte_len)?;
                // SAFETY: `raw` is a fresh `byte_len`-byte writable mapping disjoint from `data`.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        data.as_ptr().cast::<u8>(),
                        raw.contents_ptr().cast::<u8>(),
                        byte_len,
                    );
                }
                raw
            }
        };
        Ok(GpuBuffer::from_raw(raw, data.len()))
    }

    pub fn begin_batch(&self) -> Result<CommandBatch, String> {
        let (Some(device), Some(queue)) = (&self.device, &self.queue) else {
            return Err(NO_METAL_DEVICE_MSG.to_string());
        };
        let cmd = queue.commandBuffer().ok_or_else(|| "Failed to allocate Metal command buffer".to_string())?;
        // Signaled when the GPU starts the command buffer: queued or running, as the watchdog reports (`flight`).
        let mark = flight::take_mark(&self.marks, device);
        if let Some(m) = &mark {
            cmd.encodeSignalEvent_value(ProtocolObject::from_ref(&*m.event), m.value);
        }
        let enc =
            cmd.computeCommandEncoder().ok_or_else(|| "Failed to create Metal compute command encoder".to_string())?;
        Ok(CommandBatch {
            cmd,
            enc,
            pool: self.pool.clone(),
            leases: RefCell::default(),
            dispatches: Cell::new(0),
            committed: Cell::new(false),
            kernels: RefCell::default(),
            mark: RefCell::new(mark),
            marks: self.marks.clone(),
        })
    }
}
