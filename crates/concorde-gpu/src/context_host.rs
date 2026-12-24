#![cfg_attr(all(test, target_vendor = "apple"), allow(dead_code))]
//! WebGPU-backed `MetalContext` for platforms without the Metal backend. Host page-aligned `GpuBuffer`s are
//! mirrored into persistent WebGPU storage buffers keyed by host allocation: batches upload only when the host
//! generation changed, GPU writes become visible to the CPU lazily on the next host access (or eagerly on `wait`
//! when the CPU already holds a slice), so unchanged tables stay GPU-resident across batches. No GPU capability is
//! advertised yet (the compiler-stage shaders still need WGSL ports); this runs the shared primitives and their
//! tests on WebGPU.

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::rc::Rc;
use std::sync::{Arc, Mutex, Weak};

pub use crate::buffer::GpuBuffer;
use crate::buffer::{HostSync, RawBuffer};
use crate::device::GpuCaps;
use crate::registry::{LibraryReport, format_report};
use crate::scratch::{BatchLeases, SharedPool};
use crate::LibrarySpec;
use concorde_webgpu::{PipelineEntry, WebGpuContext as Wgpu};

const NO_GPU_MSG: &str = "no GPU runtime is available on this host";

/// One-time costs paid when the context is created.
#[derive(Debug, Clone, Copy, Default)]
pub struct StartupReport {
    pub device_ms: f64,
    pub queue_ms: f64,
    pub boot: bool,
}

/// How many batches committed with `commit_notify` may be in flight at once (mirrors the Metal context).
pub const MAX_IN_FLIGHT: usize = 2;

/// A cached `WebGpuContext` compute pipeline.
pub struct Pipeline {
    name: String,
    entry: Rc<PipelineEntry>,
}

/// A WebGPU-backed context over host page-aligned memory mirrors.
pub struct MetalContext {
    pub(crate) pool: SharedPool,
    wgpu: Option<Rc<Wgpu>>,
    pipelines: RefCell<Vec<Box<Pipeline>>>,
    mirrors: Rc<RefCell<MirrorCache>>,
}

/// A host `GpuBuffer` slot recorded for the next dispatch.
enum Slot {
    Buffer { slot: BufferSlot },
    /// A logical binding aliased onto another binding's storage variable: only its offset-table entry is recorded.
    Alias(BufferSlot),
    Bytes(Vec<u8>),
}

#[derive(Clone)]
struct BufferSlot {
    ptr: usize,
    len: usize,
    offset: usize,
    raw: RawBuffer,
    read_only: bool,
}

struct SplitMirror {
    grids: concorde_webgpu::GpuBuffer<u8>,
    counts: concorde_webgpu::GpuBuffer<u8>,
    _keep: RawBuffer,
}

/// One host allocation's persistent WebGPU mirror. Kept across command batches so large tables stay GPU-resident;
/// host mutations trigger a fresh upload through the host generation, and GPU writes mark the host copy stale so
/// the next CPU access lazily reads the GPU copy back through `HostSync`.
struct CacheState {
    gpu: concorde_webgpu::GpuBuffer<u8>,
    readback: concorde_webgpu::ReadbackHandle,
    host_ptr: usize,
    len: usize,
    raw: RawBuffer,
    uploaded_gen: Option<u64>,
    /// A completed GPU write is newer than the host copy.
    stale: bool,
    /// Submitted command batches that may still write this mirror.
    pending: u32,
    /// The CPU took a slice/pointer while writes were pending; the next wait must refresh the host copy in place.
    exposed: bool,
}

struct CachedEntry {
    state: Mutex<CacheState>,
}

impl HostSync for CachedEntry {
    fn sync_host(&self) -> Result<(), String> {
        let mut st = self.state.lock().map_err(|_| "WebGPU mirror state poisoned".to_string())?;
        if !st.stale || st.pending > 0 {
            return Ok(());
        }
        // SAFETY: `raw` keeps the host allocation alive for at least `len` bytes while `st` is locked.
        let dst = unsafe { std::slice::from_raw_parts_mut(st.host_ptr as *mut u8, st.len) };
        st.readback.read_into(dst)?;
        st.stale = false;
        st.exposed = false;
        st.raw.clear_stale();
        Ok(())
    }

    fn expose(&self) {
        if let Ok(mut st) = self.state.lock()
            && st.pending > 0
        {
            st.exposed = true;
        }
    }
}

#[derive(Default)]
struct MirrorCache {
    entries: HashMap<(usize, usize), Arc<CachedEntry>>,
}

impl MirrorCache {
    fn get_or_create(
        cache: &Rc<RefCell<MirrorCache>>,
        ctx: &Rc<Wgpu>,
        slot: &BufferSlot,
    ) -> Result<Arc<CachedEntry>, String> {
        let key = (slot.ptr, slot.len);
        let entry = {
            let mut cache = cache.borrow_mut();
            if let Some(entry) = cache.entries.get(&key) {
                entry.clone()
            } else {
                let max_bytes = ctx.limits().max_buffer_size as usize;
                if slot.len > max_bytes {
                    return Err(format!(
                        "WebGPU host mirror is {} bytes, exceeding the device max_buffer_size of {} bytes",
                        slot.len, max_bytes
                    ));
                }
                let gpu = ctx.alloc_indirect_buffer::<u8>(slot.len)?;
                let readback = ctx.readback_handle(&gpu);
                let entry = Arc::new(CachedEntry {
                    state: Mutex::new(CacheState {
                        gpu,
                        readback,
                        host_ptr: slot.ptr,
                        len: slot.len,
                        raw: slot.raw.clone(),
                        uploaded_gen: None,
                        stale: false,
                        pending: 0,
                        exposed: false,
                    }),
                });
                cache.entries.insert(key, entry.clone());
                entry
            }
        };
        let concrete: Arc<CachedEntry> = entry.clone();
        let erased: Arc<dyn HostSync> = concrete;
        let weak: Weak<dyn HostSync> = Arc::downgrade(&erased);
        drop(erased);
        slot.raw.set_host_sync(weak);
        let host_gen = slot.raw.host_generation();
        let mut st = entry.state.lock().map_err(|_| "WebGPU mirror state poisoned".to_string())?;
        if st.uploaded_gen != Some(host_gen) {
            if !(host_gen == 0 && slot.raw.is_untouched_zero()) {
                // SAFETY: `slot.raw` keeps the backing allocation alive and `slot.len` is its length.
                let bytes = unsafe { std::slice::from_raw_parts(slot.ptr as *const u8, slot.len) };
                ctx.write_buffer(&st.gpu, bytes)?;
            }
            st.uploaded_gen = Some(host_gen);
            st.stale = false;
            st.exposed = false;
            st.raw.clear_stale();
        }
        drop(st);
        Ok(entry)
    }

    /// Drops mirrors whose host allocation has no `GpuBuffer` view left; a cache entry keeps its host allocation alive
    /// until then, so an address cannot be reused while its mirror is cached.
    fn prune(&mut self) {
        self.entries.retain(|_, entry| {
            entry.state.lock().map_or(false, |st| st.raw.host_strong_count() > 1)
        });
    }
}

/// Host buffer backing key -> WebGPU storage buffer(s) for one command batch. Plain mirrors are persistent in
/// `MirrorCache`; split mirrors (`ops_plan_chain`) are batch-local as before.
struct MirrorMap {
    ctx: Rc<Wgpu>,
    cache: Rc<RefCell<MirrorCache>>,
    plain: HashMap<(usize, usize), Arc<CachedEntry>>,
    splits: HashMap<(usize, usize), SplitMirror>,
    /// Cached mirrors marked writable by dispatches of this batch (deduplicated); committed on `commit`.
    written: HashMap<(usize, usize), Arc<CachedEntry>>,
}

impl MirrorMap {
    fn new(ctx: Rc<Wgpu>, cache: Rc<RefCell<MirrorCache>>) -> Self {
        Self { ctx, cache, plain: HashMap::new(), splits: HashMap::new(), written: HashMap::new() }
    }

    fn commit_written(&mut self) {
        for entry in self.written.values() {
            if let Ok(mut st) = entry.state.lock() {
                st.pending = st.pending.saturating_add(1);
            }
        }
    }

    fn finish_written(&mut self, completed: bool) -> Result<(), String> {
        let mut error = None;
        for entry in self.written.drain().map(|(_, e)| e) {
            let Ok(mut st) = entry.state.lock() else { continue };
            st.pending = st.pending.saturating_sub(1);
            if !completed || st.pending > 0 {
                continue;
            }
            st.stale = true;
            st.raw.mark_stale();
            if st.exposed {
                // A CPU slice/pointer already points into the host allocation: refresh it in place before returning
                // from `wait`, matching the eager host-mirror semantics callers rely on.
                // SAFETY: `raw` keeps the allocation alive for `len` bytes while `st` is locked.
                let dst = unsafe { std::slice::from_raw_parts_mut(st.host_ptr as *mut u8, st.len) };
                match st.readback.read_into(dst) {
                    Ok(()) => {
                        st.stale = false;
                        st.exposed = false;
                        st.raw.clear_stale();
                    }
                    Err(e) => {
                        if error.is_none() {
                            error = Some(e);
                        }
                    }
                }
            }
        }
        error.map_or(Ok(()), Err)
    }

    fn plain(&mut self, slot: &BufferSlot) -> Result<concorde_webgpu::GpuBuffer<u32>, String> {
        let key = (slot.ptr, slot.len);
        if let Some(s) = self.splits.get(&key) {
            return Ok(s.counts.cast::<u32>());
        }
        let entry = if let Some(entry) = self.plain.get(&key) {
            entry.clone()
        } else {
            let entry = MirrorCache::get_or_create(&self.cache, &self.ctx, slot)?;
            self.plain.insert(key, entry.clone());
            entry
        };
        let gpu = entry.state.lock().map_err(|_| "WebGPU mirror state poisoned".to_string())?.gpu.cast::<u32>();
        Ok(gpu)
    }

    fn split(
        &mut self,
        slot: &BufferSlot,
    ) -> Result<(concorde_webgpu::GpuBuffer<u32>, concorde_webgpu::GpuBuffer<u32>), String> {
        let key = (slot.ptr, slot.len);
        if let Some(s) = self.splits.get(&key) {
            return Ok((s.grids.cast::<u32>(), s.counts.cast::<u32>()));
        }
        let ctx = self.ctx.clone();
        let grids = ctx.alloc_indirect_buffer::<u8>(slot.len)?;
        let counts = ctx.alloc_buffer::<u8>(slot.len)?;
        let handles = (grids.cast::<u32>(), counts.cast::<u32>());
        self.splits.insert(key, SplitMirror { grids, counts, _keep: slot.raw.clone() });
        Ok(handles)
    }

    fn indirect_args(&mut self, slot: &BufferSlot) -> Result<concorde_webgpu::GpuBuffer<u32>, String> {
        let key = (slot.ptr, slot.len);
        if let Some(s) = self.splits.get(&key) {
            return Ok(s.grids.cast::<u32>());
        }
        self.plain(slot)
    }

    /// Records that a writable binding targets this mirror. Host staleness is only established once the batch is
    /// submitted and waited for, so CPU accesses while the batch is still being encoded see the pre-batch host copy.
    fn mark_written(&mut self, slot: &Slot) {
        let Slot::Buffer { slot } = slot else { return };
        if slot.read_only {
            return;
        }
        let key = (slot.ptr, slot.len);
        if let Some(entry) = self.plain.get(&key) {
            self.written.insert(key, entry.clone());
        }
    }
}

/// An open command batch. Bindings are translated from the Metal-style slot layout to the WGSL kernels when a
/// dispatch is encoded (grids and counts split for `ops_plan_chain`, in-place scan remapped).
pub struct CommandBatch {
    pub(crate) leases: RefCell<BatchLeases>,
    wgpu: RefCell<Option<concorde_webgpu::CommandBatch>>,
    mirrors: RefCell<MirrorMap>,
    pipeline: RefCell<Option<(String, Rc<PipelineEntry>)>>,
    bindings: RefCell<Vec<Option<Slot>>>,
    dispatches: Cell<u32>,
    error: RefCell<Option<String>>,
    pool: SharedPool,
}

/// A committed batch. `wait` blocks until it completes; host copies of GPU-written buffers are synchronized lazily
/// on their next CPU access.
#[must_use = "a committed batch must be waited on before its results are read"]
pub struct PendingBatch {
    wgpu: Option<concorde_webgpu::PendingBatch>,
    mirrors: Option<MirrorMap>,
    error: Option<String>,
    completed: bool,
    releases: Option<(SharedPool, Vec<RawBuffer>)>,
}

impl CommandBatch {
    fn bind_slot(&self, index: usize, slot: Slot) {
        let mut bindings = self.bindings.borrow_mut();
        if bindings.len() <= index {
            bindings.resize_with(index + 1, || None);
        }
        bindings[index] = Some(slot);
    }

    pub fn bind_pipeline(&self, pso: &Pipeline) {
        self.pipeline.borrow_mut().replace((pso.name.clone(), pso.entry.clone()));
        self.bindings.borrow_mut().clear();
    }

    pub fn set_buffer<T: Copy>(&self, index: usize, buf: &GpuBuffer<T>) {
        self.set_buffer_offset(index, buf, 0);
    }

    pub fn set_buffer_offset<T: Copy>(&self, index: usize, buf: &GpuBuffer<T>, byte_offset: usize) {
        self.bind_slot(
            index,
            Slot::Buffer {
                slot: BufferSlot {
                    ptr: buf.backing_ptr() as usize,
                    len: buf.backing_len(),
                    offset: byte_offset,
                    raw: buf.retained(),
                    read_only: buf.read_only(),
                },
            },
        );
    }

    /// Records an alias binding's byte offset on the WebGPU offset table without binding a second storage variable.
    /// Apple builds bind the buffer normally because MSL allows the two pointers to alias.
    pub fn set_alias_offset<T: Copy>(&self, index: usize, buf: &GpuBuffer<T>, byte_offset: usize) {
        self.bind_slot(
            index,
            Slot::Alias(BufferSlot {
                ptr: buf.backing_ptr() as usize,
                len: buf.backing_len(),
                offset: byte_offset,
                raw: buf.retained(),
                read_only: buf.read_only(),
            }),
        );
    }

    pub fn set_bytes<T: Copy>(&self, index: usize, val: &T) {
        // SAFETY: `val` is a valid `T`; `size_of::<T>()` bytes are readable for the duration of this call.
        let bytes =
            unsafe { std::slice::from_raw_parts((val as *const T).cast::<u8>(), std::mem::size_of::<T>()) }.to_vec();
        self.bind_slot(index, Slot::Bytes(bytes));
    }

    pub fn dispatch_count(&self) -> u32 {
        self.dispatches.get()
    }

    fn record(&self, result: Result<(), String>) {
        if let Err(e) = result
            && self.error.borrow().is_none()
        {
            self.error.borrow_mut().replace(e);
        }
    }

    fn translate(&self, name: &str, entry: Rc<PipelineEntry>) -> Result<(), String> {
        let mut wgpu = self.wgpu.borrow_mut();
        let batch = wgpu.as_mut().ok_or_else(|| "WebGPU batch already committed".to_string())?;
        let mut mirrors = self.mirrors.borrow_mut();
        let bindings = self.bindings.borrow();
        let writable = entry.writable_bindings();
        batch.bind_pipeline(entry);

        fn bind_one(
            batch: &concorde_webgpu::CommandBatch,
            mirrors: &mut MirrorMap,
            index: usize,
            slot: Option<&Slot>,
        ) -> Result<(), String> {
            match slot.ok_or_else(|| format!("missing WebGPU binding {index}"))? {
                Slot::Bytes(bytes) => {
                    batch.set_bytes_raw(index, bytes);
                    Ok(())
                }
                Slot::Buffer { slot } => {
                    let target = mirrors.plain(slot)?;
                    batch.set_buffer_offset(index, &target, slot.offset);
                    Ok(())
                }
                Slot::Alias(slot) => {
                    batch.set_offset_only(index, slot.offset);
                    Ok(())
                }
            }
        }

        if name == "ops_plan_chain" {
            bind_one(batch, &mut mirrors, 0, bindings.first().and_then(|s| s.as_ref()))?;
            bind_one(batch, &mut mirrors, 1, bindings.get(1).and_then(|s| s.as_ref()))?;
            let args = match bindings.get(2).and_then(|s| s.as_ref()) {
                Some(Slot::Buffer { slot }) => slot,
                _ => return Err("ops_plan_chain: slot 2 must be the args buffer".to_string()),
            };
            let (grids, counts) = mirrors.split(args)?;
            batch.set_buffer(2, &grids);
            batch.set_buffer(3, &counts);
            return Ok(());
        }

        let in_place_scan = name == "scan_u32_blocks"
            && matches!(
                (
                    bindings.first().and_then(|s| s.as_ref()),
                    bindings.get(1).and_then(|s| s.as_ref())
                ),
                (
                    Some(Slot::Buffer { slot: a }),
                    Some(Slot::Buffer { slot: b })
                ) if a.ptr == b.ptr && a.len == b.len && a.offset == b.offset
            );
        if in_place_scan {
            let inplace = mirrors.ctx.pipeline("scan_u32_blocks_inplace")?;
            batch.bind_pipeline(inplace);
            bind_one(batch, &mut mirrors, 0, bindings.first().and_then(|s| s.as_ref()))?;
            bind_one(batch, &mut mirrors, 1, bindings.get(2).and_then(|s| s.as_ref()))?;
            bind_one(batch, &mut mirrors, 2, bindings.get(3).and_then(|s| s.as_ref()))?;
            for slot in [
                bindings.first().and_then(|s| s.as_ref()),
                bindings.get(2).and_then(|s| s.as_ref()),
                bindings.get(3).and_then(|s| s.as_ref()),
            ] {
                if let Some(slot) = slot {
                    mirrors.mark_written(slot);
                }
            }
            return Ok(());
        }

        for (i, slot) in bindings.iter().enumerate() {
            if let Some(slot) = slot {
                bind_one(batch, &mut mirrors, i, Some(slot))?;
                if (writable & (1u64 << i)) != 0 {
                    mirrors.mark_written(slot);
                }
            }
        }
        Ok(())
    }

    fn dispatch_with(&self, f: impl FnOnce(&concorde_webgpu::CommandBatch) -> Result<(), String>) -> Result<(), String> {
        if let Some(e) = self.error.borrow().as_ref() {
            return Err(e.clone());
        }
        let (name, entry) = self
            .pipeline
            .borrow()
            .clone()
            .ok_or_else(|| "no pipeline bound".to_string())?;
        self.translate(&name, entry)?;
        let wgpu = self.wgpu.borrow();
        let batch = wgpu.as_ref().ok_or_else(|| "WebGPU batch already committed".to_string())?;
        f(batch)
    }

    /// Dispatch exact number of threadgroups. Errors are returned from `wait`.
    pub fn dispatch_threadgroups(&self, num_groups: usize, tg_size: usize) {
        if num_groups == 0 {
            return;
        }
        let r = self.dispatch_with(|b| b.dispatch_threadgroups(num_groups, tg_size));
        if r.is_ok() {
            self.dispatches.set(self.dispatches.get() + 1);
        }
        self.record(r);
    }

    /// Dispatch exact total threads (`ceil(total / tg_size)` groups). Errors are returned from `wait`.
    pub fn dispatch_threads(&self, total_threads: usize, tg_size: usize) {
        if total_threads == 0 {
            return;
        }
        let r = self.dispatch_with(|b| b.dispatch_threads(total_threads, tg_size));
        if r.is_ok() {
            self.dispatches.set(self.dispatches.get() + 1);
        }
        self.record(r);
    }

    /// Dispatch `total_threads` for a kernel that loops with a grid-size stride; the WebGPU grid is clamped to the
    /// adapter's workgroup-dimension limit, and the kernel covers the remaining items. Errors are returned from `wait`.
    pub fn dispatch_threads_strided(&self, total_threads: usize, tg_size: usize) {
        if total_threads == 0 {
            return;
        }
        let r = self.dispatch_with(|b| b.dispatch_threads_strided(total_threads, tg_size));
        if r.is_ok() {
            self.dispatches.set(self.dispatches.get() + 1);
        }
        self.record(r);
    }

    /// Dispatch with the grid read on the GPU from `args[at..at + 3]`.
    pub fn dispatch_threadgroups_indirect(&self, args: &GpuBuffer<u32>, at: usize, tg_size: usize) {
        let r = (|| -> Result<(), String> {
            if let Some(e) = self.error.borrow().as_ref() {
                return Err(e.clone());
            }
            let (name, entry) = self
                .pipeline
                .borrow()
                .clone()
                .ok_or_else(|| "no pipeline bound".to_string())?;
            self.translate(&name, entry)?;
            let slot = BufferSlot {
                ptr: args.backing_ptr() as usize,
                len: args.backing_len(),
                offset: 0,
                raw: args.retained(),
                read_only: args.read_only(),
            };
            let mut mirrors = self.mirrors.borrow_mut();
            let arg_buf = mirrors.indirect_args(&slot)?;
            let wgpu = self.wgpu.borrow();
            let batch = wgpu.as_ref().ok_or_else(|| "WebGPU batch already committed".to_string())?;
            batch.dispatch_threadgroups_indirect(&arg_buf, at, tg_size)
        })();
        if r.is_ok() {
            self.dispatches.set(self.dispatches.get() + 1);
        }
        self.record(r);
    }

    /// Ends encoding and submits to WebGPU; the returned handle waits for completion and publishes GPU writes for lazy
    /// synchronization on the host copies.
    pub fn commit(self) -> PendingBatch {
        let mut leases = self.leases.into_inner();
        let buffers = leases.take_all();
        let error = self.error.borrow_mut().take();
        if let Some(error) = error {
            return PendingBatch {
                wgpu: None,
                mirrors: None,
                error: Some(error),
                completed: true,
                releases: Some((self.pool, buffers)),
            };
        }
        let batch = self.wgpu.into_inner().expect("WebGPU batch");
        let pending = batch.commit();
        let mut mirrors = self.mirrors.into_inner();
        mirrors.commit_written();
        PendingBatch {
            wgpu: Some(pending),
            mirrors: Some(mirrors),
            error: None,
            completed: false,
            releases: Some((self.pool, buffers)),
        }
    }

    pub fn commit_notify(self, done: impl FnOnce() + Send + 'static) -> Result<PendingBatch, String> {
        let mut p = self.commit();
        let result = p.finish();
        done();
        match result {
            Ok(_) => {
                p.completed = true;
                Ok(p)
            }
            Err(e) => Err(e),
        }
    }

    pub fn commit_and_wait(self) -> Result<f64, String> {
        self.commit().wait()
    }
}

impl PendingBatch {
    pub fn dispatch_count(&self) -> u32 {
        0
    }

    pub fn is_complete(&self) -> bool {
        self.completed || self.error.is_some()
    }

    fn release(&mut self) {
        if let Some((pool, buffers)) = self.releases.take()
            && !buffers.is_empty()
        {
            pool.borrow_mut().release(buffers);
        }
    }

    fn finish(&mut self) -> Result<f64, String> {
        if let Some(error) = self.error.take() {
            self.release();
            return Err(error);
        }
        if self.completed {
            self.release();
            return Ok(0.0);
        }
        let Some(pending) = self.wgpu.take() else {
            self.release();
            return Ok(0.0);
        };
        let wait = pending.wait();
        let sync = match self.mirrors.take() {
            Some(mut mirrors) => mirrors.finish_written(wait.is_ok()).err(),
            None => None,
        };
        self.release();
        wait?;
        if let Some(e) = sync {
            return Err(e);
        }
        Ok(0.0)
    }

    /// Blocks until WebGPU finished this submission; GPU-written host buffers synchronize lazily on CPU access.
    pub fn wait(self) -> Result<f64, String> {
        let mut this = self;
        this.finish()
    }

    pub fn wait_spin(self) -> Result<f64, String> {
        self.wait()
    }
}

impl Drop for PendingBatch {
    fn drop(&mut self) {
        if let Some(mut mirrors) = self.mirrors.take() {
            let _ = mirrors.finish_written(false);
        }
        self.release();
    }
}

impl MetalContext {
    /// Creates a WebGPU-backed context when an adapter is available; otherwise falls back to a host-only context.
    pub fn empty() -> Result<Self, String> {
        if std::env::var_os("CONCORDE_SIMULATE_HEADLESS_VM").is_some_and(|v| v == "1") {
            return Ok(Self::host_only());
        }
        let caps = concorde_cpu::Capabilities::global();
        match Wgpu::new() {
            Ok(ctx) => Ok(Self {
                pool: Rc::default(),
                wgpu: Some(Rc::new(ctx)),
                pipelines: RefCell::new(Vec::new()),
                mirrors: Rc::new(RefCell::new(MirrorCache::default())),
            }),
            Err(_) if !(caps.pinned && caps.has_gpu()) => Ok(Self::host_only()),
            Err(e) => Err(format!("WebGPU runtime unavailable: {e}")),
        }
    }

    /// A context backed by page-aligned CPU memory with no GPU device.
    pub fn host_only() -> Self {
        Self {
            pool: Rc::default(),
            wgpu: None,
            pipelines: RefCell::new(Vec::new()),
            mirrors: Rc::new(RefCell::new(MirrorCache::default())),
        }
    }

    /// True when a WebGPU device was created.
    #[inline]
    pub fn has_device(&self) -> bool {
        self.wgpu.is_some()
    }

    /// Registers WGSL source for kernel `kernel` on the WebGPU backend; a no-op for host-only contexts.
    pub fn register_wgsl(&mut self, kernel: &str, source: &str) -> Result<(), String> {
        if let Some(wgpu) = &self.wgpu {
            wgpu.register_source(kernel, source.to_string());
        }
        Ok(())
    }

    pub fn set_source_salt(&mut self, _salt: Option<String>) {}

    /// Libraries are not compiled here: the WGSL kernel registry is keyed by kernel name. Registration is a no-op.
    pub fn declare_libraries(&mut self, _specs: &[LibrarySpec]) -> Result<(), String> {
        Ok(())
    }

    pub fn add_library(
        &mut self,
        _lib_label: &str,
        _shader_sources: &[(&str, &str)],
        _kernel_names: &[&str],
    ) -> Result<(), String> {
        Ok(())
    }

    pub fn add_libraries(&mut self, _specs: &[LibrarySpec]) -> Result<(), String> {
        Ok(())
    }

    pub fn prewarm(&self, kernels: &[&str]) -> Result<(), String> {
        let Some(wgpu) = &self.wgpu else { return Ok(()) };
        wgpu.prewarm(kernels)
    }

    pub fn prewarm_all(&self) -> Result<(), String> {
        match &self.wgpu {
            Some(wgpu) => wgpu.prewarm_all(),
            None => Ok(()),
        }
    }

    pub fn has_library(&self, _label: &str) -> bool {
        false
    }

    pub fn libraries(&self) -> Vec<LibraryReport> {
        Vec::new()
    }

    pub fn registration_ms(&self) -> f64 {
        0.0
    }

    pub fn startup(&self) -> StartupReport {
        StartupReport::default()
    }

    pub fn report(&self) -> String {
        format!("{}\n{}", self.device_name(), format_report(&self.libraries()))
    }

    pub fn device_name(&self) -> String {
        match &self.wgpu {
            Some(w) => format!("WebGPU {}", w.device_name()),
            None => "CPU host-only (no GPU runtime on this host)".to_string(),
        }
    }

    pub fn has_unified_memory(&self) -> bool {
        false
    }

    pub fn gpu_caps(&self) -> GpuCaps {
        match &self.wgpu {
            Some(w) => {
                let limits = w.limits();
                GpuCaps {
                    name: w.device_name().to_string(),
                    recommended_max_working_set_bytes: concorde_cpu::host_memory_bytes(),
                    max_buffer_bytes: (limits.max_buffer_size as usize).min(usize::MAX / 2),
                    has_unified_memory: false,
                    max_threads_per_threadgroup: limits.max_compute_invocations_per_workgroup as usize,
                }
            }
            None => GpuCaps {
                name: "CPU host-only (no GPU runtime on this host)".to_string(),
                recommended_max_working_set_bytes: concorde_cpu::host_memory_bytes(),
                max_buffer_bytes: usize::MAX / 2,
                has_unified_memory: false,
                max_threads_per_threadgroup: 0,
            },
        }
    }

    /// Compiles (if needed) and caches the WGSL pipeline for kernel `name`.
    pub fn pipeline(&self, name: &str) -> &Pipeline {
        let mut cache = self.pipelines.borrow_mut();
        if let Some(p) = cache.iter().find(|p| p.name == name) {
            let ptr: *const Pipeline = &**p;
            drop(cache);
            // SAFETY: pipelines live in boxes in an append-only cache owned by `self`.
            return unsafe { &*ptr };
        }
        let wgpu = self.wgpu.as_ref().unwrap_or_else(|| panic!("{NO_GPU_MSG} (kernel '{name}')"));
        let entry = wgpu.pipeline(name).unwrap_or_else(|e| panic!("WebGPU kernel '{name}': {e}"));
        let p = Box::new(Pipeline { name: name.to_string(), entry });
        let ptr: *const Pipeline = &*p;
        cache.push(p);
        drop(cache);
        // SAFETY: as above; the box is never removed or moved out of the heap allocation.
        unsafe { &*ptr }
    }

    /// Workgroup size of WebGPU pipelines (all ported kernels use 256 or 1 as compiled).
    pub fn pipeline_threads(&self, _pipeline: &Pipeline) -> usize {
        256
    }

    /// Allocates page-aligned host memory of at least `bytes` bytes.
    pub(crate) fn alloc_raw(&self, bytes: usize) -> Result<RawBuffer, String> {
        RawBuffer::alloc_host(bytes)
    }

    pub fn alloc_buffer<T: Copy>(&self, len: usize) -> Result<GpuBuffer<T>, String> {
        let bytes = len.checked_mul(std::mem::size_of::<T>()).ok_or("buffer size overflow")?;
        Ok(GpuBuffer::from_raw(self.alloc_raw(bytes)?, len))
    }

    pub fn alloc_zeroed<T: Copy>(&self, len: usize) -> Result<GpuBuffer<T>, String> {
        self.alloc_buffer(len)
    }

    pub fn upload_slice<T: Copy>(&self, data: &[T]) -> Result<GpuBuffer<T>, String> {
        if data.is_empty() {
            return self.alloc_zeroed::<T>(0);
        }
        let byte_len = std::mem::size_of_val(data);
        let raw = self.alloc_raw(byte_len)?;
        // SAFETY: `raw` is fresh memory of at least `byte_len` bytes, disjoint from `data`.
        unsafe {
            std::ptr::copy_nonoverlapping(data.as_ptr().cast::<u8>(), raw.contents_ptr().cast::<u8>(), byte_len);
        }
        raw.touch_host();
        Ok(GpuBuffer::from_raw(raw, data.len()))
    }

    /// Starts a WebGPU command batch; errors only on a host-only context.
    pub fn begin_batch(&self) -> Result<CommandBatch, String> {
        let wgpu = self.wgpu.as_ref().ok_or_else(|| NO_GPU_MSG.to_string())?;
        {
            let mut cache = self.mirrors.borrow_mut();
            cache.prune();
        }
        let batch = wgpu.begin_batch()?;
        Ok(CommandBatch {
            leases: RefCell::default(),
            wgpu: RefCell::new(Some(batch)),
            mirrors: RefCell::new(MirrorMap::new(wgpu.clone(), self.mirrors.clone())),
            pipeline: RefCell::new(None),
            bindings: RefCell::default(),
            dispatches: Cell::new(0),
            error: RefCell::new(None),
            pool: self.pool.clone(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wgpu_ctx() -> MetalContext {
        let ctx = MetalContext::empty().expect("WebGPU context");
        assert!(ctx.has_device(), "a WebGPU adapter is required for this test");
        ctx
    }

    #[test]
    fn fill_runs_on_webgpu_and_returns_to_host() {
        let ctx = wgpu_ctx();
        let out = ctx.upload_slice(&vec![0u32; 300]).unwrap();
        let b = ctx.begin_batch().unwrap();
        b.bind_pipeline(ctx.pipeline("ops_fill_u32"));
        b.set_buffer(0, &out);
        b.set_bytes(1, &300u32);
        b.set_bytes(2, &0xA55A_1234u32);
        b.dispatch_threads(300, 256);
        b.commit_and_wait().unwrap();
        assert!(out.as_slice().iter().all(|&x| x == 0xA55A_1234));
    }

    #[test]
    fn in_place_scan_uses_the_inplace_kernel() {
        let ctx = wgpu_ctx();
        let n = 1000usize;
        let input: Vec<u32> = (0..n as u32).map(|i| i % 7).collect();
        let buf = ctx.upload_slice(&input).unwrap();
        let total = ctx.alloc_zeroed::<u32>(1).unwrap();
        let b = ctx.begin_batch().unwrap();
        b.bind_pipeline(ctx.pipeline("scan_u32_blocks"));
        b.set_buffer(0, &buf);
        b.set_buffer(1, &buf);
        b.set_buffer(2, &total);
        b.set_bytes(3, &(n as u32));
        b.dispatch_threadgroups(1, 256);
        b.commit_and_wait().unwrap();
        let got = buf.as_slice();
        let mut acc = 0u32;
        for i in 0..n {
            assert_eq!(got[i], acc, "i={i}");
            acc = acc.wrapping_add(input[i]);
        }
        assert_eq!(total.as_slice()[0], acc);
    }

    #[test]
    fn radix_sort_via_bridge_matches_cpu() {
        let ctx = wgpu_ctx();
        let n = 5000usize;
        let (passes, width) = (2u32, 4u32);
        let bins = 1usize << width;
        let mut seed = 0x1234_5678u64;
        let keys: Vec<u32> = (0..n)
            .map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                (seed as u32) & 0xFF
            })
            .collect();
        let vals: Vec<u32> = (0..n as u32).collect();
        let mut expected: Vec<u32> = vals.clone();
        expected.sort_by_key(|&v| (keys[v as usize], v));

        let src_k = ctx.upload_slice(&keys).unwrap();
        let src_v = ctx.upload_slice(&vals).unwrap();
        let dst_k = ctx.alloc_zeroed::<u32>(n).unwrap();
        let dst_v = ctx.alloc_zeroed::<u32>(n).unwrap();
        let tmp_k = ctx.alloc_zeroed::<u32>(n).unwrap();
        let tmp_v = ctx.alloc_zeroed::<u32>(n).unwrap();
        let hist = ctx.alloc_zeroed::<u32>(n.div_ceil(4096) * bins).unwrap();
        let total = ctx.alloc_zeroed::<u32>(1).unwrap();
        let groups = n.div_ceil(4096);

        let b = ctx.begin_batch().unwrap();
        for pass in 0..passes {
            let (ki, vi, ko, vo) = match pass {
                0 => (&src_k, &src_v, &tmp_k, &tmp_v),
                1 => (&tmp_k, &tmp_v, &dst_k, &dst_v),
                _ => unreachable!(),
            };
            let pass_info = [pass * width, width];
            b.bind_pipeline(ctx.pipeline("radix_hist_u32"));
            b.set_buffer(0, ki);
            b.set_buffer(1, &hist);
            b.set_bytes(2, &(n as u32));
            b.set_bytes(3, &pass_info);
            b.dispatch_threadgroups(groups, 256);

            b.bind_pipeline(ctx.pipeline("scan_u32_blocks"));
            b.set_buffer(0, &hist);
            b.set_buffer(1, &hist);
            b.set_buffer(2, &total);
            b.set_bytes(3, &((groups * bins) as u32));
            b.dispatch_threadgroups(1, 256);

            b.bind_pipeline(ctx.pipeline("radix_scatter_u32"));
            b.set_buffer(0, ki);
            b.set_buffer(1, vi);
            b.set_buffer(2, ko);
            b.set_buffer(3, vo);
            b.set_buffer(4, &hist);
            b.set_bytes(5, &(n as u32));
            b.set_bytes(6, &pass_info);
            b.dispatch_threadgroups(groups, 256);
        }
        b.commit_and_wait().unwrap();
        assert_eq!(dst_v.as_slice(), expected.as_slice());
        let sorted_keys: Vec<u32> = expected.iter().map(|&v| keys[v as usize]).collect();
        assert_eq!(dst_k.as_slice(), sorted_keys.as_slice());
    }

    #[test]
    fn plan_chain_split_counts_and_indirect_dispatch() {
        let ctx = wgpu_ctx();
        let n = 1000usize;
        let cap = 2000usize;
        let input: Vec<u32> = (0..cap as u32).map(|i| if (i as usize) < n { i % 3 + 1 } else { 9999 }).collect();
        let input_buf = ctx.upload_slice(&input).unwrap();
        let output = ctx.alloc_zeroed::<u32>(cap).unwrap();
        let total = ctx.alloc_zeroed::<u32>(1).unwrap();
        let counts = ctx.upload_slice(&[n as u32]).unwrap();
        let args = ctx.alloc_zeroed::<u32>(2 * 128).unwrap();
        let sums = ctx.alloc_zeroed::<u32>(2).unwrap();

        let b = ctx.begin_batch().unwrap();
        b.bind_pipeline(ctx.pipeline("ops_plan_chain"));
        b.set_buffer(0, &counts);
        b.set_bytes(1, &[1024u32, 2u32, 0u32, cap as u32]);
        b.set_buffer(2, &args);
        b.dispatch_threadgroups(1, 1);

        b.bind_pipeline(ctx.pipeline("scan_u32_blocks"));
        b.set_buffer(0, &input_buf);
        b.set_buffer(1, &output);
        b.set_buffer(2, &sums);
        b.set_buffer_offset(3, &counts, 0);
        b.dispatch_threadgroups_indirect(&args, 0, 256);

        b.bind_pipeline(ctx.pipeline("scan_u32_blocks"));
        b.set_buffer(0, &sums);
        b.set_buffer(1, &sums);
        b.set_buffer(2, &total);
        b.set_buffer_offset(3, &args, 0);
        b.dispatch_threadgroups(1, 256);

        b.bind_pipeline(ctx.pipeline("scan_u32_add_offsets"));
        b.set_buffer(0, &output);
        b.set_buffer(1, &sums);
        b.set_buffer_offset(2, &counts, 0);
        b.dispatch_threadgroups_indirect(&args, 0, 256);
        b.commit_and_wait().unwrap();

        let mut acc = 0u32;
        for i in 0..n {
            assert_eq!(output.as_slice()[i], acc, "i={i}");
            acc = acc.wrapping_add(input[i]);
        }
        assert_eq!(total.as_slice()[0], acc);
        assert!(output.as_slice()[n..].iter().all(|&x| x == 0), "wrote past n");
    }
}
