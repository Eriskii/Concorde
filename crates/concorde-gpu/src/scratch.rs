#![cfg_attr(not(target_vendor = "apple"), allow(dead_code))]
//! Reusable scratch buffers.
//!
//! `MetalContext::scratch` leases a buffer to one `CommandBatch`. Contents are **undefined** (stale data from an
//! earlier use); kernels must write before they read. A lease works like this:
//!
//! - While the `Scratch` value is alive the buffer is exclusively yours.
//! - Dropping it makes the buffer reusable *by later `scratch` calls on the same batch*. This is safe because
//!   dispatches inside one compute encoder execute in encode order, so every earlier use of the buffer finishes
//!   before a later use starts.
//! - The buffer goes back to the context-wide pool only when the batch has completed (`PendingBatch::wait`), so a
//!   buffer is never shared by two command buffers that might be in flight together.
//! - `Scratch<'b, T>` borrows the batch, so it cannot outlive `commit`. Anything the CPU must read after the
//!   batch (counts, results) goes in a normal `GpuBuffer`, never in scratch.

use std::cell::RefCell;
use std::marker::PhantomData;
use std::ops::Deref;
use std::rc::Rc;
use std::sync::{Mutex, OnceLock, mpsc};

pub(crate) use crate::buffer::RawBuffer;
use crate::context::{CommandBatch, GpuBuffer, MetalContext};

/// Counters for the context-wide scratch pool.
#[derive(Debug, Default, Clone, Copy)]
pub struct ScratchStats {
    /// Metal buffers allocated for scratch since the context was created (or last `trim_scratch`).
    pub allocated_buffers: usize,
    pub allocated_bytes: usize,
    /// Leases served from the pool or from the batch's own idle list instead of a fresh allocation.
    pub reused: usize,
    /// Buffers currently idle in the pool.
    pub pooled_buffers: usize,
}

#[derive(Default)]
pub(crate) struct ScratchPool {
    free: Vec<RawBuffer>,
    stats: ScratchStats,
}

impl ScratchPool {
    pub(crate) fn release(&mut self, buffers: Vec<RawBuffer>) {
        self.free.extend(buffers);
    }

    pub(crate) fn stats(&self) -> ScratchStats {
        ScratchStats { pooled_buffers: self.free.len(), ..self.stats }
    }

    pub(crate) fn trim(&mut self) {
        self.free.clear();
        self.stats = ScratchStats::default();
    }
}

/// Buffers leased to one batch: `all` is returned to the pool at completion, `idle` is the reusable subset.
#[derive(Default)]
pub(crate) struct BatchLeases {
    idle: Vec<RawBuffer>,
    all: Vec<RawBuffer>,
}

impl BatchLeases {
    pub(crate) fn take_all(&mut self) -> Vec<RawBuffer> {
        self.idle.clear();
        std::mem::take(&mut self.all)
    }
}

/// Smallest buffer in `list` with `class <= length <= max_mult * class`, removed from the list.
fn take_best_fit(list: &mut Vec<RawBuffer>, class: usize, max_mult: usize) -> Option<RawBuffer> {
    let limit = class.saturating_mul(max_mult);
    let (i, _) = list
        .iter()
        .enumerate()
        .filter(|(_, b)| b.length() >= class && b.length() <= limit)
        .min_by_key(|(_, b)| b.length())?;
    Some(list.swap_remove(i))
}

/// Rounds `bytes` up to a size class: at least 4 KiB, at most 12.5% waste.
fn size_class(bytes: usize) -> usize {
    let bytes = bytes.max(4096);
    let step = (bytes.next_power_of_two() / 8).max(512);
    bytes.div_ceil(step) * step
}

/// A scratch buffer leased from a batch; see the module docs. Derefs to `GpuBuffer<T>`.
pub struct Scratch<'b, T: Copy> {
    buf: GpuBuffer<T>,
    batch: &'b CommandBatch,
    _marker: PhantomData<T>,
}

impl<T: Copy> Deref for Scratch<'_, T> {
    type Target = GpuBuffer<T>;
    fn deref(&self) -> &GpuBuffer<T> {
        &self.buf
    }
}

impl<T: Copy> Drop for Scratch<'_, T> {
    fn drop(&mut self) {
        self.batch.leases.borrow_mut().idle.push(self.buf.retained());
    }
}

impl MetalContext {
    /// Leases `len` elements of scratch for `batch`. Contents are undefined.
    ///
    /// Contract: write before read; never read it from the CPU; it is invalid to keep using it after dropping
    /// it (the borrow checker enforces this). Reused within the batch after drop, and across batches after the
    /// earlier batch completed. Zero-length requests are allowed.
    pub fn scratch<'b, T: Copy>(&self, batch: &'b CommandBatch, len: usize) -> Result<Scratch<'b, T>, String> {
        let class = size_class(len.checked_mul(std::mem::size_of::<T>()).ok_or("scratch size overflow")?);
        let mut leases = batch.leases.borrow_mut();
        let mut pool = self.pool.borrow_mut();
        let raw = if let Some(raw) = take_best_fit(&mut leases.idle, class, 2) {
            pool.stats.reused += 1;
            raw
        } else if let Some(raw) = take_best_fit(&mut pool.free, class, 2) {
            pool.stats.reused += 1;
            leases.all.push(raw.clone());
            raw
        } else if let Some(raw) = (class >= (64 << 10)).then(|| take_best_fit(&mut leases.idle, class, 4)).flatten() {
            pool.stats.reused += 1;
            raw
        } else if let Some(raw) = (class >= (64 << 10)).then(|| take_best_fit(&mut pool.free, class, 4)).flatten() {
            pool.stats.reused += 1;
            leases.all.push(raw.clone());
            raw
        } else {
            let raw = self.alloc_raw(class)?;
            pool.stats.allocated_buffers += 1;
            pool.stats.allocated_bytes += class;
            leases.all.push(raw.clone());
            raw
        };
        drop((leases, pool));
        Ok(Scratch { buf: GpuBuffer::from_raw(raw, len), batch, _marker: PhantomData })
    }

    /// Counters of the context-wide scratch pool.
    pub fn scratch_stats(&self) -> ScratchStats {
        self.pool.borrow().stats()
    }

    /// Frees every idle pooled buffer. Buffers leased to a batch that has not completed are unaffected.
    pub fn trim_scratch(&self) {
        self.pool.borrow_mut().trim();
    }

    /// Takes every idle pooled buffer out of the pool, as `trim_scratch` does, but for the caller to free (drop) on
    /// a thread of its own: releasing them gives their memory back, which costs about what the kernel's teardown at
    /// exit would (std hello ends with about 240 MB of scratch, used by the front's type stage).
    pub fn take_scratch(&self) -> IdleScratch {
        let mut pool = self.pool.borrow_mut();
        let free = std::mem::take(&mut pool.free);
        pool.stats = ScratchStats::default();
        IdleScratch(free)
    }
}

/// Persistent low-priority background reaper for dropped multi-MiB `IdleScratch` Metal buffers, so callers like
/// `drop(ctx.take_scratch())` never block the critical path on 240+ MiB of `MTLBuffer` `vm_deallocate` syscalls
/// while still freeing those pages before `_exit(0)` (cutting XNU `vm_map_destroy` teardown latency too).
fn drop_scratch_async(bufs: Vec<RawBuffer>) {
    struct SendBufs(Vec<RawBuffer>);
    // SAFETY: `RawBuffer`s removed from `ScratchPool::free` are exclusively owned and Metal releases are thread-safe.
    unsafe impl Send for SendBufs {}

    static REAPER: OnceLock<Mutex<mpsc::Sender<SendBufs>>> = OnceLock::new();
    let tx = REAPER.get_or_init(|| {
        let (tx, rx) = mpsc::channel::<SendBufs>();
        let _ = std::thread::Builder::new().name("concorde-gpu-reaper".into()).spawn(move || {
            concorde_cpu::Qos::Utility.set_current();
            for batch in rx {
                let _span = concorde_cpu::trace::span("gpu: release idle scratch");
                drop(batch.0);
            }
        });
        Mutex::new(tx)
    });
    let sent = tx.lock().ok().is_some_and(|s| s.send(SendBufs(bufs)).is_ok());
    if !sent {
        // Fallback if reaper thread unavailable: dropped here when `SendBufs` failed.
    }
}

/// Scratch buffers taken out of a context's pool (`MetalContext::take_scratch`): dropping it releases them
/// asynchronously on a `Qos::Utility` background thread when `>= 4 MiB`.
pub struct IdleScratch(Vec<RawBuffer>);

// SAFETY: the buffers left the pool and no batch holds them (only idle ones are taken), so nothing else references
// them; Metal objects may be released on any thread.
unsafe impl Send for IdleScratch {}

impl IdleScratch {
    /// The buffers' bytes.
    pub fn bytes(&self) -> usize {
        self.0.iter().map(|b| b.length()).sum()
    }
}

impl Drop for IdleScratch {
    fn drop(&mut self) {
        if self.bytes() >= (4 << 20) {
            let bufs = std::mem::take(&mut self.0);
            drop_scratch_async(bufs);
        }
    }
}

pub(crate) type SharedPool = Rc<RefCell<ScratchPool>>;
