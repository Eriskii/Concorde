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

/// Tight-memory cap (`256 MiB`) used on `<= 16 GiB` hosts or whenever `CONCORDE_MAX_RSS_MB` is set (keeping
/// 450-crate builds like `makima` safely under `10 GiB` with zero multi-GiB `IOAccelerator` hoarding).
const TIGHT_MAX_IDLE_BYTES: usize = 256 << 20;

/// Ceiling (`1024 MiB`) for RAM-scaled wide-memory defaults (`1/64` of physical RAM: `256 MiB` on `<= 16 GiB`,
/// `512 MiB` on `32 GiB`, `768 MiB` on `48 GiB`, `1024 MiB` on `>= 64 GiB`). Still `7×–9×` below unbounded
/// hoarding while avoiding mid-stage scratch eviction during `rustc-main` `collect` (`-150–230 ms` on 48 GiB).
const WIDE_MAX_IDLE_BYTES: usize = 1024 << 20;

/// Physical system RAM in bytes (`hw.memsize` on Apple targets), or `None` if unavailable.
#[cfg(target_vendor = "apple")]
fn physical_ram_bytes() -> Option<u64> {
    let mut bytes: u64 = 0;
    let mut len = std::mem::size_of::<u64>();
    // SAFETY: `sysctlbyname` writes at most `len` bytes into `bytes` for `hw.memsize`.
    let r = unsafe {
        libc::sysctlbyname(
            c"hw.memsize".as_ptr(),
            (&mut bytes as *mut u64).cast::<libc::c_void>(),
            &mut len,
            std::ptr::null_mut(),
            0,
        )
    };
    (r == 0 && bytes > 0).then_some(bytes)
}

#[cfg(not(target_vendor = "apple"))]
fn physical_ram_bytes() -> Option<u64> {
    None
}

/// Computes the default idle scratch cap in bytes for a given physical RAM size and `CONCORDE_MAX_RSS_MB` presence:
/// `256 MiB` under tight RSS (`CONCORDE_MAX_RSS_MB` set or `<= 16 GiB`), otherwise `physical_ram / 64` clamped to
/// `256..=1024 MiB` (`512 MiB` on `32 GiB`, `768 MiB` on `48 GiB`, `1024 MiB` on `>= 64 GiB`).
fn default_max_idle_bytes_for(mem_bytes: Option<u64>, rss_env_set: bool) -> usize {
    if rss_env_set {
        return TIGHT_MAX_IDLE_BYTES;
    }
    match mem_bytes {
        Some(bytes) => {
            let scaled = usize::try_from(bytes / 64).unwrap_or(WIDE_MAX_IDLE_BYTES);
            scaled.clamp(TIGHT_MAX_IDLE_BYTES, WIDE_MAX_IDLE_BYTES)
        }
        None => TIGHT_MAX_IDLE_BYTES,
    }
}

/// Default maximum idle bytes retained in a `MetalContext`'s `ScratchPool` across completed batches.
/// Override via `CONCORDE_GPU_SCRATCH_MAX_MB` (in MiB; `0` disables cross-batch pooling).
fn max_idle_bytes() -> usize {
    static CAP: OnceLock<usize> = OnceLock::new();
    *CAP.get_or_init(|| {
        std::env::var("CONCORDE_GPU_SCRATCH_MAX_MB")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .map_or_else(
                || default_max_idle_bytes_for(physical_ram_bytes(), std::env::var_os("CONCORDE_MAX_RSS_MB").is_some()),
                |mb| mb.saturating_mul(1 << 20),
            )
    })
}

/// Immediately marks exclusively-owned, completed buffers purgeable-empty (reclaiming XNU `ri_phys_footprint` on the
/// spot) and drops them (asynchronously on `concorde-gpu-reaper` when `>= 4 MiB` to stay off the critical path).
fn release_dead_buffers(bufs: Vec<RawBuffer>) {
    if bufs.is_empty() {
        return;
    }
    let mut total = 0usize;
    for b in &bufs {
        b.mark_purgeable_empty();
        total = total.saturating_add(b.length());
    }
    if total >= (4 << 20) {
        drop_scratch_async(bufs);
    } else {
        drop(bufs);
    }
}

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
    idle_bytes: usize,
    stats: ScratchStats,
}

impl ScratchPool {
    pub(crate) fn release(&mut self, buffers: Vec<RawBuffer>) {
        self.release_with_cap(buffers, max_idle_bytes());
    }

    fn release_with_cap(&mut self, buffers: Vec<RawBuffer>, cap: usize) {
        let mut evicted = Vec::new();
        for b in buffers {
            let len = b.length();
            if len > cap {
                evicted.push(b);
            } else {
                self.idle_bytes = self.idle_bytes.saturating_add(len);
                self.free.push(b);
            }
        }
        // Evict oldest idle buffers first (FIFO) until `idle_bytes <= cap` so consecutive batches in the same stage
        // keep their hot working set while stale multi-100 MiB buffers from earlier stages are freed immediately.
        let mut drop_prefix = 0usize;
        while self.idle_bytes > cap && drop_prefix < self.free.len() {
            self.idle_bytes = self.idle_bytes.saturating_sub(self.free[drop_prefix].length());
            drop_prefix += 1;
        }
        if drop_prefix > 0 {
            evicted.extend(self.free.drain(..drop_prefix));
        }
        release_dead_buffers(evicted);
    }

    fn take_from_free(&mut self, class: usize, max_mult: usize) -> Option<RawBuffer> {
        let raw = take_best_fit(&mut self.free, class, max_mult)?;
        self.idle_bytes = self.idle_bytes.saturating_sub(raw.length());
        Some(raw)
    }

    pub(crate) fn stats(&self) -> ScratchStats {
        ScratchStats { pooled_buffers: self.free.len(), ..self.stats }
    }

    pub(crate) fn idle_bytes(&self) -> usize {
        self.idle_bytes
    }

    pub(crate) fn trim(&mut self) {
        let free = std::mem::take(&mut self.free);
        self.idle_bytes = 0;
        self.stats = ScratchStats::default();
        release_dead_buffers(free);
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
        } else if let Some(raw) = pool.take_from_free(class, 2) {
            pool.stats.reused += 1;
            leases.all.push(raw.clone());
            raw
        } else if let Some(raw) = (class >= (64 << 10)).then(|| take_best_fit(&mut leases.idle, class, 4)).flatten() {
            pool.stats.reused += 1;
            raw
        } else if let Some(raw) = (class >= (64 << 10)).then(|| pool.take_from_free(class, 4)).flatten() {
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

    /// Total idle bytes currently retained in the context-wide scratch pool.
    pub fn idle_scratch_bytes(&self) -> usize {
        self.pool.borrow().idle_bytes()
    }

    /// Frees every idle pooled buffer, immediately marking Metal buffers `MTLPurgeableState::Empty` (reclaiming XNU
    /// `ri_phys_footprint` on the spot) and dropping `>= 4 MiB` batches off the critical path. Buffers leased to a
    /// batch that has not completed are unaffected.
    pub fn trim_scratch(&self) {
        self.pool.borrow_mut().trim();
    }

    /// Alias for [`Self::trim_scratch`]: immediately reclaims all idle scratch buffers between pipeline sub-stages.
    pub fn clear_scratch(&self) {
        self.trim_scratch();
    }

    /// Takes every idle pooled buffer out of the pool, as `trim_scratch` does, but for the caller to free (drop) on
    /// a thread of its own: releasing them gives their memory back, which costs about what the kernel's teardown at
    /// exit would (std hello ends with about 240 MB of scratch, used by the front's type stage).
    pub fn take_scratch(&self) -> IdleScratch {
        let mut pool = self.pool.borrow_mut();
        let free = std::mem::take(&mut pool.free);
        pool.idle_bytes = 0;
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
        release_dead_buffers(std::mem::take(&mut self.0));
    }
}

pub(crate) type SharedPool = Rc<RefCell<ScratchPool>>;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scratch_pool_caps_idle_bytes_and_evicts_oldest() {
        let mut pool = ScratchPool::default();
        let cap = 256 << 10; // 256 KiB cap for fast unit test
        let b1 = RawBuffer::alloc_host(128 << 10).unwrap();
        let b2 = RawBuffer::alloc_host(128 << 10).unwrap();
        let b3 = RawBuffer::alloc_host(128 << 10).unwrap();
        let huge = RawBuffer::alloc_host(512 << 10).unwrap();

        pool.release_with_cap(vec![b1, b2], cap);
        assert_eq!(pool.stats().pooled_buffers, 2);
        assert_eq!(pool.idle_bytes(), 256 << 10);

        // Adding a 3rd 128 KiB buffer evicts the oldest so total stays <= 256 KiB.
        pool.release_with_cap(vec![b3], cap);
        assert_eq!(pool.stats().pooled_buffers, 2);
        assert_eq!(pool.idle_bytes(), 256 << 10);

        // A single buffer larger than `cap` is evicted immediately without displacing warm buffers.
        pool.release_with_cap(vec![huge], cap);
        assert_eq!(pool.stats().pooled_buffers, 2);
        assert_eq!(pool.idle_bytes(), 256 << 10);

        // Taking a buffer decrements `idle_bytes` accurately.
        let taken = pool.take_from_free(128 << 10, 2).expect("must reuse pooled buffer");
        assert_eq!(taken.length(), 128 << 10);
        assert_eq!(pool.idle_bytes(), 128 << 10);

        pool.trim();
        assert_eq!(pool.stats().pooled_buffers, 0);
        assert_eq!(pool.idle_bytes(), 0);
    }

    #[test]
    fn default_max_idle_bytes_scales_with_ram_and_rss_env() {
        const GIB: u64 = 1 << 30;
        const MIB: usize = 1 << 20;
        // Tight-memory hosts and any explicit CONCORDE_MAX_RSS_MB stay strictly at 256 MiB.
        assert_eq!(default_max_idle_bytes_for(None, false), 256 * MIB);
        assert_eq!(default_max_idle_bytes_for(Some(8 * GIB), false), 256 * MIB);
        assert_eq!(default_max_idle_bytes_for(Some(16 * GIB), false), 256 * MIB);
        assert_eq!(default_max_idle_bytes_for(Some(48 * GIB), true), 256 * MIB);
        assert_eq!(default_max_idle_bytes_for(Some(128 * GIB), true), 256 * MIB);
        // Wide-RAM hosts scale cleanly at 1/64 RAM clamped to 256..=1024 MiB.
        assert_eq!(default_max_idle_bytes_for(Some(24 * GIB), false), 384 * MIB);
        assert_eq!(default_max_idle_bytes_for(Some(32 * GIB), false), 512 * MIB);
        assert_eq!(default_max_idle_bytes_for(Some(48 * GIB), false), 768 * MIB);
        assert_eq!(default_max_idle_bytes_for(Some(64 * GIB), false), 1024 * MIB);
        assert_eq!(default_max_idle_bytes_for(Some(128 * GIB), false), 1024 * MIB);
    }
}
