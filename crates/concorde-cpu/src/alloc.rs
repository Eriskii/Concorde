//! Three-tier fast allocator for Concorde's 16-thread compilation workloads:
//!
//! - **Tier 1 (Small, `1..=16_384` bytes, `align <= 16`)**: 36 thread-local size-class freelists carved from 8 MiB
//!   `mmap` chunks (~3 ns fast path, zero atomics), with two-list hysteresis (`free` + `spare`, `<= 64 KiB` per class
//!   per batch) flushing overflow batches to an intrusive linked-list `DEPOT` so live threads never hoard unbounded
//!   cross-thread freed blocks, plus untouched-tail `munmap` when a thread exits.
//! - **Tier 2 (Medium/Large, `16_385..=16 MiB`, `align <= 16 KiB`, plus `16 KiB` with `16 < align <= 16 KiB`)**:
//!   16 cache-line-aligned stripes of power-of-two recycled `System` blocks (capped at 256 MiB, with per-bucket slot
//!   caps for multi-MiB blocks) to avoid XNU `vm_map_lock` contention across worker threads.
//! - **Tier 3 (Everything else)**: direct passthrough to `std::alloc::System`.
//!
//! Set `CONCORDE_FAST_ALLOC=0` before first allocation to bypass Tiers 1 & 2 and delegate everything to `System`.
//! Zero heap allocation occurs inside the allocator itself.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::{Cell, UnsafeCell};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicUsize, Ordering};

// --- Global bypass latch ---

/// `0` = uninitialized, `1` = bypassed (`CONCORDE_FAST_ALLOC=0`), `2` = active.
static ENABLED: AtomicU8 = AtomicU8::new(0);

#[inline(always)]
fn fast_enabled() -> bool {
    match ENABLED.load(Ordering::Relaxed) {
        2 => true,
        1 => false,
        _ => init_enabled(),
    }
}

#[cold]
fn init_enabled() -> bool {
    // SAFETY: `getenv` with a NUL-terminated name is safe before `main` and inside `GlobalAlloc`.
    let v = unsafe { libc::getenv(c"CONCORDE_FAST_ALLOC".as_ptr()) };
    let off = !v.is_null() && unsafe { std::ffi::CStr::from_ptr(v) }.to_bytes() == b"0";
    let want = if off { 1 } else { 2 };
    let actual = match ENABLED.compare_exchange(0, want, Ordering::AcqRel, Ordering::Acquire) {
        Ok(_) => want,
        Err(prev) => prev,
    };
    actual == 2
}

// --- Tier 1: Thread-local small-block freelists (1..=16_384 bytes, align <= 16) ---

const SMALL_MAX: usize = 16_384;
const SMALL_CLASSES: usize = 36;
/// Geometric Tier-1 slab sizing: starts at 256 KiB so short-lived helper threads avoid 8 MiB `mmap`/`munmap` churn,
/// growing 4x per refill (`256 KiB -> 1 MiB -> 4 MiB -> 8 MiB`) so active compiler workers hit 8 MiB slabs quickly.
const SMALL_CHUNK_MIN_SHIFT: u8 = 18; // 256 KiB
const SMALL_CHUNK_MAX_SHIFT: u8 = 23; // 8 MiB

#[inline(always)]
fn is_small(layout: Layout) -> bool {
    let s = layout.size();
    s >= 1 && s <= SMALL_MAX && layout.align() <= 16
}

#[inline(always)]
const fn small_class(size: usize) -> usize {
    if size <= 128 {
        (size - 1) >> 4
    } else {
        let s = size - 1;
        let msb = (usize::BITS - 1 - s.leading_zeros()) as usize;
        let group = msb - 7;
        let q = (s >> (msb - 2)) & 3;
        8 + (group << 2) + q
    }
}

#[inline(always)]
const fn small_class_size(c: usize) -> usize {
    if c < 8 {
        (c + 1) << 4
    } else {
        let g = (c - 8) >> 2;
        let q = (c - 8) & 3;
        (5 + q) << (g + 5)
    }
}

/// Target batch size (~64 KiB, clamped to `4..=512` blocks) for per-thread Tier-1 freelist hysteresis and `DEPOT`
/// handoff. Caps dead small blocks trapped on a live thread at `<= 4.1 MiB` across all 36 classes.
#[inline(always)]
const fn small_batch(c: usize) -> u32 {
    let n = 65_536 / small_class_size(c);
    if n < 4 {
        4
    } else if n > 512 {
        512
    } else {
        n as u32
    }
}

struct Local {
    free: [Cell<usize>; SMALL_CLASSES],
    spare: [Cell<usize>; SMALL_CLASSES],
    count: [Cell<u32>; SMALL_CLASSES],
    bump: Cell<usize>,
    end: Cell<usize>,
    chunk_shift: Cell<u8>,
    t2_bump: Cell<usize>,
    t2_end: Cell<usize>,
    t2_shift: Cell<u8>,
    /// `0` = hook not registered, `1` = hook registered, `2` = thread exiting.
    state: Cell<u8>,
}

impl Local {
    const fn new() -> Self {
        Self {
            free: [const { Cell::new(0) }; SMALL_CLASSES],
            spare: [const { Cell::new(0) }; SMALL_CLASSES],
            count: [const { Cell::new(0) }; SMALL_CLASSES],
            bump: Cell::new(0),
            end: Cell::new(0),
            chunk_shift: Cell::new(SMALL_CHUNK_MIN_SHIFT),
            t2_bump: Cell::new(0),
            t2_end: Cell::new(0),
            t2_shift: Cell::new(T2_CHUNK_MIN_SHIFT),
            state: Cell::new(0),
        }
    }
}

struct Hook;

thread_local! {
    static LOCAL: Local = const { Local::new() };
    static HOOK: Hook = const { Hook };
}

/// Per-size-class intrusive singly-linked stack of freed small-block batches, cache-line isolated (128 B on Apple
/// Silicon) to eliminate cross-class spinlock contention and false sharing across 16+ compiler worker threads.
///
/// Every Tier-1 block is 16-byte aligned and at least 16 bytes (`>= 2 * size_of::<usize>()`): word 0 links blocks
/// within a batch and word 1 of a batch head links batches in `DEPOT` (zero fixed slot cap, zero leaks).
#[repr(align(128))]
struct DepotBucket {
    lock: AtomicBool,
    waiting: AtomicUsize,
    head: UnsafeCell<usize>,
}

// SAFETY: `head` is accessed exclusively while holding `self.lock`.
unsafe impl Sync for DepotBucket {}

impl DepotBucket {
    const fn new() -> Self {
        Self { lock: AtomicBool::new(false), waiting: AtomicUsize::new(0), head: UnsafeCell::new(0) }
    }

    #[inline]
    fn with_locked<R>(&self, f: impl FnOnce(&mut usize) -> R) -> R {
        while self.lock.compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed).is_err() {
            std::hint::spin_loop();
        }
        // SAFETY: exclusive access under `self.lock`.
        let r = f(unsafe { &mut *self.head.get() });
        self.lock.store(false, Ordering::Release);
        r
    }

    #[inline]
    fn push_locked(&self, slot: &mut usize, head: usize) {
        const { assert!(std::mem::size_of::<usize>() * 2 <= 16) };
        let prev = *slot;
        // SAFETY: `head` is a 16-byte-aligned freed block of this class (`size >= 16`); word 1 links batches.
        unsafe { *((head as *mut usize).add(1)) = prev };
        *slot = head;
        self.waiting.fetch_add(1, Ordering::Relaxed);
    }
}

static DEPOT: [DepotBucket; SMALL_CLASSES] = [const { DepotBucket::new() }; SMALL_CLASSES];

#[cold]
fn depot_push(c: usize, head: usize) {
    let b = &DEPOT[c];
    b.with_locked(|slot| b.push_locked(slot, head));
}

#[cold]
fn depot_pop(c: usize) -> usize {
    let b = &DEPOT[c];
    b.with_locked(|slot| {
        let head = *slot;
        if head != 0 {
            // SAFETY: `head` is a batch head pushed by `push_locked`; word 1 stores the next batch head.
            let next_batch = unsafe { *((head as *const usize).add(1)) };
            *slot = next_batch;
            b.waiting.fetch_sub(1, Ordering::Relaxed);
        }
        head
    })
}

impl Drop for Hook {
    fn drop(&mut self) {
        let _ = LOCAL.try_with(|l| {
            l.state.set(2);
            for c in 0..SMALL_CLASSES {
                let h = l.free[c].replace(0);
                let s = l.spare[c].replace(0);
                l.count[c].set(0);
                if h != 0 || s != 0 {
                    let b = &DEPOT[c];
                    b.with_locked(|slot| {
                        if h != 0 {
                            b.push_locked(slot, h);
                        }
                        if s != 0 {
                            b.push_locked(slot, s);
                        }
                    });
                }
            }
            let bump = l.bump.replace(0);
            let end = l.end.replace(0);
            if bump != 0 && end > bump {
                let page = crate::page_size();
                let tail = bump.div_ceil(page) * page;
                if end > tail {
                    // SAFETY: `[tail, end)` is an untouched page-aligned tail of our `mmap` chunk.
                    unsafe { libc::munmap(tail as *mut libc::c_void, end - tail) };
                }
            }
            let t2_bump = l.t2_bump.replace(0);
            let t2_end = l.t2_end.replace(0);
            if t2_bump != 0 && t2_end > t2_bump {
                let page = crate::page_size();
                let tail = t2_bump.div_ceil(page) * page;
                if t2_end > tail {
                    // SAFETY: `[tail, t2_end)` is an untouched page-aligned tail of our Tier-2 `mmap` chunk.
                    unsafe { libc::munmap(tail as *mut libc::c_void, t2_end - tail) };
                }
            }
        });
    }
}

#[inline(always)]
fn ensure_hook(l: &Local) {
    if l.state.get() == 0 {
        l.state.set(1);
        let _ = HOOK.try_with(|_| {});
    }
}

#[cold]
fn small_refill(l: &Local, c: usize) -> *mut u8 {
    ensure_hook(l);
    let spare = l.spare[c].replace(0);
    if spare != 0 {
        // SAFETY: `spare` is a valid freed block of class `c` storing the next pointer in word 0.
        let next = unsafe { *(spare as *const usize) };
        l.free[c].set(next);
        l.count[c].set(small_batch(c) - 1);
        return spare as *mut u8;
    }
    if DEPOT[c].waiting.load(Ordering::Relaxed) != 0 {
        let head = depot_pop(c);
        if head != 0 {
            // SAFETY: `head` is a valid freed block of class `c` storing the next pointer in word 0.
            let next = unsafe { *(head as *const usize) };
            l.free[c].set(next);
            l.count[c].set(small_batch(c) - 1);
            return head as *mut u8;
        }
    }
    l.count[c].set(0);
    let sz = small_class_size(c);
    let mut bump = l.bump.get();
    if bump + sz > l.end.get() {
        let shift = l.chunk_shift.get().clamp(SMALL_CHUNK_MIN_SHIFT, SMALL_CHUNK_MAX_SHIFT);
        let chunk = 1usize << shift;
        let flags = libc::MAP_PRIVATE | libc::MAP_ANON;
        // SAFETY: anonymous private read-write `mmap` of `chunk` bytes (`256 KiB..=8 MiB`).
        let p = unsafe { libc::mmap(std::ptr::null_mut(), chunk, libc::PROT_READ | libc::PROT_WRITE, flags, -1, 0) };
        if p == libc::MAP_FAILED {
            return std::ptr::null_mut();
        }
        bump = p as usize;
        l.end.set(bump + chunk);
        l.chunk_shift.set((shift + 2).min(SMALL_CHUNK_MAX_SHIFT));
    }
    l.bump.set(bump + sz);
    bump as *mut u8
}

#[cold]
fn small_flush(l: &Local, c: usize, head: usize) {
    l.free[c].set(0);
    l.count[c].set(0);
    if l.state.get() == 2 {
        let prev = l.spare[c].replace(0);
        let b = &DEPOT[c];
        b.with_locked(|slot| {
            b.push_locked(slot, head);
            if prev != 0 {
                b.push_locked(slot, prev);
            }
        });
        return;
    }
    // Keep the freshest batch in `spare` for hot alloc/free loops and send the older overflow batch to `DEPOT`.
    let prev = l.spare[c].replace(head);
    if prev != 0 {
        depot_push(c, prev);
    }
}

#[inline(always)]
fn small_alloc(c: usize) -> *mut u8 {
    LOCAL.with(|l| {
        let h = l.free[c].get();
        if h != 0 {
            // SAFETY: `h` is a valid freed block of class `c` storing the next pointer in word 0.
            let next = unsafe { *(h as *const usize) };
            l.free[c].set(next);
            l.count[c].set(l.count[c].get().saturating_sub(1));
            h as *mut u8
        } else {
            small_refill(l, c)
        }
    })
}

#[inline(always)]
fn small_dealloc(ptr: *mut u8, c: usize) {
    LOCAL.with(|l| {
        ensure_hook(l);
        let head = l.free[c].get();
        // SAFETY: `ptr` is a valid 16-byte-aligned block of size `>= 16 >= size_of::<usize>()`.
        unsafe { *(ptr as *mut usize) = head };
        let cnt = l.count[c].get() + 1;
        if cnt < small_batch(c) {
            l.free[c].set(ptr as usize);
            l.count[c].set(cnt);
        } else {
            small_flush(l, c, ptr as usize);
        }
    });
}

// --- Tier 2: Striped power-of-two block recycler (16 KiB ..= 2 MiB) ---

const MIN_POOL_SIZE: usize = 16_384; // 16 KiB (2^14)
const MAX_POOL_SIZE: usize = 2 << 20; // 2 MiB (2^21); >= 4 MiB blocks go straight to System so dead multi-MiB Vecs return to the OS
const BUCKETS: usize = 8; // 2^14 ..= 2^21
/// Buckets `0..6` (`16 KiB ..= 512 KiB`) are carved from `2..=8 MiB` anonymous `mmap` slabs instead of individual
/// `System::alloc(Layout(cap, 16 KiB))` (`libmalloc` `large_malloc` -> `mach_vm_allocate`), cutting XNU `vm_map_lock`
/// contention and `vm_map_entry` count by 16-512x while keeping `1..=2 MiB` blocks reclaimable via `System::dealloc`.
const T2_SLAB_BUCKETS: usize = 6; // 16 KiB ..= 512 KiB
const T2_CHUNK_MIN_SHIFT: u8 = 21; // 2 MiB
const T2_CHUNK_MAX_SHIFT: u8 = 23; // 8 MiB
const STRIPES: usize = 16;
const SLOTS: usize = 32;
const T2_POOL_TIGHT_BYTES: usize = 64 << 20;
const T2_POOL_WIDE_BYTES: usize = 192 << 20;
const T2_OVERFLOW_TIGHT_BYTES: usize = 32 << 20;
const T2_OVERFLOW_WIDE_BYTES: usize = 64 << 20;

/// `0` = uninitialized, `1` = tight RSS (`CONCORDE_MAX_RSS_MB` set or `<= 16 GiB` host), `2` = wide RAM (`> 16 GiB`).
static T2_BUDGET_MODE: AtomicU8 = AtomicU8::new(0);

#[inline(always)]
const fn t2_budget_for(mem_bytes: u64, rss_env_set: bool) -> (usize, usize) {
    if rss_env_set || (mem_bytes > 0 && mem_bytes <= (16u64 << 30)) {
        (T2_POOL_TIGHT_BYTES, T2_OVERFLOW_TIGHT_BYTES)
    } else {
        (T2_POOL_WIDE_BYTES, T2_OVERFLOW_WIDE_BYTES)
    }
}

#[cold]
fn init_t2_budget_wide() -> bool {
    // SAFETY: `getenv` with a NUL-terminated name is safe before `main` and inside `GlobalAlloc` (zero heap alloc).
    let v = unsafe { libc::getenv(c"CONCORDE_MAX_RSS_MB".as_ptr()) };
    let rss_env_set = !v.is_null() && unsafe { *v } != 0;
    let mem = crate::host_memory_bytes();
    let (pool_max, _) = t2_budget_for(mem, rss_env_set);
    let want = if pool_max == T2_POOL_WIDE_BYTES { 2 } else { 1 };
    let actual = match T2_BUDGET_MODE.compare_exchange(0, want, Ordering::AcqRel, Ordering::Acquire) {
        Ok(_) => want,
        Err(prev) => prev,
    };
    actual == 2
}

#[inline(always)]
fn t2_budget_wide() -> bool {
    match T2_BUDGET_MODE.load(Ordering::Relaxed) {
        2 => true,
        1 => false,
        _ => init_t2_budget_wide(),
    }
}

#[inline(always)]
fn t2_pool_max_bytes() -> usize {
    if t2_budget_wide() { T2_POOL_WIDE_BYTES } else { T2_POOL_TIGHT_BYTES }
}

#[inline(always)]
fn t2_overflow_max_bytes() -> usize {
    if t2_budget_wide() { T2_OVERFLOW_WIDE_BYTES } else { T2_OVERFLOW_TIGHT_BYTES }
}

/// Per-bucket bounded overflow intrusive freelist for slab-carved Tier-2 blocks (`16 KiB ..= 512 KiB`) when striped
/// `POOL` is full or briefly contended: absorbs transient spikes with O(1) warm reuse (zero `munmap` / XNU
/// `vm_map_lock` contention / `vm_map_entry` slab fragmentation), unmaps once `T2_OVERFLOW_BYTES` reaches its ceiling,
/// and is drained completely to `0 B` by [`purge_caches`] between compiler phases.
static T2_OVERFLOW: [DepotBucket; T2_SLAB_BUCKETS] = [const { DepotBucket::new() }; T2_SLAB_BUCKETS];
static T2_OVERFLOW_BYTES: AtomicUsize = AtomicUsize::new(0);

#[cold]
fn t2_overflow_push_raw(bucket: usize, ptr: *mut u8) {
    let b = &T2_OVERFLOW[bucket];
    b.with_locked(|slot| {
        let prev = *slot;
        // SAFETY: `ptr` is a 16 KiB-aligned freed block of size `>= 16 KiB >= size_of::<usize>()`.
        unsafe { *(ptr as *mut usize) = prev };
        *slot = ptr as usize;
        b.waiting.fetch_add(1, Ordering::Relaxed);
    });
}

#[cold]
fn t2_overflow_push(bucket: usize, cap: usize, ptr: *mut u8) {
    T2_OVERFLOW_BYTES.fetch_add(cap, Ordering::Relaxed);
    t2_overflow_push_raw(bucket, ptr);
}

#[cold]
fn t2_overflow_pop(bucket: usize, cap: usize) -> *mut u8 {
    let b = &T2_OVERFLOW[bucket];
    b.with_locked(|slot| {
        let head = *slot;
        if head != 0 {
            // SAFETY: `head` was pushed by `t2_overflow_push_raw`; word 0 holds the next block pointer.
            let next = unsafe { *(head as *const usize) };
            *slot = next;
            b.waiting.fetch_sub(1, Ordering::Relaxed);
            T2_OVERFLOW_BYTES.fetch_sub(cap, Ordering::Relaxed);
        }
        head as *mut u8
    })
}

/// Immediately unmaps a page-aligned slab-carved Tier-2 block (`16 KiB ..= 512 KiB`) back to the OS, falling back to
/// `T2_OVERFLOW` only on hypothetical hosts with `page_size() > 16 KiB`.
#[cold]
fn t2_unmap_direct(bucket: usize, cap: usize, ptr: *mut u8) {
    let page = crate::page_size();
    if cap.is_multiple_of(page) && (ptr as usize).is_multiple_of(page) {
        // SAFETY: `[ptr, ptr + cap)` is an exclusively owned page-aligned sub-range of an anonymous `mmap` slab.
        unsafe { libc::munmap(ptr.cast::<libc::c_void>(), cap) };
    } else {
        t2_overflow_push(bucket, cap, ptr);
    }
}

/// Absorbs a slab-carved Tier-2 overflow block (`16 KiB ..= 512 KiB`) into the bounded `T2_OVERFLOW` freelist when
/// under `t2_overflow_max_bytes()` (avoiding XNU `vm_map_lock` + `vm_map_entry` fragmentation on hot 16-thread phases),
/// and unmaps directly back to the OS once the overflow ceiling is reached so multi-hundred-crate builds never hoard.
#[cold]
fn t2_unmap_or_overflow(bucket: usize, cap: usize, ptr: *mut u8) {
    let max = t2_overflow_max_bytes();
    if T2_OVERFLOW_BYTES.load(Ordering::Relaxed) + cap <= max {
        if T2_OVERFLOW_BYTES.fetch_add(cap, Ordering::Relaxed) + cap <= max {
            t2_overflow_push_raw(bucket, ptr);
            return;
        }
        T2_OVERFLOW_BYTES.fetch_sub(cap, Ordering::Relaxed);
    }
    t2_unmap_direct(bucket, cap, ptr);
}

/// Drains all idle Tier-2 `POOL` stripes and `T2_OVERFLOW` buckets (unmapping `16 KiB..=512 KiB` blocks and returning
/// `1..=2 MiB` blocks to `System`) plus the calling thread's untouched Tier-2 slab tail, returning freed physical pages
/// to the OS between major compiler phases (`front` / `lower` / `codegen`) with zero hot-path overhead.
pub fn purge_caches() {
    if !fast_enabled() {
        return;
    }
    for (idx, s) in POOL.iter().enumerate() {
        while s.lock.compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed).is_err() {
            std::hint::spin_loop();
        }
        let mut drained: [([*mut u8; SLOTS], usize); BUCKETS] = [([std::ptr::null_mut(); SLOTS], 0); BUCKETS];
        // SAFETY: exclusive access under `s.lock`.
        let d = unsafe { &mut *s.data.get() };
        for b in 0..BUCKETS {
            let n = d.len[b];
            if n > 0 {
                drained[b].0[..n].copy_from_slice(&d.slots[b][..n]);
                drained[b].1 = n;
                d.len[b] = 0;
                BUCKET_MASK[b].fetch_and(!(1usize << idx), Ordering::Release);
                CACHED_BYTES.fetch_sub(n * (MIN_POOL_SIZE << b), Ordering::Relaxed);
            }
        }
        s.lock.store(false, Ordering::Release);
        for (b, (slots, n)) in drained.iter().enumerate() {
            if *n == 0 {
                continue;
            }
            let cap = MIN_POOL_SIZE << b;
            // SAFETY: `cap` is a power of two in `16 KiB ..= 2 MiB`, aligned to `MIN_POOL_SIZE`.
            let bl = unsafe { Layout::from_size_align_unchecked(cap, MIN_POOL_SIZE) };
            for &ptr in &slots[..*n] {
                if !ptr.is_null() {
                    if b < T2_SLAB_BUCKETS {
                        t2_unmap_direct(b, cap, ptr);
                    } else {
                        unsafe { System.dealloc(ptr, bl) };
                    }
                }
            }
        }
    }
    for b in 0..T2_SLAB_BUCKETS {
        let cap = MIN_POOL_SIZE << b;
        while T2_OVERFLOW[b].waiting.load(Ordering::Relaxed) != 0 {
            let ptr = t2_overflow_pop(b, cap);
            if ptr.is_null() {
                break;
            }
            t2_unmap_direct(b, cap, ptr);
        }
    }
    let _ = LOCAL.try_with(|l| {
        let t2_bump = l.t2_bump.replace(0);
        let t2_end = l.t2_end.replace(0);
        if t2_bump != 0 && t2_end > t2_bump {
            let page = crate::page_size();
            let tail = t2_bump.div_ceil(page) * page;
            if t2_end > tail {
                // SAFETY: `[tail, t2_end)` is an untouched page-aligned tail of our Tier-2 `mmap` chunk.
                unsafe { libc::munmap(tail as *mut libc::c_void, t2_end - tail) };
            }
        }
    });
}

#[cold]
fn t2_mmap_raw(bytes: usize) -> *mut u8 {
    let flags = libc::MAP_PRIVATE | libc::MAP_ANON;
    // SAFETY: anonymous zero-filled private `mmap` of a page-aligned multiple of `16 KiB`.
    let p = unsafe { libc::mmap(std::ptr::null_mut(), bytes, libc::PROT_READ | libc::PROT_WRITE, flags, -1, 0) };
    if p == libc::MAP_FAILED { std::ptr::null_mut() } else { p.cast::<u8>() }
}

/// Carve a fresh, kernel-zero-filled `cap`-byte (16 KiB-aligned) block for Tier-2 bucket `0..T2_SLAB_BUCKETS`.
#[cold]
fn t2_alloc_fresh_slab(cap: usize) -> *mut u8 {
    LOCAL
        .try_with(|l| {
            if l.state.get() == 2 {
                return t2_mmap_raw(cap);
            }
            ensure_hook(l);
            let mut bump = l.t2_bump.get();
            let end = l.t2_end.get();
            if bump + cap > end {
                // Return any untouched page-aligned tail directly to the OS instead of hoarding in `T2_OVERFLOW`.
                if bump != 0 && end > bump {
                    let page = crate::page_size();
                    let rem = end - bump;
                    if rem.is_multiple_of(page) && bump.is_multiple_of(page) {
                        // SAFETY: `[bump, end)` is an untouched page-aligned tail of our anonymous `mmap` slab.
                        unsafe { libc::munmap(bump as *mut libc::c_void, rem) };
                    } else {
                        let mut cur = bump;
                        let mut rem = rem;
                        while rem >= MIN_POOL_SIZE {
                            let shift = (usize::BITS - 1 - rem.leading_zeros()) as usize;
                            let b = (shift - 14).min(T2_SLAB_BUCKETS - 1);
                            let sz = MIN_POOL_SIZE << b;
                            t2_overflow_push(b, sz, cur as *mut u8);
                            cur += sz;
                            rem -= sz;
                        }
                    }
                }
                let shift = l.t2_shift.get().clamp(T2_CHUNK_MIN_SHIFT, T2_CHUNK_MAX_SHIFT);
                let chunk = (1usize << shift).max(cap);
                let p = t2_mmap_raw(chunk);
                if p.is_null() {
                    l.t2_bump.set(0);
                    l.t2_end.set(0);
                    return std::ptr::null_mut();
                }
                bump = p as usize;
                l.t2_end.set(bump + chunk);
                l.t2_shift.set((shift + 1).min(T2_CHUNK_MAX_SHIFT));
            }
            l.t2_bump.set(bump + cap);
            bump as *mut u8
        })
        .unwrap_or_else(|_| t2_mmap_raw(cap))
}

#[inline]
fn tier2_alloc(b: usize, cap: usize, bl: Layout) -> (*mut u8, bool) {
    let p = pop_cached(b, cap);
    if !p.is_null() {
        return (p, false);
    }
    if b < T2_SLAB_BUCKETS {
        if T2_OVERFLOW[b].waiting.load(Ordering::Relaxed) != 0 {
            let p = t2_overflow_pop(b, cap);
            if !p.is_null() {
                return (p, false);
            }
        }
        (t2_alloc_fresh_slab(cap), true)
    } else {
        (unsafe { System.alloc(bl) }, false)
    }
}

#[inline(always)]
const fn bucket_max_slots(bucket: usize) -> usize {
    match bucket {
        0..=5 => SLOTS, // 16 KiB ..= 512 KiB
        _ => 4,         // 1 MiB ..= 2 MiB
    }
}

#[repr(align(128))]
struct Stripe {
    lock: AtomicBool,
    data: UnsafeCell<StripeData>,
}

struct StripeData {
    slots: [[*mut u8; SLOTS]; BUCKETS],
    len: [usize; BUCKETS],
}

// SAFETY: `data` is only accessed while holding `lock`.
unsafe impl Sync for Stripe {}

const EMPTY_STRIPE: Stripe = Stripe {
    lock: AtomicBool::new(false),
    data: UnsafeCell::new(StripeData { slots: [[std::ptr::null_mut(); SLOTS]; BUCKETS], len: [0; BUCKETS] }),
};

static POOL: [Stripe; STRIPES] = [EMPTY_STRIPE; STRIPES];
/// Per-bucket bitmask of stripes holding `>= 1` cached block (`bit s == 1` iff stripe `s` may be non-empty).
/// Lets `pop_cached` skip empty buckets lock-free and find cross-thread cached blocks across all 16 stripes in O(1),
/// cutting redundant `System.alloc` calls and peak dirty RSS.
static BUCKET_MASK: [AtomicUsize; BUCKETS] = [const { AtomicUsize::new(0) }; BUCKETS];
static CACHED_BYTES: AtomicUsize = AtomicUsize::new(0);
static NEXT_STRIPE: AtomicUsize = AtomicUsize::new(0);

thread_local! {
    static THREAD_STRIPE: Cell<usize> = const { Cell::new(0) };
}

#[inline(always)]
fn my_stripe() -> usize {
    THREAD_STRIPE
        .try_with(|c| {
            let v = c.get();
            if v != 0 {
                return v - 1;
            }
            let s = NEXT_STRIPE.fetch_add(1, Ordering::Relaxed) % STRIPES;
            c.set(s + 1);
            s
        })
        .unwrap_or(0)
}

#[inline(always)]
fn pooled_cap(layout: Layout) -> Option<(usize, usize, Layout)> {
    if is_small(layout) {
        return None;
    }
    let size = layout.size();
    if (MIN_POOL_SIZE..=MAX_POOL_SIZE).contains(&size) && layout.align() <= MIN_POOL_SIZE {
        let cap = size.next_power_of_two();
        let bucket = (cap.trailing_zeros() - 14) as usize;
        // SAFETY: `cap` is a power of two in `16 KiB ..= 16 MiB`, so it is a valid multiple of `MIN_POOL_SIZE`.
        let block_layout = unsafe { Layout::from_size_align_unchecked(cap, MIN_POOL_SIZE) };
        Some((bucket, cap, block_layout))
    } else {
        None
    }
}

#[inline]
fn pop_cached(bucket: usize, cap: usize) -> *mut u8 {
    const STRIPE_BITS: usize = (1usize << STRIPES) - 1;
    let mask = BUCKET_MASK[bucket].load(Ordering::Acquire) & STRIPE_BITS;
    if mask == 0 {
        return std::ptr::null_mut();
    }
    let base = my_stripe();
    // Rotate mask so `base` (this thread's home stripe) is checked first, then any other non-empty stripe.
    let mut rot = ((mask >> base) | (mask << (STRIPES - base))) & STRIPE_BITS;
    let mut tries = 0u32;
    while rot != 0 && tries < 4 {
        let off = rot.trailing_zeros() as usize;
        rot &= rot - 1;
        let idx = (base + off) % STRIPES;
        let s = &POOL[idx];
        if s.lock.compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed).is_ok() {
            tries += 1;
            // SAFETY: exclusive access under `s.lock`.
            let d = unsafe { &mut *s.data.get() };
            let ptr = if d.len[bucket] > 0 {
                d.len[bucket] -= 1;
                if d.len[bucket] == 0 {
                    BUCKET_MASK[bucket].fetch_and(!(1usize << idx), Ordering::Release);
                }
                CACHED_BYTES.fetch_sub(cap, Ordering::Relaxed);
                d.slots[bucket][d.len[bucket]]
            } else {
                BUCKET_MASK[bucket].fetch_and(!(1usize << idx), Ordering::Release);
                std::ptr::null_mut()
            };
            s.lock.store(false, Ordering::Release);
            if !ptr.is_null() {
                return ptr;
            }
        }
    }
    std::ptr::null_mut()
}

#[inline]
fn push_cached(bucket: usize, cap: usize, ptr: *mut u8) -> bool {
    let max_bytes = t2_pool_max_bytes();
    if CACHED_BYTES.load(Ordering::Relaxed) + cap > max_bytes {
        return false;
    }
    let limit = bucket_max_slots(bucket);
    let base = my_stripe();
    for probe in 0..3 {
        let idx = (base + probe) % STRIPES;
        let s = &POOL[idx];
        if s.lock.compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed).is_ok() {
            // SAFETY: exclusive access under `s.lock`.
            let d = unsafe { &mut *s.data.get() };
            let stored = if d.len[bucket] < limit {
                if CACHED_BYTES.fetch_add(cap, Ordering::Relaxed) + cap <= max_bytes {
                    let was_empty = d.len[bucket] == 0;
                    d.slots[bucket][d.len[bucket]] = ptr;
                    d.len[bucket] += 1;
                    if was_empty {
                        BUCKET_MASK[bucket].fetch_or(1usize << idx, Ordering::Release);
                    }
                    true
                } else {
                    CACHED_BYTES.fetch_sub(cap, Ordering::Relaxed);
                    false
                }
            } else {
                false
            };
            s.lock.store(false, Ordering::Release);
            if stored {
                return true;
            }
        }
    }
    false
}

/// Three-tier fast `GlobalAlloc` (thread-local small freelists + striped medium/large recycler + `System`).
pub struct FastAlloc;

// SAFETY: Tier routing (`is_small` vs `pooled_cap` vs `System`) is a pure, mutually exclusive function of `Layout`
// latched by `fast_enabled()`, so every block is allocated and freed in the exact same tier and layout; `realloc`
// preserves `min(old_size, new_size)` bytes across all tier boundaries.
unsafe impl GlobalAlloc for FastAlloc {
    #[inline]
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if !fast_enabled() {
            return unsafe { System.alloc(layout) };
        }
        if is_small(layout) {
            return small_alloc(small_class(layout.size()));
        }
        match pooled_cap(layout) {
            Some((b, cap, bl)) => tier2_alloc(b, cap, bl).0,
            None => unsafe { System.alloc(layout) },
        }
    }

    #[inline]
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if !fast_enabled() {
            return unsafe { System.alloc_zeroed(layout) };
        }
        if is_small(layout) {
            let p = small_alloc(small_class(layout.size()));
            if !p.is_null() {
                unsafe { std::ptr::write_bytes(p, 0, layout.size()) };
            }
            return p;
        }
        match pooled_cap(layout) {
            Some((b, cap, bl)) => {
                if b < T2_SLAB_BUCKETS {
                    let (p, fresh) = tier2_alloc(b, cap, bl);
                    if !p.is_null() && !fresh {
                        unsafe { std::ptr::write_bytes(p, 0, layout.size()) };
                    }
                    p
                } else {
                    let p = pop_cached(b, cap);
                    if !p.is_null() {
                        unsafe { std::ptr::write_bytes(p, 0, layout.size()) };
                        p
                    } else {
                        unsafe { System.alloc_zeroed(bl) }
                    }
                }
            }
            None => unsafe { System.alloc_zeroed(layout) },
        }
    }

    #[inline]
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        if !fast_enabled() {
            unsafe { System.dealloc(ptr, layout) };
            return;
        }
        if is_small(layout) {
            small_dealloc(ptr, small_class(layout.size()));
            return;
        }
        match pooled_cap(layout) {
            Some((b, cap, bl)) => {
                if !push_cached(b, cap, ptr) {
                    if b < T2_SLAB_BUCKETS {
                        t2_unmap_or_overflow(b, cap, ptr);
                    } else {
                        unsafe { System.dealloc(ptr, bl) };
                    }
                }
            }
            None => unsafe { System.dealloc(ptr, layout) },
        }
    }

    #[inline]
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if !fast_enabled() {
            return unsafe { System.realloc(ptr, layout, new_size) };
        }
        let new_layout = unsafe { Layout::from_size_align_unchecked(new_size, layout.align()) };
        let old_small = is_small(layout);
        let new_small = is_small(new_layout);
        if old_small && new_small && small_class(layout.size()) == small_class(new_size) {
            return ptr;
        }
        let old_pool = pooled_cap(layout);
        let new_pool = pooled_cap(new_layout);
        if let (Some((_, old_cap, _)), Some((_, new_cap, _))) = (old_pool, new_pool)
            && old_cap == new_cap
        {
            return ptr;
        }
        if !old_small && !new_small && old_pool.is_none() && new_pool.is_none() {
            return unsafe { System.realloc(ptr, layout, new_size) };
        }
        let np = unsafe { self.alloc(new_layout) };
        if !np.is_null() {
            unsafe {
                std::ptr::copy_nonoverlapping(ptr, np, layout.size().min(new_size));
                self.dealloc(ptr, layout);
            }
        }
        np
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn small_size_classes_cover_range_and_are_disjoint_from_tier2() {
        for size in 1..=SMALL_MAX {
            let c = small_class(size);
            assert!(c < SMALL_CLASSES, "size {size} mapped to class {c}");
            let sz = small_class_size(c);
            assert!(sz >= size && sz.is_multiple_of(16), "size {size} -> class {c} size {sz}");
            if c > 0 {
                assert!(small_class_size(c - 1) < size, "size {size} fits in smaller class {}", c - 1);
            }
            assert_eq!(small_class(sz), c);
        }
        assert_eq!(small_class_size(0), 16);
        assert_eq!(small_class_size(SMALL_CLASSES - 1), SMALL_MAX);

        // Tier 1 and Tier 2 are mutually exclusive at the 16 KiB boundary.
        let t1 = Layout::from_size_align(16_384, 16).unwrap();
        assert!(is_small(t1) && pooled_cap(t1).is_none());
        let t2_aligned = Layout::from_size_align(16_384, 32).unwrap();
        assert!(!is_small(t2_aligned) && pooled_cap(t2_aligned).is_some());
        let t2_above = Layout::from_size_align(16_385, 8).unwrap();
        assert!(!is_small(t2_above) && pooled_cap(t2_above).is_some());
    }

    #[test]
    fn small_pooled_huge_and_overaligned_layouts() {
        let a = FastAlloc;
        let cases = [
            (1usize, 1usize),
            (64, 8),
            (128, 16),
            (129, 8),
            (4096, 16),
            (16_383, 16),
            (16_384, 8),
            (16_384, 32),
            (20_000, 64),
            (1 << 20, 4096),
            (16 << 20, 16_384),
            ((16 << 20) + 4096, 16),
            (32_768, 32_768),
            (64, 32),
        ];
        for (size, align) in cases {
            let l = Layout::from_size_align(size, align).unwrap();
            unsafe {
                let p = a.alloc(l);
                assert!(!p.is_null() && (p as usize).is_multiple_of(align));
                std::ptr::write_bytes(p, 0xAB, size.min(4096));
                a.dealloc(p, l);

                let z = a.alloc_zeroed(l);
                assert!(!z.is_null() && (z as usize).is_multiple_of(align));
                assert!(std::slice::from_raw_parts(z, size.min(4096)).iter().all(|&b| b == 0));
                a.dealloc(z, l);
            }
        }
    }

    #[test]
    fn realloc_handles_in_place_and_boundary_crossings() {
        let a = FastAlloc;
        unsafe {
            // Tier 1 same-class in-place -> Tier 1 grow -> Tier 2 -> Tier 2 in-place -> Tier 2 grow -> Tier 3 -> Tier 1.
            let l0 = Layout::from_size_align(130, 16).unwrap();
            let p0 = a.alloc(l0);
            for i in 0..130 {
                *p0.add(i) = (i & 0xFF) as u8;
            }
            let p0b = a.realloc(p0, l0, 155);
            assert_eq!(p0b, p0, "same small size class (160) must realloc in place");
            let l0b = Layout::from_size_align(155, 16).unwrap();
            let p0c = a.realloc(p0b, l0b, 1024);
            assert!((0..130).all(|i| *p0c.add(i) == (i & 0xFF) as u8));
            for i in 0..1024 {
                *p0c.add(i) = (i & 0xFF) as u8;
            }
            let l0c = Layout::from_size_align(1024, 16).unwrap();
            let p1 = a.realloc(p0c, l0c, 20_000);
            assert!((0..1024).all(|i| *p1.add(i) == (i & 0xFF) as u8));
            let l1 = Layout::from_size_align(20_000, 16).unwrap();
            let p2 = a.realloc(p1, l1, 30_000);
            assert_eq!(p2, p1, "same power-of-two bucket must realloc in place");
            let l2 = Layout::from_size_align(30_000, 16).unwrap();
            let p3 = a.realloc(p2, l2, 70_000);
            assert!((0..1024).all(|i| *p3.add(i) == (i & 0xFF) as u8));
            let l3 = Layout::from_size_align(70_000, 16).unwrap();
            let p4 = a.realloc(p3, l3, (16 << 20) + 128);
            assert!((0..1024).all(|i| *p4.add(i) == (i & 0xFF) as u8));
            let l4 = Layout::from_size_align((16 << 20) + 128, 16).unwrap();
            let p5 = a.realloc(p4, l4, 512);
            assert!((0..512).all(|i| *p5.add(i) == (i & 0xFF) as u8));
            a.dealloc(p5, Layout::from_size_align(512, 16).unwrap());
        }
    }

    #[test]
    fn thread_exit_hands_freelists_to_depot_and_reuses_cleanly() {
        // Spawn short-lived threads that allocate & free small blocks, handing their lists to DEPOT on exit.
        let l = Layout::from_size_align(240, 8).unwrap();
        for _ in 0..8 {
            std::thread::spawn(move || {
                let a = FastAlloc;
                let mut ptrs = Vec::with_capacity(64);
                unsafe {
                    for _ in 0..64 {
                        let p = a.alloc(l);
                        assert!(!p.is_null());
                        std::ptr::write_bytes(p, 0xCC, 240);
                        ptrs.push(p);
                    }
                    for p in ptrs {
                        a.dealloc(p, l);
                    }
                }
            })
            .join()
            .unwrap();
        }
        // A fresh thread allocates zeroed blocks of the same class (drawing from DEPOT) and verifies zeroing.
        std::thread::spawn(move || {
            let a = FastAlloc;
            unsafe {
                for _ in 0..64 {
                    let p = a.alloc_zeroed(l);
                    assert!(!p.is_null());
                    assert!(std::slice::from_raw_parts(p, 240).iter().all(|&b| b == 0));
                    a.dealloc(p, l);
                }
            }
        })
        .join()
        .unwrap();
    }

    #[test]
    fn live_cross_thread_small_dealloc_flushes_to_depot_and_reuses() {
        // Producer allocates many 1024-byte blocks (batch = 64); consumer frees them while staying alive,
        // forcing overflow batches (`> 2 * batch`) through `DEPOT` back to the producer with zero leaks.
        let l = Layout::from_size_align(1024, 16).unwrap();
        let c = small_class(1024);
        let batch = small_batch(c) as usize;
        let n = batch * 4;
        let (tx_ptrs, rx_ptrs) = std::sync::mpsc::channel::<Vec<usize>>();
        let (tx_done, rx_done) = std::sync::mpsc::channel::<()>();
        let (tx_stop, rx_stop) = std::sync::mpsc::channel::<()>();
        let consumer = std::thread::spawn(move || {
            let a = FastAlloc;
            while let Ok(ptrs) = rx_ptrs.recv() {
                unsafe {
                    for p in ptrs {
                        a.dealloc(p as *mut u8, l);
                    }
                }
                let _ = tx_done.send(());
            }
            let _ = rx_stop.recv();
        });
        let producer = std::thread::spawn(move || {
            let a = FastAlloc;
            let mut seen = std::collections::HashSet::with_capacity(n);
            let mut reused = 0usize;
            for round in 0..4 {
                let mut batch_ptrs = Vec::with_capacity(n);
                unsafe {
                    for _ in 0..n {
                        let p = a.alloc(l);
                        assert!(!p.is_null());
                        std::ptr::write_bytes(p, (round + 1) as u8, 1024);
                        if !seen.insert(p as usize) {
                            reused += 1;
                        }
                        batch_ptrs.push(p as usize);
                    }
                }
                tx_ptrs.send(batch_ptrs).unwrap();
                rx_done.recv().unwrap();
            }
            drop(tx_ptrs);
            if fast_enabled() {
                assert!(reused >= batch, "expected live cross-thread depot reuse >= {batch}, got {reused}");
            }
        });
        producer.join().unwrap();
        let _ = tx_stop.send(());
        consumer.join().unwrap();
    }

    #[test]
    fn concurrent_eight_thread_alloc_realloc_dealloc() {
        std::thread::scope(|s| {
            for t in 0..8usize {
                s.spawn(move || {
                    let a = FastAlloc;
                    let mut x = (t as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
                    let mut live: Vec<(*mut u8, Layout, u8)> = Vec::new();
                    for step in 0..600u64 {
                        x ^= x << 13;
                        x ^= x >> 7;
                        x ^= x << 17;
                        let tag = ((t as u64 ^ step) & 0xFF) as u8;
                        let size = match x % 7 {
                            0 => 1 + (x as usize % 128),
                            1 => 129 + (x as usize % 4_000),
                            2 => 4_096 + (x as usize % 12_288),
                            3 => 16_384 + (x as usize % 16_384),
                            4 => 65_536 + (x as usize % 65_536),
                            5 => 262_144,
                            _ => 1 << 20,
                        };
                        let align = 1usize << ((x >> 8) % 6 + 3); // 8..256 (hits both Tier 1 and Tier 2/3)
                        let l = Layout::from_size_align(size, align).unwrap();
                        unsafe {
                            let p = if step.is_multiple_of(3) {
                                let z = a.alloc_zeroed(l);
                                assert!(std::slice::from_raw_parts(z, size.min(512)).iter().all(|&b| b == 0));
                                z
                            } else {
                                a.alloc(l)
                            };
                            assert!(!p.is_null() && (p as usize).is_multiple_of(align));
                            std::ptr::write_bytes(p, tag, size.min(512));
                            live.push((p, l, tag));
                            if live.len() > 16 {
                                let idx = (x as usize) % live.len();
                                let (op, ol, otag) = live.swap_remove(idx);
                                assert!(std::slice::from_raw_parts(op, ol.size().min(512)).iter().all(|&b| b == otag));
                                if step.is_multiple_of(2) {
                                    let ns = ((ol.size() * 3) / 2).clamp(16, 2 << 20);
                                    let np = a.realloc(op, ol, ns);
                                    let check = ol.size().min(ns).min(512);
                                    assert!(std::slice::from_raw_parts(np, check).iter().all(|&b| b == otag));
                                    a.dealloc(np, Layout::from_size_align(ns, ol.align()).unwrap());
                                } else {
                                    a.dealloc(op, ol);
                                }
                            }
                        }
                    }
                    for (p, l, tag) in live {
                        unsafe {
                            assert!(std::slice::from_raw_parts(p, l.size().min(512)).iter().all(|&b| b == tag));
                            a.dealloc(p, l);
                        }
                    }
                });
            }
        });
    }

    #[test]
    fn tier2_slab_overflow_and_alloc_zeroed_reuse() {
        let a = FastAlloc;
        // Allocate enough 64 KiB + 512 KiB blocks on a dedicated thread to span multiple 2-8 MiB slabs,
        // exercise remainder splitting, overflow `POOL` into `T2_OVERFLOW`, and verify `alloc_zeroed`
        // returns all-zero pages on both fresh slabs and dirty recycled blocks.
        std::thread::spawn(move || {
            let l64 = Layout::from_size_align(65_536, 16).unwrap();
            let l512 = Layout::from_size_align(524_288, 16).unwrap();
            let mut ptrs64 = Vec::with_capacity(96);
            let mut ptrs512 = Vec::with_capacity(24);
            unsafe {
                for i in 0..96u8 {
                    let p = a.alloc_zeroed(l64);
                    assert!(!p.is_null() && (p as usize).is_multiple_of(MIN_POOL_SIZE));
                    assert!(std::slice::from_raw_parts(p, 4096).iter().all(|&b| b == 0));
                    std::ptr::write_bytes(p, i.wrapping_add(1), 65_536);
                    ptrs64.push(p);
                }
                for i in 0..24u8 {
                    let p = a.alloc_zeroed(l512);
                    assert!(!p.is_null() && (p as usize).is_multiple_of(MIN_POOL_SIZE));
                    assert!(std::slice::from_raw_parts(p, 4096).iter().all(|&b| b == 0));
                    std::ptr::write_bytes(p, i.wrapping_add(0x40), 524_288);
                    ptrs512.push(p);
                }
                for p in ptrs64.drain(..) {
                    a.dealloc(p, l64);
                }
                for p in ptrs512.drain(..) {
                    a.dealloc(p, l512);
                }
                for _ in 0..96 {
                    let p = a.alloc_zeroed(l64);
                    assert!(!p.is_null());
                    assert!(std::slice::from_raw_parts(p, 65_536).iter().all(|&b| b == 0));
                    a.dealloc(p, l64);
                }
                for _ in 0..24 {
                    let p = a.alloc_zeroed(l512);
                    assert!(!p.is_null());
                    assert!(std::slice::from_raw_parts(p, 524_288).iter().all(|&b| b == 0));
                    a.dealloc(p, l512);
                }
            }
        })
        .join()
        .unwrap();
        purge_caches();
        // Subsequent allocations after `purge_caches()` must allocate cleanly and return zeroed pages.
        let a2 = FastAlloc;
        let l64 = Layout::from_size_align(65_536, 16).unwrap();
        unsafe {
            let p = a2.alloc_zeroed(l64);
            assert!(!p.is_null() && (p as usize).is_multiple_of(MIN_POOL_SIZE));
            assert!(std::slice::from_raw_parts(p, 65_536).iter().all(|&b| b == 0));
            a2.dealloc(p, l64);
        }
        purge_caches();
        assert_eq!(T2_OVERFLOW_BYTES.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn t2_budget_scales_with_ram_and_rss_env() {
        assert_eq!(t2_budget_for(8u64 << 30, false), (T2_POOL_TIGHT_BYTES, T2_OVERFLOW_TIGHT_BYTES));
        assert_eq!(t2_budget_for(16u64 << 30, false), (T2_POOL_TIGHT_BYTES, T2_OVERFLOW_TIGHT_BYTES));
        assert_eq!(t2_budget_for(48u64 << 30, true), (T2_POOL_TIGHT_BYTES, T2_OVERFLOW_TIGHT_BYTES));
        assert_eq!(t2_budget_for(32u64 << 30, false), (T2_POOL_WIDE_BYTES, T2_OVERFLOW_WIDE_BYTES));
        assert_eq!(t2_budget_for(48u64 << 30, false), (T2_POOL_WIDE_BYTES, T2_OVERFLOW_WIDE_BYTES));
        assert_eq!(t2_budget_for(0, false), (T2_POOL_WIDE_BYTES, T2_OVERFLOW_WIDE_BYTES));
    }
}
