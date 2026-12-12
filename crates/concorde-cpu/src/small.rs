//! Small blocks of the process allocator (`crate::mem::Counting`): allocations of at most [`MAX`] bytes (alignment at
//! most 16) come from per-thread free lists by size class, refilled from 8 MiB chunks of fresh memory carved by a
//! per-thread bump pointer. Freeing pushes the block onto the freeing thread's list of its class (the class follows
//! from the size, which Rust passes to `dealloc`, so blocks need no header).
//!
//! Why: a std build makes about 16M allocations, 9.4M of them in the type checker's workers (one per 68 ns of their
//! CPU time) and 4.6M in the lowering shards. The system allocator costs about 17 ns per allocation and free on one
//! thread and 28 ns on 16; this costs 3-5 ns (a thread-local load and a pointer swap), and reuses the memory the
//! thread freed last, which is in its cache and needs no page faults.
//!
//! Memory is never returned (the process is short-lived). A thread that ends hands its lists to a depot, from which
//! a thread whose list of a class runs empty takes a whole list before carving fresh memory. Blocks freed after their
//! thread's hand-over stay on its (now orphaned) lists: lost, never reused, never corrupted. `CONCORDE_SMALL_ALLOC=0`
//! sends everything to the system allocator; the choice is made at the first allocation and never changes (a block
//! must be freed by the allocator that made it).

use std::cell::Cell;
use std::sync::atomic::{AtomicU8, AtomicU64, AtomicUsize, Ordering};

/// Allocations of at most this many bytes are small blocks.
pub const MAX: usize = 32 << 10;
/// Size classes: 16-byte steps up to 128, then four per power of two up to `MAX`.
const CLASSES: usize = 40;
/// Fresh memory comes in chunks of this size, one mapping each (so that threads fault them in in parallel). Untouched
/// pages cost nothing, but every mapping costs 8-20 us when the process is torn down (`docs/SPEED.md`): 1 MiB chunks
/// were about 650 mappings per std build.
const CHUNK: usize = 8 << 20;
/// The VM tag of the chunks (`VM_MEMORY_APPLICATION_SPECIFIC_3`).
pub const TAG: i32 = 242;

/// The class of a block of `size` bytes (`1..=MAX`).
#[inline(always)]
fn class(size: usize) -> usize {
    if size <= 128 {
        size.div_ceil(16) - 1
    } else {
        let s = size - 1;
        let b = (usize::BITS - 1 - s.leading_zeros()) as usize;
        8 + (b - 7) * 4 + ((s >> (b - 2)) & 3)
    }
}

/// The size of the blocks of class `c` (a multiple of 16, so that every block is 16-byte aligned).
#[inline(always)]
fn class_size(c: usize) -> usize {
    if c < 8 {
        (c + 1) * 16
    } else {
        let (b, q) = ((c - 8) / 4 + 7, (c - 8) % 4);
        (1 << b) + (q + 1) * (1 << (b - 2))
    }
}

/// A thread's free lists (heads, linked through the first word of each free block) and its bump range.
struct Local {
    free: [Cell<usize>; CLASSES],
    bump: Cell<usize>,
    end: Cell<usize>,
    /// Whether the thread's exit hook is registered (on its first refill).
    hooked: Cell<bool>,
    /// The current chunk's slot in `CHUNKS` (`usize::MAX`: not recorded).
    slot: Cell<usize>,
}

thread_local! {
    /// No destructor, so access is a plain thread-local load.
    static LOCAL: Local = const {
        Local {
            free: [const { Cell::new(0) }; CLASSES],
            bump: Cell::new(0),
            end: Cell::new(0),
            hooked: Cell::new(false),
            slot: Cell::new(usize::MAX),
        }
    };
    /// Dropped when the thread ends: hands `LOCAL`'s lists to the depot.
    static HOOK: Hook = const { Hook };
}

struct Hook;

impl Drop for Hook {
    fn drop(&mut self) {
        let _ = LOCAL.try_with(|l| {
            let mut d = depot();
            for (c, head) in l.free.iter().enumerate() {
                let h = head.replace(0);
                if h != 0 && d.n[c] < DEPOT {
                    let n = d.n[c];
                    d.lists[c][n] = h;
                    d.n[c] += 1;
                    WAITING[c].store(d.n[c], Ordering::Relaxed);
                }
            }
            drop(d);
            // The untouched rest of the thread's chunk goes back: most threads touch a fraction of their 8 MiB, and
            // the kernel's teardown at exit walks the whole range of every mapping with touched pages (`docs/SPEED.md`,
            // "Exit"). Nothing below the bump pointer's page is touched.
            let page = crate::page_size();
            let (lo, hi) = (l.bump.get().div_ceil(page) * page, l.end.get());
            l.bump.set(0);
            l.end.set(0);
            if hi > lo && trim_on() {
                // The record shrinks first: once the tail is unmapped, another mapping may take its addresses.
                if let Some(c) = CHUNKS.get(l.slot.get()) {
                    c.1.store(lo, Ordering::Release);
                }
                // SAFETY: the end of this thread's chunk, never handed out (the bump pointer had not reached it).
                unsafe { libc::munmap(lo as *mut libc::c_void, hi - lo) };
            }
        });
    }
}

/// Every chunk mapped, as (start, end), for `crate::exit`; the end moves down when a thread that ends gives back its
/// chunk's untouched rest. At most `MAX_CHUNKS` are recorded (64 GiB); the rest are left to the teardown.
const MAX_CHUNKS: usize = 8192;
static CHUNKS: [(AtomicUsize, AtomicUsize); MAX_CHUNKS] =
    [const { (AtomicUsize::new(0), AtomicUsize::new(0)) }; MAX_CHUNKS];
static N_CHUNKS: AtomicUsize = AtomicUsize::new(0);

/// Calls `f(start, len)` for every recorded chunk: only for `crate::exit`, with every other thread suspended.
pub(crate) fn each_chunk(f: &mut dyn FnMut(usize, usize)) {
    for c in &CHUNKS[..N_CHUNKS.load(Ordering::Acquire).min(MAX_CHUNKS)] {
        let (a, e) = (c.0.load(Ordering::Acquire), c.1.load(Ordering::Acquire));
        if a != 0 && e > a {
            f(a, e - a);
        }
    }
}

/// Whole free lists of ended threads, per class.
const DEPOT: usize = 64;

/// How many lists of each class the depot holds, readable without its lock (refills look before they lock).
static WAITING: [AtomicUsize; CLASSES] = [const { AtomicUsize::new(0) }; CLASSES];

struct Depot {
    lists: [[usize; DEPOT]; CLASSES],
    n: [usize; CLASSES],
}

static DEPOT_LISTS: crate::lock::RawLock<Depot> =
    crate::lock::RawLock::new(Depot { lists: [[0; DEPOT]; CLASSES], n: [0; CLASSES] });

fn depot() -> crate::lock::RawGuard<'static, Depot> {
    DEPOT_LISTS.lock()
}

/// 0 unknown, 1 off, 2 on.
static MODE: AtomicU8 = AtomicU8::new(0);

/// Counters for the trace: chunks mapped, lists taken from the depot.
pub static STATS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
pub const STAT_NAMES: [&str; 2] = ["chunks", "depot-lists"];

/// Whether a thread that ends unmaps the rest of its chunk (`CONCORDE_SMALL_TRIM` is not `0`; for measurements).
fn trim_on() -> bool {
    static TRIM: AtomicU8 = AtomicU8::new(0);
    match TRIM.load(Ordering::Relaxed) {
        0 => {
            // `getenv` does not allocate.
            let v = unsafe { libc::getenv(c"CONCORDE_SMALL_TRIM".as_ptr()) };
            let off = !v.is_null() && unsafe { std::ffi::CStr::from_ptr(v) }.to_bytes() == b"0";
            TRIM.store(if off { 1 } else { 2 }, Ordering::Relaxed);
            !off
        }
        t => t == 2,
    }
}

/// Whether the layer is on (`CONCORDE_SMALL_ALLOC` is not `0`).
#[inline(always)]
fn on() -> bool {
    match MODE.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => init(),
    }
}

#[cold]
fn init() -> bool {
    // `getenv` does not allocate; every thread that races here computes the same answer.
    let v = unsafe { libc::getenv(c"CONCORDE_SMALL_ALLOC".as_ptr()) };
    let off = !v.is_null() && unsafe { std::ffi::CStr::from_ptr(v) }.to_bytes() == b"0";
    MODE.store(if off { 1 } else { 2 }, Ordering::Relaxed);
    !off
}

/// Whether an allocation of this layout is a small block.
#[inline(always)]
pub fn wants(size: usize, align: usize) -> bool {
    size <= MAX && align <= 16 && on()
}

/// A block of at least `size` bytes (`1..=MAX`), or null when no memory could be mapped.
#[inline]
pub fn alloc(size: usize) -> *mut u8 {
    let c = class(size);
    LOCAL
        .try_with(|l| {
            let h = l.free[c].get();
            if h != 0 {
                // SAFETY: `h` is a free block of class `c`; its first word links to the next one.
                l.free[c].set(unsafe { *(h as *const usize) });
                return h as *mut u8;
            }
            refill(l, c)
        })
        .unwrap_or(std::ptr::null_mut())
}

/// The slow path: a list from the depot, or a block carved from the bump range (a fresh chunk if it ran out).
#[cold]
fn refill(l: &Local, c: usize) -> *mut u8 {
    if !l.hooked.replace(true) {
        let _ = HOOK.try_with(|_| ());
    }
    if WAITING[c].load(Ordering::Relaxed) > 0 {
        let mut d = depot();
        if d.n[c] > 0 {
            d.n[c] -= 1;
            let n = d.n[c];
            WAITING[c].store(n, Ordering::Relaxed);
            let h = d.lists[c][n];
            drop(d);
            STATS[1].fetch_add(1, Ordering::Relaxed);
            // SAFETY: as in `alloc`.
            l.free[c].set(unsafe { *(h as *const usize) });
            return h as *mut u8;
        }
    }
    let size = class_size(c);
    let mut b = l.bump.get();
    if b + size > l.end.get() {
        let flags = libc::MAP_PRIVATE | libc::MAP_ANON;
        // SAFETY: a fresh anonymous mapping.
        let p =
            unsafe { libc::mmap(std::ptr::null_mut(), CHUNK, libc::PROT_READ | libc::PROT_WRITE, flags, TAG << 24, 0) };
        if p == libc::MAP_FAILED {
            return std::ptr::null_mut();
        }
        STATS[0].fetch_add(1, Ordering::Relaxed);
        b = p as usize;
        l.end.set(b + CHUNK);
        let i = N_CHUNKS.fetch_add(1, Ordering::Relaxed);
        l.slot.set(i);
        if let Some(c) = CHUNKS.get(i) {
            c.0.store(b, Ordering::Relaxed);
            c.1.store(b + CHUNK, Ordering::Release);
        }
    }
    l.bump.set(b + size);
    b as *mut u8
}

/// Frees the small block `p` of `size` bytes.
///
/// # Safety
/// `p` came from [`alloc`] with a size of the same class (or was resized within it), and is not used any more.
#[inline]
pub unsafe fn free(p: *mut u8, size: usize) {
    let c = class(size);
    let pushed = LOCAL.try_with(|l| {
        // SAFETY: the block is ours to reuse; its first word becomes the link.
        unsafe { *(p as *mut usize) = l.free[c].get() };
        l.free[c].set(p as usize);
    });
    if pushed.is_err() {
        // The thread's storage is gone (very late in its exit): the block is lost, not reused.
    }
}

/// Whether a block of `old` bytes can hold `new` bytes where it is (both small, same class).
#[inline(always)]
pub fn same_class(old: usize, new: usize) -> bool {
    class(old) == class(new)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classes_cover_every_size_tightly() {
        for s in 1..=MAX {
            let c = class(s);
            assert!(c < CLASSES, "{s}");
            assert!(class_size(c) >= s, "{s}");
            assert_eq!(class_size(c) % 16, 0, "{s}");
            if c > 0 {
                assert!(class_size(c - 1) < s, "{s}");
            }
        }
    }

    #[test]
    fn blocks_are_reused_and_disjoint() {
        let a = alloc(40);
        let b = alloc(40);
        assert_ne!(a, b);
        assert_eq!(a as usize % 16, 0);
        unsafe { std::ptr::write_bytes(a, 1, 40) };
        unsafe { std::ptr::write_bytes(b, 2, 40) };
        unsafe { free(a, 40) };
        // Same class, last freed first.
        let c = alloc(33);
        assert_eq!(a, c);
        assert_eq!(unsafe { *b.add(39) }, 2);
        unsafe { free(b, 40) };
        unsafe { free(c, 33) };
    }

    /// A thread that ends unmaps the untouched rest of its chunk; what it handed out stays readable.
    #[test]
    fn a_thread_gives_back_the_rest_of_its_chunk() {
        let (p, end) = std::thread::spawn(|| {
            let p = alloc(48);
            unsafe { std::ptr::write_bytes(p, 6, 48) };
            (p as usize, LOCAL.with(|l| l.end.get()))
        })
        .join()
        .unwrap();
        assert_eq!(unsafe { *((p + 47) as *const u8) }, 6);
        // The last page of the chunk is no longer mapped (`msync` fails with ENOMEM; macOS's `mincore` does not
        // tell), the first still is.
        let page = crate::page_size();
        let mapped =
            |a: usize| unsafe { libc::msync((a & !(page - 1)) as *mut libc::c_void, page, libc::MS_ASYNC) == 0 };
        assert!(!mapped(end - page));
        assert!(mapped(p));
    }

    #[test]
    fn a_thread_hands_its_lists_over_when_it_ends() {
        let size = 3000;
        let freed = std::thread::spawn(move || {
            let p = alloc(size);
            unsafe { free(p, size) };
            p as usize
        })
        .join()
        .unwrap();
        let got = std::thread::spawn(move || alloc(size) as usize).join().unwrap();
        assert_eq!(got, freed);
    }
}
