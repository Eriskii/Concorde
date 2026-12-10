//! Memory accounting (`CONCORDE_MEM=1`, written into the `CONCORDE_TRACE` file; `docs/SPEED.md`, "Memory"):
//!
//! - [`Counting`], the process allocator (binaries opt in with `#[global_allocator]`): large blocks from
//!   `crate::big` (they grow in place and are reused within the build), the rest from the system allocator. With
//!   accounting on it counts, per thread, what is allocated (calls, bytes, and the bytes `realloc` had to move),
//!   and records every allocation, growth and free of at least `CONCORDE_MEM_BIG` bytes (default 1 MiB) with the
//!   thread's innermost span and its return addresses (frame pointers). Off, an allocation costs one relaxed load
//!   more.
//! - [`note_map`]: the same record for memory that does not come from `malloc` (`PageBuf` mappings, Metal buffers).
//! - [`vm_resident`]: the process's resident memory by VM tag (malloc's tiny, small, medium and large regions,
//!   `PageBuf` mappings, Metal's IOAccelerator memory (tag 100, shared with the GPU driver), stacks), which the trace sampler records every few ms.
//! - [`footprint`]: the physical footprint (what `time -l` calls the peak memory footprint, now).

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::Mutex;
use std::sync::atomic::{AtomicI64, AtomicU8, AtomicUsize, Ordering};

/// 0 unknown, 1 off, 2 on.
static STATE: AtomicU8 = AtomicU8::new(0);
static BIG: AtomicUsize = AtomicUsize::new(1 << 20);
/// Bytes allocated and not freed, in stripes (one per thread, round robin) so that threads do not contend on one
/// cache line; the sampler sums them.
static LIVE: [Stripe; STRIPES] = [const { Stripe(AtomicI64::new(0)) }; STRIPES];
static NEXT_STRIPE: AtomicUsize = AtomicUsize::new(0);
const STRIPES: usize = 32;

#[repr(align(128))]
struct Stripe(AtomicI64);

/// The VM tag of `PageBuf` mappings (`VM_MEMORY_APPLICATION_SPECIFIC_1`), so that [`vm_resident`] tells them apart.
pub const PAGEBUF_TAG: i32 = 240;

/// What a [`Big`] record is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BigKind {
    Alloc,
    /// `realloc` to a larger size (`old` is the previous size); `moved` says whether it copied.
    Grow {
        moved: bool,
    },
    Free,
    /// An anonymous mapping (`PageBuf`).
    Map,
    /// A Metal buffer the driver allocated (`newBufferWithLength`) or that copies its bytes (`newBufferWithBytes`).
    Metal,
}

impl BigKind {
    pub fn name(self) -> &'static str {
        match self {
            BigKind::Alloc => "alloc",
            BigKind::Grow { moved: true } => "grow-move",
            BigKind::Grow { moved: false } => "grow",
            BigKind::Free => "free",
            BigKind::Map => "map",
            BigKind::Metal => "metal",
        }
    }
}

/// One large allocation event.
pub struct Big {
    pub t_ns: u64,
    pub tid: u32,
    pub kind: BigKind,
    pub bytes: usize,
    pub old: usize,
    pub span: String,
    /// Return addresses, innermost first (0 ends the list).
    pub frames: [usize; FRAMES],
}

pub const FRAMES: usize = 20;

static BIGS: Mutex<Vec<Big>> = Mutex::new(Vec::new());

thread_local! {
    /// Allocation calls, bytes allocated (realloc: the new size), bytes moved by realloc.
    static COUNTS: [Cell<u64>; 3] = const { [Cell::new(0), Cell::new(0), Cell::new(0)] };
    /// Set while this thread records a `Big` (whose own allocations are only counted).
    static BUSY: Cell<bool> = const { Cell::new(false) };
    /// This thread's stripe of `LIVE`, plus one (0: not assigned yet).
    static STRIPE: Cell<usize> = const { Cell::new(0) };
}

/// Whether memory accounting is on (`CONCORDE_MEM` set, and tracing on). Safe before `main` and inside the allocator.
#[inline]
pub fn enabled() -> bool {
    match STATE.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => init(),
    }
}

#[cold]
fn init() -> bool {
    // `getenv` does not allocate.
    let v = unsafe { libc::getenv(c"CONCORDE_MEM".as_ptr()) };
    let on = !v.is_null() && unsafe { !libc::getenv(c"CONCORDE_TRACE".as_ptr()).is_null() };
    if on {
        let b = unsafe { libc::getenv(c"CONCORDE_MEM_BIG".as_ptr()) };
        if !b.is_null()
            && let Ok(s) = unsafe { std::ffi::CStr::from_ptr(b) }.to_str()
            && let Ok(n) = s.parse::<usize>()
        {
            BIG.store(n.max(4096), Ordering::Relaxed);
        }
    }
    STATE.store(if on { 2 } else { 1 }, Ordering::Release);
    on
}

/// The calling thread's allocation counters so far: `(calls, bytes, bytes moved by realloc)`.
pub fn thread_counts() -> (u64, u64, u64) {
    COUNTS.try_with(|c| (c[0].get(), c[1].get(), c[2].get())).unwrap_or((0, 0, 0))
}

/// Bytes allocated through [`Counting`] and not freed.
pub fn live() -> i64 {
    LIVE.iter().map(|s| s.0.load(Ordering::Relaxed)).sum()
}

/// Takes the recorded large allocations.
pub fn take_bigs() -> Vec<Big> {
    std::mem::take(&mut *BIGS.lock().unwrap_or_else(|e| e.into_inner()))
}

#[inline]
fn count(bytes: usize, moved: usize) {
    let _ = COUNTS.try_with(|c| {
        c[0].set(c[0].get() + 1);
        c[1].set(c[1].get() + bytes as u64);
        c[2].set(c[2].get() + moved as u64);
    });
}

fn add_live(delta: i64) {
    let i = STRIPE
        .try_with(|s| {
            if s.get() == 0 {
                s.set(NEXT_STRIPE.fetch_add(1, Ordering::Relaxed) % STRIPES + 1);
            }
            s.get() - 1
        })
        .unwrap_or(0);
    LIVE[i].0.fetch_add(delta, Ordering::Relaxed);
}

/// Records a large event (unless this thread is already recording one).
#[inline(never)]
fn record(kind: BigKind, bytes: usize, old: usize) {
    if BUSY.try_with(|b| b.replace(true)).unwrap_or(true) {
        return;
    }
    let mut frames = [0usize; FRAMES];
    walk_frames(&mut frames);
    let big = Big {
        t_ns: crate::trace::now(),
        tid: crate::trace::thread_id_quiet(),
        kind,
        bytes,
        old,
        span: crate::trace::current_quiet(),
        frames,
    };
    BIGS.lock().unwrap_or_else(|e| e.into_inner()).push(big);
    let _ = BUSY.try_with(|b| b.set(false));
}

/// Return addresses from the frame-pointer chain (always kept on Apple arm64), innermost first, skipping this
/// module's own frames.
#[inline(always)]
fn walk_frames(out: &mut [usize; FRAMES]) {
    #[cfg(target_arch = "aarch64")]
    {
        let mut fp: usize;
        // SAFETY: reads the frame-pointer register.
        unsafe { std::arch::asm!("mov {}, x29", out(reg) fp) };
        let mut i = 0;
        let mut depth = 0;
        while i < FRAMES && depth < FRAMES + 4 && fp != 0 && fp & 7 == 0 {
            // SAFETY: each frame record is [previous fp, return address], kept by every function on this target.
            let (next, ret) = unsafe { (*(fp as *const usize), *((fp + 8) as *const usize)) };
            // The first frames are `record`'s caller chain inside this module and the allocator shim.
            if depth >= 2 {
                out[i] = ret;
                i += 1;
            }
            depth += 1;
            if next <= fp || next - fp > 1 << 26 {
                break;
            }
            fp = next;
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    let _ = out;
}

/// Records memory that does not come from the allocator (a mapping, a Metal buffer) when accounting is on.
pub fn note_map(kind: BigKind, bytes: usize) {
    if enabled() && bytes >= BIG.load(Ordering::Relaxed) {
        record(kind, bytes, 0);
    }
}

/// The process allocator: large blocks (at least `big::MIN` bytes) from `crate::big`, everything else from the
/// system allocator, all of it counted when accounting is on (see the module docs).
pub struct Counting;

unsafe impl GlobalAlloc for Counting {
    #[inline]
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        crate::big::note_installed();
        let mut p = std::ptr::null_mut();
        if crate::big::wants(l.size(), l.align()) {
            p = crate::big::alloc(l.size(), false);
        }
        if p.is_null() {
            p = unsafe { System.alloc(l) };
        }
        if enabled() {
            on_alloc(l.size());
        }
        p
    }

    #[inline]
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        crate::big::note_installed();
        let mut p = std::ptr::null_mut();
        if crate::big::wants(l.size(), l.align()) {
            p = crate::big::alloc(l.size(), true);
        }
        if p.is_null() {
            p = unsafe { System.alloc_zeroed(l) };
        }
        if enabled() {
            on_alloc(l.size());
        }
        p
    }

    #[inline]
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        if enabled() {
            on_free(l.size());
        }
        if !(crate::big::wants(l.size(), l.align()) && crate::big::free(p, l.size())) {
            unsafe { System.dealloc(p, l) }
        }
    }

    #[inline]
    unsafe fn realloc(&self, p: *mut u8, l: Layout, new: usize) -> *mut u8 {
        let q = unsafe { realloc_routed(p, l, new) };
        if enabled() {
            on_realloc(l.size(), new, q != p);
        }
        q
    }
}

/// `realloc` across the two allocators: a large block stays one (in place if it can), a block that becomes large
/// or small moves to the allocator of its new size, and a large-sized block the system allocator made stays there.
unsafe fn realloc_routed(p: *mut u8, l: Layout, new: usize) -> *mut u8 {
    use crate::big::{self, Realloc};
    let (old, align) = (l.size(), l.align());
    match (big::wants(old, align), big::wants(new, align)) {
        (true, true) => match unsafe { big::realloc(p, old, new) } {
            Realloc::Done(q) => q,
            Realloc::NotOurs => unsafe { System.realloc(p, l, new) },
        },
        (true, false) => {
            // Shrinking below `big::MIN`: into the system allocator, so that the free finds it there.
            let q = unsafe { System.alloc(Layout::from_size_align_unchecked(new, align)) };
            if !q.is_null() {
                // SAFETY: `new < old` bytes of two distinct blocks.
                unsafe { std::ptr::copy_nonoverlapping(p, q, new) };
                if !big::free(p, old) {
                    unsafe { System.dealloc(p, l) };
                }
            }
            q
        }
        (false, true) => {
            let q = big::alloc(new, false);
            if q.is_null() {
                return unsafe { System.realloc(p, l, new) };
            }
            // SAFETY: `old < new` bytes of two distinct blocks.
            unsafe { std::ptr::copy_nonoverlapping(p, q, old) };
            unsafe { System.dealloc(p, l) };
            q
        }
        (false, false) => unsafe { System.realloc(p, l, new) },
    }
}

#[cold]
fn on_alloc(bytes: usize) {
    count(bytes, 0);
    add_live(bytes as i64);
    if bytes >= BIG.load(Ordering::Relaxed) {
        record(BigKind::Alloc, bytes, 0);
    }
}

#[cold]
fn on_free(bytes: usize) {
    add_live(-(bytes as i64));
    if bytes >= BIG.load(Ordering::Relaxed) {
        record(BigKind::Free, bytes, 0);
    }
}

#[cold]
fn on_realloc(old: usize, new: usize, moved: bool) {
    count(new, if moved { old.min(new) } else { 0 });
    add_live(new as i64 - old as i64);
    if new > old && new >= BIG.load(Ordering::Relaxed) {
        record(BigKind::Grow { moved }, new, old);
    }
}

/// `VM_REGION_EXTENDED_INFO` (`mach/vm_region.h`).
#[repr(C)]
#[derive(Default)]
struct RegionInfo {
    protection: i32,
    user_tag: u32,
    pages_resident: u32,
    pages_shared_now_private: u32,
    pages_swapped_out: u32,
    pages_dirtied: u32,
    ref_count: u32,
    shadow_depth: u16,
    external_pager: u8,
    share_mode: u8,
    pages_reusable: u32,
}

const VM_REGION_EXTENDED_INFO: i32 = 13;
/// `share_mode` values for memory shared with other tasks (`SM_SHARED`, `SM_TRUESHARED`, `SM_SHARED_ALIASED`).
const SM_SHARED: [u8; 3] = [4, 5, 7];

unsafe extern "C" {
    fn mach_vm_region(
        task: libc::mach_port_t,
        address: *mut u64,
        size: *mut u64,
        flavor: i32,
        info: *mut i32,
        count: *mut u32,
        object_name: *mut libc::mach_port_t,
    ) -> libc::kern_return_t;
}

/// The process's resident memory by VM tag, in bytes, as `(tag, resident bytes)` sorted by tag (tag 0 is untagged
/// anonymous memory; see `mach/vm_statistics.h`: 2 malloc small, 3 large, 7 tiny, 11 nano, 12 medium, 30 stack,
/// 100 IOAccelerator (Metal), 240 `PageBuf`, 241 `crate::big` blocks), plus 1000 for memory shared with other tasks. Walks every region: about a
/// millisecond.
pub fn vm_resident() -> Vec<(u32, u64)> {
    let page = crate::page_size() as u64;
    let mut by_tag: Vec<(u32, u64)> = Vec::new();
    let mut addr: u64 = 0;
    // SAFETY: plain Mach calls on our own task.
    #[allow(deprecated)]
    let task = unsafe { libc::mach_task_self() };
    for _ in 0..1 << 20 {
        let mut size: u64 = 0;
        let mut info = RegionInfo::default();
        let mut count = (std::mem::size_of::<RegionInfo>() / 4) as u32;
        let mut obj: libc::mach_port_t = 0;
        let r = unsafe {
            mach_vm_region(
                task,
                &mut addr,
                &mut size,
                VM_REGION_EXTENDED_INFO,
                (&raw mut info).cast(),
                &mut count,
                &mut obj,
            )
        };
        if r != 0 {
            break;
        }
        if info.pages_resident > 0 {
            let bytes = info.pages_resident as u64 * page;
            let tag = info.user_tag + if SM_SHARED.contains(&info.share_mode) { 1000 } else { 0 };
            match by_tag.iter_mut().find(|e| e.0 == tag) {
                Some(e) => e.1 += bytes,
                None => by_tag.push((tag, bytes)),
            }
        }
        addr += size;
    }
    by_tag.sort_unstable();
    by_tag
}

/// The process's physical footprint now, and its lifetime maximum (bytes).
pub fn footprint() -> (u64, u64) {
    // SAFETY: `proc_pid_rusage` fills the struct it is given.
    unsafe {
        let mut r: libc::rusage_info_v4 = std::mem::zeroed();
        let p = (&raw mut r).cast::<libc::rusage_info_t>();
        if libc::proc_pid_rusage(libc::getpid(), libc::RUSAGE_INFO_V4, p) != 0 {
            return (0, 0);
        }
        (r.ri_phys_footprint, r.ri_lifetime_max_phys_footprint)
    }
}
