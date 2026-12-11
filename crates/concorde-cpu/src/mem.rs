//! Memory accounting (`CONCORDE_MEM=1`, written into the `CONCORDE_TRACE` file; `docs/SPEED.md`, "Memory"):
//!
//! - [`Counting`], the process allocator (binaries opt in with `#[global_allocator]`): small blocks from
//!   `crate::small` (per-thread free lists), large blocks from `crate::big` (they grow in place and are reused within
//!   the build), the rest from the system allocator. With
//!   accounting on it counts, per thread, what is allocated (calls, bytes, and the bytes `realloc` had to move),
//!   and records every allocation, growth and free of at least `CONCORDE_MEM_BIG` bytes (default 1 MiB) with the
//!   thread's innermost span and its return addresses (frame pointers). Off, an allocation costs one relaxed load
//!   more.
//! - [`note_map`]: the same record for memory that does not come from `malloc` (`PageBuf` mappings, Metal buffers).
//! - [`vm_resident`]: the process's resident memory by VM tag (malloc's tiny, small, medium and large regions,
//!   `PageBuf` mappings, Metal's IOAccelerator memory (tag 100, shared with the GPU driver), stacks), which the trace
//!   records at the end (and every 16 ms with `CONCORDE_MEM=vm`).
//! - `CONCORDE_ALLOC_POISON=1` (or `2`): fresh and freed blocks hold a pattern instead of old contents (see `init`).
//! - [`footprint`]: the physical footprint (what `time -l` calls the peak memory footprint, now).

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::Mutex;
use std::sync::atomic::{AtomicI64, AtomicU8, AtomicUsize, Ordering};

/// 0 unknown; otherwise `READY` plus the hooks that are on (`ACCOUNT`, `POISON`, `POISON_BIG`).
static STATE: AtomicU8 = AtomicU8::new(0);
const READY: u8 = 1;
const ACCOUNT: u8 = 2;
const POISON: u8 = 4;
const POISON_BIG: u8 = 8;
/// What poisoned memory holds: never-written bytes of a fresh allocation, and the bytes of a freed block. As
/// pointers both are far outside the address space, so code that follows one faults at a recognizable address.
pub const POISON_FRESH: u8 = 0xA5;
pub const POISON_FREED: u8 = 0x5A;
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
    /// The block's address (0 for mappings and Metal buffers), and for a growth that moved, the old one (so a trace
    /// reader can tell which blocks are still live at the end).
    pub addr: usize,
    pub old_addr: usize,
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
    hooks() & ACCOUNT != 0
}

/// The allocator's hooks: `READY` alone when none is on (the common case, one relaxed load).
#[inline(always)]
fn hooks() -> u8 {
    match STATE.load(Ordering::Relaxed) {
        0 => init(),
        s => s,
    }
}

#[cold]
fn init() -> u8 {
    // `getenv` does not allocate.
    let v = unsafe { libc::getenv(c"CONCORDE_MEM".as_ptr()) };
    let on = !v.is_null() && unsafe { !libc::getenv(c"CONCORDE_TRACE".as_ptr()).is_null() };
    // `CONCORDE_ALLOC_POISON=1`: fresh small and medium allocations hold `POISON_FRESH` instead of what was there,
    // freed ones `POISON_FREED` (a debugging aid for code that reads memory it never wrote, or after freeing it);
    // `=2` also large blocks (fresh ones are fresh mappings, reused ones hold their last owner's bytes).
    let p = unsafe { libc::getenv(c"CONCORDE_ALLOC_POISON".as_ptr()) };
    let poison = if p.is_null() {
        0
    } else {
        match unsafe { std::ffi::CStr::from_ptr(p) }.to_bytes() {
            b"" | b"0" => 0,
            b"2" => POISON | POISON_BIG,
            _ => POISON,
        }
    };
    if on {
        let b = unsafe { libc::getenv(c"CONCORDE_MEM_BIG".as_ptr()) };
        if !b.is_null()
            && let Ok(s) = unsafe { std::ffi::CStr::from_ptr(b) }.to_str()
            && let Ok(n) = s.parse::<usize>()
        {
            BIG.store(n.max(4096), Ordering::Relaxed);
        }
    }
    let s = READY | if on { ACCOUNT } else { 0 } | poison;
    STATE.store(s, Ordering::Release);
    s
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
fn record(kind: BigKind, bytes: usize, old: usize, addr: usize, old_addr: usize) {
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
        addr,
        old_addr,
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
        record(kind, bytes, 0, 0, 0);
    }
}

/// The process allocator: small blocks (at most `small::MAX` bytes) from `crate::small`, large ones (at least
/// `big::MIN`) from `crate::big`, the rest from the system allocator, all of it counted when accounting is on (see
/// the module docs).
pub struct Counting;

/// Which allocator serves a layout. Small blocks are routed by size alone (they have no header and no table), so a
/// block is always freed by the allocator that made it.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Route {
    Small,
    Big,
    System,
}

#[inline(always)]
fn route(size: usize, align: usize) -> Route {
    if crate::small::wants(size, align) {
        Route::Small
    } else if crate::big::wants(size, align) {
        Route::Big
    } else {
        Route::System
    }
}

#[inline(always)]
unsafe fn raw_alloc(l: Layout, zeroed: bool) -> *mut u8 {
    match route(l.size(), l.align()) {
        Route::Small => {
            // No fallback: a small-sized block from elsewhere would be freed into the free lists.
            let p = crate::small::alloc(l.size());
            if zeroed && !p.is_null() {
                // SAFETY: the block holds at least `l.size()` bytes.
                unsafe { std::ptr::write_bytes(p, 0, l.size()) };
            }
            p
        }
        Route::Big => {
            let p = crate::big::alloc(l.size(), zeroed);
            if !p.is_null() {
                return p;
            }
            // The system allocator's large-sized blocks are found by `big::free`'s table lookup failing.
            unsafe { if zeroed { System.alloc_zeroed(l) } else { System.alloc(l) } }
        }
        Route::System => unsafe { if zeroed { System.alloc_zeroed(l) } else { System.alloc(l) } },
    }
}

#[inline(always)]
unsafe fn raw_dealloc(p: *mut u8, l: Layout) {
    match route(l.size(), l.align()) {
        Route::Small => unsafe { crate::small::free(p, l.size()) },
        Route::Big => {
            if !crate::big::free(p, l.size()) {
                unsafe { System.dealloc(p, l) }
            }
        }
        Route::System => unsafe { System.dealloc(p, l) },
    }
}

unsafe impl GlobalAlloc for Counting {
    #[inline]
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        crate::big::note_installed();
        let p = unsafe { raw_alloc(l, false) };
        let h = hooks();
        if h != READY {
            on_alloc(h, p, l);
        }
        p
    }

    #[inline]
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        crate::big::note_installed();
        let p = unsafe { raw_alloc(l, true) };
        let h = hooks();
        if h & ACCOUNT != 0 {
            on_alloc(ACCOUNT, p, l);
        }
        p
    }

    #[inline]
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        let h = hooks();
        if h != READY {
            on_free(h, p, l);
        }
        unsafe { raw_dealloc(p, l) }
    }

    #[inline]
    unsafe fn realloc(&self, p: *mut u8, l: Layout, new: usize) -> *mut u8 {
        let q = unsafe { realloc_routed(p, l, new) };
        let h = hooks();
        if h != READY {
            on_realloc(h, q, p, l, new);
        }
        q
    }
}

/// `realloc` across the three allocators: a small block that stays in its class stays where it is, a large block
/// stays one (in place if it can), the system allocator resizes its own; anything else moves to the allocator of the
/// new size.
unsafe fn realloc_routed(p: *mut u8, l: Layout, new: usize) -> *mut u8 {
    let (old, align) = (l.size(), l.align());
    let (from, to) = (route(old, align), route(new, align));
    match (from, to) {
        (Route::Small, Route::Small) if crate::small::same_class(old, new) => return p,
        (Route::Big, Route::Big) => match unsafe { crate::big::realloc(p, old, new) } {
            crate::big::Realloc::Done(q) => return q,
            crate::big::Realloc::NotOurs => return unsafe { System.realloc(p, l, new) },
            crate::big::Realloc::Full => {
                // SAFETY: `new` is non-zero and the alignment is the old one's; the system allocator's large blocks
                // are freed through `big::free`'s failed lookup.
                let q = unsafe { System.alloc(Layout::from_size_align_unchecked(new, align)) };
                if !q.is_null() {
                    // SAFETY: two distinct blocks holding at least `min(old, new)` bytes.
                    unsafe { std::ptr::copy_nonoverlapping(p, q, old.min(new)) };
                    crate::big::free(p, old);
                }
                return q;
            }
        },
        (Route::System, Route::System) => return unsafe { System.realloc(p, l, new) },
        _ => {}
    }
    // SAFETY: `new` is non-zero and the alignment is the old one's.
    let q = unsafe { raw_alloc(Layout::from_size_align_unchecked(new, align), false) };
    if !q.is_null() {
        // SAFETY: two distinct blocks holding at least `min(old, new)` bytes.
        unsafe { std::ptr::copy_nonoverlapping(p, q, old.min(new)) };
        unsafe { raw_dealloc(p, l) };
    }
    q
}

/// Whether `CONCORDE_ALLOC_POISON` applies to blocks of this layout (large blocks only at level 2).
fn poisoned(h: u8, l: Layout) -> bool {
    h & POISON != 0 && (h & POISON_BIG != 0 || route(l.size(), l.align()) != Route::Big)
}

#[cold]
fn on_alloc(h: u8, p: *mut u8, l: Layout) {
    if h & POISON != 0 && !p.is_null() && poisoned(h, l) {
        // SAFETY: the block holds at least `l.size()` bytes and is the caller's alone.
        unsafe { std::ptr::write_bytes(p, POISON_FRESH, l.size()) };
    }
    if h & ACCOUNT == 0 {
        return;
    }
    let bytes = l.size();
    count(bytes, 0);
    add_live(bytes as i64);
    if bytes >= BIG.load(Ordering::Relaxed) {
        record(BigKind::Alloc, bytes, 0, p as usize, 0);
    }
}

#[cold]
fn on_free(h: u8, p: *mut u8, l: Layout) {
    if h & POISON != 0 && poisoned(h, l) {
        // SAFETY: the block is being freed; nothing may read it any more.
        unsafe { std::ptr::write_bytes(p, POISON_FREED, l.size()) };
    }
    if h & ACCOUNT == 0 {
        return;
    }
    let bytes = l.size();
    add_live(-(bytes as i64));
    if bytes >= BIG.load(Ordering::Relaxed) {
        record(BigKind::Free, bytes, 0, p as usize, 0);
    }
}

#[cold]
fn on_realloc(h: u8, q: *mut u8, p: *mut u8, l: Layout, new: usize) {
    let (old, moved) = (l.size(), q != p);
    if h & POISON != 0 && !q.is_null() && new > old {
        // SAFETY: as in `Layout::from_size_align` for the new size; `realloc` already checked it.
        let nl = unsafe { Layout::from_size_align_unchecked(new, l.align()) };
        if poisoned(h, nl) {
            // SAFETY: the bytes past the old size are the caller's and not yet written.
            unsafe { std::ptr::write_bytes(q.add(old), POISON_FRESH, new - old) };
        }
    }
    if h & ACCOUNT == 0 {
        return;
    }
    count(new, if moved { old.min(new) } else { 0 });
    add_live(new as i64 - old as i64);
    if new > old && new >= BIG.load(Ordering::Relaxed) {
        record(BigKind::Grow { moved }, new, old, q as usize, p as usize);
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
/// 100 IOAccelerator (Metal), 240 `PageBuf`, 241 `crate::big` blocks, 242 `crate::small` chunks), plus 1000 for memory shared with other tasks. Walks every region: about a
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

/// A VM region of the process (`vm_region_list`).
#[derive(Clone, Copy, Debug)]
pub struct Region {
    pub start: u64,
    pub end: u64,
    /// The VM tag (`vm_resident`).
    pub tag: u32,
    pub resident: u64,
    /// Anonymous memory private to this process (no pager behind it, not shared): what an allocator maps.
    pub private_anon: bool,
    /// `share_mode` and `external_pager` of `vm_region_extended_info`.
    pub share_mode: u8,
    pub pager: bool,
}

/// Every VM region of the process. Walks every region.
pub fn vm_region_list() -> Vec<Region> {
    let page = crate::page_size() as u64;
    let mut out = vec![];
    let mut addr = 0u64;
    #[allow(deprecated)]
    let task = unsafe { libc::mach_task_self() };
    for _ in 0..1 << 20 {
        let mut size: u64 = 0;
        let mut info = RegionInfo::default();
        let mut count = (std::mem::size_of::<RegionInfo>() / 4) as u32;
        let mut obj: libc::mach_port_t = 0;
        // SAFETY: plain Mach call on our own task.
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
        out.push(Region {
            start: addr,
            end: addr + size,
            tag: info.user_tag,
            resident: info.pages_resident as u64 * page,
            // SM_PRIVATE (2) or SM_EMPTY (3, nothing touched yet).
            private_anon: info.external_pager == 0 && matches!(info.share_mode, 2 | 3),
            share_mode: info.share_mode,
            pager: info.external_pager != 0,
        });
        addr += size;
    }
    out
}

/// How many VM map entries the process has (each costs 8-20 us at exit, `docs/SPEED.md`). Walks every region.
pub fn vm_regions() -> usize {
    let mut n = 0;
    let mut addr = 0u64;
    while let Some((_, end, _, _)) = region_at(addr) {
        n += 1;
        addr = end;
        if n > 1 << 20 {
            break;
        }
    }
    n
}

/// The VM region at or above `addr`: `(start, end, protection, VM tag)` (a crash report's description of an address).
pub(crate) fn region_at(addr: u64) -> Option<(u64, u64, i32, u32)> {
    let (mut a, mut size) = (addr, 0u64);
    let mut info = RegionInfo::default();
    let mut count = (std::mem::size_of::<RegionInfo>() / 4) as u32;
    let mut obj: libc::mach_port_t = 0;
    // SAFETY: plain Mach call on our own task.
    #[allow(deprecated)]
    let r = unsafe {
        mach_vm_region(
            libc::mach_task_self(),
            &mut a,
            &mut size,
            VM_REGION_EXTENDED_INFO,
            (&raw mut info).cast(),
            &mut count,
            &mut obj,
        )
    };
    (r == 0).then_some((a, a + size, info.protection, info.user_tag))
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
