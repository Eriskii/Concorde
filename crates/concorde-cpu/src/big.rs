//! Large blocks of the process allocator (`crate::mem::Alloc`): every allocation of at least [`MIN`] bytes gets an
//! anonymous mapping of its own, reserved several times larger than asked for. Address space is nearly free (a
//! reservation costs one `mmap` of about 0.4 us, and untouched pages cost nothing), so:
//!
//! - **growing never copies**: `realloc` within the reservation only records the new size, so a `Vec` that doubles
//!   keeps its address and the pages it already touched (the system allocator moves a large block to a fresh
//!   one, copying it and faulting in the new pages: 0.5 GB moved per std build);
//! - **freed blocks are reused within the build**: up to [`CACHE_BYTES`] of freed blocks keep their resident pages
//!   for the next allocation that fits, instead of going back to the kernel and being zero-filled again (their dirty
//!   part is cleared only for `alloc_zeroed`, see [`alloc`]);
//! - the blocks carry their own VM tag (241), so `crate::mem::vm_resident` tells them apart.
//!
//! The table of live blocks and the cache are fixed arrays behind one lock (`crate::lock`: no allocation inside the
//! allocator); the
//! lock is taken only for allocations of at least `MIN` bytes, a few thousand per build. When a mapping fails or the
//! table is full, the allocation goes to the system allocator, and frees find their way back by a table lookup.
//! `CONCORDE_BIG_ALLOC=0` turns the whole layer off.

use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};

/// Allocations of at least this many bytes are large blocks.
pub const MIN: usize = 256 << 10;
/// Reservations are at least this big, and at least `GROWTH` times the first size.
const MIN_RESERVE: usize = 64 << 20;
const GROWTH: usize = 8;
/// The VM tag of large blocks (`VM_MEMORY_APPLICATION_SPECIFIC_2`), passed in `mmap`'s `fd` argument.
pub const TAG: i32 = 241;
/// Freed blocks kept for reuse: at most this many, holding at most `CACHE_BYTES` of touched memory.
const CACHED: usize = 256;
pub const CACHE_BYTES: usize = 1 << 30;
/// Live large blocks at once (each at least `MIN`: 8 GiB); beyond that the system allocator takes over.
const BITS: u32 = 15;
const SLOTS: usize = 1 << BITS;

/// One block: its address, the length of its mapping, and the most bytes it ever held (what may be dirty).
#[derive(Clone, Copy)]
struct Block {
    addr: usize,
    reserved: usize,
    hwm: usize,
}

const EMPTY: Block = Block { addr: 0, reserved: 0, hwm: 0 };

struct State {
    /// Live blocks: linear probing on the address, deletion by backward shift (no tombstones).
    table: [Block; SLOTS],
    live: usize,
    cache: [Block; CACHED],
    n_cache: usize,
    cache_bytes: usize,
}

static STATE: crate::lock::RawLock<State> = crate::lock::RawLock::new(State {
    table: [EMPTY; SLOTS],
    live: 0,
    cache: [EMPTY; CACHED],
    n_cache: 0,
    cache_bytes: 0,
});

/// 0 unknown, 1 off, 2 on.
static MODE: AtomicU8 = AtomicU8::new(0);
/// Set by the first allocation through `crate::mem::Counting`: only then do frees of adopted mappings reach `free`.
static INSTALLED: AtomicBool = AtomicBool::new(false);

/// Called by `crate::mem::Counting` on every allocation.
#[inline(always)]
pub(crate) fn note_installed() {
    if !INSTALLED.load(Ordering::Relaxed) {
        INSTALLED.store(true, Ordering::Relaxed);
    }
}

/// Counters for the trace: fresh mappings, cache hits, in-place grows, moving grows, bytes copied by them, bytes
/// zeroed in reused blocks, frees kept in the cache, frees unmapped.
pub static STATS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
pub const STAT_NAMES: [&str; 8] =
    ["fresh", "reused", "grow-in-place", "grow-move", "bytes-moved", "bytes-zeroed", "kept", "unmapped"];

fn stat(i: usize, n: u64) {
    STATS[i].fetch_add(n, Ordering::Relaxed);
}

/// Whether the layer is on (`CONCORDE_BIG_ALLOC` is not `0`). Safe inside the allocator.
#[inline]
pub fn on() -> bool {
    match MODE.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => init(),
    }
}

#[cold]
fn init() -> bool {
    // `getenv` does not allocate.
    let v = unsafe { libc::getenv(c"CONCORDE_BIG_ALLOC".as_ptr()) };
    let off = !v.is_null() && unsafe { std::ffi::CStr::from_ptr(v) }.to_bytes() == b"0";
    MODE.store(if off { 1 } else { 2 }, Ordering::Relaxed);
    !off
}

/// Whether an allocation of this layout is a large block candidate.
#[inline]
pub fn wants(size: usize, align: usize) -> bool {
    size >= MIN && align <= 16384 && on()
}

fn lock() -> crate::lock::RawGuard<'static, State> {
    STATE.lock()
}

fn slot(addr: usize) -> usize {
    ((addr >> 14) as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) as usize >> (64 - BITS)
}

impl State {
    fn find(&self, addr: usize) -> Option<usize> {
        let mut i = slot(addr);
        for _ in 0..SLOTS {
            let a = self.table[i].addr;
            if a == addr {
                return Some(i);
            }
            if a == 0 {
                return None;
            }
            i = (i + 1) & (SLOTS - 1);
        }
        None
    }

    /// Adds a block; false when the table is three-quarters full.
    fn insert(&mut self, b: Block) -> bool {
        if self.live >= SLOTS / 4 * 3 {
            return false;
        }
        let mut i = slot(b.addr);
        while self.table[i].addr != 0 {
            i = (i + 1) & (SLOTS - 1);
        }
        self.table[i] = b;
        self.live += 1;
        true
    }

    fn remove(&mut self, mut i: usize) -> Block {
        let out = self.table[i];
        self.live -= 1;
        loop {
            self.table[i] = EMPTY;
            let mut j = i;
            loop {
                j = (j + 1) & (SLOTS - 1);
                let a = self.table[j].addr;
                if a == 0 {
                    return out;
                }
                // The entry at `j` may move back to `i` unless its home slot lies cyclically in `(i, j]`.
                let k = slot(a);
                let stays = if i <= j { i < k && k <= j } else { i < k || k <= j };
                if !stays {
                    self.table[i] = self.table[j];
                    i = j;
                    break;
                }
            }
        }
    }

    /// Takes the cached block that can serve `size` with the most resident memory reused (then the smallest).
    fn take_cached(&mut self, size: usize) -> Option<Block> {
        let mut best: Option<usize> = None;
        for i in 0..self.n_cache {
            let c = self.cache[i];
            if c.reserved < size {
                continue;
            }
            let better = match best {
                None => true,
                Some(b) => {
                    let o = self.cache[b];
                    let (u, v) = (c.hwm.min(size), o.hwm.min(size));
                    u > v || (u == v && c.reserved < o.reserved)
                }
            };
            if better {
                best = Some(i);
            }
        }
        let i = best?;
        let c = self.cache[i];
        self.n_cache -= 1;
        self.cache[i] = self.cache[self.n_cache];
        self.cache_bytes -= c.hwm;
        Some(c)
    }
}

fn reservation(size: usize) -> usize {
    let page = crate::page_size();
    size.saturating_mul(GROWTH).max(MIN_RESERVE).div_ceil(page) * page
}

fn map(len: usize) -> Option<usize> {
    let flags = libc::MAP_PRIVATE | libc::MAP_ANON;
    // SAFETY: a fresh anonymous mapping.
    let p = unsafe { libc::mmap(std::ptr::null_mut(), len, libc::PROT_READ | libc::PROT_WRITE, flags, TAG << 24, 0) };
    (p != libc::MAP_FAILED).then_some(p as usize)
}

fn unmap(b: Block) {
    // SAFETY: the block's own mapping, which nothing references any more.
    unsafe { libc::munmap(b.addr as *mut libc::c_void, b.reserved) };
}

/// A block of at least `size` bytes (zero-filled if `zeroed`), or null (the caller asks the system allocator).
///
/// A fresh block is a fresh mapping and reads as zero; a reused one holds what its last owner wrote up to its
/// high-water mark, which is cleared only when `zeroed` asks for it (a memset is far cheaper than the page faults
/// reuse saves). Plain allocations and growth in place leave old bytes, as `GlobalAlloc` allows: with
/// `CONCORDE_ALLOC_POISON=2` (every fresh byte 0xA5) std hello and all M1 and M2 programs build byte-identical, so no
/// code relies on large blocks reading as zero, and clearing them cost about 400 MB of memset per std build.
pub fn alloc(size: usize, zeroed: bool) -> *mut u8 {
    let mut st = lock();
    if let Some(mut c) = st.take_cached(size) {
        let dirty = c.hwm.min(size);
        c.hwm = c.hwm.max(size);
        if st.insert(c) {
            drop(st);
            stat(1, 1);
            if zeroed {
                // SAFETY: inside the block, which is now ours alone.
                unsafe { std::ptr::write_bytes(c.addr as *mut u8, 0, dirty) };
                stat(5, dirty as u64);
            }
            return c.addr as *mut u8;
        }
        drop(st);
        unmap(c);
        return std::ptr::null_mut();
    }
    drop(st);
    let reserved = reservation(size);
    let Some(addr) = map(reserved) else { return std::ptr::null_mut() };
    let b = Block { addr, reserved, hwm: size };
    if !lock().insert(b) {
        unmap(b);
        return std::ptr::null_mut();
    }
    stat(0, 1);
    addr as *mut u8
}

/// Frees `p` (of `size` bytes) if it is a large block; false if it is not (it came from the system allocator).
pub fn free(p: *mut u8, size: usize) -> bool {
    let mut st = lock();
    let Some(i) = st.find(p as usize) else { return false };
    let mut b = st.remove(i);
    b.hwm = b.hwm.max(size);
    if st.n_cache < CACHED && st.cache_bytes + b.hwm <= CACHE_BYTES {
        let n = st.n_cache;
        st.cache[n] = b;
        st.n_cache += 1;
        st.cache_bytes += b.hwm;
        drop(st);
        stat(6, 1);
    } else {
        drop(st);
        unmap(b);
        stat(7, 1);
    }
    true
}

/// Makes the anonymous mapping `[addr, addr + len)` a large block of the process allocator, so that a `Vec` built
/// over all of it with `Vec::from_raw_parts` (capacity times element size equal to `len`) grows and is freed like any
/// other: one stage's output becomes the next stage's growable input without a copy. The mapping must be page-aligned
/// and referenced by nothing else from now on. False (nothing changes; copy instead) when the process allocator is
/// not `crate::mem::Counting`, the layer is off, or `len` is below `MIN`.
pub fn adopt(addr: *mut u8, len: usize) -> bool {
    let page = crate::page_size();
    let ok = INSTALLED.load(Ordering::Relaxed)
        && on()
        && len >= MIN
        && (addr as usize).is_multiple_of(page)
        && len.is_multiple_of(page);
    ok && lock().insert(Block { addr: addr as usize, reserved: len, hwm: len })
}

/// Gives back the untouched end of every large block's reservation (beyond its high-water mark plus a quarter, when
/// that end is at least `TRIM_MIN`), and unmaps the cached free blocks. Untouched pages cost nothing while the process
/// runs, but the kernel's teardown at exit walks the whole range of every mapping with touched pages: about 500 MB of
/// blocks in 64 MB reservations took 5.2 ms of teardown against 2.4 ms for the same pages mapped tightly (quiet
/// machine; `docs/SPEED.md`, "Exit"). Meant for a helper thread late in the build, when few blocks still grow: a block
/// that grows past its trimmed reservation moves, as any block that outgrows its reservation does. Returns the blocks
/// trimmed or unmapped and the bytes of address space given back. Allocates nothing.
pub fn trim() -> (usize, usize) {
    if !on() {
        return (0, 0);
    }
    let page = crate::page_size();
    let (mut blocks, mut bytes) = (0, 0);
    // In batches: the tails are unmapped outside the lock. The table may change between batches (a removal shifts
    // entries back), so an entry can be met twice (already trimmed: nothing to do) or missed (left as it is).
    let mut from = 0;
    while from < SLOTS {
        let mut tails = [(0usize, 0usize); 256];
        let mut n = 0;
        {
            let mut st = lock();
            while from < SLOTS && n < tails.len() {
                let b = &mut st.table[from];
                from += 1;
                if b.addr == 0 {
                    continue;
                }
                let keep = (b.hwm + b.hwm / 4).div_ceil(page) * page;
                if keep < b.reserved && b.reserved - keep >= TRIM_MIN {
                    // Shrunk first, so that no `realloc` grows into the tail once the lock is released.
                    tails[n] = (b.addr + keep, b.reserved - keep);
                    b.reserved = keep;
                    n += 1;
                }
            }
        }
        for &(a, len) in &tails[..n] {
            // SAFETY: the end of a block's reservation that no block covers any more (its block was shrunk above,
            // and a block freed meanwhile unmaps only its shrunk reservation).
            unsafe { libc::munmap(a as *mut libc::c_void, len) };
            bytes += len;
        }
        blocks += n;
    }
    // One cached block at a time, its touched part in pieces: every `munmap` is short, so that a thread that stops
    // this one (`crate::exit`, which waits for it to leave the kernel) waits little, and finds every block but this
    // one still in the cache.
    loop {
        let c = {
            let mut st = lock();
            if st.n_cache == 0 {
                break;
            }
            st.n_cache -= 1;
            let c = st.cache[st.n_cache];
            st.cache_bytes -= c.hwm;
            c
        };
        let touched = crate::round_up_page(c.hwm).min(c.reserved);
        let mut off = 0;
        while off < c.reserved {
            let len = if off < touched { UNMAP_PIECE.min(touched - off) } else { c.reserved - off };
            // SAFETY: the cached block's own mapping, which nothing references any more (it left the cache).
            unsafe { libc::munmap((c.addr + off) as *mut libc::c_void, len) };
            off += len;
        }
        bytes += c.reserved;
        blocks += 1;
    }
    (blocks, bytes)
}

/// `trim` unmaps a cached block's touched part in pieces of at most this many bytes.
const UNMAP_PIECE: usize = 8 << 20;

/// Calls `f(addr, reserved, high-water mark)` for every large block's mapping, live or cached, reading the table
/// without its lock: only for `crate::exit`, with every other thread suspended (an entry may then be met twice, or
/// missed, if a thread stopped in the middle of an update).
pub(crate) fn each_mapping(f: &mut dyn FnMut(usize, usize, usize)) {
    if !on() {
        return;
    }
    // SAFETY: see above; plain integers are read, nothing is written.
    let st = unsafe { &*STATE.unlocked() };
    for b in st.table.iter().chain(&st.cache[..st.n_cache.min(CACHED)]) {
        if b.addr != 0 && b.reserved != 0 {
            f(b.addr, b.reserved, b.hwm);
        }
    }
}

/// The least untouched end of a reservation that `trim` gives back.
const TRIM_MIN: usize = 1 << 20;

/// What [`realloc`] did.
pub enum Realloc {
    /// `p` is not a large block.
    NotOurs,
    /// The block now holds the new size, at this address.
    Done(*mut u8),
    /// `p` is a large block that has to move, and no other large block can be made (the table is full or the mapping
    /// failed): `p` is untouched, and the caller moves it into another allocator and frees it with [`free`].
    Full,
}

/// Resizes the large block `p` from `old` to `new` bytes (both at least `MIN`): in place when the reservation
/// allows, otherwise into another block.
///
/// # Safety
/// If `p` is a large block, it holds `old` bytes and nobody else uses it during the call.
pub unsafe fn realloc(p: *mut u8, old: usize, new: usize) -> Realloc {
    let mut st = lock();
    let Some(i) = st.find(p as usize) else { return Realloc::NotOurs };
    let b = &mut st.table[i];
    if new <= b.reserved {
        // The bytes past `old` are the caller's, uninitialized (they may hold what the block held before).
        b.hwm = b.hwm.max(new);
        drop(st);
        if new > old {
            stat(2, 1);
        }
        return Realloc::Done(p);
    }
    drop(st);
    let q = alloc(new, false);
    if q.is_null() {
        return Realloc::Full;
    }
    let n = old.min(new);
    // SAFETY: two distinct blocks, each at least `n` bytes.
    unsafe { std::ptr::copy_nonoverlapping(p, q, n) };
    stat(3, 1);
    stat(4, n as u64);
    free(p, old);
    Realloc::Done(q)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The tests share the process-wide table: one at a time.
    static ONE: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[test]
    fn grows_in_place_reuses_and_zeroes() {
        let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
        let a = alloc(MIN, false);
        assert!(!a.is_null());
        unsafe { std::ptr::write_bytes(a, 7, MIN) };
        // Growing within the reservation keeps the address and the contents.
        let Realloc::Done(b) = (unsafe { realloc(a, MIN, 4 * MIN) }) else { panic!("not ours") };
        assert_eq!(a, b);
        assert_eq!(unsafe { *b.add(MIN - 1) }, 7);
        // Shrunk and grown again in place, it keeps what it held below the smaller size.
        unsafe { std::ptr::write_bytes(b, 7, 4 * MIN) };
        let Realloc::Done(b) = (unsafe { realloc(b, 4 * MIN, MIN) }) else { panic!("not ours") };
        let Realloc::Done(b) = (unsafe { realloc(b, MIN, 4 * MIN) }) else { panic!("not ours") };
        assert_eq!(unsafe { *b.add(MIN - 1) }, 7);
        // Growing past it moves and copies.
        let big = reservation(MIN) + 1;
        let Realloc::Done(c) = (unsafe { realloc(b, 4 * MIN, big) }) else { panic!("not ours") };
        assert_ne!(c, b);
        assert_eq!(unsafe { *c.add(MIN - 1) }, 7);
        assert!(free(c, big));
        // A zeroed allocation that reuses a freed block reads zero where the old one wrote.
        let d = alloc(MIN, false);
        unsafe { std::ptr::write_bytes(d, 9, MIN) };
        assert!(free(d, MIN));
        let e = alloc(MIN, true);
        assert!(unsafe { std::slice::from_raw_parts(e, MIN) }.iter().all(|&x| x == 0));
        assert!(free(e, MIN));
        // Not ours.
        let mut v = vec![0u8; 16];
        assert!(!free(v.as_mut_ptr(), 16));
    }

    /// A block that has to move while the table is full is left as it was, for the caller to move elsewhere (it used
    /// to come back as an out-of-memory null).
    #[test]
    fn a_move_with_the_table_full_is_left_to_the_caller() {
        let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
        let a = alloc(MIN, false);
        assert!(!a.is_null());
        unsafe { std::ptr::write_bytes(a, 5, MIN) };
        let base = 1usize << 41;
        let mut fake = 0;
        while lock().insert(Block { addr: base + fake * (1 << 20), reserved: 1, hwm: 0 }) {
            fake += 1;
        }
        // No free cached block may serve it either.
        let cached = std::mem::take(&mut lock().n_cache);
        let big = reservation(MIN) + 1;
        assert!(matches!(unsafe { realloc(a, MIN, big) }, Realloc::Full));
        assert_eq!(unsafe { *a.add(MIN - 1) }, 5);
        {
            let mut st = lock();
            st.n_cache = cached;
            for k in 0..fake {
                let i = st.find(base + k * (1 << 20)).unwrap();
                st.remove(i);
            }
        }
        assert!(free(a, MIN));
    }

    /// A trimmed block keeps what it holds, grows in place within what is left of its reservation, and moves (with its
    /// contents) past it.
    #[test]
    fn trim_shrinks_reservations_and_blocks_still_grow() {
        let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
        // No cached block of another test (with a higher high-water mark) serves the allocation.
        trim();
        let a = alloc(MIN, false);
        assert!(!a.is_null());
        unsafe { std::ptr::write_bytes(a, 3, MIN) };
        let reserved = |p: *mut u8| {
            let st = lock();
            st.table[st.find(p as usize).unwrap()].reserved
        };
        assert_eq!(reserved(a), reservation(MIN));
        let (blocks, bytes) = trim();
        assert!(blocks >= 1 && bytes >= reservation(MIN) - 2 * MIN);
        let keep = reserved(a);
        assert!((MIN + MIN / 4..2 * MIN).contains(&keep), "{keep}");
        assert_eq!(unsafe { *a.add(MIN - 1) }, 3);
        // In place up to the trimmed reservation.
        let Realloc::Done(b) = (unsafe { realloc(a, MIN, keep) }) else { panic!("not ours") };
        assert_eq!(a, b);
        unsafe { std::ptr::write_bytes(b.add(MIN), 4, keep - MIN) };
        // Past it: moved and copied.
        let Realloc::Done(c) = (unsafe { realloc(b, keep, 4 * MIN) }) else { panic!("not ours") };
        assert_ne!(b, c);
        assert_eq!(unsafe { *c.add(MIN - 1) }, 3);
        assert_eq!(unsafe { *c.add(keep - 1) }, 4);
        assert!(free(c, 4 * MIN));
        // The freed block went to the cache; a second trim unmaps it.
        assert!(lock().n_cache > 0);
        trim();
        assert_eq!(lock().n_cache, 0);
    }

    #[test]
    fn table_insert_find_remove() {
        let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
        let mut st = lock();
        let base = 1usize << 40;
        let addrs: Vec<usize> = (0..1000).map(|i| base + i * (1 << 20)).collect();
        for &a in &addrs {
            assert!(st.insert(Block { addr: a, reserved: 1, hwm: 0 }));
        }
        for (k, &a) in addrs.iter().enumerate() {
            if k % 3 == 0 {
                let i = st.find(a).unwrap();
                st.remove(i);
            }
        }
        for (k, &a) in addrs.iter().enumerate() {
            assert_eq!(st.find(a).is_some(), k % 3 != 0, "{k}");
        }
        for (k, &a) in addrs.iter().enumerate() {
            if k % 3 != 0 {
                let i = st.find(a).unwrap();
                st.remove(i);
            }
        }
        assert!(addrs.iter().all(|&a| st.find(a).is_none()));
    }
}
