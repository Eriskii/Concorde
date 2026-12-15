//! A worker's memory for the file it is working on: tokens and tree arrays, arena arrays, and the dense copies of
//! files that wait for their place in the global columns.

use concorde_cpu::PageBuf;

/// Bump allocator over one anonymous mapping (untouched pages cost nothing, so capacities are generous).
pub struct Bump {
    region: Option<PageBuf<u8>>,
    top: usize,
}

const ALIGN: usize = 16;

impl Bump {
    pub fn new() -> Bump {
        Bump { region: None, top: 0 }
    }

    pub fn capacity(&self) -> usize {
        self.region.as_ref().map_or(0, |r| r.map_len())
    }

    /// Forgets everything allocated (the memory stays mapped and warm).
    pub fn reset(&mut self) {
        self.top = 0;
    }

    /// Makes room for `bytes` after what is allocated. Grows the mapping (and with it forgets everything) only when
    /// nothing is allocated; returns false when something is and the room is missing.
    pub fn reserve(&mut self, bytes: usize) -> Result<bool, String> {
        if self.top + bytes <= self.capacity() {
            return Ok(true);
        }
        if self.top != 0 {
            return Ok(false);
        }
        self.region = Some(PageBuf::zeroed_with_headroom(0, bytes.max(self.capacity() * 2))?);
        Ok(true)
    }

    /// `count` elements of `T` (uninitialized), or `None` if they do not fit.
    pub fn alloc<T: Copy>(&mut self, count: usize) -> Option<*mut T> {
        let bytes = (count * std::mem::size_of::<T>()).next_multiple_of(ALIGN);
        let r = self.region.as_ref()?;
        if self.top + bytes > r.map_len() {
            return None;
        }
        // SAFETY: inside the mapping.
        let p = unsafe { r.as_ptr().add(self.top) };
        self.top += bytes;
        Some(p.cast())
    }
}

/// Where a file's token and arena arrays are (all file-local). `n` tokens, `m` nodes.
#[derive(Clone, Copy)]
pub struct FileBuf {
    pub n: usize,
    pub m: usize,
    pub kind: *mut u8,
    pub flags: *mut u8,
    pub lo: *mut u32,
    pub hi: *mut u32,
    pub aux: *mut u32,
    pub class: *mut u8,
    pub tm: *mut u32,
    pub strip: *mut u8,
    pub head: *mut u32,
    pub parent: *mut u32,
    pub size: *mut u32,
    pub tok_lo: *mut u32,
    pub tok_hi: *mut u32,
    pub payload: *mut u32,
    pub mark: *mut u8,
}

// SAFETY: the pointers name memory owned by one worker's bump allocators; a `FileBuf` is only used by that worker.
unsafe impl Send for FileBuf {}

macro_rules! views {
    ($($name:ident: $ty:ty, $len:ident;)*) => {
        impl FileBuf {
            $(
                /// # Safety
                /// The array is live and nothing writes it while the slice is alive.
                pub unsafe fn $name<'a>(&self) -> &'a [$ty] {
                    unsafe { std::slice::from_raw_parts(self.$name, self.$len) }
                }
            )*
        }
    };
}
views! {
    kind: u8, n; flags: u8, n; lo: u32, n; hi: u32, n; aux: u32, n; class: u8, n; tm: u32, n; strip: u8, n;
    head: u32, m; parent: u32, m; size: u32, m; tok_lo: u32, m; tok_hi: u32, m; payload: u32, m; mark: u8, m;
}

impl FileBuf {
    /// No arrays at all.
    pub fn null() -> FileBuf {
        // SAFETY: `FileBuf` consists solely of `usize` and raw pointers, for which all-zeros is valid (0 / null).
        unsafe { std::mem::zeroed() }
    }

    /// The token arrays with room for `cap` tokens in `b` (the arena arrays are not allocated yet).
    pub fn tokens(b: &mut Bump, cap: usize) -> Option<FileBuf> {
        Some(FileBuf {
            kind: b.alloc(cap)?,
            flags: b.alloc(cap)?,
            lo: b.alloc(cap)?,
            hi: b.alloc(cap)?,
            aux: b.alloc(cap)?,
            class: b.alloc(cap)?,
            tm: b.alloc(cap)?,
            strip: b.alloc(cap)?,
            ..FileBuf::null()
        })
    }

    /// Allocates the `m` arena arrays in `b` (zeroing `mark`, which the passes OR bits into).
    pub fn alloc_arena(&mut self, b: &mut Bump, m: usize) -> Option<()> {
        self.m = m;
        self.head = b.alloc(m)?;
        self.parent = b.alloc(m)?;
        self.size = b.alloc(m)?;
        self.tok_lo = b.alloc(m)?;
        self.tok_hi = b.alloc(m)?;
        self.payload = b.alloc(m)?;
        self.mark = b.alloc(m)?;
        // SAFETY: just allocated, `m` bytes.
        unsafe { std::ptr::write_bytes(self.mark, 0, m) };
        Some(())
    }

    /// Bytes `copy_part` needs.
    pub fn part_bytes(&self, tokens: bool) -> usize {
        let round = |bytes: usize| bytes.next_multiple_of(ALIGN);
        let (n, m) = (self.n, self.m);
        let arena = [n, 4 * m, 4 * m, 4 * m, 4 * m, 4 * m, 4 * m, m].into_iter().map(round).sum::<usize>();
        let toks = [n, n, 4 * n, 4 * n, 4 * n, n, 4 * n].into_iter().map(round).sum::<usize>();
        arena + if tokens { toks } else { 0 }
    }

    /// A dense copy in `b` (which must have `part_bytes` free) of the arena arrays and `strip`, and, with `tokens`,
    /// of the other token arrays too (the ones a file keeps until its token place is known). Arrays that are not
    /// copied are null.
    pub fn copy_part(&self, b: &mut Bump, tokens: bool) -> Option<FileBuf> {
        let (n, m) = (self.n, self.m);
        let mut out = FileBuf { n, m, ..FileBuf::null() };
        /// # Safety
        /// `src` holds `count` readable `T`s disjoint from `b`.
        unsafe fn dup<T: Copy>(b: &mut Bump, src: *const T, count: usize) -> Option<*mut T> {
            let dst = b.alloc::<T>(count)?;
            unsafe { std::ptr::copy_nonoverlapping(src, dst, count) };
            Some(dst)
        }
        // SAFETY: both sides hold `n` / `m` elements of each array and do not overlap (different allocations).
        unsafe {
            if tokens {
                out.kind = dup(b, self.kind, n)?;
                out.flags = dup(b, self.flags, n)?;
                out.lo = dup(b, self.lo, n)?;
                out.hi = dup(b, self.hi, n)?;
                out.aux = dup(b, self.aux, n)?;
                out.class = dup(b, self.class, n)?;
                out.tm = dup(b, self.tm, n)?;
            }
            out.strip = dup(b, self.strip, n)?;
            out.head = dup(b, self.head, m)?;
            out.parent = dup(b, self.parent, m)?;
            out.size = dup(b, self.size, m)?;
            out.tok_lo = dup(b, self.tok_lo, m)?;
            out.tok_hi = dup(b, self.tok_hi, m)?;
            out.payload = dup(b, self.payload, m)?;
            out.mark = dup(b, self.mark, m)?;
        }
        Some(out)
    }
}
