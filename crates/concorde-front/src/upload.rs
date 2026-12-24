//! Copies into Metal buffers on several threads, started while the CPU still works on something else.
//!
//! `newBufferWithBytes` is one serial memcpy into pages that are first touched by it (about 13 ms for the 85 MB
//! the resolver and the type stages read). Here the buffers are allocated up front (untouched), the copy is cut
//! into chunks, and worker threads fill them while the main thread splices (`overlapped`); the arena columns, which
//! only exist after the splice, are filled by all threads at once (`par`).

use concorde_expand::driver::Expander;
use concorde_expand::tok::EXT_BASE;
use concorde_gpu::{GpuBuffer, MetalContext, PendingBatch, ops};
use std::sync::atomic::{AtomicUsize, Ordering};

/// One chunk of a copy.
pub type Task<'a> = Box<dyn FnOnce() + Send + 'a>;

/// Elements per parallel copy chunk (`> 65_536` splits across workers).
pub(crate) const CHUNK: usize = 1 << 16;

/// Worker threads for copies and the splice's passes (page faults of the destination parallelize well).
pub fn workers() -> usize {
    let caps = concorde_cpu::Capabilities::global();
    if caps.pinned {
        caps.cpu_threads.max(1)
    } else {
        caps.cpu_threads.saturating_sub(2).clamp(2, 16)
    }
}

fn drain(slots: Dst<Option<Task<'_>>>, len: usize, next: &AtomicUsize) {
    loop {
        let i = next.fetch_add(1, Ordering::Relaxed);
        if i >= len {
            break;
        }
        // SAFETY: `next.fetch_add(1)` claims each index `i < len` at most once across all threads.
        if let Some(t) = unsafe { slots.take(i) } {
            t();
        }
    }
}

/// Runs `tasks` on worker threads while `main` runs on this thread; returns after both finished.
pub fn overlapped<'a, R>(tasks: Vec<Task<'a>>, main: impl FnOnce() -> R) -> R {
    // Cap helper threads to 4 (or 1 on 2-thread pinned concurrent `build.rs`) so copies saturate memory bandwidth
    // without oversubscribing `ex.pool` during `splice`.
    let caps = concorde_cpu::Capabilities::global();
    let cap = if caps.pinned && caps.cpu_threads <= 2 { 1 } else { 4 };
    let n = workers().min(tasks.len()).min(cap);
    let mut slots: Vec<Option<Task<'a>>> = tasks.into_iter().map(Some).collect();
    let len = slots.len();
    let ptr = Dst(slots.as_mut_ptr());
    let next = AtomicUsize::new(0);
    std::thread::scope(|s| {
        for _ in 0..n {
            s.spawn(|| drain(ptr, len, &next));
        }
        let r = main();
        // Once `main` (`splice`) finishes, drain any remaining chunks across all cores of `shared_pool()` instead of
        // waiting on 4 helper threads + 1 main thread.
        if next.load(Ordering::Relaxed) < len {
            concorde_cpu::shared_pool().run(&|_| drain(ptr, len, &next));
        }
        r
    })
}

/// Runs `tasks` in parallel on `concorde_cpu::shared_pool()` (zero OS thread spawns).
pub fn par(tasks: Vec<Task<'_>>) {
    if tasks.len() <= 1 {
        for t in tasks {
            t();
        }
        return;
    }
    let mut slots: Vec<Option<Task<'_>>> = tasks.into_iter().map(Some).collect();
    let len = slots.len();
    let ptr = Dst(slots.as_mut_ptr());
    concorde_cpu::shared_pool().for_each_claimed(len, 0, |i| {
        // SAFETY: `for_each_claimed` hands each index `i` in `0..len` to at most one worker.
        if let Some(t) = unsafe { ptr.take(i) } {
            t();
        }
    });
}

/// Chunked copies of `src` into `dst` (`f` maps each element).
pub fn copy_tasks<'a, T: Copy + Send + Sync + 'a>(
    dst: &'a mut [T],
    src: &'a [T],
    f: impl Fn(T) -> T + Send + Sync + Copy + 'a,
    out: &mut Vec<Task<'a>>,
) {
    assert_eq!(dst.len(), src.len());
    for (d, s) in dst.chunks_mut(CHUNK).zip(src.chunks(CHUNK)) {
        out.push(Box::new(move || {
            for (d, s) in d.iter_mut().zip(s) {
                *d = f(*s);
            }
        }));
    }
}

/// Chunked plain `memcpy` tasks of `src` into `dst` (~256 KiB per chunk regardless of element width).
pub fn copy_plain_tasks<'a, T: Copy + Send + Sync + 'a>(dst: &'a mut [T], src: &'a [T], out: &mut Vec<Task<'a>>) {
    assert_eq!(dst.len(), src.len());
    let chunk = ((1 << 18) / std::mem::size_of::<T>().max(1)).max(CHUNK);
    for (d, s) in dst.chunks_mut(chunk).zip(src.chunks(chunk)) {
        out.push(Box::new(move || d.copy_from_slice(s)));
    }
}

/// The token columns of the type stages and the sources, allocated and not yet filled.
pub struct TokBufs {
    pub kind: GpuBuffer<u8>,
    pub flags: GpuBuffer<u8>,
    pub aux: GpuBuffer<u32>,
    pub lo: GpuBuffer<u32>,
    pub hi: GpuBuffer<u32>,
    pub tok_ctx: GpuBuffer<u32>,
    pub src: GpuBuffer<u8>,
    pub sym_lo: Option<GpuBuffer<u32>>,
    pub sym_hi: Option<GpuBuffer<u32>>,
    pub base_len: u32,
}

impl TokBufs {
    /// Room for `n` tokens and `src` bytes of sources, untouched.
    pub fn alloc_cap(ctx: &MetalContext, n: usize, src: usize) -> Result<TokBufs, String> {
        Ok(TokBufs {
            kind: ctx.alloc_buffer(n)?,
            flags: ctx.alloc_buffer(n)?,
            aux: ctx.alloc_buffer(n)?,
            lo: ctx.alloc_buffer(n)?,
            hi: ctx.alloc_buffer(n)?,
            tok_ctx: ctx.alloc_buffer(n)?,
            src: ctx.alloc_buffer(src)?,
            sym_lo: None,
            sym_hi: None,
            base_len: 0,
        })
    }

    pub fn alloc(ctx: &MetalContext, ex: &Expander) -> Result<TokBufs, String> {
        TokBufs::alloc_cap(ctx, ex.toks.len(), ex.src.base.len() + ex.src.ext.len())?.fit(ctx, ex)
    }

    /// The u32 columns and the byte columns, for `make_resident`.
    pub fn columns(&self) -> (Vec<&GpuBuffer<u32>>, Vec<&GpuBuffer<u8>>) {
        (vec![&self.aux, &self.lo, &self.hi, &self.tok_ctx], vec![&self.kind, &self.flags, &self.src])
    }

    /// Exactly the size of `ex`'s tokens, sources, and symbol tables: truncated, or allocated again (only the columns
    /// that outgrew) so pre-faulted resident buffers are preserved when only `src` or only token columns outgrow.
    pub fn fit(mut self, ctx: &MetalContext, ex: &Expander) -> Result<TokBufs, String> {
        let (n, src, n_syms) = (ex.toks.len(), ex.src.base.len() + ex.src.ext.len(), ex.syms.len());
        if self.kind.len() < n {
            self.kind = ctx.alloc_buffer(n)?;
            self.flags = ctx.alloc_buffer(n)?;
            self.aux = ctx.alloc_buffer(n)?;
            self.lo = ctx.alloc_buffer(n)?;
            self.hi = ctx.alloc_buffer(n)?;
            self.tok_ctx = ctx.alloc_buffer(n)?;
        }
        if self.src.len() < src {
            self.src = ctx.alloc_buffer(src)?;
        }
        for c in [&mut self.aux, &mut self.lo, &mut self.hi, &mut self.tok_ctx] {
            c.truncate(n);
        }
        self.kind.truncate(n);
        self.flags.truncate(n);
        self.src.truncate(src);
        match self.sym_lo.as_mut() {
            Some(b) if b.len() >= n_syms => b.truncate(n_syms),
            _ => self.sym_lo = Some(ctx.alloc_buffer(n_syms)?),
        }
        match self.sym_hi.as_mut() {
            Some(b) if b.len() >= n_syms => b.truncate(n_syms),
            _ => self.sym_hi = Some(ctx.alloc_buffer(n_syms)?),
        }
        self.base_len = ex.src.base.len() as u32;
        Ok(self)
    }

    /// Touches the first `n` tokens and `src` source bytes on a single `Qos::Utility` helper thread (during item
    /// expansion and bodies), so copies after it do not fault pages in and background faults never preempt P-cores.
    /// On pinned `<= 2`-thread concurrent builds (e.g. Cargo `build.rs`), skips spawning a background thread.
    pub fn prefault_async(self, n: usize, src: usize) -> PrefaultToks {
        let caps = concorde_cpu::Capabilities::global();
        if (n == 0 && src == 0) || (caps.pinned && caps.cpu_threads <= 2) {
            return PrefaultToks(PrefaultToksInner::Ready(self));
        }
        let t = SendToks(self);
        PrefaultToks(PrefaultToksInner::Bg(std::thread::spawn(move || {
            concorde_cpu::Qos::Utility.set_current();
            let mut t = t;
            let b = &mut t.0;
            touch(b.kind.as_mut_slice(), n);
            touch(b.flags.as_mut_slice(), n);
            for c in [&mut b.aux, &mut b.lo, &mut b.hi, &mut b.tok_ctx] {
                touch(c.as_mut_slice(), n);
            }
            touch(b.src.as_mut_slice(), src);
            t
        })))
    }

    /// The copies that fill the buffers from `ex` (tokens, sources, and symbols must not change until they are done).
    pub fn tasks<'a>(&'a mut self, ex: &'a Expander) -> Vec<Task<'a>> {
        let delta = self.base_len.wrapping_sub(EXT_BASE);
        let re = move |x: u32| {
            let is_ext = (x >= EXT_BASE) & (x != u32::MAX);
            x.wrapping_add(if is_ext { delta } else { 0 })
        };
        let (n_tok, n_src, n_sym) = (self.lo.len(), self.src.len(), ex.syms.len());
        let (mut lo_t, mut hi_t, mut aux_t, mut ctx_t, mut kind_t, mut flags_t, mut src_t, mut sym_t) =
            (vec![], vec![], vec![], vec![], vec![], vec![], vec![], vec![]);
        copy_tasks(self.lo.as_mut_slice(), &ex.toks.lo, re, &mut lo_t);
        copy_tasks(self.hi.as_mut_slice(), &ex.toks.hi, re, &mut hi_t);
        copy_plain_tasks(self.aux.as_mut_slice(), &ex.toks.aux, &mut aux_t);
        copy_plain_tasks(self.tok_ctx.as_mut_slice(), &ex.toks.ctx, &mut ctx_t);
        copy_plain_tasks(self.kind.as_mut_slice(), &ex.toks.kind, &mut kind_t);
        copy_plain_tasks(self.flags.as_mut_slice(), &ex.toks.flags, &mut flags_t);
        let (b, e) = self.src.as_mut_slice().split_at_mut(ex.src.base.len());
        copy_plain_tasks(b, &ex.src.base, &mut src_t);
        copy_plain_tasks(e, &ex.src.ext, &mut src_t);
        if let Some(slo) = self.sym_lo.as_mut() {
            copy_tasks(slo.as_mut_slice(), &ex.syms.lo, re, &mut sym_t);
        }
        if let Some(shi) = self.sym_hi.as_mut() {
            copy_tasks(shi.as_mut_slice(), &ex.syms.hi, re, &mut sym_t);
        }
        // Interleave independent Metal buffers round-robin so concurrent workers touch distinct XNU VM objects.
        interleave(vec![
            (n_tok * 4, lo_t),
            (n_tok * 4, hi_t),
            (n_tok * 4, aux_t),
            (n_tok * 4, ctx_t),
            (n_src, src_t),
            (n_tok, kind_t),
            (n_tok, flags_t),
            (n_sym * 8, sym_t),
        ])
    }
}

/// Commits a command buffer that reads (and writes back) one element of every buffer of `words` and `bytes`, so the
/// driver makes the buffers resident (wires and maps them for the GPU) now rather than in the first real command
/// buffer that uses them. Wait for it before the CPU writes them.
pub fn make_resident(
    ctx: &MetalContext,
    words: &[&GpuBuffer<u32>],
    bytes: &[&GpuBuffer<u8>],
    more: &[GpuBuffer<u8>],
) -> Result<PendingBatch, String> {
    let b = ctx.begin_batch()?;
    for buf in words {
        ops::encode_copy_u32(ctx, &b, buf, buf, 1usize)?;
    }
    for buf in bytes.iter().copied().chain(more) {
        let w = buf.reinterpret::<u32>();
        ops::encode_copy_u32(ctx, &b, &w, &w, 1usize)?;
    }
    Ok(b.commit())
}

/// One write per 16 KiB page of the first `n` elements.
pub(crate) fn touch<T: Copy + Default>(s: &mut [T], n: usize) {
    let step = (16384 / std::mem::size_of::<T>()).max(1);
    for i in (0..n.min(s.len())).step_by(step) {
        // SAFETY: an in-bounds element; volatile so the write is not dropped.
        unsafe { std::ptr::write_volatile(&mut s[i], T::default()) };
    }
}

struct SendToks(TokBufs);
// SAFETY: Metal buffers are thread-safe objects; the memory is only touched by one thread at a time here.
unsafe impl Send for SendToks {}

enum PrefaultToksInner {
    Ready(TokBufs),
    Bg(std::thread::JoinHandle<SendToks>),
}

/// `TokBufs::prefault_async` running on a thread of its own (or already ready when skipped on low-core concurrent builds).
pub struct PrefaultToks(PrefaultToksInner);

impl PrefaultToks {
    pub fn join(self) -> TokBufs {
        match self.0 {
            PrefaultToksInner::Ready(t) => t,
            PrefaultToksInner::Bg(h) => h.join().expect("prefault thread panicked").0,
        }
    }
}

/// A `Vec` whose first `n` elements are being written by tasks (`finish` after they ran).
pub struct Pending<T> {
    v: Vec<T>,
    n: usize,
}

impl<T> Pending<T> {
    pub fn finish(mut self) -> Vec<T> {
        // SAFETY: the tasks that `pending` returned wrote all `n` elements (`par` returned).
        unsafe { self.v.set_len(self.n) };
        self.v
    }
}

/// Byte threshold above which a single freshly-allocated column is split across multiple workers. Keeping each column
/// (up to 16 MiB) on one exclusive worker eliminates XNU per-VM-object lock contention during first-touch page faults.
const COL_CHUNK_BYTES: usize = 16 << 20;

/// Page-aligned element chunk size for `pending_col`.
fn col_chunk_elems<T>(len: usize) -> usize {
    let elem = std::mem::size_of::<T>().max(1);
    let bytes = len * elem;
    let parts = bytes.div_ceil(COL_CHUNK_BYTES).max(1);
    let page_elems = (16384 / elem).max(1);
    len.div_ceil(parts).next_multiple_of(page_elems).max(page_elems)
}

fn pending_chunks<'a, T: Copy + Send + Sync + 'a>(
    len: usize,
    cap: usize,
    make: impl Fn(Dst<T>, usize, usize) -> Task<'a>,
) -> (Pending<T>, Vec<Task<'a>>) {
    let mut v = Vec::<T>::with_capacity(cap.max(len));
    let mut tasks: Vec<Task<'a>> = Vec::new();
    if len > 0 {
        let dst = Dst(v.as_mut_ptr());
        let chunk = col_chunk_elems::<T>(len);
        let mut off = 0;
        while off < len {
            let n = (len - off).min(chunk);
            tasks.push(make(dst, off, n));
            off += n;
        }
    }
    (Pending { v, n: len }, tasks)
}

/// A copy of `src` with room for `cap` elements, returning its page-aligned chunk tasks separately so the caller can
/// interleave independent columns across cores without contending on one VM object.
pub fn pending_col<'a, T: Copy + Send + Sync + 'a>(src: &'a [T], cap: usize) -> (Pending<T>, Vec<Task<'a>>) {
    pending_chunks(src.len(), cap, |dst: Dst<T>, at, n| {
        let s = &src[at..at + n];
        Box::new(move || {
            let dst = dst;
            // SAFETY: chunks cover disjoint ranges below `src.len() <= capacity`.
            unsafe { std::ptr::copy_nonoverlapping(s.as_ptr(), dst.0.add(at), s.len()) };
        })
    })
}

/// Interleaves per-column task lists round-robin (largest columns first) so each worker claims a distinct VM object
/// before any column has two threads faulting into it concurrently.
pub fn interleave<'a>(mut cols: Vec<(usize, Vec<Task<'a>>)>) -> Vec<Task<'a>> {
    cols.sort_by(|a, b| b.0.cmp(&a.0));
    let total: usize = cols.iter().map(|(_, t)| t.len()).sum();
    let mut out = Vec::with_capacity(total);
    let mut iters: Vec<std::vec::IntoIter<Task<'a>>> = cols.into_iter().map(|(_, t)| t.into_iter()).collect();
    loop {
        let mut any = false;
        for it in &mut iters {
            if let Some(t) = it.next() {
                out.push(t);
                any = true;
            }
        }
        if !any {
            break;
        }
    }
    out
}

/// A raw destination shared by tasks that fill disjoint parts of it.
pub struct Dst<T>(pub *mut T);
impl<T> Clone for Dst<T> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}
impl<T> Copy for Dst<T> {}
unsafe impl<T> Send for Dst<T> {}
unsafe impl<T> Sync for Dst<T> {}

impl<T> Dst<T> {
    #[inline]
    pub unsafe fn write(&self, i: usize, v: T) {
        // SAFETY: caller guarantees `i` is in bounds and exclusively owned by this worker.
        unsafe { *self.0.add(i) = v };
    }
}

impl<T> Dst<Option<T>> {
    #[inline]
    pub unsafe fn take(&self, i: usize) -> Option<T> {
        // SAFETY: caller guarantees `i` is in bounds and exclusively owned by this worker.
        unsafe { (*self.0.add(i)).take() }
    }
}
