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
        // Once `main` (`splice`) finishes, drain any remaining chunks across `shared_pool()` without broadcast tail wait.
        if next.load(Ordering::Relaxed) < len {
            concorde_cpu::shared_pool().run_claimed(&|_| drain(ptr, len, &next));
        }
        r
    })
}

/// Runs `tasks` in parallel on `concorde_cpu::shared_pool()` (zero OS thread spawns).
pub fn par(tasks: Vec<Task<'_>>) {
    par_on(concorde_cpu::shared_pool(), tasks);
}

/// Runs `tasks` in parallel on `pool` (zero OS thread spawns).
pub fn par_on(pool: &concorde_cpu::Pool, tasks: Vec<Task<'_>>) {
    if tasks.len() <= 1 {
        for t in tasks {
            t();
        }
        return;
    }
    let mut slots: Vec<Option<Task<'_>>> = tasks.into_iter().map(Some).collect();
    let len = slots.len();
    let ptr = Dst(slots.as_mut_ptr());
    pool.for_each_claimed(len, 0, |i| {
        // SAFETY: `for_each_claimed` hands each index `i` in `0..len` to at most one worker.
        if let Some(t) = unsafe { ptr.take(i) } {
            t();
        }
    });
}

/// Copies `src` into `dst`, adding `delta` (wrapping) to every element `x` with `x >= EXT_BASE && x != u32::MAX`
/// (NEON-vectorized on AArch64 for full DRAM bandwidth on 100+ MB token offset tables).
#[inline]
fn copy_rebase_slice(dst: &mut [u32], src: &[u32], delta: u32) {
    debug_assert_eq!(dst.len(), src.len());
    #[cfg(target_arch = "aarch64")]
    if concorde_cpu::Capabilities::global().has_neon() {
        use std::arch::aarch64::*;
        let n = src.len();
        let sp = src.as_ptr();
        let dp = dst.as_mut_ptr();
        let mut i = 0usize;
        // SAFETY: NEON is standard on aarch64; `i + 4 <= n` keeps all loads/stores in bounds.
        unsafe {
            let v_ext = vdupq_n_u32(EXT_BASE);
            let v_max = vdupq_n_u32(u32::MAX);
            let v_delta = vdupq_n_u32(delta);
            while i + 16 <= n {
                for off in (0..16).step_by(4) {
                    let v = vld1q_u32(sp.add(i + off));
                    let mask = vbicq_u32(vcgeq_u32(v, v_ext), vceqq_u32(v, v_max));
                    let out = vaddq_u32(v, vandq_u32(mask, v_delta));
                    vst1q_u32(dp.add(i + off), out);
                }
                i += 16;
            }
            while i + 4 <= n {
                let v = vld1q_u32(sp.add(i));
                let mask = vbicq_u32(vcgeq_u32(v, v_ext), vceqq_u32(v, v_max));
                let out = vaddq_u32(v, vandq_u32(mask, v_delta));
                vst1q_u32(dp.add(i), out);
                i += 4;
            }
        }
        while i < n {
            let x = src[i];
            let is_ext = (x >= EXT_BASE) & (x != u32::MAX);
            dst[i] = x.wrapping_add(if is_ext { delta } else { 0 });
            i += 1;
        }
        return;
    }
    for (d, &x) in dst.iter_mut().zip(src) {
        let is_ext = (x >= EXT_BASE) & (x != u32::MAX);
        *d = x.wrapping_add(if is_ext { delta } else { 0 });
    }
}

/// Chunked NEON-vectorized rebase copies of `src` into `dst` (falls back to plain `memcpy` when `no_ext` is true).
/// Uses 16 MiB column chunks on freshly allocated Metal buffers (`!prefaulted`) so each column gets an exclusive
/// worker with zero XNU per-VM-object lock contention, and 2 MiB chunks on prefaulted buffers.
fn copy_rebase_tasks<'a>(
    dst: &'a mut [u32],
    src: &'a [u32],
    delta: u32,
    no_ext: bool,
    prefaulted: bool,
    out: &mut Vec<Task<'a>>,
) {
    if no_ext {
        copy_plain_tasks_sized(dst, src, prefaulted, out);
        return;
    }
    assert_eq!(dst.len(), src.len());
    let chunk = if prefaulted { (2 << 20) / std::mem::size_of::<u32>() } else { col_chunk_elems::<u32>(dst.len()) };
    for (d, s) in dst.chunks_mut(chunk).zip(src.chunks(chunk)) {
        out.push(Box::new(move || copy_rebase_slice(d, s, delta)));
    }
}

/// Chunked plain `memcpy` tasks of `src` into `dst` (16 MiB column chunks on untouched Metal buffers to avoid XNU
/// per-VM-object page-fault lock contention; 2 MiB chunks on prefaulted buffers).
fn copy_plain_tasks_sized<'a, T: Copy + Send + Sync + 'a>(
    dst: &'a mut [T],
    src: &'a [T],
    prefaulted: bool,
    out: &mut Vec<Task<'a>>,
) {
    assert_eq!(dst.len(), src.len());
    if dst.is_empty() {
        return;
    }
    let chunk = if prefaulted {
        ((2 << 20) / std::mem::size_of::<T>().max(1)).max(CHUNK)
    } else {
        col_chunk_elems::<T>(dst.len())
    };
    for (d, s) in dst.chunks_mut(chunk).zip(src.chunks(chunk)) {
        out.push(Box::new(move || d.copy_from_slice(s)));
    }
}

/// The token columns of the type stages and the sources, allocated and not yet filled (`lex.flags` is never read
/// past `concorde-front` and is omitted to save `1 B/token` = `30–100+ MiB` of wired Metal memory & upload bandwidth).
pub struct TokBufs {
    pub kind: GpuBuffer<u8>,
    pub aux: GpuBuffer<u32>,
    pub lo: GpuBuffer<u32>,
    pub hi: GpuBuffer<u32>,
    pub tok_ctx: GpuBuffer<u32>,
    pub src: GpuBuffer<u8>,
    pub sym_lo: Option<GpuBuffer<u32>>,
    pub sym_hi: Option<GpuBuffer<u32>>,
    pub base_len: u32,
    prefaulted: bool,
}

/// Number of leading `0u32` elements in `s` (64B/iter AArch64 NEON when enabled).
///
/// Reading demand-zero `calloc` memory hits the shared OS zero page without faulting in private dirty pages, letting
/// `TokBufs::tasks` and `FrontSnapshot` skip copying millions of loaded tokens whose hygiene context is `0`.
#[inline]
pub(crate) fn leading_zeros_u32(s: &[u32]) -> usize {
    let n = s.len();
    let mut i = 0usize;
    #[cfg(target_arch = "aarch64")]
    if n >= 16 && concorde_cpu::Capabilities::global().has_neon() {
        use std::arch::aarch64::*;
        let p = s.as_ptr();
        // SAFETY: `i + 16 <= n` keeps all 4-lane loads in bounds and NEON is verified.
        unsafe {
            while i + 16 <= n {
                let o0 = vorrq_u32(vld1q_u32(p.add(i)), vld1q_u32(p.add(i + 4)));
                let o1 = vorrq_u32(vld1q_u32(p.add(i + 8)), vld1q_u32(p.add(i + 12)));
                if vmaxvq_u32(vorrq_u32(o0, o1)) != 0 {
                    break;
                }
                i += 16;
            }
        }
    }
    while i < n && s[i] == 0 {
        i += 1;
    }
    i
}

impl TokBufs {
    /// Room for `n` tokens and `src` bytes of sources, untouched.
    pub fn alloc_cap(ctx: &MetalContext, n: usize, src: usize) -> Result<TokBufs, String> {
        Ok(TokBufs {
            kind: ctx.alloc_buffer(n)?,
            aux: ctx.alloc_buffer(n)?,
            lo: ctx.alloc_buffer(n)?,
            hi: ctx.alloc_buffer(n)?,
            tok_ctx: ctx.alloc_buffer(n)?,
            src: ctx.alloc_buffer(src)?,
            sym_lo: None,
            sym_hi: None,
            base_len: 0,
            prefaulted: false,
        })
    }

    pub fn alloc(ctx: &MetalContext, ex: &Expander) -> Result<TokBufs, String> {
        TokBufs::alloc_cap(ctx, ex.toks.len(), ex.src.base.len() + ex.src.ext.len())?.fit(ctx, ex)
    }

    /// The u32 columns and the byte columns, for `make_resident`.
    pub fn columns(&self) -> (Vec<&GpuBuffer<u32>>, Vec<&GpuBuffer<u8>>) {
        (vec![&self.aux, &self.lo, &self.hi, &self.tok_ctx], vec![&self.kind, &self.src])
    }

    /// Exactly the size of `ex`'s tokens, sources, and symbol tables: truncated, or allocated again (only the columns
    /// that outgrew, dropping the undersized Metal buffers BEFORE allocating replacements to avoid 2× peak RSS).
    pub fn fit(self, ctx: &MetalContext, ex: &Expander) -> Result<TokBufs, String> {
        let (n, src_len, n_syms) = (ex.toks.len(), ex.src.base.len() + ex.src.ext.len(), ex.syms.len());
        let TokBufs {
            mut kind,
            mut aux,
            mut lo,
            mut hi,
            mut tok_ctx,
            mut src,
            mut sym_lo,
            mut sym_hi,
            mut prefaulted,
            ..
        } = self;
        if kind.len() < n {
            drop((kind, aux, lo, hi, tok_ctx));
            kind = ctx.alloc_buffer(n)?;
            aux = ctx.alloc_buffer(n)?;
            lo = ctx.alloc_buffer(n)?;
            hi = ctx.alloc_buffer(n)?;
            tok_ctx = ctx.alloc_buffer(n)?;
            prefaulted = false;
        }
        if src.len() < src_len {
            drop(src);
            src = ctx.alloc_buffer(src_len)?;
            prefaulted = false;
        }
        for c in [&mut aux, &mut lo, &mut hi, &mut tok_ctx] {
            c.truncate(n);
        }
        kind.truncate(n);
        src.truncate(src_len);
        match sym_lo.as_mut() {
            Some(b) if b.len() >= n_syms => b.truncate(n_syms),
            _ => {
                drop(sym_lo.take());
                sym_lo = Some(ctx.alloc_buffer(n_syms)?);
            }
        }
        match sym_hi.as_mut() {
            Some(b) if b.len() >= n_syms => b.truncate(n_syms),
            _ => {
                drop(sym_hi.take());
                sym_hi = Some(ctx.alloc_buffer(n_syms)?);
            }
        }
        Ok(TokBufs {
            kind,
            aux,
            lo,
            hi,
            tok_ctx,
            src,
            sym_lo,
            sym_hi,
            base_len: ex.src.base.len() as u32,
            prefaulted,
        })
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
            // Skip prefaulting `b.tok_ctx`: Metal's `alloc_buffer` is zero-initialized and loaded tokens always have
            // `ctx == 0`, so `TokBufs::tasks` writes only the non-zero expansion suffix, saving 15–60 MiB of CPU
            // faults and dirty Metal pages.
            for c in [&mut b.aux, &mut b.lo, &mut b.hi] {
                touch(c.as_mut_slice(), n);
            }
            touch(b.src.as_mut_slice(), src);
            b.prefaulted = true;
            t
        })))
    }

    /// The copies that fill the buffers from `ex` (tokens, sources, and symbols must not change until they are done).
    pub fn tasks<'a>(&'a mut self, ex: &'a Expander) -> Vec<Task<'a>> {
        let delta = self.base_len.wrapping_sub(EXT_BASE);
        let no_ext = ex.src.ext.is_empty();
        let pf = self.prefaulted;
        let (n_tok, n_src, n_sym) = (self.lo.len(), self.src.len(), ex.syms.len());
        let (mut lo_t, mut hi_t, mut aux_t, mut ctx_t, mut kind_t, mut src_t, mut sym_t) =
            (vec![], vec![], vec![], vec![], vec![], vec![], vec![]);
        let (lo_p, lo_tail) = ex.toks.lo.as_slices();
        let (d_lo_p, d_lo_t) = self.lo.as_mut_slice().split_at_mut(lo_p.len());
        copy_rebase_tasks(d_lo_p, lo_p, delta, no_ext, pf, &mut lo_t);
        copy_rebase_tasks(d_lo_t, lo_tail, delta, no_ext, pf, &mut lo_t);
        let (hi_p, hi_tail) = ex.toks.hi.as_slices();
        let (d_hi_p, d_hi_t) = self.hi.as_mut_slice().split_at_mut(hi_p.len());
        copy_rebase_tasks(d_hi_p, hi_p, delta, no_ext, pf, &mut hi_t);
        copy_rebase_tasks(d_hi_t, hi_tail, delta, no_ext, pf, &mut hi_t);
        copy_plain_tasks_sized(self.aux.as_mut_slice(), &ex.toks.aux, pf, &mut aux_t);
        // Fresh `MetalContext::alloc_buffer` is guaranteed zero-initialized (`newBufferWithLength`); skip copying the
        // leading zero prefix (`0..z`, all loaded tokens) into `self.tok_ctx`.
        let ctx_z = leading_zeros_u32(&ex.toks.ctx);
        if ctx_z < n_tok {
            copy_plain_tasks_sized(&mut self.tok_ctx.as_mut_slice()[ctx_z..], &ex.toks.ctx[ctx_z..], false, &mut ctx_t);
        }
        copy_plain_tasks_sized(self.kind.as_mut_slice(), &ex.toks.kind, pf, &mut kind_t);
        let (b, e) = self.src.as_mut_slice().split_at_mut(ex.src.base.len());
        let (bp, bt) = ex.src.base.as_slices();
        let (db_p, db_t) = b.split_at_mut(bp.len());
        copy_plain_tasks_sized(db_p, bp, pf, &mut src_t);
        copy_plain_tasks_sized(db_t, bt, pf, &mut src_t);
        copy_plain_tasks_sized(e, &ex.src.ext, pf, &mut src_t);
        if let Some(slo) = self.sym_lo.as_mut() {
            copy_rebase_tasks(slo.as_mut_slice(), &ex.syms.lo, delta, no_ext, false, &mut sym_t);
        }
        if let Some(shi) = self.sym_hi.as_mut() {
            copy_rebase_tasks(shi.as_mut_slice(), &ex.syms.hi, delta, no_ext, false, &mut sym_t);
        }
        // Interleave independent Metal buffers round-robin so concurrent workers touch distinct XNU VM objects.
        interleave(vec![
            (n_tok * 4, lo_t),
            (n_tok * 4, hi_t),
            (n_tok * 4, aux_t),
            ((n_tok - ctx_z) * 4, ctx_t),
            (n_src, src_t),
            (n_tok, kind_t),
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

    #[inline]
    #[allow(clippy::mut_from_ref)]
    pub unsafe fn as_mut(&self, i: usize) -> &mut T {
        // SAFETY: caller guarantees `i` is in bounds and exclusively accessed by this worker for the reference lifetime.
        unsafe { &mut *self.0.add(i) }
    }
}

impl<T> Dst<Option<T>> {
    #[inline]
    pub unsafe fn take(&self, i: usize) -> Option<T> {
        // SAFETY: caller guarantees `i` is in bounds and exclusively owned by this worker.
        unsafe { (*self.0.add(i)).take() }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn neon_copy_rebase_matches_scalar_across_boundaries() {
        let base_len = 0x00ab_cdefu32;
        let delta = base_len.wrapping_sub(EXT_BASE);
        let mut src = vec![
            0,
            1,
            EXT_BASE - 1,
            EXT_BASE,
            EXT_BASE + 1,
            EXT_BASE + 0x12345,
            u32::MAX - 1,
            u32::MAX,
        ];
        for i in 0..37u32 {
            src.push(match i % 4 {
                0 => i * 17,
                1 => EXT_BASE + i * 31,
                2 => u32::MAX,
                _ => EXT_BASE - 1 - i,
            });
        }
        let mut dst = vec![0u32; src.len()];
        copy_rebase_slice(&mut dst, &src, delta);
        let expected: Vec<u32> = src
            .iter()
            .map(|&x| {
                let is_ext = (x >= EXT_BASE) & (x != u32::MAX);
                x.wrapping_add(if is_ext { delta } else { 0 })
            })
            .collect();
        assert_eq!(dst, expected);
    }

    #[test]
    fn wave107_tokbufs_copy_chunking_avoids_vm_object_contention_when_untouched() {
        // 8 MiB column (`2_097_152` u32s): untouched (`prefaulted == false`) keeps 1 exclusive task per VM object;
        // prefaulted (`prefaulted == true`) splits cleanly into 2 MiB chunks (`4` tasks).
        let n = 2_097_152usize;
        let src: Vec<u32> = (0..n as u32).map(|i| if i & 1 == 0 { i } else { EXT_BASE + i }).collect();
        let mut dst_fresh = vec![0u32; n];
        let mut tasks_fresh = Vec::new();
        copy_rebase_tasks(&mut dst_fresh, &src, 100u32.wrapping_sub(EXT_BASE), false, false, &mut tasks_fresh);
        assert_eq!(tasks_fresh.len(), 1, "untouched <=16 MiB column must stay on 1 exclusive worker");
        for t in tasks_fresh {
            t();
        }
        let mut dst_pf = vec![0u32; n];
        let mut tasks_pf = Vec::new();
        copy_rebase_tasks(&mut dst_pf, &src, 100u32.wrapping_sub(EXT_BASE), false, true, &mut tasks_pf);
        assert_eq!(tasks_pf.len(), 4, "prefaulted 8 MiB column should split into four 2 MiB chunks");
        for t in tasks_pf {
            t();
        }
        assert_eq!(dst_fresh, dst_pf);
        assert_eq!(dst_fresh[0], 0);
        assert_eq!(dst_fresh[1], 101);
    }

    #[test]
    fn wave121_leading_zeros_u32_neon_exact_across_lengths_and_positions() {
        for n in 0..=67usize {
            let mut buf = vec![0u32; n];
            assert_eq!(leading_zeros_u32(&buf), n, "all-zero n={n}");
            for pos in [0, 1, 15, 16, 17, 31, 32, 63, n.saturating_sub(1)] {
                if pos < n {
                    buf[pos] = 42;
                    assert_eq!(leading_zeros_u32(&buf), pos, "n={n} pos={pos}");
                    buf[pos] = 0;
                }
            }
        }
    }
}
