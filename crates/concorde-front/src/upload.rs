//! Copies into Metal buffers on several threads, started while the CPU still works on something else.
//!
//! `newBufferWithBytes` is one serial memcpy into pages that are first touched by it (about 13 ms for the 85 MB
//! the resolver and the type stages read). Here the buffers are allocated up front (untouched), the copy is cut
//! into chunks, and worker threads fill them while the main thread splices (`overlapped`); the arena columns, which
//! only exist after the splice, are filled by all threads at once (`par`).

use crate::inputs::rebase;
use concorde_expand::driver::Expander;
use concorde_gpu::{GpuBuffer, MetalContext, PendingBatch, ops};
use std::collections::VecDeque;
use std::sync::Mutex;

/// One chunk of a copy.
pub type Task<'a> = Box<dyn FnOnce() + Send + 'a>;

/// Elements per chunk.
const CHUNK: usize = 1 << 19;

/// Worker threads for copies and the splice's passes (page faults of the destination parallelize well): the cores
/// but two, at most 16 (the driver's thread count). The splice on the std graph: 8.3 ms with 8, 7.2 with 12, 6.7 with
/// 16 (medians of 5 interleaved runs, load 2-4). `CONCORDE_FRONT_WORKERS` sets it.
pub fn workers() -> usize {
    if let Some(n) = std::env::var("CONCORDE_FRONT_WORKERS").ok().and_then(|v| v.parse().ok()) {
        return n;
    }
    std::thread::available_parallelism().map_or(4, |n| n.get().saturating_sub(2)).clamp(2, 16)
}

fn drain(q: &Mutex<VecDeque<Task<'_>>>) {
    loop {
        // The guard must not live through the task (a `while let` on the lock would serialize every task).
        let t = q.lock().unwrap().pop_front();
        match t {
            Some(t) => t(),
            None => break,
        }
    }
}

/// Runs `tasks` on worker threads while `main` runs on this thread; returns after both finished.
pub fn overlapped<'a, R>(tasks: Vec<Task<'a>>, main: impl FnOnce() -> R) -> R {
    let n = workers().min(tasks.len());
    let q = Mutex::new(VecDeque::from(tasks));
    std::thread::scope(|s| {
        for _ in 0..n {
            s.spawn(|| drain(&q));
        }
        let r = main();
        // The main thread helps with what is left.
        drain(&q);
        r
    })
}

/// Runs `tasks` on all workers and this thread.
pub fn par(tasks: Vec<Task<'_>>) {
    overlapped(tasks, || ());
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

fn plain<T: Copy>(x: T) -> T {
    x
}

/// The token columns of the type stages and the sources, allocated and not yet filled.
pub struct TokBufs {
    pub kind: GpuBuffer<u8>,
    pub aux: GpuBuffer<u32>,
    pub lo: GpuBuffer<u32>,
    pub hi: GpuBuffer<u32>,
    pub tok_ctx: GpuBuffer<u32>,
    pub src: GpuBuffer<u8>,
    pub base_len: u32,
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
            base_len: 0,
        })
    }

    pub fn alloc(ctx: &MetalContext, ex: &Expander) -> Result<TokBufs, String> {
        TokBufs::alloc_cap(ctx, ex.toks.len(), ex.src.base.len() + ex.src.ext.len())?.fit(ctx, ex)
    }

    /// The u32 columns and the byte columns, for `make_resident`.
    pub fn columns(&self) -> (Vec<&GpuBuffer<u32>>, Vec<&GpuBuffer<u8>>) {
        (vec![&self.aux, &self.lo, &self.hi, &self.tok_ctx], vec![&self.kind, &self.src])
    }

    /// Exactly the size of `ex`'s tokens and sources: truncated, or allocated again if `ex` outgrew the room.
    pub fn fit(mut self, ctx: &MetalContext, ex: &Expander) -> Result<TokBufs, String> {
        let (n, src) = (ex.toks.len(), ex.src.base.len() + ex.src.ext.len());
        if self.kind.len() < n || self.src.len() < src {
            self = TokBufs::alloc_cap(ctx, n, src)?;
        }
        for c in [&mut self.aux, &mut self.lo, &mut self.hi, &mut self.tok_ctx] {
            c.truncate(n);
        }
        self.kind.truncate(n);
        self.src.truncate(src);
        self.base_len = ex.src.base.len() as u32;
        Ok(self)
    }

    /// Touches the first `n` tokens and `src` source bytes on a helper thread (during the expansion), so the copies
    /// after it do not fault the pages in.
    pub fn prefault_async(self, n: usize, src: usize) -> PrefaultToks {
        let t = SendToks(self);
        PrefaultToks(std::thread::spawn(move || {
            let mut t = t;
            let b = &mut t.0;
            touch(b.kind.as_mut_slice(), n);
            for c in [&mut b.aux, &mut b.lo, &mut b.hi, &mut b.tok_ctx] {
                touch(c.as_mut_slice(), n);
            }
            touch(b.src.as_mut_slice(), src);
            t
        }))
    }

    /// The copies that fill the buffers from `ex` (tokens and sources must not change until they are done).
    pub fn tasks<'a>(&'a mut self, ex: &'a Expander) -> Vec<Task<'a>> {
        let mut t = vec![];
        let base_len = self.base_len;
        let re = move |x: u32| rebase(x, base_len);
        copy_tasks(self.lo.as_mut_slice(), &ex.toks.lo, re, &mut t);
        copy_tasks(self.hi.as_mut_slice(), &ex.toks.hi, re, &mut t);
        copy_tasks(self.aux.as_mut_slice(), &ex.toks.aux, plain, &mut t);
        copy_tasks(self.tok_ctx.as_mut_slice(), &ex.toks.ctx, plain, &mut t);
        copy_tasks(self.kind.as_mut_slice(), &ex.toks.kind, plain, &mut t);
        let (b, e) = self.src.as_mut_slice().split_at_mut(ex.src.base.len());
        copy_tasks(b, &ex.src.base, plain, &mut t);
        copy_tasks(e, &ex.src.ext, plain, &mut t);
        t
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
fn touch<T: Copy + Default>(s: &mut [T], n: usize) {
    let step = (16384 / std::mem::size_of::<T>()).max(1);
    for i in (0..n.min(s.len())).step_by(step) {
        // SAFETY: an in-bounds element; volatile so the write is not dropped.
        unsafe { std::ptr::write_volatile(&mut s[i], T::default()) };
    }
}

struct SendToks(TokBufs);
// SAFETY: Metal buffers are thread-safe objects; the memory is only touched by one thread at a time here.
unsafe impl Send for SendToks {}

/// `TokBufs::prefault_async` running on a thread of its own.
pub struct PrefaultToks(std::thread::JoinHandle<SendToks>);

impl PrefaultToks {
    pub fn join(self) -> TokBufs {
        self.0.join().expect("prefault thread panicked").0
    }
}

/// A `Vec` whose first `n` elements are being written by tasks (`finish` after they ran).
pub struct Pending<T> {
    v: Vec<T>,
    n: usize,
}

impl<T> Pending<T> {
    pub fn finish(mut self) -> Vec<T> {
        // SAFETY: the tasks that `pending` / `pending_zero` returned wrote all `n` elements (`par` returned).
        unsafe { self.v.set_len(self.n) };
        self.v
    }
}

/// A copy of `src` with room for `cap` elements, written by chunk tasks.
pub fn pending<'a, T: Copy + Send + Sync + 'a>(src: &'a [T], cap: usize, out: &mut Vec<Task<'a>>) -> Pending<T> {
    let mut v = Vec::<T>::with_capacity(cap.max(src.len()));
    let dst = Dst(v.as_mut_ptr());
    for (i, s) in src.chunks(CHUNK).enumerate() {
        out.push(Box::new(move || {
            let dst = dst;
            // SAFETY: chunks cover disjoint ranges below `src.len() <= capacity`.
            unsafe { std::ptr::copy_nonoverlapping(s.as_ptr(), dst.0.add(i * CHUNK), s.len()) };
        }));
    }
    Pending { v, n: src.len() }
}

/// `n` zeros with room for `cap`, written by chunk tasks.
pub fn pending_zero<'a, T: Copy + Send + Sync + 'a>(n: usize, cap: usize, out: &mut Vec<Task<'a>>) -> Pending<T> {
    let mut v = Vec::<T>::with_capacity(cap.max(n));
    let dst = Dst(v.as_mut_ptr());
    for i in (0..n).step_by(CHUNK) {
        let len = CHUNK.min(n - i);
        out.push(Box::new(move || {
            let dst = dst;
            // SAFETY: as above; all-zero bytes are a valid value of the integer columns this is used for.
            unsafe { std::ptr::write_bytes(dst.0.add(i), 0, len) };
        }));
    }
    Pending { v, n }
}

/// A raw destination shared by tasks that fill disjoint parts of it.
#[derive(Clone, Copy)]
pub struct Dst<T>(pub *mut T);
unsafe impl<T> Send for Dst<T> {}
unsafe impl<T> Sync for Dst<T> {}
