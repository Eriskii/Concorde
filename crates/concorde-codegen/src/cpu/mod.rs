//! The CPU twin of the whole back end: the same stages as the GPU path (measure, scan, layout, image patch/copy,
//! emit, code-signature hashing) in Rust on `concorde-cpu`'s pool, producing byte-identical executables.
//!
//! It is the proof object for the Metal kernels (Rule 0 in `docs/ARCHITECTURE.md`: no kernel changes without a twin),
//! the fallback while the GPU boots, and for small programs it is faster than the GPU path.
//! Files: `tables` (prelude), `emit` (cg_emit), `link` (layout/image), `sha`, `reloc` (rebase fixups).

use std::os::unix::fs::OpenOptionsExt;
use std::path::Path;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
use std::time::Instant;

use concorde_cpu::{Pool, shared_pool};

use crate::ir::ModuleBuf;
use crate::macho::build_image_of;
use crate::opcodes::*;
use crate::strip::Funcs;

mod emit;
mod link;
mod reloc;
mod sha;
mod tables;

pub use sha::sha256;
use tables::Tables;

/// Finds ops that have no stencil, before code generation: a frontend can then replace the function that contains one
/// instead of failing the whole build at emit time.
pub struct StencilCheck {
    t: Tables,
}

impl Default for StencilCheck {
    fn default() -> Self {
        Self::new()
    }
}

impl StencilCheck {
    pub fn new() -> Self {
        StencilCheck { t: Tables::new() }
    }

    /// Instruction words the back end emits for `op` (0 for an op without a stencil).
    #[inline]
    pub fn op_words(&self, op: &crate::ir::Op) -> u32 {
        self.t.op_words(op)
    }

    /// Index of the first op in `ops` with no stencil (`Const`, `CopyN` and `Memcpy` are emitted without one).
    pub fn first_missing(&self, ops: &[crate::ir::Op]) -> Option<usize> {
        ops.iter().position(|op| {
            !matches!(op.code, OP_CONST | OP_COPYN | OP_MEMCPY) && self.t.stencil_id(op) == tables::NO_STENCIL
        })
    }
}

#[derive(Default, Debug, Clone)]
pub struct CpuTimes {
    /// Finding what the image keeps (`CpuBackend::dead_strip`).
    pub strip_ms: f64,
    pub image_ms: f64,
    pub measure_scan_ms: f64,
    pub layout_image_ms: f64,
    pub emit_ms: f64,
    pub sha_ms: f64,
    pub write_ms: f64,
    pub total_ms: f64,
    pub file_bytes: usize,
    pub text_bytes: usize,
    /// Functions, and those the image keeps.
    pub funcs: usize,
    pub kept_funcs: usize,
    /// Ops the back end could not emit in functions the image leaves out (op index, reason), in op order: the image does
    /// not need them, so it was written; the caller deals with their functions as with any it rejects.
    pub dead_rejects: Vec<(u32, &'static str)>,
}

/// The produced executable (word buffer, so the stages can write words directly).
pub struct CpuImage {
    words: Vec<u32>,
    len: usize,
}

impl CpuImage {
    pub fn bytes(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.words.as_ptr() as *const u8, self.len) }
    }
}

/// Where the executable goes: memory (`CpuImage`), or the output file (written from memory on the pool's threads).
enum Sink<'p> {
    Memory,
    File(&'p Path),
}

/// Writes `bytes` to a new file at `path` (mode 0755) in pieces, on the pool's threads.
fn write_file(pool: &Pool, path: &Path, bytes: &[u8]) -> Result<(), String> {
    use std::os::unix::fs::FileExt;
    // A new file every time: the kernel caches code-signature state per vnode.
    let _ = std::fs::remove_file(path);
    let f = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o755)
        .open(path)
        .map_err(|e| format!("create {}: {e}", path.display()))?;
    f.set_len(bytes.len() as u64).map_err(|e| format!("resize {}: {e}", path.display()))?;
    const PIECE: usize = 1 << 20;
    let err = std::sync::Mutex::new(None);
    par_chunks(pool, bytes.len().div_ceil(PIECE), 1, &|lo, hi| {
        for k in lo..hi {
            let at = k * PIECE;
            if let Err(e) = f.write_all_at(&bytes[at..(at + PIECE).min(bytes.len())], at as u64) {
                *err.lock().unwrap() = Some(format!("write {}: {e}", path.display()));
            }
        }
    });
    err.into_inner().unwrap().map_or(Ok(()), Err)
}

/// `&ModuleBuf` for a thread that only reads its CPU-side memory (the Metal buffers are not touched by the GPU here).
#[derive(Clone, Copy)]
struct ModRef<'a>(&'a ModuleBuf);
// SAFETY: see `ModRef`.
unsafe impl Send for ModRef<'_> {}
unsafe impl Sync for ModRef<'_> {}

const NO_STENCIL_MSG: &str = "no stencil for (opcode, type, variant)";
const NO_FIT_MSG: &str = "value does not fit its field";
const OUT_MSG: &str = "names a block of a function the image leaves out";

/// Why the CPU back end failed.
#[derive(Debug)]
pub enum CompileError {
    /// Every op it could not emit (op index, reason), in op order.
    Ops(Vec<(u32, &'static str)>),
    Other(String),
}

impl CompileError {
    /// The message `compile` has always given: the last op without a stencil, else the last op whose value does not
    /// fit (the same op and text as the GPU back end reports).
    pub fn message(&self, m: &ModuleBuf) -> String {
        match self {
            CompileError::Other(e) => e.clone(),
            CompileError::Ops(v) => {
                let pick = |why: &str| v.iter().filter(|x| x.1 == why).map(|x| x.0).max();
                let (i, why) = match pick(NO_STENCIL_MSG) {
                    Some(i) => (i, NO_STENCIL_MSG),
                    None => (pick(NO_FIT_MSG).unwrap_or(0), NO_FIT_MSG),
                };
                format!("codegen error at op {i} ({:?}): {why}", m.ops()[i as usize])
            }
        }
    }
}

pub struct CpuBackend {
    tables: Tables,
    pool: &'static Pool,
    strip: bool,
}

impl Default for CpuBackend {
    fn default() -> Self {
        Self::new()
    }
}

/// Raw pointer shared by the workers of one job; each writes a disjoint range.
#[derive(Clone, Copy)]
struct Shared(*mut u32);
unsafe impl Send for Shared {}
unsafe impl Sync for Shared {}
impl Shared {
    fn p(self) -> *mut u32 {
        self.0
    }
}

/// Run `f(lo, hi)` over `0..n` in chunks of `chunk`, distributed dynamically over the pool.
pub(crate) fn par_chunks(pool: &Pool, n: usize, chunk: usize, f: &(dyn Fn(usize, usize) + Sync)) {
    if n <= chunk || pool.threads() == 1 {
        f(0, n);
        return;
    }
    let next = AtomicUsize::new(0);
    pool.run(&|_| {
        loop {
            let lo = next.fetch_add(chunk, Ordering::Relaxed);
            if lo >= n {
                break;
            }
            f(lo, (lo + chunk).min(n));
        }
    });
}

/// Whether the block `op` names (a branch target or a landing pad), if any, is in a function the image keeps.
#[inline]
fn block_kept(fs: &Funcs, op: &crate::ir::Op, block_first: &[u32]) -> bool {
    let b = match op.code {
        OP_BR => op.a,
        OP_JMPNZ | OP_JMPZ => op.b,
        OP_JMP_EQ..=OP_JMP_SLE => op.d,
        OP_CALL | OP_CALLIND | OP_CALLEXT if op.b & !crate::ir::LPAD_CATCH != 0 => (op.b & !crate::ir::LPAD_CATCH) - 1,
        _ => return true,
    };
    block_first.get(b as usize).is_none_or(|&o| fs.keeps_op(o))
}

/// Which ops belong to functions the image keeps (`strip.rs`); every op when `funcs` is `None`.
#[derive(Clone, Copy)]
struct Kept<'a> {
    funcs: Option<&'a Funcs>,
}

impl Kept<'_> {
    /// Calls `f(i, kept)` for the ops `lo..hi` in order.
    #[inline]
    fn each(&self, lo: usize, hi: usize, mut f: impl FnMut(usize, bool)) {
        let Some(fs) = self.funcs else {
            (lo..hi).for_each(|i| f(i, true));
            return;
        };
        // The next function to start after `lo`; ops before the first function are kept.
        let mut k = fs.starts.partition_point(|&s| s as usize <= lo);
        let mut live = k == 0 || fs.live[k - 1];
        let mut next = fs.starts.get(k).map_or(usize::MAX, |&s| s as usize);
        for i in lo..hi {
            if i == next {
                live = fs.live[k];
                k += 1;
                next = fs.starts.get(k).map_or(usize::MAX, |&s| s as usize);
            }
            f(i, live);
        }
    }
}

impl CpuBackend {
    /// Words and offset of every op, and the image's code words: every op measured here, in pieces of the ops.
    fn place(&self, m: &ModuleBuf, kept: Kept<'_>) -> (Vec<u32>, Vec<u32>, u32) {
        let (ops, tab, pool) = (m.ops(), &self.tables, self.pool);
        let n = ops.len();
        let mut sizes = vec![0u32; n];
        const CH: usize = 8192;
        let nch = n.div_ceil(CH).max(1);
        // Per piece: words of all its ops, of its kept ops.
        let sums: Vec<(AtomicU32, AtomicU32)> = (0..nch).map(|_| (AtomicU32::new(0), AtomicU32::new(0))).collect();
        {
            let sp = Shared(sizes.as_mut_ptr());
            par_chunks(pool, n, CH, &|lo, hi| {
                let (mut all, mut sum) = (0u32, 0u32);
                kept.each(lo, hi, |i, live| {
                    let w = tab.op_words(&ops[i]);
                    unsafe { *sp.p().add(i) = w };
                    all += w;
                    sum += if live { w } else { 0 };
                });
                sums[lo / CH].0.store(all, Ordering::Relaxed);
                sums[lo / CH].1.store(sum, Ordering::Relaxed);
            });
        }
        let mut base = Vec::with_capacity(nch);
        let (mut acc_all, mut acc) = (0u32, 0u32);
        for (all, sum) in &sums {
            base.push((acc_all, acc));
            acc_all = acc_all.wrapping_add(all.load(Ordering::Relaxed));
            acc = acc.wrapping_add(sum.load(Ordering::Relaxed));
        }
        let mut op_off = vec![0u32; n];
        {
            let sp = Shared(op_off.as_mut_ptr());
            let sizes = &sizes;
            par_chunks(pool, n, CH, &|lo, hi| {
                let (mut all, mut a) = base[lo / CH];
                kept.each(lo, hi, |i, live| {
                    unsafe { *sp.p().add(i) = if live { a } else { all } };
                    all = all.wrapping_add(sizes[i]);
                    a = a.wrapping_add(if live { sizes[i] } else { 0 });
                });
            });
        }
        (sizes, op_off, acc)
    }

    /// `place`, by function, with the words the frontend measured (`Funcs::words`, `ModuleBuf::measured`): only the
    /// other functions' ops are measured here.
    fn place_by_function(&self, m: &ModuleBuf, fs: &Funcs) -> (Vec<u32>, Vec<u32>, u32) {
        let (ops, tab, pool) = (m.ops(), &self.tables, self.pool);
        let n = ops.len();
        let ms = m.measured.as_deref();
        let measured = |i: usize| ms.map_or(&[][..], |ms| &ms.words[..])[i - ms.map_or(0, |ms| ms.lo as usize)];
        // Ops before the first function, then each function.
        let nf = fs.starts.len();
        let pre = fs.starts.first().map_or(n, |&s| s as usize);
        let range = |r: usize| (fs.starts[r] as usize, fs.end(r, n) as usize);
        let mut words: Vec<u32> = fs.words.clone();
        let todo: Vec<u32> = (0..nf as u32).filter(|&r| words[r as usize] == u32::MAX).collect();
        {
            let wp = Shared(words.as_mut_ptr());
            par_chunks(pool, todo.len(), 16, &|lo, hi| {
                for &r in &todo[lo..hi] {
                    let (s, e) = range(r as usize);
                    let w = ops[s..e].iter().map(|op| tab.op_words(op)).sum();
                    unsafe { *wp.p().add(r as usize) = w };
                }
            });
        }
        // Each function's first word: kept ones one after the other, left-out ones where they would be with all kept.
        let pre_words: u32 = ops[..pre].iter().map(|op| tab.op_words(op)).sum();
        let mut base = Vec::with_capacity(nf);
        let (mut all, mut acc) = (pre_words, pre_words);
        for r in 0..nf {
            base.push(if fs.live[r] { acc } else { all });
            all = all.wrapping_add(words[r]);
            acc = acc.wrapping_add(if fs.live[r] { words[r] } else { 0 });
        }
        let mut sizes = vec![0u32; n];
        let mut op_off = vec![0u32; n];
        let (sp, op) = (Shared(sizes.as_mut_ptr()), Shared(op_off.as_mut_ptr()));
        let fill = |r: Option<usize>, s: usize, e: usize, mut b: u32| {
            let by_frontend = r.is_some_and(|r| fs.words[r] != u32::MAX);
            for i in s..e {
                let w = if by_frontend { measured(i) } else { tab.op_words(&ops[i]) };
                unsafe {
                    *sp.p().add(i) = w;
                    *op.p().add(i) = b;
                }
                b = b.wrapping_add(w);
            }
        };
        fill(None, 0, pre, 0);
        par_chunks(pool, nf, 64, &|lo, hi| {
            for r in lo..hi {
                let (s, e) = range(r);
                fill(Some(r), s, e, base[r]);
            }
        });
        (sizes, op_off, acc)
    }

    pub fn new() -> Self {
        Self::with_pool(shared_pool())
    }

    pub fn with_pool(pool: &'static Pool) -> Self {
        CpuBackend { tables: Tables::new(), pool, strip: false }
    }

    /// Leave out of the written image every function nothing in it refers to (`strip.rs`, as `ld -dead_strip`). Every
    /// function is still emitted and checked. Off by default: the GPU path writes every function, and the twin's
    /// output is compared with it byte for byte.
    pub fn dead_strip(mut self, on: bool) -> Self {
        self.strip = on;
        self
    }

    /// Compile `m` into an executable at `path` (identifier in the signature: the file name, as on the GPU path).
    /// An op the back end cannot emit fails it, also in a function the image leaves out.
    pub fn compile(&self, m: &ModuleBuf, path: &str) -> Result<CpuTimes, String> {
        match self.compile_collect(m, path) {
            Ok(tm) if !tm.dead_rejects.is_empty() => {
                let _ = std::fs::remove_file(path);
                Err(CompileError::Ops(tm.dead_rejects).message(m))
            }
            r => r.map_err(|e| e.message(m)),
        }
    }

    /// `compile`, but a module with ops the back end cannot emit fails with every one of them (`CompileError::Ops`),
    /// so a caller can deal with all of them before the next run.
    /// The stages write straight into the output file, mapped; it is removed if they fail.
    pub fn compile_collect(&self, m: &ModuleBuf, path: &str) -> Result<CpuTimes, CompileError> {
        let ident = Path::new(path).file_name().and_then(|s| s.to_str()).unwrap_or("concorde_out");
        let ident: String = ident.chars().take(40).collect();
        let r = self.compile_to(m, &ident, Sink::File(Path::new(path)));
        if r.is_err() {
            let _ = std::fs::remove_file(path);
        }
        r.map(|x| x.1)
    }

    /// The executable's bytes for signature identifier `ident` (an op the back end cannot emit fails it, as `compile`).
    pub fn compile_bytes(&self, m: &ModuleBuf, ident: &str) -> Result<(CpuImage, CpuTimes), String> {
        match self.compile_to(m, ident, Sink::Memory) {
            Ok((_, tm)) if !tm.dead_rejects.is_empty() => Err(CompileError::Ops(tm.dead_rejects).message(m)),
            Ok((img, tm)) => Ok((img.ok_or("no image")?, tm)),
            Err(e) => Err(e.message(m)),
        }
    }

    /// The stages, writing the executable to `sink` (the image comes back for `Sink::Memory`).
    fn compile_to(
        &self,
        m: &ModuleBuf,
        ident: &str,
        sink: Sink<'_>,
    ) -> Result<(Option<CpuImage>, CpuTimes), CompileError> {
        let mr = ModRef(m);
        let t = Instant::now();
        let funcs = self.strip.then(|| {
            let _span = concorde_cpu::trace::span("codegen: what the image keeps");
            Funcs::reachable(m)
        });
        let strip_ms = t.elapsed().as_secs_f64() * 1e3;
        let fr = funcs.as_ref();
        std::thread::scope(|s| {
            // The image template (host work, no pool) is built beside the measure pass.
            let h = s.spawn(move || {
                let mr = mr;
                let t = Instant::now();
                let _span = concorde_cpu::trace::span("codegen: image template");
                let img = build_image_of(mr.0, ident, fr);
                (img, t.elapsed().as_secs_f64() * 1e3)
            });
            let mut r = self.compile_rest(m, sink, h, fr);
            if let Ok((_, tm)) = &mut r {
                tm.strip_ms = strip_ms;
                if let Some(f) = fr {
                    tm.funcs = f.starts.len();
                    tm.kept_funcs = f.live.iter().filter(|&&l| l).count();
                }
            }
            r
        })
    }

    fn compile_rest(
        &self,
        m: &ModuleBuf,
        sink: Sink<'_>,
        image: std::thread::ScopedJoinHandle<'_, (crate::macho::Image, f64)>,
        funcs: Option<&Funcs>,
    ) -> Result<(Option<CpuImage>, CpuTimes), CompileError> {
        let t_all = Instant::now();
        let mut tm = CpuTimes::default();
        let pool = self.pool;
        let kept = Kept { funcs };

        // measure + exclusive scan. Every op is measured. An op of a function the image keeps is placed after the kept
        // ops before it; an op of one it leaves out where it would be with every function kept (only its own emit, into
        // scratch, uses that place).
        let t = Instant::now();
        let ops = m.ops();
        let n = ops.len();
        let tab = &self.tables;
        let (sizes, op_off, total) = match funcs {
            Some(fs) if fs.words.iter().any(|&w| w != u32::MAX) => self.place_by_function(m, fs),
            _ => self.place(m, kept),
        };
        tm.measure_scan_ms = t.elapsed().as_secs_f64() * 1e3;
        let (mut img, image_ms) = image.join().map_err(|_| CompileError::Other("image template panicked".into()))?;
        tm.image_ms = image_ms;

        // layout, static image
        let t = Instant::now();
        let func_first = &m.func_first_op.as_slice()[..m.n_funcs];
        let block_first = &m.block_first_op.as_slice()[..m.n_blocks];
        let entry_off = op_off.get(*func_first.get(m.entry_func as usize).unwrap_or(&0) as usize).copied().unwrap_or(0);
        let l = link::layout(total as u64, entry_off, &img);
        let file_size = l[LF_FILE_SIZE as usize] as usize;
        let mut out = vec![0u32; file_size.div_ceil(4)];
        let op = Shared(out.as_mut_ptr());
        link::image_patch(&mut img.blob, &img.patches, &l);
        {
            let blob = &img.blob;
            // Every region is copied in 64 KiB pieces.
            let mut pieces = Vec::new();
            for r in &img.regions {
                let dest = link::region_dest(r, &l);
                for off in (0..r[1] as usize).step_by(1 << 16) {
                    pieces.push((r[0] as usize + off, dest + off, (r[1] as usize - off).min(1 << 16)));
                }
            }
            par_chunks(pool, pieces.len(), 8, &|lo, hi| {
                for &(src, dst, len) in &pieces[lo..hi] {
                    unsafe {
                        std::ptr::copy_nonoverlapping(blob.as_ptr().add(src), (op.p() as *mut u8).add(dst), len & !3)
                    };
                }
            });
        }
        tm.layout_image_ms = t.elapsed().as_secs_f64() * 1e3;

        // emit: the ops of kept functions into the image, the others into scratch.
        let t = Instant::now();
        // Every op it could not emit, and whether its function is kept.
        let bad_ops: std::sync::Mutex<Vec<(u32, &'static str, bool)>> = Default::default();
        let text_words = l[LF_TEXT_WORDS as usize] as usize;
        let text_w0 = (l[LF_TEXT_OFF as usize] >> 2) as usize;
        let ctx = emit::EmitCtx { t: tab, op_off: &op_off, block_first, func_first, layout: &l };
        par_chunks(pool, n, 4096, &|lo, hi| {
            let mut scratch: Vec<u32> = Vec::new();
            kept.each(lo, hi, |i, live| {
                let w0 = op_off[i] as usize;
                let nw = sizes[i] as usize;
                let words = if live {
                    debug_assert!(w0 + nw <= text_words);
                    unsafe { std::slice::from_raw_parts_mut(op.p().add(text_w0 + w0), nw) }
                } else {
                    scratch.resize(nw.max(scratch.len()), 0);
                    &mut scratch[..nw]
                };
                let st = emit::emit_op(&ctx, &ops[i], words, l[LF_TEXT_VM as usize] + 4 * w0 as u64);
                if st.no_stencil || st.bad {
                    let why = if st.no_stencil { NO_STENCIL_MSG } else { NO_FIT_MSG };
                    bad_ops.lock().unwrap().push((i as u32, why, live));
                } else if live
                    && let Some(fs) = funcs
                    && !block_kept(fs, &ops[i], block_first)
                {
                    bad_ops.lock().unwrap().push((i as u32, OUT_MSG, live));
                }
            });
        });
        let bytes_ptr = Shared(op.p());
        reloc::apply(&img.relocs, &op_off, func_first, &l, bytes_ptr.p() as *mut u8);
        crate::unwind::apply(&img.unwind_recs, &op_off, total, &l, bytes_ptr.p() as *mut u8);
        tm.emit_ms = t.elapsed().as_secs_f64() * 1e3;

        let mut bad = bad_ops.into_inner().unwrap();
        bad.sort_unstable();
        let rejects: Vec<(u32, &'static str)> = bad.iter().map(|&(i, why, _)| (i, why)).collect();
        if bad.iter().any(|x| x.2) {
            return Err(CompileError::Ops(rejects));
        }
        // Only functions the image leaves out failed: the image is complete without them.
        tm.dead_rejects = rejects;

        // code signature: one SHA-256 per 4 KiB page of [0, signature offset)
        let t = Instant::now();
        let nslots = l[LF_NSLOTS as usize] as usize;
        let sig_off = l[LF_SIG_OFF as usize] as usize;
        let hash_base = sig_off + 20 + l[LF_HASH_OFF as usize] as usize;
        par_chunks(pool, nslots, 16, &|lo, hi| {
            for g in lo..hi {
                let start = g * 4096;
                let end = (start + 4096).min(sig_off);
                let bytes = unsafe { std::slice::from_raw_parts((bytes_ptr.p() as *mut u8).add(start), end - start) };
                let h = sha256(bytes);
                unsafe {
                    std::ptr::copy_nonoverlapping(h.as_ptr(), (bytes_ptr.p() as *mut u8).add(hash_base + 32 * g), 32)
                };
            }
        });
        tm.sha_ms = t.elapsed().as_secs_f64() * 1e3;

        tm.file_bytes = file_size;
        tm.text_bytes = text_words * 4;
        let img = CpuImage { words: out, len: file_size };
        let t = Instant::now();
        let img = match sink {
            Sink::Memory => Some(img),
            Sink::File(path) => {
                write_file(pool, path, img.bytes()).map_err(CompileError::Other)?;
                None
            }
        };
        tm.write_ms = t.elapsed().as_secs_f64() * 1e3;
        tm.total_ms = t_all.elapsed().as_secs_f64() * 1e3;
        Ok((img, tm))
    }
}
