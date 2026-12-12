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
use crate::macho::build_image;
use crate::opcodes::*;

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

    /// Index of the first op in `ops` with no stencil (`Const`, `CopyN` and `Memcpy` are emitted without one).
    pub fn first_missing(&self, ops: &[crate::ir::Op]) -> Option<usize> {
        ops.iter().position(|op| {
            !matches!(op.code, OP_CONST | OP_COPYN | OP_MEMCPY) && self.t.stencil_id(op) == tables::NO_STENCIL
        })
    }
}

#[derive(Default, Debug, Clone)]
pub struct CpuTimes {
    pub image_ms: f64,
    pub measure_scan_ms: f64,
    pub layout_image_ms: f64,
    pub emit_ms: f64,
    pub sha_ms: f64,
    pub write_ms: f64,
    pub total_ms: f64,
    pub file_bytes: usize,
    pub text_bytes: usize,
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

const NO_STENCIL_MSG: &str = "no stencil for (opcode, type, variant)";
const NO_FIT_MSG: &str = "value does not fit its field";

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

impl CpuBackend {
    pub fn new() -> Self {
        Self::with_pool(shared_pool())
    }

    pub fn with_pool(pool: &'static Pool) -> Self {
        CpuBackend { tables: Tables::new(), pool }
    }

    /// Compile `m` into an executable at `path` (identifier in the signature: the file name, as on the GPU path).
    pub fn compile(&self, m: &ModuleBuf, path: &str) -> Result<CpuTimes, String> {
        self.compile_collect(m, path).map_err(|e| e.message(m))
    }

    /// `compile`, but a module with ops the back end cannot emit fails with every one of them (`CompileError::Ops`),
    /// so a caller can deal with all of them before the next run.
    pub fn compile_collect(&self, m: &ModuleBuf, path: &str) -> Result<CpuTimes, CompileError> {
        let ident = Path::new(path).file_name().and_then(|s| s.to_str()).unwrap_or("concorde_out");
        let ident: String = ident.chars().take(40).collect();
        let (bytes, mut tm) = self.compile_bytes_collect(m, &ident)?;
        let t = Instant::now();
        let _ = std::fs::remove_file(path);
        let mut f = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o755)
            .open(path)
            .map_err(|e| CompileError::Other(e.to_string()))?;
        std::io::Write::write_all(&mut f, bytes.bytes()).map_err(|e| CompileError::Other(e.to_string()))?;
        drop(f);
        tm.write_ms = t.elapsed().as_secs_f64() * 1e3;
        tm.total_ms += tm.write_ms;
        Ok(tm)
    }

    /// The executable's bytes for signature identifier `ident`.
    pub fn compile_bytes(&self, m: &ModuleBuf, ident: &str) -> Result<(CpuImage, CpuTimes), String> {
        self.compile_bytes_collect(m, ident).map_err(|e| e.message(m))
    }

    fn compile_bytes_collect(&self, m: &ModuleBuf, ident: &str) -> Result<(CpuImage, CpuTimes), CompileError> {
        let t_all = Instant::now();
        let mut tm = CpuTimes::default();
        let pool = self.pool;
        let t = Instant::now();
        let mut img = build_image(m, ident);
        tm.image_ms = t.elapsed().as_secs_f64() * 1e3;

        // measure + exclusive scan
        let t = Instant::now();
        let ops = m.ops();
        let n = ops.len();
        let tab = &self.tables;
        let mut sizes = vec![0u32; n];
        let no_stencil = AtomicU32::new(0);
        const CH: usize = 8192;
        let nch = n.div_ceil(CH).max(1);
        let sums: Vec<AtomicU32> = (0..nch).map(|_| AtomicU32::new(0)).collect();
        {
            let sp = Shared(sizes.as_mut_ptr());
            par_chunks(pool, n, CH, &|lo, hi| {
                let mut sum = 0u32;
                let mut worst = 0u32;
                for (i, op) in ops[lo..hi].iter().enumerate() {
                    let w = tab.op_words(op);
                    let special = matches!(op.code, OP_CONST | OP_COPYN | OP_MEMCPY);
                    if !special && tab.stencil_id(op) == tables::NO_STENCIL {
                        worst = (lo + i) as u32 + 1;
                    }
                    unsafe { *sp.p().add(lo + i) = w };
                    sum += w;
                }
                no_stencil.fetch_max(worst, Ordering::Relaxed);
                sums[lo / CH].store(sum, Ordering::Relaxed);
            });
        }
        let mut base = Vec::with_capacity(nch);
        let mut acc = 0u32;
        for s in &sums {
            base.push(acc);
            acc = acc.wrapping_add(s.load(Ordering::Relaxed));
        }
        let total = acc;
        let mut op_off = vec![0u32; n];
        {
            let sp = Shared(op_off.as_mut_ptr());
            let sizes = &sizes;
            par_chunks(pool, n, CH, &|lo, hi| {
                let mut a = base[lo / CH];
                #[allow(clippy::needless_range_loop)]
                for i in lo..hi {
                    unsafe { *sp.p().add(i) = a };
                    a = a.wrapping_add(sizes[i]);
                }
            });
        }
        tm.measure_scan_ms = t.elapsed().as_secs_f64() * 1e3;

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

        // emit
        let t = Instant::now();
        let bad = AtomicU32::new(0);
        let bad_ops: std::sync::Mutex<Vec<(u32, &'static str)>> = Default::default();
        let text_words = l[LF_TEXT_WORDS as usize] as usize;
        let text_w0 = (l[LF_TEXT_OFF as usize] >> 2) as usize;
        let ctx = emit::EmitCtx { t: tab, op_off: &op_off, block_first, func_first, layout: &l };
        par_chunks(pool, n, 4096, &|lo, hi| {
            let (mut worst_ns, mut worst_bad) = (0u32, 0u32);
            for i in lo..hi {
                let w0 = op_off[i] as usize;
                let nw = sizes[i] as usize;
                debug_assert!(w0 + nw <= text_words);
                let words = unsafe { std::slice::from_raw_parts_mut(op.p().add(text_w0 + w0), nw) };
                let st = emit::emit_op(&ctx, &ops[i], words, l[LF_TEXT_VM as usize] + 4 * w0 as u64);
                if st.no_stencil {
                    worst_ns = i as u32 + 1;
                }
                if st.bad {
                    worst_bad = i as u32 + 1;
                }
                if st.no_stencil || st.bad {
                    let why = if st.no_stencil { NO_STENCIL_MSG } else { NO_FIT_MSG };
                    bad_ops.lock().unwrap().push((i as u32, why));
                }
            }
            no_stencil.fetch_max(worst_ns, Ordering::Relaxed);
            bad.fetch_max(worst_bad, Ordering::Relaxed);
        });
        let bytes_ptr = Shared(op.p());
        reloc::apply(&img.relocs, &op_off, func_first, &l, bytes_ptr.p() as *mut u8);
        crate::unwind::apply(&img.unwind_recs, &op_off, total, &l, bytes_ptr.p() as *mut u8);
        tm.emit_ms = t.elapsed().as_secs_f64() * 1e3;

        let (st0, st1) = (no_stencil.load(Ordering::Relaxed), bad.load(Ordering::Relaxed));
        if st0 != 0 || st1 != 0 {
            let mut v = bad_ops.into_inner().unwrap();
            if st0 != 0 && !v.iter().any(|&(i, _)| i == st0 - 1) {
                v.push((st0 - 1, NO_STENCIL_MSG)); // found by the measure pass
            }
            v.sort_unstable();
            return Err(CompileError::Ops(v));
        }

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
        tm.total_ms = t_all.elapsed().as_secs_f64() * 1e3;
        Ok((CpuImage { words: out, len: file_size }, tm))
    }
}
