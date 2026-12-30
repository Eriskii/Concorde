//! The whole back end: shader/pipeline setup, then one command buffer that measures, scans, lays out, emits,
//! links and signs, writing straight into the mmapped output file.

use std::path::Path;
use std::sync::atomic::{AtomicU8, AtomicU32, Ordering};
use std::sync::{Mutex, OnceLock, mpsc};
use std::time::Instant;

use concorde_gpu::{GpuBuffer, LibrarySpec, MetalContext, ensure_cap};
use objc2::runtime::ProtocolObject;
use objc2_metal::MTLComputePipelineState;

use crate::ir::{FAR_CALL_WORDS, LPAD_CATCH, ModuleBuf, Op, op_bound};
use crate::macho::plan_image_with_far;
use crate::opcodes::{
    LF_FILE_SIZE, LF_TEXT_WORDS, LF_TVARS_REL, N_LAYOUT, OP_BR, OP_BR_OVF, OP_CALL, OP_CALLEXT, OP_CALLIND, OP_COPYN,
    OP_JMP_EQ, OP_JMP_SLE, OP_JMPNZ, OP_JMPZ, OP_MEMCPY,
};
use crate::strip::Funcs;

mod stages;
use stages::{Bufs, Stage};

const CONSTS: &str = include_str!(concat!(env!("OUT_DIR"), "/cg_consts.metal"));
const PRELUDE: &str = include_str!("../../shaders/cg_prelude.metal");
const MEASURE: &str = include_str!("../../shaders/cg_measure.metal");
const EMIT: &str = include_str!("../../shaders/cg_emit.metal");
const LINK: &str = include_str!("../../shaders/cg_link.metal");
const STENCILS: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/stencils.bin"));

/// Layout parameters passed to `cg_layout` (matches `LayoutParams` in `cg_link.metal`).
#[repr(C)]
#[derive(Clone, Copy)]
struct LayoutParams {
    n_ops: u32,
    entry_func: u32,
    text_off: u32,
    ro_pad: u32,
    data_pad: u32,
    fixups_len: u32,
    hash_off: u32,
    got_size: u32, // __DATA_CONST bytes (whole pages)
    le_len: u32,   // __LINKEDIT bytes before the code signature
    n_funcs: u32,
}

/// The back end's libraries (three small ones; concorde-gpu's scan is registered by `Backend::new`), for a context to
/// build early (the driver's boot).
pub fn specs() -> Vec<LibrarySpec<'static>> {
    vec![
        LibrarySpec {
            label: "concorde-codegen/measure",
            sources: &[("cg_consts", CONSTS), ("cg_prelude", PRELUDE), ("cg_measure", MEASURE)],
            kernels: &["cg_measure"],
        },
        LibrarySpec {
            label: "concorde-codegen/emit",
            sources: &[("cg_consts", CONSTS), ("cg_prelude", PRELUDE), ("cg_emit", EMIT)],
            kernels: &["cg_emit"],
        },
        LibrarySpec {
            label: "concorde-codegen/link",
            sources: &[("cg_consts", CONSTS), ("cg_link", LINK)],
            kernels: &[
                "cg_layout",
                "cg_image_patch",
                "cg_image_copy",
                "cg_sha_pages",
                "cg_reloc",
                "cg_unwind",
                "cg_add_u32",
                "cg_mark_far",
                "cg_native_reloc_slab",
                "cg_compact_unwind_slab",
            ],
        },
    ]
}

/// Zero-copy page-aligned subslice view `buf[lo..lo + len]` (caller ensures `lo * size_of::<T>()` is page-aligned and
/// `lo + len <= buf.len()`).
fn wrap_subslice<T: Copy>(
    ctx: &MetalContext,
    buf: &GpuBuffer<T>,
    lo: usize,
    len: usize,
) -> Result<GpuBuffer<T>, String> {
    struct Keep(GpuBuffer<u8>);
    // SAFETY: the buffer is only held, never used, by the deallocator that drops it.
    unsafe impl Send for Keep {}
    impl Drop for Keep {
        fn drop(&mut self) {
            let _ = &self.0;
        }
    }
    let keep = Keep(buf.reinterpret::<u8>());
    // SAFETY: `lo` is page-aligned and `lo + len <= buf.len()`; `keep` retains the backing buffer.
    unsafe { ctx.wrap_pages(buf.as_slice().as_ptr().add(lo) as *mut T, len, keep) }
}

/// The buffer's memory that holds its first `len` elements (whole pages), wrapped as a buffer of its own without a copy;
/// `None` (bind the buffer itself) when that is most of it or Metal refuses.
fn used<T: Copy>(ctx: &MetalContext, buf: &GpuBuffer<T>, len: usize) -> Option<GpuBuffer<T>> {
    if len == 0 || len * 2 > buf.len() {
        return None;
    }
    wrap_subslice(ctx, buf, 0, len).ok()
}

#[derive(Default)]
struct Scratch {
    sizes: Option<GpuBuffer<u32>>,
    op_off: Option<GpuBuffer<u32>>,
    total: Option<GpuBuffer<u32>>,
    layout: Option<GpuBuffer<u64>>,
    status: Option<GpuBuffer<u32>>,
    op_live: Option<GpuBuffer<u32>>,
    block_head: Option<GpuBuffer<u32>>,
    far_bits: Option<GpuBuffer<u32>>,
    imgbuf: Option<GpuBuffer<u8>>,
    outbuf: Option<GpuBuffer<u8>>,
    c_ops: Option<GpuBuffer<Op>>,
    c_func_first: Option<GpuBuffer<u32>>,
    c_block_first: Option<GpuBuffer<u32>>,
    raw_a64: Option<GpuBuffer<u32>>,
}

/// `&ModuleBuf` for a scoped thread reading only its CPU-side memory before GPU dispatch.
#[derive(Clone, Copy)]
struct ModRef<'a>(&'a ModuleBuf);
// SAFETY: `build_image_with_far` only reads CPU-side slices while no GPU batch accesses `m`.
unsafe impl Send for ModRef<'_> {}
unsafe impl Sync for ModRef<'_> {}

// SAFETY: `Scratch` is exclusively accessed under `Backend::scratch`, held until the GPU batch completes.
unsafe impl Send for Scratch {}

pub struct Backend {
    stencils: GpuBuffer<u8>,
    /// The most steps one `cg_emit` thread takes for a stencil (`stages::stencil_steps`).
    stencil_steps: u64,
    far_threshold: u32,
    /// Per-command-buffer GPU worst-case budget (ms) before splitting giant binaries across pipelined command buffers.
    chunk_target_ms: f64,
    scratch: Mutex<Scratch>,
}

// SAFETY: `stencils` is read-only after construction and `scratch` is mutex-guarded across GPU completion.
unsafe impl Send for Backend {}
unsafe impl Sync for Backend {}

impl Drop for Backend {
    fn drop(&mut self) {
        let sc = std::mem::take(self.scratch.get_mut().unwrap_or_else(|e| e.into_inner()));
        if sc.outbuf.is_none() && sc.imgbuf.is_none() {
            return;
        }
        static REAPER: OnceLock<Mutex<mpsc::Sender<Scratch>>> = OnceLock::new();
        let tx = REAPER.get_or_init(|| {
            let (tx, rx) = mpsc::channel::<Scratch>();
            let _ = std::thread::Builder::new().name("concorde-cg-reaper".into()).spawn(move || {
                concorde_cpu::Qos::Utility.set_current();
                for dead in rx {
                    drop(dead);
                }
            });
            Mutex::new(tx)
        });
        let _ = tx.lock().ok().and_then(|s| s.send(sc).ok());
    }
}

#[derive(Default, Debug, Clone)]
pub struct SetupTimes {
    /// Declaring and building all kernels (concorde-gpu compiles libraries, then pipelines, in parallel).
    pub shaders_ms: f64,
    pub stencil_upload_ms: f64,
    /// Per-library and per-pipeline compile times from concorde-gpu.
    pub report: String,
}

#[derive(Default, Debug, Clone)]
pub struct CompileTimes {
    /// The command buffer's worst case by construction (`stages::worst_ms`), not a measurement.
    pub worst_ms: f64,
    pub image_ms: f64,
    pub file_ms: f64,
    pub buffers_ms: f64,
    pub encode_ms: f64,
    /// `commit` until the GPU is done, on the CPU clock.
    pub gpu_wall_ms: f64,
    /// Hardware GPU execution time.
    pub gpu_busy_ms: f64,
    pub finish_ms: f64,
    pub touch_ms: f64,
    pub total_ms: f64,
    pub file_bytes: usize,
    pub text_bytes: usize,
}

const MY_KERNELS: [&str; 10] = [
    "cg_measure",
    "cg_mark_far",
    "cg_emit",
    "cg_layout",
    "cg_image_patch",
    "cg_image_copy",
    "cg_sha_pages",
    "cg_reloc",
    "cg_unwind",
    "cg_add_u32",
];

fn tg(p: &ProtocolObject<dyn MTLComputePipelineState>) -> usize {
    p.maxTotalThreadsPerThreadgroup().min(256)
}

fn set_bits(bits: &mut [u32], lo: usize, hi: usize) {
    if lo >= hi {
        return;
    }
    let (w0, b0) = (lo >> 5, lo & 31);
    let (w1, b1) = ((hi - 1) >> 5, (hi - 1) & 31);
    if w0 == w1 {
        bits[w0] |= (u32::MAX << b0) & (u32::MAX >> (31 - b1));
    } else {
        bits[w0] |= u32::MAX << b0;
        bits[w0 + 1..w1].fill(u32::MAX);
        bits[w1] |= u32::MAX >> (31 - b1);
    }
}

/// Total ops kept by `fs` (the pre-function prefix plus every live function).
fn count_live_ops(n: usize, fs: &Funcs) -> usize {
    let pre = fs.starts.first().map_or(n, |&s| (s as usize).min(n));
    let mut live = pre;
    for (r, &is_live) in fs.live.iter().enumerate() {
        if is_live {
            live += (fs.end(r, n) as usize).saturating_sub(fs.starts[r] as usize);
        }
    }
    live
}

#[inline]
fn set_bit(bits: &mut [u32], idx: usize) {
    bits[idx >> 5] |= 1u32 << (idx & 31);
}

use crate::ir::is_near_call;

#[inline(always)]
fn visit_op_bh(op: &Op, n: usize, orig_blocks: &[u32], acc: &mut (u64, u32, u64, u64), mut mark: impl FnMut(usize)) {
    acc.0 += op_bound(op) as u64;
    if op.code == OP_COPYN || op.code == OP_MEMCPY {
        let cw = crate::ir::copy_words(op.b);
        acc.1 = acc.1.max(cw);
        acc.2 += cw as u64;
    } else if is_near_call(op) {
        acc.3 += 1;
    }
    if let Some(bid) = crate::cpu::named_block(op)
        && let Some(&t) = orig_blocks.get(bid as usize)
        && (t as usize) < n
    {
        mark(t as usize);
    }
}

#[inline(always)]
unsafe fn mark_bh_atomic(bh_base: usize, idx: usize) {
    // SAFETY: `bh_base` points to an exclusively-borrowed `u32` slice with `idx < n`.
    unsafe {
        AtomicU32::from_ptr((bh_base as *mut u32).add(idx >> 5)).fetch_or(1u32 << (idx & 31), Ordering::Relaxed);
    }
}

fn merge_scan_acc(partials: Vec<(u64, u32, u64, u64)>) -> (u64, u32, u64, u64) {
    partials.into_iter().fold((0, 0, 0, 0), |a, p| (a.0 + p.0, a.1.max(p.1), a.2 + p.2, a.3 + p.3))
}

/// Scans `slice` (from a module of `n` ops), setting block-head bits in `bh` and accumulating
/// `(bound_words, max_copy, copy_chunks, near_calls)`.
fn scan_ops_bh(slice: &[Op], n: usize, orig_blocks: &[u32], bh: &mut [u32], acc: &mut (u64, u32, u64, u64)) {
    for op in slice {
        visit_op_bh(op, n, orig_blocks, acc, |idx| set_bit(bh, idx));
    }
}

/// Parallel version of `scan_ops_bh` over all `ops[..n]` when `n >= 65_536` (setting `bh` atomically via relaxed
/// `fetch_or`), falling back to serial `scan_ops_bh` for smaller modules.
fn scan_all_ops_bh(ops: &[Op], orig_blocks: &[u32], bh: &mut [u32]) -> (u64, u32, u64, u64) {
    let n = ops.len();
    const CHUNK: usize = 32_768;
    let pool = concorde_cpu::shared_pool();
    if n < 65_536 || pool.threads() <= 1 {
        let mut acc = (0u64, 0u32, 0u64, 0u64);
        scan_ops_bh(ops, n, orig_blocks, bh, &mut acc);
        return acc;
    }
    let n_chunks = n.div_ceil(CHUNK);
    let mut partials = vec![(0u64, 0u32, 0u64, 0u64); n_chunks];
    let (bh_base, part_base) = (bh.as_mut_ptr() as usize, partials.as_mut_ptr() as usize);
    crate::cpu::par_chunks(pool, n_chunks, 1, &|lo_c, hi_c| {
        for c in lo_c..hi_c {
            let lo = c * CHUNK;
            let hi = (lo + CHUNK).min(n);
            let mut acc = (0u64, 0u32, 0u64, 0u64);
            for op in &ops[lo..hi] {
                visit_op_bh(op, n, orig_blocks, &mut acc, |idx| unsafe { mark_bh_atomic(bh_base, idx) });
            }
            // SAFETY: chunk `c` is uniquely owned by this worker.
            unsafe { *(part_base as *mut (u64, u32, u64, u64)).add(c) = acc };
        }
    });
    merge_scan_acc(partials)
}

/// Fills the 1-bit-per-op `op_live` mask and `block_head` bitset (from live ops' branch/landing-pad targets and live
/// function starts) and returns tight live `(bound_words, max_copy, total_copy_chunks, near_calls)`.
fn fill_live_bits(m: &ModuleBuf, fs: &Funcs, bits: &mut [u32], bh: &mut [u32]) -> (u64, u32, u64, u64) {
    let ops = m.ops();
    let n = ops.len();
    let orig_blocks = &m.block_first_op.as_slice()[..m.n_blocks];
    bits.fill(0);
    bh.fill(0);
    if n > 0 {
        bh[0] |= 1;
    }
    let pre = fs.starts.first().map_or(n, |&s| (s as usize).min(n));
    set_bits(bits, 0, pre);
    for (r, &live) in fs.live.iter().enumerate() {
        if live {
            set_bits(bits, fs.starts[r] as usize, fs.end(r, n) as usize);
        }
    }
    let ffo = &m.func_first_op.as_slice()[..m.n_funcs];
    if fs.of_id.len() == m.n_funcs {
        for (&o, &r) in ffo.iter().zip(&fs.of_id) {
            if (o as usize) < n && (r == u32::MAX || fs.live[r as usize]) {
                set_bit(bh, o as usize);
            }
        }
    } else {
        for &o in ffo {
            if (o as usize) < n && fs.holder(o).is_none_or(|r| fs.live[r]) {
                set_bit(bh, o as usize);
            }
        }
    }
    const CHUNK: usize = 32_768; // exact multiple of 32 ops (1024 `bits` words)
    let pool = concorde_cpu::shared_pool();
    if n < 65_536 || pool.threads() <= 1 {
        let mut acc = (0u64, 0u32, 0u64, 0u64);
        scan_ops_bh(&ops[..pre], n, orig_blocks, bh, &mut acc);
        for (r, &live) in fs.live.iter().enumerate() {
            if live {
                let lo = fs.starts[r] as usize;
                let hi = fs.end(r, n) as usize;
                if lo < hi {
                    scan_ops_bh(&ops[lo..hi], n, orig_blocks, bh, &mut acc);
                }
            }
        }
        return acc;
    }
    let n_chunks = n.div_ceil(CHUNK);
    let mut partials = vec![(0u64, 0u32, 0u64, 0u64); n_chunks];
    let (bh_base, part_base) = (bh.as_mut_ptr() as usize, partials.as_mut_ptr() as usize);
    crate::cpu::par_chunks(pool, n_chunks, 1, &|lo_c, hi_c| {
        for c in lo_c..hi_c {
            let lo = c * CHUNK;
            let hi = (lo + CHUNK).min(n);
            let w_lo = lo >> 5;
            let w_hi = hi.div_ceil(32);
            let mut acc = (0u64, 0u32, 0u64, 0u64);
            let mut visit = |op: &Op| {
                visit_op_bh(op, n, orig_blocks, &mut acc, |idx| unsafe { mark_bh_atomic(bh_base, idx) });
            };
            for (wi, &word) in bits[w_lo..w_hi].iter().enumerate() {
                let base = (w_lo + wi) << 5;
                if word == u32::MAX {
                    for op in &ops[base..(base + 32).min(hi)] {
                        visit(op);
                    }
                } else {
                    let mut mask = word;
                    while mask != 0 {
                        let idx = base + mask.trailing_zeros() as usize;
                        mask &= mask - 1;
                        if idx < hi {
                            visit(&ops[idx]);
                        }
                    }
                }
            }
            // SAFETY: chunk `c` is uniquely owned by this worker.
            unsafe { *(part_base as *mut (u64, u32, u64, u64)).add(c) = acc };
        }
    });
    merge_scan_acc(partials)
}

#[inline]
fn branch_block_mut(op: &mut Op) -> Option<&mut u32> {
    match op.code {
        OP_BR => Some(&mut op.a),
        OP_JMPNZ | OP_JMPZ | OP_BR_OVF => Some(&mut op.b),
        OP_JMP_EQ..=OP_JMP_SLE => Some(&mut op.d),
        _ => None,
    }
}

/// Maps original op indices in `0..=m.n_ops` to compacted op indices in `0..=live_ops` (and back on error).
struct CompactMap {
    /// Sorted, non-overlapping kept spans `(orig_lo, orig_hi, comp_lo)`.
    spans: Vec<(u32, u32, u32)>,
    live_ops: u32,
}

impl CompactMap {
    #[inline]
    fn map_op(&self, orig: u32) -> u32 {
        let idx = self.spans.partition_point(|s| s.1 <= orig);
        match self.spans.get(idx) {
            Some(&(lo, _, clo)) if orig >= lo => clo + (orig - lo),
            Some(&(_, _, clo)) => clo,
            None => self.live_ops,
        }
    }

    /// Cursor-hinted twin of [`Self::map_op`]: resolves monotonic unwind/symbol op streams in O(1) per record.
    #[inline]
    fn map_op_hint(&self, orig: u32, hint: &mut usize) -> u32 {
        let h = *hint;
        if let Some(&(lo, hi, clo)) = self.spans.get(h) {
            if orig >= lo && orig < hi {
                return clo + (orig - lo);
            }
            if orig >= hi {
                if let Some(&(lo2, hi2, clo2)) = self.spans.get(h + 1) {
                    if orig < hi2 {
                        *hint = h + 1;
                        return if orig >= lo2 { clo2 + (orig - lo2) } else { clo2 };
                    }
                } else {
                    return self.live_ops;
                }
            }
        }
        let idx = self.spans.partition_point(|s| s.1 <= orig);
        *hint = idx;
        match self.spans.get(idx) {
            Some(&(lo, _, clo)) if orig >= lo => clo + (orig - lo),
            Some(&(_, _, clo)) => clo,
            None => self.live_ops,
        }
    }

    fn orig_of(&self, comp: u32) -> u32 {
        let idx = self.spans.partition_point(|s| s.2 + (s.1 - s.0) <= comp);
        match self.spans.get(idx) {
            Some(&(lo, _, clo)) => lo + (comp - clo),
            None => comp,
        }
    }

    #[inline]
    fn map_live_op(&self, orig: u32) -> Option<u32> {
        let idx = self.spans.partition_point(|s| s.1 <= orig);
        match self.spans.get(idx) {
            Some(&(lo, hi, clo)) if orig >= lo && orig < hi => Some(clo + (orig - lo)),
            _ => None,
        }
    }
}

#[derive(Default)]
struct CompactStats {
    bound_words: u64,
    max_copy: u32,
    copy_chunks: u64,
    near_calls: u64,
    blocks: Vec<u32>,
    branch_ops: Vec<u32>,
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn compact_span(
    ops: &[Op],
    orig_blocks: &[u32],
    cmap: &CompactMap,
    live_ops: usize,
    lo: u32,
    hi: u32,
    clo: u32,
    dst: &mut [Op],
    stats: &mut CompactStats,
    record_branch_ops: bool,
    mut mark_bh: impl FnMut(usize),
) {
    let n = ops.len() as u32;
    dst.copy_from_slice(&ops[lo as usize..hi as usize]);
    for (j, op) in dst.iter_mut().enumerate() {
        stats.bound_words += op_bound(op) as u64;
        if op.code == OP_COPYN || op.code == OP_MEMCPY {
            let cw = crate::ir::copy_words(op.b);
            stats.max_copy = stats.max_copy.max(cw);
            stats.copy_chunks += cw as u64;
        } else if is_near_call(op) {
            stats.near_calls += 1;
        }
        if let Some(slot) = branch_block_mut(op) {
            let bid = *slot as usize;
            if bid >= orig_blocks.len() {
                *slot = u32::MAX;
            } else {
                let orig_o = orig_blocks[bid];
                let comp_o = if orig_o >= n {
                    u32::MAX
                } else if orig_o >= lo && orig_o < hi {
                    let co = clo + (orig_o - lo);
                    if (co as usize) < live_ops {
                        mark_bh(co as usize);
                    }
                    co
                } else {
                    if let Some(co) = cmap.map_live_op(orig_o)
                        && (co as usize) < live_ops
                    {
                        mark_bh(co as usize);
                    }
                    cmap.map_op(orig_o)
                };
                let nb = stats.blocks.len() as u32;
                stats.blocks.push(comp_o);
                if record_branch_ops {
                    stats.branch_ops.push(clo + j as u32);
                }
                *slot = nb;
            }
        } else if matches!(op.code, OP_CALL | OP_CALLIND | OP_CALLEXT) && op.b & !LPAD_CATCH != 0 {
            let bid = ((op.b & !LPAD_CATCH) - 1) as usize;
            if let Some(&orig_o) = orig_blocks.get(bid) {
                let comp_o = if orig_o >= lo && orig_o < hi {
                    Some(clo + (orig_o - lo))
                } else {
                    cmap.map_live_op(orig_o)
                };
                if let Some(co) = comp_o
                    && (co as usize) < live_ops
                {
                    mark_bh(co as usize);
                }
            }
        }
    }
}

/// Compacts the kept prefix and live functions of `m` into `c_ops[..live_ops]`, remaps function starts into
/// `c_func_first[..m.n_funcs]` and live branch targets into a dense `c_blocks` vector, fills `bh` (1-bit-per-op
/// `block_head` bitset for store-to-load forwarding in O(live) with zero dead-block scans), and computes tight
/// `(bound_words, max_copy, total_copy_chunks, near_calls)`.
fn compact_live(
    m: &ModuleBuf,
    fs: &Funcs,
    live_ops: usize,
    c_ops: &mut [Op],
    c_func_first: &mut [u32],
    bh: &mut [u32],
) -> (CompactMap, Vec<u32>, u64, u32, u64, u64) {
    let ops = m.ops();
    let n = ops.len();
    bh.fill(0);
    if live_ops > 0 {
        bh[0] |= 1;
    }
    let pre = fs.starts.first().map_or(n, |&s| (s as usize).min(n)) as u32;
    let mut spans = Vec::with_capacity(fs.live.len().min(live_ops) + 1);
    let mut func_comp_start = Vec::with_capacity(fs.starts.len());
    let mut cur = 0u32;
    if pre > 0 {
        spans.push((0, pre, 0));
        cur = pre;
    }
    for (r, &live) in fs.live.iter().enumerate() {
        func_comp_start.push(cur);
        if live {
            let lo = fs.starts[r];
            let hi = fs.end(r, n);
            if lo < hi {
                spans.push((lo, hi, cur));
                cur += hi - lo;
            }
        }
    }
    debug_assert_eq!(cur as usize, live_ops);
    let cmap = CompactMap { spans, live_ops: cur };

    let orig_blocks = &m.block_first_op.as_slice()[..m.n_blocks];
    let (c_blocks, bound_words, max_copy, copy_chunks, near_calls) = if live_ops >= 65_536 && cmap.spans.len() >= 128 {
        const SPANS_CHUNK: usize = 256;
        let pool = concorde_cpu::shared_pool();
        let n_chunks = cmap.spans.len().div_ceil(SPANS_CHUNK);
        let mut chunks: Vec<CompactStats> = (0..n_chunks).map(|_| CompactStats::default()).collect();
        let (c_ops_base, bh_base, chunks_base) =
            (c_ops.as_mut_ptr() as usize, bh.as_mut_ptr() as usize, chunks.as_mut_ptr() as usize);
        crate::cpu::par_chunks(pool, n_chunks, 1, &|lo_c, hi_c| {
            for c in lo_c..hi_c {
                let s_lo = c * SPANS_CHUNK;
                let s_hi = (s_lo + SPANS_CHUNK).min(cmap.spans.len());
                let mut stats = CompactStats::default();
                for &(lo, hi, clo) in &cmap.spans[s_lo..s_hi] {
                    // SAFETY: `cmap.spans` ranges `[clo..clo + (hi - lo))` are strictly disjoint across spans.
                    let dst = unsafe {
                        std::slice::from_raw_parts_mut((c_ops_base as *mut Op).add(clo as usize), (hi - lo) as usize)
                    };
                    compact_span(ops, orig_blocks, &cmap, live_ops, lo, hi, clo, dst, &mut stats, true, |idx| {
                        // SAFETY: `bh` is `u32`-aligned, exclusively borrowed during `par_chunks`, and `idx < live_ops`.
                        unsafe {
                            AtomicU32::from_ptr((bh_base as *mut u32).add(idx >> 5))
                                .fetch_or(1u32 << (idx & 31), Ordering::Relaxed);
                        }
                    });
                }
                // SAFETY: chunk index `c` is uniquely owned by this worker.
                unsafe { *(chunks_base as *mut CompactStats).add(c) = stats };
            }
        });
        let (mut bound_words, mut max_copy, mut copy_chunks, mut near_calls) = (0u64, 0u32, 0u64, 0u64);
        let mut block_bases = Vec::with_capacity(n_chunks);
        let mut total_blocks = 0usize;
        for ch in &chunks {
            bound_words += ch.bound_words;
            max_copy = max_copy.max(ch.max_copy);
            copy_chunks += ch.copy_chunks;
            near_calls += ch.near_calls;
            block_bases.push(total_blocks as u32);
            total_blocks += ch.blocks.len();
        }
        let mut c_blocks = vec![0u32; total_blocks];
        let c_blocks_base = c_blocks.as_mut_ptr() as usize;
        crate::cpu::par_chunks(pool, n_chunks, 4, &|lo_c, hi_c| {
            for c in lo_c..hi_c {
                let (ch, base) = (&chunks[c], block_bases[c]);
                if !ch.blocks.is_empty() {
                    // SAFETY: `[base..base + ch.blocks.len())` is disjoint across chunks.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            ch.blocks.as_ptr(),
                            (c_blocks_base as *mut u32).add(base as usize),
                            ch.blocks.len(),
                        );
                    }
                }
                if base != 0 {
                    for &op_idx in &ch.branch_ops {
                        // SAFETY: every `op_idx` belongs exclusively to chunk `c`'s spans.
                        unsafe {
                            let op = &mut *(c_ops_base as *mut Op).add(op_idx as usize);
                            *branch_block_mut(op).unwrap() += base;
                        }
                    }
                }
            }
        });
        (c_blocks, bound_words, max_copy, copy_chunks, near_calls)
    } else {
        let mut stats = CompactStats { blocks: Vec::with_capacity(live_ops / 4), ..Default::default() };
        for &(lo, hi, clo) in &cmap.spans {
            let dst = &mut c_ops[clo as usize..clo as usize + (hi - lo) as usize];
            compact_span(ops, orig_blocks, &cmap, live_ops, lo, hi, clo, dst, &mut stats, false, |idx| {
                set_bit(bh, idx);
            });
        }
        (stats.blocks, stats.bound_words, stats.max_copy, stats.copy_chunks, stats.near_calls)
    };

    let ffo = &m.func_first_op.as_slice()[..m.n_funcs];
    if fs.of_id.len() == m.n_funcs {
        for ((dst, &orig_o), &r) in c_func_first[..m.n_funcs].iter_mut().zip(ffo).zip(&fs.of_id) {
            *dst = if orig_o >= n as u32 {
                u32::MAX
            } else if r == u32::MAX {
                if (orig_o as usize) < live_ops {
                    set_bit(bh, orig_o as usize);
                }
                orig_o
            } else {
                let r = r as usize;
                if fs.live[r] {
                    let co = func_comp_start[r] + (orig_o - fs.starts[r]);
                    if (co as usize) < live_ops {
                        set_bit(bh, co as usize);
                    }
                    co
                } else {
                    func_comp_start[r]
                }
            };
        }
    } else {
        for (dst, &orig_o) in c_func_first[..m.n_funcs].iter_mut().zip(ffo) {
            if orig_o >= n as u32 {
                *dst = u32::MAX;
            } else {
                if let Some(co) = cmap.map_live_op(orig_o)
                    && (co as usize) < live_ops
                {
                    set_bit(bh, co as usize);
                }
                *dst = cmap.map_op(orig_o);
            }
        }
    }
    (cmap, c_blocks, bound_words, max_copy, copy_chunks, near_calls)
}

impl Backend {
    /// Declare and build the kernels (three small libraries plus concorde-gpu's scan, compiled concurrently by
    /// concorde-gpu) and upload the stencil table. `salt` renames every kernel, which defeats Metal's on-disk shader
    /// cache (a comment-only change does not); used to measure cold compiles.
    pub fn new(ctx: &mut MetalContext, salt: Option<&str>) -> Result<(Self, SetupTimes), String> {
        let t0 = Instant::now();
        if let Some(salt) = salt {
            ctx.set_source_salt(Some(salt.to_string()));
        }
        ctx.declare_libraries(&specs())?;
        concorde_gpu::scan::register(ctx)?;
        let mut all: Vec<&str> = MY_KERNELS.to_vec();
        all.extend(["scan_u32_blocks", "scan_u32_add_offsets", "ops_fill_u32"]);
        ctx.prewarm(&all)?;
        let shaders_ms = t0.elapsed().as_secs_f64() * 1e3;
        let t = Instant::now();
        let stencils = ctx.upload_slice(STENCILS)?;
        let stencil_upload_ms = t.elapsed().as_secs_f64() * 1e3;
        Ok((
            Backend {
                stencils,
                stencil_steps: stages::stencil_steps(STENCILS),
                far_threshold: FAR_CALL_WORDS,
                chunk_target_ms: 35.0,
                scratch: Mutex::default(),
            },
            SetupTimes { shaders_ms, stencil_upload_ms, report: ctx.report() },
        ))
    }

    /// Code-size threshold (in 32-bit instruction words) at or above which near direct calls (`OP_CALL`/`OP_TAILCALL`
    /// with `flags & 7 == 0`) are promoted to far `adrp`/`add`/`blr` (`sub = 1`). Defaults to `FAR_CALL_WORDS` (128 MiB).
    pub fn far_call_threshold(mut self, words: u32) -> Self {
        self.far_threshold = words.max(1);
        self
    }

    /// Per-command-buffer worst-case GPU budget (ms) before splitting giant binaries across pipelined command buffers.
    /// Defaults to `35.0` ms (well under `concorde_gpu::safety::TARGET_MS = 50.0` ms).
    pub fn chunk_budget_ms(mut self, ms: f64) -> Self {
        self.chunk_target_ms = ms.clamp(0.05, concorde_gpu::safety::TARGET_MS);
        self
    }

    /// Exclusive prefix scan of `sizes[..n_scan]` into `op_off[..n_scan]` and `total[0]`, automatically splitting
    /// across page-aligned GPU chunks + `cg_add_u32` whenever a single scan would exceed `budget`.
    #[allow(clippy::too_many_arguments)]
    fn encode_scan_chunked(
        &self,
        ctx: &MetalContext,
        sizes: &GpuBuffer<u32>,
        op_off: &GpuBuffer<u32>,
        total: &mut GpuBuffer<u32>,
        n_scan: usize,
        budget: f64,
        pending: &mut Vec<concorde_gpu::PendingBatch>,
        gpu_busy_ms: &mut f64,
        gpu_wall_ms: &mut f64,
        max_cb_ms: &mut f64,
    ) -> Result<(), String> {
        let scan_ms = stages::steps_ms(n_scan as u64 * 3, 9);
        if scan_ms <= budget {
            concorde_gpu::safety::check_budget("cg_scan", scan_ms)?;
            *max_cb_ms = (*max_cb_ms).max(scan_ms);
            let b = ctx.begin_batch()?;
            concorde_gpu::scan::encode_scan_u32_total(ctx, &b, sizes, op_off, total, n_scan)?;
            pending.push(b.commit());
            return Ok(());
        }
        let t_w = Instant::now();
        for p in pending.drain(..) {
            *gpu_busy_ms += p.wait()?;
        }
        *gpu_wall_ms += t_w.elapsed().as_secs_f64() * 1e3;

        let elem_per_page = (concorde_cpu::page_size() / 4).max(1);
        let s_cap = (stages::chunk_cap(budget, 3, 9) / elem_per_page).max(1) * elem_per_page;
        let mut scan_pending = Vec::new();
        let res: Result<(), String> = (|| {
            let mut lo = 0usize;
            while lo < n_scan {
                let hi = (lo + s_cap).min(n_scan);
                let cb_ms = stages::steps_ms((hi - lo) as u64 * 3, 9);
                concorde_gpu::safety::check_budget("cg_scan", cb_ms)?;
                *max_cb_ms = (*max_cb_ms).max(cb_ms);
                let s_view = wrap_subslice(ctx, sizes, lo, hi - lo)?;
                let o_view = wrap_subslice(ctx, op_off, lo, hi - lo)?;
                let ct = ctx.alloc_buffer::<u32>(1)?;
                let b = ctx.begin_batch()?;
                concorde_gpu::scan::encode_scan_u32_total(ctx, &b, &s_view, &o_view, &ct, hi - lo)?;
                scan_pending.push((lo, hi, ct, s_view, o_view, b.commit()));
                lo = hi;
            }
            Ok(())
        })();
        if let Err(e) = res {
            for (_, _, _, _, _, p) in scan_pending {
                let _ = p.wait();
            }
            return Err(e);
        }
        let t_w = Instant::now();
        let mut chunks = Vec::with_capacity(scan_pending.len());
        for (lo, hi, ct, _s_view, _o_view, p) in scan_pending {
            *gpu_busy_ms += p.wait()?;
            chunks.push((lo, hi, ct.as_slice()[0]));
        }
        *gpu_wall_ms += t_w.elapsed().as_secs_f64() * 1e3;

        let mut acc = 0u32;
        let a_cap = stages::chunk_cap(budget, 2, 2);
        for (lo, hi, sum) in chunks {
            let prefix = acc;
            acc = acc.wrapping_add(sum);
            if prefix != 0 {
                let mut p_lo = lo;
                while p_lo < hi {
                    let p_hi = (p_lo + a_cap).min(hi);
                    let cb_ms = stages::steps_ms((p_hi - p_lo) as u64 * 2, 2);
                    concorde_gpu::safety::check_budget("cg_add_u32", cb_ms)?;
                    *max_cb_ms = (*max_cb_ms).max(cb_ms);
                    let b = ctx.begin_batch()?;
                    self.encode_add_u32_range(ctx, op_off, p_hi, p_lo, p_hi - p_lo, prefix, &b);
                    pending.push(b.commit());
                    p_lo = p_hi;
                }
            }
        }
        total.as_mut_slice()[0] = acc;
        Ok(())
    }

    /// Chunked `cg_measure` + `encode_scan_chunked` across command buffers capped at `budget` ms.
    #[allow(clippy::too_many_arguments)]
    fn encode_measure_scan_chunked(
        &self,
        ctx: &MetalContext,
        ops: &GpuBuffer<Op>,
        sizes: &GpuBuffer<u32>,
        op_off: &GpuBuffer<u32>,
        total: &mut GpuBuffer<u32>,
        status: &GpuBuffer<u32>,
        op_live: &GpuBuffer<u32>,
        block_head: &GpuBuffer<u32>,
        block_first: &GpuBuffer<u32>,
        far_bits: &GpuBuffer<u32>,
        n_ops: usize,
        n_scan: usize,
        n_blocks: usize,
        strip: bool,
        far_mode: u32,
        budget: f64,
        pending: &mut Vec<concorde_gpu::PendingBatch>,
        gpu_busy_ms: &mut f64,
        gpu_wall_ms: &mut f64,
        max_cb_ms: &mut f64,
    ) -> Result<(), String> {
        let m_cap = stages::chunk_cap(budget, 6, 6);
        let mut lo = 0usize;
        while lo < n_ops {
            let hi = (lo + m_cap).min(n_ops);
            let cb_ms = stages::steps_ms((hi - lo) as u64 * 6, 6);
            concorde_gpu::safety::check_budget("cg_measure", cb_ms)?;
            *max_cb_ms = (*max_cb_ms).max(cb_ms);
            let b = ctx.begin_batch()?;
            self.encode_measure_range(
                ctx,
                ops,
                sizes,
                status,
                op_live,
                block_head,
                block_first,
                far_bits,
                n_ops,
                n_blocks,
                strip,
                far_mode,
                lo,
                hi - lo,
                &b,
            );
            pending.push(b.commit());
            lo = hi;
        }
        self.encode_scan_chunked(ctx, sizes, op_off, total, n_scan, budget, pending, gpu_busy_ms, gpu_wall_ms, max_cb_ms)
    }

    /// Compile `m` into an executable at `path`, keeping every function. One command buffer, one wait.
    pub fn compile(&self, ctx: &MetalContext, m: &ModuleBuf, path: &str, touch: bool) -> Result<CompileTimes, String> {
        self.compile_inner(ctx, m, path, touch, false)
    }

    /// Compile `m` into a dead-stripped executable at `path` (unreachable functions omitted from `__text`, unwind
    /// tables, and symbols, matching `CpuBackend::new().dead_strip(true)`). One command buffer, one wait.
    pub fn compile_stripped(
        &self,
        ctx: &MetalContext,
        m: &ModuleBuf,
        path: &str,
        touch: bool,
    ) -> Result<CompileTimes, String> {
        self.compile_inner(ctx, m, path, touch, true)
    }

    fn compile_inner(
        &self,
        ctx: &MetalContext,
        m: &ModuleBuf,
        path: &str,
        touch: bool,
        strip: bool,
    ) -> Result<CompileTimes, String> {
        if m.has_native_fns() || !m.func_order.is_empty() {
            let cpu_be = crate::cpu::CpuBackend::new()
                .dead_strip(strip)
                .far_call_threshold(self.far_threshold);
            let ident = Path::new(path).file_name().and_then(|s| s.to_str()).unwrap_or("concorde_out");
            let ident: String = ident.chars().take(40).collect();
            let reloc_hook = |tw: &mut [u32], recs: &[crate::native::NativeRelocSlabRec], tvm: u64| {
                self.dispatch_native_reloc_slab_gpu(ctx, tw, recs, tvm)
            };
            let unwind_hook = |ents: &[crate::native::CompactUnwindInput], toff: u32, out_w: &mut [u32]| {
                self.dispatch_compact_unwind_slab_gpu(ctx, ents, toff, out_w)
            };
            let hooks = ctx
                .has_device()
                .then_some(crate::native::NativeGpuSlabs { reloc: &reloc_hook, unwind: &unwind_hook });
            let (_, ctm) = crate::native::compile_native_macho_with_gpu_slabs(
                &cpu_be,
                m,
                &ident,
                crate::cpu::Sink::File(Path::new(path)),
                hooks,
            )
            .map_err(|e| format!("{e:?}"))?;
            return Ok(CompileTimes {
                total_ms: ctm.total_ms,
                file_bytes: ctm.file_bytes,
                text_bytes: ctm.text_bytes,
                ..Default::default()
            });
        }
        let t_all = Instant::now();
        let mut tm = CompileTimes::default();
        let ident = Path::new(path).file_name().and_then(|s| s.to_str()).unwrap_or("concorde_out");
        let ident: String = ident.chars().take(40).collect();

        crate::macho::check_ids(m)?;
        let owned_fs = (strip && m.strip_plan.is_none()).then(|| Funcs::reachable(m));
        let fs = if strip { owned_fs.as_ref().or(m.strip_plan.as_deref()) } else { None };
        let may_be_far = m.bound_words >= self.far_threshold as u64;

        let n = m.n_ops;
        let live_ops = match fs {
            Some(f) => count_live_ops(n, f),
            None => n,
        };
        let compact = strip && live_ops > 0 && live_ops * 2 < n;

        let mut sc_guard = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        let Scratch {
            sizes: sc_sizes,
            op_off: sc_op_off,
            total: sc_total,
            layout: sc_layout,
            status: sc_status,
            op_live: sc_op_live,
            block_head: sc_block_head,
            far_bits: sc_far_bits,
            imgbuf: sc_imgbuf,
            outbuf: sc_outbuf,
            c_ops: sc_c_ops,
            c_func_first: sc_c_func_first,
            c_block_first: sc_c_block_first,
            raw_a64: sc_raw_a64,
        } = &mut *sc_guard;

        // Overlap Mach-O static image planning (`plan_image_with_far`) with op compaction / liveness & block-head
        // bitset prep, and when the module triggers the far-call probe within one command-buffer budget, commit
        // `cg_measure_scan` immediately after prep so the GPU runs it in parallel with `plan_image_with_far`'s tail
        // and `img.pack_into`.
        let budget = self.chunk_target_ms.min(concorde_gpu::safety::TARGET_MS);
        let _s_prep = concorde_cpu::trace::span("cg: prep+plan");
        let mr = ModRef(m);
        let ident_ref = ident.as_str();
        let (img, image_ms, prep_res) = std::thread::scope(|s| {
            let h = s.spawn(move || {
                let mr = mr;
                let _s_img = concorde_cpu::trace::span("cg: plan_image");
                let t_img = Instant::now();
                let img = plan_image_with_far(mr.0, ident_ref, fs, may_be_far, &mut |_, _| {});
                (img, t_img.elapsed().as_secs_f64() * 1e3)
            });
            let prep = (|| -> Result<_, String> {
                let t_buf = Instant::now();
                let (cmap, n_ops, n_scan, n_blocks, gpu_strip, bound_words, max_copy, total_copy_chunks, near_calls) =
                    if compact {
                        let f = fs.unwrap();
                        let c_ops_buf = ensure_cap(sc_c_ops, ctx, live_ops)?;
                        let c_ffo_buf = ensure_cap(sc_c_func_first, ctx, m.n_funcs.max(1))?;
                        let bh_words = live_ops.div_ceil(32).max(1);
                        let bh_buf = ensure_cap(sc_block_head, ctx, bh_words)?;
                        let (cmap, c_blocks, bw, mc, cc, nc) = compact_live(
                            m,
                            f,
                            live_ops,
                            c_ops_buf.as_mut_slice(),
                            c_ffo_buf.as_mut_slice(),
                            &mut bh_buf.as_mut_slice()[..bh_words],
                        );
                        let nb = c_blocks.len();
                        let c_bfo_buf = ensure_cap(sc_c_block_first, ctx, nb.max(1))?;
                        if nb > 0 {
                            c_bfo_buf.as_mut_slice()[..nb].copy_from_slice(&c_blocks);
                        }
                        let _ = ensure_cap(sc_op_live, ctx, 1)?;
                        (Some(cmap), live_ops, live_ops + 1, nb, false, bw, mc, cc, nc)
                    } else if let Some(f) = fs.filter(|_| live_ops < n) {
                        let words = n.div_ceil(32).max(1);
                        let live_buf = ensure_cap(sc_op_live, ctx, words)?;
                        let bh_buf = ensure_cap(sc_block_head, ctx, words)?;
                        let (bw, mc, cc, nc) = fill_live_bits(
                            m,
                            f,
                            &mut live_buf.as_mut_slice()[..words],
                            &mut bh_buf.as_mut_slice()[..words],
                        );
                        (None, n, n, m.n_blocks, true, bw, mc, cc, nc)
                    } else {
                        let bh_words = n.div_ceil(32).max(1);
                        let bh_buf = ensure_cap(sc_block_head, ctx, bh_words)?;
                        let bh = &mut bh_buf.as_mut_slice()[..bh_words];
                        bh.fill(0);
                        if n > 0 {
                            bh[0] |= 1;
                        }
                        let orig_blocks = &m.block_first_op.as_slice()[..m.n_blocks];
                        let ffo = &m.func_first_op.as_slice()[..m.n_funcs];
                        for &o in ffo {
                            if (o as usize) < n {
                                set_bit(bh, o as usize);
                            }
                        }
                        let acc = scan_all_ops_bh(m.ops(), orig_blocks, bh);
                        let _ = ensure_cap(sc_op_live, ctx, 1)?;
                        let bw = if fs.is_some() { acc.0 } else { m.bound_words };
                        (None, n, n, m.n_blocks, false, bw, acc.1, acc.2, acc.3)
                    };
                // Round `sizes`/`op_off` capacity to whole pages so chunked `wrap_subslice` views stay strictly in-bounds.
                let u32_per_page = (concorde_cpu::page_size() / 4).max(1);
                let scan_cap = n_scan.max(1).div_ceil(u32_per_page) * u32_per_page;
                let sizes_b = ensure_cap(sc_sizes, ctx, scan_cap)?;
                if compact {
                    // Sentinel zero size so exclusive scan writes `op_off[live_ops] == total[0]` for `cg_reloc`.
                    sizes_b.as_mut_slice()[live_ops] = 0;
                }
                let _ = ensure_cap(sc_op_off, ctx, scan_cap)?;
                let total_b = ensure_cap(sc_total, ctx, 1)?;
                total_b.as_mut_slice()[0] = 0;
                let layout_b = ensure_cap(sc_layout, ctx, N_LAYOUT)?;
                layout_b.as_mut_slice()[..N_LAYOUT].fill(0);
                let status_b = ensure_cap(sc_status, ctx, 4)?;
                status_b.as_mut_slice()[..4].fill(0);
                let _ = ensure_cap(sc_far_bits, ctx, 1)?;
                // When not compacting, wrap only the active pages of `m`'s large lowering buffers so Metal does not wire
                // hundreds of megabytes of unused tail capacity.
                let (ops_view, ffo_view, bfo_view) = if compact {
                    (None, None, None)
                } else {
                    (
                        used(ctx, &m.ops, m.n_ops),
                        used(ctx, &m.func_first_op, m.n_funcs),
                        used(ctx, &m.block_first_op, m.n_blocks),
                    )
                };
                let prep_ms = t_buf.elapsed().as_secs_f64() * 1e3;
                let mut early_probe_enc_ms = 0.0f64;
                let early_probe = if n_ops > 0 && bound_words >= self.far_threshold as u64 {
                    let probe_ms = stages::measure_scan_worst_ms(n_ops, live_ops);
                    if probe_ms <= budget {
                        let t_enc = Instant::now();
                        concorde_gpu::safety::check_budget("cg_measure_scan", probe_ms)?;
                        let ops_ref =
                            if compact { sc_c_ops.as_ref().unwrap() } else { ops_view.as_ref().unwrap_or(&m.ops) };
                        let bfo_ref = if compact {
                            sc_c_block_first.as_ref().unwrap()
                        } else {
                            bfo_view.as_ref().unwrap_or(&m.block_first_op)
                        };
                        let b = ctx.begin_batch()?;
                        self.encode_measure_scan(
                            ctx,
                            ops_ref,
                            sc_sizes.as_ref().unwrap(),
                            sc_op_off.as_ref().unwrap(),
                            sc_total.as_ref().unwrap(),
                            sc_status.as_ref().unwrap(),
                            sc_op_live.as_ref().unwrap(),
                            sc_block_head.as_ref().unwrap(),
                            bfo_ref,
                            sc_far_bits.as_ref().unwrap(),
                            n_ops,
                            n_scan,
                            n_blocks,
                            gpu_strip,
                            0,
                            &b,
                        )?;
                        let pending = b.commit();
                        early_probe_enc_ms = t_enc.elapsed().as_secs_f64() * 1e3;
                        Some(pending)
                    } else {
                        None
                    }
                } else {
                    None
                };
                Ok((
                    cmap,
                    n_ops,
                    n_scan,
                    n_blocks,
                    gpu_strip,
                    bound_words,
                    max_copy,
                    total_copy_chunks,
                    near_calls,
                    ops_view,
                    ffo_view,
                    bfo_view,
                    prep_ms,
                    early_probe,
                    early_probe_enc_ms,
                ))
            })();
            let (img, image_ms) = h.join().expect("image template thread panicked");
            (img, image_ms, prep)
        });
        drop(_s_prep);
        tm.image_ms = image_ms;
        let (
            cmap,
            n_ops,
            n_scan,
            n_blocks,
            gpu_strip,
            bound_words,
            max_copy,
            total_copy_chunks,
            near_calls,
            ops_view,
            ffo_view,
            bfo_view,
            prep_ms,
            mut early_probe,
            early_probe_enc_ms,
        ) = prep_res?;
        tm.encode_ms += early_probe_enc_ms;
        if let Some(e) = &img.error {
            if let Some(p) = early_probe.take() {
                let _ = p.wait();
            }
            return Err(e.clone());
        }
        let t_buf = Instant::now();
        let _s_pack = concorde_cpu::trace::span("cg: pack_into");

        let sizes = sc_sizes.as_ref().unwrap();
        let op_off = sc_op_off.as_ref().unwrap();
        let total = sc_total.as_mut().unwrap();
        let layout = sc_layout.as_mut().unwrap();
        layout.as_mut_slice()[LF_TVARS_REL as usize] = img.tvars_rel as u64;
        let status = sc_status.as_mut().unwrap();
        let imgbuf = match ensure_cap(sc_imgbuf, ctx, img.packed_size()) {
            Ok(b) => b,
            Err(e) => {
                if let Some(p) = early_probe.take() {
                    let _ = p.wait();
                }
                return Err(e);
            }
        };
        let (blob_len, regions_off, patches_off, relocs_off, unwind_off) = match &cmap {
            Some(cm) => {
                let map = |o: u32, hint: &mut usize| cm.map_op_hint(o, hint);
                img.pack_into(m, fs, imgbuf.as_mut_slice(), Some(&map))
            }
            None => img.pack_into(m, fs, imgbuf.as_mut_slice(), None),
        };
        drop(_s_pack);
        tm.buffers_ms = prep_ms + t_buf.elapsed().as_secs_f64() * 1e3;

        let raw_a64_len = m.raw_a64.len() as u32;
        let raw_a64_buf = match ensure_cap(sc_raw_a64, ctx, m.raw_a64.len().max(1)) {
            Ok(b) => b,
            Err(e) => {
                if let Some(p) = early_probe.take() {
                    let _ = p.wait();
                }
                return Err(e);
            }
        };
        if !m.raw_a64.is_empty() {
            raw_a64_buf.as_mut_slice()[..m.raw_a64.len()].copy_from_slice(&m.raw_a64);
        }
        // If the module could reach `far_threshold` (128 MiB by default), measure and scan once to check whether
        // actual `.text` words cross the ARM64 `BL` range. When `safe_far_reach > 0`, selectively widen only calls
        // whose probe distance >= `safe_far_reach` (`far_mode = 4`, keeping near calls 1-word `bl`); otherwise promote
        // all near calls (`far_mode = 2`). Modules below `far_threshold` stay on the 1-command-buffer fast path.
        let (bound_words, far_mode, pre_measured) = if n_ops > 0 && bound_words >= self.far_threshold as u64 {
            let probe_ms = stages::measure_scan_worst_ms(n_ops, live_ops);
            let ops_ref = if compact { sc_c_ops.as_ref().unwrap() } else { ops_view.as_ref().unwrap_or(&m.ops) };
            let ffo_ref = if compact {
                sc_c_func_first.as_ref().unwrap()
            } else {
                ffo_view.as_ref().unwrap_or(&m.func_first_op)
            };
            let bfo_ref = if compact {
                sc_c_block_first.as_ref().unwrap()
            } else {
                bfo_view.as_ref().unwrap_or(&m.block_first_op)
            };
            let t_enc = Instant::now();
            let mut probe_pending = Vec::new();
            if let Some(p) = early_probe.take() {
                probe_pending.push(p);
            } else if probe_ms <= budget {
                concorde_gpu::safety::check_budget("cg_measure_scan", probe_ms)?;
                let b = ctx.begin_batch()?;
                self.encode_measure_scan(
                    ctx,
                    ops_ref,
                    &*sizes,
                    &*op_off,
                    &*total,
                    &*status,
                    sc_op_live.as_ref().unwrap(),
                    sc_block_head.as_ref().unwrap(),
                    bfo_ref,
                    sc_far_bits.as_ref().unwrap(),
                    n_ops,
                    n_scan,
                    n_blocks,
                    gpu_strip,
                    0,
                    &b,
                )?;
                probe_pending.push(b.commit());
            } else {
                let mut dummy_max = 0.0f64;
                let probe_res = self.encode_measure_scan_chunked(
                    ctx,
                    ops_ref,
                    &*sizes,
                    &*op_off,
                    total,
                    &*status,
                    sc_op_live.as_ref().unwrap(),
                    sc_block_head.as_ref().unwrap(),
                    bfo_ref,
                    sc_far_bits.as_ref().unwrap(),
                    n_ops,
                    n_scan,
                    n_blocks,
                    gpu_strip,
                    0,
                    budget,
                    &mut probe_pending,
                    &mut tm.gpu_busy_ms,
                    &mut tm.gpu_wall_ms,
                    &mut dummy_max,
                );
                if let Err(e) = probe_res {
                    for p in probe_pending {
                        let _ = p.wait();
                    }
                    return Err(e);
                }
            }
            tm.encode_ms += t_enc.elapsed().as_secs_f64() * 1e3;
            let t_gpu = Instant::now();
            for p in probe_pending {
                tm.gpu_busy_ms += p.wait()?;
            }
            tm.gpu_wall_ms += t_gpu.elapsed().as_secs_f64() * 1e3;
            let exact = total.as_slice()[0];
            if exact >= self.far_threshold {
                let safe_reach = crate::ir::safe_far_reach(self.far_threshold, near_calls);
                total.as_mut_slice()[0] = 0;
                status.as_mut_slice()[..4].fill(0);
                if safe_reach == 0 {
                    (exact as u64 + 2 * near_calls, 2u32, false)
                } else {
                    let n_words = n_ops.div_ceil(32).max(1);
                    let fb_buf = ensure_cap(sc_far_bits, ctx, n_words)?;
                    let w_cap = stages::chunk_cap(budget, 32, 32);
                    let t_mark = Instant::now();
                    let mut mark_pending = Vec::new();
                    let mut w_lo = 0usize;
                    while w_lo < n_words {
                        let w_hi = (w_lo + w_cap).min(n_words);
                        let cb_ms = stages::steps_ms((w_hi - w_lo) as u64 * 32, 32);
                        concorde_gpu::safety::check_budget("cg_mark_far", cb_ms)?;
                        let b = ctx.begin_batch()?;
                        self.encode_mark_far_range(
                            ctx,
                            ops_ref,
                            &*op_off,
                            ffo_ref,
                            sc_op_live.as_ref().unwrap(),
                            &*fb_buf,
                            n_ops,
                            m.n_funcs,
                            safe_reach,
                            gpu_strip,
                            w_lo,
                            w_hi - w_lo,
                            &b,
                        );
                        mark_pending.push(b.commit());
                        w_lo = w_hi;
                    }
                    tm.encode_ms += t_mark.elapsed().as_secs_f64() * 1e3;
                    let t_mg = Instant::now();
                    for p in mark_pending {
                        tm.gpu_busy_ms += p.wait()?;
                    }
                    tm.gpu_wall_ms += t_mg.elapsed().as_secs_f64() * 1e3;
                    (exact as u64 + 2 * near_calls, 4u32, false)
                }
            } else {
                (exact as u64, 0u32, true)
            }
        } else {
            (bound_words, 0u32, false)
        };

        // Worst-case file size: text bound + every segment/alignment slack + a signature for that many pages.
        let pre = img.text_off as u64
            + 4 * bound_words
            + img.ro_pad as u64
            + 0x4000 * 3
            + 0x4000
            + img.data_pad as u64
            + img.le_len as u64
            + 64;
        let bound = pre + img.hash_off as u64 + 64 + 32 * (pre / 4096 + 2);
        let t = Instant::now();
        // For small/medium executables on unified memory, write into a reusable `GpuBuffer` and flush with parallel
        // `pwrite`s — avoiding `MAP_SHARED` vnode page wiring, `touch` write-faults, and `munmap` teardown. On `<= 16 GiB`
        // laptops, switch larger binaries (`> 64 MiB`) to file-backed `create_output_file` so output pages don't pile
        // hundreds of MiB onto anonymous `ri_phys_footprint`.
        let host_ram = concorde_cpu::caps::host_memory_bytes();
        let buffered_out_max: u64 = if host_ram > 0 && host_ram <= (16 << 30) { 64 << 20 } else { 256 << 20 };
        let (mapped_out, zero_words) = if bound <= buffered_out_max {
            let aligned_bound = (bound as usize).next_multiple_of(4).max(64);
            let reused = sc_outbuf.as_ref().is_some_and(|b| b.capacity_bytes() >= aligned_bound);
            let out_b = ensure_cap(sc_outbuf, ctx, aligned_bound)?;
            let zw = if reused { (aligned_bound / 4) as u64 } else { 0 };
            if reused
                && (aligned_bound > (4 << 20) || stages::steps_ms(zw + img.patches.len() as u64 * 4 + 16, 16) > budget)
            {
                let base = out_b.as_mut_slice().as_mut_ptr() as usize;
                const ZERO_CHUNK: usize = 1 << 20;
                crate::cpu::par_chunks(concorde_cpu::shared_pool(), aligned_bound.div_ceil(ZERO_CHUNK), 1, &|lo, hi| {
                    let p = base as *mut u8;
                    for k in lo..hi {
                        let at = k * ZERO_CHUNK;
                        let len = (aligned_bound - at).min(ZERO_CHUNK);
                        // SAFETY: disjoint 1 MiB slices within `out_b[..aligned_bound]`.
                        unsafe { std::ptr::write_bytes(p.add(at), 0, len) };
                    }
                });
                (None, 0)
            } else {
                (None, zw)
            }
        } else {
            // Never overwrite an executable in place: the kernel caches code-signature state per vnode.
            let _ = std::fs::remove_file(path);
            (Some(ctx.create_output_file(Path::new(path), bound as usize)?), 0)
        };
        tm.file_ms = t.elapsed().as_secs_f64() * 1e3;

        let t = Instant::now();
        let params = LayoutParams {
            n_ops: n_ops as u32,
            entry_func: m.entry_func,
            text_off: img.text_off,
            ro_pad: img.ro_pad,
            data_pad: img.data_pad,
            fixups_len: img.fixups_len,
            hash_off: img.hash_off,
            got_size: img.got_size,
            le_len: img.le_len,
            n_funcs: m.n_funcs as u32,
        };
        let out_ref = match &mapped_out {
            Some(f) => f.buffer(),
            None => sc_outbuf.as_ref().unwrap(),
        };
        let bufs = Bufs {
            sizes: &*sizes,
            op_off: &*op_off,
            total: &*total,
            layout: &*layout,
            status: &*status,
            imgbuf: &*imgbuf,
            blob_len,
            regions_off,
            patches_off,
            relocs_off,
            n_relocs: img.n_relocs(),
            unwind_off,
            n_unwind: img.n_unwind_recs(),
            n_patches: img.patches.len(),
            n_regions: img.regions.len(),
            params,
            out: out_ref,
            out_pages: (bound as usize).div_ceil(4096),
            n_ops,
            n_scan,
            n_blocks,
            ops: if compact { sc_c_ops.as_ref().unwrap() } else { ops_view.as_ref().unwrap_or(&m.ops) },
            func_first: if compact {
                sc_c_func_first.as_ref().unwrap()
            } else {
                ffo_view.as_ref().unwrap_or(&m.func_first_op)
            },
            block_first: if compact {
                sc_c_block_first.as_ref().unwrap()
            } else {
                bfo_view.as_ref().unwrap_or(&m.block_first_op)
            },
            op_live: sc_op_live.as_ref().unwrap(),
            block_head: sc_block_head.as_ref().unwrap(),
            far_bits: sc_far_bits.as_ref().unwrap(),
            raw_a64: sc_raw_a64.as_ref().unwrap(),
            raw_a64_len,
            strip: gpu_strip,
            far_mode,
        };
        // Normal modules fit in one command buffer (<= `budget`, default 35 ms, well under `TARGET_MS = 50 ms`).
        // Giant binaries (e.g. 183-690 MB 380-crate Bevy) automatically pipeline across chunked command buffers, each
        // verified <= `TARGET_MS` before commit (docs/GPU-SAFETY.md).
        let worst =
            stages::worst_ms(&bufs, n_ops, live_ops, self.stencil_steps, total_copy_chunks, max_copy, zero_words);
        let mut pending = Vec::new();
        if worst <= budget {
            concorde_gpu::safety::check_budget("codegen", worst)?;
            tm.worst_ms = worst;
            let b = ctx.begin_batch()?;
            if zero_words > 0 {
                concorde_gpu::ops::encode_fill_u32(ctx, &b, &bufs.out.reinterpret::<u32>(), zero_words as usize, 0)?;
            }
            let run_stages = if pre_measured { &Stage::ALL[2..] } else { &Stage::ALL[..] };
            for &st in run_stages {
                self.encode(ctx, m, &bufs, st, &b)?;
            }
            pending.push(b.commit());
        } else {
            let mut max_cb_ms = 0.0f64;
            let res: Result<(), String> = (|| {
                if !pre_measured {
                    // Owned handle to the shared `total` buffer so chunked scan can write the final sum.
                    let mut total_w = bufs.total.reinterpret::<u32>();
                    self.encode_measure_scan_chunked(
                        ctx,
                        bufs.ops,
                        bufs.sizes,
                        bufs.op_off,
                        &mut total_w,
                        bufs.status,
                        bufs.op_live,
                        bufs.block_head,
                        bufs.block_first,
                        bufs.far_bits,
                        n_ops,
                        n_scan,
                        n_blocks,
                        bufs.strip,
                        bufs.far_mode,
                        budget,
                        &mut pending,
                        &mut tm.gpu_busy_ms,
                        &mut tm.gpu_wall_ms,
                        &mut max_cb_ms,
                    )?;
                }
                fn submit_cb(
                    pending: &mut Vec<concorde_gpu::PendingBatch>,
                    max_cb_ms: &mut f64,
                    label: &str,
                    cb_ms: f64,
                    b: concorde_gpu::CommandBatch,
                ) -> Result<(), String> {
                    concorde_gpu::safety::check_budget(label, cb_ms)?;
                    *max_cb_ms = (*max_cb_ms).max(cb_ms);
                    pending.push(b.commit());
                    Ok(())
                }
                #[allow(clippy::too_many_arguments)]
                fn submit_uniform(
                    ctx: &MetalContext,
                    budget: f64,
                    label: &str,
                    total: usize,
                    per_item: u64,
                    long: u64,
                    mut enc: impl FnMut(usize, usize, &concorde_gpu::CommandBatch),
                    pending: &mut Vec<concorde_gpu::PendingBatch>,
                    max_cb_ms: &mut f64,
                ) -> Result<(), String> {
                    let cap = stages::chunk_cap(budget, per_item, long);
                    let mut lo = 0usize;
                    while lo < total {
                        let hi = (lo + cap).min(total);
                        let b = ctx.begin_batch()?;
                        enc(lo, hi - lo, &b);
                        submit_cb(pending, max_cb_ms, label, stages::steps_ms((hi - lo) as u64 * per_item, long), b)?;
                        lo = hi;
                    }
                    Ok(())
                }
                {
                    let head_ms = stages::steps_ms(zero_words + bufs.n_patches as u64 * 4 + 16, 16);
                    let b = ctx.begin_batch()?;
                    if zero_words > 0 {
                        concorde_gpu::ops::encode_fill_u32(
                            ctx,
                            &b,
                            &bufs.out.reinterpret::<u32>(),
                            zero_words as usize,
                            0,
                        )?;
                    }
                    self.encode(ctx, m, &bufs, Stage::Layout, &b)?;
                    self.encode(ctx, m, &bufs, Stage::ImagePatch, &b)?;
                    submit_cb(&mut pending, &mut max_cb_ms, "cg_layout", head_ms, b)?;
                }
                submit_uniform(
                    ctx,
                    budget,
                    "cg_image_copy",
                    blob_len / 4,
                    6,
                    48,
                    |lo, cnt, b| self.encode_image_copy_range(ctx, &bufs, lo, cnt, b),
                    &mut pending,
                    &mut max_cb_ms,
                )?;
                if n_ops > 0 {
                    let emit_per_op = 5 + self.stencil_steps;
                    let emit_long = (max_copy as u64).max(emit_per_op);
                    let e_cap = stages::chunk_cap(budget, emit_per_op, emit_long);
                    let ops_slice = bufs.ops.as_slice();
                    let mut lo = 0usize;
                    while lo < n_ops {
                        let (hi, c_steps) = if total_copy_chunks > 0 {
                            let max_steps = stages::budget_steps(budget, emit_long);
                            let (mut hi, mut steps) = (lo, 0u64);
                            while hi < n_ops && hi - lo < e_cap {
                                let op = &ops_slice[hi];
                                let add = emit_per_op
                                    + if op.code == OP_COPYN || op.code == OP_MEMCPY {
                                        crate::ir::copy_words(op.b) as u64
                                    } else {
                                        0
                                    };
                                if hi > lo && steps + add > max_steps {
                                    break;
                                }
                                steps += add;
                                hi += 1;
                            }
                            (hi, steps)
                        } else {
                            let hi = (lo + e_cap).min(n_ops);
                            (hi, (hi - lo) as u64 * emit_per_op)
                        };
                        let b = ctx.begin_batch()?;
                        self.encode_emit_range(ctx, m, &bufs, lo, hi - lo, &b);
                        submit_cb(&mut pending, &mut max_cb_ms, "cg_emit", stages::steps_ms(c_steps, emit_long), b)?;
                        lo = hi;
                    }
                }
                submit_uniform(
                    ctx,
                    budget,
                    "cg_reloc",
                    bufs.n_relocs,
                    3,
                    12,
                    |lo, cnt, b| self.encode_reloc_range(ctx, m, &bufs, lo, cnt, b),
                    &mut pending,
                    &mut max_cb_ms,
                )?;
                submit_uniform(
                    ctx,
                    budget,
                    "cg_unwind",
                    bufs.n_unwind,
                    12,
                    12,
                    |lo, cnt, b| self.encode_unwind_range(ctx, &bufs, lo, cnt, b),
                    &mut pending,
                    &mut max_cb_ms,
                )?;
                submit_uniform(
                    ctx,
                    budget,
                    "cg_sha_pages",
                    bufs.out_pages,
                    66,
                    66,
                    |lo, cnt, b| self.encode_sha_range(ctx, &bufs, lo, cnt, b),
                    &mut pending,
                    &mut max_cb_ms,
                )?;
                Ok(())
            })();
            if let Err(e) = res {
                for p in pending {
                    let _ = p.wait();
                }
                let _ = std::fs::remove_file(path);
                return Err(e);
            }
            tm.worst_ms = max_cb_ms;
        }
        tm.encode_ms += t.elapsed().as_secs_f64() * 1e3;
        let t = Instant::now();
        // Yield the core on pinned `<= 2`-thread concurrent `build.rs` processes instead of burning 100% CPU spinning
        // while the GPU queue is shared across dozens of sibling builds; single-process builds keep low-latency spin.
        let caps = concorde_cpu::caps::Capabilities::global();
        let spin_wait = pending.len() == 1 && !(caps.pinned && caps.cpu_threads <= 2);
        let mut first_err: Option<String> = None;
        for p in pending {
            match if spin_wait { p.wait_spin() } else { p.wait() } {
                Ok(ms) => tm.gpu_busy_ms += ms,
                Err(e) => {
                    if first_err.is_none() {
                        first_err = Some(e);
                    }
                }
            }
        }
        if let Some(e) = first_err {
            let _ = std::fs::remove_file(path);
            return Err(e);
        }
        tm.gpu_wall_ms += t.elapsed().as_secs_f64() * 1e3;

        let st = status.as_slice();
        if st[0] != 0 || st[1] != 0 || st[2] != 0 {
            let (raw_op, why) = if st[2] != 0 {
                (st[2] - 1, crate::cpu::BAD_ID_MSG)
            } else if st[0] != 0 {
                (st[0] - 1, "no stencil for (opcode, type, variant)")
            } else {
                (st[1] - 1, "value does not fit its field")
            };
            let op = cmap.as_ref().map_or(raw_op, |cm| cm.orig_of(raw_op));
            let o = m.ops()[op as usize];
            let _ = std::fs::remove_file(path);
            return Err(format!("codegen error at op {op} ({o:?}): {why}"));
        }
        let l = layout.as_slice();
        let file_size = l[LF_FILE_SIZE as usize] as usize;
        tm.text_bytes = (l[LF_TEXT_WORDS as usize] * 4) as usize;
        let out_cap = match &mapped_out {
            Some(f) => f.buffer().len(),
            None => bound as usize,
        };
        if file_size > out_cap {
            let _ = std::fs::remove_file(path);
            return Err(format!("output {file_size} exceeds mapped bound"));
        }
        if let Some(out) = mapped_out {
            drop(sc_guard);
            let t = Instant::now();
            if touch {
                // The GPU wrote the pages behind the VM's back: one atomic RMW per page is a write fault that marks the
                // page dirty, so the kernel cannot treat it as clean (and discard or re-read it).
                let base = out.buffer().as_ptr() as usize;
                let ps = concorde_cpu::page_size();
                let pages = file_size.div_ceil(ps);
                if pages >= 256 {
                    crate::cpu::par_chunks(concorde_cpu::shared_pool(), pages, 256, &|lo, hi| {
                        let p = base as *mut u8;
                        for pg in lo..hi {
                            unsafe { AtomicU8::from_ptr(p.add(pg * ps)).fetch_or(0, Ordering::Relaxed) };
                        }
                    });
                } else {
                    let p = base as *mut u8;
                    for pg in 0..pages {
                        unsafe { AtomicU8::from_ptr(p.add(pg * ps)).fetch_or(0, Ordering::Relaxed) };
                    }
                }
            }
            tm.touch_ms = t.elapsed().as_secs_f64() * 1e3;
            let t = Instant::now();
            out.finish(file_size, 0o755)?;
            tm.finish_ms = t.elapsed().as_secs_f64() * 1e3;
        } else {
            let _s_wr = concorde_cpu::trace::span("cg: write_file");
            let t = Instant::now();
            let bytes = &sc_outbuf.as_ref().unwrap().as_slice()[..file_size];
            crate::cpu::write_file(concorde_cpu::shared_pool(), Path::new(path), bytes)?;
            drop(sc_guard);
            tm.finish_ms = t.elapsed().as_secs_f64() * 1e3;
        }
        tm.file_bytes = file_size;
        tm.total_ms = t_all.elapsed().as_secs_f64() * 1e3;
        Ok(tm)
    }

    /// W136-08 (`gpucc` D4): Dispatches `cg_native_reloc_slab` on Metal GPU to patch ARM64 text words in parallel
    /// (bit-exact twin of `crate::native::apply_native_text_reloc_slab_cpu`).
    pub(crate) fn dispatch_native_reloc_slab_gpu(
        &self,
        ctx: &MetalContext,
        text_words: &mut [u32],
        recs: &[crate::native::NativeRelocSlabRec],
        text_vm: u64,
    ) -> Result<(), String> {
        if recs.is_empty() {
            return Ok(());
        }
        let g_text: GpuBuffer<u32> = ctx.upload_slice(text_words)?;
        let g_recs: GpuBuffer<crate::native::NativeRelocSlabRec> = ctx.upload_slice(recs)?;
        let g_err: GpuBuffer<u32> = ctx.upload_slice(&[0u32])?;

        let chunk = stages::chunk_cap(self.chunk_target_ms, 8, 8).max(4096);
        let mut off = 0usize;
        while off < recs.len() {
            let cnt = (recs.len() - off).min(chunk);
            let b = ctx.begin_batch()?;
            self.encode_native_reloc_slab(
                ctx,
                &g_text,
                &g_recs,
                &g_err,
                text_vm,
                recs.len(),
                text_words.len(),
                off,
                cnt,
                &b,
            );
            b.commit_and_wait()?;
            off += cnt;
        }
        if g_err.as_slice()[0] != 0 {
            return Err("cg_native_reloc_slab GPU detected out-of-range, unaligned, or OOB relocation".into());
        }
        text_words.copy_from_slice(g_text.as_slice());
        Ok(())
    }

    /// W136-08 (`gpucc` D4): Dispatches `cg_compact_unwind_slab` on Metal GPU to emit Apple ARM64 second-level
    /// regular compact-unwind pages in parallel (bit-exact twin of `crate::native::emit_compact_unwind_slab_cpu`).
    pub(crate) fn dispatch_compact_unwind_slab_gpu(
        &self,
        ctx: &MetalContext,
        entries: &[crate::native::CompactUnwindInput],
        text_off: u32,
        out_words: &mut [u32],
    ) -> Result<(), String> {
        if entries.is_empty() {
            return Ok(());
        }
        let need = crate::native::compact_unwind_slab_words(entries.len());
        if out_words.len() < need {
            return Err(format!("compact unwind GPU slab too small: {} < {need}", out_words.len()));
        }
        let g_ents: GpuBuffer<crate::native::CompactUnwindInput> = ctx.upload_slice(entries)?;
        let g_out: GpuBuffer<u32> = ctx.alloc_buffer::<u32>(need)?;

        let chunk = stages::chunk_cap(self.chunk_target_ms, 12, 12).max(4096);
        let mut off = 0usize;
        while off < entries.len() {
            let cnt = (entries.len() - off).min(chunk);
            let b = ctx.begin_batch()?;
            self.encode_compact_unwind_slab(ctx, &g_ents, &g_out, entries.len(), text_off, off, cnt, 511, &b);
            b.commit_and_wait()?;
            off += cnt;
        }
        out_words[..need].copy_from_slice(g_out.as_slice());
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{Backend, CompactMap};
    use crate::ir::NativeUnwind;
    use crate::native::{
        CompactUnwindInput, NATIVE_RELOC_ADRP_ADD, NATIVE_RELOC_ADRP_LDR64, NATIVE_RELOC_B26, NATIVE_RELOC_TLS_DESC,
        NATIVE_RELOC_TLS_LE, NativeRelocSlabRec, apply_native_text_reloc_slab_cpu, compact_unwind_slab_words,
        emit_compact_unwind_slab_cpu,
    };

    #[test]
    fn compact_map_hint_matches_binary_search_for_all_offsets_and_hints() {
        let cm = CompactMap {
            spans: vec![(0, 10, 0), (20, 35, 10), (35, 50, 25), (100, 101, 40)],
            live_ops: 41,
        };
        // Monotonic forward sweep.
        let mut hint = 0usize;
        for orig in 0..120u32 {
            assert_eq!(cm.map_op_hint(orig, &mut hint), cm.map_op(orig), "monotonic orig={orig}");
        }
        // Reverse sweep and arbitrary starting hints.
        for start_hint in 0..=cm.spans.len() + 1 {
            for orig in (0..120u32).rev() {
                let mut h = start_hint;
                assert_eq!(cm.map_op_hint(orig, &mut h), cm.map_op(orig), "orig={orig} start_hint={start_hint}");
            }
        }
    }

    fn try_gpu_backend() -> Option<(concorde_gpu::MetalContext, Backend)> {
        if std::env::var("CONCORDE_UNITS").is_ok_and(|v| v.contains("no-gpu")) {
            return None;
        }
        let req = std::env::var("CONCORDE_REQUIRE_GPU").is_ok_and(|v| v != "0" && !v.is_empty());
        let mut ctx = match concorde_gpu::MetalContext::empty() {
            Ok(c) => c,
            Err(e) if req => panic!("MetalContext::empty failed under CONCORDE_REQUIRE_GPU=1: {e}"),
            Err(_) => return None,
        };
        if !ctx.has_device() {
            assert!(!req, "Metal GPU device unavailable under CONCORDE_REQUIRE_GPU=1");
            return None;
        }
        let (be, _) = match Backend::new(&mut ctx, None) {
            Ok(b) => b,
            Err(e) if req => panic!("Backend::new (MSL compile) failed under CONCORDE_REQUIRE_GPU=1: {e}"),
            Err(_) => return None,
        };
        Some((ctx, be))
    }

    #[test]
    fn wave136_gpu_vs_cpu_native_reloc_slab_bit_exact() {
        let text_vm = 0x1_0000_4000u64;
        let base_words: Vec<u32> = vec![
            0x9400_0000, // 0: B26 forward
            0x1400_0000, // 1: B26 backward
            0x9000_0010, // 2: ADRP_LDR64
            0xF940_0210, // 3
            0x9000_0002, // 4: ADRP_ADD (forward page)
            0x9100_0042, // 5
            0x9000_0003, // 6: ADRP_ADD (backward page — negative pg!)
            0x9100_0063, // 7
            0, 0, 0, 0,  // 8..12: TLS_LE small (< 16 MiB)
            0, 0, 0, 0,  // 12..16: TLS_LE large (>= 16 MiB)
            0x9000_0000, // 16: TLS_DESC
            0xF940_0001, // 17
            0x9100_0000, // 18
        ];
        let recs = vec![
            NativeRelocSlabRec::new(0, NATIVE_RELOC_B26, text_vm + 0x1000),
            NativeRelocSlabRec::new(1, NATIVE_RELOC_B26, text_vm - 0x400),
            NativeRelocSlabRec::new(2, NATIVE_RELOC_ADRP_LDR64, 0x1_0008_0028),
            NativeRelocSlabRec::new(4, NATIVE_RELOC_ADRP_ADD, 0x1_0004_0345),
            NativeRelocSlabRec::new(6, NATIVE_RELOC_ADRP_ADD, 0x1_0000_0123),
            NativeRelocSlabRec::new(8, NATIVE_RELOC_TLS_LE, 0x1234),
            NativeRelocSlabRec::new(12, NATIVE_RELOC_TLS_LE, 0x0234_5678),
            NativeRelocSlabRec::new(16, NATIVE_RELOC_TLS_DESC, 0x1_0008_0040),
        ];

        let mut cpu_words = base_words.clone();
        apply_native_text_reloc_slab_cpu(concorde_cpu::shared_pool(), &recs, text_vm, &mut cpu_words)
            .expect("CPU reloc slab");

        let Some((ctx, be)) = try_gpu_backend() else {
            return;
        };
        let mut gpu_words = base_words.clone();
        be.dispatch_native_reloc_slab_gpu(&ctx, &mut gpu_words, &recs, text_vm)
            .expect("GPU reloc slab");
        assert_eq!(gpu_words, cpu_words, "GPU cg_native_reloc_slab must match CPU twin bit-for-bit!");

        // Negative test: misaligned GOT target must trip GPU err_flag just like CPU twin!
        let bad_recs = vec![NativeRelocSlabRec::new(2, NATIVE_RELOC_ADRP_LDR64, 0x1_0008_0024)];
        let mut bad_cpu = base_words.clone();
        let mut bad_gpu = base_words;
        let cpu_bad =
            apply_native_text_reloc_slab_cpu(concorde_cpu::shared_pool(), &bad_recs, text_vm, &mut bad_cpu);
        assert!(cpu_bad.is_err());
        assert!(be.dispatch_native_reloc_slab_gpu(&ctx, &mut bad_gpu, &bad_recs, text_vm).is_err());
    }

    #[test]
    fn wave136_gpu_vs_cpu_compact_unwind_slab_bit_exact() {
        let n_ents = 1_250usize; // 3 pages (511 + 511 + 228)
        let entries: Vec<CompactUnwindInput> = (0..n_ents)
            .map(|i| {
                let w_off = (i as u32) * 8;
                if (i % 7) == 0 {
                    CompactUnwindInput::from_precomputed(w_off, 0x0400_0003)
                } else {
                    let frameless = (i % 3) == 0;
                    let u = NativeUnwind {
                        frame_bytes: if frameless { ((i % 16) as u32) * 16 } else { 48 },
                        saved_gpr_mask: if frameless { 0 } else { (1u16 << (i % 10)) | 0b11 },
                        saved_fpr_mask: if (i % 4) == 0 && !frameless { 0b1100_0011 } else { 0 },
                        has_fp_lr: !frameless,
                        frameless,
                    };
                    CompactUnwindInput::from_native(w_off, u, (i % 19) == 0)
                }
            })
            .collect();
        let text_off = 0x4000u32;
        let need = compact_unwind_slab_words(n_ents);
        let mut cpu_out = vec![0u32; need];
        emit_compact_unwind_slab_cpu(concorde_cpu::shared_pool(), &entries, text_off, &mut cpu_out);

        let Some((ctx, be)) = try_gpu_backend() else {
            return;
        };
        let mut gpu_out = vec![0u32; need];
        be.dispatch_compact_unwind_slab_gpu(&ctx, &entries, text_off, &mut gpu_out)
            .expect("GPU compact unwind slab");
        assert_eq!(gpu_out, cpu_out, "GPU cg_compact_unwind_slab must match CPU twin bit-for-bit across 3 pages!");
    }
}
