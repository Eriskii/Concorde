//! The whole back end: shader/pipeline setup, then one command buffer that measures, scans, lays out, emits,
//! links and signs, writing straight into the mmapped output file.

use std::path::Path;
use std::sync::atomic::{AtomicU8, Ordering};
use std::time::Instant;

use concorde_gpu::{GpuBuffer, LibrarySpec, MetalContext};
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLBuffer, MTLComputePipelineState};

use crate::ir::{ModuleBuf, op_bound};
use crate::macho::build_image_with;
use crate::opcodes::{LF_FILE_SIZE, LF_TEXT_WORDS, LF_TVARS_REL, N_LAYOUT, OP_COPYN, OP_MEMCPY};
use crate::strip::Funcs;

mod stages;
use stages::{Bufs, Stage, pack_image};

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
            kernels: &["cg_layout", "cg_image_patch", "cg_image_copy", "cg_sha_pages", "cg_reloc", "cg_unwind"],
        },
    ]
}

/// The buffer's memory that holds its first `len` elements (whole pages), wrapped as a buffer of its own without a copy;
/// `None` (bind the buffer itself) when that is most of it or Metal refuses.
fn used<T: Copy>(ctx: &MetalContext, buf: &GpuBuffer<T>, len: usize) -> Option<GpuBuffer<T>> {
    if len == 0 || len * 2 > buf.len() {
        return None;
    }
    /// Keeps the whole buffer, whose memory the view uses, alive as long as the view.
    struct Keep(#[allow(dead_code)] GpuBuffer<u8>);
    // SAFETY: the buffer is only held, never used, by the deallocator that drops it.
    unsafe impl Send for Keep {}
    let keep = Keep(buf.reinterpret::<u8>());
    // SAFETY: the pages are the buffer's own (page-aligned, valid while `keep` holds it); the GPU reads them only.
    unsafe { ctx.wrap_pages(buf.as_slice().as_ptr() as *mut T, len, keep) }.ok()
}

pub struct Backend {
    stencils: GpuBuffer<u8>,
    /// The most steps one `cg_emit` thread takes for a stencil (`stages::stencil_steps`).
    stencil_steps: u64,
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

const MY_KERNELS: [&str; 8] =
    ["cg_measure", "cg_emit", "cg_layout", "cg_image_patch", "cg_image_copy", "cg_sha_pages", "cg_reloc", "cg_unwind"];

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

/// Builds the 1-bit-per-op `op_live` mask and tight live bounds (`live_ops`, `bound_words`, `max_copy`) from `fs`.
fn live_op_plan(m: &ModuleBuf, fs: &Funcs) -> (Vec<u32>, usize, u64, u32) {
    let ops = m.ops();
    let n = ops.len();
    let mut bits = vec![0u32; n.div_ceil(32).max(1)];
    let mut live_ops = 0usize;
    let mut bound_words = 0u64;
    let mut max_copy = 0u32;
    let mut scan_range = |lo: usize, hi: usize| {
        if lo >= hi {
            return;
        }
        set_bits(&mut bits, lo, hi);
        live_ops += hi - lo;
        for op in &ops[lo..hi] {
            bound_words += op_bound(op) as u64;
            if op.code == OP_COPYN || op.code == OP_MEMCPY {
                max_copy = max_copy.max(op.b);
            }
        }
    };
    let pre = fs.starts.first().map_or(n, |&s| (s as usize).min(n));
    scan_range(0, pre);
    for (r, &live) in fs.live.iter().enumerate() {
        if live {
            scan_range(fs.starts[r] as usize, fs.end(r, n) as usize);
        }
    }
    (bits, live_ops, bound_words, max_copy)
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
        all.extend(["scan_u32_blocks", "scan_u32_add_offsets"]);
        ctx.prewarm(&all)?;
        let shaders_ms = t0.elapsed().as_secs_f64() * 1e3;
        let t = Instant::now();
        let stencils = ctx.upload_slice(STENCILS)?;
        let stencil_upload_ms = t.elapsed().as_secs_f64() * 1e3;
        Ok((
            Backend { stencils, stencil_steps: stages::stencil_steps(STENCILS) },
            SetupTimes { shaders_ms, stencil_upload_ms, report: ctx.report() },
        ))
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
        let t_all = Instant::now();
        let mut tm = CompileTimes::default();
        let ident = Path::new(path).file_name().and_then(|s| s.to_str()).unwrap_or("concorde_out");
        let ident: String = ident.chars().take(40).collect();

        let t = Instant::now();
        crate::macho::check_ids(m)?;
        let owned_fs = (strip && m.strip_plan.is_none()).then(|| Funcs::reachable(m));
        let fs = if strip { owned_fs.as_ref().or(m.strip_plan.as_deref()) } else { None };
        let img = build_image_with(m, &ident, fs, &mut |_, _| {});
        if let Some(e) = &img.error {
            return Err(e.clone());
        }
        tm.image_ms = t.elapsed().as_secs_f64() * 1e3;
        let n = m.n_ops;
        let (op_live_words, live_ops, bound_words, max_copy) = match fs {
            Some(f) => live_op_plan(m, f),
            None => {
                let mc = m
                    .ops()
                    .iter()
                    .filter(|o| o.code == OP_COPYN || o.code == OP_MEMCPY)
                    .map(|o| o.b)
                    .max()
                    .unwrap_or(0);
                (Vec::new(), n, m.bound_words, mc)
            }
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
        // Never overwrite an executable in place: the kernel caches code-signature state per vnode.
        let _ = std::fs::remove_file(path);
        let out = ctx.create_output_file(Path::new(path), bound as usize)?;
        tm.file_ms = t.elapsed().as_secs_f64() * 1e3;

        let t = Instant::now();
        let sizes = ctx.alloc_buffer::<u32>(n)?;
        let op_off = ctx.alloc_buffer::<u32>(n)?;
        let total = ctx.alloc_zeroed::<u32>(1)?;
        let mut layout = ctx.alloc_zeroed::<u64>(N_LAYOUT)?;
        let status = ctx.alloc_zeroed::<u32>(4)?;
        let op_live = if strip { ctx.upload_slice(&op_live_words)? } else { ctx.alloc_zeroed::<u32>(1)? };
        let (blob_len, regions_off, patches_off, relocs_off, unwind_off, packed) = pack_image(&img);
        layout.as_mut_slice()[LF_TVARS_REL as usize] = img.tvars_rel as u64;
        let imgbuf = ctx.upload_slice(&packed)?;
        // The module's buffers are sized for the largest module (lowering's), mostly unused: binding them whole makes
        // every page resident (16 ms for std hello's 512 MB of op capacity, 38 MB used); views of the pages in use cost
        // what those pages cost.
        let (ops, func_first, block_first) = (
            used(ctx, &m.ops, m.n_ops),
            used(ctx, &m.func_first_op, m.n_funcs),
            used(ctx, &m.block_first_op, m.n_blocks),
        );
        tm.buffers_ms = t.elapsed().as_secs_f64() * 1e3;

        let t = Instant::now();
        let params = LayoutParams {
            n_ops: n as u32,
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
        let bufs = Bufs {
            sizes: &sizes,
            op_off: &op_off,
            total: &total,
            layout: &layout,
            status: &status,
            imgbuf: &imgbuf,
            blob_len,
            regions_off,
            patches_off,
            relocs_off,
            n_relocs: img.relocs.len(),
            unwind_off,
            n_unwind: img.unwind_recs.len(),
            n_patches: img.patches.len(),
            n_regions: img.regions.len(),
            params,
            out: out.buffer(),
            out_pages: out.buffer().len().div_ceil(4096),
            ops: ops.as_ref().unwrap_or(&m.ops),
            func_first: func_first.as_ref().unwrap_or(&m.func_first_op),
            block_first: block_first.as_ref().unwrap_or(&m.block_first_op),
            op_live: &op_live,
            strip,
        };
        // One command buffer stays well under 100 ms of GPU time by construction (docs/GPU-SAFETY.md); a module too big
        // for that is an error naming the limit.
        let worst = stages::worst_ms(&bufs, n, live_ops, self.stencil_steps, bound, max_copy);
        if worst > concorde_gpu::safety::TARGET_MS {
            let _ = std::fs::remove_file(path);
            return Err(format!(
                "codegen: the module ({n} ops, {bound} bytes) could take {worst:.0} ms of GPU time in one command buffer, \
                 over the {} ms limit (docs/GPU-SAFETY.md)",
                concorde_gpu::safety::TARGET_MS
            ));
        }
        tm.worst_ms = worst;
        let b = ctx.begin_batch()?;
        for st in Stage::ALL {
            self.encode(ctx, m, &bufs, st, &b)?;
        }
        tm.encode_ms = t.elapsed().as_secs_f64() * 1e3;
        let t = Instant::now();
        tm.gpu_busy_ms = b.commit().wait()?;
        tm.gpu_wall_ms = t.elapsed().as_secs_f64() * 1e3;

        let st = status.as_slice();
        if st[0] != 0 || st[1] != 0 || st[2] != 0 {
            let (op, why) = if st[2] != 0 {
                (st[2] - 1, crate::cpu::BAD_ID_MSG)
            } else if st[0] != 0 {
                (st[0] - 1, "no stencil for (opcode, type, variant)")
            } else {
                (st[1] - 1, "value does not fit its field")
            };
            let o = m.ops()[op as usize];
            let _ = std::fs::remove_file(path);
            return Err(format!("codegen error at op {op} ({o:?}): {why}"));
        }
        let l = layout.as_slice();
        let file_size = l[LF_FILE_SIZE as usize] as usize;
        tm.text_bytes = (l[LF_TEXT_WORDS as usize] * 4) as usize;
        if file_size > out.buffer().len() {
            let _ = std::fs::remove_file(path);
            return Err(format!("output {file_size} exceeds mapped bound"));
        }
        let t = Instant::now();
        if touch {
            // The GPU wrote the pages behind the VM's back: one atomic RMW per page is a write fault that marks the
            // page dirty, so the kernel cannot treat it as clean (and discard or re-read it).
            let base = out.buffer().raw().contents().as_ptr().cast::<u8>();
            for off in (0..file_size).step_by(16384) {
                unsafe { AtomicU8::from_ptr(base.add(off)).fetch_or(0, Ordering::Relaxed) };
            }
        }
        tm.touch_ms = t.elapsed().as_secs_f64() * 1e3;
        let t = Instant::now();
        out.finish(file_size, 0o755)?;
        tm.finish_ms = t.elapsed().as_secs_f64() * 1e3;
        tm.file_bytes = file_size;
        tm.total_ms = t_all.elapsed().as_secs_f64() * 1e3;
        Ok(tm)
    }
}
