//! The back end's stages as encoded dispatches, and the packing of the static image upload.

use concorde_gpu::{CommandBatch, GpuBuffer, MetalContext};

use super::{Backend, LayoutParams, tg};
use crate::ir::ModuleBuf;
use crate::macho::Image;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Stage {
    Measure,
    Scan,
    Layout,
    ImagePatch,
    ImageCopy,
    Emit,
    Reloc,
    Unwind,
    Sha,
}

impl Stage {
    pub(super) const ALL: [Stage; 9] = [
        Stage::Measure,
        Stage::Scan,
        Stage::Layout,
        Stage::ImagePatch,
        Stage::ImageCopy,
        Stage::Emit,
        Stage::Reloc,
        Stage::Unwind,
        Stage::Sha,
    ];
}

/// Everything the stages read and write for one compile.
pub(super) struct Bufs<'a> {
    pub(super) sizes: &'a GpuBuffer<u32>,
    pub(super) op_off: &'a GpuBuffer<u32>,
    pub(super) total: &'a GpuBuffer<u32>,
    pub(super) layout: &'a GpuBuffer<u64>,
    pub(super) status: &'a GpuBuffer<u32>,
    pub(super) imgbuf: &'a GpuBuffer<u8>,
    pub(super) blob_len: usize,
    pub(super) regions_off: usize,
    pub(super) patches_off: usize,
    pub(super) relocs_off: usize,
    pub(super) n_relocs: usize,
    /// The unwind tables' code-offset records (`Image::unwind_recs`) in the upload.
    pub(super) unwind_off: usize,
    pub(super) n_unwind: usize,
    pub(super) n_patches: usize,
    pub(super) n_regions: usize,
    pub(super) params: LayoutParams,
    pub(super) out: &'a GpuBuffer<u8>,
    /// The module's ops and function and block starts: views of the pages they fill (`compile::used`).
    pub(super) ops: &'a GpuBuffer<crate::ir::Op>,
    pub(super) func_first: &'a GpuBuffer<u32>,
    pub(super) block_first: &'a GpuBuffer<u32>,
    /// Per-op liveness bitset (`n_ops.div_ceil(32)` u32s) when `strip` is true; 1 dummy word otherwise.
    pub(super) op_live: &'a GpuBuffer<u32>,
    pub(super) strip: bool,
    /// Upper bound on the number of 4 KiB pages of the output; the SHA stage launches this many threads.
    pub(super) out_pages: usize,
}

impl Backend {
    pub(super) fn encode(
        &self,
        ctx: &MetalContext,
        m: &ModuleBuf,
        x: &Bufs,
        stage: Stage,
        b: &CommandBatch,
    ) -> Result<(), String> {
        let n = m.n_ops;
        match stage {
            Stage::Measure => {
                let p = ctx.pipeline("cg_measure");
                b.bind_pipeline(p);
                b.set_buffer(0, x.ops);
                b.set_buffer(1, &self.stencils);
                b.set_buffer(2, x.sizes);
                b.set_buffer(3, x.status);
                b.set_bytes(4, &[n as u32, x.strip as u32]);
                b.set_buffer(5, x.op_live);
                b.dispatch_threads(n, tg(p));
            }
            Stage::Scan => {
                concorde_gpu::scan::encode_scan_u32_total(ctx, b, x.sizes, x.op_off, x.total, n)?;
            }
            Stage::Layout => {
                b.bind_pipeline(ctx.pipeline("cg_layout"));
                b.set_buffer(0, x.total);
                b.set_buffer(1, x.op_off);
                b.set_buffer(2, x.func_first);
                b.set_bytes(3, &x.params);
                b.set_buffer(4, x.layout);
                b.dispatch_threadgroups(1, 1);
            }
            Stage::ImagePatch => {
                let p = ctx.pipeline("cg_image_patch");
                b.bind_pipeline(p);
                b.set_buffer(0, x.imgbuf);
                b.set_buffer_offset(1, x.imgbuf, x.patches_off);
                b.set_buffer(2, x.layout);
                b.set_bytes(3, &(x.n_patches as u32));
                b.dispatch_threads(x.n_patches, tg(p));
            }
            Stage::ImageCopy => {
                let p = ctx.pipeline("cg_image_copy");
                b.bind_pipeline(p);
                b.set_buffer(0, x.imgbuf);
                b.set_buffer_offset(1, x.imgbuf, x.regions_off);
                b.set_buffer(2, x.layout);
                b.set_buffer(3, x.out);
                b.set_bytes(4, &[(x.blob_len / 4) as u32, x.n_regions as u32]);
                b.dispatch_threads(x.blob_len / 4, tg(p));
            }
            Stage::Emit => {
                let p = ctx.pipeline("cg_emit");
                b.bind_pipeline(p);
                b.set_buffer(0, x.ops);
                b.set_buffer(1, x.op_off);
                b.set_buffer(2, &self.stencils);
                b.set_buffer(3, x.block_first);
                b.set_buffer(4, x.func_first);
                b.set_buffer(5, x.layout);
                b.set_buffer(6, x.out);
                b.set_buffer(7, x.status);
                b.set_bytes(8, &[n as u32, m.n_funcs as u32, m.n_blocks as u32, x.strip as u32]);
                b.set_buffer(9, x.op_live);
                b.dispatch_threads(n, tg(p));
            }
            // Rebase fixups: one thread per record, after layout and after the data image was copied.
            Stage::Reloc => {
                if x.n_relocs > 0 {
                    let p = ctx.pipeline("cg_reloc");
                    b.bind_pipeline(p);
                    b.set_buffer_offset(0, x.imgbuf, x.relocs_off);
                    b.set_buffer(1, x.op_off);
                    b.set_buffer(2, x.func_first);
                    b.set_buffer(3, x.layout);
                    b.set_buffer(4, x.out);
                    b.set_bytes(5, &[x.n_relocs as u32, m.n_funcs as u32, n as u32, 0]);
                    b.dispatch_threads(x.n_relocs, tg(p));
                }
            }
            // The unwind tables' code offsets: one thread per record, after the emit (op offsets) and the image copy.
            Stage::Unwind => {
                if x.n_unwind > 0 {
                    let p = ctx.pipeline("cg_unwind");
                    b.bind_pipeline(p);
                    b.set_buffer_offset(0, x.imgbuf, x.unwind_off);
                    b.set_buffer(1, x.op_off);
                    b.set_buffer(2, x.total);
                    b.set_buffer(3, x.layout);
                    b.set_buffer(4, x.out);
                    b.set_bytes(5, &[x.n_unwind as u32, n as u32]);
                    b.dispatch_threads(x.n_unwind, tg(p));
                }
            }
            // One thread per 4 KiB page, sized for the worst case; threads past the real page count exit.
            Stage::Sha => {
                let p = ctx.pipeline("cg_sha_pages");
                b.bind_pipeline(p);
                b.set_buffer(0, x.out);
                b.set_buffer(1, x.layout);
                b.dispatch_threads(x.out_pages, tg(p));
            }
        }
        Ok(())
    }
}

/// Pack blob | regions | patches (each 16-aligned) into one upload. The patch kernel patches the blob in place
/// before the copy kernel moves it; rebase records follow, then the unwind tables' records. Returns (blob length, regions,
/// patches, relocs and unwind records offsets, bytes).
pub(super) fn pack_image(img: &Image) -> (usize, usize, usize, usize, usize, Vec<u8>) {
    let mut v = Vec::new();
    let blob_len = img.blob.len().next_multiple_of(16);
    v.extend_from_slice(&img.blob);
    v.resize(blob_len, 0);
    let regions_off = v.len();
    for r in &img.regions {
        for w in r {
            v.extend_from_slice(&w.to_le_bytes());
        }
    }
    v.resize(v.len().next_multiple_of(16), 0);
    let patches_off = v.len();
    for p in &img.patches {
        for w in p {
            v.extend_from_slice(&w.to_le_bytes());
        }
    }
    v.resize(v.len().next_multiple_of(16), 0);
    let relocs_off = v.len();
    for r in &img.relocs {
        for w in r {
            v.extend_from_slice(&w.to_le_bytes());
        }
    }
    v.resize(v.len().next_multiple_of(16), 0);
    let unwind_off = v.len();
    for r in &img.unwind_recs {
        for w in r {
            v.extend_from_slice(&w.to_le_bytes());
        }
    }
    v.resize(v.len() + 16, 0);
    (img.blob.len(), regions_off, patches_off, relocs_off, unwind_off, v)
}

/// The most loop steps one `cg_emit` thread takes for a stencil op: its words plus two dependent loads per hole, the
/// largest over the stencil table (`info[2i] = word_off | n_words << 16 | n_holes << 24`, the info words run from
/// header word 3 to header word 4).
pub(super) fn stencil_steps(blob: &[u8]) -> u64 {
    let w = |i: usize| u32::from_le_bytes([blob[4 * i], blob[4 * i + 1], blob[4 * i + 2], blob[4 * i + 3]]);
    let (info, words) = (w(3) as usize, w(4) as usize);
    (info..words).step_by(2).map(|i| ((w(i) >> 16) & 0xFF) as u64 + 2 * (w(i) >> 24) as u64).max().unwrap_or(0)
}

/// The command buffer's worst case in milliseconds by construction (docs/GPU-SAFETY.md): per op `cg_measure` (5 steps),
/// the scan (3) and `cg_emit` (4 plus the largest stencil's steps); the copies of `COPYN` and `MEMCPY` write at most the
/// words of the file (`file_bytes`, its bound); 6 steps per image word, 66 per page hashed, 3 per relocation, 12 per
/// unwind record (two loads, at most 8 byte stores). The longest
/// threads, one per stage in a row: the module's largest copy (`max_copy` bytes: 32 at a time, then at most 7 smaller
/// moves) or the largest stencil in `cg_emit`, a page in `cg_sha_pages`, a few steps in the rest.
pub(super) fn worst_ms(
    x: &Bufs,
    n_ops: usize,
    live_ops: usize,
    stencil_steps: u64,
    file_bytes: u64,
    max_copy: u32,
) -> f64 {
    use concorde_gpu::safety::{STEP_NS, STEPS_PER_US};
    let dead_ops = n_ops.saturating_sub(live_ops) as u64;
    let steps = live_ops as u64 * (6 + 3 + 5 + stencil_steps)
        + dead_ops * 6
        + file_bytes / 8
        + (x.blob_len / 4) as u64 * 6
        + x.out_pages as u64 * 66
        + x.n_relocs as u64 * 3
        + x.n_unwind as u64 * 12;
    let longest = ((max_copy >> 5) as u64 + 7).max(5 + stencil_steps) + 66 + 6 * 8 + 12;
    steps as f64 / STEPS_PER_US / 1e3 + longest as f64 * STEP_NS / 1e6
}
