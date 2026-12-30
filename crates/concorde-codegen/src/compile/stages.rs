//! The back end's stages as encoded dispatches, and the packing of the static image upload.

use concorde_gpu::{CommandBatch, GpuBuffer, MetalContext};

use super::{Backend, LayoutParams, tg};
use crate::ir::ModuleBuf;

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
    /// Dispatched op count (`live_ops` when compacted, `m.n_ops` otherwise), scan length (`n_ops + 1` when compacted so
    /// `op_off[live_ops] == total[0]` for `cg_reloc`), and block table length (`c_blocks.len()` or `m.n_blocks`).
    pub(super) n_ops: usize,
    pub(super) n_scan: usize,
    pub(super) n_blocks: usize,
    /// The module's ops and function and block starts (compacted scratch buffers or views of the pages in use).
    pub(super) ops: &'a GpuBuffer<crate::ir::Op>,
    pub(super) func_first: &'a GpuBuffer<u32>,
    pub(super) block_first: &'a GpuBuffer<u32>,
    /// Per-op liveness bitset (`n_ops.div_ceil(32)` u32s) when `strip` is true; 1 dummy word otherwise.
    pub(super) op_live: &'a GpuBuffer<u32>,
    /// Per-op block/function start bitset (`n_ops.div_ceil(32)` u32s) gating store-to-load forwarding.
    pub(super) block_head: &'a GpuBuffer<u32>,
    /// Per-op selective far-call bitset (`n_ops.div_ceil(32)` u32s) when `far_mode == 4`, else 1 dummy word.
    pub(super) far_bits: &'a GpuBuffer<u32>,
    /// Raw ARM64 instruction words (`ModuleBuf::raw_a64`), or 1 dummy word when empty.
    pub(super) raw_a64: &'a GpuBuffer<u32>,
    pub(super) raw_a64_len: u32,
    pub(super) strip: bool,
    /// Far-call promotion flags: `0` = none, `2` = global all-far, `4` = selective per-op `far_bits`.
    pub(super) far_mode: u32,
    /// Upper bound on the number of 4 KiB pages of the output; the SHA stage launches this many threads.
    pub(super) out_pages: usize,
}

impl Backend {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn encode_mark_far_range(
        &self,
        ctx: &MetalContext,
        ops: &GpuBuffer<crate::ir::Op>,
        op_off: &GpuBuffer<u32>,
        func_first: &GpuBuffer<u32>,
        op_live: &GpuBuffer<u32>,
        far_bits: &GpuBuffer<u32>,
        n_ops: usize,
        n_funcs: usize,
        safe_reach: u32,
        strip: bool,
        base_wid: usize,
        count_wids: usize,
        b: &CommandBatch,
    ) {
        let p = ctx.pipeline("cg_mark_far");
        b.bind_pipeline(p);
        b.set_buffer(0, ops);
        b.set_buffer(1, op_off);
        b.set_buffer(2, func_first);
        b.set_buffer(3, op_live);
        b.set_buffer(4, far_bits);
        b.set_bytes(5, &[n_ops as u32, n_funcs as u32, safe_reach, strip as u32]);
        b.set_bytes(6, &(base_wid as u32));
        b.dispatch_threads(count_wids, tg(p));
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn encode_measure_range(
        &self,
        ctx: &MetalContext,
        ops: &GpuBuffer<crate::ir::Op>,
        sizes: &GpuBuffer<u32>,
        status: &GpuBuffer<u32>,
        op_live: &GpuBuffer<u32>,
        block_head: &GpuBuffer<u32>,
        block_first: &GpuBuffer<u32>,
        far_bits: &GpuBuffer<u32>,
        n_ops: usize,
        n_blocks: usize,
        strip: bool,
        far_mode: u32,
        base_gid: usize,
        count: usize,
        b: &CommandBatch,
    ) {
        let flags = (strip as u32) | far_mode;
        let p = ctx.pipeline("cg_measure");
        b.bind_pipeline(p);
        b.set_buffer(0, ops);
        b.set_buffer(1, &self.stencils);
        b.set_buffer(2, sizes);
        b.set_buffer(3, status);
        b.set_bytes(4, &[n_ops as u32, flags, base_gid as u32, n_blocks as u32]);
        b.set_buffer(5, op_live);
        b.set_buffer(6, block_head);
        b.set_buffer(7, block_first);
        b.set_buffer(8, far_bits);
        b.dispatch_threads(count, tg(p));
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn encode_measure_scan(
        &self,
        ctx: &MetalContext,
        ops: &GpuBuffer<crate::ir::Op>,
        sizes: &GpuBuffer<u32>,
        op_off: &GpuBuffer<u32>,
        total: &GpuBuffer<u32>,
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
        b: &CommandBatch,
    ) -> Result<(), String> {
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
            0,
            n_ops,
            b,
        );
        concorde_gpu::scan::encode_scan_u32_total(ctx, b, sizes, op_off, total, n_scan)
    }

    pub(super) fn encode_image_copy_range(
        &self,
        ctx: &MetalContext,
        x: &Bufs,
        base_gid: usize,
        count: usize,
        b: &CommandBatch,
    ) {
        let p = ctx.pipeline("cg_image_copy");
        b.bind_pipeline(p);
        b.set_buffer(0, x.imgbuf);
        b.set_buffer_offset(1, x.imgbuf, x.regions_off);
        b.set_buffer(2, x.layout);
        b.set_buffer(3, x.out);
        b.set_bytes(4, &[(x.blob_len / 4) as u32, x.n_regions as u32, base_gid as u32, 0u32]);
        b.dispatch_threads(count, tg(p));
    }

    pub(super) fn encode_emit_range(
        &self,
        ctx: &MetalContext,
        m: &ModuleBuf,
        x: &Bufs,
        base_gid: usize,
        count: usize,
        b: &CommandBatch,
    ) {
        let flags = (x.strip as u32) | x.far_mode;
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
        b.set_bytes(8, &[x.n_ops as u32, m.n_funcs as u32, x.n_blocks as u32, flags]);
        b.set_buffer(9, x.op_live);
        b.set_buffer(10, x.block_head);
        b.set_bytes(11, &[base_gid as u32, x.raw_a64_len]);
        b.set_buffer(12, x.far_bits);
        b.set_buffer(13, x.raw_a64);
        b.dispatch_threads(count, tg(p));
    }

    pub(super) fn encode_reloc_range(
        &self,
        ctx: &MetalContext,
        m: &ModuleBuf,
        x: &Bufs,
        base_gid: usize,
        count: usize,
        b: &CommandBatch,
    ) {
        let p = ctx.pipeline("cg_reloc");
        b.bind_pipeline(p);
        b.set_buffer_offset(0, x.imgbuf, x.relocs_off);
        b.set_buffer(1, x.op_off);
        b.set_buffer(2, x.func_first);
        b.set_buffer(3, x.layout);
        b.set_buffer(4, x.out);
        b.set_bytes(5, &[x.n_relocs as u32, m.n_funcs as u32, x.n_scan as u32, base_gid as u32]);
        b.dispatch_threads(count, tg(p));
    }

    pub(super) fn encode_unwind_range(
        &self,
        ctx: &MetalContext,
        x: &Bufs,
        base_gid: usize,
        count: usize,
        b: &CommandBatch,
    ) {
        let p = ctx.pipeline("cg_unwind");
        b.bind_pipeline(p);
        b.set_buffer_offset(0, x.imgbuf, x.unwind_off);
        b.set_buffer(1, x.op_off);
        b.set_buffer(2, x.total);
        b.set_buffer(3, x.layout);
        b.set_buffer(4, x.out);
        b.set_bytes(5, &[x.n_unwind as u32, x.n_ops as u32, base_gid as u32, 0u32]);
        b.dispatch_threads(count, tg(p));
    }

    pub(super) fn encode_add_u32_range(
        &self,
        ctx: &MetalContext,
        buf: &GpuBuffer<u32>,
        end_gid: usize,
        base_gid: usize,
        count: usize,
        addend: u32,
        b: &CommandBatch,
    ) {
        let p = ctx.pipeline("cg_add_u32");
        b.bind_pipeline(p);
        b.set_buffer(0, buf);
        b.set_bytes(1, &[end_gid as u32, base_gid as u32, addend, 0u32]);
        b.dispatch_threads(count, tg(p));
    }

    pub(super) fn encode_sha_range(
        &self,
        ctx: &MetalContext,
        x: &Bufs,
        base_page: usize,
        count: usize,
        b: &CommandBatch,
    ) {
        let p = ctx.pipeline("cg_sha_pages");
        b.bind_pipeline(p);
        b.set_buffer(0, x.out);
        b.set_buffer(1, x.layout);
        b.set_bytes(2, &(base_page as u32));
        b.dispatch_threads(count, tg(p));
    }

    pub(super) fn encode(
        &self,
        ctx: &MetalContext,
        m: &ModuleBuf,
        x: &Bufs,
        stage: Stage,
        b: &CommandBatch,
    ) -> Result<(), String> {
        let n = x.n_ops;
        match stage {
            Stage::Measure => {
                self.encode_measure_range(
                    ctx,
                    x.ops,
                    x.sizes,
                    x.status,
                    x.op_live,
                    x.block_head,
                    x.block_first,
                    x.far_bits,
                    n,
                    x.n_blocks,
                    x.strip,
                    x.far_mode,
                    0,
                    n,
                    b,
                );
            }
            Stage::Scan => {
                concorde_gpu::scan::encode_scan_u32_total(ctx, b, x.sizes, x.op_off, x.total, x.n_scan)?;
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
                self.encode_image_copy_range(ctx, x, 0, x.blob_len / 4, b);
            }
            Stage::Emit => {
                self.encode_emit_range(ctx, m, x, 0, n, b);
            }
            // Rebase fixups: one thread per record, after layout and after the data image was copied.
            Stage::Reloc => {
                if x.n_relocs > 0 {
                    self.encode_reloc_range(ctx, m, x, 0, x.n_relocs, b);
                }
            }
            // The unwind tables' code offsets: one thread per record, after the emit (op offsets) and the image copy.
            Stage::Unwind => {
                if x.n_unwind > 0 {
                    self.encode_unwind_range(ctx, x, 0, x.n_unwind, b);
                }
            }
            // One thread per 4 KiB page, sized for the worst case; threads past the real page count exit.
            Stage::Sha => {
                self.encode_sha_range(ctx, x, 0, x.out_pages, b);
            }
        }
        Ok(())
    }

    /// W136-08 (`gpucc` D4): Encodes a `cg_native_reloc_slab` dispatch patching `count` 16-byte ARM64 text relocations.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn encode_native_reloc_slab(
        &self,
        ctx: &MetalContext,
        text_words: &GpuBuffer<u32>,
        recs: &GpuBuffer<crate::native::NativeRelocSlabRec>,
        err_flag: &GpuBuffer<u32>,
        text_vm: u64,
        n_recs: usize,
        text_len_words: usize,
        base_gid: usize,
        count: usize,
        b: &CommandBatch,
    ) {
        let p = ctx.pipeline("cg_native_reloc_slab");
        b.bind_pipeline(p);
        b.set_buffer(0, text_words);
        b.set_buffer(1, recs);
        b.set_buffer(2, err_flag);
        b.set_bytes(3, &text_vm);
        b.set_bytes(4, &[n_recs as u32, text_len_words as u32, base_gid as u32, 0u32]);
        b.dispatch_threads(count, tg(p));
    }

    /// W136-08 (`gpucc` D4): Encodes a `cg_compact_unwind_slab` dispatch emitting `count` ARM64 compact-unwind
    /// second-level page entries (`511` entries / `1024` words per page) straight into `out_words`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn encode_compact_unwind_slab(
        &self,
        ctx: &MetalContext,
        entries: &GpuBuffer<crate::native::CompactUnwindInput>,
        out_words: &GpuBuffer<u32>,
        n_ents: usize,
        text_off: u32,
        base_gid: usize,
        count: usize,
        page_entries: u32,
        b: &CommandBatch,
    ) {
        let p = ctx.pipeline("cg_compact_unwind_slab");
        b.bind_pipeline(p);
        b.set_buffer(0, entries);
        b.set_buffer(1, out_words);
        b.set_bytes(2, &[n_ents as u32, text_off, base_gid as u32, page_entries]);
        b.dispatch_threads(count, tg(p));
    }
}

/// The most loop steps one `cg_emit` thread takes for a stencil op: its words plus two dependent loads per hole, the
/// largest over the stencil table (`info[2i] = word_off | n_words << 16 | n_holes << 24`, the info words run from
/// header word 3 to header word 4).
pub(super) fn stencil_steps(blob: &[u8]) -> u64 {
    let w = |i: usize| u32::from_le_bytes([blob[4 * i], blob[4 * i + 1], blob[4 * i + 2], blob[4 * i + 3]]);
    let (info, words) = (w(3) as usize, w(4) as usize);
    (info..words).step_by(2).map(|i| ((w(i) >> 16) & 0xFF) as u64 + 2 * (w(i) >> 24) as u64).max().unwrap_or(0)
}

/// Worst-case GPU time (ms) from total throughput steps and single-thread latency steps.
pub(super) fn steps_ms(steps: u64, longest_steps: u64) -> f64 {
    use concorde_gpu::safety::{STEP_NS, STEPS_PER_US};
    steps as f64 / STEPS_PER_US / 1e3 + longest_steps as f64 * STEP_NS / 1e6
}

/// Throughput steps available in a command buffer of `budget_ms` after subtracting `longest_steps` latency.
pub(super) fn budget_steps(budget_ms: f64, longest_steps: u64) -> u64 {
    use concorde_gpu::safety::{STEP_NS, STEPS_PER_US};
    let lat_ms = longest_steps as f64 * STEP_NS / 1e6;
    ((budget_ms - lat_ms).max(0.0) * STEPS_PER_US * 1e3) as u64
}

/// Maximum items (>= 1) fitting in `budget_ms` at `steps_per_item` throughput and `longest_steps` latency.
pub(super) fn chunk_cap(budget_ms: f64, steps_per_item: u64, longest_steps: u64) -> usize {
    (budget_steps(budget_ms, longest_steps) / steps_per_item.max(1)).max(1) as usize
}

/// Worst-case GPU time (ms) for a Measure + Scan pre-pass when checking whether `.text >= FAR_CALL_WORDS`.
pub(super) fn measure_scan_worst_ms(n_ops: usize, live_ops: usize) -> f64 {
    let dead_ops = n_ops.saturating_sub(live_ops) as u64;
    let steps = live_ops as u64 * (6 + 3) + dead_ops * 6;
    steps_ms(steps, 9)
}

/// The command buffer's worst case in milliseconds by construction (docs/GPU-SAFETY.md): per op `cg_measure` (6 steps),
/// the scan (3) and `cg_emit` (5 plus the largest stencil's steps); `COPYN`/`MEMCPY` write `copy_steps` exact copy-loop
/// steps; 6 steps per image word, 66 per page hashed, 3 per relocation, 12 per unwind record.
pub(super) fn worst_ms(
    x: &Bufs,
    n_ops: usize,
    live_ops: usize,
    stencil_steps: u64,
    copy_steps: u64,
    max_copy: u32,
    zero_words: u64,
) -> f64 {
    let dead_ops = n_ops.saturating_sub(live_ops) as u64;
    let steps = live_ops as u64 * (6 + 3 + 5 + stencil_steps)
        + dead_ops * 6
        + zero_words
        + copy_steps
        + (x.blob_len / 4) as u64 * 6
        + x.out_pages as u64 * 66
        + x.n_relocs as u64 * 3
        + x.n_unwind as u64 * 12;
    let longest = (max_copy as u64).max(5 + stencil_steps) + 66 + 6 * 8 + 12;
    steps_ms(steps, longest)
}
