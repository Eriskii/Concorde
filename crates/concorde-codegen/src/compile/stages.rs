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
    pub(super) strip: bool,
    /// Promote near direct calls (`OP_CALL`/`OP_TAILCALL` `sub = 0`) to far `adrp`/`add`/`blr` (`sub = 1`).
    pub(super) far_calls: bool,
    /// Upper bound on the number of 4 KiB pages of the output; the SHA stage launches this many threads.
    pub(super) out_pages: usize,
}

impl Backend {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn encode_measure_range(
        &self,
        ctx: &MetalContext,
        ops: &GpuBuffer<crate::ir::Op>,
        sizes: &GpuBuffer<u32>,
        status: &GpuBuffer<u32>,
        op_live: &GpuBuffer<u32>,
        block_head: &GpuBuffer<u32>,
        n_ops: usize,
        strip: bool,
        far_calls: bool,
        base_gid: usize,
        count: usize,
        b: &CommandBatch,
    ) {
        let flags = (strip as u32) | ((far_calls as u32) << 1);
        let p = ctx.pipeline("cg_measure");
        b.bind_pipeline(p);
        b.set_buffer(0, ops);
        b.set_buffer(1, &self.stencils);
        b.set_buffer(2, sizes);
        b.set_buffer(3, status);
        b.set_bytes(4, &[n_ops as u32, flags, base_gid as u32, 0u32]);
        b.set_buffer(5, op_live);
        b.set_buffer(6, block_head);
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
        n_ops: usize,
        n_scan: usize,
        strip: bool,
        far_calls: bool,
        b: &CommandBatch,
    ) -> Result<(), String> {
        self.encode_measure_range(ctx, ops, sizes, status, op_live, block_head, n_ops, strip, far_calls, 0, n_ops, b);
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
        let flags = (x.strip as u32) | ((x.far_calls as u32) << 1);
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
        b.set_bytes(11, &(base_gid as u32));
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
                    ctx, x.ops, x.sizes, x.status, x.op_live, x.block_head, n, x.strip, x.far_calls, 0, n, b,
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
}

/// Byte length required by [`pack_image_into`].
pub(super) fn pack_image_size(img: &Image) -> usize {
    img.blob.len().next_multiple_of(16)
        + (img.regions.len() + img.patches.len() + img.relocs.len() + img.unwind_recs.len()) * 16
        + 16
}

/// Pack blob | regions | patches | relocs | unwind_recs (each 16-aligned) straight into `dst` (unified-memory scratch
/// buffer, avoiding an intermediate `Vec<u8>` copy). When `remap` is `Some`, remaps unwind record op indices on the
/// fly for live-op compaction. Parallelizes large `blob` copies and `relocs`/`unwind_recs` packing across
/// `shared_pool()` (100% deterministic, bit-identical to serial). Returns `(blob_len, regions_off, patches_off,
/// relocs_off, unwind_off)`.
pub(super) fn pack_image_into(
    img: &Image,
    dst: &mut [u8],
    remap: Option<&(dyn Fn(u32) -> u32 + Sync)>,
) -> (usize, usize, usize, usize, usize) {
    let blob_len = img.blob.len().next_multiple_of(16);
    let regions_off = blob_len;
    let patches_off = regions_off + img.regions.len() * 16;
    let relocs_off = patches_off + img.patches.len() * 16;
    let unwind_off = relocs_off + img.relocs.len() * 16;
    let end_pos = unwind_off + img.unwind_recs.len() * 16;
    assert!(dst.len() >= end_pos + 16);

    const BLOB_PAR_MIN: usize = 4 << 20;
    const BLOB_CHUNK: usize = 1 << 20;
    if img.blob.len() >= BLOB_PAR_MIN {
        let src_base = img.blob.as_ptr() as usize;
        let dst_base = dst.as_mut_ptr() as usize;
        let blen = img.blob.len();
        crate::cpu::par_chunks(concorde_cpu::shared_pool(), blen.div_ceil(BLOB_CHUNK), 1, &|lo, hi| {
            let src = src_base as *const u8;
            let out = dst_base as *mut u8;
            for k in lo..hi {
                let at = k * BLOB_CHUNK;
                let len = (blen - at).min(BLOB_CHUNK);
                // SAFETY: disjoint 1 MiB slices within `img.blob` and `dst[..blen]`.
                unsafe { std::ptr::copy_nonoverlapping(src.add(at), out.add(at), len) };
            }
        });
    } else {
        dst[..img.blob.len()].copy_from_slice(&img.blob);
    }
    dst[img.blob.len()..blob_len].fill(0);

    #[inline]
    unsafe fn put_rec(p: *mut u8, r: [u32; 4]) {
        for (k, w) in r.into_iter().enumerate() {
            let bytes = w.to_le_bytes();
            // SAFETY: caller guarantees `p..p+16` is valid and uniquely owned.
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), p.add(k * 4), 4) };
        }
    }

    let dst_base = dst.as_mut_ptr() as usize;
    // SAFETY: `regions_off` and `patches_off` are disjoint and within `dst[..relocs_off]`.
    unsafe {
        let out = dst_base as *mut u8;
        for (i, &r) in img.regions.iter().enumerate() {
            put_rec(out.add(regions_off + i * 16), r);
        }
        for (i, &p) in img.patches.iter().enumerate() {
            put_rec(out.add(patches_off + i * 16), p);
        }
    }

    if img.relocs.len() + img.unwind_recs.len() >= 16_384 {
        let pool = concorde_cpu::shared_pool();
        if !img.relocs.is_empty() {
            let relocs = img.relocs.as_slice();
            crate::cpu::par_chunks(pool, relocs.len(), 4096, &|lo, hi| {
                let out = dst_base as *mut u8;
                for (j, &r) in relocs[lo..hi].iter().enumerate() {
                    // SAFETY: disjoint 16-byte slots within `dst[relocs_off..unwind_off]`.
                    unsafe { put_rec(out.add(relocs_off + (lo + j) * 16), r) };
                }
            });
        }
        if !img.unwind_recs.is_empty() {
            let recs = img.unwind_recs.as_slice();
            crate::cpu::par_chunks(pool, recs.len(), 4096, &|lo, hi| {
                let out = dst_base as *mut u8;
                for (j, &(mut r)) in recs[lo..hi].iter().enumerate() {
                    if let Some(map) = remap {
                        r[2] = map(r[2]);
                        if (r[1] & 0xFF) == crate::unwind::R_DIFF {
                            r[3] = map(r[3]);
                        }
                    }
                    // SAFETY: disjoint 16-byte slots within `dst[unwind_off..end_pos]`.
                    unsafe { put_rec(out.add(unwind_off + (lo + j) * 16), r) };
                }
            });
        }
    } else {
        // SAFETY: disjoint 16-byte slots within `dst[relocs_off..end_pos]`.
        unsafe {
            let out = dst_base as *mut u8;
            for (i, &r) in img.relocs.iter().enumerate() {
                put_rec(out.add(relocs_off + i * 16), r);
            }
            for (i, &(mut r)) in img.unwind_recs.iter().enumerate() {
                if let Some(map) = remap {
                    r[2] = map(r[2]);
                    if (r[1] & 0xFF) == crate::unwind::R_DIFF {
                        r[3] = map(r[3]);
                    }
                }
                put_rec(out.add(unwind_off + i * 16), r);
            }
        }
    }
    dst[end_pos..end_pos + 16].fill(0);
    (img.blob.len(), regions_off, patches_off, relocs_off, unwind_off)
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
    let longest = ((max_copy >> 5) as u64 + 7).max(5 + stencil_steps) + 66 + 6 * 8 + 12;
    steps_ms(steps, longest)
}
