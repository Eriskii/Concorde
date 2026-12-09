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
    Sha,
}

impl Stage {
    pub(super) const ALL: [Stage; 8] = [
        Stage::Measure,
        Stage::Scan,
        Stage::Layout,
        Stage::ImagePatch,
        Stage::ImageCopy,
        Stage::Emit,
        Stage::Reloc,
        Stage::Sha,
    ];

    pub(super) fn name(self) -> &'static str {
        match self {
            Stage::Measure => "measure",
            Stage::Scan => "scan",
            Stage::Layout => "layout",
            Stage::ImagePatch => "image_patch",
            Stage::ImageCopy => "image_copy",
            Stage::Emit => "emit",
            Stage::Reloc => "reloc",
            Stage::Sha => "sha256_pages",
        }
    }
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
    pub(super) n_patches: usize,
    pub(super) n_regions: usize,
    pub(super) params: LayoutParams,
    pub(super) out: &'a GpuBuffer<u8>,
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
                b.set_buffer(0, &m.ops);
                b.set_buffer(1, &self.stencils);
                b.set_buffer(2, x.sizes);
                b.set_buffer(3, x.status);
                b.set_bytes(4, &(n as u32));
                b.dispatch_threads(n, tg(p));
            }
            Stage::Scan => {
                concorde_gpu::scan::encode_scan_u32_total(ctx, b, x.sizes, x.op_off, x.total, n)?;
            }
            Stage::Layout => {
                b.bind_pipeline(ctx.pipeline("cg_layout"));
                b.set_buffer(0, x.total);
                b.set_buffer(1, x.op_off);
                b.set_buffer(2, &m.func_first_op);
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
                b.set_buffer(0, &m.ops);
                b.set_buffer(1, x.op_off);
                b.set_buffer(2, &self.stencils);
                b.set_buffer(3, &m.block_first_op);
                b.set_buffer(4, &m.func_first_op);
                b.set_buffer(5, x.layout);
                b.set_buffer(6, x.out);
                b.set_buffer(7, x.status);
                b.set_bytes(8, &(n as u32));
                b.dispatch_threads(n, tg(p));
            }
            // Rebase fixups: one thread per record, after layout and after the data image was copied.
            Stage::Reloc => {
                if x.n_relocs > 0 {
                    let p = ctx.pipeline("cg_reloc");
                    b.bind_pipeline(p);
                    b.set_buffer_offset(0, x.imgbuf, x.relocs_off);
                    b.set_buffer(1, x.op_off);
                    b.set_buffer(2, &m.func_first_op);
                    b.set_buffer(3, x.layout);
                    b.set_buffer(4, x.out);
                    b.set_bytes(5, &(x.n_relocs as u32));
                    b.dispatch_threads(x.n_relocs, tg(p));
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
/// before the copy kernel moves it; rebase records follow. Returns (blob length, regions, patches and relocs offsets, bytes).
pub(super) fn pack_image(img: &Image) -> (usize, usize, usize, usize, Vec<u8>) {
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
    v.resize(v.len() + 16, 0);
    (img.blob.len(), regions_off, patches_off, relocs_off, v)
}
