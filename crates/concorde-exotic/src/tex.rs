//! Lossless GPU compression for a bandwidth-bound pass: a column of u32 words read once by a compute kernel from a
//! plain buffer, from a private `R32Uint` texture without GPU-optimized contents (stored plainly), and from the same
//! with GPU-optimized contents (Metal's lossless compression, `MTLTextureCompressionType::Lossless`, the default),
//! filled by a blit or by a compute kernel (the producer writing the texture itself). `shaders/tex.metal` has the
//! kernels; `fold_twin` is their twin.
//!
//! GPU safety (rule 0): every loop runs `k` steps (host-set, clamped in the shader to `TX_K_CAP`); every command
//! buffer's worst case is computed before its commit (reads: the longest thread's `k` loads at
//! `concorde_gpu::safety::STEP_NS` plus every load at `STEPS_PER_US`; blits and copies at 20 GB/s, as
//! `concorde-silicon` charges them) and checked against the 50 ms target; the tripwire before and after.

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{
    MTLBlitCommandEncoder, MTLCommandBuffer, MTLCommandEncoder, MTLComputeCommandEncoder, MTLDevice, MTLOrigin,
    MTLPixelFormat, MTLSize, MTLStorageMode, MTLTexture, MTLTextureDescriptor, MTLTextureType, MTLTextureUsage,
};

use concorde_gpu::GpuBuffer;
use concorde_gpu::safety::{STEP_NS, STEPS_PER_US};
use concorde_mk::budget;
use concorde_mk::rig::{Cmd, Rig, refuse_if_tripped, wait};

pub const SRC: &str = include_str!("../shaders/tex.metal");
pub const KERNELS: &[&str] = &["tx_read_buf", "tx_read_tex", "tx_write_tex", "tx_read_buf8"];
pub const K_CAP: u32 = 256;
/// The rate copies are charged at for their worst case (bytes per ms): 20 GB/s.
const COPY_BYTES_PER_MS: f64 = 20e6;

pub type Texture = Retained<ProtocolObject<dyn MTLTexture>>;

#[repr(C)]
#[derive(Clone, Copy)]
struct TxP {
    w: u32,
    h: u32,
    k: u32,
}

pub struct Tex {
    pub rig: Rig,
}

/// The twin of `tx_read_buf` and `tx_read_tex` over the words `data` (a `w x h` grid, row-major).
pub fn fold_twin(data: &[u32], w: usize, h: usize, k: usize) -> Vec<u32> {
    let k = k.min(K_CAP as usize);
    let rows = h / k.max(1);
    let mut out = vec![0u32; w * rows];
    for y in 0..rows {
        for x in 0..w {
            let mut acc = 0u32;
            for i in 0..k {
                acc = acc.wrapping_mul(31).wrapping_add(data[(y * k + i) * w + x]);
            }
            out[y * w + x] = acc;
        }
    }
    out
}

fn read_worst_ms(w: usize, h: usize, k: usize) -> f64 {
    k as f64 * STEP_NS / 1e6 + (w * h) as f64 / STEPS_PER_US / 1e3
}

impl Tex {
    pub fn new() -> Result<Tex, String> {
        refuse_if_tripped();
        let mut rig = Rig::new()?;
        rig.library("ex_tex", SRC, KERNELS)?;
        Ok(Tex { rig })
    }

    fn run(&self, label: &'static str, worst: f64, encode: impl FnOnce(&Cmd)) -> Result<f64, String> {
        budget::check(label, worst)?;
        refuse_if_tripped();
        let cmd = self.rig.command_buffer()?;
        encode(&cmd);
        let flight = concorde_gpu::register_command_buffer(&cmd, label);
        cmd.commit();
        let r = wait(&cmd, flight);
        refuse_if_tripped();
        let (s, e) = r?;
        Ok(e.saturating_sub(s) as f64 / 1e6)
    }

    /// A private `w x h` `R32Uint` texture; `optimized`: GPU-optimized contents (lossless compression allowed);
    /// `write`: shader-writable too.
    pub fn texture(&self, w: usize, h: usize, optimized: bool, write: bool) -> Result<Texture, String> {
        let d = MTLTextureDescriptor::new();
        d.setTextureType(MTLTextureType::Type2D);
        d.setPixelFormat(MTLPixelFormat::R32Uint);
        // SAFETY: sizes within the device's limits (checked by the callers: at most 16,384 a side).
        unsafe {
            d.setWidth(w);
            d.setHeight(h);
        }
        d.setStorageMode(MTLStorageMode::Private);
        d.setUsage(if write {
            MTLTextureUsage::ShaderRead | MTLTextureUsage::ShaderWrite
        } else {
            MTLTextureUsage::ShaderRead
        });
        d.setAllowGPUOptimizedContents(optimized);
        self.rig.device().newTextureWithDescriptor(&d).ok_or_else(|| "no texture".to_string())
    }

    /// Fills `t` from `src` with a blit (the blit writes the texture's own layout, compressed when allowed). GPU ms.
    pub fn fill_blit(&self, src: &GpuBuffer<u32>, t: &Texture, w: usize, h: usize) -> Result<f64, String> {
        self.run("tx_blit", (w * h * 8) as f64 / COPY_BYTES_PER_MS, |cmd| {
            let enc = cmd.blitCommandEncoder().expect("blit encoder");
            // SAFETY: the buffer holds `w * h` words; the texture is `w x h`.
            unsafe {
                enc.copyFromBuffer_sourceOffset_sourceBytesPerRow_sourceBytesPerImage_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin(
                    src.raw(),
                    0,
                    w * 4,
                    w * h * 4,
                    MTLSize { width: w, height: h, depth: 1 },
                    t,
                    0,
                    0,
                    MTLOrigin { x: 0, y: 0, z: 0 },
                );
            }
            enc.endEncoding();
        })
    }

    /// Fills `t` (shader-writable) from `src` with `tx_write_tex`. GPU ms.
    pub fn fill_kernel(&self, src: &GpuBuffer<u32>, t: &Texture, w: usize, h: usize) -> Result<f64, String> {
        let p = TxP { w: w as u32, h: h as u32, k: 1 };
        self.run("tx_write_tex", read_worst_ms(w, h, 1) + (w * h * 8) as f64 / COPY_BYTES_PER_MS, |cmd| {
            let enc = cmd.computeCommandEncoder().expect("compute encoder");
            enc.setComputePipelineState(self.rig.pso("tx_write_tex"));
            // SAFETY: resources retained by the command buffer; `p` is plain data.
            unsafe {
                enc.setBuffer_offset_atIndex(Some(src.raw()), 0, 0);
                enc.setTexture_atIndex(Some(t), 0);
                enc.setBytes_length_atIndex(std::ptr::NonNull::from(&p).cast(), std::mem::size_of::<TxP>(), 1);
            }
            enc.dispatchThreadgroups_threadsPerThreadgroup(
                MTLSize { width: w.div_ceil(32), height: h.div_ceil(8), depth: 1 },
                MTLSize { width: 32, height: 8, depth: 1 },
            );
            enc.endEncoding();
        })
    }

    /// The fold over a buffer (`tex == None`) or a texture; returns (GPU ms, the folds).
    pub fn read(
        &self,
        buf: Option<&GpuBuffer<u32>>,
        tex: Option<&Texture>,
        w: usize,
        h: usize,
        k: usize,
    ) -> Result<(f64, Vec<u32>), String> {
        let k = k.min(K_CAP as usize);
        let rows = h / k;
        let out: GpuBuffer<u32> = self.rig.ctx.alloc_zeroed((w * rows).max(16))?;
        let p = TxP { w: w as u32, h: h as u32, k: k as u32 };
        let label = if tex.is_some() { "tx_read_tex" } else { "tx_read_buf" };
        let ms = self.run(label, read_worst_ms(w, h, k), |cmd| {
            let enc = cmd.computeCommandEncoder().expect("compute encoder");
            enc.setComputePipelineState(self.rig.pso(label));
            // SAFETY: as above.
            unsafe {
                match (buf, tex) {
                    (_, Some(t)) => {
                        enc.setTexture_atIndex(Some(t), 0);
                        enc.setBuffer_offset_atIndex(Some(out.raw()), 0, 0);
                        enc.setBytes_length_atIndex(std::ptr::NonNull::from(&p).cast(), std::mem::size_of::<TxP>(), 1);
                    }
                    (Some(b), None) => {
                        enc.setBuffer_offset_atIndex(Some(b.raw()), 0, 0);
                        enc.setBuffer_offset_atIndex(Some(out.raw()), 0, 1);
                        enc.setBytes_length_atIndex(std::ptr::NonNull::from(&p).cast(), std::mem::size_of::<TxP>(), 2);
                    }
                    (None, None) => panic!("nothing to read"),
                }
            }
            enc.dispatchThreadgroups_threadsPerThreadgroup(
                MTLSize { width: w.div_ceil(32), height: rows.div_ceil(8), depth: 1 },
                MTLSize { width: 32, height: 8, depth: 1 },
            );
            enc.endEncoding();
        })?;
        Ok((ms, out.as_slice()[..w * rows].to_vec()))
    }

    /// The fold over the column narrowed to bytes (`tx_read_buf8`); returns (GPU ms, the folds), equal to
    /// `fold_twin` of the widened values.
    pub fn read8(&self, buf: &GpuBuffer<u8>, w: usize, h: usize, k: usize) -> Result<(f64, Vec<u32>), String> {
        let k = k.min(K_CAP as usize);
        let rows = h / k;
        let out: GpuBuffer<u32> = self.rig.ctx.alloc_zeroed((w * rows).max(16))?;
        let p = TxP { w: w as u32, h: h as u32, k: k as u32 };
        let ms = self.run("tx_read_buf8", read_worst_ms(w, h, k), |cmd| {
            let enc = cmd.computeCommandEncoder().expect("compute encoder");
            enc.setComputePipelineState(self.rig.pso("tx_read_buf8"));
            // SAFETY: resources retained by the command buffer; `p` is plain data.
            unsafe {
                enc.setBuffer_offset_atIndex(Some(buf.raw()), 0, 0);
                enc.setBuffer_offset_atIndex(Some(out.raw()), 0, 1);
                enc.setBytes_length_atIndex(std::ptr::NonNull::from(&p).cast(), std::mem::size_of::<TxP>(), 2);
            }
            enc.dispatchThreadgroups_threadsPerThreadgroup(
                MTLSize { width: w.div_ceil(32), height: rows.div_ceil(8), depth: 1 },
                MTLSize { width: 32, height: 8, depth: 1 },
            );
            enc.endEncoding();
        })?;
        Ok((ms, out.as_slice()[..w * rows].to_vec()))
    }

    pub fn upload8(&self, v: &[u8]) -> Result<GpuBuffer<u8>, String> {
        let mut b: GpuBuffer<u8> = self.rig.ctx.alloc_zeroed(v.len().max(16))?;
        b.as_mut_slice()[..v.len()].copy_from_slice(v);
        Ok(b)
    }

    pub fn upload(&self, v: &[u32]) -> Result<GpuBuffer<u32>, String> {
        self.rig.ctx.upload_slice(v)
    }
}
