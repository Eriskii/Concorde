//! The GPU's memory hierarchy over working-set size (`sil_chase`: one thread's dependent loads; `sil_read`: streaming
//! reads by many threads) and table lookups through the texture units against plain loads (`sil_gather_*`), each
//! with its CPU twin and its worst case by construction.

use std::ptr::NonNull;

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{
    MTLBuffer as _, MTLCommandBuffer, MTLCommandEncoder, MTLComputeCommandEncoder, MTLPixelFormat, MTLResourceOptions,
    MTLSize, MTLTexture, MTLTextureDescriptor, MTLTextureUsage,
};

use concorde_gpu::GpuBuffer;
use concorde_gpu::safety::{STEP_NS, STEPS_PER_US};
use concorde_mk::budget;
use concorde_mk::rig::Rig;

pub const MSL: &str = include_str!("../../shaders/mem.metal");
pub const KERNELS: &[&str] =
    &["sil_chase", "sil_read", "sil_gather_buf", "sil_gather_tbuf", "sil_gather_tex2d", "sil_copy4", "sil_fill4"];

/// The shader's caps (`CHASE_CAP`, `READ_CAP`, `GATHER_CAP`).
pub const CHASE_CAP: u32 = 50_000;
pub const READ_CAP: u32 = 4096;
pub const GATHER_CAP: u32 = 1024;

#[repr(C)]
#[derive(Clone, Copy)]
struct ChaseP {
    steps: u32,
    start: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ReadP {
    mask: u32,
    per_thread: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GatherP {
    pub mask: u32,
    pub iters: u32,
    pub smask: u32,
    pub stream: u32,
    pub width_log2: u32,
}

/// A ring of `words` u32 words whose 128-byte lines form one random cycle (word `i` of a line start holds the next
/// line's first word index). Deterministic.
pub fn ring(bytes: usize) -> Vec<u32> {
    let lines = (bytes / 128).max(2);
    let mut order: Vec<usize> = (0..lines).collect();
    let mut x = 0x2545_F491_4F6C_DD1Du64;
    for i in (1..lines).rev() {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        order.swap(i, (x % i as u64) as usize);
    }
    let mut v = vec![0u32; lines * 32];
    for k in 0..lines {
        v[order[k] * 32] = (order[(k + 1) % lines] * 32) as u32;
    }
    v
}

/// The CPU twin of `sil_chase`.
pub fn chase_twin(ring: &[u32], start: u32, steps: u32) -> u32 {
    let mut x = start;
    for _ in 0..steps.min(CHASE_CAP) {
        x = ring[x as usize];
    }
    x
}

/// Runs `sil_chase` (one thread, `steps` loads) and returns (GPU ns, the last index).
pub fn chase(r: &Rig, ring: &GpuBuffer<u32>, steps: u32) -> Result<(u64, u32), String> {
    let steps = steps.min(CHASE_CAP);
    budget::check("sil_chase", steps as f64 * STEP_NS / 1e6)?;
    let out = r.buffer(concorde_mk::rig::Mem::Shared, 32)?;
    let cmd = r.command_buffer()?;
    concorde_mk::rig::encode(&cmd, r.pso("sil_chase"), &[ring, &out], Some(&ChaseP { steps, start: 0 }), 1, 1);
    let ns = super::run(&cmd, "sil_chase")?;
    Ok((ns, out.as_slice()[0]))
}

/// The worst case (ms) of `threads` threads each making `loads` loads: the longest thread's dependent loads, or all of
/// them at the GPU's throughput.
pub fn loads_ms(threads: u64, loads: u64) -> f64 {
    let latency = loads as f64 * STEP_NS / 1e6;
    let throughput = (threads * loads) as f64 / STEPS_PER_US / 1e3;
    latency.max(throughput)
}

/// The CPU twin of `sil_read` for thread `tid` of `threads`.
pub fn read_twin(buf: &[u32], mask: u32, per_thread: u32, tid: u32, threads: u32) -> u32 {
    let mut acc = [0u32; 4];
    let mut j = tid;
    for _ in 0..per_thread.min(READ_CAP) {
        let w = (j & mask) as usize * 4;
        for k in 0..4 {
            acc[k] = acc[k].wrapping_add(buf[w + k]);
        }
        j = j.wrapping_add(threads);
    }
    acc[0] ^ acc[1] ^ acc[2] ^ acc[3]
}

/// Runs `sil_read` over the first `mask + 1` 16-byte words of `buf` with `threads` threads (a multiple of 256) of
/// `per_thread` loads each; returns (GPU ns, the per-thread results).
pub fn read(
    r: &Rig,
    buf: &GpuBuffer<u32>,
    mask: u32,
    threads: u32,
    per_thread: u32,
) -> Result<(u64, Vec<u32>), String> {
    assert!(threads.is_multiple_of(256) && (mask as usize + 1) * 4 <= buf.len());
    let per_thread = per_thread.min(READ_CAP);
    budget::check("sil_read", loads_ms(threads as u64, per_thread as u64))?;
    let out = r.buffer(concorde_mk::rig::Mem::Shared, threads as usize)?;
    let cmd = r.command_buffer()?;
    let p = ReadP { mask, per_thread };
    concorde_mk::rig::encode(&cmd, r.pso("sil_read"), &[buf, &out], Some(&p), threads as usize / 256, 256);
    let ns = super::run(&cmd, "sil_read")?;
    Ok((ns, out.as_slice().to_vec()))
}

/// The random index sequence of the gather kernels (`next_index`).
fn next_index(h: &mut u32) -> u32 {
    *h = h.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
    *h ^ (*h >> 15)
}

/// The CPU twin of every `sil_gather_*` kernel for thread `tid` of `threads`.
pub fn gather_twin(table: &[u32], big: &[u32], p: &GatherP, tid: u32, threads: u32) -> u32 {
    let mut h = tid.wrapping_mul(0x9E37_79B9).wrapping_add(1);
    let (mut acc, mut s, mut j) = (0u32, [0u32; 4], tid);
    for _ in 0..p.iters.min(GATHER_CAP) {
        acc = acc.wrapping_add(table[(next_index(&mut h) & p.mask) as usize]);
        if p.stream != 0 {
            let w = (j & p.smask) as usize * 4;
            for k in 0..4 {
                s[k] = s[k].wrapping_add(big[w + k]);
            }
            j = j.wrapping_add(threads);
        }
    }
    acc ^ s[0] ^ s[1] ^ s[2] ^ s[3]
}

/// How the gather kernels see the table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Path {
    /// Plain `device const uint*` loads.
    Buffer,
    /// A texture buffer (`texture_buffer<uint>`) over the same buffer.
    TexBuffer,
    /// A 2D texture (`texture2d<uint>`, linear, rows of 2^12 texels) over the same buffer.
    Tex2d,
}

impl Path {
    pub const ALL: [Path; 3] = [Path::Buffer, Path::TexBuffer, Path::Tex2d];

    pub fn kernel(self) -> &'static str {
        match self {
            Path::Buffer => "sil_gather_buf",
            Path::TexBuffer => "sil_gather_tbuf",
            Path::Tex2d => "sil_gather_tex2d",
        }
    }
}

/// Rows of the 2D view: 2^12 texels of 4 bytes (16 KiB, a multiple of the linear-texture row alignment).
pub const TEX_WIDTH_LOG2: u32 = 12;

/// A texture view of `buf` (no copy) for `path`, or `None` for `Path::Buffer`.
pub fn texture_view(
    buf: &GpuBuffer<u32>,
    words: usize,
    path: Path,
) -> Result<Option<Retained<ProtocolObject<dyn MTLTexture>>>, String> {
    let opts = MTLResourceOptions::StorageModeShared;
    // SAFETY: descriptors of R32Uint views that lie inside `buf` (`words` texels, rows of 16 KiB).
    let desc = unsafe {
        match path {
            Path::Buffer => return Ok(None),
            Path::TexBuffer => {
                MTLTextureDescriptor::textureBufferDescriptorWithPixelFormat_width_resourceOptions_usage(
                    MTLPixelFormat::R32Uint,
                    words,
                    opts,
                    MTLTextureUsage::ShaderRead,
                )
            }
            Path::Tex2d => {
                let w = 1usize << TEX_WIDTH_LOG2;
                assert!(words.is_multiple_of(w));
                let d = MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
                    MTLPixelFormat::R32Uint,
                    w,
                    words / w,
                    false,
                );
                d.setResourceOptions(opts);
                d.setUsage(MTLTextureUsage::ShaderRead);
                d
            }
        }
    };
    let row = (1usize << TEX_WIDTH_LOG2) * 4;
    let bytes_per_row = if path == Path::TexBuffer { words * 4 } else { row };
    buf.raw()
        .newTextureWithDescriptor_offset_bytesPerRow(&desc, 0, bytes_per_row)
        .map(Some)
        .ok_or_else(|| format!("no {path:?} view of {words} words"))
}

/// Runs one gather kernel; returns (GPU ns, per-thread results).
pub fn gather(
    r: &Rig,
    path: Path,
    table: &GpuBuffer<u32>,
    tex: Option<&ProtocolObject<dyn MTLTexture>>,
    big: &GpuBuffer<u32>,
    p: GatherP,
    threads: u32,
) -> Result<(u64, Vec<u32>), String> {
    assert!(threads.is_multiple_of(256));
    let iters = p.iters.min(GATHER_CAP) as u64;
    let loads = if p.stream != 0 { 2 * iters } else { iters };
    budget::check("sil_gather", loads_ms(threads as u64, loads))?;
    let out = r.buffer(concorde_mk::rig::Mem::Shared, threads as usize)?;
    let cmd = r.command_buffer()?;
    let enc = cmd.computeCommandEncoder().ok_or("no compute encoder")?;
    enc.setComputePipelineState(r.pso(path.kernel()));
    // SAFETY: the buffers and the texture are retained by the command buffer once bound; `p` is plain data.
    unsafe {
        match tex {
            Some(t) => enc.setTexture_atIndex(Some(t), 0),
            None => enc.setBuffer_offset_atIndex(Some(table.raw()), 0, 0),
        }
        enc.setBuffer_offset_atIndex(Some(big.raw()), 0, 1);
        enc.setBuffer_offset_atIndex(Some(out.raw()), 0, 2);
        enc.setBytes_length_atIndex(NonNull::from(&p).cast(), std::mem::size_of::<GatherP>(), 3);
    }
    enc.dispatchThreadgroups_threadsPerThreadgroup(
        MTLSize { width: threads as usize / 256, height: 1, depth: 1 },
        MTLSize { width: 256, height: 1, depth: 1 },
    );
    enc.endEncoding();
    let ns = super::run(&cmd, "sil_gather")?;
    Ok((ns, out.as_slice().to_vec()))
}
