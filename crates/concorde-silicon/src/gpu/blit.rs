//! The blit encoder's copies and fills against compute copies (`sil_copy4`, `sil_fill4`) and the CPU's `memcpy`: start
//! latency, throughput, and whether a blit runs beside compute work on another queue and beside the CPU without
//! slowing them.

use std::ptr::NonNull;

use objc2_foundation::NSRange;
use objc2_metal::{MTLBlitCommandEncoder, MTLCommandBuffer, MTLCommandEncoder, MTLDevice};

use concorde_gpu::GpuBuffer;
use concorde_mk::budget;
use concorde_mk::rig::{self, Cmd, Queue, Rig};

/// The slowest a blit or a compute copy is assumed to move bytes when its worst case is computed (GB/s): a tenth of the
/// measured 200+ (so a 512 MiB copy is charged 27 ms).
pub const WORST_GBPS: f64 = 20.0;

/// The worst case (ms) of moving `bytes`.
pub fn move_ms(bytes: usize) -> f64 {
    bytes as f64 / (WORST_GBPS * 1e9) * 1e3
}

#[repr(C)]
#[derive(Clone, Copy)]
struct CopyP {
    n4: u32,
    per_thread: u32,
    value: u32,
}

/// Encodes a blit copy of `bytes` from `src` to `dst` into `cmd`.
pub fn encode_copy(cmd: &Cmd, src: &GpuBuffer<u32>, dst: &GpuBuffer<u32>, bytes: usize) -> Result<(), String> {
    budget::check("blit copy", move_ms(bytes))?;
    let enc = cmd.blitCommandEncoder().ok_or("no blit encoder")?;
    // SAFETY: both ranges lie inside their buffers (asserted); the buffers are retained by the command buffer.
    unsafe {
        assert!(bytes <= src.byte_len() && bytes <= dst.byte_len());
        enc.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(src.raw(), 0, dst.raw(), 0, bytes);
    }
    enc.endEncoding();
    Ok(())
}

/// Encodes a blit fill of the first `bytes` of `dst` with `value` into `cmd`.
pub fn encode_fill(cmd: &Cmd, dst: &GpuBuffer<u32>, bytes: usize, value: u8) -> Result<(), String> {
    budget::check("blit fill", move_ms(bytes))?;
    assert!(bytes <= dst.byte_len());
    let enc = cmd.blitCommandEncoder().ok_or("no blit encoder")?;
    enc.fillBuffer_range_value(dst.raw(), NSRange::new(0, bytes), value);
    enc.endEncoding();
    Ok(())
}

/// The threads and loads per thread of a compute copy or fill of `bytes` (16 bytes per load).
fn grid(bytes: usize) -> (u32, u32) {
    let n4 = bytes.div_ceil(16);
    let threads = (n4.div_ceil(256) * 256).clamp(256, 1 << 18) as u32;
    let per = n4.div_ceil(threads as usize) as u32;
    assert!(per <= super::mem::READ_CAP, "a compute copy of {bytes} bytes needs more than READ_CAP loads per thread");
    (threads, per)
}

/// Encodes `sil_copy4` (or `sil_fill4` with no `src`) over `bytes` into `cmd`.
pub fn encode_compute(
    r: &Rig,
    cmd: &Cmd,
    src: Option<&GpuBuffer<u32>>,
    dst: &GpuBuffer<u32>,
    bytes: usize,
) -> Result<(), String> {
    budget::check("compute copy", move_ms(bytes))?;
    let (threads, per_thread) = grid(bytes);
    let p = CopyP { n4: bytes.div_ceil(16) as u32, per_thread, value: 0x5a5a_5a5a };
    match src {
        Some(s) => rig::encode(cmd, r.pso("sil_copy4"), &[s, dst], Some(&p), threads as usize / 256, 256),
        None => rig::encode(cmd, r.pso("sil_fill4"), &[dst], Some(&p), threads as usize / 256, 256),
    }
    Ok(())
}

/// A second command queue (work on it may run beside the rig's queue).
pub fn second_queue(r: &Rig) -> Result<Queue, String> {
    r.device().newCommandQueue().ok_or_else(|| "no second queue".to_string())
}

/// Commits every command buffer of `cmds` (one per queue, made by the caller), waits for all, and returns each one's
/// GPU (start, end) in ns, with the tripwire checked before and after.
pub fn run_all(cmds: &[(&Cmd, &'static str)]) -> Result<Vec<(u64, u64)>, String> {
    super::check_tripwire()?;
    let flights: Vec<u64> = cmds.iter().map(|(c, l)| concorde_gpu::register_command_buffer(c, l)).collect();
    for (c, _) in cmds {
        c.commit();
    }
    let mut out = vec![];
    for ((c, _), f) in cmds.iter().zip(flights) {
        out.push(rig::wait(c, f));
    }
    super::check_tripwire()?;
    out.into_iter().collect()
}

/// A CPU copy of `src` into `dst` on `threads` threads (each a contiguous share); seconds.
pub fn cpu_copy(dst: &mut [u8], src: &[u8], threads: usize) -> f64 {
    let t = std::time::Instant::now();
    let per = dst.len().div_ceil(threads);
    std::thread::scope(|s| {
        for (d, c) in dst.chunks_mut(per).zip(src.chunks(per)) {
            s.spawn(move || d.copy_from_slice(c));
        }
    });
    t.elapsed().as_secs_f64()
}

/// The bytes of a shared buffer, writable by the CPU (nothing on the GPU may use it meanwhile).
pub fn bytes_mut(b: &mut GpuBuffer<u32>) -> &mut [u8] {
    let n = b.byte_len();
    // SAFETY: the buffer's contents are `n` bytes of shared memory, borrowed mutably through `b`.
    unsafe { std::slice::from_raw_parts_mut(NonNull::new(b.as_mut_slice().as_mut_ptr()).unwrap().as_ptr().cast(), n) }
}
