//! GPU probes: the memory hierarchy and the texture units (`mem`), the blit engines (`blit`), the ray-tracing units
//! (`rt`). Every kernel has a CPU twin, every loop a cap the host's worst case is computed from (`concorde_mk::budget`,
//! `concorde_gpu::safety`), every command buffer's worst case is checked against the 50 ms target before its commit,
//! and the tripwire is checked before and after every command buffer.

pub mod blit;
pub mod mem;
pub mod rt;

use concorde_gpu::GpuBuffer;
use concorde_mk::rig::{self, Cmd, Rig};
use objc2_metal::MTLCommandBuffer;

/// The tripwire the guard writes after a watchdog abort.
pub fn tripwire() -> std::path::PathBuf {
    std::env::temp_dir().join("concorde-gpu.tripped")
}

/// `Err` if the tripwire is set: no GPU work may start (or go on) after a watchdog abort.
pub fn check_tripwire() -> Result<(), String> {
    let t = tripwire();
    if t.exists() { Err(format!("the GPU tripwire {} is set: stop all GPU work", t.display())) } else { Ok(()) }
}

/// A rig (guarded context, the GPU lock, a raw queue) with this crate's libraries.
pub fn rig() -> Result<Rig, String> {
    check_tripwire()?;
    let mut r = Rig::new()?;
    r.library("sil_mem", mem::MSL, mem::KERNELS)?;
    Ok(r)
}

/// Commits `cmd` (registered with the guard under `label`), waits for it watched, checks the tripwire after, and
/// returns its GPU time in ns.
pub fn run(cmd: &Cmd, label: &'static str) -> Result<u64, String> {
    check_tripwire()?;
    let flight = concorde_gpu::register_command_buffer(cmd, label);
    cmd.commit();
    let r = rig::wait(cmd, flight);
    check_tripwire()?;
    let (s, e) = r?;
    Ok(e.saturating_sub(s))
}

/// A shared buffer holding `v`.
pub fn upload(r: &Rig, v: &[u32]) -> Result<GpuBuffer<u32>, String> {
    r.ctx.upload_slice(v)
}
