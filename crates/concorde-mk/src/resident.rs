//! Co-residency (docs/MEGAKERNEL.md, probe 5): how many threadgroups of one dispatch are alive at the same time, by an
//! arrival counter (never by a barrier that waits for all of them), and what a grid barrier would do past that.

use concorde_gpu::GpuBuffer;
use objc2_metal::{MTLCommandBuffer, MTLComputePipelineState};

use crate::budget;
use crate::clock::now_ns;
use crate::rig::{self, Mem, Rig};

const MSL: &str = include_str!("../shaders/resident.metal");

/// GPU cores of this machine (Apple M5 Pro): each can hold at least one group of any size.
pub const CORES: usize = 20;

/// Threadgroup memory per group, bytes, of the probe's three kernels.
pub const TG_BYTES: [usize; 3] = [0, 16 << 10, 32 << 10];

#[repr(C)]
#[derive(Clone, Copy)]
struct ResParams {
    spin: u32,
    groups: u32,
    wait_all: u32,
    pad: u32,
}

fn kernel(tg_bytes: usize) -> String {
    format!("mk_resident_{}", tg_bytes >> 10)
}

/// Compiles the three kernels (once).
pub fn load(rig: &mut Rig) -> Result<(), String> {
    for b in TG_BYTES {
        let k = kernel(b);
        let src = format!(
            "#include <metal_stdlib>\nusing namespace metal;\n#define TG_WORDS {}\n#define V {}\n{MSL}",
            b / 4,
            b >> 10
        );
        rig.library(&k, &src, &[&k])?;
    }
    Ok(())
}

/// The most threads per group the kernel with `tg_bytes` of threadgroup memory allows.
pub fn max_threads(rig: &Rig, tg_bytes: usize) -> usize {
    rig.pso(&kernel(tg_bytes)).maxTotalThreadsPerThreadgroup()
}

/// The threadgroup memory the compiled kernel with `tg_bytes` really allocates.
pub fn static_tg_bytes(rig: &Rig, tg_bytes: usize) -> usize {
    rig.pso(&kernel(tg_bytes)).staticThreadgroupMemoryLength()
}

/// One dispatch of `groups` groups of `threads`, per group: (arrival, left before it arrived, most alive seen, status
/// (0 spun, 1 all arrived, 2 ran out waiting), steps).
#[derive(Debug)]
pub struct Residency {
    pub groups: Vec<[u32; 5]>,
    pub gpu_ms: f64,
    pub wall_ms: f64,
}

impl Residency {
    /// The most groups alive at once that any group saw.
    pub fn most_alive(&self) -> u32 {
        self.groups.iter().map(|g| g[2]).max().unwrap_or(0)
    }

    /// Groups that waited for all and ran out of fuel (a grid barrier would have deadlocked there).
    pub fn ran_out(&self) -> usize {
        self.groups.iter().filter(|g| g[3] == 2).count()
    }
}

/// Dispatches `groups` groups of `threads` threads with `tg_bytes` of threadgroup memory each. Each group's thread 0
/// spins `spin` steps (or, with `wait_all`, waits at most `spin` steps for every group to arrive).
pub fn run(
    rig: &Rig,
    tg_bytes: usize,
    threads: usize,
    groups: usize,
    spin: u32,
    wait_all: bool,
) -> Result<Residency, String> {
    // One polling thread per group takes at most `spin` steps of two loads each. Every group fits a core alone (1,024
    // threads and 32 KiB is the most a group may ask for), so the groups run in at most `groups / CORES` waves.
    let waves = groups.div_ceil(CORES) as f64;
    budget::check("mk_resident", waves * budget::poll_ms(1, 2 * spin as u64))?;
    let ctr = rig.buffer(Mem::Shared, 4)?;
    let out: GpuBuffer<u32> = rig.buffer(Mem::Shared, 4 * groups)?;
    let p = ResParams { spin, groups: groups as u32, wait_all: wait_all as u32, pad: 0 };
    let cmd = rig.command_buffer()?;
    rig::encode(&cmd, rig.pso(&kernel(tg_bytes)), &[&ctr, &out], Some(&p), groups, threads);
    let flight = concorde_gpu::register_command_buffer(&cmd, "mk_resident");
    let t = now_ns();
    cmd.commit();
    let (a, b) = rig::wait(&cmd, flight)?;
    let wall_ms = (now_ns() - t) as f64 / 1e6;
    let o = out.as_slice();
    let groups =
        (0..groups).map(|g| [o[4 * g], o[4 * g + 1], o[4 * g + 2], o[4 * g + 3] & 3, o[4 * g + 3] >> 2]).collect();
    Ok(Residency { groups, gpu_ms: (b - a) as f64 / 1e6, wall_ms })
}
