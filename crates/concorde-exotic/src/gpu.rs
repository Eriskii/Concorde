//! The dataflow kernels of `shaders/flow.metal` on the GPU: `fl_rr` (bit words, one thread per function word) and
//! `fl_sg8` (the simdgroup matrix units, one simdgroup per function of at most 8 blocks and 64 facts).
//!
//! GPU safety (rule 0): the twins are `flow::solve_rr` (per word) and `flow::solve_jacobi`; every loop of both kernels
//! runs a count from the problem the host uploaded (blocks, successors) or a host parameter, each clamped in the shader;
//! every command buffer's worst case is computed from those counts before its commit (`worst_rr`, `worst_sg8`, at
//! `concorde_gpu::safety::STEP_NS` per loop step for the longest thread plus every step at `STEPS_PER_US`) and checked
//! against the 50 ms target (`concorde_mk::budget::check`); work is split into command buffers that each fit; the
//! tripwire is checked before and after every command buffer.

use concorde_gpu::GpuBuffer;
use concorde_gpu::safety::{STEP_NS, STEPS_PER_US, TARGET_MS};
use concorde_hw::gpumx::{Arg, dispatch, with_encoder};
use concorde_mk::budget;
use concorde_mk::rig::{Rig, refuse_if_tripped, wait};

use crate::flow::{Func, Problems};

pub const SRC: &str = include_str!("../shaders/flow.metal");
pub const KERNELS: &[&str] = &["fl_rr", "fl_sg8"];
/// `FL_FUEL`: the thread ran out of passes.
pub const FUEL: u32 = u32::MAX;
const SG8_PER_TG: usize = 4;

pub struct FlowGpu {
    pub rig: Rig,
}

/// The problem in GPU buffers (shared memory: the producer could write them in place).
pub struct Dev {
    pub funcs: GpuBuffer<u32>,
    pub succ_lo: GpuBuffer<u32>,
    pub succ: GpuBuffer<u32>,
    pub uses: GpuBuffer<u64>,
    pub defs: GpuBuffer<u64>,
    pub live: GpuBuffer<u64>,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct RrP {
    n: u32,
    pass_cap: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Sg8P {
    n: u32,
    rounds: u32,
}

/// Loop steps of one `fl_rr` thread for function `f` with `pass_cap` passes: its blocks once, then per pass every block
/// and every successor edge.
pub fn rr_steps(p: &Problems, f: &Func, pass_cap: u32) -> u64 {
    let per_pass: u64 = (0..f.nb as usize).map(|i| p.succ_of(f, i).len() as u64 + 2).sum();
    f.nb as u64 + pass_cap as u64 * per_pass
}

/// Loop steps of one `fl_sg8` lane: the matrix setup (2 entries of up to 8 successors), the expansion (16), the rounds
/// (16 products and 8 elementwise steps each), the stores (8) and the packing (64), all counted as dependent loads.
pub fn sg8_steps(rounds: u32) -> u64 {
    2 * 9 + 16 + rounds.min(16) as u64 * 24 + 8 + 64
}

/// A command buffer's worst case (ms): its longest thread at `STEP_NS` a step, plus all its steps at the GPU's rate.
pub fn worst_ms(longest: u64, total: u64) -> f64 {
    longest as f64 * STEP_NS / 1e6 + total as f64 / STEPS_PER_US / 1e3
}

impl FlowGpu {
    pub fn new() -> Result<FlowGpu, String> {
        refuse_if_tripped();
        let mut rig = Rig::new()?;
        rig.library("ex_flow", SRC, KERNELS)?;
        Ok(FlowGpu { rig })
    }

    fn upload<T: Copy>(&self, v: &[T]) -> Result<GpuBuffer<T>, String> {
        let mut b: GpuBuffer<T> = self.rig.ctx.alloc_zeroed(v.len().max(16))?;
        b.as_mut_slice()[..v.len()].copy_from_slice(v);
        Ok(b)
    }

    pub fn load(&self, p: &Problems) -> Result<Dev, String> {
        let funcs: Vec<u32> = p.funcs.iter().flat_map(|f| [f.b0, f.nb, f.w, f.word0]).collect();
        Ok(Dev {
            funcs: self.upload(&funcs)?,
            succ_lo: self.upload(&p.succ_lo)?,
            succ: self.upload(&p.succ)?,
            uses: self.upload(&p.uses)?,
            defs: self.upload(&p.defs)?,
            live: self.rig.ctx.alloc_zeroed(p.words().max(16))?,
        })
    }

    /// One command buffer: worst case checked, the tripwire before and after; GPU ms.
    fn run(&self, label: &'static str, worst: f64, encode: impl FnOnce(&concorde_mk::rig::Cmd)) -> Result<f64, String> {
        budget::check(label, worst)?;
        refuse_if_tripped();
        let cmd = self.rig.command_buffer()?;
        encode(&cmd);
        let flight = concorde_gpu::register_command_buffer(&cmd, label);
        objc2_metal::MTLCommandBuffer::commit(&*cmd);
        let r = wait(&cmd, flight);
        refuse_if_tripped();
        let (s, e) = r?;
        Ok(e.saturating_sub(s) as f64 / 1e6)
    }

    /// `fl_rr` over the items `(function, word)`, cut into command buffers whose worst case fits the target. Returns
    /// the GPU ms summed, the command buffers, and each item's status (passes, or `FUEL`).
    pub fn rr(
        &self,
        p: &Problems,
        dev: &Dev,
        items: &[(u32, u32)],
        pass_cap: u32,
    ) -> Result<(f64, usize, Vec<u32>), String> {
        let steps: Vec<u64> = items.iter().map(|&(f, _)| rr_steps(p, &p.funcs[f as usize], pass_cap)).collect();
        let mut status = vec![0u32; items.len()];
        let (mut ms, mut buffers) = (0.0, 0);
        let mut lo = 0;
        while lo < items.len() {
            // Grow the buffer while its worst case stays within 80% of the target.
            let (mut hi, mut longest, mut total) = (lo, 0u64, 0u64);
            while hi < items.len() {
                let (l2, t2) = (longest.max(steps[hi]), total + steps[hi]);
                if hi > lo && worst_ms(l2, t2) > 0.8 * TARGET_MS {
                    break;
                }
                (longest, total) = (l2, t2);
                hi += 1;
            }
            let fs: Vec<u32> = items[lo..hi].iter().map(|x| x.0).collect();
            let ks: Vec<u32> = items[lo..hi].iter().map(|x| x.1).collect();
            let (bf, bk) = (self.upload(&fs)?, self.upload(&ks)?);
            let st: GpuBuffer<u32> = self.rig.ctx.alloc_zeroed((hi - lo).max(16))?;
            let prm = RrP { n: (hi - lo) as u32, pass_cap };
            ms += self.run("fl_rr", worst_ms(longest, total), |cmd| {
                with_encoder(cmd, |enc| {
                    let bufs: [&dyn Arg; 9] =
                        [&dev.funcs, &bf, &bk, &dev.succ_lo, &dev.succ, &dev.uses, &dev.defs, &dev.live, &st];
                    dispatch(enc, self.rig.pso("fl_rr"), &bufs, Some(&prm), ((hi - lo).div_ceil(256), 1), 256)
                })
            })?;
            status[lo..hi].copy_from_slice(&st.as_slice()[..hi - lo]);
            buffers += 1;
            lo = hi;
        }
        Ok((ms, buffers, status))
    }

    /// `fl_sg8` over the given functions (each of at most 8 blocks and one word), `rounds` synchronous rounds, cut into
    /// command buffers that fit. Returns the GPU ms summed and the command buffers.
    pub fn sg8(&self, p: &Problems, dev: &Dev, funcs: &[u32], rounds: u32) -> Result<(f64, usize), String> {
        for &f in funcs {
            let ff = &p.funcs[f as usize];
            assert!(ff.nb <= 8 && ff.w == 1, "fl_sg8 takes functions of at most 8 blocks and 64 facts");
        }
        let lane = sg8_steps(rounds);
        // Functions per command buffer: every lane of every simdgroup counted as a thread.
        let per =
            (((0.8 * TARGET_MS - lane as f64 * STEP_NS / 1e6) * 1e3 * STEPS_PER_US) / (32 * lane) as f64) as usize;
        let per = (per / SG8_PER_TG * SG8_PER_TG).max(SG8_PER_TG);
        let (mut ms, mut buffers) = (0.0, 0);
        for chunk in funcs.chunks(per) {
            let bf = self.upload(chunk)?;
            let prm = Sg8P { n: chunk.len() as u32, rounds };
            let worst = worst_ms(lane, lane * 32 * chunk.len() as u64);
            ms += self.run("fl_sg8", worst, |cmd| {
                with_encoder(cmd, |enc| {
                    let bufs: [&dyn Arg; 7] =
                        [&dev.funcs, &bf, &dev.succ_lo, &dev.succ, &dev.uses, &dev.defs, &dev.live];
                    dispatch(
                        enc,
                        self.rig.pso("fl_sg8"),
                        &bufs,
                        Some(&prm),
                        (chunk.len().div_ceil(SG8_PER_TG), 1),
                        32 * SG8_PER_TG,
                    )
                })
            })?;
            buffers += 1;
        }
        Ok((ms, buffers))
    }
}
