//! The hybrid runtime prototype (docs/MEGAKERNEL.md, "The hybrid runtime"): one instruction graph, each instruction
//! on the CPU or the GPU, run by CPU worker threads and by bounded GPU leases at the same time, shaped by what phase 0
//! measured. A running kernel and the CPU cannot see each other's writes, so they meet at lease boundaries only:
//!
//! - the GPU's instructions are one queue; a lease claims entries `lo..hi` in order (`hybrid.metal`), where `lo` is
//!   the first entry not done and `hi` the first whose CPU inputs are not done yet when the lease is committed;
//! - done flags of GPU entries live in a buffer the GPU writes and the CPU reads after the lease completed; CPU entries'
//!   flags live in CPU memory (the GPU never needs them: `hi` already waited for them);
//! - CPU workers claim the CPU's entries in order and wait (bounded) for their inputs; a GPU input counts as done when
//!   the scheduler saw its lease complete, not when its flag first shows (the flush may not be in order);
//! - a lease that runs out of fuel just ends: entries it claimed and did not run are claimed again by the next one
//!   (instructions are single assignment and deterministic, so running one twice is harmless).
//!
//! The CPU twin is plain sequential evaluation (`Hybrid::run_cpu`).

use std::sync::atomic::Ordering::{Acquire, Relaxed, Release};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize};

use objc2_metal::MTLCommandBuffer;

use crate::budget;
use crate::clock::now_ns;
use crate::rig::{self, Mem, Rig, word};
use crate::vm::{Ins, NONE, OP_ADD, OP_MIX, Rng};

pub const MSL: &str = include_str!("../shaders/hybrid.metal");

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Side {
    Cpu,
    Gpu,
}

/// One instruction in the global order: value `inputs + k` = op(value a, value b) + imm. Values below `inputs` are
/// the inputs.
#[derive(Clone, Copy, Debug)]
pub struct HOp {
    pub side: Side,
    pub op: u32,
    pub a: u32,
    pub b: u32,
    pub imm: u32,
}

/// Where the values live in memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Layout {
    /// Value k at word k: the CPU's and the GPU's results share cache lines.
    Interleaved,
    /// The inputs, then the GPU's results, then the CPU's, each region starting on a 256-byte boundary.
    Split,
}

#[derive(Clone, Copy, Debug)]
struct CpuIns {
    op: u32,
    a: u32,
    b: u32,
    dst: u32,
    imm: u32,
    /// The entries it reads: (side, index in that side's queue); `NONE` index for none.
    deps: [(Side, u32); 2],
}

/// A graph ready to run.
pub struct Hybrid {
    gpu: Vec<Ins>,
    /// The CPU entries each GPU entry reads (`NONE` for none).
    gpu_needs: Vec<[u32; 2]>,
    cpu: Vec<CpuIns>,
    /// Each op's (side, index in its queue).
    at: Vec<(Side, u32)>,
    ops: Vec<HOp>,
    inputs: u32,
    /// The word of each value.
    word_of: Vec<u32>,
    words: u32,
    mem: Vec<u32>,
}

fn align(w: u32) -> u32 {
    w.next_multiple_of(64)
}

impl Hybrid {
    /// Lays out `ops` over `inputs` (the input values' initial words) and splits them into the two queues.
    pub fn build(ops: &[HOp], inputs: &[u32], layout: Layout) -> Result<Hybrid, String> {
        let ni = inputs.len() as u32;
        let ng = ops.iter().filter(|o| o.side == Side::Gpu).count() as u32;
        let (mut word_of, mut next_g, mut next_c) = ((0..ni).collect::<Vec<u32>>(), align(ni), align(align(ni) + ng));
        // (side, index in its queue) of each op.
        let mut at: Vec<(Side, u32)> = Vec::new();
        let (mut gpu, mut gpu_needs, mut cpu) = (Vec::new(), Vec::new(), Vec::new());
        for (k, o) in ops.iter().enumerate() {
            let v = ni + k as u32;
            if o.a >= v || o.b >= v || !(o.op == OP_ADD || o.op == OP_MIX) {
                return Err(format!("op {k} reads a value not made before it, or is not ADD/MIX: {o:?}"));
            }
            let dst = match (layout, o.side) {
                (Layout::Interleaved, _) => v,
                (Layout::Split, Side::Gpu) => post(&mut next_g),
                (Layout::Split, Side::Cpu) => post(&mut next_c),
            };
            word_of.push(dst);
            let dep = |x: u32| if x < ni { (Side::Cpu, NONE) } else { at[(x - ni) as usize] };
            let deps = [dep(o.a), dep(o.b)];
            let (a, b) = (word_of[o.a as usize], word_of[o.b as usize]);
            match o.side {
                Side::Gpu => {
                    let g = |s: Side| deps.iter().filter(|d| d.0 == s && d.1 != NONE).map(|d| d.1).collect::<Vec<_>>();
                    let (gw, cw) = (g(Side::Gpu), g(Side::Cpu));
                    let w = |v: &[u32], i: usize| v.get(i).copied().unwrap_or(NONE);
                    let ins = Ins {
                        op: o.op,
                        a,
                        b,
                        dst,
                        imm: o.imm,
                        sig: NONE,
                        wc0: w(&gw, 0),
                        wc1: w(&gw, 1),
                        ..Ins::default()
                    };
                    at.push((Side::Gpu, gpu.len() as u32));
                    gpu.push(ins);
                    gpu_needs.push([w(&cw, 0), w(&cw, 1)]);
                }
                Side::Cpu => {
                    at.push((Side::Cpu, cpu.len() as u32));
                    cpu.push(CpuIns { op: o.op, a, b, dst, imm: o.imm, deps });
                }
            }
        }
        let words = match layout {
            Layout::Interleaved => ni + ops.len() as u32,
            Layout::Split => next_c,
        };
        let mut mem = vec![0u32; words as usize];
        mem[..ni as usize].copy_from_slice(inputs);
        Ok(Hybrid { gpu, gpu_needs, cpu, at, ops: ops.to_vec(), inputs: ni, word_of, words, mem })
    }

    pub fn gpu_len(&self) -> usize {
        self.gpu.len()
    }

    pub fn cpu_len(&self) -> usize {
        self.cpu.len()
    }

    /// Every value, by sequential evaluation: what any run must produce.
    pub fn run_cpu(&self) -> Vec<u32> {
        let mut v: Vec<u32> = self.mem[..self.inputs as usize].to_vec();
        for o in &self.ops {
            let (x, y) = (v[o.a as usize], v[o.b as usize]);
            v.push(apply(o.op, x, y, o.imm));
        }
        v
    }

    /// The two queues as encoded (words, not values), run on the CPU in the global order: the memory a run must
    /// leave. Checks the layout and the encoding without a GPU.
    pub fn run_queues_cpu(&self) -> Vec<u32> {
        let mut m = self.mem.clone();
        for &(side, i) in &self.at {
            let (op, a, b, dst, imm) = match side {
                Side::Gpu => {
                    let g = &self.gpu[i as usize];
                    (g.op, g.a, g.b, g.dst, g.imm)
                }
                Side::Cpu => {
                    let c = &self.cpu[i as usize];
                    (c.op, c.a, c.b, c.dst, c.imm)
                }
            };
            m[dst as usize] = apply(op, m[a as usize], m[b as usize], imm);
        }
        m
    }

    /// The values of a run's memory, in value order.
    pub fn values(&self, mem: &[u32]) -> Vec<u32> {
        self.word_of.iter().map(|&w| mem[w as usize]).collect()
    }
}

/// The memory's words for the CPU workers (a Metal buffer is not `Sync`; its contents are, read and written as atomics
/// while the buffer outlives the workers).
struct Words(*mut u32, usize);

// SAFETY: the pointer is into a Metal buffer that outlives every worker (`run` holds it), accessed only atomically.
unsafe impl Sync for Words {}

impl Words {
    fn at(&self, w: u32) -> &AtomicU32 {
        assert!((w as usize) < self.1);
        // SAFETY: in bounds, aligned, alive (above).
        unsafe { AtomicU32::from_ptr(self.0.add(w as usize)) }
    }
}

fn post(next: &mut u32) -> u32 {
    *next += 1;
    *next - 1
}

fn apply(op: u32, x: u32, y: u32, imm: u32) -> u32 {
    if op == OP_ADD { x.wrapping_add(y).wrapping_add(imm) } else { (x.wrapping_mul(2654435761) ^ y).wrapping_add(imm) }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct HyParams {
    lo: u32,
    hi: u32,
    fuel: u32,
    words: u32,
}

/// Compiles `mk_hy` (once).
pub fn load(rig: &mut Rig) -> Result<(), String> {
    rig.library("mk_hy", MSL, &["mk_hy"])
}

/// How to run.
#[derive(Clone, Copy, Debug)]
pub struct Opts {
    /// GPU cores (threadgroups) per lease, threads each, fuel per core.
    pub cores: u32,
    pub threads: usize,
    pub fuel: u32,
    /// CPU worker threads.
    pub workers: usize,
    /// Keep the GPU awake (`base::Awake`) during the run.
    pub awake: bool,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Stats {
    pub leases: usize,
    /// Leases that ended on fuel (their unfinished entries went to the next).
    pub fuel_outs: usize,
    pub gpu_ms: f64,
    pub wall_ms: f64,
    /// Time the scheduler had no GPU entry ready (waiting for the CPU).
    pub idle_ms: f64,
}

/// Runs `h` on the GPU and `opts.workers` CPU threads; returns the memory and what it took.
pub fn run(rig: &mut Rig, h: &Hybrid, opts: &Opts) -> Result<(Vec<u32>, Stats), String> {
    // A lease: every core's fuel, as if the cores ran one after another.
    budget::check("mk_hy lease", opts.cores as f64 * budget::poll_ms(1, opts.fuel as u64))?;
    assert!((1..=256).contains(&opts.threads) && opts.workers >= 1);
    let code: Vec<u32> =
        h.gpu.iter().flat_map(|i| [i.op, i.a, i.b, i.dst, i.imm, i.sig, i.wc0, i.wv0, i.wc1, i.wv1, 0, 0]).collect();
    let mut q = rig.buffer(Mem::Shared, code.len().max(4))?;
    q.as_mut_slice()[..code.len()].copy_from_slice(&code);
    let mut mem = rig.buffer(Mem::Shared, h.words as usize)?;
    mem.as_mut_slice().copy_from_slice(&h.mem);
    let gdone = rig.buffer(Mem::Shared, h.gpu.len().max(4))?;
    let head = rig.buffer(Mem::Shared, 4)?;
    let status = rig.buffer(Mem::Shared, 2 * opts.cores as usize)?;
    let (ng, nc) = (h.gpu.len(), h.cpu.len());
    let gpu_done: Vec<AtomicBool> = (0..ng).map(|_| AtomicBool::new(false)).collect();
    let cpu_done: Vec<AtomicBool> = (0..nc).map(|_| AtomicBool::new(false)).collect();
    let cpu_head = AtomicUsize::new(0);
    let failed = AtomicBool::new(false);
    let mut st = Stats::default();
    // The keep-awake lease starts before the clock: its start-up is not the run's.
    let keep = if opts.awake { Some(crate::base::Awake::start(rig)?) } else { None };
    let t0 = now_ns();
    let deadline = t0 + 10_000_000_000;
    let words = Words(word(&mem, 0).as_ptr(), h.words as usize);
    let mem_word = |w: u32| words.at(w);
    let result = std::thread::scope(|s| -> Result<(), String> {
        for _ in 0..opts.workers {
            s.spawn(|| {
                loop {
                    let i = cpu_head.fetch_add(1, Relaxed);
                    if i >= nc || failed.load(Relaxed) {
                        return;
                    }
                    let c = h.cpu[i];
                    let ready = |d: (Side, u32)| match d {
                        (_, NONE) => true,
                        (Side::Cpu, j) => cpu_done[j as usize].load(Acquire),
                        (Side::Gpu, j) => gpu_done[j as usize].load(Acquire),
                    };
                    // Bounded: the scheduler finishes every GPU entry eventually, or the deadline ends the run.
                    while !c.deps.iter().all(|&d| ready(d)) {
                        if now_ns() > deadline || failed.load(Relaxed) {
                            failed.store(true, Relaxed);
                            return;
                        }
                        std::hint::spin_loop();
                    }
                    let (x, y) = (mem_word(c.a).load(Relaxed), mem_word(c.b).load(Relaxed));
                    mem_word(c.dst).store(apply(c.op, x, y, c.imm), Relaxed);
                    cpu_done[i].store(true, Release);
                }
            });
        }
        let mut lo = 0usize;
        let mut idle_since: Option<u64> = None;
        loop {
            while lo < ng && gpu_done[lo].load(Relaxed) {
                lo += 1;
            }
            if lo == ng || failed.load(Relaxed) {
                break;
            }
            let mut hi = lo;
            while hi < ng && h.gpu_needs[hi].iter().all(|&j| j == NONE || cpu_done[j as usize].load(Acquire)) {
                hi += 1;
            }
            if hi == lo {
                idle_since.get_or_insert(now_ns());
                if now_ns() > deadline {
                    failed.store(true, Relaxed);
                    return Err("the hybrid run passed its deadline".to_string());
                }
                std::hint::spin_loop();
                continue;
            }
            if let Some(t) = idle_since.take() {
                st.idle_ms += (now_ns() - t) as f64 / 1e6;
            }
            word(&head, 0).store(lo as u32, Relaxed);
            let p = HyParams { lo: lo as u32, hi: hi as u32, fuel: opts.fuel, words: h.words };
            let cmd = rig.command_buffer()?;
            rig::encode(
                &cmd,
                rig.pso("mk_hy"),
                &[&q, &mem, &gdone, &head, &status],
                Some(&p),
                opts.cores as usize,
                opts.threads,
            );
            let flight = concorde_gpu::register_command_buffer(&cmd, "mk_hy lease");
            cmd.commit();
            let (a, b) = rig::wait(&cmd, flight)?;
            st.leases += 1;
            st.gpu_ms += (b - a) as f64 / 1e6;
            let stt = status.as_slice();
            if (0..opts.cores as usize).any(|c| stt[2 * c] == 3) {
                failed.store(true, Relaxed);
                return Err("a lease met a bad instruction".to_string());
            }
            st.fuel_outs += (0..opts.cores as usize).any(|c| stt[2 * c] == 2) as usize;
            // The lease completed, so its flags and its results are visible now; only then may CPU workers read them.
            for (k, d) in gpu_done.iter().enumerate().take(hi).skip(lo) {
                if word(&gdone, k).load(Relaxed) != 0 {
                    d.store(true, Release);
                }
            }
            if st.leases > 100_000 || now_ns() > deadline {
                failed.store(true, Relaxed);
                return Err(format!("the hybrid run made no end ({} leases)", st.leases));
            }
        }
        Ok(())
    });
    st.wall_ms = (now_ns() - t0) as f64 / 1e6;
    drop(keep);
    result?;
    if failed.load(Relaxed) {
        return Err("a CPU worker passed the deadline".to_string());
    }
    Ok((mem.as_slice().to_vec(), st))
}

/// A random graph of `n` instructions over `inputs` random inputs: each reads two earlier values (half the time among
/// the 16 latest, so chains form), and runs on the CPU with probability `cpu_pct` percent.
pub fn random(seed: u64, n: u32, inputs: u32, cpu_pct: u32) -> (Vec<HOp>, Vec<u32>) {
    let mut r = Rng(seed | 1);
    let ins: Vec<u32> = (0..inputs).map(|_| r.next_u64() as u32).collect();
    let ops = (0..n)
        .map(|k| {
            let v = inputs + k;
            let pick = |r: &mut Rng| if r.below(2) == 0 { v - 1 - r.below(16.min(v)) } else { r.below(v) };
            let (a, b) = (pick(&mut r), pick(&mut r));
            let side = if r.below(100) < cpu_pct { Side::Cpu } else { Side::Gpu };
            HOp { side, op: if r.below(2) == 0 { OP_ADD } else { OP_MIX }, a, b, imm: k }
        })
        .collect();
    (ops, ins)
}
