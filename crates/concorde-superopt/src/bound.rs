//! What a thread of each kernel of `shaders/superopt_eval.metal` may cost, and how many threads fit in a command buffer
//! (docs/GPU-SAFETY.md, "concorde-superopt").
//!
//! A step is one turn of any loop: an input read, an instruction evaluated (as many steps as its lanes are looped over),
//! a comparison, an instruction moved. The formulas here are the ones the shader charges by; [`Fuel`] is its counter,
//! and the CPU versions of the kernels run on it, so that they stop where the kernels stop.
use concorde_gpu::{chip, safety};

use crate::gpu_eval::{GpuCand, GpuStokeParams, GpuSuperCand, GpuSuperVecs, GpuVecs};
use crate::gpu_run::Kernel;

/// What a command buffer may take: under `safety::TARGET_MS`, with a little left over.
pub const MS: f64 = 49.0;

/// The most steps of a thread of the kernels over `GpuSuperCand` that are not further turns of a loop over lanes: 24
/// instructions read, 64 vectors of 8 inputs, 24 instructions and a comparison.
const WHOLE: u32 = 1 + 24 + 64 * (8 + 24 + 1);

/// The most trials of a program number that is mutated, and of a thread: the others are done by the threads next to it,
/// because the longest thread bounds the command buffer.
pub const TRIALS: u32 = 4;
pub const SHARE: u32 = 2;

/// What the machine adds to any command buffer now and then, whatever is in it (ms): the longest seen on plain fills, on
/// 2026-12-24 between 05:50 and 06:07 at a load of 76 to 78 (docs/GPU-SAFETY.md, "Time").
pub const DELAY_MS: f64 = 17.05;

/// Threads that run in step.
const SIMD: usize = 32;

/// The GPU as far as the time of a command buffer depends on it.
#[derive(Clone, Copy, Debug)]
struct Gpu {
    cores: usize,
    /// How much longer a step takes than on the GPU the prices were measured on.
    slower: f64,
}

fn this_gpu() -> Gpu {
    Gpu { cores: chip::cores() as usize, slower: chip::slower() }
}

/// What a step takes on a core, in ns: `lone` if one SIMD group is there, and `share` more for every one the core gets.
#[derive(Clone, Copy, Debug)]
struct Price {
    lone: f64,
    share: f64,
}

/// The steps of a thread and of a turn of a loop over lanes. A step costs most when 32 threads each have another
/// instruction: the evaluator's `switch` takes their cases one after the other. `share` is the least that a measurement
/// with such programs proves, its time divided by the SIMD groups a core had, as if they had filled the core
/// (docs/GPU-SAFETY.md).
fn price(k: Kernel) -> Price {
    match k {
        Kernel::Batch => Price { lone: 1700.0, share: 52.0 },
        Kernel::Mutate => Price { lone: 4800.0, share: 680.0 },
        _ => Price { lone: 4800.0, share: 430.0 },
    }
}

const LANE: Price = Price { lone: 100.0, share: 45.0 };

/// What is charged over the prices: the medians of one size of command buffer differ by up to 8 %.
const MARGIN: f64 = 1.1;

impl Gpu {
    /// The time (ns) of a thread of `cap` steps by the prices: with no other SIMD group on its core, and what each one
    /// that the core gets adds.
    fn thread_ns(self, k: Kernel, cap: u32) -> Price {
        let lanes = if matches!(k, Kernel::Batch | Kernel::Mutate) { 0 } else { cap.saturating_sub(WHOLE) };
        let (whole, lanes, step) = ((cap - lanes) as f64, lanes as f64, price(k));
        let all = MARGIN * self.slower;
        Price {
            lone: (whole * step.lone + lanes * LANE.lone) * all,
            share: (whole * step.share + lanes * LANE.share) * all,
        }
    }

    /// The most SIMD groups a core gets of `threads`: threadgroups go to the cores in turn.
    fn on_a_core(self, k: Kernel, threads: usize) -> usize {
        if threads <= k.group() {
            threads.div_ceil(SIMD)
        } else {
            threads.div_ceil(k.group()).div_ceil(self.cores) * (k.group() / SIMD)
        }
    }

    fn work_ms(self, k: Kernel, cap: u32, threads: usize) -> f64 {
        let t = self.thread_ns(k, cap);
        (t.lone + t.share * self.on_a_core(k, threads) as f64) / 1e6
    }

    fn room(self, k: Kernel, cap: u32) -> usize {
        let t = self.thread_ns(k, cap.max(1));
        let on_a_core = (((MS - DELAY_MS) * 1e6 - t.lone) / t.share).max(0.0) as usize;
        let groups = on_a_core / (k.group() / SIMD);
        let threads = if groups > 0 { groups * self.cores * k.group() } else { on_a_core * SIMD };
        // (The pool of all their steps has to be one.)
        threads.min((safety::POOL_MAX - 1) as usize / cap.max(1) as usize)
    }
}

/// The worst case of a command buffer's work in ms: every thread as long as the longest may be. So it does not matter
/// which core gets which, and how the steps are spread.
pub fn work_ms(k: Kernel, cap: u32, threads: usize) -> f64 {
    this_gpu().work_ms(k, cap, threads)
}

/// The worst case of a command buffer in ms: its work, and the delay.
pub fn ms(k: Kernel, cap: u32, threads: usize) -> f64 {
    DELAY_MS + work_ms(k, cap, threads)
}

/// The most threads of a command buffer in which one may take `cap` steps.
pub fn room(k: Kernel, cap: u32) -> usize {
    this_gpu().room(k, cap)
}

/// Fails if the command buffer could take longer than the target.
pub fn check(k: Kernel, cap: u32, threads: usize) -> Result<(), String> {
    safety::check_budget(k.name(), ms(k, cap, threads))
}

/// The steps of evaluating the instruction `op` (`so_weight`).
fn weight(op: u32) -> u32 {
    match op {
        87 | 91 | 103..=107 | 123 => 16,
        88 | 92 | 96 | 124 => 8,
        _ => 1,
    }
}

/// The steps of one vector, and of a whole thread, of `superopt_eval_batch`.
pub fn batch_steps(c: &GpuCand, v: &GpuVecs) -> (u32, u32) {
    let n = (c.header & 0xff).min(8);
    let per_vec = v.n_inputs.min(4) + n + 1;
    (per_vec, 1 + n + v.n_vecs.min(64) * per_vec)
}

/// The same of the three kernels that evaluate a `GpuSuperCand`.
pub fn super_steps(c: &GpuSuperCand, v: &GpuSuperVecs) -> (u32, u32) {
    let n = (c.header & 0xff).min(24);
    let work = if v.ty == 4 { c.insts[..n as usize].iter().map(|i| weight(i.word0 & 0xff)).sum() } else { n };
    let per_vec = v.n_inputs.min(8) + work + 1;
    (per_vec, 1 + n + v.n_vecs.min(64) * per_vec)
}

/// The most steps a thread of `superopt_stoke_mutate_score` takes: for each trial of its share the seed copied, three
/// mutations that move every instruction, every vector, and the comparison with the seed.
pub fn mutate_cap(p: &GpuStokeParams, v: &GpuSuperVecs) -> u32 {
    let n_in = v.n_inputs.min(8);
    let ops = p.max_ops.min(16).min(20 - n_in);
    p.n_trials.clamp(1, TRIALS).min(p.share.clamp(1, SHARE)) * (5 * (1 + ops) + v.n_vecs.min(64) * (n_in + ops + 1))
}

/// Cuts `need` (steps by thread) into runs of at most `most` threads that fit a command buffer each. A thread that does
/// not fit alone gets a run of its own, which [`check`] refuses.
pub fn split(k: Kernel, need: impl IntoIterator<Item = u32>, most: usize) -> Vec<Part> {
    let mut out: Vec<Part> = vec![];
    for n in need {
        if let Some(p) = out.last_mut()
            && p.threads < most
            && p.threads < room(k, p.cap.max(n))
        {
            *p = Part { threads: p.threads + 1, cap: p.cap.max(n), pool: p.pool + n };
        } else {
            out.push(Part { threads: 1, cap: n, pool: n });
        }
    }
    out
}

/// Threads of one command buffer: the most steps one takes, and all of them together.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Part {
    pub threads: usize,
    pub cap: u32,
    pub pool: u32,
}

/// `GpuFuel` with `so_pay`: the steps a thread has left, prepaid from the command buffer's pool in runs.
pub struct Fuel<'a> {
    pool: &'a mut u32,
    left: u32,
    run: u32,
    chunk: u32,
    most: u32,
    /// Steps taken.
    pub taken: u32,
}

impl<'a> Fuel<'a> {
    /// At most `cap` steps, prepaid in runs that double from `first` up to `most`.
    pub fn new(pool: &'a mut u32, cap: u32, first: u32, most: u32) -> Self {
        Fuel { pool, left: cap, run: 0, chunk: first, most, taken: 0 }
    }

    /// Takes `n` steps (at least one), or empties the pool.
    pub fn pay(&mut self, n: u32) -> bool {
        if self.run < n {
            let run = self.left.min(self.chunk.max(n - self.run));
            if run == 0 || *self.pool < run || self.run + run < n {
                (*self.pool, self.left, self.run) = (0, 0, 0);
                return false;
            }
            *self.pool -= run;
            self.left -= run;
            self.run += run;
            self.chunk = self.chunk.max(run).saturating_mul(2).min(self.most);
        }
        self.run -= n;
        self.taken += n;
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The GPU the prices were measured on (M5 Pro), and the one that counts if the machine does not say.
    const MEASURED: Gpu = Gpu { cores: chip::CORES_MEASURED as usize, slower: 1.0 };
    const LEAST: Gpu =
        Gpu { cores: chip::CORES_LEAST as usize, slower: chip::MHZ_MEASURED as f64 / chip::MHZ_LEAST as f64 };

    /// The most a thread can cost in any kernel, and that every such command buffer fits.
    #[test]
    fn worst_cases_fit() {
        let c = GpuCand { header: 0xff, ..Default::default() };
        let v = GpuVecs { n_vecs: 99, n_inputs: 9, ..Default::default() };
        let mut s = GpuSuperCand { header: 0xff, ..Default::default() };
        s.insts.iter_mut().for_each(|i| i.word0 = 87);
        let scalar = GpuSuperVecs { n_vecs: 99, n_inputs: 9, ty: 3, ..Default::default() };
        let vector = GpuSuperVecs { ty: 4, ..scalar };
        let mut mutate = 0;
        for n_inputs in 1..=8 {
            let p = GpuStokeParams { max_ops: 99, n_trials: 99, ..Default::default() };
            mutate = mutate.max(mutate_cap(&p, &GpuSuperVecs { n_inputs, ..scalar }));
        }
        let caps = [batch_steps(&c, &v).1, super_steps(&s, &scalar).1, super_steps(&s, &vector).1, mutate];
        assert_eq!(caps, [841, WHOLE, 25177, 2858]);
        for gpu in [MEASURED, LEAST] {
            for (cap, k) in caps.into_iter().zip([Kernel::Batch, Kernel::Super, Kernel::Print, Kernel::Mutate]) {
                for cap in [cap, cap / 2, 100, 1] {
                    let n = gpu.room(k, cap);
                    assert!(n >= SIMD && gpu.work_ms(k, cap, n) <= MS - DELAY_MS, "{k:?} {cap}");
                    let full = n as u64 * cap as u64 + cap as u64 >= safety::POOL_MAX;
                    assert!(full || gpu.work_ms(k, cap, n + 1) > MS - DELAY_MS, "{k:?} {cap}");
                }
            }
        }
        // (What the search sends: docs/GPU-SAFETY.md.)
        let rooms = [(Kernel::Mutate, 674), (Kernel::Mutate, 842), (Kernel::Mutate, 2858), (Kernel::Score, 2137)]
            .map(|(k, cap)| MEASURED.room(k, cap));
        assert_eq!(rooms, [35_840, 25_600, 2_560, 10_240]);
        // (16 instructions and 4 inputs on the 48 vectors after the first 16.)
        let tried = MEASURED.work_ms(Kernel::Score, 1 + 16 + 48 * 21, crate::gpu_eval::Found::MOST);
        assert!((20.8..21.0).contains(&tried), "{tried}");
    }

    /// No command buffer with different programs side by side took longer than its price without the margin
    /// (docs/GPU-SAFETY.md, "What a step costs" and "Fuller cores"): threads, steps of the longest, ms at the GPU's slow
    /// clock (the last two lines ran at the fast one and stand here with twice their time).
    #[test]
    fn the_prices_hold_for_what_was_measured() {
        let rows = [
            (Kernel::Batch, &[(1024, 201, 0.33), (1024, 777, 1.06), (2744, 777, 0.67), (11_481, 777, 1.23)][..]),
            (Kernel::Batch, &[(26_371, 777, 2.08), (45_711, 777, 3.06), (61_500, 777, 3.86)]),
            (Kernel::Score, &[(2280, 322, 1.43), (1084, 883, 4.20), (1217, 1741, 7.60), (4429, 2137, 9.33)]),
            (Kernel::Score, &[(8483, 2137, 12.01), (17_641, 2137, 12.84), (1381, 25_177, 2.4)]),
            (Kernel::Mutate, &[(1024, 320, 1.51), (1024, 866, 3.58), (1024, 1732, 7.06), (1248, 2824, 11.82)]),
            (Kernel::Mutate, &[(4279, 2824, 12.85), (3726, 5716, 13.93)]),
            (Kernel::Mutate, &[(7680, 376, 2.54), (10_240, 376, 3.08), (12_800, 376, 4.00), (15_360, 376, 4.80)]),
            (Kernel::Score, &[(5120, 421, 1.78), (10_240, 421, 2.58), (15_360, 421, 3.96)]),
        ];
        for (k, of) in rows {
            for &(threads, cap, ms) in of {
                let price = MEASURED.work_ms(k, cap, threads) / MARGIN;
                assert!(ms <= price, "{k:?} {threads} x {cap}: {ms} ms, charged {price:.2}");
            }
        }
    }

    #[test]
    fn parts_hold_everything_and_fit() {
        let need = |i: u32| 1 + i * 7919 % 25_000;
        let parts = split(Kernel::Score, (0..20_000).map(need), 5_000);
        assert_eq!(parts.iter().map(|p| p.threads).sum::<usize>(), 20_000);
        let mut at = 0;
        for p in &parts {
            assert!(p.threads <= 5_000 && check(Kernel::Score, p.cap, p.threads).is_ok());
            let all: Vec<u32> = (at..at + p.threads as u32).map(need).collect();
            assert_eq!((p.cap, p.pool), (*all.iter().max().unwrap(), all.iter().sum()));
            at += p.threads as u32;
        }
    }

    #[test]
    fn fuel_ends() {
        let mut pool = 1000;
        let mut f = Fuel::new(&mut pool, 100, 64, 512);
        assert!(f.pay(10) && f.pay(60) && f.pay(30) && !f.pay(1) && !f.pay(1));
        assert_eq!((f.taken, pool), (100, 0));
        let mut pool = 50;
        assert!(Fuel::new(&mut pool, 40, 40, 40).pay(40) && !Fuel::new(&mut pool, 40, 40, 40).pay(1));
        assert_eq!(pool, 0);
    }
}
