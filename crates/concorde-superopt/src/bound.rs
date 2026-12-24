//! What a thread of each kernel of `shaders/superopt_eval.metal` may cost, and how many threads fit in a command buffer
//! (docs/GPU-SAFETY.md, "concorde-superopt").
//!
//! A step is one turn of any loop: an input read, an instruction evaluated (as many steps as its lanes are looped over),
//! a comparison, an instruction moved. The formulas here are the ones the shader charges by; [`Fuel`] is its counter,
//! and the CPU versions of the kernels run on it, so that they stop where the kernels stop.
use concorde_gpu::safety;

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

/// What the machine adds to any command buffer now and then, whatever is in it (ms): up to 10.8 was measured on chains of
/// plain fills (`tests/kernels.rs`, `clock`).
pub const DELAY_MS: f64 = 12.0;

/// What the longest thread may take, in ms. 32 threads run in step, and when each has another instruction the
/// evaluator's `switch` takes their cases one after the other, so a step costs more than in the branchy class (500 ns).
/// Measured on an M5 Pro with different programs of the slowest instructions side by side (`tests/kernels.rs`, `alone`
/// and `clock_differ`): up to 1.7 us in `superopt_eval_batch`, 4.4 us in the others, 0.09 us for a turn over lanes. At
/// most two thirds of the charge may be used, and nothing below 8.5 us is charged for the large `switch` without a
/// measurement that shows it.
fn thread_ms(k: Kernel, cap: u32) -> f64 {
    let ns = match k {
        Kernel::Batch => cap as f64 * 2500.0,
        Kernel::Mutate => cap as f64 * 8500.0,
        _ => cap.min(WHOLE) as f64 * 8500.0 + cap.saturating_sub(WHOLE) as f64 * 200.0,
    };
    ns / 1e6
}

/// The worst case of a command buffer's work in ms: its longest thread, and then all steps at the branchy class's
/// throughput.
pub fn work_ms(k: Kernel, cap: u32, pool: u32) -> f64 {
    thread_ms(k, cap) + safety::branchy_buffer_ms(&[], 0, pool as u64)
}

/// The worst case of a command buffer in ms: its work, and the delay.
pub fn ms(k: Kernel, cap: u32, pool: u32) -> f64 {
    DELAY_MS + work_ms(k, cap, pool)
}

/// The steps all threads of a command buffer may take together when one of them may take `cap`.
pub fn room(k: Kernel, cap: u32) -> u64 {
    let steps_per_ms = 1.0 / safety::branchy_buffer_ms(&[], 0, 1);
    (((MS - ms(k, cap, 0)) * steps_per_ms).max(0.0) as u64).min(safety::POOL_MAX - 1)
}

/// Fails if the command buffer could take longer than the target.
pub fn check(k: Kernel, cap: u32, pool: u32) -> Result<(), String> {
    safety::check_budget(k.name(), ms(k, cap, pool))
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
            && p.pool as u64 + n as u64 <= room(k, p.cap.max(n))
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
            self.chunk = (self.chunk.max(run) * 2).min(self.most);
        }
        self.run -= n;
        self.taken += n;
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
        for (cap, k) in caps.into_iter().zip([Kernel::Batch, Kernel::Super, Kernel::Print, Kernel::Mutate]) {
            assert!(check(k, cap, room(k, cap) as u32).is_ok() && room(k, cap) > 12_000_000, "{cap}");
            assert!(check(k, cap, room(k, cap) as u32 + 2_000_000).is_err());
        }
    }

    #[test]
    fn parts_hold_everything_and_fit() {
        let need = |i: u32| 1 + i * 7919 % 25_000;
        let parts = split(Kernel::Score, (0..20_000).map(need), 5_000);
        assert_eq!(parts.iter().map(|p| p.threads).sum::<usize>(), 20_000);
        let mut at = 0;
        for p in &parts {
            assert!(p.threads <= 5_000 && check(Kernel::Score, p.cap, p.pool).is_ok());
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
