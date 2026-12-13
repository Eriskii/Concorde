//! The stage interpreter (docs/MEGAKERNEL.md, "The stage interpreter"): a stage's rounds as a program the GPU steps
//! through on its own, so the host is not asked between rounds whether to run another.
//!
//! - A program is a list of ops. `Op::Run` means "run registered kernel K over items 0..n with buffer set B", where n
//!   is a constant or a word of the program's counts buffer that an earlier kernel computed on the GPU (clamped to the
//!   op's `cap`, which bounds its time). `Op::Loop` repeats the ops of its body while a counts word is non-zero, at
//!   most `max` times: a convergence test on the GPU. Loops do not nest.
//! - The kernels are ordinary Metal kernels: their item count is a `constant uint&` at a buffer index the
//!   registration names, their buffers are bound at 0.. in the set's order. Each has a CPU twin in kernel shape.
//! - A lease is one command buffer of slots, laid out by the host from the program counter on: straight ops once, a
//!   loop's body `unroll` times, each body behind its loop op. Slot s is a one-thread gate (`vm_gate`) and, for a run
//!   op, the op's kernel dispatched indirectly; the gate runs the op only when the program counter is at it, so slots
//!   past a converged loop cost an empty dispatch. The program counter, the loop's iterations and the counters live in
//!   a state buffer that persists across leases: when a lease ends before the program does (its slots are its fuel),
//!   the host lays out the next one from there. Every lease is within `safety::TARGET_MS` by construction (the slots'
//!   caps in the branchy class, `slot_ms`), whatever the counts the GPU computes.
//! - Ops run one after another (a serial compute encoder orders the dispatches, and a dispatch sees every earlier
//!   one's writes), so dependencies need no counters here.
//!
//! The CPU twin (`Program::run_cpu`) runs the same ops with the gate's logic on CPU threads, items split in chunks.

use std::sync::atomic::AtomicU32;
use std::sync::atomic::Ordering::Relaxed;

use crate::build::LibrarySpec;
use crate::context::{GpuBuffer, MetalContext};
use crate::safety;

pub const MSL: &str = include_str!("../shaders/stage.metal");

pub const SPEC: LibrarySpec<'static> = LibrarySpec {
    label: "vm_stage",
    sources: &[("vm_stage", MSL)],
    kernels: &["vm_gate", "vm_t_add", "vm_t_dec", "vm_t_zero"],
};

const RUN_HOST: u32 = 0;
const RUN_WORD: u32 = 1;
const LOOP: u32 = 2;

/// Words of the state buffer.
pub const PC: usize = 0;
pub const ITER: usize = 1;
/// Run ops executed, run ops whose count was over its cap, loops left at their `max`.
pub const RAN: usize = 2;
pub const CAPPED: usize = 3;
pub const MAXED: usize = 4;
pub const STATE_WORDS: usize = 8;

/// The items of a run op.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Items {
    /// A constant count.
    Host(u32),
    /// Word `w` of the counts buffer, as the GPU left it when the op is reached.
    Word(u32),
}

/// CPU twin of a kernel: `(item, count, buffers)`, called once per item (a "thread"), buffers as atomic words.
pub type CpuKernel = Box<dyn Fn(u32, u32, &[&[AtomicU32]]) + Send + Sync>;

/// An ordinary Metal kernel registered with the interpreter.
pub struct Kernel {
    pub name: String,
    /// Buffer index of its `constant uint&` item count.
    pub count_at: usize,
    /// Threads per group.
    pub tg: u32,
    /// The most steps one of its threads takes (its loops' fuel; 1 for a kernel without loops), charged in the
    /// conservative (branchy) class.
    pub steps: u64,
    pub cpu: CpuKernel,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Op {
    /// Kernel `kernel` over `items` (at most `cap`), buffers `set` (indices into the run's buffer table) at 0...
    Run { kernel: usize, set: Vec<usize>, items: Items, cap: u32 },
    /// The next `body` ops (all `Run`) again while counts word `word` is non-zero, at most `max` times in all.
    Loop { body: u32, word: u32, max: u32 },
}

pub struct Program {
    pub kernels: Vec<Kernel>,
    pub ops: Vec<Op>,
    /// The index in the buffer table of the counts buffer (`Items::Word`, loop conditions).
    pub counts: usize,
}

/// How leases are laid out.
#[derive(Clone, Copy, Debug)]
pub struct Lease {
    /// The most slots of one lease, and how many times a loop's body is laid out in one.
    pub slots: usize,
    pub unroll: u32,
}

impl Default for Lease {
    fn default() -> Self {
        Lease { slots: 512, unroll: 16 }
    }
}

/// What a run took.
#[derive(Clone, Debug, Default)]
pub struct Stats {
    pub leases: usize,
    pub slots: usize,
    pub gpu_ms: f64,
    /// Each lease's worst case by construction.
    pub bound_ms: Vec<f64>,
    /// The state buffer at the end (`PC`, `RAN`, `CAPPED`, `MAXED`).
    pub state: [u32; STATE_WORDS],
}

impl Program {
    /// Checks the ops: kernels, loops (bodies of run ops inside the program, no nesting), caps and group sizes.
    pub fn check(&self) -> Result<(), String> {
        let mut in_body = 0u32;
        for (j, op) in self.ops.iter().enumerate() {
            match op {
                Op::Run { kernel, cap, .. } => {
                    let k = self.kernels.get(*kernel).ok_or(format!("op {j}: no kernel {kernel}"))?;
                    if *cap == 0 || !(1..=1024).contains(&k.tg) || !k.tg.is_power_of_two() || k.steps == 0 {
                        return Err(format!("op {j}: cap 0, or kernel {} has a bad group size or step count", k.name));
                    }
                    in_body = in_body.saturating_sub(1);
                }
                Op::Loop { body, max, .. } => {
                    if in_body > 0 || *body == 0 || *max == 0 || j + *body as usize >= self.ops.len() {
                        return Err(format!("op {j}: a loop nested, empty, of max 0, or past the program's end"));
                    }
                    in_body = *body;
                }
            }
        }
        Ok(())
    }

    /// The loop op whose body holds op `j`, if any.
    fn loop_of(&self, j: usize) -> Option<usize> {
        (0..j).rev().find(|&h| matches!(self.ops[h], Op::Loop { body, .. } if h + body as usize >= j))
    }

    /// The op after run op `j`: its loop op at the end of a body, else the next.
    fn next(&self, j: usize) -> usize {
        match self.loop_of(j) {
            Some(h) if matches!(self.ops[h], Op::Loop { body, .. } if h + body as usize == j) => h,
            _ => j + 1,
        }
    }

    /// The ops as `vm_gate` reads them (`struct VmOp`).
    fn table(&self) -> Vec<u32> {
        let mut t = Vec::with_capacity(8 * self.ops.len());
        for (j, op) in self.ops.iter().enumerate() {
            t.extend(match op {
                Op::Run { kernel, items, cap, .. } => {
                    let (kind, count) = match items {
                        Items::Host(n) => (RUN_HOST, *n),
                        Items::Word(w) => (RUN_WORD, *w),
                    };
                    [kind, self.kernels[*kernel].tg, count, *cap, self.next(j) as u32, 0, 0, 0]
                }
                Op::Loop { body, word, max } => [LOOP, 0, 0, 0, j as u32 + 1, *body, *word, *max],
            });
        }
        t
    }

    /// The gate of op `j` (`vm_gate`'s twin): moves the program counter in `st` and returns the run op's item count
    /// if it runs.
    pub fn gate(&self, st: &mut [u32; STATE_WORDS], counts: &[u32], j: usize) -> Option<u32> {
        if st[PC] as usize != j {
            return None;
        }
        match &self.ops[j] {
            Op::Loop { body, word, max } => {
                let more = counts[*word as usize] != 0;
                if more && st[ITER] < *max {
                    st[ITER] += 1;
                    st[PC] = j as u32 + 1;
                } else {
                    st[MAXED] += more as u32;
                    st[ITER] = 0;
                    st[PC] = j as u32 + 1 + body;
                }
                None
            }
            Op::Run { items, cap, .. } => {
                let c = match items {
                    Items::Host(n) => *n,
                    Items::Word(w) => counts[*w as usize],
                };
                st[CAPPED] += (c > *cap) as u32;
                st[RAN] += 1;
                st[PC] = self.next(j) as u32;
                Some(c.min(*cap))
            }
        }
    }

    /// The worst case (ms) of slot op `j`: a gate (one step), and a run op's kernel at its cap.
    pub fn slot_ms(&self, j: usize) -> f64 {
        let gate = safety::poll_ms(1, 1);
        match &self.ops[j] {
            Op::Loop { .. } => gate,
            Op::Run { kernel, cap, .. } => {
                let s = self.kernels[*kernel].steps;
                gate + safety::branchy_buffer_ms(&[s], 0, *cap as u64 * s)
            }
        }
    }

    /// The ops of the lease that starts at program counter `pc`: the rest of a loop body `pc` is in (and its loop op),
    /// then straight ops once and loops `unroll` times (each body behind its loop op, then the loop op again to leave
    /// it), while the slots and their worst cases fit `lease` and `safety::TARGET_MS`. Empty when the program is done.
    pub fn layout(&self, pc: usize, lease: &Lease) -> Result<Vec<usize>, String> {
        let (mut out, mut ms) = (Vec::new(), 0.0);
        let mut j = pc;
        let fits = |out: &[usize], ms: f64, add: &[usize]| {
            out.len() + add.len() <= lease.slots
                && ms + add.iter().map(|&k| self.slot_ms(k)).sum::<f64>() <= safety::TARGET_MS
        };
        let push = |out: &mut Vec<usize>, ms: &mut f64, add: &[usize]| {
            *ms += add.iter().map(|&k| self.slot_ms(k)).sum::<f64>();
            out.extend_from_slice(add);
        };
        if let Some(h) = self.loop_of(j) {
            let rest: Vec<usize> = (j..=h + self.body(h)).chain([h]).collect();
            if !fits(&out, ms, &rest) {
                return Err(format!("op {j}: the rest of a loop body does not fit one lease"));
            }
            push(&mut out, &mut ms, &rest[..rest.len() - 1]);
            j = h;
        }
        while j < self.ops.len() {
            if let Op::Loop { body, .. } = self.ops[j] {
                let iter: Vec<usize> = (j..=j + body as usize).collect();
                let mut laid = 0;
                while laid < lease.unroll && fits(&out, ms, &[&iter[..], &[j]].concat()) {
                    push(&mut out, &mut ms, &iter);
                    laid += 1;
                }
                if laid == 0 {
                    if out.is_empty() {
                        return Err(format!("op {j}: one iteration of the loop does not fit one lease"));
                    }
                    break;
                }
                push(&mut out, &mut ms, &[j]);
                j += 1 + body as usize;
            } else if fits(&out, ms, &[j]) {
                push(&mut out, &mut ms, &[j]);
                j += 1;
            } else {
                break;
            }
        }
        if out.is_empty() && j < self.ops.len() {
            return Err(format!("op {j} does not fit one lease"));
        }
        Ok(out)
    }

    fn body(&self, h: usize) -> usize {
        match self.ops[h] {
            Op::Loop { body, .. } => body as usize,
            _ => 0,
        }
    }

    /// Runs the program on the GPU over the buffers `bufs` (the run's buffer table), lease after lease.
    pub fn run_gpu(&self, ctx: &MetalContext, bufs: &[&GpuBuffer<u32>], lease: &Lease) -> Result<Stats, String> {
        self.check()?;
        self.check_sets(bufs.len())?;
        let ops = ctx.upload_slice(&self.table())?;
        let st = ctx.alloc_zeroed::<u32>(STATE_WORDS)?;
        let args = ctx.alloc_zeroed::<u32>(4 * lease.slots.max(1))?;
        let mut stats = Stats::default();
        loop {
            let pc = st.as_slice()[PC] as usize;
            let slots = self.layout(pc, lease)?;
            if slots.is_empty() {
                break;
            }
            if stats.leases >= 100_000 {
                return Err("the stage program made no end in 100,000 leases".into());
            }
            let bound: f64 = slots.iter().map(|&j| self.slot_ms(j)).sum();
            safety::check_budget("stage lease", bound)?;
            let b = ctx.begin_batch()?;
            for (s, &j) in slots.iter().enumerate() {
                b.bind_pipeline(ctx.pipeline("vm_gate"));
                b.set_buffer(0, &ops);
                b.set_buffer(1, &st);
                b.set_buffer(2, bufs[self.counts]);
                b.set_buffer(3, &args);
                b.set_bytes(4, &[j as u32, s as u32]);
                b.dispatch_threads(1, 1);
                if let Op::Run { kernel, set, .. } = &self.ops[j] {
                    let k = &self.kernels[*kernel];
                    b.bind_pipeline(ctx.pipeline(&k.name));
                    for (i, &t) in set.iter().enumerate() {
                        b.set_buffer(i, bufs[t]);
                    }
                    b.set_buffer_offset(k.count_at, &args, (4 * s + 3) * 4);
                    b.dispatch_threadgroups_indirect(&args, 4 * s, k.tg as usize);
                }
            }
            stats.gpu_ms += b.commit().wait()?;
            stats.leases += 1;
            stats.slots += slots.len();
            stats.bound_ms.push(bound);
            let now = st.as_slice()[PC] as usize;
            if now == pc && st.as_slice()[ITER] == 0 {
                return Err(format!("a lease from op {pc} moved nothing"));
            }
        }
        stats.state.copy_from_slice(st.as_slice());
        Ok(stats)
    }

    fn check_sets(&self, n: usize) -> Result<(), String> {
        let bad = self.ops.iter().any(|o| matches!(o, Op::Run { set, .. } if set.iter().any(|&t| t >= n)));
        if bad || self.counts >= n {
            return Err(format!("a buffer set or the counts buffer is past the buffer table ({n} buffers)"));
        }
        Ok(())
    }

    /// The CPU twin: the same ops and gates on `threads` CPU threads (each run op's items split in chunks, a join
    /// between ops), over `bufs` as atomic words. Returns the state buffer.
    pub fn run_cpu(&self, bufs: &[Vec<AtomicU32>], threads: usize) -> Result<[u32; STATE_WORDS], String> {
        self.check()?;
        self.check_sets(bufs.len())?;
        let mut st = [0u32; STATE_WORDS];
        // Bounded: every loop runs at most `max` times, so at most this many gates in all.
        let most: u64 = self
            .ops
            .iter()
            .map(|o| match o {
                Op::Loop { body, max, .. } => (*max as u64 + 1) * (*body as u64 + 1),
                Op::Run { .. } => 1,
            })
            .sum();
        for _ in 0..most {
            let j = st[PC] as usize;
            if j >= self.ops.len() {
                return Ok(st);
            }
            let counts: Vec<u32> = bufs[self.counts].iter().map(|w| w.load(Relaxed)).collect();
            if let (Some(n), Op::Run { kernel, set, .. }) = (self.gate(&mut st, &counts, j), &self.ops[j]) {
                let k = &self.kernels[*kernel];
                let views: Vec<&[AtomicU32]> = set.iter().map(|&t| &bufs[t][..]).collect();
                let chunk = (n as usize).div_ceil(threads.max(1)).max(1);
                std::thread::scope(|s| {
                    for lo in (0..n as usize).step_by(chunk) {
                        let views = &views;
                        s.spawn(move || {
                            for i in lo..(lo + chunk).min(n as usize) {
                                (k.cpu)(i as u32, n, views);
                            }
                        });
                    }
                });
            }
        }
        if (st[PC] as usize) < self.ops.len() {
            return Err("the twin passed the program's bound".into());
        }
        Ok(st)
    }
}

/// Compiles `vm_gate` and the test kernels (`tests/stage.rs`); a stage's own kernels are in its own libraries.
pub fn load(ctx: &mut MetalContext) -> Result<(), String> {
    if ctx.has_library(SPEC.label) {
        return Ok(());
    }
    ctx.add_libraries(&[SPEC])
}

/// Atomic words of `data`, for the twin.
pub fn atomics(data: &[u32]) -> Vec<AtomicU32> {
    data.iter().map(|&v| AtomicU32::new(v)).collect()
}

/// The words of `a`.
pub fn plain(a: &[AtomicU32]) -> Vec<u32> {
    a.iter().map(|w| w.load(Relaxed)).collect()
}
