//! The stage interpreter (docs/MEGAKERNEL.md, "The stage interpreter"): a stage's rounds as a program the GPU steps
//! through on its own, so the host is not asked between rounds whether to run another.
//!
//! - A program is a list of ops. `Op::Run` means "run registered kernel K over items 0..n with buffer set B", where n
//!   is a constant or a word of the program's counts buffer that an earlier kernel computed on the GPU (clamped to the
//!   op's `cap`, which bounds its time). `Op::RunSplit` co-processes items `0..m` on the GPU while CPU pool threads
//!   concurrently run the kernel's CPU twin on `m..n` (separated by a 64-word / 256-byte cache-line boundary).
//!   `Op::Loop` repeats the ops of its body while a counts word is non-zero, at most `max` times. Loops do not nest.
//! - The kernels are ordinary Metal kernels: their item count is a `constant uint&` at a buffer index the
//!   registration names, their buffers are bound at 0.. in the set's order. Each has a CPU twin in kernel shape.
//! - A lease is one command buffer of slots, laid out by the host from the program counter on (with an optional
//!   [`Prologue`] encoded once at the start of every lease, e.g., arming per-buffer fuel pools). Every lease is within
//!   `safety::TARGET_MS` by construction (`prologue_ms + sum(slot_ms)`), whatever the counts the GPU computes.
//! - Ops run one after another (a serial compute encoder orders the dispatches, and a dispatch sees every earlier
//!   one's writes), so dependencies need no counters here.
//!
//! The CPU twin (`Program::run_cpu`) runs the same ops with the gate's logic on CPU threads, items split in chunks.

use std::sync::atomic::AtomicU32;
use std::sync::atomic::Ordering::Relaxed;

use objc2_metal::MTLBuffer;

use crate::build::LibrarySpec;
use crate::context::{CommandBatch, GpuBuffer, MetalContext};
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
const RUN_SPLIT: u32 = 3;

/// Words of the state buffer.
pub const PC: usize = 0;
pub const ITER: usize = 1;
/// Run ops executed, run ops whose count was over its cap, loops left at their `max`.
pub const RAN: usize = 2;
pub const CAPPED: usize = 3;
pub const MAXED: usize = 4;
pub const STATE_WORDS: usize = 8;

/// Splits `n` items into GPU range `0..m` and CPU range `m..n` (returning `m`), aligned to 64 words (256 bytes,
/// >= Apple Silicon cache line) so concurrent GPU and CPU writes to `u32` buffers never share a cache line.
pub fn split_at(n: u32, cpu_pct: u8) -> u32 {
    let pct = cpu_pct.min(100) as u64;
    if pct == 0 {
        return n;
    }
    if pct == 100 {
        return 0;
    }
    let raw_gpu = (n as u64 * (100 - pct)) / 100;
    ((raw_gpu & !63) as u32).min(n)
}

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
    /// Co-processed run: GPU runs `kernel` over `0..m` while CPU pool threads concurrently run `kernel.cpu` over
    /// `m..n` (`m = split_at(n, cpu_pct)`), joining at lease completion. Writes by `0..m` and `m..n` must be disjoint.
    RunSplit { kernel: usize, set: Vec<usize>, items: Items, cap: u32, cpu_pct: u8 },
    /// The next `body` ops (all `Run` or `RunSplit`) again while counts word `word` is non-zero, at most `max` times.
    Loop { body: u32, word: u32, max: u32 },
}

/// Optional setup encoded once at the start of every command-buffer lease (e.g., arming per-lease fuel pools).
pub struct Prologue<'a> {
    /// Worst-case GPU time (ms) of the prologue dispatches, charged against each lease's `TARGET_MS` budget.
    pub bound_ms: f64,
    /// Encodes the prologue into the lease's command buffer (`lease_index` = 0, 1, ...).
    pub encode: Box<dyn FnMut(&CommandBatch, usize) -> Result<(), String> + 'a>,
}

impl<'a> Prologue<'a> {
    pub fn new(bound_ms: f64, encode: impl FnMut(&CommandBatch, usize) -> Result<(), String> + 'a) -> Self {
        Self { bound_ms, encode: Box::new(encode) }
    }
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
    /// Checks the ops: kernels, loops (bodies of run ops inside the program, no nesting), caps, split %, group sizes.
    pub fn check(&self) -> Result<(), String> {
        let mut in_body = 0u32;
        for (j, op) in self.ops.iter().enumerate() {
            match op {
                Op::Run { kernel, cap, .. } => {
                    self.check_run(j, *kernel, *cap)?;
                    in_body = in_body.saturating_sub(1);
                }
                Op::RunSplit { kernel, cap, cpu_pct, .. } => {
                    self.check_run(j, *kernel, *cap)?;
                    if *cpu_pct > 100 {
                        return Err(format!("op {j}: cpu_pct {cpu_pct} exceeds 100"));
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

    fn check_run(&self, j: usize, kernel: usize, cap: u32) -> Result<(), String> {
        let k = self.kernels.get(kernel).ok_or(format!("op {j}: no kernel {kernel}"))?;
        if cap == 0 || !(1..=1024).contains(&k.tg) || !k.tg.is_power_of_two() || k.steps == 0 {
            return Err(format!("op {j}: cap 0, or kernel {} has a bad group size or step count", k.name));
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

    fn body_has_split(&self, h: usize) -> bool {
        (h + 1..=h + self.body(h)).any(|k| matches!(self.ops[k], Op::RunSplit { .. }))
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
                Op::RunSplit { kernel, items, cap, cpu_pct, .. } => {
                    let (count, is_word) = match items {
                        Items::Host(n) => (*n, 0u32),
                        Items::Word(w) => (*w, 1u32),
                    };
                    [RUN_SPLIT, self.kernels[*kernel].tg, count, *cap, self.next(j) as u32, *cpu_pct as u32, is_word, 0]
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
            Op::Run { items, cap, .. } | Op::RunSplit { items, cap, .. } => {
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

    /// The worst case (ms) of slot op `j`: a gate (one step), and a run op's kernel at its GPU cap.
    pub fn slot_ms(&self, j: usize) -> f64 {
        let gate = safety::poll_ms(1, 1);
        match &self.ops[j] {
            Op::Loop { .. } => gate,
            Op::Run { kernel, cap, .. } => {
                let s = self.kernels[*kernel].steps;
                gate + safety::branchy_buffer_ms(&[s], 0, *cap as u64 * s)
            }
            Op::RunSplit { kernel, cap, cpu_pct, .. } => {
                let s = self.kernels[*kernel].steps;
                let gpu_cap = split_at(*cap, *cpu_pct) as u64;
                gate + if gpu_cap == 0 { 0.0 } else { safety::branchy_buffer_ms(&[s], 0, gpu_cap * s) }
            }
        }
    }

    /// The ops of the lease that starts at program counter `pc`, fitting `lease` and `safety::TARGET_MS`.
    pub fn layout(&self, pc: usize, lease: &Lease) -> Result<Vec<usize>, String> {
        self.layout_with_budget(pc, lease, safety::TARGET_MS)
    }

    /// Like [`Program::layout`], bounded by `budget_ms` (e.g., `safety::TARGET_MS - prologue.bound_ms`).
    /// `Op::RunSplit` always gets its own lease so GPU `0..m` and CPU `m..n` synchronize cleanly before and after.
    pub fn layout_with_budget(&self, pc: usize, lease: &Lease, budget_ms: f64) -> Result<Vec<usize>, String> {
        if !(budget_ms > 0.0 && budget_ms <= safety::TARGET_MS) {
            return Err(format!("lease budget {budget_ms:.2} ms is out of range (0..={})", safety::TARGET_MS));
        }
        let (mut out, mut ms) = (Vec::new(), 0.0);
        let mut j = pc;
        let fits = |out: &[usize], ms: f64, add: &[usize]| {
            out.len() + add.len() <= lease.slots
                && ms + add.iter().map(|&k| self.slot_ms(k)).sum::<f64>() <= budget_ms
        };
        let push = |out: &mut Vec<usize>, ms: &mut f64, add: &[usize]| {
            *ms += add.iter().map(|&k| self.slot_ms(k)).sum::<f64>();
            out.extend_from_slice(add);
        };
        if j < self.ops.len() && matches!(self.ops[j], Op::RunSplit { .. }) {
            if !fits(&out, ms, &[j]) {
                return Err(format!("op {j} does not fit one lease"));
            }
            return Ok(vec![j]);
        }
        if let Some(h) = self.loop_of(j) {
            let end = h + self.body(h);
            if let Some(split_pos) = (j..=end).find(|&k| matches!(self.ops[k], Op::RunSplit { .. })) {
                let prefix: Vec<usize> = (j..split_pos).collect();
                if !fits(&out, ms, &prefix) {
                    return Err(format!("op {j}: loop prefix before split does not fit one lease"));
                }
                push(&mut out, &mut ms, &prefix);
                return Ok(out);
            }
            let rest: Vec<usize> = (j..=end).chain([h]).collect();
            if !fits(&out, ms, &rest) {
                return Err(format!("op {j}: the rest of a loop body does not fit one lease"));
            }
            push(&mut out, &mut ms, &rest[..rest.len() - 1]);
            j = h;
        }
        while j < self.ops.len() {
            if matches!(self.ops[j], Op::RunSplit { .. }) {
                if !out.is_empty() {
                    break;
                }
                if !fits(&out, ms, &[j]) {
                    return Err(format!("op {j} does not fit one lease"));
                }
                push(&mut out, &mut ms, &[j]);
                break;
            } else if let Op::Loop { body, .. } = self.ops[j] {
                if self.body_has_split(j) {
                    if fits(&out, ms, &[j]) {
                        push(&mut out, &mut ms, &[j]);
                    } else if out.is_empty() {
                        return Err(format!("op {j}: loop gate does not fit one lease"));
                    }
                    break;
                }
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
        self.run_gpu_with(ctx, bufs, lease, None)
    }

    /// Like [`Program::run_gpu`], with an optional per-lease [`Prologue`] encoded once at the start of every command
    /// buffer and concurrent CPU co-processing for [`Op::RunSplit`] ops.
    pub fn run_gpu_with(
        &self,
        ctx: &MetalContext,
        bufs: &[&GpuBuffer<u32>],
        lease: &Lease,
        mut prologue: Option<Prologue<'_>>,
    ) -> Result<Stats, String> {
        self.check()?;
        self.check_sets(bufs.len())?;
        let prologue_ms = prologue.as_ref().map_or(0.0, |p| p.bound_ms);
        if !(0.0..safety::TARGET_MS).contains(&prologue_ms) {
            return Err(format!("prologue bound {prologue_ms:.2} ms must be in 0..{}", safety::TARGET_MS));
        }
        let slot_budget = safety::TARGET_MS - prologue_ms;
        let ops = ctx.upload_slice(&self.table())?;
        let mut st = ctx.alloc_zeroed::<u32>(STATE_WORDS)?;
        // 128 u32s (512 bytes) per slot: indirect grid at `128 * s` and `constant uint&` count word at `128 * s + 64`
        // (both 256-byte aligned for MTLGPUFamilyMac2 / Apple Paravirtual device).
        const SLOT_STRIDE: usize = 128;
        const SLOT_COUNT_OFF: usize = 64;
        let args = ctx.alloc_zeroed::<u32>(SLOT_STRIDE * lease.slots.max(1))?;
        let mut stats = Stats::default();
        loop {
            let pc = st.as_slice()[PC] as usize;
            let slots = self.layout_with_budget(pc, lease, slot_budget)?;
            if slots.is_empty() {
                break;
            }
            if stats.leases >= 100_000 {
                return Err("the stage program made no end in 100,000 leases".into());
            }
            let split_job = if slots.len() == 1
                && let Op::RunSplit { kernel, set, items, cap, cpu_pct } = &self.ops[slots[0]]
            {
                let c = match items {
                    Items::Host(n) => *n,
                    Items::Word(w) => bufs[self.counts].as_slice()[*w as usize],
                };
                let n = c.min(*cap);
                let m = split_at(n, *cpu_pct);
                Some((*kernel, set.as_slice(), m, n))
            } else {
                None
            };

            // 100% CPU split with no prologue: advance state on CPU and avoid an empty Metal commit.
            if let Some((kernel_idx, set, 0, n)) = split_job
                && prologue.is_none()
            {
                let mut st_arr = [0u32; STATE_WORDS];
                st_arr.copy_from_slice(st.as_slice());
                self.gate(&mut st_arr, bufs[self.counts].as_slice(), slots[0]);
                st.as_mut_slice().copy_from_slice(&st_arr);
                run_cpu_range(&self.kernels[kernel_idx], bufs, set, 0, n);
                stats.leases += 1;
                stats.slots += 1;
                stats.bound_ms.push(0.0);
                continue;
            }

            let bound = prologue_ms + slots.iter().map(|&j| self.slot_ms(j)).sum::<f64>();
            safety::check_budget("stage lease", bound)?;
            let b = ctx.begin_batch()?;
            if let Some(p) = prologue.as_mut() {
                (p.encode)(&b, stats.leases)?;
            }
            for (s, &j) in slots.iter().enumerate() {
                b.bind_pipeline(ctx.pipeline("vm_gate"));
                b.set_buffer(0, &ops);
                b.set_buffer(1, &st);
                b.set_buffer(2, bufs[self.counts]);
                b.set_buffer(3, &args);
                b.set_bytes(4, &[j as u32, s as u32]);
                b.dispatch_threads(1, 1);
                if let Op::Run { kernel, set, .. } | Op::RunSplit { kernel, set, .. } = &self.ops[j] {
                    let k = &self.kernels[*kernel];
                    b.bind_pipeline(ctx.pipeline(&k.name));
                    for (i, &t) in set.iter().enumerate() {
                        b.set_buffer(i, bufs[t]);
                    }
                    let count_byte_offset = (SLOT_STRIDE * s + SLOT_COUNT_OFF) * 4;
                    assert!(
                        count_byte_offset.is_multiple_of(256),
                        "stage constant buffer offset {count_byte_offset} must be 256-byte aligned"
                    );
                    b.set_buffer_offset(k.count_at, &args, count_byte_offset);
                    b.dispatch_threadgroups_indirect(&args, SLOT_STRIDE * s, k.tg as usize);
                }
            }
            let pending = b.commit();
            if let Some((kernel_idx, set, m, n)) = split_job
                && m < n
            {
                run_cpu_range(&self.kernels[kernel_idx], bufs, set, m, n);
            }
            stats.gpu_ms += pending.wait()?;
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
        let bad = self.ops.iter().any(|o| match o {
            Op::Run { set, .. } | Op::RunSplit { set, .. } => set.iter().any(|&t| t >= n),
            Op::Loop { .. } => false,
        });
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
                Op::Run { .. } | Op::RunSplit { .. } => 1,
            })
            .sum();
        for _ in 0..most {
            let j = st[PC] as usize;
            if j >= self.ops.len() {
                return Ok(st);
            }
            let counts: Vec<u32> = bufs[self.counts].iter().map(|w| w.load(Relaxed)).collect();
            if let (Some(n), Op::Run { kernel, set, .. } | Op::RunSplit { kernel, set, .. }) =
                (self.gate(&mut st, &counts, j), &self.ops[j])
            {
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

/// Runs `k.cpu` over items `lo..hi` (passing total count `hi`) on the shared CPU pool, viewing `bufs` in-place as
/// unified-memory atomic slices.
fn run_cpu_range(k: &Kernel, bufs: &[&GpuBuffer<u32>], set: &[usize], lo: u32, hi: u32) {
    if lo >= hi {
        return;
    }
    let views: Vec<&[AtomicU32]> = set
        .iter()
        .map(|&t| {
            let b = bufs[t];
            if b.is_empty() {
                &[][..]
            } else {
                // SAFETY: `GpuBuffer<u32>` is 4-byte aligned `StorageModeShared` memory, alive for this call;
                // GPU executes `0..lo` and CPU executes `lo..hi` across a 64-word (256-byte) cache-line boundary.
                unsafe { std::slice::from_raw_parts(b.raw().contents().as_ptr().cast::<AtomicU32>(), b.len()) }
            }
        })
        .collect();
    let count = (hi - lo) as usize;
    concorde_cpu::shared_pool().for_each_claimed(count, 64, |off| {
        (k.cpu)(lo + off as u32, hi, &views);
    });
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
