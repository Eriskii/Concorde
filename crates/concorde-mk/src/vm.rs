//! A tiny VM on the GPU (docs/MEGAKERNEL.md, probe 6) and its CPU twin.
//!
//! A program is a list of instructions in a global order, each assigned to a core; `Program::build` turns it into
//! either per-core streams (`Mode::Streams`, a schedule made ahead of time, Hazy-style) or one queue the cores claim
//! from (`Mode::Queue`, Whippletree-style), with the dependency waits made from which instruction wrote each word.
//! Dependencies only point back in the global order, so the lowest unfinished instruction can always run: a queue
//! never deadlocks however few cores are resident; streams can, if a core waits for one that is not resident (the
//! fuel ends the wait, `mk_vm` then reports `ST_FUEL`).

use objc2_metal::MTLCommandBuffer;

use concorde_gpu::GpuBuffer;

use crate::budget;
use crate::rig::{self, Mem, Rig};

pub const MSL: &str = include_str!("../shaders/vm.metal");

pub const NONE: u32 = u32::MAX;
pub const OP_NOP: u32 = 0;
pub const OP_ADD: u32 = 1;
pub const OP_MIX: u32 = 2;
pub const OP_VSUM: u32 = 3;
pub const VSUM_MAX: u32 = 4096;
pub const ST_DONE: u32 = 1;
pub const ST_FUEL: u32 = 2;
pub const ST_BAD: u32 = 3;

/// `struct Ins` of `vm.metal`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Ins {
    pub op: u32,
    pub a: u32,
    pub b: u32,
    pub dst: u32,
    pub imm: u32,
    pub sig: u32,
    pub wc0: u32,
    pub wv0: u32,
    pub wc1: u32,
    pub wv1: u32,
    pub pad: [u32; 2],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Streams = 0,
    Queue = 1,
}

/// One instruction before scheduling: which core (for `Streams`), the operation and its words. `dst` is written; `a`
/// and `b` are read (for `OP_VSUM`, the words `a .. a + b`).
#[derive(Clone, Copy, Debug)]
pub struct Op {
    pub core: u32,
    pub op: u32,
    pub a: u32,
    pub b: u32,
    pub dst: u32,
    pub imm: u32,
}

/// A program ready for `mk_vm` (and the twin).
#[derive(Clone, Debug)]
pub struct Program {
    pub mode: Mode,
    pub cores: u32,
    /// The instructions: core c's stream is `prog[starts[c] .. starts[c] + lens[c]]` (`Streams`), or the queue is
    /// `prog[0 .. lens[0]]` (`Queue`).
    pub prog: Vec<Ins>,
    pub starts: Vec<u32>,
    pub lens: Vec<u32>,
    pub words: u32,
    pub ctrs: u32,
    pub mem: Vec<u32>,
}

impl Program {
    /// Schedules `ops` (in their global order) over `cores` cores. `mem` is the initial memory.
    pub fn build(mode: Mode, cores: u32, ops: &[Op], mem: Vec<u32>) -> Result<Program, String> {
        let words = mem.len() as u32;
        // The writer of each word so far: (global index, core, its index in that core's stream). Programs are single
        // assignment (a word is written at most once, and never after it was read), so a read waits for one writer
        // and nothing else orders two instructions.
        let mut writer: Vec<Option<(u32, u32, u32)>> = vec![None; words as usize];
        let mut read = vec![false; words as usize];
        let mut per_core: Vec<Vec<Ins>> = vec![Vec::new(); cores as usize];
        let mut queue = Vec::new();
        for (k, o) in ops.iter().enumerate() {
            if o.core >= cores || o.dst >= words || o.op > OP_VSUM {
                return Err(format!("op {k} is out of range: {o:?}"));
            }
            let reads: Vec<u32> = match o.op {
                OP_NOP => Vec::new(),
                OP_VSUM => {
                    if o.b > VSUM_MAX || o.a.checked_add(o.b).is_none_or(|e| e > words) {
                        return Err(format!("op {k}: VSUM range out of bounds"));
                    }
                    (o.a..o.a + o.b).collect()
                }
                _ => {
                    if o.a >= words || o.b >= words {
                        return Err(format!("op {k}: operand out of bounds"));
                    }
                    vec![o.a, o.b]
                }
            };
            if o.op != OP_NOP && (writer[o.dst as usize].is_some() || read[o.dst as usize]) {
                return Err(format!("op {k} writes word {} again or after it was read", o.dst));
            }
            reads.iter().for_each(|&w| read[w as usize] = true);
            // The waits: the writer of each word read.
            let mut deps: Vec<(u32, u32, u32)> = reads.iter().filter_map(|&w| writer[w as usize]).collect();
            let mut waits: Vec<(u32, u32)> = match mode {
                // On the same core, stream order already orders it; otherwise wait for that core's count.
                Mode::Streams => {
                    deps.retain(|d| d.1 != o.core);
                    let mut by_core: Vec<(u32, u32)> = Vec::new();
                    for d in deps {
                        match by_core.iter_mut().find(|w| w.0 == d.1) {
                            Some(w) => w.1 = w.1.max(d.2 + 1),
                            None => by_core.push((d.1, d.2 + 1)),
                        }
                    }
                    by_core
                }
                Mode::Queue => {
                    deps.sort();
                    deps.dedup();
                    deps.iter().map(|d| (d.0, 1)).collect()
                }
            };
            if waits.len() > 2 {
                return Err(format!("op {k} depends on {} others; the ISA waits for two", waits.len()));
            }
            waits.resize(2, (NONE, 0));
            let sig = match mode {
                Mode::Streams => o.core,
                Mode::Queue => k as u32,
            };
            let ins = Ins {
                op: o.op,
                a: o.a,
                b: o.b,
                dst: o.dst,
                imm: o.imm,
                sig,
                wc0: waits[0].0,
                wv0: waits[0].1,
                wc1: waits[1].0,
                wv1: waits[1].1,
                pad: [0; 2],
            };
            let idx = per_core[o.core as usize].len() as u32;
            if o.op != OP_NOP {
                writer[o.dst as usize] = Some((k as u32, o.core, idx));
            }
            per_core[o.core as usize].push(ins);
            queue.push(ins);
        }
        let (prog, starts, lens, ctrs) = match mode {
            Mode::Streams => {
                let mut starts = Vec::new();
                let mut lens = Vec::new();
                let mut prog = Vec::new();
                for s in per_core {
                    starts.push(prog.len() as u32);
                    lens.push(s.len() as u32);
                    prog.extend(s);
                }
                (prog, starts, lens, cores)
            }
            Mode::Queue => (queue, vec![0; cores as usize], vec![ops.len() as u32; cores as usize], ops.len() as u32),
        };
        Ok(Program { mode, cores, prog, starts, lens, words, ctrs, mem })
    }

    /// The CPU twin: the program's result and each core's (status, instructions done). Instructions run in an order
    /// the GPU could take (round robin over the cores, each running its next instruction once its waits hold); a core
    /// whose wait can never hold stops with `ST_FUEL`, as its fuel would end it on the GPU.
    pub fn run_cpu(&self) -> (Vec<u32>, Vec<(u32, u32)>) {
        let mut mem = self.mem.clone();
        let mut ctr = vec![0u32; self.ctrs as usize];
        let n = self.cores as usize;
        let mut status = vec![(0u32, 0u32); n];
        let exec = |ins: &Ins, mem: &mut [u32], ctr: &mut [u32]| {
            match ins.op {
                OP_ADD => {
                    mem[ins.dst as usize] = mem[ins.a as usize].wrapping_add(mem[ins.b as usize]).wrapping_add(ins.imm)
                }
                OP_MIX => {
                    mem[ins.dst as usize] =
                        (mem[ins.a as usize].wrapping_mul(2654435761) ^ mem[ins.b as usize]).wrapping_add(ins.imm)
                }
                OP_VSUM => {
                    let s =
                        mem[ins.a as usize..(ins.a + ins.b) as usize].iter().fold(ins.imm, |t, &x| t.wrapping_add(x));
                    mem[ins.dst as usize] = s;
                }
                _ => {}
            }
            if ins.sig != NONE {
                ctr[ins.sig as usize] += 1;
            }
        };
        let ready = |ins: &Ins, ctr: &[u32]| {
            (ins.wc0 == NONE || ctr[ins.wc0 as usize] >= ins.wv0)
                && (ins.wc1 == NONE || ctr[ins.wc1 as usize] >= ins.wv1)
        };
        match self.mode {
            Mode::Streams => {
                let mut pc = vec![0u32; n];
                loop {
                    let mut progress = false;
                    for (c, at) in pc.iter_mut().enumerate() {
                        if *at < self.lens[c] {
                            let ins = &self.prog[(self.starts[c] + *at) as usize];
                            if ready(ins, &ctr) {
                                exec(ins, &mut mem, &mut ctr);
                                *at += 1;
                                progress = true;
                            }
                        }
                    }
                    if !progress {
                        break;
                    }
                }
                for (c, s) in status.iter_mut().enumerate() {
                    *s = (if pc[c] == self.lens[c] { ST_DONE } else { ST_FUEL }, pc[c]);
                }
            }
            Mode::Queue => {
                // In claim order; a claim whose wait never holds stops its core and, through the waits, the rest.
                let len = self.lens[0] as usize;
                let mut k = 0;
                while k < len && ready(&self.prog[k], &ctr) {
                    exec(&self.prog[k], &mut mem, &mut ctr);
                    status[k % n].1 += 1;
                    k += 1;
                }
                for s in status.iter_mut() {
                    s.0 = if k == len { ST_DONE } else { ST_FUEL };
                }
            }
        }
        (mem, status)
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct VmParams {
    mode: u32,
    fuel: u32,
    words: u32,
    ctrs: u32,
}

/// Which memory-model pieces the kernel keeps: all of them (`Full`, what is tested against the twin), or one left out
/// to measure what it costs and whether results still agree.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Flavor {
    Full,
    /// No device fences around the waits and signals.
    NoFence,
    /// The program memory and counters not `coherent(device)`.
    NoCoherent,
}

impl Flavor {
    pub const ALL: [Flavor; 3] = [Flavor::Full, Flavor::NoFence, Flavor::NoCoherent];

    fn suffix(self) -> &'static str {
        match self {
            Flavor::Full => "",
            Flavor::NoFence => "_nofence",
            Flavor::NoCoherent => "_nocoh",
        }
    }

    pub fn kernel(self) -> String {
        format!("mk_vm{}", self.suffix())
    }
}

/// Compiles `mk_vm` and `mk_vm_one` in every flavor (once).
pub fn load(rig: &mut Rig) -> Result<(), String> {
    for f in Flavor::ALL {
        let (k, one) = (f.kernel(), format!("mk_vm_one{}", f.suffix()));
        let defs = match f {
            Flavor::Full => String::new(),
            Flavor::NoFence => "#define VM_FENCE()\n".to_string(),
            Flavor::NoCoherent => "#define VM_COH\n".to_string(),
        };
        let src = if f == Flavor::Full {
            MSL.to_string()
        } else {
            format!("{defs}#define mk_vm {k}\n#define mk_vm_one {one}\n{MSL}")
        };
        rig.library(&k, &src, &[&k, &one])?;
    }
    Ok(())
}

/// What one GPU run gave.
#[derive(Debug)]
pub struct GpuRun {
    pub mem: Vec<u32>,
    /// (status, instructions done) per core.
    pub status: Vec<(u32, u32)>,
    pub gpu_ms: f64,
}

fn upload(rig: &Rig, words: &[u32]) -> Result<GpuBuffer<u32>, String> {
    let mut b = rig.buffer(Mem::Shared, words.len().max(4))?;
    b.as_mut_slice()[..words.len()].copy_from_slice(words);
    Ok(b)
}

/// The worst case of a `mk_vm` command buffer: every core's thread 0 takes at most `fuel` poll steps, and the cores
/// are counted as if they ran one after another (a core need not be resident while another waits for it).
pub fn worst_ms(cores: u32, fuel: u32) -> f64 {
    cores as f64 * budget::poll_ms(1, fuel as u64)
}

/// Runs `prog` on the GPU: one group of `threads` (at most 256) per core, each with `fuel` steps.
pub fn run_gpu(rig: &Rig, prog: &Program, threads: usize, fuel: u32) -> Result<GpuRun, String> {
    run_flavor(rig, prog, threads, fuel, Flavor::Full)
}

/// `run_gpu` with the kernel of `flavor`.
pub fn run_flavor(rig: &Rig, prog: &Program, threads: usize, fuel: u32, flavor: Flavor) -> Result<GpuRun, String> {
    assert!((1..=256).contains(&threads) && threads.is_power_of_two(), "threads per core: a power of two up to 256");
    budget::check("mk_vm", worst_ms(prog.cores, fuel))?;
    let words: Vec<u32> = prog
        .prog
        .iter()
        .flat_map(|i| [i.op, i.a, i.b, i.dst, i.imm, i.sig, i.wc0, i.wv0, i.wc1, i.wv1, 0, 0])
        .collect();
    let code = upload(rig, &words)?;
    let starts = upload(rig, &prog.starts)?;
    let lens = upload(rig, &prog.lens)?;
    let mem = upload(rig, &prog.mem)?;
    let ctr = rig.buffer(Mem::Shared, prog.ctrs as usize + 1)?;
    let status = rig.buffer(Mem::Shared, 2 * prog.cores as usize)?;
    let p = VmParams { mode: prog.mode as u32, fuel, words: prog.words, ctrs: prog.ctrs };
    let cmd = rig.command_buffer()?;
    let pso = rig.pso(&flavor.kernel());
    rig::encode(&cmd, pso, &[&code, &starts, &lens, &mem, &ctr, &status], Some(&p), prog.cores as usize, threads);
    let flight = concorde_gpu::register_command_buffer(&cmd, "mk_vm");
    cmd.commit();
    let (a, b) = rig::wait(&cmd, flight)?;
    let st = status.as_slice();
    Ok(GpuRun {
        mem: mem.as_slice()[..prog.words as usize].to_vec(),
        status: (0..prog.cores as usize).map(|c| (st[2 * c], st[2 * c + 1])).collect(),
        gpu_ms: (b - a) as f64 / 1e6,
    })
}

/// Runs `prog`'s instructions (scalar ops only) as one dispatch each of `mk_vm_one`, in global order: `per_buffer`
/// dispatches per command buffer, the buffers one after another. Returns (memory, GPU ms summed, wall ms).
pub fn run_dispatches(rig: &Rig, ops: &[Op], mem0: &[u32], per_buffer: usize) -> Result<(Vec<u32>, f64, f64), String> {
    let words: Vec<u32> =
        ops.iter().flat_map(|o| [o.op, o.a, o.b, o.dst, o.imm, NONE, NONE, 0, NONE, 0, 0, 0]).collect();
    assert!(ops.iter().all(|o| o.op == OP_ADD || o.op == OP_MIX), "separate dispatches run scalar ops only");
    let code = upload(rig, &words)?;
    let mem = upload(rig, mem0)?;
    let (mut gpu, t0) = (0.0, crate::clock::now_ns());
    for chunk in (0..ops.len()).collect::<Vec<_>>().chunks(per_buffer.max(1)) {
        let cmd = rig.command_buffer()?;
        let enc = objc2_metal::MTLCommandBuffer::computeCommandEncoder(&*cmd).ok_or("no encoder")?;
        for &k in chunk {
            rig::encode_into(&enc, rig.pso("mk_vm_one"), &[&code, &mem], Some(&(k as u32)), 1, 32);
        }
        objc2_metal::MTLCommandEncoder::endEncoding(&*enc);
        let flight = concorde_gpu::register_command_buffer(&cmd, "mk_vm_one");
        cmd.commit();
        let (a, b) = rig::wait(&cmd, flight)?;
        gpu += (b - a) as f64 / 1e6;
    }
    let wall = (crate::clock::now_ns() - t0) as f64 / 1e6;
    Ok((mem.as_slice()[..mem0.len()].to_vec(), gpu, wall))
}

/// A small deterministic generator (xorshift).
pub struct Rng(pub u64);

impl Rng {
    pub fn next_u64(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    pub fn below(&mut self, n: u32) -> u32 {
        (self.next_u64() % n as u64) as u32
    }
}

/// A random graph of `n` instructions over `inputs` input words: instruction k writes word `inputs + k` from two
/// words written before it (or inputs), on a random core; one in `vsum_every` sums a run of the inputs instead.
pub fn random_graph(seed: u64, n: u32, cores: u32, inputs: u32, vsum_every: u32) -> (Vec<Op>, Vec<u32>) {
    let mut r = Rng(seed | 1);
    let mem: Vec<u32> = (0..inputs + n).map(|i| if i < inputs { r.next_u64() as u32 } else { 0 }).collect();
    let ops = (0..n)
        .map(|k| {
            let core = r.below(cores);
            let dst = inputs + k;
            if vsum_every > 0 && k % vsum_every == vsum_every - 1 {
                let len = 1 + r.below(inputs.min(VSUM_MAX));
                let a = r.below(inputs - len + 1);
                Op { core, op: OP_VSUM, a, b: len, dst, imm: k }
            } else {
                let (a, b) = (r.below(dst), r.below(dst));
                Op { core, op: if r.below(2) == 0 { OP_ADD } else { OP_MIX }, a, b, dst, imm: k }
            }
        })
        .collect();
    (ops, mem)
}

/// A chain of `n` dependent adds (word k + 1 = word k + 1), instruction k on core `k % cores`: every step waits for
/// the one before, on another core when `cores > 1`.
pub fn chain(n: u32, cores: u32) -> (Vec<Op>, Vec<u32>) {
    let ops = (0..n).map(|k| Op { core: k % cores, op: OP_ADD, a: k, b: n + 1, dst: k + 1, imm: 1 }).collect();
    (ops, vec![0; n as usize + 2])
}

/// `n` independent adds on one core: what an instruction costs with no wait.
pub fn independent(n: u32) -> (Vec<Op>, Vec<u32>) {
    let ops = (0..n).map(|k| Op { core: 0, op: OP_ADD, a: n, b: n, dst: k, imm: k }).collect();
    (ops, vec![0; n as usize + 1])
}
