//! The dataflow on the GPU (`shaders/bck.metal`, kernel `bk_rr`): a batch of problems from many bodies (their blocks'
//! adjacency in one CSR, their gen and kill words in two arrays), one thread per (problem, fact word), round-robin
//! passes with fuel; `twin` is the kernel's CPU twin, step for step.
//!
//! GPU safety (Rule 0, docs/GPU-SAFETY.md): every loop of the kernel runs a count the host uploaded (blocks,
//! adjacency, passes), clamped in the shader (`NB_CAP`, `DEG_CAP`, `PASS_CAP`); the host keeps problems within those
//! caps (a larger one goes to the CPU) and computes every command buffer's worst case from them before its commit
//! (`item_steps`, `worst_ms`: the longest thread at `safety::STEP_NS` a step plus every step at `STEPS_PER_US`), cutting
//! the items into command buffers of at most 80% of `safety::TARGET_MS`; the tripwire is checked before and after
//! every command buffer (the guard refuses to start while it is set).

use concorde_gpu::{GpuBuffer, LibrarySpec, MetalContext, safety};

const SHADER: &str = include_str!("../shaders/bck.metal");
const KERNELS: &[&str] = &["bk_rr"];
/// The shader's clamps (`BK_NB_CAP`, `BK_DEG_CAP`, `BK_PASS_CAP`) and its status for a thread out of passes.
pub const NB_CAP: u32 = 256;
pub const DEG_CAP: u32 = 64;
pub const PASS_CAP: u32 = 64;
pub const FUEL: u32 = u32::MAX;
/// Words one problem may have on the GPU (the item packs the word in 8 bits).
pub const MAX_WORDS: u32 = 256;

/// The library of the kernel.
pub fn spec() -> LibrarySpec<'static> {
    LibrarySpec { label: "concorde-borrowck", sources: &[("bck.metal", SHADER)], kernels: KERNELS }
}

/// Problems of many bodies: per problem `[b0, nb, w, word0, backward, 0, 0, 0]`; per block (all problems' blocks
/// one after another) its adjacency `adj[adj_off[g]..adj_off[g + 1]]` as block indices within its problem; per problem
/// and block `w` gen and kill words at `word0 + b * w`.
#[derive(Default, Clone)]
pub struct Batch {
    pub probs: Vec<[u32; 8]>,
    pub adj_off: Vec<u32>,
    pub adj: Vec<u32>,
    pub gen_: Vec<u64>,
    pub kill: Vec<u64>,
}

impl Batch {
    /// Adds a problem: `nb` blocks, adjacency `off`/`adj` (CSR, local block indices), `w` words of gen and kill per
    /// block. Returns its index, or None when it is beyond the kernel's caps.
    pub fn add(
        &mut self,
        nb: usize,
        off: &[u32],
        adj: &[u32],
        w: usize,
        gen_: &[u64],
        kill: &[u64],
        backward: bool,
    ) -> Option<u32> {
        if nb as u32 > NB_CAP || w as u32 > MAX_WORDS || nb == 0 {
            return None;
        }
        if (0..nb).any(|b| off[b + 1] - off[b] > DEG_CAP) {
            return None;
        }
        if self.adj_off.is_empty() {
            self.adj_off.push(0);
        }
        let b0 = (self.adj_off.len() - 1) as u32;
        let a0 = self.adj.len() as u32;
        for b in 0..nb {
            self.adj_off.push(a0 + off[b + 1]);
        }
        self.adj.extend_from_slice(&adj[..off[nb] as usize]);
        let word0 = self.gen_.len() as u32;
        self.gen_.extend_from_slice(&gen_[..nb * w]);
        self.kill.extend_from_slice(&kill[..nb * w]);
        self.probs.push([b0, nb as u32, w as u32, word0, backward as u32, 0, 0, 0]);
        Some((self.probs.len() - 1) as u32)
    }

    /// Every (problem, word) item: `problem << 8 | word`.
    pub fn items(&self) -> Vec<u32> {
        let mut v = vec![];
        for (i, p) in self.probs.iter().enumerate() {
            for k in 0..p[2] {
                v.push((i as u32) << 8 | k);
            }
        }
        v
    }

    /// Loop steps of one thread of item `it` with `pass_cap` passes (the kernel's loops, each iteration a step).
    pub fn item_steps(&self, it: u32, pass_cap: u32) -> u64 {
        let p = self.probs[(it >> 8) as usize];
        let (b0, nb) = (p[0] as usize, p[1].min(NB_CAP) as usize);
        let cap = pass_cap.min(nb as u32 + 2).min(PASS_CAP) as u64;
        let per_pass: u64 =
            (0..nb).map(|i| (self.adj_off[b0 + i + 1] - self.adj_off[b0 + i]).min(DEG_CAP) as u64 + 2).sum();
        nb as u64 + cap * per_pass
    }
}

/// Refuses GPU work while the watchdog's tripwire is set (docs/GPU-SAFETY.md).
pub fn tripwire() -> Result<(), String> {
    if std::env::temp_dir().join("concorde-gpu.tripped").exists() {
        return Err("the GPU watchdog's tripwire is set: no GPU work".into());
    }
    Ok(())
}

/// A command buffer's worst case (ms): its longest thread at `STEP_NS` a step, plus all its steps at the GPU's rate.
pub fn worst_ms(longest: u64, total: u64) -> f64 {
    longest as f64 * safety::STEP_NS / 1e6 + total as f64 / safety::STEPS_PER_US / 1e3
}

/// The kernel on the CPU, item by item: the out words (at the batch's word offsets) and each item's status (passes, or
/// `FUEL`).
pub fn twin(b: &Batch, items: &[u32], pass_cap: u32) -> (Vec<u64>, Vec<u32>) {
    let mut out = vec![0u64; b.gen_.len()];
    let mut status = vec![0u32; items.len()];
    for (t, &it) in items.iter().enumerate() {
        let f = b.probs[(it >> 8) as usize];
        let (b0, w) = (f[0] as usize, f[2] as usize);
        let base = f[3] as usize + (it & 0xFF) as usize;
        let nb = f[1].min(NB_CAP) as usize;
        for i in 0..nb {
            out[base + i * w] = b.gen_[base + i * w];
        }
        let cap = pass_cap.min(nb as u32 + 2).min(PASS_CAP);
        let (mut passes, mut changed) = (0, true);
        let mut ps = 0;
        while ps < cap && changed {
            changed = false;
            for ii in 0..nb {
                let i = if f[4] != 0 { nb - 1 - ii } else { ii };
                let g = b0 + i;
                let e0 = b.adj_off[g] as usize;
                let deg = (b.adj_off[g + 1] as usize - e0).min(DEG_CAP as usize);
                let mut x = 0u64;
                for e in 0..deg {
                    x |= out[base + b.adj[e0 + e] as usize * w];
                }
                let at = base + i * w;
                let o = b.gen_[at] | (x & !b.kill[at]);
                if o != out[at] {
                    out[at] = o;
                    changed = true;
                }
            }
            passes += 1;
            ps += 1;
        }
        status[t] = if changed { FUEL } else { passes };
    }
    (out, status)
}

/// The kernel's pipeline, on a context of this thread's own.
pub struct Gpu {
    pub ctx: MetalContext,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct BkP {
    n: u32,
    pass_cap: u32,
}

impl Gpu {
    pub fn new() -> Result<Gpu, String> {
        if !concorde_cpu::Capabilities::global().has_gpu() {
            return Err("Metal GPU disabled by Capabilities (CONCORDE_UNITS)".to_string());
        }
        let mut ctx = MetalContext::empty()?;
        ctx.declare_libraries(&[spec()])?;
        Ok(Gpu { ctx })
    }

    /// Makes the pipeline (compiles the library, from the OS's shader cache after the first time).
    pub fn warm(&self) -> Result<(), String> {
        self.ctx.prewarm(KERNELS)
    }

    /// Solves `items` of `b` on the GPU: the out words, each item's status, the GPU ms summed and the command buffers.
    pub fn solve(&self, b: &Batch, items: &[u32], pass_cap: u32) -> Result<(Vec<u64>, Vec<u32>, f64, usize), String> {
        let mut status = vec![0u32; items.len()];
        if items.is_empty() {
            return Ok((vec![0; b.gen_.len()], status, 0.0, 0));
        }
        let probs = self.ctx.upload_slice(&b.probs)?;
        let adj_off = self.ctx.upload_slice(&b.adj_off)?;
        let adj = self.ctx.upload_slice(if b.adj.is_empty() { &[0u32][..] } else { &b.adj })?;
        let gen_ = self.ctx.upload_slice(&b.gen_)?;
        let kill = self.ctx.upload_slice(&b.kill)?;
        let out: GpuBuffer<u64> = self.ctx.alloc_buffer(b.gen_.len().max(1))?;
        let steps: Vec<u64> = items.iter().map(|&it| b.item_steps(it, pass_cap)).collect();
        let (mut ms, mut buffers, mut lo) = (0.0, 0, 0);
        while lo < items.len() {
            tripwire()?;
            // Grow the command buffer while its worst case stays within 80% of the target.
            let (mut hi, mut longest, mut total) = (lo, 0u64, 0u64);
            while hi < items.len() {
                let (l2, t2) = (longest.max(steps[hi]), total + steps[hi]);
                if hi > lo && worst_ms(l2, t2) > 0.8 * safety::TARGET_MS {
                    break;
                }
                (longest, total) = (l2, t2);
                hi += 1;
            }
            let worst = worst_ms(longest, total);
            if worst > safety::TARGET_MS {
                return Err(format!("borrowck GPU: one item's worst case {worst:.1} ms is over the target"));
            }
            let it = self.ctx.upload_slice(&items[lo..hi])?;
            let st: GpuBuffer<u32> = self.ctx.alloc_buffer(hi - lo)?;
            let prm = BkP { n: (hi - lo) as u32, pass_cap };
            let batch = self.ctx.begin_batch()?;
            batch.bind_pipeline(self.ctx.pipeline("bk_rr"));
            batch.set_buffer(0, &probs);
            batch.set_buffer(1, &it);
            batch.set_buffer(2, &adj_off);
            batch.set_buffer(3, &adj);
            batch.set_buffer(4, &gen_);
            batch.set_buffer(5, &kill);
            batch.set_buffer(6, &out);
            batch.set_buffer(7, &st);
            batch.set_bytes(8, &prm);
            batch.dispatch_threads(hi - lo, 64);
            ms += batch.commit_and_wait()?;
            tripwire()?;
            status[lo..hi].copy_from_slice(&st.as_slice()[..hi - lo]);
            buffers += 1;
            lo = hi;
        }
        Ok((out.as_slice()[..b.gen_.len()].to_vec(), status, ms, buffers))
    }
}
