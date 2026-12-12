//! Emission during the rounds (`shards.rs`): at the end of each round every shard seals the flat programs it walked
//! (`Sealed`), the round's driver hands them to a thread of their own, and that thread emits them as one batch (twin or
//! Metal) while the next round runs. Every batch appends to one output for the whole build (`FlatOut`): its op indices
//! and block ids continue from the batches before, so a function's ops can be copied by the merge as they are.

use super::prog::{FnIn, Prog, status};
use super::{FlatOut, Mode, Placed, gpu, twin};
use concorde_codegen::ir::Op;
use concorde_gpu::MetalContext;

/// Rounds are gathered for the GPU until a batch has this many functions (`Emitter::run`).
pub const GPU_MIN_FNS: usize = 4096;

/// The flat programs one shard walked in one round, and their function ids in the shard.
#[derive(Default)]
pub struct Sealed {
    pub prog: Prog,
    pub fids: Vec<u32>,
}

/// The emitted flat functions of all shards so far.
pub struct Emitter<'g> {
    mode: Mode,
    ctx: Option<&'g MetalContext>,
    pub out: FlatOut,
    /// Per shard, its flat functions in the order it walked them, where they went.
    pub placed: Vec<Vec<Placed>>,
    /// Per shard, the code-size bound of its flat functions.
    pub bound: Vec<u64>,
    pub batches: usize,
    pub gpu_ms: f64,
    pub ms: f64,
    /// `CONCORDE_FLAT=gpucheck`: functions whose GPU emission differs from the twin's.
    pub mismatches: Vec<String>,
    /// Rounds gathered for the next batch: program words, functions, and each function's shard and id.
    pending: (Vec<u32>, Vec<FnIn>, Vec<(usize, u32)>),
}

impl<'g> Emitter<'g> {
    pub fn new(mode: Mode, ctx: Option<&'g MetalContext>, shards: usize) -> Self {
        Emitter {
            mode,
            ctx,
            out: FlatOut::default(),
            placed: vec![vec![]; shards],
            bound: vec![0; shards],
            batches: 0,
            gpu_ms: 0.0,
            ms: 0.0,
            mismatches: vec![],
            pending: Default::default(),
        }
    }

    /// Takes one round's programs (`(shard, sealed)` in shard order). The twin emits each round as it comes; for the
    /// GPU a command buffer's round trips cost 1-3 ms (two per batch, more when other processes use the GPU) against
    /// the twin's 0.25 us a function, so rounds are gathered until a batch is large (`GPU_MIN_FNS`) and sent once the
    /// next round shows it was not the last; what is left at the end goes through the twin (`finish`), so that the
    /// rounds do not wait for a command buffer at the end.
    pub fn run(&mut self, round: Vec<(usize, Sealed)>) -> Result<(), String> {
        let t0 = std::time::Instant::now();
        if self.pending.1.len() >= GPU_MIN_FNS {
            self.flush(true)?;
        }
        for (s, sl) in round {
            for (f, &fid) in sl.prog.fns.iter().zip(&sl.fids) {
                // Whole functions only: one goes to the next batch when this one would get too long.
                let (words, fns) = (&self.pending.0, &self.pending.1);
                if !fns.is_empty() && gpu::worst_ms(fns.len() + 1, words.len() + (f.hi - f.lo) as usize) > 25.0 {
                    self.flush(true)?;
                }
                let (words, fns, owners) = &mut self.pending;
                let lo = words.len() as u32;
                words.extend_from_slice(&sl.prog.words[f.lo as usize..f.hi as usize]);
                let vals_lo = fns.last().map_or(0, |g| g.vals_lo + g.n_instr);
                fns.push(FnIn { lo, hi: words.len() as u32, n_instr: f.n_instr, vals_lo });
                owners.push((s, fid));
            }
        }
        if !matches!(self.mode, Mode::Gpu | Mode::GpuCheck) {
            self.flush(false)?;
        }
        self.ms += t0.elapsed().as_secs_f64() * 1e3;
        Ok(())
    }

    /// The rounds are over: what is left goes through the twin.
    pub fn finish(&mut self) -> Result<(), String> {
        let t0 = std::time::Instant::now();
        self.flush(false)?;
        self.ms += t0.elapsed().as_secs_f64() * 1e3;
        Ok(())
    }

    fn flush(&mut self, gpu: bool) -> Result<(), String> {
        let (words, fns, owners) = std::mem::take(&mut self.pending);
        if !fns.is_empty() {
            self.batch(&words, &fns, &owners, gpu)?;
        }
        Ok(())
    }

    fn batch(&mut self, words: &[u32], fns: &[FnIn], owners: &[(usize, u32)], gpu: bool) -> Result<(), String> {
        let t0 = std::time::Instant::now();
        let base = (self.out.ops.len() as u32, self.out.blocks.len() as u32);
        let (outs, ops, blocks) = match (self.mode, self.ctx) {
            (Mode::Gpu, Some(ctx)) if gpu => {
                let (o, ops, b, ms) = gpu::run_batch(ctx, words, fns, base)?;
                self.gpu_ms += ms;
                (o, ops, b)
            }
            (Mode::GpuCheck, Some(ctx)) if gpu || std::env::var_os("CONCORDE_FLAT_GPU_ALL").is_some() => {
                let t = twin::run_batch(words, fns, base);
                let (o, ops, b, ms) = gpu::run_batch(ctx, words, fns, base)?;
                self.gpu_ms += ms;
                self.compare(&t, (&o, &ops, &b), fns, owners);
                t
            }
            _ => twin::run_batch(words, fns, base),
        };
        for (i, (o, &(s, fid))) in outs.iter().zip(owners).enumerate() {
            if o.status != status::OK {
                let f = fns[i];
                return Err(format!(
                    "flat lowering: emission of function {fid} of shard {s} failed (status {}); program: {}",
                    o.status,
                    super::prog::show(&words[f.lo as usize..f.hi as usize])
                ));
            }
            self.placed[s].push((fid, (o.op_lo, o.op_lo + o.n_ops), (o.blk_lo, o.blk_lo + o.n_blocks)));
            self.bound[s] += o.bound as u64;
        }
        self.out.ops.extend_from_slice(&ops);
        self.out.blocks.extend_from_slice(&blocks);
        self.batches += 1;
        if std::env::var_os("CONCORDE_FLAT_TIME").is_some() {
            eprintln!(
                "flat batch {}: {} functions, {} words, {} ops, {:.2} ms",
                self.batches,
                fns.len(),
                words.len(),
                ops.len(),
                t0.elapsed().as_secs_f64() * 1e3
            );
        }
        Ok(())
    }

    /// `gpucheck`: the GPU's outputs, ops and block starts against the twin's, function by function.
    fn compare(
        &mut self,
        t: &(Vec<super::prog::FnOut>, Vec<Op>, Vec<u32>),
        g: GpuOut,
        fns: &[FnIn],
        ow: &[(usize, u32)],
    ) {
        let (base_o, base_b) = (t.0.first().map_or(0, |o| o.op_lo), t.0.first().map_or(0, |o| o.blk_lo));
        for (i, (a, b)) in t.0.iter().zip(g.0).enumerate() {
            let (ol, bl) = ((a.op_lo - base_o) as usize, (a.blk_lo - base_b) as usize);
            let same = a == b
                && t.1.get(ol..ol + a.n_ops as usize) == g.1.get(ol..ol + a.n_ops as usize)
                && t.2.get(bl..bl + a.n_blocks as usize) == g.2.get(bl..bl + a.n_blocks as usize);
            if !same && self.mismatches.len() < 100 {
                let (s, fid) = ow[i];
                self.mismatches.push(format!("shard {s} function {fid} ({} instructions)", fns[i].n_instr));
            }
        }
        if t.0.len() != g.0.len() || t.1.len() != g.1.len() || t.2.len() != g.2.len() {
            self.mismatches.push("a batch's sizes differ".into());
        }
    }
}

/// What the emitter's thread hands back when the rounds are over.
pub struct Done {
    pub out: FlatOut,
    pub placed: Vec<Vec<Placed>>,
    pub bound: Vec<u64>,
    pub batches: usize,
    pub gpu_ms: f64,
    pub ms: f64,
    pub mismatches: Vec<String>,
}

impl Emitter<'_> {
    pub fn done(self) -> Done {
        let Emitter { out, placed, bound, batches, gpu_ms, ms, mismatches, .. } = self;
        Done { out, placed, bound, batches, gpu_ms, ms, mismatches }
    }
}

type GpuOut<'o> = (&'o Vec<super::prog::FnOut>, &'o Vec<Op>, &'o Vec<u32>);

/// A context the emitter's thread may use: during the rounds it is the only thread that encodes command buffers on
/// it (the shards only allocate buffers, which touches none of the context's single-thread state).
pub struct SendCtx<'g>(pub &'g MetalContext);

// SAFETY: see above; the context outlives the rounds' scope, and nothing else encodes on it meanwhile.
unsafe impl Send for SendCtx<'_> {}
