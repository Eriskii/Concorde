//! Flat lowering, the road to lowering on the GPU (`docs/LOWER.md`, "GPU lowering").
//!
//! The lowerer walks a typed body and emits ops as it goes, allocating slots and blocks on the way. The flat path splits
//! that in two:
//!
//! * `build`, on the CPU, in the shard: the resolve walk. It makes every query of the world the lowerer makes, in the
//!   same order (types, layouts, drop needs, instances, function ids), and writes a flat program (`prog`): the
//!   lowerer's helper calls as instructions over a value table, with the layouts reduced to sizes, alignments and
//!   scalar classes. A construct it does not cover stops the walk, and the lowerer takes the instance.
//! * emission: count, scan, emit over a batch of programs, one function per thread. `twin` is the CPU version in kernel
//!   shape; `gpu` runs the same on Metal. It allocates the slots and blocks and writes the ops, exactly the lowerer's.
//!
//! The flat functions of a shard go into a module of their own (`FlatOut`); the merge lays them out where the lowerer
//! would have put them (`merge.rs`), so the executable is the same byte for byte.
//!
//! `CONCORDE_FLAT`: `0` (or unset) off; `check` lowers everything with the lowerer and compares the flat path's ops
//! with it function by function (`CONCORDE_FLAT_CHECK_LOG=<file>` lists the differences); `twin` lowers what the walk
//! covers through the CPU twin; `gpu` through the Metal kernels; `gpucheck` through both, compared batch by batch.

pub mod build;
pub mod emit;
pub mod gpu;
pub mod prog;
pub mod twin;

use crate::cx::Cx;
use crate::inst::Key;
use concorde_codegen::ir::{ModuleBuf, Op};
use concorde_codegen::opcodes::*;
use prog::{NONE, Prog};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Mode {
    Off,
    Check,
    Twin,
    Gpu,
    /// `Gpu`, and every batch through the twin too, compared (the twin's ops are kept).
    GpuCheck,
}

impl Mode {
    pub fn from_env() -> Mode {
        static M: std::sync::OnceLock<Mode> = std::sync::OnceLock::new();
        *M.get_or_init(|| match std::env::var("CONCORDE_FLAT").as_deref() {
            Ok("check") => Mode::Check,
            Ok("twin") => Mode::Twin,
            Ok("gpu") => Mode::Gpu,
            Ok("gpucheck") => Mode::GpuCheck,
            _ => Mode::Off,
        })
    }

    pub fn name(self) -> &'static str {
        match self {
            Mode::Off => "off",
            Mode::Check => "check",
            Mode::Twin => "twin",
            Mode::Gpu => "gpu",
            Mode::GpuCheck => "gpucheck",
        }
    }

    /// Whether flat functions replace the lowerer's.
    pub fn emits(self) -> bool {
        matches!(self, Mode::Twin | Mode::Gpu | Mode::GpuCheck)
    }
}

/// The emitted flat functions of a build: their ops and block starts (op indices and block ids are positions here).
#[derive(Default)]
pub struct FlatOut {
    pub ops: Vec<Op>,
    pub blocks: Vec<u32>,
}

/// A function of a batch once emitted: its id, and its ops and blocks (`lo..hi`) in the output.
pub type Placed = (u32, (u32, u32), (u32, u32));

/// What `check` mode found, and where the flat path's time went (`CONCORDE_FLAT_TIME=1` prints it).
#[derive(Default, Clone, Debug)]
pub struct CheckStats {
    pub compared: usize,
    pub equal: usize,
    pub mismatched: usize,
    pub failed: usize,
    pub notes: Vec<String>,
    /// Nanoseconds: walks that covered their instance, walks that stopped, emission, and (check mode) the lowerer's
    /// time for the instances the walk covers.
    pub ns: [u64; 4],
    /// Why walks stopped: (site, count, nanoseconds).
    pub bails: std::collections::HashMap<(&'static str, u32), (u64, u64)>,
    /// Per-function maxima of the batches emitted: instructions, program words, loop steps (`gpu.rs` fuel).
    pub max: [u32; 3],
}

/// One shard's flat state.
pub struct Shard {
    pub mode: Mode,
    pub prog: Prog,
    pub scratch: build::Scratch,
    /// Flat mode: the shard function id of each function of `prog`, in order.
    pub fids: Vec<u32>,
    pub check: CheckStats,
}

impl Shard {
    pub fn new(mode: Mode) -> Shard {
        Shard { mode, prog: Prog::default(), scratch: Default::default(), fids: vec![], check: Default::default() }
    }

    /// Flat mode: the walk of instance `key` (function `fid`); `Some(index in the batch)` when it covers it. When it
    /// does not, what it did is a prefix of what the lowerer does next, except the reference log, which is rolled
    /// back.
    pub fn try_build(&mut self, cx: &mut Cx<'_>, m: &mut ModuleBuf, key: &Key, fid: u32) -> Option<u32> {
        let t0 = std::time::Instant::now();
        let log0 = cx.refs.as_ref().map_or(0, |r| r.log.len());
        let images = (m.data.len(), m.relocs.len(), m.rodata.len());
        let items0 = cx.items.len();
        self.prog.begin();
        let r = match build::Fb::item(cx, m, key, &mut self.prog, &mut self.scratch) {
            Ok(()) => {
                self.fids.push(fid);
                Some(self.prog.end())
            }
            Err(b) => {
                self.prog.abandon();
                if let Some(r) = cx.refs.as_mut() {
                    r.log.truncate(log0);
                }
                if undo_images(cx, m, images) {
                    self.scratch.locs.retain(|_, o| (*o as usize) < images.0);
                }
                cx.items.truncate(items0);
                let e = self.check.bails.entry((b.0, b.1)).or_default();
                e.0 += 1;
                e.1 += t0.elapsed().as_nanos() as u64;
                None
            }
        };
        self.check.ns[r.is_none() as usize] += t0.elapsed().as_nanos() as u64;
        r
    }

    /// Check mode, after the lowerer lowered `key` into ops `ops.0..` and blocks `blocks.0..` of `m`: walks it again
    /// (every query is a cache hit now; the reference log is rolled back), runs the twin and compares.
    #[allow(clippy::too_many_arguments)]
    pub fn check(
        &mut self,
        cx: &mut Cx<'_>,
        m: &mut ModuleBuf,
        key: &Key,
        ops0: usize,
        blocks0: usize,
        bound0: u64,
        data0: usize,
        lower_ns: u64,
    ) {
        let log0 = cx.refs.as_ref().map_or(0, |r| r.log.len());
        let (nf, nq) = (m.n_funcs, cx.queue.len());
        // The data the lowerer added for this function is taken out while the walk runs (it adds its own at the same
        // offsets: promoted constants), then put back.
        let lowered_data = m.data.split_off(data0.min(m.data.len()));
        let (items0, relocs0) = (cx.items.len(), m.relocs.len());
        self.prog.clear();
        self.prog.begin();
        let r = build::Fb::item(cx, m, key, &mut self.prog, &mut self.scratch);
        m.data.truncate(data0);
        m.data.extend_from_slice(&lowered_data);
        cx.items.truncate(items0);
        if m.relocs.len() > relocs0 {
            // (Data the walk placed that the lowerer did not: a walk that does not follow the lowerer.)
            m.relocs.truncate(relocs0);
            self.check.notes.push(format!("{}: the walk placed data with pointers the lowerer did not", key.def));
        }
        if let Some(rf) = cx.refs.as_mut() {
            rf.log.truncate(log0);
        }
        if m.n_funcs != nf || cx.queue.len() != nq {
            self.check.notes.push(format!("{}: the walk declared functions the lowerer did not", key.def));
        }
        if r.is_err() {
            self.prog.clear();
            return;
        }
        self.prog.end();
        let (outs, ops, blocks) = twin::run_batch(&self.prog.words, &self.prog.fns, (0, 0));
        self.prog.clear();
        self.check.compared += 1;
        self.check.ns[3] += lower_ns;
        let o = outs[0];
        if o.status != prog::status::OK {
            self.check.failed += 1;
            self.note(cx, key, format!("emission status {}", o.status));
            return;
        }
        let cpu = &m.ops()[ops0..];
        let cpu_blocks = &m.block_first_op.as_slice()[blocks0..m.n_blocks];
        let b0 = blocks0 as u32;
        let rel = |op: Op, base: u32| -> Op {
            let mut op = op;
            match op.code {
                OP_BR => op.a = op.a.wrapping_sub(base),
                OP_JMPNZ | OP_JMPZ => op.b = op.b.wrapping_sub(base),
                OP_JMP_EQ..=OP_JMP_SLE => op.d = op.d.wrapping_sub(base),
                _ => {}
            }
            op
        };
        let mut diff = None;
        if cpu.len() != ops.len() || cpu_blocks.len() != blocks.len() {
            diff = Some(format!(
                "{} ops / {} blocks, the lowerer {} / {}",
                ops.len(),
                blocks.len(),
                cpu.len(),
                cpu_blocks.len()
            ));
        }
        if diff.is_none() {
            for (i, (&a, &b)) in cpu.iter().zip(&ops).enumerate() {
                if rel(a, b0) != rel(b, 0) {
                    diff = Some(format!("op {i}: lowerer {:?}, flat {:?}", rel(a, b0), rel(b, 0)));
                    break;
                }
            }
        }
        if diff.is_none() {
            for (j, (&a, &b)) in cpu_blocks.iter().zip(&blocks).enumerate() {
                if b != NONE && a.wrapping_sub(ops0 as u32) != b {
                    diff = Some(format!("block {j}: lowerer at op {}, flat at {b}", a.wrapping_sub(ops0 as u32)));
                    break;
                }
            }
        }
        if diff.is_none() && m.bound_words - bound0 != o.bound as u64 {
            diff = Some(format!("code bound {} against the lowerer's {}", o.bound, m.bound_words - bound0));
        }
        match diff {
            None => self.check.equal += 1,
            Some(d) => {
                self.check.mismatched += 1;
                self.note(cx, key, d);
            }
        }
    }

    /// The batch's per-function maxima (instructions, words, loop steps), from a count pass of the twin.
    fn measure_maxima(&mut self) {
        let p = &self.prog;
        let mut vals = vec![[0u32; 4]; p.fns.iter().map(|f| f.n_instr).max().unwrap_or(0) as usize];
        for f in &p.fns {
            let (_, steps) = twin::count_steps(&p.words, f, &mut vals);
            let m = &mut self.check.max;
            (m[0], m[1], m[2]) = (m[0].max(f.n_instr), m[1].max(f.hi - f.lo), m[2].max(steps));
        }
    }

    fn note(&mut self, cx: &Cx<'_>, key: &Key, what: String) {
        if self.check.notes.len() < 200 {
            self.check.notes.push(format!("{}: {what}", crate::worklist::describe(cx, key)));
        }
    }

    /// Flat mode, at the end of a round: the programs walked in it, for the emitter (`emit.rs`).
    pub fn seal(&mut self) -> Option<emit::Sealed> {
        if self.fids.is_empty() {
            return None;
        }
        if std::env::var_os("CONCORDE_FLAT_TIME").is_some() {
            self.measure_maxima();
        }
        Some(emit::Sealed { prog: std::mem::take(&mut self.prog), fids: std::mem::take(&mut self.fids) })
    }
}

/// Undoes what a walk that stopped added to the data and rodata images (promoted constants, `Location`s and their file
/// names) and the maps that point into them: the lowerer adds them again, at the same offsets. (Every other effect
/// of the walk is one the lowerer repeats as a cache hit.)
/// Returns whether data was taken out (the walk's own map of locations then forgets those too).
fn undo_images(cx: &mut Cx<'_>, m: &mut ModuleBuf, (data, relocs, rodata): (usize, usize, usize)) -> bool {
    let undo_data = m.data.len() != data || m.relocs.len() != relocs;
    if undo_data {
        m.data.truncate(data);
        m.relocs.truncate(relocs);
        cx.locs.retain(|_, o| (*o as usize) < data);
        cx.forget_installed(data);
    }
    if m.rodata.len() != rodata {
        m.rodata.truncate(rodata);
        cx.strs.retain(|_, o| (*o as usize) < rodata);
    }
    undo_data
}

/// Writes the check notes and counts of all shards (`CONCORDE_FLAT=check`).
pub fn report_check(all: &[CheckStats]) {
    let mut t = CheckStats::default();
    for c in all {
        t.compared += c.compared;
        t.equal += c.equal;
        t.mismatched += c.mismatched;
        t.failed += c.failed;
        t.notes.extend(c.notes.iter().cloned());
        for i in 0..4 {
            t.ns[i] += c.ns[i];
        }
        for i in 0..3 {
            t.max[i] = t.max[i].max(c.max[i]);
        }
        for (k, v) in &c.bails {
            let e = t.bails.entry(*k).or_default();
            e.0 += v.0;
            e.1 += v.1;
        }
    }
    if Mode::from_env() == Mode::Check {
        eprintln!(
            "flat check: {} functions walked, {} equal, {} different, {} failed",
            t.compared, t.equal, t.mismatched, t.failed
        );
    }
    if std::env::var_os("CONCORDE_FLAT_TIME").is_some() {
        let ms = |i: usize| t.ns[i] as f64 / 1e6;
        eprintln!(
            "flat time (summed over shards): walks covering {:.1} ms, walks stopped {:.1} ms, emission {:.1} ms, \
             the lowerer on what the walk covers (check mode) {:.1} ms",
            ms(0),
            ms(1),
            ms(2),
            ms(3)
        );
        eprintln!(
            "flat maxima per function: {} instructions, {} words, {} loop steps (fuel cap {})",
            t.max[0],
            t.max[1],
            t.max[2],
            gpu::FUEL_CAP
        );
        let mut b: Vec<_> = t.bails.iter().collect();
        b.sort_by_key(|(_, v)| std::cmp::Reverse(v.0));
        for ((f, l), (n, ns)) in b.into_iter().take(25) {
            eprintln!("  stopped at {f}:{l}: {n} walks, {:.1} ms", *ns as f64 / 1e6);
        }
    }
    if let Ok(p) = std::env::var("CONCORDE_FLAT_CHECK_LOG") {
        let _ = std::fs::write(p, t.notes.join("\n"));
    }
}
