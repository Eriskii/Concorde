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
//! covers through the CPU twin; `gpu` through the Metal kernels.

pub mod build;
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
}

impl Mode {
    pub fn from_env() -> Mode {
        static M: std::sync::OnceLock<Mode> = std::sync::OnceLock::new();
        *M.get_or_init(|| match std::env::var("CONCORDE_FLAT").as_deref() {
            Ok("check") => Mode::Check,
            Ok("twin") => Mode::Twin,
            Ok("gpu") => Mode::Gpu,
            _ => Mode::Off,
        })
    }

    pub fn name(self) -> &'static str {
        match self {
            Mode::Off => "off",
            Mode::Check => "check",
            Mode::Twin => "twin",
            Mode::Gpu => "gpu",
        }
    }

    /// Whether flat functions replace the lowerer's.
    pub fn emits(self) -> bool {
        matches!(self, Mode::Twin | Mode::Gpu)
    }
}

/// The flat functions of one shard, emitted: their ops and block starts (block ids are indices into `blocks`, op
/// indices into `ops`).
#[derive(Default)]
pub struct FlatOut {
    pub ops: Vec<Op>,
    pub blocks: Vec<u32>,
}

/// A function of a batch once emitted: its id, and its ops and blocks (`lo..hi`) in the output.
pub type Placed = (u32, (u32, u32), (u32, u32));

/// What `check` mode found.
#[derive(Default, Clone, Debug)]
pub struct CheckStats {
    pub compared: usize,
    pub equal: usize,
    pub mismatched: usize,
    pub failed: usize,
    pub notes: Vec<String>,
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
        let log0 = cx.refs.as_ref().map_or(0, |r| r.log.len());
        self.prog.begin();
        match build::Fb::item(cx, m, key, &mut self.prog, &mut self.scratch) {
            Ok(()) => {
                self.fids.push(fid);
                Some(self.prog.end())
            }
            Err(_) => {
                self.prog.abandon();
                if let Some(r) = cx.refs.as_mut() {
                    r.log.truncate(log0);
                }
                None
            }
        }
    }

    /// Check mode, after the lowerer lowered `key` into ops `ops.0..` and blocks `blocks.0..` of `m`: walks it again
    /// (every query is a cache hit now; the reference log is rolled back), runs the twin and compares.
    pub fn check(&mut self, cx: &mut Cx<'_>, m: &mut ModuleBuf, key: &Key, ops0: usize, blocks0: usize, bound0: u64) {
        let log0 = cx.refs.as_ref().map_or(0, |r| r.log.len());
        let (nf, nq) = (m.n_funcs, cx.queue.len());
        self.prog.clear();
        self.prog.begin();
        let r = build::Fb::item(cx, m, key, &mut self.prog, &mut self.scratch);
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
        let (outs, ops, blocks) = twin::run_batch(&self.prog.words, &self.prog.fns);
        self.prog.clear();
        self.check.compared += 1;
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

    fn note(&mut self, cx: &Cx<'_>, key: &Key, what: String) {
        if self.check.notes.len() < 200 {
            self.check.notes.push(format!("{}: {what}", crate::worklist::describe(cx, key)));
        }
    }

    /// Flat mode, when the shard's rounds are over: emits the batch (through the twin for now) and returns, per
    /// function of the batch, its id and ranges in the output (`Placed`), with the output and its code bound.
    pub fn finish(&mut self) -> Result<(Vec<Placed>, FlatOut, u64), String> {
        let (outs, ops, blocks) = twin::run_batch(&self.prog.words, &self.prog.fns);
        let mut recs = Vec::with_capacity(outs.len());
        let mut bound = 0u64;
        for (o, &fid) in outs.iter().zip(&self.fids) {
            if o.status != prog::status::OK {
                return Err(format!("flat lowering: emission of function {fid} failed with status {}", o.status));
            }
            recs.push((fid, (o.op_lo, o.op_lo + o.n_ops), (o.blk_lo, o.blk_lo + o.n_blocks)));
            bound += o.bound as u64;
        }
        self.prog.clear();
        self.fids.clear();
        Ok((recs, FlatOut { ops, blocks }, bound))
    }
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
    }
    eprintln!(
        "flat check: {} functions walked, {} equal, {} different, {} failed",
        t.compared, t.equal, t.mismatched, t.failed
    );
    if let Ok(p) = std::env::var("CONCORDE_FLAT_CHECK_LOG") {
        let _ = std::fs::write(p, t.notes.join("\n"));
    }
}
