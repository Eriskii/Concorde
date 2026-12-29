//! Whether an innermost loop can run several iterations at once, and what they compute: [`analyze`] turns the loop into
//! a [`Plan`] or says why not.
//!
//! The vector loop runs iterations `0 .. n`, all of them complete ones: iterations after which the loop goes on, by
//! every exit test ([`Scev::exits`]). An exit test therefore needs no vector form, and the original loop, which stays,
//! does what is left, a panic included. When the loop's only business after iteration `n` is to leave through its latch,
//! `n` includes the last iteration and the original loop is not needed ([`Plan::direct`]).
//!
//! A loop that only looks for something also has exits that no count describes ([`Search`]).
//!
//! Conditions inside the body become masks. A load under a condition is only done when the same iteration also accesses
//! that address unconditionally; so is a store under one: if the iteration also loads that address or stores to it, no
//! other thread may write it, and writing the old value back is invisible.

use concorde_cpu::FxMap;

use super::bundle::Bundle;
use super::expr::{Cmp, Conv, Graph, Id, Node};
use crate::ir::*;
use crate::loops::LoopForest;
use crate::scev::{Count, Defs, Lin, Rec, Scev, branch_cmp};

/// A loop larger than this is not looked at.
const MAX_INSTS: usize = 300;
const MAX_BLOCKS: usize = 24;
const MAX_ACCESSES: usize = 32;
/// Lanes that one round of the vector loop has at most (`128` = `8x16` bytes = 1 full 128B Apple Silicon cache line).
pub const MAX_LANES: u32 = 128;

/// How the addresses of an access go on from one iteration to the next.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stride {
    /// The same address every time (loads only).
    Same,
    /// The next element, or with `true` the one before.
    Next(bool),
    /// Every second, third or fourth element, in a [`Bundle`].
    Every(u32),
    /// Larger constant stride (`|step| > size`, e.g. matrix column or large struct field) or runtime loop-invariant
    /// byte stride (`step_lin: Some(...)`), gathered/scattered lane-by-lane into `V128`.
    Gather,
}

#[derive(Clone, Debug)]
pub struct Access {
    pub store: bool,
    pub elem: VecElem,
    /// Address on iteration 0, and how far it moves per iteration.
    pub start: Lin,
    pub step: i64,
    /// Runtime loop-invariant byte stride per iteration when `step` is not a compile-time constant (`Stride::Gather`).
    pub step_lin: Option<Lin>,
    pub stride: Stride,
    /// Where it happens; `Node::True` for every iteration.
    pub mask: Id,
    /// What a store writes.
    pub value: Option<Id>,
    /// Address = that of the group + `off`.
    pub group: u32,
    pub off: i64,
    /// Every iteration gets here before it can leave through an exit without a count.
    pub certain: bool,
    /// The vector loop needs it.
    pub used: bool,
    /// With [`Stride::Every`], once it is used.
    pub bundle: Option<u32>,
}

/// Addresses that move together.
#[derive(Clone, Debug)]
pub struct Group {
    pub start: Lin,
    pub step: i64,
    pub step_lin: Option<Lin>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RedKind {
    /// Integer operation that may be reordered.
    Int(VecBinOp),
    /// Floating-point `FAdd` or `FMul`, in the order of the lanes.
    Ordered(FltBinOp),
    /// The value of the invariant node if a term was ever set, else the initial one. The terms are masks here and below.
    Any(Id),
    /// The initial value `| 1` if a term was ever set.
    OrBit,
    /// The initial value `& 1`, or 0 if a term was ever set.
    AndBit,
    /// Extremum value (`best`) of a paired `argmax`/`argmin` reduction (`if cmp(cand, best) { best = cand; idx = iv; }`).
    /// `terms = [(cand, false)]`, `partner` is the index in `Plan::reds` of the companion [`RedKind::ArgIdx`].
    ArgExt { is_max: bool, signed: bool, strict: bool, partner: u16 },
    /// Companion index/position reduction (`best_idx`) paired with [`RedKind::ArgExt`] at `partner`.
    /// `terms` is empty; `iv` indexes `Plan::ivs` (`iv_elem` optionally converted by `conv`).
    ArgIdx { partner: u16, iv: u32, conv: Option<Conv>, iv_elem: VecElem },
}

/// A header phi that only collects: `phi = phi op term op term ..`.
#[derive(Clone, Debug)]
pub struct Red {
    pub phi: Val,
    pub elem: VecElem,
    /// The value for the next iteration, when the loop has one latch.
    pub out: Option<Val>,
    pub kind: RedKind,
    /// What is collected, and whether it is subtracted.
    pub terms: Vec<(Id, bool)>,
}

/// A header phi that counts.
#[derive(Clone, Debug)]
pub struct HeaderIv {
    pub phi: Val,
    pub rec: Rec,
}

/// A condition on the start of the loop without which the vector loop may not run.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Check {
    /// `dist`, start of the second access - start of the first, is none that clashes ([`super::deps::clashing`]) for as
    /// many lanes as the vector loop has. `first` and `second` are the bytes they touch per iteration, or the bytes from
    /// the first to the last of several accesses close together.
    Distance { dist: Lin, step: i64, first: i64, second: i64 },
    /// The bytes that two accesses touch in all iterations do not overlap: (group, first offset, end offset) on
    /// iteration 0.
    Apart { a: (u32, i64, i64), b: (u32, i64, i64) },
    /// A loop-invariant group's bytes `[lo, hi)` all lie on one 4 KiB page (so conditional fields beside an
    /// unconditional field are readable without faulting).
    SamePage { group: u32, lo: i64, hi: i64 },
    /// A runtime-strided group's byte stride satisfies `|step_lin| >= min_bytes` so distinct iterations do not overlap.
    MinStride { group: u32, min_bytes: i64 },
}

/// A value computed in the loop and used after it.
#[allow(clippy::large_enum_variant)] // (a handful per loop)
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LiveOut {
    /// By its recurrence, on the last iteration.
    Iv(Rec),
    /// The final value of reduction `.0`.
    Red(usize),
}

/// A loop without any effect that also ends when it has found something. The vector loop only skips iterations that find
/// nothing; the original loop does the last one, and everything that is known after it comes from there. No iteration
/// after the last one may be assumed to have readable memory: see `emit/search.rs`.
#[derive(Clone, Debug)]
pub struct Search {
    /// Where an iteration leaves the loop by an exit without a count.
    pub stop: Id,
    /// Distinct stride-1 unconditional loads (1 for `memchr`/`any`, 2..=4 for `memcmp`/`slice::eq`).
    pub loads: Vec<usize>,
    pub limit: Limit,
}

/// An exit test that can be given a limit of our own: the loop goes on while `lhs op rhs`.
#[derive(Clone, Debug)]
pub struct Limit {
    pub count: Count,
    pub ty: Ty,
    pub op: ICmpOp,
    pub lhs: Val,
    pub rhs: Lin,
    /// `lhs` on iteration 0, and how far it moves.
    pub start: Lin,
    pub step: Lin,
}

impl Limit {
    /// The limit with which the loop leaves here on iteration `n`, or on the next if the limit itself is within it
    /// (`<=`), given that this is before the real one.
    pub fn after(&self, n: u64) -> Option<Lin> {
        self.start.add_scaled(&self.step, n)
    }
}

pub struct Plan {
    pub header: BlockId,
    /// All blocks of the loop.
    pub blocks: Vec<BlockId>,
    pub latches: Vec<BlockId>,
    pub graph: Graph,
    /// The recurrences of [`Node::Iv`].
    pub ivs: Vec<Rec>,
    /// In program order.
    pub accesses: Vec<Access>,
    pub groups: Vec<Group>,
    pub bundles: Vec<Bundle>,
    pub header_ivs: Vec<HeaderIv>,
    pub reds: Vec<Red>,
    pub counts: Vec<Count>,
    /// Set when the loop can be left right after the vector loop, through the edge from the latch (`.0`) to `.1`; its
    /// count in `counts` is number `.2`. The iterations then include the last one.
    pub direct: Option<(BlockId, BlockId, usize)>,
    pub live_outs: Vec<(Val, LiveOut)>,
    pub search: Option<Search>,
    pub checks: Vec<Check>,
    /// As many iterations may run at once.
    pub max_lanes: u32,
    /// This many complete iterations are left to the scalar loop.
    pub keep: u64,
    /// Instructions of the scalar loop.
    pub scalar_cost: u32,
}

pub struct Build<'a> {
    f: &'a SsaFn,
    dom: &'a DomTree,
    forest: &'a LoopForest,
    defs: &'a Defs,
    se: Scev<'a>,
    l: usize,
    g: Graph,
    ivs: Vec<Rec>,
    memo: FxMap<u32, Option<Id>>,
    /// The mask of every edge inside the loop.
    edges: Vec<(BlockId, BlockId, Id)>,
    accesses: Vec<Access>,
    /// Access of a load by its position; `None` if its address is no recurrence.
    loads: FxMap<(usize, usize), Option<u32>>,
    /// Header phis that do not count.
    accs: Vec<Val>,
    /// Blocks with an exit without a count.
    stops: Vec<BlockId>,
}

type Why = &'static str;

/// Fast zero-allocation pre-filter for innermost loops before building `Defs` / `Scev`: rejects oversized, already-vectorized,
/// call-containing, or effectful loops in one linear scan over the loop's instructions.
pub(crate) fn cheap_loop_ok(f: &SsaFn, lp: &crate::loops::Loop) -> Result<(), Why> {
    if !lp.innermost {
        return Err("not innermost");
    }
    if lp.blocks.len() > MAX_BLOCKS {
        return Err("too large");
    }
    if f.blocks[lp.header.index()].phis.iter().any(|p| f.vec_done.contains(&p.dst)) {
        return Err("done before");
    }
    let mut n_insts = 0usize;
    for &b in &lp.blocks {
        let insts = &f.blocks[b.index()].insts;
        n_insts += insts.len();
        if n_insts > MAX_INSTS {
            return Err("too large");
        }
        for inst in insts {
            match inst {
                Inst::Load { .. }
                | Inst::LoadIdx { .. }
                | Inst::Store { .. }
                | Inst::StoreIdx { .. }
                | Inst::Copy { .. }
                | Inst::Const { .. }
                | Inst::Bitcast { .. }
                | Inst::Prefetch { .. } => {}
                Inst::Call(_) => return Err("a call"),
                Inst::IntBin { op: IntBinOp::UDiv | IntBinOp::SDiv | IntBinOp::URem | IntBinOp::SRem, .. }
                | Inst::IntBinImm { op: IntBinOp::UDiv | IntBinOp::SDiv | IntBinOp::URem | IntBinOp::SRem, .. } => {}
                x if x.has_side_effects() || x.may_read_mem() || x.may_write_mem() => {
                    return Err("an instruction with an effect");
                }
                _ => {}
            }
        }
    }
    Ok(())
}

/// The plan for loop `l`, or why there is none.
pub fn analyze(f: &SsaFn, dom: &DomTree, forest: &LoopForest, defs: &Defs, l: usize) -> Result<Plan, Why> {
    let lp = &forest.loops[l];
    cheap_loop_ok(f, lp)?;
    let header = lp.header;
    let mut b = Build {
        f,
        dom,
        forest,
        defs,
        se: Scev::new(f, dom, forest, defs, l),
        l,
        g: Graph::new(),
        ivs: Vec::new(),
        memo: FxMap::default(),
        edges: Vec::new(),
        accesses: Vec::new(),
        loads: FxMap::default(),
        accs: Vec::new(),
        stops: Vec::new(),
    };
    let mut counts = b.se.exits();
    // The others only say how long the loop goes on at least, or are for what it looks for.
    let whole = counts.len();
    for &(from, _) in &lp.exits {
        if !counts.iter().any(|c| c.block == from) && !b.stops.contains(&from) {
            match b.se.at_least(from) {
                Some(c) => counts.push(c),
                None => b.stops.push(from),
            }
        }
    }
    if counts.is_empty() {
        return Err("no exit with a count");
    }
    let mut header_ivs = Vec::new();
    for p in &f.blocks[header.index()].phis {
        match b.se.rec(p.dst) {
            Some(rec) => header_ivs.push(HeaderIv { phi: p.dst, rec }),
            None => b.accs.push(p.dst),
        }
    }
    let limit = match b.stops.is_empty() {
        true => None,
        false if !b.accs.is_empty() => return Err("a search that also collects"),
        false => Some(b.limit(&counts[..whole]).ok_or("a search without a limit to change")?),
    };
    let scalar_cost = b.body(&counts)?;
    let search = limit.map(|limit| Search { stop: b.stop(), loads: Vec::new(), limit });
    let reds = b.reductions()?;
    let direct = match (&lp.latches[..], lp.exits.len()) {
        (&[latch], _) => counts[..whole].iter().position(|c| c.block == latch).map(|i| (latch, counts[i].exit, i)),
        _ => None,
    };
    let mut direct = direct.filter(|d| search.is_none() && !lp.exits.iter().any(|e| e.1 == d.1 && e.0 != d.0));
    let mut live_outs = Vec::new();
    if let Some((_, exit, _)) = direct {
        match b.live_outs(&reds, exit) {
            Some(l) => live_outs = l,
            None => direct = None,
        }
    }
    let mut plan = Plan {
        header,
        blocks: lp.blocks.clone(),
        latches: lp.latches.clone(),
        graph: b.g,
        ivs: b.ivs,
        accesses: b.accesses,
        groups: Vec::new(),
        bundles: Vec::new(),
        header_ivs,
        reds,
        counts,
        direct,
        live_outs,
        search,
        checks: Vec::new(),
        max_lanes: MAX_LANES,
        keep: 0,
        scalar_cost,
    };
    plan.mark_used()?;
    if plan.reds.is_empty() && plan.search.is_none() && !plan.accesses.iter().any(|a| a.store) {
        return Err("nothing to compute");
    }
    super::deps::check(f, defs, &mut plan)?;
    plan.one_load()?;
    Ok(plan)
}

fn elem_of(ty: Ty) -> Option<VecElem> {
    VecElem::of(ty)
}

impl<'a> Build<'a> {
    // ── Searches ──

    /// The test in `counts` whose limit can be another one for a while, preferably not one with a constant (of a
    /// pointer for null).
    fn limit(&mut self, counts: &[Count]) -> Option<Limit> {
        let mut found = None;
        for &count in counts {
            let Some((cmp, then_bb, _)) = branch_cmp(self.f, self.defs, count.block) else { continue };
            let op = if then_bb == count.stay { cmp.op } else { cmp.op.invert() };
            let bits = cmp.ty.bits();
            let mut fixed = |v: Val| self.se.rec(v).filter(|r| r.invariant()).map(|r| r.start);
            let (lhs, op, rhs) = match cmp.rhs {
                Err(k) => (cmp.lhs, op, Some(Lin::konst_of(bits, k))),
                Ok(v) => match fixed(v) {
                    None => (v, op.swap(), fixed(cmp.lhs)),
                    limit => (cmp.lhs, op, limit),
                },
            };
            let Some(rhs) = rhs.filter(|r| r.bits == bits) else { continue };
            let Some(rec) = self.se.rec(lhs).filter(|r| r.start.bits == bits) else { continue };
            // Values that come again would end the loop too early.
            let small = rec.step.sconst().is_some_and(|k| k != 0 && k.unsigned_abs() < 1 << (bits / 2));
            if small && op != ICmpOp::Eq {
                let limit = Limit { count, ty: cmp.ty, op, lhs, rhs, start: rec.start, step: rec.step };
                if rhs.konst().is_none() {
                    return Some(limit);
                }
                found = found.or(Some(limit));
            }
        }
        found
    }

    /// The mask of all edges out of the loop.
    fn stop(&mut self) -> Id {
        let blocks = &self.forest.loops[self.l].blocks;
        let out: Vec<Id> = self.edges.iter().filter(|e| !blocks.contains(&e.1)).map(|e| e.2).collect();
        let no = self.g.mask_const(false);
        out.into_iter().fold(no, |m, e| self.g.or(m, e))
    }

    // ── The body ──

    /// Masks of all edges, all memory accesses, the values of all stores. Returns the scalar loop's cost.
    fn body(&mut self, counts: &[Count]) -> Result<u32, Why> {
        let lp = &self.forest.loops[self.l];
        let yes = self.g.mask_const(true);
        let mut cost = 0;
        for &b in &lp.blocks {
            let mask = if lp.latches.iter().all(|&x| self.dom.dominates(b, x)) {
                yes
            } else {
                let into: Vec<Id> = self.edges.iter().filter(|e| e.1 == b).map(|e| e.2).collect();
                let mut m = self.g.mask_const(false);
                for e in into {
                    m = self.g.or(m, e);
                }
                m
            };
            for i in 0..self.f.blocks[b.index()].insts.len() {
                cost += self.memory_inst(b, i, mask)?;
            }
            cost += self.leave(b, mask, counts)?;
        }
        Ok(cost)
    }

    /// Registers instruction `i` of `b` if it touches memory. Returns what it costs.
    fn memory_inst(&mut self, b: BlockId, i: usize, mask: Id) -> Result<u32, Why> {
        let (store, ty, base, idx, scale, off) = match self.f.blocks[b.index()].insts[i] {
            Inst::Load { ty, ptr, off, .. } => (None, ty, ptr, None, 0, off),
            Inst::LoadIdx { ty, base, idx, scale, .. } => (None, ty, base, Some(idx), scale, 0),
            Inst::Store { ty, ptr, off, val } => (Some(val), ty, ptr, None, 0, off),
            Inst::StoreIdx { ty, base, idx, scale, val } => (Some(val), ty, base, Some(idx), scale, 0),
            Inst::Call(_) => return Err("a call"),
            Inst::Copy { .. } | Inst::Const { .. } | Inst::Bitcast { .. } => return Ok(0),
            Inst::IntBin {
                ty,
                op: op @ (IntBinOp::UDiv | IntBinOp::SDiv | IntBinOp::URem | IntBinOp::SRem),
                rhs,
                ..
            } => {
                let d = self.defs.konst(self.f, rhs).map(|k| k & ty.mask_u64());
                let signed = matches!(op, IntBinOp::SDiv | IntBinOp::SRem);
                if d.is_some_and(|d| d != 0 && (!signed || d != ty.mask_u64())) {
                    return Ok(8);
                }
                return Err("a division that may trap");
            }
            Inst::IntBinImm {
                ty,
                op: op @ (IntBinOp::UDiv | IntBinOp::SDiv | IntBinOp::URem | IntBinOp::SRem),
                imm,
                ..
            } => {
                let d = imm & ty.mask_u64();
                let signed = matches!(op, IntBinOp::SDiv | IntBinOp::SRem);
                if d != 0 && (!signed || d != ty.mask_u64()) {
                    return Ok(8);
                }
                return Err("a division that may trap");
            }
            Inst::Prefetch { .. } => return Ok(0),
            ref x if x.has_side_effects() || x.may_read_mem() || x.may_write_mem() => {
                return Err("an instruction with an effect");
            }
            _ => return Ok(1),
        };
        let addr = self.address(base, idx, scale, off);
        let elem = elem_of(ty);
        let (Some((start, const_step, full_step)), Some(elem)) = (addr, elem) else {
            if store.is_some() {
                return Err("a store to an address that is no recurrence");
            }
            self.loads.insert((b.index(), i), None);
            return Ok(1);
        };
        if self.accesses.len() == MAX_ACCESSES {
            return Err("too many accesses");
        }
        let size = ty.bytes() as i64;
        let (step, step_lin, stride) = match const_step {
            Some(0) => (0, None, Some(Stride::Same)),
            Some(s) if s.abs() == size => (s, None, Some(Stride::Next(s < 0))),
            Some(s) if (2..=4).contains(&(s / size)) && s % size == 0 => {
                (s, None, Some(Stride::Every((s / size) as u32)))
            }
            Some(s) if s.abs() > size && elem.bits() >= 32 => (s, None, Some(Stride::Gather)),
            None if elem.bits() >= 32 && (store.is_none() || self.g.at(mask) == Node::True) => {
                (0, Some(full_step), Some(Stride::Gather))
            }
            _ => (0, None, None),
        };
        if store.is_some() && !matches!(stride, Some(Stride::Next(_) | Stride::Every(_) | Stride::Gather)) {
            return Err("a store that is not to the next element");
        }
        let Some(stride) = stride else {
            self.loads.insert((b.index(), i), None);
            return Ok(1);
        };
        let value = match store {
            Some(v) => Some(self.arg(v, elem).ok_or("a stored value without a vector form")?),
            None => None,
        };
        if store.is_none() {
            self.loads.insert((b.index(), i), Some(self.accesses.len() as u32));
        }
        let certain = self.stops.iter().all(|&s| self.dom.dominates(b, s));
        self.accesses.push(Access {
            store: store.is_some(),
            elem,
            start,
            step,
            step_lin,
            stride,
            mask,
            value,
            group: 0,
            off: 0,
            certain,
            used: store.is_some(),
            bundle: None,
        });
        Ok(1)
    }

    /// `base + (idx << scale) + off` on iteration 0 and its step (constant `sconst()` if known, plus full `Lin`).
    fn address(&mut self, base: Val, idx: Option<Val>, scale: u8, off: i32) -> Option<(Lin, Option<i64>, Lin)> {
        let b = self.se.rec(base)?;
        let (mut start, mut step) = (b.start, b.step);
        if let Some(i) = idx {
            if self.f.val_ty(i).bits() != 64 {
                return None;
            }
            let i = self.se.rec(i)?;
            start = start.add_scaled(&i.start, 1 << scale)?;
            step = step.add_scaled(&i.step, 1 << scale)?;
        }
        let start = start.add(&Lin::konst_of(64, off as i64 as u64))?;
        Some((start, step.sconst(), step))
    }

    /// The masks of the edges out of `b` that stay in the loop. An exit that is counted is never taken here.
    fn leave(&mut self, b: BlockId, mask: Id, counts: &[Count]) -> Result<u32, Why> {
        if let Some(c) = counts.iter().find(|c| c.block == b) {
            self.edge(b, c.stay, mask);
            return Ok(2);
        }
        match self.f.blocks[b.index()].term {
            Terminator::Jump(t) => {
                self.edge(b, t, mask);
                Ok(0)
            }
            Terminator::BrIf { cond, then_bb, else_bb } => {
                let c = self.truth(cond).ok_or("a condition without a vector form")?;
                self.fork(b, mask, c, then_bb, else_bb);
                Ok(3)
            }
            Terminator::BrICmp { .. } | Terminator::BrICmpImm { .. } => {
                let (cmp, then_bb, else_bb) = branch_cmp(self.f, self.defs, b).ok_or("a branch of no known kind")?;
                let e = elem_of(cmp.ty).ok_or("a wide comparison")?;
                let c = self.icmp(e, cmp.op, cmp.lhs, cmp.rhs).ok_or("a condition without a vector form")?;
                self.fork(b, mask, c, then_bb, else_bb);
                Ok(3)
            }
            Terminator::Switch { val, ty, default, ref cases } => {
                let e = elem_of(ty).ok_or("a wide switch")?;
                let v = self.arg(val, e).ok_or("a condition without a vector form")?;
                let mut rest = mask;
                for &(k, to) in cases {
                    let k = self.g.konst(e, k);
                    let hit = self.g.cmp(e, Cmp::Eq, v, k);
                    let (on, not) = (self.g.and(mask, hit), self.g.not(hit));
                    self.edge(b, to, on);
                    rest = self.g.and(rest, not);
                }
                self.edge(b, default, rest);
                Ok(4)
            }
            _ => Err("an end inside the loop"),
        }
    }

    fn fork(&mut self, b: BlockId, mask: Id, c: Id, then_bb: BlockId, else_bb: BlockId) {
        let n = self.g.not(c);
        let (t, e) = (self.g.and(mask, c), self.g.and(mask, n));
        self.edge(b, then_bb, t);
        self.edge(b, else_bb, e);
    }

    fn edge(&mut self, from: BlockId, to: BlockId, mask: Id) {
        match self.edges.iter().position(|e| (e.0, e.1) == (from, to)) {
            Some(i) => self.edges[i].2 = self.g.or(self.edges[i].2, mask),
            None => self.edges.push((from, to, mask)),
        }
    }

    /// The value that arrives in a block over the edges `args`.
    fn merge(&mut self, elem: VecElem, to: BlockId, args: &[(BlockId, Val)]) -> Option<Id> {
        let mut out: Option<(Id, Id)> = None;
        for &(from, v) in args {
            let m = self.edges.iter().find(|e| (e.0, e.1) == (from, to))?.2;
            if self.g.at(m) == Node::False {
                continue;
            }
            let v = self.arg(v, elem)?;
            out = Some(match out {
                None => (m, v),
                Some((n, w)) if w == v => (self.g.or(m, n), v),
                // One of the two edges is taken, so either mask decides: the simpler one, without what both share.
                Some((n, w)) => {
                    let c = self.split(m, n);
                    (self.g.or(m, n), self.g.select(elem, c, v, w))
                }
            });
        }
        out.map(|o| o.1)
    }

    /// A mask that is set where `m` is and clear where `n` is, for masks that are never both set.
    fn split(&mut self, m: Id, n: Id) -> Id {
        if let (Node::And(a, b), Node::And(c, d)) = (self.g.at(m), self.g.at(n)) {
            for (p, q, r, s) in [(a, b, c, d), (a, b, d, c), (b, a, c, d), (b, a, d, c)] {
                if p == r && self.g.not(q) == s {
                    return q;
                }
            }
        }
        // The second mask may be the simpler one.
        if matches!(self.g.at(m), Node::And(..) | Node::Or(..)) && !matches!(self.g.at(n), Node::And(..) | Node::Or(..))
        {
            return self.g.not(n);
        }
        m
    }

    // ── Values ──

    /// `v` as lanes of `elem`: its low part if it is wider.
    fn arg(&mut self, v: Val, elem: VecElem) -> Option<Id> {
        let n = self.value(v)?;
        let e = self.g.elem(n)?;
        if e == elem {
            return Some(n);
        }
        if e.bits() == elem.bits() {
            return Some(self.g.conv(e, elem, Conv::Bits, n));
        }
        (!e.is_float() && !elem.is_float() && e.bits() > elem.bits()).then(|| self.g.resize(n, elem, false))
    }

    /// Where the byte `v` is not 0.
    fn truth(&mut self, v: Val) -> Option<Id> {
        let n = self.arg(v, VecElem::I8)?;
        let zero = self.g.konst(VecElem::I8, 0);
        let is0 = self.g.cmp(VecElem::I8, Cmp::Eq, n, zero);
        Some(self.g.not(is0))
    }

    fn icmp(&mut self, e: VecElem, op: ICmpOp, lhs: Val, rhs: Result<Val, u64>) -> Option<Id> {
        // Exact bit-level identity for ALL signed & unsigned integers (incl. negative values & `MIN`):
        // `(x % ±2^k) == 0`  <=>  `(x & (2^k - 1)) == 0`, collapsing 7-op signed `SRem` in `filter(|&x| x % 2 == 0)`
        // to 2 ops (`And + CmEq`) across ARM64 NEON and x86_64 SSE!
        if matches!(op, ICmpOp::Eq | ICmpOp::Ne) && !e.is_float() {
            let mask_e = u64::MAX >> (64 - e.bits());
            let rhs_zero = match rhs {
                Err(k) => (k & mask_e) == 0,
                Ok(v) => self.defs.konst(self.f, v).is_some_and(|k| (k & mask_e) == 0),
            };
            let lhs_zero = self.defs.konst(self.f, lhs).is_some_and(|k| (k & mask_e) == 0);
            let rem_v = if rhs_zero {
                Some(lhs)
            } else if lhs_zero {
                rhs.ok()
            } else {
                None
            };
            if let Some(rv) = rem_v
                && let Some(inst) = self.defs.inst(self.f, rv)
            {
                let rem_pair = match *inst {
                    Inst::IntBinImm { ty, op: rop @ (IntBinOp::SRem | IntBinOp::URem), lhs: x, imm, .. }
                        if ty == e.scalar_ty() =>
                    {
                        Some((x, rop == IntBinOp::SRem, imm))
                    }
                    Inst::IntBin { ty, op: rop @ (IntBinOp::SRem | IntBinOp::URem), lhs: x, rhs: dv, .. }
                        if ty == e.scalar_ty() =>
                    {
                        self.defs.konst(self.f, dv).map(|d| (x, rop == IntBinOp::SRem, d))
                    }
                    _ => None,
                };
                if let Some((x, signed, d)) = rem_pair {
                    let by = if signed {
                        let sh = 64 - e.bits();
                        (((d << sh) as i64) >> sh).unsigned_abs()
                    } else {
                        d & mask_e
                    };
                    if by.is_power_of_two() && by >= 2 {
                        let a = self.arg(x, e)?;
                        let m = self.g.konst(e, by - 1);
                        let masked = self.g.bin(e, VecBinOp::And, a, m);
                        let zero = self.g.konst(e, 0);
                        let eq = self.g.cmp(e, Cmp::Eq, masked, zero);
                        return Some(if op == ICmpOp::Eq { eq } else { self.g.not(eq) });
                    }
                }
            }
        }
        let a = self.arg(lhs, e)?;
        let b = match rhs {
            Ok(v) => self.arg(v, e)?,
            Err(k) => self.g.konst(e, k),
        };
        Some(match op {
            ICmpOp::Eq => self.g.cmp(e, Cmp::Eq, a, b),
            ICmpOp::Ne => {
                let m = self.g.cmp(e, Cmp::Eq, a, b);
                self.g.not(m)
            }
            ICmpOp::ULt => self.g.cmp(e, Cmp::GtU, b, a),
            ICmpOp::ULe => self.g.cmp(e, Cmp::GeU, b, a),
            ICmpOp::UGt => self.g.cmp(e, Cmp::GtU, a, b),
            ICmpOp::UGe => self.g.cmp(e, Cmp::GeU, a, b),
            ICmpOp::SLt => self.g.cmp(e, Cmp::Gt, b, a),
            ICmpOp::SLe => self.g.cmp(e, Cmp::Ge, b, a),
            ICmpOp::SGt => self.g.cmp(e, Cmp::Gt, a, b),
            ICmpOp::SGe => self.g.cmp(e, Cmp::Ge, a, b),
        })
    }

    fn value(&mut self, v: Val) -> Option<Id> {
        if let Some(&n) = self.memo.get(&v.0) {
            return n;
        }
        let n = self.value_of(v);
        self.memo.insert(v.0, n);
        n
    }

    fn value_of(&mut self, v: Val) -> Option<Id> {
        let elem = elem_of(self.f.val_ty(v))?;
        if self.se.outside(v) {
            return Some(match self.defs.konst(self.f, v) {
                Some(k) => self.g.konst(elem, k),
                None => self.g.add(Node::Splat { elem, val: v }),
            });
        }
        if let Some(phi) = self.accs.iter().position(|&p| p == v) {
            return Some(self.g.add(Node::Acc { elem, phi: phi as u32 }));
        }
        if let Some(r) = self.se.rec(v) {
            if let Some(k) = r.start.konst().filter(|_| r.invariant()) {
                return Some(self.g.konst(elem, k));
            }
            let iv = self.ivs.iter().position(|x| (x.start, x.step) == (r.start, r.step)).unwrap_or_else(|| {
                self.ivs.push(r);
                self.ivs.len() - 1
            });
            return Some(self.g.add(Node::Iv { elem, iv: iv as u32 }));
        }
        if let Some(p) = self.defs.phi(self.f, v) {
            let to = self.defs.block(v);
            return self.merge(elem, to, &p.args);
        }
        let (b, i) = self.defs.pos(v)?;
        self.inst(b, i, v, elem)
    }

    fn inst(&mut self, b: usize, i: usize, v: Val, elem: VecElem) -> Option<Id> {
        use VecBinOp as B;
        use VecUnOp as U;
        Some(match self.f.blocks[b].insts[i] {
            Inst::Const { val, .. } => self.g.konst(elem, val),
            Inst::Copy { src, .. } | Inst::Bitcast { src, .. } => self.arg(src, elem)?,
            Inst::Load { .. } | Inst::LoadIdx { .. } => {
                let acc = (*self.loads.get(&(b, i))?)?;
                self.g.add(Node::Load { elem, acc })
            }
            Inst::IntBin { op, lhs, rhs, .. } => {
                let (x, y) = (self.arg(lhs, elem)?, self.arg(rhs, elem)?);
                self.int_bin(elem, op, x, y)?
            }
            Inst::IntBinImm { op, lhs, imm, .. } => {
                let (x, y) = (self.arg(lhs, elem)?, self.g.konst(elem, imm));
                self.int_bin(elem, op, x, y)?
            }
            Inst::IntOvf { dst_val, dst_ovf, op, lhs, rhs, ty, .. } if dst_val == v || dst_ovf == v => {
                let e = elem_of(ty)?;
                let (x, y) = (self.arg(lhs, e)?, self.arg(rhs, e)?);
                if dst_val == v {
                    let op = match op {
                        OvfOp::AddU | OvfOp::AddS => B::Add,
                        OvfOp::SubU | OvfOp::SubS => B::Sub,
                        OvfOp::MulU | OvfOp::MulS => B::Mul,
                    };
                    self.g.bin(e, op, x, y)
                } else {
                    let m = match op {
                        OvfOp::AddU => {
                            let s = self.g.bin(e, B::Add, x, y);
                            self.g.cmp(e, Cmp::GtU, x, s)
                        }
                        OvfOp::SubU => self.g.cmp(e, Cmp::GtU, y, x),
                        _ => return None,
                    };
                    self.g.from_mask(elem, m)
                }
            }
            Inst::IntUn { op, src, .. } => {
                let x = self.arg(src, elem)?;
                match op {
                    IntUnOp::Neg => self.g.un(elem, U::Neg, x),
                    IntUnOp::Not => self.g.un(elem, U::Not, x),
                    IntUnOp::Clz => self.g.un(elem, U::Clz, x),
                    IntUnOp::Popcnt => self.g.un(elem, U::Popcnt, x),
                    IntUnOp::Bswap if elem != VecElem::I8 => self.g.un(elem, U::Bswap, x),
                    _ => return None,
                }
            }
            Inst::FltBin { op, lhs, rhs, .. } => {
                let (x, y) = (self.arg(lhs, elem)?, self.arg(rhs, elem)?);
                let op = match op {
                    FltBinOp::FAdd => B::FAdd,
                    FltBinOp::FSub => B::FSub,
                    FltBinOp::FMul => B::FMul,
                    FltBinOp::FDiv => B::FDiv,
                };
                self.g.bin(elem, op, x, y)
            }
            Inst::FltUn { op, src, .. } => {
                let x = self.arg(src, elem)?;
                self.g.un(elem, if op == FltUnOp::FNeg { U::Neg } else { U::FSqrt }, x)
            }
            Inst::MAdd { ty, lhs, rhs, acc, is_sub, .. } if !ty.is_float() => {
                let (x, y, z) = (self.arg(lhs, elem)?, self.arg(rhs, elem)?, self.arg(acc, elem)?);
                let p = self.g.bin(elem, B::Mul, x, y);
                self.g.bin(elem, if is_sub { B::Sub } else { B::Add }, z, p)
            }
            Inst::ICmp { ty, op, lhs, rhs, .. } => {
                let m = self.icmp(elem_of(ty)?, op, lhs, Ok(rhs))?;
                self.g.from_mask(elem, m)
            }
            Inst::ICmpImm { ty, op, lhs, imm, .. } => {
                let m = self.icmp(elem_of(ty)?, op, lhs, Err(imm))?;
                self.g.from_mask(elem, m)
            }
            Inst::FCmp { ty, op, lhs, rhs, .. } => {
                let e = elem_of(ty)?;
                let (x, y) = (self.arg(lhs, e)?, self.arg(rhs, e)?);
                let m = match op {
                    FCmpOp::Eq | FCmpOp::Ne => self.g.cmp(e, Cmp::Eq, x, y),
                    FCmpOp::Lt => self.g.cmp(e, Cmp::Gt, y, x),
                    FCmpOp::Le => self.g.cmp(e, Cmp::Ge, y, x),
                    FCmpOp::Gt => self.g.cmp(e, Cmp::Gt, x, y),
                    FCmpOp::Ge => self.g.cmp(e, Cmp::Ge, x, y),
                };
                let m = if op == FCmpOp::Ne { self.g.not(m) } else { m };
                self.g.from_mask(elem, m)
            }
            Inst::Select { cond, tval, fval, .. } => {
                let (c, t, e) = (self.truth(cond)?, self.arg(tval, elem)?, self.arg(fval, elem)?);
                self.g.select(elem, c, t, e)
            }
            Inst::ZExt { src_ty, src, .. } => {
                let x = self.arg(src, elem_of(src_ty)?)?;
                self.g.resize(x, elem, false)
            }
            Inst::SExt { src_ty, src, .. } => {
                let x = self.arg(src, elem_of(src_ty)?)?;
                self.g.resize(x, elem, true)
            }
            Inst::Trunc { src, .. } => {
                let x = self.value(src)?;
                self.g.resize(x, elem, false)
            }
            Inst::IntToFlt { src_ty, signed, src, .. } => {
                let e = elem_of(src_ty)?;
                let x = self.arg(src, e)?;
                // Widening first is exact. Of a wider number the low half has to say it all: narrowing the converted
                // number would round twice.
                let small = self.g.umax(x) <= i32::MAX as u64;
                let sext = matches!(self.g.at(x), Node::Conv { op: Conv::SExt, .. });
                if e.bits() > elem.bits() && !(small || signed && sext) {
                    return None;
                }
                let x = self.g.resize(x, elem.to_int(), signed);
                // (A number that is not negative is the same either way.)
                let op = if signed || small { Conv::IntToFltS } else { Conv::IntToFltU };
                self.g.conv(elem.to_int(), elem, op, x)
            }
            Inst::FltToInt { src_ty, signed, src, .. } => {
                let e = elem_of(src_ty)?;
                let x = self.arg(src, e)?;
                self.flt_to_int(e, elem, signed, x)?
            }
            Inst::FpExt { src, .. } => {
                let x = self.arg(src, VecElem::F32)?;
                self.g.conv(VecElem::F32, VecElem::F64, Conv::FExt, x)
            }
            Inst::FpTrunc { src, .. } => {
                let x = self.arg(src, VecElem::F64)?;
                self.g.conv(VecElem::F64, VecElem::F32, Conv::FNarrow, x)
            }
            Inst::PtrIdx { base, idx, scale, .. } => {
                let (x, y) = (self.arg(base, elem)?, self.arg(idx, elem)?);
                let y = self.g.un(elem, U::ShlImm(scale), y);
                self.g.bin(elem, B::Add, x, y)
            }
            _ => return None,
        })
    }

    fn int_bin(&mut self, elem: VecElem, op: IntBinOp, x: Id, y: Id) -> Option<Id> {
        use VecBinOp as B;
        let op = match op {
            IntBinOp::UDiv | IntBinOp::SDiv => {
                let d = self.g.as_konst(y)?;
                return self.g.divide(elem, x, d, op == IntBinOp::SDiv);
            }
            IntBinOp::URem | IntBinOp::SRem => {
                let d = self.g.as_konst(y)?;
                return self.g.remainder(elem, x, d, op == IntBinOp::SRem);
            }
            IntBinOp::Add => B::Add,
            IntBinOp::Sub => B::Sub,
            IntBinOp::Mul => B::Mul,
            IntBinOp::And => B::And,
            IntBinOp::Or => B::Or,
            IntBinOp::Xor => B::Xor,
            IntBinOp::Shl => B::Shl,
            IntBinOp::LShr => B::LShr,
            IntBinOp::AShr => B::AShr,
            IntBinOp::Ror => {
                let k = self.g.as_konst(y)? as u32 % elem.bits();
                if k == 0 {
                    return Some(x);
                }
                let hi = self.g.un(elem, VecUnOp::ShlImm((elem.bits() - k) as u8), x);
                let lo = self.g.un(elem, VecUnOp::UShrImm(k as u8), x);
                return Some(self.g.bin(elem, B::Or, hi, lo));
            }
            IntBinOp::MulHU | IntBinOp::MulHS => {
                let wide = elem.widen()?;
                let signed = op == IntBinOp::MulHS;
                let wx = self.g.resize(x, wide, signed);
                let wy = self.g.resize(y, wide, signed);
                let prod = self.g.bin(wide, B::Mul, wx, wy);
                let hi = self.g.un(wide, VecUnOp::UShrImm(elem.bits() as u8), prod);
                return Some(self.g.resize(hi, elem, false));
            }
        };
        Some(self.g.bin(elem, op, x, y))
    }

    /// Rust's saturating conversion. To narrower integers: through one of the float's width, then clamped.
    fn flt_to_int(&mut self, from: VecElem, to: VecElem, signed: bool, x: Id) -> Option<Id> {
        let conv = |g: &mut Graph, f: VecElem, x, signed: bool| {
            g.conv(f, f.to_int(), if signed { Conv::FltToIntS } else { Conv::FltToIntU }, x)
        };
        if to.bits() == from.bits() {
            return Some(conv(&mut self.g, from, x, signed));
        }
        if to.bits() > from.bits() {
            let x = self.g.conv(VecElem::F32, VecElem::F64, Conv::FExt, x);
            return Some(conv(&mut self.g, VecElem::F64, x, signed));
        }
        if from != VecElem::F32 {
            return None; // would need 64-bit minimum and maximum
        }
        let (e, bits) = (VecElem::I32, to.bits());
        let (lo, hi) = if signed { (-(1i64 << (bits - 1)), (1i64 << (bits - 1)) - 1) } else { (0, (1i64 << bits) - 1) };
        let i = conv(&mut self.g, from, x, true);
        let (lo, hi) = (self.g.konst(e, lo as u64), self.g.konst(e, hi as u64));
        let i = self.g.bin(e, VecBinOp::MaxS, i, lo);
        let i = self.g.bin(e, VecBinOp::MinS, i, hi);
        Some(self.g.resize(i, to, false))
    }

    // ── Reductions ──

    /// Parses a comparison mask `mask` comparing `cand` against `Node::Acc { elem, phi: val_phi }` for an extremum
    /// update `if update_on_true { best = cand }` (or inverted when `!update_on_true`).
    /// Returns `(is_max, signed, strict)` where `strict` means `>`/`<` (FIRST-wins) and `!strict` means `>=`/`<=` (LAST-wins).
    fn extract_ext_cmp(
        &self,
        mask: Id,
        val_elem: VecElem,
        cand: Id,
        val_phi: u32,
        mut update_on_true: bool,
    ) -> Option<(bool, bool, bool)> {
        let mut m = mask;
        if let Node::Not(inner) = self.g.at(m) {
            m = inner;
            update_on_true = !update_on_true;
        }
        let Node::Cmp { elem, op, a, b } = self.g.at(m) else { return None };
        if elem != val_elem || op == Cmp::Eq {
            return None;
        }
        let is_acc = |id: Id| matches!(self.g.at(id), Node::Acc { elem: e, phi } if e == val_elem && phi == val_phi);
        let mut cand_on_lhs = if a == cand && is_acc(b) {
            true
        } else if b == cand && is_acc(a) {
            false
        } else {
            return None;
        };
        let signed = elem.is_float() || matches!(op, Cmp::Gt | Cmp::Ge);
        let mut strict = matches!(op, Cmp::Gt | Cmp::GtU);
        if !update_on_true {
            // For floats, `!(a > b)` is true on NaN (overwriting `best` with NaN!), which is NOT standard `if x > best`.
            if elem.is_float() {
                return None;
            }
            // For integers: `!(a > b) <=> b >= a`, `!(a >= b) <=> b > a`.
            cand_on_lhs = !cand_on_lhs;
            strict = !strict;
        }
        Some((cand_on_lhs, signed, strict))
    }

    fn reductions(&mut self) -> Result<Vec<Red>, Why> {
        let header = self.forest.loops[self.l].header;
        let accs = self.accs.clone();
        let mut raw: Vec<(Val, VecElem, Id, Option<Val>)> = Vec::with_capacity(accs.len());
        for &phi in &accs {
            let p = self.defs.phi(self.f, phi).expect("a header phi");
            let elem =
                elem_of(p.ty).filter(|_| p.ty != Ty::Ptr).ok_or("a value of a type without lanes goes around")?;
            let inside: Vec<_> = p.args.iter().copied().filter(|a| self.forest.contains(self.l, a.0)).collect();
            let next =
                self.merge(elem, header, &inside).ok_or("a value that goes around the loop, not in vector form")?;
            let out_v = if inside.len() == 1 { Some(inside[0].1) } else { None };
            raw.push((phi, elem, next, out_v));
        }

        // Phase 1: recognize paired `(ArgExt, ArgIdx)` reductions (`if a[i] > best { best = a[i]; best_idx = i; }`).
        #[derive(Clone, Copy)]
        struct ExtCand {
            cand: Id,
            is_max: bool,
            signed: bool,
            /// `None` if `expr.rs` folded integer `Select(Cmp)` -> `Min/Max` (strictness comes from `ArgIdx`'s `Cmp`).
            strict: Option<bool>,
        }
        let mut ext_cands: Vec<Option<ExtCand>> = vec![None; raw.len()];
        for (i, &(_, elem, next, _)) in raw.iter().enumerate() {
            let is_acc = |id: Id| matches!(self.g.at(id), Node::Acc { elem: e, phi } if e == elem && phi == i as u32);
            match self.g.at(next) {
                Node::Bin {
                    elem: be,
                    op: op @ (VecBinOp::MaxS | VecBinOp::MaxU | VecBinOp::MinS | VecBinOp::MinU),
                    a,
                    b,
                } if be == elem => {
                    let cand = if is_acc(a) && !self.g.has_acc(b) {
                        b
                    } else if is_acc(b) && !self.g.has_acc(a) {
                        a
                    } else {
                        continue;
                    };
                    ext_cands[i] = Some(ExtCand {
                        cand,
                        is_max: matches!(op, VecBinOp::MaxS | VecBinOp::MaxU),
                        signed: matches!(op, VecBinOp::MaxS | VecBinOp::MinS),
                        strict: None,
                    });
                }
                Node::Select { elem: se, mask, t, f } if se == elem => {
                    let (cand, update_on_true) = if is_acc(f) && !self.g.has_acc(t) {
                        (t, true)
                    } else if is_acc(t) && !self.g.has_acc(f) {
                        (f, false)
                    } else {
                        continue;
                    };
                    if let Some((is_max, signed, strict)) =
                        self.extract_ext_cmp(mask, elem, cand, i as u32, update_on_true)
                    {
                        ext_cands[i] = Some(ExtCand { cand, is_max, signed, strict: Some(strict) });
                    }
                }
                _ => {}
            }
        }
        let mut paired: Vec<Option<(RedKind, Vec<(Id, bool)>)>> = vec![None; raw.len()];
        for (j, &(_, idx_elem, next, _)) in raw.iter().enumerate() {
            if idx_elem.is_float() {
                continue;
            }
            let Node::Select { elem: se, mask, t, f } = self.g.at(next) else { continue };
            if se != idx_elem {
                continue;
            }
            let is_idx_acc =
                |id: Id| matches!(self.g.at(id), Node::Acc { elem: e, phi } if e == idx_elem && phi == j as u32);
            let (payload, update_on_true) = if is_idx_acc(f) && !self.g.has_acc(t) {
                (t, true)
            } else if is_idx_acc(t) && !self.g.has_acc(f) {
                (f, false)
            } else {
                continue;
            };
            let (iv, iv_elem, conv) = match self.g.at(payload) {
                Node::Iv { elem: ie, iv } if !ie.is_float() => (iv, ie, None),
                Node::Conv { from, to, op: op @ (Conv::ZExt | Conv::SExt | Conv::Trunc), a }
                    if to == idx_elem && !from.is_float() =>
                {
                    let Node::Iv { elem: ie, iv } = self.g.at(a) else { continue };
                    if ie != from {
                        continue;
                    }
                    (iv, ie, Some(op))
                }
                _ => continue,
            };
            for (i, &(_, val_elem, _, _)) in raw.iter().enumerate() {
                if i == j || paired[i].is_some() || paired[j].is_some() {
                    continue;
                }
                let Some(ec) = ext_cands[i] else { continue };
                let Some((is_max, signed, strict)) =
                    self.extract_ext_cmp(mask, val_elem, ec.cand, i as u32, update_on_true)
                else {
                    continue;
                };
                if is_max == ec.is_max && signed == ec.signed && ec.strict.is_none_or(|s| s == strict) {
                    paired[i] =
                        Some((RedKind::ArgExt { is_max, signed, strict, partner: j as u16 }, vec![(ec.cand, false)]));
                    paired[j] = Some((RedKind::ArgIdx { partner: i as u16, iv, conv, iv_elem }, Vec::new()));
                    break;
                }
            }
        }

        let mut out = Vec::with_capacity(raw.len());
        for (i, (phi, elem, next, out_v)) in raw.into_iter().enumerate() {
            if let Some((kind, terms)) = paired[i].take() {
                out.push(Red { phi, elem, out: out_v, kind, terms });
                continue;
            }
            let mut kind = None;
            let mut terms = Vec::new();
            self.chain(next, i as u32, &mut kind, &mut terms).ok_or("a value that depends on the iteration before")?;
            let mut kind = kind.ok_or("a value that goes around unchanged")?;
            // `found |= x == y`: only whether it ever happened matters.
            if let RedKind::Int(op @ (VecBinOp::Or | VecBinOp::And)) = kind
                && let Some(masks) = terms.iter().map(|t| self.g.as_bool(t.0)).collect::<Option<Vec<Id>>>()
            {
                let or = op == VecBinOp::Or;
                kind = if or { RedKind::OrBit } else { RedKind::AndBit };
                terms = masks.into_iter().map(|m| (if or { m } else { self.g.not(m) }, false)).collect();
            }
            out.push(Red { phi, elem, out: out_v, kind, terms });
        }
        Ok(out)
    }

    /// Takes `n = phi op term op ..` apart.
    fn chain(&mut self, n: Id, phi: u32, kind: &mut Option<RedKind>, terms: &mut Vec<(Id, bool)>) -> Option<()> {
        let mut at = n;
        loop {
            let (k, t, next) = match self.g.at(at) {
                Node::Acc { phi: p, .. } => return (p == phi).then_some(()),
                Node::Select { elem, mask, t, f } if !self.g.has_acc(mask) => {
                    match (self.g.has_acc(t), self.g.has_acc(f)) {
                        (true, true) => {
                            at = self.choice(elem, mask, t, f, kind, terms)?;
                            continue;
                        }
                        // `if mask { constant }`: one such choice, and nothing else.
                        (a, b) => {
                            let (v, rest, m) = if a { (f, t, self.g.not(mask)) } else { (t, f, mask) };
                            let fixed = matches!(self.g.at(v), Node::Const { .. } | Node::Splat { .. });
                            if !(a || b) || !fixed || kind.is_some() || self.g.at(rest) != (Node::Acc { elem, phi }) {
                                return None;
                            }
                            *kind = Some(RedKind::Any(v));
                            terms.push((m, false));
                            return Some(());
                        }
                    }
                }
                _ => self.link(at)?,
            };
            if kind.is_some_and(|x| x != k) {
                return None;
            }
            *kind = Some(k);
            terms.push(t);
            at = next;
        }
    }

    /// `n = next op term`: the operation, the term, `next`.
    fn link(&mut self, n: Id) -> Option<(RedKind, (Id, bool), Id)> {
        use VecBinOp as B;
        let Node::Bin { elem, op, a, b } = self.g.at(n) else { return None };
        let (a_acc, b_acc) = (self.g.has_acc(a), self.g.has_acc(b));
        let (next, term) = match (a_acc, b_acc) {
            (true, false) => (a, b),
            (false, true) => (b, a),
            _ => return None,
        };
        Some(match op {
            B::Add | B::Mul | B::And | B::Or | B::Xor | B::MinS | B::MaxS | B::MinU | B::MaxU => {
                (RedKind::Int(op), (term, false), next)
            }
            B::Sub if a_acc => (RedKind::Int(B::Add), (term, true), next),
            B::FAdd => (RedKind::Ordered(FltBinOp::FAdd), (term, false), next),
            B::FMul => (RedKind::Ordered(FltBinOp::FMul), (term, false), next),
            // `x - y` is `x + (-y)`, exactly.
            B::FSub if a_acc => {
                let t = self.g.un(elem, VecUnOp::Neg, term);
                (RedKind::Ordered(FltBinOp::FAdd), (t, false), next)
            }
            _ => return None,
        })
    }

    /// `mask ? t : f` (or nested `Select` / `else if` / multi-branch reduction trees up to depth 8) where every leaf
    /// arm goes on from a common value: returns that value, pushing the masked (or single collapsed `Select`) terms.
    fn choice(
        &mut self,
        elem: VecElem,
        mask: Id,
        t: Id,
        f: Id,
        kind: &mut Option<RedKind>,
        terms: &mut Vec<(Id, bool)>,
    ) -> Option<Id> {
        enum ChoiceArm {
            Split(Id, Box<ChoiceArm>, Box<ChoiceArm>),
            Leaf(Vec<(Id, Option<(Id, bool)>)>),
        }
        fn collect(
            s: &mut Build<'_>,
            n: Id,
            k: &mut Option<RedKind>,
            depth: u8,
            leaves: &mut usize,
        ) -> Option<ChoiceArm> {
            if depth > 0
                && *leaves < 16
                && let Node::Select { mask, t, f, .. } = s.g.at(n)
                && !s.g.has_acc(mask)
                && s.g.has_acc(t)
                && s.g.has_acc(f)
            {
                let lt = collect(s, t, k, depth - 1, leaves)?;
                let lf = collect(s, f, k, depth - 1, leaves)?;
                return Some(ChoiceArm::Split(mask, Box::new(lt), Box::new(lf)));
            }
            *leaves += 1;
            if *leaves > 16 {
                return None;
            }
            let mut l = vec![(n, None)];
            let mut cur = n;
            while let Some((rk, term, next)) = s.link(cur) {
                if k.is_some_and(|x| x != rk) {
                    break;
                }
                *k = Some(rk);
                l.push((next, Some(term)));
                cur = next;
            }
            Some(ChoiceArm::Leaf(l))
        }
        fn first_leaf(a: &ChoiceArm) -> &[(Id, Option<(Id, bool)>)] {
            match a {
                ChoiceArm::Split(_, t, _) => first_leaf(t),
                ChoiceArm::Leaf(l) => l,
            }
        }
        fn all_have(a: &ChoiceArm, base: Id) -> bool {
            match a {
                ChoiceArm::Split(_, t, f) => all_have(t, base) && all_have(f, base),
                ChoiceArm::Leaf(l) => l.iter().any(|x| x.0 == base),
            }
        }
        fn single_neg(a: &ChoiceArm, base: Id, neg: &mut Option<bool>) -> bool {
            match a {
                ChoiceArm::Split(_, t, f) => single_neg(t, base, neg) && single_neg(f, base, neg),
                ChoiceArm::Leaf(l) => {
                    let pos = l.iter().position(|x| x.0 == base).expect("base present");
                    if pos == 0 {
                        true
                    } else if pos == 1 {
                        let n = l[1].1.expect("step").1;
                        if neg.is_some_and(|prev| prev != n) {
                            return false;
                        }
                        *neg = Some(n);
                        true
                    } else {
                        false
                    }
                }
            }
        }
        fn fold_single(a: &ChoiceArm, base: Id, id: Id, elem: VecElem, g: &mut Graph) -> Id {
            match a {
                ChoiceArm::Split(m, t, f) => {
                    let tv = fold_single(t, base, id, elem, g);
                    let fv = fold_single(f, base, id, elem, g);
                    g.select(elem, *m, tv, fv)
                }
                ChoiceArm::Leaf(l) => {
                    if l[0].0 == base {
                        id
                    } else {
                        l[1].1.expect("step").0
                    }
                }
            }
        }
        fn emit_masked(
            a: &ChoiceArm,
            cur_mask: Id,
            base: Id,
            id: Id,
            elem: VecElem,
            g: &mut Graph,
            terms: &mut Vec<(Id, bool)>,
        ) {
            match a {
                ChoiceArm::Split(m, t, f) => {
                    let tm = g.and(cur_mask, *m);
                    let nm = g.not(*m);
                    let fm = g.and(cur_mask, nm);
                    emit_masked(t, tm, base, id, elem, g, terms);
                    emit_masked(f, fm, base, id, elem, g, terms);
                }
                ChoiceArm::Leaf(l) => {
                    let pos = l.iter().position(|x| x.0 == base).expect("base present");
                    for &(_, t) in &l[1..=pos] {
                        let (t, neg) = t.expect("a term on every step");
                        let t = g.select(elem, cur_mask, t, id);
                        terms.push((t, neg));
                    }
                }
            }
        }

        // Try shallow (depth 0) first so sequential `if c1 { acc += x }; if c2 { acc += y }` shares `s1` directly;
        // if that has no common ancestor, recurse up to depth 7 to flatten `else if` / nested `if` trees!
        let mut found = None;
        for max_depth in [0u8, 7] {
            let mut k = *kind;
            let mut leaves = 0;
            if let (Some(lt), Some(lf)) =
                (collect(self, t, &mut k, max_depth, &mut leaves), collect(self, f, &mut k, max_depth, &mut leaves))
            {
                let tree = ChoiceArm::Split(mask, Box::new(lt), Box::new(lf));
                if let Some(base) = first_leaf(&tree).iter().find(|p| all_have(&tree, p.0)).map(|p| p.0)
                    && let Some(rk) = k
                    && let Some(id) = self.identity(elem, rk)
                {
                    found = Some((tree, base, rk, id));
                    break;
                }
            }
        }
        let (tree, base, rk, id) = found?;
        *kind = Some(rk);

        let mut neg = None;
        if single_neg(&tree, base, &mut neg)
            && let Some(neg) = neg
        {
            let term = fold_single(&tree, base, id, elem, &mut self.g);
            terms.push((term, neg));
        } else {
            let yes = self.g.mask_const(true);
            emit_masked(&tree, yes, base, id, elem, &mut self.g, terms);
        }
        Some(base)
    }

    /// The value that changes nothing.
    fn identity(&mut self, elem: VecElem, kind: RedKind) -> Option<Id> {
        let v = match kind {
            RedKind::Int(op) => identity(elem, op),
            // x + -0.0 = x for every x, -0.0 included.
            RedKind::Ordered(FltBinOp::FAdd) => 1 << (elem.bits() - 1),
            RedKind::Ordered(_) => return None,
            _ => return None,
        };
        Some(self.g.konst(elem, v))
    }

    // ── Values used after the loop ──

    /// How to compute every value of the loop that is used after leaving through the latch to `exit`. `None` if one
    /// needs the scalar loop's last iteration, or could also come from another exit.
    fn live_outs(&mut self, reds: &[Red], exit: BlockId) -> Option<Vec<(Val, LiveOut)>> {
        let lp = &self.forest.loops[self.l];
        let reach = |from: Vec<BlockId>| {
            let mut seen = vec![false; self.f.blocks.len()];
            let mut wl = from;
            while let Some(b) = wl.pop() {
                if seen[b.index()] || self.forest.contains(self.l, b) {
                    continue;
                }
                seen[b.index()] = true;
                self.f.blocks[b.index()].for_each_succ(|s| wl.push(s));
            }
            seen
        };
        let here = reach(vec![exit]);
        let others = reach(lp.exits.iter().map(|e| e.1).filter(|&b| b != exit).collect());
        let mut used: Vec<Val> = Vec::new();
        let mut clash = false;
        for (bi, b) in self.f.blocks.iter().enumerate() {
            let id = BlockId(bi as u32);
            if self.forest.contains(self.l, id) {
                continue;
            }
            let mut see = |v: Val, at: BlockId| {
                if self.se.outside(v) || self.defs.block(v) == BlockId::INVALID {
                    return;
                }
                let inside = self.forest.contains(self.l, at);
                if !inside && here[at.index()] && others[at.index()] {
                    clash = true;
                }
                // From another exit only: the vector loop never goes there.
                if (inside && id == exit || !inside && here[at.index()]) && !used.contains(&v) {
                    used.push(v);
                }
            };
            for p in &b.phis {
                p.args.iter().for_each(|&(from, v)| see(v, from));
            }
            b.insts.iter().for_each(|i| i.for_each_use(|v| see(v, id)));
            b.term.for_each_use(|v| see(v, id));
        }
        if clash {
            return None;
        }
        used.into_iter()
            .map(|v| {
                if let Some(r) = reds.iter().position(|r| r.out == Some(v)) {
                    return Some((v, LiveOut::Red(r)));
                }
                Some((v, LiveOut::Iv(self.se.rec(v)?)))
            })
            .collect()
    }
}

/// The value `x` for which `x op y = y`.
pub fn identity(elem: VecElem, op: VecBinOp) -> u64 {
    let ones = u64::MAX >> (64 - elem.bits());
    match op {
        VecBinOp::Mul => 1,
        VecBinOp::And | VecBinOp::MinU => ones,
        VecBinOp::MinS => ones >> 1,
        VecBinOp::MaxS => ones ^ (ones >> 1),
        _ => 0,
    }
}

impl Plan {
    /// Calls `see` for every node the vector loop computes.
    pub fn for_each_root(&self, mut see: impl FnMut(Id)) {
        for a in self.accesses.iter().filter(|a| a.used) {
            see(a.mask);
            // (Of a bundle, either the row or the elements.)
            let bundle = a.bundle.map(|b| &self.bundles[b as usize]);
            if let Some(v) = bundle.and_then(|b| b.row).or(a.value) {
                see(v);
            }
        }
        for r in &self.reds {
            r.terms.iter().for_each(|t| see(t.0));
        }
        if let Some(s) = &self.search {
            see(s.stop);
        }
    }

    /// A search may only read where the loop itself reads, or next to it: all it needs has to be one element after the
    /// other, read by every iteration before it can leave. Up to 4 distinct arrays (`memcmp`/`slice::eq`) or a single
    /// 16B/32B fixed-stride struct bundle (`Rec16`/`Rec32` equality scan) are allowed.
    fn one_load(&mut self) -> Result<(), Why> {
        let Some(s) = &mut self.search else { return Ok(()) };
        if self.accesses.iter().any(|a| a.store) {
            return Err("a search that also writes");
        }
        let mut loads: Vec<usize> = Vec::new();
        let mut bundle_id: Option<u32> = None;
        let mut bundle_only = true;
        for (i, a) in self.accesses.iter().enumerate() {
            if !a.used || a.stride == Stride::Same {
                continue;
            }
            if let Some(bid) = a.bundle {
                if bundle_id.is_some_and(|prev| prev != bid) {
                    bundle_only = false;
                }
                bundle_id = Some(bid);
            } else {
                bundle_only = false;
            }
            if a.bundle.is_none()
                && (!a.certain || a.stride != Stride::Next(false) || self.graph.at(a.mask) != Node::True)
            {
                return Err("a search in something else than an array");
            }
            let key = (a.group, a.off, a.elem.bits());
            if !loads.iter().any(|&j| {
                let l = &self.accesses[j];
                (l.group, l.off, l.elem.bits()) == key
            }) {
                loads.push(i);
            }
        }
        if loads.is_empty() {
            return Err("a search in something else than an array");
        }
        if bundle_only && let Some(bid) = bundle_id {
            let b = &self.bundles[bid as usize];
            let rec_bytes = b.n as i64 * (b.elem.bits() as i64 / 8);
            let ok_shape = matches!((b.n, b.elem), (2, VecElem::I64) | (4, VecElem::I64) | (4, VecElem::I32));
            let has_base_uncond = loads.iter().any(|&i| {
                let a = &self.accesses[i];
                a.certain && self.graph.at(a.mask) == Node::True && a.off == b.off
            });
            if !ok_shape
                || b.store
                || self.groups[b.group as usize].step != rec_bytes
                || !has_base_uncond
                || (s.limit.count.block != self.header && s.limit.count.stay != self.header)
            {
                return Err("a search in something else than an array");
            }
            s.loads = loads;
            return Ok(());
        }
        if bundle_id.is_some() {
            return Err("a search in something else than an array");
        }
        if loads.len() > 4 {
            return Err("a search in several places");
        }
        if loads.len() >= 2 && s.limit.count.block != self.header && s.limit.count.stay != self.header {
            return Err("a search without a limit to change");
        }
        if self.accesses.iter().any(|a| a.used && a.stride == Stride::Same && self.graph.at(a.mask) != Node::True) {
            return Err("a search that may not read what it compares with");
        }
        s.loads = loads;
        Ok(())
    }

    /// Whether every iteration that stores or does not store `a` stores to the same bytes in any case.
    pub fn stored_anyway(&self, a: &Access) -> bool {
        self.accesses.iter().any(|b| {
            (b.store && self.graph.at(b.mask) == Node::True)
                && (b.group, b.off, b.elem.bits()) == (a.group, a.off, a.elem.bits())
        })
    }

    /// The nodes that the vector loop needs.
    pub fn needed(&self) -> Vec<bool> {
        let mut seen = vec![false; self.graph.nodes.len()];
        self.for_each_root(|n| seen[n as usize] = true);
        // Children come before parents.
        for n in (0..seen.len()).rev() {
            if seen[n] {
                Graph::operands(self.graph.nodes[n], |o| seen[o as usize] = true);
            }
        }
        seen
    }

    /// Finds the loads that something needs, and checks that no accumulator is needed as a value.
    fn mark_used(&mut self) -> Result<(), Why> {
        let mut seen = vec![false; self.graph.nodes.len()];
        loop {
            let mut wl = Vec::new();
            self.for_each_root(|n| wl.push(n));
            let mut more = false;
            while let Some(n) = wl.pop() {
                if std::mem::replace(&mut seen[n as usize], true) {
                    continue;
                }
                if self.graph.has_acc(n) {
                    return Err("a value that depends on the iteration before");
                }
                if let Node::Load { acc, .. } = self.graph.at(n) {
                    more |= !std::mem::replace(&mut self.accesses[acc as usize].used, true);
                }
                Graph::operands(self.graph.at(n), |o| wl.push(o));
            }
            // A load's own mask is a root too.
            if !more {
                return Ok(());
            }
        }
    }
}
