//! Writes a tree's vector instructions in the place of its scalar ones.

use concorde_cpu::FxMap;

use super::segment::{Segment, View};
use super::tree::{Arg, Kind, NONE, Node, OrdArg, OrdOp, Order, Shape, Tree, steps};
use crate::ir::{BlockId, ICmpOp, Inst, IntBinOp, SsaFn, Ty, Val, VecBinOp, VecElem, VecRedOp, VecUnOp};
use crate::scev::Defs;
use crate::vectorize::target::{VecOp, supports};

/// What [`plan`] found out, without the borrow of the function.
pub struct Plan {
    nodes: Vec<Node>,
    owner: Vec<u32>,
    ord_steps: Vec<(OrdArg, OrdArg)>,
    /// Lanes that are also needed as scalars.
    wanted: Vec<(usize, usize)>,
    /// Optional unique-predecessor successor block into which each `wanted` `VecExtract` can be sunk out of a loop.
    sink_to: Vec<Option<BlockId>>,
    consts: Vec<Option<(u64, u64)>>,
    /// Splats of values from outside the loop.
    outside: Vec<bool>,
    /// The target's direct vector op capabilities.
    has_const: bool,
    has_low: bool,
    has_reduce_add: bool,
    has_reduce_mm: bool,
    has_ext: bool,
    has_tbl: bool,
    has_rev: bool,
    has_unzip: bool,
    has_zip: bool,
    has_mul_i8: bool,
    has_cmgtu_i64: bool,
    has_fcmge: bool,
    has_ext_lo_s: bool,
}

pub fn plan(t: Tree) -> Plan {
    let consts = t.nodes.iter().map(|n| (n.kind == Kind::Const).then(|| t.bits(n))).collect();
    let outside = |n: &Node| match n.kind {
        Kind::Splat(v) => t.before_loop(v),
        Kind::Gather => t.gather_before_loop(&n.lanes),
        _ => false,
    };
    let outside = t.nodes.iter().map(outside).collect();
    let has_const = supports(t.target, VecOp::Const, VecElem::I8);
    let has_low = supports(t.target, VecOp::Low, VecElem::F64);
    let has_reduce_add = supports(t.target, VecOp::ReduceAdd, VecElem::I32);
    let has_reduce_mm = supports(t.target, VecOp::Reduce(VecRedOp::MinS), VecElem::I32);
    let has_ext = supports(t.target, VecOp::Ext, VecElem::I8);
    let has_tbl = supports(t.target, VecOp::Tbl, VecElem::I8);
    let has_rev = supports(t.target, VecOp::Un(VecUnOp::Reverse), VecElem::I8);
    let has_unzip = supports(t.target, VecOp::Bin(VecBinOp::UnzipEven), VecElem::I32);
    let has_zip = supports(t.target, VecOp::Bin(VecBinOp::ZipLo), VecElem::I32)
        && supports(t.target, VecOp::Bin(VecBinOp::ZipHi), VecElem::I32);
    let has_mul_i8 = supports(t.target, VecOp::Bin(VecBinOp::Mul), VecElem::I8);
    let has_cmgtu_i64 = supports(t.target, VecOp::Bin(VecBinOp::CmGtU), VecElem::I64);
    let has_fcmge = supports(t.target, VecOp::Bin(VecBinOp::CmGeS), VecElem::F32);
    let has_ext_lo_s = supports(t.target, VecOp::Un(VecUnOp::ExtLoS), VecElem::I8);
    let wanted = t.wanted();
    let sink_to = wanted
        .iter()
        .map(|&(n, k)| match t.nodes[n].lanes[k] {
            Arg::Val(v) => t.sink_extract_target(v),
            Arg::Imm(_) => None,
        })
        .collect();
    Plan {
        wanted,
        sink_to,
        consts,
        outside,
        has_const,
        has_low,
        has_reduce_add,
        has_reduce_mm,
        has_ext,
        has_tbl,
        has_rev,
        has_unzip,
        has_zip,
        has_mul_i8,
        has_cmgtu_i64,
        has_fcmge,
        has_ext_lo_s,
        nodes: t.nodes,
        owner: t.owner,
        ord_steps: t.ord_steps,
    }
}

struct Writer<'a> {
    f: &'a mut SsaFn,
    defs: &'a Defs,
    seg: &'a Segment,
    p: &'a Plan,
    /// Instructions of the segment that are done, and nodes with their values.
    done: Vec<bool>,
    vals: Vec<Option<Val>>,
    out: Vec<Inst>,
    /// In front of the loop.
    early: Vec<Inst>,
    has_early: bool,
    /// `VecExtract` instructions sunk out of the loop into unique-predecessor exit blocks.
    sunk: FxMap<BlockId, Vec<Inst>>,
    /// `base + (idx << scale)`
    addrs: FxMap<(Val, Val, u8), Val>,
    /// Shared `VecLoad`s and `Unzip`s across sibling `Shape::LoadStride` bundles in the same tree.
    vloads: FxMap<(Val, i32), Val>,
    unzips: FxMap<(VecElem, bool, Val, Val), Val>,
}

/// Replaces the tree's scalar instructions. Constants go to the end of `pre`, if there is a block before the loop.
/// Returns `(succ_bb, count)` for every unique-predecessor successor block that received sunk `VecExtract`s.
pub fn write(
    f: &mut SsaFn,
    w: (&Defs, &[Vec<BlockId>]),
    seg: &Segment,
    p: &Plan,
    pre: Option<BlockId>,
) -> Vec<(BlockId, usize)> {
    debug_assert!(View { f, defs: w.0, preds: w.1 }.f.blocks.len() > seg.block);
    let mut g = Writer {
        f,
        defs: w.0,
        seg,
        p,
        done: vec![false; seg.len()],
        vals: vec![None; p.nodes.len()],
        out: Vec::with_capacity(seg.len()),
        early: Vec::new(),
        has_early: pre.is_some(),
        sunk: FxMap::default(),
        addrs: FxMap::default(),
        vloads: FxMap::default(),
        unzips: FxMap::default(),
    };
    for i in 0..seg.len() as u32 {
        match p.owner[i as usize] {
            NONE => g.scalar(i),
            // The lane that comes last says where a vector operation goes, unless somebody needs it earlier.
            n if *p.nodes[n as usize].members.iter().max().expect("lanes") == i => {
                g.node(n as usize);
            }
            _ => {}
        }
    }
    let (out, early, sunk) = (g.out, g.early, g.sunk);
    f.blocks[seg.block].insts.splice(seg.start..seg.end, out);
    if let Some(b) = pre {
        debug_assert!(
            !matches!(f.blocks[b.index()].insts.last(), Some(Inst::Call(ci)) if ci.lpad.is_some()),
            "before_loops must not select a preheader ending in an unwinding call"
        );
        f.blocks[b.index()].insts.extend(early);
    }
    let mut sunk_blocks: Vec<(BlockId, usize)> = Vec::with_capacity(sunk.len());
    for (bb, exts) in sunk {
        let cnt = exts.len();
        f.blocks[bb.index()].insts.splice(0..0, exts);
        sunk_blocks.push((bb, cnt));
    }
    sunk_blocks
}

impl Writer<'_> {
    fn inst(&self, at: u32) -> Inst {
        self.f.blocks[self.seg.block].insts[self.seg.start + at as usize].clone()
    }

    fn push(&mut self, ty: Ty, make: impl FnOnce(Val) -> Inst) -> Val {
        let dst = self.f.new_val(ty);
        self.out.push(make(dst));
        dst
    }

    fn vec(&mut self, make: impl FnOnce(Val) -> Inst) -> Val {
        self.push(Ty::V128, make)
    }

    fn un(&mut self, elem: VecElem, op: VecUnOp, src: Val) -> Val {
        self.vec(|dst| Inst::VecUn { dst, elem, op, src })
    }

    fn bin(&mut self, elem: VecElem, op: VecBinOp, lhs: Val, rhs: Val) -> Val {
        if elem == VecElem::I8 && op == VecBinOp::Mul && !self.p.has_mul_i8 {
            let lo = self.vec(|dst| Inst::VecBin { dst, elem: VecElem::I16, op: VecBinOp::Mul, lhs, rhs });
            let a_hi = self.un(VecElem::I16, VecUnOp::UShrImm(8), lhs);
            let b_hi = self.un(VecElem::I16, VecUnOp::UShrImm(8), rhs);
            let hi = self.vec(|dst| Inst::VecBin { dst, elem: VecElem::I16, op: VecBinOp::Mul, lhs: a_hi, rhs: b_hi });
            let hi = self.un(VecElem::I16, VecUnOp::ShlImm(8), hi);
            let m = self.konst(VecElem::I16, 0x00FF_00FF_00FF_00FF, 0x00FF_00FF_00FF_00FF);
            let lo = self.vec(|dst| Inst::VecBin { dst, elem: VecElem::I16, op: VecBinOp::And, lhs: lo, rhs: m });
            return self.vec(|dst| Inst::VecBin { dst, elem: VecElem::I16, op: VecBinOp::Or, lhs: lo, rhs: hi });
        }
        self.vec(|dst| Inst::VecBin { dst, elem, op, lhs, rhs })
    }

    fn unzip(&mut self, elem: VecElem, odd: bool, lhs: Val, rhs: Val) -> Val {
        if let Some(&v) = self.unzips.get(&(elem, odd, lhs, rhs)) {
            return v;
        }
        let v = if self.p.has_unzip {
            let op = if odd { VecBinOp::UnzipOdd } else { VecBinOp::UnzipEven };
            self.bin(elem, op, lhs, rhs)
        } else {
            let sz = (elem.bits() / 8) as usize;
            let o = usize::from(odd);
            let make = |second: bool| {
                let mut b = [0xFFu8; 16];
                let range = if second { 8..16 } else { 0..8 };
                for i in range {
                    let k = i - if second { 8 } else { 0 };
                    b[i] = ((2 * (k / sz) + o) * sz + (k % sz)) as u8;
                }
                let lo = u64::from_le_bytes(b[..8].try_into().unwrap());
                let hi = u64::from_le_bytes(b[8..].try_into().unwrap());
                (lo, hi)
            };
            let (la, ha) = make(false);
            let (lb, hb) = make(true);
            let idx_a = self.konst(VecElem::I8, la, ha);
            let idx_b = self.konst(VecElem::I8, lb, hb);
            let a = self.vec(|dst| Inst::VecTbl { dst, table: lhs, idx: idx_a });
            let b = self.vec(|dst| Inst::VecTbl { dst, table: rhs, idx: idx_b });
            self.bin(VecElem::I8, VecBinOp::Or, a, b)
        };
        self.unzips.insert((elem, odd, lhs, rhs), v);
        v
    }

    fn zip(&mut self, elem: VecElem, hi: bool, lhs: Val, rhs: Val) -> Val {
        if self.p.has_zip {
            let op = if hi { VecBinOp::ZipHi } else { VecBinOp::ZipLo };
            return self.bin(elem, op, lhs, rhs);
        }
        let sz = (elem.bits() / 8) as usize;
        let half = 8 / sz;
        let base = if hi { half } else { 0 };
        let make = |right: bool| {
            let mut b = [0xFFu8; 16];
            for k in 0..half {
                let dst_lane = 2 * k + usize::from(right);
                let src_lane = base + k;
                for j in 0..sz {
                    b[dst_lane * sz + j] = (src_lane * sz + j) as u8;
                }
            }
            let lo = u64::from_le_bytes(b[..8].try_into().unwrap());
            let hi = u64::from_le_bytes(b[8..].try_into().unwrap());
            (lo, hi)
        };
        let (la, ha) = make(false);
        let (lb, hb) = make(true);
        let idx_a = self.konst(VecElem::I8, la, ha);
        let idx_b = self.konst(VecElem::I8, lb, hb);
        let a = self.vec(|dst| Inst::VecTbl { dst, table: lhs, idx: idx_a });
        let b = self.vec(|dst| Inst::VecTbl { dst, table: rhs, idx: idx_b });
        self.bin(VecElem::I8, VecBinOp::Or, a, b)
    }

    fn vload_cached(&mut self, ptr: Val, off: i32) -> Val {
        if let Some(&v) = self.vloads.get(&(ptr, off)) {
            return v;
        }
        let v = self.vec(|dst| Inst::VecLoad { dst, ptr, off });
        self.vloads.insert((ptr, off), v);
        v
    }

    /// An instruction in front of the loop, if there is one.
    fn before(&mut self, ty: Ty, make: impl FnOnce(Val) -> Inst) -> Val {
        let dst = self.f.new_val(ty);
        if self.has_early { &mut self.early } else { &mut self.out }.push(make(dst));
        dst
    }

    /// Instruction `i` itself, after all it needs.
    fn scalar(&mut self, i: u32) {
        if std::mem::replace(&mut self.done[i as usize], true) {
            return;
        }
        self.needs(i);
        let inst = self.inst(i);
        if inst.may_write_mem() {
            self.vloads.clear();
        }
        self.out.push(inst);
    }

    /// Everything that must come before instruction `i`.
    fn needs(&mut self, i: u32) {
        for k in 0..self.seg.before(i).len() {
            self.ready(self.seg.before(i)[k]);
        }
    }

    fn ready(&mut self, i: u32) {
        match self.p.owner[i as usize] {
            NONE => self.scalar(i),
            n => {
                self.node(n as usize);
            }
        }
    }

    /// `v`, computed.
    fn val(&mut self, v: Val) -> Val {
        if let Some(i) = self.seg.find(self.defs, v) {
            self.ready(i);
        }
        v
    }

    fn arg(&mut self, a: Arg, elem: VecElem) -> Val {
        match a {
            Arg::Val(v) => self.val(v),
            Arg::Imm(val) => {
                let ty = elem.scalar_ty();
                self.push(ty, |dst| Inst::Const { dst, ty, val })
            }
        }
    }

    /// The vector of node `n`.
    fn node(&mut self, n: usize) -> Val {
        if let Some(v) = self.vals[n] {
            return v;
        }
        let p = self.p;
        let node = &p.nodes[n];
        let has_internal = matches!(
            node.kind,
            Kind::Bundle(
                Shape::Reduce(..)
                    | Shape::OrderedReduce(..)
                    | Shape::BoolCmpReduce { .. }
                    | Shape::VecPack
                    | Shape::Simd64Bin(..)
                    | Shape::Bin(
                        VecBinOp::MinS
                            | VecBinOp::MaxS
                            | VecBinOp::MinU
                            | VecBinOp::MaxU
                            | VecBinOp::FMin
                            | VecBinOp::FMax
                    )
                    | Shape::Un(VecUnOp::Abs)
            )
        );
        for &m in &node.members {
            for k in 0..self.seg.before(m).len() {
                let b = self.seg.before(m)[k];
                if !has_internal || self.p.owner[b as usize] != n as u32 {
                    self.ready(b);
                }
            }
        }
        let args: Vec<Val> = node.args.iter().map(|&a| self.node(a)).collect();
        // (Something that needed a lane may have come by here.)
        if let Some(v) = self.vals[n] {
            return v;
        }
        let e = node.elem;
        let v = match node.kind {
            Kind::Bundle(shape) => self.bundle(node, shape, &args),
            Kind::Const => {
                let (lo, hi) = p.consts[n].expect("a constant");
                self.konst(e, lo, hi)
            }
            Kind::Splat(src) if p.outside[n] => self.before(Ty::V128, |dst| Inst::VecSplat { dst, elem: e, src }),
            Kind::Splat(src) => {
                let src = self.val(src);
                self.vec(|dst| Inst::VecSplat { dst, elem: e, src })
            }
            Kind::Gather if p.outside[n] => {
                let mut v = Val::INVALID;
                for (k, &a) in node.lanes.iter().enumerate() {
                    let val = match a {
                        Arg::Val(x) => x,
                        Arg::Imm(c) => {
                            let ty = e.scalar_ty();
                            self.before(ty, |dst| Inst::Const { dst, ty, val: c })
                        }
                    };
                    v = if k == 0 {
                        if self.p.has_low {
                            self.before(Ty::V128, |dst| Inst::VecLow { dst, elem: e, val })
                        } else {
                            self.before(Ty::V128, |dst| Inst::VecSplat { dst, elem: e, src: val })
                        }
                    } else {
                        self.before(Ty::V128, |dst| Inst::VecInsert { dst, elem: e, vec: v, lane: k as u8, val })
                    };
                }
                v
            }
            Kind::Gather => {
                // Fast path: 1-lane-off `VecExtract` patch (e.g. `Vec3A` `[v[0], v[1], v[2], v[2]]` -> 1 `VecInsert`)!
                if node.lanes.len() >= 2 && node.lanes.len() * e.bits() as usize == 128 {
                    let mut base: Option<Val> = None;
                    let mut diff: Option<usize> = None;
                    let mut ok = true;
                    for (k, &a) in node.lanes.iter().enumerate() {
                        let is_match = matches!(a, Arg::Val(x) if matches!(
                            self.defs.inst(self.f, x),
                            Some(&Inst::VecExtract { elem: e2, vec, lane, .. })
                                if e2.bits() == e.bits() && lane as usize == k && base.is_none_or(|b| b == vec)
                        ));
                        if is_match {
                            if let Arg::Val(x) = a
                                && let Some(&Inst::VecExtract { vec, .. }) = self.defs.inst(self.f, x)
                            {
                                base = Some(vec);
                            }
                        } else if diff.is_none() {
                            diff = Some(k);
                        } else {
                            ok = false;
                            break;
                        }
                    }
                    if ok && let (Some(bv), Some(dk)) = (base, diff) {
                        let bval = self.val(bv);
                        let dval = self.arg(node.lanes[dk], e);
                        let v = self.insert(e, bval, dk as u8, dval);
                        self.vals[n] = Some(v);
                        return v;
                    }
                }
                let mut v = Val::INVALID;
                for (k, &a) in node.lanes.iter().enumerate() {
                    let val = self.arg(a, e);
                    v = if k == 0 { self.low(e, val) } else { self.insert(e, v, k as u8, val) };
                }
                v
            }
            Kind::Whole(v) => self.val(v),
            Kind::Perm(perm) => {
                let v = args[0];
                match Order::of(&perm[..node.lanes.len()], e) {
                    Order::Turn(amt) if self.p.has_ext => self.vec(|dst| Inst::VecExt { dst, lo: v, hi: v, amt }),
                    Order::Reverse if self.p.has_rev => self.un(e, VecUnOp::Reverse, v),
                    _ => {
                        let (lo, hi) = Order::table(&perm[..node.lanes.len()], e);
                        let idx = self.konst(VecElem::I8, lo, hi);
                        self.vec(|dst| Inst::VecTbl { dst, table: v, idx })
                    }
                }
            }
        };
        self.vals[n] = Some(v);
        for (wi, &(_, k)) in p.wanted.iter().enumerate().filter(|(_, x)| x.0 == n) {
            let Arg::Val(dst) = node.lanes[k] else { continue };
            let ext = Inst::VecExtract { dst, dst_ty: self.f.val_ty(dst), elem: e, vec: v, lane: k as u8 };
            if let Some(succ) = p.sink_to[wi] {
                self.sunk.entry(succ).or_default().push(ext);
            } else {
                self.out.push(ext);
            }
        }
        v
    }

    fn insert(&mut self, elem: VecElem, vec: Val, lane: u8, val: Val) -> Val {
        self.vec(|dst| Inst::VecInsert { dst, elem, vec, lane, val })
    }

    /// A vector whose first lane is `val`. Nobody reads the others.
    fn low(&mut self, elem: VecElem, val: Val) -> Val {
        if self.p.has_low {
            self.vec(|dst| Inst::VecLow { dst, elem, val })
        } else {
            self.vec(|dst| Inst::VecSplat { dst, elem, src: val })
        }
    }

    /// Whether mask node `idx` produces an inverted mask (`Cmp(_, true)`, possibly wrapped in `MaskWiden`).
    fn is_inverted(&self, idx: usize) -> bool {
        match self.p.nodes[idx].kind {
            Kind::Bundle(Shape::Cmp(_, true)) => true,
            Kind::Bundle(Shape::MaskWiden(_)) => self.is_inverted(self.p.nodes[idx].args[0]),
            _ => false,
        }
    }

    fn resolve_mask(&mut self, arg_idx: usize, val: Val, e: VecElem) -> Val {
        if self.is_inverted(arg_idx) { self.un(e.to_int(), VecUnOp::Not, val) } else { val }
    }

    /// Integer lanes of `from` as wide as those of `to`.
    fn widen(&mut self, mut from: VecElem, to: VecElem, signed: bool, mut v: Val) -> Val {
        for _ in 0..steps(from, to) {
            v = self.un(from, if signed { VecUnOp::ExtLoS } else { VecUnOp::ExtLoU }, v);
            from = from.widen().expect("narrower");
        }
        v
    }

    fn bundle(&mut self, node: &Node, shape: Shape, a: &[Val]) -> Val {
        use VecBinOp as B;
        use VecUnOp as U;
        let e = node.elem;
        let bytes = node.members.len() as u32 * e.bits() / 8;
        match shape {
            Shape::Load => {
                let (ptr, off) = self.address(node.members[0]);
                match part(bytes) {
                    None => self.vec(|dst| Inst::VecLoad { dst, ptr, off }),
                    Some(p) => {
                        let ty = p.scalar_ty();
                        let v = self.push(ty, |dst| Inst::Load { dst, ty, ptr, off });
                        self.low(p, v)
                    }
                }
            }
            Shape::LoadStride(stride, field) => {
                let (ptr, off0) = self.address(node.members[0]);
                let base_off = off0 - field as i32 * (e.bits() as i32 / 8);
                let v0 = self.vload_cached(ptr, base_off);
                let v1 = self.vload_cached(ptr, base_off + 16);
                if stride == 2 {
                    self.unzip(e, field & 1 != 0, v0, v1)
                } else {
                    let v2 = self.vload_cached(ptr, base_off + 32);
                    let v3 = self.vload_cached(ptr, base_off + 48);
                    let odd0 = field & 1 != 0;
                    let t0 = self.unzip(e, odd0, v0, v1);
                    let t1 = self.unzip(e, odd0, v2, v3);
                    self.unzip(e, (field >> 1) & 1 != 0, t0, t1)
                }
            }
            Shape::Store => {
                let (ptr, off) = self.address(node.members[0]);
                match part(bytes) {
                    None => self.out.push(Inst::VecStore { ptr, off, val: a[0] }),
                    Some(p) => {
                        let ty = p.scalar_ty();
                        let val =
                            self.push(ty, |dst| Inst::VecExtract { dst, dst_ty: ty, elem: p, vec: a[0], lane: 0 });
                        self.out.push(Inst::Store { ty, ptr, off, val });
                    }
                }
                self.vloads.clear();
                a[0]
            }
            Shape::StoreWide2 => {
                let half = node.members.len() / 2;
                let (p0, o0) = self.address(node.members[0]);
                let (p1, o1) = self.address(node.members[half]);
                self.out.push(Inst::VecStore { ptr: p0, off: o0, val: a[0] });
                self.out.push(Inst::VecStore { ptr: p1, off: o1, val: a[1] });
                self.vloads.clear();
                a[0]
            }
            Shape::StoreInterleave2 => {
                let half = node.members.len() / 2;
                let lo = self.zip(e, false, a[0], a[1]);
                let hi = self.zip(e, true, a[0], a[1]);
                let (p0, o0) = self.address(node.members[0]);
                let (p1, o1) = self.address(node.members[half]);
                self.out.push(Inst::VecStore { ptr: p0, off: o0, val: lo });
                self.out.push(Inst::VecStore { ptr: p1, off: o1, val: hi });
                self.vloads.clear();
                lo
            }
            Shape::StoreInterleave4 => {
                let q = node.members.len() / 4;
                let xz_lo = self.zip(e, false, a[0], a[2]);
                let xz_hi = self.zip(e, true, a[0], a[2]);
                let yw_lo = self.zip(e, false, a[1], a[3]);
                let yw_hi = self.zip(e, true, a[1], a[3]);
                let v0 = self.zip(e, false, xz_lo, yw_lo);
                let v1 = self.zip(e, true, xz_lo, yw_lo);
                let v2 = self.zip(e, false, xz_hi, yw_hi);
                let v3 = self.zip(e, true, xz_hi, yw_hi);
                for (k, val) in [v0, v1, v2, v3].into_iter().enumerate() {
                    let (ptr, off) = self.address(node.members[k * q]);
                    self.out.push(Inst::VecStore { ptr, off, val });
                }
                self.vloads.clear();
                v0
            }
            Shape::Reduce(op, _) => {
                let dst = self.inst(node.members[0]).dst().expect("reduce root has dst");
                let ty = self.f.val_ty(dst);
                let vec = if a.len() == 2 { self.bin(e, op, a[0], a[1]) } else { a[0] };
                let red_mm = match op {
                    B::MinS => Some(VecRedOp::MinS),
                    B::MaxS => Some(VecRedOp::MaxS),
                    B::MinU => Some(VecRedOp::MinU),
                    B::MaxU => Some(VecRedOp::MaxU),
                    _ => None,
                };
                let can_vec_bin = !(op == B::Mul && e == VecElem::I64) && !(red_mm.is_some() && e == VecElem::I64);
                if op == B::Add && self.p.has_reduce_add {
                    self.out.push(Inst::VecReduceAdd { dst, dst_ty: ty, elem: e, vec });
                } else if let Some(rop) = red_mm
                    && self.p.has_reduce_mm
                    && e != VecElem::I64
                {
                    self.out.push(Inst::VecReduce { dst, elem: e, op: rop, vec });
                } else if (self.p.has_ext || self.p.has_tbl) && can_vec_bin {
                    let mut v = vec;
                    let mut shift = 8u8;
                    while shift >= e.bits() as u8 / 8 {
                        let w = if self.p.has_ext {
                            self.vec(|d| Inst::VecExt { dst: d, lo: v, hi: v, amt: shift })
                        } else {
                            let mut b = [0u8; 16];
                            for (i, slot) in b.iter_mut().enumerate() {
                                *slot = ((i + shift as usize) & 15) as u8;
                            }
                            let lo = u64::from_le_bytes(b[..8].try_into().unwrap());
                            let hi = u64::from_le_bytes(b[8..].try_into().unwrap());
                            let idx = self.konst(VecElem::I8, lo, hi);
                            self.vec(|d| Inst::VecTbl { dst: d, table: v, idx })
                        };
                        v = self.bin(e, op, v, w);
                        shift /= 2;
                    }
                    self.out.push(Inst::VecExtract { dst, dst_ty: ty, elem: e, vec: v, lane: 0 });
                } else if let Some(rop) = red_mm {
                    let cmp = match rop {
                        VecRedOp::MinS => ICmpOp::SLt,
                        VecRedOp::MaxS => ICmpOp::SGt,
                        VecRedOp::MinU => ICmpOp::ULt,
                        VecRedOp::MaxU => ICmpOp::UGt,
                    };
                    let lanes = e.lanes();
                    let mut cur = self.push(ty, |d| Inst::VecExtract { dst: d, dst_ty: ty, elem: e, vec, lane: 0 });
                    for lane in 1..lanes {
                        let rhs = self.push(ty, |d| Inst::VecExtract { dst: d, dst_ty: ty, elem: e, vec, lane });
                        let lhs = cur;
                        let cond = self.push(Ty::I8, |d| Inst::ICmp { dst: d, ty, op: cmp, lhs, rhs });
                        if lane + 1 == lanes {
                            self.out.push(Inst::Select { dst, ty, cond, tval: lhs, fval: rhs });
                        } else {
                            cur = self.push(ty, |d| Inst::Select { dst: d, ty, cond, tval: lhs, fval: rhs });
                        }
                    }
                } else {
                    let sop = match op {
                        B::Add => IntBinOp::Add,
                        B::Mul => IntBinOp::Mul,
                        B::And => IntBinOp::And,
                        B::Or => IntBinOp::Or,
                        _ => IntBinOp::Xor,
                    };
                    let lanes = e.lanes();
                    let mut cur = self.push(ty, |d| Inst::VecExtract { dst: d, dst_ty: ty, elem: e, vec, lane: 0 });
                    for lane in 1..lanes {
                        let rhs = self.push(ty, |d| Inst::VecExtract { dst: d, dst_ty: ty, elem: e, vec, lane });
                        let lhs = cur;
                        if lane + 1 == lanes {
                            self.out.push(Inst::IntBin { dst, ty, op: sop, lhs, rhs });
                        } else {
                            cur = self.push(ty, |d| Inst::IntBin { dst: d, ty, op: sop, lhs, rhs });
                        }
                    }
                }
                vec
            }
            Shape::OrderedReduce(op, _) => {
                let dst = self.inst(node.members[0]).dst().expect("ordered reduce root has dst");
                let ty = self.f.val_ty(dst);
                let mut ext: [[Option<Val>; 4]; 2] = [[None; 4]; 2];
                let mut get_ext = |g: &mut Self, vi: u8, lane: u8| -> Val {
                    if let Some(v) = ext[vi as usize][lane as usize] {
                        return v;
                    }
                    let vec = a[vi as usize];
                    let v = g.push(ty, |d| Inst::VecExtract { dst: d, dst_ty: ty, elem: e, vec, lane });
                    ext[vi as usize][lane as usize] = Some(v);
                    v
                };
                let mut step_vals: Vec<Val> = Vec::with_capacity(self.p.ord_steps.len());
                let last = self.p.ord_steps.len() - 1;
                for (idx, &(la, ra)) in self.p.ord_steps.iter().enumerate() {
                    let lhs = match la {
                        OrdArg::Lane(vi, l) => get_ext(self, vi, l),
                        OrdArg::Step(s) => step_vals[s as usize],
                    };
                    let rhs = match ra {
                        OrdArg::Lane(vi, l) => get_ext(self, vi, l),
                        OrdArg::Step(s) => step_vals[s as usize],
                    };
                    let out_v = match op {
                        OrdOp::Flt(fop) => {
                            if idx == last {
                                self.out.push(Inst::FltBin { dst, ty, op: fop, lhs, rhs });
                                dst
                            } else {
                                self.push(ty, |d| Inst::FltBin { dst: d, ty, op: fop, lhs, rhs })
                            }
                        }
                        OrdOp::FMinMax(cmp, swap) => {
                            let cond = self.push(Ty::I8, |d| Inst::FCmp { dst: d, ty, op: cmp, lhs, rhs });
                            let (tval, fval) = if swap { (rhs, lhs) } else { (lhs, rhs) };
                            if idx == last {
                                self.out.push(Inst::Select { dst, ty, cond, tval, fval });
                                dst
                            } else {
                                self.push(ty, |d| Inst::Select { dst: d, ty, cond, tval, fval })
                            }
                        }
                    };
                    step_vals.push(out_v);
                }
                a[0]
            }
            Shape::BoolCmpReduce { is_and, is_eq, .. } => {
                let dst = self.inst(node.members[0]).dst().expect("bool cmp reduce root has dst");
                let n_vecs = a.len() / 2;
                let xor_fast = !e.is_float() && (is_and == is_eq);
                let vec = if xor_fast {
                    let d0 = if self.p.consts[node.args[1]] == Some((0, 0)) {
                        a[0]
                    } else if self.p.consts[node.args[0]] == Some((0, 0)) {
                        a[1]
                    } else {
                        self.bin(e, B::Xor, a[0], a[1])
                    };
                    if n_vecs == 2 {
                        let d1 = if self.p.consts[node.args[3]] == Some((0, 0)) {
                            a[2]
                        } else if self.p.consts[node.args[2]] == Some((0, 0)) {
                            a[3]
                        } else {
                            self.bin(e, B::Xor, a[2], a[3])
                        };
                        self.bin(VecElem::I8, B::Or, d0, d1)
                    } else {
                        d0
                    }
                } else {
                    let m0 = self.bin(e, B::CmEq, a[0], a[1]);
                    let m = if n_vecs == 2 {
                        let m1 = self.bin(e, B::CmEq, a[2], a[3]);
                        let comb = if e.is_float() && (is_and == is_eq) { B::And } else { B::Or };
                        self.bin(VecElem::I8, comb, m0, m1)
                    } else {
                        m0
                    };
                    if e.is_float() && (is_and == is_eq) { self.un(VecElem::I8, U::Not, m) } else { m }
                };
                let any = self.push(Ty::I64, |d| Inst::VecAnyTrue { dst: d, vec });
                // `is_and == true`: true iff `any == 0` (no mismatch / no equal lane); `is_and == false`: true iff `any != 0`.
                let cmp_op = if is_and { ICmpOp::Eq } else { ICmpOp::Ne };
                self.out.push(Inst::ICmpImm { dst, ty: Ty::I64, op: cmp_op, lhs: any, imm: 0 });
                a[0]
            }
            Shape::TupleOut => a[0],
            Shape::VecPack => {
                let dst = self.inst(node.members[0]).dst().expect("VecPack root has dst");
                self.out.push(Inst::Copy { dst, ty: Ty::V128, src: a[0] });
                a[0]
            }
            Shape::Simd64Bin(sub_elem, sub_op, inv) => {
                let v = self.bin(sub_elem, sub_op, a[0], a[1]);
                if inv { self.un(sub_elem, VecUnOp::Not, v) } else { v }
            }
            Shape::Bin(op) => self.bin(e, op, a[0], a[1]),
            Shape::Un(op) => self.un(e, op, a[0]),
            Shape::RotImm(r) => {
                let bits = e.bits() as u8;
                if r % 8 == 0 && self.p.has_tbl {
                    let sz = (bits / 8) as usize;
                    let shift = (r / 8) as usize;
                    let mut b = [0u8; 16];
                    for lane in 0..(16 / sz) {
                        let base = lane * sz;
                        for j in 0..sz {
                            b[base + j] = (base + (j + shift) % sz) as u8;
                        }
                    }
                    let lo = u64::from_le_bytes(b[..8].try_into().unwrap());
                    let hi = u64::from_le_bytes(b[8..].try_into().unwrap());
                    let idx = self.konst(VecElem::I8, lo, hi);
                    self.vec(|dst| Inst::VecTbl { dst, table: a[0], idx })
                } else {
                    let hi = self.un(e, U::UShrImm(r), a[0]);
                    let lo = self.un(e, U::ShlImm(bits - r), a[0]);
                    self.bin(e, B::Or, hi, lo)
                }
            }
            Shape::AddSub(m) if e.is_float() => {
                // Subtracting is adding the number with the other sign.
                let sign = self.lanes(node, |k| (m >> k & 1) as u64 * (1 << (e.bits() - 1)));
                let b = self.bin(e.to_int(), B::Xor, a[1], sign);
                self.bin(e, B::FAdd, a[0], b)
            }
            Shape::AddSub(m) => {
                let ones = self.lanes(node, |k| if m >> k & 1 != 0 { e.scalar_ty().mask_u64() } else { 0 });
                let b = self.bin(e, B::Xor, a[1], ones);
                let b = self.bin(e, B::Sub, b, ones);
                self.bin(e, B::Add, a[0], b)
            }
            Shape::MulAdd(sub) => {
                let m = self.bin(e, B::Mul, a[0], a[1]);
                self.bin(e, if sub { B::Sub } else { B::Add }, a[2], m)
            }
            Shape::Cmp(op, _) => {
                if op == B::CmGtU && e == VecElem::I64 && !self.p.has_cmgtu_i64 {
                    let sign = self.konst(VecElem::I64, 1u64 << 63, 1u64 << 63);
                    let lhs = self.bin(VecElem::I64, B::Xor, a[0], sign);
                    let rhs = self.bin(VecElem::I64, B::Xor, a[1], sign);
                    self.bin(VecElem::I64, B::CmGtS, lhs, rhs)
                } else if op == B::CmGeS && e.is_float() && !self.p.has_fcmge {
                    let gt = self.bin(e, B::CmGtS, a[0], a[1]);
                    let eq = self.bin(e, B::CmEq, a[0], a[1]);
                    self.bin(e.to_int(), B::Or, gt, eq)
                } else {
                    self.bin(e, op, a[0], a[1])
                }
            }
            Shape::MaskBin(op) => {
                let lhs = self.resolve_mask(node.args[0], a[0], e);
                let rhs = self.resolve_mask(node.args[1], a[1], e);
                self.bin(e.to_int(), op, lhs, rhs)
            }
            Shape::MaskNot => {
                if self.is_inverted(node.args[0]) {
                    a[0]
                } else {
                    self.un(e.to_int(), U::Not, a[0])
                }
            }
            Shape::MaskNonZero => {
                if let Kind::Splat(cond) = self.p.nodes[node.args[0]].kind {
                    let zero = self.push(Ty::I32, |d| Inst::Const { dst: d, ty: Ty::I32, val: 0 });
                    let all1 = self.push(Ty::I32, |d| Inst::Const { dst: d, ty: Ty::I32, val: u32::MAX as u64 });
                    let m32 =
                        self.push(Ty::I32, |d| Inst::Select { dst: d, ty: Ty::I32, cond, tval: all1, fval: zero });
                    self.vec(|dst| Inst::VecSplat { dst, elem: VecElem::I32, src: m32 })
                } else {
                    let zero = self.konst(VecElem::I8, 0, 0);
                    let eq = self.bin(VecElem::I8, B::CmEq, a[0], zero);
                    self.un(VecElem::I8, U::Not, eq)
                }
            }
            Shape::MaskWiden(from) => {
                if self.p.has_ext_lo_s {
                    self.widen(from, e.to_int(), true, a[0])
                } else {
                    let src_sz = (from.bits() / 8) as usize;
                    let dst_sz = (e.bits() / 8) as usize;
                    let mut b = [0u8; 16];
                    for (i, slot) in b.iter_mut().enumerate() {
                        *slot = ((i / dst_sz) * src_sz) as u8;
                    }
                    let lo = u64::from_le_bytes(b[..8].try_into().unwrap());
                    let hi = u64::from_le_bytes(b[8..].try_into().unwrap());
                    let idx = self.konst(VecElem::I8, lo, hi);
                    self.vec(|dst| Inst::VecTbl { dst, table: a[0], idx })
                }
            }
            Shape::Select => {
                let not = self.is_inverted(node.args[0]);
                let (t, f) = if not { (a[2], a[1]) } else { (a[1], a[2]) };
                let f_arg = if not { node.args[1] } else { node.args[2] };
                if self.p.consts[f_arg] == Some((0, 0)) {
                    self.bin(VecElem::I8, B::And, t, a[0])
                } else {
                    self.vec(|dst| Inst::VecBsl { dst, mask: a[0], tval: t, fval: f })
                }
            }
            Shape::Widen(from, signed) => self.widen(from, e, signed, a[0]),
            Shape::Narrow(from) => {
                let (mut v, mut to) = (a[0], halved(from));
                loop {
                    v = self.unzip(to, false, v, v);
                    if to == e {
                        return v;
                    }
                    to = halved(to);
                }
            }
            Shape::FloatWiden => self.un(VecElem::F32, U::FExtLo, a[0]),
            Shape::FloatNarrow => self.bin(VecElem::F64, B::FNarrow, a[0], a[0]),
            Shape::Bits(_) => a[0],
            Shape::ToFloat(from, signed) => {
                let v = self.widen(from, e.to_int(), signed, a[0]);
                self.un(e.to_int(), if signed { U::IntToFltS } else { U::IntToFltU }, v)
            }
            Shape::ToInt(from, signed) => self.un(from, if signed { U::FltToIntS } else { U::FltToIntU }, a[0]),
        }
    }

    /// A constant with the given lanes, repeated beyond those of `node`.
    fn lanes(&mut self, node: &Node, lane: impl Fn(usize) -> u64) -> Val {
        let (bits, mut all) = (node.elem.bits(), 0u128);
        let n = if node.lanes.is_empty() { node.members.len() } else { node.lanes.len() };
        for i in 0..128 / bits {
            all |= (lane(i as usize % n) as u128) << (i * bits);
        }
        self.konst(node.elem, all as u64, (all >> 64) as u64)
    }

    /// A constant; without [`Inst::VecConst`] materialize via `VecSplat(I64)` (+ `VecInsert(I64, 1)` when `lo != hi`).
    fn konst(&mut self, elem: VecElem, lo: u64, hi: u64) -> Val {
        if self.p.has_const {
            return self.before(Ty::V128, |dst| Inst::VecConst { dst, lo, hi });
        }
        let _ = elem;
        let c_lo = self.before(Ty::I64, |dst| Inst::Const { dst, ty: Ty::I64, val: lo });
        let vec = self.before(Ty::V128, |dst| Inst::VecSplat { dst, elem: VecElem::I64, src: c_lo });
        if hi == lo {
            vec
        } else {
            let c_hi = self.before(Ty::I64, |dst| Inst::Const { dst, ty: Ty::I64, val: hi });
            self.before(Ty::V128, |dst| Inst::VecInsert { dst, elem: VecElem::I64, vec, lane: 1, val: c_hi })
        }
    }

    /// The address of a load or store as pointer and offset.
    fn address(&mut self, at: u32) -> (Val, i32) {
        match self.inst(at) {
            Inst::Load { ptr, off, .. } | Inst::Store { ptr, off, .. } => (self.val(ptr), off),
            Inst::LoadIdx { base, idx, scale, .. } | Inst::StoreIdx { base, idx, scale, .. } => {
                let base = self.val(base);
                let bytes = |k: u64| i32::try_from((k << scale) as i64).ok();
                if let Some(off) = self.defs.konst(self.f, idx).and_then(bytes) {
                    return (base, off);
                }
                // Neighbouring vectors share the variable part.
                let known = self.seg.find(self.defs, idx).map(|i| self.inst(i));
                let (idx, off) = match known {
                    Some(Inst::IntBinImm { ty: Ty::I64, op: IntBinOp::Add, lhs, imm, .. }) if bytes(imm).is_some() => {
                        (lhs, bytes(imm).expect("fits"))
                    }
                    _ => (idx, 0),
                };
                let idx = self.val(idx);
                if let Some(&p) = self.addrs.get(&(base, idx, scale)) {
                    return (p, off);
                }
                // `base + (idx << scale)` may be outside of the object if nothing is read or written there: `a[i - 4]` for
                // an `i` past the end. Then it is no step inside of it (see `Inst::PtrIdx`), but a sum.
                let p = if off == 0 {
                    self.push(Ty::Ptr, |dst| Inst::PtrIdx { dst, base, idx, scale })
                } else {
                    let ty = Ty::I64;
                    let imm = scale as u64;
                    let rhs = self.push(ty, |dst| Inst::IntBinImm { dst, ty, op: IntBinOp::Shl, lhs: idx, imm });
                    self.push(Ty::Ptr, |dst| Inst::IntBin { dst, ty, op: IntBinOp::Add, lhs: base, rhs })
                };
                self.addrs.insert((base, idx, scale), p);
                (p, off)
            }
            Inst::SlotLoad { slot, off, .. } | Inst::SlotStore { slot, off, .. } => {
                self.f.slots[slot.index()].escaped = true;
                (self.push(Ty::Ptr, |dst| Inst::StackAddr { dst, slot, off: 0 }), off as i32)
            }
            i => unreachable!("{i:?} is no plain load or store"),
        }
    }
}

/// The lane type that `bytes` in the low end of a vector are one lane of; `None` for a whole vector.
fn part(bytes: u32) -> Option<VecElem> {
    match bytes {
        2 => Some(VecElem::I16),
        4 => Some(VecElem::F32),
        8 => Some(VecElem::F64),
        16 => None,
        _ => unreachable!("{bytes} bytes"),
    }
}

fn halved(e: VecElem) -> VecElem {
    match e {
        VecElem::I64 => VecElem::I32,
        VecElem::I32 => VecElem::I16,
        _ => VecElem::I8,
    }
}
