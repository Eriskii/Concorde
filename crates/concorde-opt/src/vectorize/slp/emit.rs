//! Writes a tree's vector instructions in the place of its scalar ones.

use concorde_cpu::FxMap;

use super::segment::{Segment, View};
use super::tree::{Arg, Kind, NONE, Node, Order, Shape, Tree, steps};
use crate::ir::{BlockId, Inst, IntBinOp, SsaFn, Ty, Val, VecBinOp, VecElem, VecUnOp};
use crate::scev::Defs;
use crate::vectorize::target::{VecOp, supports};

/// What [`plan`] found out, without the borrow of the function.
pub struct Plan {
    nodes: Vec<Node>,
    owner: Vec<u32>,
    /// Lanes that are also needed as scalars.
    wanted: Vec<(usize, usize)>,
    consts: Vec<Option<(u64, u64)>>,
    /// Splats of values from outside the loop.
    outside: Vec<bool>,
    /// The target has [`Inst::VecConst`], [`Inst::VecLow`].
    has_const: bool,
    has_low: bool,
}

pub fn plan(t: Tree) -> Plan {
    let consts = t.nodes.iter().map(|n| (n.kind == Kind::Const).then(|| t.bits(n))).collect();
    let outside = |n: &Node| matches!(n.kind, Kind::Splat(v) if t.before_loop(v));
    let outside = t.nodes.iter().map(outside).collect();
    let has_const = supports(t.target, VecOp::Const, VecElem::I8);
    let has_low = supports(t.target, VecOp::Low, VecElem::F64);
    Plan { wanted: t.wanted(), consts, outside, has_const, has_low, nodes: t.nodes, owner: t.owner }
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
    /// `base + (idx << scale)`
    addrs: FxMap<(Val, Val, u8), Val>,
}

/// Replaces the tree's scalar instructions. Constants go to the end of `pre`, if there is a block before the loop.
pub fn write(f: &mut SsaFn, w: (&Defs, &[Vec<BlockId>]), seg: &Segment, p: &Plan, pre: Option<BlockId>) {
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
        addrs: FxMap::default(),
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
    let (out, early) = (g.out, g.early);
    f.blocks[seg.block].insts.splice(seg.start..seg.end, out);
    if let Some(b) = pre {
        f.blocks[b.index()].insts.extend(early);
    }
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
        self.vec(|dst| Inst::VecBin { dst, elem, op, lhs, rhs })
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
        for &m in &node.members {
            self.needs(m);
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
            Kind::Gather => {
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
                    Order::Turn(amt) => self.vec(|dst| Inst::VecExt { dst, lo: v, hi: v, amt }),
                    Order::Reverse => self.un(e, VecUnOp::Reverse, v),
                    Order::Table(lo, hi) => {
                        let idx = self.konst(VecElem::I8, lo, hi);
                        self.vec(|dst| Inst::VecTbl { dst, table: v, idx })
                    }
                }
            }
        };
        self.vals[n] = Some(v);
        for &(_, k) in p.wanted.iter().filter(|x| x.0 == n) {
            let Arg::Val(dst) = node.lanes[k] else { continue };
            self.out.push(Inst::VecExtract { dst, dst_ty: self.f.val_ty(dst), elem: e, vec: v, lane: k as u8 });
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
                a[0]
            }
            Shape::Bin(op) => self.bin(e, op, a[0], a[1]),
            Shape::Un(op) => self.un(e, op, a[0]),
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
            Shape::Cmp(op, _) => self.bin(e, op, a[0], a[1]),
            Shape::Select => {
                let not = matches!(self.p.nodes[node.args[0]].kind, Kind::Bundle(Shape::Cmp(_, true)));
                let (t, f) = if not { (a[2], a[1]) } else { (a[1], a[2]) };
                self.vec(|dst| Inst::VecBsl { dst, mask: a[0], tval: t, fval: f })
            }
            Shape::Widen(from, signed) => self.widen(from, e, signed, a[0]),
            Shape::Narrow(from) => {
                let (mut v, mut to) = (a[0], halved(from));
                loop {
                    v = self.bin(to, B::UnzipEven, v, v);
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
        for i in 0..128 / bits {
            all |= (lane(i as usize % node.members.len()) as u128) << (i * bits);
        }
        self.konst(node.elem, all as u64, (all >> 64) as u64)
    }

    /// A constant; without [`Inst::VecConst`] one with the same lanes of `elem` everywhere.
    fn konst(&mut self, elem: VecElem, lo: u64, hi: u64) -> Val {
        if self.p.has_const {
            return self.before(Ty::V128, |dst| Inst::VecConst { dst, lo, hi });
        }
        let ty = elem.scalar_ty();
        let src = self.before(ty, |dst| Inst::Const { dst, ty, val: lo & ty.mask_u64() });
        self.before(Ty::V128, |dst| Inst::VecSplat { dst, elem, src })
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
