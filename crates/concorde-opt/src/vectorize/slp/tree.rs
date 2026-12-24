//! The tree of vector operations that computes what a run of stores writes.

use super::segment::{Segment, View};
use crate::OptTarget;
use crate::ir::{
    BlockId, DomTree, FCmpOp, FltBinOp, FltUnOp, ICmpOp, Inst, IntBinOp, IntUnOp, Val, VecBinOp, VecElem, VecUnOp,
};
use crate::isel_vec::movi_word;
use crate::vectorize::target::{VecOp, supports};

pub const NONE: u32 = u32::MAX;
const MAX_NODES: usize = 64;
const MAX_DEPTH: u32 = 16;

/// What one lane holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Arg {
    Val(Val),
    Imm(u64),
}

/// The operation all lanes of a bundle have in common. Lane types are those of the operands.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Shape {
    Store,
    Load,
    Bin(VecBinOp),
    Un(VecUnOp),
    /// `a + b`, but `a - b` in the lanes of the mask.
    AddSub(u16),
    /// `acc + a * b`, or `acc - a * b`: arguments `a`, `b`, `acc`.
    MulAdd(bool),
    /// Lane masks; `true`: the opposite of what the operation says.
    Cmp(VecBinOp, bool),
    /// Arguments: a [`Shape::Cmp`], the value where it holds, the other one.
    Select,
    /// Integer lanes of the given type, extended (`true`: with their sign).
    Widen(VecElem, bool),
    /// The low bits of integer lanes of the given type.
    Narrow(VecElem),
    FloatWiden,
    FloatNarrow,
    /// The same bits as lanes of another type of that width.
    Bits(VecElem),
    /// Integers of the given type, signed or not, as floating-point numbers of the same or a greater width.
    ToFloat(VecElem, bool),
    ToInt(VecElem, bool),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// One instruction per lane, replaced by one.
    Bundle(Shape),
    Const,
    Splat(Val),
    Gather,
    /// The lanes of a vector that is there already.
    Whole(Val),
    /// The lanes of the first argument in another order.
    Perm([u8; 16]),
}

#[derive(Clone, Debug)]
pub struct Node {
    pub kind: Kind,
    pub elem: VecElem,
    pub lanes: Vec<Arg>,
    /// Of a bundle: the instruction of each lane, as an index into the segment.
    pub members: Vec<u32>,
    pub args: Vec<usize>,
}

pub struct Tree<'a> {
    pub w: &'a View<'a>,
    pub seg: &'a Segment,
    /// How often each value of the function is used.
    uses: &'a [u32],
    pub target: OptTarget,
    pub nodes: Vec<Node>,
    /// The node each instruction of the segment is a lane of.
    pub owner: Vec<u32>,
    /// The block in front of the loop, for constants and splats.
    pre: Option<BlockId>,
    dom: &'a DomTree,
}

/// An operation on lanes, the lane type and the operands.
type Split = (Shape, VecElem, Vec<(VecElem, Arg)>);

/// `inst` as an operation on lanes.
fn split(t: &Tree, inst: &Inst) -> Option<Split> {
    use Arg::{Imm, Val as V};
    use VecBinOp as B;
    use VecUnOp as U;
    let e = |ty| VecElem::of(ty);
    let konst = |v: Val| match *t.w.defs.inst(t.w.f, v)? {
        Inst::Const { ty, val, .. } => Some(val & ty.mask_u64()),
        _ => None,
    };
    Some(match *inst {
        Inst::Load { ty, .. } | Inst::LoadIdx { ty, .. } | Inst::SlotLoad { ty, .. } => (Shape::Load, e(ty)?, vec![]),
        Inst::Store { ty, val, .. } | Inst::StoreIdx { ty, val, .. } | Inst::SlotStore { ty, val, .. } => {
            (Shape::Store, e(ty)?, vec![(e(ty)?, V(val))])
        }
        Inst::FltBin { ty, op, lhs, rhs, .. } => {
            let op = match op {
                FltBinOp::FAdd => B::FAdd,
                FltBinOp::FSub => B::FSub,
                FltBinOp::FMul => B::FMul,
                FltBinOp::FDiv => B::FDiv,
            };
            (Shape::Bin(op), e(ty)?, vec![(e(ty)?, V(lhs)), (e(ty)?, V(rhs))])
        }
        Inst::FltUn { ty, op, src, .. } => {
            let op = match op {
                FltUnOp::FNeg => U::Neg,
                FltUnOp::FSqrt => U::FSqrt,
            };
            (Shape::Un(op), e(ty)?, vec![(e(ty)?, V(src))])
        }
        Inst::IntBin { ty, op, lhs, rhs, .. } => {
            let op = match op {
                IntBinOp::Add => B::Add,
                IntBinOp::Sub => B::Sub,
                IntBinOp::Mul => B::Mul,
                IntBinOp::And => B::And,
                IntBinOp::Or => B::Or,
                IntBinOp::Xor => B::Xor,
                IntBinOp::Shl => B::Shl,
                IntBinOp::LShr => B::LShr,
                IntBinOp::AShr => B::AShr,
                _ => return None,
            };
            (Shape::Bin(op), e(ty)?, vec![(e(ty)?, V(lhs)), (e(ty)?, V(rhs))])
        }
        Inst::IntBinImm { ty, op, lhs, imm, .. } => {
            let shift = (imm < ty.bits() as u64).then_some(imm as u8);
            let (shape, imm) = match op {
                IntBinOp::Add => (Shape::Bin(B::Add), imm),
                IntBinOp::Sub => (Shape::Bin(B::Add), imm.wrapping_neg()),
                IntBinOp::Mul => (Shape::Bin(B::Mul), imm),
                IntBinOp::And => (Shape::Bin(B::And), imm),
                IntBinOp::Or => (Shape::Bin(B::Or), imm),
                IntBinOp::Xor => (Shape::Bin(B::Xor), imm),
                IntBinOp::Shl => (Shape::Un(U::ShlImm(shift?)), 0),
                IntBinOp::LShr => (Shape::Un(U::UShrImm(shift?)), 0),
                IntBinOp::AShr => (Shape::Un(U::SShrImm(shift?)), 0),
                _ => return None,
            };
            let mut args = vec![(e(ty)?, V(lhs))];
            if matches!(shape, Shape::Bin(_)) {
                args.push((e(ty)?, Imm(imm & ty.mask_u64())));
            }
            (shape, e(ty)?, args)
        }
        Inst::IntUn { ty, op, src, .. } => {
            let op = match op {
                IntUnOp::Neg => U::Neg,
                IntUnOp::Not => U::Not,
                IntUnOp::Clz => U::Clz,
                IntUnOp::Bswap => U::Bswap,
                _ => return None,
            };
            (Shape::Un(op), e(ty)?, vec![(e(ty)?, V(src))])
        }
        // (With floating-point numbers it rounds once.)
        Inst::MAdd { ty, lhs, rhs, acc, is_sub, .. } if !ty.is_float() => {
            (Shape::MulAdd(is_sub), e(ty)?, vec![(e(ty)?, V(lhs)), (e(ty)?, V(rhs)), (e(ty)?, V(acc))])
        }
        Inst::ICmp { ty, op, lhs, rhs, .. } => compare(t, e(ty)?, op, V(lhs), V(rhs))?,
        Inst::ICmpImm { ty, op, lhs, imm, .. } => compare(t, e(ty)?, op, V(lhs), Imm(imm & ty.mask_u64()))?,
        Inst::FCmp { ty, op, lhs, rhs, .. } => {
            let (op, swap, not) = match op {
                FCmpOp::Eq => (B::CmEq, false, false),
                FCmpOp::Ne => (B::CmEq, false, true),
                FCmpOp::Lt => (B::CmLtS, false, false),
                FCmpOp::Gt => (B::CmGtS, false, false),
                FCmpOp::Le => (B::CmGeS, true, false),
                FCmpOp::Ge => (B::CmGeS, false, false),
            };
            let (a, b) = if swap { (rhs, lhs) } else { (lhs, rhs) };
            (Shape::Cmp(op, not), e(ty)?, vec![(e(ty)?, V(a)), (e(ty)?, V(b))])
        }
        Inst::Select { ty, cond, tval, fval, .. } => {
            (Shape::Select, e(ty)?, vec![(VecElem::I8, V(cond)), (e(ty)?, V(tval)), (e(ty)?, V(fval))])
        }
        Inst::ZExt { dst_ty, src_ty, src, .. } => {
            (Shape::Widen(e(src_ty)?, false), e(dst_ty)?, vec![(e(src_ty)?, V(src))])
        }
        Inst::SExt { dst_ty, src_ty, src, .. } => {
            (Shape::Widen(e(src_ty)?, true), e(dst_ty)?, vec![(e(src_ty)?, V(src))])
        }
        Inst::Trunc { dst_ty, src_ty, src, .. } => (Shape::Narrow(e(src_ty)?), e(dst_ty)?, vec![(e(src_ty)?, V(src))]),
        Inst::FpExt { src, .. } => (Shape::FloatWiden, VecElem::F64, vec![(VecElem::F32, V(src))]),
        Inst::FpTrunc { src, .. } => (Shape::FloatNarrow, VecElem::F32, vec![(VecElem::F64, V(src))]),
        Inst::Bitcast { dst_ty, src, .. } if konst(src).is_none() => {
            let from = e(t.w.f.val_ty(src))?;
            (from.bits() == e(dst_ty)?.bits()).then_some(())?;
            (Shape::Bits(from), e(dst_ty)?, vec![(from, V(src))])
        }
        Inst::IntToFlt { dst_ty, src_ty, signed, src, .. } if src_ty.bits() <= dst_ty.bits() => {
            (Shape::ToFloat(e(src_ty)?, signed), e(dst_ty)?, vec![(e(src_ty)?, V(src))])
        }
        Inst::FltToInt { dst_ty, src_ty, signed, src, .. } if src_ty.bits() == dst_ty.bits() => {
            (Shape::ToInt(e(src_ty)?, signed), e(dst_ty)?, vec![(e(src_ty)?, V(src))])
        }
        _ => return None,
    })
}

fn compare(t: &Tree, e: VecElem, op: ICmpOp, a: Arg, b: Arg) -> Option<Split> {
    use VecBinOp as B;
    let (op, swap, not) = match op {
        ICmpOp::Eq => (B::CmEq, false, false),
        ICmpOp::Ne => (B::CmEq, false, true),
        ICmpOp::SGt => (B::CmGtS, false, false),
        ICmpOp::SLt => (B::CmGtS, true, false),
        ICmpOp::SLe => (B::CmGtS, false, true),
        ICmpOp::SGe => (B::CmGtS, true, true),
        ICmpOp::UGt => (B::CmGtU, false, false),
        ICmpOp::ULt => (B::CmGtU, true, false),
        ICmpOp::ULe => (B::CmGtU, false, true),
        ICmpOp::UGe => (B::CmGtU, true, true),
    };
    let (a, b) = if swap { (b, a) } else { (a, b) };
    supports(t.target, VecOp::Bin(op), e).then(|| (Shape::Cmp(op, not), e, vec![(e, a), (e, b)]))
}

fn commutes(s: Shape) -> bool {
    use VecBinOp as B;
    matches!(
        s,
        Shape::Bin(B::Add | B::Mul | B::And | B::Or | B::Xor | B::FAdd | B::FMul)
            | Shape::Cmp(B::CmEq, _)
            | Shape::MulAdd(_)
    )
}

/// How to bring lanes into another order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Order {
    /// From this byte on, then the bytes before it.
    Turn(u8),
    Reverse,
    /// Which byte goes where.
    Table(u64, u64),
}

impl Order {
    pub fn of(perm: &[u8], elem: VecElem) -> Order {
        let (n, size) = (perm.len(), elem.bits() as usize / 8);
        let full = n * size == 16;
        if full && (0..n).all(|k| perm[k] as usize == (k + perm[0] as usize) % n) {
            return Order::Turn(perm[0] * size as u8);
        }
        if full && (0..n).all(|k| perm[k] as usize == n - 1 - k) {
            return Order::Reverse;
        }
        let mut b = [0u8; 16];
        for (i, b) in b.iter_mut().enumerate() {
            *b = perm[i / size % n] * size as u8 + (i % size) as u8;
        }
        let word = |b: &[u8]| u64::from_le_bytes(b.try_into().expect("eight bytes"));
        Order::Table(word(&b[..8]), word(&b[8..]))
    }
}

/// `from` lanes to `to` lanes in steps of twice the width.
pub fn steps(from: VecElem, to: VecElem) -> u32 {
    (to.bits() / from.bits()).trailing_zeros()
}

impl<'a> Tree<'a> {
    pub fn new(
        w: &'a View<'a>,
        seg: &'a Segment,
        uses: &'a [u32],
        target: OptTarget,
        (pre, dom): (Option<BlockId>, &'a DomTree),
    ) -> Tree<'a> {
        Tree { w, seg, uses, target, nodes: Vec::new(), owner: vec![NONE; seg.len()], pre, dom }
    }

    /// Whether `v` is there before the loop.
    pub fn before_loop(&self, v: Val) -> bool {
        self.pre.is_some_and(|p| self.dom.dominates(self.w.defs.block(v), p))
    }

    pub fn inst(&self, at: u32) -> &'a Inst {
        &self.w.f.blocks[self.seg.block].insts[self.seg.start + at as usize]
    }

    fn split(&self, at: u32) -> Option<Split> {
        split(self, self.inst(at))
    }

    /// The bits of a constant lane.
    pub fn konst(&self, a: Arg) -> Option<u64> {
        match a {
            Arg::Imm(k) => Some(k),
            Arg::Val(v) => match *self.w.defs.inst(self.w.f, v)? {
                Inst::Const { ty, val, .. } => Some(val & ty.mask_u64()),
                _ => None,
            },
        }
    }

    /// Whether the target has all that `shape` takes, for `n` lanes of `elem`.
    fn can(&self, shape: Shape, elem: VecElem, n: usize) -> bool {
        use VecBinOp as B;
        let has = |op, e| supports(self.target, op, e);
        let widen = |mut e: VecElem, signed: bool, to: u32| {
            while e.bits() < to {
                if !has(VecOp::Un(if signed { VecUnOp::ExtLoS } else { VecUnOp::ExtLoU }), e) {
                    return false;
                }
                e = e.widen().expect("narrower");
            }
            true
        };
        // One register each, also for operands with wider lanes.
        let widest = match shape {
            Shape::Narrow(from) | Shape::Widen(from, _) | Shape::ToFloat(from, _) | Shape::ToInt(from, _) => {
                from.bits()
            }
            Shape::FloatNarrow => 64,
            _ => 0,
        };
        if n * elem.bits().max(widest) as usize > 128 {
            return false;
        }
        match shape {
            Shape::Store | Shape::Load => n * elem.bits() as usize == 128 || has(VecOp::Lane, VecElem::F64),
            Shape::Bin(op) => has(VecOp::Bin(op), elem),
            Shape::Un(op) => has(VecOp::Un(op), elem),
            Shape::AddSub(_) if elem.is_float() => has(VecOp::Bin(B::FAdd), elem) && has(VecOp::Const, elem),
            Shape::AddSub(_) => has(VecOp::Bin(B::Add), elem) && has(VecOp::Const, elem),
            Shape::MulAdd(_) => has(VecOp::Bin(B::Mul), elem),
            Shape::Cmp(op, _) => has(VecOp::Bin(op), elem),
            Shape::Select => true,
            Shape::Widen(from, signed) => widen(from, signed, elem.bits()),
            Shape::Narrow(from) => {
                let mut e = elem;
                while e.bits() < from.bits() {
                    if !has(VecOp::Bin(B::UnzipEven), e) {
                        return false;
                    }
                    e = e.widen().expect("narrower");
                }
                true
            }
            Shape::FloatWiden => has(VecOp::Un(VecUnOp::FExtLo), VecElem::F32),
            Shape::FloatNarrow => has(VecOp::Bin(B::FNarrow), VecElem::F64),
            Shape::Bits(_) => true,
            Shape::ToFloat(from, signed) => {
                let op = if signed { VecUnOp::IntToFltS } else { VecUnOp::IntToFltU };
                widen(from, signed, elem.bits()) && has(VecOp::Un(op), elem.to_int())
            }
            Shape::ToInt(from, signed) => {
                has(VecOp::Un(if signed { VecUnOp::FltToIntS } else { VecUnOp::FltToIntU }), from)
            }
        }
    }

    /// The tree for the stores `members`, which write neighbouring places in this order. `None` if the vector store
    /// itself is not possible.
    pub fn grow(&mut self, members: Vec<u32>) -> Option<()> {
        let vals: Option<Vec<Arg>> = members.iter().map(|&m| Some(self.split(m)?.2[0].1)).collect();
        let elem = self.split(members[0])?.1;
        let n = self.bundle(Shape::Store, elem, Vec::new(), members)?;
        let v = self.value(vals?, elem, 0);
        self.nodes[n].args.push(v);
        Some(())
    }

    /// Adds a bundle, unless its instructions cannot be done at one time.
    fn bundle(&mut self, shape: Shape, elem: VecElem, lanes: Vec<Arg>, members: Vec<u32>) -> Option<usize> {
        let n = self.nodes.len();
        if n == MAX_NODES
            || !self.can(shape, elem, members.len())
            || members.iter().any(|&m| self.owner[m as usize] != NONE)
        {
            return None;
        }
        members.iter().for_each(|&m| self.owner[m as usize] = n as u32);
        self.nodes.push(Node { kind: Kind::Bundle(shape), elem, lanes, members, args: Vec::new() });
        if self.needs_itself(n) {
            self.cut(n);
            return None;
        }
        Some(n)
    }

    /// Forgets the nodes from `n` on.
    fn cut(&mut self, n: usize) {
        for x in self.nodes.drain(n..) {
            x.members.iter().for_each(|&m| self.owner[m as usize] = NONE);
        }
    }

    /// Whether an instruction of bundle `n` must come after another one of it, also by way of other bundles.
    fn needs_itself(&self, n: usize) -> bool {
        let mut seen = vec![false; self.seg.len()];
        let mut todo: Vec<u32> = Vec::new();
        for &m in &self.nodes[n].members {
            todo.extend(self.seg.before(m));
        }
        while let Some(i) = todo.pop() {
            if std::mem::replace(&mut seen[i as usize], true) {
                continue;
            }
            match self.owner[i as usize] {
                NONE => todo.extend(self.seg.before(i)),
                o if o as usize == n => return true,
                o => {
                    for &m in &self.nodes[o as usize].members {
                        seen[m as usize] = true;
                        todo.extend(self.seg.before(m));
                    }
                }
            }
        }
        false
    }

    /// The node for a vector with these lanes.
    fn value(&mut self, lanes: Vec<Arg>, elem: VecElem, depth: u32) -> usize {
        if let Some(n) = self.nodes.iter().position(|n| n.lanes == lanes && n.elem.bits() == elem.bits()) {
            return n;
        }
        let plain = |kind| Node { kind, elem, lanes: lanes.clone(), members: Vec::new(), args: Vec::new() };
        let same = lanes.iter().all(|&a| self.konst(a) == self.konst(lanes[0]));
        if lanes.iter().all(|&a| self.konst(a).is_some()) && (same || supports(self.target, VecOp::Const, elem)) {
            self.nodes.push(plain(Kind::Const));
            return self.nodes.len() - 1;
        }
        if let (Arg::Val(v), true) = (lanes[0], lanes.iter().all(|&a| a == lanes[0])) {
            self.nodes.push(plain(Kind::Splat(v)));
            return self.nodes.len() - 1;
        }
        if let Some(v) = self.whole(&lanes, elem) {
            self.nodes.push(plain(Kind::Whole(v)));
            return self.nodes.len() - 1;
        }
        if let Some((n, perm)) = self.reordered(&lanes, elem) {
            self.nodes.push(Node { args: vec![n], ..plain(Kind::Perm(perm)) });
            return self.nodes.len() - 1;
        }
        let gather = plain(Kind::Gather);
        if let Some(n) = (depth < MAX_DEPTH).then(|| self.operation(lanes, depth)).flatten() {
            return n;
        }
        self.nodes.push(gather);
        self.nodes.len() - 1
    }

    /// The vector that has `lanes` as its first lanes.
    fn whole(&self, lanes: &[Arg], elem: VecElem) -> Option<Val> {
        let mut of = None;
        for (k, a) in lanes.iter().enumerate() {
            let Arg::Val(v) = *a else { return None };
            match *self.w.defs.inst(self.w.f, v)? {
                Inst::VecExtract { elem: e, vec, lane, .. }
                    if e.bits() == elem.bits() && lane as usize == k && of.is_none_or(|o| o == vec) =>
                {
                    of = Some(vec);
                }
                _ => return None,
            }
        }
        of
    }

    /// A node with the same lanes in another order, if the target can bring them into this one.
    fn reordered(&self, lanes: &[Arg], elem: VecElem) -> Option<(usize, [u8; 16])> {
        let has = supports(self.target, VecOp::Tbl, VecElem::I8);
        let Arg::Val(first) = lanes[0] else { return None };
        let from = self.seg.find(self.w.defs, first)?;
        let n = self.owner[from as usize] as usize;
        let node = self.nodes.get(n)?;
        if !has || node.lanes.len() != lanes.len() || node.elem.bits() != elem.bits() {
            return None;
        }
        let mut perm = [0; 16];
        for (k, a) in lanes.iter().enumerate() {
            perm[k] = node.lanes.iter().position(|x| x == a)? as u8;
        }
        Some((n, perm))
    }

    /// One vector operation for all lanes.
    fn operation(&mut self, lanes: Vec<Arg>, depth: u32) -> Option<usize> {
        let mut members = Vec::with_capacity(lanes.len());
        for a in &lanes {
            let Arg::Val(v) = *a else { return None };
            let m = self.seg.find(self.w.defs, v)?;
            if members.contains(&m) || self.owner[m as usize] != NONE {
                return None;
            }
            members.push(m);
        }
        let parts: Option<Vec<_>> = members.iter().map(|&m| self.split(m)).collect();
        let parts = parts?;
        let (mut shape, elem) = (parts[0].0, parts[0].1);
        if shape == Shape::Load {
            return self.load(lanes, elem, members, &parts);
        }
        if parts.iter().any(|p| p.0 != shape || p.1 != elem) {
            shape = mixed(&parts)?;
        }
        if matches!(shape, Shape::Store | Shape::Cmp(..)) {
            return None;
        }
        let start = self.nodes.len();
        let mut args: Vec<Vec<(VecElem, Arg)>> = parts.into_iter().map(|p| p.2).collect();
        let n = self.bundle(shape, elem, lanes, members)?;
        self.arrange(shape, &mut args);
        for k in 0..args[0].len() {
            let e = args[0][k].0;
            let column: Vec<Arg> = args.iter().map(|a| a[k].1).collect();
            let arg = if shape == Shape::Select && k == 0 {
                match self.condition(column, elem, depth + 1) {
                    Some(a) => a,
                    None => {
                        self.cut(start);
                        return None;
                    }
                }
            } else {
                self.value(column, e, depth + 1)
            };
            self.nodes[n].args.push(arg);
        }
        Some(n)
    }

    /// The comparisons that decide between lanes as wide as those of `elem`.
    fn condition(&mut self, lanes: Vec<Arg>, elem: VecElem, depth: u32) -> Option<usize> {
        let mut members = Vec::with_capacity(lanes.len());
        for a in &lanes {
            let Arg::Val(v) = *a else { return None };
            // (The scalar result is 0 or 1, that of the vector all ones: nobody else may read it.)
            if self.uses[v.index()] != 1 {
                return None;
            }
            members.push(self.seg.find(self.w.defs, v)?);
        }
        let parts: Option<Vec<_>> = members.iter().map(|&m| self.split(m)).collect();
        let parts = parts?;
        let (shape, e) = (parts[0].0, parts[0].1);
        if !matches!(shape, Shape::Cmp(..)) || e.bits() != elem.bits() || parts.iter().any(|p| p.0 != shape || p.1 != e)
        {
            return None;
        }
        let mut args: Vec<Vec<(VecElem, Arg)>> = parts.into_iter().map(|p| p.2).collect();
        let n = self.bundle(shape, e, lanes, members)?;
        self.arrange(shape, &mut args);
        for k in 0..2 {
            let column: Vec<Arg> = args.iter().map(|a| a[k].1).collect();
            let a = self.value(column, e, depth);
            self.nodes[n].args.push(a);
        }
        Some(n)
    }

    /// Loads of neighbouring places, in any order.
    #[allow(clippy::type_complexity)]
    fn load(
        &mut self,
        lanes: Vec<Arg>,
        elem: VecElem,
        members: Vec<u32>,
        parts: &[(Shape, VecElem, Vec<(VecElem, Arg)>)],
    ) -> Option<usize> {
        if parts.iter().any(|p| p.0 != Shape::Load || p.1.bits() != elem.bits()) {
            return None;
        }
        let first = self.seg.access(members[0])?.place;
        let mut at = Vec::with_capacity(members.len());
        for (k, &m) in members.iter().enumerate() {
            let p = self.seg.access(m)?.place;
            (p.slot == first.slot).then_some(())?;
            at.push((p.lin.sub(&first.lin)?.sconst()?, k));
        }
        at.sort_unstable();
        let size = elem.bits() as i64 / 8;
        if at.windows(2).any(|w| w[1].0 != w[0].0.wrapping_add(size)) {
            return None;
        }
        if at.iter().enumerate().all(|(i, x)| x.1 == i) {
            return self.bundle(Shape::Load, elem, lanes, members);
        }
        let sorted: Vec<Arg> = at.iter().map(|&(_, k)| lanes[k]).collect();
        let start = self.nodes.len();
        self.bundle(Shape::Load, elem, sorted, at.iter().map(|&(_, k)| members[k]).collect())?;
        let Some((n, perm)) = self.reordered(&lanes, elem) else {
            self.cut(start);
            return None;
        };
        self.nodes.push(Node { kind: Kind::Perm(perm), elem, lanes, members: Vec::new(), args: vec![n] });
        Some(self.nodes.len() - 1)
    }

    // ── Operands of commutative operations ──

    /// Swaps operands so that those of neighbouring lanes go together.
    fn arrange(&self, shape: Shape, args: &mut [Vec<(VecElem, Arg)>]) {
        let fixed = |k: usize| match shape {
            Shape::AddSub(m) => m >> k & 1 != 0,
            s => !commutes(s),
        };
        // A lane whose order is given is what the others follow.
        let lead = (0..args.len()).find(|&k| fixed(k)).unwrap_or(0);
        let fit = |args: &mut [Vec<(VecElem, Arg)>], k: usize, by: usize| {
            if fixed(k) {
                return;
            }
            let (a, b) = (&args[by], &args[k]);
            let up = k > by;
            let like = |x: Arg, y: Arg| if up { self.alike(x, y, 2) } else { self.alike(y, x, 2) };
            let straight = like(a[0].1, b[0].1) + like(a[1].1, b[1].1);
            let crossed = like(a[0].1, b[1].1) + like(a[1].1, b[0].1);
            if crossed > straight {
                args[k].swap(0, 1);
            }
        };
        for k in lead + 1..args.len() {
            fit(args, k, k - 1);
        }
        for k in (0..lead).rev() {
            fit(args, k, k + 1);
        }
    }

    /// How well `a` and `b` go into neighbouring lanes, looking `deep` operations down.
    fn alike(&self, a: Arg, b: Arg, deep: u32) -> i32 {
        if self.konst(a).is_some() || self.konst(b).is_some() {
            return if self.konst(a).is_some() && self.konst(b).is_some() { 4 } else { 0 };
        }
        if a == b {
            return 6;
        }
        let (Arg::Val(x), Arg::Val(y)) = (a, b) else { return 0 };
        let (Some(i), Some(j)) = (self.seg.find(self.w.defs, x), self.seg.find(self.w.defs, y)) else {
            return self.next_lane(x, y) as i32 * 8;
        };
        let (Some(p), Some(q)) = (self.split(i), self.split(j)) else {
            return self.next_lane(x, y) as i32 * 8;
        };
        if p.0 != q.0 || p.1 != q.1 {
            return if mixed(&[p, q]).is_some() { 2 } else { 0 };
        }
        if p.0 == Shape::Load {
            let (Some(a), Some(b)) = (self.seg.access(i), self.seg.access(j)) else { return 0 };
            let far = (a.place.slot == b.place.slot).then(|| b.place.lin.sub(&a.place.lin)).flatten();
            return match far.and_then(|d| d.sconst()) {
                Some(d) if d == p.1.bits() as i64 / 8 => 8,
                Some(d) if d.unsigned_abs() < 16 => 3,
                _ => 1,
            };
        }
        let mut r = 3;
        if deep > 0 && !p.2.is_empty() {
            let go = |k: usize, l: usize| self.alike(p.2[k].1, q.2[l].1, deep - 1);
            let mut inner: i32 = (0..p.2.len()).map(|k| go(k, k)).sum();
            if commutes(p.0) {
                inner = inner.max(go(0, 1) + go(1, 0));
            }
            r += inner / p.2.len() as i32;
        }
        r
    }

    /// Whether `x` and `y` are neighbouring lanes of one vector.
    fn next_lane(&self, x: Val, y: Val) -> bool {
        let lane = |v| match self.w.defs.inst(self.w.f, v) {
            Some(&Inst::VecExtract { vec, lane, .. }) => Some((vec, lane)),
            _ => None,
        };
        matches!((lane(x), lane(y)), (Some((a, i)), Some((b, j))) if a == b && j == i + 1)
    }

    // ── Cost ──

    /// How many uses of each lane of the bundles the tree itself replaces; the others need the lane as a scalar.
    pub fn wanted(&self) -> Vec<(usize, usize)> {
        let mut inside: Vec<(Val, u32)> = Vec::new();
        for n in &self.nodes {
            if !matches!(n.kind, Kind::Bundle(_)) {
                continue;
            }
            for &a in &n.args {
                // (In another order, some lanes may be there twice and others not at all.)
                if let Kind::Bundle(_) | Kind::Perm(_) = self.nodes[a].kind {
                    for l in &self.nodes[a].lanes {
                        if let Arg::Val(v) = *l {
                            inside.push((v, 1));
                        }
                    }
                }
            }
        }
        inside.sort_unstable();
        let mut out = Vec::new();
        for (i, n) in self.nodes.iter().enumerate() {
            if !matches!(n.kind, Kind::Bundle(_)) {
                continue;
            }
            for (k, l) in n.lanes.iter().enumerate() {
                let Arg::Val(v) = *l else { continue };
                let from = inside.partition_point(|x| x.0 < v);
                let used = inside[from..].iter().take_while(|x| x.0 == v).count();
                if self.uses[v.index()] as usize > used {
                    out.push((i, k));
                }
            }
        }
        out
    }

    /// Half instructions saved.
    pub fn gain(&self) -> i32 {
        let mut gain = 0;
        for (i, n) in self.nodes.iter().enumerate() {
            let count = n.lanes.len().max(n.members.len()) as i32;
            // Pairs of loads or stores take one instruction, except of the narrow types.
            let memory = if n.elem.bits() < 32 { 2 * count } else { count };
            gain += match n.kind {
                Kind::Bundle(s) => match s {
                    Shape::Store => memory - 2,
                    Shape::Load => memory - 2 - self.address_cost(n),
                    Shape::AddSub(_) => 2 * count - if n.elem.is_float() { 4 } else { 6 },
                    Shape::MulAdd(_) => 2 * count - if self.target.is_x86_64() { 4 } else { 2 },
                    Shape::Cmp(_, false) | Shape::Bin(_) | Shape::Un(_) | Shape::Select => 2 * count - 2,
                    // The two values of the select change places.
                    Shape::Cmp(_, true) => 2 * count - 2,
                    Shape::Widen(from, _) => -2 * steps(from, n.elem) as i32,
                    Shape::Narrow(from) => -2 * steps(n.elem, from) as i32,
                    Shape::Bits(from) if from.is_float() != n.elem.is_float() => 2 * count,
                    Shape::Bits(_) => 0,
                    Shape::FloatWiden | Shape::FloatNarrow | Shape::ToInt(..) => 2 * count - 2,
                    Shape::ToFloat(from, _) => 2 * count - 2 - 2 * steps(from, n.elem.to_int()) as i32,
                },
                Kind::Const => {
                    let (lo, hi) = self.bits(n);
                    match movi_word(lo, hi) {
                        _ if self.pre.is_some() => 0,
                        Some(_) => -2,
                        None if lo == hi => -4,
                        None => -8,
                    }
                }
                Kind::Splat(v) => {
                    if self.before_loop(v) || self.only_factor(i) {
                        0
                    } else {
                        -2
                    }
                }
                Kind::Gather => {
                    let each = if n.elem.is_float() { 2 } else { 4 };
                    let free = if n.elem.is_float() { 1 } else { 0 };
                    -each * (count - free)
                }
                Kind::Whole(_) => 0,
                Kind::Perm(p) => match Order::of(&p[..n.lanes.len()], n.elem) {
                    Order::Turn(_) => -2,
                    Order::Reverse => -4,
                    Order::Table(..) if self.pre.is_some() => -2,
                    Order::Table(..) => -8,
                },
            };
        }
        for (n, k) in self.wanted() {
            gain -= match self.nodes[n].elem.is_float() {
                true if k == 0 => 0,
                true => 2,
                false => 4,
            };
        }
        gain
    }

    /// Whether a splat is only multiplied with floating-point vectors: `fmul` takes one lane for all.
    fn only_factor(&self, i: usize) -> bool {
        !self.target.is_x86_64()
            && self.nodes.iter().filter(|n| n.args.contains(&i)).all(|n| {
                n.kind == Kind::Bundle(Shape::Bin(VecBinOp::FMul)) && n.args.iter().filter(|&&a| a == i).count() == 1
            })
    }

    /// Vector loads take no index.
    fn address_cost(&self, n: &Node) -> i32 {
        match *self.inst(n.members[0]) {
            Inst::LoadIdx { idx, .. } if self.konst(Arg::Val(idx)).is_none() => 2,
            _ => 0,
        }
    }

    /// The bits of a constant vector.
    pub fn bits(&self, n: &Node) -> (u64, u64) {
        let (bits, mut all) = (n.elem.bits(), 0u128);
        for i in 0..128 / bits {
            // The lanes nobody reads repeat the others, which makes for simpler constants.
            let k = self.konst(n.lanes[i as usize % n.lanes.len()]).expect("a constant");
            all |= (k as u128 & (u128::MAX >> (128 - bits))) << (i * bits);
        }
        (all as u64, (all >> 64) as u64)
    }
}

/// Additions and subtractions in one bundle.
#[allow(clippy::type_complexity)]
fn mixed(parts: &[(Shape, VecElem, Vec<(VecElem, Arg)>)]) -> Option<Shape> {
    use VecBinOp as B;
    let e = parts[0].1;
    let (add, sub) = if e.is_float() { (B::FAdd, B::FSub) } else { (B::Add, B::Sub) };
    let mut m = 0;
    for (k, p) in parts.iter().enumerate() {
        match p.0 {
            _ if p.1 != e => return None,
            Shape::Bin(op) if op == add => {}
            Shape::Bin(op) if op == sub => m |= 1 << k,
            _ => return None,
        }
    }
    Some(Shape::AddSub(m))
}
