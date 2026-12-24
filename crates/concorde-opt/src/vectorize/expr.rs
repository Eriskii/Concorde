//! What one lane of a loop body computes, as a graph of lane-wise operations ([`Node`]) without control flow.
//!
//! [`Graph`] shares equal nodes and simplifies as it builds. That matters for more than speed: conditions become masks,
//! a three-way comparison (`Ord::cmp` is `(a > b) - (a < b)`, then a `switch` on it) becomes the plain comparison it
//! stands for, and `if x < m { x } else { m }` becomes a minimum, so that reductions show.

use concorde_cpu::FxMap;

use crate::ir::{Val, VecBinOp, VecElem, VecUnOp};

pub type Id = u32;

/// Comparisons that vectors have; the others are swapped or negated ones.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Cmp {
    Eq,
    /// Signed or floating-point `a > b`.
    Gt,
    Ge,
    /// Unsigned.
    GtU,
    GeU,
}

/// One-step conversions; `from` and `to` lanes differ by a factor of two, or not at all for the last five.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Conv {
    ZExt,
    SExt,
    Trunc,
    FExt,
    FNarrow,
    IntToFltS,
    IntToFltU,
    FltToIntS,
    FltToIntU,
    Bits,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Node {
    /// A scalar from outside the loop.
    Splat {
        elem: VecElem,
        val: Val,
    },
    Const {
        elem: VecElem,
        bits: u64,
    },
    /// Recurrence `iv` of the plan: `start + n * step` on iteration `n`.
    Iv {
        elem: VecElem,
        iv: u32,
    },
    /// The value access `acc` of the plan loads.
    Load {
        elem: VecElem,
        acc: u32,
    },
    /// Header phi `phi` of the plan at the start of the iteration (a reduction's accumulator).
    Acc {
        elem: VecElem,
        phi: u32,
    },
    Un {
        elem: VecElem,
        op: VecUnOp,
        a: Id,
    },
    Bin {
        elem: VecElem,
        op: VecBinOp,
        a: Id,
        b: Id,
    },
    Conv {
        from: VecElem,
        to: VecElem,
        op: Conv,
        a: Id,
    },
    /// `mask ? t : f`.
    Select {
        elem: VecElem,
        mask: Id,
        t: Id,
        f: Id,
    },
    /// One of three constants, for integer lanes `a < b`, `a == b`, `a > b`.
    Tri {
        elem: VecElem,
        a: Id,
        b: Id,
        signed: bool,
        vals: [u64; 3],
    },

    // Masks: a truth value per lane.
    True,
    False,
    Cmp {
        elem: VecElem,
        op: Cmp,
        a: Id,
        b: Id,
    },
    And(Id, Id),
    Or(Id, Id),
    Not(Id),
}

/// Two values whose order decides something, compared as signed or unsigned numbers.
type Pair = (Id, Id, bool);

pub struct Graph {
    pub nodes: Vec<Node>,
    /// Whether an [`Node::Acc`] is anywhere below the node.
    acc: Vec<bool>,
    ids: FxMap<Node, Id>,
}

pub const fn lane_mask(e: VecElem) -> u64 {
    u64::MAX >> (64 - e.bits())
}

fn sext(e: VecElem, v: u64) -> i64 {
    let s = 64 - e.bits();
    ((v << s) as i64) >> s
}

impl Default for Graph {
    fn default() -> Self {
        Self::new()
    }
}

impl Graph {
    pub fn new() -> Graph {
        Graph { nodes: Vec::new(), acc: Vec::new(), ids: FxMap::default() }
    }

    #[inline]
    pub fn at(&self, n: Id) -> Node {
        self.nodes[n as usize]
    }

    pub fn has_acc(&self, n: Id) -> bool {
        self.acc[n as usize]
    }

    /// Calls `g` for each operand of `n`.
    pub fn operands(n: Node, mut g: impl FnMut(Id)) {
        match n {
            Node::Un { a, .. } | Node::Conv { a, .. } | Node::Not(a) => g(a),
            Node::Bin { a, b, .. }
            | Node::Tri { a, b, .. }
            | Node::Cmp { a, b, .. }
            | Node::And(a, b)
            | Node::Or(a, b) => {
                g(a);
                g(b);
            }
            Node::Select { mask, t, f, .. } => {
                g(mask);
                g(t);
                g(f);
            }
            _ => {}
        }
    }

    /// The node itself, without simplification.
    pub fn add(&mut self, n: Node) -> Id {
        if let Some(&id) = self.ids.get(&n) {
            return id;
        }
        let mut acc = matches!(n, Node::Acc { .. });
        Self::operands(n, |a| acc |= self.acc[a as usize]);
        let id = self.nodes.len() as Id;
        self.nodes.push(n);
        self.acc.push(acc);
        self.ids.insert(n, id);
        id
    }

    /// The lane type of a value; for a mask, that of the comparison it comes from (the narrowest one, `None` for a
    /// constant).
    pub fn elem(&self, n: Id) -> Option<VecElem> {
        match self.at(n) {
            Node::Splat { elem, .. }
            | Node::Const { elem, .. }
            | Node::Iv { elem, .. }
            | Node::Load { elem, .. }
            | Node::Acc { elem, .. }
            | Node::Un { elem, .. }
            | Node::Bin { elem, .. }
            | Node::Select { elem, .. }
            | Node::Tri { elem, .. } => Some(elem),
            Node::Conv { to, .. } => Some(to),
            Node::True | Node::False => None,
            Node::Cmp { elem, .. } => Some(elem.to_int()),
            Node::And(a, b) | Node::Or(a, b) => match (self.elem(a), self.elem(b)) {
                (Some(x), Some(y)) => Some(if x.bits() <= y.bits() { x } else { y }),
                (x, y) => x.or(y),
            },
            Node::Not(a) => self.elem(a),
        }
    }

    pub fn is_mask(&self, n: Id) -> bool {
        matches!(self.at(n), Node::True | Node::False | Node::Cmp { .. } | Node::And(..) | Node::Or(..) | Node::Not(_))
    }

    pub fn konst(&mut self, elem: VecElem, bits: u64) -> Id {
        self.add(Node::Const { elem, bits: bits & lane_mask(elem) })
    }

    pub fn as_konst(&self, n: Id) -> Option<u64> {
        match self.at(n) {
            Node::Const { bits, .. } => Some(bits),
            _ => None,
        }
    }

    // ── Constants that depend on the order of two values ──

    /// `n` as three constants for `a < b`, `a == b`, `a > b` of the pair `p`.
    fn tri_of(&self, n: Id, p: Pair) -> Option<[u64; 3]> {
        match self.at(n) {
            Node::Const { bits, .. } => Some([bits; 3]),
            Node::Tri { a, b, signed, vals, .. } if (a, b, signed) == p => Some(vals),
            Node::Tri { a, b, signed, vals, .. } if (b, a, signed) == p => Some([vals[2], vals[1], vals[0]]),
            Node::Select { mask, t, f, .. } => {
                let (m, t, f) = (self.mask_tri(mask, p)?, self.tri_of(t, p)?, self.tri_of(f, p)?);
                Some(std::array::from_fn(|i| if m[i] { t[i] } else { f[i] }))
            }
            _ => None,
        }
    }

    /// The mask `n` for `a < b`, `a == b`, `a > b` of the pair `p`.
    fn mask_tri(&self, n: Id, p: Pair) -> Option<[bool; 3]> {
        match self.at(n) {
            Node::True => Some([true; 3]),
            Node::False => Some([false; 3]),
            Node::Not(a) => self.mask_tri(a, p).map(|m| m.map(|x| !x)),
            Node::And(a, b) => {
                let (a, b) = (self.mask_tri(a, p)?, self.mask_tri(b, p)?);
                Some(std::array::from_fn(|i| a[i] && b[i]))
            }
            Node::Or(a, b) => {
                let (a, b) = (self.mask_tri(a, p)?, self.mask_tri(b, p)?);
                Some(std::array::from_fn(|i| a[i] || b[i]))
            }
            Node::Cmp { elem, op, a, b } if !elem.is_float() => {
                let (signed, m) = match op {
                    Cmp::Eq => (p.2, [false, true, false]),
                    Cmp::Gt => (true, [false, false, true]),
                    Cmp::Ge => (true, [false, true, true]),
                    Cmp::GtU => (false, [false, false, true]),
                    Cmp::GeU => (false, [false, true, true]),
                };
                if (a, b, signed) == p {
                    Some(m)
                } else if (b, a, signed) == p {
                    Some([m[2], m[1], m[0]])
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    /// A pair of values whose order decides `n`, if some comparison near `n` names one.
    fn pair(&self, n: Id, depth: u32) -> Option<Pair> {
        if depth == 0 {
            return None;
        }
        let d = depth - 1;
        match self.at(n) {
            Node::Tri { a, b, signed, .. } => Some((a, b, signed)),
            Node::Cmp { elem, op, a, b } if !elem.is_float() && op != Cmp::Eq => {
                Some((a, b, matches!(op, Cmp::Gt | Cmp::Ge)))
            }
            Node::Select { mask, t, f, .. } => {
                self.pair(mask, d).or_else(|| self.pair(t, d)).or_else(|| self.pair(f, d))
            }
            Node::And(a, b) | Node::Or(a, b) => self.pair(a, d).or_else(|| self.pair(b, d)),
            Node::Not(a) => self.pair(a, d),
            _ => None,
        }
    }

    fn from_tri(&mut self, elem: VecElem, p: Pair, vals: [u64; 3]) -> Id {
        let v = vals.map(|x| x & lane_mask(elem));
        if v[0] == v[1] && v[1] == v[2] {
            return self.konst(elem, v[0]);
        }
        if v[0] != v[1] && v[0] != v[2] && v[1] != v[2] {
            return self.add(Node::Tri { elem, a: p.0, b: p.1, signed: p.2, vals: v });
        }
        // Two different values: one comparison.
        let t = v[2];
        let f = if v[0] != t { v[0] } else { v[1] };
        let (mask, t, f) = (self.from_mask_tri(p, v.map(|x| x == t)), self.konst(elem, t), self.konst(elem, f));
        self.select_raw(elem, mask, t, f)
    }

    fn from_mask_tri(&mut self, (a, b, signed): Pair, m: [bool; 3]) -> Id {
        let elem = self.elem(a).expect("a value");
        let (gt, ge) = if signed { (Cmp::Gt, Cmp::Ge) } else { (Cmp::GtU, Cmp::GeU) };
        let (op, a, b) = match m {
            [false, false, false] => return self.add(Node::False),
            [true, true, true] => return self.add(Node::True),
            [false, true, false] => (Cmp::Eq, a.min(b), a.max(b)),
            [true, false, true] => {
                let eq = self.add(Node::Cmp { elem, op: Cmp::Eq, a: a.min(b), b: a.max(b) });
                return self.add(Node::Not(eq));
            }
            [false, false, true] => (gt, a, b),
            [false, true, true] => (ge, a, b),
            [true, false, false] => (gt, b, a),
            [true, true, false] => (ge, b, a),
        };
        self.add(Node::Cmp { elem, op, a, b })
    }

    // ── Masks ──

    pub fn mask_const(&mut self, b: bool) -> Id {
        self.add(if b { Node::True } else { Node::False })
    }

    pub fn not(&mut self, a: Id) -> Id {
        match self.at(a) {
            Node::True => self.add(Node::False),
            Node::False => self.add(Node::True),
            Node::Not(b) => b,
            Node::Cmp { elem, op, a: x, b: y } if !elem.is_float() && op != Cmp::Eq => {
                let op = match op {
                    Cmp::Gt => Cmp::Ge,
                    Cmp::Ge => Cmp::Gt,
                    Cmp::GtU => Cmp::GeU,
                    _ => Cmp::GtU,
                };
                self.add(Node::Cmp { elem, op, a: y, b: x })
            }
            _ => self.add(Node::Not(a)),
        }
    }

    fn mask_pair_fold(&mut self, a: Id, b: Id, or: bool) -> Option<Id> {
        let p = self.pair(a, 4).or_else(|| self.pair(b, 4))?;
        let (x, y) = (self.mask_tri(a, p)?, self.mask_tri(b, p)?);
        Some(self.from_mask_tri(p, std::array::from_fn(|i| if or { x[i] || y[i] } else { x[i] && y[i] })))
    }

    pub fn and(&mut self, a: Id, b: Id) -> Id {
        match (self.at(a), self.at(b)) {
            (Node::False, _) | (_, Node::True) => return a,
            (Node::True, _) | (_, Node::False) => return b,
            _ if a == b => return a,
            (Node::And(x, y), _) if x == b || y == b => return a,
            (_, Node::And(x, y)) if x == a || y == a => return b,
            _ => {}
        }
        if self.not(a) == b {
            return self.add(Node::False);
        }
        self.mask_pair_fold(a, b, false).unwrap_or_else(|| self.add(Node::And(a.min(b), a.max(b))))
    }

    pub fn or(&mut self, a: Id, b: Id) -> Id {
        match (self.at(a), self.at(b)) {
            (Node::True, _) | (_, Node::False) => return a,
            (Node::False, _) | (_, Node::True) => return b,
            _ if a == b => return a,
            _ => {}
        }
        if self.not(a) == b {
            return self.add(Node::True);
        }
        // p & q | p & !q = p, however the operands are ordered.
        if let (Node::And(x, y), Node::And(z, w)) = (self.at(a), self.at(b)) {
            for (p, q, r, s) in [(x, y, z, w), (x, y, w, z), (y, x, z, w), (y, x, w, z)] {
                if p == r && self.not(q) == s {
                    return p;
                }
            }
        }
        // p | !p & r = p | r
        for (p, o) in [(a, b), (b, a)] {
            if let Node::And(x, y) = self.at(o) {
                let n = self.not(p);
                if x == n || y == n {
                    return self.or(p, if x == n { y } else { x });
                }
            }
        }
        self.mask_pair_fold(a, b, true).unwrap_or_else(|| self.add(Node::Or(a.min(b), a.max(b))))
    }

    /// `a op b` for two values.
    pub fn cmp(&mut self, elem: VecElem, op: Cmp, a: Id, b: Id) -> Id {
        if !elem.is_float() {
            if let (Some(x), Some(y)) = (self.as_konst(a), self.as_konst(b)) {
                let (sx, sy) = (sext(elem, x), sext(elem, y));
                let r = match op {
                    Cmp::Eq => x == y,
                    Cmp::Gt => sx > sy,
                    Cmp::Ge => sx >= sy,
                    Cmp::GtU => x > y,
                    Cmp::GeU => x >= y,
                };
                return self.mask_const(r);
            }
            if a == b {
                return self.mask_const(!matches!(op, Cmp::Gt | Cmp::GtU));
            }
            // A comparison of a choice between constants is that choice, or its opposite, or neither.
            for (x, y, swapped) in [(a, b, false), (b, a, true)] {
                if self.as_konst(y).is_none() {
                    continue;
                }
                if let Node::Select { mask, t, f, .. } = self.at(x)
                    && self.as_konst(t).is_some()
                    && self.as_konst(f).is_some()
                {
                    let (t, f) = if swapped {
                        (self.cmp(elem, op, y, t), self.cmp(elem, op, y, f))
                    } else {
                        (self.cmp(elem, op, t, y), self.cmp(elem, op, f, y))
                    };
                    let (on, off) = (self.and(mask, t), self.not(mask));
                    let off = self.and(off, f);
                    return self.or(on, off);
                }
                if let Node::Tri { a, b, signed, vals, .. } = self.at(x) {
                    let r = vals.map(|v| {
                        let v = self.konst(elem, v);
                        let m = if swapped { self.cmp(elem, op, y, v) } else { self.cmp(elem, op, v, y) };
                        self.at(m) == Node::True
                    });
                    return self.from_mask_tri((a, b, signed), r);
                }
            }
            // `x >u 0` is `x != 0`, `0 >=u x` is `x == 0`.
            match (op, self.as_konst(a), self.as_konst(b)) {
                (Cmp::GtU, _, Some(0)) => {
                    let eq = self.cmp(elem, Cmp::Eq, a, b);
                    return self.not(eq);
                }
                (Cmp::GeU, Some(0), _) => return self.cmp(elem, Cmp::Eq, b, a),
                (Cmp::GeU, _, Some(0)) => return self.mask_const(true),
                (Cmp::GtU, Some(0), _) => return self.mask_const(false),
                _ => {}
            }
        }
        let (a, b) = if op == Cmp::Eq { (a.min(b), a.max(b)) } else { (a, b) };
        self.add(Node::Cmp { elem, op, a, b })
    }

    // ── Values ──

    /// 1 where the mask is set, else 0.
    pub fn from_mask(&mut self, elem: VecElem, mask: Id) -> Id {
        let (t, f) = (self.konst(elem, 1), self.konst(elem, 0));
        self.select_raw(elem, mask, t, f)
    }

    /// The mask of a value that is 1 where it is set and 0 elsewhere.
    pub fn as_bool(&mut self, n: Id) -> Option<Id> {
        match self.at(n) {
            Node::Const { bits: b @ (0 | 1), .. } => Some(self.mask_const(b == 1)),
            Node::Select { mask, t, f, .. } => match (self.as_konst(t)?, self.as_konst(f)?) {
                (1, 0) => Some(mask),
                (0, 1) => Some(self.not(mask)),
                _ => None,
            },
            _ => None,
        }
    }

    fn select_raw(&mut self, elem: VecElem, mask: Id, t: Id, f: Id) -> Id {
        match self.at(mask) {
            Node::True => t,
            Node::False => f,
            _ if t == f => t,
            Node::Not(m) => self.add(Node::Select { elem, mask: m, t: f, f: t }),
            _ => self.add(Node::Select { elem, mask, t, f }),
        }
    }

    pub fn select(&mut self, elem: VecElem, mask: Id, t: Id, f: Id) -> Id {
        if matches!(self.at(mask), Node::True | Node::False) || t == f {
            return self.select_raw(elem, mask, t, f);
        }
        if let Node::Not(m) = self.at(mask) {
            return self.select(elem, m, f, t);
        }
        if let Some(p) = self.pair(mask, 4)
            && let (Some(m), Some(x), Some(y)) = (self.mask_tri(mask, p), self.tri_of(t, p), self.tri_of(f, p))
        {
            return self.from_tri(elem, p, std::array::from_fn(|i| if m[i] { x[i] } else { y[i] }));
        }
        // Minimum and maximum. For equal lanes both arms are the same, so `>` and `>=` make no difference.
        if let Node::Cmp { elem: e, op, a, b } = self.at(mask)
            && !e.is_float()
            && e == elem
            && op != Cmp::Eq
            && ((a, b) == (t, f) || (a, b) == (f, t))
        {
            let op = match ((a, b) == (t, f), matches!(op, Cmp::Gt | Cmp::Ge)) {
                (true, true) => VecBinOp::MaxS,
                (true, false) => VecBinOp::MaxU,
                (false, true) => VecBinOp::MinS,
                (false, false) => VecBinOp::MinU,
            };
            return self.bin(elem, op, a, b);
        }
        if !elem.is_float()
            && (self.as_konst(t).is_none() || self.as_konst(f).is_none())
            && let (Some(x), Some(y)) = (self.as_bool(t), self.as_bool(f))
        {
            let (on, off) = (self.and(mask, x), self.not(mask));
            let off = self.and(off, y);
            let m = self.or(on, off);
            return self.from_mask(elem, m);
        }
        // The same extension on both sides: choose first, extend once.
        if let Some(r) = self.select_narrow(elem, mask, t, f) {
            return r;
        }
        // Where the mask is known inside an arm.
        let t = match self.at(t) {
            Node::Select { mask: m, t: x, .. } if m == mask => x,
            _ => t,
        };
        let f = match self.at(f) {
            Node::Select { mask: m, f: y, .. } if m == mask => y,
            _ => f,
        };
        self.select_raw(elem, mask, t, f)
    }

    fn select_narrow(&mut self, elem: VecElem, mask: Id, t: Id, f: Id) -> Option<Id> {
        let ext = |s: &Self, n| match s.at(n) {
            Node::Conv { from, op: op @ (Conv::ZExt | Conv::SExt), a, .. } => Some((from, op, a)),
            _ => None,
        };
        let (from, op) = ext(self, t).or_else(|| ext(self, f)).map(|e| (e.0, e.1))?;
        let arm = |s: &mut Self, n| match (ext(s, n), s.as_konst(n)) {
            (Some((e, o, a)), _) if (e, o) == (from, op) => Some(a),
            (None, Some(k)) => {
                let low = s.konst(from, k);
                (s.conv(from, elem, op, low) == n).then_some(low)
            }
            _ => None,
        };
        let (t, f) = (arm(self, t)?, arm(self, f)?);
        let n = self.select(from, mask, t, f);
        Some(self.conv(from, elem, op, n))
    }

    pub fn un(&mut self, elem: VecElem, op: VecUnOp, a: Id) -> Id {
        if let Some(r) = self.map_consts(elem, a, |x| fold_un(elem, op, x)) {
            return r;
        }
        match (op, self.at(a)) {
            (VecUnOp::Neg | VecUnOp::Not, Node::Un { op: o, a: x, .. }) if o == op => x,
            (VecUnOp::ShlImm(0) | VecUnOp::UShrImm(0) | VecUnOp::SShrImm(0), _) => a,
            _ => self.add(Node::Un { elem, op, a }),
        }
    }

    /// `g` applied to a value that is one of at most three constants.
    fn map_consts(&mut self, to: VecElem, n: Id, g: impl Fn(u64) -> Option<u64>) -> Option<Id> {
        match self.at(n) {
            Node::Const { bits, .. } => {
                let v = g(bits)?;
                Some(self.konst(to, v))
            }
            Node::Select { mask, t, f, .. } => {
                let (t, f) = (g(self.as_konst(t)?)?, g(self.as_konst(f)?)?);
                let (t, f) = (self.konst(to, t), self.konst(to, f));
                Some(self.select_raw(to, mask, t, f))
            }
            Node::Tri { a, b, signed, vals, .. } => {
                let v = [g(vals[0])?, g(vals[1])?, g(vals[2])?];
                Some(self.from_tri(to, (a, b, signed), v))
            }
            _ => None,
        }
    }

    pub fn bin(&mut self, elem: VecElem, op: VecBinOp, a: Id, b: Id) -> Id {
        use VecBinOp as B;
        if !elem.is_float()
            && let Some(r) = self.simplify_int(elem, op, a, b)
        {
            return r;
        }
        let commutes = matches!(
            op,
            B::Add
                | B::Mul
                | B::And
                | B::Or
                | B::Xor
                | B::MinS
                | B::MaxS
                | B::MinU
                | B::MaxU
                | B::AbsDiffS
                | B::AbsDiffU
                | B::AddSatS
                | B::AddSatU
        );
        let (a, b) = if commutes { (a.min(b), a.max(b)) } else { (a, b) };
        self.add(Node::Bin { elem, op, a, b })
    }

    fn simplify_int(&mut self, elem: VecElem, op: VecBinOp, a: Id, b: Id) -> Option<Id> {
        use VecBinOp as B;
        let (ka, kb) = (self.as_konst(a), self.as_konst(b));
        if let Some(y) = kb
            && let Some(r) = self.map_consts(elem, a, |x| fold_bin(elem, op, x, y))
        {
            return Some(r);
        }
        if let Some(x) = ka
            && let Some(r) = self.map_consts(elem, b, |y| fold_bin(elem, op, x, y))
        {
            return Some(r);
        }
        // Two choices by the same condition, or by the order of the same two values.
        if let (Node::Select { mask, t, f, .. }, Node::Select { mask: m, t: u, f: g, .. }) = (self.at(a), self.at(b))
            && mask == m
            && let (Some(t), Some(f), Some(u), Some(g)) =
                (self.as_konst(t), self.as_konst(f), self.as_konst(u), self.as_konst(g))
            && let (Some(t), Some(f)) = (fold_bin(elem, op, t, u), fold_bin(elem, op, f, g))
        {
            let (t, f) = (self.konst(elem, t), self.konst(elem, f));
            return Some(self.select_raw(elem, mask, t, f));
        }
        if let Some(p) = self.pair(a, 3)
            && let (Some(x), Some(y)) = (self.tri_of(a, p), self.tri_of(b, p))
            && let [Some(l), Some(e), Some(g)] = std::array::from_fn(|i| fold_bin(elem, op, x[i], y[i]))
        {
            return Some(self.from_tri(elem, p, [l, e, g]));
        }
        let ones = lane_mask(elem);
        let sh = |k: u64| (k % elem.bits() as u64) as u8;
        match (op, ka, kb) {
            (B::Add | B::Or | B::Xor, Some(0), _) => return Some(b),
            (B::Add | B::Sub | B::Or | B::Xor, _, Some(0)) => return Some(a),
            (B::And, _, Some(k)) if k == ones => return Some(a),
            (B::And, Some(k), _) if k == ones => return Some(b),
            (B::And | B::Mul, _, Some(0)) => return Some(b),
            (B::And | B::Mul, Some(0), _) => return Some(a),
            (B::Xor, _, Some(k)) if k == ones => return Some(self.un(elem, VecUnOp::Not, a)),
            (B::Xor, Some(k), _) if k == ones => return Some(self.un(elem, VecUnOp::Not, b)),
            (B::Mul, _, Some(k)) if k.is_power_of_two() => {
                return Some(self.un(elem, VecUnOp::ShlImm(k.trailing_zeros() as u8), a));
            }
            (B::Mul, Some(k), _) if k.is_power_of_two() => {
                return Some(self.un(elem, VecUnOp::ShlImm(k.trailing_zeros() as u8), b));
            }
            (B::Shl, _, Some(k)) => return Some(self.un(elem, VecUnOp::ShlImm(sh(k)), a)),
            (B::LShr, _, Some(k)) => return Some(self.un(elem, VecUnOp::UShrImm(sh(k)), a)),
            (B::AShr, _, Some(k)) => return Some(self.un(elem, VecUnOp::SShrImm(sh(k)), a)),
            (B::And | B::Or | B::MinS | B::MinU | B::MaxS | B::MaxU, ..) if a == b => return Some(a),
            (B::Sub | B::Xor, ..) if a == b => return Some(self.konst(elem, 0)),
            _ => {}
        }
        if matches!(op, B::And | B::Or | B::Xor)
            && let (Some(x), Some(y)) = (self.as_bool(a), self.as_bool(b))
        {
            let m = match op {
                B::And => self.and(x, y),
                B::Or => self.or(x, y),
                _ => {
                    let (nx, ny) = (self.not(x), self.not(y));
                    let (l, r) = (self.and(x, ny), self.and(nx, y));
                    self.or(l, r)
                }
            };
            return Some(self.from_mask(elem, m));
        }
        // A product of numbers extended twice fits in the type between: (u8 as u32) * (u8 as u32) is a u16.
        if op == B::Mul
            && let (Node::Conv { from: h, op: o, a: x, .. }, Node::Conv { op: q, a: y, .. }) = (self.at(a), self.at(b))
            && o == q
            && matches!(o, Conv::ZExt | Conv::SExt)
            && let (Node::Conv { op: v, .. }, Node::Conv { op: w, .. }) = (self.at(x), self.at(y))
            && v == o
            && w == o
        {
            let n = self.bin(h, B::Mul, x, y);
            return Some(self.conv(h, elem, o, n));
        }
        // A value `&` all ones or zeros by a condition is a choice; `* 1` or `* 0` too.
        let unit = match op {
            B::And => ones,
            B::Mul => 1,
            _ => return None,
        };
        for (x, y) in [(a, b), (b, a)] {
            if let Node::Select { mask, t, f, .. } = self.at(y)
                && let (Some(t), Some(f)) = (self.as_konst(t), self.as_konst(f))
            {
                let zero = self.konst(elem, 0);
                if (t, f) == (unit, 0) {
                    return Some(self.select(elem, mask, x, zero));
                }
                if (t, f) == (0, unit) {
                    return Some(self.select(elem, mask, zero, x));
                }
            }
        }
        None
    }

    /// A conversion by one step.
    pub fn conv(&mut self, from: VecElem, to: VecElem, op: Conv, a: Id) -> Id {
        let fold = |x: u64| match op {
            Conv::ZExt | Conv::Trunc | Conv::Bits => Some(x),
            Conv::SExt => Some(sext(from, x) as u64),
            _ => None,
        };
        if let Some(r) = self.map_consts(to, a, fold) {
            return r;
        }
        match (op, self.at(a)) {
            // Truncation undoes an extension.
            (Conv::Trunc, Node::Conv { from: x, op: Conv::ZExt | Conv::SExt, a, .. }) if x == to => a,
            (Conv::Bits, Node::Conv { from: x, op: Conv::Bits, a, .. }) if x == to => a,
            (Conv::Bits, _) if from == to => a,
            // A recurrence is one modulo any smaller power of two as well.
            (Conv::Trunc, Node::Iv { iv, .. }) => self.add(Node::Iv { elem: to, iv }),
            // The low half of a lane-wise operation that has no carries from above.
            (Conv::Trunc, Node::Bin { op: o, a: x, b: y, .. })
                if matches!(
                    o,
                    VecBinOp::Add | VecBinOp::Sub | VecBinOp::Mul | VecBinOp::And | VecBinOp::Or | VecBinOp::Xor
                ) && self.cheap_low(x, to)
                    && self.cheap_low(y, to) =>
            {
                let (x, y) = (self.conv(from, to, op, x), self.conv(from, to, op, y));
                self.bin(to, o, x, y)
            }
            (Conv::Trunc, Node::Select { mask, t, f, .. }) if self.cheap_low(t, to) && self.cheap_low(f, to) => {
                let (t, f) = (self.conv(from, to, op, t), self.conv(from, to, op, f));
                self.select(to, mask, t, f)
            }
            _ => self.add(Node::Conv { from, to, op, a }),
        }
    }

    /// Whether the low half of `n` costs nothing: a constant or an extension.
    fn cheap_low(&self, n: Id, to: VecElem) -> bool {
        match self.at(n) {
            Node::Const { .. } => true,
            Node::Conv { from, op: Conv::ZExt | Conv::SExt, .. } => from == to,
            _ => false,
        }
    }

    /// Integer extension or truncation over any number of steps.
    pub fn resize(&mut self, a: Id, to: VecElem, signed: bool) -> Id {
        let mut a = a;
        loop {
            let from = self.elem(a).expect("a value");
            if from == to {
                return a;
            }
            a = if from.bits() < to.bits() {
                let next = from.widen().expect("a wider type exists");
                self.conv(from, next, if signed { Conv::SExt } else { Conv::ZExt }, a)
            } else {
                let next = match from {
                    VecElem::I64 => VecElem::I32,
                    VecElem::I32 => VecElem::I16,
                    _ => VecElem::I8,
                };
                self.conv(from, next, Conv::Trunc, a)
            };
        }
    }

    /// An upper bound of `n`'s lanes as unsigned numbers.
    pub fn umax(&self, n: Id) -> u64 {
        let all = self.elem(n).map_or(1, lane_mask);
        match self.at(n) {
            Node::Const { bits, .. } => bits,
            Node::Tri { vals, .. } => vals.into_iter().max().unwrap(),
            Node::Select { t, f, .. } => self.umax(t).max(self.umax(f)),
            Node::Conv { op: Conv::ZExt, a, .. } => self.umax(a),
            Node::Bin { op: VecBinOp::And | VecBinOp::MinU, a, b, .. } => self.umax(a).min(self.umax(b)),
            Node::Bin { op: VecBinOp::Add, a, b, .. } => match self.umax(a).checked_add(self.umax(b)) {
                Some(s) if s <= all => s,
                _ => all,
            },
            Node::Un { op: VecUnOp::UShrImm(k), a, .. } => self.umax(a) >> k,
            Node::Un { op: VecUnOp::Popcnt, .. } => 8,
            _ => all,
        }
    }
}

fn fold_un(e: VecElem, op: VecUnOp, x: u64) -> Option<u64> {
    if e.is_float() {
        return None;
    }
    Some(match op {
        VecUnOp::Neg => x.wrapping_neg(),
        VecUnOp::Not => !x,
        VecUnOp::Abs => sext(e, x).wrapping_abs() as u64,
        VecUnOp::ShlImm(k) => x << k,
        VecUnOp::UShrImm(k) => (x & lane_mask(e)) >> k,
        VecUnOp::SShrImm(k) => (sext(e, x) >> k) as u64,
        _ => return None,
    })
}

fn fold_bin(e: VecElem, op: VecBinOp, x: u64, y: u64) -> Option<u64> {
    use VecBinOp as B;
    let (x, y) = (x & lane_mask(e), y & lane_mask(e));
    let (sx, sy) = (sext(e, x), sext(e, y));
    let k = (y % e.bits() as u64) as u32;
    Some(match op {
        B::Add => x.wrapping_add(y),
        B::Sub => x.wrapping_sub(y),
        B::Mul => x.wrapping_mul(y),
        B::And => x & y,
        B::Or => x | y,
        B::Xor => x ^ y,
        B::MinS => sx.min(sy) as u64,
        B::MaxS => sx.max(sy) as u64,
        B::MinU => x.min(y),
        B::MaxU => x.max(y),
        B::Shl => x << k,
        B::LShr => x >> k,
        B::AShr => (sx >> k) as u64,
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn leaf(g: &mut Graph, elem: VecElem, v: u32) -> Id {
        g.add(Node::Splat { elem, val: Val(v) })
    }

    #[test]
    fn three_way_comparison_and_switch_become_a_maximum() {
        // `match a.cmp(&b)` as lowered: (a < b) - (b < a) + 1, a switch on it, a phi of -1, 0, 1, a sign test.
        let mut g = Graph::new();
        let e = VecElem::I8;
        let (x, m) = (leaf(&mut g, e, 1), leaf(&mut g, e, 2));
        let (lt, gt) = (g.cmp(e, Cmp::GtU, m, x), g.cmp(e, Cmp::GtU, x, m));
        let (lt, gt) = (g.from_mask(e, lt), g.from_mask(e, gt));
        let d = g.bin(e, VecBinOp::Sub, lt, gt);
        let one = g.konst(e, 1);
        let s = g.bin(e, VecBinOp::Add, d, one);
        let w = VecElem::I64;
        let mut phi = g.konst(w, 0);
        for (case, v) in [(0u64, u64::MAX), (1, 0), (2, 1)] {
            let k = g.konst(e, case);
            let hit = g.cmp(e, Cmp::Eq, s, k);
            let v = g.konst(w, v);
            phi = g.select(w, hit, v, phi);
        }
        let t = g.resize(phi, e, false);
        let zero = g.konst(e, 0);
        let c = g.cmp(e, Cmp::Gt, t, zero);
        let r = g.select(e, c, m, x);
        assert_eq!(g.at(r), Node::Bin { elem: e, op: VecBinOp::MaxU, a: x.min(m), b: x.max(m) });
    }

    #[test]
    fn conditions_through_integers_come_back_as_masks() {
        let mut g = Graph::new();
        let e = VecElem::I32;
        let (a, b) = (leaf(&mut g, e, 1), leaf(&mut g, e, 2));
        let c = g.cmp(e, Cmp::Eq, a, b);
        let i = g.from_mask(VecElem::I8, c);
        let w = g.resize(i, VecElem::I64, false);
        assert_eq!(w, g.from_mask(VecElem::I64, c));
        let zero = g.konst(VecElem::I64, 0);
        let eq0 = g.cmp(VecElem::I64, Cmp::Eq, w, zero);
        assert_eq!(eq0, g.not(c));
        let n = g.un(VecElem::I64, VecUnOp::Neg, w);
        let x = leaf(&mut g, VecElem::I64, 9);
        let masked = g.bin(VecElem::I64, VecBinOp::And, x, n);
        assert_eq!(masked, g.select(VecElem::I64, c, x, zero));
    }

    #[test]
    fn complementary_paths_join_to_the_condition_around_them() {
        let mut g = Graph::new();
        let e = VecElem::F32;
        let (a, b, c) = (leaf(&mut g, e, 1), leaf(&mut g, e, 2), leaf(&mut g, e, 3));
        let (p, q) = (g.cmp(e, Cmp::Gt, a, b), g.cmp(e, Cmp::Gt, b, c));
        let nq = g.not(q);
        assert!(matches!(g.at(nq), Node::Not(_)), "a floating-point comparison has no opposite");
        let (x, y) = (g.and(p, q), g.and(nq, p));
        assert_eq!(g.or(x, y), p);
        let np = g.not(p);
        assert_eq!(g.or(p, np), g.mask_const(true));
        assert_eq!(g.and(p, np), g.mask_const(false));
    }

    #[test]
    fn floating_point_choices_are_no_minimum() {
        let mut g = Graph::new();
        let e = VecElem::F64;
        let (a, b) = (leaf(&mut g, e, 1), leaf(&mut g, e, 2));
        let c = g.cmp(e, Cmp::Gt, a, b);
        let r = g.select(e, c, b, a);
        assert!(matches!(g.at(r), Node::Select { .. }));
    }

    /// Every simplification against plain evaluation, on random graphs over byte lanes.
    #[test]
    fn simplified_graphs_compute_the_same() {
        const N: usize = 8;
        const E: VecElem = VecElem::I8;
        const CMPS: [Cmp; 5] = [Cmp::Eq, Cmp::Gt, Cmp::Ge, Cmp::GtU, Cmp::GeU];
        const BINS: [VecBinOp; 10] = [
            VecBinOp::Add,
            VecBinOp::Sub,
            VecBinOp::And,
            VecBinOp::Or,
            VecBinOp::Xor,
            VecBinOp::Mul,
            VecBinOp::MinS,
            VecBinOp::MaxU,
            VecBinOp::LShr,
            VecBinOp::Shl,
        ];
        let ins: [[u64; N]; 2] = [[0, 1, 0x80, 0xFF, 7, 0x7F, 3, 0x81], [1, 1, 0x7F, 0, 9, 0x80, 2, 0x81]];
        let mut r = 0x1234_5678_9ABC_DEF1u64;
        let mut rnd = move |n: usize| {
            r ^= r << 13;
            r ^= r >> 7;
            r ^= r << 17;
            (r % n as u64) as usize
        };
        for _ in 0..5000 {
            let mut g = Graph::new();
            // Values and masks with what they must be on each input.
            let mut vals: Vec<(Id, [u64; N])> = vec![(leaf(&mut g, E, 0), ins[0]), (leaf(&mut g, E, 1), ins[1])];
            for k in [0u64, 1, 0xFF, 2] {
                vals.push((g.konst(E, k), [k; N]));
            }
            let mut masks: Vec<(Id, [bool; N])> = vec![(g.mask_const(true), [true; N])];
            for _ in 0..16 {
                let (x, y) = (vals[rnd(vals.len())], vals[rnd(vals.len())]);
                let (m, w) = (masks[rnd(masks.len())], masks[rnd(masks.len())]);
                match rnd(7) {
                    0 | 1 => {
                        let op = CMPS[rnd(5)];
                        masks.push((g.cmp(E, op, x.0, y.0), std::array::from_fn(|i| holds(op, x.1[i], y.1[i]))));
                    }
                    2 | 3 => {
                        let op = BINS[rnd(BINS.len())];
                        let v = std::array::from_fn(|i| fold_bin(E, op, x.1[i], y.1[i]).unwrap() & 0xFF);
                        vals.push((g.bin(E, op, x.0, y.0), v));
                    }
                    4 => {
                        let v = std::array::from_fn(|i| if m.1[i] { x.1[i] } else { y.1[i] });
                        vals.push((g.select(E, m.0, x.0, y.0), v));
                    }
                    5 => {
                        masks.push((g.and(m.0, w.0), std::array::from_fn(|i| m.1[i] && w.1[i])));
                        masks.push((g.or(m.0, w.0), std::array::from_fn(|i| m.1[i] || w.1[i])));
                    }
                    _ => {
                        masks.push((g.not(m.0), m.1.map(|b| !b)));
                        vals.push((g.from_mask(E, m.0), m.1.map(|b| b as u64)));
                        let wide = g.resize(x.0, VecElem::I32, true);
                        vals.push((g.resize(wide, E, false), x.1));
                    }
                }
            }
            for i in 0..N {
                let ev = Eval { g: &g, ins: [ins[0][i], ins[1][i]] };
                for (id, want) in &vals {
                    assert_eq!(ev.val(*id) & 0xFF, want[i], "node {id} of {:?}", g.nodes);
                    assert!(ev.val(*id) <= g.umax(*id), "bound of node {id} of {:?}", g.nodes);
                }
                for (id, want) in &masks {
                    assert_eq!(ev.mask(*id), want[i], "mask {id} of {:?}", g.nodes);
                }
            }
        }
    }

    fn holds(op: Cmp, x: u64, y: u64) -> bool {
        let (sx, sy) = (x as i8, y as i8);
        match op {
            Cmp::Eq => x == y,
            Cmp::Gt => sx > sy,
            Cmp::Ge => sx >= sy,
            Cmp::GtU => x > y,
            Cmp::GeU => x >= y,
        }
    }

    struct Eval<'a> {
        g: &'a Graph,
        ins: [u64; 2],
    }

    impl Eval<'_> {
        fn val(&self, n: Id) -> u64 {
            let m = |e| lane_mask(e);
            match self.g.at(n) {
                Node::Splat { val, .. } => self.ins[val.index()],
                Node::Const { bits, .. } => bits,
                Node::Un { elem, op, a } => fold_un(elem, op, self.val(a)).unwrap() & m(elem),
                Node::Bin { elem, op, a, b } => fold_bin(elem, op, self.val(a), self.val(b)).unwrap() & m(elem),
                Node::Select { mask, t, f, .. } => self.val(if self.mask(mask) { t } else { f }),
                Node::Conv { from, to, op: Conv::SExt, a } => sext(from, self.val(a)) as u64 & m(to),
                Node::Conv { to, a, .. } => self.val(a) & m(to),
                Node::Tri { a, b, signed, vals, .. } => {
                    let (x, y) = (self.val(a), self.val(b));
                    let o = if signed { (x as i8).cmp(&(y as i8)) } else { x.cmp(&y) };
                    vals[(o as i8 + 1) as usize]
                }
                n => panic!("{n:?}"),
            }
        }

        fn mask(&self, n: Id) -> bool {
            match self.g.at(n) {
                Node::True => true,
                Node::False => false,
                Node::Not(a) => !self.mask(a),
                Node::And(a, b) => self.mask(a) && self.mask(b),
                Node::Or(a, b) => self.mask(a) || self.mask(b),
                Node::Cmp { elem: VecElem::I8, op, a, b } => holds(op, self.val(a), self.val(b)),
                n => panic!("{n:?}"),
            }
        }
    }
}
