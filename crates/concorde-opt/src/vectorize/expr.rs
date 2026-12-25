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
    /// A scalar from outside the loop, its low bits if it is wider than the lanes.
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
    /// The lanes of loaded bundle `bundle` of the plan as they lie in memory: part `k` is its `k`-th vector.
    Raw {
        elem: VecElem,
        bundle: u32,
    },
    /// Constants for the lanes in the order of memory, which start over after `n`.
    Cycle {
        elem: VecElem,
        n: u8,
        vals: [u64; 4],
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
    /// [`Graph::umax`] of each node.
    max: Vec<u64>,
    ids: FxMap<Node, Id>,
}

pub const fn lane_mask(e: VecElem) -> u64 {
    u64::MAX >> (64 - e.bits())
}

pub fn sext(e: VecElem, v: u64) -> i64 {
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
        Graph { nodes: Vec::new(), acc: Vec::new(), max: Vec::new(), ids: FxMap::default() }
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
        let max = self.bound(id);
        self.max.push(max);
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
            | Node::Raw { elem, .. }
            | Node::Cycle { elem, .. }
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

    fn three_way(&mut self, elem: VecElem, p: Pair, vals: [u64; 3]) -> Id {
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
        let (mask, t, f) = (self.three_way_mask(p, v.map(|x| x == t)), self.konst(elem, t), self.konst(elem, f));
        self.select_raw(elem, mask, t, f)
    }

    fn three_way_mask(&mut self, (a, b, signed): Pair, m: [bool; 3]) -> Id {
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
        Some(self.three_way_mask(p, std::array::from_fn(|i| if or { x[i] || y[i] } else { x[i] && y[i] })))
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
                    return self.three_way_mask((a, b, signed), r);
                }
            }
            if let Some((from, op2, x, y)) = self.both_narrow(a, b) {
                // Zero-extended values are not negative; a sign extension keeps the unsigned order as well.
                let op = match op {
                    Cmp::Gt if op2 == Conv::ZExt => Cmp::GtU,
                    Cmp::Ge if op2 == Conv::ZExt => Cmp::GeU,
                    op => op,
                };
                return self.cmp(from, op, x, y);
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

    /// Both values are the same extension of values of a narrower type (a constant may be written as one).
    fn both_narrow(&mut self, a: Id, b: Id) -> Option<(VecElem, Conv, Id, Id)> {
        let ext = |s: &Self, n| match s.at(n) {
            Node::Conv { from, op: op @ (Conv::ZExt | Conv::SExt), a, .. } => Some((from, op, a)),
            _ => None,
        };
        let (from, op, _) = ext(self, a).or_else(|| ext(self, b))?;
        let wide = self.elem(a)?;
        let one = |s: &mut Self, n| match (ext(s, n), s.as_konst(n)) {
            (Some((f, o, x)), _) if (f, o) == (from, op) => Some(x),
            (None, Some(k)) => {
                let back = if op == Conv::SExt { sext(from, k) as u64 } else { k & lane_mask(from) };
                (back & lane_mask(wide) == k).then(|| s.konst(from, k))
            }
            _ => None,
        };
        Some((from, op, one(self, a)?, one(self, b)?))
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
        // Collapse nested selects that share an arm (e.g. short-circuit `a && b && c` / `a || b`):
        // `m2 ? (m1 ? x : f) : f` -> `(m2 & m1) ? x : f`, `m2 ? t : (m1 ? t : y)` -> `(m2 | m1) ? t : y`.
        if let Node::Select { mask: m1, t: x, f: y, .. } = self.at(t) {
            if y == f {
                let m = self.and(mask, m1);
                return self.select(elem, m, x, f);
            }
            if x == f {
                let n1 = self.not(m1);
                let m = self.and(mask, n1);
                return self.select(elem, m, y, f);
            }
        }
        if let Node::Select { mask: m1, t: x, f: y, .. } = self.at(f) {
            if x == t {
                let m = self.or(mask, m1);
                return self.select(elem, m, t, y);
            }
            if y == t {
                let n1 = self.not(m1);
                let m = self.or(mask, n1);
                return self.select(elem, m, t, x);
            }
        }
        // Unsigned saturating add/sub:
        // `(a + b) <u a ? MAX : a + b` -> `AddSatU(a, b)`, `a <u b ? 0 : a - b` -> `SubSatU(a, b)`.
        if !elem.is_float()
            && let Node::Cmp { elem: e, op: Cmp::GtU, a, b } = self.at(mask)
            && e == elem
        {
            if self.as_konst(t) == Some(lane_mask(elem))
                && let Node::Bin { elem: be, op: VecBinOp::Add, a: x, b: y } = self.at(f)
                && be == elem
                && b == f
                && (a == x || a == y)
            {
                return self.bin(elem, VecBinOp::AddSatU, x, y);
            }
            if self.as_konst(t) == Some(0)
                && let Node::Bin { elem: be, op: VecBinOp::Sub, a: x, b: y } = self.at(f)
                && be == elem
                && a == y
                && b == x
            {
                return self.bin(elem, VecBinOp::SubSatU, x, y);
            }
        }
        if let Some(p) = self.pair(mask, 4)
            && let (Some(m), Some(x), Some(y)) = (self.mask_tri(mask, p), self.tri_of(t, p), self.tri_of(f, p))
        {
            return self.three_way(elem, p, std::array::from_fn(|i| if m[i] { x[i] } else { y[i] }));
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
        if let Some(r) = self.abs_of_choice(elem, mask, t, f) {
            return r;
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
        let (from, op, t, f) = self.both_narrow(t, f)?;
        let n = self.select(from, mask, t, f);
        Some(self.conv(from, elem, op, n))
    }

    /// `x < 0 ? -x : x` and `a > b ? a - b : b - a` of integers.
    fn abs_of_choice(&mut self, elem: VecElem, mask: Id, t: Id, f: Id) -> Option<Id> {
        let Node::Cmp { elem: e, op, a, b } = self.at(mask) else { return None };
        if e.is_float() || e != elem || op == Cmp::Eq {
            return None;
        }
        let signed = matches!(op, Cmp::Gt | Cmp::Ge);
        let is = |s: &Self, n: Id, op, x, y| s.at(n) == Node::Bin { elem, op, a: x, b: y };
        if is(self, t, VecBinOp::Sub, a, b) && is(self, f, VecBinOp::Sub, b, a) {
            return Some(self.bin(elem, if signed { VecBinOp::AbsDiffS } else { VecBinOp::AbsDiffU }, a, b));
        }
        let neg = |x| Node::Un { elem, op: VecUnOp::Neg, a: x };
        // For 0 itself both arms agree, so 0 may be on either side; `x > -1` is `x >= 0`.
        let below = |s: &Self, x: Id| {
            a == x && (s.as_konst(b) == Some(0) || op == Cmp::Gt && s.as_konst(b) == Some(lane_mask(e)))
        };
        let x = if self.at(t) == neg(f) && self.as_konst(a) == Some(0) && b == f {
            f
        } else if self.at(f) == neg(t) && below(self, t) {
            t
        } else {
            return None;
        };
        signed.then(|| self.un(elem, VecUnOp::Abs, x))
    }

    pub fn un(&mut self, elem: VecElem, op: VecUnOp, a: Id) -> Id {
        if let Some(r) = self.map_consts(elem, a, |x| fold_un(elem, op, x)) {
            return r;
        }
        match (op, self.at(a)) {
            (VecUnOp::Neg | VecUnOp::Not, Node::Un { op: o, a: x, .. }) if o == op => x,
            (VecUnOp::ShlImm(0) | VecUnOp::UShrImm(0) | VecUnOp::SShrImm(0), _) => a,
            // The sign bit of a zero-extended value is clear.
            (VecUnOp::SShrImm(k), Node::Conv { op: Conv::ZExt, .. }) => self.un(elem, VecUnOp::UShrImm(k), a),
            (VecUnOp::UShrImm(k), Node::Conv { op: o @ Conv::ZExt, from, a: x, .. })
            | (VecUnOp::SShrImm(k), Node::Conv { op: o @ Conv::SExt, from, a: x, .. })
                if (k as u32) < from.bits() =>
            {
                let n = self.un(from, op, x);
                self.conv(from, elem, o, n)
            }
            // |a - b| of extended values fits in the narrow type as an unsigned number.
            (VecUnOp::Abs, Node::Bin { op: VecBinOp::Sub, a: x, b: y, .. }) if self.narrow_operands(x, y).is_some() => {
                let (from, o, x, y) = self.both_narrow(x, y).expect("just seen");
                let d = if o == Conv::SExt { VecBinOp::AbsDiffS } else { VecBinOp::AbsDiffU };
                let n = self.bin(from, d, x, y);
                self.conv(from, elem, Conv::ZExt, n)
            }
            _ => self.add(Node::Un { elem, op, a }),
        }
    }

    fn narrow_operands(&mut self, a: Id, b: Id) -> Option<()> {
        self.both_narrow(a, b).map(|_| ())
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
                Some(self.three_way(to, (a, b, signed), v))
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
            return Some(self.three_way(elem, p, [l, e, g]));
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
            // The difference of extended values fits in the narrow type as an unsigned number.
            (B::AbsDiffS | B::AbsDiffU, ..) => match self.both_narrow(a, b) {
                Some((from, Conv::ZExt, x, y)) => {
                    let n = self.bin(from, B::AbsDiffU, x, y);
                    return Some(self.conv(from, elem, Conv::ZExt, n));
                }
                Some((from, _, x, y)) if op == B::AbsDiffS => {
                    let n = self.bin(from, op, x, y);
                    return Some(self.conv(from, elem, Conv::ZExt, n));
                }
                _ => {}
            },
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
        if let Some(r) = self.bin_narrow(elem, op, a, b) {
            return Some(r);
        }
        if let Some(r) = self.clamped_float(elem, op, a, b) {
            return Some(r);
        }
        // A product of numbers extended twice fits in the type between:
        // - `(u8 as u32) * (u8 as u32)` -> `ZExt(u16)`, `(i8 as i32) * (i8 as i32)` -> `SExt(i16)`
        // - mixed-sign `(u8 as i32) * (i8 as i32)` -> `SExt(i16)` ([-32640, 32385] fits in i16!)
        // - `(u16 as i64) * (i16 as i64)` -> `SExt(i32)` ([-2147450880, 2147385345] fits in i32!)
        // - double-extended operand * constant fitting in the original narrow width!
        if op == B::Mul
            && let Some((h, q_narrow)) = match elem {
                VecElem::I32 => Some((VecElem::I16, VecElem::I8)),
                VecElem::I64 => Some((VecElem::I32, VecElem::I16)),
                _ => None,
            }
        {
            let ext_from = |s: &Self, id: Id| match s.at(id) {
                Node::Conv { from, op: o @ (Conv::ZExt | Conv::SExt), a: inner, .. } if from == h => {
                    match s.at(inner) {
                        // `SExt(ZExt(u8 -> i16) -> i32)` is identical to `ZExt(u8 -> i32)` since the sign bit is 0.
                        Node::Conv { from: f2, op: o2 @ (Conv::ZExt | Conv::SExt), .. }
                            if f2 == q_narrow && (o2 == o || o2 == Conv::ZExt) =>
                        {
                            Some((o2, inner))
                        }
                        _ => None,
                    }
                }
                _ => None,
            };
            let const_fits = |k: u64, o: Conv| {
                let back = if o == Conv::SExt { sext(q_narrow, k) as u64 } else { k & lane_mask(q_narrow) };
                back & lane_mask(elem) == k
            };
            let pair = match (ext_from(self, a), ext_from(self, b)) {
                (Some((o1, x)), Some((o2, y))) => {
                    let out_ext = if o1 == Conv::SExt || o2 == Conv::SExt { Conv::SExt } else { Conv::ZExt };
                    Some((out_ext, x, y))
                }
                (Some((o, x)), None) if kb.is_some_and(|k| const_fits(k, o)) => {
                    let y = self.konst(h, kb.unwrap());
                    Some((o, x, y))
                }
                (None, Some((o, y))) if ka.is_some_and(|k| const_fits(k, o)) => {
                    let x = self.konst(h, ka.unwrap());
                    Some((o, x, y))
                }
                _ => None,
            };
            if let Some((out_ext, x, y)) = pair {
                let n = self.bin(h, B::Mul, x, y);
                return Some(self.conv(h, elem, out_ext, n));
            }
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

    /// The operation on narrower values, extended afterwards, where that gives the same.
    fn bin_narrow(&mut self, elem: VecElem, op: VecBinOp, a: Id, b: Id) -> Option<Id> {
        use VecBinOp as B;
        if !matches!(op, B::Add | B::Mul | B::And | B::Or | B::Xor | B::MinS | B::MaxS | B::MinU | B::MaxU | B::Sub) {
            return None;
        }
        let (from, ext, x, y) = self.both_narrow(a, b)?;
        let zero = ext == Conv::ZExt;
        let fits = |r: Option<u64>| r.is_some_and(|r| r <= lane_mask(from));
        let op = match op {
            B::And | B::Or | B::Xor | B::MinU | B::MaxU => op,
            B::MinS if zero => B::MinU,
            B::MaxS if zero => B::MaxU,
            B::MinS | B::MaxS => op,
            B::Add if zero && fits(self.umax(x).checked_add(self.umax(y))) => op,
            B::Mul if zero && fits(self.umax(x).checked_mul(self.umax(y))) => op,
            _ => return None,
        };
        let n = self.bin(from, op, x, y);
        Some(self.conv(from, elem, ext, n))
    }

    /// `f32 as u8` is a conversion to 64 bits, clamped to what a byte holds. What is clamped to a range that 32 bits
    /// have may as well be converted to those: both conversions stop at the end of their own range.
    fn clamped_float(&mut self, elem: VecElem, op: VecBinOp, a: Id, b: Id) -> Option<Id> {
        use VecBinOp as B;
        if elem != VecElem::I64 {
            return None;
        }
        let single = |g: &Graph, n: Id, signed: bool| match g.at(n) {
            Node::Conv { from: VecElem::F64, op, a, .. }
                if op == if signed { Conv::FltToIntS } else { Conv::FltToIntU } =>
            {
                match g.at(a) {
                    Node::Conv { op: Conv::FExt, a, .. } => Some(a),
                    _ => None,
                }
            }
            _ => None,
        };
        let (n, k) = match (self.as_konst(a), self.as_konst(b)) {
            (None, Some(k)) => (a, k),
            (Some(k), None) => (b, k),
            _ => return None,
        };
        let (small, int) = (VecElem::I32, |k: u64| k as i64 == k as i64 as i32 as i64);
        if op == B::MinU && k <= u32::MAX as u64 {
            let x = single(self, n, false)?;
            let (x, k) = (self.conv(VecElem::F32, small, Conv::FltToIntU, x), self.konst(small, k));
            let r = self.bin(small, B::MinU, x, k);
            return Some(self.conv(small, elem, Conv::ZExt, r));
        }
        // From both sides, in either order.
        let other = match op {
            B::MinS => B::MaxS,
            B::MaxS => B::MinS,
            _ => return None,
        };
        let Node::Bin { op: inner, a, b, .. } = self.at(n) else { return None };
        let (n, j) = match (self.as_konst(a), self.as_konst(b)) {
            (None, Some(j)) => (a, j),
            (Some(j), None) => (b, j),
            _ => return None,
        };
        if inner != other || !int(k) || !int(j) {
            return None;
        }
        let x = single(self, n, true)?;
        let x = self.conv(VecElem::F32, small, Conv::FltToIntS, x);
        let (j, k) = (self.konst(small, j & u32::MAX as u64), self.konst(small, k & u32::MAX as u64));
        let r = self.bin(small, inner, x, j);
        let r = self.bin(small, op, r, k);
        Some(self.conv(small, elem, Conv::SExt, r))
    }

    /// The low half of `n` as an operation on `to` lanes, if every value it starts from is an extension or a constant.
    pub fn low(&mut self, n: Id, to: VecElem, depth: u32) -> Option<Id> {
        use VecBinOp as B;
        use VecUnOp as U;
        let from = self.elem(n)?;
        let depth = depth.checked_sub(1)?;
        Some(match self.at(n) {
            Node::Const { bits, .. } => self.konst(to, bits),
            Node::Iv { iv, .. } => self.add(Node::Iv { elem: to, iv }),
            Node::Splat { val, .. } => self.add(Node::Splat { elem: to, val }),
            Node::Conv { op: Conv::ZExt | Conv::SExt, a, .. } => a,
            Node::Bin { op: op @ (B::Add | B::Sub | B::Mul | B::And | B::Or | B::Xor), a, b, .. } => {
                let (a, b) = (self.low(a, to, depth)?, self.low(b, to, depth)?);
                self.bin(to, op, a, b)
            }
            Node::Bin { op: op @ (B::MinU | B::MaxU), a, b, .. } if self.umax(a).max(self.umax(b)) <= lane_mask(to) => {
                let (a, b) = (self.low(a, to, depth)?, self.low(b, to, depth)?);
                self.bin(to, op, a, b)
            }
            Node::Un { op: op @ (U::Neg | U::Not), a, .. } => {
                let a = self.low(a, to, depth)?;
                self.un(to, op, a)
            }
            Node::Un { op: U::ShlImm(k), a, .. } => {
                if k as u32 >= to.bits() {
                    return Some(self.konst(to, 0));
                }
                let a = self.low(a, to, depth)?;
                self.un(to, U::ShlImm(k), a)
            }
            Node::Un { op: U::UShrImm(k), a, .. } if self.umax(a) <= lane_mask(to) => {
                if k as u32 >= to.bits() {
                    return Some(self.konst(to, 0));
                }
                let a = self.low(a, to, depth)?;
                self.un(to, U::UShrImm(k), a)
            }
            Node::Select { mask, t, f, .. } if !from.is_float() => {
                let (t, f) = (self.low(t, to, depth)?, self.low(f, to, depth)?);
                self.select(to, mask, t, f)
            }
            _ => return None,
        })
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
            (Conv::Trunc, _) => self.low(a, to, 8).unwrap_or_else(|| self.add(Node::Conv { from, to, op, a })),
            // Zero-extended once, the sign bit is clear.
            (Conv::SExt, Node::Conv { op: Conv::ZExt, .. }) => self.conv(from, to, Conv::ZExt, a),
            _ => self.add(Node::Conv { from, to, op, a }),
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
        self.max[n as usize]
    }

    fn bound(&self, n: Id) -> u64 {
        use VecBinOp as B;
        let all = self.elem(n).map_or(1, lane_mask);
        let within = |x: Option<u64>| x.filter(|&x| x <= all).unwrap_or(all);
        let max = |n: Id| self.umax(n);
        match self.at(n) {
            Node::Const { bits, .. } => bits,
            Node::Tri { vals, .. } => vals.into_iter().max().unwrap(),
            Node::Cycle { n, vals, .. } => vals[..n as usize].iter().copied().max().unwrap(),
            Node::Select { t, f, .. } => max(t).max(max(f)),
            Node::Conv { op: Conv::ZExt, a, .. } => max(a),
            Node::Conv { op: Conv::Trunc, a, .. } => within(Some(max(a))),
            Node::Bin { op: B::And | B::MinU, a, b, .. } => max(a).min(max(b)),
            Node::Bin { op: B::MaxU, a, b, .. } => max(a).max(max(b)),
            Node::Bin { op: B::Add, a, b, .. } => within(max(a).checked_add(max(b))),
            Node::Bin { op: B::Mul, a, b, .. } => within(max(a).checked_mul(max(b))),
            Node::Un { op: VecUnOp::ShlImm(k), a, .. } => within(max(a).checked_mul(1 << k)),
            Node::Un { op: VecUnOp::UShrImm(k), a, .. } => max(a) >> k,
            Node::Un { elem, op: VecUnOp::Popcnt, .. } => elem.bits() as u64,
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
        VecUnOp::Popcnt => (x & lane_mask(e)).count_ones() as u64,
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
        B::AbsDiffU => x.abs_diff(y),
        B::AbsDiffS => sx.abs_diff(sy),
        _ => return None,
    })
}

#[cfg(test)]
pub mod tests {
    use super::*;

    pub fn leaf(g: &mut Graph, elem: VecElem, v: u32) -> Id {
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

    /// Every simplification against plain evaluation, on random graphs over lanes of 8, 16 and 32 bits.
    #[test]
    fn simplified_graphs_compute_the_same() {
        const N: usize = 8;
        const TYPES: [VecElem; 3] = [VecElem::I8, VecElem::I16, VecElem::I32];
        const CMPS: [Cmp; 5] = [Cmp::Eq, Cmp::Gt, Cmp::Ge, Cmp::GtU, Cmp::GeU];
        use VecBinOp as B;
        const BINS: [B; 17] = [
            B::Add,
            B::Sub,
            B::And,
            B::Or,
            B::Xor,
            B::Mul,
            B::MinS,
            B::MaxS,
            B::MinU,
            B::MaxU,
            B::LShr,
            B::Shl,
            B::AShr,
            B::Sub,
            B::Add,
            B::AbsDiffS,
            B::AbsDiffU,
        ];
        let mut r = 0x1234_5678_9ABC_DEF1u64;
        let mut rnd = move |n: usize| {
            r ^= r << 13;
            r ^= r >> 7;
            r ^= r << 17;
            (r % n as u64) as usize
        };
        for _ in 0..20_000 {
            let mut g = Graph::new();
            let edge = [0, 1, 0x80, 0xFF, 0x7F, 0x8000, 0xFFFF, 0x7FFF, 0x8000_0000, 0xFFFF_FFFF, 3, 0xFF80];
            let ins: [[u64; N]; 3] = std::array::from_fn(|_| std::array::from_fn(|_| edge[rnd(12)] + rnd(2) as u64));
            // Values and masks with what they must be on each input.
            let mut vals: Vec<(Id, VecElem, [u64; N])> = Vec::new();
            for (i, x) in ins.iter().enumerate() {
                let e = if i == 0 { VecElem::I8 } else { TYPES[rnd(3)] };
                vals.push((leaf(&mut g, e, i as u32), e, x.map(|x| x & lane_mask(e))));
            }
            let mut masks: Vec<(Id, [bool; N])> = vec![(g.mask_const(true), [true; N])];
            for _ in 0..14 {
                let x = vals[rnd(vals.len())];
                let e = x.1;
                // Another value of the type, often a constant.
                let same: Vec<_> = vals.iter().filter(|v| v.1 == e).copied().collect();
                let y = if rnd(3) == 0 {
                    let k = [0, 1, 2, 5, 8, 0xFF, u64::MAX, 100, 0x7F, 0x80][rnd(10)] & lane_mask(e);
                    (g.konst(e, k), e, [k; N])
                } else {
                    same[rnd(same.len())]
                };
                let (m, w) = (masks[rnd(masks.len())], masks[rnd(masks.len())]);
                match rnd(12) {
                    0..=2 => {
                        let op = CMPS[rnd(5)];
                        masks.push((g.cmp(e, op, x.0, y.0), std::array::from_fn(|i| holds(e, op, x.2[i], y.2[i]))));
                    }
                    3 | 4 => {
                        let op = BINS[rnd(BINS.len())];
                        let v = std::array::from_fn(|i| fold_bin(e, op, x.2[i], y.2[i]).unwrap() & lane_mask(e));
                        vals.push((g.bin(e, op, x.0, y.0), e, v));
                    }
                    5 => {
                        let v = std::array::from_fn(|i| if m.1[i] { x.2[i] } else { y.2[i] });
                        vals.push((g.select(e, m.0, x.0, y.0), e, v));
                    }
                    6 => {
                        masks.push((g.and(m.0, w.0), std::array::from_fn(|i| m.1[i] && w.1[i])));
                        masks.push((g.or(m.0, w.0), std::array::from_fn(|i| m.1[i] || w.1[i])));
                    }
                    7 => {
                        masks.push((g.not(m.0), m.1.map(|b| !b)));
                        vals.push((g.from_mask(e, m.0), e, m.1.map(|b| b as u64)));
                    }
                    8 => {
                        // |x|, |x - y| as `abs_diff` and as a difference of wider numbers.
                        let zero = g.konst(e, 0);
                        let (n, c) = (g.un(e, VecUnOp::Neg, x.0), g.cmp(e, Cmp::Gt, zero, x.0));
                        vals.push((
                            g.select(e, c, n, x.0),
                            e,
                            x.2.map(|x| fold_un(e, VecUnOp::Abs, x).unwrap() & lane_mask(e)),
                        ));
                        let signed = rnd(2) == 0;
                        let (op, d) = if signed { (Cmp::Ge, B::AbsDiffS) } else { (Cmp::GtU, B::AbsDiffU) };
                        let want = std::array::from_fn(|i| fold_bin(e, d, x.2[i], y.2[i]).unwrap() & lane_mask(e));
                        let (c, p, q) =
                            (g.cmp(e, op, x.0, y.0), g.bin(e, B::Sub, x.0, y.0), g.bin(e, B::Sub, y.0, x.0));
                        vals.push((g.select(e, c, p, q), e, want));
                        for w in TYPES.into_iter().filter(|w| w.bits() > e.bits()) {
                            let (a, b) = (g.resize(x.0, w, signed), g.resize(y.0, w, signed));
                            let d = g.bin(w, B::Sub, a, b);
                            vals.push((g.un(w, VecUnOp::Abs, d), w, want));
                        }
                    }
                    9 => {
                        let k = rnd(e.bits() as usize) as u8;
                        use VecUnOp as U;
                        let op = [U::ShlImm(k), U::UShrImm(k), U::SShrImm(k), U::Not, U::Popcnt][rnd(5)];
                        vals.push((g.un(e, op, x.0), e, x.2.map(|x| fold_un(e, op, x).unwrap() & lane_mask(e))));
                    }
                    _ => {
                        let (to, signed) = (TYPES[rnd(3)], rnd(2) == 0);
                        let v = x.2.map(|x| if signed { sext(e, x) as u64 } else { x } & lane_mask(to));
                        vals.push((g.resize(x.0, to, signed), to, v));
                    }
                }
            }
            for i in 0..N {
                let ev = Eval { g: &g, ins: ins.map(|x| x[i]) };
                for (id, e, want) in &vals {
                    assert_eq!(g.elem(*id), Some(*e), "node {id} of {:?}", g.nodes);
                    assert_eq!(ev.val(*id), want[i], "node {id} of {:?}", g.nodes);
                    assert!(ev.val(*id) <= g.umax(*id), "bound of node {id} of {:?}", g.nodes);
                }
                for (id, want) in &masks {
                    assert_eq!(ev.mask(*id), want[i], "mask {id} of {:?}", g.nodes);
                }
            }
        }
    }

    #[test]
    fn differences_of_bytes_are_bytes() {
        // |a - b| in `u32`: one operation on bytes, extended afterwards.
        let (e, w) = (VecElem::I8, VecElem::I32);
        for signed in [false, true] {
            let mut g = Graph::new();
            let (a, b) = (leaf(&mut g, e, 0), leaf(&mut g, e, 1));
            let (x, y) = (g.resize(a, w, signed), g.resize(b, w, signed));
            let d = g.bin(w, VecBinOp::Sub, x, y);
            let r = g.un(w, VecUnOp::Abs, d);
            let op = if signed { VecBinOp::AbsDiffS } else { VecBinOp::AbsDiffU };
            let narrow = g.bin(e, op, a, b);
            assert_eq!(r, g.resize(narrow, w, false));
        }
        // As unsigned numbers, two values with their signs extended may be far apart.
        let mut g = Graph::new();
        let (a, b) = (leaf(&mut g, e, 0), leaf(&mut g, e, 1));
        let (x, y) = (g.resize(a, w, true), g.resize(b, w, true));
        let r = g.bin(w, VecBinOp::AbsDiffU, x, y);
        assert!(matches!(g.at(r), Node::Bin { op: VecBinOp::AbsDiffU, elem: VecElem::I32, .. }), "{:?}", g.at(r));
    }

    #[test]
    fn arithmetic_on_extended_values_is_done_narrow() {
        // (r * 77 + g * 150 + b * 29) >> 8 of bytes, in `u32`: sixteen bits are enough, and the result is a byte.
        let mut g = Graph::new();
        let (e, h, w) = (VecElem::I8, VecElem::I16, VecElem::I32);
        let mut sum = g.konst(w, 0);
        for (i, k) in [77, 150, 29].into_iter().enumerate() {
            let c = leaf(&mut g, e, i as u32);
            let (c, k) = (g.resize(c, w, false), g.konst(w, k));
            let p = g.bin(w, VecBinOp::Mul, c, k);
            sum = g.bin(w, VecBinOp::Add, sum, p);
        }
        let s = g.un(w, VecUnOp::UShrImm(8), sum);
        let r = g.resize(s, e, false);
        let Node::Conv { from, to, op: Conv::Trunc, a } = g.at(r) else { panic!("{:?}", g.at(r)) };
        assert_eq!((from, to), (h, e));
        assert!(matches!(g.at(a), Node::Un { elem, op: VecUnOp::UShrImm(8), .. } if elem == h));
    }

    fn holds(e: VecElem, op: Cmp, x: u64, y: u64) -> bool {
        let (sx, sy) = (sext(e, x), sext(e, y));
        match op {
            Cmp::Eq => x == y,
            Cmp::Gt => sx > sy,
            Cmp::Ge => sx >= sy,
            Cmp::GtU => x > y,
            Cmp::GeU => x >= y,
        }
    }

    pub struct Eval<'a> {
        pub g: &'a Graph,
        pub ins: [u64; 3],
    }

    impl Eval<'_> {
        pub fn val(&self, n: Id) -> u64 {
            let m = |e| lane_mask(e);
            match self.g.at(n) {
                Node::Splat { elem, val } => self.ins[val.index()] & m(elem),
                Node::Const { bits, .. } => bits,
                Node::Un { elem, op, a } => fold_un(elem, op, self.val(a)).unwrap() & m(elem),
                Node::Bin { elem, op, a, b } => fold_bin(elem, op, self.val(a), self.val(b)).unwrap() & m(elem),
                Node::Select { mask, t, f, .. } => self.val(if self.mask(mask) { t } else { f }),
                Node::Conv { from, to, op: Conv::SExt, a } => sext(from, self.val(a)) as u64 & m(to),
                Node::Conv { to, a, .. } => self.val(a) & m(to),
                Node::Tri { a, b, signed, vals, .. } => {
                    let e = self.g.elem(a).unwrap();
                    let (x, y) = (self.val(a), self.val(b));
                    let o = if signed { sext(e, x).cmp(&sext(e, y)) } else { x.cmp(&y) };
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
                Node::Cmp { elem, op, a, b } => holds(elem, op, self.val(a), self.val(b)),
                n => panic!("{n:?}"),
            }
        }
    }
}
