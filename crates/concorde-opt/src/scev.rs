//! Scalar evolution: what a value is on iteration `n` of a loop, and how often the loop runs.
//!
//! [`Scev`] answers for one loop of a [`LoopForest`]:
//! - [`Scev::rec`]: a value as `{start, +, step}`, i.e. `start + n * step` on iteration `n` (from 0). Start and step are
//!   [`Lin`]s, linear combinations of values defined outside the loop; a step of 0 is a loop invariant.
//! - [`Scev::exits`]: for the exit tests that run on every iteration, how often each lets the loop go on ([`Count`]).
//!   [`Scev::trip`] is the count of a loop's only exit.
//! - [`emit`] computes a [`Lin`], [`emit_count`] a [`Count`], as instructions for a preheader.
//!
//! All arithmetic is modulo 2^bits of the type, as the instructions compute it, so a `Rec` is exact without any
//! no-wrap assumption; [`Rec::nuw`]/[`Rec::nsw`] say when the sequence also never wraps (needed to look through
//! extensions and to order two iterations). Analyses only read the function: rebuild [`Defs`] and `Scev` after changing it.
//!
//! ```text
//! let (dom, preds) = DomTree::compute_with_preds(f);
//! let forest = LoopForest::build(f, &dom, &preds);
//! let defs = Defs::new(f);
//! let mut se = Scev::new(f, &dom, &forest, &defs, l);
//! if let Some(t) = se.trip() { .. }           // t.konst, or emit_count(..) in the preheader
//! if let Some(r) = se.rec(ptr) { .. }         // r.step.konst() == Some(8): consecutive 8-byte elements
//! ```

use concorde_cpu::FxMap;

use crate::ir::{BlockId, DomTree, ICmpOp, Inst, IntBinOp, OvfOp, Phi, SsaFn, Terminator, Ty, Val};
use crate::loops::LoopForest;

// ── Definitions ──────────────────────────────────────────────────────────────────────────────────────────

const PHI: u32 = 1 << 31;

/// Where every value is defined. Valid until an instruction moves: what is asked for after that is not found.
pub struct Defs {
    at: Vec<(u32, u32)>,
    /// How many edges lead to each block.
    ways_in: Vec<u32>,
}

impl Defs {
    pub fn new(f: &SsaFn) -> Defs {
        let mut at = vec![(u32::MAX, 0); f.val_ty.len()];
        let mut ways_in = vec![0; f.blocks.len()];
        // Parameters: defined at the top of the entry block, by no phi or instruction (an index no phi has).
        f.params.iter().for_each(|p| at[p.2.index()] = (0, u32::MAX));
        for (bi, b) in f.blocks.iter().enumerate() {
            for (i, p) in b.phis.iter().enumerate() {
                at[p.dst.index()] = (bi as u32, i as u32 | PHI);
            }
            for (i, inst) in b.insts.iter().enumerate() {
                inst.for_each_def(|v| at[v.index()] = (bi as u32, i as u32));
            }
            b.for_each_succ(|s| ways_in[s.index()] += 1);
        }
        Defs { at, ways_in }
    }

    /// Brings this up to date after the instructions of block `b` from number `from` on have changed; phis and branches
    /// must be as they were. A value without a definition now keeps its old place: nobody may ask for it.
    pub fn again(&mut self, f: &SsaFn, b: BlockId, from: usize) {
        self.at.resize(f.val_ty.len(), (u32::MAX, 0));
        for (i, inst) in f.blocks[b.index()].insts.iter().enumerate().skip(from) {
            inst.for_each_def(|v| self.at[v.index()] = (b.0, i as u32));
        }
    }

    /// The block defining `v`, the entry block for a parameter ([`BlockId::INVALID`] if there is no definition).
    #[inline]
    pub fn block(&self, v: Val) -> BlockId {
        self.at.get(v.index()).map_or(BlockId::INVALID, |&(b, _)| BlockId(b))
    }

    /// Block and index of the instruction defining `v`, unless a phi does.
    #[inline]
    pub fn pos(&self, v: Val) -> Option<(usize, usize)> {
        let &(b, i) = self.at.get(v.index())?;
        (b != u32::MAX && i & PHI == 0).then_some((b as usize, i as usize))
    }

    #[inline]
    pub fn inst<'f>(&self, f: &'f SsaFn, v: Val) -> Option<&'f Inst> {
        let (b, i) = self.pos(v)?;
        let defines = |inst: &&Inst| {
            let mut found = false;
            inst.for_each_def(|d| found |= d == v);
            found
        };
        f.blocks[b].insts.get(i).filter(defines)
    }

    #[inline]
    pub fn phi<'f>(&self, f: &'f SsaFn, v: Val) -> Option<&'f Phi> {
        let &(b, i) = self.at.get(v.index())?;
        if b == u32::MAX || i & PHI == 0 {
            return None;
        }
        f.blocks[b as usize].phis.get((i & !PHI) as usize).filter(|p| p.dst == v)
    }

    /// The constant `v` is, looking through copies and same-width bitcasts.
    pub fn konst(&self, f: &SsaFn, mut v: Val) -> Option<u64> {
        for _ in 0..4 {
            match *self.inst(f, v)? {
                Inst::Const { ty, val, .. } if ty.is_scalar_gpr() => return Some(val & ty.mask_u64()),
                Inst::Copy { src, .. } => v = src,
                Inst::Bitcast { dst_ty, src, .. } if dst_ty.bits() == f.val_ty(src).bits() => v = src,
                _ => return None,
            }
        }
        None
    }
}

// ── Linear combinations ──────────────────────────────────────────────────────────────────────────────────

/// What a [`Lin`] multiplies: a value, its zero or sign extension, or a product, each modulo the `Lin`'s width. Only an
/// extension may be of a value narrower than that.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Atom {
    Val(Val),
    ZExt(Val),
    SExt(Val),
    /// The product of two values, the smaller id first.
    Mul(Val, Val),
}

const TERMS: usize = 8;

/// `c + k0*a0 + k1*a1 + ..` modulo `2^bits`: up to eight terms, sorted by atom, no zero factors.
#[derive(Clone, Copy, Debug)]
pub struct Lin {
    pub bits: u32,
    pub c: u64,
    n: u8,
    t: [(Atom, u64); TERMS],
}

impl PartialEq for Lin {
    fn eq(&self, o: &Lin) -> bool {
        self.bits == o.bits && self.c == o.c && self.terms() == o.terms()
    }
}
impl Eq for Lin {}

fn mask(bits: u32) -> u64 {
    if bits >= 64 { u64::MAX } else { (1 << bits) - 1 }
}

impl Lin {
    pub fn konst_of(bits: u32, c: u64) -> Lin {
        Lin { bits, c: c & mask(bits), n: 0, t: [(Atom::Val(Val::INVALID), 0); TERMS] }
    }

    pub fn atom(bits: u32, a: Atom) -> Lin {
        let mut l = Lin::konst_of(bits, 0);
        l.t[0] = (a, 1);
        l.n = 1;
        l
    }

    #[inline]
    pub fn terms(&self) -> &[(Atom, u64)] {
        &self.t[..self.n as usize]
    }

    /// Its value if it has no terms.
    #[inline]
    pub fn konst(&self) -> Option<u64> {
        (self.n == 0).then_some(self.c)
    }

    /// Its value as a signed number if it has no terms.
    #[inline]
    pub fn sconst(&self) -> Option<i64> {
        self.konst().map(|c| signed(c, self.bits))
    }

    pub fn is_zero(&self) -> bool {
        self.konst() == Some(0)
    }

    /// The value it is, if it is just one.
    pub fn as_val(&self) -> Option<Val> {
        match self.terms() {
            [(Atom::Val(v), 1)] if self.c == 0 => Some(*v),
            _ => None,
        }
    }

    /// `self + k * o`; `None` when that takes more than eight terms.
    pub fn add_scaled(&self, o: &Lin, k: u64) -> Option<Lin> {
        let m = mask(self.bits);
        let mut r = Lin::konst_of(self.bits, self.c.wrapping_add(o.c.wrapping_mul(k)));
        let (a, b) = (self.terms(), o.terms());
        let (mut i, mut j) = (0, 0);
        while i < a.len() || j < b.len() {
            let (at, f) = if j == b.len() || (i < a.len() && a[i].0 < b[j].0) {
                i += 1;
                a[i - 1]
            } else if i == a.len() || b[j].0 < a[i].0 {
                j += 1;
                (b[j - 1].0, b[j - 1].1.wrapping_mul(k))
            } else {
                i += 1;
                j += 1;
                (a[i - 1].0, a[i - 1].1.wrapping_add(b[j - 1].1.wrapping_mul(k)))
            };
            if f & m != 0 {
                if r.n as usize == TERMS {
                    return None;
                }
                r.t[r.n as usize] = (at, f & m);
                r.n += 1;
            }
        }
        Some(r)
    }

    pub fn add(&self, o: &Lin) -> Option<Lin> {
        self.add_scaled(o, 1)
    }

    pub fn sub(&self, o: &Lin) -> Option<Lin> {
        self.add_scaled(o, u64::MAX)
    }

    pub fn scale(&self, k: u64) -> Lin {
        Lin::konst_of(self.bits, 0).add_scaled(self, k).expect("as many terms as before")
    }

    /// The same combination modulo a smaller width.
    pub fn trunc(&self, bits: u32) -> Lin {
        let z = Lin::konst_of(bits, 0);
        z.add_scaled(self, 1).expect("as many terms as before")
    }

    /// The combination whose `k`-fold `self` is, if the constant and all factors, read as signed numbers, are multiples.
    pub fn div_exact(&self, k: i64) -> Option<Lin> {
        let div = |x: u64| {
            let x = signed(x, self.bits);
            (x.checked_rem(k)? == 0).then(|| x.wrapping_div(k) as u64)
        };
        let mut r = Lin::konst_of(self.bits, div(self.c)?);
        for &(a, f) in self.terms() {
            r = r.add_scaled(&Lin::atom(self.bits, a), div(f)?)?;
        }
        Some(r)
    }

    fn product(&self, o: &Lin) -> Option<Lin> {
        if let Some(k) = o.konst() {
            return Some(self.scale(k));
        }
        if let Some(k) = self.konst() {
            return Some(o.scale(k));
        }
        let mut r = Lin::konst_of(self.bits, 0).add_scaled(o, self.c)?;
        for &(a, k) in self.terms() {
            let Atom::Val(a) = a else { return None };
            r = r.add(&Lin::atom(self.bits, Atom::Val(a)).scale(k.wrapping_mul(o.c)))?;
            for &(b, j) in o.terms() {
                let Atom::Val(b) = b else { return None };
                r = r.add(&Lin::atom(self.bits, Atom::Mul(a.min(b), a.max(b))).scale(k.wrapping_mul(j)))?;
            }
        }
        Some(r)
    }
}

// ── Recurrences ──────────────────────────────────────────────────────────────────────────────────────────

/// `start + n * step` on iteration `n`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rec {
    pub start: Lin,
    pub step: Lin,
    /// The sequence, with the step as a signed number, stays in the type's unsigned range on every iteration that runs
    /// (known for invariants and constant steps only).
    pub nuw: bool,
    /// The same for the signed range.
    pub nsw: bool,
}

impl Rec {
    pub fn invariant(&self) -> bool {
        self.step.is_zero()
    }

    fn fixed(start: Lin) -> Rec {
        Rec { start, step: Lin::konst_of(start.bits, 0), nuw: true, nsw: true }
    }

    fn trunc(&self, bits: u32) -> Rec {
        if bits == self.start.bits {
            return *self;
        }
        let inv = self.invariant();
        Rec { start: self.start.trunc(bits), step: self.step.trunc(bits), nuw: inv, nsw: inv }
    }
}

/// How often an exit test lets the loop go on: it leaves on iteration `count` (from 0), having passed `count` times.
/// [`emit_count`] computes it, [`Count::bound`] limits it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Count {
    /// The block with the test, and where it leaves the loop to.
    pub block: BlockId,
    pub exit: BlockId,
    /// Where it goes on.
    pub stay: BlockId,
    /// If `exact`, the smallest `n` with `n * by == dist` modulo 2^bits, else `dist / by` rounded down (unsigned).
    pub dist: Lin,
    pub by: u64,
    pub exact: bool,
    /// Where this comparison (of start and limit) does not hold, the count is 0 and `dist` means nothing.
    pub guard: Option<(ICmpOp, Lin, Lin)>,
    /// The count, if it is a constant.
    pub konst: Option<u64>,
}

impl Count {
    /// A linear combination that is never smaller than the count, as an unsigned number (where the guard holds).
    pub fn bound(&self) -> Option<Lin> {
        if let Some(k) = self.konst {
            return Some(Lin::konst_of(self.dist.bits, k));
        }
        match self.exact {
            // The quotient solves the equation, so the smallest solution is at most that.
            true => self.dist.div_exact(self.by as i64),
            false => Some(self.dist),
        }
    }

    /// The largest count possible.
    fn max(&self) -> u64 {
        match (self.konst, self.exact) {
            (Some(k), _) => k,
            (_, true) => mask(self.dist.bits - self.by.trailing_zeros()),
            (_, false) => mask(self.dist.bits) / self.by,
        }
    }
}

/// The odd number's inverse modulo 2^64.
fn inverse(odd: u64) -> u64 {
    let mut x = odd;
    for _ in 0..5 {
        x = x.wrapping_mul(2u64.wrapping_sub(odd.wrapping_mul(x)));
    }
    x
}

fn int_ty(bits: u32) -> Ty {
    match bits {
        8 => Ty::I8,
        16 => Ty::I16,
        32 => Ty::I32,
        _ => Ty::I64,
    }
}

fn signed(x: u64, bits: u32) -> i64 {
    ((x << (64 - bits)) as i64) >> (64 - bits)
}

/// The comparison a conditional branch makes, towards `then_bb`.
#[derive(Clone, Copy, Debug)]
pub struct Cmp {
    pub ty: Ty,
    pub op: ICmpOp,
    pub lhs: Val,
    pub rhs: Result<Val, u64>,
}

/// The integer comparison that sends `b` to its first successor, with both successors.
pub fn branch_cmp(f: &SsaFn, defs: &Defs, b: BlockId) -> Option<(Cmp, BlockId, BlockId)> {
    match f.blocks[b.index()].term {
        Terminator::BrICmp { ty, op, lhs, rhs, then_bb, else_bb } => {
            Some((Cmp { ty, op, lhs, rhs: Ok(rhs) }, then_bb, else_bb))
        }
        Terminator::BrICmpImm { ty, op, lhs, imm, then_bb, else_bb } => {
            Some((Cmp { ty, op, lhs, rhs: Err(imm & ty.mask_u64()) }, then_bb, else_bb))
        }
        Terminator::BrIf { cond, then_bb, else_bb } => match *defs.inst(f, cond)? {
            Inst::ICmp { ty, op, lhs, rhs, .. } => Some((Cmp { ty, op, lhs, rhs: Ok(rhs) }, then_bb, else_bb)),
            Inst::ICmpImm { ty, op, lhs, imm, .. } => {
                Some((Cmp { ty, op, lhs, rhs: Err(imm & ty.mask_u64()) }, then_bb, else_bb))
            }
            // The flag of `lhs - rhs` or `lhs + constant`.
            Inst::IntOvf { dst_ovf, ty, op, lhs, rhs, .. } if dst_ovf == cond => match op {
                OvfOp::SubU => Some((Cmp { ty, op: ICmpOp::ULt, lhs, rhs: Ok(rhs) }, then_bb, else_bb)),
                OvfOp::AddU => {
                    let c = defs.konst(f, rhs)? & ty.mask_u64();
                    Some((Cmp { ty, op: ICmpOp::UGt, lhs, rhs: Err(ty.mask_u64() - c) }, then_bb, else_bb))
                }
                _ => None,
            },
            _ => None,
        },
        _ => None,
    }
}

pub struct Scev<'a> {
    f: &'a SsaFn,
    dom: &'a DomTree,
    forest: &'a LoopForest,
    defs: &'a Defs,
    l: usize,
    lin: FxMap<u32, Lin>,
    recs: FxMap<u32, Option<Rec>>,
    /// The keys of `recs`, oldest first.
    order: Vec<u32>,
    nesting: u32,
    /// Comparisons that hold when the loop is entered, once they were asked for.
    entry: Option<Vec<(ICmpOp, Lin, Lin)>>,
}

/// How deep `lin` takes a value apart.
const DEPTH: u32 = 12;
/// How far `rec` follows values of the loop into each other.
const NESTING: u32 = 32;
/// How many exit tests of a loop `exits` looks at.
const EXITS: usize = 16;
/// How many blocks above a loop are searched for tests it is behind.
const ABOVE: usize = 8;

impl<'a> Scev<'a> {
    pub fn new(f: &'a SsaFn, dom: &'a DomTree, forest: &'a LoopForest, defs: &'a Defs, l: usize) -> Scev<'a> {
        let (lin, recs) = (FxMap::default(), FxMap::default());
        Scev { f, dom, forest, defs, l, lin, recs, order: Vec::new(), nesting: 0, entry: None }
    }

    fn header(&self) -> BlockId {
        self.forest.loops[self.l].header
    }

    /// Whether `v` is defined outside the loop.
    pub fn outside(&self, v: Val) -> bool {
        let b = self.defs.block(v);
        b != BlockId::INVALID && !self.forest.contains(self.l, b)
    }

    /// `v` as a combination of values that are opaque here: header phis, and whatever no rule below takes apart.
    fn lin(&mut self, v: Val, depth: u32) -> Option<Lin> {
        let ty = self.f.val_ty(v);
        if !ty.is_scalar_gpr() {
            return None;
        }
        if let Some(&l) = self.lin.get(&v.0) {
            return Some(l);
        }
        let me = Lin::atom(ty.bits(), Atom::Val(v));
        if depth == 0 {
            return Some(me);
        }
        let l = self.expand(v, ty.bits(), depth - 1).unwrap_or(me);
        // A value reached with little depth left may be taken apart further next time.
        if depth > DEPTH / 2 {
            self.lin.insert(v.0, l);
        }
        Some(l)
    }

    fn expand(&mut self, v: Val, bits: u32, depth: u32) -> Option<Lin> {
        let inst = self.defs.inst(self.f, v)?;
        let fits = |ty: Ty| ty.bits() == bits && ty.is_scalar_gpr();
        let wide = |s: &Self, x: Val| s.f.val_ty(x).is_scalar_gpr() && s.f.val_ty(x).bits() >= bits;
        match *inst {
            Inst::Const { val, .. } => Some(Lin::konst_of(bits, val)),
            Inst::Copy { src, .. } | Inst::Bitcast { src, .. } if self.f.val_ty(src).bits() == bits => {
                self.lin(src, depth)
            }
            Inst::Trunc { src, .. } if wide(self, src) => Some(self.lin(src, depth)?.trunc(bits)),
            Inst::ZExt { src, dst_ty, src_ty, .. } if fits(dst_ty) && self.f.val_ty(src).bits() == src_ty.bits() => {
                let l = self.lin(src, depth)?;
                self.extend(&l, false, bits)
            }
            Inst::SExt { src, dst_ty, src_ty, .. } if fits(dst_ty) && self.f.val_ty(src).bits() == src_ty.bits() => {
                let l = self.lin(src, depth)?;
                self.extend(&l, true, bits)
            }
            Inst::IntBinImm { ty, op, lhs, imm, .. } if fits(ty) && wide(self, lhs) => {
                let k = match op {
                    IntBinOp::Mul => imm,
                    IntBinOp::Shl if imm < bits as u64 => 1 << imm,
                    IntBinOp::Add | IntBinOp::Sub => 1,
                    _ => return None,
                };
                let l = self.lin(lhs, depth)?.trunc(bits);
                match op {
                    IntBinOp::Add => l.add(&Lin::konst_of(bits, imm)),
                    IntBinOp::Sub => l.sub(&Lin::konst_of(bits, imm)),
                    _ => Some(l.scale(k)),
                }
            }
            Inst::IntBin { ty, op, lhs, rhs, .. } if fits(ty) && wide(self, lhs) && wide(self, rhs) => {
                if !matches!(op, IntBinOp::Add | IntBinOp::Sub | IntBinOp::Mul | IntBinOp::Shl) {
                    return None;
                }
                let (a, b) = (self.lin(lhs, depth)?.trunc(bits), self.lin(rhs, depth)?.trunc(bits));
                match op {
                    IntBinOp::Add => a.add(&b),
                    IntBinOp::Sub => a.sub(&b),
                    IntBinOp::Mul => a.product(&b),
                    _ => b.konst().filter(|&s| s < bits as u64).map(|s| a.scale(1 << s)),
                }
            }
            Inst::IntOvf { dst_val, ty, op, lhs, rhs, .. }
                if dst_val == v && fits(ty) && wide(self, lhs) && wide(self, rhs) =>
            {
                let (a, b) = (self.lin(lhs, depth)?.trunc(bits), self.lin(rhs, depth)?.trunc(bits));
                match op {
                    OvfOp::AddU | OvfOp::AddS => a.add(&b),
                    OvfOp::SubU | OvfOp::SubS => a.sub(&b),
                    OvfOp::MulU | OvfOp::MulS => a.product(&b),
                }
            }
            Inst::PtrIdx { base, idx, scale, .. } if bits == 64 && self.f.val_ty(idx).bits() == 64 => {
                let (a, b) = (self.lin(base, depth)?, self.lin(idx, depth)?);
                a.add_scaled(&b, 1 << scale)
            }
            Inst::MAdd { ty, lhs, rhs, acc, is_sub, .. }
                if fits(ty) && wide(self, lhs) && wide(self, rhs) && wide(self, acc) =>
            {
                let p = self.lin(lhs, depth)?.trunc(bits).product(&self.lin(rhs, depth)?.trunc(bits))?;
                self.lin(acc, depth)?.trunc(bits).add_scaled(&p, if is_sub { u64::MAX } else { 1 })
            }
            _ => None,
        }
    }

    /// The extension of `l` to `bits` bits, if `l` is a constant or a single value.
    fn extend(&self, l: &Lin, sext: bool, bits: u32) -> Option<Lin> {
        if let Some(c) = l.konst() {
            return Some(Lin::konst_of(bits, if sext { signed(c, l.bits) as u64 } else { c }));
        }
        match l.terms() {
            [(a, 1)] if l.c == 0 => match *a {
                Atom::Val(x) if self.f.val_ty(x).bits() == l.bits => {
                    Some(Lin::atom(bits, if sext { Atom::SExt(x) } else { Atom::ZExt(x) }))
                }
                // Extended twice; a zero-extended value is not negative.
                Atom::ZExt(x) if self.f.val_ty(x).bits() < l.bits => Some(Lin::atom(bits, Atom::ZExt(x))),
                Atom::SExt(x) if sext && self.f.val_ty(x).bits() < l.bits => Some(Lin::atom(bits, Atom::SExt(x))),
                _ => None,
            },
            _ => None,
        }
    }

    /// `v` over the iterations of the loop. `None` if it is no linear recurrence (as far as this analysis sees).
    pub fn rec(&mut self, v: Val) -> Option<Rec> {
        if let Some(&r) = self.recs.get(&v.0) {
            return r;
        }
        if self.nesting == NESTING {
            return None;
        }
        self.nesting += 1;
        let r = if self.defs.block(v) == self.header() && self.defs.phi(self.f, v).is_some() {
            // While it is being worked out, nothing is known about it. (Of no other value: every circle has a phi, and
            // the tests that say how far a phi goes may be about the value this began with.)
            self.remember(v, None);
            self.phi_rec(v)
        } else {
            self.lin(v, DEPTH).and_then(|l| self.over_iterations(&l))
        };
        self.nesting -= 1;
        self.remember(v, r);
        r
    }

    fn remember(&mut self, v: Val, r: Option<Rec>) {
        if self.recs.insert(v.0, r).is_none() {
            self.order.push(v.0);
        }
    }

    fn atom_outside(&self, a: Atom) -> bool {
        match a {
            Atom::Val(x) | Atom::ZExt(x) | Atom::SExt(x) => self.outside(x),
            Atom::Mul(x, y) => self.outside(x) && self.outside(y),
        }
    }

    /// Replaces the values of the loop in `l` by their recurrences.
    fn over_iterations(&mut self, l: &Lin) -> Option<Rec> {
        let mut r = Rec::fixed(Lin::konst_of(l.bits, l.c));
        for &(a, k) in l.terms() {
            let t = if self.atom_outside(a) {
                Rec::fixed(Lin::atom(l.bits, a))
            } else {
                match a {
                    // An opaque value of the loop has no recurrence.
                    Atom::Val(x) if self.defs.block(x) != self.header() || self.defs.phi(self.f, x).is_none() => {
                        return None;
                    }
                    Atom::Val(x) => self.rec(x)?.trunc(l.bits),
                    Atom::ZExt(x) | Atom::SExt(x) => {
                        let (t, sext) = (self.rec(x)?, matches!(a, Atom::SExt(_)));
                        if !(if sext { t.nsw } else { t.nuw }) {
                            return None;
                        }
                        let start = self.extend(&t.start, sext, l.bits)?;
                        Rec { start, step: Lin::konst_of(l.bits, t.step.sconst()? as u64), nuw: t.nuw, nsw: t.nsw }
                    }
                    // One factor of the loop, one from outside.
                    Atom::Mul(x, y) => {
                        let (x, y) = if self.outside(x) { (y, x) } else { (x, y) };
                        if !self.outside(y) {
                            return None;
                        }
                        let (t, y) = (self.rec(x)?.trunc(l.bits), Lin::atom(l.bits, Atom::Val(y)));
                        Rec { start: t.start.product(&y)?, step: t.step.product(&y)?, nuw: false, nsw: false }
                    }
                }
            };
            // Only the bare recurrence keeps its range.
            let bare = k == 1 && l.c == 0 && l.terms().len() == 1;
            (r.nuw, r.nsw) = (bare && t.nuw, bare && t.nsw);
            r.start = r.start.add_scaled(&t.start, k)?;
            r.step = r.step.add_scaled(&t.step, k)?;
        }
        if r.invariant() {
            (r.nuw, r.nsw) = (true, true);
        }
        Some(r)
    }

    fn phi_rec(&mut self, v: Val) -> Option<Rec> {
        let phi = self.defs.phi(self.f, v)?;
        if !phi.ty.is_scalar_gpr() || self.f.val_ty(v).bits() != phi.ty.bits() {
            return None;
        }
        let me = Lin::atom(phi.ty.bits(), Atom::Val(v));
        let (mut start, mut step): (Option<Lin>, Option<Lin>) = (None, None);
        for &(p, a) in &phi.args {
            let mut l = self.lin(a, DEPTH).filter(|l| l.bits == me.bits)?;
            let from = if self.forest.contains(self.l, p) {
                // The next value is this one plus something that stays the same.
                l = l.sub(&me)?;
                &mut step
            } else {
                &mut start
            };
            if from.is_some_and(|x| x != l) {
                return None;
            }
            *from = Some(l);
        }
        let (start, step) = (start?, step?);
        if !step.terms().iter().all(|t| self.atom_outside(t.0)) {
            // What another recurrence was one iteration ago, if it began one step further on (rotation copies the step in
            // front of a loop, and a value from before the step then takes a phi of its own).
            let of = self.over_iterations(&step.add(&me)?)?;
            return (of.start.sub(&of.step)? == start).then_some(Rec { start, step: of.step, nuw: false, nsw: false });
        }
        let mut r = Rec { start, step, nuw: step.is_zero(), nsw: step.is_zero() };
        if let Some(k) = step.sconst().filter(|&k| k != 0) {
            // The exit tests that prove it stays in range see it as one that may wrap: forget what they concluded.
            self.remember(v, Some(r));
            let mark = self.order.len();
            (r.nuw, r.nsw) = self.in_range(v, &r, k);
            for x in self.order.drain(mark..) {
                self.recs.remove(&x);
            }
        }
        Some(r)
    }

    /// Whether the header phi `v = r` with the constant step `k` stays in its type's unsigned and signed range. The loop
    /// only goes on, and steps it, where an exit test has passed.
    fn in_range(&mut self, v: Val, r: &Rec, k: i64) -> (bool, bool) {
        let bits = r.start.bits;
        let counts = self.exits();
        let (mut nuw, mut nsw) = (false, false);
        // From a constant, by the largest count.
        if let (Some(n), Some(u), Some(s)) = (counts.iter().map(Count::max).min(), r.start.konst(), r.start.sconst())
            && let Some(far) = (k as i128).checked_mul(n as i128)
        {
            let inside = |first: i128, (lo, hi): (i128, i128)| (lo..=hi).contains(&(first.saturating_add(far)));
            (nuw, nsw) = (inside(u as i128, range(bits, false)), inside(s as i128, range(bits, true)));
        }
        let me = Lin::atom(bits, Atom::Val(v));
        for c in &counts {
            let Some((cmp, then_bb, _)) = branch_cmp(self.f, self.defs, c.block) else { continue };
            if cmp.ty.bits() != bits {
                continue;
            }
            let op = if then_bb == c.stay { cmp.op } else { cmp.op.invert() };
            // Whether a side is the counter, before it steps (`Some(false)`) or after (`Some(true)`).
            let mut stepped = |x: Val| {
                let d = self.lin(x, DEPTH).filter(|l| l.bits == bits)?.sub(&me)?.sconst()?;
                (d == 0 || d == k).then_some(d != 0)
            };
            let (op, after, lim) = match (stepped(cmp.lhs), cmp.rhs) {
                (Some(a), rhs) => (op, a, rhs),
                (None, Ok(x)) => match stepped(x) {
                    Some(a) => (op.swap(), a, Ok(cmp.lhs)),
                    None => continue,
                },
                _ => continue,
            };
            let lim = match lim {
                Ok(x) => self.rec(x).filter(|r| r.invariant() && r.start.bits == bits).map(|r| r.start),
                Err(c) => Some(Lin::konst_of(bits, c)),
            };
            // A test after the step says that every value but the first is within the limit: the first step needs room.
            let entered = after && lim.is_some_and(|l| self.entered(op, &r.start, &l));
            let first = |sext: bool| {
                let (lo, hi) = range(bits, sext);
                let s = if sext { r.start.sconst().map(i128::from) } else { r.start.konst().map(i128::from) };
                !after || entered || s.is_some_and(|s| (lo..=hi).contains(&(s + k as i128)))
            };
            if op == ICmpOp::Ne {
                // One by one from 0 up to any limit, or from anywhere down to 0.
                nuw |= (k == 1 && r.start.is_zero()) || (k == -1 && lim.is_some_and(|l| l.is_zero()) && first(false));
            } else if op.is_signed() {
                nsw |= self.room(op, lim.as_ref(), k) && first(true);
            } else {
                nuw |= self.room(op, lim.as_ref(), k) && first(false);
            }
        }
        (nuw, nsw)
    }

    /// Whether `a op b` is known to hold when the loop is entered: a branch above it says so. A loop that tests at the
    /// bottom has its first test there.
    fn entered(&mut self, op: ICmpOp, a: &Lin, b: &Lin) -> bool {
        if self.entry.is_none() {
            let facts = self.entry_facts();
            self.entry = Some(facts);
        }
        self.entry.iter().flatten().any(|&(o, x, y)| {
            if (x, y) == (*a, *b) && o == op {
                return true;
            }
            // `limit > 5` where `start` is 3; `limit != 0` where it is 0.
            let (Some(k), Some(start)) = (y.konst(), a.konst()) else { return false };
            let (sk, sstart) = (signed(k, y.bits), signed(start, a.bits));
            x == *b
                && match (op, o) {
                    (ICmpOp::ULt, ICmpOp::Ne) => k == 0 && start == 0,
                    (ICmpOp::ULt | ICmpOp::ULe, ICmpOp::UGt) => k >= start,
                    (ICmpOp::ULt, ICmpOp::UGe) => k > start,
                    (ICmpOp::ULe, ICmpOp::UGe) => k >= start,
                    (ICmpOp::SLt | ICmpOp::SLe, ICmpOp::SGt) => sk >= sstart,
                    (ICmpOp::SLt, ICmpOp::SGe) => sk > sstart,
                    (ICmpOp::SLe, ICmpOp::SGe) => sk >= sstart,
                    _ => false,
                }
        })
    }

    fn entry_facts(&mut self) -> Vec<(ICmpOp, Lin, Lin)> {
        let mut facts = Vec::new();
        let (h, mut at) = (self.header(), self.header());
        for _ in 0..ABOVE {
            if at == BlockId::ENTRY {
                break;
            }
            let above = BlockId(self.dom.idom[at.index()]);
            let back = if at == h { self.forest.loops[self.l].latches.len() as u32 } else { 0 };
            // Where one edge leads in, it comes from the immediate dominator.
            if self.defs.ways_in[at.index()] == back + 1
                && let Some((cmp, then_bb, else_bb)) = branch_cmp(self.f, self.defs, above)
                && then_bb != else_bb
                && cmp.ty.is_scalar_gpr()
            {
                let op = if then_bb == at { cmp.op } else { cmp.op.invert() };
                let bits = cmp.ty.bits();
                let mut side = |x: Val| self.lin(x, DEPTH).filter(|l| l.bits == bits);
                let l = side(cmp.lhs);
                let r = match cmp.rhs {
                    Ok(v) => side(v),
                    Err(k) => Some(Lin::konst_of(bits, k)),
                };
                if let (Some(l), Some(r)) = (l, r) {
                    facts.extend([(op, l, r), (op.swap(), r, l)]);
                }
            }
            at = above;
        }
        facts
    }

    /// Whether a counter for which `counter op limit` holds can step by `k` and stay in the range `op` compares in.
    fn room(&self, op: ICmpOp, limit: Option<&Lin>, k: i64) -> bool {
        let (up, strict) = match op {
            ICmpOp::ULt | ICmpOp::SLt => (true, true),
            ICmpOp::ULe | ICmpOp::SLe => (true, false),
            ICmpOp::UGt | ICmpOp::SGt => (false, true),
            ICmpOp::UGe | ICmpOp::SGe => (false, false),
            _ => return false,
        };
        if k == 0 || up != (k > 0) {
            return false;
        }
        // It can come this far beyond the limit.
        let past = k.unsigned_abs() as i128 - i128::from(strict);
        if past == 0 {
            return true;
        }
        let Some(limit) = limit else { return false };
        let ((lo, hi), (min, max)) = (self.bounds(limit, op.is_signed()), range(limit.bits, op.is_signed()));
        if up { hi + past <= max } else { lo - past >= min }
    }

    /// The numbers `l` can be, read as signed or unsigned.
    fn bounds(&self, l: &Lin, sext: bool) -> (i128, i128) {
        let all = range(l.bits, sext);
        if let (Some(u), Some(s)) = (l.konst(), l.sconst()) {
            let c = if sext { s as i128 } else { u as i128 };
            return (c, c);
        }
        let [(a, 1)] = l.terms() else { return all };
        let hi = match *a {
            Atom::ZExt(x) => self.umax(x, 4),
            Atom::Val(x) if self.f.val_ty(x).bits() == l.bits => self.umax(x, 4),
            _ => return all,
        };
        let c = signed(l.c, l.bits) as i128;
        let (lo, hi) = (c, hi as i128 + c);
        if lo >= all.0 && hi <= all.1 { (lo, hi) } else { all }
    }

    /// An upper bound of `v` as an unsigned number, from how it is computed.
    fn umax(&self, v: Val, depth: u32) -> u64 {
        let all = self.f.val_ty(v).mask_u64();
        if depth == 0 {
            return all;
        }
        let up = match self.defs.inst(self.f, v) {
            Some(&Inst::Const { val, .. }) => val,
            Some(&Inst::Copy { src, .. }) => self.umax(src, depth - 1),
            Some(&Inst::ZExt { src, src_ty, .. }) => self.umax(src, depth - 1).min(src_ty.mask_u64()),
            Some(&Inst::IntBinImm { ty, op, lhs, imm, .. }) => match op {
                IntBinOp::And => imm & ty.mask_u64(),
                IntBinOp::LShr if imm < ty.bits() as u64 => self.umax(lhs, depth - 1).min(ty.mask_u64()) >> imm,
                IntBinOp::URem if imm & ty.mask_u64() != 0 => (imm & ty.mask_u64()) - 1,
                _ => all,
            },
            _ => all,
        };
        up.min(all)
    }

    // ── Trip counts ──

    /// The counts of the exit tests that run exactly once on every iteration, in the order they run. The loop runs at
    /// most as long as the smallest of them says; other exits may end it earlier.
    pub fn exits(&mut self) -> Vec<Count> {
        let lp = &self.forest.loops[self.l];
        let mut at: Vec<BlockId> = Vec::new();
        for &(b, _) in &lp.exits {
            let always = self.forest.of_block[b.index()] == self.l as u32
                && lp.latches.iter().all(|&x| self.dom.dominates(b, x));
            if always && at.last() != Some(&b) && at.len() < EXITS {
                at.push(b);
            }
        }
        at.into_iter().filter_map(|b| self.count(b)).collect()
    }

    /// The count of the loop's only way out (an unwinding call is one too; one that never returns is not).
    pub fn trip(&mut self) -> Option<Count> {
        if self.forest.loops[self.l].exits.len() != 1 {
            return None;
        }
        self.exits().pop()
    }

    /// The count of the exit test in `block`. Where the test does not run on every iteration, the loop goes on at least as
    /// long, as far as this test is concerned.
    pub fn count(&mut self, block: BlockId) -> Option<Count> {
        self.count_or_less(block, false)
    }

    /// Like [`Scev::count`]; also a smaller number than the count for a test for equality that may step past its limit,
    /// like that of a moving pointer for null.
    pub fn at_least(&mut self, block: BlockId) -> Option<Count> {
        self.count_or_less(block, true)
    }

    fn count_or_less(&mut self, block: BlockId, less: bool) -> Option<Count> {
        let (cmp, then_bb, else_bb) = branch_cmp(self.f, self.defs, block)?;
        let (stay, exit, op) = match (self.forest.contains(self.l, then_bb), self.forest.contains(self.l, else_bb)) {
            (true, false) => (then_bb, else_bb, cmp.op),
            (false, true) => (else_bb, then_bb, cmp.op.invert()),
            _ => return None,
        };
        let bits = cmp.ty.bits();
        if !cmp.ty.is_scalar_gpr() {
            return None;
        }
        let mut side = |x: Val| self.rec(x).filter(|r| r.start.bits >= bits).map(|r| r.trunc(bits));
        let l = side(cmp.lhs)?;
        let r = match cmp.rhs {
            Ok(v) => side(v)?,
            Err(k) => Rec::fixed(Lin::konst_of(bits, k)),
        };
        let mut n = Count { block, exit, stay, dist: l.start, by: 1, exact: true, guard: None, konst: None };
        if op == ICmpOp::Ne {
            // `l - r` starts at some `d` and moves by `k`: it is 0 after the first `n` with `n * -k == d`.
            let (d, k) = (l.start.sub(&r.start)?, l.step.sub(&r.step)?.sconst()?);
            if k == 0 || k == i64::MIN {
                return None;
            }
            n.dist = if k < 0 { d } else { d.scale(u64::MAX) };
            n.by = k.unsigned_abs();
            let s = n.by.trailing_zeros();
            if s >= bits {
                return None;
            }
            // Unless every solution's power of two is in there, it may step past 0 forever.
            if n.dist.div_exact(1 << s).is_none() {
                n.exact = false;
                n.konst = n.dist.konst().map(|d| d / n.by);
                return less.then_some(n);
            }
            n.konst = n.dist.konst().map(|d| ((d >> s).wrapping_mul(inverse(n.by >> s))) & mask(bits - s));
            return Some(n);
        }
        // One side moves, the other is the limit.
        let (it, lim, op) = match (l.invariant(), r.invariant()) {
            (_, true) => (l, r.start, op),
            (true, _) => (r, l.start, op.swap()),
            _ => return None,
        };
        let k = it.step.sconst()?;
        if !self.room(op, Some(&lim), k) {
            return None;
        }
        // How far to go, rounded up to whole steps. The room beyond the limit keeps this in range as well.
        let past = k.unsigned_abs() - u64::from(matches!(op, ICmpOp::ULt | ICmpOp::SLt | ICmpOp::UGt | ICmpOp::SGt));
        let d = if k > 0 { lim.sub(&it.start)? } else { it.start.sub(&lim)? };
        n.dist = d.add(&Lin::konst_of(bits, past))?;
        (n.by, n.exact) = (k.unsigned_abs(), false);
        n.guard = Some((op, it.start, lim));
        if let (Some(a), Some(b)) = (it.start.konst(), lim.konst()) {
            n.guard = None;
            let runs = crate::sccp::fold_icmp(int_ty(bits), op, a, b) == Some(1);
            n.konst = Some(if runs { n.dist.konst()? / n.by } else { 0 });
        } else if match op {
            // Up from 0, down to 0, `while rest >= 4 { rest -= 4 }`: the division says 0 by itself.
            ICmpOp::ULt => it.start.is_zero(),
            ICmpOp::UGt => lim.is_zero(),
            ICmpOp::UGe => lim.konst() == Some(n.by),
            _ => false,
        } {
            n.guard = None;
        } else if it.start.sub(&it.step).is_some_and(|before| self.entered(op, &before, &lim)) {
            // The step before the first test was within the limit, so the first test is less than a step beyond it.
            n.guard = None;
        }
        Some(n)
    }
}

/// The unsigned or signed range of a `bits`-bit integer.
fn range(bits: u32, sext: bool) -> (i128, i128) {
    let m = mask(bits) as i128;
    if sext { (-(m >> 1) - 1, m >> 1) } else { (0, m) }
}

// ── Back to instructions ─────────────────────────────────────────────────────────────────────────────────

/// Appends instructions that compute `l` as a value of type `ty` (`I64` or `Ptr` for 64 bits). Its values must be
/// available where `out` goes: for a start, a step or a count of a loop, that is the end of its preheader.
pub fn emit(f: &mut SsaFn, out: &mut Vec<Inst>, l: &Lin, ty: Ty) -> Val {
    debug_assert_eq!(ty.bits(), l.bits);
    let int = int_ty(l.bits);
    let neg = |k: u64| signed(k, l.bits) < 0;
    // Terms to add first, so that a difference starts from its left side.
    let mut terms: Vec<(Atom, u64)> = l.terms().to_vec();
    terms.sort_by_key(|&(_, k)| neg(k));
    let mut sum: Option<Val> = None;
    for (a, k) in terms {
        let v = match a {
            Atom::Mul(x, y) => {
                let (lhs, rhs) = (resize(f, out, x, int, false), resize(f, out, y, int, false));
                push(f, out, int, |dst| Inst::IntBin { dst, ty: int, op: IntBinOp::Mul, lhs, rhs })
            }
            Atom::Val(v) | Atom::ZExt(v) => resize(f, out, v, int, false),
            Atom::SExt(v) => resize(f, out, v, int, true),
        };
        let sub = sum.is_some() && neg(k);
        let k = if sub { k.wrapping_neg() & mask(l.bits) } else { k };
        let v = match k {
            1 => v,
            k if k.is_power_of_two() => {
                let imm = k.trailing_zeros() as u64;
                push(f, out, int, |dst| Inst::IntBinImm { dst, ty: int, op: IntBinOp::Shl, lhs: v, imm })
            }
            k => push(f, out, int, |dst| Inst::IntBinImm { dst, ty: int, op: IntBinOp::Mul, lhs: v, imm: k }),
        };
        sum = Some(match sum {
            None => v,
            Some(lhs) => {
                let op = if sub { IntBinOp::Sub } else { IntBinOp::Add };
                push(f, out, ty, |dst| Inst::IntBin { dst, ty: int, op, lhs, rhs: v })
            }
        });
    }
    match sum {
        None => push(f, out, ty, |dst| Inst::Const { dst, ty: int, val: l.c }),
        Some(lhs) if l.c == 0 => match f.val_ty(lhs) == ty || ty != Ty::Ptr {
            true => lhs,
            false => push(f, out, ty, |dst| Inst::Bitcast { dst, dst_ty: ty, src: lhs }),
        },
        Some(lhs) if neg(l.c) => {
            let imm = l.c.wrapping_neg() & mask(l.bits);
            push(f, out, ty, |dst| Inst::IntBinImm { dst, ty: int, op: IntBinOp::Sub, lhs, imm })
        }
        Some(lhs) => push(f, out, ty, |dst| Inst::IntBinImm { dst, ty: int, op: IntBinOp::Add, lhs, imm: l.c }),
    }
}

/// `v` cut or extended to the integer type `to`.
fn resize(f: &mut SsaFn, out: &mut Vec<Inst>, v: Val, to: Ty, sext: bool) -> Val {
    let from = f.val_ty(v);
    match from.bits().cmp(&to.bits()) {
        std::cmp::Ordering::Equal => v,
        std::cmp::Ordering::Greater => push(f, out, to, |dst| Inst::Trunc { dst, dst_ty: to, src_ty: from, src: v }),
        _ if sext => push(f, out, to, |dst| Inst::SExt { dst, dst_ty: to, src_ty: from, src: v }),
        _ => push(f, out, to, |dst| Inst::ZExt { dst, dst_ty: to, src_ty: from, src: v }),
    }
}

fn push(f: &mut SsaFn, out: &mut Vec<Inst>, ty: Ty, make: impl FnOnce(Val) -> Inst) -> Val {
    let dst = f.new_val(ty);
    out.push(make(dst));
    dst
}

/// Appends instructions that compute how often `c` lets the loop go on, guard included, as an integer as wide as the
/// comparison.
pub fn emit_count(f: &mut SsaFn, out: &mut Vec<Inst>, c: &Count) -> Val {
    let bits = c.dist.bits;
    let ty = int_ty(bits);
    if let Some(val) = c.konst {
        return push(f, out, ty, |dst| Inst::Const { dst, ty, val });
    }
    let bin = |f: &mut SsaFn, out: &mut Vec<Inst>, op, lhs, imm| {
        push(f, out, ty, |dst| Inst::IntBinImm { dst, ty, op, lhs, imm })
    };
    let s = c.by.trailing_zeros();
    let n = match c.exact {
        true => {
            let quotient = c.dist.div_exact(c.by as i64);
            let n = emit(f, out, &quotient.unwrap_or(c.dist), ty);
            match (quotient, c.by >> s) {
                (Some(_), _) if s == 0 => n,
                (Some(_), _) => bin(f, out, IntBinOp::And, n, mask(bits - s)),
                (None, odd) => {
                    let n = if s == 0 { n } else { bin(f, out, IntBinOp::LShr, n, s as u64) };
                    let n = if odd == 1 { n } else { bin(f, out, IntBinOp::Mul, n, inverse(odd) & mask(bits)) };
                    if s == 0 || odd == 1 { n } else { bin(f, out, IntBinOp::And, n, mask(bits - s)) }
                }
            }
        }
        false => {
            let n = emit(f, out, &c.dist, ty);
            match c.by {
                1 => n,
                by if by.is_power_of_two() => bin(f, out, IntBinOp::LShr, n, s as u64),
                by => bin(f, out, IntBinOp::UDiv, n, by),
            }
        }
    };
    let Some((op, a, b)) = c.guard else { return n };
    let (lhs, rhs) = (emit(f, out, &a, ty), emit(f, out, &b, ty));
    let cond = push(f, out, Ty::I8, |dst| Inst::ICmp { dst, ty, op, lhs, rhs });
    let zero = push(f, out, ty, |dst| Inst::Const { dst, ty, val: 0 });
    push(f, out, ty, |dst| Inst::Select { dst, ty, cond, tval: n, fval: zero })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::interp::{End, run_with};
    use crate::ir::AbiReg;

    const OPS: [ICmpOp; 9] = [
        ICmpOp::Ne,
        ICmpOp::ULt,
        ICmpOp::ULe,
        ICmpOp::UGt,
        ICmpOp::UGe,
        ICmpOp::SLt,
        ICmpOp::SLe,
        ICmpOp::SGt,
        ICmpOp::SGe,
    ];

    /// How the limit (and the start) of a [`counter`] loop is given.
    #[derive(Clone, Copy, Debug, PartialEq)]
    enum Src {
        /// A parameter as it comes.
        Param,
        /// A parameter with only these bits kept.
        Masked(u64),
        /// `start + k * parameter`.
        Multiple(u64),
        Const(u64),
    }

    #[derive(Clone, Copy, Debug)]
    struct Shape {
        op: ICmpOp,
        step: i64,
        /// The test is at the top (else after the body).
        top: bool,
        /// It looks at the stepped counter.
        next: bool,
        /// `limit op counter`, and the branch leaves where the inverse holds.
        swapped: bool,
        /// The loop is only entered if `start op limit`.
        guarded: bool,
        start: Src,
        limit: Src,
    }

    /// `i = start; loop { .. if !(i op limit) break; i += step }` on bytes; returns also the counter, its zero and its
    /// sign extension. Blocks: 0 entry, 1 header, 2 latch, 3 exit.
    fn counter(s: Shape) -> (SsaFn, [Val; 3]) {
        let ty = Ty::I8;
        let mut f = SsaFn::new(0, "counter".into());
        for _ in 0..4 {
            f.new_block();
        }
        let ps = [f.new_val(ty), f.new_val(ty)];
        for (n, &dst) in ps.iter().enumerate() {
            f.blocks[0].insts.push(Inst::Param { dst, ty, reg: AbiReg::Gpr(n as u8) });
        }
        let mut pre = Vec::new();
        let mut source = |f: &mut SsaFn, src: Src, p: Val, start: Option<Val>| match src {
            Src::Param => p,
            Src::Masked(imm) => {
                push(f, &mut pre, ty, |dst| Inst::IntBinImm { dst, ty, op: IntBinOp::And, lhs: p, imm })
            }
            Src::Const(val) => push(f, &mut pre, ty, |dst| Inst::Const { dst, ty, val }),
            Src::Multiple(imm) => {
                let m = push(f, &mut pre, ty, |dst| Inst::IntBinImm { dst, ty, op: IntBinOp::Mul, lhs: p, imm });
                let lhs = start.expect("only for limits");
                push(f, &mut pre, ty, |dst| Inst::IntBin { dst, ty, op: IntBinOp::Add, lhs, rhs: m })
            }
        };
        let start = source(&mut f, s.start, ps[0], None);
        let limit = source(&mut f, s.limit, ps[1], Some(start));
        f.blocks[0].insts.extend(pre);
        f.blocks[0].term = match s.guarded {
            false => Terminator::Jump(BlockId(1)),
            true => {
                let (then_bb, else_bb) = (BlockId(1), BlockId(3));
                Terminator::BrICmp { ty, op: s.op, lhs: start, rhs: limit, then_bb, else_bb }
            }
        };
        let (i, next) = (f.new_val(ty), f.new_val(ty));
        f.blocks[1].phis.push(Phi { dst: i, ty, args: vec![(BlockId(0), start), (BlockId(2), next)] });
        let mut body = Vec::new();
        let z = push(&mut f, &mut body, Ty::I32, |dst| Inst::ZExt { dst, dst_ty: Ty::I32, src_ty: ty, src: i });
        let x = push(&mut f, &mut body, Ty::I32, |dst| Inst::SExt { dst, dst_ty: Ty::I32, src_ty: ty, src: i });
        body.push(Inst::IntBinImm { dst: next, ty, op: IntBinOp::Add, lhs: i, imm: s.step as u64 & 0xff });
        f.blocks[1].insts = body;
        let tested = if s.next { next } else { i };
        let term = if s.swapped {
            let op = s.op.invert().swap();
            Terminator::BrICmp { ty, op, lhs: limit, rhs: tested, then_bb: BlockId(3), else_bb: BlockId(2) }
        } else {
            Terminator::BrICmp { ty, op: s.op, lhs: tested, rhs: limit, then_bb: BlockId(2), else_bb: BlockId(3) }
        };
        f.blocks[2].term = Terminator::Jump(BlockId(1));
        if s.top {
            f.blocks[1].term = term;
        } else {
            // The test moves to a block of its own; block 2 stays the latch.
            let b = f.new_block();
            f.blocks[1].term = Terminator::Jump(b);
            f.blocks[b.index()].term = term;
        }
        f.blocks[3].term = Terminator::Ret(Vec::new());
        f.verify().unwrap();
        (f, [i, z, x])
    }

    fn eval(l: &Lin, vals: &[Option<u64>], f: &SsaFn) -> u64 {
        let get = |v: Val| vals[v.index()].expect("available in the preheader");
        let sum = l.terms().iter().fold(l.c, |s, &(a, k)| {
            let x = match a {
                Atom::Val(v) | Atom::ZExt(v) => get(v),
                Atom::SExt(v) => signed(get(v), f.val_ty(v).bits()) as u64,
                Atom::Mul(x, y) => get(x).wrapping_mul(get(y)),
            };
            s.wrapping_add(x.wrapping_mul(k))
        });
        sum & mask(l.bits)
    }

    /// Checks every claim about one loop against running it with all the given parameters; returns whether it has a
    /// count, and whether the counter is known not to wrap.
    fn check(s: Shape, args: &[(u64, u64)]) -> (bool, bool, bool) {
        let (f, [i, z, x]) = counter(s);
        let (dom, preds) = DomTree::compute_with_preds(&f);
        let forest = LoopForest::build(&f, &dom, &preds);
        let defs = Defs::new(&f);
        let mut se = Scev::new(&f, &dom, &forest, &defs, 0);
        let recs = [i, z, x].map(|v| se.rec(v));
        let ri = recs[0].expect("a counter");
        assert_eq!((recs[1].is_some(), recs[2].is_some()), (ri.nuw, ri.nsw), "{s:?}");
        // It does not matter what is asked first.
        let mut other = Scev::new(&f, &dom, &forest, &defs, 0);
        other.exits();
        assert_eq!([x, z, i].map(|v| other.rec(v)), [recs[2], recs[1], recs[0]], "{s:?}");
        let trip = se.trip();
        // The same function, computing the count at the end of the entry block.
        let mut g = f.clone();
        let mut pre = Vec::new();
        let n = trip.map(|c| emit_count(&mut g, &mut pre, &c));
        let bound = trip.and_then(|c| c.bound()).map(|b| emit(&mut g, &mut pre, &b, Ty::I8));
        g.blocks[0].insts.extend(pre);
        g.verify().unwrap();
        for &(a, b) in args {
            let what = || format!("{s:?} start {a} limit {b}: {trip:?} {ri:?}");
            let (mut iter, mut first) = (0u64, Vec::new());
            let r = run_with(&g, &[a, b], 1000, |bb, vals| {
                if bb == BlockId(0) {
                    first = vals.to_vec();
                }
                if bb != BlockId(1) {
                    return;
                }
                for (v, r) in [i, z, x].iter().zip(&recs) {
                    let Some(r) = r else { continue };
                    let at = eval(&r.start, &first, &g).wrapping_add(eval(&r.step, &first, &g).wrapping_mul(iter));
                    assert_eq!(vals[v.index()], Some(at & mask(r.start.bits)), "{}", what());
                    let far = r.step.sconst().unwrap() as i128 * iter as i128;
                    let u = eval(&r.start, &first, &g);
                    let inside = |at: i128, sext| {
                        let (lo, hi) = range(r.start.bits, sext);
                        (lo..=hi).contains(&(at + far))
                    };
                    if v == &i {
                        assert!(!r.nuw || inside(u as i128, false), "{}", what());
                        assert!(!r.nsw || inside(signed(u, 8) as i128, true), "{}", what());
                    }
                }
                iter += 1;
            });
            let Some(n) = n else { continue };
            assert_eq!(r.end, End::Ret(Vec::new()), "{}", what());
            if iter == 0 {
                assert!(s.guarded);
                continue;
            }
            assert_eq!(first[n.index()], Some(iter - 1), "{}", what());
            if let Some(b) = bound
                && trip.unwrap().guard.is_none()
            {
                assert!(first[b.index()] >= Some(iter - 1), "{}", what());
            }
        }
        (trip.is_some(), ri.nuw, ri.nsw)
    }

    fn all_args() -> Vec<(u64, u64)> {
        // Every value near the ends and the middle of the range, some between.
        let pick = |x: &u64| [0u64, 127, 255].iter().any(|e| x.abs_diff(*e) < 4) || x.is_multiple_of(29);
        let xs: Vec<u64> = (0..256).filter(pick).collect();
        xs.iter().flat_map(|&a| xs.iter().map(move |&b| (a, b))).collect()
    }

    #[test]
    fn every_claim_about_byte_counters_holds() {
        let args = all_args();
        let mut found = 0;
        for op in OPS {
            for step in [1, -1, 2, -2, 3, -3, 4, 5, -7, 16, 100, -128] {
                for flags in 0..16 {
                    let (top, next, swapped) = (flags & 1 != 0, flags & 2 != 0, flags & 4 != 0);
                    let guarded = flags & 8 != 0;
                    for (start, limit) in [
                        (Src::Param, Src::Param),
                        (Src::Param, Src::Masked(0x3f)),
                        (Src::Param, Src::Multiple(step as u64 & 0xff)),
                        (Src::Param, Src::Multiple(12)),
                        (Src::Const(0), Src::Param),
                        (Src::Const(0), Src::Masked(0x7c)),
                        (Src::Masked(0x7f), Src::Const(100)),
                        (Src::Param, Src::Const(0)),
                    ] {
                        found +=
                            u32::from(check(Shape { op, step, top, next, swapped, guarded, start, limit }, &args).0);
                    }
                }
            }
        }
        assert!(found > 1500, "only {found} loops have a count");
    }

    #[test]
    fn every_claim_about_constant_byte_loops_holds() {
        let ends = [0u64, 1, 2, 3, 5, 100, 126, 127, 128, 129, 200, 252, 254, 255];
        for op in OPS {
            for step in [1, -1, 2, 3, -4, 7, 64, -128] {
                for flags in 0..8 {
                    for a in ends {
                        for b in ends {
                            let (start, limit) = (Src::Const(a), Src::Const(b));
                            let (top, next, guarded) = (flags & 1 != 0, flags & 2 != 0, flags & 4 != 0);
                            check(Shape { op, step, top, next, swapped: false, guarded, start, limit }, &[(0, 0)]);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn what_is_known_and_what_is_not() {
        let shape = |op, step, next, start, limit| {
            let (top, swapped, guarded) = (true, false, false);
            Shape { op, step, top, next, swapped, guarded, start, limit }
        };
        let known = |s| check(s, &[(0, 9)]);
        // `for i in s..n`: a count, and no wrap in the order that is compared.
        assert_eq!(known(shape(ICmpOp::ULt, 1, false, Src::Param, Src::Param)), (true, true, false));
        assert_eq!(known(shape(ICmpOp::SLt, 1, false, Src::Param, Src::Param)), (true, false, true));
        // `i <= n` never ends for the largest `n`, and `i += 2` may jump over it.
        assert_eq!(known(shape(ICmpOp::ULe, 1, false, Src::Param, Src::Param)), (false, false, false));
        assert_eq!(known(shape(ICmpOp::ULt, 2, false, Src::Param, Src::Param)), (false, false, false));
        assert_eq!(known(shape(ICmpOp::ULt, 2, false, Src::Param, Src::Masked(0x3f))), (true, true, false));
        // `p != end`: how far it is must be a multiple of the step.
        assert_eq!(known(shape(ICmpOp::Ne, 1, false, Src::Param, Src::Param)), (true, false, false));
        assert_eq!(known(shape(ICmpOp::Ne, 4, false, Src::Param, Src::Param)), (false, false, false));
        assert_eq!(known(shape(ICmpOp::Ne, 4, false, Src::Param, Src::Multiple(4))), (true, false, false));
        // `loop { i += 1; if i >= n { break } }` steps once before it looks: from 255 that wraps, and is counted from 0.
        assert_eq!(known(shape(ICmpOp::ULt, 1, true, Src::Param, Src::Param)), (true, false, false));
        assert_eq!(known(shape(ICmpOp::ULt, 1, true, Src::Const(0), Src::Param)), (true, true, false));
        // Behind `if i < n` it is the loop with its test at the top.
        let rotated = Shape { top: false, guarded: true, ..shape(ICmpOp::ULt, 1, true, Src::Param, Src::Param) };
        assert_eq!(known(rotated), (true, true, false));
    }

    #[test]
    fn a_value_from_the_iteration_before() {
        // `late` is `i` one iteration ago, and began one step before it, or somewhere else.
        for (before, known) in [(7, true), (8, false)] {
            let mut f = SsaFn::new(0, "late".into());
            for _ in 0..3 {
                f.new_block();
            }
            let [n, a, b, i, late, next] = [(); 6].map(|_| f.new_val(Ty::I64));
            f.params.push((crate::ir::AbiReg::Gpr(0), Ty::I64, n));
            let konst = |dst, val| Inst::Const { dst, ty: Ty::I64, val };
            f.blocks[0].insts =
                vec![Inst::Param { dst: n, ty: Ty::I64, reg: crate::ir::AbiReg::Gpr(0) }, konst(a, 10), konst(b, before)];
            f.blocks[0].term = Terminator::Jump(BlockId(1));
            let phi = |dst, from, back| Phi { dst, ty: Ty::I64, args: vec![(BlockId(0), from), (BlockId(1), back)] };
            f.blocks[1].phis = vec![phi(i, a, next), phi(late, b, i)];
            f.blocks[1].insts = vec![Inst::IntBinImm { dst: next, ty: Ty::I64, op: IntBinOp::Add, lhs: i, imm: 3 }];
            let (then_bb, else_bb) = (BlockId(1), BlockId(2));
            f.blocks[1].term = Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::Ne, lhs: next, rhs: n, then_bb, else_bb };
            f.blocks[2].term = Terminator::Ret(Vec::new());
            let (dom, preds) = DomTree::compute_with_preds(&f);
            let (forest, defs) = (LoopForest::build(&f, &dom, &preds), Defs::new(&f));
            let r = Scev::new(&f, &dom, &forest, &defs, 0).rec(late);
            let want = (Lin::konst_of(64, before), Lin::konst_of(64, 3));
            assert_eq!(r.map(|r| (r.start, r.step)), known.then_some(want));
        }
    }

    #[test]
    fn combinations_cancel_and_divide() {
        let (a, b) = (Lin::atom(64, Atom::Val(Val(1))), Lin::atom(64, Atom::Val(Val(2))));
        let end = a.add_scaled(&b, 24).unwrap().add(&Lin::konst_of(64, 48)).unwrap();
        let len = end.sub(&a).unwrap();
        assert_eq!(len.div_exact(24), b.add(&Lin::konst_of(64, 2)));
        assert_eq!(len.div_exact(-24), len.div_exact(24).map(|l| l.scale(u64::MAX)));
        assert_eq!(len.div_exact(16), None);
        assert!(len.sub(&len).unwrap().is_zero());
        let many = (0..9).try_fold(Lin::konst_of(64, 0), |l, i| l.add(&Lin::atom(64, Atom::Val(Val(i)))));
        assert_eq!(many, None);
    }
}
