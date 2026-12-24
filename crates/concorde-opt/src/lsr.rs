//! Strength reduction: what a loop computes over and over from its counter.
//!
//! [`addresses`] gives accesses that move along together a pointer of their own:
//!
//! ```text
//!     loop { x = a[i]; y = a[i + 1]; z = a[i + 2]; i += 3 }      loop { x = p[0]; y = p[1]; z = p[2]; p += 3; i += 3 }
//! ```
//!
//! It does so where more instructions go than come. An access like `a[i]` needs none for its address, so a loop with one
//! counter and several arrays stays as it is.
//!
//! [`countdown`] replaces a counter that is only there to end the loop by one that runs down to 0, which needs no
//! comparison.

use concorde_cpu::FxMap;

use crate::ir::{BlockId, DomTree, ICmpOp, Inst, IntBinOp, Phi, SsaFn, Terminator, Ty, Val};
use crate::loops::LoopForest;
use crate::scev::{Atom, Count, Defs, Lin, Scev, emit, emit_count};
use crate::unroll::entry;

/// Loops of a function that are looked at, and accesses and pointers of one.
const MAX_LOOPS: usize = 64;
const MAX_ACCESSES: usize = 256;
const MAX_GROUPS: usize = 12;
/// How far a member may be from its group's pointer.
const FAR: i64 = 4096;

/// Accesses at constant distances from each other, on every iteration.
struct Group {
    /// The address of the first member on the first iteration, and what is added to it each time.
    start: Lin,
    step: Lin,
    /// Block, index and distance from the first member.
    members: Vec<(usize, usize, i32)>,
}

struct Pass<'a> {
    f: &'a SsaFn,
    dom: DomTree,
    forest: LoopForest,
    defs: Defs,
    uses: Vec<u32>,
    x64: bool,
}

/// What is to be done to one loop.
struct Plan {
    header: BlockId,
    latch: BlockId,
    groups: Vec<Group>,
    /// Instructions nobody needs any more then.
    dead: Vec<(usize, usize)>,
}

fn count_uses(f: &SsaFn) -> Vec<u32> {
    let mut uses = vec![0u32; f.val_ty.len()];
    let mut note = |v: Val| uses[v.index()] += 1;
    for b in &f.blocks {
        b.phis.iter().flat_map(|p| &p.args).for_each(|a| note(a.1));
        b.insts.iter().for_each(|i| i.for_each_use(&mut note));
        b.term.for_each_use(&mut note);
    }
    uses
}

fn unwinds(f: &SsaFn, b: BlockId) -> bool {
    matches!(f.blocks[b.index()].insts.last(), Some(Inst::Call(c)) if c.lpad.is_some())
}

/// Address (a value and a constant, or a value and an index), size of an access.
enum At {
    Off(Val, i32),
    Idx(Val, Val, u8),
}

fn access(i: &Inst) -> Option<(At, u32)> {
    Some(match *i {
        Inst::Load { ty, ptr, off, .. } | Inst::Store { ty, ptr, off, .. } => (At::Off(ptr, off), ty.bytes()),
        Inst::LoadIdx { ty, base, idx, scale, .. } | Inst::StoreIdx { ty, base, idx, scale, .. } => {
            (At::Idx(base, idx, scale), ty.bytes())
        }
        Inst::VecLoad { ptr, off, .. } | Inst::VecStore { ptr, off, .. } => (At::Off(ptr, off), 16),
        _ => return None,
    })
}

/// The access `i` at `p + d` instead.
fn moved(i: &Inst, p: Val, d: i32) -> Inst {
    match *i {
        Inst::Load { dst, ty, .. } | Inst::LoadIdx { dst, ty, .. } => Inst::Load { dst, ty, ptr: p, off: d },
        Inst::Store { ty, val, .. } | Inst::StoreIdx { ty, val, .. } => Inst::Store { ty, ptr: p, off: d, val },
        Inst::VecLoad { dst, .. } => Inst::VecLoad { dst, ptr: p, off: d },
        Inst::VecStore { val, .. } => Inst::VecStore { ptr: p, off: d, val },
        _ => unreachable!("no access"),
    }
}

/// Gives groups of accesses pointers of their own. Returns how many.
pub fn addresses(f: &mut SsaFn, x64: bool) -> usize {
    let accesses = f.blocks.iter().filter(|b| b.loop_depth > 0).flat_map(|b| &b.insts).filter_map(access);
    if accesses.take(1).count() == 0 {
        return 0;
    }
    let (dom, preds) = DomTree::compute_with_preds(f);
    let forest = LoopForest::build(f, &dom, &preds);
    if forest.is_empty() || forest.loops.len() > MAX_LOOPS {
        return 0;
    }
    let pass = Pass { defs: Defs::new(f), uses: count_uses(f), f, dom, forest, x64 };
    let plans: Vec<Plan> = (0..pass.forest.loops.len()).filter_map(|l| pass.plan(l)).collect();
    let n = plans.iter().map(|p| p.groups.len()).sum();
    apply(f, plans);
    n
}

impl Pass<'_> {
    fn plan(&self, l: usize) -> Option<Plan> {
        let lp = &self.forest.loops[l];
        let [latch] = lp.latches[..] else { return None };
        if lp.header == BlockId::ENTRY || self.f.blocks[lp.header.index()].is_cold || unwinds(self.f, latch) {
            return None;
        }
        let mut scev = Scev::new(self.f, &self.dom, &self.forest, &self.defs, l);
        let groups = self.groups(&mut scev, l);
        if groups.is_empty() {
            return None;
        }
        let count = scev.exits().into_iter().find(|c| c.block == latch && c.stay == lp.header);
        if count.as_ref().and_then(|c| c.konst).is_some_and(|n| n < 4) {
            return None;
        }
        let gain = |set: &[usize]| self.gain(l, latch, count.as_ref(), &groups, set);
        // All of them, or one after the other while it pays.
        let all: Vec<usize> = (0..groups.len()).collect();
        let mut best: (i64, Vec<usize>) = (0, Vec::new());
        if all.len() <= self.pointers() {
            best = best.max((gain(&all), all.clone()));
        }
        let mut set: (i64, Vec<usize>) = (0, Vec::new());
        while set.1.len() < self.pointers().min(all.len()) {
            let with = |&g: &usize| [&set.1[..], &[g]].concat();
            let next = all.iter().filter(|g| !set.1.contains(g)).map(with).map(|s| (gain(&s), s));
            let Some(next) = next.max_by_key(|x| (x.0, std::cmp::Reverse(x.1.clone()))) else { break };
            if next.0 <= set.0 {
                break;
            }
            set = next;
        }
        if set.0 > best.0 {
            best = set;
        }
        let (gain, mut set) = best;
        // In front of the loop, the pointers have to be computed once.
        let before: usize = set.iter().map(|&g| price(&groups[g].start) + price(&groups[g].step)).sum();
        if gain <= 0 || before as i64 > 2 * gain + 2 {
            return None;
        }
        set.sort_unstable();
        let dead = self.dead(l, &groups, &set).1;
        let mut at = 0;
        let mut chosen = groups;
        chosen.retain(|_| {
            at += 1;
            set.contains(&(at - 1))
        });
        Some(Plan { header: lp.header, latch, groups: chosen, dead })
    }

    /// Registers that may be spent on pointers.
    fn pointers(&self) -> usize {
        if self.x64 { 4 } else { 8 }
    }

    fn groups(&self, scev: &mut Scev, l: usize) -> Vec<Group> {
        // What the members of a group have in common, with their addresses' constant parts.
        type Members = Vec<(i64, usize, usize, u32)>;
        let mut found: Vec<(Lin, Lin, Members)> = Vec::new();
        let mut n = 0;
        for &b in &self.forest.loops[l].blocks {
            if self.forest.of_block[b.index()] as usize != l {
                continue;
            }
            for (i, inst) in self.f.blocks[b.index()].insts.iter().enumerate() {
                let Some((at, size)) = access(inst) else { continue };
                n += 1;
                if n > MAX_ACCESSES {
                    return Vec::new();
                }
                let rec = match at {
                    At::Off(p, off) => scev.rec(p).and_then(|mut r| {
                        r.start = r.start.add(&Lin::konst_of(r.start.bits, off as i64 as u64))?;
                        Some((r.start, r.step))
                    }),
                    At::Idx(p, x, s) if self.f.val_ty(x).bits() == 64 => {
                        scev.rec(p).zip(scev.rec(x)).and_then(|(p, x)| {
                            Some((p.start.add_scaled(&x.start, 1 << s)?, p.step.add_scaled(&x.step, 1 << s)?))
                        })
                    }
                    At::Idx(..) => None,
                };
                let Some((mut start, step)) = rec.filter(|r| r.0.bits == 64 && !r.1.is_zero()) else { continue };
                let c = std::mem::take(&mut start.c) as i64;
                match found.iter_mut().find(|g| (g.0, g.1) == (start, step)) {
                    Some(g) => g.2.push((c, b.index(), i, size)),
                    None => found.push((start, step, vec![(c, b.index(), i, size)])),
                }
            }
        }
        let mut groups = Vec::new();
        for (start, step, mut members) in found {
            members.sort_unstable();
            let mut first: Option<i64> = None;
            for (c, b, i, size) in members {
                let near = |a: i64| {
                    let d = c.wrapping_sub(a);
                    (0..FAR).contains(&d) && (d < 256 || d % size as i64 == 0)
                };
                if !first.is_some_and(near) {
                    first = Some(c);
                    let mut start = start;
                    start.c = c as u64;
                    groups.push(Group { start, step, members: Vec::new() });
                }
                let d = c.wrapping_sub(first.unwrap_or(c)) as i32;
                groups.last_mut().expect("a group").members.push((b, i, d));
            }
        }
        if groups.len() > MAX_GROUPS { Vec::new() } else { groups }
    }

    /// How often the values that `set` does not need any more are used less, and which instructions go with that.
    fn dead(&self, l: usize, groups: &[Group], set: &[usize]) -> (FxMap<u32, u32>, Vec<(usize, usize)>) {
        let mut less: FxMap<u32, u32> = FxMap::default();
        let mut dead: Vec<(usize, usize)> = Vec::new();
        let mut todo: Vec<Val> = Vec::new();
        for &(b, i, _) in set.iter().flat_map(|&g| &groups[g].members) {
            match access(&self.f.blocks[b].insts[i]) {
                Some((At::Off(p, _), _)) => todo.push(p),
                Some((At::Idx(p, x, _), _)) => todo.extend([p, x]),
                None => {}
            }
        }
        while let Some(v) = todo.pop() {
            let n = less.entry(v.0).or_insert(0);
            *n += 1;
            if *n < self.uses[v.index()] || self.forest.of_block[self.defs.block(v).index()] as usize != l {
                continue;
            }
            let Some((at, inst)) = self.defs.pos(v).zip(self.defs.inst(self.f, v)) else { continue };
            if pure(inst) {
                dead.push(at);
                inst.for_each_use(|u| todo.push(u));
            }
        }
        (less, dead)
    }

    /// What an iteration saves with pointers for the groups in `set`, in halves of an instruction.
    fn gain(&self, l: usize, latch: BlockId, count: Option<&Count>, groups: &[Group], set: &[usize]) -> i64 {
        let (less, dead) = self.dead(l, groups, set);
        let gone: i64 = dead.iter().map(|&(b, i)| self.weight(&self.f.blocks[b].insts[i])).sum();
        let none = FxMap::default();
        let ends = |less| count.is_some_and(|c| self.only_ends(latch, c, less));
        let counter = if ends(&less) && !ends(&none) { 2 } else { 0 };
        // An access can step its pointer in passing. The processor still has to add, but only that.
        let steps =
            |g: &usize| if !self.x64 && groups[*g].step.sconst().is_some_and(|s| s.abs() < 256) { 1 } else { 2 };
        gone + counter - set.iter().map(steps).sum::<i64>()
    }

    fn weight(&self, i: &Inst) -> i64 {
        match i {
            Inst::Const { .. } | Inst::Copy { .. } | Inst::Bitcast { .. } | Inst::Trunc { .. } => 0,
            // An address on x86-64 has room for an index and a constant.
            Inst::PtrIdx { .. } | Inst::IntBinImm { op: IntBinOp::Add | IntBinOp::Sub, .. } if self.x64 => 0,
            Inst::IntBin { op: IntBinOp::Mul, .. } | Inst::IntBinImm { op: IntBinOp::Mul, .. } | Inst::MAdd { .. } => 4,
            _ => 2,
        }
    }

    /// Whether a counter is there for the test `c` at the end of the loop only, if values are used `less` than now.
    fn only_ends(&self, latch: BlockId, c: &Count, less: &FxMap<u32, u32>) -> bool {
        self.ending(latch, c, less).is_some()
    }

    /// The phi of that counter.
    fn ending(&self, latch: BlockId, c: &Count, less: &FxMap<u32, u32>) -> Option<Val> {
        let uses = |v: Val| self.uses[v.index()] - less.get(&v.0).unwrap_or(&0);
        if !cheap(c) {
            return None;
        }
        let by_test = |v: Val| match self.f.blocks[latch.index()].term {
            Terminator::BrICmp { lhs, rhs, .. } => lhs == v || rhs == v,
            // (If it is a countdown already, there is nothing to gain.)
            Terminator::BrICmpImm { op, lhs, imm, .. } => lhs == v && !(op == ICmpOp::Ne && imm == 0),
            Terminator::BrIf { cond, .. } => {
                let mut used = false;
                self.defs.inst(self.f, cond).into_iter().for_each(|i| i.for_each_use(|u| used |= u == v));
                used && uses(cond) == 1
            }
            _ => false,
        };
        let header = &self.f.blocks[c.stay.index()];
        header.phis.iter().find_map(|p| {
            let next = p.args.iter().find(|a| a.0 == latch)?.1;
            let steps = match *self.defs.inst(self.f, next)? {
                Inst::IntBinImm { op: IntBinOp::Add | IntBinOp::Sub, lhs, .. } => lhs == p.dst,
                _ => false,
            };
            (steps && uses(p.dst) == 1 && uses(next) == 2 && by_test(next)).then_some(p.dst)
        })
    }
}

/// Whether the count takes only a few instructions to compute.
fn cheap(c: &Count) -> bool {
    c.konst.is_some() || c.guard.is_none() && c.by.is_power_of_two() && price(&c.dist) <= 3
}

/// The instructions that compute `l`, roughly.
fn price(l: &Lin) -> usize {
    let one = |&(a, k): &(Atom, u64)| 1 + usize::from(k != 1) + usize::from(matches!(a, Atom::Mul(..)));
    (l.terms().iter().map(one).sum::<usize>() + usize::from(l.c != 0)).saturating_sub(1)
}

fn pure(i: &Inst) -> bool {
    use IntBinOp::{SDiv, SRem, UDiv, URem};
    match i {
        Inst::IntBin { op, .. } | Inst::IntBinImm { op, .. } => !matches!(op, SDiv | SRem | UDiv | URem),
        Inst::Const { .. } | Inst::Copy { .. } | Inst::Bitcast { .. } | Inst::Trunc { .. } | Inst::ZExt { .. } => true,
        Inst::SExt { .. } | Inst::PtrIdx { .. } | Inst::MAdd { .. } => true,
        _ => false,
    }
}

fn apply(f: &mut SsaFn, plans: Vec<Plan>) {
    let mut dead: Vec<(usize, usize)> = Vec::new();
    let mut steps: Vec<(BlockId, Inst)> = Vec::new();
    for p in &plans {
        let before = entry(f, p.header, &[p.latch]);
        for g in &p.groups {
            let mut out = Vec::new();
            let start = emit(f, &mut out, &g.start, Ty::Ptr);
            let (ptr, next) = (f.new_val(Ty::Ptr), f.new_val(Ty::Ptr));
            // Plain arithmetic, as in `emit`, not `Inst::address_step`: the last step leads past the object's end, and the
            // start may lie in front of it.
            let ty = Ty::I64;
            let step = match g.step.sconst() {
                Some(s) if s < 0 => {
                    Inst::IntBinImm { dst: next, ty, op: IntBinOp::Sub, lhs: ptr, imm: s.unsigned_abs() }
                }
                Some(s) => Inst::IntBinImm { dst: next, ty, op: IntBinOp::Add, lhs: ptr, imm: s as u64 },
                None => {
                    let rhs = emit(f, &mut out, &g.step, ty);
                    Inst::IntBin { dst: next, ty, op: IntBinOp::Add, lhs: ptr, rhs }
                }
            };
            steps.push((p.latch, step));
            f.blocks[before.index()].insts.extend(out);
            let args = vec![(before, start), (p.latch, next)];
            f.blocks[p.header.index()].phis.push(Phi { dst: ptr, ty: Ty::Ptr, args });
            for &(b, i, d) in &g.members {
                let inst = &mut f.blocks[b].insts[i];
                *inst = moved(inst, ptr, d);
            }
        }
        dead.extend(&p.dead);
    }
    dead.sort_unstable();
    for (b, i) in dead.into_iter().rev() {
        f.blocks[b].insts.remove(i);
    }
    steps.into_iter().for_each(|(b, i)| f.blocks[b.index()].insts.push(i));
}

/// Lets counters that only end their loop run down to 0. Returns how many.
pub fn countdown(f: &mut SsaFn) -> usize {
    let (dom, preds) = DomTree::compute_with_preds(f);
    let forest = LoopForest::build(f, &dom, &preds);
    if forest.is_empty() || forest.loops.len() > MAX_LOOPS {
        return 0;
    }
    let pass = Pass { defs: Defs::new(f), uses: count_uses(f), f, dom, forest, x64: false };
    let mut found: Vec<(Val, Count)> = Vec::new();
    // The steps of the old counters, and flags that were the old tests.
    let mut dead: Vec<(usize, usize)> = Vec::new();
    for (l, lp) in pass.forest.loops.iter().enumerate() {
        let [latch] = lp.latches[..] else { continue };
        if lp.header == BlockId::ENTRY || unwinds(pass.f, latch) {
            continue;
        }
        let exits = Scev::new(pass.f, &pass.dom, &pass.forest, &pass.defs, l).exits();
        let Some(c) = exits.into_iter().find(|c| c.block == latch && c.stay == lp.header) else { continue };
        if let Some(phi) = pass.ending(latch, &c, &FxMap::default()) {
            let next = pass.defs.phi(pass.f, phi).and_then(|p| p.args.iter().find(|a| a.0 == latch));
            dead.extend(next.and_then(|a| pass.defs.pos(a.1)));
            if let Terminator::BrIf { cond, .. } = pass.f.blocks[latch.index()].term {
                dead.extend(pass.defs.pos(cond));
            }
            found.push((phi, c));
        }
    }
    let n = found.len();
    for (phi, c) in found {
        let (header, latch) = (c.stay, c.block);
        let before = entry(f, header, &[latch]);
        let mut out = Vec::new();
        // The loop runs once more than the test says "go on". (If that is 2^n, counting down from 0 is right.)
        let lhs = emit_count(f, &mut out, &c);
        let ty = f.val_ty(lhs);
        let (start, count, less) = (f.new_val(ty), f.new_val(ty), f.new_val(ty));
        out.push(Inst::IntBinImm { dst: start, ty, op: IntBinOp::Add, lhs, imm: 1 });
        f.blocks[before.index()].insts.extend(out);
        let phis = &mut f.blocks[header.index()].phis;
        phis.retain(|p| p.dst != phi);
        phis.push(Phi { dst: count, ty, args: vec![(before, start), (latch, less)] });
        // (`entry` may have put a block in front of a loop that this one leaves to.)
        let mut exit = c.exit;
        f.blocks[latch.index()].for_each_succ(|s| exit = if s == header { exit } else { s });
        let end = &mut f.blocks[latch.index()];
        end.term = Terminator::BrICmpImm { ty, op: ICmpOp::Ne, lhs: less, imm: 0, then_bb: header, else_bb: exit };
        end.insts.push(Inst::IntBinImm { dst: less, ty, op: IntBinOp::Sub, lhs: count, imm: 1 });
    }
    // (Everything new is behind them.)
    dead.sort_unstable();
    for (b, i) in dead.into_iter().rev() {
        f.blocks[b].insts.remove(i);
    }
    n
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testgen::{self, Build, Rng};

    fn stats(f: &SsaFn) -> (usize, usize) {
        let (dom, preds) = DomTree::compute_with_preds(f);
        let forest = LoopForest::build(f, &dom, &preds);
        let inside = |b: usize| forest.of_block[b] != crate::loops::NONE;
        let blocks = (0..f.blocks.len()).filter(|&b| inside(b)).map(|b| &f.blocks[b]);
        (blocks.clone().map(|b| b.insts.len()).sum(), blocks.map(|b| b.phis.len()).sum())
    }

    /// `for i in 0..n & 31 { .. }` over a stack slot, with random accesses at `a + i * k + c`.
    fn walk(seed: u64) -> SsaFn {
        use IntBinOp::*;
        let mut r = Rng(seed);
        let (mut b, p) = Build::new(3, 3);
        let slot = b.f.new_slot(2048, 8, u32::MAX);
        let base = b.def(Ty::Ptr, |dst| Inst::StackAddr { dst, slot, off: 0 });
        for k in 0..256 {
            let x = b.imm(Mul, p[1], 2 * k + 1);
            b.push(Inst::Store { ty: Ty::I64, ptr: base, off: 8 * k as i32, val: x });
        }
        let start = [0, 3, 40][r.below(3)];
        let (zero, n) = (b.konst(start), b.imm(And, p[0], 31));
        let end = b.imm(Add, n, start);
        b.br(ICmpOp::Ne, end, zero, 1, 2);
        b.to(1);
        let (i, sum) = (b.phi(&[(0, zero)]), b.phi(&[(0, p[2])]));
        let mut s = sum;
        for _ in 0..1 + r.below(6) {
            let c = r.below(5) as u64;
            let at = match r.below(4) {
                0 => i,
                1 => b.imm(Add, i, c),
                2 => {
                    let x = b.imm(Mul, i, 3);
                    b.imm(Add, x, c)
                }
                _ => b.imm(Sub, i, 0),
            };
            let off = 8 * r.below(4) as i32;
            match r.below(5) {
                0 => b.push(Inst::StoreIdx { ty: Ty::I64, base, idx: at, scale: 3, val: s }),
                1 => {
                    let ptr = b.def(Ty::Ptr, |dst| Inst::PtrIdx { dst, base, idx: at, scale: 3 });
                    let val = b.def(Ty::I32, |dst| Inst::Trunc { dst, dst_ty: Ty::I32, src_ty: Ty::I64, src: s });
                    b.push(Inst::Store { ty: Ty::I32, ptr, off, val });
                }
                2 => {
                    let ptr = b.def(Ty::Ptr, |dst| Inst::PtrIdx { dst, base, idx: at, scale: 3 });
                    let x = b.def(Ty::I64, |dst| Inst::Load { dst, ty: Ty::I64, ptr, off });
                    s = b.bin(Xor, s, x);
                }
                _ => {
                    let x = b.def(Ty::I64, |dst| Inst::LoadIdx { dst, ty: Ty::I64, base, idx: at, scale: 3 });
                    s = b.bin(Add, s, x);
                }
            }
            s = b.imm(Mul, s, 0x9E37_79B9);
        }
        let i1 = b.imm(Add, i, 1);
        b.arg(i, 1, i1);
        b.arg(sum, 1, s);
        if r.one_in(4) {
            s = b.bin(Xor, s, i);
        }
        b.br(ICmpOp::Ne, i1, end, 1, 2);
        b.to(2);
        let out = b.phi(&[(0, p[2]), (1, s)]);
        // What the loop left behind.
        let mut h = out;
        for k in 0..32 {
            let x = b.def(Ty::I64, |dst| Inst::Load { dst, ty: Ty::I64, ptr: base, off: 8 * k });
            h = b.imm(Mul, h, 31);
            h = b.bin(Add, h, x);
        }
        b.ret(&[h]);
        b.f
    }

    #[test]
    fn walks_do_the_same_with_fewer_instructions() {
        let (mut groups, mut downs, mut less) = (0, 0, 0);
        for seed in 0..3000 {
            let f = walk(seed);
            f.verify().unwrap_or_else(|e| panic!("{seed}: {e}"));
            let mut g = f.clone();
            crate::loop_opt::set_loop_depths(&mut g);
            groups += addresses(&mut g, seed % 3 == 0);
            g.verify().unwrap_or_else(|e| panic!("{seed}: {e}\n{}", crate::dump::text(&g)));
            testgen::same(&f, &g, seed).unwrap_or_else(|e| panic!("{seed}: {e}\n{}", crate::dump::text(&g)));
            downs += countdown(&mut g);
            g.verify().unwrap_or_else(|e| panic!("{seed}: {e}\n{}", crate::dump::text(&g)));
            testgen::same(&f, &g, seed).unwrap_or_else(|e| panic!("{seed}: {e}\n{}", crate::dump::text(&g)));
            assert!(testgen::object_steps(&g) <= testgen::object_steps(&f), "{seed}: {}", crate::dump::text(&g));
            let (a, b) = (stats(&f).0, stats(&g).0);
            assert!(b <= a + 1, "{seed}: {a} {b}\n{}", crate::dump::text(&g));
            less += a as i64 - b as i64;
        }
        assert!(groups > 1000 && downs > 300 && less > 3000, "{groups} {downs} {less}");
    }

    #[test]
    fn random_functions_do_the_same() {
        let mut n = 0;
        for seed in 0..20_000 {
            let f = testgen::function(seed);
            let mut g = f.clone();
            crate::loop_opt::set_loop_depths(&mut g);
            n += addresses(&mut g, seed % 2 == 0) + countdown(&mut g);
            g.verify().unwrap_or_else(|e| panic!("{seed}: {e}"));
            testgen::same(&f, &g, seed).unwrap_or_else(|e| panic!("{seed}: {e}\n{}", crate::dump::text(&g)));
        }
        assert!(n > 40, "{n}");
    }

    /// A block put in front of a loop is where the loop before it leaves to from then on.
    #[test]
    fn a_loop_right_after_a_loop() {
        for n in 2..5 {
            let f = testgen::loops_in_a_row(n, ICmpOp::Ne);
            let mut g = f.clone();
            assert_eq!(countdown(&mut g), n as usize);
            g.verify().unwrap_or_else(|e| panic!("{e}\n{}", crate::dump::text(&g)));
            (0..40).for_each(|seed| testgen::same(&f, &g, seed).unwrap_or_else(|e| panic!("{e}")));
        }
    }

    /// `for i in 0..n { s += a[i] * b[i] }` needs no pointers: the counter serves both arrays.
    #[test]
    fn two_arrays_share_the_counter() {
        let (mut b, p) = Build::new(3, 3);
        let zero = b.konst(0);
        b.br_imm(ICmpOp::Ne, p[2], 0, 1, 2);
        b.to(1);
        let (i, s) = (b.phi(&[(0, zero)]), b.phi(&[(0, zero)]));
        let x = b.def(Ty::I64, |dst| Inst::LoadIdx { dst, ty: Ty::I64, base: p[0], idx: i, scale: 3 });
        let y = b.def(Ty::I64, |dst| Inst::LoadIdx { dst, ty: Ty::I64, base: p[1], idx: i, scale: 3 });
        let s1 = b.def(Ty::I64, |dst| Inst::MAdd { dst, ty: Ty::I64, lhs: x, rhs: y, acc: s, is_sub: false });
        let i1 = b.imm(IntBinOp::Add, i, 1);
        b.arg(i, 1, i1);
        b.arg(s, 1, s1);
        b.br(ICmpOp::ULt, i1, p[2], 1, 2);
        b.to(2);
        let out = b.phi(&[(0, zero), (1, s1)]);
        b.ret(&[out]);
        crate::loop_opt::set_loop_depths(&mut b.f);
        assert_eq!(addresses(&mut b.f, false), 0);
        assert_eq!(countdown(&mut b.f), 0);
    }
}
