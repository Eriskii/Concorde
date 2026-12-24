//! Running sums, products and bit sets of a loop. An iteration that adds several things to one adds them up first:
//!
//! ```text
//!     loop { s = s + a; s = s + b; s = s + c }        loop { t = a + b; t = t + c; s = s + t }
//! ```
//!
//! The next iteration has to wait for one addition then instead of three. Above all this is what several iterations put
//! into one (`unroll`) look like. Integers only: for them every order of the additions gives the same number.

use crate::ir::{Inst, IntBinOp, Phi, SsaFn, Ty, Val};

/// The only place each value is used in.
pub struct Uses(Vec<(u32, u32)>);

const NOWHERE: (u32, u32) = (u32::MAX, 0);
const MANY: (u32, u32) = (u32::MAX, 1);
/// A phi or the end of a block.
const NO_INST: (u32, u32) = (u32::MAX, 2);

impl Uses {
    pub fn new(f: &SsaFn) -> Uses {
        let mut at = vec![NOWHERE; f.val_ty.len()];
        let mut note = |v: Val, place| at[v.index()] = if at[v.index()] == NOWHERE { place } else { MANY };
        for (b, block) in f.blocks.iter().enumerate() {
            block.phis.iter().flat_map(|p| &p.args).for_each(|a| note(a.1, NO_INST));
            for (i, inst) in block.insts.iter().enumerate() {
                inst.for_each_use(|v| note(v, (b as u32, i as u32)));
            }
            block.term.for_each_use(|v| note(v, NO_INST));
        }
        Uses(at)
    }

    /// Block and index of the instruction that is the only one to use `v`, once.
    fn by(&self, v: Val) -> Option<(usize, usize)> {
        let (b, i) = self.0[v.index()];
        (b != u32::MAX).then_some((b as usize, i as usize))
    }
}

/// What a step does with the sum so far.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum What {
    Val(Val),
    Imm(u64),
    Product(Val, Val),
}

#[derive(Clone, Copy, Debug)]
struct Step {
    /// `Add` for differences too.
    op: IntBinOp,
    minus: bool,
    ty: Ty,
    what: What,
}

/// `i` as a step that adds something to `sum`, which it uses once.
fn step(i: &Inst, sum: Val) -> Option<Step> {
    use IntBinOp::{Add, And, Mul, Or, Sub, Xor};
    let (op, ty, what) = match *i {
        Inst::IntBin { ty, op: op @ (Add | Mul | And | Or | Xor), lhs, rhs, .. } if rhs == sum => {
            (op, ty, What::Val(lhs))
        }
        Inst::IntBin { ty, op: op @ (Add | Sub | Mul | And | Or | Xor), lhs, rhs, .. } if lhs == sum => {
            (op, ty, What::Val(rhs))
        }
        Inst::IntBinImm { ty, op: op @ (Add | Sub | Mul | And | Or | Xor), imm, .. } => (op, ty, What::Imm(imm)),
        Inst::MAdd { ty, lhs, rhs, acc, is_sub, .. } if acc == sum => {
            (if is_sub { Sub } else { Add }, ty, What::Product(lhs, rhs))
        }
        _ => return None,
    };
    let minus = op == Sub;
    let ints = matches!(ty, Ty::I8 | Ty::I16 | Ty::I32 | Ty::I64);
    ints.then_some(Step { op: if minus { Add } else { op }, minus, ty, what })
}

/// Whether `phi` is a sum that its loop only adds to, at `op`'s price once per iteration however many are put into one.
pub fn is_sum(f: &SsaFn, uses: &Uses, phi: &Phi) -> bool {
    chain(f, uses, &[], phi).is_some()
}

/// Rewrites the sums of `f` that get several things in one iteration. Returns how many.
pub fn run(f: &mut SsaFn) -> usize {
    let mut found = 0;
    let mut late: Vec<(usize, usize, Inst)> = Vec::new();
    let mut uses: Option<Uses> = None;
    let mut taken: Vec<(usize, usize)> = Vec::new();
    for b in 0..f.blocks.len() {
        for n in 0..f.blocks[b].phis.len() {
            let phi = &f.blocks[b].phis[n];
            if !phi.ty.is_scalar_gpr() || phi.args.len() < 2 {
                continue;
            }
            let Some(steps) = chain(f, uses.get_or_insert_with(|| Uses::new(f)), &taken, phi) else { continue };
            if steps.len() < 2 || !pays(f, &steps) {
                continue;
            }
            taken.extend(steps.iter().map(|s| s.0));
            found += 1;
            let sum = phi.dst;
            rewrite(f, sum, &steps, &mut late);
        }
    }
    late.sort_by_key(|x| std::cmp::Reverse((x.0, x.1)));
    for (b, i, inst) in late {
        f.blocks[b].insts.insert(i, inst);
    }
    found
}

/// The steps from `phi` to its next value, each with its place, if they are all of one kind and nobody else looks at what
/// is between them. It never gets to a place in `taken`: `uses` does not know what stands there now.
fn chain(f: &SsaFn, uses: &Uses, taken: &[(usize, usize)], phi: &Phi) -> Option<Vec<((usize, usize), Step)>> {
    let mut steps: Vec<((usize, usize), Step)> = Vec::new();
    let mut at = phi.dst;
    while steps.len() < 64 {
        let (b, i) = uses.by(at).filter(|place| !taken.contains(place))?;
        let inst = &f.blocks[b].insts[i];
        let s = step(inst, at)?;
        if steps.first().is_some_and(|x| (x.1.op, x.1.ty) != (s.op, s.ty)) {
            return None;
        }
        steps.push(((b, i), s));
        at = inst.dst()?;
        if phi.args.iter().any(|a| a.1 == at) {
            return Some(steps);
        }
    }
    None
}

/// It takes one more register. Steps of one cycle are what the iteration waits for only if it does little else.
fn pays(f: &SsaFn, steps: &[((usize, usize), Step)]) -> bool {
    let slow = |s: &Step| s.op == IntBinOp::Mul || matches!(s.what, What::Product(..));
    let ((last, _), _) = steps[steps.len() - 1];
    steps.iter().any(|s| slow(&s.1)) || f.blocks[last].insts.len() <= 6 * steps.len()
}

/// The value between two steps holds what they add up to from now on, without the sum; `minus`: to be taken away.
fn rewrite(f: &mut SsaFn, sum: Val, steps: &[((usize, usize), Step)], late: &mut Vec<(usize, usize, Inst)>) {
    use IntBinOp::{Add, Mul, Sub};
    let minus = steps[0].1.minus;
    let dst_of = |f: &SsaFn, (b, i): (usize, usize)| f.blocks[b].insts[i].dst().expect("a step has a result");
    let mut so_far = dst_of(f, steps[0].0);
    for (n, &((b, i), s)) in steps.iter().enumerate() {
        let ty = s.ty;
        let mut dst = dst_of(f, (b, i));
        if n + 1 == steps.len() {
            let all = dst;
            dst = f.new_val(ty);
            let op = if minus { Sub } else { s.op };
            late.push((b, i + 1, Inst::IntBin { dst: all, ty, op, lhs: sum, rhs: dst }));
        }
        let op = if s.minus != minus { Sub } else { s.op };
        f.blocks[b].insts[i] = match s.what {
            What::Val(src) if n == 0 => Inst::Copy { dst, ty, src },
            What::Imm(val) if n == 0 => Inst::Const { dst, ty, val: val & ty.mask_u64() },
            What::Product(lhs, rhs) if n == 0 => Inst::IntBin { dst, ty, op: Mul, lhs, rhs },
            What::Val(rhs) => Inst::IntBin { dst, ty, op, lhs: so_far, rhs },
            What::Imm(imm) => Inst::IntBinImm { dst, ty, op, lhs: so_far, imm },
            What::Product(lhs, rhs) => Inst::MAdd { dst, ty, lhs, rhs, acc: so_far, is_sub: op != Add },
        };
        so_far = dst;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{BlockId, ICmpOp};
    use crate::scev::Defs;
    use crate::testgen::{self, Build, Rng};

    /// `for i in 0..n & 15 { s = s op x1; s = s op x2; .. }` with random steps, and the sum's phi.
    fn sums(seed: u64) -> (SsaFn, Val) {
        use IntBinOp::*;
        let mut r = Rng(seed);
        let (mut b, p) = Build::new(3, 4);
        let zero = b.konst(0);
        let n = b.imm(And, p[0], 15);
        b.br(ICmpOp::Ne, n, zero, 1, 3);
        b.to(1);
        let (i, s) = (b.phi(&[(0, zero)]), b.phi(&[(0, p[1])]));
        let kind = [Add, Mul, And, Or, Xor][r.below(5)];
        let mut at = s;
        for k in 0..2 + r.below(5) {
            if k == 3 && r.one_in(3) {
                b.jump(2);
                b.to(2);
            }
            let x = b.imm(Mul, i, r.next() | 1);
            let x = b.bin(Xor, x, p[2]);
            at = match r.below(if kind == Add { 6 } else { 3 }) {
                0 => b.bin(kind, at, x),
                1 => b.bin(kind, x, at),
                2 => b.imm(kind, at, r.next() >> 8),
                3 => b.bin(Sub, at, x),
                4 => b.def(Ty::I64, |dst| Inst::MAdd { dst, ty: Ty::I64, lhs: x, rhs: i, acc: at, is_sub: false }),
                _ => b.def(Ty::I64, |dst| Inst::MAdd { dst, ty: Ty::I64, lhs: x, rhs: i, acc: at, is_sub: true }),
            };
        }
        let latch = if matches!(b.f.blocks[1].term, crate::ir::Terminator::Jump(BlockId(2))) { 2 } else { 1 };
        let i1 = b.imm(Add, i, 1);
        b.arg(i, latch, i1);
        b.arg(s, latch, at);
        b.br(ICmpOp::Ne, i1, n, 1, 3);
        b.to(3);
        let out = b.phi(&[(0, p[1]), (latch, at)]);
        b.ret(&[out]);
        (b.f, s)
    }

    /// The number of instructions the next value of the phi `s` waits for.
    fn waits(f: &SsaFn, s: Val) -> usize {
        let defs = Defs::new(f);
        let mut late = vec![usize::MAX; f.val_ty.len()];
        late[s.index()] = 0;
        for i in f.blocks[1..].iter().flat_map(|b| &b.insts) {
            let mut n = usize::MAX;
            i.for_each_use(|v| n = if late[v.index()] == usize::MAX { n } else { late[v.index()] + 1 });
            if let Some(v) = i.dst() {
                late[v.index()] = n;
            }
        }
        defs.phi(f, s).unwrap().args.iter().map(|a| late[a.1.index()]).filter(|&n| n != usize::MAX).max().unwrap()
    }

    #[test]
    fn the_next_iteration_waits_for_one_step() {
        for seed in 0..2000 {
            let (f, s) = sums(seed);
            f.verify().unwrap();
            let mut g = f.clone();
            assert_eq!(run(&mut g), 1, "{seed}");
            g.verify().unwrap_or_else(|e| panic!("{seed}: {e}\n{}", crate::dump::text(&g)));
            testgen::same(&f, &g, seed).unwrap_or_else(|e| panic!("{seed}: {e}\n{}", crate::dump::text(&g)));
            assert!(waits(&f, s) >= 2 && waits(&g, s) == 1, "{seed}: {}", crate::dump::text(&g));
            assert_eq!(run(&mut g), 0, "{seed}");
        }
    }

    /// Not when somebody looks at the sum in between, when the kinds differ, or when the sum is what is taken away.
    #[test]
    fn what_others_see_stays() {
        use IntBinOp::*;
        let case = |ops: [IntBinOp; 2], turned: bool, seen: bool| {
            let (mut b, p) = Build::new(3, 3);
            b.jump(1);
            b.to(1);
            let s = b.phi(&[(0, p[1])]);
            let s1 = if turned { b.bin(ops[0], p[2], s) } else { b.bin(ops[0], s, p[2]) };
            let s2 = b.bin(ops[1], s1, p[0]);
            b.arg(s, 1, s2);
            b.br_imm(ICmpOp::ULt, if seen { s1 } else { s2 }, 1000, 1, 2);
            b.to(2);
            b.ret(&[s2]);
            run(&mut b.f)
        };
        assert_eq!(case([Add, Add], true, false), 1);
        assert_eq!(case([Add, Sub], false, false), 1);
        assert_eq!(case([Sub, Sub], false, false), 1);
        assert_eq!(case([Add, Add], false, true), 0);
        assert_eq!(case([Add, Xor], false, false), 0);
        assert_eq!(case([Sub, Add], true, false), 0);
    }

    /// `s = s + a; s = s + (t + 5)`, with another phi `t` whose way through `t + 5` leads into the sum.
    #[test]
    fn one_sum_is_added_to_another() {
        let (mut b, p) = Build::new(3, 3);
        b.jump(1);
        b.to(1);
        let (s, t) = (b.phi(&[(0, p[1])]), b.phi(&[(0, p[0])]));
        let s1 = b.bin(IntBinOp::Add, s, p[2]);
        let t1 = b.imm(IntBinOp::Add, t, 5);
        let s2 = b.bin(IntBinOp::Add, s1, t1);
        let t2 = b.imm(IntBinOp::Mul, s2, 7);
        b.arg(s, 1, s2);
        b.arg(t, 1, t2);
        b.br_imm(ICmpOp::ULt, t2, 1 << 63, 1, 2);
        b.to(2);
        b.ret(&[s2]);
        let mut g = b.f.clone();
        assert_eq!(run(&mut g), 1);
        g.verify().unwrap();
        for seed in 0..50 {
            testgen::same(&b.f, &g, seed).unwrap_or_else(|e| panic!("{seed}: {e}\n{}", crate::dump::text(&g)));
        }
    }

    #[test]
    fn random_functions_do_the_same() {
        for seed in 0..10_000 {
            let f = testgen::function(seed);
            let mut g = f.clone();
            run(&mut g);
            g.verify().unwrap_or_else(|e| panic!("{seed}: {e}"));
            testgen::same(&f, &g, seed).unwrap_or_else(|e| panic!("{seed}: {e}\n{}", crate::dump::text(&g)));
        }
    }
}
