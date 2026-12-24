//! What the optimizer makes of values that are never 0 because of their Rust type (`SsaFn::nonnull`), and what it must
//! not make of them: a mark says something from its definition on, not before, and nothing about other loads of the
//! same memory.

use concorde_gpu::MetalContext;

use crate::ir::*;
use crate::runcheck::{Ran, World, differs};
use crate::{OptConfig, gvn, inline, loop_opt};

struct B {
    f: SsaFn,
}

impl B {
    fn new(id: u32, blocks: usize) -> B {
        let mut f = SsaFn::new(id, format!("f{id}"));
        for _ in 0..blocks {
            f.new_block();
        }
        B { f }
    }
    fn param(&mut self, ty: Ty) -> Val {
        let reg = AbiReg::Gpr(self.f.params.len() as u8);
        let dst = self.f.new_val(ty);
        self.f.params.push((reg, ty, dst));
        self.push(0, Inst::Param { dst, ty, reg });
        dst
    }
    fn val(&mut self, ty: Ty) -> Val {
        self.f.new_val(ty)
    }
    fn push(&mut self, b: usize, i: Inst) {
        self.f.blocks[b].insts.push(i);
    }
    fn konst(&mut self, b: usize, val: u64) -> Val {
        let dst = self.val(Ty::I64);
        self.push(b, Inst::Const { dst, ty: Ty::I64, val });
        dst
    }
    fn load(&mut self, b: usize, ty: Ty, ptr: Val, off: i32) -> Val {
        let dst = self.val(ty);
        self.push(b, Inst::Load { dst, ty, ptr, off });
        dst
    }
    fn step(&mut self, b: usize, lhs: Val, imm: u64) -> Val {
        let dst = self.val(Ty::Ptr);
        self.push(b, Inst::IntBinImm { dst, ty: Ty::Ptr, op: IntBinOp::Add, lhs, imm });
        dst
    }
    fn cast(&mut self, b: usize, dst_ty: Ty, src: Val) -> Val {
        let dst = self.val(dst_ty);
        self.push(b, Inst::Bitcast { dst, dst_ty, src });
        dst
    }
    /// `if v == 0 { then } else { other }`
    fn null_test(&mut self, b: usize, lhs: Val, then: usize, other: usize) {
        let (then_bb, else_bb) = (BlockId(then as u32), BlockId(other as u32));
        let ty = self.f.val_ty(lhs);
        self.f.blocks[b].term = Terminator::BrICmpImm { ty, op: ICmpOp::Eq, lhs, imm: 0, then_bb, else_bb };
    }
    fn jump(&mut self, b: usize, to: usize) {
        self.f.blocks[b].term = Terminator::Jump(BlockId(to as u32));
    }
    fn ret(&mut self, b: usize, v: Val) {
        self.f.blocks[b].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, v)]);
    }
    fn phi(&mut self, b: usize, dst: Val, args: &[(usize, Val)]) {
        let args = args.iter().map(|&(p, v)| (BlockId(p as u32), v)).collect();
        let ty = self.f.val_ty(dst);
        self.f.blocks[b].phis.push(Phi { dst, ty, args });
    }
}

fn null_tests(f: &SsaFn) -> usize {
    let blocks = f.rpo();
    let zero = |i: &Inst| matches!(i, Inst::ICmpImm { op: ICmpOp::Eq | ICmpOp::Ne, imm: 0, .. });
    let term = |t: &Terminator| matches!(t, Terminator::BrICmpImm { op: ICmpOp::Eq | ICmpOp::Ne, imm: 0, .. });
    let count = |b: &BlockId| {
        let b = &f.blocks[b.index()];
        b.insts.iter().filter(|i| zero(i)).count() + usize::from(term(&b.term))
    };
    blocks.iter().map(count).sum()
}

/// Runs `pass` on `f`, checks that `f` still does the same, and counts the tests for 0 that are left.
fn left(f: &SsaFn, pass: impl Fn(&mut SsaFn)) -> usize {
    f.verify().expect("valid before");
    let mut g = f.clone();
    pass(&mut g);
    g.verify().expect("valid after");
    let mut ran = Ran::default();
    assert_eq!(differs(&World::default(), f, &g, 0..60, &mut ran), None, "{g:?}");
    assert!(ran.inputs > 0, "no input was of use");
    null_tests(&g)
}

fn gvn(f: &mut SsaFn) {
    while gvn::run(f, 2) {}
}

/// `for c in xs.chunks_exact(2) { m += c[0] }`: the pointer goes round the loop as an integer, `None` is null.
fn chunks(marked: bool) -> SsaFn {
    let mut b = B::new(0, 4);
    let (xs, len) = (b.param(Ty::I64), b.param(Ty::I64));
    let zero = b.konst(0, 0);
    b.jump(0, 1);
    let [at, left, sum, next, next_left, next_sum] = [Ty::I64; 6].map(|t| b.val(t));
    b.phi(1, at, &[(0, xs), (2, next)]);
    b.phi(1, left, &[(0, len), (2, next_left)]);
    b.phi(1, sum, &[(0, zero), (2, next_sum)]);
    let p = b.cast(1, Ty::Ptr, at);
    let (some, item) = (b.val(Ty::I8), b.val(Ty::I64));
    b.push(1, Inst::ICmpImm { dst: some, ty: Ty::I64, op: ICmpOp::UGe, lhs: left, imm: 2 });
    b.push(1, Inst::Select { dst: item, ty: Ty::I64, cond: some, tval: at, fval: zero });
    b.null_test(1, item, 3, 2);
    let after = b.step(2, p, 16);
    b.push(2, Inst::Bitcast { dst: next, dst_ty: Ty::I64, src: after });
    b.push(2, Inst::IntBinImm { dst: next_left, ty: Ty::I64, op: IntBinOp::Sub, lhs: left, imm: 2 });
    let x = b.load(2, Ty::I64, p, 0);
    b.push(2, Inst::IntBin { dst: next_sum, ty: Ty::I64, op: IntBinOp::Add, lhs: sum, rhs: x });
    b.jump(2, 1);
    b.ret(3, sum);
    if marked {
        b.f.nonnull.insert(xs);
    }
    b.f
}

#[test]
fn a_loop_over_chunks_of_a_reference_tests_no_pointer() {
    assert_eq!(left(&chunks(true), gvn), 0);
    assert_eq!(left(&chunks(false), gvn), 1);
}

/// `zip`: `match if i < n { Some(xs + i) } else { None }`, in bounds of `xs` or by plain arithmetic, which may end at 0.
#[test]
fn a_step_inside_of_an_object_does_not_end_at_null() {
    let build = |in_bounds: bool| {
        let mut b = B::new(0, 4);
        let (xs, n) = (b.param(Ty::Ptr), b.param(Ty::I64));
        let zero = b.konst(0, 0);
        b.jump(0, 1);
        let [i, sum, next, next_sum] = [Ty::I64; 4].map(|t| b.val(t));
        b.phi(1, i, &[(0, zero), (2, next)]);
        b.phi(1, sum, &[(0, zero), (2, next_sum)]);
        let (at, more, item, null) = (b.val(Ty::Ptr), b.val(Ty::I8), b.val(Ty::Ptr), b.val(Ty::Ptr));
        if in_bounds {
            b.push(1, Inst::PtrIdx { dst: at, base: xs, idx: i, scale: 3 });
        } else {
            let by = b.val(Ty::I64);
            b.push(1, Inst::IntBinImm { dst: by, ty: Ty::I64, op: IntBinOp::Mul, lhs: i, imm: 8 });
            b.push(1, Inst::IntBin { dst: at, ty: Ty::I64, op: IntBinOp::Add, lhs: xs, rhs: by });
        }
        b.push(1, Inst::Const { dst: null, ty: Ty::Ptr, val: 0 });
        b.push(1, Inst::ICmp { dst: more, ty: Ty::I64, op: ICmpOp::ULt, lhs: i, rhs: n });
        b.push(1, Inst::Select { dst: item, ty: Ty::Ptr, cond: more, tval: at, fval: null });
        let word = b.cast(1, Ty::I64, item);
        b.null_test(1, word, 3, 2);
        let x = b.load(2, Ty::I64, item, 0);
        b.push(2, Inst::IntBin { dst: next_sum, ty: Ty::I64, op: IntBinOp::Add, lhs: sum, rhs: x });
        b.push(2, Inst::IntBinImm { dst: next, ty: Ty::I64, op: IntBinOp::Add, lhs: i, imm: 1 });
        b.jump(2, 1);
        b.ret(3, sum);
        b.f.nonnull.insert(xs);
        b.f
    };
    assert_eq!(left(&build(true), gvn), 0);
    assert_eq!(left(&build(false), gvn), 1);
    let mut f = build(true);
    gvn(&mut f);
    assert!(!f.blocks.iter().flat_map(|b| &b.insts).any(|i| matches!(i, Inst::Select { .. })), "{f:?}");
}

/// `loop { while let Some(x) = it.next() { if *x == 0 { continue 'outer } } }`: two loops share the pointer.
#[test]
fn the_pointer_may_go_through_several_phis() {
    let build = |marked: bool| {
        let mut b = B::new(0, 6);
        let (xs, end) = (b.param(Ty::Ptr), b.param(Ty::Ptr));
        let one = b.konst(0, 1);
        b.jump(0, 1);
        let [outer, inner] = [Ty::Ptr; 2].map(|t| b.val(t));
        let next = b.val(Ty::Ptr);
        b.phi(1, outer, &[(0, xs), (4, next)]);
        b.jump(1, 2);
        b.phi(2, inner, &[(1, outer), (3, next)]);
        // `None` when the end is reached, else the pointer.
        let (more, item, null) = (b.val(Ty::I8), b.val(Ty::Ptr), b.val(Ty::Ptr));
        b.push(2, Inst::Const { dst: null, ty: Ty::Ptr, val: 0 });
        b.push(2, Inst::ICmp { dst: more, ty: Ty::Ptr, op: ICmpOp::ULt, lhs: inner, rhs: end });
        b.push(2, Inst::Select { dst: item, ty: Ty::Ptr, cond: more, tval: inner, fval: null });
        b.null_test(2, item, 5, 3);
        b.push(3, Inst::IntBinImm { dst: next, ty: Ty::Ptr, op: IntBinOp::Add, lhs: inner, imm: 8 });
        let x = b.load(3, Ty::I64, inner, 0);
        let (then_bb, else_bb) = (BlockId(4), BlockId(2));
        b.f.blocks[3].term = Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::SGt, lhs: x, imm: 5, then_bb, else_bb };
        let q = b.cast(4, Ty::I64, outer);
        let p = b.cast(4, Ty::Ptr, q);
        b.push(4, Inst::Store { ty: Ty::I64, ptr: p, off: 0, val: one });
        b.jump(4, 1);
        b.ret(5, one);
        if marked {
            b.f.nonnull.insert(xs);
        }
        b.f
    };
    assert_eq!(left(&build(true), gvn), 0);
    assert_eq!(left(&build(false), gvn), 1);
}

/// `while !p.is_null() { p = (*p).next }` with a first pointer that is a reference: the next one is not.
#[test]
fn what_a_loop_loads_is_not_what_it_started_with() {
    let build = |next_marked: bool| {
        let mut b = B::new(0, 4);
        let first = b.param(Ty::Ptr);
        let zero = b.konst(0, 0);
        b.jump(0, 1);
        let (p, n) = (b.val(Ty::Ptr), b.val(Ty::I64));
        let m = b.val(Ty::I64);
        b.null_test(1, p, 3, 2);
        let next = b.load(2, Ty::Ptr, p, 8);
        b.phi(1, p, &[(0, first), (2, next)]);
        b.phi(1, n, &[(0, zero), (2, m)]);
        b.push(2, Inst::IntBinImm { dst: m, ty: Ty::I64, op: IntBinOp::Add, lhs: n, imm: 1 });
        b.jump(2, 1);
        b.ret(3, n);
        b.f.nonnull.insert(first);
        if next_marked {
            b.f.nonnull.insert(next);
        }
        b.f
    };
    assert_eq!(left(&build(false), gvn), 1);
    let mut never_ends = build(true);
    gvn(&mut never_ends);
    assert_eq!(null_tests(&never_ends), 0);
}

/// `match opt { None => 0, Some(r) => *r }` on an `Option<&u64>` in memory: the word is loaded as it is and tested, then
/// loaded again as a reference. The second load says nothing about the first.
fn option_in_memory() -> SsaFn {
    let mut b = B::new(0, 3);
    let opt = b.param(Ty::Ptr);
    let word = b.load(0, Ty::Ptr, opt, 0);
    b.null_test(0, word, 1, 2);
    let zero = b.konst(1, 0);
    b.ret(1, zero);
    let r = b.load(2, Ty::Ptr, opt, 0);
    let x = b.load(2, Ty::I64, r, 0);
    b.ret(2, x);
    b.f.nonnull.insert(r);
    b.f
}

#[test]
fn a_mark_on_a_later_load_leaves_the_test_before_it() {
    assert_eq!(left(&option_in_memory(), gvn), 1);
    let all = |f: &mut SsaFn| {
        gvn(f);
        crate::mem_opt::run(f);
        gvn(f);
    };
    assert_eq!(left(&option_in_memory(), all), 1);
}

/// The same in a loop, where the second load is hoisted: it runs before the test then, and may find null.
#[test]
fn a_hoisted_load_loses_its_mark() {
    let mut b = B::new(0, 6);
    let (opt, count) = (b.param(Ty::Ptr), b.param(Ty::I64));
    let zero = b.konst(0, 0);
    b.jump(0, 1);
    let [i, sum, i2, sum2, sum3] = [Ty::I64; 5].map(|t| b.val(t));
    b.phi(1, i, &[(0, zero), (4, i2)]);
    b.phi(1, sum, &[(0, zero), (4, sum3)]);
    let word = b.load(1, Ty::I64, opt, 0);
    let (then_bb, else_bb) = (BlockId(2), BlockId(5));
    b.f.blocks[1].term = Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: i, rhs: count, then_bb, else_bb };
    b.null_test(2, word, 4, 3);
    let r = b.load(3, Ty::Ptr, opt, 0);
    let x = b.load(3, Ty::I64, r, 0);
    b.push(3, Inst::IntBin { dst: sum2, ty: Ty::I64, op: IntBinOp::Add, lhs: sum, rhs: x });
    b.jump(3, 4);
    b.phi(4, sum3, &[(2, sum), (3, sum2)]);
    b.push(4, Inst::IntBinImm { dst: i2, ty: Ty::I64, op: IntBinOp::Add, lhs: i, imm: 1 });
    b.jump(4, 1);
    b.ret(5, sum);
    b.f.nonnull.insert(r);
    let all = |f: &mut SsaFn| {
        for _ in 0..3 {
            loop_opt::run(f, &OptConfig::for_mode(3));
            f.verify().unwrap();
            gvn(f);
        }
    };
    assert!(left(&b.f, all) >= 1);
}

fn call(target: u32, arg: Val, ret: Val) -> Inst {
    Inst::Call(Box::new(CallInfo {
        target: CallTarget::Direct(target),
        args: vec![(AbiReg::Gpr(0), Ty::Ptr, arg)],
        rets: vec![(AbiReg::Gpr(0), Ty::I64, ret)],
        lpad: None,
        lpad_catch: false,
    }))
}

/// `fn first(xs: &[u64]) { match xs.iter().next() { Some(x) => *x, None => 0 } }`, called with `p`, with and without a
/// test of `p` around the call.
fn caller_and_callee(guarded: bool) -> Vec<Option<SsaFn>> {
    let mut c = B::new(1, 3);
    let p = c.param(Ty::Ptr);
    c.null_test(0, p, 1, 2);
    let nothing = c.konst(1, 7);
    c.ret(1, nothing);
    let x = c.load(2, Ty::I64, p, 0);
    c.ret(2, x);
    c.f.nonnull.insert(p);

    let mut b = B::new(0, 3);
    let q = b.param(Ty::Ptr);
    if guarded {
        b.null_test(0, q, 1, 2);
    } else {
        b.jump(0, 2);
    }
    let zero = b.konst(1, 0);
    b.ret(1, zero);
    let r = b.val(Ty::I64);
    b.push(2, call(1, q, r));
    b.ret(2, r);
    vec![Some(b.f), Some(c.f)]
}

/// The parameter is gone after inlining, what its type said is not: but it holds from the call on, not before.
#[test]
fn inlining_keeps_what_is_known_of_a_parameter() {
    let ctx = MetalContext::host_only();
    let caps = concorde_codegen::ir::Caps { ops: 8, funcs: 4, blocks: 8 };
    let mut m = concorde_codegen::ir::ModuleBuf::new(&ctx, caps).unwrap();
    m.n_funcs = 2;
    m.names = vec!["a".into(), "b".into()];
    for guarded in [false, true] {
        let mut fns = caller_and_callee(guarded);
        let before = fns.clone();
        assert_eq!(inline::run(&mut fns, &m, &OptConfig::for_mode(2)), 1);
        let world = World { fns: before.clone(), ..World::default() };
        let mut f = fns[0].take().unwrap();
        assert_eq!(f.nonnull.iter().count(), 1);
        gvn(&mut f);
        f.verify().unwrap();
        assert_eq!(differs(&world, before[0].as_ref().unwrap(), &f, 0..60, &mut Ran::default()), None);
        assert_eq!(null_tests(&f), usize::from(guarded), "{f:?}");
    }
}

/// `let mut q = p; while !q.is_null() && n < 50 { q = <q + 1>; n += 1 }; n` with a `p` that is not null.
fn count_to_null(next: impl Fn(&mut B, Val) -> Val) -> SsaFn {
    let mut b = B::new(0, 5);
    let p = b.param(Ty::Ptr);
    b.f.nonnull.insert(p);
    let zero = b.konst(0, 0);
    b.jump(0, 1);
    let [q, n, n1] = [Ty::Ptr, Ty::I64, Ty::I64].map(|t| b.val(t));
    b.null_test(1, q, 4, 2);
    let (then_bb, else_bb) = (BlockId(3), BlockId(4));
    b.f.blocks[2].term = Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::ULt, lhs: n, imm: 50, then_bb, else_bb };
    let q1 = next(&mut b, q);
    b.push(3, Inst::IntBinImm { dst: n1, ty: Ty::I64, op: IntBinOp::Add, lhs: n, imm: 1 });
    b.jump(3, 1);
    b.phi(1, q, &[(0, p), (3, q1)]);
    b.phi(1, n, &[(0, zero), (3, n1)]);
    b.ret(4, n);
    b.f
}

/// `ptr::add` stays inside of an object and never gets to null, `wrapping_add` does.
#[test]
fn only_a_step_inside_of_an_object_never_gets_to_null() {
    assert_eq!(left(&count_to_null(|b, q| b.step(3, q, 1)), gvn), 0);
    let wrapping = |b: &mut B, q| {
        let (at, sum) = (b.cast(3, Ty::I64, q), b.val(Ty::I64));
        b.push(3, Inst::IntBinImm { dst: sum, ty: Ty::I64, op: IntBinOp::Add, lhs: at, imm: 1 });
        b.cast(3, Ty::Ptr, sum)
    };
    let f = count_to_null(wrapping);
    assert_eq!(left(&f, gvn), 1);
    // (The loop passes may make copies of the loop, each with its test.)
    assert!(left(&f, |f| _ = loop_opt::run(f, &OptConfig::for_mode(3))) >= 1);
    // By a distance the loop does not change: a sum, and a product and a sum.
    for wraps in [false, true] {
        let ty = if wraps { Ty::I64 } else { Ty::Ptr };
        let by = |b: &mut B, q| {
            let (n, size, sum) = (b.param(Ty::I64), b.konst(3, 24), b.val(ty));
            let base = if wraps { b.cast(3, Ty::I64, q) } else { q };
            let bytes = b.val(Ty::I64);
            b.push(3, Inst::IntBin { dst: bytes, ty: Ty::I64, op: IntBinOp::Mul, lhs: n, rhs: size });
            b.push(3, Inst::IntBin { dst: sum, ty, op: IntBinOp::Add, lhs: base, rhs: bytes });
            if wraps { b.cast(3, Ty::Ptr, sum) } else { sum }
        };
        assert_eq!(left(&count_to_null(by), gvn), usize::from(wraps));
    }
}

/// `p.add(1).wrapping_sub(2)` is null for a `p` of 8, and so is `p.wrapping_sub(1).add(0)`: folding the two into one
/// must not make a step of them that stays inside of an object.
#[test]
fn folded_steps_are_no_steps() {
    for (there, back) in [(8, 16), (0, 8), (16, 8)] {
        for step_first in [true, false] {
            let mut b = B::new(0, 3);
            let p = b.param(Ty::Ptr);
            b.f.nonnull.insert(p);
            let sub = |b: &mut B, lhs| {
                let dst = b.val(Ty::Ptr);
                b.push(0, Inst::IntBinImm { dst, ty: Ty::Ptr, op: IntBinOp::Sub, lhs, imm: back });
                dst
            };
            let q = if step_first {
                let q = b.step(0, p, there);
                sub(&mut b, q)
            } else {
                let q = sub(&mut b, p);
                b.step(0, q, there)
            };
            b.null_test(0, q, 1, 2);
            let (one, two) = (b.konst(1, 1), b.konst(2, 2));
            b.ret(1, one);
            b.ret(2, two);
            // `p + 16 - 8` is between `p` and `p + 16`; a step from `p - 8` by more than nothing does not end at null.
            let sure = if step_first { there >= back } else { there > 0 };
            assert_eq!(left(&b.f, gvn), usize::from(!sure), "{there} {back} {step_first}");
        }
    }
}

/// `(p + late) + i` as `(p + i) + late`: `p + i` is no address inside of the object.
#[test]
fn the_parts_of_an_address_are_plain_sums() {
    let mut b = B::new(0, 1);
    let (p, i) = (b.param(Ty::Ptr), b.param(Ty::I64));
    let x = b.load(0, Ty::I64, p, 0);
    let late = b.load(0, Ty::I64, p, 8);
    let [mul, q, r] = [Ty::I64, Ty::Ptr, Ty::Ptr].map(|t| b.val(t));
    b.push(0, Inst::IntBin { dst: mul, ty: Ty::I64, op: IntBinOp::Mul, lhs: x, rhs: late });
    b.push(0, Inst::IntBin { dst: q, ty: Ty::Ptr, op: IntBinOp::Add, lhs: p, rhs: mul });
    b.push(0, Inst::IntBin { dst: r, ty: Ty::Ptr, op: IntBinOp::Add, lhs: q, rhs: i });
    let out = b.cast(0, Ty::I64, r);
    b.ret(0, out);
    let mut f = b.f.clone();
    assert!(gvn::reassociate_late_operand(&mut f));
    f.verify().unwrap();
    assert_eq!(differs(&World::default(), &b.f, &f, 0..60, &mut Ran::default()), None);
    let steps = f.blocks[0].insts.iter().filter_map(|i| i.address_step());
    assert_eq!(steps.map(|s| s.0).collect::<Vec<_>>(), [r]);
}

/// `if x != 0 { c = copy of x, marked; r = c & 7 } else { r = 9 }; if x == 0 { r + 1000 } else { r }`, with both arms
/// moved up into the header: the copy then runs for an `x` of 0 too.
#[test]
fn a_test_survives_the_copy_behind_it_moving_up() {
    let mut b = B::new(0, 6);
    let x = b.param(Ty::Ptr);
    b.null_test(0, x, 2, 1);
    let copy = b.val(Ty::Ptr);
    b.push(1, Inst::Copy { dst: copy, ty: Ty::Ptr, src: x });
    b.f.nonnull.insert(copy);
    let (a, low) = (b.cast(1, Ty::I64, copy), b.val(Ty::I64));
    b.push(1, Inst::IntBinImm { dst: low, ty: Ty::I64, op: IntBinOp::And, lhs: a, imm: 7 });
    b.jump(1, 3);
    let nine = b.konst(2, 9);
    b.jump(2, 3);
    let r = b.val(Ty::I64);
    b.phi(3, r, &[(1, low), (2, nine)]);
    b.null_test(3, x, 4, 5);
    let more = b.val(Ty::I64);
    b.push(4, Inst::IntBinImm { dst: more, ty: Ty::I64, op: IntBinOp::Add, lhs: r, imm: 1000 });
    b.ret(4, more);
    b.ret(5, r);
    let up = |f: &mut SsaFn| assert!(gvn::if_convert_diamonds(f));
    left(&b.f, |f| {
        up(f);
        assert!(f.nonnull.is_empty());
        gvn(f);
    });
    // Had the mark stayed, the interpreter would say so.
    let mut bad = b.f.clone();
    up(&mut bad);
    bad.nonnull.insert(copy);
    let why = differs(&World::default(), &b.f, &bad, 0..60, &mut Ran::default());
    assert!(why.as_ref().is_some_and(|w| w.contains("is 0, which its Rust type does not allow")), "{why:?}");
}

#[test]
fn a_set_of_values() {
    let mut s = ValSet::default();
    let all = [0, 63, 64, 200].map(Val);
    all.into_iter().rev().for_each(|v| s.insert(v));
    assert_eq!(s.iter().collect::<Vec<_>>(), all);
    s.remove(Val(64));
    s.remove(Val(9999));
    assert!(s.contains(Val(200)) && !s.contains(Val(64)) && !s.contains(Val(9999)));
    [0, 63, 200].map(Val).into_iter().for_each(|v| s.remove(v));
    assert!(s.is_empty());
}

/// `if c { use(copy of p as a reference) }` made straight: the copy says nothing about `p` then.
#[test]
fn a_copy_that_leaves_its_branch_loses_its_mark() {
    let mut b = B::new(0, 5);
    let (p, c) = (b.param(Ty::Ptr), b.param(Ty::I64));
    b.null_test(0, c, 2, 1);
    let copy = b.val(Ty::Ptr);
    b.push(1, Inst::Copy { dst: copy, ty: Ty::Ptr, src: p });
    let a = b.cast(1, Ty::I64, copy);
    b.jump(1, 2);
    let r = b.val(Ty::I64);
    b.phi(2, r, &[(0, c), (1, a)]);
    b.null_test(2, p, 3, 4);
    let zero = b.konst(3, 100);
    b.ret(3, zero);
    b.ret(4, r);
    b.f.nonnull.insert(copy);
    assert!(left(&b.f, gvn) >= 1);
}

/// A mark that is wrong is a wrong function: the interpreter must say so.
#[test]
fn the_interpreter_sees_a_mark_that_moved() {
    let good = option_in_memory();
    let mut bad = good.clone();
    let load = bad.blocks[2].insts.remove(0);
    bad.blocks[0].insts.push(load);
    assert!(differs(&World::default(), &good, &bad, 0..60, &mut Ran::default()).is_some());
}
