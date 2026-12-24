//! Tests only: runs a function's IR, checks that it is valid SSA, and makes up random functions. A pass is tested by
//! running functions before and after it.
//!
//! Calls and atomic accesses are the visible events. A call's results follow from its place in the sequence of events,
//! and the caller of [`run`] picks the calls that unwind.

use std::collections::BTreeMap;

use crate::ir::*;

#[derive(Clone, Debug, PartialEq)]
pub enum End {
    Ret(Vec<u128>),
    Trap,
    /// A call without a landing pad unwound.
    Unwound,
    Unreachable,
    /// Out of steps.
    Running,
}

/// What a run could show to the outside.
#[derive(Clone, Debug, PartialEq)]
pub struct Run {
    pub events: Vec<(String, Vec<u128>)>,
    /// The bytes stored outside the function's own slots.
    pub mem: BTreeMap<u64, u8>,
    pub end: End,
}

impl Run {
    /// Whether two runs behave the same. One that ran out of steps only has to agree as far as it got.
    pub fn agrees(&self, o: &Run) -> bool {
        if self.end == End::Running || o.end == End::Running {
            let n = self.events.len().min(o.events.len());
            let done = |r: &Run| r.end == End::Running || r.events.len() == n;
            return self.events[..n] == o.events[..n] && (done(self) || done(o));
        }
        self == o
    }
}

const SLOTS: u64 = 1 << 40;

fn mask(ty: Ty, v: u128) -> u128 {
    if ty.bytes() == 16 { v } else { v & ((1 << (8 * ty.bytes())) - 1) }
}

fn signed(ty: Ty, v: u128) -> i128 {
    let up = 128 - 8 * ty.bytes();
    ((v << up) as i128) >> up
}

fn icmp(ty: Ty, op: ICmpOp, a: u128, b: u128) -> bool {
    let (a, b) = (mask(ty, a), mask(ty, b));
    let (x, y) = (signed(ty, a), signed(ty, b));
    match op {
        ICmpOp::Eq => a == b,
        ICmpOp::Ne => a != b,
        ICmpOp::ULt => a < b,
        ICmpOp::ULe => a <= b,
        ICmpOp::UGt => a > b,
        ICmpOp::UGe => a >= b,
        ICmpOp::SLt => x < y,
        ICmpOp::SLe => x <= y,
        ICmpOp::SGt => x > y,
        ICmpOp::SGe => x >= y,
    }
}

fn fcmp(ty: Ty, op: FCmpOp, a: u128, b: u128) -> bool {
    let val = |v: u128| if ty == Ty::F32 { f32::from_bits(v as u32) as f64 } else { f64::from_bits(v as u64) };
    let (a, b) = (val(a), val(b));
    match op {
        FCmpOp::Eq => a == b,
        FCmpOp::Ne => a != b,
        FCmpOp::Lt => a < b,
        FCmpOp::Le => a <= b,
        FCmpOp::Gt => a > b,
        FCmpOp::Ge => a >= b,
    }
}

fn int_bin(ty: Ty, op: IntBinOp, a: u128, b: u128) -> u128 {
    let (a, b) = (mask(ty, a), mask(ty, b));
    let by = (b % (8 * ty.bytes()) as u128) as u32;
    mask(
        ty,
        match op {
            IntBinOp::Add => a.wrapping_add(b),
            IntBinOp::Sub => a.wrapping_sub(b),
            IntBinOp::Mul => a.wrapping_mul(b),
            IntBinOp::And => a & b,
            IntBinOp::Or => a | b,
            IntBinOp::Xor => a ^ b,
            IntBinOp::Shl => a << by,
            IntBinOp::LShr => a >> by,
            IntBinOp::AShr => (signed(ty, a) >> by) as u128,
            _ => panic!("exec: no {op:?}"),
        },
    )
}

/// Runs `f` for at most `steps` blocks on `args`, one per parameter. The `n`th call unwinds if bit `n` of `unwind` is set.
pub fn run(f: &SsaFn, args: &[u128], unwind: u64, steps: usize) -> Run {
    let mut vals: Vec<Option<u128>> = vec![None; f.val_ty.len()];
    let mut mem: BTreeMap<u64, u8> = BTreeMap::new();
    let (mut events, mut calls) = (Vec::new(), 0u32);
    let (mut at, mut from) = (BlockId::ENTRY, BlockId::INVALID);
    let mut args = args.iter();
    let mut end = End::Running;
    let addr = |slot: SlotId, off: u64| SLOTS + ((slot.0 as u64) << 20) + off;
    let load = |mem: &BTreeMap<u64, u8>, at: u64, n: u32| {
        (0..n as u64).fold(0, |v, i| v | (mem.get(&(at + i)).copied().unwrap_or(0) as u128) << (8 * i))
    };
    let store = |mem: &mut BTreeMap<u64, u8>, at: u64, n: u32, v: u128| {
        (0..n as u64).for_each(|i| _ = mem.insert(at + i, (v >> (8 * i)) as u8));
    };
    'run: for _ in 0..steps {
        let b = &f.blocks[at.index()];
        let phis: Vec<(Val, Option<u128>)> = b
            .phis
            .iter()
            .map(|p| {
                let arg = p.args.iter().find(|a| a.0 == from);
                let (_, v) = arg.unwrap_or_else(|| panic!("bb{}: no phi argument for bb{}", at.0, from.0));
                (p.dst, vals[v.index()])
            })
            .collect();
        phis.into_iter().for_each(|(d, v)| vals[d.index()] = v);
        for i in &b.insts {
            let get = |v: Val| vals[v.index()].unwrap_or_else(|| panic!("bb{}: v{} has no value: {i:?}", at.0, v.0));
            // Follows from the place in the sequence of events only.
            let answer = |n: usize| (events.len() as u128 * 0x9E37_79B9_7F4A_7C15 + n as u128) >> 7;
            let v = match *i {
                Inst::Const { val, .. } => val as u128,
                Inst::Copy { src, .. } | Inst::Bitcast { src, .. } => get(src),
                Inst::Param { .. } if at == BlockId::ENTRY => *args.next().expect("an argument"),
                Inst::Param { .. } => 0xE0E0,
                Inst::IntBin { ty, op, lhs, rhs, .. } => int_bin(ty, op, get(lhs), get(rhs)),
                Inst::IntBinImm { ty, op, lhs, imm, .. } => int_bin(ty, op, get(lhs), imm as u128),
                Inst::IntUn { ty, op: IntUnOp::Neg, src, .. } => mask(ty, get(src).wrapping_neg()),
                Inst::IntUn { ty, op: IntUnOp::Not, src, .. } => mask(ty, !get(src)),
                Inst::ICmp { ty, op, lhs, rhs, .. } => icmp(ty, op, get(lhs), get(rhs)) as u128,
                Inst::ICmpImm { ty, op, lhs, imm, .. } => icmp(ty, op, get(lhs), imm as u128) as u128,
                Inst::FCmp { ty, op, lhs, rhs, .. } => fcmp(ty, op, get(lhs), get(rhs)) as u128,
                Inst::Select { cond, tval, fval, .. } => get(if get(cond) & 0xFF != 0 { tval } else { fval }),
                Inst::ZExt { src_ty, src, .. } => mask(src_ty, get(src)),
                Inst::SExt { src_ty, src, .. } => signed(src_ty, get(src)) as u128,
                Inst::Trunc { src, .. } => get(src),
                Inst::StackAddr { slot, off, .. } => addr(slot, off as u64) as u128,
                Inst::SlotLoad { ty, slot, off, .. } => load(&mem, addr(slot, off as u64), ty.bytes()),
                Inst::Load { ty, ptr, off, .. } => load(&mem, (get(ptr) as u64).wrapping_add(off as u64), ty.bytes()),
                Inst::SlotStore { ty, slot, off, val } => {
                    store(&mut mem, addr(slot, off as u64), ty.bytes(), get(val));
                    continue;
                }
                Inst::Store { ty, ptr, off, val } => {
                    store(&mut mem, (get(ptr) as u64).wrapping_add(off as u64), ty.bytes(), get(val));
                    continue;
                }
                Inst::AtomicLoad { ptr, .. } => {
                    let v = answer(0);
                    events.push(("atomic load".to_string(), vec![get(ptr)]));
                    v
                }
                Inst::Call(ref ci) => {
                    let results: Vec<u128> = (0..ci.rets.len()).map(answer).collect();
                    events.push((
                        format!("{:?}", ci.target),
                        ci.args.iter().map(|&(_, ty, v)| mask(ty, get(v))).collect(),
                    ));
                    calls += 1;
                    if calls <= 64 && unwind >> (calls - 1) & 1 == 1 {
                        let Some(pad) = ci.lpad else {
                            end = End::Unwound;
                            break 'run;
                        };
                        (from, at) = (at, pad);
                        continue 'run;
                    }
                    for (&(_, ty, d), v) in ci.rets.iter().zip(results) {
                        vals[d.index()] = Some(mask(ty, v));
                    }
                    continue;
                }
                _ => panic!("exec: no {i:?}"),
            };
            let d = i.dst().expect("a result");
            vals[d.index()] = Some(mask(f.val_ty(d), v));
        }
        let get = |v: Val| vals[v.index()].unwrap_or_else(|| panic!("bb{}: v{} has no value: {:?}", at.0, v.0, b.term));
        let next = match b.term {
            Terminator::Jump(t) => t,
            Terminator::BrIf { cond, then_bb, else_bb } => [else_bb, then_bb][(get(cond) & 0xFF != 0) as usize],
            Terminator::BrICmp { ty, op, lhs, rhs, then_bb, else_bb } => {
                [else_bb, then_bb][icmp(ty, op, get(lhs), get(rhs)) as usize]
            }
            Terminator::BrICmpImm { ty, op, lhs, imm, then_bb, else_bb } => {
                [else_bb, then_bb][icmp(ty, op, get(lhs), imm as u128) as usize]
            }
            Terminator::Switch { val, ty, default, ref cases } => {
                let v = mask(ty, get(val));
                cases.iter().find(|c| mask(ty, c.0 as u128) == v).map_or(default, |c| c.1)
            }
            ref t => {
                end = match t {
                    Terminator::Ret(vs) => End::Ret(vs.iter().map(|&(_, ty, v)| mask(ty, get(v))).collect()),
                    Terminator::Trap => End::Trap,
                    Terminator::Unreachable => End::Unreachable,
                    _ => panic!("exec: no {t:?}"),
                };
                break;
            }
        };
        (from, at) = (at, next);
    }
    mem.retain(|&a, _| a < SLOTS);
    Run { events, mem, end }
}

/// Panics unless `f` is valid SSA: [`SsaFn::verify`], every use dominated by its definition, and in every block that can
/// be reached phis with one argument for each predecessor.
pub fn check(f: &SsaFn) {
    let fail = |what: String| panic!("{what}\n{}", crate::dump::text(f));
    f.verify().unwrap_or_else(&fail);
    let (dom, preds) = DomTree::compute_with_preds(f);
    // Block and position of each definition.
    let mut def: Vec<Option<(BlockId, usize)>> = vec![None; f.val_ty.len()];
    for (b, block) in f.blocks.iter().enumerate() {
        let b = BlockId(b as u32);
        block.phis.iter().for_each(|p| def[p.dst.index()] = Some((b, 0)));
        for (at, i) in block.insts.iter().enumerate() {
            i.for_each_def(|v| def[v.index()] = Some((b, at + 1)));
        }
    }
    for &b in &dom.rpo {
        let block = &f.blocks[b.index()];
        let used = |v: Val, at: BlockId, pos: usize| {
            let ok = def[v.index()].is_some_and(|(d, p)| if d == at { p < pos } else { dom.dominates(d, at) });
            if !ok {
                fail(format!("v{} is used in bb{} but not defined on every way there", v.0, at.0));
            }
        };
        let mut from: Vec<BlockId> = preds[b.index()].iter().copied().filter(|&p| dom.is_reachable(p)).collect();
        from.sort_unstable();
        from.dedup();
        for p in &block.phis {
            let mut args: Vec<BlockId> = p.args.iter().map(|a| a.0).filter(|&p| dom.is_reachable(p)).collect();
            args.sort_unstable();
            if args != from {
                fail(format!("bb{}: v{} has arguments for {args:?}, the predecessors are {from:?}", b.0, p.dst.0));
            }
            p.args.iter().filter(|a| dom.is_reachable(a.0)).for_each(|&(p, v)| used(v, p, usize::MAX));
        }
        for (at, i) in block.insts.iter().enumerate() {
            i.for_each_use(|v| used(v, b, at + 1));
        }
        block.term.for_each_use(|v| used(v, b, usize::MAX));
    }
}

/// A small random number generator.
pub struct Rng(pub u64);

impl Rng {
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    pub fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }

    pub fn one_in(&mut self, n: usize) -> bool {
        self.below(n) == 0
    }
}

/// A random function of two `I64` parameters: up to a dozen blocks with any edges between them, that load, combine, test
/// and store a few variables of small values, call, and unwind into landing pads; in SSA form.
pub fn random(seed: u64) -> SsaFn {
    let r = &mut Rng(seed);
    let mut f = SsaFn::new(0, format!("random{seed}"));
    let (n, pads) = (3 + r.below(9), r.below(3));
    let tys: Vec<Ty> = (0..2 + r.below(3)).map(|_| [Ty::I64, Ty::I8, Ty::I32][r.below(3)]).collect();
    let vars: Vec<SlotId> = tys.iter().map(|t| f.new_slot(t.bytes(), 8, u32::MAX)).collect();
    for b in 0..n + pads {
        f.new_block();
        let mut out: Vec<Inst> = Vec::new();
        if b == 0 {
            for (i, (&ty, &slot)) in tys.iter().zip(&vars).enumerate() {
                let val = if i < 2 {
                    let dst = f.new_val(Ty::I64);
                    out.push(Inst::Param { dst, ty: Ty::I64, reg: AbiReg::Gpr(i as u8) });
                    dst
                } else {
                    let dst = f.new_val(Ty::I64);
                    out.push(Inst::Const { dst, ty: Ty::I64, val: 1 });
                    dst
                };
                let low = if ty == Ty::I64 { val } else { f.new_val(ty) };
                if low != val {
                    out.push(Inst::Trunc { dst: low, dst_ty: ty, src_ty: Ty::I64, src: val });
                }
                out.push(Inst::SlotStore { ty, slot, off: 0, val: low });
            }
            // (Parameters come first.)
            out.sort_by_key(|i| !matches!(i, Inst::Param { .. }));
        } else if b >= n {
            let dst = f.new_val(Ty::Ptr);
            out.push(Inst::Param { dst, ty: Ty::Ptr, reg: AbiReg::Gpr(0) });
        }
        let read = |f: &mut SsaFn, out: &mut Vec<Inst>, i: usize| {
            let dst = f.new_val(tys[i]);
            out.push(Inst::SlotLoad { dst, ty: tys[i], slot: vars[i], off: 0 });
            dst
        };
        for _ in 0..r.below(4) {
            let i = r.below(vars.len());
            let ty = tys[i];
            let val = f.new_val(ty);
            match r.below(6) {
                0..=2 => out.push(Inst::Const { dst: val, ty, val: r.below(4) as u64 }),
                3 => {
                    let lhs = read(&mut f, &mut out, i);
                    let op = [IntBinOp::Add, IntBinOp::Xor, IntBinOp::And][r.below(3)];
                    out.push(Inst::IntBinImm { dst: val, ty, op, lhs, imm: r.below(4) as u64 });
                }
                4 => {
                    let (lhs, rhs) = (read(&mut f, &mut out, i), read(&mut f, &mut out, i));
                    out.push(Inst::IntBin { dst: val, ty, op: IntBinOp::Sub, lhs, rhs });
                }
                _ => {
                    let j = r.below(vars.len());
                    let (src, cond) = (read(&mut f, &mut out, j), f.new_val(Ty::I8));
                    let op = [ICmpOp::Eq, ICmpOp::ULt, ICmpOp::SGt][r.below(3)];
                    out.push(Inst::ICmpImm { dst: cond, ty: tys[j], op, lhs: src, imm: r.below(4) as u64 });
                    if ty == Ty::I8 {
                        out.push(Inst::Copy { dst: val, ty, src: cond });
                    } else {
                        out.push(Inst::ZExt { dst: val, dst_ty: ty, src_ty: Ty::I8, src: cond });
                    }
                }
            }
            out.push(Inst::SlotStore { ty, slot: vars[i], off: 0, val });
        }
        if r.one_in(2) {
            let i = r.below(vars.len());
            let arg = read(&mut f, &mut out, i);
            let lpad = (pads > 0 && r.one_in(2)).then(|| BlockId((n + r.below(pads)) as u32));
            let args = vec![(AbiReg::Gpr(0), tys[i], arg)];
            let target = CallTarget::Direct(r.below(3) as u32);
            out.push(Inst::Call(Box::new(CallInfo { target, args, rets: vec![], lpad, lpad_catch: false })));
        }
        // (The entry has no predecessors, and only calls lead to a landing pad.)
        let mut to = || {
            let ahead = b + 1 < n && !r.one_in(4);
            BlockId(if ahead { b + 1 + r.below(n - b - 1) } else { 1 + r.below(n - 1) } as u32)
        };
        let (then_bb, else_bb, third) = (to(), to(), to());
        let i = r.below(vars.len());
        // After a call that may unwind, what follows is in the block too: the branch reads a value from before it.
        let at = out.iter().position(|x| matches!(x, Inst::Call(_))).unwrap_or(out.len());
        let v = f.new_val(tys[i]);
        out.insert(at, Inst::SlotLoad { dst: v, ty: tys[i], slot: vars[i], off: 0 });
        f.blocks[b].insts = out;
        f.blocks[b].term = match r.below(8) {
            0 | 1 => Terminator::Jump(then_bb),
            2 | 3 if b > 0 => Terminator::Ret(vec![(AbiReg::Gpr(0), tys[i], v)]),
            4 => {
                let cases = vec![(0, then_bb), (1, else_bb)];
                Terminator::Switch { val: v, ty: tys[i], default: third, cases }
            }
            _ => {
                let op = [ICmpOp::Eq, ICmpOp::Ne, ICmpOp::ULt, ICmpOp::SGt][r.below(4)];
                Terminator::BrICmpImm { ty: tys[i], op, lhs: v, imm: r.below(4) as u64, then_bb, else_bb }
            }
        };
    }
    crate::mem2reg::run(&mut f);
    f
}

/// Runs `before` and `after` on small arguments, with and without unwinding calls, and panics where they differ.
pub fn same(before: &SsaFn, after: &SsaFn) {
    check(after);
    for (a, b) in [(0, 0), (0, 1), (1, 0), (2, 3), (3, 1), (u64::MAX as u128, 2)] {
        for unwind in [0, 1, 0b10, 0b101] {
            let (x, y) = (run(before, &[a, b], unwind, 200), run(after, &[a, b], unwind, 200));
            if !x.agrees(&y) {
                let (f, g) = (crate::dump::text(before), crate::dump::text(after));
                panic!("arguments {a} {b}, unwinding {unwind:b}:\n{f}\n{x:?}\n\n{g}\n{y:?}");
            }
        }
    }
}

#[test]
fn random_functions_are_valid_and_do_something() {
    let (mut ends, mut events) = (0, 0);
    for seed in 0..500 {
        let f = random(seed);
        check(&f);
        let r = run(&f, &[1, 2], 0, 200);
        ends += (r.end != End::Running) as usize;
        events += r.events.len();
    }
    assert!(ends > 250 && events > 1000, "{ends} ended, {events} events");
}
