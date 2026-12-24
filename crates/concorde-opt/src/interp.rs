//! A reference interpreter for scalar SSA, for tests only: runs a function before and after a pass and compares what
//! can be observed. Reading a value before its definition panics, so it also finds broken dominance.

use concorde_cpu::FxMap;

use crate::ir::{
    AtomicRmwOp, BlockId, CallTarget, FCmpOp, FltBinOp, FltUnOp, GlobalKind, Inst, IntBinOp, SsaFn, Terminator, Ty, Val,
};
use crate::sccp::{fold_icmp, fold_int_bin, fold_int_ovf, fold_int_un};

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum End {
    Ret(Vec<u64>),
    TailCall(Vec<u64>),
    Trap,
    Unreachable,
    /// The block limit was reached.
    Limit,
}

/// What another thread, a callee or the caller could see: calls, atomics, and stores outside the frame, in order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Event {
    Store(u64, u64),
    Call(u64, Vec<u64>),
    Atomic(u64, u64),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Run {
    pub end: End,
    pub events: Vec<Event>,
}

const FRAME: u64 = 0x7000_0000_0000;

fn hash(parts: &[u64]) -> u64 {
    parts.iter().fold(0x9e37_79b9_7f4a_7c15, |h, &x| {
        let h = (h ^ x).wrapping_mul(0xff51_afd7_ed55_8ccd);
        h ^ (h >> 32)
    })
}

struct Machine<'a> {
    f: &'a SsaFn,
    vals: Vec<Option<u64>>,
    mem: FxMap<u64, u8>,
    slots: Vec<u64>,
    events: Vec<Event>,
}

/// Runs `f` with the parameters `args` for at most `limit` blocks, calling `at_end` with each block that ran to its
/// terminator and the values so far.
pub fn run_with(f: &SsaFn, args: &[u64], limit: usize, mut at_end: impl FnMut(BlockId, &[Option<u64>])) -> Run {
    let mut at = FRAME;
    let slots = f
        .slots
        .iter()
        .map(|s| {
            at = at.next_multiple_of(s.align.max(16) as u64) + s.size as u64 + 64;
            at - s.size as u64 - 64
        })
        .collect();
    let mut m = Machine { f, vals: vec![None; f.val_ty.len()], mem: FxMap::default(), slots, events: Vec::new() };
    let (mut b, mut from) = (BlockId(0), BlockId::INVALID);
    let mut nth = 0;
    for _ in 0..limit {
        let blk = &f.blocks[b.index()];
        let ins: Vec<u64> = blk
            .phis
            .iter()
            .map(|p| {
                let a =
                    p.args.iter().find(|a| a.0 == from).unwrap_or_else(|| panic!("no argument for {from:?} in {b:?}"));
                m.get(a.1)
            })
            .collect();
        for (p, v) in blk.phis.iter().zip(ins) {
            m.set(p.dst, v);
        }
        let mut next = None;
        for i in &blk.insts {
            if let Inst::Param { dst, .. } = *i {
                m.set(dst, args[nth]);
                nth += 1;
            } else if let Some(pad) = m.step(i) {
                next = Some(pad);
                break;
            }
        }
        if next.is_none() {
            at_end(b, &m.vals);
            next = match m.leave(&blk.term) {
                Ok(b) => Some(b),
                Err(end) => return Run { end, events: m.events },
            };
        }
        (from, b) = (b, next.expect("set above"));
    }
    Run { end: End::Limit, events: m.events }
}

impl Machine<'_> {
    fn get(&self, v: Val) -> u64 {
        self.vals[v.index()].unwrap_or_else(|| panic!("v{} read before its definition", v.0))
    }

    fn set(&mut self, v: Val, x: u64) {
        let ty = self.f.val_ty(v);
        assert!(!matches!(ty, Ty::I128 | Ty::V128), "scalar functions only");
        self.vals[v.index()] = Some(x & ty.mask_u64());
    }

    fn load(&self, ty: Ty, p: u64) -> u64 {
        let byte = |a: u64| self.mem.get(&a).copied().unwrap_or(hash(&[a]) as u8);
        (0..ty.bytes() as u64).fold(0, |x, i| x | (byte(p.wrapping_add(i)) as u64) << (8 * i))
    }

    fn store(&mut self, ty: Ty, p: u64, x: u64) {
        for i in 0..ty.bytes() as u64 {
            self.mem.insert(p.wrapping_add(i), (x >> (8 * i)) as u8);
        }
        if !(FRAME..FRAME << 1).contains(&p) {
            self.events.push(Event::Store(p, x & ty.mask_u64()));
        }
    }

    fn copy(&mut self, to: u64, from: u64, len: u32) {
        let bytes: Vec<u64> = (0..len as u64).map(|i| self.load(Ty::I8, from.wrapping_add(i))).collect();
        for (i, b) in bytes.into_iter().enumerate() {
            self.store(Ty::I8, to.wrapping_add(i as u64), b);
        }
    }

    /// Runs one instruction; returns the landing pad if it unwinds.
    fn step(&mut self, i: &Inst) -> Option<BlockId> {
        let slot = |m: &Self, s: crate::ir::SlotId, off: i64| m.slots[s.index()].wrapping_add_signed(off);
        match *i {
            Inst::Const { dst, val, .. } => self.set(dst, val),
            Inst::Copy { dst, src, .. } | Inst::Bitcast { dst, src, .. } => self.set(dst, self.get(src)),
            Inst::StackAddr { dst, slot: s, off } => self.set(dst, slot(self, s, off as i64)),
            Inst::GlobalAddr { dst, kind } => {
                let (k, n) = match kind {
                    GlobalKind::Data(n) => (1, n),
                    GlobalKind::Rodata(n) => (2, n),
                    GlobalKind::Func(n) => (3, n),
                    GlobalKind::ExtDataGot(n) => (4, n),
                    GlobalKind::Tls(n) => (5, n),
                };
                self.set(dst, (k << 40) + ((n as u64) << 4));
            }
            Inst::ParamAddr { dst, off } => self.set(dst, (6 << 40) + off as u64),
            Inst::IntBin { dst, ty, op, lhs, rhs } => {
                let x = fold_int_bin(ty, op, self.get(lhs), self.get(rhs));
                self.set(dst, x.expect("defined operation"));
            }
            Inst::IntBinImm { dst, ty, op, lhs, imm } => {
                self.set(dst, fold_int_bin(ty, op, self.get(lhs), imm).expect("defined operation"));
            }
            Inst::IntUn { dst, ty, op, src } => self.set(dst, fold_int_un(ty, op, self.get(src)).expect("scalar")),
            Inst::FltBin { dst, ty, op, lhs, rhs } => {
                let (a, b) = (self.get(lhs), self.get(rhs));
                macro_rules! go {
                    ($t:ty, $u:ty) => {{
                        let (a, b) = (<$t>::from_bits(a as $u), <$t>::from_bits(b as $u));
                        let r = match op {
                            FltBinOp::FAdd => a + b,
                            FltBinOp::FSub => a - b,
                            FltBinOp::FMul => a * b,
                            FltBinOp::FDiv => a / b,
                        };
                        r.to_bits() as u64
                    }};
                }
                self.set(dst, if ty == Ty::F32 { go!(f32, u32) } else { go!(f64, u64) });
            }
            Inst::FltUn { dst, ty, op, src } => {
                let a = self.get(src);
                macro_rules! go {
                    ($t:ty, $u:ty) => {{
                        let a = <$t>::from_bits(a as $u);
                        let r = match op {
                            FltUnOp::FNeg => -a,
                            FltUnOp::FSqrt => a.sqrt(),
                        };
                        r.to_bits() as u64
                    }};
                }
                self.set(dst, if ty == Ty::F32 { go!(f32, u32) } else { go!(f64, u64) });
            }
            Inst::MAdd { dst, ty, lhs, rhs, acc, is_sub } => {
                assert!(ty.is_scalar_gpr(), "integer multiply-add only");
                let p = self.get(lhs).wrapping_mul(self.get(rhs));
                let a = self.get(acc);
                self.set(dst, if is_sub { a.wrapping_sub(p) } else { a.wrapping_add(p) } & ty.mask_u64());
            }
            Inst::ICmp { dst, ty, op, lhs, rhs } => {
                self.set(dst, fold_icmp(ty, op, self.get(lhs), self.get(rhs)).expect("scalar"));
            }
            Inst::ICmpImm { dst, ty, op, lhs, imm } => {
                self.set(dst, fold_icmp(ty, op, self.get(lhs), imm).expect("scalar"));
            }
            Inst::FCmp { dst, ty, op, lhs, rhs } => {
                let wide = |x: u64| if ty == Ty::F32 { f32::from_bits(x as u32) as f64 } else { f64::from_bits(x) };
                let (a, b) = (wide(self.get(lhs)), wide(self.get(rhs)));
                let r = match op {
                    FCmpOp::Eq => a == b,
                    FCmpOp::Ne => a != b,
                    FCmpOp::Lt => a < b,
                    FCmpOp::Le => a <= b,
                    FCmpOp::Gt => a > b,
                    FCmpOp::Ge => a >= b,
                };
                self.set(dst, r as u64);
            }
            Inst::Select { dst, cond, tval, fval, .. } => {
                let (t, f) = (self.get(tval), self.get(fval));
                self.set(dst, if self.get(cond) != 0 { t } else { f });
            }
            Inst::ZExt { dst, src_ty, src, .. } => self.set(dst, self.get(src) & src_ty.mask_u64()),
            Inst::SExt { dst, src_ty, src, .. } => {
                self.set(dst, crate::sccp::sext_i64(src_ty, self.get(src) & src_ty.mask_u64()) as u64);
            }
            Inst::Trunc { dst, src, .. } => self.set(dst, self.get(src)),
            Inst::IntOvf { dst_val, dst_ovf, ty, op, lhs, rhs } => {
                let (v, o) = fold_int_ovf(ty, op, self.get(lhs), self.get(rhs)).expect("scalar");
                self.set(dst_val, v);
                self.set(dst_ovf, o);
            }
            Inst::PtrIdx { dst, base, idx, scale } => {
                self.set(dst, self.get(base).wrapping_add(self.get(idx) << scale));
            }
            Inst::Load { dst, ty, ptr, off } => {
                self.set(dst, self.load(ty, self.get(ptr).wrapping_add_signed(off as i64)));
            }
            Inst::LoadIdx { dst, ty, base, idx, scale } => {
                self.set(dst, self.load(ty, self.get(base).wrapping_add(self.get(idx) << scale)));
            }
            Inst::Store { ty, ptr, off, val } => {
                self.store(ty, self.get(ptr).wrapping_add_signed(off as i64), self.get(val));
            }
            Inst::StoreIdx { ty, base, idx, scale, val } => {
                self.store(ty, self.get(base).wrapping_add(self.get(idx) << scale), self.get(val));
            }
            Inst::SlotLoad { dst, ty, slot: s, off } => self.set(dst, self.load(ty, slot(self, s, off as i64))),
            Inst::SlotStore { ty, slot: s, off, val } => self.store(ty, slot(self, s, off as i64), self.get(val)),
            Inst::SlotCopy { dst_slot, dst_off, src_slot, src_off, len } => {
                self.copy(slot(self, dst_slot, dst_off as i64), slot(self, src_slot, src_off as i64), len);
            }
            Inst::MemCpy { dst, src, len } => self.copy(self.get(dst), self.get(src), len),
            Inst::Call(ref ci) => {
                let args: Vec<u64> = ci.args.iter().map(|a| self.get(a.2)).collect();
                let target = self.target(ci.target);
                let h = hash(&[target, hash(&args), self.events.len() as u64]);
                self.events.push(Event::Call(target, args));
                if let Some(pad) = ci.lpad.filter(|_| h.is_multiple_of(4)) {
                    for r in &ci.rets {
                        self.set(r.2, h);
                    }
                    return Some(pad);
                }
                for (n, r) in ci.rets.iter().enumerate() {
                    self.set(r.2, hash(&[h, n as u64]));
                }
            }
            Inst::AtomicLoad { dst, ty, ptr, .. } => {
                let p = self.get(ptr);
                self.events.push(Event::Atomic(p, 0));
                self.set(dst, self.load(ty, p));
            }
            Inst::AtomicStore { ty, ptr, val, .. } => {
                let (p, x) = (self.get(ptr), self.get(val));
                self.events.push(Event::Atomic(p, x));
                self.store(ty, p, x);
            }
            Inst::AtomicRmw { dst, ty, op: AtomicRmwOp::Add, ptr, val, .. } => {
                let (p, x) = (self.get(ptr), self.get(val));
                let old = self.load(ty, p);
                self.events.push(Event::Atomic(p, x));
                self.store(ty, p, fold_int_bin(ty, IntBinOp::Add, old, x).expect("scalar"));
                self.set(dst, old);
            }
            Inst::Fence { .. } => self.events.push(Event::Atomic(0, 0)),
            ref other => panic!("not interpreted: {other:?}"),
        }
        None
    }

    fn target(&self, t: CallTarget) -> u64 {
        match t {
            CallTarget::Direct(n) => n as u64,
            CallTarget::Ext(n) => (1 << 32) + n as u64,
            CallTarget::Indirect(v) => self.get(v),
        }
    }

    fn leave(&self, t: &Terminator) -> Result<BlockId, End> {
        let pick = |c: bool, a: BlockId, b: BlockId| Ok(if c { a } else { b });
        match *t {
            Terminator::Jump(b) => Ok(b),
            Terminator::BrIf { cond, then_bb, else_bb } => pick(self.get(cond) != 0, then_bb, else_bb),
            Terminator::BrICmp { ty, op, lhs, rhs, then_bb, else_bb } => {
                pick(fold_icmp(ty, op, self.get(lhs), self.get(rhs)) == Some(1), then_bb, else_bb)
            }
            Terminator::BrICmpImm { ty, op, lhs, imm, then_bb, else_bb } => {
                pick(fold_icmp(ty, op, self.get(lhs), imm) == Some(1), then_bb, else_bb)
            }
            Terminator::Switch { val, ty, default, ref cases } => {
                let x = self.get(val) & ty.mask_u64();
                Ok(cases.iter().find(|c| c.0 & ty.mask_u64() == x).map_or(default, |c| c.1))
            }
            Terminator::Ret(ref vs) => Err(End::Ret(vs.iter().map(|v| self.get(v.2)).collect())),
            Terminator::TailCall { target, ref args } => {
                let mut all = vec![self.target(target)];
                all.extend(args.iter().map(|a| self.get(a.2)));
                Err(End::TailCall(all))
            }
            Terminator::Trap => Err(End::Trap),
            Terminator::Unreachable => Err(End::Unreachable),
        }
    }
}
