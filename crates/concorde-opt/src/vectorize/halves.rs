//! Two values of 32 bits in memory that travel in one register.
//!
//! A `(f32, f32)` or half of a `[f32; 4]` that a function returns comes in a 64-bit register, and that is what the caller
//! stores: `lo | hi << 32`. Two stores of the halves say the same with less work, and are lanes to a vector. In the same
//! way a load of which only the halves are used becomes two.

use crate::ir::{Inst, IntBinOp, SsaFn, Ty, Val};
use crate::scev::Defs;

/// Splits such stores and loads. Returns how many.
pub fn run(f: &mut SsaFn) -> usize {
    let wide = |i: &Inst| {
        use Inst::{Load, LoadIdx, Store, StoreIdx};
        let (Load { ty, .. } | LoadIdx { ty, .. } | Store { ty, .. } | StoreIdx { ty, .. }) = i else { return false };
        *ty == Ty::I64
    };
    let (mut has_wide_store, mut has_wide_load) = (false, false);
    let (mut has_join_op, mut has_lshr32, mut has_trunc32) = (false, false, false);
    for b in &f.blocks {
        for i in &b.insts {
            match *i {
                Inst::Store { ty: Ty::I64, .. } | Inst::StoreIdx { ty: Ty::I64, .. } => has_wide_store = true,
                Inst::Load { ty: Ty::I64, .. } | Inst::LoadIdx { ty: Ty::I64, .. } => has_wide_load = true,
                Inst::ZExt { src_ty: Ty::I32, .. } | Inst::IntBinImm { op: IntBinOp::Shl, imm: 32, .. } => {
                    has_join_op = true;
                }
                Inst::IntBinImm { op: IntBinOp::LShr, imm: 32, .. } => has_lshr32 = true,
                Inst::Trunc { dst_ty: Ty::I32, .. } => has_trunc32 = true,
                _ => {}
            }
        }
    }
    let can_store = has_wide_store && has_join_op;
    let can_load = has_wide_load && has_lshr32 && has_trunc32;
    if !can_store && !can_load {
        return 0;
    }
    let defs = Defs::new(f);
    let mut users: Vec<Vec<(u32, u32)>> = if can_load { vec![Vec::new(); f.val_ty.len()] } else { Vec::new() };
    let mut uses = vec![0u32; f.val_ty.len()];
    for (b, block) in f.blocks.iter().enumerate() {
        for (i, inst) in block.insts.iter().enumerate() {
            inst.for_each_use(|v| {
                if can_load {
                    users[v.index()].push((b as u32, i as u32));
                }
                uses[v.index()] += 1;
            });
        }
        block.phis.iter().flat_map(|p| &p.args).for_each(|a| uses[a.1.index()] += 1);
        block.term.for_each_use(|v| uses[v.index()] += 1);
    }
    let mut splits: Vec<(usize, usize, Split)> = Vec::new();
    for (b, block) in f.blocks.iter().enumerate() {
        for (i, inst) in block.insts.iter().enumerate().filter(|i| wide(i.1)) {
            let split = match *inst {
                Inst::Store { val, off, .. } if can_store && uses[val.index()] == 1 && off.checked_add(4).is_some() => {
                    joined(f, &defs, val).map(|(lo, hi)| Split::Store(lo, hi))
                }
                Inst::StoreIdx { val, .. } if can_store && uses[val.index()] == 1 => {
                    joined(f, &defs, val).map(|(lo, hi)| Split::Store(lo, hi))
                }
                Inst::Load { dst, off, .. } if can_load && off.checked_add(4).is_some() => {
                    parted(f, &users, &uses, dst).map(|(lo, hi)| Split::Load(lo, hi))
                }
                Inst::LoadIdx { dst, .. } if can_load => {
                    parted(f, &users, &uses, dst).map(|(lo, hi)| Split::Load(lo, hi))
                }
                _ => None,
            };
            splits.extend(split.map(|s| (b, i, s)));
        }
    }
    let done = splits.len();
    // From the last to the first, so that the places of the others stay what they are.
    for (b, i, split) in splits.into_iter().rev() {
        let mut out = Vec::new();
        let (ptr, off) = match f.blocks[b].insts[i] {
            Inst::Load { ptr, off, .. } | Inst::Store { ptr, off, .. } => (ptr, off),
            Inst::LoadIdx { base, idx, scale, .. } | Inst::StoreIdx { base, idx, scale, .. } => {
                let dst = f.new_val(Ty::Ptr);
                out.push(Inst::PtrIdx { dst, base, idx, scale });
                (dst, 0)
            }
            _ => unreachable!("a load or a store"),
        };
        let hi_off = off.checked_add(4).expect("checked when collecting splits");
        match split {
            Split::Store(lo, hi) => {
                for (half, off) in [(lo, off), (hi, hi_off)] {
                    let val = match half {
                        Half::Val(v) => v,
                        Half::Const(val) => {
                            let dst = f.new_val(Ty::I32);
                            out.push(Inst::Const { dst, ty: Ty::I32, val });
                            dst
                        }
                    };
                    out.push(Inst::Store { ty: f.val_ty(val), ptr, off, val });
                }
            }
            Split::Load(lo, hi) => {
                for (vals, off) in [(lo, off), (hi, hi_off)] {
                    // Who read the half out of the register now copies it.
                    let Some(&first) = vals.first() else { continue };
                    let ty = f.val_ty(first);
                    let src = f.new_val(ty);
                    out.push(Inst::Load { dst: src, ty, ptr, off });
                    for v in vals {
                        let (b, i) = defs.pos(v).expect("an instruction");
                        // (Behind this place, where instructions may have moved up already.)
                        let at = f.blocks[b].insts[i..].iter().position(|x| x.dst() == Some(v)).expect("still there");
                        f.blocks[b].insts[i + at] = Inst::Copy { dst: v, ty, src };
                    }
                }
            }
        }
        f.blocks[b].insts.splice(i..=i, out);
    }
    if done > 0 {
        crate::gvn::dce(f);
    }
    done
}

enum Split {
    Store(Half, Half),
    /// The values that are the lower and the upper half, all of one type each.
    Load(Vec<Val>, Vec<Val>),
}

#[derive(Clone, Copy)]
enum Half {
    Val(Val),
    Const(u64),
}

/// The halves of `v = lo | hi << 32`.
fn joined(f: &SsaFn, defs: &Defs, v: Val) -> Option<(Half, Half)> {
    let upper = |v: Val| match *defs.inst(f, v)? {
        Inst::IntBinImm { op: IntBinOp::Shl, lhs, imm: 32, .. } => lower(f, defs, lhs),
        _ => None,
    };
    match *defs.inst(f, v)? {
        Inst::IntBin { op: IntBinOp::Or | IntBinOp::Add | IntBinOp::Xor, lhs, rhs, .. } => {
            [(lhs, rhs), (rhs, lhs)].into_iter().find_map(|(l, h)| Some((lower(f, defs, l)?, upper(h)?)))
        }
        Inst::IntBinImm { op: IntBinOp::Or, lhs, imm, .. } => match (lower(f, defs, lhs), upper(lhs)) {
            (Some(lo), _) if imm as u32 == 0 => Some((lo, Half::Const(imm >> 32))),
            (_, Some(hi)) if imm >> 32 == 0 => Some((Half::Const(imm), hi)),
            _ => None,
        },
        _ => None,
    }
}

/// The 32 bits that `v` extends; as a float, if they are one.
fn lower(f: &SsaFn, defs: &Defs, v: Val) -> Option<Half> {
    match *defs.inst(f, v)? {
        Inst::ZExt { src_ty: Ty::I32, src, .. } => match defs.inst(f, src) {
            Some(&Inst::Bitcast { src: x, .. }) if f.val_ty(x) == Ty::F32 => Some(Half::Val(x)),
            _ => Some(Half::Val(src)),
        },
        _ => None,
    }
}

/// The halves of the loaded `v`, if nothing else of it is used.
fn parted(f: &SsaFn, users: &[Vec<(u32, u32)>], uses: &[u32], v: Val) -> Option<(Vec<Val>, Vec<Val>)> {
    // Every use must be one of an instruction.
    let all = |v: Val| (users[v.index()].len() == uses[v.index()] as usize).then(|| &users[v.index()]);
    let inst = |&(b, i): &(u32, u32)| &f.blocks[b as usize].insts[i as usize];
    let (mut lo, mut hi) = (Vec::new(), Vec::new());
    for u in all(v)? {
        match *inst(u) {
            Inst::Trunc { dst, dst_ty: Ty::I32, .. } => lo.push(dst),
            Inst::IntBinImm { dst, op: IntBinOp::LShr, imm: 32, .. } => {
                for u in all(dst)? {
                    let Inst::Trunc { dst, dst_ty: Ty::I32, .. } = *inst(u) else { return None };
                    hi.push(dst);
                }
            }
            _ => return None,
        }
    }
    // A half that is only ever a float is loaded as one.
    let floats = |half: Vec<Val>| -> Vec<Val> {
        let of = |&x: &Val| -> Option<Vec<Val>> {
            all(x)?
                .iter()
                .map(|u| match *inst(u) {
                    Inst::Bitcast { dst, dst_ty: Ty::F32, .. } => Some(dst),
                    _ => None,
                })
                .collect()
        };
        half.iter().map(of).collect::<Option<Vec<_>>>().map_or(half, |v| v.concat())
    };
    // (Nobody may use the float.)
    let (lo, hi) = (!lo.is_empty() && !hi.is_empty()).then(|| (floats(lo), floats(hi)))?;
    (!lo.is_empty() || !hi.is_empty()).then_some((lo, hi))
}

#[cfg(test)]
mod tests {
    use super::super::interp::{End, Mem, Region, run as interpret};
    use super::*;
    use crate::ir::{AbiReg, Terminator};

    /// Random straight-line code that takes 64-bit values apart, puts them together and stores them.
    #[test]
    fn memory_ends_up_the_same() {
        let mut r = 0x9E37_79B9_7F4A_7C15u64;
        let mut rnd = move |n: usize| {
            r ^= r << 13;
            r ^= r >> 7;
            r ^= r << 17;
            (r % n as u64) as usize
        };
        let (mut stores, mut splits) = (0, 0);
        for case in 0..5000 {
            let mut f = SsaFn::new(0, "halves".into());
            f.new_block();
            let mut vals: Vec<(Val, Ty)> = Vec::new();
            let mut insts: Vec<Inst> = Vec::new();
            for (i, ty) in [Ty::Ptr, Ty::I64, Ty::I64].into_iter().enumerate() {
                let v = f.new_val(ty);
                f.params.push((AbiReg::Gpr(i as u8), ty, v));
                insts.push(Inst::Param { dst: v, ty, reg: AbiReg::Gpr(i as u8) });
                vals.push((v, ty));
            }
            let ptr = vals.remove(0).0;
            let idx = f.new_val(Ty::I64);
            insts.push(Inst::Const { dst: idx, ty: Ty::I64, val: 2 });
            for _ in 0..30 {
                let pick = |rnd: &mut dyn FnMut(usize) -> usize, ty: Ty| {
                    // The latest values most of the time.
                    let of: Vec<Val> = vals.iter().filter(|v| v.1 == ty).map(|v| v.0).collect();
                    let n = of.len().min(if rnd(3) == 0 { 99 } else { 3 });
                    (n > 0).then(|| of[of.len() - 1 - rnd(n)])
                };
                let off = 8 * rnd(4) as i32 + 4 * (rnd(6) == 0) as i32;
                let new = match rnd(12) {
                    0 | 1 => Some((Ty::I64, Inst::Load { dst: Val(0), ty: Ty::I64, ptr, off })),
                    2 => Some((Ty::I64, Inst::LoadIdx { dst: Val(0), ty: Ty::I64, base: ptr, idx, scale: 3 })),
                    3 | 4 => pick(&mut rnd, Ty::I64)
                        .map(|src| (Ty::I32, Inst::Trunc { dst: Val(0), dst_ty: Ty::I32, src_ty: Ty::I64, src })),
                    5 | 6 => pick(&mut rnd, Ty::I64).map(|lhs| {
                        let op = if rnd(2) == 0 { IntBinOp::LShr } else { IntBinOp::Shl };
                        (Ty::I64, Inst::IntBinImm { dst: Val(0), ty: Ty::I64, op, lhs, imm: 32 })
                    }),
                    7 => pick(&mut rnd, Ty::I32)
                        .map(|src| (Ty::I64, Inst::ZExt { dst: Val(0), dst_ty: Ty::I64, src_ty: Ty::I32, src })),
                    8 if rnd(2) == 0 => pick(&mut rnd, Ty::I32)
                        .map(|src| (Ty::F32, Inst::Bitcast { dst: Val(0), dst_ty: Ty::F32, src })),
                    8 => pick(&mut rnd, Ty::F32)
                        .map(|src| (Ty::I32, Inst::Bitcast { dst: Val(0), dst_ty: Ty::I32, src })),
                    9 => pick(&mut rnd, Ty::I64).map(|lhs| {
                        let imm = [7u64, 7 << 32, 0xFFFF_FFFF, 1 << 31][rnd(4)];
                        (Ty::I64, Inst::IntBinImm { dst: Val(0), ty: Ty::I64, op: IntBinOp::Or, lhs, imm })
                    }),
                    _ => {
                        // Two halves joined and stored: any two numbers, or such as the pass looks for.
                        let (mut lo, mut hi) = (pick(&mut rnd, Ty::I64), pick(&mut rnd, Ty::I64));
                        if let (Some(a), Some(b), true) = (pick(&mut rnd, Ty::I32), pick(&mut rnd, Ty::I32), rnd(3) > 0)
                        {
                            let [x, y, z] = [(); 3].map(|_| f.new_val(Ty::I64));
                            let ext = |dst, src| Inst::ZExt { dst, dst_ty: Ty::I64, src_ty: Ty::I32, src };
                            insts.extend([ext(x, a), ext(y, b)]);
                            let imm = if rnd(5) == 0 { 31 } else { 32 };
                            insts.push(Inst::IntBinImm { dst: z, ty: Ty::I64, op: IntBinOp::Shl, lhs: y, imm });
                            (lo, hi) = if rnd(2) == 0 { (Some(x), Some(z)) } else { (Some(z), Some(x)) };
                        }
                        let (Some(lhs), Some(rhs)) = (lo, hi) else { continue };
                        let val = f.new_val(Ty::I64);
                        let (ty, op) = (Ty::I64, IntBinOp::Or);
                        insts.push(if rnd(4) == 0 {
                            let imm = [7u64, 7 << 32, 0xFFFF_FFFF, 1 << 31, 1 << 32 | 1][rnd(5)];
                            Inst::IntBinImm { dst: val, ty, op, lhs, imm }
                        } else {
                            Inst::IntBin { dst: val, ty, op, lhs, rhs }
                        });
                        insts.push(match rnd(3) {
                            0 => Inst::StoreIdx { ty: Ty::I64, base: ptr, idx, scale: 3, val },
                            _ => Inst::Store { ty: Ty::I64, ptr, off, val },
                        });
                        if rnd(4) == 0 {
                            vals.push((val, Ty::I64));
                        }
                        stores += 1;
                        None
                    }
                };
                let Some((ty, mut inst)) = new else { continue };
                if matches!(inst, Inst::Load { .. } | Inst::LoadIdx { .. }) && rnd(2) == 0 {
                    // Taken apart at once, and not used whole.
                    let (v, h, a, b) = (f.new_val(ty), f.new_val(ty), f.new_val(Ty::I32), f.new_val(Ty::I32));
                    inst.remap_defs(|d| *d = v);
                    let half = |dst, src| Inst::Trunc { dst, dst_ty: Ty::I32, src_ty: Ty::I64, src };
                    insts.extend([inst, half(a, v)]);
                    insts.push(Inst::IntBinImm { dst: h, ty, op: IntBinOp::LShr, lhs: v, imm: 32 });
                    insts.push(half(b, h));
                    vals.extend([(a, Ty::I32), (b, Ty::I32)]);
                } else {
                    let v = f.new_val(ty);
                    inst.remap_defs(|d| *d = v);
                    insts.push(inst);
                    vals.push((v, ty));
                }
            }
            f.blocks[0].insts = insts;
            let last = vals.iter().rfind(|v| v.1 == Ty::I64).expect("a parameter").0;
            f.blocks[0].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, last)]);
            f.verify().unwrap();
            let mut g = f.clone();
            splits += run(&mut g);
            g.verify().unwrap_or_else(|e| panic!("case {case}: {e}\n{}", crate::dump::text(&g)));
            let data: Vec<u8> = (0..48).map(|_| rnd(256) as u8).collect();
            let args = [0x1000, rnd(usize::MAX) as u128, rnd(usize::MAX) as u128];
            let [a, b] = [&f, &g].map(|f| {
                let mut mem = Mem::new(vec![Region { base: 0x1000, data: data.clone(), writable: true }]);
                let end = interpret(f, &args, &mut mem, 1000).unwrap().end;
                assert!(matches!(end, End::Ret(_)));
                (mem.0, end)
            });
            assert!(a == b, "case {case}\n{}\n{}", crate::dump::text(&f), crate::dump::text(&g));
        }
        assert!(splits > stores / 2, "{splits} of {stores}");
    }

    #[test]
    fn extreme_offset_does_not_overflow_when_splitting_halves() {
        let mut f = SsaFn::new(0, "halves_ovf".into());
        f.new_block();
        let ptr = f.new_val(Ty::Ptr);
        let lo = f.new_val(Ty::I32);
        let hi = f.new_val(Ty::I32);
        let zlo = f.new_val(Ty::I64);
        let zhi = f.new_val(Ty::I64);
        let sh = f.new_val(Ty::I64);
        let joined = f.new_val(Ty::I64);
        let ld = f.new_val(Ty::I64);
        let a = f.new_val(Ty::I32);
        let h = f.new_val(Ty::I64);
        let b = f.new_val(Ty::I32);
        let sum = f.new_val(Ty::I32);
        f.params = vec![(AbiReg::Gpr(0), Ty::Ptr, ptr), (AbiReg::Gpr(1), Ty::I32, lo), (AbiReg::Gpr(2), Ty::I32, hi)];
        f.blocks[0].insts = vec![
            Inst::Param { dst: ptr, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: lo, ty: Ty::I32, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: hi, ty: Ty::I32, reg: AbiReg::Gpr(2) },
            Inst::ZExt { dst: zlo, dst_ty: Ty::I64, src_ty: Ty::I32, src: lo },
            Inst::ZExt { dst: zhi, dst_ty: Ty::I64, src_ty: Ty::I32, src: hi },
            Inst::IntBinImm { dst: sh, ty: Ty::I64, op: IntBinOp::Shl, lhs: zhi, imm: 32 },
            Inst::IntBin { dst: joined, ty: Ty::I64, op: IntBinOp::Or, lhs: zlo, rhs: sh },
            Inst::Store { ty: Ty::I64, ptr, off: i32::MAX - 2, val: joined },
            Inst::Load { dst: ld, ty: Ty::I64, ptr, off: i32::MAX - 2 },
            Inst::Trunc { dst: a, dst_ty: Ty::I32, src_ty: Ty::I64, src: ld },
            Inst::IntBinImm { dst: h, ty: Ty::I64, op: IntBinOp::LShr, lhs: ld, imm: 32 },
            Inst::Trunc { dst: b, dst_ty: Ty::I32, src_ty: Ty::I64, src: h },
            Inst::IntBin { dst: sum, ty: Ty::I32, op: IntBinOp::Add, lhs: a, rhs: b },
        ];
        f.blocks[0].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I32, sum)]);
        f.verify().unwrap();
        assert_eq!(run(&mut f), 0);
        f.verify().unwrap();
    }
}
