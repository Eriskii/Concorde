//! Dominator-tree scoped GVN/CSE, full integer constant folding, algebraic identities,
//! power-of-2 strength reduction, `OP_MADD`/`OP_MSUB` fusion, Granlund-Montgomery exact
//! magic-number constant division & modulo (`OP_MULHU`/`OP_MULHS`), and branchless
//! diamond if-conversion to `OP_SELECT`.

use concorde_codegen::ir::Op;
use concorde_codegen::opcodes::*;
use concorde_ty::solve_cpu::tcx::FxMap;

use super::cfg::{Cfg, branch_target};
use crate::peephole::classify::{
    eval_const_cmp, is_pure_scalar_def, op_accesses, reach, slot_of, tsz,
};

const NOP: Op = Op { code: OP_NOP, ty: TY_I8, flags: 0, d: 0, a: 0, b: 0 };

/// Lightweight clean-slot & write-count table for mid-end value numbering and transforms.
pub struct SlotInfo {
    /// Clean scalar width (`1, 2, 4, 8`) or `0` if poisoned/untracked/overlapping.
    pub sz: Vec<u8>,
    /// Total write count across the function (`1` => SSA-like single-def slot safe for cross-BB GVN!).
    pub writes: Vec<u16>,
    /// Total read count across the function.
    pub reads: Vec<u16>,
}

impl SlotInfo {
    pub fn analyze(ops: &[Op]) -> Self {
        let mut max_off = 0usize;
        for op in ops.iter().skip(1) {
            match op.code {
                OP_FRAMEADDR => max_off = max_off.max((op.a as usize).saturating_add(64)),
                OP_COPYN => {
                    let n = op.b.max(1) as usize;
                    max_off = max_off.max((op.d as usize).saturating_add(n));
                    max_off = max_off.max((op.a as usize).saturating_add(n));
                }
                _ => {}
            }
            let (acc, n) = op_accesses(op);
            for a in &acc[..n] {
                let hi = (slot_of(op, a.field) as usize).saturating_add(a.size as usize);
                max_off = max_off.max(hi);
            }
        }
        let cap = max_off.min(16384);
        let mut sz = vec![0u8; cap];
        let mut poison = vec![false; cap];
        let mut writes = vec![0u16; cap];
        let mut reads = vec![0u16; cap];

        let mark_poison = |poison: &mut [bool], lo: usize, len: usize| {
            let hi = lo.saturating_add(len).min(poison.len());
            for p in &mut poison[lo.min(hi)..hi] {
                *p = true;
            }
        };

        for op in ops.iter().skip(1) {
            match op.code {
                OP_FRAMEADDR => mark_poison(&mut poison, op.a as usize, 64),
                OP_COPYN => {
                    let n = op.b.max(1) as usize;
                    mark_poison(&mut poison, op.d as usize, n);
                    mark_poison(&mut poison, op.a as usize, n);
                }
                _ => {}
            }
            let (acc, n) = op_accesses(op);
            for a in &acc[..n] {
                let off = slot_of(op, a.field) as usize;
                let asz = a.size;
                if off >= cap {
                    continue;
                }
                if !matches!(asz, 1 | 2 | 4 | 8) || off + asz as usize > cap {
                    mark_poison(&mut poison, off, asz as usize);
                    continue;
                }
                if sz[off] == 0 {
                    sz[off] = asz;
                } else if sz[off] != asz {
                    mark_poison(&mut poison, off, asz.max(sz[off]) as usize);
                }
                if a.input {
                    reads[off] = reads[off].saturating_add(1);
                } else {
                    writes[off] = writes[off].saturating_add(1);
                }
            }
        }
        // Order-independent overlap poisoning: any slot `[i, i + s)` that overlaps ANY poisoned byte OR ANY other
        // slot head `j` (`i < j < i + s`) poisons BOTH `i` and `j`, regardless of which op appeared first in `ops`.
        for i in 0..cap {
            let s = sz[i] as usize;
            if s == 0 {
                continue;
            }
            let hi = (i + s).min(cap);
            let mut bad = poison[i];
            for b in (i + 1)..hi {
                if poison[b] || sz[b] != 0 {
                    bad = true;
                    poison[b] = true;
                }
            }
            if bad {
                poison[i] = true;
            }
        }
        for i in 0..cap {
            if poison[i] {
                sz[i] = 0;
            }
        }
        Self { sz, writes, reads }
    }

    #[inline]
    pub fn clean(&self, s: u32) -> u8 {
        self.sz.get(s as usize).copied().unwrap_or(0)
    }

    #[inline]
    pub fn is_ssa(&self, s: u32) -> bool {
        let i = s as usize;
        i < self.sz.len() && self.sz[i] != 0 && self.writes[i] == 1
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum ExprKey {
    Const(u8, u64),
    GlobalAddr(u8, u32),
    FuncAddr(u32),
    Unary(u8, u8, u16, u32),
    Binary(u8, u8, u16, u32, u32),
    BinaryImm(u8, u8, u16, u32, u32),
}

/// Thread-local pooled maps/stacks for `run_gvn` (eliminates per-function & per-BB `FxMap`/`Vec` allocations).
#[derive(Default)]
struct GvnScratch {
    ssa_vn: FxMap<u32, u32>,
    expr_vn: FxMap<ExprKey, (u32, u32)>,
    vn_const: FxMap<u32, (u8, u64)>,
    ssa_undo: Vec<u32>,
    expr_undo: Vec<ExprKey>,
    bb_vn: FxMap<u32, u32>,
}

thread_local! {
    static GVN_SCRATCH: std::cell::RefCell<GvnScratch> = std::cell::RefCell::new(GvnScratch::default());
}

struct GvnState<'a> {
    ops: &'a mut [Op],
    cfg: &'a Cfg,
    slots: &'a SlotInfo,
    next_vn: u32,
    sc: &'a mut GvnScratch,
    changed: bool,
}

impl<'a> GvnState<'a> {
    fn fresh_vn(&mut self) -> u32 {
        let v = self.next_vn;
        self.next_vn += 1;
        v
    }

    fn walk_dom(&mut self, bb: u32) {
        let ssa_mark = self.sc.ssa_undo.len();
        let expr_mark = self.sc.expr_undo.len();

        let start = self.cfg.blocks[bb as usize].start;
        let end = self.cfg.blocks[bb as usize].end;
        // Intra-BB live value-number map (cleared on entry; never read after children recurse).
        self.sc.bb_vn.clear();

        for i in start..end {
            let op = self.ops[i];
            if op.code == OP_NOP {
                continue;
            }
            if matches!(op.code, OP_CALL | OP_CALLIND | OP_CALLEXT | OP_TLSADDR | OP_INSN | OP_RAW_A64) {
                self.sc.bb_vn.clear();
                continue;
            }

            let get_vn = |s: u32, bb_vn: &FxMap<u32, u32>, ssa_vn: &FxMap<u32, u32>| -> Option<u32> {
                bb_vn.get(&s).copied().or_else(|| ssa_vn.get(&s).copied())
            };
            let get_const = |s: u32,
                             want_ty: u8,
                             bb_vn: &FxMap<u32, u32>,
                             ssa_vn: &FxMap<u32, u32>,
                             vn_const: &FxMap<u32, (u8, u64)>|
             -> Option<u64> {
                let vn = get_vn(s, bb_vn, ssa_vn)?;
                let &(cty, val) = vn_const.get(&vn)?;
                (tsz(cty) == tsz(want_ty)).then_some(val)
            };

            // 1. Constant folding + algebraic identities + pow2 strength reduction on clean scalar ops.
            if let Some(folded) = fold_or_simplify_op(
                &op,
                |s, ty| get_const(s, ty, &self.sc.bb_vn, &self.sc.ssa_vn, &self.sc.vn_const),
                |s| get_vn(s, &self.sc.bb_vn, &self.sc.ssa_vn),
            ) {
                if folded != op {
                    self.ops[i] = folded;
                    self.changed = true;
                }
            }
            let op = self.ops[i];

            // 2. Dominator-tree GVN / CSE for pure scalar defs writing a clean slot.
            if is_pure_scalar_def(&op)
                && matches!(op.ty, TY_I8..=TY_I64 | TY_PTR)
                && self.slots.clean(op.d) == tsz(op.ty) as u8
            {
                let d = op.d;
                let key = match op.code {
                    OP_CONST => Some(ExprKey::Const(op.ty, op.a as u64 | ((op.b as u64) << 32))),
                    OP_GLOBALADDR => Some(ExprKey::GlobalAddr((op.flags & 7) as u8, op.a)),
                    OP_FUNCADDR => Some(ExprKey::FuncAddr(op.a)),
                    OP_COPY => {
                        if let Some(va) = get_vn(op.a, &self.sc.bb_vn, &self.sc.ssa_vn) {
                            self.sc.bb_vn.insert(d, va);
                            if self.slots.is_ssa(d) {
                                if !self.sc.ssa_vn.contains_key(&d) {
                                    self.sc.ssa_vn.insert(d, va);
                                    self.sc.ssa_undo.push(d);
                                }
                            }
                        } else {
                            let vn = self.fresh_vn();
                            self.sc.bb_vn.insert(d, vn);
                        }
                        continue;
                    }
                    OP_NEG | OP_NOT | OP_TRUNC | OP_ZEXT | OP_SEXT => {
                        get_vn(op.a, &self.sc.bb_vn, &self.sc.ssa_vn)
                            .map(|va| ExprKey::Unary(op.code, op.ty, op.flags & 7, va))
                    }
                    OP_BITOP if (op.flags & 7) <= 2 => {
                        get_vn(op.a, &self.sc.bb_vn, &self.sc.ssa_vn)
                            .map(|va| ExprKey::Unary(op.code, op.ty, op.flags & 7, va))
                    }
                    OP_SIMD64 if op.ty == TY_I64 && (op.flags & 7) == 0 => {
                        get_vn(op.a, &self.sc.bb_vn, &self.sc.ssa_vn)
                            .map(|va| ExprKey::Unary(op.code, op.ty, 0, va))
                    }
                    OP_ADDI..=OP_ASHRI | OP_XORI => {
                        get_vn(op.a, &self.sc.bb_vn, &self.sc.ssa_vn)
                            .map(|va| ExprKey::BinaryImm(op.code, op.ty, op.flags & 7, va, op.b))
                    }
                    OP_ICMP_EQ..=OP_ICMP_SLE if (op.flags & 7) == 1 => {
                        get_vn(op.a, &self.sc.bb_vn, &self.sc.ssa_vn)
                            .map(|va| ExprKey::BinaryImm(op.code, op.ty, 1, va, op.b))
                    }
                    OP_ADD | OP_SUB | OP_MUL | OP_AND | OP_OR | OP_XOR | OP_SHL | OP_LSHR | OP_ASHR | OP_PTRIDX
                    | OP_MULHU | OP_MULHS | OP_ICMP_EQ..=OP_ICMP_SLE
                    | OP_BITOP | OP_SIMD64
                        if op.ty != TY_I128 && (op.code != OP_SIMD64 || op.ty == TY_I64) =>
                    {
                        match (
                            get_vn(op.a, &self.sc.bb_vn, &self.sc.ssa_vn),
                            get_vn(op.b, &self.sc.bb_vn, &self.sc.ssa_vn),
                        ) {
                            (Some(mut va), Some(mut vb)) => {
                                if (is_commutative(op.code) || (op.code == OP_SIMD64 && (op.flags & 7) == 1))
                                    && va > vb
                                {
                                    std::mem::swap(&mut va, &mut vb);
                                }
                                Some(ExprKey::Binary(op.code, op.ty, op.flags & 7, va, vb))
                            }
                            _ => None,
                        }
                    }
                    _ => None,
                };

                if let Some(ek) = key {
                    if let Some(&(existing_vn, leader_slot)) = self.sc.expr_vn.get(&ek) {
                        // Only emit `OP_COPY` for non-trivial expressions (constants stay `OP_CONST` unless already a copy).
                        let worth_cse = !matches!(ek, ExprKey::Const(_, v) if v < 65536);
                        let sz = tsz(op.ty);
                        if worth_cse
                            && leader_slot != d
                            && leader_slot.is_multiple_of(sz)
                            && leader_slot + sz <= reach(sz)
                            && self.slots.clean(leader_slot) == sz as u8
                        {
                            self.ops[i] = Op { code: OP_COPY, ty: op.ty, flags: 0, d, a: leader_slot, b: 0 };
                            self.changed = true;
                        }
                        self.sc.bb_vn.insert(d, existing_vn);
                        if self.slots.is_ssa(d) && !self.sc.ssa_vn.contains_key(&d) {
                            self.sc.ssa_vn.insert(d, existing_vn);
                            self.sc.ssa_undo.push(d);
                        }
                        continue;
                    }
                    let vn = self.fresh_vn();
                    if let ExprKey::Const(cty, cval) = ek {
                        self.sc.vn_const.insert(vn, (cty, cval));
                    }
                    self.sc.bb_vn.insert(d, vn);
                    if self.slots.is_ssa(d) {
                        if !self.sc.ssa_vn.contains_key(&d) {
                            self.sc.ssa_vn.insert(d, vn);
                            self.sc.ssa_undo.push(d);
                        }
                        if !self.sc.expr_vn.contains_key(&ek) {
                            self.sc.expr_vn.insert(ek, (vn, d));
                            self.sc.expr_undo.push(ek);
                        }
                    }
                    continue;
                }
            }

            // Default: any write to a slot gets a fresh value number in this BB.
            let (acc, n) = op_accesses(&op);
            for a in &acc[..n] {
                if !a.input {
                    let w = slot_of(&op, a.field);
                    let vn = self.fresh_vn();
                    self.sc.bb_vn.insert(w, vn);
                    if self.slots.is_ssa(w) && !self.sc.ssa_vn.contains_key(&w) {
                        self.sc.ssa_vn.insert(w, vn);
                        self.sc.ssa_undo.push(w);
                    }
                }
            }
        }

        let n_ch = self.cfg.dom_children[bb as usize].len();
        for ci in 0..n_ch {
            let ch = self.cfg.dom_children[bb as usize][ci];
            self.walk_dom(ch);
        }

        while self.sc.expr_undo.len() > expr_mark {
            if let Some(k) = self.sc.expr_undo.pop() {
                self.sc.expr_vn.remove(&k);
            }
        }
        while self.sc.ssa_undo.len() > ssa_mark {
            if let Some(s) = self.sc.ssa_undo.pop() {
                self.sc.ssa_vn.remove(&s);
            }
        }
    }
}

#[inline]
pub(crate) fn is_commutative(code: u8) -> bool {
    matches!(code, OP_ADD | OP_MUL | OP_AND | OP_OR | OP_XOR | OP_ICMP_EQ | OP_ICMP_NE | OP_MULHU | OP_MULHS)
}

#[inline]
fn mask_for(ty: u8) -> u64 {
    let bits = tsz(ty) * 8;
    if bits >= 64 { u64::MAX } else { (1u64 << bits) - 1 }
}

#[inline]
fn sext_val(v: u64, ty: u8) -> i64 {
    let bits = tsz(ty) * 8;
    if bits >= 64 {
        v as i64
    } else {
        let sh = 64 - bits;
        ((v << sh) as i64) >> sh
    }
}

#[inline]
fn mk_const(ty: u8, d: u32, v: u64) -> Op {
    let mv = v & mask_for(ty);
    Op { code: OP_CONST, ty, flags: 0, d, a: mv as u32, b: (mv >> 32) as u32 }
}

#[inline]
fn mk_copy_or_nop(ty: u8, d: u32, a: u32) -> Op {
    if d == a { NOP } else { Op { code: OP_COPY, ty, flags: 0, d, a, b: 0 } }
}

/// Folds constant expressions, algebraic identities, and power-of-2 strength reductions.
fn fold_or_simplify_op(
    op: &Op,
    get_const: impl Fn(u32, u8) -> Option<u64>,
    get_vn: impl Fn(u32) -> Option<u32>,
) -> Option<Op> {
    if !matches!(op.ty, TY_I8..=TY_I64 | TY_PTR) {
        return None;
    }
    let ty = op.ty;
    let m = mask_for(ty);
    let bits = tsz(ty) * 8;
    let sh_mask = bits - 1;
    let sub = op.flags & 7;

    match op.code {
        OP_NEG => {
            let va = get_const(op.a, ty)?;
            Some(mk_const(ty, op.d, 0u64.wrapping_sub(va)))
        }
        OP_NOT => {
            let va = get_const(op.a, ty)?;
            Some(mk_const(ty, op.d, !va))
        }
        OP_BITOP => match (sub, ty) {
            (0, TY_I32) => Some(mk_const(ty, op.d, (get_const(op.a, ty)? as u32).leading_zeros() as u64)),
            (0, TY_I64) => Some(mk_const(ty, op.d, get_const(op.a, ty)?.leading_zeros() as u64)),
            (1, TY_I32) => Some(mk_const(ty, op.d, (get_const(op.a, ty)? as u32).reverse_bits() as u64)),
            (1, TY_I64) => Some(mk_const(ty, op.d, get_const(op.a, ty)?.reverse_bits())),
            (2, TY_I16) => Some(mk_const(ty, op.d, (get_const(op.a, ty)? as u16).swap_bytes() as u64)),
            (2, TY_I32) => Some(mk_const(ty, op.d, (get_const(op.a, ty)? as u32).swap_bytes() as u64)),
            (2, TY_I64) => Some(mk_const(ty, op.d, get_const(op.a, ty)?.swap_bytes())),
            (3, TY_I32 | TY_I64) => {
                let (ca, cb) = (get_const(op.a, ty), get_const(op.b, ty));
                if let (Some(a), Some(b)) = (ca, cb) {
                    let res = if ty == TY_I32 {
                        (a as u32).rotate_right(b as u32) as u64
                    } else {
                        a.rotate_right(b as u32)
                    };
                    return Some(mk_const(ty, op.d, res));
                }
                if cb.is_some_and(|v| (v as u32 & sh_mask) == 0) {
                    return Some(mk_copy_or_nop(ty, op.d, op.a));
                }
                None
            }
            _ => None,
        },
        OP_SIMD64 if ty == TY_I64 => match sub {
            0 => {
                let va = (get_const(op.a, TY_I8)? as u8) as u64;
                Some(mk_const(TY_I64, op.d, va * 0x0101_0101_0101_0101))
            }
            1 | 2 | 3 => {
                let xa = get_const(op.a, TY_I64)?.to_le_bytes();
                let xb = get_const(op.b, TY_I64)?.to_le_bytes();
                let mut out = [0u8; 8];
                for i in 0..8 {
                    let hit = match sub {
                        1 => xa[i] == xb[i],
                        2 => (xa[i] as i8) < (xb[i] as i8),
                        _ => (xa[i] as i8) >= (xb[i] as i8),
                    };
                    out[i] = if hit { 0xFF } else { 0x00 };
                }
                Some(mk_const(TY_I64, op.d, u64::from_le_bytes(out)))
            }
            _ => None,
        },
        OP_TRUNC => {
            let va = get_const(op.a, ty)?;
            Some(mk_const(ty, op.d, va))
        }
        OP_ZEXT => {
            let src_ty = sub as u8;
            let va = get_const(op.a, src_ty)?;
            Some(mk_const(ty, op.d, va & mask_for(src_ty)))
        }
        OP_SEXT => {
            let src_ty = sub as u8;
            let va = get_const(op.a, src_ty)?;
            Some(mk_const(ty, op.d, sext_val(va, src_ty) as u64))
        }
        OP_ADDI => {
            if op.b == 0 {
                return Some(mk_copy_or_nop(ty, op.d, op.a));
            }
            let va = get_const(op.a, ty)?;
            Some(mk_const(ty, op.d, va.wrapping_add(op.b as u64)))
        }
        OP_SUBI => {
            if op.b == 0 {
                return Some(mk_copy_or_nop(ty, op.d, op.a));
            }
            let va = get_const(op.a, ty)?;
            Some(mk_const(ty, op.d, va.wrapping_sub(op.b as u64)))
        }
        OP_ANDI => {
            if op.b == 0 {
                return Some(mk_const(ty, op.d, 0));
            }
            let va = get_const(op.a, ty)?;
            Some(mk_const(ty, op.d, va & op.b as u64))
        }
        OP_ORI => {
            if op.b == 0 {
                return Some(mk_copy_or_nop(ty, op.d, op.a));
            }
            let va = get_const(op.a, ty)?;
            Some(mk_const(ty, op.d, va | op.b as u64))
        }
        OP_XORI => {
            if op.b == 0 {
                return Some(mk_copy_or_nop(ty, op.d, op.a));
            }
            let va = get_const(op.a, ty)?;
            Some(mk_const(ty, op.d, va ^ op.b as u64))
        }
        OP_SHLI => {
            if op.b == 0 {
                return Some(mk_copy_or_nop(ty, op.d, op.a));
            }
            let va = get_const(op.a, ty)?;
            Some(mk_const(ty, op.d, va.wrapping_shl(op.b & sh_mask)))
        }
        OP_LSHRI => {
            if op.b == 0 {
                return Some(mk_copy_or_nop(ty, op.d, op.a));
            }
            let va = get_const(op.a, ty)?;
            Some(mk_const(ty, op.d, (va & m).wrapping_shr(op.b & sh_mask)))
        }
        OP_ASHRI => {
            if op.b == 0 {
                return Some(mk_copy_or_nop(ty, op.d, op.a));
            }
            let va = get_const(op.a, ty)?;
            Some(mk_const(ty, op.d, sext_val(va, ty).wrapping_shr(op.b & sh_mask) as u64))
        }
        OP_ADD if ty != TY_PTR => {
            let (ca, cb) = (get_const(op.a, ty), get_const(op.b, ty));
            if let (Some(a), Some(b)) = (ca, cb) {
                return Some(mk_const(ty, op.d, a.wrapping_add(b)));
            }
            if cb.is_some_and(|v| (v & m) == 0) {
                return Some(mk_copy_or_nop(ty, op.d, op.a));
            }
            if ca.is_some_and(|v| (v & m) == 0) {
                return Some(mk_copy_or_nop(ty, op.d, op.b));
            }
            None
        }
        OP_SUB if ty != TY_PTR => {
            let (ca, cb) = (get_const(op.a, ty), get_const(op.b, ty));
            if let (Some(a), Some(b)) = (ca, cb) {
                return Some(mk_const(ty, op.d, a.wrapping_sub(b)));
            }
            if cb.is_some_and(|v| (v & m) == 0) {
                return Some(mk_copy_or_nop(ty, op.d, op.a));
            }
            if op.a == op.b || (get_vn(op.a).is_some() && get_vn(op.a) == get_vn(op.b)) {
                return Some(mk_const(ty, op.d, 0));
            }
            None
        }
        OP_MUL if ty != TY_PTR => {
            let (ca, cb) = (get_const(op.a, ty), get_const(op.b, ty));
            if let (Some(a), Some(b)) = (ca, cb) {
                return Some(mk_const(ty, op.d, a.wrapping_mul(b)));
            }
            if ca.is_some_and(|v| (v & m) == 0) || cb.is_some_and(|v| (v & m) == 0) {
                return Some(mk_const(ty, op.d, 0));
            }
            if cb.is_some_and(|v| (v & m) == 1) {
                return Some(mk_copy_or_nop(ty, op.d, op.a));
            }
            if ca.is_some_and(|v| (v & m) == 1) {
                return Some(mk_copy_or_nop(ty, op.d, op.b));
            }
            if let Some(v) = cb.map(|x| x & m).filter(|&v| v.is_power_of_two()) {
                return Some(Op { code: OP_SHLI, ty, flags: 0, d: op.d, a: op.a, b: v.trailing_zeros() });
            }
            if let Some(v) = ca.map(|x| x & m).filter(|&v| v.is_power_of_two()) {
                return Some(Op { code: OP_SHLI, ty, flags: 0, d: op.d, a: op.b, b: v.trailing_zeros() });
            }
            None
        }
        OP_AND if ty != TY_PTR => {
            let (ca, cb) = (get_const(op.a, ty), get_const(op.b, ty));
            if let (Some(a), Some(b)) = (ca, cb) {
                return Some(mk_const(ty, op.d, a & b));
            }
            if ca.is_some_and(|v| (v & m) == 0) || cb.is_some_and(|v| (v & m) == 0) {
                return Some(mk_const(ty, op.d, 0));
            }
            if cb.is_some_and(|v| (v & m) == m) {
                return Some(mk_copy_or_nop(ty, op.d, op.a));
            }
            if ca.is_some_and(|v| (v & m) == m) {
                return Some(mk_copy_or_nop(ty, op.d, op.b));
            }
            if op.a == op.b || (get_vn(op.a).is_some() && get_vn(op.a) == get_vn(op.b)) {
                return Some(mk_copy_or_nop(ty, op.d, op.a));
            }
            None
        }
        OP_OR if ty != TY_PTR => {
            let (ca, cb) = (get_const(op.a, ty), get_const(op.b, ty));
            if let (Some(a), Some(b)) = (ca, cb) {
                return Some(mk_const(ty, op.d, a | b));
            }
            if cb.is_some_and(|v| (v & m) == 0) {
                return Some(mk_copy_or_nop(ty, op.d, op.a));
            }
            if ca.is_some_and(|v| (v & m) == 0) {
                return Some(mk_copy_or_nop(ty, op.d, op.b));
            }
            if op.a == op.b || (get_vn(op.a).is_some() && get_vn(op.a) == get_vn(op.b)) {
                return Some(mk_copy_or_nop(ty, op.d, op.a));
            }
            None
        }
        OP_XOR if ty != TY_PTR => {
            let (ca, cb) = (get_const(op.a, ty), get_const(op.b, ty));
            if let (Some(a), Some(b)) = (ca, cb) {
                return Some(mk_const(ty, op.d, a ^ b));
            }
            if cb.is_some_and(|v| (v & m) == 0) {
                return Some(mk_copy_or_nop(ty, op.d, op.a));
            }
            if ca.is_some_and(|v| (v & m) == 0) {
                return Some(mk_copy_or_nop(ty, op.d, op.b));
            }
            if op.a == op.b || (get_vn(op.a).is_some() && get_vn(op.a) == get_vn(op.b)) {
                return Some(mk_const(ty, op.d, 0));
            }
            None
        }
        OP_SHL | OP_LSHR | OP_ASHR if ty != TY_PTR => {
            let (ca, cb) = (get_const(op.a, ty), get_const(op.b, ty));
            if let (Some(a), Some(b)) = (ca, cb) {
                let s = (b as u32) & sh_mask;
                let res = match op.code {
                    OP_SHL => a.wrapping_shl(s),
                    OP_LSHR => (a & m).wrapping_shr(s),
                    _ => sext_val(a, ty).wrapping_shr(s) as u64,
                };
                return Some(mk_const(ty, op.d, res));
            }
            if cb.is_some_and(|v| (v as u32 & sh_mask) == 0) {
                return Some(mk_copy_or_nop(ty, op.d, op.a));
            }
            None
        }
        OP_UDIV if ty != TY_PTR => {
            let (ca, cb) = (get_const(op.a, ty), get_const(op.b, ty));
            if let (Some(a), Some(b)) = (ca, cb)
                && (b & m) != 0
            {
                return Some(mk_const(ty, op.d, (a & m) / (b & m)));
            }
            if let Some(v) = cb.map(|x| x & m).filter(|&v| v > 0 && v.is_power_of_two()) {
                return Some(if v == 1 {
                    mk_copy_or_nop(ty, op.d, op.a)
                } else {
                    Op { code: OP_LSHRI, ty, flags: 0, d: op.d, a: op.a, b: v.trailing_zeros() }
                });
            }
            None
        }
        OP_UREM if ty != TY_PTR => {
            let (ca, cb) = (get_const(op.a, ty), get_const(op.b, ty));
            if let (Some(a), Some(b)) = (ca, cb)
                && (b & m) != 0
            {
                return Some(mk_const(ty, op.d, (a & m) % (b & m)));
            }
            if let Some(v) = cb.map(|x| x & m).filter(|&v| v > 0 && v.is_power_of_two()) {
                if v == 1 {
                    return Some(mk_const(ty, op.d, 0));
                }
                if v - 1 < 65536 {
                    return Some(Op { code: OP_ANDI, ty, flags: 0, d: op.d, a: op.a, b: (v - 1) as u32 });
                }
            }
            None
        }
        OP_SDIV | OP_SREM if ty != TY_PTR => {
            let (ca, cb) = (get_const(op.a, ty), get_const(op.b, ty));
            if let (Some(a), Some(b)) = (ca, cb) {
                let sa = sext_val(a, ty);
                let sb = sext_val(b, ty);
                let min_v = -(1i64 << (bits - 1));
                if sb != 0 && !(sa == min_v && sb == -1) {
                    let res = if op.code == OP_SDIV { sa / sb } else { sa % sb };
                    return Some(mk_const(ty, op.d, res as u64));
                }
            }
            if cb.is_some_and(|v| sext_val(v, ty) == 1) {
                return Some(if op.code == OP_SDIV {
                    mk_copy_or_nop(ty, op.d, op.a)
                } else {
                    mk_const(ty, op.d, 0)
                });
            }
            None
        }
        OP_ICMP_EQ..=OP_ICMP_SLE if sub <= 1 => {
            let kind = op.code - OP_ICMP_EQ;
            let is_imm = sub == 1;
            let ca = get_const(op.a, ty);
            let cb = if is_imm { Some(op.b as u64) } else { get_const(op.b, ty) };
            if let (Some(a), Some(b)) = (ca, cb) {
                let r = eval_const_cmp(kind, ty, a, b, is_imm);
                return Some(Op { code: OP_CONST, ty: TY_I8, flags: 0, d: op.d, a: r as u32, b: 0 });
            }
            if !is_imm && (op.a == op.b || (get_vn(op.a).is_some() && get_vn(op.a) == get_vn(op.b))) {
                let r = matches!(op.code, OP_ICMP_EQ | OP_ICMP_ULE | OP_ICMP_SLE);
                return Some(Op { code: OP_CONST, ty: TY_I8, flags: 0, d: op.d, a: r as u32, b: 0 });
            }
            None
        }
        _ => None,
    }
}

/// Runs dominator-tree GVN/CSE + constant folding + algebraic identities + adjacent-pair `OP_MADD`/`OP_MSUB` fusion.
pub fn run_gvn(ops: &mut [Op], cfg: &Cfg) -> bool {
    let slots = SlotInfo::analyze(ops);
    let mut changed = GVN_SCRATCH.with(|cell| {
        let mut sc = cell.borrow_mut();
        sc.ssa_vn.clear();
        sc.expr_vn.clear();
        sc.vn_const.clear();
        sc.ssa_undo.clear();
        sc.expr_undo.clear();
        sc.bb_vn.clear();
        let mut st = GvnState { ops, cfg, slots: &slots, next_vn: 1, sc: &mut sc, changed: false };
        st.walk_dom(0);
        st.changed
    });
    changed |= fuse_madd_msub(ops, cfg, &slots);
    changed
}

/// Fuses intra-BB integer `t = OP_MUL(ty, lhs, rhs)` + `d = OP_ADD/OP_SUB(ty, acc, t)` into `OP_MADD`/`OP_MSUB`
/// whenever `{lhs, rhs}` are already an adjacent aligned pair `< 4096` and `t` is single-use.
/// (Floating-point `OP_FMUL + OP_FADD/OP_FSUB` is intentionally NOT fused to preserve exact IEEE-754 double rounding.)
fn fuse_madd_msub(ops: &mut [Op], cfg: &Cfg, slots: &SlotInfo) -> bool {
    let mut changed = false;
    for bb in &cfg.blocks {
        for i in bb.start..bb.end.saturating_sub(1) {
            let mul = ops[i];
            if mul.code != OP_MUL || !matches!(mul.ty, TY_I32 | TY_I64) {
                continue;
            }
            let sz = tsz(mul.ty);
            let t = mul.d;
            if slots.clean(t) != sz as u8 || slots.reads[t as usize] != 1 {
                continue;
            }
            // Check whether `(mul.a, mul.b)` or `(mul.b, mul.a)` is an adjacent pair within reach 4096.
            let pair_base = if mul.b == mul.a + sz && mul.a.is_multiple_of(sz) && mul.a + 2 * sz <= 4096 {
                mul.a
            } else if mul.a == mul.b + sz && mul.b.is_multiple_of(sz) && mul.b + 2 * sz <= 4096 {
                mul.b
            } else {
                continue;
            };
            // Find next non-NOP op in the same BB.
            let Some(j) = ((i + 1)..bb.end).find(|&k| ops[k].code != OP_NOP) else {
                continue;
            };
            let next = ops[j];
            if next.ty != mul.ty {
                continue;
            }
            let fused = match next.code {
                OP_ADD if next.a == t && next.b != t => Some((OP_MADD, next.b)),
                OP_ADD if next.b == t && next.a != t => Some((OP_MADD, next.a)),
                OP_SUB if next.b == t && next.a != t => Some((OP_MSUB, next.a)),
                _ => None,
            };
            if let Some((code, acc)) = fused {
                ops[i] = NOP;
                ops[j] = Op { code, ty: mul.ty, flags: 0, d: next.d, a: pair_base, b: acc };
                changed = true;
            }
        }
    }
    changed
}

// ---------------------------------------------------------------------------
// Granlund-Montgomery exact magic-number constant division & modulo
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MagicU32 {
    pub mul: u32,
    pub add: bool,
    pub shift: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MagicU64 {
    pub mul: u64,
    pub add: bool,
    pub shift: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MagicI32 {
    pub mul: i32,
    pub shift: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MagicI64 {
    pub mul: i64,
    pub shift: u32,
}

/// Exact unsigned 32-bit magic multiplier (Hacker's Delight Fig. 10-2) for `d >= 3 && !d.is_power_of_two()`.
pub fn magic_u32(d: u32) -> MagicU32 {
    debug_assert!(d >= 3 && !d.is_power_of_two());
    let mut add = false;
    let two31: u32 = 1u32 << 31;
    let nc = u32::MAX - u32::MAX.wrapping_sub(d).wrapping_add(1) % d;
    let mut p: u32 = 31;
    let mut q1 = two31 / nc;
    let mut r1 = two31 - q1 * nc;
    let mut q2 = (two31 - 1) / d;
    let mut r2 = (two31 - 1) - q2 * d;
    loop {
        p += 1;
        if r1 >= nc - r1 {
            q1 = q1.wrapping_mul(2).wrapping_add(1);
            r1 = r1.wrapping_mul(2).wrapping_sub(nc);
        } else {
            q1 = q1.wrapping_mul(2);
            r1 = r1.wrapping_mul(2);
        }
        if r2 + 1 >= d - r2 {
            if q2 >= two31 - 1 {
                add = true;
            }
            q2 = q2.wrapping_mul(2).wrapping_add(1);
            r2 = r2.wrapping_mul(2).wrapping_add(1).wrapping_sub(d);
        } else {
            if q2 >= two31 {
                add = true;
            }
            q2 = q2.wrapping_mul(2);
            r2 = r2.wrapping_mul(2).wrapping_add(1);
        }
        let delta = d - 1 - r2;
        if !(p < 64 && (q1 < delta || (q1 == delta && r1 == 0))) {
            break;
        }
    }
    MagicU32 { mul: q2.wrapping_add(1), add, shift: p - 32 }
}

/// Exact unsigned 64-bit magic multiplier (Hacker's Delight Fig. 10-2) for `d >= 3 && !d.is_power_of_two()`.
pub fn magic_u64(d: u64) -> MagicU64 {
    debug_assert!(d >= 3 && !d.is_power_of_two());
    let mut add = false;
    let two63: u64 = 1u64 << 63;
    let nc = u64::MAX - u64::MAX.wrapping_sub(d).wrapping_add(1) % d;
    let mut p: u32 = 63;
    let mut q1 = two63 / nc;
    let mut r1 = two63 - q1 * nc;
    let mut q2 = (two63 - 1) / d;
    let mut r2 = (two63 - 1) - q2 * d;
    loop {
        p += 1;
        if r1 >= nc - r1 {
            q1 = q1.wrapping_mul(2).wrapping_add(1);
            r1 = r1.wrapping_mul(2).wrapping_sub(nc);
        } else {
            q1 = q1.wrapping_mul(2);
            r1 = r1.wrapping_mul(2);
        }
        if r2 + 1 >= d - r2 {
            if q2 >= two63 - 1 {
                add = true;
            }
            q2 = q2.wrapping_mul(2).wrapping_add(1);
            r2 = r2.wrapping_mul(2).wrapping_add(1).wrapping_sub(d);
        } else {
            if q2 >= two63 {
                add = true;
            }
            q2 = q2.wrapping_mul(2);
            r2 = r2.wrapping_mul(2).wrapping_add(1);
        }
        let delta = d - 1 - r2;
        if !(p < 128 && (q1 < delta || (q1 == delta && r1 == 0))) {
            break;
        }
    }
    MagicU64 { mul: q2.wrapping_add(1), add, shift: p - 64 }
}

/// Exact signed 32-bit magic multiplier (Hacker's Delight Fig. 10-1) for `d >= 3` (`!d.is_power_of_two()`).
pub fn magic_i32(d: i32) -> MagicI32 {
    debug_assert!(d >= 3);
    let ad = d as u32;
    let two31: u32 = 1u32 << 31;
    let t = two31;
    let anc = t - 1 - t % ad;
    let mut p: u32 = 31;
    let mut q1 = two31 / anc;
    let mut r1 = two31 - q1 * anc;
    let mut q2 = two31 / ad;
    let mut r2 = two31 - q2 * ad;
    loop {
        p += 1;
        q1 = q1.wrapping_mul(2);
        r1 = r1.wrapping_mul(2);
        if r1 >= anc {
            q1 = q1.wrapping_add(1);
            r1 = r1.wrapping_sub(anc);
        }
        q2 = q2.wrapping_mul(2);
        r2 = r2.wrapping_mul(2);
        if r2 >= ad {
            q2 = q2.wrapping_add(1);
            r2 = r2.wrapping_sub(ad);
        }
        let delta = ad - r2;
        if !(q1 < delta || (q1 == delta && r1 == 0)) {
            break;
        }
    }
    MagicI32 { mul: q2.wrapping_add(1) as i32, shift: p - 32 }
}

/// Exact signed 64-bit magic multiplier (Hacker's Delight Fig. 10-1) for `d >= 3` (`!d.is_power_of_two()`).
pub fn magic_i64(d: i64) -> MagicI64 {
    debug_assert!(d >= 3);
    let ad = d as u64;
    let two63: u64 = 1u64 << 63;
    let t = two63;
    let anc = t - 1 - t % ad;
    let mut p: u32 = 63;
    let mut q1 = two63 / anc;
    let mut r1 = two63 - q1 * anc;
    let mut q2 = two63 / ad;
    let mut r2 = two63 - q2 * ad;
    loop {
        p += 1;
        q1 = q1.wrapping_mul(2);
        r1 = r1.wrapping_mul(2);
        if r1 >= anc {
            q1 = q1.wrapping_add(1);
            r1 = r1.wrapping_sub(anc);
        }
        q2 = q2.wrapping_mul(2);
        r2 = r2.wrapping_mul(2);
        if r2 >= ad {
            q2 = q2.wrapping_add(1);
            r2 = r2.wrapping_sub(ad);
        }
        let delta = ad - r2;
        if !(q1 < delta || (q1 == delta && r1 == 0)) {
            break;
        }
    }
    MagicI64 { mul: q2.wrapping_add(1) as i64, shift: p - 64 }
}

/// Evaluates `x / d` using `MagicU32` (used for unit-test mathematical proof).
#[cfg(test)]
pub(crate) fn eval_magic_u32(x: u32, m: MagicU32) -> u32 {
    let hi = ((x as u64).wrapping_mul(m.mul as u64) >> 32) as u32;
    if m.add {
        (((x.wrapping_sub(hi)) >> 1).wrapping_add(hi)) >> (m.shift - 1)
    } else {
        hi >> m.shift
    }
}

/// Evaluates `x / d` using `MagicU64` (used for unit-test mathematical proof).
#[cfg(test)]
pub(crate) fn eval_magic_u64(x: u64, m: MagicU64) -> u64 {
    let hi = ((x as u128).wrapping_mul(m.mul as u128) >> 64) as u64;
    if m.add {
        (((x.wrapping_sub(hi)) >> 1).wrapping_add(hi)) >> (m.shift - 1)
    } else {
        hi >> m.shift
    }
}

/// Evaluates `x / d` using `MagicI32` for positive `d >= 3`.
#[cfg(test)]
pub(crate) fn eval_magic_i32(x: i32, m: MagicI32) -> i32 {
    let mut q = ((x as i64).wrapping_mul(m.mul as i64) >> 32) as i32;
    if m.mul < 0 {
        q = q.wrapping_add(x);
    }
    if m.shift > 0 {
        q >>= m.shift;
    }
    q.wrapping_add(((q as u32) >> 31) as i32)
}

/// Evaluates `x / d` using `MagicI64` for positive `d >= 3`.
#[cfg(test)]
pub(crate) fn eval_magic_i64(x: i64, m: MagicI64) -> i64 {
    let mut q = ((x as i128).wrapping_mul(m.mul as i128) >> 64) as i64;
    if m.mul < 0 {
        q = q.wrapping_add(x);
    }
    if m.shift > 0 {
        q >>= m.shift;
    }
    q.wrapping_add(((q as u64) >> 63) as i64)
}

/// Rewrites constant-divisor `OP_UDIV`/`OP_SDIV`/`OP_UREM`/`OP_SREM` (`TY_I32 | TY_I64`) into branchless
/// Granlund-Montgomery `OP_MULHU`/`OP_MULHS` sequences. Returns `Some((new_ops, new_block_ops))` if any rewrote.
pub fn magic_div_rewrite(
    ops: &[Op],
    fn_block_ops: &[u32],
    fn_start: usize,
) -> Option<(Vec<Op>, Vec<u32>)> {
    let len = ops.len();
    if len < 3
        || ops[0].code != OP_PROLOGUE
        || ops[0].ty != TY_I64
        || (ops[0].flags & 7) != 0
        || (ops[0].d & crate::peephole::COMPACT_FAR_BIT) != 0
        || ops[0].a >= 3840
    {
        return None;
    }
    // Quick scan: skip entirely if no `UDIV/SDIV/UREM/SREM` on `I32|I64` exists.
    if !ops[1..len].iter().any(|o| {
        matches!(o.code, OP_UDIV | OP_SDIV | OP_UREM | OP_SREM) && matches!(o.ty, TY_I32 | TY_I64)
    }) {
        return None;
    }

    let mut is_head = vec![false; len];
    is_head[1] = true;
    for &raw in fn_block_ops {
        let r = raw as usize;
        if r > fn_start && r < fn_start + len {
            is_head[r - fn_start] = true;
        }
    }
    for i in 1..len - 1 {
        if crate::peephole::classify::ends_bb(ops[i].code) {
            is_head[i + 1] = true;
        }
    }

    let mut frame_top = ops[0].a;
    let alloc_slot = |frame_top: &mut u32, sz: u32| -> Option<u32> {
        let s = (*frame_top).next_multiple_of(sz);
        if s + sz > 3968 {
            return None;
        }
        *frame_top = s + sz;
        Some(s)
    };

    let mut out = Vec::with_capacity(len + 16);
    out.push(ops[0]);
    let mut remap = vec![0u32; len + 1];
    let mut consts: Vec<(u32, u8, u64)> = Vec::new();
    let mut rewrote = false;

    for i in 1..len {
        if is_head[i] {
            consts.clear();
        }
        remap[i] = out.len() as u32;
        let op = ops[i];
        if op.code == OP_NOP {
            continue;
        }

        let out_mark = out.len();
        let frame_mark = frame_top;
        let mut handled = false;
        if matches!(op.code, OP_UDIV | OP_SDIV | OP_UREM | OP_SREM) && matches!(op.ty, TY_I32 | TY_I64) {
            let sz = tsz(op.ty);
            if let Some(&(_, _, raw_d)) = consts.iter().find(|&&(s, ssz, _)| s == op.b && ssz == sz as u8) {
                let is_rem = matches!(op.code, OP_UREM | OP_SREM);
                let is_signed = matches!(op.code, OP_SDIV | OP_SREM);
                let d64 = if op.ty == TY_I32 { raw_d & 0xFFFF_FFFF } else { raw_d };
                let eligible = if is_signed {
                    let sd = if op.ty == TY_I32 { (d64 as u32 as i32) as i64 } else { d64 as i64 };
                    sd >= 3 && !(sd as u64).is_power_of_two()
                } else {
                    d64 >= 3 && !d64.is_power_of_two()
                };
                if eligible
                    && let Some(t_m) = alloc_slot(&mut frame_top, sz)
                    && let Some(t_hi) = alloc_slot(&mut frame_top, sz)
                    && let Some(t_q) = alloc_slot(&mut frame_top, sz)
                {
                    let dst_q = if is_rem { t_q } else { op.d };
                    // Protect `x` if `op.d == op.a` and we need `op.a` later (`add` fixup, signed, or rem).
                    let x_slot = if op.d == op.a && (is_rem || is_signed) {
                        if let Some(tx) = alloc_slot(&mut frame_top, sz) {
                            out.push(Op { code: OP_COPY, ty: op.ty, flags: 0, d: tx, a: op.a, b: 0 });
                            tx
                        } else {
                            u32::MAX
                        }
                    } else {
                        op.a
                    };
                    if x_slot != u32::MAX {
                        if !is_signed {
                            let (mul, add, shift) = if op.ty == TY_I32 {
                                let mg = magic_u32(d64 as u32);
                                (mg.mul as u64, mg.add, mg.shift)
                            } else {
                                let mg = magic_u64(d64);
                                (mg.mul, mg.add, mg.shift)
                            };
                            let x_safe = if add && dst_q == x_slot {
                                if let Some(tx) = alloc_slot(&mut frame_top, sz) {
                                    out.push(Op { code: OP_COPY, ty: op.ty, flags: 0, d: tx, a: x_slot, b: 0 });
                                    tx
                                } else {
                                    u32::MAX
                                }
                            } else {
                                x_slot
                            };
                            if x_safe != u32::MAX {
                                out.push(mk_const(op.ty, t_m, mul));
                                out.push(Op { code: OP_MULHU, ty: op.ty, flags: 0, d: t_hi, a: x_safe, b: t_m });
                                if add {
                                    if let Some(t1) = alloc_slot(&mut frame_top, sz) {
                                        out.push(Op { code: OP_SUB, ty: op.ty, flags: 0, d: t1, a: x_safe, b: t_hi });
                                        out.push(Op { code: OP_LSHRI, ty: op.ty, flags: 0, d: t1, a: t1, b: 1 });
                                        out.push(Op { code: OP_ADD, ty: op.ty, flags: 0, d: t1, a: t_hi, b: t1 });
                                        if shift > 1 {
                                            out.push(Op { code: OP_LSHRI, ty: op.ty, flags: 0, d: dst_q, a: t1, b: shift - 1 });
                                        } else {
                                            out.push(Op { code: OP_COPY, ty: op.ty, flags: 0, d: dst_q, a: t1, b: 0 });
                                        }
                                        handled = true;
                                    }
                                } else {
                                    if shift > 0 {
                                        out.push(Op { code: OP_LSHRI, ty: op.ty, flags: 0, d: dst_q, a: t_hi, b: shift });
                                    } else {
                                        out.push(Op { code: OP_COPY, ty: op.ty, flags: 0, d: dst_q, a: t_hi, b: 0 });
                                    }
                                    handled = true;
                                }
                                if handled && is_rem {
                                    if let Some(t_prod) = alloc_slot(&mut frame_top, sz) {
                                        out.push(Op { code: OP_MUL, ty: op.ty, flags: 0, d: t_prod, a: dst_q, b: op.b });
                                        out.push(Op { code: OP_SUB, ty: op.ty, flags: 0, d: op.d, a: x_safe, b: t_prod });
                                    } else {
                                        handled = false;
                                    }
                                }
                            }
                        } else {
                            let (mul_s, shift, wbits) = if op.ty == TY_I32 {
                                let mg = magic_i32(d64 as u32 as i32);
                                (mg.mul as i64, mg.shift, 32u32)
                            } else {
                                let mg = magic_i64(d64 as i64);
                                (mg.mul, mg.shift, 64u32)
                            };
                            if let Some(t_sign) = alloc_slot(&mut frame_top, sz) {
                                out.push(mk_const(op.ty, t_m, mul_s as u64));
                                out.push(Op { code: OP_MULHS, ty: op.ty, flags: 0, d: t_hi, a: x_slot, b: t_m });
                                if mul_s < 0 {
                                    out.push(Op { code: OP_ADD, ty: op.ty, flags: 0, d: t_hi, a: t_hi, b: x_slot });
                                }
                                if shift > 0 {
                                    out.push(Op { code: OP_ASHRI, ty: op.ty, flags: 0, d: t_hi, a: t_hi, b: shift });
                                }
                                out.push(Op { code: OP_LSHRI, ty: op.ty, flags: 0, d: t_sign, a: t_hi, b: wbits - 1 });
                                out.push(Op { code: OP_ADD, ty: op.ty, flags: 0, d: dst_q, a: t_hi, b: t_sign });
                                if is_rem {
                                    if let Some(t_prod) = alloc_slot(&mut frame_top, sz) {
                                        out.push(Op { code: OP_MUL, ty: op.ty, flags: 0, d: t_prod, a: dst_q, b: op.b });
                                        out.push(Op { code: OP_SUB, ty: op.ty, flags: 0, d: op.d, a: x_slot, b: t_prod });
                                        handled = true;
                                    }
                                } else {
                                    handled = true;
                                }
                            }
                        }
                    }
                }
            }
        }

        if handled {
            rewrote = true;
            // Invalidate `op.d` in `consts`.
            let d_end = op.d.saturating_add(tsz(op.ty));
            consts.retain(|&(s, ssz, _)| s.saturating_add(ssz as u32) <= op.d || s >= d_end);
        } else {
            out.truncate(out_mark);
            frame_top = frame_mark;
            out.push(op);
            let (acc, n) = op_accesses(&op);
            for a in &acc[..n] {
                if !a.input {
                    let w = slot_of(&op, a.field);
                    let w_end = w.saturating_add(a.size as u32);
                    consts.retain(|&(s, ssz, _)| s.saturating_add(ssz as u32) <= w || s >= w_end);
                }
            }
            if matches!(
                op.code,
                OP_FRAMEADDR
                    | OP_COPYN
                    | OP_MEMCPY
                    | OP_CALL
                    | OP_CALLIND
                    | OP_CALLEXT
                    | OP_STORE
                    | OP_STORE_IDX
                    | OP_ATOMIC_STORE
                    | OP_ATOMIC_XCHG
                    | OP_ATOMIC_CAS
                    | OP_FETCH_ADD..=OP_FETCH_NAND
                    | OP_VST
                    | OP_ZST
                    | OP_INSN
                    | OP_RAW_A64
            ) {
                consts.clear();
            } else if op.code == OP_CONST && matches!(op.ty, TY_I32 | TY_I64) {
                consts.push((op.d, tsz(op.ty) as u8, op.a as u64 | ((op.b as u64) << 32)));
            }
        }
    }
    if !rewrote {
        return None;
    }
    remap[len] = out.len() as u32;
    out[0].a = frame_top.next_multiple_of(16);
    let mut new_bops = fn_block_ops.to_vec();
    for b in &mut new_bops {
        let raw = *b as usize;
        if raw >= fn_start && raw <= fn_start + len {
            *b = (fn_start + remap[raw - fn_start] as usize) as u32;
        }
    }
    Some((out, new_bops))
}

/// Branchless if-conversion of simple diamond CFG patterns (`if cond { dst = vt } else { dst = vf }`) into `OP_SELECT`!
///
/// Emits:
/// - `OP_SELECT sub = 1` (`d = cond != 0 ? slot(b) : 0`) when the false arm assigns `0` and the true arm assigns a slot!
/// - `OP_SELECT sub = 0` (`d = cond != 0 ? pair[0] : pair[1]`) when both arms assign arbitrary slots/constants!
pub fn if_convert_diamonds(
    ops: &mut [Op],
    cfg: &Cfg,
    fn_blocks: &[u32],
    fn_block_ops: &[u32],
    fn_start: usize,
) -> bool {
    if ops[0].code != OP_PROLOGUE
        || ops[0].ty != TY_I64
        || (ops[0].flags & 7) != 0
        || (ops[0].d & crate::peephole::COMPACT_FAR_BIT) != 0
        || ops[0].a >= 3900
    {
        return false;
    }
    let ops_len = ops.len();
    let resolve_bid = |bid: u32| -> Option<usize> {
        let idx = fn_blocks.binary_search(&bid).ok()?;
        let raw = *fn_block_ops.get(idx)? as usize;
        if raw <= fn_start || raw >= fn_start + ops_len {
            return None;
        }
        let bb = cfg.op_bb[raw - fn_start];
        (bb != u32::MAX).then_some(bb as usize)
    };
    let mut frame_top = ops[0].a;
    let mut changed = false;

    for h in 0..cfg.blocks.len() {
        if cfg.rpo_num[h] == u32::MAX {
            continue;
        }
        let hbb = &cfg.blocks[h];
        let br = ops[hbb.end - 1];
        if !matches!(br.code, OP_JMPZ | OP_JMPNZ) || br.ty != TY_I8 {
            continue;
        }
        let Some(target_bid) = branch_target(&br) else { continue };
        let Some(target_bb) = resolve_bid(target_bid) else { continue };
        let fall_bb = h + 1;
        if fall_bb >= cfg.blocks.len() || target_bb == fall_bb {
            continue;
        }
        // Both diamond arms must have `h` as their sole predecessor and not be landing pads.
        if cfg.blocks[fall_bb].preds != [h as u32]
            || cfg.blocks[target_bb].preds != [h as u32]
            || cfg.blocks[fall_bb].is_lpad
            || cfg.blocks[target_bb].is_lpad
        {
            continue;
        }
        // Extract single pure assignment + target merge block from each arm.
        let extract_arm = |bi: usize| -> Option<(Op, usize)> {
            let bb = &cfg.blocks[bi];
            let mut assign: Option<Op> = None;
            let mut merge_bb = if bi + 1 < cfg.blocks.len() { Some(bi + 1) } else { None };
            for &op in &ops[bb.start..bb.end] {
                if op.code == OP_NOP {
                    continue;
                }
                if op.code == OP_BR {
                    merge_bb = resolve_bid(op.a);
                    continue;
                }
                if assign.is_some() || !matches!(op.code, OP_COPY | OP_CONST) {
                    return None;
                }
                assign = Some(op);
            }
            Some((assign?, merge_bb?))
        };
        let Some((fall_op, fall_merge)) = extract_arm(fall_bb) else { continue };
        let Some((targ_op, targ_merge)) = extract_arm(target_bb) else { continue };
        if fall_merge != targ_merge
            || fall_op.d != targ_op.d
            || fall_op.ty != targ_op.ty
            || !matches!(fall_op.ty, TY_I8 | TY_I16 | TY_I32 | TY_I64 | TY_PTR)
        {
            continue;
        }
        // Order `(true_op, false_op)` relative to `br.a != 0`:
        // `OP_JMPZ(cond, target)` => fallthrough is TRUE (`cond != 0`), target is FALSE (`cond == 0`).
        // `OP_JMPNZ(cond, target)` => target is TRUE (`cond != 0`), fallthrough is FALSE (`cond == 0`).
        let (true_op, false_op) = if br.code == OP_JMPZ { (fall_op, targ_op) } else { (targ_op, fall_op) };
        let cond = br.a;
        let dst = true_op.d;
        let ty = true_op.ty;
        let sz = tsz(ty);

        // Fast 1-op path: `OP_SELECT sub = 1` (`d = cond != 0 ? slot(b) : 0`)!
        if true_op.code == OP_COPY && false_op.code == OP_CONST && false_op.a == 0 && false_op.b == 0 {
            let merge_bid = fn_blocks
                .iter()
                .zip(fn_block_ops.iter())
                .find(|&(_, &raw)| (raw as usize) == fn_start + cfg.blocks[fall_merge].start)
                .map(|(&bid, _)| bid);
            if let Some(mbid) = merge_bid {
                // Place `OP_SELECT` in `fall_bb` and fall through / jump directly to `merge_bb`, NOPing `br` and arms!
                let fstart = cfg.blocks[fall_bb].start;
                let fend = cfg.blocks[fall_bb].end;
                let tstart = cfg.blocks[target_bb].start;
                let tend = cfg.blocks[target_bb].end;
                // Need at least 1 op in `fall_bb` (and 2 if `fall_merge != fall_bb + 1`).
                let need_br = fall_merge != fall_bb + 1;
                if fend - fstart >= 1 + usize::from(need_br) {
                    ops[hbb.end - 1] = NOP;
                    ops[fstart..fend].fill(NOP);
                    ops[tstart..tend].fill(NOP);
                    ops[fstart] = Op { code: OP_SELECT, ty, flags: 1, d: dst, a: cond, b: true_op.a };
                    if need_br {
                        ops[fend - 1] = Op { code: OP_BR, ty: TY_I8, flags: 0, d: 0, a: mbid, b: 0 };
                    }
                    changed = true;
                }
            }
            continue;
        }

        // General path: `OP_SELECT sub = 0` (`d = cond != 0 ? pair[0] : pair[1]`) when both arms fit in `fall_bb` + `target_bb`!
        let pair = frame_top.next_multiple_of(sz);
        if pair + 2 * sz <= 4096 && fall_bb + 1 == target_bb && cfg.blocks[target_bb].end - cfg.blocks[fall_bb].start >= 4 {
            let merge_bid = fn_blocks
                .iter()
                .zip(fn_block_ops.iter())
                .find(|&(_, &raw)| (raw as usize) == fn_start + cfg.blocks[fall_merge].start)
                .map(|(&bid, _)| bid);
            let Some(mbid) = merge_bid else { continue };
            let fstart = cfg.blocks[fall_bb].start;
            let tend = cfg.blocks[target_bb].end;
            let need_br = fall_merge != target_bb + 1;
            if tend - fstart < 3 + usize::from(need_br) {
                continue;
            }
            frame_top = pair + 2 * sz;
            ops[hbb.end - 1] = NOP;
            ops[fstart..tend].fill(NOP);
            let mut w_true = true_op;
            w_true.d = pair;
            let mut w_false = false_op;
            w_false.d = pair + sz;
            ops[fstart] = w_true;
            ops[fstart + 1] = w_false;
            ops[fstart + 2] = Op { code: OP_SELECT, ty, flags: 0, d: dst, a: cond, b: pair };
            if need_br {
                ops[tend - 1] = Op { code: OP_BR, ty: TY_I8, flags: 0, d: 0, a: mbid, b: 0 };
            }
            changed = true;
        }
    }

    if changed {
        ops[0].a = frame_top.next_multiple_of(16);
    }
    changed
}
