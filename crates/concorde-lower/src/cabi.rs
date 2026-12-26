//! Aggregates in C calls (`extern "C"` fns of other libraries: `Fx::extern_call`), as Apple's arm64 C convention
//! (AAPCS64) passes them: a homogeneous floating-point aggregate (one to four `f32`s or `f64`s, nesting flattened) in
//! that many SIMD&FP registers, any other aggregate of at most 16 bytes as one or two 64-bit words of its memory image
//! in general registers, a larger one by pointer to a caller-made copy; results the same way back (`v0..v3`, `x0:x1`),
//! a larger one in memory the caller gives in `x8`. Zero-sized aggregates are not passed (Apple's C).

use crate::R;
use crate::expr::V;
use crate::fx::{Base, Fx, Pl};
use crate::place::tsize;
use concorde_codegen::ir::Slot;
use concorde_codegen::opcodes::*;
use concorde_layout::data::FieldsShape;
use concorde_layout::tycx::Kind;
use concorde_ty::consts::tk;

/// How a C call passes an aggregate on ARM64 (AAPCS64 / Darwin ARM64).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CClass {
    Ignore,
    /// One or two words in general registers.
    Words(u32),
    /// `n` floats of IR type `ty` in SIMD&FP registers.
    Hfa(u8, u32),
    Indirect,
}

/// System V AMD64 eightbyte class (`INTEGER` in GPR vs `SSE` in XMM).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SysVEb {
    /// General-purpose register (`rdi..r9` / `rax, rdx`).
    Int,
    /// SSE register (`xmm0..xmm7` / `xmm0, xmm1`); `TY_F32` if single 4-byte float, else `TY_F64` (full 64 bits).
    Sse(u8),
}

/// How a System V AMD64 C call passes/returns an aggregate (`x86_64-apple-darwin` & `x86_64-unknown-linux-*`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SysVClass {
    Ignore,
    /// Passed on the stack (or returned via hidden `sret` pointer in `rdi`, returned in `rax`).
    Memory,
    /// Passed/returned in 1 or 2 eightbytes (`n` in `1..=2`).
    Regs([SysVEb; 2], u8),
}

impl Fx<'_, '_, '_> {
    /// The class of a value of type `t` (not a scalar) in a C call.
    pub fn c_class(&mut self, t: u32) -> R<CClass> {
        let tl = self.tl(t)?;
        if tl.size == 0 {
            return Ok(CClass::Ignore);
        }
        let mut leaves = vec![];
        if tl.size <= 32 && self.float_leaves(t, 0, &mut leaves, 0)? {
            let ty = leaves[0].1;
            let w = if ty == TY_F32 { 4 } else { 8 };
            let n = leaves.len() as u32;
            let packed = leaves.iter().enumerate().all(|(i, &(o, lt))| lt == ty && o == i as u32 * w);
            if (1..=4).contains(&n) && packed && tl.size == n * w {
                return Ok(CClass::Hfa(ty, n));
            }
        }
        Ok(match tl.size {
            1..=8 => CClass::Words(1),
            9..=16 => CClass::Words(2),
            _ => CClass::Indirect,
        })
    }

    /// Appends the `(offset, IR type)` of the scalar leaves of `t` (at `base`) when every leaf is an `f32` or `f64`
    /// (structs, tuples and arrays flattened); `false` when one is not.
    fn float_leaves(&mut self, t: u32, base: u32, out: &mut Vec<(u32, u8)>, depth: u32) -> R<bool> {
        if depth > 8 || out.len() > 4 {
            return Ok(false);
        }
        let tl = self.tl(t)?;
        if let Some(sc) = tl.sc {
            if (sc == TY_F32 || sc == TY_F64) && matches!(self.cx.kind_of(t), Kind::Float(_)) {
                out.push((base, sc));
                return Ok(true);
            }
            // A struct of one float field is a scalar layout too.
            if !matches!(self.cx.kind_of(t), Kind::Adt(_) | Kind::Tuple(_)) {
                return Ok(false);
            }
        }
        match self.cx.kind_of(t) {
            Kind::Array(e, Some(n)) => {
                let etl = self.tl(e)?;
                for i in 0..n.min(5) as u32 {
                    if !self.float_leaves(e, base + i * etl.size, out, depth + 1)? {
                        return Ok(false);
                    }
                }
                Ok(n <= 4)
            }
            Kind::Adt(a) if a.variants.len() == 1 && !self.c_union(t) => {
                let fts = self.field_tys(t, 0)?;
                self.tuple_or_struct_leaves(&tl, fts, base, out, depth)
            }
            Kind::Tuple(fts) => self.tuple_or_struct_leaves(&tl, fts, base, out, depth),
            _ => Ok(false),
        }
    }

    fn tuple_or_struct_leaves(
        &mut self,
        tl: &crate::ty::TL,
        fts: Vec<u32>,
        base: u32,
        out: &mut Vec<(u32, u8)>,
        depth: u32,
    ) -> R<bool> {
        for (i, f) in fts.into_iter().enumerate() {
            let off = self.field_off(tl, 0, i)?;
            if !self.float_leaves(f, base + off, out, depth + 1)? {
                return Ok(false);
            }
        }
        Ok(!out.is_empty())
    }

    fn c_union(&mut self, t: u32) -> bool {
        self.tl(t).is_ok_and(|tl| matches!(tl.l.fields, FieldsShape::Union(_)))
    }

    pub fn c_copy(&mut self, v: V, t: u32) -> R<Slot> {
        let tl = self.tl(t)?;
        let sz = tl.size.max(16).next_multiple_of(8);
        let p = self.obj(sz, tl.align.max(8));
        self.zero(p, sz);
        self.store_v(p, v, &tl);
        Ok(self.addr_deferred(p, crate::coro_live::EV_USE))
    }

    /// The value of type `t` in memory at `p` (a C result), loaded.
    pub fn c_result(&mut self, p: Pl, t: u32) -> R<V> {
        let tl = self.tl(t)?;
        Ok(self.load_v(p, &tl))
    }

    /// System V AMD64 eightbyte classification of aggregate type `t`.
    pub fn sysv_class(&mut self, t: u32) -> R<SysVClass> {
        let tl = self.tl(t)?;
        if tl.size == 0 {
            return Ok(SysVClass::Ignore);
        }
        if tl.size > 16 {
            return Ok(SysVClass::Memory);
        }
        // `0` = NO_CLASS, `1` = SSE(f32-only), `2` = SSE(f64/pair), `3` = INTEGER, `4` = MEMORY.
        let mut cls = [0u8; 2];
        if !self.sysv_leaves(t, 0, &mut cls, 0)? || cls[0] == 4 || cls[1] == 4 {
            return Ok(SysVClass::Memory);
        }
        let n = if tl.size <= 8 { 1 } else { 2 };
        let mut out = [SysVEb::Int; 2];
        for i in 0..n as usize {
            out[i] = match cls[i] {
                1 => SysVEb::Sse(TY_F32),
                2 => SysVEb::Sse(TY_F64),
                _ => SysVEb::Int,
            };
        }
        Ok(SysVClass::Regs(out, n))
    }

    fn sysv_leaves(&mut self, t: u32, base: u32, cls: &mut [u8; 2], depth: u32) -> R<bool> {
        if depth > 12 {
            return Ok(false);
        }
        let tl = self.tl(t)?;
        if tl.size == 0 {
            return Ok(true);
        }
        let merge = |slot: &mut u8, add: u8| {
            *slot = match (*slot, add) {
                (0, x) => x,
                (x, 0) => x,
                (4, _) | (_, 4) => 4,
                (3, _) | (_, 3) => 3,
                // Two `f32` leaves in the same eightbyte travel as 64-bit `movsd` (`TY_F64`).
                (1, 1) => 2,
                (a, b) => a.max(b),
            };
        };
        if let Some(sc) = tl.sc
            && !matches!(self.cx.kind_of(t), Kind::Adt(_) | Kind::Tuple(_) | Kind::Array(..))
        {
            let align = tl.align.max(1);
            if base % align != 0 {
                return Ok(false);
            }
            let eb0 = (base / 8) as usize;
            let eb1 = ((base + tl.size - 1) / 8) as usize;
            if eb1 >= 2 {
                return Ok(false);
            }
            let c = match sc {
                TY_F32 => 1,
                TY_F64 => 2,
                _ => 3,
            };
            for slot in &mut cls[eb0..=eb1] {
                merge(slot, c);
            }
            return Ok(true);
        }
        match self.cx.kind_of(t) {
            Kind::Array(e, Some(n)) => {
                let etl = self.tl(e)?;
                for i in 0..n as u32 {
                    if !self.sysv_leaves(e, base + i * etl.size, cls, depth + 1)? {
                        return Ok(false);
                    }
                }
                Ok(true)
            }
            Kind::Adt(a) if a.variants.len() == 1 => {
                let fts = self.field_tys(t, 0)?;
                for (i, f) in fts.into_iter().enumerate() {
                    let off = self.field_off(&tl, 0, i)?;
                    if !self.sysv_leaves(f, base + off, cls, depth + 1)? {
                        return Ok(false);
                    }
                }
                Ok(true)
            }
            Kind::Tuple(fts) => {
                for (i, f) in fts.into_iter().enumerate() {
                    let off = self.field_off(&tl, 0, i)?;
                    if !self.sysv_leaves(f, base + off, cls, depth + 1)? {
                        return Ok(false);
                    }
                }
                Ok(true)
            }
            _ => {
                // Multi-variant enums or opaque aggregates: classify their occupied eightbytes as INTEGER.
                let eb0 = (base / 8) as usize;
                let eb1 = ((base + tl.size - 1) / 8) as usize;
                if eb1 >= 2 {
                    return Ok(false);
                }
                for slot in &mut cls[eb0..=eb1] {
                    merge(slot, 3);
                }
                Ok(true)
            }
        }
    }

    /// Whether a narrow scalar-layout type `t` is a non-transparent struct/union/tuple (passed in an 8-byte stack
    /// slot rather than packed on Darwin ARM64).
    pub(crate) fn is_darwin_c_composite(&mut self, t: u32) -> bool {
        matches!(
            self.cx.kind_of(t),
            Kind::Adt(a) if !a.repr.transparent && a.kind != concorde_layout::AdtKind::Enum
        ) || matches!(self.cx.kind_of(t), Kind::Tuple(_))
    }

    /// Receives incoming parameters of a Rust-defined `extern "C"` / `"C-unwind"` / `"system"` function using the
    /// real platform C ABI (AAPCS64 / Darwin ARM64 on AArch64, System V AMD64 on x86_64).
    pub fn incoming_c(&mut self, tys: &[u32], ret: u32) -> R<Vec<Pl>> {
        if self.cx.target.arch == concorde_load::Arch::X86_64 {
            return self.incoming_c_sysv(tys, ret);
        }
        let is_darwin = self.cx.target.is_darwin();
        let stk_packed = u16::from(is_darwin);
        let align_stk = |stk: u32, align: u32| (stk + align - 1) & !(align - 1);

        let rtl = self.tl(ret)?;
        let need_sret =
            rtl.sc.is_none() && self.cx.tkind(ret) != tk::NEVER && self.c_class(ret)? == CClass::Indirect;
        let sret_slot = need_sret.then(|| {
            let s = self.tmp(TY_PTR);
            self.sret = Some(s);
            s
        });

        let mut reg_ops: Vec<(u8, u8, u16, Slot)> = vec![];
        let mut stk_ops: Vec<(u8, u16, Slot, u32)> = vec![];
        let mut post_stores: Vec<(Pl, u8, Slot)> = vec![];
        let mut out: Vec<Pl> = Vec::with_capacity(tys.len());
        let (mut ni, mut nf, mut stk) = (0u32, 0u32, 0u32);

        let push_stk = |stk_ops: &mut Vec<(u8, u16, Slot, u32)>, stk: &mut u32, ty: u8, s: Slot, sz: u32, packed: u16| {
            *stk = align_stk(*stk, sz);
            stk_ops.push((ty, packed, s, 16 + *stk));
            *stk += sz;
        };

        for &t in tys {
            let tl = self.tl(t)?;
            let Some(ty) = tl.sc else {
                match self.c_class(t)? {
                    CClass::Ignore => out.push(self.obj(0, tl.align)),
                    CClass::Words(n) => {
                        let pl = self.obj(tl.size.max(8 * n), tl.align.max(8));
                        if !is_darwin && tl.align >= 16 {
                            ni = (ni + 1) & !1;
                        }
                        if ni + n > 8 {
                            ni = 8;
                            if !is_darwin && tl.align >= 16 {
                                stk = align_stk(stk, 16);
                            }
                        }
                        for k in 0..n {
                            let w = self.tmp(TY_I64);
                            if ni < 8 {
                                reg_ops.push((OP_PARAM, TY_I64, ni as u16, w));
                                ni += 1;
                            } else {
                                push_stk(&mut stk_ops, &mut stk, TY_I64, w, 8, stk_packed);
                            }
                            post_stores.push((pl.at(8 * k), TY_I64, w));
                        }
                        out.push(pl);
                    }
                    CClass::Hfa(fty, n) => {
                        let w = if fty == TY_F32 { 4 } else { 8 };
                        let pl = self.obj(tl.size.max(n * w), tl.align.max(w));
                        if nf + n <= 8 {
                            for k in 0..n {
                                let s = self.tmp(fty);
                                reg_ops.push((OP_PARAMF, fty, nf as u16, s));
                                nf += 1;
                                post_stores.push((pl.at(w * k), fty, s));
                            }
                        } else {
                            nf = 8;
                            if !is_darwin {
                                stk = align_stk(stk, 8);
                            }
                            for k in 0..n {
                                let s = self.tmp(fty);
                                push_stk(&mut stk_ops, &mut stk, fty, s, w, 1);
                                post_stores.push((pl.at(w * k), fty, s));
                            }
                            if !is_darwin {
                                stk = align_stk(stk, 8);
                            }
                        }
                        out.push(pl);
                    }
                    CClass::Indirect => {
                        let p = self.tmp(TY_PTR);
                        if ni < 8 {
                            reg_ops.push((OP_PARAM, TY_PTR, ni as u16, p));
                            ni += 1;
                        } else {
                            push_stk(&mut stk_ops, &mut stk, TY_PTR, p, 8, stk_packed);
                        }
                        out.push(Pl::ptr(p));
                    }
                }
                continue;
            };
            let s = self.tmp(ty);
            match ty {
                TY_F32 | TY_F64 => {
                    if nf < 8 {
                        reg_ops.push((OP_PARAMF, ty, nf as u16, s));
                        nf += 1;
                    } else if is_darwin {
                        push_stk(&mut stk_ops, &mut stk, ty, s, if ty == TY_F32 { 4 } else { 8 }, 1);
                    } else {
                        push_stk(&mut stk_ops, &mut stk, ty, s, 8, 0);
                    }
                }
                TY_I8 | TY_I16 | TY_I32 => {
                    if ni < 8 {
                        reg_ops.push((OP_PARAM, ty, ni as u16, s));
                        ni += 1;
                    } else if is_darwin {
                        let (sz, packed) = if self.is_darwin_c_composite(t) { (8, 0) } else { (tsize(ty), 1) };
                        push_stk(&mut stk_ops, &mut stk, ty, s, sz, packed);
                    } else {
                        push_stk(&mut stk_ops, &mut stk, ty, s, 8, 0);
                    }
                }
                TY_I128 => {
                    if !is_darwin {
                        ni = (ni + 1) & !1;
                    }
                    if ni + 2 <= 8 {
                        reg_ops.push((OP_PARAM, TY_I128, ni as u16, s));
                        ni += 2;
                    } else {
                        ni = 8;
                        push_stk(&mut stk_ops, &mut stk, TY_I128, s, 16, stk_packed);
                    }
                }
                _ => {
                    if ni < 8 {
                        reg_ops.push((OP_PARAM, ty, ni as u16, s));
                        ni += 1;
                    } else {
                        push_stk(&mut stk_ops, &mut stk, ty, s, 8, stk_packed);
                    }
                }
            }
            out.push(Pl { b: Base::Fr(s), off: 0, meta: None });
        }

        // Emit register parameter captures before touching `x0` for `x8` (`sret`) or memory stores.
        for (op, ty, reg, s) in reg_ops {
            self.b.op(op, ty, reg, s, 0, 0);
        }
        if let Some(sret) = sret_slot {
            self.b.insn(0xAA08_03E0); // mov x0, x8 (AAPCS64 indirect result pointer)
            self.b.op(OP_PARAM, TY_PTR, 0, sret, 0, 0);
        }
        for (ty, packed, s, off) in stk_ops {
            self.b.op(OP_PARAMSTK, ty, packed, s, off, 0);
        }
        for (pl, ty, s) in post_stores {
            self.st(pl, ty, s);
        }
        Ok(out)
    }

    fn incoming_c_sysv(&mut self, tys: &[u32], ret: u32) -> R<Vec<Pl>> {
        let align_stk = |stk: u32, align: u32| (stk + align - 1) & !(align - 1);
        let mut reg_ops: Vec<(u8, u8, u16, Slot)> = vec![];
        let mut stk_ops: Vec<(u8, Slot, u32)> = vec![];
        let mut addr_ops: Vec<(Slot, u32)> = vec![];
        let mut post_stores: Vec<(Pl, u8, Slot)> = vec![];
        let mut out: Vec<Pl> = Vec::with_capacity(tys.len());
        let (mut ni, mut nf, mut stk) = (0u32, 0u32, 0u32);

        let rtl = self.tl(ret)?;
        if rtl.sc.is_none() && self.cx.tkind(ret) != tk::NEVER && self.sysv_class(ret)? == SysVClass::Memory {
            let sret = self.tmp(TY_PTR);
            reg_ops.push((OP_PARAM, TY_PTR, 0, sret));
            self.sret = Some(sret);
            ni = 1;
        }

        let push_stk = |stk_ops: &mut Vec<(u8, Slot, u32)>, stk: &mut u32, ty: u8, s: Slot, sz: u32| {
            let a = sz.max(8);
            *stk = align_stk(*stk, a);
            stk_ops.push((ty, s, 16 + *stk));
            *stk += a;
        };

        for &t in tys {
            let tl = self.tl(t)?;
            let Some(ty) = tl.sc else {
                match self.sysv_class(t)? {
                    SysVClass::Ignore => out.push(self.obj(0, tl.align)),
                    SysVClass::Memory => {
                        if tl.align >= 16 {
                            stk = align_stk(stk, 16);
                        }
                        let p = self.tmp(TY_PTR);
                        addr_ops.push((p, 16 + stk));
                        stk += tl.size.div_ceil(8) * 8;
                        out.push(Pl::ptr(p));
                    }
                    SysVClass::Regs(ebs, n) => {
                        let pl = self.obj(tl.size.max(8 * n as u32), tl.align.max(8));
                        let slice = &ebs[..n as usize];
                        let need_gp = slice.iter().filter(|&&e| matches!(e, SysVEb::Int)).count() as u32;
                        let need_fp = slice.iter().filter(|&&e| matches!(e, SysVEb::Sse(_))).count() as u32;
                        if ni + need_gp <= 6 && nf + need_fp <= 8 {
                            for (k, &eb) in slice.iter().enumerate() {
                                let (op, ety, reg) = match eb {
                                    SysVEb::Int => { let r = ni; ni += 1; (OP_PARAM, TY_I64, r) }
                                    SysVEb::Sse(fty) => { let r = nf; nf += 1; (OP_PARAMF, fty, r) }
                                };
                                let w = self.tmp(ety);
                                reg_ops.push((op, ety, reg as u16, w));
                                post_stores.push((pl.at(8 * k as u32), ety, w));
                            }
                        } else {
                            if tl.align >= 16 {
                                stk = align_stk(stk, 16);
                            }
                            for k in 0..n as u32 {
                                let w = self.tmp(TY_I64);
                                push_stk(&mut stk_ops, &mut stk, TY_I64, w, 8);
                                post_stores.push((pl.at(8 * k), TY_I64, w));
                            }
                        }
                        out.push(pl);
                    }
                }
                continue;
            };
            let s = self.tmp(ty);
            match ty {
                TY_F32 | TY_F64 => {
                    if nf < 8 {
                        reg_ops.push((OP_PARAMF, ty, nf as u16, s));
                        nf += 1;
                    } else {
                        push_stk(&mut stk_ops, &mut stk, ty, s, 8);
                    }
                }
                TY_I128 => {
                    if ni + 2 <= 6 {
                        reg_ops.push((OP_PARAM, TY_I128, ni as u16, s));
                        ni += 2;
                    } else {
                        push_stk(&mut stk_ops, &mut stk, TY_I128, s, 16);
                    }
                }
                _ => {
                    if ni < 6 {
                        reg_ops.push((OP_PARAM, ty, ni as u16, s));
                        ni += 1;
                    } else {
                        push_stk(&mut stk_ops, &mut stk, ty, s, 8);
                    }
                }
            }
            out.push(Pl { b: Base::Fr(s), off: 0, meta: None });
        }

        for (op, ty, reg, s) in reg_ops {
            self.b.op(op, ty, reg, s, 0, 0);
        }
        for (ty, s, off) in stk_ops {
            self.b.op(OP_PARAMSTK, ty, 0, s, off, 0);
        }
        for (p, off) in addr_ops {
            self.b.param_addr(p, off);
        }
        for (pl, ty, s) in post_stores {
            self.st(pl, ty, s);
        }
        Ok(out)
    }

    /// Returns `v` from a Rust-defined `extern "C"` / `"C-unwind"` / `"system"` function using the real platform C ABI.
    pub fn emit_ret_value_c(&mut self, v: Option<(V, u32)>, drop: bool) -> R<()> {
        enum CRet {
            Void,
            Int(u8, Slot),
            Fp(Vec<(u8, u8, Slot)>),
            Mixed(u8, Slot, u8, Slot),
        }
        let rt = self.ret_ty;
        let rtl = self.tl(rt)?;
        let need_stage = drop
            && !(self.temps.is_empty() && self.arg_ents.is_empty() && self.scopes.iter().all(|s| s.is_empty()));
        let mut late = None;
        let mut cret = CRet::Void;
        let is_x86 = self.cx.target.arch == concorde_load::Arch::X86_64;

        if let Some((v, _)) = v
            && rtl.size > 0
            && self.cx.tkind(rt) != tk::NEVER
        {
            if let Some(ty) = rtl.sc {
                let s = match v {
                    V::Sc(s, vty) if vty == ty && !need_stage => s,
                    V::Sc(s, vty) if vty == ty => {
                        let tmp = self.tmp(ty);
                        if ty == TY_I128 {
                            self.b.copy(TY_I64, tmp, s);
                            self.b.copy(TY_I64, tmp + 8, s + 8);
                        } else {
                            self.b.copy(ty, tmp, s);
                        }
                        tmp
                    }
                    _ => {
                        let p = self.v_place(v, &rtl);
                        self.ld(p, ty)
                    }
                };
                cret = if matches!(ty, TY_F32 | TY_F64) {
                    CRet::Fp(vec![(ty, 0, s)])
                } else if matches!(ty, TY_I8 | TY_I16) && self.is_signed_int_ty(rt) {
                    // C callers count on the sign above it.
                    CRet::Int(TY_I32, self.int_conv(s, ty, TY_I32, true))
                } else {
                    CRet::Int(if ty == TY_PTR { TY_I64 } else { ty }, s)
                };
            } else if !is_x86 {
                match self.c_class(rt)? {
                    CClass::Ignore => {}
                    CClass::Words(n) => {
                        let sz = 8 * n;
                        let mem = self.obj(sz, rtl.align.max(8));
                        if rtl.size < sz {
                            self.zero(mem, sz);
                        }
                        self.store_v(mem, v, &rtl);
                        let ty = if n == 1 { TY_I64 } else { TY_I128 };
                        let w = self.ld(mem, ty);
                        cret = CRet::Int(ty, w);
                    }
                    CClass::Hfa(fty, n) => {
                        let w = if fty == TY_F32 { 4 } else { 8 };
                        let mem = self.obj(rtl.size.max(n * w), rtl.align.max(w));
                        self.store_v(mem, v, &rtl);
                        let mut fps = Vec::with_capacity(n as usize);
                        for k in 0..n {
                            fps.push((fty, k as u8, self.ld(mem.at(w * k), fty)));
                        }
                        cret = CRet::Fp(fps);
                    }
                    CClass::Indirect => {
                        let sret = self.sret.ok_or("C sret missing")?;
                        let dst = self.deref_slot(sret);
                        if drop && self.parts_in(dst, rtl.size) {
                            late = Some((dst, v));
                        } else {
                            self.store_v(dst, v, &rtl);
                        }
                    }
                }
            } else {
                match self.sysv_class(rt)? {
                    SysVClass::Ignore => {}
                    SysVClass::Memory => {
                        let sret = self.sret.ok_or("SysV sret missing")?;
                        let dst = self.deref_slot(sret);
                        if drop && self.parts_in(dst, rtl.size) {
                            late = Some((dst, v));
                        } else {
                            self.store_v(dst, v, &rtl);
                        }
                        cret = CRet::Int(TY_I64, sret);
                    }
                    SysVClass::Regs(ebs, n) => {
                        let sz = 8 * n as u32;
                        let mem = self.obj(sz, rtl.align.max(8));
                        if rtl.size < sz {
                            self.zero(mem, sz);
                        }
                        self.store_v(mem, v, &rtl);
                        cret = match &ebs[..n as usize] {
                            [SysVEb::Int] => CRet::Int(TY_I64, self.ld(mem, TY_I64)),
                            [SysVEb::Int, SysVEb::Int] => CRet::Int(TY_I128, self.ld(mem, TY_I128)),
                            [SysVEb::Sse(f0)] => CRet::Fp(vec![(*f0, 0, self.ld(mem, *f0))]),
                            [SysVEb::Sse(f0), SysVEb::Sse(f1)] => {
                                CRet::Fp(vec![(*f0, 0, self.ld(mem, *f0)), (*f1, 1, self.ld(mem.at(8), *f1))])
                            }
                            [SysVEb::Int, SysVEb::Sse(f1)] => {
                                CRet::Mixed(TY_I64, self.ld(mem, TY_I64), *f1, self.ld(mem.at(8), *f1))
                            }
                            [SysVEb::Sse(f0), SysVEb::Int] => {
                                CRet::Mixed(TY_I64, self.ld(mem.at(8), TY_I64), *f0, self.ld(mem, *f0))
                            }
                            _ => CRet::Void,
                        };
                    }
                }
            }
        }

        if drop {
            self.drop_live()?;
        }
        if let Some((dst, v)) = late {
            self.store_v(dst, v, &rtl);
        }
        match cret {
            CRet::Void => self.b.ret(),
            CRet::Int(ty, s) => self.b.ret_val(ty, s),
            CRet::Fp(fps) => {
                for (fty, reg, s) in fps {
                    self.b.op(OP_ARGF, fty, reg as u16, 0, s, 0);
                }
                self.b.ret();
            }
            CRet::Mixed(ity, islot, fty, fslot) => {
                self.b.op(OP_ARGF, fty, 0, 0, fslot, 0);
                self.b.ret_val(ity, islot);
            }
        }
        self.b.block();
        Ok(())
    }
}
