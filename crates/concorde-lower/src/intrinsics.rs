//! `core::intrinsics` lowered inline.

use crate::R;
use crate::expr::V;
use crate::fx::{Base, Fx, Pl};
use concorde_check::ast::k;
use concorde_codegen::opcodes::*;
use concorde_ty::consts::tk;

impl Fx<'_, '_, '_> {
    /// `type_id::<T>().trait_info_of::<U>()`, the const block of `any::try_as_dyn`: rustc evaluates it at compile time
    /// through the `#[rustc_comptime]` `trait_info_of_trait_type_id` (reflection intrinsics, never code). The receiver
    /// names `T`: `None` for an unsized `T` or one that does not implement `U`'s trait, else `Some` of the vtable of `T`
    /// as `U` (`Option<TraitImpl<U>>` is the vtable pointer, null for `None`); an impl that constrains lifetimes does
    /// not apply (`Cx::implements_dyn_reflect`).
    pub fn trait_info_of(&mut self, def: u32, args: &[u32], argn: &[u32], ret: u32) -> R<Option<V>> {
        if self.cx.name_str(def) != "trait_info_of" || !self.cx.path(def).starts_with("core::any::") {
            return Ok(None);
        }
        let mut r = *argn.first().ok_or("trait_info_of without a receiver")?;
        while self.nk(r) == k::E_PAREN {
            r = self.kids(r)[0];
        }
        let not_const = || "trait_info_of of a TypeId not made by type_id::<T>()".to_string();
        if self.nk(r) != k::E_CALL {
            return Err(not_const());
        }
        let ct = self.nty(self.kids(r)[0])?;
        if self.cx.tkind(ct) != tk::FN_DEF {
            return Err(not_const());
        }
        let e = self.cx.ent(ct);
        if !matches!(self.cx.name_str(e[1]), "type_id" | "of") {
            return Err(not_const());
        }
        let t0 = *self.cx.list(e[2]).first().ok_or_else(not_const)?;
        let t = self.mono(t0)?;
        let u = args.iter().rev().copied().find(|&a| self.cx.tkind(a) == tk::DYN).ok_or("trait_info_of of no dyn")?;
        let rtl = self.tl(ret)?;
        if rtl.size != 8 {
            return Err(format!("trait_info_of: {} is not a pointer", self.cx.show(ret)));
        }
        let out = self.obj(8, 8);
        let p = self.tmp(TY_PTR);
        // rustc proves `U`'s predicates in `TypingMode::Reflection`, where auto traits do not hold (`dyn Tr + Send` is
        // always `None`).
        let lid = self.cx.ent(u)[1];
        let autos = !self.cx.list(lid)[concorde_ty::solve_cpu::tcx::dyn_parts(&self.cx.list(lid)).autos].is_empty();
        if !self.cx.is_unsized(t) && !self.cx.foreign_tail(t) && !autos && self.cx.implements_dyn_reflect(t, u) {
            let off = self.cx.vtable(self.b.m, t, u)?;
            self.b.global_addr(p, false, off);
        } else {
            self.b.konst(TY_PTR, p, 0);
        }
        self.st(out, TY_PTR, p);
        Ok(Some(self.load_v(out, &rtl)))
    }

    /// The intrinsics that mean something else in const evaluation (`ceval.rs`, lowering into a scratch module):
    /// `const_eval_select` calls its const arm; `const_allocate` allocates on the interpreter's const heap (its
    /// fallback body, null, is what a call at run time returns), `const_deallocate` does nothing (the allocation is
    /// transient or global already), `const_make_global` keeps the pointer; `ptr_guaranteed_cmp` answers as rustc's
    /// const evaluator (2 when the answer is only known at run time, `Interp::guaranteed_cmp`).
    fn ceval_intrinsic(&mut self, name: &str, vals: &[(V, u32)], ret: u32) -> R<Option<V>> {
        let sc = |s: &mut Self, i: usize, ty: u8| s.sc(vals[i].0, ty);
        Ok(Some(match name {
            "const_eval_select" => return self.const_eval_select(vals, 1, ret).map(Some),
            "const_allocate" => {
                let (n, a) = (sc(self, 0, TY_I64)?, sc(self, 1, TY_I64)?);
                let imp = self.b.m.import("#const_allocate");
                V::Sc(self.b.call_ext(imp, &[(TY_I64, n), (TY_I64, a)], Some(TY_PTR)).unwrap(), TY_PTR)
            }
            "const_deallocate" => V::Zst,
            "const_make_global" => V::Sc(sc(self, 0, TY_PTR)?, TY_PTR),
            "ptr_guaranteed_cmp" => {
                let (a, b) = (sc(self, 0, TY_PTR)?, sc(self, 1, TY_PTR)?);
                let imp = self.b.m.import("#guaranteed_cmp");
                V::Sc(self.b.call_ext(imp, &[(TY_PTR, a), (TY_PTR, b)], Some(TY_I8)).unwrap(), TY_I8)
            }
            _ => return Ok(None),
        }))
    }

    /// `const_eval_select(args, const_fn, rt_fn)`: a call of arm `arm` (1 the const one, 2 the runtime one, a fn item)
    /// with the elements of the argument tuple.
    fn const_eval_select(&mut self, vals: &[(V, u32)], arm: usize, ret: u32) -> R<V> {
        let (tv, tt) = vals[0];
        let fnt = vals[arm].1;
        if self.cx.tkind(fnt) != tk::FN_DEF {
            return Err("const_eval_select with a non-fn-item arm".into());
        }
        let e = self.cx.ent(fnt);
        let fargs = self.cx.list(e[2]);
        let tys = self.field_tys(tt, 0).unwrap_or_default();
        let tl = self.tl(tt)?;
        let tp = self.v_place(tv, &tl);
        let mut cv = vec![];
        for (i, &ft) in tys.iter().enumerate() {
            let fp = self.field_pl(tp, tt, 0, i)?;
            let ftl = self.tl(ft)?;
            cv.push((self.load_v(fp, &ftl), ft));
        }
        self.call_def(e[1], fargs, cv, ret)
    }

    pub(crate) fn store_pair(&mut self, rtl: &crate::ty::TL, ty0: u8, v0: concorde_codegen::ir::Slot, ty1: u8, v1: concorde_codegen::ir::Slot) -> R<Pl> {
        let out = self.obj(rtl.size, rtl.align);
        let (o0, o1) = (self.field_off(rtl, 0, 0)?, self.field_off(rtl, 0, 1)?);
        self.st(out.at(o0), ty0, v0);
        self.st(out.at(o1), ty1, v1);
        Ok(out)
    }

    pub fn intrinsic(&mut self, name: &str, targs: &[u32], vals: Vec<(V, u32)>, ret: u32) -> R<V> {
        if self.cx.ceval.mode
            && let Some(v) = self.ceval_intrinsic(name, &vals, ret)?
        {
            return Ok(v);
        }
        if let Some(v) = self.sve_intrinsic(name, targs, &vals, ret)? {
            return Ok(v);
        }
        if let Some(op) = name.strip_prefix("simd::")
            && let Some(v) = self.simd_intrinsic(op, &vals, ret)?
        {
            return Ok(v);
        }
        if let Some(v) = self.intrinsic128(name, &vals, ret)? {
            return Ok(v);
        }
        if let Some(v) = self.intrinsic_bits(name, &vals, ret)? {
            return Ok(v);
        }
        if let Some(op) = name.strip_prefix("atomic_") {
            return self.atomic(op, targs, &vals, ret);
        }
        if let Some(v) = self.float_libcall(name, &vals)? {
            return Ok(v);
        }
        if let Some(v) = self.intrinsic_f128(name, &vals)? {
            return Ok(v);
        }
        let rtl = self.tl(ret)?;
        let sc = |s: &mut Self, i: usize| -> R<concorde_codegen::ir::Slot> {
            let (v, t) = vals[i];
            let ty = s.tl(t)?.sc.ok_or("scalar intrinsic argument")?;
            s.sc(v, ty)
        };
        match name {
            "size_of" | "align_of" | "min_align_of" | "pref_align_of" => {
                let tl = self.tl(targs[0])?;
                // The layout's own size: an array of 4 GiB or more is past `TL::size` (`[u8; 1 << 47]`).
                let v = if name == "size_of" { tl.l.size } else { tl.align as u64 };
                Ok(V::Sc(self.konst(TY_I64, v), TY_I64))
            }
            "needs_drop" => {
                let nd = self.cx.needs_drop(targs[0]);
                Ok(V::Sc(self.konst(TY_I8, nd as u64), TY_I8))
            }
            // `Field::OFFSET`'s default (field_projections): the offset in `T` of the field the field representing
            // type `FieldRepresentingType<T, VARIANT, FIELD>` stands for (docs/TYPES.md rule 520).
            "field_offset" => {
                let tcx = self.cx.tcx();
                let e = tcx.ent(targs[0]);
                let a = if e[0] == tk::ADT { tcx.list(e[2]).to_vec() } else { vec![] };
                let value = |c: u32| {
                    let l = tcx.list(c & !concorde_ty::consts::CONST_TAG);
                    (c & concorde_ty::consts::CONST_TAG != 0 && l.len() > 2).then(|| l[2] as usize)
                };
                let (base, vi, fi) = match a[..] {
                    [base, v, f] => (base, value(v), value(f)),
                    _ => (0, None, None),
                };
                let (Some(vi), Some(fi)) = (vi, fi) else {
                    return Err("field_offset of a type that is not a field representing type".into());
                };
                let tl = self.tl(base)?;
                let off = self.field_off(&tl, vi, fi)?;
                Ok(V::Sc(self.konst(TY_I64, off as u64), TY_I64))
            }
            // rustc: the variants of an ADT (a struct or union has one), 0 for any other type.
            "variant_count" => {
                let n = match self.cx.kind_of(targs[0]) {
                    concorde_layout::tycx::Kind::Adt(a) => a.variants.len(),
                    _ => 0,
                };
                Ok(V::Sc(self.konst(TY_I64, n as u64), TY_I64))
            }
            "abort" | "abort_immediate" | "unreachable" => {
                self.b.trap();
                self.b.block();
                Ok(V::Zst)
            }
            "breakpoint" | "resumable_breakpoint" => {
                if self.cx.target.arch == concorde_load::Arch::X86_64 {
                    self.b.trap();
                } else {
                    // AArch64 `brk #0xf000` (same debug trap LLVM emits for `llvm.debugtrap` on Apple Silicon).
                    self.b.insn(0xD43E_0000);
                }
                Ok(V::Zst)
            }
            "assume" | "cold_path" => Ok(V::Zst),
            // rustc's validity checks of `assume_init`, `mem::zeroed` and `mem::uninitialized` (`init_check.rs`).
            "assert_inhabited" | "assert_zero_valid" | "assert_mem_uninitialized_valid" => {
                let t = *targs.first().ok_or("an init check without its type")?;
                self.init_check(name, t)
            }
            "disjoint_bitor" => {
                let (a, b) = (sc(self, 0)?, sc(self, 1)?);
                let ty = self.tl(vals[0].1)?.sc.ok_or("int")?;
                Ok(V::Sc(self.b.bin_new(OP_OR, ty, a, b), ty))
            }
            // The setting of the function it is lowered into (`Cx::overflow_checks`): std's inheriting ones follow
            // `-C overflow-checks`.
            "overflow_checks" => Ok(V::Sc(self.konst(TY_I8, self.cx.ovf as u64), TY_I8)),
            // alloc's `write_box_via_move(b, x)` (`vec![..]`): writes `x` into the box and returns it.
            "write_box_via_move" => {
                let (bv, bt) = vals[0];
                let (xv, xt) = vals[1];
                let btl = self.tl(bt)?;
                let bp = self.v_place(bv, &btl);
                let (dst, _) = self.box_deref(bp, bt)?;
                let xtl = self.tl(xt)?;
                self.store_v(dst, xv, &xtl);
                Ok(self.load_v(bp, &btl))
            }
            "black_box" if self.optimizing() => {
                let (v, t) = vals[0];
                let tl = self.tl(t)?;
                if tl.size == 0 || tl.l.is_unsized() {
                    return Ok(v);
                }
                let (src, dst) = (self.v_place(v, &tl), self.obj(tl.size, tl.align));
                if tl.size <= 16 {
                    self.volatile_copy(dst, src, tl.size, tl.align, false);
                } else {
                    // A large value: its address goes through the volatile read instead of each of its words.
                    let (at, seen) = (self.obj(8, 8), self.obj(8, 8));
                    let p = self.addr(src);
                    self.st(at, TY_PTR, p);
                    self.volatile_copy(seen, at, 8, 8, false);
                    let p = self.ld(seen, TY_PTR);
                    self.copy(dst, Pl::ptr(p), tl.size);
                }
                Ok(self.load_v(dst, &tl))
            }
            "black_box" | "rustc_peek" | "likely" | "unlikely" | "forget" | "ub_checks" => {
                if name == "ub_checks" {
                    return Ok(V::Sc(self.konst(TY_I8, 0), TY_I8));
                }
                Ok(vals.first().map(|x| x.0).unwrap_or(V::Zst))
            }
            // `as` without its range checks: the same instructions saturate, which is one of the allowed results.
            "float_to_int_unchecked" => {
                let (v, t) = vals[0];
                self.scalar_cast(v, t, ret)
            }
            // The algebraic and fast float operations may be reassociated (the fast ones assume finite operands) by an
            // optimizer; unoptimized, they are the plain ones.
            "fadd_algebraic" | "fsub_algebraic" | "fmul_algebraic" | "fdiv_algebraic" | "frem_algebraic"
            | "fadd_fast" | "fsub_fast" | "fmul_fast" | "fdiv_fast" | "frem_fast" => {
                let op = match &name[..4] {
                    "fadd" => concorde_check::ast::k::B_ADD,
                    "fsub" => concorde_check::ast::k::B_SUB,
                    "fmul" => concorde_check::ast::k::B_MUL,
                    "fdiv" => concorde_check::ast::k::B_DIV,
                    _ => concorde_check::ast::k::B_REM,
                };
                let (t, f) = (vals[0].1, self.tl(vals[0].1)?.sc.ok_or("float operand")?);
                let (a, b) = (self.sc(vals[0].0, f)?, self.sc(vals[1].0, f)?);
                self.arith(op, t, a, t, b)
            }
            "transmute" | "transmute_unchecked" => {
                let (v, t) = vals[0];
                let stl = self.tl(t)?;
                let p = self.v_place(v, &stl);
                Ok(self.load_v(p, &rtl))
            }
            "wrapping_add" | "wrapping_sub" | "wrapping_mul" | "unchecked_add" | "unchecked_sub" | "unchecked_mul" => {
                let (a, b) = (sc(self, 0)?, sc(self, 1)?);
                let ty = self.tl(vals[0].1)?.sc.ok_or("int")?;
                let code = if name.ends_with("add") {
                    OP_ADD
                } else if name.ends_with("sub") {
                    OP_SUB
                } else {
                    OP_MUL
                };
                Ok(V::Sc(self.b.bin_new(code, ty, a, b), ty))
            }
            "unchecked_div" | "unchecked_rem" | "exact_div" => {
                let (a, b) = (sc(self, 0)?, sc(self, 1)?);
                let t = vals[0].1;
                let (ty, signed) = self.cx.tint(t).ok_or("int")?;
                let code = match (name == "unchecked_rem", signed) {
                    (false, false) => OP_UDIV,
                    (false, true) => OP_SDIV,
                    (true, false) => OP_UREM,
                    (true, true) => OP_SREM,
                };
                Ok(V::Sc(self.b.bin_new(code, ty, a, b), ty))
            }
            "unchecked_shl" | "unchecked_shr" => {
                let (a, b) = (sc(self, 0)?, sc(self, 1)?);
                let (ty, signed) = self.cx.tint(vals[0].1).ok_or("int")?;
                let (rty, _) = self.cx.tint(vals[1].1).ok_or("int")?;
                let b2 = self.int_conv(b, rty, ty, false);
                let code = if name == "unchecked_shl" {
                    OP_SHL
                } else if signed {
                    OP_ASHR
                } else {
                    OP_LSHR
                };
                Ok(V::Sc(self.b.bin_new(code, ty, a, b2), ty))
            }
            "add_with_overflow" | "sub_with_overflow" | "mul_with_overflow" => {
                let (a, b) = (sc(self, 0)?, sc(self, 1)?);
                let (ty, signed) = self.cx.tint(vals[0].1).ok_or("int")?;
                let code = match (name.as_bytes()[0], signed) {
                    (b'a', false) => OP_ADDOVF_U,
                    (b'a', true) => OP_ADDOVF_S,
                    (b's', false) => OP_SUBOVF_U,
                    (b's', true) => OP_SUBOVF_S,
                    (_, false) => OP_MULOVF_U,
                    (_, true) => OP_MULOVF_S,
                };
                let p = self.b.pair_slot(ty);
                self.b.bin(code, ty, p, a, b);
                let v = self.ld(Pl { b: Base::Fr(p), off: 0, meta: None }, ty);
                let f = self.ld(Pl { b: Base::Fr(p), off: crate::place::tsize(ty), meta: None }, TY_I8);
                Ok(V::Mem(self.store_pair(&rtl, ty, v, TY_I8, f)?))
            }
            "copy_nonoverlapping" | "copy" | "volatile_copy_memory" | "volatile_copy_nonoverlapping_memory" => {
                let tl = self.tl(targs[0])?;
                if tl.size == 0 {
                    return Ok(V::Zst);
                }
                let (a, b, n) = (sc(self, 0)?, sc(self, 1)?, sc(self, 2)?);
                let (s, d) = if name.starts_with("volatile") { (b, a) } else { (a, b) };
                let sz = self.konst(TY_I64, tl.size as u64);
                let bytes = self.b.bin_new(OP_MUL, TY_I64, n, sz);
                let imp = self.import_c(if matches!(name, "copy" | "volatile_copy_memory") { "memmove" } else { "memcpy" });
                self.b.call_ext(imp, &[(TY_PTR, d), (TY_PTR, s), (TY_I64, bytes)], None);
                Ok(V::Zst)
            }
            "compare_bytes" => {
                let (a, b, n) = (sc(self, 0)?, sc(self, 1)?, sc(self, 2)?);
                let imp = self.import_c("memcmp");
                Ok(V::Sc(self.b.call_ext(imp, &[(TY_PTR, a), (TY_PTR, b), (TY_I64, n)], Some(TY_I32)).unwrap(), TY_I32))
            }
            "raw_eq" => {
                let tl = self.tl(targs[0])?;
                if tl.size == 0 {
                    return Ok(V::Sc(self.konst(TY_I8, 1), TY_I8));
                }
                let (a, b, n) = (sc(self, 0)?, sc(self, 1)?, self.konst(TY_I64, tl.size as u64));
                let imp = self.import_c("memcmp");
                let r = self.b.call_ext(imp, &[(TY_PTR, a), (TY_PTR, b), (TY_I64, n)], Some(TY_I32)).unwrap();
                let z = self.konst(TY_I32, 0);
                Ok(V::Sc(self.b.cmp_new(OP_ICMP_EQ, TY_I32, r, z), TY_I8))
            }
            "write_bytes" | "volatile_set_memory" => {
                let tl = self.tl(targs[0])?;
                if tl.size == 0 {
                    return Ok(V::Zst);
                }
                let (d, v, n) = (sc(self, 0)?, sc(self, 1)?, sc(self, 2)?);
                let sz = self.konst(TY_I64, tl.size as u64);
                let bytes = self.b.bin_new(OP_MUL, TY_I64, n, sz);
                self.emit_memset(d, v, bytes);
                Ok(V::Zst)
            }
            "offset" | "arith_offset" => {
                let pt = self.cx.pointee(vals[0].1).ok_or("offset of a non-pointer")?;
                let tl = self.tl(pt)?;
                let (p, n) = (sc(self, 0)?, sc(self, 1)?);
                let (ty, signed) = self.cx.tint(vals[1].1).ok_or("offset count")?;
                let n64 = self.int_conv(n, ty, TY_I64, signed);
                let q = if name == "offset" { self.scaled_ptr(p, n64, tl.size) } else { self.wrapping_ptr(p, n64, tl.size) };
                Ok(V::Sc(q, TY_PTR))
            }
            "drop_in_place" => {
                let pt = self.cx.pointee(vals[0].1).ok_or("drop_in_place")?;
                let (d, m) = self.ptr_parts(vals[0].0, vals[0].1)?;
                self.drop_value(Pl { b: Base::Ptr(d), off: 0, meta: m }, pt)?;
                Ok(V::Zst)
            }
            "discriminant_value" => {
                let pt = self.cx.pointee(vals[0].1).ok_or("discriminant_value")?;
                let is_enum = (self.cx.tkind(pt) == tk::ADT
                    && self.cx.w.kind(self.cx.ent(pt)[1]) == concorde_resolve::consts::dk::ENUM)
                    || self.cx.tcx().coro_of(pt).is_some();
                let (ty, _) = self.cx.tint(ret).ok_or("discriminant type")?;
                if !is_enum {
                    return Ok(V::Sc(self.konst(ty, 0), ty));
                }
                let p = Pl::ptr(sc(self, 0)?);
                let (s, sty) = self.discr_value(p, pt)?;
                Ok(V::Sc(self.int_conv(s, sty, ty, false), ty))
            }
            "vtable_size" | "vtable_align" => {
                let p = Pl::ptr(sc(self, 0)?).at(if name == "vtable_size" { 8 } else { 16 });
                Ok(V::Sc(self.ld(p, TY_I64), TY_I64))
            }
            "ptr_metadata" => {
                if rtl.size == 0 {
                    return Ok(V::Zst);
                }
                let (_, m) = self.ptr_parts(vals[0].0, vals[0].1)?;
                Ok(V::Sc(m.ok_or("metadata of a thin pointer")?, TY_I64))
            }
            "aggregate_raw_ptr" => {
                let d = sc(self, 0)?;
                match vals[1].0 {
                    V::Zst => Ok(V::Sc(d, TY_PTR)),
                    mv => {
                        let m = self.sc(mv, TY_I64)?;
                        Ok(self.fat_v(d, m))
                    }
                }
            }
            "va_arg" => {
                let raw_lp = Pl::ptr(sc(self, 0)?);
                let lp = if self.cx.target.arch == concorde_load::Arch::X86_64 { raw_lp.at(8) } else { raw_lp };
                let cur = self.ld(lp, TY_PTR);
                let tl = self.tl(ret)?;
                let step = if tl.size > 8 { 16 } else { 8 };
                let cur = if step == 16 {
                    let t = self.tmp(TY_PTR);
                    self.b.imm(OP_ADDI, TY_I64, t, cur, 15);
                    let m = self.konst(TY_I64, !15u64);
                    self.b.bin_new(OP_AND, TY_I64, t, m)
                } else {
                    cur
                };
                let v = self.load_v(Pl::ptr(cur), &tl);
                let next = self.tmp(TY_PTR);
                self.b.imm(OP_ADDI, TY_I64, next, cur, step);
                self.st(lp, TY_PTR, next);
                Ok(v)
            }
            "volatile_load" | "unaligned_volatile_load" if self.optimizing() => {
                let src = Pl::ptr(sc(self, 0)?);
                let tl = self.tl(ret)?;
                let dst = self.obj(tl.size, tl.align);
                self.volatile_copy(dst, src, tl.size, if name == "volatile_load" { tl.align } else { 1 }, false);
                Ok(self.load_v(dst, &tl))
            }
            "volatile_store" | "unaligned_volatile_store" if self.optimizing() => {
                let dst = Pl::ptr(sc(self, 0)?);
                let (v, t) = vals[1];
                let tl = self.tl(t)?;
                let src = self.v_place(v, &tl);
                self.volatile_copy(dst, src, tl.size, if name == "volatile_store" { tl.align } else { 1 }, true);
                Ok(V::Zst)
            }
            "read_via_copy" | "volatile_load" | "unaligned_volatile_load" => {
                let src = Pl::ptr(sc(self, 0)?);
                let tl = self.tl(ret)?;
                let dst = match self.sret_dst {
                    Some((t, d)) if t == ret => {
                        self.sret_dst = None;
                        d
                    }
                    _ => self.obj(tl.size, tl.align),
                };
                self.copy(dst, src, tl.size);
                Ok(self.load_v(dst, &tl))
            }
            "write_via_move" | "volatile_store" | "unaligned_volatile_store" | "nontemporal_store" => {
                let dst = Pl::ptr(sc(self, 0)?);
                let (v, t) = vals[1];
                let tl = self.tl(t)?;
                self.store_v(dst, v, &tl);
                Ok(V::Zst)
            }
            "size_of_val" | "min_align_of_val" | "align_of_val" => {
                let t = targs[0];
                if !self.cx.is_unsized(t) {
                    let tl = self.tl(t)?;
                    let v = if name == "size_of_val" { tl.size } else { tl.align };
                    return Ok(V::Sc(self.konst(TY_I64, v as u64), TY_I64));
                }
                let (_, m) = self.ptr_parts(vals[0].0, vals[0].1)?;
                let m = m.ok_or("size_of_val of an unsized type through a thin pointer")?;
                let (sz, al) = self.size_align_of_val(t, m)?;
                Ok(V::Sc(if name == "size_of_val" { sz } else { al }, TY_I64))
            }
            "ptr_mask" => {
                let (v, t) = vals[0];
                let (d, m) = self.ptr_parts(v, t)?;
                let mask = sc(self, 1)?;
                let a = self.b.bin_new(OP_AND, TY_I64, d, mask);
                Ok(match m {
                    Some(m) => self.fat_v(a, m),
                    None => V::Sc(a, TY_PTR),
                })
            }
            "catch_unwind" => {
                let (f, d, c) = (sc(self, 0)?, sc(self, 1)?, sc(self, 2)?);
                Ok(V::Sc(self.catch_unwind(f, d, c), TY_I32))
            }
            "ptr_offset_from" | "ptr_offset_from_unsigned" => {
                let pt = self.cx.pointee(vals[0].1).ok_or("ptr_offset_from")?;
                let tl = self.tl(pt)?;
                let (a, b) = (sc(self, 0)?, sc(self, 1)?);
                let diff = self.b.bin_new(OP_SUB, TY_I64, a, b);
                if tl.size <= 1 {
                    return Ok(V::Sc(diff, TY_I64));
                }
                let sz = self.konst(TY_I64, tl.size as u64);
                let op = if name == "ptr_offset_from" { OP_SDIV } else { OP_UDIV };
                Ok(V::Sc(self.b.bin_new(op, TY_I64, diff, sz), TY_I64))
            }
            "typed_swap_nonoverlapping" => {
                let pt = self.cx.pointee(vals[0].1).ok_or("swap pointer")?;
                let tl = self.tl(pt)?;
                let (xp, yp) = (Pl::ptr(sc(self, 0)?), Pl::ptr(sc(self, 1)?));
                let tmp = self.obj(tl.size, tl.align);
                self.copy(tmp, xp, tl.size);
                self.copy(xp, yp, tl.size);
                self.copy(yp, tmp, tl.size);
                Ok(V::Zst)
            }
            "caller_location" => Ok(V::Sc(self.caller_arg()?, TY_PTR)),
            // `a * b + c + d` at twice the width: `(low as unsigned, high)`.
            "carrying_mul_add" => {
                let (ty, signed) = self.cx.tint(vals[0].1).ok_or("carrying_mul_add of a non-integer")?;
                let (lo, hi) = if ty == TY_I128 {
                    if signed {
                        return Err("i128 carrying_mul_add is not supported yet".into());
                    }
                    let (a, b, c, d) = (sc(self, 0)?, sc(self, 1)?, sc(self, 2)?, sc(self, 3)?);
                    self.carrying_mul_add128(a, b, c, d)
                } else {
                    let wide = if ty == TY_I64 { TY_I128 } else { TY_I64 };
                    let xs: Vec<_> = (0..4).map(|i| sc(self, i)).collect::<R<Vec<_>>>()?;
                    let w: Vec<_> = xs.iter().map(|&x| self.int_conv(x, ty, wide, signed)).collect();
                    let p = self.b.bin_new(OP_MUL, wide, w[0], w[1]);
                    let s1 = self.b.bin_new(OP_ADD, wide, p, w[2]);
                    let r = self.b.bin_new(OP_ADD, wide, s1, w[3]);
                    let lo = self.int_conv(r, wide, ty, false);
                    let hi = if wide == TY_I128 {
                        let h = self.tmp(TY_I64);
                        self.b.copy(TY_I64, h, r + 8);
                        h
                    } else {
                        let sh = self.konst(TY_I64, crate::expr_ops::bits(ty) as u64);
                        let h = self.b.bin_new(if signed { OP_ASHR } else { OP_LSHR }, TY_I64, r, sh);
                        self.int_conv(h, TY_I64, ty, false)
                    };
                    (lo, hi)
                };
                let out = self.store_pair(&rtl, ty, lo, ty, hi)?;
                Ok(self.load_v(out, &rtl))
            }
            // `slice_get_unchecked::<ItemPtr, SlicePtr, T>(slice, i)`: the address of element `i`.
            "slice_get_unchecked" => {
                let et = targs[2];
                let tl = self.tl(et)?;
                let (d, _) = self.ptr_parts(vals[0].0, vals[0].1)?;
                let i = sc(self, 1)?;
                Ok(V::Sc(self.scaled_ptr(d, i, tl.size), TY_PTR))
            }
            // A `TypeId` is a 128-bit hash of the (monomorphic) type's structure (`canon::type_hash`): unique per type,
            // and independent of interner ids (which differ between shards and with the order types were interned).
            "type_id" | "reflection::type_id" => {
                let out = self.obj(rtl.size, rtl.align);
                self.zero(out, rtl.size);
                let h = crate::canon::type_hash(&self.cx.lc.tcx.solver.tcx, targs[0]);
                for (i, at) in (0..rtl.size.min(16)).step_by(8).enumerate() {
                    let w = self.konst(TY_I64, (h >> (64 * i)) as u64);
                    self.st(out.at(at), TY_I64, w);
                }
                Ok(self.load_v(out, &rtl))
            }
            // `TypeId == TypeId`: the 16 bytes compared.
            "type_id_eq" | "reflection::type_id_eq" => {
                let (a, b) = (vals[0], vals[1]);
                let (atl, btl) = (self.tl(a.1)?, self.tl(b.1)?);
                let (pa, pb) = (self.v_place(a.0, &atl), self.v_place(b.0, &btl));
                let (x0, y0) = (self.ld(pa, TY_I64), self.ld(pb, TY_I64));
                let (x1, y1) = (self.ld(pa.at(8), TY_I64), self.ld(pb.at(8), TY_I64));
                let e0 = self.b.cmp_new(OP_ICMP_EQ, TY_I64, x0, y0);
                let e1 = self.b.cmp_new(OP_ICMP_EQ, TY_I64, x1, y1);
                Ok(V::Sc(self.b.bin_new(OP_AND, TY_I8, e0, e1), TY_I8))
            }
            "type_name" | "reflection::type_name" => {
                let name = self.cx.type_name(targs[0]);
                let off = self.cx.rodata(self.b.m, name.as_bytes());
                let p = self.tmp(TY_PTR);
                self.b.global_addr(p, true, off);
                let n = self.konst(TY_I64, name.len() as u64);
                Ok(self.fat_v(p, n))
            }
            "is_val_statically_known" => Ok(V::Sc(self.konst(TY_I8, 0), TY_I8)),
            // The runtime arm (the const one in const evaluation: `ceval_intrinsic`).
            "const_eval_select" => self.const_eval_select(&vals, 2, ret),
            "select_unpredictable" => {
                let c = sc(self, 0)?;
                let res = self.obj(rtl.size.max(1), rtl.align);
                let (a, b, done) = (self.b.new_block(), self.b.new_block(), self.b.new_block());
                self.b.jmp_nz(c, a);
                self.goto(b);
                self.b.place(b);
                self.store_v(res, vals[2].0, &rtl);
                self.goto(done);
                self.b.place(a);
                self.store_v(res, vals[1].0, &rtl);
                self.enter(done);
                Ok(self.load_v(res, &rtl))
            }
            _ => Err(format!("intrinsic `{name}` is not supported yet")),
        }
    }

    /// The `f32`/`f64` intrinsics without a fallback body (both `1.99` suffixed `sqrtf64` and `1.101+` generic
    /// `sqrt<f64>` forms), as the libSystem calls LLVM makes of them on this target: libm's `sqrt`, `fma`, `floor`,
    /// `ceil`, `trunc`, `round`, `rint`, `pow`, `sin`, `cos`, `exp`, `exp2`, `log`, `log2`, `log10` and compiler-rt's
    /// `__powidf2`/`__powisf2`.
    fn float_libcall(&mut self, name: &str, vals: &[(V, u32)]) -> R<Option<V>> {
        let (base, fty) = if let Some(b) = name.strip_suffix("f64") {
            (b, TY_F64)
        } else if let Some(b) = name.strip_suffix("f32") {
            (b, TY_F32)
        } else if let Some(&(_, t0)) = vals.first()
            && let Ok(tl) = self.tl(t0)
            && matches!(tl.sc, Some(TY_F32 | TY_F64))
        {
            (name, tl.sc.unwrap())
        } else {
            return Ok(None);
        };
        // `f64::max` / `f64::min`: LLVM's `maxnum` / `minnum` in rustc's builds, AArch64's `fmaxnm` / `fminnm`
        // (`lane_fmax`); the fallback body returned the second of two equal operands, `-0.0` for `0.0f64.max(-0.0)`.
        if let Some(max) = match base.trim_end_matches('_') {
            "maximum_number_nsz" | "maxnum" => Some(true),
            "minimum_number_nsz" | "minnum" => Some(false),
            _ => None,
        } {
            let (a, b) = (self.sc(vals[0].0, fty)?, self.sc(vals[1].0, fty)?);
            return Ok(Some(V::Sc(self.lane_fmax(max, fty, a, b), fty)));
        }
        let Some(c) = float_libm_name(base) else {
            return Ok(None);
        };
        if c == "__powi" {
            let imp = self.import_c(if fty == TY_F64 { "__powidf2" } else { "__powisf2" });
            let (x, n) = (self.sc(vals[0].0, fty)?, self.sc(vals[1].0, TY_I32)?);
            self.b.op(OP_ARGF, fty, 0, 0, x, 0);
            self.b.op(OP_ARG, TY_I32, 0, 0, n, 0);
            self.b.op(OP_CALLEXT, TY_I64, 0, 0, imp.0, 0);
            let d = self.tmp(fty);
            self.b.op(OP_RETVALF, fty, 0, d, 0, 0);
            return Ok(Some(V::Sc(d, fty)));
        }
        let args: Vec<_> = vals.iter().map(|&(v, _)| self.sc(v, fty)).collect::<R<_>>()?;
        Ok(Some(V::Sc(self.lane_libm(c, fty, &args), fty)))
    }

    /// Maps a `core::intrinsics::AtomicOrdering` discriminant (`Relaxed=0, Release=1, Acquire=2, AcqRel=3, SeqCst=4`)
    /// to Concorde's IR ordering (`ORD_RELAXED=0, ORD_ACQUIRE=1, ORD_RELEASE=2, ORD_ACQREL=3`).
    /// Note that `Acquire` and `Release` are swapped between Rust's enum and Concorde's `ORD_*` bitmask!
    #[inline]
    fn map_atomic_ordering_disc(disc: u8) -> Option<u8> {
        match disc {
            0 => Some(ORD_RELAXED),
            1 => Some(ORD_RELEASE),
            2 => Some(ORD_ACQUIRE),
            3 | 4 => Some(ORD_ACQREL),
            _ => None,
        }
    }

    /// Maps an `AtomicOrdering` variant name to its discriminant (`0..=4`).
    #[inline]
    fn atomic_ordering_variant_disc(name: &str) -> Option<u8> {
        match name {
            "Relaxed" => Some(0),
            "Release" => Some(1),
            "Acquire" => Some(2),
            "AcqRel" => Some(3),
            "SeqCst" => Some(4),
            _ => None,
        }
    }

    /// Decodes a const-generic `core::intrinsics::AtomicOrdering` argument `c` into Concorde's `ORD_*` bitmask.
    /// Uses a zero-ceval O(1) AST fast path for `{ AtomicOrdering::* }` anonymous consts (99.99% of `core::sync::atomic`
    /// calls), falling back to `kept_const` for const items / arbitrary const expressions.
    fn decode_atomic_ord(&mut self, c: u32) -> Option<u8> {
        use concorde_resolve::consts::{dk, res};
        use concorde_ty::consts::{CONST_TAG, ck};
        if c & CONST_TAG == 0 {
            return None;
        }
        let l = self.cx.list(c & !CONST_TAG);
        if l.len() >= 4 && l[0] == ck::VALUE {
            return Self::map_atomic_ordering_disc(l[2] as u8);
        }
        if l.len() == 4 && l[0] == ck::UNEVAL && (l[3] & 3) == crate::ceval::ANON {
            let owner = l[1];
            let mut n = l[3] >> 2;
            if let Ok(tb) = self.cx.body_of(owner) {
                for _ in 0..8 {
                    match tb.body.kind.get(n as usize).copied() {
                        Some(k::E_BLOCK | k::STMT_EXPR | k::E_PAREN) => {
                            let kids = tb.body.kid_list(n);
                            if kids.len() == 1 {
                                n = kids[0];
                                continue;
                            }
                            break;
                        }
                        _ => break,
                    }
                }
                if tb.body.kind.get(n as usize) == Some(&k::E_PATH) {
                    let r = tb.body.res[n as usize];
                    let def = if res::class(r) == res::DEF {
                        Some(res::payload(r))
                    } else {
                        tb.callee.get(&n).map(|&(d, _)| d)
                    };
                    if let Some(d) = def
                        && self.cx.w.kind(d) == dk::VARIANT
                        && let Some(disc) = Self::atomic_ordering_variant_disc(self.cx.name_str(d))
                    {
                        return Self::map_atomic_ordering_disc(disc);
                    }
                }
            }
        }
        let ao_def = self.cx.f.def("core::intrinsics::AtomicOrdering")?;
        let ao_ty = self.cx.tcx().adt(ao_def, &[]);
        let cv = self.cx.kept_const(c & !CONST_TAG, ao_ty).ok()?;
        let disc = *cv.bytes.first()?;
        Self::map_atomic_ordering_disc(disc)
    }

    /// Resolves the effective `ORD_*` for `atomic_{op}` from its const-generic ordering argument(s) in `targs`.
    /// For two-ordering CAS (`ORD_SUCC`, `ORD_FAIL`), bitwise-OR of the `ORD_*` masks (`acq=1, rel=2`) gives the exact
    /// strongest combined ordering (`(Acquire, Relaxed) -> ORD_ACQUIRE`, `(Release, Relaxed) -> ORD_RELEASE`,
    /// `(Release, Acquire) -> ORD_ACQREL`, `(Relaxed, Relaxed) -> ORD_RELAXED`). Falls back conservatively to
    /// `ORD_ACQREL` when no ordering const is present or decoding fails.
    fn atomic_ord(&mut self, op: &str, targs: &[u32]) -> u8 {
        use concorde_ty::consts::CONST_TAG;
        let mut combined = 0u8;
        let mut saw_any = false;
        for &a in targs {
            if a & CONST_TAG == 0 {
                continue;
            }
            saw_any = true;
            match self.decode_atomic_ord(a) {
                Some(o) => combined |= o,
                None => return ORD_ACQREL,
            }
        }
        let ord = if saw_any { combined } else { ORD_ACQREL };
        clamp_atomic_ord(op, ord)
    }

    /// The module goes through the SSA optimizer (`-O1` and up): volatile accesses and `black_box` must say so in the
    /// IR. Unoptimized code runs every access as written, so there they stay plain copies.
    pub(crate) fn optimizing(&self) -> bool {
        !matches!(self.cx.opt_mode, crate::worklist::opt_mode::DEFAULT | crate::worklist::opt_mode::FAST)
    }

    /// Copies `size` bytes in the widest aligned pieces, the reads (or with `store` the writes) as relaxed atomics: the
    /// same instructions as plain accesses, which no pass removes, repeats, forwards or moves out of a loop.
    /// Caps inline unrolling at `VOLATILE_UNROLL_MAX_CHUNKS` (64) chunks and emits a compact O(1)-ops IR loop for
    /// larger `align = 1` aggregates (e.g. `[u8; 4096]`).
    fn volatile_copy(&mut self, dst: Pl, src: Pl, size: u32, align: u32, store: bool) {
        let mut off = 0;
        let (step, bulk) = volatile_copy_loop_shape(size, align);
        if bulk > 0 {
            let (sp, dp) = (self.addr(src), self.addr(dst));
            let add_ty = self.step_ty();
            emit_volatile_copy_loop(&mut self.b, dp, sp, bulk, step, add_ty, store);
            off = bulk;
        }
        while off < size {
            let n = [8, 4, 2, 1].into_iter().find(|&n| n <= align.max(1) && off + n <= size).unwrap_or(1);
            let ty = match n { 8 => TY_I64, 4 => TY_I32, 2 => TY_I16, _ => TY_I8 };
            if store {
                let v = self.ld(src.at(off), ty);
                let p = self.addr(dst.at(off));
                self.b.atomic_store(ty, ORD_RELAXED, p, v);
            } else {
                let p = self.addr(src.at(off));
                let v = self.b.atomic_load(ty, ORD_RELAXED, p);
                self.st(dst.at(off), ty, v);
            }
            off += n;
        }
    }

    /// `core::intrinsics::atomic_*`: lowers each atomic intrinsic with its exact `AtomicOrdering` onto the codegen's
    /// LSE / x86_64 atomics (`ORD_RELAXED`, `ORD_ACQUIRE`, `ORD_RELEASE`, `ORD_ACQREL`).
    fn atomic(&mut self, op: &str, targs: &[u32], vals: &[(V, u32)], ret: u32) -> R<V> {
        let ord = self.atomic_ord(op, targs);
        let sc = |s: &mut Self, i: usize| -> R<(concorde_codegen::ir::Slot, u8)> {
            let (v, t) = vals[i];
            let ty = s.tl(t)?.sc.ok_or("atomic operand of a non-scalar type")?;
            Ok((s.sc(v, ty)?, ty))
        };
        match op {
            "fence" | "singlethreadfence" => {
                self.b.fence(ord);
                Ok(V::Zst)
            }
            "load" => {
                let (p, _) = sc(self, 0)?;
                let ty = self.tl(ret)?.sc.ok_or("atomic load of a non-scalar type")?;
                Ok(V::Sc(self.b.atomic_load(ty, ord, p), ty))
            }
            "store" => {
                let ((p, _), (v, ty)) = (sc(self, 0)?, sc(self, 1)?);
                self.b.atomic_store(ty, ord, p, v);
                Ok(V::Zst)
            }
            "xchg" | "xadd" | "xsub" | "and" | "nand" | "or" | "xor" | "max" | "min" | "umax" | "umin" => {
                let ty = self.tl(ret)?.sc.ok_or("atomic operation on a non-scalar type")?;
                let ((p, _), (v, vty)) = (sc(self, 0)?, sc(self, 1)?);
                // `AtomicPtr::fetch_add` passes a `usize` for a pointer: same width.
                let v = if vty != ty && vty != TY_PTR && ty != TY_PTR { self.int_conv(v, vty, ty, false) } else { v };
                let code = match op {
                    "xchg" => OP_ATOMIC_XCHG,
                    "xadd" => OP_FETCH_ADD,
                    "xsub" => OP_FETCH_SUB,
                    "and" => OP_FETCH_AND,
                    "nand" => OP_FETCH_NAND,
                    "or" => OP_FETCH_OR,
                    "xor" => OP_FETCH_XOR,
                    "max" => OP_FETCH_SMAX,
                    "min" => OP_FETCH_SMIN,
                    "umax" => OP_FETCH_UMAX,
                    _ => OP_FETCH_UMIN,
                };
                Ok(V::Sc(self.b.atomic_rmw(code, ty, ord, p, v), ty))
            }
            "cxchg" | "cxchgweak" => {
                let ((p, _), (old, ty), (new, _)) = (sc(self, 0)?, sc(self, 1)?, sc(self, 2)?);
                let (res, ok) = self.b.atomic_cas(ty, ord, p, old, new);
                let rtl = self.tl(ret)?;
                let out = self.store_pair(&rtl, ty, res, TY_I8, ok)?;
                Ok(self.load_v(out, &rtl))
            }
            _ => Err(format!("intrinsic `atomic_{op}` is not supported yet")),
        }
    }
}

/// Clamps `ord` to the legal stencil ordering set for `op` (`OP_ATOMIC_LOAD` has no `ORD_RELEASE` stencil;
/// `OP_ATOMIC_STORE` has no `ORD_ACQUIRE` stencil).
#[inline]
fn clamp_atomic_ord(op: &str, ord: u8) -> u8 {
    match op {
        "load" if ord == ORD_RELEASE => ORD_ACQREL,
        "store" if ord == ORD_ACQUIRE => ORD_ACQREL,
        _ => ord,
    }
}

/// Maps a suffixed (`1.99`) or generic (`1.101+`) float intrinsic stem to its libm symbol stem (`"__powi"` for
/// compiler-rt `__powidf2`/`__powisf2`).
fn float_libm_name(base: &str) -> Option<&'static str> {
    Some(match base.trim_end_matches('_') {
        "sqrt" => "sqrt",
        "fma" | "fmuladd" => "fma",
        "floor" => "floor",
        "ceil" => "ceil",
        "trunc" => "trunc",
        "round" => "round",
        "round_ties_even" => "rint",
        "pow" | "powf" => "pow",
        "sin" => "sin",
        "cos" => "cos",
        "exp" => "exp",
        "exp2" => "exp2",
        "log" => "log",
        "log2" => "log2",
        "log10" => "log10",
        "powi" => "__powi",
        _ => return None,
    })
}

/// Maximum inline unrolled chunks for `volatile_copy`; larger copies use a compact O(1)-ops IR loop (`M9`).
const VOLATILE_UNROLL_MAX_CHUNKS: u32 = 64;

/// Returns `(step_bytes, loop_bulk_bytes)` for `volatile_copy`: `loop_bulk_bytes == 0` means unroll inline.
#[inline]
fn volatile_copy_loop_shape(size: u32, align: u32) -> (u32, u32) {
    let step = [8u32, 4, 2, 1].into_iter().find(|&n| n <= align.max(1) && n <= size).unwrap_or(1);
    let n_chunks = size / step;
    if n_chunks > VOLATILE_UNROLL_MAX_CHUNKS { (step, n_chunks * step) } else { (step, 0) }
}

/// Emits a compact O(1)-ops volatile copy loop over `bulk` bytes in `step`-byte relaxed-atomic chunks (`M9`).
fn emit_volatile_copy_loop(
    b: &mut concorde_codegen::builder::FuncBuilder<'_>,
    dst_ptr: concorde_codegen::ir::Slot,
    src_ptr: concorde_codegen::ir::Slot,
    bulk: u32,
    step: u32,
    add_ty: u8,
    store: bool,
) {
    let ty = match step {
        8 => TY_I64,
        4 => TY_I32,
        2 => TY_I16,
        _ => TY_I8,
    };
    let (cur_s, cur_d, left) = (b.slot(TY_PTR), b.slot(TY_PTR), b.slot(TY_I64));
    let (zero, k_step, k_bulk) = (b.konst_new(TY_I64, 0), b.konst_new(TY_I64, step as u64), b.konst_new(TY_I64, bulk as u64));
    b.copy(TY_PTR, cur_s, src_ptr);
    b.copy(TY_PTR, cur_d, dst_ptr);
    b.copy(TY_I64, left, k_bulk);
    let (head, body, done) = (b.new_block(), b.new_block(), b.new_block());
    b.br(head);
    b.place(head);
    b.jmp_cmp(OP_JMP_NE, TY_I64, left, zero, body);
    b.br(done);
    b.place(body);
    if store {
        let v = b.slot(ty);
        b.load(ty, v, cur_s, 0);
        b.atomic_store(ty, ORD_RELAXED, cur_d, v);
    } else {
        let v = b.atomic_load(ty, ORD_RELAXED, cur_s);
        b.store(ty, cur_d, v, 0);
    }
    b.bin(OP_ADD, add_ty, cur_s, cur_s, k_step);
    b.bin(OP_ADD, add_ty, cur_d, cur_d, k_step);
    b.bin(OP_SUB, TY_I64, left, left, k_step);
    b.br(head);
    b.place(done);
}

#[cfg(test)]
mod tests {
    use super::{
        Fx, clamp_atomic_ord, emit_volatile_copy_loop, float_libm_name, volatile_copy_loop_shape,
    };
    use concorde_codegen::opcodes::{
        OP_ATOMIC_LOAD, OP_ATOMIC_STORE, ORD_ACQREL, ORD_ACQUIRE, ORD_RELAXED, ORD_RELEASE, TY_PTR,
    };

    #[test]
    fn float_libm_name_handles_stable_suffixed_and_nightly_generic_stems() {
        assert_eq!(float_libm_name("sqrt"), Some("sqrt"));
        assert_eq!(float_libm_name("fma"), Some("fma"));
        assert_eq!(float_libm_name("fmuladd"), Some("fma"));
        assert_eq!(float_libm_name("round_ties_even_"), Some("rint"));
        assert_eq!(float_libm_name("round_ties_even"), Some("rint"));
        assert_eq!(float_libm_name("pow"), Some("pow"));
        assert_eq!(float_libm_name("powf"), Some("pow"));
        assert_eq!(float_libm_name("powi"), Some("__powi"));
        assert_eq!(float_libm_name("sin"), Some("sin"));
        assert_eq!(float_libm_name("log10"), Some("log10"));
        assert_eq!(float_libm_name("unknown_op"), None);
    }

    #[test]
    fn atomic_ordering_discriminants_and_cas_pairs_map_exact_ord() {
        let m = |name: &str| {
            let d = Fx::atomic_ordering_variant_disc(name).unwrap();
            Fx::map_atomic_ordering_disc(d).unwrap()
        };
        // Rust `AtomicOrdering` has Release=1, Acquire=2; Concorde has ORD_ACQUIRE=1, ORD_RELEASE=2.
        assert_eq!(m("Relaxed"), ORD_RELAXED);
        assert_eq!(m("Acquire"), ORD_ACQUIRE);
        assert_eq!(m("Release"), ORD_RELEASE);
        assert_eq!(m("AcqRel"), ORD_ACQREL);
        assert_eq!(m("SeqCst"), ORD_ACQREL);
        assert_eq!(Fx::map_atomic_ordering_disc(5), None);
        assert_eq!(Fx::atomic_ordering_variant_disc("Unknown"), None);

        // Two-ordering CAS combines via bitwise OR (acq=1, rel=2).
        assert_eq!(m("Relaxed") | m("Relaxed"), ORD_RELAXED);
        assert_eq!(m("Acquire") | m("Relaxed"), ORD_ACQUIRE);
        assert_eq!(m("Acquire") | m("Acquire"), ORD_ACQUIRE);
        assert_eq!(m("Release") | m("Relaxed"), ORD_RELEASE);
        assert_eq!(m("Release") | m("Acquire"), ORD_ACQREL);
        assert_eq!(m("AcqRel") | m("Relaxed"), ORD_ACQREL);
        assert_eq!(m("AcqRel") | m("Acquire"), ORD_ACQREL);
        assert_eq!(m("SeqCst") | m("Relaxed"), ORD_ACQREL);
        assert_eq!(m("Relaxed") | m("SeqCst"), ORD_ACQREL);

        // Load/store stencil clamping never emits invalid (load, Release) or (store, Acquire).
        assert_eq!(clamp_atomic_ord("load", ORD_RELAXED), ORD_RELAXED);
        assert_eq!(clamp_atomic_ord("load", ORD_ACQUIRE), ORD_ACQUIRE);
        assert_eq!(clamp_atomic_ord("load", ORD_RELEASE), ORD_ACQREL);
        assert_eq!(clamp_atomic_ord("load", ORD_ACQREL), ORD_ACQREL);
        assert_eq!(clamp_atomic_ord("store", ORD_RELAXED), ORD_RELAXED);
        assert_eq!(clamp_atomic_ord("store", ORD_ACQUIRE), ORD_ACQREL);
        assert_eq!(clamp_atomic_ord("store", ORD_RELEASE), ORD_RELEASE);
        assert_eq!(clamp_atomic_ord("store", ORD_ACQREL), ORD_ACQREL);
        assert_eq!(clamp_atomic_ord("cxchg", ORD_ACQUIRE), ORD_ACQUIRE);
        assert_eq!(clamp_atomic_ord("cxchg", ORD_RELEASE), ORD_RELEASE);
    }

    #[test]
    fn wave97_volatile_copy_caps_unroll_and_emits_o1_loop_for_4096b_unaligned() {
        use concorde_codegen::builder::FuncBuilder;
        use concorde_codegen::ir::{Caps, ModuleBuf};
        use concorde_gpu::MetalContext;

        // Small aligned/unaligned copies stay inline; `[u8; 4096]` (`align = 1`) uses a compact loop.
        assert_eq!(volatile_copy_loop_shape(64, 1), (1, 0));
        assert_eq!(volatile_copy_loop_shape(65, 1), (1, 65));
        assert_eq!(volatile_copy_loop_shape(512, 8), (8, 0));
        assert_eq!(volatile_copy_loop_shape(520, 8), (8, 520));
        assert_eq!(volatile_copy_loop_shape(4096, 1), (1, 4096));
        assert_eq!(volatile_copy_loop_shape(4099, 4), (4, 4096));

        for store in [false, true] {
            let ctx = MetalContext::host_only();
            let mut m = ModuleBuf::new(&ctx, Caps { ops: 128, funcs: 2, blocks: 16 }).unwrap();
            let fid = m.declare_func();
            let mut b = FuncBuilder::new(&mut m, fid, 0);
            let ps = b.params(&[TY_PTR, TY_PTR]);
            let (step, bulk) = volatile_copy_loop_shape(4096, 1);
            assert_eq!((step, bulk), (1, 4096));
            emit_volatile_copy_loop(&mut b, ps[0], ps[1], bulk, step, TY_PTR, store);
            b.ret();
            b.finish();
            assert!(
                m.n_ops < 40,
                "4096-byte align=1 volatile_copy(store={store}) must emit O(1) IR ops, got {}",
                m.n_ops
            );
            let atomic_op = if store { OP_ATOMIC_STORE } else { OP_ATOMIC_LOAD };
            assert_eq!(
                m.ops()[..m.n_ops].iter().filter(|op| op.code == atomic_op).count(),
                1,
                "loop body must contain exactly 1 relaxed atomic op"
            );
        }
    }
}
