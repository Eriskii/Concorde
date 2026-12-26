//! Types written inside bodies (annotations, casts, turbofish, struct paths) to interned types.

use crate::ast::{NONE, k};
use crate::cx::Chk;
use concorde_resolve::consts::{dk, res};
use concorde_ty::consts::{CONST_TAG, ck, tk, ty};

pub fn prim_ty(i: u32) -> u32 {
    match i {
        0..=5 => ty::INT0 + i,
        6..=11 => ty::UINT0 + (i - 6),
        12..=15 => ty::FLOAT0 + (i - 12),
        16 => ty::BOOL,
        17 => ty::CHAR,
        _ => ty::STR,
    }
}

impl Chk<'_> {
    pub fn const_usize(&mut self, n: u64) -> u32 {
        self.s.tcx.intern_list(&[ck::VALUE, Self::usize_ty(), n as u32, (n >> 32) as u32])
    }

    /// The generic arguments written in a path segment (`None` for `_`), skipping lifetimes. A const argument (a
    /// literal, a const item or a const parameter, also written like a type path) is a tagged const.
    pub fn seg_args(&mut self, bi: usize, seg: u32) -> Option<Vec<Option<u32>>> {
        let b = self.bodies[bi];
        let mut out = vec![];
        for c in b.children(seg) {
            match b.kind[c as usize] {
                k::LIFETIME => {}
                k::TY_PATH if self.is_const_path(bi, c) => {
                    let r = res::payload(b.res[c as usize]);
                    out.push(Some(CONST_TAG | self.const_of_def(r)));
                }
                kd if (k::TY_PATH..=k::TY_TYPEOF).contains(&kd) => {
                    out.push(if kd == k::TY_INFER { None } else { Some(self.lower_ty(bi, c)) });
                }
                k::CONST_ARG => {
                    let l = self.len_const(bi, c);
                    let known = self.s.tcx.list(l).first().is_some_and(|&x| x != ck::ERROR);
                    if known {
                        out.push(Some(CONST_TAG | l));
                    } else if let Some(e) = b.children(c).next() {
                        // `{ N - 16 }`: an anonymous const of this body, evaluated by lowering.
                        let owner = self.bi[bi].def;
                        out.push(Some(CONST_TAG | self.s.tcx.intern_list(&[ck::UNEVAL, owner, 0, 2 | e << 2])));
                    } else {
                        out.push(None);
                    }
                }
                // A trait bound's bindings (`dyn Future<Output = T>`, a bare `Iterator<Item = T>`) are its caller's
                // (`lower_dyn`).
                k::ASSOC_BINDING if self.is_trait_holder(bi, b.parent[seg as usize]) => {}
                k::ASSOC_BINDING => {
                    self.unsupported(bi, "associated binding");
                }
                _ => {}
            }
        }
        Some(out)
    }

    /// Arguments of an ADT or alias `def` from explicit ones; missing ones take their default, else a fresh variable.
    pub fn complete_args(&mut self, def: u32, given: &[Option<u32>], infer_missing: bool) -> Vec<u32> {
        let n = self.w.gen_total[def as usize] as usize;
        if n == 0 {
            return Vec::new();
        }
        if given.is_empty() && infer_missing {
            return self.fresh_args(def);
        }
        let mut args: Vec<u32> = Vec::with_capacity(n);
        for i in 0..n {
            let is_const = self.is_const_arg(def, i);
            let a = match given.get(i).copied().flatten() {
                Some(t) => t,
                None if given.get(i).is_some() => {
                    if is_const {
                        self.fresh_const()
                    } else {
                        self.fresh()
                    }
                }
                None => {
                    // The parameter of index `i` (a trait's own parameters come after `Self`).
                    let pd = self
                        .f
                        .param_defs
                        .get(&def)
                        .and_then(|v| v.iter().find(|&&d| self.f.param_index.get(&d) == Some(&(i as u32))))
                        .copied();
                    match pd.and_then(|d| self.f.param_default.get(&d).copied()) {
                        Some(dt)
                            if (!infer_missing || !given.is_empty())
                                && !(dt & CONST_TAG != 0 && self.s.tcx.list(dt & !CONST_TAG)[0] == ck::ERROR) =>
                        {
                            self.s.tcx.subst(dt, &args)
                        }
                        _ if is_const => self.fresh_const(),
                        _ => self.fresh(),
                    }
                }
            };
            args.push(a);
        }
        args
    }

    pub fn lower_ty(&mut self, bi: usize, n: u32) -> u32 {
        let b = self.bodies[bi];
        let kd = b.kind[n as usize];
        match kd {
            k::TY_PAREN => b.children(n).next().map_or(ty::ERROR, |c| self.lower_ty(bi, c)),
            k::TY_NEVER => ty::NEVER,
            k::TY_INFER => self.fresh(),
            k::TY_REF => {
                let inner = b.children(n).find(|&c| b.kind[c as usize] != k::LIFETIME).unwrap();
                let t = self.lower_ty(bi, inner);
                let r = self.ref_(t, b.fl(n) & k::F_PTR_MUT != 0);
                if b.fl(n) & k::F_TY_PIN != 0 { self.pin_(r) } else { r }
            }
            k::TY_PTR => {
                let inner = b.children(n).next().unwrap();
                let t = self.lower_ty(bi, inner);
                let m = b.fl(n) & k::F_PTR_MUT != 0;
                self.mk(if m { tk::PTR_MUT } else { tk::PTR_CONST }, t, 0)
            }
            k::TY_SLICE => {
                let t = self.lower_ty(bi, b.children(n).next().unwrap());
                self.mk(tk::SLICE, t, 0)
            }
            k::TY_TUPLE => {
                let mut stack = [0u32; 8];
                let mut heap = Vec::new();
                let mut len = 0usize;
                for c in b.children(n) {
                    let lt = self.lower_ty(bi, c);
                    if len < 8 {
                        stack[len] = lt;
                    } else {
                        if len == 8 {
                            heap.extend_from_slice(&stack);
                        }
                        heap.push(lt);
                    }
                    len += 1;
                }
                if len <= 8 { self.tuple(&stack[..len]) } else { self.tuple(&heap) }
            }
            k::TY_ARRAY => {
                let mut it = b.children(n);
                let c0 = it.next().unwrap();
                let c1 = it.next();
                let t = self.lower_ty(bi, c0);
                let c = match c1 {
                    Some(l) => {
                        let c = self.len_const(bi, l);
                        let expr = (b.kind[l as usize] == k::ARRAY_LEN).then(|| b.children(l).next()).flatten();
                        let is_err = self.s.tcx.list(c).first().is_none_or(|&x| x == ck::ERROR);
                        if let Some(e) = expr
                            && (is_err || b.kind[e as usize] == k::E_INFER)
                        {
                            let g = (self.bi[bi].base + e) as usize;
                            if let Some(&et) = self.ty.get(g)
                                && et != concorde_ty::consts::UNSET
                            {
                                self.unify(et, Self::usize_ty());
                            }
                            if is_err {
                                let owner = self.bi[bi].def;
                                self.s.tcx.intern_list(&[ck::UNEVAL, owner, 0, 2 | e << 2])
                            } else {
                                c
                            }
                        } else {
                            c
                        }
                    }
                    None => self.s.tcx.intern_list(&[ck::ERROR, 0, 0, 0]),
                };
                self.mk(tk::ARRAY, t, c)
            }
            k::TY_PATH => self.lower_path_ty(bi, n),
            k::TY_MACRO => self.field_of_ty(bi, n),
            k::TY_DYN => self.lower_dyn(bi, n),
            k::TY_FN => {
                // A `#[rustc_splat]` parameter (an attribute before its type) marks the header (`fnh::SPLAT_SHIFT`).
                let mut hdr = 0u32;
                let mut kids = vec![];
                let mut splat_next = false;
                for c in b.children(n) {
                    let kc = b.kind[c as usize];
                    if kc == k::ATTR {
                        splat_next |=
                            self.f.syms.get(b.payload[c as usize] as usize).is_some_and(|s| s == "rustc_splat");
                    } else if (k::TY_PATH..=k::TY_TYPEOF).contains(&kc) {
                        if splat_next && kids.len() < 0x3F {
                            hdr = (kids.len() as u32 + 1) << concorde_ty::consts::fnh::SPLAT_SHIFT;
                        }
                        splat_next = false;
                        kids.push(c);
                    }
                }
                // `unsafe`, `extern "ABI"` (bare `extern` is "C") and a C-variadic `...`, as the header kernels write
                // them (`leaf.metal`, `sig_header`).
                let fl = b.fl(n);
                if fl & k::F_UNSAFE != 0 {
                    hdr |= concorde_ty::consts::fnh::UNSAFE;
                }
                if fl & k::F_EXTERN != 0 {
                    let abi = b
                        .children(n)
                        .find(|&c| b.kind[c as usize] == k::ABI)
                        .map(|c| b.litval[c as usize])
                        .filter(|&v| v != 0)
                        .map_or(1, |v| v as u32 - 1);
                    hdr |= abi << concorde_ty::consts::fnh::ABI_SHIFT;
                }
                if fl & k::F_VARIADIC != 0 {
                    hdr |= concorde_ty::consts::fnh::VARIADIC;
                }
                let tys: Vec<u32> = kids.into_iter().map(|c| self.lower_ty(bi, c)).collect();
                let mut l = vec![hdr];
                let has_ret = b.fl(n) & k::F_HAS_RET != 0;
                let (ins, out) =
                    if has_ret { (&tys[..tys.len() - 1], tys[tys.len() - 1]) } else { (&tys[..], ty::UNIT) };
                l.extend_from_slice(ins);
                l.push(out);
                let lid = self.s.tcx.intern_list(&l);
                // Which regions are bound by the pointer's own `for<..>` (or elided in its inputs): `b`.
                let sig = self.binder_sig(bi, n);
                self.mk(tk::FN_PTR, lid, sig)
            }
            _ => {
                self.unsupported(bi, "type kind");
                ty::ERROR
            }
        }
    }

    /// `field_of!(T, f)` / `field_of!(Enum, V.f)` (the only `TY_MACRO` the flattener keeps; its field path in
    /// `payload` and `litval`): `FieldRepresentingType<T, VARIANT, FIELD>`, the variant and field found by name or
    /// tuple index (docs/TYPES.md rule 520).
    fn field_of_ty(&mut self, bi: usize, n: u32) -> u32 {
        use concorde_ty::solve_cpu::consts::lk;
        let b = self.bodies[bi];
        let Some(c) = b.children(n).next() else { return ty::ERROR };
        let base = self.lower_ty(bi, c);
        let (f, v) = (b.payload[n as usize], b.litval[n as usize]);
        // A member's index: its tuple index, or the position of the def named so in `defs`.
        let index = |ck: &Self, defs: Option<&Vec<u32>>, m: u32| -> Option<u32> {
            if m == crate::ast::NONE {
                return None;
            }
            if m & crate::ast::FIELD_INDEX != 0 {
                return Some(m & !crate::ast::FIELD_INDEX);
            }
            defs?.iter().position(|&d| ck.f.names.get(d as usize) == Some(&m)).map(|p| p as u32)
        };
        let st = self.shallow(base);
        let e = self.ent(st);
        let found = match e[0] {
            tk::TUPLE if v == u64::MAX => index(self, None, f).map(|fi| (0, fi)),
            tk::ADT => match self.f.variants.get(&e[1]) {
                Some(vs) if v != u64::MAX => index(self, Some(vs), v as u32)
                    .and_then(|vi| Some((vi, index(self, self.f.fields.get(vs.get(vi as usize)?), f)?))),
                None if v == u64::MAX => index(self, self.f.fields.get(&e[1]), f).map(|fi| (0, fi)),
                _ => None,
            },
            _ => None,
        };
        let frt = self.w.lang_def[lk::FRT as usize - 1];
        match found {
            Some((vi, fi)) if frt != concorde_ty::consts::NONE => {
                let u32_ty = ty::UINT0 + 2;
                let vc = CONST_TAG | self.s.tcx.intern_list(&[ck::VALUE, u32_ty, vi, 0]);
                let fc = CONST_TAG | self.s.tcx.intern_list(&[ck::VALUE, u32_ty, fi, 0]);
                self.adt(frt, &[base, vc, fc])
            }
            _ => {
                self.unsupported(bi, "field_of! of this container or field");
                ty::ERROR
            }
        }
    }

    /// The const of an array length or const generic argument: a literal (int, negative int, char, bool), primitive
    /// integer assoc const (`usize::MAX`, `i8::MIN`, `u32::BITS`), simple integer arithmetic, a const parameter, a
    /// const item (`[UNEVAL, def, args, 1]`, evaluated by lowering), else the error const.
    pub fn len_const(&mut self, bi: usize, l: u32) -> u32 {
        let b = self.bodies[bi];
        let mut e =
            if matches!(b.kind[l as usize], k::ARRAY_LEN | k::CONST_ARG) { b.children(l).next() } else { Some(l) };
        // `{ 4 }`, `{ false }`, `{ MIN_YEAR }`, `{ usize::MAX }`: strip one pair of braces, matching `const_leaf`.
        if let Some(x) = e
            && b.kind[x as usize] == k::E_BLOCK
            && b.fl(x) == 0
            && let [s] = b.kid_list(x)[..]
            && b.kind[s as usize] == k::STMT_EXPR
            && let [c] = b.kid_list(s)[..]
        {
            e = Some(c);
        }
        if let Some(e) = e {
            if let Some(n) = self.eval_const_int(bi, e, 0) {
                // Keep the cast type constraint if folding removes the anonymous const body.
                if b.kind[e as usize] == k::E_CAST
                    && let Some(ty) = b.children(e).last()
                {
                    let actual = prim_ty(res::payload(b.res[ty as usize]));
                    if let Some(expected) = self.const_expected_ty(bi, l)
                        && expected != actual
                    {
                        self.type_err(bi, crate::errors::ek::MISMATCH, self.g(bi, e), expected, actual);
                    }
                }
                return self.const_usize(n);
            }
            if let Some([w0, w1, w2, w3]) = self.eval_const_int_128(bi, e) {
                return self.s.tcx.intern_list(&[ck::VALUE, ty::UINT0 + 4, w0, w1, w2, w3]);
            }
            // `[u8; _]`, `[0; _]`, `Foo::<_>` (`generic_arg_infer`): a const variable, decided like any other.
            if matches!(b.kind[e as usize], k::E_INFER | k::TY_INFER) {
                return self.fresh_const() & !CONST_TAG;
            }
            // `true` / `false` as the header lowering writes them (`const_leaf`): impls told apart by a bool argument
            // (quote's `HasIterator<false> | HasIterator<true>`) select by it.
            if b.kind[e as usize] == k::E_LIT && b.lit[e as usize] == crate::ast::lit::BOOL {
                let v = self.bodies[bi].litval[e as usize] as u32;
                return self.s.tcx.intern_list(&[ck::VALUE, concorde_ty::consts::ty::BOOL, v, 0]);
            }
            if matches!(b.kind[e as usize], k::E_PATH | k::TY_PATH) && self.is_const_path(bi, e) {
                return self.const_of_def(res::payload(b.res[e as usize]));
            }
        }
        self.s.tcx.intern_list(&[ck::ERROR, 0, 0, 0])
    }

    fn const_expected_ty(&self, bi: usize, l: u32) -> Option<u32> {
        let b = self.bodies[bi];
        match b.kind[l as usize] {
            k::ARRAY_LEN => Some(Self::usize_ty()),
            k::CONST_ARG => {
                let seg = b.parent[l as usize];
                let path = b.parent[seg as usize];
                if path == NONE || res::class(b.res[path as usize]) != res::DEF {
                    return None;
                }
                let owner = self.adt_of(res::payload(b.res[path as usize]));
                let i = b.children(seg).take_while(|&c| c != l).filter(|&c| b.kind[c as usize] != k::LIFETIME).count();
                self.f.const_arg_ty(owner, i)
            }
            _ => None,
        }
    }

    /// A trait bound, or a type path that names a trait (a bare trait object).
    fn is_trait_holder(&self, bi: usize, n: u32) -> bool {
        let b = self.bodies[bi];
        match b.kind[n as usize] {
            k::TRAIT_BOUND => true,
            k::TY_PATH => {
                let r = b.res[n as usize];
                res::class(r) == res::DEF && self.w.kind(res::payload(r)) == dk::TRAIT
            }
            _ => false,
        }
    }

    /// A type path that names a const item or a const parameter (a const generic argument).
    fn is_const_path(&self, bi: usize, n: u32) -> bool {
        let b = self.bodies[bi];
        let r = b.res[n as usize];
        res::class(r) == res::DEF && b.rest[n as usize] & 0xFF == 0 && {
            let d = res::payload(r);
            self.w.kind(d) == dk::CONST_PARAM || (self.w.kind(d) == dk::CONST && self.w.gen_total[d as usize] == 0)
        }
    }

    /// The const a const item or const parameter stands for.
    fn const_of_def(&mut self, d: u32) -> u32 {
        if self.w.kind(d) == dk::CONST_PARAM {
            let idx = self.f.param_index.get(&d).copied().unwrap_or(0);
            self.s.tcx.intern_list(&[ck::PARAM, idx, self.w.defs[d as usize].name, 0])
        } else {
            self.s.tcx.intern_list(&[ck::UNEVAL, d, 0, 1])
        }
    }

    fn prim_int_const(prim: u32, item: &str) -> Option<u64> {
        if prim >= 12 {
            return None;
        }
        let signed = prim < 6;
        let bits: u32 = match prim % 6 {
            0 => 8,
            1 => 16,
            2 => 32,
            3 | 5 => 64,
            _ => 128,
        };
        match item {
            "BITS" => Some(bits as u64),
            "MIN" if !signed => Some(0),
            "MIN" if bits <= 64 => Some(0u64.wrapping_sub(1u64 << (bits - 1))),
            "MAX" if bits <= 64 => Some(if signed {
                (1u64 << (bits - 1)) - 1
            } else if bits == 64 {
                u64::MAX
            } else {
                (1u64 << bits) - 1
            }),
            _ => None,
        }
    }

    /// Evaluates a simple integer/char const expression in a body (matching `concorde-ty`'s `const_leaf` encoding).
    fn eval_const_int(&self, bi: usize, l: u32, depth: u8) -> Option<u64> {
        if depth > 16 {
            return None;
        }
        let b = self.bodies[bi];
        let e = if b.kind[l as usize] == k::ARRAY_LEN { b.children(l).next()? } else { l };
        match b.kind[e as usize] {
            k::E_PAREN => self.eval_const_int(bi, b.children(e).next()?, depth + 1),
            k::E_BLOCK => {
                if b.fl(e) == 0
                    && let [s] = b.kid_list(e)[..]
                    && b.kind[s as usize] == k::STMT_EXPR
                    && let [c] = b.kid_list(s)[..]
                {
                    self.eval_const_int(bi, c, depth + 1)
                } else {
                    None
                }
            }
            k::E_LIT => match b.lit[e as usize] {
                crate::ast::lit::INT => self.int_value(bi, e),
                crate::ast::lit::CHAR | crate::ast::lit::BYTE => Some(b.litval[e as usize]),
                _ => None,
            },
            k::E_UNARY => {
                let c = b.children(e).next()?;
                let v = self.eval_const_int(bi, c, depth + 1)?;
                match b.fl(e) & 3 {
                    k::U_NEG => Some(0u64.wrapping_sub(v)),
                    k::U_NOT => Some(!v),
                    _ => None,
                }
            }
            k::E_BINARY => {
                let kids = b.kid_list(e);
                if kids.len() != 2 {
                    return None;
                }
                let (lv, rv) =
                    (self.eval_const_int(bi, kids[0], depth + 1)?, self.eval_const_int(bi, kids[1], depth + 1)?);
                match b.fl(e) & 31 {
                    k::B_ADD => Some(lv.wrapping_add(rv)),
                    k::B_SUB => Some(lv.wrapping_sub(rv)),
                    k::B_MUL => Some(lv.wrapping_mul(rv)),
                    k::B_DIV if rv != 0 && lv <= i64::MAX as u64 && rv <= i64::MAX as u64 => Some(lv / rv),
                    k::B_REM if rv != 0 && lv <= i64::MAX as u64 && rv <= i64::MAX as u64 => Some(lv % rv),
                    k::B_SHL if rv < 64 => Some(lv.wrapping_shl(rv as u32)),
                    k::B_SHR if rv < 64 && lv <= i64::MAX as u64 => Some(lv.wrapping_shr(rv as u32)),
                    k::B_BITAND => Some(lv & rv),
                    k::B_BITXOR => Some(lv ^ rv),
                    k::B_BITOR => Some(lv | rv),
                    _ => None,
                }
            }
            k::E_PATH | k::TY_PATH if b.rest[e as usize] & 0xFF == 1 => {
                let (prim, item) = self.prim_assoc_path(bi, e)?;
                Self::prim_int_const(prim, item)
            }
            k::E_CAST => {
                let [path, ty] = b.kid_list(e)[..] else { return None };
                let (r, t) = (b.res[path as usize], b.res[ty as usize]);
                if b.kind[path as usize] != k::E_PATH || res::class(r) != res::DEF || res::class(t) != res::PRIM {
                    return None;
                }
                let variant = res::payload(r);
                if self.w.kind(variant) != dk::VARIANT || b.rest[path as usize] & 0xFF != 0 {
                    return None;
                }
                let seg = b.children(ty).last()?;
                let target = self.f.syms.get(b.payload[seg as usize] as usize)?;
                self.f.variant_cast(self.w.parent(variant), self.f.names[variant as usize], target)
            }
            k::E_CALL => self.eval_const_call(bi, e),
            _ => None,
        }
    }

    /// Evaluates known const-fn calls inside const-generic arguments (e.g. `objc2::__macro_helpers::method_family`).
    fn eval_const_call(&self, bi: usize, e: u32) -> Option<u64> {
        let b = self.bodies[bi];
        let kids = b.kid_list(e);
        if kids.len() != 2 {
            return None;
        }
        let callee = b.unparen(kids[0]);
        if b.kind[callee as usize] != k::E_PATH || b.rest[callee as usize] & 0xFF != 0 {
            return None;
        }
        let r = b.res[callee as usize];
        if res::class(r) != res::DEF {
            return None;
        }
        let d = res::payload(r);
        if self.w.kind(d) != dk::FN {
            return None;
        }
        let name = |id: u32| self.f.syms.get(self.w.defs.get(id as usize)?.name as usize).map(String::as_str);
        if name(d) != Some("method_family") {
            return None;
        }
        let p = self.w.parent(d);
        let gp = if p != NONE { self.w.parent(p) } else { NONE };
        let cr = if gp != NONE { self.w.parent(gp) } else { NONE };
        if name(p) != Some("method_family")
            || name(gp) != Some("__macro_helpers")
            || cr == NONE
            || self.w.parent(cr) != NONE
            || name(cr) != Some("objc2")
        {
            return None;
        }
        let arg = b.unparen(kids[1]);
        if b.kind[arg as usize] != k::E_LIT || b.lit[arg as usize] != crate::ast::lit::STR {
            return None;
        }
        let v = b.litval[arg as usize];
        let (off, len) = ((v >> 32) as usize, v as u32 as usize);
        let bytes = b.lits.get(off..off + len)?;
        Some(Self::objc_method_family(bytes))
    }

    /// Clang ARC selector-family classification matching `objc2::__macro_helpers::method_family`.
    fn objc_method_family(mut sel: &[u8]) -> u64 {
        while let [b'_', rest @ ..] = sel {
            sel = rest;
        }
        const FAMS: &[&[u8]] = &[b"new", b"alloc", b"init", b"copy", b"mutableCopy"];
        FAMS.iter()
            .position(|fam| sel.strip_prefix(*fam).is_some_and(|r| r.first().is_none_or(|c| !c.is_ascii_lowercase())))
            .map_or(6, |i| i as u64 + 1)
    }

    fn prim_assoc_path(&self, bi: usize, e: u32) -> Option<(u32, &str)> {
        let b = self.bodies[bi];
        if !matches!(b.kind[e as usize], k::E_PATH | k::TY_PATH) || b.rest[e as usize] & 0xFF != 1 {
            return None;
        }
        let prim = if b.fl(e) & k::F_QSELF != 0 {
            let q = b.children(e).next()?;
            (b.kind[q as usize] == k::TY_PATH && res::class(b.res[q as usize]) == res::PRIM)
                .then(|| res::payload(b.res[q as usize]))?
        } else if res::class(b.res[e as usize]) == res::PRIM {
            res::payload(b.res[e as usize])
        } else {
            return None;
        };
        let seg = b.children(e).filter(|&c| b.kind[c as usize] == k::PATH_SEG).last()?;
        let item = self.f.syms.get(b.payload[seg as usize] as usize)?;
        Some((prim, item))
    }

    /// 128-bit `<u128|i128>::{MAX, MIN}` (with optional unary `-`), matching `concorde-ty`'s 6-word `ck::VALUE`.
    fn eval_const_int_128(&self, bi: usize, mut e: u32) -> Option<[u32; 4]> {
        let b = self.bodies[bi];
        while b.kind[e as usize] == k::E_PAREN {
            e = b.children(e).next()?;
        }
        let mut neg = false;
        if b.kind[e as usize] == k::E_UNARY && b.fl(e) & 3 == k::U_NEG {
            neg = true;
            e = b.children(e).next()?;
            while b.kind[e as usize] == k::E_PAREN {
                e = b.children(e).next()?;
            }
        }
        let (prim, item) = self.prim_assoc_path(bi, e)?;
        let v: u128 = match (prim, item, neg) {
            (10, "MAX", false) => u128::MAX,
            (4, "MAX", false) => i128::MAX as u128,
            (4, "MAX", true) => (-i128::MAX) as u128,
            (4, "MIN", false) => i128::MIN as u128,
            _ => return None,
        };
        Some([v as u32, (v >> 32) as u32, (v >> 64) as u32, (v >> 96) as u32])
    }

    pub fn lower_path_ty(&mut self, bi: usize, n: u32) -> u32 {
        let b = self.bodies[bi];
        let (r, rest) = (b.res[n as usize], b.rest[n as usize] & 0xFF);
        if b.fl(n) & k::F_QSELF != 0 || rest != 0 {
            return self.lower_assoc_path(bi, n);
        }
        if r == 0 {
            self.unsupported(bi, "type-relative or unresolved type path");
            return ty::ERROR;
        }
        let segs: Vec<u32> = b.children(n).filter(|&c| b.kind[c as usize] == k::PATH_SEG).collect();
        let last = *segs.last().unwrap();
        match res::class(r) {
            res::PRIM => prim_ty(res::payload(r)),
            res::SELF_TY_PARAM => ty::SELF_PARAM,
            res::SELF_TY_ALIAS => {
                let d = res::payload(r);
                if self.w.kind(d) == dk::IMPL {
                    self.w.ty_of[d as usize]
                } else if matches!(self.w.kind(d), dk::STRUCT | dk::ENUM | dk::UNION) {
                    // `Self` in the type's own definition: the type over its own parameters.
                    let args = self.identity_args(d);
                    self.adt(d, &args)
                } else {
                    self.unsupported(bi, "Self of an ADT definition");
                    ty::ERROR
                }
            }
            res::DEF => {
                let d = res::payload(r);
                match self.w.kind(d) {
                    dk::TY_PARAM => {
                        let idx = self.f.param_index.get(&d).copied().unwrap_or(0);
                        self.mk(tk::PARAM, idx, self.w.defs[d as usize].name)
                    }
                    dk::STRUCT | dk::ENUM | dk::UNION | dk::TY_ALIAS => {
                        let given = self.seg_args(bi, last).unwrap_or_default();
                        let args = self.complete_args(d, &given, false);
                        if self.w.kind(d) != dk::TY_ALIAS {
                            self.adt(d, &args)
                        } else {
                            let t = self.s.tcx.subst(self.w.ty_of[d as usize], &args);
                            // Normalize concrete projection aliases; leave parametric ones rigid.
                            let fl = self.s.tcx.arg_flags(t);
                            if fl & concorde_ty::consts::tf::HAS_PROJ != 0 && fl & concorde_ty::consts::tf::HAS_PARAM == 0 {
                                self.norm_aliases(bi, t)
                            } else {
                                t
                            }
                        }
                    }
                    // An `extern` type (`VTable` behind `DynMetadata`): the foreign type, as the header lowering makes it.
                    dk::FOREIGN_TY => self.mk(tk::FOREIGN, d, 0),
                    dk::TRAIT => self.lower_bare_dyn(bi, n, d),
                    _ => {
                        self.unsupported(bi, "type path to a non-type");
                        ty::ERROR
                    }
                }
            }
            _ => {
                self.unsupported(bi, "type path");
                ty::ERROR
            }
        }
    }
}
