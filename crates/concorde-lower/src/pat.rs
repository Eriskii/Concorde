//! Patterns: tests (jump to a failure block on mismatch) and bindings.

use crate::R;
use crate::fx::{Base, Fx, Pl};
use concorde_check::ast::k;
use concorde_codegen::ir::{Block, Slot};
use concorde_codegen::opcodes::*;
use concorde_resolve::consts::{dk, res};
use concorde_ty::consts::tk;

/// What owns the matched value: moving a droppable binding out of it clears its drop flag.
#[derive(Clone, Copy, Debug)]
pub enum Origin {
    Local(u32),
    Flag(Slot),
}

impl Fx<'_, '_, '_> {
    pub fn scrutinee_origin(&mut self, n: u32) -> Option<Origin> {
        let mut c = n;
        loop {
            match self.nk(c) {
                k::E_PAREN | k::E_FIELD | k::E_TUPLE_FIELD => c = self.kids(c)[0],
                k::E_PATH => {
                    let r = self.tb.body.res[c as usize];
                    return (res::class(r) == res::LOCAL && self.lflag.contains_key(&res::payload(r)))
                        .then(|| Origin::Local(res::payload(r)));
                }
                _ => return None,
            }
        }
    }

    pub fn temp_origin(&self, mark: usize) -> Option<Origin> {
        (self.temps.len() > mark).then(|| Origin::Flag(self.temps[mark].flag))
    }

    pub fn clear_origin(&mut self, o: Option<Origin>) {
        let f = match o {
            Some(Origin::Local(v)) => self.lflag.get(&v).copied(),
            Some(Origin::Flag(f)) => Some(f),
            None => None,
        };
        if let Some(f) = f {
            let z = self.konst(TY_I8, 0);
            self.b.copy(TY_I8, f, z);
        }
    }

    pub fn peel(&mut self, pat: u32, mut pl: Pl, mut ty: u32) -> R<(Pl, u32)> {
        for _ in 0..self.tb.padj.get(&pat).copied().unwrap_or(0) {
            let pt = self.cx.pointee(ty).ok_or("pattern peels a non-reference")?;
            let tl = self.tl(ty)?;
            let v = self.load_v(pl, &tl);
            let (d, m) = self.ptr_parts(v, ty)?;
            pl = Pl { b: Base::Ptr(d), off: 0, meta: m };
            ty = pt;
        }
        Ok((pl, ty))
    }

    /// The variant a constructor-like pattern node names (its path child's resolution, or the node's own).
    pub fn pat_def(&self, pat: u32) -> Option<u32> {
        let path = if matches!(self.nk(pat), k::PAT_PATH | k::PAT_IDENT) { pat } else { self.kids(pat)[0] };
        // A type-relative path (`Self::CONST`) or `Self { .. }` names what the checker resolved it to.
        let r = self.tb.body.res[path as usize];
        if self.tb.body.rest[path as usize] & 0xFF != 0 || matches!(res::class(r), res::SELF_TY_ALIAS | res::SELF_CTOR)
        {
            return self.tb.callee.get(&path).map(|c| c.0);
        }
        let r = self.tb.body.res[path as usize];
        match res::class(r) {
            res::DEF => Some(res::payload(r)),
            _ => None,
        }
    }

    pub fn test_variant(&mut self, pl: Pl, ty: u32, vi: usize, fail: Block) -> R<()> {
        let tl = self.tl(ty)?;
        if !matches!(tl.l.variants, concorde_layout::data::Variants::Multiple { .. }) {
            return Ok(());
        }
        let idx = self.variant_index(pl, ty)?;
        let c = self.konst(TY_I64, vi as u64);
        self.b.jmp_cmp(OP_JMP_NE, TY_I64, idx, c, fail);
        Ok(())
    }

    /// The field patterns of a tuple-struct pattern: all children after its path (a field pattern can itself be a
    /// path, `Some(Align::Left)`).
    pub fn sub_pats(&self, pat: u32) -> Vec<u32> {
        let kids = self.kids(pat);
        match kids.first() {
            Some(&p) if self.nk(p) == k::PAT_PATH => kids[1..].to_vec(),
            _ => kids,
        }
    }

    /// `(pattern, field index)` pairs of a positional pattern list with an optional `..` among them.
    pub fn positional(&self, pats: &[u32], nfields: usize) -> Vec<(u32, usize)> {
        let rest = pats.iter().position(|&p| self.nk(p) == k::PAT_REST);
        let mut out = vec![];
        for (i, &p) in pats.iter().enumerate() {
            match rest {
                Some(r) if i == r => {}
                Some(r) if i > r => out.push((p, nfields - (pats.len() - i))),
                _ => out.push((p, i)),
            }
        }
        out
    }

    pub fn struct_fields(&mut self, pat: u32, def: u32) -> Vec<(u32, usize)> {
        let fields = self.cx.f.fields.get(&def).cloned().unwrap_or_default();
        let mut out = vec![];
        for c in self.kids(pat) {
            if self.nk(c) == k::PAT_FIELD {
                let name = self.tb.body.payload[c as usize];
                if let Some(fi) = fields.iter().position(|&f| self.cx.w.defs[f as usize].name == name) {
                    out.push((c, fi));
                }
            }
        }
        out
    }

    pub fn test_pat(&mut self, pat: u32, pl: Pl, ty: u32, fail: Block) -> R<()> {
        let (pl, ty) = self.peel(pat, pl, ty)?;
        // A scrutinee of type `!` (`match return 1 { 2 => .. }`) is never reached.
        if self.cx.tkind(ty) == tk::NEVER {
            return Ok(());
        }
        match self.nk(pat) {
            k::PAT_WILD | k::PAT_REST => Ok(()),
            k::PAT_PAREN => self.test_pat(self.kids(pat)[0], pl, ty, fail),
            k::PAT_IDENT => {
                if self.tb.body.res[pat as usize] != 0 {
                    return self.test_path_pat(pat, pl, ty, fail);
                }
                match self.kids(pat).first() {
                    Some(&sub) if self.fl(pat) & k::F_HAS_SUB != 0 => self.test_pat(sub, pl, ty, fail),
                    _ => Ok(()),
                }
            }
            k::PAT_PATH => self.test_path_pat(pat, pl, ty, fail),
            k::PAT_LIT => self.test_lit(pat, pl, ty, fail),
            k::PAT_RANGE => self.test_range(pat, pl, ty, fail),
            k::PAT_REF => {
                let pt = self.cx.pointee(ty).ok_or("`&` pattern on a non-reference")?;
                let tl = self.tl(ty)?;
                let v = self.load_v(pl, &tl);
                let (d, m) = self.ptr_parts(v, ty)?;
                self.test_pat(self.kids(pat)[0], Pl { b: Base::Ptr(d), off: 0, meta: m }, pt, fail)
            }
            k::PAT_TUPLE => {
                let tys = self.field_tys(ty, 0)?;
                let pats = self.kids(pat);
                for (p, fi) in self.positional(&pats, tys.len()) {
                    let fp = self.field_pl(pl, ty, 0, fi)?;
                    self.test_pat(p, fp, tys[fi], fail)?;
                }
                Ok(())
            }
            k::PAT_TUPLE_STRUCT => {
                let def = self.pat_def(pat).ok_or("tuple-struct pattern path")?;
                let vi = self.variant_of_def(def);
                self.test_variant(pl, ty, vi, fail)?;
                let tys = self.field_tys(ty, vi)?;
                let pats = self.sub_pats(pat);
                for (p, fi) in self.positional(&pats, tys.len()) {
                    let fp = self.field_pl(pl, ty, vi, fi)?;
                    self.test_pat(p, fp, tys[fi], fail)?;
                }
                Ok(())
            }
            k::PAT_STRUCT => {
                let def = self.pat_def(pat).unwrap_or_else(|| self.cx.ent(ty)[1]);
                let vi = self.variant_of_def(def);
                self.test_variant(pl, ty, vi, fail)?;
                let tys = self.field_tys(ty, vi)?;
                for (c, fi) in self.struct_fields(pat, def) {
                    let fp = self.field_pl(pl, ty, vi, fi)?;
                    if self.fl(c) & k::F_SHORTHAND == 0 {
                        self.test_pat(self.kids(c)[0], fp, tys[fi], fail)?;
                    }
                }
                Ok(())
            }
            k::PAT_SLICE => self.test_slice(pat, pl, ty, fail),
            k::PAT_BOX => {
                let (bp, inner) = self.box_deref(pl, ty)?;
                self.test_pat(self.kids(pat)[0], bp, inner, fail)
            }
            k::PAT_OR => {
                let alts = self.kids(pat);
                let ok = self.b.new_block();
                for (i, &a) in alts.iter().enumerate() {
                    if i + 1 == alts.len() {
                        self.test_pat(a, pl, ty, fail)?;
                        self.bind_pat(a, pl, ty, None)?;
                        break;
                    }
                    let next = self.b.new_block();
                    self.test_pat(a, pl, ty, next)?;
                    self.bind_pat(a, pl, ty, None)?;
                    self.goto(ok);
                    self.b.place(next);
                }
                self.enter(ok);
                Ok(())
            }
            kd => Err(format!("unsupported pattern {}", concorde_check::ast::k::kind_name(kd))),
        }
    }

    fn test_path_pat(&mut self, pat: u32, pl: Pl, ty: u32, fail: Block) -> R<()> {
        let def = self.pat_def(pat).ok_or("path pattern")?;
        match self.cx.w.kind(def) {
            dk::VARIANT | dk::STRUCT => {
                let vi = self.variant_of_def(def);
                self.test_variant(pl, ty, vi, fail)
            }
            dk::CONST | dk::ASSOC_CONST => {
                let tl = self.tl(ty)?;
                let v = self.const_value(def, pat, ty)?;
                match tl.sc {
                    // Integers, `char`, `bool`, raw and fn pointers: the bits; floats: `==`.
                    Some(sty) if !matches!(self.cx.tkind(ty), tk::REF | tk::REF_MUT) => {
                        let c = self.sc(v, sty)?;
                        let a = self.ld(pl, sty);
                        if sty == TY_F32 || sty == TY_F64 {
                            let eq = self.tmp(TY_I8);
                            self.b.bin(OP_FCMP_EQ, sty, eq, a, c);
                            self.b.jmp_z(eq, fail);
                        } else {
                            self.b.jmp_cmp(OP_JMP_NE, sty, a, c, fail);
                        }
                        Ok(())
                    }
                    // Aggregates and references: rustc turns a structural-match constant into a pattern of its value
                    // (references compared by what they point to, `&str` and slices by contents), which for such
                    // types (derived `PartialEq`) is what `PartialEq::eq` computes.
                    _ => self.test_eq_value(pl, ty, v, fail),
                }
            }
            kd => Err(format!("path pattern of def kind {kd}")),
        }
    }

    /// The value of a range bound: a literal, or a const (`..MAX_ONE_B`, `..=char::MAX`) evaluated at compile time.
    fn lit_slot(&mut self, pat: u32, sty: u8) -> R<Slot> {
        if self.nk(pat) == k::PAT_PATH {
            let r = self.tb.body.res[pat as usize];
            let (def, args) = match self.tb.callee.get(&pat).cloned() {
                Some((d, a)) => (d, a.iter().map(|&x| self.mono(x)).collect::<R<Vec<_>>>()?),
                None if concorde_resolve::consts::res::class(r) == concorde_resolve::consts::res::DEF => {
                    (concorde_resolve::consts::res::payload(r), vec![])
                }
                None => return Err("range pattern bound path".into()),
            };
            let bytes = self.cx.eval_const(def, &args)?;
            let mut b = [0u8; 8];
            b[..bytes.len().min(8)].copy_from_slice(&bytes[..bytes.len().min(8)]);
            return Ok(self.konst(sty, u64::from_le_bytes(b)));
        }
        let v = self.tb.body.litval[pat as usize];
        let v = if sty == TY_F32 { (f64::from_bits(v) as f32).to_bits() as u64 } else { v };
        Ok(self.konst(sty, v))
    }

    /// `PartialEq::eq(&place, &value)`, to `fail` when false.
    fn test_eq_value(&mut self, pl: Pl, ty: u32, v: crate::expr::V, fail: Block) -> R<()> {
        let tr = self.cx.sess.lang.ops[k::B_EQ as usize];
        let f = self.cx.trait_fn(tr, "eq")?;
        let tl = self.tl(ty)?;
        let cpl = self.v_place(v, &tl);
        let rt = self.ref_ty(ty, false);
        let (a, b) = (self.ptr_v(pl), self.ptr_v(cpl));
        let r = self.call_def(f, vec![ty, ty], vec![(a, rt), (b, rt)], concorde_ty::consts::ty::BOOL)?;
        let r = self.sc(r, TY_I8)?;
        self.b.jmp_z(r, fail);
        Ok(())
    }

    fn test_lit(&mut self, pat: u32, pl: Pl, ty: u32, fail: Block) -> R<()> {
        if self.cx.tkind(ty) == tk::REF && self.tb.body.lit[pat as usize] == concorde_check::ast::lit::STR {
            return self.test_str_lit(pat, pl, fail);
        }
        if self.tb.body.lit[pat as usize] == concorde_check::ast::lit::BYTESTR {
            return self.test_bytes_lit(pat, pl, ty, fail);
        }
        let tl = self.tl(ty)?;
        let sty = tl.sc.ok_or("literal pattern of a non-scalar")?;
        let c = self.lit_slot(pat, sty)?;
        let a = self.ld(pl, sty);
        if sty == TY_F32 || sty == TY_F64 {
            let eq = self.tmp(TY_I8);
            self.b.bin(OP_FCMP_EQ, sty, eq, a, c);
            self.b.jmp_z(eq, fail);
        } else {
            self.b.jmp_cmp(OP_JMP_NE, sty, a, c, fail);
        }
        Ok(())
    }

    /// A byte string literal pattern (`b"abc"`) against `[u8; N]`, `&[u8; N]`, `[u8]` or `&[u8]`: the length (for
    /// slices), then the bytes.
    fn test_bytes_lit(&mut self, pat: u32, pl: Pl, ty: u32, fail: Block) -> R<()> {
        let (place, t) = match self.cx.tkind(ty) {
            tk::REF | tk::REF_MUT => {
                let pt = self.cx.pointee(ty).ok_or("byte string pattern")?;
                let tl = self.tl(ty)?;
                let v = self.load_v(pl, &tl);
                let (d, m) = self.ptr_parts(v, ty)?;
                (Pl { b: crate::fx::Base::Ptr(d), off: 0, meta: m }, pt)
            }
            _ => (pl, ty),
        };
        let len = match self.cx.tkind(t) {
            tk::ARRAY => None,
            tk::SLICE => Some(place.meta.ok_or("byte string pattern against a slice without a length")?),
            _ => return Err(format!("byte string pattern against {}", self.cx.show(t))),
        };
        let d = self.addr(place);
        self.compare_bytes(pat, d, len, fail)
    }

    fn test_str_lit(&mut self, pat: u32, pl: Pl, fail: Block) -> R<()> {
        let (d, m) = self.load_fat(pl);
        self.compare_bytes(pat, d, Some(m), fail)
    }

    /// The bytes at `d` (`len` of them, when not known statically) equal the string literal `pat`'s, else to `fail`.
    fn compare_bytes(&mut self, pat: u32, d: Slot, len_slot: Option<Slot>, fail: Block) -> R<()> {
        let val = self.tb.body.litval[pat as usize];
        let (off, len) = ((val >> 32) as usize, (val & 0xFFFF_FFFF) as usize);
        let bytes = self.tb.body.lits[off..off + len].to_vec();
        let l = self.konst(TY_I64, len as u64);
        if let Some(m) = len_slot {
            self.b.jmp_cmp(OP_JMP_NE, TY_I64, m, l, fail);
        }
        if len > 0 {
            let ro = self.cx.rodata(self.b.m, &bytes);
            let p = self.tmp(TY_PTR);
            self.b.global_addr(p, true, ro);
            let imp = self.b.m.import("_memcmp");
            self.b.op(OP_ARG, TY_PTR, 0, 0, d, 0);
            self.b.op(OP_ARG, TY_PTR, 1, 0, p, 0);
            self.b.op(OP_ARG, TY_I64, 2, 0, l, 0);
            self.b.op(OP_CALLEXT, TY_I64, 0, 0, imp.0, 0);
            let r = self.tmp(TY_I32);
            self.b.op(OP_RETVAL, TY_I32, 0, r, 0, 0);
            let z = self.konst(TY_I32, 0);
            self.b.jmp_cmp(OP_JMP_NE, TY_I32, r, z, fail);
        }
        Ok(())
    }

    fn test_range(&mut self, pat: u32, pl: Pl, ty: u32, fail: Block) -> R<()> {
        let tl = self.tl(ty)?;
        let sty = tl.sc.ok_or("range pattern of a non-scalar")?;
        let signed = self.tint(ty).is_some_and(|x| x.1);
        let (lt, le) = if signed { (OP_JMP_SLT, OP_JMP_SLE) } else { (OP_JMP_ULT, OP_JMP_ULE) };
        let a = self.ld(pl, sty);
        let my_lo = self.tb.body.span[pat as usize][0];
        let incl = self.fl(pat) & k::F_RANGE_INCL != 0;
        for c in self.kids(pat) {
            let is_lo = self.tb.body.span[c as usize][0] == my_lo;
            let cv = self.lit_slot(c, sty)?;
            if is_lo {
                self.b.jmp_cmp(lt, sty, a, cv, fail);
            } else if incl {
                self.b.jmp_cmp(lt, sty, cv, a, fail);
            } else {
                self.b.jmp_cmp(le, sty, cv, a, fail);
            }
        }
        Ok(())
    }

    pub fn slice_parts(&mut self, pl: Pl, ty: u32) -> R<(u32, u64, Option<Slot>)> {
        match self.cx.tkind(ty) {
            tk::ARRAY => {
                let (et, n) = self.array_parts(ty)?;
                Ok((et, n, None))
            }
            tk::SLICE => Ok((self.cx.ent(ty)[1], 0, pl.meta)),
            _ => Err("slice pattern on a non-slice".into()),
        }
    }

    fn test_slice(&mut self, pat: u32, pl: Pl, ty: u32, fail: Block) -> R<()> {
        let (et, n, len) = self.slice_parts(pl, ty)?;
        let pats = self.kids(pat);
        let is_rest = |s: &Self, p: u32| {
            s.nk(p) == k::PAT_REST
                || (s.nk(p) == k::PAT_IDENT && s.kids(p).first().is_some_and(|&c| s.nk(c) == k::PAT_REST))
        };
        let rest = pats.iter().position(|&p| is_rest(self, p));
        let fixed = pats.len() - rest.is_some() as usize;
        if let Some(len) = len {
            let c = self.konst(TY_I64, fixed as u64);
            if rest.is_some() {
                self.b.jmp_cmp(OP_JMP_ULT, TY_I64, len, c, fail);
            } else {
                self.b.jmp_cmp(OP_JMP_NE, TY_I64, len, c, fail);
            }
        }
        let etl = self.tl(et)?;
        let base = self.addr(pl);
        for (i, &p) in pats.iter().enumerate() {
            if Some(i) == rest {
                continue;
            }
            let ep = self.slice_elem(base, len, n, rest, i, pats.len(), etl.size);
            self.test_pat(p, ep, et, fail)?;
        }
        Ok(())
    }

    /// The place of element `i` of a slice pattern (from the end after the `..`).
    #[allow(clippy::too_many_arguments)]
    pub fn slice_elem(
        &mut self,
        base: Slot,
        len: Option<Slot>,
        n: u64,
        rest: Option<usize>,
        i: usize,
        total: usize,
        size: u32,
    ) -> Pl {
        match rest {
            Some(r) if i > r => {
                let from_end = (total - i) as u64;
                let l = match len {
                    Some(l) => l,
                    None => self.konst(TY_I64, n),
                };
                let c = self.konst(TY_I64, from_end);
                let idx = self.tmp(TY_I64);
                self.b.bin(OP_SUB, TY_I64, idx, l, c);
                let p = self.scaled_ptr(base, idx, size);
                Pl { b: Base::Ptr(p), off: 0, meta: None }
            }
            _ => Pl { b: Base::Ptr(base), off: i as u32 * size, meta: None },
        }
    }
}
