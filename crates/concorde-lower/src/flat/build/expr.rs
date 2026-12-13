//! The walk's values and places: adjustments, place expressions (locals, fields, derefs), literals, paths and
//! references (`expr.rs`, `place_expr.rs`, `adt.rs`, `aggr.rs`, `expr_cast.rs` of the lowerer).

use super::{B, Fb, Sv, bail};
use crate::flat::prog::{NO_SC, NONE, op};
use concorde_check::ast::{k, lit};
use concorde_check::cx::Adj;
use concorde_codegen::opcodes::*;
use concorde_layout::data::{FieldsShape, Variants};
use concorde_layout::tycx::Kind;
use concorde_resolve::consts::{dk, res};
use concorde_ty::consts::{tk, ty};

impl Fb<'_, '_, '_> {
    pub(super) fn is_place(&self, n: u32) -> bool {
        match self.nk(n) {
            k::E_FIELD_INIT if self.tb.body.children(n).any(|c| self.nk(c) != k::ATTR) => false,
            k::E_PATH | k::E_FIELD_INIT => {
                let r = self.tb.body.res[n as usize];
                match res::class(r) {
                    res::LOCAL => true,
                    res::DEF => self.cx.w.kind(res::payload(r)) == dk::STATIC,
                    _ => false,
                }
            }
            k::E_FIELD | k::E_TUPLE_FIELD | k::E_INDEX => true,
            k::E_UNARY => self.fl(n) & 3 == k::U_DEREF,
            k::E_PAREN => self.kid(n, 0).is_ok_and(|c| self.is_place(c)),
            _ => false,
        }
    }

    fn raw_state(&mut self, n: u32) -> B<Sv> {
        if self.is_place(n) {
            self.place_raw(n)
        } else {
            let t = self.nty(n)?;
            let i = self.expr_raw(n)?;
            Ok(Sv { i, t, place: false })
        }
    }

    /// `Fx::adjusted`: calls and checks emitted for `n` itself (after its operands) have `n` as their site.
    pub(super) fn adjusted(&mut self, n: u32) -> B<Sv> {
        let outer = std::mem::replace(&mut self.site, n);
        let r = self.adjusted_at(n);
        self.site = outer;
        r
    }

    fn adjusted_at(&mut self, n: u32) -> B<Sv> {
        let tb = self.tb;
        // (A const borrowed by an adjustment is promoted, `Fx::promoted_borrowed_const`: not covered.)
        if !self.promote
            && self.nk(n) == k::E_PATH
            && tb.adj.get(&n).is_some_and(|a| a.iter().any(|x| matches!(x, Adj::Borrow { mutable: false })))
            && self.const_path(n)
        {
            return Err(bail!());
        }
        let mut st = self.raw_state(n)?;
        self.site = n;
        if let Some(adjs) = tb.adj.get(&n) {
            for a in adjs {
                st = self.apply_adj(st, *a, n)?;
            }
        }
        Ok(st)
    }

    fn apply_adj(&mut self, st: Sv, a: Adj, n: u32) -> B<Sv> {
        match a {
            Adj::Deref { overloaded: false } => {
                if self.cx.tkind(st.t) == tk::ARRAY {
                    return Ok(st);
                }
                if self.cx.box_inner(st.t).is_some() {
                    return Err(bail!());
                }
                let v = self.state_value(st, None)?;
                let Some(pt) = self.cx.pointee(v.t) else { return Err(bail!()) };
                self.deref_place(v, pt)
            }
            Adj::Borrow { mutable } => {
                let pl = self.make_place(st)?;
                let rt = self.cx.tcx().mk(if mutable { tk::REF_MUT } else { tk::REF }, pl.t, 0);
                let i = self.ins(op::BORROW, &[pl.i], 72)?;
                Ok(Sv { i, t: rt, place: false })
            }
            Adj::MutToConst => {
                let v = self.state_value(st, None)?;
                let tgt = match self.tb.coerce_to.get(&n).copied() {
                    Some(x) => self.mono(x)?,
                    None => v.t,
                };
                Ok(Sv { i: v.i, t: tgt, place: false })
            }
            Adj::NeverToAny => {
                let tgt = match self.tb.coerce_to.get(&n).copied() {
                    Some(x) => self.mono(x)?,
                    None => ty::UNIT,
                };
                let l = self.tl(tgt)?;
                let i = self.ins(op::UNDEF, &[l.size, l.align, l.sc], 64)?;
                Ok(Sv { i, t: tgt, place: false })
            }
            _ => Err(bail!()),
        }
    }

    /// Whether the path `n` names a const.
    fn const_path(&self, n: u32) -> bool {
        let def = match self.tb.callee.get(&n) {
            Some(&(d, _)) => d,
            None => {
                let r = self.tb.body.res[n as usize];
                if res::class(r) != res::DEF {
                    return false;
                }
                res::payload(r)
            }
        };
        matches!(self.cx.w.kind(def), dk::CONST | dk::ASSOC_CONST)
    }

    /// The type of `n` after its adjustments (`Fx::ety`).
    pub(super) fn ety(&mut self, n: u32) -> B<u32> {
        let tb = self.tb;
        let mut t = self.nty(n)?;
        if let Some(adjs) = tb.adj.get(&n) {
            for a in adjs {
                t = match a {
                    Adj::Deref { overloaded: false } => {
                        self.cx.pointee(t).or_else(|| self.cx.box_inner(t)).ok_or(bail!())?
                    }
                    Adj::Deref { overloaded: true } => return Err(bail!()),
                    Adj::Borrow { mutable } => self.cx.tcx().mk(if *mutable { tk::REF_MUT } else { tk::REF }, t, 0),
                    _ => match tb.coerce_to.get(&n).copied() {
                        Some(x) => self.mono(x)?,
                        None => t,
                    },
                };
            }
        }
        Ok(t)
    }

    /// `Fx::ptr_parts` of a pointer value of type `v.t`, as the place it points to (of type `pt`).
    pub(super) fn deref_place(&mut self, v: Sv, pt: u32) -> B<Sv> {
        let fat = self.cx.is_fat(v.t);
        let i = self.ins(op::DEREF, &[v.i, fat as u32], 64)?;
        Ok(Sv { i, t: pt, place: true })
    }

    /// `Fx::into_place`.
    pub(super) fn make_place(&mut self, st: Sv) -> B<Sv> {
        if st.place {
            return Ok(st);
        }
        let l = self.tl(st.t)?;
        let i = self.ins(op::V_PLACE, &[st.i, l.size, l.align], 48)?;
        if self.cx.needs_drop(st.t) {
            return Err(bail!());
        }
        Ok(Sv { i, t: st.t, place: true })
    }

    pub(super) fn state_value(&mut self, st: Sv, origin: Option<u32>) -> B<Sv> {
        if !st.place {
            return Ok(st);
        }
        let l = self.tl(st.t)?;
        if self.cx.needs_drop(st.t) && origin.is_some() {
            return Err(bail!());
        }
        let i = self.ins(op::LOAD_V, &[st.i, l.size, l.sc], 32)?;
        Ok(Sv { i, t: st.t, place: false })
    }

    pub fn expr_t(&mut self, n: u32) -> B<Sv> {
        let st = self.adjusted(n)?;
        self.state_value(st, Some(n))
    }

    /// `Fx::expr_dest`: `expr_t` of `n` with its value made at place `dst` (`NONE`: anywhere) where `n` makes one; also
    /// whether it did (the value then is that place: the lowerer's store of it copies nothing, the walk makes none).
    pub(super) fn expr_dest(&mut self, n: u32, dst: u32) -> B<(Sv, bool)> {
        let saved = self.dest.take();
        let mut set = false;
        if dst != NONE && crate::expr::dest_on() && self.tb.adj.get(&n).is_none_or(|a| a.is_empty()) {
            let t = self.nty(n)?;
            let l = self.tl(t)?;
            if l.sc == NO_SC && l.size > 0 {
                self.dest = Some((n, dst, l.size));
                set = true;
            }
        }
        let r = self.expr_t(n);
        let taken = set && self.dest.is_none();
        self.dest = saved;
        Ok((r?, taken))
    }

    /// `Fx::take_dest`.
    pub(super) fn take_dest(&mut self, n: u32, size: u32) -> Option<u32> {
        match self.dest {
            Some((m, p, sz)) if m == n && sz == size => {
                self.dest = None;
                Some(p)
            }
            _ => None,
        }
    }

    /// `Fx::takes_dest`.
    pub(super) fn takes_dest(&self, n: u32) -> bool {
        match self.nk(n) {
            k::E_CALL | k::E_METHOD | k::E_STRUCT | k::E_TUPLE | k::E_ARRAY | k::E_REPEAT | k::E_IF | k::E_MATCH => {
                true
            }
            k::E_LOOP => true,
            k::E_BLOCK => self.fl(n) & (k::F_ASYNC | k::F_GEN | k::F_CONST | k::F_TRY) == 0,
            k::E_PAREN => self.kid(n, 0).is_ok_and(|c| self.takes_dest(c)),
            _ => false,
        }
    }

    fn place_raw(&mut self, n: u32) -> B<Sv> {
        match self.nk(n) {
            k::E_PAREN => {
                let c = self.kid(n, 0)?;
                let st = self.adjusted(c)?;
                self.make_place(st)
            }
            k::E_PATH | k::E_FIELD_INIT => {
                let r = self.tb.body.res[n as usize];
                if res::class(r) != res::LOCAL {
                    return Err(bail!());
                }
                let var = self.binding_root(res::payload(r));
                let &(i, t) = self.sc.locals.get(&var).ok_or(bail!())?;
                Ok(Sv { i, t, place: true })
            }
            k::E_FIELD | k::E_TUPLE_FIELD => {
                let base = self.kid(n, 0)?;
                let st = self.adjusted(base)?;
                let bp = self.make_place(st)?;
                let ft = self.nty(n)?;
                let fi = self.field_index(n, bp.t)?;
                let off = self.field_off_static(bp.t, 0, fi)?;
                let keep = self.cx.is_unsized(ft);
                let i = self.ins(op::FIELD, &[bp.i, off, keep as u32], 0)?;
                Ok(Sv { i, t: ft, place: true })
            }
            k::E_UNARY => {
                let opn = self.kid(n, 0)?;
                let st = self.adjusted(opn)?;
                if self.cx.box_inner(st.t).is_some() {
                    return Err(bail!());
                }
                let v = self.state_value(st, Some(opn))?;
                let Some(pt) = self.cx.pointee(v.t) else { return Err(bail!()) };
                self.deref_place(v, pt)
            }
            _ => Err(bail!()),
        }
    }

    fn field_index(&mut self, n: u32, bt: u32) -> B<u32> {
        if self.nk(n) == k::E_TUPLE_FIELD {
            return Ok(self.tb.body.litval[n as usize] as u32);
        }
        let name = self.tb.body.payload[n as usize];
        if self.cx.tkind(bt) != tk::ADT {
            return Err(bail!());
        }
        let def = self.cx.ent(bt)[1];
        let fields = self.cx.f.fields.get(&def).ok_or(bail!())?;
        let fi = fields.iter().position(|&f| self.cx.w.defs[f as usize].name == name).ok_or(bail!())?;
        Ok(fi as u32)
    }

    /// `Fx::field_off` of field `fi` of variant `vi` of `t`, through `Fx::field_pl`'s static case (a place of an
    /// unsized type, whose last field has a `dyn` tail, stops the walk: its offset is computed at run time).
    pub(super) fn field_off_static(&mut self, t: u32, vi: usize, fi: u32) -> B<u32> {
        let tl = self.cx.tl(t).map_err(|_| bail!())?;
        let fi = fi as usize;
        let off = if tl.l.uninhabited && !matches!(tl.l.fields, FieldsShape::Arbitrary { .. }) {
            0
        } else {
            let offs = match &tl.l.variants {
                Variants::Multiple { variants, .. } => &variants[vi].field_offsets,
                _ => match &tl.l.fields {
                    FieldsShape::Arbitrary { offsets, .. } => offsets,
                    FieldsShape::Union(_) => return Ok(0),
                    _ => return Err(bail!()),
                },
            };
            *offs.get(fi).ok_or(bail!())? as u32
        };
        if !tl.l.is_sized() {
            let tys = match self.cx.kind_of(t) {
                Kind::Adt(a) => a.variants.get(vi).cloned(),
                Kind::Tuple(v) | Kind::Closure(v) => Some(v),
                _ => None,
            };
            if let Some(tys) = tys
                && fi + 1 == tys.len()
                && self.dyn_tail(tys[fi])
            {
                return Err(bail!());
            }
        }
        Ok(off)
    }

    fn dyn_tail(&mut self, t: u32) -> bool {
        let mut t = t;
        for _ in 0..64 {
            match self.cx.kind_of(t) {
                Kind::Dyn => return true,
                Kind::Adt(a) if a.variants.len() == 1 && !a.variants[0].is_empty() => {
                    t = *a.variants[0].last().unwrap()
                }
                Kind::Tuple(v) if !v.is_empty() => t = *v.last().unwrap(),
                _ => return false,
            }
        }
        false
    }

    pub(super) fn expr_raw(&mut self, n: u32) -> B<u32> {
        match self.nk(n) {
            k::E_LIT => self.lit(n),
            k::E_PATH => self.path_value(n),
            k::E_PAREN => {
                let c = self.kid(n, 0)?;
                // (Where the value goes is where the inner expression's goes.)
                match self.dest {
                    Some((m, d, sz)) if m == n => {
                        self.dest = None;
                        let (v, taken) = self.expr_dest(c, d)?;
                        if !taken {
                            self.dest = Some((m, d, sz));
                        }
                        Ok(v.i)
                    }
                    _ => Ok(self.expr_t(c)?.i),
                }
            }
            k::E_CALL | k::E_METHOD => self.call(n),
            k::E_BLOCK => self.block_expr(n),
            k::E_UNARY => self.unary(n),
            k::E_BINARY => self.binary(n),
            k::E_CAST => self.cast(n),
            k::E_REF => self.ref_expr(n),
            k::E_IF => self.if_expr(n),
            k::E_LOOP | k::E_WHILE => self.loop_expr(n),
            k::E_RETURN => self.return_expr(n),
            k::E_BREAK => self.break_expr(n),
            k::E_CONTINUE => self.continue_expr(n),
            k::E_ASSIGN => self.assign(n),
            k::E_ASSIGN_OP => self.assign_op(n),
            k::E_TUPLE => self.tuple_expr(n),
            k::E_ARRAY => self.array_expr(n),
            _ => Err(bail!()),
        }
    }

    /// `Fx::place_adj`: the place of `n` with its adjustments (a temporary for a value).
    pub(super) fn place_adj(&mut self, n: u32) -> B<Sv> {
        let st = self.adjusted(n)?;
        self.make_place(st)
    }

    /// `Fx::hold_part` makes a part but the last a drop entry when it needs drop and the program unwinds: the walk
    /// stops there.
    pub(super) fn part_covered(&mut self, t: u32, last: bool) -> B<()> {
        if self.m.personality.is_some() && !last && self.cx.needs_drop(t) {
            return Err(bail!());
        }
        Ok(())
    }

    /// The place for the value of aggregate `n`: where `expr_dest` put it, else an object of its own.
    fn dest_or_obj(&mut self, n: u32, l: super::Tl) -> B<u32> {
        match self.take_dest(n, l.size) {
            Some(p) => Ok(p),
            None => self.ins(op::OBJ, &[l.size, l.align], 32),
        }
    }

    fn tuple_expr(&mut self, n: u32) -> B<u32> {
        let t = self.nty(n)?;
        let l = self.tl(t)?;
        let p = self.dest_or_obj(n, l)?;
        let tb = self.tb;
        let count = tb.body.children(n).filter(|&c| tb.body.kind[c as usize] != k::ATTR).count();
        for (i, c) in tb.body.children(n).filter(|&c| tb.body.kind[c as usize] != k::ATTR).enumerate() {
            let off = self.field_off_static(t, 0, i as u32)?;
            let fp = self.ins(op::FIELD, &[p, off, 0], 0)?;
            let (v, taken) = self.expr_dest(c, fp)?;
            self.part_covered(v.t, i + 1 == count)?;
            if !taken {
                let fl = self.tl(v.t)?;
                self.ins(op::STORE_V, &[fp, v.i, fl.size], 32)?;
            }
        }
        self.ins(op::LOAD_V, &[p, l.size, l.sc], 32)
    }

    fn array_expr(&mut self, n: u32) -> B<u32> {
        let t = self.nty(n)?;
        let l = self.tl(t)?;
        let tb = self.tb;
        if !tb.body.children(n).any(|c| tb.body.kind[c as usize] != k::ATTR) {
            // `[]`: nothing to store (its element type may be one the checker left open).
            let p = self.ins(op::OBJ, &[0, l.align], 32)?;
            return self.ins(op::LOAD_V, &[p, l.size, l.sc], 32);
        }
        let e = self.cx.ent(t);
        let c = self.cx.list(e[2]);
        if c.len() < 4 || c[0] != concorde_ty::consts::ck::VALUE {
            return Err(bail!());
        }
        let el = self.tl(e[1])?;
        let p = self.dest_or_obj(n, l)?;
        let tb = self.tb;
        let count = tb.body.children(n).filter(|&c| tb.body.kind[c as usize] != k::ATTR).count();
        for (i, c) in tb.body.children(n).filter(|&c| tb.body.kind[c as usize] != k::ATTR).enumerate() {
            let fp = self.ins(op::FIELD, &[p, i as u32 * el.size, 0], 0)?;
            let (v, taken) = self.expr_dest(c, fp)?;
            self.part_covered(e[1], i + 1 == count)?;
            if !taken {
                self.ins(op::STORE_V, &[fp, v.i, el.size], 32)?;
            }
        }
        self.ins(op::LOAD_V, &[p, l.size, l.sc], 32)
    }

    fn lit(&mut self, n: u32) -> B<u32> {
        let t = self.nty(n)?;
        let body = &self.tb.body;
        let (class, val) = (body.lit[n as usize], body.litval[n as usize]);
        let l = self.tl(t)?;
        let sc = l.sc;
        let bits = match class {
            lit::INT | lit::CHAR | lit::BYTE | lit::BOOL => {
                // (`1f16`: `Fx::lit` makes the float.)
                if sc == NO_SC || sc == TY_I128 as u32 || self.is_half_or_quad(t) {
                    return Err(bail!());
                }
                if sc == TY_F32 as u32 || sc == TY_F64 as u32 {
                    let f = val as f64;
                    if sc == TY_F32 as u32 { (f as f32).to_bits() as u64 } else { f.to_bits() }
                } else {
                    val
                }
            }
            lit::FLOAT => {
                // `f16` and `f128` literals are read from their text (`Fx::lit`).
                if sc == NO_SC || sc == TY_I128 as u32 || self.is_half_or_quad(t) {
                    return Err(bail!());
                }
                let f = f64::from_bits(val);
                if sc == TY_F32 as u32 { crate::aggr::lit_f32_bits(self.cx, self.tb, n, f) } else { f.to_bits() }
            }
            lit::STR | lit::BYTESTR | lit::CSTR => {
                let (off, len) = ((val >> 32) as usize, (val & 0xFFFF_FFFF) as usize);
                let mut bytes = self.tb.body.lits.get(off..off + len).ok_or(bail!())?.to_vec();
                if class == lit::CSTR {
                    bytes.push(0);
                }
                let ro = self.cx.rodata(self.m, &bytes);
                let p = self.ins(op::GADDR, &[ro, 1], 16)?;
                if class == lit::BYTESTR {
                    return Ok(p);
                }
                let l = self.konst(TY_I64, bytes.len() as u64)?;
                return self.ins(op::FAT, &[p, l], 72);
            }
            _ => return Err(bail!()),
        };
        self.konst(sc as u8, bits)
    }

    fn path_value(&mut self, n: u32) -> B<u32> {
        let r = self.tb.body.res[n as usize];
        let t = self.nty(n)?;
        if let Some((d, a)) = self.tb.callee.get(&n) {
            match self.cx.w.kind(*d) {
                dk::CONST | dk::ASSOC_CONST => {
                    let mut args = Vec::with_capacity(a.len());
                    for &x in a {
                        args.push(self.mono(x)?);
                    }
                    return self.const_inst(*d, args, t);
                }
                dk::FN | dk::ASSOC_FN => return self.ins(op::ZST, &[], 0),
                dk::VARIANT | dk::STRUCT => return self.unit_ctor_or_fn(*d, t),
                _ => {}
            }
        }
        match res::class(r) {
            res::DEF => {
                let d = res::payload(r);
                match self.cx.w.kind(d) {
                    dk::FN | dk::ASSOC_FN => self.ins(op::ZST, &[], 0),
                    dk::CONST | dk::ASSOC_CONST => {
                        let mut args = vec![];
                        if let Some((_, a)) = self.tb.callee.get(&n) {
                            for &x in a {
                                args.push(self.mono(x)?);
                            }
                        }
                        self.const_inst(d, args, t)
                    }
                    dk::STRUCT | dk::VARIANT => self.unit_ctor_or_fn(d, t),
                    _ => Err(bail!()),
                }
            }
            res::SELF_CTOR => {
                let d = self.cx.ent(t)[1];
                self.unit_ctor_or_fn(d, t)
            }
            _ => Err(bail!()),
        }
    }

    /// `Fx::ref_expr`: the address of a place, of a temporary, or of a promoted constant in the data image.
    fn ref_expr(&mut self, n: u32) -> B<u32> {
        let opn = self.kid(n, 0)?;
        let promoted = self.fl(n) & k::F_REF_MUT == 0 && self.promotable(opn)?;
        // (`&CONST[i]` may promote the array: not covered.)
        let mut e = opn;
        while self.nk(e) == k::E_PAREN {
            e = self.kid(e, 0)?;
        }
        if !promoted && self.nk(e) == k::E_INDEX {
            return Err(bail!());
        }
        if promoted {
            let t = self.ety(opn)?;
            if let Some(pl) = self.promoted_const(opn, t)? {
                return self.ins(op::BORROW, &[pl.i], 72);
            }
        }
        let st = self.adjusted(opn)?;
        let pl = match st {
            Sv { place: false, .. } if self.promote || promoted => self.promoted_place(st)?,
            Sv { place: true, .. } if promoted => {
                let l = self.tl(st.t)?;
                let v = self.ins(op::LOAD_V, &[st.i, l.size, l.sc], 32)?;
                self.promoted_place(Sv { i: v, t: st.t, place: false })?
            }
            st => self.make_place(st)?,
        };
        self.ins(op::BORROW, &[pl.i], 72)
    }

    /// `Fx::promoted_const`: the value evaluated at compile time, placed in the data image once per content.
    fn promoted_const(&mut self, opn: u32, t: u32) -> B<Option<Sv>> {
        if self.promote || self.cx.ceval.mode {
            return Ok(None);
        }
        let l = self.tl(t)?;
        if l.size == 0 {
            return Ok(None);
        }
        let args = self.args.to_vec();
        let Ok(cv) = self.cx.eval_promoted(self.tb.def, opn, &args, t) else { return Ok(None) };
        if cv.bytes.len() != l.size as usize {
            return Ok(None);
        }
        // (A value with pointers: placing it declares functions and statics, which a walk that stops cannot take
        // back: not covered.)
        if !cv.ptrs.is_empty() {
            return Err(bail!());
        }
        let off = self.cx.install(self.m, &cv).map_err(|_| bail!())?;
        let p = self.ins(op::GADDR, &[off, 0], 16)?;
        let pl = self.ins(op::DEREF, &[p, 0], 0)?;
        Ok(Some(Sv { i: pl, t, place: true }))
    }

    /// `Fx::promoted_place`: room in the data image, the value stored there.
    fn promoted_place(&mut self, v: Sv) -> B<Sv> {
        let l = self.tl(v.t)?;
        // (A zero-sized one is its alignment as an address: not covered.)
        if l.size == 0 {
            return Err(bail!());
        }
        let off = self.m.add_data(&vec![0u8; l.size.max(1) as usize], l.align.max(1) as usize);
        let f = self.cx.cur_fn;
        self.cx.log_item(off, l.size.max(1) as usize, l.align.max(1) as usize, crate::merge::ik::OWNED, f);
        let p = self.ins(op::GADDR, &[off, 0], 16)?;
        let pl = self.ins(op::DEREF, &[p, 0], 0)?;
        self.ins(op::STORE_V, &[pl, v.i, l.size], 32)?;
        Ok(Sv { i: pl, t: v.t, place: true })
    }

    fn promotable(&mut self, n: u32) -> B<bool> {
        let mut nested = vec![];
        if !self.promotable_expr(n, &mut nested) {
            return Ok(false);
        }
        // `Fx::promotable`: the operand and each nested `&`'s, nor through a field of a value that needs drop.
        for m in std::iter::once(n).chain(nested) {
            let t = self.nty(m)?;
            if self.cx.needs_drop(t) || !self.freeze(t) {
                return Ok(false);
            }
            let mut b = m;
            while matches!(self.nk(b), k::E_PAREN | k::E_FIELD | k::E_TUPLE_FIELD) {
                b = self.kid(b, 0)?;
                let bt = self.nty(b)?;
                if self.cx.needs_drop(bt) {
                    return Ok(false);
                }
            }
        }
        Ok(true)
    }

    fn promotable_expr(&self, n: u32, nested: &mut Vec<u32>) -> bool {
        // `Fx::promotable_expr`'s adjustments: reify, unsize, the reborrow of a shared reference.
        if let Some(a) = self.tb.adj.get(&n) {
            // (A deref alone, autoderef to a field of `*S`, makes a place in the referent, not a constant.)
            let shared = self.cx.lc.tcx.solver.tcx.kind(self.tb.ty[n as usize]) == tk::REF;
            let mut derefs = 0u32;
            for x in a {
                match x {
                    Adj::Reify | Adj::Unsize => {}
                    Adj::Deref { overloaded: false } if shared => derefs += 1,
                    Adj::Borrow { mutable: false } if derefs > 0 => derefs -= 1,
                    _ => return false,
                }
            }
            if derefs != 0 {
                return false;
            }
        }
        let kids: Vec<u32> = self.tb.body.children(n).filter(|&c| self.nk(c) != k::ATTR).collect();
        match self.nk(n) {
            k::E_LIT => true,
            k::E_REF => {
                nested.push(kids[0]);
                self.fl(n) & (k::F_REF_MUT | k::F_REF_RAW) == 0 && self.promotable_expr(kids[0], nested)
            }
            // `Fx::promotable_expr`'s operators of primitive constants.
            k::E_BINARY => {
                let op = self.fl(n) & k::F_OP_MASK;
                let prim = |c: u32| {
                    matches!(
                        self.cx.lc.tcx.solver.tcx.kind(self.tb.ty[c as usize]),
                        tk::INT | tk::UINT | tk::FLOAT | tk::BOOL | tk::CHAR
                    )
                };
                !matches!(op, k::B_DIV | k::B_REM | k::B_AND | k::B_OR)
                    && kids.iter().all(|&c| prim(c) && self.promotable_expr(c, nested))
            }
            k::E_PATH => {
                let def = match self.tb.callee.get(&n) {
                    Some(&(d, _)) => d,
                    None => {
                        let r = self.tb.body.res[n as usize];
                        if res::class(r) != res::DEF {
                            return false;
                        }
                        res::payload(r)
                    }
                };
                matches!(
                    self.cx.w.kind(def),
                    dk::CONST | dk::ASSOC_CONST | dk::CONST_PARAM | dk::STRUCT | dk::VARIANT | dk::FN | dk::ASSOC_FN
                )
            }
            // A pointer, reference or fn cast to an integer exposes an address: never a constant (rustc promotes no
            // `PointerExposeProvenance`; `&(square as usize)` gave the const evaluator's fake address).
            k::E_CAST if crate::expr_cast::exposes_address(&self.cx.lc.tcx.solver.tcx, &self.tb.ty, n, kids[0]) => {
                false
            }
            k::E_PAREN | k::E_FIELD | k::E_TUPLE_FIELD | k::E_CAST => self.promotable_expr(kids[0], nested),
            k::E_UNARY => self.fl(n) & 3 != k::U_DEREF && self.promotable_expr(kids[0], nested),
            k::E_TUPLE | k::E_ARRAY => kids.iter().all(|&c| self.promotable_expr(c, nested)),
            k::E_REPEAT => self.promotable_expr(kids[0], nested),
            k::E_FIELD_INIT => kids.first().is_some_and(|&c| self.promotable_expr(c, nested)),
            k::E_STRUCT => {
                self.fl(n) & k::F_HAS_BASE == 0 && kids[1..].iter().all(|&c| self.promotable_expr(c, nested))
            }
            k::E_CALL => {
                let r = self.tb.body.res[kids[0] as usize];
                let def = match self.tb.callee.get(&kids[0]) {
                    Some(&(d, _)) => Some(d),
                    None => (res::class(r) == res::DEF).then(|| res::payload(r)),
                };
                def.is_some_and(|d| {
                    matches!(self.cx.w.kind(d), dk::STRUCT | dk::VARIANT)
                        || (matches!(self.cx.w.kind(d), dk::FN | dk::ASSOC_FN)
                            && self.cx.has_attr(d, "rustc_promotable"))
                }) && kids[1..].iter().all(|&c| self.promotable_expr(c, nested))
            }
            _ => false,
        }
    }

    fn freeze(&mut self, t: u32) -> bool {
        match self.cx.kind_of(t) {
            Kind::Adt(a) => !a.special_no_niche && a.variants.iter().flatten().all(|&f| self.freeze(f)),
            Kind::Tuple(v) | Kind::Closure(v) => v.iter().all(|&f| self.freeze(f)),
            Kind::Array(e, _) => self.freeze(e),
            _ => true,
        }
    }
}
