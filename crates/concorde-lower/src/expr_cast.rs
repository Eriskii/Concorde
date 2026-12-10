//! Casts, references, adjusted types and enum discriminants.

use crate::R;
use crate::expr::V;
use crate::expr_ops::bits;
use crate::fx::{Fx, Pl};
use concorde_codegen::ir::Slot;
use concorde_codegen::opcodes::*;
use concorde_layout::data::Variants;
use concorde_layout::tycx::Kind;
use concorde_ty::consts::tk;

impl Fx<'_, '_, '_> {
    /// The type of `n` after adjustments.
    pub fn ety(&mut self, n: u32) -> R<u32> {
        let mut t = self.nty(n)?;
        if let Some(adjs) = self.tb.adj.get(&n).cloned() {
            for a in adjs {
                t = match a {
                    concorde_check::cx::Adj::Deref { overloaded: false } => {
                        self.cx.pointee(t).or_else(|| self.cx.box_inner(t)).ok_or("deref type")?
                    }
                    concorde_check::cx::Adj::Deref { overloaded: true } => self.overloaded_deref_ty(t)?,
                    concorde_check::cx::Adj::Borrow { mutable } => {
                        self.cx.tcx().mk(if mutable { tk::REF_MUT } else { tk::REF }, t, 0)
                    }
                    _ => match self.tb.coerce_to.get(&n).copied() {
                        Some(x) => self.mono(x)?,
                        None => t,
                    },
                };
            }
        }
        Ok(t)
    }

    pub fn ref_expr(&mut self, n: u32) -> R<V> {
        let op = self.kids(n)[0];
        let saved = self.extending;
        let (pl, t) = self.place_adj(op)?;
        self.extending = saved;
        let a = self.addr(pl);
        let _ = t;
        Ok(match pl.meta {
            Some(m) => self.fat_v(a, m),
            None => V::Sc(a, TY_PTR),
        })
    }

    pub fn cast(&mut self, n: u32) -> R<V> {
        let e = self.kids(n)[0];
        let (v, st) = self.expr_t(e)?;
        let tt = self.nty(n)?;
        if st == tt {
            return Ok(v);
        }
        let (sk, tk_) = (self.cx.tkind(st), self.cx.tkind(tt));
        // Pointer casts (an array pointer to a slice pointer is an unsizing).
        if matches!(sk, tk::REF | tk::REF_MUT | tk::PTR_CONST | tk::PTR_MUT)
            && matches!(tk_, tk::REF | tk::REF_MUT | tk::PTR_CONST | tk::PTR_MUT)
        {
            let (fp, tp) = (self.cx.pointee(st).unwrap(), self.cx.pointee(tt).unwrap());
            if self.cx.is_unsized(tp) && !self.cx.is_unsized(fp) {
                let (d, _) = self.ptr_parts(v, st)?;
                let meta = self.unsize_meta(fp, tp)?;
                return Ok(self.fat_v(d, meta));
            }
            let (fat_s, fat_t) = (self.cx.is_fat(st), self.cx.is_fat(tt));
            if fat_s && !fat_t {
                let (d, _) = self.ptr_parts(v, st)?;
                return Ok(V::Sc(d, TY_PTR));
            }
            return Ok(v);
        }
        // `Box<[T; N]> as Box<[T]>`: an unsizing cast of a `CoerceUnsized` struct.
        if sk == tk::ADT && tk_ == tk::ADT {
            return self.unsize_value(v, st, tt);
        }
        if sk == tk::ADT {
            // Fieldless enum to integer: the discriminant.
            let (ty, _) = self.tint(tt).ok_or("enum cast target")?;
            let tl = self.tl(st)?;
            let pl = self.v_place(v, &tl);
            let d = self.discr_value(pl, st)?;
            return Ok(V::Sc(self.int_conv(d, TY_I64, ty, false), ty));
        }
        if matches!(sk, tk::FN_DEF) {
            let p = self.fn_item_ptr(st)?;
            return Ok(V::Sc(p, TY_PTR));
        }
        let (sfl, tfl) = (self.tfloat(st), self.tfloat(tt));
        let sint = self.tint(st);
        let tint = self.tint(tt);
        let src = self.tl(st)?.sc.ok_or("cast source")?;
        let s = self.sc(v, src)?;
        match (sint, sfl, tint, tfl) {
            (Some((a, sg)), _, Some((b, _)), _) => Ok(V::Sc(self.int_conv(s, a, b, sg), b)),
            (Some((a, sg)), _, _, Some(f)) => {
                let d = self.tmp(f);
                let s2 = if a == TY_I8 || a == TY_I16 || a == TY_I32 { self.int_conv(s, a, TY_I64, sg) } else { s };
                self.b.op(if sg { OP_SITOFP } else { OP_UITOFP }, f, TY_I64 as u16, d, s2, 0);
                Ok(V::Sc(d, f))
            }
            (_, Some(f), Some((b, sg)), _) => {
                let w = if matches!(b, TY_I8 | TY_I16 | TY_I32) { TY_I64 } else { b };
                let d = self.tmp(w);
                self.b.op(if sg { OP_FPTOSI } else { OP_FPTOUI }, w, (f == TY_F64) as u16, d, s, 0);
                if w == b {
                    return Ok(V::Sc(d, b));
                }
                // Saturate at the narrow type's range (the conversion above saturated at 64 bits).
                let nb = bits(b);
                let (mx, mn): (u64, u64) =
                    if sg { ((1u64 << (nb - 1)) - 1, (-(1i64 << (nb - 1))) as u64) } else { ((1u64 << nb) - 1, 0) };
                let (cmx, cmn) = (self.konst(TY_I64, mx), self.konst(TY_I64, mn));
                let (lt, _) = if sg { (OP_JMP_SLT, 0) } else { (OP_JMP_ULT, 0) };
                let (hi, lo, done) = (self.b.new_block(), self.b.new_block(), self.b.new_block());
                self.b.jmp_cmp(lt, TY_I64, cmx, d, hi);
                if sg {
                    self.b.jmp_cmp(lt, TY_I64, d, cmn, lo);
                }
                self.goto(done);
                self.b.place(hi);
                self.b.copy(TY_I64, d, cmx);
                self.goto(done);
                self.b.place(lo);
                self.b.copy(TY_I64, d, cmn);
                self.goto(done);
                self.b.place(done);
                Ok(V::Sc(self.int_conv(d, w, b, sg), b))
            }
            (_, Some(a), _, Some(b)) => {
                let d = self.tmp(b);
                self.b.op(if b == TY_F64 { OP_FPEXT } else { OP_FPTRUNC }, b, 0, d, s, 0);
                let _ = a;
                Ok(V::Sc(d, b))
            }
            _ => Err(format!("cast from {} to {}", self.cx.show(st), self.cx.show(tt))),
        }
    }

    /// The discriminant value of the enum at `pl` as an `I64` (signed values sign-extended).
    pub fn discr_value(&mut self, pl: Pl, t: u32) -> R<Slot> {
        let Kind::Adt(adt) = self.cx.kind_of(t) else { return Err("discriminant of a non-ADT".into()) };
        let vi = self.variant_index(pl, t)?;
        let tl = self.tl(t)?;
        if let Variants::Single { index } = tl.l.variants {
            let d = adt.discrs.get(index).copied().unwrap_or(0);
            return Ok(self.konst(TY_I64, d as u64));
        }
        // Discriminants equal to the variant indices (no explicit ones): the index is the value.
        if adt.discrs.iter().enumerate().all(|(i, &d)| d as i128 == i as i128) {
            return Ok(vi);
        }
        // Chain over the variants' discriminants.
        let res = self.tmp(TY_I64);
        let done = self.b.new_block();
        for (i, &d) in adt.discrs.iter().enumerate() {
            let next = self.b.new_block();
            let ci = self.konst(TY_I64, i as u64);
            self.b.jmp_cmp(OP_JMP_NE, TY_I64, vi, ci, next);
            let cd = self.konst(TY_I64, d as u64);
            self.b.copy(TY_I64, res, cd);
            self.goto(done);
            self.b.place(next);
        }
        self.enter(done);
        Ok(res)
    }
}
