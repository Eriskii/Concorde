//! ADT helpers: field offsets and types, variant discrimination through tags and niches, building values.

use crate::R;
use crate::fx::{Fx, Pl};
use crate::place::tsize;
use crate::ty::{TL, prim_ir};
use concorde_codegen::ir::Slot;
use concorde_codegen::opcodes::*;
use concorde_layout::data::{FieldsShape, TagEncoding, Variants};
use concorde_layout::tycx::Kind;

impl Fx<'_, '_, '_> {
    /// Byte offset of field `fi` of variant `vi`.
    pub fn field_off(&mut self, tl: &TL, vi: usize, fi: usize) -> R<u32> {
        // A value of an uninhabited type (`Result<Infallible, !>`) never exists: code naming its fields is unreachable.
        if tl.l.uninhabited && !matches!(tl.l.fields, FieldsShape::Arbitrary { .. }) {
            return Ok(0);
        }
        let offs = match &tl.l.variants {
            Variants::Multiple { variants, .. } => &variants[vi].field_offsets,
            _ => match &tl.l.fields {
                FieldsShape::Arbitrary { offsets, .. } => offsets,
                FieldsShape::Union(_) => return Ok(0),
                _ => return Err("field of a non-aggregate layout".into()),
            },
        };
        offs.get(fi).map(|&o| o as u32).ok_or_else(|| format!("field {fi} out of range"))
    }

    /// Types of the fields of variant `vi` of the ADT / tuple / closure type `t`.
    pub fn field_tys(&mut self, t: u32, vi: usize) -> R<Vec<u32>> {
        match self.cx.kind_of(t) {
            Kind::Adt(a) => a.variants.get(vi).cloned().ok_or_else(|| "variant out of range".into()),
            Kind::Tuple(v) | Kind::Closure(v) => Ok(v),
            _ => Err(format!("fields of {}", self.cx.show(t))),
        }
    }

    fn tag_ir(tag: concorde_layout::abi::Scalar) -> u8 {
        match prim_ir(tag.primitive()) {
            TY_PTR => TY_I64,
            t => t,
        }
    }

    /// The index of the active variant at `pl` as an `I64` slot.
    pub fn variant_index(&mut self, pl: Pl, t: u32) -> R<Slot> {
        let tl = self.tl(t)?;
        let Variants::Multiple { tag, tag_encoding, .. } = &tl.l.variants else {
            let idx = match tl.l.variants {
                Variants::Single { index } => index,
                _ => 0,
            };
            return Ok(self.konst(TY_I64, idx as u64));
        };
        let toff = self.tag_off(&tl)?;
        let ir = Self::tag_ir(*tag);
        let raw = self.ld(pl.at(toff), ir);
        let t64 = self.zext64(raw, ir);
        match *tag_encoding {
            TagEncoding::Direct => {
                let Kind::Adt(adt) = self.cx.kind_of(t) else { return Err("tagged non-ADT".into()) };
                let sz = tsize(ir) as u64 * 8;
                let mask = if sz >= 64 { u64::MAX } else { (1u64 << sz) - 1 };
                if adt.discrs.iter().enumerate().all(|(i, &d)| d as u64 & mask == i as u64) {
                    return Ok(t64);
                }
                let res = self.tmp(TY_I64);
                let done = self.b.new_block();
                for (i, &d) in adt.discrs.iter().enumerate() {
                    let next = self.b.new_block();
                    let cd = self.konst(TY_I64, d as u64 & mask);
                    self.b.jmp_cmp(OP_JMP_NE, TY_I64, t64, cd, next);
                    let ci = self.konst(TY_I64, i as u64);
                    self.b.copy(TY_I64, res, ci);
                    self.goto(done);
                    self.b.place(next);
                }
                self.enter(done);
                Ok(res)
            }
            TagEncoding::Niche { untagged_variant, niche_variants: (lo, hi), niche_start } => {
                let nstart = self.konst(ir, niche_start as u64);
                let rel = self.tmp(ir);
                self.b.bin(OP_SUB, ir, rel, raw, nstart);
                let rel64 = self.zext64(rel, ir);
                let span = self.konst(TY_I64, (hi - lo) as u64);
                let res = self.tmp(TY_I64);
                let (is_niche, other, done) = (self.b.new_block(), self.b.new_block(), self.b.new_block());
                self.b.jmp_cmp(OP_JMP_ULE, TY_I64, rel64, span, is_niche);
                self.goto(other);
                self.b.place(is_niche);
                let lo_c = self.konst(TY_I64, lo as u64);
                self.b.bin(OP_ADD, TY_I64, res, rel64, lo_c);
                self.goto(done);
                self.b.place(other);
                let u = self.konst(TY_I64, untagged_variant as u64);
                self.b.copy(TY_I64, res, u);
                self.enter(done);
                Ok(res)
            }
        }
    }

    fn tag_off(&mut self, tl: &TL) -> R<u32> {
        match &tl.l.fields {
            FieldsShape::Arbitrary { offsets, .. } if !offsets.is_empty() => Ok(offsets[0] as u32),
            _ => Ok(0),
        }
    }

    pub fn zext64(&mut self, s: Slot, ir: u8) -> Slot {
        self.int_conv(s, ir, TY_I64, false)
    }

    /// Writes the tag (or niche value) that makes variant `vi` active; payload fields are written separately.
    pub fn set_variant(&mut self, pl: Pl, t: u32, vi: usize) -> R<()> {
        let tl = self.tl(t)?;
        let Variants::Multiple { tag, tag_encoding, .. } = &tl.l.variants else { return Ok(()) };
        let toff = self.tag_off(&tl)?;
        let ir = Self::tag_ir(*tag);
        let val = match *tag_encoding {
            TagEncoding::Direct => {
                let Kind::Adt(adt) = self.cx.kind_of(t) else { return Err("tagged non-ADT".into()) };
                adt.discrs[vi] as u64
            }
            TagEncoding::Niche { untagged_variant, niche_variants: (lo, _), niche_start } => {
                if vi == untagged_variant {
                    return Ok(());
                }
                niche_start.wrapping_add((vi - lo) as u128) as u64
            }
        };
        let c = self.konst(ir, val);
        self.st(pl.at(toff), ir, c);
        Ok(())
    }

    /// The place of field `fi` of variant `vi` of the value at `pl` of type `t`.
    pub fn field_pl(&mut self, pl: Pl, t: u32, vi: usize, fi: usize) -> R<Pl> {
        let tl = self.tl(t)?;
        let off = self.field_off(&tl, vi, fi)?;
        Ok(pl.at(off))
    }
}
