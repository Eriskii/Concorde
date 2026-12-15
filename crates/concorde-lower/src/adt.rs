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
            // A variant other than the one a single-variant layout describes is uninhabited (`Some` of an
            // `Option<!>`, `B(Empty)`): code naming its fields is unreachable, and rustc's `for_variant` puts them at 0.
            Variants::Single { index } if *index != vi => return Ok(0),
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
            // A pattern-typed field (`NonZeroU8Inner(u8 is 1..)`, `Duration`'s nanoseconds) holds a value of its base
            // type: bindings, borrows and copies of it are of the base type (the layout keeps the niche).
            Kind::Adt(a) => match a.variants.get(vi) {
                Some(v) => Ok(v.iter().map(|&f| self.cx.lc.tcx.unpat(f)).collect()),
                None => Err("variant out of range".into()),
            },
            Kind::Tuple(v) | Kind::Closure(v) => Ok(v),
            // A coroutine's captures (its state and body area are fields after them).
            Kind::Coroutine(v, _) => Ok(v),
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
            TagEncoding::Direct if ir == TY_I128 => {
                // A 128-bit tag (`repr(u128)`): compared at its width.
                let Kind::Adt(adt) = self.cx.kind_of(t) else { return Err("tagged non-ADT".into()) };
                let res = self.tmp(TY_I64);
                let done = self.b.new_block();
                for (i, &d) in adt.discrs.iter().enumerate() {
                    let next = self.b.new_block();
                    let cd = self.konst128(d);
                    self.b.jmp_cmp(OP_JMP_NE, TY_I128, raw, cd, next);
                    let ci = self.konst(TY_I64, i as u64);
                    self.b.copy(TY_I64, res, ci);
                    self.goto(done);
                    self.b.place(next);
                }
                self.enter(done);
                Ok(res)
            }
            TagEncoding::Direct => {
                let Kind::Adt(adt) = self.cx.kind_of(t) else { return Err("tagged non-ADT".into()) };
                let sz = tsize(ir) as u64 * 8;
                let mask = if sz >= 64 { u64::MAX } else { (1u64 << sz) - 1 };
                if adt.discrs.iter().enumerate().all(|(i, &d)| d as u64 & mask == i as u64) {
                    return Ok(t64);
                }
                // Contiguous-offset non-128-bit enums (e.g. `core::cmp::Ordering`: `-1, 0, 1` -> `raw + 1`):
                // decode in 1 wrapping add/sub with zero branches or basic blocks.
                if ir != TY_I128 && adt.discrs.len() >= 2 {
                    let base = adt.discrs[0] as u64 & mask;
                    if adt.discrs.iter().enumerate().all(|(i, &d)| base.wrapping_add(i as u64) & mask == (d as u64) & mask)
                    {
                        let shifted = self.tmp(ir);
                        if base == mask {
                            let one = self.konst(ir, 1);
                            self.b.bin(OP_ADD, ir, shifted, raw, one);
                        } else {
                            let bc = self.konst(ir, base);
                            self.b.bin(OP_SUB, ir, shifted, raw, bc);
                        }
                        return Ok(self.zext64(shifted, ir));
                    }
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
                // At the tag's width: a 128-bit niche (`Option<NonZero<u128>>`) compared on its low 64 bits took
                // `1 << 64` for `None` (and made `u128::ilog2` panic there).
                let wide = ir == TY_I128;
                let nstart = if wide { self.konst128(niche_start) } else { self.konst(ir, niche_start as u64) };
                if !wide {
                    // Branchless 0-block decode for all `<= 64`-bit niches (`Option<&T>`, `Option<NonNull<T>>`,
                    // `Option<Box<T>>`, `Option<NonZero<T>>`, `Result<NonNull<T>, E>`): collapses with `fuse_icmp_jmp`
                    // into a single `cbz`/`cbnz` on `if let Some(...)` / `while let Some(...)`.
                    if lo == hi {
                        if lo == 0 && untagged_variant == 1 {
                            let c = self.b.cmp_new(OP_ICMP_NE, ir, raw, nstart);
                            return Ok(self.zext64(c, TY_I8));
                        }
                        if lo == 1 && untagged_variant == 0 {
                            let c = self.b.cmp_new(OP_ICMP_EQ, ir, raw, nstart);
                            return Ok(self.zext64(c, TY_I8));
                        }
                        let eq = self.b.cmp_new(OP_ICMP_EQ, ir, raw, nstart);
                        let eq64 = self.zext64(eq, TY_I8);
                        let mask = self.tmp(TY_I64);
                        self.b.op(OP_NEG, TY_I64, 0, mask, eq64, 0);
                        let diff = self.konst(TY_I64, (lo ^ untagged_variant) as u64);
                        let masked = self.tmp(TY_I64);
                        self.b.bin(OP_AND, TY_I64, masked, diff, mask);
                        let u = self.konst(TY_I64, untagged_variant as u64);
                        let res = self.tmp(TY_I64);
                        self.b.bin(OP_XOR, TY_I64, res, u, masked);
                        return Ok(res);
                    }
                    let rel = self.tmp(ir);
                    self.b.bin(OP_SUB, ir, rel, raw, nstart);
                    let rel64 = self.zext64(rel, ir);
                    let span = self.konst(TY_I64, (hi - lo) as u64);
                    let in_niche = self.b.cmp_new(OP_ICMP_ULE, TY_I64, rel64, span);
                    let in64 = self.zext64(in_niche, TY_I8);
                    let mask = self.tmp(TY_I64);
                    self.b.op(OP_NEG, TY_I64, 0, mask, in64, 0);
                    let niche_v = if lo == 0 {
                        rel64
                    } else {
                        let lo_c = self.konst(TY_I64, lo as u64);
                        let nv = self.tmp(TY_I64);
                        self.b.bin(OP_ADD, TY_I64, nv, rel64, lo_c);
                        nv
                    };
                    let u = self.konst(TY_I64, untagged_variant as u64);
                    let diff = self.tmp(TY_I64);
                    self.b.bin(OP_XOR, TY_I64, diff, niche_v, u);
                    let masked = self.tmp(TY_I64);
                    self.b.bin(OP_AND, TY_I64, masked, diff, mask);
                    let res = self.tmp(TY_I64);
                    self.b.bin(OP_XOR, TY_I64, res, u, masked);
                    return Ok(res);
                }
                let rel = self.tmp(ir);
                self.b.bin(OP_SUB, ir, rel, raw, nstart);
                let rel64 = self.zext64(rel, ir);
                let span = self.konst128((hi - lo) as u128);
                let res = self.tmp(TY_I64);
                let (is_niche, other, done) = (self.b.new_block(), self.b.new_block(), self.b.new_block());
                self.b.jmp_cmp(OP_JMP_ULE, TY_I128, rel, span, is_niche);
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
                if ir == TY_I128 {
                    let c = self.konst128(adt.discrs[vi]);
                    self.st(pl.at(toff), ir, c);
                    return Ok(());
                }
                adt.discrs[vi] as u64
            }
            TagEncoding::Niche { untagged_variant, niche_variants: (lo, _), niche_start } => {
                if vi == untagged_variant {
                    return Ok(());
                }
                let v = niche_start.wrapping_add((vi - lo) as u128);
                if ir == TY_I128 {
                    let c = self.konst128(v);
                    self.st(pl.at(toff), ir, c);
                    return Ok(());
                }
                v as u64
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
        // The unsized last field of a value behind a fat pointer: its offset is static unless its alignment comes from
        // a vtable (a `dyn` tail, possibly inside nested structs). Then the layout's offset is the unadjusted one
        // (`dyn` has alignment 1 there), rounded up at run time to the field's dynamic alignment, as rustc's
        // `project_field` does.
        if let Some(m) = pl.meta
            && !tl.l.is_sized()
            && let Ok(tys) = self.field_tys(t, vi)
            && fi + 1 == tys.len()
        {
            if self.cx.dyn_tail(tys[fi]) {
                let (_, mut a) = self.size_align_of_val(tys[fi], m)?;
                if let Some(p) = self.pack_of(t) {
                    a = self.umin(a, p);
                }
                let base = self.addr(pl);
                let o = self.konst(TY_I64, off as u64);
                let o = self.align_up(o, a);
                let p = self.b.bin_new(OP_ADD, TY_I64, base, o);
                return Ok(Pl { b: crate::fx::Base::Ptr(p), off: 0, meta: Some(m) });
            }
            if self.cx.is_unsized(tys[fi]) {
                return Ok(Pl { meta: Some(m), ..pl.at(off) });
            }
        }
        Ok(pl.at(off))
    }

    /// `repr(packed(N))` of an ADT type.
    fn pack_of(&mut self, t: u32) -> Option<u64> {
        match self.cx.kind_of(t) {
            Kind::Adt(a) => a.repr.pack,
            _ => None,
        }
    }

    /// `min(a, n)` of an `I64` slot and a constant.
    fn umin(&mut self, a: Slot, n: u64) -> Slot {
        let d = self.b.slot(TY_I64);
        self.b.copy(TY_I64, d, a);
        let c = self.konst(TY_I64, n);
        let done = self.b.new_block();
        self.b.jmp_cmp(OP_JMP_ULT, TY_I64, a, c, done);
        self.b.copy(TY_I64, d, c);
        self.enter(done);
        d
    }

    /// `(v + a - 1) & !(a - 1)` for a power of two `a` (`I64` slots).
    fn align_up(&mut self, v: Slot, a: Slot) -> Slot {
        let one = self.konst(TY_I64, 1);
        let am1 = self.b.bin_new(OP_SUB, TY_I64, a, one);
        let s = self.b.bin_new(OP_ADD, TY_I64, v, am1);
        let mask = self.b.slot(TY_I64);
        self.b.op(OP_NOT, TY_I64, 0, mask, am1, 0);
        self.b.bin_new(OP_AND, TY_I64, s, mask)
    }

    /// rustc's `size_and_align_of_dst`: the size and alignment (`I64` slots) of a value of the unsized type `t` whose
    /// pointer metadata is `meta` (a length or a vtable: drop, size, align). A struct or tuple with an unsized last
    /// field is the field's unadjusted offset plus the field's own size, rounded up to the larger of the two
    /// alignments (the field's capped by `repr(packed)`).
    pub fn size_align_of_val(&mut self, t: u32, meta: Slot) -> R<(Slot, Slot)> {
        match self.cx.kind_of(t) {
            Kind::Slice(e) => {
                let etl = self.tl(e)?;
                let sz = self.konst(TY_I64, etl.size as u64);
                Ok((self.b.bin_new(OP_MUL, TY_I64, meta, sz), self.konst(TY_I64, etl.align as u64)))
            }
            Kind::Str => Ok((meta, self.konst(TY_I64, 1))),
            Kind::Dyn => {
                let (s, a) = (self.tmp(TY_I64), self.tmp(TY_I64));
                self.b.load(TY_I64, s, meta, 8);
                self.b.load(TY_I64, a, meta, 16);
                Ok((s, a))
            }
            Kind::Adt(_) | Kind::Tuple(_) => {
                let tys = self.field_tys(t, 0)?;
                let last = tys.len().checked_sub(1).ok_or("size_of_val of an unsized type without fields")?;
                let tl = self.tl(t)?;
                let off = self.field_off(&tl, 0, last)?;
                let (us, mut ua) = self.size_align_of_val(tys[last], meta)?;
                if let Some(p) = self.pack_of(t) {
                    ua = self.umin(ua, p);
                }
                // max(the struct's static alignment, the field's)
                let fa = self.b.slot(TY_I64);
                let sa = self.konst(TY_I64, tl.align as u64);
                self.b.copy(TY_I64, fa, sa);
                let done = self.b.new_block();
                self.b.jmp_cmp(OP_JMP_ULT, TY_I64, ua, sa, done);
                self.b.copy(TY_I64, fa, ua);
                self.enter(done);
                let o = self.konst(TY_I64, off as u64);
                let s = self.b.bin_new(OP_ADD, TY_I64, o, us);
                Ok((self.align_up(s, fa), fa))
            }
            _ => Err(format!("size_of_val of {}", self.cx.show(t))),
        }
    }
}
