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
        let mut kind = self.cx.kind_of(t);
        if let Kind::Adt(ref a) = kind
            && a.variants.get(vi).is_some_and(|v| v.iter().any(|&f| self.cx.field_has_uneval(f)))
        {
            self.cx.shapes_seen.remove(&t);
            self.cx.prepare_compound_layout(t)?;
            kind = self.cx.kind_of(t);
        }
        match kind {
            // A pattern-typed field (`NonZeroU8Inner(u8 is 1..)`, `Duration`'s nanoseconds) holds a value of its base
            // type: bindings, borrows and copies of it are of the base type (the layout keeps the niche).
            Kind::Adt(a) => match a.variants.get(vi) {
                Some(v) => Ok(v.iter().map(|&f| self.cx.lc.tcx.unpat(f)).collect()),
                None => Err("variant out of range".into()),
            },
            Kind::Tuple(v) | Kind::Closure(v) => {
                if v.iter().any(|&f| self.cx.field_has_uneval(f)) {
                    v.into_iter()
                        .map(|f| if self.cx.field_has_uneval(f) { self.cx.eval_consts(f, &[]) } else { Ok(f) })
                        .collect()
                } else {
                    Ok(v)
                }
            }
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
            TagEncoding::Direct => {
                let Kind::Adt(adt) = self.cx.kind_of(t) else { return Err("tagged non-ADT".into()) };
                let sz = tsize(ir) as u64 * 8;
                let mask = if sz >= 64 { u64::MAX } else { (1u64 << sz) - 1 };
                if ir != TY_I128 {
                    if adt.discrs.iter().enumerate().all(|(i, &d)| d as u64 & mask == i as u64) {
                        return Ok(t64);
                    }
                    // Contiguous-offset enums (e.g. `Ordering`: `-1, 0, 1` -> `raw + 1`): 1 wrapping add/sub.
                    if adt.discrs.len() >= 2 {
                        let base = adt.discrs[0] as u64 & mask;
                        if adt.discrs.iter().enumerate().all(|(i, &d)| base.wrapping_add(i as u64) & mask == d as u64 & mask) {
                            let shifted = if base == mask {
                                let one = self.konst(ir, 1);
                                self.b.bin_new(OP_ADD, ir, raw, one)
                            } else {
                                let bc = self.konst(ir, base);
                                self.b.bin_new(OP_SUB, ir, raw, bc)
                            };
                            return Ok(self.zext64(shifted, ir));
                        }
                    }
                }
                let (cmp_ty, lhs) = if ir == TY_I128 { (TY_I128, raw) } else { (TY_I64, t64) };
                let res = self.tmp(TY_I64);
                let done = self.b.new_block();
                for (i, &d) in adt.discrs.iter().enumerate() {
                    let next = self.b.new_block();
                    let cd = if ir == TY_I128 { self.konst128(d) } else { self.konst(TY_I64, d as u64 & mask) };
                    self.b.jmp_cmp(OP_JMP_NE, cmp_ty, lhs, cd, next);
                    let ci = self.konst(TY_I64, i as u64);
                    self.b.copy(TY_I64, res, ci);
                    self.goto(done);
                    self.b.place(next);
                }
                self.enter(done);
                Ok(res)
            }
            TagEncoding::Niche { untagged_variant, niche_variants: (lo, hi), niche_start } => {
                let wide = ir == TY_I128;
                let nstart = if wide { self.konst128(niche_start) } else { self.konst(ir, niche_start as u64) };
                if !wide {
                    // Branchless decode for `<= 64`-bit niches (folds into `cbz`/`cbnz` via `fuse_icmp_jmp`).
                    if lo == hi && ((lo == 0 && untagged_variant == 1) || (lo == 1 && untagged_variant == 0)) {
                        let c = self.b.cmp_new(if lo == 0 { OP_ICMP_NE } else { OP_ICMP_EQ }, ir, raw, nstart);
                        return Ok(self.zext64(c, TY_I8));
                    }
                    let u = self.konst(TY_I64, untagged_variant as u64);
                    let (in_niche, diff) = if lo == hi {
                        (self.b.cmp_new(OP_ICMP_EQ, ir, raw, nstart), self.konst(TY_I64, (lo ^ untagged_variant) as u64))
                    } else {
                        let rel = self.b.bin_new(OP_SUB, ir, raw, nstart);
                        let rel64 = self.zext64(rel, ir);
                        let span = self.konst(TY_I64, (hi - lo) as u64);
                        let hit = self.b.cmp_new(OP_ICMP_ULE, TY_I64, rel64, span);
                        let niche_v = if lo == 0 {
                            rel64
                        } else {
                            let lo_c = self.konst(TY_I64, lo as u64);
                            self.b.bin_new(OP_ADD, TY_I64, rel64, lo_c)
                        };
                        (hit, self.b.bin_new(OP_XOR, TY_I64, niche_v, u))
                    };
                    let in64 = self.zext64(in_niche, TY_I8);
                    let mask = self.tmp(TY_I64);
                    self.b.op(OP_NEG, TY_I64, 0, mask, in64, 0);
                    let masked = self.b.bin_new(OP_AND, TY_I64, diff, mask);
                    return Ok(self.b.bin_new(OP_XOR, TY_I64, u, masked));
                }
                let rel = self.b.bin_new(OP_SUB, ir, raw, nstart);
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
            TagEncoding::LowBitPtr { tag_mask, ptr_variant_mask, .. } => {
                let n_variants = match &tl.l.variants {
                    Variants::Multiple { variants, .. } => variants.len(),
                    _ => 0,
                };
                let m = self.konst(TY_I64, tag_mask);
                let tag = self.b.bin_new(OP_AND, TY_I64, t64, m);
                let all_ptr_mask = if n_variants >= 64 { u64::MAX } else { (1u64 << n_variants) - 1 };
                if ptr_variant_mask == all_ptr_mask {
                    return Ok(tag);
                }
                let ptr_mask = self.konst(TY_I64, !tag_mask);
                let ptr = self.b.bin_new(OP_AND, TY_I64, t64, ptr_mask);
                let zero = self.konst(TY_I64, 0);
                let res = self.tmp(TY_I64);
                let n_ptr = ptr_variant_mask.count_ones() as u8;
                let n_sent = n_variants.saturating_sub(n_ptr as usize) as u8;
                // Wave 115 fast path (multi-bit 2..=8 variant `LowBitPtr`): when pointer variants occupy contiguous
                // indices `0..n_ptr` and ZST sentinels occupy `n_ptr..n_variants` (the standard Rust layout), decode
                // with ONE single branch (if-convertible to a single `csel`) instead of an `O(n_variants)` chain:
                //   ptr != 0 => variant = tag
                //   ptr == 0 => variant = n_ptr + tag (or constant `n_ptr` when `n_sent == 1`).
                if (n_ptr as usize) < 64 && ptr_variant_mask == (1u64 << n_ptr) - 1 {
                    let b_done = self.b.new_block();
                    self.b.copy(TY_I64, res, tag);
                    self.b.jmp_cmp(OP_JMP_NE, TY_I64, ptr, zero, b_done);
                    if n_sent <= 1 {
                        let cv = self.konst(TY_I64, n_ptr as u64);
                        self.b.copy(TY_I64, res, cv);
                    } else {
                        let base = self.konst(TY_I64, n_ptr as u64);
                        self.b.bin(OP_ADD, TY_I64, res, tag, base);
                    }
                    self.enter(b_done);
                    return Ok(res);
                }
                let (b_sent, b_done) = (self.b.new_block(), self.b.new_block());
                self.b.jmp_cmp(OP_JMP_EQ, TY_I64, ptr, zero, b_sent);
                // Pointer variant branch (`ptr != 0`): map `tag` -> `tag`-th set bit of `ptr_variant_mask`.
                for code in 0..n_ptr {
                    if let Some(v) = TagEncoding::low_bit_ptr_variant_of(ptr_variant_mask, true, code, n_variants) {
                        let next = self.b.new_block();
                        let cc = self.konst(TY_I64, code as u64);
                        self.b.jmp_cmp(OP_JMP_NE, TY_I64, tag, cc, next);
                        let cv = self.konst(TY_I64, v as u64);
                        self.b.copy(TY_I64, res, cv);
                        self.goto(b_done);
                        self.b.place(next);
                    }
                }
                self.goto(b_done);
                // Sentinel/ZST variant branch (`ptr == 0`): map `tag` -> `tag`-th clear bit of `ptr_variant_mask`.
                self.b.place(b_sent);
                for code in 0..n_sent {
                    if let Some(v) = TagEncoding::low_bit_ptr_variant_of(ptr_variant_mask, false, code, n_variants) {
                        let next = self.b.new_block();
                        let cc = self.konst(TY_I64, code as u64);
                        self.b.jmp_cmp(OP_JMP_NE, TY_I64, tag, cc, next);
                        let cv = self.konst(TY_I64, v as u64);
                        self.b.copy(TY_I64, res, cv);
                        self.goto(b_done);
                        self.b.place(next);
                    }
                }
                self.enter(b_done);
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
        let val: u128 = match *tag_encoding {
            TagEncoding::Direct => {
                let Kind::Adt(adt) = self.cx.kind_of(t) else { return Err("tagged non-ADT".into()) };
                adt.discrs[vi]
            }
            TagEncoding::Niche { untagged_variant, niche_variants: (lo, _), niche_start } => {
                if vi == untagged_variant {
                    return Ok(());
                }
                niche_start.wrapping_add((vi - lo) as u128)
            }
            TagEncoding::LowBitPtr { ptr_variant_mask, .. } => {
                let (is_ptr, code) = TagEncoding::low_bit_ptr_variant_code(ptr_variant_mask, vi);
                if is_ptr {
                    if code != 0 {
                        let raw = self.ld(pl.at(toff), TY_I64);
                        let c = self.konst(TY_I64, code as u64);
                        let tagged = self.b.bin_new(OP_OR, TY_I64, raw, c);
                        self.st(pl.at(toff), TY_I64, tagged);
                    }
                    return Ok(());
                }
                code as u128
            }
        };
        let c = if ir == TY_I128 { self.konst128(val) } else { self.konst(ir, val as u64) };
        self.st(pl.at(toff), ir, c);
        Ok(())
    }

    /// Raw storage address of field `fi` of variant `vi` without stripping [`TagEncoding::LowBitPtr`] low tag bits.
    /// Used exclusively when writing payload fields into freshly constructed enum storage prior to [`Self::set_variant`].
    pub fn field_pl_raw(&mut self, pl: Pl, t: u32, vi: usize, fi: usize) -> R<Pl> {
        let tl = self.tl(t)?;
        let off = self.field_off(&tl, vi, fi).map_err(|e| format!("{e} (ty={}, vi={vi})", self.cx.show(t)))?;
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
                let ty = self.step_ty();
                let p = self.b.bin_new(OP_ADD, ty, base, o);
                return Ok(Pl { b: crate::fx::Base::Ptr(p), off: 0, meta: Some(m) });
            }
            if self.cx.is_unsized(tys[fi]) {
                return Ok(Pl { meta: Some(m), ..pl.at(off) });
            }
        }
        Ok(pl.at(off))
    }

    /// The place of field `fi` of variant `vi` of the value at `pl` of type `t`.
    /// For [`TagEncoding::LowBitPtr`] pointer variants with non-zero tag bits, strips `raw & !tag_mask` into a fresh
    /// 8-byte stack slot so every reader (`match`, `pat_bind`, `drop`, `?`, `moves`, etc.) observes the clean aligned
    /// pointer (never a tagged pointer address!).
    pub fn field_pl(&mut self, pl: Pl, t: u32, vi: usize, fi: usize) -> R<Pl> {
        let tl = self.tl(t)?;
        if let Variants::Multiple { tag_encoding: TagEncoding::LowBitPtr { tag_mask, ptr_variant_mask, .. }, .. } =
            tl.l.variants
        {
            let (is_ptr, code) = TagEncoding::low_bit_ptr_variant_code(ptr_variant_mask, vi);
            if is_ptr && code != 0 {
                let ftys = self.field_tys(t, vi)?;
                if let Some(&ft) = ftys.get(fi)
                    && self.tl(ft)?.size == 8
                {
                    let raw = self.ld(pl, TY_I64);
                    let mask = self.konst(TY_I64, !tag_mask);
                    let clean = self.b.bin_new(OP_AND, TY_I64, raw, mask);
                    return Ok(Pl { b: crate::fx::Base::Fr(clean), off: 0, meta: None });
                }
            }
        }
        self.field_pl_raw(pl, t, vi, fi)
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

#[cfg(test)]
mod tests {
    use concorde_codegen::builder::FuncBuilder;
    use concorde_codegen::ir::{Caps, ModuleBuf};
    use concorde_codegen::opcodes::{
        OP_ADD, OP_AND, OP_JMP_EQ, OP_JMP_NE, OP_LOAD, OP_OR, OP_STORE, TY_I64, TY_PTR,
    };
    use concorde_gpu::MetalContext;
    use concorde_layout::abi::{Primitive, Scalar, WrappingRange};
    use concorde_layout::data::{Layout, TagEncoding, Variants};
    use concorde_layout::optimize::{
        ClosedWorldCert, LayoutTarget, PtrVariantShape, build_low_bit_ptr_layout, plan_pointer_tagged_enum,
    };
    use concorde_layout::repr::Repr;
    use std::sync::Arc;

    fn nonnull_ptr_layout() -> Arc<Layout> {
        let s = Scalar::Initialized {
            value: Primitive::Pointer,
            valid_range: WrappingRange { start: 1, end: u64::MAX as u128 },
        };
        Arc::new(Layout::scalar(s))
    }

    fn zst_layout() -> Arc<Layout> {
        Arc::new(Layout::unit(true))
    }

    #[test]
    fn wave111_low_bit_ptr_enum_and_nested_option_pack_8b_and_execute_live_arm64_jit() {
        // 1. Verify layout compression:
        //    - `Either<&u64, &u64>` (`16B -> 8B`) with `TagEncoding::LowBitPtr { tag_bits: 1, tag_mask: 1, ptr_variant_mask: 0b11 }`
        //    - Preserved null niche `0` on `either_l.largest_niche` -> `Option<Either<&u64, &u64>>` packs `24B -> 8B`!
        let ptr_l = nonnull_ptr_layout();
        let zst_l = zst_layout();
        let cert = ClosedWorldCert {
            is_closed_world: true,
            no_ref_borrow_of_payload: true,
            no_ffi_escape: true,
            no_raw_ptr_identity: false,
        };
        let repr = Repr::default();
        let shapes = [
            PtrVariantShape::NonNullThinPtr { pointee_align: 8 },
            PtrVariantShape::NonNullThinPtr { pointee_align: 8 },
        ];
        let plan = plan_pointer_tagged_enum(&repr, &shapes, 16, LayoutTarget::Arm64Macos, cert)
            .expect("Either<&u64, &u64> must plan LowBitPtr");
        let either_l = Arc::new(
            build_low_bit_ptr_layout(&[vec![ptr_l.clone()], vec![ptr_l.clone()]], &plan)
                .expect("build_low_bit_ptr_layout"),
        );
        assert_eq!(either_l.size, 8);
        assert_eq!(either_l.align, 8);
        let Variants::Multiple {
            tag_encoding: TagEncoding::LowBitPtr { tag_bits, tag_mask, ptr_variant_mask },
            ..
        } = either_l.variants
        else {
            panic!("expected TagEncoding::LowBitPtr");
        };
        assert_eq!((tag_bits, tag_mask, ptr_variant_mask), (1, 1, 0b11));
        // Preserved null niche (`0`) allows `Option<Either<&u64, &u64>>` to pack `24B -> 8B` with zero tag overhead!
        let niche = either_l.largest_niche.expect("all-ptr LowBitPtr enum must preserve null niche 0");
        assert_eq!(niche.offset, 0);
        assert!(niche.available() >= 1);

        // Also verify mixed 3-variant enum `{ Leaf(&u64), Branch(&u64), Empty }` (`16B -> 8B`, ptr_variant_mask = 0b011).
        let mix_shapes = [
            PtrVariantShape::NonNullThinPtr { pointee_align: 8 },
            PtrVariantShape::NonNullThinPtr { pointee_align: 8 },
            PtrVariantShape::Zst,
        ];
        let mix_plan = plan_pointer_tagged_enum(&repr, &mix_shapes, 16, LayoutTarget::Arm64Macos, cert)
            .expect("mixed 3-variant enum must plan LowBitPtr");
        let mix_l = build_low_bit_ptr_layout(
            &[vec![ptr_l.clone()], vec![ptr_l], vec![zst_l]],
            &mix_plan,
        )
        .expect("mixed LowBitPtr layout");
        assert_eq!(mix_l.size, 8);
        assert!(matches!(
            mix_l.variants,
            Variants::Multiple { tag_encoding: TagEncoding::LowBitPtr { tag_bits: 1, tag_mask: 1, ptr_variant_mask: 0b011 }, .. }
        ));

        // 2. Build & execute live ARM64 JIT exercising the exact `LowBitPtr` IR encoding/decoding/stripping:
        //    `entry(sel: i64, val: i64) -> i64`:
        //      Stores `val` in 8-byte aligned local `a`, `val + 100` in 8-byte aligned local `b`.
        //      Constructs 8-byte `Option<Either<&u64, &u64>>`:
        //        sel == 0 => None (0)
        //        sel == 1 => Some(Left(&a))  => (&a) | 0
        //        sel == 2 => Some(Right(&b)) => (&b) | 1  (low bit set!)
        //      Matches Option -> matches Either (`word & 1`) -> strips (`word & !1`) -> dereferences `*ptr` ->
        //      simulates Drop writing `*drop_ctr = *ptr` on stripped ptr -> returns:
        //        sel == 0 => -1
        //        sel == 1 => (*&a) + 10
        //        sel == 2 => (*&b) + 20   (would SIGBUS/garbage if `&b | 1` wasn't stripped!)
        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 4096, funcs: 16, blocks: 128 }).unwrap();
        let drop_log = m.add_data(&0i64.to_le_bytes(), 8);
        let entry = m.declare_func();
        {
            let mut b = FuncBuilder::new(&mut m, entry, 0);
            let sel = b.param(TY_I64, 0);
            let val = b.param(TY_I64, 1);

            let local_a = b.slot_bytes(8, 8);
            let local_b = b.slot_bytes(8, 8);
            b.copy(TY_I64, local_a, val);
            let k100 = b.konst_new(TY_I64, 100);
            let vb = b.bin_new(OP_ADD, TY_I64, val, k100);
            b.copy(TY_I64, local_b, vb);

            // 8-byte `opt_either` slot!
            let opt_either = b.slot_bytes(8, 8);
            let b_none = b.new_block();
            let b_left = b.new_block();
            let b_right = b.new_block();
            let b_match = b.new_block();

            let k0 = b.konst_new(TY_I64, 0);
            let k1 = b.konst_new(TY_I64, 1);
            b.jmp_cmp(OP_JMP_EQ, TY_I64, sel, k0, b_none);
            b.jmp_cmp(OP_JMP_EQ, TY_I64, sel, k1, b_left);
            b.br(b_right);

            // Construct `None` (niche sentinel 0)
            b.place(b_none);
            b.copy(TY_I64, opt_either, k0);
            b.br(b_match);

            // Construct `Some(Left(&local_a))`: `field_pl_raw` writes `&local_a`, `set_variant(0)` is 0-op (`code==0`)
            b.place(b_left);
            let pa = b.slot(TY_PTR);
            b.frame_addr(pa, local_a);
            b.copy(TY_I64, opt_either, pa);
            b.br(b_match);

            // Construct `Some(Right(&local_b))`: `field_pl_raw` writes `&local_b`, `set_variant(1)` ORs `code=1`
            b.place(b_right);
            let pb = b.slot(TY_PTR);
            b.frame_addr(pb, local_b);
            let (is_ptr, code1) = TagEncoding::low_bit_ptr_variant_code(ptr_variant_mask, 1);
            assert!(is_ptr && code1 == 1);
            let c_code1 = b.konst_new(TY_I64, code1 as u64);
            let tagged = b.bin_new(OP_OR, TY_I64, pb, c_code1);
            b.copy(TY_I64, opt_either, tagged);
            b.br(b_match);

            // Match `Option<Either<&u64, &u64>>`:
            b.place(b_match);
            let b_is_none = b.new_block();
            let b_is_right = b.new_block();
            b.jmp_cmp(OP_JMP_EQ, TY_I64, opt_either, k0, b_is_none);

            // `variant_index` fast path: `tag = opt_either & tag_mask`
            let c_tmask = b.konst_new(TY_I64, tag_mask);
            let tag = b.bin_new(OP_AND, TY_I64, opt_either, c_tmask);
            b.jmp_cmp(OP_JMP_NE, TY_I64, tag, k0, b_is_right);

            // Arm `Some(Left(p))`: `code == 0`, no strip needed; load `*p + 10`
            let loaded_l = b.slot(TY_I64);
            b.op(OP_LOAD, TY_I64, 0, loaded_l, opt_either, 0);
            let k10 = b.konst_new(TY_I64, 10);
            let res_l = b.bin_new(OP_ADD, TY_I64, loaded_l, k10);
            b.ret_val(TY_I64, res_l);

            // Arm `Some(Right(p))`: `field_pl` strips `clean = opt_either & !tag_mask`, deref `*clean`,
            // record in `drop_log`, return `*clean + 20`
            b.place(b_is_right);
            let c_pmask = b.konst_new(TY_I64, !tag_mask);
            let clean = b.bin_new(OP_AND, TY_I64, opt_either, c_pmask);
            let loaded_r = b.slot(TY_I64);
            b.op(OP_LOAD, TY_I64, 0, loaded_r, clean, 0);
            let dlp = b.slot(TY_PTR);
            b.global_addr(dlp, false, drop_log);
            b.op(OP_STORE, TY_I64, 0, dlp, loaded_r, 0);
            let k20 = b.konst_new(TY_I64, 20);
            let res_r = b.bin_new(OP_ADD, TY_I64, loaded_r, k20);
            b.ret_val(TY_I64, res_r);

            // Arm `None`: return -1
            b.place(b_is_none);
            let km1 = b.konst_new(TY_I64, (-1i64) as u64);
            b.ret_val(TY_I64, km1);
            b.finish();
        }
        m.entry_func = entry.0;

        #[cfg(target_arch = "aarch64")]
        {
            use crate::opt::OptCfg;
            use crate::worklist::opt_mode;
            use concorde_codegen::jit::{JitConfig, JitImage};
            use concorde_codegen::patch::sym_hash;
            m.names = vec![Box::default(); m.n_funcs];
            m.names[entry.0 as usize] = "_entry".into();
            let mut plan = concorde_codegen::strip::Funcs::reachable(&m);
            crate::peephole::optimize_and_prune_reachable(
                &mut m,
                &mut plan,
                false,
                true,
                true,
                false,
                OptCfg::from_mode(opt_mode::O2, false),
            );
            let mut jit = JitImage::load(&m, JitConfig { dead_strip: false, ..JitConfig::default() })
                .expect("jit load");
            let sym = sym_hash("_entry");
            assert_eq!(jit.call_i64(sym, 0, 7).expect("None"), -1);
            assert_eq!(jit.call_i64(sym, 1, 7).expect("Some(Left(&7))"), 17);
            assert_eq!(jit.call_i64(sym, 2, 7).expect("Some(Right(&107))"), 127);
        }
    }

    #[test]
    fn wave115_multibit_low_bit_ptr_4_and_8_variant_contiguous_discriminant_live_jit() {
        use concorde_codegen::builder::FuncBuilder;
        use concorde_codegen::ir::{Caps, ModuleBuf};
        use concorde_codegen::opcodes::{OP_ADD, OP_AND, OP_JMP_EQ, OP_JMP_NE, OP_LOAD, OP_OR, TY_I64, TY_PTR};
        use concorde_gpu::MetalContext;
        use concorde_layout::data::TagEncoding;

        // Verify exact mathematical equivalence of the Wave 115 O(1) contiguous-ptr fast path against
        // `TagEncoding::low_bit_ptr_variant_code` / `low_bit_ptr_variant_of` for 2-bit (4-variant) and 3-bit
        // (8-variant) `LowBitPtr` encodings!
        for &(tag_mask, ptr_mask, n_variants) in &[
            (0b11u64, 0b0111u64, 4usize),          // 3 ptrs + 1 ZST
            (0b11u64, 0b0011u64, 4usize),          // 2 ptrs + 2 ZSTs
            (0b111u64, 0b0111_1111u64, 8usize),    // 7 ptrs + 1 ZST
            (0b111u64, 0b0011_1111u64, 8usize),    // 6 ptrs + 2 ZSTs
        ] {
            let n_ptr = ptr_mask.count_ones() as usize;
            for vi in 0..n_variants {
                let (is_ptr, code) = TagEncoding::low_bit_ptr_variant_code(ptr_mask, vi);
                let raw = if is_ptr { 0x1000_0000u64 | (code as u64) } else { code as u64 };
                let tag = raw & tag_mask;
                let ptr = raw & !tag_mask;
                let decoded = if ptr != 0 { tag as usize } else { n_ptr + tag as usize };
                assert_eq!(decoded, vi, "fast path mismatch for mask={ptr_mask:#b}, vi={vi}");
                assert_eq!(
                    TagEncoding::low_bit_ptr_variant_of(ptr_mask, is_ptr, code, n_variants),
                    Some(vi)
                );
            }
        }

        // Live ARM64 JIT test exercising the exact 2-bit 4-variant (`3 ptrs + 1 ZST`, `tag_mask = 0b11`,
        // `ptr_variant_mask = 0b0111`) single-branch discriminant decode + pointer strip + deref!
        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 2048, funcs: 16, blocks: 128 }).unwrap();
        let entry = m.declare_func();
        {
            let mut b = FuncBuilder::new(&mut m, entry, 0);
            let which = b.param(TY_I64, 0); // 0 => V0(&val), 1 => V1(&val+10), 2 => V2(&val+20), 3 => Empty
            let val = b.param(TY_I64, 1);

            let s0 = b.slot(TY_I64);
            let s1 = b.slot(TY_I64);
            let s2 = b.slot(TY_I64);
            let k10 = b.konst_new(TY_I64, 10);
            let k20 = b.konst_new(TY_I64, 20);
            b.copy(TY_I64, s0, val);
            b.bin(OP_ADD, TY_I64, s1, val, k10);
            b.bin(OP_ADD, TY_I64, s2, val, k20);

            let p0 = b.slot(TY_PTR);
            let p1 = b.slot(TY_PTR);
            let p2 = b.slot(TY_PTR);
            b.frame_addr(p0, s0);
            b.frame_addr(p1, s1);
            b.frame_addr(p2, s2);
            let tagged = b.slot(TY_I64);

            let (b_v1, b_v2, b_v3, b_dec) = (b.new_block(), b.new_block(), b.new_block(), b.new_block());
            let c0 = b.konst_new(TY_I64, 0);
            let c1 = b.konst_new(TY_I64, 1);
            let c2 = b.konst_new(TY_I64, 2);
            b.jmp_cmp(OP_JMP_NE, TY_I64, which, c0, b_v1);
            b.copy(TY_I64, tagged, p0); // tag 0
            b.br(b_dec);

            b.place(b_v1);
            b.jmp_cmp(OP_JMP_NE, TY_I64, which, c1, b_v2);
            let t1 = b.bin_new(OP_OR, TY_I64, p1, c1); // ptr | 1
            b.copy(TY_I64, tagged, t1);
            b.br(b_dec);

            b.place(b_v2);
            b.jmp_cmp(OP_JMP_NE, TY_I64, which, c2, b_v3);
            let t2 = b.bin_new(OP_OR, TY_I64, p2, c2); // ptr | 2
            b.copy(TY_I64, tagged, t2);
            b.br(b_dec);

            b.place(b_v3);
            b.copy(TY_I64, tagged, c0); // sentinel 0 (`Empty` -> variant 3)
            b.br(b_dec);

            // Wave 115 single-branch contiguous discriminant decode:
            b.place(b_dec);
            let c_tmask = b.konst_new(TY_I64, 0b11);
            let c_pmask = b.konst_new(TY_I64, !0b11u64);
            let tag = b.bin_new(OP_AND, TY_I64, tagged, c_tmask);
            let ptr = b.bin_new(OP_AND, TY_I64, tagged, c_pmask);
            let discr = b.slot(TY_I64);
            b.copy(TY_I64, discr, tag);
            let b_done = b.new_block();
            b.jmp_cmp(OP_JMP_NE, TY_I64, ptr, c0, b_done);
            let c3 = b.konst_new(TY_I64, 3);
            b.copy(TY_I64, discr, c3);
            b.place(b_done);

            let b_empty = b.new_block();
            b.jmp_cmp(OP_JMP_EQ, TY_I64, discr, c3, b_empty);
            // Deref stripped pointer and return `discr * 100 + *clean`.
            let loaded = b.slot(TY_I64);
            let clean_p = b.slot(TY_PTR);
            b.copy(TY_PTR, clean_p, ptr);
            b.op(OP_LOAD, TY_I64, 0, loaded, clean_p, 0);
            let c100 = b.konst_new(TY_I64, 100);
            let d100 = b.bin_new(concorde_codegen::opcodes::OP_MUL, TY_I64, discr, c100);
            let out = b.bin_new(OP_ADD, TY_I64, d100, loaded);
            b.ret_val(TY_I64, out);

            b.place(b_empty);
            let k999 = b.konst_new(TY_I64, 999);
            b.ret_val(TY_I64, k999);
            b.finish();
        }
        m.entry_func = entry.0;

        #[cfg(target_arch = "aarch64")]
        {
            use crate::opt::OptCfg;
            use crate::worklist::opt_mode;
            use concorde_codegen::jit::{JitConfig, JitImage};
            use concorde_codegen::patch::sym_hash;
            m.names = vec![Box::default(); m.n_funcs];
            m.names[entry.0 as usize] = "_entry".into();
            let mut plan = concorde_codegen::strip::Funcs::reachable(&m);
            crate::peephole::optimize_and_prune_reachable(
                &mut m,
                &mut plan,
                false,
                true,
                true,
                false,
                OptCfg::from_mode(opt_mode::O2, false),
            );
            let mut jit = JitImage::load(&m, JitConfig { dead_strip: false, ..JitConfig::default() })
                .expect("jit load");
            let sym = sym_hash("_entry");
            assert_eq!(jit.call_i64(sym, 0, 7).expect("V0"), 7);
            assert_eq!(jit.call_i64(sym, 1, 7).expect("V1"), 117);
            assert_eq!(jit.call_i64(sym, 2, 7).expect("V2"), 227);
            assert_eq!(jit.call_i64(sym, 3, 7).expect("Empty"), 999);
        }
    }
}
