//! Places and memory: frame objects, loads, stores, copies, addresses, and the `Pl` helpers.

use crate::R;
use crate::fx::{Base, Fx, Pl};
use concorde_codegen::ir::Slot;
use concorde_codegen::opcodes::*;

/// The size from which a frame object goes to the huge area (`Base::Huge`).
pub const HUGE: u32 = 1 << 24;

pub fn tsize(ty: u8) -> u32 {
    1 << TY_LOG2[ty as usize]
}

pub fn reach(ty: u8) -> u32 {
    match tsize(ty) {
        1 => 4096,
        2 => 8192,
        4 => 16384,
        _ => 32768,
    }
}

impl Pl {
    pub fn ptr(ptr: Slot) -> Pl {
        Pl { b: Base::Ptr(ptr), off: 0, meta: None }
    }
    pub fn at(self, off: u32) -> Pl {
        Pl { off: self.off + off, meta: None, ..self }
    }
}

/// Maximum `Base::Fr` frame high-water mark for promoting `17..=32 B` (`align <= 16`) structs/enums into direct
/// frame slots (`Base::Fr`) instead of `Base::Far` (preserves `< 4096` byte/halfword reach and `COLOUR_MIN` colouring).
const FR_SROA32_LIMIT: u32 = 2048;

/// Decomposes a non-overlapping `<= 32 B` word-multiple copy into 1..=8 aligned `(offset, ir_ty)` scalar chunks.
/// Returns `None` for non-word sizes (`3, 5, 6, 7, 9..`) or unaligned offsets so callers fall back to `OP_COPYN`/`OP_MEMCPY`.
fn sroa_copy_chunks(n: u32, align8: bool, align4: bool, align2: bool) -> Option<([(u32, u8); 8], usize)> {
    let mut out = [(0u32, 0u8); 8];
    let mut k = 0usize;
    let push = |out: &mut [(u32, u8); 8], k: &mut usize, off: u32, ty: u8| {
        out[*k] = (off, ty);
        *k += 1;
    };
    match n {
        32 | 28 | 24 | 20 | 16 | 12 | 8 if align8 => {
            let mut off = 0u32;
            while off + 8 <= n {
                push(&mut out, &mut k, off, TY_I64);
                off += 8;
            }
            if off + 4 == n {
                push(&mut out, &mut k, off, TY_I32);
            }
        }
        32 | 28 | 24 | 20 | 16 | 12 | 8 if align4 => {
            for off in (0..n).step_by(4) {
                push(&mut out, &mut k, off, TY_I32);
            }
        }
        4 if align4 => push(&mut out, &mut k, 0, TY_I32),
        2 if align2 => push(&mut out, &mut k, 0, TY_I16),
        1 => push(&mut out, &mut k, 0, TY_I8),
        _ => return None,
    }
    Some((out, k))
}

impl Fx<'_, '_, '_> {
    /// A fresh frame object: a direct `Base::Fr` slot for `<= 16 B` (or `17..=32 B` with `align <= 16` in non-coro
    /// functions while `fr_top < 2048` so 3/4-word structs like `Vec<T>`, `String`, `regex::Match`, `BTreeMap::Handle`,
    /// `regex_automata::Input` avoid `OP_FRAMEADDR`/`OP_MEMCPY` and participate in SROA/`x19..x26` pinning), else `Base::Far`.
    pub fn obj(&mut self, size: u32, align: u32) -> Pl {
        let align = align.max(1);
        // In a coroutine body an object lives in the coroutine when it is live across a suspension, else in the frame
        // (`coro_live.rs` decides when the body is finished).
        if let Some(c) = self
            .coro
            .as_mut()
            .filter(|c| c.flavor != crate::colour::COLOUR || (size > 16 && size < HUGE && align <= 16))
        {
            let id = c.objs.len() as u32;
            let stmt = c.stmt_objs.len().checked_sub(1).map_or(u32::MAX, |d| d as u32);
            c.objs.push(crate::fx::CoroObj { size, align, niche: None, stmt, scoped: false });
            // Whatever a fresh object held before this point is dead.
            self.coro_event(crate::coro_live::EV_ALLOC, id);
            return Pl { b: Base::Obj(id), off: 0, meta: None };
        }
        // (One of 16 MiB or more goes to the huge area: the far area's offsets are `u32`s, and frame addresses past
        // 16 MiB take the long form.)
        if size >= HUGE {
            let a = align.max(16);
            let o = self.huge_size.next_multiple_of(a as u64);
            self.huge_size = o + size as u64;
            self.huge_align = self.huge_align.max(a);
            return Pl { b: Base::Huge(o.min(u32::MAX as u64) as u32), off: 0, meta: None };
        }
        // Over-aligned stack locals (`align > 16`, e.g. `#[repr(align(64))]`): ABI only guarantees 16B `sp`, so
        // over-allocate `size + (align - 1)` in `far` and compute the dynamically aligned `TY_PTR` inline here.
        if align > 16 {
            let raw_size = size.saturating_add(align - 1);
            let o = (self.far_size + 15) & !15;
            self.far_size = o + raw_size;
            self.far_align = self.far_align.max(16);
            if self.b.is_recording_frame_objs() {
                self.far_objs.push((o, raw_size));
            }
            let ptr = self.tmp(TY_PTR);
            self.emit_over_aligned_inline(ptr, o, align);
            return Pl { b: Base::Ptr(ptr), off: 0, meta: None };
        }
        if size > 32 || (size > 16 && (self.fr_top >= FR_SROA32_LIMIT || self.coro.is_some())) {
            let a = align.max(8);
            let o = (self.far_size + a - 1) & !(a - 1);
            self.far_size = o + size;
            self.far_align = self.far_align.max(a);
            if self.b.is_recording_frame_objs() {
                self.far_objs.push((o, size));
            }
            return Pl { b: Base::Far(o), off: 0, meta: None };
        }
        let sz = size.max(1);
        let o = self.b.slot_bytes(sz, if size >= 8 { align.max(8) } else { align });
        self.fr_top = self.fr_top.max(o.saturating_add(sz));
        Pl { b: Base::Fr(o), off: 0, meta: None }
    }

    pub fn tmp(&mut self, ty: u8) -> Slot {
        let s = self.b.slot(ty);
        self.fr_top = self.fr_top.max(s.saturating_add(tsize(ty)));
        s
    }

    pub fn konst(&mut self, ty: u8, v: u64) -> Slot {
        // The IR's `Const` has no 128-bit form.
        if ty == TY_I128 {
            return self.konst128(v as u128);
        }
        self.b.konst_new(ty, v)
    }

    /// `pl`, under the `&` expression `borrow`. A raw pointer from `&raw mut local.field` may step back to the whole of
    /// `local`, so its address is a step from the start of the object. (References may not leave their field.)
    ///
    /// The optimizer takes a frame address for the start of all it leads to. The fast back end does so too, but only
    /// objects of up to 32 bytes (`Base::Fr`) have slots it reads and writes directly: `OP_FRAMEADDR` keeps the 32
    /// bytes from its address on in memory (`peephole/classify.rs`, `record_op_slots`), and stores to the fields before
    /// them were dropped as never read (`peephole/regalloc.rs`, `pin_callee_saved_slots`).
    pub fn raw_base(&mut self, pl: Pl, borrow: u32) -> Pl {
        if pl.off == 0
            || match pl.b {
                Base::Ptr(_) => true,
                Base::Fr(_) => false,
                _ => !self.cx.opt_policy().mid_opt.any(),
            }
            || self.cx.ceval.mode
            || !self.gives_raw(borrow)
        {
            return pl;
        }
        let whole = self.addr(Pl { off: 0, ..pl });
        Pl { b: Base::Ptr(whole), ..pl }
    }

    /// Pointer to the place. The address of a coroutine object escapes: a borrow (`addr_as` for one whose use is
    /// known).
    pub fn addr(&mut self, p: Pl) -> Slot {
        self.addr_as(p, crate::coro_live::EV_BORROW)
    }

    /// Pointer to the place; for a coroutine object, `kind` says what the pointer is for (`coro_live::EV_*`).
    pub fn addr_as(&mut self, p: Pl, kind: u8) -> Slot {
        match p.b {
            Base::Obj(o) => self.obj_addr(o, p.off, kind),
            Base::Fr(o) => {
                let d = self.tmp(TY_PTR);
                self.b.frame_addr(d, o + p.off);
                d
            }
            Base::Far(o) => {
                let d = self.tmp(TY_PTR);
                self.far_ops.push(self.b.m.n_ops);
                self.b.frame_addr(d, o + p.off);
                d
            }
            Base::Huge(o) => {
                let d = self.tmp(TY_PTR);
                self.huge_ops.push(self.b.m.n_ops);
                // (Past 4 GiB `finish` fails.)
                self.b.frame_addr(d, o.saturating_add(p.off));
                d
            }
            Base::Ptr(s) if p.off == 0 => s,
            Base::Ptr(s) => {
                let (d, ty) = (self.tmp(TY_PTR), self.step_ty());
                self.b.imm(OP_ADDI, ty, d, s, p.off);
                d
            }
        }
    }

    pub fn ld(&mut self, p: Pl, ty: u8) -> Slot {
        let d = self.tmp(ty);
        self.ld_into(p, ty, d)
    }

    pub fn ld_into(&mut self, p: Pl, ty: u8, d: Slot) -> Slot {
        let sz = tsize(ty);
        match p.b {
            Base::Fr(o) if (o + p.off).is_multiple_of(sz) && o + p.off + sz <= reach(ty) => {
                if o + p.off != d {
                    self.b.copy(ty, d, o + p.off);
                }
            }
            Base::Ptr(s) if p.off.is_multiple_of(sz) && p.off / sz < 4096 => self.b.load(ty, d, s, p.off),
            _ => {
                let a = self.addr_as(p, crate::coro_live::EV_USE);
                self.b.load(ty, d, a, 0);
            }
        }
        d
    }

    pub fn st(&mut self, p: Pl, ty: u8, v: Slot) {
        let sz = tsize(ty);
        match p.b {
            Base::Fr(o) if (o + p.off).is_multiple_of(sz) && o + p.off + sz <= reach(ty) => {
                if o + p.off != v {
                    self.b.copy(ty, o + p.off, v);
                }
            }
            Base::Ptr(s) if p.off.is_multiple_of(sz) && p.off / sz < 4096 => self.b.store(ty, s, v, p.off),
            _ => {
                let a = self.addr_as(p, self.write_kind(p, sz));
                self.b.store(ty, a, v, 0);
            }
        }
    }

    /// `n` bytes from `src` to `dst` (non-overlapping).
    pub fn copy(&mut self, dst: Pl, src: Pl, n: u32) {
        if n == 0 {
            return;
        }
        if let (Base::Fr(a), Base::Fr(b)) = (dst.b, src.b) {
            let (a, b) = (a + dst.off, b + src.off);
            if a == b {
                return;
            }
            // 3/4-word SROA: decompose aligned non-overlapping `<= 32 B` frame-to-frame copies into scalar `OP_COPY`
            // ops so `Vec<T>`, `String`, `regex::Match`, `regex_automata::Input`, `BTreeMap::Handle`, `&str`, `&[T]`,
            // `Range<usize>`, and `Option<T>` avoid `OP_COPYN` poisoning, copy-prop/DCE, and pin into `x19..x26`.
            let non_overlap = a.saturating_add(n) <= b || b.saturating_add(n) <= a;
            if non_overlap
                && n <= 32
                && let Some((chunks, count)) = sroa_copy_chunks(
                    n,
                    a.is_multiple_of(8) && b.is_multiple_of(8),
                    a.is_multiple_of(4) && b.is_multiple_of(4),
                    a.is_multiple_of(2) && b.is_multiple_of(2),
                )
                && chunks[..count]
                    .iter()
                    .all(|&(off, ty)| a + off + tsize(ty) <= reach(ty) && b + off + tsize(ty) <= reach(ty))
            {
                for &(off, ty) in &chunks[..count] {
                    self.b.copy(ty, a + off, b + off);
                }
                return;
            }
            if a < 4096 && b < 4096 && n <= 32768 {
                self.b.op(OP_COPYN, TY_I8, 0, a, b, n);
                return;
            }
        }
        // `Base::Ptr <-> Base::Fr` SROA: decompose aligned `<= 32 B` copies into scalar loads/stores.
        if !self.in_coro() && n <= 32 {
            let pair = match (dst.b, src.b) {
                (Base::Ptr(p), Base::Fr(f)) => Some((true, p, f + src.off, dst.off)),
                (Base::Fr(f), Base::Ptr(p)) => Some((false, p, f + dst.off, src.off)),
                _ => None,
            };
            if let Some((is_store, p, f_base, p_base)) = pair
                && p.is_multiple_of(8)
                && p + 8 <= reach(TY_PTR)
                && let Some((chunks, count)) = sroa_copy_chunks(
                    n,
                    f_base.is_multiple_of(8) && p_base.is_multiple_of(8),
                    f_base.is_multiple_of(4) && p_base.is_multiple_of(4),
                    f_base.is_multiple_of(2) && p_base.is_multiple_of(2),
                )
                && chunks[..count].iter().all(|&(off, ty)| {
                    let sz = tsize(ty);
                    f_base + off + sz <= reach(ty) && (p_base + off) / sz < 4096
                })
            {
                // Guard `x = *x.next` where `p` resides inside the destination frame range `[f_base..f_base+n)`.
                let ptr = if !is_store && count > 1 && p + 8 > f_base && p < f_base + n {
                    let tmp = self.tmp(TY_PTR);
                    self.b.copy(TY_PTR, tmp, p);
                    tmp
                } else {
                    p
                };
                for &(off, ty) in &chunks[..count] {
                    if is_store {
                        self.b.store(ty, ptr, f_base + off, p_base + off);
                    } else {
                        self.b.load(ty, f_base + off, ptr, p_base + off);
                    }
                }
                return;
            }
        }
        if let (Base::Ptr(a), Base::Ptr(b)) = (dst.b, src.b)
            && a == b
            && dst.off == src.off
        {
            return;
        }
        let kind = self.write_kind(dst, n);
        let (d, s) = (self.addr_as(dst, kind), self.addr_as(src, crate::coro_live::EV_USE));
        self.b.op(OP_MEMCPY, TY_I8, 0, d, s, n);
    }

    pub(crate) fn emit_memset(&mut self, dst: Slot, byte: Slot, len: Slot) {
        let imp = self.import_c("memset");
        self.b.op(OP_ARG, TY_PTR, 0, 0, dst, 0);
        self.b.op(OP_ARG, TY_I8, 1, 0, byte, 0);
        self.b.op(OP_ARG, TY_I64, 2, 0, len, 0);
        self.b.op(OP_CALLEXT, TY_I64, 0, 0, imp.0, 0);
    }

    pub(crate) fn set_flag(&mut self, f: Slot, v: u64) {
        let c = self.konst(TY_I8, v);
        self.b.copy(TY_I8, f, c);
    }

    pub fn zero(&mut self, p: Pl, n: u32) {
        if n > 256 && !self.in_coro() {
            let a = self.addr_as(p, self.write_kind(p, n));
            let z = self.konst(TY_I8, 0);
            let len = self.konst(TY_I64, n as u64);
            self.emit_memset(a, z, len);
            return;
        }
        let mut off = 0;
        if off + 8 <= n {
            let z = self.konst(TY_I64, 0);
            while off + 8 <= n {
                self.st(p.at(off), TY_I64, z);
                off += 8;
            }
        }
        if off < n {
            let z8 = self.konst(TY_I8, 0);
            while off < n {
                self.st(p.at(off), TY_I8, z8);
                off += 1;
            }
        }
    }

    /// A pointer slot as the base of a place.
    pub fn deref_slot(&self, ptr: Slot) -> Pl {
        Pl { b: Base::Ptr(ptr), off: 0, meta: None }
    }

    /// Loads the 16 bytes of a fat pointer value at `p` into `(data, meta)` slots.
    pub fn load_fat(&mut self, p: Pl) -> (Slot, Slot) {
        (self.ld(p, TY_PTR), self.ld(p.at(8), TY_I64))
    }

    pub fn store_fat(&mut self, p: Pl, data: Slot, meta: Slot) {
        self.st(p, TY_PTR, data);
        self.st(p.at(8), TY_I64, meta);
    }

    /// The place `*b` names for a `Box` at `pl` of type `t` (builtin, as in rustc): the box's pointer is its first
    /// field's first field (`Box(Unique { pointer: NonNull<T> }, alloc)`), and `NonNull` is a transparent raw pointer.
    pub fn box_deref(&mut self, pl: Pl, t: u32) -> R<(Pl, u32)> {
        let inner = self.cx.box_inner(t).ok_or("box deref of a non-box")?;
        let (mut p, mut ty) = (pl, t);
        for _ in 0..2 {
            let ft = *self.field_tys(ty, 0)?.first().ok_or("box without a pointer field")?;
            p = self.field_pl(p, ty, 0, 0)?;
            ty = ft;
        }
        let nonnull = self.cx.tkind(ty) == concorde_ty::consts::tk::ADT && {
            let d = self.cx.ent(ty)[1];
            self.cx.path(d) == "core::ptr::non_null::NonNull"
        };
        if !nonnull {
            return Err(format!("box pointer field of type {}", self.cx.show(ty)));
        }
        let from = self.b.m.n_ops;
        let ptr = if self.cx.is_unsized(inner) {
            let (d, m) = self.load_fat(p);
            if matches!(p.b, Base::Ptr(_)) {
                self.note_ptr(from, d);
            }
            Pl { b: Base::Ptr(d), off: 0, meta: Some(m) }
        } else {
            let d = self.ld(p, TY_PTR);
            if matches!(p.b, Base::Ptr(_)) {
                self.note_ptr(from, d);
            }
            Pl { b: Base::Ptr(d), off: 0, meta: None }
        };
        Ok((ptr, inner))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sroa_copy_chunks_covers_1_to_32_aligned_sizes_and_rejects_unaligned_or_odd() {
        for &n in &[1u32, 2, 4, 8, 12, 16, 20, 24, 28, 32] {
            let (chunks, k) = sroa_copy_chunks(n, true, true, true).expect("8-aligned word-multiple must decompose");
            let mut covered = 0u32;
            for &(off, ty) in &chunks[..k] {
                let sz = tsize(ty);
                assert_eq!(off, covered, "chunks must be contiguous for n={n}");
                assert_eq!(off % sz, 0, "chunk offset must be naturally aligned for n={n}");
                covered += sz;
            }
            assert_eq!(covered, n);
        }
        assert_eq!(sroa_copy_chunks(24, true, true, true).unwrap().1, 3, "24 B 8-aligned -> 3 x TY_I64");
        assert_eq!(sroa_copy_chunks(32, true, true, true).unwrap().1, 4, "32 B 8-aligned -> 4 x TY_I64");
        assert_eq!(sroa_copy_chunks(20, true, true, true).unwrap().1, 3, "20 B 8-aligned -> 8+8+4");
        assert_eq!(sroa_copy_chunks(28, true, true, true).unwrap().1, 4, "28 B 8-aligned -> 8+8+8+4");
        assert_eq!(sroa_copy_chunks(24, false, true, true).unwrap().1, 6, "24 B 4-aligned -> 6 x TY_I32");
        assert_eq!(sroa_copy_chunks(32, false, true, true).unwrap().1, 8, "32 B 4-aligned -> 8 x TY_I32");
        assert!(sroa_copy_chunks(24, false, false, true).is_none());
        assert!(sroa_copy_chunks(3, true, true, true).is_none());
        assert!(sroa_copy_chunks(6, true, true, true).is_none());
        assert!(sroa_copy_chunks(36, true, true, true).is_none());
    }
}
