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
    pub fn at(self, off: u32) -> Pl {
        Pl { off: self.off + off, meta: None, ..self }
    }
}

impl Fx<'_, '_, '_> {
    /// A fresh frame object: a slot for at most 16 bytes, else in the far area.
    pub fn obj(&mut self, size: u32, align: u32) -> Pl {
        let align = align.max(1);
        // In a coroutine body an object lives in the coroutine when it is live across a suspension, else in the frame
        // (`coro_live.rs` decides when the body is finished).
        if let Some(c) = self
            .coro
            .as_mut()
            .filter(|c| c.flavor != crate::colour::COLOUR || (size > 16 && size < HUGE && align <= 16))
        {
            if align > 16 {
                c.too_aligned = true;
            }
            let id = c.objs.len() as u32;
            let stmt = c.stmt_objs.len().checked_sub(1).map_or(u32::MAX, |d| d as u32);
            c.objs.push(crate::fx::CoroObj { size, align: align.min(16), niche: None, stmt, scoped: false });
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
        if size > 16 {
            let a = align.max(8);
            let o = (self.far_size + a - 1) & !(a - 1);
            self.far_size = o + size;
            self.far_align = self.far_align.max(a);
            return Pl { b: Base::Far(o), off: 0, meta: None };
        }
        let o = self.b.slot_bytes(size.max(1), if size >= 8 { align.max(8) } else { align });
        Pl { b: Base::Fr(o), off: 0, meta: None }
    }

    pub fn tmp(&mut self, ty: u8) -> Slot {
        self.b.slot(ty)
    }

    pub fn konst(&mut self, ty: u8, v: u64) -> Slot {
        // The IR's `Const` has no 128-bit form.
        if ty == TY_I128 {
            return self.konst128(v as u128);
        }
        self.b.konst_new(ty, v)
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
                let d = self.tmp(TY_PTR);
                self.b.imm(OP_ADDI, TY_I64, d, s, p.off);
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
            // 2-word SROA: decompose aligned non-overlapping `<= 16 B` frame-to-frame copies into scalar `OP_COPY` ops
            // so `&str`, `&[T]`, `slice::Iter<T>`, `Range<usize>`, `Option<u64>`, and `(usize, usize)` avoid `OP_COPYN`
            // slot poisoning, copy-propagate/DCE dead temporaries, and pin into `x19..x22` + 1-word direct-reg ops.
            let non_overlap = a.saturating_add(n) <= b || b.saturating_add(n) <= a;
            if non_overlap && n <= 16 {
                match n {
                    16 if a.is_multiple_of(8)
                        && b.is_multiple_of(8)
                        && a + 16 <= reach(TY_I64)
                        && b + 16 <= reach(TY_I64) =>
                    {
                        self.b.copy(TY_I64, a, b);
                        self.b.copy(TY_I64, a + 8, b + 8);
                        return;
                    }
                    12 if a.is_multiple_of(8)
                        && b.is_multiple_of(8)
                        && a + 12 <= reach(TY_I32)
                        && b + 12 <= reach(TY_I32) =>
                    {
                        self.b.copy(TY_I64, a, b);
                        self.b.copy(TY_I32, a + 8, b + 8);
                        return;
                    }
                    12 if a.is_multiple_of(4)
                        && b.is_multiple_of(4)
                        && a + 12 <= reach(TY_I32)
                        && b + 12 <= reach(TY_I32) =>
                    {
                        self.b.copy(TY_I32, a, b);
                        self.b.copy(TY_I32, a + 4, b + 4);
                        self.b.copy(TY_I32, a + 8, b + 8);
                        return;
                    }
                    8 if a.is_multiple_of(8)
                        && b.is_multiple_of(8)
                        && a + 8 <= reach(TY_I64)
                        && b + 8 <= reach(TY_I64) =>
                    {
                        self.b.copy(TY_I64, a, b);
                        return;
                    }
                    8 if a.is_multiple_of(4)
                        && b.is_multiple_of(4)
                        && a + 8 <= reach(TY_I32)
                        && b + 8 <= reach(TY_I32) =>
                    {
                        self.b.copy(TY_I32, a, b);
                        self.b.copy(TY_I32, a + 4, b + 4);
                        return;
                    }
                    4 if a.is_multiple_of(4)
                        && b.is_multiple_of(4)
                        && a + 4 <= reach(TY_I32)
                        && b + 4 <= reach(TY_I32) =>
                    {
                        self.b.copy(TY_I32, a, b);
                        return;
                    }
                    2 if a.is_multiple_of(2)
                        && b.is_multiple_of(2)
                        && a + 2 <= reach(TY_I16)
                        && b + 2 <= reach(TY_I16) =>
                    {
                        self.b.copy(TY_I16, a, b);
                        return;
                    }
                    1 if a + 1 <= reach(TY_I8) && b + 1 <= reach(TY_I8) => {
                        self.b.copy(TY_I8, a, b);
                        return;
                    }
                    _ => {}
                }
            }
            if a < 4096 && b < 4096 && n <= 32768 {
                self.b.op(OP_COPYN, TY_I8, 0, a, b, n);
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

    pub fn zero(&mut self, p: Pl, n: u32) {
        // (A large value with `memset`: one store per word is code the size of the value. Not in a coroutine body,
        // whose analysis sees each store.)
        if n > 256 && !self.in_coro() {
            let a = self.addr_as(p, self.write_kind(p, n));
            let z = self.konst(TY_I8, 0);
            let len = self.konst(TY_I64, n as u64);
            let imp = self.b.m.import("_memset");
            self.b.op(OP_ARG, TY_PTR, 0, 0, a, 0);
            self.b.op(OP_ARG, TY_I8, 1, 0, z, 0);
            self.b.op(OP_ARG, TY_I64, 2, 0, len, 0);
            self.b.op(OP_CALLEXT, TY_I64, 0, 0, imp.0, 0);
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
        let ptr = if self.cx.is_unsized(inner) {
            let (d, m) = self.load_fat(p);
            Pl { b: Base::Ptr(d), off: 0, meta: Some(m) }
        } else {
            let d = self.ld(p, TY_PTR);
            Pl { b: Base::Ptr(d), off: 0, meta: None }
        };
        Ok((ptr, inner))
    }
}
