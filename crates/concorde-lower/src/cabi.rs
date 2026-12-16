//! Aggregates in C calls (`extern "C"` fns of other libraries: `Fx::extern_call`), as Apple's arm64 C convention
//! (AAPCS64) passes them: a homogeneous floating-point aggregate (one to four `f32`s or `f64`s, nesting flattened) in
//! that many SIMD&FP registers, any other aggregate of at most 16 bytes as one or two 64-bit words of its memory image
//! in general registers, a larger one by pointer to a caller-made copy; results the same way back (`v0..v3`, `x0:x1`),
//! a larger one in memory the caller gives in `x8`. Zero-sized aggregates are not passed (Apple's C).

use crate::R;
use crate::expr::V;
use crate::fx::{Fx, Pl};
use concorde_codegen::ir::Slot;
use concorde_codegen::opcodes::*;
use concorde_layout::data::FieldsShape;
use concorde_layout::tycx::Kind;

/// How a C call passes an aggregate on ARM64 (AAPCS64 / Darwin ARM64).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CClass {
    Ignore,
    /// One or two words in general registers.
    Words(u32),
    /// `n` floats of IR type `ty` in SIMD&FP registers.
    Hfa(u8, u32),
    Indirect,
}

/// System V AMD64 eightbyte class (`INTEGER` in GPR vs `SSE` in XMM).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SysVEb {
    /// General-purpose register (`rdi..r9` / `rax, rdx`).
    Int,
    /// SSE register (`xmm0..xmm7` / `xmm0, xmm1`); `TY_F32` if single 4-byte float, else `TY_F64` (full 64 bits).
    Sse(u8),
}

/// How a System V AMD64 C call passes/returns an aggregate (`x86_64-apple-darwin` & `x86_64-unknown-linux-*`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SysVClass {
    Ignore,
    /// Passed on the stack (or returned via hidden `sret` pointer in `rdi`, returned in `rax`).
    Memory,
    /// Passed/returned in 1 or 2 eightbytes (`n` in `1..=2`).
    Regs([SysVEb; 2], u8),
}

impl Fx<'_, '_, '_> {
    /// The class of a value of type `t` (not a scalar) in a C call.
    pub fn c_class(&mut self, t: u32) -> R<CClass> {
        let tl = self.tl(t)?;
        if tl.size == 0 {
            return Ok(CClass::Ignore);
        }
        let mut leaves = vec![];
        if tl.size <= 32 && self.float_leaves(t, 0, &mut leaves, 0)? {
            let ty = leaves[0].1;
            let w = if ty == TY_F32 { 4 } else { 8 };
            let n = leaves.len() as u32;
            let packed = leaves.iter().enumerate().all(|(i, &(o, lt))| lt == ty && o == i as u32 * w);
            if (1..=4).contains(&n) && packed && tl.size == n * w {
                return Ok(CClass::Hfa(ty, n));
            }
        }
        Ok(match tl.size {
            1..=8 => CClass::Words(1),
            9..=16 => CClass::Words(2),
            _ => CClass::Indirect,
        })
    }

    /// Appends the `(offset, IR type)` of the scalar leaves of `t` (at `base`) when every leaf is an `f32` or `f64`
    /// (structs, tuples and arrays flattened); `false` when one is not.
    fn float_leaves(&mut self, t: u32, base: u32, out: &mut Vec<(u32, u8)>, depth: u32) -> R<bool> {
        if depth > 8 || out.len() > 4 {
            return Ok(false);
        }
        let tl = self.tl(t)?;
        if let Some(sc) = tl.sc {
            if (sc == TY_F32 || sc == TY_F64) && matches!(self.cx.kind_of(t), Kind::Float(_)) {
                out.push((base, sc));
                return Ok(true);
            }
            // A struct of one float field is a scalar layout too.
            if !matches!(self.cx.kind_of(t), Kind::Adt(_) | Kind::Tuple(_)) {
                return Ok(false);
            }
        }
        match self.cx.kind_of(t) {
            Kind::Array(e, Some(n)) => {
                let etl = self.tl(e)?;
                for i in 0..n.min(5) as u32 {
                    if !self.float_leaves(e, base + i * etl.size, out, depth + 1)? {
                        return Ok(false);
                    }
                }
                Ok(n <= 4)
            }
            Kind::Adt(a) if a.variants.len() == 1 && !self.c_union(t) => {
                let fts = self.field_tys(t, 0)?;
                self.tuple_or_struct_leaves(&tl, fts, base, out, depth)
            }
            Kind::Tuple(fts) => self.tuple_or_struct_leaves(&tl, fts, base, out, depth),
            _ => Ok(false),
        }
    }

    fn tuple_or_struct_leaves(
        &mut self,
        tl: &crate::ty::TL,
        fts: Vec<u32>,
        base: u32,
        out: &mut Vec<(u32, u8)>,
        depth: u32,
    ) -> R<bool> {
        for (i, f) in fts.into_iter().enumerate() {
            let off = self.field_off(tl, 0, i)?;
            if !self.float_leaves(f, base + off, out, depth + 1)? {
                return Ok(false);
            }
        }
        Ok(!out.is_empty())
    }

    fn c_union(&mut self, t: u32) -> bool {
        self.tl(t).is_ok_and(|tl| matches!(tl.l.fields, FieldsShape::Union(_)))
    }

    pub fn c_copy(&mut self, v: V, t: u32) -> R<Slot> {
        let tl = self.tl(t)?;
        let sz = tl.size.max(16).next_multiple_of(8);
        let p = self.obj(sz, tl.align.max(8));
        self.zero(p, sz);
        self.store_v(p, v, &tl);
        Ok(self.addr_deferred(p, crate::coro_live::EV_USE))
    }

    /// The value of type `t` in memory at `p` (a C result), loaded.
    pub fn c_result(&mut self, p: Pl, t: u32) -> R<V> {
        let tl = self.tl(t)?;
        Ok(self.load_v(p, &tl))
    }

    /// System V AMD64 eightbyte classification of aggregate type `t`.
    pub fn sysv_class(&mut self, t: u32) -> R<SysVClass> {
        let tl = self.tl(t)?;
        if tl.size == 0 {
            return Ok(SysVClass::Ignore);
        }
        if tl.size > 16 {
            return Ok(SysVClass::Memory);
        }
        // `0` = NO_CLASS, `1` = SSE(f32-only), `2` = SSE(f64/pair), `3` = INTEGER, `4` = MEMORY.
        let mut cls = [0u8; 2];
        if !self.sysv_leaves(t, 0, &mut cls, 0)? || cls[0] == 4 || cls[1] == 4 {
            return Ok(SysVClass::Memory);
        }
        let n = if tl.size <= 8 { 1 } else { 2 };
        let mut out = [SysVEb::Int; 2];
        for i in 0..n as usize {
            out[i] = match cls[i] {
                1 => SysVEb::Sse(TY_F32),
                2 => SysVEb::Sse(TY_F64),
                _ => SysVEb::Int,
            };
        }
        Ok(SysVClass::Regs(out, n))
    }

    fn sysv_leaves(&mut self, t: u32, base: u32, cls: &mut [u8; 2], depth: u32) -> R<bool> {
        if depth > 12 {
            return Ok(false);
        }
        let tl = self.tl(t)?;
        if tl.size == 0 {
            return Ok(true);
        }
        let merge = |slot: &mut u8, add: u8| {
            *slot = match (*slot, add) {
                (0, x) => x,
                (x, 0) => x,
                (4, _) | (_, 4) => 4,
                (3, _) | (_, 3) => 3,
                // Two `f32` leaves in the same eightbyte travel as 64-bit `movsd` (`TY_F64`).
                (1, 1) => 2,
                (a, b) => a.max(b),
            };
        };
        if let Some(sc) = tl.sc
            && !matches!(self.cx.kind_of(t), Kind::Adt(_) | Kind::Tuple(_) | Kind::Array(..))
        {
            let align = tl.align.max(1);
            if base % align != 0 {
                return Ok(false);
            }
            let eb0 = (base / 8) as usize;
            let eb1 = ((base + tl.size - 1) / 8) as usize;
            if eb1 >= 2 {
                return Ok(false);
            }
            let c = match sc {
                TY_F32 => 1,
                TY_F64 => 2,
                _ => 3,
            };
            for slot in &mut cls[eb0..=eb1] {
                merge(slot, c);
            }
            return Ok(true);
        }
        match self.cx.kind_of(t) {
            Kind::Array(e, Some(n)) => {
                let etl = self.tl(e)?;
                for i in 0..n as u32 {
                    if !self.sysv_leaves(e, base + i * etl.size, cls, depth + 1)? {
                        return Ok(false);
                    }
                }
                Ok(true)
            }
            Kind::Adt(a) if a.variants.len() == 1 => {
                let fts = self.field_tys(t, 0)?;
                for (i, f) in fts.into_iter().enumerate() {
                    let off = self.field_off(&tl, 0, i)?;
                    if !self.sysv_leaves(f, base + off, cls, depth + 1)? {
                        return Ok(false);
                    }
                }
                Ok(true)
            }
            Kind::Tuple(fts) => {
                for (i, f) in fts.into_iter().enumerate() {
                    let off = self.field_off(&tl, 0, i)?;
                    if !self.sysv_leaves(f, base + off, cls, depth + 1)? {
                        return Ok(false);
                    }
                }
                Ok(true)
            }
            _ => {
                // Multi-variant enums or opaque aggregates: classify their occupied eightbytes as INTEGER.
                let eb0 = (base / 8) as usize;
                let eb1 = ((base + tl.size - 1) / 8) as usize;
                if eb1 >= 2 {
                    return Ok(false);
                }
                for slot in &mut cls[eb0..=eb1] {
                    merge(slot, 3);
                }
                Ok(true)
            }
        }
    }
}
