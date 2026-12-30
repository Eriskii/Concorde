//! `core::intrinsics::simd` on `repr(simd)` vectors (NEON types such as `uint8x8_t`, `uint8x16_t`, `uint16x8_t`).
//!
//! 8-byte and 16-byte integer vectors lower directly to pure 64-bit scalar register SWAR (`TY_I64` / `2×TY_I64`)
//! with zero byte-by-byte stack traffic and zero `OP_FRAMEADDR` escapes so `mem2reg`/`sroa`/`inline` keep
//! `hashbrown::Group`, `memchr`, and `core::arch::aarch64` intrinsics 100% in ARM64 GPRs. Larger/float vectors
//! fall back cleanly to the general unrolled lane-by-lane path.

use crate::R;
use crate::expr::V;
use crate::fx::{Fx, Pl};
use concorde_codegen::ir::Slot;
use concorde_codegen::opcodes::*;
use concorde_layout::tycx::Kind;

/// `(high_bit_mask, low_bits_mask, msb_shift)` for lane-parallel 64-bit SWAR on 1-, 2-, or 4-byte lanes.
#[inline]
const fn swar_masks(esz: u32) -> Option<(u64, u64, u32)> {
    match esz {
        1 => Some((0x8080_8080_8080_8080, 0x7F7F_7F7F_7F7F_7F7F, 7)),
        2 => Some((0x8000_8000_8000_8000, 0x7FFF_7FFF_7FFF_7FFF, 15)),
        4 => Some((0x8000_0000_8000_0000, 0x7FFF_FFFF_7FFF_FFFF, 31)),
        _ => None,
    }
}

/// True if `code` terminates or begins a basic block / call boundary (stops intra-block backward def scans).
#[inline]
const fn is_bb_barrier(code: u8) -> bool {
    matches!(
        code,
        OP_PROLOGUE | OP_BR | OP_JMPNZ | OP_JMPZ | OP_BR_OVF | OP_JMP_EQ
            ..=OP_JMP_SLE
                | OP_RET
                | OP_RETI
                | OP_TRAP
                | OP_CALL
                | OP_CALLIND
                | OP_CALLEXT
                | OP_TAILCALL
                | OP_TAILCALLIND
    )
}

/// True if `code` writes its `op.d` frame slot (rather than reading `op.d` as a store address or taking no dest).
#[inline]
const fn op_writes_d(code: u8) -> bool {
    !matches!(code, OP_NOP | OP_FENCE | OP_ARG | OP_ARGS | OP_ARGF | OP_ARGSTK | OP_STORE | OP_STORE_IDX | OP_MEMCPY)
}

impl Fx<'_, '_, '_> {
    fn lane(&mut self, p: Pl, i: u64, esz: u32, ety: u8) -> Slot {
        self.ld(p.at(i as u32 * esz), ety)
    }

    /// Scans backwards within the current straight-line basic block for an `OP_CONST` defining `slot` (tracing
    /// through `OP_COPY`/`OP_COPYN`/`OP_ZEXT`/`OP_TRUNC`, stopping at any control flow, call, store, `OP_FRAMEADDR`,
    /// or overlap).
    fn const_u64_of(&self, mut slot: Slot, mut sz: u32) -> Option<u64> {
        let ops = self.b.m.ops.as_slice();
        let start = self.b.first_op();
        let end = self.b.m.n_ops;
        let lo = end.saturating_sub(64).max(start);
        let mut mask = if sz >= 8 { u64::MAX } else { (1u64 << (sz * 8)) - 1 };
        for i in (lo..end).rev() {
            let op = ops[i];
            if is_bb_barrier(op.code) || matches!(op.code, OP_STORE | OP_STORE_IDX | OP_MEMCPY | OP_FRAMEADDR) {
                return None;
            }
            match op.code {
                OP_CONST if op.d == slot && (1u32 << TY_LOG2[op.ty as usize]) >= sz => {
                    return Some(((op.a as u64) | ((op.b as u64) << 32)) & mask);
                }
                OP_COPY if op.d == slot && (1u32 << TY_LOG2[op.ty as usize]) == sz => {
                    slot = op.a;
                }
                OP_COPYN => {
                    let d_hi = op.d.saturating_add(op.b);
                    if slot < d_hi && slot.saturating_add(sz) > op.d {
                        if slot >= op.d && slot.saturating_add(sz) <= d_hi {
                            slot = op.a + (slot - op.d);
                        } else {
                            return None;
                        }
                    }
                }
                OP_ZEXT if op.d == slot && (1u32 << TY_LOG2[op.ty as usize]) == sz => {
                    let src_ty = (op.flags & 7) as u8;
                    slot = op.a;
                    sz = 1u32 << TY_LOG2[src_ty as usize];
                    if sz < 8 {
                        mask &= (1u64 << (sz * 8)) - 1;
                    }
                }
                // `OP_TRUNC` does not encode `src_ty` in `flags`; on little-endian targets its source slot's low
                // `sz` bytes hold the truncated value directly, matching any `OP_CONST` with `d_sz >= sz`.
                OP_TRUNC if op.d == slot && (1u32 << TY_LOG2[op.ty as usize]) == sz => {
                    slot = op.a;
                }
                _ => {
                    let d_sz = 1u32 << TY_LOG2[op.ty as usize];
                    let writes_d = !matches!(op.code, OP_NOP | OP_FENCE | OP_ARG | OP_ARGS | OP_ARGF | OP_ARGSTK);
                    if writes_d && slot < op.d.saturating_add(d_sz) && slot.saturating_add(sz) > op.d {
                        return None;
                    }
                }
            }
        }
        None
    }

    /// Recovers a uniform compile-time constant lane value `k` from a vector place `pl` (`n` lanes of `esz` bytes,
    /// `n * esz == 16`), supporting both lane-by-lane `OP_CONST` stores (`uint16x8_t(4, 4, ...)`) and `rodata`
    /// `OP_GLOBALADDR` constants.
    fn const_uniform_lane_of_vec(&self, pl: Pl, esz: u32, n: usize) -> Option<u64> {
        if n == 0 || n * esz as usize != 16 || !matches!(esz, 1 | 2 | 4) {
            return None;
        }
        let ops = self.b.m.ops.as_slice();
        let start = self.b.first_op();
        let end = self.b.m.n_ops;
        let lo = end.saturating_sub(n * 8 + 64).max(start);
        match pl.b {
            crate::fx::Base::Fr(fr) => {
                let base = fr.checked_add(pl.off)?;
                let lane_mask = (1u64 << (esz * 8)) - 1;
                let mut found: Vec<Option<u64>> = vec![None; n];
                let mut need = n;
                let mut targets: Vec<Option<Slot>> = (0..n).map(|k| Some(base + (k as u32) * esz)).collect();
                for i in (lo..end).rev() {
                    if need == 0 {
                        break;
                    }
                    let op = ops[i];
                    if is_bb_barrier(op.code) || matches!(op.code, OP_STORE | OP_STORE_IDX | OP_MEMCPY | OP_FRAMEADDR) {
                        return None;
                    }
                    match op.code {
                        OP_CONST => {
                            let d_sz = 1u32 << TY_LOG2[op.ty as usize];
                            let val = (op.a as u64) | ((op.b as u64) << 32);
                            for k in 0..n {
                                if let Some(t) = targets[k]
                                    && t >= op.d
                                    && t.saturating_add(esz) <= op.d.saturating_add(d_sz)
                                {
                                    let shift = (t - op.d) * 8;
                                    found[k] = Some((val >> shift) & lane_mask);
                                    targets[k] = None;
                                    need -= 1;
                                } else if let Some(t) = targets[k]
                                    && t < op.d.saturating_add(d_sz)
                                    && t.saturating_add(esz) > op.d
                                {
                                    return None;
                                }
                            }
                        }
                        OP_COPY => {
                            let d_sz = 1u32 << TY_LOG2[op.ty as usize];
                            for k in 0..n {
                                if let Some(t) = targets[k]
                                    && t < op.d.saturating_add(d_sz)
                                    && t.saturating_add(esz) > op.d
                                {
                                    if t >= op.d && t.saturating_add(esz) <= op.d.saturating_add(d_sz) {
                                        targets[k] = Some(op.a + (t - op.d));
                                    } else {
                                        return None;
                                    }
                                }
                            }
                        }
                        OP_COPYN => {
                            let d_hi = op.d.saturating_add(op.b);
                            for k in 0..n {
                                if let Some(t) = targets[k]
                                    && t < d_hi
                                    && t.saturating_add(esz) > op.d
                                {
                                    if t >= op.d && t.saturating_add(esz) <= d_hi {
                                        targets[k] = Some(op.a + (t - op.d));
                                    } else {
                                        return None;
                                    }
                                }
                            }
                        }
                        OP_TRUNC | OP_ZEXT => {
                            let d_sz = 1u32 << TY_LOG2[op.ty as usize];
                            for k in 0..n {
                                if let Some(t) = targets[k]
                                    && t < op.d.saturating_add(d_sz)
                                    && t.saturating_add(esz) > op.d
                                {
                                    if t == op.d && d_sz == esz {
                                        targets[k] = Some(op.a);
                                    } else {
                                        return None;
                                    }
                                }
                            }
                        }
                        _ => {
                            let d_sz = 1u32 << TY_LOG2[op.ty as usize];
                            let writes_d =
                                !matches!(op.code, OP_NOP | OP_FENCE | OP_ARG | OP_ARGS | OP_ARGF | OP_ARGSTK);
                            if writes_d {
                                for k in 0..n {
                                    if let Some(t) = targets[k]
                                        && t < op.d.saturating_add(d_sz)
                                        && t.saturating_add(esz) > op.d
                                    {
                                        return None;
                                    }
                                }
                            }
                        }
                    }
                }
                if need != 0 {
                    return None;
                }
                let first = found[0]?;
                found.iter().all(|&x| x == Some(first)).then_some(first)
            }
            crate::fx::Base::Ptr(ptr_slot) => {
                let bytes = self.resolve_immut_global_ptr(ptr_slot, pl.off as u64, 16, lo, end, false)?;
                let w0 = u64::from_le_bytes(bytes[0..8].try_into().unwrap());
                let w1 = u64::from_le_bytes(bytes[8..16].try_into().unwrap());
                (w0 == w1).then(|| Self::uniform_lane(w0, esz)).flatten()
            }
            _ => None,
        }
    }

    /// Reads `byte_len` constant bytes from an immutable `OP_GLOBALADDR`: either `rodata` (`flags & 7 == 1`)
    /// or an over-aligned (`align > 16`, e.g. `SimdShuffleIdx<8>`/`<16>`!) `ik::IMMUT` (or `ik::CONTENT` when
    /// `allow_content` is set for compile-time `Freeze` constants like `simd_shuffle` indices) `m.data` item
    /// (`flags & 7 == 0`) with zero relocations overlapping `[off, off + byte_len)`.
    fn immut_global_bytes(
        &self,
        flags: u16,
        base: u32,
        add: u64,
        byte_len: usize,
        allow_content: bool,
    ) -> Option<&[u8]> {
        let off = (base as u64).checked_add(add)? as usize;
        let end = off.checked_add(byte_len)?;
        match flags & 7 {
            1 => self.b.m.rodata.get(off..end),
            0 => {
                let want_kind = if allow_content {
                    crate::merge::ik::IMMUT | crate::merge::ik::CONTENT
                } else {
                    crate::merge::ik::IMMUT
                };
                let is_immut = self.cx.items.iter().rev().any(|it| {
                    (it.kind & want_kind) != 0
                        && off >= it.off as usize
                        && end <= (it.off as usize).saturating_add(it.len as usize)
                });
                if !is_immut {
                    return None;
                }
                if self.b.m.relocs.iter().any(|r| {
                    let ra = r.at as usize;
                    ra < end && ra.saturating_add(8) > off
                }) {
                    return None;
                }
                self.b.m.data.get(off..end)
            }
            _ => None,
        }
    }

    /// Resolves a `ptr_slot` back to an immutable `OP_GLOBALADDR` byte slice within the current basic block.
    fn resolve_immut_global_ptr(
        &self,
        mut ptr_slot: Slot,
        mut add: u64,
        byte_len: usize,
        lo: usize,
        end: usize,
        allow_content: bool,
    ) -> Option<&[u8]> {
        let ops = self.b.m.ops.as_slice();
        for i in (lo..end).rev() {
            let op = ops[i];
            if is_bb_barrier(op.code) {
                return None;
            }
            match op.code {
                OP_GLOBALADDR if op.d == ptr_slot => {
                    return self.immut_global_bytes(op.flags, op.a, add, byte_len, allow_content);
                }
                OP_COPY if op.d == ptr_slot && matches!(op.ty, TY_PTR | TY_I64) => {
                    ptr_slot = op.a;
                }
                OP_ADDI if op.d == ptr_slot && matches!(op.ty, TY_PTR | TY_I64) => {
                    add = add.checked_add(op.b as u64)?;
                    ptr_slot = op.a;
                }
                _ => {
                    let d_sz = 1u32 << TY_LOG2[op.ty as usize];
                    if op_writes_d(op.code) && ptr_slot < op.d.saturating_add(d_sz) && ptr_slot.saturating_add(8) > op.d
                    {
                        return None;
                    }
                }
            }
        }
        None
    }

    /// Recovers a compile-time constant `[u32; len]` array from `pl` (frame stores from `call.rs`, `OP_MEMCPY` from an
    /// immutable global, or a direct `OP_GLOBALADDR` pointer to `rodata` or over-aligned `ik::IMMUT` `m.data` such as
    /// `stdarch`'s `SimdShuffleIdx<8>` / `SimdShuffleIdx<16>`!).
    fn const_u32_array(&self, pl: Pl, len: usize) -> Option<Vec<u32>> {
        if len == 0 || len > 64 {
            return None;
        }
        let ops = self.b.m.ops.as_slice();
        let start = self.b.first_op();
        let end = self.b.m.n_ops;
        let lo = end.saturating_sub(len * 6 + 96).max(start);
        match pl.b {
            crate::fx::Base::Fr(fr) | crate::fx::Base::Far(fr) => {
                let is_far = matches!(pl.b, crate::fx::Base::Far(_));
                let base = fr.checked_add(pl.off)?;
                let mut found: Vec<Option<u32>> = vec![None; len];
                let mut need = len;
                let mut targets: Vec<Option<u32>> = (0..len).map(|k| Some(base + (k as u32) * 4)).collect();
                for i in (lo..end).rev() {
                    if need == 0 {
                        break;
                    }
                    let op = ops[i];
                    if is_bb_barrier(op.code) || matches!(op.code, OP_STORE | OP_STORE_IDX) {
                        break;
                    }
                    match op.code {
                        OP_MEMCPY => {
                            // Check if `OP_MEMCPY` directly initializes our `[base .. base + len*4]`
                            // from an immutable global!
                            let mut dst_slot = op.d;
                            let mut dst_add = 0u64;
                            let mut dst_fr = None;
                            for j in (lo..i).rev() {
                                let dop = ops[j];
                                if dop.code == OP_FRAMEADDR && dop.d == dst_slot {
                                    if self.far_ops.binary_search(&j).is_ok() == is_far {
                                        dst_fr =
                                            (dop.a as u64).checked_add(dst_add).and_then(|v| u32::try_from(v).ok());
                                    }
                                    break;
                                } else if dop.code == OP_COPY && dop.d == dst_slot && matches!(dop.ty, TY_PTR | TY_I64)
                                {
                                    dst_slot = dop.a;
                                } else if dop.code == OP_ADDI && dop.d == dst_slot && matches!(dop.ty, TY_PTR | TY_I64)
                                {
                                    dst_add = dst_add.checked_add(dop.b as u64)?;
                                    dst_slot = dop.a;
                                } else if op_writes_d(dop.code) {
                                    let d_sz = 1u32 << TY_LOG2[dop.ty as usize];
                                    if dst_slot < dop.d.saturating_add(d_sz) && dst_slot.saturating_add(8) > dop.d {
                                        break;
                                    }
                                }
                            }
                            if let Some(dfr) = dst_fr {
                                let d_hi = dfr.saturating_add(op.b);
                                let mut touches = false;
                                for k in 0..len {
                                    if let Some(t) = targets[k]
                                        && t < d_hi
                                        && t.saturating_add(4) > dfr
                                    {
                                        touches = true;
                                        break;
                                    }
                                }
                                if touches {
                                    let bytes = self.resolve_immut_global_ptr(op.a, 0, op.b as usize, lo, i, true)?;
                                    for k in 0..len {
                                        if let Some(t) = targets[k]
                                            && t >= dfr
                                            && t.saturating_add(4) <= d_hi
                                        {
                                            let off = (t - dfr) as usize;
                                            found[k] =
                                                Some(u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap()));
                                            targets[k] = None;
                                            need -= 1;
                                        } else if let Some(t) = targets[k]
                                            && t < d_hi
                                            && t.saturating_add(4) > dfr
                                        {
                                            return None;
                                        }
                                    }
                                    continue;
                                }
                            }
                            break;
                        }
                        OP_FRAMEADDR => {
                            // Only abort if `OP_FRAMEADDR` in the same frame space could escape an active target.
                            if self.far_ops.binary_search(&i).is_ok() == is_far {
                                let foff = op.a;
                                if targets
                                    .iter()
                                    .flatten()
                                    .any(|&t| t >= foff && t < base.saturating_add(len as u32 * 4))
                                {
                                    break;
                                }
                            }
                        }
                        OP_CONST if !is_far && matches!(op.ty, TY_I32 | TY_I64) => {
                            let d_sz = 1u32 << TY_LOG2[op.ty as usize];
                            let val = (op.a as u64) | ((op.b as u64) << 32);
                            for k in 0..len {
                                if let Some(t) = targets[k]
                                    && t >= op.d
                                    && t.saturating_add(4) <= op.d.saturating_add(d_sz)
                                {
                                    let shift = (t - op.d) * 8;
                                    found[k] = Some((val >> shift) as u32);
                                    targets[k] = None;
                                    need -= 1;
                                } else if let Some(t) = targets[k]
                                    && t < op.d.saturating_add(d_sz)
                                    && t.saturating_add(4) > op.d
                                {
                                    return None;
                                }
                            }
                        }
                        OP_LOAD if !is_far && matches!(op.ty, TY_I32 | TY_I64) => {
                            let d_sz = 1u32 << TY_LOG2[op.ty as usize];
                            let touches = targets
                                .iter()
                                .flatten()
                                .any(|&t| t < op.d.saturating_add(d_sz) && t.saturating_add(4) > op.d);
                            if touches {
                                let load_off = u64::try_from(op.b as i32).ok()?;
                                let bytes =
                                    self.resolve_immut_global_ptr(op.a, load_off, d_sz as usize, lo, i, true)?;
                                for k in 0..len {
                                    if let Some(t) = targets[k]
                                        && t >= op.d
                                        && t.saturating_add(4) <= op.d.saturating_add(d_sz)
                                    {
                                        let off = (t - op.d) as usize;
                                        found[k] = Some(u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap()));
                                        targets[k] = None;
                                        need -= 1;
                                    } else if let Some(t) = targets[k]
                                        && t < op.d.saturating_add(d_sz)
                                        && t.saturating_add(4) > op.d
                                    {
                                        return None;
                                    }
                                }
                            }
                        }
                        OP_COPY if !is_far && matches!(op.ty, TY_I32 | TY_I64) => {
                            let d_sz = 1u32 << TY_LOG2[op.ty as usize];
                            for k in 0..len {
                                if let Some(t) = targets[k]
                                    && t < op.d.saturating_add(d_sz)
                                    && t.saturating_add(4) > op.d
                                {
                                    if t >= op.d && t.saturating_add(4) <= op.d.saturating_add(d_sz) {
                                        targets[k] = Some(op.a + (t - op.d));
                                    } else {
                                        return None;
                                    }
                                }
                            }
                        }
                        OP_COPYN if !is_far => {
                            let d_hi = op.d.saturating_add(op.b);
                            for k in 0..len {
                                if let Some(t) = targets[k]
                                    && t < d_hi
                                    && t.saturating_add(4) > op.d
                                {
                                    if t >= op.d && t.saturating_add(4) <= d_hi {
                                        targets[k] = Some(op.a + (t - op.d));
                                    } else {
                                        return None;
                                    }
                                }
                            }
                        }
                        _ if !is_far => {
                            let d_sz = 1u32 << TY_LOG2[op.ty as usize];
                            let writes_d =
                                !matches!(op.code, OP_NOP | OP_FENCE | OP_ARG | OP_ARGS | OP_ARGF | OP_ARGSTK);
                            if writes_d {
                                for k in 0..len {
                                    if let Some(t) = targets[k]
                                        && t < op.d.saturating_add(d_sz)
                                        && t.saturating_add(4) > op.d
                                    {
                                        return None;
                                    }
                                }
                            }
                        }
                        _ => {}
                    }
                }
                if need == 0 { Some(found.into_iter().map(Option::unwrap).collect()) } else { None }
            }
            crate::fx::Base::Ptr(ptr_slot) => {
                let bytes = self.resolve_immut_global_ptr(ptr_slot, pl.off as u64, len * 4, lo, end, true)?;
                Some(bytes.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect())
            }
            _ => None,
        }
    }

    /// Branchless `OP_SELECT (sub = 0)`: `d = (cond != 0) ? tval : fval` for any scalar integer/pointer/float type.
    #[inline]
    fn emit_select(&mut self, ty: u8, cond: Slot, tval: Slot, fval: Slot) -> Slot {
        let sz = crate::place::tsize(ty);
        let pair = self.b.slot_bytes(sz * 2, sz.max(1));
        self.b.copy(ty, pair, tval);
        self.b.copy(ty, pair + sz, fval);
        let d = self.tmp(ty);
        self.b.op(OP_SELECT, ty, 0, d, cond, pair);
        d
    }

    /// Checks whether a 64-bit SWAR word has identical `esz`-byte lanes, returning that lane value if so.
    #[inline]
    fn uniform_lane(word: u64, esz: u32) -> Option<u64> {
        let bits = esz * 8;
        let lane = if bits == 64 { word } else { word & ((1u64 << bits) - 1) };
        let mut rep = 0u64;
        for i in 0..(8 / esz) {
            rep |= lane << (i * bits);
        }
        (rep == word).then_some(lane)
    }

    /// Pure 64-bit register SWAR uniform constant shift (`shl`, `lshr`, `ashr`) for `esz in {1, 2, 4, 8}`.
    fn swar_shift_const64(&mut self, w: Slot, esz: u32, sh: u32, is_shl: bool, signed: bool) -> Slot {
        let bits = esz * 8;
        let sh = sh & (bits - 1);
        if sh == 0 {
            return w;
        }
        if esz == 8 {
            let d = self.tmp(TY_I64);
            let code = if is_shl {
                OP_SHLI
            } else if signed {
                OP_ASHRI
            } else {
                OP_LSHRI
            };
            self.b.imm(code, TY_I64, d, w, sh);
            return d;
        }
        let lane_mask =
            if is_shl { (((1u64 << bits) - 1) << sh) & ((1u64 << bits) - 1) } else { ((1u64 << bits) - 1) >> sh };
        let mut mask = 0u64;
        for i in 0..(8 / esz) {
            mask |= lane_mask << (i * bits);
        }
        let shifted = self.tmp(TY_I64);
        self.b.imm(if is_shl { OP_SHLI } else { OP_LSHRI }, TY_I64, shifted, w, sh);
        let mk = self.konst(TY_I64, mask);
        let masked = self.b.bin_new(OP_AND, TY_I64, shifted, mk);
        if is_shl || !signed {
            return masked;
        }
        // Signed arithmetic right shift sign-extension fill: for each lane with MSB set (`sb = w & hi_m`),
        // `sb | (sb - (sb >> (sh - 1)))` fills the top `sh` bits of that lane with zero cross-lane borrow!
        let (hi_m, _, _) = swar_masks(esz).unwrap();
        let hi_k = self.konst(TY_I64, hi_m);
        let sb = self.b.bin_new(OP_AND, TY_I64, w, hi_k);
        let fill = if sh == 1 {
            sb
        } else {
            let sb_shr = self.tmp(TY_I64);
            self.b.imm(OP_LSHRI, TY_I64, sb_shr, sb, sh - 1);
            let sub = self.b.bin_new(OP_SUB, TY_I64, sb, sb_shr);
            self.b.bin_new(OP_OR, TY_I64, sb, sub)
        };
        self.b.bin_new(OP_OR, TY_I64, masked, fill)
    }

    /// Pure 64-bit register SWAR `vrev16` (swaps adjacent bytes `[1, 0, 3, 2, 5, 4, 7, 6]`).
    fn swar_rev16_64(&mut self, w: Slot) -> Slot {
        let m = self.konst(TY_I64, 0x00FF_00FF_00FF_00FF);
        let ev = self.b.bin_new(OP_AND, TY_I64, w, m);
        let ev_sh = self.tmp(TY_I64);
        self.b.imm(OP_SHLI, TY_I64, ev_sh, ev, 8);
        let od_sh = self.tmp(TY_I64);
        self.b.imm(OP_LSHRI, TY_I64, od_sh, w, 8);
        let od = self.b.bin_new(OP_AND, TY_I64, od_sh, m);
        self.b.bin_new(OP_OR, TY_I64, ev_sh, od)
    }

    /// Loads an 8-byte vector value into a single `TY_I64` register slot without taking its address.
    #[inline]
    pub(crate) fn vec_load_u64(&mut self, v: V, tl: &crate::ty::TL) -> Slot {
        debug_assert_eq!(tl.size, 8);
        match v {
            V::Sc(s, TY_I64) => s,
            other => {
                let p = self.v_place(other, tl);
                self.ld(p, TY_I64)
            }
        }
    }

    /// Loads a 16-byte vector value into two `TY_I64` register slots `(lo, hi)`.
    #[inline]
    pub(crate) fn vec_load_2x64(&mut self, v: V, tl: &crate::ty::TL) -> (Slot, Slot) {
        debug_assert_eq!(tl.size, 16);
        let p = self.v_place(v, tl);
        (self.ld(p, TY_I64), self.ld(p.at(8), TY_I64))
    }

    /// Wraps a `TY_I64` result back into an 8-byte vector `V`.
    #[inline]
    fn vec_ret_u64(&mut self, val: Slot, rtl: &crate::ty::TL) -> V {
        debug_assert_eq!(rtl.size, 8);
        if rtl.sc == Some(TY_I64) {
            return V::Sc(val, TY_I64);
        }
        let out = self.obj(8, rtl.align);
        self.st(out, TY_I64, val);
        self.load_v(out, rtl)
    }

    /// ARM64 NEON size-field encoding (`bits 23..=22`) for 1-, 2-, and 4-byte integer lanes.
    #[inline]
    pub(crate) const fn neon_sz_bits(esz: u32) -> Option<u32> {
        match esz {
            1 => Some(0),
            2 => Some(1 << 22),
            4 => Some(2 << 22),
            _ => None,
        }
    }

    /// ARM64 NEON size-field encoding (`bits 23..=22`) for 1-, 2-, 4-, and 8-byte integer lanes.
    #[inline]
    pub(crate) const fn neon_sz_bits_64(esz: u32) -> Option<u32> {
        match esz {
            1 => Some(0),
            2 => Some(1 << 22),
            4 => Some(2 << 22),
            8 => Some(3 << 22),
            _ => None,
        }
    }

    /// Emits an atomic 1-input 16B ARM64 NEON bundle (`OP_VLD(0) -> OP_INSN(word) -> OP_VST(0)`),
    /// lifted directly into SSA `Inst::VecUn` by `concorde-opt/src/lift.rs`.
    pub(crate) fn emit_neon_un16(&mut self, ap: Pl, word: u32, rtl: &crate::ty::TL) -> V {
        let out = self.obj(16, rtl.align.max(16));
        let oa = self.addr_as(out, crate::coro_live::EV_DEF);
        let a = self.addr_deferred(ap, crate::coro_live::EV_USE);
        self.b.vld(TY_I128, 0, a, 0);
        self.b.insn(word);
        self.b.vst(TY_I128, 0, oa, 0);
        self.load_v(out, rtl)
    }

    /// Emits an atomic 2-input 16B ARM64 NEON bundle (`OP_VLD(0) -> OP_VLD(1) -> OP_INSN(word) -> OP_VST(0)`),
    /// lifted directly into SSA `Inst::VecBin` by `concorde-opt/src/lift.rs`.
    pub(crate) fn emit_neon_bin16(&mut self, ap: Pl, bp: Pl, word: u32, rtl: &crate::ty::TL) -> V {
        let out = self.obj(16, rtl.align.max(16));
        let oa = self.addr_as(out, crate::coro_live::EV_DEF);
        let a = self.addr_deferred(ap, crate::coro_live::EV_USE);
        let b = self.addr_deferred(bp, crate::coro_live::EV_USE);
        self.b.vld(TY_I128, 0, a, 0);
        self.b.vld(TY_I128, 1, b, 0);
        self.b.insn(word);
        self.b.vst(TY_I128, 0, oa, 0);
        self.load_v(out, rtl)
    }

    /// Emits an atomic 3-input 16B ARM64 NEON bundle (`OP_VLD(0..2) -> OP_INSN(word) -> OP_VST(0)`),
    /// lifted directly into SSA (`Inst::VecTbl` 2-table or `Inst::VecBsl`) by `concorde-opt/src/lift.rs`.
    pub(crate) fn emit_neon_tri16(&mut self, ap: Pl, bp: Pl, cp: Pl, word: u32, rtl: &crate::ty::TL) -> V {
        let out = self.obj(16, rtl.align.max(16));
        let oa = self.addr_as(out, crate::coro_live::EV_DEF);
        let a = self.addr_deferred(ap, crate::coro_live::EV_USE);
        let b = self.addr_deferred(bp, crate::coro_live::EV_USE);
        let c = self.addr_deferred(cp, crate::coro_live::EV_USE);
        self.b.vld(TY_I128, 0, a, 0);
        self.b.vld(TY_I128, 1, b, 0);
        self.b.vld(TY_I128, 2, c, 0);
        self.b.insn(word);
        self.b.vst(TY_I128, 0, oa, 0);
        self.load_v(out, rtl)
    }

    /// Emits an atomic 16B -> 8B ARM64 NEON narrowing extract bundle (`xtn.8b` or `xtn.4h`), lifted to
    /// `Inst::VecBin(UnzipEven) + Inst::VecExtract(I64, 0)` by `concorde-opt/src/lift.rs`.
    fn emit_neon_xtn(&mut self, ap: Pl, word: u32, rtl: &crate::ty::TL) -> V {
        let out = self.obj(8, rtl.align.max(8));
        let oa = self.addr_as(out, crate::coro_live::EV_DEF);
        let a = self.addr_deferred(ap, crate::coro_live::EV_USE);
        self.b.vld(TY_I128, 0, a, 0);
        self.b.insn(word);
        self.b.vst(TY_I64, 0, oa, 0);
        self.load_v(out, rtl)
    }

    /// Emits an atomic 8B -> 16B ARM64 NEON widening bundle (`uxtl`/`sxtl.{8h,4s,2d}`), lifted directly to
    /// `Inst::VecUn(ExtLoU/ExtLoS)` by `concorde-opt/src/lift.rs` (`vmovl_u8`/`vmovl_s8`/`vmovl_u16`/`vmovl_u32`).
    fn emit_neon_xtl(&mut self, ap: Pl, word: u32, rtl: &crate::ty::TL) -> V {
        let out = self.obj(16, rtl.align.max(16));
        let oa = self.addr_as(out, crate::coro_live::EV_DEF);
        let a = self.addr_deferred(ap, crate::coro_live::EV_USE);
        self.b.vld(TY_I64, 0, a, 0);
        self.b.insn(word);
        self.b.vst(TY_I128, 0, oa, 0);
        self.load_v(out, rtl)
    }

    /// Emits an atomic 2-input 16B ARM64 NEON variable right-shift bundle (`neg v1, v1` + `ushl`/`sshl v0, v0, v1`),
    /// lifted to `Inst::VecBin(LShr/AShr)` by `concorde-opt/src/lift.rs` (and constant-folded to 1-insn `ushr`/`sshr`
    /// once `sccp` collapses `core_arch`'s `if N == bits` guard!).
    fn emit_neon_shr16(&mut self, ap: Pl, bp: Pl, sz: u32, signed: bool, rtl: &crate::ty::TL) -> V {
        let out = self.obj(16, rtl.align.max(16));
        let oa = self.addr_as(out, crate::coro_live::EV_DEF);
        let a = self.addr_deferred(ap, crate::coro_live::EV_USE);
        let b = self.addr_deferred(bp, crate::coro_live::EV_USE);
        self.b.vld(TY_I128, 0, a, 0);
        self.b.vld(TY_I128, 1, b, 0);
        self.b.insn(0x6E20_B821 | sz); // neg.{16b,8h,4s} v1, v1
        self.b.insn((if signed { 0x4E21_4400 } else { 0x6E21_4400 }) | sz); // sshl / ushl v0, v0, v1
        self.b.vst(TY_I128, 0, oa, 0);
        self.load_v(out, rtl)
    }

    /// Emits an atomic 16B ARM64 NEON horizontal min/max reduction (`umaxv`/`smaxv`/`uminv`/`sminv` + `fmov w0, s0`
    /// + `OP_RETVAL`), lifted directly to `Inst::VecReduce` by `concorde-opt/src/lift.rs`.
    fn emit_neon_reduce16(&mut self, ap: Pl, word: u32, ety: u8) -> V {
        let a = self.addr_deferred(ap, crate::coro_live::EV_USE);
        self.b.vld(TY_I128, 0, a, 0);
        self.b.insn(word);
        self.b.insn(0x1E26_0000); // fmov w0, s0
        let d = self.tmp(ety);
        self.b.op(OP_RETVAL, ety, 0, d, 0, 0);
        V::Sc(d, ety)
    }

    /// Emits 16B/32B x86_64 SSE2/SSSE3 128-bit lane ops via `OP_SIMD64(ir_ty, sub)` (`TY_I8` `0..=4`:
    /// `paddsb`/`paddb`/`pcmpgtb`/`pcmpeqb`/`psubb`; `TY_I16` `0..=2`: `pmullw`/`paddw`/`psubw`).
    fn emit_x86_simd128_bin_ty(
        &mut self,
        ir_ty: u8,
        sub: u16,
        ap: Pl,
        bp: Pl,
        out: Pl,
        rtl: &crate::ty::TL,
    ) -> Option<V> {
        if self.cx.target.arch != concorde_load::Arch::X86_64
            || self.cx.ceval.mode
            || rtl.size == 0
            || !rtl.size.is_multiple_of(16)
        {
            return None;
        }
        let to_slot = |fx: &mut Self, pl: Pl| -> Slot {
            if let crate::fx::Base::Fr(s) = pl.b
                && pl.meta.is_none()
            {
                s + pl.off
            } else {
                let tmp = fx.b.slot_bytes(16, 16);
                fx.fr_top = fx.fr_top.max(tmp.saturating_add(16));
                fx.copy(Pl { b: crate::fx::Base::Fr(tmp), off: 0, meta: None }, pl, 16);
                tmp
            }
        };
        for lane in 0..(rtl.size / 16) {
            let base = lane * 16;
            let a_slot = to_slot(self, ap.at(base));
            let b_slot = to_slot(self, bp.at(base));
            let d_pl = out.at(base);
            if let crate::fx::Base::Fr(s) = d_pl.b
                && d_pl.meta.is_none()
            {
                self.b.op(OP_SIMD64, ir_ty, sub, s + d_pl.off, a_slot, b_slot);
            } else {
                let d_tmp = self.b.slot_bytes(16, 16);
                self.fr_top = self.fr_top.max(d_tmp.saturating_add(16));
                self.b.op(OP_SIMD64, ir_ty, sub, d_tmp, a_slot, b_slot);
                self.copy(d_pl, Pl { b: crate::fx::Base::Fr(d_tmp), off: 0, meta: None }, 16);
            }
        }
        Some(self.load_v(out, rtl))
    }

    /// Wraps `(lo, hi)` `TY_I64` results back into a 16-byte vector `V`.
    #[inline]
    fn vec_ret_2x64(&mut self, lo: Slot, hi: Slot, rtl: &crate::ty::TL) -> V {
        debug_assert_eq!(rtl.size, 16);
        let out = self.obj(16, rtl.align);
        self.st(out, TY_I64, lo);
        self.st(out.at(8), TY_I64, hi);
        self.load_v(out, rtl)
    }

    /// Expands per-lane MSB mask `m` (each lane is either `1 << shift` or `0`) to full all-1s/all-0s lanes:
    /// `m | (m - (m >> shift))` — zero cross-lane borrow, zero overflow on bit 63!
    #[inline]
    fn swar_expand_msb(&mut self, m: Slot, shift: u32) -> Slot {
        let m_shr = self.tmp(TY_I64);
        self.b.imm(OP_LSHRI, TY_I64, m_shr, m, shift);
        let lo = self.b.bin_new(OP_SUB, TY_I64, m, m_shr);
        self.b.bin_new(OP_OR, TY_I64, m, lo)
    }

    /// Broadcasts a 1-, 2-, 4-, or 8-byte integer scalar into a 64-bit word (constant-folded to 1 `OP_CONST` when
    /// `x` is a known constant, else native `OP_SIMD64 sub=0` for `esz == 1`).
    fn swar_splat64(&mut self, x: Slot, esz: u32) -> Slot {
        if matches!(esz, 1 | 2 | 4 | 8)
            && let Some(k) = self.const_u64_of(x, esz)
        {
            let bits = esz * 8;
            let lane = if bits == 64 { k } else { k & ((1u64 << bits) - 1) };
            let mut rep = 0u64;
            for i in 0..(8 / esz) {
                rep |= lane << (i * bits);
            }
            return self.konst(TY_I64, rep);
        }
        match esz {
            1 => {
                let d = self.tmp(TY_I64);
                self.b.op(OP_SIMD64, TY_I64, 0, d, x, 0);
                d
            }
            2 => {
                let x64 = self.int_conv(x, TY_I16, TY_I64, false);
                let mult = self.konst(TY_I64, 0x0001_0001_0001_0001);
                self.b.bin_new(OP_MUL, TY_I64, x64, mult)
            }
            4 => {
                let x64 = self.int_conv(x, TY_I32, TY_I64, false);
                let hi = self.tmp(TY_I64);
                self.b.imm(OP_SHLI, TY_I64, hi, x64, 32);
                self.b.bin_new(OP_OR, TY_I64, x64, hi)
            }
            _ => x,
        }
    }

    /// Lane-parallel wrapping addition inside a 64-bit word (zero cross-lane carry).
    fn swar_add64(&mut self, a: Slot, b: Slot, esz: u32) -> Slot {
        let Some((hi_m, lo_m, _)) = swar_masks(esz) else {
            return self.b.bin_new(OP_ADD, TY_I64, a, b);
        };
        let (lo, hi) = (self.konst(TY_I64, lo_m), self.konst(TY_I64, hi_m));
        let a_lo = self.b.bin_new(OP_AND, TY_I64, a, lo);
        let b_lo = self.b.bin_new(OP_AND, TY_I64, b, lo);
        let sum = self.b.bin_new(OP_ADD, TY_I64, a_lo, b_lo);
        let xab = self.b.bin_new(OP_XOR, TY_I64, a, b);
        let carry = self.b.bin_new(OP_AND, TY_I64, xab, hi);
        self.b.bin_new(OP_XOR, TY_I64, sum, carry)
    }

    /// Lane-parallel wrapping subtraction inside a 64-bit word (zero cross-lane borrow).
    fn swar_sub64(&mut self, a: Slot, b: Slot, esz: u32) -> Slot {
        let Some((hi_m, lo_m, _)) = swar_masks(esz) else {
            return self.b.bin_new(OP_SUB, TY_I64, a, b);
        };
        let (lo, hi) = (self.konst(TY_I64, lo_m), self.konst(TY_I64, hi_m));
        let a_hi = self.b.bin_new(OP_OR, TY_I64, a, hi);
        let b_lo = self.b.bin_new(OP_AND, TY_I64, b, lo);
        let diff = self.b.bin_new(OP_SUB, TY_I64, a_hi, b_lo);
        let nb = self.tmp(TY_I64);
        self.b.op(OP_NOT, TY_I64, 0, nb, b, 0);
        let xanb = self.b.bin_new(OP_XOR, TY_I64, a, nb);
        let fix = self.b.bin_new(OP_AND, TY_I64, xanb, hi);
        self.b.bin_new(OP_XOR, TY_I64, diff, fix)
    }

    /// Lane-parallel wrapping negation inside a 64-bit word.
    fn swar_neg64(&mut self, a: Slot, esz: u32) -> Slot {
        let Some((hi_m, lo_m, _)) = swar_masks(esz) else {
            let d = self.tmp(TY_I64);
            self.b.op(OP_NEG, TY_I64, 0, d, a, 0);
            return d;
        };
        let (lo, hi) = (self.konst(TY_I64, lo_m), self.konst(TY_I64, hi_m));
        let a_lo = self.b.bin_new(OP_AND, TY_I64, a, lo);
        let diff = self.b.bin_new(OP_SUB, TY_I64, hi, a_lo);
        let na = self.tmp(TY_I64);
        self.b.op(OP_NOT, TY_I64, 0, na, a, 0);
        let fix = self.b.bin_new(OP_AND, TY_I64, na, hi);
        self.b.bin_new(OP_XOR, TY_I64, diff, fix)
    }

    /// Lane-parallel integer comparison inside a 64-bit word (`eq`, `ne`, `lt`, `le`, `gt`, `ge`),
    /// returning all-1s / all-0s per lane for 1-, 2-, or 4-byte lanes.
    /// For 1-byte lanes (`uint8x8_t` / `int8x8_t`, e.g. `hashbrown::Group`), emits native `OP_SIMD64`
    /// (`vceq_u8`, `vclt_s8`, `vcge_s8` -> ARM64 NEON `.8b` / x86_64 SSE2 `pcmpeqb`/`pcmpgtb`).
    fn swar_cmp64(&mut self, cmp: &str, signed: bool, a: Slot, b: Slot, esz: u32) -> Slot {
        if esz == 1 {
            match (cmp, signed) {
                ("eq", _) => {
                    let d = self.tmp(TY_I64);
                    self.b.op(OP_SIMD64, TY_I64, 1, d, a, b);
                    return d;
                }
                ("ne", _) => {
                    let eq = self.tmp(TY_I64);
                    self.b.op(OP_SIMD64, TY_I64, 1, eq, a, b);
                    let d = self.tmp(TY_I64);
                    self.b.op(OP_NOT, TY_I64, 0, d, eq, 0);
                    return d;
                }
                ("lt", true) => {
                    let d = self.tmp(TY_I64);
                    self.b.op(OP_SIMD64, TY_I64, 2, d, a, b);
                    return d;
                }
                ("gt", true) => {
                    let d = self.tmp(TY_I64);
                    self.b.op(OP_SIMD64, TY_I64, 2, d, b, a);
                    return d;
                }
                ("ge", true) => {
                    let d = self.tmp(TY_I64);
                    self.b.op(OP_SIMD64, TY_I64, 3, d, a, b);
                    return d;
                }
                ("le", true) => {
                    let d = self.tmp(TY_I64);
                    self.b.op(OP_SIMD64, TY_I64, 3, d, b, a);
                    return d;
                }
                _ => {}
            }
        }
        let (hi_m, lo_m, shift) = swar_masks(esz).expect("swar_cmp64 requires 1/2/4-byte lanes");
        let (lo, hi) = (self.konst(TY_I64, lo_m), self.konst(TY_I64, hi_m));
        match cmp {
            "eq" | "ne" => {
                let d = self.b.bin_new(OP_XOR, TY_I64, a, b);
                let d_lo = self.b.bin_new(OP_AND, TY_I64, d, lo);
                let s = self.b.bin_new(OP_ADD, TY_I64, d_lo, lo);
                let nz = self.b.bin_new(OP_OR, TY_I64, s, d);
                let m = if cmp == "eq" {
                    let nnz = self.tmp(TY_I64);
                    self.b.op(OP_NOT, TY_I64, 0, nnz, nz, 0);
                    self.b.bin_new(OP_AND, TY_I64, nnz, hi)
                } else {
                    self.b.bin_new(OP_AND, TY_I64, nz, hi)
                };
                self.swar_expand_msb(m, shift)
            }
            _ => {
                // `lt`: x < y; `gt`: y < x; `ge`: !(x < y); `le`: !(y < x).
                let (x, y, invert) = match cmp {
                    "lt" => (a, b, false),
                    "gt" => (b, a, false),
                    "ge" => (a, b, true),
                    _ => (b, a, true),
                };
                let x_hi = self.b.bin_new(OP_OR, TY_I64, x, hi);
                let y_lo = self.b.bin_new(OP_AND, TY_I64, y, lo);
                let diff = self.b.bin_new(OP_SUB, TY_I64, x_hi, y_lo);
                let xxy = self.b.bin_new(OP_XOR, TY_I64, x, y);
                let t2 = self.b.bin_new(OP_OR, TY_I64, xxy, diff);
                let nt2 = self.tmp(TY_I64);
                self.b.op(OP_NOT, TY_I64, 0, nt2, t2, 0);
                // Unsigned MSB win: `(!x) & y`; signed MSB win: `x & (!y)` (sign flip cancels in `diff` & `x ^ y`!).
                let t1 = if signed {
                    let ny = self.tmp(TY_I64);
                    self.b.op(OP_NOT, TY_I64, 0, ny, y, 0);
                    self.b.bin_new(OP_AND, TY_I64, x, ny)
                } else {
                    let nx = self.tmp(TY_I64);
                    self.b.op(OP_NOT, TY_I64, 0, nx, x, 0);
                    self.b.bin_new(OP_AND, TY_I64, y, nx)
                };
                let m0 = self.b.bin_new(OP_OR, TY_I64, t1, nt2);
                let m = self.b.bin_new(OP_AND, TY_I64, m0, hi);
                let res = self.swar_expand_msb(m, shift);
                if invert {
                    let inv = self.tmp(TY_I64);
                    self.b.op(OP_NOT, TY_I64, 0, inv, res, 0);
                    inv
                } else {
                    res
                }
            }
        }
    }

    /// Branchless lane-parallel `simd_select(mask, yes, no)` inside a 64-bit word (non-zero mask lane selects `yes`).
    fn swar_select64(&mut self, mask: Slot, yes: Slot, no: Slot, esz: u32) -> Slot {
        let full = if esz == 8 {
            let z = self.konst(TY_I64, 0);
            let nz = self.b.cmp_new(OP_ICMP_NE, TY_I64, mask, z);
            let w = self.int_conv(nz, TY_I8, TY_I64, false);
            let m = self.tmp(TY_I64);
            self.b.op(OP_NEG, TY_I64, 0, m, w, 0);
            m
        } else {
            let zero = self.konst(TY_I64, 0);
            self.swar_cmp64("ne", false, mask, zero, esz)
        };
        let nfull = self.tmp(TY_I64);
        self.b.op(OP_NOT, TY_I64, 0, nfull, full, 0);
        let y_part = self.b.bin_new(OP_AND, TY_I64, yes, full);
        let n_part = self.b.bin_new(OP_AND, TY_I64, no, nfull);
        self.b.bin_new(OP_OR, TY_I64, y_part, n_part)
    }

    /// Pure-register 4×`u16` logical right shift inside a 64-bit word (accelerates `vshrn_n_u16` with zero stack ops).
    fn swar_lshr_u16x4(&mut self, a: Slot, b: Slot) -> Slot {
        let m16 = self.konst(TY_I64, 0xFFFF);
        let m15 = self.konst(TY_I64, 15);
        let mut acc = self.konst(TY_I64, 0);
        for lane in 0..4u32 {
            let sh = lane * 16;
            let a_sh = if sh == 0 {
                a
            } else {
                let t = self.tmp(TY_I64);
                self.b.imm(OP_LSHRI, TY_I64, t, a, sh);
                t
            };
            let b_sh = if sh == 0 {
                b
            } else {
                let t = self.tmp(TY_I64);
                self.b.imm(OP_LSHRI, TY_I64, t, b, sh);
                t
            };
            let al = if lane == 3 { a_sh } else { self.b.bin_new(OP_AND, TY_I64, a_sh, m16) };
            let bl = self.b.bin_new(OP_AND, TY_I64, b_sh, m15);
            let r = self.b.bin_new(OP_LSHR, TY_I64, al, bl);
            let placed = if sh == 0 {
                r
            } else {
                let t = self.tmp(TY_I64);
                self.b.imm(OP_SHLI, TY_I64, t, r, sh);
                t
            };
            acc = if lane == 0 { placed } else { self.b.bin_new(OP_OR, TY_I64, acc, placed) };
        }
        acc
    }

    /// Pure 64-bit SWAR narrowing pack `[u16; 8]` (`lo`, `hi`) -> `[u8; 8]` (`TY_I64`) for `vshrn_n_u16` (10 ALU ops!).
    fn swar_pack_u16x8_to_u8x8(&mut self, lo: Slot, hi: Slot) -> Slot {
        let m8 = self.konst(TY_I64, 0x00FF_00FF_00FF_00FF);
        let m16 = self.konst(TY_I64, 0x0000_FFFF_0000_FFFF);
        let m32 = self.konst(TY_I64, 0x0000_0000_FFFF_FFFF);
        let pack4 = |fx: &mut Self, x: Slot| -> Slot {
            let p0 = fx.b.bin_new(OP_AND, TY_I64, x, m8);
            let p0s = fx.tmp(TY_I64);
            fx.b.imm(OP_LSHRI, TY_I64, p0s, p0, 8);
            let p1 = fx.b.bin_new(OP_OR, TY_I64, p0, p0s);
            let p1m = fx.b.bin_new(OP_AND, TY_I64, p1, m16);
            let p1s = fx.tmp(TY_I64);
            fx.b.imm(OP_LSHRI, TY_I64, p1s, p1m, 16);
            let p2 = fx.b.bin_new(OP_OR, TY_I64, p1m, p1s);
            fx.b.bin_new(OP_AND, TY_I64, p2, m32)
        };
        let plo = pack4(self, lo);
        let phi = pack4(self, hi);
        let phi_sh = self.tmp(TY_I64);
        self.b.imm(OP_SHLI, TY_I64, phi_sh, phi, 32);
        self.b.bin_new(OP_OR, TY_I64, plo, phi_sh)
    }

    /// Pure 64-bit SWAR narrowing pack `[u32; 4]` (`lo`, `hi`) -> `[u16; 4]` (`TY_I64`).
    fn swar_pack_u32x4_to_u16x4(&mut self, lo: Slot, hi: Slot) -> Slot {
        let m_lo = self.konst(TY_I64, 0x0000_0000_0000_FFFF);
        let m_hi = self.konst(TY_I64, 0x0000_0000_FFFF_0000);
        let pack2 = |fx: &mut Self, x: Slot| -> Slot {
            let l = fx.b.bin_new(OP_AND, TY_I64, x, m_lo);
            let xs = fx.tmp(TY_I64);
            fx.b.imm(OP_LSHRI, TY_I64, xs, x, 16);
            let h = fx.b.bin_new(OP_AND, TY_I64, xs, m_hi);
            fx.b.bin_new(OP_OR, TY_I64, l, h)
        };
        let plo = pack2(self, lo);
        let phi = pack2(self, hi);
        let phi_sh = self.tmp(TY_I64);
        self.b.imm(OP_SHLI, TY_I64, phi_sh, phi, 32);
        self.b.bin_new(OP_OR, TY_I64, plo, phi_sh)
    }

    pub fn simd_intrinsic(&mut self, name: &str, vals: &[(V, u32)], ret: u32) -> R<Option<V>> {
        let Some(op) = name.strip_prefix("simd_") else { return Ok(None) };
        if op == "splat" {
            // `simd_splat::<V, T>(value)`: the vector type is the result's.
            let (et, n) = self.vec_shape(ret)?;
            let (etl, rtl) = (self.tl(et)?, self.tl(ret)?);
            let ety = etl.sc.ok_or("simd lane of a non-scalar")?;
            let x = self.sc(vals[0].0, ety)?;
            if !matches!(ety, TY_F32 | TY_F64) && matches!(etl.size, 1 | 2 | 4 | 8) {
                if rtl.size == 8 {
                    let w = self.swar_splat64(x, etl.size);
                    return Ok(Some(self.vec_ret_u64(w, &rtl)));
                }
                if rtl.size == 16 {
                    let w = self.swar_splat64(x, etl.size);
                    return Ok(Some(self.vec_ret_2x64(w, w, &rtl)));
                }
                if rtl.size == 32 {
                    let w = self.swar_splat64(x, etl.size);
                    let out = self.obj(32, rtl.align);
                    for q in 0..4u32 {
                        self.st(out.at(q * 8), TY_I64, w);
                    }
                    return Ok(Some(self.load_v(out, &rtl)));
                }
            }
            if self.cx.target.arch == concorde_load::Arch::Aarch64 && rtl.size == 16 && matches!(ety, TY_F32 | TY_F64) {
                let xp = self.obj(etl.size, etl.align);
                self.st(xp, ety, x);
                let out = self.obj(16, rtl.align.max(16));
                let oa = self.addr_as(out, crate::coro_live::EV_DEF);
                let xpa = self.addr_deferred(xp, crate::coro_live::EV_USE);
                self.b.vld(ety, 0, xpa, 0);
                self.b.insn(if ety == TY_F32 { 0x4E04_0400 } else { 0x4E08_0400 }); // dup.{4s,2d} v0, v0[0]
                self.b.vst(TY_I128, 0, oa, 0);
                return Ok(Some(self.load_v(out, &rtl)));
            }
            let out = self.obj(rtl.size, rtl.align);
            for i in 0..n {
                self.st(out.at(i as u32 * etl.size), ety, x);
            }
            return Ok(Some(self.load_v(out, &rtl)));
        }
        let vt = vals[0].1;
        // The first argument of `simd_select_bitmask` is an integer or byte array mask (`simd_lanes.rs`).
        let (et, n) = match self.vec_shape(vt).ok().filter(|_| matches!(self.cx.kind_of(vt), Kind::Adt(_))) {
            Some(x) => x,
            None => {
                return self
                    .simd_lanes(op, vals, ret)?
                    .map_or_else(|| Err(format!("simd lanes of {}", self.cx.show(vt))), |v| Ok(Some(v)));
            }
        };
        let etl = self.tl(et)?;
        let (esz, ety) = (etl.size, etl.sc.ok_or("simd lane of a non-scalar")?);
        let signed = self.cx.tint(et).is_some_and(|x| x.1);
        let float = matches!(ety, TY_F32 | TY_F64);
        let vtl = self.tl(vt)?;
        let rtl = self.tl(ret)?;

        // ---- Native 16B ARM64 NEON bundles + 64-bit register SWAR fast paths for integer/bitwise ops ----
        if matches!(op, "and" | "or" | "xor") && vtl.size == rtl.size {
            let code = match op {
                "and" => OP_AND,
                "or" => OP_OR,
                _ => OP_XOR,
            };
            if vtl.size == 8 {
                let a64 = self.vec_load_u64(vals[0].0, &vtl);
                let b64 = self.vec_load_u64(vals[1].0, &vtl);
                let d = self.b.bin_new(code, TY_I64, a64, b64);
                return Ok(Some(self.vec_ret_u64(d, &rtl)));
            }
            if vtl.size == 16 {
                if self.cx.target.arch == concorde_load::Arch::Aarch64 {
                    let word = match op {
                        "and" => 0x4E21_1C00, // and.16b v0, v0, v1
                        "or" => 0x4EA1_1C00,  // orr.16b v0, v0, v1
                        _ => 0x6E21_1C00,     // eor.16b v0, v0, v1
                    };
                    let ap = self.v_place(vals[0].0, &vtl);
                    let bp = self.v_place(vals[1].0, &vtl);
                    return Ok(Some(self.emit_neon_bin16(ap, bp, word, &rtl)));
                }
                let (a_lo, a_hi) = self.vec_load_2x64(vals[0].0, &vtl);
                let (b_lo, b_hi) = self.vec_load_2x64(vals[1].0, &vtl);
                let d_lo = self.b.bin_new(code, TY_I64, a_lo, b_lo);
                let d_hi = self.b.bin_new(code, TY_I64, a_hi, b_hi);
                return Ok(Some(self.vec_ret_2x64(d_lo, d_hi, &rtl)));
            }
            if vtl.size == 32 {
                let ap = self.v_place(vals[0].0, &vtl);
                let bp = self.v_place(vals[1].0, &vtl);
                let out = self.obj(32, rtl.align);
                for q in 0..4u32 {
                    let (x, y) = (self.ld(ap.at(q * 8), TY_I64), self.ld(bp.at(q * 8), TY_I64));
                    let d = self.b.bin_new(code, TY_I64, x, y);
                    self.st(out.at(q * 8), TY_I64, d);
                }
                return Ok(Some(self.load_v(out, &rtl)));
            }
        }
        if !float && matches!(op, "add" | "sub") && vtl.size == rtl.size && matches!(esz, 1 | 2 | 4 | 8) {
            if self.cx.target.arch == concorde_load::Arch::X86_64
                && !self.cx.ceval.mode
                && matches!(vtl.size, 16 | 32)
                && (matches!(esz, 1 | 2 | 4) || (esz == 8 && op == "add"))
            {
                let (ir_ty, sub) = match (esz, op == "add") {
                    (1, true) => (TY_I8, 1u16),   // paddb
                    (1, false) => (TY_I8, 4u16),  // psubb
                    (2, true) => (TY_I16, 1u16),  // paddw
                    (2, false) => (TY_I16, 2u16), // psubw
                    (4, true) => (TY_I16, 3u16),  // paddd
                    (4, false) => (TY_I16, 4u16), // psubd
                    _ => (TY_I16, 7u16),          // paddq
                };
                let ap = self.v_place(vals[0].0, &vtl);
                let bp = self.v_place(vals[1].0, &vtl);
                let out = self.obj(rtl.size, rtl.align);
                if let Some(v) = self.emit_x86_simd128_bin_ty(ir_ty, sub, ap, bp, out, &rtl) {
                    return Ok(Some(v));
                }
            }
            if vtl.size == 8 {
                let a64 = self.vec_load_u64(vals[0].0, &vtl);
                let b64 = self.vec_load_u64(vals[1].0, &vtl);
                let d = if op == "add" { self.swar_add64(a64, b64, esz) } else { self.swar_sub64(a64, b64, esz) };
                return Ok(Some(self.vec_ret_u64(d, &rtl)));
            }
            if vtl.size == 16 {
                if self.cx.target.arch == concorde_load::Arch::Aarch64
                    && !self.cx.ceval.mode
                    && let Some(sz) = Self::neon_sz_bits_64(esz)
                {
                    let base = if op == "add" { 0x4E21_8400 } else { 0x6E21_8400 };
                    let ap = self.v_place(vals[0].0, &vtl);
                    let bp = self.v_place(vals[1].0, &vtl);
                    return Ok(Some(self.emit_neon_bin16(ap, bp, base | sz, &rtl)));
                }
                let (a_lo, a_hi) = self.vec_load_2x64(vals[0].0, &vtl);
                let (b_lo, b_hi) = self.vec_load_2x64(vals[1].0, &vtl);
                let (d_lo, d_hi) = if op == "add" {
                    (self.swar_add64(a_lo, b_lo, esz), self.swar_add64(a_hi, b_hi, esz))
                } else {
                    (self.swar_sub64(a_lo, b_lo, esz), self.swar_sub64(a_hi, b_hi, esz))
                };
                return Ok(Some(self.vec_ret_2x64(d_lo, d_hi, &rtl)));
            }
            if vtl.size == 32 {
                let ap = self.v_place(vals[0].0, &vtl);
                let bp = self.v_place(vals[1].0, &vtl);
                let out = self.obj(32, rtl.align);
                for q in 0..4u32 {
                    let (x, y) = (self.ld(ap.at(q * 8), TY_I64), self.ld(bp.at(q * 8), TY_I64));
                    let d = if op == "add" { self.swar_add64(x, y, esz) } else { self.swar_sub64(x, y, esz) };
                    self.st(out.at(q * 8), TY_I64, d);
                }
                return Ok(Some(self.load_v(out, &rtl)));
            }
        }
        if !float && matches!(op, "shl" | "shr") && vtl.size == rtl.size && matches!(esz, 1 | 2 | 4 | 8) {
            let is_shl = op == "shl";
            if vtl.size == 8 {
                let a64 = self.vec_load_u64(vals[0].0, &vtl);
                let b64 = self.vec_load_u64(vals[1].0, &vtl);
                if let Some(bw) = self.const_u64_of(b64, 8)
                    && let Some(k) = Self::uniform_lane(bw, esz)
                {
                    let d = self.swar_shift_const64(a64, esz, k as u32, is_shl, signed);
                    return Ok(Some(self.vec_ret_u64(d, &rtl)));
                }
                if esz == 8 {
                    let code = if is_shl {
                        OP_SHL
                    } else if signed {
                        OP_ASHR
                    } else {
                        OP_LSHR
                    };
                    let d = self.b.bin_new(code, TY_I64, a64, b64);
                    return Ok(Some(self.vec_ret_u64(d, &rtl)));
                }
                if !is_shl && !signed && esz == 2 {
                    let d = self.swar_lshr_u16x4(a64, b64);
                    return Ok(Some(self.vec_ret_u64(d, &rtl)));
                }
            }
            if self.cx.target.arch == concorde_load::Arch::X86_64
                && !self.cx.ceval.mode
                && esz == 4
                && matches!(vtl.size, 16 | 32)
            {
                let ap = self.v_place(vals[0].0, &vtl);
                let bp = self.v_place(vals[1].0, &vtl);
                let k_opt = if vtl.size == 16 {
                    self.const_uniform_lane_of_vec(bp, 4, 4)
                } else {
                    match (self.const_uniform_lane_of_vec(bp, 4, 4), self.const_uniform_lane_of_vec(bp.at(16), 4, 4)) {
                        (Some(k0), Some(k1)) if k0 == k1 => Some(k0),
                        _ => None,
                    }
                };
                if let Some(k) = k_opt {
                    let sh = (k as u32) & 31;
                    if sh == 0 {
                        return Ok(Some(self.load_v(ap, &rtl)));
                    }
                    // Emit 16B constant count slot(s) directly before `OP_SIMD64(TY_I8, 5..=7)` (`psrld`/`pslld`/
                    // `psrad`) so `lift.rs` lifts straight to `VecUn(I32, UShrImm|ShlImm|SShrImm)` pre-inline!
                    let sub = if is_shl {
                        6u16 // pslld
                    } else if signed {
                        7u16 // psrad
                    } else {
                        5u16 // psrld
                    };
                    let cnt_slot = self.b.slot_bytes(rtl.size, 16);
                    self.fr_top = self.fr_top.max(cnt_slot.saturating_add(rtl.size));
                    for lane in 0..(rtl.size / 16) {
                        let c_off = cnt_slot + lane * 16;
                        self.b.op(OP_CONST, TY_I64, 0, c_off, sh, 0);
                        self.b.op(OP_CONST, TY_I64, 0, c_off + 8, 0, 0);
                    }
                    let cnt_pl = Pl { b: crate::fx::Base::Fr(cnt_slot), off: 0, meta: None };
                    let out = self.obj(rtl.size, rtl.align);
                    if let Some(v) = self.emit_x86_simd128_bin_ty(TY_I8, sub, ap, cnt_pl, out, &rtl) {
                        return Ok(Some(v));
                    }
                }
            }
            if vtl.size == 16 {
                if self.cx.target.arch == concorde_load::Arch::Aarch64 && matches!(esz, 1 | 2 | 4) {
                    let ap = self.v_place(vals[0].0, &vtl);
                    let bp = self.v_place(vals[1].0, &vtl);
                    if let Some(k) = self.const_uniform_lane_of_vec(bp, esz, n as usize) {
                        let bits = esz * 8;
                        let sh = (k as u32) & (bits - 1);
                        if sh == 0 {
                            return Ok(Some(self.load_v(ap, &rtl)));
                        }
                        let word = if is_shl {
                            0x4F00_5400 | ((bits + sh) << 16)
                        } else if signed {
                            0x4F00_0400 | ((2 * bits - sh) << 16)
                        } else {
                            0x6F00_0400 | ((2 * bits - sh) << 16)
                        };
                        return Ok(Some(self.emit_neon_un16(ap, word, &rtl)));
                    }
                    // Variable (or cross-branch `if N == bits` in `core_arch::vshrq_n_*`) 16B NEON shift:
                    // lifted to `VecBin(Shl/LShr/AShr)` and folded to 1-insn `ushr`/`sshr`/`shl` after `sccp`!
                    if let Some(sz) = Self::neon_sz_bits(esz) {
                        if is_shl {
                            return Ok(Some(self.emit_neon_bin16(ap, bp, 0x6E21_4400 | sz, &rtl))); // ushl
                        }
                        return Ok(Some(self.emit_neon_shr16(ap, bp, sz, signed, &rtl)));
                    }
                }
                let (a_lo, a_hi) = self.vec_load_2x64(vals[0].0, &vtl);
                let (b_lo, b_hi) = self.vec_load_2x64(vals[1].0, &vtl);
                if let (Some(w0), Some(w1)) = (self.const_u64_of(b_lo, 8), self.const_u64_of(b_hi, 8))
                    && w0 == w1
                    && let Some(k) = Self::uniform_lane(w0, esz)
                {
                    let d_lo = self.swar_shift_const64(a_lo, esz, k as u32, is_shl, signed);
                    let d_hi = self.swar_shift_const64(a_hi, esz, k as u32, is_shl, signed);
                    return Ok(Some(self.vec_ret_2x64(d_lo, d_hi, &rtl)));
                }
                if esz == 8 {
                    let code = if is_shl {
                        OP_SHL
                    } else if signed {
                        OP_ASHR
                    } else {
                        OP_LSHR
                    };
                    let d_lo = self.b.bin_new(code, TY_I64, a_lo, b_lo);
                    let d_hi = self.b.bin_new(code, TY_I64, a_hi, b_hi);
                    return Ok(Some(self.vec_ret_2x64(d_lo, d_hi, &rtl)));
                }
                if !is_shl && !signed && esz == 2 {
                    let d_lo = self.swar_lshr_u16x4(a_lo, b_lo);
                    let d_hi = self.swar_lshr_u16x4(a_hi, b_hi);
                    return Ok(Some(self.vec_ret_2x64(d_lo, d_hi, &rtl)));
                }
            }
        }

        // ---- Native 16B ARM64 NEON + 64-bit register SWAR comparisons (`vceq`, `vcgt`, `vcge`, `vclt`, `vcle`) ----
        if let Some(cmp) = op.strip_prefix("").filter(|o| matches!(*o, "eq" | "ne" | "lt" | "le" | "gt" | "ge")) {
            let (rt, _) = self.vec_shape(ret)?;
            let rl = self.tl(rt)?;
            let (rsz, rty) = (rl.size, rl.sc.ok_or("simd mask lane")?);
            if self.cx.target.arch == concorde_load::Arch::Aarch64
                && !self.cx.ceval.mode
                && !float
                && rsz == esz
                && vtl.size == 16
                && rtl.size == 16
                && let Some(sz) = Self::neon_sz_bits_64(esz)
            {
                let ap = self.v_place(vals[0].0, &vtl);
                let bp = self.v_place(vals[1].0, &vtl);
                if cmp == "ne" {
                    let eq = self.emit_neon_bin16(ap, bp, 0x6E21_8C00 | sz, &rtl);
                    let eqp = self.v_place(eq, &rtl);
                    return Ok(Some(self.emit_neon_un16(eqp, 0x6E20_5800, &rtl))); // mvn.16b
                }
                let (x, y, base) = match (cmp, signed) {
                    ("eq", _) => (ap, bp, 0x6E21_8C00),     // cmeq
                    ("gt", true) => (ap, bp, 0x4E21_3400),  // cmgt
                    ("lt", true) => (bp, ap, 0x4E21_3400),  // cmgt(b, a)
                    ("ge", true) => (ap, bp, 0x4E21_3C00),  // cmge
                    (_, true) => (bp, ap, 0x4E21_3C00),     // cmge(b, a)
                    ("gt", false) => (ap, bp, 0x6E21_3400), // cmhi
                    ("lt", false) => (bp, ap, 0x6E21_3400), // cmhi(b, a)
                    ("ge", false) => (ap, bp, 0x6E21_3C00), // cmhs
                    (_, false) => (bp, ap, 0x6E21_3C00),    // cmhs(b, a)
                };
                return Ok(Some(self.emit_neon_bin16(x, y, base | sz, &rtl)));
            }
            if !float && rsz == esz && swar_masks(esz).is_some() {
                if self.cx.target.arch == concorde_load::Arch::X86_64
                    && !self.cx.ceval.mode
                    && matches!(esz, 1 | 4)
                    && vtl.size == rtl.size
                    && matches!(vtl.size, 16 | 32)
                    && (cmp == "eq" || (signed && matches!(cmp, "gt" | "lt")))
                {
                    let ap = self.v_place(vals[0].0, &vtl);
                    let bp = self.v_place(vals[1].0, &vtl);
                    let out = self.obj(rtl.size, rtl.align);
                    let (ir_ty, sub, x, y) = match (esz, cmp) {
                        (1, "eq") => (TY_I8, 3u16, ap, bp),  // pcmpeqb
                        (1, "gt") => (TY_I8, 2u16, ap, bp),  // pcmpgtb(a, b)
                        (1, _) => (TY_I8, 2u16, bp, ap),     // pcmpgtb(b, a)
                        (_, "eq") => (TY_I16, 5u16, ap, bp), // pcmpeqd
                        (_, "gt") => (TY_I16, 6u16, ap, bp), // pcmpgtd(a, b)
                        _ => (TY_I16, 6u16, bp, ap),         // pcmpgtd(b, a)
                    };
                    if let Some(v) = self.emit_x86_simd128_bin_ty(ir_ty, sub, x, y, out, &rtl) {
                        return Ok(Some(v));
                    }
                }
                if vtl.size == 8 && rtl.size == 8 {
                    let a64 = self.vec_load_u64(vals[0].0, &vtl);
                    let b64 = self.vec_load_u64(vals[1].0, &vtl);
                    let d = self.swar_cmp64(cmp, signed, a64, b64, esz);
                    return Ok(Some(self.vec_ret_u64(d, &rtl)));
                }
                if vtl.size == 16 && rtl.size == 16 {
                    let (a_lo, a_hi) = self.vec_load_2x64(vals[0].0, &vtl);
                    let (b_lo, b_hi) = self.vec_load_2x64(vals[1].0, &vtl);
                    let d_lo = self.swar_cmp64(cmp, signed, a_lo, b_lo, esz);
                    let d_hi = self.swar_cmp64(cmp, signed, a_hi, b_hi, esz);
                    return Ok(Some(self.vec_ret_2x64(d_lo, d_hi, &rtl)));
                }
                if vtl.size == 32 && rtl.size == 32 {
                    let ap = self.v_place(vals[0].0, &vtl);
                    let bp = self.v_place(vals[1].0, &vtl);
                    let out = self.obj(32, rtl.align);
                    for q in 0..4u32 {
                        let (x, y) = (self.ld(ap.at(q * 8), TY_I64), self.ld(bp.at(q * 8), TY_I64));
                        let d = self.swar_cmp64(cmp, signed, x, y, esz);
                        self.st(out.at(q * 8), TY_I64, d);
                    }
                    return Ok(Some(self.load_v(out, &rtl)));
                }
            }
            // Native 16B ARM64 NEON float comparisons (`fcmeq`/`fcmgt`/`fcmge`/`fcmeq+mvn` for `glam`!).
            if float
                && self.cx.target.arch == concorde_load::Arch::Aarch64
                && vtl.size == 16
                && rtl.size == 16
                && rsz == esz
                && matches!(esz, 4 | 8)
            {
                let fsz = if esz == 8 { 1u32 << 22 } else { 0 };
                let ap = self.v_place(vals[0].0, &vtl);
                let bp = self.v_place(vals[1].0, &vtl);
                if cmp == "ne" {
                    let eq = self.emit_neon_bin16(ap, bp, 0x4E21_E400 | fsz, &rtl); // fcmeq
                    let eqp = self.v_place(eq, &rtl);
                    return Ok(Some(self.emit_neon_un16(eqp, 0x6E20_5800, &rtl))); // mvn.16b
                }
                let (x, y, base) = match cmp {
                    "eq" => (ap, bp, 0x4E21_E400), // fcmeq
                    "gt" => (ap, bp, 0x6EA1_E400), // fcmgt
                    "lt" => (bp, ap, 0x6EA1_E400), // fcmgt(b, a)
                    "ge" => (ap, bp, 0x6E21_E400), // fcmge
                    _ => (bp, ap, 0x6E21_E400),    // fcmge(b, a)
                };
                return Ok(Some(self.emit_neon_bin16(x, y, base | fsz, &rtl)));
            }
            // Fallback: float lanes, 64-bit lanes, or mismatched mask lane widths.
            let a = self.v_place(vals[0].0, &vtl);
            let b = self.v_place(vals[1].0, &vtl);
            let out = self.obj(rtl.size, rtl.align);
            for i in 0..n {
                let (x, y) = (self.lane(a, i, esz, ety), self.lane(b, i, esz, ety));
                let (code, swap) = match (cmp, float, signed) {
                    ("eq", true, _) => (OP_FCMP_EQ, false),
                    ("ne", true, _) => (OP_FCMP_NE, false),
                    ("lt", true, _) => (OP_FCMP_LT, false),
                    ("le", true, _) => (OP_FCMP_LE, false),
                    ("gt", true, _) => (OP_FCMP_GT, false),
                    ("ge", true, _) => (OP_FCMP_GE, false),
                    ("eq", _, _) => (OP_ICMP_EQ, false),
                    ("ne", _, _) => (OP_ICMP_NE, false),
                    ("lt", _, s) => (if s { OP_ICMP_SLT } else { OP_ICMP_ULT }, false),
                    ("le", _, s) => (if s { OP_ICMP_SLE } else { OP_ICMP_ULE }, false),
                    ("gt", _, s) => (if s { OP_ICMP_SLT } else { OP_ICMP_ULT }, true),
                    (_, _, s) => (if s { OP_ICMP_SLE } else { OP_ICMP_ULE }, true),
                };
                let c = self.tmp(TY_I8);
                let (x, y) = if swap { (y, x) } else { (x, y) };
                self.b.bin(code, ety, c, x, y);
                let wide = self.int_conv(c, TY_I8, rty, false);
                let m = self.tmp(rty);
                self.b.op(OP_NEG, rty, 0, m, wide, 0);
                self.st(out.at(i as u32 * rsz), rty, m);
            }
            return Ok(Some(self.load_v(out, &rtl)));
        }

        // ---- Zero-escape `simd_extract` / `simd_insert` (`vget_lane_u64` on `uint64x1_t` = 0 ops!) ----
        match op {
            "extract" | "extract_dyn" => {
                if n == 1 {
                    return Ok(Some(V::Sc(self.sc(vals[0].0, ety)?, ety)));
                }
                let idx = self.sc(vals[1].0, TY_I32)?;
                if let Some(k) = self.const_u64_of(idx, 4)
                    && k < n
                {
                    let a = self.v_place(vals[0].0, &vtl);
                    return Ok(Some(V::Sc(self.lane(a, k, esz, ety), ety)));
                }
                if vtl.size == 8 && !float && matches!(esz, 1 | 2 | 4) {
                    let w64 = self.vec_load_u64(vals[0].0, &vtl);
                    let idx64 = self.int_conv(idx, TY_I32, TY_I64, false);
                    let bit_sh = self.tmp(TY_I64);
                    self.b.imm(OP_SHLI, TY_I64, bit_sh, idx64, (esz * 8).trailing_zeros());
                    let shifted = self.b.bin_new(OP_LSHR, TY_I64, w64, bit_sh);
                    let d = self.int_conv(shifted, TY_I64, ety, false);
                    return Ok(Some(V::Sc(d, ety)));
                }
                if vtl.size == 16 && !float && esz == 8 {
                    let (lo, hi) = self.vec_load_2x64(vals[0].0, &vtl);
                    let z = self.konst(TY_I32, 0);
                    let is1 = self.b.cmp_new(OP_ICMP_NE, TY_I32, idx, z);
                    return Ok(Some(V::Sc(self.emit_select(TY_I64, is1, hi, lo), TY_I64)));
                }
                let a = self.v_place(vals[0].0, &vtl);
                let i64_ = self.int_conv(idx, TY_I32, TY_I64, false);
                let base = self.addr_as(a, crate::coro_live::EV_USE);
                let p = self.scaled_ptr(base, i64_, esz);
                let d = self.tmp(ety);
                self.b.load(ety, d, p, 0);
                return Ok(Some(V::Sc(d, ety)));
            }
            "insert" | "insert_dyn" => {
                let x = self.sc(vals[2].0, ety)?;
                if n == 1 {
                    let out = self.obj(vtl.size, vtl.align);
                    self.st(out, ety, x);
                    return Ok(Some(self.load_v(out, &vtl)));
                }
                let a = self.v_place(vals[0].0, &vtl);
                let idx = self.sc(vals[1].0, TY_I32)?;
                if let Some(k) = self.const_u64_of(idx, 4)
                    && k < n
                {
                    if self.cx.target.arch == concorde_load::Arch::Aarch64
                        && vtl.size == 16
                        && !float
                        && matches!(esz, 1 | 2 | 4 | 8)
                    {
                        let xp = self.obj(esz, etl.align);
                        self.st(xp, ety, x);
                        let out = self.obj(16, vtl.align.max(16));
                        let oa = self.addr_as(out, crate::coro_live::EV_DEF);
                        let aa = self.addr_deferred(a, crate::coro_live::EV_USE);
                        let xa = self.addr_deferred(xp, crate::coro_live::EV_USE);
                        let imm5 = (((k as u32) << 1) | 1) << esz.trailing_zeros();
                        self.b.vld(TY_I128, 0, aa, 0);
                        self.b.vld(ety, 1, xa, 0);
                        self.b.insn(0x6E00_0420 | (imm5 << 16)); // ins v0.{b,h,s,d}[k], v1.{b,h,s,d}[0]
                        self.b.vst(TY_I128, 0, oa, 0);
                        return Ok(Some(self.load_v(out, &vtl)));
                    }
                    let out = self.obj(vtl.size, vtl.align);
                    self.copy(out, a, vtl.size);
                    self.st(out.at(k as u32 * esz), ety, x);
                    return Ok(Some(self.load_v(out, &vtl)));
                }
                let out = self.obj(vtl.size, vtl.align);
                self.copy(out, a, vtl.size);
                let i64_ = self.int_conv(idx, TY_I32, TY_I64, false);
                let base = self.addr_as(out, crate::coro_live::EV_PART);
                let p = self.scaled_ptr(base, i64_, esz);
                self.b.store(ety, p, x, 0);
                return Ok(Some(self.load_v(out, &vtl)));
            }
            "neg" if !float && vtl.size == rtl.size && matches!(esz, 1 | 2 | 4 | 8) => {
                if vtl.size == 8 {
                    let a64 = self.vec_load_u64(vals[0].0, &vtl);
                    let d = self.swar_neg64(a64, esz);
                    return Ok(Some(self.vec_ret_u64(d, &rtl)));
                }
                if vtl.size == 16 {
                    if self.cx.target.arch == concorde_load::Arch::Aarch64
                        && !self.cx.ceval.mode
                        && let Some(sz) = Self::neon_sz_bits_64(esz)
                    {
                        let ap = self.v_place(vals[0].0, &vtl);
                        return Ok(Some(self.emit_neon_un16(ap, 0x6E20_B800 | sz, &rtl))); // neg.{16b,8h,4s,2d}
                    }
                    let (a_lo, a_hi) = self.vec_load_2x64(vals[0].0, &vtl);
                    let d_lo = self.swar_neg64(a_lo, esz);
                    let d_hi = self.swar_neg64(a_hi, esz);
                    return Ok(Some(self.vec_ret_2x64(d_lo, d_hi, &rtl)));
                }
            }
            "select" if !float => {
                let (yt, _) = self.vec_shape(vals[1].1)?;
                let ytl = self.tl(yt)?;
                let (ysz, yty) = (ytl.size, ytl.sc.ok_or("simd lane of a non-scalar")?);
                let ttl = self.tl(vals[1].1)?;
                if !matches!(yty, TY_F32 | TY_F64)
                    && ysz == esz
                    && vtl.size == ttl.size
                    && ttl.size == rtl.size
                    && matches!(esz, 1 | 2 | 4 | 8)
                {
                    if vtl.size == 8 {
                        let m64 = self.vec_load_u64(vals[0].0, &vtl);
                        let y64 = self.vec_load_u64(vals[1].0, &ttl);
                        let n64 = self.vec_load_u64(vals[2].0, &ttl);
                        let d = self.swar_select64(m64, y64, n64, esz);
                        return Ok(Some(self.vec_ret_u64(d, &rtl)));
                    }
                    if vtl.size == 16 {
                        if self.cx.target.arch == concorde_load::Arch::Aarch64 && !self.cx.ceval.mode {
                            let mp = self.v_place(vals[0].0, &vtl);
                            let yp = self.v_place(vals[1].0, &ttl);
                            let np = self.v_place(vals[2].0, &ttl);
                            return Ok(Some(self.emit_neon_tri16(mp, yp, np, 0x6E62_1C20, &rtl))); // bsl.16b
                        }
                        let (m_lo, m_hi) = self.vec_load_2x64(vals[0].0, &vtl);
                        let (y_lo, y_hi) = self.vec_load_2x64(vals[1].0, &ttl);
                        let (n_lo, n_hi) = self.vec_load_2x64(vals[2].0, &ttl);
                        let d_lo = self.swar_select64(m_lo, y_lo, n_lo, esz);
                        let d_hi = self.swar_select64(m_hi, y_hi, n_hi, esz);
                        return Ok(Some(self.vec_ret_2x64(d_lo, d_hi, &rtl)));
                    }
                }
            }
            "cast" | "as" if !float => {
                let (rt, _) = self.vec_shape(ret)?;
                let rl = self.tl(rt)?;
                let (rsz, rty) = (rl.size, rl.sc.ok_or("simd lane of a non-scalar")?);
                if !matches!(rty, TY_F32 | TY_F64) {
                    // Same-width signed/unsigned reinterpret: direct 64-bit register copy!
                    if rsz == esz && vtl.size == rtl.size {
                        if vtl.size == 8 {
                            let w = self.vec_load_u64(vals[0].0, &vtl);
                            return Ok(Some(self.vec_ret_u64(w, &rtl)));
                        }
                        if vtl.size == 16 {
                            let (lo, hi) = self.vec_load_2x64(vals[0].0, &vtl);
                            return Ok(Some(self.vec_ret_2x64(lo, hi, &rtl)));
                        }
                        if vtl.size == 32 {
                            let ap = self.v_place(vals[0].0, &vtl);
                            let out = self.obj(32, rtl.align);
                            self.copy(out, ap, 32);
                            return Ok(Some(self.load_v(out, &rtl)));
                        }
                    }
                    // `[u16/i16; 8] -> [u8/i8; 8]` (native ARM64 `xtn.8b` or 10-op SWAR pack for `vshrn_n_u16`!)
                    if esz == 2 && rsz == 1 && n == 8 && vtl.size == 16 && rtl.size == 8 {
                        if self.cx.target.arch == concorde_load::Arch::Aarch64 {
                            let ap = self.v_place(vals[0].0, &vtl);
                            return Ok(Some(self.emit_neon_xtn(ap, 0x0E21_2800, &rtl))); // xtn.8b
                        }
                        let (lo, hi) = self.vec_load_2x64(vals[0].0, &vtl);
                        let packed = self.swar_pack_u16x8_to_u8x8(lo, hi);
                        return Ok(Some(self.vec_ret_u64(packed, &rtl)));
                    }
                    // `[u32/i32; 4] -> [u16/i16; 4]` (native ARM64 `xtn.4h` or 7-op SWAR pack!)
                    if esz == 4 && rsz == 2 && n == 4 && vtl.size == 16 && rtl.size == 8 {
                        if self.cx.target.arch == concorde_load::Arch::Aarch64 {
                            let ap = self.v_place(vals[0].0, &vtl);
                            return Ok(Some(self.emit_neon_xtn(ap, 0x0E61_2800, &rtl))); // xtn.4h
                        }
                        let (lo, hi) = self.vec_load_2x64(vals[0].0, &vtl);
                        let packed = self.swar_pack_u32x4_to_u16x4(lo, hi);
                        return Ok(Some(self.vec_ret_u64(packed, &rtl)));
                    }
                    // 8B -> 16B widening `simd_cast` (`vmovl_u8`/`s8`/`u16`/`s16`/`u32`/`s32` in `uuid-simd`!):
                    if self.cx.target.arch == concorde_load::Arch::Aarch64
                        && vtl.size == 8
                        && rtl.size == 16
                        && rsz == esz * 2
                        && matches!(esz, 1 | 2 | 4)
                    {
                        let base = if signed { 0x0F00_A400 } else { 0x2F00_A400 };
                        let word = base | ((esz * 8) << 16); // sxtl/uxtl .{8h,4s,2d} v0, v0
                        let ap = self.v_place(vals[0].0, &vtl);
                        return Ok(Some(self.emit_neon_xtl(ap, word, &rtl)));
                    }
                }
            }
            "reduce_any" if !float && matches!(vtl.size, 8 | 16) => {
                let z = self.konst(TY_I64, 0);
                let w = if vtl.size == 8 {
                    self.vec_load_u64(vals[0].0, &vtl)
                } else {
                    let (lo, hi) = self.vec_load_2x64(vals[0].0, &vtl);
                    self.b.bin_new(OP_OR, TY_I64, lo, hi)
                };
                return Ok(Some(V::Sc(self.b.cmp_new(OP_ICMP_NE, TY_I64, w, z), TY_I8)));
            }
            "reduce_all" if !float && swar_masks(esz).is_some() && matches!(vtl.size, 8 | 16) => {
                let (hi_m, lo_m, _) = swar_masks(esz).unwrap();
                let (lo_k, hi_k) = (self.konst(TY_I64, lo_m), self.konst(TY_I64, hi_m));
                let nz_bits = |fx: &mut Self, x: Slot| -> Slot {
                    let xl = fx.b.bin_new(OP_AND, TY_I64, x, lo_k);
                    let s = fx.b.bin_new(OP_ADD, TY_I64, xl, lo_k);
                    let o = fx.b.bin_new(OP_OR, TY_I64, s, x);
                    fx.b.bin_new(OP_AND, TY_I64, o, hi_k)
                };
                let all_hi = if vtl.size == 8 {
                    let w = self.vec_load_u64(vals[0].0, &vtl);
                    nz_bits(self, w)
                } else {
                    let (lo, hi) = self.vec_load_2x64(vals[0].0, &vtl);
                    let a = nz_bits(self, lo);
                    let b = nz_bits(self, hi);
                    self.b.bin_new(OP_AND, TY_I64, a, b)
                };
                return Ok(Some(V::Sc(self.b.cmp_new(OP_ICMP_EQ, TY_I64, all_hi, hi_k), TY_I8)));
            }
            _ => {}
        }

        // Recover constant `simd_shuffle` index array BEFORE `v_place(vals[0/1])` can emit extra ops.
        let pre_shuffle_idxs = if op == "shuffle"
            && let Ok(itl) = self.tl(vals[2].1)
            && let Ok((_, rn)) = self.vec_shape(ret)
        {
            let _ = itl;
            match vals[2].0 {
                V::Mem(ip) => self.const_u32_array(ip, rn as usize),
                _ => None,
            }
        } else {
            None
        };

        // ---- General unrolled lane-by-lane fallback ----
        let a = self.v_place(vals[0].0, &vtl);
        let bin = |op: &str| -> Option<u8> {
            Some(match (op, float) {
                ("add", false) => OP_ADD,
                ("sub", false) => OP_SUB,
                ("mul", false) => OP_MUL,
                ("and", _) => OP_AND,
                ("or", _) => OP_OR,
                ("xor", _) => OP_XOR,
                ("add", true) => OP_FADD,
                ("sub", true) => OP_FSUB,
                ("mul", true) => OP_FMUL,
                ("div", true) => OP_FDIV,
                ("div", false) => {
                    if signed {
                        OP_SDIV
                    } else {
                        OP_UDIV
                    }
                }
                ("rem", false) => {
                    if signed {
                        OP_SREM
                    } else {
                        OP_UREM
                    }
                }
                ("shl", false) => OP_SHL,
                ("shr", false) => {
                    if signed {
                        OP_ASHR
                    } else {
                        OP_LSHR
                    }
                }
                _ => return None,
            })
        };
        if let Some(code) = bin(op) {
            let b = self.v_place(vals[1].0, &vtl);
            if self.cx.target.arch == concorde_load::Arch::Aarch64 && vtl.size == 16 && rtl.size == 16 {
                if float && matches!(esz, 4 | 8) {
                    let fsz = if esz == 8 { 1u32 << 22 } else { 0 };
                    let base = match op {
                        "add" => Some(0x4E21_D400), // fadd
                        "sub" => Some(0x4EA1_D400), // fsub
                        "mul" => Some(0x6E21_DC00), // fmul
                        "div" => Some(0x6E21_FC00), // fdiv
                        _ => None,
                    };
                    if let Some(base) = base {
                        return Ok(Some(self.emit_neon_bin16(a, b, base | fsz, &rtl)));
                    }
                } else if !float
                    && op == "mul"
                    && let Some(sz) = Self::neon_sz_bits(esz)
                {
                    return Ok(Some(self.emit_neon_bin16(a, b, 0x4E21_9C00 | sz, &rtl))); // mul
                }
            }
            if self.cx.target.arch == concorde_load::Arch::X86_64
                && !self.cx.ceval.mode
                && !float
                && op == "mul"
                && esz == 2
                && vtl.size == rtl.size
                && matches!(vtl.size, 16 | 32)
            {
                let out = self.obj(rtl.size, rtl.align);
                if let Some(v) = self.emit_x86_simd128_bin_ty(TY_I16, 0, a, b, out, &rtl) {
                    return Ok(Some(v));
                }
            }
            let out = self.obj(rtl.size, rtl.align);
            for i in 0..n {
                let (x, y) = (self.lane(a, i, esz, ety), self.lane(b, i, esz, ety));
                let d = self.tmp(ety);
                self.b.bin(code, ety, d, x, y);
                self.st(out.at(i as u32 * esz), ety, d);
            }
            return Ok(Some(self.load_v(out, &rtl)));
        }
        match op {
            // `simd_funnel_shl(a, b, s)`: the high half of `a:b` shifted left by `s % bits`; `_shr`: the low half
            // of `a:b` shifted right. A shift of zero is `a` (`b`): the other part is shifted in two steps.
            "funnel_shl" | "funnel_shr" if !float => {
                let (b, c) = (self.v_place(vals[1].0, &vtl), self.v_place(vals[2].0, &vtl));
                let bits = crate::expr_ops::bits(ety);
                let out = self.obj(rtl.size, rtl.align);
                for i in 0..n {
                    let (x, y, k) = (self.lane(a, i, esz, ety), self.lane(b, i, esz, ety), self.lane(c, i, esz, ety));
                    let m = self.konst(ety, bits as u64 - 1);
                    let s = self.b.bin_new(OP_AND, ety, k, m);
                    let rest = self.b.bin_new(OP_SUB, ety, m, s);
                    let one = self.konst(ety, 1);
                    let d = if op == "funnel_shl" {
                        let hi = self.b.bin_new(OP_SHL, ety, x, s);
                        let y1 = self.b.bin_new(OP_LSHR, ety, y, one);
                        let lo = self.b.bin_new(OP_LSHR, ety, y1, rest);
                        self.b.bin_new(OP_OR, ety, hi, lo)
                    } else {
                        let lo = self.b.bin_new(OP_LSHR, ety, y, s);
                        let x1 = self.b.bin_new(OP_SHL, ety, x, one);
                        let hi = self.b.bin_new(OP_SHL, ety, x1, rest);
                        self.b.bin_new(OP_OR, ety, hi, lo)
                    };
                    self.st(out.at(i as u32 * esz), ety, d);
                }
                return Ok(Some(self.load_v(out, &rtl)));
            }
            "imax" | "imin" if !float => {
                let b = self.v_place(vals[1].0, &vtl);
                if self.cx.target.arch == concorde_load::Arch::Aarch64
                    && vtl.size == 16
                    && rtl.size == 16
                    && let Some(sz) = Self::neon_sz_bits(esz)
                {
                    let base = match (op == "imax", signed) {
                        (true, true) => 0x4E21_6400,   // smax
                        (true, false) => 0x6E21_6400,  // umax
                        (false, true) => 0x4E21_6C00,  // smin
                        (false, false) => 0x6E21_6C00, // umin
                    };
                    return Ok(Some(self.emit_neon_bin16(a, b, base | sz, &rtl)));
                }
                let out = self.obj(rtl.size, rtl.align);
                if ety != TY_I128 {
                    let (cmp, swap) = match (op == "imax", signed) {
                        (true, true) => (OP_ICMP_SLT, true), // x > y <=> y < x
                        (true, false) => (OP_ICMP_ULT, true),
                        (false, true) => (OP_ICMP_SLT, false), // x < y
                        (false, false) => (OP_ICMP_ULT, false),
                    };
                    for i in 0..n {
                        let (x, y) = (self.lane(a, i, esz, ety), self.lane(b, i, esz, ety));
                        let cond = if swap { self.b.cmp_new(cmp, ety, y, x) } else { self.b.cmp_new(cmp, ety, x, y) };
                        let d = self.emit_select(ety, cond, x, y);
                        self.st(out.at(i as u32 * esz), ety, d);
                    }
                    return Ok(Some(self.load_v(out, &rtl)));
                }
                let (cmp, swap) = match (op == "imax", signed) {
                    (true, true) => (OP_JMP_SLT, true),
                    (true, false) => (OP_JMP_ULT, true),
                    (false, true) => (OP_JMP_SLT, false),
                    (false, false) => (OP_JMP_ULT, false),
                };
                for i in 0..n {
                    let (x, y) = (self.lane(a, i, esz, ety), self.lane(b, i, esz, ety));
                    let d = self.tmp(ety);
                    let (take_x, done) = (self.b.new_block(), self.b.new_block());
                    if swap {
                        self.b.jmp_cmp(cmp, ety, y, x, take_x);
                    } else {
                        self.b.jmp_cmp(cmp, ety, x, y, take_x);
                    }
                    self.b.copy(ety, d, y);
                    self.goto(done);
                    self.b.place(take_x);
                    self.b.copy(ety, d, x);
                    self.goto(done);
                    self.b.place(done);
                    self.st(out.at(i as u32 * esz), ety, d);
                }
                return Ok(Some(self.load_v(out, &rtl)));
            }
            "neg" => {
                if self.cx.target.arch == concorde_load::Arch::Aarch64 && vtl.size == 16 && rtl.size == 16 {
                    if float && matches!(esz, 4 | 8) {
                        let fsz = if esz == 8 { 1u32 << 22 } else { 0 };
                        return Ok(Some(self.emit_neon_un16(a, 0x6EA0_F800 | fsz, &rtl))); // fneg
                    }
                    if !float && let Some(sz) = Self::neon_sz_bits(esz) {
                        return Ok(Some(self.emit_neon_un16(a, 0x6E20_B800 | sz, &rtl))); // neg
                    }
                }
                let out = self.obj(rtl.size, rtl.align);
                for i in 0..n {
                    let x = self.lane(a, i, esz, ety);
                    let d = self.tmp(ety);
                    self.b.op(if float { OP_FNEG } else { OP_NEG }, ety, 0, d, x, 0);
                    self.st(out.at(i as u32 * esz), ety, d);
                }
                return Ok(Some(self.load_v(out, &rtl)));
            }
            "select" => {
                // `simd_select(mask, yes, no)`: lane by lane, a mask lane that is not zero takes `yes`.
                let (yt, _) = self.vec_shape(vals[1].1)?;
                let ytl = self.tl(yt)?;
                let (ysz, yty) = (ytl.size, ytl.sc.ok_or("simd lane of a non-scalar")?);
                let ttl = self.tl(vals[1].1)?;
                let (yes, no) = (self.v_place(vals[1].0, &ttl), self.v_place(vals[2].0, &ttl));
                if self.cx.target.arch == concorde_load::Arch::Aarch64
                    && vtl.size == 16
                    && ttl.size == 16
                    && rtl.size == 16
                    && esz == ysz
                {
                    return Ok(Some(self.emit_neon_tri16(a, yes, no, 0x6E62_1C20, &rtl))); // bsl.16b v0, v1, v2
                }
                let out = self.obj(rtl.size, rtl.align);
                if ety != TY_I128 && yty != TY_I128 {
                    let z = self.konst(ety, 0);
                    for i in 0..n {
                        let m = self.lane(a, i, esz, ety);
                        let cond = self.b.cmp_new(OP_ICMP_NE, ety, m, z);
                        let y = self.lane(yes, i, ysz, yty);
                        let x = self.lane(no, i, ysz, yty);
                        let d = self.emit_select(yty, cond, y, x);
                        self.st(out.at(i as u32 * ysz), yty, d);
                    }
                    return Ok(Some(self.load_v(out, &rtl)));
                }
                for i in 0..n {
                    let m = self.lane(a, i, esz, ety);
                    let pick = self.b.new_block();
                    let done = self.b.new_block();
                    let d = self.tmp(yty);
                    let z = self.konst(ety, 0);
                    self.b.jmp_cmp(OP_JMP_NE, ety, m, z, pick);
                    let x = self.lane(no, i, ysz, yty);
                    self.b.copy(yty, d, x);
                    self.goto(done);
                    self.b.place(pick);
                    let y = self.lane(yes, i, ysz, yty);
                    self.b.copy(yty, d, y);
                    self.goto(done);
                    self.b.place(done);
                    self.st(out.at(i as u32 * ysz), yty, d);
                }
                return Ok(Some(self.load_v(out, &rtl)));
            }
            "shuffle" => {
                // `simd_shuffle(x, y, idx)`: output lane `i` is lane `idx[i]` of `x ++ y`.
                let b = self.v_place(vals[1].0, &vtl);
                let itl = self.tl(vals[2].1)?;
                let ip = self.v_place(vals[2].0, &itl);
                let (_, rn) = self.vec_shape(ret)?;
                let out = self.obj(rtl.size, rtl.align);
                // Zero-escape constant-index fast path: avoids `both` stack copy + `OP_FRAMEADDR` escape!
                if let Some(idxs) = pre_shuffle_idxs.or_else(|| self.const_u32_array(ip, rn as usize))
                    && idxs.iter().all(|&ix| (ix as u64) < 2 * n)
                {
                    let n32 = n as u32;
                    // Native ARM64 16B NEON `uzp1`/`uzp2`/`zip1`/`zip2` fast paths (both int & float — `glam`,
                    // `base64-simd`, `uuid-simd`, `vsimd`!).
                    if self.cx.target.arch == concorde_load::Arch::Aarch64
                        && !self.cx.ceval.mode
                        && vtl.size == 16
                        && rtl.size == 16
                        && rn == n
                        && let Some(sz) = Self::neon_sz_bits_64(esz)
                    {
                        let half = (n as usize) / 2;
                        let is_uzp1 = idxs.iter().enumerate().all(|(i, &ix)| ix == (2 * i) as u32);
                        let is_uzp2 = !is_uzp1 && idxs.iter().enumerate().all(|(i, &ix)| ix == (2 * i + 1) as u32);
                        let is_zip1 = !is_uzp1
                            && !is_uzp2
                            && (0..half).all(|k| idxs[2 * k] == k as u32 && idxs[2 * k + 1] == n32 + k as u32);
                        let is_zip2 = !is_uzp1
                            && !is_uzp2
                            && !is_zip1
                            && (0..half).all(|k| {
                                idxs[2 * k] == (half + k) as u32 && idxs[2 * k + 1] == n32 + (half + k) as u32
                            });
                        let base = if is_uzp1 {
                            Some(0x4E01_1800) // uzp1
                        } else if is_uzp2 {
                            Some(0x4E01_5800) // uzp2
                        } else if is_zip1 {
                            Some(0x4E01_3800) // zip1
                        } else if is_zip2 {
                            Some(0x4E01_7800) // zip2
                        } else {
                            None
                        };
                        if let Some(base) = base {
                            return Ok(Some(self.emit_neon_bin16(a, b, base | sz, &rtl)));
                        }
                    }
                    // Native x86_64 16B/32B SSE2 `punpck{l,h}{bw,wd,dq,qdq}` (`blake3::sse41::transpose_msg_vecs`
                    // `_mm_unpack{lo,hi}_epi{8,16,32,64}`, `_mm_unpack{lo,hi}_{ps,pd}`, `_mm_move{lh,hl}_ps`!).
                    if self.cx.target.arch == concorde_load::Arch::X86_64
                        && !self.cx.ceval.mode
                        && vtl.size == rtl.size
                        && rn == n
                        && matches!(vtl.size, 16 | 32)
                        && matches!(esz, 1 | 2 | 4 | 8)
                    {
                        let per128 = (16 / esz) as usize;
                        let half = per128 / 2;
                        let n_chunks = (vtl.size / 16) as usize;
                        let is_zip1 = (0..n_chunks).all(|c| {
                            let base = c * per128;
                            (0..half).all(|k| {
                                idxs[base + 2 * k] == (base + k) as u32
                                    && idxs[base + 2 * k + 1] == n32 + (base + k) as u32
                            })
                        });
                        let is_zip2 = !is_zip1
                            && (0..n_chunks).all(|c| {
                                let base = c * per128;
                                (0..half).all(|k| {
                                    idxs[base + 2 * k] == (base + half + k) as u32
                                        && idxs[base + 2 * k + 1] == n32 + (base + half + k) as u32
                                })
                            });
                        if is_zip1 || is_zip2 {
                            let sub = match (esz, is_zip2) {
                                (4, false) => 0, // punpckldq  (ZipLo I32)
                                (4, true) => 1,  // punpckhdq  (ZipHi I32)
                                (1, false) => 2, // punpcklbw  (ZipLo I8)
                                (1, true) => 3,  // punpckhbw  (ZipHi I8)
                                (2, false) => 4, // punpcklwd  (ZipLo I16)
                                (2, true) => 5,  // punpckhwd  (ZipHi I16)
                                (8, false) => 6, // punpcklqdq (ZipLo I64)
                                _ => 7,          // punpckhqdq (ZipHi I64)
                            };
                            if let Some(v) = self.emit_x86_simd128_bin_ty(TY_I32, sub, a, b, out, &rtl) {
                                return Ok(Some(v));
                            }
                        }
                        // 16B `4x32-bit` half-swaps (`_mm_movelh_ps` `[0,1,4,5]` -> `punpcklqdq(a, b)`,
                        // `[2,3,6,7]` -> `punpckhqdq(a, b)`, `_mm_movehl_ps` `[6,7,2,3]` -> `punpckhqdq(b, a)`).
                        if vtl.size == 16 && esz == 4 {
                            let pair = match idxs.as_slice() {
                                [0, 1, 4, 5] => Some((6u16, a, b)),
                                [4, 5, 0, 1] => Some((6u16, b, a)),
                                [2, 3, 6, 7] => Some((7u16, a, b)),
                                [6, 7, 2, 3] => Some((7u16, b, a)),
                                _ => None,
                            };
                            if let Some((sub, lhs, rhs)) = pair
                                && let Some(v) = self.emit_x86_simd128_bin_ty(TY_I32, sub, lhs, rhs, out, &rtl)
                            {
                                return Ok(Some(v));
                            }
                        }
                    }
                    // Native ARM64 16B NEON + 64-bit SWAR byte-reverse fast paths (`vrev64`, `vrev32`, `vrev16`!):
                    if !float && esz == 1 && (rn == 8 || rn == 16) && idxs.iter().all(|&ix| ix < n32) {
                        let is_rev = |chunk: usize| -> bool {
                            idxs.chunks_exact(chunk).enumerate().all(|(c, ch)| {
                                ch.iter().enumerate().all(|(j, &ix)| ix == (c * chunk + chunk - 1 - j) as u32)
                            })
                        };
                        if self.cx.target.arch == concorde_load::Arch::Aarch64 && rn == 16 && vtl.size == 16 {
                            if is_rev(8) {
                                return Ok(Some(self.emit_neon_un16(a, 0x4E20_0800, &rtl))); // rev64.16b
                            }
                            if is_rev(4) {
                                return Ok(Some(self.emit_neon_un16(a, 0x6E20_0800, &rtl))); // rev32.16b
                            }
                            if is_rev(2) {
                                return Ok(Some(self.emit_neon_un16(a, 0x4E20_1800, &rtl))); // rev16.16b
                            }
                        }
                        if is_rev(8) {
                            for q in 0..(rn as u32 / 8) {
                                let w = self.ld(a.at(q * 8), TY_I64);
                                let r = self.tmp(TY_I64);
                                self.b.op(OP_BITOP, TY_I64, 2, r, w, 0);
                                self.st(out.at(q * 8), TY_I64, r);
                            }
                            return Ok(Some(self.load_v(out, &rtl)));
                        }
                        if is_rev(4) {
                            for q in 0..(rn as u32 / 4) {
                                let w = self.ld(a.at(q * 4), TY_I32);
                                let r = self.tmp(TY_I32);
                                self.b.op(OP_BITOP, TY_I32, 2, r, w, 0);
                                self.st(out.at(q * 4), TY_I32, r);
                            }
                            return Ok(Some(self.load_v(out, &rtl)));
                        }
                        if is_rev(2) {
                            for q in 0..(rn as u32 / 8) {
                                let w = self.ld(a.at(q * 8), TY_I64);
                                let r = self.swar_rev16_64(w);
                                self.st(out.at(q * 8), TY_I64, r);
                            }
                            return Ok(Some(self.load_v(out, &rtl)));
                        }
                    }
                    // General 16B constant shuffle on ARM64 (`glam` `f32x4` swizzles/splats, `vextq_u8` in `simdutf8`,
                    // arbitrary byte/lane shuffles): 1-input -> `tbl.16b`, 2-input -> `tbl2.16b` (0 scalar spills!).
                    if self.cx.target.arch == concorde_load::Arch::Aarch64
                        && vtl.size == 16
                        && rtl.size == 16
                        && rn == n
                        && matches!(esz, 1 | 2 | 4 | 8)
                    {
                        if idxs.iter().enumerate().all(|(i, &ix)| ix == i as u32) {
                            return Ok(Some(self.load_v(a, &rtl)));
                        }
                        if idxs.iter().enumerate().all(|(i, &ix)| ix == n32 + i as u32) {
                            return Ok(Some(self.load_v(b, &rtl)));
                        }
                        // Single-lane broadcast (`vdupq_laneq_f32::<k>` / `vdupq_laneq_u*` in `glam`!):
                        // emit 1-insn `dup.{16b,8h,4s,2d} v0, v0[lane]` instead of a 16B `tbl.16b` index constant!
                        let k0 = idxs[0];
                        if idxs.iter().all(|&ix| ix == k0) {
                            let (src_pl, lane) = if k0 < n32 { (a, k0) } else { (b, k0 - n32) };
                            let imm5 = ((2 * lane + 1) << esz.trailing_zeros()) & 0x1F;
                            return Ok(Some(self.emit_neon_un16(src_pl, 0x4E00_0400 | (imm5 << 16), &rtl)));
                        }
                        // Contiguous cross-vector byte-slice extract (`vextq_*`, `simdutf8`/`encoding_rs`/`uuid-simd`):
                        // emit 1-insn 0-constant `ext.16b v0, v0, v1, #byte_amt` instead of 16B `tbl2.16b`!
                        if k0 > 0 && k0 < n32 && idxs.iter().enumerate().all(|(i, &ix)| ix == k0 + i as u32) {
                            let byte_amt = (k0 * esz) & 15;
                            return Ok(Some(self.emit_neon_bin16(a, b, 0x6E01_0000 | (byte_amt << 11), &rtl)));
                        }
                        let mut tbl = [0u8; 16];
                        for (i, &ix) in idxs.iter().enumerate() {
                            let base_byte = (ix * esz) as u8;
                            for k in 0..(esz as usize) {
                                tbl[i * (esz as usize) + k] = base_byte + k as u8;
                            }
                        }
                        let lo = u64::from_le_bytes(tbl[0..8].try_into().unwrap());
                        let hi = u64::from_le_bytes(tbl[8..16].try_into().unwrap());
                        let idx_pl = self.obj(16, 16);
                        let clo = self.konst(TY_I64, lo);
                        let chi = self.konst(TY_I64, hi);
                        self.st(idx_pl, TY_I64, clo);
                        self.st(idx_pl.at(8), TY_I64, chi);
                        if idxs.iter().all(|&ix| ix < n32) {
                            return Ok(Some(self.emit_neon_bin16(a, idx_pl, 0x4E01_0000, &rtl))); // tbl.16b
                        }
                        if idxs.iter().all(|&ix| ix >= n32) {
                            for byte in &mut tbl {
                                *byte -= 16;
                            }
                            let blo = u64::from_le_bytes(tbl[0..8].try_into().unwrap());
                            let bhi = u64::from_le_bytes(tbl[8..16].try_into().unwrap());
                            let bidx_pl = self.obj(16, 16);
                            let cblo = self.konst(TY_I64, blo);
                            let cbhi = self.konst(TY_I64, bhi);
                            self.st(bidx_pl, TY_I64, cblo);
                            self.st(bidx_pl.at(8), TY_I64, cbhi);
                            return Ok(Some(self.emit_neon_bin16(b, bidx_pl, 0x4E01_0000, &rtl))); // tbl.16b
                        }
                        return Ok(Some(self.emit_neon_tri16(a, b, idx_pl, 0x4E02_2000, &rtl))); // tbl2.16b
                    }
                    // General constant-index zero-escape copy with contiguous 8B/4B/2B run coalescing for ints,
                    // and exact typed lane copy for floats (keeps `TY_F32`/`TY_F64` clean for SROA + SLP!).
                    let mut i = 0usize;
                    let rlen = idxs.len();
                    while i < rlen {
                        let ix = idxs[i];
                        let (src_pl, src_lane) = if ix < n32 { (a, ix) } else { (b, ix - n32) };
                        let dst_off = i as u32 * esz;
                        let src_off = src_lane * esz;
                        if !float {
                            // Find maximal contiguous lane run from the same input (`a` or `b`).
                            let mut run = 1usize;
                            while i + run < rlen {
                                let nx = idxs[i + run];
                                let same_src = (ix < n32) == (nx < n32);
                                if same_src && nx == ix + run as u32 {
                                    run += 1;
                                } else {
                                    break;
                                }
                            }
                            let bytes = run as u32 * esz;
                            if bytes >= 8 && dst_off % 8 == 0 && src_off % 8 == 0 {
                                let w = self.ld(src_pl.at(src_off), TY_I64);
                                self.st(out.at(dst_off), TY_I64, w);
                                i += (8 / esz) as usize;
                                continue;
                            }
                            if bytes >= 4 && dst_off % 4 == 0 && src_off % 4 == 0 {
                                let w = self.ld(src_pl.at(src_off), TY_I32);
                                self.st(out.at(dst_off), TY_I32, w);
                                i += (4 / esz) as usize;
                                continue;
                            }
                            if bytes >= 2 && dst_off % 2 == 0 && src_off % 2 == 0 {
                                let w = self.ld(src_pl.at(src_off), TY_I16);
                                self.st(out.at(dst_off), TY_I16, w);
                                i += (2 / esz) as usize;
                                continue;
                            }
                        }
                        let v = self.ld(src_pl.at(src_off), ety);
                        self.st(out.at(dst_off), ety, v);
                        i += 1;
                    }
                    return Ok(Some(self.load_v(out, &rtl)));
                }
                let both = self.obj(2 * vtl.size, vtl.align);
                self.copy(both, a, vtl.size);
                self.copy(both.at(n as u32 * esz), b, vtl.size);
                let base = self.addr(both);
                for i in 0..rn {
                    let ix = self.lane(ip, i, 4, TY_I32);
                    let ix = self.int_conv(ix, TY_I32, TY_I64, false);
                    let p = self.scaled_ptr(base, ix, esz);
                    let d = self.tmp(ety);
                    self.b.load(ety, d, p, 0);
                    self.st(out.at(i as u32 * esz), ety, d);
                }
                return Ok(Some(self.load_v(out, &rtl)));
            }
            "cast" | "as" => {
                let (rt, _) = self.vec_shape(ret)?;
                let rl = self.tl(rt)?;
                let (rsz, rty) = (rl.size, rl.sc.ok_or("simd lane of a non-scalar")?);
                if float || matches!(rty, TY_F32 | TY_F64) {
                    return self.simd_lanes(op, vals, ret);
                }
                let out = self.obj(rtl.size, rtl.align);
                for i in 0..n {
                    let x = self.lane(a, i, esz, ety);
                    let d = self.int_conv(x, ety, rty, signed);
                    self.st(out.at(i as u32 * rsz), rty, d);
                }
                return Ok(Some(self.load_v(out, &rtl)));
            }
            _ => {}
        }
        if let Some(red) = op.strip_prefix("reduce_") {
            // `simd_reduce_{add,mul}_ordered(x, acc)` starts from `acc`.
            let start = if red.ends_with("_ordered") && vals.len() > 1 { Some(self.sc(vals[1].0, ety)?) } else { None };
            let red = red.trim_end_matches("_ordered").trim_end_matches("_unordered");
            // Pure 64-bit register SWAR tree fold for bitwise `and`/`or`/`xor` reductions on 8B/16B int vectors.
            if !float
                && start.is_none()
                && matches!(red, "and" | "or" | "xor")
                && matches!(vtl.size, 8 | 16)
                && matches!(esz, 1 | 2 | 4 | 8)
            {
                let code = match red {
                    "and" => OP_AND,
                    "or" => OP_OR,
                    _ => OP_XOR,
                };
                let mut w = if vtl.size == 8 {
                    self.vec_load_u64(vals[0].0, &vtl)
                } else {
                    let (lo, hi) = self.vec_load_2x64(vals[0].0, &vtl);
                    self.b.bin_new(code, TY_I64, lo, hi)
                };
                let mut span = 32u32;
                let bits = esz * 8;
                while span >= bits {
                    let hi = self.tmp(TY_I64);
                    self.b.imm(OP_LSHRI, TY_I64, hi, w, span);
                    w = self.b.bin_new(code, TY_I64, w, hi);
                    span >>= 1;
                }
                let res = if esz == 8 { w } else { self.int_conv(w, TY_I64, ety, false) };
                return Ok(Some(V::Sc(res, ety)));
            }
            // Native ARM64 16B NEON horizontal min/max (`umaxv`/`smaxv`/`uminv`/`sminv` — `encoding_rs`/`simdutf8`
            // `vmaxvq_u8`, `vsimd`, `memchr`!) or branchless binary-tree `OP_SELECT` fallback.
            if !float && start.is_none() && matches!(red, "max" | "min") && ety != TY_I128 {
                if self.cx.target.arch == concorde_load::Arch::Aarch64
                    && vtl.size == 16
                    && let Some(sz) = Self::neon_sz_bits(esz)
                {
                    let base = match (red == "max", signed) {
                        (true, false) => 0x6E30_A800,  // umaxv
                        (true, true) => 0x4E30_A800,   // smaxv
                        (false, false) => 0x6E31_A800, // uminv
                        (false, true) => 0x4E31_A800,  // sminv
                    };
                    return Ok(Some(self.emit_neon_reduce16(a, base | sz, ety)));
                }
                let cmp = if signed { OP_ICMP_SLT } else { OP_ICMP_ULT };
                let is_max = red == "max";
                let mut cur: Vec<Slot> = (0..n).map(|i| self.lane(a, i, esz, ety)).collect();
                while cur.len() > 1 {
                    let mut next = Vec::with_capacity(cur.len().div_ceil(2));
                    let mut j = 0;
                    while j + 1 < cur.len() {
                        let (x, y) = (cur[j], cur[j + 1]);
                        let cond = if is_max {
                            self.b.cmp_new(cmp, ety, y, x) // y < x  =>  pick x
                        } else {
                            self.b.cmp_new(cmp, ety, x, y) // x < y  =>  pick x
                        };
                        next.push(self.emit_select(ety, cond, x, y));
                        j += 2;
                    }
                    if j < cur.len() {
                        next.push(cur[j]);
                    }
                    cur = next;
                }
                return Ok(Some(V::Sc(cur[0], ety)));
            }
            let acc = self.tmp(ety);
            let first = self.lane(a, 0, esz, ety);
            self.b.copy(ety, acc, start.unwrap_or(first));
            for i in if start.is_some() { 0 } else { 1 }..n {
                let x = self.lane(a, i, esz, ety);
                match red {
                    "add" | "mul" | "and" | "or" | "xor" | "all" | "any" => {
                        let code = match red {
                            "add" => {
                                if float {
                                    OP_FADD
                                } else {
                                    OP_ADD
                                }
                            }
                            "mul" => {
                                if float {
                                    OP_FMUL
                                } else {
                                    OP_MUL
                                }
                            }
                            "and" | "all" => OP_AND,
                            "or" | "any" => OP_OR,
                            _ => OP_XOR,
                        };
                        self.b.bin(code, ety, acc, acc, x);
                    }
                    "max" | "min" if float => {
                        let r = self.lane_fmax(red == "max", ety, acc, x);
                        self.b.copy(ety, acc, r);
                    }
                    "max" | "min" => {
                        let keep = self.b.new_block();
                        let code = if signed { OP_JMP_SLE } else { OP_JMP_ULE };
                        let (l, r) = if red == "max" { (x, acc) } else { (acc, x) };
                        self.b.jmp_cmp(code, ety, l, r, keep);
                        self.b.copy(ety, acc, x);
                        self.enter(keep);
                    }
                    _ => return Err(format!("simd reduction `{red}` is not supported yet")),
                }
            }
            if matches!(red, "all" | "any") {
                let z = self.konst(ety, 0);
                return Ok(Some(V::Sc(self.b.cmp_new(OP_ICMP_NE, ety, acc, z), TY_I8)));
            }
            return Ok(Some(V::Sc(acc, ety)));
        }
        // Native ARM64 128-bit NEON saturating add/sub (`vqaddq_*`/`vqsubq_*` lower via `simd_saturating_{add,sub}`
        // in Rust 1.99 — hot path of `vsimd::alsw` in `base64-simd` and `uuid-simd`!).
        if self.cx.target.arch == concorde_load::Arch::Aarch64
            && !self.cx.ceval.mode
            && !float
            && vtl.size == 16
            && rtl.size == 16
            && matches!(op, "saturating_add" | "saturating_sub")
            && self.vec_shape(ret).is_ok_and(|(rt, rn)| rt == et && rn == n)
            && let Some(sz) = Self::neon_sz_bits_64(esz)
        {
            let b = self.v_place(vals[1].0, &vtl);
            let base = match (op == "saturating_sub", signed) {
                (false, true) => 0x4E21_0C00,  // sqadd.{16b,8h,4s,2d}
                (false, false) => 0x6E21_0C00, // uqadd.{16b,8h,4s,2d}
                (true, true) => 0x4E21_2C00,   // sqsub.{16b,8h,4s,2d}
                (true, false) => 0x6E21_2C00,  // uqsub.{16b,8h,4s,2d}
            };
            return Ok(Some(self.emit_neon_bin16(a, b, base | sz, &rtl)));
        }
        // Native x86_64 128/256-bit SSE2 saturating byte ops (`_mm{,256}_subs_epu8`, `_mm{,256}_adds_epu8`,
        // `_mm{,256}_subs_epi8` lower via `simd_saturating_{add,sub}` in Rust 1.99!).
        if self.cx.target.arch == concorde_load::Arch::X86_64
            && !self.cx.ceval.mode
            && !float
            && esz == 1
            && vtl.size == rtl.size
            && rtl.size.is_multiple_of(16)
            && matches!(op, "saturating_add" | "saturating_sub")
            && self.vec_shape(ret).is_ok_and(|(rt, rn)| rt == et && rn == n)
        {
            let b = self.v_place(vals[1].0, &vtl);
            let out = self.obj(rtl.size, rtl.align);
            let emitted = match (op == "saturating_sub", signed) {
                (true, false) => self.emit_x86_simd128_bin(1, a, b, out, &rtl), // psubusb -> VecBinOp::SubSatU
                (false, false) => self.emit_x86_simd128_bin(6, a, b, out, &rtl), // paddusb -> VecBinOp::AddSatU
                (true, true) => self.emit_x86_simd128_bin(7, a, b, out, &rtl),  // psubsb  -> VecBinOp::SubSatS
                (false, true) => self.emit_x86_simd128_bin_ty(TY_I8, 0, a, b, out, &rtl), // paddsb -> AddSatS
            };
            if let Some(v) = emitted {
                return Ok(Some(v));
            }
        }
        if let Some(v) = self.simd_lanes(op, vals, ret)? {
            return Ok(Some(v));
        }
        Err(format!("simd intrinsic `simd_{op}` is not supported yet"))
    }
}

#[cfg(test)]
mod tests {
    use super::swar_masks;

    fn ref_expand_msb(m: u64, shift: u32) -> u64 {
        m | m.wrapping_sub(m >> shift)
    }

    fn ref_swar_add(a: u64, b: u64, esz: u32) -> u64 {
        let (hi, lo, _) = swar_masks(esz).unwrap();
        ((a & lo).wrapping_add(b & lo)) ^ ((a ^ b) & hi)
    }

    fn ref_swar_sub(a: u64, b: u64, esz: u32) -> u64 {
        let (hi, lo, _) = swar_masks(esz).unwrap();
        ((a | hi).wrapping_sub(b & lo)) ^ ((a ^ !b) & hi)
    }

    fn ref_swar_neg(a: u64, esz: u32) -> u64 {
        let (hi, lo, _) = swar_masks(esz).unwrap();
        (hi.wrapping_sub(a & lo)) ^ ((!a) & hi)
    }

    fn ref_swar_cmp(cmp: &str, signed: bool, a: u64, b: u64, esz: u32) -> u64 {
        let (hi, lo, shift) = swar_masks(esz).unwrap();
        match cmp {
            "eq" | "ne" => {
                let d = a ^ b;
                let nz = ((d & lo).wrapping_add(lo)) | d;
                let m = if cmp == "eq" { (!nz) & hi } else { nz & hi };
                ref_expand_msb(m, shift)
            }
            _ => {
                let (x, y, inv) = match cmp {
                    "lt" => (a, b, false),
                    "gt" => (b, a, false),
                    "ge" => (a, b, true),
                    _ => (b, a, true),
                };
                let diff = (x | hi).wrapping_sub(y & lo);
                let nt2 = !((x ^ y) | diff);
                let t1 = if signed { x & !y } else { y & !x };
                let res = ref_expand_msb((t1 | nt2) & hi, shift);
                if inv { !res } else { res }
            }
        }
    }

    fn ref_pack_u16x8_to_u8x8(lo: u64, hi: u64) -> u64 {
        let pack4 = |x: u64| -> u64 {
            let p0 = x & 0x00FF_00FF_00FF_00FF;
            let p1 = (p0 | (p0 >> 8)) & 0x0000_FFFF_0000_FFFF;
            (p1 | (p1 >> 16)) & 0x0000_0000_FFFF_FFFF
        };
        pack4(lo) | (pack4(hi) << 32)
    }

    fn ref_bitmask_u8x8(x: u64) -> u8 {
        (((x & 0x8080_8080_8080_8080).wrapping_mul(0x0002_0408_1020_4081)) >> 56) as u8
    }

    fn ref_bitmask_u16x4(x: u64) -> u8 {
        (((x & 0x8000_8000_8000_8000).wrapping_mul(0x0000_2000_4000_8001)) >> 60) as u8
    }

    #[test]
    fn swar_u8x8_exhaustive_all_65536_byte_pairs_exact() {
        // Exhaustively verify splat, neg, add, sub, and all 6 signed + 6 unsigned comparisons across ALL 65,536 byte
        // pairs placed simultaneously in lane 0 (lowest), lane 3 (middle), and lane 7 (highest / bit-63 carry edge)!
        for b in 0..=255u8 {
            let splat = (b as u64).wrapping_mul(0x0101_0101_0101_0101);
            assert_eq!(splat.to_le_bytes(), [b; 8]);
            let neg_got = ref_swar_neg(splat, 1).to_le_bytes();
            assert_eq!(neg_got, [b.wrapping_neg(); 8]);
        }

        for a_byte in 0..=255u8 {
            for b_byte in 0..=255u8 {
                // Place (a, b) in lane 0, (a^0x55, b^0xAA) in lane 3, and (a, b) in lane 7 (testing bit 63!).
                let mut ab = [0u8; 8];
                let mut bb = [0u8; 8];
                ab[0] = a_byte;
                bb[0] = b_byte;
                ab[1] = 0xFF;
                bb[1] = 0xFF;
                ab[2] = 0x00;
                bb[2] = 0x80;
                ab[3] = a_byte ^ 0x55;
                bb[3] = b_byte ^ 0xAA;
                ab[4] = 0x7F;
                bb[4] = 0x80;
                ab[5] = 0x80;
                bb[5] = 0x7F;
                ab[6] = 0x01;
                bb[6] = 0xFE;
                ab[7] = a_byte;
                bb[7] = b_byte;
                let a = u64::from_le_bytes(ab);
                let b = u64::from_le_bytes(bb);

                let add_got = ref_swar_add(a, b, 1).to_le_bytes();
                let sub_got = ref_swar_sub(a, b, 1).to_le_bytes();
                for i in 0..8 {
                    assert_eq!(add_got[i], ab[i].wrapping_add(bb[i]));
                    assert_eq!(sub_got[i], ab[i].wrapping_sub(bb[i]));
                }

                for cmp in ["eq", "ne", "lt", "le", "gt", "ge"] {
                    let u_got = ref_swar_cmp(cmp, false, a, b, 1).to_le_bytes();
                    let s_got = ref_swar_cmp(cmp, true, a, b, 1).to_le_bytes();
                    for i in 0..8 {
                        let u_want = match cmp {
                            "eq" => ab[i] == bb[i],
                            "ne" => ab[i] != bb[i],
                            "lt" => ab[i] < bb[i],
                            "le" => ab[i] <= bb[i],
                            "gt" => ab[i] > bb[i],
                            _ => ab[i] >= bb[i],
                        };
                        let s_want = match cmp {
                            "eq" => (ab[i] as i8) == (bb[i] as i8),
                            "ne" => (ab[i] as i8) != (bb[i] as i8),
                            "lt" => (ab[i] as i8) < (bb[i] as i8),
                            "le" => (ab[i] as i8) <= (bb[i] as i8),
                            "gt" => (ab[i] as i8) > (bb[i] as i8),
                            _ => (ab[i] as i8) >= (bb[i] as i8),
                        };
                        assert_eq!(u_got[i], if u_want { 0xFF } else { 0x00 }, "u8 {cmp} lane {i}");
                        assert_eq!(s_got[i], if s_want { 0xFF } else { 0x00 }, "i8 {cmp} lane {i}");
                    }
                }
            }
        }
    }

    #[test]
    fn swar_u16x4_u32x2_bitmask_and_vshrn_pack_exact() {
        // Exhaustive all 256 combinations of 8-lane byte MSBs (with noisy lower 7 bits)!
        for mask in 0..=255u8 {
            let mut bytes = [0u8; 8];
            for i in 0..8 {
                bytes[i] = (((mask >> i) & 1) << 7) | ((i as u8 * 19 + 7) & 0x7F);
            }
            assert_eq!(ref_bitmask_u8x8(u64::from_le_bytes(bytes)), mask);
        }
        // Exhaustive all 16 combinations of 4-lane u16 MSBs!
        for mask in 0..=15u8 {
            let mut w = 0u64;
            for i in 0..4 {
                let lane: u16 = ((((mask >> i) & 1) as u16) << 15) | ((i as u16 * 1234 + 55) & 0x7FFF);
                w |= (lane as u64) << (i * 16);
            }
            assert_eq!(ref_bitmask_u16x4(w), mask);
        }
        // `vshrn_n_u16::<4>` narrowing pack exactness across arbitrary 16-bit lane patterns.
        let lanes: [u16; 8] = [0x1234, 0xABCD, 0x0000, 0xFFFF, 0x80F0, 0x7F0F, 0xDEAD, 0xBEEF];
        let mut shifted = [0u16; 8];
        let mut want = [0u8; 8];
        for i in 0..8 {
            shifted[i] = lanes[i] >> 4;
            want[i] = shifted[i] as u8;
        }
        let lo = (shifted[0] as u64)
            | ((shifted[1] as u64) << 16)
            | ((shifted[2] as u64) << 32)
            | ((shifted[3] as u64) << 48);
        let hi = (shifted[4] as u64)
            | ((shifted[5] as u64) << 16)
            | ((shifted[6] as u64) << 32)
            | ((shifted[7] as u64) << 48);
        assert_eq!(ref_pack_u16x8_to_u8x8(lo, hi).to_le_bytes(), want);

        // u16x4 and u32x2 signed/unsigned boundary comparisons & arithmetic.
        let a16 = 0x8000_7FFF_FFFF_0000u64;
        let b16 = 0x7FFF_8000_0000_FFFFu64;
        assert_eq!(ref_swar_cmp("lt", true, a16, b16, 2), 0xFFFF_0000_FFFF_0000);
        assert_eq!(ref_swar_cmp("lt", false, a16, b16, 2), 0x0000_FFFF_0000_FFFF);
        let a32 = 0x8000_0000_7FFF_FFFFu64;
        let b32 = 0x7FFF_FFFF_8000_0000u64;
        assert_eq!(ref_swar_cmp("lt", true, a32, b32, 4), 0xFFFF_FFFF_0000_0000);
        assert_eq!(ref_swar_cmp("lt", false, a32, b32, 4), 0x0000_0000_FFFF_FFFF);
    }

    #[test]
    fn wave122_swar_const_shifts_and_rev16_exact() {
        let ref_shift = |w: u64, esz: u32, sh: u32, is_shl: bool, signed: bool| -> u64 {
            let bits = esz * 8;
            let sh = sh & (bits - 1);
            if sh == 0 {
                return w;
            }
            let lane_mask =
                if is_shl { (((1u64 << bits) - 1) << sh) & ((1u64 << bits) - 1) } else { ((1u64 << bits) - 1) >> sh };
            let mut mask = 0u64;
            for i in 0..(8 / esz) {
                mask |= lane_mask << (i * bits);
            }
            let masked = (if is_shl { w << sh } else { w >> sh }) & mask;
            if is_shl || !signed {
                return masked;
            }
            let (hi_m, _, _) = swar_masks(esz).unwrap();
            let sb = w & hi_m;
            let fill = if sh == 1 { sb } else { sb | sb.wrapping_sub(sb >> (sh - 1)) };
            masked | fill
        };
        let words = [
            0x0000_0000_0000_0000u64,
            0xFFFF_FFFF_FFFF_FFFF,
            0x807F_01FE_DEAD_BEEF,
            0x0123_4567_89AB_CDEF,
            0x8000_7FFF_FFFF_0001,
        ];
        for &w in &words {
            // u8 / i8
            for sh in 0..8u32 {
                let b = w.to_le_bytes();
                assert_eq!(ref_shift(w, 1, sh, true, false).to_le_bytes(), b.map(|x| x.wrapping_shl(sh)));
                assert_eq!(ref_shift(w, 1, sh, false, false).to_le_bytes(), b.map(|x| x.wrapping_shr(sh)));
                assert_eq!(
                    ref_shift(w, 1, sh, false, true).to_le_bytes(),
                    b.map(|x| ((x as i8).wrapping_shr(sh)) as u8)
                );
            }
            // u16 / i16
            for sh in 0..16u32 {
                let mut want_shl = 0u64;
                let mut want_lshr = 0u64;
                let mut want_ashr = 0u64;
                for i in 0..4 {
                    let x = ((w >> (i * 16)) & 0xFFFF) as u16;
                    want_shl |= (x.wrapping_shl(sh) as u64) << (i * 16);
                    want_lshr |= (x.wrapping_shr(sh) as u64) << (i * 16);
                    want_ashr |= (((x as i16).wrapping_shr(sh) as u16) as u64) << (i * 16);
                }
                assert_eq!(ref_shift(w, 2, sh, true, false), want_shl, "u16 shl {sh}");
                assert_eq!(ref_shift(w, 2, sh, false, false), want_lshr, "u16 lshr {sh}");
                assert_eq!(ref_shift(w, 2, sh, false, true), want_ashr, "i16 ashr {sh}");
            }
            // u32 / i32
            for sh in 0..32u32 {
                let mut want_shl = 0u64;
                let mut want_lshr = 0u64;
                let mut want_ashr = 0u64;
                for i in 0..2 {
                    let x = ((w >> (i * 32)) & 0xFFFF_FFFF) as u32;
                    want_shl |= (x.wrapping_shl(sh) as u64) << (i * 32);
                    want_lshr |= (x.wrapping_shr(sh) as u64) << (i * 32);
                    want_ashr |= (((x as i32).wrapping_shr(sh) as u32) as u64) << (i * 32);
                }
                assert_eq!(ref_shift(w, 4, sh, true, false), want_shl, "u32 shl {sh}");
                assert_eq!(ref_shift(w, 4, sh, false, false), want_lshr, "u32 lshr {sh}");
                assert_eq!(ref_shift(w, 4, sh, false, true), want_ashr, "i32 ashr {sh}");
            }
            // rev16
            let m = 0x00FF_00FF_00FF_00FFu64;
            let got_rev16 = (((w & m) << 8) | ((w >> 8) & m)).to_le_bytes();
            let b = w.to_le_bytes();
            assert_eq!(got_rev16, [b[1], b[0], b[3], b[2], b[5], b[4], b[7], b[6]]);
        }
    }
}
