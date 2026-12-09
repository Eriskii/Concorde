//! Builder helpers for atomics (see `IR.md`, "Atomics").

use crate::builder::FuncBuilder;
use crate::ir::Slot;
use crate::opcodes::*;

/// Where an argument of the internal convention travels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Place {
    /// Register `x<k>` (I128: `x<k>`, `x<k+1>`).
    Reg(u8),
    /// Byte offset in the stack-argument area: `[sp, #off]` at the call, `[x29, #16 + off]` in the callee.
    Stack(u32),
}

/// Assignment rule of the internal convention: arguments take 1 word (2 for I128) in order; the first 8 words travel in
/// `x0..x7`; an argument that does not fit in the registers left (and every later one) goes to the stack, 8 bytes per
/// word, I128 included (an I128 never straddles: `x7` stays unused). Returns the places and the stack bytes needed.
pub fn arg_places(tys: &[u8]) -> (Vec<Place>, u32) {
    let (mut k, mut off) = (0u32, 0u32);
    let mut v = Vec::new();
    for &ty in tys {
        let w = if ty == TY_I128 { 2 } else { 1 };
        if k + w <= 8 {
            v.push(Place::Reg(k as u8));
            k += w;
        } else {
            k = 8;
            v.push(Place::Stack(off));
            off += 8 * w;
        }
    }
    (v, off)
}

fn tysize(ty: u8) -> u32 {
    1 << TY_LOG2[ty as usize]
}

impl FuncBuilder<'_> {
    /// `*ptr` loaded atomically; `ord` is `ORD_RELAXED`, `ORD_ACQUIRE` or `ORD_ACQREL` (seq_cst).
    pub fn atomic_load(&mut self, ty: u8, ord: u8, ptr: Slot) -> Slot {
        let d = self.slot(ty);
        self.op(OP_ATOMIC_LOAD, ty, ord as u16, d, ptr, 0);
        d
    }

    /// `*ptr = val` atomically; `ord` is `ORD_RELAXED`, `ORD_RELEASE` or `ORD_ACQREL` (seq_cst).
    pub fn atomic_store(&mut self, ty: u8, ord: u8, ptr: Slot, val: Slot) {
        self.op(OP_ATOMIC_STORE, ty, ord as u16, ptr, val, 0);
    }

    /// Read-modify-write (`OP_ATOMIC_XCHG` or one of `OP_FETCH_*`); returns the slot with the old value.
    pub fn atomic_rmw(&mut self, code: u8, ty: u8, ord: u8, ptr: Slot, val: Slot) -> Slot {
        let d = self.slot(ty);
        self.op(code, ty, ord as u16, d, ptr, val);
        d
    }

    /// Compare-exchange: returns `(old value slot, success flag slot)`. `expected` and `desired` are copied into an
    /// adjacent pair (the op's operand format). For ordering, pass the success ordering with acquire added if the
    /// failure ordering is acquire/seq_cst.
    pub fn atomic_cas(&mut self, ty: u8, ord: u8, ptr: Slot, expected: Slot, desired: Slot) -> (Slot, Slot) {
        let size = tysize(ty);
        let pair = self.slot_bytes(2 * size, size);
        self.copy(ty, pair, expected);
        self.copy(ty, pair + size, desired);
        let res = self.pair_slot(ty);
        self.op(OP_ATOMIC_CAS, ty, ord as u16, res, ptr, pair);
        (res, res + size)
    }

    /// Address of thread-local `tlv` (from `ModuleBuf::add_tlv`) for the calling thread, via the descriptor thunk.
    pub fn tls_addr(&mut self, tlv: u32) -> Slot {
        let d = self.slot(TY_PTR);
        self.op(OP_TLSADDR, TY_PTR, 0, d, tlv, 0);
        d
    }

    /// `fence(ord)`: relaxed emits nothing, acquire `dmb ishld`, release/acqrel `dmb ish`.
    pub fn fence(&mut self, ord: u8) {
        self.op(OP_FENCE, TY_I8, ord as u16, 0, 0, 0);
    }
}
