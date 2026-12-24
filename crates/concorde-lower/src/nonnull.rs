//! Which words are never 0 because of their Rust type: references, `Box`, `NonNull`, `NonZero<u64>`, and a word of a
//! struct or an enum that is one of these for every value. With optimization on, lowering marks them where they come in:
//! parameters, results of calls, and loads through a pointer (`FLAG_NONNULL`; rustc's `nonnull` attributes and
//! `!nonnull` / `!range` metadata, from the same layouts). A read of such a place that finds 0 is undefined behavior,
//! so a mark holds wherever the op it is on has run. Nothing is marked on the frame's own slots (a slot may be read
//! where the program has no value yet, `Fx::undef`; the same goes for the state of a coroutine, whose locals are objects,
//! `Base::Obj`, though they lie behind a pointer in the end), nor in the C ABI's code.
//!
//! What stays inside of an object does not get to null either: with optimization on, the additions that make the address
//! of a field or of an element have type `TY_PTR` (`Fx::step_ty`), `wrapping_add` and other arithmetic has `TY_I64`.

use concorde_codegen::ir::Slot;
use concorde_codegen::opcodes::{TY_I64, TY_PTR};
use concorde_layout::abi::Scalar;
use concorde_layout::data::BackendRepr;

use crate::abi::Abi;
use crate::fx::{Base, Fx, Pl};
use crate::ty::TL;

/// Whether every value of `s` is 8 bytes that are not 0. (Anything goes in a union.)
fn nonzero(s: Scalar) -> bool {
    match s {
        Scalar::Initialized { value, valid_range: r } => value.size() == 8 && r.start != 0 && r.start <= r.end,
        Scalar::Union { .. } => false,
    }
}

/// Whether the first and the second word of a value are never 0.
fn nonzero_words(tl: &TL) -> [bool; 2] {
    match tl.l.backend_repr {
        BackendRepr::Scalar(s) => [nonzero(s), false],
        BackendRepr::ScalarPair { a, b, b_offset } => [nonzero(a), b_offset == 8 && nonzero(b)],
        _ => [false; 2],
    }
}

impl Fx<'_, '_, '_> {
    /// The type of an `OP_ADD` or `OP_ADDI` from a pointer to another place in the same object, or to its end.
    pub fn step_ty(&mut self) -> u8 {
        if !self.nonnull {
            return TY_I64;
        }
        self.b.m.has_nonnull = true;
        TY_PTR
    }

    /// Marks the words of a value with layout `tl` that ops from `from` on read into slot `d` and the one behind it.
    pub fn note_words(&mut self, from: usize, d: Slot, tl: &TL) {
        if self.nonnull {
            for (k, _) in nonzero_words(tl).into_iter().enumerate().filter(|w| w.1) {
                self.b.m.mark_nonnull(from, d + 8 * k as u32);
            }
        }
    }

    /// The same for a value read from place `p`: only if that is behind a pointer.
    pub fn note_loaded(&mut self, from: usize, p: Pl, d: Slot, tl: &TL) {
        if self.nonnull && matches!(p.b, Base::Ptr(_)) {
            self.note_words(from, d, tl);
        }
    }

    /// Marks the two words of a fat pointer loaded into distinct slots `(d, m)` from `p` (handles large `p.off >= 4096*8`
    /// where `load_fat` allocates an address temp between `d` and `m`, `L6`).
    pub fn note_loaded_pair(&mut self, from: usize, p: Pl, d: Slot, m: Slot, tl: &TL) {
        if self.nonnull && matches!(p.b, Base::Ptr(_)) {
            let [w0, w1] = nonzero_words(tl);
            if w0 {
                self.b.m.mark_nonnull(from, d);
            }
            if w1 {
                self.b.m.mark_nonnull(from, m);
            }
        }
    }

    /// Marks what a parameter of layout `tl`, received in slot `d` by ops from `from` on, says about itself. A pointer to
    /// a value passed in memory is never null.
    pub fn note_param(&mut self, from: usize, d: Slot, abi: Abi, tl: &TL) {
        match abi {
            Abi::Zst => {}
            Abi::W8 | Abi::W16 => self.note_words(from, d, tl),
            Abi::Ind => self.note_ptr(from, d),
        }
    }

    /// Marks the pointer that ops from `from` on put into slot `d`.
    pub fn note_ptr(&mut self, from: usize, d: Slot) {
        if self.nonnull {
            self.b.m.mark_nonnull(from, d);
        }
    }
}
