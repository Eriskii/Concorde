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
use concorde_codegen::opcodes::{OP_PARAM, TY_I64, TY_PTR};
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

/// Whether word 0 of `tl` is guaranteed non-zero (e.g. thin/fat `&T`, `&mut T`, `Box<T>`, `NonNull<T>`).
#[inline]
pub(crate) fn word0_nonzero(tl: &TL) -> bool {
    nonzero_words(tl)[0]
}

/// Whether every value of `tl` is a 1-byte initialized scalar in `{0, 1}` (e.g. `bool`, `Option<()>`, `Result<(), ()>`,
/// `ControlFlow<(), ()>`, `Mutability`, `Safety`, `#[repr(transparent)] struct Flag(bool)`), allowing `FN_HINT_RET_BOOL`.
#[inline]
pub(crate) fn is_bool01_scalar(tl: &TL) -> bool {
    tl.size == 1
        && matches!(
            tl.l.backend_repr,
            BackendRepr::Scalar(Scalar::Initialized { value, valid_range: r })
                if value.size() == 1 && r.start == 0 && r.end == 1
        )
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

    /// Records Rust pointer-parameter `noalias` / `readonly` and sparse per-field `word_freeze` bitmasks on
    /// `ModuleBuf` for the `OP_PARAM` receiving pointer slot `d` (ops from `from` on) under `-O1+`.
    pub fn note_param_alias(&mut self, from: usize, d: Slot, noalias: bool, readonly: bool, word_freeze: u64) {
        if !self.nonnull || (!noalias && !readonly && word_freeze == 0) {
            return;
        }
        let end = self.b.m.n_ops;
        let gpr = self.b.m.ops()[from..end]
            .iter()
            .find(|op| op.d == d && op.code == OP_PARAM && matches!(op.ty, TY_PTR | TY_I64))
            .map(|op| (op.flags & 7) as u32);
        if let Some(r) = gpr {
            let fid = self.b.id.0;
            if noalias || readonly {
                let bit = 1u16 << r;
                self.b.m.set_param_attrs(fid, if noalias { bit } else { 0 }, if readonly { bit } else { 0 });
            }
            if word_freeze != 0 && !readonly {
                self.b.m.add_param_word_freeze(fid, r as u8, word_freeze);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::is_bool01_scalar;
    use crate::ty::TL;
    use concorde_layout::abi::{Integer, Primitive, Scalar, WrappingRange};
    use concorde_layout::data::Layout;

    fn tl_of(l: Layout, size: u32) -> TL {
        TL { ty: 0, l: std::sync::Arc::new(l), size, align: 1, sc: None }
    }

    #[test]
    fn is_bool01_scalar_accepts_only_1b_0_to_1_initialized_scalars() {
        let s01 = Scalar::Initialized {
            value: Primitive::Int(Integer::I8, false),
            valid_range: WrappingRange { start: 0, end: 1 },
        };
        let s02 = Scalar::Initialized {
            value: Primitive::Int(Integer::I8, false),
            valid_range: WrappingRange { start: 0, end: 2 },
        };
        let s_u8 = Scalar::Initialized {
            value: Primitive::Int(Integer::I8, false),
            valid_range: WrappingRange { start: 0, end: 255 },
        };
        let s_union = Scalar::Union { value: Primitive::Int(Integer::I8, false) };
        let s_i16 = Scalar::Initialized {
            value: Primitive::Int(Integer::I16, false),
            valid_range: WrappingRange { start: 0, end: 1 },
        };

        assert!(is_bool01_scalar(&tl_of(Layout::scalar(s01), 1)));
        assert!(!is_bool01_scalar(&tl_of(Layout::scalar(s01), 2)));
        assert!(!is_bool01_scalar(&tl_of(Layout::scalar(s02), 1)));
        assert!(!is_bool01_scalar(&tl_of(Layout::scalar(s_u8), 1)));
        assert!(!is_bool01_scalar(&tl_of(Layout::scalar(s_union), 1)));
        assert!(!is_bool01_scalar(&tl_of(Layout::scalar(s_i16), 2)));
    }
}
