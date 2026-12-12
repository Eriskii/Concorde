//! Fields of std types that the header lowering cannot express yet, as pattern types over a generic base:
//! `NonNull`'s `pattern_type!(*const T is !null)`, `NonZero<T>`'s `T::NonZeroInner` and the macro-made niche types of
//! `core::num::niche_types` (`UsizeNoHighBit`, `Nanoseconds`, ...), which are items of macro expansions and so
//! absent from the header arena. Keyed by the ADT's def path and field position; with concorde-expand's output in
//! the arena these entries become unnecessary (the oracle comparison shows which ones still matter).

use crate::header_adt::{AdtInfo, Field};
use concorde_ty::consts::tk;
use concorde_ty::solve_cpu::Tcx;
use std::collections::HashMap;

pub fn apply(adts: &mut HashMap<u32, AdtInfo>, tcx: &mut Tcx) {
    let param0 = tcx.mk(tk::PARAM, 0, 0);
    let ptr_const_t = tcx.mk(tk::PTR_CONST, param0, 0);
    for a in adts.values_mut() {
        let f: Option<Field> = match a.path.as_str() {
            // `pattern_type!(*const T is !null)`: not a range the header lowering reads.
            "core::ptr::non_null::NonNull" => Some(Field::Pat { base: ptr_const_t, start: 1, end: None }),
            // `NonZero<T>`'s `T::NonZeroInner`, `RawVecInner`'s `Cap` and `Duration`'s `Nanoseconds` are the niche
            // types of `core::num::niche_types`, whose pattern-typed fields the header lowering reads now: their
            // fields keep their own types, which the checker gave them too.
            _ => None,
        };
        let Some(f) = f else { continue };
        let idx = 0;
        if let Some(slot) = a.variants.first_mut().and_then(|v| v.get_mut(idx)) {
            *slot = f;
        }
    }
}
