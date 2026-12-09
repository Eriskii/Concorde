//! Fields of std types that the header lowering cannot express yet, as pattern types over a generic base:
//! `NonNull`'s `pattern_type!(*const T is !null)`, `NonZero<T>`'s `T::NonZeroInner` and the macro-made niche types of
//! `core::num::niche_types` (`UsizeNoHighBit`, `Nanoseconds`, ...), which are items of macro expansions and so
//! absent from the header arena. Keyed by the ADT's def path and field position; with concorde-expand's output in
//! the arena these entries become unnecessary (the oracle comparison shows which ones still matter).

use crate::header_adt::{AdtInfo, Field};
use concorde_ty::consts::{tk, ty};
use concorde_ty::solve_cpu::Tcx;
use std::collections::HashMap;

pub fn apply(adts: &mut HashMap<u32, AdtInfo>, tcx: &mut Tcx) {
    let param0 = tcx.mk(tk::PARAM, 0, 0);
    let ptr_const_t = tcx.mk(tk::PTR_CONST, param0, 0);
    let usize_ = ty::UINT0 + 5;
    let u32_ = ty::UINT0 + 2;
    for a in adts.values_mut() {
        let f: Option<Field> = match a.path.as_str() {
            "core::ptr::non_null::NonNull" => Some(Field::Pat { base: ptr_const_t, start: 1, end: None }),
            "core::num::nonzero::NonZero" => Some(Field::Pat { base: param0, start: 1, end: None }),
            "alloc::raw_vec::RawVecInner" => Some(Field::Pat { base: usize_, start: 0, end: Some(i64::MAX as u128) }),
            "core::time::Duration" => Some(Field::Pat { base: u32_, start: 0, end: Some(999_999_999) }),
            _ => None,
        };
        let Some(f) = f else { continue };
        let idx = match a.path.as_str() {
            "alloc::raw_vec::RawVecInner" | "core::time::Duration" => 1,
            _ => 0,
        };
        if let Some(slot) = a.variants.first_mut().and_then(|v| v.get_mut(idx)) {
            *slot = f;
        }
    }
}
