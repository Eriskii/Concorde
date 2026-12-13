//! `NonNull`'s field, `pattern_type!(*const T is !null)`, which the header lowering does not read as a pattern type:
//! set by path to a pattern type over `*const T` whose valid range starts at 1.

use crate::header_adt::{AdtInfo, Field};
use concorde_ty::consts::tk;
use concorde_ty::solve_cpu::Tcx;
use concorde_ty::solve_cpu::tcx::FxMap;

pub fn apply(adts: &mut FxMap<u32, AdtInfo>, tcx: &mut Tcx) {
    let param0 = tcx.mk(tk::PARAM, 0, 0);
    let base = tcx.mk(tk::PTR_CONST, param0, 0);
    for a in adts.values_mut().filter(|a| a.path == "core::ptr::non_null::NonNull") {
        if let Some(slot) = a.variants.first_mut().and_then(|v| v.first_mut()) {
            *slot = Field::Pat { base, start: 1, end: None };
        }
    }
}
