//! `NonNull`'s field, `pattern_type!(*const T is !null)`, which the header lowering does not read as a pattern type:
//! set by path to a pattern type over `*const T` whose valid range starts at 1.

use crate::header_adt::{AdtTable, Field};
use concorde_ty::consts::tk;
use concorde_ty::solve_cpu::Tcx;

pub fn apply(table: &mut AdtTable, tcx: &mut Tcx) {
    if table.non_null_defs.is_empty() {
        return;
    }
    let param0 = tcx.mk(tk::PARAM, 0, 0);
    let base = tcx.mk(tk::PTR_CONST, param0, 0);
    for &def in &table.non_null_defs {
        if let Some(a) = table.adts.get_mut(&def)
            && let Some(slot) = a.variants.first_mut().and_then(|v| v.first_mut())
        {
            *slot = Field::Pat { base, start: 1, end: None };
        }
    }
}
