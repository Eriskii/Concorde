//! Expanded type macros in headers. The output of `type RawOsError = cfg_select! { .. };` replaces the call, as a
//! parse of the expanded text would give. A pattern type (`pattern_type!(u32 is 1..)`) has no syntax of its own, so
//! its `TY_MACRO` node stays, with the base type (the expansion) as its first child before the call's own children:
//! the type stage lowers it as the base type, and layout reads the valid range from the call's tokens
//! (`concorde_ty::dump::pattern`). In an impl header (`impl Copy for pattern_type!(*const T is !null)`) the base type
//! would make the impl a duplicate of the base type's own (or a blanket impl), so there the call is emitted
//! unexpanded and the impl keeps its error type, as before.

use super::Cx;
use concorde_expand::arena::{NONE, k};
use concorde_expand::builtins::{BI_FIELD_OF, BI_PATTERN_TYPE};

impl Cx<'_> {
    pub(super) fn is_pattern_type(&self, exp: u32) -> bool {
        let m = self.ex.expansions[exp as usize].macro_id;
        self.ex.macros.get(m as usize).is_some_and(|mi| mi.builtin == BI_PATTERN_TYPE)
    }

    /// Whether expansion `exp` (`NONE`: none) is a `field_of!` (its `TY_MACRO` stays, over the container type:
    /// `body.rs`).
    pub(super) fn is_field_of(&self, exp: u32) -> bool {
        exp != NONE
            && self
                .ex
                .macros
                .get(self.ex.expansions[exp as usize].macro_id as usize)
                .is_some_and(|mi| mi.builtin == BI_FIELD_OF)
    }

    /// Whether the row `parent` (local) lies in the header of an `impl` (its generics, trait or self type), not in
    /// one of its items.
    pub(super) fn in_impl_header(&self, mut parent: u32) -> bool {
        while parent != NONE {
            let r = self.row_at(parent);
            let kd = (self.rows[r][0] & 0xFFFF) as u16;
            if kd == k::IMPL {
                return true;
            }
            if (k::MOD..=k::MACRO2).contains(&kd) || kd == k::ITEM_LIST || (k::FN_BODY..=94).contains(&kd) {
                return false;
            }
            parent = self.rows[r][1];
        }
        false
    }
}
