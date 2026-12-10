//! CPU twins of the classification choices of `shaders/prep.metal` that changed after the kernels were written (GPU
//! safety rule 0: `concorde-front/tests/pattern_types.rs` checks that the kernel's ops equal these).

use crate::consts::op;
use concorde_syntax::ast;

/// The lowering op of a `TY_MACRO` node `n` (`w_op`): an expanded pattern type, whose base type the splice put first,
/// is lowered as that type (`PAREN`); any other type macro is unsupported. No loop.
pub fn ty_macro_op(head: &[u32], size: &[u32], n: usize) -> u32 {
    let is_ty = |h: u32| (ast::TY_PATH..=ast::TY_TYPEOF).contains(&ast::kind_of(h));
    if size[n] > 1 && is_ty(head[n + 1]) { op::PAREN } else { op::UNSUPPORTED }
}
