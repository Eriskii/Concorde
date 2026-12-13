//! Fn delegation (`reuse`, `concorde-syntax/AST.md`) in the merged arena: each delegated fn is an `FN` node there, so
//! the resolver gives it a DefId and a name (a value in a module, an item of a trait or an impl) like any fn, and the
//! type stage collects it like a fn without parameters. `concorde-check` (`prep/deleg.rs`) gives it the callee's
//! signature and builds its body from the expander's `REUSE` node, which `Merged::old` names.
//!
//! - `reuse path [as name] [{ target }]` is one `FN`, named by its rename or the path's last segment;
//! - `reuse prefix::{a, b as c} [{ target }]` keeps its `REUSE` node (not a def) and each `REUSE_ITEM` is an `FN`.
//!
//! The `FN` keeps the node's children (the callee path, the rename, the target block, which the front parses as a
//! body), its visibility, and `F_HAS_BODY`: a delegated fn always has a body.

use concorde_expand::arena::NONE;
use concorde_expand::driver::Expander;
use concorde_syntax::ast as k;

/// `(head, payload)` of the `FN` that old node `i` (a `REUSE` or a `REUSE_ITEM`) becomes, if it becomes one.
pub(super) fn as_fn(ex: &Expander, i: u32) -> Option<(u32, u32)> {
    let a = &ex.arena;
    let iu = i as usize;
    let fl = k::flags_of(a.head[iu]);
    let (name, vis) = match a.kind(iu) {
        k::REUSE if fl & (k::F_REUSE_GLOB | k::F_REUSE_LIST) == 0 => {
            let rename = a.children(iu).find(|&c| a.kind(c) == k::NAME);
            let name = match rename {
                Some(r) => a.payload[r],
                None => {
                    let path = a.children(iu).find(|&c| a.kind(c) == k::E_PATH)?;
                    let last = a.children(path).filter(|&c| a.kind(c) == k::PATH_SEG).last()?;
                    a.payload[last]
                }
            };
            (name, fl & k::VIS_MASK)
        }
        k::REUSE_ITEM => {
            let p = a.parent[iu];
            let vis = if p == NONE { 0 } else { k::flags_of(a.head[p as usize]) & k::VIS_MASK };
            let name = a.children(iu).find(|&c| a.kind(c) == k::NAME).map_or(a.payload[iu], |r| a.payload[r]);
            (name, vis)
        }
        _ => return None,
    };
    Some((k::FN as u32 | (vis | k::F_HAS_BODY) << 16, name))
}

/// Whether old node kind `kd` is a delegation item (an item for the splice's walk).
pub(super) fn is_reuse(kd: u16) -> bool {
    kd == k::REUSE || kd == k::REUSE_ITEM
}
