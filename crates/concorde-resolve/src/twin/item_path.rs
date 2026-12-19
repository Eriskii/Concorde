//! A value path written in an item, resolved where the item is, on the CPU over the tables of a finished
//! `resolve_headers`. Not the twin of a kernel: `concorde-check` resolves the callee of each fn delegation (`reuse
//! path`, `prep/deleg.rs`) with it, a path the header pass leaves alone (it is not a type path). It resolves as the body
//! resolver resolves the paths in the header of an item declared in a body: the items and `use`s of the blocks around
//! the item (innermost first, up to a module declared in a body), then the item's generics and its module.

use super::bodies::{Arena, BODY_BLOCKS, def_scope, kk, outer_blocks};
use super::look::Tab;
use super::paths::{PATH_MAX_SEGS, PathOut, def_of_node0};
use super::scope::{NameCache, node_words, resolve_words};
use super::Meter;
use crate::consts::{NONE, ovf, pf, res, slot};
use crate::tables::Resolved;
use concorde_syntax::ast as k;

/// The path node `path` (an `E_PATH`, `<T as Trait>::` allowed) written in the item at arena node `item` (a def's
/// node), with the segment word `extra` appended unless it is `NONE` (the suffix of a delegation list), its last
/// segment looked up in namespace `ns`.
pub fn resolve_item_path(r: &Resolved, a: &Arena<'_>, item: u32, path: u32, extra: u32, ns: u32) -> PathOut {
    let bad = PathOut { res: res::make(res::ERR, 0), rest: 0, flags: pf::UNRESOLVED };
    let tab = Tab::of(r);
    let d0 = &r.d0.as_slice()[..r.n(slot::DEFS)];
    let crates = r.crates.as_slice();
    let (mut m, mut o, mut st) = (Meter::default(), 0u32, 0u32);
    let d = def_of_node0(d0, item, &mut m);
    if d == NONE {
        return bad;
    }
    let (mm, cr, ed) = def_scope(&tab, crates, d);
    let mut blocks = [(0u32, 0u32); BODY_BLOCKS];
    let nb = outer_blocks(a, item, &mut blocks, &mut st, &mut o, &mut m);
    let mut wd = node_words(&tab, a, path, kk(k::E_PATH), cr, &mut o, &mut m);
    if extra != NONE {
        if wd.cnt >= PATH_MAX_SEGS {
            return bad;
        }
        wd.sw[wd.cnt] = extra;
        wd.cnt += 1;
    }
    wd.ns_last = ns;
    let mut nc = NameCache::new();
    let p = resolve_words(&tab, a, d0, &wd, 0, &mut nc, &blocks[..nb], d, d, mm, cr, ed, &mut o, &mut m);
    if o & ovf::FUEL != 0 { bad } else { p }
}
