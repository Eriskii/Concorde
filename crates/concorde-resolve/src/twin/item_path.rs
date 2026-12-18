//! A value path written in an item, resolved where the item is, on the CPU over the tables of a finished
//! `resolve_headers`. Not the twin of a kernel: `concorde-check` resolves the callee of each fn delegation (`reuse
//! path`, `prep/deleg.rs`) with it, a path the header pass leaves alone (it is not a type path). It resolves as the body
//! resolver resolves the paths in the header of an item declared in a body: the items and `use`s of the blocks around
//! the item (innermost first, up to a module declared in a body), then the item's generics and its module.

use super::bodies::{Arena, BODY_BLOCKS, kk};
use super::look::Tab;
use super::paths::{PATH_MAX_SEGS, PathOut, def_of_node0};
use super::scope::{NameCache, block_scope_mask, node_words, resolve_words};
use super::{Meter, class};
use crate::consts::{NONE, fuel, ovf, pf, res, slot};
use crate::tables::Resolved;
use concorde_syntax::ast as k;

/// The path node `path` (an `E_PATH`, `<T as Trait>::` allowed) written in the item at arena node `item` (a def's
/// node), with the segment word `extra` appended unless it is `NONE` (the suffix of a delegation list), its last
/// segment looked up in namespace `ns`.
pub fn resolve_item_path(r: &Resolved, a: &Arena<'_>, item: u32, path: u32, extra: u32, ns: u32) -> PathOut {
    let bad = PathOut { res: res::make(res::ERR, 0), rest: 0, flags: pf::UNRESOLVED };
    let tab = Tab::of(r);
    let n_defs = r.n(slot::DEFS);
    let d0 = &r.d0.as_slice()[..n_defs];
    let crates = r.crates.as_slice();
    let (mut m, mut o) = (Meter::default(), 0u32);
    let d = def_of_node0(d0, item, &mut m);
    if d == NONE {
        return bad;
    }
    let mut mm = tab.d1[d as usize][0];
    let cr = tab.d1[d as usize][2];
    if mm == NONE {
        mm = tab.d1[d as usize][1];
    }
    let ed = crates[cr as usize][3] & 3;
    // The blocks around the item that declare items or `use`s, outermost first.
    let mut blocks: Vec<(u32, u32)> = vec![];
    let (mut q, mut f) = (a.parent[item as usize], 0);
    while q != NONE && blocks.len() < BODY_BLOCKS {
        f += 1;
        if f > fuel::UP {
            o |= ovf::FUEL;
            break;
        }
        // A module declared in a body starts a new scope: the blocks around it are not.
        if a.kind(q) == kk(k::MOD) {
            break;
        }
        if a.kind(q) == kk(k::E_BLOCK) {
            let bm = block_scope_mask(a, q, &mut o, &mut m);
            if bm != 0 {
                blocks.push((q, bm));
            }
        }
        q = a.parent[q as usize];
    }
    m.note(class::UP, f);
    blocks.reverse();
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
    let p = resolve_words(&tab, a, d0, &wd, 0, &mut nc, &blocks, d, d, mm, cr, ed, &mut o, &mut m);
    if o & ovf::FUEL != 0 { bad } else { p }
}
