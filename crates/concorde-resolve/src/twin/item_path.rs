//! A value path written in an item, resolved where the item is, on the CPU over the tables of a finished
//! `resolve_headers`. Not the twin of a kernel: `concorde-check` resolves the callee of each fn delegation (`reuse
//! path`, `prep/deleg.rs`) with it, a path the header pass leaves alone (it is not a type path). It resolves as the body
//! resolver resolves the paths in the header of an item declared in a body: the items and `use`s of the blocks around
//! the item (innermost first, up to a module declared in a body), then the item's generics and its module.

use super::bodies::{Arena, BODY_BLOCKS, def_scope, kk, outer_blocks};
use super::look::Tab;
use super::paths::{PATH_MAX_SEGS, PathOut, def_of_node0};
use super::scope::{NameCache, Words, block_name, node_words, resolve_words};
use super::Meter;
use crate::consts::{NONE, NS_VALUE, ovf, pf, res, seg, slot};
use crate::tables::Resolved;
use concorde_syntax::ast as k;

/// Enclosing block value visible at `def` (for a local item's signature rather than its owning fn).
/// Returns `None` when no enclosing block binds `name`, letting the caller fall back to generics / module scope.
pub fn resolve_block_value(r: &Resolved, a: &Arena<'_>, def: u32, name: u32) -> Option<u32> {
    let d0 = &r.d0.as_slice()[..r.n(slot::DEFS)];
    let item = d0.get(def as usize)?[0];
    let (mut m, mut o, mut st) = (Meter::default(), 0u32, 0u32);
    let mut blocks = [(0u32, 0u32); BODY_BLOCKS];
    let nb = outer_blocks(a, item, &mut blocks, &mut st, &mut o, &mut m);
    if nb == 0 {
        return None;
    }
    let t = Tab::of(r);
    let (mm, cr, ed) = def_scope(&t, r.crates.as_slice(), def);
    let value = block_name(&t, a, d0, &blocks[..nb], def, mm, cr, ed, name, NS_VALUE, &mut o, &mut m, None);
    (value != 0 && o & ovf::FUEL == 0).then_some(value)
}

/// The path node `path` (an `E_PATH`, `<T as Trait>::` allowed) written in the item at arena node `item` (a def's
/// node), with the segment word `extra` appended unless it is `NONE` (the suffix of a delegation list), its last
/// segment looked up in namespace `ns`.
pub fn resolve_item_path(r: &Resolved, a: &Arena<'_>, item: u32, path: u32, extra: u32, ns: u32) -> PathOut {
    let d0 = &r.d0.as_slice()[..r.n(slot::DEFS)];
    let d = def_of_node0(d0, item, &mut Meter::default());
    resolve_at_def(r, a, d, |tab, cr, o, m| {
        let mut wd = node_words(tab, a, path, kk(k::E_PATH), cr, o, m);
        if extra != NONE {
            *wd.sw.get_mut(wd.cnt)? = extra;
            wd.cnt += 1;
        }
        wd.ns_last = ns;
        Some(wd)
    })
}

/// Resolves an unparsed const-expression identifier path in the scope of `def`.
/// Returns `None` on missing symbol (`NONE`), overlong path, or partial/unresolved lookup.
pub fn resolve_item_value(
    r: &Resolved,
    a: &Arena<'_>,
    def: u32,
    symbols: impl Iterator<Item = u32>,
) -> Option<u32> {
    use concorde_lex::sym;
    let p = resolve_at_def(r, a, def, |_, _, _, _| {
        let mut wd = Words {
            sw: [0; PATH_MAX_SEGS],
            cnt: 0,
            ns_last: NS_VALUE,
            qself: false,
            nt: 0,
            may_be_const: false,
            pbc: false,
        };
        for symbol in symbols {
            *wd.sw.get_mut(wd.cnt)? = match symbol {
                NONE => return None,
                sym::KW_CRATE => seg::CRATE,
                sym::KW_SELF_LOWER => seg::SELF_MOD,
                sym::KW_SUPER => seg::SUPER,
                sym::KW_SELF_UPPER => seg::SELF_TY,
                s => s,
            };
            wd.cnt += 1;
        }
        (wd.cnt != 0).then_some(wd)
    });
    (p.rest == 0 && p.flags & (pf::UNRESOLVED | pf::PRIVATE | pf::AMBIGUOUS) == 0).then_some(p.res)
}

thread_local! {
    static ITEM_PATH_NC: std::cell::RefCell<NameCache> = std::cell::RefCell::new(NameCache::new());
}

fn resolve_at_def(
    r: &Resolved,
    a: &Arena<'_>,
    d: u32,
    words: impl FnOnce(&Tab<'_>, u32, &mut u32, &mut Meter) -> Option<Words>,
) -> PathOut {
    let bad = PathOut { res: res::make(res::ERR, 0), rest: 0, flags: pf::UNRESOLVED };
    let d0 = &r.d0.as_slice()[..r.n(slot::DEFS)];
    let Some(&[item, ..]) = d0.get(d as usize) else { return bad };
    let tab = Tab::of(r);
    let (mm, cr, ed) = def_scope(&tab, r.crates.as_slice(), d);
    let (mut m, mut o, mut st) = (Meter::default(), 0u32, 0u32);
    let mut blocks = [(0u32, 0u32); BODY_BLOCKS];
    let nb = outer_blocks(a, item, &mut blocks, &mut st, &mut o, &mut m);
    let Some(wd) = words(&tab, cr, &mut o, &mut m) else { return bad };
    let p = ITEM_PATH_NC.with(|cell| {
        if let Ok(mut nc) = cell.try_borrow_mut() {
            nc.reset();
            resolve_words(&tab, a, d0, &wd, 0, &mut nc, &blocks[..nb], d, d, mm, cr, ed, &mut o, &mut m)
        } else {
            let mut nc = NameCache::new();
            resolve_words(&tab, a, d0, &wd, 0, &mut nc, &blocks[..nb], d, d, mm, cr, ed, &mut o, &mut m)
        }
    });
    if o & ovf::FUEL != 0 { bad } else { p }
}
