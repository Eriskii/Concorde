//! Fn delegation (`reuse`, `concorde-syntax/AST.md`) in the merged arena: each delegated fn is an `FN` node there, so
//! the resolver gives it a DefId and a name (a value in a module, an item of a trait or an impl) like any fn, and the
//! type stage collects it like a fn without parameters. `concorde-check` (`prep/deleg.rs`) gives it the callee's
//! signature and builds its body from the expander's `REUSE` node, which `Merged::old` names.
//!
//! - `reuse path [as name] [{ target }]` is one `FN`, named by its rename or the path's last segment;
//! - `reuse prefix::{a, b as c} [{ target }]` keeps its `REUSE` node (not a def) and each `REUSE_ITEM` is an `FN`;
//! - `reuse prefix::* [{ target }]` and `reuse impl Trait for T { target }` keep theirs too, with an `FN` child per
//!   fn of the trait (`Globs`).
//!
//! The `FN` keeps the node's children (the callee path, the rename, the target block, which the front parses as a
//! body), its visibility, and `F_HAS_BODY`: a delegated fn always has a body.

use concorde_expand::arena::NONE;
use concorde_expand::driver::Expander;
use concorde_syntax::ast as k;
use std::collections::HashMap;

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

/// Glob delegation, `reuse prefix::* { target }` in an impl and `reuse impl Trait for T { target }`: rustc makes one
/// delegation per associated fn of the trait the prefix names that the impl does not define itself. That needs the
/// trait before resolve (the resolver numbers the defs), so the trait is found here by its name: among the live
/// traits of that name, those of the glob's crate, then one whose module holds the glob; `concorde-check`
/// (`prep/deleg.rs`) checks the guess against the resolved path and fails the build if it differs. The glob's
/// `REUSE` stays (not a def) and gets one `FN` child per name (its tokens and expander node, payload the name).
#[derive(Default)]
pub(super) struct Globs {
    /// Live traits by name (empty without glob delegations).
    traits: HashMap<u32, Vec<u32>>,
}

impl Globs {
    /// The index, if the arena has a glob delegation (`any`, found by `dirty`).
    pub(super) fn new(ex: &Expander, any: bool) -> Globs {
        let mut traits: HashMap<u32, Vec<u32>> = HashMap::new();
        if any {
            let a = &ex.arena;
            for i in 0..a.len() {
                if a.kind(i) == k::TRAIT && ex.dead[i] == 0 {
                    traits.entry(a.payload[i]).or_default().push(i as u32);
                }
            }
        }
        Globs { traits }
    }

    /// The names of the fns glob delegation `reuse` (an old `REUSE` with `F_REUSE_GLOB`) makes, or `None` if its
    /// trait is not found.
    pub(super) fn names(&self, ex: &Expander, reuse: u32) -> Option<Vec<u32>> {
        let a = &ex.arena;
        let r = reuse as usize;
        let list = a.parent[r];
        let imp = if list == NONE { NONE } else { a.parent[list as usize] };
        if imp == NONE || a.kind(imp as usize) != k::IMPL {
            return None;
        }
        // The trait's name: the last segment of the prefix (of `<T as Trait>`'s trait path), or for `reuse impl` of
        // the impl's trait.
        let name = match a.children(r).find(|&c| a.kind(c) == k::E_PATH) {
            Some(p) => {
                let segs: Vec<usize> = a.children(p).filter(|&c| a.kind(c) == k::PATH_SEG).collect();
                let n = if k::flags_of(a.head[p]) & k::F_QSELF != 0 { a.payload[p] as usize } else { segs.len() };
                a.payload[*segs.get(n.checked_sub(1)?)?]
            }
            None => {
                let tp = a.children(imp as usize).find(|&c| a.kind(c) == k::TY_PATH)?;
                let last = a.children(tp).filter(|&c| a.kind(c) == k::PATH_SEG).last()?;
                a.payload[last]
            }
        };
        let cands = self.traits.get(&name)?;
        let krate = |mut n: u32| {
            let mut steps = 0;
            while a.parent[n as usize] != NONE && steps <= a.len() {
                n = a.parent[n as usize];
                steps += 1;
            }
            n
        };
        let root = krate(reuse);
        let mine: Vec<u32> = cands.iter().copied().filter(|&t| krate(t) == root).collect();
        let pool = if mine.is_empty() { cands.clone() } else { mine };
        // A trait whose parent (its module) is an ancestor of the glob, else the first.
        let anc = |t: u32| {
            let m = a.parent[t as usize];
            let (mut n, mut steps) = (reuse, 0);
            while n != NONE && steps <= a.len() {
                if n == m {
                    return true;
                }
                n = a.parent[n as usize];
                steps += 1;
            }
            false
        };
        let tr = pool.iter().copied().find(|&t| anc(t)).or(pool.first().copied())? as usize;
        let defined = defined_names(ex, list as usize);
        let il = a.children(tr).find(|&c| a.kind(c) == k::ITEM_LIST)?;
        let mut out = vec![];
        for c in a.children(il) {
            if ex.dead[c] != 0 {
                continue;
            }
            let found = match a.kind(c) {
                k::FN => vec![a.payload[c]],
                _ => fn_names(ex, c as u32),
            };
            for n in found {
                if !defined.contains(&n) && !out.contains(&n) {
                    out.push(n);
                }
            }
        }
        Some(out)
    }
}

/// The names of the fns an old delegation item defines (`as_fn`; none for a glob).
fn fn_names(ex: &Expander, i: u32) -> Vec<u32> {
    let a = &ex.arena;
    match a.kind(i as usize) {
        k::REUSE if k::flags_of(a.head[i as usize]) & k::F_REUSE_LIST != 0 => {
            a.children(i as usize).filter_map(|c| as_fn(ex, c as u32).map(|x| x.1)).collect()
        }
        k::REUSE => as_fn(ex, i).map(|x| x.1).into_iter().collect(),
        _ => vec![],
    }
}

/// The fns an impl's item list defines by itself (written fns and delegations other than globs).
fn defined_names(ex: &Expander, list: usize) -> Vec<u32> {
    let a = &ex.arena;
    let mut v = vec![];
    for c in a.children(list) {
        if ex.dead[c] != 0 {
            continue;
        }
        if a.kind(c) == k::FN {
            v.push(a.payload[c]);
        } else {
            v.extend(fn_names(ex, c as u32));
        }
    }
    v
}

/// Whether old node `i` is a glob delegation.
pub(super) fn is_glob(ex: &Expander, i: usize) -> bool {
    ex.arena.kind(i) == k::REUSE && k::flags_of(ex.arena.head[i]) & k::F_REUSE_GLOB != 0
}

/// The head of a glob delegation's `FN`s (`reuse` is the glob's old node): its visibility, `F_HAS_BODY`.
pub(super) fn glob_fn_head(ex: &Expander, reuse: usize) -> u32 {
    k::FN as u32 | (k::flags_of(ex.arena.head[reuse]) & k::VIS_MASK | k::F_HAS_BODY) << 16
}
