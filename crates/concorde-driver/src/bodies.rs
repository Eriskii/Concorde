//! What a build compiles: every def with a body in every crate the program links. A std program links the whole std
//! graph (`std` and its dependencies, transitively); a `#![no_std]` program links `core` and `compiler_builtins`, plus
//! the crates it names with `extern crate` (and their dependencies). A test build (`--test`) links libtest too, which
//! its harness calls. The library crates compiled from source with the user crate (`libs.rs`) are linked, each with
//! what it needs the same way.

use concorde_check::facts::Facts;
use concorde_resolve::consts::dk;
use concorde_resolve::harness::CrateSpec;
use concorde_syntax::ast::{CONST_INIT, kind_of};
use concorde_ty::consts::tf;
use concorde_ty::solve_cpu::{Tcx, World};

/// Per crate index: whether the program links it (the user crate and its libraries `libs` included); `test`: a test
/// build, which links libtest.
pub fn linked_crates(specs: &[CrateSpec], f: &Facts, w: &World, user: u32, libs: &[u32], test: bool) -> Vec<bool> {
    let by_name = |n: &str| specs.iter().position(|s| s.name == n);
    let users: Vec<usize> = std::iter::once(user).chain(libs.iter().copied()).map(|u| u as usize).collect();
    let mut in_users = vec![false; specs.len()];
    for &u in &users {
        if let Some(slot) = in_users.get_mut(u) {
            *slot = true;
        }
    }
    let mut roots: Vec<usize> = users.clone();
    for &u in &users {
        let base: &[&str] = if specs[u].no_std { &["core", "compiler_builtins"] } else { &["std", "core", "alloc"] };
        roots.extend(base.iter().filter_map(|n| by_name(n)));
    }
    // libtest by the user crate's own name for it (a crate of the std graph; the user crate may be called `test`).
    if test {
        roots.extend(specs[user as usize].deps.iter().filter(|d| d.0 == "test").map(|d| d.1));
    }
    for (d, info) in w.defs.iter().enumerate() {
        if info.kind != dk::EXTERN_CRATE {
            continue;
        }
        let Some(&k) = f.krate.get(d) else { continue };
        if in_users.get(k as usize) == Some(&true) {
            let name = f.syms.get(info.name as usize).map(String::as_str).unwrap_or("");
            // The crate the name finds in the crate's extern prelude (two crates of one name may be loaded: a
            // proc-macro crate in the macro host's part of a shared world and its stub in the program's), else by name.
            let dep = specs.get(k as usize).and_then(|s| s.deps.iter().find(|x| x.0 == name)).map(|x| x.1);
            roots.extend(dep.or_else(|| by_name(name)));
        }
    }
    let mut linked = vec![false; specs.len()];
    while let Some(c) = roots.pop() {
        if std::mem::replace(&mut linked[c], true) {
            continue;
        }
        // A user crate's dependencies are the sysroot crates it may name and its libraries (already roots).
        if in_users.get(c) != Some(&true) {
            roots.extend(specs[c].deps.iter().map(|d| d.1));
        }
    }
    linked
}

/// Whether AST node `node` (a `FIELD`) has a direct `CONST_INIT` child (`#![feature(default_field_values)]`).
pub fn field_has_default(head: &[u32], size: &[u32], node: u32) -> bool {
    let n = node as usize;
    let len = head.len().min(size.len());
    if n >= len {
        return false;
    }
    let end = (n + size[n] as usize).min(len);
    let mut c = n + 1;
    while c < end {
        if kind_of(head[c]) == CONST_INIT {
            return true;
        }
        c += size[c].max(1) as usize;
    }
    false
}

/// Single-pass body-def picker for `prepare_world`'s serial tail: skips `field_has_default` AST walks on ~80k
/// `std`/registry fields in crates without `#![feature(default_field_values)]`, and when `eager_own` is set without a
/// shared host, counts `total_body_defs` in place without allocating a throwaway ~400 KB `Vec<u32>`.
#[allow(clippy::too_many_arguments)]
pub fn pick_body_defs(
    f: &Facts,
    w: &World,
    ast_head: &[u32],
    ast_size: &[u32],
    linked: &[bool],
    own: &[u32],
    eager_own: bool,
    keep_all: bool,
) -> (Vec<u32>, usize) {
    let n_crates = linked.len().max(f.crate_features.len());
    let mut own_mask = vec![false; n_crates];
    for &k in own {
        if let Some(slot) = own_mask.get_mut(k as usize) {
            *slot = true;
        }
    }
    let check_dfv: Vec<bool> = (0..n_crates)
        .map(|k| {
            own_mask[k]
                || f.crate_features.get(k).is_some_and(|fs| fs.iter().any(|x| x == "default_field_values"))
        })
        .collect();
    let filter_own = eager_own && !keep_all;
    let mut out = Vec::with_capacity(if filter_own { 256 } else { w.defs.len() / 4 });
    let mut total = 0usize;
    let krate = f.krate.as_slice();
    let defs = w.defs.as_slice();
    for (d, info) in defs.iter().enumerate() {
        let kd = info.kind;
        let is_body = matches!(kd, dk::FN | dk::ASSOC_FN | dk::CONST | dk::ASSOC_CONST | dk::STATIC);
        if !is_body && kd != dk::FIELD {
            continue;
        }
        let Some(&k) = krate.get(d) else { continue };
        let ku = k as usize;
        if !linked.get(ku).copied().unwrap_or(false) {
            continue;
        }
        if !is_body && (!check_dfv.get(ku).copied().unwrap_or(false) || !field_has_default(ast_head, ast_size, info.node)) {
            continue;
        }
        if info.parent != u32::MAX
            && defs.get(info.parent as usize).is_some_and(|p| p.kind == dk::FOREIGN_MOD)
        {
            continue;
        }
        total += 1;
        if !filter_own || own_mask.get(ku).copied().unwrap_or(false) {
            out.push(d as u32);
        }
    }
    (out, total)
}

#[cfg(test)]
mod tests {
    use super::pick_body_defs;
    use concorde_check::facts::Facts;
    use concorde_resolve::consts::dk;
    use concorde_syntax::ast::{CONST_INIT, FIELD};
    use concorde_ty::solve_cpu::World;
    use concorde_ty::solve_cpu::world::DefInfo;

    #[test]
    fn pick_body_defs_filters_own_counts_total_and_respects_dfv() {
        let mut w = World::default();
        // Defs: 0=mod(k0), 1=fn(k0 std), 2=field-with-default(k0 std, no dfv), 3=foreign_mod(k0),
        // 4=foreign_fn(k0), 5=fn(k1 own), 6=field-with-default(k1 own), 7=field-with-default(k2 dfv).
        w.defs = vec![
            DefInfo { kind: dk::MOD, parent: u32::MAX, name: 0, node: u32::MAX },
            DefInfo { kind: dk::FN, parent: 0, name: 1, node: u32::MAX },
            DefInfo { kind: dk::FIELD, parent: 0, name: 2, node: 0 },
            DefInfo { kind: dk::FOREIGN_MOD, parent: 0, name: 3, node: u32::MAX },
            DefInfo { kind: dk::FN, parent: 3, name: 4, node: u32::MAX },
            DefInfo { kind: dk::FN, parent: 0, name: 5, node: u32::MAX },
            DefInfo { kind: dk::FIELD, parent: 0, name: 6, node: 0 },
            DefInfo { kind: dk::FIELD, parent: 0, name: 7, node: 0 },
        ];
        // Mini AST at node 0: FIELD (size 2) containing CONST_INIT (size 1).
        let ast_head = [FIELD as u32, CONST_INIT as u32];
        let ast_size = [2u32, 1u32];
        let mut f = Facts::default();
        f.krate = vec![0, 0, 0, 0, 0, 1, 1, 2];
        f.crate_features = vec![vec![], vec![], vec!["default_field_values".into()]];
        let linked = [true, true, true];
        let (own_defs, total) = pick_body_defs(&f, &w, &ast_head, &ast_size, &linked, &[1], true, false);
        // Total linked body defs: def 1 (std fn) + def 5 (own fn) + def 6 (own dfv field) + def 7 (dfv crate field) = 4.
        // Def 2 skipped (non-own, non-dfv crate); def 4 skipped (parent is FOREIGN_MOD).
        assert_eq!(total, 4);
        assert_eq!(own_defs, vec![5, 6]);
        let (all_defs, total2) = pick_body_defs(&f, &w, &ast_head, &ast_size, &linked, &[1], false, false);
        assert_eq!(total2, 4);
        assert_eq!(all_defs, vec![1, 5, 6, 7]);
    }
}

/// A def that is lowered once, on its own: no generic parameters (its own or its parents'), and a signature without
/// type parameters (argument-position `impl Trait` adds synthetic ones).
pub fn non_generic(w: &World, tcx: &Tcx, d: u32) -> bool {
    w.gen_total.get(d as usize) == Some(&0) && tcx.flags(w.ty_of[d as usize]) & tf::HAS_PARAM == 0
}

pub fn is_const(w: &World, d: u32) -> bool {
    matches!(w.kind(d), dk::CONST | dk::ASSOC_CONST | dk::STATIC)
}
