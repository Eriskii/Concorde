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
    for d in 0..w.defs.len() as u32 {
        let Some(&k) = f.krate.get(d as usize) else { continue };
        if w.kind(d) == dk::EXTERN_CRATE && in_users.get(k as usize) == Some(&true) {
            let name = f.syms.get(w.defs[d as usize].name as usize).map(String::as_str).unwrap_or("");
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

/// Defs of a body-bearing kind (fns, assoc fns, consts, assoc consts, statics, and defaulted struct/variant fields;
/// not foreign items) in linked crates, in def order.
pub fn body_defs(f: &Facts, w: &World, ast_head: &[u32], ast_size: &[u32], linked: &[bool]) -> Vec<u32> {
    (0..w.defs.len() as u32)
        .filter(|&d| {
            let kd = w.kind(d);
            (matches!(kd, dk::FN | dk::ASSOC_FN | dk::CONST | dk::ASSOC_CONST | dk::STATIC)
                || (kd == dk::FIELD && field_has_default(ast_head, ast_size, w.defs[d as usize].node)))
                && w.kind(w.parent(d)) != dk::FOREIGN_MOD
                && f.krate.get(d as usize).is_some_and(|&k| linked.get(k as usize) == Some(&true))
        })
        .collect()
}

/// A def that is lowered once, on its own: no generic parameters (its own or its parents'), and a signature without
/// type parameters (argument-position `impl Trait` adds synthetic ones).
pub fn non_generic(w: &World, tcx: &Tcx, d: u32) -> bool {
    w.gen_total.get(d as usize) == Some(&0) && tcx.flags(w.ty_of[d as usize]) & tf::HAS_PARAM == 0
}

pub fn is_const(w: &World, d: u32) -> bool {
    matches!(w.kind(d), dk::CONST | dk::ASSOC_CONST | dk::STATIC)
}
