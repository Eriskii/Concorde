//! `Facts` from the dump, the solver world and the resolver tables.

use crate::ast::{Body, NONE, k};
use crate::facts::Facts;
use concorde_resolve::Resolved;
use concorde_resolve::consts::{ABSENT, NS_TYPE, dk, imp, res};
use concorde_resolve::harness::Corpus;
use concorde_ty::dump::Dump;
use concorde_ty::solve_cpu::World as SWorld;
use std::collections::{HashMap, HashSet};

pub fn facts(d: &Dump<'_>, w: &SWorld, _r: &Resolved, c: &Corpus) -> Facts {
    let n = d.defs.len();
    let mut f = Facts::default();
    f.paths = (0..n as u32).map(|x| d.path(x)).collect();
    f.gen_total = w.gen_total.clone();
    f.parents = w.defs.iter().map(|x| x.parent).collect();
    f.names = w.defs.iter().map(|x| x.name).collect();
    f.module_of = d.defs.iter().map(|x| x.module).collect();
    f.krate = d.defs.iter().map(|x| x.krate).collect();
    // Bodies with items: the containers of the fn's `{block#k}` modules (concorde-expand `block_items`), by the
    // first token of their block.
    let tl = c.parsed.ast.tok_lo.as_slice();
    for x in d.defs.iter().filter(|x| x.kind == dk::MOD && x.cidx != NONE && x.parent != NONE && x.node != NONE) {
        if !d.sym(x.name).starts_with("{block") {
            continue;
        }
        let mut owner = x.parent;
        while owner != NONE && w.kind(owner) == dk::MOD && d.sym(d.defs[owner as usize].name).starts_with("{block") {
            owner = w.parent(owner);
        }
        if owner != NONE && matches!(w.kind(owner), dk::FN | dk::ASSOC_FN) {
            f.body_scope.entry(owner).or_insert(x.cidx);
            f.block_scope.insert((owner, tl[x.node as usize]), x.cidx);
        }
    }
    f.ctor = vec![0; n];
    f.has_self = vec![false; n];
    let (head, size) = (c.parsed.ast.head.as_slice(), c.parsed.ast.size.as_slice());
    let mut pos_in: HashMap<u32, u32> = HashMap::new();
    for def in &d.defs {
        let id = def.id;
        if def.kind != dk::MOD && def.node != NONE {
            f.by_path.entry(f.paths[id as usize].clone()).or_default().push(id);
        }
        match def.kind {
            dk::STRUCT | dk::VARIANT if def.node != NONE => {
                let fl = concorde_syntax::ast::flags_of(head[def.node as usize]);
                // A struct or variant is tuple/named by its flags (variants: on the VARIANT node).
                f.ctor[id as usize] = if fl & concorde_syntax::ast::F_TUPLE != 0 {
                    1
                } else if fl & concorde_syntax::ast::F_NAMED != 0 {
                    2
                } else {
                    0
                };
            }
            dk::ASSOC_FN | dk::FN if def.node != NONE => {
                let mut ch = def.node + 1;
                let end = def.node + size[def.node as usize];
                while ch < end {
                    if concorde_syntax::ast::kind_of(head[ch as usize]) == k::PARAMS {
                        let first = ch + 1;
                        if first < ch + size[ch as usize]
                            && concorde_syntax::ast::kind_of(head[first as usize]) == k::SELF_PARAM
                        {
                            f.has_self[id as usize] = true;
                        }
                        break;
                    }
                    ch += size[ch as usize].max(1);
                }
            }
            dk::FIELD if def.parent != NONE => f.fields.entry(def.parent).or_default().push(id),
            _ => {}
        }
        if def.kind == dk::VARIANT && def.parent != NONE {
            f.variants.entry(def.parent).or_default().push(id);
        }
        if matches!(def.kind, dk::TY_PARAM | dk::CONST_PARAM) && def.parent != NONE {
            let p = def.parent;
            let pos = pos_in.entry(p).or_insert(0);
            let own_off = w.gen_total[p as usize].saturating_sub(w.gen_own[p as usize]);
            let self_off = (w.kind(p) == dk::TRAIT) as u32;
            f.param_index.insert(id, own_off + self_off + *pos);
            f.param_defs.entry(p).or_default().push(id);
            if def.kind == dk::CONST_PARAM {
                f.const_params.entry(p).or_default().push(own_off + self_off + *pos);
                if def.node != NONE {
                    let (mut ch, end) = (def.node + 1, def.node + size[def.node as usize]);
                    while ch < end {
                        let kd = concorde_syntax::ast::kind_of(head[ch as usize]);
                        if (concorde_syntax::ast::TY_PATH..=concorde_syntax::ast::TY_TYPEOF).contains(&kd) {
                            if let Some(t) = d.out_of(ch) {
                                f.const_param_ty.insert(id, t);
                            }
                            break;
                        }
                        ch += size[ch as usize].max(1);
                    }
                }
            }
            if def.kind == dk::TY_PARAM
                && def.node != NONE
                && concorde_syntax::ast::flags_of(head[def.node as usize]) & concorde_syntax::ast::F_HAS_DEFAULT != 0
            {
                let (mut ch, end) = (def.node + 1, def.node + size[def.node as usize]);
                let mut last = NONE;
                while ch < end {
                    let kd = concorde_syntax::ast::kind_of(head[ch as usize]);
                    if (concorde_syntax::ast::TY_PATH..=concorde_syntax::ast::TY_TYPEOF).contains(&kd) {
                        last = ch;
                    }
                    ch += size[ch as usize].max(1);
                }
                if last != NONE
                    && let Some(t) = d.out_of(last)
                {
                    f.param_default.insert(id, t);
                }
            }
            *pos += 1;
        }
    }
    for (i, im) in w.impls.iter().enumerate() {
        if im.trait_def == NONE && im.simp != u32::MAX {
            f.inherent.entry(im.simp).or_default().push(i as u32);
        }
    }
    // Method indices.
    let mut inh_simp: HashMap<u32, u32> = HashMap::new();
    for im in w.impls.iter() {
        if im.trait_def == NONE && im.simp != u32::MAX && im.def != NONE {
            inh_simp.insert(im.def, im.simp);
        }
    }
    for (&(parent, key), &item) in w.assoc.iter() {
        if w.kind(item) != dk::ASSOC_FN || !f.has_self[item as usize] {
            continue;
        }
        let name = key & 0x7FFF_FFFF;
        if w.kind(parent) == dk::TRAIT {
            f.methods_by_name.entry(name).or_default().push((parent, item));
        } else if let Some(&simp) = inh_simp.get(&parent) {
            f.inherent_methods.entry((simp, name)).or_default().push((parent, item));
        }
    }
    for v in f.methods_by_name.values_mut() {
        v.sort_unstable();
    }
    for v in f.inherent_methods.values_mut() {
        v.sort_unstable();
    }
    let ns = c.sym_text_count();
    f.syms = (0..ns).map(|s| c.sym_text(s)).collect();
    f
}

/// Traits in scope for the modules of `bodies`: explicit entries, glob targets, the crate prelude.
#[allow(dead_code)]
pub fn scope_traits(f: &mut Facts, r: &Resolved, w: &SWorld, bodies: &[Body], d: &Dump<'_>) {
    let want: HashSet<u32> = bodies.iter().map(|b| d.defs[b.def as usize].module).collect();
    scope_traits_of(f, r, w, want, d)
}

/// `scope_traits` for every module that holds a fn (the demand-driven path: any body may be asked for later).
pub fn scope_traits_all(f: &mut Facts, r: &Resolved, w: &SWorld, d: &Dump<'_>) {
    let want: HashSet<u32> = d
        .defs
        .iter()
        .filter(|x| matches!(x.kind, dk::FN | dk::ASSOC_FN) && x.module != NONE)
        .map(|x| x.module)
        .chain(f.block_scope.values().copied())
        .collect();
    scope_traits_of(f, r, w, want, d);
    // A body's traits in scope: those of all its block modules (method calls are not scoped per block yet).
    let mut per_fn: HashMap<u32, Vec<u32>> = HashMap::new();
    for (&(owner, _), &c) in &f.block_scope {
        per_fn.entry(owner).or_default().extend(f.scope_traits.get(&c).cloned().unwrap_or_default());
    }
    for (owner, mut ts) in per_fn {
        ts.sort_unstable();
        ts.dedup();
        if let Some(&c) = f.body_scope.get(&owner) {
            f.scope_traits.insert(c, ts);
        }
    }
}

fn scope_traits_of(f: &mut Facts, r: &Resolved, w: &SWorld, want: HashSet<u32>, d: &Dump<'_>) {
    let mut explicit: HashMap<u32, Vec<u32>> = HashMap::new();
    for (c, ns, _name, rs, _vis) in r.entries() {
        if ns == NS_TYPE && rs != 0 && rs != ABSENT && res::class(rs) == res::DEF {
            let dd = res::payload(rs);
            if w.kind(dd) == dk::TRAIT {
                explicit.entry(c).or_default().push(dd);
            }
        }
    }
    let mut globs: HashMap<u32, Vec<u32>> = HashMap::new();
    let mut prelude: HashMap<u32, u32> = HashMap::new();
    for im in r.imports() {
        if im.flags & imp::GLOB == 0 || im.res[0] == 0 || im.res[0] == ABSENT {
            continue;
        }
        let target = im.res[0] - 1;
        if im.flags & imp::PRELUDE != 0 {
            prelude.insert(im.krate, target);
        } else {
            globs.entry(im.module).or_default().push(target);
        }
    }
    let crate_of_module: HashMap<u32, u32> =
        d.defs.iter().filter(|x| x.cidx != NONE).map(|x| (x.cidx, x.krate)).collect();
    // Preludes by path: crates with a `#[prelude_import]` glob apply it to every module.
    let cidx_of = |path: &str| {
        d.defs.iter().find(|x| x.kind == dk::MOD && x.cidx != NONE && d.path(x.id) == path).map(|x| x.cidx)
    };
    let core_prelude = cidx_of("core::prelude::rust_2024");
    let std_prelude = cidx_of("std::prelude::rust_2024");
    // Traits visible in container `c`: its explicit entries and, through glob imports, those of the targets.
    fn visible(
        c: u32,
        explicit: &HashMap<u32, Vec<u32>>,
        globs: &HashMap<u32, Vec<u32>>,
        seen: &mut HashSet<u32>,
        out: &mut Vec<u32>,
    ) {
        if !seen.insert(c) {
            return;
        }
        out.extend(explicit.get(&c).into_iter().flatten().copied());
        for &g in globs.get(&c).into_iter().flatten() {
            visible(g, explicit, globs, seen, out);
        }
    }
    for m in want {
        let mut set: Vec<u32> = vec![];
        visible(m, &explicit, &globs, &mut HashSet::new(), &mut set);
        if let Some(&kr) = crate_of_module.get(&m) {
            if let Some(p) = prelude.get(&kr) {
                visible(*p, &explicit, &globs, &mut HashSet::new(), &mut set);
            }
            let name = d.c.specs.get(kr as usize).map_or("", |c| c.name.as_str());
            let pre = if name == "core" || name == "alloc" { core_prelude } else { std_prelude };
            if let Some(p) = pre {
                visible(p, &explicit, &globs, &mut HashSet::new(), &mut set);
            }
        }
        set.sort_unstable();
        set.dedup();
        f.scope_traits.insert(m, set);
    }
}
