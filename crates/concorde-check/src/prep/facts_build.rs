//! `Facts` from the dump, the solver world and the resolver tables.

use crate::ast::{Body, NONE, k};
use crate::facts::Facts;
use concorde_resolve::Resolved;
use concorde_resolve::consts::{ABSENT, NS_TYPE, dk, imp, res};
use concorde_resolve::harness::Corpus;
use concorde_ty::dump::{DefPaths, Dump};
use concorde_ty::solve_cpu::World as SWorld;
use concorde_ty::solve_cpu::tcx::FxMap;
use std::collections::HashSet;

/// Everything but the def paths (`DefPaths::build`), the symbol texts (`sym_texts`) and the traits in scope
/// (`scope_traits_all`), which the caller computes on other threads.
pub fn facts(d: &Dump<'_>, w: &SWorld) -> Facts {
    let n = d.defs.len();
    let mut f = Facts::default();
    f.gen_total = w.gen_total.clone();
    f.parents = w.defs.iter().map(|x| x.parent).collect();
    f.names = w.defs.iter().map(|x| x.name).collect();
    f.module_of = d.defs.iter().map(|x| x.module).collect();
    f.krate = d.defs.iter().map(|x| x.krate).collect();
    f.ctor = vec![0; n];
    f.has_self = vec![false; n];
    let (head, size) = (d.c.parsed.ast.head.as_slice(), d.c.parsed.ast.size.as_slice());
    let mut pos_in: FxMap<u32, u32> = FxMap::default();
    for def in &d.defs {
        let id = def.id;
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
    let mut inh_simp: FxMap<u32, u32> = FxMap::default();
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
    f
}

/// The text of every symbol (`Facts::syms`).
pub fn sym_texts(c: &Corpus) -> Vec<String> {
    (0..c.sym_text_count()).map(|s| c.sym_text(s)).collect()
}

/// The containers of the crate preludes the traits in scope include: `core::prelude::rust_2024` (for `core` and
/// `alloc`) and `std::prelude::rust_2024`.
pub fn preludes(d: &Dump<'_>, paths: &DefPaths) -> [Option<u32>; 2] {
    let cidx_of = |path: &str| {
        d.defs.iter().find(|x| x.kind == dk::MOD && x.cidx != NONE && paths.is(x.id as usize, path)).map(|x| x.cidx)
    };
    [cidx_of("core::prelude::rust_2024"), cidx_of("std::prelude::rust_2024")]
}

/// Traits in scope for the modules of `bodies`: explicit entries, glob targets, the crate prelude.
#[allow(dead_code)]
pub fn scope_traits(r: &Resolved, bodies: &[Body], d: &Dump<'_>, preludes: [Option<u32>; 2]) -> Scopes {
    let want: HashSet<u32> = bodies.iter().map(|b| d.defs[b.def as usize].module).collect();
    scope_traits_of(r, want, d, preludes)
}

/// Module container -> traits in scope there (`Facts::scope_traits`).
pub type Scopes = FxMap<u32, Vec<u32>>;

/// `scope_traits` for every module that holds a fn (the demand-driven path: any body may be asked for later).
pub fn scope_traits_all(r: &Resolved, d: &Dump<'_>, preludes: [Option<u32>; 2]) -> Scopes {
    let want: HashSet<u32> = d
        .defs
        .iter()
        .filter(|x| matches!(x.kind, dk::FN | dk::ASSOC_FN) && x.module != NONE)
        .map(|x| x.module)
        .collect();
    scope_traits_of(r, want, d, preludes)
}

fn scope_traits_of(r: &Resolved, want: HashSet<u32>, d: &Dump<'_>, preludes: [Option<u32>; 2]) -> Scopes {
    let mut out = Scopes::default();
    let mut explicit: FxMap<u32, Vec<u32>> = FxMap::default();
    for (c, ns, _name, rs, _vis) in r.entries() {
        if ns == NS_TYPE && rs != 0 && rs != ABSENT && res::class(rs) == res::DEF {
            let dd = res::payload(rs);
            if d.defs.get(dd as usize).is_some_and(|x| x.kind == dk::TRAIT) {
                explicit.entry(c).or_default().push(dd);
            }
        }
    }
    let mut globs: FxMap<u32, Vec<u32>> = FxMap::default();
    let mut prelude: FxMap<u32, u32> = FxMap::default();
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
    let crate_of_module: FxMap<u32, u32> =
        d.defs.iter().filter(|x| x.cidx != NONE).map(|x| (x.cidx, x.krate)).collect();
    // Preludes by path: crates with a `#[prelude_import]` glob apply it to every module.
    let [core_prelude, std_prelude] = preludes;
    // Traits visible in container `c`: its explicit entries and, through glob imports, those of the targets.
    fn visible(
        c: u32,
        explicit: &FxMap<u32, Vec<u32>>,
        globs: &FxMap<u32, Vec<u32>>,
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
        out.insert(m, set);
    }
    out
}
