//! CPU version, part 1b: defs, containers, visibilities (`shaders/{defs,conts,vis}.metal`).

use super::build::{Arena, Scan};
use super::build::{IF_CTOR, IF_CTX_SHIFT, IF_DEF, IF_NENT_SHIFT};
use super::tables::Tables;
use crate::consts::{NONE, PUBLIC, da, dk};
use crate::input::ResolveInput;
use concorde_lex::sym;
use concorde_syntax::ast as k;

pub(super) fn crate_of(input: &ResolveInput, node: u32) -> u32 {
    input.crates.iter().position(|c| node >= c.node_lo && node < c.node_hi).map_or(NONE, |c| c as u32)
}

/// Defs, containers and visibilities.
pub fn defs(a: &Arena, input: &ResolveInput, s: &Scan) -> Tables {
    let w = &input.wk.syms;
    let mut t = Tables::new(input);
    let mut def_of = vec![NONE; a.n];
    for it in s.items.iter().filter(|it| it.flags & IF_DEF != 0) {
        let i = it.node;
        let (kd, fl) = (a.kind(i), a.flags(i));
        let pk = if it.pnode == NONE { 0 } else { a.kind(it.pnode) };
        let assoc = pk == k::TRAIT as u32 || pk == k::IMPL as u32;
        let mut name = a.payload[i as usize];
        let dkind = match kd as u16 {
            k::FILE | k::MOD => dk::MOD,
            k::STRUCT => dk::STRUCT,
            k::UNION => dk::UNION,
            k::ENUM => dk::ENUM,
            k::VARIANT => dk::VARIANT,
            k::TRAIT => {
                if fl & k::F_ALIAS != 0 {
                    dk::TRAIT_ALIAS
                } else {
                    dk::TRAIT
                }
            }
            k::TYPE_ALIAS => {
                if assoc {
                    dk::ASSOC_TY
                } else if pk == k::EXTERN_BLOCK as u32 {
                    dk::FOREIGN_TY
                } else {
                    dk::TY_ALIAS
                }
            }
            k::FN => {
                if assoc {
                    dk::ASSOC_FN
                } else {
                    dk::FN
                }
            }
            k::CONST => {
                if assoc {
                    dk::ASSOC_CONST
                } else {
                    dk::CONST
                }
            }
            k::STATIC => dk::STATIC,
            k::IMPL => {
                name = NONE;
                dk::IMPL
            }
            k::MACRO_RULES | k::MACRO2 => dk::MACRO,
            k::EXTERN_CRATE => {
                let nm = a.find_child(i, k::NAME as u32);
                if nm != NONE {
                    name = a.payload[nm as usize];
                }
                dk::EXTERN_CRATE
            }
            k::EXTERN_BLOCK => {
                name = NONE;
                dk::FOREIGN_MOD
            }
            k::FIELD => dk::FIELD,
            k::TYPE_PARAM => dk::TY_PARAM,
            _ => dk::CONST_PARAM,
        };
        let krate = crate_of(input, i);
        if kd == k::FILE as u32 && krate != NONE {
            name = input.crates[krate as usize].name;
        }
        let mut attrs = if kd == k::FILE as u32 { 0 } else { a.attr_bits(i, w) };
        if it.flags & IF_CTOR != 0 {
            attrs |= da::HAS_CTOR;
        }
        if (it.flags >> IF_CTX_SHIFT) & 3 != 0 && (it.flags >> IF_NENT_SHIFT) & 3 != 0 {
            attrs |= da::IN_TABLE;
        }
        def_of[i as usize] = t.defs.len() as u32;
        t.defs.push(super::tables::DefC {
            node: i,
            kind: dkind,
            attrs,
            name,
            parent: NONE,
            module: NONE,
            cidx: NONE,
            krate,
            vis: NONE,
        });
    }
    // Parents.
    let roots: Vec<u32> = input.crates.iter().map(|c| c.root_node).collect();
    for d in 0..t.defs.len() {
        let i = t.defs[d].node;
        let pn = s.items.binary_search_by_key(&i, |it| it.node).map(|x| s.items[x].pnode).unwrap_or(NONE);
        t.defs[d].parent = if pn == NONE {
            NONE
        } else if a.kind(pn) == k::FILE as u32 {
            if roots.contains(&pn) {
                def_of[pn as usize]
            } else {
                match input.mod_files.binary_search_by_key(&pn, |m| m.file_node) {
                    Ok(j) => def_of[input.mod_files[j].decl_node as usize],
                    Err(_) => NONE,
                }
            }
        } else {
            def_of[pn as usize]
        };
    }
    // Containers, modules.
    for d in 0..t.defs.len() {
        if matches!(t.defs[d].kind, dk::MOD | dk::ENUM | dk::TRAIT) {
            t.defs[d].cidx = t.conts.len() as u32;
            t.conts.push(d as u32);
        }
    }
    for d in 0..t.defs.len() {
        let mut p = t.defs[d].parent;
        let mut m = NONE;
        while p != NONE {
            if t.defs[p as usize].kind == dk::MOD {
                m = t.defs[p as usize].cidx;
                break;
            }
            p = t.defs[p as usize].parent;
        }
        t.defs[d].module = m;
    }
    t.finish_containers(input, &def_of);
    for d in 0..t.defs.len() {
        t.defs[d].vis = def_vis(a, &t, d as u32);
    }
    t.def_of = def_of;
    t
}

pub(super) fn node_vis(a: &Arena, t: &Tables, node: u32, module: u32) -> u32 {
    if module == NONE {
        return PUBLIC;
    }
    match a.flags(node) & k::VIS_MASK {
        k::VIS_PUB => PUBLIC,
        k::VIS_CRATE => t.croot[t.conts_krate(module) as usize],
        k::VIS_SELF => module,
        k::VIS_SUPER => {
            let p = t.cont_module[module as usize];
            if p == NONE { module } else { p }
        }
        k::VIS_IN => {
            let vp = a.find_child(node, k::VIS_PATH as u32);
            if vp == NONE {
                return module;
            }
            let end = vp + a.size[vp as usize];
            let root = t.croot[t.conts_krate(module) as usize];
            let mut segs = Vec::new();
            let mut c = vp + 1;
            while c < end {
                segs.push(a.payload[c as usize]);
                c = c.saturating_add(a.size[c as usize].max(1));
            }
            if segs.is_empty() {
                return module;
            }
            let (mut s, mut skip) = (root, 0);
            if segs[0] == sym::KW_CRATE {
                skip = 1;
            } else if segs[0] == sym::KW_SELF_LOWER {
                s = module;
                skip = 1;
            } else if segs[0] == sym::KW_SUPER {
                s = module;
                for &x in &segs {
                    if x != sym::KW_SUPER {
                        break;
                    }
                    let p = t.cont_module[s as usize];
                    if p != NONE {
                        s = p;
                    }
                    skip += 1;
                }
            }
            let kk = segs.len() - skip;
            let (mut m, mut c3) = (0usize, module);
            while c3 != NONE && c3 != s {
                c3 = t.cont_module[c3 as usize];
                m += 1;
            }
            if c3 != s {
                return module;
            }
            let mut r = module;
            for _ in 0..m.saturating_sub(kk) {
                if r == NONE {
                    break;
                }
                r = t.cont_module[r as usize];
            }
            r
        }
        _ => module,
    }
}

fn def_vis(a: &Arena, t: &Tables, d: u32) -> u32 {
    let df = &t.defs[d as usize];
    let par = df.parent;
    if df.module == NONE {
        return PUBLIC;
    }
    match df.kind {
        dk::TY_PARAM | dk::CONST_PARAM | dk::IMPL | dk::FOREIGN_MOD => df.module,
        dk::VARIANT if par != NONE => node_vis(a, t, t.defs[par as usize].node, t.defs[par as usize].module),
        dk::FIELD if par != NONE && t.defs[par as usize].kind == dk::VARIANT => {
            let en = t.defs[par as usize].parent;
            if en == NONE { df.module } else { node_vis(a, t, t.defs[en as usize].node, t.defs[en as usize].module) }
        }
        dk::ASSOC_FN | dk::ASSOC_CONST | dk::ASSOC_TY if par != NONE && t.defs[par as usize].kind == dk::TRAIT => {
            node_vis(a, t, t.defs[par as usize].node, t.defs[par as usize].module)
        }
        dk::MACRO if df.attrs & da::MACRO_EXPORT != 0 => PUBLIC,
        _ => node_vis(a, t, df.node, df.module),
    }
}
