//! CPU version, part 1c: name table entries and import records (`shaders/{entries,imports_prep}.metal`).

use super::build::{Arena, Item, Scan};
use super::build::{GENSYM, IF_DEF, IF_IMP, IF_NENT_SHIFT};
use super::defs::{crate_of, node_vis, pnode_def};
use super::tables::{Imp, Tables};
use crate::consts::{ABSENT, NONE, NS_MACRO, NS_TYPE, NS_VALUE, PUBLIC, da, dk, imp, res, seg, wk};
use crate::input::ResolveInput;
use concorde_lex::sym;
use concorde_syntax::ast as k;

fn ent_key(c: u32, ns: u32, name: u32, sb: u32) -> u64 {
    (c as u64) << (sb + 2) | (ns as u64) << sb | name as u64
}

/// Entries of items and imports. Returns the import records (before sorting).
pub fn entries(a: &Arena, input: &ResolveInput, s: &Scan, t: &mut Tables) -> Vec<Imp> {
    let w = &input.wk.syms;
    let sb = t.sym_bits;
    t.pre_key.reserve(s.items.len());
    t.pre_val.reserve(s.items.len());
    t.pre_vis.reserve(s.items.len());
    let mut imports = Vec::new();
    for it in &s.items {
        let nent = (it.flags >> IF_NENT_SHIFT) & 3;
        if nent == 0 && it.flags & IF_IMP == 0 {
            continue;
        }
        let i = it.node;
        if it.flags & IF_DEF != 0 {
            let d = t.def_of[i as usize];
            let df = t.defs[d as usize];
            let mut par = df.parent;
            if par != NONE && t.defs[par as usize].kind == dk::FOREIGN_MOD {
                par = t.defs[par as usize].parent;
            }
            let cont = if par == NONE { NONE } else { t.defs[par as usize].cidx };
            if cont == NONE {
                continue;
            }
            let (name, vis, kd, krate) = (df.name, df.vis, df.kind, df.krate);
            let (mut ns0, mut res0) = (NS_TYPE, res::def(d));
            match kd {
                dk::FN | dk::CONST | dk::STATIC | dk::ASSOC_FN | dk::ASSOC_CONST => ns0 = NS_VALUE,
                dk::MACRO => ns0 = NS_MACRO,
                dk::EXTERN_CRATE => {
                    let src = a.payload[i as usize];
                    let target = if src == sym::KW_SELF_LOWER { krate } else { t.ext_lookup(krate, src) };
                    let rd = if target == NONE { NONE } else { t.croot_def[target as usize] };
                    if target != NONE
                        && df.parent != NONE
                        && t.defs[df.parent as usize].parent == NONE
                        && name != src
                        && t.ext_lookup(krate, name) != target
                    {
                        t.dyn_ext.push((krate, name, target));
                    }
                    if rd == NONE {
                        t.unresolved += 1;
                        res0 = ABSENT;
                    } else {
                        res0 = res::def(rd);
                    }
                }
                _ => {}
            }
            if kd == dk::MACRO && a.kind(i) == k::MACRO_RULES as u32 {
                t.push_entry(
                    ent_key(cont, NS_MACRO, name, sb),
                    res0,
                    if nent > 1 { PUBLIC } else { t.croot[krate as usize] },
                );
                if nent > 1 {
                    t.push_entry(ent_key(t.croot[krate as usize], NS_MACRO, name, sb), res0, PUBLIC);
                }
                continue;
            }
            t.push_entry(ent_key(cont, ns0, name, sb), res0, vis);
            if nent > 1 {
                let mut cv = vis;
                if kd == dk::STRUCT {
                    let f = a.find_child(i, k::FIELDS as u32);
                    if f != NONE {
                        let end = f + a.size[f as usize];
                        let mut c = f + 1;
                        while c < end {
                            if a.kind(c) == k::FIELD as u32 && !a.dead.is_some_and(|dd| dd[c as usize] != 0) {
                                cv = t.vis_min(cv, node_vis(a, t, c, df.module));
                            }
                            c = c.saturating_add(a.size[c as usize].max(1));
                        }
                    }
                    if df.attrs & da::NON_EXHAUSTIVE != 0 && cv == PUBLIC {
                        cv = t.croot[krate as usize];
                    }
                }
                t.push_entry(ent_key(cont, NS_VALUE, name, sb), res0, cv);
            }
        } else if it.flags & IF_IMP != 0 {
            let mut im = import_of(a, input, t, it, w);
            let ik = (input.crates.len() + imports.len()) as u32;
            if im.name == GENSYM {
                im.name = t.n_syms + ik;
            }
            if im.flags & imp::GLOB == 0 {
                im.ebase = t.pre_key.len() as u32;
                for ns in 0..3 {
                    let v = if im.flags & imp::SELF_IMPORT != 0 && ns != NS_TYPE { ABSENT } else { 0 };
                    t.push_entry(ent_key(im.module, ns, im.name, sb), v, im.vis);
                }
            }
            imports.push(im);
        }
    }
    imports
}

fn import_of(a: &Arena, input: &ResolveInput, t: &mut Tables, it: &Item, w: &[u32; crate::consts::N_WK]) -> Imp {
    let leaf = it.node;
    // Chain of trees from the leaf up to the USE item (stack-resident for typical depths <= 16).
    let mut chain_buf = [0u32; 16];
    chain_buf[0] = leaf;
    let mut chain_len = 1usize;
    let mut chain_spill: Vec<u32> = Vec::new();
    let mut use_node = NONE;
    let mut cur = leaf;
    loop {
        let p = a.parent[cur as usize];
        if p == NONE {
            break;
        }
        if a.kind(p) == k::USE_TREE as u32 {
            if chain_spill.is_empty() && chain_len < chain_buf.len() {
                chain_buf[chain_len] = p;
                chain_len += 1;
            } else {
                if chain_spill.is_empty() {
                    chain_spill.extend_from_slice(&chain_buf[..chain_len]);
                }
                chain_spill.push(p);
            }
            cur = p;
            continue;
        }
        if a.kind(p) == k::USE as u32 {
            use_node = p;
        }
        break;
    }
    let chain: &[u32] = if chain_spill.is_empty() { &chain_buf[..chain_len] } else { &chain_spill };
    let root_global = a.flags(*chain.last().unwrap()) & k::F_GLOBAL != 0;
    let glob = a.flags(leaf) & k::F_GLOB != 0;
    let crate_ = {
        let c = crate_of(input, leaf);
        if c == NONE { 0 } else { c }
    };
    let sd = pnode_def(a, input, &t.def_of, it.pnode);
    let module = if sd == NONE { NONE } else { t.defs[sd as usize].cidx };
    let vis = if module == NONE || use_node == NONE { PUBLIC } else { node_vis(a, t, use_node, module) };
    let mut segw = Vec::with_capacity(chain.len() * 2 + root_global as usize);
    if root_global {
        segw.push(seg::ROOT);
    }
    let mut leaf_had_segs = false;
    let mut leaf_last_self = false;
    for (ci, &tn) in chain.iter().enumerate().rev() {
        let end = tn + a.size[tn as usize];
        let mut c = tn + 1;
        while c < end && a.kind(c) == k::PATH_SEG as u32 {
            if ci == 0 {
                leaf_had_segs = true;
                leaf_last_self = a.payload[c as usize] == sym::KW_SELF_LOWER;
            }
            segw.push(seg_word(a, w, c, crate_));
            c = c.saturating_add(a.size[c as usize].max(1));
        }
    }
    let total_segs = segw.len() - root_global as usize;
    let drop_self = leaf_had_segs && total_segs >= 2 && !glob && leaf_last_self;
    if drop_self {
        segw.pop();
    }
    let mut flags = (glob as u32 * imp::GLOB) | (drop_self as u32 * imp::SELF_IMPORT);
    if glob && use_node != NONE && a.attr_bits(use_node, w) & da::PRELUDE_IMPORT != 0 {
        flags |= imp::PRELUDE;
        t.explicit_pre[crate_ as usize] = true;
    }
    if input.crates[crate_ as usize].edition == 2015 {
        flags |= imp::EDITION_2015;
    }
    let alias = a.payload[leaf as usize];
    let last_word = segw.last().copied();
    let mut name = NONE;
    if !glob {
        let underscore = alias == sym::UNDERSCORE;
        if underscore {
            flags |= imp::UNDERSCORE;
        }
        let gens = underscore || (alias == NONE && last_word.is_none_or(|x| x >= seg::SPECIAL));
        name = if gens {
            GENSYM
        } else if alias != NONE {
            alias
        } else {
            last_word.unwrap()
        };
    }
    Imp { flags, module, vis, name, segs: segw, krate: crate_, leaf, ebase: NONE, gp: NONE }
}

pub(super) fn seg_word(a: &Arena, w: &[u32; crate::consts::N_WK], c: u32, own_crate: u32) -> u32 {
    match a.payload[c as usize] {
        sym::KW_CRATE => seg::CRATE,
        sym::KW_SELF_LOWER => seg::SELF_MOD,
        sym::KW_SUPER => seg::SUPER,
        sym::KW_SELF_UPPER => seg::SELF_TY,
        s if s == w[wk::DOLLAR_CRATE] => {
            // The crate of the token's syntax context, when the expander says (`seg_word` in `tables.metal`).
            let cc = a.hyg.map_or(NONE, |(ctx, crate_of)| crate_of[ctx[a.tok_lo[c as usize] as usize] as usize]);
            seg::DOLLAR | if cc != NONE { cc } else { own_crate }
        }
        s => s,
    }
}
