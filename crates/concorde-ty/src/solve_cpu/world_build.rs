//! `World::build`: the solver's tables from the T1 / T2 results and the arena (CPU only).

use super::consts::{LANG, dyf};
use super::tcx::FxMap;
use super::world::{DefInfo, ImplRec, NS_TYPE, NS_VALUE, Pred, World};
use crate::consts::{NONE, UNSET, attr, pk};
use crate::dump::Dump;
use crate::index::iflag;
use concorde_resolve::consts::dk;
use concorde_syntax::ast;

impl World {
    pub fn build(d: &Dump<'_>) -> World {
        let l = d.l;
        let n_defs = d.defs.len();
        let (gi, wpos, out, abits, dof) =
            (l.ginfo.as_slice(), l.wpos.as_slice(), l.out.as_slice(), l.abits.as_slice(), l.dof.as_slice());
        let ix = &l.index;
        let n_impls = ix.n_impls.as_slice()[0] as usize;
        let (r0, r1) = (&ix.irec0.as_slice()[..n_impls], &ix.irec1.as_slice()[..n_impls]);
        let head = d.c.parsed.ast.head.as_slice();
        let size = d.c.parsed.ast.size.as_slice();
        let hflags = |n: u32| ast::flags_of(head[n as usize]);
        let hkind = |n: u32| ast::kind_of(head[n as usize]);
        // Per-def facts.
        let mut defs = Vec::with_capacity(n_defs);
        let (mut gen_total, mut gen_own) = (vec![0u32; n_defs], vec![0u32; n_defs]);
        let (mut ty_of, mut dflags) = (vec![0u32; n_defs], vec![0u32; n_defs]);
        for def in &d.defs {
            defs.push(DefInfo { kind: def.kind, parent: def.parent, name: def.name, node: def.node });
            let id = def.id as usize;
            if def.node == NONE || def.node as usize >= head.len() {
                continue;
            }
            let n = def.node;
            gen_own[id] = gi[n as usize][0];
            gen_total[id] = gi[n as usize][2];
            let mut src = NONE;
            match def.kind {
                dk::FN | dk::ASSOC_FN => src = first_child(head, size, n, |k| k == ast::PARAMS),
                dk::TY_ALIAS | dk::ASSOC_TY | dk::FIELD | dk::CONST | dk::STATIC | dk::ASSOC_CONST => {
                    src = first_child(head, size, n, |k| (ast::TY_PATH..=ast::TY_TYPEOF).contains(&k))
                }
                _ => {}
            }
            if src != NONE {
                let w = wpos[src as usize];
                if w != NONE && out[w as usize] != UNSET {
                    ty_of[id] = out[w as usize];
                }
            }
            let f = hflags(n);
            if def.kind == dk::TRAIT {
                if f & ast::F_AUTO != 0 {
                    dflags[id] |= dyf::AUTO;
                }
                if abits[n as usize] & (1 << 11) != 0 {
                    dflags[id] |= dyf::COINDUCTIVE;
                }
            }
            if matches!(def.kind, dk::ASSOC_FN | dk::ASSOC_TY | dk::ASSOC_CONST) && def.parent != NONE {
                match d.defs[def.parent as usize].kind {
                    dk::TRAIT => dflags[id] |= dyf::IN_TRAIT,
                    dk::IMPL => dflags[id] |= dyf::IN_IMPL,
                    _ => {}
                }
                let has = match def.kind {
                    dk::ASSOC_FN => f & ast::F_HAS_BODY != 0,
                    dk::ASSOC_CONST => f & ast::F_HAS_INIT != 0,
                    _ => f & ast::F_HAS_TYPE != 0,
                };
                if has {
                    dflags[id] |= dyf::HAS_VALUE;
                }
            }
        }
        let _ = hkind;
        // Impl records.
        let impls: Vec<ImplRec> = (0..n_impls)
            .map(|i| ImplRec {
                def: r0[i][0],
                trait_def: r0[i][1],
                self_ty: r0[i][2],
                flags: r0[i][3],
                simp: r1[i][0],
                tref: r1[i][1],
                node: r1[i][2],
                reservation: r1[i][2] != NONE && abits[r1[i][2] as usize] & (1 << attr::RESERVATION_IMPL) != 0,
            })
            .collect();
        for im in &impls {
            if im.def != NONE {
                ty_of[im.def as usize] = im.self_ty;
            }
        }
        let n_trait = ix.n_trait.as_slice()[0] as usize;
        let (tk, tv) = (&ix.tkeys.as_slice()[..n_trait], &ix.tvals.as_slice()[..n_trait]);
        let tent: Vec<[u32; 3]> = (0..n_trait).map(|j| [(tk[j] >> 32) as u32, tk[j] as u32, tv[j]]).collect();
        let (lo, bl, hi) = (ix.trait_lo.as_slice(), ix.trait_bl.as_slice(), ix.trait_hi.as_slice());
        let tseg = (0..=n_defs).map(|t| [lo[t], bl[t], hi[t]]).collect();
        let spec_parent = ix.spec_parent.as_slice()[..n_impls].to_vec();
        // Lang items.
        let mut lang = vec![0u8; n_defs];
        let mut lang_def = [NONE; LANG.len()];
        let (tlo, thi, src) = (d.c.parsed.lex.lo.as_slice(), d.c.parsed.lex.hi.as_slice(), d.c.parsed.src());
        for (node, &t) in l.lang_tok.as_slice().iter().enumerate().take(l.n_nodes) {
            if t == NONE || dof[node] == NONE {
                continue;
            }
            let (a, b) = (tlo[t as usize] as usize + 1, thi[t as usize] as usize - 1);
            if let Some(k) = LANG.iter().position(|n| n.as_bytes() == &src[a..b]) {
                lang[dof[node] as usize] = k as u8 + 1;
                lang_def[k] = dof[node];
            }
        }
        // Predicate rows grouped by owner def.
        let n_rows = l.crows.as_slice()[0] as usize;
        let (p0, _) = (l.prow0.as_slice(), 0);
        let mut order: Vec<(u32, u32)> = (0..n_rows)
            .filter_map(|i| (dof[p0[i][0] as usize] != NONE).then_some((dof[p0[i][0] as usize], i as u32)))
            .collect();
        order.sort_unstable();
        let (mut pred_first, mut pred_count) = (vec![0u32; n_defs], vec![0u32; n_defs]);
        let mut preds = Vec::with_capacity(order.len());
        for (j, &(def, row)) in order.iter().enumerate() {
            let r = p0[row as usize];
            if j == 0 || order[j - 1].0 != def {
                pred_first[def as usize] = preds.len() as u32;
            }
            pred_count[def as usize] += 1;
            preds.push(Pred {
                kind: r[1] & 0xFF,
                tags: (r[1] >> 8) & 0xFF,
                neg: (r[1] >> 16) & 1 != 0,
                a: r[2],
                b: r[3],
            });
        }
        let _ = pk::TRAIT;
        // Associated items and fields.
        let mut assoc: FxMap<(u32, u32), u32> = FxMap::default();
        let mut fields: FxMap<u32, Vec<u32>> = FxMap::default();
        let mut trait_fns: FxMap<u32, Vec<u32>> = FxMap::default();
        let mut trait_tys: FxMap<u32, Vec<u32>> = FxMap::default();
        for def in &d.defs {
            if def.parent == NONE {
                continue;
            }
            let pk_ = d.defs[def.parent as usize].kind;
            if matches!(def.kind, dk::ASSOC_FN | dk::ASSOC_TY | dk::ASSOC_CONST)
                && (pk_ == dk::TRAIT || pk_ == dk::IMPL)
            {
                let ns = if def.kind == dk::ASSOC_TY { NS_TYPE } else { NS_VALUE };
                assoc.insert((def.parent, ns | (def.name & 0x7FFF_FFFF)), def.id);
            }
            if def.kind == dk::ASSOC_FN && pk_ == dk::TRAIT {
                trait_fns.entry(def.parent).or_default().push(def.id);
            }
            if def.kind == dk::ASSOC_TY && pk_ == dk::TRAIT && gen_own[def.id as usize] == 0 {
                trait_tys.entry(def.parent).or_default().push(def.id);
            }
            if def.kind == dk::FIELD && matches!(pk_, dk::STRUCT | dk::UNION) {
                fields.entry(def.parent).or_default().push(def.id);
            }
        }
        let _ = iflag::NEG;
        World {
            defs,
            gen_total,
            gen_own,
            ty_of,
            lang,
            dflags,
            pred_first,
            pred_count,
            preds,
            impls,
            tent,
            tseg,
            spec_parent,
            assoc,
            fields,
            lang_def,
            trait_fns,
            trait_tys,
        }
    }
}

fn first_child(head: &[u32], size: &[u32], n: u32, want: impl Fn(u16) -> bool) -> u32 {
    let (mut c, end) = (n + 1, n + size[n as usize]);
    while c < end {
        if want(ast::kind_of(head[c as usize])) {
            return c;
        }
        c += size[c as usize].max(1);
    }
    NONE
}
