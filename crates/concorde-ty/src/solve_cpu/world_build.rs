//! `World::build`: the solver's tables from the T1 / T2 results and the arena (CPU only).

use super::consts::{LANG, dyf};
use super::tcx::FxMap;
use super::world::{DefInfo, ImplRec, NS_TYPE, NS_VALUE, Pred, World};
use crate::consts::{NONE, UNSET, attr};
use crate::dump::Dump;
use concorde_resolve::consts::dk;
use concorde_resolve::output::Def;
use concorde_syntax::ast;

/// The buffers the passes read, as plain slices (the `Dump` itself is not `Sync`).
struct In<'a> {
    defs: &'a [Def],
    head: &'a [u32],
    size: &'a [u32],
    gi: &'a [[u32; 4]],
    wpos: &'a [u32],
    out: &'a [u32],
    abits: &'a [u32],
    dof: &'a [u32],
    lang_tok: &'a [u32],
    n_nodes: usize,
    tlo: &'a [u32],
    thi: &'a [u32],
    src: &'a [u8],
    prow0: &'a [[u32; 4]],
    n_rows: usize,
    n_impls: usize,
    irec0: &'a [[u32; 4]],
    irec1: &'a [[u32; 4]],
    tkeys: &'a [u64],
    tvals: &'a [u32],
    trait_lo: &'a [u32],
    trait_bl: &'a [u32],
    trait_hi: &'a [u32],
    spec_parent: &'a [u32],
}

impl World {
    pub fn build(d: &Dump<'_>) -> World {
        let l = d.l;
        let n_defs = d.defs.len();
        let ix = &l.index;
        let n_impls = ix.n_impls.as_slice()[0] as usize;
        let n_trait = ix.n_trait.as_slice()[0] as usize;
        let i = In {
            defs: &d.defs,
            head: d.c.parsed.ast.head.as_slice(),
            size: d.c.parsed.ast.size.as_slice(),
            gi: l.ginfo.as_slice(),
            wpos: l.wpos.as_slice(),
            out: l.out.as_slice(),
            abits: l.abits.as_slice(),
            dof: l.dof.as_slice(),
            lang_tok: l.lang_tok.as_slice(),
            n_nodes: l.n_nodes,
            tlo: d.c.parsed.lex.lo.as_slice(),
            thi: d.c.parsed.lex.hi.as_slice(),
            src: d.c.parsed.src(),
            prow0: l.prow0.as_slice(),
            n_rows: l.crows.as_slice()[0] as usize,
            n_impls,
            irec0: &ix.irec0.as_slice()[..n_impls],
            irec1: &ix.irec1.as_slice()[..n_impls],
            tkeys: &ix.tkeys.as_slice()[..n_trait],
            tvals: &ix.tvals.as_slice()[..n_trait],
            trait_lo: ix.trait_lo.as_slice(),
            trait_bl: ix.trait_bl.as_slice(),
            trait_hi: ix.trait_hi.as_slice(),
            spec_parent: &ix.spec_parent.as_slice()[..n_impls],
        };
        let i = &i;
        // Independent passes over the buffers run on scoped threads; `ty_of` gets the impl self types afterwards.
        let (pd, ip, lp, mp) = std::thread::scope(|sc| {
            let a = sc.spawn(|| per_def(i));
            let b = sc.spawn(|| impl_tables(i));
            let c = sc.spawn(|| lang_and_preds(i));
            let m = maps(i);
            (a.join().unwrap(), b.join().unwrap(), c.join().unwrap(), m)
        });
        let (defs, gen_total, gen_own, mut ty_of, dflags) = pd;
        let (impls, tent, tseg, spec_parent) = ip;
        let mut impl_trait = vec![NONE; ty_of.len()];
        for im in &impls {
            if im.def != NONE {
                ty_of[im.def as usize] = im.self_ty;
                impl_trait[im.def as usize] = im.trait_def;
            }
        }
        let (lang, lang_def, pred_first, pred_count, preds) = lp;
        let (assoc, fields, trait_fns, trait_tys) = mp;
        let _ = n_defs;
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
            impl_trait,
            tent,
            tseg,
            spec_parent,
            assoc,
            fields,
            lang_def,
            trait_fns,
            trait_tys,
            envs: Vec::new(),
            env_of: FxMap::default(),
        }
    }
}

type PerDef = (Vec<DefInfo>, Vec<u32>, Vec<u32>, Vec<u32>, Vec<u32>);

/// Per-def facts: generics counts, the declared type's node output, trait / assoc flags.
fn per_def(i: &In) -> PerDef {
    let n_defs = i.defs.len();
    let (head, size, gi, wpos, out, abits) = (i.head, i.size, i.gi, i.wpos, i.out, i.abits);
    let hflags = |n: u32| ast::flags_of(head[n as usize]);
    let mut defs = Vec::with_capacity(n_defs);
    let (mut gen_total, mut gen_own) = (vec![0u32; n_defs], vec![0u32; n_defs]);
    let (mut ty_of, mut dflags) = (vec![0u32; n_defs], vec![0u32; n_defs]);
    for def in i.defs {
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
            match i.defs[def.parent as usize].kind {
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
    (defs, gen_total, gen_own, ty_of, dflags)
}

type ImplPart = (Vec<ImplRec>, Vec<[u32; 3]>, Vec<[u32; 3]>, Vec<u32>);

/// Impl records and the sorted trait-impl index.
fn impl_tables(i: &In) -> ImplPart {
    let (r0, r1, abits) = (i.irec0, i.irec1, i.abits);
    let impls: Vec<ImplRec> = (0..i.n_impls)
        .map(|k| ImplRec {
            def: r0[k][0],
            trait_def: r0[k][1],
            self_ty: r0[k][2],
            flags: r0[k][3],
            simp: r1[k][0],
            tref: r1[k][1],
            node: r1[k][2],
            reservation: r1[k][2] != NONE && abits[r1[k][2] as usize] & (1 << attr::RESERVATION_IMPL) != 0,
        })
        .collect();
    let (tk, tv) = (i.tkeys, i.tvals);
    let tent: Vec<[u32; 3]> = (0..tk.len()).map(|j| [(tk[j] >> 32) as u32, tk[j] as u32, tv[j]]).collect();
    let tseg = (0..=i.defs.len()).map(|t| [i.trait_lo[t], i.trait_bl[t], i.trait_hi[t]]).collect();
    (impls, tent, tseg, i.spec_parent.to_vec())
}

type LangPart = (Vec<u8>, [u32; LANG.len()], Vec<u32>, Vec<u32>, Vec<Pred>);

/// Lang items and the predicate rows grouped by owner def.
fn lang_and_preds(i: &In) -> LangPart {
    let n_defs = i.defs.len();
    let dof = i.dof;
    let mut lang = vec![0u8; n_defs];
    let mut lang_def = [NONE; LANG.len()];
    for (node, &t) in i.lang_tok.iter().enumerate().take(i.n_nodes) {
        if t == NONE || dof[node] == NONE {
            continue;
        }
        let (a, b) = (i.tlo[t as usize] as usize + 1, i.thi[t as usize] as usize - 1);
        if let Some(k) = LANG.iter().position(|n| n.as_bytes() == &i.src[a..b]) {
            lang[dof[node] as usize] = k as u8 + 1;
            lang_def[k] = dof[node];
        }
    }
    let p0 = i.prow0;
    let mut order: Vec<(u32, u32)> = (0..i.n_rows)
        .filter_map(|r| (dof[p0[r][0] as usize] != NONE).then_some((dof[p0[r][0] as usize], r as u32)))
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
        preds.push(Pred { kind: r[1] & 0xFF, tags: (r[1] >> 8) & 0xFF, neg: (r[1] >> 16) & 1 != 0, a: r[2], b: r[3] });
    }
    (lang, lang_def, pred_first, pred_count, preds)
}

type Maps = (FxMap<(u32, u32), u32>, FxMap<u32, Vec<u32>>, FxMap<u32, Vec<u32>>, FxMap<u32, Vec<u32>>);

/// Associated items, struct fields, trait fns and types by parent.
fn maps(i: &In) -> Maps {
    let gi = i.gi;
    let mut assoc: FxMap<(u32, u32), u32> = FxMap::default();
    let mut fields: FxMap<u32, Vec<u32>> = FxMap::default();
    let mut trait_fns: FxMap<u32, Vec<u32>> = FxMap::default();
    let mut trait_tys: FxMap<u32, Vec<u32>> = FxMap::default();
    for def in i.defs {
        if def.parent == NONE {
            continue;
        }
        let pk_ = i.defs[def.parent as usize].kind;
        if matches!(def.kind, dk::ASSOC_FN | dk::ASSOC_TY | dk::ASSOC_CONST) && (pk_ == dk::TRAIT || pk_ == dk::IMPL) {
            let ns = if def.kind == dk::ASSOC_TY { NS_TYPE } else { NS_VALUE };
            assoc.insert((def.parent, ns | (def.name & 0x7FFF_FFFF)), def.id);
        }
        if def.kind == dk::ASSOC_FN && pk_ == dk::TRAIT {
            trait_fns.entry(def.parent).or_default().push(def.id);
        }
        // Own generics of the def (zero for a def without a node).
        let own = if def.node != NONE && (def.node as usize) < i.head.len() { gi[def.node as usize][0] } else { 0 };
        if def.kind == dk::ASSOC_TY && pk_ == dk::TRAIT && own == 0 {
            trait_tys.entry(def.parent).or_default().push(def.id);
        }
        if def.kind == dk::FIELD && matches!(pk_, dk::STRUCT | dk::UNION) {
            fields.entry(def.parent).or_default().push(def.id);
        }
    }
    (assoc, fields, trait_fns, trait_tys)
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

impl World {
    /// Impls declared inside a body whose trait is declared in that body too (`impl<I: Iterator + ?Sized>
    /// SpecAdvanceBy for I` in `Iterator::advance_by`): the header resolver does not see block-local names, so the
    /// index has them without a trait. The trait is found by name among the traits of the enclosing fns (a path of one
    /// segment, a trait without parameters of its own), and the trait-impl index is rebuilt (a stable sort by
    /// `trait << 32 | simp` like the index's radix sort, so the other entries keep their order).
    pub fn fix_body_impls(&mut self, d: &Dump<'_>, tcx: &mut super::tcx::Tcx) -> usize {
        use crate::index::iflag;
        let (head, size) = (d.c.parsed.ast.head.as_slice(), d.c.parsed.ast.size.as_slice());
        let mut fixed = 0;
        for k in 0..self.impls.len() {
            let r = self.impls[k];
            if r.flags & iflag::TRAIT == 0 || r.trait_def != NONE || r.node == NONE || r.self_ty == 0 {
                continue;
            }
            let node = r.node as usize;
            let (mut c, end) = (node + 1, node + size[node] as usize);
            let mut t0 = None;
            while c < end {
                if (ast::TY_PATH..=ast::TY_TYPEOF).contains(&ast::kind_of(head[c])) {
                    t0 = Some(c);
                    break;
                }
                c += size[c].max(1) as usize;
            }
            let Some(t0) = t0.filter(|&t| ast::kind_of(head[t]) == ast::TY_PATH) else { continue };
            let segs = d.children(t0 as u32);
            let [seg] = segs.as_slice() else { continue };
            if d.kind(*seg) != ast::PATH_SEG || !d.children(*seg).is_empty() {
                continue;
            }
            let name = d.payload(*seg);
            let mut o = self.parent(r.def);
            let mut found = None;
            while o != NONE && matches!(self.kind(o), dk::FN | dk::ASSOC_FN) && found.is_none() {
                found = d.defs.iter().find(|x| x.kind == dk::TRAIT && x.parent == o && x.name == name).map(|x| x.id);
                o = self.parent(o);
            }
            let Some(tr) = found.filter(|&t| self.gen_total[t as usize] == 1) else { continue };
            let im = &mut self.impls[k];
            im.trait_def = tr;
            im.tref = tcx.intern_list(&[r.self_ty]);
            fixed += 1;
        }
        if fixed > 0 {
            let mut keyed: Vec<(u64, u32)> = self
                .impls
                .iter()
                .enumerate()
                .filter(|(_, r)| r.flags & iflag::TRAIT != 0)
                .map(|(k, r)| (((r.trait_def as u64) << 32) | r.simp as u64, k as u32))
                .collect();
            keyed.sort_by_key(|x| x.0);
            self.tent = keyed.iter().map(|&(key, k)| [(key >> 32) as u32, key as u32, k]).collect();
            for s in self.tseg.iter_mut() {
                *s = [NONE, NONE, NONE];
            }
            for (j, e) in self.tent.iter().enumerate() {
                let Some(s) = self.tseg.get_mut(e[0] as usize) else { continue };
                if s[0] == NONE {
                    s[0] = j as u32;
                }
                if e[1] == u32::MAX && s[1] == NONE {
                    s[1] = j as u32;
                }
                s[2] = j as u32 + 1;
            }
        }
        fixed
    }
}
