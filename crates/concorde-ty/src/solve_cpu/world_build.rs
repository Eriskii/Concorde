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
            use concorde_cpu::trace::span;
            let a = sc.spawn(|| {
                let _s = span("SWorld: per_def");
                per_def(i)
            });
            let b = sc.spawn(|| {
                let _s = span("SWorld: impl_tables");
                impl_tables(i)
            });
            let c = sc.spawn(|| {
                let _s = span("SWorld: lang_and_preds");
                lang_and_preds(i)
            });
            let s = span("SWorld: maps");
            let m = maps(i);
            drop(s);
            let s = span("SWorld: discr_tys");
            let r = discr_tys(d);
            let cd = crate_deps(d);
            drop(s);
            (a.join().unwrap(), b.join().unwrap(), c.join().unwrap(), (m, r, cd))
        });
        let (defs, gen_total, gen_own, mut ty_of, dflags) = pd;
        let (impls, impl_krate, tent, tseg, spec_parent) = ip;
        let mut impl_trait = vec![NONE; ty_of.len()];
        for im in &impls {
            if im.def != NONE {
                ty_of[im.def as usize] = im.self_ty;
                impl_trait[im.def as usize] = im.trait_def;
            }
        }
        let (lang, lang_def, pred_first, pred_count, preds) = lp;
        let ((assoc, fields, trait_fns, trait_tys, trait_params), discr_ty, crate_deps) = mp;
        World {
            id: super::world::WorldId::default(),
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
            impl_krate,
            crate_deps,
            impl_trait,
            tent,
            tseg,
            spec_parent,
            assoc,
            fields,
            lang_def,
            trait_fns,
            trait_tys,
            trait_params,
            envs: Vec::new(),
            env_of: FxMap::default(),
            discr_ty,
        }
    }
}

/// Transitive crate reachability bitset per crate `c in 0..n_crates` (reflexive: `c` reaches `c`), from
/// `extern_prelude`, `macro_use`, and `specs[c].deps`.
fn crate_deps(d: &Dump<'_>) -> Vec<Vec<u64>> {
    let n = d.c.crates.len();
    if n == 0 {
        return Vec::new();
    }
    let words = n.div_ceil(64);
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (c, ci) in d.c.crates.iter().enumerate() {
        let mut push = |dep: usize| {
            if dep < n {
                adj[c].push(dep);
            }
        };
        ci.extern_prelude.iter().for_each(|&(_, dep)| push(dep as usize));
        ci.macro_use.iter().for_each(|&dep| push(dep as usize));
        if let Some(sp) = d.c.specs.get(c) {
            sp.deps.iter().for_each(|&(_, dep)| push(dep));
        }
    }
    let mut out = vec![vec![0u64; words]; n];
    let mut stack = Vec::new();
    for c in 0..n {
        let bits = &mut out[c];
        bits[c >> 6] |= 1u64 << (c & 63);
        stack.clear();
        stack.push(c);
        while let Some(u) = stack.pop() {
            for &v in &adj[u] {
                if (bits[v >> 6] >> (v & 63)) & 1 == 0 {
                    bits[v >> 6] |= 1u64 << (v & 63);
                    stack.push(v);
                }
            }
        }
    }
    out
}

/// The discriminant types of the enums with a `repr(int)` (`World::discr_ty`).
fn discr_tys(d: &Dump<'_>) -> FxMap<u32, u32> {
    let mut m = FxMap::default();
    for def in d.defs.iter().filter(|x| x.kind == dk::ENUM && x.node != NONE) {
        if let Some(t) = crate::dump::repr::repr_discr_ty(d, def.node) {
            m.insert(def.id, t);
        }
    }
    m
}

type PerDef = (Vec<DefInfo>, Vec<u32>, Vec<u32>, Vec<u32>, Vec<u32>);

/// Defs per piece of `per_def` and `lang_and_preds` on threads (the tables run beside the GPU's body paths: most cores
/// are idle; on one thread these two took 3-5 ms, much of it the page faults of their fresh vectors).
const PIECES: usize = 6;

/// Extra capacity on per-def and predicate tables so `prep::synth`'s opaque/async stand-in defs never trigger a 2x
/// reallocation of ~16 MB of `World` vectors on the serial tail.
const SYNTH_SLACK: usize = 4096;

fn vec_with_slack<T: Clone>(len: usize, val: T, slack: usize) -> Vec<T> {
    let mut v = Vec::with_capacity(len + slack);
    v.resize(len, val);
    v
}

/// Per-def facts: generics counts, the declared type's node output, trait / assoc flags. A def's slot is its id, which
/// is its index (else the defs are done on one thread).
fn per_def(i: &In) -> PerDef {
    let n_defs = i.defs.len();
    let in_order = i.defs.iter().enumerate().all(|(k, d)| d.id as usize == k);
    if !in_order {
        let mut defs = vec_with_slack(n_defs, DefInfo::default(), SYNTH_SLACK);
        let (mut gen_total, mut gen_own) =
            (vec_with_slack(n_defs, 0u32, SYNTH_SLACK), vec_with_slack(n_defs, 0u32, SYNTH_SLACK));
        let (mut ty_of, mut dflags) =
            (vec_with_slack(n_defs, 0u32, SYNTH_SLACK), vec_with_slack(n_defs, 0u32, SYNTH_SLACK));
        for (k, def) in i.defs.iter().enumerate() {
            let (info, gt, go, ty, df) = compute_def_row(i, def);
            defs[k] = info;
            let id = def.id as usize;
            (gen_total[id], gen_own[id], ty_of[id], dflags[id]) = (gt, go, ty, df);
        }
        return (defs, gen_total, gen_own, ty_of, dflags);
    }
    // Allocate uninitialized with slack and write every element in parallel across `PIECES` threads so page faults
    // happen in parallel instead of serially on the main thread.
    let mut defs: Vec<DefInfo> = Vec::with_capacity(n_defs + SYNTH_SLACK);
    let mut gen_total: Vec<u32> = Vec::with_capacity(n_defs + SYNTH_SLACK);
    let mut gen_own: Vec<u32> = Vec::with_capacity(n_defs + SYNTH_SLACK);
    let mut ty_of: Vec<u32> = Vec::with_capacity(n_defs + SYNTH_SLACK);
    let mut dflags: Vec<u32> = Vec::with_capacity(n_defs + SYNTH_SLACK);
    let per = n_defs.div_ceil(PIECES).max(1);
    std::thread::scope(|sc| {
        let mut rest = (
            &mut defs.spare_capacity_mut()[..n_defs],
            &mut gen_total.spare_capacity_mut()[..n_defs],
            &mut gen_own.spare_capacity_mut()[..n_defs],
            &mut ty_of.spare_capacity_mut()[..n_defs],
            &mut dflags.spare_capacity_mut()[..n_defs],
        );
        for p in 0..PIECES {
            let lo = (p * per).min(n_defs);
            let hi = ((p + 1) * per).min(n_defs);
            let take = if p + 1 == PIECES { rest.0.len() } else { hi - lo };
            let (d0, d1) = std::mem::take(&mut rest.0).split_at_mut(take);
            let (a0, a1) = std::mem::take(&mut rest.1).split_at_mut(take);
            let (b0, b1) = std::mem::take(&mut rest.2).split_at_mut(take);
            let (c0, c1) = std::mem::take(&mut rest.3).split_at_mut(take);
            let (e0, e1) = std::mem::take(&mut rest.4).split_at_mut(take);
            rest = (d1, a1, b1, c1, e1);
            let mut run = move || per_def_range_uninit(i, lo, hi, (d0, a0, b0, c0, e0));
            if p + 1 == PIECES {
                run();
            } else {
                sc.spawn(run);
            }
        }
    });
    // SAFETY: `per_def_range_uninit` unconditionally initializes every element in `0..n_defs`.
    unsafe {
        defs.set_len(n_defs);
        gen_total.set_len(n_defs);
        gen_own.set_len(n_defs);
        ty_of.set_len(n_defs);
        dflags.set_len(n_defs);
    }
    (defs, gen_total, gen_own, ty_of, dflags)
}

#[inline]
fn compute_def_row(i: &In, def: &Def) -> (DefInfo, u32, u32, u32, u32) {
    let info = DefInfo { kind: def.kind, parent: def.parent, name: def.name, node: def.node };
    if def.node == NONE || def.node as usize >= i.head.len() {
        return (info, 0, 0, 0, 0);
    }
    let (head, size, gi, wpos, out_ty, abits) = (i.head, i.size, i.gi, i.wpos, i.out, i.abits);
    let n = def.node;
    let go = gi[n as usize][0];
    let gt = gi[n as usize][2];
    let src = match def.kind {
        dk::FN | dk::ASSOC_FN => first_child(head, size, n, |k| k == ast::PARAMS),
        dk::TY_ALIAS | dk::ASSOC_TY | dk::FIELD | dk::CONST | dk::STATIC | dk::ASSOC_CONST => {
            first_child(head, size, n, |k| (ast::TY_PATH..=ast::TY_TYPEOF).contains(&k))
        }
        _ => NONE,
    };
    let mut ty = 0u32;
    if src != NONE {
        let w = wpos[src as usize];
        if w != NONE && out_ty[w as usize] != UNSET {
            ty = out_ty[w as usize];
        }
    }
    let mut df = 0u32;
    let f = ast::flags_of(head[n as usize]);
    if def.kind == dk::TRAIT {
        if f & ast::F_AUTO != 0 {
            df |= dyf::AUTO;
        }
        if abits[n as usize] & (1 << 11) != 0 {
            df |= dyf::COINDUCTIVE;
        }
    }
    if matches!(def.kind, dk::ASSOC_FN | dk::ASSOC_TY | dk::ASSOC_CONST) && def.parent != NONE {
        let has = match def.kind {
            dk::ASSOC_FN => f & ast::F_HAS_BODY != 0,
            dk::ASSOC_CONST => f & ast::F_HAS_INIT != 0,
            _ => f & ast::F_HAS_TYPE != 0,
        };
        if has {
            df |= dyf::HAS_VALUE;
        }
    }
    (info, gt, go, ty, df)
}

type PerDefUninit<'a> = (
    &'a mut [std::mem::MaybeUninit<DefInfo>],
    &'a mut [std::mem::MaybeUninit<u32>],
    &'a mut [std::mem::MaybeUninit<u32>],
    &'a mut [std::mem::MaybeUninit<u32>],
    &'a mut [std::mem::MaybeUninit<u32>],
);

/// `per_def` for defs `lo..hi` when ids equal indices (`in_order`): writes every element of each slice.
fn per_def_range_uninit(i: &In, lo: usize, hi: usize, out: PerDefUninit<'_>) {
    let (defs, gen_total, gen_own, ty_of, dflags) = out;
    for (k, def) in i.defs[lo..hi].iter().enumerate() {
        let (info, gt, go, ty, df) = compute_def_row(i, def);
        defs[k].write(info);
        gen_total[k].write(gt);
        gen_own[k].write(go);
        ty_of[k].write(ty);
        dflags[k].write(df);
    }
}

type ImplPart = (Vec<ImplRec>, Vec<u32>, Vec<[u32; 3]>, Vec<[u32; 3]>, Vec<u32>);

/// Impl records, their owning crates, and the sorted trait-impl index.
fn impl_tables(i: &In) -> ImplPart {
    let (r0, r1, abits, defs) = (i.irec0, i.irec1, i.abits, i.defs);
    let mut impls = Vec::with_capacity(i.n_impls);
    let mut impl_krate = Vec::with_capacity(i.n_impls);
    for k in 0..i.n_impls {
        let def = r0[k][0];
        let node = r1[k][2];
        impls.push(ImplRec {
            def,
            trait_def: r0[k][1],
            self_ty: r0[k][2],
            flags: r0[k][3],
            simp: r1[k][0],
            tref: r1[k][1],
            node,
            reservation: node != NONE && abits[node as usize] & (1 << attr::RESERVATION_IMPL) != 0,
        });
        impl_krate.push(defs.get(def as usize).map_or(NONE, |d| d.krate));
    }
    let (tk, tv) = (i.tkeys, i.tvals);
    let tent: Vec<[u32; 3]> = (0..tk.len()).map(|j| [(tk[j] >> 32) as u32, tk[j] as u32, tv[j]]).collect();
    let tseg = (0..=i.defs.len()).map(|t| [i.trait_lo[t], i.trait_bl[t], i.trait_hi[t]]).collect();
    (impls, impl_krate, tent, tseg, i.spec_parent.to_vec())
}

type LangPart = (Vec<u8>, super::world::LangDefs, Vec<u32>, Vec<u32>, Vec<Pred>);

/// Lang items and the predicate rows grouped by owner def.
fn lang_and_preds(i: &In) -> LangPart {
    let n_defs = i.defs.len();
    let dof = i.dof;
    let mut lang = vec_with_slack(n_defs, 0u8, SYNTH_SLACK);
    let mut lang_def = super::world::LangDefs([NONE; LANG.len()]);
    // Scan `defs` (~14x fewer than all arena nodes; `lang_tok` only matters on nodes with `dof[node] != NONE`).
    let n_nodes = i.n_nodes.min(i.lang_tok.len());
    let mut hits: Vec<(u32, u32, usize)> = Vec::new();
    for def in i.defs {
        let node = def.node as usize;
        if node >= n_nodes {
            continue;
        }
        let t = i.lang_tok[node];
        if t == NONE || dof[node] != def.id {
            continue;
        }
        let (a, b) = (i.tlo[t as usize] as usize + 1, i.thi[t as usize] as usize - 1);
        if let Some(k) = LANG.iter().position(|n| n.as_bytes() == &i.src[a..b]) {
            hits.push((def.node, def.id, k));
        }
    }
    // Apply in ascending node order (a later node wins, matching a node-order scan).
    hits.sort_unstable_by_key(|&(node, _, _)| node);
    for (_, def, k) in hits {
        lang[def as usize] = k as u8 + 1;
        lang_def[k] = def;
    }
    // O(N) counting sort by owner def, preserving ascending row order within each def.
    let p0 = i.prow0;
    let mut pred_count = vec_with_slack(n_defs, 0u32, SYNTH_SLACK);
    let mut total = 0usize;
    for r in &p0[..i.n_rows] {
        let def = dof[r[0] as usize];
        if def != NONE {
            pred_count[def as usize] += 1;
            total += 1;
        }
    }
    let mut pred_first = vec_with_slack(n_defs, 0u32, SYNTH_SLACK);
    let mut off = 0u32;
    for d in 0..n_defs {
        let c = pred_count[d];
        if c != 0 {
            pred_first[d] = off;
            off += c;
        }
    }
    let mut cursor = pred_first[..n_defs].to_vec();
    let mut preds: Vec<Pred> = Vec::with_capacity(total + SYNTH_SLACK * 4);
    let spare = &mut preds.spare_capacity_mut()[..total];
    for r in &p0[..i.n_rows] {
        let def = dof[r[0] as usize];
        if def != NONE {
            let dst = cursor[def as usize] as usize;
            cursor[def as usize] = (dst + 1) as u32;
            spare[dst].write(Pred {
                kind: r[1] & 0xFF,
                tags: (r[1] >> 8) & 0xFF,
                neg: (r[1] >> 16) & 1 != 0,
                a: r[2],
                b: r[3],
            });
        }
    }
    // SAFETY: `pred_count` and `pred_first` were computed from the exact same `p0[..i.n_rows]` filter, so every index
    // in `0..total` is written exactly once.
    unsafe { preds.set_len(total) };
    (lang, lang_def, pred_first, pred_count, preds)
}

type Maps =
    (FxMap<(u32, u32), u32>, FxMap<u32, Vec<u32>>, FxMap<u32, Vec<u32>>, FxMap<u32, Vec<u32>>, FxMap<u32, Vec<u32>>);

/// Associated items, fields (of structs, unions and variants; an enum's are its variants), trait fns, types and
/// parameters by parent.
fn maps(i: &In) -> Maps {
    let nd = i.defs.len();
    std::thread::scope(|sc| {
        let assoc_h = sc.spawn(|| {
            let mut assoc: FxMap<(u32, u32), u32> = FxMap::default();
            assoc.reserve(nd / 3);
            for def in i.defs {
                if def.parent == NONE {
                    continue;
                }
                if matches!(def.kind, dk::ASSOC_FN | dk::ASSOC_TY | dk::ASSOC_CONST) {
                    let pk_ = i.defs[def.parent as usize].kind;
                    if pk_ == dk::TRAIT || pk_ == dk::IMPL {
                        let ns = if def.kind == dk::ASSOC_TY { NS_TYPE } else { NS_VALUE };
                        assoc.insert((def.parent, ns | (def.name & 0x7FFF_FFFF)), def.id);
                    }
                }
            }
            assoc
        });
        let gi = i.gi;
        let head_len = i.head.len();
        let mut fields: FxMap<u32, Vec<u32>> = FxMap::with_capacity_and_hasher(nd / 8, Default::default());
        let mut trait_fns: FxMap<u32, Vec<u32>> = FxMap::with_capacity_and_hasher(nd / 32, Default::default());
        let mut trait_tys: FxMap<u32, Vec<u32>> = FxMap::with_capacity_and_hasher(nd / 64, Default::default());
        let mut trait_params: FxMap<u32, Vec<u32>> = FxMap::with_capacity_and_hasher(nd / 64, Default::default());
        // Coalesce contiguous runs of fields/variants sharing the same parent (AST-ordered `defs`) into one map probe.
        let mut run_parent = NONE;
        let mut run_ids: Vec<u32> = Vec::new();
        let flush_fields = |fields: &mut FxMap<u32, Vec<u32>>, rp: &mut u32, rids: &mut Vec<u32>| {
            if *rp != NONE {
                match fields.entry(*rp) {
                    std::collections::hash_map::Entry::Vacant(v) => {
                        v.insert(std::mem::take(rids));
                    }
                    std::collections::hash_map::Entry::Occupied(mut o) => {
                        o.get_mut().extend_from_slice(rids);
                        rids.clear();
                    }
                }
                *rp = NONE;
            }
        };
        for def in i.defs {
            if def.parent == NONE {
                continue;
            }
            let pk_ = i.defs[def.parent as usize].kind;
            match (def.kind, pk_) {
                (dk::FIELD, dk::STRUCT | dk::UNION | dk::VARIANT) | (dk::VARIANT, dk::ENUM) => {
                    if def.parent != run_parent {
                        flush_fields(&mut fields, &mut run_parent, &mut run_ids);
                        run_parent = def.parent;
                    }
                    run_ids.push(def.id);
                }
                (dk::ASSOC_FN, dk::TRAIT) => trait_fns.entry(def.parent).or_default().push(def.id),
                (dk::ASSOC_TY, dk::TRAIT)
                    if def.node == NONE || (def.node as usize) >= head_len || gi[def.node as usize][0] == 0 =>
                {
                    trait_tys.entry(def.parent).or_default().push(def.id);
                }
                (dk::TY_PARAM | dk::CONST_PARAM, dk::TRAIT) => {
                    trait_params.entry(def.parent).or_default().push(def.id);
                }
                _ => {}
            }
        }
        flush_fields(&mut fields, &mut run_parent, &mut run_ids);
        (assoc_h.join().unwrap(), fields, trait_fns, trait_tys, trait_params)
    })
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
