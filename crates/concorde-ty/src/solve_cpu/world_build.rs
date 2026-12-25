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
    payload: &'a [u32],
    tok_lo: &'a [u32],
    tok_hi: &'a [u32],
    sym_lo: &'a [u32],
    sym_hi: &'a [u32],
    n_lex_symbols: usize,
    crate_sym_names: &'a [String],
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
            payload: d.c.parsed.ast.payload.as_slice(),
            tok_lo: d.c.parsed.ast.tok_lo.as_slice(),
            tok_hi: d.c.parsed.ast.tok_hi.as_slice(),
            sym_lo: d.c.parsed.lex.sym_lo.as_slice(),
            sym_hi: d.c.parsed.lex.sym_hi.as_slice(),
            n_lex_symbols: d.c.n_lex_symbols,
            crate_sym_names: &d.c.crate_sym_names,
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
        // Independent passes over the buffers run on scoped threads when `cpu_threads >= 3`; when `cpu_threads <= 2`
        // (concurrent Cargo `build.rs` workers where `prepare_world` already fills both cores with `world` + `aux`),
        // run inline to avoid nested oversubscription; `ty_of` gets impl self types after.
        let cpu_threads = concorde_cpu::Capabilities::global().cpu_threads;
        let (pd, ip, lp, dc, m) = if cpu_threads <= 2 {
            let (dc, m) = maps_and_discr_inline(i);
            (per_def(i), impl_tables(i), lang_and_preds(i), dc, m)
        } else {
            std::thread::scope(|sc| {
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
                let e = sc.spawn(|| {
                    let _s = span("SWorld: discr_tys");
                    discr_tys_fast(i)
                });
                let s = span("SWorld: maps");
                let m = maps(i);
                drop(s);
                (a.join().unwrap(), b.join().unwrap(), c.join().unwrap(), e.join().unwrap(), m)
            })
        };
        let (defs, gen_total, gen_own, mut ty_of, dflags) = pd;
        let (impls, impl_krate, impl_trait, tent, tseg, spec_parent) = ip;
        for im in &impls {
            if im.def != NONE {
                ty_of[im.def as usize] = im.self_ty;
            }
        }
        let (lang, lang_def, pred_first, pred_count, preds) = lp;
        let (mut discr_ty, cfg_enums) = dc;
        for (id, node) in cfg_enums {
            if let Some(t) = crate::dump::repr::repr_discr_ty(d, node) {
                discr_ty.insert(id, t);
            }
        }
        let crate_deps = crate_deps(d);
        let (assoc, fields, trait_fns, trait_tys, trait_params) = m;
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
            envs_tag: (0, 0),
            discr_ty,
            fn_ptr_impls: std::sync::OnceLock::new(),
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

/// The discriminant types of the enums with a `repr(int)` (`World::discr_ty`), plus `(def_id, node)` for the rare
/// enums carrying `#[cfg_attr(..)]` that need full `eval_pred` on the calling thread.
fn discr_tys_fast(i: &In) -> (FxMap<u32, u32>, Vec<(u32, u32)>) {
    let mut m = FxMap::default();
    let mut cfg_enums = Vec::new();
    for def in i.defs.iter().filter(|x| x.kind == dk::ENUM && x.node != NONE) {
        match crate::dump::repr::repr_discr_ty_fast(
            i.head,
            i.size,
            i.payload,
            i.tok_lo,
            i.tok_hi,
            i.tlo,
            i.thi,
            i.src,
            i.n_lex_symbols,
            i.sym_lo,
            i.sym_hi,
            i.crate_sym_names,
            def.node,
        ) {
            Ok(Some(t)) => {
                m.insert(def.id, t);
            }
            Ok(None) => {}
            Err(()) => cfg_enums.push((def.id, def.node)),
        }
    }
    (m, cfg_enums)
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
    // Allocate uninitialized with slack and write every element across `pieces` threads (clamped to `cpu_threads`)
    // so page faults happen in parallel on multi-core builds without oversubscribing concurrent `build.rs` procs.
    let mut defs: Vec<DefInfo> = Vec::with_capacity(n_defs + SYNTH_SLACK);
    let mut gen_total: Vec<u32> = Vec::with_capacity(n_defs + SYNTH_SLACK);
    let mut gen_own: Vec<u32> = Vec::with_capacity(n_defs + SYNTH_SLACK);
    let mut ty_of: Vec<u32> = Vec::with_capacity(n_defs + SYNTH_SLACK);
    let mut dflags: Vec<u32> = Vec::with_capacity(n_defs + SYNTH_SLACK);
    let cpu_threads = concorde_cpu::Capabilities::global().cpu_threads;
    let pieces = if cpu_threads <= 2 { 1 } else { cpu_threads.clamp(1, PIECES) };
    if pieces == 1 || n_defs < 4096 {
        per_def_range_uninit(
            i,
            0,
            n_defs,
            (
                &mut defs.spare_capacity_mut()[..n_defs],
                &mut gen_total.spare_capacity_mut()[..n_defs],
                &mut gen_own.spare_capacity_mut()[..n_defs],
                &mut ty_of.spare_capacity_mut()[..n_defs],
                &mut dflags.spare_capacity_mut()[..n_defs],
            ),
        );
    } else {
        let per = n_defs.div_ceil(pieces).max(1);
        std::thread::scope(|sc| {
            let mut rest = (
                &mut defs.spare_capacity_mut()[..n_defs],
                &mut gen_total.spare_capacity_mut()[..n_defs],
                &mut gen_own.spare_capacity_mut()[..n_defs],
                &mut ty_of.spare_capacity_mut()[..n_defs],
                &mut dflags.spare_capacity_mut()[..n_defs],
            );
            for p in 0..pieces {
                let lo = (p * per).min(n_defs);
                let hi = ((p + 1) * per).min(n_defs);
                let take = if p + 1 == pieces { rest.0.len() } else { hi - lo };
                let (d0, d1) = std::mem::take(&mut rest.0).split_at_mut(take);
                let (a0, a1) = std::mem::take(&mut rest.1).split_at_mut(take);
                let (b0, b1) = std::mem::take(&mut rest.2).split_at_mut(take);
                let (c0, c1) = std::mem::take(&mut rest.3).split_at_mut(take);
                let (e0, e1) = std::mem::take(&mut rest.4).split_at_mut(take);
                rest = (d1, a1, b1, c1, e1);
                let mut run = move || per_def_range_uninit(i, lo, hi, (d0, a0, b0, c0, e0));
                if p + 1 == pieces {
                    run();
                } else {
                    sc.spawn(run);
                }
            }
        });
    }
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

type ImplPart = (Vec<ImplRec>, Vec<u32>, Vec<u32>, Vec<[u32; 3]>, Vec<[u32; 3]>, Vec<u32>);

/// Impl records, their owning crates, per-def `impl_trait` table, and the sorted trait-impl index.
fn impl_tables(i: &In) -> ImplPart {
    let (r0, r1, abits, defs) = (i.irec0, i.irec1, i.abits, i.defs);
    let build_impls = || {
        let mut impls = Vec::with_capacity(i.n_impls);
        let mut impl_krate = Vec::with_capacity(i.n_impls);
        let mut impl_trait = vec![NONE; defs.len()];
        for k in 0..i.n_impls {
            let def = r0[k][0];
            let trait_def = r0[k][1];
            let node = r1[k][2];
            if def != NONE {
                impl_trait[def as usize] = trait_def;
            }
            impls.push(ImplRec {
                def,
                trait_def,
                self_ty: r0[k][2],
                flags: r0[k][3],
                simp: r1[k][0],
                tref: r1[k][1],
                node,
                reservation: node != NONE && abits[node as usize] & (1 << attr::RESERVATION_IMPL) != 0,
            });
            impl_krate.push(defs.get(def as usize).map_or(NONE, |d| d.krate));
        }
        (impls, impl_krate, impl_trait)
    };
    let build_segs = || {
        let (tk, tv) = (i.tkeys, i.tvals);
        let tent: Vec<[u32; 3]> =
            tk.iter().zip(tv).map(|(&k, &v)| [(k >> 32) as u32, k as u32, v]).collect();
        let n = defs.len() + 1;
        let tseg: Vec<[u32; 3]> = i.trait_lo[..n]
            .iter()
            .zip(&i.trait_bl[..n])
            .zip(&i.trait_hi[..n])
            .map(|((&lo, &bl), &hi)| [lo, bl, hi])
            .collect();
        (tent, tseg, i.spec_parent.to_vec())
    };
    let cpu_threads = concorde_cpu::Capabilities::global().cpu_threads;
    let ((impls, impl_krate, impl_trait), (tent, tseg, spec_parent)) =
        if cpu_threads >= 3 && defs.len() >= 16_384 {
            std::thread::scope(|sc| {
                let segs_h = sc.spawn(build_segs);
                let imp = build_impls();
                (imp, segs_h.join().unwrap())
            })
        } else {
            (build_impls(), build_segs())
        };
    (impls, impl_krate, impl_trait, tent, tseg, spec_parent)
}

type LangPart = (Vec<u8>, super::world::LangDefs, Vec<u32>, Vec<u32>, Vec<Pred>);

/// Lang items and the predicate rows grouped by owner def.
fn lang_and_preds(i: &In) -> LangPart {
    let n_defs = i.defs.len();
    let dof = i.dof;
    let build_lang = || {
        let mut lang = vec_with_slack(n_defs, 0u8, SYNTH_SLACK);
        let mut lang_def = super::world::LangDefs([NONE; LANG.len()]);
        // Scan only def kinds that can carry any solver `LANG` item (all 45 entries are traits, structs, or assoc
        // types; keep enums/unions/aliases too), skipping >90% of defs before random DRAM probes into `i.lang_tok`.
        let n_nodes = i.n_nodes.min(i.lang_tok.len());
        let mut hits: Vec<(u32, u32, usize)> = Vec::new();
        for def in i.defs {
            if !matches!(def.kind, dk::TRAIT | dk::STRUCT | dk::ASSOC_TY | dk::ENUM | dk::UNION | dk::TY_ALIAS) {
                continue;
            }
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
        (lang, lang_def)
    };
    let build_preds = || {
        // O(N) counting sort by owner def, preserving ascending row order within each def.
        // Cache `dof[r[0]]` in a compact sequential `row_defs` buffer during pass 1 to avoid a second sweep of random
        // DRAM probes into the 40-80 MB `dof` table during pass 2.
        let p0 = &i.prow0[..i.n_rows];
        let mut pred_count = vec_with_slack(n_defs, 0u32, SYNTH_SLACK);
        let mut row_defs = Vec::with_capacity(p0.len());
        let mut total = 0usize;
        for r in p0 {
            let def = dof[r[0] as usize];
            row_defs.push(def);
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
        let mut preds: Vec<Pred> = Vec::with_capacity(total + SYNTH_SLACK * 4);
        let spare = &mut preds.spare_capacity_mut()[..total];
        // Scatter in-place using `pred_first` as write cursor, then restore `pred_first[d] -= pred_count[d]`.
        for (r, &def) in p0.iter().zip(&row_defs) {
            if def != NONE {
                let dst = pred_first[def as usize] as usize;
                pred_first[def as usize] = (dst + 1) as u32;
                spare[dst].write(Pred {
                    kind: r[1] & 0xFF,
                    tags: (r[1] >> 8) & 0xFF,
                    neg: (r[1] >> 16) & 1 != 0,
                    a: r[2],
                    b: r[3],
                });
            }
        }
        for d in 0..n_defs {
            let c = pred_count[d];
            if c != 0 {
                pred_first[d] -= c;
            }
        }
        // SAFETY: `pred_count` and `pred_first` were computed from the exact same `p0` filter, so every index in
        // `0..total` is written exactly once.
        unsafe { preds.set_len(total) };
        (pred_first, pred_count, preds)
    };
    let ((lang, lang_def), (pred_first, pred_count, preds)) =
        if concorde_cpu::Capabilities::global().cpu_threads >= 3 && n_defs >= 16_384 {
            std::thread::scope(|sc| {
                let h_lang = sc.spawn(build_lang);
                let pr = build_preds();
                (h_lang.join().unwrap(), pr)
            })
        } else {
            (build_lang(), build_preds())
        };
    (lang, lang_def, pred_first, pred_count, preds)
}

type Maps =
    (FxMap<(u32, u32), u32>, FxMap<u32, Vec<u32>>, FxMap<u32, Vec<u32>>, FxMap<u32, Vec<u32>>, FxMap<u32, Vec<u32>>);

/// Associated items, fields (of structs, unions and variants; an enum's are its variants), trait fns, types and
/// parameters by parent.
fn maps(i: &In) -> Maps {
    let nd = i.defs.len();
    let build_assoc = || {
        let mut assoc: FxMap<(u32, u32), u32> = FxMap::default();
        assoc.reserve(nd / 3);
        let (mut last_p, mut last_ok) = (NONE, false);
        for def in i.defs {
            if def.parent == NONE {
                continue;
            }
            if matches!(def.kind, dk::ASSOC_FN | dk::ASSOC_TY | dk::ASSOC_CONST) {
                if def.parent != last_p {
                    last_p = def.parent;
                    let pk_ = i.defs[last_p as usize].kind;
                    last_ok = pk_ == dk::TRAIT || pk_ == dk::IMPL;
                }
                if last_ok {
                    let ns = if def.kind == dk::ASSOC_TY { NS_TYPE } else { NS_VALUE };
                    assoc.insert((def.parent, ns | (def.name & 0x7FFF_FFFF)), def.id);
                }
            }
        }
        assoc
    };
    let build_other = || {
        let gi = i.gi;
        let head_len = i.head.len();
        let mut fields: FxMap<u32, Vec<u32>> = FxMap::with_capacity_and_hasher(nd / 8, Default::default());
        let mut trait_fns: FxMap<u32, Vec<u32>> = FxMap::with_capacity_and_hasher(nd / 32, Default::default());
        let mut trait_tys: FxMap<u32, Vec<u32>> = FxMap::with_capacity_and_hasher(nd / 64, Default::default());
        let mut trait_params: FxMap<u32, Vec<u32>> = FxMap::with_capacity_and_hasher(nd / 64, Default::default());
        // Coalesce contiguous runs sharing the same parent (AST-ordered `defs`) into one map probe.
        let flush_run = |map: &mut FxMap<u32, Vec<u32>>, rp: &mut u32, rids: &mut Vec<u32>| {
            if *rp != NONE {
                match map.entry(*rp) {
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
        let (mut fld_p, mut fld_ids) = (NONE, Vec::new());
        let (mut tfn_p, mut tfn_ids) = (NONE, Vec::new());
        let (mut tty_p, mut tty_ids) = (NONE, Vec::new());
        let (mut tpar_p, mut tpar_ids) = (NONE, Vec::new());
        let (mut last_p, mut last_pk) = (NONE, 0u32);
        for def in i.defs {
            if def.parent == NONE {
                continue;
            }
            if def.parent != last_p {
                last_p = def.parent;
                last_pk = i.defs[last_p as usize].kind;
            }
            match (def.kind, last_pk) {
                (dk::FIELD, dk::STRUCT | dk::UNION | dk::VARIANT) | (dk::VARIANT, dk::ENUM) => {
                    if def.parent != fld_p {
                        flush_run(&mut fields, &mut fld_p, &mut fld_ids);
                        fld_p = def.parent;
                    }
                    fld_ids.push(def.id);
                }
                (dk::ASSOC_FN, dk::TRAIT) => {
                    if def.parent != tfn_p {
                        flush_run(&mut trait_fns, &mut tfn_p, &mut tfn_ids);
                        tfn_p = def.parent;
                    }
                    tfn_ids.push(def.id);
                }
                (dk::ASSOC_TY, dk::TRAIT)
                    if def.node == NONE || (def.node as usize) >= head_len || gi[def.node as usize][0] == 0 =>
                {
                    if def.parent != tty_p {
                        flush_run(&mut trait_tys, &mut tty_p, &mut tty_ids);
                        tty_p = def.parent;
                    }
                    tty_ids.push(def.id);
                }
                (dk::TY_PARAM | dk::CONST_PARAM, dk::TRAIT) => {
                    if def.parent != tpar_p {
                        flush_run(&mut trait_params, &mut tpar_p, &mut tpar_ids);
                        tpar_p = def.parent;
                    }
                    tpar_ids.push(def.id);
                }
                _ => {}
            }
        }
        flush_run(&mut fields, &mut fld_p, &mut fld_ids);
        flush_run(&mut trait_fns, &mut tfn_p, &mut tfn_ids);
        flush_run(&mut trait_tys, &mut tty_p, &mut tty_ids);
        flush_run(&mut trait_params, &mut tpar_p, &mut tpar_ids);
        (fields, trait_fns, trait_tys, trait_params)
    };
    if concorde_cpu::Capabilities::global().cpu_threads >= 3 && nd >= 4096 {
        std::thread::scope(|sc| {
            let assoc_h = sc.spawn(build_assoc);
            let (fields, trait_fns, trait_tys, trait_params) = build_other();
            (assoc_h.join().unwrap(), fields, trait_fns, trait_tys, trait_params)
        })
    } else {
        let assoc = build_assoc();
        let (fields, trait_fns, trait_tys, trait_params) = build_other();
        (assoc, fields, trait_fns, trait_tys, trait_params)
    }
}

/// Single-pass fused version of `discr_tys_fast` + `build_assoc` + `build_other` for `cpu_threads <= 2`
/// (concurrent Cargo `build.rs` workers), cutting `SWorld::build` from 5 full sweeps over `i.defs` to 3 while sharing
/// the `(last_p, last_pk)` parent lookup across `assoc` and trait/field tables.
fn maps_and_discr_inline(i: &In) -> ((FxMap<u32, u32>, Vec<(u32, u32)>), Maps) {
    let nd = i.defs.len();
    let gi = i.gi;
    let head_len = i.head.len();
    let mut discr_ty: FxMap<u32, u32> = FxMap::default();
    let mut cfg_enums: Vec<(u32, u32)> = Vec::new();
    let mut assoc: FxMap<(u32, u32), u32> = FxMap::with_capacity_and_hasher(nd / 3, Default::default());
    let mut fields: FxMap<u32, Vec<u32>> = FxMap::with_capacity_and_hasher(nd / 8, Default::default());
    let mut trait_fns: FxMap<u32, Vec<u32>> = FxMap::with_capacity_and_hasher(nd / 32, Default::default());
    let mut trait_tys: FxMap<u32, Vec<u32>> = FxMap::with_capacity_and_hasher(nd / 64, Default::default());
    let mut trait_params: FxMap<u32, Vec<u32>> = FxMap::with_capacity_and_hasher(nd / 64, Default::default());
    let flush_run = |map: &mut FxMap<u32, Vec<u32>>, rp: &mut u32, rids: &mut Vec<u32>| {
        if *rp != NONE {
            match map.entry(*rp) {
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
    let (mut fld_p, mut fld_ids) = (NONE, Vec::new());
    let (mut tfn_p, mut tfn_ids) = (NONE, Vec::new());
    let (mut tty_p, mut tty_ids) = (NONE, Vec::new());
    let (mut tpar_p, mut tpar_ids) = (NONE, Vec::new());
    let (mut last_p, mut last_pk) = (NONE, 0u32);
    for def in i.defs {
        if def.kind == dk::ENUM && def.node != NONE {
            match crate::dump::repr::repr_discr_ty_fast(
                i.head,
                i.size,
                i.payload,
                i.tok_lo,
                i.tok_hi,
                i.tlo,
                i.thi,
                i.src,
                i.n_lex_symbols,
                i.sym_lo,
                i.sym_hi,
                i.crate_sym_names,
                def.node,
            ) {
                Ok(Some(t)) => {
                    discr_ty.insert(def.id, t);
                }
                Ok(None) => {}
                Err(()) => cfg_enums.push((def.id, def.node)),
            }
            continue;
        }
        if def.parent == NONE {
            continue;
        }
        if def.parent != last_p {
            last_p = def.parent;
            last_pk = i.defs[last_p as usize].kind;
        }
        match def.kind {
            dk::ASSOC_FN => {
                if last_pk == dk::TRAIT {
                    assoc.insert((def.parent, NS_VALUE | (def.name & 0x7FFF_FFFF)), def.id);
                    if def.parent != tfn_p {
                        flush_run(&mut trait_fns, &mut tfn_p, &mut tfn_ids);
                        tfn_p = def.parent;
                    }
                    tfn_ids.push(def.id);
                } else if last_pk == dk::IMPL {
                    assoc.insert((def.parent, NS_VALUE | (def.name & 0x7FFF_FFFF)), def.id);
                }
            }
            dk::ASSOC_TY => {
                if last_pk == dk::TRAIT {
                    assoc.insert((def.parent, NS_TYPE | (def.name & 0x7FFF_FFFF)), def.id);
                    if def.node == NONE || (def.node as usize) >= head_len || gi[def.node as usize][0] == 0 {
                        if def.parent != tty_p {
                            flush_run(&mut trait_tys, &mut tty_p, &mut tty_ids);
                            tty_p = def.parent;
                        }
                        tty_ids.push(def.id);
                    }
                } else if last_pk == dk::IMPL {
                    assoc.insert((def.parent, NS_TYPE | (def.name & 0x7FFF_FFFF)), def.id);
                }
            }
            dk::ASSOC_CONST => {
                if last_pk == dk::TRAIT || last_pk == dk::IMPL {
                    assoc.insert((def.parent, NS_VALUE | (def.name & 0x7FFF_FFFF)), def.id);
                }
            }
            dk::FIELD if matches!(last_pk, dk::STRUCT | dk::UNION | dk::VARIANT) => {
                if def.parent != fld_p {
                    flush_run(&mut fields, &mut fld_p, &mut fld_ids);
                    fld_p = def.parent;
                }
                fld_ids.push(def.id);
            }
            dk::VARIANT if last_pk == dk::ENUM => {
                if def.parent != fld_p {
                    flush_run(&mut fields, &mut fld_p, &mut fld_ids);
                    fld_p = def.parent;
                }
                fld_ids.push(def.id);
            }
            dk::TY_PARAM | dk::CONST_PARAM if last_pk == dk::TRAIT => {
                if def.parent != tpar_p {
                    flush_run(&mut trait_params, &mut tpar_p, &mut tpar_ids);
                    tpar_p = def.parent;
                }
                tpar_ids.push(def.id);
            }
            _ => {}
        }
    }
    flush_run(&mut fields, &mut fld_p, &mut fld_ids);
    flush_run(&mut trait_fns, &mut tfn_p, &mut tfn_ids);
    flush_run(&mut trait_tys, &mut tty_p, &mut tty_ids);
    flush_run(&mut trait_params, &mut tpar_p, &mut tpar_ids);
    ((discr_ty, cfg_enums), (assoc, fields, trait_fns, trait_tys, trait_params))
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
