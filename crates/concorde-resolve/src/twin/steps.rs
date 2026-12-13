//! What each thread of the resolver's kernels charges its fuel in time (`consts::cap`), counted on the CPU: the loops
//! of the header kernels mirrored over the tables of a resolution (`cpu::CpuResult::to_resolved`, so nothing runs on
//! the GPU), with the twin's lookups and their meters, and the body twins' meters (`Meter::total`). The caps and pools
//! in `consts` come from these numbers (`FORMAT.md`, "Fuel"). As in the kernels, loops with a small constant bound
//! are part of the step that runs them. The rounds of the import fixpoint are measured once per import, as its
//! resolution on the final tables (every namespace looked up): the most a thread of a round takes, and, times the
//! rounds of a command buffer, a bound on what they take together.

use super::bodies::{Arena, is_def_kind, kk};
use super::header::{H, lb};
use super::look::{LK_ABSENT, LK_FOUND, Tab, walk_prefix};
use super::paths::{PATH_MAX_SEGS, def_of_node0, resolve_qself, resolve_segs, seg_word};
use super::{Meter, body_count, body_paths, head_count, head_paths};
use crate::consts::{NONE, NS_TYPE, PUBLIC, cap, dk, fuel, imp, seg, slot};
use crate::input::ResolveInput;
use crate::tables::Resolved;
use concorde_gpu::Len;
use concorde_syntax::ast as k;

/// The steps of one kernel's threads: the most one took, all together, and what they took of the pool (each thread
/// prepays in runs that double up to `cap::CHUNK`, `safety::prepaid`).
#[derive(Clone, Copy, Debug, Default)]
pub struct Steps {
    pub threads: u64,
    pub max: u64,
    /// The thread that took the most (its index in the order counted).
    pub at: u64,
    pub total: u64,
    pub pool: u64,
}

impl Steps {
    pub fn add(&mut self, s: u64) {
        if s > self.max {
            (self.max, self.at) = (s, self.threads);
        }
        self.threads += 1;
        self.total += s;
        self.pool += concorde_gpu::safety::prepaid(s, cap::CHUNK, u64::MAX);
    }
}

/// The steps of the header kernels' threads on the tables of `r` (a resolution of `input`, `a` its arena).
pub fn header_steps(r: &Resolved, input: &ResolveInput, a: &Arena<'_>) -> Vec<(&'static str, Steps)> {
    let nd = r.n(slot::DEFS);
    let n_ext = r.params.n_ext as usize;
    let h = H {
        a,
        dead: input.dead.map(|d| d.as_slice()),
        crates: &r.crates.as_slice()[..r.n_crates],
        dnode: &r.dnode.as_slice()[..nd],
        d0: &r.d0.as_slice()[..nd],
        d1: &r.d1.as_slice()[..nd],
        cinfo: r.cinfo.as_slice(),
        croot: r.croot.as_slice(),
        mf_file: &r.mf_file.as_slice()[..input.mod_files.len()],
        mf_decl: &r.mf_decl.as_slice()[..input.mod_files.len()],
        ext_key: &r.ext_key.as_slice()[..n_ext],
    };
    let nc = r.n_crates as u64;
    let n_nodes = match input.arena.n_nodes {
        Len::Host(n) => n,
        _ => a.head.len(),
    };
    let mut out: Vec<(&'static str, Steps)> = Vec::new();
    let mut st = |name: &'static str| {
        out.push((name, Steps::default()));
        out.len() - 1
    };
    let (i_sel, i_cls, i_sc, i_par, i_mod, i_root, i_vis, i_ent, i_cnt, i_emit, i_syn, i_rnd, i_pth) = (
        st("res_sel_count/emit"),
        st("res_classify"),
        st("res_def_scatter"),
        st("res_def_parent"),
        st("res_def_module"),
        st("res_croot"),
        st("res_def_vis"),
        st("res_ent_items"),
        st("res_imp_count"),
        st("res_imp_emit"),
        st("res_synth_entries"),
        st("res_import_round"),
        st("res_paths"),
    );
    let mut s = vec![Steps::default(); out.len()];

    // Select: four nodes a thread, each item or path node walking up to the root when there are dead nodes.
    for t in 0..n_nodes.div_ceil(4) {
        let mut x = 0;
        for i in (4 * t..(4 * t + 4).min(n_nodes)).map(|i| i as u32) {
            let path = h.kind(i) == kk(k::TY_PATH) || h.kind(i) == kk(k::TRAIT_BOUND);
            if let Some(dead) = h.dead.filter(|_| path || h.is_item_node(i)) {
                let mut n = i;
                loop {
                    x += 1;
                    if dead[n as usize] != 0 || a.parent[n as usize] == NONE {
                        break;
                    }
                    n = a.parent[n as usize];
                }
            }
        }
        s[i_sel].add(x);
    }
    // Classify, scatter, entries: one thread per item node.
    for i in (0..n_nodes as u32).filter(|&i| h.is_item_node(i)) {
        let kd = h.kind(i);
        let mut x = if kd == kk(k::FILE) { nc } else { 0 };
        let (pn, sa) = if kd == kk(k::FILE) { (NONE, 0) } else { h.def_ancestor(i) };
        x += sa;
        let mut ek = if pn == NONE { 0 } else { h.kind(pn) };
        if ek == kk(k::EXTERN_BLOCK) && [k::FN, k::STATIC, k::TYPE_ALIAS].iter().any(|&q| kk(q) == kd) {
            let (en, sb) = h.def_ancestor(pn);
            x += sb;
            ek = if en == NONE { 0 } else { h.kind(en) };
        }
        let ctx1 = ek == kk(k::MOD) || ek == kk(k::FILE);
        if kd == kk(k::MACRO_RULES) && ctx1 {
            x += h.attrs(i);
        }
        if kd == kk(k::EXTERN_CRATE) {
            x += h.find_child(i, kk(k::NAME)).1;
        }
        s[i_cls].add(x);
        let root = kd == kk(k::FILE) && h.crates.iter().any(|c| c[0] == i);
        let is_def = if kd == kk(k::FILE) { root } else { kd != kk(k::USE_TREE) && is_def_kind(kd) };
        if !is_def {
            continue;
        }
        let mut x = h.crate_of_node(i);
        if kd == kk(k::EXTERN_CRATE) {
            x += h.find_child(i, kk(k::NAME)).1;
        }
        if kd != kk(k::FILE) {
            x += h.attrs(i);
        }
        s[i_sc].add(x);
        // Entries: an extern crate's target, the fields of a tuple struct's constructor (module level only).
        let d = h.def_of_node(i).0;
        if d == NONE || !ctx1 {
            continue;
        }
        let mut x = 0;
        if kd == kk(k::EXTERN_CRATE) {
            x += h.ext_lookup(h.d1[d as usize][2], a.payload[i as usize]);
        }
        if kd == kk(k::STRUCT) && a.flags(i) & k::F_NAMED == 0 {
            let (fields, sf) = h.find_child(i, kk(k::FIELDS));
            x += sf;
            let module = h.d1[d as usize][0];
            let mut cv = h.node_vis(i, module).0;
            if fields != NONE {
                let (end, mut c) = (fields + a.size(fields), fields + 1);
                while c < end {
                    x += 1;
                    if h.kind(c) == kk(k::FIELD) {
                        let (fv, sv) = h.node_vis(c, module);
                        x += sv;
                        if cv != PUBLIC && fv != PUBLIC {
                            x += h.ancestor_steps(cv, fv);
                        }
                        cv = if cv == PUBLIC { fv } else { cv };
                    }
                    c += a.size(c);
                }
            }
        }
        s[i_ent].add(x);
    }
    // Defs: parents, modules, visibility.
    for d in 0..nd {
        let i = h.d0[d][0];
        let kd = h.kind(i);
        let (pn, mut x) = if kd == kk(k::FILE) { (NONE, 0) } else { h.def_ancestor(i) };
        if pn != NONE {
            if h.kind(pn) == kk(k::FILE) {
                x += nc;
                if h.crates.iter().any(|c| c[0] == pn) {
                    x += h.def_of_node(pn).1;
                } else {
                    let (j, sj) = lb(h.mf_file, pn);
                    x += sj;
                    if j < h.mf_file.len() && h.mf_file[j] == pn {
                        x += h.def_of_node(h.mf_decl[j]).1;
                    }
                }
            } else {
                x += h.def_of_node(pn).1;
            }
        }
        s[i_par].add(x);
        let (mut p, mut x) = (h.d0[d][3], 0);
        while p != NONE && x < fuel::DEFS as u64 {
            x += 1;
            if h.d0[p as usize][1] & 0xFF == dk::MOD {
                break;
            }
            p = h.d0[p as usize][3];
        }
        s[i_mod].add(x + h.crate_of_node(i));
        let (dkd, module, par) = (h.d0[d][1] & 0xFF, h.d1[d][0], h.d0[d][3]);
        let x = if module == NONE || [dk::TY_PARAM, dk::CONST_PARAM, dk::IMPL, dk::FOREIGN_MOD].contains(&dkd) {
            0
        } else if dkd == dk::VARIANT && par != NONE {
            h.node_vis(h.d0[par as usize][0], h.d1[par as usize][0]).1
        } else {
            h.node_vis(i, module).1
        };
        s[i_vis].add(x);
    }
    for c in h.crates {
        s[i_root].add(h.def_of_node(c[0]).1);
    }
    // Import records: one thread per real import.
    let (imp0, imp1, imp2) = (r.imp0.as_slice(), r.imp1.as_slice(), r.imp2.as_slice());
    let n_imp = r.n(slot::IMPORTS);
    for leaf in imp2[r.n_crates..n_imp].iter().map(|x| x[0]) {
        let (chain, use_node) = h.tree_chain(leaf);
        let total: u64 = chain.iter().map(|&t| h.tree_segs(t)).sum();
        let mut x = total + h.tree_segs(leaf);
        if h.tree_segs(leaf) > 0 && total >= 2 && a.flags(leaf) & k::F_GLOB == 0 {
            x += h.tree_segs(leaf);
        }
        s[i_cnt].add(x);
        x += h.crate_of_node(leaf);
        let (sd, ss) = h.scope_def_of(h.def_ancestor(leaf).0);
        x += ss;
        let module = if sd == NONE { NONE } else { h.d1[sd as usize][1] };
        if module != NONE && use_node != NONE {
            x += h.node_vis(use_node, module).1;
        }
        if a.flags(leaf) & k::F_GLOB != 0 && use_node != NONE {
            x += h.attrs(use_node);
        }
        s[i_emit].add(x + 2 * total);
    }
    let (mut x, inject) = (0, r.inject.as_slice());
    for (c, cr) in h.crates.iter().enumerate() {
        x += 1;
        let name = if cr[3] & 512 != 0 { inject[0] } else { inject[1] };
        if cr[3] & 256 == 0 && name != NONE {
            x += h.ext_lookup(c as u32, name);
        }
    }
    s[i_syn].add(x);

    // The import rounds: every import's resolution on the final tables.
    let t = Tab::of(r);
    let (segw, epos, gpi) = (r.segw.as_slice(), r.epos.as_slice(), r.gp_of_imp.as_slice());
    for ik in 0..n_imp {
        let ([fl, m0, vis, _], [off, nseg, ebase, cr]) = (imp0[ik], imp1[ik]);
        if fl & imp::INACTIVE != 0 {
            continue;
        }
        let glob = fl & imp::GLOB != 0;
        let plen = if glob { nseg } else { nseg.saturating_sub(1) };
        let gp = if glob && fl & imp::PRELUDE == 0 { gpi[ik] } else { NONE };
        let own = if glob { [NONE; 3] } else { [0, 1, 2].map(|q| epos[(ebase + q) as usize]) };
        let (mut o, mut m) = (0, Meter::default());
        let ws = &segw[off as usize..(off + plen) as usize];
        let is2015 = fl & imp::EDITION_2015 != 0;
        let (status, cont) = walk_prefix(&t, ws, m0, cr, is2015, gp, own, &mut o, &mut m);
        if !glob && nseg != 0 && status == 0 {
            let nm = segw[(off + nseg - 1) as usize];
            for ns in 0..3 {
                if nm >= seg::SPECIAL {
                    continue;
                }
                let l = if cont != NONE {
                    t.look_in(cont, ns, nm, NONE, own, m0, &mut o, &mut m)
                } else if is2015 {
                    let root = t.croot[cr as usize];
                    let l = t.look_in(root, ns, nm, NONE, own, root, &mut o, &mut m);
                    if l.status == LK_ABSENT && ns == NS_TYPE {
                        t.ext_find(cr, nm, &mut m);
                    }
                    l
                } else {
                    t.lex_lookup(m0, cr, ns, nm, NONE, own, &mut o, &mut m)
                };
                if l.status == LK_FOUND {
                    if cont != NONE {
                        t.vis_accessible(l.vis, m0, &mut o, &mut m);
                    }
                    t.vis_min(l.vis, vis, &mut o, &mut m);
                }
            }
        }
        s[i_rnd].add(m.total);
    }

    // Header paths: one thread per path node.
    let (pnode, np) = (r.pnode.as_slice(), r.n(slot::PATHS));
    for &node in &pnode[..np] {
        let (mut up, mut dn, mut in_body, mut x) = (a.parent[node as usize], NONE, false, 0u64);
        while up != NONE && !in_body {
            x += 1;
            let q = h.kind(up);
            in_body = [k::FN_BODY, k::CONST_INIT, k::ARRAY_LEN, k::DISCR, k::CONST_ARG].iter().any(|&b| kk(b) == q);
            if dn == NONE && (q == kk(k::FILE) || is_def_kind(q)) {
                dn = up;
            }
            up = a.parent[up as usize];
        }
        if in_body || dn == NONE || h.kind(dn) == kk(k::FILE) {
            s[i_pth].add(x);
            continue;
        }
        let mut m = Meter::default();
        let d = def_of_node0(h.d0, dn, &mut m);
        if d == NONE {
            s[i_pth].add(x + m.total);
            continue;
        }
        let (mut mm, cr) = (t.d1[d as usize][0], t.d1[d as usize][2]);
        if mm == NONE {
            mm = t.d1[d as usize][1];
        }
        let mut sw = [0u32; PATH_MAX_SEGS];
        let mut n = 0;
        let global = a.flags(node) & k::F_GLOBAL != 0;
        if global {
            sw[0] = crate::consts::seg::ROOT;
            n = 1;
        }
        let (end, mut c) = (node + a.size(node), node + 1);
        while c < end {
            x += 1;
            if h.kind(c) == kk(k::PATH_SEG) && n < PATH_MAX_SEGS {
                sw[n] = seg_word(a, t.wk, cr, c);
                n += 1;
            }
            c += a.size(c);
        }
        let ed = h.crates[cr as usize][3] & 3;
        let mut o = 0;
        let qself = h.kind(node) == kk(k::TY_PATH) && a.flags(node) & k::F_QSELF != 0;
        if qself {
            let nt = a.payload[node as usize] + global as u32;
            resolve_qself(&t, a, h.d0, d, mm, cr, &sw, n as u32, nt, NS_TYPE, ed, &mut o, &mut m);
        } else {
            resolve_segs(&t, a, h.d0, d, mm, cr, &sw, n as u32, NS_TYPE, ed, &mut o, &mut m);
        }
        s[i_pth].add(x + m.total);
    }
    for (i, x) in s.into_iter().enumerate() {
        out[i].1 = x;
    }
    out
}

/// The steps of the body resolver's threads over `bodies` (`res_body_count`, `res_body_paths`, the merge of their type
/// paths, and the header pass's `res_head_count`, `res_head_paths`; `flags`: the splice's node flags).
pub fn body_steps(r: &Resolved, a: &Arena<'_>, flags: &[u32], bodies: &[u32]) -> Vec<(&'static str, Steps)> {
    let t = Tab::of(r);
    let nd = r.n(slot::DEFS);
    let (d0, crates) = (&r.d0.as_slice()[..nd], r.crates.as_slice());
    let pnode = &r.pnode.as_slice()[..r.n(slot::PATHS)];
    let mut s = [Steps::default(); 5];
    let mut recs = Vec::new();
    for &b in bodies {
        let (mut m, mut o) = (Meter::default(), 0);
        let (cnt, nloc) = body_count(a, b, &mut m, &mut o);
        s[0].add(m.total);
        let mut m = Meter::default();
        recs.clear();
        body_paths(&t, a, d0, crates, b, cnt, nloc as usize, &mut recs, &mut m);
        s[1].add(m.total);
        for rec in &recs {
            let x = a.kind(rec[0]);
            if x == kk(k::TY_PATH) || x == kk(k::TRAIT_BOUND) {
                s[2].add(lb(pnode, rec[0]).1);
            }
        }
        let (mut m, mut o) = (Meter::default(), 0);
        let cnt = head_count(a, flags, b, &mut m, &mut o);
        s[3].add(m.total);
        let mut m = Meter::default();
        recs.clear();
        head_paths(&t, a, flags, d0, crates, b, cnt, &mut recs, &mut m);
        s[4].add(m.total);
    }
    ["res_body_count", "res_body_paths", "res_body_merge", "res_head_count", "res_head_paths"]
        .into_iter()
        .zip(s)
        .collect()
}
