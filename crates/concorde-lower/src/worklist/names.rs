//! The symbols of what the executable keeps, and the functions listing of `CONCORDE_LOWER_FUNCS` (`lower_all`).

use super::Stats;
use crate::cx::Cx;
use crate::inst::Key;
use concorde_codegen::ir::{FuncId, ModuleBuf};
use concorde_ty::dump::DefPaths;

/// The symbols of the functions the executable keeps (`mangle.rs`; `ModuleBuf::names`), each made by the context that
/// lowered it (the shards' by `namer`), and what the executable keeps (`ModuleBuf::strip_plan`, worked out here for
/// that). The C `main` (`entry`, rustc's `main`, which calls `lang_start`) is `_main`.
pub(super) fn symbols(
    cx: &mut Cx,
    m: &mut ModuleBuf,
    namer: Option<crate::shards::Namer>,
    entry: FuncId,
    prior: Option<Vec<Box<str>>>,
) {
    let span = concorde_cpu::trace::span("lower: what the executable keeps");
    let plan = concorde_codegen::strip::Funcs::reachable(m);
    drop(span);
    let mut kept = vec![false; m.n_funcs];
    for (k, &r) in kept.iter_mut().zip(&plan.of_id) {
        *k = r != u32::MAX && plan.live[r as usize];
    }
    let mut names: Vec<Box<str>> = vec![Box::default(); m.n_funcs];
    let mine: Vec<(Key, u32)> =
        cx.fids.iter().filter(|(_, f)| kept[f.0 as usize]).map(|(k, f)| (k.clone(), f.0)).collect();
    // This context's functions (the base's: few), then the shards'.
    for (k, f) in mine {
        names[f as usize] = cx.symbol(&k);
    }
    if let Some(n) = namer {
        n.name(cx, &kept, &mut names);
    }
    // A prior lowering's functions: the symbols its executable has, else made here from their keys.
    if let (Some(p), Some(pn)) = (cx.prior, prior) {
        for f in 0..p.prior.n_funcs.min(names.len()) {
            if !kept[f] || !names[f].is_empty() {
                continue;
            }
            match pn.get(f).filter(|s| !s.is_empty()) {
                Some(s) => names[f] = s.clone(),
                None => {
                    if let Some(k) = p.key_of(f as u32, &mut cx.lc.tcx.solver.tcx) {
                        names[f] = cx.symbol(&k);
                    }
                }
            }
        }
    }
    // The functions lowering made around the program's `main`.
    if let Some(n) = names.get_mut(entry.0 as usize) {
        *n = "_main".into();
    }
    if m.entry_func != entry.0
        && let Some(n) = names.get_mut(m.entry_func as usize)
    {
        *n = "__concorde_entry".into();
    }
    m.names = names;
    m.strip_plan = Some(Box::new(plan));
}

/// `CONCORDE_LOWER_FUNCS`: one line per function (id, name, op count, hash of the ops' codes, types and flags, hash of
/// the whole ops), then the sizes and hashes of the images.
pub(super) fn funcs_listing(m: &ModuleBuf, st: &Stats, paths: &DefPaths, inits: &[(FuncId, u32, u32)]) -> String {
    use std::hash::{DefaultHasher, Hash, Hasher};
    let ffo = &m.func_first_op.as_slice()[..m.n_funcs];
    let mut starts: Vec<u32> = ffo.to_vec();
    starts.sort_unstable();
    let ops = &m.ops.as_slice()[..m.n_ops];
    let mut out = String::new();
    for (f, &lo) in ffo.iter().enumerate() {
        let hi = starts.get(starts.partition_point(|&s| s <= lo)).map_or(m.n_ops, |&s| s as usize);
        let (mut shape, mut all) = (DefaultHasher::new(), DefaultHasher::new());
        for o in &ops[(lo as usize).min(hi)..hi] {
            (o.code, o.ty, o.flags).hash(&mut shape);
            (o.code, o.ty, o.flags, o.d, o.a, o.b).hash(&mut all);
        }
        let name = st.name(f, paths);
        let n = hi.saturating_sub(lo as usize);
        let reached = if st.reachable.get(f) == Some(&true) { "reached" } else { "-" };
        out.push_str(&format!("{f}\t{name}\t{n}\t{:016x}\t{:016x}\t{reached}\n", shape.finish(), all.finish()));
    }
    for (f, _, _) in inits {
        out.push_str(&format!("static init {}\n", st.name(f.0 as usize, paths)));
    }
    let h = |b: &[u8]| {
        let mut x = DefaultHasher::new();
        b.hash(&mut x);
        x.finish()
    };
    out.push_str(&format!(
        "rodata {} {:016x} data {} {:016x} tdata {} {:016x} imports {} relocs {} tlvs {}\n",
        m.rodata.len(),
        h(&m.rodata),
        m.data.len(),
        h(&m.data),
        m.tdata.len(),
        h(&m.tdata),
        m.imports.len(),
        m.relocs.len(),
        m.tlvs.len()
    ));
    out
}
