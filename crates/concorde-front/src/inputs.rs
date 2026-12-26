//! Seams 3 and 4: the merged arena, tokens and hygiene as the inputs of `concorde-resolve` and `concorde-ty`.
//!
//! Uploads copy (the expander's columns are `Vec`s); the pre-seeded symbols make `WellKnown` and `TyWellKnown`
//! constant tables. `$crate` is the one name that is not a symbol of the text: the lexer gives it `aux ==
//! DOLLAR_CRATE`, so that is the well-known word, and its syntax context names the crate (`Hygiene`).

use crate::splice::{Cols, Merged};
use crate::upload::TokBufs;
use concorde_expand::arena::{NONE, k};
use concorde_expand::driver::Expander;
use concorde_expand::tok::{DOLLAR_CRATE, EXT_BASE};
use concorde_gpu::{GpuBuffer, Len, MetalContext};
use concorde_lex::sym;
use concorde_resolve::consts::wk;
use concorde_resolve::{ArenaView, CrateInfo, Hygiene, ModFile, ResolveInput, WellKnown};
use concorde_ty::{TokenView, TyInput, TyWellKnown};

pub struct Staged {
    pub n_nodes: usize,
    pub head: GpuBuffer<u32>,
    pub parent: GpuBuffer<u32>,
    pub size: GpuBuffer<u32>,
    pub tok_lo: GpuBuffer<u32>,
    pub tok_hi: GpuBuffer<u32>,
    pub payload: GpuBuffer<u32>,
    /// `splice::flag::*` per node, and whether any body is in the arena.
    pub node_flags: GpuBuffer<u32>,
    pub bodies: bool,
    pub tok_ctx: GpuBuffer<u32>,
    /// `ctx_tables`: the crate of `$crate` and the def-site node per context (`n_ctx` contexts).
    pub ctx_crate: GpuBuffer<u32>,
    pub n_ctx: u32,
    pub kind: GpuBuffer<u8>,
    pub aux: GpuBuffer<u32>,
    pub lo: GpuBuffer<u32>,
    pub hi: GpuBuffer<u32>,
    pub src: GpuBuffer<u8>,
    pub sym_lo: GpuBuffer<u32>,
    pub sym_hi: GpuBuffer<u32>,
    pub crates: Vec<CrateInfo>,
    pub mod_files: Vec<ModFile>,
    pub wk: WellKnown,
    pub tywk: TyWellKnown,
    pub n_symbols: usize,
    /// Byte length of the loaded sources; the synthesized text (`Source::ext`) follows it in `src`.
    pub base_len: u32,
}

fn preseeded(name: &str) -> Option<u32> {
    sym::PRESEEDED.iter().position(|p| *p == name).map(|i| i as u32)
}

/// A source offset of the expander (`>= EXT_BASE` indexes its extension) in the concatenated `src`.
pub fn rebase(x: u32, base_len: u32) -> u32 {
    if x >= EXT_BASE && x != u32::MAX { base_len + (x - EXT_BASE) } else { x }
}

pub fn well_known() -> WellKnown {
    static WK: std::sync::OnceLock<WellKnown> = std::sync::OnceLock::new();
    WK.get_or_init(|| {
        let mut w = WellKnown::from_lookup(preseeded);
        w.syms[wk::DOLLAR_CRATE] = DOLLAR_CRATE;
        w
    })
    .clone()
}

fn ty_well_known() -> TyWellKnown {
    static TYWK: std::sync::OnceLock<TyWellKnown> = std::sync::OnceLock::new();
    TYWK.get_or_init(|| TyWellKnown::from_lookup(preseeded)).clone()
}

fn flag_attr<const N: usize>(ex: &Expander, cr: usize, c: &Cols, root: u32, names: [&str; N]) -> [bool; N] {
    flag_attr_slices(
        ex,
        cr,
        c.head.as_slice(),
        c.size.as_slice(),
        c.payload.as_slice(),
        c.tok_lo.as_slice(),
        c.tok_hi.as_slice(),
        root,
        names,
    )
}

#[allow(clippy::too_many_arguments)]
fn flag_attr_slices<const N: usize>(
    ex: &Expander,
    cr: usize,
    head: &[u32],
    size: &[u32],
    payload: &[u32],
    tok_lo: &[u32],
    tok_hi: &[u32],
    root: u32,
    names: [&str; N],
) -> [bool; N] {
    let mut found = [false; N];
    let end = root + size[root as usize];
    let mut node = root + 1;
    let mut eff_buf: Vec<(usize, usize)> = Vec::new();
    let cx = concorde_expand::cfg::CfgCx { t: &ex.toks, src: &ex.src, syms: &ex.syms };
    while node < end && head[node as usize] & 0xFFFF == k::ATTR as u32 {
        if (head[node as usize] >> 16) & 1 != 0 && payload[node as usize] != NONE {
            let pl = payload[node as usize];
            if pl == sym::S_CFG_ATTR {
                let tlo = tok_lo[node as usize] as usize;
                let thi = tok_hi[node as usize] as usize;
                // Inner `#![cfg_attr(...)]` content starts after `#`, `!`, `[` (`+ 3`) and ends before `]` (`- 1`).
                if thi > tlo + 3 {
                    eff_buf.clear();
                    crate::cfgattr::effective(ex, &cx, &ex.crates[cr].cfg, tlo + 3, thi - 1, &mut eff_buf);
                    for &(a, b) in &eff_buf {
                        if a + 1 == b
                            && ex.toks.kind[a] == concorde_expand::tok::kind::IDENT
                            && ex.toks.flags[a] & concorde_expand::tok::F_RAW == 0
                        {
                            let t = ex.syms.text(&ex.src, ex.toks.aux[a]);
                            for (i, n) in names.iter().enumerate() {
                                found[i] |= t == n.as_bytes();
                            }
                        }
                    }
                }
            } else {
                let t = ex.syms.text(&ex.src, pl);
                for (i, n) in names.iter().enumerate() {
                    found[i] |= t == n.as_bytes();
                }
            }
        }
        node = node.saturating_add(size[node as usize].max(1));
    }
    found
}

/// The `extern crate` items directly in the crate root `root` (an expansion's items are the root's children too, and
/// what cfg removed is gone): `(the name it binds, the crate it names)`, the name an `as` gives (a `NAME` child), else
/// the crate's own.
fn root_extern_crates(c: &Cols, root: u32) -> Vec<(u32, u32)> {
    let (head, size, payload) = (c.head.as_slice(), c.size.as_slice(), c.payload.as_slice());
    let mut out = vec![];
    let end = root + size[root as usize];
    let mut n = root + 1;
    while n < end {
        if head[n as usize] & 0xFFFF == k::EXTERN_CRATE as u32 {
            let src = payload[n as usize];
            let mut alias = src;
            let (mut g, end2) = (n + 1, n + size[n as usize]);
            while g < end2 {
                if head[g as usize] & 0xFFFF == concorde_syntax::ast::NAME as u32 {
                    alias = payload[g as usize];
                }
                g += size[g as usize].max(1);
            }
            out.push((alias, src));
        }
        n += size[n as usize].max(1);
    }
    out
}

/// Symbol ids of the crate names and extern names (interning adds text to the sources, so it happens before the
/// sources are copied).
pub struct Names {
    names: Vec<u32>,
    dep_syms: Vec<Vec<(u32, u32)>>,
    core: Option<usize>,
    std: Option<usize>,
    core_sym: u32,
    std_sym: u32,
}

pub fn intern_names(ex: &mut Expander) -> Names {
    let (syms, src, crates) = (&mut ex.syms, &mut ex.src, &ex.crates);
    let names: Vec<u32> = crates.iter().map(|c| syms.intern(src, c.name.as_bytes())).collect();
    let dep_syms: Vec<Vec<(u32, u32)>> = crates
        .iter()
        .map(|c| c.deps.iter().map(|(d, t)| (syms.intern(src, d.as_bytes()), *t as u32)).collect())
        .collect();
    let (core, std) = (crates.iter().position(|c| c.name == "core"), crates.iter().position(|c| c.name == "std"));
    let (core_sym, std_sym) = (syms.intern(src, b"core"), syms.intern(src, b"std"));
    Names { names, dep_syms, core, std, core_sym, std_sym }
}

/// Crates of the resolver's input: arena ranges, editions, `#![no_core]`/`#![no_std]`, extern preludes.
pub fn crate_infos(ex: &Expander, nm: &Names, m: &Merged, cols: &Cols) -> Vec<CrateInfo> {
    // The spliced crates (all, or the first ones: the host's world of a shared build).
    let n = m.range.len().min(ex.crates.len());
    let (names, dep_syms, core, std, core_sym, std_sym) =
        (&nm.names, &nm.dep_syms, nm.core, nm.std, nm.core_sym, nm.std_sym);
    let mut out = vec![];
    for c in 0..n {
        let root = m.root[c];
        let [no_core, no_std] = flag_attr(ex, c, cols, root, ["no_core", "no_std"]);
        let mut ext = dep_syms[c].clone();
        let mut push = |id: u32, idx: Option<usize>| {
            if let Some(idx) = idx
                && idx != c
                && !ext.iter().any(|e| e.0 == id)
            {
                ext.push((id, idx as u32));
            }
        };
        if !no_core {
            push(core_sym, core);
            if !no_std {
                push(std_sym, std);
            }
        }
        // Pre-seed crate-root `extern crate x [as y];` aliases into the binary-searched extern prelude, keeping any
        // conflicting dep name intact for `extern crate` source lookup (`dyn_ext` overlays the alias for paths).
        for (alias, src) in root_extern_crates(cols, root) {
            let target = if src == sym::KW_SELF_LOWER {
                Some(c as u32)
            } else {
                dep_syms[c].iter().find(|d| d.0 == src).map(|d| d.1)
            };
            if let Some(t) = target
                && alias != sym::UNDERSCORE
                && !ext.iter().any(|e| e.0 == alias)
            {
                ext.push((alias, t));
            }
        }
        ext.sort_unstable();
        let macro_use = match std {
            Some(s) if !no_core && !no_std && s != c => vec![s as u32],
            _ => vec![],
        };
        out.push(CrateInfo {
            name: names[c],
            root_node: root,
            node_lo: m.range[c].0,
            node_hi: m.range[c].1,
            edition: ex.crates[c].edition as u32,
            no_core,
            no_std,
            extern_prelude: ext,
            macro_use,
        });
    }
    out
}

/// `ctx_crate[c]`: the crate whose root `$crate` denotes in syntax context `c` (`NONE` for the root context).
pub fn ctx_crates(ex: &Expander) -> Vec<u32> {
    (0..ex.hyg.ctx.len() as u32)
        .map(|c| ex.hyg.dollar_crate_macro(c).map_or(NONE, |m| ex.macros[m as usize].crate_id as u32))
        .collect()
}

/// The hygiene tables of `concorde_resolve::Hygiene` in one buffer: `ctx_crates`; then per context the new node of
/// the definition of the innermost opaque (`macro` 2.0) macro the context went through (`NONE` if none; a context's
/// parent is older than the context, `Hygiene::begin`, so one pass in id order finds it); then per context its parent
/// if its mark is that of a `macro_rules!` declared inside a body, else `NONE` (such a macro's body sees the locals in
/// scope where it is declared: `run_unchecked_loop!` in `from_str_radix`); then per such context the new node of that
/// macro's definition (`NONE` for the others): the locals it sees are the ones visible there.
/// Fills the `4 * n` hygiene tables (`n = ex.hyg.ctx.len()`) directly into `out` (a `GpuBuffer<u32>` or `Vec<u32>`).
fn ctx_tables_into(ex: &Expander, m: &Merged, out: &mut [u32]) {
    let n = ex.hyg.ctx.len();
    assert_eq!(out.len(), 4 * n);
    let n_crates = m.range.len() as u32;
    let (crates_out, rest) = out.split_at_mut(n);
    let (opaque_out, rest) = rest.split_at_mut(n);
    let (strip_out, defs_out) = rest.split_at_mut(n);
    // Precompute dense per-macro tables once over `ex.macros` (~3K entries) to eliminate all hash lookups from the
    // `O(n_ctx)` passes below.
    let mac_crate: Vec<u32> = ex
        .macros
        .iter()
        .map(|mi| {
            let cr = mi.crate_id as u32;
            if cr < n_crates { cr } else { NONE }
        })
        .collect();
    let has_opaque = !m.opaque_defs.is_empty();
    let mac_opaque: Vec<u32> = if has_opaque {
        ex.macros.iter().map(|mi| m.opaque_defs.get(&mi.def_node).copied().unwrap_or(NONE)).collect()
    } else {
        Vec::new()
    };
    let has_local = !m.local_rules.is_empty();
    let mac_local: Vec<(bool, u32)> = if has_local {
        let local_set: concorde_cpu::FxSet<u32> = m.local_rules.iter().copied().collect();
        ex.macros
            .iter()
            .map(|mi| {
                let is_loc = local_set.contains(&mi.def_node);
                let def = if is_loc { m.local_rules_defs.get(&mi.def_node).copied().unwrap_or(NONE) } else { NONE };
                (is_loc, def)
            })
            .collect()
    } else {
        Vec::new()
    };
    let ctxs = &ex.hyg.ctx;
    let expns = &ex.hyg.expn;
    let fill_chunk = |lo: usize,
                      hi: usize,
                      cr_dst: &mut [u32],
                      op_dst: Option<&mut [u32]>,
                      st_dst: &mut [u32],
                      df_dst: &mut [u32]| {
        if let Some(op) = op_dst {
            op.fill(NONE);
        }
        if !has_local {
            st_dst.fill(NONE);
            df_dst.fill(NONE);
            for (off, dst) in cr_dst.iter_mut().enumerate() {
                let c = lo + off;
                *dst = if c == 0 {
                    NONE
                } else {
                    let mid = expns[ctxs[c].expn as usize].macro_id as usize;
                    mac_crate[mid]
                };
            }
        } else {
            for off in 0..(hi - lo) {
                let c = lo + off;
                if c == 0 {
                    cr_dst[off] = NONE;
                    st_dst[off] = NONE;
                    df_dst[off] = NONE;
                    continue;
                }
                let d = ctxs[c];
                let expn_mid = expns.get(d.expn as usize).map(|e| e.macro_id as usize);
                cr_dst[off] = expn_mid.and_then(|mid| mac_crate.get(mid).copied()).unwrap_or(NONE);
                if d.transp == concorde_expand::hygiene::TRANSP_SEMI
                    && let Some((true, def_new)) = expn_mid.and_then(|mid| mac_local.get(mid).copied())
                {
                    st_dst[off] = d.parent;
                    df_dst[off] = def_new;
                } else {
                    st_dst[off] = NONE;
                    df_dst[off] = NONE;
                }
            }
        }
    };
    const CTX_CHUNK: usize = 8192;
    if n >= 2 * CTX_CHUNK && ex.pool.threads() > 1 {
        let cr_raw = concorde_cpu::RawSlice::new(crates_out.as_mut_ptr(), n);
        let op_raw = concorde_cpu::RawSlice::new(opaque_out.as_mut_ptr(), n);
        let st_raw = concorde_cpu::RawSlice::new(strip_out.as_mut_ptr(), n);
        let df_raw = concorde_cpu::RawSlice::new(defs_out.as_mut_ptr(), n);
        let n_chunks = n.div_ceil(CTX_CHUNK);
        ex.pool.for_each_claimed(n_chunks, 0, |b| {
            let lo = b * CTX_CHUNK;
            let hi = (lo + CTX_CHUNK).min(n);
            // SAFETY: chunks partition `0..n` disjointly across the 4 non-overlapping output slices.
            unsafe {
                let op_opt = if !has_opaque { Some(op_raw.slice_mut(lo, hi)) } else { None };
                fill_chunk(lo, hi, cr_raw.slice_mut(lo, hi), op_opt, st_raw.slice_mut(lo, hi), df_raw.slice_mut(lo, hi));
            }
        });
    } else {
        let op_opt = (!has_opaque).then_some(&mut *opaque_out);
        fill_chunk(0, n, crates_out, op_opt, strip_out, defs_out);
    }
    if has_opaque {
        for c in 0..n {
            let d = ctxs[c];
            opaque_out[c] = if c == 0 {
                NONE
            } else if d.transp == concorde_expand::hygiene::TRANSP_OPAQUE {
                expns
                    .get(d.expn as usize)
                    .and_then(|e| mac_opaque.get(e.macro_id as usize))
                    .copied()
                    .unwrap_or(NONE)
            } else if (d.parent as usize) < c {
                opaque_out[d.parent as usize]
            } else {
                NONE
            };
        }
    }
}

pub fn ctx_tables(ex: &Expander, m: &Merged) -> Vec<u32> {
    let mut out = vec![0u32; 4 * ex.hyg.ctx.len()];
    ctx_tables_into(ex, m, &mut out);
    out
}

/// The inputs of the resolver and the type stages: the arena columns the splice wrote and the token columns and
/// sources `upload` filled (`tb`) are used in place.
pub fn stage(
    ctx: &MetalContext,
    ex: &Expander,
    nm: &Names,
    m: &Merged,
    cols: Cols,
    tb: TokBufs,
) -> Result<Staged, String> {
    let crates = crate_infos(ex, nm, m, &cols);
    let mut ctx_crate = ctx.alloc_buffer::<u32>(4 * ex.hyg.ctx.len())?;
    ctx_tables_into(ex, m, ctx_crate.as_mut_slice());
    Ok(Staged {
        n_nodes: m.n,
        head: cols.head,
        parent: cols.parent,
        size: cols.size,
        tok_lo: cols.tok_lo,
        tok_hi: cols.tok_hi,
        payload: cols.payload,
        node_flags: cols.flags,
        bodies: m.bodies,
        tok_ctx: tb.tok_ctx,
        ctx_crate,
        n_ctx: ex.hyg.ctx.len() as u32,
        kind: tb.kind,
        aux: tb.aux,
        lo: tb.lo,
        hi: tb.hi,
        src: tb.src,
        sym_lo: tb.sym_lo.expect("TokBufs::fit allocates sym_lo"),
        sym_hi: tb.sym_hi.expect("TokBufs::fit allocates sym_hi"),
        crates,
        mod_files: m.mod_files.clone(),
        wk: well_known(),
        tywk: ty_well_known(),
        n_symbols: ex.syms.len(),
        base_len: tb.base_len,
    })
}

impl Staged {
    pub fn arena(&self) -> ArenaView<'_> {
        ArenaView {
            head: &self.head,
            parent: &self.parent,
            size: &self.size,
            tok_lo: &self.tok_lo,
            tok_hi: &self.tok_hi,
            payload: &self.payload,
            n_nodes: Len::Host(self.n_nodes),
        }
    }

    pub fn resolve_input(&self) -> ResolveInput<'_> {
        ResolveInput {
            arena: self.arena(),
            crates: &self.crates,
            mod_files: &self.mod_files,
            dead: None,
            hygiene: Some(Hygiene { tok_ctx: &self.tok_ctx, ctx_crate: &self.ctx_crate, n_ctx: self.n_ctx }),
            wk: &self.wk,
            n_symbols: self.n_symbols,
        }
    }

    pub fn ty_input<'a>(&'a self, res: &'a concorde_resolve::Resolved) -> TyInput<'a> {
        TyInput {
            arena: self.arena(),
            n_nodes: self.n_nodes,
            // Body nodes that hold no item are not headers: the type stage skips them.
            dead: self.bodies.then_some(&self.node_flags),
            res,
            tokens: TokenView { kind: &self.kind, aux: &self.aux, lo: &self.lo, hi: &self.hi, src: &self.src },
            wk: &self.tywk,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use concorde_expand::cfg::CfgSet;
    use concorde_expand::driver::{CrateInfo as ExCrateInfo, ExpandInput};
    use concorde_expand::syntax_glue::Syn;
    use concorde_expand::tok::{Source, Symbols, Toks};

    fn check_root_flags(src_code: &str, cfgs: &[&str]) -> [bool; 2] {
        let bytes = src_code.as_bytes();
        let lex = concorde_lex::cpu::CpuLexer::new(1).lex_blocking(bytes, &[0, bytes.len() as u32]).unwrap();
        let toks = Toks {
            kind: lex.kind().to_vec(),
            flags: lex.flags().to_vec(),
            lo: lex.lo().to_vec().into(),
            hi: lex.hi().to_vec().into(),
            aux: lex.aux().to_vec(),
            ctx: vec![0; lex.kind().len()],
        };
        let src = Source::new(bytes.to_vec());
        let syms = Symbols::new(lex.sym_lo().to_vec(), lex.sym_hi().to_vec());
        let mut syn = Syn::new(1).unwrap();
        let parsed = syn.parse(&toks, 0, toks.len(), &[0]).unwrap();
        let arena = parsed.arena.into_arena();
        let cr = ExCrateInfo {
            name: "test".into(),
            edition: 2021,
            root: 0,
            cfg: CfgSet::from_lines(cfgs.iter().copied()),
            env: Default::default(),
            deps: vec![],
        };
        let ex = Expander::new(ExpandInput { toks, src, syms, arena, crates: vec![cr] });
        flag_attr_slices(
            &ex,
            0,
            &ex.arena.head,
            &ex.arena.size,
            &ex.arena.payload,
            &ex.arena.tok_lo,
            &ex.arena.tok_hi,
            0,
            ["no_core", "no_std"],
        )
    }

    #[test]
    fn wave121b_cfg_attr_inner_no_std_selects_core_prelude() {
        // Exact `#3251 §5` `hashbrown` repro (`#![cfg_attr(not(doc), no_std)]` with doc comments before it).
        let hashbrown = "//! crate doc\n#![cfg_attr(not(doc), no_std)]\nextern crate alloc;\npub struct S;\n";
        assert_eq!(check_root_flags(hashbrown, &[]), [false, true]);
        assert_eq!(check_root_flags(hashbrown, &["doc"]), [false, false]);

        // Multi-attribute & nested `#![cfg_attr(...)]` inner attributes.
        let multi = "#![cfg_attr(not(doc), allow(dead_code), no_std)]\npub struct S;\n";
        assert_eq!(check_root_flags(multi, &[]), [false, true]);
        let nested = "#![cfg_attr(not(doc), cfg_attr(not(test), no_std))]\npub struct S;\n";
        assert_eq!(check_root_flags(nested, &[]), [false, true]);
        assert_eq!(check_root_flags(nested, &["test"]), [false, false]);

        // Plain `#![no_std]` and `#![no_core]` continue to work identically.
        assert_eq!(check_root_flags("#![no_std]\npub struct S;\n", &[]), [false, true]);
        assert_eq!(check_root_flags("#![no_core]\npub struct S;\n", &[]), [true, false]);
        assert_eq!(check_root_flags("pub struct S;\n", &[]), [false, false]);
    }
}
