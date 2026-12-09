//! Seams 3 and 4: the merged arena, tokens and hygiene as the inputs of `eris-resolve` and `eris-ty`.
//!
//! Uploads copy (the expander's columns are `Vec`s); the pre-seeded symbols make `WellKnown` and `TyWellKnown`
//! constant tables. `$crate` is the one name that is not a symbol of the text: the lexer gives it `aux ==
//! DOLLAR_CRATE`, so that is the well-known word, and its syntax context names the crate (`Hygiene`).

use crate::splice::Merged;
use eris_expand::arena::{NONE, k};
use eris_expand::driver::Expander;
use eris_expand::tok::{DOLLAR_CRATE, EXT_BASE};
use eris_gpu::{GpuBuffer, Len, MetalContext};
use eris_lex::sym;
use eris_resolve::consts::wk;
use eris_resolve::{ArenaView, CrateInfo, Hygiene, ModFile, ResolveInput, WellKnown};
use eris_ty::{TokenView, TyInput, TyWellKnown};

pub struct Staged {
    pub n_nodes: usize,
    pub head: GpuBuffer<u32>,
    pub parent: GpuBuffer<u32>,
    pub size: GpuBuffer<u32>,
    pub tok_lo: GpuBuffer<u32>,
    pub tok_hi: GpuBuffer<u32>,
    pub payload: GpuBuffer<u32>,
    pub tok_ctx: GpuBuffer<u32>,
    pub ctx_crate: GpuBuffer<u32>,
    pub kind: GpuBuffer<u8>,
    pub aux: GpuBuffer<u32>,
    pub lo: GpuBuffer<u32>,
    pub hi: GpuBuffer<u32>,
    pub src: GpuBuffer<u8>,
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
    let mut w = WellKnown::from_lookup(preseeded);
    w.syms[wk::DOLLAR_CRATE] = DOLLAR_CRATE;
    w
}

fn flag_attr(ex: &Expander, m: &Merged, root: u32, names: &[&str]) -> Vec<bool> {
    let mut found = vec![false; names.len()];
    let end = root + m.size[root as usize];
    let mut c = root + 1;
    while c < end && m.head[c as usize] & 0xFFFF == k::ATTR as u32 {
        if (m.head[c as usize] >> 16) & 1 != 0 && m.payload[c as usize] != NONE {
            let t = ex.sym_text(m.payload[c as usize]);
            for (i, n) in names.iter().enumerate() {
                found[i] |= t == *n;
            }
        }
        c += m.size[c as usize];
    }
    found
}

/// Crates of the resolver's input: arena ranges, editions, `#![no_core]`/`#![no_std]`, extern preludes.
pub fn crate_infos(ex: &mut Expander, m: &Merged) -> Vec<CrateInfo> {
    let n = ex.crates.len();
    let intern = |ex: &mut Expander, t: &str| ex.syms.intern(&mut ex.src, t.as_bytes());
    let names: Vec<u32> = (0..n).map(|c| intern(ex, &ex.crates[c].name.clone())).collect();
    let dep_syms: Vec<Vec<(u32, u32)>> =
        (0..n).map(|c| ex.crates[c].deps.clone().iter().map(|(d, t)| (intern(ex, d), *t as u32)).collect()).collect();
    let (core, std) = (ex.crates.iter().position(|c| c.name == "core"), ex.crates.iter().position(|c| c.name == "std"));
    let (core_sym, std_sym) = (intern(ex, "core"), intern(ex, "std"));
    let mut out = vec![];
    for c in 0..n {
        let root = m.root[c];
        let f = flag_attr(ex, m, root, &["no_core", "no_std"]);
        let (no_core, no_std) = (f[0], f[1]);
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

/// Uploads everything the resolver and the type stages read.
pub fn stage(ctx: &MetalContext, ex: &mut Expander, m: &Merged) -> Result<Staged, String> {
    let crates = crate_infos(ex, m);
    let base_len = ex.src.base.len() as u32;
    let up = |v: &[u32]| ctx.upload_slice(v);
    let lo: Vec<u32> = ex.toks.lo.iter().map(|&x| rebase(x, base_len)).collect();
    let hi: Vec<u32> = ex.toks.hi.iter().map(|&x| rebase(x, base_len)).collect();
    let mut src = Vec::with_capacity(ex.src.base.len() + ex.src.ext.len());
    src.extend_from_slice(&ex.src.base);
    src.extend_from_slice(&ex.src.ext);
    let wk = well_known();
    let tywk = TyWellKnown::from_lookup(preseeded);
    Ok(Staged {
        n_nodes: m.head.len(),
        head: up(&m.head)?,
        parent: up(&m.parent)?,
        size: up(&m.size)?,
        tok_lo: up(&m.tok_lo)?,
        tok_hi: up(&m.tok_hi)?,
        payload: up(&m.payload)?,
        tok_ctx: up(&ex.toks.ctx)?,
        ctx_crate: up(&ctx_crates(ex))?,
        kind: ctx.upload_slice(&ex.toks.kind)?,
        aux: up(&ex.toks.aux)?,
        lo: up(&lo)?,
        hi: up(&hi)?,
        src: ctx.upload_slice(&src)?,
        crates,
        mod_files: m.mod_files.clone(),
        wk,
        tywk,
        n_symbols: ex.syms.len(),
        base_len,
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
            hygiene: Some(Hygiene { tok_ctx: &self.tok_ctx, ctx_crate: &self.ctx_crate }),
            wk: &self.wk,
            n_symbols: self.n_symbols,
        }
    }

    pub fn ty_input<'a>(&'a self, res: &'a eris_resolve::Resolved) -> TyInput<'a> {
        TyInput {
            arena: self.arena(),
            n_nodes: self.n_nodes,
            dead: None,
            res,
            tokens: TokenView { kind: &self.kind, aux: &self.aux, lo: &self.lo, hi: &self.hi, src: &self.src },
            wk: &self.tywk,
        }
    }
}
