//! The test harness' `Corpus` (the stand-in of concorde-resolve that `concorde-ty::dump`, the solver's `World::build` and the
//! oracle comparisons read) made from the integrated path's data, by moving the uploaded buffers into it.
//!
//! Tokens an expansion made lie after the loaded files; they belong to one pseudo file (`<expansion>`) at the end of
//! the file table so that every token has a file, and a span built from one of them points into the macro's definition
//! (or the call) like rustc's span of a macro-made item does not: such items never match an oracle span.

use crate::inputs::Staged;
use concorde_expand::driver::Expander;
use concorde_gpu::{GpuBuffer, MetalContext};
use concorde_lex::LexOutput;
use concorde_load::Loaded;
use concorde_resolve::WellKnown;
use concorde_resolve::harness::{Corpus, CrateSpec, Parsed};
use concorde_syntax::parse::Ast;
use std::path::PathBuf;

/// The hygiene columns of `Staged`, which the `Corpus` does not hold (the body resolver reads them:
/// `World::body_paths`).
pub struct HygieneCols {
    pub tok_ctx: GpuBuffer<u32>,
    pub ctx_crate: GpuBuffer<u32>,
    pub n_ctx: u32,
}

pub fn corpus(ctx: &MetalContext, ex: &Expander, ld: &Loaded, st: Staged) -> Result<(Corpus, HygieneCols), String> {
    let n_tokens = ex.toks.len();
    let n_syms = ex.syms.len();
    let n_dyn = n_syms - concorde_lex::sym::FIRST_DYNAMIC as usize;
    // `sym_lo` and `sym_hi` were already uploaded and rebased in parallel during `splice` (`TokBufs`); `lex.flags`
    // is never read past `concorde-front`, so pass a 1-byte sentinel instead of a `30–100+ MiB` Metal buffer.
    let lex = LexOutput::from_columns(
        st.kind,
        ctx.alloc_zeroed::<u8>(1)?,
        st.lo,
        st.hi,
        st.aux,
        ctx.upload_slice(&[n_tokens as u32])?,
        st.sym_lo,
        st.sym_hi,
        ctx.upload_slice(&[0, n_dyn as u32, 0, 0])?,
    );
    let ast = Ast {
        n_nodes: st.n_nodes,
        head: st.head,
        parent: st.parent,
        size: st.size,
        tok_lo: st.tok_lo,
        tok_hi: st.tok_hi,
        payload: st.payload,
        rec: ctx.alloc_buffer::<u32>(1)?,
    };
    let mut paths: Vec<PathBuf> = ld.files.iter().map(|f| f.path.clone()).collect();
    paths.push(PathBuf::from("<expansion>"));
    let mut file_start = ld.file_start.clone();
    file_start.push(st.src.len() as u32);
    let mut file_tok = ld.file_tok.clone();
    file_tok.push(n_tokens as u32);
    let parsed = Parsed { paths, bytes: st.src, file_start, lex, ast, file_tok };
    // The crates of the staged world (all, or the host's of a shared build: the first ones).
    let specs = ex
        .crates
        .iter()
        .take(st.crates.len())
        .enumerate()
        .map(|(c, ci)| CrateSpec {
            name: ci.name.clone(),
            root: parsed.paths.first().cloned().unwrap_or_default(),
            edition: ci.edition as u32,
            deps: ci.deps.iter().map(|(n, t)| (n.clone(), *t as usize)).collect(),
            features: vec![],
            cfgs: vec![],
            debug_assertions: false,
            no_core: st.crates[c].no_core,
            no_std: st.crates[c].no_std,
        })
        .collect();
    // `concorde-front` already strips all `#[cfg]`-dead subtrees during `splice` (`n_dead_roots == 0`), so allocate
    // a 1-element sentinel instead of an unused `st.n_nodes * 4` byte zeroed Metal buffer (`Corpus::input` maps
    // `dead.len() < n_nodes` with `n_dead_roots == 0` to `None`).
    let dead: GpuBuffer<u32> = ctx.alloc_zeroed::<u32>(1)?;
    let wk: WellKnown = st.wk.clone();
    let hyg = HygieneCols { tok_ctx: st.tok_ctx, ctx_crate: st.ctx_crate, n_ctx: st.n_ctx };
    let corpus = Corpus {
        specs,
        parsed,
        crate_files: vec![0, ld.files.len()],
        crates: st.crates,
        mod_files: st.mod_files,
        dead,
        n_dead_roots: 0,
        wk,
        crate_sym_names: vec![],
        n_lex_symbols: n_syms,
    };
    Ok((corpus, hyg))
}
