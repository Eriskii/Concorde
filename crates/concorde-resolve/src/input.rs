//! What the resolver consumes. Everything is plain data that `concorde-load` and `concorde-expand` can produce; see
//! `FORMAT.md` for the contract in prose.

use crate::consts::{N_WK, NONE, PRIM_NAMES, wk};
use concorde_gpu::{GpuBuffer, Len};

/// The AST arena (see `concorde-syntax/AST.md`). Children of a node are contiguous inside its own subtree
/// (`[i, i + size[i])`), but nothing else about the order is assumed: subtrees added later (macro expansion,
/// parsed bodies) may sit anywhere as long as `parent` links are right.
#[derive(Clone, Copy)]
pub struct ArenaView<'a> {
    pub head: &'a GpuBuffer<u32>,
    pub parent: &'a GpuBuffer<u32>,
    pub size: &'a GpuBuffer<u32>,
    pub tok_lo: &'a GpuBuffer<u32>,
    pub tok_hi: &'a GpuBuffer<u32>,
    pub payload: &'a GpuBuffer<u32>,
    pub n_nodes: Len<'a>,
}

impl<'a> ArenaView<'a> {
    /// A view of the parser's arena.
    pub fn of(ast: &'a concorde_syntax::parse::Ast) -> Self {
        Self {
            head: &ast.head,
            parent: &ast.parent,
            size: &ast.size,
            tok_lo: &ast.tok_lo,
            tok_hi: &ast.tok_hi,
            payload: &ast.payload,
            n_nodes: Len::Host(ast.n_nodes),
        }
    }
}

/// One crate of the graph. The arena holds the nodes of crate `k` in `[node_lo, node_hi)`; crates are listed in
/// arena order and tile the arena.
#[derive(Clone, Debug, Default)]
pub struct CrateInfo {
    /// Symbol id of the crate's own name (the name its dependents use, e.g. `std`).
    pub name: u32,
    /// Arena node of the crate root file (`FILE`).
    pub root_node: u32,
    pub node_lo: u32,
    pub node_hi: u32,
    /// 2015, 2018, 2021 or 2024.
    pub edition: u32,
    pub no_core: bool,
    pub no_std: bool,
    /// The extern prelude: `(name symbol, crate index)`. Must contain every dependency under its source name and
    /// `core` (unless `no_core`) and `std` (unless `no_std`/`no_core`), like rustc's. `extern crate` items in the
    /// crate root are added by the resolver.
    pub extern_prelude: Vec<(u32, u32)>,
    /// Crates whose macros are in this crate's `#[macro_use]` prelude (`#[macro_use] extern crate x;` in the
    /// root, plus the injected `std`).
    pub macro_use: Vec<u32>,
}

/// `mod name;` resolved to its file by `concorde-load`: the `MOD` node (without body) and the `FILE` node holding
/// the module's items. Sorted by `file_node`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ModFile {
    pub decl_node: u32,
    pub file_node: u32,
}

/// Symbol ids of the names the shaders compare against. Missing names are `NONE` (nothing then matches).
#[derive(Clone, Debug)]
pub struct WellKnown {
    pub syms: [u32; N_WK],
    /// `std`, `core`, `prelude`, `rust_2015`.. `rust_2024` for the injected prelude paths.
    pub std: u32,
    pub core: u32,
    pub prelude: u32,
    pub rust_edition: [u32; 4],
}

impl Default for WellKnown {
    fn default() -> Self {
        Self { syms: [NONE; N_WK], std: NONE, core: NONE, prelude: NONE, rust_edition: [NONE; 4] }
    }
}

impl WellKnown {
    /// Fills the table by looking every name up with `find` (text to symbol id).
    pub fn from_lookup(mut find: impl FnMut(&str) -> Option<u32>) -> Self {
        let mut w = Self::default();
        let mut get = |name: &str| find(name).unwrap_or(NONE);
        w.syms[wk::MACRO_EXPORT] = get("macro_export");
        w.syms[wk::MACRO_USE] = get("macro_use");
        w.syms[wk::PRELUDE_IMPORT] = get("prelude_import");
        w.syms[wk::NON_EXHAUSTIVE] = get("non_exhaustive");
        w.syms[wk::NO_IMPLICIT_PRELUDE] = get("no_implicit_prelude");
        w.syms[wk::BUILTIN_MACRO] = get("rustc_builtin_macro");
        w.syms[wk::DOLLAR_CRATE] = get("$crate");
        w.syms[wk::UNDERSCORE] = concorde_lex::sym::UNDERSCORE;
        for (i, p) in PRIM_NAMES.iter().enumerate() {
            w.syms[wk::PRIM0 + i] = get(p);
        }
        w.std = get("std");
        w.core = get("core");
        w.prelude = get("prelude");
        for (i, e) in ["rust_2015", "rust_2018", "rust_2021", "rust_2024"].iter().enumerate() {
            w.rust_edition[i] = get(e);
        }
        w
    }
}

/// Hygiene data: `tok_ctx[t]` is the syntax context of token `t` (0 = root). `ctx_crate[c]` is the crate whose
/// root `$crate` denotes for tokens of context `c` (`NONE` if the context has no `$crate`). Expansion supplies
/// both; without them every token is in the root context. With `n_ctx > 0` (the number of contexts) the same buffer
/// holds a second table after the first: `ctx_crate[n_ctx + c]` is the arena node of the definition of the innermost
/// `macro` (2.0, opaque) that context `c` went through, `NONE` if none; the body resolver resolves a path such a
/// macro wrote, that the call site leaves unresolved, in the module of that definition (def-site hygiene). A third
/// table follows: `ctx_crate[2 * n_ctx + c]` is the parent of `c` if `c`'s mark is that of a `macro_rules!` declared
/// inside a body, else `NONE` (hygiene of locals: such a macro's body sees the locals in scope where it is declared),
/// and a fourth: `ctx_crate[3 * n_ctx + c]` is the arena node of that macro's definition (`NONE` if none), so only
/// the locals visible there are seen.
#[derive(Clone, Copy)]
pub struct Hygiene<'a> {
    pub tok_ctx: &'a GpuBuffer<u32>,
    pub ctx_crate: &'a GpuBuffer<u32>,
    pub n_ctx: u32,
}

/// Everything `resolve_headers` needs.
pub struct ResolveInput<'a> {
    pub arena: ArenaView<'a>,
    pub crates: &'a [CrateInfo],
    pub mod_files: &'a [ModFile],
    /// Per arena node, nonzero = this node was stripped (cfg); the whole subtree is dead.
    pub dead: Option<&'a GpuBuffer<u32>>,
    pub hygiene: Option<Hygiene<'a>>,
    pub wk: &'a WellKnown,
    /// Number of distinct symbols (ids are `< n_symbols`).
    pub n_symbols: usize,
}
