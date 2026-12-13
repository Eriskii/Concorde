//! What the type stages consume: the AST arena and tokens, the resolver's tables, and the expansion's dead nodes.
//! Macro-generated items plug in by appearing in the arena like hand-written ones (concorde-expand parses its output into
//! the same arena); nothing here depends on how an item came to be.

use concorde_gpu::GpuBuffer;
use concorde_resolve::{ArenaView, Resolved};

/// Token facts the stages read (attribute arguments, literals, ABI strings, symbol text). All per token, byte offsets
/// into `src`.
#[derive(Clone, Copy)]
pub struct TokenView<'a> {
    pub kind: &'a GpuBuffer<u8>,
    pub aux: &'a GpuBuffer<u32>,
    pub lo: &'a GpuBuffer<u32>,
    pub hi: &'a GpuBuffer<u32>,
    pub src: &'a GpuBuffer<u8>,
}

/// Symbol ids of the attribute names the shaders compare with (`consts::attr::NAMES`). A name that never occurs in the
/// sources is `NONE` (nothing then matches it).
#[derive(Clone, Debug)]
pub struct TyWellKnown {
    pub attrs: [u32; crate::consts::attr::N_SYMS],
}

impl TyWellKnown {
    /// Looks every name up with `find` (text to symbol id).
    pub fn from_lookup(mut find: impl FnMut(&str) -> Option<u32>) -> Self {
        let mut attrs = [crate::consts::NONE; crate::consts::attr::N_SYMS];
        for (i, n) in crate::consts::attr::NAMES.iter().enumerate() {
            attrs[i] = find(n).unwrap_or(crate::consts::NONE);
        }
        attrs[crate::consts::attr::SYM_OUTPUT] = find("Output").unwrap_or(crate::consts::NONE);
        attrs[crate::consts::attr::SYM_STATIC] = find("static").unwrap_or(crate::consts::NONE);
        attrs[crate::consts::attr::SYM_ANON] = find("_").unwrap_or(crate::consts::NONE);
        TyWellKnown { attrs }
    }
}

/// Inputs of `lower_headers`.
#[derive(Clone, Copy)]
pub struct TyInput<'a> {
    pub arena: ArenaView<'a>,
    /// Number of arena nodes (the capacity when the count lives on the GPU).
    pub n_nodes: usize,
    /// Per arena node, nonzero = stripped by cfg.
    pub dead: Option<&'a GpuBuffer<u32>>,
    pub res: &'a Resolved,
    pub tokens: TokenView<'a>,
    pub wk: &'a TyWellKnown,
}
