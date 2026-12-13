//! Read-only view of one level's header arena (batch-local indices) and the marks written next to it.

use crate::toks::NONE;
use concorde_syntax::ast;
use std::sync::atomic::{AtomicU8, Ordering};

/// Bits of the per-node `mark` column and the per-token `strip` column.
pub mod mark {
    /// Node: stripped by cfg together with its whole subtree. Token: inside such a node, or inside a `cfg_if!` /
    /// `cfg_select!` branch that was not selected.
    pub const DEAD: u8 = 1;
    /// Node: an `ATTR` that carries no meaning any more (inert name, a `cfg` that held, a `cfg_attr` whose
    /// predicate is false). Token: part of an attribute with an inert name (anywhere, also inside macro bodies).
    pub const INERT: u8 = 2;
    /// Node: a `cfg_attr` whose predicate holds: replace it by its attributes (`attrs::effective`).
    pub const EXPAND: u8 = 4;
    /// Token only: a doc comment.
    pub const DOC: u8 = 8;
}

#[derive(Clone, Copy)]
pub struct ArenaView<'a> {
    pub head: &'a [u32],
    pub parent: &'a [u32],
    pub size: &'a [u32],
    pub tok_lo: &'a [u32],
    pub tok_hi: &'a [u32],
    pub payload: &'a [u32],
    /// This level's slice of the global `mark` column.
    pub mark: &'a [AtomicU8],
}

impl ArenaView<'_> {
    /// No nodes at all (a walk on tokens only).
    pub fn empty() -> ArenaView<'static> {
        ArenaView { head: &[], parent: &[], size: &[], tok_lo: &[], tok_hi: &[], payload: &[], mark: &[] }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.head.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.head.is_empty()
    }

    #[inline]
    pub fn kind(&self, i: usize) -> u16 {
        ast::kind_of(self.head[i])
    }

    #[inline]
    pub fn flags(&self, i: usize) -> u32 {
        ast::flags_of(self.head[i])
    }

    /// End of the subtree of `i` (exclusive).
    #[inline]
    pub fn end(&self, i: usize) -> usize {
        i + self.size[i] as usize
    }

    #[inline]
    pub fn is_dead(&self, i: usize) -> bool {
        self.mark[i].load(Ordering::Relaxed) & mark::DEAD != 0
    }

    /// Children of `i` in order.
    pub fn children(&self, i: usize) -> impl Iterator<Item = usize> + '_ {
        let end = self.end(i);
        let mut c = i + 1;
        std::iter::from_fn(move || {
            (c < end).then(|| {
                let r = c;
                c = c.saturating_add((self.size[c] as usize).max(1));
                r
            })
        })
    }

    /// The first child of `kind`, if any.
    pub fn child_of_kind(&self, i: usize, kind: u16) -> Option<usize> {
        self.children(i).find(|&c| self.kind(c) == kind)
    }

    /// The symbol payload of `i`, or `None` for `NONE`.
    pub fn sym(&self, i: usize) -> Option<u32> {
        let p = self.payload[i];
        (p != NONE).then_some(p)
    }
}
