//! Bodies in the merged arena: a parsed body leaf (`FN_BODY`, `CONST_INIT`) gets its body as its only child, with every
//! expanded macro node (expression, statement, pattern, type position) and every statement or expression an attribute
//! macro stands on replaced in place by the roots of its expansion, as a parse of the expanded text would give. Items declared inside the body are emitted as in headers
//! (their macro calls and derives, their own bodies), so the resolver gives them DefIds.
//!
//! Every body node whose subtree holds no item is marked `NOT_HEADER`: the type stage lowers item headers only, and
//! skips such nodes (its `dead` input), while the ancestors of a nested item stay visible so the item is lowered.

use super::{Cx, Queue, flag};
use concorde_expand::arena::{Arena, NONE};
use concorde_syntax::ast as k;
use std::cmp::Reverse;

fn is_stmt(kind: u16) -> bool {
    matches!(kind, k::STMT_LET | k::STMT_EXPR | k::STMT_SEMI | k::STMT_MACRO)
}

fn is_item(kind: u16) -> bool {
    ((k::MOD..=k::MACRO2).contains(&kind) && kind != k::FILE) || kind == k::MACRO_CALL || kind == k::REUSE
}

/// Zero-allocation iterator over the contiguous root nodes of a macro expansion under `parent`.
#[derive(Clone, Copy)]
pub(super) struct ExpRoots<'a> {
    arena: &'a Arena,
    parent: u32,
    cur: u32,
}

impl Iterator for ExpRoots<'_> {
    type Item = u32;

    #[inline]
    fn next(&mut self) -> Option<u32> {
        let r = self.cur;
        if r == NONE || (r as usize) >= self.arena.len() {
            return None;
        }
        let ru = r as usize;
        if self.arena.parent[ru] != self.parent {
            return None;
        }
        let sz = self.arena.size[ru];
        if sz == 0 {
            return None;
        }
        self.cur = r.saturating_add(sz);
        Some(r)
    }
}

impl<'a> Cx<'a> {
    /// The roots of the expansion of macro node `i` (contiguous, each with `i` as its parent), if it was expanded.
    #[inline]
    pub(super) fn exp_roots(&self, i: u32) -> Option<ExpRoots<'a>> {
        let e = self.exp_at[i as usize];
        if e == NONE {
            return None;
        }
        Some(ExpRoots { arena: &self.ex.arena, parent: i, cur: self.ex.expansions[e as usize].root })
    }

    /// The expansion of item `i` if its output is a list of statements (an attribute macro or custom derive on an
    /// item in statement position, `concorde-expand` `driver/attrs.rs`): its roots hang off the item, no `FILE`.
    pub(super) fn stmt_exp(&self, i: u32) -> Option<u32> {
        let e = self.exp_at[i as usize];
        if e == NONE {
            return None;
        }
        let root = self.ex.expansions[e as usize].root;
        (root != NONE && self.ex.arena.kind(root as usize) != k::FILE).then_some(e)
    }

    /// Emits what the expansions queued while emitting a body's items: the items they made, under `parent`.
    fn drain(&mut self, mut queue: Queue, parent: u32) {
        while let Some(Reverse((_, e))) = queue.pop() {
            let root = self.ex.expansions[e as usize].root;
            if root != NONE {
                for c in self.ex.arena.children(root as usize) {
                    self.item(c as u32, parent, &mut queue);
                }
            }
        }
    }

    /// Emits body node `i` (of the expander's arena) under `parent`.
    pub(super) fn body(&mut self, i: u32, parent: u32) {
        let ex = self.ex;
        let a = &ex.arena;
        let iu = i as usize;
        if ex.dead[iu] != 0 {
            self.dead += 1;
            return;
        }
        if !self.is_dirty(i) {
            // No item, macro or body below: every node is item-free.
            self.run(i, parent, flag::NOT_HEADER);
            return;
        }
        let kd = a.kind(iu);
        if is_item(kd) {
            // An attribute macro or custom derive on an item among statements expanded to statements: an
            // attribute's replace the item, a derive's follow it.
            let stmts = self.stmt_exp(i);
            if let Some(e) = stmts
                && ex.expansions[e as usize].macro_id != NONE
            {
                if let Some(roots) = self.exp_roots(i) {
                    for r in roots {
                        self.body(r, parent);
                    }
                }
                return;
            }
            let mut q = Queue::new();
            self.item(i, parent, &mut q);
            self.drain(q, parent);
            if stmts.is_some()
                && let Some(roots) = self.exp_roots(i)
            {
                for r in roots {
                    self.body(r, parent);
                }
            }
            return;
        }
        // `field_of!(T, f)`: the `TY_MACRO` stays, over the container type `T` (the checker reads the field path from
        // the call's tokens and makes the field representing type).
        if kd == k::TY_MACRO
            && self.is_field_of(self.exp_at[iu])
            && let Some(roots) = self.exp_roots(i)
        {
            let (ri, new) = self.push([a.head[iu], parent, 0, a.tok_lo[iu], a.tok_hi[iu], a.payload[iu], i, 0, 1]);
            for r in roots {
                self.body(r, new);
            }
            self.rows[ri][2] = self.n - new;
            self.rows[ri][7] |= flag::NOT_HEADER;
            return;
        }
        // A macro node, or a statement or expression an attribute macro replaced: the expansion in its place.
        if let Some(roots) = self.exp_roots(i) {
            for r in roots {
                self.body(r, parent);
            }
            return;
        }
        // `m!(..);` as a statement whose expansion is a list of statements: they replace the statement.
        if matches!(kd, k::STMT_SEMI | k::STMT_EXPR) {
            let mut inner = a.children(iu).filter(|&c| a.kind(c) != k::ATTR);
            if let (Some(m), None) = (inner.next(), inner.next())
                && a.kind(m) == k::E_MACRO
                && let Some(roots) = self.exp_roots(m as u32)
                && roots.clone().all(|r| is_stmt(a.kind(r as usize)))
            {
                let before = self.rows.len();
                for r in roots {
                    self.body(r, parent);
                }
                // The last statement of a `m!(..);` is a statement with a semicolon: the last row (a node or a run)
                // emitted at this level.
                if kd == k::STMT_SEMI
                    && let Some(l) = (before..self.rows.len()).rev().find(|&c| self.rows[c][1] == parent)
                    && self.rows[l][0] & 0xFFFF == k::STMT_EXPR as u32
                {
                    self.rows[l][0] = (self.rows[l][0] & !0xFFFF) | k::STMT_SEMI as u32;
                }
                return;
            }
        }
        let items = self.items;
        let (ri, new) = self.push([a.head[iu], parent, 0, a.tok_lo[iu], a.tok_hi[iu], a.payload[iu], i, 0, 1]);
        for c in a.children(iu) {
            self.body(c as u32, new);
        }
        self.rows[ri][2] = self.n - new;
        if self.items == items {
            self.rows[ri][7] |= flag::NOT_HEADER;
        }
    }
}
