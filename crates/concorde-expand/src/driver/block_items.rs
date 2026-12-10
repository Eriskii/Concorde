//! Items inside function bodies (`fn`, `struct`, `enum`, `impl`, `const`, `static`, `use`, ...). The header stages only
//! see the item tree, and function bodies are opaque leaves until asked for, so a block-level item has no `DefId`
//! unless its body was parsed before the headers are resolved. `expand_block_item_bodies` does that for the bodies
//! whose tokens may hold an item at statement position (a cheap token scan; false positives only cost a parse), and
//! hoists the items into an anonymous module the header stages see (`hoist_block_items`).
//!
//! Parsing a body here does not decide whether it is compiled: every body is parsed later anyway, and one parsed here
//! is simply found parsed (`body_root`).

use super::*;
use crate::parse::FragParser;
use concorde_lex::sym::*;
use std::collections::HashSet;

/// Nesting levels of fn-in-fn bodies searched (each level is one more parse batch).
const MAX_LEVELS: usize = 8;

impl Expander {
    /// `FN_BODY` leaves (not dead, not parsed) among the nodes `range` with an item at block level, or a statement
    /// macro that can make items there. The token scans run on the pool. A deferred body (made by a macro template)
    /// is asked through the first instance of its template region: instances of one region differ only in what the
    /// arguments put into it.
    pub fn block_item_leaves(&mut self, range: std::ops::Range<usize>) -> Vec<u32> {
        let ims = self.item_macro_names();
        let mut plain: Vec<u32> = vec![];
        let mut deferred: Vec<(u32, usize)> = vec![];
        for i in range {
            if self.arena.kind(i) != k::FN_BODY || self.dead[i] != 0 || self.body_root.contains_key(&(i as u32)) {
                continue;
            }
            let (a, b) = (self.arena.tok_lo[i] as usize, self.arena.tok_hi[i] as usize);
            if b <= a + 1 || b > self.toks.len() {
                continue;
            }
            match self.deferred_at(a as u32) {
                Some(d) => deferred.push((i as u32, d)),
                None if b > a + 2 => plain.push(i as u32),
                None => {}
            }
        }
        // Parallel scan of the plain bodies, in chunks of leaves (result order is the leaf order).
        const CHUNK: usize = 256;
        let n = plain.len().div_ceil(CHUNK);
        let hits: Vec<std::sync::Mutex<Vec<u32>>> = (0..n).map(|_| Default::default()).collect();
        let next = std::sync::atomic::AtomicUsize::new(0);
        {
            let ex = &*self;
            let work = |_id: usize| {
                loop {
                    let c = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if c >= n {
                        break;
                    }
                    let mine = &plain[c * CHUNK..((c + 1) * CHUNK).min(plain.len())];
                    let h: Vec<u32> = mine
                        .iter()
                        .copied()
                        .filter(|&l| {
                            let (a, b) = (ex.arena.tok_lo[l as usize] as usize, ex.arena.tok_hi[l as usize] as usize);
                            ex.scan_items(a, b, &ims)
                        })
                        .collect();
                    *hits[c].lock().unwrap() = h;
                }
            };
            if n >= 4 && self.pool.threads() > 1 {
                self.pool.run(&work);
            } else {
                work(0);
            }
        }
        let mut out: Vec<u32> = hits.into_iter().flat_map(|m| m.into_inner().unwrap()).collect();
        let mut verdict: HashMap<(u32, u32), bool> = HashMap::new();
        for (leaf, d) in deferred {
            let DeferKind::Rules { pc, .. } = self.deferred[d].kind else { continue };
            let key = (self.expansions[self.deferred[d].exp as usize].arm, pc);
            let yes = match verdict.get(&key) {
                Some(&v) => v,
                None => {
                    let v = match self.body_tokens(d) {
                        Ok((lo, hi)) => self.scan_items(lo, hi, &ims),
                        Err(_) => false,
                    };
                    verdict.insert(key, v);
                    v
                }
            };
            if yes {
                out.push(leaf);
            }
        }
        out
    }

    fn scan_items(&self, a: usize, b: usize, ims: &HashSet<u32>) -> bool {
        let t = &self.toks;
        (a + 1..b).any(|j| {
            item_at(t, &self.src, j, b)
                || (t.kind[j] == kind::IDENT && is_punct(t, &self.src, j + 1, b"!") && ims.contains(&t.aux[j]))
        })
    }

    /// Names of the (non-builtin) macros whose definition has an item keyword (`fn`, `struct`, `impl`, ...), or calls
    /// such a macro (a fixpoint: `const_assert!` calls `const_panic!`): a call of one in a body may put items there
    /// (`const_panic!`, `const_eval_select!`, `thread_local!`). By name only, so a false positive costs a parse.
    fn item_macro_names(&self) -> HashSet<u32> {
        let t = &self.toks;
        let mut out = HashSet::new();
        let mut calls: Vec<(u32, Vec<u32>)> = vec![];
        for m in &self.macros {
            if m.builtin != 0 || m.def_node as usize >= self.arena.len() {
                continue;
            }
            let (a, b) =
                (self.arena.tok_lo[m.def_node as usize] as usize, self.arena.tok_hi[m.def_node as usize] as usize);
            let b = b.min(t.len());
            let items = (a..b).any(|j| {
                t.kind[j] == kind::IDENT
                    && t.flags[j] & F_RAW == 0
                    && matches!(t.aux[j], KW_FN | KW_STRUCT | KW_ENUM | KW_IMPL | KW_TRAIT | KW_STATIC | KW_MOD | UNION)
            });
            if items {
                out.insert(m.name);
            } else {
                let called: Vec<u32> = (a..b.saturating_sub(1))
                    .filter(|&j| t.kind[j] == kind::IDENT && is_punct(t, &self.src, j + 1, b"!"))
                    .map(|j| t.aux[j])
                    .collect();
                if !called.is_empty() {
                    calls.push((m.name, called));
                }
            }
        }
        for _ in 0..8 {
            let before = out.len();
            for (name, called) in &calls {
                if !out.contains(name) && called.iter().any(|c| out.contains(c)) {
                    out.insert(*name);
                }
            }
            if out.len() == before {
                break;
            }
        }
        out
    }

    /// Parses and expands the bodies that may contain block-level items and hoists their items, level by level (the
    /// bodies of hoisted fns are searched next). Returns the number of bodies parsed.
    pub fn expand_block_item_bodies(&mut self, syn: &mut dyn FragParser) -> Result<usize, String> {
        let mut range = 0..self.arena.len();
        let mut total = 0;
        for _ in 0..MAX_LEVELS {
            let leaves = self.block_item_leaves(range.clone());
            if leaves.is_empty() {
                break;
            }
            total += leaves.len();
            self.expand_bodies(syn, &leaves)?;
            let from = self.arena.len();
            for &leaf in &leaves {
                self.hoist_block_items(leaf);
            }
            range = from..self.arena.len();
        }
        Ok(total)
    }
}

/// Item kinds that are hoisted (macro definitions stay in the body: only its own expansion uses them).
fn is_item_kind(kd: u16) -> bool {
    matches!(
        kd,
        k::MOD
            | k::EXTERN_CRATE
            | k::USE
            | k::FN
            | k::STRUCT
            | k::UNION
            | k::ENUM
            | k::TRAIT
            | k::IMPL
            | k::TYPE_ALIAS
            | k::CONST
            | k::STATIC
            | k::EXTERN_BLOCK
    )
}

impl Expander {
    /// Makes the items of the parsed body under `leaf` visible to the header stages: each block that holds items
    /// becomes an anonymous inline module `mod {block#k} { use super::*; <copies of its items> <inner blocks> }`,
    /// nested like the blocks, whose token range is the block's (the checker finds a body path's scope by the
    /// innermost such block). The tree is registered as a macro-less expansion of the leaf, so the splice emits the
    /// outer modules as children of the fn, as it does for the output of a derive. `super::*` brings in what the
    /// enclosing scope has (rustc's block scopes fall back the same way). The copies keep their token ranges (a def
    /// is found by its first token), their `dead` bits and their expansions (derives, item macros).
    fn hoist_block_items(&mut self, leaf: u32) {
        let Some(&root) = self.body_root.get(&leaf) else { return };
        if self.exp_of.contains_key(&leaf) {
            return;
        }
        // Walk the body with the stack of enclosing blocks: items go to their innermost block, blocks with items
        // remember the nearest enclosing block with items.
        let mut items: Vec<(usize, usize)> = vec![]; // (item, block)
        let mut stack: Vec<(usize, Option<usize>)> = vec![(root as usize, None)];
        while let Some((x, blk)) = stack.pop() {
            if self.dead[x] != 0 {
                continue;
            }
            if x != root as usize && is_item_kind(self.arena.kind(x)) {
                if let Some(b) = blk {
                    items.push((x, b));
                }
                continue;
            }
            let blk = if self.arena.kind(x) == k::E_BLOCK { Some(x) } else { blk };
            let mut kids: Vec<usize> = self.arena.children(x).collect();
            // Statements and expressions that were macro calls: the roots of the expansion.
            if let Some(&e) = self.exp_of.get(&(x as u32)) {
                let mut r = self.expansions[e as usize].root;
                while r != NONE && (r as usize) < self.arena.len() && self.arena.parent[r as usize] == x as u32 {
                    kids.push(r as usize);
                    r += self.arena.size[r as usize];
                }
            }
            stack.extend(kids.into_iter().rev().map(|c| (c, blk)));
        }
        if items.is_empty() {
            return;
        }
        // The blocks with items, in document order of their first item, and each one's parent block with items
        // (an ancestor in the arena or through expansion links).
        let mut blocks: Vec<usize> = vec![];
        for &(_, b) in &items {
            if !blocks.contains(&b) {
                blocks.push(b);
            }
        }
        let parent_of = |ex: &Expander, b: usize| -> Option<usize> {
            let mut x = ex.arena.parent[b];
            for _ in 0..4096 {
                if x == NONE || x == leaf {
                    return None;
                }
                if blocks.contains(&(x as usize)) {
                    return Some(x as usize);
                }
                x = ex.arena.parent[x as usize];
            }
            None
        };
        let parents: Vec<Option<usize>> = blocks.iter().map(|&b| parent_of(self, b)).collect();
        let (tlo, thi) = (self.arena.tok_lo[leaf as usize], self.arena.tok_hi[leaf as usize]);
        let mut seg = Arena::default();
        let mut orig: Vec<u32> = vec![];
        let file = push_row(&mut seg, &mut orig, k::FILE, 0, NONE, NONE, tlo, thi);
        // Depth-first over the block tree.
        let mut todo: Vec<(usize, u32)> =
            (0..blocks.len()).rev().filter(|&i| parents[i].is_none()).map(|i| (i, file)).collect();
        let mut opened: Vec<(u32, u32, usize)> = vec![]; // (mod row, item list row, block index)
        while let Some((bi, under)) = todo.pop() {
            // Close the modules that are not ancestors of this one.
            while let Some(&(m, il, _)) = opened.last() {
                if m == under || il == under {
                    break;
                }
                close(&mut seg, m, il);
                opened.pop();
            }
            let b = blocks[bi];
            let name = self.syms.intern(&mut self.src, format!("{{block#{bi}}}").as_bytes());
            let (blo, bhi) = (self.arena.tok_lo[b], self.arena.tok_hi[b]);
            let md = push_row(&mut seg, &mut orig, k::MOD, concorde_syntax::ast::F_INLINE, name, under, blo, bhi);
            let il = push_row(&mut seg, &mut orig, k::ITEM_LIST, 0, NONE, md, blo, bhi);
            let us = push_row(&mut seg, &mut orig, k::USE, 0, NONE, il, blo, blo + 1);
            let ut = push_row(
                &mut seg,
                &mut orig,
                concorde_syntax::ast::USE_TREE,
                concorde_syntax::ast::F_GLOB,
                NONE,
                us,
                blo,
                blo + 1,
            );
            push_row(&mut seg, &mut orig, k::PATH_SEG, 0, KW_SUPER, ut, blo, blo + 1);
            seg.size[ut as usize] = 2;
            seg.size[us as usize] = 3;
            for &(it, owner) in &items {
                if owner != b {
                    continue;
                }
                let (a, e) = (it, self.arena.end(it));
                let off = seg.head.len() as u32 - it as u32;
                for j in a..e {
                    seg.head.push(self.arena.head[j]);
                    seg.parent.push(if j == a { il } else { self.arena.parent[j].wrapping_add(off) });
                    seg.size.push(self.arena.size[j]);
                    seg.tok_lo.push(self.arena.tok_lo[j]);
                    seg.tok_hi.push(self.arena.tok_hi[j]);
                    seg.payload.push(self.arena.payload[j]);
                    orig.push(j as u32);
                }
            }
            opened.push((md, il, bi));
            for ci in (0..blocks.len()).rev() {
                if parents[ci] == Some(b) {
                    todo.push((ci, il));
                }
            }
        }
        while let Some((m, il, _)) = opened.pop() {
            close(&mut seg, m, il);
        }
        seg.size[file as usize] = seg.head.len() as u32;
        let base = self.arena.append(&seg, 0, NONE);
        self.dead.resize(self.arena.len(), 0);
        for (c, &o) in orig.iter().enumerate() {
            if o == NONE {
                continue;
            }
            self.dead[base + c] = self.dead[o as usize];
            if let Some(&e) = self.exp_of.get(&o) {
                self.exp_of.insert((base + c) as u32, e);
            }
        }
        let i = self.expansions.len() as u32;
        self.expansions.push(Exp {
            node: leaf,
            macro_id: NONE,
            lo: 0,
            hi: 0,
            root: base as u32,
            arm: 0,
            ctx_base: 0,
            args: (0, 0),
        });
        self.exp_of.insert(leaf, i);
    }
}

/// Appends a synthetic node (its original is `NONE`).
#[allow(clippy::too_many_arguments)]
fn push_row(seg: &mut Arena, orig: &mut Vec<u32>, kd: u16, fl: u32, pay: u32, parent: u32, lo: u32, hi: u32) -> u32 {
    seg.head.push(kd as u32 | fl << 16);
    seg.parent.push(parent);
    seg.size.push(1);
    seg.tok_lo.push(lo);
    seg.tok_hi.push(hi);
    seg.payload.push(pay);
    orig.push(NONE);
    seg.head.len() as u32 - 1
}

/// Sets the subtree sizes of a finished module and its item list.
fn close(seg: &mut Arena, md: u32, il: u32) {
    let n = seg.head.len() as u32;
    seg.size[md as usize] = n - md;
    seg.size[il as usize] = n - il;
}

fn is_kw(t: &Toks, j: usize, kw: u32) -> bool {
    t.kind[j] == kind::IDENT && t.flags[j] & F_RAW == 0 && t.aux[j] == kw
}

fn is_ident(t: &Toks, j: usize) -> bool {
    t.kind[j] == kind::IDENT
}

fn is_punct(t: &Toks, src: &Source, j: usize, c: &[u8]) -> bool {
    t.kind[j] == kind::PUNCT && src.text(t.lo[j], t.hi[j]) == c
}

/// Whether the token before `j` ends a statement, opens a block, closes an attribute or is a doc comment (so `j`
/// starts a statement).
fn stmt_start(t: &Toks, src: &Source, j: usize) -> bool {
    let p = j - 1;
    match t.kind[p] {
        kind::CLOSE_BRACE | kind::OPEN_BRACE | kind::CLOSE_BRACKET | kind::DOC => true,
        kind::PUNCT => src.text(t.lo[p], t.hi[p]) == b";",
        _ => false,
    }
}

/// Whether token `j` starts an item at statement position (or is a modifier of one), or names a brace-delimited
/// statement macro (`cfg_if::cfg_if! { .. }`, `thread_local! { .. }`) that may expand to items.
fn item_at(t: &Toks, src: &Source, j: usize, end: usize) -> bool {
    if t.kind[j] != kind::IDENT || t.flags[j] & F_RAW != 0 || j + 2 >= end {
        return false;
    }
    let (a, n) = (t.aux[j], j + 1);
    if is_punct(t, src, n, b"!") && t.kind[n + 1] == kind::OPEN_BRACE {
        // Back over the path `a::b::name`.
        let mut s = j;
        while s >= 3 && is_punct(t, src, s - 1, b":") && is_punct(t, src, s - 2, b":") && is_ident(t, s - 3) {
            s -= 3;
        }
        return stmt_start(t, src, s);
    }
    let modifier = t.kind[j - 1] == kind::IDENT
        && t.flags[j - 1] & F_RAW == 0
        && matches!(t.aux[j - 1], KW_PUB | KW_UNSAFE | KW_EXTERN);
    if !(modifier || stmt_start(t, src, j)) {
        return false;
    }
    match a {
        KW_FN => is_ident(t, n) || is_kw(t, n, KW_FN),
        KW_CONST | KW_STATIC => {
            is_ident(t, n) && !is_kw(t, n, KW_MOVE) && !is_kw(t, n, KW_ASYNC) && !is_kw(t, n, KW_UNSAFE)
                || is_kw(t, n, KW_FN)
        }
        KW_UNSAFE => is_kw(t, n, KW_FN) || is_kw(t, n, KW_IMPL) || is_kw(t, n, KW_TRAIT) || is_kw(t, n, KW_EXTERN),
        KW_STRUCT | KW_ENUM | KW_IMPL | KW_USE | KW_TRAIT | KW_MOD | KW_TYPE | KW_PUB | KW_EXTERN => true,
        UNION => is_ident(t, n),
        _ => false,
    }
}
