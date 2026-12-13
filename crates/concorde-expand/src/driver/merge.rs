//! Merging a parsed segment into the arena and scanning it, on all cores: the segment is appended column by column
//! in parallel chunks, then `#[cfg]` is evaluated on every attribute (chunks collect the subtrees to strip) and
//! the nodes are classified (chunks collect macro definitions, invocations, derives and `mod name;` declarations).
//! Events are applied serially in node order, so the result is the one a single pass would give.

use super::defs::MacroDecl;
use super::*;
use crate::arena::{Seg, k};
use crate::cfg::CfgCx;
use crate::program::Program;
use concorde_cpu::RawSlice;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Nodes per chunk of the parallel passes.
const CHUNK: usize = 8192;

/// Subtrees stripped by `#[cfg]` (node ranges) and the errors found, for one chunk.
type CfgResult = (Vec<(u32, u32)>, Vec<Diag>);

#[derive(Clone, Copy)]
enum Ev {
    Macro,
    Call,
    Body,
    Derive,
    Link,
    /// A parenthesized node that is an invisible group (`F_PAREN_INVISIBLE`).
    Invis,
}

impl Expander {
    /// Appends `seg` (parsed from a token slice starting at global token `tok_base`) to the arena and returns the
    /// index of its first node. Roots get `root_parent`.
    pub(crate) fn append_parsed(&mut self, seg: Seg<'_>, tok_base: u32, root_parent: u32) -> usize {
        let base = self.arena.len();
        let n = seg.len();
        if n < 2 * CHUNK {
            return self.arena.append(seg, tok_base, root_parent);
        }
        let a = &mut self.arena;
        a.head.reserve(n);
        a.parent.reserve(n);
        a.size.reserve(n);
        a.tok_lo.reserve(n);
        a.tok_hi.reserve(n);
        a.payload.reserve(n);
        // SAFETY: capacity was reserved; chunks write disjoint ranges of the spare capacity.
        let (head, parent, size, tok_lo, tok_hi, payload) = unsafe {
            (
                RawSlice::new(a.head.as_mut_ptr().add(base), n),
                RawSlice::new(a.parent.as_mut_ptr().add(base), n),
                RawSlice::new(a.size.as_mut_ptr().add(base), n),
                RawSlice::new(a.tok_lo.as_mut_ptr().add(base), n),
                RawSlice::new(a.tok_hi.as_mut_ptr().add(base), n),
                RawSlice::new(a.payload.as_mut_ptr().add(base), n),
            )
        };
        let next = AtomicUsize::new(0);
        let n_chunks = n.div_ceil(CHUNK);
        let work = |_id: usize| {
            loop {
                let c = next.fetch_add(1, Ordering::Relaxed);
                if c >= n_chunks {
                    break;
                }
                for i in c * CHUNK..((c + 1) * CHUNK).min(n) {
                    let is_tok = Arena::payload_is_token_of(seg.head[i], seg.payload[i]);
                    // SAFETY: node `i` of the destination belongs to this chunk only.
                    unsafe {
                        head.set(i, seg.head[i]);
                        parent.set(i, if seg.parent[i] == NONE { root_parent } else { seg.parent[i] + base as u32 });
                        size.set(i, seg.size[i]);
                        tok_lo.set(i, seg.tok_lo[i] + tok_base);
                        tok_hi.set(i, seg.tok_hi[i] + tok_base);
                        payload.set(i, if is_tok { seg.payload[i] + tok_base } else { seg.payload[i] });
                    }
                }
            }
        };
        self.pool.run_claimed(&work);
        let a = &mut self.arena;
        // SAFETY: every node of `base..base + n` was written.
        unsafe {
            a.head.set_len(base + n);
            a.parent.set_len(base + n);
            a.size.set_len(base + n);
            a.tok_lo.set_len(base + n);
            a.tok_hi.set_len(base + n);
            a.payload.set_len(base + n);
        }
        base
    }

    /// Applies `#[cfg]` to and scans the node ranges (whole subtrees), then, repeatedly, the files that `mod name;`
    /// declarations in them linked.
    pub(crate) fn kill_scan(&mut self, ranges: Vec<(usize, usize)>) {
        let mut ranges = ranges;
        while !ranges.is_empty() {
            self.dead.resize(self.arena.len(), 0);
            let mut chunks: Vec<(usize, usize)> = vec![];
            for &(lo, hi) in &ranges {
                let mut a = lo;
                while a < hi {
                    chunks.push((a, (a + CHUNK).min(hi)));
                    a += CHUNK;
                }
            }
            let n = chunks.len();
            // Phase 1: cfg. Chunks list the subtrees to strip, in node order.
            let kills: Vec<Mutex<CfgResult>> = (0..n).map(|_| Mutex::new(Default::default())).collect();
            let next = AtomicUsize::new(0);
            {
                let ex = &*self;
                let work = |_id: usize| {
                    loop {
                        let c = next.fetch_add(1, Ordering::Relaxed);
                        if c >= n {
                            break;
                        }
                        *kills[c].lock().unwrap() = ex.cfg_chunk(chunks[c].0, chunks[c].1);
                    }
                };
                self.par_chunks(n, &work);
            }
            for m in kills {
                let (ks, ds) = m.into_inner().unwrap();
                // Clamped: after a parse error (which the front stops at once the round ends) a size may be off,
                // even wrap.
                let len = self.dead.len();
                for (a, b) in ks {
                    let a = (a as usize).min(len);
                    self.dead[a..(b as usize).clamp(a, len)].fill(1);
                }
                self.diags.extend(ds);
            }
            // Phase 2: classify.
            let evs: Vec<Mutex<Vec<(u32, Ev)>>> = (0..n).map(|_| Mutex::new(vec![])).collect();
            let next = AtomicUsize::new(0);
            {
                let ex = &*self;
                let work = |_id: usize| {
                    loop {
                        let c = next.fetch_add(1, Ordering::Relaxed);
                        if c >= n {
                            break;
                        }
                        *evs[c].lock().unwrap() = ex.classify_chunk(chunks[c].0, chunks[c].1);
                    }
                };
                self.par_chunks(n, &work);
            }
            let evs: Vec<(u32, Ev)> = evs.into_iter().flat_map(|m| m.into_inner().unwrap()).collect();
            // Macro definitions compile independently; they are added in node order.
            let mut decl_of: Vec<Option<MacroDecl>> =
                evs.iter().filter(|e| matches!(e.1, Ev::Macro)).map(|e| self.macro_decl(e.0 as usize)).collect();
            let to_compile: Vec<&MacroDecl> = decl_of.iter().flatten().collect();
            let mut compiled = self.compile_decls(&to_compile).into_iter();
            decl_of.reverse();
            for (i, ev) in evs {
                match ev {
                    Ev::Macro => {
                        if let Some(d) = decl_of.pop().unwrap() {
                            self.commit_macro(d, compiled.next().unwrap());
                        }
                    }
                    // A call that was expanded already (chained, see `chain.rs`) has its expansion attached.
                    Ev::Call => {
                        if !self.exp_of.contains_key(&i) {
                            self.pending.push(i);
                        }
                    }
                    Ev::Body => self.body_pending.push(i),
                    Ev::Derive => self.derive_pending.push(i),
                    Ev::Link => self.link_mod(i as usize),
                    Ev::Invis => self.arena.head[i as usize] |= crate::arena::F_PAREN_INVISIBLE << 16,
                }
            }
            self.attr_scan(&chunks);
            ranges = std::mem::take(&mut self.linked)
                .into_iter()
                .map(|f| (f as usize, self.arena.end(f as usize)))
                .collect();
        }
    }

    /// Compiles the definitions, on the pool if there are enough of them.
    fn compile_decls(&self, decls: &[&MacroDecl]) -> Vec<Result<Program, crate::compile::CompileError>> {
        let n = decls.len();
        let slots: Vec<Mutex<Option<Result<Program, crate::compile::CompileError>>>> =
            (0..n).map(|_| Mutex::new(None)).collect();
        let next = AtomicUsize::new(0);
        let work = |_id: usize| {
            loop {
                let j = next.fetch_add(1, Ordering::Relaxed);
                if j >= n {
                    break;
                }
                *slots[j].lock().unwrap() = Some(self.compile_decl(decls[j]));
            }
        };
        if n >= 24 && self.pool.threads() > 1 {
            self.pool.run_claimed(&work);
        } else {
            work(0);
        }
        slots.into_iter().map(|m| m.into_inner().unwrap().unwrap()).collect()
    }

    /// Runs `work` on the pool if there are enough chunks to be worth it.
    fn par_chunks(&self, n: usize, work: &(dyn Fn(usize) + Sync)) {
        if n >= 4 && self.pool.threads() > 1 {
            self.pool.run_claimed(work);
        } else {
            work(0);
        }
    }

    /// Subtrees stripped by `#[cfg]` attributes among nodes `lo..hi`, and the errors found.
    fn cfg_chunk(&self, lo: usize, hi: usize) -> CfgResult {
        let (mut kills, mut diags) = (vec![], vec![]);
        for i in lo..hi {
            if self.arena.kind(i) != k::ATTR || self.dead[i] != 0 {
                continue;
            }
            // A doc comment a `macro_rules!` call's arguments held, transcribed as the `#[doc = r".."]` attribute
            // its matcher saw (`round::docs_as_attrs`; its `doc` spans the comment, whether the `#[..]` around it
            // came from the call or from the macro's `#[$m]`): inert, and as a doc comment it made no node, so it is
            // dropped again (an item of 150 such attributes ran the resolver's attribute scan out of fuel, and the
            // front redid its resolution).
            if self.arena.payload[i] == self.names.doc && self.is_desugared_doc(self.attr_content(i).0) {
                kills.push((i as u32, (i + self.arena.size[i] as usize) as u32));
                continue;
            }
            let p = self.arena.payload[i];
            if (p == concorde_lex::sym::S_TEST || p == self.names.bench) && self.test_attr_strips(i) {
                // Outside `cfg(test)`, `#[test]` and `#[bench]` remove their fn (rustc's `expand_test_or_bench`
                // returns nothing unless the crate is built with `--test`): num-bigint's `#[test] fn test_u32_u128`
                // calls a fn that only `cfg(test)` declares.
                let item = self.arena.parent[i];
                kills.push((item, self.arena.end(item as usize) as u32));
                continue;
            }
            if p != self.names.cfg {
                continue;
            }
            let (clo, chi) = self.attr_content(i);
            // `cfg ( pred )`
            if chi <= clo + 2 {
                continue;
            }
            let cx = CfgCx { t: &self.toks, src: &self.src, syms: &self.syms };
            let cr = self.crate_of(i as u32) as usize;
            match cx.eval(&self.crates[cr].cfg, clo + 2, chi - 1) {
                Ok(false) => {
                    let (target, end) = self.cfg_target(i);
                    // A false `#![cfg]` of a crate root empties the crate (rustc keeps the crate, without items or
                    // attributes); of a module file, it removes the module.
                    let crate_root =
                        self.arena.kind(target) == k::FILE && self.root_crate.contains_key(&(target as u32));
                    kills.push((target as u32 + crate_root as u32, end as u32));
                }
                Ok(true) => {}
                Err(e) => diags.push(Diag { node: i as u32, msg: format!("cfg: {}", e.0) }),
            }
        }
        (kills, diags)
    }

    /// Whether token `t` is the `doc` of a doc comment written as an attribute (`desugar_docs`: its span is the
    /// comment's, where a written `doc` spans its three letters).
    fn is_desugared_doc(&self, t: usize) -> bool {
        if t >= self.toks.len() {
            return false;
        }
        let (lo, hi) = (self.toks.lo[t], self.toks.hi[t]);
        self.toks.kind[t] == kind::IDENT && hi > lo + 3 && {
            let s = self.src.text(lo, hi);
            s.starts_with(b"///") || s.starts_with(b"//!") || s.starts_with(b"/**") || s.starts_with(b"/*!")
        }
    }

    /// What `scan` would do for nodes `lo..hi`, as events in node order.
    fn classify_chunk(&self, lo: usize, hi: usize) -> Vec<(u32, Ev)> {
        let mut v = vec![];
        let a = &self.arena;
        for i in lo..hi {
            if self.dead[i] != 0 {
                continue;
            }
            match a.kind(i) {
                k::MACRO_RULES | k::MACRO2 => v.push((i as u32, Ev::Macro)),
                k::MACRO_CALL => v.push((i as u32, Ev::Call)),
                k::E_MACRO | k::STMT_MACRO | k::PAT_MACRO | k::TY_MACRO => v.push((i as u32, Ev::Body)),
                k::STRUCT | k::ENUM | k::UNION => {
                    if self.has_derive(i) {
                        v.push((i as u32, Ev::Derive));
                    }
                }
                k::MOD if !a.children(i).any(|c| a.kind(c) == k::ITEM_LIST) => v.push((i as u32, Ev::Link)),
                k::E_PAREN | k::TY_PAREN if self.toks.flags[a.tok_lo[i] as usize] & F_INVIS != 0 => {
                    v.push((i as u32, Ev::Invis))
                }
                _ => {}
            }
        }
        v
    }
}
