//! Merging a parsed segment into the arena and scanning it, on all cores: the segment is appended column by column
//! in parallel chunks, then `#[cfg]` is evaluated on every attribute (chunks collect the subtrees to strip) and
//! the nodes are classified (chunks collect macro definitions, invocations, derives and `mod name;` declarations).
//! Events are applied serially in node order, so the result is the one a single pass would give.

use super::defs::MacroDecl;
use super::jobs::SyncSlotPtr;
use super::*;
use crate::arena::{Seg, k};
use crate::cfg::CfgCx;
use crate::program::Program;
use concorde_cpu::RawSlice;

/// Nodes per chunk of the parallel passes.
const CHUNK: usize = 8192;
/// Fewer chunks than this are scanned on the calling thread.
const PAR_CHUNKS: usize = 4;

/// Subtrees stripped by `#[cfg]` (node ranges), diagnostics, classified events, `EXTERN_CRATE`/`USE_TREE`
/// candidates, and attribute-macro `k::ATTR` candidates for one chunk.
type ScanResult = (Vec<(u32, u32)>, Vec<Diag>, Vec<(u32, Ev)>, Vec<u32>, Vec<u32>);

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
        self.append_parsed_inner(seg, tok_base, root_parent, false).0
    }

    /// Appends `seg` (parsed from a token slice starting at global token `tok_base`) to the arena and returns
    /// `(first node index, root nodes where seg.parent == NONE)`, avoiding a second pass over `arena.parent` in
    /// `roots_from`. Roots get `root_parent`.
    pub(crate) fn append_parsed_roots(&mut self, seg: Seg<'_>, tok_base: u32, root_parent: u32) -> (usize, Vec<u32>) {
        self.append_parsed_inner(seg, tok_base, root_parent, true)
    }

    fn append_parsed_inner(
        &mut self,
        seg: Seg<'_>,
        tok_base: u32,
        root_parent: u32,
        collect_roots: bool,
    ) -> (usize, Vec<u32>) {
        let base = self.arena.len();
        let n = seg.len();
        if n < 2 * CHUNK {
            let roots = if collect_roots {
                seg.parent.iter().enumerate().filter(|&(_, &p)| p == NONE).map(|(i, _)| (base + i) as u32).collect()
            } else {
                vec![]
            };
            self.arena.append(seg, tok_base, root_parent);
            return (base, roots);
        }
        let a = &mut self.arena;
        let cols = [&mut a.head, &mut a.parent, &mut a.size, &mut a.tok_lo, &mut a.tok_hi, &mut a.payload];
        // SAFETY: capacity was reserved; chunks write disjoint ranges of the spare capacity.
        let [head, parent, size, tok_lo, tok_hi, payload] = cols.map(|v| {
            v.reserve(n);
            RawSlice::new(unsafe { v.as_mut_ptr().add(base) }, n)
        });
        let n_chunks = n.div_ceil(CHUNK);
        let mut chunk_roots: Vec<Vec<u32>> = if collect_roots { vec![vec![]; n_chunks] } else { vec![] };
        let root_ptr = SyncSlotPtr::new(chunk_roots.as_mut_ptr());
        self.pool.for_each_claimed(n_chunks, 0, |c| {
            let lo = c * CHUNK;
            let hi = (lo + CHUNK).min(n);
            let base32 = base as u32;
            let mut local_roots = vec![];
            // SAFETY: chunk `lo..hi` of each destination column and slot `c` of `chunk_roots` belong to this worker.
            unsafe {
                head.slice_mut(lo, hi).copy_from_slice(&seg.head[lo..hi]);
                size.slice_mut(lo, hi).copy_from_slice(&seg.size[lo..hi]);
                for (d, &s) in tok_lo.slice_mut(lo, hi).iter_mut().zip(&seg.tok_lo[lo..hi]) {
                    *d = s.wrapping_add(tok_base);
                }
                for (d, &s) in tok_hi.slice_mut(lo, hi).iter_mut().zip(&seg.tok_hi[lo..hi]) {
                    *d = s.wrapping_add(tok_base);
                }
                if collect_roots {
                    for (off, (d, &p)) in parent.slice_mut(lo, hi).iter_mut().zip(&seg.parent[lo..hi]).enumerate() {
                        if p == NONE {
                            *d = root_parent;
                            local_roots.push((base + lo + off) as u32);
                        } else {
                            *d = p.wrapping_add(base32);
                        }
                    }
                } else {
                    for (d, &p) in parent.slice_mut(lo, hi).iter_mut().zip(&seg.parent[lo..hi]) {
                        *d = if p == NONE { root_parent } else { p.wrapping_add(base32) };
                    }
                }
                let dp = payload.slice_mut(lo, hi);
                if tok_base == 0 {
                    dp.copy_from_slice(&seg.payload[lo..hi]);
                } else {
                    for ((&h, &pl), d) in seg.head[lo..hi].iter().zip(&seg.payload[lo..hi]).zip(dp.iter_mut()) {
                        *d = pl.wrapping_add(if Arena::payload_is_token_of(h, pl) { tok_base } else { 0 });
                    }
                }
                if collect_roots {
                    root_ptr.write(c, local_roots);
                }
            }
        });
        let a = &mut self.arena;
        // SAFETY: every node of `base..base + n` was written.
        unsafe {
            for v in [&mut a.head, &mut a.parent, &mut a.size, &mut a.tok_lo, &mut a.tok_hi, &mut a.payload] {
                v.set_len(base + n);
            }
        }
        let roots = if collect_roots {
            let total_roots: usize = chunk_roots.iter().map(Vec::len).sum();
            let mut out = Vec::with_capacity(total_roots);
            for v in chunk_roots {
                out.extend_from_slice(&v);
            }
            out
        } else {
            vec![]
        };
        (base, roots)
    }

    /// Applies `#[cfg]` to and scans the node ranges (whole subtrees), then, repeatedly, the files that `mod name;`
    /// declarations in them linked.
    pub(crate) fn kill_scan(&mut self, ranges: Vec<(usize, usize)>) {
        let mut ranges = ranges;
        let mut all_chunks: Vec<(usize, usize)> = vec![];
        let mut attr_cands: Vec<u32> = vec![];
        let check_attrs = self.any_attr_names();
        // Alias names indexed so far (never triggers a renames scan during `kill_scan`). Attributes using an alias
        // added later are caught by the full `attr_scan` below when `alias_rev` changed.
        let cached_aliases = if check_attrs { self.cached_use_aliases(|al| al.clone()) } else { Default::default() };
        let mut macro_nodes: Vec<u32> = vec![];
        let initial_scan = self.renames_upto_is_zero();
        let mut initial_uses: Vec<u32> = vec![];
        let mut linked_wave = false;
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
            let total_nodes: usize = ranges.iter().map(|&(lo, hi)| hi - lo).sum();
            // Fused cfg + classify + use-prescan + attr-candidate pass: one memory sweep over the arena chunks. Any
            // events whose nodes (or derive attributes) are killed by this wave's `#[cfg]` results are filtered after
            // `self.dead` updates.
            let collect_uses = initial_scan || (!linked_wave && ranges.len() == 1);
            let results: Vec<ScanResult> = if n < PAR_CHUNKS || total_nodes < PAR_CHUNKS * CHUNK {
                chunks.iter().map(|&(lo, hi)| self.scan_chunk(lo, hi, collect_uses, check_attrs, &cached_aliases)).collect()
            } else {
                self.par_map_blocks(n, 1, 256, |c| {
                    self.scan_chunk(chunks[c].0, chunks[c].1, collect_uses, check_attrs, &cached_aliases)
                })
            };
            let mut any_kills = false;
            let (mut n_evs, mut n_uses, mut n_ac) = (0usize, 0usize, 0usize);
            for (_, _, es, us, ac) in &results {
                n_evs += es.len();
                if collect_uses {
                    n_uses += us.len();
                }
                if check_attrs {
                    n_ac += ac.len();
                }
            }
            let mut evs: Vec<(u32, Ev)> = Vec::with_capacity(n_evs);
            let mut uses: Vec<u32> = Vec::with_capacity(n_uses);
            if check_attrs && n_ac > 0 {
                attr_cands.reserve(n_ac);
            }
            for (ks, ds, es, us, ac) in results {
                if !ks.is_empty() {
                    any_kills = true;
                    // Clamped: after a parse error (which the front stops at once the round ends) a size may be off,
                    // even wrap.
                    let len = self.dead.len();
                    for (a, b) in ks {
                        let a = (a as usize).min(len);
                        self.dead[a..(b as usize).clamp(a, len)].fill(1);
                    }
                }
                self.diags.extend(ds);
                evs.extend(es);
                if collect_uses {
                    uses.extend(us);
                }
                if check_attrs {
                    attr_cands.extend(ac);
                }
            }
            if initial_scan {
                initial_uses.extend(uses);
            } else if collect_uses {
                let (lo, hi) = ranges[0];
                if !uses.is_empty() {
                    self.bump_item_epoch();
                }
                self.record_scanned_uses(lo, hi, uses);
            }
            if linked_wave && !initial_scan {
                self.note_linked_uses(&ranges);
                self.bump_item_epoch();
            }
            if any_kills {
                self.bump_item_epoch();
                evs.retain(|&(i, ev)| {
                    self.dead[i as usize] == 0 && (!matches!(ev, Ev::Derive) || self.has_derive(i as usize))
                });
            }
            let held_from = self.pm.as_ref().map_or(u16::MAX, |p| p.held_from);
            let mut item_ev = false;
            for (i, ev) in evs {
                match ev {
                    Ev::Macro => {
                        macro_nodes.push(i);
                        item_ev = true;
                    }
                    // A call that was expanded already (chained, see `chain.rs`) has its expansion attached.
                    Ev::Call => {
                        if !self.exp_of.contains_key(&i) {
                            if held_from != u16::MAX && self.crate_of(i) >= held_from {
                                self.pm.as_mut().unwrap().held_calls.push(i);
                            } else {
                                self.pending.push(i);
                                item_ev = true;
                            }
                        }
                    }
                    Ev::Body => self.body_pending.push(i),
                    Ev::Derive => {
                        if held_from != u16::MAX && self.crate_of(i) >= held_from {
                            self.pm.as_mut().unwrap().held_derives.push(i);
                        } else {
                            self.derive_pending.push(i);
                            item_ev = true;
                        }
                    }
                    Ev::Link => {
                        self.link_mod(i as usize);
                        item_ev = true;
                    }
                    Ev::Invis => self.arena.head[i as usize] |= crate::arena::F_PAREN_INVISIBLE << 16,
                }
            }
            if item_ev {
                self.bump_item_epoch();
            }
            all_chunks.extend_from_slice(&chunks);
            ranges = std::mem::take(&mut self.linked)
                .into_iter()
                .map(|f| (f as usize, self.arena.end(f as usize)))
                .collect();
            linked_wave = true;
        }
        if initial_scan {
            if !initial_uses.is_empty() {
                self.bump_item_epoch();
            }
            self.record_initial_uses(self.arena.len(), initial_uses);
        }
        // Compile all macro definitions discovered across every wave in one parallel batch (before `attr_scan`),
        // committing them in exact wave/node order.
        if !macro_nodes.is_empty() {
            let decls: Vec<MacroDecl> = macro_nodes
                .into_iter()
                .filter(|&n| self.dead[n as usize] == 0)
                .filter_map(|n| self.macro_decl(n as usize))
                .collect();
            let to_compile: Vec<&MacroDecl> = decls.iter().collect();
            let compiled = self.compile_decls(&to_compile);
            for (d, r) in decls.into_iter().zip(compiled) {
                self.commit_macro(d, r);
            }
        }
        // Scan attribute macros after all reachable submodule files have been linked and cfg-evaluated, so
        // `resolve_path` / `with_renames` never scans unlinked preloaded files. When no new `macro_attr` rules were
        // compiled in this wave, inspect only the matching `k::ATTR` candidates collected during `scan_chunk`.
        if self.attr_rule_names.len() != self.attr_names_scanned
            || !check_attrs
            || self.use_aliases_rev() != self.attr_alias_rev_scanned
        {
            self.attr_scan(&all_chunks);
        } else {
            self.attr_scan_cands(&attr_cands);
        }
    }

    /// Compiles the definitions, on the pool if there are enough of them.
    fn compile_decls(&self, decls: &[&MacroDecl]) -> Vec<Result<Program, crate::compile::CompileError>> {
        if decls.len() < 8 {
            decls.iter().map(|d| self.compile_decl(d)).collect()
        } else {
            self.par_map_blocks(decls.len(), 1, 256, |j| self.compile_decl(decls[j]))
        }
    }

    /// Fused `#[cfg]` evaluation, node classification, optional `EXTERN_CRATE`/`USE_TREE` collection, and optional
    /// attribute-macro candidate collection over `lo..hi`, in node order.
    fn scan_chunk(
        &self,
        lo: usize,
        hi: usize,
        collect_uses: bool,
        check_attrs: bool,
        cached_aliases: &concorde_cpu::FxSet<u32>,
    ) -> ScanResult {
        let (mut kills, mut diags, mut evs, mut uses, mut attr_cands) = (vec![], vec![], vec![], vec![], vec![]);
        let a = &self.arena;
        // Consecutive `#[cfg]` attributes in an 8K-node chunk usually share an enclosing `FILE` or `MOD`; cache its
        // crate id to avoid walking to the crate root + hashing `root_crate` on every `#[cfg]`.
        let mut cached_anc = NONE;
        let mut cached_cr = 0usize;
        let mut crate_of_cached = |i: usize| -> usize {
            let mut anc = a.parent[i];
            while anc != NONE && !matches!(a.kind(anc as usize), k::FILE | k::MOD) {
                anc = a.parent[anc as usize];
            }
            if anc != NONE {
                if anc == cached_anc {
                    return cached_cr;
                }
                let cr = self.crate_of(anc) as usize;
                cached_anc = anc;
                cached_cr = cr;
                cr
            } else {
                self.crate_of(i as u32) as usize
            }
        };
        // Scan `a.head[lo..hi]` linearly first with a 256-bit kind bitmask so ~96% of expression/path/type nodes
        // skip out before entering the `match` or touching `self.dead[i]`.
        const MASK_BASE: [u64; 4] = scan_kind_mask(false);
        const MASK_USES: [u64; 4] = scan_kind_mask(true);
        let mask = if collect_uses { &MASK_USES } else { &MASK_BASE };
        for (off, &h) in a.head[lo..hi].iter().enumerate() {
            let kd = (h & 0xFFFF) as u16;
            if kd >= 256 || (mask[(kd >> 6) as usize] & (1u64 << (kd & 63))) == 0 {
                continue;
            }
            match kd {
                k::ATTR => {
                    let i = lo + off;
                    if self.dead[i] != 0 {
                        continue;
                    }
                    if check_attrs
                        && self.attr_maybe_matches(i, |s| self.attr_name(s) || cached_aliases.contains(&s))
                    {
                        attr_cands.push(i as u32);
                    }
                    // A doc comment a `macro_rules!` call's arguments held, transcribed as the `#[doc = r".."]`
                    // attribute its matcher saw (`round::docs_as_attrs`; its `doc` spans the comment, whether the
                    // `#[..]` around it came from the call or from the macro's `#[$m]`): inert, and as a doc comment it
                    // made no node, so it is dropped again (an item of 150 such attributes ran the resolver's attribute
                    // scan out of fuel, and the front redid its resolution).
                    let p = a.payload[i];
                    if p == self.names.doc && self.is_desugared_doc(self.attr_content(i).0) {
                        kills.push((i as u32, (i + a.size[i] as usize) as u32));
                    } else if a.flags(i) & 1 == 0
                        && (p == concorde_lex::sym::S_TEST
                            || (self.names.bench != NONE && p == self.names.bench)
                            || p == self.names.cfg_attr
                            || matches!(a.tok_hi[i].saturating_sub(a.tok_lo[i]), 13 | 15))
                        && {
                            let par = a.parent[i];
                            par != NONE && a.kind(par as usize) == k::FN
                        }
                        && self.test_attr_strips(i, crate_of_cached(i))
                    {
                        // Outside `cfg(test)`, `#[test]` and `#[bench]` remove their fn (rustc's `expand_test_or_bench`
                        // returns nothing unless the crate is built with `--test`): num-bigint's `#[test] fn
                        // test_u32_u128` calls a fn that only `cfg(test)` declares.
                        let item = a.parent[i];
                        kills.push((item, a.end(item as usize) as u32));
                    } else if p == self.names.cfg || p == self.names.cfg_attr {
                        let (clo, chi) = self.attr_content(i);
                        if chi > clo + 2 {
                            let cx = CfgCx { t: &self.toks, src: &self.src, syms: &self.syms };
                            let cr = crate_of_cached(i);
                            let res = if p == self.names.cfg {
                                if self.toks.flags[clo] & F_RAW == 0 && kind::is_open(self.toks.kind[clo + 1]) {
                                    cx.eval(&self.crates[cr].cfg, clo + 2, chi - 1)
                                } else {
                                    Ok(true)
                                }
                            } else {
                                self.eval_cfg_attr_cfgs(&cx, cr, clo, chi)
                            };
                            match res {
                                Ok(false) => {
                                    let (target, end) = self.cfg_target(i);
                                    // A false `#![cfg]` / `#![cfg_attr(..., cfg(...))]` of a crate root empties the
                                    // crate (rustc keeps the crate, without items or attributes); of a module file, it
                                    // removes the module.
                                    let crate_root =
                                        a.kind(target) == k::FILE && self.root_crate.contains_key(&(target as u32));
                                    kills.push((target as u32 + crate_root as u32, end as u32));
                                }
                                Ok(true) => {}
                                Err(e) => diags.push(Diag { node: i as u32, msg: format!("cfg: {}", e.0) }),
                            }
                        }
                    }
                }
                k::MACRO_RULES | k::MACRO2 => {
                    let i = lo + off;
                    if self.dead[i] == 0 {
                        evs.push((i as u32, Ev::Macro));
                    }
                }
                k::MACRO_CALL => {
                    let i = lo + off;
                    if self.dead[i] == 0 {
                        evs.push((i as u32, Ev::Call));
                    }
                }
                k::E_MACRO | k::STMT_MACRO | k::PAT_MACRO | k::TY_MACRO => {
                    let i = lo + off;
                    if self.dead[i] == 0 {
                        evs.push((i as u32, Ev::Body));
                    }
                }
                k::STRUCT | k::ENUM | k::UNION => {
                    let i = lo + off;
                    if self.dead[i] == 0 && self.has_derive(i) {
                        evs.push((i as u32, Ev::Derive));
                    }
                }
                k::MOD => {
                    let i = lo + off;
                    if self.dead[i] == 0 && !a.children(i).any(|c| a.kind(c) == k::ITEM_LIST) {
                        evs.push((i as u32, Ev::Link));
                    }
                    if collect_uses {
                        uses.push(i as u32);
                    }
                }
                k::E_PAREN | k::TY_PAREN => {
                    let i = lo + off;
                    if self.dead[i] == 0 && self.toks.flags[a.tok_lo[i] as usize] & F_INVIS != 0 {
                        evs.push((i as u32, Ev::Invis));
                    }
                }
                k::EXTERN_CRATE | super::scope::USE_TREE => {
                    if collect_uses {
                        uses.push((lo + off) as u32);
                    }
                }
                _ => {}
            }
        }
        (kills, diags, evs, uses, attr_cands)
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
}

const fn scan_kind_mask(collect_uses: bool) -> [u64; 4] {
    const BASE: &[u16] = &[
        k::ATTR,
        k::MACRO_RULES,
        k::MACRO2,
        k::MACRO_CALL,
        k::E_MACRO,
        k::STMT_MACRO,
        k::PAT_MACRO,
        k::TY_MACRO,
        k::STRUCT,
        k::ENUM,
        k::UNION,
        k::MOD,
        k::E_PAREN,
        k::TY_PAREN,
    ];
    let mut m = [0u64; 4];
    let mut i = 0;
    while i < BASE.len() {
        let kd = BASE[i] as usize;
        assert!(kd < 256);
        m[kd >> 6] |= 1u64 << (kd & 63);
        i += 1;
    }
    if collect_uses {
        let ex = k::EXTERN_CRATE as usize;
        let ut = super::scope::USE_TREE as usize;
        assert!(ex < 256 && ut < 256);
        m[ex >> 6] |= 1u64 << (ex & 63);
        m[ut >> 6] |= 1u64 << (ut & 63);
    }
    m
}
