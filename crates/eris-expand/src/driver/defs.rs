//! Scanning a freshly added part of the arena: cfg stripping, macro definitions, invocations, derives, modules.

use super::*;
use crate::arena::k;
use crate::cfg::CfgCx;
use crate::compile::{Env, Rules, compile_macro};
use crate::program::*;

impl Expander {
    /// Evaluates `#[cfg]` on the nodes `lo..hi` and marks what it strips (and what `cfg_attr` hides is handled by
    /// `effective_attrs`). `lo..hi` must be whole subtrees.
    pub fn kill_pass(&mut self, lo: usize, hi: usize) {
        self.dead.resize(self.arena.len(), 0);
        let mut i = lo;
        while i < hi {
            if self.arena.kind(i) == k::ATTR && self.dead[i] == 0 {
                let p = self.arena.payload[i];
                if p == self.names.cfg {
                    let (clo, chi) = self.attr_content(i);
                    // `cfg ( pred )`
                    if chi > clo + 2 {
                        let cx = CfgCx { t: &self.toks, src: &self.src, syms: &self.syms };
                        let cr = self.crate_of(i as u32) as usize;
                        match cx.eval(&self.crates[cr].cfg, clo + 2, chi - 1) {
                            Ok(false) => {
                                let mut target = self.arena.parent[i] as usize;
                                if self.arena.flags(i) & 1 != 0 && self.arena.kind(target) == k::ITEM_LIST {
                                    target = self.arena.parent[target] as usize;
                                }
                                let e = self.arena.end(target);
                                for d in &mut self.dead[target..e] {
                                    *d = 1;
                                }
                            }
                            Ok(true) => {}
                            Err(e) => self.diags.push(Diag { node: i as u32, msg: format!("cfg: {}", e.0) }),
                        }
                    }
                }
            }
            i += 1;
        }
    }

    /// Attribute contents of `n` after resolving `cfg_attr`, as token ranges.
    pub fn effective_attrs(&self, n: usize) -> Vec<(usize, usize)> {
        let mut out = vec![];
        let cr = self.crate_of(n as u32) as usize;
        let cx = CfgCx { t: &self.toks, src: &self.src, syms: &self.syms };
        for c in self.arena.children(n) {
            if self.arena.kind(c) != k::ATTR || self.arena.flags(c) & 1 != 0 {
                continue;
            }
            let (lo, hi) = self.attr_content(c);
            self.push_attr(&cx, cr, lo, hi, &mut out);
        }
        out
    }

    fn push_attr(&self, cx: &CfgCx, cr: usize, lo: usize, hi: usize, out: &mut Vec<(usize, usize)>) {
        if lo < hi && self.toks.kind[lo] == kind::IDENT && self.toks.aux[lo] == self.names.cfg_attr && lo + 1 < hi {
            // cfg_attr ( pred , attr , attr )
            let (a, b) = (lo + 2, hi - 1);
            let mut parts = vec![];
            let mut start = a;
            let mut i = a;
            while i < b {
                if kind::is_open(self.toks.kind[i]) {
                    i = group_end(&self.toks.view(), i, b) + 1;
                    continue;
                }
                if self.toks.kind[i] == kind::PUNCT && self.toks.aux[i] == b',' as u32 {
                    parts.push((start, i));
                    start = i + 1;
                }
                i += 1;
            }
            if start < b {
                parts.push((start, b));
            }
            if parts.is_empty() {
                return;
            }
            if cx.eval(&self.crates[cr].cfg, parts[0].0, parts[0].1).unwrap_or(false) {
                for &(x, y) in &parts[1..] {
                    self.push_attr(cx, cr, x, y, out);
                }
            }
            return;
        }
        out.push((lo, hi));
    }

    /// Registers the definition at `node` (a `MACRO_RULES` or `MACRO2`).
    fn register_macro(&mut self, node: usize) {
        let a = &self.arena;
        let kind_ = a.kind(node);
        let delims: Vec<usize> = a.children(node).filter(|&c| a.kind(c) == k::DELIM).collect();
        if delims.is_empty() {
            return;
        }
        let name = a.payload[node];
        let crate_id = self.crate_of(node as u32);
        let inner = |d: usize| (a.tok_lo[d] as usize + 1, a.tok_hi[d] as usize - 1);
        let rules = if kind_ == k::MACRO2 && delims.len() == 2 {
            Rules::Single { args: inner(delims[0]), body: inner(delims[1]) }
        } else {
            let (lo, hi) = inner(delims[0]);
            Rules::Body { lo, hi }
        };
        let exported = kind_ == k::MACRO2 || self.node_has_attr(node, self.names.macro_export);
        let builtin = self.builtin_of(node);
        let id = self.macros.len() as u32;
        let compiled = if builtin != 0 {
            let off = self.prog.meta.len() as u32;
            self.prog.meta.push(0);
            self.prog.macros.push([self.prog.arms.len() as u32, 0, MK_BUILTIN, off]);
            Ok(id)
        } else {
            let env = Env { toks: &self.toks, src: &self.src, syms: &self.syms };
            let flags = if kind_ == k::MACRO2 { MK_MACRO2 | MF_OPAQUE } else { MK_RULES };
            compile_macro(&env, &mut self.prog, rules, flags)
        };
        match compiled {
            Ok(mid) => {
                debug_assert_eq!(mid, id);
                self.macros.push(MacroInfo {
                    name,
                    crate_id,
                    def_node: node as u32,
                    exported,
                    builtin,
                    opaque: kind_ == k::MACRO2,
                });
                self.by_name.entry(name).or_default().push(id);
                if exported {
                    self.exports.insert((crate_id, name), id);
                }
            }
            Err(e) => self
                .diags
                .push(Diag { node: node as u32, msg: format!("macro definition: {} (token {})", e.msg, e.tok) }),
        }
    }

    /// The builtin id of a definition carrying `#[rustc_builtin_macro]` (0 if it has none).
    fn builtin_of(&self, node: usize) -> u32 {
        for c in self.arena.children(node) {
            if self.arena.kind(c) == k::ATTR && self.arena.payload[c] == self.names.builtin_macro {
                let (lo, hi) = self.attr_content(c);
                // `rustc_builtin_macro` or `rustc_builtin_macro(name, ..)`.
                let name = if hi > lo + 2
                    && self.toks.kind[lo + 1] == kind::OPEN_PAREN
                    && self.toks.kind[lo + 2] == kind::IDENT
                {
                    self.sym_text(self.toks.aux[lo + 2])
                } else {
                    self.sym_text(self.arena.payload[node])
                };
                return crate::builtins::builtin_id(&name);
            }
        }
        0
    }

    /// Scans nodes `lo..hi` (whole subtrees, cfg already applied): registers definitions, queues invocations and
    /// derives, links file modules.
    pub fn scan(&mut self, lo: usize, hi: usize) {
        let mut i = lo;
        while i < hi {
            if self.dead[i] != 0 {
                i += self.arena.size[i] as usize;
                continue;
            }
            match self.arena.kind(i) {
                k::MACRO_RULES | k::MACRO2 => self.register_macro(i),
                k::MACRO_CALL => self.pending.push(i as u32),
                k::E_MACRO | k::STMT_MACRO | k::PAT_MACRO | k::TY_MACRO => self.body_pending.push(i as u32),
                k::STRUCT | k::ENUM | k::UNION => {
                    if self.has_derive(i) {
                        self.derive_pending.push(i as u32);
                    }
                }
                k::MOD if !self.arena.children(i).any(|c| self.arena.kind(c) == k::ITEM_LIST) => self.link_mod(i),
                _ => {}
            }
            i += 1;
        }
        self.scanned = hi;
    }

    fn has_derive(&self, n: usize) -> bool {
        let (d, dc) = (self.names.derive, self.names.derive_const);
        self.effective_attrs(n)
            .iter()
            .any(|&(lo, _)| self.toks.kind[lo] == kind::IDENT && (self.toks.aux[lo] == d || self.toks.aux[lo] == dc))
    }

    fn link_mod(&mut self, node: usize) {
        let Some(mut r) = self.mod_resolver.take() else { return };
        if let Some(file_root) = r(self, node as u32)
            && self.arena.parent[file_root as usize] == NONE
        {
            self.arena.parent[file_root as usize] = node as u32;
            self.linked.push(file_root);
        }
        self.mod_resolver = Some(r);
    }
}
