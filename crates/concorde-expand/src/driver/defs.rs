//! Scanning a freshly added part of the arena: cfg stripping, macro definitions, invocations, derives, modules.

use super::*;
use crate::arena::k;
use crate::cfg::CfgCx;
use crate::compile::{Env, Rules, compile_macro};
use crate::program::*;

/// A macro definition found in the tree.
pub(super) struct MacroDecl {
    pub node: u32,
    pub name: u32,
    pub crate_id: u16,
    pub macro2: bool,
    pub rules: Rules,
    pub exported: bool,
    pub local_inner_macros: bool,
    pub builtin: u32,
}

impl Expander {
    /// Peels balanced invisible parentheses (`F_INVIS`) wrapping token range `lo..hi` (as `macro_rules!` `$x:expr`
    /// transcription produces).
    pub(crate) fn strip_invis_parens(&self, mut lo: usize, mut hi: usize) -> (usize, usize) {
        let t = &self.toks;
        while hi > lo + 1
            && t.kind[lo] == kind::OPEN_PAREN
            && t.flags[lo] & F_INVIS != 0
            && group_end(&t.view(), lo, hi) == hi - 1
        {
            lo += 1;
            hi -= 1;
        }
        (lo, hi)
    }

    /// Final identifier symbol of a bare attribute (`test`, `bench`, `test_case`) or a Rust prelude-qualified path
    /// `(::)?(core|std)::prelude::(v1|rust_2015|rust_2018|rust_2021|rust_2024)::<name>`.
    pub(super) fn prelude_attr_sym(&self, lo: usize, hi: usize) -> Option<u32> {
        let t = &self.toks;
        if hi == lo + 1 {
            return (t.kind[lo] == kind::IDENT).then(|| t.aux[lo]);
        }
        let is_sep = |k: usize| {
            k + 1 < hi
                && t.kind[k] == kind::PUNCT
                && t.aux[k] == b':' as u32
                && t.kind[k + 1] == kind::PUNCT
                && t.aux[k + 1] == b':' as u32
        };
        let mut i = lo;
        if is_sep(i) {
            i += 2;
        }
        if i + 10 != hi
            || t.kind[i] != kind::IDENT
            || !is_sep(i + 1)
            || t.kind[i + 3] != kind::IDENT
            || !is_sep(i + 4)
            || t.kind[i + 6] != kind::IDENT
            || !is_sep(i + 7)
            || t.kind[i + 9] != kind::IDENT
        {
            return None;
        }
        let ok = matches!(self.syms.text(&self.src, t.aux[i]), b"core" | b"std")
            && self.syms.text(&self.src, t.aux[i + 3]) == b"prelude"
            && matches!(
                self.syms.text(&self.src, t.aux[i + 6]),
                b"v1" | b"rust_2015" | b"rust_2018" | b"rust_2021" | b"rust_2024"
            );
        ok.then(|| t.aux[i + 9])
    }

    /// Whether the attribute at `ATTR` node `i` is an outer `#[test]` / `#[bench]` (bare, prelude-qualified, or via
    /// `#[cfg_attr]`) on a fn of a crate without `cfg(test)`.
    pub(super) fn test_attr_strips(&self, i: usize, cr: usize) -> bool {
        let a = &self.arena;
        let item = a.parent[i];
        if a.flags(i) & 1 != 0 || item == NONE || a.kind(item as usize) != k::FN {
            return false;
        }
        if self.crates[cr].cfg.has("test") {
            return false;
        }
        let (lo, hi) = self.attr_content(i);
        let is_tb = |x: usize, y: usize| {
            self.prelude_attr_sym(x, y).is_some_and(|s| {
                s == concorde_lex::sym::S_TEST || (self.names.bench != NONE && s == self.names.bench)
            })
        };
        if a.payload[i] == self.names.cfg_attr {
            let cx = CfgCx { t: &self.toks, src: &self.src, syms: &self.syms };
            let mut eff = vec![];
            self.push_attr(&cx, cr, lo, hi, &mut eff);
            eff.iter().any(|&(x, y)| is_tb(x, y))
        } else {
            is_tb(lo, hi)
        }
    }

    /// The nodes a false `#[cfg]` at `ATTR` node `i` removes: its parent's subtree (an item, a statement, an arm, a
    /// field; for an inner attribute of an item list, the item that owns the list), or, for an attribute written before
    /// an expression that is not a statement (a call or method argument, an array or tuple element, an operand: a
    /// sibling `ATTR` just before that expression, AST.md), the attribute and that expression only. An attribute that
    /// an expression macro's expansion starts with (`m!(..)` expanding to `#[cfg(..)] { .. }`, bitflags'
    /// `__bitflags_expr_safe_attrs!`) removes the call where it stands, as rustc's optional expressions do (an array
    /// element, an argument): the expansion is attached after the arena's other nodes with the call as its parent,
    /// so the call's own subtree does not hold it; a call that is all of an outer call's expansion goes with it.
    pub(super) fn cfg_target(&self, i: usize) -> (usize, usize) {
        let a = &self.arena;
        let mut target = a.parent[i] as usize;
        let pk = a.kind(target);
        if pk == k::E_MACRO && i >= a.end(target) {
            let mut call = target;
            loop {
                let p = a.parent[call];
                if p == NONE || a.kind(p as usize) != k::E_MACRO || call < a.end(p as usize) {
                    return (call, a.end(call));
                }
                call = p as usize;
            }
        }
        let next = i + a.size[i].max(1) as usize;
        let sibling_style = a.flags(i) & 1 == 0
            && (k::E_LIT..=k::E_USE).contains(&pk)
            && !matches!(pk, k::ARM | k::E_FIELD_INIT)
            && next < a.len()
            && a.parent[next] as usize == target;
        if sibling_style {
            // The element's other attributes go with it (`f(a, #[cfg(false)] #[allow(x)] b)` is `f(a)`).
            let (mut e, end) = (next, a.end(target));
            while e < end && a.kind(e) == k::ATTR {
                e = a.end(e);
            }
            return (i, if e < end { a.end(e).min(end) } else { end });
        }
        if a.flags(i) & 1 != 0 && pk == k::ITEM_LIST {
            target = a.parent[target] as usize;
        }
        (target, a.end(target))
    }

    /// Attribute contents of `n` after resolving `cfg_attr`, as token ranges.
    pub fn effective_attrs(&self, n: usize) -> Vec<(usize, usize)> {
        let mut out = vec![];
        let mut cr: Option<usize> = None;
        let cx = CfgCx { t: &self.toks, src: &self.src, syms: &self.syms };
        for c in self.arena.children(n) {
            if self.arena.kind(c) != k::ATTR {
                break;
            }
            if self.arena.flags(c) & 1 != 0 {
                continue;
            }
            let (lo, hi) = self.attr_content(c);
            if lo < hi && self.toks.kind[lo] == kind::IDENT && self.toks.aux[lo] == self.names.cfg_attr && lo + 1 < hi {
                let cr = *cr.get_or_insert_with(|| self.crate_of(n as u32) as usize);
                self.push_attr(&cx, cr, lo, hi, &mut out);
            } else {
                out.push((lo, hi));
            }
        }
        out
    }

    pub(crate) fn push_attr(&self, cx: &CfgCx, cr: usize, lo: usize, hi: usize, out: &mut Vec<(usize, usize)>) {
        let (lo, hi) = self.strip_invis_parens(lo, hi);
        if lo + 2 < hi
            && self.toks.kind[lo] == kind::IDENT
            && self.toks.flags[lo] & F_RAW == 0
            && self.toks.aux[lo] == self.names.cfg_attr
            && kind::is_open(self.toks.kind[lo + 1])
        {
            // cfg_attr ( pred , attr , attr )
            let (a, b) = (lo + 2, hi - 1);
            let mut stack_parts = [(0usize, 0usize); 8];
            let mut n_stack = 0usize;
            let mut heap_parts: Vec<(usize, usize)> = Vec::new();
            let mut push_part = |p: (usize, usize)| {
                if n_stack < stack_parts.len() {
                    stack_parts[n_stack] = p;
                    n_stack += 1;
                } else {
                    if heap_parts.is_empty() {
                        heap_parts.reserve(16);
                        heap_parts.extend_from_slice(&stack_parts);
                    }
                    heap_parts.push(p);
                }
            };
            let mut start = a;
            let mut i = a;
            while i < b {
                if kind::is_open(self.toks.kind[i]) {
                    i = group_end(&self.toks.view(), i, b) + 1;
                    continue;
                }
                if self.toks.kind[i] == kind::PUNCT && self.toks.aux[i] == b',' as u32 {
                    if i > start {
                        push_part((start, i));
                    }
                    start = i + 1;
                }
                i += 1;
            }
            if start < b {
                push_part((start, b));
            }
            let parts: &[(usize, usize)] = if heap_parts.is_empty() { &stack_parts[..n_stack] } else { &heap_parts };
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

    /// Evaluates every `cfg(...)` attribute emitted by `cfg_attr(pred, a1, a2, ...)` (recursively through nested
    /// `cfg_attr`): returns `Ok(false)` if any active emitted `cfg(...)` predicate evaluates to `false`, `Ok(true)` if
    /// all hold (or if the outer predicate is false), or `Err` on a malformed predicate.
    pub(super) fn eval_cfg_attr_cfgs(
        &self,
        cx: &CfgCx,
        cr: usize,
        lo: usize,
        hi: usize,
    ) -> Result<bool, crate::cfg::CfgError> {
        let (lo, hi) = self.strip_invis_parens(lo, hi);
        let t = &self.toks;
        if lo + 2 >= hi || t.kind[lo] != kind::IDENT || t.flags[lo] & F_RAW != 0 || !kind::is_open(t.kind[lo + 1]) {
            return Ok(true);
        }
        let close = group_end(&t.view(), lo + 1, hi);
        if close >= hi {
            return Ok(true);
        }
        let (a, b) = (lo + 2, close);
        if t.aux[lo] == self.names.cfg {
            return cx.eval(&self.crates[cr].cfg, a, b);
        }
        if t.aux[lo] != self.names.cfg_attr {
            return Ok(true);
        }
        let mut stack_parts = [(0usize, 0usize); 8];
        let mut n_stack = 0usize;
        let mut heap_parts: Vec<(usize, usize)> = Vec::new();
        let mut push_part = |p: (usize, usize)| {
            if n_stack < stack_parts.len() {
                stack_parts[n_stack] = p;
                n_stack += 1;
            } else {
                if heap_parts.is_empty() {
                    heap_parts.reserve(16);
                    heap_parts.extend_from_slice(&stack_parts);
                }
                heap_parts.push(p);
            }
        };
        let (mut start, mut i) = (a, a);
        while i < b {
            if kind::is_open(t.kind[i]) {
                i = group_end(&t.view(), i, b) + 1;
                continue;
            }
            if t.kind[i] == kind::PUNCT && t.aux[i] == b',' as u32 {
                if i > start {
                    push_part((start, i));
                }
                start = i + 1;
            }
            i += 1;
        }
        if start < b {
            push_part((start, b));
        }
        let parts: &[(usize, usize)] = if heap_parts.is_empty() { &stack_parts[..n_stack] } else { &heap_parts };
        let Some(&(p0, p1)) = parts.first() else {
            return Ok(true);
        };
        if !cx.eval(&self.crates[cr].cfg, p0, p1)? {
            return Ok(true);
        }
        for &(x, y) in &parts[1..] {
            if !self.eval_cfg_attr_cfgs(cx, cr, x, y)? {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// Registers the definition at `node` (a `MACRO_RULES` or `MACRO2`).
    pub(super) fn register_macro(&mut self, node: usize) {
        if let Some(d) = self.macro_decl(node) {
            let r = self.compile_decl(&d);
            self.commit_macro(d, r);
        }
    }

    /// What the tree says about the definition at `node` (`None` for a malformed one).
    pub(super) fn macro_decl(&self, node: usize) -> Option<MacroDecl> {
        let a = &self.arena;
        let kind_ = a.kind(node);
        let macro2 = kind_ == k::MACRO2;
        let (mut d0, mut d1, mut n_delims) = (None, None, 0usize);
        let mut exported = macro2;
        let mut local_inner_macros = false;
        let mut builtin_attr = None;
        for c in a.children(node) {
            let ck = a.kind(c);
            if ck == k::DELIM {
                if n_delims == 0 {
                    d0 = Some(c);
                } else if n_delims == 1 {
                    d1 = Some(c);
                }
                n_delims += 1;
            } else if ck == k::ATTR {
                let p = a.payload[c];
                if p == self.names.macro_export {
                    exported = true;
                    let (lo, hi) = self.attr_content(c);
                    for i in lo..hi {
                        if self.toks.kind[i] == kind::IDENT
                            && self.syms.text(&self.src, self.toks.aux[i]) == b"local_inner_macros"
                        {
                            local_inner_macros = true;
                            break;
                        }
                    }
                } else if builtin_attr.is_none() && p == self.names.builtin_macro {
                    builtin_attr = Some(c);
                }
            }
        }
        let d0 = d0?;
        let inner = |d: usize| (a.tok_lo[d] as usize + 1, a.tok_hi[d] as usize - 1);
        let rules = if macro2 && n_delims == 2 {
            Rules::Single { args: inner(d0), body: inner(d1.unwrap()) }
        } else {
            let (lo, hi) = inner(d0);
            Rules::Body { lo, hi }
        };
        let crate_id = self.crate_of(node as u32);
        let name = a.payload[node];
        let builtin = if macro2 && self.crates[crate_id as usize].name == "core" {
            match self.syms.text(&self.src, name) {
                b"field_of" => crate::builtins::BI_FIELD_OF,
                b"type_ascribe" => crate::builtins::BI_TYPE_ASCRIBE,
                _ => self.builtin_of_attr(node, builtin_attr),
            }
        } else {
            self.builtin_of_attr(node, builtin_attr)
        };
        Some(MacroDecl {
            node: node as u32,
            name,
            crate_id,
            macro2,
            rules,
            exported,
            local_inner_macros,
            builtin,
        })
    }

    /// Macro transparency from `#[rustc_macro_transparency = ...]`: `0` default (opaque for `macro` 2.0), `1`
    /// `"semiopaque"` / `"semitransparent"`, `2` `"transparent"`.
    fn macro_transparency(&self, node: usize) -> u8 {
        let a = &self.arena;
        for c in a.children(node) {
            if a.kind(c) == k::ATTR && self.syms.text(&self.src, a.payload[c]) == b"rustc_macro_transparency" {
                let (lo, hi) = self.attr_content(c);
                for i in lo..hi {
                    let t = &self.toks;
                    if matches!(t.kind[i], kind::LIT_STR | kind::LIT_RAW_STR) {
                        match self.src.text(t.lo[i], t.hi[i]) {
                            b"\"transparent\"" => return 2,
                            b"\"semiopaque\"" | b"\"semitransparent\"" => return 1,
                            _ => {}
                        }
                    }
                }
            }
        }
        0
    }

    /// Whether `node` is defined inside a block or function body (block-local `macro` 2.0 definitions can reference
    /// locals from their enclosing function/block).
    fn in_body(&self, node: usize) -> bool {
        let a = &self.arena;
        let mut p = a.parent[node];
        for _ in 0..a.len() {
            if p == NONE {
                return false;
            }
            if matches!(a.kind(p as usize), k::FN_BODY | k::E_BLOCK) {
                return true;
            }
            p = a.parent[p as usize];
        }
        false
    }

    /// The crate that `$crate` (and edition) denotes for `d`'s rule tokens: the crate of the innermost
    /// non-proc-macro macro that wrote them (e.g. `unic-langid-macros`'s `langid!` emitting `proc_macro_call!` via
    /// `proc-macro-hack`), else `d.crate_id`.
    fn token_crate(&self, d: &MacroDecl) -> u16 {
        if d.builtin != 0 {
            return d.crate_id;
        }
        let lo = match d.rules {
            Rules::Body { lo, .. } => lo,
            Rules::Single { args, .. } => args.0,
        };
        let mut ctx = self.toks.ctx.get(lo).copied().unwrap_or(0);
        for _ in 0..64 {
            let Some(m) = self.hyg.dollar_crate_macro(ctx) else { break };
            if (m as usize) < self.macros.len() && !self.pm_is(m) {
                return self.macros[m as usize].crate_id;
            }
            ctx = self.hyg.ctx[ctx as usize].parent;
        }
        d.crate_id
    }

    /// Compiles a definition into a program of its own (position independent until `Program::append`).
    pub(super) fn compile_decl(&self, d: &MacroDecl) -> Result<Program, crate::compile::CompileError> {
        let mut prog = Program::default();
        if d.builtin != 0 {
            prog.meta.push(0);
            prog.macros.push([0, 0, MK_BUILTIN, 0]);
        } else {
            let env = Env { toks: &self.toks, src: &self.src, syms: &self.syms };
            // A `macro` is opaque unless `#[rustc_macro_transparency = "transparent"]` (or block-local inside a
            // body, where def-site locals live in the enclosing block's context) or `"semiopaque"` (like `macro_rules!`).
            let transp = if d.macro2 { self.macro_transparency(d.node as usize) } else { 0 };
            let mut flags = if !d.macro2 {
                MK_RULES
            } else if transp == 2 || self.in_body(d.node as usize) {
                MK_MACRO2 | MF_TRANSPARENT
            } else if transp == 1 {
                MK_MACRO2
            } else {
                MK_MACRO2 | MF_OPAQUE
            };
            // The edition of the definition's tokens: the crate of the macro that wrote them, else the defining
            // crate's.
            let cr = self.token_crate(d);
            if let Some(c) = self.crates.get(cr as usize) {
                if c.edition < 2021 {
                    flags |= crate::compile::CF_PAT_PARAM;
                }
                if c.edition < 2024 {
                    flags |= crate::compile::CF_EXPR_2021;
                }
            }
            compile_macro(&env, &mut prog, d.rules.clone(), flags)?;
        }
        Ok(prog)
    }

    /// Adds a compiled definition to the program and the name tables.
    pub(super) fn commit_macro(&mut self, d: MacroDecl, compiled: Result<Program, crate::compile::CompileError>) {
        match compiled {
            Ok(p) => {
                let id = self.macros.len() as u32;
                let mid = self.prog.append(&p);
                debug_assert_eq!(mid, id);
                let dollar_crate = self.token_crate(&d);
                let info = |exported: bool, local_inner_macros: bool, builtin: u32| MacroInfo {
                    name: d.name,
                    crate_id: dollar_crate,
                    def_node: d.node,
                    exported,
                    local_inner_macros,
                    builtin,
                    opaque: d.macro2,
                    attr: NONE,
                    derive: NONE,
                };
                self.macros.push(info(d.exported, d.local_inner_macros, d.builtin));
                // The macros of its attribute and derive rules follow (`compile::compile_macro`).
                for (j, rec) in p.macros.iter().enumerate().skip(1) {
                    let tid = id + j as u32;
                    if rec[2] & MF_ATTR != 0 {
                        self.macros[id as usize].attr = tid;
                        self.attr_rule_names.insert(d.name);
                    } else if rec[2] & MF_DERIVE != 0 {
                        self.macros[id as usize].derive = tid;
                        self.derive_rule_names.insert(d.name);
                    }
                    self.macros.push(info(false, false, 0));
                }
                self.by_name.entry(d.name).or_default().push(id);
                self.local_defs.entry((d.crate_id, d.name)).or_default().push(id);
                let (bw, bm) = super::local_def_bloom_bit(d.crate_id, d.name);
                self.local_defs_bloom[bw] |= bm;
                if d.exported {
                    self.exports.insert((d.crate_id, d.name), id);
                }
                self.bump_item_epoch();
            }
            Err(e) => {
                self.diags.push(Diag { node: d.node, msg: format!("macro definition: {} (token {})", e.msg, e.tok) })
            }
        }
    }

    /// The builtin id of a definition carrying `#[rustc_builtin_macro]` (0 if it has none).
    fn builtin_of_attr(&self, node: usize, attr: Option<usize>) -> u32 {
        let Some(c) = attr else { return 0 };
        let (lo, hi) = self.attr_content(c);
        // `rustc_builtin_macro` or `rustc_builtin_macro(name, ..)`.
        let sym = if hi > lo + 2
            && self.toks.kind[lo + 1] == kind::OPEN_PAREN
            && self.toks.kind[lo + 2] == kind::IDENT
        {
            self.toks.aux[lo + 2]
        } else {
            self.arena.payload[node]
        };
        std::str::from_utf8(self.syms.text(&self.src, sym)).map_or(0, crate::builtins::builtin_id)
    }

    /// Scans nodes `lo..hi` (whole subtrees, cfg already applied): registers definitions, queues invocations and
    /// derives, links file modules.
    pub fn scan(&mut self, lo: usize, hi: usize) {
        let mut i = lo;
        while i < hi {
            if self.dead[i] != 0 {
                // At least one node: a unit that failed to parse leaves nodes of size 0 (the front stops at its
                // error after the round, which must end first).
                i += (self.arena.size[i] as usize).max(1);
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
        self.bump_item_epoch();
    }

    pub(super) fn has_derive(&self, n: usize) -> bool {
        let a = &self.arena;
        let t = &self.toks;
        let mut cr: Option<usize> = None;
        let mut tmp: Vec<(usize, usize)> = Vec::new();
        for c in a.children(n) {
            if a.kind(c) != k::ATTR {
                break;
            }
            if a.flags(c) & 1 != 0 {
                continue;
            }
            let (lo, hi) = self.attr_content(c);
            if lo >= hi {
                continue;
            }
            if t.kind[lo] == kind::IDENT {
                let sym = t.aux[lo];
                if sym == self.names.cfg_attr && lo + 1 < hi {
                    let cx = CfgCx { t, src: &self.src, syms: &self.syms };
                    let cr = *cr.get_or_insert_with(|| self.crate_of(n as u32) as usize);
                    tmp.clear();
                    self.push_attr(&cx, cr, lo, hi, &mut tmp);
                    if tmp.iter().any(|&(x, y)| self.derive_head(x, y).is_some()) {
                        return true;
                    }
                    continue;
                }
                if lo + 1 < hi && kind::is_open(t.kind[lo + 1]) {
                    if sym == self.names.derive || sym == self.names.derive_const {
                        return true;
                    }
                    continue;
                }
                if lo + 1 >= hi
                    || !(t.kind[lo + 1] == kind::IDENT
                        || (t.kind[lo + 1] == kind::PUNCT && t.aux[lo + 1] == b':' as u32))
                {
                    continue;
                }
            }
            if self.derive_head(lo, hi).is_some() {
                return true;
            }
        }
        false
    }

    /// The name token of a `derive` / `derive_const` attribute's content `lo..hi`: `derive(..)`, or a path to it as
    /// libc's `s!` writes it (`::core::prelude::v1::derive(::core::clone::Clone, ..)`). `None` for other attributes.
    pub(crate) fn derive_head(&self, lo: usize, hi: usize) -> Option<usize> {
        let t = &self.toks;
        let (d, dc) = (self.names.derive, self.names.derive_const);
        let mut i = lo;
        while i < hi && (t.kind[i] == kind::IDENT || (t.kind[i] == kind::PUNCT && t.aux[i] == b':' as u32)) {
            i += 1;
        }
        // `i` is the opening group; the token before it names the attribute.
        if i == lo || i >= hi || !kind::is_open(t.kind[i]) {
            return None;
        }
        let name = i - 1;
        (t.kind[name] == kind::IDENT && (t.aux[name] == d || t.aux[name] == dc)).then_some(name)
    }

    pub(super) fn link_mod(&mut self, node: usize) {
        let Some(r) = &self.mod_resolver else { return };
        let found = (r.0.lock().unwrap_or_else(|e| e.into_inner()))(self, node as u32);
        if let Some(file_root) = found
            && self.arena.parent[file_root as usize] == NONE
        {
            self.arena.parent[file_root as usize] = node as u32;
            self.linked.push(file_root);
        } else if found.is_none() && node >= self.n_loaded {
            // A macro wrote it: the loader's module walk never saw it (`load_macro_mods`).
            self.unlinked.push(node as u32);
        }
    }

    /// Effective `#[path = "..."]` value on `MOD` node `node`, if any (also through `#[cfg_attr]` and
    /// `F_INVIS`-wrapped macro expressions).
    fn mod_path_attr(&self, node: usize) -> Option<String> {
        let mut found = None;
        for (lo, hi) in self.effective_attrs(node) {
            if lo < hi
                && self.toks.kind[lo] == kind::IDENT
                && self.syms.text(&self.src, self.toks.aux[lo]) == b"path"
                && let Some(s) = self.attr_str_unquoted(lo, hi)
            {
                found = Some(s);
            }
        }
        found
    }

    /// The files of the `mod name;` declarations macros wrote since the last call (libc's `prelude!()` declares `mod
    /// types;`), read, lexed and parsed now and linked like the loaded module files: `#[path = "..."]` when present,
    /// else `dir/name.rs`, else `dir/name/mod.rs`, with `dir` the directory of the module the declaration is in (rustc
    /// resolves a macro's `mod name;` at its expansion site). Returns whether any file was added.
    pub(crate) fn load_macro_mods(&mut self, syn: &mut dyn crate::parse::FragParser) -> Result<bool, String> {
        let unlinked = std::mem::take(&mut self.unlinked);
        if unlinked.is_empty() {
            return Ok(false);
        }
        let _span = concorde_cpu::trace::span("expand: load_macro_mods");
        let mut resolved: Vec<(u32, std::path::PathBuf, u16)> = Vec::with_capacity(unlinked.len());
        for node in unlinked {
            if self.dead[node as usize] != 0
                || self.arena.children(node as usize).any(|c| self.arena.kind(c) == k::FILE)
            {
                continue;
            }
            let path_attr = self.mod_path_attr(node as usize);
            let Some(dir) = self.module_dir(node, path_attr.is_some()) else { continue };
            let name = self.sym_text(self.arena.payload[node as usize]);
            let name = name.trim_start_matches("r#");
            let path = if let Some(p) = &path_attr {
                let cand = normalize_path(&dir.join(p));
                cand.is_file().then_some(cand)
            } else {
                [dir.join(format!("{name}.rs")), dir.join(name).join("mod.rs")].into_iter().find(|p| p.is_file())
            };
            let Some(path) = path else {
                self.diags
                    .push(Diag { node, msg: format!("file not found for module `{name}` (in {})", dir.display()) });
                continue;
            };
            let edition = self.crates[self.crate_of(node) as usize].edition;
            resolved.push((node, path, edition));
        }
        if resolved.is_empty() {
            return Ok(false);
        }
        // Read all newly discovered module files in parallel on `self.pool`.
        let read_results: Vec<Result<Vec<u8>, String>> = if resolved.len() >= 2 && self.pool.threads() > 1 {
            self.par_map_blocks(resolved.len(), 1, resolved.len() * 32, |i| {
                let path = &resolved[i].1;
                std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))
            })
        } else {
            resolved
                .iter()
                .map(|(_, path, _)| std::fs::read(path).map_err(|e| format!("{}: {e}", path.display())))
                .collect()
        };
        let mut batch: Vec<(std::path::PathBuf, Vec<u8>)> = Vec::with_capacity(resolved.len());
        for ((_, path, _), res) in resolved.iter().zip(read_results) {
            batch.push((path.clone(), res?));
        }
        // Lex the entire batch in one parallel pass and append source bytes + tokens in exact `unlinked` order.
        let ranges = self.add_sources_batch(batch)?;
        let mut non_empty: Vec<(u32, usize, usize)> = Vec::with_capacity(resolved.len());
        let mut starts: Vec<u32> = Vec::with_capacity(resolved.len());
        for (&(node, _, edition), (lo, hi)) in resolved.iter().zip(ranges) {
            if lo == hi {
                let base = self.arena.len() as u32;
                self.arena.head.push(k::FILE as u32);
                self.arena.parent.push(node);
                self.arena.size.push(1);
                self.arena.tok_lo.push(lo as u32);
                self.arena.tok_hi.push(lo as u32);
                self.arena.payload.push(0);
                self.dead.push(0);
                self.mod_root.insert(node, base);
            } else {
                let t = &mut self.toks;
                concorde_lex::mark_edition(&t.kind[lo..hi], &mut t.flags[lo..hi], &t.aux[lo..hi], edition);
                non_empty.push((node, lo, hi));
                starts.push(lo as u32);
            }
        }
        if !non_empty.is_empty() {
            let batch_lo = non_empty[0].1;
            let batch_hi = non_empty.last().unwrap().2;
            let parsed = syn.parse_items(&self.toks, batch_lo, batch_hi, &starts)?;
            for e in &parsed.errors {
                let node = non_empty.get(e.file).map_or(NONE, |x| x.0);
                let token = e.token + batch_lo as u32;
                self.syntax_errors.push(SyntaxError { token, call: node, message: e.message.clone() });
                self.diags.push(Diag { node, msg: format!("parse error in module file: {}", e.message) });
            }
            let base = self.append_parsed(parsed.arena.seg(), batch_lo as u32, NONE);
            let mut piece = super::body::Piece::default();
            let mut i = base;
            while i < self.arena.len() {
                let j = piece.of(&starts, self.arena.tok_lo[i]);
                let node = non_empty[j].0;
                self.arena.parent[i] = node;
                self.mod_root.insert(node, i as u32);
                i += (self.arena.size[i] as usize).max(1);
            }
            self.kill_scan(vec![(base, self.arena.len())]);
        }
        Ok(true)
    }

    /// The directory the `mod name;` files of the module holding `node` are in, matching `concorde-load::modpath`:
    /// a crate root, a `mod.rs`, or a file loaded via `#[path]` owns its directory; any other file appends its stem
    /// (unless `#[path]` overrides it), and enclosing inline modules push their name or apply their own `#[path]`.
    fn module_dir(&self, node: u32, has_own_path: bool) -> Option<std::path::PathBuf> {
        let a = &self.arena;
        let mut inline: Vec<(String, Option<String>)> = vec![];
        let mut n = a.parent[node as usize];
        // Bounded by the arena size (parent links form a forest).
        for _ in 0..a.len() {
            if n == NONE {
                return None;
            }
            // A file's root (a crate root, or linked to its `mod name;`), not the `FILE` root of a macro's output.
            let p = a.parent[n as usize];
            if a.kind(n as usize) == k::FILE && (p == NONE || a.kind(p as usize) == k::MOD) {
                let f = self.file_of_tok(a.tok_lo[n as usize] as usize)?;
                let path = &self.files[f].path;
                let mut dir = path.parent()?.to_path_buf();
                let stem = path.file_stem()?.to_string_lossy().to_string();
                let owns_dir = self.root_crate.contains_key(&n)
                    || stem == "mod"
                    || (p != NONE && self.mod_path_attr(p as usize).is_some());
                let mut relative = (!owns_dir).then_some(stem);
                for (m, mpath) in inline.iter().rev() {
                    if let Some(mp) = mpath {
                        dir = normalize_path(&dir.join(mp));
                        relative = None;
                    } else {
                        if let Some(r) = relative.take() {
                            dir.push(r);
                        }
                        dir.push(m);
                    }
                }
                if !has_own_path
                    && let Some(r) = relative
                {
                    dir.push(r);
                }
                return Some(dir);
            }
            if a.kind(n as usize) == k::MOD && a.children(n as usize).any(|c| a.kind(c) == k::ITEM_LIST) {
                inline.push((
                    self.sym_text(a.payload[n as usize]).trim_start_matches("r#").to_string(),
                    self.mod_path_attr(n as usize),
                ));
            }
            n = a.parent[n as usize];
        }
        None
    }
}

fn normalize_path(p: &std::path::Path) -> std::path::PathBuf {
    let mut out = std::path::PathBuf::new();
    for c in p.components() {
        match c {
            std::path::Component::CurDir => {}
            std::path::Component::ParentDir => {
                if !out.pop() {
                    out.push("..");
                }
            }
            c => out.push(c),
        }
    }
    out
}
