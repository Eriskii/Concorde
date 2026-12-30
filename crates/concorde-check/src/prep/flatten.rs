//! The expander's body arena (macro expansions hang off their invocation nodes) to a flat `Body`.

use crate::ast::{Body, NONE, k, lit};
use concorde_expand::arena::{Arena, k as xk};
use concorde_expand::builtins::{BI_FIELD_OF, BI_TYPE_ASCRIBE};
use concorde_expand::driver::{Expander, LazyBody};
use concorde_expand::tok::Toks;

pub struct Flattener<'a> {
    pub ex: &'a Expander,
    pub b: Body,
    /// When true (anonymous signature consts expanded after resolve), block-local `const NAME: T = init;` items have
    /// no DefId in `sworld` and are lowered inline to `let NAME: T = init;`.
    pub inline_consts: bool,
    /// Optional overlay `(arena, toks, src)` for a lazy single-body parse (`LazyBody`): when `Some`, `emit()` reads
    /// nodes from `arena`, tokens from `toks`, and (for `DeferKind::Derive`) source bytes from `src` instead of
    /// `ex.arena`/`ex.toks`/`ex.src`.
    pub(crate) lazy: Option<(&'a Arena, &'a Toks, Option<&'a [u8]>)>,
    /// Set during `emit` if any `async` closure was emitted (`finish_fn` skips `mark_async_closures` otherwise).
    pub(crate) has_async_closure: bool,
    /// Set during `emit` if any labeled loop or block was emitted (`finish_fn`/`flatten_const` skip `label_hygiene`
    /// otherwise).
    pub(crate) has_labeled: bool,
    /// Optional pre-flattened parallel child groups for one giant `E_MATCH` / `E_BLOCK` container:
    /// `(container_arena_node, first_split_child_arena_node, preflattened_groups)`.
    pre_split: Option<(u32, u32, &'a [SubFlat])>,
}

/// Pre-flattened contiguous slice of independent children (`k::ARM` of a giant `E_MATCH` or plain statements of a
/// giant `E_BLOCK`) ready to splice bit-identically into the owning [`Body`].
pub(super) struct SubFlat {
    pub(super) body: Body,
    pub(super) has_async_closure: bool,
    pub(super) has_labeled: bool,
}

/// Partition plan for a giant `E_MATCH` (`>= 64` arms) or `E_BLOCK` (`>= 64` plain statements) inside a large body.
pub(super) struct SplitSpec {
    pub(super) container: u32,
    pub(super) first_child: u32,
    pub(super) groups: Vec<Vec<u32>>,
}

pub(super) const SPLIT_MIN_CHILDREN: usize = 64;
pub(super) const SPLIT_MIN_ARENA_NODES: u32 = 4096;
const SPLIT_GROUP_SIZE: usize = 32;
const SPLIT_MAX_GROUPS: usize = 16;

impl<'a> Flattener<'a> {
    pub(crate) fn new(ex: &Expander, b: Body, inline_consts: bool) -> Flattener<'_> {
        Flattener { ex, b, inline_consts, lazy: None, has_async_closure: false, has_labeled: false, pre_split: None }
    }
}

fn is_stmt(kind: u16) -> bool {
    matches!(kind, k::STMT_LET | k::STMT_EXPR | k::STMT_SEMI | k::STMT_MACRO)
}

fn is_item(kind: u16) -> bool {
    ((k::MOD..=k::MACRO2).contains(&kind) && kind != k::FILE) || kind == k::REUSE
}

impl<'a> Flattener<'a> {
    #[inline]
    pub(super) fn arena(&self) -> &'a Arena {
        self.lazy.map_or(&self.ex.arena, |l| l.0)
    }

    #[inline]
    fn toks(&self) -> &'a Toks {
        self.lazy.map_or(&self.ex.toks, |l| l.1)
    }

    #[inline]
    fn src_text(&self, lo: u32, hi: u32) -> &'a [u8] {
        match self.lazy.and_then(|l| l.2) {
            Some(buf) => buf.get(lo as usize..hi as usize).unwrap_or_default(),
            None => self.ex.src.text(lo, hi),
        }
    }

    /// The source byte range of expander node `i` (`[NONE, NONE]` if it has none).
    pub fn span_of(&self, i: usize) -> [u32; 2] {
        self.span(i)
    }

    #[inline(always)]
    fn span_with(a: &Arena, t: &Toks, i: usize) -> [u32; 2] {
        let (lo, hi) = (a.tok_lo[i] as usize, a.tok_hi[i] as usize);
        if lo < t.lo.len() && hi > 0 && hi <= t.hi.len() {
            [t.lo[lo], t.hi[hi - 1]]
        } else {
            [NONE, NONE]
        }
    }

    fn span(&self, i: usize) -> [u32; 2] {
        Self::span_with(self.arena(), self.toks(), i)
    }

    fn lit_class(&self, tok: u32) -> (u8, u32) {
        let t = self.toks();
        let (kd, aux) = (t.kind[tok as usize], t.aux[tok as usize]);
        let suffix = if matches!(kd, 2..=7) && aux != NONE { aux } else { NONE };
        let float_suffix = kd == 2
            && suffix != NONE
            && (suffix as usize) < self.ex.syms.len()
            && matches!(self.ex.syms.text(&self.ex.src, suffix), b"f16" | b"f32" | b"f64" | b"f128");
        (classify_lit(kd, float_suffix), suffix)
    }

    /// The value of literal token `tok` of class `c` (see `Body::lits`).
    fn lit_value(&mut self, tok: u32, c: u8) -> u64 {
        let t = self.toks();
        let text = self.src_text(t.lo[tok as usize], t.hi[tok as usize]);
        parse_lit_value(text, t.aux[tok as usize], c, &mut self.b.lits, false)
    }

    /// Zero-allocation helper: emits all sibling expansion roots starting at `root` whose parent is `i`.
    fn emit_exp_roots_from(&mut self, i: usize, mut r: u32, parent: u32) {
        let a = &self.ex.arena;
        let a_len = a.len();
        while r != NONE && (r as usize) < a_len && a.parent[r as usize] == i as u32 && a.size[r as usize] != 0 {
            let next = r.saturating_add(a.size[r as usize]);
            self.emit(r as usize, parent);
            r = next;
        }
    }

    /// Zero-allocation `exp_roots` + emit: returns `true` when `i` was expanded in `ex.exp_of`.
    fn emit_exp_roots(&mut self, i: usize, parent: u32) -> bool {
        if self.lazy.is_some() {
            return false;
        }
        let Some(&e) = self.ex.exp_of.get(&(i as u32)) else {
            return false;
        };
        let r = self.ex.expansions[e as usize].root;
        self.emit_exp_roots_from(i, r, parent);
        true
    }

    /// The last statement emitted under `parent` from node `before` on becomes `STMT_SEMI` if it is an expression
    /// statement (the semicolon after a statement macro call).
    fn semi_last(&mut self, before: usize, parent: u32) {
        let mut last = None;
        let mut c = before as u32;
        while (c as usize) < self.b.len() {
            if self.b.parent[c as usize] == parent {
                last = Some(c);
            }
            c = c.saturating_add(self.b.size[c as usize].max(1));
        }
        if let Some(l) = last
            && self.b.kind[l as usize] == k::STMT_EXPR
        {
            self.b.kind[l as usize] = k::STMT_SEMI;
        }
    }

    /// Emits the arena node `i` under `parent` (nothing if cfg removed it).
    pub fn emit(&mut self, i: usize, parent: u32) {
        let ex = self.ex;
        let is_lazy = self.lazy.is_some();
        // Stripped by `#[cfg]` (a statement, an arm, a field initializer, ..).
        if !is_lazy && ex.dead.get(i).is_some_and(|&d| d != 0) {
            return;
        }
        let a = self.arena();
        let toks = self.toks();
        let head = a.head[i];
        let kd = (head & 0xFFFF) as u16;
        let fl = head >> 16;
        if kd == k::E_FOR && fl & k::F_FOR_AWAIT != 0 {
            if fl & k::F_LABEL != 0 {
                self.has_labeled = true;
            }
            self.for_await(i, parent);
            return;
        }
        if kd == k::E_YEET {
            self.yeet(i, parent);
            return;
        }
        if matches!(kd, xk::E_MACRO | xk::STMT_MACRO | xk::PAT_MACRO | xk::TY_MACRO) {
            // `field_of!(T, f)`: a `TY_MACRO` over the container type, its field path in `payload` (the field) and
            // `litval` (the variant, `u64::MAX` for none): a symbol, or a tuple index with `FIELD_INDEX` (`lower_ty`).
            if !is_lazy
                && kd == xk::TY_MACRO
                && let Some(&e) = ex.exp_of.get(&(i as u32))
                && ex.macros.get(ex.expansions[e as usize].macro_id as usize).is_some_and(|m| m.builtin == BI_FIELD_OF)
            {
                use concorde_expand::builtins::types::{Member, field_of_path};
                let code = |m: Member| match m {
                    Member::Name(s) => s,
                    Member::Index(n) => n | crate::ast::FIELD_INDEX,
                };
                let path = field_of_path(ex, i);
                let sp = self.span(i);
                let me = self.b.push(kd, 0, path.map_or(NONE, |p| code(p.1)), parent, sp);
                self.b.old[me as usize] = i as u32;
                self.b.litval[me as usize] = path.and_then(|p| p.0).map_or(u64::MAX, |v| code(v) as u64);
                self.emit_exp_roots_from(i, ex.expansions[e as usize].root, me);
                self.b.size[me as usize] = self.b.len() as u32 - me;
                return;
            }
            // `type_ascribe!(e, T)` expanded to `(e) as T`: an `E_PAREN` flagged `F_ASCRIBE` over `(e)` and `T`.
            if !is_lazy
                && kd == xk::E_MACRO
                && let Some(&e) = ex.exp_of.get(&(i as u32))
                && ex
                    .macros
                    .get(ex.expansions[e as usize].macro_id as usize)
                    .is_some_and(|m| m.builtin == BI_TYPE_ASCRIBE)
            {
                let r0 = ex.expansions[e as usize].root;
                let single_cast = r0 != NONE
                    && (r0 as usize) < a.len()
                    && a.parent[r0 as usize] == i as u32
                    && a.size[r0 as usize] != 0
                    && a.kind(r0 as usize) == k::E_CAST
                    && {
                        let r1 = r0.saturating_add(a.size[r0 as usize]);
                        r1 == NONE
                            || (r1 as usize) >= a.len()
                            || a.parent[r1 as usize] != i as u32
                            || a.size[r1 as usize] == 0
                    };
                if single_cast {
                    let cast = r0 as usize;
                    let me = self.b.push(k::E_PAREN, k::F_ASCRIBE, NONE, parent, self.span(i));
                    self.b.old[me as usize] = r0;
                    for c in a.children(cast) {
                        self.emit(c, me);
                    }
                    self.b.size[me as usize] = self.b.len() as u32 - me;
                    return;
                }
            }
            let before = self.b.len();
            if self.emit_exp_roots(i, parent) {
                // `m!(..);`: its last statement has the semicolon (rustc's `MacStmtStyle::Semicolon`), so an
                // expression there (`force_eval!(x + y);`, `unsafe { read_volatile(&$e) }`) is not `()`.
                if kd == xk::STMT_MACRO && a.flags(i) & k::F_STMT_SEMI != 0 {
                    self.semi_last(before, parent);
                }
            } else {
                self.b.n_unexpanded += 1;
                let sp = self.span(i);
                let me = self.b.push(kd, a.flags(i), a.payload[i], parent, sp);
                self.b.old[me as usize] = if is_lazy { NONE } else { i as u32 };
            }
            return;
        }
        // A statement or an expression an attribute macro replaced (`concorde_expand::procmacro`, as the splice has it):
        // its output in its place. Guarded by `ex.body_attr_exps` (empty on >99.9% of builds) to avoid probing the
        // multi-MiB `ex.exp_of` map on millions of plain statements and expressions.
        if !is_lazy
            && !ex.body_attr_exps.is_empty()
            && (is_stmt(kd) || (k::E_LIT..=k::E_USE).contains(&kd))
            && ex.body_attr_exps.contains(&(i as u32))
            && self.emit_exp_roots(i, parent)
        {
            return;
        }
        // A block-local `const NAME: T = init;` inside an anonymous sig const (`ARRAY_LEN` / `CONST_ARG` / `DISCR`)
        // was expanded after `concorde-resolve`, so it has no DefId in `sworld`: lower it inline to `let NAME: T =
        // init;` so `locals::Walker` binds `NAME` and const-eval evaluates it cleanly (`static_assertions`).
        if !is_lazy
            && self.inline_consts
            && kd == k::CONST
            && parent != NONE
            && self.b.kind[parent as usize] == k::E_BLOCK
            && !a.children(i).any(|c| a.kind(c) == xk::GENERICS)
            && let Some(init_leaf) = a.children(i).find(|&c| a.kind(c) == k::CONST_INIT)
            && let Some(&init_root) = ex.body_root.get(&(init_leaf as u32))
        {
            self.semi_last(parent as usize + 1, parent);
            let ty_node = a.children(i).find(|&c| (k::TY_PATH..=k::TY_TYPEOF).contains(&a.kind(c)));
            let flags = k::F_LET_INIT | if ty_node.is_some() { k::F_HAS_TY } else { 0 };
            let sp = self.span(i);
            let st = self.b.push(k::STMT_LET, flags, NONE, parent, sp);
            self.b.old[st as usize] = i as u32;
            let name = a.payload[i];
            let pat = if name == NONE || name == concorde_lex::sym::UNDERSCORE {
                self.b.push(k::PAT_WILD, 0, NONE, st, sp)
            } else {
                self.b.push(k::PAT_IDENT, 0, name, st, sp)
            };
            self.b.size[pat as usize] = 1;
            if let Some(tn) = ty_node {
                self.emit(tn, st);
            }
            self.emit(init_root as usize, st);
            self.b.size[st as usize] = self.b.len() as u32 - st;
            return;
        }
        // Items declared in the body (a delegation item too: its fns are defs of their own, `prep/deleg.rs`).
        if is_item(kd) {
            // An attribute macro or custom derive on it that expanded to statements (`concorde-expand`
            // `driver/attrs.rs`): an attribute's replace the item, a derive's follow it.
            if !is_lazy
                && let Some(&e) = ex.exp_of.get(&(i as u32))
                && let root = ex.expansions[e as usize].root
                && root != NONE
                && a.kind(root as usize) != k::FILE
            {
                if ex.expansions[e as usize].macro_id == NONE {
                    self.b.n_items += 1;
                }
                self.emit_exp_roots_from(i, root, parent);
                return;
            }
            // A statement before a skipped nested item in a block (`unsafe { return x; } fn parse() {}`, `loop { .. } fn
            // read() {}`) is a statement, not the block's tail expression.
            if parent != NONE && self.b.kind[parent as usize] == k::E_BLOCK {
                self.semi_last(parent as usize + 1, parent);
            }
            self.b.n_items += 1;
            return;
        }
        // Macro statement replaces the whole statement (unwrapping any invisible groups).
        if !is_lazy
            && !ex.exp_of.is_empty()
            && let Some(m) = a.statement_macro(i)
            && let Some(&e) = ex.exp_of.get(&(m as u32))
        {
            let root = ex.expansions[e as usize].root;
            // An attribute macro on an expression may expand to a single expression rather than statements.
            if root == NONE || is_stmt(a.kind(root as usize)) || is_item(a.kind(root as usize)) {
                let before = self.b.len();
                self.emit_exp_roots_from(m, root, parent);
                if kd == k::STMT_SEMI {
                    self.semi_last(before, parent);
                }
                return;
            }
        }
        let sp = Self::span_with(a, toks, i);
        let mut fl = fl;
        if matches!(kd, k::PAT_IDENT | k::PAT_FIELD | k::PAT_REF)
            && (self.lazy.and_then(|l| l.2).is_some()
                || toks.ctx.get(a.tok_lo[i] as usize).copied().unwrap_or(0) != 0
                || sp[0] == NONE
                || (sp[0] as usize) >= ex.src.base.len())
        {
            fl |= crate::ast::F_PAT_MACRO;
        }
        let mut pl = a.payload[i];
        if kd == k::PATH_SEG && pl == concorde_expand::tok::DOLLAR_CRATE {
            let ctx = toks.ctx[a.tok_lo[i] as usize];
            let c = ex.hyg.dollar_crate_macro(ctx).map_or(0, |m| ex.macros[m as usize].crate_id as u32);
            pl = concorde_resolve::consts::seg::DOLLAR | c;
        }
        let me = self.b.push(kd, fl, pl, parent, sp);
        self.b.tok[me as usize] = a.tok_lo[i];
        self.b.old[me as usize] = if is_lazy { NONE } else { i as u32 };
        let mut wrap = None;
        match kd {
            k::E_CLOSURE => {
                if fl & k::F_ASYNC != 0 {
                    self.has_async_closure = true;
                    // An `async` closure whose body is not a block (`async |x| x + 1`): the body is the tail of an
                    // `async` block, as a block body is one (`mark_async_closures`).
                    wrap = a.children(i).filter(|&c| a.kind(c) != k::ATTR).last().filter(|&c| a.kind(c) != k::E_BLOCK);
                }
            }
            k::E_LOOP | k::E_WHILE | k::E_FOR => {
                if fl & k::F_LABEL != 0 {
                    self.has_labeled = true;
                }
            }
            k::E_BLOCK => {
                if fl & k::F_BLOCK_LABEL != 0 {
                    self.has_labeled = true;
                }
            }
            k::E_TUPLE_FIELD => {
                let tok = a.payload[i];
                let bytes = self.src_text(toks.lo[tok as usize], toks.hi[tok as usize]);
                let part = match bytes.iter().position(|&b| b == b'.') {
                    Some(dot) => {
                        if fl & k::F_TF_SECOND != 0 {
                            &bytes[dot + 1..]
                        } else {
                            &bytes[..dot]
                        }
                    }
                    None => bytes,
                };
                let end = part.iter().rposition(|b| b.is_ascii_digit()).map_or(0, |p| p + 1);
                self.b.litval[me as usize] =
                    std::str::from_utf8(&part[..end]).ok().and_then(|s| s.parse().ok()).unwrap_or(u64::MAX);
            }
            // A numeric field name (`S { 1: x }`, the pattern `S { 0: a, .. }`): its number plus one (`Body::field_pos`).
            k::E_FIELD_INIT if fl & k::F_FI_NUMERIC != 0 => {
                let t = a.payload[i];
                if toks.kind.get(t as usize) == Some(&2) {
                    let txt = self.src_text(toks.lo[t as usize], toks.hi[t as usize]);
                    if let Ok(v) = std::str::from_utf8(txt).unwrap_or("").parse::<u64>() {
                        self.b.litval[me as usize] = v + 1;
                    }
                }
            }
            k::PAT_FIELD if fl & k::F_SHORTHAND == 0 => {
                let t = a.tok_lo[i];
                if toks.kind.get(t as usize) == Some(&2) {
                    let txt = self.src_text(toks.lo[t as usize], toks.hi[t as usize]);
                    if let Ok(v) = std::str::from_utf8(txt).unwrap_or("").parse::<u64>() {
                        self.b.litval[me as usize] = v + 1;
                    }
                }
            }
            k::PAT_LIT => {
                let mut t = a.tok_lo[i];
                let mut neg = false;
                if toks.kind[t as usize] == 12 {
                    t += 1;
                    neg = true;
                }
                let (c, s) = self.lit_class(t);
                self.b.lit[me as usize] = c;
                self.b.suffix[me as usize] = s;
                let v = self.lit_value(t, c);
                // A float's negation flips its sign bit (its value is the `f64` bit pattern).
                self.b.litval[me as usize] = match (neg, c) {
                    (true, crate::ast::lit::FLOAT) => v ^ (1 << 63),
                    (true, _) => v.wrapping_neg(),
                    (false, _) => v,
                };
            }
            // An ABI string (`extern "C"`): its code plus one (`concorde_ty::consts::ABI_NAMES`, "other" when unknown),
            // as the header kernels read it; 0 for a bare `extern`.
            k::ABI if a.payload[i] != NONE => {
                let t = a.payload[i] as usize;
                let txt = self.src_text(toks.lo[t], toks.hi[t]);
                let inner = txt.get(1..txt.len().saturating_sub(1)).unwrap_or_default();
                let names = &concorde_ty::consts::ABI_NAMES;
                let code = names[..names.len() - 1].iter().position(|n| n.as_bytes() == inner).unwrap_or(names.len() - 1);
                self.b.litval[me as usize] = code as u64 + 1;
            }
            k::E_LIT => {
                let (c, s) = self.lit_class(a.payload[i]);
                self.b.lit[me as usize] = c;
                self.b.suffix[me as usize] = s;
                self.b.litval[me as usize] = self.lit_value(a.payload[i], c);
            }
            k::E_FORMAT_ARGS if a.payload[i] != NONE => {
                if let Some(rec) = self.ex.formats.get(a.payload[i] as usize) {
                    use concorde_expand::builtins::format::{Count, FmtTrait, Piece};
                    let mut push_req = |arg: u32, code: u8| {
                        let entry = (me, arg as u16, code);
                        if !self.b.fmt_reqs.contains(&entry) {
                            self.b.fmt_reqs.push(entry);
                        }
                    };
                    for piece in &rec.pieces {
                        if let Piece::Arg(p) = piece {
                            let code = match p.trait_ {
                                FmtTrait::Display => 0,
                                FmtTrait::Debug => 1,
                                FmtTrait::LowerExp => 2,
                                FmtTrait::UpperExp => 3,
                                FmtTrait::Octal => 4,
                                FmtTrait::Pointer => 5,
                                FmtTrait::Binary => 6,
                                FmtTrait::LowerHex => 7,
                                FmtTrait::UpperHex => 8,
                            };
                            push_req(p.arg, code);
                            if let Count::Arg(w) = p.width {
                                push_req(w, crate::ast::FMT_USIZE);
                            }
                            if let Count::Arg(pr) = p.precision {
                                push_req(pr, crate::ast::FMT_USIZE);
                            }
                        }
                    }
                }
            }
            _ => {}
        }
        if a.size[i] > 1 {
            if let Some(w) = wrap {
                for c in a.children(i) {
                    if c == w {
                        let sp = Self::span_with(a, toks, c);
                        let blk = self.b.push(k::E_BLOCK, k::F_ASYNC, NONE, me, sp);
                        let st = self.b.push(k::STMT_EXPR, 0, NONE, blk, sp);
                        self.emit(c, st);
                        self.b.size[st as usize] = self.b.len() as u32 - st;
                        self.b.size[blk as usize] = self.b.len() as u32 - blk;
                        continue;
                    }
                    self.emit(c, me);
                }
            } else if let Some((container, first_child, groups)) = self.pre_split
                && i as u32 == container
            {
                for c in a.children(i) {
                    if c as u32 == first_child {
                        for g in groups {
                            splice_sub_flat(&mut self.b, g, me);
                            self.has_async_closure |= g.has_async_closure;
                            self.has_labeled |= g.has_labeled;
                        }
                        break;
                    }
                    self.emit(c, me);
                }
            } else {
                for c in a.children(i) {
                    self.emit(c, me);
                }
            }
            self.b.size[me as usize] = self.b.len() as u32 - me;
        }
        // Macro-generated invisible parens (`vec![ #[cfg(false)] expr ]` -> `[ ($x) ]`) or statements whose
        // expression was stripped by `#[cfg]` must not leave a 0-child `E_PAREN` / `STMT_EXPR` / `STMT_SEMI` behind.
        if matches!(kd, k::E_PAREN | k::STMT_EXPR | k::STMT_SEMI)
            && !self.b.children(me).any(|c| self.b.kind[c as usize] != k::ATTR)
            && (kd != k::STMT_SEMI || a.children(i).any(|c| a.kind(c) != k::ATTR))
        {
            self.b.truncate(me as usize);
        }
    }
}

fn body_with_cap(def: u32, n: usize) -> Body {
    Body {
        def,
        kind: Vec::with_capacity(n),
        flags: Vec::with_capacity(n),
        payload: Vec::with_capacity(n),
        size: Vec::with_capacity(n),
        parent: Vec::with_capacity(n),
        span: Vec::with_capacity(n),
        tok: Vec::with_capacity(n),
        res: Vec::with_capacity(n),
        rest: Vec::with_capacity(n),
        lit: Vec::with_capacity(n),
        suffix: Vec::with_capacity(n),
        litval: Vec::with_capacity(n),
        alias: Vec::with_capacity(n),
        old: Vec::with_capacity(n),
        ..Default::default()
    }
}

/// Emits the `FN` root + `PARAMS` header from `&ex.arena` before emitting the body block.
fn emit_fn_header(f: &mut Flattener<'_>, fnode: u32) {
    let ex = f.ex;
    let a = &ex.arena;
    let sp = f.span(fnode as usize);
    f.b.push(k::FN, 0, a.payload[fnode as usize], NONE, sp);
    if let Some(ps) = a.children(fnode as usize).find(|&c| a.kind(c) == k::PARAMS) {
        let psp = f.span(ps);
        let pn = f.b.push(k::PARAMS, 0, NONE, 0, psp);
        // A parameter `#[cfg]` removed is not one (the signature leaves it out too).
        for p in a.children(ps) {
            if ex.dead.get(p).is_some_and(|&d| d != 0) {
                continue;
            }
            if a.kind(p) == k::SELF_PARAM {
                let s = f.span(p);
                let me = f.b.push(k::SELF_PARAM, a.flags(p), a.payload[p], pn, s);
                f.b.old[me as usize] = p as u32;
            } else {
                let s = f.span(p);
                let me = f.b.push(k::PARAM, a.flags(p), NONE, pn, s);
                f.b.old[me as usize] = p as u32;
                if let Some(pat) = a.children(p).find(|&c| (k::PAT_WILD..=k::PAT_CONST).contains(&a.kind(c))) {
                    f.emit(pat, me);
                }
                f.b.size[me as usize] = f.b.len() as u32 - me;
            }
        }
        f.b.size[pn as usize] = f.b.len() as u32 - pn;
    }
}

/// Reclaims dead spare capacity across all 14 per-node columns (`55 B/node`) of a flattened [`Body`] when macro
/// expansion doubled its vectors or `#[cfg]` stripped dead subtrees (`cap >= 64 && slack >= max(len/2, 32)` ≈ `>= 1.8 KiB`).
/// Exact-fit non-macro bodies exit in two integer comparisons with zero overhead.
#[inline]
fn shrink_body_if_slack(b: &mut Body) {
    let len = b.kind.len();
    let cap = b.kind.capacity();
    if cap >= 64 && cap.saturating_sub(len) >= (len >> 1).max(32) {
        b.kind.shrink_to_fit();
        b.flags.shrink_to_fit();
        b.payload.shrink_to_fit();
        b.size.shrink_to_fit();
        b.parent.shrink_to_fit();
        b.span.shrink_to_fit();
        b.tok.shrink_to_fit();
        b.res.shrink_to_fit();
        b.rest.shrink_to_fit();
        b.lit.shrink_to_fit();
        b.suffix.shrink_to_fit();
        b.litval.shrink_to_fit();
        b.alias.shrink_to_fit();
        b.old.shrink_to_fit();
    }
    if b.lits.capacity().saturating_sub(b.lits.len()) >= 128 {
        b.lits.shrink_to_fit();
    }
}

fn finish_fn(
    ex: &Expander,
    toks: &Toks,
    fnode: u32,
    body_start: u32,
    has_async_closure: bool,
    has_labeled: bool,
    b: &mut Body,
) {
    b.size[0] = b.len() as u32;
    // The body of an `async fn` (a `gen fn`) is an `async move` (`gen move`) block: it moves the parameters in
    // (`coroutine.rs`).
    let fl = ex.arena.flags(fnode as usize) & (k::F_ASYNC | k::F_GEN);
    if fl != 0 && (body_start as usize) < b.len() && b.kind[body_start as usize] == k::E_BLOCK {
        b.flags[body_start as usize] |= fl | k::F_MOVE;
    }
    if has_async_closure {
        mark_async_closures(b);
    }
    if has_labeled {
        label_hygiene(toks, b);
    }
    shrink_body_if_slack(b);
}

/// Exact node count emitted by [`emit_fn_header`] (excluding parameter types, generics, and attributes inside `PARAMS`).
fn fn_header_nodes(ex: &Expander, fnode: u32) -> usize {
    let a = &ex.arena;
    let mut n = 1usize; // FN
    if let Some(ps) = a.children(fnode as usize).find(|&c| a.kind(c) == k::PARAMS) {
        n += 1; // PARAMS
        for p in a.children(ps) {
            if ex.dead.get(p).is_some_and(|&d| d != 0) {
                continue;
            }
            n += 1; // SELF_PARAM or PARAM
            if a.kind(p) != k::SELF_PARAM
                && let Some(pat) = a.children(p).find(|&c| (k::PAT_WILD..=k::PAT_CONST).contains(&a.kind(c)))
            {
                n += a.size[pat] as usize;
            }
        }
    }
    n
}

fn flatten_fn_inner(ex: &Expander, fnode: u32, def: u32, body_cap: usize, lazy: Option<&LazyBody>, root: usize) -> Body {
    let extra = fn_header_nodes(ex, fnode);
    let mut f = Flattener::new(ex, body_with_cap(def, body_cap + extra), false);
    emit_fn_header(&mut f, fnode);
    let body = f.b.len() as u32;
    let toks = lazy.and_then(|lb| lb.toks.as_ref()).unwrap_or(&ex.toks);
    if let Some(lb) = lazy {
        f.lazy = Some((&lb.arena, toks, lb.src.as_deref()));
    }
    f.emit(root, 0);
    finish_fn(ex, toks, fnode, body, f.has_async_closure, f.has_labeled, &mut f.b);
    f.b
}

/// Flattens one function: a synthetic `FN` root with the parameters (patterns only) and the body block.
pub fn flatten_fn(ex: &Expander, fnode: u32, leaf: u32, def: u32) -> Option<Body> {
    let root = *ex.body_root.get(&leaf)?;
    let s = ex.arena.size.get(root as usize).map_or(0, |&s| s as usize);
    Some(flatten_fn_inner(ex, fnode, def, s, None, root as usize))
}

/// Splices a pre-flattened independent child group `sub` directly onto `dst` under parent `attach_parent`,
/// shifting node indices, `fmt_reqs` node ids, and `lit::STR`/`BYTESTR`/`CSTR` `lits` byte offsets bit-identically.
fn splice_sub_flat(dst: &mut Body, sub: &SubFlat, attach_parent: u32) {
    let src = &sub.body;
    let n = src.kind.len();
    if n == 0 {
        dst.n_items += src.n_items;
        dst.n_unexpanded += src.n_unexpanded;
        dst.wk |= src.wk;
        return;
    }
    let node_off = dst.kind.len() as u32;
    let lits_off = dst.lits.len() as u64;
    dst.kind.extend_from_slice(&src.kind);
    dst.flags.extend_from_slice(&src.flags);
    dst.payload.extend_from_slice(&src.payload);
    dst.size.extend_from_slice(&src.size);
    dst.parent.reserve(n);
    for &p in &src.parent {
        dst.parent.push(if p == NONE { attach_parent } else { p + node_off });
    }
    dst.span.extend_from_slice(&src.span);
    dst.tok.extend_from_slice(&src.tok);
    dst.res.extend_from_slice(&src.res);
    dst.rest.extend_from_slice(&src.rest);
    dst.lit.extend_from_slice(&src.lit);
    dst.suffix.extend_from_slice(&src.suffix);
    if lits_off == 0 {
        dst.litval.extend_from_slice(&src.litval);
    } else {
        dst.litval.reserve(n);
        for (&c, &v) in src.lit.iter().zip(&src.litval) {
            if matches!(c, lit::STR | lit::BYTESTR | lit::CSTR) {
                let off = (v >> 32) + lits_off;
                dst.litval.push((off << 32) | (v & 0xFFFF_FFFF));
            } else {
                dst.litval.push(v);
            }
        }
    }
    dst.alias.extend_from_slice(&src.alias);
    dst.old.extend_from_slice(&src.old);
    if !src.lits.is_empty() {
        dst.lits.extend_from_slice(&src.lits);
    }
    dst.n_items += src.n_items;
    dst.n_unexpanded += src.n_unexpanded;
    dst.wk |= src.wk;
    if !src.fmt_reqs.is_empty() {
        dst.fmt_reqs.reserve(src.fmt_reqs.len());
        for &(node, idx, code) in &src.fmt_reqs {
            dst.fmt_reqs.push((node + node_off, idx, code));
        }
    }
}

/// Checks whether a giant body leaf contains a splittable `E_MATCH` (`>= 64` contiguous trailing `ARM`s) or
/// `E_BLOCK` (`>= 64` contiguous trailing non-macro statements) large enough for parallel group flattening.
pub(super) fn find_giant_split(ex: &Expander, leaf: u32) -> Option<SplitSpec> {
    find_giant_split_with_min(ex, leaf, SPLIT_MIN_CHILDREN, SPLIT_MIN_ARENA_NODES)
}

fn find_giant_split_with_min(
    ex: &Expander,
    leaf: u32,
    min_children: usize,
    min_arena_nodes: u32,
) -> Option<SplitSpec> {
    let a = &ex.arena;
    let mut cur = *ex.body_root.get(&leaf)? as usize;
    if a.size.get(cur).copied().unwrap_or(0) < min_arena_nodes {
        return None;
    }
    for _ in 0..16 {
        if ex.dead.get(cur).is_some_and(|&d| d != 0) || ex.exp_of.contains_key(&(cur as u32)) {
            return None;
        }
        let head = a.head[cur];
        let kd = (head & 0xFFFF) as u16;
        let fl = head >> 16;
        if matches!(kd, xk::E_MACRO | xk::STMT_MACRO | xk::PAT_MACRO | xk::TY_MACRO | k::E_FORMAT_ARGS | k::E_YEET)
            || (kd == k::E_FOR && fl & k::F_FOR_AWAIT != 0)
            || (kd == k::E_CLOSURE && fl & k::F_ASYNC != 0)
        {
            return None;
        }
        if kd == k::E_MATCH {
            let mut split_start: Option<u32> = None;
            let mut arms: Vec<u32> = Vec::new();
            let mut valid = true;
            for c in a.children(cur) {
                if a.kind(c) == k::ARM {
                    if split_start.is_none() {
                        split_start = Some(c as u32);
                    }
                    arms.push(c as u32);
                } else if split_start.is_some() {
                    valid = false;
                    break;
                }
            }
            if valid && arms.len() >= min_children {
                return Some(partition_split(cur as u32, split_start.unwrap(), &arms));
            }
        } else if kd == k::E_BLOCK {
            // If a single child (e.g., a giant `E_MATCH`) dominates >= 75% of the block, descend into it instead of
            // putting the entire giant child into one statement group.
            let dom_min = (a.size[cur] / 4 * 3).max(min_arena_nodes);
            if let Some(dom) = a.children(cur).find(|&c| a.size[c] >= dom_min) {
                cur = dom;
                continue;
            }
            let mut split_start: Option<u32> = None;
            let mut stmts: Vec<u32> = Vec::new();
            let mut valid = true;
            for c in a.children(cur) {
                let ckd = a.kind(c);
                let plain_stmt =
                    matches!(ckd, k::STMT_LET | k::STMT_EXPR | k::STMT_SEMI) && !ex.exp_of.contains_key(&(c as u32));
                if plain_stmt {
                    if split_start.is_none() {
                        split_start = Some(c as u32);
                    }
                    stmts.push(c as u32);
                } else if split_start.is_some() {
                    valid = false;
                    break;
                }
            }
            if valid && stmts.len() >= min_children {
                return Some(partition_split(cur as u32, split_start.unwrap(), &stmts));
            }
        }
        let mut best = None;
        let mut best_sz = min_arena_nodes.saturating_sub(1);
        for c in a.children(cur) {
            let sz = a.size[c];
            if sz > best_sz {
                best_sz = sz;
                best = Some(c);
            }
        }
        cur = best?;
    }
    None
}

fn partition_split(container: u32, first_child: u32, children: &[u32]) -> SplitSpec {
    let n_groups = (children.len() / SPLIT_GROUP_SIZE).clamp(2, SPLIT_MAX_GROUPS);
    let per = children.len().div_ceil(n_groups);
    let groups = children.chunks(per).map(|ch| ch.to_vec()).collect();
    SplitSpec { container, first_child, groups }
}

/// Flattens one contiguous group of independent `E_MATCH` arms or `E_BLOCK` statements into a standalone [`SubFlat`].
pub(super) fn flatten_child_group(ex: &Expander, def: u32, nodes: &[u32]) -> SubFlat {
    let cap: usize = nodes.iter().map(|&n| ex.arena.size.get(n as usize).copied().unwrap_or(1) as usize).sum();
    let mut f = Flattener::new(ex, body_with_cap(def, cap), false);
    for &n in nodes {
        f.emit(n as usize, NONE);
    }
    SubFlat { body: f.b, has_async_closure: f.has_async_closure, has_labeled: f.has_labeled }
}

/// Flattens a function body by splicing pre-flattened parallel child groups into `container` (bit-exact with
/// [`flatten_fn`]).
pub(super) fn flatten_fn_with_split(
    ex: &Expander,
    fnode: u32,
    leaf: u32,
    def: u32,
    container: u32,
    first_child: u32,
    groups: &[SubFlat],
) -> Option<Body> {
    let root = *ex.body_root.get(&leaf)?;
    let s = ex.arena.size.get(root as usize).map_or(0, |&s| s as usize);
    let extra = fn_header_nodes(ex, fnode);
    let mut f = Flattener::new(ex, body_with_cap(def, s + extra), false);
    f.pre_split = Some((container, first_child, groups));
    emit_fn_header(&mut f, fnode);
    let body = f.b.len() as u32;
    f.emit(root as usize, 0);
    finish_fn(ex, &ex.toks, fnode, body, f.has_async_closure, f.has_labeled, &mut f.b);
    Some(f.b)
}

/// Flattens one function whose body was parsed on demand into a standalone [`LazyBody`] (`Options::lazy_std_bodies`).
pub fn flatten_fn_lazy(ex: &Expander, fnode: u32, lb: &LazyBody, def: u32) -> Option<Body> {
    (!lb.arena.is_empty()).then(|| flatten_fn_inner(ex, fnode, def, lb.arena.len(), Some(lb), 0))
}

/// Labels are hygienic (rustc compares them with their syntax contexts): a `break 'x` from a macro's call site
/// leaves the call site's `'x: loop`, not the `'x: loop` the macro wrote around it (tests/ui
/// `hygiene/hygienic-labels`). Each `break` / `continue` label is matched here to the innermost enclosing label of
/// the same name and context, else (a macro declared inside the body naming a label around its declaration, which
/// rustc reaches by stripping the macro's mark) of the same name; a label a macro expansion declares gets a payload of
/// its own (`LABEL_TAG | node`), and the uses matched to it take that payload, so the checker and the lowerer, which
/// compare payloads, follow. Labels outside expansions keep their symbol.
pub(crate) fn label_hygiene(toks: &Toks, b: &mut Body) {
    const LABEL_TAG: u32 = 0xC000_0000;
    let ctx = |b: &Body, n: u32| toks.ctx.get(b.tok[n as usize] as usize).copied().unwrap_or(0);
    // The label node of a labeled loop or block.
    let label_of = |b: &Body, p: u32| -> Option<u32> {
        let labeled = match b.kind[p as usize] {
            k::E_LOOP | k::E_WHILE | k::E_FOR => b.flags[p as usize] & k::F_LABEL != 0,
            k::E_BLOCK => b.flags[p as usize] & k::F_BLOCK_LABEL != 0,
            _ => false,
        };
        if labeled { b.first_of(p, k::LIFETIME) } else { None }
    };
    let mut any = false;
    for n in 0..b.len() as u32 {
        if label_of(b, n).is_some_and(|l| ctx(b, l) != 0) {
            any = true;
            break;
        }
    }
    if !any {
        return;
    }
    let mut new_payload: Vec<(u32, u32)> = vec![];
    for n in 0..b.len() as u32 {
        if !matches!(b.kind[n as usize], k::E_BREAK | k::E_CONTINUE) {
            continue;
        }
        let Some(u) = b.first_of(n, k::LIFETIME) else { continue };
        let (sym, uc) = (b.payload[u as usize], ctx(b, u));
        let (mut exact, mut by_name) = (None, None);
        let mut p = b.parent[n as usize];
        while p != NONE && exact.is_none() {
            if let Some(l) = label_of(b, p).filter(|&l| b.payload[l as usize] == sym) {
                if ctx(b, l) == uc {
                    exact = Some(l);
                } else if by_name.is_none() {
                    by_name = Some(l);
                }
            }
            p = b.parent[p as usize];
        }
        if let Some(l) = exact.or(by_name)
            && ctx(b, l) != 0
        {
            new_payload.push((u, LABEL_TAG | l));
        }
    }
    for n in 0..b.len() as u32 {
        if let Some(l) = label_of(b, n)
            && ctx(b, l) != 0
        {
            new_payload.push((l, LABEL_TAG | l));
        }
    }
    for (node, pl) in new_payload {
        b.payload[node as usize] = pl;
    }
}

/// The block body of an `async` closure is an `async` block (not `move`: the future borrows the closure's captures,
/// as an `AsyncFn` call does; the closure's parameters are moved in, `coroutine::async_param_whole`).
pub fn mark_async_closures(b: &mut Body) {
    for n in 0..b.len() as u32 {
        if b.kind[n as usize] == k::E_CLOSURE && b.flags[n as usize] & k::F_ASYNC != 0 {
            let last = b.children(n).filter(|&c| b.kind[c as usize] != k::ATTR).last();
            if let Some(body) = last.filter(|&c| b.kind[c as usize] == k::E_BLOCK) {
                b.flags[body as usize] |= k::F_ASYNC;
            }
        }
    }
}

/// Maps lexer token kind `kd` (with `float_suffix` for integer-form float literals like `366...f64`) to a `Body::lit` class.
pub(crate) fn classify_lit(kd: u8, float_suffix: bool) -> u8 {
    match kd {
        0 => lit::BOOL,
        2 if float_suffix => lit::FLOAT,
        2 => lit::INT,
        3 => lit::FLOAT,
        4 => lit::CHAR,
        5 => lit::BYTE,
        6 | 9 => lit::STR,
        7 | 10 => lit::BYTESTR,
        8 | 11 => lit::CSTR,
        _ => 0,
    }
}

/// Parses literal token bytes `text` (with lexer `aux` and class `c`), appending string/byte-string payload bytes
/// into `lits` and returning the packed `Body::litval` word.
pub(crate) fn parse_lit_value(text: &[u8], aux: u32, c: u8, lits: &mut Vec<u8>, nul_cstr: bool) -> u64 {
    match c {
        lit::INT => parse_int_lit(text),
        // A macro-made `true` (`cfg!(..)`) carries the call's span: its symbol says which it is.
        lit::BOOL => u64::from(aux == concorde_lex::sym::KW_TRUE || text == b"true"),
        lit::FLOAT => parse_float_lit(text),
        lit::CHAR | lit::BYTE => {
            let inner = text.get(if c == lit::BYTE { 2 } else { 1 }..).unwrap_or_default();
            let (v, _) = unescape_one(inner);
            v as u64
        }
        lit::STR | lit::BYTESTR | lit::CSTR => {
            let raw = text.first() == Some(&b'r') || text.starts_with(b"br") || text.starts_with(b"cr");
            let q = text.iter().position(|&b| b == b'"').unwrap_or(0);
            let hashes = if raw { q.saturating_sub(text.iter().position(|&b| b == b'r').unwrap_or(0) + 1) } else { 0 };
            let end = text.len().saturating_sub(1 + hashes).max(q + 1).min(text.len());
            let inner = text.get(q + 1..end).unwrap_or_default();
            let off = lits.len() as u64;
            // rustc reads source files with `\r\n` line endings normalized to `\n`: a literal spanning lines has
            // `\n` there, raw or not.
            let crlf = |i: usize| inner[i] == b'\r' && inner.get(i + 1) == Some(&b'\n');
            if raw {
                if !inner.contains(&b'\r') {
                    lits.extend_from_slice(inner);
                } else {
                    lits.extend((0..inner.len()).filter(|&i| !crlf(i)).map(|i| inner[i]));
                }
            } else if inner.iter().all(|&b| b < 0x80 && b != b'\\' && b != b'\r') {
                lits.extend_from_slice(inner);
            } else {
                lits.reserve(inner.len());
                let mut i = 0;
                while i < inner.len() {
                    if crlf(i) {
                        i += 1;
                        continue;
                    }
                    if inner[i] == b'\\' && matches!(inner.get(i + 1), Some(b'\n' | b'\r')) {
                        i += 1;
                        while i < inner.len() && inner[i].is_ascii_whitespace() {
                            i += 1;
                        }
                        continue;
                    }
                    let (v, n) = unescape_one(&inner[i..]);
                    if inner[i] == b'\\' && inner.get(i + 1) == Some(&b'x') && c != lit::STR {
                        lits.push(v as u8);
                    } else if v < 0x80 {
                        lits.push(v as u8);
                    } else {
                        let ch = char::from_u32(v).unwrap_or('?');
                        let mut buf = [0u8; 4];
                        lits.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                    }
                    i += n.max(1);
                }
            }
            if nul_cstr && c == lit::CSTR {
                lits.push(0);
            }
            let len = lits.len() as u64 - off;
            off << 32 | len
        }
        _ => 0,
    }
}

/// Zero-allocation integer literal parser matching `u64::from_str_radix` after `_` removal and suffix trim.
pub(crate) fn parse_int_lit(bytes: &[u8]) -> u64 {
    let (digits, radix) = if let Some(r) = bytes.strip_prefix(b"0x") {
        (r, 16u64)
    } else if let Some(r) = bytes.strip_prefix(b"0b") {
        (r, 2u64)
    } else if let Some(r) = bytes.strip_prefix(b"0o") {
        (r, 8u64)
    } else {
        (bytes, 10u64)
    };
    let mut val = 0u64;
    let mut any = false;
    for &b in digits {
        if b == b'_' {
            continue;
        }
        let d = match b {
            b'0'..=b'9' => (b - b'0') as u64,
            b'a'..=b'f' => (b - b'a' + 10) as u64,
            b'A'..=b'F' => (b - b'A' + 10) as u64,
            _ => break,
        };
        if d >= radix {
            break;
        }
        any = true;
        let Some(next) = val.checked_mul(radix).and_then(|v| v.checked_add(d)) else {
            return u64::MAX;
        };
        val = next;
    }
    if any { val } else { u64::MAX }
}

fn parse_float_str(s: &str) -> u64 {
    let end = s
        .char_indices()
        .find(|&(i, ch)| {
            ch.is_ascii_alphabetic()
                && !(matches!(ch, 'e' | 'E')
                    && s[i + 1..].starts_with(|d: char| d.is_ascii_digit() || d == '-' || d == '+'))
        })
        .map_or(s.len(), |x| x.0);
    s[..end].parse::<f64>().unwrap_or(f64::NAN).to_bits()
}

pub(crate) fn parse_float_lit(text: &[u8]) -> u64 {
    let mut buf = [0u8; 64];
    let stripped = if !text.contains(&b'_') {
        Some(text)
    } else if text.len() <= buf.len() {
        let mut n = 0usize;
        for &b in text {
            if b != b'_' {
                buf[n] = b;
                n += 1;
            }
        }
        Some(&buf[..n])
    } else {
        None
    };
    if let Some(bytes) = stripped
        && let Ok(s) = std::str::from_utf8(bytes)
    {
        return parse_float_str(s);
    }
    let s = String::from_utf8_lossy(text).replace('_', "");
    parse_float_str(&s)
}

/// One (possibly escaped) character at the start of `b`: its code point (or byte for `\x` escapes) and bytes consumed.
pub(crate) fn unescape_one(b: &[u8]) -> (u32, usize) {
    let Some(&first) = b.first() else { return (0, 1) };
    if first != b'\\' {
        if first < 0x80 {
            return (first as u32, 1);
        }
        let slice = &b[..b.len().min(4)];
        if let Ok(s) = std::str::from_utf8(slice)
            && let Some(ch) = s.chars().next()
        {
            return (ch as u32, ch.len_utf8().min(b.len()).max(1));
        }
        let s = String::from_utf8_lossy(slice);
        let ch = s.chars().next().unwrap_or('\0');
        let n = ch.len_utf8().min(b.len());
        return (ch as u32, n.max(1));
    }
    match b.get(1) {
        Some(b'n') => (10, 2),
        Some(b'r') => (13, 2),
        Some(b't') => (9, 2),
        Some(b'0') => (0, 2),
        Some(b'x') => {
            let Some(hex) = b.get(2..4) else { return (0, b.len().max(1)) };
            let hex_d = |c: u8| -> Option<u32> {
                match c {
                    b'0'..=b'9' => Some((c - b'0') as u32),
                    b'a'..=b'f' => Some((c - b'a' + 10) as u32),
                    b'A'..=b'F' => Some((c - b'A' + 10) as u32),
                    _ => None,
                }
            };
            let v = match (hex_d(hex[0]), hex_d(hex[1])) {
                (Some(hi), Some(lo)) => (hi << 4) | lo,
                _ => 0,
            };
            (v, 4)
        }
        Some(b'u') => {
            let close = b.iter().position(|&x| x == b'}').unwrap_or(b.len().saturating_sub(1));
            if close < 3 || b.get(2) != Some(&b'{') {
                return (0, (close + 1).min(b.len()).max(1));
            }
            let mut val = 0u32;
            let mut any = false;
            let mut ok = true;
            for &c in &b[3..close] {
                if c == b'_' {
                    continue;
                }
                let d = match c {
                    b'0'..=b'9' => (c - b'0') as u32,
                    b'a'..=b'f' => (c - b'a' + 10) as u32,
                    b'A'..=b'F' => (c - b'A' + 10) as u32,
                    _ => {
                        ok = false;
                        break;
                    }
                };
                any = true;
                match val.checked_mul(16).and_then(|v| v.checked_add(d)) {
                    Some(next) => val = next,
                    None => {
                        ok = false;
                        break;
                    }
                }
            }
            (if ok && any { val } else { 0 }, close + 1)
        }
        Some(&c) => (c as u32, 2),
        None => (92, 1),
    }
}

fn flatten_const_inner(
    ex: &Expander,
    item: u32,
    leaf: u32,
    def: u32,
    cap: usize,
    lazy: Option<&LazyBody>,
    root: usize,
) -> Body {
    let inline_consts = matches!(ex.arena.kind(leaf as usize), k::ARRAY_LEN | k::CONST_ARG | k::DISCR);
    let mut f = Flattener::new(ex, body_with_cap(def, cap), inline_consts);
    let sp = f.span(item as usize);
    f.b.push(k::FN, 0, ex.arena.payload[item as usize], NONE, sp);
    let pn = f.b.push(k::PARAMS, 0, NONE, 0, sp);
    f.b.size[pn as usize] = 1;
    let blk = f.b.push(k::E_BLOCK, 0, NONE, 0, sp);
    let st = f.b.push(k::STMT_EXPR, 0, NONE, blk, sp);
    let toks = lazy.and_then(|lb| lb.toks.as_ref()).unwrap_or(&ex.toks);
    if let Some(lb) = lazy {
        f.lazy = Some((&lb.arena, toks, lb.src.as_deref()));
    }
    f.emit(root, st);
    f.b.size[st as usize] = f.b.len() as u32 - st;
    f.b.size[blk as usize] = f.b.len() as u32 - blk;
    f.b.size[0] = f.b.len() as u32;
    if f.has_labeled {
        label_hygiene(toks, &mut f.b);
    }
    shrink_body_if_slack(&mut f.b);
    f.b
}

/// Fast-path flattener for trivial literal signature consts (`ARRAY_LEN`, `CONST_ARG`, `DISCR`) whose token span is a
/// single literal (`4`, `32usize`, `true`, `'a'`, `b'a'`) or negated integer (`-1`, `-0x10`): emits the exact same
/// flat `Body` as `expand_bodies` + `flatten_const` without staging, parsing, scanning, or path-resolving the leaf.
pub fn try_flatten_const_lit(ex: &Expander, item: u32, leaf: u32, def: u32) -> Option<Body> {
    if ex.body_root.contains_key(&leaf) || ex.dead.get(leaf as usize).copied().unwrap_or(1) != 0 {
        return None;
    }
    let a = &ex.arena;
    let t = &ex.toks;
    let lo = a.tok_lo[leaf as usize] as usize;
    let hi = a.tok_hi[leaf as usize] as usize;
    if lo >= hi || hi > t.len() {
        return None;
    }
    let (neg, lit_tok) = if hi == lo + 1 {
        let kd = t.kind[lo];
        let ok = matches!(kd, 2 | 4 | 5)
            || (kd == 0
                && (t.flags[lo] & concorde_expand::tok::F_RAW) == 0
                && matches!(t.aux[lo], concorde_lex::sym::KW_TRUE | concorde_lex::sym::KW_FALSE));
        if !ok {
            return None;
        }
        (false, lo)
    } else if hi == lo + 2 && t.kind[lo] == 12 && t.aux[lo] == b'-' as u32 && t.kind[lo + 1] == 2 {
        (true, lo + 1)
    } else {
        return None;
    };
    let cap = if neg { 6 } else { 5 };
    let mut f = Flattener::new(ex, body_with_cap(def, cap), true);
    let sp = f.span(item as usize);
    f.b.push(k::FN, 0, a.payload[item as usize], NONE, sp);
    let pn = f.b.push(k::PARAMS, 0, NONE, 0, sp);
    f.b.size[pn as usize] = 1;
    let blk = f.b.push(k::E_BLOCK, 0, NONE, 0, sp);
    let st = f.b.push(k::STMT_EXPR, 0, NONE, blk, sp);
    let lit_parent = if neg {
        let usp = [t.lo[lo], t.hi[lit_tok]];
        let un = f.b.push(k::E_UNARY, k::U_NEG, NONE, st, usp);
        f.b.tok[un as usize] = lo as u32;
        un
    } else {
        st
    };
    let lsp = [t.lo[lit_tok], t.hi[lit_tok]];
    let me = f.b.push(k::E_LIT, 0, lit_tok as u32, lit_parent, lsp);
    f.b.tok[me as usize] = lit_tok as u32;
    let (c, s) = f.lit_class(lit_tok as u32);
    f.b.lit[me as usize] = c;
    f.b.suffix[me as usize] = s;
    f.b.litval[me as usize] = f.lit_value(lit_tok as u32, c);
    f.b.size[me as usize] = 1;
    if neg {
        f.b.size[lit_parent as usize] = f.b.len() as u32 - lit_parent;
    }
    f.b.size[st as usize] = f.b.len() as u32 - st;
    f.b.size[blk as usize] = f.b.len() as u32 - blk;
    f.b.size[0] = f.b.len() as u32;
    Some(f.b)
}

/// Fast-path flattener for single-identifier signature consts (`[u8; N]`, `Foo<N>`, `Variant = CONST`): emits the
/// exact same 6-node `FN -> PARAMS -> E_BLOCK -> STMT_EXPR -> E_PATH -> PATH_SEG` flat `Body` as `expand_bodies` +
/// `flatten_const` without staging, parsing, or scanning the leaf (still resolved via `resolve_bodies`).
pub fn try_flatten_const_ident(ex: &Expander, item: u32, leaf: u32, def: u32) -> Option<Body> {
    if ex.body_root.contains_key(&leaf) || ex.dead.get(leaf as usize).copied().unwrap_or(1) != 0 {
        return None;
    }
    let a = &ex.arena;
    let t = &ex.toks;
    let lo = a.tok_lo[leaf as usize] as usize;
    let hi = a.tok_hi[leaf as usize] as usize;
    if hi != lo + 1 || hi > t.len() || t.kind[lo] != 0 || (t.flags[lo] & concorde_expand::tok::F_RAW) != 0 {
        return None;
    }
    let sym = t.aux[lo];
    if sym < concorde_lex::sym::FIRST_DYNAMIC || sym == concorde_expand::tok::DOLLAR_CRATE || sym == NONE {
        return None;
    }
    let mut f = Flattener::new(ex, body_with_cap(def, 6), true);
    let sp = f.span(item as usize);
    f.b.push(k::FN, 0, a.payload[item as usize], NONE, sp);
    let pn = f.b.push(k::PARAMS, 0, NONE, 0, sp);
    f.b.size[pn as usize] = 1;
    let blk = f.b.push(k::E_BLOCK, 0, NONE, 0, sp);
    let st = f.b.push(k::STMT_EXPR, 0, NONE, blk, sp);
    let psp = [t.lo[lo], t.hi[lo]];
    let ep = f.b.push(k::E_PATH, 0, NONE, st, psp);
    f.b.tok[ep as usize] = lo as u32;
    let seg = f.b.push(k::PATH_SEG, 0, sym, ep, psp);
    f.b.tok[seg as usize] = lo as u32;
    f.b.size[seg as usize] = 1;
    f.b.size[ep as usize] = 2;
    f.b.size[st as usize] = 3;
    f.b.size[blk as usize] = 4;
    f.b.size[0] = 6;
    Some(f.b)
}

/// A const or static initializer as a body: a synthetic `FN` root with an empty parameter list and a block whose tail
/// is the initializer expression, so it is checked like `fn() -> T { init }`.
pub fn flatten_const(ex: &Expander, item: u32, leaf: u32, def: u32) -> Option<Body> {
    let root = *ex.body_root.get(&leaf)?;
    let s = ex.arena.size.get(root as usize).map_or(0, |&s| s as usize);
    Some(flatten_const_inner(ex, item, leaf, def, s + 4, None, root as usize))
}

/// Like [`flatten_const`], for a `CONST_INIT` parsed on demand into a standalone [`LazyBody`] (`Options::lazy_std_bodies`).
pub fn flatten_const_lazy(ex: &Expander, item: u32, leaf: u32, lb: &LazyBody, def: u32) -> Option<Body> {
    (!lb.arena.is_empty()).then(|| flatten_const_inner(ex, item, leaf, def, lb.arena.len() + 4, Some(lb), 0))
}

#[cfg(test)]
mod tests {
    use super::*;
    use concorde_expand::arena::Arena;
    use concorde_expand::driver::ExpandInput;
    use concorde_expand::tok::{Source, Symbols, Toks};

    fn push_arena(a: &mut Arena, kind: u16, flags: u32, parent: u32) -> usize {
        let i = a.len();
        a.head.push((flags << 16) | kind as u32);
        a.parent.push(parent);
        a.size.push(1);
        a.tok_lo.push(0);
        a.tok_hi.push(0);
        a.payload.push(NONE);
        i
    }

    fn close_arena(a: &mut Arena, i: usize) {
        a.size[i] = (a.len() - i) as u32;
    }

    /// Regression for `bevy_gizmos_render::pipeline_2d`:
    /// `vec![ #[cfg(false)] "SIXTEEN_BYTE_ALIGNMENT".into() ]` wraps the cfg-stripped element in invisible
    /// `E_PAREN`s; flattening must omit the resulting 0-child `E_PAREN` (including nested parens and statements)
    /// so `E_ARRAY` becomes empty `[]` and `genr.rs` never sees a 0-child `E_PAREN`.
    #[test]
    fn cfg_stripped_expr_inside_macro_parens_omits_empty_paren() {
        let mut a = Arena::default();
        // Root 0: `E_ARRAY` containing `[ ( dead ), (( dead )), ( live ) ]`.
        let arr = push_arena(&mut a, k::E_ARRAY, 0, NONE);
        let p1 = push_arena(&mut a, k::E_PAREN, 0, arr as u32);
        let dead1 = push_arena(&mut a, k::E_PATH, 0, p1 as u32);
        close_arena(&mut a, dead1);
        close_arena(&mut a, p1);
        let p2_out = push_arena(&mut a, k::E_PAREN, 0, arr as u32);
        let p2_in = push_arena(&mut a, k::E_PAREN, 0, p2_out as u32);
        let dead2 = push_arena(&mut a, k::E_PATH, 0, p2_in as u32);
        close_arena(&mut a, dead2);
        close_arena(&mut a, p2_in);
        close_arena(&mut a, p2_out);
        let p3 = push_arena(&mut a, k::E_PAREN, 0, arr as u32);
        let live = push_arena(&mut a, k::E_PATH, 0, p3 as u32);
        close_arena(&mut a, live);
        close_arena(&mut a, p3);
        close_arena(&mut a, arr);

        // Root 1: `E_ARRAY` containing ONLY `[ ( dead ) ]` -> must flatten to empty `[]`.
        let arr_empty = push_arena(&mut a, k::E_ARRAY, 0, NONE);
        let p_only = push_arena(&mut a, k::E_PAREN, 0, arr_empty as u32);
        let dead_only = push_arena(&mut a, k::E_PATH, 0, p_only as u32);
        close_arena(&mut a, dead_only);
        close_arena(&mut a, p_only);
        close_arena(&mut a, arr_empty);

        // Root 2: `E_BLOCK` containing `{ ( dead ); }` -> must flatten to empty block `{}`.
        let blk = push_arena(&mut a, k::E_BLOCK, 0, NONE);
        let st = push_arena(&mut a, k::STMT_SEMI, 0, blk as u32);
        let p_st = push_arena(&mut a, k::E_PAREN, 0, st as u32);
        let dead_st = push_arena(&mut a, k::E_PATH, 0, p_st as u32);
        close_arena(&mut a, dead_st);
        close_arena(&mut a, p_st);
        close_arena(&mut a, st);
        close_arena(&mut a, blk);

        let n = a.len();
        let mut ex = Expander::new(ExpandInput {
            toks: Toks::default(),
            src: Source::new(Vec::new()),
            syms: Symbols::default(),
            arena: a,
            crates: vec![],
        });
        ex.dead = vec![0; n];
        ex.dead[dead1] = 1;
        ex.dead[dead2] = 1;
        ex.dead[dead_only] = 1;
        ex.dead[dead_st] = 1;

        let mut f1 = Flattener::new(&ex, Body::default(), false);
        f1.emit(arr, NONE);
        assert_eq!(f1.b.kid_list(0).len(), 1, "only the live parenthesized element should remain");
        let kept_paren = f1.b.kid_list(0)[0];
        assert_eq!(f1.b.kind[kept_paren as usize], k::E_PAREN);
        assert_eq!(f1.b.kid_list(kept_paren).len(), 1);

        let mut f2 = Flattener::new(&ex, Body::default(), false);
        f2.emit(arr_empty, NONE);
        assert_eq!(f2.b.kind[0], k::E_ARRAY);
        assert!(f2.b.kid_list(0).is_empty(), "single cfg-stripped element must flatten to empty []");

        let mut f3 = Flattener::new(&ex, Body::default(), false);
        f3.emit(blk, NONE);
        assert_eq!(f3.b.kind[0], k::E_BLOCK);
        assert!(f3.b.kid_list(0).is_empty(), "stmt wrapping cfg-stripped paren must be omitted");
    }

    #[test]
    fn parse_int_float_and_unescape_fast_paths() {
        assert_eq!(parse_int_lit(b"0"), 0);
        assert_eq!(parse_int_lit(b"42_u32"), 42);
        assert_eq!(parse_int_lit(b"1_000_000usize"), 1_000_000);
        assert_eq!(parse_int_lit(b"0x_DEAD_BEEF_u64"), 0xDEAD_BEEF);
        assert_eq!(parse_int_lit(b"0b1010_0101u8"), 0b1010_0101);
        assert_eq!(parse_int_lit(b"0o77_u32"), 0o77);
        assert_eq!(parse_int_lit(b"0b102"), 2);
        assert_eq!(parse_int_lit(b"0x1g"), 1);
        assert_eq!(parse_int_lit(b"0X10"), 0);
        assert_eq!(parse_int_lit(b"0x"), u64::MAX);
        assert_eq!(parse_int_lit(b"0x_u32"), u64::MAX);
        assert_eq!(parse_int_lit(b"18446744073709551615u64"), u64::MAX);
        assert_eq!(parse_int_lit(b"0x1_0000_0000_0000_0000"), u64::MAX);
        assert_eq!(parse_int_lit(b"340282366920938463463374607431768211455u128"), u64::MAX);

        assert_eq!(parse_float_lit(b"3.5"), 3.5f64.to_bits());
        assert_eq!(parse_float_lit(b"1_000.25_f64"), 1000.25f64.to_bits());
        assert_eq!(parse_float_lit(b"1e-3f32"), 1e-3f64.to_bits());
        assert_eq!(parse_float_lit(b"2.5E+2_f64"), 250.0f64.to_bits());
        let long = b"0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_1.5f64";
        assert!(long.len() > 64);
        assert_eq!(parse_float_lit(long), 1.5f64.to_bits());

        assert_eq!(unescape_one(b"abc"), (b'a' as u32, 1));
        assert_eq!(unescape_one("éx".as_bytes()), ('é' as u32, 2));
        assert_eq!(unescape_one(b"\\n"), (10, 2));
        assert_eq!(unescape_one(b"\\x7f"), (0x7f, 4));
        assert_eq!(unescape_one(b"\\u{1_F600}"), (0x1F600, 10));
        // Malformed / truncated escapes must never panic.
        assert_eq!(unescape_one(b"\\x"), (0, 2));
        assert_eq!(unescape_one(b"\\x4"), (0, 3));
        assert_eq!(unescape_one(b"\\u"), (0, 2));
        assert_eq!(unescape_one(b"\\u{"), (0, 3));
        assert_eq!(unescape_one(b"\\u}"), (0, 3));
    }

    /// Regression: flattening must never drop `if check_language_ub()` / `if s == "check_library_ub"` statements or
    /// `assert_unsafe_precondition!` macro invocations based on token text.
    #[test]
    fn ub_check_like_stmts_and_macros_are_never_dropped_during_flatten() {
        let mut src_bytes = Vec::new();
        let mut toks = Toks::default();
        let mut push_tok = |kind: u8, text: &[u8]| -> u32 {
            let lo = src_bytes.len() as u32;
            src_bytes.extend_from_slice(text);
            let hi = src_bytes.len() as u32;
            let idx = toks.lo.len() as u32;
            toks.kind.push(kind);
            toks.flags.push(0);
            toks.lo.push(lo);
            toks.hi.push(hi);
            toks.aux.push(NONE);
            toks.ctx.push(0);
            idx
        };
        let t_lang_ub = push_tok(concorde_expand::tok::kind::IDENT, b"check_language_ub");
        let t_lib_str = push_tok(concorde_expand::tok::kind::LIT_STR, b"\"check_library_ub\"");
        let t_macro = push_tok(concorde_expand::tok::kind::IDENT, b"assert_unsafe_precondition");

        let mut a = Arena::default();
        let blk = push_arena(&mut a, k::E_BLOCK, 0, NONE);

        // Stmt 1: `if check_language_ub() { .. } else { .. }`
        let st1 = push_arena(&mut a, k::STMT_EXPR, 0, blk as u32);
        let if1 = push_arena(&mut a, k::E_IF, k::F_HAS_ELSE, st1 as u32);
        let cond1 = push_arena(&mut a, k::E_PATH, 0, if1 as u32);
        a.tok_lo[cond1] = t_lang_ub;
        a.tok_hi[cond1] = t_lang_ub + 1;
        close_arena(&mut a, cond1);
        let then1 = push_arena(&mut a, k::E_BLOCK, 0, if1 as u32);
        close_arena(&mut a, then1);
        let else1 = push_arena(&mut a, k::E_BLOCK, 0, if1 as u32);
        close_arena(&mut a, else1);
        close_arena(&mut a, if1);
        close_arena(&mut a, st1);

        // Stmt 2: `if "check_library_ub" { .. };`
        let st2 = push_arena(&mut a, k::STMT_SEMI, 0, blk as u32);
        let if2 = push_arena(&mut a, k::E_IF, 0, st2 as u32);
        let cond2 = push_arena(&mut a, k::E_LIT, 0, if2 as u32);
        a.tok_lo[cond2] = t_lib_str;
        a.tok_hi[cond2] = t_lib_str + 1;
        a.payload[cond2] = t_lib_str;
        close_arena(&mut a, cond2);
        let then2 = push_arena(&mut a, k::E_BLOCK, 0, if2 as u32);
        close_arena(&mut a, then2);
        close_arena(&mut a, if2);
        close_arena(&mut a, st2);

        // Stmt 3: `assert_unsafe_precondition!();` as `STMT_MACRO`
        let st3 = push_arena(&mut a, xk::STMT_MACRO, 0, blk as u32);
        a.tok_lo[st3] = t_macro;
        a.tok_hi[st3] = t_macro + 1;
        close_arena(&mut a, st3);

        close_arena(&mut a, blk);

        let ex = Expander::new(ExpandInput {
            toks,
            src: Source::new(src_bytes),
            syms: Symbols::default(),
            arena: a,
            crates: vec![],
        });
        let mut f = Flattener::new(&ex, Body::default(), false);
        f.emit(blk, NONE);

        let stmts = f.b.kid_list(0);
        assert_eq!(stmts.len(), 3, "all three statements must be preserved, got kinds {:?}", stmts.iter().map(|&n| f.b.kind[n as usize]).collect::<Vec<_>>());
        assert_eq!(f.b.kind[stmts[0] as usize], k::STMT_EXPR);
        assert_eq!(f.b.kind[f.b.kid_list(stmts[0])[0] as usize], k::E_IF);
        assert_eq!(f.b.kind[stmts[1] as usize], k::STMT_SEMI);
        assert_eq!(f.b.kind[f.b.kid_list(stmts[1])[0] as usize], k::E_IF);
        assert_eq!(f.b.kind[stmts[2] as usize], xk::STMT_MACRO);
    }

    /// End-to-end regression: user code with `if check_language_ub() { .. } else { .. }`,
    /// `if s == "check_library_ub" { .. }`, and a user-defined `assert_unsafe_precondition!()` must never be
    /// dropped during flattening and must retain full type checking and side-effect AST nodes.
    #[test]
    fn user_ub_check_names_and_macro_are_preserved_and_typechecked() {
        let out = std::process::Command::new("rustc").args(["--print", "sysroot"]).output().expect("rustc");
        let sysroot = String::from_utf8(out.stdout).unwrap().trim().to_string();
        let library = std::path::PathBuf::from(format!("{sysroot}/lib/rustlib/src/rust/library"));
        let path = std::env::temp_dir().join(format!("concorde_ub_names_keep_{}.rs", std::process::id()));
        let src = r#"
fn check_language_ub() -> bool { true }

macro_rules! assert_unsafe_precondition {
    ($v:expr) => {
        let _: i32 = $v;
    };
}

pub fn if_else_clean(x: &mut i32) -> i32 {
    if check_language_ub() {
        *x = 1;
        10
    } else {
        *x = 2;
        20
    }
}

pub fn if_else_type_err() -> i32 {
    if check_language_ub() {
        "bad"
    } else {
        1
    }
}

pub fn if_no_else_type_err() {
    if check_language_ub() {
        let _: i32 = "bad";
    }
}

pub fn str_cond_clean(s: &str, out: &mut bool) {
    if s == "check_library_ub" {
        *out = true;
    }
}

pub fn str_cond_type_err(s: &str) {
    if s == "check_library_ub" {
        let _: i32 = "not_an_int";
    }
}

pub fn user_macro_clean() {
    assert_unsafe_precondition!(42);
}

pub fn user_macro_type_err() {
    assert_unsafe_precondition!("wrong_type");
}
"#;
        std::fs::write(&path, src).expect("write temp crate");
        let mut opts = concorde_front::Options::new(library);
        opts.lazy = true;
        opts.bodies = true;
        opts.lazy_std_bodies = true;
        opts.user = Some(concorde_load::UserCrate {
            name: "ub_names_keep_test".into(),
            root: path.clone(),
            edition: 2021,
            debug: true,
            features: vec![],
            cfgs: vec![],
        });
        let mut world = concorde_front::run(&opts, std::time::Instant::now())
            .expect("front")
            .into_world()
            .expect("world");
        let want = vec![
            "ub_names_keep_test::if_else_clean".to_string(),
            "ub_names_keep_test::if_else_type_err".to_string(),
            "ub_names_keep_test::if_no_else_type_err".to_string(),
            "ub_names_keep_test::str_cond_clean".to_string(),
            "ub_names_keep_test::str_cond_type_err".to_string(),
            "ub_names_keep_test::user_macro_clean".to_string(),
            "ub_names_keep_test::user_macro_type_err".to_string(),
        ];
        let prep = crate::prep::prepare(&mut world, &[], &[], &want).expect("prepare");
        let _ = std::fs::remove_file(&path);
        drop(world);

        let lang = crate::cx::Lang::new(&prep.facts);
        let body_refs: Vec<&crate::ast::Body> = prep.bodies.iter().collect();
        let mut chk = crate::cx::Chk::new(
            &prep.facts,
            &prep.sworld,
            concorde_ty::solve_cpu::Solver::new(&prep.sworld, prep.tcx),
            &lang,
            body_refs,
        );
        chk.run();
        let (_typed, verdicts) = chk.typed_with_verdicts(false);
        let by_name = |name: &str| -> (&crate::ast::Body, &crate::exec::Verdict) {
            let idx = prep.body_paths.iter().position(|p| p == name).unwrap_or_else(|| panic!("missing {name}"));
            (&prep.bodies[idx], &verdicts[idx])
        };

        // Clean bodies must preserve their `E_IF` / expanded `STMT_LET` nodes and type-check cleanly.
        let (b, v) = by_name("ub_names_keep_test::if_else_clean");
        assert_eq!(v, &crate::exec::Verdict::Clean, "if_else_clean must be Clean: {v:?}");
        assert!(b.kind.contains(&k::E_IF), "if_else_clean must retain E_IF");
        assert!(b.kind.contains(&k::E_ASSIGN), "if_else_clean must retain branch assignments");

        let (b, v) = by_name("ub_names_keep_test::str_cond_clean");
        assert_eq!(v, &crate::exec::Verdict::Clean, "str_cond_clean must be Clean: {v:?}");
        assert!(b.kind.contains(&k::E_IF), "str_cond_clean must retain E_IF");
        assert!(b.kind.contains(&k::E_ASSIGN), "str_cond_clean must retain assignment");

        let (b, v) = by_name("ub_names_keep_test::user_macro_clean");
        assert_eq!(v, &crate::exec::Verdict::Clean, "user_macro_clean must be Clean: {v:?}");
        assert!(b.kind.contains(&k::STMT_LET), "user_macro_clean must retain expanded STMT_LET");

        // Ill-typed bodies must NOT have their statements dropped — each must report a TypeError verdict.
        for bad in [
            "ub_names_keep_test::if_else_type_err",
            "ub_names_keep_test::if_no_else_type_err",
            "ub_names_keep_test::str_cond_type_err",
            "ub_names_keep_test::user_macro_type_err",
        ] {
            let (_, v) = by_name(bad);
            assert!(
                matches!(v, crate::exec::Verdict::TypeError(_)),
                "{bad} must report a TypeError (not be silently dropped), got {v:?}"
            );
        }
    }

    #[test]
    fn flattener_body_attr_exps_and_fused_flags_match_full_passes() {
        let mut a = Arena::default();
        let file = push_arena(&mut a, k::FILE, 0, NONE);
        let blk = push_arena(&mut a, k::E_BLOCK, 0, file as u32);
        let st_replaced = push_arena(&mut a, k::STMT_SEMI, 0, blk as u32);
        let _orig_lit = push_arena(&mut a, k::E_LIT, 0, st_replaced as u32);
        close_arena(&mut a, st_replaced);
        let st_plain = push_arena(&mut a, k::STMT_EXPR, 0, blk as u32);
        let cl = push_arena(&mut a, k::E_CLOSURE, k::F_ASYNC, st_plain as u32);
        let cl_blk = push_arena(&mut a, k::E_BLOCK, k::F_BLOCK_LABEL, cl as u32);
        close_arena(&mut a, cl_blk);
        close_arena(&mut a, cl);
        close_arena(&mut a, st_plain);
        close_arena(&mut a, blk);
        close_arena(&mut a, file);
        // Expansion attached outside `file` with parent `st_replaced`.
        let repl_st = push_arena(&mut a, k::STMT_LET, 0, st_replaced as u32);
        close_arena(&mut a, repl_st);

        let mut ex = Expander::new(ExpandInput {
            toks: Toks::default(),
            src: Source::new(vec![]),
            syms: Symbols::new(vec![], vec![]),
            arena: a,
            crates: vec![],
        });
        ex.expansions.push(concorde_expand::driver::Exp {
            node: st_replaced as u32,
            macro_id: NONE,
            lo: 0,
            hi: 0,
            root: repl_st as u32,
            arm: 0,
            ctx_base: 0,
            args: (0, 0),
        });
        ex.exp_of.insert(st_replaced as u32, 0);
        ex.body_attr_exps.insert(st_replaced as u32);

        let mut f = Flattener::new(&ex, Body::default(), false);
        f.emit(blk, NONE);
        assert!(f.has_async_closure, "async closure must set has_async_closure");
        assert!(f.has_labeled, "labeled block must set has_labeled");
        assert!(f.b.kind.contains(&k::STMT_LET), "body_attr_exps entry must emit replacement STMT_LET");
        assert!(!f.b.kind.contains(&k::STMT_SEMI), "replaced STMT_SEMI must not be emitted");

        // Plain body with neither async closure nor labeled loop/block leaves both flags false.
        let mut a2 = Arena::default();
        let b2 = push_arena(&mut a2, k::E_BLOCK, 0, NONE);
        let s2 = push_arena(&mut a2, k::STMT_EXPR, 0, b2 as u32);
        let _p2 = push_arena(&mut a2, k::E_PATH, 0, s2 as u32);
        close_arena(&mut a2, s2);
        close_arena(&mut a2, b2);
        let ex2 = Expander::new(ExpandInput {
            toks: Toks::default(),
            src: Source::new(vec![]),
            syms: Symbols::new(vec![], vec![]),
            arena: a2,
            crates: vec![],
        });
        let mut f2 = Flattener::new(&ex2, Body::default(), false);
        f2.emit(b2, NONE);
        assert!(!f2.has_async_closure);
        assert!(!f2.has_labeled);
    }

    #[test]
    fn wave109_flatten_body_capacity_excludes_param_types_and_slack() {
        let mut a = Arena::default();
        let file = push_arena(&mut a, k::FILE, 0, NONE);
        // `fn f(&self, a: BigGenericType<...40 type nodes...>) { x }`
        let fnode = push_arena(&mut a, k::FN, 0, file as u32);
        let params = push_arena(&mut a, k::PARAMS, 0, fnode as u32);
        let _self_p = push_arena(&mut a, k::SELF_PARAM, 0, params as u32);
        let p1 = push_arena(&mut a, k::PARAM, 0, params as u32);
        let _pat = push_arena(&mut a, k::PAT_IDENT, 0, p1 as u32);
        let ty = push_arena(&mut a, k::TY_PATH, 0, p1 as u32);
        for _ in 0..40 {
            let _seg = push_arena(&mut a, k::PATH_SEG, 0, ty as u32);
        }
        close_arena(&mut a, ty);
        close_arena(&mut a, p1);
        close_arena(&mut a, params);
        let fn_leaf = push_arena(&mut a, k::FN_BODY, 0, fnode as u32);
        close_arena(&mut a, fnode);

        let cnode = push_arena(&mut a, k::CONST, 0, file as u32);
        let const_leaf = push_arena(&mut a, k::CONST_INIT, 0, cnode as u32);
        close_arena(&mut a, cnode);
        close_arena(&mut a, file);

        // Parsed body block (3 nodes) & parsed const expr (2 nodes) attached out-of-line via `body_root`.
        let fn_root = push_arena(&mut a, k::E_BLOCK, 0, fn_leaf as u32);
        let st = push_arena(&mut a, k::STMT_EXPR, 0, fn_root as u32);
        let _ep = push_arena(&mut a, k::E_PATH, 0, st as u32);
        close_arena(&mut a, st);
        close_arena(&mut a, fn_root);

        let c_root = push_arena(&mut a, k::E_PATH, 0, const_leaf as u32);
        let _cseg = push_arena(&mut a, k::PATH_SEG, 0, c_root as u32);
        close_arena(&mut a, c_root);

        let mut ex = Expander::new(ExpandInput {
            toks: Toks::default(),
            src: Source::new(vec![]),
            syms: Symbols::new(vec![], vec![]),
            arena: a,
            crates: vec![],
        });
        ex.body_root.insert(fn_leaf as u32, fn_root as u32);
        ex.body_root.insert(const_leaf as u32, c_root as u32);

        let fb = flatten_fn(&ex, fnode as u32, fn_leaf as u32, 7).expect("flatten_fn");
        // FN + PARAMS + SELF_PARAM + PARAM + PAT_IDENT (5 header) + E_BLOCK + STMT_EXPR + E_PATH (3 body) = 8 nodes.
        assert_eq!(fb.len(), 8);
        assert_eq!(fb.kind.capacity(), 8, "tight capacity must exclude the 41 parameter type nodes and 25% slack");

        let cb = flatten_const(&ex, cnode as u32, const_leaf as u32, 9).expect("flatten_const");
        // FN + PARAMS + E_BLOCK + STMT_EXPR (4 header) + E_PATH + PATH_SEG (2 init) = 6 nodes.
        assert_eq!(cb.len(), 6);
        assert_eq!(cb.kind.capacity(), 6, "tight const capacity must match exact header + init size");
    }

    #[test]
    fn wave128_shrink_body_if_slack_and_zero_alloc_unescape_exact() {
        // 1. Over-allocated Body (simulating macro doubling or #[cfg] pruning: cap=256, len=40) shrinks cleanly.
        let mut b = body_with_cap(1, 256);
        for i in 0..40u32 {
            b.push(k::E_LIT, 0, i, NONE, [0, 0]);
        }
        b.lits.reserve(512);
        b.lits.extend_from_slice(b"hello");
        assert!(b.kind.capacity() >= 256);
        shrink_body_if_slack(&mut b);
        assert_eq!(b.kind.len(), 40);
        assert!(b.kind.capacity() < 256 && b.litval.capacity() < 256 && b.old.capacity() < 256);
        assert!(b.lits.capacity() < 512);
        assert_eq!(&b.lits, b"hello");

        // 2. Exact-fit Body is untouched.
        let mut exact = body_with_cap(2, 100);
        for i in 0..100u32 {
            exact.push(k::E_LIT, 0, i, NONE, [0, 0]);
        }
        let cap_before = exact.kind.capacity();
        shrink_body_if_slack(&mut exact);
        assert_eq!(exact.kind.capacity(), cap_before);

        // 3. Zero-alloc `unescape_one` across ASCII, valid UTF-8, `\x`, and `\u{...}` with underscores & bad escapes.
        assert_eq!(unescape_one(b"a"), (b'a' as u32, 1));
        assert_eq!(unescape_one("€x".as_bytes()), ('€' as u32, 3));
        assert_eq!(unescape_one("😀".as_bytes()), ('😀' as u32, 4));
        assert_eq!(unescape_one(b"\\n"), (10, 2));
        assert_eq!(unescape_one(b"\\x7f"), (0x7f, 4));
        assert_eq!(unescape_one(b"\\xZZ"), (0, 4));
        assert_eq!(unescape_one(b"\\u{1_F6_00}rest"), (0x1F600, 11));
        assert_eq!(unescape_one(b"\\u{0041}"), (0x41, 8));
        assert_eq!(unescape_one(b"\\u{}"), (0, 4));
        assert_eq!(unescape_one(b"\\u{gggg}"), (0, 8));
    }

    #[test]
    fn wave136_parallel_giant_match_and_block_split_bit_identical() {
        let mut src_bytes = Vec::new();
        let mut toks = Toks::default();
        let mut push_tok = |kind: u8, s: &str| -> u32 {
            let idx = toks.kind.len() as u32;
            let lo = src_bytes.len() as u32;
            src_bytes.extend_from_slice(s.as_bytes());
            let hi = src_bytes.len() as u32;
            toks.kind.push(kind);
            toks.flags.push(0);
            toks.lo.push(lo);
            toks.hi.push(hi);
            toks.aux.push(NONE);
            toks.ctx.push(0);
            idx
        };

        let mut a = Arena::default();
        let fnode = push_arena(&mut a, k::FN, 0, NONE);
        let ps = push_arena(&mut a, k::PARAMS, 0, fnode as u32);
        close_arena(&mut a, ps);
        let leaf = push_arena(&mut a, k::FN_BODY, 0, fnode as u32);
        close_arena(&mut a, leaf);
        close_arena(&mut a, fnode);

        // Build a 96-arm `E_MATCH` with string literals (exercising `lits` + `litval` offset adjustment),
        // integer literals, and `#[cfg]` dead arms.
        let root = push_arena(&mut a, k::E_BLOCK, 0, NONE);
        let st = push_arena(&mut a, k::STMT_EXPR, 0, root as u32);
        let m = push_arena(&mut a, k::E_MATCH, 0, st as u32);
        let scrut_tok = push_tok(4, "\"scrutinee\"");
        let scrut = push_arena(&mut a, k::E_LIT, 0, m as u32);
        a.payload[scrut] = scrut_tok;
        a.tok_lo[scrut] = scrut_tok;
        a.tok_hi[scrut] = scrut_tok + 1;
        close_arena(&mut a, scrut);

        let mut dead_nodes = Vec::new();
        for i in 0..96usize {
            let arm = push_arena(&mut a, k::ARM, 0, m as u32);
            if i == 17 || i == 63 {
                dead_nodes.push(arm);
            }
            let pat = push_arena(&mut a, k::PAT_LIT, 0, arm as u32);
            let ptok = push_tok(2, &i.to_string());
            a.tok_lo[pat] = ptok;
            a.tok_hi[pat] = ptok + 1;
            close_arena(&mut a, pat);

            let body = push_arena(&mut a, k::E_LIT, 0, arm as u32);
            let btok = push_tok(4, &format!("\"arm_str_{i}_payload\""));
            a.payload[body] = btok;
            a.tok_lo[body] = btok;
            a.tok_hi[body] = btok + 1;
            close_arena(&mut a, body);
            close_arena(&mut a, arm);
        }
        close_arena(&mut a, m);
        close_arena(&mut a, st);
        close_arena(&mut a, root);

        let mut dead = vec![0u8; a.len()];
        for d in dead_nodes {
            dead[d] = 1;
        }
        let mut ex = Expander::new(ExpandInput {
            src: Source::new(src_bytes),
            syms: Symbols::new(vec![], vec![]),
            toks,
            arena: a,
            crates: vec![],
        });
        ex.dead = dead;
        ex.body_root.insert(leaf as u32, root as u32);

        let seq = flatten_fn(&ex, fnode as u32, leaf as u32, 42).expect("sequential flatten_fn");
        let spec = find_giant_split_with_min(&ex, leaf as u32, SPLIT_MIN_CHILDREN, 256)
            .expect("must find E_MATCH split");
        assert_eq!(spec.container, m as u32);
        assert!(spec.groups.len() >= 3, "96 arms must split into >= 3 groups, got {}", spec.groups.len());

        let groups: Vec<SubFlat> = std::thread::scope(|sc| {
            let hs: Vec<_> = spec.groups.iter().map(|g| sc.spawn(|| flatten_child_group(&ex, 42, g))).collect();
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        let par = flatten_fn_with_split(&ex, fnode as u32, leaf as u32, 42, spec.container, spec.first_child, &groups)
            .expect("parallel flatten_fn_with_split");
        assert!(super::super::preflat::same(&seq, &par), "parallel split flatten must be 100% bit-exact vs sequential");
        assert_eq!(seq.lits, par.lits);
        assert_eq!(seq.litval, par.litval);
        assert_eq!(seq.parent, par.parent);
        assert_eq!(seq.size, par.size);
        assert_eq!(seq.old, par.old);

        // Also verify giant `E_BLOCK` (>= 64 plain statements) splits and splices bit-identically.
        let mut a2 = Arena::default();
        let fnode2 = push_arena(&mut a2, k::FN, 0, NONE);
        let ps2 = push_arena(&mut a2, k::PARAMS, 0, fnode2 as u32);
        close_arena(&mut a2, ps2);
        let leaf2 = push_arena(&mut a2, k::FN_BODY, 0, fnode2 as u32);
        close_arena(&mut a2, leaf2);
        close_arena(&mut a2, fnode2);
        let blk2 = push_arena(&mut a2, k::E_BLOCK, 0, NONE);
        for _ in 0..80 {
            let st2 = push_arena(&mut a2, k::STMT_SEMI, 0, blk2 as u32);
            let lit2 = push_arena(&mut a2, k::E_LIT, 0, st2 as u32);
            a2.payload[lit2] = scrut_tok;
            a2.tok_lo[lit2] = scrut_tok;
            a2.tok_hi[lit2] = scrut_tok + 1;
            close_arena(&mut a2, lit2);
            close_arena(&mut a2, st2);
        }
        close_arena(&mut a2, blk2);
        let mut ex2 = Expander::new(ExpandInput {
            src: ex.src,
            syms: Symbols::new(vec![], vec![]),
            toks: ex.toks,
            arena: a2,
            crates: vec![],
        });
        ex2.body_root.insert(leaf2 as u32, blk2 as u32);
        let seq2 = flatten_fn(&ex2, fnode2 as u32, leaf2 as u32, 43).expect("sequential block flatten");
        let spec2 = find_giant_split_with_min(&ex2, leaf2 as u32, SPLIT_MIN_CHILDREN, 128)
            .expect("must find E_BLOCK split");
        assert_eq!(spec2.container, blk2 as u32);
        let groups2: Vec<SubFlat> = spec2.groups.iter().map(|g| flatten_child_group(&ex2, 43, g)).collect();
        let par2 =
            flatten_fn_with_split(&ex2, fnode2 as u32, leaf2 as u32, 43, spec2.container, spec2.first_child, &groups2)
                .expect("parallel block flatten");
        assert!(super::super::preflat::same(&seq2, &par2), "parallel block split must be 100% bit-exact vs sequential");
        assert_eq!(seq2.lits, par2.lits);
        assert_eq!(seq2.litval, par2.litval);
    }
}
