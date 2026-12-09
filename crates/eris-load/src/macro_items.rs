//! `cfg_if!` and `cfg_select!` at item position: which branch holds, and the `mod` declarations inside it.
//!
//! std and libc pick their platform modules with these two macros (`cfg_select! { unix => { mod unix; } .. }`), so
//! the module walker has to look inside the invocation. The invocation's token tree is not in the arena (macro
//! arguments are opaque `DELIM` leaves), so the selected branch is walked on tokens: attributes, `pub`, then
//! `mod name;`, `mod name { .. }`, a nested `cfg_if!` / `cfg_select!`, or any other item, skipped by the shape of
//! its end. The branches that do not hold are marked dead in the token `strip` column.

use crate::attrs;
use crate::cfgeval;
use crate::found::{Branch, Found, Parent};
use crate::walk::{Cur, FileCx};
use eris_lex::TokenKind;
use std::sync::atomic::Ordering;

use crate::arena::mark;
use crate::toks::NONE;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Form {
    CfgIf,
    CfgSelect,
}

/// The condition of one arm.
enum Cond {
    Always,
    /// Tokens of `#[cfg(..)]` (including `#[` `]`).
    CfgAttr(usize, usize),
    /// Tokens of a bare predicate (`unix`, `target_os = ".."`, `all(..)`).
    Pred(usize, usize),
}

struct Arm {
    cond: Cond,
    /// The braces of the body, `None` for an arm whose right-hand side is not a brace group.
    body: Option<(usize, usize)>,
}

impl FileCx<'_> {
    /// Handles the invocation whose argument tokens are `lo..hi` (without the outer delimiters).
    pub fn macro_branches(&self, form: Form, call_node: u32, lo: usize, hi: usize, cur: &Cur, found: &mut Found) {
        let t = &self.lv.t;
        let arms = match form {
            Form::CfgIf => cfg_if_arms(t, lo, hi),
            Form::CfgSelect => cfg_select_arms(t, lo, hi),
        };
        let mut chosen = None;
        for (i, arm) in arms.iter().enumerate() {
            let holds = match arm.cond {
                Cond::Always => Ok(true),
                Cond::CfgAttr(l, h) => {
                    attrs::content(t, l, h).map(|c| attrs::cfg_holds(t, self.set, c)).unwrap_or(Ok(false))
                }
                Cond::Pred(l, h) if h == l + 1 && t.is_ident(l, b"_") => Ok(true),
                Cond::Pred(l, h) => cfgeval::eval(t, self.set, l, h),
            };
            let holds = holds.unwrap_or_else(|_| {
                found.cfg_errors += 1;
                false
            });
            if holds && chosen.is_none() && arm.body.is_some() {
                chosen = Some(i);
            }
        }
        for (i, arm) in arms.iter().enumerate() {
            if let (Some((open, close)), false) = (arm.body, Some(i) == chosen) {
                for s in &self.lv.strip[open..=close] {
                    s.fetch_or(mark::DEAD, Ordering::Relaxed);
                }
            }
        }
        let Some((open, close)) = chosen.and_then(|i| arms[i].body) else {
            found.branches.push(Branch { call_node, lo: 0, hi: 0 });
            return;
        };
        found.branches.push(Branch { call_node, lo: open as u32 + 1, hi: close as u32 });
        self.tokens(open + 1, close, cur, found);
    }

    /// Walks the items in tokens `lo..hi`.
    pub fn tokens(&self, lo: usize, hi: usize, cur: &Cur, found: &mut Found) {
        let t = &self.lv.t;
        let mut i = lo;
        while i < hi {
            if t.is(i, TokenKind::DocComment) {
                i += 1;
                continue;
            }
            let mut ranges = Vec::new();
            while t.is_punct(i, b'#') {
                let j = if t.is_punct(i + 1, b'!') { i + 2 } else { i + 1 };
                if !t.is(j, TokenKind::OpenBracket) {
                    break;
                }
                let close = t.close(j);
                ranges.push((i, close + 1));
                i = close + 1;
            }
            let mut j = i;
            if t.is_ident(j, b"pub") {
                j += 1;
                if t.is(j, TokenKind::OpenParen) {
                    j = t.close(j) + 1;
                }
            }
            if t.is_ident(j, b"mod") && t.is(j + 1, TokenKind::Ident) {
                let (name_tok, after) = (j + 1, j + 2);
                let (keep, path) = self.eval_attrs(found, ranges.iter().copied());
                let raw = t.text(name_tok);
                let name = String::from_utf8_lossy(raw.strip_prefix(b"r#").unwrap_or(raw)).into_owned();
                let local = t.aux[name_tok];
                if t.is_punct(after, b';') {
                    self.add_mod(found, cur, name, local, (NONE, j as u32), path.as_deref(), false, !keep);
                    i = after + 1;
                    continue;
                }
                if t.is(after, TokenKind::OpenBrace) {
                    let idx =
                        self.add_mod(found, cur, name.clone(), local, (NONE, j as u32), path.as_deref(), true, !keep);
                    let close = t.close(after);
                    if keep {
                        let inner = Cur {
                            parent: Parent::Local(idx as u32),
                            dir: cur.dir.inline(&name, path.as_deref()),
                            path: found.mods[idx].path.clone(),
                        };
                        self.tokens(after + 1, close, &inner, found);
                    }
                    i = close + 1;
                    continue;
                }
            }
            if t.is(j, TokenKind::Ident) && t.is_punct(j + 1, b'!') && t.is_open(j + 2) {
                let (keep, _) = self.eval_attrs(found, ranges.iter().copied());
                if keep {
                    self.declared_mods(t.text(j), (NONE, j as u32), cur, found);
                }
            }
            if let Some((form, open)) = self.macro_form(j) {
                let (keep, _) = self.eval_attrs(found, ranges.iter().copied());
                let close = t.close(open);
                if keep {
                    self.macro_branches(form, NONE, open + 1, close, cur, found);
                }
                i = close + 1 + t.is_punct(close + 1, b';') as usize;
                continue;
            }
            i = self.skip_item(j.max(i), hi);
        }
    }

    /// `cfg_if!(` / `cfg_if::cfg_if! {` / `cfg_select! {` at `j`: the form and the index of the opening delimiter.
    fn macro_form(&self, mut j: usize) -> Option<(Form, usize)> {
        let t = &self.lv.t;
        if t.is_punct(j, b':') && t.is_punct(j + 1, b':') {
            j += 2;
        }
        while t.is(j, TokenKind::Ident) && t.is_path_sep(j + 1) {
            j += 3;
        }
        if !(t.is(j, TokenKind::Ident) && t.is_punct(j + 1, b'!') && t.is_open(j + 2)) {
            return None;
        }
        match t.text(j) {
            b"cfg_if" => Some((Form::CfgIf, j + 2)),
            b"cfg_select" => Some((Form::CfgSelect, j + 2)),
            _ => None,
        }
    }

    /// The index after the item starting at `j`: after its `;`, or after its first brace group for items that
    /// end with one (functions, structs, impls, macro definitions...).
    fn skip_item(&self, mut j: usize, hi: usize) -> usize {
        let t = &self.lv.t;
        let first = if t.is(j, TokenKind::Ident) { t.text(j) } else { b"" };
        let next_is = |names: &[&[u8]]| names.iter().any(|n| t.is_ident(j + 1, n));
        let semi_only = matches!(first, b"use" | b"static" | b"type" | b"let")
            || (first == b"const"
                && !next_is(&[b"fn", b"unsafe", b"async", b"extern", b"impl", b"trait"])
                && !t.is(j + 1, TokenKind::OpenBrace));
        let start = j;
        while j < hi {
            if t.is_open(j) {
                let c = t.close(j);
                if t.kind[j] == TokenKind::OpenBrace as u8 && !semi_only {
                    return c + 1;
                }
                j = c + 1;
            } else if t.is_punct(j, b';') {
                return j + 1;
            } else {
                j += 1;
            }
        }
        j.max(start + 1).min(hi.max(start + 1))
    }
}

fn cfg_if_arms(t: &crate::toks::Toks, lo: usize, hi: usize) -> Vec<Arm> {
    let mut arms = Vec::new();
    let mut i = lo;
    while i < hi {
        let cond = if t.is_ident(i, b"if") {
            i += 1;
            if !(t.is_punct(i, b'#') && t.is(i + 1, TokenKind::OpenBracket)) {
                break;
            }
            let close = t.close(i + 1);
            let c = Cond::CfgAttr(i, close + 1);
            i = close + 1;
            c
        } else if t.is_ident(i, b"else") {
            i += 1;
            if t.is_ident(i, b"if") {
                continue;
            }
            Cond::Always
        } else {
            break;
        };
        if !t.is(i, TokenKind::OpenBrace) {
            break;
        }
        let close = t.close(i);
        arms.push(Arm { cond, body: Some((i, close)) });
        i = close + 1;
    }
    arms
}

fn cfg_select_arms(t: &crate::toks::Toks, lo: usize, hi: usize) -> Vec<Arm> {
    let mut arms = Vec::new();
    let mut i = lo;
    while i < hi {
        let mut j = i;
        while j < hi && !(t.is_punct(j, b'=') && t.is_punct(j + 1, b'>')) {
            j = if t.is_open(j) { t.close(j) + 1 } else { j + 1 };
        }
        if j >= hi {
            break;
        }
        let cond = Cond::Pred(i, j);
        i = j + 2;
        let body = if t.is(i, TokenKind::OpenBrace) {
            let close = t.close(i);
            let b = (i, close);
            i = close + 1;
            Some(b)
        } else {
            while i < hi && !t.is_punct(i, b',') {
                i = if t.is_open(i) { t.close(i) + 1 } else { i + 1 };
            }
            None
        };
        if t.is_punct(i, b',') {
            i += 1;
        }
        arms.push(Arm { cond, body });
    }
    arms
}
