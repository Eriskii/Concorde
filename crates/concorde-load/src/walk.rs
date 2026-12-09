//! The module walker: finds `mod` declarations in one file, from the header arena for ordinary items and from
//! tokens inside `cfg_if!` / `cfg_select!` branches (see `macro_items`). This file holds the shared state and the
//! arena traversal; the token walk is in `macro_items.rs`.

use crate::arena::ArenaView;
use crate::attrs::{self, Attr};
use crate::cfgset::CfgSet;
use crate::found::{Branch, Found, Parent, RawMod, mflag};
use crate::graph::{CrateId, LAZY_MODULES, MACRO_MODULES};
use crate::known::{K, Known};
use crate::modpath::DirCtx;
use crate::toks::{NONE, Toks};
use concorde_syntax::ast;
use std::sync::atomic::AtomicU8;

/// Where the text of a symbol id found in the tokens or the arena comes from.
#[derive(Clone, Copy)]
pub enum SymSpans<'a> {
    /// A batch's symbol arrays: id -> its span in `t.src`.
    Arrays { lo: &'a [u32], hi: &'a [u32] },
    /// A worker's symbol table (the streaming loader): dynamic ids carry `LOCAL_TAG`, the text is at the first
    /// occurrence the table recorded; the pre-seeded ids are the lexer's.
    Table(&'a [concorde_lex::cpu::stream::Key]),
}

impl SymSpans<'_> {
    /// The text of symbol `s` in `src`.
    pub fn text<'b>(&self, src: &'b [u8], s: u32) -> std::borrow::Cow<'b, [u8]>
    where
        Self: 'b,
    {
        use concorde_lex::cpu::stream::LOCAL_TAG;
        match *self {
            SymSpans::Arrays { lo, hi } => {
                std::borrow::Cow::Borrowed(&src[lo[s as usize] as usize..hi[s as usize] as usize])
            }
            SymSpans::Table(keys) if s & LOCAL_TAG != 0 => {
                let k = &keys[(s - LOCAL_TAG) as usize];
                std::borrow::Cow::Borrowed(&src[k.lo as usize..(k.lo + k.len) as usize])
            }
            SymSpans::Table(_) => std::borrow::Cow::Owned(concorde_lex::sym::PRESEEDED[s as usize].as_bytes().to_vec()),
        }
    }
}

/// Level-wide (or, for the streaming loader, file-wide), read-only inputs of a walk.
pub struct Level<'a> {
    pub t: Toks<'a>,
    pub a: ArenaView<'a>,
    pub known: &'a Known,
    /// Symbol id (of the tokens and the arena) -> its text in `t.src`.
    pub syms: SymSpans<'a>,
    /// This batch's slice of the global token `strip` column.
    pub strip: &'a [AtomicU8],
    pub lazy: bool,
}

/// The module a walk is currently inside.
#[derive(Clone)]
pub struct Cur {
    pub parent: Parent,
    pub dir: DirCtx,
    /// Module path from the crate root (empty in the root file).
    pub path: Vec<String>,
}

/// Per-file inputs: the crate's cfgs and where the file's module is.
pub struct FileCx<'a> {
    pub lv: &'a Level<'a>,
    pub crate_id: CrateId,
    pub set: &'a CfgSet,
}

impl FileCx<'_> {
    /// Text of a batch-local symbol, without a raw-identifier prefix.
    pub fn sym_text(&self, s: u32) -> String {
        let text = self.lv.syms.text(self.lv.t.src, s);
        let b: &[u8] = &text;
        String::from_utf8_lossy(b.strip_prefix(b"r#").unwrap_or(b)).into_owned()
    }

    /// Records a `mod` declaration and returns its index in `found.mods`. `inline` modules and cfg-false ones get no
    /// candidates; a lazy file module keeps its (single, `#[path]`) candidate for `load_lazy`.
    #[allow(clippy::too_many_arguments)]
    pub fn add_mod(
        &self,
        found: &mut Found,
        cur: &Cur,
        name: String,
        name_local: u32,
        decl: (u32, u32),
        path_attr: Option<&str>,
        inline: bool,
        cfg_false: bool,
    ) -> usize {
        let mut path = cur.path.clone();
        path.push(name.clone());
        let mut flags = if inline { mflag::INLINE } else { 0 };
        if decl.0 == NONE {
            flags |= mflag::IN_MACRO;
        }
        let mut cands = Vec::new();
        if cfg_false {
            flags |= mflag::CFG_FALSE;
        } else if !inline {
            cands = cur.dir.file_candidates(&name, path_attr);
            let is_lazy = self.lv.lazy
                && LAZY_MODULES
                    .iter()
                    .any(|(c, p)| *c == self.crate_id && p.iter().copied().eq(path.iter().map(String::as_str)));
            if is_lazy {
                flags |= mflag::LAZY;
            }
        }
        found.mods.push(RawMod {
            parent: cur.parent,
            name,
            name_local,
            decl_node: decl.0,
            decl_tok: decl.1,
            flags,
            path,
            cands,
        });
        found.mods.len() - 1
    }

    /// Whether the cfg-like attributes among the attribute token ranges keep the item; also reports the `#[path]`.
    pub fn eval_attrs(
        &self,
        found: &mut Found,
        ranges: impl Iterator<Item = (usize, usize)>,
    ) -> (bool, Option<String>) {
        let t = &self.lv.t;
        let (mut keep, mut path) = (true, None);
        for (lo, hi) in ranges {
            let Some(c) = attrs::content(t, lo, hi) else { continue };
            self.eval_one(found, c, &mut keep, &mut path);
        }
        (keep, path)
    }

    pub fn eval_one(&self, found: &mut Found, c: Attr, keep: &mut bool, path: &mut Option<String>) {
        let t = &self.lv.t;
        match attrs::cfg_holds(t, self.set, c) {
            Ok(v) => *keep &= v,
            Err(_) => found.cfg_errors += 1,
        }
        match attrs::path_value(t, self.set, c) {
            Ok(Some(p)) => *path = Some(String::from_utf8_lossy(p).into_owned()),
            Ok(None) => {}
            Err(_) => found.cfg_errors += 1,
        }
    }

    /// Walks the items that are children of the arena node `parent` (a `FILE` or an `ITEM_LIST`).
    pub fn items(&self, parent: usize, cur: &Cur, found: &mut Found) {
        let a = &self.lv.a;
        for c in a.children(parent) {
            match a.kind(c) {
                ast::MOD => self.arena_mod(c, cur, found),
                ast::MACRO_CALL if !a.is_dead(c) => self.arena_macro(c, cur, found),
                _ => {}
            }
        }
    }

    fn arena_mod(&self, node: usize, cur: &Cur, found: &mut Found) {
        let a = &self.lv.a;
        let Some(sym) = a.sym(node) else { return };
        let name = self.sym_text(sym);
        let decl = (node as u32, a.tok_lo[node]);
        if a.is_dead(node) {
            self.add_mod(found, cur, name, sym, decl, None, a.flags(node) & ast::F_INLINE != 0, true);
            return;
        }
        let ranges = a
            .children(node)
            .take_while(|&c| a.kind(c) == ast::ATTR)
            .map(|c| (a.tok_lo[c] as usize, a.tok_hi[c] as usize));
        let mut path = None;
        for (lo, hi) in ranges {
            if let Some(c) = attrs::content(&self.lv.t, lo, hi) {
                match attrs::path_value(&self.lv.t, self.set, c) {
                    Ok(Some(p)) => path = Some(String::from_utf8_lossy(p).into_owned()),
                    Ok(None) => {}
                    Err(_) => found.cfg_errors += 1,
                }
            }
        }
        let inline = a.flags(node) & ast::F_INLINE != 0;
        let idx = self.add_mod(found, cur, name.clone(), sym, decl, path.as_deref(), inline, false);
        if inline && let Some(list) = a.child_of_kind(node, ast::ITEM_LIST) {
            let inner = Cur {
                parent: Parent::Local(idx as u32),
                dir: cur.dir.inline(&name, path.as_deref()),
                path: found.mods[idx].path.clone(),
            };
            self.items(list, &inner, found);
        }
    }

    /// Module declarations of a macro known to expand to some (`graph::MACRO_MODULES`), at the call site `decl`.
    pub fn declared_mods(&self, name: &[u8], decl: (u32, u32), cur: &Cur, found: &mut Found) {
        for (c, m, mods) in MACRO_MODULES {
            if *c == self.crate_id && m.as_bytes() == name {
                for module in *mods {
                    self.add_mod(found, cur, module.to_string(), NONE, (NONE, decl.1), None, false, false);
                }
            }
        }
    }

    fn arena_macro(&self, node: usize, cur: &Cur, found: &mut Found) {
        let a = &self.lv.a;
        let Some(last) = a.children(node).filter(|&c| a.kind(c) == ast::PATH_SEG).last() else { return };
        let is = |k: K| a.payload[last] == self.lv.known.id(k) && self.lv.known.id(k) != NONE;
        let select = if is(K::CfgIf) {
            crate::macro_items::Form::CfgIf
        } else if is(K::CfgSelect) {
            crate::macro_items::Form::CfgSelect
        } else {
            let name = self.sym_text(a.payload[last]);
            self.declared_mods(name.as_bytes(), (node as u32, a.tok_lo[node]), cur, found);
            return;
        };
        let Some(delim) = a.child_of_kind(node, ast::DELIM) else { return };
        let (lo, hi) = (a.tok_lo[delim] as usize, a.tok_hi[delim] as usize);
        self.macro_branches(select, node as u32, lo + 1, hi - 1, cur, found);
    }
}

/// Convenience for callers: a `Branch` covering nothing.
pub fn no_branch(call_node: u32) -> Branch {
    Branch { call_node, lo: 0, hi: 0 }
}
