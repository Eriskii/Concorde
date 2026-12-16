//! The test harness of `rustc --test` (`rustc_builtin_macros::test` and `test_harness`) for the crate under test:
//! every `#[test]` and `#[bench]` fn of a module gets a `test::TestDescAndFn` const, `#[test_case]` items are taken
//! as they are, and a `#[rustc_main]` fn hands them all, sorted by their path (libtest's `TestListOrder::Sorted`
//! relies on it), to `test::test_main_static` or to the crate's `#![test_runner]`. The crate's own `#[rustc_main]`
//! attributes are removed once its bodies are expanded too (`clean_entry_points`, rustc's `EntryPointCleaner`); its
//! `main` stays an ordinary fn.
//!
//! rustc writes each const beside its fn and names it from the generated `main` through hygiene. Here everything the
//! harness makes is one expansion of the crate's root `FILE` node, emitted after the root's items by the splice: the
//! consts (`__concorde_test_N`) call their fn by its path from the crate root, and `$crate` tokens, whose contexts are
//! those of marker macros of the `test` and `core` crates, name libtest and core (so neither the extern prelude nor
//! the crate's own names matter, in any edition, `#![no_std]` included). Tests inside bodies are not collected, as in
//! rustc (whose harness does not look into fns); the bodies are not parsed yet when this runs, after the item rounds.

use super::*;
use crate::arena::k;
use crate::hygiene::TRANSP_SEMI;
use crate::parse::FragParser;
use concorde_lex::sym;

/// Marker identifiers of the generated text, made `$crate` of libtest and of core after lexing.
const TEST_CRATE: &str = "__concorde_test_crate";
const CORE_CRATE: &str = "__concorde_core_crate";

/// How a collected item is run.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Kind {
    Test,
    Bench,
    /// `#[test_case]` (custom test frameworks): the item itself goes to the runner.
    Case,
}

struct Case {
    item: u32,
    kind: Kind,
    /// `a::b::f`, the name libtest shows (rustc's `rustc_test_marker`), and `crate::a::b::f`.
    name: String,
    path: String,
}

/// The crate under test and how its tests run.
#[derive(Clone, Copy, Debug)]
pub struct HarnessCfg {
    /// Expander crate id of the crate under test.
    pub krate: u16,
    /// `-C panic=abort` with `-Z panic-abort-tests`: libtest's `test_main_static_abort` (each test in a child process).
    pub abort: bool,
}

impl Expander {
    /// Adds the test harness to crate `h.krate` (after the item rounds, before the bodies; see the module comment).
    pub fn expand_test_harness(&mut self, syn: &mut dyn FragParser, h: HarnessCfg) -> Result<(), String> {
        let krate = h.krate;
        let root = self.crates.get(krate as usize).ok_or("test harness: no crate under test")?.root;
        let dep = |ex: &Expander, name: &str| ex.crates[krate as usize].deps.iter().find(|d| d.0 == name).map(|d| d.1);
        let test_crate = dep(self, "test").ok_or("test harness: libtest is not loaded")?;
        let core_crate = dep(self, "core").unwrap_or(0);
        let mut cases = self.test_items(krate);
        cases.sort_by(|a, b| a.name.cmp(&b.name));
        let text = self.harness_text(krate, &cases, h.abort);
        let (test_ctx, core_ctx) = (self.crate_ctx(test_crate, root), self.crate_ctx(core_crate, root));
        let (lo, hi) = self.add_synth_batch(&[text.as_str()], &[test_ctx])?[0];
        let (t_sym, c_sym) =
            (self.syms.find(&self.src, TEST_CRATE.as_bytes()), self.syms.find(&self.src, CORE_CRATE.as_bytes()));
        for i in lo..hi {
            if self.toks.kind[i] != kind::IDENT {
                continue;
            }
            let s = Some(self.toks.aux[i]);
            if s == t_sym || s == c_sym {
                self.toks.aux[i] = DOLLAR_CRATE;
                self.toks.ctx[i] = if s == t_sym { test_ctx } else { core_ctx };
            }
        }
        let parsed = syn.parse_items(&self.toks, lo, hi, &[lo as u32])?;
        for e in &parsed.errors {
            let token = e.token + lo as u32;
            self.syntax_errors.push(SyntaxError { token, call: NONE, message: format!("test harness: {}", e.message) });
        }
        let base = self.append_parsed(parsed.arena.seg(), lo as u32, root);
        let out_root = if self.arena.len() > base { base as u32 } else { NONE };
        let idx = self.expansions.len() as u32;
        self.expansions.push(Exp {
            node: root,
            macro_id: NONE,
            lo: lo as u32,
            hi: hi as u32,
            root: out_root,
            arm: 0,
            ctx_base: test_ctx,
            args: (0, 0),
        });
        self.exp_of.insert(root, idx);
        self.kill_scan(vec![(base, self.arena.len())]);
        Ok(())
    }

    /// rustc's `EntryPointCleaner` for crate `krate`, after its bodies are expanded: every live `#[rustc_main]` of the
    /// crate but the harness's (in the expansion of the crate root) is removed, at any depth, so the harness's `main`
    /// is the entry point.
    pub fn clean_entry_points(&mut self, krate: u16) {
        let root = self.crates[krate as usize].root;
        let (lo, hi) = self
            .exp_of
            .get(&root)
            .map_or((0, 0), |&e| (self.expansions[e as usize].lo, self.expansions[e as usize].hi));
        let a = &self.arena;
        let mut kill = vec![];
        for i in 0..a.len() {
            if a.kind(i) == k::ATTR && a.payload[i] == sym::S_RUSTC_MAIN && self.dead[i] == 0 {
                let (item, tok) = (a.parent[i], a.tok_lo[i]);
                let harness = (lo..hi).contains(&tok);
                if !harness && item != NONE && a.kind(item as usize) == k::FN && self.crate_of(item) == krate {
                    kill.push(i);
                }
            }
        }
        for i in kill {
            self.dead[i] = 1;
        }
    }

    /// A context whose `$crate` is crate `c`: an expansion of a marker macro of that crate (no definition, never
    /// called), as derives use core's `Clone` for theirs.
    pub(crate) fn crate_ctx(&mut self, c: u16, call_node: u32) -> u32 {
        let id = self.macros.len() as u32;
        let mut p = crate::program::Program::default();
        p.meta.push(0);
        p.macros.push([0, 0, crate::program::MK_BUILTIN, 0]);
        let mid = self.prog.append(&p);
        debug_assert_eq!(mid, id);
        self.macros.push(MacroInfo {
            name: sym::S_TEST,
            crate_id: c,
            def_node: NONE,
            exported: false,
            builtin: 0,
            opaque: false,
            attr: NONE,
            derive: NONE,
        });
        let call_tok = self.arena.tok_lo[call_node as usize];
        self.hyg.begin(id, TRANSP_SEMI, &[0], call_tok, 0).1
    }

    /// The test items of crate `krate` (`#[test]`, `#[bench]`, `#[test_case]` on the items of its modules, live, also
    /// through prelude paths like `#[core::prelude::v1::test]` or a `cfg_attr` that holds) in document order.
    fn test_items(&mut self, krate: u16) -> Vec<Case> {
        let find = |ex: &mut Expander, s: &str| ex.syms.find(&ex.src, s.as_bytes()).unwrap_or(NONE);
        let (bench, test_case) = (find(self, "bench"), find(self, "test_case"));
        let (core_s, std_s) = (find(self, "core"), find(self, "std"));
        let a = &self.arena;
        let mut cases = vec![];
        let mut last = NONE;
        for i in 0..a.len() {
            let p = a.payload[i];
            if a.kind(i) != k::ATTR || self.dead[i] != 0 || a.flags(i) & 1 != 0 {
                continue;
            }
            if !(p == sym::S_TEST
                || p == self.names.cfg_attr
                || p == b':' as u32
                || (p != NONE && (p == bench || p == test_case || p == core_s || p == std_s)))
            {
                continue;
            }
            let item = a.parent[i];
            if item == NONE || item == last || self.dead[item as usize] != 0 {
                continue;
            }
            last = item;
            let ik = a.kind(item as usize);
            if !matches!(ik, k::FN | k::CONST | k::STATIC)
                || self.exp_of.get(&item).is_some_and(|&e| self.expansions[e as usize].macro_id != NONE)
                || self.crate_of(item) != krate
            {
                continue;
            }
            // Bare (`#[test]`) or prelude-qualified (`#[::core::prelude::v1::test]`), not `#[test::x]`.
            let eff = self.effective_attrs(item as usize);
            let has = |s: u32| eff.iter().any(|&(lo, hi)| self.prelude_attr_sym(lo, hi) == Some(s));
            let kind = if ik == k::FN && has(sym::S_TEST) {
                Kind::Test
            } else if ik == k::FN && bench != NONE && has(bench) {
                Kind::Bench
            } else if test_case != NONE && has(test_case) {
                Kind::Case
            } else {
                continue;
            };
            let Some(mods) = self.module_of(item) else { continue };
            let ed = self.crates[krate as usize].edition;
            let names = mods.iter().copied().chain([a.payload[item as usize]]);
            let name = names.clone().map(|m| self.ident_text(m, ed)).collect::<Vec<_>>().join("::");
            // The harness text is lexed as the latest edition: a 2015 `fn try` is `r#try` there.
            let path = names.map(|m| self.ident_text(m, 2024)).collect::<Vec<_>>().join("::");
            cases.push(Case { item, kind, path: format!("crate::{path}"), name });
        }
        cases
    }

    /// The outer attributes of `item` as `(name, first token, end token)` (from the name to before the `]`), with
    /// `cfg_attr` applied (`effective_attrs`): rustc expands it before the `test` attribute runs; the splice applies it
    /// later for everything else.
    pub(crate) fn item_attrs(&self, item: usize) -> Vec<(u32, usize, usize)> {
        let t = &self.toks;
        let named = |&(lo, hi): &(usize, usize)| (lo < hi && t.kind[lo] == kind::IDENT).then(|| (t.aux[lo], lo, hi));
        self.effective_attrs(item).iter().filter_map(named).collect()
    }

    /// The module names from the crate root to `item`'s module, if `item` is an item of a module (not of a body, an
    /// impl, a trait or an extern block) and nothing on the way is configured out.
    pub(crate) fn module_of(&self, item: u32) -> Option<Vec<u32>> {
        let a = &self.arena;
        let mut mods = vec![];
        let mut prev = item;
        let mut n = a.parent[item as usize];
        // Bounded by the arena size (parent links form a forest).
        for _ in 0..a.len() {
            if n == NONE {
                mods.reverse();
                return Some(mods);
            }
            if self.dead[n as usize] != 0 {
                return None;
            }
            // An expansion host (macro call, replaced attribute-macro item, or derive item) is transparent.
            if self.exp_of.get(&n).is_some_and(|&e| self.expansions[e as usize].root == prev) {
                prev = n;
                n = a.parent[n as usize];
                continue;
            }
            match a.kind(n as usize) {
                k::MOD => mods.push(a.payload[n as usize]),
                k::FILE | k::ITEM_LIST | k::MACRO_CALL => {}
                _ => return None,
            }
            prev = n;
            n = a.parent[n as usize];
        }
        None
    }

    /// A name as a path segment in edition `ed`: raw (`r#match`) when it is a keyword there, as rustc prints it
    /// (`Ident`'s `is_raw_guess`).
    pub(crate) fn ident_text(&self, s: u32, ed: u16) -> String {
        let t = self.sym_text(s);
        let kw = matches!(
            t.as_str(),
            "as" | "break"
                | "const"
                | "continue"
                | "else"
                | "enum"
                | "extern"
                | "false"
                | "fn"
                | "for"
                | "if"
                | "impl"
                | "in"
                | "let"
                | "loop"
                | "match"
                | "mod"
                | "move"
                | "mut"
                | "pub"
                | "ref"
                | "return"
                | "static"
                | "struct"
                | "trait"
                | "true"
                | "type"
                | "unsafe"
                | "use"
                | "where"
                | "while"
                | "abstract"
                | "become"
                | "box"
                | "do"
                | "final"
                | "macro"
                | "override"
                | "priv"
                | "typeof"
                | "unsized"
                | "virtual"
                | "yield"
        ) || (ed >= 2018 && matches!(t.as_str(), "async" | "await" | "dyn" | "try"))
            || (ed >= 2024 && t == "gen");
        if kw { format!("r#{t}") } else { t }
    }

    /// The text of the harness: a const per test or bench and the entry fn.
    fn harness_text(&mut self, krate: u16, cases: &[Case], abort: bool) -> String {
        let root = self.crates[krate as usize].root;
        let t = TEST_CRATE;
        let mut out = String::new();
        let mut entries = vec![];
        let test_type = self.test_type();
        for (i, c) in cases.iter().enumerate() {
            if c.kind == Kind::Case {
                entries.push(format!("&{}", c.path));
                continue;
            }
            let item = c.item as usize;
            let (file, l0, c0, l1, c1) = self.fn_location(item);
            let attrs = self.item_attrs(item);
            let named = |ex: &mut Expander, s: &str| {
                let s = ex.syms.find(&ex.src, s.as_bytes())?;
                attrs.iter().find(|a| a.0 == s).map(|&(_, lo, hi)| (lo, hi))
            };
            let ignore = named(self, "ignore");
            let ignore_message = match ignore.and_then(|(lo, hi)| self.attr_value(lo, hi)) {
                Some(lit) => format!("{CORE_CRATE}::option::Option::Some({lit})"),
                None => format!("{CORE_CRATE}::option::Option::None"),
            };
            let should_panic = match named(self, "should_panic") {
                None => format!("{t}::ShouldPanic::No"),
                Some((lo, hi)) => match self.attr_value(lo, hi).or_else(|| self.attr_expected(lo, hi)) {
                    Some(lit) => format!("{t}::ShouldPanic::YesWithMessage({lit})"),
                    None => format!("{t}::ShouldPanic::Yes"),
                },
            };
            let testfn = match c.kind {
                Kind::Bench => format!("{t}::StaticBenchFn(|b| {t}::assert_test_result({}(b)))", c.path),
                _ => format!("{t}::StaticTestFn(|| {t}::assert_test_result({}()))", c.path),
            };
            out.push_str(&format!(
                "pub const __concorde_test_{i}: {t}::TestDescAndFn = {t}::TestDescAndFn {{ desc: {t}::TestDesc {{ \
                 name: {t}::StaticTestName({:?}), ignore: {}, ignore_message: {ignore_message}, source_file: {file:?}, \
                 start_line: {l0}usize, start_col: {c0}usize, end_line: {l1}usize, end_col: {c1}usize, \
                 compile_fail: false, no_run: false, should_panic: {should_panic}, \
                 test_type: {t}::TestType::{test_type} }}, testfn: {testfn} }};\n",
                c.name,
                ignore.is_some(),
            ));
            entries.push(format!("&crate::__concorde_test_{i}"));
        }
        let runner = match self.crate_attr(root, krate, "test_runner").and_then(|(lo, hi)| self.attr_path(lo, hi)) {
            Some(p) => p,
            None if abort => format!("{t}::test_main_static_abort"),
            None => format!("{t}::test_main_static"),
        };
        let main = self
            .crate_attr(root, krate, "reexport_test_harness_main")
            .and_then(|(lo, hi)| self.attr_str_unquoted(lo, hi))
            .unwrap_or_else(|| "__concorde_test_main".into());
        out.push_str(&format!("#[rustc_main] pub fn {main}() {{ {runner}(&[{}]); }}\n", entries.join(", ")));
        out
    }

    /// rustc's `test_type`: a crate whose root file is in a `src` directory holds unit tests, one in `tests`
    /// integration tests (the root as named on the command line).
    fn test_type(&self) -> &'static str {
        let given = self.user_root.as_ref().map(|(_, g)| std::path::PathBuf::from(g));
        let dir = given.as_ref().and_then(|g| g.parent().map(|p| p.to_path_buf()));
        match dir {
            Some(d) if d.ends_with("src") => "UnitTest",
            Some(d) if d.ends_with("tests") => "IntegrationTest",
            _ => "Unknown",
        }
    }

    /// The file (as `file!` names it) and the 1-based start and end line and column (in characters) of fn `item`'s
    /// name, as rustc's `get_location_info`.
    fn fn_location(&self, item: usize) -> (String, usize, usize, usize, usize) {
        let none = ("no-location".to_string(), 0, 0, 0, 0);
        let a = &self.arena;
        let mut t = a.tok_lo[item] as usize;
        for c in a.children(item).filter(|&c| a.kind(c) == k::ATTR) {
            t = t.max(a.tok_hi[c] as usize);
        }
        let hi = a.tok_hi[item] as usize;
        while t < hi && !(self.toks.kind[t] == kind::IDENT && self.toks.aux[t] == sym::KW_FN) {
            t += 1;
        }
        let name = t + 1;
        if name >= hi {
            return none;
        }
        let Some(f) = self.file_of_tok(name) else { return none };
        let start = self.files[f].start as usize;
        let (lo, end) = (self.toks.lo[name] as usize, self.toks.hi[name] as usize);
        let before = &self.src.base[start..lo];
        let line = 1 + super::files::newlines(before);
        // Characters, not bytes (UTF-8 continuation bytes are not counted).
        let chars = |s: &[u8]| s.iter().filter(|&&b| b & 0xC0 != 0x80).count();
        let col = 1 + chars(&before[before.iter().rposition(|&b| b == b'\n').map_or(0, |p| p + 1)..]);
        let len = chars(&self.src.base[lo..end]);
        (self.display_path(&self.files[f].path), line, col, line, col + len)
    }

    /// The content range `(lo, hi)` of the first live inner attribute of the crate root named `name` (also through
    /// `#![cfg_attr(..., ...)]`).
    fn crate_attr(&mut self, root: u32, krate: u16, name: &str) -> Option<(usize, usize)> {
        let s = self.syms.find(&self.src, name.as_bytes())?;
        let a = &self.arena;
        let cx = crate::cfg::CfgCx { t: &self.toks, src: &self.src, syms: &self.syms };
        let mut eff = vec![];
        for c in a.children(root as usize) {
            if a.kind(c) != k::ATTR || self.dead[c] != 0 {
                continue;
            }
            let p = a.payload[c];
            if p == s {
                return Some(self.attr_content(c));
            }
            if p == self.names.cfg_attr {
                let (lo, hi) = self.attr_content(c);
                eff.clear();
                self.push_attr(&cx, krate as usize, lo, hi, &mut eff);
                if let Some(&(x, y)) = eff.iter().find(|&&(x, y)| x < y && self.toks.kind[x] == kind::IDENT && self.toks.aux[x] == s) {
                    return Some((x, y));
                }
            }
        }
        None
    }

    /// The string literal token index of attribute `lo..hi` = `name = "value"` (unwrapping `F_INVIS` parens).
    fn attr_value_tok(&self, lo: usize, hi: usize) -> Option<usize> {
        let t = &self.toks;
        if lo + 2 >= hi || t.kind[lo + 1] != kind::PUNCT || t.aux[lo + 1] != b'=' as u32 {
            return None;
        }
        let (vlo, vhi) = self.strip_invis_parens(lo + 2, hi);
        (vhi == vlo + 1 && is_str(t.kind[vlo])).then_some(vlo)
    }

    /// The string literal of attribute `lo..hi` = `name = "value"`, as written.
    fn attr_value(&self, lo: usize, hi: usize) -> Option<String> {
        self.attr_value_tok(lo, hi).map(|v| self.tok_text(v))
    }

    /// The unquoted string value of attribute `lo..hi` = `name = "value"` (handles both `"..."` and `r#"..."#`).
    fn attr_str_unquoted(&self, lo: usize, hi: usize) -> Option<String> {
        let v = self.attr_value_tok(lo, hi)?;
        let raw = self.src.text(self.toks.lo[v], self.toks.hi[v]);
        crate::builtins::unquote(raw, self.toks.kind[v])
    }

    /// The string literal of attribute `lo..hi` = `should_panic(expected = "value"[,])`, as written.
    fn attr_expected(&self, lo: usize, hi: usize) -> Option<String> {
        let t = &self.toks;
        if hi < lo + 6
            || t.kind[lo + 1] != kind::OPEN_PAREN
            || t.kind[hi - 1] != kind::CLOSE_PAREN
            || t.kind[lo + 2] != kind::IDENT
            || self.sym_text(t.aux[lo + 2]) != "expected"
            || t.kind[lo + 3] != kind::PUNCT
            || t.aux[lo + 3] != b'=' as u32
        {
            return None;
        }
        let mut end = hi - 1;
        if end > lo + 4 && t.kind[end - 1] == kind::PUNCT && t.aux[end - 1] == b',' as u32 {
            end -= 1;
        }
        let (vlo, vhi) = self.strip_invis_parens(lo + 4, end);
        (vhi == vlo + 1 && is_str(t.kind[vlo])).then(|| self.tok_text(vlo))
    }

    /// The path of `name(path)` over content tokens `clo..chi`, as text.
    fn attr_path(&self, clo: usize, chi: usize) -> Option<String> {
        if chi < clo + 3 || self.toks.kind[clo + 1] != kind::OPEN_PAREN || self.toks.kind[chi - 1] != kind::CLOSE_PAREN
        {
            return None;
        }
        let mut s = String::new();
        let word = |k: u8| k == kind::IDENT || kind::is_lit(k);
        for i in clo + 2..chi - 1 {
            if i > clo + 2 && word(self.toks.kind[i]) && word(self.toks.kind[i - 1]) {
                s.push(' ');
            }
            s.push_str(&self.tok_text(i));
        }
        Some(s)
    }

    /// Token `i` as written (`$crate` as such).
    fn tok_text(&self, i: usize) -> String {
        if self.toks.kind[i] == kind::IDENT && self.toks.aux[i] == DOLLAR_CRATE {
            return "$crate".into();
        }
        String::from_utf8_lossy(self.src.text(self.toks.lo[i], self.toks.hi[i])).into_owned()
    }
}

fn is_str(k: u8) -> bool {
    k == kind::LIT_STR || k == kind::LIT_RAW_STR
}
