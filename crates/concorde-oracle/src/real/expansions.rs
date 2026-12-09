//! `expansions`: every macro invocation of the crate (rustc's `ExpnData`), with output token counts and,
//! for selected ones, the produced tokens. Built from the expanded AST, before HIR lowering.

use std::collections::HashMap;

use rustc_ast::visit::{self, AssocCtxt, Visitor};
use rustc_ast::{self as ast};
use rustc_ast_pretty::pprust;
use rustc_lexer::{FrontmatterAllowed, TokenKind};
use rustc_middle::ty::ResolverAstLowering;
use rustc_span::hygiene::{ExpnId, ExpnKind, LocalExpnId};

use super::ctx::Cx;
use super::defpath::def_path;
use super::out::Sink;
use super::spans::{kebab, macro_kind};
use super::trace::Traced;

/// Tokens of `text` as the canonical token list: whitespace and plain comments dropped, one token per
/// punctuation character (like `proc_macro`), everything else as written.
pub fn lex(text: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut pos = 0;
    for t in rustc_lexer::tokenize(text, FrontmatterAllowed::No) {
        let s = &text[pos..pos + t.len as usize];
        pos += t.len as usize;
        match t.kind {
            TokenKind::Whitespace
            | TokenKind::LineComment { doc_style: None }
            | TokenKind::BlockComment { doc_style: None, .. } => {}
            _ => out.push(s),
        }
    }
    out
}

/// Top-level items per defining expansion, as pretty-printed (so nested expansions are inlined).
struct Groups<'a, 'tcx> {
    cx: &'a Cx<'tcx>,
    resolver: &'a ResolverAstLowering<'tcx>,
    stack: Vec<ExpnId>,
    by_expn: HashMap<u32, Vec<String>>,
}

impl Groups<'_, '_> {
    fn enter(&mut self, id: ast::NodeId, text: impl FnOnce() -> String) -> bool {
        let Some(owner) = self.resolver.owners.get(&id) else { return false };
        let e = self.cx.tcx.expn_that_defined(owner.def_id.to_def_id());
        let parent = self.stack.last().copied().unwrap_or(ExpnId::root());
        if e != ExpnId::root()
            && e != parent
            && let Some(l) = e.as_local()
        {
            self.by_expn.entry(l.as_u32()).or_default().push(text());
        }
        self.stack.push(e);
        true
    }
}

impl<'ast> Visitor<'ast> for Groups<'_, '_> {
    fn visit_item(&mut self, item: &'ast ast::Item) {
        let pushed = self.enter(item.id, || pprust::item_to_string(item));
        visit::walk_item(self, item);
        if pushed {
            self.stack.pop();
        }
    }
    fn visit_assoc_item(&mut self, item: &'ast ast::AssocItem, ctxt: AssocCtxt) {
        let pushed = self.enter(item.id, || pprust::assoc_item_to_string(item));
        visit::walk_assoc_item(self, item, ctxt);
        if pushed {
            self.stack.pop();
        }
    }
    fn visit_foreign_item(&mut self, item: &'ast ast::ForeignItem) {
        let pushed = self.enter(item.id, || pprust::foreign_item_to_string(item));
        visit::walk_item(self, item);
        if pushed {
            self.stack.pop();
        }
    }
}

/// Which traced output belongs to which expansion (by local expansion index).
///
/// rustc keys each note by the *outermost* macro call site and appends in expansion order, which is a
/// depth-first walk of the invocation tree (children in creation order). We replay that walk and consume the
/// notes of each call site whenever the macro names agree; invocations of non-declarative macros have no note.
fn match_traces(traced: &[Traced], count: u32) -> HashMap<u32, String> {
    let mut notes: HashMap<rustc_span::Span, std::collections::VecDeque<&Traced>> = HashMap::new();
    for t in traced {
        notes.entry(t.span).or_default().push_back(t);
    }
    // Invocation tree: parent = the expansion whose output contained the call.
    let mut children: HashMap<u32, Vec<u32>> = HashMap::new();
    let mut bangs: HashMap<u32, (String, rustc_span::Span)> = HashMap::new();
    for i in 1..count {
        let d = LocalExpnId::from_u32(i).expn_data();
        let ExpnKind::Macro(kind, name) = &d.kind else { continue };
        let parent = d.call_site.ctxt().outer_expn().as_local().map_or(0, |l| l.as_u32());
        children.entry(parent).or_default().push(i);
        if *kind == rustc_span::hygiene::MacroKind::Bang {
            let last = name.as_str().rsplit("::").next().unwrap_or("").to_string();
            bangs.insert(i, (last, d.call_site.source_callsite()));
        }
    }
    let mut out = HashMap::new();
    let mut stack: Vec<u32> = children.get(&0).cloned().unwrap_or_default();
    stack.reverse();
    while let Some(i) = stack.pop() {
        if let Some((name, key)) = bangs.get(&i)
            && let Some(q) = notes.get_mut(key)
            && let Some(pos) = q.iter().position(|t| t.name == *name)
        {
            let t = q.remove(pos).unwrap();
            if let Some(o) = &t.output {
                out.insert(i, o.clone());
            }
        }
        if let Some(c) = children.get(&i) {
            stack.extend(c.iter().rev());
        }
    }
    out
}

fn selected(cx: &Cx<'_>, name: &str, call: &str) -> bool {
    let last = name.rsplit("::").next().unwrap_or(name);
    cx.opts
        .expand
        .iter()
        .any(|s| s == "all" || s == name || s == last || s.strip_prefix("span:").is_some_and(|sp| sp == call))
}

pub fn dump<'tcx>(cx: &Cx<'tcx>, resolver: &ResolverAstLowering<'tcx>, krate: &ast::Crate, traced: &[Traced]) -> Sink {
    let tcx = cx.tcx;
    let mut groups = Groups { cx, resolver, stack: Vec::new(), by_expn: HashMap::new() };
    groups.visit_crate(krate);
    let by_expn = groups.by_expn;

    // Every expansion made so far (compiler-made desugarings come later and are not listed). `fresh_empty`
    // only tells us the next free index.
    let count = LocalExpnId::fresh_empty().as_u32();
    let outputs = match_traces(traced, count);
    let with_output = traced.iter().filter(|t| t.output.is_some()).count();
    if outputs.len() != with_output {
        eprintln!(
            "concorde-oracle: warning: {} of {} traced macro_rules outputs could not be matched to an expansion",
            with_output - outputs.len().min(with_output),
            with_output
        );
    }
    let mut s = Sink::default();
    for i in 1..count {
        let id = LocalExpnId::from_u32(i);
        let d = id.expn_data();
        let (kind, name) = match &d.kind {
            ExpnKind::Macro(k, n) => (macro_kind(*k).to_string(), n.to_string()),
            ExpnKind::AstPass(p) => (format!("ast_pass:{}", kebab(&format!("{p:?}"))), String::new()),
            ExpnKind::Root | ExpnKind::Desugaring(_) => continue,
        };
        let label = format!("e{i}");
        let call = cx.span(d.call_site);
        let def = d.macro_def_id.map(|m| def_path(tcx, m)).unwrap_or_default();
        let invoker = cx.expn_label(d.call_site.ctxt().outer_expn());
        let mut depth = 0;
        let mut cur = d.call_site.ctxt().outer_expn();
        while cur != ExpnId::root() {
            depth += 1;
            cur = cur.expn_data().call_site.ctxt().outer_expn();
        }
        // Output: exact for traced macro_rules / macro, else the defined items (fully expanded form).
        let traced_out = outputs.get(&i).cloned();
        let (src, text) = match (traced_out, by_expn.get(&i)) {
            (Some(t), _) => ("trace", Some(t)),
            (None, Some(items)) => ("ast", Some(items.join("\n"))),
            (None, None) => ("", None),
        };
        let toks = text.as_deref().map(lex);
        let n = toks.as_ref().map(|t| t.len().to_string()).unwrap_or_default();
        s.rec(
            "exp",
            &label,
            &[
                ("kind", &kind),
                ("macro", &name),
                ("def", &def),
                ("call", &call),
                ("invoker", &invoker),
                ("depth", &depth.to_string()),
                ("edition", &d.edition.to_string()),
                ("out_tokens", &n),
                ("out_src", src),
            ],
        );
        if let Some(t) = toks
            && selected(cx, &name, &cx.span(d.call_site))
        {
            s.rec("tokens", &label, &[("src", src), ("n", &n), ("text", &t.join(" "))]);
        }
    }
    s
}
