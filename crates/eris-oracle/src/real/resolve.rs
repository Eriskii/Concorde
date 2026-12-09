//! `resolve`: the resolution of every path in the expanded AST (items and bodies), plus the module name tables
//! with their import chains. Runs on the AST before HIR lowering consumes it.

use std::collections::HashMap;

use rustc_ast::visit::{self, AssocCtxt, Visitor};
use rustc_ast::{self as ast, NodeId, UseTree, UseTreeKind};
use rustc_ast_pretty::pprust;
use rustc_hir::def::Res;
use rustc_hir::def_id::{DefId, LocalDefId};
use rustc_middle::metadata::{ModChild, Reexport};
use rustc_middle::ty::ResolverAstLowering;
use rustc_span::{Span, Symbol};

use super::ctx::Cx;
use super::defpath::{def_path, kind_str};
use super::items::local_defs;
use super::out::Sink;

/// One path (or binding) found by the walk; resolved after the walk, once all bindings are known.
struct Pending {
    id: NodeId,
    span: Span,
    ctx: &'static str,
    text: String,
    first: Option<Symbol>,
    owner: Option<LocalDefId>,
}

struct Walk<'a> {
    resolver: &'a ResolverAstLowering<'a>,
    pending: Vec<Pending>,
    bindings: HashMap<NodeId, Span>,
    owners: Vec<LocalDefId>,
    /// `(res per namespace, text, span, ctx)` for imports.
    imports: Vec<(NodeId, Span, String, &'static str, Option<LocalDefId>)>,
}

impl Walk<'_> {
    fn add(&mut self, id: NodeId, span: Span, ctx: &'static str, path: &ast::Path) {
        let first = path.segments.first().map(|s| s.ident.name);
        self.pending.push(Pending {
            id,
            span,
            ctx,
            text: pprust::path_to_string(path),
            first,
            owner: self.owners.last().copied(),
        });
    }

    fn with_owner(&mut self, id: NodeId, f: impl FnOnce(&mut Self)) {
        let d = self.resolver.owners.get(&id).map(|o| o.def_id);
        if let Some(d) = d {
            self.owners.push(d);
        }
        f(self);
        if d.is_some() {
            self.owners.pop();
        }
    }

    fn use_tree(&mut self, tree: &UseTree, id: NodeId, prefix: &str) {
        let mut full = prefix.to_string();
        let seg = pprust::path_to_string(&tree.prefix);
        if !seg.is_empty() {
            if !full.is_empty() {
                full.push_str("::");
            }
            full.push_str(&seg);
        }
        let owner = self.owners.last().copied();
        match &tree.kind {
            UseTreeKind::Simple(rename) => {
                let mut text = full;
                if text.ends_with("::self") {
                    text.truncate(text.len() - 6);
                }
                if let Some(r) = rename {
                    text.push_str(&format!(" as {r}"));
                }
                self.imports.push((id, tree.prefix.span, text, "use", owner));
            }
            UseTreeKind::Glob(_) => self.imports.push((id, tree.prefix.span, format!("{full}::*"), "use_glob", owner)),
            UseTreeKind::Nested { items, .. } => {
                for (t, nid) in items {
                    self.use_tree(t, *nid, &full);
                }
            }
        }
    }
}

impl<'ast> Visitor<'ast> for Walk<'ast> {
    fn visit_item(&mut self, item: &'ast ast::Item) {
        self.with_owner(item.id, |this| {
            if let ast::ItemKind::Use(tree) = &item.kind {
                this.use_tree(tree, item.id, "");
                this.visit_vis(&item.vis);
            } else if !matches!(item.kind, ast::ItemKind::MacroDef(..)) {
                visit::walk_item(this, item);
            }
        });
    }

    fn visit_assoc_item(&mut self, item: &'ast ast::AssocItem, ctxt: AssocCtxt) {
        self.with_owner(item.id, |this| visit::walk_assoc_item(this, item, ctxt));
    }

    fn visit_foreign_item(&mut self, item: &'ast ast::ForeignItem) {
        self.with_owner(item.id, |this| visit::walk_item(this, item));
    }

    fn visit_expr(&mut self, e: &'ast ast::Expr) {
        match &e.kind {
            ast::ExprKind::Path(_, p) => self.add(e.id, p.span, "expr", p),
            ast::ExprKind::Struct(se) => self.add(e.id, se.path.span, "struct_expr", &se.path),
            _ => {}
        }
        visit::walk_expr(self, e);
    }

    fn visit_pat(&mut self, p: &'ast ast::Pat) {
        match &p.kind {
            ast::PatKind::Ident(_, ident, _) => {
                self.bindings.insert(p.id, ident.span);
                let first = Some(ident.name);
                self.pending.push(Pending {
                    id: p.id,
                    span: ident.span,
                    ctx: "binding",
                    text: ident.name.to_string(),
                    first,
                    owner: self.owners.last().copied(),
                });
            }
            ast::PatKind::Path(_, path) => self.add(p.id, path.span, "pat", path),
            ast::PatKind::TupleStruct(_, path, _) => self.add(p.id, path.span, "pat", path),
            ast::PatKind::Struct(_, path, ..) => self.add(p.id, path.span, "pat", path),
            _ => {}
        }
        visit::walk_pat(self, p);
    }

    fn visit_ty(&mut self, t: &'ast ast::Ty) {
        if let ast::TyKind::Path(_, p) = &t.kind {
            self.add(t.id, p.span, "ty", p);
        }
        visit::walk_ty(self, t);
    }

    fn visit_trait_ref(&mut self, tr: &'ast ast::TraitRef) {
        self.add(tr.ref_id, tr.path.span, "trait_ref", &tr.path);
        visit::walk_trait_ref(self, tr);
    }

    fn visit_vis(&mut self, v: &'ast ast::Visibility) {
        if let ast::VisibilityKind::Restricted { path, id, .. } = &v.kind {
            self.add(*id, path.span, "vis", path);
        }
        visit::walk_vis(self, v);
    }

    fn visit_precise_capturing_arg(&mut self, a: &'ast ast::PreciseCapturingArg) {
        if let ast::PreciseCapturingArg::Arg(p, id) = a {
            self.add(*id, p.span, "capture", p);
        }
        visit::walk_precise_capturing_arg(self, a);
    }

    fn visit_inline_asm_sym(&mut self, s: &'ast ast::InlineAsmSym) {
        self.add(s.id, s.path.span, "asm_sym", &s.path);
        visit::walk_inline_asm_sym(self, s);
    }
}

impl<'tcx> Cx<'tcx> {
    pub fn res_str(&self, res: Res<NodeId>, bindings: &HashMap<NodeId, Span>) -> String {
        let tcx = self.tcx;
        match res {
            Res::Def(k, id) => format!("def:{}:{}", kind_str(k), def_path(tcx, id)),
            Res::PrimTy(p) => format!("prim:{}", p.name_str()),
            Res::SelfTyParam { trait_ } => format!("self_ty:{}", def_path(tcx, trait_)),
            Res::SelfTyAlias { alias_to, .. } => format!("self_ty_alias:{}", def_path(tcx, alias_to)),
            Res::SelfCtor(id) => format!("self_ctor:{}", def_path(tcx, id)),
            Res::Local(n) => match bindings.get(&n) {
                Some(sp) => format!("local:{}", self.span(*sp)),
                None => "local:?".into(),
            },
            Res::ToolMod => "tool_mod".into(),
            Res::OpenMod(s) => format!("open_mod:{s}"),
            Res::NonMacroAttr(_) => "non_macro_attr".into(),
            Res::Err => "err".into(),
        }
    }

    fn enclosing_module_of(&self, id: LocalDefId) -> DefId {
        self.enclosing_mod(id.to_def_id())
    }

    /// `single:<use path> > glob:<use path>` for a reexport chain.
    pub fn chain_str(&self, chain: &[Reexport]) -> String {
        let tcx = self.tcx;
        chain
            .iter()
            .map(|r| match r {
                Reexport::Single(d) => format!("single:{}", def_path(tcx, *d)),
                Reexport::Glob(d) => format!("glob:{}", def_path(tcx, *d)),
                Reexport::ExternCrate(d) => format!("extern_crate:{}", def_path(tcx, *d)),
                Reexport::MacroUse => "macro_use".into(),
                Reexport::MacroExport => "macro_export".into(),
            })
            .collect::<Vec<_>>()
            .join(" > ")
    }
}

/// A resolved path, rendered while the AST and resolver are still borrowed (HIR lowering consumes both).
pub struct PathFact {
    span: String,
    ctx: &'static str,
    text: String,
    res: String,
    unresolved: usize,
    owner: Option<LocalDefId>,
    first: Option<Symbol>,
}

/// The AST-dependent half of the dump. Must be built before anything queries HIR.
#[derive(Default)]
pub struct ResolveFacts {
    paths: Vec<PathFact>,
}

pub fn collect(cx: &Cx<'_>, resolver: &ResolverAstLowering<'_>, krate: &ast::Crate) -> ResolveFacts {
    let mut w =
        Walk { resolver, pending: Vec::new(), bindings: HashMap::new(), owners: Vec::new(), imports: Vec::new() };
    w.visit_crate(krate);
    let mut facts = ResolveFacts::default();
    for p in &w.pending {
        let (res, unresolved) = match resolver.partial_res_map.get(&p.id) {
            Some(pr) => (cx.res_str(pr.base_res(), &w.bindings), pr.unresolved_segments()),
            None => ("none".to_string(), 0),
        };
        facts.paths.push(PathFact {
            span: cx.span(p.span),
            ctx: p.ctx,
            text: p.text.clone(),
            res,
            unresolved,
            owner: p.owner,
            first: if p.ctx == "binding" { None } else { p.first },
        });
    }
    for (id, span, text, ctx, owner) in &w.imports {
        let mut parts = Vec::new();
        if let Some(r) = resolver.owners.get(id).map(|o| &o.import_res) {
            for (ns, res) in [("type", r.type_ns), ("value", r.value_ns), ("macro", r.macro_ns)] {
                if let Some(res) = res {
                    parts.push(format!("{ns}={}", cx.res_str(res, &w.bindings)));
                }
            }
        }
        if parts.is_empty() {
            // Globs have no per-namespace result; the module they import from is recorded as a path resolution.
            if let Some(pr) = resolver.partial_res_map.get(id) {
                parts.push(format!("module={}", cx.res_str(pr.base_res(), &w.bindings)));
            }
        }
        facts.paths.push(PathFact {
            span: cx.span(*span),
            ctx,
            text: text.clone(),
            res: parts.join(";"),
            unresolved: 0,
            owner: *owner,
            first: None,
        });
    }
    facts
}

/// The module's children by name, for the `via=` lookup of a path's first segment.
type Children<'a> = HashMap<(DefId, Symbol), Vec<&'a ModChild>>;

/// Local modules and their children, in def-id order.
fn module_children<'a>(cx: &Cx<'a>) -> Vec<(DefId, &'a [ModChild])> {
    let tcx = cx.tcx;
    local_defs(cx)
        .into_iter()
        .filter(|d| matches!(tcx.def_kind(*d), rustc_hir::def::DefKind::Mod))
        .filter_map(|d| tcx.resolutions(()).module_children.get(&d).map(|c| (d.to_def_id(), c.as_slice())))
        .collect()
}

pub fn dump(cx: &Cx<'_>, facts: &ResolveFacts) -> Sink {
    let tcx = cx.tcx;
    let mut s = Sink::default();
    let mods = module_children(cx);
    let mut kids: Children<'_> = HashMap::new();
    for (m, ks) in &mods {
        for k in *ks {
            kids.entry((*m, k.ident.name)).or_default().push(k);
        }
    }
    let root = def_path(tcx, rustc_span::def_id::CRATE_DEF_ID.to_def_id());
    for p in &facts.paths {
        let owner = p.owner.map(|o| def_path(tcx, o.to_def_id())).unwrap_or_else(|| root.clone());
        if !cx.keep(&owner) {
            continue;
        }
        let via = match (p.owner, p.first) {
            (Some(o), Some(f)) => match kids.get(&(cx.enclosing_module_of(o), f)) {
                Some(v) => {
                    let mut alts: Vec<String> = v
                        .iter()
                        .map(|k| {
                            if k.reexport_chain.is_empty() {
                                "item".to_string()
                            } else {
                                cx.chain_str(&k.reexport_chain)
                            }
                        })
                        .collect();
                    alts.sort();
                    alts.dedup();
                    alts.join(" | ")
                }
                None => String::new(),
            },
            _ => String::new(),
        };
        s.rec(
            "path",
            &p.span,
            &[
                ("ctx", p.ctx),
                ("text", &p.text),
                ("res", &p.res),
                ("unresolved", &p.unresolved.to_string()),
                ("via", &via),
                ("owner", &owner),
            ],
        );
    }

    // Name tables: what each local module defines or imports, with the import chain that brought it there.
    for (module, children) in &mods {
        let mpath = def_path(tcx, *module);
        if !cx.keep(&mpath) {
            continue;
        }
        for k in *children {
            let ns = match k.res.ns() {
                Some(rustc_hir::def::Namespace::TypeNS) => "type",
                Some(rustc_hir::def::Namespace::ValueNS) => "value",
                Some(rustc_hir::def::Namespace::MacroNS) => "macro",
                None => "-",
            };
            let vis = match k.vis {
                rustc_middle::ty::Visibility::Public => "pub".to_string(),
                rustc_middle::ty::Visibility::Restricted(m) => {
                    let m = m.to_def_id();
                    if m.is_crate_root() { "pub(crate)".into() } else { format!("pub(in {})", def_path(tcx, m)) }
                }
            };
            let res = match k.res {
                Res::Def(kd, id) => format!("def:{}:{}", kind_str(kd), def_path(tcx, id)),
                Res::PrimTy(p) => format!("prim:{}", p.name_str()),
                _ => "other".to_string(),
            };
            s.rec(
                "name",
                &format!("{mpath}::{}", k.ident.name),
                &[("ns", ns), ("res", &res), ("vis", &vis), ("chain", &cx.chain_str(&k.reexport_chain))],
            );
        }
    }
    s
}
