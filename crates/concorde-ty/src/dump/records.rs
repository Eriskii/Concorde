//! The records of the `sigs` dump built from our tables.

use super::Dump;
use crate::consts::CONST_TAG;
use concorde_resolve::consts::{NONE, dk};
use concorde_syntax::ast;

/// One record: `tag TAB key TAB name=value ...`; an empty value is written `-`.
#[derive(Clone, Debug)]
pub struct Rec {
    pub tag: &'static str,
    pub key: String,
    pub fields: Vec<(&'static str, String)>,
    /// The def (ours) the record describes.
    pub def: u32,
}

impl Rec {
    pub fn line(&self) -> String {
        let mut s = format!("{}\t{}", self.tag, self.key);
        for (k, v) in &self.fields {
            let v = if v.is_empty() { "-" } else { v.as_str() };
            s.push_str(&format!("\t{k}={}", v.replace('\\', "\\\\").replace('\t', "\\t").replace('\n', "\\n")));
        }
        s
    }
}

impl Dump<'_> {
    pub(super) fn rec(&self, tag: &'static str, d: u32, fields: Vec<(&'static str, String)>) -> Rec {
        Rec { tag, key: self.path(d), fields, def: d }
    }

    pub fn records(&self) -> Vec<Rec> {
        let mut out = Vec::new();
        for d in &self.defs {
            let n = d.node;
            if n == NONE {
                continue;
            }
            let id = d.id;
            match d.kind {
                dk::STRUCT | dk::UNION | dk::ENUM => {
                    let kind = ["struct", "union", "enum"][(d.kind - dk::STRUCT) as usize];
                    let variants = if d.kind == dk::ENUM {
                        self.children(n).iter().filter(|&&c| self.kind(c) == ast::VARIANT).count()
                    } else {
                        1
                    };
                    out.push(self.rec(
                        "adt",
                        id,
                        vec![
                            ("kind", kind.into()),
                            ("vis", self.vis_text(id)),
                            ("params", self.params_text(n)),
                            ("repr", self.repr_text(n)),
                            ("variants", variants.to_string()),
                        ],
                    ));
                    if d.kind == dk::ENUM {
                        let discrs = self.discriminants(n);
                        let vars: Vec<u32> =
                            self.children(n).into_iter().filter(|&c| self.kind(c) == ast::VARIANT).collect();
                        for (i, &v) in vars.iter().enumerate() {
                            let Some(vd) = self.def_of(v) else { continue };
                            let fl = self.flags(v);
                            let ctor = if fl & ast::F_TUPLE != 0 {
                                "fn"
                            } else if fl & ast::F_NAMED != 0 {
                                ""
                            } else {
                                "const"
                            };
                            let nf = self.first_child_of(v, ast::FIELDS).map(|f| self.children(f).len()).unwrap_or(0);
                            out.push(self.rec(
                                "variant",
                                vd,
                                vec![
                                    ("index", i.to_string()),
                                    ("discr", discrs[i].clone()),
                                    ("ctor", ctor.into()),
                                    ("fields", nf.to_string()),
                                ],
                            ));
                        }
                    }
                }
                dk::FIELD => out.push(self.rec(
                    "field",
                    id,
                    vec![("ty", self.type_text(self.type_child(n))), ("vis", self.vis_text(id))],
                )),
                dk::FN | dk::ASSOC_FN => {
                    let sig = match self.first_child_of(n, ast::PARAMS).and_then(|p| self.out_of(p)) {
                        Some(o) => self.printer().ty(o),
                        None => "{missing}".into(),
                    };
                    let mut q = Vec::new();
                    let owner_const = d.parent != NONE && {
                        let o = self.defs[d.parent as usize];
                        matches!(o.kind, dk::TRAIT | dk::IMPL) && self.flags(o.node) & ast::F_CONST != 0
                    };
                    if self.flags(n) & ast::F_CONST != 0
                        || self.has_attr(n, crate::consts::attr::COMPTIME)
                        || (owner_const && !self.has_attr(n, crate::consts::attr::NON_CONST_TRAIT_METHOD))
                    {
                        q.push("const");
                    }
                    if self.flags(n) & ast::F_ASYNC != 0 {
                        q.push("async");
                    }
                    let mut f = vec![
                        ("sig", sig),
                        ("params", self.params_text(n)),
                        ("quals", q.join(",")),
                        ("vis", self.vis_text(id)),
                    ];
                    if d.kind == dk::ASSOC_FN {
                        f.extend(self.assoc_fields(id, true));
                    }
                    out.push(self.rec(if d.kind == dk::FN { "fn" } else { "assoc_fn" }, id, f));
                }
                dk::IMPL => {
                    let fl = self.flags(n);
                    let is_trait = fl & ast::F_TRAIT != 0;
                    let tys: Vec<u32> = self
                        .children(n)
                        .into_iter()
                        .filter(|&c| (ast::TY_PATH..=ast::TY_TYPEOF).contains(&self.kind(c)))
                        .collect();
                    let self_node = tys.get(if is_trait { 1 } else { 0 }).copied();
                    let (tr, pol) = if is_trait {
                        (
                            self.trait_ref_text(tys.first().copied()),
                            if fl & ast::F_NEG != 0 || self.has_attr(n, crate::consts::attr::RESERVATION_IMPL) {
                                "neg"
                            } else {
                                "pos"
                            },
                        )
                    } else {
                        (String::new(), "")
                    };
                    let mut q = Vec::new();
                    if fl & ast::F_UNSAFE != 0 {
                        q.push("unsafe");
                    }
                    if fl & ast::F_CONST != 0 && is_trait {
                        q.push("const");
                    }
                    out.push(self.rec(
                        "impl",
                        id,
                        vec![
                            ("self", self.type_text(self_node)),
                            ("trait", tr),
                            ("polarity", pol.into()),
                            ("quals", q.join(",")),
                            ("params", self.params_text(n)),
                        ],
                    ));
                }
                dk::TRAIT | dk::TRAIT_ALIAS => {
                    let fl = self.flags(n);
                    let mut q = Vec::new();
                    if fl & ast::F_AUTO != 0 {
                        q.push("auto");
                    }
                    if fl & ast::F_UNSAFE != 0 {
                        q.push("unsafe");
                    }
                    out.push(self.rec(
                        "trait",
                        id,
                        vec![
                            ("kind", if fl & ast::F_ALIAS != 0 { "trait_alias" } else { "trait" }.into()),
                            ("vis", self.vis_text(id)),
                            ("params", self.params_text(n)),
                            ("quals", q.join(",")),
                        ],
                    ));
                }
                dk::TY_ALIAS | dk::FOREIGN_TY => {
                    let ty = if d.kind == dk::TY_ALIAS { self.type_text(self.type_child(n)) } else { String::new() };
                    out.push(self.rec(
                        "alias",
                        id,
                        vec![
                            ("kind", if d.kind == dk::TY_ALIAS { "ty_alias" } else { "foreign_ty" }.into()),
                            ("vis", self.vis_text(id)),
                            ("params", self.params_text(n)),
                            ("ty", ty),
                        ],
                    ));
                }
                dk::ASSOC_TY => {
                    let ty = match self.type_child(n) {
                        Some(t) => self.type_text(Some(t)),
                        None => String::new(),
                    };
                    let mut f = vec![("ty", ty), ("params", self.params_text(n)), ("vis", self.vis_text(id))];
                    f.extend(self.assoc_fields(id, false));
                    out.push(self.rec("assoc_ty", id, f));
                }
                dk::CONST if self.sym(d.name) == "_" => {}
                dk::CONST | dk::STATIC | dk::ASSOC_CONST => {
                    let tag = match d.kind {
                        dk::CONST => "const",
                        dk::ASSOC_CONST => "assoc_const",
                        _ if self.flags(n) & ast::F_MUT != 0 => "static_mut",
                        _ => "static",
                    };
                    let no_value = d.kind == dk::ASSOC_CONST
                        && self.defs[d.parent as usize].kind == dk::TRAIT
                        && self.flags(n) & ast::F_HAS_INIT == 0;
                    let ty = if no_value { String::new() } else { self.type_text(self.type_child(n)) };
                    let mut f = vec![("ty", ty), ("vis", self.vis_text(id))];
                    if d.kind == dk::ASSOC_CONST {
                        f.push(("params", self.params_text(n)));
                        f.extend(self.assoc_fields(id, false));
                    }
                    out.push(self.rec(tag, id, f));
                }
                _ => {}
            }
        }
        out
    }

    /// `Self: Trait<Args>` of a trait ref list (`[Self, args..]`), `{error}` for an error list.
    fn clause_text(&self, list: u32, trait_def: u32, neg: bool) -> String {
        let p = self.printer();
        if list == 0 || list == NONE {
            return format!("{{error}}: {}", self.path(trait_def));
        }
        let elems = self.l.interner.view().list(list);
        let mut s = String::new();
        p.arg(elems[0], &mut s);
        s.push_str(": ");
        if neg {
            s.push('!');
        }
        s.push_str(&self.path(trait_def));
        if elems.len() > 1 {
            s.push('<');
            for (i, &e) in elems[1..].iter().enumerate() {
                if i > 0 {
                    s.push_str(", ");
                }
                p.arg(e, &mut s);
            }
            s.push('>');
        }
        s
    }

    /// The `pred`, `super` and `bound` records from the predicate rows.
    pub fn pred_records(&self) -> Vec<Rec> {
        use crate::consts::pk;
        let n = self.l.crows.as_slice()[0] as usize;
        let (r0, r1) = (self.l.prow0.as_slice(), self.l.prow1.as_slice());
        let p = self.printer();
        let mut out = Vec::new();
        for i in 0..n {
            let (row, src) = (r0[i], r1[i]);
            let (kind, tags, flags) = (row[1] & 0xFF, (row[1] >> 8) & 0xFF, row[1] >> 16);
            let Some(owner) = self.def_of(row[0]) else { continue };
            let _ = src;
            let text = match kind {
                pk::TRAIT => self.clause_text(row[2], row[3], flags & 1 != 0),
                pk::HOST => format!("{{host-effect {}}}", self.clause_text(row[2], row[3], false)),
                pk::PROJ => {
                    let mut t = p.ty(row[2]);
                    t.push_str(" == ");
                    p.arg(row[3], &mut t);
                    t
                }
                pk::CONST => {
                    let mut t = String::new();
                    p.arg(row[2], &mut t);
                    t.push_str(": ");
                    p.arg(row[3], &mut t);
                    t
                }
                _ => continue,
            };
            for (bit, tag) in [(pk::TAG_PRED, "pred"), (pk::TAG_SUPER, "super"), (pk::TAG_BOUND, "bound")] {
                if tags & bit != 0 {
                    out.push(Rec { tag, key: self.path(owner), fields: vec![("p", text.clone())], def: owner });
                }
            }
        }
        out
    }

    /// `Trait<Args>` (without the self type) of an impl's trait path node.
    fn trait_ref_text(&self, node: Option<u32>) -> String {
        let Some(n) = node else { return String::new() };
        let Some(w) = self.w_of(n) else { return String::new() };
        let o = self.l.out.as_slice()[w];
        let Some((_, res, _)) = self.r.paths().into_iter().find(|p| p.0 == n) else { return String::new() };
        if o == 0 || o == NONE || o & CONST_TAG != 0 {
            return "{missing}".into();
        }
        let args = self.l.interner.view().list(o);
        let tdef = concorde_resolve::consts::res::payload(res);
        let mut s = self.path(tdef);
        if args.len() > 1 {
            s.push('<');
            let p = self.printer();
            for (i, &a) in args[1..].iter().enumerate() {
                if i > 0 {
                    s.push_str(", ");
                }
                p.arg(a, &mut s);
            }
            s.push('>');
        }
        s
    }
}
