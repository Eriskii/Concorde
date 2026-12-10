//! Field texts of the `sigs` records: visibilities, generic parameters, `repr`, associated item fields.

use super::Dump;
use concorde_resolve::consts::{NONE, PUBLIC, dk};
use concorde_syntax::ast;

impl Dump<'_> {
    /// Whether item `n` has semantic attribute `attr::*` (the GPU table `abits`).
    pub(super) fn has_attr(&self, n: u32, bit: u32) -> bool {
        self.l.abits.as_slice()[n as usize] & (1 << bit) != 0
    }

    pub(super) fn first_child_of(&self, n: u32, kind: u16) -> Option<u32> {
        self.children(n).into_iter().find(|&c| self.kind(c) == kind)
    }

    /// The first type child of an item part.
    pub(super) fn type_child(&self, n: u32) -> Option<u32> {
        self.children(n).into_iter().find(|&c| (ast::TY_PATH..=ast::TY_TYPEOF).contains(&self.kind(c)))
    }

    pub fn vis_text(&self, d: u32) -> String {
        let def = self.defs[d as usize];
        // Associated items of traits and trait impls have the visibility of the trait.
        if matches!(def.kind, dk::ASSOC_FN | dk::ASSOC_TY | dk::ASSOC_CONST) && def.parent != NONE {
            let owner = self.defs[def.parent as usize];
            if owner.kind == dk::TRAIT {
                return self.vis_text_of(owner.id);
            }
            if owner.kind == dk::IMPL
                && self.flags(owner.node) & ast::F_TRAIT != 0
                && let Some(t) = self.impl_trait_def(owner.node)
            {
                return self.vis_text_of(t);
            }
        }
        self.vis_text_of(d)
    }

    pub(super) fn impl_trait_def(&self, impl_node: u32) -> Option<u32> {
        let tp = self.children(impl_node).into_iter().find(|&c| self.kind(c) == ast::TY_PATH)?;
        let (_, res, _) = self.r.paths().into_iter().find(|p| p.0 == tp)?;
        (concorde_resolve::consts::res::class(res) == concorde_resolve::consts::res::DEF)
            .then(|| concorde_resolve::consts::res::payload(res))
    }

    pub(super) fn vis_text_of(&self, d: u32) -> String {
        let def = self.defs[d as usize];
        if def.vis == PUBLIC {
            return "pub".into();
        }
        let root = self.r.croot.as_slice()[def.krate as usize];
        if def.vis == root {
            return "pub(crate)".into();
        }
        if def.vis == def.module {
            return "priv".into();
        }
        format!("pub(in {})", self.path(self.r.cont_def(def.vis)))
    }

    pub(super) fn type_text(&self, n: Option<u32>) -> String {
        match n.and_then(|n| self.out_of(n)) {
            // A pattern type is lowered as its base (`pattern.rs`); the oracle prints it as `{pattern BASE}`.
            Some(o) if n.is_some_and(|n| super::pattern::base_node(self, n).is_some()) => {
                format!("{{pattern {}}}", self.printer().ty(o))
            }
            Some(o) => self.printer().ty(o),
            None => "{missing}".into(),
        }
    }

    /// `T, const N: usize, U = Default` of an owner node (lifetimes are erased; `Self` first for traits).
    pub(super) fn params_text(&self, owner: u32) -> String {
        let mut v: Vec<String> = Vec::new();
        if self.kind(owner) == ast::TRAIT {
            v.push("Self".into());
        }
        if let Some(g) = self.first_child_of(owner, ast::GENERICS) {
            for p in self.children(g) {
                let name = self.sym(self.payload(p));
                match self.kind(p) {
                    ast::TYPE_PARAM => {
                        let mut s = name;
                        if self.flags(p) & ast::F_HAS_DEFAULT != 0 {
                            let dn = self
                                .children(p)
                                .into_iter()
                                .filter(|&c| (ast::TY_PATH..=ast::TY_TYPEOF).contains(&self.kind(c)))
                                .last();
                            s.push_str(&format!(" = {}", self.type_text(dn)));
                        }
                        v.push(s);
                    }
                    ast::CONST_PARAM => {
                        let mut s = format!("const {name}: {}", self.type_text(self.type_child(p)));
                        if self.flags(p) & ast::F_HAS_DEFAULT != 0 {
                            s.push_str(" = {default}");
                        }
                        v.push(s);
                    }
                    _ => {}
                }
            }
        }
        v.join(", ")
    }

    pub(super) fn repr_text(&self, n: u32) -> String {
        let p = &self.c.parsed;
        let mut out: Vec<String> = Vec::new();
        let (mut c, mut tr, mut packed, mut align, mut simd, mut int) = (false, false, None, None, false, None);
        for a in self.children(n) {
            if self.kind(a) != ast::ATTR || self.sym(self.payload(a)) != "repr" {
                continue;
            }
            let (t0, t1) = (p.ast.tok_lo.as_slice()[a as usize] as usize, p.ast.tok_hi.as_slice()[a as usize] as usize);
            let toks: Vec<String> = (t0..t1).map(|t| p.tok_text(t)).collect();
            let mut i = 0;
            while i < toks.len() {
                match toks[i].as_str() {
                    "C" => c = true,
                    "transparent" => tr = true,
                    "simd" => simd = true,
                    "packed" => {
                        packed = Some(if toks.get(i + 1).map(|s| s == "(").unwrap_or(false) {
                            toks[i + 2].clone()
                        } else {
                            "1".into()
                        })
                    }
                    "align" => align = toks.get(i + 2).cloned(),
                    t if matches!(
                        t,
                        "u8" | "u16"
                            | "u32"
                            | "u64"
                            | "u128"
                            | "usize"
                            | "i8"
                            | "i16"
                            | "i32"
                            | "i64"
                            | "i128"
                            | "isize"
                    ) =>
                    {
                        int = Some(t.to_string())
                    }
                    _ => {}
                }
                i += 1;
            }
        }
        if c {
            out.push("C".into());
        }
        if tr {
            out.push("transparent".into());
        }
        if let Some(p) = packed {
            out.push(format!("packed({p})"));
        }
        if let Some(a) = align {
            out.push(format!("align({a})"));
        }
        if simd {
            out.push("simd".into());
        }
        if let Some(i) = int {
            out.push(i);
        }
        out.join(",")
    }

    /// `container`, `trait_item`, `has_self`, `default` of an associated item.
    pub(super) fn assoc_fields(&self, d: u32, is_fn: bool) -> Vec<(&'static str, String)> {
        let def = self.defs[d as usize];
        let n = def.node;
        let owner = self.defs[def.parent as usize];
        let (container, trait_item) = match owner.kind {
            dk::TRAIT => ("trait", String::new()),
            _ if self.flags(owner.node) & ast::F_TRAIT != 0 => ("trait-impl", self.trait_item_of(d, owner.node)),
            _ => ("inherent-impl", String::new()),
        };
        let mut v = vec![("container", container.to_string()), ("trait_item", trait_item)];
        if is_fn {
            let has_self = self
                .first_child_of(n, ast::PARAMS)
                .map(|p| self.children(p).iter().any(|&c| self.kind(c) == ast::SELF_PARAM))
                .unwrap_or(false);
            v.push(("has_self", has_self.to_string()));
        }
        let has_value = match self.kind(n) {
            ast::FN => self.flags(n) & ast::F_HAS_BODY != 0,
            ast::CONST => self.flags(n) & ast::F_HAS_INIT != 0,
            ast::TYPE_ALIAS => self.flags(n) & ast::F_HAS_TYPE != 0,
            _ => true,
        };
        let default = if container == "inherent-impl" || self.flags(n) & ast::F_FINAL != 0 {
            ""
        } else if container == "trait" {
            if has_value { "default" } else { "default-novalue" }
        } else if self.flags(n) & ast::F_DEFAULT != 0 {
            "default"
        } else {
            ""
        };
        v.push(("default", default.to_string()));
        v
    }

    /// Path of the trait item an impl item implements (found by name in the trait).
    pub(super) fn trait_item_of(&self, d: u32, impl_node: u32) -> String {
        let Some(tp) = self.children(impl_node).into_iter().find(|&c| self.kind(c) == ast::TY_PATH) else {
            return String::new();
        };
        let Some((_, res, _)) = self.r.paths().into_iter().find(|p| p.0 == tp) else { return String::new() };
        if concorde_resolve::consts::res::class(res) != concorde_resolve::consts::res::DEF {
            return String::new();
        }
        let tdef = concorde_resolve::consts::res::payload(res);
        let cidx = self.defs[tdef as usize].cidx;
        if cidx == NONE {
            return String::new();
        }
        let def = self.defs[d as usize];
        let ns = if def.kind == dk::ASSOC_TY { 0 } else { 1 };
        match self.r.explicit(cidx, ns, def.name) {
            Some(r) if concorde_resolve::consts::res::class(r) == concorde_resolve::consts::res::DEF => {
                self.path(concorde_resolve::consts::res::payload(r))
            }
            _ => String::new(),
        }
    }

    /// Discriminant values of an enum's variants: the written literal, or the previous one plus one; `?` when an
    /// expression needs const evaluation.
    pub(super) fn discriminants(&self, e: u32) -> Vec<String> {
        let p = &self.c.parsed;
        let mut next: Option<i128> = Some(0);
        let mut v = Vec::new();
        for var in self.children(e).into_iter().filter(|&c| self.kind(c) == ast::VARIANT) {
            if let Some(dn) = self.first_child_of(var, ast::DISCR) {
                let (t0, t1) =
                    (p.ast.tok_lo.as_slice()[dn as usize] as usize, p.ast.tok_hi.as_slice()[dn as usize] as usize);
                let toks: Vec<String> = (t0..t1).map(|t| p.tok_text(t)).collect();
                next = parse_int(&toks);
            }
            v.push(next.map(|x| x.to_string()).unwrap_or_else(|| "{unsupported:const-expr}".into()));
            next = next.map(|x| x + 1);
        }
        v
    }
}

/// Integer literal (or `-literal`) of a discriminant expression, if it is one.
fn parse_int(toks: &[String]) -> Option<i128> {
    let (neg, t) = match toks {
        [t] => (false, t),
        [m, t] if m == "-" => (true, t),
        _ => return None,
    };
    let t = t.replace('_', "");
    let (radix, body) = match t.get(..2) {
        Some("0x") => (16, &t[2..]),
        Some("0b") => (2, &t[2..]),
        Some("0o") => (8, &t[2..]),
        _ => (10, &t[..]),
    };
    let d: String = body.chars().take_while(|c| c.is_digit(radix)).collect();
    i128::from_str_radix(&d, radix).ok().map(|v| if neg { -v } else { v })
}
