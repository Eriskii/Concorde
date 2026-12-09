//! Expressions and statements of `Syn` (full-body mode), mirroring `ours_expr.rs`.
//!
//! `else if` chains are flattened (`(if c1 t1 c2 t2 .. else)`), attributes on the leftmost operand of a statement
//! move to the statement, and `x.0.1` is two nested tuple fields, as in our AST.

use super::lexer::leaf_count;
use super::sx::*;
use super::synp::{Syn, id};
use syn::*;

fn l_(v: Vec<S>) -> S {
    l(v)
}

fn lt(l: &Lifetime) -> S {
    a(format!("'{}", id(&l.ident)))
}

fn attrs_of(e: &Expr) -> &[Attribute] {
    match e {
        Expr::Array(x) => &x.attrs,
        Expr::Assign(x) => &x.attrs,
        Expr::Async(x) => &x.attrs,
        Expr::Await(x) => &x.attrs,
        Expr::Binary(x) => &x.attrs,
        Expr::Block(x) => &x.attrs,
        Expr::Break(x) => &x.attrs,
        Expr::Call(x) => &x.attrs,
        Expr::Cast(x) => &x.attrs,
        Expr::Closure(x) => &x.attrs,
        Expr::Const(x) => &x.attrs,
        Expr::Continue(x) => &x.attrs,
        Expr::Field(x) => &x.attrs,
        Expr::ForLoop(x) => &x.attrs,
        Expr::Group(x) => &x.attrs,
        Expr::If(x) => &x.attrs,
        Expr::Index(x) => &x.attrs,
        Expr::Infer(x) => &x.attrs,
        Expr::Let(x) => &x.attrs,
        Expr::Lit(x) => &x.attrs,
        Expr::Loop(x) => &x.attrs,
        Expr::Macro(x) => &x.attrs,
        Expr::Match(x) => &x.attrs,
        Expr::MethodCall(x) => &x.attrs,
        Expr::Paren(x) => &x.attrs,
        Expr::Path(x) => &x.attrs,
        Expr::Range(x) => &x.attrs,
        Expr::RawAddr(x) => &x.attrs,
        Expr::Reference(x) => &x.attrs,
        Expr::Repeat(x) => &x.attrs,
        Expr::Return(x) => &x.attrs,
        Expr::Struct(x) => &x.attrs,
        Expr::Try(x) => &x.attrs,
        Expr::TryBlock(x) => &x.attrs,
        Expr::Tuple(x) => &x.attrs,
        Expr::Unary(x) => &x.attrs,
        Expr::Unsafe(x) => &x.attrs,
        Expr::While(x) => &x.attrs,
        Expr::Yield(x) => &x.attrs,
        _ => &[],
    }
}

/// The operand syn hands a statement's attributes to.
fn leftmost(e: &Expr) -> &Expr {
    match e {
        Expr::Assign(x) => leftmost(&x.left),
        Expr::Binary(x) => leftmost(&x.left),
        Expr::Cast(x) => leftmost(&x.expr),
        _ => e,
    }
}

fn binop(op: &BinOp) -> (&'static str, bool) {
    match op {
        BinOp::Add(_) => ("+", false),
        BinOp::Sub(_) => ("-", false),
        BinOp::Mul(_) => ("*", false),
        BinOp::Div(_) => ("/", false),
        BinOp::Rem(_) => ("%", false),
        BinOp::And(_) => ("&&", false),
        BinOp::Or(_) => ("||", false),
        BinOp::BitXor(_) => ("^", false),
        BinOp::BitAnd(_) => ("&", false),
        BinOp::BitOr(_) => ("|", false),
        BinOp::Shl(_) => ("<<", false),
        BinOp::Shr(_) => (">>", false),
        BinOp::Eq(_) => ("==", false),
        BinOp::Lt(_) => ("<", false),
        BinOp::Le(_) => ("<=", false),
        BinOp::Ne(_) => ("!=", false),
        BinOp::Ge(_) => (">=", false),
        BinOp::Gt(_) => (">", false),
        BinOp::AddAssign(_) => ("+", true),
        BinOp::SubAssign(_) => ("-", true),
        BinOp::MulAssign(_) => ("*", true),
        BinOp::DivAssign(_) => ("/", true),
        BinOp::RemAssign(_) => ("%", true),
        BinOp::BitXorAssign(_) => ("^", true),
        BinOp::BitAndAssign(_) => ("&", true),
        BinOp::BitOrAssign(_) => ("|", true),
        BinOp::ShlAssign(_) => ("<<", true),
        BinOp::ShrAssign(_) => (">>", true),
        _ => ("?", false),
    }
}

impl Syn<'_> {
    /// A constant expression position (initializer, array length, discriminant, const argument).
    pub fn cexpr(&self, e: &Expr) -> S {
        if self.full { self.expr(e) } else { self.opaque(e) }
    }

    pub fn expr_path(&self, qself: &Option<QSelf>, path: &Path) -> S {
        match qself {
            None => self.path(path),
            // For `<T>::x` syn gives the path a leading colon; ours has none.
            Some(q) => node(
                "qpath",
                vec![
                    self.ty(&q.ty),
                    a(q.position.to_string()),
                    self.path_with(path, path.leading_colon.is_some() && q.position != 0),
                ],
            ),
        }
    }

    fn attr_names(&self, attrs: &[Attribute]) -> S {
        let v: Vec<S> = attrs
            .iter()
            .filter(|at| !self.is_doc_attr(at))
            .map(|at| {
                let name = at.path().segments.first().map_or("?".into(), |s| id(&s.ident));
                node(if matches!(at.style, AttrStyle::Inner(_)) { "attr!" } else { "attr" }, vec![a(name)])
            })
            .collect();
        node("attrs", v)
    }

    pub fn expr(&self, e: &Expr) -> S {
        let outer = |at: &&Attribute| !self.is_doc_attr(at) && matches!(at.style, AttrStyle::Outer);
        let attrs: Vec<&Attribute> =
            if std::ptr::eq(e, self.skip_attrs.get()) { vec![] } else { attrs_of(e).iter().filter(outer).collect() };
        let inner = self.expr_inner(e);
        if attrs.is_empty() {
            return inner;
        }
        let owned: Vec<Attribute> = attrs.into_iter().cloned().collect();
        node("attrd", vec![self.attr_names(&owned), inner])
    }

    fn label(&self, l: &Option<Label>) -> S {
        l.as_ref().map_or(a("-"), |l| lt(&l.name))
    }

    /// `(block label quals attrs stmts..)`
    pub fn block_s(&self, label: S, quals: Vec<S>, attrs: &[Attribute], b: &Block) -> S {
        let inner: Vec<Attribute> =
            attrs.iter().filter(|at| matches!(at.style, AttrStyle::Inner(_))).cloned().collect();
        let mut v = vec![label, l_(quals), self.attr_names(&inner)];
        v.extend(b.stmts.iter().map(|s| self.stmt(s)));
        node("block", v)
    }

    pub fn plain_block(&self, b: &Block) -> S {
        self.block_s(a("-"), vec![], &[], b)
    }

    fn expr_inner(&self, e: &Expr) -> S {
        match e {
            Expr::Array(x) => node("array", x.elems.iter().map(|e| self.expr(e)).collect()),
            Expr::Assign(x) => node("assign", vec![self.expr(&x.left), self.expr(&x.right)]),
            Expr::Async(x) => {
                let mut q = vec![a("async")];
                if x.capture.is_some() {
                    q.push(a("move"));
                }
                self.block_s(a("-"), q, &[], &x.block)
            }
            Expr::Await(x) => node("await", vec![self.expr(&x.base)]),
            Expr::Binary(x) => {
                let (op, assign) = binop(&x.op);
                node(if assign { "assign-op" } else { "binary" }, vec![a(op), self.expr(&x.left), self.expr(&x.right)])
            }
            Expr::Block(x) => self.block_s(self.label(&x.label), vec![], &x.attrs, &x.block),
            Expr::Break(x) => node(
                "break",
                vec![x.label.as_ref().map_or(a("-"), lt), x.expr.as_ref().map_or(a("-"), |e| self.expr(e))],
            ),
            Expr::Call(x) => {
                let mut v = vec![self.expr(&x.func)];
                v.extend(x.args.iter().map(|e| self.expr(e)));
                node("call", v)
            }
            Expr::Cast(x) => node("cast", vec![self.expr(&x.expr), self.ty(&x.ty)]),
            Expr::Closure(x) => {
                let mut q = Vec::new();
                if x.constness.is_some() {
                    q.push(a("const"));
                }
                if x.movability.is_some() {
                    q.push(a("static"));
                }
                if x.asyncness.is_some() {
                    q.push(a("async"));
                }
                if x.capture.is_some() {
                    q.push(a("move"));
                }
                let params = x.inputs.iter().map(|p| match p {
                    Pat::Type(pt) => node("param", vec![self.pat(&pt.pat), self.ty(&pt.ty)]),
                    p => node("param", vec![self.pat(p), a("-")]),
                });
                let ret = match &x.output {
                    ReturnType::Default => a("-"),
                    ReturnType::Type(_, t) => self.ty(t),
                };
                node("closure", vec![self.binder(&x.lifetimes), l_(q), l_(params.collect()), ret, self.expr(&x.body)])
            }
            Expr::Const(x) => self.block_s(a("-"), vec![a("const")], &x.attrs, &x.block),
            Expr::Continue(x) => node("continue", vec![x.label.as_ref().map_or(a("-"), lt)]),
            Expr::Field(x) => match &x.member {
                Member::Named(i) => node("field", vec![self.expr(&x.base), a(id(i))]),
                Member::Unnamed(i) => node("tfield", vec![self.expr(&x.base), a(i.index.to_string())]),
            },
            Expr::ForLoop(x) => {
                node("for", vec![self.label(&x.label), self.pat(&x.pat), self.expr(&x.expr), self.plain_block(&x.body)])
            }
            Expr::Group(x) => self.expr(&x.expr),
            Expr::If(x) => {
                let mut v = Vec::new();
                let mut cur = x;
                let els;
                loop {
                    v.push(self.expr(&cur.cond));
                    v.push(self.plain_block(&cur.then_branch));
                    match &cur.else_branch {
                        Some((_, e)) => match &**e {
                            Expr::If(next) => cur = next,
                            Expr::Block(b) => {
                                els = self.plain_block(&b.block);
                                break;
                            }
                            other => {
                                els = self.expr(other);
                                break;
                            }
                        },
                        None => {
                            els = a("-");
                            break;
                        }
                    }
                }
                v.push(els);
                node("if", v)
            }
            Expr::Index(x) => node("index", vec![self.expr(&x.expr), self.expr(&x.index)]),
            Expr::Infer(_) => node("infer", vec![]),
            Expr::Let(x) => node("let-expr", vec![self.pat(&x.pat), self.expr(&x.expr)]),
            Expr::Lit(x) => {
                let t = self.lit_text(&x.lit);
                match t.strip_prefix('-') {
                    // syn folds the sign of `-1` in const arguments into the literal; ours keeps a unary minus.
                    Some(rest) => node("unary", vec![a("-"), node("lit", vec![a(rest.trim_start())])]),
                    None => node("lit", vec![a(t)]),
                }
            }
            Expr::Loop(x) => node("loop", vec![self.label(&x.label), self.plain_block(&x.body)]),
            Expr::Macro(x) => {
                let (path, n) = self.macro_call(&x.mac);
                node("macro", vec![path, n])
            }
            Expr::Match(x) => {
                let mut v = vec![self.expr(&x.expr)];
                for arm in &x.arms {
                    v.push(node(
                        "arm",
                        vec![
                            self.attr_names(&arm.attrs),
                            self.pat(&arm.pat),
                            arm.guard.as_ref().map_or(a("-"), |(_, g)| self.expr(g)),
                            self.expr(&arm.body),
                        ],
                    ));
                }
                node("match", v)
            }
            Expr::MethodCall(x) => {
                let mut v = vec![
                    self.expr(&x.receiver),
                    a(id(&x.method)),
                    x.turbofish.as_ref().map_or(a("-"), |t| self.args_s(t)),
                ];
                v.extend(x.args.iter().map(|e| self.expr(e)));
                node("method", v)
            }
            Expr::Paren(x) => node("paren", vec![self.expr(&x.expr)]),
            Expr::Path(x) => self.expr_path(&x.qself, &x.path),
            Expr::Range(x) => node(
                "range",
                vec![
                    x.start.as_ref().map_or(a("-"), |e| self.expr(e)),
                    x.end.as_ref().map_or(a("-"), |e| self.expr(e)),
                    a(if matches!(x.limits, RangeLimits::Closed(_)) { "..=" } else { ".." }),
                ],
            ),
            Expr::RawAddr(x) => node(
                "raw-ref",
                vec![
                    a(if matches!(x.mutability, PointerMutability::Mut(_)) { "mut" } else { "const" }),
                    self.expr(&x.expr),
                ],
            ),
            Expr::Reference(x) => {
                node("ref", vec![a(if x.mutability.is_some() { "mut" } else { "-" }), self.expr(&x.expr)])
            }
            Expr::Repeat(x) => node("repeat", vec![self.expr(&x.expr), self.expr(&x.len)]),
            Expr::Return(x) => node("return", vec![x.expr.as_ref().map_or(a("-"), |e| self.expr(e))]),
            Expr::Struct(x) => {
                let fields = x.fields.iter().map(|f| {
                    let name = match &f.member {
                        Member::Named(i) => id(i),
                        Member::Unnamed(i) => i.index.to_string(),
                    };
                    node("fi", vec![self.attr_names(&f.attrs), a(name), self.expr(&f.expr)])
                });
                let rest = if x.dot2_token.is_some() {
                    x.rest.as_ref().map_or(a(".."), |e| node("base", vec![self.expr(e)]))
                } else {
                    a("-")
                };
                node("struct", vec![self.expr_path(&x.qself, &x.path), l_(fields.collect()), rest])
            }
            Expr::Try(x) => node("try", vec![self.expr(&x.expr)]),
            Expr::TryBlock(x) => self.block_s(a("-"), vec![a("try")], &x.attrs, &x.block),
            Expr::Tuple(x) => node("tuple", x.elems.iter().map(|e| self.expr(e)).collect()),
            Expr::Unary(x) => node(
                "unary",
                vec![
                    a(match x.op {
                        UnOp::Deref(_) => "*",
                        UnOp::Not(_) => "!",
                        UnOp::Neg(_) => "-",
                        _ => "?",
                    }),
                    self.expr(&x.expr),
                ],
            ),
            Expr::Unsafe(x) => self.block_s(a("-"), vec![a("unsafe")], &x.attrs, &x.block),
            Expr::While(x) => node("while", vec![self.label(&x.label), self.expr(&x.cond), self.plain_block(&x.body)]),
            Expr::Yield(x) => node("yield", vec![x.expr.as_ref().map_or(a("-"), |e| self.expr(e))]),
            _ => self.verb(),
        }
    }

    pub fn stmt(&self, s: &Stmt) -> S {
        match s {
            Stmt::Local(loc) => {
                let (pat, ty) = match &loc.pat {
                    Pat::Type(pt) => (self.pat(&pt.pat), self.ty(&pt.ty)),
                    p => (self.pat(p), a("-")),
                };
                let (init, els) = match &loc.init {
                    None => (a("-"), a("-")),
                    Some(i) => (
                        self.expr(&i.expr),
                        i.diverge.as_ref().map_or(a("-"), |(_, e)| match &**e {
                            Expr::Block(b) => self.plain_block(&b.block),
                            other => self.expr(other),
                        }),
                    ),
                };
                node("let", vec![self.attr_names(&loc.attrs), pat, ty, init, els])
            }
            Stmt::Item(it) => self.item(it),
            Stmt::Macro(m) => {
                let (path, n) = self.macro_call(&m.mac);
                node(
                    "stmt-macro",
                    vec![self.attr_names(&m.attrs), path, n, a(if m.semi_token.is_some() { ";" } else { "-" })],
                )
            }
            Stmt::Expr(e, semi) => {
                let target = leftmost(e);
                let stmt_attrs: Vec<Attribute> =
                    attrs_of(target).iter().filter(|at| matches!(at.style, AttrStyle::Outer)).cloned().collect();
                self.skip_attrs.set(target as *const Expr);
                let inner = self.expr(e);
                self.skip_attrs.set(std::ptr::null());
                node(if semi.is_some() { "semi" } else { "expr" }, vec![self.attr_names(&stmt_attrs), inner])
            }
        }
    }

    pub fn args_s(&self, ab: &AngleBracketedGenericArguments) -> S {
        node("args", ab.args.iter().map(|g| self.arg(g)).collect())
    }

    /// Token count of an opaque macro body, for tests that print it.
    pub fn leaf_n(&self, ts: proc_macro2::TokenStream) -> usize {
        leaf_count(ts, self.text)
    }
}
