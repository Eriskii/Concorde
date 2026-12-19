//! Expressions and statements of `Syn` (full-body mode), mirroring `ours_expr.rs`.
//!
//! `else if` chains are flattened (`(if c1 t1 c2 t2 .. else)`), attributes on the leftmost operand of a statement
//! move to the statement, and `x.0.1` is two nested tuple fields, as in our AST.

use super::sx::*;
use super::synp::{Syn, id, lt, member_name};
use syn::*;

macro_rules! expr_attrs {
    ($e:expr, $($v:ident),* $(,)?) => {
        match $e { $(Expr::$v(x) => &x.attrs,)* _ => &[] }
    };
}

fn attrs_of(e: &Expr) -> &[Attribute] {
    expr_attrs!(
        e, Array, Assign, Async, Await, Binary, Block, Break, Call, Cast, Closure, Const, Continue, Field, ForLoop,
        Group, If, Index, Infer, Let, Lit, Loop, Macro, Match, MethodCall, Paren, Path, Range, RawAddr, Reference,
        Repeat, Return, Struct, Try, TryBlock, Tuple, Unary, Unsafe, While, Yield
    )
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
    macro_rules! ops {
        ($op:expr; $($v:ident => $s:literal, $va:ident;)*) => {
            match $op {
                $(BinOp::$v(_) => ($s, false), BinOp::$va(_) => ($s, true),)*
                BinOp::And(_) => ("&&", false),
                BinOp::Or(_) => ("||", false),
                BinOp::Eq(_) => ("==", false),
                BinOp::Lt(_) => ("<", false),
                BinOp::Le(_) => ("<=", false),
                BinOp::Ne(_) => ("!=", false),
                BinOp::Ge(_) => (">=", false),
                BinOp::Gt(_) => (">", false),
                _ => ("?", false),
            }
        };
    }
    ops!(op;
        Add => "+", AddAssign; Sub => "-", SubAssign; Mul => "*", MulAssign; Div => "/", DivAssign;
        Rem => "%", RemAssign; BitXor => "^", BitXorAssign; BitAnd => "&", BitAndAssign;
        BitOr => "|", BitOrAssign; Shl => "<<", ShlAssign; Shr => ">>", ShrAssign;
    )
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
            Some(q) => sx!(
                "qpath",
                self.ty(&q.ty),
                a(q.position.to_string()),
                self.path_with(path, path.leading_colon.is_some() && q.position != 0),
            ),
        }
    }

    pub fn expr(&self, e: &Expr) -> S {
        let outer = |at: &&Attribute| !self.is_doc_attr(at) && matches!(at.style, AttrStyle::Outer);
        let attrs: Vec<Attribute> = if std::ptr::eq(e, self.skip_attrs.get()) {
            vec![]
        } else {
            attrs_of(e).iter().filter(outer).cloned().collect()
        };
        let inner = self.expr_inner(e);
        if attrs.is_empty() { inner } else { sx!("attrd", self.attrs(&attrs), inner) }
    }

    fn label(&self, lbl: &Option<Label>) -> S {
        lbl.as_ref().map_or_else(d, |l| lt(&l.name))
    }

    /// `(block label quals attrs stmts..)`
    pub fn block_s(&self, label: S, quals: Vec<S>, attrs: &[Attribute], b: &Block) -> S {
        let inner: Vec<Attribute> =
            attrs.iter().filter(|at| matches!(at.style, AttrStyle::Inner(_))).cloned().collect();
        let mut v = vec![label, l(quals), self.attrs(&inner)];
        v.extend(b.stmts.iter().map(|s| self.stmt(s)));
        node("block", v)
    }

    pub fn plain_block(&self, b: &Block) -> S {
        self.block_s(d(), vec![], &[], b)
    }

    fn expr_inner(&self, e: &Expr) -> S {
        match e {
            Expr::Array(x) => node("array", x.elems.iter().map(|e| self.expr(e)).collect()),
            Expr::Assign(x) => sx!("assign", self.expr(&x.left), self.expr(&x.right)),
            Expr::Async(x) => self.block_s(d(), opt_flags(&[(true, "async"), (x.capture.is_some(), "move")]), &[], &x.block),
            Expr::Await(x) => sx!("await", self.expr(&x.base)),
            Expr::Binary(x) => {
                let (op, assign) = binop(&x.op);
                sx!(if assign { "assign-op" } else { "binary" }, a(op), self.expr(&x.left), self.expr(&x.right))
            }
            Expr::Block(x) => self.block_s(self.label(&x.label), vec![], &x.attrs, &x.block),
            Expr::Break(x) => {
                sx!("break", x.label.as_ref().map_or_else(d, lt), x.expr.as_ref().map_or_else(d, |e| self.expr(e)))
            }
            Expr::Call(x) => {
                let mut v = vec![self.expr(&x.func)];
                v.extend(x.args.iter().map(|e| self.expr(e)));
                node("call", v)
            }
            Expr::Cast(x) => sx!("cast", self.expr(&x.expr), self.ty(&x.ty)),
            Expr::Closure(x) => {
                let q = opt_flags(&[
                    (x.constness.is_some(), "const"),
                    (x.movability.is_some(), "static"),
                    (x.asyncness.is_some(), "async"),
                    (x.capture.is_some(), "move"),
                ]);
                let params = x.inputs.iter().map(|p| match p {
                    Pat::Type(pt) => sx!("param", self.pat(&pt.pat), self.ty(&pt.ty)),
                    p => sx!("param", self.pat(p), d()),
                });
                sx!("closure", self.binder(&x.lifetimes), l(q), l(params.collect()), self.ret(&x.output), self.expr(&x.body))
            }
            Expr::Const(x) => self.block_s(d(), vec![a("const")], &x.attrs, &x.block),
            Expr::Continue(x) => sx!("continue", x.label.as_ref().map_or_else(d, lt)),
            Expr::Field(x) => match &x.member {
                Member::Named(i) => sx!("field", self.expr(&x.base), a(id(i))),
                Member::Unnamed(i) => sx!("tfield", self.expr(&x.base), a(i.index.to_string())),
            },
            Expr::ForLoop(x) => sx!("for", self.label(&x.label), self.pat(&x.pat), self.expr(&x.expr), self.plain_block(&x.body)),
            Expr::Group(x) => self.expr(&x.expr),
            Expr::If(x) => {
                let mut v = Vec::new();
                let mut cur = x;
                let els = loop {
                    v.push(self.expr(&cur.cond));
                    v.push(self.plain_block(&cur.then_branch));
                    match &cur.else_branch {
                        Some((_, e)) => match &**e {
                            Expr::If(next) => cur = next,
                            Expr::Block(b) => break self.plain_block(&b.block),
                            other => break self.expr(other),
                        },
                        None => break d(),
                    }
                };
                v.push(els);
                node("if", v)
            }
            Expr::Index(x) => sx!("index", self.expr(&x.expr), self.expr(&x.index)),
            Expr::Infer(_) => sx!("infer"),
            Expr::Let(x) => sx!("let-expr", self.pat(&x.pat), self.expr(&x.expr)),
            Expr::Lit(x) => {
                let t = self.lit_text(&x.lit);
                match t.strip_prefix('-') {
                    // syn folds the sign of `-1` in const arguments into the literal; ours keeps a unary minus.
                    Some(rest) => sx!("unary", a("-"), sx!("lit", a(rest.trim_start()))),
                    None => sx!("lit", a(t)),
                }
            }
            Expr::Loop(x) => sx!("loop", self.label(&x.label), self.plain_block(&x.body)),
            Expr::Macro(x) => {
                let (path, n) = self.macro_call(&x.mac);
                sx!("macro", path, n)
            }
            Expr::Match(x) => {
                let mut v = vec![self.expr(&x.expr)];
                for arm in &x.arms {
                    v.push(sx!(
                        "arm",
                        self.attrs(&arm.attrs),
                        self.pat(&arm.pat),
                        arm.guard.as_ref().map_or_else(d, |(_, g)| self.expr(g)),
                        self.expr(&arm.body),
                    ));
                }
                node("match", v)
            }
            Expr::MethodCall(x) => {
                let mut v = vec![self.expr(&x.receiver), a(id(&x.method)), x.turbofish.as_ref().map_or_else(d, |t| self.args(t))];
                v.extend(x.args.iter().map(|e| self.expr(e)));
                node("method", v)
            }
            Expr::Paren(x) => sx!("paren", self.expr(&x.expr)),
            Expr::Path(x) => self.expr_path(&x.qself, &x.path),
            Expr::Range(x) => sx!(
                "range",
                x.start.as_ref().map_or_else(d, |e| self.expr(e)),
                x.end.as_ref().map_or_else(d, |e| self.expr(e)),
                a(if matches!(x.limits, RangeLimits::Closed(_)) { "..=" } else { ".." }),
            ),
            Expr::RawAddr(x) => sx!(
                "raw-ref",
                a(if matches!(x.mutability, PointerMutability::Mut(_)) { "mut" } else { "const" }),
                self.expr(&x.expr),
            ),
            Expr::Reference(x) => sx!("ref", flag(x.mutability.is_some(), "mut"), self.expr(&x.expr)),
            Expr::Repeat(x) => sx!("repeat", self.expr(&x.expr), self.expr(&x.len)),
            Expr::Return(x) => sx!("return", x.expr.as_ref().map_or_else(d, |e| self.expr(e))),
            Expr::Struct(x) => {
                let fields = x.fields.iter().map(|f| sx!("fi", self.attrs(&f.attrs), a(member_name(&f.member)), self.expr(&f.expr)));
                let rest = if x.dot2_token.is_some() {
                    x.rest.as_ref().map_or(a(".."), |e| sx!("base", self.expr(e)))
                } else {
                    d()
                };
                sx!("struct", self.expr_path(&x.qself, &x.path), l(fields.collect()), rest)
            }
            Expr::Try(x) => sx!("try", self.expr(&x.expr)),
            Expr::TryBlock(x) => self.block_s(d(), vec![a("try")], &x.attrs, &x.block),
            Expr::Tuple(x) => node("tuple", x.elems.iter().map(|e| self.expr(e)).collect()),
            Expr::Unary(x) => sx!(
                "unary",
                a(match x.op {
                    UnOp::Deref(_) => "*",
                    UnOp::Not(_) => "!",
                    UnOp::Neg(_) => "-",
                    _ => "?",
                }),
                self.expr(&x.expr),
            ),
            Expr::Unsafe(x) => self.block_s(d(), vec![a("unsafe")], &x.attrs, &x.block),
            Expr::While(x) => sx!("while", self.label(&x.label), self.expr(&x.cond), self.plain_block(&x.body)),
            Expr::Yield(x) => sx!("yield", x.expr.as_ref().map_or_else(d, |e| self.expr(e))),
            _ => self.verb(),
        }
    }

    pub fn stmt(&self, s: &Stmt) -> S {
        match s {
            Stmt::Local(loc) => {
                let (pat, ty) = match &loc.pat {
                    Pat::Type(pt) => (self.pat(&pt.pat), self.ty(&pt.ty)),
                    p => (self.pat(p), d()),
                };
                let (init, els) = match &loc.init {
                    None => (d(), d()),
                    Some(i) => (
                        self.expr(&i.expr),
                        i.diverge.as_ref().map_or_else(d, |(_, e)| match &**e {
                            Expr::Block(b) => self.plain_block(&b.block),
                            other => self.expr(other),
                        }),
                    ),
                };
                sx!("let", self.attrs(&loc.attrs), pat, ty, init, els)
            }
            Stmt::Item(it) => self.item(it),
            Stmt::Macro(m) => {
                let (path, n) = self.macro_call(&m.mac);
                sx!("stmt-macro", self.attrs(&m.attrs), path, n, flag(m.semi_token.is_some(), ";"))
            }
            Stmt::Expr(e, semi) => {
                let target = leftmost(e);
                let stmt_attrs: Vec<Attribute> =
                    attrs_of(target).iter().filter(|at| matches!(at.style, AttrStyle::Outer)).cloned().collect();
                self.skip_attrs.set(target as *const Expr);
                let inner = self.expr(e);
                self.skip_attrs.set(std::ptr::null());
                sx!(if semi.is_some() { "semi" } else { "expr" }, self.attrs(&stmt_attrs), inner)
            }
        }
    }
}
