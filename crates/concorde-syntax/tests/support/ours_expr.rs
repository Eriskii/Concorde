//! Expressions and statements of `Ours` (full-body mode), mirroring `synp_expr.rs`.

use super::ours::{Ours, has};
use super::sx::*;
use concorde_syntax::ast as k;

fn binop_str(op: u32) -> &'static str {
    match op {
        k::B_ADD => "+", k::B_SUB => "-", k::B_MUL => "*", k::B_DIV => "/", k::B_REM => "%",
        k::B_SHL => "<<", k::B_SHR => ">>", k::B_BITAND => "&", k::B_BITXOR => "^", k::B_BITOR => "|",
        k::B_EQ => "==", k::B_NE => "!=", k::B_LT => "<", k::B_LE => "<=", k::B_GT => ">",
        k::B_GE => ">=", k::B_AND => "&&", k::B_OR => "||", _ => "?",
    }
}

impl Ours<'_> {
    /// A constant expression position: the leaf's parsed child, or its token count when it is still opaque.
    pub fn cexpr(&self, i: usize) -> S {
        if self.full && self.f.size[i] > 1 { self.expr(self.kids(i)[0]) } else { self.opaque(i) }
    }

    /// A function body leaf: the block, without the inner attributes (syn hoists those into the item).
    pub fn body(&self, i: usize) -> S {
        if self.full && self.f.size[i] > 1 { self.block(self.kids(i)[0], true) } else { self.opaque(i) }
    }

    fn attrs_of(&self, kids: &[usize]) -> S {
        node("attrs", kids.iter().filter(|&&c| self.f.kind(c) == k::ATTR).map(|&c| self.attr_leaf(c)).collect())
    }

    /// Expressions with their preceding sibling attributes (`(attrd (attrs ..) e)`).
    fn elems(&self, kids: &[usize]) -> Vec<S> {
        let mut out = Vec::new();
        let mut pending: Vec<usize> = Vec::new();
        for &c in kids {
            if self.f.kind(c) == k::ATTR {
                pending.push(c);
                continue;
            }
            let e = self.expr(c);
            out.push(self.with_attrs(&pending, e));
            pending.clear();
        }
        out
    }

    /// `(block label quals attrs stmts..)`; the block node `i` is an `E_BLOCK`.
    pub fn block(&self, i: usize, drop_attrs: bool) -> S {
        let fl = self.f.flags(i);
        if has(fl, k::F_GEN) {
            return a("verbatim");
        }
        let kids = self.kids(i);
        let (label, rest) = if has(fl, k::F_BLOCK_LABEL) { (self.lt(kids[0]), &kids[1..]) } else { (d(), &kids[..]) };
        let q = flags_of(fl, &[
            (k::F_UNSAFE, "unsafe"), (k::F_CONST, "const"), (k::F_TRY, "try"),
            (k::F_ASYNC, "async"), (k::F_GEN, "gen"), (k::F_MOVE, "move"),
        ]);
        let attrs: Vec<usize> =
            if drop_attrs { vec![] } else { rest.iter().copied().filter(|&c| self.f.kind(c) == k::ATTR).collect() };
        let mut v = vec![label, l(q), self.attrs_of(&attrs)];
        v.extend(rest.iter().copied().filter(|&c| self.f.kind(c) != k::ATTR).map(|c| self.stmt(c)));
        node("block", v)
    }

    pub fn stmt(&self, i: usize) -> S {
        let f = self.f;
        let fl = f.flags(i);
        let all = self.kids(i);
        let lead = all.iter().take_while(|&&c| f.kind(c) == k::ATTR).count();
        let attrs = self.attrs_of(&all[..lead]);
        let (rest, pre, _) = self.split_attrs(&all[lead..]);
        if rest.is_empty() && matches!(f.kind(i), k::STMT_EXPR | k::STMT_SEMI | k::STMT_LET) {
            let toks: Vec<&str> = (f.lo[i]..f.hi[i]).map(|t| self.c.text(t as usize)).collect();
            panic!(
                "statement without children: node {i} kind {} tokens {}..{} size {} `{}` parent {}",
                f.kind(i),
                f.lo[i],
                f.hi[i],
                f.size[i],
                toks.join(" "),
                f.parent[i]
            );
        }
        match f.kind(i) {
            k::STMT_LET => {
                let mut n = 0;
                let mut next = || {
                    n += 1;
                    n - 1
                };
                let pat = self.pat(rest[next()]);
                let ty = if has(fl, k::F_HAS_TY) { self.ty(rest[next()]) } else { d() };
                let init = if has(fl, k::F_LET_INIT) {
                    let j = next();
                    self.with_attrs(&pre[j], self.expr(rest[j]))
                } else {
                    d()
                };
                let els = if has(fl, k::F_LET_ELSE) { self.block(rest[next()], false) } else { d() };
                sx!("let", attrs, pat, ty, init, els)
            }
            k::STMT_EXPR => sx!("expr", attrs, self.expr(rest[0])),
            k::STMT_SEMI => sx!("semi", attrs, self.expr(rest[0])),
            k::STMT_MACRO => {
                let (path, n) = self.macro_head(&rest, fl);
                sx!("stmt-macro", attrs, path, n, flag(has(fl, k::F_STMT_SEMI), ";"))
            }
            _ => self.item(i),
        }
    }

    fn tfield_text(&self, i: usize) -> String {
        let fl = self.f.flags(i);
        let text = self.c.text(self.f.pay[i] as usize);
        if has(fl, k::F_TF_FIRST) {
            text.split('.').next().unwrap().to_string()
        } else if has(fl, k::F_TF_SECOND) {
            text.split('.').nth(1).unwrap().to_string()
        } else {
            text.to_string()
        }
    }

    /// Children without attribute leaves; `pre[n]` are the attributes written just before child `n`.
    fn split_attrs(&self, all: &[usize]) -> (Vec<usize>, Vec<Vec<usize>>, Vec<usize>) {
        let (mut kids, mut pre, mut pos, mut pending) = (vec![], vec![], vec![], vec![]);
        for (p, &c) in all.iter().enumerate() {
            if self.f.kind(c) == k::ATTR {
                pending.push(c);
            } else {
                kids.push(c);
                pre.push(std::mem::take(&mut pending));
                pos.push(p);
            }
        }
        (kids, pre, pos)
    }

    fn with_attrs(&self, pre: &[usize], e: S) -> S {
        if pre.is_empty() { e } else { sx!("attrd", self.attrs_of(pre), e) }
    }

    pub fn expr(&self, i: usize) -> S {
        let f = self.f;
        let fl = f.flags(i);
        let all = self.kids(i);
        let (kids, pre, pos) = self.split_attrs(&all);
        let e = |n: usize| self.with_attrs(&pre[n], self.expr(kids[n]));
        match f.kind(i) {
            k::E_LIT => sx!("lit", a(self.c.text(f.pay[i] as usize).to_string())),
            k::E_PATH => self.qpath(i, &kids, fl),
            k::E_UNARY => sx!("unary", a(match fl & 3 { k::U_NEG => "-", k::U_NOT => "!", _ => "*" }), e(0)),
            k::E_BINARY => sx!("binary", a(binop_str(fl & k::F_OP_MASK)), e(0), e(1)),
            k::E_ASSIGN => sx!("assign", e(0), e(1)),
            k::E_ASSIGN_OP => sx!("assign-op", a(binop_str(fl & k::F_OP_MASK)), e(0), e(1)),
            k::E_CALL => {
                let mut v = vec![e(0)];
                v.extend(self.elems(&all[pos[0] + 1..]));
                node("call", v)
            }
            k::E_METHOD => {
                let seg = kids[1];
                let turbo = if has(f.flags(seg), k::F_ANGLE) {
                    node("args", self.kids(seg).iter().map(|&c| self.arg(c)).collect())
                } else {
                    d()
                };
                let mut v = vec![e(0), a(self.sym(seg)), turbo];
                v.extend(self.elems(&all[pos[1] + 1..]));
                node("method", v)
            }
            k::E_FIELD => sx!("field", e(0), a(self.sym(i))),
            k::E_TUPLE_FIELD => sx!("tfield", e(0), a(self.tfield_text(i))),
            k::E_INDEX => sx!("index", e(0), e(1)),
            k::E_RANGE => {
                let mut n = 0;
                let mut side = |bit: u32| {
                    if has(fl, bit) {
                        n += 1;
                        self.expr(kids[n - 1])
                    } else {
                        d()
                    }
                };
                sx!("range", side(k::F_RANGE_LO), side(k::F_RANGE_HI), a(if has(fl, k::F_RANGE_INCL) { "..=" } else { ".." }))
            }
            k::E_CAST => sx!("cast", e(0), self.ty(kids[1])),
            k::E_REF => {
                if has(fl, k::F_REF_RAW) {
                    sx!("raw-ref", a(if has(fl, k::F_REF_MUT) { "mut" } else { "const" }), e(0))
                } else {
                    sx!("ref", flag(has(fl, k::F_REF_MUT), "mut"), e(0))
                }
            }
            k::E_TRY => sx!("try", e(0)),
            k::E_AWAIT => sx!("await", e(0)),
            k::E_BLOCK => self.block(i, false),
            k::E_LOOP | k::E_WHILE | k::E_FOR => {
                let (label, rest) = if has(fl, k::F_LABEL) { (self.lt(kids[0]), &kids[1..]) } else { (d(), &kids[..]) };
                match f.kind(i) {
                    k::E_LOOP => sx!("loop", label, self.block(rest[0], false)),
                    k::E_WHILE => sx!("while", label, self.expr(rest[0]), self.block(rest[1], false)),
                    _ => sx!("for", label, self.pat(rest[0]), self.expr(rest[1]), self.block(rest[2], false)),
                }
            }
            k::E_IF => {
                let has_else = has(fl, k::F_HAS_ELSE);
                let pairs = (kids.len() - has_else as usize) / 2;
                let mut v = Vec::new();
                for p in 0..pairs {
                    v.push(self.expr(kids[2 * p]));
                    v.push(self.block(kids[2 * p + 1], false));
                }
                v.push(if has_else { self.block(*kids.last().unwrap(), false) } else { d() });
                node("if", v)
            }
            k::E_LET => sx!("let-expr", self.pat(kids[0]), e(1)),
            k::E_MATCH => {
                let mut v = vec![e(0)];
                v.extend(kids[1..].iter().copied().filter(|&c| f.kind(c) == k::ARM).map(|c| self.arm(c)));
                node("match", v)
            }
            k::E_CLOSURE => {
                let (binder, mut rest) = if has(fl, k::F_CL_BINDER) { (self.binder(kids[0]), &kids[1..]) } else { (d(), &kids[..]) };
                let body = *rest.last().unwrap();
                rest = &rest[..rest.len() - 1];
                let ret = if has(fl, k::F_CL_RET) {
                    let r = self.ty(*rest.last().unwrap());
                    rest = &rest[..rest.len() - 1];
                    r
                } else {
                    d()
                };
                let q = flags_of(
                    fl,
                    &[(k::F_CONST, "const"), (k::F_CL_STATIC, "static"), (k::F_ASYNC, "async"), (k::F_MOVE, "move")],
                );
                let params = rest.iter().map(|&p| {
                    let pk = self.non_attrs(p);
                    sx!("param", self.pat(pk[0]), if has(f.flags(p), k::F_HAS_TY) { self.ty(pk[1]) } else { d() })
                });
                sx!("closure", binder, l(q), l(params.collect()), ret, self.expr(body))
            }
            k::E_RETURN | k::E_YIELD => {
                sx!(if f.kind(i) == k::E_RETURN { "return" } else { "yield" }, if has(fl, k::F_HAS_VALUE) { e(0) } else { d() })
            }
            k::E_BREAK => {
                let (label, rest) = if has(fl, k::F_LABEL) { (self.lt(kids[0]), &kids[1..]) } else { (d(), &kids[..]) };
                sx!("break", label, if has(fl, k::F_HAS_VALUE) { self.expr(rest[0]) } else { d() })
            }
            k::E_CONTINUE => sx!("continue", if has(fl, k::F_LABEL) { self.lt(kids[0]) } else { d() }),
            k::E_BECOME | k::E_YEET | k::E_BUILTIN => a("verbatim"),
            k::E_STRUCT => {
                let path = self.expr(kids[0]);
                let mut fields = Vec::new();
                let mut base = d();
                for &c in &kids[1..] {
                    if f.kind(c) == k::E_FIELD_INIT {
                        fields.push(self.field_init(c));
                    } else {
                        base = sx!("base", self.expr(c));
                    }
                }
                if has(fl, k::F_STRUCT_REST) && !has(fl, k::F_HAS_BASE) {
                    base = a("..");
                }
                sx!("struct", path, l(fields), base)
            }
            k::E_TUPLE => node("tuple", self.elems(&all)),
            k::E_ARRAY => node("array", self.elems(&all)),
            k::E_REPEAT => sx!("repeat", e(0), e(1)),
            k::E_PAREN => sx!("paren", e(0)),
            k::E_MACRO => {
                let (path, n) = self.macro_head(&kids, fl);
                sx!("macro", path, n)
            }
            k::E_INFER => sx!("infer"),
            other => a(format!("?expr{}", k::kind_name(other))),
        }
    }

    fn field_init(&self, c: usize) -> S {
        let fl = self.f.flags(c);
        let kids = self.kids(c);
        let name = if has(fl, k::F_FI_NUMERIC) { self.c.text(self.f.pay[c] as usize).to_string() } else { self.sym(c) };
        let value = kids.iter().copied().rfind(|&x| self.f.kind(x) != k::ATTR);
        let e = match value {
            Some(v) if !has(fl, k::F_FI_SHORTHAND) => self.expr(v),
            _ => sx!("path", d(), sx!("seg", a(name.clone()))),
        };
        sx!("fi", self.attrs_of(&kids), a(name), e)
    }

    fn arm(&self, c: usize) -> S {
        let kids = self.kids(c);
        let rest = self.non_attrs(c);
        let guard = if has(self.f.flags(c), k::F_HAS_GUARD) { self.expr(rest[1]) } else { d() };
        sx!("arm", self.attrs_of(&kids), self.pat(rest[0]), guard, self.expr(*rest.last().unwrap()))
    }
}
