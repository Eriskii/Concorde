//! Expressions and statements of `Ours` (full-body mode), mirroring `synp_expr.rs`.

use super::ours::Ours;
use super::sx::*;
use concorde_syntax::ast as k;

fn has(flags: u32, bit: u32) -> bool {
    flags & bit != 0
}

fn binop_str(op: u32) -> &'static str {
    match op {
        k::B_ADD => "+",
        k::B_SUB => "-",
        k::B_MUL => "*",
        k::B_DIV => "/",
        k::B_REM => "%",
        k::B_SHL => "<<",
        k::B_SHR => ">>",
        k::B_BITAND => "&",
        k::B_BITXOR => "^",
        k::B_BITOR => "|",
        k::B_EQ => "==",
        k::B_NE => "!=",
        k::B_LT => "<",
        k::B_LE => "<=",
        k::B_GT => ">",
        k::B_GE => ">=",
        k::B_AND => "&&",
        k::B_OR => "||",
        _ => "?",
    }
}

impl Ours<'_> {
    /// A constant expression position: the leaf's parsed child, or its token count when it is still opaque.
    pub fn cexpr(&self, i: usize) -> S {
        if self.full && self.f.size[i] > 1 {
            return self.expr(self.kids(i)[0]);
        }
        self.opaque(i)
    }

    /// A function body leaf: the block, without the inner attributes (syn hoists those into the item).
    pub fn body(&self, i: usize) -> S {
        if self.full && self.f.size[i] > 1 {
            return self.block(self.kids(i)[0], true);
        }
        self.opaque(i)
    }

    fn attr_leaf(&self, c: usize) -> S {
        node(if has(self.f.flags(c), k::F_INNER) { "attr!" } else { "attr" }, vec![a(self.sym(c))])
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
            if pending.is_empty() {
                out.push(e);
            } else {
                out.push(node("attrd", vec![self.attrs_of(&pending), e]));
                pending.clear();
            }
        }
        out
    }

    fn lifetime_of(&self, c: usize) -> S {
        a(format!("'{}", self.sym(c)))
    }

    /// `(block label quals attrs stmts..)`; the block node `i` is an `E_BLOCK`.
    pub fn block(&self, i: usize, drop_attrs: bool) -> S {
        let fl = self.f.flags(i);
        let kids = self.kids(i);
        let (label, rest) =
            if has(fl, k::F_BLOCK_LABEL) { (self.lifetime_of(kids[0]), &kids[1..]) } else { (a("-"), &kids[..]) };
        let mut q = Vec::new();
        for (bit, name) in [
            (k::F_UNSAFE, "unsafe"),
            (k::F_CONST, "const"),
            (k::F_TRY, "try"),
            (k::F_ASYNC, "async"),
            (k::F_GEN, "gen"),
            (k::F_MOVE, "move"),
        ] {
            if has(fl, bit) {
                q.push(a(name));
            }
        }
        if has(fl, k::F_GEN) {
            return a("verbatim");
        }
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
        let kids = all[lead..].to_vec();
        let attrs = self.attrs_of(&all[..lead]);
        let (rest, pre, _) = self.split_attrs(&kids);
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
                let mut it = || {
                    n += 1;
                    n - 1
                };
                let pat = self.pat(rest[it()]);
                let ty = if has(fl, k::F_HAS_TY) { self.ty(rest[it()]) } else { a("-") };
                let init = if has(fl, k::F_LET_INIT) {
                    let j = it();
                    self.with_attrs(&pre[j], self.expr(rest[j]))
                } else {
                    a("-")
                };
                let els = if has(fl, k::F_LET_ELSE) { self.block(rest[it()], false) } else { a("-") };
                node("let", vec![attrs, pat, ty, init, els])
            }
            k::STMT_EXPR => node("expr", vec![attrs, self.expr(rest[0])]),
            k::STMT_SEMI => node("semi", vec![attrs, self.expr(rest[0])]),
            k::STMT_MACRO => {
                let segs: Vec<usize> = rest.iter().copied().filter(|&c| f.kind(c) == k::PATH_SEG).collect();
                node(
                    "stmt-macro",
                    vec![
                        attrs,
                        self.path(&segs, has(fl, k::F_GLOBAL)),
                        self.delim_count(*rest.last().unwrap()),
                        a(if has(fl, k::F_STMT_SEMI) { ";" } else { "-" }),
                    ],
                )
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
        if pre.is_empty() { e } else { node("attrd", vec![self.attrs_of(pre), e]) }
    }

    pub fn expr(&self, i: usize) -> S {
        let f = self.f;
        let fl = f.flags(i);
        let all = self.kids(i);
        let (kids, pre, pos) = self.split_attrs(&all);
        let e = |n: usize| self.with_attrs(&pre[n], self.expr(kids[n]));
        match f.kind(i) {
            k::E_LIT => node("lit", vec![a(self.c.text(f.pay[i] as usize).to_string())]),
            k::E_PATH => {
                if has(fl, k::F_QSELF) {
                    node(
                        "qpath",
                        vec![self.ty(kids[0]), a(f.pay[i].to_string()), self.path(&kids[1..], has(fl, k::F_GLOBAL))],
                    )
                } else {
                    self.path(&kids, has(fl, k::F_GLOBAL))
                }
            }
            k::E_UNARY => {
                let op = match fl & 3 {
                    k::U_NEG => "-",
                    k::U_NOT => "!",
                    _ => "*",
                };
                node("unary", vec![a(op), e(0)])
            }
            k::E_BINARY => node("binary", vec![a(binop_str(fl & k::F_OP_MASK)), e(0), e(1)]),
            k::E_ASSIGN => node("assign", vec![e(0), e(1)]),
            k::E_ASSIGN_OP => node("assign-op", vec![a(binop_str(fl & k::F_OP_MASK)), e(0), e(1)]),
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
                    a("-")
                };
                let mut v = vec![e(0), a(self.sym(seg)), turbo];
                v.extend(self.elems(&all[pos[1] + 1..]));
                node("method", v)
            }
            k::E_FIELD => node("field", vec![e(0), a(self.sym(i))]),
            k::E_TUPLE_FIELD => node("tfield", vec![e(0), a(self.tfield_text(i))]),
            k::E_INDEX => node("index", vec![e(0), e(1)]),
            k::E_RANGE => {
                let mut n = 0;
                let mut side = |bit: u32| {
                    if has(fl, bit) {
                        n += 1;
                        self.expr(kids[n - 1])
                    } else {
                        a("-")
                    }
                };
                let lo = side(k::F_RANGE_LO);
                let hi = side(k::F_RANGE_HI);
                node("range", vec![lo, hi, a(if has(fl, k::F_RANGE_INCL) { "..=" } else { ".." })])
            }
            k::E_CAST => node("cast", vec![e(0), self.ty(kids[1])]),
            k::E_REF => {
                if has(fl, k::F_REF_RAW) {
                    node("raw-ref", vec![a(if has(fl, k::F_REF_MUT) { "mut" } else { "const" }), e(0)])
                } else {
                    node("ref", vec![a(if has(fl, k::F_REF_MUT) { "mut" } else { "-" }), e(0)])
                }
            }
            k::E_TRY => node("try", vec![e(0)]),
            k::E_AWAIT => node("await", vec![e(0)]),
            k::E_BLOCK => self.block(i, false),
            k::E_LOOP | k::E_WHILE | k::E_FOR => {
                let (label, rest) =
                    if has(fl, k::F_LABEL) { (self.lifetime_of(kids[0]), &kids[1..]) } else { (a("-"), &kids[..]) };
                match f.kind(i) {
                    k::E_LOOP => node("loop", vec![label, self.block(rest[0], false)]),
                    k::E_WHILE => node("while", vec![label, self.expr(rest[0]), self.block(rest[1], false)]),
                    _ => node("for", vec![label, self.pat(rest[0]), self.expr(rest[1]), self.block(rest[2], false)]),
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
                v.push(if has_else { self.block(*kids.last().unwrap(), false) } else { a("-") });
                node("if", v)
            }
            k::E_LET => node("let-expr", vec![self.pat(kids[0]), e(1)]),
            k::E_MATCH => {
                let mut v = vec![e(0)];
                v.extend(kids[1..].iter().copied().filter(|&c| f.kind(c) == k::ARM).map(|c| self.arm(c)));
                node("match", v)
            }
            k::E_CLOSURE => {
                let mut rest: &[usize] = &kids;
                let binder = if has(fl, k::F_CL_BINDER) {
                    let b = self.binder(rest[0]);
                    rest = &rest[1..];
                    b
                } else {
                    a("-")
                };
                let body = *rest.last().unwrap();
                let mut rest = &rest[..rest.len() - 1];
                let ret = if has(fl, k::F_CL_RET) {
                    let r = self.ty(*rest.last().unwrap());
                    rest = &rest[..rest.len() - 1];
                    r
                } else {
                    a("-")
                };
                let mut q = Vec::new();
                for (bit, name) in
                    [(k::F_CONST, "const"), (k::F_CL_STATIC, "static"), (k::F_ASYNC, "async"), (k::F_MOVE, "move")]
                {
                    if has(fl, bit) {
                        q.push(a(name));
                    }
                }
                let params = rest.iter().map(|&p| {
                    let pk: Vec<usize> = self.kids(p).into_iter().filter(|&c| f.kind(c) != k::ATTR).collect();
                    let ty = if has(f.flags(p), k::F_HAS_TY) { self.ty(pk[1]) } else { a("-") };
                    node("param", vec![self.pat(pk[0]), ty])
                });
                node("closure", vec![binder, l(q), l(params.collect()), ret, self.expr(body)])
            }
            k::E_RETURN | k::E_YIELD => {
                let v = if has(fl, k::F_HAS_VALUE) { e(0) } else { a("-") };
                node(if f.kind(i) == k::E_RETURN { "return" } else { "yield" }, vec![v])
            }
            k::E_BREAK => {
                let (label, rest) =
                    if has(fl, k::F_LABEL) { (self.lifetime_of(kids[0]), &kids[1..]) } else { (a("-"), &kids[..]) };
                let v = if has(fl, k::F_HAS_VALUE) { self.expr(rest[0]) } else { a("-") };
                node("break", vec![label, v])
            }
            k::E_CONTINUE => {
                node("continue", vec![if has(fl, k::F_LABEL) { self.lifetime_of(kids[0]) } else { a("-") }])
            }
            k::E_BECOME | k::E_YEET | k::E_BUILTIN => a("verbatim"),
            k::E_STRUCT => {
                let path = self.expr(kids[0]);
                let mut fields = Vec::new();
                let mut base = a("-");
                for &c in &kids[1..] {
                    if f.kind(c) == k::E_FIELD_INIT {
                        fields.push(self.field_init(c));
                    } else {
                        base = node("base", vec![self.expr(c)]);
                    }
                }
                if has(fl, k::F_STRUCT_REST) && !has(fl, k::F_HAS_BASE) {
                    base = a("..");
                }
                node("struct", vec![path, l(fields), base])
            }
            k::E_TUPLE => node("tuple", self.elems(&all)),
            k::E_ARRAY => node("array", self.elems(&all)),
            k::E_REPEAT => node("repeat", vec![e(0), e(1)]),
            k::E_PAREN => node("paren", vec![e(0)]),
            k::E_MACRO => {
                let segs: Vec<usize> = kids.iter().copied().filter(|&c| f.kind(c) == k::PATH_SEG).collect();
                node("macro", vec![self.path(&segs, has(fl, k::F_GLOBAL)), self.delim_count(*kids.last().unwrap())])
            }
            k::E_INFER => node("infer", vec![]),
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
            _ => node("path", vec![a("-"), node("seg", vec![a(name.clone())])]),
        };
        node("fi", vec![self.attrs_of(&kids), a(name), e])
    }

    fn arm(&self, c: usize) -> S {
        let kids = self.kids(c);
        let rest: Vec<usize> = kids.iter().copied().filter(|&x| self.f.kind(x) != k::ATTR).collect();
        let guard = if has(self.f.flags(c), k::F_HAS_GUARD) { self.expr(rest[1]) } else { a("-") };
        node("arm", vec![self.attrs_of(&kids), self.pat(rest[0]), guard, self.expr(*rest.last().unwrap())])
    }
}
