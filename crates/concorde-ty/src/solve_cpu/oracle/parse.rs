//! Parser for the oracle's canonical type syntax (`crates/concorde-oracle/FORMAT.md`): text -> an AST of def paths
//! (`build.rs` interns it).

use super::ast::PRIMS;
pub use super::ast::{Ast, Node, Paths};
use crate::consts::{tk, ty};

pub struct Parser<'a, P: Paths> {
    s: &'a str,
    p: usize,
    paths: &'a P,
    pub ast: &'a mut Ast,
}

type R<T> = Result<T, String>;

impl<'a, P: Paths> Parser<'a, P> {
    pub fn new(s: &'a str, paths: &'a P, ast: &'a mut Ast) -> Self {
        Parser { s, p: 0, paths, ast }
    }

    pub fn at_end(&self) -> bool {
        self.p >= self.s.len()
    }

    fn rest(&self) -> &'a str {
        &self.s[self.p..]
    }

    fn eat(&mut self, t: &str) -> bool {
        if self.rest().starts_with(t) {
            self.p += t.len();
            true
        } else {
            false
        }
    }

    fn expect(&mut self, t: &str) -> R<()> {
        if self.eat(t) {
            Ok(())
        } else {
            Err(format!("expected `{t}` at `{}`", &self.rest()[..self.rest().len().min(30)]))
        }
    }

    /// A def path: identifier segments joined by `::`, `{...}` segments balanced.
    pub fn path(&mut self) -> R<String> {
        let start = self.p;
        loop {
            if self.rest().starts_with('{') {
                let mut depth = 0;
                while let Some(c) = self.rest().chars().next() {
                    self.p += c.len_utf8();
                    if c == '{' {
                        depth += 1;
                    } else if c == '}' {
                        depth -= 1;
                        if depth == 0 {
                            break;
                        }
                    }
                }
            } else {
                let n = self
                    .rest()
                    .find(|c: char| !(c.is_alphanumeric() || c == '_' || c == '#' || c == '!'))
                    .unwrap_or(self.rest().len());
                if n == 0 {
                    break;
                }
                self.p += n;
            }
            if !self.eat("::") {
                break;
            }
        }
        if self.p == start {
            Err(format!("expected a path at `{}`", &self.rest()[..self.rest().len().min(30)]))
        } else {
            Ok(self.s[start..self.p].to_string())
        }
    }

    pub fn args_pub(&mut self) -> R<Vec<usize>> {
        self.args()
    }

    /// `<A, B>` generic arguments (types and consts); none if no `<` follows.
    fn args(&mut self) -> R<Vec<usize>> {
        let mut v = Vec::new();
        if self.eat("<") {
            loop {
                v.push(self.arg()?);
                if self.eat(", ") {
                    continue;
                }
                self.expect(">")?;
                break;
            }
        }
        Ok(v)
    }

    fn arg(&mut self) -> R<usize> {
        let r = self.rest();
        let c = r.chars().next().unwrap_or(' ');
        if c.is_ascii_digit() || (c == '-' && r[1..].starts_with(|d: char| d.is_ascii_digit())) {
            let neg = self.eat("-");
            let n = self.rest().find(|c: char| !c.is_ascii_digit()).unwrap_or(self.rest().len());
            let v: u128 = self.rest()[..n].parse().map_err(|_| "bad int")?;
            self.p += n;
            let v = if neg { (-(v as i128)) as u64 } else { v as u64 };
            return Ok(self.ast.add(Node::Const(v, false)));
        }
        if r.starts_with("true") && !r[4..].starts_with(|c: char| c.is_alphanumeric() || c == ':') {
            self.p += 4;
            return Ok(self.ast.add(Node::Const(1, true)));
        }
        if r.starts_with("false") && !r[5..].starts_with(|c: char| c.is_alphanumeric() || c == ':') {
            self.p += 5;
            return Ok(self.ast.add(Node::Const(0, true)));
        }
        if c == '\'' {
            return Ok(self.skip_balanced_const());
        }
        self.ty()
    }

    fn skip_balanced_const(&mut self) -> usize {
        // a char literal: consume to the closing quote
        self.p += 1;
        while let Some(c) = self.rest().chars().next() {
            self.p += c.len_utf8();
            if c == '\\' {
                if let Some(d) = self.rest().chars().next() {
                    self.p += d.len_utf8();
                }
            } else if c == '\'' {
                break;
            }
        }
        self.ast.add(Node::Unsupported("char const"))
    }

    fn skip_braced(&mut self, why: &'static str) -> usize {
        let mut depth = 0;
        while let Some(c) = self.rest().chars().next() {
            self.p += c.len_utf8();
            if c == '{' {
                depth += 1;
            } else if c == '}' {
                depth -= 1;
                if depth == 0 {
                    break;
                }
            }
        }
        self.ast.add(Node::Unsupported(why))
    }

    pub fn ty(&mut self) -> R<usize> {
        let r = self.rest();
        if self.eat("&mut ") {
            let c = self.ty()?;
            return Ok(self.ast.add(Node::One(tk::REF_MUT, c)));
        }
        if self.eat("&") {
            let c = self.ty()?;
            return Ok(self.ast.add(Node::One(tk::REF, c)));
        }
        if self.eat("*const ") {
            let c = self.ty()?;
            return Ok(self.ast.add(Node::One(tk::PTR_CONST, c)));
        }
        if self.eat("*mut ") {
            let c = self.ty()?;
            return Ok(self.ast.add(Node::One(tk::PTR_MUT, c)));
        }
        if self.eat("(") {
            let mut v = Vec::new();
            if !self.eat(")") {
                loop {
                    v.push(self.ty()?);
                    if self.eat(", ") {
                        continue;
                    }
                    if self.eat(",)") {
                        break;
                    }
                    self.expect(")")?;
                    break;
                }
            }
            return Ok(self.ast.add(Node::Tuple(v)));
        }
        if self.eat("[") {
            let e = self.ty()?;
            if self.eat("]") {
                return Ok(self.ast.add(Node::One(tk::SLICE, e)));
            }
            self.expect("; ")?;
            let n = self.arg()?;
            self.expect("]")?;
            return Ok(self.ast.add(Node::Array(e, n)));
        }
        if self.eat("!") {
            return Ok(self.ast.add(Node::Leaf(ty::NEVER)));
        }
        if self.eat("{fn ") {
            let path = self.path()?;
            let args = self.args()?;
            self.expect("}")?;
            return Ok(match self.paths.def(&path) {
                Some(d) => self.ast.add(Node::FnDef(d, args)),
                None => self.ast.add(Node::Unsupported("fn def path")),
            });
        }
        if r.starts_with("{closure ") {
            return self.closure_ty();
        }
        if r.starts_with("{async-closure") {
            return Ok(self.skip_braced("async closure"));
        }
        if r.starts_with('{') {
            return Ok(self.skip_braced("other"));
        }
        if r.starts_with('<') {
            return self.projection();
        }
        if r.starts_with("_") && !r[1..].starts_with(|c: char| c.is_alphanumeric()) {
            self.p += 1;
            return Ok(self.ast.add(Node::Unsupported("infer")));
        }
        if self.eat("dyn ") {
            return self.dyn_ty();
        }
        if r.starts_with("fn(") || r.starts_with("unsafe ") || r.starts_with("extern ") {
            return self.fn_ptr();
        }
        let path = self.path()?;
        for (n, id) in PRIMS {
            if path == n {
                return Ok(self.ast.add(Node::Leaf(id)));
            }
        }
        let args = self.args()?;
        Ok(match self.paths.adt(&path) {
            Some((d, false)) => self.ast.add(Node::Adt(d, args)),
            Some((d, true)) => self.ast.add(Node::Foreign(d)),
            None => {
                *self.ast.missing.entry(path).or_default() += 1;
                self.ast.add(Node::Unsupported("adt path"))
            }
        })
    }

    fn closure_ty(&mut self) -> R<usize> {
        let start = self.p;
        self.expect("{closure ")?;
        let path = self.path()?;
        let parent = self.args()?;
        self.expect("}")?;
        let text = &self.s[start..self.p];
        let _ = path;
        let Some((def, kind, sig, upv)) = self.paths.closure(text) else {
            return Ok(self.ast.add(Node::Unsupported("closure")));
        };
        let s = Parser::new(&sig, self.paths, &mut *self.ast).ty()?;
        let u = Parser::new(&upv, self.paths, &mut *self.ast).ty()?;
        Ok(self.ast.add(Node::Closure(def, kind, parent, s, u)))
    }

    fn fn_ptr(&mut self) -> R<usize> {
        let mut hdr = 0;
        if self.eat("unsafe ") {
            hdr |= crate::consts::fnh::UNSAFE;
        }
        if self.eat("extern \"") {
            let n = self.rest().find('"').ok_or("bad abi")?;
            let abi = &self.rest()[..n];
            self.p += n + 2;
            let code = crate::consts::ABI_NAMES.iter().position(|a| *a == abi).unwrap_or(21) as u32;
            hdr |= code << crate::consts::fnh::ABI_SHIFT;
        }
        self.expect("fn(")?;
        let mut ins = Vec::new();
        if !self.eat(")") {
            loop {
                if self.eat("...") {
                    hdr |= crate::consts::fnh::VARIADIC;
                    self.expect(")")?;
                    break;
                }
                ins.push(self.ty()?);
                if self.eat(", ") {
                    continue;
                }
                self.expect(")")?;
                break;
            }
        }
        let out = if self.eat(" -> ") { self.ty()? } else { self.ast.add(Node::Leaf(ty::UNIT)) };
        Ok(self.ast.add(Node::FnPtr(hdr, ins, out)))
    }

    /// `<Self as Trait<Args>>::Name<Own>`; returns a `Proj` node with `args = [Self, trait args.., own..]`.
    fn projection(&mut self) -> R<usize> {
        let (item, args) = self.proj_parts()?;
        Ok(match item {
            Some(i) => self.ast.add(Node::Proj(i, args)),
            None => self.ast.add(Node::Unsupported("assoc item")),
        })
    }

    /// The parts of `<Self as Trait<Args>>::Name<Own>`: the assoc item def and `[Self, args.., own..]`.
    pub fn proj_parts(&mut self) -> R<(Option<u32>, Vec<usize>)> {
        self.expect("<")?;
        let me = self.ty()?;
        self.expect(" as ")?;
        let tr = self.path()?;
        let targs = self.args()?;
        self.expect(">")?;
        let mut args = vec![me];
        args.extend(targs);
        if self.eat("::") {
            let name = self.path()?;
            let own = self.args()?;
            args.extend(own);
            return Ok((self.paths.def(&format!("{tr}::{name}")), args));
        }
        Ok((self.paths.def(&tr), args))
    }

    fn dyn_ty(&mut self) -> R<usize> {
        let principal_path = self.path()?;
        let mut args = Vec::new();
        let mut binds_txt: Vec<(String, usize)> = Vec::new();
        if self.eat("<") {
            loop {
                let save = self.p;
                let name = self.path().ok();
                if let Some(n) = name.filter(|n| !n.contains("::") && self.rest().starts_with(" = ")) {
                    self.p += 3;
                    let t = self.ty()?;
                    binds_txt.push((n, t));
                } else {
                    self.p = save;
                    args.push(self.arg()?);
                }
                if self.eat(", ") {
                    continue;
                }
                self.expect(">")?;
                break;
            }
        }
        let mut autos = Vec::new();
        while self.eat(" + ") {
            let a = self.path()?;
            autos.push(self.paths.def(&a));
        }
        let Some(principal) = self.paths.def(&principal_path) else {
            return Ok(self.ast.add(Node::Unsupported("dyn principal")));
        };
        let mut binds = Vec::new();
        for (name, t) in binds_txt {
            let item = self.paths.def(&format!("{principal_path}::{name}")).or_else(|| {
                (name == "Output").then(|| self.paths.def("core::ops::function::FnOnce::Output")).flatten()
            });
            match item {
                Some(i) => binds.push((i, t)),
                None => return Ok(self.ast.add(Node::Unsupported("dyn binding"))),
            }
        }
        if autos.iter().any(|a| a.is_none()) {
            return Ok(self.ast.add(Node::Unsupported("dyn auto")));
        }
        let mut autos: Vec<u32> = autos.into_iter().flatten().collect();
        autos.sort();
        binds.sort();
        Ok(self.ast.add(Node::Dyn { principal, autos, args, binds }))
    }
}
