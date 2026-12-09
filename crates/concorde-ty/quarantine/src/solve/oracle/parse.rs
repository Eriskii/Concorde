//! Parser for the oracle's canonical type syntax (`crates/concorde-oracle/FORMAT.md`): text -> an AST of def paths, then
//! interned types made bottom-up in batches (one GPU round per tree level, not per node).

use crate::consts::{CONST_TAG, tk, ty};
use crate::solve::host::TyMaker;
use std::collections::HashMap;

/// Resolution of def paths: ADTs and foreign types, traits and fns, assoc items by `trait path::Name`.
pub trait Paths {
    fn adt(&self, path: &str) -> Option<(u32, bool)>;
    fn def(&self, path: &str) -> Option<u32>;
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Node {
    Leaf(u32),
    /// A const generic argument / array length: `(rendered text, value, is_bool)`.
    Const(u64, bool),
    Unsupported(&'static str),
    /// kind, payload `a` child (Ref, Ptr, Slice)
    One(u32, usize),
    Array(usize, usize),
    Tuple(Vec<usize>),
    FnPtr(u32, Vec<usize>, usize),
    Adt(u32, Vec<usize>),
    Foreign(u32),
    FnDef(u32, Vec<usize>),
    Proj(u32, Vec<usize>),
    Dyn { principal: u32, autos: Vec<u32>, args: Vec<usize>, binds: Vec<(u32, usize)> },
}

#[derive(Default)]
pub struct Ast {
    pub nodes: Vec<Node>,
    index: HashMap<Node, usize>,
    /// Paths that did not resolve to a def of the world, with their use counts.
    pub missing: HashMap<String, usize>,
}

impl Ast {
    fn add(&mut self, n: Node) -> usize {
        if let Some(&i) = self.index.get(&n) {
            return i;
        }
        self.nodes.push(n.clone());
        self.index.insert(n, self.nodes.len() - 1);
        self.nodes.len() - 1
    }
}

pub struct Parser<'a, P: Paths> {
    s: &'a str,
    p: usize,
    paths: &'a P,
    pub ast: &'a mut Ast,
}

const PRIMS: [(&str, u32); 19] = [
    ("bool", ty::BOOL),
    ("char", ty::CHAR),
    ("str", ty::STR),
    ("i8", ty::INT0),
    ("i16", ty::INT0 + 1),
    ("i32", ty::INT0 + 2),
    ("i64", ty::INT0 + 3),
    ("i128", ty::INT0 + 4),
    ("isize", ty::INT0 + 5),
    ("u8", ty::UINT0),
    ("u16", ty::UINT0 + 1),
    ("u32", ty::UINT0 + 2),
    ("u64", ty::UINT0 + 3),
    ("u128", ty::UINT0 + 4),
    ("usize", ty::UINT0 + 5),
    ("f16", ty::FLOAT0),
    ("f32", ty::FLOAT0 + 1),
    ("f64", ty::FLOAT0 + 2),
    ("f128", ty::FLOAT0 + 3),
];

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
        if self.eat(t) { Ok(()) } else { Err(format!("expected `{t}` at `{}`", &self.rest()[..self.rest().len().min(30)])) }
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
                let n = self.rest().find(|c: char| !(c.is_alphanumeric() || c == '_' || c == '#' || c == '!')).unwrap_or(self.rest().len());
                if n == 0 {
                    break;
                }
                self.p += n;
            }
            if !self.eat("::") {
                break;
            }
        }
        if self.p == start { Err(format!("expected a path at `{}`", &self.rest()[..self.rest().len().min(30)])) } else { Ok(self.s[start..self.p].to_string()) }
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

    fn list(&mut self, close: &str) -> R<Vec<usize>> {
        let mut v = Vec::new();
        if self.eat(close) {
            return Ok(v);
        }
        loop {
            v.push(self.arg()?);
            if self.eat(", ") {
                continue;
            }
            self.expect(close)?;
            return Ok(v);
        }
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
        if r.starts_with("{closure") || r.starts_with("{async-closure") {
            return Ok(self.skip_braced("closure"));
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
            let item = self
                .paths
                .def(&format!("{principal_path}::{name}"))
                .or_else(|| (name == "Output").then(|| self.paths.def("core::ops::function::FnOnce::Output")).flatten());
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

impl Ast {
    pub fn is_unsupported(&self, i: usize) -> Option<&'static str> {
        self.nodes.get(i).and_then(|n| if let Node::Unsupported(w) = n { Some(*w) } else { None })
    }

    fn kids(&self, n: &Node) -> Vec<usize> {
        match n {
            Node::One(_, c) => vec![*c],
            Node::Array(a, b) => vec![*a, *b],
            Node::Tuple(v) | Node::Adt(_, v) | Node::FnDef(_, v) | Node::Proj(_, v) => v.clone(),
            Node::FnPtr(_, ins, out) => ins.iter().copied().chain([*out]).collect(),
            Node::Dyn { args, binds, .. } => args.iter().copied().chain(binds.iter().map(|b| b.1)).collect(),
            _ => vec![],
        }
    }

    /// Whether node `i` or anything below it is unsupported.
    pub fn bad(&self, i: usize, memo: &mut HashMap<usize, Option<&'static str>>) -> Option<&'static str> {
        if let Some(r) = memo.get(&i) {
            return *r;
        }
        let n = &self.nodes[i];
        let mut r = if let Node::Unsupported(w) = n { Some(*w) } else { None };
        if r.is_none() {
            for k in self.kids(n) {
                if let Some(w) = self.bad(k, memo) {
                    r = Some(w);
                    break;
                }
            }
        }
        memo.insert(i, r);
        r
    }

    /// Interns the given nodes (and everything below them), bottom-up in batches. `ids[i]` is the type id (or tagged
    /// const) of node `i`; nodes with unsupported parts keep `u32::MAX`.
    pub fn build(&self, m: &mut TyMaker<'_>, roots: &[usize]) -> Result<Vec<u32>, String> {
        let n = self.nodes.len();
        let mut memo = HashMap::new();
        let mut height = vec![u32::MAX; n];
        // heights over supported nodes (children have smaller indices than parents, except through the dedup index)
        fn h(a: &Ast, i: usize, height: &mut Vec<u32>, memo: &mut HashMap<usize, Option<&'static str>>) -> u32 {
            if height[i] != u32::MAX {
                return height[i];
            }
            if a.bad(i, memo).is_some() {
                height[i] = 0;
                return 0;
            }
            let k = a.kids(&a.nodes[i]);
            let v = k.iter().map(|&c| h(a, c, height, memo) + 1).max().unwrap_or(0);
            height[i] = v;
            v
        }
        let mut need = vec![false; n];
        fn mark(a: &Ast, i: usize, need: &mut Vec<bool>) {
            if need[i] {
                return;
            }
            need[i] = true;
            for k in a.kids(&a.nodes[i]) {
                mark(a, k, need);
            }
        }
        for &r in roots {
            if self.bad(r, &mut memo).is_none() {
                mark(self, r, &mut need);
            }
        }
        let mut maxh = 0;
        for i in 0..n {
            if need[i] {
                maxh = maxh.max(h(self, i, &mut height, &mut memo));
            }
        }
        let mut ids = vec![u32::MAX; n];
        for level in 0..=maxh {
            let todo: Vec<usize> = (0..n).filter(|&i| need[i] && height[i] == level).collect();
            // lists first
            let mut lists: Vec<Vec<u32>> = Vec::new();
            for &i in &todo {
                if let Some(l) = self.list_of(i, &ids) {
                    lists.push(l);
                }
            }
            let lids = m.lists(&lists)?;
            let mut li = 0;
            let mut reqs: Vec<[u32; 4]> = Vec::new();
            let mut slots: Vec<usize> = Vec::new();
            for &i in &todo {
                let own_list = self.list_of(i, &ids).map(|_| {
                    li += 1;
                    lids[li - 1]
                });
                match self.node_req(m, i, &ids, own_list)? {
                    Built::Id(v) => ids[i] = v,
                    Built::Req(r) => {
                        reqs.push(r);
                        slots.push(i);
                    }
                }
            }
            let res = m.types(&reqs)?;
            for (s, r) in slots.iter().zip(res) {
                ids[*s] = r;
            }
        }
        Ok(roots.iter().map(|&r| ids[r]).collect())
    }

    fn list_of(&self, i: usize, ids: &[u32]) -> Option<Vec<u32>> {
        let e = |v: &Vec<usize>| v.iter().map(|&c| ids[c]).collect::<Vec<u32>>();
        match &self.nodes[i] {
            Node::Tuple(v) if !v.is_empty() => Some(e(v)),
            Node::Adt(_, v) | Node::FnDef(_, v) | Node::Proj(_, v) => Some(e(v)),
            Node::FnPtr(h, ins, out) => {
                let mut l = vec![*h];
                l.extend(ins.iter().map(|&c| ids[c]));
                l.push(ids[*out]);
                Some(l)
            }
            Node::Dyn { principal, autos, args, binds } => {
                let mut l = vec![*principal, autos.len() as u32];
                l.extend(autos.iter().copied());
                l.push(args.len() as u32);
                l.extend(args.iter().map(|&c| ids[c]));
                l.push(binds.len() as u32);
                for (it, t) in binds {
                    l.push(*it);
                    l.push(ids[*t]);
                }
                Some(l)
            }
            _ => None,
        }
    }

    fn node_req(&self, m: &mut TyMaker<'_>, i: usize, ids: &[u32], list: Option<u32>) -> Result<Built, String> {
        use crate::interner::{inherited, own_flags};
        let v = m.view();
        let fl = |kind: u32, elems: &[u32]| own_flags(kind) | inherited(&v, elems);
        let elems = |v: &Vec<usize>| v.iter().map(|&c| ids[c]).collect::<Vec<u32>>();
        Ok(match &self.nodes[i] {
            Node::Leaf(t) => Built::Id(*t),
            Node::Const(val, is_bool) => {
                let t = if *is_bool { ty::BOOL } else { ty::UINT0 + 5 };
                let l = m.list(&[crate::consts::ck::VALUE, t, *val as u32, (*val >> 32) as u32])?;
                Built::Id(l | CONST_TAG)
            }
            Node::Unsupported(_) => Built::Id(u32::MAX),
            Node::One(kind, c) => Built::Req([*kind, ids[*c], 0, fl(*kind, &[ids[*c]])]),
            Node::Array(a, c) => {
                let cc = ids[*c];
                let b = if cc & CONST_TAG != 0 { cc & !CONST_TAG } else { 0 };
                Built::Req([tk::ARRAY, ids[*a], b, fl(tk::ARRAY, &[ids[*a]])])
            }
            Node::Tuple(vv) if vv.is_empty() => Built::Id(ty::UNIT),
            Node::Tuple(vv) => Built::Req([tk::TUPLE, list.unwrap(), 0, fl(tk::TUPLE, &elems(vv))]),
            Node::FnPtr(_, ins, out) => {
                let mut e = elems(ins);
                e.push(ids[*out]);
                Built::Req([tk::FN_PTR, list.unwrap(), 0, fl(tk::FN_PTR, &e)])
            }
            Node::Adt(d, vv) => Built::Req([tk::ADT, *d, list.unwrap(), fl(tk::ADT, &elems(vv))]),
            Node::Foreign(d) => Built::Req([tk::FOREIGN, *d, 0, 0]),
            Node::FnDef(d, vv) => Built::Req([tk::FN_DEF, *d, list.unwrap(), fl(tk::FN_DEF, &elems(vv))]),
            Node::Proj(it, vv) => Built::Req([tk::ALIAS_PROJ, *it, list.unwrap(), fl(tk::ALIAS_PROJ, &elems(vv))]),
            Node::Dyn { args, binds, .. } => {
                let mut e = elems(args);
                e.extend(binds.iter().map(|b| ids[b.1]));
                Built::Req([tk::DYN, list.unwrap(), 0, fl(tk::DYN, &e)])
            }
        })
    }
}

enum Built {
    Id(u32),
    Req([u32; 4]),
}
