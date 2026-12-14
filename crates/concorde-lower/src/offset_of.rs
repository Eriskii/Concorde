//! `builtin # offset_of(Type, field.field..)` (what `mem::offset_of!` expands to). The parser keeps its arguments as an
//! unparsed delimiter group, so neither the resolver nor the checker (which types the node `usize`) saw the type: it
//! is parsed from the tokens here and resolved by name. A path's last segment names a struct, union, enum, type alias
//! or (in `dyn`) trait; with more than one segment the first must start its def path (`libc::sockaddr_un`); among
//! several candidates the one in the body's crate, then module, wins (else it is an error). Generic arguments,
//! references, raw and fn pointers, tuples, arrays, slices, `str`, primitives and `dyn` of traits are understood
//! (`WideptrField<dyn Send>`, `Foo::<fn(&u32)>`, `((u8, u8), u8)`); a type alias is its type with the arguments put in.
//! Fields are named or tuple indices, nested through `.` (`0.1.1` is one float token: split); on an enum the first
//! names a variant (`Some.0`, offset_of_enum); `SUN_PATH_OFFSET` in `std::os::unix::net::addr` (every Unix socket
//! address) is one.

use crate::R;
use crate::expr::V;
use crate::fx::Fx;
use concorde_codegen::opcodes::TY_I64;
use concorde_layout::tycx::{AdtKind, Kind};
use concorde_resolve::consts::dk;
use concorde_ty::consts::{ck, tk, ty};

/// A cursor over the type's tokens.
struct Toks {
    t: Vec<String>,
    i: usize,
}

impl Toks {
    fn peek(&self) -> &str {
        self.t.get(self.i).map_or("", |s| s.as_str())
    }

    fn peek2(&self) -> &str {
        self.t.get(self.i + 1).map_or("", |s| s.as_str())
    }

    fn next(&mut self) -> String {
        let s = self.peek().to_string();
        self.i += 1;
        s
    }

    fn eat(&mut self, s: &str) -> bool {
        let hit = self.peek() == s;
        if hit {
            self.i += 1;
        }
        hit
    }

    fn expect(&mut self, s: &str) -> R<()> {
        if self.eat(s) { Ok(()) } else { Err(format!("offset_of: expected `{s}`, found `{}`", self.peek())) }
    }

    /// `::` (two `:` tokens, or one).
    fn eat_path_sep(&mut self) -> bool {
        if self.peek() == "::" {
            self.i += 1;
            return true;
        }
        if self.peek() == ":" && self.peek2() == ":" {
            self.i += 2;
            return true;
        }
        false
    }

    /// A lifetime (`'a`, or `'` then `a`).
    fn eat_lifetime(&mut self) -> bool {
        if self.peek() == "'" {
            self.i += 2;
            return true;
        }
        if self.peek().starts_with('\'') {
            self.i += 1;
            return true;
        }
        false
    }
}

impl Fx<'_, '_, '_> {
    pub fn offset_of_expr(&mut self, n: u32) -> R<V> {
        let raw = self.builtin_tokens(n).ok_or("offset_of without tokens")?;
        // A macro fragment's invisible delimiters are empty tokens; `>>` closes two argument lists.
        let mut toks: Vec<String> = vec![];
        for t in raw {
            match t.as_str() {
                "" => {}
                ">>" => toks.extend([">".to_string(), ">".to_string()]),
                ">>=" => toks.extend([">".to_string(), ">=".to_string()]),
                // (`->` may come as `-` and `>`.)
                ">" if toks.last().is_some_and(|l| l == "-") => *toks.last_mut().unwrap() = "->".to_string(),
                _ => toks.push(t),
            }
        }
        // `offset_of ( Type , f . g )`
        let open = toks.iter().position(|t| t == "(").ok_or("offset_of without arguments")?;
        let mut depth = 0i32;
        let mut comma = None;
        for (i, t) in toks.iter().enumerate().skip(open + 1) {
            match t.as_str() {
                "(" | "[" | "<" | "{" => depth += 1,
                ")" | "]" | ">" | "}" => depth -= 1,
                "," if depth == 0 => {
                    comma = Some(i);
                    break;
                }
                _ => {}
            }
        }
        let comma = comma.ok_or("offset_of: no field")?;
        let mut tp = Toks { t: toks[open + 1..comma].to_vec(), i: 0 };
        let mut t = self.offset_of_ty(&mut tp, 0)?;
        if tp.i != tp.t.len() {
            return Err(format!("offset_of: `{}` after the type", tp.peek()));
        }
        let fields: Vec<String> = toks[comma + 1..]
            .iter()
            .take_while(|s| *s != ")")
            .flat_map(|s| s.split('.').map(str::to_string).collect::<Vec<_>>())
            .filter(|s| !s.is_empty() && s != ",")
            .collect();
        if fields.is_empty() {
            return Err("offset_of: no field".into());
        }
        let mut off = 0u64;
        let mut it = fields.iter();
        while let Some(name) = it.next() {
            let tl = self.tl(t)?;
            // On an enum the name is a variant's, then its field's (offset_of_enum).
            let vi = match self.cx.kind_of(t) {
                Kind::Adt(a) if a.kind == AdtKind::Enum => {
                    let def = self.cx.ent(t)[1];
                    let vs = self.cx.f.variants.get(&def).cloned().unwrap_or_default();
                    let vi = vs
                        .iter()
                        .position(|&v| self.cx.name_str(v) == *name)
                        .ok_or_else(|| format!("offset_of: no variant {name}"))?;
                    let field = it.next().ok_or("offset_of: a variant without a field")?;
                    let (fi, ft) = self.offset_of_field(t, vi, field)?;
                    off += self.field_off(&tl, vi, fi)? as u64;
                    t = ft;
                    continue;
                }
                _ => 0,
            };
            let (fi, ft) = self.offset_of_field(t, vi, name)?;
            off += self.field_off(&tl, vi, fi)? as u64;
            t = ft;
        }
        Ok(V::Sc(self.konst(TY_I64, off), TY_I64))
    }

    /// The source tokens of node `n` (its expander node's range).
    fn builtin_tokens(&self, n: u32) -> Option<Vec<String>> {
        let ex = self.cx.prov.ex;
        let old = *self.tb.body.old.get(n as usize)? as usize;
        let (lo, hi) = (*ex.arena.tok_lo.get(old)? as usize, *ex.arena.tok_hi.get(old)? as usize);
        let mut out = vec![];
        for t in lo..hi.min(lo + 512) {
            out.push(String::from_utf8_lossy(ex.src.text(*ex.toks.lo.get(t)?, *ex.toks.hi.get(t)?)).into_owned());
        }
        Some(out)
    }

    /// A type written in tokens (the grammar of the module docs).
    fn offset_of_ty(&mut self, p: &mut Toks, depth: u32) -> R<u32> {
        if depth > 32 {
            return Err("offset_of: type nested too deep".into());
        }
        let d = depth + 1;
        match p.peek() {
            "&" | "&&" => {
                let double = p.next() == "&&";
                p.eat_lifetime();
                let m = p.eat("mut");
                let inner = self.offset_of_ty(p, d)?;
                let tcx = self.cx.tcx();
                let r = tcx.mk(if m { tk::REF_MUT } else { tk::REF }, inner, 0);
                Ok(if double { tcx.mk(tk::REF, r, 0) } else { r })
            }
            "*" => {
                p.next();
                let m = match p.next().as_str() {
                    "mut" => true,
                    "const" => false,
                    other => return Err(format!("offset_of: `*{other}`")),
                };
                let inner = self.offset_of_ty(p, d)?;
                Ok(self.cx.tcx().mk(if m { tk::PTR_MUT } else { tk::PTR_CONST }, inner, 0))
            }
            "(" => {
                p.next();
                let mut elems = vec![];
                let mut comma = false;
                while !p.eat(")") {
                    elems.push(self.offset_of_ty(p, d)?);
                    comma = p.eat(",");
                    if !comma && p.peek() != ")" {
                        return Err(format!("offset_of: `{}` in a tuple type", p.peek()));
                    }
                }
                Ok(match (elems.len(), comma) {
                    (0, _) => ty::UNIT,
                    (1, false) => elems[0],
                    _ => {
                        let tcx = self.cx.tcx();
                        let l = tcx.intern_list(&elems);
                        tcx.mk(tk::TUPLE, l, 0)
                    }
                })
            }
            "[" => {
                p.next();
                let elem = self.offset_of_ty(p, d)?;
                if p.eat("]") {
                    return Ok(self.cx.tcx().mk(tk::SLICE, elem, 0));
                }
                p.expect(";")?;
                let lit = p.next();
                let n: u64 = lit
                    .trim_end_matches("usize")
                    .replace('_', "")
                    .parse()
                    .map_err(|_| format!("offset_of: array length `{lit}`"))?;
                p.expect("]")?;
                let tcx = self.cx.tcx();
                let len = tcx.intern_list(&[ck::VALUE, ty::UINT0 + 5, n as u32, (n >> 32) as u32]);
                Ok(tcx.mk(tk::ARRAY, elem, len))
            }
            "fn" | "unsafe" | "extern" => {
                // (The ABI and `unsafe` do not change the pointer's layout.)
                while p.peek() != "fn" && !p.peek().is_empty() {
                    p.next();
                }
                p.expect("fn")?;
                p.expect("(")?;
                let mut ins = vec![];
                while !p.eat(")") {
                    ins.push(self.offset_of_ty(p, d)?);
                    if !p.eat(",") && p.peek() != ")" {
                        return Err(format!("offset_of: `{}` in a fn pointer type", p.peek()));
                    }
                }
                let out = if p.eat("->") { self.offset_of_ty(p, d)? } else { ty::UNIT };
                let mut l = vec![0];
                l.extend(ins);
                l.push(out);
                let tcx = self.cx.tcx();
                let lid = tcx.intern_list(&l);
                Ok(tcx.mk(tk::FN_PTR, lid, 0))
            }
            "dyn" => {
                p.next();
                let (mut principal, mut autos) = (u32::MAX, vec![]);
                loop {
                    if !p.eat_lifetime() {
                        let segs = self.offset_of_path(p, d)?;
                        let (def, _) = self.offset_of_def(&segs, &[dk::TRAIT])?;
                        if self.cx.w.flags(def) & concorde_ty::solve_cpu::consts::dyf::AUTO != 0 {
                            autos.push(def);
                        } else if principal == u32::MAX && segs.last().is_some_and(|s| s.1.is_empty()) {
                            principal = def;
                        } else {
                            return Err("offset_of: a `dyn` type with generic arguments".into());
                        }
                    }
                    if !p.eat("+") {
                        break;
                    }
                }
                autos.sort_unstable();
                autos.dedup();
                let mut l = vec![principal, autos.len() as u32];
                l.extend(&autos);
                l.extend([0, 0]);
                let tcx = self.cx.tcx();
                let lid = tcx.intern_list(&l);
                Ok(tcx.mk(tk::DYN, lid, 0))
            }
            "!" => {
                p.next();
                Ok(ty::NEVER)
            }
            _ => {
                let segs = self.offset_of_path(p, d)?;
                if let [(name, args)] = &segs[..]
                    && args.is_empty()
                {
                    if name == "Self" {
                        let mut cur = self.tb.def;
                        while cur != concorde_ty::consts::UNSET {
                            let kd = self.cx.w.kind(cur);
                            if kd == dk::IMPL {
                                let st = self.cx.w.ty_of[cur as usize];
                                return self.mono(st);
                            }
                            if kd == dk::TRAIT {
                                return self.args.first().copied().ok_or_else(|| "offset_of: Self without arg".into());
                            }
                            cur = self.cx.w.parent(cur);
                        }
                    }
                    if let Some(t) = prim(name) {
                        return Ok(t);
                    }
                    let mut cur = self.tb.def;
                    while cur != concorde_ty::consts::UNSET {
                        if let Some(pds) = self.cx.f.param_defs.get(&cur)
                            && let Some(&pd) =
                                pds.iter().find(|&&d| self.cx.w.kind(d) == dk::TY_PARAM && self.cx.name_str(d) == *name)
                            && let Some(&idx) = self.cx.f.param_index.get(&pd)
                            && let Some(&at) = self.args.get(idx as usize)
                        {
                            return Ok(at);
                        }
                        cur = self.cx.w.parent(cur);
                    }
                }
                let (def, args) = self.offset_of_def(&segs, &[dk::STRUCT, dk::UNION, dk::ENUM, dk::TY_ALIAS])?;
                let n = self.cx.w.gen_total[def as usize] as usize;
                if args.len() != n {
                    return Err(format!("offset_of: {} takes {n} generic arguments", self.cx.path(def)));
                }
                if self.cx.w.kind(def) == dk::TY_ALIAS {
                    let t = self.cx.w.ty_of[def as usize];
                    return self.cx.mono(t, &args);
                }
                Ok(self.cx.tcx().adt(def, &args))
            }
        }
    }

    /// `a::b::C<T>` (turbofish or not): each segment's name and generic arguments (lifetimes dropped).
    fn offset_of_path(&mut self, p: &mut Toks, depth: u32) -> R<Vec<(String, Vec<u32>)>> {
        p.eat_path_sep();
        let mut segs = vec![];
        loop {
            let name = p.next();
            if name.is_empty() || !name.starts_with(|c: char| c.is_alphabetic() || c == '_') {
                return Err(format!("offset_of: `{name}` in a path"));
            }
            let mut args = vec![];
            let turbofish = p.peek() == "::" || (p.peek() == ":" && p.peek2() == ":");
            let save = p.i;
            if turbofish {
                p.eat_path_sep();
            }
            if p.eat("<") {
                while !p.eat(">") {
                    if !p.eat_lifetime() {
                        args.push(self.offset_of_ty(p, depth + 1)?);
                    }
                    if !p.eat(",") && p.peek() != ">" {
                        return Err(format!("offset_of: `{}` in generic arguments", p.peek()));
                    }
                }
            } else if turbofish {
                p.i = save;
            }
            segs.push((name, args));
            if !p.eat_path_sep() {
                return Ok(segs);
            }
        }
    }

    /// The def a path names, among defs of the kinds `kinds`, and its generic arguments.
    fn offset_of_def(&mut self, segs: &[(String, Vec<u32>)], kinds: &[u32]) -> R<(u32, Vec<u32>)> {
        let names: Vec<&str> = segs.iter().map(|s| s.0.as_str()).collect();
        let last = *names.last().ok_or("offset_of: no type")?;
        let w = self.cx.w;
        let body_def = self.tb.def;
        let krate = self.cx.f.krate.get(body_def as usize).copied();
        let module = self.cx.f.module_of.get(body_def as usize).copied();
        let mut cands: Vec<u32> = (0..w.defs.len() as u32)
            .filter(|&d| kinds.contains(&w.kind(d)))
            .filter(|&d| self.cx.name_str(d) == last)
            .collect();
        if names.len() > 1 {
            // The written path starts the def's (`libc::sockaddr_un`; std's re-export core's and alloc's items) or
            // ends it (`inner::Pair` in the crate, `crate::inner::Pair`).
            let rest = names.iter().skip_while(|n| matches!(**n, "crate" | "self" | "super" | "Self")).copied();
            let tail = format!("::{}", rest.collect::<Vec<_>>().join("::"));
            let pre = format!("{}::", names[0]);
            let alt = match names[0] {
                "std" => vec!["core::".to_string(), "alloc::".to_string()],
                _ => vec![],
            };
            cands.retain(|&d| {
                let p = self.cx.path(d);
                p.ends_with(&tail) || p.starts_with(&pre) || alt.iter().any(|a| p.starts_with(a))
            });
        }
        if cands.len() > 1 {
            let same: Vec<u32> =
                cands.iter().copied().filter(|&d| self.cx.f.krate.get(d as usize).copied() == krate).collect();
            if !same.is_empty() {
                cands = same;
            }
        }
        if cands.len() > 1 {
            let same: Vec<u32> =
                cands.iter().copied().filter(|&d| self.cx.f.module_of.get(d as usize).copied() == module).collect();
            if !same.is_empty() {
                cands = same;
            }
        }
        // A name the prelude brings (`Option`, `Result`, `Vec`, `String`, `Box`): its item over the aliases of that
        // name (`io::Result`, `fmt::Result`).
        if cands.len() > 1 && names.len() == 1 {
            const PRELUDE: &[&str] =
                &["core::option::", "core::result::", "alloc::vec::", "alloc::string::", "alloc::boxed::"];
            let pre: Vec<u32> = cands
                .iter()
                .copied()
                .filter(|&d| {
                    let p = self.cx.path(d);
                    PRELUDE.iter().any(|m| p.strip_prefix(m).is_some_and(|r| !r.contains("::")))
                })
                .collect();
            if pre.len() == 1 {
                cands = pre;
            }
        }
        let def = match cands.as_slice() {
            [d] => *d,
            [] => return Err(format!("offset_of: no type {}", names.join("::"))),
            _ => return Err(format!("offset_of: {} names several types", names.join("::"))),
        };
        let args = segs.iter().rev().find(|s| !s.1.is_empty()).map(|s| s.1.clone()).unwrap_or_default();
        Ok((def, args))
    }

    /// The index and type of the field `name` (or tuple index) of variant `vi` of the struct, union, enum or tuple
    /// type `t`.
    fn offset_of_field(&mut self, t: u32, vi: usize, name: &str) -> R<(usize, u32)> {
        if self.cx.tkind(t) == tk::TUPLE {
            let i: usize = name.parse().map_err(|_| format!("offset_of: tuple field {name}"))?;
            let tys = self.field_tys(t, 0)?;
            return tys.get(i).map(|&ft| (i, ft)).ok_or_else(|| "offset_of: tuple field out of range".into());
        }
        if self.cx.tkind(t) != tk::ADT {
            return Err(format!("offset_of: a field of {}", self.cx.show(t)));
        }
        let def = self.cx.ent(t)[1];
        let owner = match self.cx.f.variants.get(&def) {
            Some(vs) if self.cx.w.kind(def) == dk::ENUM => *vs.get(vi).ok_or("offset_of: variant out of range")?,
            _ => def,
        };
        let fields = self.cx.f.fields.get(&owner).cloned().unwrap_or_default();
        let fi = match name.parse::<usize>() {
            Ok(i) if i < fields.len() => i,
            _ => fields
                .iter()
                .position(|&f| self.cx.name_str(f) == name)
                .ok_or_else(|| format!("offset_of: no field {name}"))?,
        };
        let tys = self.field_tys(t, vi)?;
        let ft = *tys.get(fi).ok_or("offset_of: field out of range")?;
        Ok((fi, ft))
    }
}

/// A primitive type by name.
fn prim(name: &str) -> Option<u32> {
    let ints = ["i8", "i16", "i32", "i64", "i128", "isize"];
    let uints = ["u8", "u16", "u32", "u64", "u128", "usize"];
    let floats = ["f16", "f32", "f64", "f128"];
    if let Some(i) = ints.iter().position(|&x| x == name) {
        return Some(ty::INT0 + i as u32);
    }
    if let Some(i) = uints.iter().position(|&x| x == name) {
        return Some(ty::UINT0 + i as u32);
    }
    if let Some(i) = floats.iter().position(|&x| x == name) {
        return Some(ty::FLOAT0 + i as u32);
    }
    match name {
        "bool" => Some(ty::BOOL),
        "char" => Some(ty::CHAR),
        "str" => Some(ty::STR),
        _ => None,
    }
}
