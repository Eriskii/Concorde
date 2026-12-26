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
    fn peek(&self) -> &str { self.t.get(self.i).map_or("", String::as_str) }
    fn peek2(&self) -> &str { self.t.get(self.i + 1).map_or("", String::as_str) }
    fn next(&mut self) -> String {
        let s = self.peek().to_string();
        self.i += 1;
        s
    }
    fn eat(&mut self, s: &str) -> bool {
        let hit = self.peek() == s;
        self.i += hit as usize;
        hit
    }
    fn expect(&mut self, s: &str) -> R<()> {
        if self.eat(s) { Ok(()) } else { Err(format!("offset_of: expected `{s}`, found `{}`", self.peek())) }
    }
    fn eat_path_sep(&mut self) -> bool {
        let n = if self.peek() == "::" { 1 } else if self.peek() == ":" && self.peek2() == ":" { 2 } else { 0 };
        self.i += n;
        n > 0
    }
    fn eat_lifetime(&mut self) -> bool {
        let n = if self.peek() == "'" { 2 } else if self.peek().starts_with('\'') { 1 } else { 0 };
        self.i += n;
        n > 0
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
            let (vi, fname) = match self.cx.kind_of(t) {
                Kind::Adt(a) if a.kind == AdtKind::Enum => {
                    let def = self.cx.ent(t)[1];
                    let vs = self.cx.f.variants.get(&def).cloned().unwrap_or_default();
                    let vi = vs
                        .iter()
                        .position(|&v| self.cx.name_str(v) == *name)
                        .ok_or_else(|| format!("offset_of: no variant {name}"))?;
                    (vi, it.next().ok_or("offset_of: a variant without a field")?)
                }
                _ => (0, name),
            };
            let (fi, ft) = self.offset_of_field(t, vi, fname)?;
            off += self.field_off(&tl, vi, fi)? as u64;
            t = ft;
        }
        Ok(V::Sc(self.konst(TY_I64, off), TY_I64))
    }

    /// The source tokens of node `n` (its expander node's range).
    fn builtin_tokens(&self, n: u32) -> Option<Vec<String>> {
        let ex = self.cx.prov.as_ref()?.ex;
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
                        let (leading_root, segs) = self.offset_of_path(p, d)?;
                        let (def, _) = self.offset_of_def(leading_root, &segs, &[dk::TRAIT])?;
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
                let (leading_root, segs) = self.offset_of_path(p, d)?;
                if !leading_root
                    && let [(name, args)] = &segs[..]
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
                let (def, args) =
                    self.offset_of_def(leading_root, &segs, &[dk::STRUCT, dk::UNION, dk::ENUM, dk::TY_ALIAS])?;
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

    /// `a::b::C<T>` (turbofish or not): `(leading_::, [(seg, generic_args), ..])` (lifetimes dropped).
    fn offset_of_path(&mut self, p: &mut Toks, depth: u32) -> R<(bool, Vec<(String, Vec<u32>)>)> {
        let leading_root = p.eat_path_sep();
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
                return Ok((leading_root, segs));
            }
        }
    }

    /// Resolves `names` directly in `body_def`'s module scope via the finalized resolver tables (`query_cpu`, lock-free
    /// CPU twin, zero GPU calls): handles `use` imports, renamed imports, globs, and multi-version crates exactly.
    fn offset_of_resolve_in_scope(&self, leading_root: bool, names: &[&str], kinds: &[u32]) -> Option<u32> {
        use concorde_resolve::consts::{NONE, NS_TYPE, res, seg};
        use concorde_resolve::query::Query;
        let body_def = self.tb.def;
        let prov = self.cx.prov.as_ref()?;
        let scope = prov.dump.defs.get(body_def as usize)?.module;
        if scope == NONE {
            return None;
        }
        let mut q_segs = Vec::with_capacity(names.len() + usize::from(leading_root));
        if leading_root {
            q_segs.push(seg::ROOT);
        }
        for &s in names {
            let w = match s {
                "crate" => seg::CRATE,
                "self" => seg::SELF_MOD,
                "super" => seg::SUPER,
                "Self" => seg::SELF_TY,
                _ => self.cx.f.syms.iter().position(|x| x == s)? as u32,
            };
            q_segs.push(w);
        }
        let arena = prov.refs.corpus.input().arena;
        let out = prov.refs.resolved.query_cpu(
            &arena,
            &[Query { segs: q_segs, scope, def: body_def, ns: NS_TYPE }],
        );
        let qr = out.first()?;
        if qr.rest != 0 || res::class(qr.res) != res::DEF {
            return None;
        }
        let d = res::payload(qr.res);
        kinds.contains(&self.cx.w.kind(d)).then_some(d)
    }

    /// The def a path names, among defs of the kinds `kinds`, and its generic arguments.
    fn offset_of_def(&mut self, leading_root: bool, segs: &[(String, Vec<u32>)], kinds: &[u32]) -> R<(u32, Vec<u32>)> {
        let names: Vec<&str> = segs.iter().map(|s| s.0.as_str()).collect();
        let args = segs.iter().rev().find(|s| !s.1.is_empty()).map(|s| s.1.clone()).unwrap_or_default();
        if let Some(d) = self.offset_of_resolve_in_scope(leading_root, &names, kinds) {
            return Ok((d, args));
        }
        let last = *names.last().ok_or("offset_of: no type")?;
        let w = self.cx.w;
        let specs = &self.cx.need_prov("offset_of_def")?.refs.corpus.specs;
        let body_def = self.tb.def;
        let krate = self.cx.f.krate.get(body_def as usize).copied();
        let module = self.cx.f.module_of.get(body_def as usize).copied();
        let mut cands: Vec<u32> = (0..w.defs.len() as u32)
            .filter(|&d| kinds.contains(&w.kind(d)))
            .filter(|&d| self.cx.name_str(d) == last)
            .collect();
        let narrow = |cands: &mut Vec<u32>, keep: &dyn Fn(u32) -> bool| {
            if cands.len() > 1 {
                let same: Vec<u32> = cands.iter().copied().filter(|&d| keep(d)).collect();
                if !same.is_empty() {
                    *cands = same;
                }
            }
        };
        let mut target_krates: Vec<u32> = vec![];
        if names.len() > 1 {
            // Resolve leading crate qualifier (`crate`/`self`/`super`, extern dep name in `specs[krate].deps`,
            // or the body's own crate name) so multi-version dependencies (e.g. two `object` versions in Cargo)
            // and renamed extern crates disambiguate cleanly.
            let is_rel_kw = matches!(names[0], "crate" | "self" | "super" | "Self");
            if is_rel_kw {
                if let Some(bk) = krate {
                    target_krates.push(bk);
                }
            } else if let Some(bk) = krate
                && let Some(spec) = specs.get(bk as usize)
            {
                for &(ref ext, dep_idx) in &spec.deps {
                    if ext == names[0] {
                        target_krates.push(dep_idx as u32);
                        if names[0] == "std"
                            && let Some(std_spec) = specs.get(dep_idx)
                        {
                            for &(ref sub_ext, sub_idx) in &std_spec.deps {
                                if matches!(sub_ext.as_str(), "core" | "alloc") {
                                    target_krates.push(sub_idx as u32);
                                }
                            }
                        }
                    }
                }
                if target_krates.is_empty() && spec.name == names[0] {
                    target_krates.push(bk);
                }
            }
            let dep_crate_name = if !is_rel_kw && target_krates.len() == 1 {
                specs.get(target_krates[0] as usize).map(|s| s.name.as_str()).filter(|&n| n != names[0])
            } else {
                None
            };
            let rel: Vec<&str> =
                names.iter().skip_while(|n| matches!(**n, "crate" | "self" | "super" | "Self")).copied().collect();
            let rel_str = rel.join("::");
            let mod_segs = &rel[..rel.len().saturating_sub(1)];
            let tail = format!("::{rel_str}");
            let full = names.join("::");
            let pre = format!("{}::", names[0]);
            let dep_rest = names[1..].join("::");
            let dep_full = dep_crate_name.map(|n| format!("{n}::{dep_rest}"));
            let dep_tail = dep_crate_name.map(|_| format!("::{dep_rest}"));
            let dep_pre = dep_crate_name.map(|n| format!("{n}::"));
            let alt: Vec<String> = match names[0] {
                "std" => vec!["core::".to_string(), "alloc::".to_string()],
                _ => vec![],
            };
            cands.retain(|&d| {
                let p = self.cx.path_str(d);
                let in_target = self.cx.f.krate.get(d as usize).is_some_and(|dk| target_krates.contains(dk));
                in_target
                    || p == full
                    || p.ends_with(&tail)
                    || p.starts_with(&pre)
                    || dep_pre.as_deref().is_some_and(|dp| p.starts_with(dp))
                    || alt.iter().any(|a| p.starts_with(a))
                    || (!mod_segs.is_empty() && path_has_mod_segs(p, mod_segs))
            });
            if !target_krates.is_empty() {
                narrow(&mut cands, &|d| {
                    self.cx.f.krate.get(d as usize).is_some_and(|dk| target_krates.contains(dk))
                });
            }
            if matches!(names[0], "self" | "super")
                && let Some(mut anc) = module
            {
                let n_supers = names.iter().take_while(|&&n| n == "super").count();
                for _ in 0..n_supers {
                    let par = w.parent(anc);
                    if par == concorde_ty::consts::NONE {
                        break;
                    }
                    anc = par;
                }
                narrow(&mut cands, &|d| def_under_mod(w, d, anc));
            }
            // Narrow by path specificity: exact full path -> exact suffix -> module prefix -> intermediate segments.
            narrow(&mut cands, &|d| {
                let p = self.cx.path_str(d);
                p == full
                    || dep_full.as_deref() == Some(p)
                    || (names[0] == "std"
                        && (p.strip_prefix("core::") == Some(dep_rest.as_str())
                            || p.strip_prefix("alloc::") == Some(dep_rest.as_str())))
            });
            narrow(&mut cands, &|d| {
                let p = self.cx.path_str(d);
                p == rel_str
                    || p.ends_with(&tail)
                    || dep_tail.as_deref().is_some_and(|dt| p.ends_with(dt))
            });
            if names.len() >= 3 {
                let mod_pre = format!("{}::", names[..names.len() - 1].join("::"));
                let dep_mod_pre = dep_crate_name.map(|n| format!("{n}::{}::", names[1..names.len() - 1].join("::")));
                let std_mod_tail = (names[0] == "std").then(|| format!("{}::", names[1..names.len() - 1].join("::")));
                narrow(&mut cands, &|d| {
                    let p = self.cx.path_str(d);
                    p.starts_with(&mod_pre)
                        || dep_mod_pre.as_deref().is_some_and(|mp| p.starts_with(mp))
                        || std_mod_tail.as_deref().is_some_and(|mt| {
                            p.strip_prefix("core::").is_some_and(|r| r.starts_with(mt))
                                || p.strip_prefix("alloc::").is_some_and(|r| r.starts_with(mt))
                        })
                });
            }
            if !mod_segs.is_empty() {
                narrow(&mut cands, &|d| path_has_mod_segs(self.cx.path_str(d), mod_segs));
            }
        }
        if target_krates.is_empty() {
            narrow(&mut cands, &|d| self.cx.f.krate.get(d as usize).copied() == krate);
            narrow(&mut cands, &|d| self.cx.f.module_of.get(d as usize).copied() == module);
            if !leading_root && names.len() == 1 && cands.len() > 1 {
                narrow_by_lexical_ancestors(&mut cands, body_def, |d| w.parent(d));
            }
        }
        if cands.len() > 1
            && let Some(bk) = krate
        {
            let reach = reachable_krates(specs, bk);
            narrow(&mut cands, &|d| {
                self.cx.f.krate.get(d as usize).is_some_and(|&dk| reach.get(dk as usize).copied().unwrap_or(false))
            });
        }
        // Prelude items (`Option`, `Result`, `Vec`, `String`, `Box`) win over same-named aliases.
        if cands.len() > 1 && names.len() == 1 {
            const PRELUDE: &[&str] =
                &["core::option::", "core::result::", "alloc::vec::", "alloc::string::", "alloc::boxed::"];
            let pre: Vec<u32> = cands
                .iter()
                .copied()
                .filter(|&d| {
                    let p = self.cx.path_str(d);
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

/// Whether every segment in `mod_segs` appears as an exact `::`-delimited component of `path` in order.
fn path_has_mod_segs(path: &str, mod_segs: &[&str]) -> bool {
    let mut it = path.split("::");
    for &want in mod_segs {
        if !it.any(|s| s == want) {
            return false;
        }
    }
    true
}

/// Wave 122: Disambiguates local types in `offset_of!(Foo, ...)` (e.g. `fn const_offset() { struct Foo {..};
/// const X: usize = offset_of!(Foo, a); }` when sibling functions in the same module also define a local `struct Foo`)
/// by walking `body_def`'s enclosing `parent` chain and picking the innermost ancestor that directly owns a candidate.
fn narrow_by_lexical_ancestors(cands: &mut Vec<u32>, body_def: u32, parent_of: impl Fn(u32) -> u32) {
    let mut anc = body_def;
    for _ in 0..64 {
        if anc == concorde_ty::consts::NONE || anc == concorde_ty::consts::UNSET || cands.len() <= 1 {
            break;
        }
        let direct: Vec<u32> = cands.iter().copied().filter(|&d| parent_of(d) == anc).collect();
        if !direct.is_empty() {
            *cands = direct;
            break;
        }
        let next = parent_of(anc);
        if next == anc {
            break;
        }
        anc = next;
    }
}

/// Whether `def` is defined directly or transitively under ancestor module `anc`.
fn def_under_mod(w: &concorde_ty::solve_cpu::World, mut def: u32, anc: u32) -> bool {
    while def != concorde_ty::consts::NONE {
        let p = w.parent(def);
        if p == anc {
            return true;
        }
        def = p;
    }
    false
}

/// Bitset of crate indices transitively reachable from `start` through `specs[..].deps`.
fn reachable_krates(specs: &[concorde_resolve::harness::CrateSpec], start: u32) -> Vec<bool> {
    let mut seen = vec![false; specs.len()];
    let s = start as usize;
    if s >= seen.len() {
        return seen;
    }
    seen[s] = true;
    let mut stack = vec![s];
    while let Some(k) = stack.pop() {
        for &(_, dep) in &specs[k].deps {
            if dep < seen.len() && !seen[dep] {
                seen[dep] = true;
                stack.push(dep);
            }
        }
    }
    seen
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn offset_of_path_mod_segs_and_reachable_krates() {
        assert!(path_has_mod_segs("object::xcoff::AuxHeader64", &["object", "xcoff"]));
        assert!(path_has_mod_segs("object::xcoff::file::AuxHeader64", &["object", "xcoff"]));
        assert!(!path_has_mod_segs("object::coff::AuxHeader64", &["object", "xcoff"]));
        assert!(!path_has_mod_segs("object::read::pe::AuxHeader64", &["object", "xcoff"]));
        assert!(!path_has_mod_segs("xcoff::object::AuxHeader64", &["object", "xcoff"]));

        let mk = |name: &str, deps: Vec<(&str, usize)>| concorde_resolve::harness::CrateSpec {
            name: name.into(),
            root: std::path::PathBuf::new(),
            edition: 2021,
            deps: deps.into_iter().map(|(s, i)| (s.into(), i)).collect(),
            features: vec![],
            cfgs: vec![],
            debug_assertions: false,
            no_core: false,
            no_std: false,
        };
        // Crate 0 (`ar_archive_writer`) depends on crate 1 (`object` 0.37), NOT crate 2 (`object` 0.36).
        let specs = vec![mk("ar_archive_writer", vec![("object", 1)]), mk("object", vec![]), mk("object", vec![])];
        assert_eq!(reachable_krates(&specs, 0), vec![true, true, false]);
    }

    #[test]
    fn offset_of_narrows_local_types_by_enclosing_lexical_ancestor() {
        // Tree:
        //   0 = mod tests (parent = NONE)
        //   1 = fn test_other (parent = 0) -> 2 = local `struct Foo` (parent = 1)
        //   3 = fn const_offset (parent = 0) -> 4 = local `struct Foo` (parent = 3), 5 = anon `const X` (parent = 3)
        //   6 = mod-level `struct Foo` (parent = 0)
        //   7 = fn uses_mod_foo (parent = 0) -> 8 = anon `const Y` (parent = 7)
        let none = concorde_ty::consts::NONE;
        let parents = [none, 0, 1, 0, 3, 3, 0, 0, 7];
        let parent_of = |d: u32| parents[d as usize];

        // Inside `const X` (5) inside `fn const_offset` (3): local `Foo` (4) beats sibling `Foo` (2) and mod `Foo` (6)!
        let mut cands = vec![2, 4, 6];
        narrow_by_lexical_ancestors(&mut cands, 5, parent_of);
        assert_eq!(cands, vec![4]);

        // Inside `const Y` (8) inside `fn uses_mod_foo` (7): mod-level `Foo` (6) beats sibling local `Foo`s (2, 4)!
        let mut cands2 = vec![2, 4, 6];
        narrow_by_lexical_ancestors(&mut cands2, 8, parent_of);
        assert_eq!(cands2, vec![6]);
    }
}
