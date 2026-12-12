//! `builtin # offset_of(Type, field.field..)` (what `mem::offset_of!` expands to). The parser keeps its arguments as an
//! unparsed delimiter group, so neither the resolver nor the checker (which types the node `usize`) saw the type: it
//! is read from the tokens here. The container is a non-generic struct or union named by a path whose last segment
//! is its name; with more than one segment the first must start its def path (`libc::sockaddr_un`); among several
//! candidates the one in the body's crate, then module, wins (else it is an error). Fields are named or tuple
//! indices, nested through `.`. `SUN_PATH_OFFSET` in `std::os::unix::net::addr` (every Unix socket address) was a
//! stub.

use crate::R;
use crate::expr::V;
use crate::fx::Fx;
use concorde_codegen::opcodes::TY_I64;
use concorde_resolve::consts::dk;
use concorde_ty::consts::tk;

impl Fx<'_, '_, '_> {
    pub fn offset_of_expr(&mut self, n: u32) -> R<V> {
        let toks = self.builtin_tokens(n).ok_or("offset_of without tokens")?;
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
        let ty_toks = &toks[open + 1..comma];
        if ty_toks.iter().any(|t| t == "<") {
            return Err("offset_of of a generic type".into());
        }
        // `::` comes as two `:` tokens; a macro fragment's invisible delimiters are empty tokens.
        let segs: Vec<&str> = ty_toks.iter().map(|s| s.as_str()).filter(|s| !matches!(*s, "::" | ":" | "")).collect();
        let def = self.offset_of_container(&segs)?;
        let mut t = self.cx.tcx().adt(def, &[]);
        let fields: Vec<&str> = toks[comma + 1..]
            .iter()
            .map(|s| s.as_str())
            .take_while(|s| *s != ")")
            .filter(|s| !matches!(*s, "." | "," | ""))
            .collect();
        if fields.is_empty() {
            return Err("offset_of: no field".into());
        }
        let mut off = 0u64;
        for name in fields {
            let tl = self.tl(t)?;
            let (fi, ft) = self.offset_of_field(t, name)?;
            off += self.field_off(&tl, 0, fi)? as u64;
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
        for t in lo..hi.min(lo + 256) {
            out.push(String::from_utf8_lossy(ex.src.text(*ex.toks.lo.get(t)?, *ex.toks.hi.get(t)?)).into_owned());
        }
        Some(out)
    }

    fn offset_of_container(&mut self, segs: &[&str]) -> R<u32> {
        let last = *segs.last().ok_or("offset_of: no type")?;
        let w = self.cx.w;
        let body_def = self.tb.def;
        let krate = self.cx.f.krate.get(body_def as usize).copied();
        let module = self.cx.f.module_of.get(body_def as usize).copied();
        let mut cands: Vec<u32> = (0..w.defs.len() as u32)
            .filter(|&d| matches!(w.kind(d), dk::STRUCT | dk::UNION) && w.gen_total[d as usize] == 0)
            .filter(|&d| self.cx.name_of(d) == last)
            .collect();
        if segs.len() > 1 && !matches!(segs[0], "crate" | "self" | "super" | "Self") {
            let pre = format!("{}::", segs[0]);
            cands.retain(|&d| self.cx.path(d).starts_with(&pre));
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
        match cands.as_slice() {
            [d] => Ok(*d),
            [] => Err(format!("offset_of: no struct {}", segs.join("::"))),
            _ => Err(format!("offset_of: {} names several structs", segs.join("::"))),
        }
    }

    /// The index and type of the field `name` (or tuple index) of the struct or union type `t`.
    fn offset_of_field(&mut self, t: u32, name: &str) -> R<(usize, u32)> {
        if self.cx.tkind(t) == tk::TUPLE {
            let i: usize = name.parse().map_err(|_| format!("offset_of: tuple field {name}"))?;
            let tys = self.field_tys(t, 0)?;
            return tys.get(i).map(|&ft| (i, ft)).ok_or_else(|| "offset_of: tuple field out of range".into());
        }
        let def = self.cx.ent(t)[1];
        let fields = self.cx.f.fields.get(&def).cloned().unwrap_or_default();
        let fi = match name.parse::<usize>() {
            Ok(i) if i < fields.len() => i,
            _ => fields
                .iter()
                .position(|&f| self.cx.name_of(f) == name)
                .ok_or_else(|| format!("offset_of: no field {name}"))?,
        };
        let tys = self.field_tys(t, 0)?;
        let ft = *tys.get(fi).ok_or("offset_of: field out of range")?;
        Ok((fi, ft))
    }
}
