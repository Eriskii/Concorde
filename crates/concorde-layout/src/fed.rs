//! `FedCx`: a type provider that reads types and definitions from the oracle's `layout` records. Field types come
//! from rustc (substituted and normalized), so this tests the layout algorithm alone, independent of how well the
//! front end lowers and normalizes std's types (macro-made ADTs included).

use crate::abi::*;
use crate::repr::Repr;
use crate::tycx::*;
use concorde_ty::solve_cpu::tcx::FxMap;
use std::rc::Rc;

/// One `layout` record: its fields by name.
#[derive(Clone, Debug, Default)]
pub struct Rec {
    pub fields: FxMap<String, String>,
}

impl Rec {
    pub fn get(&self, k: &str) -> &str {
        self.fields.get(k).map(|s| s.as_str()).unwrap_or("-")
    }
}

/// Parses `layout` lines (`layout TAB key TAB name=value ...`) into `key -> record`.
pub fn parse_records(text: &str) -> FxMap<String, Rec> {
    let mut m = FxMap::default();
    for line in text.lines() {
        let mut it = line.split('\t');
        if it.next() != Some("layout") {
            continue;
        }
        let Some(key) = it.next() else { continue };
        let fields = it.filter_map(|f| f.split_once('=')).map(|(a, b)| (a.to_string(), b.to_string())).collect();
        m.insert(key.to_string(), Rec { fields });
    }
    m
}

/// A type: an index into the table of type texts.
#[derive(Copy, Clone, PartialEq, Eq, Hash, Debug)]
pub struct FTy(u32);

pub struct FedCx<'r> {
    recs: &'r FxMap<String, Rec>,
    texts: Vec<String>,
    ids: FxMap<String, u32>,
    adts: FxMap<u32, Rc<Adt<FTy>>>,
}

impl<'r> FedCx<'r> {
    pub fn new(recs: &'r FxMap<String, Rec>) -> Self {
        FedCx { recs, texts: Vec::new(), ids: FxMap::default(), adts: FxMap::default() }
    }

    pub fn ty(&mut self, text: &str) -> FTy {
        if let Some(&i) = self.ids.get(text) {
            return FTy(i);
        }
        let i = self.texts.len() as u32;
        self.texts.push(text.to_string());
        self.ids.insert(text.to_string(), i);
        FTy(i)
    }

    fn list(&mut self, items: &[&str]) -> Vec<FTy> {
        items.iter().map(|s| self.ty(s)).collect()
    }

    fn adt(&mut self, id: FTy, text: &str) -> Kind<FTy> {
        if let Some(a) = self.adts.get(&id.0) {
            return Kind::Adt(a.clone());
        }
        let Some(rec) = self.recs.get(text) else { return Kind::Bad(format!("no record for `{text}`")) };
        let kind = match rec.get("adt") {
            "struct" => AdtKind::Struct,
            "enum" => AdtKind::Enum,
            "union" => AdtKind::Union,
            _ => return Kind::Bad(format!("`{text}` is not an ADT record")),
        };
        let mut variants = Vec::new();
        for i in 0.. {
            let Some(v) = rec.fields.get(&format!("vt{i}")) else { break };
            variants.push(if v == "-" { vec![] } else { v.split(" | ").map(|s| self.ty(s)).collect() });
        }
        let discrs = rec.get("discr").split(',').filter_map(|d| d.parse().ok()).collect();
        let a = Rc::new(Adt {
            kind,
            repr: parse_repr(rec.get("repr")),
            variants,
            discrs,
            maybe_unsized: rec.get("maybe_unsized") == "true",
            special_no_niche: rec.get("special") == "true",
        });
        self.adts.insert(id.0, a.clone());
        Kind::Adt(a)
    }
}

pub fn parse_repr(s: &str) -> Repr {
    let mut r = Repr::default();
    for p in s.split(',').filter(|p| *p != "-") {
        let num = |p: &str| p.split(['(', ')']).nth(1).and_then(|n| n.parse().ok());
        match p {
            "C" => r.c = true,
            "transparent" => r.transparent = true,
            "simd" => r.simd = true,
            "linear" => r.linear = true,
            "scalable" => r.scalable = true,
            "isize" => r.int = Some(IntegerType::Pointer(true)),
            "usize" => r.int = Some(IntegerType::Pointer(false)),
            _ if p.starts_with("packed") => r.pack = num(p),
            _ if p.starts_with("align") => r.align = num(p),
            _ => {
                let signed = p.starts_with('i');
                if let Some(i) = p[1..].parse::<u64>().ok().and_then(|b| Integer::from_size(b / 8)) {
                    r.int = Some(IntegerType::Fixed(i, signed));
                }
            }
        }
    }
    r
}

/// Splits `a, b, c` at top-level `, ` (ignoring those inside `<>`, `()`, `[]`, `{}`; `->` is not a bracket).
pub fn split_top(s: &str) -> Vec<&str> {
    let (mut depth, mut start, mut out) = (0i32, 0usize, Vec::new());
    let b = s.as_bytes();
    let mut i = 0;
    while i < b.len() {
        match b[i] {
            b'<' | b'(' | b'[' | b'{' => depth += 1,
            b'>' if i > 0 && b[i - 1] == b'-' => {}
            b'>' | b')' | b']' | b'}' => depth -= 1,
            b',' if depth == 0 && b.get(i + 1) == Some(&b' ') => {
                out.push(&s[start..i]);
                start = i + 2;
            }
            _ => {}
        }
        i += 1;
    }
    if start < s.len() {
        out.push(&s[start..]);
    }
    out
}

fn prim(s: &str) -> Option<Kind<FTy>> {
    use Integer::*;
    let int = |i, signed| Some(Kind::Int(i, signed));
    match s {
        "bool" => Some(Kind::Bool),
        "char" => Some(Kind::Char),
        "str" => Some(Kind::Str),
        "!" => Some(Kind::Never),
        "i8" => int(I8, true),
        "i16" => int(I16, true),
        "i32" => int(I32, true),
        "i64" | "isize" => int(I64, true),
        "i128" => int(I128, true),
        "u8" => int(I8, false),
        "u16" => int(I16, false),
        "u32" => int(I32, false),
        "u64" | "usize" => int(I64, false),
        "u128" => int(I128, false),
        "f16" => Some(Kind::Float(Float::F16)),
        "f32" => Some(Kind::Float(Float::F32)),
        "f64" => Some(Kind::Float(Float::F64)),
        "f128" => Some(Kind::Float(Float::F128)),
        _ => None,
    }
}

impl TyCx for FedCx<'_> {
    type Ty = FTy;

    fn text(&mut self, t: FTy) -> String {
        self.texts[t.0 as usize].clone()
    }

    fn kind(&mut self, t: FTy) -> Kind<FTy> {
        let text = self.texts[t.0 as usize].clone();
        let s = text.as_str();
        if let Some(k) = prim(s) {
            return k;
        }
        if let Some(r) = s.strip_prefix("&mut ").or_else(|| s.strip_prefix('&')) {
            return Kind::Ref(self.ty(r));
        }
        if let Some(r) = s.strip_prefix("*const ").or_else(|| s.strip_prefix("*mut ")) {
            return Kind::RawPtr(self.ty(r));
        }
        if let Some(inner) = s.strip_prefix('(').and_then(|r| r.strip_suffix(')')) {
            let inner = inner.strip_suffix(',').unwrap_or(inner);
            let items = split_top(inner);
            return Kind::Tuple(self.list(&items));
        }
        if let Some(inner) = s.strip_prefix('[').and_then(|r| r.strip_suffix(']')) {
            let parts = split_top_semi(inner);
            return match parts.as_slice() {
                [e] => Kind::Slice(self.ty(e)),
                [e, n] => Kind::Array(self.ty(e), n.parse().ok()),
                _ => Kind::Bad(format!("array type `{s}`")),
            };
        }
        if s.starts_with("fn(") || s.starts_with("unsafe ") || s.starts_with("extern ") {
            return Kind::FnPtr;
        }
        if s.starts_with("{fn ") {
            return Kind::FnDef;
        }
        if s.starts_with("dyn ") {
            return Kind::Dyn;
        }
        if let Some(rest) = s.strip_prefix("{pattern ") {
            let rest = rest.strip_suffix('}').unwrap_or(rest);
            if let Some((base, range)) = rest.rsplit_once(" is ")
                && let Some((a, b)) = range.split_once("..=")
                && let (Ok(start), Ok(end)) = (a.parse(), b.parse())
            {
                return Kind::Pat(self.ty(base), WrappingRange { start, end });
            }
            return Kind::Bad(format!("pattern type `{s}`"));
        }
        if s.starts_with("{closure ") {
            let Some(rec) = self.recs.get(s) else { return Kind::Bad(format!("no record for `{s}`")) };
            let up = rec.get("upvars").to_string();
            let Some(inner) = up.strip_prefix('(').and_then(|r| r.strip_suffix(')')) else {
                return Kind::Bad(format!("closure upvars `{up}`"));
            };
            let items = split_top(inner.strip_suffix(',').unwrap_or(inner));
            return Kind::Closure(self.list(&items));
        }
        if s.starts_with('{') || s.starts_with('<') || s == "_" {
            return Kind::Bad(format!("type `{s}`"));
        }
        match self.recs.get(s) {
            Some(r) if r.fields.contains_key("adt") => self.adt(t, s),
            Some(_) => Kind::Foreign,
            None => Kind::Bad(format!("no record for `{s}`")),
        }
    }
}

fn split_top_semi(s: &str) -> Vec<&str> {
    let (mut depth, mut out, mut start) = (0i32, Vec::new(), 0usize);
    let b = s.as_bytes();
    for i in 0..b.len() {
        match b[i] {
            b'<' | b'(' | b'[' | b'{' => depth += 1,
            b'>' if i > 0 && b[i - 1] == b'-' => {}
            b'>' | b')' | b']' | b'}' => depth -= 1,
            b';' if depth == 0 && b.get(i + 1) == Some(&b' ') => {
                out.push(&s[start..i]);
                start = i + 2;
            }
            _ => {}
        }
    }
    out.push(&s[start..]);
    out
}
