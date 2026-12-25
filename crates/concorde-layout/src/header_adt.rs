//! The ADT table of the header mode: for every struct, enum and union of the header arena, its kind, `repr`, the
//! generic types of its fields (T1's `type_of`) and discriminants, read from the arena and T1's tables.

use crate::abi::*;
use crate::repr::Repr;
use crate::tycx::AdtKind;
use concorde_resolve::consts::dk;
use concorde_syntax::ast;
use concorde_ty::consts::NONE;
use concorde_ty::dump::{Dump, pattern, repr};
use concorde_ty::solve_cpu::World;
use concorde_ty::solve_cpu::tcx::FxMap;

/// A field: its generic type, or a pattern type over a generic base (a field written as `pattern_type!(..)`, whose
/// base the header lowering gives and whose range `concorde_ty::dump::pattern` reads; and the std types of
/// `known.rs`).
#[derive(Copy, Clone, Debug)]
pub enum Field {
    Ty(u32),
    /// Base type (generic), and the valid range: `end == None` means "all ones for the base's size".
    Pat {
        base: u32,
        start: u128,
        end: Option<u128>,
    },
}

#[derive(Clone, Debug)]
pub struct AdtInfo {
    pub kind: AdtKind,
    pub repr: Repr,
    pub variants: Vec<Vec<Field>>,
    /// Discriminant bits per variant (enums), or why they are not known.
    pub discrs: Result<Vec<u128>, String>,
    pub path: String,
}

#[derive(Clone, Default)]
pub struct AdtTable {
    pub adts: FxMap<u32, AdtInfo>,
    pub(crate) non_null_defs: Vec<u32>,
}

/// Walks the direct AST children of `i` without allocating a `Vec`.
#[inline]
fn for_each_child(size: &[u32], i: u32, mut f: impl FnMut(u32)) {
    let i = i as usize;
    let end = i + size[i] as usize;
    let mut c = i + 1;
    while c < end {
        f(c as u32);
        c = c.saturating_add((size[c] as usize).max(1));
    }
}

#[inline]
fn int_type_bytes(name: &[u8]) -> Option<IntegerType> {
    Some(match name {
        b"isize" => IntegerType::Pointer(true),
        b"usize" => IntegerType::Pointer(false),
        b"i8" => IntegerType::Fixed(Integer::I8, true),
        b"i16" => IntegerType::Fixed(Integer::I16, true),
        b"i32" => IntegerType::Fixed(Integer::I32, true),
        b"i64" => IntegerType::Fixed(Integer::I64, true),
        b"i128" => IntegerType::Fixed(Integer::I128, true),
        b"u8" => IntegerType::Fixed(Integer::I8, false),
        b"u16" => IntegerType::Fixed(Integer::I16, false),
        b"u32" => IntegerType::Fixed(Integer::I32, false),
        b"u64" => IntegerType::Fixed(Integer::I64, false),
        b"u128" => IntegerType::Fixed(Integer::I128, false),
        _ => return None,
    })
}

fn int_lit_bytes(raw: &[u8]) -> Option<u64> {
    let mut buf = [0u8; 64];
    let mut n = 0usize;
    for &b in raw {
        if b != b'_' {
            if n >= buf.len() {
                return None;
            }
            buf[n] = b;
            n += 1;
        }
    }
    let s = std::str::from_utf8(&buf[..n]).ok()?;
    let (digits, radix) = match s.get(..2) {
        Some("0x") => (&s[2..], 16),
        Some("0o") => (&s[2..], 8),
        Some("0b") => (&s[2..], 2),
        _ => (s, 10),
    };
    u64::from_str_radix(digits, radix).ok()
}

/// Applies one `repr(..)` token sequence to `r` via zero-allocation byte slice lookup.
fn apply_repr_bytes<'a>(len: usize, tok: impl Fn(usize) -> &'a [u8], r: &mut Repr) {
    let valid_pow2 = |v: u64| v > 0 && v.is_power_of_two() && v <= crate::repr::MAX_REPR_ALIGN;
    let num = |i: usize| (i + 2 < len).then(|| int_lit_bytes(tok(i + 2))).flatten();
    for i in 0..len {
        match tok(i) {
            b"C" => r.c = true,
            b"transparent" => r.transparent = true,
            b"simd" => r.simd = true,
            b"packed" => {
                if i + 1 < len && tok(i + 1) == b"(" {
                    match num(i) {
                        Some(n) if valid_pow2(n) => r.pack = Some(r.pack.map_or(n, |p| p.min(n))),
                        _ => r.invalid = true,
                    }
                } else {
                    r.pack = Some(1);
                }
            }
            b"align" => match num(i) {
                Some(n) if valid_pow2(n) => r.align = r.align.max(Some(n)),
                _ => r.invalid = true,
            },
            s => {
                if let Some(it) = int_type_bytes(s) {
                    r.int = Some(it);
                }
            }
        }
    }
}

/// Applies the tokens of one `repr(..)` list to `r` directly from raw lexer token slices (zero heap allocations).
fn apply_repr_toks(src: &[u8], lex_lo: &[u32], lex_hi: &[u32], t0: usize, t1: usize, r: &mut Repr) {
    let tok = |t: usize| -> &[u8] { &src[lex_lo[t] as usize..lex_hi[t] as usize] };
    let Some(open) = (t0..t1).find(|&t| tok(t) == b"repr" && t + 1 < t1 && tok(t + 1) == b"(").map(|t| t + 1) else {
        return;
    };
    let (mut depth, mut close) = (0usize, open + 1);
    for t in open..t1 {
        match tok(t) {
            b"(" => depth += 1,
            b")" => {
                depth -= 1;
                if depth == 0 {
                    close = t;
                    break;
                }
            }
            _ => {}
        }
    }
    apply_repr_bytes(close.saturating_sub(open + 1), |i| tok(open + 1 + i), r);
}

/// The `repr` of an item: zero-allocation fast path over `ATTR` children for the common no-`repr` and plain
/// `#[repr(..)]` cases, falling back to `concorde_ty::dump::repr::repr_lists` only for `#[cfg_attr]` /
/// `#[rustc_scalable_vector]`.
fn parse_repr(d: &Dump, n: u32) -> Repr {
    let p = &d.c.parsed;
    let size = p.ast.size.as_slice();
    let head = p.ast.head.as_slice();
    let payload = p.ast.payload.as_slice();
    let mut repr_nodes = [0u32; 8];
    let mut n_repr = 0usize;
    let mut need_fallback = false;
    for_each_child(size, n, |a| {
        if need_fallback || ast::kind_of(head[a as usize]) != ast::ATTR {
            return;
        }
        match d.c.sym_bytes(payload[a as usize]).as_ref() {
            b"repr" => {
                if n_repr < repr_nodes.len() {
                    repr_nodes[n_repr] = a;
                    n_repr += 1;
                } else {
                    need_fallback = true;
                }
            }
            b"cfg_attr" | b"rustc_scalable_vector" => need_fallback = true,
            _ => {}
        }
    });
    if !need_fallback {
        let mut r = Repr::default();
        if n_repr > 0 {
            let src = p.src();
            let lex_lo = p.lex.lo.as_slice();
            let lex_hi = p.lex.hi.as_slice();
            let tok_lo = p.ast.tok_lo.as_slice();
            let tok_hi = p.ast.tok_hi.as_slice();
            for &a in &repr_nodes[..n_repr] {
                apply_repr_toks(src, lex_lo, lex_hi, tok_lo[a as usize] as usize, tok_hi[a as usize] as usize, &mut r);
            }
        }
        return r;
    }
    let mut r = Repr::default();
    let lists = repr::repr_lists(d, n, |name, toks| {
        // SVE vectors and tuples of them (`core_arch::aarch64::sve`): see `scalable_type`.
        if name == "rustc_scalable_vector" {
            r.scalable = true;
            r.scalable_lanes = toks.iter().find_map(|t| t.parse::<u8>().ok()).unwrap_or(0);
        }
    });
    for list in &lists {
        apply_repr_bytes(list.len(), |i| list[i].as_bytes(), &mut r);
    }
    r
}

/// Zero-allocation exact path match for top-level named std items (`alloc::boxed::Box`, `core::ptr::non_null::NonNull`,
/// `core::cell::UnsafeCell`, `core::pin::unsafe_pinned::UnsafePinned`), avoiding `Dump::path`'s global `Mutex` and
/// `String` allocations across 10k+ ADTs.
fn path_eq(d: &Dump, mut id: u32, segs: &[&[u8]]) -> bool {
    for &want in segs.iter().rev() {
        let Some(def) = d.defs.get(id as usize) else { return false };
        if matches!(def.kind, dk::IMPL | dk::FOREIGN_MOD) || def.name == NONE {
            return false;
        }
        if d.c.sym_bytes(def.name).as_ref() != want {
            return false;
        }
        id = def.parent;
    }
    id == NONE
}

fn special_adt_path(d: &Dump, def_id: u32) -> &'static str {
    let Some(def) = d.defs.get(def_id as usize) else { return "" };
    if def.name == NONE {
        return "";
    }
    match d.c.sym_bytes(def.name).as_ref() {
        b"Box" if path_eq(d, def_id, &[b"alloc", b"boxed", b"Box"]) => "alloc::boxed::Box",
        b"NonNull" if path_eq(d, def_id, &[b"core", b"ptr", b"non_null", b"NonNull"]) => "core::ptr::non_null::NonNull",
        b"UnsafeCell" if path_eq(d, def_id, &[b"core", b"cell", b"UnsafeCell"]) => "core::cell::UnsafeCell",
        b"UnsafePinned" if path_eq(d, def_id, &[b"core", b"pin", b"unsafe_pinned", b"UnsafePinned"]) => {
            "core::pin::unsafe_pinned::UnsafePinned"
        }
        _ => "",
    }
}

fn build_one_adt(d: &Dump, field_ty: &FxMap<u32, u32>, def_id: u32, kind: AdtKind, n: u32) -> (AdtInfo, bool) {
    let p = &d.c.parsed;
    let size = p.ast.size.as_slice();
    let head = p.ast.head.as_slice();
    let dead = d.c.dead.as_slice();
    let fields_of = |holder: u32| -> Vec<Field> {
        let mut fs = NONE;
        for_each_child(size, holder, |c| {
            if fs == NONE && ast::kind_of(head[c as usize]) == ast::FIELDS {
                fs = c;
            }
        });
        if fs == NONE {
            return vec![];
        }
        let mut fields = Vec::new();
        for_each_child(size, fs, |f| {
            if ast::kind_of(head[f as usize]) != ast::FIELD || dead.get(f as usize).copied().unwrap_or(0) != 0 {
                return;
            }
            let ty = field_ty.get(&f).copied().unwrap_or(0);
            // A pattern type: the type stage lowered its base; the valid range is in its tokens.
            let mut pat = None;
            for_each_child(size, f, |c| {
                if pat.is_none() && pattern::base_node(d, c).is_some() {
                    pat = Some(c);
                }
            });
            let field = match pat.map(|p| pattern::valid_range(d, p, ty)) {
                None => Field::Ty(ty),
                Some(Ok(r)) => Field::Pat { base: ty, start: r.start, end: r.end },
                Some(Err(_)) => Field::Ty(concorde_ty::consts::ty::ERROR),
            };
            fields.push(field);
        });
        fields
    };
    let mut repr = parse_repr(d, n);
    let (variants, discrs) = if kind == AdtKind::Enum {
        let mut vars = Vec::new();
        let mut has_discr = false;
        for_each_child(size, n, |c| {
            if ast::kind_of(head[c as usize]) == ast::VARIANT && dead.get(c as usize).copied().unwrap_or(0) == 0 {
                vars.push(c);
                if !has_discr {
                    for_each_child(size, c, |vc| {
                        if ast::kind_of(head[vc as usize]) == ast::DISCR {
                            has_discr = true;
                        }
                    });
                }
            }
        });
        let variants = vars.iter().map(|&v| fields_of(v)).collect();
        let discrs = if !has_discr {
            let dt = repr.discr_type();
            let bits = dt.integer().size() * 8;
            let max_n: u128 = if bits >= 128 {
                u128::MAX
            } else if dt.is_signed() {
                1u128 << (bits - 1)
            } else {
                1u128 << bits
            };
            if (vars.len() as u128) > max_n {
                Err(format!("enum has {} variants, exceeding discriminant range of `{dt:?}`", vars.len()))
            } else {
                Ok((0..vars.len()).map(|i| truncate(i as u128, dt.integer().size())).collect())
            }
        } else {
            enum_discrs(d, n, &vars, &repr)
        };
        (variants, discrs)
    } else {
        (vec![fields_of(n)], Ok(vec![]))
    };
    let sp = special_adt_path(d, def_id);
    if sp == "alloc::boxed::Box" {
        repr.linear = true;
    }
    let is_non_null = sp == "core::ptr::non_null::NonNull";
    let path = if sp.is_empty() { String::new() } else { sp.to_string() };
    (AdtInfo { kind, repr, variants, discrs, path }, is_non_null)
}

impl AdtTable {
    pub fn build(d: &Dump, w: &World) -> AdtTable {
        let mut adt_defs: Vec<(u32, AdtKind, u32)> = Vec::with_capacity(d.defs.len() / 12);
        let mut field_ty: FxMap<u32, u32> = FxMap::with_capacity_and_hasher(d.defs.len() / 6, Default::default());
        for def in &d.defs {
            if def.node == NONE {
                continue;
            }
            match def.kind {
                dk::STRUCT => adt_defs.push((def.id, AdtKind::Struct, def.node)),
                dk::ENUM => adt_defs.push((def.id, AdtKind::Enum, def.node)),
                dk::UNION => adt_defs.push((def.id, AdtKind::Union, def.node)),
                dk::FIELD => {
                    field_ty.insert(def.node, w.ty_of[def.id as usize]);
                }
                _ => {}
            }
        }
        let mut adts = FxMap::with_capacity_and_hasher(adt_defs.len(), Default::default());
        let mut non_null_defs = Vec::new();
        static ADT_THREADS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        let threads = *ADT_THREADS.get_or_init(|| {
            if let Ok(v) = std::env::var("CONCORDE_THREADS")
                && let Ok(n) = v.parse::<usize>()
            {
                return n.clamp(1, 6);
            }
            std::thread::available_parallelism().map_or(4, |n| n.get()).clamp(1, 6)
        });
        if adt_defs.len() < 1024 || threads <= 1 {
            for &(id, kind, node) in &adt_defs {
                let (info, is_nn) = build_one_adt(d, &field_ty, id, kind, node);
                if is_nn {
                    non_null_defs.push(id);
                }
                adts.insert(id, info);
            }
            return AdtTable { adts, non_null_defs };
        }
        #[derive(Clone, Copy)]
        struct SyncInputs<'a>(&'a Dump<'a>, &'a FxMap<u32, u32>);
        // SAFETY: `build_one_adt` strictly reads immutable `Dump` slices and `field_ty` (never writes `Dump`).
        unsafe impl Send for SyncInputs<'_> {}
        unsafe impl Sync for SyncInputs<'_> {}
        let inp = SyncInputs(d, &field_ty);
        let chunk = adt_defs.len().div_ceil(threads);
        let chunks: Vec<&[(u32, AdtKind, u32)]> = adt_defs.chunks(chunk).collect();
        let parts: Vec<(Vec<(u32, AdtInfo)>, Vec<u32>)> = std::thread::scope(|sc| {
            let run = |inp: SyncInputs<'_>, ch: &[(u32, AdtKind, u32)]| {
                let mut out = Vec::with_capacity(ch.len());
                let mut nns = Vec::new();
                for &(id, kind, node) in ch {
                    let (info, is_nn) = build_one_adt(inp.0, inp.1, id, kind, node);
                    if is_nn {
                        nns.push(id);
                    }
                    out.push((id, info));
                }
                (out, nns)
            };
            let mut hs = Vec::with_capacity(chunks.len().saturating_sub(1));
            for &ch in &chunks[1..] {
                hs.push(sc.spawn(move || run(inp, ch)));
            }
            let first = run(inp, chunks[0]);
            let mut out = Vec::with_capacity(chunks.len());
            out.push(first);
            for h in hs {
                out.push(h.join().expect("AdtTable worker"));
            }
            out
        });
        for (part, nns) in parts {
            adts.extend(part);
            non_null_defs.extend(nns);
        }
        AdtTable { adts, non_null_defs }
    }
}

/// The value of the const item `name` declared in the module of the item at node `item`, evaluated from its
/// initializer's tokens, or of the variant `Enum::Variant` of an enum of that module (its discriminant; `depth`
/// bounds the chain of consts naming consts).
fn module_const(d: &Dump, item: u32, name: &str, depth: u32) -> Option<i128> {
    let p = &d.c.parsed;
    let def = d.def_of(item)?;
    let module = d.defs.get(def as usize)?.parent;
    if let Some((en, var)) = name.split_once("::") {
        if depth == 0 || var.contains("::") {
            return None;
        }
        let e = d.defs.iter().find(|x| x.kind == dk::ENUM && x.parent == module && d.sym(x.name) == en)?;
        let vars: Vec<u32> = d
            .children(e.node)
            .into_iter()
            .filter(|&c| d.kind(c) == ast::VARIANT && d.c.dead.as_slice().get(c as usize).copied().unwrap_or(0) == 0)
            .collect();
        let i = vars.iter().position(|&v| d.def_of(v).is_some_and(|vd| d.sym(d.defs[vd as usize].name) == var))?;
        // From the nearest variant up to this one with a discriminant written: the others may name this one (`Y =
        // Foo::X as isize - 3`, `X = Boo::Y as isize * 2, Y = 9`).
        let j = (0..=i).rev().find(|&j| d.children(vars[j]).into_iter().any(|c| d.kind(c) == ast::DISCR)).unwrap_or(0);
        let repr = parse_repr(d, e.node);
        let bits = *enum_discrs_at(d, e.node, &vars[j..=i], &repr, depth - 1).ok()?.get(i - j)?;
        let ty = repr.discr_type();
        let n = ty.integer().size() * 8;
        let v = if ty.is_signed() && n < 128 && bits >> (n - 1) & 1 == 1 { bits | !((1u128 << n) - 1) } else { bits };
        return Some(v as i128);
    }
    let c = d.defs.iter().find(|x| x.kind == dk::CONST && x.parent == module && d.sym(x.name) == name)?;
    let init = d.children(c.node).into_iter().find(|&k| d.kind(k) == ast::CONST_INIT)?;
    let (t0, t1) = (p.ast.tok_lo.as_slice()[init as usize] as usize, p.ast.tok_hi.as_slice()[init as usize] as usize);
    let toks: Vec<String> = (t0..t1).map(|t| p.tok_text(t)).collect();
    if depth == 0 {
        return crate::const_expr::eval(&toks);
    }
    crate::const_expr::eval_with(&toks, &|nm| module_const(d, c.node, nm, depth - 1))
}

/// Discriminant bits of each variant: the written literal or the previous plus one, truncated to the discriminant
/// type (`repr(int)`, else `isize`).
fn enum_discrs(d: &Dump, e: u32, vars: &[u32], repr: &Repr) -> Result<Vec<u128>, String> {
    enum_discrs_at(d, e, vars, repr, 4)
}

fn fits_discr_type(x: i128, dt: IntegerType) -> bool {
    let bits = dt.integer().size() * 8;
    if bits >= 128 {
        return true;
    }
    if dt.is_signed() {
        let lim = 1i128 << (bits - 1);
        x >= -lim && x < lim
    } else {
        x >= 0 && x < (1i128 << bits)
    }
}

/// `enum_discrs` with `depth` bounding the chain of names the expressions follow.
fn enum_discrs_at(d: &Dump, e: u32, vars: &[u32], repr: &Repr, depth: u32) -> Result<Vec<u128>, String> {
    let p = &d.c.parsed;
    let dt = repr.discr_type();
    let bytes = dt.integer().size();
    let mut next: Option<i128> = Some(0);
    let mut out = Vec::new();
    for &v in vars {
        let mut had_bitnot = false;
        if let Some(dn) = d.children(v).into_iter().find(|&c| d.kind(c) == ast::DISCR) {
            let (t0, t1) =
                (p.ast.tok_lo.as_slice()[dn as usize] as usize, p.ast.tok_hi.as_slice()[dn as usize] as usize);
            let toks: Vec<String> = (t0..t1).map(|t| p.tok_text(t)).collect();
            had_bitnot = toks.iter().any(|t| t == "!");
            // A bare name is a const item of the enum's module whose initializer evaluates the same way (miniz's
            // `FailedCannotMakeProgress = TINFL_STATUS_FAILED_CANNOT_MAKE_PROGRESS as i8`).
            next = crate::const_expr::eval_with(&toks, &|nm| module_const(d, e, nm, depth));
        }
        match next {
            Some(x) => {
                if !fits_discr_type(x, dt) {
                    if had_bitnot {
                        return Err("discriminant needs const evaluation".into());
                    }
                    return Err(format!("discriminant {x} out of range for `{dt:?}`"));
                }
                out.push(truncate(x as u128, bytes));
            }
            None => return Err("discriminant needs const evaluation".into()),
        }
        next = next.and_then(|x| x.checked_add(1));
    }
    Ok(out)
}

const ADT_TABLE_MAGIC: [u8; 8] = *b"CCAT\x00\x01\x00\x00";

fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

fn encode_int_type(it: Option<IntegerType>) -> u8 {
    match it {
        None => 0,
        Some(IntegerType::Pointer(false)) => 1,
        Some(IntegerType::Pointer(true)) => 2,
        Some(IntegerType::Fixed(Integer::I8, false)) => 3,
        Some(IntegerType::Fixed(Integer::I8, true)) => 4,
        Some(IntegerType::Fixed(Integer::I16, false)) => 5,
        Some(IntegerType::Fixed(Integer::I16, true)) => 6,
        Some(IntegerType::Fixed(Integer::I32, false)) => 7,
        Some(IntegerType::Fixed(Integer::I32, true)) => 8,
        Some(IntegerType::Fixed(Integer::I64, false)) => 9,
        Some(IntegerType::Fixed(Integer::I64, true)) => 10,
        Some(IntegerType::Fixed(Integer::I128, false)) => 11,
        Some(IntegerType::Fixed(Integer::I128, true)) => 12,
    }
}

fn decode_int_type(tag: u8) -> Result<Option<IntegerType>, String> {
    Ok(match tag {
        0 => None,
        1 => Some(IntegerType::Pointer(false)),
        2 => Some(IntegerType::Pointer(true)),
        3 => Some(IntegerType::Fixed(Integer::I8, false)),
        4 => Some(IntegerType::Fixed(Integer::I8, true)),
        5 => Some(IntegerType::Fixed(Integer::I16, false)),
        6 => Some(IntegerType::Fixed(Integer::I16, true)),
        7 => Some(IntegerType::Fixed(Integer::I32, false)),
        8 => Some(IntegerType::Fixed(Integer::I32, true)),
        9 => Some(IntegerType::Fixed(Integer::I64, false)),
        10 => Some(IntegerType::Fixed(Integer::I64, true)),
        11 => Some(IntegerType::Fixed(Integer::I128, false)),
        12 => Some(IntegerType::Fixed(Integer::I128, true)),
        t => return Err(format!("AdtTable: invalid IntegerType tag {t}")),
    })
}

impl AdtTable {
    /// Deterministic, checksummed zero-dependency binary serialization of this `AdtTable`.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut buf = Vec::with_capacity(64 + self.adts.len() * 48 + self.non_null_defs.len() * 4);
        buf.extend_from_slice(&ADT_TABLE_MAGIC);
        let mut keys: Vec<u32> = self.adts.keys().copied().collect();
        keys.sort_unstable();
        buf.extend_from_slice(&(keys.len() as u32).to_le_bytes());
        for def in keys {
            let info = &self.adts[&def];
            buf.extend_from_slice(&def.to_le_bytes());
            buf.push(match info.kind {
                AdtKind::Struct => 0,
                AdtKind::Enum => 1,
                AdtKind::Union => 2,
            });
            buf.push(encode_int_type(info.repr.int));
            buf.extend_from_slice(&info.repr.align.unwrap_or(0).to_le_bytes());
            buf.extend_from_slice(&info.repr.pack.unwrap_or(0).to_le_bytes());
            let flags: u8 = (info.repr.c as u8)
                | ((info.repr.transparent as u8) << 1)
                | ((info.repr.simd as u8) << 2)
                | ((info.repr.linear as u8) << 3)
                | ((info.repr.scalable as u8) << 4)
                | ((info.repr.invalid as u8) << 5);
            buf.push(flags);
            buf.push(info.repr.scalable_lanes);
            buf.extend_from_slice(&(info.variants.len() as u32).to_le_bytes());
            for v in &info.variants {
                buf.extend_from_slice(&(v.len() as u32).to_le_bytes());
                for f in v {
                    match *f {
                        Field::Ty(t) => {
                            buf.push(0);
                            buf.extend_from_slice(&t.to_le_bytes());
                        }
                        Field::Pat { base, start, end } => {
                            buf.push(if end.is_some() { 2 } else { 1 });
                            buf.extend_from_slice(&base.to_le_bytes());
                            buf.extend_from_slice(&start.to_le_bytes());
                            if let Some(e) = end {
                                buf.extend_from_slice(&e.to_le_bytes());
                            }
                        }
                    }
                }
            }
            match &info.discrs {
                Ok(ds) => {
                    buf.push(0);
                    buf.extend_from_slice(&(ds.len() as u32).to_le_bytes());
                    for &d in ds {
                        buf.extend_from_slice(&d.to_le_bytes());
                    }
                }
                Err(msg) => {
                    buf.push(1);
                    let mb = msg.as_bytes();
                    buf.extend_from_slice(&(mb.len() as u32).to_le_bytes());
                    buf.extend_from_slice(mb);
                }
            }
            let pb = info.path.as_bytes();
            buf.extend_from_slice(&(pb.len() as u32).to_le_bytes());
            buf.extend_from_slice(pb);
        }
        buf.extend_from_slice(&(self.non_null_defs.len() as u32).to_le_bytes());
        for &d in &self.non_null_defs {
            buf.extend_from_slice(&d.to_le_bytes());
        }
        let csum = fnv1a64(&buf);
        buf.extend_from_slice(&csum.to_le_bytes());
        buf
    }

    /// Deserializes an [`AdtTable`] produced by [`Self::to_bytes`], verifying magic and checksum.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < 16 {
            return Err("AdtTable: truncated header".into());
        }
        if bytes[..8] != ADT_TABLE_MAGIC {
            return Err("AdtTable: invalid magic or version".into());
        }
        let (body, tail) = bytes.split_at(bytes.len() - 8);
        let want = u64::from_le_bytes(tail.try_into().unwrap());
        if fnv1a64(body) != want {
            return Err("AdtTable: checksum mismatch".into());
        }
        let mut pos = 8usize;
        let take = |pos: &mut usize, n: usize| -> Result<&[u8], String> {
            let end = pos.checked_add(n).ok_or("AdtTable: overflow")?;
            if end > body.len() {
                return Err("AdtTable: unexpected EOF".into());
            }
            let s = &body[*pos..end];
            *pos = end;
            Ok(s)
        };
        let r_u8 = |pos: &mut usize| -> Result<u8, String> { Ok(take(pos, 1)?[0]) };
        let r_u32 = |pos: &mut usize| -> Result<u32, String> {
            Ok(u32::from_le_bytes(take(pos, 4)?.try_into().unwrap()))
        };
        let r_u64 = |pos: &mut usize| -> Result<u64, String> {
            Ok(u64::from_le_bytes(take(pos, 8)?.try_into().unwrap()))
        };
        let r_u128 = |pos: &mut usize| -> Result<u128, String> {
            Ok(u128::from_le_bytes(take(pos, 16)?.try_into().unwrap()))
        };
        let r_str = |pos: &mut usize| -> Result<String, String> {
            let n = r_u32(pos)? as usize;
            std::str::from_utf8(take(pos, n)?)
                .map(str::to_string)
                .map_err(|e| format!("AdtTable: invalid UTF-8: {e}"))
        };

        let n_adts = r_u32(&mut pos)? as usize;
        let mut adts = FxMap::default();
        adts.reserve(n_adts);
        for _ in 0..n_adts {
            let def = r_u32(&mut pos)?;
            let kind = match r_u8(&mut pos)? {
                0 => AdtKind::Struct,
                1 => AdtKind::Enum,
                2 => AdtKind::Union,
                k => return Err(format!("AdtTable: invalid AdtKind {k}")),
            };
            let int = decode_int_type(r_u8(&mut pos)?)?;
            let align_raw = r_u64(&mut pos)?;
            let pack_raw = r_u64(&mut pos)?;
            let flags = r_u8(&mut pos)?;
            let scalable_lanes = r_u8(&mut pos)?;
            let repr = Repr {
                int,
                align: (align_raw != 0).then_some(align_raw),
                pack: (pack_raw != 0).then_some(pack_raw),
                c: flags & 1 != 0,
                transparent: flags & 2 != 0,
                simd: flags & 4 != 0,
                linear: flags & 8 != 0,
                scalable: flags & 16 != 0,
                scalable_lanes,
                invalid: flags & 32 != 0,
            };
            let n_vars = r_u32(&mut pos)? as usize;
            let mut variants = Vec::with_capacity(n_vars);
            for _ in 0..n_vars {
                let n_fs = r_u32(&mut pos)? as usize;
                let mut fs = Vec::with_capacity(n_fs);
                for _ in 0..n_fs {
                    match r_u8(&mut pos)? {
                        0 => fs.push(Field::Ty(r_u32(&mut pos)?)),
                        1 => fs.push(Field::Pat { base: r_u32(&mut pos)?, start: r_u128(&mut pos)?, end: None }),
                        2 => fs.push(Field::Pat {
                            base: r_u32(&mut pos)?,
                            start: r_u128(&mut pos)?,
                            end: Some(r_u128(&mut pos)?),
                        }),
                        t => return Err(format!("AdtTable: invalid Field tag {t}")),
                    }
                }
                variants.push(fs);
            }
            let discrs = match r_u8(&mut pos)? {
                0 => {
                    let nd = r_u32(&mut pos)? as usize;
                    let mut ds = Vec::with_capacity(nd);
                    for _ in 0..nd {
                        ds.push(r_u128(&mut pos)?);
                    }
                    Ok(ds)
                }
                1 => Err(r_str(&mut pos)?),
                t => return Err(format!("AdtTable: invalid discrs tag {t}")),
            };
            let path = r_str(&mut pos)?;
            adts.insert(def, AdtInfo { kind, repr, variants, discrs, path });
        }
        let n_nn = r_u32(&mut pos)? as usize;
        let mut non_null_defs = Vec::with_capacity(n_nn);
        for _ in 0..n_nn {
            non_null_defs.push(r_u32(&mut pos)?);
        }
        if pos != body.len() {
            return Err(format!("AdtTable: trailing {} bytes", body.len() - pos));
        }
        Ok(AdtTable { adts, non_null_defs })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adt_table_round_trips_bit_exact() {
        let mut adts = FxMap::default();
        adts.insert(
            7,
            AdtInfo {
                kind: AdtKind::Struct,
                repr: Repr {
                    int: None,
                    align: Some(16),
                    pack: None,
                    c: true,
                    transparent: false,
                    simd: false,
                    linear: true,
                    scalable: false,
                    scalable_lanes: 0,
                    invalid: false,
                },
                variants: vec![vec![Field::Ty(3), Field::Pat { base: 5, start: 1, end: Some(255) }]],
                discrs: Ok(vec![0]),
                path: "demo::Pair".into(),
            },
        );
        adts.insert(
            11,
            AdtInfo {
                kind: AdtKind::Enum,
                repr: Repr { int: Some(IntegerType::Fixed(Integer::I8, false)), ..Repr::default() },
                variants: vec![vec![], vec![Field::Pat { base: 9, start: 1, end: None }]],
                discrs: Ok(vec![0, 1]),
                path: "demo::Opt".into(),
            },
        );
        let tab = AdtTable { adts, non_null_defs: vec![42, 99] };
        let b1 = tab.to_bytes();
        assert_eq!(b1, tab.to_bytes());
        let tab2 = AdtTable::from_bytes(&b1).unwrap();
        assert_eq!(tab2.non_null_defs, vec![42, 99]);
        assert_eq!(tab2.adts.len(), 2);
        assert_eq!(tab2.adts[&7].repr, tab.adts[&7].repr);
        assert_eq!(tab2.adts[&7].path, "demo::Pair");
        assert_eq!(tab2.adts[&11].discrs, Ok(vec![0, 1]));
        let mut bad = b1;
        bad[10] ^= 0xFF;
        assert!(AdtTable::from_bytes(&bad).is_err());
    }
}
