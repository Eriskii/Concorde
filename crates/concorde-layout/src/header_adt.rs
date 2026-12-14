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

#[derive(Clone)]
pub struct AdtTable {
    pub adts: FxMap<u32, AdtInfo>,
}

fn int_type_of(name: &str) -> Option<IntegerType> {
    Some(match name {
        "isize" => IntegerType::Pointer(true),
        "usize" => IntegerType::Pointer(false),
        _ => {
            let signed = name.starts_with('i');
            let bits: u64 = name.get(1..)?.parse().ok()?;
            IntegerType::Fixed(Integer::from_size(bits / 8)?, signed)
        }
    })
}

/// Applies the tokens of one `repr(..)` list to `r`.
/// An integer literal as `repr(align(..))` / `repr(packed(..))` take it: decimal, `0x`, `0o` or `0b`, with `_`s.
fn int_lit(s: &str) -> Option<u64> {
    let s = s.replace('_', "");
    let (digits, radix) = match s.get(..2) {
        Some("0x") => (&s[2..], 16),
        Some("0o") => (&s[2..], 8),
        Some("0b") => (&s[2..], 2),
        _ => (&s[..], 10),
    };
    u64::from_str_radix(digits, radix).ok()
}

fn apply_repr(toks: &[String], r: &mut Repr) {
    let num = |i: usize| toks.get(i + 2).and_then(|s| int_lit(s));
    for (i, t) in toks.iter().enumerate() {
        match t.as_str() {
            "C" => r.c = true,
            "transparent" => r.transparent = true,
            "simd" => r.simd = true,
            "packed" => {
                let n = if toks.get(i + 1).is_some_and(|s| s == "(") { num(i).unwrap_or(1) } else { 1 };
                r.pack = Some(r.pack.map_or(n, |p| p.min(n)));
            }
            "align" => r.align = r.align.max(num(i)),
            s => {
                if let Some(it) = int_type_of(s) {
                    r.int = Some(it);
                }
            }
        }
    }
}

/// The `repr` of an item: its `repr(..)` lists (`concorde_ty::dump::repr::repr_lists`, `cfg_attr` included) and
/// `#[rustc_scalable_vector]`.
fn parse_repr(d: &Dump, n: u32) -> Repr {
    let mut r = Repr::default();
    let lists = repr::repr_lists(d, n, |name, toks| {
        // SVE vectors and tuples of them (`core_arch::aarch64::sve`): see `scalable_type`.
        if name == "rustc_scalable_vector" {
            r.scalable = true;
            r.scalable_lanes = toks.iter().find_map(|t| t.parse::<u8>().ok()).unwrap_or(0);
        }
    });
    for list in &lists {
        apply_repr(list, &mut r);
    }
    r
}

impl AdtTable {
    pub fn build(d: &Dump, w: &World) -> AdtTable {
        let n_adts = d
            .defs
            .iter()
            .filter(|def| matches!(def.kind, dk::STRUCT | dk::ENUM | dk::UNION) && def.node != NONE)
            .count();
        let mut adts = FxMap::with_capacity_and_hasher(n_adts, Default::default());
        for def in &d.defs {
            let kind = match def.kind {
                dk::STRUCT => AdtKind::Struct,
                dk::ENUM => AdtKind::Enum,
                dk::UNION => AdtKind::Union,
                _ => continue,
            };
            if def.node == NONE {
                continue;
            }
            let n = def.node;
            let fields_of = |holder: u32| -> Vec<Field> {
                let Some(fs) = d.children(holder).into_iter().find(|&c| d.kind(c) == ast::FIELDS) else {
                    return vec![];
                };
                d.children(fs)
                    .into_iter()
                    .filter(|&c| d.kind(c) == ast::FIELD && d.c.dead.as_slice()[c as usize] == 0)
                    .map(|f| {
                        let ty = d.def_of(f).map_or(0, |fd| w.ty_of[fd as usize]);
                        // A pattern type: the type stage lowered its base; the valid range is in its tokens.
                        let pat = d.children(f).into_iter().find_map(|c| pattern::base_node(d, c).map(|_| c));
                        match pat.map(|p| pattern::valid_range(d, p, ty)) {
                            None => Field::Ty(ty),
                            Some(Ok(r)) => Field::Pat { base: ty, start: r.start, end: r.end },
                            Some(Err(_)) => Field::Ty(concorde_ty::consts::ty::ERROR),
                        }
                    })
                    .collect()
            };
            let mut repr = parse_repr(d, n);
            let (variants, discrs) = if kind == AdtKind::Enum {
                let vars: Vec<u32> = d
                    .children(n)
                    .into_iter()
                    .filter(|&c| d.kind(c) == ast::VARIANT && d.c.dead.as_slice()[c as usize] == 0)
                    .collect();
                (vars.iter().map(|&v| fields_of(v)).collect(), enum_discrs(d, n, &vars, &repr))
            } else {
                (vec![fields_of(n)], Ok(vec![]))
            };
            let path = d.path(def.id);
            if path == "alloc::boxed::Box" {
                repr.linear = true;
            }
            adts.insert(def.id, AdtInfo { kind, repr, variants, discrs, path });
        }
        AdtTable { adts }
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
            .filter(|&c| d.kind(c) == ast::VARIANT && d.c.dead.as_slice()[c as usize] == 0)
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

/// `enum_discrs` with `depth` bounding the chain of names the expressions follow.
fn enum_discrs_at(d: &Dump, e: u32, vars: &[u32], repr: &Repr, depth: u32) -> Result<Vec<u128>, String> {
    let p = &d.c.parsed;
    let bytes = repr.discr_type().integer().size();
    let mut next: Option<i128> = Some(0);
    let mut out = Vec::new();
    for &v in vars {
        if let Some(dn) = d.children(v).into_iter().find(|&c| d.kind(c) == ast::DISCR) {
            let (t0, t1) =
                (p.ast.tok_lo.as_slice()[dn as usize] as usize, p.ast.tok_hi.as_slice()[dn as usize] as usize);
            let toks: Vec<String> = (t0..t1).map(|t| p.tok_text(t)).collect();
            // A bare name is a const item of the enum's module whose initializer evaluates the same way (miniz's
            // `FailedCannotMakeProgress = TINFL_STATUS_FAILED_CANNOT_MAKE_PROGRESS as i8`).
            next = crate::const_expr::eval_with(&toks, &|nm| module_const(d, e, nm, depth));
        }
        match next {
            Some(x) => out.push(truncate(x as u128, bytes)),
            None => return Err("discriminant needs const evaluation".into()),
        }
        next = next.map(|x| x + 1);
    }
    Ok(out)
}
