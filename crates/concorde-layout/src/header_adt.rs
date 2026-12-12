//! The ADT table of the header mode: for every struct, enum and union of the header arena, its kind, `repr`, the
//! generic types of its fields (T1's `type_of`) and discriminants, read from the arena and T1's tables.

use crate::abi::*;
use crate::repr::Repr;
use crate::tycx::AdtKind;
use concorde_resolve::consts::dk;
use concorde_resolve::harness::cfg::{CfgSet, eval_pred};
use concorde_syntax::ast;
use concorde_ty::consts::NONE;
use concorde_ty::dump::{Dump, pattern};
use concorde_ty::solve_cpu::World;
use std::collections::HashMap;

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
    pub adts: HashMap<u32, AdtInfo>,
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
fn apply_repr(toks: &[String], r: &mut Repr) {
    let num = |i: usize| toks.get(i + 2).and_then(|s| s.parse::<u64>().ok());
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

/// The `repr` of an item: `#[repr(..)]` attributes, and `#[cfg_attr(PRED, repr(..))]` whose predicate holds on
/// aarch64-apple-darwin (the header arena is not expanded, so `cfg_attr` is still there).
fn parse_repr(d: &Dump, n: u32) -> Repr {
    let p = &d.c.parsed;
    let cfg = CfgSet::darwin_aarch64(&[]);
    let mut r = Repr::default();
    for a in d.children(n) {
        if d.kind(a) != ast::ATTR {
            continue;
        }
        let name = d.sym(d.payload(a));
        let (t0, t1) = (p.ast.tok_lo.as_slice()[a as usize] as usize, p.ast.tok_hi.as_slice()[a as usize] as usize);
        let toks: Vec<String> = (t0..t1).map(|t| p.tok_text(t)).collect();
        match name.as_str() {
            "repr" => apply_repr(&toks, &mut r),
            // SVE vectors and tuples of them (`core_arch::aarch64::sve`): see `scalable_type`.
            "rustc_scalable_vector" => {
                r.scalable = true;
                r.scalable_lanes = toks.iter().find_map(|t| t.parse::<u8>().ok()).unwrap_or(0);
            }
            "cfg_attr" => {
                // `# [ cfg_attr ( PRED , attr , .. ) ]`: find `(` after cfg_attr, evaluate PRED, then the `repr(..)` lists.
                let Some(open) = toks.iter().position(|t| t == "cfg_attr").map(|i| i + 1) else { continue };
                let (holds, after) = eval_pred(p, t0 + open + 1, &cfg);
                if !holds {
                    continue;
                }
                let rest: Vec<&String> = toks[after - t0..].iter().collect();
                let mut i = 0;
                while i < rest.len() {
                    if rest[i] == "repr" && rest.get(i + 1).is_some_and(|t| *t == "(") {
                        let (mut depth, mut j) = (0, i + 1);
                        let mut inner: Vec<String> = Vec::new();
                        while j < rest.len() {
                            match rest[j].as_str() {
                                "(" => depth += 1,
                                ")" => {
                                    depth -= 1;
                                    if depth == 0 {
                                        break;
                                    }
                                }
                                _ => {}
                            }
                            if depth > 0 && j > i + 1 {
                                inner.push(rest[j].clone());
                            }
                            j += 1;
                        }
                        // `inner` has no leading `(`: pad so the `packed ( N )` / `align ( N )` offsets line up.
                        let mut padded = vec![String::from("repr"), String::from("(")];
                        padded.extend(inner);
                        apply_repr(&padded[2..], &mut r);
                        i = j;
                    }
                    i += 1;
                }
            }
            _ => {}
        }
    }
    r
}

impl AdtTable {
    pub fn build(d: &Dump, w: &World) -> AdtTable {
        let mut adts = HashMap::new();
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
            let (variants, discrs) = if kind == AdtKind::Enum {
                let vars: Vec<u32> = d
                    .children(n)
                    .into_iter()
                    .filter(|&c| d.kind(c) == ast::VARIANT && d.c.dead.as_slice()[c as usize] == 0)
                    .collect();
                (vars.iter().map(|&v| fields_of(v)).collect(), enum_discrs(d, n, &vars))
            } else {
                (vec![fields_of(n)], Ok(vec![]))
            };
            let mut repr = parse_repr(d, n);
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
        // The variants up to this one only (a later one may name it: `Y = Foo::X as isize - 3`).
        let bits = *enum_discrs_at(d, e.node, &vars[..=i], depth - 1).ok()?.get(i)?;
        let ty = parse_repr(d, e.node).discr_type();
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
fn enum_discrs(d: &Dump, e: u32, vars: &[u32]) -> Result<Vec<u128>, String> {
    enum_discrs_at(d, e, vars, 4)
}

/// `enum_discrs` with `depth` bounding the chain of names the expressions follow.
fn enum_discrs_at(d: &Dump, e: u32, vars: &[u32], depth: u32) -> Result<Vec<u128>, String> {
    let p = &d.c.parsed;
    let repr = parse_repr(d, e);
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
