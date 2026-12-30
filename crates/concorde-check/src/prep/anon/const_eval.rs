//! Compile-time const token evaluation, primitive layout folding, param defaults, and enum discriminants.

use super::{CONST_ITEM, is_expr, is_type};
use super::super::synth::PathRes;
use concorde_resolve::Resolved;
use concorde_resolve::consts::{ABSENT, NS_TYPE, NS_VALUE, dk, res, slot};
use concorde_syntax::ast as k;
use concorde_ty::consts::{CONST_TAG, ck, tk};
use concorde_ty::dump::Dump;
use concorde_ty::solve_cpu::{Tcx, World};

/// Collects token text for `[t0..t1)` with invisible paren groups mapped to `(` / `)`, stripping outer `{ ... }`.
/// Returns `(tokens, first_token_index)` so callers can reuse lexer symbol IDs without copying.
fn span_tokens(d: &Dump<'_>, t0: usize, t1: usize) -> (Vec<String>, usize) {
    let p = &d.c.parsed;
    let kind = p.lex.kind.as_slice();
    let mut toks: Vec<String> = Vec::with_capacity(t1 - t0);
    for t in t0..t1 {
        let s = match kind[t] {
            k if k == concorde_lex::TokenKind::OpenParen as u8 => "(".into(),
            k if k == concorde_lex::TokenKind::CloseParen as u8 => ")".into(),
            _ => p.tok_text(t),
        };
        toks.push(s);
    }
    if toks.len() >= 2 && toks.first().is_some_and(|x| x == "{") && toks.last().is_some_and(|x| x == "}") {
        toks.pop();
        toks.remove(0);
        return (toks, t0 + 1);
    }
    (toks, t0)
}

/// Peels `CONST_ARG`/`ARRAY_LEN` -> single-expr `E_BLOCK` -> `STMT_EXPR` -> `E_PAREN`/`E_MACRO` so macro expansions
/// spliced inside `{ macro!() }` expose the expanded expression's token slice instead of the unexpanded call.
pub(super) fn unwrap_const_expr_node(d: &Dump<'_>, mut n: u32) -> u32 {
    for _ in 0..8 {
        let kids = d.children(n);
        match d.kind(n) {
            k::CONST_ARG | k::ARRAY_LEN | k::E_PAREN | k::STMT_EXPR | k::E_MACRO if kids.len() == 1 => {
                n = kids[0];
            }
            k::E_BLOCK if d.flags(n) == 0 && kids.len() == 1 && d.kind(kids[0]) == k::STMT_EXPR => {
                n = kids[0];
            }
            _ => break,
        }
    }
    n
}

fn literal_len_node(d: &Dump<'_>, n: u32) -> Option<u64> {
    let p = &d.c.parsed;
    let (t0, t1) = (p.ast.tok_lo.as_slice()[n as usize] as usize, p.ast.tok_hi.as_slice()[n as usize] as usize);
    if t1 <= t0 || t1 - t0 > 512 {
        return None;
    }
    if t1 == t0 + 1 && p.lex.kind.as_slice()[t0] == concorde_lex::TokenKind::Ident as u8 {
        return None;
    }
    let (toks, _) = span_tokens(d, t0, t1);
    let v = concorde_ty::const_expr::eval(&fold_prim_layout(&toks))?;
    u64::try_from(v).ok()
}

/// The value of an array length or const argument written as an integer expression of literals (`(32 - 1) - 1` from
/// `array_impl_default!`, `{ 4 * 3 }`) and of the sizes and alignments of primitive types (`{ size_of::<u16>() }`,
/// `mem::align_of::<u64>()`), from its tokens (descending into spliced macro children when needed).
pub(super) fn literal_len(d: &Dump<'_>, n: u32) -> Option<u64> {
    literal_len_node(d, n).or_else(|| {
        let inner = unwrap_const_expr_node(d, n);
        (inner != n).then(|| literal_len_node(d, inner)).flatten()
    })
}

/// Size and alignment of a primitive type on all 64-bit 1.0 targets (`aarch64` and `x86_64`; `u128` is 16-aligned).
fn prim_layout(name: &str) -> Option<(u64, u64)> {
    let s = match name {
        "u8" | "i8" | "bool" => 1,
        "u16" | "i16" | "f16" => 2,
        "u32" | "i32" | "f32" | "char" => 4,
        "u64" | "i64" | "f64" | "usize" | "isize" => 8,
        "u128" | "i128" | "f128" => 16,
        _ => return None,
    };
    Some((s, s))
}

/// Size and alignment of a primitive `Tcx` type on all 64-bit 1.0 targets.
fn ty_prim_layout(tcx: &Tcx, t: u32) -> Option<(u64, u64)> {
    if t == 0 || t as usize >= tcx.n_ents() {
        return None;
    }
    let s = match tcx.ent(t) {
        [tk::INT | tk::UINT, 0, ..] | [tk::BOOL, ..] => 1,
        [tk::INT | tk::UINT, 1, ..] | [tk::FLOAT, 0, ..] => 2,
        [tk::INT | tk::UINT, 2, ..] | [tk::FLOAT, 1, ..] | [tk::CHAR, ..] => 4,
        [tk::INT | tk::UINT, 3 | 5, ..] | [tk::FLOAT, 2, ..] => 8,
        [tk::INT | tk::UINT, 4, ..] | [tk::FLOAT, 3, ..] => 16,
        _ => return None,
    };
    Some((s, s))
}

/// `toks` with every `size_of::<T>()` and `align_of::<T>()` of a primitive `T` (bare, `mem::`, `core::mem::`,
/// `std::mem::`, or with a leading `::`, and `T` in a group) replaced by its value: zerovec's
/// `impl RawBytesULE<{ size_of::<$unsigned>() }>`, a header that has no body to evaluate an anonymous const in.
pub(super) fn fold_prim_layout(toks: &[String]) -> std::borrow::Cow<'_, [String]> {
    fold_prim_layout_with(toks, &|_| None)
}

/// Like [`fold_prim_layout`], also consulting `lookup_ty` for in-scope primitive type aliases
/// (e.g. `type Chunk = u32; const BITS: usize = 8 * mem::size_of::<Chunk>();` in `percent-encoding`).
fn fold_prim_layout_with<'a>(
    toks: &'a [String],
    lookup_ty: &dyn Fn(&str) -> Option<(u64, u64)>,
) -> std::borrow::Cow<'a, [String]> {
    if !toks.iter().any(|t| matches!(t.as_str(), "size_of" | "align_of")) {
        return std::borrow::Cow::Borrowed(toks);
    }
    let mut out: Vec<String> = Vec::with_capacity(toks.len());
    let mut i = 0;
    while i < toks.len() {
        let f = toks[i].as_str();
        if matches!(f, "size_of" | "align_of") {
            let rest: Vec<&str> = toks[i + 1..].iter().take(9).map(|s| s.as_str()).collect();
            let (ty, len) = match rest.as_slice() {
                [":", ":", "<", t, ">", "(", ")", ..] => (*t, 7),
                [":", ":", "<", "(", t, ")", ">", "(", ")", ..] => (*t, 9),
                _ => ("", 0),
            };
            if let Some((size, align)) = prim_layout(ty).or_else(|| (!ty.is_empty()).then(|| lookup_ty(ty)).flatten())
            {
                // Only fold bare `size_of`/`align_of`, `mem::`, `[::]core::mem::`, or `[::]std::mem::` (never
                // arbitrary user paths like `my_mod::size_of::<u32>()` or method calls `x.size_of::<u32>()`).
                let is_sep = |s: &str| s == ":" || s == ".";
                let n = out.len();
                let tail: Vec<&str> = out[n.saturating_sub(9)..].iter().map(String::as_str).collect();
                let strip = match tail.as_slice() {
                    [.., p, ":", ":", "core" | "std", ":", ":", "mem", ":", ":"]
                        if !is_sep(p) && !p.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') =>
                    {
                        Some(8)
                    }
                    [":", ":", "core" | "std", ":", ":", "mem", ":", ":"] => Some(8),
                    [.., p, "core" | "std", ":", ":", "mem", ":", ":"] if !is_sep(p) => Some(6),
                    ["core" | "std", ":", ":", "mem", ":", ":"] => Some(6),
                    [.., p, "mem", ":", ":"] if !is_sep(p) => Some(3),
                    ["mem", ":", ":"] => Some(3),
                    [.., p] if !is_sep(p) => Some(0),
                    [] => Some(0),
                    _ => None,
                };
                if let Some(k) = strip {
                    out.truncate(n - k);
                    out.push((if f == "size_of" { size } else { align }).to_string());
                    i += 1 + len;
                    continue;
                }
            }
        }
        out.push(toks[i].clone());
        i += 1;
    }
    std::borrow::Cow::Owned(out)
}

/// Evaluates a token span of integer arithmetic + `size_of`/`align_of` + `T::{MAX,MIN,BITS}` + visible
/// `dk::CONST` items and inherent associated consts (`Limb::BITS`, `crate::Limb::BITS`, `::krate::Limb::BITS`,
/// recursing up to `depth` 4) via `concorde_ty::const_expr::eval_with`.
#[allow(clippy::too_many_arguments)]
pub(super) fn eval_const_span(
    d: &Dump<'_>,
    w: &World,
    facts: &crate::facts::Facts,
    tcx: &Tcx,
    owner: u32,
    t0: usize,
    t1: usize,
    skip_syms: &[u32],
    depth: u8,
) -> Option<i128> {
    if depth > 4 || t1 <= t0 || t1 - t0 > 512 {
        return None;
    }
    let module = d.defs.get(owner as usize)?.module;
    let lex = &d.c.parsed.lex;
    let unqualified = |sym| {
        if skip_syms.contains(&sym) { None } else { find_const_in_scope(d, w, owner, module, sym) }
    };
    if t1 == t0 + 1 && lex.kind.as_slice()[t0] == concorde_lex::TokenKind::Ident as u8 {
        let it = unqualified(lex.aux.as_slice()[t0])?;
        return const_item_value_depth(d, w, facts, tcx, it, depth + 1).map(i128::from);
    }
    let (toks, start) = span_tokens(d, t0, t1);
    let symbol = |name: &str| {
        let i = start + toks.iter().position(|s| s == name)?;
        (lex.kind.as_slice()[i] == concorde_lex::TokenKind::Ident as u8).then(|| lex.aux.as_slice()[i])
    };
    let folded = fold_prim_layout_with(&toks, &|name| {
        if name == "Self" {
            let mut cur = owner;
            for _ in 0..4 {
                if cur == u32::MAX {
                    break;
                }
                if w.kind(cur) == dk::IMPL {
                    return ty_prim_layout(tcx, w.ty_of[cur as usize]);
                }
                cur = d.defs.get(cur as usize)?.parent;
            }
            return None;
        }
        let sym = symbol(name)?;
        let alias = lookup_mod_def(d.r, module, NS_TYPE, sym, |def| w.kind(def) == dk::TY_ALIAS)?;
        ty_prim_layout(tcx, w.ty_of[alias as usize])
    });
    // Strip angle brackets on qualified inherent assoc const paths (`<U128>::LIMBS` -> `U128::LIMBS`) before
    // folding global `::` paths and passing tokens to `const_expr::eval_with`.
    let folded = strip_angle_const_paths(&folded);
    // Fold leading-`::` global paths (`::crypto_bigint::Limb::BITS` from `$crate::Limb::BITS` in downstream crates)
    // before handing tokens to `const_expr::eval_with`, which expects paths to start with an identifier.
    let folded = fold_global_const_paths(&folded, &|segs| {
        let syms: Vec<u32> = segs.iter().map(|s| symbol(s)).collect::<Option<_>>()?;
        resolve_path_const_val(d, w, facts, tcx, owner, true, &syms, depth)
    });
    // Query only consumed const values (skipping `as`, cast types, and module prefixes) and memoize per def.
    let values = std::cell::RefCell::new(Vec::<(u32, u64)>::new());
    concorde_ty::const_expr::eval_with(&folded, &|name| {
        let it = if name.contains("::") {
            let input = concorde_resolve::ArenaView::of(&d.c.parsed.ast);
            let arena = concorde_resolve::twin::arena(&input, None);
            let syms = name.split("::").map(|s| symbol(s).unwrap_or(u32::MAX));
            let direct = concorde_resolve::twin::resolve_item_value(d.r, &arena, owner, syms).and_then(|r| {
                let it = res::payload(r);
                (res::class(r) == res::DEF && w.kind(it) == dk::CONST).then_some(it)
            });
            match direct {
                Some(it) => it,
                None => {
                    let syms: Vec<u32> = name.split("::").map(symbol).collect::<Option<_>>()?;
                    return resolve_path_const_val(d, w, facts, tcx, owner, false, &syms, depth);
                }
            }
        } else {
            unqualified(symbol(name)?)?
        };
        if let Some(&(_, v)) = values.borrow().iter().find(|&&(d, _)| d == it) {
            return Some(v as i128);
        }
        let v = const_item_value_depth(d, w, facts, tcx, it, depth + 1)?;
        values.borrow_mut().push((it, v));
        Some(v as i128)
    })
}

/// Strips `<...>` from qualified inherent const paths in expression position (`<U128>::LIMBS` -> `U128::LIMBS`,
/// `<::krate::U128>::LIMBS` -> `::krate::U128::LIMBS`).
fn strip_angle_const_paths<'a>(toks: &'a [String]) -> std::borrow::Cow<'a, [String]> {
    if !toks.iter().any(|t| t == "<") {
        return std::borrow::Cow::Borrowed(toks);
    }
    let is_ident = |s: &str| s.starts_with(|c: char| c.is_ascii_alphabetic() || c == '_');
    let mut out: Vec<String> = Vec::with_capacity(toks.len());
    let mut i = 0;
    while i < toks.len() {
        let prev_is_expr_end = out.last().is_some_and(|p| {
            is_ident(p) || p.starts_with(|c: char| c.is_ascii_digit()) || p == ")" || p == ":"
        });
        if !prev_is_expr_end && toks[i] == "<" {
            let mut j = i + 1;
            if j + 1 < toks.len() && toks[j] == ":" && toks[j + 1] == ":" {
                j += 2;
            }
            if j < toks.len() && is_ident(&toks[j]) {
                j += 1;
                while j + 2 < toks.len() && toks[j] == ":" && toks[j + 1] == ":" && is_ident(&toks[j + 2]) {
                    j += 3;
                }
                if j + 3 < toks.len()
                    && toks[j] == ">"
                    && toks[j + 1] == ":"
                    && toks[j + 2] == ":"
                    && is_ident(&toks[j + 3])
                {
                    out.extend(toks[i + 1..j].iter().cloned());
                    i = j + 1;
                    continue;
                }
            }
        }
        out.push(toks[i].clone());
        i += 1;
    }
    std::borrow::Cow::Owned(out)
}

/// Replaces leading-`::` global paths (`::krate::Type::CONST`) in expression position with their decimal literal.
fn fold_global_const_paths<'a>(
    toks: &'a [String],
    eval: &dyn Fn(&[&str]) -> Option<i128>,
) -> std::borrow::Cow<'a, [String]> {
    let mut has_global = false;
    for w in toks.windows(2) {
        if w[0] == ":" && w[1] == ":" {
            has_global = true;
            break;
        }
    }
    if !has_global {
        return std::borrow::Cow::Borrowed(toks);
    }
    let is_ident = |s: &str| s.starts_with(|c: char| c.is_ascii_alphabetic() || c == '_');
    let mut out: Vec<String> = Vec::with_capacity(toks.len());
    let mut i = 0;
    while i < toks.len() {
        let prev_is_expr_end = out.last().is_some_and(|p| {
            is_ident(p) || p.starts_with(|c: char| c.is_ascii_digit()) || p == ")" || p == ":"
        });
        if !prev_is_expr_end
            && i + 2 < toks.len()
            && toks[i] == ":"
            && toks[i + 1] == ":"
            && is_ident(&toks[i + 2])
        {
            let mut segs: Vec<&str> = vec![toks[i + 2].as_str()];
            let mut j = i + 3;
            while j + 2 < toks.len() && toks[j] == ":" && toks[j + 1] == ":" && is_ident(&toks[j + 2]) {
                segs.push(toks[j + 2].as_str());
                j += 3;
            }
            if segs.len() >= 2
                && let Some(v) = eval(&segs)
            {
                out.push(v.to_string());
                i = j;
                continue;
            }
        }
        out.push(toks[i].clone());
        i += 1;
    }
    std::borrow::Cow::Owned(out)
}

/// Looks up a crate root module (`parent == u32::MAX`, `kind == dk::MOD`, matching `name`) in O(`n_crates`) via
/// `r.croot_def` instead of linearly scanning all `d.defs`.
pub(super) fn find_root_mod<'a>(d: &'a Dump<'_>, name: u32) -> Option<&'a concorde_resolve::output::Def> {
    for &id in d.r.croot_def.as_slice() {
        if let Some(def) = d.defs.get(id as usize)
            && def.parent == u32::MAX
            && def.kind == dk::MOD
            && def.name == name
            && def.cidx != u32::MAX
        {
            return Some(def);
        }
    }
    None
}

/// Resolves a qualified path `segs` (`crate::Limb::BITS`, `::crypto_bigint::Limb::BITS`, `Limb::BITS`, `Self::BITS`)
/// to its integer value when it names a `dk::CONST` or an inherent associated constant (`dk::ASSOC_CONST`).
#[allow(clippy::too_many_arguments)]
fn resolve_path_const_val(
    d: &Dump<'_>,
    w: &World,
    facts: &crate::facts::Facts,
    tcx: &Tcx,
    owner: u32,
    global: bool,
    segs: &[u32],
    depth: u8,
) -> Option<i128> {
    if segs.len() < 2 || depth > 4 {
        return None;
    }
    let inherent_assoc_const = |ty: u32, sym: u32| -> Option<u32> {
        let simp = concorde_ty::solve_cpu::simp_of(tcx, ty);
        let recs = facts.inherent.get(&simp)?;
        let key = concorde_ty::solve_cpu::world::NS_VALUE | (sym & 0x7FFF_FFFF);
        recs.iter().find_map(|&ri| w.assoc.get(&(w.impls[ri as usize].def, key)).copied())
    };
    let r = d.r;
    let def_rec = d.defs.get(owner as usize)?;
    if !global && segs.len() == 2 && segs[0] == concorde_lex::sym::KW_SELF_UPPER {
        let mut cur = owner;
        for _ in 0..4 {
            if cur == u32::MAX {
                break;
            }
            if w.kind(cur) == dk::IMPL {
                let ty = w.ty_of[cur as usize];
                if ty != 0
                    && let Some(it) = inherent_assoc_const(ty, segs[1])
                {
                    return const_item_value_depth(d, w, facts, tcx, it, depth + 1).map(i128::from);
                }
                break;
            }
            cur = d.defs.get(cur as usize)?.parent;
        }
        return None;
    }
    let mut cur_cidx = def_rec.module;
    let mut start = 0usize;
    if global {
        cur_cidx = find_root_mod(d, segs[0])?.cidx;
        start = 1;
    } else if segs[0] == concorde_lex::sym::KW_CRATE {
        let croot = r.croot.as_slice().get(def_rec.krate as usize).copied().unwrap_or(u32::MAX);
        if croot == u32::MAX {
            return None;
        }
        cur_cidx = croot;
        start = 1;
    } else if segs[0] == concorde_lex::sym::KW_SELF_LOWER {
        start = 1;
    } else {
        while start + 1 < segs.len() && segs[start] == concorde_lex::sym::KW_SUPER {
            let def_id = r.cont_def.as_slice().get(cur_cidx as usize).copied().unwrap_or(u32::MAX);
            let cur_def = d.defs.get(def_id as usize)?;
            cur_cidx = d.defs.get(cur_def.parent as usize)?.cidx;
            start += 1;
        }
    }
    for idx in start..segs.len() - 1 {
        let mut found = lookup_mod_def(r, cur_cidx, NS_TYPE, segs[idx], |_| true);
        if found.is_none() && idx == 0 && !global {
            found = find_root_mod(d, segs[0]).map(|x| x.id);
        }
        let target = found?;
        let dk_ = w.kind(target);
        if dk_ == dk::MOD {
            cur_cidx = d.defs.get(target as usize)?.cidx;
            continue;
        }
        if idx + 2 == segs.len() && matches!(dk_, dk::TY_ALIAS | dk::STRUCT | dk::ENUM | dk::UNION) {
            let last_sym = segs[segs.len() - 1];
            let alias_ty = if dk_ == dk::TY_ALIAS { w.ty_of[target as usize] } else { 0 };
            let simp = if dk_ == dk::TY_ALIAS {
                concorde_ty::solve_cpu::simp_of(tcx, alias_ty)
            } else {
                (14u32 << 24) | (target & 0xFF_FFFF)
            };
            if let Some(recs) = facts.inherent.get(&simp) {
                let key = concorde_ty::solve_cpu::world::NS_VALUE | (last_sym & 0x7FFF_FFFF);
                if let Some((imp_def, it)) = recs
                    .iter()
                    .find_map(|&ri| {
                        let imp_def = w.impls[ri as usize].def;
                        w.assoc.get(&(imp_def, key)).copied().map(|it| (imp_def, it))
                    })
                {
                    if let Some(v) = const_item_value_depth(d, w, facts, tcx, it, depth + 1) {
                        return Some(i128::from(v));
                    }
                    // Instantiated inherent assoc const forwarding a const generic param of the impl's ADT
                    // (e.g. `U128::LIMBS` where `type U128 = Uint<2>` and `impl<const LIMBS: usize> Uint<LIMBS> { pub const LIMBS: usize = LIMBS; }`).
                    if dk_ == dk::TY_ALIAS
                        && alias_ty != 0
                        && (alias_ty as usize) < tcx.n_ents()
                        && tcx.kind(alias_ty) == tk::ADT
                        && let Some(v) = instantiated_const_param_assoc(d, w, facts, tcx, imp_def, it, alias_ty)
                    {
                        return Some(v);
                    }
                }
            }
        }
        return None;
    }
    let it = find_const_in_mod(r, w, cur_cidx, *segs.last()?)?;
    const_item_value_depth(d, w, facts, tcx, it, depth + 1).map(i128::from)
}

/// Evaluates an inherent associated const `it` of `imp_def` whose initializer is a bare const-param identifier
/// (e.g. `impl<const LIMBS: usize> Uint<LIMBS> { pub const LIMBS: usize = LIMBS; }`) instantiated at concrete `adt_ty`.
fn instantiated_const_param_assoc(
    d: &Dump<'_>,
    w: &World,
    facts: &crate::facts::Facts,
    tcx: &Tcx,
    imp_def: u32,
    it: u32,
    adt_ty: u32,
) -> Option<i128> {
    let node = w.defs.get(it as usize)?.node;
    if node == u32::MAX {
        return None;
    }
    let init = d.children(node).into_iter().find(|&c| d.kind(c) == k::CONST_INIT)?;
    let p = &d.c.parsed;
    let (t0, t1) = (p.ast.tok_lo.as_slice()[init as usize] as usize, p.ast.tok_hi.as_slice()[init as usize] as usize);
    if t1 != t0 + 1 || p.lex.kind.as_slice()[t0] != concorde_lex::TokenKind::Ident as u8 {
        return None;
    }
    let sym = p.lex.aux.as_slice()[t0];
    let pds = facts.param_defs.get(&imp_def)?;
    let param_idx = pds
        .iter()
        .position(|&pd| w.kind(pd) == dk::CONST_PARAM && w.defs[pd as usize].name == sym)? as u32;
    let imp_self = w.ty_of[imp_def as usize];
    if imp_self == 0 || (imp_self as usize) >= tcx.n_ents() || tcx.kind(imp_self) != tk::ADT {
        return None;
    }
    let imp_args = tcx.list(tcx.ent(imp_self)[2]);
    let adt_args = tcx.list(tcx.ent(adt_ty)[2]);
    if imp_args.len() != adt_args.len() {
        return None;
    }
    let pos = imp_args.iter().position(|&a| {
        a & CONST_TAG != 0 && {
            let l = tcx.list(a & !CONST_TAG);
            l.len() >= 2 && l[0] == ck::PARAM && l[1] == param_idx
        }
    })?;
    let val = adt_args[pos];
    if val & CONST_TAG == 0 {
        return None;
    }
    let vl = tcx.list(val & !CONST_TAG);
    if vl.len() >= 4 && vl[0] == ck::VALUE {
        let bits = (vl[2] as u64) | ((vl[3] as u64) << 32);
        return Some(i128::from(bits));
    }
    None
}

/// The value of const item `it` of an integer type whose initializer is an expression of literals, primitive
/// `MAX`/`MIN`/`BITS`, casts, or module-local const items (`u8::MAX as usize + 1`, `RADIX + 1`), as the bits of its
/// type (`!0` of a `u64` is `u64::MAX`); `None` for a negative value of a signed type and anything else.
pub(super) fn const_item_value(d: &Dump<'_>, w: &World, facts: &crate::facts::Facts, tcx: &Tcx, it: u32) -> Option<u64> {
    const_item_value_depth(d, w, facts, tcx, it, 0)
}

fn const_item_value_depth(
    d: &Dump<'_>,
    w: &World,
    facts: &crate::facts::Facts,
    tcx: &Tcx,
    it: u32,
    depth: u8,
) -> Option<u64> {
    if depth > 4 {
        return None;
    }
    let t = w.ty_of[it as usize];
    if t == 0 || t as usize >= tcx.n_ents() {
        return None;
    }
    let [kind, width, ..] = tcx.ent(t);
    // Widths 0-5: 8, 16, 32, 64, 128 bits and the pointer's.
    let bits = match (kind, width) {
        (tk::INT | tk::UINT, 0..=3) => 8u32 << width,
        (tk::INT | tk::UINT, 5) => 64,
        _ => return None,
    };
    let node = w.defs[it as usize].node;
    if node == u32::MAX {
        return None;
    }
    let init = d.children(node).into_iter().find(|&c| d.kind(c) == k::CONST_INIT)?;
    let p = &d.c.parsed;
    let (t0, t1) = (p.ast.tok_lo.as_slice()[init as usize] as usize, p.ast.tok_hi.as_slice()[init as usize] as usize);
    let v = eval_const_span(d, w, facts, tcx, it, t0, t1, &[], depth)?;
    let mask = if bits == 64 { u64::MAX as i128 } else { (1i128 << bits) - 1 };
    match kind {
        tk::UINT if v >= 0 && v <= mask => Some(v as u64),
        tk::UINT if v < 0 && v >= -(mask + 1) => Some((v & mask) as u64),
        tk::INT if v >= 0 && v <= mask >> 1 => Some(v as u64),
        _ => None,
    }
}

/// The value of the const item `it` when its initializer is an integer expression of literals (`pub const OUT_LEN: usize
/// = 32;`).
fn item_value(d: &Dump<'_>, it: u32) -> Option<u64> {
    let node = d.defs.get(it as usize).filter(|def| def.id == it)?.node;
    if node == u32::MAX {
        return None;
    }
    let init = d.children(node).into_iter().last().filter(|&c| !is_type(d.kind(c)))?;
    literal_len(d, init)
}

/// A `usize` value const.
pub(super) fn usize_value(tcx: &mut Tcx, v: u64) -> u32 {
    CONST_TAG | tcx.intern_list(&[ck::VALUE, concorde_ty::consts::ty::UINT0 + 5, v as u32, (v >> 32) as u32])
}

pub(super) fn lookup_mod_def(r: &Resolved, cidx: u32, ns: u32, name: u32, ok: impl Fn(u32) -> bool) -> Option<u32> {
    if cidx == u32::MAX {
        return None;
    }
    let sh = r.params.sym_bits;
    let key = ((cidx as u64) << (sh + 2)) | ((ns as u64) << sh) | name as u64;
    let keys = &r.ekey.as_slice()[..r.n(slot::ENTRIES)];
    let vals = r.eval.as_slice();
    let first = keys.partition_point(|&k| k < key);
    (first..keys.len())
        .take_while(|&e| keys[e] == key)
        .map(|e| vals[e])
        .find_map(|rs| {
            (rs != 0 && rs != ABSENT && res::class(rs) == res::DEF && ok(res::payload(rs))).then(|| res::payload(rs))
        })
}

pub(super) fn find_const_in_mod(r: &Resolved, w: &World, cidx: u32, name: u32) -> Option<u32> {
    lookup_mod_def(r, cidx, NS_VALUE, name, |d| w.kind(d) == dk::CONST)
}

pub(super) fn eval_const_item(
    d: &Dump<'_>,
    w: &World,
    facts: &crate::facts::Facts,
    tcx: &mut Tcx,
    it: u32,
    try_item_val: bool,
) -> u32 {
    let val = if try_item_val { item_value(d, it) } else { None }.or_else(|| const_item_value(d, w, facts, tcx, it));
    match val {
        Some(v) => usize_value(tcx, v),
        None => CONST_TAG | tcx.intern_list(&[ck::UNEVAL, it, 0, CONST_ITEM]),
    }
}

pub(super) fn last_path_seg(d: &Dump<'_>, n: u32) -> Option<u32> {
    super::kids_iter(d, n).filter(|&c| d.kind(c) == k::PATH_SEG).last()
}

pub(super) fn seg_type_args(d: &Dump<'_>, n: u32) -> Vec<u32> {
    last_path_seg(d, n)
        .map(|s| {
            super::kids_iter(d, s)
                .filter(|&c| !matches!(d.kind(c), k::LIFETIME | k::ASSOC_BINDING))
                .collect()
        })
        .unwrap_or_default()
}

pub(super) fn paren_bound_tys(d: &Dump<'_>, seg: u32) -> (Vec<u32>, Option<u32>) {
    let mut tys = d.children(seg);
    tys.retain(|&c| is_type(d.kind(c)));
    let ret = if d.flags(seg) & k::F_HAS_RET != 0 { tys.pop() } else { None };
    (tys, ret)
}

pub(super) fn identity_args(facts: &crate::facts::Facts, w: &World, tcx: &mut Tcx, def: u32) -> u32 {
    if w.gen_total[def as usize] > 0 {
        let id = crate::prep::synth::identity(facts, w, tcx, def, facts.impl_sym);
        tcx.intern_list(&id)
    } else {
        0
    }
}

pub(super) fn param_default_of(facts: &crate::facts::Facts, owner: u32, idx: u32) -> Option<u32> {
    facts
        .param_defs
        .get(&owner)?
        .iter()
        .find(|&&d| facts.param_index.get(&d) == Some(&idx))
        .and_then(|d| facts.param_default.get(d).copied())
}

fn find_const_in_scope(d: &Dump<'_>, w: &World, owner: u32, module: u32, name: u32) -> Option<u32> {
    if let Some(value) = super::super::block_value(d, owner, name) {
        let it = res::payload(value);
        return (res::class(value) == res::DEF && w.kind(it) == dk::CONST).then_some(it);
    }
    let r = d.r;
    if module == u32::MAX {
        return None;
    }
    if let Some(it) = find_const_in_mod(r, w, module, name) {
        return Some(it);
    }
    let n_globs = r.n(slot::GLOBS);
    let (gseg, gtarget) = (r.gseg.as_slice(), r.gtarget.as_slice());
    let mut queue = [0u32; 16];
    queue[0] = module;
    let (mut head, mut qlen) = (0usize, 1usize);
    while head < qlen {
        let cur = queue[head] as usize;
        head += 1;
        let Some(&[lo, hi]) = gseg.get(cur) else {
            continue;
        };
        let hi = (hi as usize).min(n_globs);
        for gp in (lo as usize)..hi {
            let res0 = gtarget[gp];
            if res0 == 0 || res0 == ABSENT {
                continue;
            }
            let target = res0 - 1;
            if queue[..qlen].contains(&target) {
                continue;
            }
            if let Some(it) = find_const_in_mod(r, w, target, name) {
                return Some(it);
            }
            if qlen < queue.len() {
                queue[qlen] = target;
                qlen += 1;
            }
        }
    }
    None
}

fn len_item_in_scope_node(d: &Dump<'_>, w: &World, owner: u32, module: u32, n: u32) -> Option<u32> {
    let p = &d.c.parsed;
    let (mut t0, mut t1) = (p.ast.tok_lo.as_slice()[n as usize] as usize, p.ast.tok_hi.as_slice()[n as usize] as usize);
    let kinds = p.lex.kind.as_slice();
    if t1 >= t0 + 3
        && kinds[t0] == concorde_lex::TokenKind::OpenBrace as u8
        && kinds[t1 - 1] == concorde_lex::TokenKind::CloseBrace as u8
    {
        t0 += 1;
        t1 -= 1;
    }
    if t1 != t0 + 1 || kinds[t0] != concorde_lex::TokenKind::Ident as u8 {
        return None;
    }
    find_const_in_scope(d, w, owner, module, p.lex.aux.as_slice()[t0])
}

/// The const item a single-identifier `ARRAY_LEN` / `CONST_ARG` leaf names in `owner`'s scope (the header resolver
/// has no `Res` for the leaf's tokens): checks enclosing blocks before `module`'s own entries, explicit `use`s, and globs.
pub(super) fn len_item_in_scope(d: &Dump<'_>, w: &World, owner: u32, module: u32, n: u32) -> Option<u32> {
    len_item_in_scope_node(d, w, owner, module, n).or_else(|| {
        let inner = unwrap_const_expr_node(d, n);
        (inner != n).then(|| len_item_in_scope_node(d, w, owner, module, inner)).flatten()
    })
}

/// Rewrites `ERROR(const-expr)` const-parameter defaults in `facts.param_default` (e.g.
/// `struct ObjectIdentifier<const MAX_SIZE: usize = DEFAULT_MAX_SIZE>`) to concrete values, `CONST_ITEM`s, or
/// anonymous consts so omitted default arguments resolve cleanly in both headers and bodies.
pub(super) fn rewrite_param_defaults(
    dump: &Dump<'_>,
    paths: &PathRes<'_>,
    facts: &mut crate::facts::Facts,
    w: &World,
    tcx: &mut Tcx,
    sites: &mut Vec<(u32, u32)>,
) {
    let mut todo: Vec<u32> = facts
        .param_default
        .iter()
        .filter_map(|(&id, &val)| (val & CONST_TAG != 0 && is_expr(tcx, val)).then_some(id))
        .collect();
    if todo.is_empty() {
        return;
    }
    todo.sort_unstable();
    for id in todo {
        let Some(def) = dump.defs.get(id as usize).filter(|d| d.id == id) else { continue };
        if def.kind != dk::CONST_PARAM || def.node == u32::MAX {
            continue;
        }
        let Some(last) = dump.children(def.node).into_iter().rev().find(|&c| dump.kind(c) == k::CONST_ARG) else {
            continue;
        };
        let module = if def.module != u32::MAX {
            def.module
        } else {
            dump.defs.get(def.parent as usize).map_or(u32::MAX, |p| p.module)
        };
        let item = paths
            .get(last)
            .and_then(|rs| (res::class(rs) == res::DEF && w.kind(res::payload(rs)) == dk::CONST).then(|| res::payload(rs)))
            .or_else(|| len_item_in_scope(dump, w, id, module, last));
        let rewritten = if let Some(v) = literal_len(dump, last) {
            Some(usize_value(tcx, v))
        } else if let Some(it) = item {
            Some(eval_const_item(dump, w, facts, tcx, it, false))
        } else if def.parent != u32::MAX {
            sites.push((def.parent, last));
            Some(CONST_TAG | tcx.intern_list(&[ck::UNEVAL, def.parent, 0, 3 | last << 2]))
        } else {
            None
        };
        if let Some(new_val) = rewritten {
            facts.param_default.insert(id, new_val);
        }
    }
}

/// Evaluates a `typenum`-style binary type-level unsigned integer (`UTerm`, `UInt<U, B0 | B1>`) to its `u64` value.
pub(super) fn typenum_uint_value(w: &World, facts: &crate::facts::Facts, tcx: &Tcx, t: u32, depth: u32) -> Option<u64> {
    if depth > 64 || t == 0 || t & CONST_TAG != 0 || tcx.kind(t) != tk::ADT {
        return None;
    }
    let e = tcx.ent(t);
    let name = facts.syms.get(w.defs.get(e[1] as usize)?.name as usize)?.as_str();
    match name {
        "UTerm" => Some(0),
        "UInt" => {
            let args = tcx.list(e[2]);
            let (hi, bit_ty) = (*args.first()?, *args.get(1)?);
            if bit_ty & CONST_TAG != 0 || tcx.kind(bit_ty) != tk::ADT {
                return None;
            }
            let bit_name = facts.syms.get(w.defs.get(tcx.ent(bit_ty)[1] as usize)?.name as usize)?.as_str();
            let bit = match bit_name {
                "B0" => 0u64,
                "B1" => 1u64,
                _ => return None,
            };
            typenum_uint_value(w, facts, tcx, hi, depth + 1)?.checked_mul(2)?.checked_add(bit)
        }
        _ => None,
    }
}


/// Zero-alloc fast parse for single-token plain unsigned ASCII decimal integer literals (`0..=999_999_999_999_999_999`),
/// which `concorde_ty::const_expr::eval` always accepts without needing token `String` allocations.
#[inline]
fn plain_decimal_discr(bytes: &[u8]) -> Option<i128> {
    if bytes.is_empty() || bytes.len() > 18 {
        return None;
    }
    bytes.iter().try_fold(0u64, |n, &b| b.is_ascii_digit().then(|| n * 10 + u64::from(b - b'0'))).map(i128::from)
}

/// Checks one `dk::VARIANT` def for explicit discriminant expressions (`Bar = 3`, `Baz = { let x = 1; 3 }`),
/// recording folded header values in `discr.values` and deferring non-literal ones into `discr.sites`.
#[inline]
pub(in crate::prep) fn check_variant_discriminants(
    dump: &Dump<'_>,
    head: &[u32],
    size: &[u32],
    tok_lo: &[u32],
    tok_hi: &[u32],
    lex_lo: &[u32],
    lex_hi: &[u32],
    src: &[u8],
    def_id: u32,
    node: usize,
    toks: &mut Vec<String>,
    discr: &mut super::super::tail::Discriminants,
) {
    let p = &dump.c.parsed;
    let end = node + size[node].max(1) as usize;
    let mut c = node + 1;
    while c < end {
        if k::kind_of(head[c]) == k::DISCR {
            let (t0, t1) = (tok_lo[c] as usize, tok_hi[c] as usize);
            if t1 == t0 + 1 {
                let (lo, hi) = (lex_lo[t0] as usize, lex_hi[t0] as usize);
                if let Some(v) = src.get(lo..hi).and_then(plain_decimal_discr) {
                    discr.values.insert(def_id, Some(v));
                    return;
                }
            }
            toks.clear();
            toks.extend((t0..t1).map(|t| p.tok_text(t)));
            let v = concorde_ty::const_expr::eval(toks);
            discr.values.insert(def_id, v);
            if v.is_none() {
                discr.sites.push((def_id, c as u32));
            }
            return;
        }
        c += size[c].max(1) as usize;
    }
}

