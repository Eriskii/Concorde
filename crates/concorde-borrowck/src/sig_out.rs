//! Signature output-atom extraction, wrapper/tuple lifetime splitting, and multi-region ADT leading-lifetime splits.

use crate::sig::{A_ANY, A_PARAM, A_STATIC, Arena, Scope, W, is_elided, is_ty, reaches};
use concorde_syntax::ast as k;

/// Recursively unwraps single-arg wrapper ADTs (`Pin`, `Option`) and tuples whose other elements carry zero
/// region atoms to find a unique inner non-pin `TY_REF`.
pub(crate) fn single_ref_in_wrapper(wk: &mut W<'_, '_>, t: u32, depth: u32) -> Option<u32> {
    if depth > 4 {
        return None;
    }
    let ar = wk.ar;
    let t = ar.strip_parens(t);
    if ar.kind(t) == k::TY_PATH && ar.flags(t) & k::F_QSELF == 0 {
        return single_ref_wrapper_arg(ar, t)
            .or_else(|| single_arg_wrapper_ty(ar, t).and_then(|inner| single_ref_in_wrapper(wk, inner, depth + 1)));
    }
    if ar.kind(t) == k::TY_TUPLE {
        let mut only_carrying = None;
        let mut probe = vec![];
        for c in ar.kids(t).filter(|&c| is_ty(ar.kind(c))) {
            probe.clear();
            wk.atoms(c, &mut probe);
            if !probe.is_empty() {
                if only_carrying.is_some() {
                    return None;
                }
                only_carrying = Some(c);
            }
        }
        let elem = ar.strip_parens(only_carrying?);
        return if ar.is_plain_ref(elem) { Some(elem) } else { single_ref_in_wrapper(wk, elem, depth + 1) };
    }
    None
}

/// If `TY_PATH` `t` has no lifetime args and exactly one type arg, returns that type arg.
pub(crate) fn single_arg_wrapper_ty(ar: Arena<'_>, t: u32) -> Option<u32> {
    let seg = ar.last_plain_seg(t)?;
    let (lts, tys) = ar.seg_lts_tys(seg);
    (lts.is_empty() && tys.len() == 1).then(|| tys[0])
}

/// If `TY_PATH` `t` has no lifetime args and at least one type arg where the first is a non-pin `TY_REF`
/// (e.g. `Option<&T>`, `Result<&T, E>`), returns `(first_ref, extra_type_args)`.
pub(crate) fn ref_wrapper_arg_with_extras(ar: Arena<'_>, t: u32) -> Option<(u32, Vec<u32>)> {
    let seg = ar.last_plain_seg(t)?;
    let (lts, tys) = ar.seg_lts_tys(seg);
    if !lts.is_empty() || tys.is_empty() {
        return None;
    }
    let ft = ar.strip_parens(tys[0]);
    ar.is_plain_ref(ft).then(|| (ft, tys[1..].to_vec()))
}

/// If `TY_PATH` `t` has no lifetime args and exactly one type arg which is a non-pin `TY_REF`, returns that node.
pub(crate) fn single_ref_wrapper_arg(ar: Arena<'_>, t: u32) -> Option<u32> {
    let ft = ar.strip_parens(single_arg_wrapper_ty(ar, t)?);
    ar.is_plain_ref(ft).then_some(ft)
}

/// If `t` is a multi-region ADT path `Adt<'a, Rest...>` (leading lifetime `'a` plus other region atoms),
/// returns `Some((top_lt, inner_atoms))`.
pub(crate) fn adt_leading_lt_split(wk: &mut W<'_, '_>, t: u32) -> Option<(u64, Vec<u64>)> {
    let seg = wk.ar.last_plain_seg(t)?;
    let (lts, tys) = wk.ar.seg_lts_tys(seg);
    if lts.is_empty() || (lts.len() < 2 && tys.is_empty()) {
        return None;
    }
    let top = wk.lifetime(Some(lts[0]));
    let mut inner = vec![];
    for &lt in &lts[1..] {
        inner.push(wk.lifetime(Some(lt)));
    }
    for &ty in tys.as_slice() {
        wk.atoms(ty, &mut inner);
    }
    (!inner.is_empty()).then_some((top, inner))
}

/// If compound return type `rt` uses `&self`'s outer lifetime `slt` *only* on `TY_REF` nodes alongside other
/// regions (`'tcx`), returns `Some(([slt], other_atoms))` so non-ref bindings extracted from `rt` drop `&self`.
pub(crate) fn ref_only_self_lt_split(
    wk: &mut W<'_, '_>,
    rt: u32,
    slt: u64,
    elided_to: u64,
) -> Option<(Vec<u64>, Vec<u64>)> {
    if elided_to != slt {
        return None;
    }
    let ar = wk.ar;
    let t = ar.strip_parens(rt);
    if matches!(ar.kind(t), k::TY_REF | k::TY_IMPL | k::TY_DYN)
        || (ar.kind(t) == k::TY_PATH && ar.flags(t) & k::F_QSELF == 0 && single_ref_wrapper_arg(ar, t).is_some())
    {
        return None;
    }
    let mut saw_ref_slt = false;
    let mut other = vec![];
    fn walk(wk: &mut W<'_, '_>, t: u32, slt: u64, saw: &mut bool, other: &mut Vec<u64>, depth: u32) -> bool {
        if depth > 16 || wk.budget == 0 {
            return false;
        }
        wk.budget -= 1;
        let ar = wk.ar;
        let t = ar.strip_parens(t);
        match ar.kind(t) {
            k::TY_REF => {
                let (lt, inner) = ar.ref_parts(t);
                let a = wk.lifetime(lt);
                if a == slt || is_elided(a) {
                    *saw = true;
                } else if a != A_STATIC {
                    other.push(a);
                }
                inner.is_none_or(|x| walk(wk, x, slt, saw, other, depth + 1))
            }
            k::TY_PATH => {
                let fl = ar.flags(t);
                if fl & k::F_QSELF != 0 {
                    return false;
                }
                let mut first = true;
                for c in ar.kids(t).filter(|&c| ar.kind(c) == k::PATH_SEG) {
                    if ar.flags(c) & k::F_PAREN_ARGS != 0 {
                        return false;
                    }
                    if first {
                        first = false;
                        let s = ar.payload(c);
                        if s == ar.sym_self && fl & k::F_GLOBAL == 0 {
                            return false;
                        }
                        if wk.sc.params.contains(&s) && fl & k::F_GLOBAL == 0 {
                            other.push(A_PARAM | s as u64);
                        }
                    }
                    let mut ok = true;
                    ar.for_seg_args(c, |a| {
                        if !ok {
                            return;
                        }
                        match ar.kind(a) {
                            k::LIFETIME => {
                                let x = wk.lifetime(Some(a));
                                if x == slt || is_elided(x) {
                                    ok = false;
                                } else if x != A_STATIC {
                                    other.push(x);
                                }
                            }
                            kd if is_ty(kd) => ok = walk(wk, a, slt, saw, other, depth + 1),
                            _ => ok = false,
                        }
                    });
                    if !ok {
                        return false;
                    }
                }
                true
            }
            k::TY_TUPLE | k::TY_SLICE | k::TY_ARRAY | k::TY_PAREN => {
                ar.kids(t).filter(|&c| is_ty(ar.kind(c))).all(|c| walk(wk, c, slt, saw, other, depth + 1))
            }
            k::TY_PTR | k::TY_NEVER => true,
            _ => false,
        }
    }
    (walk(wk, t, slt, &mut saw_ref_slt, &mut other, 0) && saw_ref_slt && !other.is_empty())
        .then_some((vec![slt], other))
}

/// If tuple return type `rt` (`2..=8` elements) uses receiver lifetime `llt` in some elements but not others,
/// returns `Some(([llt], other_atoms, inner_only_mask))` where bit `k` marks elements free of `llt`.
pub(crate) fn tuple_lt_split(
    wk: &mut W<'_, '_>,
    rt: u32,
    llt: u64,
    elided_to: u64,
) -> Option<(Vec<u64>, Vec<u64>, u8)> {
    let ar = wk.ar;
    let raw_t = ar.strip_parens(rt);
    let mut other = vec![];
    let mut raw = vec![];
    let t = if ar.kind(raw_t) == k::TY_TUPLE {
        raw_t
    } else if let Some(seg) = ar.last_plain_seg(raw_t) {
        // Also split `Result<(A, B), E>` / `Option<(A, B)>` when `E` does not mention `llt`
        // (e.g. `wast`'s `resolve_type_use<'b, T>(&self, ty: &'b mut TypeUse<'a, T>) -> Result<(&'b Index<'a>, Option<T>), Error>`).
        let (lts, tys) = ar.seg_lts_tys(seg);
        if !lts.is_empty() || tys.is_empty() {
            return None;
        }
        let first = ar.strip_parens(tys[0]);
        if ar.kind(first) != k::TY_TUPLE {
            return None;
        }
        for &extra in &tys[1..] {
            raw.clear();
            wk.atoms(extra, &mut raw);
            for &a in &raw {
                let a = if is_elided(a) { elided_to } else { a };
                if a == llt || a == A_ANY || reaches(wk.sc, llt, a) {
                    return None;
                }
                if a != A_STATIC {
                    other.push(a);
                }
            }
        }
        first
    } else {
        return None;
    };
    let mut elems = [0u32; 8];
    let mut n = 0usize;
    for c in ar.kids(t).filter(|&c| is_ty(ar.kind(c))) {
        if n >= 8 {
            return None;
        }
        elems[n] = c;
        n += 1;
    }
    if n < 2 {
        return None;
    }
    let (mut mask, mut saw_with) = (0u8, false);
    for (k, &el) in elems[..n].iter().enumerate() {
        raw.clear();
        wk.atoms(el, &mut raw);
        let mut has_llt = false;
        for &a in &raw {
            let a = if is_elided(a) { elided_to } else { a };
            if a == llt || a == A_ANY || reaches(wk.sc, llt, a) {
                has_llt = true;
            } else if a != A_STATIC {
                other.push(a);
            }
        }
        if has_llt {
            saw_with = true;
        } else {
            mask |= 1u8 << k;
        }
    }
    (saw_with && mask != 0 && !other.is_empty()).then_some((vec![llt], other, mask))
}

/// Whether `rt` is an RPIT/RPITIT `impl Future<Output = T>` or `impl IntoFuture<Output = T>` (with `Output = ...`
/// equality binding), given `future_syms = ["Output", "Future", "IntoFuture"]`.
pub(crate) fn is_impl_future_ret(ar: Arena<'_>, rt: u32, future_syms: [u32; 3]) -> bool {
    let [sym_out, sym_fut, sym_into_fut] = future_syms;
    if sym_out == u32::MAX || (sym_fut == u32::MAX && sym_into_fut == u32::MAX) {
        return false;
    }
    let t = ar.strip_parens(rt);
    if ar.kind(t) != k::TY_IMPL {
        return false;
    }
    for b in ar.kids(t).filter(|&b| ar.kind(b) == k::TRAIT_BOUND) {
        for s in ar.kids(b).filter(|&s| ar.kind(s) == k::PATH_SEG) {
            let ps = ar.payload(s);
            if (sym_fut != u32::MAX && ps == sym_fut) || (sym_into_fut != u32::MAX && ps == sym_into_fut) {
                let mut found = false;
                ar.for_seg_args(s, |a| {
                    if ar.kind(a) == k::ASSOC_BINDING
                        && ar.payload(a) == sym_out
                        && ar.flags(a) & k::F_ASSOC_BOUND == 0
                    {
                        found = true;
                    }
                });
                if found {
                    return true;
                }
            }
        }
    }
    false
}

/// The output's atoms by bucket `(top, inner, split_kind)`, elided lifetimes replaced by `elided_to`.
/// `split_kind`: `0` = none, `1` = `impl Trait<Assoc = T>` iterator/assoc split, `2` = `impl [Into]Future<Output = T>`.
pub(crate) fn output_atoms(
    wk: &mut W<'_, '_>,
    rt: u32,
    elided_to: u64,
    sc: &Scope,
    edition_2024: bool,
    future_syms: [u32; 3],
) -> (Vec<u64>, Vec<u64>, u8) {
    let ar = wk.ar;
    let fix = |mut v: Vec<u64>| -> Vec<u64> {
        for a in &mut v {
            if is_elided(*a) {
                *a = elided_to;
            }
        }
        v
    };
    let t = ar.strip_parens(rt);
    let opaque = |wk: &mut W<'_, '_>, x: u32| -> Vec<u64> {
        if ar.kind(x) == k::TY_IMPL {
            if let Some(ub) = ar.kids(x).find(|&b| ar.kind(b) == k::USE_BOUND) {
                let mut v = vec![];
                wk.use_bound_atoms(ub, &mut v);
                return v;
            }
            let lts: Vec<u64> =
                ar.kids(x).filter(|&b| ar.kind(b) == k::LIFETIME_BOUND).map(|b| wk.lifetime(Some(b))).collect();
            if !lts.is_empty() {
                return lts;
            }
        }
        if edition_2024 {
            return vec![A_ANY];
        }
        let mut v = vec![];
        wk.atoms(x, &mut v);
        v.extend(sc.params.iter().map(|&p| A_PARAM | p as u64));
        v.extend_from_slice(&sc.self_atoms);
        v
    };
    if ar.kind(t) == k::TY_IMPL {
        // `impl Iterator<Item = T> + 'a` / `impl Future<Output = T> + 'a`:
        // keep associated-type atoms in `TOP` and opaque capture bounds in `INNER`.
        let [sym_out, sym_fut, sym_into_fut] = future_syms;
        let (mut assoc_atoms, mut has_assoc, mut has_future_output) = (vec![], false, false);
        for b in ar.kids(t).filter(|&b| ar.kind(b) == k::TRAIT_BOUND) {
            for s in ar.kids(b).filter(|&s| ar.kind(s) == k::PATH_SEG) {
                let ps = ar.payload(s);
                let is_fut_seg =
                    (sym_fut != u32::MAX && ps == sym_fut) || (sym_into_fut != u32::MAX && ps == sym_into_fut);
                ar.for_seg_args(s, |a| {
                    if ar.kind(a) == k::ASSOC_BINDING {
                        has_assoc = true;
                        if is_fut_seg
                            && sym_out != u32::MAX
                            && ar.payload(a) == sym_out
                            && ar.flags(a) & k::F_ASSOC_BOUND == 0
                        {
                            has_future_output = true;
                        }
                        wk.assoc_binding_atoms(a, &mut assoc_atoms);
                    }
                });
            }
        }
        let v = opaque(wk, t);
        return if has_assoc {
            (fix(assoc_atoms), fix(v), if has_future_output { 2 } else { 1 })
        } else {
            (fix(v), vec![], 0)
        };
    }
    let push_with_impls = |wk: &mut W<'_, '_>, x: u32, out: &mut Vec<u64>, scan_impls: bool| {
        if ar.kind(x) == k::TY_IMPL {
            out.extend(opaque(wk, x));
        } else {
            wk.atoms(x, out);
            if scan_impls {
                ar.for_impls_in(x, |imp| out.extend(opaque(wk, imp)));
            }
        }
    };
    if ar.kind(t) == k::TY_REF {
        let (lt, x) = ar.ref_parts(t);
        let mut inner = vec![];
        if let Some(x) = x {
            push_with_impls(wk, x, &mut inner, false);
        }
        return (fix(vec![wk.lifetime(lt)]), fix(inner), 0);
    }
    // Wrapper like `Option<&'a [mut] T>`, `Result<&'a [mut] T, E>`, or `Option<Result<&'a [mut] T, E>>`.
    let mut cur_w = t;
    for _ in 0..2 {
        let Some(seg) = ar.last_plain_seg(cur_w) else { break };
        let (lts, tys) = ar.seg_lts_tys(seg);
        if lts.is_empty() && !tys.is_empty() {
            let ft = ar.strip_parens(tys[0]);
            if ar.is_plain_ref(ft) {
                let (lt, x) = ar.ref_parts(ft);
                let (mut top, mut inner) = (vec![wk.lifetime(lt)], vec![]);
                if let Some(x) = x {
                    push_with_impls(wk, x, &mut inner, true);
                }
                for &rt in &tys[1..] {
                    push_with_impls(wk, rt, &mut top, true);
                }
                return (fix(top), fix(inner), 0);
            }
            if tys.len() == 1 {
                cur_w = ft;
                continue;
            }
        }
        break;
    }
    // Bare `Self` on `impl<...> Adt<'static, Rest...>` preserves the `TOP` (`'static`) vs `INNER` (`Rest...`) split
    // (e.g. `impl<T> Parser<'static, BufferedInput<T>> { fn new(iter: T) -> Self }` keeps `T` strictly in `OUT.INNER`,
    // without splitting non-`'static` builders like `ImplTraitInTraitCollector<'a, 'tcx>::new(&'a Ocx<'a, 'tcx>) -> Self`
    // where `(&ocx).INNER` mixes `'a` and `'tcx`).
    if ar.single_seg_sym(t, false) == Some(ar.sym_self)
        && let Some((top, ref inner, _)) = sc.self_wrapper
        && top == A_STATIC
    {
        return (vec![], fix(inner.clone()), 0);
    }
    // Borrowed-view / iterator outputs like `Iter<'_, T>`, `Ref<'_, T>`, `Entry<'_, K, V>`, `At<'a, 'tcx>`.
    let mut cur = t;
    for _ in 0..4 {
        let Some(seg) = ar.last_plain_seg(cur) else { break };
        let (lts, tys) = ar.seg_lts_tys(seg);
        if lts.is_empty() && tys.len() == 1 {
            cur = tys[0];
            continue;
        }
        if lts.len() == 1 && tys.len() == 1 {
            let outer_lt = wk.lifetime(Some(lts[0]));
            if let Some((inner_top, mut inner_rest)) = adt_leading_lt_split(wk, tys[0])
                && inner_top != outer_lt
                && inner_rest.contains(&outer_lt)
            {
                inner_rest.push(outer_lt);
                return (fix(vec![inner_top]), fix(inner_rest), 0);
            }
        }
        if !lts.is_empty() && (lts.len() >= 2 || !tys.is_empty()) {
            let top = wk.lifetime(Some(lts[0]));
            let mut inner: Vec<u64> = lts[1..].iter().map(|&lt| wk.lifetime(Some(lt))).collect();
            for &ty in tys.as_slice() {
                wk.atoms(ty, &mut inner);
                ar.for_impls_in(ty, |imp| inner.extend(opaque(wk, imp)));
            }
            if !inner.is_empty() {
                return (fix(vec![top]), fix(inner), 0);
            }
        }
        break;
    }
    // Tuple of split refs / multi-region ADTs (`slice::split_at_mut`, `RefMut::map_split`).
    if ar.kind(t) == k::TY_TUPLE {
        let (mut top, mut inner, mut all_split, mut n_elems) = (vec![], vec![], true, 0usize);
        for c in ar.kids(t).filter(|&c| is_ty(ar.kind(c))) {
            n_elems += 1;
            let sc_el = ar.strip_parens(c);
            if ar.is_plain_ref(sc_el) {
                let (lt, x) = ar.ref_parts(sc_el);
                top.push(wk.lifetime(lt));
                if let Some(x) = x {
                    wk.atoms(x, &mut inner);
                }
            } else if let Some((et, ei)) = adt_leading_lt_split(wk, sc_el) {
                top.push(et);
                inner.extend(ei);
            } else {
                let mut probe = vec![];
                wk.atoms(sc_el, &mut probe);
                if !probe.is_empty() {
                    all_split = false;
                    break;
                }
            }
        }
        if all_split && n_elems >= 2 && !top.is_empty() && !inner.is_empty() {
            return (fix(top), fix(inner), 0);
        }
    }
    let mut v = vec![];
    wk.atoms(t, &mut v);
    ar.for_impls_in(t, |x| v.extend(opaque(wk, x)));
    (fix(v), vec![], 0)
}
