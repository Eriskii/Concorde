//! Function signature collection, type-pattern unification, and closure parameter type binding.

use std::collections::{HashMap, HashSet};

use crate::modules::pretok::{
    Delim, PreTok, PreTokKind, skip_balanced_group, split_iter_call_args, split_top_level_commas,
};

pub(crate) struct FnSigInfo {
    pub(super) type_params: Vec<String>,
    pub(super) param_tys: Vec<Vec<PreTok>>,
    pub(super) ret_ty: Option<Vec<PreTok>>,
}

/// Extract the comma-separated generic type arguments from `Outer<A, B, ...>`, handling nested `<>` & `>>`.
pub(crate) fn extract_generic_args(ty: &[PreTok], outer: &str) -> Option<Vec<Vec<PreTok>>> {
    let n = ty.len();
    if n < 4 || !ty[0].is_ident(outer) || !ty[1].is_punct("<") {
        return None;
    }
    // Find matching `>` for `ty[1]`
    let mut angle = 1usize;
    let mut d = 0usize;
    let mut parts: Vec<Vec<PreTok>> = Vec::new();
    let mut cur: Vec<PreTok> = Vec::new();
    let mut i = 2usize;
    while i < n && angle > 0 {
        if Delim::from_open(ty[i].kind).is_some() {
            d += 1;
            cur.push(ty[i].clone());
        } else if matches!(ty[i].kind, PreTokKind::RParen | PreTokKind::RBracket | PreTokKind::RBrace) {
            d = d.saturating_sub(1);
            cur.push(ty[i].clone());
        } else if d == 0 && ty[i].is_punct("<") {
            angle += 1;
            cur.push(ty[i].clone());
        } else if d == 0 && ty[i].is_punct(">") {
            angle -= 1;
            if angle == 0 {
                if !cur.is_empty() {
                    parts.push(cur);
                }
                return if i + 1 == n { Some(parts) } else { None };
            }
            cur.push(ty[i].clone());
        } else if d == 0 && ty[i].is_punct(">>") {
            if angle == 1 {
                return None;
            } else if angle == 2 {
                cur.push(PreTok::punct(">"));
                parts.push(cur);
                return if i + 1 == n { Some(parts) } else { None };
            } else {
                angle -= 2;
                cur.push(ty[i].clone());
            }
        } else if d == 0 && angle == 1 && ty[i].is_punct(",") {
            parts.push(std::mem::take(&mut cur));
        } else {
            cur.push(ty[i].clone());
        }
        i += 1;
    }
    None
}

/// Strip leading `& ['a] [mut]` from a type token slice, returning `(is_ref, is_mut, inner)`.
pub(crate) fn strip_ref_ty(ty: &[PreTok]) -> (bool, bool, &[PreTok]) {
    if ty.is_empty() || !ty[0].is_punct("&") {
        return (false, false, ty);
    }
    let mut p = 1usize;
    if p < ty.len() && ty[p].kind == PreTokKind::Lifetime {
        p += 1;
    }
    let mut is_mut = false;
    if p < ty.len() && ty[p].is_ident("mut") {
        is_mut = true;
        p += 1;
    }
    (true, is_mut, &ty[p..])
}

/// Extract element type from `[T]` or `[T; N]`.
pub(crate) fn extract_bracket_elem_ty(ty: &[PreTok]) -> Option<&[PreTok]> {
    if ty.len() < 3 || ty[0].kind != PreTokKind::LBracket || ty[ty.len() - 1].kind != PreTokKind::RBracket {
        return None;
    }
    let inner = &ty[1..ty.len() - 1];
    let mut d = 0usize;
    let mut angle = 0usize;
    for (idx, t) in inner.iter().enumerate() {
        if Delim::from_open(t.kind).is_some() {
            d += 1;
        } else if matches!(t.kind, PreTokKind::RParen | PreTokKind::RBracket | PreTokKind::RBrace) {
            d = d.saturating_sub(1);
        } else if d == 0 {
            if t.is_punct("<") {
                angle += 1;
            } else if t.is_punct(">") {
                angle = angle.saturating_sub(1);
            } else if t.is_punct(">>") {
                angle = angle.saturating_sub(2);
            } else if angle == 0 && t.is_punct(";") {
                return (idx > 0).then_some(&inner[..idx]);
            }
        }
    }
    Some(inner)
}

/// Split top-level elements of a tuple type `(T0, T1, ...)`.
pub(crate) fn extract_tuple_tys(ty: &[PreTok]) -> Option<Vec<Vec<PreTok>>> {
    if ty.len() < 4 || ty[0].kind != PreTokKind::LParen || ty[ty.len() - 1].kind != PreTokKind::RParen {
        return None;
    }
    let inner = &ty[1..ty.len() - 1];
    let mut parts = Vec::new();
    let mut cur = Vec::new();
    let mut d = 0usize;
    let mut angle = 0usize;
    for t in inner {
        if Delim::from_open(t.kind).is_some() {
            d += 1;
            cur.push(t.clone());
        } else if matches!(t.kind, PreTokKind::RParen | PreTokKind::RBracket | PreTokKind::RBrace) {
            d = d.saturating_sub(1);
            cur.push(t.clone());
        } else if d == 0 && t.is_punct("<") {
            angle += 1;
            cur.push(t.clone());
        } else if d == 0 && t.is_punct(">") {
            angle = angle.saturating_sub(1);
            cur.push(t.clone());
        } else if d == 0 && t.is_punct(">>") {
            angle = angle.saturating_sub(2);
            cur.push(t.clone());
        } else if d == 0 && angle == 0 && t.is_punct(",") {
            parts.push(std::mem::take(&mut cur));
        } else {
            cur.push(t.clone());
        }
    }
    if !cur.is_empty() {
        parts.push(cur);
    }
    (parts.len() >= 2).then_some(parts)
}

pub(crate) fn subst_type_params(ty: &[PreTok], map: &HashMap<String, Vec<PreTok>>) -> Vec<PreTok> {
    let mut out = Vec::with_capacity(ty.len());
    for (idx, t) in ty.iter().enumerate() {
        if t.kind == PreTokKind::Ident
            && !(idx > 0 && ty[idx - 1].is_punct("::"))
            && let Some(rep) = map.get(&t.text)
        {
            out.extend(rep.iter().cloned());
            continue;
        }
        out.push(t.clone());
    }
    out
}

pub(crate) fn unify_type_pattern(
    pat: &[PreTok],
    arg: &[PreTok],
    tp_set: &HashSet<&str>,
    bindings: &mut HashMap<String, Vec<PreTok>>,
) {
    if pat.is_empty() || arg.is_empty() {
        return;
    }
    // Single type parameter `T`
    if pat.len() == 1 && pat[0].kind == PreTokKind::Ident && tp_set.contains(pat[0].text.as_str()) {
        let key = pat[0].text.clone();
        match bindings.get(&key) {
            None => {
                bindings.insert(key, arg.to_vec());
            }
            Some(prev) => {
                // Allow a more specific numeric type (e.g. `u64`/`usize`/`f64`) to override default unsuffixed `i64`
                if prev.len() == 1 && prev[0].is_ident("i64") && !(arg.len() == 1 && arg[0].is_ident("i64")) {
                    bindings.insert(key, arg.to_vec());
                }
            }
        }
        return;
    }
    // Reference pattern `&P` / `&mut P` / `&[P]` / `&mut [P]`
    let (p_ref, _, p_in) = strip_ref_ty(pat);
    let (a_ref, _, a_in) = strip_ref_ty(arg);
    if p_ref && a_ref {
        // `&[P]` matching `&[A]`, `&[A; N]`, or `&Vec<A>`
        if let Some(p_elem) = extract_bracket_elem_ty(p_in) {
            if let Some(a_elem) = extract_bracket_elem_ty(a_in) {
                unify_type_pattern(p_elem, a_elem, tp_set, bindings);
                return;
            }
            if let Some(vargs) = extract_generic_args(a_in, "Vec")
                && vargs.len() == 1
            {
                unify_type_pattern(p_elem, &vargs[0], tp_set, bindings);
                return;
            }
        }
        unify_type_pattern(p_in, a_in, tp_set, bindings);
        return;
    }
    // Array pattern `[P; N]`
    if let (Some(pe), Some(ae)) = (extract_bracket_elem_ty(pat), extract_bracket_elem_ty(arg)) {
        unify_type_pattern(pe, ae, tp_set, bindings);
        return;
    }
    // Tuple pattern `(P0, P1, ...)`
    if let (Some(pt), Some(at)) = (extract_tuple_tys(pat), extract_tuple_tys(arg))
        && pt.len() == at.len()
    {
        for (p, a) in pt.iter().zip(at.iter()) {
            unify_type_pattern(p, a, tp_set, bindings);
        }
        return;
    }
    // Generic nominal type `Name<P0, P1, ...>`
    if pat[0].kind == PreTokKind::Ident
        && arg[0].kind == PreTokKind::Ident
        && pat[0].text == arg[0].text
        && let (Some(pa), Some(aa)) = (extract_generic_args(pat, &pat[0].text), extract_generic_args(arg, &arg[0].text))
        && pa.len() == aa.len()
    {
        for (p, a) in pa.iter().zip(aa.iter()) {
            unify_type_pattern(p, a, tp_set, bindings);
        }
    }
}

/// Collect top-level (non-method) function signatures for type inference and generic call resolution.
pub(crate) fn collect_top_level_fn_sigs(tokens: &[PreTok]) -> HashMap<String, FnSigInfo> {
    let mut map = HashMap::new();
    let n = tokens.len();
    let mut i = 0usize;
    let mut brace_depth = 0usize;
    while i < n {
        if tokens[i].kind == PreTokKind::LBrace {
            brace_depth += 1;
            i += 1;
            continue;
        }
        if tokens[i].kind == PreTokKind::RBrace {
            brace_depth = brace_depth.saturating_sub(1);
            i += 1;
            continue;
        }
        if brace_depth == 0
            && tokens[i].is_ident("struct")
            && i + 2 < n
            && tokens[i + 1].kind == PreTokKind::Ident
            && !tokens[i + 2].is_punct("<")
        {
            let sname = &tokens[i + 1].text;
            if tokens[i + 2].kind == PreTokKind::LBrace {
                let end = skip_balanced_group(tokens, i + 2);
                for f in split_top_level_commas(&tokens[i + 3..end - 1]) {
                    let mut p = 0usize;
                    if p < f.len() && f[p].is_ident("pub") {
                        p += 1;
                    }
                    if p + 2 < f.len() && f[p].kind == PreTokKind::Ident && f[p + 1].is_punct(":") {
                        let key = format!("__field::{}::{}", sname, f[p].text);
                        map.insert(
                            key,
                            FnSigInfo {
                                type_params: Vec::new(),
                                param_tys: Vec::new(),
                                ret_ty: Some(f[p + 2..].to_vec()),
                            },
                        );
                    }
                }
                i = end;
                continue;
            }
            if tokens[i + 2].kind == PreTokKind::LParen {
                let end = skip_balanced_group(tokens, i + 2);
                for (idx, f) in split_top_level_commas(&tokens[i + 3..end - 1]).into_iter().enumerate() {
                    let p = usize::from(f.first().is_some_and(|t| t.is_ident("pub")));
                    if p < f.len() {
                        let key = format!("__field::{}::{}", sname, idx);
                        map.insert(
                            key,
                            FnSigInfo { type_params: Vec::new(), param_tys: Vec::new(), ret_ty: Some(f[p..].to_vec()) },
                        );
                    }
                }
                i = end;
                continue;
            }
            if tokens[i + 2].is_punct(";") {
                map.insert(
                    format!("__unit_struct::{}", sname),
                    FnSigInfo { type_params: Vec::new(), param_tys: Vec::new(), ret_ty: None },
                );
                i += 3;
                continue;
            }
        }
        if brace_depth == 0 && tokens[i].is_ident("impl") {
            let mut p = i + 1;
            // Skip optional `impl<T, ...>` generic params
            if p < n && tokens[p].is_punct("<") {
                p += 1;
                let mut a = 1usize;
                while p < n && a > 0 {
                    if tokens[p].is_punct("<") {
                        a += 1;
                    } else if tokens[p].is_punct(">") {
                        a -= 1;
                    } else if tokens[p].is_punct(">>") {
                        a = a.saturating_sub(2);
                    }
                    p += 1;
                }
            }
            // Scan until `{`, picking the type name (after `for` if trait impl, else first ident)
            let mut tname: Option<String> = None;
            let mut saw_for = false;
            let mut lb = None;
            while p < n {
                if tokens[p].kind == PreTokKind::LBrace {
                    lb = Some(p);
                    break;
                }
                if tokens[p].is_ident("for") {
                    saw_for = true;
                    tname = None;
                } else if tokens[p].kind == PreTokKind::Ident
                    && tname.is_none()
                    && (saw_for || !tokens[p].is_ident("where"))
                {
                    tname = Some(tokens[p].text.clone());
                } else if tokens[p].is_ident("where") {
                    break;
                }
                p += 1;
            }
            while p < n && lb.is_none() {
                if tokens[p].kind == PreTokKind::LBrace {
                    lb = Some(p);
                    break;
                }
                p += 1;
            }
            if let (Some(tn), Some(lb_pos)) = (tname, lb) {
                let end = skip_balanced_group(tokens, lb_pos);
                let mut m = lb_pos + 1;
                let mut md = 0usize;
                while m < end - 1 {
                    if tokens[m].kind == PreTokKind::LBrace {
                        md += 1;
                    } else if tokens[m].kind == PreTokKind::RBrace {
                        md = md.saturating_sub(1);
                    } else if md == 0
                        && tokens[m].is_ident("fn")
                        && m + 1 < end - 1
                        && tokens[m + 1].kind == PreTokKind::Ident
                    {
                        let mname = &tokens[m + 1].text;
                        map.insert(
                            format!("{}::{}", tn, mname),
                            FnSigInfo { type_params: Vec::new(), param_tys: Vec::new(), ret_ty: None },
                        );
                    }
                    m += 1;
                }
                i = end;
                continue;
            }
        }
        if brace_depth == 0 && tokens[i].is_ident("fn") && i + 1 < n && tokens[i + 1].kind == PreTokKind::Ident {
            let fname = tokens[i + 1].text.clone();
            let mut p = i + 2;
            let mut type_params = Vec::new();
            if p < n && tokens[p].is_punct("<") {
                p += 1;
                let mut angle = 1usize;
                let mut cur = Vec::new();
                while p < n && angle > 0 {
                    if tokens[p].is_punct("<") {
                        angle += 1;
                        cur.push(tokens[p].clone());
                    } else if tokens[p].is_punct(">") {
                        angle -= 1;
                        if angle == 0 {
                            if let Some(first) = cur.first()
                                && first.kind == PreTokKind::Ident
                            {
                                type_params.push(first.text.clone());
                            }
                            p += 1;
                            break;
                        }
                        cur.push(tokens[p].clone());
                    } else if tokens[p].is_punct(">>") {
                        angle = angle.saturating_sub(2);
                        if angle == 0 {
                            if let Some(first) = cur.first()
                                && first.kind == PreTokKind::Ident
                            {
                                type_params.push(first.text.clone());
                            }
                            p += 1;
                            break;
                        }
                        cur.push(tokens[p].clone());
                    } else if angle == 1 && tokens[p].is_punct(",") {
                        if let Some(first) = cur.first()
                            && first.kind == PreTokKind::Ident
                        {
                            type_params.push(first.text.clone());
                        }
                        cur.clear();
                    } else {
                        cur.push(tokens[p].clone());
                    }
                    p += 1;
                }
            }
            if p < n && tokens[p].kind == PreTokKind::LParen {
                let rp_end = skip_balanced_group(tokens, p);
                let param_slice = &tokens[p + 1..rp_end - 1];
                let raw_params = if param_slice.is_empty() { Vec::new() } else { split_top_level_commas(param_slice) };
                let mut param_tys = Vec::new();
                for rp in raw_params {
                    let mut colon = None;
                    let mut pd = 0usize;
                    for (idx, t) in rp.iter().enumerate() {
                        if Delim::from_open(t.kind).is_some() {
                            pd += 1;
                        } else if matches!(t.kind, PreTokKind::RParen | PreTokKind::RBracket | PreTokKind::RBrace) {
                            pd = pd.saturating_sub(1);
                        } else if pd == 0 && t.is_punct(":") {
                            colon = Some(idx);
                            break;
                        }
                    }
                    if let Some(cp) = colon {
                        param_tys.push(rp[cp + 1..].to_vec());
                    }
                }
                let mut q = rp_end;
                let mut ret_ty = None;
                if q < n && tokens[q].is_punct("->") {
                    q += 1;
                    let rt_start = q;
                    let mut rd = 0usize;
                    while q < n {
                        if rd == 0
                            && (tokens[q].kind == PreTokKind::LBrace
                                || tokens[q].is_ident("where")
                                || tokens[q].is_punct(";"))
                        {
                            break;
                        }
                        if Delim::from_open(tokens[q].kind).is_some() {
                            rd += 1;
                        } else if matches!(
                            tokens[q].kind,
                            PreTokKind::RParen | PreTokKind::RBracket | PreTokKind::RBrace
                        ) {
                            rd = rd.saturating_sub(1);
                        }
                        q += 1;
                    }
                    if q > rt_start {
                        ret_ty = Some(tokens[rt_start..q].to_vec());
                    }
                }
                map.insert(fname, FnSigInfo { type_params, param_tys, ret_ty });
            }
        }
        i += 1;
    }
    map
}

/// Extract `(param_name, param_ty)` pairs from a function parameter list `(p0: Ty0, mut p1: Ty1, ...)`.
pub(crate) fn parse_fn_param_bindings(param_slice: &[PreTok]) -> Vec<(String, Vec<PreTok>)> {
    if param_slice.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::new();
    // Split params on top-level commas while respecting both `()[]{}` AND generic `<A, B>` angle brackets.
    let mut raw_params: Vec<&[PreTok]> = Vec::new();
    let mut start = 0usize;
    let mut d = 0usize;
    let mut angle = 0usize;
    for (idx, t) in param_slice.iter().enumerate() {
        if Delim::from_open(t.kind).is_some() {
            d += 1;
        } else if matches!(t.kind, PreTokKind::RParen | PreTokKind::RBracket | PreTokKind::RBrace) {
            d = d.saturating_sub(1);
        } else if d == 0 {
            if t.is_punct("<") {
                angle += 1;
            } else if t.is_punct(">") {
                angle = angle.saturating_sub(1);
            } else if t.is_punct(">>") {
                angle = angle.saturating_sub(2);
            } else if angle == 0 && t.is_punct(",") {
                if idx > start {
                    raw_params.push(&param_slice[start..idx]);
                }
                start = idx + 1;
            }
        }
    }
    if start < param_slice.len() {
        raw_params.push(&param_slice[start..]);
    }
    for rp in raw_params {
        let mut colon = None;
        let mut pd = 0usize;
        for (idx, t) in rp.iter().enumerate() {
            if Delim::from_open(t.kind).is_some() {
                pd += 1;
            } else if matches!(t.kind, PreTokKind::RParen | PreTokKind::RBracket | PreTokKind::RBrace) {
                pd = pd.saturating_sub(1);
            } else if pd == 0 && t.is_punct(":") {
                colon = Some(idx);
                break;
            }
        }
        if let Some(cp) = colon {
            let lhs = &rp[..cp];
            let pname = if lhs.len() == 1 && lhs[0].kind == PreTokKind::Ident {
                Some(lhs[0].text.clone())
            } else if lhs.len() == 2 && lhs[0].is_ident("mut") && lhs[1].kind == PreTokKind::Ident {
                Some(lhs[1].text.clone())
            } else {
                None
            };
            if let Some(name) = pname
                && cp + 1 < rp.len()
            {
                out.push((name, rp[cp + 1..].to_vec()));
            }
        }
    }
    out
}

/// Infer a best-effort Rust type token slice for `expr` using local variable & function signature environments.

pub(crate) fn peel_ref_layers_ty(ty: &[PreTok], mut refs: usize) -> Vec<PreTok> {
    let mut cur = ty.to_vec();
    while refs > 0 && !cur.is_empty() {
        if cur[0].is_punct("&&") {
            if refs >= 2 {
                cur.remove(0);
                if cur.first().is_some_and(|t| t.is_ident("mut")) {
                    cur.remove(0);
                }
                refs -= 2;
            } else {
                cur[0] = PreTok::punct("&");
                refs -= 1;
            }
        } else if cur[0].is_punct("&") {
            if cur.len() == 2 && cur[1].is_ident("str") {
                break;
            }
            cur.remove(0);
            if cur.first().is_some_and(|t| t.is_ident("mut")) {
                cur.remove(0);
            }
            refs -= 1;
        } else {
            break;
        }
    }
    cur
}

pub(crate) fn bind_closure_param_ty(pat: &[PreTok], arg_ty: &[PreTok], vars: &mut HashMap<String, Vec<PreTok>>) {
    let mut p = 0usize;
    let mut refs = 0usize;
    while p < pat.len() {
        if pat[p].is_punct("&&") {
            refs += 2;
            p += 1;
        } else if pat[p].is_punct("&") {
            refs += 1;
            p += 1;
        } else if pat[p].is_ident("mut") {
            p += 1;
        } else {
            break;
        }
    }
    let peeled_ty = peel_ref_layers_ty(arg_ty, refs);
    let rem = &pat[p..];
    if rem.len() == 1 && rem[0].kind == PreTokKind::Ident && !rem[0].is_ident("_") {
        vars.insert(rem[0].text.clone(), peeled_ty);
    } else if rem.len() >= 2
        && rem[0].kind == PreTokKind::LParen
        && skip_balanced_group(rem, 0) == rem.len()
        && peeled_ty.len() >= 2
        && peeled_ty[0].kind == PreTokKind::LParen
        && skip_balanced_group(&peeled_ty, 0) == peeled_ty.len()
    {
        let pat_elems = split_iter_call_args(&rem[1..rem.len() - 1]);
        let ty_elems = split_iter_call_args(&peeled_ty[1..peeled_ty.len() - 1]);
        for (pe, te) in pat_elems.iter().zip(ty_elems.iter()) {
            bind_closure_param_ty(pe, te, vars);
        }
    }
}
