//! Lightweight syntactic expression type inference for generic calls and Option/Result combinators.

use std::collections::{HashMap, HashSet};

use super::types::{
    FnSigInfo, extract_bracket_elem_ty, extract_generic_args, extract_tuple_tys, peel_ref_layers_ty, strip_ref_ty,
    subst_type_params, unify_type_pattern,
};
use crate::modules::iter::parse_opt_turbofish;
use crate::modules::pretok::{
    Delim, PreTok, PreTokKind, lex_pre_tokens, skip_balanced_group, split_iter_call_args, split_top_level_commas,
};

pub(crate) fn infer_expr_ty(
    expr: &[PreTok],
    vars: &HashMap<String, Vec<PreTok>>,
    fn_sigs: &HashMap<String, FnSigInfo>,
) -> Option<Vec<PreTok>> {
    let n = expr.len();
    if n == 0 {
        return None;
    }
    // Strip outer parens `(e)` (but not tuples `(a, b)`)
    if expr[0].kind == PreTokKind::LParen && skip_balanced_group(expr, 0) == n {
        let inner = &expr[1..n - 1];
        let elems = if inner.is_empty() { Vec::new() } else { split_iter_call_args(inner) };
        if elems.len() == 1 {
            return infer_expr_ty(&elems[0], vars, fn_sigs);
        }
        if elems.len() >= 2 {
            let mut out = vec![PreTok::synth(PreTokKind::LParen, "(")];
            for (idx, el) in elems.iter().enumerate() {
                if idx > 0 {
                    out.push(PreTok::punct(","));
                }
                out.extend(infer_expr_ty(el, vars, fn_sigs)?);
            }
            out.push(PreTok::synth(PreTokKind::RParen, ")"));
            return Some(out);
        }
        return None;
    }

    // Check top-level `as Ty` cast or binary operators (lowest precedence first)
    let mut d = 0usize;
    let mut angle = 0usize;
    let mut last_as: Option<usize> = None;
    let mut has_cmp = false;
    let mut first_arith: Option<usize> = None;
    for idx in 0..n {
        if Delim::from_open(expr[idx].kind).is_some() {
            d += 1;
        } else if matches!(expr[idx].kind, PreTokKind::RParen | PreTokKind::RBracket | PreTokKind::RBrace) {
            d = d.saturating_sub(1);
        } else if d == 0 {
            if expr[idx].is_punct("::") && idx + 1 < n && expr[idx + 1].is_punct("<") {
                angle += 1;
            } else if angle > 0 && expr[idx].is_punct("<") {
                angle += 1;
            } else if angle > 0 && expr[idx].is_punct(">") {
                angle = angle.saturating_sub(1);
            } else if angle > 0 && expr[idx].is_punct(">>") {
                angle = angle.saturating_sub(2);
            } else if angle == 0 {
                if expr[idx].is_ident("as") {
                    last_as = Some(idx);
                } else if matches!(expr[idx].text.as_str(), "==" | "!=" | "<" | "<=" | ">" | ">=" | "&&" | "||")
                    && expr[idx].kind == PreTokKind::Punct
                {
                    has_cmp = true;
                } else if idx > 0
                    && expr[idx].kind == PreTokKind::Punct
                    && matches!(expr[idx].text.as_str(), "+" | "-" | "*" | "/" | "%" | "&" | "|" | "^" | "<<" | ">>")
                    && first_arith.is_none()
                {
                    first_arith = Some(idx);
                }
            }
        }
    }
    if has_cmp {
        return Some(vec![PreTok::ident("bool")]);
    }
    if let Some(ap) = first_arith {
        let lt = infer_expr_ty(&expr[..ap], vars, fn_sigs);
        let rt = infer_expr_ty(&expr[ap + 1..], vars, fn_sigs);
        if rt.as_ref().is_some_and(|t| t.len() == 1 && t[0].is_ident("f64")) {
            return rt;
        }
        return lt.or(rt);
    }
    if let Some(ap) = last_as
        && ap + 1 < n
    {
        return Some(expr[ap + 1..].to_vec());
    }

    // Unary prefix: `-`, `!`, `&`, `&mut`, `*`
    if expr[0].is_punct("!") {
        return Some(vec![PreTok::ident("bool")]);
    }
    if expr[0].is_punct("-") {
        return infer_expr_ty(&expr[1..], vars, fn_sigs);
    }
    if expr[0].is_punct("&") {
        let is_mut = n > 1 && expr[1].is_ident("mut");
        let inner = infer_expr_ty(&expr[if is_mut { 2 } else { 1 }..], vars, fn_sigs)?;
        let mut out = vec![PreTok::punct("&")];
        if is_mut {
            out.push(PreTok::ident("mut"));
        }
        out.extend(inner);
        return Some(out);
    }
    if expr[0].is_punct("*") {
        let inner = infer_expr_ty(&expr[1..], vars, fn_sigs)?;
        return Some(peel_ref_layers_ty(&inner, 1));
    }

    // Array literal `[e0, ...]` or `[val; N]`
    if expr[0].kind == PreTokKind::LBracket && skip_balanced_group(expr, 0) == n {
        let inner = &expr[1..n - 1];
        if inner.is_empty() {
            return None;
        }
        // Check `[val; N]`
        let mut bd = 0usize;
        for (idx, t) in inner.iter().enumerate() {
            if Delim::from_open(t.kind).is_some() {
                bd += 1;
            } else if matches!(t.kind, PreTokKind::RParen | PreTokKind::RBracket | PreTokKind::RBrace) {
                bd = bd.saturating_sub(1);
            } else if bd == 0 && t.is_punct(";") {
                let ety = infer_expr_ty(&inner[..idx], vars, fn_sigs)?;
                let mut out = vec![PreTok::synth(PreTokKind::LBracket, "[")];
                out.extend(ety);
                out.push(PreTok::punct(";"));
                out.extend_from_slice(&inner[idx + 1..]);
                out.push(PreTok::synth(PreTokKind::RBracket, "]"));
                return Some(out);
            }
        }
        let elems = split_iter_call_args(inner);
        let ety = infer_expr_ty(&elems[0], vars, fn_sigs)?;
        let mut out = vec![PreTok::synth(PreTokKind::LBracket, "[")];
        out.extend(ety);
        out.push(PreTok::punct(";"));
        out.push(PreTok::synth(PreTokKind::Int, elems.len().to_string()));
        out.push(PreTok::synth(PreTokKind::RBracket, "]"));
        return Some(out);
    }

    // Parse primary head + trailing postfix methods/fields
    let (mut cur_ty, mut p): (Option<Vec<PreTok>>, usize) = match expr[0].kind {
        PreTokKind::String => {
            if expr[0].text.starts_with("b\"") || expr[0].text.starts_with("br") {
                (lex_pre_tokens("&[u8]").ok(), 1)
            } else {
                (lex_pre_tokens("&str").ok(), 1)
            }
        }
        PreTokKind::Char => {
            if expr[0].text.starts_with("b'") {
                (Some(vec![PreTok::ident("u8")]), 1)
            } else {
                (Some(vec![PreTok::ident("char")]), 1)
            }
        }
        PreTokKind::Int => {
            let s = expr[0].text.as_str();
            let ty_name = if s.ends_with("f64") || s.ends_with("f32") {
                "f64"
            } else if s.ends_with("u64") {
                "u64"
            } else if s.ends_with("usize") {
                "usize"
            } else if s.ends_with("i64") {
                "i64"
            } else if s.ends_with("isize") {
                "isize"
            } else if s.ends_with("u32") {
                "u32"
            } else if s.ends_with("i32") {
                "i32"
            } else if s.ends_with("u8") {
                "u8"
            } else if s.contains('.')
                || (!s.starts_with("0x") && !s.starts_with("0X") && (s.contains('e') || s.contains('E')))
            {
                "f64"
            } else {
                "i64"
            };
            (Some(vec![PreTok::ident(ty_name)]), 1)
        }
        PreTokKind::LParen | PreTokKind::LBracket => {
            let end = skip_balanced_group(expr, 0);
            (infer_expr_ty(&expr[..end], vars, fn_sigs), end)
        }
        PreTokKind::LBrace => {
            let end = skip_balanced_group(expr, 0);
            // Infer from final expression of block if simple
            let inner = &expr[1..end - 1];
            let mut last_semi = None;
            let mut bd = 0usize;
            for (idx, t) in inner.iter().enumerate() {
                if Delim::from_open(t.kind).is_some() {
                    bd += 1;
                } else if matches!(t.kind, PreTokKind::RParen | PreTokKind::RBracket | PreTokKind::RBrace) {
                    bd = bd.saturating_sub(1);
                } else if bd == 0 && t.is_punct(";") {
                    last_semi = Some(idx);
                }
            }
            let tail = match last_semi {
                Some(sp) => &inner[sp + 1..],
                None => inner,
            };
            (infer_expr_ty(tail, vars, fn_sigs), end)
        }
        PreTokKind::Ident => {
            let id = expr[0].text.as_str();
            if id == "true" || id == "false" {
                (Some(vec![PreTok::ident("bool")]), 1)
            } else if id == "if" {
                // `if cond { t } else { f }`: infer from `t` branch
                let mut lb = 1usize;
                let mut bd = 0usize;
                while lb < n {
                    if bd == 0 && expr[lb].kind == PreTokKind::LBrace {
                        break;
                    }
                    if Delim::from_open(expr[lb].kind).is_some() {
                        bd += 1;
                    } else if matches!(expr[lb].kind, PreTokKind::RParen | PreTokKind::RBracket | PreTokKind::RBrace) {
                        bd = bd.saturating_sub(1);
                    }
                    lb += 1;
                }
                if lb < n && expr[lb].kind == PreTokKind::LBrace {
                    let rb = skip_balanced_group(expr, lb);
                    return infer_expr_ty(&expr[lb..rb], vars, fn_sigs);
                }
                return None;
            } else if id == "match" {
                let mut lb = 1usize;
                let mut bd = 0usize;
                while lb < n {
                    if bd == 0 && expr[lb].kind == PreTokKind::LBrace {
                        break;
                    }
                    if Delim::from_open(expr[lb].kind).is_some() {
                        bd += 1;
                    } else if matches!(expr[lb].kind, PreTokKind::RParen | PreTokKind::RBracket | PreTokKind::RBrace) {
                        bd = bd.saturating_sub(1);
                    }
                    lb += 1;
                }
                if lb < n && expr[lb].kind == PreTokKind::LBrace {
                    let rb = skip_balanced_group(expr, lb);
                    let scrut_ty = infer_expr_ty(&expr[1..lb], vars, fn_sigs);
                    let arms = &expr[lb + 1..rb - 1];
                    let mut arrow = None;
                    let mut ad = 0usize;
                    for (idx, t) in arms.iter().enumerate() {
                        if Delim::from_open(t.kind).is_some() {
                            ad += 1;
                        } else if matches!(t.kind, PreTokKind::RParen | PreTokKind::RBracket | PreTokKind::RBrace) {
                            ad = ad.saturating_sub(1);
                        } else if ad == 0 && t.is_punct("=>") {
                            arrow = Some(idx);
                            break;
                        }
                    }
                    if let Some(ap) = arrow {
                        let pat = &arms[..ap];
                        let body_start = ap + 1;
                        if body_start < arms.len() {
                            let mut end = body_start;
                            let mut ed = 0usize;
                            while end < arms.len() {
                                if Delim::from_open(arms[end].kind).is_some() {
                                    ed += 1;
                                } else if matches!(
                                    arms[end].kind,
                                    PreTokKind::RParen | PreTokKind::RBracket | PreTokKind::RBrace
                                ) {
                                    ed = ed.saturating_sub(1);
                                } else if ed == 0 && arms[end].is_punct(",") {
                                    break;
                                }
                                end += 1;
                            }
                            let arm_body = &arms[body_start..end];
                            let mut arm_vars = vars.clone();
                            if let Some(ref st) = scrut_ty {
                                let (_, _, inner) = strip_ref_ty(st);
                                let payload_ty = if pat.iter().any(|t| t.is_ident("Some") || t.is_ident("Ok")) {
                                    extract_generic_args(inner, "Option")
                                        .or_else(|| extract_generic_args(inner, "Result"))
                                        .and_then(|mut a| (!a.is_empty()).then(|| a.remove(0)))
                                } else if pat.iter().any(|t| t.is_ident("Err")) {
                                    extract_generic_args(inner, "Result")
                                        .and_then(|mut a| (a.len() >= 2).then(|| a.remove(1)))
                                } else {
                                    None
                                };
                                if let Some(pt) = payload_ty
                                    && let Some(lp) = pat.iter().position(|t| t.kind == PreTokKind::LParen)
                                {
                                    let rp = skip_balanced_group(pat, lp);
                                    let p_in = &pat[lp + 1..rp.saturating_sub(1)];
                                    if p_in.len() == 1 && p_in[0].kind == PreTokKind::Ident {
                                        arm_vars.insert(p_in[0].text.clone(), pt);
                                    } else if p_in.len() == 2
                                        && p_in[0].is_punct("&")
                                        && p_in[1].kind == PreTokKind::Ident
                                    {
                                        arm_vars.insert(p_in[1].text.clone(), peel_ref_layers_ty(&pt, 1));
                                    } else if p_in.len() >= 2
                                        && p_in[0].kind == PreTokKind::LParen
                                        && skip_balanced_group(p_in, 0) == p_in.len()
                                        && let Some(etys) = extract_tuple_tys(strip_ref_ty(&pt).2)
                                    {
                                        for (ep, et) in
                                            split_top_level_commas(&p_in[1..p_in.len() - 1]).into_iter().zip(etys)
                                        {
                                            if ep.len() == 1 && ep[0].kind == PreTokKind::Ident {
                                                arm_vars.insert(ep[0].text.clone(), et);
                                            }
                                        }
                                    }
                                }
                            }
                            return infer_expr_ty(arm_body, &arm_vars, fn_sigs);
                        }
                    }
                }
                return None;
            } else if id == "Some" && n >= 3 && expr[1].kind == PreTokKind::LParen {
                let end = skip_balanced_group(expr, 1);
                let inner_ty =
                    infer_expr_ty(&expr[2..end - 1], vars, fn_sigs).unwrap_or_else(|| vec![PreTok::ident("i64")]);
                let mut out = vec![PreTok::ident("Option"), PreTok::punct("<")];
                out.extend(inner_ty);
                out.push(PreTok::punct(">"));
                (Some(out), end)
            } else if id == "Ok" && n >= 3 && expr[1].kind == PreTokKind::LParen {
                let end = skip_balanced_group(expr, 1);
                let inner_ty =
                    infer_expr_ty(&expr[2..end - 1], vars, fn_sigs).unwrap_or_else(|| vec![PreTok::ident("i64")]);
                let mut out = vec![PreTok::ident("Result"), PreTok::punct("<")];
                out.extend(inner_ty);
                out.push(PreTok::punct(","));
                out.push(PreTok::ident("i64"));
                out.push(PreTok::punct(">"));
                (Some(out), end)
            } else if id == "Err" && n >= 3 && expr[1].kind == PreTokKind::LParen {
                let end = skip_balanced_group(expr, 1);
                let err_ty =
                    infer_expr_ty(&expr[2..end - 1], vars, fn_sigs).unwrap_or_else(|| vec![PreTok::ident("i64")]);
                let mut out =
                    vec![PreTok::ident("Result"), PreTok::punct("<"), PreTok::ident("i64"), PreTok::punct(",")];
                out.extend(err_ty);
                out.push(PreTok::punct(">"));
                (Some(out), end)
            } else if n > 1 && expr[1].is_punct("::") {
                let (tf, after_tf) = parse_opt_turbofish(expr, 1);
                if after_tf + 1 < n && expr[after_tf].is_punct("::") && expr[after_tf + 1].kind == PreTokKind::Ident {
                    let assoc = expr[after_tf + 1].text.as_str();
                    let mut end = after_tf + 2;
                    if end < n && expr[end].kind == PreTokKind::LParen {
                        end = skip_balanced_group(expr, end);
                    }
                    let ty = match id {
                        "String" => Some(vec![PreTok::ident("String")]),
                        "Option" | "Result" | "Vec" | "Box" | "HashMap" | "HashSet" | "BTreeMap" | "BTreeSet"
                        | "VecDeque" | "BinaryHeap" => {
                            let mut t = vec![PreTok::ident(id)];
                            if let Some(targs) = tf {
                                t.push(PreTok::punct("<"));
                                t.extend(targs);
                                t.push(PreTok::punct(">"));
                            }
                            Some(t)
                        }
                        "f64" | "f32" => Some(vec![PreTok::ident("f64")]),
                        "char" => {
                            if matches!(assoc, "from_u32" | "from_digit") {
                                lex_pre_tokens("Option<char>").ok()
                            } else {
                                Some(vec![PreTok::ident("char")])
                            }
                        }
                        "i64" | "u64" | "i32" | "u32" | "u8" | "isize" | "usize" => {
                            if assoc == "BITS" {
                                Some(vec![PreTok::ident("u32")])
                            } else {
                                Some(vec![PreTok::ident(id)])
                            }
                        }
                        _ => {
                            let mut t = vec![PreTok::ident(id)];
                            if let Some(targs) = tf {
                                t.push(PreTok::punct("<"));
                                t.extend(targs);
                                t.push(PreTok::punct(">"));
                            }
                            Some(t)
                        }
                    };
                    (ty, end)
                } else if after_tf < n && expr[after_tf].kind == PreTokKind::LParen {
                    // Generic free function call `foo::<T>(args)`
                    let end = skip_balanced_group(expr, after_tf);
                    let rty = fn_sigs
                        .get(id)
                        .and_then(|sig| {
                            let rt = sig.ret_ty.as_ref()?;
                            if let Some(targs) = tf {
                                let parts = split_top_level_commas(&targs);
                                let mut map = HashMap::new();
                                for (tp, ta) in sig.type_params.iter().zip(parts.into_iter()) {
                                    map.insert(tp.clone(), ta);
                                }
                                Some(subst_type_params(rt, &map))
                            } else {
                                Some(rt.clone())
                            }
                        })
                        .or_else(|| {
                            (!matches!(id, "Some" | "Ok" | "Err")
                                && id.chars().next().is_some_and(|c| c.is_ascii_uppercase()))
                            .then(|| vec![PreTok::ident(id)])
                        });
                    (rty, end)
                } else {
                    (None, 1)
                }
            } else if n > 1 && expr[1].kind == PreTokKind::LParen {
                let end = skip_balanced_group(expr, 1);
                if matches!(id, "__eris_mem_take" | "__eris_mem_replace") {
                    let args = split_iter_call_args(&expr[2..end - 1]);
                    let rty =
                        args.first().and_then(|a| infer_expr_ty(a, vars, fn_sigs)).map(|t| peel_ref_layers_ty(&t, 1));
                    (rty, end)
                } else {
                    let rty = fn_sigs
                        .get(id)
                        .and_then(|sig| {
                            let rt = sig.ret_ty.as_ref()?;
                            if sig.type_params.is_empty() {
                                Some(rt.clone())
                            } else {
                                let inner = &expr[2..end - 1];
                                let args = if inner.is_empty() { Vec::new() } else { split_iter_call_args(inner) };
                                let tp_set: HashSet<&str> = sig.type_params.iter().map(|s| s.as_str()).collect();
                                let mut bindings = HashMap::new();
                                for (pt, a) in sig.param_tys.iter().zip(args.iter()) {
                                    if let Some(at) = infer_expr_ty(a, vars, fn_sigs) {
                                        unify_type_pattern(pt, &at, &tp_set, &mut bindings);
                                    }
                                }
                                if sig.type_params.iter().all(|tp| bindings.contains_key(tp)) {
                                    Some(subst_type_params(rt, &bindings))
                                } else {
                                    None
                                }
                            }
                        })
                        .or_else(|| {
                            (!matches!(id, "Some" | "Ok" | "Err")
                                && id.chars().next().is_some_and(|c| c.is_ascii_uppercase()))
                            .then(|| vec![PreTok::ident(id)])
                        });
                    (rty, end)
                }
            } else if n > 1
                && expr[1].kind == PreTokKind::LBrace
                && id.chars().next().is_some_and(|c| c.is_ascii_uppercase())
            {
                let end = skip_balanced_group(expr, 1);
                (Some(vec![PreTok::ident(id)]), end)
            } else {
                let vty = vars.get(id).cloned().or_else(|| {
                    fn_sigs.contains_key(&format!("__unit_struct::{}", id)).then(|| vec![PreTok::ident(id)])
                });
                (vty, 1)
            }
        }
        _ => (None, 1),
    };

    // Walk postfix `.method(...)` / `[idx]`
    while p < n {
        if expr[p].kind == PreTokKind::LBracket {
            let end = skip_balanced_group(expr, p);
            let is_range = expr[p + 1..end - 1].iter().any(|tk| tk.is_punct("..") || tk.is_punct("..="));
            cur_ty = cur_ty.and_then(|t| {
                let (_, _, inner) = strip_ref_ty(&t);
                if is_range {
                    if inner.len() == 1 && (inner[0].is_ident("str") || inner[0].is_ident("String")) {
                        return Some(vec![PreTok::ident("str")]);
                    }
                    let el = extract_bracket_elem_ty(inner).map(|e| e.to_vec()).or_else(|| {
                        extract_generic_args(inner, "Vec").and_then(|mut va| (va.len() == 1).then(|| va.remove(0)))
                    })?;
                    let mut sl = vec![PreTok::synth(PreTokKind::LBracket, "[")];
                    sl.extend(el);
                    sl.push(PreTok::synth(PreTokKind::RBracket, "]"));
                    return Some(sl);
                }
                if let Some(el) = extract_bracket_elem_ty(inner) {
                    Some(el.to_vec())
                } else if let Some(va) = extract_generic_args(inner, "Vec")
                    && va.len() == 1
                {
                    Some(va[0].clone())
                } else {
                    None
                }
            });
            p = end;
        } else if expr[p].is_punct(".") && p + 1 < n {
            if expr[p + 1].kind == PreTokKind::Int {
                let idx_s = expr[p + 1].text.as_str();
                let idx_n: usize = idx_s.parse().unwrap_or(99);
                cur_ty = cur_ty.and_then(|t| {
                    let (_, _, inner) = strip_ref_ty(&t);
                    extract_tuple_tys(inner).and_then(|mut ts| (idx_n < ts.len()).then(|| ts.remove(idx_n))).or_else(
                        || {
                            (inner.len() == 1 && inner[0].kind == PreTokKind::Ident)
                                .then(|| {
                                    fn_sigs
                                        .get(&format!("__field::{}::{}", inner[0].text, idx_s))
                                        .and_then(|s| s.ret_ty.clone())
                                })
                                .flatten()
                        },
                    )
                });
                p += 2;
                continue;
            }
            if expr[p + 1].kind != PreTokKind::Ident {
                break;
            }
            let mname = expr[p + 1].text.as_str();
            let (tf, after_tf) = parse_opt_turbofish(expr, p + 2);
            if after_tf < n && expr[after_tf].kind == PreTokKind::LParen {
                let end = skip_balanced_group(expr, after_tf);
                cur_ty = match mname {
                    "len" | "capacity" | "len_utf8" | "partition_point" => Some(vec![PreTok::ident("usize")]),
                    "is_empty"
                    | "is_some"
                    | "is_none"
                    | "is_ok"
                    | "is_err"
                    | "contains"
                    | "starts_with"
                    | "ends_with"
                    | "is_subset"
                    | "is_superset"
                    | "is_disjoint"
                    | "is_sorted"
                    | "is_sorted_by"
                    | "is_sorted_by_key"
                    | "is_ascii"
                    | "is_ascii_digit"
                    | "is_ascii_alphabetic"
                    | "is_ascii_alphanumeric"
                    | "is_ascii_whitespace"
                    | "is_ascii_hexdigit"
                    | "is_ascii_lowercase"
                    | "is_ascii_uppercase"
                    | "is_ascii_control"
                    | "is_ascii_graphic"
                    | "is_ascii_punctuation"
                    | "is_alphabetic"
                    | "is_alphanumeric"
                    | "is_numeric"
                    | "is_whitespace"
                    | "is_lowercase"
                    | "is_uppercase"
                    | "is_digit"
                    | "eq_ignore_ascii_case"
                    | "is_nan"
                    | "is_infinite"
                    | "is_finite"
                    | "is_sign_positive"
                    | "is_sign_negative"
                    | "is_char_boundary"
                    | "lt"
                    | "le"
                    | "gt"
                    | "ge" => Some(vec![PreTok::ident("bool")]),
                    "signum" | "fract" | "recip" | "copysign" | "to_degrees" | "to_radians" | "powi" | "sin"
                    | "cos" | "tan" | "exp" | "exp2" | "ln" | "log2" | "log10" | "powf" | "atan" | "atan2" | "asin"
                    | "acos" | "hypot" | "cbrt" | "sinh" | "cosh" | "tanh" => Some(vec![PreTok::ident("f64")]),
                    "total_cmp" => Some(vec![PreTok::ident("Ordering")]),
                    "partial_cmp" => lex_pre_tokens("Option<Ordering>").ok(),
                    "to_digit" => lex_pre_tokens("Option<u32>").ok(),
                    "to_string" | "repeat" | "join" | "concat" | "replacen" => Some(vec![PreTok::ident("String")]),
                    "replace" => cur_ty
                        .filter(|t| {
                            let (_, _, inner) = strip_ref_ty(t);
                            extract_generic_args(inner, "Option").is_some()
                        })
                        .or_else(|| Some(vec![PreTok::ident("String")])),
                    "as_str" | "trim" | "trim_start" | "trim_end" => lex_pre_tokens("&str").ok(),
                    "as_bytes" => lex_pre_tokens("&[u8]").ok(),
                    "find" | "rfind" => lex_pre_tokens("Option<usize>").ok(),
                    "split_first" | "split_last" => cur_ty.and_then(|t| {
                        let el = super::collections_ext::extract_slice_like_elem_ty(&t)?;
                        let mut out = lex_pre_tokens("Option<(&").ok()?;
                        out.extend(el.iter().cloned());
                        out.extend(lex_pre_tokens(", &[").ok()?);
                        out.extend(el);
                        out.extend(lex_pre_tokens("])>").ok()?);
                        Some(out)
                    }),
                    "split_first_mut" | "split_last_mut" => cur_ty.and_then(|t| {
                        let el = super::collections_ext::extract_slice_like_elem_ty(&t)?;
                        let mut out = lex_pre_tokens("Option<(&mut ").ok()?;
                        out.extend(el.iter().cloned());
                        out.extend(lex_pre_tokens(", &mut [").ok()?);
                        out.extend(el);
                        out.extend(lex_pre_tokens("])>").ok()?);
                        Some(out)
                    }),
                    "split_at_checked" => cur_ty.and_then(|t| {
                        let el = super::collections_ext::extract_slice_like_elem_ty(&t)?;
                        let mut out = lex_pre_tokens("Option<(&[").ok()?;
                        out.extend(el.iter().cloned());
                        out.extend(lex_pre_tokens("], &[").ok()?);
                        out.extend(el);
                        out.extend(lex_pre_tokens("])>").ok()?);
                        Some(out)
                    }),
                    "first_mut" | "last_mut" | "get_mut" => cur_ty.and_then(|t| {
                        let el = super::collections_ext::extract_slice_like_elem_ty(&t)?;
                        let mut out = lex_pre_tokens("Option<&mut ").ok()?;
                        out.extend(el);
                        out.push(PreTok::punct(">"));
                        Some(out)
                    }),
                    "into_sorted_vec" => cur_ty.and_then(|t| {
                        let (_, _, inner) = strip_ref_ty(&t);
                        let args = extract_generic_args(inner, "BinaryHeap")?;
                        let mut out = vec![PreTok::ident("Vec"), PreTok::punct("<")];
                        out.extend(args[0].iter().cloned());
                        out.push(PreTok::punct(">"));
                        Some(out)
                    }),
                    "strip_prefix" | "strip_suffix" => cur_ty
                        .and_then(|t| {
                            let el = super::collections_ext::extract_slice_like_elem_ty(&t)?;
                            let mut out = lex_pre_tokens("Option<&[").ok()?;
                            out.extend(el);
                            out.extend(lex_pre_tokens("]>").ok()?);
                            Some(out)
                        })
                        .or_else(|| lex_pre_tokens("Option<&str>").ok()),
                    "binary_search" | "binary_search_by" | "binary_search_by_key" => {
                        lex_pre_tokens("Result<usize, usize>").ok()
                    }
                    "take" => cur_ty.filter(|t| {
                        let (_, _, inner) = strip_ref_ty(t);
                        extract_generic_args(inner, "Option").is_some()
                    }),
                    "clone" => cur_ty.map(|t| {
                        let (is_ref, _, inner) = strip_ref_ty(&t);
                        if is_ref && inner.len() == 1 && inner[0].is_ident("str") { t } else { inner.to_vec() }
                    }),
                    "transpose" => cur_ty.and_then(|t| {
                        let (_, _, inner) = strip_ref_ty(&t);
                        if let Some(oa) = extract_generic_args(inner, "Option")
                            && oa.len() == 1
                            && let Some(ra) = extract_generic_args(&oa[0], "Result")
                            && ra.len() == 2
                        {
                            let mut out = lex_pre_tokens("Result<Option<").ok()?;
                            out.extend(ra[0].iter().cloned());
                            out.extend(lex_pre_tokens(">,").ok()?);
                            out.extend(ra[1].iter().cloned());
                            out.push(PreTok::punct(">"));
                            Some(out)
                        } else if let Some(ra) = extract_generic_args(inner, "Result")
                            && ra.len() == 2
                            && let Some(oa) = extract_generic_args(&ra[0], "Option")
                            && oa.len() == 1
                        {
                            let mut out = lex_pre_tokens("Option<Result<").ok()?;
                            out.extend(oa[0].iter().cloned());
                            out.push(PreTok::punct(","));
                            out.extend(ra[1].iter().cloned());
                            out.extend(lex_pre_tokens(">>").ok()?);
                            Some(out)
                        } else {
                            None
                        }
                    }),
                    "parse" => {
                        let t = tf.unwrap_or_else(|| vec![PreTok::ident("i64")]);
                        let mut out = vec![PreTok::ident("Result"), PreTok::punct("<")];
                        out.extend(t);
                        out.push(PreTok::punct(","));
                        out.push(PreTok::ident("i64"));
                        out.push(PreTok::punct(">"));
                        Some(out)
                    }
                    "ok" => cur_ty.and_then(|t| {
                        let args = extract_generic_args(&t, "Result")?;
                        let mut out = vec![PreTok::ident("Option"), PreTok::punct("<")];
                        out.extend(args[0].iter().cloned());
                        out.push(PreTok::punct(">"));
                        Some(out)
                    }),
                    "err" => cur_ty.and_then(|t| {
                        let args = extract_generic_args(&t, "Result")?;
                        if args.len() < 2 {
                            return None;
                        }
                        let mut out = vec![PreTok::ident("Option"), PreTok::punct("<")];
                        out.extend(args[1].iter().cloned());
                        out.push(PreTok::punct(">"));
                        Some(out)
                    }),
                    "unwrap" | "unwrap_or" | "expect" => cur_ty.and_then(|t| {
                        if let Some(args) = extract_generic_args(&t, "Option") {
                            Some(args[0].clone())
                        } else if let Some(args) = extract_generic_args(&t, "Result") {
                            Some(args[0].clone())
                        } else {
                            None
                        }
                    }),
                    "unwrap_err" => cur_ty.and_then(|t| {
                        let args = extract_generic_args(&t, "Result")?;
                        (args.len() >= 2).then(|| args[1].clone())
                    }),
                    "copied" | "cloned" => cur_ty.and_then(|t| {
                        let (_, _, inner_t) = strip_ref_ty(&t);
                        if let Some(args) = extract_generic_args(inner_t, "Option")
                            && args.len() == 1
                        {
                            let (_, _, inner) = strip_ref_ty(&args[0]);
                            let mut out = vec![PreTok::ident("Option"), PreTok::punct("<")];
                            out.extend_from_slice(inner);
                            out.push(PreTok::punct(">"));
                            Some(out)
                        } else if let Some(args) = extract_generic_args(inner_t, "Result")
                            && args.len() == 2
                        {
                            let (_, _, inner) = strip_ref_ty(&args[0]);
                            let mut out = vec![PreTok::ident("Result"), PreTok::punct("<")];
                            out.extend_from_slice(inner);
                            out.push(PreTok::punct(","));
                            out.extend(args[1].iter().cloned());
                            out.push(PreTok::punct(">"));
                            Some(out)
                        } else {
                            None
                        }
                    }),
                    "or" | "and" | "xor" | "inspect" | "inspect_err" => cur_ty,
                    "pop_if" => cur_ty.and_then(|t| {
                        let (_, _, inner) = strip_ref_ty(&t);
                        let args = extract_generic_args(inner, "Vec")?;
                        let mut out = vec![PreTok::ident("Option"), PreTok::punct("<")];
                        out.extend(args[0].iter().cloned());
                        out.push(PreTok::punct(">"));
                        Some(out)
                    }),
                    "pop" => cur_ty.and_then(|t| {
                        let (_, _, inner) = strip_ref_ty(&t);
                        if inner.len() == 1 && inner[0].is_ident("String") {
                            lex_pre_tokens("Option<char>").ok()
                        } else if let Some(args) =
                            extract_generic_args(inner, "Vec").or_else(|| extract_generic_args(inner, "BinaryHeap"))
                        {
                            let mut out = vec![PreTok::ident("Option"), PreTok::punct("<")];
                            out.extend(args[0].iter().cloned());
                            out.push(PreTok::punct(">"));
                            Some(out)
                        } else {
                            None
                        }
                    }),
                    "pop_front" | "pop_back" => cur_ty.and_then(|t| {
                        let (_, _, inner) = strip_ref_ty(&t);
                        let args = extract_generic_args(inner, "VecDeque")?;
                        let mut out = vec![PreTok::ident("Option"), PreTok::punct("<")];
                        out.extend(args[0].iter().cloned());
                        out.push(PreTok::punct(">"));
                        Some(out)
                    }),
                    "pop_first" | "pop_last" => cur_ty.and_then(|t| {
                        let (_, _, inner) = strip_ref_ty(&t);
                        let args = extract_generic_args(inner, "BTreeSet")?;
                        let mut out = vec![PreTok::ident("Option"), PreTok::punct("<")];
                        out.extend(args[0].iter().cloned());
                        out.push(PreTok::punct(">"));
                        Some(out)
                    }),
                    "first" | "last" => cur_ty.and_then(|t| {
                        let (_, _, inner) = strip_ref_ty(&t);
                        let el = extract_generic_args(inner, "BTreeSet")
                            .and_then(|mut args| (!args.is_empty()).then(|| args.remove(0)))
                            .or_else(|| super::collections_ext::extract_slice_like_elem_ty(&t))?;
                        let mut out = vec![PreTok::ident("Option"), PreTok::punct("<"), PreTok::punct("&")];
                        out.extend(el);
                        out.push(PreTok::punct(">"));
                        Some(out)
                    }),
                    "get" => cur_ty.and_then(|t| {
                        let (_, _, inner) = strip_ref_ty(&t);
                        if let Some(el) = super::collections_ext::extract_slice_like_elem_ty(&t) {
                            let arg_toks = &expr[after_tf + 1..end - 1];
                            let is_range = arg_toks.iter().any(|tk| tk.is_punct("..") || tk.is_punct("..="));
                            if is_range {
                                let mut out = lex_pre_tokens("Option<&[").ok()?;
                                out.extend(el);
                                out.extend(lex_pre_tokens("]>").ok()?);
                                Some(out)
                            } else {
                                let mut out = vec![PreTok::ident("Option"), PreTok::punct("<"), PreTok::punct("&")];
                                out.extend(el);
                                out.push(PreTok::punct(">"));
                                Some(out)
                            }
                        } else if let Some(args) =
                            extract_generic_args(inner, "HashMap").or_else(|| extract_generic_args(inner, "BTreeMap"))
                            && args.len() == 2
                        {
                            let mut out = vec![PreTok::ident("Option"), PreTok::punct("<"), PreTok::punct("&")];
                            out.extend(args[1].iter().cloned());
                            out.push(PreTok::punct(">"));
                            Some(out)
                        } else {
                            None
                        }
                    }),
                    "remove" => cur_ty.and_then(|t| {
                        let (_, _, inner) = strip_ref_ty(&t);
                        if inner.len() == 1 && inner[0].is_ident("String") {
                            Some(vec![PreTok::ident("char")])
                        } else if let Some(args) = extract_generic_args(inner, "Vec") {
                            Some(args[0].clone())
                        } else if let Some(args) =
                            extract_generic_args(inner, "HashMap").or_else(|| extract_generic_args(inner, "BTreeMap"))
                            && args.len() == 2
                        {
                            let mut out = vec![PreTok::ident("Option"), PreTok::punct("<")];
                            out.extend(args[1].iter().cloned());
                            out.push(PreTok::punct(">"));
                            Some(out)
                        } else {
                            Some(vec![PreTok::ident("bool")])
                        }
                    }),
                    "split_off" => cur_ty.map(|t| strip_ref_ty(&t).2.to_vec()),
                    "to_lowercase" | "to_uppercase" => Some(vec![PreTok::ident("String")]),
                    "to_ascii_lowercase" | "to_ascii_uppercase" => match cur_ty.as_deref().map(strip_ref_ty) {
                        Some((_, _, inner))
                            if inner.len() == 1 && (inner[0].is_ident("char") || inner[0].is_ident("u8")) =>
                        {
                            Some(inner.to_vec())
                        }
                        _ => Some(vec![PreTok::ident("String")]),
                    },
                    "split_once" | "rsplit_once" => lex_pre_tokens("Option<(&str, &str)>").ok(),
                    "trim_matches" | "trim_start_matches" | "trim_end_matches" => lex_pre_tokens("&str").ok(),
                    "map" => cur_ty.and_then(|t| {
                        super::array_ext::infer_array_map_ty(&t, &expr[after_tf + 1..end - 1], vars, fn_sigs)
                    }),
                    "chunks_exact" | "rchunks_exact" => cur_ty,
                    "remainder" => cur_ty.and_then(|t| {
                        let el = super::collections_ext::extract_slice_like_elem_ty(&t)?;
                        let mut out = lex_pre_tokens("&[").ok()?;
                        out.extend(el);
                        out.push(PreTok::synth(PreTokKind::RBracket, "]"));
                        Some(out)
                    }),
                    "sqrt" | "abs" | "floor" | "ceil" | "round" | "trunc" | "mul_add" | "min" | "max" | "clamp" => {
                        cur_ty
                    }
                    "to_bits" => Some(vec![PreTok::ident("u64")]),
                    "leading_zeros" | "trailing_zeros" | "count_ones" => Some(vec![PreTok::ident("u32")]),
                    "swap_bytes" | "rotate_left" | "rotate_right" | "wrapping_add" | "wrapping_sub"
                    | "wrapping_mul" | "saturating_add" | "saturating_sub" | "pow" => cur_ty,
                    _ => None,
                };
                p = end;
            } else {
                cur_ty = cur_ty.and_then(|t| {
                    let (_, _, inner) = strip_ref_ty(&t);
                    (inner.len() == 1 && inner[0].kind == PreTokKind::Ident)
                        .then(|| {
                            fn_sigs
                                .get(&format!("__field::{}::{}", inner[0].text, mname))
                                .and_then(|s| s.ret_ty.clone())
                        })
                        .flatten()
                });
                p += 2;
            }
        } else {
            break;
        }
    }
    cur_ty
}
