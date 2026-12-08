//! Turbofish-free generic free-function call inference (`foo(x)` -> `foo::<T>(x)`).

use std::collections::{HashMap, HashSet};

use super::expr_ty::infer_expr_ty;
use super::types::{FnSigInfo, parse_fn_param_bindings, unify_type_pattern};
use crate::modules::pretok::{
    PreTok, PreTokKind, find_fn_body_and_params, find_let_colon_eq, find_stmt_end, skip_balanced_group,
    split_iter_call_args,
};

fn infer_generic_calls_expr(
    expr: &[PreTok],
    hint_ty: Option<&[PreTok]>,
    vars: &HashMap<String, Vec<PreTok>>,
    fn_sigs: &HashMap<String, FnSigInfo>,
) -> Vec<PreTok> {
    let mut out = Vec::with_capacity(expr.len());
    let n = expr.len();
    let mut i = 0usize;
    while i < n {
        if expr[i].kind == PreTokKind::LBrace {
            let end = skip_balanced_group(expr, i);
            out.push(expr[i].clone());
            let mut inner_vars = vars.clone();
            out.extend(infer_generic_calls_block(&expr[i + 1..end - 1], &mut inner_vars, fn_sigs));
            out.push(expr[end - 1].clone());
            i = end;
            continue;
        }
        if expr[i].kind == PreTokKind::Ident
            && i + 1 < n
            && expr[i + 1].kind == PreTokKind::LParen
            && !(i > 0 && (expr[i - 1].is_punct(".") || expr[i - 1].is_punct("::")))
            && let Some(sig) = fn_sigs.get(&expr[i].text)
            && !sig.type_params.is_empty()
        {
            let rp_end = skip_balanced_group(expr, i + 1);
            let inner = &expr[i + 2..rp_end - 1];
            let raw_args = if inner.is_empty() { Vec::new() } else { split_iter_call_args(inner) };
            let new_args: Vec<Vec<PreTok>> =
                raw_args.iter().map(|a| infer_generic_calls_expr(a, None, vars, fn_sigs)).collect();
            let tp_set: HashSet<&str> = sig.type_params.iter().map(|s| s.as_str()).collect();
            let mut bindings: HashMap<String, Vec<PreTok>> = HashMap::new();
            for (pt, a) in sig.param_tys.iter().zip(new_args.iter()) {
                if let Some(at) = infer_expr_ty(a, vars, fn_sigs) {
                    unify_type_pattern(pt, &at, &tp_set, &mut bindings);
                }
            }
            // Also unify return type against `hint_ty` when this call IS the entire expression!
            if i == 0
                && rp_end == n
                && let (Some(rt), Some(ht)) = (sig.ret_ty.as_deref(), hint_ty)
            {
                unify_type_pattern(rt, ht, &tp_set, &mut bindings);
            }
            out.push(expr[i].clone());
            if sig.type_params.iter().all(|tp| bindings.contains_key(tp)) {
                out.push(PreTok::punct("::"));
                out.push(PreTok::punct("<"));
                for (ti, tp) in sig.type_params.iter().enumerate() {
                    if ti > 0 {
                        out.push(PreTok::punct(","));
                    }
                    out.extend(bindings[tp].iter().cloned());
                }
                out.push(PreTok::punct(">"));
            }
            out.push(PreTok::synth(PreTokKind::LParen, "("));
            for (ai, a) in new_args.into_iter().enumerate() {
                if ai > 0 {
                    out.push(PreTok::punct(","));
                }
                out.extend(a);
            }
            out.push(PreTok::synth(PreTokKind::RParen, ")"));
            i = rp_end;
            continue;
        }
        out.push(expr[i].clone());
        i += 1;
    }
    out
}

fn infer_generic_calls_block(
    body: &[PreTok],
    vars: &mut HashMap<String, Vec<PreTok>>,
    fn_sigs: &HashMap<String, FnSigInfo>,
) -> Vec<PreTok> {
    let mut out = Vec::with_capacity(body.len());
    let n = body.len();
    let mut i = 0usize;
    while i < n {
        if body[i].kind == PreTokKind::LBrace {
            let end = skip_balanced_group(body, i);
            out.push(body[i].clone());
            let mut inner_vars = vars.clone();
            out.extend(infer_generic_calls_block(&body[i + 1..end - 1], &mut inner_vars, fn_sigs));
            out.push(body[end - 1].clone());
            i = end;
            continue;
        }
        if body[i].is_ident("let") {
            let st_end = find_stmt_end(body, i);
            let has_semi = st_end < n && body[st_end].is_punct(";");
            let stmt = &body[i..st_end];
            let (colon_pos, eq_pos) = find_let_colon_eq(stmt);
            if let Some(ep) = eq_pos {
                let hint_ty = colon_pos.and_then(|cp| (cp + 1 < ep).then_some(&stmt[cp + 1..ep]));
                let new_rhs = infer_generic_calls_expr(&stmt[ep + 1..], hint_ty, vars, fn_sigs);
                // Record variable binding type in `vars`
                let pat_end = colon_pos.unwrap_or(ep);
                let pat = &stmt[1..pat_end];
                let vname = if pat.len() == 1 && pat[0].kind == PreTokKind::Ident {
                    Some(pat[0].text.clone())
                } else if pat.len() == 2 && pat[0].is_ident("mut") && pat[1].kind == PreTokKind::Ident {
                    Some(pat[1].text.clone())
                } else {
                    None
                };
                if let Some(vn) = vname {
                    if let Some(ht) = hint_ty {
                        vars.insert(vn, ht.to_vec());
                    } else if let Some(inf) = infer_expr_ty(&new_rhs, vars, fn_sigs) {
                        vars.insert(vn, inf);
                    }
                }
                out.extend_from_slice(&stmt[..=ep]);
                out.extend(new_rhs);
                if has_semi {
                    out.push(body[st_end].clone());
                }
                i = if has_semi { st_end + 1 } else { st_end };
                continue;
            }
        }
        // Check for a generic free-function call at current token
        if body[i].kind == PreTokKind::Ident
            && i + 1 < n
            && body[i + 1].kind == PreTokKind::LParen
            && !(i > 0 && (body[i - 1].is_punct(".") || body[i - 1].is_punct("::")))
            && let Some(sig) = fn_sigs.get(&body[i].text)
            && !sig.type_params.is_empty()
        {
            let rp_end = skip_balanced_group(body, i + 1);
            out.extend(infer_generic_calls_expr(&body[i..rp_end], None, vars, fn_sigs));
            i = rp_end;
            continue;
        }
        out.push(body[i].clone());
        i += 1;
    }
    out
}

pub(crate) fn infer_generic_fn_calls(tokens: &[PreTok], fn_sigs: &HashMap<String, FnSigInfo>) -> Vec<PreTok> {
    if !fn_sigs.values().any(|s| !s.type_params.is_empty()) {
        return tokens.to_vec();
    }
    let mut out = Vec::with_capacity(tokens.len());
    let n = tokens.len();
    let mut i = 0usize;
    while i < n {
        if tokens[i].is_ident("fn")
            && let Some((param_bounds, p, end)) = find_fn_body_and_params(tokens, i)
        {
            let mut vars = HashMap::new();
            if let Some((ps, pe)) = param_bounds {
                for (pn, pt) in parse_fn_param_bindings(&tokens[ps..pe]) {
                    vars.insert(pn, pt);
                }
            }
            out.extend_from_slice(&tokens[i..=p]);
            out.extend(infer_generic_calls_block(&tokens[p + 1..end - 1], &mut vars, fn_sigs));
            out.push(tokens[end - 1].clone());
            i = end;
            continue;
        }
        out.push(tokens[i].clone());
        i += 1;
    }
    out
}
