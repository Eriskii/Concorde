//! Sugar lowering for `Ord::cmp`, `Ordering::then_with`, stable in-place `sort_by`/`sort_by_key`,
//! and mutating `Option` methods (`take`, `replace`, `get_or_insert`, `get_or_insert_with`).

use std::collections::HashMap;

use super::expr_ty::infer_expr_ty;
use super::sugar::{ParsedSugar, emit_wrapped_expr, lower_sub_expr};
use super::types::{FnSigInfo, extract_bracket_elem_ty, extract_generic_args, strip_ref_ty};
use crate::modules::iter::{emit_closure_eval_block, emit_iter_pat_bind, is_simple_lvalue_toks, parse_iter_closure};
use crate::modules::pretok::{PreTok, PreTokKind, lex_pre_tokens, skip_balanced_group, split_iter_call_args};

/// Check whether `expr` is inferred to be a non-`&str` reference (`&T` / `&mut T`).
fn is_non_str_ref_expr(
    expr: &[PreTok],
    vars: &HashMap<String, Vec<PreTok>>,
    fn_sigs: &HashMap<String, FnSigInfo>,
) -> bool {
    let Some(ty) = infer_expr_ty(expr, vars, fn_sigs) else {
        return false;
    };
    if ty.first().is_some_and(|t| t.is_punct("&")) { !(ty.len() == 2 && ty[1].is_ident("str")) } else { false }
}

fn user_ty_has_method(
    expr: &[PreTok],
    method: &str,
    vars: &HashMap<String, Vec<PreTok>>,
    fn_sigs: &HashMap<String, FnSigInfo>,
) -> Option<String> {
    let ty = infer_expr_ty(expr, vars, fn_sigs)?;
    let (_, _, inner) = strip_ref_ty(&ty);
    if inner.len() == 1 && inner[0].kind == PreTokKind::Ident {
        let name = inner[0].text.as_str();
        if fn_sigs.contains_key(&format!("{}::{}", name, method)) {
            return Some(name.to_string());
        }
    }
    None
}

fn lower_single_cmp(
    lhs: &[PreTok],
    rhs: &[PreTok],
    vars: &HashMap<String, Vec<PreTok>>,
    fn_sigs: &HashMap<String, FnSigInfo>,
    uid: &mut usize,
) -> Vec<PreTok> {
    let lhs_l = lower_sub_expr(lhs, vars, fn_sigs, uid);
    let rhs_l = lower_sub_expr(rhs, vars, fn_sigs, uid);
    if user_ty_has_method(lhs, "cmp", vars, fn_sigs).is_some() {
        let mut out = Vec::new();
        emit_wrapped_expr(&lhs_l, &mut out);
        out.extend(lex_pre_tokens(".cmp(").unwrap());
        out.extend(rhs_l);
        out.push(PreTok::synth(PreTokKind::RParen, ")"));
        return out;
    }
    let id = *uid;
    *uid += 1;
    let lv = format!("__cmp_l_{}", id);
    let rv = format!("__cmp_r_{}", id);
    let borrow_lhs = is_simple_lvalue_toks(&lhs_l) && !is_non_str_ref_expr(&lhs_l, vars, fn_sigs);

    let mut out = vec![PreTok::synth(PreTokKind::LBrace, "{")];
    out.extend(lex_pre_tokens(&format!("let {} = ", lv)).unwrap());
    if borrow_lhs {
        out.push(PreTok::punct("&"));
        out.extend(lhs_l);
    } else {
        emit_wrapped_expr(&lhs_l, &mut out);
    }
    out.extend(lex_pre_tokens(&format!("; let {} = ", rv)).unwrap());
    emit_wrapped_expr(&rhs_l, &mut out);
    out.extend(
        lex_pre_tokens(&format!(
            "; if {} < {} {{ Ordering::Less }} else if {} > {} {{ Ordering::Greater }} else {{ Ordering::Equal }} }}",
            lv, rv, lv, rv
        ))
        .unwrap(),
    );
    out
}

fn lower_then_with(
    recv: &[PreTok],
    body: &[PreTok],
    vars: &HashMap<String, Vec<PreTok>>,
    fn_sigs: &HashMap<String, FnSigInfo>,
    uid: &mut usize,
) -> Vec<PreTok> {
    let id = *uid;
    *uid += 1;
    let ov = format!("__ord_{}", id);
    let body_l = lower_sub_expr(body, vars, fn_sigs, uid);
    let mut out = vec![PreTok::synth(PreTokKind::LBrace, "{")];
    out.extend(lex_pre_tokens(&format!("let {} = ", ov)).unwrap());
    emit_wrapped_expr(recv, &mut out);
    out.extend(lex_pre_tokens(&format!("; match {} {{ Ordering::Equal => {{", ov)).unwrap());
    emit_closure_eval_block(&body_l, &mut out);
    out.extend(lex_pre_tokens(&format!("}}, _ => {} }} }}", ov)).unwrap());
    out
}

fn try_lower_cmp_then_chain(
    tokens: &[PreTok],
    recv: &[PreTok],
    mut cur: usize,
    vars: &HashMap<String, Vec<PreTok>>,
    fn_sigs: &HashMap<String, FnSigInfo>,
    uid: &mut usize,
) -> Option<ParsedSugar> {
    let n = tokens.len();
    let m0 = tokens[cur + 1].text.as_str();
    let after0 = skip_balanced_group(tokens, cur + 2);
    let args0 = split_iter_call_args(&tokens[cur + 3..after0 - 1]);
    if args0.len() != 1 {
        return None;
    }

    let mut lowered = if m0 == "cmp" {
        lower_single_cmp(recv, &args0[0], vars, fn_sigs, uid)
    } else if m0 == "then_with" {
        let cl = parse_iter_closure(&args0[0])?;
        if !cl.params.is_empty() {
            return None;
        }
        lower_then_with(recv, &cl.body, vars, fn_sigs, uid)
    } else {
        return None;
    };
    cur = after0;

    // Continue consuming chained `.then_with(...)`, `.then(...)`, and `.reverse()` on `Ordering`.
    while cur + 2 < n
        && tokens[cur].is_punct(".")
        && tokens[cur + 1].kind == PreTokKind::Ident
        && tokens[cur + 2].kind == PreTokKind::LParen
    {
        let mname = tokens[cur + 1].text.as_str();
        let after_call = skip_balanced_group(tokens, cur + 2);
        let args = split_iter_call_args(&tokens[cur + 3..after_call - 1]);
        match mname {
            "then_with" if args.len() == 1 => {
                let Some(cl) = parse_iter_closure(&args[0]).filter(|c| c.params.is_empty()) else {
                    break;
                };
                lowered = lower_then_with(&lowered, &cl.body, vars, fn_sigs, uid);
                cur = after_call;
            }
            "then" if args.len() == 1 => {
                let id = *uid;
                *uid += 1;
                let ov = format!("__ord_{}", id);
                let arg_l = lower_sub_expr(&args[0], vars, fn_sigs, uid);
                let mut next = vec![PreTok::synth(PreTokKind::LBrace, "{")];
                next.extend(lex_pre_tokens(&format!("let {} = ", ov)).unwrap());
                emit_wrapped_expr(&lowered, &mut next);
                next.extend(lex_pre_tokens(&format!("; {}.then(", ov)).unwrap());
                emit_wrapped_expr(&arg_l, &mut next);
                next.extend(lex_pre_tokens(") }").unwrap());
                lowered = next;
                cur = after_call;
            }
            "reverse" if args.is_empty() => {
                let id = *uid;
                *uid += 1;
                let ov = format!("__ord_{}", id);
                let mut next = vec![PreTok::synth(PreTokKind::LBrace, "{")];
                next.extend(lex_pre_tokens(&format!("let {} = ", ov)).unwrap());
                emit_wrapped_expr(&lowered, &mut next);
                next.extend(lex_pre_tokens(&format!("; {}.reverse() }}", ov)).unwrap());
                lowered = next;
                cur = after_call;
            }
            _ => break,
        }
    }

    Some(ParsedSugar { end: cur, lowered, out_ty: Some(vec![PreTok::ident("Ordering")]), needs_mut_bind: false })
}

pub(super) fn infer_seq_elem_ty(
    recv: &[PreTok],
    vars: &HashMap<String, Vec<PreTok>>,
    fn_sigs: &HashMap<String, FnSigInfo>,
) -> Vec<PreTok> {
    if let Some(ty) = infer_expr_ty(recv, vars, fn_sigs) {
        let (_, _, inner) = strip_ref_ty(&ty);
        if let Some(args) = extract_generic_args(inner, "Vec")
            && !args.is_empty()
        {
            return args[0].clone();
        }
        if let Some(ety) = extract_bracket_elem_ty(inner) {
            return ety.to_vec();
        }
    }
    vec![PreTok::ident("i64")]
}

pub(super) fn bind_sort_param_ty(pat: &[PreTok], elem_ty: &[PreTok], vars: &mut HashMap<String, Vec<PreTok>>) {
    let mut amps = 0usize;
    let mut p = 0usize;
    while p < pat.len() {
        if pat[p].is_punct("&&") {
            amps += 2;
            p += 1;
        } else if pat[p].is_punct("&") {
            amps += 1;
            p += 1;
        } else {
            break;
        }
    }
    let rest = &pat[p..];
    if rest.len() == 1 && rest[0].kind == PreTokKind::Ident && !rest[0].is_ident("_") {
        let ty = if amps == 0 {
            let mut r = vec![PreTok::punct("&")];
            r.extend(elem_ty.iter().cloned());
            r
        } else {
            elem_ty.to_vec()
        };
        vars.insert(rest[0].text.clone(), ty);
    }
}

/// Emit 100% stable, zero-allocation, in-place bottom-up merge sort using only `len()`, indexing, and `swap()`.
fn try_lower_sort_by(
    tokens: &[PreTok],
    recv: &[PreTok],
    cur: usize,
    is_by_key: bool,
    vars: &HashMap<String, Vec<PreTok>>,
    fn_sigs: &HashMap<String, FnSigInfo>,
    uid: &mut usize,
) -> Option<ParsedSugar> {
    let after_call = skip_balanced_group(tokens, cur + 2);
    let args = split_iter_call_args(&tokens[cur + 3..after_call - 1]);
    if args.len() != 1 {
        return None;
    }
    let cl = parse_iter_closure(&args[0])?;
    if (!is_by_key && cl.params.len() != 2) || (is_by_key && cl.params.len() != 1) {
        return None;
    }

    let elem_ty = infer_seq_elem_ty(recv, vars, fn_sigs);
    let mut cl_vars = vars.clone();
    for p in &cl.params {
        bind_sort_param_ty(p, &elem_ty, &mut cl_vars);
    }
    let body_l = lower_sub_expr(&cl.body, &cl_vars, fn_sigs, uid);

    let id = *uid;
    *uid += 1;
    let n_v = format!("__sb_n_{}", id);
    let w_v = format!("__sb_w_{}", id);
    let lo_v = format!("__sb_lo_{}", id);
    let l_v = format!("__sb_l_{}", id);
    let m_v = format!("__sb_m_{}", id);
    let hi_v = format!("__sb_hi_{}", id);
    let k_v = format!("__sb_k_{}", id);
    let p_v = format!("__sb_p_{}", id);
    let q_v = format!("__sb_q_{}", id);
    let lt_v = format!("__sb_lt_{}", id);
    let a_v = format!("__sb_a_{}", id);
    let b_v = format!("__sb_b_{}", id);
    let ka_v = format!("__sb_ka_{}", id);
    let kb_v = format!("__sb_kb_{}", id);

    // Check if receiver is a slice range `v[a..b]` (needs `&mut` binding); otherwise use `recv` directly.
    let recv_has_range = recv.iter().any(|t| t.is_punct("..") || t.is_punct("..="));
    let mut out = vec![PreTok::synth(PreTokKind::LBrace, "{")];
    let target_toks: Vec<PreTok> = if recv_has_range {
        let sv = format!("__sb_s_{}", id);
        out.extend(lex_pre_tokens(&format!("let {} = &mut ", sv)).unwrap());
        out.extend_from_slice(recv);
        out.push(PreTok::punct(";"));
        vec![PreTok::ident(&sv)]
    } else {
        recv.to_vec()
    };

    let emit_less_check = |idx_a: &str, idx_b: &str, out: &mut Vec<PreTok>| {
        out.extend(lex_pre_tokens(&format!("let {}: bool = {{", lt_v)).unwrap());
        if is_by_key {
            out.extend(lex_pre_tokens(&format!("let {} = {{ let {} = &", ka_v, a_v)).unwrap());
            out.extend(target_toks.iter().cloned());
            out.extend(lex_pre_tokens(&format!("[{}];", idx_a)).unwrap());
            emit_iter_pat_bind(&cl.params[0], &a_v, None, false, out);
            emit_closure_eval_block(&body_l, out);
            out.extend(lex_pre_tokens(&format!("}}; let {} = {{ let {} = &", kb_v, b_v)).unwrap());
            out.extend(target_toks.iter().cloned());
            out.extend(lex_pre_tokens(&format!("[{}];", idx_b)).unwrap());
            emit_iter_pat_bind(&cl.params[0], &b_v, None, false, out);
            emit_closure_eval_block(&body_l, out);
            out.extend(lex_pre_tokens(&format!("}}; {} < {} }};", ka_v, kb_v)).unwrap());
        } else {
            out.extend(lex_pre_tokens(&format!("let {} = &", a_v)).unwrap());
            out.extend(target_toks.iter().cloned());
            out.extend(lex_pre_tokens(&format!("[{}]; let {} = &", idx_a, b_v)).unwrap());
            out.extend(target_toks.iter().cloned());
            out.extend(lex_pre_tokens(&format!("[{}];", idx_b)).unwrap());
            emit_iter_pat_bind(&cl.params[0], &a_v, None, false, out);
            emit_iter_pat_bind(&cl.params[1], &b_v, None, false, out);
            out.extend(lex_pre_tokens("let __sb_ord = {").unwrap());
            emit_closure_eval_block(&body_l, out);
            out.extend(lex_pre_tokens("}; __sb_ord == Ordering::Less };").unwrap());
        }
    };

    out.extend(lex_pre_tokens(&format!("let {}: usize = ", n_v)).unwrap());
    out.extend(target_toks.iter().cloned());
    out.extend(
        lex_pre_tokens(&format!(
            ".len(); let mut {}: usize = 1; while {} < {} {{ let mut {}: usize = 0; while {} + {} < {} {{ \
             let mut {}: usize = {}; let mut {}: usize = {} + {}; \
             let {}: usize = if {} + {} * 2 < {} {{ {} + {} * 2 }} else {{ {} }}; \
             while {} < {} && {} < {} {{",
            w_v,
            w_v,
            n_v,
            lo_v,
            lo_v,
            w_v,
            n_v,
            l_v,
            lo_v,
            m_v,
            lo_v,
            w_v,
            hi_v,
            lo_v,
            w_v,
            n_v,
            lo_v,
            w_v,
            n_v,
            l_v,
            m_v,
            m_v,
            hi_v
        ))
        .unwrap(),
    );
    emit_less_check(&m_v, &l_v, &mut out);
    out.extend(
        lex_pre_tokens(&format!(
            "if !{} {{ {} += 1; }} else {{ let mut {}: usize = {} + 1; while {} < {} {{",
            lt_v, l_v, k_v, m_v, k_v, hi_v
        ))
        .unwrap(),
    );
    emit_less_check(&k_v, &l_v, &mut out);
    out.extend(lex_pre_tokens(&format!("if !{} {{ break; }} {} += 1; }}", lt_v, k_v)).unwrap());

    // 3-reversal in-place rotation of `[l_v..k_v]` moving `[m_v..k_v]` before `[l_v..m_v]`
    for (s_var, e_var) in [(&l_v, &m_v), (&m_v, &k_v), (&l_v, &k_v)] {
        out.extend(
            lex_pre_tokens(&format!(
                "let mut {}: usize = {}; let mut {}: usize = {}; while {} + 1 < {} {{ {} -= 1;",
                p_v, s_var, q_v, e_var, p_v, q_v, q_v
            ))
            .unwrap(),
        );
        out.extend(target_toks.iter().cloned());
        out.extend(lex_pre_tokens(&format!(".swap({}, {}); {} += 1; }}", p_v, q_v, p_v)).unwrap());
    }
    out.extend(
        lex_pre_tokens(&format!(
            "{} += ({} - {}) + 1; {} = {}; }} }} {} += {} * 2; }} {} *= 2; }} }}",
            l_v, k_v, m_v, m_v, k_v, lo_v, w_v, w_v
        ))
        .unwrap(),
    );

    Some(ParsedSugar { end: after_call, lowered: out, out_ty: None, needs_mut_bind: false })
}

fn infer_option_payload_ty(
    recv: &[PreTok],
    fallback_val: Option<&[PreTok]>,
    vars: &HashMap<String, Vec<PreTok>>,
    fn_sigs: &HashMap<String, FnSigInfo>,
) -> Vec<PreTok> {
    if let Some(ty) = infer_expr_ty(recv, vars, fn_sigs) {
        let (_, _, inner) = strip_ref_ty(&ty);
        if let Some(args) = extract_generic_args(inner, "Option")
            && !args.is_empty()
        {
            return args[0].clone();
        }
    }
    if let Some(val) = fallback_val
        && let Some(vty) = infer_expr_ty(val, vars, fn_sigs)
    {
        return vty;
    }
    vec![PreTok::ident("i64")]
}

fn try_lower_option_mut_sugar(
    tokens: &[PreTok],
    recv: &[PreTok],
    cur: usize,
    vars: &HashMap<String, Vec<PreTok>>,
    fn_sigs: &HashMap<String, FnSigInfo>,
    uid: &mut usize,
) -> Option<ParsedSugar> {
    let mname = tokens[cur + 1].text.as_str();
    let after_call = skip_balanced_group(tokens, cur + 2);
    let args = split_iter_call_args(&tokens[cur + 3..after_call - 1]);
    let id = *uid;
    *uid += 1;

    match mname {
        "take" if args.is_empty() => {
            let t_ty = infer_option_payload_ty(recv, None, vars, fn_sigs);
            let mut out = lex_pre_tokens("__eris_mem_replace(").unwrap();
            if !is_non_str_ref_expr(recv, vars, fn_sigs) {
                out.extend(lex_pre_tokens("&mut ").unwrap());
            }
            out.extend_from_slice(recv);
            out.extend(lex_pre_tokens(", Option::<").unwrap());
            out.extend(t_ty.iter().cloned());
            out.extend(lex_pre_tokens(">::None)").unwrap());
            let mut opt_ty = vec![PreTok::ident("Option"), PreTok::punct("<")];
            opt_ty.extend(t_ty);
            opt_ty.push(PreTok::punct(">"));
            Some(ParsedSugar { end: after_call, lowered: out, out_ty: Some(opt_ty), needs_mut_bind: false })
        }
        "replace" if args.len() == 1 => {
            let val_l = lower_sub_expr(&args[0], vars, fn_sigs, uid);
            let t_ty = infer_option_payload_ty(recv, Some(&val_l), vars, fn_sigs);
            let mut out = lex_pre_tokens("__eris_mem_replace(").unwrap();
            if !is_non_str_ref_expr(recv, vars, fn_sigs) {
                out.extend(lex_pre_tokens("&mut ").unwrap());
            }
            out.extend_from_slice(recv);
            out.extend(lex_pre_tokens(", Option::<").unwrap());
            out.extend(t_ty.iter().cloned());
            out.extend(lex_pre_tokens(">::Some(").unwrap());
            emit_wrapped_expr(&val_l, &mut out);
            out.extend(lex_pre_tokens("))").unwrap());
            let mut opt_ty = vec![PreTok::ident("Option"), PreTok::punct("<")];
            opt_ty.extend(t_ty);
            opt_ty.push(PreTok::punct(">"));
            Some(ParsedSugar { end: after_call, lowered: out, out_ty: Some(opt_ty), needs_mut_bind: false })
        }
        "get_or_insert" | "get_or_insert_with" if args.len() == 1 => {
            let is_lazy = mname == "get_or_insert_with";
            let (body_toks, t_ty) = if is_lazy {
                let cl = parse_iter_closure(&args[0])?;
                if !cl.params.is_empty() {
                    return None;
                }
                let bl = lower_sub_expr(&cl.body, vars, fn_sigs, uid);
                let ty = infer_option_payload_ty(recv, Some(&bl), vars, fn_sigs);
                (bl, ty)
            } else {
                let vl = lower_sub_expr(&args[0], vars, fn_sigs, uid);
                let ty = infer_option_payload_ty(recv, Some(&vl), vars, fn_sigs);
                (vl, ty)
            };
            let v_var = format!("__ogi_v_{}", id);
            let r_var = format!("__ogi_r_{}", id);
            let mut out = vec![PreTok::synth(PreTokKind::LBrace, "{")];
            if !is_lazy {
                out.extend(lex_pre_tokens(&format!("let {} = ", v_var)).unwrap());
                emit_wrapped_expr(&body_toks, &mut out);
                out.push(PreTok::punct(";"));
            }
            out.push(PreTok::ident("if"));
            out.extend_from_slice(recv);
            out.extend(lex_pre_tokens(".is_none() {").unwrap());
            if is_lazy {
                out.extend(lex_pre_tokens(&format!("let {} = {{", v_var)).unwrap());
                emit_closure_eval_block(&body_toks, &mut out);
                out.extend(lex_pre_tokens("};").unwrap());
            }
            out.extend_from_slice(recv);
            out.extend(lex_pre_tokens(" = Option::<").unwrap());
            out.extend(t_ty.iter().cloned());
            out.extend(lex_pre_tokens(&format!(">::Some({}); }} let {}: Option<&mut ", v_var, r_var)).unwrap());
            out.extend(t_ty.iter().cloned());
            out.extend(lex_pre_tokens("> = __eris_enum_as_ref(&mut ").unwrap());
            out.extend_from_slice(recv);
            out.extend(lex_pre_tokens(&format!("); {}.unwrap() }}", r_var)).unwrap());
            let mut mut_ref_ty = vec![PreTok::punct("&"), PreTok::ident("mut")];
            mut_ref_ty.extend(t_ty);
            Some(ParsedSugar { end: after_call, lowered: out, out_ty: Some(mut_ref_ty), needs_mut_bind: true })
        }
        _ => None,
    }
}

pub(super) fn try_lower_cmp_opt_sugar(
    tokens: &[PreTok],
    recv: &[PreTok],
    cur: usize,
    vars: &HashMap<String, Vec<PreTok>>,
    fn_sigs: &HashMap<String, FnSigInfo>,
    uid: &mut usize,
) -> Option<ParsedSugar> {
    let mname = tokens[cur + 1].text.as_str();
    match mname {
        "cmp" | "then_with" => try_lower_cmp_then_chain(tokens, recv, cur, vars, fn_sigs, uid),
        "partial_cmp" => try_lower_partial_cmp_sugar(tokens, recv, cur, vars, fn_sigs, uid),
        "lt" | "le" | "gt" | "ge" => try_lower_rel_method_sugar(tokens, recv, cur, vars, fn_sigs, uid),
        "sort" => try_lower_ord_sort(tokens, recv, cur, vars, fn_sigs, uid),
        "sort_by" => try_lower_sort_by(tokens, recv, cur, false, vars, fn_sigs, uid),
        "sort_by_key" => try_lower_sort_by(tokens, recv, cur, true, vars, fn_sigs, uid),
        "take" | "replace" | "get_or_insert" | "get_or_insert_with" => {
            try_lower_option_mut_sugar(tokens, recv, cur, vars, fn_sigs, uid)
        }
        "clone" => try_lower_prim_clone_sugar(tokens, recv, cur, vars, fn_sigs, uid),
        _ => None,
    }
}

fn try_lower_prim_clone_sugar(
    tokens: &[PreTok],
    recv: &[PreTok],
    cur: usize,
    vars: &HashMap<String, Vec<PreTok>>,
    fn_sigs: &HashMap<String, FnSigInfo>,
    uid: &mut usize,
) -> Option<ParsedSugar> {
    let after_call = skip_balanced_group(tokens, cur + 2);
    if cur + 3 != after_call - 1 {
        return None;
    }
    let ty = infer_expr_ty(recv, vars, fn_sigs)?;
    let (is_ref, _, inner) = strip_ref_ty(&ty);
    let is_prim = inner.len() == 1
        && matches!(
            inner[0].text.as_str(),
            "i64" | "i32" | "isize" | "u64" | "u32" | "usize" | "u8" | "f64" | "f32" | "bool" | "char" | "Ordering"
        );
    let is_str_ref = is_ref && inner.len() == 1 && inner[0].is_ident("str");
    if !is_prim && !is_str_ref {
        return None;
    }
    let recv_l = lower_sub_expr(recv, vars, fn_sigs, uid);
    let mut out = vec![PreTok::synth(PreTokKind::LBrace, "{")];
    if is_ref && !is_str_ref {
        out.push(PreTok::punct("*"));
    }
    out.push(PreTok::synth(PreTokKind::LParen, "("));
    out.extend(recv_l);
    out.extend(lex_pre_tokens(") }").unwrap());
    let out_ty = if is_str_ref { ty } else { inner.to_vec() };
    Some(ParsedSugar { end: after_call, lowered: out, out_ty: Some(out_ty), needs_mut_bind: false })
}

fn try_lower_ord_sort(
    tokens: &[PreTok],
    recv: &[PreTok],
    cur: usize,
    vars: &HashMap<String, Vec<PreTok>>,
    fn_sigs: &HashMap<String, FnSigInfo>,
    uid: &mut usize,
) -> Option<ParsedSugar> {
    let after_call = skip_balanced_group(tokens, cur + 2);
    if cur + 3 != after_call - 1 {
        return None;
    }
    let elem_ty = infer_seq_elem_ty(recv, vars, fn_sigs);
    if elem_ty.len() != 1 || elem_ty[0].kind != PreTokKind::Ident {
        return None;
    }
    let tname = elem_ty[0].text.as_str();
    if !fn_sigs.contains_key(&format!("{}::cmp", tname)) {
        return None;
    }
    let synth = lex_pre_tokens(&format!(".sort_by(|__so_a, __so_b| {}::cmp(__so_a, __so_b))", tname)).ok()?;
    let res = try_lower_sort_by(&synth, recv, 0, false, vars, fn_sigs, uid)?;
    Some(ParsedSugar { end: after_call, lowered: res.lowered, out_ty: res.out_ty, needs_mut_bind: res.needs_mut_bind })
}

fn try_lower_partial_cmp_sugar(
    tokens: &[PreTok],
    recv: &[PreTok],
    cur: usize,
    vars: &HashMap<String, Vec<PreTok>>,
    fn_sigs: &HashMap<String, FnSigInfo>,
    uid: &mut usize,
) -> Option<ParsedSugar> {
    let after_call = skip_balanced_group(tokens, cur + 2);
    let args = split_iter_call_args(&tokens[cur + 3..after_call - 1]);
    if args.len() != 1 || user_ty_has_method(recv, "partial_cmp", vars, fn_sigs).is_some() {
        return None;
    }
    let ty = infer_expr_ty(recv, vars, fn_sigs)?;
    let (_, _, inner) = strip_ref_ty(&ty);
    let is_fp = inner.len() == 1 && (inner[0].is_ident("f64") || inner[0].is_ident("f32"));
    let lhs_l = lower_sub_expr(recv, vars, fn_sigs, uid);
    let rhs_l = lower_sub_expr(&args[0], vars, fn_sigs, uid);
    let id = *uid;
    *uid += 1;
    let (lv, rv) = (format!("__pc_l_{}", id), format!("__pc_r_{}", id));
    let mut out = vec![PreTok::synth(PreTokKind::LBrace, "{")];
    if is_fp {
        out.extend(lex_pre_tokens(&format!("let {}: f64 = ", lv)).unwrap());
        let (lref, _, _) = strip_ref_ty(&ty);
        if lref {
            out.push(PreTok::punct("*"));
        }
        emit_wrapped_expr(&lhs_l, &mut out);
        out.extend(lex_pre_tokens(&format!("; let {}: f64 = *(", rv)).unwrap());
        out.extend(rhs_l);
        out.extend(
            lex_pre_tokens(&format!(
                "); if {l} < {r} {{ Some(Ordering::Less) }} else if {l} > {r} {{ Some(Ordering::Greater) }} else if {l} == {r} {{ Some(Ordering::Equal) }} else {{ None }} }}",
                l = lv,
                r = rv
            ))
            .unwrap(),
        );
    } else {
        let ord_expr = lower_single_cmp(recv, &args[0], vars, fn_sigs, uid);
        out.extend(lex_pre_tokens("Some(").unwrap());
        out.extend(ord_expr);
        out.extend(lex_pre_tokens(") }").unwrap());
    }
    Some(ParsedSugar {
        end: after_call,
        lowered: out,
        out_ty: lex_pre_tokens("Option<Ordering>").ok(),
        needs_mut_bind: false,
    })
}

fn try_lower_rel_method_sugar(
    tokens: &[PreTok],
    recv: &[PreTok],
    cur: usize,
    vars: &HashMap<String, Vec<PreTok>>,
    fn_sigs: &HashMap<String, FnSigInfo>,
    uid: &mut usize,
) -> Option<ParsedSugar> {
    let mname = tokens[cur + 1].text.as_str();
    let after_call = skip_balanced_group(tokens, cur + 2);
    let args = split_iter_call_args(&tokens[cur + 3..after_call - 1]);
    if args.len() != 1 {
        return None;
    }
    let has_pord = user_ty_has_method(recv, "partial_cmp", vars, fn_sigs).is_some();
    let has_ord = user_ty_has_method(recv, "cmp", vars, fn_sigs).is_some();
    if !has_pord && !has_ord {
        return None;
    }
    let lhs_l = lower_sub_expr(recv, vars, fn_sigs, uid);
    let rhs_l = lower_sub_expr(&args[0], vars, fn_sigs, uid);
    let mut out = vec![PreTok::synth(PreTokKind::LBrace, "{")];
    let pat = match mname {
        "lt" => "Ordering::Less",
        "le" => "Ordering::Less | Ordering::Equal",
        "gt" => "Ordering::Greater",
        _ => "Ordering::Greater | Ordering::Equal",
    };
    if has_ord {
        out.extend(lex_pre_tokens("match ").unwrap());
        emit_wrapped_expr(&lhs_l, &mut out);
        out.extend(lex_pre_tokens(".cmp(").unwrap());
        out.extend(rhs_l);
        out.extend(lex_pre_tokens(&format!(") {{ {} => true, _ => false }} }}", pat)).unwrap());
    } else {
        out.extend(lex_pre_tokens("match ").unwrap());
        emit_wrapped_expr(&lhs_l, &mut out);
        out.extend(lex_pre_tokens(".partial_cmp(").unwrap());
        out.extend(rhs_l);
        out.extend(
            lex_pre_tokens(&format!(
                ") {{ Some(__rl) => match __rl {{ {} => true, _ => false }}, None => false }} }}",
                pat
            ))
            .unwrap(),
        );
    }
    Some(ParsedSugar {
        end: after_call,
        lowered: out,
        out_ty: Some(vec![PreTok::ident("bool")]),
        needs_mut_bind: false,
    })
}
