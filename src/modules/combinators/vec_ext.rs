//! Sugar lowering for `Vec::drain` (standalone), `Vec::resize_with`, `Vec::dedup_by` / `dedup_by_key`,
//! `slice::binary_search_by` / `binary_search_by_key`, and extra `Option`/`Result` combinator steps
//! (`zip`, `flatten`, `unwrap_or_default`, `is_some_and`, `is_ok_and`, `is_err_and`).

use std::collections::HashMap;

use super::cmp_opt::{bind_sort_param_ty, infer_seq_elem_ty};
use super::expr_ty::infer_expr_ty;
use super::lower::{CombEnumKind, CombStep};
use super::sugar::{ParsedSugar, default_expr_for_ty, emit_wrapped_expr, lower_sub_expr};
use super::types::{FnSigInfo, extract_generic_args};
use crate::modules::iter::{emit_closure_eval_block, emit_iter_pat_bind, emit_vec_drain_call, parse_iter_closure};
use crate::modules::pretok::{PreTok, PreTokKind, lex_pre_tokens, skip_balanced_group, split_iter_call_args};

fn try_lower_drain_standalone(
    tokens: &[PreTok],
    recv: &[PreTok],
    cur: usize,
    vars: &HashMap<String, Vec<PreTok>>,
    fn_sigs: &HashMap<String, FnSigInfo>,
    uid: &mut usize,
) -> Option<ParsedSugar> {
    let after_call = skip_balanced_group(tokens, cur + 2);
    let args = split_iter_call_args(&tokens[cur + 3..after_call - 1]);
    if args.len() != 1 {
        return None;
    }
    let arg_l = lower_sub_expr(&args[0], vars, fn_sigs, uid);
    let mut lowered = Vec::new();
    if !emit_vec_drain_call(recv, &arg_l, &mut lowered) {
        return None;
    }
    let out_ty = infer_expr_ty(recv, vars, fn_sigs);
    Some(ParsedSugar { end: after_call, lowered, out_ty, needs_mut_bind: false })
}

fn try_lower_resize_with(
    tokens: &[PreTok],
    recv: &[PreTok],
    cur: usize,
    vars: &HashMap<String, Vec<PreTok>>,
    fn_sigs: &HashMap<String, FnSigInfo>,
    uid: &mut usize,
) -> Option<ParsedSugar> {
    let after_call = skip_balanced_group(tokens, cur + 2);
    let args = split_iter_call_args(&tokens[cur + 3..after_call - 1]);
    if args.len() != 2 {
        return None;
    }
    let cl = parse_iter_closure(&args[1])?;
    if !cl.params.is_empty() {
        return None;
    }
    let len_l = lower_sub_expr(&args[0], vars, fn_sigs, uid);
    let body_l = lower_sub_expr(&cl.body, vars, fn_sigs, uid);
    let id = *uid;
    *uid += 1;
    let nl_v = format!("__rw_nl_{}", id);
    let it_v = format!("__rw_it_{}", id);
    let mut out = lex_pre_tokens(&format!("{{ let {}: usize = (", nl_v)).unwrap();
    out.extend(len_l);
    out.extend(lex_pre_tokens(&format!(") as usize; if {} <= ", nl_v)).unwrap());
    out.extend_from_slice(recv);
    out.extend(lex_pre_tokens(".len() { ").unwrap());
    out.extend_from_slice(recv);
    out.extend(lex_pre_tokens(&format!(".truncate({}); }} else {{ ", nl_v)).unwrap());
    out.extend_from_slice(recv);
    out.extend(lex_pre_tokens(&format!(".reserve({} - ", nl_v)).unwrap());
    out.extend_from_slice(recv);
    out.extend(lex_pre_tokens(".len()); while ").unwrap());
    out.extend_from_slice(recv);
    out.extend(lex_pre_tokens(&format!(".len() < {} {{ let {} = {{", nl_v, it_v)).unwrap());
    emit_closure_eval_block(&body_l, &mut out);
    out.extend(lex_pre_tokens("}; ").unwrap());
    out.extend_from_slice(recv);
    out.extend(lex_pre_tokens(&format!(".push({}); }} }} }}", it_v)).unwrap());
    Some(ParsedSugar { end: after_call, lowered: out, out_ty: None, needs_mut_bind: false })
}

fn try_lower_dedup_by(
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
    let n_v = format!("__dd_n_{}", id);
    let w_v = format!("__dd_w_{}", id);
    let r_v = format!("__dd_r_{}", id);
    let s_v = format!("__dd_s_{}", id);
    let lv = format!("__dd_l_{}", id);
    let rv = format!("__dd_rt_{}", id);
    let av = format!("__dd_a_{}", id);
    let bv = format!("__dd_b_{}", id);
    let ka = format!("__dd_ka_{}", id);
    let kb = format!("__dd_kb_{}", id);

    let mut out = lex_pre_tokens(&format!("{{ let {}: usize = ", n_v)).unwrap();
    out.extend_from_slice(recv);
    out.extend(
        lex_pre_tokens(&format!(
            ".len(); if {} > 1usize {{ let mut {}: usize = 1usize; let mut {}: usize = 1usize; while {} < {} {{ let {}: bool = {{",
            n_v, w_v, r_v, r_v, n_v, s_v
        ))
        .unwrap(),
    );
    let elem_is_scalar = elem_ty.len() == 1
        && matches!(
            elem_ty[0].text.as_str(),
            "i64" | "i32" | "isize" | "u64" | "u32" | "usize" | "u8" | "f64" | "f32" | "bool" | "char"
        );
    if is_by_key {
        out.extend(lex_pre_tokens(&format!("let {} = {{ let {} = &mut ", ka, av)).unwrap());
        out.extend_from_slice(recv);
        out.extend(lex_pre_tokens(&format!("[{}];", r_v)).unwrap());
        emit_iter_pat_bind(&cl.params[0], &av, None, false, &mut out);
        emit_closure_eval_block(&body_l, &mut out);
        out.extend(lex_pre_tokens(&format!("}}; let {} = {{ let {} = &mut ", kb, bv)).unwrap());
        out.extend_from_slice(recv);
        out.extend(lex_pre_tokens(&format!("[{} - 1usize];", w_v)).unwrap());
        emit_iter_pat_bind(&cl.params[0], &bv, None, false, &mut out);
        emit_closure_eval_block(&body_l, &mut out);
        out.extend(lex_pre_tokens(&format!("}}; {} == {}", ka, kb)).unwrap());
    } else if elem_is_scalar {
        out.extend(lex_pre_tokens(&format!("let ({}, {}) = ", lv, rv)).unwrap());
        out.extend_from_slice(recv);
        out.extend(
            lex_pre_tokens(&format!(
                ".as_mut_slice().split_at_mut({}); let {} = &mut {}[0usize]; let {} = &mut {}[{} - 1usize];",
                r_v, av, rv, bv, lv, w_v
            ))
            .unwrap(),
        );
        emit_iter_pat_bind(&cl.params[0], &av, None, false, &mut out);
        emit_iter_pat_bind(&cl.params[1], &bv, None, false, &mut out);
        emit_closure_eval_block(&body_l, &mut out);
    } else {
        out.extend(lex_pre_tokens(&format!("let {} = &", av)).unwrap());
        out.extend_from_slice(recv);
        out.extend(lex_pre_tokens(&format!("[{}]; let {} = &", r_v, bv)).unwrap());
        out.extend_from_slice(recv);
        out.extend(lex_pre_tokens(&format!("[{} - 1usize];", w_v)).unwrap());
        emit_iter_pat_bind(&cl.params[0], &av, None, false, &mut out);
        emit_iter_pat_bind(&cl.params[1], &bv, None, false, &mut out);
        emit_closure_eval_block(&body_l, &mut out);
    }
    out.extend(lex_pre_tokens(&format!("}}; if !{} {{ if {} != {} {{ ", s_v, w_v, r_v)).unwrap());
    out.extend_from_slice(recv);
    out.extend(
        lex_pre_tokens(&format!(".swap({}, {}); }} {} += 1usize; }} {} += 1usize; }} ", w_v, r_v, w_v, r_v)).unwrap(),
    );
    out.extend_from_slice(recv);
    out.extend(lex_pre_tokens(&format!(".truncate({}); }} else {{ ", w_v)).unwrap());
    out.extend_from_slice(recv);
    out.extend(lex_pre_tokens(&format!(".truncate({}); }} }}", n_v)).unwrap());
    Some(ParsedSugar { end: after_call, lowered: out, out_ty: None, needs_mut_bind: false })
}

fn try_lower_binary_search_by(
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
    let expected = if is_by_key { 2 } else { 1 };
    if args.len() != expected {
        return None;
    }
    let cl = parse_iter_closure(&args[expected - 1])?;
    if cl.params.len() != 1 {
        return None;
    }
    let elem_ty = infer_seq_elem_ty(recv, vars, fn_sigs);
    let mut cl_vars = vars.clone();
    bind_sort_param_ty(&cl.params[0], &elem_ty, &mut cl_vars);
    let body_l = lower_sub_expr(&cl.body, &cl_vars, fn_sigs, uid);
    let tgt_l = is_by_key.then(|| lower_sub_expr(&args[0], vars, fn_sigs, uid));

    let id = *uid;
    *uid += 1;
    let s_v = format!("__bs_s_{}", id);
    let sz_v = format!("__bs_sz_{}", id);
    let lo_v = format!("__bs_lo_{}", id);
    let hi_v = format!("__bs_hi_{}", id);
    let mid_v = format!("__bs_m_{}", id);
    let el_v = format!("__bs_e_{}", id);
    let ord_v = format!("__bs_o_{}", id);
    let res_v = format!("__bs_r_{}", id);
    let fnd_v = format!("__bs_f_{}", id);
    let tgt_v = format!("__bs_t_{}", id);
    let key_v = format!("__bs_k_{}", id);

    let mut out = vec![PreTok::synth(PreTokKind::LBrace, "{")];
    if recv.first().is_some_and(|t| t.kind == PreTokKind::LBracket) {
        let raw_v = format!("__bs_raw_{}", id);
        out.extend(lex_pre_tokens(&format!("let {} = ", raw_v)).unwrap());
        out.extend_from_slice(recv);
        out.extend(lex_pre_tokens(&format!("; let {} = {}.as_slice();", s_v, raw_v)).unwrap());
    } else if recv.first().is_some_and(|t| t.is_punct("&")) {
        out.extend(lex_pre_tokens(&format!("let {} = (", s_v)).unwrap());
        out.extend_from_slice(recv);
        out.extend(lex_pre_tokens(").as_slice();").unwrap());
    } else {
        out.extend(lex_pre_tokens(&format!("let {} = ", s_v)).unwrap());
        out.extend_from_slice(recv);
        out.extend(lex_pre_tokens(".as_slice();").unwrap());
    }
    if let Some(tl) = tgt_l {
        out.extend(lex_pre_tokens(&format!("let {} = ", tgt_v)).unwrap());
        emit_wrapped_expr(&tl, &mut out);
        out.push(PreTok::punct(";"));
    }
    out.extend(
        lex_pre_tokens(&format!(
            "let mut {}: usize = {}.len(); let mut {}: usize = 0usize; let mut {}: usize = {}; \
             let mut {}: Result<usize, usize> = Result::<usize, usize>::Err(0usize); \
             let mut {}: bool = false; while {} < {} {{ let {}: usize = {} + {} / 2usize; \
             let {}: Ordering = {{ let {} = &{}[{}];",
            sz_v, s_v, lo_v, hi_v, sz_v, res_v, fnd_v, lo_v, hi_v, mid_v, lo_v, sz_v, ord_v, el_v, s_v, mid_v
        ))
        .unwrap(),
    );
    if is_by_key {
        out.extend(lex_pre_tokens(&format!("let {} = {{", key_v)).unwrap());
        emit_iter_pat_bind(&cl.params[0], &el_v, None, false, &mut out);
        emit_closure_eval_block(&body_l, &mut out);
        out.extend(
            lex_pre_tokens(&format!(
                "}}; let __bs_kl_{} = &{}; if __bs_kl_{} < {} {{ Ordering::Less }} else if __bs_kl_{} > {} {{ Ordering::Greater }} else {{ Ordering::Equal }}",
                id, key_v, id, tgt_v, id, tgt_v
            ))
            .unwrap(),
        );
    } else {
        emit_iter_pat_bind(&cl.params[0], &el_v, None, false, &mut out);
        emit_closure_eval_block(&body_l, &mut out);
    }
    out.extend(
        lex_pre_tokens(&format!(
            "}}; match {} {{ Ordering::Less => {{ {} = {} + 1usize; }} Ordering::Greater => {{ {} = {}; }} \
             Ordering::Equal => {{ {} = Result::<usize, usize>::Ok({}); {} = true; break; }} }} \
             {} = {} - {}; }} if !{} {{ {} = Result::<usize, usize>::Err({}); }} {} }}",
            ord_v, lo_v, mid_v, hi_v, mid_v, res_v, mid_v, fnd_v, sz_v, hi_v, lo_v, fnd_v, res_v, lo_v, res_v
        ))
        .unwrap(),
    );
    Some(ParsedSugar {
        end: after_call,
        lowered: out,
        out_ty: lex_pre_tokens("Result<usize, usize>").ok(),
        needs_mut_bind: false,
    })
}

fn try_lower_vec_retain_mut(
    tokens: &[PreTok],
    recv: &[PreTok],
    cur: usize,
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
    if cl.params.len() != 1 {
        return None;
    }
    let elem_ty = infer_seq_elem_ty(recv, vars, fn_sigs);
    let mut cl_vars = vars.clone();
    bind_sort_param_ty(&cl.params[0], &elem_ty, &mut cl_vars);
    let body_l = lower_sub_expr(&cl.body, &cl_vars, fn_sigs, uid);

    let id = *uid;
    *uid += 1;
    let (nv, wv, rv, ev, kv) = (
        format!("__rm_n_{}", id),
        format!("__rm_w_{}", id),
        format!("__rm_r_{}", id),
        format!("__rm_e_{}", id),
        format!("__rm_k_{}", id),
    );
    let mut out = vec![PreTok::synth(PreTokKind::LBrace, "{")];
    out.extend(lex_pre_tokens(&format!("let {}: usize = ", nv)).unwrap());
    out.extend_from_slice(recv);
    out.extend(
        lex_pre_tokens(&format!(
            ".len(); let mut {}: usize = 0usize; let mut {}: usize = 0usize; \
             while {} < {} {{ let {}: bool = {{ let {} = &mut ",
            wv, rv, rv, nv, kv, ev
        ))
        .unwrap(),
    );
    out.extend_from_slice(recv);
    out.extend(lex_pre_tokens(&format!("[{}];", rv)).unwrap());
    emit_iter_pat_bind(&cl.params[0], &ev, None, false, &mut out);
    emit_closure_eval_block(&body_l, &mut out);
    out.extend(lex_pre_tokens(&format!("}}; if {} {{ if {} != {} {{ ", kv, wv, rv)).unwrap());
    out.extend_from_slice(recv);
    out.extend(
        lex_pre_tokens(&format!(".swap({}, {}); }} {} += 1usize; }} {} += 1usize; }} ", wv, rv, wv, rv)).unwrap(),
    );
    out.extend_from_slice(recv);
    out.extend(lex_pre_tokens(&format!(".truncate({}); }}", wv)).unwrap());
    Some(ParsedSugar { end: after_call, lowered: out, out_ty: None, needs_mut_bind: false })
}

pub(super) fn try_lower_vec_ext_sugar(
    tokens: &[PreTok],
    recv: &[PreTok],
    cur: usize,
    vars: &HashMap<String, Vec<PreTok>>,
    fn_sigs: &HashMap<String, FnSigInfo>,
    uid: &mut usize,
) -> Option<ParsedSugar> {
    match tokens[cur + 1].text.as_str() {
        "drain" => try_lower_drain_standalone(tokens, recv, cur, vars, fn_sigs, uid),
        "resize_with" => try_lower_resize_with(tokens, recv, cur, vars, fn_sigs, uid),
        "dedup_by" => try_lower_dedup_by(tokens, recv, cur, false, vars, fn_sigs, uid),
        "dedup_by_key" => try_lower_dedup_by(tokens, recv, cur, true, vars, fn_sigs, uid),
        "binary_search_by" => try_lower_binary_search_by(tokens, recv, cur, false, vars, fn_sigs, uid),
        "binary_search_by_key" => try_lower_binary_search_by(tokens, recv, cur, true, vars, fn_sigs, uid),
        "retain_mut" => try_lower_vec_retain_mut(tokens, recv, cur, vars, fn_sigs, uid),
        _ => None,
    }
}

/// Lower the M34 `Option`/`Result` combinator steps (`Zip`, `Flatten`, `UnwrapOrDefault`,
/// `IsSomeAnd`, `IsOkAnd`, `IsErrAnd`) inside `lower_comb_chain`.
#[allow(clippy::too_many_arguments)]
pub(super) fn lower_extra_comb_step(
    step: &CombStep,
    cur_var: &str,
    cur_kind: &mut CombEnumKind,
    assign_prefix: &str,
    assign_suffix: &str,
    step_hint: Option<&[PreTok]>,
    is_last: bool,
    vars: &HashMap<String, Vec<PreTok>>,
    fn_sigs: &HashMap<String, FnSigInfo>,
    uid: &mut usize,
    out: &mut Vec<PreTok>,
    final_ty: &mut Option<Vec<PreTok>>,
) {
    match step {
        CombStep::OkOr(err_expr) => {
            let in_t = match cur_kind.clone() {
                CombEnumKind::Opt(t) | CombEnumKind::Res(t, _) => t,
            };
            let e_ty = step_hint
                .and_then(|h| extract_generic_args(h, "Result").and_then(|mut a| (a.len() == 2).then(|| a.remove(1))))
                .or_else(|| infer_expr_ty(err_expr, vars, fn_sigs))
                .unwrap_or_else(|| vec![PreTok::ident("i64")]);
            let cv = format!("__cbv_{}", *uid);
            *uid += 1;
            out.extend(
                lex_pre_tokens(&format!("{}match {} {{ Some({}) => Result::<", assign_prefix, cur_var, cv)).unwrap(),
            );
            out.extend(in_t.iter().cloned());
            out.push(PreTok::punct(","));
            out.extend(e_ty.iter().cloned());
            out.extend(lex_pre_tokens(&format!(">::Ok({}), None => Result::<", cv)).unwrap());
            out.extend(in_t.iter().cloned());
            out.push(PreTok::punct(","));
            out.extend(e_ty.iter().cloned());
            out.extend(lex_pre_tokens(">::Err(").unwrap());
            out.extend(err_expr.iter().cloned());
            out.extend(lex_pre_tokens(&format!(") }}{}", assign_suffix)).unwrap());
            *cur_kind = CombEnumKind::Res(in_t.clone(), e_ty.clone());
            if is_last {
                let mut ft = vec![PreTok::ident("Result"), PreTok::punct("<")];
                ft.extend(in_t);
                ft.push(PreTok::punct(","));
                ft.extend(e_ty);
                ft.push(PreTok::punct(">"));
                *final_ty = Some(ft);
            }
        }
        CombStep::OkOrElse(cl) => {
            let in_t = match cur_kind.clone() {
                CombEnumKind::Opt(t) | CombEnumKind::Res(t, _) => t,
            };
            let e_ty = step_hint
                .and_then(|h| extract_generic_args(h, "Result").and_then(|mut a| (a.len() == 2).then(|| a.remove(1))))
                .or_else(|| infer_expr_ty(&cl.body, vars, fn_sigs))
                .unwrap_or_else(|| vec![PreTok::ident("i64")]);
            let cv = format!("__cbv_{}", *uid);
            *uid += 1;
            out.extend(
                lex_pre_tokens(&format!("{}match {} {{ Some({}) => Result::<", assign_prefix, cur_var, cv)).unwrap(),
            );
            out.extend(in_t.iter().cloned());
            out.push(PreTok::punct(","));
            out.extend(e_ty.iter().cloned());
            out.extend(lex_pre_tokens(&format!(">::Ok({}), None => Result::<", cv)).unwrap());
            out.extend(in_t.iter().cloned());
            out.push(PreTok::punct(","));
            out.extend(e_ty.iter().cloned());
            out.extend(lex_pre_tokens(">::Err({").unwrap());
            emit_closure_eval_block(&cl.body, out);
            out.extend(lex_pre_tokens(&format!("}}) }}{}", assign_suffix)).unwrap());
            *cur_kind = CombEnumKind::Res(in_t.clone(), e_ty.clone());
            if is_last {
                let mut ft = vec![PreTok::ident("Result"), PreTok::punct("<")];
                ft.extend(in_t);
                ft.push(PreTok::punct(","));
                ft.extend(e_ty);
                ft.push(PreTok::punct(">"));
                *final_ty = Some(ft);
            }
        }
        CombStep::Zip(other_expr) => {
            let in_t = match cur_kind.clone() {
                CombEnumKind::Opt(t) | CombEnumKind::Res(t, _) => t,
            };
            let u_ty = step_hint
                .and_then(|h| extract_generic_args(h, "Option"))
                .and_then(|a| a.into_iter().next())
                .and_then(|inner| {
                    if inner.len() >= 2
                        && inner[0].kind == PreTokKind::LParen
                        && inner[inner.len() - 1].kind == PreTokKind::RParen
                    {
                        let elems = split_iter_call_args(&inner[1..inner.len() - 1]);
                        (elems.len() == 2).then(|| elems[1].clone())
                    } else {
                        None
                    }
                })
                .or_else(|| {
                    infer_expr_ty(other_expr, vars, fn_sigs)
                        .and_then(|ty| extract_generic_args(&ty, "Option").and_then(|a| a.into_iter().next()))
                })
                .unwrap_or_else(|| vec![PreTok::ident("i64")]);
            let mut pair_ty = vec![PreTok::synth(PreTokKind::LParen, "(")];
            pair_ty.extend(in_t);
            pair_ty.push(PreTok::punct(","));
            pair_ty.extend(u_ty);
            pair_ty.push(PreTok::synth(PreTokKind::RParen, ")"));
            let id = *uid;
            *uid += 1;
            let zb = format!("__cbzb_{}", id);
            let za = format!("__cbza_{}", id);
            let zv = format!("__cbzv_{}", id);
            let zr = format!("__cbzr_{}", id);
            let zp = format!("__cbzp_{}", id);
            out.extend(lex_pre_tokens(&format!("let {} = (", zb)).unwrap());
            out.extend(other_expr.iter().cloned());
            out.extend(
                lex_pre_tokens(&format!(
                    "); {}match {} {{ Some({}) => {{ let {} = match {} {{ Some({}) => {{ let {} = ({}, {}); Option::<",
                    assign_prefix, cur_var, za, zr, zb, zv, zp, za, zv
                ))
                .unwrap(),
            );
            out.extend(pair_ty.iter().cloned());
            out.extend(lex_pre_tokens(&format!(">::Some({}) }}, None => Option::<", zp)).unwrap());
            out.extend(pair_ty.iter().cloned());
            out.extend(lex_pre_tokens(&format!(">::None }}; {} }}, None => Option::<", zr)).unwrap());
            out.extend(pair_ty.iter().cloned());
            out.extend(lex_pre_tokens(&format!(">::None }}{}", assign_suffix)).unwrap());
            *cur_kind = CombEnumKind::Opt(pair_ty.clone());
            if is_last {
                let mut ft = vec![PreTok::ident("Option"), PreTok::punct("<")];
                ft.extend(pair_ty);
                ft.push(PreTok::punct(">"));
                *final_ty = Some(ft);
            }
        }
        CombStep::Flatten => {
            let inner_t = match cur_kind.clone() {
                CombEnumKind::Opt(t) | CombEnumKind::Res(t, _) => extract_generic_args(&t, "Option")
                    .and_then(|a| a.into_iter().next())
                    .or_else(|| {
                        step_hint.and_then(|h| extract_generic_args(h, "Option")).and_then(|a| a.into_iter().next())
                    })
                    .unwrap_or_else(|| vec![PreTok::ident("i64")]),
            };
            let fv = format!("__cbfl_{}", *uid);
            *uid += 1;
            out.extend(
                lex_pre_tokens(&format!(
                    "{}match {} {{ Some({}) => {}, None => Option::<",
                    assign_prefix, cur_var, fv, fv
                ))
                .unwrap(),
            );
            out.extend(inner_t.iter().cloned());
            out.extend(lex_pre_tokens(&format!(">::None }}{}", assign_suffix)).unwrap());
            *cur_kind = CombEnumKind::Opt(inner_t.clone());
            if is_last {
                let mut ft = vec![PreTok::ident("Option"), PreTok::punct("<")];
                ft.extend(inner_t);
                ft.push(PreTok::punct(">"));
                *final_ty = Some(ft);
            }
        }
        CombStep::Transpose => {
            let id = *uid;
            *uid += 1;
            let (tv, kv, ev) = (format!("__cbtr_{}", id), format!("__cbtk_{}", id), format!("__cbte_{}", id));
            match cur_kind.clone() {
                CombEnumKind::Opt(inner) => {
                    let (ok_ty, err_ty) = extract_generic_args(&inner, "Result")
                        .and_then(|mut a| (a.len() == 2).then(|| (a.remove(0), a.remove(0))))
                        .or_else(|| {
                            step_hint
                                .and_then(|h| extract_generic_args(h, "Result"))
                                .and_then(|mut a| (a.len() == 2).then(|| (a.remove(0), a.remove(0))))
                                .and_then(|(ot, et)| {
                                    let t = extract_generic_args(&ot, "Option")?.into_iter().next()?;
                                    Some((t, et))
                                })
                        })
                        .unwrap_or_else(|| (vec![PreTok::ident("i64")], vec![PreTok::ident("i64")]));
                    let mut opt_t = vec![PreTok::ident("Option"), PreTok::punct("<")];
                    opt_t.extend(ok_ty.iter().cloned());
                    opt_t.push(PreTok::punct(">"));
                    out.extend(
                        lex_pre_tokens(&format!(
                            "{}match {} {{ Some({}) => {{ match {} {{ Ok({}) => Result::<",
                            assign_prefix, cur_var, tv, tv, kv
                        ))
                        .unwrap(),
                    );
                    out.extend(opt_t.iter().cloned());
                    out.push(PreTok::punct(","));
                    out.extend(err_ty.iter().cloned());
                    out.extend(lex_pre_tokens(">::Ok(Option::<").unwrap());
                    out.extend(ok_ty.iter().cloned());
                    out.extend(lex_pre_tokens(&format!(">::Some({})), Err({}) => Result::<", kv, ev)).unwrap());
                    out.extend(opt_t.iter().cloned());
                    out.push(PreTok::punct(","));
                    out.extend(err_ty.iter().cloned());
                    out.extend(lex_pre_tokens(&format!(">::Err({}) }} }}, None => Result::<", ev)).unwrap());
                    out.extend(opt_t.iter().cloned());
                    out.push(PreTok::punct(","));
                    out.extend(err_ty.iter().cloned());
                    out.extend(lex_pre_tokens(">::Ok(Option::<").unwrap());
                    out.extend(ok_ty);
                    out.extend(lex_pre_tokens(&format!(">::None) }}{}", assign_suffix)).unwrap());
                    *cur_kind = CombEnumKind::Res(opt_t.clone(), err_ty.clone());
                    if is_last {
                        let mut ft = vec![PreTok::ident("Result"), PreTok::punct("<")];
                        ft.extend(opt_t);
                        ft.push(PreTok::punct(","));
                        ft.extend(err_ty);
                        ft.push(PreTok::punct(">"));
                        *final_ty = Some(ft);
                    }
                }
                CombEnumKind::Res(ok_outer, err_ty) => {
                    let ok_ty = extract_generic_args(&ok_outer, "Option")
                        .and_then(|a| a.into_iter().next())
                        .or_else(|| {
                            step_hint
                                .and_then(|h| extract_generic_args(h, "Option"))
                                .and_then(|a| a.into_iter().next())
                                .and_then(|r| extract_generic_args(&r, "Result"))
                                .and_then(|a| a.into_iter().next())
                        })
                        .unwrap_or_else(|| vec![PreTok::ident("i64")]);
                    let mut res_t = vec![PreTok::ident("Result"), PreTok::punct("<")];
                    res_t.extend(ok_ty.iter().cloned());
                    res_t.push(PreTok::punct(","));
                    res_t.extend(err_ty.iter().cloned());
                    res_t.push(PreTok::punct(">"));
                    out.extend(
                        lex_pre_tokens(&format!(
                            "{}match {} {{ Ok({}) => {{ match {} {{ Some({}) => Option::<",
                            assign_prefix, cur_var, tv, tv, kv
                        ))
                        .unwrap(),
                    );
                    out.extend(res_t.iter().cloned());
                    out.extend(lex_pre_tokens(">::Some(Result::<").unwrap());
                    out.extend(ok_ty.iter().cloned());
                    out.push(PreTok::punct(","));
                    out.extend(err_ty.iter().cloned());
                    out.extend(lex_pre_tokens(&format!(">::Ok({})), None => Option::<", kv)).unwrap());
                    out.extend(res_t.iter().cloned());
                    out.extend(lex_pre_tokens(&format!(">::None }} }}, Err({}) => Option::<", ev)).unwrap());
                    out.extend(res_t.iter().cloned());
                    out.extend(lex_pre_tokens(">::Some(Result::<").unwrap());
                    out.extend(ok_ty);
                    out.push(PreTok::punct(","));
                    out.extend(err_ty);
                    out.extend(lex_pre_tokens(&format!(">::Err({})) }}{}", ev, assign_suffix)).unwrap());
                    *cur_kind = CombEnumKind::Opt(res_t.clone());
                    if is_last {
                        let mut ft = vec![PreTok::ident("Option"), PreTok::punct("<")];
                        ft.extend(res_t);
                        ft.push(PreTok::punct(">"));
                        *final_ty = Some(ft);
                    }
                }
            }
        }
        CombStep::Clone => {
            let id = *uid;
            *uid += 1;
            let (kv, ev) = (format!("__cbcl_{}", id), format!("__cbce_{}", id));
            let is_copy_prim = |ty: &[PreTok]| -> bool {
                (ty.len() == 1
                    && matches!(
                        ty[0].text.as_str(),
                        "i64"
                            | "i32"
                            | "isize"
                            | "u64"
                            | "u32"
                            | "usize"
                            | "u8"
                            | "f64"
                            | "f32"
                            | "bool"
                            | "char"
                            | "Ordering"
                    ))
                    || (ty.len() >= 2 && ty[0].is_punct("&") && !ty[1].is_ident("mut"))
            };
            match cur_kind.clone() {
                CombEnumKind::Opt(in_t) => {
                    let v_expr = if is_copy_prim(&in_t) { kv.clone() } else { format!("{}.clone()", kv) };
                    out.extend(
                        lex_pre_tokens(&format!("{}match {} {{ Some({}) => Option::<", assign_prefix, cur_var, kv))
                            .unwrap(),
                    );
                    out.extend(in_t.iter().cloned());
                    out.extend(lex_pre_tokens(&format!(">::Some({}), None => Option::<", v_expr)).unwrap());
                    out.extend(in_t.iter().cloned());
                    out.extend(lex_pre_tokens(&format!(">::None }}{}", assign_suffix)).unwrap());
                    if is_last {
                        let mut ft = vec![PreTok::ident("Option"), PreTok::punct("<")];
                        ft.extend(in_t);
                        ft.push(PreTok::punct(">"));
                        *final_ty = Some(ft);
                    }
                }
                CombEnumKind::Res(ok_t, err_t) => {
                    let ok_e = if is_copy_prim(&ok_t) { kv.clone() } else { format!("{}.clone()", kv) };
                    let err_e = if is_copy_prim(&err_t) { ev.clone() } else { format!("{}.clone()", ev) };
                    out.extend(
                        lex_pre_tokens(&format!("{}match {} {{ Ok({}) => Result::<", assign_prefix, cur_var, kv))
                            .unwrap(),
                    );
                    out.extend(ok_t.iter().cloned());
                    out.push(PreTok::punct(","));
                    out.extend(err_t.iter().cloned());
                    out.extend(lex_pre_tokens(&format!(">::Ok({}), Err({}) => Result::<", ok_e, ev)).unwrap());
                    out.extend(ok_t.iter().cloned());
                    out.push(PreTok::punct(","));
                    out.extend(err_t.iter().cloned());
                    out.extend(lex_pre_tokens(&format!(">::Err({}) }}{}", err_e, assign_suffix)).unwrap());
                    if is_last {
                        let mut ft = vec![PreTok::ident("Result"), PreTok::punct("<")];
                        ft.extend(ok_t);
                        ft.push(PreTok::punct(","));
                        ft.extend(err_t);
                        ft.push(PreTok::punct(">"));
                        *final_ty = Some(ft);
                    }
                }
            }
        }
        CombStep::UnwrapOrDefault => {
            let is_res = matches!(cur_kind, CombEnumKind::Res(_, _));
            let in_t = step_hint.map(|h| h.to_vec()).unwrap_or_else(|| match cur_kind.clone() {
                CombEnumKind::Opt(t) | CombEnumKind::Res(t, _) => t,
            });
            let def_expr = default_expr_for_ty(&in_t);
            let uv = format!("__cbuv_{}", *uid);
            *uid += 1;
            let (pos_arm, neg_arm) = if is_res { ("Ok", "Err(_)") } else { ("Some", "None") };
            out.extend(
                lex_pre_tokens(&format!(
                    "{}match {} {{ {}({}) => {}, {} => {{",
                    assign_prefix, cur_var, pos_arm, uv, uv, neg_arm
                ))
                .unwrap(),
            );
            out.extend(def_expr);
            out.extend(lex_pre_tokens(&format!("}} }}{}", assign_suffix)).unwrap());
            if is_last {
                *final_ty = Some(in_t);
            }
        }
        CombStep::IsSomeAnd(cl) | CombStep::IsOkAnd(cl) => {
            let is_res = matches!(step, CombStep::IsOkAnd(_));
            let iv = format!("__cbiv_{}", *uid);
            *uid += 1;
            let (pos_arm, neg_arm) = if is_res { ("Ok", "Err(_)") } else { ("Some", "None") };
            out.extend(
                lex_pre_tokens(&format!("{}match {} {{ {}({}) => {{", assign_prefix, cur_var, pos_arm, iv)).unwrap(),
            );
            emit_iter_pat_bind(&cl.params[0], &iv, None, false, out);
            emit_closure_eval_block(&cl.body, out);
            out.extend(lex_pre_tokens(&format!("}}, {} => false }}{}", neg_arm, assign_suffix)).unwrap());
            if is_last {
                *final_ty = Some(vec![PreTok::ident("bool")]);
            }
        }
        CombStep::IsErrAnd(cl) => {
            let iv = format!("__cbiv_{}", *uid);
            *uid += 1;
            out.extend(
                lex_pre_tokens(&format!("{}match {} {{ Ok(_) => false, Err({}) => {{", assign_prefix, cur_var, iv))
                    .unwrap(),
            );
            emit_iter_pat_bind(&cl.params[0], &iv, None, false, out);
            emit_closure_eval_block(&cl.body, out);
            out.extend(lex_pre_tokens(&format!("}} }}{}", assign_suffix)).unwrap());
            if is_last {
                *final_ty = Some(vec![PreTok::ident("bool")]);
            }
        }
        _ => unreachable!(),
    }
}
