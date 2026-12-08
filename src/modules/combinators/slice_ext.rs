//! Milestone 42 combinator & slice/Vec ergonomics:
//! - `Option::inspect`, `Result::{inspect, inspect_err}`, `Option::xor`, `Result::{copied, cloned}`
//! - `std::cmp::{min_by, max_by, min_by_key, max_by_key}`
//! - `slice::{get, get_mut, split_at_checked, is_sorted_by, is_sorted_by_key}`, `Vec::pop_if`

use std::collections::HashMap;

use super::cmp_opt::bind_sort_param_ty;
use super::collections_ext::{emit_typed_mut_slice_bind, emit_typed_slice_bind, extract_slice_like_elem_ty};
use super::expr_ty::infer_expr_ty;
use super::lower::{CombEnumKind, CombStep};
use super::sugar::{ParsedSugar, emit_wrapped_expr, lower_sub_expr};
use super::types::{FnSigInfo, extract_generic_args, strip_ref_ty};
use crate::modules::iter::{emit_closure_eval_block, emit_iter_pat_bind, parse_iter_closure};
use crate::modules::pretok::{PreTok, PreTokKind, lex_pre_tokens, skip_balanced_group, split_iter_call_args};

pub(super) fn is_copy_prim_ty(ty: &[PreTok]) -> bool {
    (ty.len() == 1
        && matches!(
            ty[0].text.as_str(),
            "i64" | "i32" | "isize" | "u64" | "u32" | "usize" | "u8" | "f64" | "f32" | "bool" | "char" | "Ordering"
        ))
        || (ty.len() >= 2 && ty[0].is_punct("&") && !ty[1].is_ident("mut"))
}

/// Lower `std::cmp::{min_by, max_by, min_by_key, max_by_key}` free function calls.
pub(super) fn try_lower_cmp_free_fns(
    expr: &[PreTok],
    i: usize,
    vars: &HashMap<String, Vec<PreTok>>,
    fn_sigs: &HashMap<String, FnSigInfo>,
    uid: &mut usize,
) -> Option<(Vec<PreTok>, usize)> {
    let fname = expr[i].text.as_str();
    let is_min = match fname {
        "__eris_cmp_min_by" | "__eris_cmp_min_by_key" => true,
        "__eris_cmp_max_by" | "__eris_cmp_max_by_key" => false,
        _ => return None,
    };
    let is_key = fname.ends_with("_key");
    if i + 1 >= expr.len() || expr[i + 1].kind != PreTokKind::LParen {
        return None;
    }
    let end = skip_balanced_group(expr, i + 1);
    let args = split_iter_call_args(&expr[i + 2..end - 1]);
    if args.len() != 3 {
        return None;
    }
    let cl = parse_iter_closure(&args[2])?;
    if is_key && cl.params.len() != 1 || !is_key && cl.params.len() != 2 {
        return None;
    }
    let a_l = lower_sub_expr(&args[0], vars, fn_sigs, uid);
    let b_l = lower_sub_expr(&args[1], vars, fn_sigs, uid);
    let body_l = lower_sub_expr(&cl.body, vars, fn_sigs, uid);
    let id = *uid;
    *uid += 1;
    let (va, vb, ra, rb) =
        (format!("__cm_a_{}", id), format!("__cm_b_{}", id), format!("__cm_ra_{}", id), format!("__cm_rb_{}", id));
    let mut out = vec![PreTok::synth(PreTokKind::LBrace, "{")];
    out.extend(lex_pre_tokens(&format!("let {} = ", va)).unwrap());
    emit_wrapped_expr(&a_l, &mut out);
    out.extend(lex_pre_tokens(&format!("; let {} = ", vb)).unwrap());
    emit_wrapped_expr(&b_l, &mut out);
    out.push(PreTok::punct(";"));

    if is_key {
        let (ka, kb) = (format!("__cm_ka_{}", id), format!("__cm_kb_{}", id));
        out.extend(lex_pre_tokens(&format!("let {} = &{}; let {} = {{", ra, va, ka)).unwrap());
        emit_iter_pat_bind(&cl.params[0], &ra, None, false, &mut out);
        emit_closure_eval_block(&body_l, &mut out);
        out.extend(lex_pre_tokens(&format!("}}; let {} = &{}; let {} = {{", rb, vb, kb)).unwrap());
        emit_iter_pat_bind(&cl.params[0], &rb, None, false, &mut out);
        emit_closure_eval_block(&body_l, &mut out);
        // Rust tie-break: min_by_key returns first on equal; max_by_key returns second on equal.
        let cond = if is_min {
            format!("}}; if {} < {} {{ {} }} else {{ {} }} }}", kb, ka, vb, va)
        } else {
            format!("}}; if {} > {} {{ {} }} else {{ {} }} }}", ka, kb, va, vb)
        };
        out.extend(lex_pre_tokens(&cond).unwrap());
    } else {
        let ord_v = format!("__cm_o_{}", id);
        out.extend(
            lex_pre_tokens(&format!("let {} = &{}; let {} = &{}; let {}: Ordering = {{", ra, va, rb, vb, ord_v))
                .unwrap(),
        );
        emit_iter_pat_bind(&cl.params[0], &ra, None, false, &mut out);
        emit_iter_pat_bind(&cl.params[1], &rb, None, false, &mut out);
        emit_closure_eval_block(&body_l, &mut out);
        let tail = if is_min {
            format!("}}; match {} {{ Ordering::Greater => {}, _ => {} }} }}", ord_v, vb, va)
        } else {
            format!("}}; match {} {{ Ordering::Greater => {}, _ => {} }} }}", ord_v, va, vb)
        };
        out.extend(lex_pre_tokens(&tail).unwrap());
    }
    Some((out, end))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn lower_m42_comb_step(
    step: &CombStep,
    cur_var: &str,
    cur_kind: &mut CombEnumKind,
    assign_prefix: &str,
    assign_suffix: &str,
    is_last: bool,
    vars: &HashMap<String, Vec<PreTok>>,
    fn_sigs: &HashMap<String, FnSigInfo>,
    uid: &mut usize,
    out: &mut Vec<PreTok>,
    final_ty: &mut Option<Vec<PreTok>>,
) {
    match step {
        CombStep::Inspect(cl) => {
            let id = *uid;
            *uid += 1;
            let (vv, rv) = (format!("__cbi_v_{}", id), format!("__cbi_r_{}", id));
            let body_l = lower_sub_expr(&cl.body, vars, fn_sigs, uid);
            match cur_kind.clone() {
                CombEnumKind::Opt(in_t) => {
                    out.extend(
                        lex_pre_tokens(&format!(
                            "{}match {} {{ Some({}) => {{ let {} = &{}; {{",
                            assign_prefix, cur_var, vv, rv, vv
                        ))
                        .unwrap(),
                    );
                    emit_iter_pat_bind(&cl.params[0], &rv, None, false, out);
                    emit_closure_eval_block(&body_l, out);
                    out.extend(lex_pre_tokens("}; Option::<").unwrap());
                    out.extend(in_t.iter().cloned());
                    out.extend(lex_pre_tokens(&format!(">::Some({}) }}, None => Option::<", vv)).unwrap());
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
                    let ev = format!("__cbi_e_{}", id);
                    out.extend(
                        lex_pre_tokens(&format!(
                            "{}match {} {{ Ok({}) => {{ let {} = &{}; {{",
                            assign_prefix, cur_var, vv, rv, vv
                        ))
                        .unwrap(),
                    );
                    emit_iter_pat_bind(&cl.params[0], &rv, None, false, out);
                    emit_closure_eval_block(&body_l, out);
                    out.extend(lex_pre_tokens("}; Result::<").unwrap());
                    out.extend(ok_t.iter().cloned());
                    out.push(PreTok::punct(","));
                    out.extend(err_t.iter().cloned());
                    out.extend(lex_pre_tokens(&format!(">::Ok({}) }}, Err({}) => Result::<", vv, ev)).unwrap());
                    out.extend(ok_t.iter().cloned());
                    out.push(PreTok::punct(","));
                    out.extend(err_t.iter().cloned());
                    out.extend(lex_pre_tokens(&format!(">::Err({}) }}{}", ev, assign_suffix)).unwrap());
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
        CombStep::InspectErr(cl) => {
            let id = *uid;
            *uid += 1;
            let (vv, ev, rv) = (format!("__cbie_v_{}", id), format!("__cbie_e_{}", id), format!("__cbie_r_{}", id));
            let body_l = lower_sub_expr(&cl.body, vars, fn_sigs, uid);
            let (ok_t, err_t) = match cur_kind.clone() {
                CombEnumKind::Res(ok_t, err_t) => (ok_t, err_t),
                CombEnumKind::Opt(t) => (t, vec![PreTok::ident("i64")]),
            };
            out.extend(
                lex_pre_tokens(&format!("{}match {} {{ Ok({}) => Result::<", assign_prefix, cur_var, vv)).unwrap(),
            );
            out.extend(ok_t.iter().cloned());
            out.push(PreTok::punct(","));
            out.extend(err_t.iter().cloned());
            out.extend(lex_pre_tokens(&format!(">::Ok({}), Err({}) => {{ let {} = &{}; {{", vv, ev, rv, ev)).unwrap());
            emit_iter_pat_bind(&cl.params[0], &rv, None, false, out);
            emit_closure_eval_block(&body_l, out);
            out.extend(lex_pre_tokens("}; Result::<").unwrap());
            out.extend(ok_t.iter().cloned());
            out.push(PreTok::punct(","));
            out.extend(err_t.iter().cloned());
            out.extend(lex_pre_tokens(&format!(">::Err({}) }} }}{}", ev, assign_suffix)).unwrap());
            if is_last {
                let mut ft = vec![PreTok::ident("Result"), PreTok::punct("<")];
                ft.extend(ok_t);
                ft.push(PreTok::punct(","));
                ft.extend(err_t);
                ft.push(PreTok::punct(">"));
                *final_ty = Some(ft);
            }
        }
        CombStep::Xor(other_expr) => {
            let id = *uid;
            *uid += 1;
            let (ov, av) = (format!("__cbx_o_{}", id), format!("__cbx_a_{}", id));
            let in_t = match cur_kind.clone() {
                CombEnumKind::Opt(t) | CombEnumKind::Res(t, _) => t,
            };
            let other_l = lower_sub_expr(other_expr, vars, fn_sigs, uid);
            out.extend(lex_pre_tokens(&format!("let {}: Option<", ov)).unwrap());
            out.extend(in_t.iter().cloned());
            out.extend(lex_pre_tokens("> = ").unwrap());
            emit_wrapped_expr(&other_l, out);
            out.extend(
                lex_pre_tokens(&format!(
                    "; {}match {} {{ Some({}) => {{ match {} {{ Some(_) => Option::<",
                    assign_prefix, cur_var, av, ov
                ))
                .unwrap(),
            );
            out.extend(in_t.iter().cloned());
            out.extend(lex_pre_tokens(&format!(">::None, None => Option::<")).unwrap());
            out.extend(in_t.iter().cloned());
            out.extend(lex_pre_tokens(&format!(">::Some({}) }} }}, None => {} }}{}", av, ov, assign_suffix)).unwrap());
            *cur_kind = CombEnumKind::Opt(in_t.clone());
            if is_last {
                let mut ft = vec![PreTok::ident("Option"), PreTok::punct("<")];
                ft.extend(in_t);
                ft.push(PreTok::punct(">"));
                *final_ty = Some(ft);
            }
        }
        CombStep::Copied { cloned } => {
            let id = *uid;
            *uid += 1;
            let (vv, ev) = (format!("__cbrc_v_{}", id), format!("__cbrc_e_{}", id));
            match cur_kind.clone() {
                CombEnumKind::Opt(in_t) => {
                    let (_, _, inner_t) = strip_ref_ty(&in_t);
                    let out_t = inner_t.to_vec();
                    let val_e = if *cloned && !is_copy_prim_ty(&out_t) {
                        format!("{}.clone()", vv)
                    } else {
                        format!("*{}", vv)
                    };
                    out.extend(
                        lex_pre_tokens(&format!("{}match {} {{ Some({}) => Option::<", assign_prefix, cur_var, vv))
                            .unwrap(),
                    );
                    out.extend(out_t.iter().cloned());
                    out.extend(lex_pre_tokens(&format!(">::Some({}), None => Option::<", val_e)).unwrap());
                    out.extend(out_t.iter().cloned());
                    out.extend(lex_pre_tokens(&format!(">::None }}{}", assign_suffix)).unwrap());
                    *cur_kind = CombEnumKind::Opt(out_t.clone());
                    if is_last {
                        let mut ft = vec![PreTok::ident("Option"), PreTok::punct("<")];
                        ft.extend(out_t);
                        ft.push(PreTok::punct(">"));
                        *final_ty = Some(ft);
                    }
                }
                CombEnumKind::Res(ok_t, err_t) => {
                    let (_, _, inner_ok) = strip_ref_ty(&ok_t);
                    let out_ok = inner_ok.to_vec();
                    let val_e = if *cloned && !is_copy_prim_ty(&out_ok) {
                        format!("{}.clone()", vv)
                    } else {
                        format!("*{}", vv)
                    };
                    out.extend(
                        lex_pre_tokens(&format!("{}match {} {{ Ok({}) => Result::<", assign_prefix, cur_var, vv))
                            .unwrap(),
                    );
                    out.extend(out_ok.iter().cloned());
                    out.push(PreTok::punct(","));
                    out.extend(err_t.iter().cloned());
                    out.extend(lex_pre_tokens(&format!(">::Ok({}), Err({}) => Result::<", val_e, ev)).unwrap());
                    out.extend(out_ok.iter().cloned());
                    out.push(PreTok::punct(","));
                    out.extend(err_t.iter().cloned());
                    out.extend(lex_pre_tokens(&format!(">::Err({}) }}{}", ev, assign_suffix)).unwrap());
                    *cur_kind = CombEnumKind::Res(out_ok.clone(), err_t.clone());
                    if is_last {
                        let mut ft = vec![PreTok::ident("Result"), PreTok::punct("<")];
                        ft.extend(out_ok);
                        ft.push(PreTok::punct(","));
                        ft.extend(err_t);
                        ft.push(PreTok::punct(">"));
                        *final_ty = Some(ft);
                    }
                }
            }
        }
        _ => unreachable!(),
    }
}

pub(super) fn find_top_level_range_op(toks: &[PreTok]) -> Option<(usize, bool)> {
    let mut depth = 0usize;
    for (i, t) in toks.iter().enumerate() {
        match t.kind {
            PreTokKind::LParen | PreTokKind::LBracket | PreTokKind::LBrace => depth += 1,
            PreTokKind::RParen | PreTokKind::RBracket | PreTokKind::RBrace => depth = depth.saturating_sub(1),
            _ if depth == 0 && t.is_punct("..") => return Some((i, false)),
            _ if depth == 0 && t.is_punct("..=") => return Some((i, true)),
            _ => {}
        }
    }
    None
}

pub(super) fn try_lower_slice_ext_sugar(
    tokens: &[PreTok],
    recv: &[PreTok],
    cur: usize,
    vars: &HashMap<String, Vec<PreTok>>,
    fn_sigs: &HashMap<String, FnSigInfo>,
    uid: &mut usize,
) -> Option<ParsedSugar> {
    let mname = tokens[cur + 1].text.as_str();
    if !matches!(mname, "get" | "get_mut" | "split_at_checked" | "is_sorted_by" | "is_sorted_by_key" | "pop_if") {
        return None;
    }
    let after_call = skip_balanced_group(tokens, cur + 2);
    let args = split_iter_call_args(&tokens[cur + 3..after_call - 1]);
    if args.len() != 1 {
        return None;
    }
    let recv_ty = infer_expr_ty(recv, vars, fn_sigs)?;

    if mname == "pop_if" {
        let (_, _, inner) = strip_ref_ty(&recv_ty);
        let elem_ty = extract_generic_args(inner, "Vec").and_then(|mut a| (a.len() == 1).then(|| a.remove(0)))?;
        let cl = parse_iter_closure(&args[0])?;
        if cl.params.len() != 1 {
            return None;
        }
        let recv_l = lower_sub_expr(recv, vars, fn_sigs, uid);
        let mut cl_vars = vars.clone();
        bind_sort_param_ty(&cl.params[0], &elem_ty, &mut cl_vars);
        let body_l = lower_sub_expr(&cl.body, &cl_vars, fn_sigs, uid);
        let id = *uid;
        *uid += 1;
        let (lv, xv, pv) = (format!("__pi_n_{}", id), format!("__pi_x_{}", id), format!("__pi_p_{}", id));
        let mut out = vec![PreTok::synth(PreTokKind::LBrace, "{")];
        out.extend(lex_pre_tokens(&format!("let {}: usize = ", lv)).unwrap());
        out.extend(recv_l.iter().cloned());
        out.extend(lex_pre_tokens(&format!(".len(); if {} == 0usize {{ Option::<", lv)).unwrap());
        out.extend(elem_ty.iter().cloned());
        out.extend(lex_pre_tokens(&format!(">::None }} else {{ let {}: bool = {{ let {} = &mut ", pv, xv)).unwrap());
        out.extend(recv_l.iter().cloned());
        out.extend(lex_pre_tokens(&format!("[{} - 1usize];", lv)).unwrap());
        emit_iter_pat_bind(&cl.params[0], &xv, None, false, &mut out);
        emit_closure_eval_block(&body_l, &mut out);
        out.extend(lex_pre_tokens(&format!("}}; if {} {{ Option::<", pv)).unwrap());
        out.extend(elem_ty.iter().cloned());
        out.extend(lex_pre_tokens(">::Some(").unwrap());
        out.extend(recv_l);
        out.extend(lex_pre_tokens(".pop()) } else { Option::<").unwrap());
        out.extend(elem_ty.iter().cloned());
        out.extend(lex_pre_tokens(">::None } } }").unwrap());
        let mut ot = vec![PreTok::ident("Option"), PreTok::punct("<")];
        ot.extend(elem_ty);
        ot.push(PreTok::punct(">"));
        return Some(ParsedSugar { end: after_call, lowered: out, out_ty: Some(ot), needs_mut_bind: false });
    }

    let elem_ty = extract_slice_like_elem_ty(&recv_ty)?;
    let recv_l = lower_sub_expr(recv, vars, fn_sigs, uid);
    let id = *uid;
    *uid += 1;
    let st = format!("__sx_t_{}", id);

    match mname {
        "get" => {
            let sv = format!("__sg_s_{}", id);
            if let Some((rp, incl)) = find_top_level_range_op(&args[0]) {
                let lo_toks = &args[0][..rp];
                let hi_toks = &args[0][rp + 1..];
                let (lv, hv, nv) = (format!("__sg_lo_{}", id), format!("__sg_hi_{}", id), format!("__sg_n_{}", id));
                let mut out = vec![PreTok::synth(PreTokKind::LBrace, "{")];
                emit_typed_slice_bind(&recv_l, &elem_ty, &sv, &st, &mut out);
                out.extend(lex_pre_tokens(&format!("let {}: usize = {}.len(); let {}: usize = ", nv, sv, lv)).unwrap());
                if lo_toks.is_empty() {
                    out.extend(lex_pre_tokens("0usize").unwrap());
                } else {
                    let lo_l = lower_sub_expr(lo_toks, vars, fn_sigs, uid);
                    emit_wrapped_expr(&lo_l, &mut out);
                }
                out.extend(lex_pre_tokens(&format!("; let {}: usize = ", hv)).unwrap());
                if hi_toks.is_empty() {
                    out.extend(lex_pre_tokens(&nv).unwrap());
                } else {
                    let hi_l = lower_sub_expr(hi_toks, vars, fn_sigs, uid);
                    emit_wrapped_expr(&hi_l, &mut out);
                    if incl {
                        out.extend(lex_pre_tokens(" + 1usize").unwrap());
                    }
                }
                out.extend(
                    lex_pre_tokens(&format!("; if {} <= {} && {} <= {} {{ Option::<&[", lv, hv, hv, nv)).unwrap(),
                );
                out.extend(elem_ty.iter().cloned());
                out.extend(
                    lex_pre_tokens(&format!("]>::Some(&{}[{}..{}]) }} else {{ Option::<&[", sv, lv, hv)).unwrap(),
                );
                out.extend(elem_ty.iter().cloned());
                out.extend(lex_pre_tokens("]>::None } }").unwrap());
                let mut ot = lex_pre_tokens("Option<&[").unwrap();
                ot.extend(elem_ty);
                ot.extend(lex_pre_tokens("]>").unwrap());
                return Some(ParsedSugar { end: after_call, lowered: out, out_ty: Some(ot), needs_mut_bind: false });
            }
            let idx_l = lower_sub_expr(&args[0], vars, fn_sigs, uid);
            let iv = format!("__sg_i_{}", id);
            let mut out = vec![PreTok::synth(PreTokKind::LBrace, "{")];
            emit_typed_slice_bind(&recv_l, &elem_ty, &sv, &st, &mut out);
            out.extend(lex_pre_tokens(&format!("let {}: usize = ", iv)).unwrap());
            emit_wrapped_expr(&idx_l, &mut out);
            out.extend(lex_pre_tokens(&format!("; if {} < {}.len() {{ Option::<&", iv, sv)).unwrap());
            out.extend(elem_ty.iter().cloned());
            out.extend(lex_pre_tokens(&format!(">::Some(&{}[{}]) }} else {{ Option::<&", sv, iv)).unwrap());
            out.extend(elem_ty.iter().cloned());
            out.extend(lex_pre_tokens(">::None } }").unwrap());
            let mut ot = lex_pre_tokens("Option<&").unwrap();
            ot.extend(elem_ty);
            ot.push(PreTok::punct(">"));
            Some(ParsedSugar { end: after_call, lowered: out, out_ty: Some(ot), needs_mut_bind: false })
        }
        "get_mut" => {
            let idx_l = lower_sub_expr(&args[0], vars, fn_sigs, uid);
            let (sv, iv) = (format!("__sgm_s_{}", id), format!("__sgm_i_{}", id));
            let mut out = vec![PreTok::synth(PreTokKind::LBrace, "{")];
            emit_typed_mut_slice_bind(&recv_l, &elem_ty, &sv, &mut out);
            out.extend(lex_pre_tokens(&format!("let {}: usize = ", iv)).unwrap());
            emit_wrapped_expr(&idx_l, &mut out);
            out.extend(lex_pre_tokens(&format!("; if {} < {}.len() {{ Option::<&mut ", iv, sv)).unwrap());
            out.extend(elem_ty.iter().cloned());
            out.extend(lex_pre_tokens(&format!(">::Some(&mut {}[{}]) }} else {{ Option::<&mut ", sv, iv)).unwrap());
            out.extend(elem_ty.iter().cloned());
            out.extend(lex_pre_tokens(">::None } }").unwrap());
            let mut ot = lex_pre_tokens("Option<&mut ").unwrap();
            ot.extend(elem_ty);
            ot.push(PreTok::punct(">"));
            Some(ParsedSugar { end: after_call, lowered: out, out_ty: Some(ot), needs_mut_bind: false })
        }
        "split_at_checked" => {
            let mid_l = lower_sub_expr(&args[0], vars, fn_sigs, uid);
            let (sv, mv) = (format!("__sac_s_{}", id), format!("__sac_m_{}", id));
            let mut out = vec![PreTok::synth(PreTokKind::LBrace, "{")];
            emit_typed_slice_bind(&recv_l, &elem_ty, &sv, &st, &mut out);
            out.extend(lex_pre_tokens(&format!("let {}: usize = ", mv)).unwrap());
            emit_wrapped_expr(&mid_l, &mut out);
            out.extend(lex_pre_tokens(&format!("; if {} <= {}.len() {{ Option::<(&[", mv, sv)).unwrap());
            out.extend(elem_ty.iter().cloned());
            out.extend(lex_pre_tokens("], &[").unwrap());
            out.extend(elem_ty.iter().cloned());
            out.extend(lex_pre_tokens(&format!("])>::Some({}.split_at({})) }} else {{ Option::<(&[", sv, mv)).unwrap());
            out.extend(elem_ty.iter().cloned());
            out.extend(lex_pre_tokens("], &[").unwrap());
            out.extend(elem_ty.iter().cloned());
            out.extend(lex_pre_tokens("])>::None } }").unwrap());
            let mut ot = lex_pre_tokens("Option<(&[").unwrap();
            ot.extend(elem_ty.iter().cloned());
            ot.extend(lex_pre_tokens("], &[").unwrap());
            ot.extend(elem_ty);
            ot.extend(lex_pre_tokens("])>").unwrap());
            Some(ParsedSugar { end: after_call, lowered: out, out_ty: Some(ot), needs_mut_bind: false })
        }
        "is_sorted_by" => {
            let cl = parse_iter_closure(&args[0])?;
            if cl.params.len() != 2 {
                return None;
            }
            let mut cl_vars = vars.clone();
            bind_sort_param_ty(&cl.params[0], &elem_ty, &mut cl_vars);
            bind_sort_param_ty(&cl.params[1], &elem_ty, &mut cl_vars);
            let body_l = lower_sub_expr(&cl.body, &cl_vars, fn_sigs, uid);
            let (sv, iv, okv, ra, rb) = (
                format!("__isb_s_{}", id),
                format!("__isb_i_{}", id),
                format!("__isb_ok_{}", id),
                format!("__isb_a_{}", id),
                format!("__isb_b_{}", id),
            );
            let mut out = vec![PreTok::synth(PreTokKind::LBrace, "{")];
            emit_typed_slice_bind(&recv_l, &elem_ty, &sv, &st, &mut out);
            out.extend(
                lex_pre_tokens(&format!(
                    "let mut {}: bool = true; let mut {}: usize = 1usize; while {} < {}.len() {{ let {} = &{}[{} - 1usize]; let {} = &{}[{}]; let __isb_p: bool = {{",
                    okv, iv, iv, sv, ra, sv, iv, rb, sv, iv
                ))
                .unwrap(),
            );
            emit_iter_pat_bind(&cl.params[0], &ra, None, false, &mut out);
            emit_iter_pat_bind(&cl.params[1], &rb, None, false, &mut out);
            emit_closure_eval_block(&body_l, &mut out);
            out.extend(
                lex_pre_tokens(&format!(
                    "}}; if !__isb_p {{ {} = false; break; }} {} += 1usize; }} {} }}",
                    okv, iv, okv
                ))
                .unwrap(),
            );
            Some(ParsedSugar {
                end: after_call,
                lowered: out,
                out_ty: Some(vec![PreTok::ident("bool")]),
                needs_mut_bind: false,
            })
        }
        "is_sorted_by_key" => {
            let cl = parse_iter_closure(&args[0])?;
            if cl.params.len() != 1 {
                return None;
            }
            let mut cl_vars = vars.clone();
            bind_sort_param_ty(&cl.params[0], &elem_ty, &mut cl_vars);
            let body_l = lower_sub_expr(&cl.body, &cl_vars, fn_sigs, uid);
            let (sv, iv, okv, ra, rb, ka, kb) = (
                format!("__isk_s_{}", id),
                format!("__isk_i_{}", id),
                format!("__isk_ok_{}", id),
                format!("__isk_a_{}", id),
                format!("__isk_b_{}", id),
                format!("__isk_ka_{}", id),
                format!("__isk_kb_{}", id),
            );
            let mut out = vec![PreTok::synth(PreTokKind::LBrace, "{")];
            emit_typed_slice_bind(&recv_l, &elem_ty, &sv, &st, &mut out);
            out.extend(
                lex_pre_tokens(&format!(
                    "let mut {}: bool = true; let mut {}: usize = 1usize; while {} < {}.len() {{ let {} = &{}[{} - 1usize]; let {} = {{",
                    okv, iv, iv, sv, ra, sv, iv, ka
                ))
                .unwrap(),
            );
            emit_iter_pat_bind(&cl.params[0], &ra, None, false, &mut out);
            emit_closure_eval_block(&body_l, &mut out);
            out.extend(lex_pre_tokens(&format!("}}; let {} = &{}[{}]; let {} = {{", rb, sv, iv, kb)).unwrap());
            emit_iter_pat_bind(&cl.params[0], &rb, None, false, &mut out);
            emit_closure_eval_block(&body_l, &mut out);
            out.extend(
                lex_pre_tokens(&format!(
                    "}}; if !({} <= {}) {{ {} = false; break; }} {} += 1usize; }} {} }}",
                    ka, kb, okv, iv, okv
                ))
                .unwrap(),
            );
            Some(ParsedSugar {
                end: after_call,
                lowered: out,
                out_ty: Some(vec![PreTok::ident("bool")]),
                needs_mut_bind: false,
            })
        }
        _ => None,
    }
}
