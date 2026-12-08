//! Option/Result combinator chain parsing and match-expression lowering.

use std::collections::HashMap;

use super::desugar_comb_block;
use super::expr_ty::infer_expr_ty;
use super::types::{FnSigInfo, bind_closure_param_ty, extract_generic_args};
use crate::modules::flatten::is_rust_keyword_or_prim;
use crate::modules::iter::{
    IterClosure, emit_closure_eval_block, emit_iter_pat_bind, is_simple_lvalue_toks, parse_iter_closure,
    parse_opt_turbofish,
};
use crate::modules::pretok::{PreTok, PreTokKind, lex_pre_tokens, skip_balanced_group, split_iter_call_args};

#[derive(Clone, Debug)]
pub(crate) enum CombEnumKind {
    Opt(Vec<PreTok>),
    Res(Vec<PreTok>, Vec<PreTok>),
}

#[derive(Clone, Debug)]
pub(crate) enum CombStep {
    AsRef { is_mut: bool },
    Map(IterClosure),
    MapErr(IterClosure),
    AndThen(IterClosure),
    Filter(IterClosure),
    UnwrapOrElse(IterClosure),
    MapOr(Vec<PreTok>, IterClosure),
    MapOrElse(IterClosure, IterClosure),
    OrElse(IterClosure),
    OkOr(Vec<PreTok>),
    OkOrElse(IterClosure),
    Zip(Vec<PreTok>),
    Flatten,
    Transpose,
    Clone,
    UnwrapOrDefault,
    IsSomeAnd(IterClosure),
    IsOkAnd(IterClosure),
    IsErrAnd(IterClosure),
}

pub(crate) struct ParsedCombChain {
    pub(super) end: usize,
    pub(super) base: Vec<PreTok>,
    pub(super) base_is_ref: bool,
    pub(super) base_kind: CombEnumKind,
    pub(super) steps: Vec<CombStep>,
}

fn peel_leading_ref(ty: &[PreTok]) -> (&[PreTok], bool) {
    if !ty.is_empty() && ty[0].is_punct("&") {
        let mut p = 1usize;
        if p < ty.len() && ty[p].kind == PreTokKind::Lifetime {
            p += 1;
        }
        if p < ty.len() && ty[p].is_ident("mut") {
            p += 1;
        }
        (&ty[p..], true)
    } else {
        (ty, false)
    }
}

pub(crate) fn classify_comb_enum_from_ty(ty: &[PreTok]) -> Option<CombEnumKind> {
    let (inner, _) = peel_leading_ref(ty);
    if let Some(args) = extract_generic_args(inner, "Option")
        && args.len() == 1
    {
        return Some(CombEnumKind::Opt(args[0].clone()));
    }
    if let Some(args) = extract_generic_args(inner, "Result")
        && args.len() == 2
    {
        return Some(CombEnumKind::Res(args[0].clone(), args[1].clone()));
    }
    None
}

pub(crate) fn is_comb_method_name(m: &str) -> bool {
    matches!(
        m,
        "as_ref"
            | "as_mut"
            | "map"
            | "map_err"
            | "and_then"
            | "filter"
            | "unwrap_or_else"
            | "map_or"
            | "map_or_else"
            | "or_else"
            | "ok_or"
            | "ok_or_else"
            | "zip"
            | "flatten"
            | "transpose"
            | "clone"
            | "unwrap_or_default"
            | "is_some_and"
            | "is_ok_and"
            | "is_err_and"
    )
}

pub(crate) fn try_parse_comb_chain(
    tokens: &[PreTok],
    start: usize,
    hint_ty: Option<&[PreTok]>,
    vars: &HashMap<String, Vec<PreTok>>,
    fn_sigs: &HashMap<String, FnSigInfo>,
) -> Option<ParsedCombChain> {
    let n = tokens.len();
    if start >= n {
        return None;
    }
    if start > 0 && (tokens[start - 1].is_punct(".") || tokens[start - 1].is_punct("::")) {
        return None;
    }
    let mut p = start;
    match tokens[p].kind {
        PreTokKind::LParen | PreTokKind::LBracket => {
            p = skip_balanced_group(tokens, p);
        }
        PreTokKind::String | PreTokKind::Char => {
            p += 1;
        }
        PreTokKind::Ident
            if !is_rust_keyword_or_prim(&tokens[p].text)
                || tokens[p].is_ident("self")
                || (tokens[p].is_ident("char") && p + 1 < n && tokens[p + 1].is_punct("::")) =>
        {
            p += 1;
            while p + 1 < n && tokens[p].is_punct("::") {
                if tokens[p + 1].is_punct("<") {
                    let (_, np) = parse_opt_turbofish(tokens, p);
                    if np == p {
                        break;
                    }
                    p = np;
                } else if tokens[p + 1].kind == PreTokKind::Ident {
                    p += 2;
                } else {
                    break;
                }
            }
        }
        _ => return None,
    }
    // Advance postfix calls/fields until hitting the first combinator method call!
    let mut first_comb: Option<usize> = None;
    while p < n {
        if tokens[p].kind == PreTokKind::LParen || tokens[p].kind == PreTokKind::LBracket {
            p = skip_balanced_group(tokens, p);
        } else if tokens[p].is_punct(".") && p + 1 < n {
            if tokens[p + 1].kind == PreTokKind::Int {
                p += 2;
                continue;
            }
            if tokens[p + 1].kind != PreTokKind::Ident {
                break;
            }
            let mname = tokens[p + 1].text.as_str();
            let (tf, after_tf) = parse_opt_turbofish(tokens, p + 2);
            if after_tf < n && tokens[after_tf].kind == PreTokKind::LParen {
                if tf.is_none() && is_comb_method_name(mname) {
                    first_comb = Some(p);
                    break;
                }
                p = skip_balanced_group(tokens, after_tf);
            } else {
                p += 2;
            }
        } else {
            break;
        }
    }
    let base_end = first_comb?;
    let base = tokens[start..base_end].to_vec();

    // Parse 1+ combinator steps
    let mut cur = base_end;
    let mut steps = Vec::new();
    let mut has_unambiguous = false;
    let mut forced_res = false;
    let mut forced_opt = false;
    while cur + 2 < n && tokens[cur].is_punct(".") && tokens[cur + 1].kind == PreTokKind::Ident {
        let mname = tokens[cur + 1].text.as_str();
        let (tf, after_tf) = parse_opt_turbofish(tokens, cur + 2);
        if tf.is_some() || after_tf >= n || tokens[after_tf].kind != PreTokKind::LParen {
            break;
        }
        let after_call = skip_balanced_group(tokens, after_tf);
        let arg_slice = &tokens[after_tf + 1..after_call - 1];
        let parts = if arg_slice.is_empty() { Vec::new() } else { split_iter_call_args(arg_slice) };
        let step = match mname {
            "as_ref" if parts.is_empty() => CombStep::AsRef { is_mut: false },
            "as_mut" if parts.is_empty() => CombStep::AsRef { is_mut: true },
            "map" if parts.len() == 1 => {
                let cl = parse_iter_closure(&parts[0])?;
                if cl.params.len() != 1 {
                    break;
                }
                CombStep::Map(cl)
            }
            "map_err" if parts.len() == 1 => {
                let cl = parse_iter_closure(&parts[0])?;
                if cl.params.len() != 1 {
                    break;
                }
                has_unambiguous = true;
                if steps.is_empty() {
                    forced_res = true;
                }
                CombStep::MapErr(cl)
            }
            "and_then" if parts.len() == 1 => {
                let cl = parse_iter_closure(&parts[0])?;
                if cl.params.len() != 1 {
                    break;
                }
                has_unambiguous = true;
                CombStep::AndThen(cl)
            }
            "filter" if parts.len() == 1 => {
                let cl = parse_iter_closure(&parts[0])?;
                if cl.params.len() != 1 {
                    break;
                }
                if steps.is_empty() {
                    forced_opt = true;
                }
                CombStep::Filter(cl)
            }
            "unwrap_or_else" if parts.len() == 1 => {
                let cl = parse_iter_closure(&parts[0])?;
                if cl.params.len() > 1 {
                    break;
                }
                has_unambiguous = true;
                if steps.is_empty() {
                    if cl.params.is_empty() {
                        forced_opt = true;
                    } else {
                        forced_res = true;
                    }
                }
                steps.push(CombStep::UnwrapOrElse(cl));
                cur = after_call;
                break;
            }
            "map_or" if parts.len() == 2 => {
                let cl = parse_iter_closure(&parts[1])?;
                if cl.params.len() != 1 {
                    break;
                }
                has_unambiguous = true;
                steps.push(CombStep::MapOr(parts[0].clone(), cl));
                cur = after_call;
                break;
            }
            "map_or_else" if parts.len() == 2 => {
                let cl_def = parse_iter_closure(&parts[0])?;
                let cl_f = parse_iter_closure(&parts[1])?;
                if cl_def.params.len() > 1 || cl_f.params.len() != 1 {
                    break;
                }
                has_unambiguous = true;
                if steps.is_empty() {
                    if cl_def.params.is_empty() {
                        forced_opt = true;
                    } else {
                        forced_res = true;
                    }
                }
                steps.push(CombStep::MapOrElse(cl_def, cl_f));
                cur = after_call;
                break;
            }
            "or_else" if parts.len() == 1 => {
                let cl = parse_iter_closure(&parts[0])?;
                if cl.params.len() > 1 {
                    break;
                }
                has_unambiguous = true;
                if steps.is_empty() {
                    if cl.params.is_empty() {
                        forced_opt = true;
                    } else {
                        forced_res = true;
                    }
                }
                CombStep::OrElse(cl)
            }
            "ok_or" if parts.len() == 1 => {
                has_unambiguous = true;
                if steps.is_empty() {
                    forced_opt = true;
                }
                CombStep::OkOr(parts[0].clone())
            }
            "ok_or_else" if parts.len() == 1 => {
                let cl = parse_iter_closure(&parts[0])?;
                if !cl.params.is_empty() {
                    break;
                }
                has_unambiguous = true;
                if steps.is_empty() {
                    forced_opt = true;
                }
                CombStep::OkOrElse(cl)
            }
            "zip" if parts.len() == 1 => {
                if steps.is_empty() {
                    forced_opt = true;
                }
                CombStep::Zip(parts[0].clone())
            }
            "flatten" if parts.is_empty() => {
                if steps.is_empty() {
                    forced_opt = true;
                }
                CombStep::Flatten
            }
            "transpose" if parts.is_empty() => {
                has_unambiguous = true;
                CombStep::Transpose
            }
            "clone" if parts.is_empty() => CombStep::Clone,
            "unwrap_or_default" if parts.is_empty() => {
                has_unambiguous = true;
                steps.push(CombStep::UnwrapOrDefault);
                cur = after_call;
                break;
            }
            "is_some_and" | "is_ok_and" | "is_err_and" if parts.len() == 1 => {
                let cl = parse_iter_closure(&parts[0])?;
                if cl.params.len() != 1 {
                    break;
                }
                has_unambiguous = true;
                if steps.is_empty() {
                    if mname == "is_some_and" {
                        forced_opt = true;
                    } else {
                        forced_res = true;
                    }
                }
                let s = match mname {
                    "is_some_and" => CombStep::IsSomeAnd(cl),
                    "is_ok_and" => CombStep::IsOkAnd(cl),
                    _ => CombStep::IsErrAnd(cl),
                };
                steps.push(s);
                cur = after_call;
                break;
            }
            _ => break,
        };
        steps.push(step);
        cur = after_call;
    }

    if steps.is_empty() {
        return None;
    }
    let inferred_raw = infer_expr_ty(&base, vars, fn_sigs);
    let base_is_ref = inferred_raw.as_ref().is_some_and(|t| peel_leading_ref(t).1);
    let inferred_base = inferred_raw.as_deref().and_then(classify_comb_enum_from_ty);
    let hint_base = hint_ty.and_then(classify_comb_enum_from_ty);
    if inferred_base.is_none() && !has_unambiguous && hint_base.is_none() {
        return None;
    }
    let base_kind = if let Some(ib) = inferred_base {
        ib
    } else if forced_res {
        if let Some(CombEnumKind::Res(t, e)) = hint_base {
            CombEnumKind::Res(t, e)
        } else {
            CombEnumKind::Res(vec![PreTok::ident("i64")], vec![PreTok::ident("i64")])
        }
    } else if forced_opt {
        if let Some(CombEnumKind::Opt(t)) = hint_base {
            CombEnumKind::Opt(t)
        } else {
            CombEnumKind::Opt(vec![PreTok::ident("i64")])
        }
    } else if let Some(hb) = hint_base {
        hb
    } else {
        CombEnumKind::Opt(vec![PreTok::ident("i64")])
    };

    Some(ParsedCombChain { end: cur, base, base_is_ref, base_kind, steps })
}

pub(crate) fn lower_comb_chain(
    chain: &ParsedCombChain,
    hint_ty: Option<&[PreTok]>,
    vars: &HashMap<String, Vec<PreTok>>,
    fn_sigs: &HashMap<String, FnSigInfo>,
    uid: &mut usize,
) -> (Vec<PreTok>, Option<Vec<PreTok>>) {
    let mut out = Vec::new();
    out.push(PreTok::synth(PreTokKind::LBrace, "{"));

    let mut cur_var = format!("__cb_{}", *uid);
    *uid += 1;
    let first_as_ref = match chain.steps.first() {
        Some(CombStep::AsRef { is_mut }) => Some(*is_mut),
        Some(CombStep::Clone) => Some(false),
        _ => None,
    };
    if let Some(is_mut) = first_as_ref
        && !chain.base_is_ref
    {
        let amp = if is_mut { "&mut " } else { "&" };
        if is_simple_lvalue_toks(&chain.base) {
            out.extend(lex_pre_tokens(&format!("let {} = {}", cur_var, amp)).unwrap());
            out.extend(chain.base.iter().cloned());
            out.push(PreTok::punct(";"));
        } else {
            let tmp_var = format!("__cbt_{}", *uid);
            *uid += 1;
            let mut_kw = if is_mut { "mut " } else { "" };
            out.extend(lex_pre_tokens(&format!("let {}{} = ", mut_kw, tmp_var)).unwrap());
            out.extend(chain.base.iter().cloned());
            out.extend(lex_pre_tokens(&format!("; let {} = {}{};", cur_var, amp, tmp_var)).unwrap());
        }
    } else {
        out.extend(lex_pre_tokens(&format!("let {} = ", cur_var)).unwrap());
        out.extend(chain.base.iter().cloned());
        out.push(PreTok::punct(";"));
    }

    let mut cur_kind = chain.base_kind.clone();
    let total = chain.steps.len();
    let mut final_ty: Option<Vec<PreTok>> = None;

    for (sidx, step) in chain.steps.iter().enumerate() {
        let is_last = sidx + 1 == total;
        let step_hint = if is_last { hint_ty } else { None };
        let next_var = format!("__cb_{}", *uid);
        *uid += 1;
        let assign_prefix = if is_last { String::new() } else { format!("let {} = ", next_var) };
        let assign_suffix = if is_last { "" } else { ";" };

        match step {
            CombStep::AsRef { is_mut } => {
                let amp = if *is_mut { "&mut " } else { "&" };
                let borrow_arg = if sidx == 0 { cur_var.clone() } else { format!("{}{}", amp, cur_var) };
                let mk_ref = |inner: &[PreTok]| -> Vec<PreTok> {
                    let mut r = vec![PreTok::punct("&")];
                    if *is_mut {
                        r.push(PreTok::ident("mut"));
                    }
                    r.extend(inner.iter().cloned());
                    r
                };
                match cur_kind.clone() {
                    CombEnumKind::Opt(in_t) => {
                        let ref_t = mk_ref(&in_t);
                        let mut opt_ref_ty = vec![PreTok::ident("Option"), PreTok::punct("<")];
                        opt_ref_ty.extend(ref_t.iter().cloned());
                        opt_ref_ty.push(PreTok::punct(">"));
                        let dst_var = if is_last { format!("__cbar_{}", *uid) } else { next_var.clone() };
                        if is_last {
                            *uid += 1;
                        }
                        out.extend(lex_pre_tokens(&format!("let {}: ", dst_var)).unwrap());
                        out.extend(opt_ref_ty.iter().cloned());
                        out.extend(lex_pre_tokens(&format!(" = __eris_enum_as_ref({});", borrow_arg)).unwrap());
                        if is_last {
                            out.push(PreTok::ident(&dst_var));
                            final_ty = Some(opt_ref_ty);
                        }
                        cur_kind = CombEnumKind::Opt(ref_t);
                    }
                    CombEnumKind::Res(in_t, in_e) => {
                        let ref_t = mk_ref(&in_t);
                        let ref_e = mk_ref(&in_e);
                        let mut res_ref_ty = vec![PreTok::ident("Result"), PreTok::punct("<")];
                        res_ref_ty.extend(ref_t.iter().cloned());
                        res_ref_ty.push(PreTok::punct(","));
                        res_ref_ty.extend(ref_e.iter().cloned());
                        res_ref_ty.push(PreTok::punct(">"));
                        let dst_var = if is_last { format!("__cbar_{}", *uid) } else { next_var.clone() };
                        if is_last {
                            *uid += 1;
                        }
                        out.extend(lex_pre_tokens(&format!("let {}: ", dst_var)).unwrap());
                        out.extend(res_ref_ty.iter().cloned());
                        out.extend(lex_pre_tokens(&format!(" = __eris_enum_as_ref({});", borrow_arg)).unwrap());
                        if is_last {
                            out.push(PreTok::ident(&dst_var));
                            final_ty = Some(res_ref_ty);
                        }
                        cur_kind = CombEnumKind::Res(ref_t, ref_e);
                    }
                }
            }
            CombStep::Map(cl) => match cur_kind.clone() {
                CombEnumKind::Opt(in_t) => {
                    let mut cl_vars = vars.clone();
                    bind_closure_param_ty(&cl.params[0], &in_t, &mut cl_vars);
                    let u_ty = step_hint
                        .and_then(|h| extract_generic_args(h, "Option").map(|mut a| a.remove(0)))
                        .or_else(|| infer_expr_ty(&cl.body, &cl_vars, fn_sigs))
                        .unwrap_or(in_t);
                    let cv = format!("__cbv_{}", *uid);
                    *uid += 1;
                    out.extend(
                        lex_pre_tokens(&format!("{}match {} {{ Some({}) => Option::<", assign_prefix, cur_var, cv))
                            .unwrap(),
                    );
                    out.extend(u_ty.iter().cloned());
                    out.extend(lex_pre_tokens(">::Some({").unwrap());
                    emit_iter_pat_bind(&cl.params[0], &cv, None, false, &mut out);
                    emit_closure_eval_block(&cl.body, &mut out);
                    out.extend(lex_pre_tokens("}), None => Option::<").unwrap());
                    out.extend(u_ty.iter().cloned());
                    out.extend(lex_pre_tokens(&format!(">::None }}{}", assign_suffix)).unwrap());
                    cur_kind = CombEnumKind::Opt(u_ty.clone());
                    if is_last {
                        let mut ft = vec![PreTok::ident("Option"), PreTok::punct("<")];
                        ft.extend(u_ty);
                        ft.push(PreTok::punct(">"));
                        final_ty = Some(ft);
                    }
                }
                CombEnumKind::Res(in_t, in_e) => {
                    let mut cl_vars = vars.clone();
                    bind_closure_param_ty(&cl.params[0], &in_t, &mut cl_vars);
                    let u_ty = step_hint
                        .and_then(|h| extract_generic_args(h, "Result").map(|mut a| a.remove(0)))
                        .or_else(|| infer_expr_ty(&cl.body, &cl_vars, fn_sigs))
                        .unwrap_or(in_t);
                    let cv = format!("__cbv_{}", *uid);
                    let ce = format!("__cbe_{}", *uid);
                    *uid += 1;
                    out.extend(
                        lex_pre_tokens(&format!("{}match {} {{ Ok({}) => Result::<", assign_prefix, cur_var, cv))
                            .unwrap(),
                    );
                    out.extend(u_ty.iter().cloned());
                    out.push(PreTok::punct(","));
                    out.extend(in_e.iter().cloned());
                    out.extend(lex_pre_tokens(">::Ok({").unwrap());
                    emit_iter_pat_bind(&cl.params[0], &cv, None, false, &mut out);
                    emit_closure_eval_block(&cl.body, &mut out);
                    out.extend(lex_pre_tokens(&format!("}}), Err({}) => Result::<", ce)).unwrap());
                    out.extend(u_ty.iter().cloned());
                    out.push(PreTok::punct(","));
                    out.extend(in_e.iter().cloned());
                    out.extend(lex_pre_tokens(&format!(">::Err({}) }}{}", ce, assign_suffix)).unwrap());
                    cur_kind = CombEnumKind::Res(u_ty.clone(), in_e.clone());
                    if is_last {
                        let mut ft = vec![PreTok::ident("Result"), PreTok::punct("<")];
                        ft.extend(u_ty);
                        ft.push(PreTok::punct(","));
                        ft.extend(in_e);
                        ft.push(PreTok::punct(">"));
                        final_ty = Some(ft);
                    }
                }
            },
            CombStep::MapErr(cl) => {
                let (in_t, in_e) = match cur_kind.clone() {
                    CombEnumKind::Res(t, e) => (t, e),
                    CombEnumKind::Opt(t) => (t, vec![PreTok::ident("i64")]),
                };
                let mut cl_vars = vars.clone();
                bind_closure_param_ty(&cl.params[0], &in_e, &mut cl_vars);
                let f_ty = step_hint
                    .and_then(|h| {
                        extract_generic_args(h, "Result").and_then(|mut a| (a.len() == 2).then(|| a.remove(1)))
                    })
                    .or_else(|| infer_expr_ty(&cl.body, &cl_vars, fn_sigs))
                    .unwrap_or(in_e);
                let cv = format!("__cbv_{}", *uid);
                let ce = format!("__cbe_{}", *uid);
                *uid += 1;
                out.extend(
                    lex_pre_tokens(&format!("{}match {} {{ Ok({}) => Result::<", assign_prefix, cur_var, cv)).unwrap(),
                );
                out.extend(in_t.iter().cloned());
                out.push(PreTok::punct(","));
                out.extend(f_ty.iter().cloned());
                out.extend(lex_pre_tokens(&format!(">::Ok({}), Err({}) => Result::<", cv, ce)).unwrap());
                out.extend(in_t.iter().cloned());
                out.push(PreTok::punct(","));
                out.extend(f_ty.iter().cloned());
                out.extend(lex_pre_tokens(">::Err({").unwrap());
                emit_iter_pat_bind(&cl.params[0], &ce, None, false, &mut out);
                emit_closure_eval_block(&cl.body, &mut out);
                out.extend(lex_pre_tokens(&format!("}}) }}{}", assign_suffix)).unwrap());
                cur_kind = CombEnumKind::Res(in_t.clone(), f_ty.clone());
                if is_last {
                    let mut ft = vec![PreTok::ident("Result"), PreTok::punct("<")];
                    ft.extend(in_t);
                    ft.push(PreTok::punct(","));
                    ft.extend(f_ty);
                    ft.push(PreTok::punct(">"));
                    final_ty = Some(ft);
                }
            }
            CombStep::AndThen(cl) => match cur_kind.clone() {
                CombEnumKind::Opt(in_t) => {
                    let mut cl_vars = vars.clone();
                    bind_closure_param_ty(&cl.params[0], &in_t, &mut cl_vars);
                    let u_ty = step_hint
                        .and_then(|h| extract_generic_args(h, "Option").map(|mut a| a.remove(0)))
                        .or_else(|| {
                            infer_expr_ty(&cl.body, &cl_vars, fn_sigs)
                                .and_then(|t| extract_generic_args(&t, "Option").map(|mut a| a.remove(0)))
                        })
                        .unwrap_or(in_t);
                    let cv = format!("__cbv_{}", *uid);
                    *uid += 1;
                    out.extend(
                        lex_pre_tokens(&format!("{}match {} {{ Some({}) => {{", assign_prefix, cur_var, cv)).unwrap(),
                    );
                    emit_iter_pat_bind(&cl.params[0], &cv, None, false, &mut out);
                    emit_closure_eval_block(&cl.body, &mut out);
                    out.extend(lex_pre_tokens("}, None => Option::<").unwrap());
                    out.extend(u_ty.iter().cloned());
                    out.extend(lex_pre_tokens(&format!(">::None }}{}", assign_suffix)).unwrap());
                    cur_kind = CombEnumKind::Opt(u_ty.clone());
                    if is_last {
                        let mut ft = vec![PreTok::ident("Option"), PreTok::punct("<")];
                        ft.extend(u_ty);
                        ft.push(PreTok::punct(">"));
                        final_ty = Some(ft);
                    }
                }
                CombEnumKind::Res(in_t, in_e) => {
                    let mut cl_vars = vars.clone();
                    bind_closure_param_ty(&cl.params[0], &in_t, &mut cl_vars);
                    let u_ty = step_hint
                        .and_then(|h| extract_generic_args(h, "Result").map(|mut a| a.remove(0)))
                        .or_else(|| {
                            infer_expr_ty(&cl.body, &cl_vars, fn_sigs)
                                .and_then(|t| extract_generic_args(&t, "Result").map(|mut a| a.remove(0)))
                        })
                        .unwrap_or(in_t);
                    let cv = format!("__cbv_{}", *uid);
                    let ce = format!("__cbe_{}", *uid);
                    *uid += 1;
                    out.extend(
                        lex_pre_tokens(&format!("{}match {} {{ Ok({}) => {{", assign_prefix, cur_var, cv)).unwrap(),
                    );
                    emit_iter_pat_bind(&cl.params[0], &cv, None, false, &mut out);
                    emit_closure_eval_block(&cl.body, &mut out);
                    out.extend(lex_pre_tokens(&format!("}}, Err({}) => Result::<", ce)).unwrap());
                    out.extend(u_ty.iter().cloned());
                    out.push(PreTok::punct(","));
                    out.extend(in_e.iter().cloned());
                    out.extend(lex_pre_tokens(&format!(">::Err({}) }}{}", ce, assign_suffix)).unwrap());
                    cur_kind = CombEnumKind::Res(u_ty.clone(), in_e.clone());
                    if is_last {
                        let mut ft = vec![PreTok::ident("Result"), PreTok::punct("<")];
                        ft.extend(u_ty);
                        ft.push(PreTok::punct(","));
                        ft.extend(in_e);
                        ft.push(PreTok::punct(">"));
                        final_ty = Some(ft);
                    }
                }
            },
            CombStep::Filter(cl) => {
                let in_t = match cur_kind.clone() {
                    CombEnumKind::Opt(t) => t,
                    CombEnumKind::Res(t, _) => t,
                };
                let cv = format!("__cbv_{}", *uid);
                let cp = format!("__cbp_{}", *uid);
                *uid += 1;
                out.extend(
                    lex_pre_tokens(&format!(
                        "{}match {} {{ Some({}) => {{ let {} = {{",
                        assign_prefix, cur_var, cv, cp
                    ))
                    .unwrap(),
                );
                emit_iter_pat_bind(&cl.params[0], &cv, None, true, &mut out);
                emit_closure_eval_block(&cl.body, &mut out);
                out.extend(lex_pre_tokens(&format!("}}; if {} {{ Option::<", cp)).unwrap());
                out.extend(in_t.iter().cloned());
                out.extend(lex_pre_tokens(&format!(">::Some({}) }} else {{ Option::<", cv)).unwrap());
                out.extend(in_t.iter().cloned());
                out.extend(lex_pre_tokens(">::None } }, None => Option::<").unwrap());
                out.extend(in_t.iter().cloned());
                out.extend(lex_pre_tokens(&format!(">::None }}{}", assign_suffix)).unwrap());
                cur_kind = CombEnumKind::Opt(in_t.clone());
                if is_last {
                    let mut ft = vec![PreTok::ident("Option"), PreTok::punct("<")];
                    ft.extend(in_t);
                    ft.push(PreTok::punct(">"));
                    final_ty = Some(ft);
                }
            }
            CombStep::UnwrapOrElse(cl) => {
                let cv = format!("__cbv_{}", *uid);
                let ce = format!("__cbe_{}", *uid);
                *uid += 1;
                if cl.params.is_empty() {
                    out.extend(
                        lex_pre_tokens(&format!(
                            "{}match {} {{ Some({}) => {}, None => {{",
                            assign_prefix, cur_var, cv, cv
                        ))
                        .unwrap(),
                    );
                    emit_closure_eval_block(&cl.body, &mut out);
                    out.extend(lex_pre_tokens(&format!("}} }}{}", assign_suffix)).unwrap());
                } else {
                    out.extend(
                        lex_pre_tokens(&format!(
                            "{}match {} {{ Ok({}) => {}, Err({}) => {{",
                            assign_prefix, cur_var, cv, cv, ce
                        ))
                        .unwrap(),
                    );
                    emit_iter_pat_bind(&cl.params[0], &ce, None, false, &mut out);
                    emit_closure_eval_block(&cl.body, &mut out);
                    out.extend(lex_pre_tokens(&format!("}} }}{}", assign_suffix)).unwrap());
                }
                final_ty = match &cur_kind {
                    CombEnumKind::Opt(t) | CombEnumKind::Res(t, _) => Some(t.clone()),
                };
            }
            CombStep::MapOr(def_expr, cl) => {
                let cv = format!("__cbv_{}", *uid);
                *uid += 1;
                match &cur_kind {
                    CombEnumKind::Opt(_) => {
                        out.extend(
                            lex_pre_tokens(&format!("{}match {} {{ Some({}) => {{", assign_prefix, cur_var, cv))
                                .unwrap(),
                        );
                        emit_iter_pat_bind(&cl.params[0], &cv, None, false, &mut out);
                        emit_closure_eval_block(&cl.body, &mut out);
                        out.extend(lex_pre_tokens("}, None => (").unwrap());
                        out.extend(def_expr.iter().cloned());
                        out.extend(lex_pre_tokens(&format!(") }}{}", assign_suffix)).unwrap());
                    }
                    CombEnumKind::Res(_, _) => {
                        out.extend(
                            lex_pre_tokens(&format!("{}match {} {{ Ok({}) => {{", assign_prefix, cur_var, cv)).unwrap(),
                        );
                        emit_iter_pat_bind(&cl.params[0], &cv, None, false, &mut out);
                        emit_closure_eval_block(&cl.body, &mut out);
                        out.extend(lex_pre_tokens("}, Err(_) => (").unwrap());
                        out.extend(def_expr.iter().cloned());
                        out.extend(lex_pre_tokens(&format!(") }}{}", assign_suffix)).unwrap());
                    }
                }
                final_ty = infer_expr_ty(def_expr, vars, fn_sigs);
            }
            CombStep::MapOrElse(cl_def, cl_f) => {
                let cv = format!("__cbv_{}", *uid);
                let ce = format!("__cbe_{}", *uid);
                *uid += 1;
                if cl_def.params.is_empty() {
                    out.extend(
                        lex_pre_tokens(&format!("{}match {} {{ Some({}) => {{", assign_prefix, cur_var, cv)).unwrap(),
                    );
                    emit_iter_pat_bind(&cl_f.params[0], &cv, None, false, &mut out);
                    emit_closure_eval_block(&cl_f.body, &mut out);
                    out.extend(lex_pre_tokens("}, None => {").unwrap());
                    emit_closure_eval_block(&cl_def.body, &mut out);
                    out.extend(lex_pre_tokens(&format!("}} }}{}", assign_suffix)).unwrap());
                } else {
                    out.extend(
                        lex_pre_tokens(&format!("{}match {} {{ Ok({}) => {{", assign_prefix, cur_var, cv)).unwrap(),
                    );
                    emit_iter_pat_bind(&cl_f.params[0], &cv, None, false, &mut out);
                    emit_closure_eval_block(&cl_f.body, &mut out);
                    out.extend(lex_pre_tokens(&format!("}}, Err({}) => {{", ce)).unwrap());
                    emit_iter_pat_bind(&cl_def.params[0], &ce, None, false, &mut out);
                    emit_closure_eval_block(&cl_def.body, &mut out);
                    out.extend(lex_pre_tokens(&format!("}} }}{}", assign_suffix)).unwrap());
                }
                final_ty = step_hint.map(|h| h.to_vec()).or_else(|| infer_expr_ty(&cl_def.body, vars, fn_sigs));
            }
            CombStep::OrElse(cl) => {
                let ce = format!("__cbe_{}", *uid);
                *uid += 1;
                if cl.params.is_empty() {
                    out.extend(
                        lex_pre_tokens(&format!("{}if {}.is_some() {{ {} }} else {{", assign_prefix, cur_var, cur_var))
                            .unwrap(),
                    );
                    emit_closure_eval_block(&cl.body, &mut out);
                    out.extend(lex_pre_tokens(&format!("}}{}", assign_suffix)).unwrap());
                } else {
                    out.extend(
                        lex_pre_tokens(&format!(
                            "{}if {}.is_ok() {{ {} }} else {{ let {} = {}.unwrap_err();",
                            assign_prefix, cur_var, cur_var, ce, cur_var
                        ))
                        .unwrap(),
                    );
                    emit_iter_pat_bind(&cl.params[0], &ce, None, false, &mut out);
                    emit_closure_eval_block(&cl.body, &mut out);
                    out.extend(lex_pre_tokens(&format!("}}{}", assign_suffix)).unwrap());
                }
                if is_last {
                    final_ty = match &cur_kind {
                        CombEnumKind::Opt(t) => {
                            let mut ft = vec![PreTok::ident("Option"), PreTok::punct("<")];
                            ft.extend(t.iter().cloned());
                            ft.push(PreTok::punct(">"));
                            Some(ft)
                        }
                        CombEnumKind::Res(t, e) => {
                            let mut ft = vec![PreTok::ident("Result"), PreTok::punct("<")];
                            ft.extend(t.iter().cloned());
                            ft.push(PreTok::punct(","));
                            ft.extend(e.iter().cloned());
                            ft.push(PreTok::punct(">"));
                            Some(ft)
                        }
                    };
                }
            }
            CombStep::OkOr(err_expr) => {
                let in_t = match cur_kind.clone() {
                    CombEnumKind::Opt(t) | CombEnumKind::Res(t, _) => t,
                };
                let e_ty = step_hint
                    .and_then(|h| {
                        extract_generic_args(h, "Result").and_then(|mut a| (a.len() == 2).then(|| a.remove(1)))
                    })
                    .or_else(|| infer_expr_ty(err_expr, vars, fn_sigs))
                    .unwrap_or_else(|| vec![PreTok::ident("i64")]);
                let cv = format!("__cbv_{}", *uid);
                *uid += 1;
                out.extend(
                    lex_pre_tokens(&format!("{}match {} {{ Some({}) => Result::<", assign_prefix, cur_var, cv))
                        .unwrap(),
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
                cur_kind = CombEnumKind::Res(in_t.clone(), e_ty.clone());
                if is_last {
                    let mut ft = vec![PreTok::ident("Result"), PreTok::punct("<")];
                    ft.extend(in_t);
                    ft.push(PreTok::punct(","));
                    ft.extend(e_ty);
                    ft.push(PreTok::punct(">"));
                    final_ty = Some(ft);
                }
            }
            CombStep::OkOrElse(cl) => {
                let in_t = match cur_kind.clone() {
                    CombEnumKind::Opt(t) | CombEnumKind::Res(t, _) => t,
                };
                let e_ty = step_hint
                    .and_then(|h| {
                        extract_generic_args(h, "Result").and_then(|mut a| (a.len() == 2).then(|| a.remove(1)))
                    })
                    .or_else(|| infer_expr_ty(&cl.body, vars, fn_sigs))
                    .unwrap_or_else(|| vec![PreTok::ident("i64")]);
                let cv = format!("__cbv_{}", *uid);
                *uid += 1;
                out.extend(
                    lex_pre_tokens(&format!("{}match {} {{ Some({}) => Result::<", assign_prefix, cur_var, cv))
                        .unwrap(),
                );
                out.extend(in_t.iter().cloned());
                out.push(PreTok::punct(","));
                out.extend(e_ty.iter().cloned());
                out.extend(lex_pre_tokens(&format!(">::Ok({}), None => Result::<", cv)).unwrap());
                out.extend(in_t.iter().cloned());
                out.push(PreTok::punct(","));
                out.extend(e_ty.iter().cloned());
                out.extend(lex_pre_tokens(">::Err({").unwrap());
                emit_closure_eval_block(&cl.body, &mut out);
                out.extend(lex_pre_tokens(&format!("}}) }}{}", assign_suffix)).unwrap());
                cur_kind = CombEnumKind::Res(in_t.clone(), e_ty.clone());
                if is_last {
                    let mut ft = vec![PreTok::ident("Result"), PreTok::punct("<")];
                    ft.extend(in_t);
                    ft.push(PreTok::punct(","));
                    ft.extend(e_ty);
                    ft.push(PreTok::punct(">"));
                    final_ty = Some(ft);
                }
            }
            CombStep::Zip(_)
            | CombStep::Flatten
            | CombStep::Transpose
            | CombStep::Clone
            | CombStep::UnwrapOrDefault
            | CombStep::IsSomeAnd(_)
            | CombStep::IsOkAnd(_)
            | CombStep::IsErrAnd(_) => {
                super::vec_ext::lower_extra_comb_step(
                    step,
                    &cur_var,
                    &mut cur_kind,
                    &assign_prefix,
                    assign_suffix,
                    step_hint,
                    is_last,
                    vars,
                    fn_sigs,
                    uid,
                    &mut out,
                    &mut final_ty,
                );
            }
        }
        cur_var = next_var;
    }

    out.push(PreTok::synth(PreTokKind::RBrace, "}"));
    // Recursively desugar any nested combinators inside closure bodies
    let mut inner_vars = vars.clone();
    let rec = desugar_comb_block(&out[1..out.len() - 1], &mut inner_vars, fn_sigs, uid);
    let mut final_out = Vec::with_capacity(rec.len() + 2);
    final_out.push(PreTok::synth(PreTokKind::LBrace, "{"));
    final_out.extend(rec);
    final_out.push(PreTok::synth(PreTokKind::RBrace, "}"));
    (final_out, final_ty)
}
