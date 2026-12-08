//! Sugar lowering for slice operations (`starts_with`, `ends_with`, `strip_prefix`, `strip_suffix`,
//! `join`, `concat`, `copy_from_slice`, `clone_from_slice`, `partition_point`, `split_first`,
//! `split_last`) and `String`/`str` operations (`replace_range`, `replacen`, `find(|c| ...)`,
//! `rfind(|c| ...)`).

use std::collections::HashMap;

use super::cmp_opt::{bind_sort_param_ty, infer_seq_elem_ty};
use super::expr_ty::infer_expr_ty;
use super::sugar::{ParsedSugar, emit_wrapped_expr, lower_sub_expr};
use super::types::{FnSigInfo, extract_bracket_elem_ty, extract_generic_args, strip_ref_ty};
use crate::modules::iter::{
    emit_closure_eval_block, emit_iter_pat_bind, is_simple_lvalue_toks, parse_iter_closure, pat_as_str_toks,
};
use crate::modules::pretok::{Delim, PreTok, PreTokKind, lex_pre_tokens, skip_balanced_group, split_iter_call_args};

/// If `ty` is a slice/array/`Vec` (optionally behind `&`/`&mut`), return its element type tokens.
/// Returns `None` for `&str`, `String`, and all non-sequence types so string methods stay untouched.
pub(super) fn extract_slice_like_elem_ty(ty: &[PreTok]) -> Option<Vec<PreTok>> {
    let (_, _, inner) = strip_ref_ty(ty);
    if let Some(el) = extract_bracket_elem_ty(inner) {
        return Some(el.to_vec());
    }
    if let Some(va) = extract_generic_args(inner, "Vec")
        && va.len() == 1
    {
        return Some(va[0].clone());
    }
    None
}

pub(super) fn emit_typed_slice_bind(expr: &[PreTok], elem_ty: &[PreTok], var: &str, tmp: &str, out: &mut Vec<PreTok>) {
    let is_ref_bracket = expr.len() >= 3
        && expr[0].is_punct("&")
        && expr[1].kind == PreTokKind::LBracket
        && skip_balanced_group(expr, 1) == expr.len();
    let is_bare_bracket =
        !expr.is_empty() && expr[0].kind == PreTokKind::LBracket && skip_balanced_group(expr, 0) == expr.len();
    if is_ref_bracket {
        out.extend(lex_pre_tokens(&format!("let {}: &[", var)).unwrap());
        out.extend_from_slice(elem_ty);
        out.extend(lex_pre_tokens("] = ").unwrap());
        out.extend_from_slice(expr);
        out.push(PreTok::punct(";"));
    } else if is_bare_bracket {
        out.extend(lex_pre_tokens(&format!("let {} = ", tmp)).unwrap());
        out.extend_from_slice(expr);
        out.extend(lex_pre_tokens(&format!("; let {}: &[", var)).unwrap());
        out.extend_from_slice(elem_ty);
        out.extend(lex_pre_tokens(&format!("] = {}.as_slice();", tmp)).unwrap());
    } else if is_simple_lvalue_toks(expr) {
        out.extend(lex_pre_tokens(&format!("let {}: &[", var)).unwrap());
        out.extend_from_slice(elem_ty);
        out.extend(lex_pre_tokens("] = ").unwrap());
        out.extend_from_slice(expr);
        out.extend(lex_pre_tokens(".as_slice();").unwrap());
    } else {
        out.extend(lex_pre_tokens(&format!("let {}: &[", var)).unwrap());
        out.extend_from_slice(elem_ty);
        out.extend(lex_pre_tokens("] = (").unwrap());
        out.extend_from_slice(expr);
        out.extend(lex_pre_tokens(").as_slice();").unwrap());
    }
}

fn try_lower_slice_prefix_suffix(
    tokens: &[PreTok],
    recv: &[PreTok],
    cur: usize,
    mname: &str,
    vars: &HashMap<String, Vec<PreTok>>,
    fn_sigs: &HashMap<String, FnSigInfo>,
    uid: &mut usize,
) -> Option<ParsedSugar> {
    let after_call = skip_balanced_group(tokens, cur + 2);
    let args = split_iter_call_args(&tokens[cur + 3..after_call - 1]);
    if args.len() != 1 {
        return None;
    }
    let recv_ty = infer_expr_ty(recv, vars, fn_sigs)?;
    let Some(elem_ty) = extract_slice_like_elem_ty(&recv_ty) else {
        if matches!(mname, "strip_prefix" | "strip_suffix") {
            return try_lower_str_strip_char(
                recv,
                after_call,
                mname == "strip_suffix",
                &recv_ty,
                &args[0],
                vars,
                fn_sigs,
                uid,
            );
        }
        return None;
    };
    let recv_l = lower_sub_expr(recv, vars, fn_sigs, uid);
    let needle_l = lower_sub_expr(&args[0], vars, fn_sigs, uid);

    let id = *uid;
    *uid += 1;
    let (sa, sa_t, sb, sb_t, al, bl, ok, iv, off) = (
        format!("__sl_a_{}", id),
        format!("__sl_at_{}", id),
        format!("__sl_b_{}", id),
        format!("__sl_bt_{}", id),
        format!("__sl_al_{}", id),
        format!("__sl_bl_{}", id),
        format!("__sl_ok_{}", id),
        format!("__sl_i_{}", id),
        format!("__sl_off_{}", id),
    );
    let is_end = matches!(mname, "ends_with" | "strip_suffix");
    let is_strip = matches!(mname, "strip_prefix" | "strip_suffix");

    let mut out = vec![PreTok::synth(PreTokKind::LBrace, "{")];
    emit_typed_slice_bind(&recv_l, &elem_ty, &sa, &sa_t, &mut out);
    emit_typed_slice_bind(&needle_l, &elem_ty, &sb, &sb_t, &mut out);
    out.extend(
        lex_pre_tokens(&format!("let {}: usize = {}.len(); let {}: usize = {}.len();", al, sa, bl, sb)).unwrap(),
    );

    if is_strip {
        let mut opt_ty = lex_pre_tokens("Option<&[").unwrap();
        opt_ty.extend(elem_ty.iter().cloned());
        opt_ty.extend(lex_pre_tokens("]>").unwrap());
        let mut opt_ctor = lex_pre_tokens("Option::<&[").unwrap();
        opt_ctor.extend(elem_ty.iter().cloned());
        opt_ctor.extend(lex_pre_tokens("]>").unwrap());

        out.extend(lex_pre_tokens(&format!("if {} > {} {{ ", bl, al)).unwrap());
        out.extend(opt_ctor.iter().cloned());
        out.extend(lex_pre_tokens("::None } else { ").unwrap());
        if is_end {
            out.extend(lex_pre_tokens(&format!("let {}: usize = {} - {}; ", off, al, bl)).unwrap());
        }
        out.extend(
            lex_pre_tokens(&format!(
                "let mut {}: bool = true; let mut {}: usize = 0usize; while {} < {} {{ if {}[{}] != {}[{}] {{ {} = false; break; }} {} += 1usize; }} if {} {{ ",
                ok,
                iv,
                iv,
                bl,
                sa,
                if is_end { format!("{} + {}", off, iv) } else { iv.clone() },
                sb,
                iv,
                ok,
                iv,
                ok
            ))
            .unwrap(),
        );
        out.extend(opt_ctor.iter().cloned());
        if is_end {
            out.extend(lex_pre_tokens(&format!("::Some(&{}[0usize..{}]) }} else {{ ", sa, off)).unwrap());
        } else {
            out.extend(lex_pre_tokens(&format!("::Some(&{}[{}..{}]) }} else {{ ", sa, bl, al)).unwrap());
        }
        out.extend(opt_ctor);
        out.extend(lex_pre_tokens("::None } } }").unwrap());
        Some(ParsedSugar { end: after_call, lowered: out, out_ty: Some(opt_ty), needs_mut_bind: false })
    } else {
        out.extend(lex_pre_tokens(&format!("if {} > {} {{ false }} else {{ ", bl, al)).unwrap());
        if is_end {
            out.extend(lex_pre_tokens(&format!("let {}: usize = {} - {}; ", off, al, bl)).unwrap());
        }
        out.extend(
            lex_pre_tokens(&format!(
                "let mut {}: bool = true; let mut {}: usize = 0usize; while {} < {} {{ if {}[{}] != {}[{}] {{ {} = false; break; }} {} += 1usize; }} {} }} }}",
                ok,
                iv,
                iv,
                bl,
                sa,
                if is_end { format!("{} + {}", off, iv) } else { iv.clone() },
                sb,
                iv,
                ok,
                iv,
                ok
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
}

fn try_lower_replace_range(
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
    let range_l = lower_sub_expr(&args[0], vars, fn_sigs, uid);
    let rep_l = lower_sub_expr(&args[1], vars, fn_sigs, uid);
    let mut s = range_l.as_slice();
    while s.len() >= 2 && s[0].kind == PreTokKind::LParen && skip_balanced_group(s, 0) == s.len() {
        s = &s[1..s.len() - 1];
    }
    let mut d = 0usize;
    let mut split_at: Option<(usize, bool)> = None;
    for (idx, t) in s.iter().enumerate() {
        if Delim::from_open(t.kind).is_some() {
            d += 1;
        } else if matches!(t.kind, PreTokKind::RParen | PreTokKind::RBracket | PreTokKind::RBrace) {
            d = d.saturating_sub(1);
        } else if d == 0 && (t.is_punct("..") || t.is_punct("..=")) {
            split_at = Some((idx, t.is_punct("..=")));
            break;
        }
    }
    let (pos, incl) = split_at?;
    let lhs = &s[..pos];
    let rhs = &s[pos + 1..];

    let mut out = recv.to_vec();
    if rhs.is_empty() {
        if incl {
            return None;
        }
        out.extend(lex_pre_tokens(".__eris_replace_from(").unwrap());
        if lhs.is_empty() {
            out.extend(lex_pre_tokens("0usize").unwrap());
        } else {
            out.push(PreTok::synth(PreTokKind::LParen, "("));
            out.extend_from_slice(lhs);
            out.extend(lex_pre_tokens(") as usize").unwrap());
        }
        out.extend(lex_pre_tokens(", (").unwrap());
        out.extend(rep_l);
        out.extend(lex_pre_tokens(").as_str())").unwrap());
    } else {
        out.extend(lex_pre_tokens(".__eris_replace_range(").unwrap());
        if lhs.is_empty() {
            out.extend(lex_pre_tokens("0usize, ").unwrap());
        } else {
            out.push(PreTok::synth(PreTokKind::LParen, "("));
            out.extend_from_slice(lhs);
            out.extend(lex_pre_tokens(") as usize, ").unwrap());
        }
        if incl {
            out.extend(lex_pre_tokens("((").unwrap());
            out.extend_from_slice(rhs);
            out.extend(lex_pre_tokens(") as usize) + 1usize").unwrap());
        } else {
            out.push(PreTok::synth(PreTokKind::LParen, "("));
            out.extend_from_slice(rhs);
            out.extend(lex_pre_tokens(") as usize").unwrap());
        }
        out.extend(lex_pre_tokens(", (").unwrap());
        out.extend(rep_l);
        out.extend(lex_pre_tokens(").as_str())").unwrap());
    }
    Some(ParsedSugar { end: after_call, lowered: out, out_ty: None, needs_mut_bind: false })
}

fn is_slice_range_index_expr(expr: &[PreTok]) -> bool {
    let n = expr.len();
    if n < 4 || expr[0].is_punct("&") || expr[n - 1].kind != PreTokKind::RBracket {
        return false;
    }
    let mut depth = 0usize;
    let mut lb = None;
    for idx in (0..n).rev() {
        if matches!(expr[idx].kind, PreTokKind::RParen | PreTokKind::RBracket | PreTokKind::RBrace) {
            depth += 1;
        } else if Delim::from_open(expr[idx].kind).is_some() {
            depth = depth.saturating_sub(1);
            if depth == 0 {
                lb = Some(idx);
                break;
            }
        }
    }
    let Some(lb_i) = lb else {
        return false;
    };
    if lb_i == 0 || expr[lb_i].kind != PreTokKind::LBracket {
        return false;
    }
    let mut d = 0usize;
    for t in &expr[lb_i + 1..n - 1] {
        if Delim::from_open(t.kind).is_some() {
            d += 1;
        } else if matches!(t.kind, PreTokKind::RParen | PreTokKind::RBracket | PreTokKind::RBrace) {
            d = d.saturating_sub(1);
        } else if d == 0 && (t.is_punct("..") || t.is_punct("..=")) {
            return true;
        }
    }
    false
}

pub(super) fn emit_typed_mut_slice_bind(expr: &[PreTok], elem_ty: &[PreTok], var: &str, out: &mut Vec<PreTok>) {
    out.extend(lex_pre_tokens(&format!("let {}: &mut [", var)).unwrap());
    out.extend_from_slice(elem_ty);
    if is_slice_range_index_expr(expr) {
        out.extend(lex_pre_tokens("] = &mut ").unwrap());
        out.extend_from_slice(expr);
        out.push(PreTok::punct(";"));
    } else if is_simple_lvalue_toks(expr) {
        out.extend(lex_pre_tokens("] = ").unwrap());
        out.extend_from_slice(expr);
        out.extend(lex_pre_tokens(".as_mut_slice();").unwrap());
    } else {
        out.extend(lex_pre_tokens("] = (").unwrap());
        out.extend_from_slice(expr);
        out.extend(lex_pre_tokens(").as_mut_slice();").unwrap());
    }
}

fn emit_str_ref_bind(expr: &[PreTok], var: &str, out: &mut Vec<PreTok>) {
    out.extend(lex_pre_tokens(&format!("let {}: &str = ", var)).unwrap());
    if expr.len() == 1 && expr[0].kind == PreTokKind::String {
        out.push(expr[0].clone());
        out.push(PreTok::punct(";"));
    } else if is_simple_lvalue_toks(expr) {
        out.extend_from_slice(expr);
        out.extend(lex_pre_tokens(".as_str();").unwrap());
    } else {
        emit_wrapped_expr(expr, out);
        out.extend(lex_pre_tokens(".as_str();").unwrap());
    }
}

fn try_lower_slice_join_concat(
    tokens: &[PreTok],
    recv: &[PreTok],
    cur: usize,
    is_join: bool,
    vars: &HashMap<String, Vec<PreTok>>,
    fn_sigs: &HashMap<String, FnSigInfo>,
    uid: &mut usize,
) -> Option<ParsedSugar> {
    let after_call = skip_balanced_group(tokens, cur + 2);
    let inner = &tokens[cur + 3..after_call - 1];
    let args = if inner.is_empty() { Vec::new() } else { split_iter_call_args(inner) };
    if (is_join && args.len() != 1) || (!is_join && !args.is_empty()) {
        return None;
    }
    let recv_ty = infer_expr_ty(recv, vars, fn_sigs)?;
    let elem_ty = extract_slice_like_elem_ty(&recv_ty)?;
    let (_, _, e_inner) = strip_ref_ty(&elem_ty);
    let is_string_elem = e_inner.len() == 1 && e_inner[0].is_ident("String");
    let is_str_elem = e_inner.len() == 1 && e_inner[0].is_ident("str");
    if !is_string_elem && !is_str_elem {
        return None;
    }
    let recv_l = lower_sub_expr(recv, vars, fn_sigs, uid);
    let sep_l = is_join.then(|| lower_sub_expr(&args[0], vars, fn_sigs, uid));

    let id = *uid;
    *uid += 1;
    let (sl_v, sl_t, sp_v, out_v, n_v, i_v) = (
        format!("__sj_s_{}", id),
        format!("__sj_t_{}", id),
        format!("__sj_p_{}", id),
        format!("__sj_o_{}", id),
        format!("__sj_n_{}", id),
        format!("__sj_i_{}", id),
    );
    let mut out = vec![PreTok::synth(PreTokKind::LBrace, "{")];
    emit_typed_slice_bind(&recv_l, &elem_ty, &sl_v, &sl_t, &mut out);
    if let Some(ref sep) = sep_l {
        emit_str_ref_bind(sep, &sp_v, &mut out);
    }
    let sep_push =
        if is_join { format!("if {} > 0usize {{ {}.push_str({}); }} ", i_v, out_v, sp_v) } else { String::new() };
    let item_expr = if is_string_elem { format!("{}[{}].as_str()", sl_v, i_v) } else { format!("{}[{}]", sl_v, i_v) };
    out.extend(
        lex_pre_tokens(&format!(
            "let mut {} = String::new(); let {}: usize = {}.len(); let mut {}: usize = 0usize; \
             while {} < {} {{ {}{}.push_str({}); {} += 1usize; }} {} }}",
            out_v, n_v, sl_v, i_v, i_v, n_v, sep_push, out_v, item_expr, i_v, out_v
        ))
        .unwrap(),
    );
    Some(ParsedSugar {
        end: after_call,
        lowered: out,
        out_ty: Some(vec![PreTok::ident("String")]),
        needs_mut_bind: false,
    })
}

fn try_lower_slice_copy_from(
    tokens: &[PreTok],
    recv: &[PreTok],
    cur: usize,
    is_clone: bool,
    vars: &HashMap<String, Vec<PreTok>>,
    fn_sigs: &HashMap<String, FnSigInfo>,
    uid: &mut usize,
) -> Option<ParsedSugar> {
    let after_call = skip_balanced_group(tokens, cur + 2);
    let args = split_iter_call_args(&tokens[cur + 3..after_call - 1]);
    if args.len() != 1 {
        return None;
    }
    let recv_ty = infer_expr_ty(recv, vars, fn_sigs)?;
    let elem_ty = extract_slice_like_elem_ty(&recv_ty)?;
    let recv_l = lower_sub_expr(recv, vars, fn_sigs, uid);
    let src_l = lower_sub_expr(&args[0], vars, fn_sigs, uid);

    let id = *uid;
    *uid += 1;
    let (sd, ss, ss_t, lv, iv) = (
        format!("__sc_d_{}", id),
        format!("__sc_s_{}", id),
        format!("__sc_t_{}", id),
        format!("__sc_n_{}", id),
        format!("__sc_i_{}", id),
    );
    let is_copy_prim = elem_ty.len() == 1
        && matches!(
            elem_ty[0].text.as_str(),
            "i64" | "i32" | "isize" | "u64" | "u32" | "usize" | "u8" | "f64" | "f32" | "bool" | "char" | "Ordering"
        );
    let is_shared_ref = elem_ty.len() >= 2 && elem_ty[0].is_punct("&") && !elem_ty[1].is_ident("mut");
    let use_clone = is_clone && !is_copy_prim && !is_shared_ref;
    let mut out = vec![PreTok::synth(PreTokKind::LBrace, "{")];
    emit_typed_mut_slice_bind(&recv_l, &elem_ty, &sd, &mut out);
    emit_typed_slice_bind(&src_l, &elem_ty, &ss, &ss_t, &mut out);
    let rhs = if use_clone { format!("{}[{}].clone()", ss, iv) } else { format!("{}[{}]", ss, iv) };
    out.extend(
        lex_pre_tokens(&format!(
            "let {}: usize = {}.len(); if {} != {}.len() {{ __eris_trap(1); }} \
             let mut {}: usize = 0usize; while {} < {} {{ {}[{}] = {}; {} += 1usize; }} }}",
            lv, sd, lv, ss, iv, iv, lv, sd, iv, rhs, iv
        ))
        .unwrap(),
    );
    Some(ParsedSugar { end: after_call, lowered: out, out_ty: None, needs_mut_bind: false })
}

fn try_lower_slice_partition_point(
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
    let recv_l = lower_sub_expr(recv, vars, fn_sigs, uid);
    let body_l = lower_sub_expr(&cl.body, &cl_vars, fn_sigs, uid);

    let id = *uid;
    *uid += 1;
    let (sv, st, lo, hi, mid, el, ok) = (
        format!("__pp_s_{}", id),
        format!("__pp_t_{}", id),
        format!("__pp_lo_{}", id),
        format!("__pp_hi_{}", id),
        format!("__pp_m_{}", id),
        format!("__pp_e_{}", id),
        format!("__pp_ok_{}", id),
    );
    let mut out = vec![PreTok::synth(PreTokKind::LBrace, "{")];
    emit_typed_slice_bind(&recv_l, &elem_ty, &sv, &st, &mut out);
    out.extend(
        lex_pre_tokens(&format!(
            "let mut {}: usize = 0usize; let mut {}: usize = {}.len(); \
             while {} < {} {{ let {}: usize = {} + ({} - {}) / 2usize; let {}: bool = {{ let {} = &{}[{}];",
            lo, hi, sv, lo, hi, mid, lo, hi, lo, ok, el, sv, mid
        ))
        .unwrap(),
    );
    emit_iter_pat_bind(&cl.params[0], &el, None, false, &mut out);
    emit_closure_eval_block(&body_l, &mut out);
    out.extend(
        lex_pre_tokens(&format!(
            "}}; if {} {{ {} = {} + 1usize; }} else {{ {} = {}; }} }} {} }}",
            ok, lo, mid, hi, mid, lo
        ))
        .unwrap(),
    );
    Some(ParsedSugar {
        end: after_call,
        lowered: out,
        out_ty: Some(vec![PreTok::ident("usize")]),
        needs_mut_bind: false,
    })
}

fn try_lower_str_strip_char(
    recv: &[PreTok],
    after_call: usize,
    is_suffix: bool,
    recv_ty: &[PreTok],
    pat: &[PreTok],
    vars: &HashMap<String, Vec<PreTok>>,
    fn_sigs: &HashMap<String, FnSigInfo>,
    uid: &mut usize,
) -> Option<ParsedSugar> {
    let (_, _, r_in) = strip_ref_ty(recv_ty);
    if !(r_in.len() == 1 && (r_in[0].is_ident("str") || r_in[0].is_ident("String"))) {
        return None;
    }
    let is_char_pat = (pat.len() == 1 && pat[0].kind == PreTokKind::Char && !pat[0].text.starts_with("b'"))
        || infer_expr_ty(pat, vars, fn_sigs).is_some_and(|t| {
            let (_, _, inner) = strip_ref_ty(&t);
            inner.len() == 1 && inner[0].is_ident("char")
        });
    if !is_char_pat {
        return None;
    }
    let recv_l = lower_sub_expr(recv, vars, fn_sigs, uid);
    let pat_l = lower_sub_expr(pat, vars, fn_sigs, uid);
    let id = *uid;
    *uid += 1;
    let (sv, cv, rv, xv) =
        (format!("__sc_s_{}", id), format!("__sc_c_{}", id), format!("__sc_r_{}", id), format!("__sc_x_{}", id));
    let mut out = vec![PreTok::synth(PreTokKind::LBrace, "{")];
    emit_str_ref_bind(&recv_l, &sv, &mut out);
    out.extend(lex_pre_tokens(&format!("let {}: char = (", cv)).unwrap());
    out.extend(pat_l);
    let (iter_call, slice_expr) = if is_suffix {
        (format!("{}.chars().rev()", sv), format!("&{}[0usize..{}.len() - {}.len_utf8()]", sv, sv, xv))
    } else {
        (format!("{}.chars()", sv), format!("&{}[{}.len_utf8()..{}.len()]", sv, xv, sv))
    };
    out.extend(
        lex_pre_tokens(&format!(
            "); let mut {}: Option<&str> = Option::<&str>::None; \
             for {} in {} {{ if {} == {} {{ {} = Option::<&str>::Some({}); }} break; }} {} }}",
            rv, xv, iter_call, xv, cv, rv, slice_expr, rv
        ))
        .unwrap(),
    );
    Some(ParsedSugar {
        end: after_call,
        lowered: out,
        out_ty: lex_pre_tokens("Option<&str>").ok(),
        needs_mut_bind: false,
    })
}

fn try_lower_str_is_char_boundary(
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
    let recv_l = lower_sub_expr(recv, vars, fn_sigs, uid);
    let idx_l = lower_sub_expr(&args[0], vars, fn_sigs, uid);
    let id = *uid;
    *uid += 1;
    let (sv, iv, nv) = (format!("__cb_s_{}", id), format!("__cb_i_{}", id), format!("__cb_n_{}", id));
    let mut out = vec![PreTok::synth(PreTokKind::LBrace, "{")];
    emit_str_ref_bind(&recv_l, &sv, &mut out);
    out.extend(lex_pre_tokens(&format!("let {}: usize = (", iv)).unwrap());
    out.extend(idx_l);
    out.extend(
        lex_pre_tokens(&format!(
            ") as usize; let {}: usize = {}.len(); \
             {} == 0usize || {} == {} || ({} < {} && (({}.as_bytes()[{}] & 192u8) != 128u8)) }}",
            nv, sv, iv, iv, nv, iv, nv, sv, iv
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

fn try_lower_slice_first_last(
    tokens: &[PreTok],
    recv: &[PreTok],
    cur: usize,
    is_last: bool,
    is_mut: bool,
    vars: &HashMap<String, Vec<PreTok>>,
    fn_sigs: &HashMap<String, FnSigInfo>,
    uid: &mut usize,
) -> Option<ParsedSugar> {
    let after_call = skip_balanced_group(tokens, cur + 2);
    if cur + 3 != after_call - 1 {
        return None;
    }
    let recv_ty = infer_expr_ty(recv, vars, fn_sigs)?;
    let elem_ty = extract_slice_like_elem_ty(&recv_ty)?;
    let recv_l = lower_sub_expr(recv, vars, fn_sigs, uid);

    let id = *uid;
    *uid += 1;
    let (sv, st, nv) = (format!("__fl_s_{}", id), format!("__fl_t_{}", id), format!("__fl_n_{}", id));
    let ref_pfx = if is_mut { "&mut " } else { "&" };

    let mut opt_ty = lex_pre_tokens(&format!("Option<{}", ref_pfx)).unwrap();
    opt_ty.extend(elem_ty.iter().cloned());
    opt_ty.push(PreTok::punct(">"));

    let mut opt_ctor = lex_pre_tokens(&format!("Option::<{}", ref_pfx)).unwrap();
    opt_ctor.extend(elem_ty.iter().cloned());
    opt_ctor.push(PreTok::punct(">"));

    let mut out = vec![PreTok::synth(PreTokKind::LBrace, "{")];
    if is_mut {
        emit_typed_mut_slice_bind(&recv_l, &elem_ty, &sv, &mut out);
    } else {
        emit_typed_slice_bind(&recv_l, &elem_ty, &sv, &st, &mut out);
    }
    out.extend(lex_pre_tokens(&format!("let {}: usize = {}.len(); if {} == 0usize {{ ", nv, sv, nv)).unwrap());
    out.extend(opt_ctor.iter().cloned());
    out.extend(lex_pre_tokens("::None } else { ").unwrap());
    out.extend(opt_ctor);
    let idx_s = if is_last { format!("{} - 1usize", nv) } else { "0usize".to_string() };
    out.extend(lex_pre_tokens(&format!("::Some({}{}[{}]) }} }}", ref_pfx, sv, idx_s)).unwrap());
    Some(ParsedSugar { end: after_call, lowered: out, out_ty: Some(opt_ty), needs_mut_bind: false })
}

fn try_lower_slice_split_first_last(
    tokens: &[PreTok],
    recv: &[PreTok],
    cur: usize,
    is_last: bool,
    is_mut: bool,
    vars: &HashMap<String, Vec<PreTok>>,
    fn_sigs: &HashMap<String, FnSigInfo>,
    uid: &mut usize,
) -> Option<ParsedSugar> {
    let after_call = skip_balanced_group(tokens, cur + 2);
    if cur + 3 != after_call - 1 {
        return None;
    }
    let recv_ty = infer_expr_ty(recv, vars, fn_sigs)?;
    let elem_ty = extract_slice_like_elem_ty(&recv_ty)?;
    let recv_l = lower_sub_expr(recv, vars, fn_sigs, uid);

    let id = *uid;
    *uid += 1;
    let (sv, st, nv, av, bv) = (
        format!("__sf_s_{}", id),
        format!("__sf_t_{}", id),
        format!("__sf_n_{}", id),
        format!("__sf_a_{}", id),
        format!("__sf_b_{}", id),
    );
    let ref_pfx = if is_mut { "&mut " } else { "&" };

    let mut opt_ty = lex_pre_tokens(&format!("Option<({}", ref_pfx)).unwrap();
    opt_ty.extend(elem_ty.iter().cloned());
    opt_ty.extend(lex_pre_tokens(&format!(", {}[", ref_pfx)).unwrap());
    opt_ty.extend(elem_ty.iter().cloned());
    opt_ty.extend(lex_pre_tokens("])>").unwrap());

    let mut opt_ctor = lex_pre_tokens(&format!("Option::<({}", ref_pfx)).unwrap();
    opt_ctor.extend(elem_ty.iter().cloned());
    opt_ctor.extend(lex_pre_tokens(&format!(", {}[", ref_pfx)).unwrap());
    opt_ctor.extend(elem_ty.iter().cloned());
    opt_ctor.extend(lex_pre_tokens("])>").unwrap());

    let mut out = vec![PreTok::synth(PreTokKind::LBrace, "{")];
    if is_mut {
        emit_typed_mut_slice_bind(&recv_l, &elem_ty, &sv, &mut out);
    } else {
        emit_typed_slice_bind(&recv_l, &elem_ty, &sv, &st, &mut out);
    }
    out.extend(lex_pre_tokens(&format!("let {}: usize = {}.len(); if {} == 0usize {{ ", nv, sv, nv)).unwrap());
    out.extend(opt_ctor.iter().cloned());
    out.extend(lex_pre_tokens("::None } else { ").unwrap());
    if is_mut {
        let mid_s = if is_last { format!("{} - 1usize", nv) } else { "1usize".to_string() };
        out.extend(lex_pre_tokens(&format!("let ({}, {}) = {}.split_at_mut({}); ", av, bv, sv, mid_s)).unwrap());
        out.extend(opt_ctor);
        if is_last {
            out.extend(lex_pre_tokens(&format!("::Some((&mut {}[0usize], {})) }} }}", bv, av)).unwrap());
        } else {
            out.extend(lex_pre_tokens(&format!("::Some((&mut {}[0usize], {})) }} }}", av, bv)).unwrap());
        }
    } else {
        out.extend(opt_ctor);
        if is_last {
            out.extend(
                lex_pre_tokens(&format!("::Some((&{}[{} - 1usize], &{}[0usize..{} - 1usize])) }} }}", sv, nv, sv, nv))
                    .unwrap(),
            );
        } else {
            out.extend(lex_pre_tokens(&format!("::Some((&{}[0usize], &{}[1usize..{}])) }} }}", sv, sv, nv)).unwrap());
        }
    }
    Some(ParsedSugar { end: after_call, lowered: out, out_ty: Some(opt_ty), needs_mut_bind: false })
}

fn try_lower_str_replacen(
    tokens: &[PreTok],
    recv: &[PreTok],
    cur: usize,
    vars: &HashMap<String, Vec<PreTok>>,
    fn_sigs: &HashMap<String, FnSigInfo>,
    uid: &mut usize,
) -> Option<ParsedSugar> {
    let after_call = skip_balanced_group(tokens, cur + 2);
    let args = split_iter_call_args(&tokens[cur + 3..after_call - 1]);
    if args.len() != 3 {
        return None;
    }
    let recv_l = lower_sub_expr(recv, vars, fn_sigs, uid);
    let from_l = pat_as_str_toks(&lower_sub_expr(&args[0], vars, fn_sigs, uid));
    let to_l = lower_sub_expr(&args[1], vars, fn_sigs, uid);
    let cnt_l = lower_sub_expr(&args[2], vars, fn_sigs, uid);

    let id = *uid;
    *uid += 1;
    let (sv, fv, tv, rem, out_v, pos, bv, step, rel) = (
        format!("__rn_s_{}", id),
        format!("__rn_f_{}", id),
        format!("__rn_t_{}", id),
        format!("__rn_c_{}", id),
        format!("__rn_o_{}", id),
        format!("__rn_p_{}", id),
        format!("__rn_b_{}", id),
        format!("__rn_st_{}", id),
        format!("__rn_r_{}", id),
    );
    let mut out = vec![PreTok::synth(PreTokKind::LBrace, "{")];
    emit_str_ref_bind(&recv_l, &sv, &mut out);
    emit_str_ref_bind(&from_l, &fv, &mut out);
    emit_str_ref_bind(&to_l, &tv, &mut out);
    out.extend(lex_pre_tokens(&format!("let mut {}: usize = (", rem)).unwrap());
    out.extend(cnt_l);
    out.extend(
        lex_pre_tokens(&format!(
            ") as usize; let mut {} = String::new(); \
             if {} == 0usize {{ {}.push_str({}); }} \
             else if {}.is_empty() {{ \
                 let mut {}: usize = 0usize; \
                 while {} < {}.len() && {} > 0usize {{ \
                     {}.push_str({}); {} -= 1usize; \
                     let {}: u8 = {}.as_bytes()[{}]; \
                     let {}: usize = if {} < 128u8 {{ 1usize }} else if {} < 224u8 {{ 2usize }} else if {} < 240u8 {{ 3usize }} else {{ 4usize }}; \
                     {}.push_str(&{}[{}..{} + {}]); {} += {}; \
                 }} \
                 if {} < {}.len() {{ {}.push_str(&{}[{}..{}.len()]); }} \
                 else if {} > 0usize {{ {}.push_str({}); }} \
             }} else {{ \
                 let mut {}: usize = 0usize; \
                 while {} > 0usize {{ \
                     if let Some({}) = (&{}[{}..{}.len()]).find({}) {{ \
                         {}.push_str(&{}[{}..{} + {}]); {}.push_str({}); \
                         {} += {} + {}.len(); {} -= 1usize; \
                     }} else {{ break; }} \
                 }} \
                 {}.push_str(&{}[{}..{}.len()]); \
             }} {} }}",
            out_v,
            rem, out_v, sv,
            fv,
            pos,
            pos, sv, rem,
            out_v, tv, rem,
            bv, sv, pos,
            step, bv, bv, bv,
            out_v, sv, pos, pos, step, pos, step,
            pos, sv, out_v, sv, pos, sv,
            rem, out_v, tv,
            pos,
            rem,
            rel, sv, pos, sv, fv,
            out_v, sv, pos, pos, rel, out_v, tv,
            pos, rel, fv, rem,
            out_v, sv, pos, sv,
            out_v
        ))
        .unwrap(),
    );
    Some(ParsedSugar {
        end: after_call,
        lowered: out,
        out_ty: Some(vec![PreTok::ident("String")]),
        needs_mut_bind: false,
    })
}

fn try_lower_str_find_closure(
    tokens: &[PreTok],
    recv: &[PreTok],
    cur: usize,
    is_rev: bool,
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
    let recv_l = lower_sub_expr(recv, vars, fn_sigs, uid);
    let mut cl_vars = vars.clone();
    let p = &cl.params[0];
    let p_ident = if p.len() == 1 && p[0].kind == PreTokKind::Ident {
        Some(&p[0].text)
    } else if p.len() == 2 && p[0].is_ident("mut") && p[1].kind == PreTokKind::Ident {
        Some(&p[1].text)
    } else {
        None
    };
    if let Some(pn) = p_ident {
        cl_vars.insert(pn.clone(), vec![PreTok::ident("char")]);
    }
    let body_l = lower_sub_expr(&cl.body, &cl_vars, fn_sigs, uid);

    let id = *uid;
    *uid += 1;
    let (sv, off, res, ch, ok) = (
        format!("__fc_s_{}", id),
        format!("__fc_o_{}", id),
        format!("__fc_r_{}", id),
        format!("__fc_c_{}", id),
        format!("__fc_k_{}", id),
    );
    let mut out = vec![PreTok::synth(PreTokKind::LBrace, "{")];
    emit_str_ref_bind(&recv_l, &sv, &mut out);
    if is_rev {
        out.extend(
            lex_pre_tokens(&format!(
                "let mut {}: usize = {}.len(); let mut {}: Option<usize> = Option::<usize>::None; \
                 for {} in {}.chars().rev() {{ {} -= {}.len_utf8(); let {}: bool = {{",
                off, sv, res, ch, sv, off, ch, ok
            ))
            .unwrap(),
        );
        emit_iter_pat_bind(&cl.params[0], &ch, None, false, &mut out);
        emit_closure_eval_block(&body_l, &mut out);
        out.extend(
            lex_pre_tokens(&format!(
                "}}; if {} {{ {} = Option::<usize>::Some({}); break; }} }} {} }}",
                ok, res, off, res
            ))
            .unwrap(),
        );
    } else {
        out.extend(
            lex_pre_tokens(&format!(
                "let mut {}: usize = 0usize; let mut {}: Option<usize> = Option::<usize>::None; \
                 for {} in {}.chars() {{ let {}: bool = {{",
                off, res, ch, sv, ok
            ))
            .unwrap(),
        );
        emit_iter_pat_bind(&cl.params[0], &ch, None, false, &mut out);
        emit_closure_eval_block(&body_l, &mut out);
        out.extend(
            lex_pre_tokens(&format!(
                "}}; if {} {{ {} = Option::<usize>::Some({}); break; }} {} += {}.len_utf8(); }} {} }}",
                ok, res, off, off, ch, res
            ))
            .unwrap(),
        );
    }
    Some(ParsedSugar {
        end: after_call,
        lowered: out,
        out_ty: lex_pre_tokens("Option<usize>").ok(),
        needs_mut_bind: false,
    })
}

pub(super) fn try_lower_collections_ext_sugar(
    tokens: &[PreTok],
    recv: &[PreTok],
    cur: usize,
    vars: &HashMap<String, Vec<PreTok>>,
    fn_sigs: &HashMap<String, FnSigInfo>,
    uid: &mut usize,
) -> Option<ParsedSugar> {
    match tokens[cur + 1].text.as_str() {
        m @ ("starts_with" | "ends_with" | "strip_prefix" | "strip_suffix") => {
            try_lower_slice_prefix_suffix(tokens, recv, cur, m, vars, fn_sigs, uid)
        }
        "replace_range" => try_lower_replace_range(tokens, recv, cur, vars, fn_sigs, uid),
        "join" => try_lower_slice_join_concat(tokens, recv, cur, true, vars, fn_sigs, uid),
        "concat" => try_lower_slice_join_concat(tokens, recv, cur, false, vars, fn_sigs, uid),
        "copy_from_slice" => try_lower_slice_copy_from(tokens, recv, cur, false, vars, fn_sigs, uid),
        "clone_from_slice" => try_lower_slice_copy_from(tokens, recv, cur, true, vars, fn_sigs, uid),
        "partition_point" => try_lower_slice_partition_point(tokens, recv, cur, vars, fn_sigs, uid),
        "first" => try_lower_slice_first_last(tokens, recv, cur, false, false, vars, fn_sigs, uid),
        "last" => try_lower_slice_first_last(tokens, recv, cur, true, false, vars, fn_sigs, uid),
        "first_mut" => try_lower_slice_first_last(tokens, recv, cur, false, true, vars, fn_sigs, uid),
        "last_mut" => try_lower_slice_first_last(tokens, recv, cur, true, true, vars, fn_sigs, uid),
        "split_first" => try_lower_slice_split_first_last(tokens, recv, cur, false, false, vars, fn_sigs, uid),
        "split_last" => try_lower_slice_split_first_last(tokens, recv, cur, true, false, vars, fn_sigs, uid),
        "split_first_mut" => try_lower_slice_split_first_last(tokens, recv, cur, false, true, vars, fn_sigs, uid),
        "split_last_mut" => try_lower_slice_split_first_last(tokens, recv, cur, true, true, vars, fn_sigs, uid),
        "is_char_boundary" => try_lower_str_is_char_boundary(tokens, recv, cur, vars, fn_sigs, uid),
        "replacen" => try_lower_str_replacen(tokens, recv, cur, vars, fn_sigs, uid),
        "find" => try_lower_str_find_closure(tokens, recv, cur, false, vars, fn_sigs, uid),
        "rfind" => try_lower_str_find_closure(tokens, recv, cur, true, vars, fn_sigs, uid),
        _ => None,
    }
}
