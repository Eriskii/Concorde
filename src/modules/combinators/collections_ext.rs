//! Sugar lowering for slice prefix/suffix operations (`starts_with`, `ends_with`, `strip_prefix`,
//! `strip_suffix`) and `String::replace_range`.

use std::collections::HashMap;

use super::expr_ty::infer_expr_ty;
use super::sugar::{ParsedSugar, lower_sub_expr};
use super::types::{FnSigInfo, extract_bracket_elem_ty, extract_generic_args, strip_ref_ty};
use crate::modules::iter::is_simple_lvalue_toks;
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

fn emit_typed_slice_bind(expr: &[PreTok], elem_ty: &[PreTok], var: &str, tmp: &str, out: &mut Vec<PreTok>) {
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
    let elem_ty = extract_slice_like_elem_ty(&recv_ty)?;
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
        _ => None,
    }
}
