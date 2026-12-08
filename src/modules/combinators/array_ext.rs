//! Milestone 44 array, slice, Vec, and collection `.extend()` lowering:
//! - Collection `.extend(iter)` element/KV push helpers (`__eris_col_ext_push`, `__eris_map_ext_insert`)
//! - `[T; N]::map(|x| ...)`
//! - `slice::fill_with(|| ...)`
//! - `slice::swap_with_slice(&mut other)`
//! - `Vec::extend_from_within(range)`
//! - `slice::chunks_exact(k).remainder()` and `slice::rchunks_exact(k).remainder()`

use std::collections::HashMap;

use super::bind_simple_pat_ty;
use super::collections_ext::{emit_typed_mut_slice_bind, emit_typed_slice_bind, extract_slice_like_elem_ty};
use super::expr_ty::infer_expr_ty;
use super::slice_ext::{find_top_level_range_op, is_copy_prim_ty};
use super::sugar::{ParsedSugar, emit_wrapped_expr, lower_sub_expr};
use super::types::{FnSigInfo, extract_generic_args, strip_ref_ty};
use crate::modules::iter::{emit_closure_eval_block, emit_iter_pat_bind, parse_iter_closure};
use crate::modules::pretok::{Delim, PreTok, PreTokKind, lex_pre_tokens, skip_balanced_group, split_iter_call_args};

/// If `ty` (optionally behind `&`/`&mut`) is a fixed-size array `[T; N]`, return `(T_toks, N_toks)`.
pub(super) fn extract_fixed_array_ty(ty: &[PreTok]) -> Option<(Vec<PreTok>, Vec<PreTok>)> {
    let (_, _, inner) = strip_ref_ty(ty);
    if inner.len() < 5 || inner[0].kind != PreTokKind::LBracket || inner[inner.len() - 1].kind != PreTokKind::RBracket {
        return None;
    }
    let body = &inner[1..inner.len() - 1];
    let mut d = 0usize;
    let mut angle = 0usize;
    for (idx, t) in body.iter().enumerate() {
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
            } else if angle == 0 && t.is_punct(";") && idx > 0 && idx + 1 < body.len() {
                return Some((body[..idx].to_vec(), body[idx + 1..].to_vec()));
            }
        }
    }
    None
}

/// Infer the return type of `[T; N]::map(|x| body)` as `[R; N]`.
pub(super) fn infer_array_map_ty(
    recv_ty: &[PreTok],
    arg_toks: &[PreTok],
    vars: &HashMap<String, Vec<PreTok>>,
    fn_sigs: &HashMap<String, FnSigInfo>,
) -> Option<Vec<PreTok>> {
    let (elem_ty, len_toks) = extract_fixed_array_ty(recv_ty)?;
    let cl = parse_iter_closure(arg_toks)?;
    if cl.params.len() != 1 {
        return None;
    }
    let mut cl_vars = vars.clone();
    bind_simple_pat_ty(&cl.params[0], &elem_ty, &mut cl_vars);
    let ret_ty = infer_expr_ty(&cl.body, &cl_vars, fn_sigs)?;
    let mut out = vec![PreTok::synth(PreTokKind::LBracket, "[")];
    out.extend(ret_ty);
    out.push(PreTok::punct(";"));
    out.extend(len_toks);
    out.push(PreTok::synth(PreTokKind::RBracket, "]"));
    Some(out)
}

/// Count reference layers on top of an atomic element type, treating `&str` as depth 0 (atomic fat pointer).
fn count_elem_ref_depth(mut ty: &[PreTok]) -> usize {
    let mut depth = 0usize;
    loop {
        let (is_ref, _, inner) = strip_ref_ty(ty);
        if !is_ref {
            break;
        }
        if inner.len() == 1 && inner[0].is_ident("str") {
            break;
        }
        depth += 1;
        ty = inner;
    }
    depth
}

fn should_deref_item(elem_ty: &[PreTok], val_ty: Option<&[PreTok]>, hint_is_ref: bool) -> bool {
    let e_depth = count_elem_ref_depth(elem_ty);
    if let Some(vt) = val_ty { count_elem_ref_depth(vt) > e_depth } else { hint_is_ref && e_depth == 0 }
}

fn emit_maybe_deref(val: &[PreTok], deref: bool, out: &mut Vec<PreTok>) {
    if deref {
        out.push(PreTok::punct("*"));
        emit_wrapped_expr(val, out);
    } else {
        out.extend_from_slice(val);
    }
}

/// Lower `__eris_col_ext_push(recv, val, hint)` and `__eris_map_ext_insert(recv, k, v, kh, vh)`
/// emitted by `iter::gen_iter::try_desugar_col_extend` with exact type-aware deref / `push_str` dispatch.
pub(super) fn try_lower_col_extend_helpers(
    expr: &[PreTok],
    i: usize,
    vars: &HashMap<String, Vec<PreTok>>,
    fn_sigs: &HashMap<String, FnSigInfo>,
    uid: &mut usize,
) -> Option<(Vec<PreTok>, usize)> {
    let fname = expr[i].text.as_str();
    if fname != "__eris_col_ext_push" && fname != "__eris_map_ext_insert" {
        return None;
    }
    if i + 1 >= expr.len() || expr[i + 1].kind != PreTokKind::LParen {
        return None;
    }
    let end = skip_balanced_group(expr, i + 1);
    let args = split_iter_call_args(&expr[i + 2..end - 1]);

    if fname == "__eris_map_ext_insert" {
        if args.len() != 5 {
            return None;
        }
        let recv_l = lower_sub_expr(&args[0], vars, fn_sigs, uid);
        let k_l = lower_sub_expr(&args[1], vars, fn_sigs, uid);
        let v_l = lower_sub_expr(&args[2], vars, fn_sigs, uid);
        let k_hint = args[3].len() == 1 && args[3][0].text == "1";
        let v_hint = args[4].len() == 1 && args[4][0].text == "1";
        let recv_ty = infer_expr_ty(&args[0], vars, fn_sigs);
        let k_ty = infer_expr_ty(&args[1], vars, fn_sigs);
        let v_ty = infer_expr_ty(&args[2], vars, fn_sigs);
        let kv_args = recv_ty.as_deref().and_then(|rt| {
            let (_, _, inner) = strip_ref_ty(rt);
            extract_generic_args(inner, "HashMap").or_else(|| extract_generic_args(inner, "BTreeMap"))
        });
        let (k_deref, v_deref) = if let Some(ref kv) = kv_args
            && kv.len() == 2
        {
            (should_deref_item(&kv[0], k_ty.as_deref(), k_hint), should_deref_item(&kv[1], v_ty.as_deref(), v_hint))
        } else {
            (k_hint, v_hint)
        };
        let mut out = recv_l;
        out.extend(lex_pre_tokens(".insert(").unwrap());
        emit_maybe_deref(&k_l, k_deref, &mut out);
        out.push(PreTok::punct(","));
        emit_maybe_deref(&v_l, v_deref, &mut out);
        out.push(PreTok::synth(PreTokKind::RParen, ")"));
        return Some((out, end));
    }

    if args.len() != 3 {
        return None;
    }
    let recv_l = lower_sub_expr(&args[0], vars, fn_sigs, uid);
    let val_l = lower_sub_expr(&args[1], vars, fn_sigs, uid);
    let hint_is_ref = args[2].len() == 1 && args[2][0].text == "1";
    let recv_ty = infer_expr_ty(&args[0], vars, fn_sigs);
    let val_ty = infer_expr_ty(&args[1], vars, fn_sigs);

    if let Some(ref rt) = recv_ty {
        let (_, _, inner) = strip_ref_ty(rt);
        if inner.len() == 1 && inner[0].is_ident("String") {
            let mut out = recv_l;
            if let Some(ref vt) = val_ty {
                let (v_ref, _, v_in) = strip_ref_ty(vt);
                if v_in.len() == 1 && v_in[0].is_ident("String") {
                    out.extend(lex_pre_tokens(".push_str((").unwrap());
                    out.extend(val_l);
                    out.extend(lex_pre_tokens(").as_str())").unwrap());
                    return Some((out, end));
                }
                if v_ref && v_in.len() == 1 && v_in[0].is_ident("str") {
                    out.extend(lex_pre_tokens(".push_str(").unwrap());
                    out.extend(val_l);
                    out.push(PreTok::synth(PreTokKind::RParen, ")"));
                    return Some((out, end));
                }
                if v_ref {
                    let (v2_ref, _, v2_in) = strip_ref_ty(v_in);
                    if v2_ref && v2_in.len() == 1 && v2_in[0].is_ident("str") {
                        out.extend(lex_pre_tokens(".push_str(*(").unwrap());
                        out.extend(val_l);
                        out.extend(lex_pre_tokens("))").unwrap());
                        return Some((out, end));
                    }
                    if v_in.len() == 1 && v_in[0].is_ident("char") {
                        out.extend(lex_pre_tokens(".push(*(").unwrap());
                        out.extend(val_l);
                        out.extend(lex_pre_tokens("))").unwrap());
                        return Some((out, end));
                    }
                }
            }
            out.extend(lex_pre_tokens(".push(").unwrap());
            emit_maybe_deref(&val_l, hint_is_ref && val_ty.is_none(), &mut out);
            out.push(PreTok::synth(PreTokKind::RParen, ")"));
            return Some((out, end));
        }

        for (col_name, method) in [
            ("Vec", "push"),
            ("VecDeque", "push_back"),
            ("HashSet", "insert"),
            ("BTreeSet", "insert"),
            ("BinaryHeap", "push"),
        ] {
            if let Some(ea) = extract_generic_args(inner, col_name)
                && ea.len() == 1
            {
                let deref = should_deref_item(&ea[0], val_ty.as_deref(), hint_is_ref);
                let mut out = recv_l;
                out.extend(lex_pre_tokens(&format!(".{}(", method)).unwrap());
                emit_maybe_deref(&val_l, deref, &mut out);
                out.push(PreTok::synth(PreTokKind::RParen, ")"));
                return Some((out, end));
            }
        }
    }

    let mut out = recv_l;
    out.extend(lex_pre_tokens(".push(").unwrap());
    emit_maybe_deref(&val_l, hint_is_ref, &mut out);
    out.push(PreTok::synth(PreTokKind::RParen, ")"));
    Some((out, end))
}

fn emit_mut_slice_arg_bind(expr: &[PreTok], elem_ty: &[PreTok], var: &str, out: &mut Vec<PreTok>) {
    if expr.len() >= 3 && expr[0].is_punct("&") && expr[1].is_ident("mut") {
        let inner = &expr[2..];
        emit_typed_mut_slice_bind(inner, elem_ty, var, out);
    } else {
        emit_typed_mut_slice_bind(expr, elem_ty, var, out);
    }
}

/// Lower `[T; N]::map`, `slice::fill_with`, `slice::swap_with_slice`, `Vec::extend_from_within`,
/// and `slice::{chunks_exact, rchunks_exact}(k).remainder()`.
pub(super) fn try_lower_array_slice_ext_sugar(
    tokens: &[PreTok],
    recv: &[PreTok],
    cur: usize,
    vars: &HashMap<String, Vec<PreTok>>,
    fn_sigs: &HashMap<String, FnSigInfo>,
    uid: &mut usize,
) -> Option<ParsedSugar> {
    let mname = tokens[cur + 1].text.as_str();
    if !matches!(
        mname,
        "map" | "fill_with" | "swap_with_slice" | "extend_from_within" | "chunks_exact" | "rchunks_exact"
    ) {
        return None;
    }
    let after_call = skip_balanced_group(tokens, cur + 2);
    let args = split_iter_call_args(&tokens[cur + 3..after_call - 1]);
    if args.len() != 1 {
        return None;
    }
    let recv_ty = infer_expr_ty(recv, vars, fn_sigs)?;

    match mname {
        "map" => {
            let (elem_ty, len_toks) = extract_fixed_array_ty(&recv_ty)?;
            let cl = parse_iter_closure(&args[0])?;
            if cl.params.len() != 1 {
                return None;
            }
            let recv_l = lower_sub_expr(recv, vars, fn_sigs, uid);
            let mut cl_vars = vars.clone();
            bind_simple_pat_ty(&cl.params[0], &elem_ty, &mut cl_vars);
            let body_l = lower_sub_expr(&cl.body, &cl_vars, fn_sigs, uid);
            let ret_ty = infer_expr_ty(&cl.body, &cl_vars, fn_sigs);
            let id = *uid;
            *uid += 1;
            let (sv, v0, r0, ov, iv, vi, ri) = (
                format!("__am_s_{}", id),
                format!("__am_v0_{}", id),
                format!("__am_r0_{}", id),
                format!("__am_o_{}", id),
                format!("__am_i_{}", id),
                format!("__am_vi_{}", id),
                format!("__am_ri_{}", id),
            );
            let mut out = vec![PreTok::synth(PreTokKind::LBrace, "{")];
            out.extend(lex_pre_tokens(&format!("let {} = ", sv)).unwrap());
            emit_wrapped_expr(&recv_l, &mut out);
            out.extend(lex_pre_tokens(&format!("; let {} = {}[0usize]; let {} = {{", v0, sv, r0)).unwrap());
            emit_iter_pat_bind(&cl.params[0], &v0, None, false, &mut out);
            emit_closure_eval_block(&body_l, &mut out);
            out.extend(lex_pre_tokens(&format!("}}; let mut {} = [{}; ", ov, r0)).unwrap());
            out.extend(len_toks.iter().cloned());
            out.extend(lex_pre_tokens(&format!("]; let mut {}: usize = 1usize; while {} < ", iv, iv)).unwrap());
            out.extend(len_toks.iter().cloned());
            out.extend(lex_pre_tokens(&format!(" {{ let {} = {}[{}]; let {} = {{", vi, sv, iv, ri)).unwrap());
            emit_iter_pat_bind(&cl.params[0], &vi, None, false, &mut out);
            emit_closure_eval_block(&body_l, &mut out);
            out.extend(
                lex_pre_tokens(&format!("}}; {}[{}] = {}; {} += 1usize; }} {} }}", ov, iv, ri, iv, ov)).unwrap(),
            );
            let out_ty = ret_ty.map(|rt| {
                let mut ot = vec![PreTok::synth(PreTokKind::LBracket, "[")];
                ot.extend(rt);
                ot.push(PreTok::punct(";"));
                ot.extend(len_toks);
                ot.push(PreTok::synth(PreTokKind::RBracket, "]"));
                ot
            });
            Some(ParsedSugar { end: after_call, lowered: out, out_ty, needs_mut_bind: false })
        }
        "fill_with" => {
            let elem_ty = extract_slice_like_elem_ty(&recv_ty)?;
            let cl = parse_iter_closure(&args[0])?;
            if !cl.params.is_empty() {
                return None;
            }
            let recv_l = lower_sub_expr(recv, vars, fn_sigs, uid);
            let body_l = lower_sub_expr(&cl.body, vars, fn_sigs, uid);
            let id = *uid;
            *uid += 1;
            let (sv, iv, vv) = (format!("__fw_s_{}", id), format!("__fw_i_{}", id), format!("__fw_v_{}", id));
            let mut out = vec![PreTok::synth(PreTokKind::LBrace, "{")];
            emit_typed_mut_slice_bind(&recv_l, &elem_ty, &sv, &mut out);
            out.extend(
                lex_pre_tokens(&format!(
                    "let mut {}: usize = 0usize; while {} < {}.len() {{ let {} = {{",
                    iv, iv, sv, vv
                ))
                .unwrap(),
            );
            emit_closure_eval_block(&body_l, &mut out);
            out.extend(lex_pre_tokens(&format!("}}; {}[{}] = {}; {} += 1usize; }} }}", sv, iv, vv, iv)).unwrap());
            Some(ParsedSugar { end: after_call, lowered: out, out_ty: None, needs_mut_bind: false })
        }
        "swap_with_slice" => {
            let elem_ty = extract_slice_like_elem_ty(&recv_ty)?;
            let recv_l = lower_sub_expr(recv, vars, fn_sigs, uid);
            let other_l = lower_sub_expr(&args[0], vars, fn_sigs, uid);
            let id = *uid;
            *uid += 1;
            let (sa, sb, nv, iv, tv) = (
                format!("__sw_a_{}", id),
                format!("__sw_b_{}", id),
                format!("__sw_n_{}", id),
                format!("__sw_i_{}", id),
                format!("__sw_t_{}", id),
            );
            let mut out = vec![PreTok::synth(PreTokKind::LBrace, "{")];
            emit_typed_mut_slice_bind(&recv_l, &elem_ty, &sa, &mut out);
            emit_mut_slice_arg_bind(&other_l, &elem_ty, &sb, &mut out);
            out.extend(
                lex_pre_tokens(&format!(
                    "let {}: usize = {}.len(); if {} != {}.len() {{ __eris_trap(1); }} \
                     let mut {}: usize = 0usize; while {} < {} {{ \
                     let {} = {}[{}]; {}[{}] = {}[{}]; {}[{}] = {}; {} += 1usize; }} }}",
                    nv, sa, nv, sb, iv, iv, nv, tv, sa, iv, sa, iv, sb, iv, sb, iv, tv, iv
                ))
                .unwrap(),
            );
            Some(ParsedSugar { end: after_call, lowered: out, out_ty: None, needs_mut_bind: false })
        }
        "extend_from_within" => {
            let (_, _, inner) = strip_ref_ty(&recv_ty);
            let elem_ty = extract_generic_args(inner, "Vec").and_then(|mut a| (a.len() == 1).then(|| a.remove(0)))?;
            let (rp, incl) = find_top_level_range_op(&args[0])?;
            let lo_toks = &args[0][..rp];
            let hi_toks = &args[0][rp + 1..];
            if incl && hi_toks.is_empty() {
                return None;
            }
            let recv_l = lower_sub_expr(recv, vars, fn_sigs, uid);
            let id = *uid;
            *uid += 1;
            let (nv, lv, hv, iv, ev) = (
                format!("__efw_n_{}", id),
                format!("__efw_lo_{}", id),
                format!("__efw_hi_{}", id),
                format!("__efw_i_{}", id),
                format!("__efw_e_{}", id),
            );
            let mut out = vec![PreTok::synth(PreTokKind::LBrace, "{")];
            out.extend(lex_pre_tokens(&format!("let {}: usize = ", nv)).unwrap());
            out.extend(recv_l.iter().cloned());
            out.extend(lex_pre_tokens(&format!(".len(); let {}: usize = ", lv)).unwrap());
            if lo_toks.is_empty() {
                out.extend(lex_pre_tokens("0usize").unwrap());
            } else {
                let lo_l = lower_sub_expr(lo_toks, vars, fn_sigs, uid);
                emit_wrapped_expr(&lo_l, &mut out);
                out.extend(lex_pre_tokens(" as usize").unwrap());
            }
            out.extend(lex_pre_tokens(&format!("; let {}: usize = ", hv)).unwrap());
            if hi_toks.is_empty() {
                out.extend(lex_pre_tokens(&nv).unwrap());
            } else {
                let hi_l = lower_sub_expr(hi_toks, vars, fn_sigs, uid);
                emit_wrapped_expr(&hi_l, &mut out);
                out.extend(lex_pre_tokens(if incl { " as usize + 1usize" } else { " as usize" }).unwrap());
            }
            out.extend(
                lex_pre_tokens(&format!(
                    "; if {} > {} || {} > {} {{ __eris_trap(1); }} \
                     let mut {}: usize = {}; while {} < {} {{ let {} = ",
                    lv, hv, hv, nv, iv, lv, iv, hv, ev
                ))
                .unwrap(),
            );
            out.extend(recv_l.iter().cloned());
            let tail = if is_copy_prim_ty(&elem_ty) { format!("[{}]; ", iv) } else { format!("[{}].clone(); ", iv) };
            out.extend(lex_pre_tokens(&tail).unwrap());
            out.extend(recv_l);
            out.extend(lex_pre_tokens(&format!(".push({}); {} += 1usize; }} }}", ev, iv)).unwrap());
            Some(ParsedSugar { end: after_call, lowered: out, out_ty: None, needs_mut_bind: false })
        }
        "chunks_exact" | "rchunks_exact" => {
            if after_call + 4 > tokens.len()
                || !tokens[after_call].is_punct(".")
                || !tokens[after_call + 1].is_ident("remainder")
                || tokens[after_call + 2].kind != PreTokKind::LParen
                || tokens[after_call + 3].kind != PreTokKind::RParen
            {
                return None;
            }
            let elem_ty = extract_slice_like_elem_ty(&recv_ty)?;
            let recv_l = lower_sub_expr(recv, vars, fn_sigs, uid);
            let k_l = lower_sub_expr(&args[0], vars, fn_sigs, uid);
            let id = *uid;
            *uid += 1;
            let (sv, st, kv, nv, offv) = (
                format!("__cr_s_{}", id),
                format!("__cr_t_{}", id),
                format!("__cr_k_{}", id),
                format!("__cr_n_{}", id),
                format!("__cr_o_{}", id),
            );
            let mut out = vec![PreTok::synth(PreTokKind::LBrace, "{")];
            emit_typed_slice_bind(&recv_l, &elem_ty, &sv, &st, &mut out);
            out.extend(lex_pre_tokens(&format!("let {}: usize = ", kv)).unwrap());
            emit_wrapped_expr(&k_l, &mut out);
            let slice_tail = if mname == "chunks_exact" {
                format!(
                    " as usize; if {} == 0usize {{ __eris_trap(1); }} let {}: usize = {}.len(); \
                     let {}: usize = ({} / {}) * {}; &{}[{}..{}] }}",
                    kv, nv, sv, offv, nv, kv, kv, sv, offv, nv
                )
            } else {
                format!(
                    " as usize; if {} == 0usize {{ __eris_trap(1); }} let {}: usize = {}.len(); \
                     let {}: usize = {} % {}; &{}[0usize..{}] }}",
                    kv, nv, sv, offv, nv, kv, sv, offv
                )
            };
            out.extend(lex_pre_tokens(&slice_tail).unwrap());
            let mut ot = lex_pre_tokens("&[").unwrap();
            ot.extend(elem_ty);
            ot.push(PreTok::synth(PreTokKind::RBracket, "]"));
            Some(ParsedSugar { end: after_call + 4, lowered: out, out_ty: Some(ot), needs_mut_bind: false })
        }
        _ => None,
    }
}
