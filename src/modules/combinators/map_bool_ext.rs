//! Milestone 46 `bool`, ordered/hash map, and `Vec::splice` sugar lowering:
//! - `bool::then(|| body)` (lazy) and `bool::then_some(val)` (eager)
//! - `BTreeMap::{first_key_value, last_key_value, get_key_value, pop_first, pop_last}`
//! - `HashMap::get_key_value`
//! - `Vec::splice(range, replace)` & `__eris_vec_splice(v, range, replace)` (via `split_off` + `append`)

use std::collections::HashMap;

use super::expr_ty::infer_expr_ty;
use super::slice_ext::{find_top_level_range_op, is_copy_prim_ty};
use super::sugar::{ParsedSugar, emit_wrapped_expr, lower_sub_expr};
use super::types::{FnSigInfo, extract_generic_args, strip_ref_ty};
use crate::modules::iter::{emit_closure_eval_block, is_simple_lvalue_toks, parse_iter_closure};
use crate::modules::pretok::{PreTok, PreTokKind, lex_pre_tokens, skip_balanced_group, split_iter_call_args};

pub(super) fn is_map_bool_ext_method_name(name: &str) -> bool {
    matches!(
        name,
        "then"
            | "then_some"
            | "first_key_value"
            | "last_key_value"
            | "get_key_value"
            | "pop_first"
            | "pop_last"
            | "splice"
    )
}

fn make_opt_ty(inner: Vec<PreTok>) -> Vec<PreTok> {
    let mut out = vec![PreTok::ident("Option"), PreTok::punct("<")];
    out.extend(inner);
    out.push(PreTok::punct(">"));
    out
}

fn make_pair_ty(a: &[PreTok], b: &[PreTok], as_refs: bool) -> Vec<PreTok> {
    let mut out = vec![PreTok::synth(PreTokKind::LParen, "(")];
    if as_refs {
        out.push(PreTok::punct("&"));
    }
    out.extend(a.iter().cloned());
    out.push(PreTok::punct(","));
    if as_refs {
        out.push(PreTok::punct("&"));
    }
    out.extend(b.iter().cloned());
    out.push(PreTok::synth(PreTokKind::RParen, ")"));
    out
}

fn make_vec_ty(el: Vec<PreTok>) -> Vec<PreTok> {
    let mut out = vec![PreTok::ident("Vec"), PreTok::punct("<")];
    out.extend(el);
    out.push(PreTok::punct(">"));
    out
}

/// Infer return type of Milestone 46 `bool`, `BTreeMap`/`HashMap`, and `Vec::splice` methods.
pub(super) fn infer_map_bool_ty(
    mname: &str,
    recv_ty: &[PreTok],
    args_toks: &[PreTok],
    vars: &HashMap<String, Vec<PreTok>>,
    fn_sigs: &HashMap<String, FnSigInfo>,
) -> Option<Vec<PreTok>> {
    let (_, _, inner) = strip_ref_ty(recv_ty);
    match mname {
        "then" => {
            if inner.len() == 1 && inner[0].is_ident("bool") {
                let cl = parse_iter_closure(args_toks)?;
                if cl.params.is_empty() {
                    return infer_expr_ty(&cl.body, vars, fn_sigs).map(make_opt_ty);
                }
            }
            None
        }
        "then_some" => {
            if inner.len() == 1 && inner[0].is_ident("bool") {
                return infer_expr_ty(args_toks, vars, fn_sigs).map(make_opt_ty);
            }
            None
        }
        "first_key_value" | "last_key_value" => {
            let args = extract_generic_args(inner, "BTreeMap")?;
            if args.len() >= 2 { Some(make_opt_ty(make_pair_ty(&args[0], &args[1], true))) } else { None }
        }
        "get_key_value" => {
            let args = extract_generic_args(inner, "BTreeMap").or_else(|| extract_generic_args(inner, "HashMap"))?;
            if args.len() >= 2 { Some(make_opt_ty(make_pair_ty(&args[0], &args[1], true))) } else { None }
        }
        "pop_first" | "pop_last" => {
            if let Some(args) = extract_generic_args(inner, "BTreeSet")
                && !args.is_empty()
            {
                return Some(make_opt_ty(args[0].clone()));
            }
            if let Some(args) = extract_generic_args(inner, "BTreeMap")
                && args.len() >= 2
            {
                return Some(make_opt_ty(make_pair_ty(&args[0], &args[1], false)));
            }
            None
        }
        "splice" => {
            let args = extract_generic_args(inner, "Vec")?;
            if args.len() == 1 { Some(make_vec_ty(args[0].clone())) } else { None }
        }
        _ => None,
    }
}

fn emit_map_bind(recv_l: &[PreTok], is_ref: bool, need_mut: bool, var: &str, out: &mut Vec<PreTok>) {
    out.extend(lex_pre_tokens(&format!("let {} = ", var)).unwrap());
    if is_ref {
        out.extend(recv_l.iter().cloned());
    } else {
        out.push(PreTok::punct("&"));
        if need_mut {
            out.push(PreTok::ident("mut"));
        }
        if is_simple_lvalue_toks(recv_l) {
            out.extend(recv_l.iter().cloned());
        } else {
            emit_wrapped_expr(recv_l, out);
        }
    }
    out.push(PreTok::punct(";"));
}

fn emit_opt_kv_ref_body(mv: &str, idx_var: &str, k_ty: &[PreTok], v_ty: &[PreTok], id: usize, out: &mut Vec<PreTok>) {
    let pair_ty = make_pair_ty(k_ty, v_ty, true);
    let kr = format!("__kv_k_{}", id);
    let vr = format!("__kv_v_{}", id);
    out.extend(lex_pre_tokens("Option::<").unwrap());
    out.extend(pair_ty.iter().cloned());
    out.extend(lex_pre_tokens(&format!(">::None }} else {{ let {}: &", kr)).unwrap());
    out.extend(k_ty.iter().cloned());
    out.extend(
        lex_pre_tokens(&format!(" = __eris_raw_ref({}.keys + {} * 64i64); let {}: &", mv, idx_var, vr)).unwrap(),
    );
    out.extend(v_ty.iter().cloned());
    out.extend(lex_pre_tokens(&format!(" = __eris_raw_ref({}.vals + {} * 64i64); Option::<", mv, idx_var)).unwrap());
    out.extend(pair_ty);
    out.extend(lex_pre_tokens(&format!(">::Some(({}, {})) }} }}", kr, vr)).unwrap());
}

fn emit_vec_splice_body(
    recv_l: &[PreTok],
    elem_ty: &[PreTok],
    range_arg: &[PreTok],
    rep_arg: &[PreTok],
    vars: &HashMap<String, Vec<PreTok>>,
    fn_sigs: &HashMap<String, FnSigInfo>,
    uid: &mut usize,
) -> Option<Vec<PreTok>> {
    let (rp, incl) = find_top_level_range_op(range_arg)?;
    let lo_toks = &range_arg[..rp];
    let hi_toks = &range_arg[rp + 1..];
    if incl && hi_toks.is_empty() {
        return None;
    }
    let id = *uid;
    *uid += 1;
    let (nv, lv, hv, tail_v, rem_v, rep_v, iv) = (
        format!("__sp_n_{}", id),
        format!("__sp_lo_{}", id),
        format!("__sp_hi_{}", id),
        format!("__sp_tail_{}", id),
        format!("__sp_rem_{}", id),
        format!("__sp_rep_{}", id),
        format!("__sp_i_{}", id),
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
            "; if {} > {} || {} > {} {{ __eris_trap(1); }} let mut {}: Vec<",
            lv, hv, hv, nv, tail_v
        ))
        .unwrap(),
    );
    out.extend(elem_ty.iter().cloned());
    out.extend(lex_pre_tokens("> = ").unwrap());
    out.extend(recv_l.iter().cloned());
    out.extend(lex_pre_tokens(&format!(".split_off({}); let {}: Vec<", hv, rem_v)).unwrap());
    out.extend(elem_ty.iter().cloned());
    out.extend(lex_pre_tokens("> = ").unwrap());
    out.extend(recv_l.iter().cloned());
    out.extend(lex_pre_tokens(&format!(".split_off({}); ", lv)).unwrap());

    // Push replacement elements from `rep_arg` (`Vec<T>`, `&[T]`, `[T; N]`, `&[T; N]`, or `a..b`/`a..=b`).
    let rep_l = lower_sub_expr(rep_arg, vars, fn_sigs, uid);
    let rep_ty = infer_expr_ty(rep_arg, vars, fn_sigs).or_else(|| infer_expr_ty(&rep_l, vars, fn_sigs));
    let rep_is_owned_vec = rep_ty.as_deref().is_some_and(|t| {
        let (is_ref, _, inn) = strip_ref_ty(t);
        !is_ref && extract_generic_args(inn, "Vec").is_some()
    });
    if rep_is_owned_vec {
        out.extend(lex_pre_tokens(&format!("let mut {} = ", rep_v)).unwrap());
        out.extend(rep_l);
        out.push(PreTok::punct(";"));
        out.extend(recv_l.iter().cloned());
        out.extend(lex_pre_tokens(&format!(".append(&mut {}); ", rep_v)).unwrap());
    } else if find_top_level_range_op(&rep_l).is_some() {
        out.extend(lex_pre_tokens(&format!("for {} in ", iv)).unwrap());
        out.extend(rep_l);
        out.push(PreTok::synth(PreTokKind::LBrace, "{"));
        out.extend(recv_l.iter().cloned());
        out.extend(lex_pre_tokens(&format!(".push({}); }} ", iv)).unwrap());
    } else {
        out.extend(lex_pre_tokens(&format!("let {} = ", rep_v)).unwrap());
        out.extend(rep_l);
        out.extend(
            lex_pre_tokens(&format!("; let mut {}: usize = 0usize; while {} < {}.len() {{ ", iv, iv, rep_v)).unwrap(),
        );
        out.extend(recv_l.iter().cloned());
        let push_expr = if is_copy_prim_ty(elem_ty) {
            format!(".push({}[{}]); {} += 1usize; }} ", rep_v, iv, iv)
        } else {
            format!(".push({}[{}].clone()); {} += 1usize; }} ", rep_v, iv, iv)
        };
        out.extend(lex_pre_tokens(&push_expr).unwrap());
    }
    out.extend(recv_l.iter().cloned());
    out.extend(lex_pre_tokens(&format!(".append(&mut {}); {} }}", tail_v, rem_v)).unwrap());
    Some(out)
}

/// Lower `__eris_vec_splice(recv, range, rep)` emitted by `iter::cmp_ext` for iterator-chain `.splice(...)`.
pub(super) fn try_lower_vec_splice_helper(
    expr: &[PreTok],
    i: usize,
    vars: &HashMap<String, Vec<PreTok>>,
    fn_sigs: &HashMap<String, FnSigInfo>,
    uid: &mut usize,
) -> Option<(Vec<PreTok>, usize)> {
    if !expr[i].is_ident("__eris_vec_splice") || i + 1 >= expr.len() || expr[i + 1].kind != PreTokKind::LParen {
        return None;
    }
    let end = skip_balanced_group(expr, i + 1);
    let args = split_iter_call_args(&expr[i + 2..end - 1]);
    if args.len() != 3 {
        return None;
    }
    let recv_ty = infer_expr_ty(&args[0], vars, fn_sigs)?;
    let (_, _, inner) = strip_ref_ty(&recv_ty);
    let elem_ty = extract_generic_args(inner, "Vec").and_then(|mut a| (a.len() == 1).then(|| a.remove(0)))?;
    let recv_l = lower_sub_expr(&args[0], vars, fn_sigs, uid);
    let lowered = emit_vec_splice_body(&recv_l, &elem_ty, &args[1], &args[2], vars, fn_sigs, uid)?;
    Some((lowered, end))
}

/// Lower Milestone 46 `bool`, `BTreeMap`/`HashMap`, and standalone `Vec::splice` sugar calls.
pub(super) fn try_lower_map_bool_ext_sugar(
    tokens: &[PreTok],
    recv: &[PreTok],
    cur: usize,
    vars: &HashMap<String, Vec<PreTok>>,
    fn_sigs: &HashMap<String, FnSigInfo>,
    uid: &mut usize,
) -> Option<ParsedSugar> {
    let mname = tokens[cur + 1].text.as_str();
    if !is_map_bool_ext_method_name(mname) {
        return None;
    }
    let after_call = skip_balanced_group(tokens, cur + 2);
    let args = split_iter_call_args(&tokens[cur + 3..after_call - 1]);
    let recv_ty = infer_expr_ty(recv, vars, fn_sigs)?;
    let (is_ref, _, inner) = strip_ref_ty(&recv_ty);

    match mname {
        "then" => {
            if !(inner.len() == 1 && inner[0].is_ident("bool") && args.len() == 1) {
                return None;
            }
            let cl = parse_iter_closure(&args[0])?;
            if !cl.params.is_empty() {
                return None;
            }
            let recv_l = lower_sub_expr(recv, vars, fn_sigs, uid);
            let body_l = lower_sub_expr(&cl.body, vars, fn_sigs, uid);
            let val_ty = infer_expr_ty(&cl.body, vars, fn_sigs).or_else(|| infer_expr_ty(&body_l, vars, fn_sigs))?;
            let mut out = lex_pre_tokens("{ if ").unwrap();
            emit_wrapped_expr(&recv_l, &mut out);
            out.extend(lex_pre_tokens(" { Option::<").unwrap());
            out.extend(val_ty.iter().cloned());
            out.extend(lex_pre_tokens(">::Some({").unwrap());
            emit_closure_eval_block(&body_l, &mut out);
            out.extend(lex_pre_tokens("}) } else { Option::<").unwrap());
            out.extend(val_ty.iter().cloned());
            out.extend(lex_pre_tokens(">::None } }").unwrap());
            Some(ParsedSugar {
                end: after_call,
                lowered: out,
                out_ty: Some(make_opt_ty(val_ty)),
                needs_mut_bind: false,
            })
        }
        "then_some" => {
            if !(inner.len() == 1 && inner[0].is_ident("bool") && args.len() == 1) {
                return None;
            }
            let recv_l = lower_sub_expr(recv, vars, fn_sigs, uid);
            let val_l = lower_sub_expr(&args[0], vars, fn_sigs, uid);
            let val_ty = infer_expr_ty(&args[0], vars, fn_sigs).or_else(|| infer_expr_ty(&val_l, vars, fn_sigs))?;
            let id = *uid;
            *uid += 1;
            let cv = format!("__bts_c_{}", id);
            let vv = format!("__bts_v_{}", id);
            let mut out = lex_pre_tokens(&format!("{{ let {}: bool = ", cv)).unwrap();
            emit_wrapped_expr(&recv_l, &mut out);
            out.extend(lex_pre_tokens(&format!("; let {}: ", vv)).unwrap());
            out.extend(val_ty.iter().cloned());
            out.push(PreTok::punct("="));
            out.extend(val_l);
            out.extend(lex_pre_tokens(&format!("; if {} {{ Option::<", cv)).unwrap());
            out.extend(val_ty.iter().cloned());
            out.extend(lex_pre_tokens(&format!(">::Some({}) }} else {{ Option::<", vv)).unwrap());
            out.extend(val_ty.iter().cloned());
            out.extend(lex_pre_tokens(">::None } }").unwrap());
            Some(ParsedSugar {
                end: after_call,
                lowered: out,
                out_ty: Some(make_opt_ty(val_ty)),
                needs_mut_bind: false,
            })
        }
        "first_key_value" | "last_key_value" => {
            let margs = extract_generic_args(inner, "BTreeMap")?;
            if margs.len() < 2 || !args.is_empty() {
                return None;
            }
            let (k_ty, v_ty) = (&margs[0], &margs[1]);
            let recv_l = lower_sub_expr(recv, vars, fn_sigs, uid);
            let id = *uid;
            *uid += 1;
            let mv = format!("__bm_m_{}", id);
            let iv = format!("__bm_i_{}", id);
            let mut out = vec![PreTok::synth(PreTokKind::LBrace, "{")];
            emit_map_bind(&recv_l, is_ref, false, &mv, &mut out);
            let idx_expr =
                if mname == "first_key_value" { "0i64".to_string() } else { format!("({}.len() as i64) - 1i64", mv) };
            out.extend(
                lex_pre_tokens(&format!(
                    "let {}: i64 = if {}.len() == 0usize {{ -1i64 }} else {{ {} }}; if {} < 0i64 {{ ",
                    iv, mv, idx_expr, iv
                ))
                .unwrap(),
            );
            emit_opt_kv_ref_body(&mv, &iv, k_ty, v_ty, id, &mut out);
            let out_ty = make_opt_ty(make_pair_ty(k_ty, v_ty, true));
            Some(ParsedSugar { end: after_call, lowered: out, out_ty: Some(out_ty), needs_mut_bind: false })
        }
        "get_key_value" => {
            let (is_bt, margs) = if let Some(a) = extract_generic_args(inner, "BTreeMap") {
                (true, a)
            } else {
                (false, extract_generic_args(inner, "HashMap")?)
            };
            if margs.len() < 2 || args.len() != 1 {
                return None;
            }
            let (k_ty, v_ty) = (&margs[0], &margs[1]);
            let recv_l = lower_sub_expr(recv, vars, fn_sigs, uid);
            let arg_l = lower_sub_expr(&args[0], vars, fn_sigs, uid);
            let id = *uid;
            *uid += 1;
            let mv = format!("__gkv_m_{}", id);
            let iv = format!("__gkv_i_{}", id);
            let finder = if is_bt { "__eris_find_idx" } else { "__eris_find_slot" };
            let mut out = vec![PreTok::synth(PreTokKind::LBrace, "{")];
            emit_map_bind(&recv_l, is_ref, false, &mv, &mut out);
            out.extend(lex_pre_tokens(&format!("let {}: i64 = {}.{}(", iv, mv, finder)).unwrap());
            out.extend(arg_l);
            out.extend(lex_pre_tokens(&format!("); if {} < 0i64 {{ ", iv)).unwrap());
            emit_opt_kv_ref_body(&mv, &iv, k_ty, v_ty, id, &mut out);
            let out_ty = make_opt_ty(make_pair_ty(k_ty, v_ty, true));
            Some(ParsedSugar { end: after_call, lowered: out, out_ty: Some(out_ty), needs_mut_bind: false })
        }
        "pop_first" | "pop_last" => {
            let margs = extract_generic_args(inner, "BTreeMap")?;
            if margs.len() < 2 || !args.is_empty() {
                return None;
            }
            let (k_ty, v_ty) = (&margs[0], &margs[1]);
            let recv_l = lower_sub_expr(recv, vars, fn_sigs, uid);
            let id = *uid;
            *uid += 1;
            let mv = format!("__bp_m_{}", id);
            let iv = format!("__bp_i_{}", id);
            let kv = format!("__bp_k_{}", id);
            let vv = format!("__bp_v_{}", id);
            let pair_ty = make_pair_ty(k_ty, v_ty, false);
            let idx_expr = if mname == "pop_first" { "0usize".to_string() } else { format!("{}.len() - 1usize", mv) };
            let mut out = vec![PreTok::synth(PreTokKind::LBrace, "{")];
            emit_map_bind(&recv_l, is_ref, true, &mv, &mut out);
            out.extend(lex_pre_tokens(&format!("if {}.len() == 0usize {{ Option::<", mv)).unwrap());
            out.extend(pair_ty.iter().cloned());
            out.extend(
                lex_pre_tokens(&format!(
                    ">::None }} else {{ let {}: usize = {}; let {} = {}.__eris_key_opt_at({}).unwrap(); \
                     let {} = {}.__eris_val_opt_at({}).unwrap(); {}.__eris_remove_idx({}); Option::<",
                    iv, idx_expr, kv, mv, iv, vv, mv, iv, mv, iv
                ))
                .unwrap(),
            );
            out.extend(pair_ty.iter().cloned());
            out.extend(lex_pre_tokens(&format!(">::Some(({}, {})) }} }}", kv, vv)).unwrap());
            Some(ParsedSugar {
                end: after_call,
                lowered: out,
                out_ty: Some(make_opt_ty(pair_ty)),
                needs_mut_bind: false,
            })
        }
        "splice" => {
            if args.len() != 2 {
                return None;
            }
            let elem_ty = extract_generic_args(inner, "Vec").and_then(|mut a| (a.len() == 1).then(|| a.remove(0)))?;
            let recv_l = lower_sub_expr(recv, vars, fn_sigs, uid);
            let lowered = emit_vec_splice_body(&recv_l, &elem_ty, &args[0], &args[1], vars, fn_sigs, uid)?;
            Some(ParsedSugar { end: after_call, lowered, out_ty: Some(make_vec_ty(elem_ty)), needs_mut_bind: false })
        }
        _ => None,
    }
}
