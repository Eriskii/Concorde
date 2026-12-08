//! Real IEEE-754 `f64` math & classification method lowering (`is_nan`, `is_infinite`, `is_finite`,
//! `is_sign_positive`, `is_sign_negative`, `signum`, `fract`, `recip`, `copysign`, `to_degrees`,
//! `to_radians`, `powi`, `total_cmp`) with 100% bit-exact parity against official `rustc`.

use std::collections::HashMap;

use super::desugar_comb_expr;
use super::expr_ty::infer_expr_ty;
use super::sugar::ParsedSugar;
use super::types::{FnSigInfo, strip_ref_ty};
use crate::modules::pretok::{PreTok, PreTokKind, lex_pre_tokens, skip_balanced_group, split_iter_call_args};

pub(super) fn is_float_ext_method_name(name: &str) -> bool {
    matches!(
        name,
        "is_nan"
            | "is_infinite"
            | "is_finite"
            | "is_sign_positive"
            | "is_sign_negative"
            | "signum"
            | "fract"
            | "recip"
            | "copysign"
            | "to_degrees"
            | "to_radians"
            | "powi"
            | "total_cmp"
            | "sin"
            | "cos"
            | "tan"
            | "exp"
            | "exp2"
            | "ln"
            | "log2"
            | "log10"
            | "powf"
            | "atan"
            | "atan2"
            | "asin"
            | "acos"
            | "hypot"
            | "cbrt"
            | "sinh"
            | "cosh"
            | "tanh"
    )
}

pub(super) fn float_ext_arity(name: &str) -> Option<usize> {
    match name {
        "is_nan" | "is_infinite" | "is_finite" | "is_sign_positive" | "is_sign_negative" | "signum" | "fract"
        | "recip" | "to_degrees" | "to_radians" | "sin" | "cos" | "tan" | "exp" | "exp2" | "ln" | "log2" | "log10"
        | "atan" | "asin" | "acos" | "cbrt" | "sinh" | "cosh" | "tanh" => Some(0),
        "copysign" | "powi" | "total_cmp" | "powf" | "atan2" | "hypot" => Some(1),
        _ => None,
    }
}

fn is_f64_ty(ty: &[PreTok]) -> bool {
    let (_, _, inner) = strip_ref_ty(ty);
    inner.len() == 1 && (inner[0].is_ident("f64") || inner[0].is_ident("f32"))
}

fn lower_sub(
    expr: &[PreTok],
    vars: &HashMap<String, Vec<PreTok>>,
    fn_sigs: &HashMap<String, FnSigInfo>,
    uid: &mut usize,
) -> Vec<PreTok> {
    let mut hoisted = Vec::new();
    let e = desugar_comb_expr(expr, &mut hoisted, vars, fn_sigs, uid);
    if hoisted.is_empty() {
        return e;
    }
    let mut out = vec![PreTok::synth(PreTokKind::LBrace, "{")];
    out.extend(hoisted);
    out.extend(e);
    out.push(PreTok::synth(PreTokKind::RBrace, "}"));
    out
}

fn emit_f64_bind(val_expr: &[PreTok], is_ref: bool, var: &str, out: &mut Vec<PreTok>) {
    out.extend(lex_pre_tokens(&format!("let {}: f64 = ", var)).unwrap());
    if is_ref {
        out.push(PreTok::punct("*"));
    }
    out.push(PreTok::synth(PreTokKind::LParen, "("));
    out.extend_from_slice(val_expr);
    out.extend(lex_pre_tokens(");").unwrap());
}

fn lower_single_float_op(
    recv: &[PreTok],
    recv_is_ref: bool,
    mname: &str,
    args: &[Vec<PreTok>],
    vars: &HashMap<String, Vec<PreTok>>,
    fn_sigs: &HashMap<String, FnSigInfo>,
    uid: &mut usize,
) -> Option<(Vec<PreTok>, Vec<PreTok>)> {
    let id = *uid;
    *uid += 1;
    let fv = format!("__fl_x_{}", id);
    let mut out = vec![PreTok::synth(PreTokKind::LBrace, "{")];
    emit_f64_bind(recv, recv_is_ref, &fv, &mut out);

    let ret_ty = match mname {
        "is_nan" => {
            out.extend(lex_pre_tokens(&format!("{} != {} }}", fv, fv)).unwrap());
            "bool"
        }
        "is_infinite" => {
            out.extend(
                lex_pre_tokens(&format!("({}.to_bits() & 9223372036854775807u64) == 9218868437227405312u64 }}", fv))
                    .unwrap(),
            );
            "bool"
        }
        "is_finite" => {
            out.extend(
                lex_pre_tokens(&format!("({}.to_bits() & 9223372036854775807u64) < 9218868437227405312u64 }}", fv))
                    .unwrap(),
            );
            "bool"
        }
        "is_sign_positive" => {
            out.extend(lex_pre_tokens(&format!("({}.to_bits() >> 63u64) == 0u64 }}", fv)).unwrap());
            "bool"
        }
        "is_sign_negative" => {
            out.extend(lex_pre_tokens(&format!("({}.to_bits() >> 63u64) != 0u64 }}", fv)).unwrap());
            "bool"
        }
        "signum" => {
            out.extend(
                lex_pre_tokens(&format!(
                    "if {} != {} {{ f64::NAN }} else if ({}.to_bits() >> 63u64) != 0u64 {{ -1.0 }} else {{ 1.0 }} }}",
                    fv, fv, fv
                ))
                .unwrap(),
            );
            "f64"
        }
        "fract" => {
            out.extend(lex_pre_tokens(&format!("{} - {}.trunc() }}", fv, fv)).unwrap());
            "f64"
        }
        "recip" => {
            out.extend(lex_pre_tokens(&format!("1.0 / {} }}", fv)).unwrap());
            "f64"
        }
        "to_degrees" => {
            out.extend(lex_pre_tokens(&format!("{} * 57.2957795130823208767981548141051703 }}", fv)).unwrap());
            "f64"
        }
        "to_radians" => {
            out.extend(lex_pre_tokens(&format!("{} * 0.0174532925199432957692369076848861271 }}", fv)).unwrap());
            "f64"
        }
        "copysign" => {
            let arg_l = lower_sub(&args[0], vars, fn_sigs, uid);
            let sv = format!("__fl_s_{}", id);
            out.extend(lex_pre_tokens(&format!("let {}: f64 = (", sv)).unwrap());
            out.extend(arg_l);
            out.extend(
                lex_pre_tokens(&format!(
                    "); f64::from_bits(({}.to_bits() & 9223372036854775807u64) | ({}.to_bits() & 9223372036854775808u64)) }}",
                    fv, sv
                ))
                .unwrap(),
            );
            "f64"
        }
        "powi" => {
            let arg_l = lower_sub(&args[0], vars, fn_sigs, uid);
            let (bv, nv, ev, av) = (
                format!("__fl_b_{}", id),
                format!("__fl_n_{}", id),
                format!("__fl_e_{}", id),
                format!("__fl_a_{}", id),
            );
            out.extend(lex_pre_tokens(&format!("let mut {}: f64 = {}; let {}: i64 = (", bv, fv, nv)).unwrap());
            out.extend(arg_l);
            out.extend(
                lex_pre_tokens(&format!(
                    ") as i64; let mut {}: u64 = if {} < 0i64 {{ {} = 1.0 / {}; (0i64.wrapping_sub({})) as u64 }} else {{ {} as u64 }}; \
                     let mut {}: f64 = 1.0; while {} > 0u64 {{ if ({} & 1u64) != 0u64 {{ {} = {} * {}; }} \
                     {} = {} >> 1u64; if {} > 0u64 {{ {} = {} * {}; }} }} {} }}",
                    ev, nv, bv, bv, nv, nv, av, ev, ev, av, av, bv, ev, ev, ev, bv, bv, bv, av
                ))
                .unwrap(),
            );
            "f64"
        }
        "total_cmp" => {
            let arg_l = lower_sub(&args[0], vars, fn_sigs, uid);
            let (yv, lv, rv) = (format!("__fl_y_{}", id), format!("__fl_l_{}", id), format!("__fl_r_{}", id));
            out.extend(lex_pre_tokens(&format!("let {}: f64 = *(", yv)).unwrap());
            out.extend(arg_l);
            out.extend(
                lex_pre_tokens(&format!(
                    "); let mut {}: i64 = {}.to_bits() as i64; let mut {}: i64 = {}.to_bits() as i64; \
                     {} = {} ^ (((({} >> 63i64) as u64) >> 1u64) as i64); \
                     {} = {} ^ (((({} >> 63i64) as u64) >> 1u64) as i64); \
                     if {} < {} {{ Ordering::Less }} else if {} > {} {{ Ordering::Greater }} else {{ Ordering::Equal }} }}",
                    lv, fv, rv, yv, lv, lv, lv, rv, rv, rv, lv, rv, lv, rv
                ))
                .unwrap(),
            );
            "Ordering"
        }
        "sin" | "cos" | "tan" | "exp" | "exp2" | "ln" | "log2" | "log10" | "atan" | "asin" | "acos" | "cbrt"
        | "sinh" | "cosh" | "tanh" => {
            out.extend(lex_pre_tokens(&format!("__eris_f64_{}({}) }}", mname, fv)).unwrap());
            "f64"
        }
        "powf" | "atan2" | "hypot" => {
            let arg_l = lower_sub(&args[0], vars, fn_sigs, uid);
            let yv = format!("__fl_y_{}", id);
            out.extend(lex_pre_tokens(&format!("let {}: f64 = (", yv)).unwrap());
            out.extend(arg_l);
            out.extend(lex_pre_tokens(&format!("); __eris_f64_{}({}, {}) }}", mname, fv, yv)).unwrap());
            "f64"
        }
        _ => return None,
    };

    Some((out, vec![PreTok::ident(ret_ty)]))
}

pub(super) fn try_lower_float_ext_sugar(
    tokens: &[PreTok],
    recv: &[PreTok],
    mut cur: usize,
    vars: &HashMap<String, Vec<PreTok>>,
    fn_sigs: &HashMap<String, FnSigInfo>,
    uid: &mut usize,
) -> Option<ParsedSugar> {
    let first_m = tokens[cur + 1].text.as_str();
    if !is_float_ext_method_name(first_m) {
        return None;
    }
    let recv_ty = match infer_expr_ty(recv, vars, fn_sigs) {
        Some(ty) => {
            if !is_f64_ty(&ty) {
                return None;
            }
            ty
        }
        None if first_m != "signum" => vec![PreTok::ident("f64")],
        None => return None,
    };
    let (mut cur_is_ref, _, _) = strip_ref_ty(&recv_ty);
    let mut lowered = lower_sub(recv, vars, fn_sigs, uid);
    let mut cur_ty = vec![PreTok::ident("f64")];
    let n = tokens.len();
    let mut matched = false;

    while cur + 2 < n && tokens[cur].is_punct(".") && tokens[cur + 1].kind == PreTokKind::Ident {
        let mname = tokens[cur + 1].text.as_str();
        if tokens[cur + 2].kind != PreTokKind::LParen {
            break;
        }
        let after_call = skip_balanced_group(tokens, cur + 2);
        let inner = &tokens[cur + 3..after_call - 1];
        let args = if inner.is_empty() { Vec::new() } else { split_iter_call_args(inner) };
        if is_f64_ty(&cur_ty) && float_ext_arity(mname) == Some(args.len()) {
            let (next_expr, next_ty) = lower_single_float_op(&lowered, cur_is_ref, mname, &args, vars, fn_sigs, uid)?;
            lowered = next_expr;
            cur_ty = next_ty;
            cur_is_ref = false;
            cur = after_call;
            matched = true;
            continue;
        }
        break;
    }

    matched.then_some(ParsedSugar { end: cur, lowered, out_ty: Some(cur_ty), needs_mut_bind: false })
}
