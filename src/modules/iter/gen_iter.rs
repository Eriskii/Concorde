//! Generator iterator sources (`std::iter::{once, repeat, empty, successors, from_fn}`),
//! `VecDeque` iteration & `.retain()`, and `str::{split_terminator, rsplit_terminator}`.

use std::collections::HashMap;

use super::lower::{PreparedDriver, PreparedLoopKind, emit_prepared_driver_loops, pat_as_str_toks, prepare_driver};
use super::lower_helpers::{
    chain_needs_nested_break_label, emit_closure_eval_block, emit_iter_adapters, emit_iter_pat_bind,
    emit_iter_val_bind, is_simple_lvalue_toks,
};
use super::parse::{parse_iter_closure, parse_opt_turbofish, try_parse_iter_chain};
use super::walk::{desugar_iter_block, desugar_iter_expr};
use super::{IterBaseKind, IterClosure, IterVal, SimpleIterSrc};
use crate::modules::pretok::{Delim, PreTok, PreTokKind, lex_pre_tokens, skip_balanced_group, split_iter_call_args};

/// Try to parse a normalized `std::iter` generator call starting at `tokens[start]`:
/// `__eris_iter_{once, repeat, empty, successors, from_fn}[::<T>](args...)`.
pub(super) fn try_parse_gen_iter_base(tokens: &[PreTok], start: usize) -> Option<(SimpleIterSrc, usize)> {
    let n = tokens.len();
    if start >= n || tokens[start].kind != PreTokKind::Ident {
        return None;
    }
    let kind = match tokens[start].text.as_str() {
        "__eris_iter_once" => IterBaseKind::Once,
        "__eris_iter_repeat" => IterBaseKind::Repeat,
        "__eris_iter_repeat_n" => IterBaseKind::RepeatN,
        "__eris_iter_empty" => IterBaseKind::Empty,
        "__eris_iter_successors" => IterBaseKind::Successors,
        "__eris_iter_from_fn" => IterBaseKind::FromFn,
        _ => return None,
    };
    let (tf, after_tf) = parse_opt_turbofish(tokens, start + 1);
    if after_tf >= n || tokens[after_tf].kind != PreTokKind::LParen {
        return None;
    }
    let after_call = skip_balanced_group(tokens, after_tf);
    let inner = &tokens[after_tf + 1..after_call - 1];
    let args = if inner.is_empty() { Vec::new() } else { split_iter_call_args(inner) };
    let expected = match kind {
        IterBaseKind::Empty => 0,
        IterBaseKind::Once | IterBaseKind::Repeat | IterBaseKind::FromFn => 1,
        IterBaseKind::RepeatN | IterBaseKind::Successors => 2,
        _ => unreachable!(),
    };
    if args.len() != expected {
        return None;
    }
    if kind == IterBaseKind::FromFn && parse_iter_closure(&args[0]).is_none_or(|c| !c.params.is_empty()) {
        return None;
    }
    if kind == IterBaseKind::Successors && parse_iter_closure(&args[1]).is_none_or(|c| c.params.len() != 1) {
        return None;
    }
    let extra_arg = if kind == IterBaseKind::Empty { tf } else { (!inner.is_empty()).then(|| inner.to_vec()) };
    let src = SimpleIterSrc {
        source_toks: tokens[start..after_call].to_vec(),
        kind,
        recv_toks: Vec::new(),
        is_rev: false,
        is_copied: false,
        range_parts: None,
        extra_arg,
    };
    Some((src, after_call))
}

/// Infer default element type tokens for generator sources (`Once`, `Repeat`, `Empty`).
pub(super) fn gen_default_elem_ty(src: &SimpleIterSrc) -> Option<Vec<PreTok>> {
    match src.kind {
        IterBaseKind::Empty => Some(src.extra_arg.clone().unwrap_or_else(|| vec![PreTok::ident("i64")])),
        IterBaseKind::Once | IterBaseKind::Repeat | IterBaseKind::RepeatN => {
            let raw = src.extra_arg.as_deref()?;
            let parts;
            let arg = if src.kind == IterBaseKind::RepeatN {
                parts = split_iter_call_args(raw);
                parts.first()?.as_slice()
            } else {
                raw
            };
            if arg.len() == 1 {
                let t = &arg[0];
                if t.kind == PreTokKind::String {
                    return lex_pre_tokens(if t.text.starts_with("b\"") { "&[u8]" } else { "&str" }).ok();
                }
                if t.kind == PreTokKind::Char {
                    return Some(vec![PreTok::ident(if t.text.starts_with("b'") { "u8" } else { "char" })]);
                }
                if t.is_ident("true") || t.is_ident("false") {
                    return Some(vec![PreTok::ident("bool")]);
                }
                if t.kind == PreTokKind::Int {
                    let s = t.text.as_str();
                    for suf in ["u8", "u32", "u64", "usize", "i32", "i64", "isize", "f64", "f32"] {
                        if s.ends_with(suf) {
                            return Some(vec![PreTok::ident(if suf == "f32" { "f64" } else { suf })]);
                        }
                    }
                    if s.contains('.') {
                        return Some(vec![PreTok::ident("f64")]);
                    }
                }
            }
            Some(vec![PreTok::ident("i64")])
        }
        _ => None,
    }
}

/// Lower generator sources, `VecDequeIter`, and `SplitTerminator`/`RSplitTerminator` into `PreparedDriver`.
pub(super) fn try_prepare_gen_driver(
    src: &SimpleIterSrc,
    init_var: String,
    outer_lbl: Option<String>,
    uid: &mut usize,
    pre: &mut Vec<PreTok>,
) -> Option<PreparedDriver> {
    match src.kind {
        IterBaseKind::Once => {
            let id = *uid;
            *uid += 1;
            let idx_var = format!("__it_oi_{}", id);
            let mut body_head = lex_pre_tokens(&format!("let {} = (", init_var)).unwrap();
            body_head.extend_from_slice(src.extra_arg.as_deref().unwrap_or(&[]));
            body_head.extend(lex_pre_tokens(");").unwrap());
            Some(PreparedDriver {
                init_val: IterVal::Var(init_var, false),
                break_lbl: outer_lbl.clone(),
                loop_kind: PreparedLoopKind::SingleFor {
                    init_var: idx_var,
                    source_toks: lex_pre_tokens("(0usize..1usize)").unwrap(),
                    body_head,
                    outer_lbl,
                },
            })
        }
        IterBaseKind::Repeat => {
            let id = *uid;
            *uid += 1;
            let val_var = format!("__it_rv_{}", id);
            pre.extend(lex_pre_tokens(&format!("let {} = (", val_var)).unwrap());
            pre.extend_from_slice(src.extra_arg.as_deref().unwrap_or(&[]));
            pre.extend(lex_pre_tokens(");").unwrap());
            let body_head = lex_pre_tokens(&format!("let {} = {}.clone();", init_var, val_var)).unwrap();
            Some(PreparedDriver {
                init_val: IterVal::Var(init_var, false),
                break_lbl: outer_lbl.clone(),
                loop_kind: PreparedLoopKind::ZipCharWhile { cond: vec![PreTok::ident("true")], body_head, outer_lbl },
            })
        }
        IterBaseKind::RepeatN => {
            let id = *uid;
            *uid += 1;
            let parts = split_iter_call_args(src.extra_arg.as_deref().unwrap_or(&[]));
            let val_e = parts.first()?;
            let cnt_e = parts.get(1)?;
            let (val_v, cnt_v, idx_v) =
                (format!("__it_rnv_{}", id), format!("__it_rnc_{}", id), format!("__it_rni_{}", id));
            pre.extend(lex_pre_tokens(&format!("let {} = (", val_v)).unwrap());
            pre.extend_from_slice(val_e);
            pre.extend(lex_pre_tokens(&format!("); let {}: usize = (", cnt_v)).unwrap());
            pre.extend_from_slice(cnt_e);
            pre.extend(lex_pre_tokens(") as usize;").unwrap());
            let body_head = lex_pre_tokens(&format!("let {} = {}.clone();", init_var, val_v)).unwrap();
            Some(PreparedDriver {
                init_val: IterVal::Var(init_var, false),
                break_lbl: outer_lbl.clone(),
                loop_kind: PreparedLoopKind::SingleFor {
                    init_var: idx_v,
                    source_toks: lex_pre_tokens(&format!("(0usize..{})", cnt_v)).unwrap(),
                    body_head,
                    outer_lbl,
                },
            })
        }
        IterBaseKind::Empty => {
            let id = *uid;
            *uid += 1;
            let opt_var = format!("__it_eo_{}", id);
            let ty_toks = src.extra_arg.clone().unwrap_or_else(|| vec![PreTok::ident("i64")]);
            let mut body_head = lex_pre_tokens(&format!("let {}: Option<", opt_var)).unwrap();
            body_head.extend(ty_toks.iter().cloned());
            body_head.extend(lex_pre_tokens("> = Option::<").unwrap());
            body_head.extend(ty_toks);
            body_head.extend(lex_pre_tokens(&format!(">::None; let {} = {}.unwrap();", init_var, opt_var)).unwrap());
            Some(PreparedDriver {
                init_val: IterVal::Var(init_var, false),
                break_lbl: outer_lbl.clone(),
                loop_kind: PreparedLoopKind::ZipCharWhile { cond: vec![PreTok::ident("false")], body_head, outer_lbl },
            })
        }
        IterBaseKind::Successors => {
            let id = *uid;
            *uid += 1;
            let parts = split_iter_call_args(src.extra_arg.as_deref().unwrap_or(&[]));
            let first = parts.first()?;
            let cl = parse_iter_closure(parts.get(1)?)?;
            let (cur_v, sv, sr) = (format!("__it_sc_{}", id), format!("__it_sv_{}", id), format!("__it_sr_{}", id));
            pre.extend(lex_pre_tokens(&format!("let mut {} = (", cur_v)).unwrap());
            pre.extend_from_slice(first);
            pre.extend(lex_pre_tokens(");").unwrap());
            let mut body_head = lex_pre_tokens(&format!(
                "let {} = match {} {{ Some({}) => {{ {} = {{ let {} = &{};",
                init_var, cur_v, sv, cur_v, sr, sv
            ))
            .unwrap();
            emit_iter_pat_bind(&cl.params[0], &sr, None, false, &mut body_head);
            emit_closure_eval_block(&cl.body, &mut body_head);
            body_head.extend(lex_pre_tokens(&format!("}}; {} }}, None => {{ break; }} }};", sv)).unwrap());
            Some(PreparedDriver {
                init_val: IterVal::Var(init_var, false),
                break_lbl: outer_lbl.clone(),
                loop_kind: PreparedLoopKind::ZipCharWhile { cond: vec![PreTok::ident("true")], body_head, outer_lbl },
            })
        }
        IterBaseKind::FromFn => {
            let id = *uid;
            *uid += 1;
            let cl = parse_iter_closure(src.extra_arg.as_deref().unwrap_or(&[]))?;
            let (opt_v, fv) = (format!("__it_fo_{}", id), format!("__it_fv_{}", id));
            let mut body_head = lex_pre_tokens(&format!("let {} = {{", opt_v)).unwrap();
            emit_closure_eval_block(&cl.body, &mut body_head);
            body_head.extend(
                lex_pre_tokens(&format!(
                    "}}; let {} = match {} {{ Some({}) => {}, None => {{ break; }} }};",
                    init_var, opt_v, fv, fv
                ))
                .unwrap(),
            );
            Some(PreparedDriver {
                init_val: IterVal::Var(init_var, false),
                break_lbl: outer_lbl.clone(),
                loop_kind: PreparedLoopKind::ZipCharWhile { cond: vec![PreTok::ident("true")], body_head, outer_lbl },
            })
        }
        IterBaseKind::VecDequeIter => {
            let id = *uid;
            *uid += 1;
            let idx_var = format!("__it_vdi_{}", id);
            let mut src_toks = lex_pre_tokens("(0usize..").unwrap();
            src_toks.extend(src.recv_toks.iter().cloned());
            src_toks.extend(lex_pre_tokens(".len())").unwrap());
            if src.is_rev {
                src_toks.extend(lex_pre_tokens(".rev()").unwrap());
            }
            let mut body_head = lex_pre_tokens(&format!("let {} = ", init_var)).unwrap();
            body_head.extend(src.recv_toks.iter().cloned());
            body_head.extend(lex_pre_tokens(&format!(".__eris_ref_at({});", idx_var)).unwrap());
            Some(PreparedDriver {
                init_val: IterVal::Var(init_var, true),
                break_lbl: outer_lbl.clone(),
                loop_kind: PreparedLoopKind::SingleFor {
                    init_var: idx_var,
                    source_toks: src_toks,
                    body_head,
                    outer_lbl,
                },
            })
        }
        IterBaseKind::SplitTerminator | IterBaseKind::RSplitTerminator => {
            let is_rev_st = src.kind == IterBaseKind::RSplitTerminator;
            let id = *uid;
            *uid += 1;
            let (raw_v, pat_v, done_v, rem_v, lead_v, pos_v, end_v, b_v, step_v, p_v, hd_v, tl_v, tr_v) = (
                format!("__it_st_r_{}", id),
                format!("__it_st_p_{}", id),
                format!("__it_st_d_{}", id),
                format!("__it_st_m_{}", id),
                format!("__it_st_l_{}", id),
                format!("__it_st_o_{}", id),
                format!("__it_st_e_{}", id),
                format!("__it_st_b_{}", id),
                format!("__it_st_k_{}", id),
                format!("__it_st_q_{}", id),
                format!("__it_st_h_{}", id),
                format!("__it_st_t_{}", id),
                format!("__it_st_s_{}", id),
            );
            let pat_toks = pat_as_str_toks(src.extra_arg.as_deref().unwrap_or(&[]));
            pre.extend(lex_pre_tokens(&format!("let {}: &str = (", raw_v)).unwrap());
            pre.extend(src.recv_toks.iter().cloned());
            pre.extend(lex_pre_tokens(&format!(").as_str(); let {}: &str = ", pat_v)).unwrap());
            pre.extend(pat_toks);
            pre.extend(
                lex_pre_tokens(&format!(
                    "; let mut {}: bool = {}.is_empty() && !{}.is_empty(); \
                     let mut {}: &str = if {} || {}.is_empty() {{ {} }} else {{ match {}.strip_suffix({}) {{ Some({}) => {}, None => {} }} }}; \
                     let mut {}: bool = false; let mut {}: usize = 0usize; let mut {}: usize = {}.len();",
                    done_v, raw_v, pat_v,
                    rem_v, done_v, pat_v, raw_v, raw_v, pat_v, tr_v, tr_v, raw_v,
                    lead_v, pos_v, end_v, raw_v
                ))
                .unwrap(),
            );
            let split_fn = if is_rev_st { "rsplit_once" } else { "split_once" };
            let (next_rem, yield_v) = if is_rev_st { (&hd_v, &tl_v) } else { (&tl_v, &hd_v) };
            let empty_pat_branch = if is_rev_st {
                format!(
                    "if {} == 0usize {{ {} = true; \"\" }} else {{ \
                         let mut {}: usize = {} - 1usize; \
                         while {} > 0usize && ({}.as_bytes()[{}] & 192u8) == 128u8 {{ {} -= 1usize; }} \
                         let {} = &{}[{}..{}]; {} = {}; {} \
                     }}",
                    end_v,
                    done_v,
                    pos_v,
                    end_v,
                    pos_v,
                    raw_v,
                    pos_v,
                    pos_v,
                    tr_v,
                    raw_v,
                    pos_v,
                    end_v,
                    end_v,
                    pos_v,
                    tr_v
                )
            } else {
                format!(
                    "if !{} {{ {} = true; if {} >= {}.len() {{ {} = true; }} \"\" }} else {{ \
                         let {}: u8 = {}.as_bytes()[{}]; \
                         let {}: usize = if {} < 128u8 {{ 1usize }} else if {} < 224u8 {{ 2usize }} else if {} < 240u8 {{ 3usize }} else {{ 4usize }}; \
                         let {} = &{}[{}..{} + {}]; {} += {}; if {} >= {}.len() {{ {} = true; }} {} \
                     }}",
                    lead_v,
                    lead_v,
                    pos_v,
                    raw_v,
                    done_v,
                    b_v,
                    raw_v,
                    pos_v,
                    step_v,
                    b_v,
                    b_v,
                    b_v,
                    tr_v,
                    raw_v,
                    pos_v,
                    pos_v,
                    step_v,
                    pos_v,
                    step_v,
                    pos_v,
                    raw_v,
                    done_v,
                    tr_v
                )
            };
            let body_head = lex_pre_tokens(&format!(
                "let {}: &str = if {}.is_empty() {{ {} }} else {{ \
                     match {}.{}({}) {{ Some({}) => {{ let ({}, {}) = {}; {} = {}; {} }}, None => {{ {} = true; {} }} }} \
                 }};",
                init_var, pat_v, empty_pat_branch,
                rem_v, split_fn, pat_v, p_v, hd_v, tl_v, p_v, rem_v, next_rem, yield_v, done_v, rem_v
            ))
            .unwrap();
            Some(PreparedDriver {
                init_val: IterVal::Var(init_var, false),
                break_lbl: outer_lbl.clone(),
                loop_kind: PreparedLoopKind::ZipCharWhile {
                    cond: lex_pre_tokens(&format!("!{}", done_v)).unwrap(),
                    body_head,
                    outer_lbl,
                },
            })
        }
        IterBaseKind::StrSplitInclusive => {
            let id = *uid;
            *uid += 1;
            let (raw_v, pat_v, done_v, rem_v, lead_v, pos_v, b_v, step_v, idx_v, end_v, sl_v) = (
                format!("__it_si_r_{}", id),
                format!("__it_si_p_{}", id),
                format!("__it_si_d_{}", id),
                format!("__it_si_m_{}", id),
                format!("__it_si_l_{}", id),
                format!("__it_si_o_{}", id),
                format!("__it_si_b_{}", id),
                format!("__it_si_k_{}", id),
                format!("__it_si_i_{}", id),
                format!("__it_si_e_{}", id),
                format!("__it_si_s_{}", id),
            );
            let pat_toks = pat_as_str_toks(src.extra_arg.as_deref().unwrap_or(&[]));
            pre.extend(lex_pre_tokens(&format!("let {}: &str = (", raw_v)).unwrap());
            pre.extend(src.recv_toks.iter().cloned());
            pre.extend(lex_pre_tokens(&format!(").as_str(); let {}: &str = (", pat_v)).unwrap());
            pre.extend(pat_toks);
            pre.extend(
                lex_pre_tokens(&format!(
                    ").as_str(); let mut {}: bool = {}.is_empty() && !{}.is_empty(); \
                     let mut {}: &str = {}; let mut {}: bool = false; let mut {}: usize = 0usize;",
                    done_v, raw_v, pat_v, rem_v, raw_v, lead_v, pos_v
                ))
                .unwrap(),
            );
            let body_head = lex_pre_tokens(&format!(
                "let {}: &str = if {}.is_empty() {{ \
                     if !{} {{ {} = true; if {} >= {}.len() {{ {} = true; }} \"\" }} else {{ \
                         let {}: u8 = {}.as_bytes()[{}]; \
                         let {}: usize = if {} < 128u8 {{ 1usize }} else if {} < 224u8 {{ 2usize }} else if {} < 240u8 {{ 3usize }} else {{ 4usize }}; \
                         let {} = &{}[{}..{} + {}]; {} += {}; if {} >= {}.len() {{ {} = true; }} {} \
                     }} \
                 }} else {{ \
                     match {}.find({}) {{ \
                         Some({}) => {{ \
                             let {}: usize = {} + {}.len(); \
                             let {} = &{}[0usize..{}]; \
                             {} = &{}[{}..{}.len()]; \
                             if {}.is_empty() {{ {} = true; }} \
                             {} \
                         }}, \
                         None => {{ {} = true; {} }} \
                     }} \
                 }};",
                init_var, pat_v,
                lead_v, lead_v, pos_v, raw_v, done_v,
                b_v, raw_v, pos_v,
                step_v, b_v, b_v, b_v,
                sl_v, raw_v, pos_v, pos_v, step_v, pos_v, step_v, pos_v, raw_v, done_v, sl_v,
                rem_v, pat_v,
                idx_v,
                end_v, idx_v, pat_v,
                sl_v, rem_v, end_v,
                rem_v, rem_v, end_v, rem_v,
                rem_v, done_v,
                sl_v,
                done_v, rem_v
            ))
            .unwrap();
            Some(PreparedDriver {
                init_val: IterVal::Var(init_var, false),
                break_lbl: outer_lbl.clone(),
                loop_kind: PreparedLoopKind::ZipCharWhile {
                    cond: lex_pre_tokens(&format!("!{}", done_v)).unwrap(),
                    body_head,
                    outer_lbl,
                },
            })
        }
        IterBaseKind::SplitAsciiWhitespace => {
            let id = *uid;
            *uid += 1;
            let (s_v, n_v, i_v, st_v, b_v) = (
                format!("__it_aw_s_{}", id),
                format!("__it_aw_n_{}", id),
                format!("__it_aw_i_{}", id),
                format!("__it_aw_t_{}", id),
                format!("__it_aw_b_{}", id),
            );
            let skip_ws = format!(
                "while {} < {} {{ let {}: u8 = {}.as_bytes()[{}]; \
                 if {} == 9u8 || {} == 10u8 || {} == 12u8 || {} == 13u8 || {} == 32u8 {{ {} += 1usize; }} else {{ break; }} }}",
                i_v, n_v, b_v, s_v, i_v, b_v, b_v, b_v, b_v, b_v, i_v
            );
            pre.extend(lex_pre_tokens(&format!("let {}: &str = (", s_v)).unwrap());
            pre.extend(src.recv_toks.iter().cloned());
            pre.extend(
                lex_pre_tokens(&format!(
                    ").as_str(); let {}: usize = {}.len(); let mut {}: usize = 0usize; {}",
                    n_v, s_v, i_v, skip_ws
                ))
                .unwrap(),
            );
            let body_head = lex_pre_tokens(&format!(
                "let {}: usize = {}; \
                 while {} < {} {{ let {}: u8 = {}.as_bytes()[{}]; \
                 if {} == 9u8 || {} == 10u8 || {} == 12u8 || {} == 13u8 || {} == 32u8 {{ break; }} {} += 1usize; }} \
                 let {}: &str = &{}[{}..{}]; {}",
                st_v, i_v, i_v, n_v, b_v, s_v, i_v, b_v, b_v, b_v, b_v, b_v, i_v, init_var, s_v, st_v, i_v, skip_ws
            ))
            .unwrap();
            Some(PreparedDriver {
                init_val: IterVal::Var(init_var, false),
                break_lbl: outer_lbl.clone(),
                loop_kind: PreparedLoopKind::ZipCharWhile {
                    cond: lex_pre_tokens(&format!("{} < {}", i_v, n_v)).unwrap(),
                    body_head,
                    outer_lbl,
                },
            })
        }
        _ => None,
    }
}

/// Prepare a generator/VecDeque source inside `IterDriver::Chain`, returning `(src_for, head, is_ref)`.
pub(super) fn try_prepare_chain_gen_src(
    s: &SimpleIterSrc,
    si: usize,
    init_var: &str,
    uid: usize,
    pre: &mut Vec<PreTok>,
) -> Option<(Vec<PreTok>, Vec<PreTok>, bool)> {
    match s.kind {
        IterBaseKind::Once => {
            let idx_v = format!("__it_coi_{}_{}", si, uid);
            let src_for = lex_pre_tokens(&format!("{} in (0usize..1usize)", idx_v)).unwrap();
            let mut head = lex_pre_tokens(&format!("let {} = (", init_var)).unwrap();
            head.extend_from_slice(s.extra_arg.as_deref().unwrap_or(&[]));
            head.extend(lex_pre_tokens(");").unwrap());
            Some((src_for, head, false))
        }
        IterBaseKind::RepeatN => {
            let parts = split_iter_call_args(s.extra_arg.as_deref().unwrap_or(&[]));
            let val_e = parts.first()?;
            let cnt_e = parts.get(1)?;
            let (val_v, cnt_v, idx_v) = (
                format!("__it_crnv_{}_{}", si, uid),
                format!("__it_crnc_{}_{}", si, uid),
                format!("__it_crni_{}_{}", si, uid),
            );
            pre.extend(lex_pre_tokens(&format!("let {} = (", val_v)).unwrap());
            pre.extend_from_slice(val_e);
            pre.extend(lex_pre_tokens(&format!("); let {}: usize = (", cnt_v)).unwrap());
            pre.extend_from_slice(cnt_e);
            pre.extend(lex_pre_tokens(") as usize;").unwrap());
            let src_for = lex_pre_tokens(&format!("{} in (0usize..{})", idx_v, cnt_v)).unwrap();
            let head = lex_pre_tokens(&format!("let {} = {}.clone();", init_var, val_v)).unwrap();
            Some((src_for, head, false))
        }
        IterBaseKind::Empty => {
            let idx_v = format!("__it_cei_{}_{}", si, uid);
            let opt_v = format!("__it_ceo_{}_{}", si, uid);
            let ty_toks = s.extra_arg.clone().unwrap_or_else(|| vec![PreTok::ident("i64")]);
            let src_for = lex_pre_tokens(&format!("{} in (0usize..0usize)", idx_v)).unwrap();
            let mut head = lex_pre_tokens(&format!("let {}: Option<", opt_v)).unwrap();
            head.extend(ty_toks.iter().cloned());
            head.extend(lex_pre_tokens("> = Option::<").unwrap());
            head.extend(ty_toks);
            head.extend(lex_pre_tokens(&format!(">::None; let {} = {}.unwrap();", init_var, opt_v)).unwrap());
            Some((src_for, head, false))
        }
        IterBaseKind::VecDequeIter => {
            let idx_v = format!("__it_cvdi_{}_{}", si, uid);
            let mut src_for = lex_pre_tokens(&format!("{} in (0usize..", idx_v)).unwrap();
            src_for.extend(s.recv_toks.iter().cloned());
            src_for.extend(lex_pre_tokens(".len())").unwrap());
            if s.is_rev {
                src_for.extend(lex_pre_tokens(".rev()").unwrap());
            }
            let mut head = lex_pre_tokens(&format!("let {} = ", init_var)).unwrap();
            head.extend(s.recv_toks.iter().cloned());
            head.extend(lex_pre_tokens(&format!(".__eris_ref_at({});", idx_v)).unwrap());
            Some((src_for, head, true))
        }
        _ => None,
    }
}

/// Lower `VecDeque::retain(|&x| pred)` using in-place ring-buffer compaction & `&mut` Polonius check.
pub(super) fn desugar_vecdeque_retain(recv: &[PreTok], cl: &IterClosure, id: usize) -> Vec<PreTok> {
    let (len_v, w_v, r_v, er, keep_v) = (
        format!("__ret_vdl_{}", id),
        format!("__ret_vdw_{}", id),
        format!("__ret_vdr_{}", id),
        format!("__ret_vde_{}", id),
        format!("__ret_vdk_{}", id),
    );
    let mut out = lex_pre_tokens(&format!("{{ let {}: usize = ", len_v)).unwrap();
    out.extend_from_slice(recv);
    out.extend(
        lex_pre_tokens(&format!(
            ".len(); let mut {}: usize = 0usize; for {} in 0usize..{} {{ let {}: bool = {{ let {} = ",
            w_v, r_v, len_v, keep_v, er
        ))
        .unwrap(),
    );
    out.extend_from_slice(recv);
    out.extend(lex_pre_tokens(&format!(".__eris_ref_at({});", r_v)).unwrap());
    emit_iter_val_bind(&cl.params[0], &IterVal::Var(er, true), false, &mut out);
    emit_closure_eval_block(&cl.body, &mut out);
    out.extend(lex_pre_tokens(&format!("}}; if {} {{ if {} != {} {{ ", keep_v, w_v, r_v)).unwrap());
    out.extend_from_slice(recv);
    out.extend(lex_pre_tokens(&format!(".__eris_copy_slot({}, {}); }} {} += 1usize; }} }} ", w_v, r_v, w_v)).unwrap());
    out.extend_from_slice(recv);
    out.extend(lex_pre_tokens(&format!(".__eris_set_len({}); }}", w_v)).unwrap());
    out
}

/// Lower `<recv>.extend(<iter_arg>)` for `Vec`, `String`, `VecDeque`, `HashSet`, `BTreeSet`,
/// `HashMap`, and `BTreeMap` into zero-overhead native loops + type-aware push/insert helpers.
pub(super) fn try_desugar_col_extend(
    stmt: &[PreTok],
    uid: &mut usize,
    col_kinds: &HashMap<String, &'static str>,
) -> Option<Vec<PreTok>> {
    let n = stmt.len();
    if n < 6 || stmt[n - 1].kind != PreTokKind::RParen {
        return None;
    }
    let mut d = 0usize;
    let mut lp = None;
    for idx in (0..n).rev() {
        if matches!(stmt[idx].kind, PreTokKind::RParen | PreTokKind::RBracket | PreTokKind::RBrace) {
            d += 1;
        } else if Delim::from_open(stmt[idx].kind).is_some() {
            d = d.saturating_sub(1);
            if d == 0 {
                lp = Some(idx);
                break;
            }
        }
    }
    let lp = lp?;
    if lp < 2 || !stmt[lp - 2].is_punct(".") || !stmt[lp - 1].is_ident("extend") {
        return None;
    }
    let recv = &stmt[..lp - 2];
    if !is_simple_lvalue_toks(recv) {
        return None;
    }
    let parts = split_iter_call_args(&stmt[lp + 1..n - 1]);
    if parts.len() != 1 || parts[0].is_empty() {
        return None;
    }
    let raw_arg = &parts[0];
    let iter_arg: Vec<PreTok> = if raw_arg.len() == 1
        && raw_arg[0].kind == PreTokKind::Ident
        && matches!(
            col_kinds.get(&raw_arg[0].text).copied(),
            Some("HashMap" | "BTreeMap" | "HashSet" | "BTreeSet" | "VecDeque")
        ) {
        let mut t = vec![raw_arg[0].clone()];
        t.extend(lex_pre_tokens(".iter()").unwrap());
        t
    } else if raw_arg.len() == 2
        && raw_arg[0].is_punct("&")
        && raw_arg[1].kind == PreTokKind::Ident
        && matches!(
            col_kinds.get(&raw_arg[1].text).copied(),
            Some("HashMap" | "BTreeMap" | "HashSet" | "BTreeSet" | "VecDeque")
        )
    {
        let mut t = vec![raw_arg[1].clone()];
        t.extend(lex_pre_tokens(".iter()").unwrap());
        t
    } else {
        raw_arg.clone()
    };

    let ck =
        if recv.len() == 1 && recv[0].kind == PreTokKind::Ident { col_kinds.get(&recv[0].text).copied() } else { None };
    let is_map = matches!(ck, Some("HashMap" | "BTreeMap"));
    let is_str = ck == Some("String");

    if let Some(chain) = try_parse_iter_chain(&iter_arg, 0, false, col_kinds)
        && chain.end == iter_arg.len()
    {
        let mut pre = Vec::new();
        let mut ad_body = Vec::new();
        let needs_lbl = chain_needs_nested_break_label(&chain);
        let prep = prepare_driver(&chain.driver, None, needs_lbl, col_kinds, uid, &mut pre);
        let break_lbl = prep.break_lbl.as_deref();
        let (cur_val, was_mapped, open_nested) =
            emit_iter_adapters(&chain, prep.init_val, break_lbl, uid, &mut pre, &mut ad_body);
        let mut full_body = ad_body;
        if is_map {
            if let IterVal::Pair(lhs, rhs) = &cur_val {
                full_body.extend(lex_pre_tokens("__eris_map_ext_insert(").unwrap());
                full_body.extend_from_slice(recv);
                full_body.push(PreTok::punct(","));
                full_body.extend(lhs.materialize_expr());
                full_body.push(PreTok::punct(","));
                full_body.extend(rhs.materialize_expr());
                full_body.extend(
                    lex_pre_tokens(&format!(", {}, {});", usize::from(lhs.is_ref()), usize::from(rhs.is_ref())))
                        .unwrap(),
                );
            } else {
                let id = *uid;
                *uid += 1;
                let (kv, vv) = (format!("__ex_k_{}", id), format!("__ex_v_{}", id));
                full_body.extend(lex_pre_tokens(&format!("let ({}, {}) = ", kv, vv)).unwrap());
                if cur_val.is_ref() {
                    full_body.push(PreTok::punct("*"));
                }
                full_body.extend(cur_val.materialize_expr());
                full_body.extend(lex_pre_tokens("; __eris_map_ext_insert(").unwrap());
                full_body.extend_from_slice(recv);
                full_body.extend(lex_pre_tokens(&format!(", {}, {}, 0, 0);", kv, vv)).unwrap());
            }
        } else if is_str
            && !was_mapped
            && matches!(
                chain.driver.base_kind(),
                IterBaseKind::Lines
                    | IterBaseKind::SplitWhitespace
                    | IterBaseKind::Split
                    | IterBaseKind::RSplit
                    | IterBaseKind::SplitN
                    | IterBaseKind::RSplitN
                    | IterBaseKind::SplitTerminator
                    | IterBaseKind::RSplitTerminator
                    | IterBaseKind::StrSplitInclusive
                    | IterBaseKind::SplitAsciiWhitespace
            )
        {
            full_body.extend_from_slice(recv);
            full_body.extend(lex_pre_tokens(".push_str(").unwrap());
            full_body.extend(cur_val.materialize_expr());
            full_body.extend(lex_pre_tokens(");").unwrap());
        } else {
            full_body.extend(lex_pre_tokens("__eris_col_ext_push(").unwrap());
            full_body.extend_from_slice(recv);
            full_body.push(PreTok::punct(","));
            full_body.extend(cur_val.materialize_expr());
            full_body.extend(lex_pre_tokens(&format!(", {});", usize::from(cur_val.is_ref()))).unwrap());
        }
        for _ in 0..open_nested {
            full_body.push(PreTok::synth(PreTokKind::RBrace, "}"));
        }
        let full_body = desugar_iter_block(&full_body, uid, col_kinds);
        let mut out = vec![PreTok::synth(PreTokKind::LBrace, "{")];
        out.extend(pre);
        emit_prepared_driver_loops(prep.loop_kind, &[], full_body, &mut out);
        out.push(PreTok::synth(PreTokKind::RBrace, "}"));
        return Some(out);
    }

    let id = *uid;
    *uid += 1;
    let m = iter_arg.len();
    let ends_with_iter = m >= 4
        && iter_arg[m - 4].is_punct(".")
        && iter_arg[m - 3].is_ident("iter")
        && iter_arg[m - 2].kind == PreTokKind::LParen
        && iter_arg[m - 1].kind == PreTokKind::RParen;
    let is_ref_native =
        ends_with_iter || (m == 2 && iter_arg[0].is_punct("&") && iter_arg[1].kind == PreTokKind::Ident);
    let mut synth = Vec::new();
    if is_map {
        let (kv, vv) = (format!("__ex_k_{}", id), format!("__ex_v_{}", id));
        let pat_prefix = if is_ref_native { "for &(" } else { "for (" };
        synth.extend(lex_pre_tokens(&format!("{}{}, {}) in ", pat_prefix, kv, vv)).unwrap());
        synth.extend(iter_arg);
        synth.extend(lex_pre_tokens(" { __eris_map_ext_insert(").unwrap());
        synth.extend_from_slice(recv);
        synth.extend(lex_pre_tokens(&format!(", {}, {}, 0, 0); }}", kv, vv)).unwrap());
    } else {
        let vv = format!("__ex_v_{}", id);
        synth.extend(lex_pre_tokens(&format!("for {} in ", vv)).unwrap());
        synth.extend(iter_arg);
        synth.extend(lex_pre_tokens(" { __eris_col_ext_push(").unwrap());
        synth.extend_from_slice(recv);
        synth.extend(lex_pre_tokens(&format!(", {}, {}); }}", vv, usize::from(is_ref_native))).unwrap());
    }
    let mut out = vec![PreTok::synth(PreTokKind::LBrace, "{")];
    out.extend(desugar_iter_block(&synth, uid, col_kinds));
    out.push(PreTok::synth(PreTokKind::RBrace, "}"));
    Some(out)
}

/// Desugar the arms inside a `match scrut { arm1, arm2, ... }` body without hoisting
/// iterator temporaries across `pat =>` boundaries.
pub(super) fn desugar_iter_match_arms(
    arms: &[PreTok],
    uid: &mut usize,
    col_kinds: &HashMap<String, &'static str>,
) -> Vec<PreTok> {
    let mut out = Vec::with_capacity(arms.len());
    let n = arms.len();
    let mut m = 0usize;
    while m < n {
        let mut d = 0usize;
        let mut arrow = None;
        let mut p = m;
        while p < n {
            if Delim::from_open(arms[p].kind).is_some() {
                d += 1;
            } else if matches!(arms[p].kind, PreTokKind::RParen | PreTokKind::RBracket | PreTokKind::RBrace) {
                d = d.saturating_sub(1);
            } else if d == 0 && arms[p].is_punct("=>") {
                arrow = Some(p);
                break;
            }
            p += 1;
        }
        let Some(ap) = arrow else {
            out.extend_from_slice(&arms[m..]);
            break;
        };
        out.extend_from_slice(&arms[m..=ap]);
        let body_start = ap + 1;
        if body_start >= n {
            break;
        }
        if arms[body_start].kind == PreTokKind::LBrace {
            let aend = skip_balanced_group(arms, body_start);
            out.push(arms[body_start].clone());
            out.extend(desugar_iter_block(&arms[body_start + 1..aend - 1], uid, col_kinds));
            out.push(arms[aend - 1].clone());
            m = aend;
            if m < n && arms[m].is_punct(",") {
                out.push(arms[m].clone());
                m += 1;
            }
        } else {
            let mut aend = body_start;
            let mut ad = 0usize;
            while aend < n {
                if Delim::from_open(arms[aend].kind).is_some() {
                    ad += 1;
                } else if matches!(arms[aend].kind, PreTokKind::RParen | PreTokKind::RBracket | PreTokKind::RBrace) {
                    ad = ad.saturating_sub(1);
                } else if ad == 0 && arms[aend].is_punct(",") {
                    break;
                }
                aend += 1;
            }
            let mut arm_hoisted = Vec::new();
            let arm_expr = desugar_iter_expr(&arms[body_start..aend], &mut arm_hoisted, uid, col_kinds);
            if arm_hoisted.is_empty() {
                out.extend(arm_expr);
            } else {
                out.push(PreTok::synth(PreTokKind::LBrace, "{"));
                out.extend(arm_hoisted);
                out.extend(arm_expr);
                out.push(PreTok::synth(PreTokKind::RBrace, "}"));
            }
            m = aend;
            if m < n && arms[m].is_punct(",") {
                out.push(arms[m].clone());
                m += 1;
            }
        }
    }
    out
}
