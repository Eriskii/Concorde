//! Terminal consumer lowering (`sum`, `product`, `count`, `any`, `all`, `position`, `rposition`,
//! `find`, `rfind`, `find_map`, `fold`, `reduce`, `partition`, `unzip`, `for_each`, `collect`,
//! `min`, `max`, `min_by_key`, `max_by_key`, `nth`, `last`).

use std::collections::HashMap;

use super::lower::{emit_prepared_driver_loops, prepare_driver};
use super::lower_helpers::{
    chain_needs_nested_break_label, emit_closure_eval_block, emit_iter_adapters, emit_iter_val_bind,
    extract_option_inner_ty, extract_pair_vec_tys, extract_vec_inner_ty, is_known_scalar_ty, split_paren_tuple,
    ty_default_zero_str,
};
use super::parse::parse_opt_turbofish;
use super::walk::desugar_iter_block;
use super::{IterConsumer, IterDriver, IterVal, ParsedIterChain};
use crate::modules::pretok::{PreTok, PreTokKind, lex_pre_tokens, split_top_level_commas};

/// Infer payload type `B` of a `find_map` closure returning `Option<B>` when no outer `hint_ty` exists.
fn infer_find_map_payload_ty(body: &[PreTok]) -> Option<Vec<PreTok>> {
    let n = body.len();
    for i in 0..n {
        if body[i].is_ident("parse")
            && i > 0
            && body[i - 1].is_punct(".")
            && let (Some(tf), _) = parse_opt_turbofish(body, i + 1)
            && !tf.is_empty()
        {
            return Some(tf);
        }
        if body[i].is_ident("Option")
            && let (Some(tf), _) = parse_opt_turbofish(body, i + 1)
            && !tf.is_empty()
        {
            return Some(tf);
        }
    }
    None
}

fn extract_result_inner_tys(hint: Option<&[PreTok]>) -> Option<(Vec<PreTok>, Vec<PreTok>)> {
    let h = hint?;
    if h.len() >= 6 && h[0].is_ident("Result") && h[1].is_punct("<") && h[h.len() - 1].is_punct(">") {
        let parts = split_top_level_commas(&h[2..h.len() - 1]);
        if parts.len() == 2 {
            return Some((parts[0].clone(), parts[1].clone()));
        }
    }
    None
}

fn body_uses_result_ctors(body: &[PreTok]) -> bool {
    for (i, tok) in body.iter().enumerate() {
        if tok.is_ident("Result") {
            return true;
        }
        if (tok.is_ident("Ok") || tok.is_ident("Err")) && i + 1 < body.len() && body[i + 1].kind == PreTokKind::LParen {
            return true;
        }
    }
    false
}

fn infer_try_init_ty(init: &[PreTok]) -> Vec<PreTok> {
    if let Some(elems) = split_paren_tuple(init) {
        let mut out = vec![PreTok::synth(PreTokKind::LParen, "(")];
        for (idx, el) in elems.iter().enumerate() {
            if idx > 0 {
                out.push(PreTok::punct(","));
            }
            out.extend(infer_try_init_ty(el));
        }
        out.push(PreTok::synth(PreTokKind::RParen, ")"));
        return out;
    }
    if init.len() == 1 {
        let t = &init[0];
        if t.kind == PreTokKind::String {
            return lex_pre_tokens("&str").unwrap();
        }
        if t.kind == PreTokKind::Char {
            return vec![PreTok::ident("char")];
        }
        if t.is_ident("true") || t.is_ident("false") {
            return vec![PreTok::ident("bool")];
        }
        if t.kind == PreTokKind::Int {
            for sfx in ["usize", "isize", "u64", "i64", "u32", "i32", "u8"] {
                if t.text.ends_with(sfx) {
                    return vec![PreTok::ident(sfx)];
                }
            }
        }
        if t.text.contains('.') {
            return vec![PreTok::ident("f64")];
        }
    }
    if init.first().is_some_and(|t| t.is_ident("String")) {
        return vec![PreTok::ident("String")];
    }
    if init.first().is_some_and(|t| t.is_ident("Vec")) {
        return lex_pre_tokens("Vec<i64>").unwrap();
    }
    vec![PreTok::ident("i64")]
}

fn infer_try_err_ty(body: &[PreTok]) -> Vec<PreTok> {
    for (i, tok) in body.iter().enumerate() {
        if tok.is_ident("Err") && i + 2 < body.len() && body[i + 1].kind == PreTokKind::LParen {
            let arg = &body[i + 2];
            if arg.kind == PreTokKind::String {
                return lex_pre_tokens("&str").unwrap();
            }
            if arg.is_ident("String") {
                return vec![PreTok::ident("String")];
            }
            if arg.kind == PreTokKind::Int {
                for sfx in ["usize", "isize", "u64", "i64", "u32", "i32", "u8"] {
                    if arg.text.ends_with(sfx) {
                        return vec![PreTok::ident(sfx)];
                    }
                }
            }
        }
    }
    vec![PreTok::ident("i64")]
}

/// Qualify bare `Some`/`None` or `Ok`/`Err` constructors inside `try_fold`/`try_for_each` closure bodies
/// so prelude rewriting never defaults them to `Option::<i64>` / `Result::<i64, i64>`.
fn qualify_bare_try_ctors(body: &[PreTok], a_ty: &[PreTok], e_ty: Option<&[PreTok]>) -> Vec<PreTok> {
    let mut out = Vec::with_capacity(body.len() + 8);
    let n = body.len();
    for (i, tok) in body.iter().enumerate() {
        let prev_sep = i > 0 && (body[i - 1].is_punct("::") || body[i - 1].is_punct("."));
        let next_lp = i + 1 < n && body[i + 1].kind == PreTokKind::LParen;
        let next_cc = i + 1 < n && body[i + 1].is_punct("::");
        if !prev_sep && !next_cc {
            if let Some(et) = e_ty {
                if (tok.is_ident("Ok") || tok.is_ident("Err")) && next_lp {
                    out.extend(lex_pre_tokens("Result::<").unwrap());
                    out.extend(a_ty.iter().cloned());
                    out.push(PreTok::punct(","));
                    out.extend(et.iter().cloned());
                    out.extend(lex_pre_tokens(">::").unwrap());
                    out.push(tok.clone());
                    continue;
                }
            } else if (tok.is_ident("Some") && next_lp) || (tok.is_ident("None") && !next_lp) {
                out.extend(lex_pre_tokens("Option::<").unwrap());
                out.extend(a_ty.iter().cloned());
                out.extend(lex_pre_tokens(">::").unwrap());
                out.push(tok.clone());
                continue;
            }
        }
        out.push(tok.clone());
    }
    out
}

/// Lower a parsed consumer iterator chain into a self-contained `{ ... }` block expression.
pub(crate) fn lower_iter_consumer_chain(
    chain: &ParsedIterChain,
    hint_ty: Option<&[PreTok]>,
    uid: &mut usize,
    col_kinds: &HashMap<String, &'static str>,
) -> Vec<PreTok> {
    let mut pre: Vec<PreTok> = Vec::new();
    let mut loop_body: Vec<PreTok> = Vec::new();
    let consumer = chain.consumer.as_ref().expect("consumer required");

    // Fast path for `.rfind()` on reversible 0-adapter sources: iterate from back & short-circuit immediately!
    let mut rfind_reversed = false;
    let driver_override: Option<IterDriver> = if matches!(consumer, IterConsumer::RFind(_))
        && chain.adapters.is_empty()
        && let IterDriver::Single(ref src) = chain.driver
        && src.kind.supports_native_rev()
    {
        let mut rsrc = src.clone();
        rsrc.is_rev = !rsrc.is_rev;
        if !rsrc.kind.is_desugared_src() {
            if rsrc.is_rev {
                rsrc.source_toks.extend(lex_pre_tokens(".rev()").unwrap());
            } else {
                let len = rsrc.source_toks.len();
                if len >= 4
                    && rsrc.source_toks[len - 4].is_punct(".")
                    && rsrc.source_toks[len - 3].is_ident("rev")
                    && rsrc.source_toks[len - 2].kind == PreTokKind::LParen
                    && rsrc.source_toks[len - 1].kind == PreTokKind::RParen
                {
                    rsrc.source_toks.truncate(len - 4);
                }
            }
        }
        rfind_reversed = true;
        Some(IterDriver::Single(rsrc))
    } else {
        None
    };

    let active_driver = driver_override.as_ref().unwrap_or(&chain.driver);
    let needs_lbl = chain_needs_nested_break_label(chain);
    let prep = prepare_driver(active_driver, None, needs_lbl, col_kinds, uid, &mut pre);
    let break_lbl = prep.break_lbl.as_deref();
    let brk = match break_lbl {
        Some(l) => format!("break {};", l),
        None => "break;".to_string(),
    };
    let (cur_val, was_mapped, open_nested) =
        emit_iter_adapters(chain, prep.init_val, break_lbl, uid, &mut pre, &mut loop_body);
    let cur_is_ref = cur_val.is_ref();

    let mut post: Vec<PreTok> = Vec::new();

    match consumer {
        IterConsumer::Sum(tf) | IterConsumer::Product(tf) => {
            let is_prod = matches!(consumer, IterConsumer::Product(_));
            let acc = format!("__it_acc_{}", *uid);
            *uid += 1;
            let ty_toks: Vec<PreTok> = tf.clone().or_else(|| hint_ty.map(|h| h.to_vec())).unwrap_or_else(|| {
                lex_pre_tokens(if was_mapped { "i64" } else { chain.driver.base_kind().default_elem_ty() }).unwrap()
            });
            let is_f = ty_toks.len() == 1 && (ty_toks[0].is_ident("f64") || ty_toks[0].is_ident("f32"));
            let init_lit = match (is_prod, is_f) {
                (false, false) => "0",
                (false, true) => "0.0",
                (true, false) => "1",
                (true, true) => "1.0",
            };
            pre.extend(lex_pre_tokens(&format!("let mut {}: ", acc)).unwrap());
            pre.extend(ty_toks);
            pre.extend(lex_pre_tokens(&format!(" = {};", init_lit)).unwrap());
            let op = if is_prod { "*=" } else { "+=" };
            let deref = if cur_is_ref { "*" } else { "" };
            let cv_name = cur_val.var_name().unwrap_or("__it_0");
            loop_body.extend(lex_pre_tokens(&format!("{} {} {}{};", acc, op, deref, cv_name)).unwrap());
            post.push(PreTok::ident(&acc));
        }
        IterConsumer::Count => {
            let cnt = format!("__it_cnt_{}", *uid);
            *uid += 1;
            pre.extend(lex_pre_tokens(&format!("let mut {}: usize = 0;", cnt)).unwrap());
            loop_body.extend(lex_pre_tokens(&format!("{} += 1;", cnt)).unwrap());
            post.push(PreTok::ident(&cnt));
        }
        IterConsumer::Any(cl) | IterConsumer::All(cl) => {
            let is_all = matches!(consumer, IterConsumer::All(_));
            let res = format!("__it_res_{}", *uid);
            let pv = format!("__it_p_{}", *uid);
            *uid += 1;
            pre.extend(
                lex_pre_tokens(&format!("let mut {}: bool = {};", res, if is_all { "true" } else { "false" })).unwrap(),
            );
            loop_body.extend(lex_pre_tokens(&format!("let {} = {{", pv)).unwrap());
            emit_iter_val_bind(&cl.params[0], &cur_val, false, &mut loop_body);
            emit_closure_eval_block(&cl.body, &mut loop_body);
            if is_all {
                loop_body.extend(lex_pre_tokens(&format!("}}; if !{} {{ {} = false; {} }}", pv, res, brk)).unwrap());
            } else {
                loop_body.extend(lex_pre_tokens(&format!("}}; if {} {{ {} = true; {} }}", pv, res, brk)).unwrap());
            }
            post.push(PreTok::ident(&res));
        }
        IterConsumer::Position(cl) | IterConsumer::RPosition(cl) => {
            let is_rev_pos = matches!(consumer, IterConsumer::RPosition(_));
            let res = format!("__it_res_{}", *uid);
            let pos = format!("__it_pos_{}", *uid);
            let pv = format!("__it_p_{}", *uid);
            *uid += 1;
            pre.extend(
                lex_pre_tokens(&format!(
                    "let mut {}: Option<usize> = Option::<usize>::None; let mut {}: usize = 0;",
                    res, pos
                ))
                .unwrap(),
            );
            loop_body.extend(lex_pre_tokens(&format!("let {} = {{", pv)).unwrap());
            emit_iter_val_bind(&cl.params[0], &cur_val, false, &mut loop_body);
            emit_closure_eval_block(&cl.body, &mut loop_body);
            let maybe_brk = if is_rev_pos { "" } else { brk.as_str() };
            loop_body.extend(
                lex_pre_tokens(&format!(
                    "}}; if {} {{ {} = Option::<usize>::Some({}); {} }} {} += 1;",
                    pv, res, pos, maybe_brk, pos
                ))
                .unwrap(),
            );
            post.push(PreTok::ident(&res));
        }
        IterConsumer::Find(cl) | IterConsumer::RFind(cl) => {
            let should_break = matches!(consumer, IterConsumer::Find(_)) || rfind_reversed;
            let res = format!("__it_res_{}", *uid);
            let pv = format!("__it_p_{}", *uid);
            *uid += 1;
            let ty_toks =
                extract_option_inner_ty(hint_ty).unwrap_or_else(|| cur_val.default_ty_toks(&chain.driver, was_mapped));
            pre.extend(lex_pre_tokens(&format!("let mut {}: Option<", res)).unwrap());
            pre.extend(ty_toks.iter().cloned());
            pre.extend(lex_pre_tokens("> = Option::<").unwrap());
            pre.extend(ty_toks.iter().cloned());
            pre.extend(lex_pre_tokens(">::None;").unwrap());
            loop_body.extend(lex_pre_tokens(&format!("let {} = {{", pv)).unwrap());
            emit_iter_val_bind(&cl.params[0], &cur_val, true, &mut loop_body);
            emit_closure_eval_block(&cl.body, &mut loop_body);
            loop_body.extend(lex_pre_tokens(&format!("}}; if {} {{ {} = Option::<", pv, res)).unwrap());
            loop_body.extend(ty_toks.iter().cloned());
            loop_body.extend(lex_pre_tokens(">::Some(").unwrap());
            loop_body.extend(cur_val.materialize_expr());
            let maybe_brk = if should_break { brk.as_str() } else { "" };
            loop_body.extend(lex_pre_tokens(&format!("); {} }}", maybe_brk)).unwrap());
            post.push(PreTok::ident(&res));
        }
        IterConsumer::FindMap(cl) => {
            let id = *uid;
            *uid += 1;
            let res = format!("__it_res_{}", id);
            let fm = format!("__it_fm_{}", id);
            let fv = format!("__it_fv_{}", id);
            let ty_toks = extract_option_inner_ty(hint_ty)
                .or_else(|| infer_find_map_payload_ty(&cl.body))
                .unwrap_or_else(|| vec![PreTok::ident("i64")]);
            pre.extend(lex_pre_tokens(&format!("let mut {}: Option<", res)).unwrap());
            pre.extend(ty_toks.iter().cloned());
            pre.extend(lex_pre_tokens("> = Option::<").unwrap());
            pre.extend(ty_toks.iter().cloned());
            pre.extend(lex_pre_tokens(">::None;").unwrap());
            loop_body.extend(lex_pre_tokens(&format!("let {} = {{", fm)).unwrap());
            emit_iter_val_bind(&cl.params[0], &cur_val, false, &mut loop_body);
            emit_closure_eval_block(&cl.body, &mut loop_body);
            loop_body.extend(
                lex_pre_tokens(&format!("}}; match {} {{ Some({}) => {{ {} = Option::<", fm, fv, res)).unwrap(),
            );
            loop_body.extend(ty_toks);
            loop_body.extend(lex_pre_tokens(&format!(">::Some({}); {} }}, None => {{}} }}", fv, brk)).unwrap());
            post.push(PreTok::ident(&res));
        }
        IterConsumer::Fold(init_expr, cl) => {
            // Tuple-SROA fast path: `fold((e0, e1, ...), |(p0, p1, ...), x| (r0, r1, ...))`
            // compiles to zero-allocation scalar register accumulators!
            let sroa_init = split_paren_tuple(init_expr);
            let sroa_pats = split_paren_tuple(&cl.params[0]);
            let sroa_body = split_paren_tuple(&cl.body);
            if let (Some(inits), Some(pats), Some(res_exprs)) = (sroa_init, sroa_pats, sroa_body)
                && inits.len() == pats.len()
                && inits.len() == res_exprs.len()
            {
                let id = *uid;
                *uid += 1;
                let hint_elems = hint_ty.and_then(split_paren_tuple);
                let mut acc_names = Vec::with_capacity(inits.len());
                for (k, ie) in inits.iter().enumerate() {
                    let av = format!("__it_acc_{}_{}", id, k);
                    pre.extend(lex_pre_tokens(&format!("let mut {}", av)).unwrap());
                    if let Some(ref hes) = hint_elems
                        && k < hes.len()
                    {
                        pre.push(PreTok::punct(":"));
                        pre.extend(hes[k].iter().cloned());
                    }
                    pre.extend(lex_pre_tokens(" = (").unwrap());
                    pre.extend(ie.iter().cloned());
                    pre.extend(lex_pre_tokens(");").unwrap());
                    acc_names.push(av);
                }
                loop_body.push(PreTok::synth(PreTokKind::LBrace, "{"));
                for (k, pat) in pats.iter().enumerate() {
                    emit_iter_val_bind(pat, &IterVal::Var(acc_names[k].clone(), false), false, &mut loop_body);
                }
                emit_iter_val_bind(&cl.params[1], &cur_val, false, &mut loop_body);
                let mut nx_names = Vec::with_capacity(res_exprs.len());
                for (k, re) in res_exprs.iter().enumerate() {
                    let nv = format!("__it_nx_{}_{}", id, k);
                    loop_body.extend(lex_pre_tokens(&format!("let {} = (", nv)).unwrap());
                    loop_body.extend(re.iter().cloned());
                    loop_body.extend(lex_pre_tokens(");").unwrap());
                    nx_names.push(nv);
                }
                for k in 0..acc_names.len() {
                    loop_body.extend(lex_pre_tokens(&format!("{} = {};", acc_names[k], nx_names[k])).unwrap());
                }
                loop_body.push(PreTok::synth(PreTokKind::RBrace, "}"));
                post.push(PreTok::synth(PreTokKind::LParen, "("));
                for (k, av) in acc_names.iter().enumerate() {
                    if k > 0 {
                        post.push(PreTok::punct(","));
                    }
                    post.push(PreTok::ident(av));
                }
                post.push(PreTok::synth(PreTokKind::RParen, ")"));
            } else {
                let acc = format!("__it_acc_{}", *uid);
                *uid += 1;
                pre.extend(lex_pre_tokens(&format!("let mut {}", acc)).unwrap());
                if let Some(ht) = hint_ty {
                    pre.push(PreTok::punct(":"));
                    pre.extend(ht.iter().cloned());
                }
                pre.extend(lex_pre_tokens(" = (").unwrap());
                pre.extend(init_expr.iter().cloned());
                pre.extend(lex_pre_tokens(");").unwrap());
                loop_body.extend(lex_pre_tokens(&format!("{} = {{", acc)).unwrap());
                emit_iter_val_bind(&cl.params[0], &IterVal::Var(acc.clone(), false), false, &mut loop_body);
                emit_iter_val_bind(&cl.params[1], &cur_val, false, &mut loop_body);
                emit_closure_eval_block(&cl.body, &mut loop_body);
                loop_body.extend(lex_pre_tokens("};").unwrap());
                post.push(PreTok::ident(&acc));
            }
        }
        IterConsumer::TryFold(init_expr, cl) => {
            let id = *uid;
            *uid += 1;
            let res = format!("__it_tfr_{}", id);
            let av = format!("__it_tfa_{}", id);
            let ev = format!("__it_tfe_{}", id);
            if let Some((a_ty, e_ty)) = extract_result_inner_tys(hint_ty).or_else(|| {
                (extract_option_inner_ty(hint_ty).is_none() && body_uses_result_ctors(&cl.body))
                    .then(|| (infer_try_init_ty(init_expr), infer_try_err_ty(&cl.body)))
            }) {
                pre.extend(lex_pre_tokens(&format!("let mut {}: Result<", res)).unwrap());
                pre.extend(a_ty.iter().cloned());
                pre.push(PreTok::punct(","));
                pre.extend(e_ty.iter().cloned());
                pre.extend(lex_pre_tokens("> = Result::<").unwrap());
                pre.extend(a_ty.iter().cloned());
                pre.push(PreTok::punct(","));
                pre.extend(e_ty.iter().cloned());
                pre.extend(lex_pre_tokens(">::Ok((").unwrap());
                pre.extend(init_expr.iter().cloned());
                pre.extend(lex_pre_tokens("));").unwrap());
                loop_body.extend(lex_pre_tokens(&format!("{} = match {} {{ Result::<", res, res)).unwrap());
                loop_body.extend(a_ty.iter().cloned());
                loop_body.push(PreTok::punct(","));
                loop_body.extend(e_ty.iter().cloned());
                loop_body.extend(lex_pre_tokens(&format!(">::Ok({}) => {{", av)).unwrap());
                let q_body = qualify_bare_try_ctors(&cl.body, &a_ty, Some(&e_ty));
                emit_iter_val_bind(&cl.params[0], &IterVal::Var(av, false), false, &mut loop_body);
                emit_iter_val_bind(&cl.params[1], &cur_val, false, &mut loop_body);
                emit_closure_eval_block(&q_body, &mut loop_body);
                loop_body.extend(lex_pre_tokens("} Result::<").unwrap());
                loop_body.extend(a_ty.iter().cloned());
                loop_body.push(PreTok::punct(","));
                loop_body.extend(e_ty.iter().cloned());
                loop_body.extend(lex_pre_tokens(&format!(">::Err({}) => Result::<", ev)).unwrap());
                loop_body.extend(a_ty);
                loop_body.push(PreTok::punct(","));
                loop_body.extend(e_ty);
                loop_body
                    .extend(lex_pre_tokens(&format!(">::Err({}) }}; if {}.is_err() {{ {} }}", ev, res, brk)).unwrap());
                post.push(PreTok::ident(&res));
            } else {
                let a_ty = extract_option_inner_ty(hint_ty).unwrap_or_else(|| infer_try_init_ty(init_expr));
                pre.extend(lex_pre_tokens(&format!("let mut {}: Option<", res)).unwrap());
                pre.extend(a_ty.iter().cloned());
                pre.extend(lex_pre_tokens("> = Option::<").unwrap());
                pre.extend(a_ty.iter().cloned());
                pre.extend(lex_pre_tokens(">::Some((").unwrap());
                pre.extend(init_expr.iter().cloned());
                pre.extend(lex_pre_tokens("));").unwrap());
                loop_body.extend(lex_pre_tokens(&format!("{} = match {} {{ Option::<", res, res)).unwrap());
                loop_body.extend(a_ty.iter().cloned());
                loop_body.extend(lex_pre_tokens(&format!(">::Some({}) => {{", av)).unwrap());
                let q_body = qualify_bare_try_ctors(&cl.body, &a_ty, None);
                emit_iter_val_bind(&cl.params[0], &IterVal::Var(av, false), false, &mut loop_body);
                emit_iter_val_bind(&cl.params[1], &cur_val, false, &mut loop_body);
                emit_closure_eval_block(&q_body, &mut loop_body);
                loop_body.extend(lex_pre_tokens("} Option::<").unwrap());
                loop_body.extend(a_ty.iter().cloned());
                loop_body.extend(lex_pre_tokens(">::None => Option::<").unwrap());
                loop_body.extend(a_ty);
                loop_body.extend(lex_pre_tokens(&format!(">::None }}; if {}.is_none() {{ {} }}", res, brk)).unwrap());
                post.push(PreTok::ident(&res));
            }
        }
        IterConsumer::TryForEach(cl) => {
            let id = *uid;
            *uid += 1;
            let res = format!("__it_tfe_{}", id);
            if let Some((a_ty, e_ty)) = extract_result_inner_tys(hint_ty).or_else(|| {
                (extract_option_inner_ty(hint_ty).is_none() && body_uses_result_ctors(&cl.body))
                    .then(|| (lex_pre_tokens("()").unwrap(), infer_try_err_ty(&cl.body)))
            }) {
                let q_body = qualify_bare_try_ctors(&cl.body, &a_ty, Some(&e_ty));
                pre.extend(lex_pre_tokens(&format!("let mut {}: Result<", res)).unwrap());
                pre.extend(a_ty.iter().cloned());
                pre.push(PreTok::punct(","));
                pre.extend(e_ty.iter().cloned());
                pre.extend(lex_pre_tokens("> = Result::<").unwrap());
                pre.extend(a_ty);
                pre.push(PreTok::punct(","));
                pre.extend(e_ty);
                pre.extend(lex_pre_tokens(">::Ok(());").unwrap());
                loop_body.extend(lex_pre_tokens(&format!("{} = {{", res)).unwrap());
                emit_iter_val_bind(&cl.params[0], &cur_val, false, &mut loop_body);
                emit_closure_eval_block(&q_body, &mut loop_body);
                loop_body.extend(lex_pre_tokens(&format!("}}; if {}.is_err() {{ {} }}", res, brk)).unwrap());
                post.push(PreTok::ident(&res));
            } else {
                let a_ty = extract_option_inner_ty(hint_ty).unwrap_or_else(|| lex_pre_tokens("()").unwrap());
                let q_body = qualify_bare_try_ctors(&cl.body, &a_ty, None);
                pre.extend(lex_pre_tokens(&format!("let mut {}: Option<", res)).unwrap());
                pre.extend(a_ty.iter().cloned());
                pre.extend(lex_pre_tokens("> = Option::<").unwrap());
                pre.extend(a_ty);
                pre.extend(lex_pre_tokens(">::Some(());").unwrap());
                loop_body.extend(lex_pre_tokens(&format!("{} = {{", res)).unwrap());
                emit_iter_val_bind(&cl.params[0], &cur_val, false, &mut loop_body);
                emit_closure_eval_block(&q_body, &mut loop_body);
                loop_body.extend(lex_pre_tokens(&format!("}}; if {}.is_none() {{ {} }}", res, brk)).unwrap());
                post.push(PreTok::ident(&res));
            }
        }
        IterConsumer::Reduce(cl) => {
            let id = *uid;
            *uid += 1;
            let res = format!("__it_res_{}", id);
            let ty_toks =
                extract_option_inner_ty(hint_ty).unwrap_or_else(|| cur_val.default_ty_toks(&chain.driver, was_mapped));
            if is_known_scalar_ty(&ty_toks) {
                let has = format!("__it_has_{}", id);
                let acc = format!("__it_acc_{}", id);
                let cur = format!("__it_cur_{}", id);
                let zero = ty_default_zero_str(&ty_toks);
                pre.extend(lex_pre_tokens(&format!("let mut {} = false; let mut {}: ", has, acc)).unwrap());
                pre.extend(ty_toks.iter().cloned());
                pre.extend(lex_pre_tokens(&format!(" = {};", zero)).unwrap());
                loop_body.extend(lex_pre_tokens(&format!("let {} = ", cur)).unwrap());
                loop_body.extend(cur_val.materialize_expr());
                loop_body.extend(
                    lex_pre_tokens(&format!(
                        "; if !{} {{ {} = {}; {} = true; }} else {{ {} = {{",
                        has, acc, cur, has, acc
                    ))
                    .unwrap(),
                );
                emit_iter_val_bind(&cl.params[0], &IterVal::Var(acc.clone(), false), false, &mut loop_body);
                emit_iter_val_bind(&cl.params[1], &IterVal::Var(cur.clone(), false), false, &mut loop_body);
                emit_closure_eval_block(&cl.body, &mut loop_body);
                loop_body.extend(lex_pre_tokens("}; }").unwrap());
                post.extend(lex_pre_tokens(&format!("if {} {{ Option::<", has)).unwrap());
                post.extend(ty_toks.iter().cloned());
                post.extend(lex_pre_tokens(&format!(">::Some({}) }} else {{ Option::<", acc)).unwrap());
                post.extend(ty_toks);
                post.extend(lex_pre_tokens(">::None }").unwrap());
            } else {
                let prev = format!("__it_prev_{}", id);
                let cur = format!("__it_cur_{}", id);
                let nv = format!("__it_nv_{}", id);
                pre.extend(lex_pre_tokens(&format!("let mut {}: Option<", res)).unwrap());
                pre.extend(ty_toks.iter().cloned());
                pre.extend(lex_pre_tokens("> = Option::<").unwrap());
                pre.extend(ty_toks.iter().cloned());
                pre.extend(lex_pre_tokens(">::None;").unwrap());
                loop_body.extend(lex_pre_tokens(&format!("let {} = ", cur)).unwrap());
                loop_body.extend(cur_val.materialize_expr());
                loop_body.extend(lex_pre_tokens(&format!("; {} = match {} {{ Option::<", res, res)).unwrap());
                loop_body.extend(ty_toks.iter().cloned());
                loop_body.extend(lex_pre_tokens(&format!(">::Some({}) => {{", prev)).unwrap());
                emit_iter_val_bind(&cl.params[0], &IterVal::Var(prev, false), false, &mut loop_body);
                emit_iter_val_bind(&cl.params[1], &IterVal::Var(cur.clone(), false), false, &mut loop_body);
                loop_body.extend(lex_pre_tokens(&format!("let {} = {{", nv)).unwrap());
                emit_closure_eval_block(&cl.body, &mut loop_body);
                loop_body.extend(lex_pre_tokens("}; Option::<").unwrap());
                loop_body.extend(ty_toks.iter().cloned());
                loop_body.extend(lex_pre_tokens(&format!(">::Some({}) }}, Option::<", nv)).unwrap());
                loop_body.extend(ty_toks.iter().cloned());
                loop_body.extend(lex_pre_tokens(">::None => Option::<").unwrap());
                loop_body.extend(ty_toks);
                loop_body.extend(lex_pre_tokens(&format!(">::Some({}), }};", cur)).unwrap());
                post.push(PreTok::ident(&res));
            }
        }
        IterConsumer::Partition(tf, cl) => {
            let id = *uid;
            *uid += 1;
            let pt = format!("__it_pt_{}", id);
            let pf = format!("__it_pf_{}", id);
            let pk = format!("__it_pk_{}", id);
            let tf_elem = tf.as_deref().and_then(|t| {
                let parts = split_top_level_commas(t);
                parts.first().and_then(|p| extract_vec_inner_ty(p))
            });
            let (ht_a, _) = extract_pair_vec_tys(hint_ty);
            let elem_ty = tf_elem.or(ht_a).unwrap_or_else(|| {
                let d = cur_val.default_ty_toks(&chain.driver, was_mapped);
                if cur_is_ref && d.first().is_some_and(|t| t.is_punct("&")) { d[1..].to_vec() } else { d }
            });
            let elem_is_ref = elem_ty.first().is_some_and(|t| t.is_punct("&"));
            pre.extend(lex_pre_tokens(&format!("let mut {} = Vec::<", pt)).unwrap());
            pre.extend(elem_ty.iter().cloned());
            pre.extend(lex_pre_tokens(&format!(">::new(); let mut {} = Vec::<", pf)).unwrap());
            pre.extend(elem_ty);
            pre.extend(lex_pre_tokens(">::new();").unwrap());
            loop_body.extend(lex_pre_tokens(&format!("let {}: bool = {{", pk)).unwrap());
            emit_iter_val_bind(&cl.params[0], &cur_val, true, &mut loop_body);
            emit_closure_eval_block(&cl.body, &mut loop_body);
            loop_body.extend(lex_pre_tokens(&format!("}}; if {} {{ {}.push(", pk, pt)).unwrap());
            if cur_is_ref && !elem_is_ref {
                loop_body.push(PreTok::punct("*"));
            }
            loop_body.extend(cur_val.materialize_expr());
            loop_body.extend(lex_pre_tokens(&format!("); }} else {{ {}.push(", pf)).unwrap());
            if cur_is_ref && !elem_is_ref {
                loop_body.push(PreTok::punct("*"));
            }
            loop_body.extend(cur_val.materialize_expr());
            loop_body.extend(lex_pre_tokens("); }").unwrap());
            post.extend(lex_pre_tokens(&format!("({}, {})", pt, pf)).unwrap());
        }
        IterConsumer::Unzip(tf) => {
            let id = *uid;
            *uid += 1;
            let ua = format!("__it_ua_{}", id);
            let ub = format!("__it_ub_{}", id);
            let (tf_a, tf_b) = if let Some(t) = tf.as_deref() {
                let parts = split_top_level_commas(t);
                if parts.len() == 4 {
                    (extract_vec_inner_ty(&parts[2]), extract_vec_inner_ty(&parts[3]))
                } else if parts.len() == 2 {
                    (extract_vec_inner_ty(&parts[0]), extract_vec_inner_ty(&parts[1]))
                } else {
                    (None, None)
                }
            } else {
                (None, None)
            };
            let (ht_a, ht_b) = extract_pair_vec_tys(hint_ty);
            let (def_a, def_b) = split_paren_tuple(&cur_val.default_ty_toks(&chain.driver, was_mapped))
                .and_then(|mut v| (v.len() == 2).then(|| (v.remove(0), v.remove(0))))
                .unwrap_or_else(|| (vec![PreTok::ident("i64")], vec![PreTok::ident("i64")]));
            let ty_a = tf_a.or(ht_a).unwrap_or(def_a);
            let ty_b = tf_b.or(ht_b).unwrap_or(def_b);
            let a_is_ref = ty_a.first().is_some_and(|t| t.is_punct("&"));
            let b_is_ref = ty_b.first().is_some_and(|t| t.is_punct("&"));
            pre.extend(lex_pre_tokens(&format!("let mut {} = Vec::<", ua)).unwrap());
            pre.extend(ty_a);
            pre.extend(lex_pre_tokens(&format!(">::new(); let mut {} = Vec::<", ub)).unwrap());
            pre.extend(ty_b);
            pre.extend(lex_pre_tokens(">::new();").unwrap());
            if let IterVal::Pair(ref lhs, ref rhs) = cur_val {
                loop_body.extend(lex_pre_tokens(&format!("{}.push(", ua)).unwrap());
                if lhs.is_ref() && !a_is_ref {
                    loop_body.push(PreTok::punct("*"));
                }
                loop_body.extend(lhs.materialize_expr());
                loop_body.extend(lex_pre_tokens(&format!("); {}.push(", ub)).unwrap());
                if rhs.is_ref() && !b_is_ref {
                    loop_body.push(PreTok::punct("*"));
                }
                loop_body.extend(rhs.materialize_expr());
                loop_body.extend(lex_pre_tokens(");").unwrap());
            } else {
                let ea = format!("__it_ea_{}", id);
                let eb = format!("__it_eb_{}", id);
                loop_body.extend(lex_pre_tokens(&format!("let ({}, {}) = ", ea, eb)).unwrap());
                if cur_is_ref {
                    loop_body.push(PreTok::punct("*"));
                }
                loop_body.extend(cur_val.materialize_expr());
                loop_body.extend(lex_pre_tokens(&format!("; {}.push({}); {}.push({});", ua, ea, ub, eb)).unwrap());
            }
            post.extend(lex_pre_tokens(&format!("({}, {})", ua, ub)).unwrap());
        }
        IterConsumer::ForEach(cl) => {
            loop_body.extend(lex_pre_tokens("{").unwrap());
            emit_iter_val_bind(&cl.params[0], &cur_val, false, &mut loop_body);
            emit_closure_eval_block(&cl.body, &mut loop_body);
            loop_body.extend(lex_pre_tokens("; }").unwrap());
        }
        IterConsumer::Collect(tf) => {
            super::lower_ext::emit_collect_consumer(
                tf.as_deref(),
                hint_ty,
                &chain.driver,
                was_mapped,
                &cur_val,
                cur_is_ref,
                uid,
                &mut pre,
                &mut loop_body,
                &mut post,
            );
        }
        IterConsumer::Min | IterConsumer::Max => {
            let is_max = matches!(consumer, IterConsumer::Max);
            let res = format!("__it_res_{}", *uid);
            let has = format!("__it_has_{}", *uid);
            let best = format!("__it_best_{}", *uid);
            let vv = format!("__it_v_{}", *uid);
            *uid += 1;
            let ty_toks =
                extract_option_inner_ty(hint_ty).unwrap_or_else(|| cur_val.default_ty_toks(&chain.driver, was_mapped));
            let out_is_ref = ty_toks.first().is_some_and(|t| t.is_punct("&"));
            let val_ty: Vec<PreTok> = if out_is_ref {
                let skip = if ty_toks.len() > 1 && ty_toks[1].is_ident("mut") { 2 } else { 1 };
                ty_toks[skip..].to_vec()
            } else {
                ty_toks.clone()
            };
            let zero = ty_default_zero_str(&val_ty);
            pre.extend(lex_pre_tokens(&format!("let mut {}: Option<", res)).unwrap());
            pre.extend(ty_toks.iter().cloned());
            pre.extend(lex_pre_tokens("> = Option::<").unwrap());
            pre.extend(ty_toks.iter().cloned());
            pre.extend(lex_pre_tokens(&format!(">::None; let mut {} = false; let mut {}: ", has, best)).unwrap());
            pre.extend(val_ty);
            pre.extend(lex_pre_tokens(&format!(" = {};", zero)).unwrap());
            let deref = if cur_is_ref { "*" } else { "" };
            let cmp = if is_max { ">" } else { "<" };
            let cv_name = cur_val.var_name().unwrap_or("__it_0");
            if out_is_ref {
                loop_body.extend(
                    lex_pre_tokens(&format!(
                        "let {} = {}{}; if !{} || {} {} {} {{ {} = {}; {} = Option::<",
                        vv, deref, cv_name, has, vv, cmp, best, best, vv, res
                    ))
                    .unwrap(),
                );
                loop_body.extend(ty_toks);
                loop_body.extend(lex_pre_tokens(&format!(">::Some({}); {} = true; }}", cv_name, has)).unwrap());
                post.push(PreTok::ident(&res));
            } else {
                loop_body.extend(
                    lex_pre_tokens(&format!(
                        "let {} = {}{}; if !{} || {} {} {} {{ {} = {}; {} = true; }}",
                        vv, deref, cv_name, has, vv, cmp, best, best, vv, has
                    ))
                    .unwrap(),
                );
                post.extend(lex_pre_tokens(&format!("if {} {{ {} = Option::<", has, res)).unwrap());
                post.extend(ty_toks);
                post.extend(lex_pre_tokens(&format!(">::Some({}); }} {}", best, res)).unwrap());
            }
        }
        IterConsumer::MinBy(cl) | IterConsumer::MaxBy(cl) => {
            let is_max = matches!(consumer, IterConsumer::MaxBy(_));
            let id = *uid;
            *uid += 1;
            let (res, cur_v, prev_v, ord_v, nxt_v) = (
                format!("__it_res_{}", id),
                format!("__it_cur_{}", id),
                format!("__it_prev_{}", id),
                format!("__it_ord_{}", id),
                format!("__it_nxt_{}", id),
            );
            let ty_toks =
                extract_option_inner_ty(hint_ty).unwrap_or_else(|| cur_val.default_ty_toks(&chain.driver, was_mapped));
            let out_is_ref = ty_toks.first().is_some_and(|t| t.is_punct("&"));
            pre.extend(lex_pre_tokens(&format!("let mut {}: Option<", res)).unwrap());
            pre.extend(ty_toks.iter().cloned());
            pre.extend(lex_pre_tokens("> = Option::<").unwrap());
            pre.extend(ty_toks.iter().cloned());
            pre.extend(lex_pre_tokens(">::None;").unwrap());

            loop_body.extend(lex_pre_tokens(&format!("let {} = ", cur_v)).unwrap());
            if cur_is_ref && !out_is_ref {
                loop_body.push(PreTok::punct("*"));
            }
            loop_body.extend(cur_val.materialize_expr());
            loop_body.extend(lex_pre_tokens(&format!("; let {} = match {} {{ Option::<", nxt_v, res)).unwrap());
            loop_body.extend(ty_toks.iter().cloned());
            loop_body.extend(lex_pre_tokens(">::None => Option::<").unwrap());
            loop_body.extend(ty_toks.iter().cloned());
            loop_body.extend(lex_pre_tokens(&format!(">::Some({}), Option::<", cur_v)).unwrap());
            loop_body.extend(ty_toks.iter().cloned());
            loop_body.extend(lex_pre_tokens(&format!(">::Some({}) => {{ let {} = {{ ", prev_v, ord_v)).unwrap());
            let emit_min_max_param = |pat: &[PreTok], src_var: &str, out: &mut Vec<PreTok>| {
                if pat.len() == 1 && pat[0].kind == PreTokKind::Ident && !pat[0].is_ident("_") {
                    out.push(PreTok::ident("let"));
                    out.push(pat[0].clone());
                    out.push(PreTok::punct(":"));
                    if !out_is_ref {
                        out.push(PreTok::punct("&"));
                    }
                    out.extend(ty_toks.iter().cloned());
                    out.push(PreTok::punct("="));
                    if !out_is_ref {
                        out.push(PreTok::punct("&"));
                    }
                    out.push(PreTok::ident(src_var));
                    out.push(PreTok::punct(";"));
                } else {
                    let v = IterVal::Var(src_var.to_string(), out_is_ref);
                    let need_ref = !out_is_ref || pat.first().is_some_and(|t| t.is_punct("&") || t.is_punct("&&"));
                    emit_iter_val_bind(pat, &v, need_ref, out);
                }
            };
            emit_min_max_param(&cl.params[0], &prev_v, &mut loop_body);
            emit_min_max_param(&cl.params[1], &cur_v, &mut loop_body);
            emit_closure_eval_block(&cl.body, &mut loop_body);
            // Match `core::iter::Iterator::{min_by, max_by}` exact argument order `(prev, cur)` and tie-breaking:
            // `min_by` keeps first min (replaces only on `Greater`); `max_by` keeps last max (replaces on `Less | Equal`).
            let pred = if is_max { "is_le" } else { "is_gt" };
            loop_body.extend(lex_pre_tokens(&format!("}}; if {}.{}() {{ Option::<", ord_v, pred)).unwrap());
            loop_body.extend(ty_toks.iter().cloned());
            loop_body.extend(lex_pre_tokens(&format!(">::Some({}) }} else {{ Option::<", cur_v)).unwrap());
            loop_body.extend(ty_toks);
            loop_body.extend(lex_pre_tokens(&format!(">::Some({}) }} }} }}; {} = {};", prev_v, res, nxt_v)).unwrap());
            post.push(PreTok::ident(&res));
        }
        IterConsumer::MinByKey(cl) | IterConsumer::MaxByKey(cl) => {
            let is_max = matches!(consumer, IterConsumer::MaxByKey(_));
            let id = *uid;
            *uid += 1;
            let res = format!("__it_res_{}", id);
            let has = format!("__it_has_{}", id);
            let bk = format!("__it_bk_{}", id);
            let kv = format!("__it_k_{}", id);
            let ty_toks =
                extract_option_inner_ty(hint_ty).unwrap_or_else(|| cur_val.default_ty_toks(&chain.driver, was_mapped));
            let out_is_ref = ty_toks.first().is_some_and(|t| t.is_punct("&"));
            let is_float_key =
                cl.body.iter().any(|t| (t.kind == PreTokKind::Int && t.text.contains('.')) || t.is_ident("f64"));
            let init_key = if is_float_key { "0.0" } else { "0" };
            pre.extend(lex_pre_tokens(&format!("let mut {}: Option<", res)).unwrap());
            pre.extend(ty_toks.iter().cloned());
            pre.extend(lex_pre_tokens("> = Option::<").unwrap());
            pre.extend(ty_toks.iter().cloned());
            pre.extend(
                lex_pre_tokens(&format!(">::None; let mut {} = false; let mut {} = {};", has, bk, init_key)).unwrap(),
            );
            let cmp = if is_max { ">=" } else { "<" };
            loop_body.extend(lex_pre_tokens(&format!("let {} = {{", kv)).unwrap());
            emit_iter_val_bind(&cl.params[0], &cur_val, true, &mut loop_body);
            emit_closure_eval_block(&cl.body, &mut loop_body);
            loop_body.extend(
                lex_pre_tokens(&format!(
                    "}}; if !{} || {} {} {} {{ {} = {}; {} = Option::<",
                    has, kv, cmp, bk, bk, kv, res
                ))
                .unwrap(),
            );
            loop_body.extend(ty_toks);
            loop_body.extend(lex_pre_tokens(">::Some(").unwrap());
            if cur_is_ref && !out_is_ref {
                loop_body.push(PreTok::punct("*"));
            }
            loop_body.extend(cur_val.materialize_expr());
            loop_body.extend(lex_pre_tokens(&format!("); {} = true; }}", has)).unwrap());
            post.push(PreTok::ident(&res));
        }
        IterConsumer::Nth(n_expr) => {
            let res = format!("__it_res_{}", *uid);
            let rem = format!("__it_rem_{}", *uid);
            *uid += 1;
            let ty_toks =
                extract_option_inner_ty(hint_ty).unwrap_or_else(|| cur_val.default_ty_toks(&chain.driver, was_mapped));
            pre.extend(lex_pre_tokens(&format!("let mut {}: Option<", res)).unwrap());
            pre.extend(ty_toks.iter().cloned());
            pre.extend(lex_pre_tokens("> = Option::<").unwrap());
            pre.extend(ty_toks.iter().cloned());
            pre.extend(lex_pre_tokens(&format!(">::None; let mut {}: usize = (", rem)).unwrap());
            pre.extend(n_expr.iter().cloned());
            pre.extend(lex_pre_tokens(") as usize;").unwrap());
            loop_body.extend(lex_pre_tokens(&format!("if {} == 0 {{ {} = Option::<", rem, res)).unwrap());
            loop_body.extend(ty_toks);
            loop_body.extend(lex_pre_tokens(">::Some(").unwrap());
            loop_body.extend(cur_val.materialize_expr());
            loop_body.extend(lex_pre_tokens(&format!("); {} }} {} -= 1;", brk, rem)).unwrap());
            post.push(PreTok::ident(&res));
        }
        IterConsumer::Last => {
            let res = format!("__it_res_{}", *uid);
            *uid += 1;
            let ty_toks =
                extract_option_inner_ty(hint_ty).unwrap_or_else(|| cur_val.default_ty_toks(&chain.driver, was_mapped));
            pre.extend(lex_pre_tokens(&format!("let mut {}: Option<", res)).unwrap());
            pre.extend(ty_toks.iter().cloned());
            pre.extend(lex_pre_tokens("> = Option::<").unwrap());
            pre.extend(ty_toks.iter().cloned());
            pre.extend(lex_pre_tokens(">::None;").unwrap());
            loop_body.extend(lex_pre_tokens(&format!("{} = Option::<", res)).unwrap());
            loop_body.extend(ty_toks);
            loop_body.extend(lex_pre_tokens(">::Some(").unwrap());
            loop_body.extend(cur_val.materialize_expr());
            loop_body.extend(lex_pre_tokens(");").unwrap());
            post.push(PreTok::ident(&res));
        }
        IterConsumer::IterCmp(cmp_kind, rhs_toks) => {
            super::cmp_ext::lower_iter_cmp_consumer(
                *cmp_kind,
                rhs_toks,
                &cur_val,
                &brk,
                col_kinds,
                uid,
                &mut pre,
                &mut loop_body,
                &mut post,
            );
        }
    }

    for _ in 0..open_nested {
        loop_body.push(PreTok::synth(PreTokKind::RBrace, "}"));
    }
    let lowered_body = desugar_iter_block(&loop_body, uid, col_kinds);
    let mut out = Vec::new();
    out.push(PreTok::synth(PreTokKind::LBrace, "{"));
    out.extend(pre);
    emit_prepared_driver_loops(prep.loop_kind, &[], lowered_body, &mut out);
    out.extend(post);
    out.push(PreTok::synth(PreTokKind::RBrace, "}"));
    out
}
