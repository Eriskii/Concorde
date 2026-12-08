//! Function/block/expression walker for iterator pipelines, `for`-loop desugaring, and `Vec::retain`.

use std::collections::HashMap;

use super::IterVal;
use super::consumers::lower_iter_consumer_chain;
use super::lower::{emit_prepared_driver_loops, prepare_driver};
use super::lower_helpers::{
    chain_needs_nested_break_label, emit_closure_eval_block, emit_iter_adapters, emit_iter_val_bind,
    is_simple_lvalue_toks, rewrite_unlabeled_breaks,
};
use super::parse::{parse_iter_closure, try_parse_iter_chain};
use crate::modules::flatten::scan_item_end;
use crate::modules::pretok::{
    Delim, PreTok, PreTokKind, lex_pre_tokens, skip_balanced_group, split_iter_call_args, split_top_level_commas,
};

pub(super) fn desugar_iter_expr(
    expr: &[PreTok],
    hoisted: &mut Vec<PreTok>,
    uid: &mut usize,
    col_kinds: &HashMap<String, &'static str>,
) -> Vec<PreTok> {
    let mut out = Vec::with_capacity(expr.len());
    let n = expr.len();
    let mut i = 0usize;
    while i < n {
        if expr[i].is_ident("match") {
            let mut lb = i + 1;
            let mut d = 0usize;
            while lb < n {
                if expr[lb].kind == PreTokKind::LBrace && d == 0 {
                    break;
                }
                if Delim::from_open(expr[lb].kind).is_some() {
                    d += 1;
                } else if matches!(expr[lb].kind, PreTokKind::RParen | PreTokKind::RBracket | PreTokKind::RBrace) {
                    d = d.saturating_sub(1);
                }
                lb += 1;
            }
            if lb < n && expr[lb].kind == PreTokKind::LBrace {
                let rb_end = skip_balanced_group(expr, lb);
                let scrut = desugar_iter_expr(&expr[i + 1..lb], hoisted, uid, col_kinds);
                out.push(expr[i].clone());
                out.extend(scrut);
                out.push(expr[lb].clone());
                out.extend(super::gen_iter::desugar_iter_match_arms(&expr[lb + 1..rb_end - 1], uid, col_kinds));
                out.push(expr[rb_end - 1].clone());
                i = rb_end;
                continue;
            }
        }
        if expr[i].kind == PreTokKind::LBrace {
            let end = skip_balanced_group(expr, i);
            out.push(expr[i].clone());
            out.extend(desugar_iter_block(&expr[i + 1..end - 1], uid, col_kinds));
            out.push(expr[end - 1].clone());
            i = end;
            continue;
        }
        if let Some(chain) = try_parse_iter_chain(expr, i, true, col_kinds) {
            let tmp = format!("__it_t_{}", *uid);
            *uid += 1;
            let lowered = lower_iter_consumer_chain(&chain, None, uid, col_kinds);
            hoisted.push(PreTok::ident("let"));
            hoisted.push(PreTok::ident(&tmp));
            if let Some(kt) = super::cmp_ext::consumer_known_ret_ty(chain.consumer.as_ref()) {
                hoisted.push(PreTok::punct(":"));
                hoisted.push(PreTok::ident(kt));
            }
            hoisted.push(PreTok::punct("="));
            hoisted.extend(lowered);
            hoisted.push(PreTok::punct(";"));
            out.push(PreTok::ident(&tmp));
            i = chain.end;
            continue;
        }
        out.push(expr[i].clone());
        i += 1;
    }
    out
}

fn detect_col_kind(ty_or_expr: &[PreTok], is_ty: bool) -> Option<&'static str> {
    if is_ty {
        let mut p = 0usize;
        while p < ty_or_expr.len()
            && (ty_or_expr[p].is_punct("&") || ty_or_expr[p].is_ident("mut") || ty_or_expr[p].is_punct("'"))
        {
            if ty_or_expr[p].is_punct("'") && p + 1 < ty_or_expr.len() {
                p += 2;
            } else {
                p += 1;
            }
        }
        if p < ty_or_expr.len() {
            if ty_or_expr[p].is_ident("String") {
                return Some("String");
            }
            if ty_or_expr[p].is_ident("BTreeMap") {
                return Some("BTreeMap");
            }
            if ty_or_expr[p].is_ident("BTreeSet") {
                return Some("BTreeSet");
            }
            if ty_or_expr[p].is_ident("HashMap") {
                return Some("HashMap");
            }
            if ty_or_expr[p].is_ident("HashSet") {
                return Some("HashSet");
            }
            if ty_or_expr[p].is_ident("VecDeque") {
                return Some("VecDeque");
            }
        }
        return None;
    }
    if ty_or_expr.len() >= 2 && ty_or_expr[0].is_ident("String") && ty_or_expr[1].is_punct("::") {
        return Some("String");
    }
    if ty_or_expr.len() >= 4
        && ty_or_expr[0].kind == PreTokKind::LBrace
        && ty_or_expr.iter().take(8).any(|t| t.text.starts_with("__eris_fmt_"))
    {
        return Some("String");
    }
    // Check trailing `.to_string()`, `.to_lowercase()`, `.to_uppercase()`, `.repeat(...)`, `.replace(...)`, `.collect::<String>()`
    let n = ty_or_expr.len();
    if n >= 4 && ty_or_expr[n - 1].kind == PreTokKind::RParen {
        let mut d = 0usize;
        let mut lp = None;
        for idx in (0..n).rev() {
            if matches!(ty_or_expr[idx].kind, PreTokKind::RParen | PreTokKind::RBracket | PreTokKind::RBrace) {
                d += 1;
            } else if Delim::from_open(ty_or_expr[idx].kind).is_some() {
                d = d.saturating_sub(1);
                if d == 0 {
                    lp = Some(idx);
                    break;
                }
            }
        }
        if let Some(lp_i) = lp {
            if lp_i >= 2 && ty_or_expr[lp_i - 2].is_punct(".") {
                let m = ty_or_expr[lp_i - 1].text.as_str();
                if matches!(
                    m,
                    "to_string"
                        | "to_lowercase"
                        | "to_uppercase"
                        | "to_ascii_lowercase"
                        | "to_ascii_uppercase"
                        | "repeat"
                        | "replace"
                ) {
                    return Some("String");
                }
            }
            if lp_i >= 5
                && ty_or_expr[lp_i - 1].is_punct(">")
                && ty_or_expr[lp_i - 2].is_ident("String")
                && ty_or_expr[lp_i - 3].is_punct("<")
                && ty_or_expr[lp_i - 4].is_punct("::")
                && ty_or_expr[lp_i - 5].is_ident("collect")
            {
                return Some("String");
            }
        }
    }
    for t in ty_or_expr {
        if t.is_ident("BTreeMap") {
            return Some("BTreeMap");
        }
        if t.is_ident("BTreeSet") {
            return Some("BTreeSet");
        }
        if t.is_ident("HashMap") {
            return Some("HashMap");
        }
        if t.is_ident("HashSet") {
            return Some("HashSet");
        }
        if t.is_ident("VecDeque") {
            return Some("VecDeque");
        }
    }
    None
}

/// Try to lower a statement `<recv>.retain(|pat| pred)` into in-place `Vec` compaction or `String` UTF-8 char filter.
fn try_desugar_vec_retain(
    stmt: &[PreTok],
    uid: &mut usize,
    col_kinds: &HashMap<String, &'static str>,
) -> Option<Vec<PreTok>> {
    let n = stmt.len();
    if n < 6 || stmt[n - 1].kind != PreTokKind::RParen {
        return None;
    }
    // Locate matching `(` for trailing `)`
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
    if lp < 2 || !stmt[lp - 2].is_punct(".") || !stmt[lp - 1].is_ident("retain") {
        return None;
    }
    let recv = &stmt[..lp - 2];
    if !is_simple_lvalue_toks(recv) {
        return None;
    }
    let arg_slice = &stmt[lp + 1..n - 1];
    let parts = split_iter_call_args(arg_slice);
    if parts.len() != 1 {
        return None;
    }
    let cl = parse_iter_closure(&parts[0])?;
    if let Some(col_ret) = super::lower_ext::try_desugar_collection_retain(recv, &cl, uid, col_kinds) {
        return Some(col_ret);
    }
    if cl.params.len() != 1 {
        return None;
    }
    let id = *uid;
    *uid += 1;
    let is_str_recv =
        recv.len() == 1 && recv[0].kind == PreTokKind::Ident && col_kinds.get(&recv[0].text) == Some(&"String");
    if is_str_recv {
        let sv = format!("__ret_s_{}", id);
        let cv = format!("__ret_c_{}", id);
        let kv = format!("__ret_keep_{}", id);
        let mut out = Vec::new();
        out.extend(lex_pre_tokens(&format!("{{ let mut {} = String::with_capacity(", sv)).unwrap());
        out.extend_from_slice(recv);
        out.extend(lex_pre_tokens(&format!(".len()); for {} in ", cv)).unwrap());
        out.extend_from_slice(recv);
        out.extend(lex_pre_tokens(&format!(".chars() {{ let {}: bool = {{", kv)).unwrap());
        emit_iter_val_bind(&cl.params[0], &IterVal::Var(cv.clone(), false), false, &mut out);
        emit_closure_eval_block(&cl.body, &mut out);
        out.extend(lex_pre_tokens(&format!("}}; if {} {{ {}.push({}); }} }} ", kv, sv, cv)).unwrap());
        out.extend_from_slice(recv);
        out.extend(lex_pre_tokens(".clear(); ").unwrap());
        out.extend_from_slice(recv);
        out.extend(lex_pre_tokens(&format!(".push_str({}.as_str()); }}", sv)).unwrap());
        return Some(out);
    }
    let wv = format!("__ret_w_{}", id);
    let lv = format!("__ret_len_{}", id);
    let rv = format!("__ret_r_{}", id);
    let vv = format!("__ret_v_{}", id);
    let rf = format!("__ret_ref_{}", id);
    let kv = format!("__ret_keep_{}", id);
    let mut out = Vec::new();
    out.extend(lex_pre_tokens(&format!("{{ let mut {}: usize = 0usize; let {}: usize = ", wv, lv)).unwrap());
    out.extend_from_slice(recv);
    out.extend(lex_pre_tokens(&format!(".len(); for {} in 0usize..{} {{ let {} = ", rv, lv, vv)).unwrap());
    out.extend_from_slice(recv);
    out.extend(lex_pre_tokens(&format!("[{}]; let {}: bool = {{ let {} = &{};", rv, kv, rf, vv)).unwrap());
    emit_iter_val_bind(&cl.params[0], &IterVal::Var(rf, true), false, &mut out);
    emit_closure_eval_block(&cl.body, &mut out);
    out.extend(lex_pre_tokens(&format!("}}; if {} {{ if {} != {} {{ ", kv, wv, rv)).unwrap());
    out.extend_from_slice(recv);
    out.extend(lex_pre_tokens(&format!("[{}] = {}; }} {} += 1usize; }} }} ", wv, vv, wv)).unwrap());
    out.extend_from_slice(recv);
    out.extend(lex_pre_tokens(&format!(".truncate({}); }}", wv)).unwrap());
    Some(out)
}

/// Desugar iterator chains inside a statement block `{ ... }`.
pub(super) fn desugar_iter_block(
    body: &[PreTok],
    uid: &mut usize,
    parent_col_kinds: &HashMap<String, &'static str>,
) -> Vec<PreTok> {
    let mut col_kinds = parent_col_kinds.clone();
    let mut out = Vec::with_capacity(body.len());
    let n = body.len();
    let mut i = 0usize;

    while i < n {
        // 1. Optional loop label `'lbl:` before `for` / `while` / `loop`
        let lbl_start = i;
        if i + 2 < n && body[i].kind == PreTokKind::Lifetime && body[i + 1].is_punct(":") {
            i += 2;
        }
        let label_toks = &body[lbl_start..i];

        if i >= n {
            out.extend_from_slice(label_toks);
            break;
        }

        // 2. `for <pat> in <iter_expr> { <loop_body> }`
        if body[i].is_ident("for") {
            let mut in_pos = i + 1;
            let mut d = 0usize;
            while in_pos < n {
                if Delim::from_open(body[in_pos].kind).is_some() {
                    d += 1;
                } else if matches!(body[in_pos].kind, PreTokKind::RParen | PreTokKind::RBracket | PreTokKind::RBrace) {
                    d = d.saturating_sub(1);
                } else if d == 0 && body[in_pos].is_ident("in") {
                    break;
                }
                in_pos += 1;
            }
            let mut lb = in_pos + 1;
            let mut ld = 0usize;
            while lb < n {
                if body[lb].kind == PreTokKind::LBrace && ld == 0 {
                    break;
                }
                if Delim::from_open(body[lb].kind).is_some() {
                    ld += 1;
                } else if matches!(body[lb].kind, PreTokKind::RParen | PreTokKind::RBracket | PreTokKind::RBrace) {
                    ld = ld.saturating_sub(1);
                }
                lb += 1;
            }
            if in_pos < n && lb < n && body[lb].kind == PreTokKind::LBrace {
                let rb_end = skip_balanced_group(body, lb);
                let pat = &body[i + 1..in_pos];
                let iter_expr = &body[in_pos + 1..lb];
                let inner_body = desugar_iter_block(&body[lb + 1..rb_end - 1], uid, &col_kinds);
                if let Some(chain) = try_parse_iter_chain(iter_expr, 0, false, &col_kinds) {
                    if chain.end == iter_expr.len() {
                        let user_lbl = if label_toks.len() == 2 && label_toks[0].kind == PreTokKind::Lifetime {
                            Some(label_toks[0].text.as_str())
                        } else {
                            None
                        };
                        let mut pre = Vec::new();
                        let mut ad_body = Vec::new();
                        let needs_lbl = chain_needs_nested_break_label(&chain);
                        let prep = prepare_driver(&chain.driver, user_lbl, needs_lbl, &col_kinds, uid, &mut pre);
                        let break_lbl = prep.break_lbl.as_deref();
                        let (cur_val, _, open_nested) =
                            emit_iter_adapters(&chain, prep.init_val, break_lbl, uid, &mut pre, &mut ad_body);
                        let mut full_body = ad_body;
                        emit_iter_val_bind(pat, &cur_val, false, &mut full_body);
                        if let Some(lbl) = break_lbl {
                            full_body.extend(rewrite_unlabeled_breaks(&inner_body, lbl));
                        } else {
                            full_body.extend(inner_body);
                        }
                        for _ in 0..open_nested {
                            full_body.push(PreTok::synth(PreTokKind::RBrace, "}"));
                        }
                        let full_body = desugar_iter_block(&full_body, uid, &col_kinds);
                        out.push(PreTok::synth(PreTokKind::LBrace, "{"));
                        out.extend(pre);
                        emit_prepared_driver_loops(prep.loop_kind, label_toks, full_body, &mut out);
                        out.push(PreTok::synth(PreTokKind::RBrace, "}"));
                        i = rb_end;
                        continue;
                    }
                }
                // Desugar non-`.enumerate()` tuple-pattern `for` loops:
                // `for (a, b) in expr { ... }` / `for &(a, b) in expr { ... }`
                let is_enum_iter = super::parse::strip_trailing_zero_arg_method(iter_expr, "enumerate").is_some();
                let is_ref_tup_pat = pat.len() >= 2 && pat[0].is_punct("&") && pat[1].kind == PreTokKind::LParen;
                let is_val_tup_pat = !pat.is_empty() && pat[0].kind == PreTokKind::LParen;
                if !is_enum_iter && (is_ref_tup_pat || is_val_tup_pat) {
                    let tv = format!("__ft_{}", *uid);
                    *uid += 1;
                    out.extend_from_slice(label_toks);
                    out.push(PreTok::ident("for"));
                    if is_ref_tup_pat {
                        out.push(PreTok::punct("&"));
                    }
                    out.push(PreTok::ident(&tv));
                    out.push(PreTok::ident("in"));
                    out.extend_from_slice(iter_expr);
                    out.push(PreTok::synth(PreTokKind::LBrace, "{"));
                    out.push(PreTok::ident("let"));
                    if is_ref_tup_pat {
                        out.extend_from_slice(&pat[1..]);
                    } else {
                        out.extend_from_slice(pat);
                    }
                    out.push(PreTok::punct("="));
                    out.push(PreTok::ident(&tv));
                    out.push(PreTok::punct(";"));
                    out.extend(inner_body);
                    out.push(PreTok::synth(PreTokKind::RBrace, "}"));
                    i = rb_end;
                    continue;
                }
                out.extend_from_slice(label_toks);
                out.extend_from_slice(&body[i..=lb]);
                out.extend(inner_body);
                out.push(body[rb_end - 1].clone());
                i = rb_end;
                continue;
            }
        }

        // 3. `while` / `loop`: preserve condition un-hoisted, recursively desugar loop body
        if body[i].is_ident("while") || body[i].is_ident("loop") {
            let mut lb = i + 1;
            let mut d = 0usize;
            while lb < n {
                if body[lb].kind == PreTokKind::LBrace && d == 0 {
                    break;
                }
                if Delim::from_open(body[lb].kind).is_some() {
                    d += 1;
                } else if matches!(body[lb].kind, PreTokKind::RParen | PreTokKind::RBracket | PreTokKind::RBrace) {
                    d = d.saturating_sub(1);
                }
                lb += 1;
            }
            if lb < n && body[lb].kind == PreTokKind::LBrace {
                let rb_end = skip_balanced_group(body, lb);
                out.extend_from_slice(label_toks);
                out.extend_from_slice(&body[i..=lb]);
                out.extend(desugar_iter_block(&body[lb + 1..rb_end - 1], uid, &col_kinds));
                out.push(body[rb_end - 1].clone());
                i = rb_end;
                continue;
            }
        }

        if !label_toks.is_empty() {
            out.extend_from_slice(label_toks);
        }

        // 4. Bare nested block `{ ... }`
        if body[i].kind == PreTokKind::LBrace {
            let end = skip_balanced_group(body, i);
            out.push(body[i].clone());
            out.extend(desugar_iter_block(&body[i + 1..end - 1], uid, &col_kinds));
            out.push(body[end - 1].clone());
            i = end;
            continue;
        }

        // 5. `if` / `else if` / `else`
        if body[i].is_ident("if") {
            let mut lb = i + 1;
            let mut d = 0usize;
            while lb < n {
                if body[lb].kind == PreTokKind::LBrace && d == 0 {
                    break;
                }
                if Delim::from_open(body[lb].kind).is_some() {
                    d += 1;
                } else if matches!(body[lb].kind, PreTokKind::RParen | PreTokKind::RBracket | PreTokKind::RBrace) {
                    d = d.saturating_sub(1);
                }
                lb += 1;
            }
            if lb < n && body[lb].kind == PreTokKind::LBrace {
                let rb_end = skip_balanced_group(body, lb);
                let mut hoisted = Vec::new();
                let cond = desugar_iter_expr(&body[i + 1..lb], &mut hoisted, uid, &col_kinds);
                out.extend(hoisted);
                out.push(body[i].clone());
                out.extend(cond);
                out.push(body[lb].clone());
                out.extend(desugar_iter_block(&body[lb + 1..rb_end - 1], uid, &col_kinds));
                out.push(body[rb_end - 1].clone());
                i = rb_end;
                while i < n && body[i].is_ident("else") {
                    if i + 1 < n && body[i + 1].kind == PreTokKind::LBrace {
                        let eb_end = skip_balanced_group(body, i + 1);
                        out.push(body[i].clone());
                        out.push(body[i + 1].clone());
                        out.extend(desugar_iter_block(&body[i + 2..eb_end - 1], uid, &col_kinds));
                        out.push(body[eb_end - 1].clone());
                        i = eb_end;
                        break;
                    } else if i + 1 < n && body[i + 1].is_ident("if") {
                        // Rewrite `else if ...` as `else { if ... }` via recursive `desugar_iter_block`!
                        let mut end_chain = i + 1;
                        while end_chain < n {
                            if body[end_chain].is_ident("if") {
                                let mut clb = end_chain + 1;
                                let mut cd = 0usize;
                                while clb < n {
                                    if body[clb].kind == PreTokKind::LBrace && cd == 0 {
                                        break;
                                    }
                                    if Delim::from_open(body[clb].kind).is_some() {
                                        cd += 1;
                                    } else if matches!(
                                        body[clb].kind,
                                        PreTokKind::RParen | PreTokKind::RBracket | PreTokKind::RBrace
                                    ) {
                                        cd = cd.saturating_sub(1);
                                    }
                                    clb += 1;
                                }
                                if clb < n && body[clb].kind == PreTokKind::LBrace {
                                    end_chain = skip_balanced_group(body, clb);
                                    if end_chain < n && body[end_chain].is_ident("else") {
                                        if end_chain + 1 < n && body[end_chain + 1].kind == PreTokKind::LBrace {
                                            end_chain = skip_balanced_group(body, end_chain + 1);
                                            break;
                                        } else if end_chain + 1 < n && body[end_chain + 1].is_ident("if") {
                                            end_chain += 1;
                                            continue;
                                        }
                                    }
                                }
                            }
                            break;
                        }
                        out.push(body[i].clone());
                        out.push(PreTok::synth(PreTokKind::LBrace, "{"));
                        out.extend(desugar_iter_block(&body[i + 1..end_chain], uid, &col_kinds));
                        out.push(PreTok::synth(PreTokKind::RBrace, "}"));
                        i = end_chain;
                        break;
                    } else {
                        break;
                    }
                }
                continue;
            }
        }

        // 6. `match <scrut> { ... }`
        if body[i].is_ident("match") {
            let mut lb = i + 1;
            let mut d = 0usize;
            while lb < n {
                if body[lb].kind == PreTokKind::LBrace && d == 0 {
                    break;
                }
                if Delim::from_open(body[lb].kind).is_some() {
                    d += 1;
                } else if matches!(body[lb].kind, PreTokKind::RParen | PreTokKind::RBracket | PreTokKind::RBrace) {
                    d = d.saturating_sub(1);
                }
                lb += 1;
            }
            if lb < n && body[lb].kind == PreTokKind::LBrace {
                let rb_end = skip_balanced_group(body, lb);
                let mut hoisted = Vec::new();
                let scrut = desugar_iter_expr(&body[i + 1..lb], &mut hoisted, uid, &col_kinds);
                out.extend(hoisted);
                out.push(body[i].clone());
                out.extend(scrut);
                out.push(body[lb].clone());
                out.extend(super::gen_iter::desugar_iter_match_arms(&body[lb + 1..rb_end - 1], uid, &col_kinds));
                out.push(body[rb_end - 1].clone());
                i = rb_end;
                continue;
            }
        }

        // 7. Nested `fn` / `struct` / `enum` / `impl` inside a block: skip item header and desugar fn body if any
        if body[i].is_ident("struct")
            || body[i].is_ident("enum")
            || body[i].is_ident("const")
            || body[i].is_ident("static")
            || body[i].is_ident("type")
        {
            let end = scan_item_end(body, i);
            out.extend_from_slice(&body[i..end]);
            i = end;
            continue;
        }

        // 8. Regular statement terminated by depth-0 `;` (or final tail expression of block!)
        let mut st_end = i;
        let mut d = 0usize;
        while st_end < n {
            if Delim::from_open(body[st_end].kind).is_some() {
                d += 1;
            } else if matches!(body[st_end].kind, PreTokKind::RParen | PreTokKind::RBracket | PreTokKind::RBrace) {
                d = d.saturating_sub(1);
            } else if d == 0 && body[st_end].is_punct(";") {
                break;
            }
            st_end += 1;
        }
        let has_semi = st_end < n && body[st_end].is_punct(";");
        let stmt = &body[i..st_end];

        // Special case: `let [mut] pat [: Ty] = <entire_consumer_chain>;` (passes `hint_ty` directly!)
        if stmt.len() >= 4 && stmt[0].is_ident("let") {
            let mut eq_pos = None;
            let mut colon_pos = None;
            let mut sd = 0usize;
            for (idx, t) in stmt.iter().enumerate().skip(1) {
                if Delim::from_open(t.kind).is_some() {
                    sd += 1;
                } else if matches!(t.kind, PreTokKind::RParen | PreTokKind::RBracket | PreTokKind::RBrace) {
                    sd = sd.saturating_sub(1);
                } else if sd == 0 {
                    if t.is_punct(":") && colon_pos.is_none() {
                        colon_pos = Some(idx);
                    } else if t.is_punct("=") {
                        eq_pos = Some(idx);
                        break;
                    }
                }
            }
            if let Some(ep) = eq_pos {
                let rhs = &stmt[ep + 1..];
                let hint_ty = colon_pos.and_then(|cp| (cp + 1 < ep).then_some(&stmt[cp + 1..ep]));
                // Track `let [mut] name [: BTreeMap/BTreeSet/String] = ...` for sorted `.iter()` / `String::retain` dispatch!
                let name_idx = if stmt.len() > 2 && stmt[1].is_ident("mut") { 2 } else { 1 };
                if name_idx < ep && stmt[name_idx].kind == PreTokKind::Ident {
                    let bkind = hint_ty
                        .and_then(|t| detect_col_kind(t, true))
                        .or_else(|| detect_col_kind(rhs, false))
                        .or_else(|| {
                            if rhs.len() == 1 && rhs[0].kind == PreTokKind::Ident {
                                col_kinds.get(&rhs[0].text).copied()
                            } else if rhs.len() == 5
                                && rhs[0].kind == PreTokKind::Ident
                                && rhs[1].is_punct(".")
                                && rhs[2].is_ident("clone")
                                && rhs[3].kind == PreTokKind::LParen
                                && rhs[4].kind == PreTokKind::RParen
                            {
                                col_kinds.get(&rhs[0].text).copied()
                            } else {
                                None
                            }
                        });
                    if let Some(ck) = bkind {
                        col_kinds.insert(stmt[name_idx].text.clone(), ck);
                    } else {
                        col_kinds.remove(&stmt[name_idx].text);
                    }
                }
                if let Some(chain) = try_parse_iter_chain(rhs, 0, true, &col_kinds) {
                    if chain.end == rhs.len() {
                        if hint_ty.is_none()
                            && let Some(kt) = super::cmp_ext::consumer_known_ret_ty(chain.consumer.as_ref())
                        {
                            out.extend_from_slice(&stmt[..ep]);
                            out.push(PreTok::punct(":"));
                            out.push(PreTok::ident(kt));
                            out.push(stmt[ep].clone());
                        } else {
                            out.extend_from_slice(&stmt[..=ep]);
                        }
                        out.extend(lower_iter_consumer_chain(&chain, hint_ty, uid, &col_kinds));
                        if has_semi {
                            out.push(body[st_end].clone());
                        }
                        i = if has_semi { st_end + 1 } else { st_end };
                        continue;
                    }
                }
                let mut hoisted = Vec::new();
                let new_rhs = desugar_iter_expr(rhs, &mut hoisted, uid, &col_kinds);
                if !hoisted.is_empty() {
                    out.extend_from_slice(&stmt[..=ep]);
                    out.push(PreTok::synth(PreTokKind::LBrace, "{"));
                    out.extend(hoisted);
                    out.extend(new_rhs);
                    out.push(PreTok::synth(PreTokKind::RBrace, "}"));
                } else {
                    out.extend_from_slice(&stmt[..=ep]);
                    out.extend(new_rhs);
                }
                if has_semi {
                    out.push(body[st_end].clone());
                }
                i = if has_semi { st_end + 1 } else { st_end };
                continue;
            }
        }

        // Special case: `v.retain(|&x| pred);` / `s.retain(|c| pred);`
        if let Some(ret_blk) = try_desugar_vec_retain(stmt, uid, &col_kinds) {
            out.extend(ret_blk);
            if has_semi {
                out.push(body[st_end].clone());
            }
            i = if has_semi { st_end + 1 } else { st_end };
            continue;
        }
        // Special case: `col.extend(iter);` for `Vec`, `String`, `VecDeque`, `HashSet`, `BTreeSet`, `HashMap`, `BTreeMap`
        if let Some(ext_blk) = super::gen_iter::try_desugar_col_extend(stmt, uid, &col_kinds) {
            out.extend(ext_blk);
            if has_semi {
                out.push(body[st_end].clone());
            }
            i = if has_semi { st_end + 1 } else { st_end };
            continue;
        }

        // Special case: standalone consumer expression statement (`arr.iter().for_each(...);` or tail expression)
        if let Some(chain) = try_parse_iter_chain(stmt, 0, true, &col_kinds) {
            if chain.end == stmt.len() {
                out.extend(lower_iter_consumer_chain(&chain, None, uid, &col_kinds));
                if has_semi {
                    out.push(body[st_end].clone());
                }
                i = if has_semi { st_end + 1 } else { st_end };
                continue;
            }
        }

        let mut hoisted = Vec::new();
        let new_stmt = desugar_iter_expr(stmt, &mut hoisted, uid, &col_kinds);
        out.extend(hoisted);
        out.extend(new_stmt);
        if has_semi {
            out.push(body[st_end].clone());
        }
        i = if has_semi { st_end + 1 } else { st_end };
    }
    out
}

fn collect_fn_param_btree_kinds(sig: &[PreTok]) -> HashMap<String, &'static str> {
    let mut map = HashMap::new();
    let Some(lp) = sig.iter().position(|t| t.kind == PreTokKind::LParen) else {
        return map;
    };
    let rp_end = skip_balanced_group(sig, lp);
    if rp_end <= lp + 2 {
        return map;
    }
    for param in split_top_level_commas(&sig[lp + 1..rp_end - 1]) {
        if let Some(col) = param.iter().position(|t| t.is_punct(":")) {
            let name_idx = if !param.is_empty() && param[0].is_ident("mut") { 1 } else { 0 };
            if name_idx < col && param[name_idx].kind == PreTokKind::Ident {
                if let Some(ck) = detect_col_kind(&param[col + 1..], true) {
                    map.insert(param[name_idx].text.clone(), ck);
                }
            }
        }
    }
    map
}

/// Desugar functional Rust iterator pipelines (`.iter().filter(...).map(...).sum()`, `.count()`,
/// `.any()`, `.all()`, `.position()`, `.find()`, `.fold()`, `.for_each()`, `.collect()`, `.min()`,
/// `.max()`, `.nth()`, `.last()`, `.skip()`, `.take()`, `.step_by()`, `.copied()`, `.filter_map()`,
/// `.flat_map()`, `.flatten()`, `.zip()`, `.chain()`, `BTreeMap`/`BTreeSet` sorted iteration, & `Vec::retain()`)
/// into zero-overhead native `for` loops compiled through GPU borrowck, GPU frontend, MIR opt, and ARM64.
pub(crate) fn desugar_iterator_chains(tokens: &[PreTok]) -> Vec<PreTok> {
    let has_any = tokens.iter().any(|t| {
        t.kind == PreTokKind::Ident
            && matches!(
                t.text.as_str(),
                "sum"
                    | "product"
                    | "count"
                    | "any"
                    | "all"
                    | "position"
                    | "fold"
                    | "reduce"
                    | "for_each"
                    | "collect"
                    | "partition"
                    | "unzip"
                    | "filter"
                    | "filter_map"
                    | "map_while"
                    | "cycle"
                    | "flat_map"
                    | "flatten"
                    | "map"
                    | "skip"
                    | "take"
                    | "take_while"
                    | "skip_while"
                    | "inspect"
                    | "scan"
                    | "step_by"
                    | "nth"
                    | "last"
                    | "find"
                    | "min"
                    | "max"
                    | "min_by"
                    | "max_by"
                    | "min_by_key"
                    | "max_by_key"
                    | "rfind"
                    | "rposition"
                    | "find_map"
                    | "char_indices"
                    | "rsplit"
                    | "splitn"
                    | "rsplitn"
                    | "split_terminator"
                    | "rsplit_terminator"
                    | "split_inclusive"
                    | "split_ascii_whitespace"
                    | "match_indices"
                    | "zip"
                    | "chain"
                    | "keys"
                    | "values"
                    | "into_keys"
                    | "into_values"
                    | "union"
                    | "intersection"
                    | "difference"
                    | "symmetric_difference"
                    | "retain"
                    | "extend"
                    | "BTreeMap"
                    | "BTreeSet"
                    | "HashMap"
                    | "HashSet"
                    | "VecDeque"
                    | "BinaryHeap"
                    | "__eris_iter_once"
                    | "__eris_iter_repeat"
                    | "__eris_iter_repeat_n"
                    | "__eris_iter_empty"
                    | "__eris_iter_successors"
                    | "__eris_iter_from_fn"
            )
    });
    if !has_any {
        return tokens.to_vec();
    }

    let mut out = Vec::with_capacity(tokens.len());
    let mut uid = 0usize;
    let n = tokens.len();
    let mut i = 0usize;
    while i < n {
        if tokens[i].is_ident("fn") {
            let mut p = i + 1;
            let mut d = 0usize;
            while p < n {
                if d == 0 && (tokens[p].kind == PreTokKind::LBrace || tokens[p].is_punct(";")) {
                    break;
                }
                if Delim::from_open(tokens[p].kind).is_some() {
                    d += 1;
                } else if matches!(tokens[p].kind, PreTokKind::RParen | PreTokKind::RBracket | PreTokKind::RBrace) {
                    d = d.saturating_sub(1);
                }
                p += 1;
            }
            if p < n && tokens[p].kind == PreTokKind::LBrace {
                let end = skip_balanced_group(tokens, p);
                let col_kinds = collect_fn_param_btree_kinds(&tokens[i..p]);
                out.extend_from_slice(&tokens[i..=p]);
                out.extend(desugar_iter_block(&tokens[p + 1..end - 1], &mut uid, &col_kinds));
                out.push(tokens[end - 1].clone());
                i = end;
                continue;
            }
        }
        out.push(tokens[i].clone());
        i += 1;
    }
    out
}
