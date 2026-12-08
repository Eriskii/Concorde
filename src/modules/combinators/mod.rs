//! Section 6C: Option/Result combinator desugaring and turbofish-free generic free-function inference.

mod array_ext;
mod cmp_opt;
mod collections_ext;
mod expr_ty;
mod float_ext;
mod fmt_ext;
mod generic_infer;
mod lower;
mod map_bool_ext;
mod slice_ext;
mod sugar;
mod types;
mod vec_ext;

use std::collections::HashMap;

use crate::modules::flatten::scan_item_end;
use crate::modules::pretok::{
    Delim, PreTok, PreTokKind, find_fn_body_and_params, find_let_colon_eq, find_stmt_end, skip_balanced_group,
};
use crate::modules::syntax_desugar::desugar_destructured_let_ctrl;
use expr_ty::infer_expr_ty;
use generic_infer::infer_generic_fn_calls;
use lower::{is_comb_method_name, lower_comb_chain, try_parse_comb_chain};
use sugar::{is_sugar_method_name, try_lower_sugar_chain};
use types::{FnSigInfo, collect_top_level_fn_sigs, parse_fn_param_bindings};

pub(super) fn desugar_comb_expr(
    expr: &[PreTok],
    hoisted: &mut Vec<PreTok>,
    vars: &HashMap<String, Vec<PreTok>>,
    fn_sigs: &HashMap<String, FnSigInfo>,
    uid: &mut usize,
) -> Vec<PreTok> {
    let mut out = Vec::with_capacity(expr.len());
    let n = expr.len();
    let mut i = 0usize;
    while i < n {
        if expr[i].kind == PreTokKind::LBrace {
            let end = skip_balanced_group(expr, i);
            out.push(expr[i].clone());
            let mut iv = vars.clone();
            out.extend(desugar_comb_block(&expr[i + 1..end - 1], &mut iv, fn_sigs, uid));
            out.push(expr[end - 1].clone());
            i = end;
            continue;
        }
        // `std::mem::take(&mut place)` -> `__eris_mem_replace(&mut place, <default(T)>)`
        if expr[i].is_ident("__eris_mem_take") && i + 1 < n && expr[i + 1].kind == PreTokKind::LParen {
            let end = skip_balanced_group(expr, i + 1);
            let raw_arg = &expr[i + 2..end - 1];
            let arg_l = desugar_comb_expr(raw_arg, hoisted, vars, fn_sigs, uid);
            let ty = infer_expr_ty(raw_arg, vars, fn_sigs)
                .or_else(|| infer_expr_ty(&arg_l, vars, fn_sigs))
                .unwrap_or_else(|| vec![PreTok::ident("i64")]);
            let def_e = sugar::default_expr_for_ty(&ty);
            out.push(PreTok::ident("__eris_mem_replace"));
            out.push(PreTok::synth(PreTokKind::LParen, "("));
            out.extend(arg_l);
            out.push(PreTok::punct(","));
            out.extend(def_e);
            out.push(PreTok::synth(PreTokKind::RParen, ")"));
            i = end;
            continue;
        }
        // `std::mem::drop(x)` / prelude `drop(x)` -> `{ let __eris_drop_N = (x); }` (enforces Polonius move!)
        if (expr[i].is_ident("__eris_mem_drop")
            || (expr[i].is_ident("drop")
                && !fn_sigs.contains_key("drop")
                && (i == 0 || (!expr[i - 1].is_punct(".") && !expr[i - 1].is_punct("::")))))
            && i + 1 < n
            && expr[i + 1].kind == PreTokKind::LParen
        {
            let end = skip_balanced_group(expr, i + 1);
            let arg_l = desugar_comb_expr(&expr[i + 2..end - 1], hoisted, vars, fn_sigs, uid);
            let dv = format!("__eris_drop_{}", *uid);
            *uid += 1;
            out.extend(crate::modules::pretok::lex_pre_tokens(&format!("{{ let {} = (", dv)).unwrap());
            out.extend(arg_l);
            out.extend(crate::modules::pretok::lex_pre_tokens("); }").unwrap());
            i = end;
            continue;
        }
        // `std::cmp::{min_by, max_by, min_by_key, max_by_key}`
        if expr[i].kind == PreTokKind::Ident
            && expr[i].text.starts_with("__eris_cmp_")
            && let Some((lowered, end)) = slice_ext::try_lower_cmp_free_fns(expr, i, vars, fn_sigs, uid)
        {
            out.extend(lowered);
            i = end;
            continue;
        }
        // `__eris_fmt_spec(buf, expr, "spec")` / `__eris_print_spec(expr, "spec")` (Milestone 44)
        if (expr[i].is_ident("__eris_fmt_spec") || expr[i].is_ident("__eris_print_spec"))
            && let Some((lowered, end)) = fmt_ext::try_lower_fmt_spec_call(expr, i, hoisted, vars, fn_sigs, uid)
        {
            out.extend(lowered);
            i = end;
            continue;
        }
        // `__eris_col_ext_push` / `__eris_map_ext_insert` from collection `.extend(iter)` (Milestone 44)
        if (expr[i].is_ident("__eris_col_ext_push") || expr[i].is_ident("__eris_map_ext_insert"))
            && let Some((lowered, end)) = array_ext::try_lower_col_extend_helpers(expr, i, vars, fn_sigs, uid)
        {
            out.extend(lowered);
            i = end;
            continue;
        }
        // `__eris_vec_splice(v, range, rep)` emitted by `iter::cmp_ext` (Milestone 46)
        if expr[i].is_ident("__eris_vec_splice")
            && let Some((lowered, end)) = map_bool_ext::try_lower_vec_splice_helper(expr, i, vars, fn_sigs, uid)
        {
            out.extend(lowered);
            i = end;
            continue;
        }
        let after_member_op = i > 0 && (expr[i - 1].is_punct(".") || expr[i - 1].is_punct("::"));
        if !after_member_op && let Some(chain) = try_parse_comb_chain(expr, i, None, vars, fn_sigs) {
            let tmp = format!("__cb_t_{}", *uid);
            *uid += 1;
            let (lowered, _) = lower_comb_chain(&chain, None, vars, fn_sigs, uid);
            hoisted.push(PreTok::ident("let"));
            hoisted.push(PreTok::ident(&tmp));
            hoisted.push(PreTok::punct("="));
            hoisted.extend(lowered);
            hoisted.push(PreTok::punct(";"));
            out.push(PreTok::ident(&tmp));
            i = chain.end;
            continue;
        }
        if !after_member_op && let Some(sg) = try_lower_sugar_chain(expr, i, vars, fn_sigs, uid) {
            let tmp = format!("__cb_t_{}", *uid);
            *uid += 1;
            hoisted.push(PreTok::ident("let"));
            if sg.needs_mut_bind {
                hoisted.push(PreTok::ident("mut"));
            }
            hoisted.push(PreTok::ident(&tmp));
            if let Some(ref ot) = sg.out_ty
                && (sg.needs_mut_bind
                    || ot.first().is_some_and(|t| {
                        t.is_ident("Option") || t.is_ident("Result") || t.kind == PreTokKind::LBracket
                    }))
            {
                hoisted.push(PreTok::punct(":"));
                hoisted.extend(ot.iter().cloned());
            }
            hoisted.push(PreTok::punct("="));
            hoisted.extend(sg.lowered);
            hoisted.push(PreTok::punct(";"));
            out.push(PreTok::ident(&tmp));
            i = sg.end;
            continue;
        }
        out.push(expr[i].clone());
        i += 1;
    }
    out
}

pub(super) fn bind_simple_pat_ty(pat: &[PreTok], ty: &[PreTok], vars: &mut HashMap<String, Vec<PreTok>>) {
    if pat.len() == 1 && pat[0].kind == PreTokKind::Ident && pat[0].text != "_" {
        vars.insert(pat[0].text.clone(), ty.to_vec());
    } else if pat.len() == 2 && pat[0].is_ident("mut") && pat[1].kind == PreTokKind::Ident {
        vars.insert(pat[1].text.clone(), ty.to_vec());
    } else if pat.len() == 2 && pat[0].is_punct("&") && pat[1].kind == PreTokKind::Ident {
        vars.insert(pat[1].text.clone(), types::peel_ref_layers_ty(ty, 1));
    } else if pat.len() >= 2
        && pat[0].kind == PreTokKind::LParen
        && skip_balanced_group(pat, 0) == pat.len()
        && let Some(etys) = types::extract_tuple_tys(types::strip_ref_ty(ty).2)
    {
        for (ep, et) in crate::modules::pretok::split_top_level_commas(&pat[1..pat.len() - 1]).into_iter().zip(etys) {
            bind_simple_pat_ty(&ep, &et, vars);
        }
    }
}

fn infer_for_iter_elem_ty(
    iter_expr: &[PreTok],
    vars: &HashMap<String, Vec<PreTok>>,
    fn_sigs: &HashMap<String, FnSigInfo>,
) -> Option<Vec<PreTok>> {
    let mut core = iter_expr;
    let mut is_enum = false;
    let mut is_copied = false;
    let mut is_ref_iter = false;
    let mut is_mut_iter = false;
    loop {
        let n = core.len();
        if n >= 4
            && core[n - 4].is_punct(".")
            && core[n - 3].kind == PreTokKind::Ident
            && core[n - 2].kind == PreTokKind::LParen
            && core[n - 1].kind == PreTokKind::RParen
        {
            match core[n - 3].text.as_str() {
                "enumerate" => {
                    is_enum = true;
                    core = &core[..n - 4];
                    continue;
                }
                "copied" | "cloned" => {
                    is_copied = true;
                    core = &core[..n - 4];
                    continue;
                }
                "rev" => {
                    core = &core[..n - 4];
                    continue;
                }
                "iter" => {
                    is_ref_iter = true;
                    core = &core[..n - 4];
                    break;
                }
                "iter_mut" => {
                    is_mut_iter = true;
                    core = &core[..n - 4];
                    break;
                }
                "chars" => {
                    let c = vec![PreTok::ident("char")];
                    return Some(if is_enum {
                        crate::modules::pretok::lex_pre_tokens("(usize, char)").unwrap()
                    } else {
                        c
                    });
                }
                "bytes" => {
                    let b = vec![PreTok::ident("u8")];
                    return Some(if is_enum {
                        crate::modules::pretok::lex_pre_tokens("(usize, u8)").unwrap()
                    } else {
                        b
                    });
                }
                "lines" | "split_whitespace" | "split_ascii_whitespace" => {
                    return crate::modules::pretok::lex_pre_tokens(if is_enum { "(usize, &str)" } else { "&str" }).ok();
                }
                _ => break,
            }
        }
        if n >= 5 && core[n - 1].kind == PreTokKind::RParen {
            let mut d = 0usize;
            let mut lp = None;
            for idx in (0..n).rev() {
                if matches!(core[idx].kind, PreTokKind::RParen | PreTokKind::RBracket | PreTokKind::RBrace) {
                    d += 1;
                } else if Delim::from_open(core[idx].kind).is_some() {
                    d = d.saturating_sub(1);
                    if d == 0 {
                        lp = Some(idx);
                        break;
                    }
                }
            }
            if let Some(lp_i) = lp
                && lp_i >= 2
                && core[lp_i - 2].is_punct(".")
                && matches!(core[lp_i - 1].text.as_str(), "split" | "rsplit" | "split_terminator")
            {
                return crate::modules::pretok::lex_pre_tokens(if is_enum { "(usize, &str)" } else { "&str" }).ok();
            }
        }
        break;
    }
    let base_ty = infer_expr_ty(core, vars, fn_sigs)?;
    let (base_ref, base_mut, _) = types::strip_ref_ty(&base_ty);
    let el = collections_ext::extract_slice_like_elem_ty(&base_ty)?;
    let item_ty = if !is_copied && (is_mut_iter || (!is_ref_iter && base_ref && base_mut)) {
        let mut t = vec![PreTok::punct("&"), PreTok::ident("mut")];
        t.extend(el);
        t
    } else if !is_copied && (is_ref_iter || base_ref) {
        let mut t = vec![PreTok::punct("&")];
        t.extend(el);
        t
    } else {
        el
    };
    if is_enum {
        let mut t = vec![PreTok::synth(PreTokKind::LParen, "("), PreTok::ident("usize"), PreTok::punct(",")];
        t.extend(item_ty);
        t.push(PreTok::synth(PreTokKind::RParen, ")"));
        Some(t)
    } else {
        Some(item_ty)
    }
}

fn bind_for_loop_pat_ty(
    pat: &[PreTok],
    iter_expr: &[PreTok],
    vars: &mut HashMap<String, Vec<PreTok>>,
    fn_sigs: &HashMap<String, FnSigInfo>,
) {
    if let Some(el_ty) = infer_for_iter_elem_ty(iter_expr, vars, fn_sigs) {
        bind_simple_pat_ty(pat, &el_ty, vars);
    }
}

pub(super) fn desugar_comb_block(
    body: &[PreTok],
    vars: &mut HashMap<String, Vec<PreTok>>,
    fn_sigs: &HashMap<String, FnSigInfo>,
    uid: &mut usize,
) -> Vec<PreTok> {
    let mut out = Vec::with_capacity(body.len());
    let n = body.len();
    let mut i = 0usize;
    while i < n {
        let lbl_start = i;
        if i + 2 < n && body[i].kind == PreTokKind::Lifetime && body[i + 1].is_punct(":") {
            i += 2;
        }
        let label_toks = &body[lbl_start..i];
        if i >= n {
            out.extend_from_slice(label_toks);
            break;
        }
        if body[i].is_ident("for") || body[i].is_ident("while") || body[i].is_ident("loop") {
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
                let mut hdr_rewritten: Option<Vec<PreTok>> = None;
                if body[i].is_ident("for") {
                    let mut in_pos = None;
                    let mut pd = 0usize;
                    for (k, tok) in body[i + 1..lb].iter().enumerate() {
                        if Delim::from_open(tok.kind).is_some() {
                            pd += 1;
                        } else if matches!(tok.kind, PreTokKind::RParen | PreTokKind::RBracket | PreTokKind::RBrace) {
                            pd = pd.saturating_sub(1);
                        } else if pd == 0 && tok.is_ident("in") {
                            in_pos = Some(i + 1 + k);
                            break;
                        }
                    }
                    if let Some(ip) = in_pos {
                        let new_iter = desugar_comb_expr(&body[ip + 1..lb], &mut hoisted, vars, fn_sigs, uid);
                        if !hoisted.is_empty() {
                            let mut h = body[i..=ip].to_vec();
                            h.extend(new_iter);
                            h.push(body[lb].clone());
                            hdr_rewritten = Some(h);
                        }
                    }
                }
                out.extend(hoisted);
                out.extend_from_slice(label_toks);
                if let Some(h) = hdr_rewritten {
                    out.extend(h);
                } else {
                    out.extend_from_slice(&body[i..=lb]);
                }
                let mut iv = vars.clone();
                if body[i].is_ident("for") {
                    let mut in_pos = None;
                    let mut pd = 0usize;
                    for (k, tok) in body[i + 1..lb].iter().enumerate() {
                        if Delim::from_open(tok.kind).is_some() {
                            pd += 1;
                        } else if matches!(tok.kind, PreTokKind::RParen | PreTokKind::RBracket | PreTokKind::RBrace) {
                            pd = pd.saturating_sub(1);
                        } else if pd == 0 && tok.is_ident("in") {
                            in_pos = Some(i + 1 + k);
                            break;
                        }
                    }
                    if let Some(ip) = in_pos {
                        bind_for_loop_pat_ty(&body[i + 1..ip], &body[ip + 1..lb], &mut iv, fn_sigs);
                    }
                }
                out.extend(desugar_comb_block(&body[lb + 1..rb_end - 1], &mut iv, fn_sigs, uid));
                out.push(body[rb_end - 1].clone());
                i = rb_end;
                continue;
            }
        }
        if !label_toks.is_empty() {
            out.extend_from_slice(label_toks);
        }
        if body[i].kind == PreTokKind::LBrace {
            let end = skip_balanced_group(body, i);
            out.push(body[i].clone());
            let mut iv = vars.clone();
            out.extend(desugar_comb_block(&body[i + 1..end - 1], &mut iv, fn_sigs, uid));
            out.push(body[end - 1].clone());
            i = end;
            continue;
        }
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
                let cond = desugar_comb_expr(&body[i + 1..lb], &mut hoisted, vars, fn_sigs, uid);
                out.extend(hoisted);
                out.push(body[i].clone());
                out.extend(cond);
                out.push(body[lb].clone());
                let mut iv = vars.clone();
                out.extend(desugar_comb_block(&body[lb + 1..rb_end - 1], &mut iv, fn_sigs, uid));
                out.push(body[rb_end - 1].clone());
                i = rb_end;
                while i < n && body[i].is_ident("else") {
                    if i + 1 < n && body[i + 1].kind == PreTokKind::LBrace {
                        let eb_end = skip_balanced_group(body, i + 1);
                        out.push(body[i].clone());
                        out.push(body[i + 1].clone());
                        let mut ev = vars.clone();
                        out.extend(desugar_comb_block(&body[i + 2..eb_end - 1], &mut ev, fn_sigs, uid));
                        out.push(body[eb_end - 1].clone());
                        i = eb_end;
                        break;
                    } else if i + 1 < n && body[i + 1].is_ident("if") {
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
                        let mut ev = vars.clone();
                        out.extend(desugar_comb_block(&body[i + 1..end_chain], &mut ev, fn_sigs, uid));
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
                let scrut = desugar_comb_expr(&body[i + 1..lb], &mut hoisted, vars, fn_sigs, uid);
                out.extend(hoisted);
                out.push(body[i].clone());
                out.extend(scrut);
                out.push(body[lb].clone());
                let mut m = lb + 1;
                while m < rb_end - 1 {
                    if body[m].kind == PreTokKind::LBrace {
                        let aend = skip_balanced_group(body, m);
                        out.push(body[m].clone());
                        let mut av = vars.clone();
                        out.extend(desugar_comb_block(&body[m + 1..aend - 1], &mut av, fn_sigs, uid));
                        out.push(body[aend - 1].clone());
                        m = aend;
                    } else {
                        out.push(body[m].clone());
                        m += 1;
                    }
                }
                out.push(body[rb_end - 1].clone());
                i = rb_end;
                continue;
            }
        }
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

        // Regular statement up to depth-0 `;` or end of block
        let st_end = find_stmt_end(body, i);
        let has_semi = st_end < n && body[st_end].is_punct(";");
        let stmt = &body[i..st_end];

        if stmt.len() >= 4 && stmt[0].is_ident("let") {
            let (colon_pos, eq_pos) = find_let_colon_eq(stmt);
            if let Some(ep) = eq_pos {
                let rhs = &stmt[ep + 1..];
                let hint_ty = colon_pos.and_then(|cp| (cp + 1 < ep).then_some(&stmt[cp + 1..ep]));
                let pat_end = colon_pos.unwrap_or(ep);
                let pat = &stmt[1..pat_end];
                let vname = if pat.len() == 1 && pat[0].kind == PreTokKind::Ident {
                    Some(pat[0].text.clone())
                } else if pat.len() == 2 && pat[0].is_ident("mut") && pat[1].kind == PreTokKind::Ident {
                    Some(pat[1].text.clone())
                } else {
                    None
                };
                let tup_vnames: Option<Vec<Option<String>>> = if pat.len() >= 2
                    && pat[0].kind == PreTokKind::LParen
                    && skip_balanced_group(pat, 0) == pat.len()
                {
                    let elems = crate::modules::pretok::split_top_level_commas(&pat[1..pat.len() - 1]);
                    Some(
                        elems
                            .into_iter()
                            .map(|el| {
                                if el.len() == 1 && el[0].kind == PreTokKind::Ident && !el[0].is_ident("_") {
                                    Some(el[0].text.clone())
                                } else if el.len() == 2
                                    && el[0].is_ident("mut")
                                    && el[1].kind == PreTokKind::Ident
                                    && !el[1].is_ident("_")
                                {
                                    Some(el[1].text.clone())
                                } else {
                                    None
                                }
                            })
                            .collect(),
                    )
                } else {
                    None
                };

                if let Some(sg) = try_lower_sugar_chain(rhs, 0, vars, fn_sigs, uid)
                    && sg.end == rhs.len()
                {
                    if let Some(vn) = vname {
                        if let Some(ht) = hint_ty {
                            vars.insert(vn, ht.to_vec());
                        } else if let Some(ref ot) = sg.out_ty {
                            vars.insert(vn, ot.clone());
                        }
                    }
                    if hint_ty.is_none()
                        && sg.needs_mut_bind
                        && let Some(ref ot) = sg.out_ty
                    {
                        out.extend_from_slice(&stmt[..ep]);
                        out.push(PreTok::punct(":"));
                        out.extend(ot.iter().cloned());
                        out.push(stmt[ep].clone());
                    } else {
                        out.extend_from_slice(&stmt[..=ep]);
                    }
                    out.extend(sg.lowered);
                    if has_semi {
                        out.push(body[st_end].clone());
                    }
                    i = if has_semi { st_end + 1 } else { st_end };
                    continue;
                }
                if let Some(chain) = try_parse_comb_chain(rhs, 0, hint_ty, vars, fn_sigs)
                    && chain.end == rhs.len()
                {
                    let (lowered, out_ty) = lower_comb_chain(&chain, hint_ty, vars, fn_sigs, uid);
                    if let Some(vn) = vname {
                        if let Some(ht) = hint_ty {
                            vars.insert(vn, ht.to_vec());
                        } else if let Some(ot) = out_ty {
                            vars.insert(vn, ot);
                        }
                    }
                    out.extend_from_slice(&stmt[..=ep]);
                    out.extend(lowered);
                    if has_semi {
                        out.push(body[st_end].clone());
                    }
                    i = if has_semi { st_end + 1 } else { st_end };
                    continue;
                }
                let mut hoisted = Vec::new();
                let new_rhs = desugar_comb_expr(rhs, &mut hoisted, vars, fn_sigs, uid);
                if let Some(vn) = vname {
                    if let Some(ht) = hint_ty {
                        vars.insert(vn, ht.to_vec());
                    } else if let Some(inf) = infer_expr_ty(rhs, vars, fn_sigs) {
                        vars.insert(vn, inf);
                    }
                } else if let Some(tvs) = tup_vnames {
                    let rhs_ty = hint_ty.map(|h| h.to_vec()).or_else(|| infer_expr_ty(rhs, vars, fn_sigs));
                    if let Some(rt) = rhs_ty {
                        let (_, _, inner) = types::strip_ref_ty(&rt);
                        if let Some(etys) = types::extract_tuple_tys(inner) {
                            for (mn, et) in tvs.into_iter().zip(etys.into_iter()) {
                                if let Some(vn) = mn {
                                    vars.insert(vn, et);
                                }
                            }
                        }
                    }
                }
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

        if let Some(sg) = try_lower_sugar_chain(stmt, 0, vars, fn_sigs, uid)
            && sg.end == stmt.len()
        {
            out.extend(sg.lowered);
            if has_semi {
                out.push(body[st_end].clone());
            }
            i = if has_semi { st_end + 1 } else { st_end };
            continue;
        }
        if let Some(chain) = try_parse_comb_chain(stmt, 0, None, vars, fn_sigs)
            && chain.end == stmt.len()
        {
            let (lowered, _) = lower_comb_chain(&chain, None, vars, fn_sigs, uid);
            out.extend(lowered);
            if has_semi {
                out.push(body[st_end].clone());
            }
            i = if has_semi { st_end + 1 } else { st_end };
            continue;
        }

        let mut hoisted = Vec::new();
        let new_stmt = desugar_comb_expr(stmt, &mut hoisted, vars, fn_sigs, uid);
        out.extend(hoisted);
        out.extend(new_stmt);
        if has_semi {
            out.push(body[st_end].clone());
        }
        i = if has_semi { st_end + 1 } else { st_end };
    }
    out
}

fn desugar_option_result_combinators(tokens: &[PreTok], fn_sigs: &HashMap<String, FnSigInfo>) -> Vec<PreTok> {
    let has_any = tokens.iter().any(|t| {
        t.kind == PreTokKind::Ident
            && (is_comb_method_name(&t.text)
                || is_sugar_method_name(&t.text)
                || t.text.starts_with("__eris_cmp_")
                || matches!(
                    t.text.as_str(),
                    "__eris_mem_take"
                        | "__eris_mem_drop"
                        | "drop"
                        | "__eris_fmt_spec"
                        | "__eris_print_spec"
                        | "__eris_col_ext_push"
                        | "__eris_map_ext_insert"
                ))
    });
    if !has_any {
        return tokens.to_vec();
    }
    let mut out = Vec::with_capacity(tokens.len());
    let mut uid = 0usize;
    let n = tokens.len();
    let mut i = 0usize;
    while i < n {
        if tokens[i].is_ident("fn")
            && let Some((param_bounds, p, end)) = find_fn_body_and_params(tokens, i)
        {
            let mut vars = HashMap::new();
            if let Some((ps, pe)) = param_bounds {
                for (pn, pt) in parse_fn_param_bindings(&tokens[ps..pe]) {
                    vars.insert(pn, pt);
                }
            }
            out.extend_from_slice(&tokens[i..=p]);
            out.extend(desugar_comb_block(&tokens[p + 1..end - 1], &mut vars, fn_sigs, &mut uid));
            out.push(tokens[end - 1].clone());
            i = end;
            continue;
        }
        out.push(tokens[i].clone());
        i += 1;
    }
    out
}

pub(crate) fn desugar_combinators_and_infer_generics(tokens: &[PreTok]) -> Vec<PreTok> {
    let fn_sigs = collect_top_level_fn_sigs(tokens);
    let tokens = infer_generic_fn_calls(tokens, &fn_sigs);
    let tokens = desugar_option_result_combinators(&tokens, &fn_sigs);
    // Second pass handles chained sugar + combinators (e.g. `opt.take().map(...)` or `s.trim_matches(' ').cmp(&t)`).
    let tokens = desugar_option_result_combinators(&tokens, &fn_sigs);
    // Catch generic calls placed inside desugared combinator closure bodies!
    let tokens = infer_generic_fn_calls(&tokens, &fn_sigs);
    let mut dt_uid = 0usize;
    desugar_destructured_let_ctrl(&tokens, &mut dt_uid)
}
