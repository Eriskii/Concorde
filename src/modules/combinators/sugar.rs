//! High-level stdlib sugar lowering (Milestone 30):
//! 1. `HashMap`/`BTreeMap` `.entry(k)` chains (`.and_modify()`, `.or_insert()`, `.or_insert_with()`,
//!    `.or_insert_with_key()`, `.or_default()`) with exact eager/lazy semantics and Polonius borrowck safety.
//! 2. `str::trim_matches` / `trim_start_matches` / `trim_end_matches` for `char`, `&str`, and `|c| pred` closures.

use std::collections::HashMap;

use super::desugar_comb_expr;
use super::expr_ty::infer_expr_ty;
use super::types::{FnSigInfo, extract_generic_args, strip_ref_ty};
use crate::modules::iter::{emit_closure_eval_block, emit_iter_pat_bind, parse_iter_closure, parse_opt_turbofish};
use crate::modules::pretok::{PreTok, PreTokKind, lex_pre_tokens, skip_balanced_group, split_iter_call_args};

pub(super) struct ParsedSugar {
    pub(super) end: usize,
    pub(super) lowered: Vec<PreTok>,
    pub(super) out_ty: Option<Vec<PreTok>>,
    pub(super) needs_mut_bind: bool,
}

pub(super) fn is_sugar_method_name(name: &str) -> bool {
    matches!(
        name,
        "entry"
            | "trim_matches"
            | "trim_start_matches"
            | "trim_end_matches"
            | "cmp"
            | "partial_cmp"
            | "lt"
            | "le"
            | "gt"
            | "ge"
            | "sort"
            | "then_with"
            | "sort_by"
            | "sort_by_key"
            | "take"
            | "replace"
            | "get_or_insert"
            | "get_or_insert_with"
            | "drain"
            | "resize_with"
            | "dedup_by"
            | "dedup_by_key"
            | "binary_search_by"
            | "binary_search_by_key"
            | "starts_with"
            | "ends_with"
            | "strip_prefix"
            | "strip_suffix"
            | "replace_range"
            | "join"
            | "concat"
            | "copy_from_slice"
            | "clone_from_slice"
            | "partition_point"
            | "first"
            | "last"
            | "first_mut"
            | "last_mut"
            | "split_first"
            | "split_last"
            | "split_first_mut"
            | "split_last_mut"
            | "is_char_boundary"
            | "retain_mut"
            | "replacen"
            | "find"
            | "rfind"
            | "clone"
            | "get"
            | "get_mut"
            | "split_at_checked"
            | "is_sorted_by"
            | "is_sorted_by_key"
            | "pop_if"
            | "map"
            | "fill_with"
            | "swap_with_slice"
            | "extend_from_within"
            | "chunks_exact"
            | "rchunks_exact"
    ) || super::float_ext::is_float_ext_method_name(name)
        || super::map_bool_ext::is_map_bool_ext_method_name(name)
}

fn is_sugar_call_at(tokens: &[PreTok], dot_pos: usize) -> bool {
    let n = tokens.len();
    if dot_pos + 2 >= n
        || !tokens[dot_pos].is_punct(".")
        || tokens[dot_pos + 1].kind != PreTokKind::Ident
        || tokens[dot_pos + 2].kind != PreTokKind::LParen
    {
        return false;
    }
    let mname = tokens[dot_pos + 1].text.as_str();
    if !is_sugar_method_name(mname) {
        return false;
    }
    let after = skip_balanced_group(tokens, dot_pos + 2);
    let inner = &tokens[dot_pos + 3..after - 1];
    let argc = if inner.is_empty() { 0 } else { split_iter_call_args(inner).len() };
    if let Some(exp) = super::float_ext::float_ext_arity(mname) {
        return argc == exp;
    }
    match mname {
        "sort" | "take" | "concat" | "first" | "last" | "first_mut" | "last_mut" | "split_first" | "split_last"
        | "split_first_mut" | "split_last_mut" | "clone" | "first_key_value" | "last_key_value" | "pop_first"
        | "pop_last" => argc == 0,
        "resize_with" | "binary_search_by_key" | "replace_range" | "splice" => argc == 2,
        "replacen" => argc == 3,
        "find" | "rfind" | "map" => argc == 1 && parse_iter_closure(inner).is_some_and(|cl| cl.params.len() == 1),
        "fill_with" | "then" => argc == 1 && parse_iter_closure(inner).is_some_and(|cl| cl.params.is_empty()),
        "chunks_exact" | "rchunks_exact" => {
            argc == 1
                && after + 4 <= n
                && tokens[after].is_punct(".")
                && tokens[after + 1].is_ident("remainder")
                && tokens[after + 2].kind == PreTokKind::LParen
                && tokens[after + 3].kind == PreTokKind::RParen
        }
        _ => argc == 1,
    }
}

/// Replace free occurrences of identifier `from` with `to` (skipping `.field`, `::path`, and `field:` labels).
fn subst_free_ident(toks: &[PreTok], from: &str, to: &str) -> Vec<PreTok> {
    let mut out = Vec::with_capacity(toks.len());
    let n = toks.len();
    for (k, tok) in toks.iter().enumerate() {
        let prev_dot_or_cc = k > 0 && (toks[k - 1].is_punct(".") || toks[k - 1].is_punct("::"));
        let next_colon = k + 1 < n && toks[k + 1].is_punct(":");
        if tok.kind == PreTokKind::Ident && tok.text == from && !prev_dot_or_cc && !next_colon {
            out.push(PreTok::ident(to));
        } else {
            out.push(tok.clone());
        }
    }
    out
}

pub(super) fn default_expr_for_ty(ty: &[PreTok]) -> Vec<PreTok> {
    let (_, _, inner) = strip_ref_ty(ty);
    if inner.len() == 1 {
        let s = match inner[0].text.as_str() {
            "i64" => "0i64",
            "i32" => "0i32",
            "isize" => "0isize",
            "u64" => "0u64",
            "u32" => "0u32",
            "usize" => "0usize",
            "u8" => "0u8",
            "f64" => "0.0",
            "bool" => "false",
            "char" => "'\\0'",
            "String" => "String::new()",
            other => return lex_pre_tokens(&format!("{}::default()", other)).unwrap(),
        };
        return lex_pre_tokens(s).unwrap();
    }
    if inner.len() == 2 && inner[0].is_punct("&") && inner[1].is_ident("str") {
        return lex_pre_tokens("\"\"").unwrap();
    }
    for col in ["Vec", "HashMap", "BTreeMap", "HashSet", "BTreeSet", "VecDeque", "BinaryHeap"] {
        if let Some(args) = extract_generic_args(inner, col) {
            let mut out = vec![PreTok::ident(col), PreTok::punct("::"), PreTok::punct("<")];
            for (idx, a) in args.iter().enumerate() {
                if idx > 0 {
                    out.push(PreTok::punct(","));
                }
                out.extend(a.iter().cloned());
            }
            out.extend(lex_pre_tokens(">::new()").unwrap());
            return out;
        }
    }
    if let Some(args) = extract_generic_args(inner, "Option") {
        let mut out = vec![PreTok::ident("Option"), PreTok::punct("::"), PreTok::punct("<")];
        out.extend(args[0].iter().cloned());
        out.extend(lex_pre_tokens(">::None").unwrap());
        return out;
    }
    if inner.len() >= 2 && inner[0].kind == PreTokKind::LParen && inner[inner.len() - 1].kind == PreTokKind::RParen {
        let elems = split_iter_call_args(&inner[1..inner.len() - 1]);
        let mut out = vec![PreTok::synth(PreTokKind::LParen, "(")];
        for (idx, el) in elems.iter().enumerate() {
            if idx > 0 {
                out.push(PreTok::punct(","));
            }
            out.extend(default_expr_for_ty(el));
        }
        out.push(PreTok::synth(PreTokKind::RParen, ")"));
        return out;
    }
    lex_pre_tokens("0").unwrap()
}

pub(super) fn emit_wrapped_expr(expr: &[PreTok], out: &mut Vec<PreTok>) {
    if expr.len() >= 2 && expr[0].kind == PreTokKind::LBrace && skip_balanced_group(expr, 0) == expr.len() {
        out.extend_from_slice(expr);
    } else {
        out.push(PreTok::synth(PreTokKind::LParen, "("));
        out.extend_from_slice(expr);
        out.push(PreTok::synth(PreTokKind::RParen, ")"));
    }
}

fn emit_stmt_body(body: &[PreTok], out: &mut Vec<PreTok>) {
    if body.len() >= 2 && body[0].kind == PreTokKind::LBrace && skip_balanced_group(body, 0) == body.len() {
        out.extend_from_slice(&body[1..body.len() - 1]);
    } else {
        out.extend_from_slice(body);
        out.push(PreTok::punct(";"));
    }
}

pub(super) fn lower_sub_expr(
    toks: &[PreTok],
    vars: &HashMap<String, Vec<PreTok>>,
    fn_sigs: &HashMap<String, FnSigInfo>,
    uid: &mut usize,
) -> Vec<PreTok> {
    let mut hoisted = Vec::new();
    let body = desugar_comb_expr(toks, &mut hoisted, vars, fn_sigs, uid);
    if hoisted.is_empty() {
        body
    } else {
        let mut out = vec![PreTok::synth(PreTokKind::LBrace, "{")];
        out.extend(hoisted);
        out.extend(body);
        out.push(PreTok::synth(PreTokKind::RBrace, "}"));
        out
    }
}

/// Scan receiver expression prefix starting at `start`, collecting all candidate `.sugar(...)`
/// dot positions along the postfix chain (so overloaded names like `.clone()` or `.starts_with()`
/// that decline lowering never block a subsequent sugar call on the same expression).
fn scan_sugar_candidates(tokens: &[PreTok], start: usize) -> Vec<usize> {
    let mut cands = Vec::new();
    let n = tokens.len();
    if start >= n {
        return cands;
    }
    let mut p = start;
    match tokens[p].kind {
        PreTokKind::LParen | PreTokKind::LBracket => p = skip_balanced_group(tokens, p),
        PreTokKind::String | PreTokKind::Char | PreTokKind::Int => p += 1,
        PreTokKind::Ident => {
            if matches!(
                tokens[p].text.as_str(),
                "let"
                    | "if"
                    | "else"
                    | "while"
                    | "for"
                    | "loop"
                    | "match"
                    | "fn"
                    | "return"
                    | "break"
                    | "continue"
                    | "struct"
                    | "enum"
                    | "impl"
                    | "trait"
                    | "pub"
                    | "use"
                    | "mod"
                    | "const"
                    | "static"
                    | "type"
                    | "mut"
                    | "in"
                    | "as"
            ) {
                return cands;
            }
            p += 1;
            while p + 1 < n && tokens[p].is_punct("::") {
                if tokens[p + 1].is_punct("<") {
                    let (_, after_tf) = parse_opt_turbofish(tokens, p);
                    p = after_tf;
                } else if tokens[p + 1].kind == PreTokKind::Ident {
                    p += 2;
                } else {
                    break;
                }
            }
            if p < n && tokens[p].kind == PreTokKind::LParen {
                p = skip_balanced_group(tokens, p);
            }
        }
        _ => return cands,
    }

    loop {
        if p < n && tokens[p].kind == PreTokKind::LBracket {
            p = skip_balanced_group(tokens, p);
            continue;
        }
        if p + 2 < n && tokens[p].is_punct(".") && tokens[p + 1].kind == PreTokKind::Ident {
            if is_sugar_call_at(tokens, p) {
                cands.push(p);
            }
            let (_, after_tf) = parse_opt_turbofish(tokens, p + 2);
            if after_tf < n && tokens[after_tf].kind == PreTokKind::LParen {
                p = skip_balanced_group(tokens, after_tf);
            } else {
                p += 2;
            }
            continue;
        }
        if p + 1 < n && tokens[p].is_punct(".") && tokens[p + 1].kind == PreTokKind::Int {
            p += 2;
            continue;
        }
        break;
    }
    cands
}

enum EntryTerm {
    OrInsert(Vec<PreTok>),
    OrInsertWith(Vec<PreTok>),
    OrInsertWithKey(Vec<PreTok>, Vec<PreTok>), // (param_pat, body)
    OrDefault,
}

fn try_lower_entry_chain(
    tokens: &[PreTok],
    recv: &[PreTok],
    mut cur: usize,
    vars: &HashMap<String, Vec<PreTok>>,
    fn_sigs: &HashMap<String, FnSigInfo>,
    uid: &mut usize,
) -> Option<ParsedSugar> {
    let n = tokens.len();
    if cur + 2 >= n
        || !tokens[cur].is_punct(".")
        || !tokens[cur + 1].is_ident("entry")
        || tokens[cur + 2].kind != PreTokKind::LParen
    {
        return None;
    }
    let after_entry = skip_balanced_group(tokens, cur + 2);
    let key_args = split_iter_call_args(&tokens[cur + 3..after_entry - 1]);
    if key_args.len() != 1 {
        return None;
    }
    let key_expr = lower_sub_expr(&key_args[0], vars, fn_sigs, uid);
    cur = after_entry;

    let mut modifiers: Vec<(String, Vec<PreTok>)> = Vec::new();
    let mut term: Option<EntryTerm> = None;

    while cur + 2 < n && tokens[cur].is_punct(".") && tokens[cur + 1].kind == PreTokKind::Ident {
        let mname = tokens[cur + 1].text.as_str();
        if tokens[cur + 2].kind != PreTokKind::LParen {
            break;
        }
        let after_call = skip_balanced_group(tokens, cur + 2);
        let arg_slice = &tokens[cur + 3..after_call - 1];
        let args = if arg_slice.is_empty() { Vec::new() } else { split_iter_call_args(arg_slice) };
        match mname {
            "and_modify" if args.len() == 1 => {
                let cl = parse_iter_closure(&args[0])?;
                if cl.params.len() != 1 || cl.params[0].is_empty() {
                    return None;
                }
                let ptoks = &cl.params[0];
                let pname = if ptoks.len() == 2 && ptoks[0].is_ident("mut") && ptoks[1].kind == PreTokKind::Ident {
                    ptoks[1].text.clone()
                } else if ptoks.len() == 1 && ptoks[0].kind == PreTokKind::Ident {
                    ptoks[0].text.clone()
                } else {
                    return None;
                };
                modifiers.push((pname, cl.body));
                cur = after_call;
            }
            "or_insert" if args.len() == 1 => {
                term = Some(EntryTerm::OrInsert(lower_sub_expr(&args[0], vars, fn_sigs, uid)));
                cur = after_call;
                break;
            }
            "or_insert_with" if args.len() == 1 => {
                let cl = parse_iter_closure(&args[0])?;
                if !cl.params.is_empty() {
                    return None;
                }
                term = Some(EntryTerm::OrInsertWith(lower_sub_expr(&cl.body, vars, fn_sigs, uid)));
                cur = after_call;
                break;
            }
            "or_insert_with_key" if args.len() == 1 => {
                let cl = parse_iter_closure(&args[0])?;
                if cl.params.len() != 1 {
                    return None;
                }
                term = Some(EntryTerm::OrInsertWithKey(
                    cl.params[0].clone(),
                    lower_sub_expr(&cl.body, vars, fn_sigs, uid),
                ));
                cur = after_call;
                break;
            }
            "or_default" if args.is_empty() => {
                term = Some(EntryTerm::OrDefault);
                cur = after_call;
                break;
            }
            _ => break,
        }
    }

    let term = term?;
    let val_ty: Option<Vec<PreTok>> = infer_expr_ty(recv, vars, fn_sigs).and_then(|t| {
        let (_, _, inner) = strip_ref_ty(&t);
        let args = extract_generic_args(inner, "HashMap").or_else(|| extract_generic_args(inner, "BTreeMap"))?;
        (args.len() >= 2).then(|| args[1].clone())
    });

    let id = *uid;
    *uid += 1;
    let ek = format!("__ek_{}", id);
    let ev = format!("__ev_{}", id);
    let ed = format!("__ed_{}", id);

    let mut out = vec![PreTok::synth(PreTokKind::LBrace, "{")];
    out.extend(lex_pre_tokens(&format!("let {} = ", ek)).unwrap());
    emit_wrapped_expr(&key_expr, &mut out);
    out.push(PreTok::punct(";"));

    // `.or_insert(expr)` evaluates `expr` EAGERLY before checking presence (exact Rust semantics).
    if let EntryTerm::OrInsert(ref def_expr) = term {
        out.extend(lex_pre_tokens(&format!("let {} = ", ed)).unwrap());
        emit_wrapped_expr(def_expr, &mut out);
        out.push(PreTok::punct(";"));
    }

    out.push(PreTok::ident("if"));
    out.extend_from_slice(recv);
    out.extend(lex_pre_tokens(&format!(".contains_key(&{}) {{ let mut {} = ", ek, ev)).unwrap());
    out.extend_from_slice(recv);
    out.extend(lex_pre_tokens(&format!(".__eris_entry_get_mut(&{});", ek)).unwrap());
    for (pname, mbody) in &modifiers {
        let sub = subst_free_ident(mbody, pname, &ev);
        out.push(PreTok::synth(PreTokKind::LBrace, "{"));
        emit_stmt_body(&sub, &mut out);
        out.push(PreTok::synth(PreTokKind::RBrace, "}"));
    }
    out.push(PreTok::ident(&ev));
    out.extend(lex_pre_tokens("} else {").unwrap());

    match term {
        EntryTerm::OrInsert(_) => {}
        EntryTerm::OrInsertWith(def_body) => {
            out.extend(lex_pre_tokens(&format!("let {} = {{", ed)).unwrap());
            emit_closure_eval_block(&def_body, &mut out);
            out.extend(lex_pre_tokens("};").unwrap());
        }
        EntryTerm::OrInsertWithKey(kpat, def_body) => {
            out.extend(lex_pre_tokens(&format!("let {} = {{ let ", ed)).unwrap());
            out.extend(kpat);
            out.extend(lex_pre_tokens(&format!(" = &{};", ek)).unwrap());
            emit_closure_eval_block(&def_body, &mut out);
            out.extend(lex_pre_tokens("};").unwrap());
        }
        EntryTerm::OrDefault => {
            let def_toks = val_ty.as_deref().map(default_expr_for_ty).unwrap_or_else(|| lex_pre_tokens("0").unwrap());
            out.extend(lex_pre_tokens(&format!("let {} = ", ed)).unwrap());
            out.extend(def_toks);
            out.push(PreTok::punct(";"));
        }
    }

    out.extend_from_slice(recv);
    out.extend(lex_pre_tokens(&format!(".__eris_entry_insert_mut({}, {}) }} }}", ek, ed)).unwrap());

    let out_ty = val_ty.map(|v| {
        let mut t = vec![PreTok::punct("&"), PreTok::ident("mut")];
        t.extend(v);
        t
    });
    Some(ParsedSugar { end: cur, lowered: out, out_ty, needs_mut_bind: true })
}

fn lower_single_trim(
    recv: &[PreTok],
    mname: &str,
    pat: &[PreTok],
    vars: &HashMap<String, Vec<PreTok>>,
    fn_sigs: &HashMap<String, FnSigInfo>,
    uid: &mut usize,
) -> Vec<PreTok> {
    let id = *uid;
    *uid += 1;
    let s_v = format!("__tm_s_{}", id);
    let lo_v = format!("__tm_lo_{}", id);
    let hi_v = format!("__tm_hi_{}", id);
    let c_v = format!("__tm_c_{}", id);
    let ok_v = format!("__tm_ok_{}", id);
    let do_start = mname != "trim_end_matches";
    let do_end = mname != "trim_start_matches";

    let is_str_pat = (pat.len() == 1 && pat[0].kind == PreTokKind::String)
        || infer_expr_ty(pat, vars, fn_sigs).is_some_and(|t| {
            let (_, _, inner) = strip_ref_ty(&t);
            (inner.len() == 1 && inner[0].is_ident("String"))
                || (inner.len() == 1 && inner[0].is_ident("str"))
                || (inner.len() == 2 && inner[0].is_punct("&") && inner[1].is_ident("str"))
        });

    let mut out = vec![PreTok::synth(PreTokKind::LBrace, "{")];
    let in_v = format!("__tm_in_{}", id);
    out.extend(lex_pre_tokens(&format!("let {} = ", in_v)).unwrap());
    emit_wrapped_expr(recv, &mut out);
    out.push(PreTok::punct(";"));
    if is_str_pat {
        let p_v = format!("__tm_p_{}", id);
        let r_v = format!("__tm_r_{}", id);
        out.extend(
            lex_pre_tokens(&format!("let mut {}: &str = {}.as_str(); let {}: &str = ", s_v, in_v, p_v)).unwrap(),
        );
        emit_wrapped_expr(pat, &mut out);
        out.extend(lex_pre_tokens(&format!(".as_str(); if !{}.is_empty() {{", p_v)).unwrap());
        if do_start {
            out.extend(
                lex_pre_tokens(&format!(
                    "while let Some({}) = {}.strip_prefix({}) {{ {} = {}; }}",
                    r_v, s_v, p_v, s_v, r_v
                ))
                .unwrap(),
            );
        }
        if do_end {
            out.extend(
                lex_pre_tokens(&format!(
                    "while let Some({}) = {}.strip_suffix({}) {{ {} = {}; }}",
                    r_v, s_v, p_v, s_v, r_v
                ))
                .unwrap(),
            );
        }
        out.extend(lex_pre_tokens(&format!("}} {} }}", s_v)).unwrap());
        return out;
    }

    let cl_opt = parse_iter_closure(pat).filter(|c| c.params.len() == 1);
    let ch_v = format!("__tm_ch_{}", id);
    out.extend(lex_pre_tokens(&format!("let {}: &str = {}.as_str();", s_v, in_v)).unwrap());
    if cl_opt.is_none() {
        out.extend(lex_pre_tokens(&format!("let {}: char = ", ch_v)).unwrap());
        emit_wrapped_expr(pat, &mut out);
        out.push(PreTok::punct(";"));
    }
    if do_start {
        out.extend(lex_pre_tokens(&format!("let mut {}: usize = 0; for {} in {}.chars() {{", lo_v, c_v, s_v)).unwrap());
        if let Some(ref cl) = cl_opt {
            out.extend(lex_pre_tokens(&format!("let {}: bool = {{", ok_v)).unwrap());
            emit_iter_pat_bind(&cl.params[0], &c_v, None, false, &mut out);
            emit_closure_eval_block(&cl.body, &mut out);
            out.extend(lex_pre_tokens(&format!("}}; if !{} {{ break; }}", ok_v)).unwrap());
        } else {
            out.extend(lex_pre_tokens(&format!("if {} != {} {{ break; }}", c_v, ch_v)).unwrap());
        }
        out.extend(lex_pre_tokens(&format!("{} += {}.len_utf8(); }}", lo_v, c_v)).unwrap());
    }
    if do_end {
        out.extend(lex_pre_tokens(&format!("let mut {}: usize = {}.len();", hi_v, s_v)).unwrap());
        if do_start {
            out.extend(lex_pre_tokens(&format!("for {} in (&{}[{}..]).chars().rev() {{", c_v, s_v, lo_v)).unwrap());
        } else {
            out.extend(lex_pre_tokens(&format!("for {} in {}.chars().rev() {{", c_v, s_v)).unwrap());
        }
        if let Some(ref cl) = cl_opt {
            out.extend(lex_pre_tokens(&format!("let {}: bool = {{", ok_v)).unwrap());
            emit_iter_pat_bind(&cl.params[0], &c_v, None, false, &mut out);
            emit_closure_eval_block(&cl.body, &mut out);
            out.extend(lex_pre_tokens(&format!("}}; if !{} {{ break; }}", ok_v)).unwrap());
        } else {
            out.extend(lex_pre_tokens(&format!("if {} != {} {{ break; }}", c_v, ch_v)).unwrap());
        }
        out.extend(lex_pre_tokens(&format!("{} -= {}.len_utf8(); }}", hi_v, c_v)).unwrap());
    }
    match (do_start, do_end) {
        (true, true) => out.extend(lex_pre_tokens(&format!("&{}[{}..{}] }}", s_v, lo_v, hi_v)).unwrap()),
        (true, false) => out.extend(lex_pre_tokens(&format!("&{}[{}..] }}", s_v, lo_v)).unwrap()),
        (false, true) => out.extend(lex_pre_tokens(&format!("&{}[..{}] }}", s_v, hi_v)).unwrap()),
        _ => unreachable!(),
    }
    out
}

pub(super) fn try_lower_sugar_chain(
    tokens: &[PreTok],
    start: usize,
    vars: &HashMap<String, Vec<PreTok>>,
    fn_sigs: &HashMap<String, FnSigInfo>,
    uid: &mut usize,
) -> Option<ParsedSugar> {
    let cands = scan_sugar_candidates(tokens, start);
    let n = tokens.len();
    for mut cur in cands {
        let recv = &tokens[start..cur];
        if tokens[cur + 1].is_ident("entry") {
            if let Some(res) = try_lower_entry_chain(tokens, recv, cur, vars, fn_sigs, uid) {
                return Some(res);
            }
            continue;
        }
        if let Some(res) = super::cmp_opt::try_lower_cmp_opt_sugar(tokens, recv, cur, vars, fn_sigs, uid) {
            return Some(res);
        }
        if let Some(res) = super::vec_ext::try_lower_vec_ext_sugar(tokens, recv, cur, vars, fn_sigs, uid) {
            return Some(res);
        }
        if let Some(res) =
            super::collections_ext::try_lower_collections_ext_sugar(tokens, recv, cur, vars, fn_sigs, uid)
        {
            return Some(res);
        }
        if let Some(res) = super::slice_ext::try_lower_slice_ext_sugar(tokens, recv, cur, vars, fn_sigs, uid) {
            return Some(res);
        }
        if let Some(res) = super::array_ext::try_lower_array_slice_ext_sugar(tokens, recv, cur, vars, fn_sigs, uid) {
            return Some(res);
        }
        if let Some(res) = super::float_ext::try_lower_float_ext_sugar(tokens, recv, cur, vars, fn_sigs, uid) {
            return Some(res);
        }
        if let Some(res) = super::map_bool_ext::try_lower_map_bool_ext_sugar(tokens, recv, cur, vars, fn_sigs, uid) {
            return Some(res);
        }

        let mut lowered = recv.to_vec();
        let mut matched = false;
        while cur + 2 < n
            && tokens[cur].is_punct(".")
            && matches!(tokens[cur + 1].text.as_str(), "trim_matches" | "trim_start_matches" | "trim_end_matches")
            && tokens[cur + 2].kind == PreTokKind::LParen
        {
            let mname = tokens[cur + 1].text.as_str();
            let after_call = skip_balanced_group(tokens, cur + 2);
            let args = split_iter_call_args(&tokens[cur + 3..after_call - 1]);
            if args.len() != 1 {
                break;
            }
            lowered = lower_single_trim(&lowered, mname, &args[0], vars, fn_sigs, uid);
            cur = after_call;
            matched = true;
        }
        if matched {
            return Some(ParsedSugar { end: cur, lowered, out_ty: lex_pre_tokens("&str").ok(), needs_mut_bind: false });
        }
    }
    None
}
