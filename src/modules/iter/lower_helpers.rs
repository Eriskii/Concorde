//! Pattern binding, `.zip()` side planning, and adapter emission helpers for iterator lowering.

use super::{IterAdapter, IterBaseKind, IterVal, ParsedIterChain, SimpleIterSrc};
use crate::modules::pretok::{Delim, PreTok, PreTokKind, lex_pre_tokens, skip_balanced_group, split_top_level_commas};

pub(crate) fn emit_iter_val_bind(pat: &[PreTok], val: &IterVal, extra_ref: bool, out: &mut Vec<PreTok>) {
    if pat.is_empty() {
        return;
    }
    // Count leading `&` / `&&` on pattern
    let mut amps = 0usize;
    let mut p = 0usize;
    while p < pat.len() {
        if pat[p].is_punct("&&") {
            amps += 2;
            p += 1;
        } else if pat[p].is_punct("&") {
            amps += 1;
            p += 1;
            if p < pat.len() && pat[p].is_ident("mut") {
                p += 1;
            }
        } else {
            break;
        }
    }
    let rest = &pat[p..];
    if rest.is_empty() || (rest.len() == 1 && rest[0].is_ident("_")) {
        return;
    }
    // Tuple pattern `(p0, p1)` matching `.enumerate()` or `.zip()` without allocating a tuple!
    if let IterVal::Pair(lhs, rhs) = val {
        if rest.len() >= 2 && rest[0].kind == PreTokKind::LParen && rest[rest.len() - 1].kind == PreTokKind::RParen {
            let elems = split_top_level_commas(&rest[1..rest.len() - 1]);
            if elems.len() == 2 {
                // Outer `&` (if present) absorbed `extra_ref`; otherwise pass `extra_ref` down to elements.
                let elem_extra = extra_ref && amps == 0;
                emit_iter_val_bind(&elems[0], lhs, elem_extra, out);
                emit_iter_val_bind(&elems[1], rhs, elem_extra, out);
                return;
            }
        }
        // Single identifier bound to a virtual pair: materialize `(lhs, rhs)` tuple on demand!
        let eff_ref = if extra_ref { 1isize } else { 0isize };
        let net_deref = (amps as isize) - eff_ref;
        out.push(PreTok::ident("let"));
        out.extend_from_slice(rest);
        out.push(PreTok::punct("="));
        if net_deref < 0 {
            out.push(PreTok::punct("&"));
        } else {
            for _ in 0..net_deref {
                out.push(PreTok::punct("*"));
            }
        }
        out.extend(val.materialize_expr());
        out.push(PreTok::punct(";"));
        return;
    }
    let item_var = val.var_name().unwrap();
    let eff_ref = if extra_ref { 1isize } else { 0isize };
    let net_deref = (amps as isize) - eff_ref;
    if rest.len() >= 2 && rest[0].kind == PreTokKind::LParen && rest[rest.len() - 1].kind == PreTokKind::RParen {
        let elems = split_top_level_commas(&rest[1..rest.len() - 1]);
        if elems.len() >= 2 {
            for (idx, el) in elems.iter().enumerate() {
                let mut ep = 0usize;
                let mut e_amps = 0usize;
                while ep < el.len() {
                    if el[ep].is_punct("&&") {
                        e_amps += 2;
                        ep += 1;
                    } else if el[ep].is_punct("&") {
                        e_amps += 1;
                        ep += 1;
                        if ep < el.len() && el[ep].is_ident("mut") {
                            ep += 1;
                        }
                    } else {
                        break;
                    }
                }
                let erest = &el[ep..];
                if erest.is_empty() || (erest.len() == 1 && erest[0].is_ident("_")) {
                    continue;
                }
                out.push(PreTok::ident("let"));
                out.extend_from_slice(erest);
                out.push(PreTok::punct("="));
                if net_deref < 0 && e_amps == 0 {
                    out.push(PreTok::punct("&"));
                } else {
                    for _ in 0..e_amps {
                        out.push(PreTok::punct("*"));
                    }
                }
                out.push(PreTok::ident(item_var));
                out.push(PreTok::punct("."));
                out.push(PreTok::synth(PreTokKind::Int, idx.to_string()));
                out.push(PreTok::punct(";"));
            }
            return;
        }
    }
    out.push(PreTok::ident("let"));
    out.extend_from_slice(rest);
    out.push(PreTok::punct("="));
    if net_deref < 0 {
        out.push(PreTok::punct("&"));
    } else {
        for _ in 0..net_deref {
            out.push(PreTok::punct("*"));
        }
    }
    out.push(PreTok::ident(item_var));
    out.push(PreTok::punct(";"));
}

pub(crate) fn emit_iter_pat_bind(
    pat: &[PreTok],
    item_var: &str,
    enum_var: Option<&str>,
    extra_ref: bool,
    out: &mut Vec<PreTok>,
) {
    let v = IterVal::Var(item_var.to_string(), false);
    let val = match enum_var {
        Some(ev) => IterVal::Pair(Box::new(IterVal::Var(ev.to_string(), false)), Box::new(v)),
        None => v,
    };
    emit_iter_val_bind(pat, &val, extra_ref, out);
}

pub(crate) fn emit_closure_eval_block(body: &[PreTok], out: &mut Vec<PreTok>) {
    if body.len() >= 2 && body[0].kind == PreTokKind::LBrace && skip_balanced_group(body, 0) == body.len() {
        out.extend_from_slice(&body[1..body.len() - 1]);
    } else {
        out.push(PreTok::synth(PreTokKind::LParen, "("));
        out.extend_from_slice(body);
        out.push(PreTok::synth(PreTokKind::RParen, ")"));
    }
}

pub(crate) fn extract_option_inner_ty(hint: Option<&[PreTok]>) -> Option<Vec<PreTok>> {
    let h = hint?;
    if h.len() >= 4 && h[0].is_ident("Option") && h[1].is_punct("<") && h[h.len() - 1].is_punct(">") {
        Some(h[2..h.len() - 1].to_vec())
    } else {
        None
    }
}

pub(crate) fn extract_vec_inner_ty(ty: &[PreTok]) -> Option<Vec<PreTok>> {
    if ty.len() >= 4 && ty[0].is_ident("Vec") && ty[1].is_punct("<") && ty[ty.len() - 1].is_punct(">") {
        Some(ty[2..ty.len() - 1].to_vec())
    } else {
        None
    }
}

/// Split a parenthesized tuple `(e0, e1, ...)` (with `>= 2` elements) into its element token slices.
pub(crate) fn split_paren_tuple(toks: &[PreTok]) -> Option<Vec<Vec<PreTok>>> {
    if toks.len() < 5 || toks[0].kind != PreTokKind::LParen || skip_balanced_group(toks, 0) != toks.len() {
        return None;
    }
    let elems: Vec<Vec<PreTok>> =
        split_top_level_commas(&toks[1..toks.len() - 1]).into_iter().filter(|e| !e.is_empty()).collect();
    (elems.len() >= 2).then_some(elems)
}

/// Extract `(A, B)` from a `(Vec<A>, Vec<B>)` type hint (or partial `Option`s if only one matches).
pub(crate) fn extract_pair_vec_tys(hint: Option<&[PreTok]>) -> (Option<Vec<PreTok>>, Option<Vec<PreTok>>) {
    if let Some(elems) = hint.and_then(split_paren_tuple) {
        if elems.len() == 2 {
            return (extract_vec_inner_ty(&elems[0]), extract_vec_inner_ty(&elems[1]));
        }
    }
    (None, None)
}

pub(crate) fn is_known_scalar_ty(ty: &[PreTok]) -> bool {
    ty.len() == 1
        && ty[0].kind == PreTokKind::Ident
        && matches!(
            ty[0].text.as_str(),
            "i64" | "u64" | "i32" | "u32" | "isize" | "usize" | "u8" | "f64" | "f32" | "bool" | "char"
        )
}

pub(crate) fn ty_default_zero_str(ty: &[PreTok]) -> &'static str {
    if ty.len() == 1 && ty[0].kind == PreTokKind::Ident {
        match ty[0].text.as_str() {
            "f64" | "f32" => "0.0",
            "bool" => "false",
            "char" => "'\\0'",
            _ => "0",
        }
    } else {
        "0"
    }
}

pub(crate) fn is_simple_lvalue_toks(toks: &[PreTok]) -> bool {
    !toks.is_empty()
        && toks[0].kind == PreTokKind::Ident
        && toks.iter().all(|t| matches!(t.kind, PreTokKind::Ident | PreTokKind::Int) || t.is_punct("."))
}

/// Rewrite unlabeled `break` statements at outer loop depth (skipping nested `for`/`while`/`loop` bodies)
/// into `break '<lbl>` so `for x in a.iter().chain(b.iter()) { ... break; }` exits all segments cleanly.
pub(crate) fn rewrite_unlabeled_breaks(toks: &[PreTok], lbl: &str) -> Vec<PreTok> {
    let mut out = Vec::with_capacity(toks.len());
    let n = toks.len();
    let mut i = 0usize;
    while i < n {
        if toks[i].is_ident("for") || toks[i].is_ident("while") || toks[i].is_ident("loop") {
            let mut lb = i + 1;
            let mut d = 0usize;
            while lb < n {
                if toks[lb].kind == PreTokKind::LBrace && d == 0 {
                    break;
                }
                if Delim::from_open(toks[lb].kind).is_some() {
                    d += 1;
                } else if matches!(toks[lb].kind, PreTokKind::RParen | PreTokKind::RBracket | PreTokKind::RBrace) {
                    d = d.saturating_sub(1);
                }
                lb += 1;
            }
            if lb < n && toks[lb].kind == PreTokKind::LBrace {
                let rb_end = skip_balanced_group(toks, lb);
                out.extend_from_slice(&toks[i..rb_end]);
                i = rb_end;
                continue;
            }
        }
        if toks[i].is_ident("break") && !(i + 1 < n && toks[i + 1].kind == PreTokKind::Lifetime) {
            out.push(toks[i].clone());
            out.push(PreTok::synth(PreTokKind::Lifetime, lbl));
            i += 1;
            continue;
        }
        out.push(toks[i].clone());
        i += 1;
    }
    out
}

/// Prepare one side of `.zip()` for iteration: emits pre-loop bindings (`len`, optional range cursor,
/// optional `as_bytes()` slice, or temp receiver) and returns `(elem_var, init_is_ref, len_var_or_none,
/// char_bytes_and_pos_or_none, step_stmt_tokens)`.
pub(crate) struct ZipSidePlan {
    pub(super) elem_var: String,
    pub(super) is_ref: bool,
    pub(super) len_var: Option<String>,
    pub(super) char_cursor: Option<(String, String)>, // (bytes_var, pos_var)
    /// Tokens emitted at the top of the loop body to bind `elem_var` and advance this side's cursor.
    pub(super) body_head: Vec<PreTok>,
}

pub(crate) fn prepare_zip_side(
    src: &SimpleIterSrc,
    idx_var: &str,
    min_len_var: Option<&str>,
    uid: &mut usize,
    pre: &mut Vec<PreTok>,
) -> ZipSidePlan {
    let elem_var = format!("__it_ze_{}", *uid);
    let id = *uid;
    *uid += 1;

    match src.kind {
        IterBaseKind::Range => {
            let (st_t, en_t, incl) = src.range_parts.as_ref().expect("range_parts");
            let sv = format!("__it_zs_{}", id);
            let ev = format!("__it_ze_end_{}", id);
            let lv = format!("__it_zl_{}", id);
            let cv = format!("__it_zc_{}", id);
            pre.extend(lex_pre_tokens(&format!("let {} = (", sv)).unwrap());
            pre.extend(st_t.iter().cloned());
            pre.extend(lex_pre_tokens(&format!("); let {} = (", ev)).unwrap());
            pre.extend(en_t.iter().cloned());
            if *incl {
                pre.extend(
                    lex_pre_tokens(&format!(
                        "); let {}: usize = if {} >= {} {{ ({} - {}) as usize + 1usize }} else {{ 0usize }};",
                        lv, ev, sv, ev, sv
                    ))
                    .unwrap(),
                );
            } else {
                pre.extend(
                    lex_pre_tokens(&format!(
                        "); let {}: usize = if {} > {} {{ ({} - {}) as usize }} else {{ 0usize }};",
                        lv, ev, sv, ev, sv
                    ))
                    .unwrap(),
                );
            }
            let init_expr = if src.is_rev {
                if *incl {
                    format!("let mut {} = {};", cv, ev)
                } else {
                    format!("let mut {} = if {} > 0usize {{ {} - 1 }} else {{ {} }};", cv, lv, ev, sv)
                }
            } else {
                format!("let mut {} = {};", cv, sv)
            };
            pre.extend(lex_pre_tokens(&init_expr).unwrap());
            let mut body_head = Vec::new();
            let step_op = if src.is_rev { "-=" } else { "+=" };
            let bound = min_len_var.unwrap_or(&lv);
            body_head.extend(
                lex_pre_tokens(&format!(
                    "let {} = {}; if {} + 1usize < {} {{ {} {} 1; }}",
                    elem_var, cv, idx_var, bound, cv, step_op
                ))
                .unwrap(),
            );
            ZipSidePlan { elem_var, is_ref: false, len_var: Some(lv), char_cursor: None, body_head }
        }
        IterBaseKind::Iter | IterBaseKind::IterMut => {
            let lv = format!("__it_zl_{}", id);
            let is_mut = matches!(src.kind, IterBaseKind::IterMut);
            let recv_toks: Vec<PreTok> = if is_simple_lvalue_toks(&src.recv_toks) {
                src.recv_toks.clone()
            } else {
                let rv = format!("__it_zr_{}", id);
                let kw = if is_mut { "let mut" } else { "let" };
                pre.extend(lex_pre_tokens(&format!("{} {} = (", kw, rv)).unwrap());
                pre.extend(src.recv_toks.iter().cloned());
                pre.extend(lex_pre_tokens(");").unwrap());
                vec![PreTok::ident(&rv)]
            };
            pre.extend(lex_pre_tokens(&format!("let {}: usize = ", lv)).unwrap());
            pre.extend(recv_toks.iter().cloned());
            pre.extend(lex_pre_tokens(".len();").unwrap());
            let mut body_head = Vec::new();
            let prefix = if src.is_copied {
                ""
            } else if is_mut {
                "&mut "
            } else {
                "&"
            };
            body_head.extend(lex_pre_tokens(&format!("let {} = {}", elem_var, prefix)).unwrap());
            body_head.extend(recv_toks);
            if src.is_rev {
                body_head.extend(lex_pre_tokens(&format!("[{} - 1usize - {}];", lv, idx_var)).unwrap());
            } else {
                body_head.extend(lex_pre_tokens(&format!("[{}];", idx_var)).unwrap());
            }
            ZipSidePlan { elem_var, is_ref: !src.is_copied, len_var: Some(lv), char_cursor: None, body_head }
        }
        IterBaseKind::Bytes => {
            let bv = format!("__it_zbs_{}", id);
            let lv = format!("__it_zl_{}", id);
            pre.extend(lex_pre_tokens(&format!("let {} = (", bv)).unwrap());
            pre.extend(src.recv_toks.iter().cloned());
            pre.extend(lex_pre_tokens(&format!(").as_bytes(); let {}: usize = {}.len();", lv, bv)).unwrap());
            let mut body_head = Vec::new();
            if src.is_rev {
                body_head.extend(
                    lex_pre_tokens(&format!("let {} = {}[{} - 1usize - {}];", elem_var, bv, lv, idx_var)).unwrap(),
                );
            } else {
                body_head.extend(lex_pre_tokens(&format!("let {} = {}[{}];", elem_var, bv, idx_var)).unwrap());
            }
            ZipSidePlan { elem_var, is_ref: false, len_var: Some(lv), char_cursor: None, body_head }
        }
        IterBaseKind::Chars => {
            let bv = format!("__it_zbs_{}", id);
            let pv = format!("__it_zp_{}", id);
            let b0 = format!("__it_zb0_{}", id);
            let cp = format!("__it_zcp_{}", id);
            pre.extend(lex_pre_tokens(&format!("let {} = (", bv)).unwrap());
            pre.extend(src.recv_toks.iter().cloned());
            pre.extend(lex_pre_tokens(&format!(").as_bytes(); let mut {}: usize = 0usize;", pv)).unwrap());
            let body_head = lex_pre_tokens(&format!(
                "let {}: u32 = {}[{}] as u32; \
                 let {}: u32 = if {} < 0x80u32 {{ {} += 1usize; {} }} \
                 else if {} < 0xE0u32 && {} + 1usize < {}.len() {{ \
                     let __c = (({} & 0x1Fu32) << 6) | (({}[{} + 1usize] as u32) & 0x3Fu32); \
                     {} += 2usize; __c \
                 }} else if {} < 0xF0u32 && {} + 2usize < {}.len() {{ \
                     let __c = (({} & 0x0Fu32) << 12) | ((({}[{} + 1usize] as u32) & 0x3Fu32) << 6) | (({}[{} + 2usize] as u32) & 0x3Fu32); \
                     {} += 3usize; __c \
                 }} else if {} + 3usize < {}.len() {{ \
                     let __c = (({} & 0x07u32) << 18) | ((({}[{} + 1usize] as u32) & 0x3Fu32) << 12) | ((({}[{} + 2usize] as u32) & 0x3Fu32) << 6) | (({}[{} + 3usize] as u32) & 0x3Fu32); \
                     {} += 4usize; __c \
                 }} else {{ {} += 1usize; 0xFFFDu32 }}; \
                 let {}: char = {} as char;",
                b0, bv, pv,
                cp, b0, pv, b0,
                b0, pv, bv, b0, bv, pv, pv,
                b0, pv, bv, b0, bv, pv, bv, pv, pv,
                pv, bv, b0, bv, pv, bv, pv, bv, pv, pv,
                pv,
                elem_var, cp
            ))
            .unwrap();
            ZipSidePlan { elem_var, is_ref: false, len_var: None, char_cursor: Some((bv, pv)), body_head }
        }
        IterBaseKind::BTreeMapKeys
        | IterBaseKind::BTreeMapValues
        | IterBaseKind::BTreeMapIntoKeys
        | IterBaseKind::BTreeMapIntoValues
        | IterBaseKind::BTreeSetIter
        | IterBaseKind::VecDequeIter => {
            let lv = format!("__it_zl_{}", id);
            let is_owned = matches!(src.kind, IterBaseKind::BTreeMapIntoKeys | IterBaseKind::BTreeMapIntoValues);
            let recv_toks: Vec<PreTok> = if is_owned {
                let ov = format!("__it_zbo_{}", id);
                pre.extend(lex_pre_tokens(&format!("let {} = ", ov)).unwrap());
                if is_simple_lvalue_toks(&src.recv_toks) {
                    pre.extend(src.recv_toks.iter().cloned());
                    pre.push(PreTok::punct(";"));
                } else {
                    pre.push(PreTok::synth(PreTokKind::LParen, "("));
                    pre.extend(src.recv_toks.iter().cloned());
                    pre.extend(lex_pre_tokens(");").unwrap());
                }
                vec![PreTok::ident(&ov)]
            } else {
                src.recv_toks.clone()
            };
            pre.extend(lex_pre_tokens(&format!("let {}: usize = ", lv)).unwrap());
            pre.extend(recv_toks.iter().cloned());
            pre.extend(lex_pre_tokens(".len();").unwrap());
            let mut body_head = Vec::new();
            let idx_expr = if src.is_rev { format!("{} - 1usize - {}", lv, idx_var) } else { idx_var.to_string() };
            match src.kind {
                IterBaseKind::BTreeMapKeys => {
                    let kv = format!("__it_zbkv_{}", id);
                    body_head.extend(lex_pre_tokens(&format!("let {} = ", kv)).unwrap());
                    body_head.extend(recv_toks);
                    body_head.extend(lex_pre_tokens(&format!(".__eris_key_opt_at({}).unwrap();", idx_expr)).unwrap());
                    if src.is_copied {
                        body_head.extend(lex_pre_tokens(&format!("let {} = {};", elem_var, kv)).unwrap());
                    } else {
                        body_head.extend(lex_pre_tokens(&format!("let {} = &{};", elem_var, kv)).unwrap());
                    }
                }
                IterBaseKind::BTreeMapValues => {
                    let deref = if src.is_copied { "*" } else { "" };
                    body_head.extend(lex_pre_tokens(&format!("let {} = {}", elem_var, deref)).unwrap());
                    body_head.extend(recv_toks);
                    body_head.extend(lex_pre_tokens(&format!(".__eris_val_ref_at({});", idx_expr)).unwrap());
                }
                IterBaseKind::BTreeMapIntoKeys => {
                    body_head.extend(lex_pre_tokens(&format!("let {} = ", elem_var)).unwrap());
                    body_head.extend(recv_toks);
                    body_head.extend(lex_pre_tokens(&format!(".__eris_key_opt_at({}).unwrap();", idx_expr)).unwrap());
                }
                IterBaseKind::BTreeMapIntoValues => {
                    body_head.extend(lex_pre_tokens(&format!("let {} = ", elem_var)).unwrap());
                    body_head.extend(recv_toks);
                    body_head.extend(lex_pre_tokens(&format!(".__eris_val_opt_at({}).unwrap();", idx_expr)).unwrap());
                }
                IterBaseKind::BTreeSetIter | IterBaseKind::VecDequeIter => {
                    let deref = if src.is_copied { "*" } else { "" };
                    body_head.extend(lex_pre_tokens(&format!("let {} = {}", elem_var, deref)).unwrap());
                    body_head.extend(recv_toks);
                    body_head.extend(lex_pre_tokens(&format!(".__eris_ref_at({});", idx_expr)).unwrap());
                }
                _ => unreachable!(),
            }
            ZipSidePlan {
                elem_var,
                is_ref: !is_owned && !src.is_copied,
                len_var: Some(lv),
                char_cursor: None,
                body_head,
            }
        }
        IterBaseKind::Repeat => {
            let rv = format!("__it_zrv_{}", id);
            pre.extend(lex_pre_tokens(&format!("let {} = (", rv)).unwrap());
            pre.extend_from_slice(src.extra_arg.as_deref().unwrap_or(&[]));
            pre.extend(lex_pre_tokens(");").unwrap());
            let body_head = lex_pre_tokens(&format!("let {} = {}.clone();", elem_var, rv)).unwrap();
            ZipSidePlan { elem_var, is_ref: false, len_var: None, char_cursor: None, body_head }
        }
        IterBaseKind::RepeatN => {
            let parts = crate::modules::pretok::split_iter_call_args(src.extra_arg.as_deref().unwrap_or(&[]));
            let (rv, lv) = (format!("__it_zrv_{}", id), format!("__it_zl_{}", id));
            pre.extend(lex_pre_tokens(&format!("let {} = (", rv)).unwrap());
            pre.extend_from_slice(parts.first().map(|v| v.as_slice()).unwrap_or(&[]));
            pre.extend(lex_pre_tokens(&format!("); let {}: usize = (", lv)).unwrap());
            pre.extend_from_slice(parts.get(1).map(|v| v.as_slice()).unwrap_or(&[]));
            pre.extend(lex_pre_tokens(") as usize;").unwrap());
            let body_head = lex_pre_tokens(&format!("let {} = {}.clone();", elem_var, rv)).unwrap();
            ZipSidePlan { elem_var, is_ref: false, len_var: Some(lv), char_cursor: None, body_head }
        }
        _ => unreachable!("unsupported zip side"),
    }
}

pub(crate) fn flat_map_body_yields_ref(body: &[PreTok]) -> bool {
    let n = body.len();
    if n >= 4
        && body[n - 4].is_punct(".")
        && matches!(body[n - 3].text.as_str(), "iter" | "iter_mut" | "keys" | "values")
        && body[n - 2].kind == PreTokKind::LParen
        && body[n - 1].kind == PreTokKind::RParen
    {
        return true;
    }
    if n >= 8
        && body[n - 4].is_punct(".")
        && body[n - 3].is_ident("rev")
        && body[n - 2].kind == PreTokKind::LParen
        && body[n - 1].kind == PreTokKind::RParen
    {
        return flat_map_body_yields_ref(&body[..n - 4]);
    }
    false
}

pub(crate) fn chain_needs_nested_break_label(chain: &ParsedIterChain) -> bool {
    let mut prev_map_opt = false;
    for ad in &chain.adapters {
        match ad {
            IterAdapter::Map(cl) => {
                prev_map_opt = cl.body.iter().any(|t| t.is_ident("Some") || t.is_ident("None"));
            }
            IterAdapter::FlatMap(_) => return true,
            IterAdapter::Flatten => {
                if !prev_map_opt {
                    return true;
                }
                prev_map_opt = false;
            }
            _ => {
                prev_map_opt = false;
            }
        }
    }
    false
}

pub(crate) fn emit_iter_adapters(
    chain: &ParsedIterChain,
    init_val: IterVal,
    break_lbl: Option<&str>,
    uid: &mut usize,
    pre: &mut Vec<PreTok>,
    body: &mut Vec<PreTok>,
) -> (IterVal, bool, usize) {
    let mut cur_val = init_val;
    let mut was_mapped = false;
    let mut prev_map_opt = false;
    let mut open_nested = 0usize;
    let brk = match break_lbl {
        Some(l) => format!("break {};", l),
        None => "break;".to_string(),
    };

    for ad in &chain.adapters {
        match ad {
            IterAdapter::Copied => {
                if let IterVal::Var(ref cv, true) = cur_val {
                    let nv = format!("__it_{}", *uid);
                    *uid += 1;
                    body.extend(lex_pre_tokens(&format!("let {} = *{};", nv, cv)).unwrap());
                    cur_val = IterVal::Var(nv, false);
                }
                prev_map_opt = false;
            }
            IterAdapter::Enumerate => {
                let cnt = format!("__it_ec_{}", *uid);
                let idx = format!("__it_ei_{}", *uid);
                *uid += 1;
                pre.extend(lex_pre_tokens(&format!("let mut {}: usize = 0;", cnt)).unwrap());
                body.extend(lex_pre_tokens(&format!("let {} = {}; {} += 1;", idx, cnt, cnt)).unwrap());
                cur_val = IterVal::Pair(Box::new(IterVal::Var(idx, false)), Box::new(cur_val));
                prev_map_opt = false;
            }
            IterAdapter::Skip(expr) => {
                let sv = format!("__it_sk_{}", *uid);
                *uid += 1;
                pre.extend(lex_pre_tokens(&format!("let mut {}: usize = (", sv)).unwrap());
                pre.extend(expr.iter().cloned());
                pre.extend(lex_pre_tokens(") as usize;").unwrap());
                body.extend(lex_pre_tokens(&format!("if {} > 0 {{ {} -= 1; continue; }}", sv, sv)).unwrap());
            }
            IterAdapter::Take(expr) => {
                let tv = format!("__it_tk_{}", *uid);
                *uid += 1;
                pre.extend(lex_pre_tokens(&format!("let mut {}: usize = (", tv)).unwrap());
                pre.extend(expr.iter().cloned());
                pre.extend(lex_pre_tokens(") as usize;").unwrap());
                body.extend(lex_pre_tokens(&format!("if {} == 0 {{ {} }} {} -= 1;", tv, brk, tv)).unwrap());
            }
            IterAdapter::TakeWhile(cl) => {
                let pv = format!("__it_tw_{}", *uid);
                *uid += 1;
                body.extend(lex_pre_tokens(&format!("let {}: bool = {{", pv)).unwrap());
                emit_iter_val_bind(&cl.params[0], &cur_val, true, body);
                emit_closure_eval_block(&cl.body, body);
                body.extend(lex_pre_tokens(&format!("}}; if !{} {{ {} }}", pv, brk)).unwrap());
            }
            IterAdapter::SkipWhile(cl) => {
                let dv = format!("__it_swd_{}", *uid);
                let pv = format!("__it_swp_{}", *uid);
                *uid += 1;
                pre.extend(lex_pre_tokens(&format!("let mut {}: bool = false;", dv)).unwrap());
                body.extend(lex_pre_tokens(&format!("if !{} {{ let {}: bool = {{", dv, pv)).unwrap());
                emit_iter_val_bind(&cl.params[0], &cur_val, true, body);
                emit_closure_eval_block(&cl.body, body);
                body.extend(lex_pre_tokens(&format!("}}; if {} {{ continue; }} {} = true; }}", pv, dv)).unwrap());
            }
            IterAdapter::Inspect(cl) => {
                body.push(PreTok::synth(PreTokKind::LBrace, "{"));
                emit_iter_val_bind(&cl.params[0], &cur_val, true, body);
                if cl.body.len() >= 2
                    && cl.body[0].kind == PreTokKind::LBrace
                    && skip_balanced_group(&cl.body, 0) == cl.body.len()
                {
                    body.extend_from_slice(&cl.body[1..cl.body.len() - 1]);
                } else {
                    body.extend_from_slice(&cl.body);
                    body.push(PreTok::punct(";"));
                }
                body.push(PreTok::synth(PreTokKind::RBrace, "}"));
            }
            IterAdapter::Scan(init_expr, cl) => {
                let id = *uid;
                *uid += 1;
                let sv = format!("__it_sc_{}", id);
                let ov = format!("__it_sco_{}", id);
                let nv = format!("__it_{}", id);
                pre.extend(lex_pre_tokens(&format!("let mut {} = (", sv)).unwrap());
                pre.extend(init_expr.iter().cloned());
                pre.extend(lex_pre_tokens(");").unwrap());
                body.extend(lex_pre_tokens(&format!("let {} = {{ let ", ov)).unwrap());
                body.extend(cl.params[0].iter().cloned());
                body.extend(lex_pre_tokens(&format!(" = &mut {};", sv)).unwrap());
                emit_iter_val_bind(&cl.params[1], &cur_val, false, body);
                emit_closure_eval_block(&cl.body, body);
                body.extend(
                    lex_pre_tokens(&format!(
                        "}}; let {} = match {} {{ Some(__scv) => __scv, None => {{ {} }} }};",
                        nv, ov, brk
                    ))
                    .unwrap(),
                );
                cur_val = IterVal::Var(nv, false);
                was_mapped = true;
                prev_map_opt = false;
            }
            IterAdapter::StepBy(expr) => {
                let sv = format!("__it_sb_{}", *uid);
                let iv = format!("__it_si_{}", *uid);
                let cv = format!("__it_sc_{}", *uid);
                *uid += 1;
                pre.extend(lex_pre_tokens(&format!("let {}: usize = (", sv)).unwrap());
                pre.extend(expr.iter().cloned());
                pre.extend(
                    lex_pre_tokens(&format!(
                        ") as usize; if {} == 0 {{ __eris_trap(1); }} let mut {}: usize = 0;",
                        sv, iv
                    ))
                    .unwrap(),
                );
                body.extend(
                    lex_pre_tokens(&format!(
                        "let {} = {}; {} += 1; if {} % {} != 0 {{ continue; }}",
                        cv, iv, iv, cv, sv
                    ))
                    .unwrap(),
                );
            }
            IterAdapter::Filter(cl) => {
                let pv = format!("__it_fp_{}", *uid);
                *uid += 1;
                body.extend(lex_pre_tokens(&format!("let {} = {{", pv)).unwrap());
                emit_iter_val_bind(&cl.params[0], &cur_val, true, body);
                emit_closure_eval_block(&cl.body, body);
                body.extend(lex_pre_tokens(&format!("}}; if !{} {{ continue; }}", pv)).unwrap());
            }
            IterAdapter::Map(cl) => {
                let nv = format!("__it_{}", *uid);
                *uid += 1;
                body.extend(lex_pre_tokens(&format!("let {} = {{", nv)).unwrap());
                emit_iter_val_bind(&cl.params[0], &cur_val, false, body);
                emit_closure_eval_block(&cl.body, body);
                body.extend(lex_pre_tokens("};").unwrap());
                cur_val = IterVal::Var(nv, false);
                was_mapped = true;
                prev_map_opt = cl.body.iter().any(|t| t.is_ident("Some") || t.is_ident("None"));
            }
            IterAdapter::FilterMap(cl) => {
                let ov = format!("__it_fmo_{}", *uid);
                let nv = format!("__it_{}", *uid);
                *uid += 1;
                body.extend(lex_pre_tokens(&format!("let {} = {{", ov)).unwrap());
                emit_iter_val_bind(&cl.params[0], &cur_val, false, body);
                emit_closure_eval_block(&cl.body, body);
                body.extend(
                    lex_pre_tokens(&format!(
                        "}}; let {} = match {} {{ Some(__fmv) => __fmv, None => {{ continue; }} }};",
                        nv, ov
                    ))
                    .unwrap(),
                );
                cur_val = IterVal::Var(nv, false);
                was_mapped = true;
                prev_map_opt = false;
            }
            IterAdapter::MapWhile(cl) => {
                let ov = format!("__it_mwo_{}", *uid);
                let nv = format!("__it_{}", *uid);
                *uid += 1;
                body.extend(lex_pre_tokens(&format!("let {} = {{", ov)).unwrap());
                emit_iter_val_bind(&cl.params[0], &cur_val, false, body);
                emit_closure_eval_block(&cl.body, body);
                body.extend(
                    lex_pre_tokens(&format!(
                        "}}; let {} = match {} {{ Some(__mwv) => __mwv, None => {{ {} }} }};",
                        nv, ov, brk
                    ))
                    .unwrap(),
                );
                cur_val = IterVal::Var(nv, false);
                was_mapped = true;
                prev_map_opt = false;
            }
            IterAdapter::FlatMap(cl) => {
                emit_iter_val_bind(&cl.params[0], &cur_val, false, body);
                let nv = format!("__it_{}", *uid);
                *uid += 1;
                body.push(PreTok::ident("for"));
                body.push(PreTok::ident(&nv));
                body.push(PreTok::ident("in"));
                body.extend(cl.body.iter().cloned());
                body.push(PreTok::synth(PreTokKind::LBrace, "{"));
                open_nested += 1;
                let inner_is_ref = flat_map_body_yields_ref(&cl.body);
                cur_val = IterVal::Var(nv, inner_is_ref);
                was_mapped = true;
                prev_map_opt = false;
            }
            IterAdapter::Flatten => {
                let cv = cur_val.var_name().unwrap_or("__it_0").to_string();
                let nv = format!("__it_{}", *uid);
                *uid += 1;
                if prev_map_opt {
                    body.extend(
                        lex_pre_tokens(&format!(
                            "let {} = match {} {{ Some(__flv) => __flv, None => {{ continue; }} }};",
                            nv, cv
                        ))
                        .unwrap(),
                    );
                    cur_val = IterVal::Var(nv, false);
                } else {
                    body.extend(lex_pre_tokens(&format!("for {} in {}.iter() {{", nv, cv)).unwrap());
                    open_nested += 1;
                    cur_val = IterVal::Var(nv, true);
                }
                was_mapped = true;
                prev_map_opt = false;
            }
        }
    }

    (cur_val, was_mapped, open_nested)
}
