//! Type-directed lowering for `__eris_fmt_spec(buf, expr, "spec")` (Milestone 44):
//! - Fixed-precision `f64` (`{:.N}`, `{:10.3}`, `{:+08.2}`)
//! - Radix integers (`{:x}`, `{:X}`, `{:#x}`, `{:#X}`, `{:b}`, `{:#b}`, `{:o}`, `{:#o}`)
//! - Width, alignment, fill, sign & zero-padding (`{:08}`, `{:<10}`, `{:>10}`, `{:^10}`, `{:*>8}`, `{:+}`)
//! - Recursive `{:?}` Debug formatting for primitives, `char`, `&str`, `String`, `Ordering`,
//!   `Option<T>`, `Result<T, E>`, `Vec<T>`, `&[T]`, `[T; N]`, tuples, and `#[derive(Debug)]` structs/enums.

use std::collections::HashMap;

use super::desugar_comb_expr;
use super::expr_ty::infer_expr_ty;
use super::types::{FnSigInfo, extract_generic_args};
use crate::modules::pretok::{PreTok, PreTokKind, lex_pre_tokens, skip_balanced_group, split_top_level_commas};

#[derive(Clone, Debug)]
struct FmtSpec {
    fill: u32,
    align: u8, // 0 = default, 1 = '<', 2 = '>', 3 = '^'
    sign_plus: bool,
    alt: bool,
    zero_pad: bool,
    width: usize,
    prec: i64, // -1 if omitted
    kind: char,
}

fn parse_fmt_spec(raw: &str) -> FmtSpec {
    let chars: Vec<char> = raw.chars().collect();
    let n = chars.len();
    let mut i = 0usize;
    let mut fill = ' ' as u32;
    let mut align = 0u8;
    if i + 1 < n && matches!(chars[i + 1], '<' | '>' | '^') {
        fill = chars[i] as u32;
        align = match chars[i + 1] {
            '<' => 1,
            '>' => 2,
            _ => 3,
        };
        i += 2;
    } else if i < n && matches!(chars[i], '<' | '>' | '^') {
        align = match chars[i] {
            '<' => 1,
            '>' => 2,
            _ => 3,
        };
        i += 1;
    }
    let mut sign_plus = false;
    if i < n && (chars[i] == '+' || chars[i] == '-') {
        sign_plus = chars[i] == '+';
        i += 1;
    }
    let mut alt = false;
    if i < n && chars[i] == '#' {
        alt = true;
        i += 1;
    }
    let mut zero_pad = false;
    if i < n && chars[i] == '0' && !(i + 1 < n && matches!(chars[i + 1], '.' | '?' | 'x' | 'X' | 'b' | 'o' | 'e' | 'E'))
    {
        zero_pad = true;
        i += 1;
    }
    let mut width = 0usize;
    while i < n && chars[i].is_ascii_digit() {
        width = width.saturating_mul(10).saturating_add((chars[i] as u8 - b'0') as usize);
        i += 1;
    }
    let mut prec = -1i64;
    if i < n && chars[i] == '.' {
        i += 1;
        let mut pval = 0i64;
        while i < n && chars[i].is_ascii_digit() {
            pval = pval.saturating_mul(10).saturating_add((chars[i] as u8 - b'0') as i64);
            i += 1;
        }
        prec = pval;
    }
    let kind = if i < n { chars[i] } else { ' ' };
    FmtSpec { fill, align, sign_plus, alt, zero_pad, width, prec, kind }
}

fn unquote_spec_lit(toks: &[PreTok]) -> Option<String> {
    if toks.len() != 1 || toks[0].kind != PreTokKind::String {
        return None;
    }
    let s = &toks[0].text;
    if s.len() < 2 || !s.starts_with('"') || !s.ends_with('"') {
        return None;
    }
    let mut out = String::new();
    let bytes = s[1..s.len() - 1].as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'\\' && i + 1 < bytes.len() {
            out.push(match bytes[i + 1] {
                b'\\' => '\\',
                b'"' => '"',
                b'n' => '\n',
                b't' => '\t',
                b'r' => '\r',
                c => c as char,
            });
            i += 2;
        } else {
            let ch = s[1 + i..s.len() - 1].chars().next()?;
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    Some(out)
}

/// Peel leading `&` / `&mut` wrapper layers WITHOUT peeling `&str` or `&[T]` / `&mut [T]`.
fn peel_wrapper_refs(ty: &[PreTok]) -> (usize, &[PreTok]) {
    let mut cur = ty;
    let mut refs = 0usize;
    loop {
        if cur.first().is_some_and(|t| t.is_punct("&")) {
            let mut k = 1usize;
            if k < cur.len() && cur[k].kind == PreTokKind::Lifetime {
                k += 1;
            }
            if k < cur.len() && cur[k].is_ident("mut") {
                k += 1;
            }
            if k + 1 == cur.len() && cur[k].is_ident("str") {
                break;
            }
            if k < cur.len()
                && cur[k].kind == PreTokKind::LBracket
                && cur.last().is_some_and(|t| t.kind == PreTokKind::RBracket)
            {
                let inner = &cur[k + 1..cur.len() - 1];
                if !inner.iter().any(|t| t.is_punct(";")) {
                    break;
                }
            }
            refs += 1;
            cur = &cur[k..];
            continue;
        }
        break;
    }
    (refs, cur)
}

fn is_primitive_copy_base(ty: &[PreTok]) -> bool {
    if ty.len() == 1 && ty[0].kind == PreTokKind::Ident {
        return matches!(
            ty[0].text.as_str(),
            "i64" | "i32" | "isize" | "u64" | "u32" | "usize" | "u8" | "f64" | "f32" | "bool" | "char" | "Ordering"
        );
    }
    ty.first().is_some_and(|t| t.is_punct("&"))
}

fn is_simple_place(expr: &[PreTok]) -> bool {
    if expr.is_empty() || expr[0].kind != PreTokKind::Ident {
        return false;
    }
    if matches!(expr[0].text.as_str(), "true" | "false" | "None") {
        return false;
    }
    let mut i = 1usize;
    while i < expr.len() {
        if expr[i].is_punct(".")
            && i + 1 < expr.len()
            && matches!(expr[i + 1].kind, PreTokKind::Ident | PreTokKind::Int)
        {
            i += 2;
        } else if expr[i].kind == PreTokKind::LBracket {
            i = skip_balanced_group(expr, i);
        } else {
            return false;
        }
    }
    true
}

fn split_array_elem_ty(ty: &[PreTok]) -> Option<&[PreTok]> {
    if ty.len() >= 4 && ty[0].kind == PreTokKind::LBracket && ty.last()?.kind == PreTokKind::RBracket {
        let inner = &ty[1..ty.len() - 1];
        let mut depth = 0usize;
        for (idx, tok) in inner.iter().enumerate() {
            match tok.kind {
                PreTokKind::LParen | PreTokKind::LBracket => depth += 1,
                PreTokKind::RParen | PreTokKind::RBracket => depth = depth.saturating_sub(1),
                _ if depth == 0 && tok.is_punct(";") => return Some(&inner[..idx]),
                _ => {}
            }
        }
    }
    None
}

fn extract_slice_elem_ty(ty: &[PreTok]) -> Option<&[PreTok]> {
    if !ty.first().is_some_and(|t| t.is_punct("&")) {
        return None;
    }
    let mut k = 1usize;
    if k < ty.len() && ty[k].kind == PreTokKind::Lifetime {
        k += 1;
    }
    if k < ty.len() && ty[k].is_ident("mut") {
        k += 1;
    }
    if k < ty.len() && ty[k].kind == PreTokKind::LBracket && ty.last()?.kind == PreTokKind::RBracket {
        let inner = &ty[k + 1..ty.len() - 1];
        if !inner.iter().any(|t| t.is_punct(";")) {
            return Some(inner);
        }
    }
    None
}

fn split_tuple_elem_tys(ty: &[PreTok]) -> Option<Vec<&[PreTok]>> {
    if ty.len() < 2 || ty[0].kind != PreTokKind::LParen || ty.last()?.kind != PreTokKind::RParen {
        return None;
    }
    let inner = &ty[1..ty.len() - 1];
    if inner.is_empty() {
        return Some(Vec::new());
    }
    let mut parts = Vec::new();
    let mut depth = 0usize;
    let mut angle = 0usize;
    let mut start = 0usize;
    for (idx, tok) in inner.iter().enumerate() {
        match tok.kind {
            PreTokKind::LParen | PreTokKind::LBracket | PreTokKind::LBrace => depth += 1,
            PreTokKind::RParen | PreTokKind::RBracket | PreTokKind::RBrace => depth = depth.saturating_sub(1),
            _ if depth == 0 && tok.is_punct("<") => angle += 1,
            _ if depth == 0 && tok.is_punct(">") => angle = angle.saturating_sub(1),
            _ if depth == 0 && tok.is_punct(">>") => angle = angle.saturating_sub(2),
            _ if depth == 0 && angle == 0 && tok.is_punct(",") => {
                if idx > start {
                    parts.push(&inner[start..idx]);
                }
                start = idx + 1;
            }
            _ => {}
        }
    }
    if start < inner.len() {
        parts.push(&inner[start..]);
    }
    Some(parts)
}

fn is_str_ref_ty(ty: &[PreTok]) -> bool {
    if !ty.first().is_some_and(|t| t.is_punct("&")) {
        return false;
    }
    let mut k = 1usize;
    if k < ty.len() && ty[k].kind == PreTokKind::Lifetime {
        k += 1;
    }
    k + 1 == ty.len() && ty[k].is_ident("str")
}

/// Format `buf_arg` as both a `&mut String` expression (for fn calls) and a receiver (for `.push_str()`).
struct BufTarget<'a> {
    call_arg: &'a [PreTok],
    method_recv: Vec<PreTok>,
}

impl<'a> BufTarget<'a> {
    fn from_arg(call_arg: &'a [PreTok]) -> Self {
        let method_recv = if call_arg.len() >= 3 && call_arg[0].is_punct("&") && call_arg[1].is_ident("mut") {
            call_arg[2..].to_vec()
        } else {
            call_arg.to_vec()
        };
        Self { call_arg, method_recv }
    }

    fn push_str_stmt(&self, lit: &str, out: &mut Vec<PreTok>) {
        out.extend(self.method_recv.iter().cloned());
        out.extend(lex_pre_tokens(&format!(".push_str(\"{}\");", lit)).unwrap());
    }

    fn push_byte_stmt(&self, byte: u8, out: &mut Vec<PreTok>) {
        out.extend(self.method_recv.iter().cloned());
        out.extend(lex_pre_tokens(&format!(".push_byte({}u8);", byte)).unwrap());
    }
}

fn deref_expr(expr: &[PreTok], count: usize) -> Vec<PreTok> {
    if count == 0 {
        return expr.to_vec();
    }
    let mut out = Vec::with_capacity(expr.len() + count + 2);
    for _ in 0..count {
        out.push(PreTok::punct("*"));
    }
    if expr.len() > 1 {
        out.push(PreTok::synth(PreTokKind::LParen, "("));
        out.extend(expr.iter().cloned());
        out.push(PreTok::synth(PreTokKind::RParen, ")"));
    } else {
        out.extend(expr.iter().cloned());
    }
    out
}

/// Bind `expr` (of type `ty`, with `refs` leading `&` wrapper layers) to a borrowed reference variable
/// `ref_var` without moving a place expression, emitting `let` statements into `out`.
fn bind_borrowed_ref(expr: &[PreTok], refs: usize, uid: &mut usize, out: &mut Vec<PreTok>) -> String {
    let rv = format!("__eris_fv_{}", *uid);
    *uid += 1;
    if refs >= 1 {
        let inner = deref_expr(expr, refs - 1);
        out.extend(lex_pre_tokens(&format!("let {} =", rv)).unwrap());
        out.extend(inner);
        out.push(PreTok::punct(";"));
    } else if is_simple_place(expr) {
        out.extend(lex_pre_tokens(&format!("let {} = &", rv)).unwrap());
        out.extend(expr.iter().cloned());
        out.push(PreTok::punct(";"));
    } else {
        let tv = format!("__eris_ft_{}", *uid);
        *uid += 1;
        out.extend(lex_pre_tokens(&format!("let {} = (", tv)).unwrap());
        out.extend(expr.iter().cloned());
        out.extend(lex_pre_tokens(&format!("); let {} = &{};", rv, tv)).unwrap());
    }
    rv
}

fn emit_debug_fmt_into(
    buf: &BufTarget<'_>,
    expr: &[PreTok],
    ty: &[PreTok],
    fn_sigs: &HashMap<String, FnSigInfo>,
    uid: &mut usize,
    out: &mut Vec<PreTok>,
) {
    let (refs, base_ty) = peel_wrapper_refs(ty);
    if base_ty.len() == 1 && base_ty[0].kind == PreTokKind::Ident {
        let tn = base_ty[0].text.as_str();
        match tn {
            "i64" | "i32" | "isize" | "u64" | "u32" | "usize" | "u8" | "bool" => {
                out.push(PreTok::ident("__eris_fmt_push"));
                out.push(PreTok::synth(PreTokKind::LParen, "("));
                out.extend(buf.call_arg.iter().cloned());
                out.push(PreTok::punct(","));
                out.extend(deref_expr(expr, refs));
                out.push(PreTok::synth(PreTokKind::RParen, ")"));
                out.push(PreTok::punct(";"));
                return;
            }
            "f64" | "f32" => {
                out.push(PreTok::ident("__eris_fmt_spec_f64_debug"));
                out.push(PreTok::synth(PreTokKind::LParen, "("));
                out.extend(buf.call_arg.iter().cloned());
                out.push(PreTok::punct(","));
                out.extend(deref_expr(expr, refs));
                out.push(PreTok::synth(PreTokKind::RParen, ")"));
                out.push(PreTok::punct(";"));
                return;
            }
            "char" => {
                out.push(PreTok::ident("__eris_fmt_spec_debug_char"));
                out.push(PreTok::synth(PreTokKind::LParen, "("));
                out.extend(buf.call_arg.iter().cloned());
                out.push(PreTok::punct(","));
                out.extend(deref_expr(expr, refs));
                out.push(PreTok::synth(PreTokKind::RParen, ")"));
                out.push(PreTok::punct(";"));
                return;
            }
            "String" => {
                let rv = bind_borrowed_ref(expr, refs, uid, out);
                out.push(PreTok::ident("__eris_fmt_spec_debug_str"));
                out.push(PreTok::synth(PreTokKind::LParen, "("));
                out.extend(buf.call_arg.iter().cloned());
                out.extend(lex_pre_tokens(&format!(", {}.as_str());", rv)).unwrap());
                return;
            }
            "Ordering" => {
                let val_toks = deref_expr(expr, refs);
                out.push(PreTok::ident("match"));
                out.extend(val_toks);
                out.push(PreTok::synth(PreTokKind::LBrace, "{"));
                for (var, lit) in
                    [("Ordering::Less", "Less"), ("Ordering::Equal", "Equal"), ("Ordering::Greater", "Greater")]
                {
                    out.extend(lex_pre_tokens(&format!("{} => {{", var)).unwrap());
                    buf.push_str_stmt(lit, out);
                    out.extend(lex_pre_tokens("},").unwrap());
                }
                out.push(PreTok::synth(PreTokKind::RBrace, "}"));
                return;
            }
            _ => {
                // User struct or enum implementing `#[derive(Debug)]` (`T::__eris_fmt_debug(&self, out)`).
                let dbg_fn = format!("{}::__eris_fmt_debug", tn);
                if fn_sigs.contains_key(&dbg_fn) || tn.chars().next().is_some_and(|c| c.is_ascii_uppercase()) {
                    let rv = bind_borrowed_ref(expr, refs, uid, out);
                    out.extend(lex_pre_tokens(&format!("{}::__eris_fmt_debug({}, ", tn, rv)).unwrap());
                    out.extend(buf.call_arg.iter().cloned());
                    out.extend(lex_pre_tokens(");").unwrap());
                    return;
                }
            }
        }
    }
    if is_str_ref_ty(base_ty) {
        out.push(PreTok::ident("__eris_fmt_spec_debug_str"));
        out.push(PreTok::synth(PreTokKind::LParen, "("));
        out.extend(buf.call_arg.iter().cloned());
        out.push(PreTok::punct(","));
        out.extend(deref_expr(expr, refs));
        out.push(PreTok::synth(PreTokKind::RParen, ")"));
        out.push(PreTok::punct(";"));
        return;
    }
    if let Some(opt_args) = extract_generic_args(base_ty, "Option")
        && opt_args.len() == 1
    {
        let rv = bind_borrowed_ref(expr, refs, uid, out);
        let iv = format!("__eris_do_{}", *uid);
        *uid += 1;
        out.extend(lex_pre_tokens(&format!("match {} {{ Some({}) => {{", rv, iv)).unwrap());
        buf.push_str_stmt("Some(", out);
        emit_debug_fmt_into(buf, &[PreTok::ident(&iv)], &opt_args[0], fn_sigs, uid, out);
        buf.push_byte_stmt(41, out);
        out.extend(lex_pre_tokens("}, None => {").unwrap());
        buf.push_str_stmt("None", out);
        out.extend(lex_pre_tokens("}, }").unwrap());
        return;
    }
    if let Some(res_args) = extract_generic_args(base_ty, "Result")
        && res_args.len() == 2
    {
        let rv = bind_borrowed_ref(expr, refs, uid, out);
        let ov = format!("__eris_dr_o_{}", *uid);
        let ev = format!("__eris_dr_e_{}", *uid);
        *uid += 1;
        out.extend(lex_pre_tokens(&format!("match {} {{ Ok({}) => {{", rv, ov)).unwrap());
        buf.push_str_stmt("Ok(", out);
        emit_debug_fmt_into(buf, &[PreTok::ident(&ov)], &res_args[0], fn_sigs, uid, out);
        buf.push_byte_stmt(41, out);
        out.extend(lex_pre_tokens(&format!("}}, Err({}) => {{", ev)).unwrap());
        buf.push_str_stmt("Err(", out);
        emit_debug_fmt_into(buf, &[PreTok::ident(&ev)], &res_args[1], fn_sigs, uid, out);
        buf.push_byte_stmt(41, out);
        out.extend(lex_pre_tokens("}, }").unwrap());
        return;
    }
    // `Vec<T>`, `&[T]`, `&mut [T]`, `[T; N]` -> `[e0, e1, ...]`
    let seq_elem: Option<(Vec<PreTok>, bool)> = if let Some(vargs) = extract_generic_args(base_ty, "Vec")
        && vargs.len() == 1
    {
        Some((vargs[0].clone(), false))
    } else if let Some(et) = extract_slice_elem_ty(base_ty) {
        Some((et.to_vec(), true))
    } else if let Some(et) = split_array_elem_ty(base_ty) {
        Some((et.to_vec(), false))
    } else {
        None
    };
    if let Some((elem_ty_vec, is_slice)) = seq_elem {
        let elem_ty = elem_ty_vec.as_slice();
        let sv = if is_slice {
            let v = format!("__eris_ds_{}", *uid);
            *uid += 1;
            out.extend(lex_pre_tokens(&format!("let {} =", v)).unwrap());
            out.extend(deref_expr(expr, refs));
            out.push(PreTok::punct(";"));
            v
        } else {
            bind_borrowed_ref(expr, refs, uid, out)
        };
        let iv = format!("__eris_di_{}", *uid);
        *uid += 1;
        buf.push_byte_stmt(91, out);
        out.extend(
            lex_pre_tokens(&format!("let mut {}: usize = 0; while {} < {}.len() {{ if {} > 0 {{", iv, iv, sv, iv))
                .unwrap(),
        );
        buf.push_str_stmt(", ", out);
        out.push(PreTok::synth(PreTokKind::RBrace, "}"));
        if is_primitive_copy_base(elem_ty) {
            let elem_e = lex_pre_tokens(&format!("{}[{}]", sv, iv)).unwrap();
            emit_debug_fmt_into(buf, &elem_e, elem_ty, fn_sigs, uid, out);
        } else {
            let elem_e = lex_pre_tokens(&format!("&{}[{}]", sv, iv)).unwrap();
            let mut ref_elem_ty = vec![PreTok::punct("&")];
            ref_elem_ty.extend(elem_ty.iter().cloned());
            emit_debug_fmt_into(buf, &elem_e, &ref_elem_ty, fn_sigs, uid, out);
        }
        out.extend(lex_pre_tokens(&format!("{} += 1; }}", iv)).unwrap());
        buf.push_byte_stmt(93, out);
        return;
    }
    // `VecDeque<T>` -> `[e0, e1, ...]` and `BTreeSet<T>` -> `{e0, e1, ...}` (sorted!)
    let col_seq: Option<(Vec<PreTok>, u8, u8)> = if let Some(dargs) = extract_generic_args(base_ty, "VecDeque")
        && !dargs.is_empty()
    {
        Some((dargs[0].clone(), 91u8, 93u8))
    } else if let Some(sargs) = extract_generic_args(base_ty, "BTreeSet")
        && !sargs.is_empty()
    {
        Some((sargs[0].clone(), 123u8, 125u8))
    } else {
        None
    };
    if let Some((elem_ty_vec, open_b, close_b)) = col_seq {
        let elem_ty = elem_ty_vec.as_slice();
        let sv = bind_borrowed_ref(expr, refs, uid, out);
        let iv = format!("__eris_di_{}", *uid);
        *uid += 1;
        buf.push_byte_stmt(open_b, out);
        out.extend(
            lex_pre_tokens(&format!("let mut {}: usize = 0; while {} < {}.len() {{ if {} > 0 {{", iv, iv, sv, iv))
                .unwrap(),
        );
        buf.push_str_stmt(", ", out);
        out.push(PreTok::synth(PreTokKind::RBrace, "}"));
        let elem_e = lex_pre_tokens(&format!("{}.__eris_ref_at({})", sv, iv)).unwrap();
        let mut ref_elem_ty = vec![PreTok::punct("&")];
        ref_elem_ty.extend(elem_ty.iter().cloned());
        emit_debug_fmt_into(buf, &elem_e, &ref_elem_ty, fn_sigs, uid, out);
        out.extend(lex_pre_tokens(&format!("{} += 1; }}", iv)).unwrap());
        buf.push_byte_stmt(close_b, out);
        return;
    }
    // `BTreeMap<K, V>` -> `{k0: v0, k1: v1, ...}` (deterministic sorted key order!)
    if let Some(margs) = extract_generic_args(base_ty, "BTreeMap")
        && margs.len() >= 2
    {
        let k_ty = margs[0].as_slice();
        let v_ty = margs[1].as_slice();
        let mv = bind_borrowed_ref(expr, refs, uid, out);
        let iv = format!("__eris_di_{}", *uid);
        let kv = format!("__eris_dk_{}", *uid);
        *uid += 1;
        buf.push_byte_stmt(123, out);
        out.extend(
            lex_pre_tokens(&format!("let mut {}: usize = 0; while {} < {}.len() {{ if {} > 0 {{", iv, iv, mv, iv))
                .unwrap(),
        );
        buf.push_str_stmt(", ", out);
        out.push(PreTok::synth(PreTokKind::RBrace, "}"));
        // Zero-copy reference directly into BTreeMap's heap key slot!
        out.extend(lex_pre_tokens(&format!("let {}: &", kv)).unwrap());
        out.extend(k_ty.iter().cloned());
        out.extend(lex_pre_tokens(&format!(" = __eris_raw_ref({}.keys + ({} as i64) * 64i64);", mv, iv)).unwrap());
        let mut ref_k_ty = vec![PreTok::punct("&")];
        ref_k_ty.extend(k_ty.iter().cloned());
        emit_debug_fmt_into(buf, &[PreTok::ident(&kv)], &ref_k_ty, fn_sigs, uid, out);
        buf.push_str_stmt(": ", out);
        let val_e = lex_pre_tokens(&format!("{}.__eris_val_ref_at({})", mv, iv)).unwrap();
        let mut ref_v_ty = vec![PreTok::punct("&")];
        ref_v_ty.extend(v_ty.iter().cloned());
        emit_debug_fmt_into(buf, &val_e, &ref_v_ty, fn_sigs, uid, out);
        out.extend(lex_pre_tokens(&format!("{} += 1; }}", iv)).unwrap());
        buf.push_byte_stmt(125, out);
        return;
    }
    // Tuples `()` and `(T0, T1, ...)`
    if let Some(elems) = split_tuple_elem_tys(base_ty) {
        if elems.is_empty() {
            buf.push_str_stmt("()", out);
            return;
        }
        let tv = bind_borrowed_ref(expr, refs, uid, out);
        buf.push_byte_stmt(40, out);
        for (idx, ety) in elems.iter().enumerate() {
            if idx > 0 {
                buf.push_str_stmt(", ", out);
            }
            if is_primitive_copy_base(ety) {
                let fe = lex_pre_tokens(&format!("{}.{}", tv, idx)).unwrap();
                emit_debug_fmt_into(buf, &fe, ety, fn_sigs, uid, out);
            } else {
                let fe = lex_pre_tokens(&format!("&{}.{}", tv, idx)).unwrap();
                let mut rty = vec![PreTok::punct("&")];
                rty.extend(ety.iter().cloned());
                emit_debug_fmt_into(buf, &fe, &rty, fn_sigs, uid, out);
            }
        }
        if elems.len() == 1 {
            buf.push_byte_stmt(44, out);
        }
        buf.push_byte_stmt(41, out);
        return;
    }
    // Fallback: scalar `__eris_fmt_push`.
    out.push(PreTok::ident("__eris_fmt_push"));
    out.push(PreTok::synth(PreTokKind::LParen, "("));
    out.extend(buf.call_arg.iter().cloned());
    out.push(PreTok::punct(","));
    out.extend(deref_expr(expr, refs));
    out.push(PreTok::synth(PreTokKind::RParen, ")"));
    out.push(PreTok::punct(";"));
}

/// Lower `__eris_fmt_spec(buf, expr, "spec")` or `__eris_print_spec(expr, "spec")` at `tokens[i]`.
pub(super) fn try_lower_fmt_spec_call(
    tokens: &[PreTok],
    i: usize,
    hoisted: &mut Vec<PreTok>,
    vars: &HashMap<String, Vec<PreTok>>,
    fn_sigs: &HashMap<String, FnSigInfo>,
    uid: &mut usize,
) -> Option<(Vec<PreTok>, usize)> {
    let is_print = tokens[i].is_ident("__eris_print_spec");
    if (!is_print && !tokens[i].is_ident("__eris_fmt_spec"))
        || i + 1 >= tokens.len()
        || tokens[i + 1].kind != PreTokKind::LParen
    {
        return None;
    }
    let end = skip_balanced_group(tokens, i + 1);
    let args = split_top_level_commas(&tokens[i + 2..end - 1]);
    let (raw_buf, raw_expr, raw_spec) = if is_print {
        if args.len() != 2 {
            return None;
        }
        (None, &args[0], &args[1])
    } else {
        if args.len() != 3 {
            return None;
        }
        (Some(args[0].as_slice()), &args[1], &args[2])
    };
    let spec_str = unquote_spec_lit(raw_spec)?;
    let spec = parse_fmt_spec(&spec_str);
    let expr_l = desugar_comb_expr(raw_expr, hoisted, vars, fn_sigs, uid);
    let ty = infer_expr_ty(raw_expr, vars, fn_sigs)
        .or_else(|| infer_expr_ty(&expr_l, vars, fn_sigs))
        .unwrap_or_else(|| vec![PreTok::ident("i64")]);
    let (refs, base_ty) = peel_wrapper_refs(&ty);
    // Zero-allocation fast path: `println!("{:?}", scalar_int_or_bool)` -> `__eris_write_i64(val)`.
    if is_print
        && spec.kind == '?'
        && spec.width == 0
        && base_ty.len() == 1
        && matches!(base_ty[0].text.as_str(), "i64" | "i32" | "isize" | "u64" | "u32" | "usize" | "u8" | "bool")
    {
        let mut out = vec![PreTok::ident("__eris_write_i64"), PreTok::synth(PreTokKind::LParen, "(")];
        out.extend(deref_expr(&expr_l, refs));
        out.push(PreTok::synth(PreTokKind::RParen, ")"));
        return Some((out, end));
    }

    let mut out = vec![PreTok::synth(PreTokKind::LBrace, "{")];
    let print_buf_var = if is_print {
        let bv = format!("__eris_ps_{}", *uid);
        *uid += 1;
        out.extend(lex_pre_tokens(&format!("let mut {} = String::new();", bv)).unwrap());
        Some(bv)
    } else {
        None
    };
    let owned_buf_arg = print_buf_var.as_ref().map(|bv| lex_pre_tokens(&format!("&mut {}", bv)).unwrap());
    let buf_arg_slice: &[PreTok] = match (&owned_buf_arg, raw_buf) {
        (Some(v), _) => v.as_slice(),
        (None, Some(s)) => s,
        _ => return None,
    };
    let buf = BufTarget::from_arg(buf_arg_slice);

    if spec.kind == '?' {
        let dbg_pads_leaf = base_ty.len() == 1
            && matches!(
                base_ty[0].text.as_str(),
                "i64" | "i32" | "isize" | "u64" | "u32" | "usize" | "u8" | "f64" | "f32" | "bool"
            );
        if spec.width > 0 && dbg_pads_leaf {
            let tv = format!("__eris_df_{}", *uid);
            *uid += 1;
            out.extend(lex_pre_tokens(&format!("let mut {} = String::new();", tv)).unwrap());
            let tmp_arg = lex_pre_tokens(&format!("&mut {}", tv)).unwrap();
            let tmp_buf = BufTarget::from_arg(&tmp_arg);
            emit_debug_fmt_into(&tmp_buf, &expr_l, &ty, fn_sigs, uid, &mut out);
            out.push(PreTok::ident("__eris_fmt_spec_str"));
            out.push(PreTok::synth(PreTokKind::LParen, "("));
            out.extend(buf.call_arg.iter().cloned());
            out.extend(
                lex_pre_tokens(&format!(
                    ", {}.as_str(), -1i64, {}u32, {}u8, {});",
                    tv, spec.fill, spec.align, spec.width
                ))
                .unwrap(),
            );
        } else {
            emit_debug_fmt_into(&buf, &expr_l, &ty, fn_sigs, uid, &mut out);
        }
        if let Some(ref bv) = print_buf_var {
            out.extend(
                lex_pre_tokens(&format!("__eris_write_str({b}.as_str().as_ptr(), {b}.len());", b = bv)).unwrap(),
            );
        }
        out.push(PreTok::synth(PreTokKind::RBrace, "}"));
        return Some((out, end));
    }

    if matches!(spec.kind, 'x' | 'X' | 'b' | 'o') {
        let bits: u32 = if base_ty.len() == 1 {
            match base_ty[0].text.as_str() {
                "u8" => 8,
                "i32" | "u32" => 32,
                _ => 64,
            }
        } else {
            64
        };
        let base: u64 = match spec.kind {
            'x' | 'X' => 16,
            'b' => 2,
            _ => 8,
        };
        let upper = spec.kind == 'X';
        out.push(PreTok::ident("__eris_fmt_spec_radix"));
        out.push(PreTok::synth(PreTokKind::LParen, "("));
        out.extend(buf.call_arg.iter().cloned());
        out.push(PreTok::punct(","));
        out.push(PreTok::synth(PreTokKind::LParen, "("));
        out.extend(deref_expr(&expr_l, refs));
        out.extend(
            lex_pre_tokens(&format!(
                ") as u64, {}u32, {}u64, {}, {}, {}, {}u32, {}u8, {});",
                bits, base, upper, spec.alt, spec.zero_pad, spec.fill, spec.align, spec.width
            ))
            .unwrap(),
        );
        if let Some(ref bv) = print_buf_var {
            out.extend(
                lex_pre_tokens(&format!("__eris_write_str({b}.as_str().as_ptr(), {b}.len());", b = bv)).unwrap(),
            );
        }
        out.push(PreTok::synth(PreTokKind::RBrace, "}"));
        return Some((out, end));
    }

    // Scientific float notation (`{:e}`, `{:E}`, `{:.Ne}`, `{:.NE}`, `{:+.Ne}`, `{:0W.Ne}`).
    if matches!(spec.kind, 'e' | 'E') && base_ty.len() == 1 && matches!(base_ty[0].text.as_str(), "f64" | "f32") {
        let upper = spec.kind == 'E';
        out.push(PreTok::ident("__eris_fmt_spec_f64_exp"));
        out.push(PreTok::synth(PreTokKind::LParen, "("));
        out.extend(buf.call_arg.iter().cloned());
        out.push(PreTok::punct(","));
        out.extend(deref_expr(&expr_l, refs));
        out.extend(
            lex_pre_tokens(&format!(
                ", {}i64, {}, {}, {}, {}u32, {}u8, {});",
                spec.prec, upper, spec.sign_plus, spec.zero_pad, spec.fill, spec.align, spec.width
            ))
            .unwrap(),
        );
        if let Some(ref bv) = print_buf_var {
            out.extend(
                lex_pre_tokens(&format!("__eris_write_str({b}.as_str().as_ptr(), {b}.len());", b = bv)).unwrap(),
            );
        }
        out.push(PreTok::synth(PreTokKind::RBrace, "}"));
        return Some((out, end));
    }

    // Display formatting with width/align/fill/sign/zero_pad/precision.
    if base_ty.len() == 1 && matches!(base_ty[0].text.as_str(), "f64" | "f32") {
        out.push(PreTok::ident("__eris_fmt_spec_f64_fixed"));
        out.push(PreTok::synth(PreTokKind::LParen, "("));
        out.extend(buf.call_arg.iter().cloned());
        out.push(PreTok::punct(","));
        out.extend(deref_expr(&expr_l, refs));
        out.extend(
            lex_pre_tokens(&format!(
                ", {}i64, {}, {}, {}u32, {}u8, {});",
                spec.prec, spec.sign_plus, spec.zero_pad, spec.fill, spec.align, spec.width
            ))
            .unwrap(),
        );
    } else if is_str_ref_ty(base_ty) {
        out.push(PreTok::ident("__eris_fmt_spec_str"));
        out.push(PreTok::synth(PreTokKind::LParen, "("));
        out.extend(buf.call_arg.iter().cloned());
        out.push(PreTok::punct(","));
        out.extend(deref_expr(&expr_l, refs));
        out.extend(
            lex_pre_tokens(&format!(", {}i64, {}u32, {}u8, {});", spec.prec, spec.fill, spec.align, spec.width))
                .unwrap(),
        );
    } else if base_ty.len() == 1 && base_ty[0].is_ident("String") {
        let rv = bind_borrowed_ref(&expr_l, refs, uid, &mut out);
        out.push(PreTok::ident("__eris_fmt_spec_str"));
        out.push(PreTok::synth(PreTokKind::LParen, "("));
        out.extend(buf.call_arg.iter().cloned());
        out.extend(
            lex_pre_tokens(&format!(
                ", {}.as_str(), {}i64, {}u32, {}u8, {});",
                rv, spec.prec, spec.fill, spec.align, spec.width
            ))
            .unwrap(),
        );
    } else if base_ty.len() == 1 && base_ty[0].is_ident("bool") {
        out.push(PreTok::ident("__eris_fmt_spec_str"));
        out.push(PreTok::synth(PreTokKind::LParen, "("));
        out.extend(buf.call_arg.iter().cloned());
        out.extend(lex_pre_tokens(", if (").unwrap());
        out.extend(deref_expr(&expr_l, refs));
        out.extend(
            lex_pre_tokens(&format!(
                ") {{ \"true\" }} else {{ \"false\" }}, {}i64, {}u32, {}u8, {});",
                spec.prec, spec.fill, spec.align, spec.width
            ))
            .unwrap(),
        );
    } else if base_ty.len() == 1 && base_ty[0].is_ident("char") {
        let cv = format!("__eris_fc_{}", *uid);
        *uid += 1;
        out.extend(lex_pre_tokens(&format!("let mut {} = String::new(); {}.push(", cv, cv)).unwrap());
        out.extend(deref_expr(&expr_l, refs));
        out.extend(lex_pre_tokens("); __eris_fmt_spec_str(").unwrap());
        out.extend(buf.call_arg.iter().cloned());
        out.extend(
            lex_pre_tokens(&format!(
                ", {}.as_str(), {}i64, {}u32, {}u8, {});",
                cv, spec.prec, spec.fill, spec.align, spec.width
            ))
            .unwrap(),
        );
    } else {
        let is_unsigned = base_ty.len() == 1 && matches!(base_ty[0].text.as_str(), "u64" | "u32" | "usize" | "u8");
        out.push(PreTok::ident("__eris_fmt_spec_int"));
        out.push(PreTok::synth(PreTokKind::LParen, "("));
        out.extend(buf.call_arg.iter().cloned());
        out.push(PreTok::punct(","));
        out.push(PreTok::synth(PreTokKind::LParen, "("));
        out.extend(deref_expr(&expr_l, refs));
        out.extend(
            lex_pre_tokens(&format!(
                ") as i64, {}, {}, {}, {}u32, {}u8, {});",
                is_unsigned, spec.sign_plus, spec.zero_pad, spec.fill, spec.align, spec.width
            ))
            .unwrap(),
        );
    }
    if let Some(ref bv) = print_buf_var {
        out.extend(lex_pre_tokens(&format!("__eris_write_str({b}.as_str().as_ptr(), {b}.len());", b = bv)).unwrap());
    }
    out.push(PreTok::synth(PreTokKind::RBrace, "}"));
    Some((out, end))
}
