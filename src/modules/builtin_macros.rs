//! Built-in Rust standard macros (`println!`, `print!`, `format!`, `vec!`, `assert*!`, `dbg!`, `matches!`, `panic!`).

use std::collections::HashMap;

use super::pretok::{
    PreTok, PreTokKind, find_top_level_semi, is_ident_cont_byte, is_ident_start_byte, lex_pre_tokens,
    split_top_level_commas,
};

pub(crate) fn is_builtin_macro(name: &str) -> bool {
    matches!(
        name,
        "println"
            | "print"
            | "eprintln"
            | "eprint"
            | "format"
            | "assert"
            | "assert_eq"
            | "assert_ne"
            | "dbg"
            | "vec"
            | "todo"
            | "unreachable"
            | "panic"
            | "matches"
    )
}

enum FmtPiece {
    Literal(String),
    Positional(usize, String),
    Named(String, String),
}

fn escape_rust_str_lit(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\t' => out.push_str("\\t"),
            '\r' => out.push_str("\\r"),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn split_fmt_pos_and_named<'a>(raw_args: &'a [Vec<PreTok>]) -> (Vec<&'a [PreTok]>, HashMap<String, &'a [PreTok]>) {
    let mut pos = Vec::new();
    let mut named = HashMap::new();
    for arg in raw_args {
        if arg.len() >= 3 && arg[0].kind == PreTokKind::Ident && arg[1].is_punct("=") {
            named.insert(arg[0].text.clone(), &arg[2..]);
        } else {
            pos.push(arg.as_slice());
        }
    }
    (pos, named)
}

fn parse_format_string(raw_str_tok: &str) -> Result<(Vec<FmtPiece>, usize), String> {
    if raw_str_tok.len() < 2 || !raw_str_tok.starts_with('"') || !raw_str_tok.ends_with('"') {
        return Err(format!("expected format string literal, got `{}`", raw_str_tok));
    }
    let inner = &raw_str_tok[1..raw_str_tok.len() - 1];
    let bytes = inner.as_bytes();
    let n = bytes.len();
    let mut pieces = Vec::new();
    let mut cur_lit = String::new();
    let mut next_pos = 0usize;
    let mut max_pos_used = 0usize;
    let mut i = 0usize;

    while i < n {
        let b = bytes[i];
        if b == b'\\' && i + 1 < n {
            // Preserve Rust escape sequences verbatim inside literal segments.
            cur_lit.push('\\');
            cur_lit.push(bytes[i + 1] as char);
            i += 2;
            continue;
        }
        if b == b'{' {
            if i + 1 < n && bytes[i + 1] == b'{' {
                cur_lit.push('{');
                i += 2;
                continue;
            }
            if !cur_lit.is_empty() {
                pieces.push(FmtPiece::Literal(std::mem::take(&mut cur_lit)));
            }
            let close = inner[i + 1..].find('}').map(|rel| i + 1 + rel);
            let Some(close_idx) = close else {
                return Err(format!("unclosed `{{` in format string {}", raw_str_tok));
            };
            let full_spec = &inner[i + 1..close_idx];
            let (target, fmt_spec) = match full_spec.find(':') {
                Some(col) => (&full_spec[..col], full_spec[col + 1..].to_string()),
                None => (full_spec, String::new()),
            };
            if target.is_empty() {
                pieces.push(FmtPiece::Positional(next_pos, fmt_spec));
                next_pos += 1;
                max_pos_used = max_pos_used.max(next_pos);
            } else if target.bytes().all(|ch| ch.is_ascii_digit()) {
                let idx =
                    target.parse::<usize>().map_err(|_| format!("invalid positional format index `{}`", target))?;
                pieces.push(FmtPiece::Positional(idx, fmt_spec));
                max_pos_used = max_pos_used.max(idx + 1);
            } else if is_valid_ident_str(target) {
                pieces.push(FmtPiece::Named(target.to_string(), fmt_spec));
            } else {
                return Err(format!("invalid format specifier `{{{}}}`", full_spec));
            }
            i = close_idx + 1;
            continue;
        }
        if b == b'}' {
            if i + 1 < n && bytes[i + 1] == b'}' {
                cur_lit.push('}');
                i += 2;
                continue;
            }
            return Err(format!("unmatched `}}` in format string {}", raw_str_tok));
        }
        // Copy UTF-8 character cleanly.
        let ch = inner[i..].chars().next().unwrap();
        cur_lit.push(ch);
        i += ch.len_utf8();
    }

    if !cur_lit.is_empty() {
        pieces.push(FmtPiece::Literal(cur_lit));
    }

    Ok((pieces, max_pos_used))
}

fn is_valid_ident_str(s: &str) -> bool {
    let bytes = s.as_bytes();
    !bytes.is_empty() && is_ident_start_byte(bytes[0]) && bytes[1..].iter().all(|&b| is_ident_cont_byte(b))
}

fn emit_write_str_stmts(raw_escaped_inner: &str, wrapped_block: bool, out: &mut Vec<PreTok>) {
    let lit = format!("\"{}\"", raw_escaped_inner);
    if wrapped_block {
        out.push(PreTok::synth(PreTokKind::LBrace, "{"));
    }
    out.push(PreTok::ident("let"));
    out.push(PreTok::ident("__s"));
    out.push(PreTok::punct("="));
    out.push(PreTok::synth(PreTokKind::String, lit));
    out.push(PreTok::punct(";"));
    out.push(PreTok::ident("__eris_write_str"));
    out.push(PreTok::synth(PreTokKind::LParen, "("));
    out.push(PreTok::ident("__s"));
    out.push(PreTok::punct("."));
    out.push(PreTok::ident("as_ptr"));
    out.push(PreTok::synth(PreTokKind::LParen, "("));
    out.push(PreTok::synth(PreTokKind::RParen, ")"));
    out.push(PreTok::punct(","));
    out.push(PreTok::ident("__s"));
    out.push(PreTok::punct("."));
    out.push(PreTok::ident("len"));
    out.push(PreTok::synth(PreTokKind::LParen, "("));
    out.push(PreTok::synth(PreTokKind::RParen, ")"));
    out.push(PreTok::synth(PreTokKind::RParen, ")"));
    out.push(PreTok::punct(";"));
    if wrapped_block {
        out.push(PreTok::synth(PreTokKind::RBrace, "}"));
    }
}

fn emit_write_nl_stmt(out: &mut Vec<PreTok>) {
    out.push(PreTok::ident("__eris_write_nl"));
    out.push(PreTok::synth(PreTokKind::LParen, "("));
    out.push(PreTok::synth(PreTokKind::RParen, ")"));
    out.push(PreTok::punct(";"));
}

fn emit_write_i64_stmt(expr: &[PreTok], out: &mut Vec<PreTok>) {
    out.push(PreTok::ident("__eris_write_i64"));
    out.push(PreTok::synth(PreTokKind::LParen, "("));
    out.extend(expr.iter().cloned());
    out.push(PreTok::synth(PreTokKind::RParen, ")"));
    out.push(PreTok::punct(";"));
}

fn emit_write_spec_stmt(expr: &[PreTok], spec: &str, out: &mut Vec<PreTok>) {
    out.push(PreTok::ident("__eris_print_spec"));
    out.push(PreTok::synth(PreTokKind::LParen, "("));
    out.extend(expr.iter().cloned());
    out.push(PreTok::punct(","));
    out.push(PreTok::synth(PreTokKind::String, escape_rust_str_lit(spec)));
    out.push(PreTok::synth(PreTokKind::RParen, ")"));
    out.push(PreTok::punct(";"));
}

fn expand_print_macro(args: &[PreTok], newline: bool) -> Result<Vec<PreTok>, String> {
    let mut out = Vec::new();
    if args.is_empty() {
        out.push(PreTok::synth(PreTokKind::LBrace, "{"));
        if newline {
            emit_write_nl_stmt(&mut out);
        }
        out.push(PreTok::synth(PreTokKind::RBrace, "}"));
        return Ok(out);
    }

    let parts = split_top_level_commas(args);
    if parts.is_empty() || parts[0].len() != 1 || parts[0][0].kind != PreTokKind::String {
        return Err("format macro first argument must be a string literal".to_string());
    }
    let fmt_raw = &parts[0][0].text;
    let (pos_args, named_args) = split_fmt_pos_and_named(&parts[1..]);
    let (pieces, needed_args) = parse_format_string(fmt_raw)?;

    if pos_args.len() < needed_args {
        return Err(format!("format string {} requires {} argument(s), got {}", fmt_raw, needed_args, pos_args.len()));
    }

    let str_piece_count = pieces
        .iter()
        .filter(|p| match p {
            FmtPiece::Literal(_) => true,
            FmtPiece::Positional(idx, spec) => {
                spec.is_empty() && pos_args[*idx].len() == 1 && pos_args[*idx][0].kind == PreTokKind::String
            }
            FmtPiece::Named(ident, spec) => {
                spec.is_empty()
                    && named_args.get(ident).is_some_and(|a| a.len() == 1 && a[0].kind == PreTokKind::String)
            }
        })
        .count();
    let wrap_each_str = str_piece_count > 1;

    out.push(PreTok::synth(PreTokKind::LBrace, "{"));
    for piece in &pieces {
        match piece {
            FmtPiece::Literal(seg) => {
                emit_write_str_stmts(seg, wrap_each_str, &mut out);
            }
            FmtPiece::Positional(idx, spec) => {
                let arg = pos_args[*idx];
                if !spec.is_empty() {
                    emit_write_spec_stmt(arg, spec, &mut out);
                } else if arg.len() == 1 && arg[0].kind == PreTokKind::String {
                    let s = &arg[0].text;
                    emit_write_str_stmts(&s[1..s.len() - 1], wrap_each_str, &mut out);
                } else {
                    emit_write_i64_stmt(arg, &mut out);
                }
            }
            FmtPiece::Named(ident, spec) => {
                let fallback = [PreTok::ident(ident)];
                let arg = named_args.get(ident).copied().unwrap_or(&fallback);
                if !spec.is_empty() {
                    emit_write_spec_stmt(arg, spec, &mut out);
                } else if arg.len() == 1 && arg[0].kind == PreTokKind::String {
                    let s = &arg[0].text;
                    emit_write_str_stmts(&s[1..s.len() - 1], wrap_each_str, &mut out);
                } else {
                    emit_write_i64_stmt(arg, &mut out);
                }
            }
        }
    }
    if newline {
        emit_write_nl_stmt(&mut out);
    }
    out.push(PreTok::synth(PreTokKind::RBrace, "}"));
    Ok(out)
}

fn expand_format_macro(args: &[PreTok]) -> Result<Vec<PreTok>, String> {
    let parts = split_top_level_commas(args);
    if parts.is_empty() || parts[0].len() != 1 || parts[0][0].kind != PreTokKind::String {
        return Err("`format!` first argument must be a string literal".to_string());
    }
    let fmt_raw = &parts[0][0].text;
    let (pos_args, named_args) = split_fmt_pos_and_named(&parts[1..]);
    let (pieces, needed_args) = parse_format_string(fmt_raw)?;
    if pos_args.len() < needed_args {
        return Err(format!("format string {} requires {} argument(s), got {}", fmt_raw, needed_args, pos_args.len()));
    }
    let mut out = Vec::new();
    out.push(PreTok::synth(PreTokKind::LBrace, "{"));
    out.push(PreTok::ident("let"));
    out.push(PreTok::ident("mut"));
    out.push(PreTok::ident("__eris_fmt_buf"));
    out.push(PreTok::punct("="));
    out.push(PreTok::ident("String"));
    out.push(PreTok::punct("::"));
    out.push(PreTok::ident("new"));
    out.push(PreTok::synth(PreTokKind::LParen, "("));
    out.push(PreTok::synth(PreTokKind::RParen, ")"));
    out.push(PreTok::punct(";"));

    let emit_push_lit = |seg: &str, out: &mut Vec<PreTok>| {
        out.push(PreTok::ident("__eris_fmt_buf"));
        out.push(PreTok::punct("."));
        out.push(PreTok::ident("push_str"));
        out.push(PreTok::synth(PreTokKind::LParen, "("));
        out.push(PreTok::synth(PreTokKind::String, format!("\"{}\"", seg)));
        out.push(PreTok::synth(PreTokKind::RParen, ")"));
        out.push(PreTok::punct(";"));
    };
    let emit_push_expr = |expr: &[PreTok], spec: &str, out: &mut Vec<PreTok>| {
        if !spec.is_empty() {
            out.push(PreTok::ident("__eris_fmt_spec"));
            out.push(PreTok::synth(PreTokKind::LParen, "("));
            out.push(PreTok::punct("&"));
            out.push(PreTok::ident("mut"));
            out.push(PreTok::ident("__eris_fmt_buf"));
            out.push(PreTok::punct(","));
            out.extend(expr.iter().cloned());
            out.push(PreTok::punct(","));
            out.push(PreTok::synth(PreTokKind::String, escape_rust_str_lit(spec)));
            out.push(PreTok::synth(PreTokKind::RParen, ")"));
            out.push(PreTok::punct(";"));
        } else {
            out.push(PreTok::ident("__eris_fmt_push"));
            out.push(PreTok::synth(PreTokKind::LParen, "("));
            out.push(PreTok::punct("&"));
            out.push(PreTok::ident("mut"));
            out.push(PreTok::ident("__eris_fmt_buf"));
            out.push(PreTok::punct(","));
            out.extend(expr.iter().cloned());
            out.push(PreTok::synth(PreTokKind::RParen, ")"));
            out.push(PreTok::punct(";"));
        }
    };

    for piece in &pieces {
        match piece {
            FmtPiece::Literal(seg) => emit_push_lit(seg, &mut out),
            FmtPiece::Positional(idx, spec) => {
                let arg = pos_args[*idx];
                if spec.is_empty() && arg.len() == 1 && arg[0].kind == PreTokKind::String {
                    let s = &arg[0].text;
                    emit_push_lit(&s[1..s.len() - 1], &mut out);
                } else {
                    emit_push_expr(arg, spec, &mut out);
                }
            }
            FmtPiece::Named(ident, spec) => {
                let fallback = [PreTok::ident(ident)];
                let arg = named_args.get(ident).copied().unwrap_or(&fallback);
                if spec.is_empty() && arg.len() == 1 && arg[0].kind == PreTokKind::String {
                    let s = &arg[0].text;
                    emit_push_lit(&s[1..s.len() - 1], &mut out);
                } else {
                    emit_push_expr(arg, spec, &mut out);
                }
            }
        }
    }
    out.push(PreTok::ident("__eris_fmt_buf"));
    out.push(PreTok::synth(PreTokKind::RBrace, "}"));
    Ok(out)
}

pub(crate) fn expand_builtin_macro(name: &str, args: &[PreTok]) -> Result<Vec<PreTok>, String> {
    match name {
        "println" | "eprintln" => expand_print_macro(args, true),
        "print" | "eprint" => expand_print_macro(args, false),
        "format" => expand_format_macro(args),
        "assert" => {
            let parts = split_top_level_commas(args);
            if parts.is_empty() {
                return Err("`assert!` requires a condition expression".to_string());
            }
            let mut out = Vec::new();
            out.push(PreTok::ident("if"));
            out.push(PreTok::punct("!"));
            out.push(PreTok::synth(PreTokKind::LParen, "("));
            out.extend(parts[0].iter().cloned());
            out.push(PreTok::synth(PreTokKind::RParen, ")"));
            out.push(PreTok::synth(PreTokKind::LBrace, "{"));
            if parts.len() > 1 {
                let mut msg_toks = Vec::new();
                for (idx, p) in parts[1..].iter().enumerate() {
                    if idx > 0 {
                        msg_toks.push(PreTok::punct(","));
                    }
                    msg_toks.extend(p.iter().cloned());
                }
                out.extend(expand_print_macro(&msg_toks, true)?);
            }
            out.push(PreTok::ident("__eris_trap"));
            out.push(PreTok::synth(PreTokKind::LParen, "("));
            out.push(PreTok::synth(PreTokKind::Int, "2"));
            out.push(PreTok::synth(PreTokKind::RParen, ")"));
            out.push(PreTok::punct(";"));
            out.push(PreTok::synth(PreTokKind::RBrace, "}"));
            Ok(out)
        }
        "assert_eq" | "assert_ne" => {
            let parts = split_top_level_commas(args);
            if parts.len() < 2 {
                return Err(format!("`{}!` requires at least 2 arguments", name));
            }
            let cmp_op = if name == "assert_eq" { "!=" } else { "==" };
            let mut out = Vec::new();
            out.push(PreTok::ident("if"));
            out.push(PreTok::synth(PreTokKind::LParen, "("));
            out.extend(parts[0].iter().cloned());
            out.push(PreTok::synth(PreTokKind::RParen, ")"));
            out.push(PreTok::punct(cmp_op));
            out.push(PreTok::synth(PreTokKind::LParen, "("));
            out.extend(parts[1].iter().cloned());
            out.push(PreTok::synth(PreTokKind::RParen, ")"));
            out.push(PreTok::synth(PreTokKind::LBrace, "{"));
            if parts.len() > 2 {
                let mut msg_toks = Vec::new();
                for (idx, p) in parts[2..].iter().enumerate() {
                    if idx > 0 {
                        msg_toks.push(PreTok::punct(","));
                    }
                    msg_toks.extend(p.iter().cloned());
                }
                out.extend(expand_print_macro(&msg_toks, true)?);
            }
            out.push(PreTok::ident("__eris_trap"));
            out.push(PreTok::synth(PreTokKind::LParen, "("));
            out.push(PreTok::synth(PreTokKind::Int, "2"));
            out.push(PreTok::synth(PreTokKind::RParen, ")"));
            out.push(PreTok::punct(";"));
            out.push(PreTok::synth(PreTokKind::RBrace, "}"));
            Ok(out)
        }
        "dbg" => {
            if args.is_empty() {
                return Err("`dbg!` requires an expression argument".to_string());
            }
            // Strip optional trailing comma
            let trimmed = if args.last().is_some_and(|t| t.is_punct(",")) { &args[..args.len() - 1] } else { args };
            let mut out = Vec::new();
            out.push(PreTok::synth(PreTokKind::LBrace, "{"));
            out.push(PreTok::ident("let"));
            out.push(PreTok::ident("__dbg"));
            out.push(PreTok::punct("="));
            out.push(PreTok::synth(PreTokKind::LParen, "("));
            out.extend(trimmed.iter().cloned());
            out.push(PreTok::synth(PreTokKind::RParen, ")"));
            out.push(PreTok::punct(";"));
            out.push(PreTok::ident("__eris_print_i64"));
            out.push(PreTok::synth(PreTokKind::LParen, "("));
            out.push(PreTok::ident("__dbg"));
            out.push(PreTok::synth(PreTokKind::RParen, ")"));
            out.push(PreTok::punct(";"));
            out.push(PreTok::ident("__dbg"));
            out.push(PreTok::synth(PreTokKind::RBrace, "}"));
            Ok(out)
        }
        "todo" | "unreachable" | "panic" => Ok(vec![
            PreTok::ident("__eris_trap"),
            PreTok::synth(PreTokKind::LParen, "("),
            PreTok::synth(PreTokKind::Int, "2"),
            PreTok::synth(PreTokKind::RParen, ")"),
        ]),
        "vec" => {
            if args.is_empty() {
                return lex_pre_tokens("Vec::<i64>::new()");
            }
            if let Some(semi) = find_top_level_semi(args) {
                let val_expr = &args[..semi];
                let count_expr = &args[semi + 1..];
                if val_expr.is_empty() || count_expr.is_empty() {
                    return Err("invalid `vec![val; n]` syntax".to_string());
                }
                let elem_ty = infer_vec_macro_elem_ty(val_expr);
                let mut out = lex_pre_tokens(&format!("{{ let mut __v = Vec::<{}>::new(); let __val = (", elem_ty))?;
                out.extend(val_expr.iter().cloned());
                out.extend(lex_pre_tokens("); let __n = (")?);
                out.extend(count_expr.iter().cloned());
                out.extend(lex_pre_tokens("); let mut __i = 0; while __i < __n { __v.push(__val); __i += 1; } __v }")?);
                return Ok(out);
            }
            let elems = split_top_level_commas(args);
            let elem_ty = elems.first().map(|e| infer_vec_macro_elem_ty(e)).unwrap_or_else(|| "i64".to_string());
            let mut out = lex_pre_tokens(&format!("{{ let mut __v = Vec::<{}>::new();", elem_ty))?;
            for elem in elems {
                out.push(PreTok::ident("__v"));
                out.push(PreTok::punct("."));
                out.push(PreTok::ident("push"));
                out.push(PreTok::synth(PreTokKind::LParen, "("));
                out.extend(elem);
                out.push(PreTok::synth(PreTokKind::RParen, ")"));
                out.push(PreTok::punct(";"));
            }
            out.push(PreTok::ident("__v"));
            out.push(PreTok::synth(PreTokKind::RBrace, "}"));
            Ok(out)
        }
        "matches" => {
            let parts = split_top_level_commas(args);
            if parts.len() != 2 {
                return Err("`matches!` requires 2 arguments: `matches!(expr, pat)`".to_string());
            }
            let mut out = Vec::new();
            out.push(PreTok::ident("match"));
            out.push(PreTok::synth(PreTokKind::LParen, "("));
            out.extend(parts[0].iter().cloned());
            out.push(PreTok::synth(PreTokKind::RParen, ")"));
            out.push(PreTok::synth(PreTokKind::LBrace, "{"));
            out.extend(parts[1].iter().cloned());
            out.extend(lex_pre_tokens("=> true, _ => false }")?);
            Ok(out)
        }
        _ => Err(format!("unknown builtin macro `{}!`", name)),
    }
}

/// Infer element type for `vec![e0, ...]` / `vec![val; n]` from the first element expression.
/// Falls back to `i64` (and `desugar_let_turbofish` overrides with explicit `let v: Vec<T>`).
fn infer_vec_macro_elem_ty(elem: &[PreTok]) -> String {
    if elem.is_empty() {
        return "i64".to_string();
    }
    if elem.len() == 1 {
        let t = &elem[0];
        if t.kind == PreTokKind::String {
            return "&str".to_string();
        }
        if t.kind == PreTokKind::Char {
            return "char".to_string();
        }
        if t.kind == PreTokKind::Ident && (t.text == "true" || t.text == "false") {
            return "bool".to_string();
        }
        if t.kind == PreTokKind::Int {
            for suf in ["u8", "u32", "u64", "usize", "i32", "i64", "isize", "f64", "f32"] {
                if t.text.ends_with(suf) {
                    return if suf == "f32" { "f64".to_string() } else { suf.to_string() };
                }
            }
            if t.text.contains('.') || t.text.contains('e') || t.text.contains('E') {
                return "f64".to_string();
            }
        }
    }
    // Negative float / suffixed int: `-1.5`, `-3i32`
    if elem.len() == 2 && elem[0].is_punct("-") {
        return infer_vec_macro_elem_ty(&elem[1..]);
    }
    // Struct literal `Point { ... }` or `String::from(...)`
    if elem.len() >= 2 && elem[0].kind == PreTokKind::Ident {
        if elem[1].kind == PreTokKind::LBrace && elem[0].text.chars().next().is_some_and(|c| c.is_ascii_uppercase()) {
            return elem[0].text.clone();
        }
        if elem[0].text == "String" && elem[1].is_punct("::") {
            return "String".to_string();
        }
        if elem[0].text.chars().next().is_some_and(|c| c.is_ascii_uppercase())
            && !matches!(elem[0].text.as_str(), "Option" | "Result" | "Vec" | "Some" | "Ok" | "Err")
            && (elem[1].is_punct("::") || elem[1].kind == PreTokKind::LParen)
        {
            return elem[0].text.clone();
        }
        if elem[0].text == "Some"
            && elem[1].kind == PreTokKind::LParen
            && elem.last().is_some_and(|t| t.kind == PreTokKind::RParen)
        {
            let inner = infer_vec_macro_elem_ty(&elem[2..elem.len() - 1]);
            return format!("Option<{}>", inner);
        }
    }
    // Tuple literal `(a, b, ...)`
    if elem.len() >= 4
        && elem[0].kind == PreTokKind::LParen
        && elem.last().is_some_and(|t| t.kind == PreTokKind::RParen)
    {
        let parts = split_top_level_commas(&elem[1..elem.len() - 1]);
        if parts.len() >= 2 && parts.len() <= 4 {
            let tys: Vec<String> = parts.iter().map(|p| infer_vec_macro_elem_ty(p)).collect();
            return format!("({})", tys.join(", "));
        }
    }
    // Trailing `as T` cast
    if elem.len() >= 3 && elem[elem.len() - 2].is_ident("as") && elem[elem.len() - 1].kind == PreTokKind::Ident {
        let t = elem[elem.len() - 1].text.as_str();
        if matches!(t, "u8" | "u32" | "u64" | "usize" | "i32" | "i64" | "isize" | "f64" | "bool" | "char") {
            return t.to_string();
        }
    }
    "i64".to_string()
}
