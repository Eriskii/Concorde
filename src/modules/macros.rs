//! Declarative `macro_rules!` parser, matcher, and fixpoint expander.

use std::collections::HashMap;

use super::builtin_macros::{expand_builtin_macro, is_builtin_macro};
use super::flatten::is_rust_keyword_or_prim;
use super::pretok::{Delim, PreTok, PreTokKind, lex_pre_tokens, render_tokens, skip_balanced_group, strip_attributes};

const MAX_MACRO_EXPANSION_ROUNDS: usize = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FragSpec {
    Ident,
    Expr,
    Ty,
    Literal,
    Pat,
    Stmt,
    Block,
    Tt,
    Path,
    Item,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RepKind {
    ZeroOrMore,
    OneOrMore,
    ZeroOrOne,
}

#[derive(Clone, Debug)]
enum PatElem {
    Token(PreTok),
    Group(Delim, Vec<PatElem>),
    Capture { name: String, frag: FragSpec },
    Repeat { elems: Vec<PatElem>, sep: Option<PreTok>, kind: RepKind },
}

#[derive(Clone, Debug)]
enum TmplElem {
    Token(PreTok),
    Group(Delim, Vec<TmplElem>),
    Var(String),
    Repeat { elems: Vec<TmplElem>, sep: Option<PreTok>, kind: RepKind },
}

#[derive(Clone, Debug)]
struct MacroArm {
    pattern: Vec<PatElem>,
    template: Vec<TmplElem>,
}

#[derive(Clone, Debug)]
struct MacroDef {
    name: String,
    arms: Vec<MacroArm>,
}

#[derive(Clone, Debug)]
enum MacroBinding {
    Tokens { tokens: Vec<PreTok>, is_expr: bool },
    Seq(Vec<MacroBinding>),
}

/// Expand all `macro_rules!` and built-in standard macros in `src`.
pub fn expand_macros(src: &str) -> Result<String, String> {
    let toks = lex_pre_tokens(src)?;
    let toks = strip_attributes(&toks);
    let expanded = expand_macro_tokens(toks)?;
    Ok(render_tokens(&expanded))
}

pub(crate) fn expand_macro_tokens(mut tokens: Vec<PreTok>) -> Result<Vec<PreTok>, String> {
    let mut macros: HashMap<String, MacroDef> = HashMap::new();

    for round in 0..MAX_MACRO_EXPANSION_ROUNDS {
        let (next_toks, changed) = expand_macro_pass(&tokens, &mut macros)?;
        tokens = next_toks;
        if !changed {
            return Ok(tokens);
        }
        if round + 1 == MAX_MACRO_EXPANSION_ROUNDS {
            return Err(format!("macro expansion recursion limit exceeded ({} rounds)", MAX_MACRO_EXPANSION_ROUNDS));
        }
    }
    Ok(tokens)
}

fn expand_macro_pass(tokens: &[PreTok], macros: &mut HashMap<String, MacroDef>) -> Result<(Vec<PreTok>, bool), String> {
    let n = tokens.len();
    let mut out = Vec::with_capacity(n);
    let mut changed = false;
    let mut i = 0usize;

    while i < n {
        // 1. Parse and strip `macro_rules! name { ... }`
        if tokens[i].is_ident("macro_rules")
            && i + 3 < n
            && tokens[i + 1].is_punct("!")
            && tokens[i + 2].kind == PreTokKind::Ident
            && Delim::from_open(tokens[i + 3].kind).is_some()
        {
            let name = tokens[i + 2].text.clone();
            let group_end = skip_balanced_group(tokens, i + 3);
            let inner = &tokens[i + 4..group_end.saturating_sub(1)];
            let def = parse_macro_rules_def(&name, inner)?;
            macros.insert(name, def);
            i = group_end;
            if i < n && tokens[i].is_punct(";") {
                i += 1;
            }
            changed = true;
            continue;
        }

        // 2. Macro invocation: `name ! ( ... )` / `name ! [ ... ]` / `name ! { ... }`
        // Guard: Rust keywords (`if !(cond)`, `while !(cond)`, `return !(x)`) are NEVER macro names!
        if tokens[i].kind == PreTokKind::Ident
            && !is_rust_keyword_or_prim(&tokens[i].text)
            && i + 2 < n
            && tokens[i + 1].is_punct("!")
            && Delim::from_open(tokens[i + 2].kind).is_some()
        {
            let name = tokens[i].text.as_str();
            let group_end = skip_balanced_group(tokens, i + 2);
            let args = &tokens[i + 3..group_end.saturating_sub(1)];

            if let Some(def) = macros.get(name) {
                let expanded = invoke_user_macro(def, args)?;
                out.extend(expanded);
                i = group_end;
                changed = true;
                continue;
            }

            if is_builtin_macro(name) {
                let expanded = expand_builtin_macro(name, args)?;
                out.extend(expanded);
                i = group_end;
                changed = true;
                continue;
            }

            return Err(format!("unknown macro `{}!`", name));
        }

        out.push(tokens[i].clone());
        i += 1;
    }

    Ok((out, changed))
}

fn parse_macro_rules_def(name: &str, body: &[PreTok]) -> Result<MacroDef, String> {
    let mut arms = Vec::new();
    let mut i = 0usize;
    let n = body.len();

    while i < n {
        if Delim::from_open(body[i].kind).is_none() {
            return Err(format!("macro_rules! `{}`: expected pattern group, got `{}`", name, body[i].text));
        }
        let pat_end = skip_balanced_group(body, i);
        let pat_inner = &body[i + 1..pat_end.saturating_sub(1)];
        let pattern = parse_pat_elems(pat_inner)?;
        i = pat_end;

        if i >= n || !body[i].is_punct("=>") {
            return Err(format!("macro_rules! `{}`: expected `=>` after pattern", name));
        }
        i += 1;

        if i >= n || Delim::from_open(body[i].kind).is_none() {
            return Err(format!("macro_rules! `{}`: expected template group after `=>`", name));
        }
        let tmpl_end = skip_balanced_group(body, i);
        let tmpl_inner = &body[i + 1..tmpl_end.saturating_sub(1)];
        let template = parse_tmpl_elems(tmpl_inner)?;
        i = tmpl_end;

        arms.push(MacroArm { pattern, template });

        if i < n && body[i].is_punct(";") {
            i += 1;
        }
    }

    if arms.is_empty() {
        return Err(format!("macro_rules! `{}` has no arms", name));
    }

    Ok(MacroDef { name: name.to_string(), arms })
}

fn parse_pat_elems(toks: &[PreTok]) -> Result<Vec<PatElem>, String> {
    let mut out = Vec::new();
    let mut i = 0usize;
    let n = toks.len();

    while i < n {
        if toks[i].is_punct("$") {
            if i + 1 >= n {
                return Err("unexpected trailing `$` in macro pattern".to_string());
            }
            // Repetition: `$( ... ) [sep] (* | + | ?)`
            if toks[i + 1].kind == PreTokKind::LParen {
                let grp_end = skip_balanced_group(toks, i + 1);
                let inner = parse_pat_elems(&toks[i + 2..grp_end.saturating_sub(1)])?;
                let mut q = grp_end;
                if q >= n {
                    return Err("expected repetition operator `*`, `+`, or `?` after `$(...)`".to_string());
                }
                let (sep, kind) = if let Some(rk) = parse_rep_op(&toks[q]) {
                    q += 1;
                    (None, rk)
                } else {
                    let s = toks[q].clone();
                    q += 1;
                    if q >= n {
                        return Err(format!("expected `*`, `+`, or `?` after separator `{}`", s.text));
                    }
                    let rk = parse_rep_op(&toks[q])
                        .ok_or_else(|| format!("expected `*`, `+`, or `?` in repetition, got `{}`", toks[q].text))?;
                    q += 1;
                    (Some(s), rk)
                };
                out.push(PatElem::Repeat { elems: inner, sep, kind });
                i = q;
                continue;
            }
            // Capture: `$name:frag`
            if toks[i + 1].kind == PreTokKind::Ident
                && i + 3 < n
                && toks[i + 2].is_punct(":")
                && toks[i + 3].kind == PreTokKind::Ident
            {
                let name = toks[i + 1].text.clone();
                let frag = match toks[i + 3].text.as_str() {
                    "ident" => FragSpec::Ident,
                    "expr" => FragSpec::Expr,
                    "ty" => FragSpec::Ty,
                    "literal" => FragSpec::Literal,
                    "pat" => FragSpec::Pat,
                    "stmt" => FragSpec::Stmt,
                    "block" => FragSpec::Block,
                    "tt" => FragSpec::Tt,
                    "path" => FragSpec::Path,
                    "item" => FragSpec::Item,
                    other => return Err(format!("unsupported macro fragment specifier `:{}`", other)),
                };
                out.push(PatElem::Capture { name, frag });
                i += 4;
                continue;
            }
            return Err(format!("invalid macro metavariable near `${}`", toks[i + 1].text));
        }

        if let Some(delim) = Delim::from_open(toks[i].kind) {
            let grp_end = skip_balanced_group(toks, i);
            let inner = parse_pat_elems(&toks[i + 1..grp_end.saturating_sub(1)])?;
            out.push(PatElem::Group(delim, inner));
            i = grp_end;
            continue;
        }

        out.push(PatElem::Token(toks[i].clone()));
        i += 1;
    }

    Ok(out)
}

fn parse_tmpl_elems(toks: &[PreTok]) -> Result<Vec<TmplElem>, String> {
    let mut out = Vec::new();
    let mut i = 0usize;
    let n = toks.len();

    while i < n {
        if toks[i].is_punct("$") {
            if i + 1 >= n {
                return Err("unexpected trailing `$` in macro template".to_string());
            }
            if toks[i + 1].kind == PreTokKind::LParen {
                let grp_end = skip_balanced_group(toks, i + 1);
                let inner = parse_tmpl_elems(&toks[i + 2..grp_end.saturating_sub(1)])?;
                let mut q = grp_end;
                if q >= n {
                    return Err("expected `*`, `+`, or `?` after `$(...)` in macro template".to_string());
                }
                let (sep, kind) = if let Some(rk) = parse_rep_op(&toks[q]) {
                    q += 1;
                    (None, rk)
                } else {
                    let s = toks[q].clone();
                    q += 1;
                    if q >= n {
                        return Err(format!("expected `*`, `+`, or `?` after separator `{}`", s.text));
                    }
                    let rk = parse_rep_op(&toks[q])
                        .ok_or_else(|| format!("expected `*`, `+`, or `?` in template, got `{}`", toks[q].text))?;
                    q += 1;
                    (Some(s), rk)
                };
                out.push(TmplElem::Repeat { elems: inner, sep, kind });
                i = q;
                continue;
            }
            if toks[i + 1].kind == PreTokKind::Ident {
                out.push(TmplElem::Var(toks[i + 1].text.clone()));
                i += 2;
                continue;
            }
        }

        if let Some(delim) = Delim::from_open(toks[i].kind) {
            let grp_end = skip_balanced_group(toks, i);
            let inner = parse_tmpl_elems(&toks[i + 1..grp_end.saturating_sub(1)])?;
            out.push(TmplElem::Group(delim, inner));
            i = grp_end;
            continue;
        }

        out.push(TmplElem::Token(toks[i].clone()));
        i += 1;
    }

    Ok(out)
}

fn parse_rep_op(tok: &PreTok) -> Option<RepKind> {
    if tok.is_punct("*") {
        Some(RepKind::ZeroOrMore)
    } else if tok.is_punct("+") {
        Some(RepKind::OneOrMore)
    } else if tok.is_punct("?") {
        Some(RepKind::ZeroOrOne)
    } else {
        None
    }
}

fn collect_pat_vars(elems: &[PatElem], out: &mut Vec<String>) {
    for e in elems {
        match e {
            PatElem::Capture { name, .. } => {
                if !out.contains(name) {
                    out.push(name.clone());
                }
            }
            PatElem::Group(_, inner) | PatElem::Repeat { elems: inner, .. } => collect_pat_vars(inner, out),
            PatElem::Token(_) => {}
        }
    }
}

fn collect_tmpl_vars(elems: &[TmplElem], out: &mut Vec<String>) {
    for e in elems {
        match e {
            TmplElem::Var(name) => {
                if !out.contains(name) {
                    out.push(name.clone());
                }
            }
            TmplElem::Group(_, inner) | TmplElem::Repeat { elems: inner, .. } => collect_tmpl_vars(inner, out),
            TmplElem::Token(_) => {}
        }
    }
}

fn invoke_user_macro(def: &MacroDef, args: &[PreTok]) -> Result<Vec<PreTok>, String> {
    for arm in &def.arms {
        let mut bindings = HashMap::new();
        let mut pos = 0usize;
        if match_pat_seq(&arm.pattern, args, &mut pos, &mut bindings, None) && pos == args.len() {
            let mut out = Vec::new();
            expand_tmpl_seq(&arm.template, &bindings, &mut out)?;
            return Ok(out);
        }
    }
    Err(format!("no arm of macro `{}!` matched arguments `{}`", def.name, render_tokens(args).trim()))
}

fn next_literal_follow<'a>(elems: &'a [PatElem], idx: usize, outer_follow: Option<&'a PreTok>) -> Option<&'a PreTok> {
    if idx + 1 < elems.len() {
        match &elems[idx + 1] {
            PatElem::Token(t) => Some(t),
            PatElem::Repeat { elems: inner, .. } => inner.first().and_then(|e| match e {
                PatElem::Token(t) => Some(t),
                _ => None,
            }),
            _ => None,
        }
    } else {
        outer_follow
    }
}

fn match_pat_seq(
    elems: &[PatElem],
    input: &[PreTok],
    pos: &mut usize,
    bindings: &mut HashMap<String, MacroBinding>,
    outer_follow: Option<&PreTok>,
) -> bool {
    for (idx, elem) in elems.iter().enumerate() {
        let follow = next_literal_follow(elems, idx, outer_follow);
        match elem {
            PatElem::Token(expected) => {
                if *pos >= input.len() || input[*pos].kind != expected.kind || input[*pos].text != expected.text {
                    return false;
                }
                *pos += 1;
            }
            PatElem::Group(delim, inner) => {
                if *pos >= input.len() || Delim::from_open(input[*pos].kind) != Some(*delim) {
                    return false;
                }
                let grp_end = skip_balanced_group(input, *pos);
                let slice = &input[*pos + 1..grp_end.saturating_sub(1)];
                let mut inner_pos = 0usize;
                if !match_pat_seq(inner, slice, &mut inner_pos, bindings, None) || inner_pos != slice.len() {
                    return false;
                }
                *pos = grp_end;
            }
            PatElem::Capture { name, frag } => {
                let start = *pos;
                if !match_fragment(*frag, input, pos, follow) {
                    return false;
                }
                let captured = input[start..*pos].to_vec();
                bindings
                    .insert(name.clone(), MacroBinding::Tokens { tokens: captured, is_expr: *frag == FragSpec::Expr });
            }
            PatElem::Repeat { elems: rep_elems, sep, kind } => {
                let mut rep_vars = Vec::new();
                collect_pat_vars(rep_elems, &mut rep_vars);
                let mut iter_maps: Vec<HashMap<String, MacroBinding>> = Vec::new();

                let inner_follow = sep.as_ref().or(follow);
                let max_iters = if *kind == RepKind::ZeroOrOne { 1 } else { usize::MAX };

                loop {
                    if iter_maps.len() >= max_iters {
                        break;
                    }
                    let iter_checkpoint = *pos;
                    if !iter_maps.is_empty() {
                        if let Some(sep_tok) = sep {
                            if *pos >= input.len()
                                || input[*pos].kind != sep_tok.kind
                                || input[*pos].text != sep_tok.text
                            {
                                break;
                            }
                            *pos += 1;
                        }
                    }
                    let mut sub_bind = HashMap::new();
                    if match_pat_seq(rep_elems, input, pos, &mut sub_bind, inner_follow) && *pos > iter_checkpoint {
                        iter_maps.push(sub_bind);
                    } else {
                        // Backtrack past separator if the next repetition didn't match (allows trailing `$(,)?`).
                        *pos = iter_checkpoint;
                        break;
                    }
                }

                if *kind == RepKind::OneOrMore && iter_maps.is_empty() {
                    return false;
                }

                for var in rep_vars {
                    let seq: Vec<MacroBinding> = iter_maps
                        .iter()
                        .map(|m| {
                            m.get(&var).cloned().unwrap_or(MacroBinding::Tokens { tokens: Vec::new(), is_expr: false })
                        })
                        .collect();
                    bindings.insert(var, MacroBinding::Seq(seq));
                }
            }
        }
    }
    true
}

fn match_fragment(frag: FragSpec, input: &[PreTok], pos: &mut usize, follow: Option<&PreTok>) -> bool {
    let n = input.len();
    if *pos >= n {
        return false;
    }
    match frag {
        FragSpec::Ident => {
            if input[*pos].kind == PreTokKind::Ident {
                *pos += 1;
                true
            } else {
                false
            }
        }
        FragSpec::Literal => {
            if matches!(input[*pos].kind, PreTokKind::Int | PreTokKind::String | PreTokKind::Char)
                || input[*pos].is_ident("true")
                || input[*pos].is_ident("false")
            {
                *pos += 1;
                true
            } else if input[*pos].is_punct("-") && *pos + 1 < n && input[*pos + 1].kind == PreTokKind::Int {
                *pos += 2;
                true
            } else {
                false
            }
        }
        FragSpec::Block => {
            if input[*pos].kind == PreTokKind::LBrace {
                *pos = skip_balanced_group(input, *pos);
                true
            } else {
                false
            }
        }
        FragSpec::Tt => {
            if Delim::from_open(input[*pos].kind).is_some() {
                *pos = skip_balanced_group(input, *pos);
            } else {
                *pos += 1;
            }
            true
        }
        FragSpec::Path => {
            let start = *pos;
            if *pos < n && input[*pos].is_punct("::") {
                *pos += 1;
            }
            if *pos >= n || input[*pos].kind != PreTokKind::Ident {
                *pos = start;
                return false;
            }
            *pos += 1;
            while *pos + 1 < n && input[*pos].is_punct("::") && input[*pos + 1].kind == PreTokKind::Ident {
                *pos += 2;
            }
            true
        }
        FragSpec::Ty => {
            let start = *pos;
            // Optional `& ['a] [mut]`
            while *pos < n && input[*pos].is_punct("&") {
                *pos += 1;
                if *pos < n && input[*pos].kind == PreTokKind::Lifetime {
                    *pos += 1;
                }
                if *pos < n && input[*pos].is_ident("mut") {
                    *pos += 1;
                }
            }
            if *pos >= n {
                *pos = start;
                return false;
            }
            if matches!(input[*pos].kind, PreTokKind::LParen | PreTokKind::LBracket) {
                *pos = skip_balanced_group(input, *pos);
                return true;
            }
            if input[*pos].is_punct("::") {
                *pos += 1;
            }
            if *pos >= n || input[*pos].kind != PreTokKind::Ident {
                *pos = start;
                return false;
            }
            *pos += 1;
            while *pos + 1 < n && input[*pos].is_punct("::") && input[*pos + 1].kind == PreTokKind::Ident {
                *pos += 2;
            }
            // Optional generic arguments `<...>`
            if *pos < n && input[*pos].is_punct("<") {
                let mut angle = 1usize;
                *pos += 1;
                while *pos < n && angle > 0 {
                    if input[*pos].is_punct("<") {
                        angle += 1;
                    } else if input[*pos].is_punct(">") {
                        angle -= 1;
                    } else if input[*pos].is_punct(">>") {
                        angle = angle.saturating_sub(2);
                    }
                    *pos += 1;
                }
            }
            *pos > start
        }
        FragSpec::Expr | FragSpec::Pat | FragSpec::Stmt => {
            let start = *pos;
            while *pos < n {
                if let Some(f) = follow {
                    if input[*pos].kind == f.kind && input[*pos].text == f.text {
                        break;
                    }
                }
                // Stop at standard macro expression/pattern delimiters at nesting depth 0.
                if input[*pos].is_punct(",") || input[*pos].is_punct(";") || input[*pos].is_punct("=>") {
                    if frag == FragSpec::Stmt && input[*pos].is_punct(";") {
                        *pos += 1;
                    }
                    break;
                }
                if matches!(input[*pos].kind, PreTokKind::RParen | PreTokKind::RBracket | PreTokKind::RBrace) {
                    break;
                }
                if Delim::from_open(input[*pos].kind).is_some() {
                    *pos = skip_balanced_group(input, *pos);
                } else {
                    *pos += 1;
                }
            }
            *pos > start
        }
        FragSpec::Item => {
            let start = *pos;
            while *pos < n {
                if input[*pos].kind == PreTokKind::LBrace {
                    *pos = skip_balanced_group(input, *pos);
                    return true;
                }
                if input[*pos].is_punct(";") {
                    *pos += 1;
                    return true;
                }
                if Delim::from_open(input[*pos].kind).is_some() {
                    *pos = skip_balanced_group(input, *pos);
                } else {
                    *pos += 1;
                }
            }
            *pos > start
        }
    }
}

fn has_top_level_binop(toks: &[PreTok]) -> bool {
    if toks.len() <= 1 {
        return false;
    }
    let mut i = 0usize;
    while i < toks.len() {
        if Delim::from_open(toks[i].kind).is_some() {
            i = skip_balanced_group(toks, i);
            continue;
        }
        if toks[i].kind == PreTokKind::Punct
            && matches!(
                toks[i].text.as_str(),
                "+" | "-"
                    | "*"
                    | "/"
                    | "%"
                    | "&&"
                    | "||"
                    | "&"
                    | "|"
                    | "^"
                    | "<<"
                    | ">>"
                    | "=="
                    | "!="
                    | "<"
                    | "<="
                    | ">"
                    | ">="
            )
            && i > 0
        {
            return true;
        }
        i += 1;
    }
    false
}

fn expand_tmpl_seq(
    elems: &[TmplElem],
    bindings: &HashMap<String, MacroBinding>,
    out: &mut Vec<PreTok>,
) -> Result<(), String> {
    for elem in elems {
        match elem {
            TmplElem::Token(t) => out.push(t.clone()),
            TmplElem::Group(delim, inner) => {
                out.push(delim.open_tok());
                expand_tmpl_seq(inner, bindings, out)?;
                out.push(delim.close_tok());
            }
            TmplElem::Var(name) => {
                let Some(b) = bindings.get(name) else {
                    return Err(format!("undefined macro metavariable `${}`", name));
                };
                match b {
                    MacroBinding::Tokens { tokens, is_expr } => {
                        if *is_expr && has_top_level_binop(tokens) {
                            out.push(PreTok::synth(PreTokKind::LParen, "("));
                            out.extend(tokens.iter().cloned());
                            out.push(PreTok::synth(PreTokKind::RParen, ")"));
                        } else {
                            out.extend(tokens.iter().cloned());
                        }
                    }
                    MacroBinding::Seq(_) => {
                        return Err(format!("macro metavariable `${}` is still repeated outside `$(...)*`", name));
                    }
                }
            }
            TmplElem::Repeat { elems: inner, sep, .. } => {
                let mut vars = Vec::new();
                collect_tmpl_vars(inner, &mut vars);

                let mut seq_len: Option<usize> = None;
                let mut repeated_names = Vec::new();
                for v in &vars {
                    if let Some(MacroBinding::Seq(items)) = bindings.get(v) {
                        if let Some(expected) = seq_len {
                            if items.len() != expected {
                                return Err(format!(
                                    "macro repetition length mismatch for `${}` ({} vs {})",
                                    v,
                                    items.len(),
                                    expected
                                ));
                            }
                        } else {
                            seq_len = Some(items.len());
                        }
                        repeated_names.push(v.clone());
                    }
                }

                let len = seq_len.unwrap_or(0);
                for idx in 0..len {
                    if idx > 0 {
                        if let Some(s) = sep {
                            out.push(s.clone());
                        }
                    }
                    let mut sub = bindings.clone();
                    for rv in &repeated_names {
                        if let Some(MacroBinding::Seq(items)) = bindings.get(rv) {
                            sub.insert(rv.clone(), items[idx].clone());
                        }
                    }
                    expand_tmpl_seq(inner, &sub, out)?;
                }
            }
        }
    }
    Ok(())
}
