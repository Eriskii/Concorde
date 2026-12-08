//! Lazy stdlib prelude injection (`Option`, `Result`, `Vec`, `String`, `HashMap`, `BTreeMap`, `VecDeque`, `BinaryHeap`, `f64` codec).

use std::collections::HashSet;

use super::flatten::scan_item_end;
use super::pretok::{PreTok, PreTokKind, lex_pre_tokens, render_tokens};

const PRELUDE_OPTION: &str = include_str!("../prelude/option.rs");
const PRELUDE_RESULT: &str = include_str!("../prelude/result.rs");
const PRELUDE_ORDERING: &str = include_str!("../prelude/ordering.rs");
const PRELUDE_VEC: &str = include_str!("../prelude/vec.rs");
const PRELUDE_BOX: &str = include_str!("../prelude/box_ty.rs");
const PRELUDE_OPTION_I64: &str = include_str!("../prelude/option_i64.rs");
const PRELUDE_VEC_I64: &str = include_str!("../prelude/vec_i64.rs");
const PRELUDE_STRING: &str = include_str!("../prelude/string.rs");
const PRELUDE_HASHMAP: &str = include_str!("../prelude/hashmap.rs");
const PRELUDE_HASHSET: &str = include_str!("../prelude/hashset.rs");
const PRELUDE_VECDEQUE: &str = include_str!("../prelude/vecdeque.rs");
const PRELUDE_BINARYHEAP: &str = include_str!("../prelude/binaryheap.rs");
const PRELUDE_BTREEMAP: &str = include_str!("../prelude/btreemap.rs");
const PRELUDE_BTREESET: &str = include_str!("../prelude/btreeset.rs");
const PRELUDE_STR_CASE: &str = include_str!("../prelude/str_case.rs");
const PRELUDE_STR_SPLIT_ONCE: &str = include_str!("../prelude/str_split_once.rs");
const PRELUDE_CHAR_EXT: &str = include_str!("../prelude/char_ext.rs");
const PRELUDE_FLOAT_BI: &str = include_str!("../prelude/float_bi.rs");
const PRELUDE_FLOAT_FMT: &str = include_str!("../prelude/float_fmt.rs");
const PRELUDE_FLOAT_PARSE: &str = include_str!("../prelude/float_parse.rs");
const PRELUDE_FLOAT_MATH: &str = include_str!("../prelude/float_math.rs");
const PRELUDE_FMT_EXT: &str = include_str!("../prelude/fmt_ext.rs");

pub fn inject_prelude(src: &str) -> String {
    let Ok(tokens) = lex_pre_tokens(src) else {
        return src.to_string();
    };
    let (rewritten_toks, did_rewrite_bare, prelude_block) = inject_prelude_tokens(&tokens);
    if prelude_block.is_empty() && !did_rewrite_bare {
        return src.to_string();
    }
    let body = if did_rewrite_bare { render_tokens(&rewritten_toks) } else { src.to_string() };
    if prelude_block.is_empty() { body } else { format!("{}\n{}", prelude_block.trim(), body) }
}

fn collect_user_defined_names(tokens: &[PreTok]) -> HashSet<String> {
    let mut defined = HashSet::new();
    let mut brace_depth = 0usize;
    let n = tokens.len();

    for i in 0..n {
        match tokens[i].kind {
            PreTokKind::LBrace => {
                brace_depth += 1;
                continue;
            }
            PreTokKind::RBrace => {
                brace_depth = brace_depth.saturating_sub(1);
                continue;
            }
            _ => {}
        }
        if brace_depth == 0
            && tokens[i].kind == PreTokKind::Ident
            && matches!(tokens[i].text.as_str(), "struct" | "enum" | "type" | "fn" | "const" | "static")
            && i + 1 < n
            && tokens[i + 1].kind == PreTokKind::Ident
        {
            defined.insert(tokens[i + 1].text.clone());
        }
    }
    defined
}

/// Parse balanced type argument tokens from `Option<T>` (including `Option<&i64>`, `Option<&str>`,
/// `Option<(i64, i64)>`) starting at `Option`.
fn parse_option_ty_arg(tokens: &[PreTok], idx: usize) -> Option<Vec<PreTok>> {
    if idx + 2 >= tokens.len() || !tokens[idx].is_ident("Option") || !tokens[idx + 1].is_punct("<") {
        return None;
    }
    let mut p = idx + 2;
    let mut angle = 1usize;
    let mut paren = 0usize;
    let mut bracket = 0usize;
    while p < tokens.len() {
        match tokens[p].kind {
            PreTokKind::LParen => paren += 1,
            PreTokKind::RParen => paren = paren.saturating_sub(1),
            PreTokKind::LBracket => bracket += 1,
            PreTokKind::RBracket => bracket = bracket.saturating_sub(1),
            _ if paren == 0 && bracket == 0 => {
                if tokens[p].is_punct("<") {
                    angle += 1;
                } else if tokens[p].is_punct(">") {
                    angle -= 1;
                    if angle == 0 {
                        return (p > idx + 2).then(|| tokens[idx + 2..p].to_vec());
                    }
                } else if tokens[p].is_punct(">>") {
                    if angle <= 2 {
                        let mut res = tokens[idx + 2..p].to_vec();
                        if angle == 2 {
                            res.push(PreTok::punct(">"));
                        }
                        return (!res.is_empty()).then_some(res);
                    }
                    angle -= 2;
                } else if tokens[p].is_punct(";") || tokens[p].kind == PreTokKind::LBrace {
                    return None;
                }
            }
            _ => {}
        }
        p += 1;
    }
    None
}

/// Detect if bare `Some(...)` / `None` / `Ok(...)` / `Err(...)` at `idx` sits in a `match` arm
/// pattern position (followed by `=>`, `if ... =>`, or `| ... =>` at the same nesting depth),
/// in which case `frontend.metal` resolves it directly against the exact scrutinee enum type!
fn is_match_arm_pattern(tokens: &[PreTok], idx: usize, has_paren: bool) -> bool {
    let n = tokens.len();
    let mut p = idx + 1;
    if has_paren && p < n && tokens[p].kind == PreTokKind::LParen {
        let mut d = 1usize;
        p += 1;
        while p < n && d > 0 {
            if tokens[p].kind == PreTokKind::LParen {
                d += 1;
            } else if tokens[p].kind == PreTokKind::RParen {
                d -= 1;
            }
            p += 1;
        }
    }
    let mut paren = 0usize;
    let mut bracket = 0usize;
    let mut limit = 0usize;
    while p < n && limit < 32 {
        match tokens[p].kind {
            PreTokKind::LParen => paren += 1,
            PreTokKind::RParen => {
                if paren == 0 {
                    return false;
                }
                paren -= 1;
            }
            PreTokKind::LBracket => bracket += 1,
            PreTokKind::RBracket => {
                if bracket == 0 {
                    return false;
                }
                bracket -= 1;
            }
            PreTokKind::LBrace | PreTokKind::RBrace => return false,
            _ if paren == 0 && bracket == 0 => {
                if tokens[p].is_punct("=>") {
                    return true;
                }
                if tokens[p].is_punct(";") || tokens[p].is_punct(",") || tokens[p].is_punct("=") {
                    return false;
                }
            }
            _ => {}
        }
        p += 1;
        limit += 1;
    }
    false
}

/// Parse two balanced type args from `Result<T, E>` starting at `Result`, returning `Some((T_toks, E_toks))`.
fn parse_result_ty_args(tokens: &[PreTok], idx: usize) -> Option<(Vec<PreTok>, Vec<PreTok>)> {
    if idx + 4 >= tokens.len() || !tokens[idx].is_ident("Result") || !tokens[idx + 1].is_punct("<") {
        return None;
    }
    let mut p = idx + 2;
    let mut angle = 1usize;
    let mut paren = 0usize;
    let mut bracket = 0usize;
    let mut comma_pos = None;
    while p < tokens.len() {
        match tokens[p].kind {
            PreTokKind::LParen => paren += 1,
            PreTokKind::RParen => paren = paren.saturating_sub(1),
            PreTokKind::LBracket => bracket += 1,
            PreTokKind::RBracket => bracket = bracket.saturating_sub(1),
            _ if paren == 0 && bracket == 0 => {
                if tokens[p].is_punct("<") {
                    angle += 1;
                } else if tokens[p].is_punct(",") && angle == 1 && comma_pos.is_none() {
                    comma_pos = Some(p);
                } else if tokens[p].is_punct(">") {
                    angle -= 1;
                    if angle == 0 {
                        let cp = comma_pos?;
                        if cp > idx + 2 && p > cp + 1 {
                            return Some((tokens[idx + 2..cp].to_vec(), tokens[cp + 1..p].to_vec()));
                        }
                        return None;
                    }
                } else if tokens[p].is_punct(">>") {
                    if angle <= 2 {
                        let cp = comma_pos?;
                        if cp > idx + 2 && p > cp + 1 {
                            let mut e_toks = tokens[cp + 1..p].to_vec();
                            if angle == 2 {
                                e_toks.push(PreTok::punct(">"));
                            }
                            return Some((tokens[idx + 2..cp].to_vec(), e_toks));
                        }
                        return None;
                    }
                    angle -= 2;
                } else if tokens[p].is_punct(";") || tokens[p].kind == PreTokKind::LBrace {
                    return None;
                }
            }
            _ => {}
        }
        p += 1;
    }
    None
}

pub(crate) fn inject_prelude_tokens(tokens: &[PreTok]) -> (Vec<PreTok>, bool, String) {
    let user_defined = collect_user_defined_names(tokens);
    let allow_bare_opt =
        !user_defined.contains("Option") && !user_defined.contains("Some") && !user_defined.contains("None");
    let allow_bare_res =
        !user_defined.contains("Result") && !user_defined.contains("Ok") && !user_defined.contains("Err");

    // Pass 1: Optionally qualify bare `Some(...)`, `None`, `Ok(...)`, `Err(...)` while skipping
    // enum/struct bodies, `.field`, `::Variant`, and `name:` positions.
    let mut out = Vec::with_capacity(tokens.len());
    let mut did_rewrite = false;
    let mut i = 0usize;
    let n = tokens.len();

    let mut cur_fn_opt_ty: Option<Vec<PreTok>> = None;
    let mut cur_fn_res_ty: Option<(Vec<PreTok>, Vec<PreTok>)> = None;
    let mut cur_let_opt_ty: Option<Vec<PreTok>> = None;
    let mut cur_let_res_ty: Option<(Vec<PreTok>, Vec<PreTok>)> = None;
    let mut fn_body_depth = 0usize;
    let mut in_fn = false;

    while i < n {
        // Never touch inside `struct ... { ... }` or `enum ... { ... }` definitions.
        if !in_fn && (tokens[i].is_ident("struct") || tokens[i].is_ident("enum")) {
            let end = scan_item_end(tokens, i);
            out.extend_from_slice(&tokens[i..end]);
            i = end;
            continue;
        }

        if tokens[i].is_ident("fn") && !in_fn {
            cur_fn_opt_ty = None;
            cur_fn_res_ty = None;
            // Scan signature up to `{` for `-> Option<T>` or `-> Result<T, E>`
            let mut p = i + 1;
            while p < n && tokens[p].kind != PreTokKind::LBrace {
                if tokens[p].is_punct("->") && p + 1 < n {
                    cur_fn_opt_ty = parse_option_ty_arg(tokens, p + 1);
                    cur_fn_res_ty = parse_result_ty_args(tokens, p + 1);
                    if cur_fn_res_ty.is_none()
                        && let Some(ref ot) = cur_fn_opt_ty
                    {
                        cur_fn_res_ty = parse_result_ty_args(ot, 0);
                    }
                    if cur_fn_opt_ty.is_none()
                        && let Some((ref ok_t, _)) = cur_fn_res_ty
                    {
                        cur_fn_opt_ty = parse_option_ty_arg(ok_t, 0);
                    }
                }
                p += 1;
            }
            out.extend_from_slice(&tokens[i..p]);
            if p < n && tokens[p].kind == PreTokKind::LBrace {
                out.push(tokens[p].clone());
                in_fn = true;
                fn_body_depth = 1;
                i = p + 1;
            } else {
                i = p;
            }
            continue;
        }

        if in_fn {
            if tokens[i].kind == PreTokKind::LBrace {
                fn_body_depth += 1;
                out.push(tokens[i].clone());
                i += 1;
                continue;
            }
            if tokens[i].kind == PreTokKind::RBrace {
                fn_body_depth = fn_body_depth.saturating_sub(1);
                if fn_body_depth == 0 {
                    in_fn = false;
                    cur_fn_opt_ty = None;
                    cur_fn_res_ty = None;
                    cur_let_opt_ty = None;
                    cur_let_res_ty = None;
                }
                out.push(tokens[i].clone());
                i += 1;
                continue;
            }
            if tokens[i].is_punct(";") {
                cur_let_opt_ty = None;
                cur_let_res_ty = None;
            }
            if tokens[i].is_ident("let") {
                cur_let_opt_ty = None;
                cur_let_res_ty = None;
                // Check `let [mut] x: Option<T> =` or `let [mut] x: Result<T, E> =`
                let mut p = i + 1;
                if p < n && tokens[p].is_ident("mut") {
                    p += 1;
                }
                if p + 2 < n && tokens[p].kind == PreTokKind::Ident && tokens[p + 1].is_punct(":") {
                    cur_let_opt_ty = parse_option_ty_arg(tokens, p + 2);
                    cur_let_res_ty = parse_result_ty_args(tokens, p + 2);
                    if cur_let_res_ty.is_none()
                        && let Some(ref ot) = cur_let_opt_ty
                    {
                        cur_let_res_ty = parse_result_ty_args(ot, 0);
                    }
                    if cur_let_opt_ty.is_none()
                        && let Some((ref ok_t, _)) = cur_let_res_ty
                    {
                        cur_let_opt_ty = parse_option_ty_arg(ok_t, 0);
                    }
                }
            }

            // Rewrite `.parse::<T>()` (and `.parse()` with typed `let` binding) -> `.__eris_parse_<T>()`
            if i > 0 && tokens[i - 1].is_punct(".") && tokens[i].is_ident("parse") {
                if i + 5 < n
                    && tokens[i + 1].is_punct("::")
                    && tokens[i + 2].is_punct("<")
                    && tokens[i + 3].kind == PreTokKind::Ident
                    && matches!(
                        tokens[i + 3].text.as_str(),
                        "i64" | "i32" | "isize" | "u64" | "u32" | "usize" | "u8" | "f64"
                    )
                    && tokens[i + 4].is_punct(">")
                    && tokens[i + 5].kind == PreTokKind::LParen
                {
                    out.push(PreTok::ident(&format!("__eris_parse_{}", tokens[i + 3].text)));
                    did_rewrite = true;
                    i += 5;
                    continue;
                }
                if i + 2 < n && tokens[i + 1].kind == PreTokKind::LParen && tokens[i + 2].kind == PreTokKind::RParen {
                    if let Some((ref t_ty, _)) = cur_let_res_ty
                        && t_ty.len() == 1
                    {
                        if matches!(
                            t_ty[0].text.as_str(),
                            "i64" | "i32" | "isize" | "u64" | "u32" | "usize" | "u8" | "f64"
                        ) {
                            out.push(PreTok::ident(&format!("__eris_parse_{}", t_ty[0].text)));
                            did_rewrite = true;
                            i += 1;
                            continue;
                        }
                    }
                }
            }

            // Check bare `Some(...)`, `None`, `Ok(...)`, `Err(...)` inside function bodies.
            if tokens[i].kind == PreTokKind::Ident {
                let prev_blocks = i > 0
                    && (tokens[i - 1].is_punct(".")
                        || tokens[i - 1].is_punct("::")
                        || tokens[i - 1].is_ident("let")
                        || tokens[i - 1].is_ident("mut")
                        || tokens[i - 1].is_ident("fn"));
                let next_colon = i + 1 < n && tokens[i + 1].is_punct(":");
                let next_lparen = i + 1 < n && tokens[i + 1].kind == PreTokKind::LParen;

                if !prev_blocks && !next_colon {
                    let name = tokens[i].text.as_str();
                    let is_eq_none = name == "None"
                        && ((i > 0 && (tokens[i - 1].is_punct("==") || tokens[i - 1].is_punct("!=")))
                            || (i + 1 < n && (tokens[i + 1].is_punct("==") || tokens[i + 1].is_punct("!="))));
                    if allow_bare_opt
                        && ((name == "Some" && next_lparen) || (name == "None" && !is_eq_none))
                        && !is_match_arm_pattern(tokens, i, name == "Some" && next_lparen)
                    {
                        let ty_toks = cur_let_opt_ty
                            .clone()
                            .or_else(|| cur_fn_opt_ty.clone())
                            .or_else(|| {
                                if name == "Some" && i + 2 < n {
                                    if tokens[i + 2].is_ident("true") || tokens[i + 2].is_ident("false") {
                                        Some(vec![PreTok::ident("bool")])
                                    } else if tokens[i + 2].kind == PreTokKind::String {
                                        Some(vec![PreTok::punct("&"), PreTok::ident("str")])
                                    } else if tokens[i + 2].kind == PreTokKind::Char {
                                        Some(vec![PreTok::ident("char")])
                                    } else if tokens[i + 2].is_ident("String")
                                        && i + 3 < n
                                        && tokens[i + 3].is_punct("::")
                                    {
                                        Some(vec![PreTok::ident("String")])
                                    } else if tokens[i + 2].kind == PreTokKind::Int {
                                        let s = tokens[i + 2].text.as_str();
                                        if s.ends_with("usize") {
                                            Some(vec![PreTok::ident("usize")])
                                        } else if s.ends_with("u64") {
                                            Some(vec![PreTok::ident("u64")])
                                        } else if s.ends_with("u32") {
                                            Some(vec![PreTok::ident("u32")])
                                        } else if s.ends_with("i32") {
                                            Some(vec![PreTok::ident("i32")])
                                        } else if s.ends_with("u8") {
                                            Some(vec![PreTok::ident("u8")])
                                        } else if s.ends_with("f64") || s.contains('.') {
                                            Some(vec![PreTok::ident("f64")])
                                        } else {
                                            None
                                        }
                                    } else if tokens[i + 2].kind == PreTokKind::Ident
                                        && i + 3 < n
                                        && tokens[i + 3].kind == PreTokKind::LBrace
                                        && tokens[i + 2].text.chars().next().is_some_and(|c| c.is_ascii_uppercase())
                                    {
                                        Some(vec![PreTok::ident(&tokens[i + 2].text)])
                                    } else if tokens[i + 2].is_punct("&") {
                                        if i + 3 < n && tokens[i + 3].is_ident("mut") {
                                            Some(vec![PreTok::punct("&"), PreTok::ident("mut"), PreTok::ident("i64")])
                                        } else {
                                            Some(vec![PreTok::punct("&"), PreTok::ident("i64")])
                                        }
                                    } else {
                                        None
                                    }
                                } else {
                                    None
                                }
                            })
                            .unwrap_or_else(|| vec![PreTok::ident("i64")]);
                        out.push(PreTok::ident("Option"));
                        out.push(PreTok::punct("::"));
                        out.push(PreTok::punct("<"));
                        out.extend(ty_toks.iter().cloned());
                        out.push(PreTok::punct(">"));
                        out.push(PreTok::punct("::"));
                        out.push(tokens[i].clone());
                        if name == "Some"
                            && let Some(inner_opt) = parse_option_ty_arg(&ty_toks, 0)
                        {
                            cur_let_opt_ty = Some(inner_opt);
                        }
                        did_rewrite = true;
                        i += 1;
                        continue;
                    }
                    if allow_bare_res
                        && ((name == "Ok" || name == "Err") && next_lparen)
                        && !is_match_arm_pattern(tokens, i, true)
                    {
                        let (t_ty, e_ty) = cur_let_res_ty
                            .clone()
                            .or_else(|| cur_fn_res_ty.clone())
                            .unwrap_or_else(|| (vec![PreTok::ident("i64")], vec![PreTok::ident("i64")]));
                        out.push(PreTok::ident("Result"));
                        out.push(PreTok::punct("::"));
                        out.push(PreTok::punct("<"));
                        out.extend(t_ty);
                        out.push(PreTok::punct(","));
                        out.extend(e_ty);
                        out.push(PreTok::punct(">"));
                        out.push(PreTok::punct("::"));
                        out.push(tokens[i].clone());
                        did_rewrite = true;
                        i += 1;
                        continue;
                    }
                }
            }
        }

        out.push(tokens[i].clone());
        i += 1;
    }

    // Pass 2: Detect which prelude items are referenced and NOT user-defined.
    let mut referenced = HashSet::new();
    let mut need_opt_usize = false;
    let mut need_opt_str = false;
    let mut need_str_case = false;
    let mut need_str_split_once = false;
    let mut need_char_ext = false;
    let mut need_float_math = false;
    let mut need_fmt_ext = false;
    let mut has_opt_usize_alias = false;
    let mut has_opt_str_alias = false;
    let mut need_res_usize_usize = false;
    let mut has_res_usize_usize_alias = false;
    let mut need_res_parse: HashSet<&str> = HashSet::new();
    let mut has_res_parse_alias: HashSet<&str> = HashSet::new();
    let mut has_f64_code = false;
    let mut has_fmt_print = false;
    for (idx, t) in out.iter().enumerate() {
        if t.kind == PreTokKind::Int {
            let s = t.text.as_str();
            if s.contains('.')
                || s.ends_with("f64")
                || s.ends_with("f32")
                || (!s.starts_with("0x") && !s.starts_with("0X") && (s.contains('e') || s.contains('E')))
            {
                has_f64_code = true;
            }
            continue;
        }
        if t.kind != PreTokKind::Ident {
            continue;
        }
        if t.text == "f64" || t.text == "f32" {
            has_f64_code = true;
        } else if t.text.starts_with("__eris_f64_") {
            need_float_math = true;
            has_f64_code = true;
        } else if t.text.starts_with("__eris_fmt_spec_") {
            need_fmt_ext = true;
            has_f64_code = true;
            has_fmt_print = true;
        } else if t.text == "__eris_write_i64" || t.text == "__eris_fmt_push" {
            has_fmt_print = true;
        }
        if t.text == "__eris_opt_usize" {
            has_opt_usize_alias = true;
        } else if t.text == "__eris_opt_str" {
            has_opt_str_alias = true;
        } else if t.text == "__eris_res_usize_usize" {
            has_res_usize_usize_alias = true;
        } else if let Some(suf) = t.text.strip_prefix("__eris_res_") {
            if matches!(suf, "i64" | "i32" | "isize" | "u64" | "u32" | "usize" | "u8" | "f64") {
                has_res_parse_alias.insert(suf);
            }
        }
        if idx > 0
            && out[idx - 1].is_punct("::")
            && idx >= 2
            && out[idx - 2].is_ident("char")
            && matches!(t.text.as_str(), "from_u32" | "from_digit")
        {
            need_char_ext = true;
        }
        if idx > 0 && out[idx - 1].is_punct(".") && idx + 1 < out.len() && out[idx + 1].kind == PreTokKind::LParen {
            if matches!(t.text.as_str(), "find" | "rfind" | "split_inclusive") {
                need_opt_usize = true;
            } else if matches!(
                t.text.as_str(),
                "split_once"
                    | "rsplit_once"
                    | "rsplit"
                    | "splitn"
                    | "rsplitn"
                    | "split_terminator"
                    | "rsplit_terminator"
            ) {
                need_opt_usize = true;
                need_str_split_once = true;
            } else if matches!(t.text.as_str(), "cmp" | "sort_by" | "total_cmp") {
                referenced.insert("Ordering");
            } else if t.text == "partial_cmp" {
                referenced.insert("Ordering");
                referenced.insert("Option");
            } else if matches!(t.text.as_str(), "strip_prefix" | "strip_suffix") {
                need_opt_str = true;
            } else if t.text == "binary_search" {
                need_res_usize_usize = true;
            } else if matches!(
                t.text.as_str(),
                "is_alphabetic"
                    | "is_numeric"
                    | "is_alphanumeric"
                    | "is_lowercase"
                    | "is_uppercase"
                    | "is_whitespace"
                    | "is_ascii_control"
                    | "is_ascii_graphic"
                    | "is_ascii_punctuation"
                    | "len_utf8"
                    | "to_digit"
                    | "is_digit"
            ) {
                need_char_ext = true;
            } else if t.text == "eq_ignore_ascii_case" {
                need_char_ext = true;
                need_str_case = true;
                referenced.insert("String");
            } else if matches!(
                t.text.as_str(),
                "to_string"
                    | "repeat"
                    | "replace"
                    | "to_lowercase"
                    | "to_uppercase"
                    | "to_ascii_lowercase"
                    | "to_ascii_uppercase"
            ) {
                referenced.insert("String");
                if t.text == "to_string" {
                    has_fmt_print = true;
                }
                if matches!(
                    t.text.as_str(),
                    "to_lowercase" | "to_uppercase" | "to_ascii_lowercase" | "to_ascii_uppercase"
                ) {
                    need_str_case = true;
                }
            } else if let Some(suf) = t.text.strip_prefix("__eris_parse_") {
                if matches!(suf, "i64" | "i32" | "isize" | "u64" | "u32" | "usize" | "u8" | "f64") {
                    need_res_parse.insert(suf);
                    if suf == "f64" {
                        has_f64_code = true;
                    }
                }
            }
        }
        // Ignore `.Option` / `.Box` field names or `Enum::Box` variant names!
        if idx > 0 && (out[idx - 1].is_punct(".") || out[idx - 1].is_punct("::")) {
            continue;
        }
        if matches!(
            t.text.as_str(),
            "Option"
                | "Result"
                | "Ordering"
                | "Vec"
                | "Box"
                | "String"
                | "HashMap"
                | "HashSet"
                | "BTreeMap"
                | "BTreeSet"
                | "VecDeque"
                | "BinaryHeap"
                | "OptionI64"
                | "VecI64"
        ) {
            referenced.insert(t.text.as_str());
        }
    }
    let need_float_parse = need_res_parse.contains("f64") && !user_defined.contains("Result");
    let need_float_fmt = has_f64_code && has_fmt_print && !user_defined.contains("String");
    if need_float_fmt {
        referenced.insert("String");
    }
    if !need_res_parse.is_empty() || need_res_usize_usize {
        referenced.insert("Result");
    }
    if referenced.contains("BinaryHeap") {
        referenced.insert("Vec");
    }
    if referenced.contains("Result")
        || referenced.contains("String")
        || referenced.contains("HashMap")
        || referenced.contains("BTreeMap")
        || referenced.contains("BTreeSet")
        || referenced.contains("VecDeque")
        || referenced.contains("BinaryHeap")
        || need_opt_usize
        || need_opt_str
        || need_str_split_once
        || need_char_ext
    {
        referenced.insert("Option");
    }

    let mut prelude = String::new();
    let entries: &[(&str, &str)] = &[
        ("Option", PRELUDE_OPTION),
        ("Result", PRELUDE_RESULT),
        ("Ordering", PRELUDE_ORDERING),
        ("Vec", PRELUDE_VEC),
        ("Box", PRELUDE_BOX),
        ("String", PRELUDE_STRING),
        ("HashMap", PRELUDE_HASHMAP),
        ("HashSet", PRELUDE_HASHSET),
        ("BTreeMap", PRELUDE_BTREEMAP),
        ("BTreeSet", PRELUDE_BTREESET),
        ("VecDeque", PRELUDE_VECDEQUE),
        ("BinaryHeap", PRELUDE_BINARYHEAP),
        ("OptionI64", PRELUDE_OPTION_I64),
        ("VecI64", PRELUDE_VEC_I64),
    ];
    for &(name, code) in entries {
        if referenced.contains(name) && !user_defined.contains(name) {
            prelude.push_str(code.trim());
            prelude.push_str("\n\n");
        }
    }
    if need_str_case && !user_defined.contains("String") {
        prelude.push_str(PRELUDE_STR_CASE.trim());
        prelude.push_str("\n\n");
    }
    if need_str_split_once && !user_defined.contains("Option") {
        prelude.push_str(PRELUDE_STR_SPLIT_ONCE.trim());
        prelude.push_str("\n\n");
    }
    if need_char_ext && !user_defined.contains("Option") {
        prelude.push_str(PRELUDE_CHAR_EXT.trim());
        prelude.push_str("\n\n");
    }
    if need_float_fmt || need_float_parse {
        prelude.push_str(PRELUDE_FLOAT_BI.trim());
        prelude.push_str("\n\n");
    }
    if need_float_fmt {
        prelude.push_str(PRELUDE_FLOAT_FMT.trim());
        prelude.push_str("\n\n");
    }
    if need_float_parse {
        prelude.push_str(PRELUDE_FLOAT_PARSE.trim());
        prelude.push_str("\n\n");
    }
    if need_float_math {
        prelude.push_str(PRELUDE_FLOAT_MATH.trim());
        prelude.push_str("\n\n");
    }
    if need_fmt_ext && !user_defined.contains("String") {
        prelude.push_str(PRELUDE_FMT_EXT.trim());
        prelude.push_str("\n\n");
    }
    let need_res_order: Vec<&'static str> = ["i64", "i32", "isize", "u64", "u32", "usize", "u8", "f64"]
        .into_iter()
        .filter(|&ty| need_res_parse.contains(ty) && !has_res_parse_alias.contains(ty))
        .collect();
    if need_opt_usize && !has_opt_usize_alias && !user_defined.contains("Option") {
        if let Ok(extra) = lex_pre_tokens("type __eris_opt_usize = Option<usize>;") {
            out.extend(extra);
            did_rewrite = true;
        }
    }
    if need_opt_str && !has_opt_str_alias && !user_defined.contains("Option") {
        if let Ok(extra) = lex_pre_tokens("type __eris_opt_str = Option<&str>;") {
            out.extend(extra);
            did_rewrite = true;
        }
    }
    if !user_defined.contains("Result") {
        if need_res_usize_usize && !has_res_usize_usize_alias {
            if let Ok(extra) = lex_pre_tokens("type __eris_res_usize_usize = Result<usize, usize>;") {
                out.extend(extra);
                did_rewrite = true;
            }
        }
        for ty in need_res_order {
            if let Ok(extra) = lex_pre_tokens(&format!("type __eris_res_{} = Result<{}, i64>;", ty, ty)) {
                out.extend(extra);
                did_rewrite = true;
            }
        }
    }

    (out, did_rewrite, prelude)
}
