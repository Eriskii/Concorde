//! `#[derive(Default)]` and `#[derive(Clone)]` inherent impl synthesis (prior to attribute stripping).

use super::pretok::{PreTok, PreTokKind, lex_pre_tokens};

/// Return true if `ty_toks` is a trivially copyable scalar, reference, or array of trivially copyable elements.
fn is_trivially_copy_ty(ty_toks: &[PreTok]) -> bool {
    if ty_toks.is_empty() {
        return false;
    }
    if ty_toks.len() == 1 && ty_toks[0].kind == PreTokKind::Ident {
        return matches!(
            ty_toks[0].text.as_str(),
            "i64" | "i32" | "isize" | "u64" | "u32" | "usize" | "u8" | "f64" | "f32" | "bool" | "char" | "Ordering"
        );
    }
    if ty_toks[0].is_punct("&") {
        // Shared references `&T` / `&'a T` / `&str` / `&[T]` are always `Copy` (not `&mut T`).
        let mut k = 1usize;
        if k < ty_toks.len() && ty_toks[k].kind == PreTokKind::Lifetime {
            k += 1;
        }
        return k < ty_toks.len() && !ty_toks[k].is_ident("mut");
    }
    if ty_toks[0].kind == PreTokKind::LBracket && ty_toks.last().map(|t| t.kind) == Some(PreTokKind::RBracket) {
        if let Some((elem, _)) = split_array_ty(&ty_toks[1..ty_toks.len() - 1]) {
            return is_trivially_copy_ty(elem);
        }
    }
    if ty_toks[0].kind == PreTokKind::LParen && ty_toks.last().map(|t| t.kind) == Some(PreTokKind::RParen) {
        let inner = &ty_toks[1..ty_toks.len() - 1];
        if inner.is_empty() {
            return true;
        }
        return split_top_level_ty_args(inner).iter().all(|e| is_trivially_copy_ty(e));
    }
    false
}

fn split_array_ty(inner: &[PreTok]) -> Option<(&[PreTok], &[PreTok])> {
    let mut depth = 0usize;
    for (idx, tok) in inner.iter().enumerate() {
        match tok.kind {
            PreTokKind::LBracket | PreTokKind::LParen => depth += 1,
            PreTokKind::RBracket | PreTokKind::RParen => depth = depth.saturating_sub(1),
            _ if depth == 0 && tok.is_punct(";") => return Some((&inner[..idx], &inner[idx + 1..])),
            _ => {}
        }
    }
    None
}

fn split_top_level_ty_args(inner: &[PreTok]) -> Vec<&[PreTok]> {
    let mut parts = Vec::new();
    let mut depth = 0usize;
    let mut angle = 0usize;
    let mut seg_start = 0usize;
    for (idx, tok) in inner.iter().enumerate() {
        match tok.kind {
            PreTokKind::LParen | PreTokKind::LBracket | PreTokKind::LBrace => depth += 1,
            PreTokKind::RParen | PreTokKind::RBracket | PreTokKind::RBrace => depth = depth.saturating_sub(1),
            _ if depth == 0 && tok.is_punct("<") => angle += 1,
            _ if depth == 0 && tok.is_punct(">") => angle = angle.saturating_sub(1),
            _ if depth == 0 && tok.is_punct(">>") => angle = angle.saturating_sub(2),
            _ if depth == 0 && angle == 0 && tok.is_punct(",") => {
                if idx > seg_start {
                    parts.push(&inner[seg_start..idx]);
                }
                seg_start = idx + 1;
            }
            _ => {}
        }
    }
    if seg_start < inner.len() {
        parts.push(&inner[seg_start..]);
    }
    parts
}

/// Extract `<Arg0, Arg1, ...>` if `ty_toks` is `Name<...>` (ignoring any leading `std::...::`).
pub(super) fn extract_named_generic_args<'a>(ty_toks: &'a [PreTok], name: &str) -> Option<Vec<&'a [PreTok]>> {
    let mut p = 0usize;
    while p + 2 < ty_toks.len() && ty_toks[p].kind == PreTokKind::Ident && ty_toks[p + 1].is_punct("::") {
        p += 2;
    }
    if p + 3 >= ty_toks.len()
        || !ty_toks[p].is_ident(name)
        || !ty_toks[p + 1].is_punct("<")
        || !ty_toks.last()?.is_punct(">")
    {
        return None;
    }
    let inner = &ty_toks[p + 2..ty_toks.len() - 1];
    Some(split_top_level_ty_args(inner))
}

/// Build the default-value expression tokens for a field type `ty_toks` inside `#[derive(Default)]`.
pub(super) fn build_default_expr_tokens(ty_toks: &[PreTok]) -> Option<Vec<PreTok>> {
    if ty_toks.is_empty() {
        return None;
    }
    if ty_toks.len() == 1 && ty_toks[0].kind == PreTokKind::Ident {
        let t = ty_toks[0].text.as_str();
        let expr = match t {
            "i64" | "isize" => "0i64",
            "u64" | "usize" => "0u64",
            "i32" => "0i32",
            "u32" => "0u32",
            "u8" => "0u8",
            "f64" | "f32" => "0.0",
            "bool" => "false",
            "char" => "'\\0'",
            _ => return lex_pre_tokens(&format!("{}::default()", t)).ok(),
        };
        return lex_pre_tokens(expr).ok();
    }
    if ty_toks[0].is_punct("&") {
        let mut k = 1usize;
        if k < ty_toks.len() && ty_toks[k].kind == PreTokKind::Lifetime {
            k += 1;
        }
        if k + 1 == ty_toks.len() && ty_toks[k].is_ident("str") {
            return lex_pre_tokens("\"\"").ok();
        }
        if k + 2 < ty_toks.len()
            && ty_toks[k].kind == PreTokKind::LBracket
            && ty_toks[k + 1].is_ident("u8")
            && ty_toks[k + 2].kind == PreTokKind::RBracket
        {
            return lex_pre_tokens("b\"\"").ok();
        }
        return None;
    }
    if ty_toks[0].kind == PreTokKind::LBracket && ty_toks.last().map(|t| t.kind) == Some(PreTokKind::RBracket) {
        let (elem_ty, len_toks) = split_array_ty(&ty_toks[1..ty_toks.len() - 1])?;
        let elem_def = build_default_expr_tokens(elem_ty)?;
        let mut out = Vec::new();
        out.push(PreTok::synth(PreTokKind::LBracket, "[".to_string()));
        out.extend(elem_def);
        out.push(PreTok::punct(";"));
        out.extend_from_slice(len_toks);
        out.push(PreTok::synth(PreTokKind::RBracket, "]".to_string()));
        return Some(out);
    }
    if ty_toks[0].kind == PreTokKind::LParen && ty_toks.last().map(|t| t.kind) == Some(PreTokKind::RParen) {
        let inner = &ty_toks[1..ty_toks.len() - 1];
        if inner.is_empty() {
            return lex_pre_tokens("()").ok();
        }
        let elems = split_top_level_ty_args(inner);
        let mut out = vec![PreTok::synth(PreTokKind::LParen, "(".to_string())];
        for (idx, elem) in elems.into_iter().enumerate() {
            if idx > 0 {
                out.push(PreTok::punct(","));
            }
            out.extend(build_default_expr_tokens(elem)?);
        }
        out.push(PreTok::synth(PreTokKind::RParen, ")".to_string()));
        return Some(out);
    }
    if ty_toks[0].kind == PreTokKind::Ident {
        let mut out = Vec::new();
        let mut inserted_turbo = false;
        for tok in ty_toks {
            if !inserted_turbo && tok.is_punct("<") {
                out.push(PreTok::punct("::"));
                inserted_turbo = true;
            }
            out.push(tok.clone());
        }
        out.extend(lex_pre_tokens("::default()").ok()?);
        return Some(out);
    }
    None
}

/// Build the clone expression tokens for `expr` of type `ty_toks` inside `#[derive(Clone)]`.
/// Any `match`-based cloning (`Option<T>` / `Result<T, E>`) is hoisted into `pre` as `let __dcm_N = match ...;`.
fn build_clone_expr_tokens(
    expr: &[PreTok],
    ty_toks: &[PreTok],
    uid: &mut usize,
    pre: &mut Vec<PreTok>,
) -> Option<Vec<PreTok>> {
    if ty_toks.is_empty() {
        return None;
    }
    if is_trivially_copy_ty(ty_toks) {
        return Some(expr.to_vec());
    }
    // Tuple `(T0, T1, ...)` with at least one non-Copy element
    if ty_toks[0].kind == PreTokKind::LParen && ty_toks.last().map(|t| t.kind) == Some(PreTokKind::RParen) {
        let elems = split_top_level_ty_args(&ty_toks[1..ty_toks.len() - 1]);
        let mut out = vec![PreTok::synth(PreTokKind::LParen, "(".to_string())];
        for (idx, elem_ty) in elems.into_iter().enumerate() {
            if idx > 0 {
                out.push(PreTok::punct(","));
            }
            let mut field_expr = expr.to_vec();
            field_expr.push(PreTok::punct("."));
            field_expr.push(PreTok::synth(PreTokKind::Int, idx.to_string()));
            out.extend(build_clone_expr_tokens(&field_expr, elem_ty, uid, pre)?);
        }
        out.push(PreTok::synth(PreTokKind::RParen, ")".to_string()));
        return Some(out);
    }
    // Fixed array `[ElemTy; N]` with non-Copy `ElemTy` and small literal `N <= 16`
    if ty_toks[0].kind == PreTokKind::LBracket && ty_toks.last().map(|t| t.kind) == Some(PreTokKind::RBracket) {
        let (elem_ty, len_toks) = split_array_ty(&ty_toks[1..ty_toks.len() - 1])?;
        if len_toks.len() == 1 && len_toks[0].kind == PreTokKind::Int {
            let cnt = len_toks[0].text.parse::<usize>().ok()?;
            if cnt <= 16 {
                let mut out = vec![PreTok::synth(PreTokKind::LBracket, "[".to_string())];
                for idx in 0..cnt {
                    if idx > 0 {
                        out.push(PreTok::punct(","));
                    }
                    let mut elem_expr = expr.to_vec();
                    elem_expr.extend(lex_pre_tokens(&format!("[{}usize]", idx)).ok()?);
                    out.extend(build_clone_expr_tokens(&elem_expr, elem_ty, uid, pre)?);
                }
                out.push(PreTok::synth(PreTokKind::RBracket, "]".to_string()));
                return Some(out);
            }
        }
        return None;
    }
    // `Option<Inner>` -> hoist `let __dcm_N = match &expr { ... };`
    if let Some(args) = extract_named_generic_args(ty_toks, "Option")
        && args.len() == 1
    {
        let inner = args[0];
        let id = *uid;
        *uid += 1;
        let (v, res_v) = (format!("__dcv_{}", id), format!("__dcm_{}", id));
        let mut inner_pre = Vec::new();
        let inner_clone = build_clone_expr_tokens(&[PreTok::ident(&v)], inner, uid, &mut inner_pre)?;
        pre.extend(lex_pre_tokens(&format!("let {} = match &", res_v)).ok()?);
        pre.extend_from_slice(expr);
        pre.extend(lex_pre_tokens(&format!(" {{ Some({}) => {{", v)).ok()?);
        pre.extend(inner_pre);
        pre.extend(lex_pre_tokens("Option::<").ok()?);
        pre.extend_from_slice(inner);
        pre.extend(lex_pre_tokens(">::Some(").ok()?);
        pre.extend(inner_clone);
        pre.extend(lex_pre_tokens(") }, None => Option::<").ok()?);
        pre.extend_from_slice(inner);
        pre.extend(lex_pre_tokens(">::None };").ok()?);
        return Some(vec![PreTok::ident(res_v)]);
    }
    // `Result<OkTy, ErrTy>` -> hoist `let __dcm_N = match &expr { ... };`
    if let Some(args) = extract_named_generic_args(ty_toks, "Result")
        && args.len() == 2
    {
        let (ok_ty, err_ty) = (args[0], args[1]);
        let id = *uid;
        *uid += 1;
        let (vk, ve, res_v) = (format!("__dck_{}", id), format!("__dce_{}", id), format!("__dcm_{}", id));
        let mut ok_pre = Vec::new();
        let ok_clone = build_clone_expr_tokens(&[PreTok::ident(&vk)], ok_ty, uid, &mut ok_pre)?;
        let mut err_pre = Vec::new();
        let err_clone = build_clone_expr_tokens(&[PreTok::ident(&ve)], err_ty, uid, &mut err_pre)?;
        pre.extend(lex_pre_tokens(&format!("let {} = match &", res_v)).ok()?);
        pre.extend_from_slice(expr);
        pre.extend(lex_pre_tokens(&format!(" {{ Ok({}) => {{", vk)).ok()?);
        pre.extend(ok_pre);
        pre.extend(lex_pre_tokens("Result::<").ok()?);
        pre.extend_from_slice(ok_ty);
        pre.push(PreTok::punct(","));
        pre.extend_from_slice(err_ty);
        pre.extend(lex_pre_tokens(">::Ok(").ok()?);
        pre.extend(ok_clone);
        pre.extend(lex_pre_tokens(&format!(") }}, Err({}) => {{", ve)).ok()?);
        pre.extend(err_pre);
        pre.extend(lex_pre_tokens("Result::<").ok()?);
        pre.extend_from_slice(ok_ty);
        pre.push(PreTok::punct(","));
        pre.extend_from_slice(err_ty);
        pre.extend(lex_pre_tokens(">::Err(").ok()?);
        pre.extend(err_clone);
        pre.extend(lex_pre_tokens(") } };").ok()?);
        return Some(vec![PreTok::ident(res_v)]);
    }
    // Named/generic owned type (`String`, `Vec<T>`, user struct/enum): `<expr>.clone()`
    if ty_toks[0].kind == PreTokKind::Ident {
        let mut out = expr.to_vec();
        out.extend(lex_pre_tokens(".clone()").ok()?);
        return Some(out);
    }
    None
}

pub(super) fn skip_field_attrs_and_pub(body: &[PreTok], mut p: usize) -> usize {
    while p + 1 < body.len() && body[p].is_punct("#") && body[p + 1].kind == PreTokKind::LBracket {
        p += 2;
        let mut d = 1usize;
        while p < body.len() && d > 0 {
            if body[p].kind == PreTokKind::LBracket {
                d += 1;
            } else if body[p].kind == PreTokKind::RBracket {
                d -= 1;
            }
            p += 1;
        }
    }
    if p < body.len() && body[p].is_ident("pub") {
        p += 1;
        if p < body.len() && body[p].kind == PreTokKind::LParen {
            p += 1;
            let mut d = 1usize;
            while p < body.len() && d > 0 {
                if body[p].kind == PreTokKind::LParen {
                    d += 1;
                } else if body[p].kind == PreTokKind::RParen {
                    d -= 1;
                }
                p += 1;
            }
        }
    }
    p
}

pub(super) fn scan_field_ty_end(body: &[PreTok], mut p: usize) -> usize {
    let mut d = 0usize;
    let mut a = 0usize;
    while p < body.len() {
        match body[p].kind {
            PreTokKind::LParen | PreTokKind::LBracket | PreTokKind::LBrace => d += 1,
            PreTokKind::RParen | PreTokKind::RBracket | PreTokKind::RBrace => d = d.saturating_sub(1),
            _ if d == 0 && body[p].is_punct("<") => a += 1,
            _ if d == 0 && body[p].is_punct(">") => a = a.saturating_sub(1),
            _ if d == 0 && body[p].is_punct(">>") => a = a.saturating_sub(2),
            _ if d == 0 && a == 0 && body[p].is_punct(",") => break,
            _ => {}
        }
        p += 1;
    }
    p
}

fn parse_named_fields(body: &[PreTok]) -> Option<Vec<(String, Vec<PreTok>)>> {
    let mut fields = Vec::new();
    let mut p = 0usize;
    while p < body.len() {
        p = skip_field_attrs_and_pub(body, p);
        if p >= body.len() {
            break;
        }
        if body[p].kind != PreTokKind::Ident || p + 1 >= body.len() || !body[p + 1].is_punct(":") {
            return None;
        }
        let fname = body[p].text.clone();
        p += 2;
        let ty_end = scan_field_ty_end(body, p);
        fields.push((fname, body[p..ty_end].to_vec()));
        p = ty_end;
        if p < body.len() && body[p].is_punct(",") {
            p += 1;
        }
    }
    Some(fields)
}

pub(super) fn parse_tuple_fields(body: &[PreTok]) -> Vec<Vec<PreTok>> {
    let mut elems = Vec::new();
    let mut p = 0usize;
    while p < body.len() {
        p = skip_field_attrs_and_pub(body, p);
        if p >= body.len() {
            break;
        }
        let ty_end = scan_field_ty_end(body, p);
        elems.push(body[p..ty_end].to_vec());
        p = ty_end;
        if p < body.len() && body[p].is_punct(",") {
            p += 1;
        }
    }
    elems
}

fn emit_enum_clone_impl(ename: &str, body: &[PreTok], uid: &mut usize, out: &mut Vec<PreTok>) {
    let mut variants: Vec<(String, Vec<Vec<PreTok>>)> = Vec::new();
    let mut p = 0usize;
    while p < body.len() {
        p = skip_field_attrs_and_pub(body, p);
        if p >= body.len() {
            break;
        }
        if body[p].kind != PreTokKind::Ident {
            return;
        }
        let vname = body[p].text.clone();
        p += 1;
        if p < body.len() && body[p].kind == PreTokKind::LParen {
            let start = p + 1;
            let mut d = 1usize;
            p += 1;
            while p < body.len() && d > 0 {
                if body[p].kind == PreTokKind::LParen {
                    d += 1;
                } else if body[p].kind == PreTokKind::RParen {
                    d -= 1;
                }
                p += 1;
            }
            let payload = parse_tuple_fields(&body[start..p.saturating_sub(1)]);
            variants.push((vname, payload));
        } else if p < body.len() && body[p].kind == PreTokKind::LBrace {
            return; // named-field enum variants unsupported
        } else {
            // Optional explicit discriminant `= expr`
            if p < body.len() && body[p].is_punct("=") {
                p += 1;
                p = scan_field_ty_end(body, p);
            }
            variants.push((vname, Vec::new()));
        }
        if p < body.len() && body[p].is_punct(",") {
            p += 1;
        }
    }
    if variants.is_empty() {
        return;
    }
    let mut arms = Vec::new();
    for (vname, fields) in &variants {
        if fields.is_empty() {
            let Ok(toks) = lex_pre_tokens(&format!("{}::{} => {}::{},", ename, vname, ename, vname)) else {
                return;
            };
            arms.extend(toks);
        } else {
            let mut pat_s = format!("{}::{}(", ename, vname);
            for idx in 0..fields.len() {
                if idx > 0 {
                    pat_s.push_str(", ");
                }
                pat_s.push_str(&format!("__dc_{}", idx));
            }
            pat_s.push_str(") => {");
            let Ok(head) = lex_pre_tokens(&pat_s) else {
                return;
            };
            let mut arm_pre = Vec::new();
            let mut arg_toks = Vec::new();
            for (idx, fty) in fields.iter().enumerate() {
                if idx > 0 {
                    arg_toks.push(PreTok::punct(","));
                }
                let bind = vec![PreTok::ident(format!("__dc_{}", idx))];
                let Some(cloned) = build_clone_expr_tokens(&bind, fty, uid, &mut arm_pre) else {
                    return;
                };
                arg_toks.extend(cloned);
            }
            let Ok(ctor) = lex_pre_tokens(&format!("{}::{}(", ename, vname)) else {
                return;
            };
            let Ok(tail) = lex_pre_tokens(") },") else {
                return;
            };
            arms.extend(head);
            arms.extend(arm_pre);
            arms.extend(ctor);
            arms.extend(arg_toks);
            arms.extend(tail);
        }
    }
    if let Ok(hdr) = lex_pre_tokens(&format!("impl {} {{ pub fn clone(&self) -> Self {{ match self {{", ename)) {
        out.extend(hdr);
        out.extend(arms);
        if let Ok(tl) = lex_pre_tokens("} } }") {
            out.extend(tl);
        }
    }
}

/// Synthesize inherent `default()` (`#[derive(Default)]`), `clone(&self)` (`#[derive(Clone)]`),
/// and `cmp`/`partial_cmp` (`#[derive(PartialOrd, Ord)]`) impls immediately after any non-generic
/// `struct` or `enum`, prior to attribute stripping.
pub fn synthesize_derived_defaults(tokens: &[PreTok]) -> Vec<PreTok> {
    let n = tokens.len();
    let any_debug_fmt = tokens.iter().any(|t| t.kind == PreTokKind::String && t.text.contains('?'));
    let mut out = Vec::with_capacity(n + 128);
    let mut pending_default = false;
    let mut pending_clone = false;
    let mut pending_partial_ord = false;
    let mut pending_ord = false;
    let mut pending_debug = false;
    let mut uid = 0usize;
    let mut i = 0usize;

    while i < n {
        if tokens[i].is_punct("#") && i + 1 < n && tokens[i + 1].kind == PreTokKind::LBracket {
            let start = i;
            let mut j = i + 2;
            let mut depth = 1usize;
            let mut in_derive = false;
            while j < n && depth > 0 {
                match tokens[j].kind {
                    PreTokKind::LBracket => depth += 1,
                    PreTokKind::RBracket => depth -= 1,
                    PreTokKind::Ident if depth == 1 && tokens[j].text == "derive" => in_derive = true,
                    PreTokKind::Ident if in_derive && tokens[j].text == "Default" => pending_default = true,
                    PreTokKind::Ident if in_derive && tokens[j].text == "Clone" => pending_clone = true,
                    PreTokKind::Ident if in_derive && tokens[j].text == "PartialOrd" => pending_partial_ord = true,
                    PreTokKind::Ident if in_derive && tokens[j].text == "Ord" => pending_ord = true,
                    PreTokKind::Ident if in_derive && tokens[j].text == "Debug" && any_debug_fmt => {
                        pending_debug = true;
                    }
                    _ => {}
                }
                j += 1;
            }
            out.extend_from_slice(&tokens[start..j]);
            i = j;
            continue;
        }
        if tokens[i].is_ident("pub") {
            out.push(tokens[i].clone());
            i += 1;
            if i < n && tokens[i].kind == PreTokKind::LParen {
                let mut d = 1usize;
                out.push(tokens[i].clone());
                i += 1;
                while i < n && d > 0 {
                    if tokens[i].kind == PreTokKind::LParen {
                        d += 1;
                    } else if tokens[i].kind == PreTokKind::RParen {
                        d -= 1;
                    }
                    out.push(tokens[i].clone());
                    i += 1;
                }
            }
            continue;
        }
        if (pending_default || pending_clone || pending_partial_ord || pending_ord || pending_debug)
            && tokens[i].is_ident("struct")
            && i + 2 < n
            && tokens[i + 1].kind == PreTokKind::Ident
        {
            let do_def = pending_default;
            let do_cl = pending_clone;
            let do_pord = pending_partial_ord;
            let do_ord = pending_ord;
            let do_dbg = pending_debug;
            pending_default = false;
            pending_clone = false;
            pending_partial_ord = false;
            pending_ord = false;
            pending_debug = false;
            let sname = tokens[i + 1].text.clone();
            if tokens[i + 2].is_punct("<") {
                out.push(tokens[i].clone());
                i += 1;
                continue;
            }
            if tokens[i + 2].kind == PreTokKind::LBrace {
                let mut j = i + 3;
                let mut bdepth = 1usize;
                while j < n && bdepth > 0 {
                    if tokens[j].kind == PreTokKind::LBrace {
                        bdepth += 1;
                    } else if tokens[j].kind == PreTokKind::RBrace {
                        bdepth -= 1;
                    }
                    j += 1;
                }
                let body = &tokens[i + 3..j.saturating_sub(1)];
                out.extend_from_slice(&tokens[i..j]);
                if let Some(fields) = parse_named_fields(body) {
                    if do_def {
                        let def_fields: Option<Vec<(String, Vec<PreTok>)>> = fields
                            .iter()
                            .map(|(fnm, fty)| build_default_expr_tokens(fty).map(|e| (fnm.clone(), e)))
                            .collect();
                        if let Some(df) = def_fields
                            && let Ok(hdr) =
                                lex_pre_tokens(&format!("impl {} {{ pub fn default() -> Self {{ Self {{", sname))
                        {
                            out.extend(hdr);
                            for (idx, (fname, expr)) in df.into_iter().enumerate() {
                                if idx > 0 {
                                    out.push(PreTok::punct(","));
                                }
                                out.push(PreTok::ident(fname));
                                out.push(PreTok::punct(":"));
                                out.extend(expr);
                            }
                            if let Ok(tl) = lex_pre_tokens("} } }") {
                                out.extend(tl);
                            }
                        }
                    }
                    if do_cl {
                        let mut cl_pre = Vec::new();
                        let cl_fields: Option<Vec<(String, Vec<PreTok>)>> = fields
                            .iter()
                            .map(|(fnm, fty)| {
                                let se = lex_pre_tokens(&format!("self.{}", fnm)).ok()?;
                                build_clone_expr_tokens(&se, fty, &mut uid, &mut cl_pre).map(|e| (fnm.clone(), e))
                            })
                            .collect();
                        if let Some(cf) = cl_fields
                            && let Ok(hdr) =
                                lex_pre_tokens(&format!("impl {} {{ pub fn clone(&self) -> Self {{", sname))
                            && let Ok(ctor) = lex_pre_tokens("Self {")
                        {
                            out.extend(hdr);
                            out.extend(cl_pre);
                            out.extend(ctor);
                            for (idx, (fname, expr)) in cf.into_iter().enumerate() {
                                if idx > 0 {
                                    out.push(PreTok::punct(","));
                                }
                                out.push(PreTok::ident(fname));
                                out.push(PreTok::punct(":"));
                                out.extend(expr);
                            }
                            if let Ok(tl) = lex_pre_tokens("} } }") {
                                out.extend(tl);
                            }
                        }
                    }
                    if do_pord || do_ord {
                        super::derive_ord::emit_struct_ord_impl(&sname, &fields, do_pord, do_ord, &mut out);
                    }
                    if do_dbg {
                        super::derive_debug::emit_named_struct_debug_impl(&sname, &fields, &mut out);
                    }
                }
                i = j;
                continue;
            } else if tokens[i + 2].kind == PreTokKind::LParen {
                let mut j = i + 3;
                let mut pdepth = 1usize;
                while j < n && pdepth > 0 {
                    if tokens[j].kind == PreTokKind::LParen {
                        pdepth += 1;
                    } else if tokens[j].kind == PreTokKind::RParen {
                        pdepth -= 1;
                    }
                    j += 1;
                }
                let close_paren = j.saturating_sub(1);
                if j < n && tokens[j].is_punct(";") {
                    j += 1;
                }
                let elems_ty = parse_tuple_fields(&tokens[i + 3..close_paren]);
                out.extend_from_slice(&tokens[i..j]);
                if do_def {
                    let def_elems: Option<Vec<Vec<PreTok>>> =
                        elems_ty.iter().map(|t| build_default_expr_tokens(t)).collect();
                    if let Some(de) = def_elems
                        && let Ok(hdr) = lex_pre_tokens(&format!("impl {} {{ pub fn default() -> Self {{ Self(", sname))
                    {
                        out.extend(hdr);
                        for (idx, expr) in de.into_iter().enumerate() {
                            if idx > 0 {
                                out.push(PreTok::punct(","));
                            }
                            out.extend(expr);
                        }
                        if let Ok(tl) = lex_pre_tokens(") } }") {
                            out.extend(tl);
                        }
                    }
                }
                if do_cl {
                    let mut cl_pre = Vec::new();
                    let cl_elems: Option<Vec<Vec<PreTok>>> = elems_ty
                        .iter()
                        .enumerate()
                        .map(|(idx, t)| {
                            let se = lex_pre_tokens(&format!("self.{}", idx)).ok()?;
                            build_clone_expr_tokens(&se, t, &mut uid, &mut cl_pre)
                        })
                        .collect();
                    if let Some(ce) = cl_elems
                        && let Ok(hdr) = lex_pre_tokens(&format!("impl {} {{ pub fn clone(&self) -> Self {{", sname))
                        && let Ok(ctor) = lex_pre_tokens("Self(")
                    {
                        out.extend(hdr);
                        out.extend(cl_pre);
                        out.extend(ctor);
                        for (idx, expr) in ce.into_iter().enumerate() {
                            if idx > 0 {
                                out.push(PreTok::punct(","));
                            }
                            out.extend(expr);
                        }
                        if let Ok(tl) = lex_pre_tokens(") } }") {
                            out.extend(tl);
                        }
                    }
                }
                if do_pord || do_ord {
                    super::derive_ord::emit_tuple_struct_ord_impl(&sname, &elems_ty, do_pord, do_ord, &mut out);
                }
                if do_dbg {
                    super::derive_debug::emit_tuple_struct_debug_impl(&sname, &elems_ty, &mut out);
                }
                i = j;
                continue;
            } else if tokens[i + 2].is_punct(";") {
                out.extend_from_slice(&tokens[i..i + 3]);
                if do_def
                    && let Ok(t) = lex_pre_tokens(&format!("impl {} {{ pub fn default() -> Self {{ Self }} }}", sname))
                {
                    out.extend(t);
                }
                if do_cl
                    && let Ok(t) =
                        lex_pre_tokens(&format!("impl {} {{ pub fn clone(&self) -> Self {{ Self }} }}", sname))
                {
                    out.extend(t);
                }
                if do_pord || do_ord {
                    super::derive_ord::emit_unit_struct_ord_impl(&sname, do_pord, do_ord, &mut out);
                }
                if do_dbg {
                    super::derive_debug::emit_unit_struct_debug_impl(&sname, &mut out);
                }
                i += 3;
                continue;
            }
        }
        if (pending_clone || pending_partial_ord || pending_ord || pending_debug)
            && tokens[i].is_ident("enum")
            && i + 2 < n
            && tokens[i + 1].kind == PreTokKind::Ident
        {
            let do_cl = pending_clone;
            let do_pord = pending_partial_ord;
            let do_ord = pending_ord;
            let do_dbg = pending_debug;
            pending_default = false;
            pending_clone = false;
            pending_partial_ord = false;
            pending_ord = false;
            pending_debug = false;
            let ename = tokens[i + 1].text.clone();
            if tokens[i + 2].kind == PreTokKind::LBrace {
                let mut j = i + 3;
                let mut bdepth = 1usize;
                while j < n && bdepth > 0 {
                    if tokens[j].kind == PreTokKind::LBrace {
                        bdepth += 1;
                    } else if tokens[j].kind == PreTokKind::RBrace {
                        bdepth -= 1;
                    }
                    j += 1;
                }
                let body = &tokens[i + 3..j.saturating_sub(1)];
                out.extend_from_slice(&tokens[i..j]);
                if do_cl {
                    emit_enum_clone_impl(&ename, body, &mut uid, &mut out);
                }
                if do_pord || do_ord {
                    super::derive_ord::emit_enum_ord_impl(&ename, body, do_pord, do_ord, &mut out);
                }
                if do_dbg {
                    super::derive_debug::emit_enum_debug_impl(&ename, body, &mut out);
                }
                i = j;
                continue;
            }
        }
        if tokens[i].is_punct(";")
            || tokens[i].kind == PreTokKind::LBrace
            || tokens[i].kind == PreTokKind::RBrace
            || tokens[i].is_ident("fn")
            || tokens[i].is_ident("enum")
            || tokens[i].is_ident("impl")
            || tokens[i].is_ident("trait")
            || tokens[i].is_ident("const")
            || tokens[i].is_ident("static")
            || tokens[i].is_ident("use")
            || tokens[i].is_ident("type")
            || tokens[i].is_ident("mod")
        {
            pending_default = false;
            pending_clone = false;
            pending_partial_ord = false;
            pending_ord = false;
            pending_debug = false;
        }
        out.push(tokens[i].clone());
        i += 1;
    }
    out
}
