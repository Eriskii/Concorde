//! Pre-frontend syntax normalization: generic alias hoisting, `#[derive(Copy, Default)]`,
//! `let` turbofish inference, and destructured control-flow `let` bindings.

use std::collections::HashSet;

use super::pretok::{
    PreTok, PreTokKind, find_let_colon_eq, find_stmt_end, lex_pre_tokens, render_tokens, skip_balanced_group,
};
use crate::bytecode::fnv1a_32;

/// Hoist complex non-ident generic type arguments (e.g. `Result<(i64, i64), i64>`, `Option<&str>`,
/// `Option<&[u8]>`, `Pair<[u8; 4], i64>`) into deterministic top-level `type __eris_ta_XXXXXXXX = ...;`
/// aliases so the 1-to-1 GPU token monomorphizer can specialize them at full speed without
/// inflating template token layouts.
pub(crate) fn hoist_complex_generic_args(tokens: &[PreTok]) -> (Vec<PreTok>, String) {
    // 1. Collect all declared generic item names plus prelude generic names.
    let mut generic_names: HashSet<&str> = HashSet::new();
    generic_names.insert("Option");
    generic_names.insert("Result");
    generic_names.insert("Vec");
    generic_names.insert("Box");
    generic_names.insert("HashMap");
    generic_names.insert("HashSet");
    generic_names.insert("BTreeMap");
    generic_names.insert("BTreeSet");
    generic_names.insert("VecDeque");
    generic_names.insert("BinaryHeap");

    let n = tokens.len();
    for i in 0..n {
        if tokens[i].kind == PreTokKind::Ident
            && matches!(tokens[i].text.as_str(), "struct" | "enum" | "fn")
            && i + 2 < n
            && tokens[i + 1].kind == PreTokKind::Ident
            && tokens[i + 2].is_punct("<")
        {
            generic_names.insert(tokens[i + 1].text.as_str());
        }
    }

    let mut out: Vec<PreTok> = Vec::with_capacity(n);
    let mut hoisted_order: Vec<(String, String)> = Vec::new();
    let mut hoisted_seen: HashSet<String> = HashSet::new();
    let mut i = 0usize;

    while i < n {
        let t = &tokens[i];
        let is_decl_kw = i > 0
            && tokens[i - 1].kind == PreTokKind::Ident
            && matches!(tokens[i - 1].text.as_str(), "struct" | "enum" | "fn" | "impl");

        if t.kind == PreTokKind::Ident && !is_decl_kw && generic_names.contains(t.text.as_str()) {
            let open_lt = if i + 2 < n && tokens[i + 1].is_punct("::") && tokens[i + 2].is_punct("<") {
                Some(i + 2)
            } else if i + 1 < n && tokens[i + 1].is_punct("<") {
                Some(i + 1)
            } else {
                None
            };

            if let Some(lt) = open_lt {
                // Scan balanced `< ... >` collecting top-level argument ranges.
                let mut p = lt + 1;
                let mut angle = 1usize;
                let mut paren = 0usize;
                let mut bracket = 0usize;
                let mut arg_start = p;
                let mut args: Vec<(usize, usize)> = Vec::new();
                let mut close_pos = None;
                let mut close_is_shr = false;

                while p < n {
                    let pt = &tokens[p];
                    if pt.kind == PreTokKind::LParen {
                        paren += 1;
                    } else if pt.kind == PreTokKind::RParen {
                        paren = paren.saturating_sub(1);
                    } else if pt.kind == PreTokKind::LBracket {
                        bracket += 1;
                    } else if pt.kind == PreTokKind::RBracket {
                        bracket = bracket.saturating_sub(1);
                    } else if paren == 0 && bracket == 0 {
                        if pt.is_punct("<") {
                            angle += 1;
                        } else if pt.is_punct(">") {
                            angle -= 1;
                            if angle == 0 {
                                if p > arg_start {
                                    args.push((arg_start, p));
                                }
                                close_pos = Some(p);
                                break;
                            }
                        } else if pt.is_punct(">>") {
                            if angle <= 2 {
                                if p > arg_start {
                                    args.push((arg_start, p));
                                }
                                close_pos = Some(p);
                                close_is_shr = angle == 1;
                                break;
                            }
                            angle -= 2;
                        } else if pt.is_punct(",") && angle == 1 {
                            args.push((arg_start, p));
                            arg_start = p + 1;
                        } else if pt.is_punct(";") || pt.kind == PreTokKind::LBrace || pt.kind == PreTokKind::RBrace {
                            break;
                        }
                    }
                    p += 1;
                }

                if let Some(cp) = close_pos {
                    let is_complex_arg = |s: usize, e: usize| -> bool {
                        e > s + 1
                            && (tokens[s].kind == PreTokKind::LParen
                                || tokens[s].is_punct("&")
                                || tokens[s].kind == PreTokKind::LBracket)
                    };
                    let is_hashmap_2arg = (t.text == "HashMap" || t.text == "BTreeMap") && args.len() == 2;
                    let is_vecdeque_1arg = t.text == "VecDeque" && args.len() == 1;
                    let is_bheap_1arg = (t.text == "BinaryHeap" || t.text == "BTreeSet") && args.len() == 1;
                    let has_complex = args.iter().any(|&(s, e)| is_complex_arg(s, e));
                    if has_complex || is_hashmap_2arg || is_vecdeque_1arg || is_bheap_1arg {
                        // Emit `Name` + optional `::` + `<`
                        for tok in &tokens[i..=lt] {
                            out.push(tok.clone());
                        }
                        for (idx, &(s, e)) in args.iter().enumerate() {
                            if idx > 0 {
                                out.push(PreTok::punct(","));
                            }
                            if is_complex_arg(s, e) {
                                let rendered = render_tokens(&tokens[s..e]);
                                let h = crate::bytecode::fnv1a_32(rendered.as_bytes());
                                let alias = format!("__eris_ta_{:08x}", h);
                                if hoisted_seen.insert(alias.clone()) {
                                    hoisted_order.push((alias.clone(), rendered));
                                }
                                out.push(PreTok::ident(&alias));
                            } else {
                                for tok in &tokens[s..e] {
                                    out.push(tok.clone());
                                }
                            }
                        }
                        if is_hashmap_2arg || is_vecdeque_1arg || is_bheap_1arg {
                            // Append hoisted `RefT = &T` (and `RefMutT = &mut T` for HashMap/VecDeque)
                            // matching `Option<&T>` / `Option<&mut T>` alias hashes!
                            let (vs, ve) = if is_hashmap_2arg { args[1] } else { args[0] };
                            let mut ref_toks = vec![PreTok::punct("&")];
                            ref_toks.extend_from_slice(&tokens[vs..ve]);
                            let ref_rendered = render_tokens(&ref_toks);
                            let ref_h = crate::bytecode::fnv1a_32(ref_rendered.as_bytes());
                            let ref_alias = format!("__eris_ta_{:08x}", ref_h);
                            if hoisted_seen.insert(ref_alias.clone()) {
                                hoisted_order.push((ref_alias.clone(), ref_rendered));
                            }
                            out.push(PreTok::punct(","));
                            out.push(PreTok::ident(&ref_alias));
                            if is_hashmap_2arg || is_vecdeque_1arg {
                                let mut mut_toks = vec![PreTok::punct("&"), PreTok::ident("mut")];
                                mut_toks.extend_from_slice(&tokens[vs..ve]);
                                let mut_rendered = render_tokens(&mut_toks);
                                let mut_h = crate::bytecode::fnv1a_32(mut_rendered.as_bytes());
                                let mut_alias = format!("__eris_ta_{:08x}", mut_h);
                                if hoisted_seen.insert(mut_alias.clone()) {
                                    hoisted_order.push((mut_alias.clone(), mut_rendered));
                                }
                                out.push(PreTok::punct(","));
                                out.push(PreTok::ident(&mut_alias));
                            }
                        }
                        if close_is_shr {
                            out.push(PreTok::punct(">>"));
                        } else {
                            out.push(PreTok::punct(">"));
                        }
                        i = cp + 1;
                        continue;
                    }
                }
            }
        }

        out.push(t.clone());
        i += 1;
    }

    let mut decls = String::new();
    for (alias, ty_text) in hoisted_order {
        decls.push_str(&format!("type {} = {};\n", alias, ty_text));
    }
    (out, decls)
}

/// Collect FNV-1a 32-bit hashes of every `struct`/`enum` annotated with `#[derive(...Copy...)]`
/// before attribute stripping removes `#[derive(...)]`, recording both bare names and
/// module-flattened `mod__Name` names so the borrow checker preserves `Copy` semantics.
pub fn collect_derived_copy_type_hashes(tokens: &[PreTok]) -> Vec<u32> {
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    let mut mod_stack: Vec<(String, usize)> = Vec::new();
    let mut brace_depth = 0usize;
    let mut pending_copy = false;
    let mut i = 0usize;
    let n = tokens.len();

    while i < n {
        // Outer attribute `#[ ... ]`
        if tokens[i].is_punct("#") && i + 1 < n && tokens[i + 1].kind == PreTokKind::LBracket {
            let mut j = i + 2;
            let mut depth = 1usize;
            let mut in_derive = false;
            while j < n && depth > 0 {
                match tokens[j].kind {
                    PreTokKind::LBracket => depth += 1,
                    PreTokKind::RBracket => depth -= 1,
                    PreTokKind::Ident if depth == 1 && tokens[j].text == "derive" => in_derive = true,
                    PreTokKind::Ident if in_derive && tokens[j].text == "Copy" => pending_copy = true,
                    _ => {}
                }
                j += 1;
            }
            i = j;
            continue;
        }
        // Inner attribute `#![ ... ]`
        if tokens[i].is_punct("#")
            && i + 2 < n
            && tokens[i + 1].is_punct("!")
            && tokens[i + 2].kind == PreTokKind::LBracket
        {
            let mut j = i + 3;
            let mut depth = 1usize;
            while j < n && depth > 0 {
                match tokens[j].kind {
                    PreTokKind::LBracket => depth += 1,
                    PreTokKind::RBracket => depth -= 1,
                    _ => {}
                }
                j += 1;
            }
            i = j;
            continue;
        }
        if tokens[i].kind == PreTokKind::LBrace {
            brace_depth += 1;
            pending_copy = false;
            i += 1;
            continue;
        }
        if tokens[i].kind == PreTokKind::RBrace {
            brace_depth = brace_depth.saturating_sub(1);
            while let Some(&(_, md)) = mod_stack.last() {
                if brace_depth <= md {
                    mod_stack.pop();
                } else {
                    break;
                }
            }
            pending_copy = false;
            i += 1;
            continue;
        }
        if tokens[i].is_ident("pub") {
            i += 1;
            if i < n && tokens[i].kind == PreTokKind::LParen {
                let mut d = 1usize;
                i += 1;
                while i < n && d > 0 {
                    if tokens[i].kind == PreTokKind::LParen {
                        d += 1;
                    } else if tokens[i].kind == PreTokKind::RParen {
                        d -= 1;
                    }
                    i += 1;
                }
            }
            continue;
        }
        if tokens[i].is_ident("mod")
            && i + 2 < n
            && tokens[i + 1].kind == PreTokKind::Ident
            && tokens[i + 2].kind == PreTokKind::LBrace
        {
            let mname = tokens[i + 1].text.clone();
            mod_stack.push((mname, brace_depth));
            brace_depth += 1;
            pending_copy = false;
            i += 3;
            continue;
        }
        if (tokens[i].is_ident("struct") || tokens[i].is_ident("enum"))
            && i + 1 < n
            && tokens[i + 1].kind == PreTokKind::Ident
        {
            if pending_copy {
                let name = &tokens[i + 1].text;
                let h = fnv1a_32(name.as_bytes());
                if seen.insert(h) {
                    out.push(h);
                }
                if !mod_stack.is_empty() {
                    let mut full = String::new();
                    for (seg, _) in &mod_stack {
                        full.push_str(seg);
                        full.push_str("__");
                    }
                    full.push_str(name);
                    let fh = fnv1a_32(full.as_bytes());
                    if seen.insert(fh) {
                        out.push(fh);
                    }
                }
            }
            pending_copy = false;
            i += 2;
            continue;
        }
        if tokens[i].is_punct(";")
            || tokens[i].is_ident("fn")
            || tokens[i].is_ident("impl")
            || tokens[i].is_ident("trait")
            || tokens[i].is_ident("const")
            || tokens[i].is_ident("static")
            || tokens[i].is_ident("use")
            || tokens[i].is_ident("type")
        {
            pending_copy = false;
        }
        i += 1;
    }
    out
}

/// Run the full Track 3A preprocessing pipeline on a single Rust source string:
/// attribute stripping -> macro expansion -> module flattening & `use` resolution -> lazy prelude injection.

pub(crate) fn infer_let_turbofish(tokens: &[PreTok]) -> Vec<PreTok> {
    let mut out = Vec::with_capacity(tokens.len());
    let n = tokens.len();
    let mut i = 0usize;
    while i < n {
        if tokens[i].is_ident("let") {
            let mut p = i + 1;
            if p < n && tokens[p].is_ident("mut") {
                p += 1;
            }
            if p < n
                && tokens[p].kind == PreTokKind::Ident
                && p + 3 < n
                && tokens[p + 1].is_punct(":")
                && tokens[p + 2].kind == PreTokKind::Ident
                && tokens[p + 3].is_punct("<")
            {
                let ty_name = &tokens[p + 2].text;
                let lt_pos = p + 3;
                let mut depth = 1usize;
                let mut q = lt_pos + 1;
                while q < n && depth > 0 {
                    if tokens[q].is_punct("<") {
                        depth += 1;
                    } else if tokens[q].is_punct(">") {
                        depth -= 1;
                    } else if tokens[q].is_punct(">>") {
                        depth = depth.saturating_sub(2);
                    }
                    if depth > 0 {
                        q += 1;
                    }
                }
                let closed_ok = tokens[q].is_punct(">") || tokens[q].is_punct(">>");
                let extra_gt = tokens[q].is_punct(">>");
                if depth == 0 && q + 4 < n && closed_ok && tokens[q + 1].is_punct("=") {
                    let rhs_start = q + 2;
                    if tokens[rhs_start].kind == PreTokKind::Ident
                        && tokens[rhs_start].text == *ty_name
                        && tokens[rhs_start + 1].is_punct("::")
                        && tokens[rhs_start + 2].kind == PreTokKind::Ident
                    {
                        for t in &tokens[i..=rhs_start] {
                            out.push(t.clone());
                        }
                        out.push(PreTok::punct("::"));
                        out.push(PreTok::punct("<"));
                        for t in &tokens[(lt_pos + 1)..q] {
                            out.push(t.clone());
                        }
                        if extra_gt {
                            out.push(PreTok::punct(">"));
                        }
                        out.push(PreTok::punct(">"));
                        i = rhs_start + 1;
                        continue;
                    }
                    // Also specialize `let [mut] v: Vec<T> = vec![...];` (expanded to `{ let mut __v = Vec::<...>::new(); ... }` or `Vec::<...>::new()`)!
                    if ty_name == "Vec" {
                        let vec_pos = if rhs_start + 3 < n
                            && tokens[rhs_start].is_ident("Vec")
                            && tokens[rhs_start + 1].is_punct("::")
                            && tokens[rhs_start + 2].is_punct("<")
                        {
                            Some(rhs_start)
                        } else if rhs_start + 8 < n
                            && tokens[rhs_start].kind == PreTokKind::LBrace
                            && tokens[rhs_start + 1].is_ident("let")
                            && tokens[rhs_start + 2].is_ident("mut")
                            && tokens[rhs_start + 3].is_ident("__v")
                            && tokens[rhs_start + 4].is_punct("=")
                            && tokens[rhs_start + 5].is_ident("Vec")
                            && tokens[rhs_start + 6].is_punct("::")
                            && tokens[rhs_start + 7].is_punct("<")
                        {
                            Some(rhs_start + 5)
                        } else {
                            None
                        };
                        if let Some(vp) = vec_pos {
                            // Scan balanced `<...>` on the `Vec::<...>` to find its closing `>`
                            let mut close_gt = vp + 3;
                            let mut vd = 1usize;
                            while close_gt < n && vd > 0 {
                                if tokens[close_gt].is_punct("<") {
                                    vd += 1;
                                } else if tokens[close_gt].is_punct(">") {
                                    vd -= 1;
                                    if vd == 0 {
                                        break;
                                    }
                                } else if tokens[close_gt].is_punct(">>") {
                                    if vd <= 2 {
                                        break;
                                    }
                                    vd -= 2;
                                }
                                close_gt += 1;
                            }
                            if close_gt < n && (tokens[close_gt].is_punct(">") || tokens[close_gt].is_punct(">>")) {
                                for t in &tokens[i..=(vp + 2)] {
                                    out.push(t.clone());
                                }
                                for t in &tokens[(lt_pos + 1)..q] {
                                    out.push(t.clone());
                                }
                                if extra_gt {
                                    out.push(PreTok::punct(">"));
                                }
                                if tokens[close_gt].is_punct(">>") {
                                    out.push(PreTok::punct(">"));
                                    i = close_gt + 1;
                                } else {
                                    i = close_gt; // resume at `>`
                                }
                                continue;
                            }
                        }
                    }
                }
            }
        }
        out.push(tokens[i].clone());
        i += 1;
    }
    out
}

/// Build the default-value expression tokens for a field type `ty_toks` inside `#[derive(Default)]`.
fn build_default_expr_tokens(ty_toks: &[PreTok]) -> Option<Vec<PreTok>> {
    if ty_toks.is_empty() {
        return None;
    }
    // Single identifier primitive or user type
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
    // `&str`, `&'static str`, `&[u8]`, `&'static [u8]`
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
    // Fixed array `[ElemTy; N]` -> `[<default(ElemTy)>; N]`
    if ty_toks[0].kind == PreTokKind::LBracket && ty_toks.last().map(|t| t.kind) == Some(PreTokKind::RBracket) {
        let inner = &ty_toks[1..ty_toks.len() - 1];
        let mut depth = 0usize;
        let mut semi_pos = None;
        for (idx, tok) in inner.iter().enumerate() {
            match tok.kind {
                PreTokKind::LBracket | PreTokKind::LParen => depth += 1,
                PreTokKind::RBracket | PreTokKind::RParen => depth = depth.saturating_sub(1),
                _ if depth == 0 && tok.is_punct(";") => {
                    semi_pos = Some(idx);
                    break;
                }
                _ => {}
            }
        }
        let sp = semi_pos?;
        let elem_def = build_default_expr_tokens(&inner[..sp])?;
        let mut out = Vec::new();
        out.push(PreTok::synth(PreTokKind::LBracket, "[".to_string()));
        out.extend(elem_def);
        out.push(PreTok::punct(";"));
        out.extend_from_slice(&inner[sp + 1..]);
        out.push(PreTok::synth(PreTokKind::RBracket, "]".to_string()));
        return Some(out);
    }
    // Unit `()` or tuple `(T0, T1, ...)`
    if ty_toks[0].kind == PreTokKind::LParen && ty_toks.last().map(|t| t.kind) == Some(PreTokKind::RParen) {
        let inner = &ty_toks[1..ty_toks.len() - 1];
        if inner.is_empty() {
            return lex_pre_tokens("()").ok();
        }
        let mut out = Vec::new();
        out.push(PreTok::synth(PreTokKind::LParen, "(".to_string()));
        let mut depth = 0usize;
        let mut angle = 0usize;
        let mut seg_start = 0usize;
        let mut elem_count = 0usize;
        for (idx, tok) in inner.iter().enumerate() {
            match tok.kind {
                PreTokKind::LParen | PreTokKind::LBracket => depth += 1,
                PreTokKind::RParen | PreTokKind::RBracket => depth = depth.saturating_sub(1),
                _ if depth == 0 && tok.is_punct("<") => angle += 1,
                _ if depth == 0 && tok.is_punct(">") => angle = angle.saturating_sub(1),
                _ if depth == 0 && tok.is_punct(">>") => angle = angle.saturating_sub(2),
                _ if depth == 0 && angle == 0 && tok.is_punct(",") => {
                    if idx > seg_start {
                        if elem_count > 0 {
                            out.push(PreTok::punct(","));
                        }
                        out.extend(build_default_expr_tokens(&inner[seg_start..idx])?);
                        elem_count += 1;
                    }
                    seg_start = idx + 1;
                }
                _ => {}
            }
        }
        if seg_start < inner.len() {
            if elem_count > 0 {
                out.push(PreTok::punct(","));
            }
            out.extend(build_default_expr_tokens(&inner[seg_start..])?);
        }
        out.push(PreTok::synth(PreTokKind::RParen, ")".to_string()));
        return Some(out);
    }
    // Path or generic type `Type<Args...>` / `mod::Type` -> `Type::<Args...>::default()`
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
        out.push(PreTok::punct("::"));
        out.push(PreTok::ident("default"));
        out.push(PreTok::synth(PreTokKind::LParen, "(".to_string()));
        out.push(PreTok::synth(PreTokKind::RParen, ")".to_string()));
        return Some(out);
    }
    None
}

/// Synthesize `impl Name { pub fn default() -> Self { ... } }` immediately after any non-generic
/// `struct` annotated with `#[derive(... Default ...)]`, prior to attribute stripping.
pub fn synthesize_derived_defaults(tokens: &[PreTok]) -> Vec<PreTok> {
    let n = tokens.len();
    let mut out = Vec::with_capacity(n + 64);
    let mut pending_default = false;
    let mut i = 0usize;

    while i < n {
        // Outer attribute `#[ ... ]`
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
                    _ => {}
                }
                j += 1;
            }
            out.extend_from_slice(&tokens[start..j]);
            i = j;
            continue;
        }
        // Pass through `pub` / `pub(...)` while preserving `pending_default`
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
        if pending_default && tokens[i].is_ident("struct") && i + 2 < n && tokens[i + 1].kind == PreTokKind::Ident {
            pending_default = false;
            let sname = tokens[i + 1].text.clone();
            // Skip generic structs `struct Foo<T>`
            if tokens[i + 2].is_punct("<") {
                out.push(tokens[i].clone());
                i += 1;
                continue;
            }
            if tokens[i + 2].kind == PreTokKind::LBrace {
                // Named struct: `struct Name { f1: T1, ... }`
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
                // Parse comma-separated fields inside `{ ... }`
                let mut fields: Vec<(String, Vec<PreTok>)> = Vec::new();
                let mut p = 0usize;
                let mut all_ok = true;
                while p < body.len() {
                    // Skip field attributes `#[...]`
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
                    // Skip `pub` / `pub(...)`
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
                    if p >= body.len() {
                        break;
                    }
                    if body[p].kind != PreTokKind::Ident || p + 1 >= body.len() || !body[p + 1].is_punct(":") {
                        all_ok = false;
                        break;
                    }
                    let fname = body[p].text.clone();
                    p += 2; // consume `fname :`
                    let ty_start = p;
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
                    if let Some(def_expr) = build_default_expr_tokens(&body[ty_start..p]) {
                        fields.push((fname, def_expr));
                    } else {
                        all_ok = false;
                        break;
                    }
                    if p < body.len() && body[p].is_punct(",") {
                        p += 1;
                    }
                }
                if all_ok {
                    if let Ok(hdr) = lex_pre_tokens(&format!("impl {} {{ pub fn default() -> Self {{ Self {{", sname)) {
                        out.extend(hdr);
                        for (idx, (fname, expr)) in fields.into_iter().enumerate() {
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
                i = j;
                continue;
            } else if tokens[i + 2].kind == PreTokKind::LParen {
                // Tuple struct: `struct Name(T0, T1);`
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
                let body = &tokens[i + 3..close_paren];
                out.extend_from_slice(&tokens[i..j]);
                let mut elems: Vec<Vec<PreTok>> = Vec::new();
                let mut p = 0usize;
                let mut all_ok = true;
                while p < body.len() {
                    if body[p].is_ident("pub") {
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
                    if p >= body.len() {
                        break;
                    }
                    let ty_start = p;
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
                    if let Some(def_expr) = build_default_expr_tokens(&body[ty_start..p]) {
                        elems.push(def_expr);
                    } else {
                        all_ok = false;
                        break;
                    }
                    if p < body.len() && body[p].is_punct(",") {
                        p += 1;
                    }
                }
                if all_ok {
                    if let Ok(hdr) = lex_pre_tokens(&format!("impl {} {{ pub fn default() -> Self {{ Self(", sname)) {
                        out.extend(hdr);
                        for (idx, expr) in elems.into_iter().enumerate() {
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
                i = j;
                continue;
            } else if tokens[i + 2].is_punct(";") {
                // Unit struct: `struct Name;`
                out.extend_from_slice(&tokens[i..i + 3]);
                if let Ok(impl_toks) =
                    lex_pre_tokens(&format!("impl {} {{ pub fn default() -> Self {{ Self }} }}", sname))
                {
                    out.extend(impl_toks);
                }
                i += 3;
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
        }
        out.push(tokens[i].clone());
        i += 1;
    }
    out
}

/// Rewrite `let (a, b) [: T] = match|if|loop|{...};` and `let Struct { ... } = match|if|loop|{...};`
/// into `let __eris_dt_N [: T] = <ctrl-expr>; let <pat> = __eris_dt_N;` so `frontend.metal`
/// lowers the control-flow expression via its standard `let tmp = <ctrl>` path first!
pub(crate) fn desugar_destructured_let_ctrl(tokens: &[PreTok], uid: &mut usize) -> Vec<PreTok> {
    let mut out = Vec::with_capacity(tokens.len());
    let n = tokens.len();
    let mut i = 0usize;
    while i < n {
        if tokens[i].kind == PreTokKind::LBrace {
            let end = skip_balanced_group(tokens, i);
            out.push(tokens[i].clone());
            out.extend(desugar_destructured_let_ctrl(&tokens[i + 1..end - 1], uid));
            out.push(tokens[end - 1].clone());
            i = end;
            continue;
        }
        let prev_is_ctrl = i > 0 && (tokens[i - 1].is_ident("if") || tokens[i - 1].is_ident("while"));
        if !prev_is_ctrl
            && tokens[i].is_ident("let")
            && i + 3 < n
            && (tokens[i + 1].kind == PreTokKind::LParen
                || (tokens[i + 1].kind == PreTokKind::Ident
                    && (tokens[i + 2].kind == PreTokKind::LBrace || tokens[i + 2].kind == PreTokKind::LParen)))
        {
            let st_end = find_stmt_end(tokens, i);
            if st_end < n && tokens[st_end].is_punct(";") {
                let stmt = &tokens[i..st_end];
                let (colon_pos, eq_pos) = find_let_colon_eq(stmt);
                if let Some(ep) = eq_pos
                    && ep + 1 < stmt.len()
                {
                    let rhs = &stmt[ep + 1..];
                    let is_ctrl_rhs = rhs[0].is_ident("match")
                        || rhs[0].is_ident("if")
                        || rhs[0].is_ident("loop")
                        || rhs[0].kind == PreTokKind::LBrace
                        || (rhs.len() >= 3 && rhs[0].is_punct("'") && rhs[2].is_punct(":"));
                    if is_ctrl_rhs {
                        let tmp = format!("__eris_dt_{}", *uid);
                        *uid += 1;
                        let pat_end = colon_pos.unwrap_or(ep);
                        let pat = &stmt[1..pat_end];
                        let ty_annot = colon_pos.map(|cp| &stmt[cp..ep]);
                        let new_rhs = desugar_destructured_let_ctrl(rhs, uid);
                        out.push(PreTok::ident("let"));
                        out.push(PreTok::ident(&tmp));
                        if let Some(ta) = ty_annot {
                            out.extend_from_slice(ta);
                        }
                        out.push(PreTok::punct("="));
                        out.extend(new_rhs);
                        out.push(PreTok::punct(";"));
                        out.push(PreTok::ident("let"));
                        out.extend_from_slice(pat);
                        out.push(PreTok::punct("="));
                        out.push(PreTok::ident(&tmp));
                        out.push(PreTok::punct(";"));
                        i = st_end + 1;
                        continue;
                    }
                }
            }
        }
        out.push(tokens[i].clone());
        i += 1;
    }
    out
}
