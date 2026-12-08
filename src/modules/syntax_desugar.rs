//! Pre-frontend syntax normalization: generic alias hoisting, `#[derive(Copy, Default)]`,
//! `let` turbofish inference, and destructured control-flow `let` bindings.

use std::collections::HashSet;

use super::pretok::{PreTok, PreTokKind, find_let_colon_eq, find_stmt_end, render_tokens, skip_balanced_group};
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
                let mut last_arg_needs_gt = false;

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
                                last_arg_needs_gt = angle == 2;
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
                    let arg_slice_toks = |idx: usize, s: usize, e: usize| -> Vec<PreTok> {
                        let mut v = tokens[s..e].to_vec();
                        if last_arg_needs_gt && idx + 1 == args.len() {
                            v.push(PreTok::punct(">"));
                        }
                        v
                    };
                    let is_complex_arg = |s: usize, e: usize| -> bool {
                        e > s + 1
                            && (tokens[s].kind == PreTokKind::LParen
                                || tokens[s].is_punct("&")
                                || tokens[s].kind == PreTokKind::LBracket
                                || (t.text == "Option" && tokens[s].is_ident("Option") && tokens[s + 1].is_punct("<")))
                    };
                    let is_hashmap_2arg = (t.text == "HashMap" || t.text == "BTreeMap") && args.len() == 2;
                    let is_vecdeque_1arg = t.text == "VecDeque" && args.len() == 1;
                    let is_bheap_1arg =
                        (t.text == "BinaryHeap" || t.text == "BTreeSet" || t.text == "HashSet") && args.len() == 1;
                    let has_complex = args.iter().any(|&(s, e)| is_complex_arg(s, e));
                    if has_complex || is_hashmap_2arg || is_vecdeque_1arg || is_bheap_1arg {
                        let mut intern_alias = |toks: &[PreTok]| -> PreTok {
                            let rendered = render_tokens(toks);
                            let alias = format!("__eris_ta_{:08x}", crate::bytecode::fnv1a_32(rendered.as_bytes()));
                            if hoisted_seen.insert(alias.clone()) {
                                hoisted_order.push((alias.clone(), rendered));
                            }
                            PreTok::ident(&alias)
                        };
                        for tok in &tokens[i..=lt] {
                            out.push(tok.clone());
                        }
                        for (idx, &(s, e)) in args.iter().enumerate() {
                            if idx > 0 {
                                out.push(PreTok::punct(","));
                            }
                            let atoks = arg_slice_toks(idx, s, e);
                            if is_complex_arg(s, e) {
                                out.push(intern_alias(&atoks));
                            } else {
                                out.extend(atoks);
                            }
                        }
                        if is_hashmap_2arg || is_vecdeque_1arg || is_bheap_1arg {
                            let v_idx = if is_hashmap_2arg { 1 } else { 0 };
                            let (vs, ve) = args[v_idx];
                            let vtoks = arg_slice_toks(v_idx, vs, ve);
                            let mut ref_toks = vec![PreTok::punct("&")];
                            ref_toks.extend(vtoks.iter().cloned());
                            out.push(PreTok::punct(","));
                            out.push(intern_alias(&ref_toks));
                            if is_hashmap_2arg || is_vecdeque_1arg {
                                let mut mut_toks = vec![PreTok::punct("&"), PreTok::ident("mut")];
                                mut_toks.extend(vtoks);
                                out.push(PreTok::punct(","));
                                out.push(intern_alias(&mut_toks));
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

/// Normalize `const fn` / `pub const fn` / `pub(crate) const fn` declarations to `fn`
/// (preserving `const NAME: T = ...;` items and `*const T` raw pointer types untouched).
pub(crate) fn strip_const_fn_qualifiers(tokens: &[PreTok]) -> Vec<PreTok> {
    let n = tokens.len();
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        if tokens[i].is_ident("const")
            && i + 1 < n
            && tokens[i + 1].is_ident("fn")
            && (i == 0 || !tokens[i - 1].is_punct("*"))
        {
            continue;
        }
        out.push(tokens[i].clone());
    }
    out
}
