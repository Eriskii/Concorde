//! Lexical scope tracking and module-qualified path/item rewriting.

use std::collections::HashSet;

use super::{
    DefItemKind, ModuleNode, RawModuleItem, ResolvedTarget, is_rust_keyword_or_prim, is_std_root_name, scan_item_end,
};
use crate::modules::pretok::{Delim, PreTok, PreTokKind, skip_balanced_group};

pub(crate) fn emit_module_recursive(mod_id: usize, arena: &[ModuleNode], out: &mut Vec<PreTok>) -> Result<(), String> {
    let node = &arena[mod_id];
    for item in &node.raw_items {
        let rewritten = rewrite_module_item(mod_id, item, arena)?;
        out.extend(rewritten);
    }
    for &child_id in &node.child_order {
        emit_module_recursive(child_id, arena, out)?;
    }
    Ok(())
}

/// Resolve a `::`-separated path starting at `tokens[i]` inside `mod_id`.
/// Returns `Some((replacement_tokens, next_index))` if the path prefix resolved to a module/item.
fn try_resolve_qualified_path(
    tokens: &[PreTok],
    start: usize,
    mod_id: usize,
    arena: &[ModuleNode],
) -> Result<Option<(Vec<PreTok>, usize)>, String> {
    let n = tokens.len();
    let mut p = start;
    let mut leading_cc = false;
    if p < n && tokens[p].is_punct("::") {
        leading_cc = true;
        p += 1;
    }

    // Collect `seg0 :: seg1 :: ...` (stopping before `::<` or non-ident)
    if p >= n || tokens[p].kind != PreTokKind::Ident {
        return Ok(None);
    }
    let mut seg_names: Vec<&str> = vec![tokens[p].text.as_str()];
    let mut seg_end_indices: Vec<usize> = vec![p + 1];
    p += 1;

    while p + 1 < n && tokens[p].is_punct("::") && tokens[p + 1].kind == PreTokKind::Ident {
        seg_names.push(tokens[p + 1].text.as_str());
        seg_end_indices.push(p + 2);
        p += 2;
    }

    if seg_names.len() < 2 && !leading_cc {
        return Ok(None);
    }

    // Handle `std::...::Option` / `core::...::Result` / `alloc::...::Vec` / `std::collections::HashMap` / `std::mem::swap`
    if !leading_cc
        && is_std_root_name(seg_names[0])
        && !arena[0].submodules.contains_key(seg_names[0])
        && !arena[mod_id].submodules.contains_key(seg_names[0])
    {
        if seg_names.len() >= 3 && seg_names[seg_names.len() - 2] == "mem" {
            let last = *seg_names.last().unwrap();
            if last == "swap" {
                return Ok(Some((vec![PreTok::ident("__eris_mem_swap")], *seg_end_indices.last().unwrap())));
            }
            if last == "replace" {
                return Ok(Some((vec![PreTok::ident("__eris_mem_replace")], *seg_end_indices.last().unwrap())));
            }
            if last == "take" {
                return Ok(Some((vec![PreTok::ident("__eris_mem_take")], *seg_end_indices.last().unwrap())));
            }
            if last == "drop" {
                return Ok(Some((vec![PreTok::ident("__eris_mem_drop")], *seg_end_indices.last().unwrap())));
            }
        }
        if seg_names.len() >= 4
            && seg_names[seg_names.len() - 3] == "f64"
            && seg_names[seg_names.len() - 2] == "consts"
            && let Some(lit) = super::f64_const_lit(seg_names.last().unwrap())
        {
            return Ok(Some((vec![PreTok::synth(PreTokKind::Int, lit.to_string())], *seg_end_indices.last().unwrap())));
        }
        if seg_names.len() >= 3 && seg_names[seg_names.len() - 2] == "cmp" {
            let last = *seg_names.last().unwrap();
            if matches!(last, "min" | "max" | "min_by" | "max_by" | "min_by_key" | "max_by_key") {
                return Ok(Some((
                    vec![PreTok::ident(format!("__eris_cmp_{}", last))],
                    *seg_end_indices.last().unwrap(),
                )));
            }
        }
        if seg_names.len() >= 3 && seg_names[seg_names.len() - 2] == "iter" {
            let last = *seg_names.last().unwrap();
            if matches!(last, "once" | "repeat" | "repeat_n" | "empty" | "successors" | "from_fn") {
                return Ok(Some((
                    vec![PreTok::ident(format!("__eris_iter_{}", last))],
                    *seg_end_indices.last().unwrap(),
                )));
            }
        }
        if seg_names.len() >= 3
            && seg_names[seg_names.len() - 2] == "num"
            && matches!(*seg_names.last().unwrap(), "ParseIntError" | "ParseFloatError")
        {
            return Ok(Some((vec![PreTok::ident("i64")], *seg_end_indices.last().unwrap())));
        }
        for (k, &seg) in seg_names.iter().enumerate() {
            if matches!(
                seg,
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
            ) {
                return Ok(Some((vec![PreTok::ident(seg)], seg_end_indices[k])));
            }
        }
        return Ok(None);
    }

    // Handle `use std::iter; iter::{once, repeat, repeat_n, empty, successors, from_fn}`
    if !leading_cc
        && seg_names.len() == 2
        && seg_names[0] == "iter"
        && matches!(seg_names[1], "once" | "repeat" | "repeat_n" | "empty" | "successors" | "from_fn")
        && !arena[mod_id].submodules.contains_key("iter")
        && !arena[0].submodules.contains_key("iter")
    {
        return Ok(Some((vec![PreTok::ident(format!("__eris_iter_{}", seg_names[1]))], seg_end_indices[1])));
    }
    // Handle `use std::cmp; cmp::{min, max, min_by, max_by, min_by_key, max_by_key}`
    if !leading_cc
        && seg_names.len() == 2
        && seg_names[0] == "cmp"
        && matches!(seg_names[1], "min" | "max" | "min_by" | "max_by" | "min_by_key" | "max_by_key")
        && !arena[mod_id].submodules.contains_key("cmp")
        && !arena[0].submodules.contains_key("cmp")
    {
        return Ok(Some((vec![PreTok::ident(format!("__eris_cmp_{}", seg_names[1]))], seg_end_indices[1])));
    }
    // Handle `use std::mem; mem::{swap, replace, take, drop}`
    if !leading_cc
        && seg_names.len() == 2
        && seg_names[0] == "mem"
        && matches!(seg_names[1], "swap" | "replace" | "take" | "drop")
        && !arena[mod_id].submodules.contains_key("mem")
        && !arena[0].submodules.contains_key("mem")
    {
        return Ok(Some((vec![PreTok::ident(format!("__eris_mem_{}", seg_names[1]))], seg_end_indices[1])));
    }
    // Handle `use std::f64::consts; consts::PI`
    if !leading_cc
        && seg_names.len() == 2
        && seg_names[0] == "consts"
        && !arena[mod_id].submodules.contains_key("consts")
        && !arena[0].submodules.contains_key("consts")
        && let Some(lit) = super::f64_const_lit(seg_names[1])
    {
        return Ok(Some((vec![PreTok::synth(PreTokKind::Int, lit.to_string())], seg_end_indices[1])));
    }

    let mut cur_mod: Option<usize> = None;
    let mut idx = 0usize;

    if leading_cc {
        cur_mod = Some(0);
    } else if seg_names[0] == "crate" {
        cur_mod = Some(0);
        idx = 1;
    } else if seg_names[0] == "self" {
        cur_mod = Some(mod_id);
        idx = 1;
    } else if seg_names[0] == "super" {
        let mut cm = mod_id;
        while idx < seg_names.len() && seg_names[idx] == "super" {
            let Some(parent) = arena[cm].parent else {
                return Err("`super::` goes past crate root in path expression".to_string());
            };
            cm = parent;
            idx += 1;
        }
        cur_mod = Some(cm);
    } else if let Some(&child) = arena[mod_id].submodules.get(seg_names[0]) {
        cur_mod = Some(child);
        idx = 1;
    } else if let Some(ResolvedTarget::Module(target)) = arena[mod_id].imports.get(seg_names[0]) {
        cur_mod = Some(*target);
        idx = 1;
    } else if arena[mod_id].items.contains_key(seg_names[0]) {
        // Local type/enum in this module followed by `::Variant` or `::assoc_fn`!
        let mangled = arena[mod_id].mangle_name(seg_names[0]);
        return Ok(Some((vec![PreTok::ident(mangled)], seg_end_indices[0])));
    } else if let Some(ResolvedTarget::Item { mangled, .. }) = arena[mod_id].imports.get(seg_names[0]) {
        // Imported type/enum followed by `::Variant` or `::assoc_fn`!
        return Ok(Some((vec![PreTok::ident(mangled)], seg_end_indices[0])));
    } else if let Some(&root_child) = arena[0].submodules.get(seg_names[0]) {
        // Fallback to top-level crate module (e.g. `math::add` called from another module).
        cur_mod = Some(root_child);
        idx = 1;
    }

    let Some(mut cm) = cur_mod else {
        return Ok(None);
    };

    // Walk segments inside module `cm`; stop as soon as we hit an ITEM (preserving trailing `::Variant` / `::new`).
    while idx < seg_names.len() {
        let seg = seg_names[idx];
        if let Some(&child) = arena[cm].submodules.get(seg) {
            cm = child;
            idx += 1;
            continue;
        }
        if let Some(ResolvedTarget::Module(target)) = arena[cm].imports.get(seg) {
            cm = *target;
            idx += 1;
            continue;
        }
        if arena[cm].items.contains_key(seg) {
            let mangled = arena[cm].mangle_name(seg);
            return Ok(Some((vec![PreTok::ident(mangled)], seg_end_indices[idx])));
        }
        if let Some(target) = arena[cm].imports.get(seg) {
            return match target {
                ResolvedTarget::Item { mangled, .. } => Ok(Some((vec![PreTok::ident(mangled)], seg_end_indices[idx]))),
                ResolvedTarget::TypeMember { mangled_type, member } => Ok(Some((
                    vec![PreTok::ident(mangled_type), PreTok::punct("::"), PreTok::ident(member)],
                    seg_end_indices[idx],
                ))),
                ResolvedTarget::Module(_) => Ok(None),
            };
        }
        break;
    }

    Ok(None)
}

fn resolve_unqualified_ident(name: &str, mod_id: usize, arena: &[ModuleNode]) -> Option<Vec<PreTok>> {
    if is_rust_keyword_or_prim(name) {
        return None;
    }
    if arena[mod_id].items.contains_key(name) {
        let mangled = arena[mod_id].mangle_name(name);
        if mangled != name {
            return Some(vec![PreTok::ident(mangled)]);
        }
        return None;
    }
    match arena[mod_id].imports.get(name) {
        Some(ResolvedTarget::Item { mangled, .. }) if mangled != name => {
            if mangled.as_bytes().first().is_some_and(|b| b.is_ascii_digit()) {
                Some(vec![PreTok::synth(PreTokKind::Int, mangled.clone())])
            } else {
                Some(vec![PreTok::ident(mangled)])
            }
        }
        Some(ResolvedTarget::TypeMember { mangled_type, member }) => {
            Some(vec![PreTok::ident(mangled_type), PreTok::punct("::"), PreTok::ident(member)])
        }
        _ => None,
    }
}

struct ScopeStack {
    frames: Vec<HashSet<String>>,
}

impl ScopeStack {
    fn new() -> Self {
        Self { frames: vec![HashSet::new()] }
    }

    fn push_frame(&mut self) {
        self.frames.push(HashSet::new());
    }

    fn pop_frame(&mut self) {
        if self.frames.len() > 1 {
            self.frames.pop();
        }
    }

    fn bind(&mut self, name: &str) {
        if name != "_" && !is_rust_keyword_or_prim(name) {
            if let Some(top) = self.frames.last_mut() {
                top.insert(name.to_string());
            }
        }
    }

    fn is_shadowed(&self, name: &str) -> bool {
        self.frames.iter().any(|f| f.contains(name))
    }
}

/// Extract generic type parameter names from `<T, U: Trait, 'a>` starting at `<`, returning index after `>`.
fn extract_generic_params(tokens: &[PreTok], lt_pos: usize, scopes: &mut ScopeStack) -> usize {
    let n = tokens.len();
    if lt_pos >= n || !tokens[lt_pos].is_punct("<") {
        return lt_pos;
    }
    let mut depth = 1usize;
    let mut expect_param = true;
    let mut p = lt_pos + 1;
    while p < n && depth > 0 {
        if tokens[p].is_punct("<") {
            depth += 1;
            expect_param = false;
        } else if tokens[p].is_punct(">") {
            depth -= 1;
        } else if tokens[p].is_punct(">>") {
            depth = depth.saturating_sub(2);
        } else if depth == 1 {
            if tokens[p].is_punct(",") {
                expect_param = true;
            } else if tokens[p].kind == PreTokKind::Ident && expect_param {
                scopes.bind(&tokens[p].text);
                expect_param = false;
            } else {
                expect_param = false;
            }
        }
        p += 1;
    }
    p
}

/// Extract function parameter names from `(...)` starting at `(` and bind them in `scopes`.
fn extract_fn_param_names(tokens: &[PreTok], lparen_pos: usize, scopes: &mut ScopeStack) {
    let end = skip_balanced_group(tokens, lparen_pos);
    let mut p = lparen_pos + 1;
    let limit = end.saturating_sub(1);
    while p < limit {
        // Skip `& ['a] [mut]`
        while p < limit
            && (tokens[p].is_punct("&") || tokens[p].kind == PreTokKind::Lifetime || tokens[p].is_ident("mut"))
        {
            p += 1;
        }
        if p < limit && tokens[p].kind == PreTokKind::Ident {
            if !tokens[p].is_ident("self") {
                scopes.bind(&tokens[p].text);
            }
            p += 1;
        }
        // Skip `: Type` until depth-0 `,`
        while p < limit && !tokens[p].is_punct(",") {
            if Delim::from_open(tokens[p].kind).is_some() {
                p = skip_balanced_group(tokens, p);
            } else if tokens[p].is_punct("<") {
                let mut ang = 1usize;
                p += 1;
                while p < limit && ang > 0 {
                    if tokens[p].is_punct("<") {
                        ang += 1;
                    } else if tokens[p].is_punct(">") {
                        ang -= 1;
                    } else if tokens[p].is_punct(">>") {
                        ang = ang.saturating_sub(2);
                    }
                    p += 1;
                }
            } else {
                p += 1;
            }
        }
        if p < limit && tokens[p].is_punct(",") {
            p += 1;
        }
    }
}

fn rewrite_module_item(mod_id: usize, item: &RawModuleItem, arena: &[ModuleNode]) -> Result<Vec<PreTok>, String> {
    let toks = &item.tokens;
    let n = toks.len();
    let mut out = Vec::with_capacity(n);
    let mut scopes = ScopeStack::new();
    let mut i = 0usize;

    // Preserve optional `pub`
    if i < n && toks[i].is_ident("pub") {
        out.push(toks[i].clone());
        i += 1;
    }

    match item.kind {
        DefItemKind::Fn => {
            // `fn <mangled_name> [<T>] (params) [-> Ret] [where ...] { body }`
            if i < n && toks[i].is_ident("fn") {
                out.push(toks[i].clone());
                i += 1;
            }
            if i < n && toks[i].kind == PreTokKind::Ident {
                out.push(PreTok::ident(arena[mod_id].mangle_name(&toks[i].text)));
                i += 1;
            }
            if i < n && toks[i].is_punct("<") {
                let after = extract_generic_params(toks, i, &mut scopes);
                out.extend_from_slice(&toks[i..after]);
                i = after;
            }
            if i < n && toks[i].kind == PreTokKind::LParen {
                extract_fn_param_names(toks, i, &mut scopes);
            }
            rewrite_code_slice(&toks[i..], mod_id, arena, &mut scopes, &mut out)?;
        }
        DefItemKind::Struct => {
            // `struct <mangled_name> [<T>] { [pub] field: Ty, ... }` or `(...);` or `;`
            if i < n && toks[i].is_ident("struct") {
                out.push(toks[i].clone());
                i += 1;
            }
            if i < n && toks[i].kind == PreTokKind::Ident {
                out.push(PreTok::ident(arena[mod_id].mangle_name(&toks[i].text)));
                i += 1;
            }
            if i < n && toks[i].is_punct("<") {
                let after = extract_generic_params(toks, i, &mut scopes);
                out.extend_from_slice(&toks[i..after]);
                i = after;
            }
            rewrite_code_slice(&toks[i..], mod_id, arena, &mut scopes, &mut out)?;
        }
        DefItemKind::Enum => {
            // `enum <mangled_name> [<T>] { Variant1, Variant2(Ty1, Ty2), ... }`
            if i < n && toks[i].is_ident("enum") {
                out.push(toks[i].clone());
                i += 1;
            }
            if i < n && toks[i].kind == PreTokKind::Ident {
                out.push(PreTok::ident(arena[mod_id].mangle_name(&toks[i].text)));
                i += 1;
            }
            if i < n && toks[i].is_punct("<") {
                let after = extract_generic_params(toks, i, &mut scopes);
                out.extend_from_slice(&toks[i..after]);
                i = after;
            }
            // Emit up to `{`
            while i < n && toks[i].kind != PreTokKind::LBrace {
                out.push(toks[i].clone());
                i += 1;
            }
            if i < n && toks[i].kind == PreTokKind::LBrace {
                out.push(toks[i].clone());
                i += 1;
                // Inside enum body: variant names MUST stay unmangled, payload types inside `(...)` ARE rewritten!
                while i < n && toks[i].kind != PreTokKind::RBrace {
                    if toks[i].kind == PreTokKind::Ident {
                        // Variant name verbatim
                        out.push(toks[i].clone());
                        i += 1;
                    }
                    if i < n && toks[i].kind == PreTokKind::LParen {
                        let end = skip_balanced_group(toks, i);
                        out.push(toks[i].clone());
                        rewrite_code_slice(&toks[i + 1..end.saturating_sub(1)], mod_id, arena, &mut scopes, &mut out)?;
                        out.push(toks[end - 1].clone());
                        i = end;
                    } else if i < n && toks[i].kind == PreTokKind::LBrace {
                        let end = skip_balanced_group(toks, i);
                        rewrite_code_slice(&toks[i..end], mod_id, arena, &mut scopes, &mut out)?;
                        i = end;
                    }
                    if i < n && toks[i].is_punct(",") {
                        out.push(toks[i].clone());
                        i += 1;
                    } else if i < n && toks[i].kind != PreTokKind::RBrace {
                        out.push(toks[i].clone());
                        i += 1;
                    }
                }
                if i < n && toks[i].kind == PreTokKind::RBrace {
                    out.push(toks[i].clone());
                }
            }
        }
        DefItemKind::Const | DefItemKind::Type => {
            if i < n {
                out.push(toks[i].clone()); // `const` or `type`
                i += 1;
            }
            if i < n && toks[i].kind == PreTokKind::Ident {
                out.push(PreTok::ident(arena[mod_id].mangle_name(&toks[i].text)));
                i += 1;
            }
            if i < n && toks[i].is_punct("<") {
                let after = extract_generic_params(toks, i, &mut scopes);
                out.extend_from_slice(&toks[i..after]);
                i = after;
            }
            rewrite_code_slice(&toks[i..], mod_id, arena, &mut scopes, &mut out)?;
        }
        DefItemKind::Impl => {
            if i < n && toks[i].is_ident("impl") {
                out.push(toks[i].clone());
                i += 1;
                if i < n && toks[i].is_punct("<") {
                    let after = extract_generic_params(toks, i, &mut scopes);
                    out.extend_from_slice(&toks[i..after]);
                    i = after;
                }
                // Rewrite impl target header up to opening `{`
                let body_pos = (i..n).find(|&k| toks[k].kind == PreTokKind::LBrace).unwrap_or(n);
                rewrite_code_slice(&toks[i..body_pos], mod_id, arena, &mut scopes, &mut out)?;
                if body_pos < n {
                    out.push(toks[body_pos].clone()); // `{`
                    let body_end = skip_balanced_group(toks, body_pos);
                    let mut p = body_pos + 1;
                    let limit = body_end.saturating_sub(1);
                    while p < limit {
                        if toks[p].is_ident("pub") {
                            out.push(toks[p].clone());
                            p += 1;
                        }
                        if p < limit && toks[p].is_ident("fn") {
                            let fn_end = scan_item_end(&toks[..limit], p);
                            scopes.push_frame();
                            // Keep method name UNMANGLED!
                            out.push(toks[p].clone()); // `fn`
                            let mut q = p + 1;
                            if q < fn_end && toks[q].kind == PreTokKind::Ident {
                                out.push(toks[q].clone()); // raw method name
                                q += 1;
                            }
                            if q < fn_end && toks[q].is_punct("<") {
                                let after = extract_generic_params(&toks[..fn_end], q, &mut scopes);
                                out.extend_from_slice(&toks[q..after]);
                                q = after;
                            }
                            if q < fn_end && toks[q].kind == PreTokKind::LParen {
                                extract_fn_param_names(&toks[..fn_end], q, &mut scopes);
                            }
                            rewrite_code_slice(&toks[q..fn_end], mod_id, arena, &mut scopes, &mut out)?;
                            scopes.pop_frame();
                            p = fn_end;
                        } else {
                            // Other impl item (e.g. associated const)
                            let end = scan_item_end(&toks[..limit], p);
                            rewrite_code_slice(&toks[p..end], mod_id, arena, &mut scopes, &mut out)?;
                            p = end;
                        }
                    }
                    if body_end > 0 && body_end <= n {
                        out.push(toks[body_end - 1].clone()); // `}`
                    }
                }
            } else {
                rewrite_code_slice(&toks[i..], mod_id, arena, &mut scopes, &mut out)?;
            }
        }
    }

    Ok(out)
}

/// Rewrite expressions, statements, and type signatures inside `tokens` under `mod_id` with lexical
/// shadowing tracking (`scopes`).
fn rewrite_code_slice(
    tokens: &[PreTok],
    mod_id: usize,
    arena: &[ModuleNode],
    scopes: &mut ScopeStack,
    out: &mut Vec<PreTok>,
) -> Result<(), String> {
    let n = tokens.len();
    let mut i = 0usize;
    let mut pending_for_var: Option<String> = None;

    while i < n {
        let tok = &tokens[i];

        if tok.kind == PreTokKind::LBrace {
            scopes.push_frame();
            if let Some(fv) = pending_for_var.take() {
                scopes.bind(&fv);
            }
            out.push(tok.clone());
            i += 1;
            continue;
        }
        if tok.kind == PreTokKind::RBrace {
            scopes.pop_frame();
            out.push(tok.clone());
            i += 1;
            continue;
        }

        // Track `let [mut] ident` local binding so subsequent uses in this block shadow module items.
        if tok.is_ident("let") {
            out.push(tok.clone());
            i += 1;
            if i < n && tokens[i].is_ident("mut") {
                out.push(tokens[i].clone());
                i += 1;
            }
            if i < n && tokens[i].kind == PreTokKind::Ident {
                scopes.bind(&tokens[i].text);
                out.push(tokens[i].clone());
                i += 1;
            }
            continue;
        }

        // Track `for ident in ... { ... }` loop variable binding.
        if tok.is_ident("for") && i + 2 < n && tokens[i + 1].kind == PreTokKind::Ident && tokens[i + 2].is_ident("in") {
            pending_for_var = Some(tokens[i + 1].text.clone());
            out.push(tok.clone());
            out.push(tokens[i + 1].clone());
            out.push(tokens[i + 2].clone());
            i += 3;
            continue;
        }

        // Track `match scrut { pat => arm, ... }` arm bindings cleanly.
        if tok.is_ident("match") {
            out.push(tok.clone());
            i += 1;
            let brace_pos = (i..n).find(|&k| tokens[k].kind == PreTokKind::LBrace).unwrap_or(n);
            rewrite_code_slice(&tokens[i..brace_pos], mod_id, arena, scopes, out)?;
            if brace_pos < n {
                let match_end = skip_balanced_group(tokens, brace_pos);
                out.push(tokens[brace_pos].clone()); // `{`
                rewrite_match_arms(&tokens[brace_pos + 1..match_end.saturating_sub(1)], mod_id, arena, scopes, out)?;
                out.push(tokens[match_end - 1].clone()); // `}`
                i = match_end;
            } else {
                i = n;
            }
            continue;
        }

        let prev_is_dot = i > 0 && tokens[i - 1].is_punct(".");
        let prev_is_cc = i > 0 && tokens[i - 1].is_punct("::");

        // Qualified path: `a::b::c`, `crate::foo::bar`, `super::f`, `self::f`, `::a::b`, `foo::Enum::Var`
        if !prev_is_dot
            && !prev_is_cc
            && (tok.is_punct("::") || (tok.kind == PreTokKind::Ident && i + 1 < n && tokens[i + 1].is_punct("::")))
        {
            if let Some((repl, next_i)) = try_resolve_qualified_path(tokens, i, mod_id, arena)? {
                out.extend(repl);
                i = next_i;
                continue;
            }
        }

        // Unqualified identifier reference
        if tok.kind == PreTokKind::Ident && !prev_is_dot && !prev_is_cc {
            // Never rewrite field/param/binding names before single `:` (e.g. `S { x: 1 }`, `fn f(x: i64)`).
            let before_single_colon = i + 1 < n && tokens[i + 1].is_punct(":");
            if !before_single_colon && !scopes.is_shadowed(&tok.text) {
                if let Some(repl) = resolve_unqualified_ident(&tok.text, mod_id, arena) {
                    out.extend(repl);
                    i += 1;
                    continue;
                }
            }
        }

        out.push(tok.clone());
        i += 1;
    }

    Ok(())
}

fn rewrite_match_arms(
    arms_toks: &[PreTok],
    mod_id: usize,
    arena: &[ModuleNode],
    scopes: &mut ScopeStack,
    out: &mut Vec<PreTok>,
) -> Result<(), String> {
    let n = arms_toks.len();
    let mut i = 0usize;

    while i < n {
        // Find `=>` for this arm at nesting depth 0.
        let mut arrow_pos = i;
        while arrow_pos < n && !arms_toks[arrow_pos].is_punct("=>") {
            if Delim::from_open(arms_toks[arrow_pos].kind).is_some() {
                arrow_pos = skip_balanced_group(arms_toks, arrow_pos);
            } else {
                arrow_pos += 1;
            }
        }
        if arrow_pos >= n {
            rewrite_code_slice(&arms_toks[i..], mod_id, arena, scopes, out)?;
            break;
        }

        let pat = &arms_toks[i..arrow_pos];
        scopes.push_frame();

        // Rewrite pattern (e.g. `foo::Shape::Circle(r)` -> `foo__Shape::Circle(r)`) and bind pattern vars!
        rewrite_match_pattern(pat, mod_id, arena, scopes, out)?;
        out.push(arms_toks[arrow_pos].clone()); // `=>`

        let body_start = arrow_pos + 1;
        if body_start < n && arms_toks[body_start].kind == PreTokKind::LBrace {
            let body_end = skip_balanced_group(arms_toks, body_start);
            rewrite_code_slice(&arms_toks[body_start..body_end], mod_id, arena, scopes, out)?;
            scopes.pop_frame();
            i = body_end;
            if i < n && arms_toks[i].is_punct(",") {
                out.push(arms_toks[i].clone());
                i += 1;
            }
        } else {
            let mut arm_end = body_start;
            while arm_end < n && !arms_toks[arm_end].is_punct(",") {
                if Delim::from_open(arms_toks[arm_end].kind).is_some() {
                    arm_end = skip_balanced_group(arms_toks, arm_end);
                } else {
                    arm_end += 1;
                }
            }
            rewrite_code_slice(&arms_toks[body_start..arm_end], mod_id, arena, scopes, out)?;
            scopes.pop_frame();
            if arm_end < n && arms_toks[arm_end].is_punct(",") {
                out.push(arms_toks[arm_end].clone());
                i = arm_end + 1;
            } else {
                i = arm_end;
            }
        }
    }

    Ok(())
}

fn rewrite_match_pattern(
    pat: &[PreTok],
    mod_id: usize,
    arena: &[ModuleNode],
    scopes: &mut ScopeStack,
    out: &mut Vec<PreTok>,
) -> Result<(), String> {
    let n = pat.len();
    let mut i = 0usize;
    while i < n {
        // Bindings inside enum payload tuple `Enum::Variant(mut a, b, _)`
        if pat[i].kind == PreTokKind::LParen {
            let end = skip_balanced_group(pat, i);
            out.push(pat[i].clone());
            let mut q = i + 1;
            let lim = end.saturating_sub(1);
            while q < lim {
                if pat[q].is_ident("mut") {
                    out.push(pat[q].clone());
                    q += 1;
                }
                if q < lim && pat[q].kind == PreTokKind::Ident {
                    scopes.bind(&pat[q].text);
                    out.push(pat[q].clone());
                    q += 1;
                } else if q < lim {
                    out.push(pat[q].clone());
                    q += 1;
                }
            }
            out.push(pat[end - 1].clone());
            i = end;
            continue;
        }

        // Qualified enum variant pattern `foo::Shape::Circle` or `Option::<i64>::Some`
        if pat[i].is_punct("::") || (pat[i].kind == PreTokKind::Ident && i + 1 < n && pat[i + 1].is_punct("::")) {
            if let Some((repl, next_i)) = try_resolve_qualified_path(pat, i, mod_id, arena)? {
                out.extend(repl);
                i = next_i;
                continue;
            }
        }

        // Single bare identifier pattern: const / imported variant / catch-all binding
        if pat[i].kind == PreTokKind::Ident && (i == 0 || !pat[i - 1].is_punct("::")) {
            let name = &pat[i].text;
            let is_const_or_variant = matches!(arena[mod_id].items.get(name), Some(DefItemKind::Const))
                || matches!(
                    arena[mod_id].imports.get(name),
                    Some(
                        ResolvedTarget::Item { kind: Some(DefItemKind::Const), .. } | ResolvedTarget::TypeMember { .. }
                    )
                );
            if is_const_or_variant {
                if let Some(repl) = resolve_unqualified_ident(name, mod_id, arena) {
                    out.extend(repl);
                    i += 1;
                    continue;
                }
            } else if !is_rust_keyword_or_prim(name) {
                // Catch-all variable binding `other => ...`
                scopes.bind(name);
            }
        }

        out.push(pat[i].clone());
        i += 1;
    }
    Ok(())
}
