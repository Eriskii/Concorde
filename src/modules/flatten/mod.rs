//! Module tree parsing, `use` import resolution, and visibility flattening (`flatten_modules`).

mod rewrite;

use std::collections::HashMap;

use super::pretok::{
    Delim, PreTok, PreTokKind, lex_pre_tokens, render_tokens, skip_balanced_group, split_top_level_commas,
    strip_attributes,
};
use rewrite::emit_module_recursive;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DefItemKind {
    Fn,
    Struct,
    Enum,
    Const,
    Type,
    Impl,
}

#[derive(Clone, Debug)]
pub(crate) struct UseDecl {
    leading_colon_colon: bool,
    segments: Vec<String>,
    pub(super) alias: Option<String>,
    pub(super) is_glob: bool,
    pub(super) is_pub: bool,
}

#[derive(Clone, Debug)]
pub(crate) enum ResolvedTarget {
    Module(usize),
    Item { mangled: String, kind: Option<DefItemKind> },
    TypeMember { mangled_type: String, member: String },
}

#[derive(Clone, Debug)]
pub(crate) struct RawModuleItem {
    kind: DefItemKind,
    name: Option<String>,
    pub(super) tokens: Vec<PreTok>,
}

pub(crate) struct ModuleNode {
    pub(super) path: Vec<String>,
    pub(super) parent: Option<usize>,
    pub(super) submodules: HashMap<String, usize>,
    pub(super) child_order: Vec<usize>,
    pub(super) items: HashMap<String, DefItemKind>,
    use_decls: Vec<UseDecl>,
    pub(super) imports: HashMap<String, ResolvedTarget>,
    pub(super) raw_items: Vec<RawModuleItem>,
}

impl ModuleNode {
    fn new(path: Vec<String>, parent: Option<usize>) -> Self {
        Self {
            path,
            parent,
            submodules: HashMap::new(),
            child_order: Vec::new(),
            items: HashMap::new(),
            use_decls: Vec::new(),
            imports: HashMap::new(),
            raw_items: Vec::new(),
        }
    }

    fn mangle_name(&self, name: &str) -> String {
        if self.path.is_empty() { name.to_string() } else { format!("{}__{}", self.path.join("__"), name) }
    }
}

/// Flatten all `mod { ... }` blocks and resolve all `use` statements and qualified paths in `src`.
pub fn flatten_modules(src: &str) -> Result<String, String> {
    let toks = lex_pre_tokens(src)?;
    let toks = strip_attributes(&toks);
    let flattened = flatten_module_tokens(&toks)?;
    Ok(render_tokens(&flattened))
}

pub(crate) fn flatten_module_tokens(tokens: &[PreTok]) -> Result<Vec<PreTok>, String> {
    // Fast path: if no `mod` or `use` keyword and no `crate`/`super`/`self::` paths exist, normalize `pub(...)` only.
    let has_mod_or_use = tokens.iter().any(|t| {
        t.kind == PreTokKind::Ident
            && matches!(t.text.as_str(), "mod" | "use" | "crate" | "super" | "std" | "core" | "alloc")
    });
    if !has_mod_or_use {
        return Ok(normalize_pub_vis(tokens));
    }

    let mut arena = vec![ModuleNode::new(Vec::new(), None)];
    parse_module_body(tokens, 0, &mut arena)?;

    // Resolve `use` bindings to fixpoint (handles re-exports `pub use ...` across arbitrary order).
    resolve_all_uses(&mut arena)?;

    // Emit flattened & rewritten items from root and all submodules in deterministic declaration order.
    let mut out = Vec::with_capacity(tokens.len());
    emit_module_recursive(0, &arena, &mut out)?;
    Ok(out)
}

/// Normalize `pub(crate)` / `pub(super)` / `pub(in ...)` to plain `pub` so `frontend.metal` parses cleanly.
fn normalize_pub_vis(tokens: &[PreTok]) -> Vec<PreTok> {
    let mut out = Vec::with_capacity(tokens.len());
    let mut i = 0usize;
    while i < tokens.len() {
        if tokens[i].is_ident("pub") && i + 1 < tokens.len() && tokens[i + 1].kind == PreTokKind::LParen {
            out.push(tokens[i].clone());
            i = skip_balanced_group(tokens, i + 1);
            continue;
        }
        out.push(tokens[i].clone());
        i += 1;
    }
    out
}

pub(crate) fn skip_pub_prefix(tokens: &[PreTok], i: usize) -> (usize, bool) {
    if i < tokens.len() && tokens[i].is_ident("pub") {
        let mut next = i + 1;
        if next < tokens.len() && tokens[next].kind == PreTokKind::LParen {
            next = skip_balanced_group(tokens, next);
        }
        (next, true)
    } else {
        (i, false)
    }
}

fn parse_module_body(tokens: &[PreTok], mod_id: usize, arena: &mut Vec<ModuleNode>) -> Result<(), String> {
    let n = tokens.len();
    let mut i = 0usize;

    while i < n {
        if tokens[i].is_punct(";") {
            i += 1;
            continue;
        }

        let item_start = i;
        let (kw_pos, is_pub) = skip_pub_prefix(tokens, i);
        if kw_pos >= n {
            break;
        }

        // 1. Nested inline module: `[pub] mod name { ... }`
        if tokens[kw_pos].is_ident("mod") && kw_pos + 2 < n && tokens[kw_pos + 1].kind == PreTokKind::Ident {
            let child_name = tokens[kw_pos + 1].text.clone();
            if tokens[kw_pos + 2].kind == PreTokKind::LBrace {
                let grp_end = skip_balanced_group(tokens, kw_pos + 2);
                let child_id = if let Some(&existing) = arena[mod_id].submodules.get(&child_name) {
                    existing
                } else {
                    let mut child_path = arena[mod_id].path.clone();
                    child_path.push(child_name.clone());
                    let id = arena.len();
                    arena.push(ModuleNode::new(child_path, Some(mod_id)));
                    arena[mod_id].submodules.insert(child_name, id);
                    arena[mod_id].child_order.push(id);
                    id
                };
                let body = &tokens[kw_pos + 3..grp_end.saturating_sub(1)];
                parse_module_body(body, child_id, arena)?;
                i = grp_end;
                continue;
            }
            if tokens[kw_pos + 2].is_punct(";") {
                return Err(format!(
                    "unresolved external `mod {};` declaration (use `preprocess_crate` / `load_crate_from_file` for multi-file crates)",
                    child_name
                ));
            }
        }

        // 2. Import statement: `[pub] use <tree>;`
        if tokens[kw_pos].is_ident("use") {
            let mut end = kw_pos + 1;
            while end < n && !tokens[end].is_punct(";") {
                if Delim::from_open(tokens[end].kind).is_some() {
                    end = skip_balanced_group(tokens, end);
                } else {
                    end += 1;
                }
            }
            let tree_toks = &tokens[kw_pos + 1..end];
            let mut parsed = Vec::new();
            parse_use_tree(tree_toks, false, &[], is_pub, &mut parsed)?;
            arena[mod_id].use_decls.extend(parsed);
            i = if end < n { end + 1 } else { n };
            continue;
        }

        // 3. Regular top-level item: `fn`, `struct`, `enum`, `const`, `type`, `impl`
        let kind = if tokens[kw_pos].is_ident("fn") {
            DefItemKind::Fn
        } else if tokens[kw_pos].is_ident("struct") {
            DefItemKind::Struct
        } else if tokens[kw_pos].is_ident("enum") {
            DefItemKind::Enum
        } else if tokens[kw_pos].is_ident("const") || tokens[kw_pos].is_ident("static") {
            DefItemKind::Const
        } else if tokens[kw_pos].is_ident("type") {
            DefItemKind::Type
        } else if tokens[kw_pos].is_ident("impl") {
            DefItemKind::Impl
        } else {
            // Unknown top-level token (e.g., `trait` or stray item): consume cleanly to `{...}` or `;`.
            let end = scan_item_end(tokens, kw_pos);
            arena[mod_id].raw_items.push(RawModuleItem {
                kind: DefItemKind::Impl,
                name: None,
                tokens: normalize_pub_vis(&tokens[item_start..end]),
            });
            i = end;
            continue;
        };

        let end = scan_item_end(tokens, kw_pos);
        let name = if kind != DefItemKind::Impl && kw_pos + 1 < end && tokens[kw_pos + 1].kind == PreTokKind::Ident {
            let nm = tokens[kw_pos + 1].text.clone();
            arena[mod_id].items.insert(nm.clone(), kind);
            Some(nm)
        } else {
            None
        };

        arena[mod_id].raw_items.push(RawModuleItem { kind, name, tokens: normalize_pub_vis(&tokens[item_start..end]) });
        i = end;
    }

    Ok(())
}

pub(crate) fn scan_item_end(tokens: &[PreTok], start: usize) -> usize {
    let n = tokens.len();
    let mut p = start;
    while p < n {
        if tokens[p].kind == PreTokKind::LBrace {
            return skip_balanced_group(tokens, p);
        }
        if tokens[p].is_punct(";") {
            return p + 1;
        }
        if matches!(tokens[p].kind, PreTokKind::LParen | PreTokKind::LBracket) {
            p = skip_balanced_group(tokens, p);
        } else {
            p += 1;
        }
    }
    n
}

fn parse_use_tree(
    toks: &[PreTok],
    mut leading_cc: bool,
    prefix: &[String],
    is_pub: bool,
    out: &mut Vec<UseDecl>,
) -> Result<(), String> {
    if toks.is_empty() {
        return Ok(());
    }
    let mut i = 0usize;
    if prefix.is_empty() && toks[i].is_punct("::") {
        leading_cc = true;
        i += 1;
    }

    let mut segs = prefix.to_vec();
    while i < toks.len() {
        if toks[i].kind == PreTokKind::LBrace {
            let grp_end = skip_balanced_group(toks, i);
            let inner = &toks[i + 1..grp_end.saturating_sub(1)];
            for sub in split_top_level_commas(inner) {
                parse_use_tree(&sub, leading_cc, &segs, is_pub, out)?;
            }
            return Ok(());
        }
        if toks[i].is_punct("*") {
            out.push(UseDecl { leading_colon_colon: leading_cc, segments: segs, alias: None, is_glob: true, is_pub });
            return Ok(());
        }
        if toks[i].kind == PreTokKind::Ident {
            segs.push(toks[i].text.clone());
            i += 1;
            if i < toks.len() && toks[i].is_punct("::") {
                i += 1;
                continue;
            }
            if i + 1 < toks.len() && toks[i].is_ident("as") && toks[i + 1].kind == PreTokKind::Ident {
                let alias = toks[i + 1].text.clone();
                out.push(UseDecl {
                    leading_colon_colon: leading_cc,
                    segments: segs,
                    alias: Some(alias),
                    is_glob: false,
                    is_pub,
                });
                return Ok(());
            }
            out.push(UseDecl { leading_colon_colon: leading_cc, segments: segs, alias: None, is_glob: false, is_pub });
            return Ok(());
        }
        return Err(format!("unexpected token `{}` in `use` declaration", toks[i].text));
    }

    Ok(())
}

pub(crate) fn is_std_root_name(name: &str) -> bool {
    matches!(name, "std" | "core" | "alloc")
}

pub(super) const F64_CONSTS: &[(&str, &str)] = &[
    ("PI", "3.14159265358979323846264338327950288"),
    ("TAU", "6.28318530717958647692528676655900577"),
    ("E", "2.71828182845904523536028747135266250"),
    ("FRAC_PI_2", "1.57079632679489661923132169163975144"),
    ("FRAC_PI_3", "1.04719755119659774615421446109316763"),
    ("FRAC_PI_4", "0.785398163397448309615660845819875721"),
    ("FRAC_PI_6", "0.52359877559829887307710723054658381"),
    ("FRAC_PI_8", "0.39269908169872415480783042290993786"),
    ("FRAC_1_PI", "0.318309886183790671537767526745028724"),
    ("FRAC_2_PI", "0.636619772367581343075535053490057448"),
    ("FRAC_2_SQRT_PI", "1.12837916709551257389615890312154517"),
    ("SQRT_2", "1.41421356237309504880168872420969808"),
    ("FRAC_1_SQRT_2", "0.707106781186547524400844362104849039"),
    ("LN_2", "0.693147180559945309417232121458176565"),
    ("LN_10", "2.30258509299404568401799145468436421"),
    ("LOG2_E", "1.44269504088896340735992468100189214"),
    ("LOG10_E", "0.434294481903251827651128918916605082"),
    ("LOG2_10", "3.321928094887362347870319429489390175864"),
    ("LOG10_2", "0.301029995663981195213738894724493027"),
];

pub(super) fn f64_const_lit(name: &str) -> Option<&'static str> {
    F64_CONSTS.iter().find(|&&(k, _)| k == name).map(|&(_, v)| v)
}

fn resolve_use_decl(
    mod_id: usize,
    decl: &UseDecl,
    arena: &[ModuleNode],
) -> Result<Vec<(String, ResolvedTarget)>, String> {
    let segs = &decl.segments;
    if segs.is_empty() {
        return Ok(Vec::new());
    }

    // Standard library / core / alloc imports (when no user module shadows them).
    if !decl.leading_colon_colon
        && is_std_root_name(&segs[0])
        && !arena[0].submodules.contains_key(&segs[0])
        && !arena[mod_id].submodules.contains_key(&segs[0])
    {
        if decl.is_glob {
            if segs.len() >= 3 && segs[segs.len() - 2] == "f64" && segs[segs.len() - 1] == "consts" {
                return Ok(F64_CONSTS
                    .iter()
                    .map(|&(k, v)| (k.to_string(), ResolvedTarget::Item { mangled: v.to_string(), kind: None }))
                    .collect());
            }
            return Ok(Vec::new());
        }
        let last = segs.last().unwrap().clone();
        let bind_name = decl.alias.clone().unwrap_or_else(|| last.clone());
        if segs.len() >= 4
            && segs[segs.len() - 2] == "Ordering"
            && matches!(last.as_str(), "Less" | "Equal" | "Greater")
        {
            return Ok(vec![(
                bind_name,
                ResolvedTarget::TypeMember { mangled_type: "Ordering".to_string(), member: last },
            )]);
        }
        if segs.len() >= 4
            && segs[segs.len() - 3] == "f64"
            && segs[segs.len() - 2] == "consts"
            && let Some(lit) = f64_const_lit(&last)
        {
            return Ok(vec![(bind_name, ResolvedTarget::Item { mangled: lit.to_string(), kind: None })]);
        }
        let mangled = if segs.len() >= 3 && segs[segs.len() - 2] == "mem" && last == "swap" {
            "__eris_mem_swap".to_string()
        } else if segs.len() >= 3 && segs[segs.len() - 2] == "mem" && last == "replace" {
            "__eris_mem_replace".to_string()
        } else if segs.len() >= 3 && segs[segs.len() - 2] == "mem" && last == "take" {
            "__eris_mem_take".to_string()
        } else if segs.len() >= 3 && segs[segs.len() - 2] == "mem" && last == "drop" {
            "__eris_mem_drop".to_string()
        } else if segs.len() >= 3 && segs[segs.len() - 2] == "cmp" && last == "min" {
            "__eris_cmp_min".to_string()
        } else if segs.len() >= 3 && segs[segs.len() - 2] == "cmp" && last == "max" {
            "__eris_cmp_max".to_string()
        } else if segs.len() >= 3
            && segs[segs.len() - 2] == "iter"
            && matches!(last.as_str(), "once" | "repeat" | "empty" | "successors" | "from_fn")
        {
            format!("__eris_iter_{}", last)
        } else if segs.len() >= 3
            && segs[segs.len() - 2] == "num"
            && (last == "ParseIntError" || last == "ParseFloatError")
        {
            "i64".to_string()
        } else {
            last
        };
        return Ok(vec![(bind_name, ResolvedTarget::Item { mangled, kind: None })]);
    }

    // Determine starting module & segment cursor.
    let mut cur_mod = mod_id;
    let mut idx = 0usize;
    if decl.leading_colon_colon {
        cur_mod = 0;
    } else if segs[0] == "crate" {
        cur_mod = 0;
        idx = 1;
    } else if segs[0] == "self" {
        cur_mod = mod_id;
        idx = 1;
    } else if segs[0] == "super" {
        while idx < segs.len() && segs[idx] == "super" {
            let Some(parent) = arena[cur_mod].parent else {
                return Err("`super::` goes past crate root in `use` statement".to_string());
            };
            cur_mod = parent;
            idx += 1;
        }
    } else {
        // Rust 2018+: check current module first, then fall back to crate root.
        let first = &segs[0];
        let in_cur = arena[mod_id].submodules.contains_key(first)
            || arena[mod_id].items.contains_key(first)
            || arena[mod_id].imports.contains_key(first);
        if !in_cur {
            cur_mod = 0;
        }
    }

    // Handle `use foo::*;`
    if decl.is_glob {
        for seg in &segs[idx..] {
            if let Some(&child) = arena[cur_mod].submodules.get(seg) {
                cur_mod = child;
            } else if let Some(ResolvedTarget::Module(target)) = arena[cur_mod].imports.get(seg) {
                cur_mod = *target;
            } else {
                return Ok(Vec::new());
            }
        }
        let mut results = Vec::new();
        for (name, &kind) in &arena[cur_mod].items {
            results.push((
                name.clone(),
                ResolvedTarget::Item { mangled: arena[cur_mod].mangle_name(name), kind: Some(kind) },
            ));
        }
        for (name, &child) in &arena[cur_mod].submodules {
            results.push((name.clone(), ResolvedTarget::Module(child)));
        }
        for (name, target) in &arena[cur_mod].imports {
            results.push((name.clone(), target.clone()));
        }
        return Ok(results);
    }

    // Walk intermediate segments.
    let last_idx = segs.len().saturating_sub(1);
    while idx < last_idx {
        let seg = &segs[idx];
        if let Some(&child) = arena[cur_mod].submodules.get(seg) {
            cur_mod = child;
            idx += 1;
            continue;
        }
        if let Some(ResolvedTarget::Module(target)) = arena[cur_mod].imports.get(seg) {
            cur_mod = *target;
            idx += 1;
            continue;
        }
        // Enum variant / associated item import: `use foo::Color::Red;`
        if idx + 1 == last_idx {
            let member = segs[last_idx].clone();
            let bind_name = decl.alias.clone().unwrap_or_else(|| member.clone());
            if arena[cur_mod].items.contains_key(seg) {
                return Ok(vec![(
                    bind_name,
                    ResolvedTarget::TypeMember { mangled_type: arena[cur_mod].mangle_name(seg), member },
                )]);
            }
            if let Some(ResolvedTarget::Item { mangled, .. }) = arena[cur_mod].imports.get(seg) {
                return Ok(vec![(bind_name, ResolvedTarget::TypeMember { mangled_type: mangled.clone(), member })]);
            }
        }
        return Ok(Vec::new());
    }

    if idx >= segs.len() {
        // e.g., `use super;` or `use crate;`
        let bind_name =
            decl.alias.clone().or_else(|| arena[cur_mod].path.last().cloned()).unwrap_or_else(|| "crate".to_string());
        return Ok(vec![(bind_name, ResolvedTarget::Module(cur_mod))]);
    }

    let leaf = &segs[last_idx];
    if leaf == "self" {
        let mod_name = arena[cur_mod].path.last().cloned().unwrap_or_else(|| "self".to_string());
        let bind_name = decl.alias.clone().unwrap_or(mod_name);
        return Ok(vec![(bind_name, ResolvedTarget::Module(cur_mod))]);
    }

    let bind_name = decl.alias.clone().unwrap_or_else(|| leaf.clone());
    if let Some(&kind) = arena[cur_mod].items.get(leaf) {
        return Ok(vec![(
            bind_name,
            ResolvedTarget::Item { mangled: arena[cur_mod].mangle_name(leaf), kind: Some(kind) },
        )]);
    }
    if let Some(&child) = arena[cur_mod].submodules.get(leaf) {
        return Ok(vec![(bind_name, ResolvedTarget::Module(child))]);
    }
    if let Some(target) = arena[cur_mod].imports.get(leaf) {
        return Ok(vec![(bind_name, target.clone())]);
    }

    Ok(Vec::new())
}

fn resolve_all_uses(arena: &mut [ModuleNode]) -> Result<(), String> {
    for _pass in 0..8 {
        let mut progress = false;
        for mod_id in 0..arena.len() {
            let decls = arena[mod_id].use_decls.clone();
            for decl in &decls {
                let resolved = resolve_use_decl(mod_id, decl, arena)?;
                for (name, target) in resolved {
                    if !arena[mod_id].imports.contains_key(&name) {
                        arena[mod_id].imports.insert(name, target);
                        progress = true;
                    }
                }
            }
        }
        if !progress {
            break;
        }
    }
    Ok(())
}

pub(crate) fn is_rust_keyword_or_prim(name: &str) -> bool {
    matches!(
        name,
        "fn" | "let"
            | "mut"
            | "if"
            | "else"
            | "while"
            | "loop"
            | "break"
            | "continue"
            | "return"
            | "true"
            | "false"
            | "pub"
            | "struct"
            | "enum"
            | "match"
            | "impl"
            | "trait"
            | "const"
            | "static"
            | "for"
            | "in"
            | "as"
            | "self"
            | "Self"
            | "type"
            | "mod"
            | "use"
            | "where"
            | "ref"
            | "_"
            | "i64"
            | "u64"
            | "i32"
            | "u32"
            | "isize"
            | "usize"
            | "bool"
            | "str"
            | "crate"
            | "super"
    )
}
