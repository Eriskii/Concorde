//! Dynamic `proc_macro::bridge::ApiTags` wire-to-canonical opcode table generation (`server/abi.rs`), adapting the
//! proc-macro host server seamlessly across rustc 1.99 stable, 1.100+ nightly, and future sysroot layouts.

use std::path::Path;

/// Canonical bridge method names in the 1.99.1 `with_api!` order (`pm/server/methods.rs` IDs `0..=31`).
const CANON_BRIDGE_METHODS: &[&str] = &[
    "injected_env_var",
    "track_env_var",
    "track_path",
    "literal_from_str",
    "emit_diagnostic",
    "ts_drop",
    "ts_clone",
    "ts_is_empty",
    "ts_expand_expr",
    "ts_from_str",
    "ts_to_string",
    "ts_from_token_tree",
    "ts_concat_trees",
    "ts_concat_streams",
    "ts_into_trees",
    "span_debug",
    "span_parent",
    "span_source",
    "span_byte_range",
    "span_start",
    "span_end",
    "span_line",
    "span_column",
    "span_file",
    "span_local_file",
    "span_join",
    "span_subspan",
    "span_resolved_at",
    "span_source_text",
    "span_save_span",
    "span_recover_proc_macro_span",
    "symbol_normalize_and_validate_ident",
];

/// Extracts the ordered `fn <name>(` method list inside `macro_rules! with_api { ... }` from a sysroot's
/// `library/proc_macro/src/bridge/mod.rs`, stripping `//` and nested `/* ... */` comments first so doc-comment
/// examples above the macro are ignored.
pub(super) fn parse_bridge_api_methods(src: &str) -> Vec<String> {
    let b = src.as_bytes();
    let n = b.len();
    let mut clean = Vec::with_capacity(n);
    let mut i = 0;
    while i < n {
        if i + 1 < n && b[i] == b'/' && b[i + 1] == b'/' {
            while i < n && b[i] != b'\n' {
                clean.push(b' ');
                i += 1;
            }
        } else if i + 1 < n && b[i] == b'/' && b[i + 1] == b'*' {
            let mut depth = 1usize;
            clean.extend_from_slice(b"  ");
            i += 2;
            while i < n && depth > 0 {
                if i + 1 < n && b[i] == b'/' && b[i + 1] == b'*' {
                    depth += 1;
                    clean.extend_from_slice(b"  ");
                    i += 2;
                } else if i + 1 < n && b[i] == b'*' && b[i + 1] == b'/' {
                    depth -= 1;
                    clean.extend_from_slice(b"  ");
                    i += 2;
                } else {
                    clean.push(b' ');
                    i += 1;
                }
            }
        } else {
            clean.push(b[i]);
            i += 1;
        }
    }
    let s = String::from_utf8_lossy(&clean);
    let cb = s.as_bytes();
    let is_id = |c: u8| c.is_ascii_alphanumeric() || c == b'_';
    let mut pos = 0;
    let body_start = loop {
        let Some(rel) = s[pos..].find("macro_rules!") else { return Vec::new() };
        let at = pos + rel;
        let after_mr = at + "macro_rules!".len();
        if at == 0 || !is_id(cb[at - 1]) {
            let mut p = after_mr;
            while p < cb.len() && cb[p].is_ascii_whitespace() {
                p += 1;
            }
            let id_start = p;
            while p < cb.len() && is_id(cb[p]) {
                p += 1;
            }
            if &s[id_start..p] == "with_api" {
                while p < cb.len() && cb[p].is_ascii_whitespace() {
                    p += 1;
                }
                if cb.get(p) == Some(&b'{') {
                    break p;
                }
            }
        }
        pos = after_mr;
    };
    let mut depth = 0usize;
    let mut body_end = body_start;
    for (off, &ch) in cb[body_start..].iter().enumerate() {
        match ch {
            b'{' => depth += 1,
            b'}' => {
                depth -= 1;
                if depth == 0 {
                    body_end = body_start + off;
                    break;
                }
            }
            _ => {}
        }
    }
    let body = &cb[body_start..body_end];
    let mut methods = Vec::new();
    let mut k = 0;
    while k < body.len() {
        if is_id(body[k]) {
            let start = k;
            while k < body.len() && is_id(body[k]) {
                k += 1;
            }
            if &body[start..k] == b"fn" {
                let mut p = k;
                while p < body.len() && body[p].is_ascii_whitespace() {
                    p += 1;
                }
                let name_start = p;
                while p < body.len() && is_id(body[p]) {
                    p += 1;
                }
                let mut q = p;
                while q < body.len() && body[q].is_ascii_whitespace() {
                    q += 1;
                }
                if name_start < p && body.get(q) == Some(&b'(') {
                    methods.push(String::from_utf8_lossy(&body[name_start..p]).into_owned());
                    k = q;
                }
            }
        } else {
            k += 1;
        }
    }
    methods
}

/// Maps wire `ApiTags` indices (order of `with_api!` in the active sysroot) to canonical IDs (`0..=31`, or `u8::MAX`
/// for unknown methods). Falls back to the 1.99.1 layout (`0..32`) when `methods` is empty.
pub(super) fn wire_to_canon(methods: &[String]) -> Vec<u8> {
    if methods.is_empty() {
        return (0..CANON_BRIDGE_METHODS.len() as u8).collect();
    }
    methods
        .iter()
        .map(|name| CANON_BRIDGE_METHODS.iter().position(|&c| c == name).map_or(u8::MAX, |idx| idx as u8))
        .collect()
}

/// Renders `server/abi.rs` for the active sysroot's `proc_macro::bridge::ApiTags` wire layout.
pub(super) fn render_bridge_abi(methods: &[String]) -> String {
    let table = wire_to_canon(methods);
    let mut s = String::from(
        "//! Generated from the active sysroot's `library/proc_macro/src/bridge/mod.rs` (`with_api!`).\n\
         pub const WIRE_TO_CANON: &[u8] = &[",
    );
    for (i, v) in table.iter().enumerate() {
        if i > 0 {
            s.push_str(", ");
        }
        s.push_str(&v.to_string());
    }
    s.push_str("];\n");
    s
}

/// Reads `<sysroot>/lib/rustlib/src/rust/library/proc_macro/src/bridge/mod.rs` and generates `server/abi.rs`.
pub(super) fn generate_bridge_abi(sysroot: Option<&str>) -> String {
    let methods = crate::sysroot::library_paths(sysroot)
        .ok()
        .and_then(|(lib_dir, _)| {
            std::fs::read_to_string(Path::new(&lib_dir).join("proc_macro/src/bridge/mod.rs")).ok()
        })
        .map(|src| parse_bridge_api_methods(&src))
        .unwrap_or_default();
    render_bridge_abi(&methods)
}
