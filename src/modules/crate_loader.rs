//! Multi-file Rust 2018 crate loader (`mod foo;` -> inline `mod foo { ... }`) with file spans.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

use super::pretok::{PreTokKind, lex_pre_tokens, skip_balanced_group};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FileSpan {
    pub file_path: PathBuf,
    pub byte_start: usize,
    pub byte_end: usize,
}

/// Human-readable diagnostic location (`file:line:col`, 1-based line and column).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SourceLocation {
    pub file_path: PathBuf,
    pub line: usize,
    pub col: usize,
}

impl std::fmt::Display for SourceLocation {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}:{}:{}", self.file_path.display(), self.line, self.col)
    }
}

/// Result of recursively loading a multi-file Rust crate from an entry `.rs` file.
#[derive(Clone, Debug)]
pub struct LoadedCrate {
    pub entry_file: PathBuf,
    pub source: String,
    pub spans: Vec<FileSpan>,
    pub files_loaded: Vec<PathBuf>,
    span_orig_offsets: Vec<usize>,
    file_sources: HashMap<PathBuf, String>,
}

impl LoadedCrate {
    /// Map a byte offset in `self.source` back to its exact original `(file_path, line, col)`.
    pub fn resolve_offset(&self, byte_offset: usize) -> Option<SourceLocation> {
        let clamped = byte_offset.min(self.source.len());
        let mut chosen_idx: Option<usize> = None;
        for (i, sp) in self.spans.iter().enumerate() {
            if clamped >= sp.byte_start && clamped < sp.byte_end {
                chosen_idx = Some(i);
                break;
            }
            if clamped == sp.byte_end && sp.byte_start < sp.byte_end {
                chosen_idx = Some(i);
            }
        }
        let idx = chosen_idx?;
        let sp = &self.spans[idx];
        let orig_off = self.span_orig_offsets[idx] + clamped.saturating_sub(sp.byte_start);
        let content = self.file_sources.get(&sp.file_path)?;
        let (line, col) = offset_to_line_col(content.as_bytes(), orig_off);
        Some(SourceLocation { file_path: sp.file_path.clone(), line, col })
    }

    /// Format a byte offset as `"path:line:col"` (falling back to `"<unknown>:1:1"`).
    pub fn format_location(&self, byte_offset: usize) -> String {
        match self.resolve_offset(byte_offset) {
            Some(loc) => loc.to_string(),
            None => format!("{}:1:1", self.entry_file.display()),
        }
    }
}

/// Combined result of `preprocess_crate`: final flattened Rust source plus original crate spans
/// and FNV-1a hashes of `#[derive(...Copy...)]` types discovered prior to attribute stripping.
#[derive(Clone, Debug)]
pub struct PreprocessedCrate {
    pub source: String,
    pub loaded: LoadedCrate,
    pub copy_type_hashes: Vec<u32>,
}

impl PreprocessedCrate {
    pub fn spans(&self) -> &[FileSpan] {
        &self.loaded.spans
    }

    pub fn resolve_offset(&self, byte_offset: usize) -> Option<SourceLocation> {
        self.loaded.resolve_offset(byte_offset)
    }
}

fn offset_to_line_col(bytes: &[u8], offset: usize) -> (usize, usize) {
    let end = offset.min(bytes.len());
    let mut line = 1usize;
    let mut col = 1usize;
    for &b in &bytes[..end] {
        if b == b'\n' {
            line += 1;
            col = 1;
        } else {
            col += 1;
        }
    }
    (line, col)
}

/// Recursively load a Rust crate starting from `entry` (e.g., `src/main.rs` or `src/lib.rs`),
/// expanding all external `mod foo;` / `pub mod foo;` declarations into inline `mod foo { ... }`
/// blocks while recording exact `FileSpan`s for diagnostics.
pub fn load_crate_from_file(entry: &Path) -> Result<LoadedCrate, String> {
    let mut state = LoaderState {
        out: String::new(),
        spans: Vec::new(),
        span_orig_offsets: Vec::new(),
        files_loaded: Vec::new(),
        file_sources: HashMap::new(),
        visiting: HashSet::new(),
    };
    load_file_recursive(entry, true, &mut state)?;
    Ok(LoadedCrate {
        entry_file: entry.to_path_buf(),
        source: state.out,
        spans: state.spans,
        files_loaded: state.files_loaded,
        span_orig_offsets: state.span_orig_offsets,
        file_sources: state.file_sources,
    })
}

struct LoaderState {
    out: String,
    spans: Vec<FileSpan>,
    span_orig_offsets: Vec<usize>,
    files_loaded: Vec<PathBuf>,
    file_sources: HashMap<PathBuf, String>,
    visiting: HashSet<PathBuf>,
}

impl LoaderState {
    fn push_slice(&mut self, file: &Path, text: &str, orig_offset: usize) {
        if text.is_empty() {
            return;
        }
        let byte_start = self.out.len();
        self.out.push_str(text);
        let byte_end = self.out.len();
        self.spans.push(FileSpan { file_path: file.to_path_buf(), byte_start, byte_end });
        self.span_orig_offsets.push(orig_offset);
    }
}

/// Determine the directory where child `mod foo;` files live for `cur_file` and any enclosing
/// inline `mod a { mod b { ... } }` stack.
fn module_search_dir(cur_file: &Path, is_root: bool, inline_mod_stack: &[String]) -> PathBuf {
    let parent = cur_file.parent().unwrap_or_else(|| Path::new("."));
    let file_name = cur_file.file_name().and_then(|s| s.to_str()).unwrap_or("");
    let mut dir = if is_root || file_name == "mod.rs" || file_name == "main.rs" || file_name == "lib.rs" {
        parent.to_path_buf()
    } else if let Some(stem) = cur_file.file_stem() {
        parent.join(stem)
    } else {
        parent.to_path_buf()
    };
    for m in inline_mod_stack {
        dir.push(m);
    }
    dir
}

fn resolve_mod_file(search_dir: &Path, mod_name: &str) -> Result<PathBuf, String> {
    let cand_file = search_dir.join(format!("{}.rs", mod_name));
    if cand_file.is_file() {
        return Ok(cand_file);
    }
    let cand_mod = search_dir.join(mod_name).join("mod.rs");
    if cand_mod.is_file() {
        return Ok(cand_mod);
    }
    Err(format!("cannot find module `{}`: checked `{}` and `{}`", mod_name, cand_file.display(), cand_mod.display()))
}

/// Information about a `mod foo;` or `mod foo {` encountered while scanning a source file.
struct ExtModDecl {
    /// Byte index in `src` of the `;` that terminates `mod foo;`.
    semi_pos: usize,
    mod_name: String,
    inline_stack: Vec<String>,
}

fn scan_external_mod_decls(src: &str) -> Result<Vec<ExtModDecl>, String> {
    let toks = lex_pre_tokens(src)?;
    let n = toks.len();
    let mut decls = Vec::new();
    let mut inline_stack: Vec<String> = Vec::new();
    // Stack of brace depths that correspond to inline `mod name {` frames.
    let mut mod_brace_depths: Vec<usize> = Vec::new();
    let mut brace_depth = 0usize;

    let mut i = 0usize;
    while i < n {
        let t = &toks[i];

        // Skip `macro_rules! name { ... }` bodies completely.
        if t.kind == PreTokKind::Ident
            && t.text == "macro_rules"
            && i + 3 < n
            && toks[i + 1].kind == PreTokKind::Punct
            && toks[i + 1].text == "!"
            && toks[i + 2].kind == PreTokKind::Ident
            && matches!(toks[i + 3].kind, PreTokKind::LBrace | PreTokKind::LParen | PreTokKind::LBracket)
        {
            i = skip_balanced_group(&toks, i + 3);
            if i < n && toks[i].kind == PreTokKind::Punct && toks[i].text == ";" {
                i += 1;
            }
            continue;
        }

        if t.kind == PreTokKind::LBrace {
            brace_depth += 1;
            i += 1;
            continue;
        }
        if t.kind == PreTokKind::RBrace {
            if let Some(&md) = mod_brace_depths.last() {
                if md == brace_depth {
                    mod_brace_depths.pop();
                    inline_stack.pop();
                }
            }
            brace_depth = brace_depth.saturating_sub(1);
            i += 1;
            continue;
        }

        // Only recognize `mod name;` / `mod name {` at module item depth (equals `inline_stack.len()`).
        if brace_depth == inline_stack.len() && t.kind == PreTokKind::Ident && t.text == "mod" {
            if i + 2 < n && toks[i + 1].kind == PreTokKind::Ident {
                let mod_name = toks[i + 1].text.clone();
                if toks[i + 2].kind == PreTokKind::Punct && toks[i + 2].text == ";" {
                    decls.push(ExtModDecl {
                        semi_pos: toks[i + 2].span_start,
                        mod_name,
                        inline_stack: inline_stack.clone(),
                    });
                    i += 3;
                    continue;
                } else if toks[i + 2].kind == PreTokKind::LBrace {
                    brace_depth += 1;
                    inline_stack.push(mod_name);
                    mod_brace_depths.push(brace_depth);
                    i += 3;
                    continue;
                }
            }
        }

        i += 1;
    }

    Ok(decls)
}

fn load_file_recursive(file: &Path, is_root: bool, state: &mut LoaderState) -> Result<(), String> {
    let canon = fs::canonicalize(file).unwrap_or_else(|_| file.to_path_buf());
    if !state.visiting.insert(canon.clone()) {
        return Err(format!("cyclic module dependency involving `{}`", file.display()));
    }

    let content = fs::read_to_string(file).map_err(|e| format!("failed to read `{}`: {}", file.display(), e))?;
    state.files_loaded.push(file.to_path_buf());
    state.file_sources.insert(file.to_path_buf(), content.clone());

    let decls = scan_external_mod_decls(&content)?;
    if decls.is_empty() {
        state.push_slice(file, &content, 0);
        state.visiting.remove(&canon);
        return Ok(());
    }

    let mut cursor = 0usize;
    for decl in decls {
        // Emit everything in `content` up to (but excluding) the `;` of `mod foo;`.
        if decl.semi_pos > cursor {
            state.push_slice(file, &content[cursor..decl.semi_pos], cursor);
        }

        let search_dir = module_search_dir(file, is_root, &decl.inline_stack);
        let child_path = resolve_mod_file(&search_dir, &decl.mod_name)?;

        state.out.push_str(" {\n");
        load_file_recursive(&child_path, false, state)?;
        if !state.out.ends_with('\n') {
            state.out.push('\n');
        }
        state.out.push_str("}\n");

        cursor = decl.semi_pos + 1; // skip `;`
    }

    if cursor < content.len() {
        state.push_slice(file, &content[cursor..], cursor);
    }

    state.visiting.remove(&canon);
    Ok(())
}
