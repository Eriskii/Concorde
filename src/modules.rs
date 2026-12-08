//! Multi-file crate loader, module/use resolution, stdlib prelude (`Option`/`Result`/`Vec`/`Box`),
//! declarative macro expansion (`println!`, `print!`, `assert!`, `assert_eq!`, `vec!`, `dbg!`, `macro_rules!`),
//! and GPU token-level module-path remapping (Track 3A).
//!
//! Pipeline order for `preprocess_source` / `preprocess_crate`:
//! 1. **Multi-File Crate Loader (`load_crate_from_file`)**: Recursively resolves `mod foo;` /
//!    `pub mod foo;` declarations on disk (`foo.rs` or `foo/mod.rs`, including nested `mod a { mod b; }`)
//!    into inline `mod foo { ... }` blocks while recording exact `FileSpan`s for `file:line:col` diagnostics.
//! 2. **Attribute Stripping**: Cleanly strips outer `#[...]` and inner `#![...]` attributes.
//! 3. **Declarative Macro Expansion**: Parses `macro_rules!` definitions (supporting `$id:ident`,
//!    `$e:expr`, `$t:ty`, `$l:literal`, `$p:pat`, `$s:stmt`, `$b:block`, `$x:tt`, `$p:path`, `$i:item`,
//!    and `$(...)*` / `$(...)+` / `$(...)?` repetitions) and expands user & built-in standard macros
//!    (`println!`, `print!`, `eprintln!`, `eprint!`, `assert!`, `assert_eq!`, `assert_ne!`, `dbg!`,
//!    `vec!`, `todo!`, `unreachable!`, `panic!`, `matches!`) to fixpoint.
//! 4. **Module Flattening & `use` Resolution**: Flattens nested `mod` trees by mangling module-scoped
//!    definitions (`foo::bar` -> `foo__bar`, `a::b::c` -> `a__b__c`), resolves `use` trees (`as`, `{...}`,
//!    `crate::`, `self::`, `super::`, `*`, re-exports), preserves `impl` method names, enum variants,
//!    associated functions, and lexical shadowing.
//! 5. **Lazy Stdlib Prelude Injection (`inject_prelude`)**: Injects only referenced, non-user-defined
//!    prelude items (`Option<T>`, `Result<T, E>`, `Vec<T>`, `Box<T>`, `OptionI64`, `VecI64`) using
//!    syntax 100% compatible with Track 1 (`frontend.metal`) and Track 2 (`generics.metal`).

#![allow(dead_code)]

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

use crate::bytecode::{
    SCAN_TG_SIZE, TOK_COLON, TOK_COLON_COLON, TOK_DOT, TOK_IDENT, TOK_KW_SELF_VAL, Token, fnv1a_32, fnv1a_combine,
};
use crate::metal::{GpuBuffer, MetalContext};
use crate::scan::{SCAN_KERNELS, SHADER_SCAN, encode_scan_u32, scan_u32_total};

// =============================================================================
// 1. METAL GPU MODULE-PATH REMAPPER EXPORTS & STRUCTS
// =============================================================================

/// Metal shader source for GPU-parallel token-level module-path hashing & remapping.
pub const SHADER_MODULES: &str = include_str!("shaders/modules.metal");

/// All compute kernel entry points defined in `src/shaders/modules.metal`.
pub const MODULES_KERNELS: &[&str] = &["mod_remap_tokens", "mod_remap_keep_flags", "mod_remap_compact"];

// Constants mirrored 1:1 with `src/shaders/modules.metal`.
pub const MOD_ACT_KEEP: u32 = 0;
pub const MOD_ACT_DROP: u32 = 1;
pub const MOD_ACT_RENAME: u32 = 2;

pub const MOD_MAX_SEGS: usize = 4;
pub const MOD_PATH_SEED: u32 = 0x7E57_C0DE;
pub const MOD_HASH_SELF: u32 = 0x645b_a277; // fnv1a_32(b"self")
pub const MOD_INVALID_ID: u32 = 0xFFFF_FFFF;

pub const MOD_FLAG_ALLOW_BEFORE_COLON: u32 = 1;

/// 32-byte flat GPU module/import remapping rule (mirrors `ModRemapRule` in `modules.metal` 1:1).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ModRemapRule {
    pub key_hash: u32,
    pub target_hash: u32,
    pub seg_count: u32,
    pub scope_start: u32,
    pub scope_end: u32,
    pub flags: u32,
    pub _pad0: u32,
    pub _pad1: u32,
}

/// 16-byte uniform parameter block (mirrors `ModRemapParams` in `modules.metal` 1:1).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ModRemapParams {
    pub num_tokens: u32,
    pub num_rules: u32,
    pub rule_ht_mask: u32,
    pub _pad0: u32,
}

const _: () = {
    assert!(std::mem::size_of::<ModRemapRule>() == 32);
    assert!(std::mem::align_of::<ModRemapRule>() == 4);
    assert!(std::mem::size_of::<ModRemapParams>() == 16);
    assert!(std::mem::align_of::<ModRemapParams>() == 4);
};

/// Compute the deterministic path key hash matching `mod_remap_tokens` in `modules.metal`.
pub fn mod_path_key_hash(segments: &[&str]) -> u32 {
    let mut h = MOD_PATH_SEED;
    for &seg in segments {
        let sh = if seg == "self" { MOD_HASH_SELF } else { fnv1a_32(seg.as_bytes()) };
        h = fnv1a_combine(h, sh);
    }
    h
}

/// Compute the deterministic path key hash directly from pre-hashed segment FNV-1a values.
pub fn mod_path_key_hash_from_hashes(hashes: &[u32]) -> u32 {
    let mut h = MOD_PATH_SEED;
    for &sh in hashes {
        h = fnv1a_combine(h, sh);
    }
    h
}

/// Construct a `ModRemapRule` mapping `segments` inside token range `[scope_start, scope_end)`
/// to `target_name`.
pub fn make_remap_rule(segments: &[&str], target_name: &str, scope_start: u32, scope_end: u32) -> ModRemapRule {
    assert!(!segments.is_empty() && segments.len() <= MOD_MAX_SEGS);
    ModRemapRule {
        key_hash: mod_path_key_hash(segments),
        target_hash: fnv1a_32(target_name.as_bytes()),
        seg_count: segments.len() as u32,
        scope_start,
        scope_end,
        flags: 0,
        _pad0: 0,
        _pad1: 0,
    }
}

/// Build an open-addressing hash table `(keys, ids, mask)` for `rules` (preserving duplicate
/// `key_hash`es with distinct scopes).
pub fn build_rule_hash_table(rules: &[ModRemapRule]) -> (Vec<u32>, Vec<u32>, u32) {
    let cap = (rules.len() * 4).next_power_of_two().max(16);
    let mask = (cap - 1) as u32;
    let mut keys = vec![0u32; cap];
    let mut ids = vec![0u32; cap];
    for (rid, rule) in rules.iter().enumerate() {
        if rule.key_hash == 0 {
            continue;
        }
        let mut slot = (rule.key_hash & mask) as usize;
        for _ in 0..cap {
            if keys[slot] == 0 {
                keys[slot] = rule.key_hash;
                ids[slot] = rid as u32;
                break;
            }
            slot = (slot + 1) & (mask as usize);
        }
    }
    (keys, ids, mask)
}

#[allow(clippy::too_many_arguments)]
fn mod_rule_lookup_cpu(
    ht_keys: &[u32],
    ht_ids: &[u32],
    rules: &[ModRemapRule],
    ht_mask: u32,
    key_hash: u32,
    seg_count: u32,
    gid: u32,
    before_single_colon: bool,
) -> u32 {
    if key_hash == 0 || rules.is_empty() {
        return MOD_INVALID_ID;
    }
    let mut slot = (key_hash & ht_mask) as usize;
    let mut best_id = MOD_INVALID_ID;
    let mut best_span = u32::MAX;

    for _ in 0..=(ht_mask as usize) {
        let h = ht_keys[slot];
        if h == 0 {
            break;
        }
        if h == key_hash {
            let rid = ht_ids[slot] as usize;
            if rid < rules.len() {
                let r = rules[rid];
                if r.seg_count == seg_count && gid >= r.scope_start && gid < r.scope_end {
                    let colon_ok =
                        !before_single_colon || seg_count > 1 || (r.flags & MOD_FLAG_ALLOW_BEFORE_COLON) != 0;
                    if colon_ok {
                        let span = r.scope_end - r.scope_start;
                        if best_id == MOD_INVALID_ID || span < best_span {
                            best_id = rid as u32;
                            best_span = span;
                        }
                    }
                }
            }
        }
        slot = (slot + 1) & (ht_mask as usize);
    }
    best_id
}

/// Pure-CPU reference implementation of `mod_remap_tokens` + `mod_remap_compact` (bit-for-bit parity
/// with `src/shaders/modules.metal`).
pub fn remap_tokens_cpu(tokens: &[Token], tok_hi32: &[u32], rules: &[ModRemapRule]) -> (Vec<Token>, Vec<u32>, usize) {
    let n = tokens.len();
    if n == 0 || rules.is_empty() {
        return (tokens.to_vec(), tok_hi32.to_vec(), 0);
    }
    let (ht_keys, ht_ids, ht_mask) = build_rule_hash_table(rules);
    let mut actions = vec![MOD_ACT_KEEP; n];
    let mut new_hashes = vec![0u32; n];
    let mut remapped = 0usize;

    for gid in 0..n {
        let first = tokens[gid];
        let is_self_path = first.kind == TOK_KW_SELF_VAL
            && gid + 2 < n
            && tokens[gid + 1].kind == TOK_COLON_COLON
            && tokens[gid + 2].kind == TOK_IDENT;
        if first.kind != TOK_IDENT && !is_self_path {
            continue;
        }
        if gid > 0 {
            let pk = tokens[gid - 1].kind;
            if pk == TOK_DOT || pk == TOK_COLON_COLON {
                continue;
            }
        }

        let before_single_colon = gid + 1 < n && tokens[gid + 1].kind == TOK_COLON;
        let first_hash = if is_self_path { MOD_HASH_SELF } else { first.data };
        let mut path_hash = fnv1a_combine(MOD_PATH_SEED, first_hash);

        let mut best_segs = 0usize;
        let mut best_target = 0u32;

        if !is_self_path {
            let rid1 =
                mod_rule_lookup_cpu(&ht_keys, &ht_ids, rules, ht_mask, path_hash, 1, gid as u32, before_single_colon);
            if rid1 != MOD_INVALID_ID {
                best_segs = 1;
                best_target = rules[rid1 as usize].target_hash;
            }
        }

        let mut cur_pos = gid;
        for seg in 2..=MOD_MAX_SEGS {
            let cc_pos = cur_pos + 1;
            let id_pos = cur_pos + 2;
            if id_pos >= n || tokens[cc_pos].kind != TOK_COLON_COLON || tokens[id_pos].kind != TOK_IDENT {
                break;
            }
            path_hash = fnv1a_combine(path_hash, tokens[id_pos].data);
            cur_pos = id_pos;

            let rid = mod_rule_lookup_cpu(&ht_keys, &ht_ids, rules, ht_mask, path_hash, seg as u32, gid as u32, false);
            if rid != MOD_INVALID_ID {
                best_segs = seg;
                best_target = rules[rid as usize].target_hash;
            }
        }

        if best_segs == 0 {
            continue;
        }

        actions[gid] = MOD_ACT_RENAME;
        new_hashes[gid] = best_target;
        let span_len = best_segs * 2 - 1;
        for k in 1..span_len {
            actions[gid + k] = MOD_ACT_DROP;
        }
        remapped += 1;
    }

    let mut out_toks = Vec::with_capacity(n);
    let mut out_hi32 = Vec::with_capacity(n);
    for i in 0..n {
        let act = actions[i];
        if act == MOD_ACT_DROP {
            continue;
        }
        let mut tok = tokens[i];
        let mut hi = tok_hi32[i];
        if act == MOD_ACT_RENAME {
            tok.kind = TOK_IDENT;
            tok.data = new_hashes[i];
            hi = 0;
        }
        out_toks.push(tok);
        out_hi32.push(hi);
    }

    (out_toks, out_hi32, remapped)
}

/// Output of GPU token-level module-path remapping.
pub struct GpuRemapOutput {
    pub tokens: GpuBuffer<Token>,
    pub tok_hi32: GpuBuffer<u32>,
    pub num_tokens: usize,
    pub remapped_sites: usize,
    pub gpu_ms: f64,
}

/// Standalone Apple Metal GPU token-level module-path remapper.
pub struct GpuModuleRemapper {
    ctx: MetalContext,
}

impl GpuModuleRemapper {
    pub fn new() -> Result<Self, String> {
        let mut kernels = Vec::with_capacity(SCAN_KERNELS.len() + MODULES_KERNELS.len());
        kernels.extend_from_slice(SCAN_KERNELS);
        kernels.extend_from_slice(MODULES_KERNELS);
        let ctx = MetalContext::new(
            &[("common.metal", crate::SHADER_COMMON), ("scan.metal", SHADER_SCAN), ("modules.metal", SHADER_MODULES)],
            &kernels,
        )?;
        Ok(Self { ctx })
    }

    pub fn ctx(&self) -> &MetalContext {
        &self.ctx
    }

    pub fn remap_tokens(
        &self,
        tokens: &GpuBuffer<Token>,
        tok_hi32: &GpuBuffer<u32>,
        rules: &[ModRemapRule],
    ) -> Result<GpuRemapOutput, String> {
        Self::remap_tokens_with_ctx(&self.ctx, tokens, tok_hi32, rules)
    }

    pub fn remap_tokens_with_ctx(
        ctx: &MetalContext,
        tokens: &GpuBuffer<Token>,
        tok_hi32: &GpuBuffer<u32>,
        rules: &[ModRemapRule],
    ) -> Result<GpuRemapOutput, String> {
        let n = tokens.len();
        if n != tok_hi32.len() {
            return Err(format!("module remapper buffer length mismatch: tokens={}, hi32={}", n, tok_hi32.len()));
        }
        if n == 0 || rules.is_empty() {
            return Ok(GpuRemapOutput {
                tokens: ctx.upload_slice(tokens.as_slice())?,
                tok_hi32: ctx.upload_slice(tok_hi32.as_slice())?,
                num_tokens: n,
                remapped_sites: 0,
                gpu_ms: 0.0,
            });
        }

        let (ht_keys, ht_ids, ht_mask) = build_rule_hash_table(rules);
        let rules_buf = ctx.upload_slice(rules)?;
        let ht_keys_buf = ctx.upload_slice(&ht_keys)?;
        let ht_ids_buf = ctx.upload_slice(&ht_ids)?;
        let tok_actions = ctx.alloc_zeroed::<u32>(n)?;
        let tok_new_hashes = ctx.alloc_zeroed::<u32>(n)?;
        let remapped_count = ctx.alloc_zeroed::<u32>(1)?;
        let keep_flags = ctx.alloc_buffer::<u32>(n)?;
        let keep_offsets = ctx.alloc_buffer::<u32>(n)?;

        let n_u32 = n as u32;
        let params =
            ModRemapParams { num_tokens: n_u32, num_rules: rules.len() as u32, rule_ht_mask: ht_mask, _pad0: 0 };

        let batch1 = ctx.begin_batch()?;
        batch1.bind_pipeline(ctx.pipeline("mod_remap_tokens"));
        batch1.set_buffer(0, tokens);
        batch1.set_buffer(1, &rules_buf);
        batch1.set_buffer(2, &ht_keys_buf);
        batch1.set_buffer(3, &ht_ids_buf);
        batch1.set_buffer(4, &tok_actions);
        batch1.set_buffer(5, &tok_new_hashes);
        batch1.set_buffer(6, &remapped_count);
        batch1.set_bytes(7, &params);
        batch1.dispatch_threads(n, SCAN_TG_SIZE);

        batch1.bind_pipeline(ctx.pipeline("mod_remap_keep_flags"));
        batch1.set_buffer(0, &tok_actions);
        batch1.set_buffer(1, &keep_flags);
        batch1.set_bytes(2, &n_u32);
        batch1.dispatch_threads(n, SCAN_TG_SIZE);

        let keep_scan = encode_scan_u32(ctx, &batch1, &keep_flags, &keep_offsets, n)?;
        let ms1 = batch1.commit_and_wait()?;

        let out_len = scan_u32_total(&keep_scan) as usize;
        let remapped_sites = remapped_count.as_slice()[0] as usize;
        let out_tokens = ctx.alloc_buffer::<Token>(out_len)?;
        let out_hi32 = ctx.alloc_buffer::<u32>(out_len)?;

        let batch2 = ctx.begin_batch()?;
        batch2.bind_pipeline(ctx.pipeline("mod_remap_compact"));
        batch2.set_buffer(0, tokens);
        batch2.set_buffer(1, tok_hi32);
        batch2.set_buffer(2, &tok_actions);
        batch2.set_buffer(3, &tok_new_hashes);
        batch2.set_buffer(4, &keep_offsets);
        batch2.set_buffer(5, &out_tokens);
        batch2.set_buffer(6, &out_hi32);
        batch2.set_bytes(7, &n_u32);
        batch2.dispatch_threads(n, SCAN_TG_SIZE);
        let ms2 = batch2.commit_and_wait()?;

        Ok(GpuRemapOutput {
            tokens: out_tokens,
            tok_hi32: out_hi32,
            num_tokens: out_len,
            remapped_sites,
            gpu_ms: ms1 + ms2,
        })
    }
}

// =============================================================================
// 2. MULTI-FILE CRATE LOADER (`LoadedCrate`, `FileSpan`, `load_crate_from_file`)
// =============================================================================

/// Byte range in a loaded crate's concatenated source mapped back to its originating file.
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

// =============================================================================
// 3. LOSSLESS RUST PREPROCESSING LEXER, ATTRIBUTE STRIPPER & RENDERER
// =============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PreTokKind {
    Ident,
    Int,
    String,
    Char,
    Lifetime,
    Punct,
    LParen,
    RParen,
    LBrace,
    RBrace,
    LBracket,
    RBracket,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PreTok {
    pub kind: PreTokKind,
    pub text: String,
    pub span_start: usize,
    pub span_end: usize,
}

impl PreTok {
    fn synth(kind: PreTokKind, text: impl Into<String>) -> Self {
        Self { kind, text: text.into(), span_start: 0, span_end: 0 }
    }

    fn ident(name: impl Into<String>) -> Self {
        Self::synth(PreTokKind::Ident, name)
    }

    fn punct(p: &str) -> Self {
        Self::synth(PreTokKind::Punct, p)
    }

    fn is_ident(&self, s: &str) -> bool {
        self.kind == PreTokKind::Ident && self.text == s
    }

    fn is_punct(&self, s: &str) -> bool {
        self.kind == PreTokKind::Punct && self.text == s
    }
}

fn is_ident_start_byte(b: u8) -> bool {
    b.is_ascii_alphabetic() || b == b'_'
}

fn is_ident_cont_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn escape_as_rust_string(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len() + 2);
    out.push('"');
    for ch in raw.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\0' => out.push_str("\\0"),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// Tokenize UTF-8 Rust source into preprocessing tokens, stripping line & nested block comments
/// and normalizing raw strings (`r"..."`, `r#"..."#`) into standard escaped string literals.
pub fn lex_pre_tokens(src: &str) -> Result<Vec<PreTok>, String> {
    let bytes = src.as_bytes();
    let n = bytes.len();
    let mut out = Vec::with_capacity(n / 4);
    let mut p = 0usize;

    while p < n {
        let c = bytes[p];
        if matches!(c, b' ' | b'\t' | b'\n' | b'\r') {
            p += 1;
            continue;
        }

        // Line & nested block comments
        if c == b'/' && p + 1 < n {
            if bytes[p + 1] == b'/' {
                p += 2;
                while p < n && bytes[p] != b'\n' {
                    p += 1;
                }
                continue;
            }
            if bytes[p + 1] == b'*' {
                p += 2;
                let mut depth = 1usize;
                while p < n && depth > 0 {
                    if bytes[p] == b'/' && p + 1 < n && bytes[p + 1] == b'*' {
                        depth += 1;
                        p += 2;
                    } else if bytes[p] == b'*' && p + 1 < n && bytes[p + 1] == b'/' {
                        depth -= 1;
                        p += 2;
                    } else {
                        p += 1;
                    }
                }
                if depth != 0 {
                    return Err("unterminated block comment".to_string());
                }
                continue;
            }
        }

        // Raw byte string literal `br"..."` or `br#"..."#` -> normalized to `b"..."`
        if c == b'b' && p + 2 < n && bytes[p + 1] == b'r' && (bytes[p + 2] == b'"' || bytes[p + 2] == b'#') {
            let start = p;
            let mut q = p + 2;
            let mut hashes = 0usize;
            while q < n && bytes[q] == b'#' {
                hashes += 1;
                q += 1;
            }
            if q < n && bytes[q] == b'"' {
                q += 1;
                let content_start = q;
                let mut closed = None;
                while q < n {
                    if bytes[q] == b'"' {
                        let mut matched = 0usize;
                        while matched < hashes && q + 1 + matched < n && bytes[q + 1 + matched] == b'#' {
                            matched += 1;
                        }
                        if matched == hashes {
                            closed = Some((q, q + 1 + hashes));
                            break;
                        }
                    }
                    q += 1;
                }
                let Some((content_end, next_p)) = closed else {
                    return Err("unterminated raw byte string literal".to_string());
                };
                let mut normalized = String::with_capacity(content_end - content_start + 3);
                normalized.push('b');
                normalized.push_str(&escape_as_rust_string(&src[content_start..content_end]));
                out.push(PreTok { kind: PreTokKind::String, text: normalized, span_start: start, span_end: next_p });
                p = next_p;
                continue;
            }
        }

        // Byte string literal `b"..."`
        if c == b'b' && p + 1 < n && bytes[p + 1] == b'"' {
            let start = p;
            p += 2;
            let mut closed = false;
            while p < n {
                if bytes[p] == b'\\' && p + 1 < n {
                    p += 2;
                } else if bytes[p] == b'"' {
                    p += 1;
                    closed = true;
                    break;
                } else {
                    p += 1;
                }
            }
            if !closed {
                return Err("unterminated byte string literal".to_string());
            }
            out.push(PreTok {
                kind: PreTokKind::String,
                text: src[start..p].to_string(),
                span_start: start,
                span_end: p,
            });
            continue;
        }

        // Raw string literal `r"..."` or `r#"..."#`
        if c == b'r' && p + 1 < n && (bytes[p + 1] == b'"' || bytes[p + 1] == b'#') {
            let start = p;
            let mut q = p + 1;
            let mut hashes = 0usize;
            while q < n && bytes[q] == b'#' {
                hashes += 1;
                q += 1;
            }
            if q < n && bytes[q] == b'"' {
                q += 1;
                let content_start = q;
                let mut closed = None;
                while q < n {
                    if bytes[q] == b'"' {
                        let mut matched = 0usize;
                        while matched < hashes && q + 1 + matched < n && bytes[q + 1 + matched] == b'#' {
                            matched += 1;
                        }
                        if matched == hashes {
                            closed = Some((q, q + 1 + hashes));
                            break;
                        }
                    }
                    q += 1;
                }
                let Some((content_end, next_p)) = closed else {
                    return Err("unterminated raw string literal".to_string());
                };
                let normalized = escape_as_rust_string(&src[content_start..content_end]);
                out.push(PreTok { kind: PreTokKind::String, text: normalized, span_start: start, span_end: next_p });
                p = next_p;
                continue;
            }
        }

        // Standard string literal `"..."`
        if c == b'"' {
            let start = p;
            p += 1;
            let mut closed = false;
            while p < n {
                if bytes[p] == b'\\' && p + 1 < n {
                    p += 2;
                } else if bytes[p] == b'"' {
                    p += 1;
                    closed = true;
                    break;
                } else {
                    p += 1;
                }
            }
            if !closed {
                return Err("unterminated string literal".to_string());
            }
            out.push(PreTok {
                kind: PreTokKind::String,
                text: src[start..p].to_string(),
                span_start: start,
                span_end: p,
            });
            continue;
        }

        // Byte char literal (`b'a'`, `b'\n'`, `b'\x41'`)
        if c == b'b' && p + 1 < n && bytes[p + 1] == b'\'' {
            let start = p;
            if p + 6 < n
                && bytes[p + 2] == b'\\'
                && bytes[p + 3] == b'x'
                && bytes[p + 4].is_ascii_hexdigit()
                && bytes[p + 5].is_ascii_hexdigit()
                && bytes[p + 6] == b'\''
            {
                let hi = (bytes[p + 4] as char).to_digit(16).unwrap_or(0);
                let lo = (bytes[p + 5] as char).to_digit(16).unwrap_or(0);
                let val = (hi << 4) | lo;
                p += 7;
                out.push(PreTok { kind: PreTokKind::Int, text: val.to_string(), span_start: start, span_end: p });
                continue;
            }
            if p + 4 < n && bytes[p + 2] == b'\\' && bytes[p + 4] == b'\'' {
                p += 5;
                out.push(PreTok {
                    kind: PreTokKind::Char,
                    text: src[start..p].to_string(),
                    span_start: start,
                    span_end: p,
                });
                continue;
            }
            if p + 3 < n && bytes[p + 2] != b'\'' && bytes[p + 2] != b'\\' && bytes[p + 3] == b'\'' {
                p += 4;
                out.push(PreTok {
                    kind: PreTokKind::Char,
                    text: src[start..p].to_string(),
                    span_start: start,
                    span_end: p,
                });
                continue;
            }
        }

        // Char literal (`'a'`, `'\n'`, `'\xHH'`, `'\u{...}'`, UTF-8) vs lifetime (`'a`, `'static`, `'_`)
        if c == b'\'' {
            let start = p;
            if p + 3 < n && bytes[p + 1] == b'\\' {
                if bytes[p + 3] == b'\'' {
                    p += 4;
                    out.push(PreTok {
                        kind: PreTokKind::Char,
                        text: src[start..p].to_string(),
                        span_start: start,
                        span_end: p,
                    });
                    continue;
                }
                if p + 5 < n
                    && bytes[p + 2] == b'x'
                    && bytes[p + 3].is_ascii_hexdigit()
                    && bytes[p + 4].is_ascii_hexdigit()
                    && bytes[p + 5] == b'\''
                {
                    p += 6;
                    out.push(PreTok {
                        kind: PreTokKind::Char,
                        text: src[start..p].to_string(),
                        span_start: start,
                        span_end: p,
                    });
                    continue;
                }
                if p + 6 < n && bytes[p + 2] == b'u' && bytes[p + 3] == b'{' {
                    let mut q = p + 4;
                    let mut digits = 0usize;
                    while q < n && digits < 6 && bytes[q].is_ascii_hexdigit() {
                        q += 1;
                        digits += 1;
                    }
                    if digits >= 1 && q + 1 < n && bytes[q] == b'}' && bytes[q + 1] == b'\'' {
                        p = q + 2;
                        out.push(PreTok {
                            kind: PreTokKind::Char,
                            text: src[start..p].to_string(),
                            span_start: start,
                            span_end: p,
                        });
                        continue;
                    }
                }
            }
            if p + 2 < n
                && bytes[p + 1] < 0x80
                && bytes[p + 1] != b'\''
                && bytes[p + 1] != b'\\'
                && bytes[p + 2] == b'\''
            {
                p += 3;
                out.push(PreTok {
                    kind: PreTokKind::Char,
                    text: src[start..p].to_string(),
                    span_start: start,
                    span_end: p,
                });
                continue;
            }
            if p + 2 < n && bytes[p + 1] >= 0x80 {
                let c1 = bytes[p + 1];
                let utf8_len = if (c1 & 0xE0) == 0xC0 {
                    2
                } else if (c1 & 0xF0) == 0xE0 {
                    3
                } else if (c1 & 0xF8) == 0xF0 {
                    4
                } else {
                    0
                };
                if utf8_len >= 2 && p + 1 + utf8_len < n && bytes[p + 1 + utf8_len] == b'\'' {
                    p += 2 + utf8_len;
                    out.push(PreTok {
                        kind: PreTokKind::Char,
                        text: src[start..p].to_string(),
                        span_start: start,
                        span_end: p,
                    });
                    continue;
                }
            }
            if p + 1 < n && is_ident_start_byte(bytes[p + 1]) {
                p += 2;
                while p < n && is_ident_cont_byte(bytes[p]) {
                    p += 1;
                }
                out.push(PreTok {
                    kind: PreTokKind::Lifetime,
                    text: src[start..p].to_string(),
                    span_start: start,
                    span_end: p,
                });
                continue;
            }
            out.push(PreTok { kind: PreTokKind::Punct, text: "'".to_string(), span_start: start, span_end: start + 1 });
            p += 1;
            continue;
        }

        // Identifier or keyword
        if is_ident_start_byte(c) {
            let start = p;
            p += 1;
            while p < n && is_ident_cont_byte(bytes[p]) {
                p += 1;
            }
            out.push(PreTok {
                kind: PreTokKind::Ident,
                text: src[start..p].to_string(),
                span_start: start,
                span_end: p,
            });
            continue;
        }

        // Integer or floating-point numeric literal
        if c.is_ascii_digit() {
            let start = p;
            let is_radix = c == b'0' && p + 1 < n && matches!(bytes[p + 1], b'x' | b'X' | b'b' | b'B' | b'o' | b'O');
            if is_radix {
                p += 2;
                while p < n && is_ident_cont_byte(bytes[p]) {
                    p += 1;
                }
            } else {
                p += 1;
                while p < n && (bytes[p].is_ascii_digit() || bytes[p] == b'_') {
                    p += 1;
                }
                if p + 1 < n && bytes[p] == b'.' && bytes[p + 1].is_ascii_digit() {
                    p += 2;
                    while p < n && (bytes[p].is_ascii_digit() || bytes[p] == b'_') {
                        p += 1;
                    }
                }
                if p < n && (bytes[p] == b'e' || bytes[p] == b'E') {
                    let mut epos = p + 1;
                    if epos < n && (bytes[epos] == b'+' || bytes[epos] == b'-') {
                        epos += 1;
                    }
                    if epos < n && bytes[epos].is_ascii_digit() {
                        p = epos + 1;
                        while p < n && (bytes[p].is_ascii_digit() || bytes[p] == b'_') {
                            p += 1;
                        }
                    }
                }
                while p < n && is_ident_cont_byte(bytes[p]) {
                    p += 1;
                }
            }
            out.push(PreTok { kind: PreTokKind::Int, text: src[start..p].to_string(), span_start: start, span_end: p });
            continue;
        }

        // Delimiters
        let delim = match c {
            b'(' => Some(PreTokKind::LParen),
            b')' => Some(PreTokKind::RParen),
            b'{' => Some(PreTokKind::LBrace),
            b'}' => Some(PreTokKind::RBrace),
            b'[' => Some(PreTokKind::LBracket),
            b']' => Some(PreTokKind::RBracket),
            _ => None,
        };
        if let Some(kind) = delim {
            out.push(PreTok { kind, text: src[p..p + 1].to_string(), span_start: p, span_end: p + 1 });
            p += 1;
            continue;
        }

        // Multi-char and single-char punctuation
        let c1 = if p + 1 < n { bytes[p + 1] } else { 0 };
        let c2 = if p + 2 < n { bytes[p + 2] } else { 0 };
        let len = match c {
            b'.' if c1 == b'.' && c2 == b'=' => 3,
            b'<' if c1 == b'<' && c2 == b'=' => 3,
            b'>' if c1 == b'>' && c2 == b'=' => 3,
            b':' if c1 == b':' => 2,
            b'-' if c1 == b'>' || c1 == b'=' => 2,
            b'=' if c1 == b'=' || c1 == b'>' => 2,
            b'!' if c1 == b'=' => 2,
            b'<' if c1 == b'<' || c1 == b'=' => 2,
            b'>' if c1 == b'>' || c1 == b'=' => 2,
            b'&' if c1 == b'&' || c1 == b'=' => 2,
            b'|' if c1 == b'|' || c1 == b'=' => 2,
            b'.' if c1 == b'.' => 2,
            b'+' | b'*' | b'/' | b'%' | b'^' if c1 == b'=' => 2,
            _ => 1,
        };
        out.push(PreTok {
            kind: PreTokKind::Punct,
            text: src[p..p + len].to_string(),
            span_start: p,
            span_end: p + len,
        });
        p += len;
    }

    Ok(out)
}

/// Skip a balanced `(...)`, `[...]`, or `{...}` group starting at `start`, returning the index
/// immediately after the matching closing delimiter.
fn skip_balanced_group(tokens: &[PreTok], start: usize) -> usize {
    if start >= tokens.len() {
        return tokens.len();
    }
    let (open, close) = match tokens[start].kind {
        PreTokKind::LParen => (PreTokKind::LParen, PreTokKind::RParen),
        PreTokKind::LBracket => (PreTokKind::LBracket, PreTokKind::RBracket),
        PreTokKind::LBrace => (PreTokKind::LBrace, PreTokKind::RBrace),
        _ => return start + 1,
    };
    let mut depth = 1usize;
    let mut i = start + 1;
    while i < tokens.len() && depth > 0 {
        if tokens[i].kind == open {
            depth += 1;
        } else if tokens[i].kind == close {
            depth -= 1;
        }
        i += 1;
    }
    i
}

/// Strip outer `#[...]` and inner `#![...]` attributes cleanly from a token stream.
pub fn strip_attributes(tokens: &[PreTok]) -> Vec<PreTok> {
    let n = tokens.len();
    let mut out = Vec::with_capacity(n);
    let mut i = 0usize;
    while i < n {
        if tokens[i].is_punct("#") {
            if i + 1 < n && tokens[i + 1].kind == PreTokKind::LBracket {
                i = skip_balanced_group(tokens, i + 1);
                continue;
            }
            if i + 2 < n && tokens[i + 1].is_punct("!") && tokens[i + 2].kind == PreTokKind::LBracket {
                i = skip_balanced_group(tokens, i + 2);
                continue;
            }
        }
        out.push(tokens[i].clone());
        i += 1;
    }
    out
}

/// Render preprocessing tokens back to clean, valid Rust source with guaranteed non-merging spacing.
pub fn render_tokens(tokens: &[PreTok]) -> String {
    let mut out = String::with_capacity(tokens.len() * 6);
    let mut angle_depth = 0usize;

    for (idx, tok) in tokens.iter().enumerate() {
        let prev = if idx > 0 { Some(&tokens[idx - 1]) } else { None };
        let prev2 = if idx > 1 { Some(&tokens[idx - 2]) } else { None };
        let opens_generic = tok.is_punct("<")
            && prev.is_some_and(|p| {
                p.is_punct("::")
                    || (p.kind == PreTokKind::Ident
                        && (p.text.as_bytes().first().is_some_and(u8::is_ascii_uppercase)
                            || p.text == "impl"
                            || prev2.is_some_and(|p2| {
                                p2.kind == PreTokKind::Ident
                                    && matches!(p2.text.as_str(), "fn" | "struct" | "enum" | "type")
                            })))
            });
        let closes_generic = angle_depth > 0 && (tok.is_punct(">") || tok.is_punct(">>"));

        if let Some(p) = prev {
            let need_nl = p.is_punct(";") || p.kind == PreTokKind::RBrace;
            if need_nl && !tok.is_punct(";") && !tok.is_punct(",") && tok.kind != PreTokKind::RParen {
                out.push('\n');
            } else if opens_generic || closes_generic {
                if p.kind == PreTokKind::Punct
                    && tok.kind == PreTokKind::Punct
                    && puncts_could_merge(&p.text, &tok.text)
                {
                    out.push(' ');
                }
            } else if angle_depth > 0 && p.is_punct("<") {
                // Keep `<T` tight inside generic parameter/argument lists.
            } else if needs_space(p, tok) {
                out.push(' ');
            }
        }

        out.push_str(&tok.text);

        if opens_generic {
            angle_depth += 1;
        } else if angle_depth > 0 && tok.is_punct(">") {
            angle_depth -= 1;
        } else if angle_depth > 0 && tok.is_punct(">>") {
            angle_depth = angle_depth.saturating_sub(2);
        } else if angle_depth > 0
            && (tok.is_punct(";") || tok.kind == PreTokKind::LBrace || tok.kind == PreTokKind::RBrace)
        {
            angle_depth = 0;
        }
    }
    if !out.is_empty() && !out.ends_with('\n') {
        out.push('\n');
    }
    out
}

fn puncts_could_merge(prev: &str, cur: &str) -> bool {
    let Some(a) = prev.as_bytes().last().copied() else { return false };
    let Some(b) = cur.as_bytes().first().copied() else { return false };
    matches!(
        (a, b),
        (b':', b':')
            | (b'-', b'>')
            | (b'=', b'>')
            | (b'.', b'.')
            | (b'<', b'<')
            | (b'>', b'>')
            | (b'&', b'&')
            | (b'|', b'|')
            | (b'/', b'/')
            | (b'/', b'*')
            | (b'+' | b'-' | b'*' | b'/' | b'%' | b'&' | b'|' | b'^' | b'!' | b'=' | b'<' | b'>', b'=')
    )
}

fn needs_space(prev: &PreTok, cur: &PreTok) -> bool {
    // Always separate two word-like tokens (including `b"..."` / `b'x'` prefixes after keywords).
    let prev_word = matches!(prev.kind, PreTokKind::Ident | PreTokKind::Int | PreTokKind::Lifetime);
    let cur_word = matches!(cur.kind, PreTokKind::Ident | PreTokKind::Int | PreTokKind::Lifetime)
        || (matches!(cur.kind, PreTokKind::String | PreTokKind::Char) && cur.text.starts_with('b'));
    if prev_word && cur_word {
        return true;
    }

    // Never merge two adjacent punctuators into a different operator/comment; otherwise keep tight around `::`.
    if prev.kind == PreTokKind::Punct && cur.kind == PreTokKind::Punct {
        if puncts_could_merge(&prev.text, &cur.text) {
            return true;
        }
        if prev.text == "::" || cur.text == "::" {
            return false;
        }
        return true;
    }

    // No space immediately inside parens/brackets or around `.` / `::`.
    if matches!(prev.kind, PreTokKind::LParen | PreTokKind::LBracket) {
        return false;
    }
    if matches!(cur.kind, PreTokKind::RParen | PreTokKind::RBracket) {
        return false;
    }
    if prev.is_punct(".") || cur.is_punct(".") || prev.is_punct("::") || cur.is_punct("::") {
        return false;
    }
    if cur.is_punct(",") || cur.is_punct(";") {
        return false;
    }
    // Keep `foo(` and `arr[` tight, but separate keywords like `if (x)` / `return [1]`.
    if prev.kind == PreTokKind::Ident
        && matches!(cur.kind, PreTokKind::LParen | PreTokKind::LBracket)
        && !matches!(prev.text.as_str(), "if" | "while" | "match" | "return" | "in" | "let" | "for")
    {
        return false;
    }
    if prev.is_punct("!") && matches!(cur.kind, PreTokKind::Ident | PreTokKind::LParen) {
        return false;
    }
    if prev.is_punct("&") && (cur_word || cur.kind == PreTokKind::LBracket) {
        return false;
    }
    if cur.is_punct(":") {
        return false;
    }
    // Default readable spacing everywhere else (`a + b`, `x: i64`, `fn f() { ... }`).
    true
}

// =============================================================================
// 4. DECLARATIVE MACRO EXPANDER (`macro_rules!` + BUILT-IN STANDARD MACROS)
// =============================================================================

const MAX_MACRO_EXPANSION_ROUNDS: usize = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Delim {
    Paren,
    Bracket,
    Brace,
}

impl Delim {
    fn from_open(k: PreTokKind) -> Option<Self> {
        match k {
            PreTokKind::LParen => Some(Self::Paren),
            PreTokKind::LBracket => Some(Self::Bracket),
            PreTokKind::LBrace => Some(Self::Brace),
            _ => None,
        }
    }

    fn open_tok(self) -> PreTok {
        match self {
            Self::Paren => PreTok::synth(PreTokKind::LParen, "("),
            Self::Bracket => PreTok::synth(PreTokKind::LBracket, "["),
            Self::Brace => PreTok::synth(PreTokKind::LBrace, "{"),
        }
    }

    fn close_tok(self) -> PreTok {
        match self {
            Self::Paren => PreTok::synth(PreTokKind::RParen, ")"),
            Self::Bracket => PreTok::synth(PreTokKind::RBracket, "]"),
            Self::Brace => PreTok::synth(PreTokKind::RBrace, "}"),
        }
    }
}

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

fn expand_macro_tokens(mut tokens: Vec<PreTok>) -> Result<Vec<PreTok>, String> {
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

// --- Built-in Rust Standard Macros ---

fn is_builtin_macro(name: &str) -> bool {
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

/// Split a token slice on depth-0 `,` (ignoring a single trailing comma).
fn split_top_level_commas(args: &[PreTok]) -> Vec<Vec<PreTok>> {
    let mut parts = Vec::new();
    let mut cur = Vec::new();
    let mut i = 0usize;
    while i < args.len() {
        if args[i].is_punct(",") {
            parts.push(std::mem::take(&mut cur));
            i += 1;
            continue;
        }
        if Delim::from_open(args[i].kind).is_some() {
            let end = skip_balanced_group(args, i);
            cur.extend_from_slice(&args[i..end]);
            i = end;
        } else {
            cur.push(args[i].clone());
            i += 1;
        }
    }
    if !cur.is_empty() {
        parts.push(cur);
    }
    parts
}

/// Find a depth-0 `;` in `args` (used to distinguish `vec![val; n]` from `vec![a, b, c]`).
fn find_top_level_semi(args: &[PreTok]) -> Option<usize> {
    let mut i = 0usize;
    while i < args.len() {
        if args[i].is_punct(";") {
            return Some(i);
        }
        if Delim::from_open(args[i].kind).is_some() {
            i = skip_balanced_group(args, i);
        } else {
            i += 1;
        }
    }
    None
}

enum FmtPiece {
    Literal(String),
    Positional(usize),
    Named(String),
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
            let spec = &inner[i + 1..close_idx];
            let target = spec.split(':').next().unwrap_or("");
            if target.is_empty() {
                pieces.push(FmtPiece::Positional(next_pos));
                next_pos += 1;
                max_pos_used = max_pos_used.max(next_pos);
            } else if target.bytes().all(|ch| ch.is_ascii_digit()) {
                let idx =
                    target.parse::<usize>().map_err(|_| format!("invalid positional format index `{}`", target))?;
                pieces.push(FmtPiece::Positional(idx));
                max_pos_used = max_pos_used.max(idx + 1);
            } else if is_valid_ident_str(target) {
                pieces.push(FmtPiece::Named(target.to_string()));
            } else {
                return Err(format!("invalid format specifier `{{{}}}`", spec));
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
    let fmt_args = &parts[1..];
    let (pieces, needed_args) = parse_format_string(fmt_raw)?;

    if fmt_args.len() < needed_args {
        return Err(format!("format string {} requires {} argument(s), got {}", fmt_raw, needed_args, fmt_args.len()));
    }

    let str_piece_count = pieces
        .iter()
        .filter(|p| match p {
            FmtPiece::Literal(_) => true,
            FmtPiece::Positional(idx) => {
                let a = &fmt_args[*idx];
                a.len() == 1 && a[0].kind == PreTokKind::String
            }
            FmtPiece::Named(_) => false,
        })
        .count();
    let wrap_each_str = str_piece_count > 1;

    out.push(PreTok::synth(PreTokKind::LBrace, "{"));
    for piece in &pieces {
        match piece {
            FmtPiece::Literal(seg) => {
                emit_write_str_stmts(seg, wrap_each_str, &mut out);
            }
            FmtPiece::Positional(idx) => {
                let arg = &fmt_args[*idx];
                if arg.len() == 1 && arg[0].kind == PreTokKind::String {
                    let s = &arg[0].text;
                    emit_write_str_stmts(&s[1..s.len() - 1], wrap_each_str, &mut out);
                } else {
                    emit_write_i64_stmt(arg, &mut out);
                }
            }
            FmtPiece::Named(ident) => {
                emit_write_i64_stmt(&[PreTok::ident(ident)], &mut out);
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
    let fmt_args = &parts[1..];
    let (pieces, needed_args) = parse_format_string(fmt_raw)?;
    if fmt_args.len() < needed_args {
        return Err(format!("format string {} requires {} argument(s), got {}", fmt_raw, needed_args, fmt_args.len()));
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
    let emit_push_expr = |expr: &[PreTok], out: &mut Vec<PreTok>| {
        out.push(PreTok::ident("__eris_fmt_push"));
        out.push(PreTok::synth(PreTokKind::LParen, "("));
        out.push(PreTok::punct("&"));
        out.push(PreTok::ident("mut"));
        out.push(PreTok::ident("__eris_fmt_buf"));
        out.push(PreTok::punct(","));
        out.extend(expr.iter().cloned());
        out.push(PreTok::synth(PreTokKind::RParen, ")"));
        out.push(PreTok::punct(";"));
    };

    for piece in &pieces {
        match piece {
            FmtPiece::Literal(seg) => emit_push_lit(seg, &mut out),
            FmtPiece::Positional(idx) => {
                let arg = &fmt_args[*idx];
                if arg.len() == 1 && arg[0].kind == PreTokKind::String {
                    let s = &arg[0].text;
                    emit_push_lit(&s[1..s.len() - 1], &mut out);
                } else {
                    emit_push_expr(arg, &mut out);
                }
            }
            FmtPiece::Named(ident) => emit_push_expr(&[PreTok::ident(ident)], &mut out),
        }
    }
    out.push(PreTok::ident("__eris_fmt_buf"));
    out.push(PreTok::synth(PreTokKind::RBrace, "}"));
    Ok(out)
}

fn expand_builtin_macro(name: &str, args: &[PreTok]) -> Result<Vec<PreTok>, String> {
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
                let mut out = lex_pre_tokens("{ let mut __v = Vec::<i64>::new(); let __val = (")?;
                out.extend(val_expr.iter().cloned());
                out.extend(lex_pre_tokens("); let __n = (")?);
                out.extend(count_expr.iter().cloned());
                out.extend(lex_pre_tokens("); let mut __i = 0; while __i < __n { __v.push(__val); __i += 1; } __v }")?);
                return Ok(out);
            }
            let elems = split_top_level_commas(args);
            let mut out = lex_pre_tokens("{ let mut __v = Vec::<i64>::new();")?;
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

// =============================================================================
// 5. MODULE FLATTENING & `use` RESOLUTION
// =============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DefItemKind {
    Fn,
    Struct,
    Enum,
    Const,
    Type,
    Impl,
}

#[derive(Clone, Debug)]
struct UseDecl {
    leading_colon_colon: bool,
    segments: Vec<String>,
    alias: Option<String>,
    is_glob: bool,
    is_pub: bool,
}

#[derive(Clone, Debug)]
enum ResolvedTarget {
    Module(usize),
    Item { mangled: String, kind: Option<DefItemKind> },
    TypeMember { mangled_type: String, member: String },
}

#[derive(Clone, Debug)]
struct RawModuleItem {
    kind: DefItemKind,
    name: Option<String>,
    tokens: Vec<PreTok>,
}

struct ModuleNode {
    path: Vec<String>,
    parent: Option<usize>,
    submodules: HashMap<String, usize>,
    child_order: Vec<usize>,
    items: HashMap<String, DefItemKind>,
    use_decls: Vec<UseDecl>,
    imports: HashMap<String, ResolvedTarget>,
    raw_items: Vec<RawModuleItem>,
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

fn flatten_module_tokens(tokens: &[PreTok]) -> Result<Vec<PreTok>, String> {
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

fn skip_pub_prefix(tokens: &[PreTok], i: usize) -> (usize, bool) {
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

fn scan_item_end(tokens: &[PreTok], start: usize) -> usize {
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

fn is_std_root_name(name: &str) -> bool {
    matches!(name, "std" | "core" | "alloc")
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
            return Ok(Vec::new());
        }
        let last = segs.last().unwrap().clone();
        let bind_name = decl.alias.clone().unwrap_or_else(|| last.clone());
        let mangled = if segs.len() >= 3 && segs[segs.len() - 2] == "mem" && last == "swap" {
            "__eris_mem_swap".to_string()
        } else if segs.len() >= 3 && segs[segs.len() - 2] == "mem" && last == "replace" {
            "__eris_mem_replace".to_string()
        } else if segs.len() >= 3 && segs[segs.len() - 2] == "cmp" && last == "min" {
            "__eris_cmp_min".to_string()
        } else if segs.len() >= 3 && segs[segs.len() - 2] == "cmp" && last == "max" {
            "__eris_cmp_max".to_string()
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

fn is_rust_keyword_or_prim(name: &str) -> bool {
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

fn emit_module_recursive(mod_id: usize, arena: &[ModuleNode], out: &mut Vec<PreTok>) -> Result<(), String> {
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
        }
        if seg_names.len() >= 3 && seg_names[seg_names.len() - 2] == "cmp" {
            let last = *seg_names.last().unwrap();
            if last == "min" {
                return Ok(Some((vec![PreTok::ident("__eris_cmp_min")], *seg_end_indices.last().unwrap())));
            }
            if last == "max" {
                return Ok(Some((vec![PreTok::ident("__eris_cmp_max")], *seg_end_indices.last().unwrap())));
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
        Some(ResolvedTarget::Item { mangled, .. }) if mangled != name => Some(vec![PreTok::ident(mangled)]),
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

// =============================================================================
// 6. AUTOMATIC STDLIB PRELUDE INJECTION (`Option`, `Result`, `Vec`, `Box`)
// =============================================================================

const PRELUDE_OPTION: &str = r#"
pub enum Option<T> {
    None,
    Some(T),
}

impl<T> Option<T> {
    pub fn default() -> Self {
        Option::<T>::None
    }
    pub fn is_some(&self) -> bool {
        match self {
            Option::<T>::Some(_) => true,
            Option::<T>::None => false,
        }
    }
    pub fn is_none(&self) -> bool {
        match self {
            Option::<T>::Some(_) => false,
            Option::<T>::None => true,
        }
    }
    pub fn unwrap(self) -> T {
        match self {
            Option::<T>::Some(v) => v,
            Option::<T>::None => {
                __eris_trap(2);
            }
        }
    }
    pub fn unwrap_or(self, default: T) -> T {
        match self {
            Option::<T>::Some(v) => v,
            Option::<T>::None => default,
        }
    }
    pub fn expect(self, _msg: &str) -> T {
        match self {
            Option::<T>::Some(v) => v,
            Option::<T>::None => {
                __eris_trap(2);
            }
        }
    }
    pub fn or(self, optb: Self) -> Self {
        match self {
            Option::<T>::Some(v) => Option::<T>::Some(v),
            Option::<T>::None => optb,
        }
    }
    pub fn and(self, optb: Self) -> Self {
        match self {
            Option::<T>::Some(_) => optb,
            Option::<T>::None => Option::<T>::None,
        }
    }
}
"#;

const PRELUDE_RESULT: &str = r#"
pub enum Result<T, E> {
    Ok(T),
    Err(E),
}

impl<T, E> Result<T, E> {
    pub fn is_ok(&self) -> bool {
        match self {
            Result::<T, E>::Ok(_) => true,
            Result::<T, E>::Err(_) => false,
        }
    }
    pub fn is_err(&self) -> bool {
        match self {
            Result::<T, E>::Ok(_) => false,
            Result::<T, E>::Err(_) => true,
        }
    }
    pub fn unwrap(self) -> T {
        match self {
            Result::<T, E>::Ok(v) => v,
            Result::<T, E>::Err(_) => {
                __eris_trap(2);
            }
        }
    }
    pub fn unwrap_or(self, default: T) -> T {
        match self {
            Result::<T, E>::Ok(v) => v,
            Result::<T, E>::Err(_) => default,
        }
    }
    pub fn unwrap_err(self) -> E {
        match self {
            Result::<T, E>::Ok(_) => {
                __eris_trap(2);
            }
            Result::<T, E>::Err(e) => e,
        }
    }
    pub fn expect(self, _msg: &str) -> T {
        match self {
            Result::<T, E>::Ok(v) => v,
            Result::<T, E>::Err(_) => {
                __eris_trap(2);
            }
        }
    }
    pub fn ok(self) -> Option<T> {
        match self {
            Result::<T, E>::Ok(v) => Option::<T>::Some(v),
            Result::<T, E>::Err(_) => Option::<T>::None,
        }
    }
    pub fn err(self) -> Option<E> {
        match self {
            Result::<T, E>::Ok(_) => Option::<E>::None,
            Result::<T, E>::Err(e) => Option::<E>::Some(e),
        }
    }
    pub fn or(self, res: Self) -> Self {
        match self {
            Result::<T, E>::Ok(v) => Result::<T, E>::Ok(v),
            Result::<T, E>::Err(_) => res,
        }
    }
    pub fn and(self, res: Self) -> Self {
        match self {
            Result::<T, E>::Ok(_) => res,
            Result::<T, E>::Err(e) => Result::<T, E>::Err(e),
        }
    }
}
"#;

const PRELUDE_VEC: &str = r#"
pub struct Vec<T> {
    pub ptr: i64,
    pub len: i64,
    pub cap: i64,
}

impl<T> Vec<T> {
    pub fn new() -> Self {
        Self { ptr: 0, len: 0, cap: 0 }
    }
    pub fn default() -> Self {
        Self { ptr: 0, len: 0, cap: 0 }
    }
    pub fn with_capacity(cap: usize) -> Self {
        let c = cap as i64;
        let ptr = if c > 0 { __eris_alloc(c * 8) } else { 0 };
        Self { ptr: ptr, len: 0, cap: c }
    }
    pub fn len(&self) -> usize {
        self.len as usize
    }
    pub fn capacity(&self) -> usize {
        self.cap as usize
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    pub fn push(&mut self, val: T) {
        if self.len >= self.cap {
            let new_cap = if self.cap == 0 { 4 } else { self.cap * 2 };
            let old_bytes = self.cap * 8;
            let new_bytes = new_cap * 8;
            let new_ptr = if self.ptr == 0 {
                __eris_alloc(new_bytes)
            } else {
                __eris_realloc(self.ptr, old_bytes, new_bytes)
            };
            self.ptr = new_ptr;
            self.cap = new_cap;
        }
        __eris_store64(self.ptr, self.len * 8, val as i64);
        self.len += 1;
    }
    pub fn pop(&mut self) -> T {
        if self.len <= 0 {
            __eris_trap(1);
        }
        self.len -= 1;
        __eris_load64(self.ptr, self.len * 8) as T
    }
    pub fn get(&self, idx: i64) -> T {
        if idx < 0 || idx >= self.len {
            __eris_trap(1);
        }
        __eris_load64(self.ptr, idx * 8) as T
    }
    pub fn set(&mut self, idx: i64, val: T) {
        if idx < 0 || idx >= self.len {
            __eris_trap(1);
        }
        __eris_store64(self.ptr, idx * 8, val as i64);
    }
    pub fn clear(&mut self) {
        self.len = 0;
    }
    pub fn truncate(&mut self, len: usize) {
        let l = len as i64;
        if l < self.len {
            self.len = l;
        }
    }
    pub fn reserve(&mut self, additional: usize) {
        let need = self.len + (additional as i64);
        if need > self.cap {
            let mut new_cap = if self.cap == 0 { 4 } else { self.cap * 2 };
            while new_cap < need {
                new_cap *= 2;
            }
            let old_bytes = self.cap * 8;
            let new_bytes = new_cap * 8;
            let new_ptr = if self.ptr == 0 {
                __eris_alloc(new_bytes)
            } else {
                __eris_realloc(self.ptr, old_bytes, new_bytes)
            };
            self.ptr = new_ptr;
            self.cap = new_cap;
        }
    }
    pub fn resize(&mut self, new_len: usize, val: T) {
        let nl = new_len as i64;
        if nl <= self.len {
            self.len = nl;
        } else {
            self.reserve((nl - self.len) as usize);
            while self.len < nl {
                __eris_store64(self.ptr, self.len * 8, val as i64);
                self.len += 1;
            }
        }
    }
    pub fn swap(&mut self, a: usize, b: usize) {
        let ia = a as i64;
        let ib = b as i64;
        if ia < 0 || ia >= self.len || ib < 0 || ib >= self.len {
            __eris_trap(1);
        }
        let va = __eris_load64(self.ptr, ia * 8);
        let vb = __eris_load64(self.ptr, ib * 8);
        __eris_store64(self.ptr, ia * 8, vb);
        __eris_store64(self.ptr, ib * 8, va);
    }
    pub fn reverse(&mut self) {
        let mut lo: i64 = 0;
        let mut hi: i64 = self.len - 1;
        while lo < hi {
            let va = __eris_load64(self.ptr, lo * 8);
            let vb = __eris_load64(self.ptr, hi * 8);
            __eris_store64(self.ptr, lo * 8, vb);
            __eris_store64(self.ptr, hi * 8, va);
            lo += 1;
            hi -= 1;
        }
    }
    pub fn extend_from_slice(&mut self, other: &[T]) {
        let n = other.len();
        self.reserve(n);
        let mut i: usize = 0;
        while i < n {
            self.push(other[i]);
            i += 1;
        }
    }
}
"#;

const PRELUDE_BOX: &str = r#"
pub struct Box<T> {
    pub ptr: i64,
}

impl<T> Box<T> {
    pub fn new(val: T) -> Self {
        let p = __eris_alloc(8);
        __eris_store64(p, 0, val as i64);
        Self { ptr: p }
    }
    pub fn get(&self) -> T {
        __eris_load64(self.ptr, 0) as T
    }
    pub fn set(&mut self, val: T) {
        __eris_store64(self.ptr, 0, val as i64);
    }
    pub fn into_inner(self) -> T {
        let v = __eris_load64(self.ptr, 0) as T;
        __eris_dealloc(self.ptr);
        v
    }
}
"#;

const PRELUDE_OPTION_I64: &str = r#"
pub enum OptionI64 {
    None,
    Some(i64),
}

impl OptionI64 {
    pub fn default() -> Self {
        OptionI64::None
    }
    pub fn is_some(&self) -> bool {
        match self {
            OptionI64::Some(_) => true,
            OptionI64::None => false,
        }
    }
    pub fn is_none(&self) -> bool {
        match self {
            OptionI64::Some(_) => false,
            OptionI64::None => true,
        }
    }
    pub fn unwrap(self) -> i64 {
        match self {
            OptionI64::Some(v) => v,
            OptionI64::None => {
                __eris_trap(2);
            }
        }
    }
    pub fn unwrap_or(self, default: i64) -> i64 {
        match self {
            OptionI64::Some(v) => v,
            OptionI64::None => default,
        }
    }
}
"#;

const PRELUDE_VEC_I64: &str = r#"
pub struct VecI64 {
    pub ptr: i64,
    pub len: i64,
    pub cap: i64,
}

impl VecI64 {
    pub fn new() -> Self {
        Self { ptr: 0, len: 0, cap: 0 }
    }
    pub fn default() -> Self {
        Self { ptr: 0, len: 0, cap: 0 }
    }
    pub fn with_capacity(cap: i64) -> Self {
        let ptr = if cap > 0 { __eris_alloc(cap * 8) } else { 0 };
        Self { ptr: ptr, len: 0, cap: cap }
    }
    pub fn len(&self) -> i64 {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    pub fn push(&mut self, val: i64) {
        if self.len >= self.cap {
            let new_cap = if self.cap == 0 { 4 } else { self.cap * 2 };
            let old_bytes = self.cap * 8;
            let new_bytes = new_cap * 8;
            let new_ptr = if self.ptr == 0 {
                __eris_alloc(new_bytes)
            } else {
                __eris_realloc(self.ptr, old_bytes, new_bytes)
            };
            self.ptr = new_ptr;
            self.cap = new_cap;
        }
        __eris_store64(self.ptr, self.len * 8, val);
        self.len += 1;
    }
    pub fn pop(&mut self) -> i64 {
        if self.len <= 0 {
            __eris_trap(1);
        }
        self.len -= 1;
        __eris_load64(self.ptr, self.len * 8)
    }
    pub fn get(&self, idx: i64) -> i64 {
        if idx < 0 || idx >= self.len {
            __eris_trap(1);
        }
        __eris_load64(self.ptr, idx * 8)
    }
    pub fn set(&mut self, idx: i64, val: i64) {
        if idx < 0 || idx >= self.len {
            __eris_trap(1);
        }
        __eris_store64(self.ptr, idx * 8, val);
    }
    pub fn clear(&mut self) {
        self.len = 0;
    }
    pub fn truncate(&mut self, len: usize) {
        let l = len as i64;
        if l < self.len {
            self.len = l;
        }
    }
    pub fn reserve(&mut self, additional: usize) {
        let need = self.len + (additional as i64);
        if need > self.cap {
            let mut new_cap = if self.cap == 0 { 4 } else { self.cap * 2 };
            while new_cap < need {
                new_cap *= 2;
            }
            let old_bytes = self.cap * 8;
            let new_bytes = new_cap * 8;
            let new_ptr = if self.ptr == 0 {
                __eris_alloc(new_bytes)
            } else {
                __eris_realloc(self.ptr, old_bytes, new_bytes)
            };
            self.ptr = new_ptr;
            self.cap = new_cap;
        }
    }
    pub fn resize(&mut self, new_len: usize, val: i64) {
        let nl = new_len as i64;
        if nl <= self.len {
            self.len = nl;
        } else {
            self.reserve((nl - self.len) as usize);
            while self.len < nl {
                __eris_store64(self.ptr, self.len * 8, val);
                self.len += 1;
            }
        }
    }
    pub fn swap(&mut self, a: usize, b: usize) {
        let ia = a as i64;
        let ib = b as i64;
        if ia < 0 || ia >= self.len || ib < 0 || ib >= self.len {
            __eris_trap(1);
        }
        let va = __eris_load64(self.ptr, ia * 8);
        let vb = __eris_load64(self.ptr, ib * 8);
        __eris_store64(self.ptr, ia * 8, vb);
        __eris_store64(self.ptr, ib * 8, va);
    }
    pub fn reverse(&mut self) {
        let mut lo: i64 = 0;
        let mut hi: i64 = self.len - 1;
        while lo < hi {
            let va = __eris_load64(self.ptr, lo * 8);
            let vb = __eris_load64(self.ptr, hi * 8);
            __eris_store64(self.ptr, lo * 8, vb);
            __eris_store64(self.ptr, hi * 8, va);
            lo += 1;
            hi -= 1;
        }
    }
    pub fn extend_from_slice(&mut self, other: &[i64]) {
        let n = other.len();
        self.reserve(n);
        let mut i: usize = 0;
        while i < n {
            self.push(other[i]);
            i += 1;
        }
    }
}
"#;

const PRELUDE_STRING: &str = r#"
pub struct String {
    pub ptr: i64,
    pub len: i64,
    pub cap: i64,
}

impl String {
    pub fn new() -> Self {
        Self { ptr: 0, len: 0, cap: 0 }
    }
    pub fn default() -> Self {
        Self { ptr: 0, len: 0, cap: 0 }
    }
    pub fn with_capacity(cap: usize) -> Self {
        let c = cap as i64;
        let ptr = if c > 0 { __eris_alloc(c) } else { 0 };
        Self { ptr: ptr, len: 0, cap: c }
    }
    pub fn from(s: &str) -> Self {
        let mut out = String::new();
        out.push_str(s);
        out
    }
    pub fn len(&self) -> usize {
        self.len as usize
    }
    pub fn capacity(&self) -> usize {
        self.cap as usize
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    pub fn clear(&mut self) {
        self.len = 0;
    }
    pub fn truncate(&mut self, new_len: usize) {
        let nl = new_len as i64;
        if nl < self.len {
            self.len = nl;
        }
    }
    pub fn push_byte(&mut self, b: u8) {
        if self.len >= self.cap {
            let new_cap = if self.cap == 0 { 16 } else { self.cap * 2 };
            let new_ptr = if self.ptr == 0 {
                __eris_alloc(new_cap)
            } else {
                __eris_realloc(self.ptr, self.cap, new_cap)
            };
            self.ptr = new_ptr;
            self.cap = new_cap;
        }
        __eris_store8(self.ptr, self.len, b as i64);
        self.len += 1;
    }
    pub fn push(&mut self, ch: char) {
        let cp = ch as u32;
        if cp < 128 {
            self.push_byte(cp as u8);
        } else if cp < 2048 {
            self.push_byte((0xC0 | (cp >> 6)) as u8);
            self.push_byte((0x80 | (cp & 0x3F)) as u8);
        } else if cp < 65536 {
            self.push_byte((0xE0 | (cp >> 12)) as u8);
            self.push_byte((0x80 | ((cp >> 6) & 0x3F)) as u8);
            self.push_byte((0x80 | (cp & 0x3F)) as u8);
        } else {
            self.push_byte((0xF0 | (cp >> 18)) as u8);
            self.push_byte((0x80 | ((cp >> 12) & 0x3F)) as u8);
            self.push_byte((0x80 | ((cp >> 6) & 0x3F)) as u8);
            self.push_byte((0x80 | (cp & 0x3F)) as u8);
        }
    }
    pub fn push_str(&mut self, s: &str) {
        for &b in s.as_bytes() {
            self.push_byte(b);
        }
    }
    pub fn pop(&mut self) -> Option<char> {
        if self.len == 0 {
            return Option::<char>::None;
        }
        let mut pos = self.len - 1;
        while pos > 0 && ((__eris_load8(self.ptr, pos) as u32) & 0xC0) == 0x80 {
            pos -= 1;
        }
        let b0 = __eris_load8(self.ptr, pos) as u32;
        let cp: u32 = if b0 < 0x80 {
            b0
        } else if b0 < 0xE0 {
            let b1 = __eris_load8(self.ptr, pos + 1) as u32;
            ((b0 & 0x1F) << 6) | (b1 & 0x3F)
        } else if b0 < 0xF0 {
            let b1 = __eris_load8(self.ptr, pos + 1) as u32;
            let b2 = __eris_load8(self.ptr, pos + 2) as u32;
            ((b0 & 0x0F) << 12) | ((b1 & 0x3F) << 6) | (b2 & 0x3F)
        } else {
            let b1 = __eris_load8(self.ptr, pos + 1) as u32;
            let b2 = __eris_load8(self.ptr, pos + 2) as u32;
            let b3 = __eris_load8(self.ptr, pos + 3) as u32;
            ((b0 & 0x07) << 18) | ((b1 & 0x3F) << 12) | ((b2 & 0x3F) << 6) | (b3 & 0x3F)
        };
        self.len = pos;
        Option::<char>::Some(cp as char)
    }
    pub fn as_str(&self) -> &str {
        __eris_make_str(self.ptr, self.len)
    }
    pub fn as_bytes(&self) -> &[u8] {
        __eris_make_bytes(self.ptr, self.len)
    }
}
"#;

const PRELUDE_HASHMAP: &str = r#"
pub struct HashMap<K, V, RefV, RefMutV> {
    pub keys: i64,
    pub vals: i64,
    pub hashes: i64,
    pub states: i64,
    pub len: i64,
    pub used: i64,
    pub cap: i64,
}

impl<K, V, RefV, RefMutV> HashMap<K, V, RefV, RefMutV> {
    pub fn new() -> Self {
        Self { keys: 0, vals: 0, hashes: 0, states: 0, len: 0, used: 0, cap: 0 }
    }
    pub fn default() -> Self {
        Self { keys: 0, vals: 0, hashes: 0, states: 0, len: 0, used: 0, cap: 0 }
    }
    pub fn with_capacity(cap: usize) -> Self {
        let mut m = Self { keys: 0, vals: 0, hashes: 0, states: 0, len: 0, used: 0, cap: 0 };
        let req = cap as i64;
        if req > 0 {
            let mut c: i64 = 16;
            while c * 7 < req * 10 {
                c *= 2;
            }
            m.grow(c);
        }
        m
    }
    pub fn len(&self) -> usize {
        self.len as usize
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    pub fn clear(&mut self) {
        let mut i: i64 = 0;
        while i < self.cap {
            __eris_store8(self.states, i, 0);
            i += 1;
        }
        self.len = 0;
        self.used = 0;
    }
    pub fn grow(&mut self, new_cap: i64) {
        let nk = __eris_alloc(new_cap * 64);
        let nv = __eris_alloc(new_cap * 64);
        let nh = __eris_alloc(new_cap * 8);
        let ns = __eris_alloc(new_cap);
        let mask = new_cap - 1;
        let old_cap = self.cap;
        let mut i: i64 = 0;
        while i < old_cap {
            if __eris_load8(self.states, i) == 1 {
                let h = __eris_load64(self.hashes, i * 8);
                let mut idx = h & mask;
                while __eris_load8(ns, idx) == 1 {
                    idx = (idx + 1) & mask;
                }
                __eris_store8(ns, idx, 1);
                __eris_store64(nh, idx * 8, h);
                let mut q: i64 = 0;
                while q < 8 {
                    let ko = i * 64 + q * 8;
                    let no = idx * 64 + q * 8;
                    __eris_store64(nk, no, __eris_load64(self.keys, ko));
                    __eris_store64(nv, no, __eris_load64(self.vals, ko));
                    q += 1;
                }
            }
            i += 1;
        }
        if self.cap > 0 {
            __eris_dealloc(self.keys);
            __eris_dealloc(self.vals);
            __eris_dealloc(self.hashes);
            __eris_dealloc(self.states);
        }
        self.keys = nk;
        self.vals = nv;
        self.hashes = nh;
        self.states = ns;
        self.cap = new_cap;
        self.used = self.len;
    }
    pub fn insert(&mut self, key: K, val: V) -> Option<V> {
        if self.cap == 0 {
            self.grow(16);
        } else if (self.used + 1) * 10 >= self.cap * 7 {
            let nc = if self.len * 2 >= self.cap { self.cap * 2 } else { self.cap };
            self.grow(nc);
        }
        let h = __eris_hash_key(key) as i64;
        let mask = self.cap - 1;
        let mut idx = h & mask;
        let mut first_tomb: i64 = -1;
        loop {
            let st = __eris_load8(self.states, idx);
            if st == 0 {
                let dst = if first_tomb >= 0 { first_tomb } else { idx };
                if first_tomb < 0 {
                    self.used += 1;
                }
                __eris_store8(self.states, dst, 1);
                __eris_store64(self.hashes, dst * 8, h);
                __eris_slot_store(self.keys, dst, key);
                __eris_slot_store(self.vals, dst, val);
                self.len += 1;
                return Option::<V>::None;
            } else if st == 2 {
                if first_tomb < 0 {
                    first_tomb = idx;
                }
            } else if __eris_load64(self.hashes, idx * 8) == h && __eris_slot_eq(self.keys, idx, key) {
                let old = __eris_opt_some_from_slot(self.vals, idx);
                __eris_slot_store(self.vals, idx, val);
                return old;
            }
            idx = (idx + 1) & mask;
        }
    }
    pub fn get(&self, key: &K) -> Option<RefV> {
        if self.len == 0 {
            return Option::<RefV>::None;
        }
        let h = __eris_hash_key(key) as i64;
        let mask = self.cap - 1;
        let mut idx = h & mask;
        loop {
            let st = __eris_load8(self.states, idx);
            if st == 0 {
                return Option::<RefV>::None;
            }
            if st == 1 && __eris_load64(self.hashes, idx * 8) == h && __eris_slot_eq(self.keys, idx, key) {
                return Option::<RefV>::Some(__eris_raw_ref(self.vals + idx * 64));
            }
            idx = (idx + 1) & mask;
        }
    }
    pub fn get_mut(&mut self, key: &K) -> Option<RefMutV> {
        if self.len == 0 {
            return Option::<RefMutV>::None;
        }
        let h = __eris_hash_key(key) as i64;
        let mask = self.cap - 1;
        let mut idx = h & mask;
        loop {
            let st = __eris_load8(self.states, idx);
            if st == 0 {
                return Option::<RefMutV>::None;
            }
            if st == 1 && __eris_load64(self.hashes, idx * 8) == h && __eris_slot_eq(self.keys, idx, key) {
                return Option::<RefMutV>::Some(__eris_raw_ref(self.vals + idx * 64));
            }
            idx = (idx + 1) & mask;
        }
    }
    pub fn contains_key(&self, key: &K) -> bool {
        if self.len == 0 {
            return false;
        }
        let h = __eris_hash_key(key) as i64;
        let mask = self.cap - 1;
        let mut idx = h & mask;
        loop {
            let st = __eris_load8(self.states, idx);
            if st == 0 {
                return false;
            }
            if st == 1 && __eris_load64(self.hashes, idx * 8) == h && __eris_slot_eq(self.keys, idx, key) {
                return true;
            }
            idx = (idx + 1) & mask;
        }
    }
    pub fn remove(&mut self, key: &K) -> Option<V> {
        if self.len == 0 {
            return Option::<V>::None;
        }
        let h = __eris_hash_key(key) as i64;
        let mask = self.cap - 1;
        let mut idx = h & mask;
        loop {
            let st = __eris_load8(self.states, idx);
            if st == 0 {
                return Option::<V>::None;
            }
            if st == 1 && __eris_load64(self.hashes, idx * 8) == h && __eris_slot_eq(self.keys, idx, key) {
                let old = __eris_opt_some_from_slot(self.vals, idx);
                __eris_store8(self.states, idx, 2);
                self.len -= 1;
                return old;
            }
            idx = (idx + 1) & mask;
        }
    }
}
"#;

const PRELUDE_HASHSET: &str = r#"
pub struct HashSet<K> {
    pub keys: i64,
    pub hashes: i64,
    pub states: i64,
    pub len: i64,
    pub used: i64,
    pub cap: i64,
}

impl<K> HashSet<K> {
    pub fn new() -> Self {
        Self { keys: 0, hashes: 0, states: 0, len: 0, used: 0, cap: 0 }
    }
    pub fn default() -> Self {
        Self { keys: 0, hashes: 0, states: 0, len: 0, used: 0, cap: 0 }
    }
    pub fn with_capacity(cap: usize) -> Self {
        let mut s = Self { keys: 0, hashes: 0, states: 0, len: 0, used: 0, cap: 0 };
        let req = cap as i64;
        if req > 0 {
            let mut c: i64 = 16;
            while c * 7 < req * 10 {
                c *= 2;
            }
            s.grow(c);
        }
        s
    }
    pub fn len(&self) -> usize {
        self.len as usize
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    pub fn clear(&mut self) {
        let mut i: i64 = 0;
        while i < self.cap {
            __eris_store8(self.states, i, 0);
            i += 1;
        }
        self.len = 0;
        self.used = 0;
    }
    pub fn grow(&mut self, new_cap: i64) {
        let nk = __eris_alloc(new_cap * 64);
        let nh = __eris_alloc(new_cap * 8);
        let ns = __eris_alloc(new_cap);
        let mask = new_cap - 1;
        let old_cap = self.cap;
        let mut i: i64 = 0;
        while i < old_cap {
            if __eris_load8(self.states, i) == 1 {
                let h = __eris_load64(self.hashes, i * 8);
                let mut idx = h & mask;
                while __eris_load8(ns, idx) == 1 {
                    idx = (idx + 1) & mask;
                }
                __eris_store8(ns, idx, 1);
                __eris_store64(nh, idx * 8, h);
                let mut q: i64 = 0;
                while q < 8 {
                    let ko = i * 64 + q * 8;
                    let no = idx * 64 + q * 8;
                    __eris_store64(nk, no, __eris_load64(self.keys, ko));
                    q += 1;
                }
            }
            i += 1;
        }
        if self.cap > 0 {
            __eris_dealloc(self.keys);
            __eris_dealloc(self.hashes);
            __eris_dealloc(self.states);
        }
        self.keys = nk;
        self.hashes = nh;
        self.states = ns;
        self.cap = new_cap;
        self.used = self.len;
    }
    pub fn insert(&mut self, key: K) -> bool {
        if self.cap == 0 {
            self.grow(16);
        } else if (self.used + 1) * 10 >= self.cap * 7 {
            let nc = if self.len * 2 >= self.cap { self.cap * 2 } else { self.cap };
            self.grow(nc);
        }
        let h = __eris_hash_key(key) as i64;
        let mask = self.cap - 1;
        let mut idx = h & mask;
        let mut first_tomb: i64 = -1;
        loop {
            let st = __eris_load8(self.states, idx);
            if st == 0 {
                let dst = if first_tomb >= 0 { first_tomb } else { idx };
                if first_tomb < 0 {
                    self.used += 1;
                }
                __eris_store8(self.states, dst, 1);
                __eris_store64(self.hashes, dst * 8, h);
                __eris_slot_store(self.keys, dst, key);
                self.len += 1;
                return true;
            } else if st == 2 {
                if first_tomb < 0 {
                    first_tomb = idx;
                }
            } else if __eris_load64(self.hashes, idx * 8) == h && __eris_slot_eq(self.keys, idx, key) {
                return false;
            }
            idx = (idx + 1) & mask;
        }
    }
    pub fn contains(&self, key: &K) -> bool {
        if self.len == 0 {
            return false;
        }
        let h = __eris_hash_key(key) as i64;
        let mask = self.cap - 1;
        let mut idx = h & mask;
        loop {
            let st = __eris_load8(self.states, idx);
            if st == 0 {
                return false;
            }
            if st == 1 && __eris_load64(self.hashes, idx * 8) == h && __eris_slot_eq(self.keys, idx, key) {
                return true;
            }
            idx = (idx + 1) & mask;
        }
    }
    pub fn remove(&mut self, key: &K) -> bool {
        if self.len == 0 {
            return false;
        }
        let h = __eris_hash_key(key) as i64;
        let mask = self.cap - 1;
        let mut idx = h & mask;
        loop {
            let st = __eris_load8(self.states, idx);
            if st == 0 {
                return false;
            }
            if st == 1 && __eris_load64(self.hashes, idx * 8) == h && __eris_slot_eq(self.keys, idx, key) {
                __eris_store8(self.states, idx, 2);
                self.len -= 1;
                return true;
            }
            idx = (idx + 1) & mask;
        }
    }
}
"#;

const PRELUDE_VECDEQUE: &str = r#"
pub struct VecDeque<T, RefT, RefMutT> {
    pub ptr: i64,
    pub head: i64,
    pub len: i64,
    pub cap: i64,
}

impl<T, RefT, RefMutT> VecDeque<T, RefT, RefMutT> {
    pub fn new() -> Self {
        Self { ptr: 0, head: 0, len: 0, cap: 0 }
    }
    pub fn default() -> Self {
        Self { ptr: 0, head: 0, len: 0, cap: 0 }
    }
    pub fn with_capacity(cap: usize) -> Self {
        let mut d = Self { ptr: 0, head: 0, len: 0, cap: 0 };
        let req = cap as i64;
        if req > 0 {
            let mut c: i64 = 8;
            while c < req {
                c *= 2;
            }
            d.grow(c);
        }
        d
    }
    pub fn len(&self) -> usize {
        self.len as usize
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    pub fn clear(&mut self) {
        self.head = 0;
        self.len = 0;
    }
    pub fn grow(&mut self, new_cap: i64) {
        let np = __eris_alloc(new_cap * 64);
        let old_mask = self.cap - 1;
        let mut i: i64 = 0;
        while i < self.len {
            let src_idx = (self.head + i) & old_mask;
            let mut q: i64 = 0;
            while q < 8 {
                __eris_store64(np, i * 64 + q * 8, __eris_load64(self.ptr, src_idx * 64 + q * 8));
                q += 1;
            }
            i += 1;
        }
        if self.cap > 0 {
            __eris_dealloc(self.ptr);
        }
        self.ptr = np;
        self.head = 0;
        self.cap = new_cap;
    }
    pub fn push_back(&mut self, val: T) {
        if self.len >= self.cap {
            let nc = if self.cap == 0 { 8 } else { self.cap * 2 };
            self.grow(nc);
        }
        let dst = (self.head + self.len) & (self.cap - 1);
        __eris_slot_store(self.ptr, dst, val);
        self.len += 1;
    }
    pub fn push_front(&mut self, val: T) {
        if self.len >= self.cap {
            let nc = if self.cap == 0 { 8 } else { self.cap * 2 };
            self.grow(nc);
        }
        self.head = (self.head - 1) & (self.cap - 1);
        __eris_slot_store(self.ptr, self.head, val);
        self.len += 1;
    }
    pub fn pop_front(&mut self) -> Option<T> {
        if self.len == 0 {
            return Option::<T>::None;
        }
        let val = __eris_opt_some_from_slot(self.ptr, self.head);
        self.head = (self.head + 1) & (self.cap - 1);
        self.len -= 1;
        val
    }
    pub fn pop_back(&mut self) -> Option<T> {
        if self.len == 0 {
            return Option::<T>::None;
        }
        self.len -= 1;
        let idx = (self.head + self.len) & (self.cap - 1);
        __eris_opt_some_from_slot(self.ptr, idx)
    }
    pub fn front(&self) -> Option<RefT> {
        if self.len == 0 {
            return Option::<RefT>::None;
        }
        Option::<RefT>::Some(__eris_raw_ref(self.ptr + self.head * 64))
    }
    pub fn back(&self) -> Option<RefT> {
        if self.len == 0 {
            return Option::<RefT>::None;
        }
        let idx = (self.head + self.len - 1) & (self.cap - 1);
        Option::<RefT>::Some(__eris_raw_ref(self.ptr + idx * 64))
    }
    pub fn front_mut(&mut self) -> Option<RefMutT> {
        if self.len == 0 {
            return Option::<RefMutT>::None;
        }
        Option::<RefMutT>::Some(__eris_raw_ref(self.ptr + self.head * 64))
    }
    pub fn back_mut(&mut self) -> Option<RefMutT> {
        if self.len == 0 {
            return Option::<RefMutT>::None;
        }
        let idx = (self.head + self.len - 1) & (self.cap - 1);
        Option::<RefMutT>::Some(__eris_raw_ref(self.ptr + idx * 64))
    }
    pub fn get(&self, index: usize) -> Option<RefT> {
        let i = index as i64;
        if i < 0 || i >= self.len {
            return Option::<RefT>::None;
        }
        let idx = (self.head + i) & (self.cap - 1);
        Option::<RefT>::Some(__eris_raw_ref(self.ptr + idx * 64))
    }
    pub fn get_mut(&mut self, index: usize) -> Option<RefMutT> {
        let i = index as i64;
        if i < 0 || i >= self.len {
            return Option::<RefMutT>::None;
        }
        let idx = (self.head + i) & (self.cap - 1);
        Option::<RefMutT>::Some(__eris_raw_ref(self.ptr + idx * 64))
    }
}
"#;

const PRELUDE_BINARYHEAP: &str = r#"
pub struct BinaryHeap<T, RefT> {
    pub ptr: i64,
    pub len: i64,
    pub cap: i64,
}

impl<T, RefT> BinaryHeap<T, RefT> {
    pub fn new() -> Self {
        Self { ptr: 0, len: 0, cap: 0 }
    }
    pub fn default() -> Self {
        Self { ptr: 0, len: 0, cap: 0 }
    }
    pub fn with_capacity(cap: usize) -> Self {
        let mut h = Self { ptr: 0, len: 0, cap: 0 };
        let req = cap as i64;
        if req > 0 {
            let mut c: i64 = 8;
            while c < req {
                c *= 2;
            }
            h.grow(c);
        }
        h
    }
    pub fn len(&self) -> usize {
        self.len as usize
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    pub fn clear(&mut self) {
        self.len = 0;
    }
    pub fn grow(&mut self, new_cap: i64) {
        let np = __eris_alloc(new_cap * 64);
        let mut i: i64 = 0;
        while i < self.len {
            let mut q: i64 = 0;
            while q < 8 {
                let off = i * 64 + q * 8;
                __eris_store64(np, off, __eris_load64(self.ptr, off));
                q += 1;
            }
            i += 1;
        }
        if self.cap > 0 {
            __eris_dealloc(self.ptr);
        }
        self.ptr = np;
        self.cap = new_cap;
    }
    pub fn load_at(&self, idx: i64) -> Option<T> {
        __eris_opt_some_from_slot(self.ptr, idx)
    }
    pub fn swap_slots(&mut self, a: i64, b: i64) {
        let mut q: i64 = 0;
        while q < 8 {
            let oa = a * 64 + q * 8;
            let ob = b * 64 + q * 8;
            let va = __eris_load64(self.ptr, oa);
            let vb = __eris_load64(self.ptr, ob);
            __eris_store64(self.ptr, oa, vb);
            __eris_store64(self.ptr, ob, va);
            q += 1;
        }
    }
    pub fn push(&mut self, item: T) {
        if self.len >= self.cap {
            let nc = if self.cap == 0 { 8 } else { self.cap * 2 };
            self.grow(nc);
        }
        let mut idx = self.len;
        __eris_slot_store(self.ptr, idx, item);
        self.len += 1;
        while idx > 0 {
            let parent = (idx - 1) / 2;
            if self.load_at(idx).unwrap() > self.load_at(parent).unwrap() {
                self.swap_slots(idx, parent);
                idx = parent;
            } else {
                break;
            }
        }
    }
    pub fn pop(&mut self) -> Option<T> {
        if self.len == 0 {
            return Option::<T>::None;
        }
        let top = __eris_opt_some_from_slot(self.ptr, 0);
        self.len -= 1;
        if self.len > 0 {
            let last = self.len;
            let mut q: i64 = 0;
            while q < 8 {
                __eris_store64(self.ptr, q * 8, __eris_load64(self.ptr, last * 64 + q * 8));
                q += 1;
            }
            let mut idx: i64 = 0;
            loop {
                let left = idx * 2 + 1;
                if left >= self.len {
                    break;
                }
                let right = left + 1;
                let mut best = left;
                if right < self.len && self.load_at(right).unwrap() > self.load_at(left).unwrap() {
                    best = right;
                }
                if self.load_at(best).unwrap() > self.load_at(idx).unwrap() {
                    self.swap_slots(idx, best);
                    idx = best;
                } else {
                    break;
                }
            }
        }
        top
    }
    pub fn peek(&self) -> Option<RefT> {
        if self.len == 0 {
            return Option::<RefT>::None;
        }
        Option::<RefT>::Some(__eris_raw_ref(self.ptr))
    }
}
"#;

const PRELUDE_BTREEMAP: &str = r#"
pub struct BTreeMap<K, V, RefV, RefMutV> {
    pub keys: i64,
    pub vals: i64,
    pub len: i64,
    pub cap: i64,
}

impl<K, V, RefV, RefMutV> BTreeMap<K, V, RefV, RefMutV> {
    pub fn new() -> Self {
        Self { keys: 0, vals: 0, len: 0, cap: 0 }
    }
    pub fn default() -> Self {
        Self { keys: 0, vals: 0, len: 0, cap: 0 }
    }
    pub fn len(&self) -> usize {
        self.len as usize
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    pub fn clear(&mut self) {
        self.len = 0;
    }
    pub fn grow(&mut self, new_cap: i64) {
        let nk = __eris_alloc(new_cap * 64);
        let nv = __eris_alloc(new_cap * 64);
        let mut i: i64 = 0;
        while i < self.len {
            let mut q: i64 = 0;
            while q < 8 {
                let off = i * 64 + q * 8;
                __eris_store64(nk, off, __eris_load64(self.keys, off));
                __eris_store64(nv, off, __eris_load64(self.vals, off));
                q += 1;
            }
            i += 1;
        }
        if self.cap > 0 {
            __eris_dealloc(self.keys);
            __eris_dealloc(self.vals);
        }
        self.keys = nk;
        self.vals = nv;
        self.cap = new_cap;
    }
    pub fn lower_bound(&self, key: &K) -> i64 {
        let mut lo: i64 = 0;
        let mut hi: i64 = self.len;
        while lo < hi {
            let mid = lo + ((hi - lo) >> 1);
            if __eris_slot_cmp(self.keys, mid, key) < 0 {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        lo
    }
    pub fn insert(&mut self, key: K, val: V) -> Option<V> {
        let idx = self.lower_bound(&key);
        if idx < self.len && __eris_slot_cmp(self.keys, idx, &key) == 0 {
            let old = __eris_opt_some_from_slot(self.vals, idx);
            __eris_slot_store(self.vals, idx, val);
            return old;
        }
        if self.len >= self.cap {
            let nc = if self.cap == 0 { 8 } else { self.cap * 2 };
            self.grow(nc);
        }
        let mut i = self.len;
        while i > idx {
            let src = (i - 1) * 64;
            let dst = i * 64;
            let mut q: i64 = 0;
            while q < 8 {
                __eris_store64(self.keys, dst + q * 8, __eris_load64(self.keys, src + q * 8));
                __eris_store64(self.vals, dst + q * 8, __eris_load64(self.vals, src + q * 8));
                q += 1;
            }
            i -= 1;
        }
        __eris_slot_store(self.keys, idx, key);
        __eris_slot_store(self.vals, idx, val);
        self.len += 1;
        Option::<V>::None
    }
    pub fn get(&self, key: &K) -> Option<RefV> {
        let idx = self.lower_bound(key);
        if idx < self.len && __eris_slot_cmp(self.keys, idx, key) == 0 {
            return Option::<RefV>::Some(__eris_raw_ref(self.vals + idx * 64));
        }
        Option::<RefV>::None
    }
    pub fn get_mut(&mut self, key: &K) -> Option<RefMutV> {
        let idx = self.lower_bound(key);
        if idx < self.len && __eris_slot_cmp(self.keys, idx, key) == 0 {
            return Option::<RefMutV>::Some(__eris_raw_ref(self.vals + idx * 64));
        }
        Option::<RefMutV>::None
    }
    pub fn contains_key(&self, key: &K) -> bool {
        let idx = self.lower_bound(key);
        idx < self.len && __eris_slot_cmp(self.keys, idx, key) == 0
    }
    pub fn remove(&mut self, key: &K) -> Option<V> {
        let idx = self.lower_bound(key);
        if idx >= self.len || __eris_slot_cmp(self.keys, idx, key) != 0 {
            return Option::<V>::None;
        }
        let old = __eris_opt_some_from_slot(self.vals, idx);
        let mut i = idx;
        while i + 1 < self.len {
            let src = (i + 1) * 64;
            let dst = i * 64;
            let mut q: i64 = 0;
            while q < 8 {
                __eris_store64(self.keys, dst + q * 8, __eris_load64(self.keys, src + q * 8));
                __eris_store64(self.vals, dst + q * 8, __eris_load64(self.vals, src + q * 8));
                q += 1;
            }
            i += 1;
        }
        self.len -= 1;
        old
    }
    pub fn __eris_key_opt_at(&self, idx: usize) -> Option<K> {
        __eris_opt_some_from_slot(self.keys, idx as i64)
    }
    pub fn __eris_val_ref_at(&self, idx: usize) -> RefV {
        __eris_raw_ref(self.vals + (idx as i64) * 64)
    }
}
"#;

const PRELUDE_BTREESET: &str = r#"
pub struct BTreeSet<T, RefT> {
    pub keys: i64,
    pub len: i64,
    pub cap: i64,
}

impl<T, RefT> BTreeSet<T, RefT> {
    pub fn new() -> Self {
        Self { keys: 0, len: 0, cap: 0 }
    }
    pub fn default() -> Self {
        Self { keys: 0, len: 0, cap: 0 }
    }
    pub fn len(&self) -> usize {
        self.len as usize
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    pub fn clear(&mut self) {
        self.len = 0;
    }
    pub fn grow(&mut self, new_cap: i64) {
        let nk = __eris_alloc(new_cap * 64);
        let mut i: i64 = 0;
        while i < self.len {
            let mut q: i64 = 0;
            while q < 8 {
                let off = i * 64 + q * 8;
                __eris_store64(nk, off, __eris_load64(self.keys, off));
                q += 1;
            }
            i += 1;
        }
        if self.cap > 0 {
            __eris_dealloc(self.keys);
        }
        self.keys = nk;
        self.cap = new_cap;
    }
    pub fn lower_bound(&self, val: &T) -> i64 {
        let mut lo: i64 = 0;
        let mut hi: i64 = self.len;
        while lo < hi {
            let mid = lo + ((hi - lo) >> 1);
            if __eris_slot_cmp(self.keys, mid, val) < 0 {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        lo
    }
    pub fn insert(&mut self, val: T) -> bool {
        let idx = self.lower_bound(&val);
        if idx < self.len && __eris_slot_cmp(self.keys, idx, &val) == 0 {
            return false;
        }
        if self.len >= self.cap {
            let nc = if self.cap == 0 { 8 } else { self.cap * 2 };
            self.grow(nc);
        }
        let mut i = self.len;
        while i > idx {
            let src = (i - 1) * 64;
            let dst = i * 64;
            let mut q: i64 = 0;
            while q < 8 {
                __eris_store64(self.keys, dst + q * 8, __eris_load64(self.keys, src + q * 8));
                q += 1;
            }
            i -= 1;
        }
        __eris_slot_store(self.keys, idx, val);
        self.len += 1;
        true
    }
    pub fn contains(&self, val: &T) -> bool {
        let idx = self.lower_bound(val);
        idx < self.len && __eris_slot_cmp(self.keys, idx, val) == 0
    }
    pub fn remove(&mut self, val: &T) -> bool {
        let idx = self.lower_bound(val);
        if idx >= self.len || __eris_slot_cmp(self.keys, idx, val) != 0 {
            return false;
        }
        let mut i = idx;
        while i + 1 < self.len {
            let src = (i + 1) * 64;
            let dst = i * 64;
            let mut q: i64 = 0;
            while q < 8 {
                __eris_store64(self.keys, dst + q * 8, __eris_load64(self.keys, src + q * 8));
                q += 1;
            }
            i += 1;
        }
        self.len -= 1;
        true
    }
    pub fn first(&self) -> Option<RefT> {
        if self.len == 0 {
            return Option::<RefT>::None;
        }
        Option::<RefT>::Some(__eris_raw_ref(self.keys))
    }
    pub fn last(&self) -> Option<RefT> {
        if self.len == 0 {
            return Option::<RefT>::None;
        }
        Option::<RefT>::Some(__eris_raw_ref(self.keys + (self.len - 1) * 64))
    }
    pub fn pop_first(&mut self) -> Option<T> {
        if self.len == 0 {
            return Option::<T>::None;
        }
        let old = __eris_opt_some_from_slot(self.keys, 0);
        let mut i: i64 = 0;
        while i + 1 < self.len {
            let src = (i + 1) * 64;
            let dst = i * 64;
            let mut q: i64 = 0;
            while q < 8 {
                __eris_store64(self.keys, dst + q * 8, __eris_load64(self.keys, src + q * 8));
                q += 1;
            }
            i += 1;
        }
        self.len -= 1;
        old
    }
    pub fn pop_last(&mut self) -> Option<T> {
        if self.len == 0 {
            return Option::<T>::None;
        }
        self.len -= 1;
        __eris_opt_some_from_slot(self.keys, self.len)
    }
    pub fn __eris_ref_at(&self, idx: usize) -> RefT {
        __eris_raw_ref(self.keys + (idx as i64) * 64)
    }
}
"#;

const PRELUDE_STR_CASE: &str = r#"
pub fn __eris_str_to_lowercase(s: &str) -> String {
    let bs = s.as_bytes();
    let mut out = String::with_capacity(bs.len());
    for &b in bs {
        let c = if b >= 65u8 && b <= 90u8 { b + 32u8 } else { b };
        out.push_byte(c);
    }
    out
}

pub fn __eris_str_to_uppercase(s: &str) -> String {
    let bs = s.as_bytes();
    let mut out = String::with_capacity(bs.len());
    for &b in bs {
        let c = if b >= 97u8 && b <= 122u8 { b - 32u8 } else { b };
        out.push_byte(c);
    }
    out
}
"#;

const PRELUDE_STR_SPLIT_ONCE: &str = r#"
type __eris_str_pair = (&str, &str);

pub fn __eris_str_split_once(s: &str, pat: &str) -> Option<__eris_str_pair> {
    match s.find(pat) {
        Some(idx) => Option::<__eris_str_pair>::Some((&s[0..idx], &s[idx + pat.len()..s.len()])),
        None => Option::<__eris_str_pair>::None,
    }
}

pub fn __eris_str_rsplit_once(s: &str, pat: &str) -> Option<__eris_str_pair> {
    match s.rfind(pat) {
        Some(idx) => Option::<__eris_str_pair>::Some((&s[0..idx], &s[idx + pat.len()..s.len()])),
        None => Option::<__eris_str_pair>::None,
    }
}
"#;

const PRELUDE_FLOAT_BI: &str = r#"
pub fn __eris_bi_set(a: &mut [u64], v: u64) -> usize {
    if v == 0u64 {
        return 0;
    }
    a[0] = v & 0xFFFF_FFFFu64;
    let hi = v >> 32u64;
    if hi != 0u64 {
        a[1] = hi;
        2
    } else {
        1
    }
}

pub fn __eris_bi_mul_u32(a: &mut [u64], n: usize, m: u64) -> usize {
    let mut carry: u64 = 0;
    let mut i: usize = 0;
    while i < n {
        let p = a[i] * m + carry;
        a[i] = p & 0xFFFF_FFFFu64;
        carry = p >> 32u64;
        i += 1;
    }
    let mut nn = n;
    while carry > 0u64 {
        a[nn] = carry & 0xFFFF_FFFFu64;
        carry >>= 32u64;
        nn += 1;
    }
    nn
}

pub fn __eris_bi_mul_pow5(a: &mut [u64], n_in: usize, k_in: usize) -> usize {
    let mut n = n_in;
    let mut k = k_in;
    while k >= 13 {
        n = __eris_bi_mul_u32(a, n, 1220703125u64);
        k -= 13;
    }
    if k > 0 {
        let mut p: u64 = 1;
        let mut j: usize = 0;
        while j < k {
            p *= 5u64;
            j += 1;
        }
        n = __eris_bi_mul_u32(a, n, p);
    }
    n
}

pub fn __eris_bi_shl(a: &mut [u64], n: usize, bits: usize) -> usize {
    if n == 0 || bits == 0 {
        return n;
    }
    let w = bits >> 5;
    let b = (bits & 31) as u64;
    if b == 0u64 {
        let mut i = n;
        while i > 0 {
            i -= 1;
            a[i + w] = a[i];
        }
        let mut z: usize = 0;
        while z < w {
            a[z] = 0u64;
            z += 1;
        }
        return n + w;
    }
    let rb = 32u64 - b;
    let top = a[n - 1] >> rb;
    let extra: usize = if top != 0u64 {
        a[n + w] = top;
        1
    } else {
        0
    };
    let mut i = n - 1;
    while i > 0 {
        a[i + w] = ((a[i] << b) | (a[i - 1] >> rb)) & 0xFFFF_FFFFu64;
        i -= 1;
    }
    a[w] = (a[0] << b) & 0xFFFF_FFFFu64;
    let mut z: usize = 0;
    while z < w {
        a[z] = 0u64;
        z += 1;
    }
    n + w + extra
}

pub fn __eris_bi_shr1(a: &mut [u64], n_in: usize) -> usize {
    let mut n = n_in;
    let mut carry: u64 = 0;
    let mut i = n;
    while i > 0 {
        i -= 1;
        let v = a[i];
        a[i] = (v >> 1u64) | (carry << 31u64);
        carry = v & 1u64;
    }
    while n > 0 && a[n - 1] == 0u64 {
        n -= 1;
    }
    n
}

pub fn __eris_bi_cmp(a: &[u64], na: usize, b: &[u64], nb: usize) -> i64 {
    if na != nb {
        return if na > nb { 1 } else { -1 };
    }
    let mut i = na;
    while i > 0 {
        i -= 1;
        if a[i] != b[i] {
            return if a[i] > b[i] { 1 } else { -1 };
        }
    }
    0
}

pub fn __eris_bi_add_into(dst: &mut [u64], a: &[u64], na: usize, b: &[u64], nb: usize) -> usize {
    let m = if na > nb { na } else { nb };
    let mut carry: u64 = 0;
    let mut i: usize = 0;
    while i < m {
        let av = if i < na { a[i] } else { 0u64 };
        let bv = if i < nb { b[i] } else { 0u64 };
        let s = av + bv + carry;
        dst[i] = s & 0xFFFF_FFFFu64;
        carry = s >> 32u64;
        i += 1;
    }
    if carry != 0u64 {
        dst[m] = carry;
        m + 1
    } else {
        m
    }
}

pub fn __eris_bi_sub(a: &mut [u64], n_in: usize, b: &[u64], nb: usize) -> usize {
    let mut na = n_in;
    let mut borrow: u64 = 0;
    let mut i: usize = 0;
    while i < na {
        let bv = (if i < nb { b[i] } else { 0u64 }) + borrow;
        if a[i] >= bv {
            a[i] -= bv;
            borrow = 0u64;
        } else {
            a[i] = (a[i] + 0x1_0000_0000u64) - bv;
            borrow = 1u64;
        }
        i += 1;
    }
    while na > 0 && a[na - 1] == 0u64 {
        na -= 1;
    }
    na
}

pub fn __eris_bi_bitlen(a: &[u64], n: usize) -> usize {
    if n == 0 {
        return 0;
    }
    let top = a[n - 1];
    let lz = top.leading_zeros() as usize;
    (n - 1) * 32 + (64 - lz)
}

pub fn __eris_bi_copy(dst: &mut [u64], src: &[u64], n: usize) {
    let mut i: usize = 0;
    while i < n {
        dst[i] = src[i];
        i += 1;
    }
}
"#;

const PRELUDE_FLOAT_FMT: &str = r#"
pub fn __eris_dragon4_digits(f: u64, e: i64, unequal: bool, digits: &mut [u8]) -> (usize, i64) {
    let even = (f & 1u64) == 0u64;
    let mut r: [u64; 44] = [0u64; 44];
    let mut s: [u64; 44] = [0u64; 44];
    let mut mp: [u64; 44] = [0u64; 44];
    let mut mm: [u64; 44] = [0u64; 44];
    let mut tmp: [u64; 44] = [0u64; 44];
    let mut nr: usize = 0;
    let mut ns: usize = 0;
    let mut nmp: usize = 0;
    let mut nmm: usize = 0;
    let sh_u: usize = if unequal { 1 } else { 0 };
    if e >= 0 {
        let eu = e as usize;
        nr = __eris_bi_shl(&mut r, __eris_bi_set(&mut r, f), eu + 1 + sh_u);
        ns = __eris_bi_set(&mut s, if unequal { 4u64 } else { 2u64 });
        nmp = __eris_bi_shl(&mut mp, __eris_bi_set(&mut mp, 1u64), eu + sh_u);
        nmm = __eris_bi_shl(&mut mm, __eris_bi_set(&mut mm, 1u64), eu);
    } else {
        let eu = (-e) as usize;
        nr = __eris_bi_set(&mut r, f << ((1 + sh_u) as u64));
        ns = __eris_bi_shl(&mut s, __eris_bi_set(&mut s, 1u64), eu + 1 + sh_u);
        nmp = __eris_bi_set(&mut mp, if unequal { 2u64 } else { 1u64 });
        nmm = __eris_bi_set(&mut mm, 1u64);
    }
    let bl = (63u32 - f.leading_zeros()) as i64;
    let mut k = ((e + bl) * 78913i64) >> 18i64;
    if k < 0 {
        let ku = (-k) as usize;
        nr = __eris_bi_shl(&mut r, __eris_bi_mul_pow5(&mut r, nr, ku), ku);
        nmp = __eris_bi_shl(&mut mp, __eris_bi_mul_pow5(&mut mp, nmp, ku), ku);
        nmm = __eris_bi_shl(&mut mm, __eris_bi_mul_pow5(&mut mm, nmm, ku), ku);
    } else if k > 0 {
        let ku = k as usize;
        ns = __eris_bi_shl(&mut s, __eris_bi_mul_pow5(&mut s, ns, ku), ku);
    }
    loop {
        let nt = __eris_bi_add_into(&mut tmp, &r, nr, &mp, nmp);
        let c = __eris_bi_cmp(&tmp, nt, &s, ns);
        if c > 0 || (even && c == 0) {
            ns = __eris_bi_mul_u32(&mut s, ns, 10u64);
            k += 1;
        } else {
            break;
        }
    }
    loop {
        let nt0 = __eris_bi_add_into(&mut tmp, &r, nr, &mp, nmp);
        let nt = __eris_bi_mul_u32(&mut tmp, nt0, 10u64);
        let c = __eris_bi_cmp(&tmp, nt, &s, ns);
        if c < 0 || (!even && c == 0) {
            nr = __eris_bi_mul_u32(&mut r, nr, 10u64);
            nmp = __eris_bi_mul_u32(&mut mp, nmp, 10u64);
            nmm = __eris_bi_mul_u32(&mut mm, nmm, 10u64);
            k -= 1;
        } else {
            break;
        }
    }
    let mut nd: usize = 0;
    loop {
        nr = __eris_bi_mul_u32(&mut r, nr, 10u64);
        let mut d: u8 = 0;
        while __eris_bi_cmp(&r, nr, &s, ns) >= 0 {
            nr = __eris_bi_sub(&mut r, nr, &s, ns);
            d += 1;
        }
        nmp = __eris_bi_mul_u32(&mut mp, nmp, 10u64);
        nmm = __eris_bi_mul_u32(&mut mm, nmm, 10u64);
        let c_lo = __eris_bi_cmp(&r, nr, &mm, nmm);
        let low = if even { c_lo <= 0 } else { c_lo < 0 };
        let nt = __eris_bi_add_into(&mut tmp, &r, nr, &mp, nmp);
        let c_hi = __eris_bi_cmp(&tmp, nt, &s, ns);
        let high = if even { c_hi >= 0 } else { c_hi > 0 };
        if low && !high {
            digits[nd] = d + 48u8;
            nd += 1;
            break;
        } else if high && !low {
            digits[nd] = d + 49u8;
            nd += 1;
            break;
        } else if low && high {
            __eris_bi_copy(&mut tmp, &r, nr);
            let nt2 = __eris_bi_shl(&mut tmp, nr, 1);
            let cm = __eris_bi_cmp(&tmp, nt2, &s, ns);
            let fin = if cm < 0 { d } else if cm > 0 { d + 1 } else if (d & 1u8) == 0u8 { d } else { d + 1 };
            digits[nd] = fin + 48u8;
            nd += 1;
            break;
        }
        digits[nd] = d + 48u8;
        nd += 1;
    }
    (nd, k)
}

pub fn __eris_fmt_f64(x: f64) -> String {
    let bits = x.to_bits();
    let neg = (bits >> 63u64) != 0u64;
    let exp_bits = (bits >> 52u64) & 0x7FFu64;
    let mant = bits & 0x000F_FFFF_FFFF_FFFFu64;
    if exp_bits == 0x7FFu64 {
        if mant != 0u64 {
            return String::from("NaN");
        }
        return if neg { String::from("-inf") } else { String::from("inf") };
    }
    let mut out = String::with_capacity(32);
    if neg {
        out.push_byte(45u8);
    }
    if exp_bits == 0u64 && mant == 0u64 {
        out.push_byte(48u8);
        return out;
    }
    let e = if exp_bits == 0u64 { -1074i64 } else { (exp_bits as i64) - 1075i64 };
    let f = if exp_bits == 0u64 { mant } else { (1u64 << 52u64) | mant };
    let unequal = exp_bits > 1u64 && mant == 0u64;
    let mut digits: [u8; 24] = [0u8; 24];
    let (nd, k) = __eris_dragon4_digits(f, e, unequal, &mut digits);
    if k <= 0 {
        out.push_byte(48u8);
        out.push_byte(46u8);
        let mut z: i64 = 0;
        let nz = -k;
        while z < nz {
            out.push_byte(48u8);
            z += 1;
        }
        let mut i: usize = 0;
        while i < nd {
            out.push_byte(digits[i]);
            i += 1;
        }
    } else if (k as usize) >= nd {
        let mut i: usize = 0;
        while i < nd {
            out.push_byte(digits[i]);
            i += 1;
        }
        let mut z = nd;
        let ku = k as usize;
        while z < ku {
            out.push_byte(48u8);
            z += 1;
        }
    } else {
        let ku = k as usize;
        let mut i: usize = 0;
        while i < ku {
            out.push_byte(digits[i]);
            i += 1;
        }
        out.push_byte(46u8);
        while i < nd {
            out.push_byte(digits[i]);
            i += 1;
        }
    }
    out
}
"#;

const PRELUDE_FLOAT_PARSE: &str = r#"
pub fn __eris_bi_divmod_u64(rem: &mut [u64], n_rem_in: usize, den: &[u64], n_den: usize) -> (u64, usize) {
    let mut n_rem = n_rem_in;
    if __eris_bi_cmp(rem, n_rem, den, n_den) < 0 {
        return (0u64, n_rem);
    }
    let k = __eris_bi_bitlen(rem, n_rem) - __eris_bi_bitlen(den, n_den);
    let mut d_sh: [u64; 44] = [0u64; 44];
    __eris_bi_copy(&mut d_sh, den, n_den);
    let mut nd = __eris_bi_shl(&mut d_sh, n_den, k);
    let mut q: u64 = 0;
    let mut step: usize = 0;
    while step <= k {
        q <<= 1u64;
        if __eris_bi_cmp(rem, n_rem, &d_sh, nd) >= 0 {
            n_rem = __eris_bi_sub(rem, n_rem, &d_sh, nd);
            q |= 1u64;
        }
        if step < k {
            nd = __eris_bi_shr1(&mut d_sh, nd);
        }
        step += 1;
    }
    (q, n_rem)
}

pub fn __eris_parse_f64_bigint(sig: u64, exp10: i64, sticky: bool, neg: bool) -> f64 {
    let sign_bit: u64 = if neg { 1u64 << 63u64 } else { 0u64 };
    let mut num: [u64; 44] = [0u64; 44];
    let mut den: [u64; 44] = [0u64; 44];
    let mut tmp: [u64; 44] = [0u64; 44];
    let mut nn = __eris_bi_set(&mut num, sig);
    let mut e = exp10;
    if sticky {
        nn = __eris_bi_mul_u32(&mut num, nn, 10u64);
        let one: [u64; 1] = [1u64];
        nn = __eris_bi_add_into(&mut tmp, &num, nn, &one, 1);
        __eris_bi_copy(&mut num, &tmp, nn);
        e -= 1;
    }
    let mut nd = __eris_bi_set(&mut den, 1u64);
    if e >= 0 {
        let eu = e as usize;
        nn = __eris_bi_shl(&mut num, __eris_bi_mul_pow5(&mut num, nn, eu), eu);
    } else {
        let eu = (-e) as usize;
        nd = __eris_bi_shl(&mut den, __eris_bi_mul_pow5(&mut den, nd, eu), eu);
    }
    let mut exp2 = (__eris_bi_bitlen(&num, nn) as i64) - (__eris_bi_bitlen(&den, nd) as i64);
    if exp2 >= 0 {
        __eris_bi_copy(&mut tmp, &den, nd);
        let nt = __eris_bi_shl(&mut tmp, nd, exp2 as usize);
        if __eris_bi_cmp(&num, nn, &tmp, nt) < 0 {
            exp2 -= 1;
        }
    } else {
        __eris_bi_copy(&mut tmp, &num, nn);
        let nt = __eris_bi_shl(&mut tmp, nn, (-exp2) as usize);
        if __eris_bi_cmp(&tmp, nt, &den, nd) < 0 {
            exp2 -= 1;
        }
    }
    let shift = if exp2 < -1022 { -1074i64 } else { exp2 - 52i64 };
    if shift >= 0 {
        nd = __eris_bi_shl(&mut den, nd, shift as usize);
    } else {
        nn = __eris_bi_shl(&mut num, nn, (-shift) as usize);
    }
    let (mut q, nr) = __eris_bi_divmod_u64(&mut num, nn, &den, nd);
    let nr2 = __eris_bi_shl(&mut num, nr, 1);
    let cm = __eris_bi_cmp(&num, nr2, &den, nd);
    if cm > 0 || (cm == 0 && (q & 1u64) == 1u64) {
        q += 1u64;
        if shift != -1074 && q == (1u64 << 53u64) {
            q >>= 1u64;
            exp2 += 1;
        }
    }
    let bits = if exp2 < -1022 {
        if q >= (1u64 << 52u64) {
            sign_bit | (1u64 << 52u64) | (q & 0x000F_FFFF_FFFF_FFFFu64)
        } else {
            sign_bit | q
        }
    } else {
        let bexp = (exp2 + 1023i64) as u64;
        if bexp >= 0x7FFu64 {
            sign_bit | (0x7FFu64 << 52u64)
        } else {
            sign_bit | (bexp << 52u64) | (q & 0x000F_FFFF_FFFF_FFFFu64)
        }
    };
    f64::from_bits(bits)
}

pub fn __eris_parse_f64_str(s: &str) -> Result<f64, i64> {
    let bs = s.as_bytes();
    let n = bs.len();
    if n == 0 {
        return Result::<f64, i64>::Err(1);
    }
    let mut i: usize = 0;
    let mut neg = false;
    if bs[i] == 45u8 {
        neg = true;
        i += 1;
    } else if bs[i] == 43u8 {
        i += 1;
    }
    if i >= n {
        return Result::<f64, i64>::Err(1);
    }
    let rem = n - i;
    let sign_bit: u64 = if neg { 1u64 << 63u64 } else { 0u64 };
    if rem == 3 {
        let c0 = bs[i] | 32u8;
        let c1 = bs[i + 1] | 32u8;
        let c2 = bs[i + 2] | 32u8;
        if c0 == 105u8 && c1 == 110u8 && c2 == 102u8 {
            return Result::<f64, i64>::Ok(f64::from_bits(sign_bit | (0x7FFu64 << 52u64)));
        }
        if c0 == 110u8 && c1 == 97u8 && c2 == 110u8 {
            return Result::<f64, i64>::Ok(f64::from_bits(sign_bit | (0x7FFu64 << 52u64) | (1u64 << 51u64)));
        }
    }
    if rem == 8
        && (bs[i] | 32u8) == 105u8
        && (bs[i + 1] | 32u8) == 110u8
        && (bs[i + 2] | 32u8) == 102u8
        && (bs[i + 3] | 32u8) == 105u8
        && (bs[i + 4] | 32u8) == 110u8
        && (bs[i + 5] | 32u8) == 105u8
        && (bs[i + 6] | 32u8) == 116u8
        && (bs[i + 7] | 32u8) == 121u8
    {
        return Result::<f64, i64>::Ok(f64::from_bits(sign_bit | (0x7FFu64 << 52u64)));
    }
    let mut sig: u64 = 0;
    let mut ndig: i64 = 0;
    let mut has_digit = false;
    let mut has_dot = false;
    let mut exp10: i64 = 0;
    let mut sticky = false;
    while i < n {
        let c = bs[i];
        if c >= 48u8 && c <= 57u8 {
            has_digit = true;
            let d = (c - 48u8) as u64;
            if ndig == 0 && d == 0u64 {
                if has_dot {
                    exp10 -= 1;
                }
            } else if ndig < 19 {
                sig = sig * 10u64 + d;
                ndig += 1;
                if has_dot {
                    exp10 -= 1;
                }
            } else {
                if d != 0u64 {
                    sticky = true;
                }
                if !has_dot {
                    exp10 += 1;
                }
            }
            i += 1;
        } else if c == 46u8 && !has_dot {
            has_dot = true;
            i += 1;
        } else {
            break;
        }
    }
    if !has_digit {
        return Result::<f64, i64>::Err(1);
    }
    if i < n && (bs[i] == 101u8 || bs[i] == 69u8) {
        i += 1;
        let mut eneg = false;
        if i < n && bs[i] == 45u8 {
            eneg = true;
            i += 1;
        } else if i < n && bs[i] == 43u8 {
            i += 1;
        }
        let mut ehas = false;
        let mut ev: i64 = 0;
        while i < n && bs[i] >= 48u8 && bs[i] <= 57u8 {
            ehas = true;
            if ev < 100000 {
                ev = ev * 10 + ((bs[i] - 48u8) as i64);
            }
            i += 1;
        }
        if !ehas {
            return Result::<f64, i64>::Err(1);
        }
        exp10 += if eneg { -ev } else { ev };
    }
    if i != n {
        return Result::<f64, i64>::Err(1);
    }
    if sig == 0u64 {
        return Result::<f64, i64>::Ok(f64::from_bits(sign_bit));
    }
    if sig < (1u64 << 53u64) && !sticky && exp10 >= -22 && exp10 <= 22 {
        let mut p: f64 = 1.0;
        let mut ae = if exp10 < 0 { -exp10 } else { exp10 };
        while ae > 0 {
            p = p * 10.0;
            ae -= 1;
        }
        let v = if exp10 >= 0 { (sig as f64) * p } else { (sig as f64) / p };
        return Result::<f64, i64>::Ok(if neg { -v } else { v });
    }
    if exp10 + ndig > 312 {
        return Result::<f64, i64>::Ok(f64::from_bits(sign_bit | (0x7FFu64 << 52u64)));
    }
    if exp10 + ndig < -330 {
        return Result::<f64, i64>::Ok(f64::from_bits(sign_bit));
    }
    Result::<f64, i64>::Ok(__eris_parse_f64_bigint(sig, exp10, sticky, neg))
}
"#;

/// Detect referenced stdlib prelude types (`Option`, `Result`, `Vec`, `Box`, `String`, `OptionI64`, `VecI64`)
/// that are not already defined by user code, qualify bare `Some`/`None`/`Ok`/`Err` constructors when
/// safe, and prepend only the referenced prelude definitions.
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
                        return (p > idx + 2).then(|| tokens[idx + 2..p].to_vec());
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

/// Parse two single-ident type args from `Result<T, E>` starting at `Result`, returning `Some(("T", "E"))`.
fn parse_result_ty_args(tokens: &[PreTok], idx: usize) -> Option<(String, String)> {
    if idx + 5 < tokens.len()
        && tokens[idx].is_ident("Result")
        && tokens[idx + 1].is_punct("<")
        && tokens[idx + 2].kind == PreTokKind::Ident
        && tokens[idx + 3].is_punct(",")
        && tokens[idx + 4].kind == PreTokKind::Ident
        && (tokens[idx + 5].is_punct(">") || tokens[idx + 5].is_punct(">>"))
    {
        Some((tokens[idx + 2].text.clone(), tokens[idx + 4].text.clone()))
    } else {
        None
    }
}

fn inject_prelude_tokens(tokens: &[PreTok]) -> (Vec<PreTok>, bool, String) {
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
    let mut cur_fn_res_ty: Option<(String, String)> = None;
    let mut cur_let_opt_ty: Option<Vec<PreTok>> = None;
    let mut cur_let_res_ty: Option<(String, String)> = None;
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
                    if let Some((ref t_ty, _)) = cur_let_res_ty {
                        if matches!(t_ty.as_str(), "i64" | "i32" | "isize" | "u64" | "u32" | "usize" | "u8" | "f64") {
                            out.push(PreTok::ident(&format!("__eris_parse_{}", t_ty)));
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
                        out.extend(ty_toks);
                        out.push(PreTok::punct(">"));
                        out.push(PreTok::punct("::"));
                        out.push(tokens[i].clone());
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
                            .unwrap_or_else(|| ("i64".to_string(), "i64".to_string()));
                        out.push(PreTok::ident("Result"));
                        out.push(PreTok::punct("::"));
                        out.push(PreTok::punct("<"));
                        out.push(PreTok::ident(t_ty));
                        out.push(PreTok::punct(","));
                        out.push(PreTok::ident(e_ty));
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
        if idx > 0 && out[idx - 1].is_punct(".") && idx + 1 < out.len() && out[idx + 1].kind == PreTokKind::LParen {
            if matches!(t.text.as_str(), "find" | "rfind") {
                need_opt_usize = true;
            } else if matches!(t.text.as_str(), "split_once" | "rsplit_once") {
                need_opt_usize = true;
                need_str_split_once = true;
            } else if matches!(t.text.as_str(), "strip_prefix" | "strip_suffix") {
                need_opt_str = true;
            } else if t.text == "binary_search" {
                need_res_usize_usize = true;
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
    {
        referenced.insert("Option");
    }

    let mut prelude = String::new();
    let entries: &[(&str, &str)] = &[
        ("Option", PRELUDE_OPTION),
        ("Result", PRELUDE_RESULT),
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

// =============================================================================
// 7. TOP-LEVEL PREPROCESSOR ENTRY POINTS
// =============================================================================

/// Hoist complex non-ident generic type arguments (e.g. `Result<(i64, i64), i64>`, `Option<&str>`,
/// `Option<&[u8]>`, `Pair<[u8; 4], i64>`) into deterministic top-level `type __eris_ta_XXXXXXXX = ...;`
/// aliases so the 1-to-1 GPU token monomorphizer can specialize them at full speed without
/// inflating template token layouts.
fn hoist_complex_generic_args(tokens: &[PreTok]) -> (Vec<PreTok>, String) {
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
pub fn preprocess_source(src: &str) -> Result<String, String> {
    let (source, _copy_types) = preprocess_source_with_meta(src)?;
    Ok(source)
}

/// Rewrite `let [mut] v: Type<Args...> = Type::method(...)` into
/// `let [mut] v: Type<Args...> = Type::<Args...>::method(...)` so generic constructors like
/// `let mut v: Vec<i64> = Vec::with_capacity(8);` work idiomatically without turbofish.
fn infer_let_turbofish(tokens: &[PreTok]) -> Vec<PreTok> {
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
                if depth == 0 && q + 4 < n && tokens[q].is_punct(">") && tokens[q + 1].is_punct("=") {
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
                        out.push(PreTok::punct(">"));
                        i = rhs_start + 1;
                        continue;
                    }
                    // Also specialize `let [mut] v: Vec<T> = vec![...];` (expanded to `{ let mut __v = Vec::<i64>::new(); ... }` or `Vec::<i64>::new()`)!
                    if ty_name == "Vec" {
                        let vec_i64_pos = if rhs_start + 5 < n
                            && tokens[rhs_start].is_ident("Vec")
                            && tokens[rhs_start + 1].is_punct("::")
                            && tokens[rhs_start + 2].is_punct("<")
                            && tokens[rhs_start + 3].is_ident("i64")
                            && tokens[rhs_start + 4].is_punct(">")
                        {
                            Some(rhs_start)
                        } else if rhs_start + 10 < n
                            && tokens[rhs_start].kind == PreTokKind::LBrace
                            && tokens[rhs_start + 1].is_ident("let")
                            && tokens[rhs_start + 2].is_ident("mut")
                            && tokens[rhs_start + 3].is_ident("__v")
                            && tokens[rhs_start + 4].is_punct("=")
                            && tokens[rhs_start + 5].is_ident("Vec")
                            && tokens[rhs_start + 6].is_punct("::")
                            && tokens[rhs_start + 7].is_punct("<")
                            && tokens[rhs_start + 8].is_ident("i64")
                            && tokens[rhs_start + 9].is_punct(">")
                        {
                            Some(rhs_start + 5)
                        } else {
                            None
                        };
                        if let Some(vp) = vec_i64_pos {
                            for t in &tokens[i..=(vp + 2)] {
                                out.push(t.clone());
                            }
                            for t in &tokens[(lt_pos + 1)..q] {
                                out.push(t.clone());
                            }
                            i = vp + 4; // resume at `>`
                            continue;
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

// =============================================================================
// 6B. ZERO-OVERHEAD FUNCTIONAL ITERATOR CHAIN DESUGARING
// =============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum IterBaseKind {
    Range,
    Iter,
    IterMut,
    Bytes,
    Chars,
    Lines,
    SplitWhitespace,
    Split,
    Windows,
    Chunks,
    ChunksMut,
    BTreeMapIter,
    BTreeMapKeys,
    BTreeMapValues,
    BTreeSetIter,
}

impl IterBaseKind {
    fn is_ref_item(self) -> bool {
        matches!(
            self,
            IterBaseKind::Iter
                | IterBaseKind::IterMut
                | IterBaseKind::BTreeMapKeys
                | IterBaseKind::BTreeMapValues
                | IterBaseKind::BTreeSetIter
        )
    }
    fn is_btree_kind(self) -> bool {
        matches!(
            self,
            IterBaseKind::BTreeMapIter
                | IterBaseKind::BTreeMapKeys
                | IterBaseKind::BTreeMapValues
                | IterBaseKind::BTreeSetIter
        )
    }
    fn supports_native_rev(self) -> bool {
        matches!(
            self,
            IterBaseKind::Range
                | IterBaseKind::Iter
                | IterBaseKind::IterMut
                | IterBaseKind::Bytes
                | IterBaseKind::Chars
                | IterBaseKind::BTreeMapIter
                | IterBaseKind::BTreeMapKeys
                | IterBaseKind::BTreeMapValues
                | IterBaseKind::BTreeSetIter
        )
    }
    fn default_elem_ty(self) -> &'static str {
        match self {
            IterBaseKind::Bytes => "u8",
            IterBaseKind::Chars => "char",
            IterBaseKind::Lines | IterBaseKind::SplitWhitespace | IterBaseKind::Split => "&str",
            _ => "i64",
        }
    }
}

#[derive(Clone, Debug)]
struct IterClosure {
    params: Vec<Vec<PreTok>>,
    body: Vec<PreTok>,
}

#[derive(Clone, Debug)]
enum IterAdapter {
    Copied,
    Enumerate,
    Skip(Vec<PreTok>),
    Take(Vec<PreTok>),
    StepBy(Vec<PreTok>),
    Filter(IterClosure),
    Map(IterClosure),
    FilterMap(IterClosure),
    FlatMap(IterClosure),
    Flatten,
}

#[derive(Clone, Debug)]
enum IterConsumer {
    Sum(Option<Vec<PreTok>>),
    Product(Option<Vec<PreTok>>),
    Count,
    Any(IterClosure),
    All(IterClosure),
    Position(IterClosure),
    Find(IterClosure),
    Fold(Vec<PreTok>, IterClosure),
    ForEach(IterClosure),
    Collect(Option<Vec<PreTok>>),
    Min,
    Max,
    Nth(Vec<PreTok>),
    Last,
}

#[derive(Clone, Debug)]
struct SimpleIterSrc {
    source_toks: Vec<PreTok>,
    kind: IterBaseKind,
    recv_toks: Vec<PreTok>,
    is_rev: bool,
    is_copied: bool,
    range_parts: Option<(Vec<PreTok>, Vec<PreTok>, bool)>,
}

impl SimpleIterSrc {
    fn supports_zip(&self) -> bool {
        match self.kind {
            IterBaseKind::Iter
            | IterBaseKind::IterMut
            | IterBaseKind::Bytes
            | IterBaseKind::Range
            | IterBaseKind::BTreeMapKeys
            | IterBaseKind::BTreeMapValues
            | IterBaseKind::BTreeSetIter => true,
            IterBaseKind::Chars => !self.is_rev,
            _ => false,
        }
    }

    fn effective_is_ref(&self) -> bool {
        self.kind.is_ref_item() && !self.is_copied
    }

    fn default_item_ty_toks(&self) -> Vec<PreTok> {
        let base = self.kind.default_elem_ty();
        if self.effective_is_ref() {
            lex_pre_tokens(&format!("&{}", base)).unwrap()
        } else {
            lex_pre_tokens(base).unwrap()
        }
    }
}

#[derive(Clone, Debug)]
enum IterDriver {
    Single(SimpleIterSrc),
    Chain(Vec<SimpleIterSrc>),
    Zip(SimpleIterSrc, SimpleIterSrc),
}

impl IterDriver {
    fn base_kind(&self) -> IterBaseKind {
        match self {
            IterDriver::Single(s) => s.kind,
            IterDriver::Chain(v) => v[0].kind,
            IterDriver::Zip(a, _) => a.kind,
        }
    }
}

#[derive(Clone, Debug)]
enum IterVal {
    Var(String, bool),
    Pair(Box<IterVal>, Box<IterVal>),
}

impl IterVal {
    fn is_ref(&self) -> bool {
        match self {
            IterVal::Var(_, r) => *r,
            IterVal::Pair(_, _) => false,
        }
    }

    fn var_name(&self) -> Option<&str> {
        match self {
            IterVal::Var(s, _) => Some(s.as_str()),
            IterVal::Pair(_, _) => None,
        }
    }

    fn materialize_expr(&self) -> Vec<PreTok> {
        match self {
            IterVal::Var(name, _) => vec![PreTok::ident(name)],
            IterVal::Pair(a, b) => {
                let mut out = Vec::new();
                out.push(PreTok::synth(PreTokKind::LParen, "("));
                out.extend(a.materialize_expr());
                out.push(PreTok::punct(","));
                out.extend(b.materialize_expr());
                out.push(PreTok::synth(PreTokKind::RParen, ")"));
                out
            }
        }
    }

    fn default_ty_toks(&self, driver: &IterDriver, was_mapped: bool) -> Vec<PreTok> {
        if was_mapped {
            return match self {
                IterVal::Var(_, is_ref) => {
                    if *is_ref {
                        lex_pre_tokens("&i64").unwrap()
                    } else {
                        lex_pre_tokens("i64").unwrap()
                    }
                }
                IterVal::Pair(a, b) => {
                    let mut out = vec![PreTok::synth(PreTokKind::LParen, "(")];
                    out.extend(a.default_ty_toks(driver, true));
                    out.push(PreTok::punct(","));
                    out.extend(b.default_ty_toks(driver, true));
                    out.push(PreTok::synth(PreTokKind::RParen, ")"));
                    out
                }
            };
        }
        match (self, driver) {
            (IterVal::Pair(a, b), IterDriver::Zip(sa, sb))
                if matches!(a.as_ref(), IterVal::Var(..)) && matches!(b.as_ref(), IterVal::Var(..)) =>
            {
                let mut out = vec![PreTok::synth(PreTokKind::LParen, "(")];
                out.extend(sa.default_item_ty_toks());
                out.push(PreTok::punct(","));
                out.extend(sb.default_item_ty_toks());
                out.push(PreTok::synth(PreTokKind::RParen, ")"));
                out
            }
            (IterVal::Pair(_, b), _) => {
                // `.enumerate()` outer pair: `(usize, inner)`
                let mut out = vec![PreTok::synth(PreTokKind::LParen, "("), PreTok::ident("usize"), PreTok::punct(",")];
                out.extend(b.default_ty_toks(driver, was_mapped));
                out.push(PreTok::synth(PreTokKind::RParen, ")"));
                out
            }
            (IterVal::Var(_, is_ref), _) => {
                let base = driver.base_kind().default_elem_ty();
                if *is_ref { lex_pre_tokens(&format!("&{}", base)).unwrap() } else { lex_pre_tokens(base).unwrap() }
            }
        }
    }
}

#[derive(Clone, Debug)]
struct ParsedIterChain {
    end: usize,
    driver: IterDriver,
    adapters: Vec<IterAdapter>,
    consumer: Option<IterConsumer>,
}

fn classify_iter_base_method(name: &str) -> Option<(IterBaseKind, usize)> {
    match name {
        "iter" => Some((IterBaseKind::Iter, 0)),
        "iter_mut" => Some((IterBaseKind::IterMut, 0)),
        "keys" => Some((IterBaseKind::BTreeMapKeys, 0)),
        "values" => Some((IterBaseKind::BTreeMapValues, 0)),
        "bytes" => Some((IterBaseKind::Bytes, 0)),
        "chars" => Some((IterBaseKind::Chars, 0)),
        "lines" => Some((IterBaseKind::Lines, 0)),
        "split_whitespace" => Some((IterBaseKind::SplitWhitespace, 0)),
        "split" => Some((IterBaseKind::Split, 1)),
        "windows" => Some((IterBaseKind::Windows, 1)),
        "chunks" => Some((IterBaseKind::Chunks, 1)),
        "chunks_mut" => Some((IterBaseKind::ChunksMut, 1)),
        _ => None,
    }
}

fn refine_iter_base_kind(
    bk: IterBaseKind,
    recv_toks: &[PreTok],
    col_kinds: &HashMap<String, &'static str>,
) -> IterBaseKind {
    if matches!(bk, IterBaseKind::Iter) && recv_toks.len() == 1 && recv_toks[0].kind == PreTokKind::Ident {
        if let Some(&ck) = col_kinds.get(&recv_toks[0].text) {
            if ck == "BTreeMap" {
                return IterBaseKind::BTreeMapIter;
            }
            if ck == "BTreeSet" {
                return IterBaseKind::BTreeSetIter;
            }
        }
    }
    bk
}

/// Split a call argument list on top-level commas, respecting nested delimiters (`()`, `[]`, `{}`),
/// turbofish angle brackets (`::<A, B>`), AND closure parameter lists (`|a, b| ...` / `move |a, b| ...`).
fn split_iter_call_args(toks: &[PreTok]) -> Vec<Vec<PreTok>> {
    let mut parts = Vec::new();
    let mut cur: Vec<PreTok> = Vec::new();
    let mut d = 0usize;
    let mut angle = 0usize;
    let mut in_pipes = false;
    for tok in toks {
        if Delim::from_open(tok.kind).is_some() {
            d += 1;
            cur.push(tok.clone());
        } else if matches!(tok.kind, PreTokKind::RParen | PreTokKind::RBracket | PreTokKind::RBrace) {
            d = d.saturating_sub(1);
            cur.push(tok.clone());
        } else if d == 0 && tok.is_punct("<") && (angle > 0 || cur.last().is_some_and(|p| p.is_punct("::"))) {
            angle += 1;
            cur.push(tok.clone());
        } else if d == 0 && angle > 0 && tok.is_punct(">") {
            angle -= 1;
            cur.push(tok.clone());
        } else if d == 0 && angle > 0 && tok.is_punct(">>") {
            angle = angle.saturating_sub(2);
            cur.push(tok.clone());
        } else if d == 0 && angle == 0 && tok.is_punct("|") {
            if in_pipes {
                in_pipes = false;
            } else if cur.is_empty() || (cur.len() == 1 && cur[0].is_ident("move")) {
                in_pipes = true;
            }
            cur.push(tok.clone());
        } else if d == 0 && angle == 0 && !in_pipes && tok.is_punct(",") {
            parts.push(std::mem::take(&mut cur));
        } else {
            cur.push(tok.clone());
        }
    }
    if !cur.is_empty() {
        parts.push(cur);
    }
    parts
}

/// Parse a closure `|p0, p1| body` (or `move |...| body`) from a token slice.
fn parse_iter_closure(toks: &[PreTok]) -> Option<IterClosure> {
    let mut i = 0usize;
    let n = toks.len();
    if i < n && toks[i].is_ident("move") {
        i += 1;
    }
    if i >= n {
        return None;
    }
    if toks[i].is_punct("||") {
        let body = toks[i + 1..].to_vec();
        if body.is_empty() {
            return None;
        }
        return Some(IterClosure { params: Vec::new(), body });
    }
    if !toks[i].is_punct("|") {
        return None;
    }
    let p_start = i + 1;
    let mut p = p_start;
    let mut d = 0usize;
    while p < n {
        if Delim::from_open(toks[p].kind).is_some() {
            d += 1;
        } else if matches!(toks[p].kind, PreTokKind::RParen | PreTokKind::RBracket | PreTokKind::RBrace) {
            d = d.saturating_sub(1);
        } else if d == 0 && toks[p].is_punct("|") {
            break;
        }
        p += 1;
    }
    if p >= n || !toks[p].is_punct("|") {
        return None;
    }
    let param_toks = &toks[p_start..p];
    let body = toks[p + 1..].to_vec();
    if body.is_empty() {
        return None;
    }
    let raw_params = if param_toks.is_empty() { Vec::new() } else { split_top_level_commas(param_toks) };
    // Strip optional `: Type` annotation on each parameter so `let <pat> = ...;` is valid.
    let mut params = Vec::with_capacity(raw_params.len());
    for rp in raw_params {
        let mut cut = rp.len();
        let mut pd = 0usize;
        for (idx, t) in rp.iter().enumerate() {
            if Delim::from_open(t.kind).is_some() {
                pd += 1;
            } else if matches!(t.kind, PreTokKind::RParen | PreTokKind::RBracket | PreTokKind::RBrace) {
                pd = pd.saturating_sub(1);
            } else if pd == 0 && t.is_punct(":") {
                cut = idx;
                break;
            }
        }
        params.push(rp[..cut].to_vec());
    }
    Some(IterClosure { params, body })
}

/// Skip optional `::<TypeArgs>` turbofish starting at `p`, returning `(Some(type_args), next_p)` or `(None, p)`.
fn parse_opt_turbofish(tokens: &[PreTok], p: usize) -> (Option<Vec<PreTok>>, usize) {
    if p + 2 < tokens.len() && tokens[p].is_punct("::") && tokens[p + 1].is_punct("<") {
        let mut q = p + 2;
        let mut angle = 1usize;
        let mut d = 0usize;
        while q < tokens.len() && angle > 0 {
            if Delim::from_open(tokens[q].kind).is_some() {
                d += 1;
            } else if matches!(tokens[q].kind, PreTokKind::RParen | PreTokKind::RBracket | PreTokKind::RBrace) {
                d = d.saturating_sub(1);
            } else if d == 0 {
                if tokens[q].is_punct("<") {
                    angle += 1;
                } else if tokens[q].is_punct(">") {
                    angle -= 1;
                    if angle == 0 {
                        return (Some(tokens[p + 2..q].to_vec()), q + 1);
                    }
                } else if tokens[q].is_punct(">>") {
                    if angle <= 2 {
                        return (Some(tokens[p + 2..q].to_vec()), q + 1);
                    }
                    angle -= 2;
                }
            }
            q += 1;
        }
    }
    (None, p)
}

/// Check if parenthesized group `tokens[lp..rp_end]` is a range `(a..b)` or `(a..=b)`.
fn is_paren_range(tokens: &[PreTok], lp: usize, rp_end: usize) -> bool {
    if rp_end <= lp + 2 || tokens[lp].kind != PreTokKind::LParen {
        return false;
    }
    let mut d = 0usize;
    for t in &tokens[lp + 1..rp_end - 1] {
        if Delim::from_open(t.kind).is_some() {
            d += 1;
        } else if matches!(t.kind, PreTokKind::RParen | PreTokKind::RBracket | PreTokKind::RBrace) {
            d = d.saturating_sub(1);
        } else if d == 0 && (t.is_punct("..") || t.is_punct("..=")) {
            return true;
        }
    }
    false
}

/// Split a range expression (`a..b`, `a..=b`, optionally wrapped in outer `(...)`) into `(start, end, inclusive)`.
fn split_range_expr(toks: &[PreTok]) -> Option<(Vec<PreTok>, Vec<PreTok>, bool)> {
    let mut s = toks;
    while s.len() >= 2 && s[0].kind == PreTokKind::LParen && skip_balanced_group(s, 0) == s.len() {
        s = &s[1..s.len() - 1];
    }
    let mut d = 0usize;
    for (idx, t) in s.iter().enumerate() {
        if Delim::from_open(t.kind).is_some() {
            d += 1;
        } else if matches!(t.kind, PreTokKind::RParen | PreTokKind::RBracket | PreTokKind::RBrace) {
            d = d.saturating_sub(1);
        } else if d == 0 && (t.is_punct("..") || t.is_punct("..=")) {
            if idx == 0 || idx + 1 >= s.len() {
                return None;
            }
            return Some((s[..idx].to_vec(), s[idx + 1..].to_vec(), t.is_punct("..=")));
        }
    }
    None
}

/// Strip a single trailing zero-arg method call `.name()` from `toks`, returning the prefix slice.
fn strip_trailing_zero_arg_method<'a>(toks: &'a [PreTok], name: &str) -> Option<&'a [PreTok]> {
    let n = toks.len();
    if n >= 4
        && toks[n - 4].is_punct(".")
        && toks[n - 3].is_ident(name)
        && toks[n - 2].kind == PreTokKind::LParen
        && toks[n - 1].kind == PreTokKind::RParen
    {
        Some(&toks[..n - 4])
    } else {
        None
    }
}

/// Parse a simple iterator source expression (for arguments to `.zip(...)` and `.chain(...)`).
/// Supports ranges (`a..b`, `a..=b`, `(a..b)`), `.iter()`, `.iter_mut()`, `.bytes()`, `.chars()`,
/// `.lines()`, `.split_whitespace()`, `.split(p)`, `.windows(k)`, `.chunks(k)`, `.chunks_mut(k)`,
/// plus optional trailing `.rev()` and `.copied()` / `.cloned()`.
fn parse_simple_iter_src(toks: &[PreTok], col_kinds: &HashMap<String, &'static str>) -> Option<SimpleIterSrc> {
    if toks.is_empty() {
        return None;
    }
    let mut core = toks;
    let mut is_rev = false;
    let mut is_copied = false;
    loop {
        if !is_copied {
            if let Some(p) = strip_trailing_zero_arg_method(core, "copied")
                .or_else(|| strip_trailing_zero_arg_method(core, "cloned"))
            {
                is_copied = true;
                core = p;
                continue;
            }
        }
        if !is_rev {
            if let Some(p) = strip_trailing_zero_arg_method(core, "rev") {
                is_rev = true;
                core = p;
                continue;
            }
        }
        break;
    }

    if let Some((start_t, end_t, incl)) = split_range_expr(core) {
        let mut src = Vec::new();
        src.push(PreTok::synth(PreTokKind::LParen, "("));
        src.extend(start_t.iter().cloned());
        src.push(PreTok::punct(if incl { "..=" } else { ".." }));
        src.extend(end_t.iter().cloned());
        src.push(PreTok::synth(PreTokKind::RParen, ")"));
        if is_rev {
            src.extend(lex_pre_tokens(".rev()").unwrap());
        }
        return Some(SimpleIterSrc {
            source_toks: src,
            kind: IterBaseKind::Range,
            recv_toks: Vec::new(),
            is_rev,
            is_copied: false,
            range_parts: Some((start_t, end_t, incl)),
        });
    }

    // Find top-level `.method(args)` at the very end of `core`.
    let n = core.len();
    if n < 4 || core[n - 1].kind != PreTokKind::RParen {
        return None;
    }
    // Locate matching `(` for trailing `)`
    let mut depth = 0usize;
    let mut lp = None;
    for idx in (0..n).rev() {
        if matches!(core[idx].kind, PreTokKind::RParen | PreTokKind::RBracket | PreTokKind::RBrace) {
            depth += 1;
        } else if Delim::from_open(core[idx].kind).is_some() {
            depth = depth.saturating_sub(1);
            if depth == 0 {
                lp = Some(idx);
                break;
            }
        }
    }
    let lp = lp?;
    if lp < 2 || !core[lp - 2].is_punct(".") || core[lp - 1].kind != PreTokKind::Ident {
        return None;
    }
    let mname = core[lp - 1].text.as_str();
    let (raw_bk, arity) = classify_iter_base_method(mname)?;
    let inner = &core[lp + 1..n - 1];
    let argc = if inner.is_empty() { 0 } else { split_top_level_commas(inner).len() };
    if argc != arity {
        return None;
    }
    let recv_toks = core[..lp - 2].to_vec();
    if recv_toks.is_empty() {
        return None;
    }
    let bk = refine_iter_base_kind(raw_bk, &recv_toks, col_kinds);
    if is_rev && !bk.supports_native_rev() {
        return None;
    }
    let mut src = core.to_vec();
    if is_rev {
        src.extend(lex_pre_tokens(".rev()").unwrap());
    }
    Some(SimpleIterSrc { source_toks: src, kind: bk, recv_toks, is_rev, is_copied, range_parts: None })
}

/// Try to parse an iterator chain starting at `tokens[start]`.
/// When `want_consumer` is true, requires a terminal consumer (`.sum()`, `.count()`, `.any()`, etc.).
/// When `want_consumer` is false (used for `for x in <chain>`), requires a non-native adapter/driver or BTree iter.
fn try_parse_iter_chain(
    tokens: &[PreTok],
    start: usize,
    want_consumer: bool,
    col_kinds: &HashMap<String, &'static str>,
) -> Option<ParsedIterChain> {
    let n = tokens.len();
    if start >= n {
        return None;
    }
    // Never start mid-postfix (after `.` or `::`) or on a keyword/operator.
    if start > 0 && (tokens[start - 1].is_punct(".") || tokens[start - 1].is_punct("::")) {
        return None;
    }

    let mut base_src: Option<SimpleIterSrc> = None;
    let mut base_end = start;

    if tokens[start].kind == PreTokKind::LParen {
        let rp_end = skip_balanced_group(tokens, start);
        if is_paren_range(tokens, start, rp_end) && rp_end < n && tokens[rp_end].is_punct(".") {
            let rp = split_range_expr(&tokens[start..rp_end]);
            base_src = Some(SimpleIterSrc {
                source_toks: tokens[start..rp_end].to_vec(),
                kind: IterBaseKind::Range,
                recv_toks: Vec::new(),
                is_rev: false,
                is_copied: false,
                range_parts: rp,
            });
            base_end = rp_end;
        }
    }

    if base_src.is_none() {
        // Parse primary expression followed by postfix accesses until a base iterator method is found.
        let mut p = start;
        match tokens[p].kind {
            PreTokKind::LParen | PreTokKind::LBracket => {
                p = skip_balanced_group(tokens, p);
            }
            PreTokKind::String => {
                p += 1;
            }
            PreTokKind::Ident if !is_rust_keyword_or_prim(&tokens[p].text) || tokens[p].is_ident("self") => {
                p += 1;
                while p + 1 < n && tokens[p].is_punct("::") {
                    if tokens[p + 1].is_punct("<") {
                        let (_, np) = parse_opt_turbofish(tokens, p);
                        if np == p {
                            break;
                        }
                        p = np;
                    } else if tokens[p + 1].kind == PreTokKind::Ident {
                        p += 2;
                    } else {
                        break;
                    }
                }
            }
            _ => return None,
        }
        while p < n {
            if tokens[p].kind == PreTokKind::LParen || tokens[p].kind == PreTokKind::LBracket {
                p = skip_balanced_group(tokens, p);
            } else if tokens[p].is_punct(".") && p + 1 < n {
                if tokens[p + 1].kind == PreTokKind::Int {
                    p += 2;
                    continue;
                }
                if tokens[p + 1].kind != PreTokKind::Ident {
                    break;
                }
                let mname = tokens[p + 1].text.as_str();
                let (tf, after_tf) = parse_opt_turbofish(tokens, p + 2);
                if after_tf < n && tokens[after_tf].kind == PreTokKind::LParen {
                    let after_call = skip_balanced_group(tokens, after_tf);
                    if tf.is_none() {
                        if let Some((raw_bk, arity)) = classify_iter_base_method(mname) {
                            let inner = &tokens[after_tf + 1..after_call - 1];
                            let argc = if inner.is_empty() { 0 } else { split_top_level_commas(inner).len() };
                            if argc == arity {
                                let recv_toks = tokens[start..p].to_vec();
                                let bk = refine_iter_base_kind(raw_bk, &recv_toks, col_kinds);
                                base_src = Some(SimpleIterSrc {
                                    source_toks: tokens[start..after_call].to_vec(),
                                    kind: bk,
                                    recv_toks,
                                    is_rev: false,
                                    is_copied: false,
                                    range_parts: None,
                                });
                                base_end = after_call;
                                break;
                            }
                        }
                    }
                    p = after_call;
                } else {
                    p += 2;
                }
            } else {
                break;
            }
        }
    }

    let mut driver = IterDriver::Single(base_src?);
    let mut cur = base_end;
    let mut adapters: Vec<IterAdapter> = Vec::new();
    let mut consumer: Option<IterConsumer> = None;

    while cur + 2 < n && tokens[cur].is_punct(".") && tokens[cur + 1].kind == PreTokKind::Ident {
        let mname = tokens[cur + 1].text.as_str();
        let (tf, after_tf) = parse_opt_turbofish(tokens, cur + 2);
        if after_tf >= n || tokens[after_tf].kind != PreTokKind::LParen {
            break;
        }
        let after_call = skip_balanced_group(tokens, after_tf);
        let arg_slice = &tokens[after_tf + 1..after_call - 1];
        let parts = if arg_slice.is_empty() { Vec::new() } else { split_iter_call_args(arg_slice) };

        match mname {
            "rev" if tf.is_none() && parts.is_empty() && adapters.is_empty() => {
                if let IterDriver::Single(ref mut s) = driver {
                    if !s.is_rev && s.kind.supports_native_rev() {
                        s.is_rev = true;
                        s.source_toks.extend_from_slice(&tokens[cur..after_call]);
                        cur = after_call;
                        continue;
                    }
                }
                break;
            }
            "zip" if tf.is_none() && parts.len() == 1 => {
                let can_zip_ad =
                    adapters.is_empty() || (adapters.len() == 1 && matches!(adapters[0], IterAdapter::Copied));
                if !can_zip_ad {
                    break;
                }
                let lhs_ok = matches!(&driver, IterDriver::Single(s) if s.supports_zip());
                if !lhs_ok {
                    break;
                }
                let Some(rhs) = parse_simple_iter_src(&parts[0], col_kinds) else {
                    break;
                };
                if !rhs.supports_zip() {
                    break;
                }
                let IterDriver::Single(mut lhs) = driver else { unreachable!() };
                if !adapters.is_empty() {
                    lhs.is_copied = true;
                    adapters.clear();
                }
                driver = IterDriver::Zip(lhs, rhs);
                cur = after_call;
            }
            "chain" if tf.is_none() && parts.len() == 1 => {
                let can_chain_ad =
                    adapters.is_empty() || (adapters.len() == 1 && matches!(adapters[0], IterAdapter::Copied));
                if !can_chain_ad {
                    break;
                }
                if !matches!(driver, IterDriver::Single(_) | IterDriver::Chain(_)) {
                    break;
                }
                let Some(rhs) = parse_simple_iter_src(&parts[0], col_kinds) else {
                    break;
                };
                if rhs.is_copied && adapters.is_empty() {
                    adapters.push(IterAdapter::Copied);
                }
                driver = match driver {
                    IterDriver::Single(lhs) => IterDriver::Chain(vec![lhs, rhs]),
                    IterDriver::Chain(mut v) => {
                        v.push(rhs);
                        IterDriver::Chain(v)
                    }
                    _ => unreachable!(),
                };
                cur = after_call;
            }
            "copied" | "cloned" if tf.is_none() && parts.is_empty() => {
                adapters.push(IterAdapter::Copied);
                cur = after_call;
            }
            "enumerate" if tf.is_none() && parts.is_empty() => {
                adapters.push(IterAdapter::Enumerate);
                cur = after_call;
            }
            "skip" if tf.is_none() && parts.len() == 1 => {
                adapters.push(IterAdapter::Skip(parts[0].clone()));
                cur = after_call;
            }
            "take" if tf.is_none() && parts.len() == 1 => {
                adapters.push(IterAdapter::Take(parts[0].clone()));
                cur = after_call;
            }
            "step_by" if tf.is_none() && parts.len() == 1 => {
                adapters.push(IterAdapter::StepBy(parts[0].clone()));
                cur = after_call;
            }
            "filter" if tf.is_none() && parts.len() == 1 => {
                let cl = parse_iter_closure(&parts[0])?;
                if cl.params.len() != 1 {
                    return None;
                }
                adapters.push(IterAdapter::Filter(cl));
                cur = after_call;
            }
            "map" if tf.is_none() && parts.len() == 1 => {
                let cl = parse_iter_closure(&parts[0])?;
                if cl.params.len() != 1 {
                    return None;
                }
                adapters.push(IterAdapter::Map(cl));
                cur = after_call;
            }
            "filter_map" if tf.is_none() && parts.len() == 1 => {
                let cl = parse_iter_closure(&parts[0])?;
                if cl.params.len() != 1 {
                    return None;
                }
                adapters.push(IterAdapter::FilterMap(cl));
                cur = after_call;
            }
            "flat_map" if tf.is_none() && parts.len() == 1 => {
                let cl = parse_iter_closure(&parts[0])?;
                if cl.params.len() != 1 {
                    return None;
                }
                adapters.push(IterAdapter::FlatMap(cl));
                cur = after_call;
            }
            "flatten" if tf.is_none() && parts.is_empty() => {
                adapters.push(IterAdapter::Flatten);
                cur = after_call;
            }
            "sum" if want_consumer && parts.is_empty() => {
                consumer = Some(IterConsumer::Sum(tf));
                cur = after_call;
                break;
            }
            "product" if want_consumer && parts.is_empty() => {
                consumer = Some(IterConsumer::Product(tf));
                cur = after_call;
                break;
            }
            "count" if want_consumer && tf.is_none() && parts.is_empty() => {
                consumer = Some(IterConsumer::Count);
                cur = after_call;
                break;
            }
            "any" if want_consumer && tf.is_none() && parts.len() == 1 => {
                let cl = parse_iter_closure(&parts[0])?;
                if cl.params.len() != 1 {
                    return None;
                }
                consumer = Some(IterConsumer::Any(cl));
                cur = after_call;
                break;
            }
            "all" if want_consumer && tf.is_none() && parts.len() == 1 => {
                let cl = parse_iter_closure(&parts[0])?;
                if cl.params.len() != 1 {
                    return None;
                }
                consumer = Some(IterConsumer::All(cl));
                cur = after_call;
                break;
            }
            "position" if want_consumer && tf.is_none() && parts.len() == 1 => {
                let cl = parse_iter_closure(&parts[0])?;
                if cl.params.len() != 1 {
                    return None;
                }
                consumer = Some(IterConsumer::Position(cl));
                cur = after_call;
                break;
            }
            "find" if want_consumer && tf.is_none() && parts.len() == 1 => {
                let cl = parse_iter_closure(&parts[0])?;
                if cl.params.len() != 1 {
                    return None;
                }
                consumer = Some(IterConsumer::Find(cl));
                cur = after_call;
                break;
            }
            "fold" if want_consumer && tf.is_none() && parts.len() == 2 => {
                let cl = parse_iter_closure(&parts[1])?;
                if cl.params.len() != 2 {
                    return None;
                }
                consumer = Some(IterConsumer::Fold(parts[0].clone(), cl));
                cur = after_call;
                break;
            }
            "for_each" if want_consumer && tf.is_none() && parts.len() == 1 => {
                let cl = parse_iter_closure(&parts[0])?;
                if cl.params.len() != 1 {
                    return None;
                }
                consumer = Some(IterConsumer::ForEach(cl));
                cur = after_call;
                break;
            }
            "collect" if want_consumer && parts.is_empty() => {
                consumer = Some(IterConsumer::Collect(tf));
                cur = after_call;
                break;
            }
            "min" if want_consumer && tf.is_none() && parts.is_empty() => {
                consumer = Some(IterConsumer::Min);
                cur = after_call;
                break;
            }
            "max" if want_consumer && tf.is_none() && parts.is_empty() => {
                consumer = Some(IterConsumer::Max);
                cur = after_call;
                break;
            }
            "nth" if want_consumer && tf.is_none() && parts.len() == 1 => {
                consumer = Some(IterConsumer::Nth(parts[0].clone()));
                cur = after_call;
                break;
            }
            "last" if want_consumer && tf.is_none() && parts.is_empty() => {
                consumer = Some(IterConsumer::Last);
                cur = after_call;
                break;
            }
            _ => break,
        }
    }

    if want_consumer {
        consumer.as_ref()?;
    } else if let IterDriver::Single(ref s) = driver {
        if !s.kind.is_btree_kind()
            && (adapters.is_empty() || (adapters.len() == 1 && matches!(adapters[0], IterAdapter::Enumerate)))
        {
            // Pure `base.enumerate()` (or plain `base`) is handled natively by `frontend.metal`!
            return None;
        }
    }

    Some(ParsedIterChain { end: cur, driver, adapters, consumer })
}

/// Emit `let <pat> = <val>;` bindings for a closure parameter (handling `&x`, `&&x`, `(i, &x)`, `&(i, &x)`, `(i, (&x, &y))`, `_`).
fn emit_iter_val_bind(pat: &[PreTok], val: &IterVal, extra_ref: bool, out: &mut Vec<PreTok>) {
    if pat.is_empty() {
        return;
    }
    // Count leading `&` / `&&` on pattern
    let mut amps = 0usize;
    let mut p = 0usize;
    while p < pat.len() {
        if pat[p].is_punct("&&") {
            amps += 2;
            p += 1;
        } else if pat[p].is_punct("&") {
            amps += 1;
            p += 1;
        } else {
            break;
        }
    }
    let rest = &pat[p..];
    if rest.is_empty() || (rest.len() == 1 && rest[0].is_ident("_")) {
        return;
    }
    // Tuple pattern `(p0, p1)` matching `.enumerate()` or `.zip()` without allocating a tuple!
    if let IterVal::Pair(lhs, rhs) = val {
        if rest.len() >= 2 && rest[0].kind == PreTokKind::LParen && rest[rest.len() - 1].kind == PreTokKind::RParen {
            let elems = split_top_level_commas(&rest[1..rest.len() - 1]);
            if elems.len() == 2 {
                // Outer `&` (if present) absorbed `extra_ref`; otherwise pass `extra_ref` down to elements.
                let elem_extra = extra_ref && amps == 0;
                emit_iter_val_bind(&elems[0], lhs, elem_extra, out);
                emit_iter_val_bind(&elems[1], rhs, elem_extra, out);
                return;
            }
        }
        // Single identifier bound to a virtual pair: materialize `(lhs, rhs)` tuple on demand!
        let eff_ref = if extra_ref { 1isize } else { 0isize };
        let net_deref = (amps as isize) - eff_ref;
        out.push(PreTok::ident("let"));
        out.extend_from_slice(rest);
        out.push(PreTok::punct("="));
        if net_deref < 0 {
            out.push(PreTok::punct("&"));
        } else {
            for _ in 0..net_deref {
                out.push(PreTok::punct("*"));
            }
        }
        out.extend(val.materialize_expr());
        out.push(PreTok::punct(";"));
        return;
    }
    let item_var = val.var_name().unwrap();
    let eff_ref = if extra_ref { 1isize } else { 0isize };
    let net_deref = (amps as isize) - eff_ref;
    out.push(PreTok::ident("let"));
    out.extend_from_slice(rest);
    out.push(PreTok::punct("="));
    if net_deref < 0 {
        out.push(PreTok::punct("&"));
    } else {
        for _ in 0..net_deref {
            out.push(PreTok::punct("*"));
        }
    }
    out.push(PreTok::ident(item_var));
    out.push(PreTok::punct(";"));
}

fn emit_iter_pat_bind(pat: &[PreTok], item_var: &str, enum_var: Option<&str>, extra_ref: bool, out: &mut Vec<PreTok>) {
    let v = IterVal::Var(item_var.to_string(), false);
    let val = match enum_var {
        Some(ev) => IterVal::Pair(Box::new(IterVal::Var(ev.to_string(), false)), Box::new(v)),
        None => v,
    };
    emit_iter_val_bind(pat, &val, extra_ref, out);
}

fn emit_closure_eval_block(body: &[PreTok], out: &mut Vec<PreTok>) {
    if body.len() >= 2 && body[0].kind == PreTokKind::LBrace && skip_balanced_group(body, 0) == body.len() {
        out.extend_from_slice(&body[1..body.len() - 1]);
    } else {
        out.push(PreTok::synth(PreTokKind::LParen, "("));
        out.extend_from_slice(body);
        out.push(PreTok::synth(PreTokKind::RParen, ")"));
    }
}

fn extract_option_inner_ty(hint: Option<&[PreTok]>) -> Option<Vec<PreTok>> {
    let h = hint?;
    if h.len() >= 4 && h[0].is_ident("Option") && h[1].is_punct("<") && h[h.len() - 1].is_punct(">") {
        Some(h[2..h.len() - 1].to_vec())
    } else {
        None
    }
}

fn extract_vec_inner_ty(ty: &[PreTok]) -> Option<Vec<PreTok>> {
    if ty.len() >= 4 && ty[0].is_ident("Vec") && ty[1].is_punct("<") && ty[ty.len() - 1].is_punct(">") {
        Some(ty[2..ty.len() - 1].to_vec())
    } else {
        None
    }
}

fn ty_default_zero_str(ty: &[PreTok]) -> &'static str {
    if ty.len() == 1 && ty[0].kind == PreTokKind::Ident {
        match ty[0].text.as_str() {
            "f64" | "f32" => "0.0",
            "bool" => "false",
            "char" => "'\\0'",
            _ => "0",
        }
    } else {
        "0"
    }
}

fn is_simple_lvalue_toks(toks: &[PreTok]) -> bool {
    !toks.is_empty()
        && toks[0].kind == PreTokKind::Ident
        && toks.iter().all(|t| matches!(t.kind, PreTokKind::Ident | PreTokKind::Int) || t.is_punct("."))
}

/// Rewrite unlabeled `break` statements at outer loop depth (skipping nested `for`/`while`/`loop` bodies)
/// into `break '<lbl>` so `for x in a.iter().chain(b.iter()) { ... break; }` exits all segments cleanly.
fn rewrite_unlabeled_breaks(toks: &[PreTok], lbl: &str) -> Vec<PreTok> {
    let mut out = Vec::with_capacity(toks.len());
    let n = toks.len();
    let mut i = 0usize;
    while i < n {
        if toks[i].is_ident("for") || toks[i].is_ident("while") || toks[i].is_ident("loop") {
            let mut lb = i + 1;
            let mut d = 0usize;
            while lb < n {
                if toks[lb].kind == PreTokKind::LBrace && d == 0 {
                    break;
                }
                if Delim::from_open(toks[lb].kind).is_some() {
                    d += 1;
                } else if matches!(toks[lb].kind, PreTokKind::RParen | PreTokKind::RBracket | PreTokKind::RBrace) {
                    d = d.saturating_sub(1);
                }
                lb += 1;
            }
            if lb < n && toks[lb].kind == PreTokKind::LBrace {
                let rb_end = skip_balanced_group(toks, lb);
                out.extend_from_slice(&toks[i..rb_end]);
                i = rb_end;
                continue;
            }
        }
        if toks[i].is_ident("break") && !(i + 1 < n && toks[i + 1].kind == PreTokKind::Lifetime) {
            out.push(toks[i].clone());
            out.push(PreTok::synth(PreTokKind::Lifetime, lbl));
            i += 1;
            continue;
        }
        out.push(toks[i].clone());
        i += 1;
    }
    out
}

/// Prepare one side of `.zip()` for iteration: emits pre-loop bindings (`len`, optional range cursor,
/// optional `as_bytes()` slice, or temp receiver) and returns `(elem_var, init_is_ref, len_var_or_none,
/// char_bytes_and_pos_or_none, step_stmt_tokens)`.
struct ZipSidePlan {
    elem_var: String,
    is_ref: bool,
    len_var: Option<String>,
    char_cursor: Option<(String, String)>, // (bytes_var, pos_var)
    /// Tokens emitted at the top of the loop body to bind `elem_var` and advance this side's cursor.
    body_head: Vec<PreTok>,
}

fn prepare_zip_side(
    src: &SimpleIterSrc,
    idx_var: &str,
    min_len_var: Option<&str>,
    uid: &mut usize,
    pre: &mut Vec<PreTok>,
) -> ZipSidePlan {
    let elem_var = format!("__it_ze_{}", *uid);
    let id = *uid;
    *uid += 1;

    match src.kind {
        IterBaseKind::Range => {
            let (st_t, en_t, incl) = src.range_parts.as_ref().expect("range_parts");
            let sv = format!("__it_zs_{}", id);
            let ev = format!("__it_ze_end_{}", id);
            let lv = format!("__it_zl_{}", id);
            let cv = format!("__it_zc_{}", id);
            pre.extend(lex_pre_tokens(&format!("let {} = (", sv)).unwrap());
            pre.extend(st_t.iter().cloned());
            pre.extend(lex_pre_tokens(&format!("); let {} = (", ev)).unwrap());
            pre.extend(en_t.iter().cloned());
            if *incl {
                pre.extend(
                    lex_pre_tokens(&format!(
                        "); let {}: usize = if {} >= {} {{ ({} - {}) as usize + 1usize }} else {{ 0usize }};",
                        lv, ev, sv, ev, sv
                    ))
                    .unwrap(),
                );
            } else {
                pre.extend(
                    lex_pre_tokens(&format!(
                        "); let {}: usize = if {} > {} {{ ({} - {}) as usize }} else {{ 0usize }};",
                        lv, ev, sv, ev, sv
                    ))
                    .unwrap(),
                );
            }
            let init_expr = if src.is_rev {
                if *incl {
                    format!("let mut {} = {};", cv, ev)
                } else {
                    format!("let mut {} = if {} > 0usize {{ {} - 1 }} else {{ {} }};", cv, lv, ev, sv)
                }
            } else {
                format!("let mut {} = {};", cv, sv)
            };
            pre.extend(lex_pre_tokens(&init_expr).unwrap());
            let mut body_head = Vec::new();
            let step_op = if src.is_rev { "-=" } else { "+=" };
            let bound = min_len_var.unwrap_or(&lv);
            body_head.extend(
                lex_pre_tokens(&format!(
                    "let {} = {}; if {} + 1usize < {} {{ {} {} 1; }}",
                    elem_var, cv, idx_var, bound, cv, step_op
                ))
                .unwrap(),
            );
            ZipSidePlan { elem_var, is_ref: false, len_var: Some(lv), char_cursor: None, body_head }
        }
        IterBaseKind::Iter | IterBaseKind::IterMut => {
            let lv = format!("__it_zl_{}", id);
            let is_mut = matches!(src.kind, IterBaseKind::IterMut);
            let recv_toks: Vec<PreTok> = if is_simple_lvalue_toks(&src.recv_toks) {
                src.recv_toks.clone()
            } else {
                let rv = format!("__it_zr_{}", id);
                let kw = if is_mut { "let mut" } else { "let" };
                pre.extend(lex_pre_tokens(&format!("{} {} = (", kw, rv)).unwrap());
                pre.extend(src.recv_toks.iter().cloned());
                pre.extend(lex_pre_tokens(");").unwrap());
                vec![PreTok::ident(&rv)]
            };
            pre.extend(lex_pre_tokens(&format!("let {}: usize = ", lv)).unwrap());
            pre.extend(recv_toks.iter().cloned());
            pre.extend(lex_pre_tokens(".len();").unwrap());
            let mut body_head = Vec::new();
            let prefix = if src.is_copied {
                ""
            } else if is_mut {
                "&mut "
            } else {
                "&"
            };
            body_head.extend(lex_pre_tokens(&format!("let {} = {}", elem_var, prefix)).unwrap());
            body_head.extend(recv_toks);
            if src.is_rev {
                body_head.extend(lex_pre_tokens(&format!("[{} - 1usize - {}];", lv, idx_var)).unwrap());
            } else {
                body_head.extend(lex_pre_tokens(&format!("[{}];", idx_var)).unwrap());
            }
            ZipSidePlan { elem_var, is_ref: !src.is_copied, len_var: Some(lv), char_cursor: None, body_head }
        }
        IterBaseKind::Bytes => {
            let bv = format!("__it_zbs_{}", id);
            let lv = format!("__it_zl_{}", id);
            pre.extend(lex_pre_tokens(&format!("let {} = (", bv)).unwrap());
            pre.extend(src.recv_toks.iter().cloned());
            pre.extend(lex_pre_tokens(&format!(").as_bytes(); let {}: usize = {}.len();", lv, bv)).unwrap());
            let mut body_head = Vec::new();
            if src.is_rev {
                body_head.extend(
                    lex_pre_tokens(&format!("let {} = {}[{} - 1usize - {}];", elem_var, bv, lv, idx_var)).unwrap(),
                );
            } else {
                body_head.extend(lex_pre_tokens(&format!("let {} = {}[{}];", elem_var, bv, idx_var)).unwrap());
            }
            ZipSidePlan { elem_var, is_ref: false, len_var: Some(lv), char_cursor: None, body_head }
        }
        IterBaseKind::Chars => {
            let bv = format!("__it_zbs_{}", id);
            let pv = format!("__it_zp_{}", id);
            let b0 = format!("__it_zb0_{}", id);
            let cp = format!("__it_zcp_{}", id);
            pre.extend(lex_pre_tokens(&format!("let {} = (", bv)).unwrap());
            pre.extend(src.recv_toks.iter().cloned());
            pre.extend(lex_pre_tokens(&format!(").as_bytes(); let mut {}: usize = 0usize;", pv)).unwrap());
            let body_head = lex_pre_tokens(&format!(
                "let {}: u32 = {}[{}] as u32; \
                 let {}: u32 = if {} < 0x80u32 {{ {} += 1usize; {} }} \
                 else if {} < 0xE0u32 && {} + 1usize < {}.len() {{ \
                     let __c = (({} & 0x1Fu32) << 6) | (({}[{} + 1usize] as u32) & 0x3Fu32); \
                     {} += 2usize; __c \
                 }} else if {} < 0xF0u32 && {} + 2usize < {}.len() {{ \
                     let __c = (({} & 0x0Fu32) << 12) | ((({}[{} + 1usize] as u32) & 0x3Fu32) << 6) | (({}[{} + 2usize] as u32) & 0x3Fu32); \
                     {} += 3usize; __c \
                 }} else if {} + 3usize < {}.len() {{ \
                     let __c = (({} & 0x07u32) << 18) | ((({}[{} + 1usize] as u32) & 0x3Fu32) << 12) | ((({}[{} + 2usize] as u32) & 0x3Fu32) << 6) | (({}[{} + 3usize] as u32) & 0x3Fu32); \
                     {} += 4usize; __c \
                 }} else {{ {} += 1usize; 0xFFFDu32 }}; \
                 let {}: char = {} as char;",
                b0, bv, pv,
                cp, b0, pv, b0,
                b0, pv, bv, b0, bv, pv, pv,
                b0, pv, bv, b0, bv, pv, bv, pv, pv,
                pv, bv, b0, bv, pv, bv, pv, bv, pv, pv,
                pv,
                elem_var, cp
            ))
            .unwrap();
            ZipSidePlan { elem_var, is_ref: false, len_var: None, char_cursor: Some((bv, pv)), body_head }
        }
        IterBaseKind::BTreeMapKeys | IterBaseKind::BTreeMapValues | IterBaseKind::BTreeSetIter => {
            let lv = format!("__it_zl_{}", id);
            let recv_toks = src.recv_toks.clone();
            pre.extend(lex_pre_tokens(&format!("let {}: usize = ", lv)).unwrap());
            pre.extend(recv_toks.iter().cloned());
            pre.extend(lex_pre_tokens(".len();").unwrap());
            let mut body_head = Vec::new();
            let idx_expr = if src.is_rev { format!("{} - 1usize - {}", lv, idx_var) } else { idx_var.to_string() };
            match src.kind {
                IterBaseKind::BTreeMapKeys => {
                    let kv = format!("__it_zbkv_{}", id);
                    body_head.extend(lex_pre_tokens(&format!("let {} = ", kv)).unwrap());
                    body_head.extend(recv_toks);
                    body_head.extend(lex_pre_tokens(&format!(".__eris_key_opt_at({}).unwrap();", idx_expr)).unwrap());
                    if src.is_copied {
                        body_head.extend(lex_pre_tokens(&format!("let {} = {};", elem_var, kv)).unwrap());
                    } else {
                        body_head.extend(lex_pre_tokens(&format!("let {} = &{};", elem_var, kv)).unwrap());
                    }
                }
                IterBaseKind::BTreeMapValues => {
                    let deref = if src.is_copied { "*" } else { "" };
                    body_head.extend(lex_pre_tokens(&format!("let {} = {}", elem_var, deref)).unwrap());
                    body_head.extend(recv_toks);
                    body_head.extend(lex_pre_tokens(&format!(".__eris_val_ref_at({});", idx_expr)).unwrap());
                }
                IterBaseKind::BTreeSetIter => {
                    let deref = if src.is_copied { "*" } else { "" };
                    body_head.extend(lex_pre_tokens(&format!("let {} = {}", elem_var, deref)).unwrap());
                    body_head.extend(recv_toks);
                    body_head.extend(lex_pre_tokens(&format!(".__eris_ref_at({});", idx_expr)).unwrap());
                }
                _ => unreachable!(),
            }
            ZipSidePlan { elem_var, is_ref: !src.is_copied, len_var: Some(lv), char_cursor: None, body_head }
        }
        _ => unreachable!("unsupported zip side"),
    }
}

fn flat_map_body_yields_ref(body: &[PreTok]) -> bool {
    let n = body.len();
    if n >= 4
        && body[n - 4].is_punct(".")
        && matches!(body[n - 3].text.as_str(), "iter" | "iter_mut" | "keys" | "values")
        && body[n - 2].kind == PreTokKind::LParen
        && body[n - 1].kind == PreTokKind::RParen
    {
        return true;
    }
    if n >= 8
        && body[n - 4].is_punct(".")
        && body[n - 3].is_ident("rev")
        && body[n - 2].kind == PreTokKind::LParen
        && body[n - 1].kind == PreTokKind::RParen
    {
        return flat_map_body_yields_ref(&body[..n - 4]);
    }
    false
}

fn chain_needs_nested_break_label(chain: &ParsedIterChain) -> bool {
    let mut prev_map_opt = false;
    for ad in &chain.adapters {
        match ad {
            IterAdapter::Map(cl) => {
                prev_map_opt = cl.body.iter().any(|t| t.is_ident("Some") || t.is_ident("None"));
            }
            IterAdapter::FlatMap(_) => return true,
            IterAdapter::Flatten => {
                if !prev_map_opt {
                    return true;
                }
                prev_map_opt = false;
            }
            _ => {
                prev_map_opt = false;
            }
        }
    }
    false
}

fn emit_iter_adapters(
    chain: &ParsedIterChain,
    init_val: IterVal,
    break_lbl: Option<&str>,
    uid: &mut usize,
    pre: &mut Vec<PreTok>,
    body: &mut Vec<PreTok>,
) -> (IterVal, bool, usize) {
    let mut cur_val = init_val;
    let mut was_mapped = false;
    let mut prev_map_opt = false;
    let mut open_nested = 0usize;
    let brk = match break_lbl {
        Some(l) => format!("break {};", l),
        None => "break;".to_string(),
    };

    for ad in &chain.adapters {
        match ad {
            IterAdapter::Copied => {
                if let IterVal::Var(ref cv, true) = cur_val {
                    let nv = format!("__it_{}", *uid);
                    *uid += 1;
                    body.extend(lex_pre_tokens(&format!("let {} = *{};", nv, cv)).unwrap());
                    cur_val = IterVal::Var(nv, false);
                }
                prev_map_opt = false;
            }
            IterAdapter::Enumerate => {
                let cnt = format!("__it_ec_{}", *uid);
                let idx = format!("__it_ei_{}", *uid);
                *uid += 1;
                pre.extend(lex_pre_tokens(&format!("let mut {}: usize = 0;", cnt)).unwrap());
                body.extend(lex_pre_tokens(&format!("let {} = {}; {} += 1;", idx, cnt, cnt)).unwrap());
                cur_val = IterVal::Pair(Box::new(IterVal::Var(idx, false)), Box::new(cur_val));
                prev_map_opt = false;
            }
            IterAdapter::Skip(expr) => {
                let sv = format!("__it_sk_{}", *uid);
                *uid += 1;
                pre.extend(lex_pre_tokens(&format!("let mut {}: usize = (", sv)).unwrap());
                pre.extend(expr.iter().cloned());
                pre.extend(lex_pre_tokens(") as usize;").unwrap());
                body.extend(lex_pre_tokens(&format!("if {} > 0 {{ {} -= 1; continue; }}", sv, sv)).unwrap());
            }
            IterAdapter::Take(expr) => {
                let tv = format!("__it_tk_{}", *uid);
                *uid += 1;
                pre.extend(lex_pre_tokens(&format!("let mut {}: usize = (", tv)).unwrap());
                pre.extend(expr.iter().cloned());
                pre.extend(lex_pre_tokens(") as usize;").unwrap());
                body.extend(lex_pre_tokens(&format!("if {} == 0 {{ {} }} {} -= 1;", tv, brk, tv)).unwrap());
            }
            IterAdapter::StepBy(expr) => {
                let sv = format!("__it_sb_{}", *uid);
                let iv = format!("__it_si_{}", *uid);
                let cv = format!("__it_sc_{}", *uid);
                *uid += 1;
                pre.extend(lex_pre_tokens(&format!("let {}: usize = (", sv)).unwrap());
                pre.extend(expr.iter().cloned());
                pre.extend(
                    lex_pre_tokens(&format!(
                        ") as usize; if {} == 0 {{ __eris_trap(1); }} let mut {}: usize = 0;",
                        sv, iv
                    ))
                    .unwrap(),
                );
                body.extend(
                    lex_pre_tokens(&format!(
                        "let {} = {}; {} += 1; if {} % {} != 0 {{ continue; }}",
                        cv, iv, iv, cv, sv
                    ))
                    .unwrap(),
                );
            }
            IterAdapter::Filter(cl) => {
                let pv = format!("__it_fp_{}", *uid);
                *uid += 1;
                body.extend(lex_pre_tokens(&format!("let {} = {{", pv)).unwrap());
                emit_iter_val_bind(&cl.params[0], &cur_val, true, body);
                emit_closure_eval_block(&cl.body, body);
                body.extend(lex_pre_tokens(&format!("}}; if !{} {{ continue; }}", pv)).unwrap());
            }
            IterAdapter::Map(cl) => {
                let nv = format!("__it_{}", *uid);
                *uid += 1;
                body.extend(lex_pre_tokens(&format!("let {} = {{", nv)).unwrap());
                emit_iter_val_bind(&cl.params[0], &cur_val, false, body);
                emit_closure_eval_block(&cl.body, body);
                body.extend(lex_pre_tokens("};").unwrap());
                cur_val = IterVal::Var(nv, false);
                was_mapped = true;
                prev_map_opt = cl.body.iter().any(|t| t.is_ident("Some") || t.is_ident("None"));
            }
            IterAdapter::FilterMap(cl) => {
                let ov = format!("__it_fmo_{}", *uid);
                let nv = format!("__it_{}", *uid);
                *uid += 1;
                body.extend(lex_pre_tokens(&format!("let {} = {{", ov)).unwrap());
                emit_iter_val_bind(&cl.params[0], &cur_val, false, body);
                emit_closure_eval_block(&cl.body, body);
                body.extend(
                    lex_pre_tokens(&format!(
                        "}}; let {} = match {} {{ Some(__fmv) => __fmv, None => {{ continue; }} }};",
                        nv, ov
                    ))
                    .unwrap(),
                );
                cur_val = IterVal::Var(nv, false);
                was_mapped = true;
                prev_map_opt = false;
            }
            IterAdapter::FlatMap(cl) => {
                emit_iter_val_bind(&cl.params[0], &cur_val, false, body);
                let nv = format!("__it_{}", *uid);
                *uid += 1;
                body.push(PreTok::ident("for"));
                body.push(PreTok::ident(&nv));
                body.push(PreTok::ident("in"));
                body.extend(cl.body.iter().cloned());
                body.push(PreTok::synth(PreTokKind::LBrace, "{"));
                open_nested += 1;
                let inner_is_ref = flat_map_body_yields_ref(&cl.body);
                cur_val = IterVal::Var(nv, inner_is_ref);
                was_mapped = true;
                prev_map_opt = false;
            }
            IterAdapter::Flatten => {
                let cv = cur_val.var_name().unwrap_or("__it_0").to_string();
                let nv = format!("__it_{}", *uid);
                *uid += 1;
                if prev_map_opt {
                    body.extend(
                        lex_pre_tokens(&format!(
                            "let {} = match {} {{ Some(__flv) => __flv, None => {{ continue; }} }};",
                            nv, cv
                        ))
                        .unwrap(),
                    );
                    cur_val = IterVal::Var(nv, false);
                } else {
                    body.extend(lex_pre_tokens(&format!("for {} in {}.iter() {{", nv, cv)).unwrap());
                    open_nested += 1;
                    cur_val = IterVal::Var(nv, true);
                }
                was_mapped = true;
                prev_map_opt = false;
            }
        }
    }

    (cur_val, was_mapped, open_nested)
}

/// Prepare driver preamble & initial `IterVal` plus break label (for `Chain` or `FlatMap`/`Flatten`),
/// then emit the driver loop(s) wrapping `loop_body`.
struct PreparedDriver {
    init_val: IterVal,
    break_lbl: Option<String>,
    loop_kind: PreparedLoopKind,
}

enum PreparedLoopKind {
    SingleFor { init_var: String, source_toks: Vec<PreTok>, body_head: Vec<PreTok>, outer_lbl: Option<String> },
    ChainFor { init_var: String, sources: Vec<(Vec<PreTok>, Vec<PreTok>)>, lbl: String },
    ZipRangeFor { idx_var: String, min_len_var: String, body_head: Vec<PreTok>, outer_lbl: Option<String> },
    ZipCharWhile { cond: Vec<PreTok>, body_head: Vec<PreTok>, outer_lbl: Option<String> },
}

fn prepare_btree_loop_src(src: &SimpleIterSrc, idx_var: &str, uid: &mut usize) -> (Vec<PreTok>, Vec<PreTok>, IterVal) {
    let mut range_toks = vec![PreTok::synth(PreTokKind::LParen, "(")];
    range_toks.extend(lex_pre_tokens("0usize..").unwrap());
    range_toks.extend(src.recv_toks.iter().cloned());
    range_toks.extend(lex_pre_tokens(".len())").unwrap());
    if src.is_rev {
        range_toks.extend(lex_pre_tokens(".rev()").unwrap());
    }
    let id = *uid;
    *uid += 1;
    let mut head = Vec::new();
    match src.kind {
        IterBaseKind::BTreeMapIter => {
            let kv = format!("__it_bkv_{}", id);
            let kr = format!("__it_bk_{}", id);
            let vr = format!("__it_bv_{}", id);
            head.extend(lex_pre_tokens(&format!("let {} = ", kv)).unwrap());
            head.extend(src.recv_toks.iter().cloned());
            head.extend(
                lex_pre_tokens(&format!(
                    ".__eris_key_opt_at({}).unwrap(); let {} = &{}; let {} = ",
                    idx_var, kr, kv, vr
                ))
                .unwrap(),
            );
            head.extend(src.recv_toks.iter().cloned());
            head.extend(lex_pre_tokens(&format!(".__eris_val_ref_at({});", idx_var)).unwrap());
            let val = IterVal::Pair(Box::new(IterVal::Var(kr, true)), Box::new(IterVal::Var(vr, true)));
            (range_toks, head, val)
        }
        IterBaseKind::BTreeMapKeys => {
            let kv = format!("__it_bkv_{}", id);
            let kr = format!("__it_bk_{}", id);
            head.extend(lex_pre_tokens(&format!("let {} = ", kv)).unwrap());
            head.extend(src.recv_toks.iter().cloned());
            head.extend(
                lex_pre_tokens(&format!(".__eris_key_opt_at({}).unwrap(); let {} = &{};", idx_var, kr, kv)).unwrap(),
            );
            (range_toks, head, IterVal::Var(kr, true))
        }
        IterBaseKind::BTreeMapValues => {
            let vr = format!("__it_bv_{}", id);
            head.extend(lex_pre_tokens(&format!("let {} = ", vr)).unwrap());
            head.extend(src.recv_toks.iter().cloned());
            head.extend(lex_pre_tokens(&format!(".__eris_val_ref_at({});", idx_var)).unwrap());
            (range_toks, head, IterVal::Var(vr, true))
        }
        IterBaseKind::BTreeSetIter => {
            let sr = format!("__it_bs_{}", id);
            head.extend(lex_pre_tokens(&format!("let {} = ", sr)).unwrap());
            head.extend(src.recv_toks.iter().cloned());
            head.extend(lex_pre_tokens(&format!(".__eris_ref_at({});", idx_var)).unwrap());
            (range_toks, head, IterVal::Var(sr, true))
        }
        _ => unreachable!(),
    }
}

fn prepare_driver(
    driver: &IterDriver,
    user_label: Option<&str>,
    needs_nested_lbl: bool,
    uid: &mut usize,
    pre: &mut Vec<PreTok>,
) -> PreparedDriver {
    let make_outer_lbl = |uid: &mut usize| -> Option<String> {
        if !needs_nested_lbl {
            return None;
        }
        match user_label {
            Some(l) => Some(l.to_string()),
            None => {
                let l = format!("'__it_fm_{}", *uid);
                *uid += 1;
                Some(l)
            }
        }
    };

    match driver {
        IterDriver::Single(src) => {
            let init_var = format!("__it_{}", *uid);
            *uid += 1;
            let outer_lbl = make_outer_lbl(uid);
            if src.kind.is_btree_kind() {
                let (source_toks, body_head, init_val) = prepare_btree_loop_src(src, &init_var, uid);
                PreparedDriver {
                    init_val,
                    break_lbl: outer_lbl.clone(),
                    loop_kind: PreparedLoopKind::SingleFor { init_var, source_toks, body_head, outer_lbl },
                }
            } else {
                PreparedDriver {
                    init_val: IterVal::Var(init_var.clone(), src.kind.is_ref_item()),
                    break_lbl: outer_lbl.clone(),
                    loop_kind: PreparedLoopKind::SingleFor {
                        init_var,
                        source_toks: src.source_toks.clone(),
                        body_head: Vec::new(),
                        outer_lbl,
                    },
                }
            }
        }
        IterDriver::Chain(srcs) => {
            let init_var = format!("__it_{}", *uid);
            let lbl = match user_label {
                Some(l) => l.to_string(),
                None => format!("'__it_ch_{}", *uid),
            };
            *uid += 1;
            let mut sources: Vec<(Vec<PreTok>, Vec<PreTok>)> = Vec::with_capacity(srcs.len());
            let mut init_val = IterVal::Var(init_var.clone(), srcs[0].kind.is_ref_item());
            for (si, s) in srcs.iter().enumerate() {
                if s.kind.is_btree_kind() {
                    let idx_v = format!("__it_ci_{}_{}", si, *uid);
                    let mut range_toks = vec![PreTok::synth(PreTokKind::LParen, "(")];
                    range_toks.extend(lex_pre_tokens("0usize..").unwrap());
                    range_toks.extend(s.recv_toks.iter().cloned());
                    range_toks.extend(lex_pre_tokens(".len())").unwrap());
                    if s.is_rev {
                        range_toks.extend(lex_pre_tokens(".rev()").unwrap());
                    }
                    let mut head = Vec::new();
                    match s.kind {
                        IterBaseKind::BTreeMapKeys => {
                            let kv = format!("__it_cbkv_{}_{}", si, *uid);
                            head.extend(lex_pre_tokens(&format!("let {} = ", kv)).unwrap());
                            head.extend(s.recv_toks.iter().cloned());
                            head.extend(
                                lex_pre_tokens(&format!(
                                    ".__eris_key_opt_at({}).unwrap(); let {} = &{};",
                                    idx_v, init_var, kv
                                ))
                                .unwrap(),
                            );
                        }
                        IterBaseKind::BTreeMapValues => {
                            head.extend(lex_pre_tokens(&format!("let {} = ", init_var)).unwrap());
                            head.extend(s.recv_toks.iter().cloned());
                            head.extend(lex_pre_tokens(&format!(".__eris_val_ref_at({});", idx_v)).unwrap());
                        }
                        IterBaseKind::BTreeSetIter => {
                            head.extend(lex_pre_tokens(&format!("let {} = ", init_var)).unwrap());
                            head.extend(s.recv_toks.iter().cloned());
                            head.extend(lex_pre_tokens(&format!(".__eris_ref_at({});", idx_v)).unwrap());
                        }
                        _ => {}
                    }
                    // Store idx_v as init_var override via empty-marker? Simpler: reuse `init_var` in a nested `for`!
                    // Actually, bind `let __it_X = ...` inside `for __it_ci in 0..len`: put `idx_v` by encoding in head!
                    let mut src_for = vec![PreTok::ident(&idx_v), PreTok::ident("in")];
                    src_for.extend(range_toks);
                    sources.push((src_for, head));
                    init_val = IterVal::Var(init_var.clone(), true);
                } else {
                    let mut src_for = vec![PreTok::ident(&init_var), PreTok::ident("in")];
                    src_for.extend(s.source_toks.iter().cloned());
                    sources.push((src_for, Vec::new()));
                }
            }
            PreparedDriver {
                init_val,
                break_lbl: Some(lbl.clone()),
                loop_kind: PreparedLoopKind::ChainFor { init_var, sources, lbl },
            }
        }
        IterDriver::Zip(lhs, rhs) => {
            let zid = *uid;
            *uid += 1;
            let idx_var = format!("__it_zi_{}", zid);
            let outer_lbl = make_outer_lbl(uid);
            let has_chars = matches!(lhs.kind, IterBaseKind::Chars) || matches!(rhs.kind, IterBaseKind::Chars);
            if !has_chars {
                let min_var = format!("__it_zn_{}", zid);
                let plan_a = prepare_zip_side(lhs, &idx_var, Some(&min_var), uid, pre);
                let plan_b = prepare_zip_side(rhs, &idx_var, Some(&min_var), uid, pre);
                let la = plan_a.len_var.as_ref().unwrap();
                let lb = plan_b.len_var.as_ref().unwrap();
                pre.extend(
                    lex_pre_tokens(&format!(
                        "let {}: usize = if {} < {} {{ {} }} else {{ {} }};",
                        min_var, la, lb, la, lb
                    ))
                    .unwrap(),
                );
                let mut body_head = plan_a.body_head;
                body_head.extend(plan_b.body_head);
                PreparedDriver {
                    init_val: IterVal::Pair(
                        Box::new(IterVal::Var(plan_a.elem_var, plan_a.is_ref)),
                        Box::new(IterVal::Var(plan_b.elem_var, plan_b.is_ref)),
                    ),
                    break_lbl: outer_lbl.clone(),
                    loop_kind: PreparedLoopKind::ZipRangeFor { idx_var, min_len_var: min_var, body_head, outer_lbl },
                }
            } else {
                let plan_a = prepare_zip_side(lhs, &idx_var, None, uid, pre);
                let plan_b = prepare_zip_side(rhs, &idx_var, None, uid, pre);
                let need_idx = plan_a.len_var.is_some() || plan_b.len_var.is_some();
                if need_idx {
                    pre.extend(lex_pre_tokens(&format!("let mut {}: usize = 0usize;", idx_var)).unwrap());
                }
                let mut cond_parts: Vec<String> = Vec::new();
                for pl in [&plan_a, &plan_b] {
                    if let Some((ref bv, ref pv)) = pl.char_cursor {
                        cond_parts.push(format!("{} < {}.len()", pv, bv));
                    } else if let Some(ref lv) = pl.len_var {
                        cond_parts.push(format!("{} < {}", idx_var, lv));
                    }
                }
                let cond = lex_pre_tokens(&cond_parts.join(" && ")).unwrap();
                let mut body_head = plan_a.body_head;
                body_head.extend(plan_b.body_head);
                if need_idx {
                    body_head.extend(lex_pre_tokens(&format!("{} += 1usize;", idx_var)).unwrap());
                }
                PreparedDriver {
                    init_val: IterVal::Pair(
                        Box::new(IterVal::Var(plan_a.elem_var, plan_a.is_ref)),
                        Box::new(IterVal::Var(plan_b.elem_var, plan_b.is_ref)),
                    ),
                    break_lbl: outer_lbl.clone(),
                    loop_kind: PreparedLoopKind::ZipCharWhile { cond, body_head, outer_lbl },
                }
            }
        }
    }
}

fn emit_prepared_driver_loops(
    loop_kind: PreparedLoopKind,
    label_toks: &[PreTok],
    body_toks: Vec<PreTok>,
    out: &mut Vec<PreTok>,
) {
    let emit_lbl = |out: &mut Vec<PreTok>, outer_lbl: Option<String>| {
        if !label_toks.is_empty() {
            out.extend_from_slice(label_toks);
        } else if let Some(lbl) = outer_lbl {
            out.push(PreTok::synth(PreTokKind::Lifetime, &lbl));
            out.push(PreTok::punct(":"));
        }
    };
    match loop_kind {
        PreparedLoopKind::SingleFor { init_var, source_toks, body_head, outer_lbl } => {
            emit_lbl(out, outer_lbl);
            out.push(PreTok::ident("for"));
            out.push(PreTok::ident(&init_var));
            out.push(PreTok::ident("in"));
            out.extend(source_toks);
            out.push(PreTok::synth(PreTokKind::LBrace, "{"));
            out.extend(body_head);
            out.extend(body_toks);
            out.push(PreTok::synth(PreTokKind::RBrace, "}"));
        }
        PreparedLoopKind::ChainFor { init_var: _, sources, lbl } => {
            out.push(PreTok::synth(PreTokKind::Lifetime, &lbl));
            out.push(PreTok::punct(":"));
            out.push(PreTok::ident("loop"));
            out.push(PreTok::synth(PreTokKind::LBrace, "{"));
            for (src_for, head) in sources {
                out.push(PreTok::ident("for"));
                out.extend(src_for);
                out.push(PreTok::synth(PreTokKind::LBrace, "{"));
                out.extend(head);
                out.extend(body_toks.iter().cloned());
                out.push(PreTok::synth(PreTokKind::RBrace, "}"));
            }
            out.push(PreTok::ident("break"));
            out.push(PreTok::punct(";"));
            out.push(PreTok::synth(PreTokKind::RBrace, "}"));
        }
        PreparedLoopKind::ZipRangeFor { idx_var, min_len_var, body_head, outer_lbl } => {
            emit_lbl(out, outer_lbl);
            out.extend(lex_pre_tokens(&format!("for {} in 0usize..{}", idx_var, min_len_var)).unwrap());
            out.push(PreTok::synth(PreTokKind::LBrace, "{"));
            out.extend(body_head);
            out.extend(body_toks);
            out.push(PreTok::synth(PreTokKind::RBrace, "}"));
        }
        PreparedLoopKind::ZipCharWhile { cond, body_head, outer_lbl } => {
            emit_lbl(out, outer_lbl);
            out.push(PreTok::ident("while"));
            out.extend(cond);
            out.push(PreTok::synth(PreTokKind::LBrace, "{"));
            out.extend(body_head);
            out.extend(body_toks);
            out.push(PreTok::synth(PreTokKind::RBrace, "}"));
        }
    }
}

/// Lower a parsed consumer iterator chain into a self-contained `{ ... }` block expression.
fn lower_iter_consumer_chain(
    chain: &ParsedIterChain,
    hint_ty: Option<&[PreTok]>,
    uid: &mut usize,
    col_kinds: &HashMap<String, &'static str>,
) -> Vec<PreTok> {
    let mut pre: Vec<PreTok> = Vec::new();
    let mut loop_body: Vec<PreTok> = Vec::new();
    let needs_lbl = chain_needs_nested_break_label(chain);
    let prep = prepare_driver(&chain.driver, None, needs_lbl, uid, &mut pre);
    let break_lbl = prep.break_lbl.as_deref();
    let brk = match break_lbl {
        Some(l) => format!("break {};", l),
        None => "break;".to_string(),
    };
    let (cur_val, was_mapped, open_nested) =
        emit_iter_adapters(chain, prep.init_val, break_lbl, uid, &mut pre, &mut loop_body);
    let cur_is_ref = cur_val.is_ref();

    let mut post: Vec<PreTok> = Vec::new();
    let consumer = chain.consumer.as_ref().expect("consumer required");

    match consumer {
        IterConsumer::Sum(tf) | IterConsumer::Product(tf) => {
            let is_prod = matches!(consumer, IterConsumer::Product(_));
            let acc = format!("__it_acc_{}", *uid);
            *uid += 1;
            let ty_toks: Vec<PreTok> = tf.clone().or_else(|| hint_ty.map(|h| h.to_vec())).unwrap_or_else(|| {
                lex_pre_tokens(if was_mapped { "i64" } else { chain.driver.base_kind().default_elem_ty() }).unwrap()
            });
            let is_f = ty_toks.len() == 1 && (ty_toks[0].is_ident("f64") || ty_toks[0].is_ident("f32"));
            let init_lit = match (is_prod, is_f) {
                (false, false) => "0",
                (false, true) => "0.0",
                (true, false) => "1",
                (true, true) => "1.0",
            };
            pre.extend(lex_pre_tokens(&format!("let mut {}: ", acc)).unwrap());
            pre.extend(ty_toks);
            pre.extend(lex_pre_tokens(&format!(" = {};", init_lit)).unwrap());
            let op = if is_prod { "*=" } else { "+=" };
            let deref = if cur_is_ref { "*" } else { "" };
            let cv_name = cur_val.var_name().unwrap_or("__it_0");
            loop_body.extend(lex_pre_tokens(&format!("{} {} {}{};", acc, op, deref, cv_name)).unwrap());
            post.push(PreTok::ident(&acc));
        }
        IterConsumer::Count => {
            let cnt = format!("__it_cnt_{}", *uid);
            *uid += 1;
            pre.extend(lex_pre_tokens(&format!("let mut {}: usize = 0;", cnt)).unwrap());
            loop_body.extend(lex_pre_tokens(&format!("{} += 1;", cnt)).unwrap());
            post.push(PreTok::ident(&cnt));
        }
        IterConsumer::Any(cl) | IterConsumer::All(cl) => {
            let is_all = matches!(consumer, IterConsumer::All(_));
            let res = format!("__it_res_{}", *uid);
            let pv = format!("__it_p_{}", *uid);
            *uid += 1;
            pre.extend(
                lex_pre_tokens(&format!("let mut {}: bool = {};", res, if is_all { "true" } else { "false" })).unwrap(),
            );
            loop_body.extend(lex_pre_tokens(&format!("let {} = {{", pv)).unwrap());
            emit_iter_val_bind(&cl.params[0], &cur_val, false, &mut loop_body);
            emit_closure_eval_block(&cl.body, &mut loop_body);
            if is_all {
                loop_body.extend(lex_pre_tokens(&format!("}}; if !{} {{ {} = false; {} }}", pv, res, brk)).unwrap());
            } else {
                loop_body.extend(lex_pre_tokens(&format!("}}; if {} {{ {} = true; {} }}", pv, res, brk)).unwrap());
            }
            post.push(PreTok::ident(&res));
        }
        IterConsumer::Position(cl) => {
            let res = format!("__it_res_{}", *uid);
            let pos = format!("__it_pos_{}", *uid);
            let pv = format!("__it_p_{}", *uid);
            *uid += 1;
            pre.extend(
                lex_pre_tokens(&format!(
                    "let mut {}: Option<usize> = Option::<usize>::None; let mut {}: usize = 0;",
                    res, pos
                ))
                .unwrap(),
            );
            loop_body.extend(lex_pre_tokens(&format!("let {} = {{", pv)).unwrap());
            emit_iter_val_bind(&cl.params[0], &cur_val, false, &mut loop_body);
            emit_closure_eval_block(&cl.body, &mut loop_body);
            loop_body.extend(
                lex_pre_tokens(&format!(
                    "}}; if {} {{ {} = Option::<usize>::Some({}); {} }} {} += 1;",
                    pv, res, pos, brk, pos
                ))
                .unwrap(),
            );
            post.push(PreTok::ident(&res));
        }
        IterConsumer::Find(cl) => {
            let res = format!("__it_res_{}", *uid);
            let pv = format!("__it_p_{}", *uid);
            *uid += 1;
            let ty_toks =
                extract_option_inner_ty(hint_ty).unwrap_or_else(|| cur_val.default_ty_toks(&chain.driver, was_mapped));
            pre.extend(lex_pre_tokens(&format!("let mut {}: Option<", res)).unwrap());
            pre.extend(ty_toks.iter().cloned());
            pre.extend(lex_pre_tokens("> = Option::<").unwrap());
            pre.extend(ty_toks.iter().cloned());
            pre.extend(lex_pre_tokens(">::None;").unwrap());
            loop_body.extend(lex_pre_tokens(&format!("let {} = {{", pv)).unwrap());
            emit_iter_val_bind(&cl.params[0], &cur_val, true, &mut loop_body);
            emit_closure_eval_block(&cl.body, &mut loop_body);
            loop_body.extend(lex_pre_tokens(&format!("}}; if {} {{ {} = Option::<", pv, res)).unwrap());
            loop_body.extend(ty_toks.iter().cloned());
            loop_body.extend(lex_pre_tokens(">::Some(").unwrap());
            loop_body.extend(cur_val.materialize_expr());
            loop_body.extend(lex_pre_tokens(&format!("); {} }}", brk)).unwrap());
            post.push(PreTok::ident(&res));
        }
        IterConsumer::Fold(init_expr, cl) => {
            let acc = format!("__it_acc_{}", *uid);
            *uid += 1;
            pre.extend(lex_pre_tokens(&format!("let mut {} = (", acc)).unwrap());
            pre.extend(init_expr.iter().cloned());
            pre.extend(lex_pre_tokens(");").unwrap());
            loop_body.extend(lex_pre_tokens(&format!("{} = {{", acc)).unwrap());
            emit_iter_val_bind(&cl.params[0], &IterVal::Var(acc.clone(), false), false, &mut loop_body);
            emit_iter_val_bind(&cl.params[1], &cur_val, false, &mut loop_body);
            emit_closure_eval_block(&cl.body, &mut loop_body);
            loop_body.extend(lex_pre_tokens("};").unwrap());
            post.push(PreTok::ident(&acc));
        }
        IterConsumer::ForEach(cl) => {
            loop_body.extend(lex_pre_tokens("{").unwrap());
            emit_iter_val_bind(&cl.params[0], &cur_val, false, &mut loop_body);
            emit_closure_eval_block(&cl.body, &mut loop_body);
            loop_body.extend(lex_pre_tokens("; }").unwrap());
        }
        IterConsumer::Collect(tf) => {
            let out_v = format!("__it_col_{}", *uid);
            *uid += 1;
            let target = tf.as_deref().or(hint_ty);
            let is_string = target.is_some_and(|t| t.len() == 1 && t[0].is_ident("String"));
            if is_string {
                pre.extend(lex_pre_tokens(&format!("let mut {} = String::new();", out_v)).unwrap());
                let is_str_elem = !was_mapped
                    && matches!(
                        chain.driver.base_kind(),
                        IterBaseKind::Lines | IterBaseKind::SplitWhitespace | IterBaseKind::Split
                    );
                let cv_name = cur_val.var_name().unwrap_or("__it_0");
                if is_str_elem {
                    loop_body.extend(lex_pre_tokens(&format!("{}.push_str({});", out_v, cv_name)).unwrap());
                } else {
                    loop_body.extend(lex_pre_tokens(&format!("{}.push({});", out_v, cv_name)).unwrap());
                }
            } else {
                let elem_ty = target
                    .and_then(extract_vec_inner_ty)
                    .unwrap_or_else(|| cur_val.default_ty_toks(&chain.driver, was_mapped));
                let elem_is_ref = elem_ty.first().is_some_and(|t| t.is_punct("&"));
                pre.extend(lex_pre_tokens(&format!("let mut {} = Vec::<", out_v)).unwrap());
                pre.extend(elem_ty);
                pre.extend(lex_pre_tokens(">::new();").unwrap());
                loop_body.extend(lex_pre_tokens(&format!("{}.push(", out_v)).unwrap());
                if cur_is_ref && !elem_is_ref {
                    loop_body.push(PreTok::punct("*"));
                }
                loop_body.extend(cur_val.materialize_expr());
                loop_body.extend(lex_pre_tokens(");").unwrap());
            }
            post.push(PreTok::ident(&out_v));
        }
        IterConsumer::Min | IterConsumer::Max => {
            let is_max = matches!(consumer, IterConsumer::Max);
            let res = format!("__it_res_{}", *uid);
            let has = format!("__it_has_{}", *uid);
            let best = format!("__it_best_{}", *uid);
            let vv = format!("__it_v_{}", *uid);
            *uid += 1;
            let ty_toks =
                extract_option_inner_ty(hint_ty).unwrap_or_else(|| cur_val.default_ty_toks(&chain.driver, was_mapped));
            let out_is_ref = ty_toks.first().is_some_and(|t| t.is_punct("&"));
            let val_ty: Vec<PreTok> = if out_is_ref {
                let skip = if ty_toks.len() > 1 && ty_toks[1].is_ident("mut") { 2 } else { 1 };
                ty_toks[skip..].to_vec()
            } else {
                ty_toks.clone()
            };
            let zero = ty_default_zero_str(&val_ty);
            pre.extend(lex_pre_tokens(&format!("let mut {}: Option<", res)).unwrap());
            pre.extend(ty_toks.iter().cloned());
            pre.extend(lex_pre_tokens("> = Option::<").unwrap());
            pre.extend(ty_toks.iter().cloned());
            pre.extend(lex_pre_tokens(&format!(">::None; let mut {} = false; let mut {}: ", has, best)).unwrap());
            pre.extend(val_ty);
            pre.extend(lex_pre_tokens(&format!(" = {};", zero)).unwrap());
            let deref = if cur_is_ref { "*" } else { "" };
            let cmp = if is_max { ">" } else { "<" };
            let cv_name = cur_val.var_name().unwrap_or("__it_0");
            if out_is_ref {
                loop_body.extend(
                    lex_pre_tokens(&format!(
                        "let {} = {}{}; if !{} || {} {} {} {{ {} = {}; {} = Option::<",
                        vv, deref, cv_name, has, vv, cmp, best, best, vv, res
                    ))
                    .unwrap(),
                );
                loop_body.extend(ty_toks);
                loop_body.extend(lex_pre_tokens(&format!(">::Some({}); {} = true; }}", cv_name, has)).unwrap());
                post.push(PreTok::ident(&res));
            } else {
                loop_body.extend(
                    lex_pre_tokens(&format!(
                        "let {} = {}{}; if !{} || {} {} {} {{ {} = {}; {} = true; }}",
                        vv, deref, cv_name, has, vv, cmp, best, best, vv, has
                    ))
                    .unwrap(),
                );
                post.extend(lex_pre_tokens(&format!("if {} {{ {} = Option::<", has, res)).unwrap());
                post.extend(ty_toks);
                post.extend(lex_pre_tokens(&format!(">::Some({}); }} {}", best, res)).unwrap());
            }
        }
        IterConsumer::Nth(n_expr) => {
            let res = format!("__it_res_{}", *uid);
            let rem = format!("__it_rem_{}", *uid);
            *uid += 1;
            let ty_toks =
                extract_option_inner_ty(hint_ty).unwrap_or_else(|| cur_val.default_ty_toks(&chain.driver, was_mapped));
            pre.extend(lex_pre_tokens(&format!("let mut {}: Option<", res)).unwrap());
            pre.extend(ty_toks.iter().cloned());
            pre.extend(lex_pre_tokens("> = Option::<").unwrap());
            pre.extend(ty_toks.iter().cloned());
            pre.extend(lex_pre_tokens(&format!(">::None; let mut {}: usize = (", rem)).unwrap());
            pre.extend(n_expr.iter().cloned());
            pre.extend(lex_pre_tokens(") as usize;").unwrap());
            loop_body.extend(lex_pre_tokens(&format!("if {} == 0 {{ {} = Option::<", rem, res)).unwrap());
            loop_body.extend(ty_toks);
            loop_body.extend(lex_pre_tokens(">::Some(").unwrap());
            loop_body.extend(cur_val.materialize_expr());
            loop_body.extend(lex_pre_tokens(&format!("); {} }} {} -= 1;", brk, rem)).unwrap());
            post.push(PreTok::ident(&res));
        }
        IterConsumer::Last => {
            let res = format!("__it_res_{}", *uid);
            *uid += 1;
            let ty_toks =
                extract_option_inner_ty(hint_ty).unwrap_or_else(|| cur_val.default_ty_toks(&chain.driver, was_mapped));
            pre.extend(lex_pre_tokens(&format!("let mut {}: Option<", res)).unwrap());
            pre.extend(ty_toks.iter().cloned());
            pre.extend(lex_pre_tokens("> = Option::<").unwrap());
            pre.extend(ty_toks.iter().cloned());
            pre.extend(lex_pre_tokens(">::None;").unwrap());
            loop_body.extend(lex_pre_tokens(&format!("{} = Option::<", res)).unwrap());
            loop_body.extend(ty_toks);
            loop_body.extend(lex_pre_tokens(">::Some(").unwrap());
            loop_body.extend(cur_val.materialize_expr());
            loop_body.extend(lex_pre_tokens(");").unwrap());
            post.push(PreTok::ident(&res));
        }
    }

    for _ in 0..open_nested {
        loop_body.push(PreTok::synth(PreTokKind::RBrace, "}"));
    }
    let lowered_body = desugar_iter_block(&loop_body, uid, col_kinds);
    let mut out = Vec::new();
    out.push(PreTok::synth(PreTokKind::LBrace, "{"));
    out.extend(pre);
    emit_prepared_driver_loops(prep.loop_kind, &[], lowered_body, &mut out);
    out.extend(post);
    out.push(PreTok::synth(PreTokKind::RBrace, "}"));
    out
}

/// Rewrite any consumer iterator chains inside `expr`, hoisting them into `hoisted` temp `let` bindings
/// (and recursively transforming any nested `{ ... }` blocks inside `expr`).
fn desugar_iter_expr(
    expr: &[PreTok],
    hoisted: &mut Vec<PreTok>,
    uid: &mut usize,
    col_kinds: &HashMap<String, &'static str>,
) -> Vec<PreTok> {
    let mut out = Vec::with_capacity(expr.len());
    let n = expr.len();
    let mut i = 0usize;
    while i < n {
        if expr[i].kind == PreTokKind::LBrace {
            let end = skip_balanced_group(expr, i);
            out.push(expr[i].clone());
            out.extend(desugar_iter_block(&expr[i + 1..end - 1], uid, col_kinds));
            out.push(expr[end - 1].clone());
            i = end;
            continue;
        }
        if let Some(chain) = try_parse_iter_chain(expr, i, true, col_kinds) {
            let tmp = format!("__it_t_{}", *uid);
            *uid += 1;
            let lowered = lower_iter_consumer_chain(&chain, None, uid, col_kinds);
            hoisted.push(PreTok::ident("let"));
            hoisted.push(PreTok::ident(&tmp));
            hoisted.push(PreTok::punct("="));
            hoisted.extend(lowered);
            hoisted.push(PreTok::punct(";"));
            out.push(PreTok::ident(&tmp));
            i = chain.end;
            continue;
        }
        out.push(expr[i].clone());
        i += 1;
    }
    out
}

fn detect_btree_col_kind(ty_or_expr: &[PreTok]) -> Option<&'static str> {
    for t in ty_or_expr {
        if t.is_ident("BTreeMap") {
            return Some("BTreeMap");
        }
        if t.is_ident("BTreeSet") {
            return Some("BTreeSet");
        }
    }
    None
}

/// Try to lower a statement `<recv>.retain(|pat| pred)` into zero-allocation in-place compaction.
fn try_desugar_vec_retain(stmt: &[PreTok], uid: &mut usize) -> Option<Vec<PreTok>> {
    let n = stmt.len();
    if n < 6 || stmt[n - 1].kind != PreTokKind::RParen {
        return None;
    }
    // Locate matching `(` for trailing `)`
    let mut d = 0usize;
    let mut lp = None;
    for idx in (0..n).rev() {
        if matches!(stmt[idx].kind, PreTokKind::RParen | PreTokKind::RBracket | PreTokKind::RBrace) {
            d += 1;
        } else if Delim::from_open(stmt[idx].kind).is_some() {
            d = d.saturating_sub(1);
            if d == 0 {
                lp = Some(idx);
                break;
            }
        }
    }
    let lp = lp?;
    if lp < 2 || !stmt[lp - 2].is_punct(".") || !stmt[lp - 1].is_ident("retain") {
        return None;
    }
    let recv = &stmt[..lp - 2];
    if !is_simple_lvalue_toks(recv) {
        return None;
    }
    let arg_slice = &stmt[lp + 1..n - 1];
    let parts = split_iter_call_args(arg_slice);
    if parts.len() != 1 {
        return None;
    }
    let cl = parse_iter_closure(&parts[0])?;
    if cl.params.len() != 1 {
        return None;
    }
    let id = *uid;
    *uid += 1;
    let wv = format!("__ret_w_{}", id);
    let lv = format!("__ret_len_{}", id);
    let rv = format!("__ret_r_{}", id);
    let vv = format!("__ret_v_{}", id);
    let rf = format!("__ret_ref_{}", id);
    let kv = format!("__ret_keep_{}", id);
    let mut out = Vec::new();
    out.extend(lex_pre_tokens(&format!("{{ let mut {}: usize = 0usize; let {}: usize = ", wv, lv)).unwrap());
    out.extend_from_slice(recv);
    out.extend(lex_pre_tokens(&format!(".len(); for {} in 0usize..{} {{ let {} = ", rv, lv, vv)).unwrap());
    out.extend_from_slice(recv);
    out.extend(lex_pre_tokens(&format!("[{}]; let {}: bool = {{ let {} = &{};", rv, kv, rf, vv)).unwrap());
    emit_iter_val_bind(&cl.params[0], &IterVal::Var(rf, true), false, &mut out);
    emit_closure_eval_block(&cl.body, &mut out);
    out.extend(lex_pre_tokens(&format!("}}; if {} {{ if {} != {} {{ ", kv, wv, rv)).unwrap());
    out.extend_from_slice(recv);
    out.extend(lex_pre_tokens(&format!("[{}] = {}; }} {} += 1usize; }} }} ", wv, vv, wv)).unwrap());
    out.extend_from_slice(recv);
    out.extend(lex_pre_tokens(&format!(".truncate({}); }}", wv)).unwrap());
    Some(out)
}

/// Desugar iterator chains inside a statement block `{ ... }`.
fn desugar_iter_block(
    body: &[PreTok],
    uid: &mut usize,
    parent_col_kinds: &HashMap<String, &'static str>,
) -> Vec<PreTok> {
    let mut col_kinds = parent_col_kinds.clone();
    let mut out = Vec::with_capacity(body.len());
    let n = body.len();
    let mut i = 0usize;

    while i < n {
        // 1. Optional loop label `'lbl:` before `for` / `while` / `loop`
        let lbl_start = i;
        if i + 2 < n && body[i].kind == PreTokKind::Lifetime && body[i + 1].is_punct(":") {
            i += 2;
        }
        let label_toks = &body[lbl_start..i];

        if i >= n {
            out.extend_from_slice(label_toks);
            break;
        }

        // 2. `for <pat> in <iter_expr> { <loop_body> }`
        if body[i].is_ident("for") {
            let mut in_pos = i + 1;
            let mut d = 0usize;
            while in_pos < n {
                if Delim::from_open(body[in_pos].kind).is_some() {
                    d += 1;
                } else if matches!(body[in_pos].kind, PreTokKind::RParen | PreTokKind::RBracket | PreTokKind::RBrace) {
                    d = d.saturating_sub(1);
                } else if d == 0 && body[in_pos].is_ident("in") {
                    break;
                }
                in_pos += 1;
            }
            let mut lb = in_pos + 1;
            let mut ld = 0usize;
            while lb < n {
                if body[lb].kind == PreTokKind::LBrace && ld == 0 {
                    break;
                }
                if Delim::from_open(body[lb].kind).is_some() {
                    ld += 1;
                } else if matches!(body[lb].kind, PreTokKind::RParen | PreTokKind::RBracket | PreTokKind::RBrace) {
                    ld = ld.saturating_sub(1);
                }
                lb += 1;
            }
            if in_pos < n && lb < n && body[lb].kind == PreTokKind::LBrace {
                let rb_end = skip_balanced_group(body, lb);
                let pat = &body[i + 1..in_pos];
                let iter_expr = &body[in_pos + 1..lb];
                let inner_body = desugar_iter_block(&body[lb + 1..rb_end - 1], uid, &col_kinds);
                if let Some(chain) = try_parse_iter_chain(iter_expr, 0, false, &col_kinds) {
                    if chain.end == iter_expr.len() {
                        let user_lbl = if label_toks.len() == 2 && label_toks[0].kind == PreTokKind::Lifetime {
                            Some(label_toks[0].text.as_str())
                        } else {
                            None
                        };
                        let mut pre = Vec::new();
                        let mut ad_body = Vec::new();
                        let needs_lbl = chain_needs_nested_break_label(&chain);
                        let prep = prepare_driver(&chain.driver, user_lbl, needs_lbl, uid, &mut pre);
                        let break_lbl = prep.break_lbl.as_deref();
                        let (cur_val, _, open_nested) =
                            emit_iter_adapters(&chain, prep.init_val, break_lbl, uid, &mut pre, &mut ad_body);
                        let mut full_body = ad_body;
                        emit_iter_val_bind(pat, &cur_val, false, &mut full_body);
                        if let Some(lbl) = break_lbl {
                            full_body.extend(rewrite_unlabeled_breaks(&inner_body, lbl));
                        } else {
                            full_body.extend(inner_body);
                        }
                        for _ in 0..open_nested {
                            full_body.push(PreTok::synth(PreTokKind::RBrace, "}"));
                        }
                        let full_body = desugar_iter_block(&full_body, uid, &col_kinds);
                        out.push(PreTok::synth(PreTokKind::LBrace, "{"));
                        out.extend(pre);
                        emit_prepared_driver_loops(prep.loop_kind, label_toks, full_body, &mut out);
                        out.push(PreTok::synth(PreTokKind::RBrace, "}"));
                        i = rb_end;
                        continue;
                    }
                }
                out.extend_from_slice(label_toks);
                out.extend_from_slice(&body[i..=lb]);
                out.extend(inner_body);
                out.push(body[rb_end - 1].clone());
                i = rb_end;
                continue;
            }
        }

        // 3. `while` / `loop`: preserve condition un-hoisted, recursively desugar loop body
        if body[i].is_ident("while") || body[i].is_ident("loop") {
            let mut lb = i + 1;
            let mut d = 0usize;
            while lb < n {
                if body[lb].kind == PreTokKind::LBrace && d == 0 {
                    break;
                }
                if Delim::from_open(body[lb].kind).is_some() {
                    d += 1;
                } else if matches!(body[lb].kind, PreTokKind::RParen | PreTokKind::RBracket | PreTokKind::RBrace) {
                    d = d.saturating_sub(1);
                }
                lb += 1;
            }
            if lb < n && body[lb].kind == PreTokKind::LBrace {
                let rb_end = skip_balanced_group(body, lb);
                out.extend_from_slice(label_toks);
                out.extend_from_slice(&body[i..=lb]);
                out.extend(desugar_iter_block(&body[lb + 1..rb_end - 1], uid, &col_kinds));
                out.push(body[rb_end - 1].clone());
                i = rb_end;
                continue;
            }
        }

        if !label_toks.is_empty() {
            out.extend_from_slice(label_toks);
        }

        // 4. Bare nested block `{ ... }`
        if body[i].kind == PreTokKind::LBrace {
            let end = skip_balanced_group(body, i);
            out.push(body[i].clone());
            out.extend(desugar_iter_block(&body[i + 1..end - 1], uid, &col_kinds));
            out.push(body[end - 1].clone());
            i = end;
            continue;
        }

        // 5. `if` / `else if` / `else`
        if body[i].is_ident("if") {
            let mut lb = i + 1;
            let mut d = 0usize;
            while lb < n {
                if body[lb].kind == PreTokKind::LBrace && d == 0 {
                    break;
                }
                if Delim::from_open(body[lb].kind).is_some() {
                    d += 1;
                } else if matches!(body[lb].kind, PreTokKind::RParen | PreTokKind::RBracket | PreTokKind::RBrace) {
                    d = d.saturating_sub(1);
                }
                lb += 1;
            }
            if lb < n && body[lb].kind == PreTokKind::LBrace {
                let rb_end = skip_balanced_group(body, lb);
                let mut hoisted = Vec::new();
                let cond = desugar_iter_expr(&body[i + 1..lb], &mut hoisted, uid, &col_kinds);
                out.extend(hoisted);
                out.push(body[i].clone());
                out.extend(cond);
                out.push(body[lb].clone());
                out.extend(desugar_iter_block(&body[lb + 1..rb_end - 1], uid, &col_kinds));
                out.push(body[rb_end - 1].clone());
                i = rb_end;
                while i < n && body[i].is_ident("else") {
                    if i + 1 < n && body[i + 1].kind == PreTokKind::LBrace {
                        let eb_end = skip_balanced_group(body, i + 1);
                        out.push(body[i].clone());
                        out.push(body[i + 1].clone());
                        out.extend(desugar_iter_block(&body[i + 2..eb_end - 1], uid, &col_kinds));
                        out.push(body[eb_end - 1].clone());
                        i = eb_end;
                        break;
                    } else if i + 1 < n && body[i + 1].is_ident("if") {
                        // Rewrite `else if ...` as `else { if ... }` via recursive `desugar_iter_block`!
                        let mut end_chain = i + 1;
                        while end_chain < n {
                            if body[end_chain].is_ident("if") {
                                let mut clb = end_chain + 1;
                                let mut cd = 0usize;
                                while clb < n {
                                    if body[clb].kind == PreTokKind::LBrace && cd == 0 {
                                        break;
                                    }
                                    if Delim::from_open(body[clb].kind).is_some() {
                                        cd += 1;
                                    } else if matches!(
                                        body[clb].kind,
                                        PreTokKind::RParen | PreTokKind::RBracket | PreTokKind::RBrace
                                    ) {
                                        cd = cd.saturating_sub(1);
                                    }
                                    clb += 1;
                                }
                                if clb < n && body[clb].kind == PreTokKind::LBrace {
                                    end_chain = skip_balanced_group(body, clb);
                                    if end_chain < n && body[end_chain].is_ident("else") {
                                        if end_chain + 1 < n && body[end_chain + 1].kind == PreTokKind::LBrace {
                                            end_chain = skip_balanced_group(body, end_chain + 1);
                                            break;
                                        } else if end_chain + 1 < n && body[end_chain + 1].is_ident("if") {
                                            end_chain += 1;
                                            continue;
                                        }
                                    }
                                }
                            }
                            break;
                        }
                        out.push(body[i].clone());
                        out.push(PreTok::synth(PreTokKind::LBrace, "{"));
                        out.extend(desugar_iter_block(&body[i + 1..end_chain], uid, &col_kinds));
                        out.push(PreTok::synth(PreTokKind::RBrace, "}"));
                        i = end_chain;
                        break;
                    } else {
                        break;
                    }
                }
                continue;
            }
        }

        // 6. `match <scrut> { ... }`
        if body[i].is_ident("match") {
            let mut lb = i + 1;
            let mut d = 0usize;
            while lb < n {
                if body[lb].kind == PreTokKind::LBrace && d == 0 {
                    break;
                }
                if Delim::from_open(body[lb].kind).is_some() {
                    d += 1;
                } else if matches!(body[lb].kind, PreTokKind::RParen | PreTokKind::RBracket | PreTokKind::RBrace) {
                    d = d.saturating_sub(1);
                }
                lb += 1;
            }
            if lb < n && body[lb].kind == PreTokKind::LBrace {
                let rb_end = skip_balanced_group(body, lb);
                let mut hoisted = Vec::new();
                let scrut = desugar_iter_expr(&body[i + 1..lb], &mut hoisted, uid, &col_kinds);
                out.extend(hoisted);
                out.push(body[i].clone());
                out.extend(scrut);
                out.push(body[lb].clone());
                // Recursively desugar `{ ... }` blocks inside match arms
                let mut m = lb + 1;
                while m < rb_end - 1 {
                    if body[m].kind == PreTokKind::LBrace {
                        let aend = skip_balanced_group(body, m);
                        out.push(body[m].clone());
                        out.extend(desugar_iter_block(&body[m + 1..aend - 1], uid, &col_kinds));
                        out.push(body[aend - 1].clone());
                        m = aend;
                    } else {
                        out.push(body[m].clone());
                        m += 1;
                    }
                }
                out.push(body[rb_end - 1].clone());
                i = rb_end;
                continue;
            }
        }

        // 7. Nested `fn` / `struct` / `enum` / `impl` inside a block: skip item header and desugar fn body if any
        if body[i].is_ident("struct")
            || body[i].is_ident("enum")
            || body[i].is_ident("const")
            || body[i].is_ident("static")
            || body[i].is_ident("type")
        {
            let end = scan_item_end(body, i);
            out.extend_from_slice(&body[i..end]);
            i = end;
            continue;
        }

        // 8. Regular statement terminated by depth-0 `;` (or final tail expression of block!)
        let mut st_end = i;
        let mut d = 0usize;
        while st_end < n {
            if Delim::from_open(body[st_end].kind).is_some() {
                d += 1;
            } else if matches!(body[st_end].kind, PreTokKind::RParen | PreTokKind::RBracket | PreTokKind::RBrace) {
                d = d.saturating_sub(1);
            } else if d == 0 && body[st_end].is_punct(";") {
                break;
            }
            st_end += 1;
        }
        let has_semi = st_end < n && body[st_end].is_punct(";");
        let stmt = &body[i..st_end];

        // Special case: `let [mut] pat [: Ty] = <entire_consumer_chain>;` (passes `hint_ty` directly!)
        if stmt.len() >= 4 && stmt[0].is_ident("let") {
            let mut eq_pos = None;
            let mut colon_pos = None;
            let mut sd = 0usize;
            for (idx, t) in stmt.iter().enumerate().skip(1) {
                if Delim::from_open(t.kind).is_some() {
                    sd += 1;
                } else if matches!(t.kind, PreTokKind::RParen | PreTokKind::RBracket | PreTokKind::RBrace) {
                    sd = sd.saturating_sub(1);
                } else if sd == 0 {
                    if t.is_punct(":") && colon_pos.is_none() {
                        colon_pos = Some(idx);
                    } else if t.is_punct("=") {
                        eq_pos = Some(idx);
                        break;
                    }
                }
            }
            if let Some(ep) = eq_pos {
                let rhs = &stmt[ep + 1..];
                let hint_ty = colon_pos.and_then(|cp| (cp + 1 < ep).then_some(&stmt[cp + 1..ep]));
                // Track `let [mut] name [: BTreeMap/BTreeSet] = ...` for sorted `.iter()` dispatch!
                let name_idx = if stmt.len() > 2 && stmt[1].is_ident("mut") { 2 } else { 1 };
                if name_idx < ep && stmt[name_idx].kind == PreTokKind::Ident {
                    let bkind = hint_ty.and_then(detect_btree_col_kind).or_else(|| detect_btree_col_kind(rhs));
                    if let Some(ck) = bkind {
                        col_kinds.insert(stmt[name_idx].text.clone(), ck);
                    } else {
                        col_kinds.remove(&stmt[name_idx].text);
                    }
                }
                if let Some(chain) = try_parse_iter_chain(rhs, 0, true, &col_kinds) {
                    if chain.end == rhs.len() {
                        out.extend_from_slice(&stmt[..=ep]);
                        out.extend(lower_iter_consumer_chain(&chain, hint_ty, uid, &col_kinds));
                        if has_semi {
                            out.push(body[st_end].clone());
                        }
                        i = if has_semi { st_end + 1 } else { st_end };
                        continue;
                    }
                }
                let mut hoisted = Vec::new();
                let new_rhs = desugar_iter_expr(rhs, &mut hoisted, uid, &col_kinds);
                if !hoisted.is_empty() {
                    out.extend_from_slice(&stmt[..=ep]);
                    out.push(PreTok::synth(PreTokKind::LBrace, "{"));
                    out.extend(hoisted);
                    out.extend(new_rhs);
                    out.push(PreTok::synth(PreTokKind::RBrace, "}"));
                } else {
                    out.extend_from_slice(&stmt[..=ep]);
                    out.extend(new_rhs);
                }
                if has_semi {
                    out.push(body[st_end].clone());
                }
                i = if has_semi { st_end + 1 } else { st_end };
                continue;
            }
        }

        // Special case: `v.retain(|&x| pred);` zero-allocation in-place compaction
        if let Some(ret_blk) = try_desugar_vec_retain(stmt, uid) {
            out.extend(ret_blk);
            if has_semi {
                out.push(body[st_end].clone());
            }
            i = if has_semi { st_end + 1 } else { st_end };
            continue;
        }

        // Special case: standalone consumer expression statement (`arr.iter().for_each(...);` or tail expression)
        if let Some(chain) = try_parse_iter_chain(stmt, 0, true, &col_kinds) {
            if chain.end == stmt.len() {
                out.extend(lower_iter_consumer_chain(&chain, None, uid, &col_kinds));
                if has_semi {
                    out.push(body[st_end].clone());
                }
                i = if has_semi { st_end + 1 } else { st_end };
                continue;
            }
        }

        let mut hoisted = Vec::new();
        let new_stmt = desugar_iter_expr(stmt, &mut hoisted, uid, &col_kinds);
        out.extend(hoisted);
        out.extend(new_stmt);
        if has_semi {
            out.push(body[st_end].clone());
        }
        i = if has_semi { st_end + 1 } else { st_end };
    }
    out
}

fn collect_fn_param_btree_kinds(sig: &[PreTok]) -> HashMap<String, &'static str> {
    let mut map = HashMap::new();
    let Some(lp) = sig.iter().position(|t| t.kind == PreTokKind::LParen) else {
        return map;
    };
    let rp_end = skip_balanced_group(sig, lp);
    if rp_end <= lp + 2 {
        return map;
    }
    for param in split_top_level_commas(&sig[lp + 1..rp_end - 1]) {
        if let Some(col) = param.iter().position(|t| t.is_punct(":")) {
            let name_idx = if !param.is_empty() && param[0].is_ident("mut") { 1 } else { 0 };
            if name_idx < col && param[name_idx].kind == PreTokKind::Ident {
                if let Some(ck) = detect_btree_col_kind(&param[col + 1..]) {
                    map.insert(param[name_idx].text.clone(), ck);
                }
            }
        }
    }
    map
}

/// Desugar functional Rust iterator pipelines (`.iter().filter(...).map(...).sum()`, `.count()`,
/// `.any()`, `.all()`, `.position()`, `.find()`, `.fold()`, `.for_each()`, `.collect()`, `.min()`,
/// `.max()`, `.nth()`, `.last()`, `.skip()`, `.take()`, `.step_by()`, `.copied()`, `.filter_map()`,
/// `.flat_map()`, `.flatten()`, `.zip()`, `.chain()`, `BTreeMap`/`BTreeSet` sorted iteration, & `Vec::retain()`)
/// into zero-overhead native `for` loops compiled through GPU borrowck, GPU frontend, MIR opt, and ARM64.
fn desugar_iterator_chains(tokens: &[PreTok]) -> Vec<PreTok> {
    let has_any = tokens.iter().any(|t| {
        t.kind == PreTokKind::Ident
            && matches!(
                t.text.as_str(),
                "sum"
                    | "product"
                    | "count"
                    | "any"
                    | "all"
                    | "position"
                    | "fold"
                    | "for_each"
                    | "collect"
                    | "filter"
                    | "filter_map"
                    | "flat_map"
                    | "flatten"
                    | "map"
                    | "skip"
                    | "take"
                    | "step_by"
                    | "nth"
                    | "last"
                    | "find"
                    | "min"
                    | "max"
                    | "zip"
                    | "chain"
                    | "keys"
                    | "values"
                    | "retain"
                    | "BTreeMap"
                    | "BTreeSet"
            )
    });
    if !has_any {
        return tokens.to_vec();
    }

    let mut out = Vec::with_capacity(tokens.len());
    let mut uid = 0usize;
    let n = tokens.len();
    let mut i = 0usize;
    while i < n {
        if tokens[i].is_ident("fn") {
            let mut p = i + 1;
            let mut d = 0usize;
            while p < n {
                if d == 0 && (tokens[p].kind == PreTokKind::LBrace || tokens[p].is_punct(";")) {
                    break;
                }
                if Delim::from_open(tokens[p].kind).is_some() {
                    d += 1;
                } else if matches!(tokens[p].kind, PreTokKind::RParen | PreTokKind::RBracket | PreTokKind::RBrace) {
                    d = d.saturating_sub(1);
                }
                p += 1;
            }
            if p < n && tokens[p].kind == PreTokKind::LBrace {
                let end = skip_balanced_group(tokens, p);
                let col_kinds = collect_fn_param_btree_kinds(&tokens[i..p]);
                out.extend_from_slice(&tokens[i..=p]);
                out.extend(desugar_iter_block(&tokens[p + 1..end - 1], &mut uid, &col_kinds));
                out.push(tokens[end - 1].clone());
                i = end;
                continue;
            }
        }
        out.push(tokens[i].clone());
        i += 1;
    }
    out
}

// =============================================================================
// 6C. GENERIC FREE-FUNCTION TYPE INFERENCE & OPTION/RESULT COMBINATORS
// =============================================================================

#[derive(Clone, Debug)]
struct FnSigInfo {
    type_params: Vec<String>,
    param_tys: Vec<Vec<PreTok>>,
    ret_ty: Option<Vec<PreTok>>,
}

/// Extract the comma-separated generic type arguments from `Outer<A, B, ...>`, handling nested `<>` & `>>`.
fn extract_generic_args(ty: &[PreTok], outer: &str) -> Option<Vec<Vec<PreTok>>> {
    let n = ty.len();
    if n < 4 || !ty[0].is_ident(outer) || !ty[1].is_punct("<") {
        return None;
    }
    // Find matching `>` for `ty[1]`
    let mut angle = 1usize;
    let mut d = 0usize;
    let mut parts: Vec<Vec<PreTok>> = Vec::new();
    let mut cur: Vec<PreTok> = Vec::new();
    let mut i = 2usize;
    while i < n && angle > 0 {
        if Delim::from_open(ty[i].kind).is_some() {
            d += 1;
            cur.push(ty[i].clone());
        } else if matches!(ty[i].kind, PreTokKind::RParen | PreTokKind::RBracket | PreTokKind::RBrace) {
            d = d.saturating_sub(1);
            cur.push(ty[i].clone());
        } else if d == 0 && ty[i].is_punct("<") {
            angle += 1;
            cur.push(ty[i].clone());
        } else if d == 0 && ty[i].is_punct(">") {
            angle -= 1;
            if angle == 0 {
                if !cur.is_empty() {
                    parts.push(cur);
                }
                return if i + 1 == n { Some(parts) } else { None };
            }
            cur.push(ty[i].clone());
        } else if d == 0 && ty[i].is_punct(">>") {
            if angle == 1 {
                return None;
            } else if angle == 2 {
                cur.push(PreTok::punct(">"));
                parts.push(cur);
                return if i + 1 == n { Some(parts) } else { None };
            } else {
                angle -= 2;
                cur.push(ty[i].clone());
            }
        } else if d == 0 && angle == 1 && ty[i].is_punct(",") {
            parts.push(std::mem::take(&mut cur));
        } else {
            cur.push(ty[i].clone());
        }
        i += 1;
    }
    None
}

/// Strip leading `& ['a] [mut]` from a type token slice, returning `(is_ref, is_mut, inner)`.
fn strip_ref_ty(ty: &[PreTok]) -> (bool, bool, &[PreTok]) {
    if ty.is_empty() || !ty[0].is_punct("&") {
        return (false, false, ty);
    }
    let mut p = 1usize;
    if p < ty.len() && ty[p].kind == PreTokKind::Lifetime {
        p += 1;
    }
    let mut is_mut = false;
    if p < ty.len() && ty[p].is_ident("mut") {
        is_mut = true;
        p += 1;
    }
    (true, is_mut, &ty[p..])
}

/// Extract element type from `[T]` or `[T; N]`.
fn extract_bracket_elem_ty(ty: &[PreTok]) -> Option<&[PreTok]> {
    if ty.len() < 3 || ty[0].kind != PreTokKind::LBracket || ty[ty.len() - 1].kind != PreTokKind::RBracket {
        return None;
    }
    let inner = &ty[1..ty.len() - 1];
    let mut d = 0usize;
    let mut angle = 0usize;
    for (idx, t) in inner.iter().enumerate() {
        if Delim::from_open(t.kind).is_some() {
            d += 1;
        } else if matches!(t.kind, PreTokKind::RParen | PreTokKind::RBracket | PreTokKind::RBrace) {
            d = d.saturating_sub(1);
        } else if d == 0 {
            if t.is_punct("<") {
                angle += 1;
            } else if t.is_punct(">") {
                angle = angle.saturating_sub(1);
            } else if t.is_punct(">>") {
                angle = angle.saturating_sub(2);
            } else if angle == 0 && t.is_punct(";") {
                return (idx > 0).then_some(&inner[..idx]);
            }
        }
    }
    Some(inner)
}

/// Split top-level elements of a tuple type `(T0, T1, ...)`.
fn extract_tuple_tys(ty: &[PreTok]) -> Option<Vec<Vec<PreTok>>> {
    if ty.len() < 4 || ty[0].kind != PreTokKind::LParen || ty[ty.len() - 1].kind != PreTokKind::RParen {
        return None;
    }
    let inner = &ty[1..ty.len() - 1];
    let mut parts = Vec::new();
    let mut cur = Vec::new();
    let mut d = 0usize;
    let mut angle = 0usize;
    for t in inner {
        if Delim::from_open(t.kind).is_some() {
            d += 1;
            cur.push(t.clone());
        } else if matches!(t.kind, PreTokKind::RParen | PreTokKind::RBracket | PreTokKind::RBrace) {
            d = d.saturating_sub(1);
            cur.push(t.clone());
        } else if d == 0 && t.is_punct("<") {
            angle += 1;
            cur.push(t.clone());
        } else if d == 0 && t.is_punct(">") {
            angle = angle.saturating_sub(1);
            cur.push(t.clone());
        } else if d == 0 && t.is_punct(">>") {
            angle = angle.saturating_sub(2);
            cur.push(t.clone());
        } else if d == 0 && angle == 0 && t.is_punct(",") {
            parts.push(std::mem::take(&mut cur));
        } else {
            cur.push(t.clone());
        }
    }
    if !cur.is_empty() {
        parts.push(cur);
    }
    (parts.len() >= 2).then_some(parts)
}

fn subst_type_params(ty: &[PreTok], map: &HashMap<String, Vec<PreTok>>) -> Vec<PreTok> {
    let mut out = Vec::with_capacity(ty.len());
    for (idx, t) in ty.iter().enumerate() {
        if t.kind == PreTokKind::Ident
            && !(idx > 0 && ty[idx - 1].is_punct("::"))
            && let Some(rep) = map.get(&t.text)
        {
            out.extend(rep.iter().cloned());
            continue;
        }
        out.push(t.clone());
    }
    out
}

fn unify_type_pattern(
    pat: &[PreTok],
    arg: &[PreTok],
    tp_set: &HashSet<&str>,
    bindings: &mut HashMap<String, Vec<PreTok>>,
) {
    if pat.is_empty() || arg.is_empty() {
        return;
    }
    // Single type parameter `T`
    if pat.len() == 1 && pat[0].kind == PreTokKind::Ident && tp_set.contains(pat[0].text.as_str()) {
        let key = pat[0].text.clone();
        match bindings.get(&key) {
            None => {
                bindings.insert(key, arg.to_vec());
            }
            Some(prev) => {
                // Allow a more specific numeric type (e.g. `u64`/`usize`/`f64`) to override default unsuffixed `i64`
                if prev.len() == 1 && prev[0].is_ident("i64") && !(arg.len() == 1 && arg[0].is_ident("i64")) {
                    bindings.insert(key, arg.to_vec());
                }
            }
        }
        return;
    }
    // Reference pattern `&P` / `&mut P` / `&[P]` / `&mut [P]`
    let (p_ref, _, p_in) = strip_ref_ty(pat);
    let (a_ref, _, a_in) = strip_ref_ty(arg);
    if p_ref && a_ref {
        // `&[P]` matching `&[A]`, `&[A; N]`, or `&Vec<A>`
        if let Some(p_elem) = extract_bracket_elem_ty(p_in) {
            if let Some(a_elem) = extract_bracket_elem_ty(a_in) {
                unify_type_pattern(p_elem, a_elem, tp_set, bindings);
                return;
            }
            if let Some(vargs) = extract_generic_args(a_in, "Vec")
                && vargs.len() == 1
            {
                unify_type_pattern(p_elem, &vargs[0], tp_set, bindings);
                return;
            }
        }
        unify_type_pattern(p_in, a_in, tp_set, bindings);
        return;
    }
    // Array pattern `[P; N]`
    if let (Some(pe), Some(ae)) = (extract_bracket_elem_ty(pat), extract_bracket_elem_ty(arg)) {
        unify_type_pattern(pe, ae, tp_set, bindings);
        return;
    }
    // Tuple pattern `(P0, P1, ...)`
    if let (Some(pt), Some(at)) = (extract_tuple_tys(pat), extract_tuple_tys(arg))
        && pt.len() == at.len()
    {
        for (p, a) in pt.iter().zip(at.iter()) {
            unify_type_pattern(p, a, tp_set, bindings);
        }
        return;
    }
    // Generic nominal type `Name<P0, P1, ...>`
    if pat[0].kind == PreTokKind::Ident
        && arg[0].kind == PreTokKind::Ident
        && pat[0].text == arg[0].text
        && let (Some(pa), Some(aa)) = (extract_generic_args(pat, &pat[0].text), extract_generic_args(arg, &arg[0].text))
        && pa.len() == aa.len()
    {
        for (p, a) in pa.iter().zip(aa.iter()) {
            unify_type_pattern(p, a, tp_set, bindings);
        }
    }
}

/// Collect top-level (non-method) function signatures for type inference and generic call resolution.
fn collect_top_level_fn_sigs(tokens: &[PreTok]) -> HashMap<String, FnSigInfo> {
    let mut map = HashMap::new();
    let n = tokens.len();
    let mut i = 0usize;
    let mut brace_depth = 0usize;
    while i < n {
        if tokens[i].kind == PreTokKind::LBrace {
            brace_depth += 1;
            i += 1;
            continue;
        }
        if tokens[i].kind == PreTokKind::RBrace {
            brace_depth = brace_depth.saturating_sub(1);
            i += 1;
            continue;
        }
        if brace_depth == 0 && tokens[i].is_ident("fn") && i + 1 < n && tokens[i + 1].kind == PreTokKind::Ident {
            let fname = tokens[i + 1].text.clone();
            let mut p = i + 2;
            let mut type_params = Vec::new();
            if p < n && tokens[p].is_punct("<") {
                p += 1;
                let mut angle = 1usize;
                let mut cur = Vec::new();
                while p < n && angle > 0 {
                    if tokens[p].is_punct("<") {
                        angle += 1;
                        cur.push(tokens[p].clone());
                    } else if tokens[p].is_punct(">") {
                        angle -= 1;
                        if angle == 0 {
                            if let Some(first) = cur.first()
                                && first.kind == PreTokKind::Ident
                            {
                                type_params.push(first.text.clone());
                            }
                            p += 1;
                            break;
                        }
                        cur.push(tokens[p].clone());
                    } else if tokens[p].is_punct(">>") {
                        angle = angle.saturating_sub(2);
                        if angle == 0 {
                            if let Some(first) = cur.first()
                                && first.kind == PreTokKind::Ident
                            {
                                type_params.push(first.text.clone());
                            }
                            p += 1;
                            break;
                        }
                        cur.push(tokens[p].clone());
                    } else if angle == 1 && tokens[p].is_punct(",") {
                        if let Some(first) = cur.first()
                            && first.kind == PreTokKind::Ident
                        {
                            type_params.push(first.text.clone());
                        }
                        cur.clear();
                    } else {
                        cur.push(tokens[p].clone());
                    }
                    p += 1;
                }
            }
            if p < n && tokens[p].kind == PreTokKind::LParen {
                let rp_end = skip_balanced_group(tokens, p);
                let param_slice = &tokens[p + 1..rp_end - 1];
                let raw_params = if param_slice.is_empty() { Vec::new() } else { split_top_level_commas(param_slice) };
                let mut param_tys = Vec::new();
                for rp in raw_params {
                    let mut colon = None;
                    let mut pd = 0usize;
                    for (idx, t) in rp.iter().enumerate() {
                        if Delim::from_open(t.kind).is_some() {
                            pd += 1;
                        } else if matches!(t.kind, PreTokKind::RParen | PreTokKind::RBracket | PreTokKind::RBrace) {
                            pd = pd.saturating_sub(1);
                        } else if pd == 0 && t.is_punct(":") {
                            colon = Some(idx);
                            break;
                        }
                    }
                    if let Some(cp) = colon {
                        param_tys.push(rp[cp + 1..].to_vec());
                    }
                }
                let mut q = rp_end;
                let mut ret_ty = None;
                if q < n && tokens[q].is_punct("->") {
                    q += 1;
                    let rt_start = q;
                    let mut rd = 0usize;
                    while q < n {
                        if rd == 0
                            && (tokens[q].kind == PreTokKind::LBrace
                                || tokens[q].is_ident("where")
                                || tokens[q].is_punct(";"))
                        {
                            break;
                        }
                        if Delim::from_open(tokens[q].kind).is_some() {
                            rd += 1;
                        } else if matches!(
                            tokens[q].kind,
                            PreTokKind::RParen | PreTokKind::RBracket | PreTokKind::RBrace
                        ) {
                            rd = rd.saturating_sub(1);
                        }
                        q += 1;
                    }
                    if q > rt_start {
                        ret_ty = Some(tokens[rt_start..q].to_vec());
                    }
                }
                map.insert(fname, FnSigInfo { type_params, param_tys, ret_ty });
            }
        }
        i += 1;
    }
    map
}

/// Extract `(param_name, param_ty)` pairs from a function parameter list `(p0: Ty0, mut p1: Ty1, ...)`.
fn parse_fn_param_bindings(param_slice: &[PreTok]) -> Vec<(String, Vec<PreTok>)> {
    if param_slice.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::new();
    for rp in split_top_level_commas(param_slice) {
        let mut colon = None;
        let mut pd = 0usize;
        for (idx, t) in rp.iter().enumerate() {
            if Delim::from_open(t.kind).is_some() {
                pd += 1;
            } else if matches!(t.kind, PreTokKind::RParen | PreTokKind::RBracket | PreTokKind::RBrace) {
                pd = pd.saturating_sub(1);
            } else if pd == 0 && t.is_punct(":") {
                colon = Some(idx);
                break;
            }
        }
        if let Some(cp) = colon {
            let lhs = &rp[..cp];
            let pname = if lhs.len() == 1 && lhs[0].kind == PreTokKind::Ident {
                Some(lhs[0].text.clone())
            } else if lhs.len() == 2 && lhs[0].is_ident("mut") && lhs[1].kind == PreTokKind::Ident {
                Some(lhs[1].text.clone())
            } else {
                None
            };
            if let Some(name) = pname
                && cp + 1 < rp.len()
            {
                out.push((name, rp[cp + 1..].to_vec()));
            }
        }
    }
    out
}

/// Infer a best-effort Rust type token slice for `expr` using local variable & function signature environments.
fn infer_expr_ty(
    expr: &[PreTok],
    vars: &HashMap<String, Vec<PreTok>>,
    fn_sigs: &HashMap<String, FnSigInfo>,
) -> Option<Vec<PreTok>> {
    let n = expr.len();
    if n == 0 {
        return None;
    }
    // Strip outer parens `(e)` (but not tuples `(a, b)`)
    if expr[0].kind == PreTokKind::LParen && skip_balanced_group(expr, 0) == n {
        let inner = &expr[1..n - 1];
        let elems = if inner.is_empty() { Vec::new() } else { split_iter_call_args(inner) };
        if elems.len() == 1 {
            return infer_expr_ty(&elems[0], vars, fn_sigs);
        }
        if elems.len() >= 2 {
            let mut out = vec![PreTok::synth(PreTokKind::LParen, "(")];
            for (idx, el) in elems.iter().enumerate() {
                if idx > 0 {
                    out.push(PreTok::punct(","));
                }
                out.extend(infer_expr_ty(el, vars, fn_sigs)?);
            }
            out.push(PreTok::synth(PreTokKind::RParen, ")"));
            return Some(out);
        }
        return None;
    }

    // Check top-level `as Ty` cast or binary operators (lowest precedence first)
    let mut d = 0usize;
    let mut angle = 0usize;
    let mut last_as: Option<usize> = None;
    let mut has_cmp = false;
    let mut first_arith: Option<usize> = None;
    for idx in 0..n {
        if Delim::from_open(expr[idx].kind).is_some() {
            d += 1;
        } else if matches!(expr[idx].kind, PreTokKind::RParen | PreTokKind::RBracket | PreTokKind::RBrace) {
            d = d.saturating_sub(1);
        } else if d == 0 {
            if expr[idx].is_punct("::") && idx + 1 < n && expr[idx + 1].is_punct("<") {
                angle += 1;
            } else if angle > 0 && expr[idx].is_punct("<") {
                angle += 1;
            } else if angle > 0 && expr[idx].is_punct(">") {
                angle = angle.saturating_sub(1);
            } else if angle > 0 && expr[idx].is_punct(">>") {
                angle = angle.saturating_sub(2);
            } else if angle == 0 {
                if expr[idx].is_ident("as") {
                    last_as = Some(idx);
                } else if matches!(expr[idx].text.as_str(), "==" | "!=" | "<" | "<=" | ">" | ">=" | "&&" | "||")
                    && expr[idx].kind == PreTokKind::Punct
                {
                    has_cmp = true;
                } else if idx > 0
                    && expr[idx].kind == PreTokKind::Punct
                    && matches!(expr[idx].text.as_str(), "+" | "-" | "*" | "/" | "%" | "&" | "|" | "^" | "<<" | ">>")
                    && first_arith.is_none()
                {
                    first_arith = Some(idx);
                }
            }
        }
    }
    if has_cmp {
        return Some(vec![PreTok::ident("bool")]);
    }
    if let Some(ap) = first_arith {
        let lt = infer_expr_ty(&expr[..ap], vars, fn_sigs);
        let rt = infer_expr_ty(&expr[ap + 1..], vars, fn_sigs);
        if rt.as_ref().is_some_and(|t| t.len() == 1 && t[0].is_ident("f64")) {
            return rt;
        }
        return lt.or(rt);
    }
    if let Some(ap) = last_as
        && ap + 1 < n
    {
        return Some(expr[ap + 1..].to_vec());
    }

    // Unary prefix: `-`, `!`, `&`, `&mut`, `*`
    if expr[0].is_punct("!") {
        return Some(vec![PreTok::ident("bool")]);
    }
    if expr[0].is_punct("-") {
        return infer_expr_ty(&expr[1..], vars, fn_sigs);
    }
    if expr[0].is_punct("&") {
        let is_mut = n > 1 && expr[1].is_ident("mut");
        let inner = infer_expr_ty(&expr[if is_mut { 2 } else { 1 }..], vars, fn_sigs)?;
        let mut out = vec![PreTok::punct("&")];
        if is_mut {
            out.push(PreTok::ident("mut"));
        }
        out.extend(inner);
        return Some(out);
    }
    if expr[0].is_punct("*") {
        let inner = infer_expr_ty(&expr[1..], vars, fn_sigs)?;
        return Some(peel_ref_layers_ty(&inner, 1));
    }

    // Array literal `[e0, ...]` or `[val; N]`
    if expr[0].kind == PreTokKind::LBracket && skip_balanced_group(expr, 0) == n {
        let inner = &expr[1..n - 1];
        if inner.is_empty() {
            return None;
        }
        // Check `[val; N]`
        let mut bd = 0usize;
        for (idx, t) in inner.iter().enumerate() {
            if Delim::from_open(t.kind).is_some() {
                bd += 1;
            } else if matches!(t.kind, PreTokKind::RParen | PreTokKind::RBracket | PreTokKind::RBrace) {
                bd = bd.saturating_sub(1);
            } else if bd == 0 && t.is_punct(";") {
                let ety = infer_expr_ty(&inner[..idx], vars, fn_sigs)?;
                let mut out = vec![PreTok::synth(PreTokKind::LBracket, "[")];
                out.extend(ety);
                out.push(PreTok::punct(";"));
                out.extend_from_slice(&inner[idx + 1..]);
                out.push(PreTok::synth(PreTokKind::RBracket, "]"));
                return Some(out);
            }
        }
        let elems = split_iter_call_args(inner);
        let ety = infer_expr_ty(&elems[0], vars, fn_sigs)?;
        let mut out = vec![PreTok::synth(PreTokKind::LBracket, "[")];
        out.extend(ety);
        out.push(PreTok::punct(";"));
        out.push(PreTok::synth(PreTokKind::Int, elems.len().to_string()));
        out.push(PreTok::synth(PreTokKind::RBracket, "]"));
        return Some(out);
    }

    // Parse primary head + trailing postfix methods/fields
    let (mut cur_ty, mut p): (Option<Vec<PreTok>>, usize) = match expr[0].kind {
        PreTokKind::String => {
            if expr[0].text.starts_with("b\"") || expr[0].text.starts_with("br") {
                (lex_pre_tokens("&[u8]").ok(), 1)
            } else {
                (lex_pre_tokens("&str").ok(), 1)
            }
        }
        PreTokKind::Char => {
            if expr[0].text.starts_with("b'") {
                (Some(vec![PreTok::ident("u8")]), 1)
            } else {
                (Some(vec![PreTok::ident("char")]), 1)
            }
        }
        PreTokKind::Int => {
            let s = expr[0].text.as_str();
            let ty_name = if s.ends_with("f64") || s.ends_with("f32") {
                "f64"
            } else if s.ends_with("u64") {
                "u64"
            } else if s.ends_with("usize") {
                "usize"
            } else if s.ends_with("i64") {
                "i64"
            } else if s.ends_with("isize") {
                "isize"
            } else if s.ends_with("u32") {
                "u32"
            } else if s.ends_with("i32") {
                "i32"
            } else if s.ends_with("u8") {
                "u8"
            } else if s.contains('.')
                || (!s.starts_with("0x") && !s.starts_with("0X") && (s.contains('e') || s.contains('E')))
            {
                "f64"
            } else {
                "i64"
            };
            (Some(vec![PreTok::ident(ty_name)]), 1)
        }
        PreTokKind::LParen => {
            let end = skip_balanced_group(expr, 0);
            (infer_expr_ty(&expr[..end], vars, fn_sigs), end)
        }
        PreTokKind::LBrace => {
            let end = skip_balanced_group(expr, 0);
            // Infer from final expression of block if simple
            let inner = &expr[1..end - 1];
            let mut last_semi = None;
            let mut bd = 0usize;
            for (idx, t) in inner.iter().enumerate() {
                if Delim::from_open(t.kind).is_some() {
                    bd += 1;
                } else if matches!(t.kind, PreTokKind::RParen | PreTokKind::RBracket | PreTokKind::RBrace) {
                    bd = bd.saturating_sub(1);
                } else if bd == 0 && t.is_punct(";") {
                    last_semi = Some(idx);
                }
            }
            let tail = match last_semi {
                Some(sp) => &inner[sp + 1..],
                None => inner,
            };
            (infer_expr_ty(tail, vars, fn_sigs), end)
        }
        PreTokKind::Ident => {
            let id = expr[0].text.as_str();
            if id == "true" || id == "false" {
                (Some(vec![PreTok::ident("bool")]), 1)
            } else if id == "if" {
                // `if cond { t } else { f }`: infer from `t` branch
                let mut lb = 1usize;
                let mut bd = 0usize;
                while lb < n {
                    if bd == 0 && expr[lb].kind == PreTokKind::LBrace {
                        break;
                    }
                    if Delim::from_open(expr[lb].kind).is_some() {
                        bd += 1;
                    } else if matches!(expr[lb].kind, PreTokKind::RParen | PreTokKind::RBracket | PreTokKind::RBrace) {
                        bd = bd.saturating_sub(1);
                    }
                    lb += 1;
                }
                if lb < n && expr[lb].kind == PreTokKind::LBrace {
                    let rb = skip_balanced_group(expr, lb);
                    return infer_expr_ty(&expr[lb..rb], vars, fn_sigs);
                }
                return None;
            } else if id == "Some" && n >= 3 && expr[1].kind == PreTokKind::LParen {
                let end = skip_balanced_group(expr, 1);
                let inner_ty =
                    infer_expr_ty(&expr[2..end - 1], vars, fn_sigs).unwrap_or_else(|| vec![PreTok::ident("i64")]);
                let mut out = vec![PreTok::ident("Option"), PreTok::punct("<")];
                out.extend(inner_ty);
                out.push(PreTok::punct(">"));
                (Some(out), end)
            } else if id == "Ok" && n >= 3 && expr[1].kind == PreTokKind::LParen {
                let end = skip_balanced_group(expr, 1);
                let inner_ty =
                    infer_expr_ty(&expr[2..end - 1], vars, fn_sigs).unwrap_or_else(|| vec![PreTok::ident("i64")]);
                let mut out = vec![PreTok::ident("Result"), PreTok::punct("<")];
                out.extend(inner_ty);
                out.push(PreTok::punct(","));
                out.push(PreTok::ident("i64"));
                out.push(PreTok::punct(">"));
                (Some(out), end)
            } else if id == "Err" && n >= 3 && expr[1].kind == PreTokKind::LParen {
                let end = skip_balanced_group(expr, 1);
                let err_ty =
                    infer_expr_ty(&expr[2..end - 1], vars, fn_sigs).unwrap_or_else(|| vec![PreTok::ident("i64")]);
                let mut out =
                    vec![PreTok::ident("Result"), PreTok::punct("<"), PreTok::ident("i64"), PreTok::punct(",")];
                out.extend(err_ty);
                out.push(PreTok::punct(">"));
                (Some(out), end)
            } else if n > 1 && expr[1].is_punct("::") {
                let (tf, after_tf) = parse_opt_turbofish(expr, 1);
                if after_tf + 1 < n && expr[after_tf].is_punct("::") && expr[after_tf + 1].kind == PreTokKind::Ident {
                    let assoc = expr[after_tf + 1].text.as_str();
                    let mut end = after_tf + 2;
                    if end < n && expr[end].kind == PreTokKind::LParen {
                        end = skip_balanced_group(expr, end);
                    }
                    let ty = match id {
                        "String" => Some(vec![PreTok::ident("String")]),
                        "Option" | "Result" | "Vec" | "Box" | "HashMap" | "HashSet" | "BTreeMap" | "BTreeSet"
                        | "VecDeque" | "BinaryHeap" => {
                            let mut t = vec![PreTok::ident(id)];
                            if let Some(targs) = tf {
                                t.push(PreTok::punct("<"));
                                t.extend(targs);
                                t.push(PreTok::punct(">"));
                            }
                            Some(t)
                        }
                        "f64" | "f32" => Some(vec![PreTok::ident("f64")]),
                        "i64" | "u64" | "i32" | "u32" | "u8" | "isize" | "usize" => {
                            if assoc == "BITS" {
                                Some(vec![PreTok::ident("u32")])
                            } else {
                                Some(vec![PreTok::ident(id)])
                            }
                        }
                        _ => {
                            let mut t = vec![PreTok::ident(id)];
                            if let Some(targs) = tf {
                                t.push(PreTok::punct("<"));
                                t.extend(targs);
                                t.push(PreTok::punct(">"));
                            }
                            Some(t)
                        }
                    };
                    (ty, end)
                } else if after_tf < n && expr[after_tf].kind == PreTokKind::LParen {
                    // Generic free function call `foo::<T>(args)`
                    let end = skip_balanced_group(expr, after_tf);
                    let rty = fn_sigs.get(id).and_then(|sig| {
                        let rt = sig.ret_ty.as_ref()?;
                        if let Some(targs) = tf {
                            let parts = split_top_level_commas(&targs);
                            let mut map = HashMap::new();
                            for (tp, ta) in sig.type_params.iter().zip(parts.into_iter()) {
                                map.insert(tp.clone(), ta);
                            }
                            Some(subst_type_params(rt, &map))
                        } else {
                            Some(rt.clone())
                        }
                    });
                    (rty, end)
                } else {
                    (None, 1)
                }
            } else if n > 1 && expr[1].kind == PreTokKind::LParen {
                let end = skip_balanced_group(expr, 1);
                let rty = fn_sigs.get(id).and_then(|sig| {
                    let rt = sig.ret_ty.as_ref()?;
                    if sig.type_params.is_empty() {
                        Some(rt.clone())
                    } else {
                        let inner = &expr[2..end - 1];
                        let args = if inner.is_empty() { Vec::new() } else { split_iter_call_args(inner) };
                        let tp_set: HashSet<&str> = sig.type_params.iter().map(|s| s.as_str()).collect();
                        let mut bindings = HashMap::new();
                        for (pt, a) in sig.param_tys.iter().zip(args.iter()) {
                            if let Some(at) = infer_expr_ty(a, vars, fn_sigs) {
                                unify_type_pattern(pt, &at, &tp_set, &mut bindings);
                            }
                        }
                        if sig.type_params.iter().all(|tp| bindings.contains_key(tp)) {
                            Some(subst_type_params(rt, &bindings))
                        } else {
                            None
                        }
                    }
                });
                (rty, end)
            } else if n > 1
                && expr[1].kind == PreTokKind::LBrace
                && id.chars().next().is_some_and(|c| c.is_ascii_uppercase())
            {
                let end = skip_balanced_group(expr, 1);
                (Some(vec![PreTok::ident(id)]), end)
            } else {
                (vars.get(id).cloned(), 1)
            }
        }
        _ => (None, 1),
    };

    // Walk postfix `.method(...)` / `[idx]`
    while p < n {
        if expr[p].kind == PreTokKind::LBracket {
            let end = skip_balanced_group(expr, p);
            cur_ty = cur_ty.and_then(|t| {
                let (_, _, inner) = strip_ref_ty(&t);
                if let Some(el) = extract_bracket_elem_ty(inner) {
                    Some(el.to_vec())
                } else if let Some(va) = extract_generic_args(inner, "Vec")
                    && va.len() == 1
                {
                    Some(va[0].clone())
                } else {
                    None
                }
            });
            p = end;
        } else if expr[p].is_punct(".") && p + 1 < n {
            if expr[p + 1].kind == PreTokKind::Int {
                let idx_n: usize = expr[p + 1].text.parse().unwrap_or(99);
                cur_ty = cur_ty.and_then(|t| {
                    let (_, _, inner) = strip_ref_ty(&t);
                    extract_tuple_tys(inner).and_then(|mut ts| (idx_n < ts.len()).then(|| ts.remove(idx_n)))
                });
                p += 2;
                continue;
            }
            if expr[p + 1].kind != PreTokKind::Ident {
                break;
            }
            let mname = expr[p + 1].text.as_str();
            let (tf, after_tf) = parse_opt_turbofish(expr, p + 2);
            if after_tf < n && expr[after_tf].kind == PreTokKind::LParen {
                let end = skip_balanced_group(expr, after_tf);
                cur_ty = match mname {
                    "len" | "capacity" => Some(vec![PreTok::ident("usize")]),
                    "is_empty"
                    | "is_some"
                    | "is_none"
                    | "is_ok"
                    | "is_err"
                    | "contains"
                    | "starts_with"
                    | "ends_with"
                    | "is_sorted"
                    | "is_ascii"
                    | "is_ascii_digit"
                    | "is_ascii_alphabetic"
                    | "is_ascii_alphanumeric"
                    | "is_ascii_whitespace"
                    | "is_ascii_hexdigit"
                    | "is_ascii_lowercase"
                    | "is_ascii_uppercase" => Some(vec![PreTok::ident("bool")]),
                    "to_string" | "repeat" | "replace" => Some(vec![PreTok::ident("String")]),
                    "as_str" | "trim" | "trim_start" | "trim_end" => lex_pre_tokens("&str").ok(),
                    "as_bytes" => lex_pre_tokens("&[u8]").ok(),
                    "find" | "rfind" => lex_pre_tokens("Option<usize>").ok(),
                    "strip_prefix" | "strip_suffix" => lex_pre_tokens("Option<&str>").ok(),
                    "binary_search" => lex_pre_tokens("Result<usize, usize>").ok(),
                    "parse" => {
                        let t = tf.unwrap_or_else(|| vec![PreTok::ident("i64")]);
                        let mut out = vec![PreTok::ident("Result"), PreTok::punct("<")];
                        out.extend(t);
                        out.push(PreTok::punct(","));
                        out.push(PreTok::ident("i64"));
                        out.push(PreTok::punct(">"));
                        Some(out)
                    }
                    "ok" => cur_ty.and_then(|t| {
                        let args = extract_generic_args(&t, "Result")?;
                        let mut out = vec![PreTok::ident("Option"), PreTok::punct("<")];
                        out.extend(args[0].iter().cloned());
                        out.push(PreTok::punct(">"));
                        Some(out)
                    }),
                    "err" => cur_ty.and_then(|t| {
                        let args = extract_generic_args(&t, "Result")?;
                        if args.len() < 2 {
                            return None;
                        }
                        let mut out = vec![PreTok::ident("Option"), PreTok::punct("<")];
                        out.extend(args[1].iter().cloned());
                        out.push(PreTok::punct(">"));
                        Some(out)
                    }),
                    "unwrap" | "unwrap_or" | "expect" => cur_ty.and_then(|t| {
                        if let Some(args) = extract_generic_args(&t, "Option") {
                            Some(args[0].clone())
                        } else if let Some(args) = extract_generic_args(&t, "Result") {
                            Some(args[0].clone())
                        } else {
                            None
                        }
                    }),
                    "unwrap_err" => cur_ty.and_then(|t| {
                        let args = extract_generic_args(&t, "Result")?;
                        (args.len() >= 2).then(|| args[1].clone())
                    }),
                    "copied" | "cloned" => cur_ty.and_then(|t| {
                        let args = extract_generic_args(&t, "Option")?;
                        let (_, _, inner) = strip_ref_ty(&args[0]);
                        let mut out = vec![PreTok::ident("Option"), PreTok::punct("<")];
                        out.extend_from_slice(inner);
                        out.push(PreTok::punct(">"));
                        Some(out)
                    }),
                    "or" | "and" => cur_ty,
                    "pop" => cur_ty.and_then(|t| {
                        let (_, _, inner) = strip_ref_ty(&t);
                        if inner.len() == 1 && inner[0].is_ident("String") {
                            lex_pre_tokens("Option<char>").ok()
                        } else if let Some(args) =
                            extract_generic_args(inner, "Vec").or_else(|| extract_generic_args(inner, "BinaryHeap"))
                        {
                            let mut out = vec![PreTok::ident("Option"), PreTok::punct("<")];
                            out.extend(args[0].iter().cloned());
                            out.push(PreTok::punct(">"));
                            Some(out)
                        } else {
                            None
                        }
                    }),
                    "pop_front" | "pop_back" => cur_ty.and_then(|t| {
                        let (_, _, inner) = strip_ref_ty(&t);
                        let args = extract_generic_args(inner, "VecDeque")?;
                        let mut out = vec![PreTok::ident("Option"), PreTok::punct("<")];
                        out.extend(args[0].iter().cloned());
                        out.push(PreTok::punct(">"));
                        Some(out)
                    }),
                    "pop_first" | "pop_last" => cur_ty.and_then(|t| {
                        let (_, _, inner) = strip_ref_ty(&t);
                        let args = extract_generic_args(inner, "BTreeSet")?;
                        let mut out = vec![PreTok::ident("Option"), PreTok::punct("<")];
                        out.extend(args[0].iter().cloned());
                        out.push(PreTok::punct(">"));
                        Some(out)
                    }),
                    "first" | "last" => cur_ty.and_then(|t| {
                        let (_, _, inner) = strip_ref_ty(&t);
                        let args = extract_generic_args(inner, "BTreeSet")?;
                        let mut out = vec![PreTok::ident("Option"), PreTok::punct("<"), PreTok::punct("&")];
                        out.extend(args[0].iter().cloned());
                        out.push(PreTok::punct(">"));
                        Some(out)
                    }),
                    "get" => cur_ty.and_then(|t| {
                        let (_, _, inner) = strip_ref_ty(&t);
                        if let Some(args) =
                            extract_generic_args(inner, "HashMap").or_else(|| extract_generic_args(inner, "BTreeMap"))
                            && args.len() == 2
                        {
                            let mut out = vec![PreTok::ident("Option"), PreTok::punct("<"), PreTok::punct("&")];
                            out.extend(args[1].iter().cloned());
                            out.push(PreTok::punct(">"));
                            Some(out)
                        } else {
                            None
                        }
                    }),
                    "remove" => cur_ty.and_then(|t| {
                        let (_, _, inner) = strip_ref_ty(&t);
                        if let Some(args) =
                            extract_generic_args(inner, "HashMap").or_else(|| extract_generic_args(inner, "BTreeMap"))
                            && args.len() == 2
                        {
                            let mut out = vec![PreTok::ident("Option"), PreTok::punct("<")];
                            out.extend(args[1].iter().cloned());
                            out.push(PreTok::punct(">"));
                            Some(out)
                        } else {
                            Some(vec![PreTok::ident("bool")])
                        }
                    }),
                    "to_lowercase" | "to_uppercase" | "to_ascii_lowercase" | "to_ascii_uppercase" => {
                        Some(vec![PreTok::ident("String")])
                    }
                    "split_once" | "rsplit_once" => lex_pre_tokens("Option<(&str, &str)>").ok(),
                    "sqrt" | "abs" | "floor" | "ceil" | "round" | "trunc" | "mul_add" | "min" | "max" | "clamp" => {
                        cur_ty
                    }
                    "to_bits" => Some(vec![PreTok::ident("u64")]),
                    "leading_zeros" | "trailing_zeros" | "count_ones" => Some(vec![PreTok::ident("u32")]),
                    "swap_bytes" | "rotate_left" | "rotate_right" | "wrapping_add" | "wrapping_sub"
                    | "wrapping_mul" | "saturating_add" | "saturating_sub" | "pow" => cur_ty,
                    _ => None,
                };
                p = end;
            } else {
                cur_ty = None;
                p += 2;
            }
        } else {
            break;
        }
    }
    cur_ty
}

/// Rewrite un-turbofished generic free-function calls `foo(args...)` -> `foo::<T0, ...>(args...)` inside an expression.
fn infer_generic_calls_expr(
    expr: &[PreTok],
    hint_ty: Option<&[PreTok]>,
    vars: &HashMap<String, Vec<PreTok>>,
    fn_sigs: &HashMap<String, FnSigInfo>,
) -> Vec<PreTok> {
    let mut out = Vec::with_capacity(expr.len());
    let n = expr.len();
    let mut i = 0usize;
    while i < n {
        if expr[i].kind == PreTokKind::LBrace {
            let end = skip_balanced_group(expr, i);
            out.push(expr[i].clone());
            let mut inner_vars = vars.clone();
            out.extend(infer_generic_calls_block(&expr[i + 1..end - 1], &mut inner_vars, fn_sigs));
            out.push(expr[end - 1].clone());
            i = end;
            continue;
        }
        if expr[i].kind == PreTokKind::Ident
            && i + 1 < n
            && expr[i + 1].kind == PreTokKind::LParen
            && !(i > 0 && (expr[i - 1].is_punct(".") || expr[i - 1].is_punct("::")))
            && let Some(sig) = fn_sigs.get(&expr[i].text)
            && !sig.type_params.is_empty()
        {
            let rp_end = skip_balanced_group(expr, i + 1);
            let inner = &expr[i + 2..rp_end - 1];
            let raw_args = if inner.is_empty() { Vec::new() } else { split_iter_call_args(inner) };
            let new_args: Vec<Vec<PreTok>> =
                raw_args.iter().map(|a| infer_generic_calls_expr(a, None, vars, fn_sigs)).collect();
            let tp_set: HashSet<&str> = sig.type_params.iter().map(|s| s.as_str()).collect();
            let mut bindings: HashMap<String, Vec<PreTok>> = HashMap::new();
            for (pt, a) in sig.param_tys.iter().zip(new_args.iter()) {
                if let Some(at) = infer_expr_ty(a, vars, fn_sigs) {
                    unify_type_pattern(pt, &at, &tp_set, &mut bindings);
                }
            }
            // Also unify return type against `hint_ty` when this call IS the entire expression!
            if i == 0
                && rp_end == n
                && let (Some(rt), Some(ht)) = (sig.ret_ty.as_deref(), hint_ty)
            {
                unify_type_pattern(rt, ht, &tp_set, &mut bindings);
            }
            out.push(expr[i].clone());
            if sig.type_params.iter().all(|tp| bindings.contains_key(tp)) {
                out.push(PreTok::punct("::"));
                out.push(PreTok::punct("<"));
                for (ti, tp) in sig.type_params.iter().enumerate() {
                    if ti > 0 {
                        out.push(PreTok::punct(","));
                    }
                    out.extend(bindings[tp].iter().cloned());
                }
                out.push(PreTok::punct(">"));
            }
            out.push(PreTok::synth(PreTokKind::LParen, "("));
            for (ai, a) in new_args.into_iter().enumerate() {
                if ai > 0 {
                    out.push(PreTok::punct(","));
                }
                out.extend(a);
            }
            out.push(PreTok::synth(PreTokKind::RParen, ")"));
            i = rp_end;
            continue;
        }
        out.push(expr[i].clone());
        i += 1;
    }
    out
}

fn infer_generic_calls_block(
    body: &[PreTok],
    vars: &mut HashMap<String, Vec<PreTok>>,
    fn_sigs: &HashMap<String, FnSigInfo>,
) -> Vec<PreTok> {
    let mut out = Vec::with_capacity(body.len());
    let n = body.len();
    let mut i = 0usize;
    while i < n {
        if body[i].kind == PreTokKind::LBrace {
            let end = skip_balanced_group(body, i);
            out.push(body[i].clone());
            let mut inner_vars = vars.clone();
            out.extend(infer_generic_calls_block(&body[i + 1..end - 1], &mut inner_vars, fn_sigs));
            out.push(body[end - 1].clone());
            i = end;
            continue;
        }
        if body[i].is_ident("let") {
            let mut st_end = i;
            let mut d = 0usize;
            while st_end < n {
                if Delim::from_open(body[st_end].kind).is_some() {
                    d += 1;
                } else if matches!(body[st_end].kind, PreTokKind::RParen | PreTokKind::RBracket | PreTokKind::RBrace) {
                    d = d.saturating_sub(1);
                } else if d == 0 && body[st_end].is_punct(";") {
                    break;
                }
                st_end += 1;
            }
            let has_semi = st_end < n && body[st_end].is_punct(";");
            let stmt = &body[i..st_end];
            let mut eq_pos = None;
            let mut colon_pos = None;
            let mut sd = 0usize;
            for (idx, t) in stmt.iter().enumerate().skip(1) {
                if Delim::from_open(t.kind).is_some() {
                    sd += 1;
                } else if matches!(t.kind, PreTokKind::RParen | PreTokKind::RBracket | PreTokKind::RBrace) {
                    sd = sd.saturating_sub(1);
                } else if sd == 0 {
                    if t.is_punct(":") && colon_pos.is_none() {
                        colon_pos = Some(idx);
                    } else if t.is_punct("=") {
                        eq_pos = Some(idx);
                        break;
                    }
                }
            }
            if let Some(ep) = eq_pos {
                let hint_ty = colon_pos.and_then(|cp| (cp + 1 < ep).then_some(&stmt[cp + 1..ep]));
                let new_rhs = infer_generic_calls_expr(&stmt[ep + 1..], hint_ty, vars, fn_sigs);
                // Record variable binding type in `vars`
                let pat_end = colon_pos.unwrap_or(ep);
                let pat = &stmt[1..pat_end];
                let vname = if pat.len() == 1 && pat[0].kind == PreTokKind::Ident {
                    Some(pat[0].text.clone())
                } else if pat.len() == 2 && pat[0].is_ident("mut") && pat[1].kind == PreTokKind::Ident {
                    Some(pat[1].text.clone())
                } else {
                    None
                };
                if let Some(vn) = vname {
                    if let Some(ht) = hint_ty {
                        vars.insert(vn, ht.to_vec());
                    } else if let Some(inf) = infer_expr_ty(&new_rhs, vars, fn_sigs) {
                        vars.insert(vn, inf);
                    }
                }
                out.extend_from_slice(&stmt[..=ep]);
                out.extend(new_rhs);
                if has_semi {
                    out.push(body[st_end].clone());
                }
                i = if has_semi { st_end + 1 } else { st_end };
                continue;
            }
        }
        // Check for a generic free-function call at current token
        if body[i].kind == PreTokKind::Ident
            && i + 1 < n
            && body[i + 1].kind == PreTokKind::LParen
            && !(i > 0 && (body[i - 1].is_punct(".") || body[i - 1].is_punct("::")))
            && let Some(sig) = fn_sigs.get(&body[i].text)
            && !sig.type_params.is_empty()
        {
            let rp_end = skip_balanced_group(body, i + 1);
            out.extend(infer_generic_calls_expr(&body[i..rp_end], None, vars, fn_sigs));
            i = rp_end;
            continue;
        }
        out.push(body[i].clone());
        i += 1;
    }
    out
}

fn infer_generic_fn_calls(tokens: &[PreTok], fn_sigs: &HashMap<String, FnSigInfo>) -> Vec<PreTok> {
    if !fn_sigs.values().any(|s| !s.type_params.is_empty()) {
        return tokens.to_vec();
    }
    let mut out = Vec::with_capacity(tokens.len());
    let n = tokens.len();
    let mut i = 0usize;
    while i < n {
        if tokens[i].is_ident("fn") {
            let mut p = i + 1;
            let mut d = 0usize;
            let mut param_bounds: Option<(usize, usize)> = None;
            while p < n {
                if d == 0 && tokens[p].kind == PreTokKind::LParen && param_bounds.is_none() {
                    let rp_end = skip_balanced_group(tokens, p);
                    param_bounds = Some((p + 1, rp_end - 1));
                    p = rp_end;
                    continue;
                }
                if d == 0 && (tokens[p].kind == PreTokKind::LBrace || tokens[p].is_punct(";")) {
                    break;
                }
                if Delim::from_open(tokens[p].kind).is_some() {
                    d += 1;
                } else if matches!(tokens[p].kind, PreTokKind::RParen | PreTokKind::RBracket | PreTokKind::RBrace) {
                    d = d.saturating_sub(1);
                }
                p += 1;
            }
            if p < n && tokens[p].kind == PreTokKind::LBrace {
                let end = skip_balanced_group(tokens, p);
                let mut vars = HashMap::new();
                if let Some((ps, pe)) = param_bounds {
                    for (pn, pt) in parse_fn_param_bindings(&tokens[ps..pe]) {
                        vars.insert(pn, pt);
                    }
                }
                out.extend_from_slice(&tokens[i..=p]);
                out.extend(infer_generic_calls_block(&tokens[p + 1..end - 1], &mut vars, fn_sigs));
                out.push(tokens[end - 1].clone());
                i = end;
                continue;
            }
        }
        out.push(tokens[i].clone());
        i += 1;
    }
    out
}

#[derive(Clone, Debug)]
enum CombEnumKind {
    Opt(Vec<PreTok>),
    Res(Vec<PreTok>, Vec<PreTok>),
}

#[derive(Clone, Debug)]
enum CombStep {
    Map(IterClosure),
    MapErr(IterClosure),
    AndThen(IterClosure),
    Filter(IterClosure),
    UnwrapOrElse(IterClosure),
    MapOr(Vec<PreTok>, IterClosure),
    MapOrElse(IterClosure, IterClosure),
    OrElse(IterClosure),
    OkOr(Vec<PreTok>),
    OkOrElse(IterClosure),
}

struct ParsedCombChain {
    end: usize,
    base: Vec<PreTok>,
    base_kind: CombEnumKind,
    steps: Vec<CombStep>,
}

fn classify_comb_enum_from_ty(ty: &[PreTok]) -> Option<CombEnumKind> {
    if let Some(args) = extract_generic_args(ty, "Option")
        && args.len() == 1
    {
        return Some(CombEnumKind::Opt(args[0].clone()));
    }
    if let Some(args) = extract_generic_args(ty, "Result")
        && args.len() == 2
    {
        return Some(CombEnumKind::Res(args[0].clone(), args[1].clone()));
    }
    None
}

fn is_comb_method_name(m: &str) -> bool {
    matches!(
        m,
        "map"
            | "map_err"
            | "and_then"
            | "filter"
            | "unwrap_or_else"
            | "map_or"
            | "map_or_else"
            | "or_else"
            | "ok_or"
            | "ok_or_else"
    )
}

fn try_parse_comb_chain(
    tokens: &[PreTok],
    start: usize,
    hint_ty: Option<&[PreTok]>,
    vars: &HashMap<String, Vec<PreTok>>,
    fn_sigs: &HashMap<String, FnSigInfo>,
) -> Option<ParsedCombChain> {
    let n = tokens.len();
    if start >= n {
        return None;
    }
    if start > 0 && (tokens[start - 1].is_punct(".") || tokens[start - 1].is_punct("::")) {
        return None;
    }
    let mut p = start;
    match tokens[p].kind {
        PreTokKind::LParen | PreTokKind::LBracket => {
            p = skip_balanced_group(tokens, p);
        }
        PreTokKind::String => {
            p += 1;
        }
        PreTokKind::Ident if !is_rust_keyword_or_prim(&tokens[p].text) || tokens[p].is_ident("self") => {
            p += 1;
            while p + 1 < n && tokens[p].is_punct("::") {
                if tokens[p + 1].is_punct("<") {
                    let (_, np) = parse_opt_turbofish(tokens, p);
                    if np == p {
                        break;
                    }
                    p = np;
                } else if tokens[p + 1].kind == PreTokKind::Ident {
                    p += 2;
                } else {
                    break;
                }
            }
        }
        _ => return None,
    }
    // Advance postfix calls/fields until hitting the first combinator method call!
    let mut first_comb: Option<usize> = None;
    while p < n {
        if tokens[p].kind == PreTokKind::LParen || tokens[p].kind == PreTokKind::LBracket {
            p = skip_balanced_group(tokens, p);
        } else if tokens[p].is_punct(".") && p + 1 < n {
            if tokens[p + 1].kind == PreTokKind::Int {
                p += 2;
                continue;
            }
            if tokens[p + 1].kind != PreTokKind::Ident {
                break;
            }
            let mname = tokens[p + 1].text.as_str();
            let (tf, after_tf) = parse_opt_turbofish(tokens, p + 2);
            if after_tf < n && tokens[after_tf].kind == PreTokKind::LParen {
                if tf.is_none() && is_comb_method_name(mname) {
                    first_comb = Some(p);
                    break;
                }
                p = skip_balanced_group(tokens, after_tf);
            } else {
                p += 2;
            }
        } else {
            break;
        }
    }
    let base_end = first_comb?;
    let base = tokens[start..base_end].to_vec();

    // Parse 1+ combinator steps
    let mut cur = base_end;
    let mut steps = Vec::new();
    let mut has_unambiguous = false;
    let mut forced_res = false;
    let mut forced_opt = false;
    while cur + 2 < n && tokens[cur].is_punct(".") && tokens[cur + 1].kind == PreTokKind::Ident {
        let mname = tokens[cur + 1].text.as_str();
        let (tf, after_tf) = parse_opt_turbofish(tokens, cur + 2);
        if tf.is_some() || after_tf >= n || tokens[after_tf].kind != PreTokKind::LParen {
            break;
        }
        let after_call = skip_balanced_group(tokens, after_tf);
        let arg_slice = &tokens[after_tf + 1..after_call - 1];
        let parts = if arg_slice.is_empty() { Vec::new() } else { split_iter_call_args(arg_slice) };
        let step = match mname {
            "map" if parts.len() == 1 => {
                let cl = parse_iter_closure(&parts[0])?;
                if cl.params.len() != 1 {
                    break;
                }
                CombStep::Map(cl)
            }
            "map_err" if parts.len() == 1 => {
                let cl = parse_iter_closure(&parts[0])?;
                if cl.params.len() != 1 {
                    break;
                }
                has_unambiguous = true;
                if steps.is_empty() {
                    forced_res = true;
                }
                CombStep::MapErr(cl)
            }
            "and_then" if parts.len() == 1 => {
                let cl = parse_iter_closure(&parts[0])?;
                if cl.params.len() != 1 {
                    break;
                }
                has_unambiguous = true;
                CombStep::AndThen(cl)
            }
            "filter" if parts.len() == 1 => {
                let cl = parse_iter_closure(&parts[0])?;
                if cl.params.len() != 1 {
                    break;
                }
                if steps.is_empty() {
                    forced_opt = true;
                }
                CombStep::Filter(cl)
            }
            "unwrap_or_else" if parts.len() == 1 => {
                let cl = parse_iter_closure(&parts[0])?;
                if cl.params.len() > 1 {
                    break;
                }
                has_unambiguous = true;
                if steps.is_empty() {
                    if cl.params.is_empty() {
                        forced_opt = true;
                    } else {
                        forced_res = true;
                    }
                }
                steps.push(CombStep::UnwrapOrElse(cl));
                cur = after_call;
                break;
            }
            "map_or" if parts.len() == 2 => {
                let cl = parse_iter_closure(&parts[1])?;
                if cl.params.len() != 1 {
                    break;
                }
                has_unambiguous = true;
                steps.push(CombStep::MapOr(parts[0].clone(), cl));
                cur = after_call;
                break;
            }
            "map_or_else" if parts.len() == 2 => {
                let cl_def = parse_iter_closure(&parts[0])?;
                let cl_f = parse_iter_closure(&parts[1])?;
                if cl_def.params.len() > 1 || cl_f.params.len() != 1 {
                    break;
                }
                has_unambiguous = true;
                if steps.is_empty() {
                    if cl_def.params.is_empty() {
                        forced_opt = true;
                    } else {
                        forced_res = true;
                    }
                }
                steps.push(CombStep::MapOrElse(cl_def, cl_f));
                cur = after_call;
                break;
            }
            "or_else" if parts.len() == 1 => {
                let cl = parse_iter_closure(&parts[0])?;
                if cl.params.len() > 1 {
                    break;
                }
                has_unambiguous = true;
                if steps.is_empty() {
                    if cl.params.is_empty() {
                        forced_opt = true;
                    } else {
                        forced_res = true;
                    }
                }
                CombStep::OrElse(cl)
            }
            "ok_or" if parts.len() == 1 => {
                has_unambiguous = true;
                if steps.is_empty() {
                    forced_opt = true;
                }
                CombStep::OkOr(parts[0].clone())
            }
            "ok_or_else" if parts.len() == 1 => {
                let cl = parse_iter_closure(&parts[0])?;
                if !cl.params.is_empty() {
                    break;
                }
                has_unambiguous = true;
                if steps.is_empty() {
                    forced_opt = true;
                }
                CombStep::OkOrElse(cl)
            }
            _ => break,
        };
        steps.push(step);
        cur = after_call;
    }

    if steps.is_empty() {
        return None;
    }
    let inferred_base = infer_expr_ty(&base, vars, fn_sigs).and_then(|t| classify_comb_enum_from_ty(&t));
    let hint_base = hint_ty.and_then(classify_comb_enum_from_ty);
    if inferred_base.is_none() && !has_unambiguous && hint_base.is_none() {
        return None;
    }
    let base_kind = if let Some(ib) = inferred_base {
        ib
    } else if forced_res {
        if let Some(CombEnumKind::Res(t, e)) = hint_base {
            CombEnumKind::Res(t, e)
        } else {
            CombEnumKind::Res(vec![PreTok::ident("i64")], vec![PreTok::ident("i64")])
        }
    } else if forced_opt {
        if let Some(CombEnumKind::Opt(t)) = hint_base {
            CombEnumKind::Opt(t)
        } else {
            CombEnumKind::Opt(vec![PreTok::ident("i64")])
        }
    } else if let Some(hb) = hint_base {
        hb
    } else {
        CombEnumKind::Opt(vec![PreTok::ident("i64")])
    };

    Some(ParsedCombChain { end: cur, base, base_kind, steps })
}

fn peel_ref_layers_ty(ty: &[PreTok], mut refs: usize) -> Vec<PreTok> {
    let mut cur = ty.to_vec();
    while refs > 0 && !cur.is_empty() {
        if cur[0].is_punct("&&") {
            if refs >= 2 {
                cur.remove(0);
                if cur.first().is_some_and(|t| t.is_ident("mut")) {
                    cur.remove(0);
                }
                refs -= 2;
            } else {
                cur[0] = PreTok::punct("&");
                refs -= 1;
            }
        } else if cur[0].is_punct("&") {
            if cur.len() == 2 && cur[1].is_ident("str") {
                break;
            }
            cur.remove(0);
            if cur.first().is_some_and(|t| t.is_ident("mut")) {
                cur.remove(0);
            }
            refs -= 1;
        } else {
            break;
        }
    }
    cur
}

fn bind_closure_param_ty(pat: &[PreTok], arg_ty: &[PreTok], vars: &mut HashMap<String, Vec<PreTok>>) {
    let mut p = 0usize;
    let mut refs = 0usize;
    while p < pat.len() {
        if pat[p].is_punct("&&") {
            refs += 2;
            p += 1;
        } else if pat[p].is_punct("&") {
            refs += 1;
            p += 1;
        } else if pat[p].is_ident("mut") {
            p += 1;
        } else {
            break;
        }
    }
    let peeled_ty = peel_ref_layers_ty(arg_ty, refs);
    let rem = &pat[p..];
    if rem.len() == 1 && rem[0].kind == PreTokKind::Ident && !rem[0].is_ident("_") {
        vars.insert(rem[0].text.clone(), peeled_ty);
    } else if rem.len() >= 2
        && rem[0].kind == PreTokKind::LParen
        && skip_balanced_group(rem, 0) == rem.len()
        && peeled_ty.len() >= 2
        && peeled_ty[0].kind == PreTokKind::LParen
        && skip_balanced_group(&peeled_ty, 0) == peeled_ty.len()
    {
        let pat_elems = split_iter_call_args(&rem[1..rem.len() - 1]);
        let ty_elems = split_iter_call_args(&peeled_ty[1..peeled_ty.len() - 1]);
        for (pe, te) in pat_elems.iter().zip(ty_elems.iter()) {
            bind_closure_param_ty(pe, te, vars);
        }
    }
}

fn lower_comb_chain(
    chain: &ParsedCombChain,
    hint_ty: Option<&[PreTok]>,
    vars: &HashMap<String, Vec<PreTok>>,
    fn_sigs: &HashMap<String, FnSigInfo>,
    uid: &mut usize,
) -> (Vec<PreTok>, Option<Vec<PreTok>>) {
    let mut out = Vec::new();
    out.push(PreTok::synth(PreTokKind::LBrace, "{"));

    let mut cur_var = format!("__cb_{}", *uid);
    *uid += 1;
    out.extend(lex_pre_tokens(&format!("let {} = ", cur_var)).unwrap());
    out.extend(chain.base.iter().cloned());
    out.push(PreTok::punct(";"));

    let mut cur_kind = chain.base_kind.clone();
    let total = chain.steps.len();
    let mut final_ty: Option<Vec<PreTok>> = None;

    for (sidx, step) in chain.steps.iter().enumerate() {
        let is_last = sidx + 1 == total;
        let step_hint = if is_last { hint_ty } else { None };
        let next_var = format!("__cb_{}", *uid);
        *uid += 1;
        let assign_prefix = if is_last { String::new() } else { format!("let {} = ", next_var) };
        let assign_suffix = if is_last { "" } else { ";" };

        match step {
            CombStep::Map(cl) => match cur_kind.clone() {
                CombEnumKind::Opt(in_t) => {
                    let mut cl_vars = vars.clone();
                    bind_closure_param_ty(&cl.params[0], &in_t, &mut cl_vars);
                    let u_ty = step_hint
                        .and_then(|h| extract_generic_args(h, "Option").map(|mut a| a.remove(0)))
                        .or_else(|| infer_expr_ty(&cl.body, &cl_vars, fn_sigs))
                        .unwrap_or(in_t);
                    let cv = format!("__cbv_{}", *uid);
                    *uid += 1;
                    out.extend(
                        lex_pre_tokens(&format!("{}match {} {{ Some({}) => Option::<", assign_prefix, cur_var, cv))
                            .unwrap(),
                    );
                    out.extend(u_ty.iter().cloned());
                    out.extend(lex_pre_tokens(">::Some({").unwrap());
                    emit_iter_pat_bind(&cl.params[0], &cv, None, false, &mut out);
                    emit_closure_eval_block(&cl.body, &mut out);
                    out.extend(lex_pre_tokens("}), None => Option::<").unwrap());
                    out.extend(u_ty.iter().cloned());
                    out.extend(lex_pre_tokens(&format!(">::None }}{}", assign_suffix)).unwrap());
                    cur_kind = CombEnumKind::Opt(u_ty.clone());
                    if is_last {
                        let mut ft = vec![PreTok::ident("Option"), PreTok::punct("<")];
                        ft.extend(u_ty);
                        ft.push(PreTok::punct(">"));
                        final_ty = Some(ft);
                    }
                }
                CombEnumKind::Res(in_t, in_e) => {
                    let mut cl_vars = vars.clone();
                    bind_closure_param_ty(&cl.params[0], &in_t, &mut cl_vars);
                    let u_ty = step_hint
                        .and_then(|h| extract_generic_args(h, "Result").map(|mut a| a.remove(0)))
                        .or_else(|| infer_expr_ty(&cl.body, &cl_vars, fn_sigs))
                        .unwrap_or(in_t);
                    let cv = format!("__cbv_{}", *uid);
                    let ce = format!("__cbe_{}", *uid);
                    *uid += 1;
                    out.extend(
                        lex_pre_tokens(&format!("{}match {} {{ Ok({}) => Result::<", assign_prefix, cur_var, cv))
                            .unwrap(),
                    );
                    out.extend(u_ty.iter().cloned());
                    out.push(PreTok::punct(","));
                    out.extend(in_e.iter().cloned());
                    out.extend(lex_pre_tokens(">::Ok({").unwrap());
                    emit_iter_pat_bind(&cl.params[0], &cv, None, false, &mut out);
                    emit_closure_eval_block(&cl.body, &mut out);
                    out.extend(lex_pre_tokens(&format!("}}), Err({}) => Result::<", ce)).unwrap());
                    out.extend(u_ty.iter().cloned());
                    out.push(PreTok::punct(","));
                    out.extend(in_e.iter().cloned());
                    out.extend(lex_pre_tokens(&format!(">::Err({}) }}{}", ce, assign_suffix)).unwrap());
                    cur_kind = CombEnumKind::Res(u_ty.clone(), in_e.clone());
                    if is_last {
                        let mut ft = vec![PreTok::ident("Result"), PreTok::punct("<")];
                        ft.extend(u_ty);
                        ft.push(PreTok::punct(","));
                        ft.extend(in_e);
                        ft.push(PreTok::punct(">"));
                        final_ty = Some(ft);
                    }
                }
            },
            CombStep::MapErr(cl) => {
                let (in_t, in_e) = match cur_kind.clone() {
                    CombEnumKind::Res(t, e) => (t, e),
                    CombEnumKind::Opt(t) => (t, vec![PreTok::ident("i64")]),
                };
                let mut cl_vars = vars.clone();
                bind_closure_param_ty(&cl.params[0], &in_e, &mut cl_vars);
                let f_ty = step_hint
                    .and_then(|h| {
                        extract_generic_args(h, "Result").and_then(|mut a| (a.len() == 2).then(|| a.remove(1)))
                    })
                    .or_else(|| infer_expr_ty(&cl.body, &cl_vars, fn_sigs))
                    .unwrap_or(in_e);
                let cv = format!("__cbv_{}", *uid);
                let ce = format!("__cbe_{}", *uid);
                *uid += 1;
                out.extend(
                    lex_pre_tokens(&format!("{}match {} {{ Ok({}) => Result::<", assign_prefix, cur_var, cv)).unwrap(),
                );
                out.extend(in_t.iter().cloned());
                out.push(PreTok::punct(","));
                out.extend(f_ty.iter().cloned());
                out.extend(lex_pre_tokens(&format!(">::Ok({}), Err({}) => Result::<", cv, ce)).unwrap());
                out.extend(in_t.iter().cloned());
                out.push(PreTok::punct(","));
                out.extend(f_ty.iter().cloned());
                out.extend(lex_pre_tokens(">::Err({").unwrap());
                emit_iter_pat_bind(&cl.params[0], &ce, None, false, &mut out);
                emit_closure_eval_block(&cl.body, &mut out);
                out.extend(lex_pre_tokens(&format!("}}) }}{}", assign_suffix)).unwrap());
                cur_kind = CombEnumKind::Res(in_t.clone(), f_ty.clone());
                if is_last {
                    let mut ft = vec![PreTok::ident("Result"), PreTok::punct("<")];
                    ft.extend(in_t);
                    ft.push(PreTok::punct(","));
                    ft.extend(f_ty);
                    ft.push(PreTok::punct(">"));
                    final_ty = Some(ft);
                }
            }
            CombStep::AndThen(cl) => match cur_kind.clone() {
                CombEnumKind::Opt(in_t) => {
                    let mut cl_vars = vars.clone();
                    bind_closure_param_ty(&cl.params[0], &in_t, &mut cl_vars);
                    let u_ty = step_hint
                        .and_then(|h| extract_generic_args(h, "Option").map(|mut a| a.remove(0)))
                        .or_else(|| {
                            infer_expr_ty(&cl.body, &cl_vars, fn_sigs)
                                .and_then(|t| extract_generic_args(&t, "Option").map(|mut a| a.remove(0)))
                        })
                        .unwrap_or(in_t);
                    let cv = format!("__cbv_{}", *uid);
                    *uid += 1;
                    out.extend(
                        lex_pre_tokens(&format!("{}match {} {{ Some({}) => {{", assign_prefix, cur_var, cv)).unwrap(),
                    );
                    emit_iter_pat_bind(&cl.params[0], &cv, None, false, &mut out);
                    emit_closure_eval_block(&cl.body, &mut out);
                    out.extend(lex_pre_tokens("}, None => Option::<").unwrap());
                    out.extend(u_ty.iter().cloned());
                    out.extend(lex_pre_tokens(&format!(">::None }}{}", assign_suffix)).unwrap());
                    cur_kind = CombEnumKind::Opt(u_ty.clone());
                    if is_last {
                        let mut ft = vec![PreTok::ident("Option"), PreTok::punct("<")];
                        ft.extend(u_ty);
                        ft.push(PreTok::punct(">"));
                        final_ty = Some(ft);
                    }
                }
                CombEnumKind::Res(in_t, in_e) => {
                    let mut cl_vars = vars.clone();
                    bind_closure_param_ty(&cl.params[0], &in_t, &mut cl_vars);
                    let u_ty = step_hint
                        .and_then(|h| extract_generic_args(h, "Result").map(|mut a| a.remove(0)))
                        .or_else(|| {
                            infer_expr_ty(&cl.body, &cl_vars, fn_sigs)
                                .and_then(|t| extract_generic_args(&t, "Result").map(|mut a| a.remove(0)))
                        })
                        .unwrap_or(in_t);
                    let cv = format!("__cbv_{}", *uid);
                    let ce = format!("__cbe_{}", *uid);
                    *uid += 1;
                    out.extend(
                        lex_pre_tokens(&format!("{}match {} {{ Ok({}) => {{", assign_prefix, cur_var, cv)).unwrap(),
                    );
                    emit_iter_pat_bind(&cl.params[0], &cv, None, false, &mut out);
                    emit_closure_eval_block(&cl.body, &mut out);
                    out.extend(lex_pre_tokens(&format!("}}, Err({}) => Result::<", ce)).unwrap());
                    out.extend(u_ty.iter().cloned());
                    out.push(PreTok::punct(","));
                    out.extend(in_e.iter().cloned());
                    out.extend(lex_pre_tokens(&format!(">::Err({}) }}{}", ce, assign_suffix)).unwrap());
                    cur_kind = CombEnumKind::Res(u_ty.clone(), in_e.clone());
                    if is_last {
                        let mut ft = vec![PreTok::ident("Result"), PreTok::punct("<")];
                        ft.extend(u_ty);
                        ft.push(PreTok::punct(","));
                        ft.extend(in_e);
                        ft.push(PreTok::punct(">"));
                        final_ty = Some(ft);
                    }
                }
            },
            CombStep::Filter(cl) => {
                let in_t = match cur_kind.clone() {
                    CombEnumKind::Opt(t) => t,
                    CombEnumKind::Res(t, _) => t,
                };
                let cv = format!("__cbv_{}", *uid);
                let cp = format!("__cbp_{}", *uid);
                *uid += 1;
                out.extend(
                    lex_pre_tokens(&format!(
                        "{}match {} {{ Some({}) => {{ let {} = {{",
                        assign_prefix, cur_var, cv, cp
                    ))
                    .unwrap(),
                );
                emit_iter_pat_bind(&cl.params[0], &cv, None, true, &mut out);
                emit_closure_eval_block(&cl.body, &mut out);
                out.extend(lex_pre_tokens(&format!("}}; if {} {{ Option::<", cp)).unwrap());
                out.extend(in_t.iter().cloned());
                out.extend(lex_pre_tokens(&format!(">::Some({}) }} else {{ Option::<", cv)).unwrap());
                out.extend(in_t.iter().cloned());
                out.extend(lex_pre_tokens(">::None } }, None => Option::<").unwrap());
                out.extend(in_t.iter().cloned());
                out.extend(lex_pre_tokens(&format!(">::None }}{}", assign_suffix)).unwrap());
                cur_kind = CombEnumKind::Opt(in_t.clone());
                if is_last {
                    let mut ft = vec![PreTok::ident("Option"), PreTok::punct("<")];
                    ft.extend(in_t);
                    ft.push(PreTok::punct(">"));
                    final_ty = Some(ft);
                }
            }
            CombStep::UnwrapOrElse(cl) => {
                let cv = format!("__cbv_{}", *uid);
                let ce = format!("__cbe_{}", *uid);
                *uid += 1;
                if cl.params.is_empty() {
                    out.extend(
                        lex_pre_tokens(&format!(
                            "{}match {} {{ Some({}) => {}, None => {{",
                            assign_prefix, cur_var, cv, cv
                        ))
                        .unwrap(),
                    );
                    emit_closure_eval_block(&cl.body, &mut out);
                    out.extend(lex_pre_tokens(&format!("}} }}{}", assign_suffix)).unwrap());
                } else {
                    out.extend(
                        lex_pre_tokens(&format!(
                            "{}match {} {{ Ok({}) => {}, Err({}) => {{",
                            assign_prefix, cur_var, cv, cv, ce
                        ))
                        .unwrap(),
                    );
                    emit_iter_pat_bind(&cl.params[0], &ce, None, false, &mut out);
                    emit_closure_eval_block(&cl.body, &mut out);
                    out.extend(lex_pre_tokens(&format!("}} }}{}", assign_suffix)).unwrap());
                }
                final_ty = match &cur_kind {
                    CombEnumKind::Opt(t) | CombEnumKind::Res(t, _) => Some(t.clone()),
                };
            }
            CombStep::MapOr(def_expr, cl) => {
                let cv = format!("__cbv_{}", *uid);
                *uid += 1;
                match &cur_kind {
                    CombEnumKind::Opt(_) => {
                        out.extend(
                            lex_pre_tokens(&format!("{}match {} {{ Some({}) => {{", assign_prefix, cur_var, cv))
                                .unwrap(),
                        );
                        emit_iter_pat_bind(&cl.params[0], &cv, None, false, &mut out);
                        emit_closure_eval_block(&cl.body, &mut out);
                        out.extend(lex_pre_tokens("}, None => (").unwrap());
                        out.extend(def_expr.iter().cloned());
                        out.extend(lex_pre_tokens(&format!(") }}{}", assign_suffix)).unwrap());
                    }
                    CombEnumKind::Res(_, _) => {
                        out.extend(
                            lex_pre_tokens(&format!("{}match {} {{ Ok({}) => {{", assign_prefix, cur_var, cv)).unwrap(),
                        );
                        emit_iter_pat_bind(&cl.params[0], &cv, None, false, &mut out);
                        emit_closure_eval_block(&cl.body, &mut out);
                        out.extend(lex_pre_tokens("}, Err(_) => (").unwrap());
                        out.extend(def_expr.iter().cloned());
                        out.extend(lex_pre_tokens(&format!(") }}{}", assign_suffix)).unwrap());
                    }
                }
                final_ty = infer_expr_ty(def_expr, vars, fn_sigs);
            }
            CombStep::MapOrElse(cl_def, cl_f) => {
                let cv = format!("__cbv_{}", *uid);
                let ce = format!("__cbe_{}", *uid);
                *uid += 1;
                if cl_def.params.is_empty() {
                    out.extend(
                        lex_pre_tokens(&format!("{}match {} {{ Some({}) => {{", assign_prefix, cur_var, cv)).unwrap(),
                    );
                    emit_iter_pat_bind(&cl_f.params[0], &cv, None, false, &mut out);
                    emit_closure_eval_block(&cl_f.body, &mut out);
                    out.extend(lex_pre_tokens("}, None => {").unwrap());
                    emit_closure_eval_block(&cl_def.body, &mut out);
                    out.extend(lex_pre_tokens(&format!("}} }}{}", assign_suffix)).unwrap());
                } else {
                    out.extend(
                        lex_pre_tokens(&format!("{}match {} {{ Ok({}) => {{", assign_prefix, cur_var, cv)).unwrap(),
                    );
                    emit_iter_pat_bind(&cl_f.params[0], &cv, None, false, &mut out);
                    emit_closure_eval_block(&cl_f.body, &mut out);
                    out.extend(lex_pre_tokens(&format!("}}, Err({}) => {{", ce)).unwrap());
                    emit_iter_pat_bind(&cl_def.params[0], &ce, None, false, &mut out);
                    emit_closure_eval_block(&cl_def.body, &mut out);
                    out.extend(lex_pre_tokens(&format!("}} }}{}", assign_suffix)).unwrap());
                }
                final_ty = step_hint.map(|h| h.to_vec()).or_else(|| infer_expr_ty(&cl_def.body, vars, fn_sigs));
            }
            CombStep::OrElse(cl) => {
                let ce = format!("__cbe_{}", *uid);
                *uid += 1;
                if cl.params.is_empty() {
                    out.extend(
                        lex_pre_tokens(&format!("{}if {}.is_some() {{ {} }} else {{", assign_prefix, cur_var, cur_var))
                            .unwrap(),
                    );
                    emit_closure_eval_block(&cl.body, &mut out);
                    out.extend(lex_pre_tokens(&format!("}}{}", assign_suffix)).unwrap());
                } else {
                    out.extend(
                        lex_pre_tokens(&format!(
                            "{}if {}.is_ok() {{ {} }} else {{ let {} = {}.unwrap_err();",
                            assign_prefix, cur_var, cur_var, ce, cur_var
                        ))
                        .unwrap(),
                    );
                    emit_iter_pat_bind(&cl.params[0], &ce, None, false, &mut out);
                    emit_closure_eval_block(&cl.body, &mut out);
                    out.extend(lex_pre_tokens(&format!("}}{}", assign_suffix)).unwrap());
                }
                if is_last {
                    final_ty = match &cur_kind {
                        CombEnumKind::Opt(t) => {
                            let mut ft = vec![PreTok::ident("Option"), PreTok::punct("<")];
                            ft.extend(t.iter().cloned());
                            ft.push(PreTok::punct(">"));
                            Some(ft)
                        }
                        CombEnumKind::Res(t, e) => {
                            let mut ft = vec![PreTok::ident("Result"), PreTok::punct("<")];
                            ft.extend(t.iter().cloned());
                            ft.push(PreTok::punct(","));
                            ft.extend(e.iter().cloned());
                            ft.push(PreTok::punct(">"));
                            Some(ft)
                        }
                    };
                }
            }
            CombStep::OkOr(err_expr) => {
                let in_t = match cur_kind.clone() {
                    CombEnumKind::Opt(t) | CombEnumKind::Res(t, _) => t,
                };
                let e_ty = step_hint
                    .and_then(|h| {
                        extract_generic_args(h, "Result").and_then(|mut a| (a.len() == 2).then(|| a.remove(1)))
                    })
                    .or_else(|| infer_expr_ty(err_expr, vars, fn_sigs))
                    .unwrap_or_else(|| vec![PreTok::ident("i64")]);
                let cv = format!("__cbv_{}", *uid);
                *uid += 1;
                out.extend(
                    lex_pre_tokens(&format!("{}match {} {{ Some({}) => Result::<", assign_prefix, cur_var, cv))
                        .unwrap(),
                );
                out.extend(in_t.iter().cloned());
                out.push(PreTok::punct(","));
                out.extend(e_ty.iter().cloned());
                out.extend(lex_pre_tokens(&format!(">::Ok({}), None => Result::<", cv)).unwrap());
                out.extend(in_t.iter().cloned());
                out.push(PreTok::punct(","));
                out.extend(e_ty.iter().cloned());
                out.extend(lex_pre_tokens(">::Err(").unwrap());
                out.extend(err_expr.iter().cloned());
                out.extend(lex_pre_tokens(&format!(") }}{}", assign_suffix)).unwrap());
                cur_kind = CombEnumKind::Res(in_t.clone(), e_ty.clone());
                if is_last {
                    let mut ft = vec![PreTok::ident("Result"), PreTok::punct("<")];
                    ft.extend(in_t);
                    ft.push(PreTok::punct(","));
                    ft.extend(e_ty);
                    ft.push(PreTok::punct(">"));
                    final_ty = Some(ft);
                }
            }
            CombStep::OkOrElse(cl) => {
                let in_t = match cur_kind.clone() {
                    CombEnumKind::Opt(t) | CombEnumKind::Res(t, _) => t,
                };
                let e_ty = step_hint
                    .and_then(|h| {
                        extract_generic_args(h, "Result").and_then(|mut a| (a.len() == 2).then(|| a.remove(1)))
                    })
                    .or_else(|| infer_expr_ty(&cl.body, vars, fn_sigs))
                    .unwrap_or_else(|| vec![PreTok::ident("i64")]);
                let cv = format!("__cbv_{}", *uid);
                *uid += 1;
                out.extend(
                    lex_pre_tokens(&format!("{}match {} {{ Some({}) => Result::<", assign_prefix, cur_var, cv))
                        .unwrap(),
                );
                out.extend(in_t.iter().cloned());
                out.push(PreTok::punct(","));
                out.extend(e_ty.iter().cloned());
                out.extend(lex_pre_tokens(&format!(">::Ok({}), None => Result::<", cv)).unwrap());
                out.extend(in_t.iter().cloned());
                out.push(PreTok::punct(","));
                out.extend(e_ty.iter().cloned());
                out.extend(lex_pre_tokens(">::Err({").unwrap());
                emit_closure_eval_block(&cl.body, &mut out);
                out.extend(lex_pre_tokens(&format!("}}) }}{}", assign_suffix)).unwrap());
                cur_kind = CombEnumKind::Res(in_t.clone(), e_ty.clone());
                if is_last {
                    let mut ft = vec![PreTok::ident("Result"), PreTok::punct("<")];
                    ft.extend(in_t);
                    ft.push(PreTok::punct(","));
                    ft.extend(e_ty);
                    ft.push(PreTok::punct(">"));
                    final_ty = Some(ft);
                }
            }
        }
        cur_var = next_var;
    }

    out.push(PreTok::synth(PreTokKind::RBrace, "}"));
    // Recursively desugar any nested combinators inside closure bodies
    let mut inner_vars = vars.clone();
    let rec = desugar_comb_block(&out[1..out.len() - 1], &mut inner_vars, fn_sigs, uid);
    let mut final_out = Vec::with_capacity(rec.len() + 2);
    final_out.push(PreTok::synth(PreTokKind::LBrace, "{"));
    final_out.extend(rec);
    final_out.push(PreTok::synth(PreTokKind::RBrace, "}"));
    (final_out, final_ty)
}

fn desugar_comb_expr(
    expr: &[PreTok],
    hoisted: &mut Vec<PreTok>,
    vars: &HashMap<String, Vec<PreTok>>,
    fn_sigs: &HashMap<String, FnSigInfo>,
    uid: &mut usize,
) -> Vec<PreTok> {
    let mut out = Vec::with_capacity(expr.len());
    let n = expr.len();
    let mut i = 0usize;
    while i < n {
        if expr[i].kind == PreTokKind::LBrace {
            let end = skip_balanced_group(expr, i);
            out.push(expr[i].clone());
            let mut iv = vars.clone();
            out.extend(desugar_comb_block(&expr[i + 1..end - 1], &mut iv, fn_sigs, uid));
            out.push(expr[end - 1].clone());
            i = end;
            continue;
        }
        if let Some(chain) = try_parse_comb_chain(expr, i, None, vars, fn_sigs) {
            let tmp = format!("__cb_t_{}", *uid);
            *uid += 1;
            let (lowered, _) = lower_comb_chain(&chain, None, vars, fn_sigs, uid);
            hoisted.push(PreTok::ident("let"));
            hoisted.push(PreTok::ident(&tmp));
            hoisted.push(PreTok::punct("="));
            hoisted.extend(lowered);
            hoisted.push(PreTok::punct(";"));
            out.push(PreTok::ident(&tmp));
            i = chain.end;
            continue;
        }
        out.push(expr[i].clone());
        i += 1;
    }
    out
}

fn desugar_comb_block(
    body: &[PreTok],
    vars: &mut HashMap<String, Vec<PreTok>>,
    fn_sigs: &HashMap<String, FnSigInfo>,
    uid: &mut usize,
) -> Vec<PreTok> {
    let mut out = Vec::with_capacity(body.len());
    let n = body.len();
    let mut i = 0usize;
    while i < n {
        let lbl_start = i;
        if i + 2 < n && body[i].kind == PreTokKind::Lifetime && body[i + 1].is_punct(":") {
            i += 2;
        }
        let label_toks = &body[lbl_start..i];
        if i >= n {
            out.extend_from_slice(label_toks);
            break;
        }
        if body[i].is_ident("for") || body[i].is_ident("while") || body[i].is_ident("loop") {
            let mut lb = i + 1;
            let mut d = 0usize;
            while lb < n {
                if body[lb].kind == PreTokKind::LBrace && d == 0 {
                    break;
                }
                if Delim::from_open(body[lb].kind).is_some() {
                    d += 1;
                } else if matches!(body[lb].kind, PreTokKind::RParen | PreTokKind::RBracket | PreTokKind::RBrace) {
                    d = d.saturating_sub(1);
                }
                lb += 1;
            }
            if lb < n && body[lb].kind == PreTokKind::LBrace {
                let rb_end = skip_balanced_group(body, lb);
                out.extend_from_slice(label_toks);
                out.extend_from_slice(&body[i..=lb]);
                let mut iv = vars.clone();
                out.extend(desugar_comb_block(&body[lb + 1..rb_end - 1], &mut iv, fn_sigs, uid));
                out.push(body[rb_end - 1].clone());
                i = rb_end;
                continue;
            }
        }
        if !label_toks.is_empty() {
            out.extend_from_slice(label_toks);
        }
        if body[i].kind == PreTokKind::LBrace {
            let end = skip_balanced_group(body, i);
            out.push(body[i].clone());
            let mut iv = vars.clone();
            out.extend(desugar_comb_block(&body[i + 1..end - 1], &mut iv, fn_sigs, uid));
            out.push(body[end - 1].clone());
            i = end;
            continue;
        }
        if body[i].is_ident("if") {
            let mut lb = i + 1;
            let mut d = 0usize;
            while lb < n {
                if body[lb].kind == PreTokKind::LBrace && d == 0 {
                    break;
                }
                if Delim::from_open(body[lb].kind).is_some() {
                    d += 1;
                } else if matches!(body[lb].kind, PreTokKind::RParen | PreTokKind::RBracket | PreTokKind::RBrace) {
                    d = d.saturating_sub(1);
                }
                lb += 1;
            }
            if lb < n && body[lb].kind == PreTokKind::LBrace {
                let rb_end = skip_balanced_group(body, lb);
                let mut hoisted = Vec::new();
                let cond = desugar_comb_expr(&body[i + 1..lb], &mut hoisted, vars, fn_sigs, uid);
                out.extend(hoisted);
                out.push(body[i].clone());
                out.extend(cond);
                out.push(body[lb].clone());
                let mut iv = vars.clone();
                out.extend(desugar_comb_block(&body[lb + 1..rb_end - 1], &mut iv, fn_sigs, uid));
                out.push(body[rb_end - 1].clone());
                i = rb_end;
                while i < n && body[i].is_ident("else") {
                    if i + 1 < n && body[i + 1].kind == PreTokKind::LBrace {
                        let eb_end = skip_balanced_group(body, i + 1);
                        out.push(body[i].clone());
                        out.push(body[i + 1].clone());
                        let mut ev = vars.clone();
                        out.extend(desugar_comb_block(&body[i + 2..eb_end - 1], &mut ev, fn_sigs, uid));
                        out.push(body[eb_end - 1].clone());
                        i = eb_end;
                        break;
                    } else if i + 1 < n && body[i + 1].is_ident("if") {
                        let mut end_chain = i + 1;
                        while end_chain < n {
                            if body[end_chain].is_ident("if") {
                                let mut clb = end_chain + 1;
                                let mut cd = 0usize;
                                while clb < n {
                                    if body[clb].kind == PreTokKind::LBrace && cd == 0 {
                                        break;
                                    }
                                    if Delim::from_open(body[clb].kind).is_some() {
                                        cd += 1;
                                    } else if matches!(
                                        body[clb].kind,
                                        PreTokKind::RParen | PreTokKind::RBracket | PreTokKind::RBrace
                                    ) {
                                        cd = cd.saturating_sub(1);
                                    }
                                    clb += 1;
                                }
                                if clb < n && body[clb].kind == PreTokKind::LBrace {
                                    end_chain = skip_balanced_group(body, clb);
                                    if end_chain < n && body[end_chain].is_ident("else") {
                                        if end_chain + 1 < n && body[end_chain + 1].kind == PreTokKind::LBrace {
                                            end_chain = skip_balanced_group(body, end_chain + 1);
                                            break;
                                        } else if end_chain + 1 < n && body[end_chain + 1].is_ident("if") {
                                            end_chain += 1;
                                            continue;
                                        }
                                    }
                                }
                            }
                            break;
                        }
                        out.push(body[i].clone());
                        out.push(PreTok::synth(PreTokKind::LBrace, "{"));
                        let mut ev = vars.clone();
                        out.extend(desugar_comb_block(&body[i + 1..end_chain], &mut ev, fn_sigs, uid));
                        out.push(PreTok::synth(PreTokKind::RBrace, "}"));
                        i = end_chain;
                        break;
                    } else {
                        break;
                    }
                }
                continue;
            }
        }
        if body[i].is_ident("match") {
            let mut lb = i + 1;
            let mut d = 0usize;
            while lb < n {
                if body[lb].kind == PreTokKind::LBrace && d == 0 {
                    break;
                }
                if Delim::from_open(body[lb].kind).is_some() {
                    d += 1;
                } else if matches!(body[lb].kind, PreTokKind::RParen | PreTokKind::RBracket | PreTokKind::RBrace) {
                    d = d.saturating_sub(1);
                }
                lb += 1;
            }
            if lb < n && body[lb].kind == PreTokKind::LBrace {
                let rb_end = skip_balanced_group(body, lb);
                let mut hoisted = Vec::new();
                let scrut = desugar_comb_expr(&body[i + 1..lb], &mut hoisted, vars, fn_sigs, uid);
                out.extend(hoisted);
                out.push(body[i].clone());
                out.extend(scrut);
                out.push(body[lb].clone());
                let mut m = lb + 1;
                while m < rb_end - 1 {
                    if body[m].kind == PreTokKind::LBrace {
                        let aend = skip_balanced_group(body, m);
                        out.push(body[m].clone());
                        let mut av = vars.clone();
                        out.extend(desugar_comb_block(&body[m + 1..aend - 1], &mut av, fn_sigs, uid));
                        out.push(body[aend - 1].clone());
                        m = aend;
                    } else {
                        out.push(body[m].clone());
                        m += 1;
                    }
                }
                out.push(body[rb_end - 1].clone());
                i = rb_end;
                continue;
            }
        }
        if body[i].is_ident("struct")
            || body[i].is_ident("enum")
            || body[i].is_ident("const")
            || body[i].is_ident("static")
            || body[i].is_ident("type")
        {
            let end = scan_item_end(body, i);
            out.extend_from_slice(&body[i..end]);
            i = end;
            continue;
        }

        // Regular statement up to depth-0 `;` or end of block
        let mut st_end = i;
        let mut d = 0usize;
        while st_end < n {
            if Delim::from_open(body[st_end].kind).is_some() {
                d += 1;
            } else if matches!(body[st_end].kind, PreTokKind::RParen | PreTokKind::RBracket | PreTokKind::RBrace) {
                d = d.saturating_sub(1);
            } else if d == 0 && body[st_end].is_punct(";") {
                break;
            }
            st_end += 1;
        }
        let has_semi = st_end < n && body[st_end].is_punct(";");
        let stmt = &body[i..st_end];

        if stmt.len() >= 4 && stmt[0].is_ident("let") {
            let mut eq_pos = None;
            let mut colon_pos = None;
            let mut sd = 0usize;
            for (idx, t) in stmt.iter().enumerate().skip(1) {
                if Delim::from_open(t.kind).is_some() {
                    sd += 1;
                } else if matches!(t.kind, PreTokKind::RParen | PreTokKind::RBracket | PreTokKind::RBrace) {
                    sd = sd.saturating_sub(1);
                } else if sd == 0 {
                    if t.is_punct(":") && colon_pos.is_none() {
                        colon_pos = Some(idx);
                    } else if t.is_punct("=") {
                        eq_pos = Some(idx);
                        break;
                    }
                }
            }
            if let Some(ep) = eq_pos {
                let rhs = &stmt[ep + 1..];
                let hint_ty = colon_pos.and_then(|cp| (cp + 1 < ep).then_some(&stmt[cp + 1..ep]));
                let pat_end = colon_pos.unwrap_or(ep);
                let pat = &stmt[1..pat_end];
                let vname = if pat.len() == 1 && pat[0].kind == PreTokKind::Ident {
                    Some(pat[0].text.clone())
                } else if pat.len() == 2 && pat[0].is_ident("mut") && pat[1].kind == PreTokKind::Ident {
                    Some(pat[1].text.clone())
                } else {
                    None
                };

                if let Some(chain) = try_parse_comb_chain(rhs, 0, hint_ty, vars, fn_sigs)
                    && chain.end == rhs.len()
                {
                    let (lowered, out_ty) = lower_comb_chain(&chain, hint_ty, vars, fn_sigs, uid);
                    if let Some(vn) = vname {
                        if let Some(ht) = hint_ty {
                            vars.insert(vn, ht.to_vec());
                        } else if let Some(ot) = out_ty {
                            vars.insert(vn, ot);
                        }
                    }
                    out.extend_from_slice(&stmt[..=ep]);
                    out.extend(lowered);
                    if has_semi {
                        out.push(body[st_end].clone());
                    }
                    i = if has_semi { st_end + 1 } else { st_end };
                    continue;
                }
                let mut hoisted = Vec::new();
                let new_rhs = desugar_comb_expr(rhs, &mut hoisted, vars, fn_sigs, uid);
                if let Some(vn) = vname {
                    if let Some(ht) = hint_ty {
                        vars.insert(vn, ht.to_vec());
                    } else if let Some(inf) = infer_expr_ty(rhs, vars, fn_sigs) {
                        vars.insert(vn, inf);
                    }
                }
                if !hoisted.is_empty() {
                    out.extend_from_slice(&stmt[..=ep]);
                    out.push(PreTok::synth(PreTokKind::LBrace, "{"));
                    out.extend(hoisted);
                    out.extend(new_rhs);
                    out.push(PreTok::synth(PreTokKind::RBrace, "}"));
                } else {
                    out.extend_from_slice(&stmt[..=ep]);
                    out.extend(new_rhs);
                }
                if has_semi {
                    out.push(body[st_end].clone());
                }
                i = if has_semi { st_end + 1 } else { st_end };
                continue;
            }
        }

        if let Some(chain) = try_parse_comb_chain(stmt, 0, None, vars, fn_sigs)
            && chain.end == stmt.len()
        {
            let (lowered, _) = lower_comb_chain(&chain, None, vars, fn_sigs, uid);
            out.extend(lowered);
            if has_semi {
                out.push(body[st_end].clone());
            }
            i = if has_semi { st_end + 1 } else { st_end };
            continue;
        }

        let mut hoisted = Vec::new();
        let new_stmt = desugar_comb_expr(stmt, &mut hoisted, vars, fn_sigs, uid);
        out.extend(hoisted);
        out.extend(new_stmt);
        if has_semi {
            out.push(body[st_end].clone());
        }
        i = if has_semi { st_end + 1 } else { st_end };
    }
    out
}

fn desugar_option_result_combinators(tokens: &[PreTok], fn_sigs: &HashMap<String, FnSigInfo>) -> Vec<PreTok> {
    let has_any = tokens.iter().any(|t| t.kind == PreTokKind::Ident && is_comb_method_name(&t.text));
    if !has_any {
        return tokens.to_vec();
    }
    let mut out = Vec::with_capacity(tokens.len());
    let mut uid = 0usize;
    let n = tokens.len();
    let mut i = 0usize;
    while i < n {
        if tokens[i].is_ident("fn") {
            let mut p = i + 1;
            let mut d = 0usize;
            let mut param_bounds: Option<(usize, usize)> = None;
            while p < n {
                if d == 0 && tokens[p].kind == PreTokKind::LParen && param_bounds.is_none() {
                    let rp_end = skip_balanced_group(tokens, p);
                    param_bounds = Some((p + 1, rp_end - 1));
                    p = rp_end;
                    continue;
                }
                if d == 0 && (tokens[p].kind == PreTokKind::LBrace || tokens[p].is_punct(";")) {
                    break;
                }
                if Delim::from_open(tokens[p].kind).is_some() {
                    d += 1;
                } else if matches!(tokens[p].kind, PreTokKind::RParen | PreTokKind::RBracket | PreTokKind::RBrace) {
                    d = d.saturating_sub(1);
                }
                p += 1;
            }
            if p < n && tokens[p].kind == PreTokKind::LBrace {
                let end = skip_balanced_group(tokens, p);
                let mut vars = HashMap::new();
                if let Some((ps, pe)) = param_bounds {
                    for (pn, pt) in parse_fn_param_bindings(&tokens[ps..pe]) {
                        vars.insert(pn, pt);
                    }
                }
                out.extend_from_slice(&tokens[i..=p]);
                out.extend(desugar_comb_block(&tokens[p + 1..end - 1], &mut vars, fn_sigs, &mut uid));
                out.push(tokens[end - 1].clone());
                i = end;
                continue;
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
fn desugar_destructured_let_ctrl(tokens: &[PreTok], uid: &mut usize) -> Vec<PreTok> {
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
            // Find statement end (depth-0 `;`)
            let mut st_end = i;
            let mut d = 0usize;
            while st_end < n {
                if Delim::from_open(tokens[st_end].kind).is_some() {
                    d += 1;
                } else if matches!(tokens[st_end].kind, PreTokKind::RParen | PreTokKind::RBracket | PreTokKind::RBrace)
                {
                    d = d.saturating_sub(1);
                } else if d == 0 && tokens[st_end].is_punct(";") {
                    break;
                }
                st_end += 1;
            }
            if st_end < n && tokens[st_end].is_punct(";") {
                let stmt = &tokens[i..st_end];
                let mut colon_pos = None;
                let mut eq_pos = None;
                let mut sd = 0usize;
                for (idx, t) in stmt.iter().enumerate().skip(1) {
                    if Delim::from_open(t.kind).is_some() {
                        sd += 1;
                    } else if matches!(t.kind, PreTokKind::RParen | PreTokKind::RBracket | PreTokKind::RBrace) {
                        sd = sd.saturating_sub(1);
                    } else if sd == 0 {
                        if t.is_punct(":") && colon_pos.is_none() {
                            colon_pos = Some(idx);
                        } else if t.is_punct("=") {
                            eq_pos = Some(idx);
                            break;
                        }
                    }
                }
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

fn desugar_combinators_and_infer_generics(tokens: &[PreTok]) -> Vec<PreTok> {
    let fn_sigs = collect_top_level_fn_sigs(tokens);
    let tokens = infer_generic_fn_calls(tokens, &fn_sigs);
    let tokens = desugar_option_result_combinators(&tokens, &fn_sigs);
    // Second quick pass catches generic calls placed inside desugared combinator closure bodies!
    let tokens = infer_generic_fn_calls(&tokens, &fn_sigs);
    let mut dt_uid = 0usize;
    desugar_destructured_let_ctrl(&tokens, &mut dt_uid)
}

pub fn preprocess_source_with_meta(src: &str) -> Result<(String, Vec<u32>), String> {
    let raw_tokens = lex_pre_tokens(src)?;
    let mut copy_type_hashes = collect_derived_copy_type_hashes(&raw_tokens);
    let raw_tokens = synthesize_derived_defaults(&raw_tokens);
    let tokens = strip_attributes(&raw_tokens);
    let tokens = expand_macro_tokens(tokens)?;
    let expanded_copy = collect_derived_copy_type_hashes(&tokens);
    for h in expanded_copy {
        if !copy_type_hashes.contains(&h) {
            copy_type_hashes.push(h);
        }
    }
    let tokens = synthesize_derived_defaults(&tokens);
    let tokens = strip_attributes(&tokens);
    let tokens = flatten_module_tokens(&tokens)?;
    let tokens = desugar_iterator_chains(&tokens);
    let tokens = desugar_combinators_and_infer_generics(&tokens);
    let (tokens, _did_rewrite, prelude) = inject_prelude_tokens(&tokens);
    let tokens = infer_let_turbofish(&tokens);
    let (tokens, alias_decls) = hoist_complex_generic_args(&tokens);
    let body = render_tokens(&tokens);
    let mut combined = String::new();
    if !prelude.is_empty() {
        combined.push_str(prelude.trim());
        combined.push('\n');
    }
    if !alias_decls.is_empty() {
        combined.push_str(alias_decls.trim());
        combined.push('\n');
    }
    combined.push_str(&body);
    Ok((combined, copy_type_hashes))
}

/// Load a multi-file Rust crate from disk (`entry`) and run the full Track 3A preprocessing pipeline,
/// returning both the final flattened source string and the original `LoadedCrate` file spans.
pub fn preprocess_crate(entry: &Path) -> Result<PreprocessedCrate, String> {
    let loaded = load_crate_from_file(entry)?;
    let (source, copy_type_hashes) = preprocess_source_with_meta(&loaded.source)?;
    Ok(PreprocessedCrate { source, loaded, copy_type_hashes })
}

// =============================================================================
// 8. COMPREHENSIVE OFFLINE UNIT TESTS (`cargo test --offline --lib modules`)
// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bytecode::{
        TOK_GT, TOK_KW_ENUM, TOK_KW_IMPL, TOK_KW_STRUCT, TOK_LBRACE, TOK_LT, TOK_RBRACE, TOK_UNKNOWN,
    };
    use crate::generics::{lex_rust_reference, mangle_name};
    use crate::lexer_fast::cpu_reference_lex;

    fn test_crate_dir(name: &str) -> PathBuf {
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("target")
            .join("agent_modules")
            .join("test_crates")
            .join(name);
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create test crate dir");
        dir
    }

    fn write_src(path: &Path, content: &str) {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).expect("create parent dir");
        }
        fs::write(path, content).expect("write test source file");
    }

    fn assert_lexes_cleanly(code: &str) {
        let toks = cpu_reference_lex(code.as_bytes());
        for (idx, t) in toks.iter().enumerate() {
            assert_ne!(t.0, TOK_UNKNOWN, "TOK_UNKNOWN at token {} (off={}) in rendered output:\n{}", idx, t.1, code);
        }
    }

    #[test]
    fn test_multifile_crate_loader_nested_and_spans() {
        let dir = test_crate_dir("nested_crate");
        let main_rs = dir.join("main.rs");
        let math_rs = dir.join("math.rs");
        let a_b_rs = dir.join("a").join("b.rs");
        let c_mod_rs = dir.join("c").join("mod.rs");
        let c_leaf_rs = dir.join("c").join("leaf.rs");

        write_src(&math_rs, "pub fn add(x: i64, y: i64) -> i64 {\n    x + y\n}\n");
        write_src(&a_b_rs, "pub const MAGIC: i64 = 77;\npub fn get() -> i64 { MAGIC }\n");
        write_src(&c_leaf_rs, "pub fn leaf_val() -> i64 { 9 }\n");
        write_src(&c_mod_rs, "pub mod leaf;\npub fn from_c() -> i64 { leaf::leaf_val() + 1 }\n");
        write_src(
            &main_rs,
            "mod math;\nmod a {\n    pub mod b;\n}\npub mod c;\n\nfn main() -> i64 {\n    math::add(a::b::get(), c::from_c())\n}\n",
        );

        let loaded = load_crate_from_file(&main_rs).expect("load_crate_from_file");
        assert_eq!(loaded.files_loaded.len(), 5);
        assert!(loaded.source.contains("x + y"));
        assert!(loaded.source.contains("MAGIC: i64 = 77"));
        assert!(loaded.source.contains("leaf_val"));

        // Verify FileSpan mapping back to exact file:line:col!
        let add_off = loaded.source.find("x + y").expect("find math body");
        let add_loc = loaded.resolve_offset(add_off).expect("resolve math.rs loc");
        assert_eq!(add_loc.file_path, math_rs);
        assert_eq!(add_loc.line, 2);

        let magic_off = loaded.source.find("77").expect("find a/b.rs MAGIC");
        let magic_loc = loaded.resolve_offset(magic_off).expect("resolve a/b.rs loc");
        assert_eq!(magic_loc.file_path, a_b_rs);
        assert_eq!(magic_loc.line, 1);

        let main_call_off = loaded.source.find("math::add(").expect("find main.rs call");
        let main_loc = loaded.resolve_offset(main_call_off).expect("resolve main.rs loc");
        assert_eq!(main_loc.file_path, main_rs);
        assert_eq!(main_loc.line, 8);

        // Now run full preprocess_crate on the multi-file crate!
        let pre = preprocess_crate(&main_rs).expect("preprocess_crate");
        assert_lexes_cleanly(&pre.source);
        assert!(pre.source.contains("pub fn math__add("), "got:\n{}", pre.source);
        assert!(pre.source.contains("pub const a__b__MAGIC"), "got:\n{}", pre.source);
        assert!(pre.source.contains("pub fn a__b__get()"), "got:\n{}", pre.source);
        assert!(pre.source.contains("pub fn c__leaf__leaf_val()"), "got:\n{}", pre.source);
        assert!(pre.source.contains("c__leaf__leaf_val()"), "got:\n{}", pre.source);
        assert!(pre.source.contains("math__add(a__b__get(), c__from_c())"), "got:\n{}", pre.source);
        assert!(!pre.source.contains("mod math"), "mod wrapper should be stripped:\n{}", pre.source);
    }

    #[test]
    fn test_crate_loader_rust2018_sibling_subdir_and_errors() {
        let dir = test_crate_dir("rust2018_sub");
        let main_rs = dir.join("main.rs");
        let foo_rs = dir.join("foo.rs");
        let foo_bar_rs = dir.join("foo").join("bar.rs");

        write_src(&foo_bar_rs, "pub fn deep() -> i64 { 123 }\n");
        write_src(&foo_rs, "pub mod bar;\npub fn call_deep() -> i64 { bar::deep() }\n");
        write_src(&main_rs, "mod foo;\nfn main() -> i64 { foo::call_deep() }\n");

        let pre = preprocess_crate(&main_rs).expect("preprocess rust2018 sub");
        assert!(pre.source.contains("pub fn foo__bar__deep()"), "got:\n{}", pre.source);
        assert!(pre.source.contains("foo__bar__deep()"), "got:\n{}", pre.source);
        assert!(pre.source.contains("foo__call_deep()"), "got:\n{}", pre.source);

        // Missing module error check
        let missing_rs = dir.join("bad.rs");
        write_src(&missing_rs, "mod does_not_exist;\n");
        let err = load_crate_from_file(&missing_rs).expect_err("expected missing mod error");
        assert!(err.contains("does_not_exist"), "unexpected err: {}", err);
    }

    #[test]
    fn test_use_imports_all_forms_and_module_flattening() {
        let src = r#"
            fn root_bias() -> i64 { 5 }

            pub mod math {
                pub const SCALE: i64 = 10;
                pub struct Point {
                    pub(crate) x: i64,
                    pub y: i64,
                }
                impl Point {
                    pub fn new(x: i64, y: i64) -> Self {
                        Self { x, y }
                    }
                    pub fn sum(&self) -> i64 {
                        self.x + self.y + helper(SCALE)
                    }
                }
                fn helper(x: i64) -> i64 {
                    // Parameter `x` shadows nothing, and local `helper` test below ensures shadowing works!
                    let helper = x + 1;
                    helper
                }
                pub enum Op {
                    Add(i64),
                    Zero,
                }
                pub fn add(a: i64, b: i64) -> i64 { a + b }
                pub fn sub(a: i64, b: i64) -> i64 { a - b }

                pub mod inner {
                    use super::add;
                    use super::super::root_bias;
                    pub fn calc(v: i64) -> i64 {
                        add(v, root_bias()) + super::SCALE
                    }
                }
            }

            pub mod reexport {
                pub use crate::math::add as plus;
            }

            use math::{sub as minus, Point, Op};
            use crate::math::inner as m_in;
            use reexport::plus;
            use std::vec::Vec;

            fn main() -> i64 {
                let p = Point::new(3, 4);
                let q = math::Point { x: 1, y: 2 };
                let o = Op::Add(10);
                let v = match o {
                    Op::Add(n) => n,
                    Op::Zero => 0,
                };
                let _vec: Vec<i64> = Vec::<i64>::new();
                plus(p.sum(), minus(q.y, q.x)) + m_in::calc(v) + crate::math::add(1, 2)
            }
        "#;

        let out = preprocess_source(src).expect("preprocess_source");
        assert_lexes_cleanly(&out);

        // Module-scoped items mangled
        assert!(out.contains("pub const math__SCALE"), "got:\n{}", out);
        assert!(out.contains("pub struct math__Point"), "got:\n{}", out);
        assert!(out.contains("impl math__Point"), "got:\n{}", out);
        // Method names inside `impl` stay unmangled
        assert!(out.contains("pub fn new(x: i64, y: i64) -> Self"), "got:\n{}", out);
        assert!(out.contains("pub fn sum(&self) -> i64"), "got:\n{}", out);
        // `pub(crate)` normalized to `pub`
        assert!(!out.contains("pub(crate)"), "got:\n{}", out);
        // Local variable `let helper = ...` NOT mangled to `math__helper`!
        assert!(out.contains("let helper = x + 1;"), "got:\n{}", out);
        // Qualified & imported calls rewritten cleanly
        assert!(out.contains("math__Point::new(3, 4)"), "got:\n{}", out);
        assert!(out.contains("math__Point {"), "got:\n{}", out);
        assert!(out.contains("math__Op::Add(10)"), "got:\n{}", out);
        assert!(out.contains("math__Op::Add(n) => n"), "got:\n{}", out);
        assert!(out.contains("math__Op::Zero => 0"), "got:\n{}", out);
        assert!(out.contains("math__add(p.sum(), math__sub(q.y, q.x))"), "got:\n{}", out);
        assert!(out.contains("math__inner__calc(v)"), "got:\n{}", out);
        assert!(out.contains("math__add(v, root_bias()) + math__SCALE"), "got:\n{}", out);
        // `use std::vec::Vec;` preserved prelude `Vec` and injected `struct Vec<T>`!
        assert!(out.contains("pub struct Vec<T>"), "got:\n{}", out);
        // No leftover `mod` or `use` statements
        assert!(!out.contains("use math"), "got:\n{}", out);
    }

    #[test]
    fn test_builtin_macros_println_print_assert_dbg_vec_panic() {
        let src = r#"
            fn main() -> i64 {
                println!();
                println!("hello world");
                println!("x = {}, y = {:?}, braces = {{ok}}, s = {}", 42, 99, "yo");
                let k = 7;
                print!("k = {k}");
                assert!(k == 7);
                assert_eq!(k + 1, 8);
                assert_ne!(k, 0);
                let d = dbg!(k * 2);
                let empty = vec![];
                let nums = vec![10, 20, 30];
                let zeros = vec![0; 5];
                if k < 0 {
                    unreachable!();
                }
                if k < -1 {
                    todo!();
                }
                if k < -2 {
                    panic!("boom");
                }
                d + nums.len() + zeros.len() + empty.len()
            }
        "#;

        let out = preprocess_source(src).expect("preprocess builtin macros");
        assert_lexes_cleanly(&out);

        assert!(out.contains("__eris_write_nl();"), "got:\n{}", out);
        assert!(out.contains("let __s = \"hello world\";"), "got:\n{}", out);
        assert!(out.contains("__eris_write_str(__s.as_ptr(), __s.len());"), "got:\n{}", out);
        assert!(out.contains("let __s = \"x = \";"), "got:\n{}", out);
        assert!(out.contains("__eris_write_i64(42);"), "got:\n{}", out);
        assert!(out.contains("let __s = \", braces = {ok}, s = \";"), "got:\n{}", out);
        assert!(out.contains("let __s = \"yo\";"), "got:\n{}", out);
        assert!(out.contains("__eris_write_i64(k);"), "got:\n{}", out);
        assert!(out.contains("if !(k == 7)"), "got:\n{}", out);
        assert!(out.contains("if (k + 1) != (8)"), "got:\n{}", out);
        assert!(out.contains("if (k) == (0)"), "got:\n{}", out);
        assert!(out.contains("let __dbg = (k * 2);"), "got:\n{}", out);
        assert!(out.contains("__eris_print_i64(__dbg);"), "got:\n{}", out);
        assert!(out.contains("Vec::<i64>::new()"), "got:\n{}", out);
        assert!(out.contains("__v.push(10);"), "got:\n{}", out);
        assert!(out.contains("__v.push(30);"), "got:\n{}", out);
        assert!(out.contains("while __i < __n"), "got:\n{}", out);
        assert!(out.contains("__eris_trap(2)"), "got:\n{}", out);
        // `vec!` caused `Vec<T>` prelude to be lazily injected, while unused `Option`/`Result`/`Box` were NOT!
        assert!(out.contains("pub struct Vec<T>"), "expected Vec<T> prelude");
        assert!(!out.contains("pub enum Option<T>"), "unused Option should not be injected");
        assert!(!out.contains("pub enum Result<T, E>"), "unused Result should not be injected");
        assert!(!out.contains("pub struct Box<T>"), "unused Box should not be injected");
    }

    #[test]
    fn test_macro_rules_patterns_repetitions_and_recursion() {
        let src = r#"
            macro_rules! double {
                ($x:expr) => { $x * 2 };
            }

            macro_rules! sum_all {
                () => { 0 };
                ($($e:expr),+ $(,)?) => { 0 $( + $e )+ };
            }

            macro_rules! sum_rec {
                ($x:expr) => { $x };
                ($x:expr, $($rest:expr),+) => { $x + sum_rec!($($rest),+) };
            }

            macro_rules! make_getter {
                ($fn_name:ident, $ret:ty, $val:literal) => {
                    fn $fn_name() -> $ret { $val }
                };
            }

            make_getter!(get_forty_two, i64, 42);

            fn main() -> i64 {
                let a = double!(1 + 2);
                let b = sum_all!();
                let c = sum_all!(10, 20, 30,);
                let d = sum_rec!(1, 2, 3, 4);
                a + b + c + d + get_forty_two()
            }
        "#;

        let out = preprocess_source(src).expect("preprocess macro_rules");
        assert_lexes_cleanly(&out);

        assert!(!out.contains("macro_rules"), "macro_rules def must be stripped:\n{}", out);
        assert!(out.contains("fn get_forty_two() -> i64"), "got:\n{}", out);
        // Precedence hygiene: `double!(1 + 2)` -> `(1 + 2) * 2`!
        assert!(out.contains("let a = (1 + 2) * 2;"), "got:\n{}", out);
        assert!(out.contains("let b = 0;"), "got:\n{}", out);
        assert!(out.contains("let c = 0 + 10 + 20 + 30;"), "got:\n{}", out);
        assert!(out.contains("let d = 1 + 2 + 3 + 4;"), "got:\n{}", out);
    }

    #[test]
    fn test_attribute_stripping_and_raw_strings() {
        let src = r##"
            #![allow(unused_variables, dead_code)]
            #![cfg(all(unix, not(windows)))]

            #[derive(Clone, Copy, Debug, PartialEq)]
            #[allow(non_camel_case_types)]
            pub struct Pair {
                pub a: i64,
                pub b: i64,
            }

            #[inline(always)]
            fn main() -> i64 {
                println!(r#"#[not_an_attr] "quoted""#);
                let p = Pair { a: 3, b: 4 };
                p.a + p.b
            }
        "##;

        let out = preprocess_source(src).expect("preprocess attributes");
        assert_lexes_cleanly(&out);
        assert!(!out.contains("#![allow"), "got:\n{}", out);
        assert!(!out.contains("#[derive"), "got:\n{}", out);
        assert!(!out.contains("#[inline"), "got:\n{}", out);
        assert!(out.contains("pub struct Pair"), "got:\n{}", out);
        // Raw string content preserved safely as escaped Rust string!
        assert!(out.contains("#[not_an_attr] \\\"quoted\\\""), "got:\n{}", out);
    }

    #[test]
    fn test_prelude_lazy_injection_and_no_clobber_user_defs() {
        // 1. Plain code with zero prelude references -> zero prelude injected!
        let plain = "fn main() -> i64 { 42 }";
        let plain_out = preprocess_source(plain).expect("plain");
        assert!(!plain_out.contains("enum Option"));
        assert!(!plain_out.contains("struct Vec"));
        assert!(!plain_out.contains("struct Box"));
        assert!(!plain_out.contains("enum Result"));

        // 2. User defines their own `struct Vec` and `enum Option` -> MUST NOT clobber!
        let custom = r#"
            struct Vec { custom_x: i64 }
            enum Option { Nothing, Just(i64) }
            fn main() -> i64 {
                let v = Vec { custom_x: 5 };
                let o = Option::Just(v.custom_x);
                match o {
                    Option::Just(n) => n,
                    Option::Nothing => 0,
                }
            }
        "#;
        let custom_out = preprocess_source(custom).expect("custom");
        assert!(!custom_out.contains("pub struct Vec<T>"), "clobbered user Vec:\n{}", custom_out);
        assert!(!custom_out.contains("pub enum Option<T>"), "clobbered user Option:\n{}", custom_out);
        assert!(custom_out.contains("custom_x"), "got:\n{}", custom_out);

        // 3. Bare `Some`/`None`/`Ok`/`Err` qualification + lazy injection!
        let bare = r#"
            fn maybe(flag: bool) -> Option<i64> {
                if flag { Some(42) } else { None }
            }
            fn check(ok: bool) -> Result<i64, i64> {
                if ok { Ok(7) } else { Err(1) }
            }
            fn main() -> i64 {
                let b = Box::<i64>::new(10);
                let v = vec![1, 2, 3];
                maybe(true).unwrap() + check(true).unwrap() + b.get() + v.len()
            }
        "#;
        let bare_out = preprocess_source(bare).expect("bare prelude");
        assert_lexes_cleanly(&bare_out);
        assert!(bare_out.contains("pub enum Option<T>"), "got:\n{}", bare_out);
        assert!(bare_out.contains("pub enum Result<T, E>"), "got:\n{}", bare_out);
        assert!(bare_out.contains("pub struct Vec<T>"), "got:\n{}", bare_out);
        assert!(bare_out.contains("pub struct Box<T>"), "got:\n{}", bare_out);
        assert!(bare_out.contains("Option::<i64>::Some(42)"), "got:\n{}", bare_out);
        assert!(bare_out.contains("Option::<i64>::None"), "got:\n{}", bare_out);
        assert!(bare_out.contains("Result::<i64, i64>::Ok(7)"), "got:\n{}", bare_out);
        assert!(bare_out.contains("Result::<i64, i64>::Err(1)"), "got:\n{}", bare_out);
    }

    #[test]
    fn test_end_to_end_prelude_and_modules_track2_generic_compatibility() {
        let src = r#"
            mod geom {
                pub struct Wrap<T> { pub v: T }
                impl<T> Wrap<T> {
                    pub fn get(&self) -> T { self.v }
                }
            }

            use geom::Wrap;

            fn main() -> i64 {
                let w: Wrap<i64> = Wrap::<i64> { v: 11 };
                let opt: Option<i64> = Option::<i64>::Some(w.get());
                let res: Result<i64, i64> = Result::<i64, i64>::Ok(opt.unwrap());
                let b: Box<i64> = Box::<i64>::new(res.unwrap());
                let mut v: Vec<i64> = vec![1, 2, 3];
                v.push(b.get());
                v.get(3)
            }
        "#;

        let preprocessed = preprocess_source(src).expect("preprocess e2e");
        assert_lexes_cleanly(&preprocessed);

        // Verify exact token-stream compatibility with Track 2 (`generics.metal` Pass M1 & M2 rules):
        // - Balanced braces everywhere
        // - Top-level generic `struct`/`enum`/`impl` headers match `mono_mark_generics` pattern exactly
        // - All turbofish sites `Name::<Arg>` use concrete single-ident type args accepted by `mono_discover_and_mark_sites`
        let bytes = preprocessed.as_bytes();
        let (toks, _hi32, depth) = lex_rust_reference(bytes);
        assert!(!toks.is_empty());

        let mut brace_balance = 0i32;
        for t in &toks {
            if t.kind == TOK_LBRACE {
                brace_balance += 1;
            } else if t.kind == TOK_RBRACE {
                brace_balance -= 1;
            }
            assert!(brace_balance >= 0, "negative brace depth in preprocessed output");
        }
        assert_eq!(brace_balance, 0, "unbalanced braces in preprocessed output");

        // Count top-level generic definitions discovered by `generics.metal`'s exact `mono_mark_generics` predicate!
        let mut generic_defs: Vec<(u32, u32)> = Vec::new();
        for i in 0..toks.len() {
            if depth[i] != 0 {
                continue;
            }
            let k = toks[i].kind;
            if (k == TOK_KW_STRUCT || k == TOK_KW_ENUM)
                && i + 2 < toks.len()
                && toks[i + 1].kind == TOK_IDENT
                && toks[i + 2].kind == TOK_LT
            {
                generic_defs.push((k, toks[i + 1].data));
            } else if k == TOK_KW_IMPL && i + 1 < toks.len() && toks[i + 1].kind == TOK_LT {
                // Find target name after matching `>`
                let mut p = i + 2;
                while p < toks.len() && toks[p].kind != TOK_GT {
                    p += 1;
                }
                if p + 1 < toks.len() && toks[p + 1].kind == TOK_IDENT {
                    generic_defs.push((k, toks[p + 1].data));
                }
            }
        }

        // Expect 10 generic defs: (struct/enum + impl) x 5 (Option, Result, Vec, Box, geom__Wrap)!
        assert_eq!(generic_defs.len(), 10, "expected 10 generic defs (5 types + 5 impls), got {}", generic_defs.len());
        for (expected_kind, expected_name) in [
            (TOK_KW_ENUM, "Option"),
            (TOK_KW_IMPL, "Option"),
            (TOK_KW_ENUM, "Result"),
            (TOK_KW_IMPL, "Result"),
            (TOK_KW_STRUCT, "Vec"),
            (TOK_KW_IMPL, "Vec"),
            (TOK_KW_STRUCT, "Box"),
            (TOK_KW_IMPL, "Box"),
            (TOK_KW_STRUCT, "geom__Wrap"),
            (TOK_KW_IMPL, "geom__Wrap"),
        ] {
            let h = fnv1a_32(expected_name.as_bytes());
            assert!(
                generic_defs.contains(&(expected_kind, h)),
                "missing generic def ({}, '{}') in {:?}",
                expected_kind,
                expected_name,
                generic_defs
            );
        }

        // Verify deterministic mangling hashes match Track 2 conventions
        assert_eq!(mangle_name("geom__Wrap", &["i64"]).1, "geom__Wrap__i64");
        assert_eq!(mangle_name("Vec", &["i64"]).1, "Vec__i64");
        assert_eq!(mangle_name("Option", &["i64"]).1, "Option__i64");
        assert_eq!(mangle_name("Result", &["i64", "i64"]).1, "Result__i64__i64");
        assert_eq!(mangle_name("Box", &["i64"]).1, "Box__i64");
    }

    #[test]
    fn test_glob_imports_enum_variant_imports_concrete_prelude_and_edge_cases() {
        // 1. Glob import `use ops::*;`, enum variant import `use ops::Kind::High;`, and `OptionI64`/`VecI64`
        let src = r#"
            mod ops {
                pub const K: i64 = 3;
                pub enum Kind { Low, High }
                pub fn triple(x: i64) -> i64 { x * K }
            }

            use ops::*;
            use ops::Kind::High;

            macro_rules! set_field {
                ($lhs:expr, $rhs:expr) => { $lhs = $rhs; };
            }

            macro_rules! run_block {
                ($b:block) => { $b };
            }

            fn main() -> i64 {
                let mut v = VecI64::new();
                v.push(triple(K));
                let mut x = 0;
                set_field!(x, v.get(0));
                let k = High;
                let bonus = match k {
                    High => 10,
                    Kind::Low => 0,
                };
                let o = OptionI64::Some(bonus);
                run_block!({ x + o.unwrap() })
            }
        "#;

        let out = preprocess_source(src).expect("preprocess edge cases");
        assert_lexes_cleanly(&out);
        assert!(out.contains("pub enum OptionI64"), "got:\n{}", out);
        assert!(out.contains("pub struct VecI64"), "got:\n{}", out);
        assert!(out.contains("ops__triple(ops__K)"), "got:\n{}", out);
        assert!(out.contains("x = v.get(0);"), "LHS expr must not be parenthesized:\n{}", out);
        assert!(out.contains("let k = ops__Kind::High;"), "got:\n{}", out);
        assert!(out.contains("ops__Kind::High => 10"), "got:\n{}", out);
        assert!(out.contains("ops__Kind::Low => 0"), "got:\n{}", out);

        // 2. Format-string & unknown-macro error handling
        assert!(preprocess_source("fn f() { println!(\"bad } brace\"); }").is_err());
        assert!(preprocess_source("fn f() { println!(\"{} {}\", 1); }").is_err());
        assert!(preprocess_source("fn f() { no_such_macro!(1); }").is_err());

        // 3. Cyclic multi-file `mod` detection + self-recursive macro recursion limit
        let dir = test_crate_dir("cycle_detect");
        let a_rs = dir.join("a.rs");
        write_src(&a_rs, "mod loop_self;\n");
        let loop_link = dir.join("loop_self.rs");
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(&a_rs, &loop_link).expect("create cycle symlink");
            let cyc_err = load_crate_from_file(&a_rs).expect_err("expected cyclic mod error");
            assert!(cyc_err.contains("cyclic module"), "unexpected cyc_err: {}", cyc_err);
        }

        let inf_mac = r#"
            macro_rules! inf {
                ($x:expr) => { inf!($x) };
            }
            fn main() -> i64 { inf!(1) }
        "#;
        let err = preprocess_source(inf_mac).expect_err("expected recursion limit error");
        assert!(err.contains("recursion limit"), "unexpected err: {}", err);
    }

    #[test]
    fn test_macros_inside_modules_nested_use_trees_and_shadowing() {
        let src = r#"
            mod alpha {
                macro_rules! def_binop {
                    ($name:ident, $op:tt) => {
                        pub fn $name(a: i64, b: i64) -> i64 { a $op b }
                    };
                }
                def_binop!(plus, +);
                def_binop!(times, *);

                pub fn val() -> i64 { 10 }

                pub mod beta {
                    pub fn val() -> i64 { super::val() + 5 }
                    pub fn quad(x: i64) -> i64 { self::val() + super::times(x, 4) }
                }
            }

            macro_rules! my_log {
                ($($t:tt)*) => { println!($($t)*) };
            }

            use alpha::{self as a_mod, plus, beta::{val as beta_val, quad}};

            fn main() -> i64 {
                let alpha = 2;
                my_log!("alpha = {}", alpha);
                assert_eq!(plus(alpha, a_mod::val()), 12);
                let _nested: Box<Option<i64>> = Box::<Option<i64>>::new(Option::<i64>::Some(beta_val()));
                quad(alpha)
            }
        "#;

        let out = preprocess_source(src).expect("preprocess complex integration");
        assert_lexes_cleanly(&out);

        assert!(out.contains("pub fn alpha__plus(a: i64, b: i64) -> i64"), "got:\n{}", out);
        assert!(out.contains("pub fn alpha__times(a: i64, b: i64) -> i64"), "got:\n{}", out);
        assert!(out.contains("pub fn alpha__beta__val() -> i64"), "got:\n{}", out);
        assert!(
            out.contains("alpha__val() + 5"),
            "super::val() inside alpha::beta must resolve to alpha__val:\n{}",
            out
        );
        assert!(out.contains("alpha__beta__val() + alpha__times(x, 4)"), "got:\n{}", out);
        // Local `let alpha = 2;` preserved while `a_mod::val()` resolves to `alpha__val()`!
        assert!(out.contains("let alpha = 2;"), "got:\n{}", out);
        assert!(out.contains("if (alpha__plus(alpha, alpha__val())) != (12)"), "got:\n{}", out);
        assert!(out.contains("Box<Option<i64>>"), "got:\n{}", out);
        assert!(out.contains("alpha__beta__quad(alpha)"), "got:\n{}", out);
    }

    #[test]
    fn test_gpu_module_remapper_cpu_reference_and_agx_safety() {
        // 1. Verify `#[repr(C)]` struct layouts
        assert_eq!(std::mem::size_of::<ModRemapRule>(), 32);
        assert_eq!(std::mem::align_of::<ModRemapRule>(), 4);
        assert_eq!(std::mem::size_of::<ModRemapParams>(), 16);
        assert_eq!(std::mem::align_of::<ModRemapParams>(), 4);

        // 2. Verify CPU reference parity for multi-segment paths, `self::`, scoped shadowing, and `.` / `:` guards!
        let src = "fn f(p: Point) -> i64 { let y = alias(1); let x = a::b::calc(p.calc) + self::helper(1) + alias(2); S { alias: x }.alias }";
        let (toks, hi32, _) = lex_rust_reference(src.as_bytes());
        let alias_hash = fnv1a_32(b"alias");
        let alias_positions: Vec<u32> = toks
            .iter()
            .enumerate()
            .filter_map(|(i, t)| (t.kind == TOK_IDENT && t.data == alias_hash).then_some(i as u32))
            .collect();
        assert_eq!(alias_positions.len(), 4); // alias(1), alias(2), alias:, .alias
        let second_alias = alias_positions[1];

        let rules = vec![
            make_remap_rule(&["a", "b", "calc"], "a__b__calc", 0, toks.len() as u32),
            make_remap_rule(&["self", "helper"], "cur__helper", 0, toks.len() as u32),
            make_remap_rule(&["alias"], "outer__alias", 0, toks.len() as u32),
            // Narrower scope covers ONLY the second `alias(2)` call!
            make_remap_rule(&["alias"], "inner__alias", second_alias, second_alias + 1),
        ];

        let (out_toks, _out_hi, remapped) = remap_tokens_cpu(&toks, &hi32, &rules);
        assert_eq!(
            remapped, 4,
            "expected a::b::calc, self::helper, alias(1), and alias(2) to remap (NOT alias: or .alias)"
        );
        assert!(out_toks.iter().any(|t| t.kind == TOK_IDENT && t.data == fnv1a_32(b"a__b__calc")));
        assert!(out_toks.iter().any(|t| t.kind == TOK_IDENT && t.data == fnv1a_32(b"cur__helper")));
        assert!(out_toks.iter().any(|t| t.kind == TOK_IDENT && t.data == fnv1a_32(b"outer__alias")));
        assert!(out_toks.iter().any(|t| t.kind == TOK_IDENT && t.data == fnv1a_32(b"inner__alias")));
        // Guarded `.alias` and `alias:` must preserve original `alias` hash!
        let preserved_alias = out_toks.iter().filter(|t| t.kind == TOK_IDENT && t.data == alias_hash).count();
        assert_eq!(preserved_alias, 2);

        // 3. Verify `SHADER_MODULES` kernel exports & Apple M5 AGX safety invariants!
        let code_only: String =
            SHADER_MODULES.lines().map(|line| line.split("//").next().unwrap_or("")).collect::<Vec<_>>().join("\n");
        for &k in MODULES_KERNELS {
            let needle = format!("kernel void {}(", k);
            assert!(code_only.contains(&needle), "MODULES_KERNELS entry '{}' missing from modules.metal", k);
        }
        assert!(!code_only.contains("nullptr"), "AGX violation: nullptr found in modules.metal");
        assert!(!code_only.contains("switch"), "Avoid switch statements in modules.metal");
        assert!(!code_only.contains("uchar"), "No uchar in modules.metal");
        assert!(!code_only.contains("for (int "), "All loops must be forward uint loops");
        assert!(
            !code_only.contains("k--") && !code_only.contains("i--") && !code_only.contains("p--"),
            "AGX violation: backwards-decrementing loop variable found in modules.metal"
        );
    }

    #[test]
    fn test_m9_string_prelude_static_copy_hashes_and_let_turbofish() {
        // 1. Lazy String prelude + `use std::string::String;` + `static` + `let mut v: Vec<i64> = Vec::with_capacity(8);`
        let src = r#"
            use std::string::String;
            mod geo {
                #[derive(Copy, Clone)]
                pub struct Pt { pub x: i64, pub y: i64 }
            }
            static TAG: &'static str = "hi";
            fn main() {
                let s = String::from(TAG);
                let mut v: Vec<i64> = Vec::with_capacity(8);
                v.push(s.len() as i64);
            }
        "#;
        let (out, copy_hashes) = preprocess_source_with_meta(src).expect("preprocess M9");
        assert!(out.contains("pub struct String"), "String prelude should be injected:\n{}", out);
        assert!(out.contains("pub struct Vec<T>"), "Vec prelude should be injected:\n{}", out);
        assert!(
            out.contains("Vec::<i64>::with_capacity"),
            "let-annotated Vec::with_capacity should infer turbofish:\n{}",
            out
        );
        assert!(out.contains("static TAG"), "static item should be preserved:\n{}", out);
        assert!(copy_hashes.contains(&fnv1a_32(b"Pt")));
        assert!(copy_hashes.contains(&fnv1a_32(b"geo__Pt")));
        assert_lexes_cleanly(&out);

        // 2. No-clobber when user defines own `struct String`
        let custom = r#"
            struct String { len: i64 }
            fn main() -> i64 { let s = String { len: 3 }; s.len }
        "#;
        let out_custom = preprocess_source(custom).expect("preprocess custom String");
        assert!(!out_custom.contains("pub fn push_str"), "user-defined String must not be clobbered:\n{}", out_custom);
    }

    #[test]
    fn test_m14_derive_default_and_byte_raw_strings() {
        let src = r##"
            #[derive(Default, Copy, Clone)]
            struct Unit;
            #[derive(Default, Copy, Clone)]
            struct Pair(i64, bool);
            #[derive(Default)]
            struct Config {
                pub count: usize,
                pub ratio: f64,
                pub label: &'static str,
                pub tag: [u8; 4],
                pub pair: Pair,
                pub items: Vec<i64>,
                pub opt: Option<i64>,
            }
            #[derive(Default)]
            struct Generic<T> { val: T }
            fn main() {
                let b1 = b"hello\x00";
                let b2 = br#"raw "quoted" \n bytes"#;
                let _ = (Unit::default(), Pair::default(), Config::default(), b1, b2);
            }
        "##;
        let out = preprocess_source(src).expect("preprocess M14");
        assert!(out.contains("impl Unit"), "expected Unit Default impl:\n{}", out);
        assert!(out.contains("impl Pair"), "expected Pair Default impl:\n{}", out);
        assert!(out.contains("impl Config"), "expected Config Default impl:\n{}", out);
        assert!(out.contains("Vec::<i64>::default()"), "expected generic Vec field default:\n{}", out);
        assert!(out.contains("Option::<i64>::default()"), "expected generic Option field default:\n{}", out);
        assert!(!out.contains("impl Generic"), "generic struct must be skipped cleanly:\n{}", out);
        assert!(out.contains("b\"raw \\\"quoted\\\" \\\\n bytes\""), "raw byte string must normalize:\n{}", out);
        assert_lexes_cleanly(&out);
    }

    #[test]
    fn test_m22_functional_iterator_chains_desugar() {
        let src = r#"
            fn demo(nums: &[i64], text: &str, a: i64, b: i64) -> i64 {
                let s1 = nums.iter().filter(|&&x| x > 0).map(|&x| x * 2).sum::<i64>();
                let c1 = text.split_whitespace().count();
                let m1 = a.min(b);
                let f1 = text.find("hi");
                let has_big = nums.iter().any(|&x| x > 10);
                let v: Vec<i64> = nums.iter().copied().skip(1).take(3).collect();
                let mut acc = 0i64;
                for x in (0i64..20).step_by(3).skip(1).take(4) {
                    acc += x;
                }
                if has_big { s1 + c1 as i64 + m1 + v.len() as i64 + acc } else { f1.unwrap_or(0) as i64 }
            }
        "#;
        let out = preprocess_source(src).expect("preprocess M22 iter chains");
        assert!(out.contains("for __it_"), "expected desugared native for loops:\n{}", out);
        assert!(out.contains("a.min(b)"), "non-iterator a.min(b) must remain untouched:\n{}", out);
        assert!(out.contains("text.find(\"hi\")"), "non-iterator str::find must remain untouched:\n{}", out);
        assert!(out.contains("pub struct Vec<T>"), "collect() should trigger Vec prelude injection:\n{}", out);
        assert!(out.contains("pub enum Option<T>"), "Option prelude should be injected:\n{}", out);
        assert_lexes_cleanly(&out);
    }

    #[test]
    fn test_m23_combinators_and_generic_fn_inference() {
        let src = r#"
            fn id<T>(x: T) -> T { x }
            fn first_of<T: Copy>(xs: &[T]) -> T { xs[0] }
            fn demo(o: Option<i64>, s: &str) -> i64 {
                let a = id(42i64);
                let arr: [f64; 2] = [1.5, 2.5];
                let f = first_of(&arr);
                let b = o.map(|x| x * 2).filter(|&x| x > 10).unwrap_or_else(|| 7);
                let c = s.parse::<f64>().map(|v| v + f).unwrap_or(0.0);
                a + b + (c as i64)
            }
        "#;
        let out = preprocess_source(src).expect("preprocess M23");
        assert!(out.contains("id::<i64>"), "expected inferred generic call id::<i64>:\n{}", out);
        assert!(out.contains("first_of::<f64>"), "expected inferred slice generic first_of::<f64>:\n{}", out);
        assert!(out.contains("__eris_parse_f64"), "expected f64 parse rewrite:\n{}", out);
        assert!(out.contains("__eris_parse_f64_str"), "expected PRELUDE_FLOAT_PARSE injected:\n{}", out);
        assert_lexes_cleanly(&out);
    }

    #[test]
    fn test_m24_zip_and_chain_desugar() {
        let src = r#"
            fn demo(a: &[i64], b: &[i64], s: &str) -> i64 {
                let dot = a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum::<i64>();
                let ch = a.iter().chain(b.iter()).copied().take(4).sum::<i64>();
                let mut acc = 0i64;
                for (c1, c2) in s.chars().zip("abc".chars()) {
                    if c1 == c2 { acc += 1; }
                }
                dot + ch + acc
            }
        "#;
        let out = preprocess_source(src).expect("preprocess M24 zip+chain");
        assert!(out.contains("__it_zi_"), "expected zip index loop:\n{}", out);
        assert!(out.contains("'__it_ch_"), "expected labeled chain loop:\n{}", out);
        assert!(out.contains("__it_zcp_"), "expected UTF-8 chars zip decoder:\n{}", out);
        assert_lexes_cleanly(&out);
    }

    #[test]
    fn test_m25_btree_flatmap_retain_str_desugar() {
        let src = r#"
            use std::collections::{BTreeMap, BTreeSet};
            fn demo(s: &str) -> i64 {
                let mut m: BTreeMap<i64, i64> = BTreeMap::new();
                m.insert(2, 20);
                m.insert(1, 10);
                let mut set: BTreeSet<i64> = BTreeSet::new();
                set.insert(3);
                let mut v: Vec<i64> = vec![1, 2, 3, 4];
                v.retain(|&x| x % 2 == 0);
                let fm: i64 = (1i64..=3).flat_map(|n| 1i64..=n).sum::<i64>();
                let lo = s.to_lowercase();
                let sp = s.split_once('=').is_some();
                let ks: i64 = m.keys().copied().sum::<i64>() + set.iter().copied().sum::<i64>();
                if sp { fm + ks + (lo.len() as i64) + (v.len() as i64) } else { 0 }
            }
        "#;
        let out = preprocess_source(src).expect("preprocess M25");
        assert!(out.contains("pub struct BTreeMap<"), "expected BTreeMap prelude:\n{}", out);
        assert!(out.contains("pub struct BTreeSet<"), "expected BTreeSet prelude:\n{}", out);
        assert!(out.contains("__eris_str_to_lowercase"), "expected str case prelude:\n{}", out);
        assert!(out.contains("__eris_str_split_once"), "expected split_once prelude:\n{}", out);
        assert!(out.contains("__ret_w_"), "expected Vec::retain compaction:\n{}", out);
        assert!(out.contains("__eris_key_opt_at"), "expected BTreeMap::keys() lowering:\n{}", out);
        assert!(out.contains("__eris_ref_at"), "expected BTreeSet::iter() lowering:\n{}", out);
        assert_lexes_cleanly(&out);
    }
}
