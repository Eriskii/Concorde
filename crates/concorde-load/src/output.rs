//! The result of a load: global columns, tables and statistics. `FORMAT.md` documents every field.

use crate::cfgset::CfgSet;
use crate::columns::Col;
use crate::modpath::DirCtx;
use crate::symbols::SymTab;
use crate::target::TargetSpec;
use concorde_lex::cpu::SrcRegion;
use std::path::PathBuf;
use std::sync::Arc;

/// Subset of `STD_GRAPH` crates to load (`FTLC #8` demand-loaded stdlib tiers).
///
/// `STD_GRAPH` crate IDs `0..25` stay fixed across all tiers; `CrateMap` compacts only loaded crates.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum StdTier {
    /// `core` + `compiler_builtins` only (`#![no_std]` without `alloc`; skips 23 of 25 `STD_GRAPH` crates).
    CoreOnly = 0,
    /// `core` + `alloc` + `compiler_builtins` (`#![no_std]` with `alloc`; skips 22 of 25 `STD_GRAPH` crates).
    CoreAlloc = 1,
    /// Full default stdlib (`std` + all default deps; plus `test`/`proc_macro` when requested).
    #[default]
    FullStd = 2,
}

impl StdTier {
    #[inline]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    #[inline]
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::CoreOnly),
            1 => Some(Self::CoreAlloc),
            2 => Some(Self::FullStd),
            _ => None,
        }
    }

    #[inline]
    pub const fn tag(self) -> &'static str {
        match self {
            Self::CoreOnly => "core",
            Self::CoreAlloc => "alloc",
            Self::FullStd => "std",
        }
    }
}

/// Conservatively detects the minimal [`StdTier`] required by a single crate from its root source and any submodule
/// sources (`extra_srcs`), given its active `--cfg feature="..."` (`features`) and `--cfg` (`cfgs`) flags.
///
/// Returns [`StdTier::FullStd`] whenever `#![no_std]` is not provably active or any active `extern crate` names a
/// crate beyond `core`/`alloc`/`compiler_builtins` (zero false downgrades).
pub fn detect_crate_std_tier<'a>(
    root_src: &[u8],
    extra_srcs: impl IntoIterator<Item = &'a [u8]>,
    features: &[String],
    cfgs: &[String],
) -> StdTier {
    if !root_has_active_no_std(root_src, features, cfgs) {
        return StdTier::FullStd;
    }
    let mut tier = scan_extern_crate_tier(root_src, features, cfgs);
    if tier == StdTier::FullStd {
        return StdTier::FullStd;
    }
    for src in extra_srcs {
        tier = tier.max(scan_extern_crate_tier(src, features, cfgs));
        if tier == StdTier::FullStd {
            return StdTier::FullStd;
        }
    }
    tier
}

fn has_feature(name: &str, features: &[String], cfgs: &[String]) -> bool {
    if features.iter().any(|f| f == name) {
        return true;
    }
    cfgs.iter().any(|c| {
        c.strip_prefix("feature")
            .map(str::trim_start)
            .and_then(|r| r.strip_prefix('='))
            .map(str::trim)
            .map(|r| r.strip_prefix('"').and_then(|s| s.strip_suffix('"')).unwrap_or(r))
            == Some(name)
    })
}

fn has_cfg_flag(name: &str, cfgs: &[String]) -> bool {
    cfgs.iter().any(|c| c.trim() == name)
}

/// Evaluates simple `cfg(...)` expressions (opt-in flags like `test`/`doc`/`doctest`/`miri`/`fuzzing`/`kani`/`loom`,
/// `feature = "X"`, `not(...)`, `all(...)`, `any(...)`).
/// Returns `None` for any complex/target/unknown predicate so callers always stay conservative.
fn eval_simple_cfg(expr: &str, features: &[String], cfgs: &[String]) -> Option<bool> {
    let s = expr.trim();
    if matches!(s, "test" | "doc" | "doctest" | "miri" | "fuzzing" | "kani" | "loom") {
        return Some(has_cfg_flag(s, cfgs));
    }
    if let Some(rest) = s.strip_prefix("feature") {
        let r = rest.trim_start().strip_prefix('=')?.trim();
        let val = r.strip_prefix('"')?.strip_suffix('"')?;
        return Some(has_feature(val, features, cfgs));
    }
    if let Some(inner) = s.strip_prefix("not").and_then(|r| strip_parens(r.trim_start())) {
        return Some(!eval_simple_cfg(inner, features, cfgs)?);
    }
    if let Some(inner) = s.strip_prefix("all").and_then(|r| strip_parens(r.trim_start())) {
        let mut saw_unknown = false;
        for part in split_top_level_commas(inner) {
            if part.is_empty() {
                continue;
            }
            match eval_simple_cfg(part, features, cfgs) {
                Some(false) => return Some(false),
                Some(true) => {}
                None => saw_unknown = true,
            }
        }
        return if saw_unknown { None } else { Some(true) };
    }
    if let Some(inner) = s.strip_prefix("any").and_then(|r| strip_parens(r.trim_start())) {
        let mut saw_unknown = false;
        for part in split_top_level_commas(inner) {
            if part.is_empty() {
                continue;
            }
            match eval_simple_cfg(part, features, cfgs) {
                Some(true) => return Some(true),
                Some(false) => {}
                None => saw_unknown = true,
            }
        }
        return if saw_unknown { None } else { Some(false) };
    }
    None
}

fn strip_parens(s: &str) -> Option<&str> {
    let inner = s.strip_prefix('(')?.strip_suffix(')')?;
    let mut depth = 0i32;
    for b in inner.bytes() {
        match b {
            b'(' => depth += 1,
            b')' => {
                depth -= 1;
                if depth < 0 {
                    return None;
                }
            }
            _ => {}
        }
    }
    (depth == 0).then_some(inner)
}

fn split_top_level_commas(s: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let bytes = s.as_bytes();
    let (mut start, mut i, mut depth, mut in_str) = (0usize, 0usize, 0usize, false);
    while i < bytes.len() {
        let c = bytes[i];
        if in_str {
            if c == b'\\' {
                i += 2;
                continue;
            }
            if c == b'"' {
                in_str = false;
            }
        } else {
            match c {
                b'"' => in_str = true,
                b'(' | b'[' | b'{' => depth += 1,
                b')' | b']' | b'}' => depth = depth.saturating_sub(1),
                b',' if depth == 0 => {
                    out.push(s[start..i].trim());
                    start = i + 1;
                }
                _ => {}
            }
        }
        i += 1;
    }
    if start <= bytes.len() {
        out.push(s[start..].trim());
    }
    out
}

fn skip_ws_and_comments(b: &[u8], mut i: usize) -> usize {
    let n = b.len();
    loop {
        while i < n && b[i].is_ascii_whitespace() {
            i += 1;
        }
        if i + 1 < n && b[i] == b'/' && b[i + 1] == b'/' {
            i += 2;
            while i < n && b[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if i + 1 < n && b[i] == b'/' && b[i + 1] == b'*' {
            i += 2;
            let mut depth = 1usize;
            while i + 1 < n && depth > 0 {
                if b[i] == b'/' && b[i + 1] == b'*' {
                    depth += 1;
                    i += 2;
                } else if b[i] == b'*' && b[i + 1] == b'/' {
                    depth -= 1;
                    i += 2;
                } else {
                    i += 1;
                }
            }
            continue;
        }
        return i;
    }
}

/// If `b[i..]` starts a string (`"..."`), raw string (`r#"..."#`), byte/c string (`b"..."`, `c"..."`, `br#"..."#`,
/// `cr#"..."#`), or char/byte literal (`'a'`, `'\''`, `b'['`), returns the byte index immediately past the literal.
/// Does NOT consume lifetimes like `'a` or `'static`.
fn skip_literal(b: &[u8], i: usize) -> Option<usize> {
    let n = b.len();
    if i >= n {
        return None;
    }
    let skip_quoted = |mut j: usize| -> usize {
        j += 1;
        while j < n {
            if b[j] == b'\\' {
                j += 2;
            } else if b[j] == b'"' {
                return j + 1;
            } else {
                j += 1;
            }
        }
        n
    };
    let skip_raw = |mut j: usize| -> Option<usize> {
        let mut hashes = 0usize;
        while j < n && b[j] == b'#' {
            hashes += 1;
            j += 1;
        }
        if j >= n || b[j] != b'"' {
            return None;
        }
        j += 1;
        while j < n {
            if b[j] == b'"' {
                let mut h = 0usize;
                let mut k = j + 1;
                while h < hashes && k < n && b[k] == b'#' {
                    h += 1;
                    k += 1;
                }
                if h == hashes {
                    return Some(k);
                }
            }
            j += 1;
        }
        Some(n)
    };
    let skip_char = |start: usize| -> Option<usize> {
        if start + 2 >= n || b[start] != b'\'' {
            return None;
        }
        if b[start + 1] == b'\\' {
            let mut j = start + 2;
            while j < n && j <= start + 12 {
                if b[j] == b'\'' {
                    return Some(j + 1);
                }
                if b[j] == b'\n' {
                    return None;
                }
                j += 1;
            }
            return None;
        }
        // Single UTF-8 scalar (1..=4 bytes) followed immediately by closing `'`.
        let b1 = b[start + 1];
        if b1 == b'\'' || b1 == b'\n' {
            return None;
        }
        let width = if b1 < 0x80 {
            1
        } else if (b1 & 0xE0) == 0xC0 {
            2
        } else if (b1 & 0xF0) == 0xE0 {
            3
        } else if (b1 & 0xF8) == 0xF0 {
            4
        } else {
            return None;
        };
        let end = start + 1 + width;
        (end < n && b[end] == b'\'').then_some(end + 1)
    };
    match b[i] {
        b'"' => Some(skip_quoted(i)),
        b'\'' => skip_char(i),
        b'r' if i + 1 < n && matches!(b[i + 1], b'"' | b'#') => skip_raw(i + 1),
        b'b' | b'c' if i + 1 < n => match b[i + 1] {
            b'"' => Some(skip_quoted(i + 1)),
            b'\'' if b[i] == b'b' => skip_char(i + 1),
            b'r' if i + 2 < n && matches!(b[i + 2], b'"' | b'#') => skip_raw(i + 2),
            _ => None,
        },
        _ => None,
    }
}

fn match_delim(b: &[u8], open: usize, open_ch: u8, close_ch: u8) -> Option<usize> {
    debug_assert_eq!(b.get(open), Some(&open_ch));
    let (mut i, mut depth, n) = (open + 1, 1usize, b.len());
    while i < n {
        if b[i] == b'/' && i + 1 < n && (b[i + 1] == b'/' || b[i + 1] == b'*') {
            i = skip_ws_and_comments(b, i);
            continue;
        }
        if let Some(next) = skip_literal(b, i) {
            i = next;
            continue;
        }
        if b[i] == open_ch {
            depth += 1;
        } else if b[i] == close_ch {
            depth -= 1;
            if depth == 0 {
                return Some(i);
            }
        }
        i += 1;
    }
    None
}

fn match_brackets(b: &[u8], open: usize) -> Option<usize> {
    match_delim(b, open, b'[', b']')
}

/// Skips the body of a `#[cfg(false)]`-disabled item (`mod`/`fn`/`impl`/`trait`/`macro_rules`) starting right after
/// its leading keyword: advances over balanced `(...)`/`[...]` until the item's `{ ... }` block or terminating `;`.
fn skip_disabled_item_body(b: &[u8], mut i: usize) -> usize {
    let n = b.len();
    while i < n {
        i = skip_ws_and_comments(b, i);
        if i >= n {
            return n;
        }
        if let Some(next) = skip_literal(b, i) {
            i = next;
            continue;
        }
        match b[i] {
            b'{' => return match_delim(b, i, b'{', b'}').map_or(n, |close| close + 1),
            b';' => return i + 1,
            b'}' => return i,
            b'(' => i = match_delim(b, i, b'(', b')').map_or(n, |close| close + 1),
            b'[' => i = match_delim(b, i, b'[', b']').map_or(n, |close| close + 1),
            _ => i += 1,
        }
    }
    n
}

fn root_has_active_no_std(b: &[u8], features: &[String], cfgs: &[String]) -> bool {
    let mut i = if b.starts_with(b"\xEF\xBB\xBF") { 3 } else { 0 };
    // Shebang (`#!/...`, not `#![...]`): skip first line.
    if b.get(i..i + 2) == Some(b"#!") && b.get(i + 2) != Some(&b'[') {
        while i < b.len() && b[i] != b'\n' {
            i += 1;
        }
    }
    loop {
        i = skip_ws_and_comments(b, i);
        if b.get(i..i + 3) != Some(b"#![") {
            return false;
        }
        let Some(close) = match_brackets(b, i + 2) else { return false };
        if let Ok(inner) = std::str::from_utf8(&b[i + 3..close]) {
            let trimmed = inner.trim();
            if trimmed == "no_std" {
                return true;
            }
            if let Some(args) = trimmed.strip_prefix("cfg_attr").and_then(|r| strip_parens(r.trim_start())) {
                let parts = split_top_level_commas(args);
                if parts.len() >= 2
                    && parts[1..].iter().any(|p| p.trim() == "no_std")
                    && eval_simple_cfg(parts[0], features, cfgs) == Some(true)
                {
                    return true;
                }
            }
        }
        i = close + 1;
    }
}

fn is_ident_byte(c: u8) -> bool {
    c.is_ascii_alphanumeric() || c == b'_'
}

/// Scans `b` (skipping comments and string/raw-string/char literals) for active `extern crate <name>` items.
fn scan_extern_crate_tier(b: &[u8], features: &[String], cfgs: &[String]) -> StdTier {
    let mut tier = StdTier::CoreOnly;
    let n = b.len();
    let mut i = 0usize;
    // Track whether an immediately preceding `#[cfg(...)]` attribute provably disabled the next item.
    let mut cfg_disabled = false;
    while i < n {
        let next = skip_ws_and_comments(b, i);
        if next >= n {
            break;
        }
        i = next;
        if let Some(after_lit) = skip_literal(b, i) {
            cfg_disabled = false;
            i = after_lit;
            continue;
        }
        match b[i] {
            b'#' if i + 1 < n && b[i + 1] == b'[' => {
                let Some(close) = match_brackets(b, i + 1) else { break };
                if let Ok(inner) = std::str::from_utf8(&b[i + 2..close]) {
                    let t = inner.trim();
                    if let Some(cond) = t.strip_prefix("cfg").and_then(|r| strip_parens(r.trim_start())) {
                        if eval_simple_cfg(cond, features, cfgs) == Some(false) {
                            cfg_disabled = true;
                        }
                    }
                }
                i = close + 1;
            }
            b'{' if cfg_disabled => {
                cfg_disabled = false;
                i = match_delim(b, i, b'{', b'}').map_or(n, |close| close + 1);
            }
            c if c.is_ascii_alphabetic() || c == b'_' => {
                let start = i;
                i += 1;
                while i < n && is_ident_byte(b[i]) {
                    i += 1;
                }
                let word = &b[start..i];
                if word == b"pub" {
                    // `pub` or `pub(...)` keeps any preceding `#[cfg(...)]` active for the item.
                    let j = skip_ws_and_comments(b, i);
                    if b.get(j) == Some(&b'(') {
                        i = match_delim(b, j, b'(', b')').map_or(n, |close| close + 1);
                    }
                    continue;
                }
                if cfg_disabled && matches!(word, b"unsafe" | b"async" | b"const" | b"default") {
                    // Item qualifiers before a disabled `fn`/`impl`/`trait`/`mod` keep `cfg_disabled` active.
                    continue;
                }
                if word == b"extern" {
                    let j = skip_ws_and_comments(b, i);
                    if b.get(j..j + 5) == Some(b"crate") && !b.get(j + 5).copied().is_some_and(is_ident_byte) {
                        let k = skip_ws_and_comments(b, j + 5);
                        let mut end = k;
                        while end < n && is_ident_byte(b[end]) {
                            end += 1;
                        }
                        if !cfg_disabled && end > k {
                            match &b[k..end] {
                                b"std"
                                | b"test"
                                | b"proc_macro"
                                | b"libc"
                                | b"panic_unwind"
                                | b"panic_abort"
                                | b"unwind"
                                | b"std_detect" => return StdTier::FullStd,
                                b"alloc" => tier = tier.max(StdTier::CoreAlloc),
                                _ => {}
                            }
                        }
                        cfg_disabled = false;
                        i = end;
                        continue;
                    }
                    if cfg_disabled {
                        // `#[cfg(false)] extern "C" fn ... { ... }` or `extern "C" { ... }`.
                        cfg_disabled = false;
                        i = skip_disabled_item_body(b, i);
                        continue;
                    }
                }
                if cfg_disabled && matches!(word, b"mod" | b"fn" | b"impl" | b"trait" | b"macro_rules") {
                    cfg_disabled = false;
                    i = skip_disabled_item_body(b, i);
                    continue;
                }
                cfg_disabled = false;
            }
            _ => {
                cfg_disabled = false;
                i += 1;
            }
        }
    }
    tier
}

/// Virtual-memory reservations. Untouched pages cost nothing, so these are generous; exceeding one is an error
/// that names it (never a silent cap).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Capacity {
    pub src_bytes: usize,
    pub tokens: usize,
    pub nodes: usize,
    pub symbols: usize,
}

impl Default for Capacity {
    fn default() -> Self {
        // The std graph without stdarch/portable-simd is 17 MB, 2.2M tokens, 0.47M nodes, 28k symbols; with them
        // 25 MB, 3.7M tokens, 0.72M nodes, 43k symbols. The symbol table is sized to twice `symbols` slots and its
        // pages are touched at random, so a big reservation costs a page fault per 4096 symbols inserted.
        Self { src_bytes: 96 << 20, tokens: 16 << 20, nodes: 8 << 20, symbols: 256 << 10 }
    }
}

/// A user crate added on top of the std graph.
#[derive(Clone, Debug, Default)]
pub struct UserCrate {
    pub name: String,
    pub root: PathBuf,
    pub edition: u16,
    /// rustc's defaults for an unoptimized build: `debug_assertions`, `overflow_checks`, `ub_checks`.
    pub debug: bool,
    pub features: Vec<String>,
    /// Extra `--cfg` flags in `key` / `key=value` form.
    pub cfgs: Vec<String>,
}

/// A library crate compiled from source into the same build (`--extern`, an aux crate of a test): crate id
/// `STD_GRAPH.len() + i` for `LoadOptions::libs[i]`, before the user crate (always the last crate).
#[derive(Clone, Debug, Default)]
pub struct LibCrate {
    pub krate: UserCrate,
    /// `(extern name, index in LoadOptions::libs)` of the libraries this one depends on.
    pub externs: Vec<(String, usize)>,
    /// What `env!` / `option_env!` read in this crate before the process environment (its build's `CARGO_*`,
    /// `OUT_DIR`, ...).
    pub env: Vec<(String, String)>,
}

#[derive(Clone, Debug)]
pub struct LoadOptions {
    /// `<sysroot>/lib/rustlib/src/rust/library`.
    pub library: PathBuf,
    pub user: Option<UserCrate>,
    /// Library crates of the build besides the std graph, each compiled from source like every other crate.
    pub libs: Vec<LibCrate>,
    /// `(extern name, index in libs)`: the libraries the user crate names (`--extern`, an aux crate).
    pub user_externs: Vec<(String, usize)>,
    /// Load the std graph (default). Without it only the user crate is read (for tools and tests).
    pub std: bool,
    /// Demand-loaded subset of `STD_GRAPH` crates (`CoreOnly`, `CoreAlloc`, or `FullStd`; default `FullStd`).
    pub std_tier: StdTier,
    /// Reserved compatibility flag (always loads the full graph eagerly).
    pub lazy: bool,
    /// Also read the Markdown behind `#[doc = include_str!(..)]` (documentation text nothing compiles).
    pub doc_includes: bool,
    /// Also load `proc_macro` and `rustc_literal_escaper`.
    pub proc_macro: bool,
    /// Also load libtest (`test`, `getopts`, `rustc_std_workspace_std`): the user crate says `extern crate test`.
    pub test: bool,
    /// Load with the streaming loader (default): one job on one pool, files lexed, walked, parsed and placed as they
    /// are found. `false` loads level by level (the slower, exact reference; also what the streaming loader falls
    /// back to when its discovery on tokens disagrees with the arena's).
    pub stream: bool,
    /// Streaming loader: a file of at least this many bytes is lexed and parsed in pieces on several workers
    /// (`stream/split.rs`); 0 never splits. Default 256 KiB.
    pub split_bytes: usize,
    /// Target triple / platform specification (default: `TargetSpec::HOST`, `aarch64-apple-darwin`).
    pub target: TargetSpec,
    pub capacity: Capacity,
}

impl LoadOptions {
    pub fn new(library: impl Into<PathBuf>) -> Self {
        Self {
            library: library.into(),
            user: None,
            libs: Vec::new(),
            user_externs: Vec::new(),
            std: true,
            std_tier: StdTier::FullStd,
            lazy: false,
            doc_includes: false,
            proc_macro: false,
            test: false,
            stream: true,
            split_bytes: 128 << 10,
            target: TargetSpec::HOST,
            capacity: Capacity::default(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FileKind {
    /// A crate root.
    Root,
    /// The file of a `mod name;`.
    Module,
    /// A file brought in by `include!`.
    Include,
}

#[derive(Clone, Debug)]
pub struct FileRow {
    pub crate_id: u16,
    pub kind: FileKind,
    /// The module whose items the file holds (for an include, the module of the including file).
    pub module: u32,
    /// For an include, the including file.
    pub includer: u32,
    pub level: u16,
    pub path: PathBuf,
}

/// An `include_str!` / `include_bytes!` target, read but not lexed.
#[derive(Clone, Debug)]
pub struct DataFile {
    pub path: PathBuf,
    pub includer: u32,
    pub bytes: Vec<u8>,
}

#[derive(Clone, Debug)]
pub struct CrateRow {
    pub name: String,
    pub edition: u16,
    pub user: bool,
    pub root_file: u32,
    pub root_module: u32,
    /// `(extern name, crate id)` of each dependency.
    pub deps: Vec<(String, u16)>,
    pub env: Vec<(String, String)>,
    /// The enabled cfgs in `key` / `key=value` form.
    pub cfgs: Vec<String>,
}

#[derive(Clone, Debug)]
pub struct ModuleRow {
    pub crate_id: u16,
    /// Parent module, `NONE` for a crate root.
    pub parent: u32,
    /// Global symbol id of the name, `NONE` for a crate root.
    pub name: u32,
    /// File containing the declaration (`NONE` for a crate root) and the global arena index of its `MOD` node
    /// (`NONE` for a root and for declarations inside `cfg_if!` / `cfg_select!` branches), with the global token
    /// index of the `mod` keyword.
    pub decl_file: u32,
    pub decl_node: u32,
    pub decl_tok: u32,
    /// The file holding the module's items: its own file for file modules, the declaring file for inline ones;
    /// `NONE` for cfg-false modules.
    pub body_file: u32,
    /// `found::mflag` bits.
    pub flags: u8,
}

/// A selected `cfg_if!` / `cfg_select!` branch (global indices).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BranchRow {
    /// The `MACRO_CALL` node, or `NONE` for a call inside another call's branch.
    pub call_node: u32,
    /// Tokens of the branch's contents (inside its braces); `0..0` if no branch holds.
    pub tok_lo: u32,
    pub tok_hi: u32,
}

/// A problem found while loading that does not stop it: a parse error, a malformed `cfg`, ...
#[derive(Clone, Debug)]
pub struct Diag {
    pub file: u32,
    /// Global token index, or `NONE`.
    pub token: u32,
    pub message: String,
}

/// Wall time of each phase of one level, in milliseconds.
#[derive(Clone, Debug, Default)]
pub struct LevelStats {
    pub level: usize,
    pub files: usize,
    pub bytes: usize,
    pub tokens: usize,
    pub nodes: usize,
    /// Probing for files (`stat`), assigning places in the source buffer.
    pub resolve_ms: f64,
    /// Reading the files and lexing them.
    pub lex_ms: f64,
    pub parse_ms: f64,
    /// cfg stripping, module and include discovery.
    pub analyze_ms: f64,
    /// Placing the level in the global columns.
    pub merge_ms: f64,
    pub total_ms: f64,
}

#[derive(Clone, Debug, Default)]
pub struct LoadStats {
    pub levels: Vec<LevelStats>,
    /// Setup before level 0 (columns, pools, grammar).
    pub setup_ms: f64,
    pub total_ms: f64,
    pub cfg_errors: u32,
    pub doc_includes_skipped: u32,
    /// Where the time went in a streaming load (`None` for a level-by-level one).
    pub stream: Option<crate::stream::StreamStats>,
}

/// Internal loader state kept during a load.
pub(crate) struct State {
    pub opts: LoadOptions,
    pub crate_cfg: Vec<CfgSet>,
    pub file_cx: Vec<FileState>,
    /// Modules whose name has no symbol yet (declared by a macro): `(module id, name)`, resolved when every level
    /// that could mention the name is in.
    pub name_fixups: Vec<(u32, String)>,
    /// The placement of the previous level, still running on the parser's pool.
    pub inflight: Option<Inflight>,
}

/// A level being placed in the global columns by a background thread (see `Loaded::finish_merge`).
pub(crate) struct Inflight {
    pub handle: std::thread::JoinHandle<Result<(crate::merge::SymMap, f64), String>>,
    /// Index of the level's `LevelStats`.
    pub level: usize,
    /// Modules that wait for their name symbol: `(module id, batch-local symbol id)`.
    pub fixes: Vec<(u32, u32)>,
}

#[derive(Clone)]
pub(crate) struct FileState {
    pub dir: DirCtx,
    pub path: Vec<String>,
}

/// The token, arena and symbol columns.
pub struct Columns {
    pub kind: Col<u8>,
    pub flags: Col<u8>,
    pub lo: Col<u32>,
    pub hi: Col<u32>,
    pub aux: Col<u32>,
    pub class: Col<u8>,
    pub tree_match: Col<u32>,
    pub strip: Col<u8>,
    pub head: Col<u32>,
    pub parent: Col<u32>,
    pub size: Col<u32>,
    pub tok_lo: Col<u32>,
    pub tok_hi: Col<u32>,
    pub payload: Col<u32>,
    pub mark: Col<u8>,
}

impl Columns {
    pub fn new(c: &Capacity) -> Result<Self, String> {
        let (t, n) = (c.tokens, c.nodes);
        Ok(Self {
            kind: Col::reserve(t)?,
            flags: Col::reserve(t)?,
            lo: Col::reserve(t)?,
            hi: Col::reserve(t)?,
            aux: Col::reserve(t)?,
            class: Col::reserve(t)?,
            tree_match: Col::reserve(t)?,
            strip: Col::reserve(t)?,
            head: Col::reserve(n)?,
            parent: Col::reserve(n)?,
            size: Col::reserve(n)?,
            tok_lo: Col::reserve(n)?,
            tok_hi: Col::reserve(n)?,
            payload: Col::reserve(n)?,
            mark: Col::reserve(n)?,
        })
    }
}

pub struct Loaded {
    /// All source files back to back, in file order (`file_start`), page-aligned.
    pub src: SrcRegion,
    pub src_len: usize,
    pub cols: Arc<Columns>,
    pub syms: Arc<SymTab>,
    pub n_tokens: usize,
    pub n_nodes: usize,
    pub files: Vec<FileRow>,
    /// `n_files + 1` byte offsets into `src`.
    pub file_start: Vec<u32>,
    /// `n_files + 1` token offsets.
    pub file_tok: Vec<u32>,
    /// Arena index of each file's `FILE` root, `NONE` for an empty file.
    pub file_node: Vec<u32>,
    /// Per file: `NONE` or the first delimiter error (the parser's `file_err`, token index made global).
    pub file_err: Vec<u32>,
    pub crates: Vec<CrateRow>,
    pub modules: Vec<ModuleRow>,
    pub branches: Vec<BranchRow>,
    pub data: Vec<DataFile>,
    pub diags: Vec<Diag>,
    /// `mod name;` declarations whose file is not there: `(module row, message)`. Not an error yet: rustc loads a
    /// module's file when expansion reaches the declaration, so an attribute macro that consumes the module around it
    /// (`#[attr] mod m { mod gone; }`) leaves it out; the front fails the build for each declaration expansion keeps.
    pub missing_mods: Vec<(u32, String)>,
    pub stats: LoadStats,
    pub(crate) st: State,
}

macro_rules! col_accessors {
    ($($name:ident: $ty:ty, $len:ident;)*) => {
        $(
            pub fn $name(&self) -> &[$ty] {
                self.cols.$name.head(self.$len)
            }
        )*
    };
}

impl Loaded {
    col_accessors! {
        kind: u8, n_tokens; flags: u8, n_tokens; lo: u32, n_tokens; hi: u32, n_tokens;
        aux: u32, n_tokens; class: u8, n_tokens; tree_match: u32, n_tokens; strip: u8, n_tokens;
        head: u32, n_nodes; parent: u32, n_nodes; size: u32, n_nodes;
        tok_lo: u32, n_nodes; tok_hi: u32, n_nodes; payload: u32, n_nodes; mark: u8, n_nodes;
    }
    pub fn sym_lo(&self) -> &[u32] {
        self.syms.sym_lo.head(self.syms.count())
    }
    pub fn sym_hi(&self) -> &[u32] {
        self.syms.sym_hi.head(self.syms.count())
    }
    /// The bytes of all loaded source files.
    pub fn src(&self) -> &[u8] {
        &self.src.bytes()[..self.src_len]
    }
    pub fn n_files(&self) -> usize {
        self.files.len()
    }
    /// The target specification this load used.
    pub fn target(&self) -> TargetSpec {
        self.st.opts.target
    }
    /// Text of symbol `id` (pre-seeded keywords that never occur come from the lexer's table).
    pub fn symbol_text(&self, id: u32) -> &[u8] {
        let (lo, hi) = (self.sym_lo()[id as usize], self.sym_hi()[id as usize]);
        if lo == u32::MAX {
            concorde_lex::sym::PRESEEDED.get(id as usize).map_or(&[][..], |s| s.as_bytes())
        } else {
            &self.src()[lo as usize..hi as usize]
        }
    }

    /// Reconstructs a lightweight metadata-only `Loaded` (used by `concorde-front` snapshot loading after `Expander`
    /// already owns the full token/source/symbol/arena columns).
    pub fn from_meta(meta: LoadedMeta) -> Result<Loaded, String> {
        let cap = Capacity {
            src_bytes: 4096,
            tokens: 1,
            nodes: 1,
            symbols: (concorde_lex::sym::FIRST_DYNAMIC as usize + 64).next_power_of_two(),
        };
        let mut opts = LoadOptions::new(meta.library);
        opts.target = meta.target;
        Ok(Loaded {
            src: SrcRegion::alloc(cap.src_bytes)?,
            src_len: meta.src_len,
            cols: Arc::new(Columns::new(&cap)?),
            syms: Arc::new(SymTab::new(cap.symbols)?),
            n_tokens: meta.n_tokens,
            n_nodes: meta.n_nodes,
            files: meta.files,
            file_start: meta.file_start,
            file_tok: meta.file_tok,
            file_node: meta.file_node,
            file_err: meta.file_err,
            crates: meta.crates,
            modules: meta.modules,
            branches: meta.branches,
            data: meta.data,
            diags: meta.diags,
            missing_mods: meta.missing_mods,
            stats: LoadStats::default(),
            st: State {
                opts,
                crate_cfg: Vec::new(),
                file_cx: Vec::new(),
                name_fixups: Vec::new(),
                inflight: None,
            },
        })
    }
}

/// Lightweight metadata of a [`Loaded`] output (everything downstream of `concorde-front::adapt` reads).
#[derive(Clone, Debug)]
pub struct LoadedMeta {
    pub library: PathBuf,
    pub target: TargetSpec,
    pub src_len: usize,
    pub n_tokens: usize,
    pub n_nodes: usize,
    pub files: Vec<FileRow>,
    pub file_start: Vec<u32>,
    pub file_tok: Vec<u32>,
    pub file_node: Vec<u32>,
    pub file_err: Vec<u32>,
    pub crates: Vec<CrateRow>,
    pub modules: Vec<ModuleRow>,
    pub branches: Vec<BranchRow>,
    pub data: Vec<DataFile>,
    pub diags: Vec<Diag>,
    pub missing_mods: Vec<(u32, String)>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wave120_std_tier_detection_sound_and_exact() {
        assert_eq!(StdTier::from_u8(StdTier::CoreOnly.as_u8()), Some(StdTier::CoreOnly));
        assert_eq!(StdTier::from_u8(StdTier::CoreAlloc.as_u8()), Some(StdTier::CoreAlloc));
        assert_eq!(StdTier::from_u8(StdTier::FullStd.as_u8()), Some(StdTier::FullStd));
        assert_eq!(StdTier::from_u8(3), None);
        assert!(StdTier::CoreOnly < StdTier::CoreAlloc && StdTier::CoreAlloc < StdTier::FullStd);

        // Plain std crate -> FullStd.
        assert_eq!(detect_crate_std_tier(b"fn main() {}", [], &[], &[]), StdTier::FullStd);

        // Pure `#![no_std]` -> CoreOnly (even if `extern crate std` appears in comments or raw strings).
        let core_only = br##"
            // extern crate std;
            #![no_std]
            const S: &str = r#"extern crate alloc;"#;
            pub fn add(a: u32, b: u32) -> u32 { a + b }
        "##;
        assert_eq!(detect_crate_std_tier(core_only, [], &[], &[]), StdTier::CoreOnly);

        // Hashbrown-style `#![no_std]` + `extern crate alloc` + `#[cfg(test)] extern crate std`.
        let hashbrown_like = br#"
            #![cfg_attr(not(test), no_std)]
            #[cfg(test)]
            extern crate std;
            extern crate alloc;
            extern crate allocator_api2;
        "#;
        assert_eq!(detect_crate_std_tier(hashbrown_like, [], &[], &[]), StdTier::CoreAlloc);
        assert_eq!(detect_crate_std_tier(hashbrown_like, [], &[], &["test".into()]), StdTier::FullStd);

        // Feature-gated `#![cfg_attr(not(feature = "std"), no_std)]`.
        let feat_gated = br#"
            #![cfg_attr(not(feature = "std"), no_std)]
            #[cfg(feature = "alloc")]
            extern crate alloc;
        "#;
        assert_eq!(detect_crate_std_tier(feat_gated, [], &[], &[]), StdTier::CoreOnly);
        assert_eq!(detect_crate_std_tier(feat_gated, [], &["alloc".into()], &[]), StdTier::CoreAlloc);
        assert_eq!(detect_crate_std_tier(feat_gated, [], &["std".into()], &[]), StdTier::FullStd);

        // Submodule `extern crate std` forces FullStd; submodule `extern crate alloc` upgrades to CoreAlloc.
        assert_eq!(detect_crate_std_tier(core_only, [&b"extern crate alloc;"[..]], &[], &[]), StdTier::CoreAlloc);
        assert_eq!(detect_crate_std_tier(core_only, [&b"extern crate std;"[..]], &[], &[]), StdTier::FullStd);

        // Wave 122: exact `hashbrown` shape (`#![cfg_attr(not(doc), no_std)]`, raw doc string with unbalanced `[`,
        // `#[cfg(test)] #[macro_use] extern crate std;`, `#[cfg(test)] mod tests { extern crate std; }`,
        // `extern crate alloc as stdalloc;`).
        let hashbrown_exact = br##"
            #![doc = r#"[unbalanced bracket in doc"#]
            #![cfg_attr(not(doc), no_std)]
            #[cfg(test)]
            #[macro_use]
            extern crate std;
            #[cfg(test)]
            mod tests {
                extern crate std;
                extern crate test;
                fn check() { let _ = '['; }
            }
            #[cfg(all(test, target_os = "linux"))]
            mod linux_tests {
                extern crate std;
            }
            extern crate alloc as stdalloc;
        "##;
        assert_eq!(detect_crate_std_tier(hashbrown_exact, [], &[], &[]), StdTier::CoreAlloc);
        assert_eq!(detect_crate_std_tier(hashbrown_exact, [], &[], &["doc".into()]), StdTier::FullStd);
        assert_eq!(detect_crate_std_tier(hashbrown_exact, [], &[], &["test".into()]), StdTier::FullStd);

        // Wave 122: active `extern crate std;` immediately AFTER a disabled `#[cfg(test)] mod tests { ... }` must
        // still be detected (zero false downgrades!).
        let live_after_disabled_mod = br#"
            #![no_std]
            #[cfg(test)]
            mod tests {
                extern crate test;
            }
            extern crate std;
        "#;
        assert_eq!(detect_crate_std_tier(live_after_disabled_mod, [], &[], &[]), StdTier::FullStd);

        // Wave 122: unquoted `feature=std` in `cfgs` (matches `concorde-driver` cfg format).
        assert_eq!(
            detect_crate_std_tier(feat_gated, [], &[], &["feature=alloc".into()]),
            StdTier::CoreAlloc
        );
        assert_eq!(
            detect_crate_std_tier(feat_gated, [], &[], &["feature=std".into()]),
            StdTier::FullStd
        );
    }
}
