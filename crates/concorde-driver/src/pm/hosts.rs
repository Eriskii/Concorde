//! Parallel proc-macro host pool (`PmHost::expand_many`): dynamically dispatches invocations LPT-first across up to
//! `CONCORDE_PM_HOSTS` processes (default `cpu_threads.clamp(1, 16)`), serializing `changes_state` (`expand_expr`)
//! requests in invocation order so results are deterministic.
//! Attribute proc-macros from crates that define mutable/interior-mutable process-local `static` state (e.g.
//! `enum_dispatch`, `Atomic*`/`Mutex`/`OnceLock`/`lazy_static!`/`thread_local!`) run in strict invocation order on
//! host 0 (the same process used by single-job `expand`), while stateless attribute macros (e.g. `tracing::instrument`),
//! derives, and function-like macros run LPT-first in parallel across all hosts.

use super::host::Host;
use crate::libs::Graph;
use crate::pipeline::Cfg;
use concorde_cpu::{FxMap, FxSet};
use concorde_expand::procmacro::{NO_FILE, PmDecl, PmHost, PmJob, PmOut, PmServices, PmSpan, PmTok, changes_state};
use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{Receiver, TryRecvError};
use std::time::{Duration, Instant};

/// Whether `k` is a per-crate Cargo environment variable that proc macros (e.g. `bevy_macro_utils::BevyManifest`)
/// read via `std::env::var` / `std::env::var_os`.
fn is_crate_env_key(k: &str) -> bool {
    matches!(
        k,
        "CARGO_MANIFEST_DIR" | "CARGO_MANIFEST_PATH" | "CARGO_CRATE_NAME" | "CARGO_PRIMARY_PACKAGE" | "OUT_DIR"
    ) || k.starts_with("CARGO_PKG_")
        || k.starts_with("CARGO_FEATURE_")
}

/// Walks ancestors of `path` to find the nearest directory containing `Cargo.toml` (fallback for `CARGO_MANIFEST_DIR`).
pub(crate) fn find_cargo_manifest_dir(path: &Path) -> Option<PathBuf> {
    let start = if path.is_dir() { path } else { path.parent()? };
    start.ancestors().find(|d| d.join("Cargo.toml").is_file()).map(Path::to_path_buf)
}

#[derive(Clone, Debug)]
struct CrateEntry {
    /// Canonical crate directory prefix (matched longest-prefix-first against invocation source files).
    dir: PathBuf,
    /// Per-crate Cargo environment variables (`CARGO_MANIFEST_DIR`, `CARGO_PKG_*`, `CARGO_FEATURE_*`, `OUT_DIR`, ...).
    env: Vec<(String, String)>,
}

/// Per-crate Cargo environments for a shared proc-macro host, indexed by crate directory prefix with O(1) span-file
/// and hygiene-context caches so consecutive macros in the same crate incur zero IPC overhead.
#[derive(Default)]
pub struct CrateEnvs {
    entries: Vec<CrateEntry>,
    default_idx: usize,
    file_crate: FxMap<u32, usize>,
    ctx_file: FxMap<u32, u32>,
}

/// Lightweight owned snapshot of crate roots and Cargo env vars needed to construct [`CrateEnvs`] off the critical path
/// (moving `std::fs::canonicalize` and `Cargo.toml` ancestor probes onto the host-build thread).
pub struct CrateEnvInputs {
    user_root: PathBuf,
    user_env: Vec<(String, String)>,
    user_extra: Vec<(String, String)>,
    libs: Vec<(PathBuf, Vec<(String, String)>)>,
}

impl CrateEnvs {
    /// Captures per-crate roots and filtered Cargo env vars in memory without performing any filesystem syscalls.
    pub fn snapshot_graph(cfg: &Cfg, user_root: &Path, graph: &Graph) -> CrateEnvInputs {
        let user_env = std::env::vars().filter(|(k, _)| is_crate_env_key(k)).collect();
        let libs = graph
            .libs
            .iter()
            .filter(|m| cfg.pm_host || !super::is_pm(m))
            .map(|m| {
                let env = m.env.iter().filter(|(k, _)| is_crate_env_key(k)).cloned().collect();
                (m.root.clone(), env)
            })
            .collect();
        CrateEnvInputs {
            user_root: user_root.to_path_buf(),
            user_env,
            user_extra: cfg.env_set.clone(),
            libs,
        }
    }

    /// Resolves canonical crate directories from a [`CrateEnvInputs`] snapshot.
    pub fn from_inputs(inputs: CrateEnvInputs) -> CrateEnvs {
        let cap = inputs.libs.len() + 1;
        let mut canon_cache: FxMap<PathBuf, PathBuf> = FxMap::with_capacity_and_hasher(cap, Default::default());
        let user_entry = Self::build_entry(&inputs.user_root, &inputs.user_env, &inputs.user_extra, &mut canon_cache);
        let user_dir = user_entry.dir.clone();
        let mut seen_dirs: FxSet<PathBuf> = FxSet::with_capacity_and_hasher(cap, Default::default());
        seen_dirs.insert(user_dir.clone());
        let mut entries = Vec::with_capacity(cap);
        entries.push(user_entry);
        for (root, env) in &inputs.libs {
            let e = Self::build_entry(root, env, &[], &mut canon_cache);
            if seen_dirs.insert(e.dir.clone()) {
                entries.push(e);
            }
        }
        // Longest directory prefix first so workspace member crates match before their parent workspace root.
        entries.sort_by(|a, b| b.dir.as_os_str().len().cmp(&a.dir.as_os_str().len()));
        let default_idx = entries.iter().position(|e| e.dir == user_dir).unwrap_or(0);
        CrateEnvs { entries, default_idx, file_crate: FxMap::default(), ctx_file: FxMap::default() }
    }

    fn build_entry(
        root: &Path,
        raw_env: &[(String, String)],
        extra: &[(String, String)],
        canon_cache: &mut FxMap<PathBuf, PathBuf>,
    ) -> CrateEntry {
        let mut env: Vec<(String, String)> =
            raw_env.iter().filter(|(k, _)| is_crate_env_key(k)).cloned().collect();
        for (k, v) in extra {
            if let Some(slot) = env.iter_mut().find(|(ek, _)| ek == k) {
                slot.1 = v.clone();
            } else {
                env.push((k.clone(), v.clone()));
            }
        }
        let manifest_dir = env
            .iter()
            .find(|(k, _)| k == "CARGO_MANIFEST_DIR")
            .map(|(_, v)| PathBuf::from(v))
            .or_else(|| {
                let found = find_cargo_manifest_dir(root)?;
                env.push(("CARGO_MANIFEST_DIR".into(), found.to_string_lossy().into_owned()));
                Some(found)
            });
        let raw_dir = manifest_dir.unwrap_or_else(|| root.parent().unwrap_or(root).to_path_buf());
        let dir = canon_cache.get(&raw_dir).cloned().unwrap_or_else(|| {
            let c = std::fs::canonicalize(&raw_dir).unwrap_or_else(|_| raw_dir.clone());
            canon_cache.insert(raw_dir, c.clone());
            c
        });
        CrateEntry { dir, env }
    }

    /// Builds the per-crate environment table for the user crate (`user_root`) and every library in `graph`.
    pub fn from_graph(cfg: &Cfg, user_root: &Path, graph: &Graph) -> CrateEnvs {
        Self::from_inputs(Self::snapshot_graph(cfg, user_root, graph))
    }

    /// Resolves the crate entry index for a proc-macro invocation's `call_site` span (walking out of `macro_rules!`
    /// expansions to the outermost call site so derives emitted by macros in another crate get the calling crate's env).
    pub(crate) fn crate_for_span(&mut self, call_site: PmSpan, cx: &mut dyn PmServices) -> usize {
        if self.entries.is_empty() {
            return 0;
        }
        let mut sp = call_site;
        if sp.ctx != 0 {
            if let Some(&file) = self.ctx_file.get(&sp.ctx) {
                sp.file = file;
            } else {
                for _ in 0..256 {
                    match cx.span_parent(sp) {
                        Some(p) => sp = p,
                        None => break,
                    }
                }
                self.ctx_file.insert(call_site.ctx, sp.file);
            }
        }
        if sp.file == NO_FILE {
            return self.default_idx;
        }
        if let Some(&idx) = self.file_crate.get(&sp.file) {
            return idx;
        }
        let info = cx.span_info(sp);
        let raw = info.local.as_deref().unwrap_or(&info.file);
        let idx = self.match_path(Path::new(raw));
        self.file_crate.insert(sp.file, idx);
        idx
    }

    fn match_path(&mut self, path: &Path) -> usize {
        if let Some(i) = self.entries.iter().position(|e| path.starts_with(&e.dir)) {
            return i;
        }
        let canon = std::fs::canonicalize(path).ok();
        if let Some(c) = canon.as_deref()
            && let Some(i) = self.entries.iter().position(|e| c.starts_with(&e.dir))
        {
            return i;
        }
        let probe = canon.as_deref().unwrap_or(path);
        if let Some(dir) = find_cargo_manifest_dir(probe) {
            let cdir = std::fs::canonicalize(&dir).unwrap_or(dir);
            if let Some(i) = self.entries.iter().position(|e| e.dir == cdir) {
                return i;
            }
            let env = vec![("CARGO_MANIFEST_DIR".into(), cdir.to_string_lossy().into_owned())];
            let idx = self.entries.len();
            self.entries.push(CrateEntry { dir: cdir, env });
            return idx;
        }
        self.default_idx
    }

    pub(crate) fn env_of(&self, idx: usize) -> &[(String, String)] {
        self.entries.get(idx).map_or(&[], |e| e.env.as_slice())
    }
}

pub struct Hosts {
    hosts: Vec<Host>,
    /// Per host: it has listed its macros (`Host::handshake`); a host started for a turn begins its share once it
    /// has, while the others run theirs.
    ready: Vec<bool>,
    /// Hosts being started on a thread of their own (spawning one costs the caller about 0.7 ms), in order: the
    /// turn runs on those it has while the rest come.
    arriving: Option<Receiver<Result<Host, String>>>,
    /// How many hosts there will be once all have come.
    planned: usize,
    exe: PathBuf,
    env: Vec<(String, String)>,
    crates: CrateEnvs,
    /// Per served proc-macro crate (`0..pms.len()`): whether its non-test sources declare mutable/interior-mutable
    /// process-local static state, requiring attribute invocations from that crate to serialize on host 0.
    serial_crates: Vec<bool>,
    /// The most hosts a turn runs on.
    size: usize,
}

/// Scans the proc-macro crate roots `roots` (in host `pms` order) and returns per-crate whether attribute invocations
/// must serialize on host 0 (true whenever any non-test source file in the crate defines a mutable/interior-mutable
/// `static`, `extern static`, `lazy_static!`, or `thread_local!`, or if the crate root cannot be read).
pub fn scan_serial_crates(roots: &[PathBuf]) -> Vec<bool> {
    let serial: Vec<bool> = roots
        .iter()
        .map(|root| crate::modwalk::crate_files_any(root, false, src_has_mutable_static).unwrap_or(true))
        .collect();
    if std::env::var_os("CONCORDE_PM_LOG").is_some() {
        let stateful = serial.iter().filter(|&&b| b).count();
        eprintln!("[pm] attribute-state scan: {stateful}/{} proc-macro crates stateful", serial.len());
    }
    serial
}

/// Convenience wrapper for [`scan_serial_crates`] directly from `graph` and `pms`.
pub fn scan_serial_crates_in_graph(graph: &Graph, pms: &[usize]) -> Vec<bool> {
    let roots: Vec<PathBuf> = pms.iter().map(|&i| graph.libs[i].root.clone()).collect();
    scan_serial_crates(&roots)
}

#[inline]
fn is_ident_start(b: u8) -> bool {
    b.is_ascii_alphabetic() || b == b'_'
}

#[inline]
fn is_ident_cont(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn skip_ws_and_comments(b: &[u8], mut i: usize) -> usize {
    while i < b.len() {
        if b[i].is_ascii_whitespace() {
            i += 1;
        } else if b[i] == b'/' && b.get(i + 1) == Some(&b'/') {
            i += 2;
            while i < b.len() && b[i] != b'\n' {
                i += 1;
            }
        } else if b[i] == b'/' && b.get(i + 1) == Some(&b'*') {
            let mut depth = 1usize;
            i += 2;
            while i + 1 < b.len() && depth > 0 {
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
            if depth > 0 {
                return b.len();
            }
        } else {
            break;
        }
    }
    i
}

fn try_skip_raw_str(b: &[u8], i: usize) -> Option<usize> {
    let mut k = i;
    if matches!(b.get(k), Some(b'b' | b'c')) && b.get(k + 1) == Some(&b'r') {
        k += 2;
    } else if b.get(k) == Some(&b'r') {
        k += 1;
    } else {
        return None;
    }
    let mut hashes = 0usize;
    while b.get(k) == Some(&b'#') {
        hashes += 1;
        k += 1;
    }
    if b.get(k) != Some(&b'"') {
        return None;
    }
    k += 1;
    while k < b.len() {
        if b[k] == b'"' {
            let mut h = 0usize;
            while h < hashes && b.get(k + 1 + h) == Some(&b'#') {
                h += 1;
            }
            if h == hashes {
                return Some(k + 1 + hashes);
            }
        }
        k += 1;
    }
    Some(b.len())
}

fn skip_quoted_str(b: &[u8], mut i: usize) -> usize {
    i += 1;
    while i < b.len() {
        if b[i] == b'\\' {
            i = (i + 2).min(b.len());
        } else if b[i] == b'"' {
            return i + 1;
        } else {
            i += 1;
        }
    }
    b.len()
}

fn skip_char_or_lifetime(src: &str, i: usize) -> usize {
    let b = src.as_bytes();
    let next = b.get(i + 1).copied();
    if next == Some(b'\\') {
        let mut k = i + 2;
        while k < b.len() {
            if b[k] == b'\\' {
                k = (k + 2).min(b.len());
            } else if b[k] == b'\'' {
                return k + 1;
            } else {
                k += 1;
            }
        }
        return b.len();
    }
    if let Some(ch) = src[i + 1..].chars().next() {
        let after = i + 1 + ch.len_utf8();
        if b.get(after) == Some(&b'\'') {
            return after + 1;
        }
    }
    // Lifetime (`'static`, `'a`): consume the identifier so `'static` is never mistaken for `static`.
    let mut k = i + 1;
    if b.get(k).is_some_and(|&c| is_ident_start(c)) {
        k += 1;
        while k < b.len() && is_ident_cont(b[k]) {
            k += 1;
        }
    }
    k
}

fn skip_balanced(src: &str, mut i: usize, open: u8, close: u8) -> usize {
    let b = src.as_bytes();
    if b.get(i) != Some(&open) {
        return i;
    }
    let mut depth = 1usize;
    i += 1;
    while i < b.len() && depth > 0 {
        i = skip_ws_and_comments(b, i);
        if i >= b.len() {
            break;
        }
        if let Some(end) = try_skip_raw_str(b, i) {
            i = end;
        } else if b[i] == b'"' {
            i = skip_quoted_str(b, i);
        } else if matches!(b[i], b'b' | b'c') && b.get(i + 1) == Some(&b'"') {
            i = skip_quoted_str(b, i + 1);
        } else if b[i] == b'b' && b.get(i + 1) == Some(&b'\'') {
            i = skip_char_or_lifetime(src, i + 1);
        } else if b[i] == b'\'' {
            i = skip_char_or_lifetime(src, i);
        } else if b[i] == open {
            depth += 1;
            i += 1;
        } else if b[i] == close {
            depth -= 1;
            i += 1;
        } else {
            i += 1;
        }
    }
    i
}

/// Skips one item following `#[cfg(test)]` (including any stacked outer `#[...]` attributes, ending at top-level `;`
/// or the closing `}` of the item's `{ ... }` body).
fn skip_cfg_test_item(src: &str, mut i: usize) -> usize {
    let b = src.as_bytes();
    loop {
        i = skip_ws_and_comments(b, i);
        if b.get(i) == Some(&b'#') && b.get(i + 1) == Some(&b'[') {
            i = skip_balanced(src, i + 1, b'[', b']');
        } else {
            break;
        }
    }
    let mut paren = 0usize;
    let mut bracket = 0usize;
    while i < b.len() {
        i = skip_ws_and_comments(b, i);
        if i >= b.len() {
            break;
        }
        if let Some(end) = try_skip_raw_str(b, i) {
            i = end;
        } else if b[i] == b'"' {
            i = skip_quoted_str(b, i);
        } else if matches!(b[i], b'b' | b'c') && b.get(i + 1) == Some(&b'"') {
            i = skip_quoted_str(b, i + 1);
        } else if b[i] == b'b' && b.get(i + 1) == Some(&b'\'') {
            i = skip_char_or_lifetime(src, i + 1);
        } else if b[i] == b'\'' {
            i = skip_char_or_lifetime(src, i);
        } else {
            match b[i] {
                b'(' => {
                    paren += 1;
                    i += 1;
                }
                b')' => {
                    paren = paren.saturating_sub(1);
                    i += 1;
                }
                b'[' => {
                    bracket += 1;
                    i += 1;
                }
                b']' => {
                    bracket = bracket.saturating_sub(1);
                    i += 1;
                }
                b'{' => {
                    i = skip_balanced(src, i, b'{', b'}');
                    if paren == 0 && bracket == 0 {
                        return i;
                    }
                }
                b';' if paren == 0 && bracket == 0 => return i + 1,
                _ => i += 1,
            }
        }
    }
    b.len()
}

/// Whether `ty` (the type text of `static NAME: TY = ...;`) is built purely from Rust primitive types, immutable
/// references/slices/arrays/tuples, and `Option` — guaranteeing zero interior mutability. Any named user/library type
/// (e.g. `AtomicBool`, `Mutex`, `OnceLock`, `LazyLock`, custom wrapper structs) returns `false` conservatively.
fn is_provably_immutable_static_type(ty: &str) -> bool {
    let b = ty.as_bytes();
    let mut i = 0usize;
    let mut saw_token = false;
    while i < b.len() {
        i = skip_ws_and_comments(b, i);
        if i >= b.len() {
            break;
        }
        let c = b[i];
        if c == b'\'' {
            i = skip_char_or_lifetime(ty, i);
            saw_token = true;
        } else if is_ident_start(c) {
            let start = i;
            i += 1;
            while i < b.len() && is_ident_cont(b[i]) {
                i += 1;
            }
            let id = &ty[start..i];
            if !matches!(
                id,
                "bool"
                    | "char"
                    | "str"
                    | "u8"
                    | "u16"
                    | "u32"
                    | "u64"
                    | "u128"
                    | "usize"
                    | "i8"
                    | "i16"
                    | "i32"
                    | "i64"
                    | "i128"
                    | "isize"
                    | "f32"
                    | "f64"
                    | "Option"
                    | "core"
                    | "std"
                    | "option"
            ) {
                return false;
            }
            saw_token = true;
        } else if c.is_ascii_digit() {
            i += 1;
            while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'_') {
                i += 1;
            }
            saw_token = true;
        } else if matches!(c, b'&' | b'[' | b']' | b'(' | b')' | b',' | b';' | b':' | b'<' | b'>') {
            i += 1;
            saw_token = true;
        } else {
            return false;
        }
    }
    saw_token
}

/// Conservatively detects whether Rust source text `src` defines any mutable or potentially interior-mutable
/// process-local static state (`static mut`, `static ref`, `extern static`, non-primitive `static NAME: TY = ...`,
/// `lazy_static!`, or `*thread_local!`), ignoring comments, string/char literals, `'static` lifetimes, `#[cfg(test)]`
/// items, and `quote!`/`quote_spanned!`/`parse_quote!` token-emission blocks.
pub(crate) fn src_has_mutable_static(src: &str) -> bool {
    if !src.contains("static") && !src.contains("thread_local") {
        return false;
    }
    let b = src.as_bytes();
    let mut i = 0usize;
    let mut after_dot = false;
    while i < b.len() {
        i = skip_ws_and_comments(b, i);
        if i >= b.len() {
            break;
        }
        if let Some(end) = try_skip_raw_str(b, i) {
            i = end;
            after_dot = false;
            continue;
        }
        let c = b[i];
        if c == b'"' {
            i = skip_quoted_str(b, i);
            after_dot = false;
        } else if matches!(c, b'b' | b'c') && b.get(i + 1) == Some(&b'"') {
            i = skip_quoted_str(b, i + 1);
            after_dot = false;
        } else if c == b'b' && b.get(i + 1) == Some(&b'\'') {
            i = skip_char_or_lifetime(src, i + 1);
            after_dot = false;
        } else if c == b'\'' {
            i = skip_char_or_lifetime(src, i);
            after_dot = false;
        } else if c == b'#' && b.get(i + 1) == Some(&b'[') {
            let end = skip_balanced(src, i + 1, b'[', b']');
            let inner = &src[i + 2..end.saturating_sub(1)];
            let compact: String = inner.chars().filter(|ch| !ch.is_ascii_whitespace()).collect();
            i = if compact == "cfg(test)" { skip_cfg_test_item(src, end) } else { end };
            after_dot = false;
        } else if c == b'r' && b.get(i + 1) == Some(&b'#') && b.get(i + 2).is_some_and(|&x| is_ident_start(x)) {
            i += 3;
            while i < b.len() && is_ident_cont(b[i]) {
                i += 1;
            }
            after_dot = false;
        } else if is_ident_start(c) {
            let start = i;
            i += 1;
            while i < b.len() && is_ident_cont(b[i]) {
                i += 1;
            }
            let id = &src[start..i];
            let was_after_dot = after_dot;
            after_dot = false;
            if was_after_dot {
                continue;
            }
            if matches!(id, "quote" | "quote_spanned" | "parse_quote" | "parse_quote_spanned") {
                let k = skip_ws_and_comments(b, i);
                if b.get(k) == Some(&b'!') {
                    let g = skip_ws_and_comments(b, k + 1);
                    if let Some(&open) = b.get(g)
                        && let Some(close) = match open {
                            b'(' => Some(b')'),
                            b'[' => Some(b']'),
                            b'{' => Some(b'}'),
                            _ => None,
                        }
                    {
                        i = skip_balanced(src, g, open, close);
                    }
                }
            } else if id == "lazy_static" || id.ends_with("thread_local") {
                let k = skip_ws_and_comments(b, i);
                if b.get(k) == Some(&b'!') {
                    return true;
                }
            } else if id == "static" {
                let k = skip_ws_and_comments(b, i);
                let (next_id, after_id) =
                    if b.get(k) == Some(&b'r') && b.get(k + 1) == Some(&b'#') && b.get(k + 2).is_some_and(|&x| is_ident_start(x)) {
                        let mut e = k + 3;
                        while e < b.len() && is_ident_cont(b[e]) {
                            e += 1;
                        }
                        (Some(&src[k + 2..e]), e)
                    } else if b.get(k).is_some_and(|&x| is_ident_start(x)) {
                        let mut e = k + 1;
                        while e < b.len() && is_ident_cont(b[e]) {
                            e += 1;
                        }
                        (Some(&src[k..e]), e)
                    } else {
                        (None, k)
                    };
                if matches!(next_id, Some("mut" | "ref")) {
                    return true;
                }
                if next_id.is_some() {
                    let colon = skip_ws_and_comments(b, after_id);
                    if b.get(colon) == Some(&b':') {
                        let ty_start = colon + 1;
                        let mut j = ty_start;
                        let (mut angle, mut paren, mut bracket, mut brace) = (0usize, 0usize, 0usize, 0usize);
                        let mut term = 0u8;
                        while j < b.len() {
                            j = skip_ws_and_comments(b, j);
                            if j >= b.len() {
                                break;
                            }
                            if let Some(end) = try_skip_raw_str(b, j) {
                                j = end;
                            } else if b[j] == b'"' {
                                j = skip_quoted_str(b, j);
                            } else if matches!(b[j], b'b' | b'c') && b.get(j + 1) == Some(&b'"') {
                                j = skip_quoted_str(b, j + 1);
                            } else if b[j] == b'b' && b.get(j + 1) == Some(&b'\'') {
                                j = skip_char_or_lifetime(src, j + 1);
                            } else if b[j] == b'\'' {
                                j = skip_char_or_lifetime(src, j);
                            } else {
                                match b[j] {
                                    b'<' => {
                                        angle += 1;
                                        j += 1;
                                    }
                                    b'>' => {
                                        angle = angle.saturating_sub(1);
                                        j += 1;
                                    }
                                    b'(' => {
                                        paren += 1;
                                        j += 1;
                                    }
                                    b')' => {
                                        paren = paren.saturating_sub(1);
                                        j += 1;
                                    }
                                    b'[' => {
                                        bracket += 1;
                                        j += 1;
                                    }
                                    b']' => {
                                        bracket = bracket.saturating_sub(1);
                                        j += 1;
                                    }
                                    b'{' => {
                                        brace += 1;
                                        j += 1;
                                    }
                                    b'}' => {
                                        brace = brace.saturating_sub(1);
                                        j += 1;
                                    }
                                    b'=' | b';' if angle == 0 && paren == 0 && bracket == 0 && brace == 0 => {
                                        term = b[j];
                                        break;
                                    }
                                    _ => j += 1,
                                }
                            }
                        }
                        // `extern { static X: T; }` (no `=`) or any non-primitive static type is conservatively stateful.
                        if term != b'=' || !is_provably_immutable_static_type(&src[ty_start..j]) {
                            return true;
                        }
                        i = j + 1;
                    }
                }
            }
        } else {
            after_dot = c == b'.';
            i += 1;
        }
    }
    false
}

/// Whether `job` must run serially on host 0 in invocation order: true for attribute proc-macros whose defining crate
/// declares (or conservatively may declare) mutable/interior-mutable static state.
#[inline]
fn is_serial_job(job: &PmJob, decls: &[(u32, PmDecl)], serial_crates: &[bool]) -> bool {
    job.attr.is_some()
        && decls
            .get(job.index as usize)
            .is_none_or(|&(pm_i, _)| serial_crates.get(pm_i as usize).copied().unwrap_or(true))
}

/// The most hosts a turn runs on: `CONCORDE_PM_HOSTS`, else up to 16 parallel hosts matching the machine's CPU thread
/// count so large proc-macro turns (e.g. 4,389 derives in Bevy) saturate all cores while the driver waits.
fn size() -> usize {
    match std::env::var("CONCORDE_PM_HOSTS").ok().and_then(|v| v.parse::<usize>().ok()) {
        Some(n) => n.max(1),
        None => concorde_cpu::Capabilities::global().cpu_threads.clamp(1, 16),
    }
}

/// Relative runtime multiplier for known heavy derive/attribute proc macros so they dispatch at `t = 0` (LPT).
fn macro_weight(name: &str) -> usize {
    match name {
        "Logos" => 32,
        "ShaderType" | "Reflect" | "FromBytes" | "IntoBytes" | "TryFromBytes" | "Pod" | "Deserialize" | "Serialize"
        | "Bundle" | "Component" | "TypeFoldable" | "TypeVisitable" | "TyEncodable" | "TyDecodable" | "HashStable"
        | "HashStable_Generic" | "Diagnostic" | "Subdiagnostic" | "LintDiagnostic" | "Lift" => 8,
        _ => 1,
    }
}

/// Estimated cost of a proc-macro job (`PmTok` is already a flat stream including all nested group tokens).
fn job_weight(job: &PmJob, decls: &[(u32, PmDecl)]) -> usize {
    let base = 64 + job.input.len() + job.attr.as_ref().map_or(0, Vec::len);
    let mult = decls.get(job.index as usize).map_or(1, |(_, d)| macro_weight(&d.name));
    base.saturating_mul(mult)
}

/// Number of hosts pre-spawned at `Hosts::start`: keeps small turns (`1..=4` invocations, e.g. unit tests and
/// single-macro crates) from spawning 16 OS processes while large turns lazily grow up to `size()` on demand.
fn initial_hosts(size: usize) -> usize {
    size.min(4)
}

impl Hosts {
    /// Starts the hosts of `exe` and waits for the first: up to `initial_hosts(size)` hosts warm up immediately on a
    /// background thread, and `expand_many` grows lazily up to `size` whenever a turn has more jobs.
    /// `env` is what `proc_macro::tracked::env_var` sees first (`--env-set`); `crates` holds per-crate Cargo envs.
    pub fn start(
        exe: &std::path::Path,
        env: &[(String, String)],
        crates: CrateEnvs,
        serial_crates: Vec<bool>,
    ) -> Result<Hosts, String> {
        let first = Host::spawn(exe)?;
        let (exe, env, size) = (exe.to_path_buf(), env.to_vec(), size());
        let mut h = Hosts {
            hosts: vec![first],
            ready: vec![false],
            arriving: None,
            planned: 1,
            exe,
            env,
            crates,
            serial_crates,
            size,
        };
        let warm = initial_hosts(size);
        if warm > 1 {
            h.grow(warm);
        }
        h.handshake(0)?;
        Ok(h)
    }

    /// `(proc-macro crate index, decl)` in the hosts' numbering.
    pub fn decls(&self) -> &[(u32, PmDecl)] {
        &self.hosts[0].decls
    }

    /// At least `n` hosts: the missing ones spawned on a thread of their own, handed over as each is made
    /// (`arrivals`); each lists its macros when it is up (`handshake`).
    fn grow(&mut self, n: usize) {
        if self.planned >= n {
            return;
        }
        // A spawner of an earlier turn is let finish first (its hosts keep their numbers).
        while self.arriving.is_some() {
            self.arrivals(Some(Duration::from_secs(60)));
        }
        let (tx, rx) = std::sync::mpsc::channel();
        let (exe, k) = (self.exe.clone(), n - self.hosts.len());
        let spawner = std::thread::Builder::new().name("proc-macro hosts".into()).spawn(move || {
            let t = Instant::now();
            let workers = k.min(6);
            if workers <= 1 {
                for _ in 0..k {
                    if tx.send(Host::spawn(&exe)).is_err() {
                        return;
                    }
                }
            } else {
                let next = std::sync::atomic::AtomicUsize::new(0);
                std::thread::scope(|s| {
                    for _ in 0..workers {
                        let tx = tx.clone();
                        let exe = &exe;
                        let next = &next;
                        s.spawn(move || {
                            while next.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < k {
                                if tx.send(Host::spawn(exe)).is_err() {
                                    return;
                                }
                            }
                        });
                    }
                });
            }
            if std::env::var_os("CONCORDE_PM_LOG").is_some() {
                eprintln!("[pm] {k} more hosts spawned in {:.3} ms", t.elapsed().as_secs_f64() * 1e3);
            }
        });
        if spawner.is_ok() {
            self.arriving = Some(rx);
            self.planned = n;
        }
    }

    /// The hosts that came (waiting up to `wait` for one when given); an error if one could not be started.
    fn arrivals(&mut self, wait: Option<Duration>) -> Option<String> {
        let rx = self.arriving.as_ref()?;
        let mut first = wait.map(|w| {
            rx.recv_timeout(w).map_err(|e| match e {
                std::sync::mpsc::RecvTimeoutError::Timeout => TryRecvError::Empty,
                std::sync::mpsc::RecvTimeoutError::Disconnected => TryRecvError::Disconnected,
            })
        });
        loop {
            match first.take().unwrap_or_else(|| rx.try_recv()) {
                Ok(Ok(h)) => {
                    self.hosts.push(h);
                    self.ready.push(false);
                }
                Ok(Err(e)) => {
                    self.arriving = None;
                    self.planned = self.hosts.len();
                    return Some(e);
                }
                Err(TryRecvError::Empty) => return None,
                Err(TryRecvError::Disconnected) => {
                    self.arriving = None;
                    let missing = self.planned > self.hosts.len();
                    self.planned = self.hosts.len();
                    return missing.then(|| "proc-macro hosts: could not start them all".into());
                }
            }
        }
    }

    /// Host `h`, just up: its list read (the same macros as the first's) and the environment sent.
    fn handshake(&mut self, h: usize) -> Result<(), String> {
        let (first, rest) = self.hosts.split_at_mut(h);
        let host = &mut rest[0];
        host.handshake(&self.env)?;
        if let Some(f) = first.first() {
            let same = host.decls.len() == f.decls.len()
                && host.decls.iter().zip(&f.decls).all(|(a, b)| a.0 == b.0 && a.1.name == b.1.name);
            if !same {
                return Err("the proc-macro hosts list other macros than the first".into());
            }
        }
        self.ready[h] = true;
        Ok(())
    }
}

impl Drop for Hosts {
    fn drop(&mut self) {
        if let Some(rx) = self.arriving.take() {
            while let Ok(r) = rx.try_recv() {
                if let Ok(h) = r {
                    self.hosts.push(h);
                }
            }
        }
        for h in &mut self.hosts {
            h.kill_now();
        }
    }
}

impl PmHost for Hosts {
    fn expand(
        &mut self,
        index: u32,
        g: [PmSpan; 3],
        attr: Option<&[PmTok]>,
        input: &[PmTok],
        cx: &mut dyn PmServices,
    ) -> Result<PmOut, String> {
        let c = self.crates.crate_for_span(g[1], cx);
        self.hosts[0].expand_with_env(c, self.crates.env_of(c), index, g, attr, input, cx)
    }

    fn expand_many(&mut self, jobs: &[PmJob], cx: &mut dyn PmServices) -> Vec<Result<PmOut, String>> {
        // Only attribute macros from stateful crates serialize on host 0; stateless attribute macros (e.g.
        // `tracing::instrument`), derives, and function-like macros run in parallel across all hosts.
        let mut parallel = 0usize;
        let job_crates: Vec<usize> = jobs
            .iter()
            .map(|j| {
                parallel += usize::from(!is_serial_job(j, &self.hosts[0].decls, &self.serial_crates));
                self.crates.crate_for_span(j.globals[1], cx)
            })
            .collect();
        let n = self.size.min(jobs.len()).min(1 + parallel);
        if n > 1 {
            self.grow(n);
            let n = n.min(self.planned);
            if n > 1 {
                let decls = &self.hosts[0].decls;
                return Turn::new(jobs, &job_crates, decls, &self.serial_crates, n).run(self, cx);
            }
        }
        jobs.iter()
            .zip(&job_crates)
            .map(|(j, &c)| {
                cx.set_node(j.node);
                self.hosts[0].expand_with_env(c, self.crates.env_of(c), j.index, j.globals, j.attr.as_deref(), &j.input, cx)
            })
            .collect()
    }
}

/// A host's invocation in flight.
struct Run {
    job: usize,
    deadline: Instant,
    t0: Instant,
}

/// One turn on `n` hosts using dynamic 1-at-a-time LPT (heaviest job first) work-stealing dispatch.
struct Turn<'a> {
    jobs: &'a [PmJob],
    /// Per job: crate index into `Hosts::crates`.
    job_crates: &'a [usize],
    /// Per job: true iff this job is a stateful attribute macro that must execute in invocation order on host 0.
    serial: Vec<bool>,
    /// Front holds stateful attribute macros in ascending invocation order (dispatched exclusively to host 0); back
    /// holds parallel jobs (stateless attributes, derives, bang macros) sorted ascending by weight so `pop_back`
    /// dispatches LPT-first across all hosts. `in_pending` lazily skips parallel jobs pulled early via `prefix` for
    /// `changes_state` deadlock-freedom.
    pending: VecDeque<usize>,
    in_pending: Vec<bool>,
    cur: Vec<Option<Run>>,
    /// Per host: a request that changes the compiler's state, waiting until every earlier job has its output.
    parked: Vec<Option<Vec<u8>>>,
    /// Per host: failed to start or died mid-turn (never dispatched to again).
    dead: Vec<bool>,
    /// Number of non-dead host slots (`0..n`).
    live: usize,
    res: Vec<Option<Result<PmOut, String>>>,
    /// Jobs `0..prefix` have their outputs.
    prefix: usize,
    log: bool,
    /// The invocations' time summed (`CONCORDE_PM_LOG`).
    busy: f64,
}

impl<'a> Turn<'a> {
    fn new(
        jobs: &'a [PmJob],
        job_crates: &'a [usize],
        decls: &[(u32, PmDecl)],
        serial_crates: &[bool],
        n: usize,
    ) -> Turn<'a> {
        let mut serial = Vec::with_capacity(jobs.len());
        let mut order: Vec<(usize, usize)> = Vec::with_capacity(jobs.len());
        let mut pending = VecDeque::with_capacity(jobs.len());
        for (j, job) in jobs.iter().enumerate() {
            let is_serial = is_serial_job(job, decls, serial_crates);
            serial.push(is_serial);
            if is_serial {
                pending.push_back(j);
            } else {
                order.push((job_weight(job, decls), j));
            }
        }
        // Ascending weight, tie-break descending index so `pop_back` yields heaviest-first, lowest-index tie-break.
        order.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| b.1.cmp(&a.1)));
        pending.extend(order.into_iter().map(|(_, j)| j));
        Turn {
            jobs,
            job_crates,
            serial,
            pending,
            in_pending: vec![true; jobs.len()],
            cur: (0..n).map(|_| None).collect(),
            parked: vec![None; n],
            dead: vec![false; n],
            live: n,
            res: (0..jobs.len()).map(|_| None).collect(),
            prefix: 0,
            log: std::env::var_os("CONCORDE_PM_LOG").is_some(),
            busy: 0.0,
        }
    }

    /// Removes stale parallel tombstones from the back of `pending` and reports whether any undispatched jobs remain.
    fn has_pending(&mut self) -> bool {
        while self.pending.back().is_some_and(|&j| !self.in_pending[j]) {
            self.pending.pop_back();
        }
        !self.pending.is_empty()
    }

    /// Pops the next job for idle host `h`: stateful attribute macros go exclusively to host 0 in invocation order;
    /// parallel jobs dispatch heaviest-first (LPT) across all hosts, pulling a parallel `self.prefix` early whenever
    /// any host is parked on `changes_state` or this is the last unbusy live host (guaranteeing deadlock-freedom).
    fn take_next(&mut self, h: usize) -> Option<usize> {
        let running = self.cur.iter().filter(|c| c.is_some()).count();
        let any_parked = self.parked.iter().any(Option::is_some);
        if self.prefix < self.jobs.len()
            && self.in_pending[self.prefix]
            && !self.serial[self.prefix]
            && (any_parked || running + 1 >= self.live)
        {
            self.in_pending[self.prefix] = false;
            return Some(self.prefix);
        }
        let j = if h == 0 && self.pending.front().is_some_and(|&j| self.serial[j]) {
            self.pending.pop_front()?
        } else if self.has_pending() && self.pending.back().is_some_and(|&j| !self.serial[j]) {
            self.pending.pop_back()?
        } else {
            return None;
        };
        self.in_pending[j] = false;
        Some(j)
    }

    fn advance_prefix(&mut self) {
        while self.prefix < self.jobs.len() && self.res[self.prefix].is_some() {
            self.prefix += 1;
        }
    }

    fn run(mut self, all: &mut Hosts, cx: &mut dyn PmServices) -> Vec<Result<PmOut, String>> {
        let n = self.cur.len();
        let t0 = Instant::now();
        let mut msg = Vec::with_capacity(64 << 10);
        // A host still starting is waited for as long as an invocation may take.
        let start_by = t0 + all.hosts[0].timeout();
        if let Some(e) = all.arrivals(None) {
            self.unstarted(all, n, &e);
        }
        for h in 0..n.min(all.hosts.len()) {
            if !self.dead[h] && all.ready[h] {
                self.next(h, &mut all.hosts[h], &all.crates);
            }
        }
        while self.prefix < self.jobs.len() {
            if let Some(e) = all.arrivals(None) {
                self.unstarted(all, n, &e);
            }
            let nh = n.min(all.hosts.len());
            if self.has_pending() {
                for h in 0..nh {
                    if !self.dead[h] && all.ready[h] && self.cur[h].is_none() {
                        self.next(h, &mut all.hosts[h], &all.crates);
                    }
                }
            }
            for h in 0..nh {
                if self.parked[h].is_some() && self.cur[h].as_ref().map(|r| r.job) == Some(self.prefix) {
                    let m = self.parked[h].take().unwrap();
                    self.answer(h, &mut all.hosts[h], &m, cx);
                }
            }
            let more = self.has_pending();
            let who: Vec<usize> = (0..nh)
                .filter(|&h| !self.dead[h] && ((self.cur[h].is_some() && self.parked[h].is_none()) || (!all.ready[h] && more)))
                .collect();
            let coming = more && all.hosts.len() < n && all.arriving.is_some();
            if who.is_empty() {
                if !coming {
                    if let Some(h) = (0..nh)
                        .filter(|&h| !self.dead[h] && self.parked[h].is_some())
                        .min_by_key(|&h| self.cur[h].as_ref().map_or(usize::MAX, |r| r.job))
                    {
                        let m = self.parked[h].take().unwrap();
                        self.answer(h, &mut all.hosts[h], &m, cx);
                        continue;
                    }
                    break;
                }
                if let Some(e) = all.arrivals(Some(start_by.saturating_duration_since(Instant::now()))) {
                    self.unstarted(all, n, &e);
                }
                continue;
            }
            let mut fds: Vec<libc::pollfd> =
                who.iter().map(|&h| libc::pollfd { fd: all.hosts[h].fd(), events: libc::POLLIN, revents: 0 }).collect();
            let deadline = |t: &Turn, h: usize| t.cur[h].as_ref().map_or(start_by, |r| r.deadline);
            let soonest = who.iter().map(|&h| deadline(&self, h)).min().unwrap();
            let mut wait = if who.iter().any(|&h| all.hosts[h].has_buffered()) {
                0
            } else {
                soonest.saturating_duration_since(Instant::now()).as_millis().min(i32::MAX as u128) as i32
            };
            if coming {
                // Hosts still to come: look for them every millisecond.
                wait = wait.min(1);
            }
            // SAFETY: `fds` are valid pollfds.
            let r = unsafe { libc::poll(fds.as_mut_ptr(), fds.len() as libc::nfds_t, wait) };
            if r < 0 {
                if std::io::Error::last_os_error().kind() == std::io::ErrorKind::Interrupted {
                    continue;
                }
                for &h in &who {
                    self.fail(h, "proc-macro hosts: poll failed".into());
                }
                continue;
            }
            for (k, &h) in who.iter().enumerate() {
                let late = deadline(&self, h) <= Instant::now();
                if fds[k].revents == 0 && !late && !all.hosts[h].has_buffered() {
                    continue;
                }
                if !all.ready[h] {
                    // Up (or late: the handshake reports the timeout).
                    match all.handshake(h) {
                        Ok(()) => {
                            if self.log {
                                let ms = t0.elapsed().as_secs_f64() * 1e3;
                                eprintln!("[pm] host {h} up after {ms:.3} ms of the turn");
                            }
                            self.next(h, &mut all.hosts[h], &all.crates);
                        }
                        Err(e) => {
                            self.mark_dead(h, &e);
                        }
                    }
                    continue;
                }
                let (hosts, crates) = (&mut all.hosts, &all.crates);
                // Readable (or late: `recv` reports the timeout and stops the host).
                let (j, deadline) = self.cur[h].as_ref().map(|r| (r.job, r.deadline)).unwrap();
                let name = hosts[h].name(self.jobs[j].index);
                let got = hosts[h].recv_into(&mut msg, deadline, &name).and_then(|()| Host::reply(&msg));
                match got {
                    Err(e) => self.fail(h, e),
                    Ok(Err(())) => {
                        if changes_state(msg.get(1).copied().unwrap_or(0)) && j != self.prefix {
                            self.parked[h] = Some(std::mem::replace(&mut msg, Vec::with_capacity(64 << 10)));
                        } else {
                            self.answer(h, &mut hosts[h], &msg, cx);
                        }
                    }
                    Ok(Ok(out)) => {
                        let run = self.cur[h].take().unwrap();
                        if self.log {
                            let ms = run.t0.elapsed().as_secs_f64() * 1e3;
                            self.busy += ms;
                            eprintln!("[pm] {name} (invocation {j} of {}) on host {h}: {ms:.3} ms", self.jobs.len());
                        }
                        self.res[j] = Some(Ok(out));
                        self.advance_prefix();
                        self.next(h, &mut hosts[h], crates);
                    }
                }
            }
            self.advance_prefix();
        }
        if self.log {
            let (ms, k) = (t0.elapsed().as_secs_f64() * 1e3, self.jobs.len());
            eprintln!("[pm] turn: {k} invocations on {n} hosts in {ms:.3} ms ({:.3} ms of invocations)", self.busy);
        }
        self.res.into_iter().map(|r| r.unwrap_or_else(|| Err("proc-macro host: no output".into()))).collect()
    }

    /// Sends host `h` its next dynamically-claimed LPT job (updating its per-crate Cargo env if the crate changed).
    fn next(&mut self, h: usize, host: &mut Host, crates: &CrateEnvs) {
        let Some(j) = self.take_next(h) else { return };
        let job = &self.jobs[j];
        let c = self.job_crates[j];
        let t0 = Instant::now();
        match host.send_job_with_env(c, crates.env_of(c), job.index, job.globals, job.attr.as_deref(), &job.input) {
            Ok(()) => {
                self.cur[h] = Some(Run { job: j, deadline: t0 + host.timeout(), t0 });
            }
            Err(e) => {
                self.res[j] = Some(Err(e.clone()));
                self.fail(h, e);
            }
        }
    }

    /// Answers host `h`'s request `m` for its job.
    fn answer(&mut self, h: usize, host: &mut Host, m: &[u8], cx: &mut dyn PmServices) {
        let j = self.cur[h].as_ref().map(|r| r.job).unwrap();
        cx.set_node(self.jobs[j].node);
        if let Err(e) = host.answer(m, cx) {
            self.fail(h, e);
        }
    }

    /// Marks host slot `h` dead so remaining live hosts continue pulling from the shared `pending` queue.
    fn mark_dead(&mut self, h: usize, e: &str) {
        if !std::mem::replace(&mut self.dead[h], true) {
            self.live = self.live.saturating_sub(1);
            if self.log {
                eprintln!("[pm] host {h} unavailable ({e}): remaining {live} hosts continue", live = self.live);
            }
        }
    }

    /// Marks any host slots `all` could not start as dead so live hosts take all remaining work.
    fn unstarted(&mut self, all: &mut Hosts, n: usize, e: &str) {
        for h in all.hosts.len()..n {
            self.mark_dead(h, e);
        }
    }

    /// Host `h` failed (`e`): fail its in-flight job, mark `h` dead, and if no live hosts remain fail pending jobs.
    fn fail(&mut self, h: usize, e: String) {
        self.parked[h] = None;
        if let Some(run) = self.cur[h].take() {
            self.res[run.job] = Some(Err(e.clone()));
        }
        self.mark_dead(h, &e);
        // A replacement process would have lost host 0's prior stateful attribute registrations.
        if h == 0 {
            while let Some(&j) = self.pending.front()
                && self.serial[j]
            {
                self.pending.pop_front();
                self.in_pending[j] = false;
                self.res[j] = Some(Err(e.clone()));
            }
        }
        if self.live == 0 {
            while let Some(j) = self.pending.pop_front() {
                if std::mem::replace(&mut self.in_pending[j], false) {
                    self.res[j] = Some(Err(e.clone()));
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::libs::Manifest;
    use concorde_expand::procmacro::PmSpanInfo;

    struct FakeServices {
        files: Vec<String>,
        parents: FxMap<u32, PmSpan>,
    }

    impl PmServices for FakeServices {
        fn lex(&mut self, _: &str, _: PmSpan) -> Result<Vec<PmTok>, String> {
            Ok(vec![])
        }
        fn literal(&mut self, _: &str) -> Result<(u8, u8, String, Option<String>), String> {
            Err("unused".into())
        }
        fn span_info(&mut self, s: PmSpan) -> PmSpanInfo {
            let p = self.files[s.file as usize].clone();
            PmSpanInfo { file: p.clone(), local: Some(p), ..Default::default() }
        }
        fn ident(&mut self, _: &str) -> Option<String> {
            None
        }
        fn span_parent(&mut self, s: PmSpan) -> Option<PmSpan> {
            self.parents.get(&s.ctx).copied()
        }
        fn expand_expr(&mut self, _: &[PmTok]) -> Option<Vec<PmTok>> {
            None
        }
    }

    #[test]
    fn resolves_per_crate_cargo_manifest_dir() {
        let tmp = std::env::temp_dir().join(format!("concorde-pm-env-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let (ws_root, app_dir, fallback_dir) = (tmp.join("ws"), tmp.join("ws/crates/bevy_app"), tmp.join("ext_crate"));
        for (dir, sub, pkg) in [(&ws_root, "src", "probe_b"), (&app_dir, "src", "bevy_app"), (&fallback_dir, "src/nested", "ext_crate")] {
            std::fs::create_dir_all(dir.join(sub)).unwrap();
            std::fs::write(dir.join("Cargo.toml"), format!("[package]\nname=\"{pkg}\"\n")).unwrap();
        }
        let (user_src, app_lib, app_sched, ext_file) = (
            ws_root.join("src/main.rs"), app_dir.join("src/lib.rs"), app_dir.join("src/main_schedule.rs"),
            fallback_dir.join("src/nested/mod.rs"),
        );
        for f in [&user_src, &app_lib, &app_sched, &ext_file] {
            std::fs::write(f, "").unwrap();
        }
        assert_eq!(find_cargo_manifest_dir(&ext_file).unwrap(), fallback_dir);

        let mut graph = Graph::default();
        graph.libs.push(Manifest {
            name: "bevy_app".into(),
            crate_type: "lib".into(),
            root: app_lib,
            env: vec![
                ("CARGO_MANIFEST_DIR".into(), app_dir.to_string_lossy().into_owned()),
                ("CARGO_PKG_NAME".into(), "bevy_app".into()),
                ("UNRELATED_ENV".into(), "ignored".into()),
            ],
            ..Default::default()
        });
        let cfg = Cfg { env_set: vec![("CARGO_MANIFEST_DIR".into(), ws_root.to_string_lossy().into_owned())], ..Default::default() };
        let mut envs = CrateEnvs::from_graph(&cfg, &user_src, &graph);
        let mut parents = FxMap::default();
        parents.insert(7, PmSpan { lo: 0, hi: 1, ctx: 0, file: 1 });
        let mut cx = FakeServices {
            files: [&user_src, &app_sched, &ext_file].map(|p| p.to_string_lossy().into_owned()).to_vec(),
            parents,
        };
        let sp = |ctx, file| PmSpan { lo: 0, hi: 1, ctx, file };
        let (i_user, i_app, i_macro_in_app, i_ext) = (
            envs.crate_for_span(sp(0, 0), &mut cx), envs.crate_for_span(sp(0, 1), &mut cx),
            envs.crate_for_span(sp(7, 2), &mut cx), envs.crate_for_span(sp(0, 2), &mut cx),
        );
        assert_ne!(i_user, i_app);
        assert_eq!(i_app, i_macro_in_app);
        let get = |idx: usize, key: &str| envs.env_of(idx).iter().find(|(k, _)| k == key).map(|(_, v)| v.as_str());
        assert_eq!(get(i_app, "CARGO_PKG_NAME"), Some("bevy_app"));
        assert_eq!(get(i_app, "CARGO_MANIFEST_DIR"), Some(app_dir.to_string_lossy().as_ref()));
        assert_eq!(get(i_app, "UNRELATED_ENV"), None);
        assert_eq!(get(i_user, "CARGO_MANIFEST_DIR"), Some(ws_root.to_string_lossy().as_ref()));
        assert_eq!(get(i_ext, "CARGO_MANIFEST_DIR"), Some(std::fs::canonicalize(&fallback_dir).unwrap().to_string_lossy().as_ref()));
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn dynamic_lpt_dispatches_logos_first_and_prevents_prefix_deadlock() {
        let decl = |index: u32, name: &str| {
            (0u32, PmDecl { name: name.into(), kind: 0, index, attrs: vec![] })
        };
        let decls = vec![decl(0, "Debug"), decl(1, "Reflect"), decl(2, "Logos")];
        let mk_job = |index: u32, n_toks: usize| PmJob {
            index,
            globals: [PmSpan::default(); 3],
            attr: None,
            input: vec![PmTok::default(); n_toks],
            node: 0,
        };
        // Job 0: tiny Debug, Job 1: medium Reflect, Job 2: big Logos, Job 3: small Debug.
        let jobs = vec![mk_job(0, 10), mk_job(1, 50), mk_job(2, 200), mk_job(3, 20)];
        let crates = vec![0; jobs.len()];
        let mut turn = Turn::new(&jobs, &crates, &decls, &[false], 3);
        let now = Instant::now();
        // Host 0 gets Logos (job 2) immediately at t = 0!
        let j0 = turn.take_next(0).unwrap();
        assert_eq!(j0, 2);
        turn.cur[0] = Some(Run { job: j0, deadline: now, t0: now });
        // Host 1 gets Reflect (job 1).
        let j1 = turn.take_next(1).unwrap();
        assert_eq!(j1, 1);
        turn.cur[1] = Some(Run { job: j1, deadline: now, t0: now });
        // Host 2 is the last live host (running + 1 == live == 3): must pull prefix (job 0) so `changes_state` cannot
        // deadlock even if jobs 2 and 1 both call `expand_expr`.
        let j2 = turn.take_next(2).unwrap();
        assert_eq!(j2, 0);
        turn.cur[2] = Some(Run { job: j2, deadline: now, t0: now });
        // Once a host finishes, it picks up the remaining job 3 (skipping tombstoned job 0).
        turn.cur[2] = None;
        assert_eq!(turn.take_next(2), Some(3));
        assert_eq!(turn.take_next(2), None);
        assert!(!turn.has_pending());
    }

    #[test]
    fn attribute_registration_precedes_dispatch_even_with_a_parked_worker() {
        let job = |attr, n| PmJob {
            index: 0,
            globals: [PmSpan::default(); 3],
            attr,
            input: vec![PmTok::default(); n],
            node: 0,
        };
        let jobs = [job(Some(vec![]), 1), job(Some(vec![]), 40), job(None, 10)];
        // Empty decls conservatively serializes attribute macros on host 0.
        let mut turn = Turn::new(&jobs, &[0, 0, 0], &[], &[], 3);
        assert_eq!(turn.take_next(0), Some(0));
        assert_eq!(turn.take_next(1), Some(2));
        // First registration done; later job awaits expand_expr. Idle worker must skip normally preferred prefix attr.
        turn.prefix = 1;
        turn.parked[1] = Some(vec![]);
        assert_eq!(turn.take_next(2), None);
        assert_eq!(turn.take_next(0), Some(1));
        assert!(!turn.has_pending());
    }

    #[test]
    fn stateless_attributes_run_parallel_while_stateful_attributes_serialize_on_host_zero() {
        // Crate 0: stateless attribute macro (e.g. `instrument`). Crate 1: stateful attribute macro (e.g. `register`).
        let decls = vec![
            (0u32, PmDecl { name: "instrument".into(), kind: 1, index: 0, attrs: vec![] }),
            (1u32, PmDecl { name: "register".into(), kind: 1, index: 1, attrs: vec![] }),
        ];
        let serial_crates = [false, true];
        let attr_job = |index: u32, n: usize| PmJob {
            index,
            globals: [PmSpan::default(); 3],
            attr: Some(vec![]),
            input: vec![PmTok::default(); n],
            node: 0,
        };
        // Jobs 0 & 2: stateless attrs (weights 10 & 100). Jobs 1 & 3: stateful attrs (must run on host 0 in order).
        let jobs = [attr_job(0, 10), attr_job(1, 5), attr_job(0, 100), attr_job(1, 50)];
        let mut turn = Turn::new(&jobs, &[0; 4], &decls, &serial_crates, 3);
        // Host 0 drains stateful job 1 first; workers 1 & 2 run stateless attribute jobs 2 (heaviest) & 0 in parallel!
        assert_eq!(turn.take_next(0), Some(1));
        assert_eq!(turn.take_next(1), Some(2));
        assert_eq!(turn.take_next(2), Some(0));
        // Worker 1 finishes and cannot steal stateful job 3; only host 0 may run job 3.
        assert_eq!(turn.take_next(1), None);
        assert_eq!(turn.take_next(0), Some(3));
        assert!(!turn.has_pending());
    }

    #[test]
    fn detects_mutable_static_state_without_false_positives() {
        // Stateless attribute macro (like `tracing_attributes::instrument`): `'static` lifetimes, immutable tables,
        // `quote!`-emitted statics, comments/strings mentioning Mutex/lazy_static, and `#[cfg(test)]` statics.
        let stateless = r##"
            // static mut FAKE: usize = 0; lazy_static! { static ref X: Mutex<()> = ...; }
            /* thread_local! { static Y: RefCell<u32> = ...; } */
            const DOC: &'static str = "static FOO: AtomicBool = AtomicBool::new(false);";
            const RAW: &str = r#"lazy_static! { static ref BAR: Mutex<u32> = Mutex::new(0); }"#;
            static IMMUT_STR: &'static str = "ok";
            static IMMUT_TABLE: &'static [(&'static str, usize)] = &[("a", 1)];
            static IMMUT_OPT: core::option::Option<&'static str> = None;
            #[proc_macro_attribute]
            pub fn instrument(_attr: TokenStream, item: TokenStream) -> TokenStream {
                let _ = quote! {
                    static DEFAULT_VALUE: ::std::sync::OnceLock<String> = ::std::sync::OnceLock::new();
                };
                item
            }
            #[cfg(test)]
            mod tests {
                static TEST_ONLY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            }
        "##;
        assert!(!src_has_mutable_static(stateless));

        // Stateful cases: Clori `register.rs` (`AtomicBool`), `enum_dispatch` (`lazy_static!`), `static mut`,
        // `OnceLock`/`LazyLock`, `thread_local!`, custom wrapper struct, and `extern static`.
        assert!(src_has_mutable_static("static REGISTERED: AtomicBool = AtomicBool::new(false);"));
        assert!(src_has_mutable_static("lazy_static! { static ref TRAIT_DEFS: Mutex<Vec<u8>> = Mutex::new(vec![]); }"));
        assert!(src_has_mutable_static("static mut COUNT: usize = 0;"));
        assert!(src_has_mutable_static("fn f() { static CACHE: std::sync::OnceLock<String> = OnceLock::new(); }"));
        assert!(src_has_mutable_static("std::thread_local! { static CELL: RefCell<u32> = RefCell::new(0); }"));
        assert!(src_has_mutable_static("static REG: MyCustomRegistry = MyCustomRegistry::new();"));
        assert!(src_has_mutable_static("extern \"C\" { static EXT_FLAG: usize; }"));
    }

    #[test]
    fn initial_hosts_caps_eager_prewarm_at_four() {
        assert_eq!(initial_hosts(1), 1);
        assert_eq!(initial_hosts(2), 2);
        assert_eq!(initial_hosts(4), 4);
        assert_eq!(initial_hosts(8), 4);
        assert_eq!(initial_hosts(16), 4);
    }
}
