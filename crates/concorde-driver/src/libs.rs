//! Library crates compiled from source in the final build (docs/ARCHITECTURE.md, "Several crates").
//!
//! `concorde build lib.rs --crate-type lib` compiles nothing: it writes a small manifest (`lib<name>.rlib` in
//! `--out-dir`, or the `-o` path) that names the crate's root source, its name, edition, cfgs, overflow checks,
//! `--extern`s, search directories, compile-time environment and native libraries. A later `concorde build main.rs`
//! given `--extern name=PATH` (a manifest, or a `.rs` source taken with the main crate's settings) or `-L DIR` (where
//! `extern crate name;`, in any file of the crate, finds `libname.rlib`) reads the manifests, follows their own externs, and compiles every crate
//! from source in its one process, as it compiles the std graph. Nothing compiled is kept between runs. A library's
//! `env!` reads the environment its own build saw (recorded in the manifest), as rustc's does.

use crate::pipeline::Cfg;
use concorde_cpu::FxMap;
use std::path::{Path, PathBuf};

/// The first line of a manifest.
pub const MAGIC: &str = "concorde-lib 1";

/// The crates of the sysroot an `extern crate` may name: never looked up in `-L` directories.
const SYSROOT: &[&str] =
    &["alloc", "compiler_builtins", "core", "libc", "panic_abort", "panic_unwind", "proc_macro", "std", "test"];

/// Whether `root` (a library's root source) is in Cargo's registry cache (`$CARGO_HOME/registry/src/..`): a published
/// crate, which compiles with rustc.
pub fn in_registry(root: &Path) -> bool {
    let mut prev_registry = false;
    for c in root.components() {
        if let std::path::Component::Normal(s) = c {
            if prev_registry && s == "src" {
                return true;
            }
            prev_registry = s == "registry";
        } else {
            prev_registry = false;
        }
    }
    false
}

/// One library crate as its manifest describes it.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Manifest {
    pub name: String,
    /// `--crate-type` (`lib`, `rlib`, `dylib`, ...): every library type is compiled into the program the same way.
    pub crate_type: String,
    pub edition: u16,
    /// The root source file (absolute), and as it was named on the library's command line (`file!`, panic locations).
    pub root: PathBuf,
    pub given: String,
    /// The crate's cfgs beyond the target's: `--cfg`s, `debug_assertions`, `overflow_checks`, `ub_checks`.
    pub cfgs: Vec<String>,
    /// `-C overflow-checks` of the library: its arithmetic checks for overflow.
    pub overflow_checks: bool,
    /// `--extern name[=path]` (path absolute) and `-L` directories (absolute), for its own dependencies.
    pub externs: Vec<(String, Option<String>)>,
    pub search: Vec<String>,
    /// What `env!` and `option_env!` read in this crate: the environment of its own build (Cargo sets `CARGO_*` and
    /// `OUT_DIR` per crate; compiletest's `rustc-env` sets an aux crate's) and its `--env-set`s, not the environment of
    /// the program's build.
    pub env: Vec<(String, String)>,
    /// `-l` native libraries the program links because of this crate.
    pub link: Vec<String>,
    /// `-L framework=DIR` / `-F DIR` framework search directories (absolute).
    pub framework_search: Vec<String>,
    /// `-l framework=NAME` macOS frameworks the program links because of this crate.
    pub frameworks: Vec<String>,
    /// `-C metadata` values: the crate's disambiguator in symbols (`disambiguator`).
    pub metadata: Vec<String>,
    /// Target triple this library manifest was recorded for (`None` for legacy manifests -> host).
    pub target: Option<String>,
    /// Pre-scanned `(extern crate test, extern crate proc_macro)` flags from the crate root so `pipeline::front_options`
    /// never re-reads hundreds of library root `.rs` files from disk (`None` falls back to reading `root` once).
    pub sysroot_externs: Option<(bool, bool)>,
    /// Pre-scanned minimal stdlib tier (`CoreOnly` / `CoreAlloc` / `FullStd`) for `FTLC #8` tiered `STD_GRAPH`
    /// (`None` on legacy manifests -> conservatively `FullStd`).
    pub std_tier: Option<concorde_load::StdTier>,
}

/// The disambiguator of a crate named `name` built with `-C metadata` values `metadata` (rustc's `StableCrateId` plays
/// this part): 0 (none, as for the std graph's crates) without any, else a 64-bit hash of the name and the values, never 0.
pub fn disambiguator(name: &str, metadata: &[String]) -> u64 {
    if metadata.is_empty() {
        return 0;
    }
    let mut v: Vec<&str> = metadata.iter().map(String::as_str).collect();
    v.sort_unstable();
    v.dedup();
    // FNV-1a: stable across builds and platforms.
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for part in std::iter::once(name).chain(v) {
        for b in part.bytes().chain([0xff]) {
            h ^= b as u64;
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
    }
    h.max(1)
}

fn abs(p: &str) -> String {
    abs_with_cwd(p, None)
}

fn abs_with_cwd(p: &str, cwd: Option<&Path>) -> String {
    if p.starts_with('/') && !p.ends_with('/') && !p.contains("/.") && !p.contains("//") {
        return p.to_string();
    }
    if let Some(base) = cwd
        && !p.starts_with('/')
        && !p.is_empty()
        && !p.starts_with("./")
        && !p.starts_with("../")
        && !p.contains("/.")
        && !p.contains("//")
        && !p.ends_with('/')
    {
        return base.join(p).to_string_lossy().into_owned();
    }
    std::path::absolute(p).map_or_else(|_| p.to_string(), |a| a.to_string_lossy().into_owned())
}

impl Manifest {
    pub fn to_text(&self) -> String {
        use std::fmt::Write as _;
        fn line(s: &mut String, k: &str, v: &str) {
            s.push_str(k);
            s.push('\t');
            s.push_str(v);
            s.push('\n');
        }
        let mut s = String::with_capacity(8192);
        s.push_str(MAGIC);
        s.push('\n');
        line(&mut s, "name", &self.name);
        line(&mut s, "type", &self.crate_type);
        let _ = writeln!(s, "edition\t{}", self.edition);
        line(&mut s, "root", &self.root.to_string_lossy());
        line(&mut s, "given", &self.given);
        line(&mut s, "overflow-checks", if self.overflow_checks { "1" } else { "0" });
        for (k, vs) in [
            ("cfg", &self.cfgs),
            ("search", &self.search),
            ("link", &self.link),
            ("framework-search", &self.framework_search),
            ("framework", &self.frameworks),
            ("metadata", &self.metadata),
        ] {
            for v in vs {
                line(&mut s, k, v);
            }
        }
        for (n, p) in &self.externs {
            let _ = match p {
                Some(p) => writeln!(s, "extern\t{n}={p}"),
                None => writeln!(s, "extern\t{n}"),
            };
        }
        for (k, v) in &self.env {
            let _ = writeln!(s, "env\t{k}={v}");
        }
        if let Some(t) = &self.target {
            line(&mut s, "target", t);
        }
        if let Some((t, pm)) = self.sysroot_externs {
            line(&mut s, "sysroot-externs", match (t, pm) { (false, false) => "0", (true, false) => "t", (false, true) => "p", (true, true) => "tp" });
        }
        if let Some(tier) = self.std_tier {
            line(&mut s, "std-tier", tier.tag());
        }
        s
    }

    pub fn parse(text: &str) -> Result<Manifest, String> {
        let mut lines = text.lines();
        if lines.next() != Some(MAGIC) {
            return Err("not a concorde library manifest".into());
        }
        let mut m = Manifest {
            cfgs: Vec::with_capacity(16),
            externs: Vec::with_capacity(8),
            search: Vec::with_capacity(2),
            env: Vec::with_capacity(64),
            ..Default::default()
        };
        for l in lines {
            let Some((k, v)) = l.split_once('\t') else { continue };
            match k {
                "name" => m.name = v.into(),
                "type" => m.crate_type = v.into(),
                "edition" => m.edition = v.parse().map_err(|_| format!("bad edition `{v}`"))?,
                "root" => m.root = v.into(),
                "given" => m.given = v.into(),
                "overflow-checks" => m.overflow_checks = v == "1",
                "cfg" => m.cfgs.push(v.into()),
                "extern" => m.externs.push(match v.split_once('=') {
                    Some((n, p)) => (n.into(), Some(p.into())),
                    None => (v.into(), None),
                }),
                "search" => m.search.push(v.into()),
                "env" => {
                    if let Some((a, b)) = v.split_once('=') {
                        m.env.push((a.into(), b.into()));
                    }
                }
                "link" => m.link.push(v.into()),
                "framework-search" => m.framework_search.push(v.into()),
                "framework" => m.frameworks.push(v.into()),
                "metadata" => m.metadata.push(v.into()),
                "target" => m.target = Some(v.into()),
                "sysroot-externs" => m.sysroot_externs = Some((v.contains('t'), v.contains('p'))),
                "std-tier" => {
                    m.std_tier = match v {
                        "core" => Some(concorde_load::StdTier::CoreOnly),
                        "alloc" => Some(concorde_load::StdTier::CoreAlloc),
                        "std" => Some(concorde_load::StdTier::FullStd),
                        _ => None,
                    };
                }
                _ => {}
            }
        }
        if m.name.is_empty() || m.root.as_os_str().is_empty() {
            return Err("manifest without a name or root".into());
        }
        Ok(m)
    }
}

/// The value of `#![name = "value"]` in `src` (an inner attribute; any whitespace).
fn inner_attr(src: &str, name: &str) -> Option<String> {
    let mut rest = src;
    while let Some(i) = rest.find("#!") {
        let after = rest[i + 2..].trim_start();
        rest = &rest[i + 2..];
        let Some(a) = after.strip_prefix('[') else { continue };
        let Some(a) = a.trim_start().strip_prefix(name) else { continue };
        let Some(a) = a.trim_start().strip_prefix('=') else { continue };
        let Some(a) = a.trim_start().strip_prefix('"') else { continue };
        return a.split('"').next().map(str::to_string);
    }
    None
}

/// The crate name rustc gives `file`: `--crate-name`, else `#![crate_name = ".."]`, else the file stem with `-` as `_`.
pub fn crate_name(file: &Path, src: &str, given: Option<&str>) -> String {
    given
        .map(str::to_string)
        .or_else(|| inner_attr(src, "crate_name"))
        .unwrap_or_else(|| file.file_stem().map_or("main".into(), |s| s.to_string_lossy().replace('-', "_")))
}

/// The crate type: `--crate-type`, else `#![crate_type = ".."]`, else `bin`.
pub fn crate_type(src: &str, given: Option<&str>) -> String {
    given.map(str::to_string).or_else(|| inner_attr(src, "crate_type")).unwrap_or_else(|| "bin".into())
}

/// The names of `extern crate NAME` items in `src` (by words: comments and dead code included, which only loads a
/// crate the program does not use).
pub fn extern_crates(src: &str) -> Vec<String> {
    let mut v: Vec<String> = vec![];
    if !src.contains("extern") || !src.contains("crate") {
        return v;
    }
    let is_word = |c: char| c.is_alphanumeric() || c == '_';
    let mut pos = 0;
    while let Some(off) = src[pos..].find("extern") {
        let at = pos + off;
        let end = at + "extern".len();
        pos = end;
        if src[..at].chars().next_back().is_some_and(is_word) || src[end..].chars().next().is_some_and(is_word) {
            continue;
        }
        let mut words = src[end..].split(|c: char| !is_word(c)).filter(|w| !w.is_empty());
        if words.next() == Some("crate")
            && let Some(w) = words.next()
            && w != "self"
            && !v.iter().any(|x| x == w)
        {
            v.push(w.to_string());
        }
    }
    v
}

/// Comment-, string-, and `#[cfg(...)]`-aware scan for active `extern crate test` / `extern crate proc_macro` items
/// under `(cfgs, target)`: skips comments, doc-tests, string/raw-string literals, and entire items/blocks guarded by a
/// `#[cfg(...)]` predicate that provably evaluates to `false` (e.g. `#[cfg(test)] extern crate test;` or
/// `#[cfg(test)] mod tests { extern crate test; }` on non-`--test` builds).
pub fn sysroot_extern_flags_active(src: &str, cfgs: &[String], target: concorde_load::TargetSpec) -> (bool, bool) {
    if !src.contains("extern") || !src.contains("crate") {
        return (false, false);
    }
    let b = src.as_bytes();
    let n = b.len();
    let is_ident = |c: u8| c.is_ascii_alphanumeric() || c == b'_';
    let skip_ws_comments = |mut i: usize| -> usize {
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
    };
    let skip_str_or_raw = |i: usize| -> Option<usize> {
        let mut j = i;
        if b[j] == b'"' {
            j += 1;
            while j < n {
                if b[j] == b'\\' {
                    j += 2;
                } else if b[j] == b'"' {
                    return Some(j + 1);
                } else {
                    j += 1;
                }
            }
            return Some(n);
        }
        // `b"..."`, `c"..."`, `r#"..."#`, `br#"..."#`, `cr#"..."#`.
        let prev_ident = i > 0 && is_ident(b[i - 1]);
        if prev_ident {
            return None;
        }
        if matches!(b[j], b'b' | b'c') && j + 1 < n {
            if b[j + 1] == b'"' {
                j += 2;
                while j < n {
                    if b[j] == b'\\' {
                        j += 2;
                    } else if b[j] == b'"' {
                        return Some(j + 1);
                    } else {
                        j += 1;
                    }
                }
                return Some(n);
            }
            if b[j + 1] == b'r' {
                j += 1;
            } else {
                return None;
            }
        }
        if b[j] == b'r' {
            let mut k = j + 1;
            let mut hashes = 0usize;
            while k < n && b[k] == b'#' {
                hashes += 1;
                k += 1;
            }
            if k < n && b[k] == b'"' {
                k += 1;
                while k < n {
                    if b[k] == b'"' {
                        let mut h = 0usize;
                        let mut m = k + 1;
                        while h < hashes && m < n && b[m] == b'#' {
                            h += 1;
                            m += 1;
                        }
                        if h == hashes {
                            return Some(m);
                        }
                    }
                    k += 1;
                }
                return Some(n);
            }
        }
        None
    };
    let skip_char_lit = |i: usize| -> Option<usize> {
        if b[i] != b'\'' {
            return None;
        }
        if i + 2 < n && b[i + 1] == b'\\' {
            let mut k = i + 3;
            while k < n && k <= i + 12 && b[k] != b'\'' && b[k] != b'\n' {
                k += 1;
            }
            if k < n && b[k] == b'\'' {
                return Some(k + 1);
            }
        } else if i + 1 < n && b[i + 1] != b'\'' && b[i + 1] != b'\n' {
            let ch_len = src[i + 1..].chars().next().map_or(1, char::len_utf8);
            if b.get(i + 1 + ch_len) == Some(&b'\'') {
                return Some(i + 2 + ch_len);
            }
        }
        None
    };
    let match_delim = |open: usize, open_b: u8, close_b: u8| -> usize {
        let mut i = open + 1;
        let mut depth = 1usize;
        while i < n && depth > 0 {
            let ws = skip_ws_comments(i);
            if ws >= n {
                return n;
            }
            i = ws;
            if let Some(end) = skip_str_or_raw(i).or_else(|| skip_char_lit(i)) {
                i = end;
                continue;
            }
            if b[i] == open_b {
                depth += 1;
            } else if b[i] == close_b {
                depth -= 1;
            }
            i += 1;
        }
        i
    };
    let skip_disabled_item = |mut i: usize| -> usize {
        // Skip chained outer attributes (`#[...]`) and the item body up to its terminating `;` or `{ ... }`.
        loop {
            i = skip_ws_comments(i);
            if i >= n {
                return n;
            }
            if b[i] == b'#' && b.get(i + 1) == Some(&b'[') {
                i = match_delim(i + 1, b'[', b']');
                continue;
            }
            break;
        }
        while i < n {
            let ws = skip_ws_comments(i);
            if ws >= n {
                return n;
            }
            i = ws;
            if let Some(end) = skip_str_or_raw(i).or_else(|| skip_char_lit(i)) {
                i = end;
                continue;
            }
            match b[i] {
                b'(' => i = match_delim(i, b'(', b')'),
                b'[' => i = match_delim(i, b'[', b']'),
                b'{' => return match_delim(i, b'{', b'}'),
                b';' => return i + 1,
                b'}' => return i,
                _ => i += 1,
            }
        }
        n
    };

    let (mut has_test, mut has_pm) = (false, false);
    let mut i = 0usize;
    while i < n {
        i = skip_ws_comments(i);
        if i >= n {
            break;
        }
        if let Some(end) = skip_str_or_raw(i).or_else(|| skip_char_lit(i)) {
            i = end;
            continue;
        }
        if b[i] == b'#' && b.get(i + 1) == Some(&b'[') {
            let close = match_delim(i + 1, b'[', b']');
            let inner = src.get(i + 2..close.saturating_sub(1)).unwrap_or("").trim();
            if let Some(rest) = inner.strip_prefix("cfg")
                && let Some(pred) = rest.trim_start().strip_prefix('(').and_then(|s| s.strip_suffix(')'))
                && crate::cfgtext::eval_cfg(pred, cfgs, target) == Some(false)
            {
                i = skip_disabled_item(close);
                continue;
            }
            i = close;
            continue;
        }
        if b[i] == b'#' && b.get(i + 1) == Some(&b'!') && b.get(i + 2) == Some(&b'[') {
            i = match_delim(i + 2, b'[', b']');
            continue;
        }
        if b[i].is_ascii_alphabetic() || b[i] == b'_' {
            let start = i;
            i += 1;
            while i < n && is_ident(b[i]) {
                i += 1;
            }
            if &b[start..i] == b"extern" {
                let j = skip_ws_comments(i);
                if b.get(j..j + 5) == Some(b"crate") && !b.get(j + 5).copied().is_some_and(is_ident) {
                    let k = skip_ws_comments(j + 5);
                    let mut end = k;
                    while end < n && is_ident(b[end]) {
                        end += 1;
                    }
                    match &b[k..end] {
                        b"test" => has_test = true,
                        b"proc_macro" => has_pm = true,
                        _ => {}
                    }
                    if has_test && has_pm {
                        return (true, true);
                    }
                    i = end;
                }
            }
            continue;
        }
        i += 1;
    }
    (has_test, has_pm)
}

/// Whether environment variable `k` is a Cargo/rustc build variable safe to persist in a `concorde-lib 1` manifest
/// (filtering out unrelated host secrets/tokens such as `AWS_*`, `GITHUB_TOKEN`, `SSH_*`, etc.).
pub(crate) fn is_build_env_var(k: &str) -> bool {
    k.starts_with("CARGO_")
        || k.starts_with("RUSTC")
        || k.starts_with("DEP_")
        || k.starts_with("CFG_")
        || matches!(k, "OUT_DIR" | "OPT_LEVEL" | "TARGET" | "HOST" | "PROFILE" | "DEBUG" | "NUM_JOBS" | "RUSTFLAGS")
}

/// Environment variable names referenced via `env!("KEY")` or `option_env!("KEY")` in `src`.
pub(crate) fn scan_env_macros(src: &str, out: &mut Vec<String>) {
    if !src.contains("env!") {
        return;
    }
    let is_ident = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
    let bytes = src.as_bytes();
    let mut pos = 0;
    while let Some(off) = src[pos..].find("env!") {
        let at = pos + off;
        pos = at + 4;
        let ok_prefix = if at == 0 || !is_ident(bytes[at - 1]) {
            true
        } else if let Some(opt) = at.checked_sub("option_".len())
            && src[opt..at] == *"option_"
            && (opt == 0 || !is_ident(bytes[opt - 1]))
        {
            true
        } else {
            false
        };
        if !ok_prefix {
            continue;
        }
        let rest = src[pos..].trim_start();
        let Some(first) = rest.as_bytes().first().copied() else { continue };
        if !matches!(first, b'(' | b'[' | b'{') {
            continue;
        }
        let after = rest[1..].trim_start();
        let key = if let Some(s) = after.strip_prefix('"') {
            let mut end = 0;
            let sb = s.as_bytes();
            while end < sb.len() && sb[end] != b'"' {
                end += if sb[end] == b'\\' { 2 } else { 1 };
            }
            (end < sb.len()).then(|| &s[..end])
        } else if let Some(s) = after.strip_prefix('r') {
            let hashes = s.bytes().take_while(|&b| b == b'#').count();
            if s.as_bytes().get(hashes) == Some(&b'"') {
                let body = &s[hashes + 1..];
                let close = format!("\"{}", "#".repeat(hashes));
                body.find(&close).map(|end| &body[..end])
            } else {
                None
            }
        } else {
            None
        };
        if let Some(k) = key
            && !k.is_empty()
            && !k.contains(['\n', '\r', '\t', '='])
            && !out.iter().any(|x| x == k)
        {
            out.push(k.to_string());
        }
    }
}

/// Extracts active Cargo feature names (`feature=foo` or `feature="foo"`) from normalized `Cfg::user_cfgs()`.
pub(crate) fn features_of_cfgs(cfgs: &[String]) -> Vec<String> {
    let mut out = Vec::new();
    for c in cfgs {
        if let Some(rest) = c.strip_prefix("feature=") {
            let feat = rest.trim().trim_matches('"');
            if !feat.is_empty() && !out.iter().any(|x| x == feat) {
                out.push(feat.to_string());
            }
        }
    }
    out
}

/// Scans `root` + submodules (skipping `modwalk` completely when `root` has no `mod`/`include!` items) to collect
/// custom `env!`/`option_env!` keys and the crate's minimal [`concorde_load::StdTier`].
fn crate_env_and_tier(
    root: &Path,
    src: &str,
    include_tests: bool,
    features: &[String],
    cfgs: &[String],
) -> (Vec<String>, concorde_load::StdTier) {
    use concorde_load::StdTier;
    let root_tier = concorde_load::detect_crate_std_tier(src.as_bytes(), [], features, cfgs);
    if !crate::modwalk::has_submodules_or_includes(src) {
        let mut out = Vec::new();
        scan_env_macros(src, &mut out);
        return (out, root_tier);
    }
    let check_sub_tier = root_tier != StdTier::FullStd;
    let (_, _, per_file) = crate::modwalk::walk_crate_stream_par(root, src, include_tests, |path, text| {
        let mut v = Vec::new();
        scan_env_macros(text, &mut v);
        let t = if check_sub_tier && path != root {
            concorde_load::detect_crate_std_tier(b"#![no_std]\n", [text.as_bytes()], features, cfgs)
        } else {
            StdTier::CoreOnly
        };
        (v, t)
    });
    let mut out = Vec::new();
    let mut tier = root_tier;
    for (v, t) in per_file {
        tier = tier.max(t);
        for k in v {
            if !out.iter().any(|x| x == &k) {
                out.push(k);
            }
        }
    }
    (out, tier)
}

fn build_manifest_with_env(
    cfg: &Cfg,
    ty: &str,
    root: &Path,
    src: &str,
    extra_env: &[String],
    std_tier: concorde_load::StdTier,
) -> Manifest {
    let name = crate_name(root, src, cfg.crate_name.as_deref());
    let mut env: Vec<(String, String)> = Vec::with_capacity(cfg.env_set.len() + extra_env.len() + 32);
    env.extend(cfg.env_set.iter().cloned());
    let n_set = env.len();
    for (ko, vo) in std::env::vars_os() {
        let Some(k) = ko.to_str() else { continue };
        if (is_build_env_var(k) || extra_env.iter().any(|x| x == k)) && !env[..n_set].iter().any(|e| e.0 == k) {
            if let Ok(v) = vo.into_string() {
                env.push((k.to_string(), v));
            }
        }
    }
    env.sort_unstable();
    // Resolve `current_dir()` once per manifest instead of calling `getcwd()` per `--extern` / `-L` path.
    let needs_cwd = cfg.externs.iter().any(|(_, p)| p.as_deref().is_some_and(|s| !s.starts_with('/')))
        || cfg.lib_dirs.iter().any(|d| !d.starts_with('/'))
        || cfg.framework_dirs.iter().any(|d| !d.starts_with('/'));
    let cwd = needs_cwd.then(|| std::env::current_dir().ok()).flatten();
    let cwd_ref = cwd.as_deref();
    let user_cfgs = cfg.user_cfgs();
    let sysroot_externs = Some(sysroot_extern_flags_active(src, &user_cfgs, cfg.target));
    Manifest {
        name,
        crate_type: ty.to_string(),
        edition: cfg.edition,
        root: root.to_path_buf(),
        given: cfg.shown_path(&cfg.file),
        cfgs: user_cfgs,
        overflow_checks: cfg.overflow_checks,
        externs: cfg.externs.iter().map(|(n, p)| (n.clone(), p.as_deref().map(|s| abs_with_cwd(s, cwd_ref)))).collect(),
        search: cfg.lib_dirs.iter().map(|d| abs_with_cwd(d, cwd_ref)).collect(),
        env,
        link: cfg.libs.clone(),
        framework_search: cfg.framework_dirs.iter().map(|d| abs_with_cwd(d, cwd_ref)).collect(),
        frameworks: cfg.frameworks.clone(),
        metadata: cfg.metadata.clone(),
        target: Some(cfg.target.triple.to_string()),
        sysroot_externs,
        std_tier: Some(std_tier),
    }
}

/// The library step: the manifest of `cfg.file` as a crate of type `ty`, written to `cfg.out`.
pub fn write_manifest(cfg: &Cfg, ty: &str) -> Result<(), String> {
    let m = manifest_of(cfg, ty)?;
    let out = if cfg.out.is_empty() {
        let dir = Path::new(cfg.out_dir.as_deref().unwrap_or("."));
        if cfg.out_dir.is_some() {
            std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        }
        dir.join(format!("lib{}.rlib", m.name))
    } else {
        PathBuf::from(&cfg.out)
    };
    std::fs::write(&out, m.to_text()).map_err(|e| format!("{}: {e}", out.display()))
}

/// The manifest of `cfg.file` as a crate of type `ty`: its settings, and the build environment of this process.
pub fn manifest_of(cfg: &Cfg, ty: &str) -> Result<Manifest, String> {
    let root = std::fs::canonicalize(&cfg.file).map_err(|e| format!("{}: {e}", cfg.file))?;
    let src = std::fs::read_to_string(&root).map_err(|e| format!("{}: {e}", cfg.file))?;
    manifest_of_src(cfg, ty, &root, &src)
}

/// Like `manifest_of`, reusing already-read root source text `src` (avoids reading `lib.rs` twice in `rustc.rs`).
pub fn manifest_of_src(cfg: &Cfg, ty: &str, root: &Path, src: &str) -> Result<Manifest, String> {
    let include_tests = cfg.cfgs.iter().any(|c| c == "test");
    let user_cfgs = cfg.user_cfgs();
    let features = features_of_cfgs(&user_cfgs);
    let (extra_env, std_tier) = crate_env_and_tier(root, src, include_tests, &features, &user_cfgs);
    Ok(build_manifest_with_env(cfg, ty, root, src, &extra_env, std_tier))
}

/// Builds the base [`Manifest`] from `cfg` + `src` with ZERO submodule disk walks (deferred until `Outputs::finish`
/// receives the exact crate `files` list from the front end).
pub fn manifest_base_of_src(cfg: &Cfg, ty: &str, root: &Path, src: &str) -> Manifest {
    let user_cfgs = cfg.user_cfgs();
    let features = features_of_cfgs(&user_cfgs);
    let root_tier = concorde_load::detect_crate_std_tier(src.as_bytes(), [], &features, &user_cfgs);
    let mut root_env = Vec::new();
    scan_env_macros(src, &mut root_env);
    build_manifest_with_env(cfg, ty, root, src, &root_env, root_tier)
}

/// Finalizes a base manifest built by [`manifest_base_of_src`] using the exact crate source file list `files` already
/// collected by the compiler front end (skipping redundant pre-build `modwalk` traversal on `cargo check` / `cargo
/// build` primary libraries).
pub fn finalize_manifest_for_files(base: &Manifest, root: &Path, src: &str, files: &[PathBuf]) -> Manifest {
    use concorde_load::StdTier;
    let features = features_of_cfgs(&base.cfgs);
    let root_tier = base.std_tier.unwrap_or_else(|| {
        concorde_load::detect_crate_std_tier(src.as_bytes(), [], &features, &base.cfgs)
    });
    let root_name = root.file_name();
    let others: Vec<&PathBuf> = files
        .iter()
        .filter(|p| {
            p.as_path() != root
                && !(p.file_name() == root_name && std::fs::canonicalize(p).ok().as_deref() == Some(root))
        })
        .collect();
    if others.is_empty() {
        return base.clone();
    }
    let check_sub_tier = root_tier != StdTier::FullStd;
    let scan_one = |path: &Path| -> (Vec<String>, StdTier) {
        let Ok(text) = std::fs::read_to_string(path) else {
            return (Vec::new(), StdTier::CoreOnly);
        };
        let mut v = Vec::new();
        scan_env_macros(&text, &mut v);
        let t = if check_sub_tier {
            concorde_load::detect_crate_std_tier(b"#![no_std]\n", [text.as_bytes()], &features, &base.cfgs)
        } else {
            StdTier::CoreOnly
        };
        (v, t)
    };
    let mut extra_env: Vec<String> = Vec::new();
    let mut std_tier = root_tier;
    if others.len() >= 12 {
        let slots: Vec<std::sync::OnceLock<(Vec<String>, StdTier)>> =
            (0..others.len()).map(|_| std::sync::OnceLock::new()).collect();
        let workers = concorde_cpu::Capabilities::global().cpu_threads.clamp(1, 8);
        concorde_cpu::shared_pool().for_each_claimed(others.len(), workers, |i| {
            let _ = slots[i].set(scan_one(others[i]));
        });
        for s in slots {
            if let Some((v, t)) = s.into_inner() {
                std_tier = std_tier.max(t);
                for k in v {
                    if !extra_env.iter().any(|x| x == &k) {
                        extra_env.push(k);
                    }
                }
            }
        }
    } else {
        for p in others {
            let (v, t) = scan_one(p);
            std_tier = std_tier.max(t);
            for k in v {
                if !extra_env.iter().any(|x| x == &k) {
                    extra_env.push(k);
                }
            }
        }
    }
    let mut out = base.clone();
    out.std_tier = Some(std_tier);
    let mut added_env = false;
    for k in extra_env {
        if !out.env.iter().any(|(ek, _)| ek == &k)
            && let Ok(v) = std::env::var(&k)
        {
            out.env.push((k, v));
            added_env = true;
        }
    }
    if added_env {
        out.env.sort_unstable();
    }
    out
}

/// Single-pass manifest + dep-info file discovery: walks the crate's source tree ONCE via `modwalk::walk_crate_stream_par`
/// (reusing `src`, parallelizing waves of `>= 12` modules on giant crates like `rustc_middle`) to collect
/// `env!`/`option_env!` keys, `StdTier`, and `(source_files, data_files)`.
pub fn manifest_of_src_with_files(
    cfg: &Cfg,
    ty: &str,
    root: &Path,
    src: &str,
    include_tests: bool,
) -> Result<(Manifest, Vec<PathBuf>, Vec<PathBuf>), String> {
    use concorde_load::StdTier;
    let user_cfgs = cfg.user_cfgs();
    let features = features_of_cfgs(&user_cfgs);
    let root_tier = concorde_load::detect_crate_std_tier(src.as_bytes(), [], &features, &user_cfgs);
    let check_sub_tier = root_tier != StdTier::FullStd;
    let (files, data, per_file) = crate::modwalk::walk_crate_stream_par(root, src, include_tests, |path, text| {
        let mut v = Vec::new();
        scan_env_macros(text, &mut v);
        let t = if check_sub_tier && path != root {
            concorde_load::detect_crate_std_tier(b"#![no_std]\n", [text.as_bytes()], &features, &user_cfgs)
        } else {
            StdTier::CoreOnly
        };
        (v, t)
    });
    let mut extra_env = Vec::new();
    let mut std_tier = root_tier;
    for (v, t) in per_file {
        std_tier = std_tier.max(t);
        for k in v {
            if !extra_env.iter().any(|x| x == &k) {
                extra_env.push(k);
            }
        }
    }
    let m = build_manifest_with_env(cfg, ty, root, src, &extra_env, std_tier);
    Ok((m, files, data))
}

/// The libraries of a build: every crate the user crate names, transitively, each once.
#[derive(Clone, Debug, Default)]
pub struct Graph {
    pub libs: Vec<Manifest>,
    /// Per library: `(extern name, index in libs)` of its dependencies.
    pub deps: Vec<Vec<(String, usize)>>,
    /// The user crate's dependencies among the libraries.
    pub user: Vec<(String, usize)>,
    /// Per library: the manifest (or source) it was read from.
    pub paths: Vec<PathBuf>,
}

struct Walk<'a> {
    cfg: &'a Cfg,
    g: Graph,
    /// A manifest's (or source's) canonical stem path -> its index.
    seen: FxMap<PathBuf, usize>,
    /// Raw `--extern` / `-L` path -> its index (avoids repeating `canonicalize` syscalls across DAG edges).
    raw_seen: FxMap<PathBuf, usize>,
    /// Canonicalized parent directories (avoids repeating multi-component `realpath` walks across `deps/`).
    canon_dirs: FxMap<PathBuf, PathBuf>,
    /// Per `-L` search directory: unhashed `lib<name>.{rlib,rmeta,dylib,so}` concorde manifests (`name -> path`),
    /// indexed once per directory so Cargo `target/debug/deps/` (all hashed) incurs zero `lib.rs` reads or failed opens.
    dir_manifests: FxMap<String, FxMap<String, PathBuf>>,
}

impl Walk<'_> {
    /// Canonicalizes `path`, reusing cached canonical parent directories for non-symlink files.
    fn canon_path(&mut self, path: &Path) -> PathBuf {
        if let (Some(parent), Some(name)) = (path.parent(), path.file_name())
            && !parent.as_os_str().is_empty()
            && !matches!(name.to_str(), Some("." | ".."))
            && let Ok(meta) = std::fs::symlink_metadata(path)
            && !meta.file_type().is_symlink()
        {
            if let Some(c) = self.canon_dirs.get(parent) {
                return c.join(name);
            }
            let c = std::fs::canonicalize(parent).unwrap_or_else(|_| parent.to_path_buf());
            let joined = c.join(name);
            self.canon_dirs.insert(parent.to_path_buf(), c);
            return joined;
        }
        std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf())
    }

    fn is_manifest_file(p: &Path) -> bool {
        let mut head = [0u8; MAGIC.len()];
        std::fs::File::open(p)
            .and_then(|mut f| std::io::Read::read_exact(&mut f, &mut head))
            .is_ok()
            && (head == *MAGIC.as_bytes() || head.starts_with(crate::inc::CPACK_MAGIC))
    }

    /// Indexes unhashed `lib<name>.{rlib,rmeta,dylib,so}` concorde manifests in directory `dir` once.
    fn index_dir_in<'d>(
        dir_manifests: &'d mut FxMap<String, FxMap<String, PathBuf>>,
        dir: &str,
    ) -> &'d FxMap<String, PathBuf> {
        if !dir_manifests.contains_key(dir) {
            let mut ranked: FxMap<String, (u8, PathBuf)> = FxMap::default();
            if let Ok(entries) = std::fs::read_dir(dir) {
                for entry in entries.flatten() {
                    let fname = entry.file_name();
                    let Some(s) = fname.to_str() else { continue };
                    let Some(rest) = s.strip_prefix("lib") else { continue };
                    let Some((stem, ext)) = rest.rsplit_once('.') else { continue };
                    let rank = match ext {
                        "cpack" => 0u8,
                        "rlib" => 1,
                        "rmeta" => 2,
                        "dylib" => 3,
                        "so" => 4,
                        _ => continue,
                    };
                    // Cargo hashed artifacts (`libfoo-0123456789abcdef.rlib`) contain `-` and can never match
                    // `lib<crate_ident>.<ext>`.
                    if stem.is_empty() || stem.contains('-') {
                        continue;
                    }
                    if ranked.get(stem).is_some_and(|(r, _)| *r <= rank) {
                        continue;
                    }
                    let path = entry.path();
                    if Self::is_manifest_file(&path) {
                        ranked.insert(stem.to_string(), (rank, path));
                    }
                }
            }
            let map: FxMap<String, PathBuf> = ranked.into_iter().map(|(k, (_, p))| (k, p)).collect();
            dir_manifests.insert(dir.to_string(), map);
        }
        &dir_manifests[dir]
    }

    /// Whether any directory in `search` contains at least one unhashed concorde manifest.
    fn has_searchable_in(dir_manifests: &mut FxMap<String, FxMap<String, PathBuf>>, search: &[String]) -> bool {
        search.iter().any(|d| !Self::index_dir_in(dir_manifests, d).is_empty())
    }

    /// The manifest at `path`: a `.cpack` precompiled pack, a `concorde-lib 1` manifest file, or a `.rs` source taken
    /// as a library with the main crate's settings.
    fn manifest(&self, path: &Path) -> Result<Manifest, String> {
        if path.extension().is_some_and(|e| e == "cpack") {
            return crate::inc::PackFile::read_manifest_only(path)
                .map_err(|e| format!("--extern {}: {e}", path.display()));
        }
        let text = match std::fs::read_to_string(path) {
            Ok(s) => s,
            Err(e) if e.kind() == std::io::ErrorKind::InvalidData => {
                let bytes = std::fs::read(path).map_err(|e| format!("--extern {}: {e}", path.display()))?;
                if bytes.starts_with(crate::inc::CPACK_MAGIC) {
                    return crate::inc::PackFile::parse_manifest_bytes(&bytes)
                        .map_err(|e| format!("--extern {}: {e}", path.display()));
                }
                String::from_utf8_lossy(&bytes).into_owned()
            }
            Err(e) => return Err(format!("--extern {}: {e}", path.display())),
        };
        if text.starts_with(MAGIC) {
            return Manifest::parse(&text).map_err(|e| format!("{}: {e}", path.display()));
        }
        if path.extension().is_some_and(|e| e == "rs") {
            let root = std::fs::canonicalize(path).map_err(|e| format!("{}: {e}", path.display()))?;
            let c = self.cfg;
            let cfgs = c.user_cfgs();
            let features = features_of_cfgs(&cfgs);
            let (std_tier, _) = crate::modwalk::scan_crate_std_tier_and_panic(
                &root,
                &text,
                cfgs.iter().any(|f| f == "test"),
                &features,
                &cfgs,
                false,
            );
                let sysroot_externs = Some(sysroot_extern_flags_active(&text, &cfgs, c.target));
                return Ok(Manifest {
                    name: crate_name(&root, &text, None),
                    crate_type: "lib".into(),
                    edition: c.edition,
                    root,
                    given: path.to_string_lossy().into_owned(),
                    cfgs,
                    overflow_checks: c.overflow_checks,
                    search: c.lib_dirs.iter().map(|d| abs(d)).collect(),
                    framework_search: c.framework_dirs.iter().map(|d| abs(d)).collect(),
                    frameworks: c.frameworks.clone(),
                    env: c.env_set.iter().cloned().chain(std::env::vars()).collect(),
                    target: Some(c.target.triple.to_string()),
                    sysroot_externs,
                    std_tier: Some(std_tier),
                    ..Default::default()
                });
        }
        Err(format!(
            "{}: not a library crate (a `.rs` source or a manifest of `concorde build --crate-type lib`)",
            path.display()
        ))
    }

    /// `lib<name>.rlib` (or `.rmeta`, `.dylib`, `.so`) holding a manifest in one of `search`.
    fn find_in(
        dir_manifests: &mut FxMap<String, FxMap<String, PathBuf>>,
        search: &[String],
        name: &str,
    ) -> Option<PathBuf> {
        if !name.contains('-') {
            for d in search {
                if let Some(p) = Self::index_dir_in(dir_manifests, d).get(name) {
                    return Some(p.clone());
                }
            }
            return None;
        }
        for d in search {
            for ext in ["rlib", "rmeta", "dylib", "so"] {
                let p = Path::new(d).join(format!("lib{name}.{ext}"));
                if Self::is_manifest_file(&p) {
                    return Some(p);
                }
            }
        }
        None
    }

    /// Collects the raw `(extern_name, path)` edges of one crate from its `--extern`s and (only when a `-L` search
    /// directory holds unhashed concorde manifests) its `extern crate` items.
    fn collect_wanted_in(
        dir_manifests: &mut FxMap<String, FxMap<String, PathBuf>>,
        root: &Path,
        root_src: Option<&str>,
        externs: &[(String, Option<String>)],
        search: &[String],
        cargo: bool,
    ) -> Result<Vec<(String, PathBuf)>, String> {
        let mut wanted: Vec<(String, PathBuf)> = Vec::with_capacity(externs.len());
        for (n, p) in externs {
            let path = match p {
                Some(p) => PathBuf::from(p),
                None if SYSROOT.contains(&n.as_str()) => continue,
                None => Self::find_in(dir_manifests, search, n)
                    .ok_or_else(|| format!("--extern {n}: no library `{n}` found"))?,
            };
            wanted.push((n.clone(), path));
        }
        if !search.is_empty() && Self::has_searchable_in(dir_manifests, search) {
            let files = if cargo {
                let text = match root_src {
                    Some(s) => s.to_string(),
                    None => std::fs::read_to_string(root).unwrap_or_default(),
                };
                vec![(root.to_path_buf(), text)]
            } else {
                crate::modwalk::crate_files(root)
            };
            for n in files.iter().flat_map(|f| extern_crates(&f.1)) {
                if SYSROOT.contains(&n.as_str()) || wanted.iter().any(|w| w.0 == n) {
                    continue;
                }
                if let Some(p) = Self::find_in(dir_manifests, search, &n) {
                    wanted.push((n, p));
                }
            }
        }
        Ok(wanted)
    }

    /// Walks the crate dependency graph wave-by-wave (deterministic BFS), reading & parsing newly discovered
    /// manifests in parallel on `concorde_cpu::shared_pool()` when a wave has `>= 4` crates.
    fn walk_bfs(&mut self, root: &Path, user_src: Option<&str>, search: &[String], cargo: bool) -> Result<(), String> {
        let mut user_wanted =
            Self::collect_wanted_in(&mut self.dir_manifests, root, user_src, &self.cfg.externs, search, cargo)?;
        if cargo {
            prune_unreferenced_cargo_externs(root, user_src, self.cfg.edition, &mut user_wanted);
        }
        // `(parent_idx: None for user crate else Some(i), wanted edges)` for the current BFS wave.
        let mut wave_edges: Vec<(Option<usize>, Vec<(String, PathBuf)>)> = vec![(None, user_wanted)];
        for depth in 0u32.. {
            if wave_edges.is_empty() {
                break;
            }
            if depth > 64 {
                return Err("library crates nested more than 64 deep (a cycle?)".into());
            }
            // Assign deterministic indices to every newly discovered manifest in this wave and record resolved edges.
            let mut to_load: Vec<PathBuf> = Vec::new();
            let base = self.g.libs.len();
            for (parent, wanted) in wave_edges {
                let mut resolved = Vec::with_capacity(wanted.len());
                for (n, path) in wanted {
                    let i = if let Some(&i) = self.raw_seen.get(&path) {
                        i
                    } else {
                        // Cargo names a library `lib<name>-H.rmeta` to the libraries that depend on it (pipelining)
                        // and `lib<name>-H.rlib` to the binary: the same manifest, one crate (two made `syn`'s
                        // `ToTokens` impls a different trait from the program's `quote::ToTokens`).
                        let key = self.canon_path(&path);
                        let key = match key.extension().and_then(|e| e.to_str()) {
                            Some("rlib" | "rmeta" | "dylib" | "so") => key.with_extension(""),
                            _ => key,
                        };
                        match self.seen.get(&key) {
                            Some(&i) => {
                                self.raw_seen.insert(path, i);
                                i
                            }
                            None => {
                                let i = base + to_load.len();
                                self.seen.insert(key, i);
                                self.raw_seen.insert(path.clone(), i);
                                to_load.push(path);
                                i
                            }
                        }
                    };
                    resolved.push((n, i));
                }
                match parent {
                    None => self.g.user = resolved,
                    Some(p) => self.g.deps[p] = resolved,
                }
            }
            if to_load.is_empty() {
                break;
            }
            let n_load = to_load.len();
            let workers = concorde_cpu::Capabilities::global().cpu_threads.clamp(1, 8);
            let loaded: Vec<Result<Manifest, String>> = if n_load >= 4 && workers > 1 {
                let slots: Vec<std::sync::OnceLock<Result<Manifest, String>>> =
                    (0..n_load).map(|_| std::sync::OnceLock::new()).collect();
                let walk_ref = &*self;
                let paths_ref = &to_load;
                concorde_cpu::shared_pool().for_each_claimed(n_load, workers, |k| {
                    let _ = slots[k].set(walk_ref.manifest(&paths_ref[k]));
                });
                slots.into_iter().map(|s| s.into_inner().unwrap()).collect()
            } else {
                to_load.iter().map(|p| self.manifest(p)).collect()
            };
            let first_new = self.g.libs.len();
            let mut next_cargo: Vec<bool> = Vec::with_capacity(n_load);
            for (path, res) in to_load.into_iter().zip(loaded) {
                let m = res?;
                next_cargo.push(m.env.iter().any(|e| e.0 == "CARGO_PKG_NAME"));
                self.g.libs.push(m);
                self.g.deps.push(Vec::new());
                self.g.paths.push(path);
            }
            wave_edges = Vec::with_capacity(next_cargo.len());
            for (off, is_cargo) in next_cargo.into_iter().enumerate() {
                let i = first_new + off;
                let m = &self.g.libs[i];
                let w = Self::collect_wanted_in(
                    &mut self.dir_manifests,
                    &m.root,
                    None,
                    &m.externs,
                    &m.search,
                    is_cargo,
                )?;
                wave_edges.push((Some(i), w));
            }
        }
        Ok(())
    }
}

/// True when byte `b` can be part of a Rust identifier (`[A-Za-z0-9_]`).
#[inline]
fn is_ident_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

/// True when `src` contains a word-bounded occurrence of identifier `name` (conservative: includes comments/strings
/// so we never false-prune an active crate reference).
fn source_mentions_ident(src: &str, name: &str) -> bool {
    let hay = src.as_bytes();
    let needle = name.as_bytes();
    if needle.is_empty() || hay.len() < needle.len() {
        return false;
    }
    let mut start = 0;
    while let Some(rel) = src[start..].find(name) {
        let pos = start + rel;
        let left_ok = pos == 0 || !is_ident_byte(hay[pos - 1]);
        let end = pos + needle.len();
        let right_ok = end == hay.len() || !is_ident_byte(hay[end]);
        if left_ok && right_ok {
            return true;
        }
        start = pos + 1;
    }
    false
}

/// True when `src` contains a word-bounded `include!` invocation (which could splice arbitrary Rust source).
fn source_has_include_macro(src: &str) -> bool {
    let hay = src.as_bytes();
    let needle = "include";
    let mut start = 0;
    while let Some(rel) = src[start..].find(needle) {
        let pos = start + rel;
        let left_ok = pos == 0 || !is_ident_byte(hay[pos - 1]);
        let mut i = pos + needle.len();
        if left_ok && (i == hay.len() || !is_ident_byte(hay[i])) {
            while i < hay.len() && hay[i].is_ascii_whitespace() {
                i += 1;
            }
            if hay.get(i) == Some(&b'!') {
                return true;
            }
        }
        start = pos + 1;
    }
    false
}

/// Conservative check for out-of-line `mod foo;` declarations (returns `false` for inline `mod foo { ... }`).
fn has_external_mod_decl(src: &str) -> bool {
    let hay = src.as_bytes();
    let mut start = 0;
    while let Some(rel) = src[start..].find("mod") {
        let pos = start + rel;
        let left_ok = pos == 0 || !is_ident_byte(hay[pos - 1]);
        let after = pos + 3;
        if left_ok && after < hay.len() && hay[after].is_ascii_whitespace() {
            let mut i = after;
            while i < hay.len() && hay[i].is_ascii_whitespace() {
                i += 1;
            }
            let id_start = i;
            if hay[i..].starts_with(b"r#") {
                i += 2;
            }
            while i < hay.len() && is_ident_byte(hay[i]) {
                i += 1;
            }
            if i > id_start {
                while i < hay.len() && hay[i].is_ascii_whitespace() {
                    i += 1;
                }
                if hay.get(i) == Some(&b';') {
                    return true;
                }
            }
        }
        start = pos + 1;
    }
    false
}

/// Collects crate names passed with `--extern force:...` in the current process arguments.
fn forced_extern_names() -> Vec<String> {
    let mut forced = Vec::new();
    let mut args = std::env::args();
    while let Some(a) = args.next() {
        let val = if a == "--extern" {
            args.next()
        } else {
            a.strip_prefix("--extern=").map(str::to_string)
        };
        let Some(v) = val else { continue };
        let spec = v.split_once('=').map_or(v.as_str(), |(s, _)| s);
        if let Some((mods, name)) = spec.rsplit_once(':')
            && mods.split(',').any(|m| m == "force")
        {
            forced.push(name.to_string());
        }
    }
    forced
}

/// True when `path` is a proc-macro dynamic library artifact (`.dylib`, `.so`, `.dll`).
fn is_proc_macro_artifact(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| matches!(e, "dylib" | "so" | "dll"))
}

/// Companion runtime crate base name for a proc-macro crate (e.g. `serde_derive` -> `serde`, `zbus_macros` -> `zbus`,
/// `derive_more_impl` -> `derive_more`). Kept alongside the proc-macro because expansions often emit `::<base>::...`
/// paths even when user source only names the proc-macro crate.
fn proc_macro_companion_base(name: &str) -> Option<&str> {
    const SUFFIXES: &[&str] = &[
        "_proc_macros",
        "_proc_macro",
        "_attributes",
        "_internals",
        "_internal",
        "_codegen",
        "_derive",
        "_macros",
        "_macro",
        "_impl",
    ];
    for suffix in SUFFIXES {
        if let Some(base) = name.strip_suffix(suffix)
            && !base.is_empty()
        {
            return Some(base);
        }
    }
    None
}

/// Whether a proc-macro's source `src` appears to emit code referencing runtime crate `name`
/// (via `extern crate <name>`, `::<name>::`, or `"<name>"` on a non-comment line), ignoring doc comments.
fn pm_source_references_crate(src: &str, name: &str) -> bool {
    let ext_pat = format!("extern crate {name}");
    let path_pat = format!("::{name}::");
    let str_pat = format!("\"{name}\"");
    for line in src.lines() {
        let trimmed = line.trim_start();
        if trimmed.starts_with("//") {
            continue;
        }
        let code = trimmed.split("//").next().unwrap_or(trimmed);
        if code.contains(&path_pat)
            || code.contains(&str_pat)
            || code.match_indices(&ext_pat).any(|(pos, _)| {
                let end = pos + ext_pat.len();
                code.as_bytes().get(end).is_none_or(|&b| !(b.is_ascii_alphanumeric() || b == b'_'))
            })
        {
            return true;
        }
    }
    false
}

/// Edition 2018+ Cargo lazy `--extern` pruning: Cargo passes every `[dev-dependencies]` / `[dependencies]` crate to
/// every target (`tests/*.rs`, `bin`, etc.), even when unreferenced. `rustc` only loads an `--extern` crate (and its
/// trait impls!) when referenced or passed with `force:`; eagerly loading unreferenced crates (like `criterion` /
/// `serde_json` / `serde_value` into `hybrid-array/tests/mod.rs` or `quick-xml`) leaks foreign impls
/// (`impl PartialEq<Value> for u8`) that break inference (`E0282`).
///
/// Conservative: only runs for Edition >= 2018 Cargo invocations when NO `include!` macro appears in the user crate's
/// files. Always keeps:
/// - every proc-macro `.dylib`/`.so`/`.dll` extern itself (never pruned),
/// - every exact companion runtime crate of a direct proc-macro extern (e.g. `serde` for `serde_derive`),
/// - any runtime crate referenced in a direct proc-macro's own non-comment source (`extern crate <x>`, `::<x>::`,
///   `"<x>"`, e.g. `num_traits` emitted by `num_derive` while still pruning `serde_json`/`serde_value`!),
/// - every `--extern force:` crate, and
/// - every crate whose identifier appears anywhere in any source file of the user crate.
fn prune_unreferenced_cargo_externs(
    root: &Path,
    user_src: Option<&str>,
    edition: u16,
    wanted: &mut Vec<(String, PathBuf)>,
) {
    if edition < 2018 || wanted.len() < 2 {
        return;
    }
    let owned_files: Vec<(PathBuf, String)>;
    let texts: Vec<&str> = match user_src {
        Some(s) if !has_external_mod_decl(s) => vec![s],
        _ => {
            owned_files = crate::modwalk::crate_files(root);
            if owned_files.is_empty() {
                return;
            }
            owned_files.iter().map(|(_, s)| s.as_str()).collect()
        }
    };
    if texts.iter().any(|s| source_has_include_macro(s)) {
        return;
    }
    let forced = forced_extern_names();
    let pm_companions: Vec<String> = wanted
        .iter()
        .filter(|(_, p)| is_proc_macro_artifact(p))
        .filter_map(|(n, _)| proc_macro_companion_base(n).map(str::to_string))
        .collect();
    let mut pm_sources: Option<Vec<String>> = None;
    let pm_paths: Vec<PathBuf> = wanted
        .iter()
        .filter(|(_, p)| is_proc_macro_artifact(p))
        .map(|(_, p)| p.clone())
        .collect();
    wanted.retain(|(name, path)| {
        if is_proc_macro_artifact(path)
            || forced.iter().any(|f| f == name)
            || pm_companions.iter().any(|c| c == name)
            || texts.iter().any(|s| source_mentions_ident(s, name))
        {
            return true;
        }
        if pm_paths.is_empty() {
            return false;
        }
        let srcs = pm_sources.get_or_insert_with(|| {
            let mut out = Vec::new();
            for p in &pm_paths {
                if let Ok(raw) = std::fs::read_to_string(p)
                    && let Ok(m) = Manifest::parse(&raw)
                {
                    for (_, s) in crate::modwalk::crate_files(&m.root) {
                        out.push(s);
                    }
                }
            }
            out
        });
        srcs.iter().any(|s| pm_source_references_crate(s, name))
    });
}

/// The library graph of a build of `root` (the user crate's root file) with `cfg`'s `--extern`s and `-L`s.
pub fn graph(root: &Path, user_src: Option<&str>, cfg: &Cfg) -> Result<Graph, String> {
    let mut w = Walk {
        cfg,
        g: Graph::default(),
        seen: FxMap::default(),
        raw_seen: FxMap::default(),
        canon_dirs: FxMap::default(),
        dir_manifests: FxMap::default(),
    };
    let search: Vec<String> = cfg.lib_dirs.iter().map(|d| abs(d)).collect();
    let cargo = std::env::var_os("CARGO_PKG_NAME").is_some();
    w.walk_bfs(root, user_src, &search, cargo)?;
    Ok(w.g)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn manifest_round_trips() {
        let m = Manifest {
            name: "foo".into(),
            crate_type: "lib".into(),
            edition: 2018,
            root: "/a/b/foo.rs".into(),
            given: "b/foo.rs".into(),
            cfgs: vec!["debug_assertions".into(), "feature=a b".into()],
            overflow_checks: true,
            externs: vec![("bar".into(), Some("/x/libbar.rlib".into())), ("baz".into(), None)],
            search: vec!["/x".into()],
            env: vec![("CARGO_PKG_NAME".into(), "foo".into())],
            link: vec!["m".into()],
            framework_search: vec!["/Library/Frameworks".into()],
            frameworks: vec!["Metal".into(), "AppKit".into()],
            metadata: vec!["0123abcd".into()],
            target: Some("aarch64-unknown-linux-gnu".into()),
            sysroot_externs: Some((true, false)),
            std_tier: Some(concorde_load::StdTier::CoreAlloc),
        };
        assert_eq!(Manifest::parse(&m.to_text()).unwrap(), m);
        for flags in [None, Some((false, false)), Some((true, false)), Some((false, true)), Some((true, true))] {
            let mut m2 = m.clone();
            m2.sysroot_externs = flags;
            assert_eq!(Manifest::parse(&m2.to_text()).unwrap(), m2);
        }
        for tier in [
            None,
            Some(concorde_load::StdTier::CoreOnly),
            Some(concorde_load::StdTier::CoreAlloc),
            Some(concorde_load::StdTier::FullStd),
        ] {
            let mut m2 = m.clone();
            m2.std_tier = tier;
            assert_eq!(Manifest::parse(&m2.to_text()).unwrap(), m2);
        }
        assert!(Manifest::parse("fn main() {}").is_err());
        assert!(in_registry(Path::new("/Users/x/.cargo/registry/src/index.crates.io/foo/src/lib.rs")));
        assert!(in_registry(Path::new("/a/registry/registry/src/foo.rs")));
        assert!(!in_registry(Path::new("/Users/x/src/registry/lib.rs")));
        assert!(!in_registry(Path::new("/Users/x/project/src/lib.rs")));
    }

    #[test]
    fn disambiguators() {
        assert_eq!(disambiguator("foo", &[]), 0);
        let a = disambiguator("foo", &["1".into()]);
        assert!(a != 0 && a != disambiguator("foo", &["2".into()]) && a != disambiguator("bar", &["1".into()]));
        assert_eq!(disambiguator("foo", &["1".into(), "2".into()]), disambiguator("foo", &["2".into(), "1".into()]));
    }

    #[test]
    fn scans_sources() {
        let src = "#![crate_name = \"bar\"]\n#![crate_type=\"rlib\"]\nextern crate a;\n#[macro_use] extern crate b as c;\nextern crate self as me;\n";
        assert_eq!(crate_name(Path::new("x/foo-bar.rs"), src, None), "bar");
        assert_eq!(crate_name(Path::new("x/foo-bar.rs"), "", None), "foo_bar");
        assert_eq!(crate_name(Path::new("x/foo-bar.rs"), src, Some("q")), "q");
        assert_eq!(crate_type(src, None), "rlib");
        assert_eq!(crate_type("", None), "bin");
        assert_eq!(extern_crates(src), ["a", "b"]);
        assert!(extern_crates("extern \"C\" fn f() {}").is_empty());
        assert_eq!(extern_crates("fn foo_extern() {} extern\n  crate  qux; extern crate qux;"), ["qux"]);
        assert_eq!(abs("/a/b/libfoo.rmeta"), "/a/b/libfoo.rmeta");
        assert_eq!(abs("/a/./b/../c"), "/a/b/../c");
    }

    #[test]
    fn graph_dedups_rmeta_and_rlib_with_raw_seen_cache() {
        let dir = std::env::temp_dir().join(format!("concorde-libs-dag-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let leaf_rs = dir.join("leaf.rs");
        let mid_rs = dir.join("mid.rs");
        let main_rs = dir.join("main.rs");
        std::fs::write(&leaf_rs, "pub fn leaf() -> i32 { 1 }\n").unwrap();
        std::fs::write(&mid_rs, "pub fn mid() -> i32 { leaf::leaf() }\n").unwrap();
        std::fs::write(&main_rs, "fn main() { let _ = mid::mid() + leaf::leaf(); }\n").unwrap();

        let leaf_m = Manifest {
            name: "leaf".into(),
            crate_type: "lib".into(),
            edition: 2021,
            root: std::fs::canonicalize(&leaf_rs).unwrap(),
            given: leaf_rs.to_string_lossy().into_owned(),
            env: vec![("CARGO_PKG_NAME".into(), "leaf".into())],
            ..Default::default()
        };
        let leaf_rmeta = dir.join("libleaf-1.rmeta");
        let leaf_rlib = dir.join("libleaf-1.rlib");
        let leaf_dylib = dir.join("libleaf-1.dylib");
        let leaf_txt = leaf_m.to_text();
        std::fs::write(&leaf_rmeta, &leaf_txt).unwrap();
        std::fs::write(&leaf_rlib, &leaf_txt).unwrap();
        std::fs::write(&leaf_dylib, &leaf_txt).unwrap();

        let mid_m = Manifest {
            name: "mid".into(),
            crate_type: "lib".into(),
            edition: 2021,
            root: std::fs::canonicalize(&mid_rs).unwrap(),
            given: mid_rs.to_string_lossy().into_owned(),
            externs: vec![("leaf".into(), Some(leaf_rmeta.to_string_lossy().into_owned()))],
            env: vec![("CARGO_PKG_NAME".into(), "mid".into())],
            ..Default::default()
        };
        let mid_rlib = dir.join("libmid-1.rlib");
        std::fs::write(&mid_rlib, mid_m.to_text()).unwrap();

        // Main depends on both `mid` (which depends on `libleaf-1.rmeta`) and `leaf` (`libleaf-1.rlib`, `.dylib`):
        // all references to `leaf` (rlib, rmeta, dylib) must resolve to one single crate index in `g.libs`.
        let cfg = Cfg {
            externs: vec![
                ("mid".into(), Some(mid_rlib.to_string_lossy().into_owned())),
                ("leaf".into(), Some(leaf_rlib.to_string_lossy().into_owned())),
                ("leaf_alias".into(), Some(leaf_dylib.to_string_lossy().into_owned())),
            ],
            ..Default::default()
        };
        let g = graph(&main_rs, None, &cfg).unwrap();
        assert_eq!(g.libs.len(), 2);
        let leaf_from_mid = g.deps[0][0].1;
        let leaf_from_user = g.user[1].1;
        let leaf_from_alias = g.user[2].1;
        assert_eq!(leaf_from_mid, leaf_from_user);
        assert_eq!(leaf_from_user, leaf_from_alias);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn manifest_env_filter_keeps_build_vars_and_drops_host_secrets() {
        for keep in ["CARGO_PKG_NAME", "CARGO_MANIFEST_DIR", "CFG_VERSION", "CFG_RELEASE", "OUT_DIR", "OPT_LEVEL", "TARGET", "HOST", "PROFILE", "DEBUG", "NUM_JOBS", "RUSTC_BOOTSTRAP", "DEP_OPENSSL_INCLUDE"] {
            assert!(is_build_env_var(keep), "expected {keep} kept");
        }
        for drop in ["AWS_SECRET_ACCESS_KEY", "GITHUB_TOKEN", "OPENAI_API_KEY", "SSH_AUTH_SOCK", "HOME", "USER", "PATH"] {
            assert!(!is_build_env_var(drop), "expected {drop} filtered out");
        }
        let mut refs = Vec::new();
        scan_env_macros(
            r##"
            const A: &str = env!("CONCORDE_M10_LIB");
            const B: Option<&str> = core::option_env!("MY_CUSTOM_BUILD_VAR", "msg");
            const C: &str = std::env![r#"RAW_KEY"#];
            const D: &str = my_env!("IGNORED_MACRO");
            "##,
            &mut refs,
        );
        assert_eq!(refs, ["CONCORDE_M10_LIB", "MY_CUSTOM_BUILD_VAR", "RAW_KEY"]);
    }

    #[test]
    fn dir_index_skips_hashed_cargo_deps_and_ranks_unhashed_manifests() {
        let dir = std::env::temp_dir().join(format!("concorde-libs-diridx-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let deps = dir.join("deps");
        let manual = dir.join("manual");
        std::fs::create_dir_all(&deps).unwrap();
        std::fs::create_dir_all(&manual).unwrap();

        let foo_rs = dir.join("foo.rs");
        let main_rs = dir.join("main.rs");
        std::fs::write(&foo_rs, "pub fn foo() -> i32 { 42 }\n").unwrap();
        std::fs::write(&main_rs, "extern crate foo;\nfn main() { let _ = foo::foo(); }\n").unwrap();
        let foo_m = Manifest {
            name: "foo".into(),
            crate_type: "lib".into(),
            edition: 2021,
            root: std::fs::canonicalize(&foo_rs).unwrap(),
            given: "foo.rs".into(),
            ..Default::default()
        };
        let txt = foo_m.to_text();
        // Cargo `deps/` contains only hashed manifests (`libfoo-<hash>.rlib`): `has_searchable` must be false.
        std::fs::write(deps.join("libfoo-0123456789abcdef.rlib"), &txt).unwrap();
        // `manual/` has both `.rmeta` and `.rlib` plus a non-manifest `.dylib`: `.rlib` wins over `.rmeta`.
        std::fs::write(manual.join("libfoo.rmeta"), &txt).unwrap();
        std::fs::write(manual.join("libfoo.rlib"), &txt).unwrap();
        std::fs::write(manual.join("libbar.dylib"), b"not a concorde manifest").unwrap();

        let cfg_hashed = Cfg { lib_dirs: vec![deps.to_string_lossy().into_owned()], ..Default::default() };
        let g_hashed = graph(&main_rs, Some("extern crate foo;"), &cfg_hashed).unwrap();
        assert!(g_hashed.libs.is_empty(), "hashed Cargo artifacts must not match unhashed -L scan");

        let cfg_manual = Cfg { lib_dirs: vec![manual.to_string_lossy().into_owned()], ..Default::default() };
        let g_manual = graph(&main_rs, Some("extern crate foo;"), &cfg_manual).unwrap();
        assert_eq!(g_manual.libs.len(), 1);
        assert_eq!(g_manual.libs[0].name, "foo");
        assert_eq!(g_manual.paths[0].extension().and_then(|e| e.to_str()), Some("rlib"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn graph_bfs_parallel_wave_loads_deterministically() {
        let dir = std::env::temp_dir().join(format!("concorde-libs-bfs-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let main_rs = dir.join("main.rs");
        std::fs::write(&main_rs, "fn main() {}\n").unwrap();
        let mut externs = Vec::new();
        for i in 0..8 {
            let rs = dir.join(format!("c{i}.rs"));
            std::fs::write(&rs, format!("pub fn f{i}() -> i32 {{ {i} }}\n")).unwrap();
            let m = Manifest {
                name: format!("c{i}"),
                crate_type: "lib".into(),
                edition: 2021,
                root: std::fs::canonicalize(&rs).unwrap(),
                given: format!("c{i}.rs"),
                env: vec![("CARGO_PKG_NAME".into(), format!("c{i}"))],
                ..Default::default()
            };
            let rlib = dir.join(format!("libc{i}-1234.rlib"));
            std::fs::write(&rlib, m.to_text()).unwrap();
            externs.push((format!("c{i}"), Some(rlib.to_string_lossy().into_owned())));
        }
        let cfg = Cfg { externs, ..Default::default() };
        let g = graph(&main_rs, Some("fn main() {}"), &cfg).unwrap();
        let names: Vec<&str> = g.libs.iter().map(|m| m.name.as_str()).collect();
        assert_eq!(names, vec!["c0", "c1", "c2", "c3", "c4", "c5", "c6", "c7"]);
        assert_eq!(g.user.len(), 8);
        for i in 0..8 {
            assert_eq!(g.user[i], (format!("c{i}"), i));
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn extern_cpack_loads_embedded_manifest_in_graph() {
        let dir = std::env::temp_dir().join(format!("concorde-libs-cpack-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let lib_rs = dir.join("lib.rs");
        let main_rs = dir.join("main.rs");
        std::fs::write(&lib_rs, "pub fn greeting() -> u32 { 7 }\n").unwrap();
        std::fs::write(&main_rs, "fn main() { let _ = mypack::greeting(); }\n").unwrap();
        let pack_path = dir.join("libmypack.cpack");
        let lib_cfg = Cfg {
            file: lib_rs.to_string_lossy().into_owned(),
            edition: 2021,
            crate_name: Some("mypack".into()),
            crate_type: Some("lib".into()),
            ..Default::default()
        };
        crate::inc::run_precompile_lib(&lib_cfg, Some(pack_path.to_str().unwrap())).unwrap();

        let cfg = Cfg {
            externs: vec![("mypack".into(), Some(pack_path.to_string_lossy().into_owned()))],
            ..Default::default()
        };
        let g = graph(&main_rs, Some("fn main() { let _ = mypack::greeting(); }"), &cfg).unwrap();
        assert_eq!(g.libs.len(), 1);
        assert_eq!(g.libs[0].name, "mypack");
        assert_eq!(g.libs[0].root, std::fs::canonicalize(&lib_rs).unwrap());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn deferred_manifest_for_files_matches_eager_manifest_of_src() {
        let dir = std::env::temp_dir().join(format!("concorde-libs-defer-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let lib_rs = dir.join("lib.rs");
        let sub_rs = dir.join("sub.rs");
        let root_src = "#![no_std]\nmod sub;\npub fn f() -> u32 { sub::g() }\n";
        std::fs::write(&lib_rs, root_src).unwrap();
        std::fs::write(&sub_rs, "extern crate alloc;\npub fn g() -> u32 { let _ = option_env!(\"PATH\"); 1 }\n").unwrap();

        let root = std::fs::canonicalize(&lib_rs).unwrap();
        let cfg = Cfg {
            file: lib_rs.to_string_lossy().into_owned(),
            edition: 2021,
            crate_name: Some("defer_pkg".into()),
            ..Default::default()
        };
        let eager = manifest_of_src(&cfg, "lib", &root, root_src).unwrap();
        let base = manifest_base_of_src(&cfg, "lib", &root, root_src);
        let deferred = finalize_manifest_for_files(&base, &root, root_src, &[lib_rs.clone(), sub_rs.clone()]);
        assert_eq!(deferred.std_tier, Some(concorde_load::StdTier::CoreAlloc));
        assert_eq!(deferred.to_text(), eager.to_text());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn edition2018_prunes_unreferenced_cargo_externs_soundly() {
        let dir = std::env::temp_dir().join(format!("concorde-libs-prune-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let root_rs = dir.join("mod.rs");
        let sub_rs = dir.join("sub.rs");
        let src_inline = "use hybrid_array::Array;\nmod allocating { pub fn x() {} }\n#[test] fn t() { assert_eq!(&[1u8][..], &[]); }\n";
        std::fs::write(&root_rs, src_inline).unwrap();

        // 1. Edition 2024: prunes unreferenced `serde_json`, keeps referenced `hybrid_array`.
        let mut w = vec![
            ("hybrid_array".into(), dir.join("libhybrid_array-1.rlib")),
            ("serde_json".into(), dir.join("libserde_json-1.rlib")),
        ];
        prune_unreferenced_cargo_externs(&root_rs, Some(src_inline), 2024, &mut w);
        assert_eq!(w.len(), 1);
        assert_eq!(w[0].0, "hybrid_array");

        // 2. Edition 2015: keeps all externs untouched.
        let mut w15 = vec![
            ("hybrid_array".into(), dir.join("libhybrid_array-1.rlib")),
            ("serde_json".into(), dir.join("libserde_json-1.rlib")),
        ];
        prune_unreferenced_cargo_externs(&root_rs, Some(src_inline), 2015, &mut w15);
        assert_eq!(w15.len(), 2);

        // 3. Direct proc-macro `.dylib` extern: never pruned, its companion runtime crate (`serde` for
        // `serde_derive`) is preserved, while unreferenced unrelated regular dev-deps (`criterion`, `serde_json`,
        // `serde_value`) ARE pruned (fixes `quick-xml` without breaking proc-macro crates).
        let mut wpm = vec![
            ("hybrid_array".into(), dir.join("libhybrid_array-1.rlib")),
            ("criterion".into(), dir.join("libcriterion-1.rlib")),
            ("serde_json".into(), dir.join("libserde_json-1.rlib")),
            ("serde_value".into(), dir.join("libserde_value-1.rlib")),
            ("serde".into(), dir.join("libserde-1.rlib")),
            ("serde_derive".into(), dir.join("libserde_derive-1.dylib")),
            ("zbus_macros".into(), dir.join("libzbus_macros-1.so")),
            ("zbus".into(), dir.join("libzbus-1.rlib")),
        ];
        prune_unreferenced_cargo_externs(&root_rs, Some(src_inline), 2021, &mut wpm);
        let pm_names: Vec<&str> = wpm.iter().map(|(n, _)| n.as_str()).collect();
        assert_eq!(pm_names, vec!["hybrid_array", "serde", "serde_derive", "zbus_macros", "zbus"]);
        assert_eq!(proc_macro_companion_base("serde_derive"), Some("serde"));
        assert_eq!(proc_macro_companion_base("zbus_macros"), Some("zbus"));
        assert_eq!(proc_macro_companion_base("derive_more_impl"), Some("derive_more"));
        assert_eq!(proc_macro_companion_base("typetag_impl"), Some("typetag"));
        assert_eq!(proc_macro_companion_base("schemars_derive"), Some("schemars"));
        assert_eq!(proc_macro_companion_base("async_trait"), None);

        // 4. `include!` present: conservative skip (keeps all).
        let src_inc = "use hybrid_array::Array;\ninclude!(\"gen.rs\");\n";
        let mut winc = vec![
            ("hybrid_array".into(), dir.join("libhybrid_array-1.rlib")),
            ("serde_json".into(), dir.join("libserde_json-1.rlib")),
        ];
        prune_unreferenced_cargo_externs(&root_rs, Some(src_inc), 2021, &mut winc);
        assert_eq!(winc.len(), 2);

        // 5. External `mod sub;` referencing `serde_json` in `sub.rs`: keeps both.
        let src_ext = "use hybrid_array::Array;\nmod sub;\n";
        std::fs::write(&root_rs, src_ext).unwrap();
        std::fs::write(&sub_rs, "pub fn j() { let _ = serde_json::Value::Null; }\n").unwrap();
        let mut wext = vec![
            ("hybrid_array".into(), dir.join("libhybrid_array-1.rlib")),
            ("serde_json".into(), dir.join("libserde_json-1.rlib")),
        ];
        prune_unreferenced_cargo_externs(&root_rs, Some(src_ext), 2021, &mut wext);
        assert_eq!(wext.len(), 2);

        // 6. Direct proc-macro whose source emits `extern crate num_traits` keeps `num_traits` while still pruning
        // unrelated dev-deps (even if mentioned in a doc comment inside the proc-macro!).
        let pm_root = dir.join("num_derive/src/lib.rs");
        std::fs::create_dir_all(pm_root.parent().unwrap()).unwrap();
        std::fs::write(
            &pm_root,
            "// Unlike serde_json, we emit:\nfn emit() { let _ = \"extern crate num_traits as _num_traits;\"; }\n",
        )
        .unwrap();
        let pm_art = dir.join("libnum_derive-1.dylib");
        let pm_man = Manifest {
            name: "num_derive".into(),
            crate_type: "proc-macro".into(),
            edition: 2021,
            root: pm_root,
            ..Default::default()
        };
        std::fs::write(&pm_art, pm_man.to_text()).unwrap();
        let mut wnd = vec![
            ("num_derive".into(), pm_art),
            ("num_traits".into(), dir.join("libnum_traits-1.rlib")),
            ("serde_json".into(), dir.join("libserde_json-1.rlib")),
        ];
        let src_nd = "#[derive(num_derive::FromPrimitive)] enum E { A }";
        prune_unreferenced_cargo_externs(&root_rs, Some(src_nd), 2021, &mut wnd);
        let nd_names: Vec<&str> = wnd.iter().map(|(n, _)| n.as_str()).collect();
        assert_eq!(nd_names, vec!["num_derive", "num_traits"]);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
