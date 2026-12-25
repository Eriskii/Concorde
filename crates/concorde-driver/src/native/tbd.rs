//! macOS SDK discovery and `.tbd` v4 export-table parsing for cross-compiling non-host Darwin targets (`x86_64-macos`).

use concorde_cpu::{FxMap, FxSet};
use std::path::{Path, PathBuf};

pub(super) type TbdEntry = (Option<String>, FxSet<String>, Vec<String>);
pub(super) type TbdCache = FxMap<PathBuf, TbdEntry>;

pub(super) fn tbd_target_name(arch: concorde_load::Arch) -> &'static str {
    match arch {
        concorde_load::Arch::Aarch64 => "arm64",
        concorde_load::Arch::X86_64 => "x86_64-macos",
    }
}

/// Discovers the installed macOS SDK root once (CommandLineTools or Xcode, falling back to `xcrun --show-sdk-path`).
pub fn sdk_root() -> Option<&'static Path> {
    static SDK: std::sync::OnceLock<Option<PathBuf>> = std::sync::OnceLock::new();
    SDK.get_or_init(|| {
        for cand in [
            "/Library/Developer/CommandLineTools/SDKs/MacOSX.sdk",
            "/Applications/Xcode.app/Contents/Developer/Platforms/MacOSX.platform/Developer/SDKs/MacOSX.sdk",
        ] {
            let p = Path::new(cand);
            if p.join("usr/lib/libSystem.B.tbd").is_file() {
                return Some(p.to_path_buf());
            }
        }
        let out = std::process::Command::new("/usr/bin/xcrun").arg("--show-sdk-path").output().ok()?;
        if !out.status.success() {
            return None;
        }
        let p = PathBuf::from(String::from_utf8_lossy(&out.stdout).trim());
        p.is_dir().then_some(p)
    })
    .as_deref()
}

/// Extracts a bracketed YAML flow list `[ a, 'b', c ]` starting at `[` inside `rest`, advancing `rest` past `]`.
fn take_bracket_list<'a>(rest: &mut &'a str) -> Vec<&'a str> {
    let Some(open) = rest.find('[') else {
        *rest = "";
        return vec![];
    };
    let s = &rest[open + 1..];
    let bytes = s.as_bytes();
    let (mut i, mut items, mut in_q) = (0usize, vec![], 0u8);
    let mut start = 0usize;
    let push_tok = |items: &mut Vec<&'a str>, raw: &'a str| {
        let t = raw.trim();
        let t = t
            .strip_prefix('\'')
            .and_then(|x| x.strip_suffix('\''))
            .or_else(|| t.strip_prefix('"').and_then(|x| x.strip_suffix('"')))
            .unwrap_or(t);
        if !t.is_empty() {
            items.push(t);
        }
    };
    while i < bytes.len() {
        let b = bytes[i];
        if in_q != 0 {
            if b == in_q {
                in_q = 0;
            }
            i += 1;
            continue;
        }
        match b {
            b'\'' | b'"' => in_q = b,
            b',' => {
                push_tok(&mut items, &s[start..i]);
                start = i + 1;
            }
            b']' => {
                push_tok(&mut items, &s[start..i]);
                *rest = &s[i + 1..];
                return items;
            }
            _ => {}
        }
        i += 1;
    }
    *rest = "";
    items
}

/// Parses a single- or multi-document macOS `.tbd` v4 file for `want_target` (e.g. `"x86_64-macos"`).
/// Returns `(first_install_name, exported_symbols, external_reexport_paths)`.
fn parse_tbd(text: &str, want_target: &str) -> TbdEntry {
    let mut first_install: Option<String> = None;
    let mut inline_installs: FxSet<String> = FxSet::default();
    let mut syms: FxSet<String> = FxSet::with_capacity_and_hasher(text.len() / 24, Default::default());
    let mut reexports: Vec<String> = vec![];
    let target_ok = |targets: &[&str]| {
        targets.iter().any(|t| *t == want_target || (want_target == "arm64" && matches!(*t, "arm64-macos" | "arm64e-macos")))
    };

    for doc in text.split("--- !tapi-tbd").skip(1) {
        let doc = doc.split("\n...").next().unwrap_or(doc);
        if let Some(pos) = doc.find("install-name:") {
            let line = doc[pos + "install-name:".len()..].lines().next().unwrap_or("").trim();
            let name = line.trim_matches('\'').trim_matches('"').to_string();
            if !name.is_empty() {
                if first_install.is_none() {
                    first_install = Some(name.clone());
                }
                inline_installs.insert(name);
            }
        }
        let mut section: u8 = 0; // 1 = exports, 2 = reexported-libraries
        let mut active = false;
        let mut rest = doc;
        while !rest.is_empty() {
            let nl = rest.find('\n').map_or(rest.len(), |k| k + 1);
            let line = &rest[..nl];
            let trimmed = line.trim_start();
            let indent = line.len() - trimmed.len();
            if indent == 0 {
                if trimmed.starts_with("exports:") {
                    section = 1;
                    active = false;
                } else if trimmed.starts_with("reexported-libraries:") {
                    section = 2;
                    active = false;
                } else if !trimmed.is_empty() && !trimmed.starts_with('#') {
                    section = 0;
                    active = false;
                }
                rest = &rest[nl..];
                continue;
            }
            if section != 0 {
                if let Some(after) = trimmed.strip_prefix("- targets:").or_else(|| trimmed.strip_prefix("targets:")) {
                    let mut slice = &rest[rest.len() - after.len() - (rest.len() - nl)..];
                    let list = take_bracket_list(&mut slice);
                    active = target_ok(&list);
                    rest = slice;
                    continue;
                }
                if active && section == 1 {
                    if let Some(key) = ["symbols:", "objc-classes:", "objc-ivars:"].into_iter().find(|k| trimmed.starts_with(k)) {
                        let start = (line.len() - trimmed.len()) + key.len();
                        let mut slice = &rest[start..];
                        let list = take_bracket_list(&mut slice);
                        for item in list {
                            if item.starts_with("$ld$") {
                                continue;
                            }
                            match key {
                                "symbols:" => {
                                    syms.insert(item.to_string());
                                }
                                "objc-classes:" => {
                                    let cls = item.strip_prefix('_').unwrap_or(item);
                                    syms.insert(format!("_OBJC_CLASS_$_{cls}"));
                                    syms.insert(format!("_OBJC_METACLASS_$_{cls}"));
                                }
                                _ => {
                                    let ivar = item.strip_prefix('_').unwrap_or(item);
                                    syms.insert(format!("_OBJC_IVAR_$_{ivar}"));
                                }
                            }
                        }
                        rest = slice;
                        continue;
                    }
                } else if active && section == 2 && trimmed.starts_with("libraries:") {
                    let start = (line.len() - trimmed.len()) + "libraries:".len();
                    let mut slice = &rest[start..];
                    for lib in take_bracket_list(&mut slice) {
                        reexports.push(lib.to_string());
                    }
                    rest = slice;
                    continue;
                }
            }
            rest = &rest[nl..];
        }
    }
    reexports.retain(|p| !inline_installs.contains(p));
    (first_install, syms, reexports)
}

/// Maps an install-name path like `/usr/lib/libobjc.A.dylib` or
/// `/System/Library/Frameworks/CoreFoundation.framework/Versions/A/CoreFoundation` to its SDK `.tbd` file.
fn sdk_tbd_for_install(sdk: &Path, install: &str) -> Option<PathBuf> {
    let rel = install.trim_start_matches('/');
    if let Some(stem) = rel.strip_suffix(".dylib") {
        let p = sdk.join(format!("{stem}.tbd"));
        if p.is_file() {
            return Some(p);
        }
    }
    let p = sdk.join(format!("{rel}.tbd"));
    if p.is_file() {
        return Some(p);
    }
    if let Some((prefix, _)) = rel.split_once(".framework/") {
        let name = prefix.rsplit('/').next().unwrap_or(prefix);
        let p = sdk.join(format!("{prefix}.framework/{name}.tbd"));
        if p.is_file() {
            return Some(p);
        }
    }
    None
}

fn is_libsystem_install(install: &str) -> bool {
    install == "/usr/lib/libSystem.B.dylib" || install.starts_with("/usr/lib/system/libsystem_")
}

fn tbd_get<'a>(path: &Path, want_target: &str, cache: &'a mut TbdCache) -> Option<&'a TbdEntry> {
    if !cache.contains_key(path) {
        let text = std::fs::read_to_string(path).ok()?;
        let parsed = parse_tbd(&text, want_target);
        cache.insert(path.to_path_buf(), parsed);
    }
    cache.get(path)
}

pub(super) fn load_tbd_exports_cached(
    path: &Path,
    sdk: &Path,
    want_target: &str,
    cache: &mut TbdCache,
) -> Option<(Option<String>, FxSet<String>)> {
    let (install, mut syms, mut queue) = {
        let entry = tbd_get(path, want_target, cache)?;
        (entry.0.clone(), entry.1.clone(), entry.2.clone())
    };
    let skip_libsystem = install.as_deref() != Some("/usr/lib/libSystem.B.dylib");
    let mut visited: FxSet<String> = install.iter().cloned().collect();
    while let Some(reexp) = queue.pop() {
        if (skip_libsystem && is_libsystem_install(&reexp)) || !visited.insert(reexp.clone()) || visited.len() > 64 {
            continue;
        }
        if let Some(p) = sdk_tbd_for_install(sdk, &reexp)
            && let Some((_, more_syms, more_re)) = tbd_get(&p, want_target, cache)
        {
            syms.reserve(more_syms.len());
            syms.extend(more_syms.iter().cloned());
            queue.extend(more_re.iter().cloned());
        }
    }
    Some((install, syms))
}

/// Cached `x86_64-macos` exported symbol set of `/usr/lib/libSystem.B.tbd` (including all inline re-exported
/// `libsystem_*.dylib` documents), avoiding host ARM64 `dlopen`/`dlsym` when cross-compiling `x86_64-apple-darwin`.
pub fn libsystem_tbd_exports(arch: concorde_load::Arch) -> Option<&'static FxSet<String>> {
    match arch {
        concorde_load::Arch::X86_64 => {
            static X86_SYMS: std::sync::OnceLock<Option<FxSet<String>>> = std::sync::OnceLock::new();
            X86_SYMS
                .get_or_init(|| {
                    let sdk = sdk_root()?;
                    let mut cache = TbdCache::default();
                    load_tbd_exports_cached(&sdk.join("usr/lib/libSystem.B.tbd"), sdk, "x86_64-macos", &mut cache)
                        .map(|(_, syms)| syms)
                })
                .as_ref()
        }
        concorde_load::Arch::Aarch64 => None,
    }
}
