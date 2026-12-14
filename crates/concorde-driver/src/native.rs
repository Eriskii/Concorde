//! Native dynamic libraries and macOS `.framework`s besides libSystem: `-l NAME`, `-l framework=NAME`, `-L`, `-F`,
//! and user/library crates' `#[link(name = "..")]` / `#[link(name = "..", kind = "framework")]` attributes.
//!
//! - On-disk dylibs and frameworks (found in `-L`/`-F` or `/usr/lib`) are never loaded into the compiler: their
//!   exported symbols are parsed from their Mach-O export trie (`LC_DYLD_EXPORTS_TRIE` / `LC_DYLD_INFO(_ONLY)`).
//! - macOS 11+ dyld-shared-cache system frameworks (`/System/Library/Frameworks/<Name>.framework/<Name>`,
//!   `/Library/Frameworks`, `/System/Library/PrivateFrameworks`) and system dylibs (`/usr/lib/lib<Name>.dylib`, e.g.
//!   `objc`, `iconv`, `z`, `c++`, `resolv`, `bsm`) do not exist as files on disk (`Path::exists()` is false): we probe
//!   them directly with `dlopen(RTLD_LAZY | RTLD_LOCAL)`, record their canonical install path (`_dyld_get_image_name`)
//!   into `ModuleBuf::dylibs` (`LC_LOAD_DYLIB` ordinals 2, 3, ...), and inspect their live in-memory export trie (plus
//!   transitive `LC_REEXPORT_DYLIB`s) so two-level namespace symbol bindings always target the exact exporting image.
//! - Static archives (`.a`, e.g. `-l static=blake3_neon` compiled by `cc` into `OUT_DIR`) are converted once into a
//!   cached, atomically-written, ad-hoc-signed wrapper dylib (`lib<name>.<hash>.concorde.dylib`) via
//!   `/usr/bin/clang -dynamiclib -Xlinker -force_load -Xlinker <archive> -Xlinker -undefined -Xlinker dynamic_lookup`,
//!   then linked through the normal `LC_LOAD_DYLIB` + export-trie path (supporting both Rust -> C calls and C -> Rust
//!   callbacks against `LC_DYLD_EXPORTS_TRIE`).

use concorde_check::facts::Facts;
use concorde_cpu::FxSet;
use concorde_expand::driver::Expander;
use concorde_lower::inst::LibKrate;
use concorde_resolve::consts::dk;
use concorde_syntax::parse::Ast;
use concorde_ty::solve_cpu::World;
#[cfg(target_vendor = "apple")]
use std::ffi::CStr;
use std::ffi::CString;
use std::path::Path;

/// Libraries libSystem re-exports (every Concorde executable links `/usr/lib/libSystem.B.dylib` as ordinal 1).
/// Note: `resolv` is intentionally excluded because `libSystem.B.dylib` does not export `res_9_*`; `/usr/lib/libresolv.dylib`
/// lives in the dyld shared cache and resolves cleanly via `dlopen`.
const SYSTEM_LIBS: &[&str] = &["c", "System", "System.B", "m", "dl", "pthread", "util", "dispatch"];

/// Whether `name` is provided by `/usr/lib/libSystem.B.dylib` (ordinal 1), including `/usr/lib/system/libsystem_*.dylib`
/// sub-libraries such as `block2`'s `-l dylib=system_blocks` that dyld forbids linking directly.
fn is_system_lib(name: &str) -> bool {
    SYSTEM_LIBS.contains(&name) || name.starts_with("system_")
}

/// Whether `path` may live inside macOS 11+'s dyld shared cache (no on-disk file, resolved via `dlopen`).
fn is_shared_cache_path(path: &str) -> bool {
    path.starts_with("/System/") || path.starts_with("/Library/Frameworks/") || path.starts_with("/usr/lib/")
}

/// Standard macOS framework search directories (probed after `-F` and `-L` directories).
const SYSTEM_FRAMEWORK_DIRS: &[&str] =
    &["/System/Library/Frameworks", "/Library/Frameworks", "/System/Library/PrivateFrameworks"];

/// Extracts macOS framework names from live `#[link(name = "..", kind = "framework")]` attributes (including
/// `#[cfg_attr(..., link(...))]` whose predicate held) on `extern` blocks of the user and loaded library crates.
pub fn link_frameworks(ast: &Ast, ex: &Expander, facts: &Facts, sw: &World, libs: &[LibKrate]) -> Vec<String> {
    let mut out = vec![];
    let (head, size, payload) = (ast.head.as_slice(), ast.size.as_slice(), ast.payload.as_slice());
    let (tok_lo, tok_hi) = (ast.tok_lo.as_slice(), ast.tok_hi.as_slice());
    let in_crates = |d: u32| {
        facts.krate.get(d as usize).is_some_and(|&k| libs.iter().any(|l| l.krate == k))
    };
    for d in 0..sw.defs.len() as u32 {
        if sw.kind(d) != dk::FOREIGN_MOD || !in_crates(d) {
            continue;
        }
        let node = sw.defs[d as usize].node as usize;
        if node >= ast.n_nodes {
            continue;
        }
        let end = (node + size[node] as usize).min(ast.n_nodes);
        let mut c = node + 1;
        while c < end {
            let at = c;
            c += size[at].max(1) as usize;
            if concorde_syntax::ast::kind_of(head[at]) != concorde_syntax::ast::ATTR {
                continue;
            }
            if !facts.syms.get(payload[at] as usize).is_some_and(|s| s == "link") {
                continue;
            }
            let (lo, hi) = (tok_lo[at] as usize, tok_hi[at] as usize);
            let mut toks = Vec::with_capacity(hi.saturating_sub(lo));
            for t in lo..hi {
                let (Some(&a), Some(&b)) = (ex.toks.lo.get(t), ex.toks.hi.get(t)) else { break };
                toks.push(String::from_utf8_lossy(ex.src.text(a, b)).into_owned());
            }
            for fw in parse_link_framework_attrs(&toks) {
                if !out.contains(&fw) {
                    out.push(fw);
                }
            }
        }
    }
    out
}

/// Extracts framework names from a tokenized `#[link(...)]` or `#[cfg_attr(..., link(...))]` attribute.
fn parse_link_framework_attrs(toks: &[String]) -> Vec<String> {
    let mut out = vec![];
    let mut i = 0;
    while i + 1 < toks.len() {
        if toks[i] == "link" && toks[i + 1] == "(" {
            let mut depth = 1usize;
            let start = i + 2;
            let mut j = start;
            while j < toks.len() && depth > 0 {
                match toks[j].as_str() {
                    "(" => depth += 1,
                    ")" => depth -= 1,
                    _ => {}
                }
                j += 1;
            }
            let inner = &toks[start..j.saturating_sub(1)];
            let (mut name, mut is_fw) = (None, false);
            let mut k = 0;
            while k + 2 < inner.len() {
                if inner[k + 1] == "="
                    && let Some(val) = unquote_str(&inner[k + 2])
                {
                    if inner[k] == "name" {
                        name = Some(val.to_string());
                    } else if inner[k] == "kind" && val == "framework" {
                        is_fw = true;
                    }
                    k += 3;
                    continue;
                }
                k += 1;
            }
            if is_fw && let Some(n) = name {
                out.push(n);
            }
            i = j;
        } else {
            i += 1;
        }
    }
    out
}

fn unquote_str(tok: &str) -> Option<&str> {
    tok.strip_prefix('"').and_then(|s| s.strip_suffix('"'))
}

/// The native libraries and frameworks of a program, in bind-ordinal order (2, 3, ..), and what each exports.
#[derive(Default)]
pub struct NativeLibs {
    /// Install names (`LC_LOAD_DYLIB` paths).
    pub paths: Vec<String>,
    exports: Vec<Exports>,
}

enum Exports {
    /// Exported symbol names (with leading underscore) parsed from an on-disk Mach-O's export trie.
    Trie(FxSet<String>),
    /// A dyld-shared-cache image loaded via `dlopen`: its `dlopen` handle plus zero-copy `(ptr, len)` views of its
    /// own `LC_DYLD_EXPORTS_TRIE` (`direct`, checked first so direct owners win over umbrella re-exports) and any
    /// transitive `LC_REEXPORT_DYLIB` tries (`reexports`, checked second).
    Shared { handle: usize, direct: Option<(usize, usize)>, reexports: Vec<(usize, usize)> },
}

impl NativeLibs {
    /// Finds native libraries `names` (system libs skipped, each once) in `dirs` then `/usr/lib`, and macOS frameworks
    /// `frameworks` in `framework_dirs`, `dirs`, then the standard macOS framework directories.
    pub fn find(
        names: &[String],
        dirs: &[String],
        frameworks: &[String],
        framework_dirs: &[String],
    ) -> Result<NativeLibs, String> {
        let mut out = NativeLibs::default();
        for name in names {
            if is_system_lib(name) {
                continue;
            }
            out.add_dylib(name, dirs)?;
        }
        for name in frameworks {
            out.add_framework(name, framework_dirs, dirs)?;
        }
        Ok(out)
    }

    fn add_on_disk_dylib(&mut self, path: String) -> Result<(), String> {
        if self.paths.contains(&path) {
            return Ok(());
        }
        let bytes = std::fs::read(&path).map_err(|e| format!("reading {path}: {e}"))?;
        let exports = Exports::Trie(export_names(&bytes).map_err(|e| format!("{path}: {e}"))?);
        self.paths.push(path);
        self.exports.push(exports);
        Ok(())
    }

    fn add_dylib(&mut self, name: &str, dirs: &[String]) -> Result<(), String> {
        let file = if name.ends_with(".dylib") { name.to_string() } else { format!("lib{name}.dylib") };
        if let Some(p) = dirs.iter().map(|d| Path::new(d).join(&file)).find(|p| p.is_file()) {
            let path = p.canonicalize().unwrap_or(p).to_string_lossy().into_owned();
            return self.add_on_disk_dylib(path);
        }
        // Check explicit `-L` directories for static archives (`lib<name>.a`) BEFORE `/usr/lib/` so bundled static
        // archives (e.g. `blake3_neon`, bundled `sqlite3`/`z`) take precedence over macOS system dylibs.
        let archive_file = if name.ends_with(".a") { name.to_string() } else { format!("lib{name}.a") };
        if let Some(p) = dirs.iter().map(|d| Path::new(d).join(&archive_file)).find(|p| p.is_file()) {
            let dylib = static_archive_to_dylib(&p)?;
            return self.add_on_disk_dylib(dylib);
        }
        // System dylibs in `/usr/lib`: may be on disk or only in the macOS 11+ dyld shared cache (`dlopen` works even
        // when `Path::exists()` is false). Try `lib<name>.dylib`, then versioned `lib<name>.A.dylib` fallback.
        let mut candidates = vec![format!("/usr/lib/{file}")];
        if !name.ends_with(".dylib") {
            candidates.push(format!("/usr/lib/lib{name}.A.dylib"));
        }
        for cand in &candidates {
            if self.paths.iter().any(|p| image_matches(cand, p)) {
                return Ok(());
            }
            if Path::new(cand).is_file() {
                return self.add_on_disk_dylib(cand.clone());
            }
            if let Some((canon, exports)) = dlopen_shared(cand)? {
                if !self.paths.contains(&canon) {
                    self.paths.push(canon);
                    self.exports.push(exports);
                }
                return Ok(());
            }
        }
        Err(format!("could not find native library `{name}` ({file} or {archive_file} in the -L directories or /usr/lib)"))
    }

    fn add_framework(&mut self, name: &str, framework_dirs: &[String], lib_dirs: &[String]) -> Result<(), String> {
        let rel = format!("{name}.framework/{name}");
        let mut candidates: Vec<String> = vec![];
        for d in framework_dirs.iter().chain(lib_dirs.iter()) {
            let c = Path::new(d).join(&rel).to_string_lossy().into_owned();
            if !candidates.contains(&c) {
                candidates.push(c);
            }
        }
        for d in SYSTEM_FRAMEWORK_DIRS {
            let c = format!("{d}/{rel}");
            if !candidates.contains(&c) {
                candidates.push(c);
            }
        }
        for cand in &candidates {
            if self.paths.iter().any(|p| image_matches(cand, p)) {
                return Ok(());
            }
            if Path::new(cand).is_file() {
                let path = Path::new(cand).canonicalize().map_or_else(|_| cand.clone(), |p| p.to_string_lossy().into_owned());
                if self.paths.contains(&path) {
                    return Ok(());
                }
                let bytes = std::fs::read(&path).map_err(|e| format!("reading {path}: {e}"))?;
                let exports = match export_names(&bytes) {
                    Ok(names) => Exports::Trie(names),
                    Err(_) => match dlopen_shared(&path)? {
                        Some((_, e)) => e,
                        None => return Err(format!("{path}: no export trie and dlopen failed")),
                    },
                };
                self.paths.push(path);
                self.exports.push(exports);
                return Ok(());
            }
            // macOS 11+ system frameworks live in the dyld shared cache (`Path::exists()` is false, `dlopen` succeeds).
            // Skip probing non-existent paths inside user `-L`/`-F` build directories (e.g. `target/*/deps`).
            if is_shared_cache_path(cand)
                && let Some((canon, exports)) = dlopen_shared(cand)?
            {
                if !self.paths.contains(&canon) {
                    self.paths.push(canon);
                    self.exports.push(exports);
                }
                return Ok(());
            }
        }
        Err(format!(
            "could not find macOS framework `{name}` ({rel} in -F/-L directories or /System/Library/Frameworks)"
        ))
    }

    pub fn is_empty(&self) -> bool {
        self.paths.is_empty()
    }

    /// The bind ordinal of the first library/framework that exports `sym` (with its leading underscore): 2 for the first.
    /// Pass 1a checks direct export tries (on-disk tries and each image's own dyld-shared-cache `LC_DYLD_EXPORTS_TRIE`),
    /// Pass 1b checks transitive `LC_REEXPORT_DYLIB` tries (e.g. `Cocoa -> AppKit`), and Pass 2 falls back to `dlsym`
    /// for any handle whose in-memory trie was unavailable.
    pub fn ordinal_of(&self, sym: &str) -> Option<u8> {
        let sym_bytes = sym.as_bytes();
        let trie_has = |ptr: usize, len: usize| {
            // SAFETY: live read-only `__LINKEDIT` export trie in the dyld shared cache, pinned for process life.
            let slice = unsafe { std::slice::from_raw_parts(ptr as *const u8, len) };
            trie_contains(slice, sym_bytes)
        };
        // Pass 1a: direct export trie match (on-disk or own dyld-shared-cache trie).
        for (i, e) in self.exports.iter().enumerate() {
            let hit = match e {
                Exports::Trie(s) => s.contains(sym),
                Exports::Shared { direct: Some((ptr, len)), .. } => trie_has(*ptr, *len),
                Exports::Shared { direct: None, .. } => false,
            };
            if hit {
                return u8::try_from(i + 2).ok();
            }
        }
        // Pass 1b: transitive `LC_REEXPORT_DYLIB` export trie match (umbrella frameworks).
        for (i, e) in self.exports.iter().enumerate() {
            let Exports::Shared { reexports, .. } = e else { continue };
            if reexports.iter().any(|&(ptr, len)| trie_has(ptr, len)) {
                return u8::try_from(i + 2).ok();
            }
        }
        // Pass 2: fallback `dlsym` for any `Shared` image without an in-memory trie.
        let c = CString::new(sym.strip_prefix('_').unwrap_or(sym)).ok()?;
        let mut fallback = None;
        for (i, e) in self.exports.iter().enumerate() {
            let Exports::Shared { handle, direct, reexports } = e else { continue };
            if direct.is_some() || !reexports.is_empty() {
                continue;
            }
            // SAFETY: symbol lookup in a loaded image.
            let p = unsafe { libc::dlsym(*handle as *mut libc::c_void, c.as_ptr()) };
            if !p.is_null() {
                if dladdr_matches(p, &self.paths[i]) {
                    return u8::try_from(i + 2).ok();
                }
                fallback.get_or_insert(i);
            }
        }
        fallback.and_then(|i| u8::try_from(i + 2).ok())
    }
}

/// Converts a static archive (`lib<name>.a`) into a cached, atomically-written, ad-hoc-signed Mach-O wrapper dylib
/// (`lib<name>.<hash>.concorde.dylib`) using `/usr/bin/clang -dynamiclib -Xlinker -force_load`. Uses `-undefined
/// dynamic_lookup` so both system/framework references and C -> Rust callbacks (resolved against the executable's
/// `LC_DYLD_EXPORTS_TRIE`) bind cleanly at load time.
fn static_archive_to_dylib(archive: &Path) -> Result<String, String> {
    let canon = archive.canonicalize().unwrap_or_else(|_| archive.to_path_buf());
    let meta = std::fs::metadata(&canon).map_err(|e| format!("reading {}: {e}", canon.display()))?;
    let len = meta.len();
    let mtime = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map_or(0u128, |d| d.as_nanos());
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut mix = |bytes: &[u8]| {
        for &b in bytes {
            h ^= b as u64;
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
    };
    mix(canon.to_string_lossy().as_bytes());
    mix(&len.to_le_bytes());
    mix(&mtime.to_le_bytes());
    let raw_name = canon.file_name().and_then(|s| s.to_str()).unwrap_or("static");
    let stem = raw_name.strip_suffix(".a").unwrap_or(raw_name);
    let stem = stem.strip_prefix("lib").unwrap_or(stem);
    let dylib_name = format!("lib{stem}.{h:016x}.concorde.dylib");
    let primary_dir = canon.parent().map(Path::to_path_buf);
    if let Some(dir) = &primary_dir {
        let p = dir.join(&dylib_name);
        if p.is_file() {
            return Ok(p.canonicalize().unwrap_or(p).to_string_lossy().into_owned());
        }
    }
    let fallback_dir = std::env::temp_dir().join("concorde-static-libs");
    let fb = fallback_dir.join(&dylib_name);
    if fb.is_file() {
        return Ok(fb.canonicalize().unwrap_or(fb).to_string_lossy().into_owned());
    }
    static TMP_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let seq = TMP_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let tmp_name = format!("{dylib_name}.tmp.{}.{seq}", std::process::id());
    let out_dir = match primary_dir {
        Some(dir) if std::fs::OpenOptions::new().write(true).create_new(true).open(dir.join(&tmp_name)).is_ok() => {
            let _ = std::fs::remove_file(dir.join(&tmp_name));
            dir
        }
        _ => {
            std::fs::create_dir_all(&fallback_dir)
                .map_err(|e| format!("creating {}: {e}", fallback_dir.display()))?;
            fallback_dir
        }
    };
    let final_dir = out_dir.canonicalize().unwrap_or(out_dir);
    let final_path = final_dir.join(&dylib_name);
    let tmp_path = final_dir.join(&tmp_name);
    let final_str = final_path.to_string_lossy().into_owned();
    let out = std::process::Command::new("/usr/bin/clang")
        .args(["-dynamiclib", "-arch", "arm64", "-Xlinker", "-force_load", "-Xlinker"])
        .arg(&canon)
        .args(["-Xlinker", "-undefined", "-Xlinker", "dynamic_lookup", "-install_name"])
        .arg(&final_str)
        .arg("-o")
        .arg(&tmp_path)
        .output()
        .map_err(|e| format!("invoking /usr/bin/clang for {}: {e}", canon.display()))?;
    if !out.status.success() {
        let _ = std::fs::remove_file(&tmp_path);
        let err = String::from_utf8_lossy(&out.stderr);
        return Err(format!("linking static archive `{}` into dylib failed: {}", canon.display(), err.trim()));
    }
    if let Err(e) = std::fs::rename(&tmp_path, &final_path) {
        let _ = std::fs::remove_file(&tmp_path);
        if !final_path.is_file() {
            return Err(format!("moving {} to {final_str}: {e}", tmp_path.display()));
        }
    }
    Ok(final_str)
}

/// Probes `path` via `dlopen(RTLD_LAZY | RTLD_LOCAL)` without checking `Path::exists()` (required for macOS 11+
/// dyld-shared-cache frameworks and system dylibs). Returns `(canonical_install_path, Exports::Shared)` on success.
fn dlopen_shared(path: &str) -> Result<Option<(String, Exports)>, String> {
    let c = CString::new(path).map_err(|e| e.to_string())?;
    // SAFETY: probes a system dylib or framework in the dyld shared cache.
    let h = unsafe { libc::dlopen(c.as_ptr(), libc::RTLD_LAZY | libc::RTLD_LOCAL) } as usize;
    if h == 0 {
        return Ok(None);
    }
    let (canon, direct, reexports) = inspect_loaded_image(path);
    Ok(Some((canon, Exports::Shared { handle: h, direct, reexports })))
}

/// Whether `loaded` (an image path reported by dyld, e.g. `/usr/lib/libobjc.A.dylib` or
/// `/System/Library/Frameworks/CoreFoundation.framework/Versions/A/CoreFoundation`) is the image requested by `req`.
fn image_matches(req: &str, loaded: &str) -> bool {
    if req == loaded {
        return true;
    }
    // Framework symlink: `<dir>/<Name>.framework/<Name>` -> `<dir>/<Name>.framework/Versions/<V>/<Name>`.
    if let Some((prefix, tail)) = req.rsplit_once(".framework/") {
        let fw_dir = format!("{prefix}.framework/");
        let fw_end = format!("/{tail}");
        return loaded.starts_with(&fw_dir) && loaded.ends_with(&fw_end);
    }
    // Versioned system dylib: `/usr/lib/libfoo.dylib` -> `/usr/lib/libfoo.A.dylib` or `/usr/lib/libfoo.1.dylib`.
    if let Some(stem) = req.strip_suffix(".dylib") {
        let dot = format!("{stem}.");
        return loaded.starts_with(&dot) && loaded.ends_with(".dylib");
    }
    false
}

#[cfg(target_vendor = "apple")]
fn dladdr_matches(ptr: *const libc::c_void, path: &str) -> bool {
    let mut info: libc::Dl_info = unsafe { std::mem::zeroed() };
    // SAFETY: `ptr` came from `dlsym`; `info` is valid writable storage.
    if unsafe { libc::dladdr(ptr, &mut info) } == 0 || info.dli_fname.is_null() {
        return false;
    }
    // SAFETY: dyld guarantees `dli_fname` is a NUL-terminated C string.
    let owner = unsafe { CStr::from_ptr(info.dli_fname) }.to_string_lossy();
    image_matches(path, &owner)
}

#[cfg(not(target_vendor = "apple"))]
fn dladdr_matches(_ptr: *const libc::c_void, _path: &str) -> bool {
    false
}

#[cfg(target_vendor = "apple")]
unsafe extern "C" {
    fn _dyld_image_count() -> u32;
    fn _dyld_get_image_name(image_index: u32) -> *const libc::c_char;
    fn _dyld_get_image_header(image_index: u32) -> *const u8;
    fn _dyld_get_image_vmaddr_slide(image_index: u32) -> isize;
}

/// Finds the canonical install name and live in-memory export tries (including transitive `LC_REEXPORT_DYLIB`s, such
/// as `Cocoa -> AppKit` or `AppKit -> Foundation`) of a loaded macOS image matching `req`.
#[cfg(target_vendor = "apple")]
fn inspect_loaded_image(req: &str) -> (String, Option<(usize, usize)>, Vec<(usize, usize)>) {
    // Snapshot loaded images once with zero-copy `&str` names (`_dyld_get_image_name` returns static C strings).
    let count = unsafe { _dyld_image_count() };
    let mut images: Vec<(&str, *const u8, isize)> = Vec::with_capacity(count as usize);
    for i in 0..count {
        let name_ptr = unsafe { _dyld_get_image_name(i) };
        let hdr = unsafe { _dyld_get_image_header(i) };
        if name_ptr.is_null() || hdr.is_null() {
            continue;
        }
        let slide = unsafe { _dyld_get_image_vmaddr_slide(i) };
        // SAFETY: dyld returns a static NUL-terminated C string for each loaded image.
        let Ok(name) = unsafe { CStr::from_ptr(name_ptr) }.to_str() else { continue };
        images.push((name, hdr, slide));
    }
    let Some(root_idx) = images.iter().position(|(name, _, _)| image_matches(req, name)) else {
        return (req.to_string(), None, vec![]);
    };
    let canon = images[root_idx].0.to_string();
    let (direct, root_reexports) = parse_in_memory_macho(images[root_idx].1, images[root_idx].2);
    let mut reexports = vec![];
    let mut visited: FxSet<usize> = FxSet::default();
    visited.insert(root_idx);
    let mut queue = vec![];
    for target in root_reexports {
        if let Some(j) = images.iter().position(|(n, _, _)| image_matches(&target, n)) {
            queue.push(j);
        }
    }
    while let Some(idx) = queue.pop() {
        if !visited.insert(idx) || visited.len() > 64 {
            continue;
        }
        let (_, hdr, slide) = &images[idx];
        let (trie, more) = parse_in_memory_macho(*hdr, *slide);
        if let Some(t) = trie {
            reexports.push(t);
        }
        for target in more {
            if let Some(j) = images.iter().position(|(n, _, _)| image_matches(&target, n)) {
                queue.push(j);
            }
        }
    }
    (canon, direct, reexports)
}

#[cfg(not(target_vendor = "apple"))]
fn inspect_loaded_image(req: &str) -> (String, Option<(usize, usize)>, Vec<(usize, usize)>) {
    (req.to_string(), None, vec![])
}

/// Reads an in-memory 64-bit Mach-O header's `LC_DYLD_EXPORTS_TRIE` (or `LC_DYLD_INFO(_ONLY)`) address/length and any
/// `LC_REEXPORT_DYLIB` paths.
#[cfg(target_vendor = "apple")]
fn parse_in_memory_macho(hdr: *const u8, slide: isize) -> (Option<(usize, usize)>, Vec<String>) {
    // SAFETY: `hdr` is a live `mach_header_64` mapped by dyld for the lifetime of the process.
    let read_u32 = |off: usize| -> u32 {
        let mut b = [0u8; 4];
        unsafe { std::ptr::copy_nonoverlapping(hdr.add(off), b.as_mut_ptr(), 4) };
        u32::from_le_bytes(b)
    };
    let read_u64 = |off: usize| -> u64 {
        let mut b = [0u8; 8];
        unsafe { std::ptr::copy_nonoverlapping(hdr.add(off), b.as_mut_ptr(), 8) };
        u64::from_le_bytes(b)
    };
    if read_u32(0) != 0xFEED_FACF {
        return (None, vec![]);
    }
    let ncmds = read_u32(16).min(4096);
    let mut at = 32usize;
    let (mut linkedit_vm, mut linkedit_foff) = (0u64, 0u64);
    let (mut trie_off, mut trie_size) = (0u64, 0usize);
    let mut reexports = vec![];
    for _ in 0..ncmds {
        let cmd = read_u32(at);
        let cmdsize = read_u32(at + 4) as usize;
        if cmdsize < 8 {
            break;
        }
        match cmd {
            // LC_SEGMENT_64
            0x19 if cmdsize >= 56 => {
                let mut seg = [0u8; 16];
                unsafe { std::ptr::copy_nonoverlapping(hdr.add(at + 8), seg.as_mut_ptr(), 16) };
                if seg.starts_with(b"__LINKEDIT\0") {
                    linkedit_vm = read_u64(at + 24);
                    linkedit_foff = read_u64(at + 40);
                }
            }
            // LC_DYLD_EXPORTS_TRIE
            0x8000_0033 if cmdsize >= 16 => {
                trie_off = read_u32(at + 8) as u64;
                trie_size = read_u32(at + 12) as usize;
            }
            // LC_DYLD_INFO / LC_DYLD_INFO_ONLY
            0x22 | 0x8000_0022 if cmdsize >= 48 => {
                trie_off = read_u32(at + 40) as u64;
                trie_size = read_u32(at + 44) as usize;
            }
            // LC_REEXPORT_DYLIB
            0x8000_001F if cmdsize >= 12 => {
                let name_off = read_u32(at + 8) as usize;
                if name_off < cmdsize {
                    // SAFETY: dyld guarantees a NUL-terminated path inside the load command.
                    let s = unsafe { CStr::from_ptr(hdr.add(at + name_off) as *const libc::c_char) };
                    reexports.push(s.to_string_lossy().into_owned());
                }
            }
            _ => {}
        }
        at += cmdsize;
    }
    let trie = if trie_size > 0 && linkedit_vm != 0 {
        let base = (linkedit_vm as i128 + slide as i128 - linkedit_foff as i128 + trie_off as i128) as usize;
        Some((base, trie_size))
    } else {
        None
    };
    (trie, reexports)
}

/// Looks up one symbol `sym` (with leading underscore) in a Mach-O export trie without allocating.
fn trie_contains(t: &[u8], sym: &[u8]) -> bool {
    let mut pos = 0usize;
    let mut rem = sym;
    let max_steps = sym.len() + 64;
    for _ in 0..max_steps {
        let Ok(term) = uleb(t, &mut pos) else { return false };
        if rem.is_empty() {
            return term > 0;
        }
        let Some(next_pos) = pos.checked_add(term as usize) else { return false };
        pos = next_pos;
        let Some(&kids) = t.get(pos) else { return false };
        pos += 1;
        let mut matched = false;
        for _ in 0..kids {
            let Some(rel_end) = t.get(pos..).and_then(|s| s.iter().position(|&c| c == 0)) else {
                return false;
            };
            let edge = &t[pos..pos + rel_end];
            pos += rel_end + 1;
            let Ok(child) = uleb(t, &mut pos) else { return false };
            if rem.starts_with(edge) {
                if child as usize >= t.len() {
                    return false;
                }
                rem = &rem[edge.len()..];
                pos = child as usize;
                matched = true;
                break;
            }
        }
        if !matched {
            return false;
        }
    }
    false
}

fn uleb(b: &[u8], at: &mut usize) -> Result<u64, String> {
    let mut v = 0u64;
    for shift in (0..64).step_by(7) {
        let x = *b.get(*at).ok_or("export trie: truncated")?;
        *at += 1;
        v |= ((x & 0x7f) as u64) << shift;
        if x & 0x80 == 0 {
            return Ok(v);
        }
    }
    Err("export trie: overlong number".into())
}

fn u32_at(b: &[u8], at: usize) -> Result<u32, String> {
    Ok(u32::from_le_bytes(b.get(at..at + 4).ok_or("truncated Mach-O")?.try_into().unwrap()))
}

/// The exported symbol names of a 64-bit arm64 Mach-O dylib (thin or inside a universal file), from its export trie
/// (`LC_DYLD_EXPORTS_TRIE` or `LC_DYLD_INFO(_ONLY)`).
fn export_names(file: &[u8]) -> Result<FxSet<String>, String> {
    // A universal file: the arm64 slice (CPU_TYPE_ARM64 = 0x0100000c), big-endian headers.
    let b = if file.get(..4) == Some(&[0xca, 0xfe, 0xba, 0xbe]) {
        let be = |at: usize| -> Result<u32, String> {
            Ok(u32::from_be_bytes(file.get(at..at + 4).ok_or("truncated universal header")?.try_into().unwrap()))
        };
        let n = be(4)? as usize;
        let slice = (0..n.min(16))
            .map(|i| 8 + 20 * i)
            .find(|&a| be(a).is_ok_and(|c| c == 0x0100_000c))
            .ok_or("no arm64 slice")?;
        let (off, size) = (be(slice + 8)? as usize, be(slice + 12)? as usize);
        file.get(off..off + size).ok_or("truncated arm64 slice")?
    } else {
        file
    };
    if u32_at(b, 0)? != 0xFEED_FACF {
        return Err("not a 64-bit Mach-O file".into());
    }
    let (ncmds, mut at) = (u32_at(b, 16)?, 32usize);
    let mut trie = None;
    for _ in 0..ncmds.min(4096) {
        let (cmd, size) = (u32_at(b, at)?, u32_at(b, at + 4)? as usize);
        match cmd {
            // LC_DYLD_EXPORTS_TRIE: linkedit_data_command {dataoff, datasize}.
            0x8000_0033 => trie = Some((u32_at(b, at + 8)? as usize, u32_at(b, at + 12)? as usize)),
            // LC_DYLD_INFO(_ONLY): export_off, export_size at the end.
            0x22 | 0x8000_0022 => trie = Some((u32_at(b, at + 40)? as usize, u32_at(b, at + 44)? as usize)),
            _ => {}
        }
        if size < 8 {
            return Err("malformed load command".into());
        }
        at += size;
    }
    let (off, len) = trie.ok_or("no export trie")?;
    if len == 0 {
        return Ok(FxSet::default());
    }
    let t = b.get(off..off + len).ok_or("export trie out of the file")?;
    // Depth-first over the trie: (node offset, name so far); every node is visited once (a well-formed trie is a tree;
    // the visit count bounds a malformed one).
    let mut names = FxSet::default();
    let mut stack = vec![(0usize, Vec::<u8>::new())];
    let mut visits = 0usize;
    while let Some((node, prefix)) = stack.pop() {
        visits += 1;
        if visits > len + 1 {
            return Err("export trie: cycle".into());
        }
        let mut p = node;
        let term = uleb(t, &mut p)? as usize;
        if term > 0 {
            names.insert(String::from_utf8_lossy(&prefix).into_owned());
        }
        p += term;
        let kids = *t.get(p).ok_or("export trie: truncated")?;
        p += 1;
        for _ in 0..kids {
            let end = p + t
                .get(p..)
                .ok_or("export trie: truncated")?
                .iter()
                .position(|&c| c == 0)
                .ok_or("export trie: edge")?;
            let mut name = prefix.clone();
            name.extend_from_slice(&t[p..end]);
            p = end + 1;
            let child = uleb(t, &mut p)? as usize;
            if child >= len {
                return Err("export trie: child out of range".into());
            }
            stack.push((child, name));
        }
    }
    Ok(names)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn toks(v: &[&str]) -> Vec<String> {
        v.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn parses_link_framework_attrs() {
        assert_eq!(
            parse_link_framework_attrs(&toks(&["#", "[", "link", "(", "name", "=", "\"AppKit\"", ",", "kind", "=", "\"framework\"", ")", "]"])),
            vec!["AppKit"]
        );
        assert_eq!(
            parse_link_framework_attrs(&toks(&["link", "(", "kind", "=", "\"framework\"", ",", "name", "=", "\"Metal\"", ",", "modifiers", "=", "\"-bundle\"", ")"])),
            vec!["Metal"]
        );
        assert_eq!(
            parse_link_framework_attrs(&toks(&[
                "cfg_attr", "(", "target_os", "=", "\"macos\"", ",",
                "link", "(", "name", "=", "\"CoreFoundation\"", ",", "kind", "=", "\"framework\"", ")", ",",
                "link", "(", "name", "=", "\"z\"", ")", ")"
            ])),
            vec!["CoreFoundation"]
        );
        assert!(parse_link_framework_attrs(&toks(&["link", "(", "name", "=", "\"objc\"", ")"])).is_empty());
    }

    #[test]
    fn matches_dyld_image_paths() {
        assert!(image_matches(
            "/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation",
            "/System/Library/Frameworks/CoreFoundation.framework/Versions/A/CoreFoundation"
        ));
        assert!(!image_matches(
            "/System/Library/Frameworks/ApplicationServices.framework/ApplicationServices",
            "/System/Library/Frameworks/ApplicationServices.framework/Versions/A/Frameworks/ATS.framework/Versions/A/Resources/libFontRegistry.dylib"
        ));
        assert!(image_matches("/usr/lib/libobjc.dylib", "/usr/lib/libobjc.A.dylib"));
        assert!(image_matches("/usr/lib/libz.dylib", "/usr/lib/libz.1.dylib"));
        assert!(!image_matches("/usr/lib/libc.dylib", "/usr/lib/libc++.1.dylib"));
    }

    #[cfg(target_vendor = "apple")]
    #[test]
    fn resolves_macos_shared_cache_frameworks_and_dylibs() {
        let libs = NativeLibs::find(
            &toks(&["objc", "z", "iconv", "resolv"]),
            &[],
            &toks(&["Metal", "CoreFoundation", "AppKit", "QuartzCore", "CoreAudio", "CoreGraphics"]),
            &[],
        )
        .expect("macos shared cache libs and frameworks");
        // Ordinals 2..=11 correspond to the 4 dylibs + 6 frameworks in order.
        assert_eq!(libs.paths.len(), 10);
        assert_eq!(libs.ordinal_of("_objc_msgSend"), Some(2));
        assert_eq!(libs.ordinal_of("_inflate"), Some(3));
        assert_eq!(libs.ordinal_of("_iconv_open"), Some(4));
        assert_eq!(libs.ordinal_of("_res_9_init"), Some(5));
        assert_eq!(libs.ordinal_of("_MTLCreateSystemDefaultDevice"), Some(6));
        assert_eq!(libs.ordinal_of("_CFRelease"), Some(7));
        assert_eq!(libs.ordinal_of("_NSApplicationMain"), Some(8));
        assert_eq!(libs.ordinal_of("_OBJC_CLASS_$_CAMetalLayer"), Some(9));
        assert_eq!(libs.ordinal_of("_AudioObjectGetPropertyData"), Some(10));
        assert_eq!(libs.ordinal_of("_CGMainDisplayID"), Some(11));
        // Umbrella framework re-export (`Cocoa` -> `AppKit`).
        let cocoa = NativeLibs::find(&[], &[], &toks(&["Cocoa"]), &[]).expect("Cocoa framework");
        assert_eq!(cocoa.ordinal_of("_NSApplicationMain"), Some(2));
        // `libSystem` sub-libraries (including `block2`'s `-l dylib=system_blocks`) stay on ordinal 1 (no extra dylib).
        let sys_only = NativeLibs::find(
            &toks(&["c", "System", "m", "dl", "pthread", "util", "dispatch", "system_blocks"]),
            &toks(&["/usr/lib/system"]),
            &[],
            &[],
        )
        .expect("libSystem sub-libs skipped");
        assert!(sys_only.is_empty());
        // Additional Bevy / winit / wgpu macOS frameworks resolve cleanly from dyld shared cache.
        let bevy_fws = NativeLibs::find(
            &[],
            &toks(&["/nonexistent/target/debug/deps"]),
            &toks(&["Carbon", "CoreVideo", "ApplicationServices", "AudioToolbox", "IOKit", "IOSurface"]),
            &[],
        )
        .expect("Bevy macOS frameworks");
        assert_eq!(bevy_fws.paths.len(), 6);
        assert_eq!(bevy_fws.ordinal_of("_IOServiceMatching"), Some(6));
    }

    #[cfg(target_vendor = "apple")]
    #[test]
    fn links_static_archive_to_cached_dylib() {
        let d = std::env::temp_dir().join(format!("concorde-native-static-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        let c_file = d.join("test_static.c");
        let o_file = d.join("test_static.o");
        let a_file = d.join("libconcorde_test_static.a");
        std::fs::write(
            &c_file,
            "extern int rust_cb(int);\nint concorde_static_add(int a, int b) { return rust_cb(a) + b; }\n",
        )
        .unwrap();
        let st = std::process::Command::new("/usr/bin/clang")
            .args(["-arch", "arm64", "-c"])
            .arg(&c_file)
            .arg("-o")
            .arg(&o_file)
            .status()
            .expect("clang -c");
        assert!(st.success(), "clang -c failed");
        let st = std::process::Command::new("/usr/bin/ar")
            .args(["rcs"])
            .arg(&a_file)
            .arg(&o_file)
            .status()
            .expect("ar rcs");
        assert!(st.success(), "ar rcs failed");
        let dir = d.to_string_lossy().into_owned();
        let libs = NativeLibs::find(&toks(&["concorde_test_static"]), &toks(&[&dir]), &[], &[])
            .expect("static archive linked into dylib");
        assert_eq!(libs.paths.len(), 1);
        assert!(libs.paths[0].ends_with(".concorde.dylib"), "unexpected path: {}", libs.paths[0]);
        assert_eq!(libs.ordinal_of("_concorde_static_add"), Some(2));
        // Second call hits the on-disk cached dylib at the exact same path.
        let libs2 = NativeLibs::find(&toks(&["concorde_test_static"]), &toks(&[&dir]), &[], &[])
            .expect("cached static archive dylib");
        assert_eq!(libs2.paths, libs.paths);
        assert_eq!(libs2.ordinal_of("_concorde_static_add"), Some(2));
        let _ = std::fs::remove_dir_all(&d);
    }
}
