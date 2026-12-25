//! Native dynamic libraries, static archives (`.a` -> cached wrapper dylib via `clang`), and macOS `.framework`s
//! beyond libSystem (`-l`, `-L`, `-F`, and `#[link(name = "..", kind = "framework")]`). Resolves on-disk export tries
//! and macOS 11+ dyld-shared-cache in-memory tries (plus transitive `LC_REEXPORT_DYLIB`s).

mod archive;
mod macho;
mod tbd;
#[cfg(test)]
mod tests;

use archive::{find_static_archives, static_archives_to_dylib};
use concorde_check::facts::Facts;
use concorde_cpu::FxSet;
use concorde_expand::driver::Expander;
use concorde_lower::inst::LibKrate;
use concorde_resolve::consts::dk;
use concorde_syntax::parse::Ast;
use concorde_ty::solve_cpu::World;
use macho::{
    dladdr_matches, dlopen_shared, image_matches, mach_cpu_type, read_export_trie_for_cpu, trie_contains,
};
use std::ffi::CString;
use std::path::Path;
use tbd::{TbdCache, load_tbd_exports_cached, tbd_target_name};

pub use archive::{ElfLibs, find_elf_libs, lib_name};
pub use tbd::{libsystem_tbd_exports, sdk_root};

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
    let Some(link_sym) = facts.syms.iter().position(|s| s == "link").map(|i| i as u32) else {
        return vec![];
    };
    let mut out = vec![];
    let max_k = libs.iter().map(|l| l.krate as usize).max().unwrap_or(0);
    let mut in_lib = vec![false; max_k + 1];
    for l in libs {
        in_lib[l.krate as usize] = true;
    }
    let (head, size, payload) = (ast.head.as_slice(), ast.size.as_slice(), ast.payload.as_slice());
    let (tok_lo, tok_hi) = (ast.tok_lo.as_slice(), ast.tok_hi.as_slice());
    let krate = facts.krate.as_slice();
    for (d, info) in sw.defs.iter().enumerate() {
        if info.kind != dk::FOREIGN_MOD
            || !krate.get(d).is_some_and(|&k| in_lib.get(k as usize).copied().unwrap_or(false))
        {
            continue;
        }
        let node = info.node as usize;
        if node >= ast.n_nodes {
            continue;
        }
        let end = (node + size[node] as usize).min(ast.n_nodes);
        let mut c = node + 1;
        while c < end {
            let at = c;
            c += size[at].max(1) as usize;
            if concorde_syntax::ast::kind_of(head[at]) != concorde_syntax::ast::ATTR || payload[at] != link_sym {
                continue;
            }
            let (lo, hi) = (tok_lo[at] as usize, tok_hi[at] as usize);
            let has_fw = (lo..hi).any(|t| {
                let (Some(&a), Some(&b)) = (ex.toks.lo.get(t), ex.toks.hi.get(t)) else { return false };
                let bytes = ex.src.text(a, b);
                bytes == b"\"framework\"" || bytes == b"framework"
            });
            if !has_fw {
                continue;
            }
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
pub(super) fn parse_link_framework_attrs(toks: &[String]) -> Vec<String> {
    let mut out = vec![];
    let mut i = 0;
    while i + 1 < toks.len() {
        if toks[i] != "link" || toks[i + 1] != "(" {
            i += 1;
            continue;
        }
        let (mut depth, start, mut j) = (1usize, i + 2, i + 2);
        while j < toks.len() && depth > 0 {
            depth = match toks[j].as_str() {
                "(" => depth + 1,
                ")" => depth - 1,
                _ => depth,
            };
            j += 1;
        }
        let inner = &toks[start..j.saturating_sub(1)];
        let (mut name, mut is_fw, mut k) = (None, false, 0);
        while k + 2 < inner.len() {
            if inner[k + 1] == "="
                && let Some(val) = inner[k + 2].strip_prefix('"').and_then(|s| s.strip_suffix('"'))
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
    }
    out
}

/// Insertion bucket in [`NativeLibs`], preserving exact `LC_LOAD_DYLIB` order (`Dylib`s -> `Framework`s -> `Archive`
/// wrappers) even when `extend_for_target` appends extra `#[link]` libraries discovered during lowering.
#[derive(Clone, Copy)]
enum InsertAt {
    Dylib,
    Framework,
    Archive,
}

/// The native libraries and frameworks of a program, in bind-ordinal order (2, 3, ..), and what each exports.
#[derive(Default)]
pub struct NativeLibs {
    /// Install names (`LC_LOAD_DYLIB` paths).
    pub paths: Vec<String>,
    exports: Vec<Exports>,
    n_dylibs: usize,
    n_non_archive: usize,
    archive_dirs: Vec<std::path::PathBuf>,
}

pub(super) enum Exports {
    /// Exported symbol names (with leading underscore) parsed from a macOS SDK `.tbd` stub.
    Trie(FxSet<String>),
    /// Raw export-trie bytes (`LC_DYLD_EXPORTS_TRIE` or `LC_DYLD_INFO(_ONLY)`) read directly from an on-disk Mach-O
    /// without reading the full binary or materializing tens of thousands of symbol strings (e.g. 143 MB `libLLVM.dylib`).
    RawTrie(Vec<u8>),
    /// Dyld-shared-cache image loaded via `dlopen`: handle plus zero-copy `(ptr, len)` views of its own export trie
    /// (`direct`) and transitive `LC_REEXPORT_DYLIB` tries (`reexports`).
    Shared { handle: usize, direct: Option<(usize, usize)>, reexports: Vec<(usize, usize)> },
}

impl NativeLibs {
    /// Finds native libraries `names` (system libs skipped, each once) in `dirs` then `/usr/lib`, and macOS frameworks
    /// `frameworks` in `framework_dirs`, `dirs`, then the standard macOS framework directories.
    #[cfg(test)]
    pub fn find(
        names: &[String],
        dirs: &[String],
        frameworks: &[String],
        framework_dirs: &[String],
    ) -> Result<NativeLibs, String> {
        Self::find_for_target(concorde_load::TargetSpec::HOST, names, dirs, frameworks, framework_dirs)
    }

    /// Target-aware native library & framework resolution: host (`aarch64-apple-darwin`) uses the fast dyld-shared-cache
    /// path; non-host Darwin targets (`x86_64-apple-darwin`) skip host ARM64 `dlopen` and resolve system dylibs and
    /// frameworks from universal macOS SDK `.tbd` stubs (and on-disk `x86_64` slices).
    pub fn find_for_target(
        target: concorde_load::TargetSpec,
        names: &[String],
        dirs: &[String],
        frameworks: &[String],
        framework_dirs: &[String],
    ) -> Result<NativeLibs, String> {
        let mut out = NativeLibs::default();
        let _ = out.extend_for_target(target, names, dirs, frameworks, framework_dirs)?;
        Ok(out)
    }

    /// Extends an already-resolved `NativeLibs` (built overlapped with `lower_all`) with any extra `#[link]` libraries
    /// discovered during lowering while preserving exact `LC_LOAD_DYLIB` ordering (`dylibs -> frameworks -> archives`).
    /// Returns `Ok(false)` only if an extra static archive shares a directory with a previously bundled archive group
    /// (signaling the caller to rebuild via `find_for_target` so sibling archives bundle into one wrapper dylib).
    pub fn extend_for_target(
        &mut self,
        target: concorde_load::TargetSpec,
        names: &[String],
        dirs: &[String],
        frameworks: &[String],
        framework_dirs: &[String],
    ) -> Result<bool, String> {
        if names.is_empty() && frameworks.is_empty() {
            return Ok(true);
        }
        let cpu = mach_cpu_type(target.arch);
        let clang_arch = match target.arch {
            concorde_load::Arch::Aarch64 => "arm64",
            concorde_load::Arch::X86_64 => "x86_64",
        };
        let tbd_target = tbd_target_name(target.arch);
        let mut tbd_cache = TbdCache::default();
        let host = target.is_host();
        // Classify library names into dylibs vs static-archive groups upfront so static-archive wrapper builds
        // (`clang -dynamiclib` / hash checks) overlap concurrently with dylib & framework export-trie reads while
        // preserving exact `LC_LOAD_DYLIB` ordering (`dylibs -> frameworks -> archives`).
        let mut dylib_names: Vec<&str> = Vec::new();
        let mut archive_groups: Vec<(std::path::PathBuf, Vec<std::path::PathBuf>)> = Vec::new();
        for name in names.iter().filter(|n| !is_system_lib(n)) {
            let found = find_static_archives(name, dirs);
            if found.is_empty() {
                dylib_names.push(name.as_str());
            } else {
                // Group sibling archives in the same build output directory (e.g. `luau-build/libluau*.a`) so they
                // link into one wrapper dylib and resolve direct intra-project `arm64_adrp_lo12` data fixups cleanly.
                for canon in found {
                    let dir = canon.parent().map(Path::to_path_buf).unwrap_or_default();
                    if self.archive_dirs.contains(&dir) {
                        return Ok(false);
                    }
                    if let Some((_, group)) = archive_groups.iter_mut().find(|(d, _)| *d == dir) {
                        if !group.contains(&canon) {
                            group.push(canon);
                        }
                    } else {
                        archive_groups.push((dir, vec![canon]));
                    }
                }
            }
        }
        let built: Vec<(std::path::PathBuf, Result<String, String>)> =
            if !archive_groups.is_empty() && (!dylib_names.is_empty() || !frameworks.is_empty()) {
                std::thread::scope(|sc| {
                    let hs: Vec<_> = archive_groups
                        .into_iter()
                        .map(|(dir, group)| sc.spawn(move || (dir, static_archives_to_dylib(&group, clang_arch))))
                        .collect();
                    let mut p1_err: Option<String> = None;
                    for name in dylib_names {
                        if let Err(e) = self.add_dylib(name, dirs, host, cpu, clang_arch, tbd_target, &mut tbd_cache) {
                            p1_err = Some(e);
                            break;
                        }
                    }
                    if p1_err.is_none() {
                        for name in frameworks {
                            if let Err(e) =
                                self.add_framework(name, framework_dirs, dirs, host, cpu, tbd_target, &mut tbd_cache)
                            {
                                p1_err = Some(e);
                                break;
                            }
                        }
                    }
                    let res: Vec<_> = hs
                        .into_iter()
                        .map(|h| h.join().expect("static_archives_to_dylib worker panicked"))
                        .collect();
                    match p1_err {
                        Some(e) => Err(e),
                        None => Ok(res),
                    }
                })?
            } else {
                for name in dylib_names {
                    self.add_dylib(name, dirs, host, cpu, clang_arch, tbd_target, &mut tbd_cache)?;
                }
                for name in frameworks {
                    self.add_framework(name, framework_dirs, dirs, host, cpu, tbd_target, &mut tbd_cache)?;
                }
                if archive_groups.len() <= 1 {
                    archive_groups
                        .into_iter()
                        .map(|(dir, group)| (dir, static_archives_to_dylib(&group, clang_arch)))
                        .collect()
                } else {
                    std::thread::scope(|sc| {
                        let hs: Vec<_> = archive_groups
                            .into_iter()
                            .map(|(dir, group)| sc.spawn(move || (dir, static_archives_to_dylib(&group, clang_arch))))
                            .collect();
                        hs.into_iter().map(|h| h.join().expect("static_archives_to_dylib worker panicked")).collect()
                    })
                }
            };
        for (dir, res) in built {
            self.add_on_disk(res?, false, cpu, InsertAt::Archive)?;
            self.archive_dirs.push(dir);
        }
        Ok(true)
    }

    fn push_image(&mut self, path: String, exports: Exports, bucket: InsertAt) {
        if self.paths.contains(&path) {
            return;
        }
        match bucket {
            InsertAt::Dylib => {
                let at = self.n_dylibs;
                self.paths.insert(at, path);
                self.exports.insert(at, exports);
                self.n_dylibs += 1;
                self.n_non_archive += 1;
            }
            InsertAt::Framework => {
                let at = self.n_non_archive;
                self.paths.insert(at, path);
                self.exports.insert(at, exports);
                self.n_non_archive += 1;
            }
            InsertAt::Archive => {
                self.paths.push(path);
                self.exports.push(exports);
            }
        }
    }

    fn add_on_disk(&mut self, path: String, fallback_dlopen: bool, cpu: u32, bucket: InsertAt) -> Result<(), String> {
        if self.paths.contains(&path) {
            return Ok(());
        }
        let exports = match read_export_trie_for_cpu(&path, cpu) {
            Ok(raw) => Exports::RawTrie(raw),
            Err(e) if !fallback_dlopen => return Err(format!("{path}: {e}")),
            Err(_) => dlopen_shared(&path)?
                .map(|(_, e)| e)
                .ok_or_else(|| format!("{path}: no export trie and dlopen failed"))?,
        };
        self.push_image(path, exports, bucket);
        Ok(())
    }

    fn add_tbd(
        &mut self,
        p: &Path,
        sdk: &Path,
        tbd_target: &str,
        tbd_cache: &mut TbdCache,
        bucket: InsertAt,
        fallback_install: impl FnOnce() -> String,
    ) -> bool {
        if p.is_file()
            && let Some((install, syms)) = load_tbd_exports_cached(p, sdk, tbd_target, tbd_cache)
        {
            self.push_image(install.unwrap_or_else(fallback_install), Exports::Trie(syms), bucket);
            return true;
        }
        false
    }

    #[allow(clippy::too_many_arguments)]
    fn add_dylib(
        &mut self,
        name: &str,
        dirs: &[String],
        host: bool,
        cpu: u32,
        clang_arch: &str,
        tbd_target: &str,
        tbd_cache: &mut TbdCache,
    ) -> Result<(), String> {
        let file = if name.ends_with(".dylib") { name.to_string() } else { format!("lib{name}.dylib") };
        if let Some(p) = dirs.iter().map(|d| Path::new(d).join(&file)).find(|p| p.is_file()) {
            return self.add_on_disk(p.canonicalize().unwrap_or(p).to_string_lossy().into_owned(), false, cpu, InsertAt::Dylib);
        }
        let archive_file = if name.ends_with(".a") { name.to_string() } else { format!("lib{name}.a") };
        if let Some(p) = dirs.iter().map(|d| Path::new(d).join(&archive_file)).find(|p| p.is_file()) {
            return self.add_on_disk(static_archives_to_dylib(&[p], clang_arch)?, false, cpu, InsertAt::Archive);
        }
        if host {
            let mut cands = vec![format!("/usr/lib/{file}")];
            if !name.ends_with(".dylib") {
                cands.push(format!("/usr/lib/lib{name}.A.dylib"));
            }
            for cand in &cands {
                if self.paths.iter().any(|p| image_matches(cand, p)) {
                    return Ok(());
                }
                if Path::new(cand).is_file() {
                    return self.add_on_disk(cand.clone(), false, cpu, InsertAt::Dylib);
                }
                if let Some((canon, exports)) = dlopen_shared(cand)? {
                    self.push_image(canon, exports, InsertAt::Dylib);
                    return Ok(());
                }
            }
            Err(format!("could not find native library `{name}` ({file} or {archive_file} in the -L directories or /usr/lib)"))
        } else {
            if let Some(sdk) = sdk_root() {
                let stem = name.strip_suffix(".dylib").unwrap_or(name);
                let stem = stem.strip_prefix("lib").unwrap_or(stem);
                for rel in [format!("usr/lib/lib{stem}.tbd"), format!("usr/lib/lib{stem}.A.tbd")] {
                    if self.add_tbd(&sdk.join(&rel), sdk, tbd_target, tbd_cache, InsertAt::Dylib, || format!("/usr/lib/{file}")) {
                        return Ok(());
                    }
                }
            }
            Err(format!("could not find {clang_arch} native library `{name}` ({file}, {archive_file}, or macOS SDK .tbd)"))
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn add_framework(
        &mut self,
        name: &str,
        framework_dirs: &[String],
        lib_dirs: &[String],
        host: bool,
        cpu: u32,
        tbd_target: &str,
        tbd_cache: &mut TbdCache,
    ) -> Result<(), String> {
        let rel = format!("{name}.framework/{name}");
        if !host {
            for d in framework_dirs.iter().chain(lib_dirs) {
                let p = Path::new(d).join(&rel);
                if p.is_file() {
                    return self.add_on_disk(
                        p.canonicalize().unwrap_or(p).to_string_lossy().into_owned(),
                        false,
                        cpu,
                        InsertAt::Framework,
                    );
                }
                if let Some(sdk) = sdk_root()
                    && self.add_tbd(
                        &Path::new(d).join(format!("{rel}.tbd")),
                        sdk,
                        tbd_target,
                        tbd_cache,
                        InsertAt::Framework,
                        || format!("/System/Library/Frameworks/{rel}"),
                    )
                {
                    return Ok(());
                }
            }
            if let Some(sdk) = sdk_root() {
                for base in SYSTEM_FRAMEWORK_DIRS {
                    let p = sdk.join(base.trim_start_matches('/')).join(format!("{rel}.tbd"));
                    if self.add_tbd(&p, sdk, tbd_target, tbd_cache, InsertAt::Framework, || format!("{base}/{rel}")) {
                        return Ok(());
                    }
                }
            }
            return Err(format!("could not find macOS framework `{name}` ({rel}.tbd in -F/-L or macOS SDK)"));
        }
        let mut cands: Vec<String> = vec![];
        for d in framework_dirs.iter().chain(lib_dirs).map(String::as_str).chain(SYSTEM_FRAMEWORK_DIRS.iter().copied()) {
            let c = Path::new(d).join(&rel).to_string_lossy().into_owned();
            if !cands.contains(&c) {
                cands.push(c);
            }
        }
        for cand in &cands {
            if self.paths.iter().any(|p| image_matches(cand, p)) {
                return Ok(());
            }
            if Path::new(cand).is_file() {
                let path = Path::new(cand).canonicalize().map_or_else(|_| cand.clone(), |p| p.to_string_lossy().into_owned());
                return self.add_on_disk(path, true, cpu, InsertAt::Framework);
            }
            if is_shared_cache_path(cand)
                && let Some((canon, exports)) = dlopen_shared(cand)?
            {
                self.push_image(canon, exports, InsertAt::Framework);
                return Ok(());
            }
        }
        Err(format!("could not find macOS framework `{name}` ({rel} in -F/-L directories or /System/Library/Frameworks)"))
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
        for (i, e) in self.exports.iter().enumerate() {
            let hit = match e {
                Exports::Trie(s) => s.contains(sym),
                Exports::RawTrie(buf) => trie_contains(buf, sym_bytes),
                Exports::Shared { direct: Some((ptr, len)), .. } => trie_has(*ptr, *len),
                Exports::Shared { direct: None, .. } => false,
            };
            if hit {
                return u8::try_from(i + 2).ok();
            }
        }
        for (i, e) in self.exports.iter().enumerate() {
            let Exports::Shared { reexports, .. } = e else { continue };
            if reexports.iter().any(|&(ptr, len)| trie_has(ptr, len)) {
                return u8::try_from(i + 2).ok();
            }
        }
        if !self.exports.iter().any(|e| matches!(e, Exports::Shared { direct: None, reexports, .. } if reexports.is_empty())) {
            return None;
        }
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
