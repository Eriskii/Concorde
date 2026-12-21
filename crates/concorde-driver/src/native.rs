//! Native dynamic libraries, static archives (`.a` -> cached wrapper dylib via `clang`), and macOS `.framework`s
//! beyond libSystem (`-l`, `-L`, `-F`, and `#[link(name = "..", kind = "framework")]`). Resolves on-disk export tries
//! and macOS 11+ dyld-shared-cache in-memory tries (plus transitive `LC_REEXPORT_DYLIB`s).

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
    let max_k = libs.iter().map(|l| l.krate as usize).max().unwrap_or(0);
    let mut in_lib = vec![false; max_k + 1];
    for l in libs {
        in_lib[l.krate as usize] = true;
    }
    let (head, size, payload) = (ast.head.as_slice(), ast.size.as_slice(), ast.payload.as_slice());
    let (tok_lo, tok_hi) = (ast.tok_lo.as_slice(), ast.tok_hi.as_slice());
    let in_crates = |d: u32| {
        facts.krate.get(d as usize).is_some_and(|&k| in_lib.get(k as usize).copied().unwrap_or(false))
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

/// The native libraries and frameworks of a program, in bind-ordinal order (2, 3, ..), and what each exports.
#[derive(Default)]
pub struct NativeLibs {
    /// Install names (`LC_LOAD_DYLIB` paths).
    pub paths: Vec<String>,
    exports: Vec<Exports>,
}

enum Exports {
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
        let cpu = mach_cpu_type(target.arch);
        let clang_arch = match target.arch {
            concorde_load::Arch::Aarch64 => "arm64",
            concorde_load::Arch::X86_64 => "x86_64",
        };
        let tbd_target = tbd_target_name(target.arch);
        let mut tbd_cache = TbdCache::default();
        let host = target.is_host();
        // Pass 1: shared dylibs & frameworks before static-archive wrappers so `LC_LOAD_DYLIB` initializes shared
        // dependencies (e.g. `libLLVM.dylib`, `/usr/lib/libc++.1.dylib`) before archive C++ `__mod_init_func` ctors.
        let mut archives: Vec<&str> = Vec::new();
        for name in names.iter().filter(|n| !is_system_lib(n)) {
            if is_static_archive_only(name, dirs) {
                archives.push(name);
            } else {
                out.add_dylib(name, dirs, host, cpu, clang_arch, tbd_target, &mut tbd_cache)?;
            }
        }
        for name in frameworks {
            out.add_framework(name, framework_dirs, dirs, host, cpu, tbd_target, &mut tbd_cache)?;
        }
        // Pass 2: static archives (`.a` -> cached `.concorde.dylib`), collecting all distinct matching `dir/lib<name>.a`
        // across `dirs` (e.g. two crates both emitting `-l static=parser` in different `-L` dirs) and grouping by
        // canonical parent directory so sibling archives from the same build script (`luau-build/libluau*.a`) link
        // into one dylib and resolve direct intra-project `arm64_adrp_lo12` data fixups cleanly.
        let mut archive_groups: Vec<(std::path::PathBuf, Vec<std::path::PathBuf>)> = Vec::new();
        for name in archives {
            let found = find_static_archives(name, dirs);
            if found.is_empty() {
                out.add_dylib(name, dirs, host, cpu, clang_arch, tbd_target, &mut tbd_cache)?;
                continue;
            }
            for canon in found {
                let dir = canon.parent().map(Path::to_path_buf).unwrap_or_default();
                if let Some((_, group)) = archive_groups.iter_mut().find(|(d, _)| *d == dir) {
                    if !group.contains(&canon) {
                        group.push(canon);
                    }
                } else {
                    archive_groups.push((dir, vec![canon]));
                }
            }
        }
        for (_, group) in archive_groups {
            out.add_on_disk(static_archives_to_dylib(&group, clang_arch)?, false, cpu)?;
        }
        Ok(out)
    }

    fn push_image(&mut self, path: String, exports: Exports) {
        if !self.paths.contains(&path) {
            self.paths.push(path);
            self.exports.push(exports);
        }
    }

    fn add_on_disk(&mut self, path: String, fallback_dlopen: bool, cpu: u32) -> Result<(), String> {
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
        self.push_image(path, exports);
        Ok(())
    }

    fn add_tbd(
        &mut self,
        p: &Path,
        sdk: &Path,
        tbd_target: &str,
        tbd_cache: &mut TbdCache,
        fallback_install: impl FnOnce() -> String,
    ) -> bool {
        if p.is_file()
            && let Some((install, syms)) = load_tbd_exports_cached(p, sdk, tbd_target, tbd_cache)
        {
            self.push_image(install.unwrap_or_else(fallback_install), Exports::Trie(syms));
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
            return self.add_on_disk(p.canonicalize().unwrap_or(p).to_string_lossy().into_owned(), false, cpu);
        }
        // Check explicit `-L` directories for static archives (`lib<name>.a`) BEFORE `/usr/lib/`.
        let archive_file = if name.ends_with(".a") { name.to_string() } else { format!("lib{name}.a") };
        if let Some(p) = dirs.iter().map(|d| Path::new(d).join(&archive_file)).find(|p| p.is_file()) {
            return self.add_on_disk(static_archives_to_dylib(&[p], clang_arch)?, false, cpu);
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
                    return self.add_on_disk(cand.clone(), false, cpu);
                }
                if let Some((canon, exports)) = dlopen_shared(cand)? {
                    self.push_image(canon, exports);
                    return Ok(());
                }
            }
            Err(format!("could not find native library `{name}` ({file} or {archive_file} in the -L directories or /usr/lib)"))
        } else {
            if let Some(sdk) = sdk_root() {
                let stem = name.strip_suffix(".dylib").unwrap_or(name);
                let stem = stem.strip_prefix("lib").unwrap_or(stem);
                for rel in [format!("usr/lib/lib{stem}.tbd"), format!("usr/lib/lib{stem}.A.tbd")] {
                    if self.add_tbd(&sdk.join(&rel), sdk, tbd_target, tbd_cache, || format!("/usr/lib/{file}")) {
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
                    return self.add_on_disk(p.canonicalize().unwrap_or(p).to_string_lossy().into_owned(), false, cpu);
                }
                if let Some(sdk) = sdk_root()
                    && self.add_tbd(&Path::new(d).join(format!("{rel}.tbd")), sdk, tbd_target, tbd_cache, || {
                        format!("/System/Library/Frameworks/{rel}")
                    })
                {
                    return Ok(());
                }
            }
            if let Some(sdk) = sdk_root() {
                for base in SYSTEM_FRAMEWORK_DIRS {
                    let p = sdk.join(base.trim_start_matches('/')).join(format!("{rel}.tbd"));
                    if self.add_tbd(&p, sdk, tbd_target, tbd_cache, || format!("{base}/{rel}")) {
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
                return self.add_on_disk(path, true, cpu);
            }
            if is_shared_cache_path(cand)
                && let Some((canon, exports)) = dlopen_shared(cand)?
            {
                self.push_image(canon, exports);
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
        // Pass 1a: direct export trie match (on-disk raw trie, `.tbd` set, or own dyld-shared-cache trie).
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

/// Standard POSIX/Linux system libraries provided by libc/libm/libgcc (not static `.a` archives to embed).
const ELF_SYSTEM_LIBS: &[&str] = &["c", "m", "dl", "pthread", "rt", "util", "gcc_s", "gcc", "unwind"];

/// Resolves `-l [static=]NAME` static archives (`lib<name>.a`) in `dirs` for ELF targets, skipping standard system
/// libraries and deduplicating resolved canonical paths.
pub fn find_elf_static_archives(names: &[String], dirs: &[String]) -> Vec<std::path::PathBuf> {
    let mut out = Vec::new();
    let mut seen = FxSet::default();
    for name in names {
        if ELF_SYSTEM_LIBS.contains(&name.as_str()) {
            continue;
        }
        let file = if name.ends_with(".a") { name.clone() } else { format!("lib{name}.a") };
        for p in dirs.iter().map(|d| Path::new(d).join(&file)).filter(|p| p.is_file()) {
            let canon = p.canonicalize().unwrap_or(p);
            if seen.insert(canon.clone()) {
                out.push(canon);
            }
        }
    }
    out
}

/// Clears `N_PEXT` (`0x10`, Mach-O `private external` / `-fvisibility=hidden`) on defined external symbols inside
/// 64-bit Mach-O `.o` members of a BSD `ar` (or universal fat) static archive so `clang -dynamiclib -force_load`
/// exports every defined external symbol (e.g. `zstd-sys`'s `libzstd.a`), matching direct static linking.
fn unhide_macho_archive_pext(bytes: &mut [u8]) -> usize {
    fn unhide_obj(obj: &mut [u8]) -> usize {
        if obj.len() < 32 || u32::from_le_bytes(obj[0..4].try_into().unwrap()) != 0xFEED_FACF {
            return 0;
        }
        let ncmds = u32::from_le_bytes(obj[16..20].try_into().unwrap()) as usize;
        let sizeofcmds = u32::from_le_bytes(obj[20..24].try_into().unwrap()) as usize;
        let Some(cmds_end) = 32usize.checked_add(sizeofcmds) else { return 0 };
        if cmds_end > obj.len() {
            return 0;
        }
        let (mut at, mut patched) = (32usize, 0usize);
        for _ in 0..ncmds {
            if at + 8 > cmds_end {
                break;
            }
            let cmd = u32::from_le_bytes(obj[at..at + 4].try_into().unwrap());
            let cmdsize = u32::from_le_bytes(obj[at + 4..at + 8].try_into().unwrap()) as usize;
            if cmdsize < 8 || at + cmdsize > cmds_end {
                break;
            }
            if cmd == 0x02 && cmdsize >= 24 {
                let symoff = u32::from_le_bytes(obj[at + 8..at + 12].try_into().unwrap()) as usize;
                let nsyms = u32::from_le_bytes(obj[at + 12..at + 16].try_into().unwrap()) as usize;
                if let Some(sym_end) = nsyms.checked_mul(16).and_then(|n| symoff.checked_add(n))
                    && sym_end <= obj.len()
                {
                    for i in 0..nsyms {
                        let nt = &mut obj[symoff + i * 16 + 4];
                        // Non-STAB, defined (`N_TYPE != N_UNDF`), external (`N_EXT`), private external (`N_PEXT`).
                        if (*nt & 0xE0) == 0 && (*nt & 0x10) != 0 && (*nt & 0x01) != 0 && (*nt & 0x0E) != 0 {
                            *nt &= !0x10;
                            patched += 1;
                        }
                    }
                }
            }
            at += cmdsize;
        }
        patched
    }

    fn unhide_ar(ar: &mut [u8]) -> usize {
        if ar.len() < 8 || &ar[..8] != b"!<arch>\n" {
            return 0;
        }
        let (mut pos, mut patched) = (8usize, 0usize);
        while pos + 60 <= ar.len() {
            if &ar[pos + 58..pos + 60] != b"`\n" {
                break;
            }
            let Ok(size_str) = std::str::from_utf8(&ar[pos + 48..pos + 58]) else { break };
            let Ok(size) = size_str.trim().parse::<usize>() else { break };
            let body = pos + 60;
            let Some(end) = body.checked_add(size) else { break };
            if end > ar.len() {
                break;
            }
            let ext = std::str::from_utf8(&ar[pos..pos + 16])
                .ok()
                .and_then(|s| s.trim().strip_prefix("#1/"))
                .and_then(|n| n.parse::<usize>().ok())
                .unwrap_or(0);
            if ext <= size {
                patched += unhide_obj(&mut ar[body + ext..end]);
            }
            pos = end + (size & 1);
        }
        patched
    }

    if bytes.len() >= 8 && &bytes[..4] == b"\xCA\xFE\xBA\xBE" {
        let nfat = u32::from_be_bytes(bytes[4..8].try_into().unwrap()) as usize;
        let mut patched = 0usize;
        for i in 0..nfat {
            let hdr = 8 + i * 20;
            if hdr + 20 > bytes.len() {
                break;
            }
            let off = u32::from_be_bytes(bytes[hdr + 8..hdr + 12].try_into().unwrap()) as usize;
            let sz = u32::from_be_bytes(bytes[hdr + 12..hdr + 16].try_into().unwrap()) as usize;
            if let Some(end) = off.checked_add(sz)
                && end <= bytes.len()
            {
                patched += unhide_ar(&mut bytes[off..end]);
            }
        }
        return patched;
    }
    unhide_ar(bytes)
}

/// Converts one or more static archives (`lib<name>.a`, e.g. sibling archives in the same build output directory) into
/// a cached, atomically-written wrapper dylib via `/usr/bin/clang`.
fn static_archives_to_dylib(archives: &[std::path::PathBuf], arch: &str) -> Result<String, String> {
    let mut canons: Vec<std::path::PathBuf> =
        archives.iter().map(|a| a.canonicalize().unwrap_or_else(|_| a.clone())).collect();
    canons.sort();
    canons.dedup();
    let Some(first) = canons.first() else {
        return Err("empty static archive list".into());
    };
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let feed = |h: &mut u64, bytes: &[u8]| {
        for &b in bytes {
            *h = (*h ^ b as u64).wrapping_mul(0x0100_0000_01b3);
        }
    };
    feed(&mut h, b"v2-unhide-pext");
    feed(&mut h, arch.as_bytes());
    for canon in &canons {
        let meta = std::fs::metadata(canon).map_err(|e| format!("reading {}: {e}", canon.display()))?;
        let mtime = meta.modified().ok().and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map_or(0u128, |d| d.as_nanos());
        feed(&mut h, &[0xff]);
        feed(&mut h, canon.to_string_lossy().as_bytes());
        feed(&mut h, &meta.len().to_le_bytes());
        feed(&mut h, &mtime.to_le_bytes());
    }
    let raw_name = first.file_name().and_then(|s| s.to_str()).unwrap_or("static");
    let stem = raw_name.strip_suffix(".a").unwrap_or(raw_name);
    let stem = stem.strip_prefix("lib").unwrap_or(stem);
    let dylib_name = if canons.len() == 1 {
        format!("lib{stem}.{h:016x}.concorde.dylib")
    } else {
        format!("lib{stem}_bundle.{h:016x}.concorde.dylib")
    };
    let primary_dir = first.parent().map(Path::to_path_buf);
    let fallback_dir = std::env::temp_dir().join("concorde-static-libs");
    for dir in primary_dir.iter().chain(std::iter::once(&fallback_dir)) {
        let p = dir.join(&dylib_name);
        if p.is_file() {
            return Ok(p.canonicalize().unwrap_or(p).to_string_lossy().into_owned());
        }
    }
    static TMP_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let tmp_name = format!("{dylib_name}.tmp.{}.{}", std::process::id(), TMP_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed));
    let out_dir = match primary_dir {
        Some(dir) if std::fs::OpenOptions::new().write(true).create_new(true).open(dir.join(&tmp_name)).is_ok() => {
            let _ = std::fs::remove_file(dir.join(&tmp_name));
            dir
        }
        _ => {
            std::fs::create_dir_all(&fallback_dir).map_err(|e| format!("creating {}: {e}", fallback_dir.display()))?;
            fallback_dir
        }
    };
    let final_dir = out_dir.canonicalize().unwrap_or(out_dir);
    let (final_path, tmp_path) = (final_dir.join(&dylib_name), final_dir.join(&tmp_name));
    let final_str = final_path.to_string_lossy().into_owned();
    let mut patched_archives: Vec<std::path::PathBuf> = Vec::new();
    let mut cmd = std::process::Command::new("/usr/bin/clang");
    cmd.args(["-dynamiclib", "-arch", arch]);
    for (idx, canon) in canons.iter().enumerate() {
        let link_input = if let Ok(mut raw) = std::fs::read(canon)
            && unhide_macho_archive_pext(&mut raw) > 0
        {
            let tmp_a = final_dir.join(format!("{tmp_name}.{idx}.a"));
            std::fs::write(&tmp_a, &raw).map_err(|e| format!("writing {}: {e}", tmp_a.display()))?;
            patched_archives.push(tmp_a.clone());
            tmp_a
        } else {
            canon.clone()
        };
        cmd.args(["-Xlinker", "-force_load", "-Xlinker"]).arg(&link_input);
    }
    let out = cmd
        .args(["-Xlinker", "-undefined", "-Xlinker", "dynamic_lookup", "-install_name", &final_str, "-o"])
        .arg(&tmp_path)
        .output()
        .map_err(|e| format!("invoking /usr/bin/clang for {}: {e}", first.display()))?;
    for tmp_a in patched_archives {
        let _ = std::fs::remove_file(&tmp_a);
    }
    if !out.status.success() {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(format!("linking static archive `{}` into dylib failed: {}", first.display(), String::from_utf8_lossy(&out.stderr).trim()));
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
    let (mut direct, mut reexports) = (None, vec![]);
    let mut visited = FxSet::default();
    let mut queue = vec![root_idx];
    while let Some(idx) = queue.pop() {
        if !visited.insert(idx) || visited.len() > 64 {
            continue;
        }
        let (trie, more) = parse_in_memory_macho(images[idx].1, images[idx].2);
        if idx == root_idx {
            direct = trie;
        } else if let Some(t) = trie {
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
    let read_u32 = |off: usize| u32::from_le(unsafe { (hdr.add(off) as *const u32).read_unaligned() });
    let read_u64 = |off: usize| u64::from_le(unsafe { (hdr.add(off) as *const u64).read_unaligned() });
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

const CPU_TYPE_X86_64: u32 = 0x0100_0007;
const CPU_TYPE_ARM64: u32 = 0x0100_000c;

fn mach_cpu_type(arch: concorde_load::Arch) -> u32 {
    match arch {
        concorde_load::Arch::Aarch64 => CPU_TYPE_ARM64,
        concorde_load::Arch::X86_64 => CPU_TYPE_X86_64,
    }
}

fn tbd_target_name(arch: concorde_load::Arch) -> &'static str {
    match arch {
        concorde_load::Arch::Aarch64 => "arm64",
        concorde_load::Arch::X86_64 => "x86_64-macos",
    }
}

/// Discovers the installed macOS SDK root once (CommandLineTools or Xcode, falling back to `xcrun --show-sdk-path`).
pub fn sdk_root() -> Option<&'static Path> {
    static SDK: std::sync::OnceLock<Option<std::path::PathBuf>> = std::sync::OnceLock::new();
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
        let p = std::path::PathBuf::from(String::from_utf8_lossy(&out.stdout).trim());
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
        let t = t.strip_prefix('\'').and_then(|x| x.strip_suffix('\'')).or_else(|| t.strip_prefix('"').and_then(|x| x.strip_suffix('"'))).unwrap_or(t);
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
fn parse_tbd(text: &str, want_target: &str) -> (Option<String>, FxSet<String>, Vec<String>) {
    let mut first_install: Option<String> = None;
    let mut inline_installs: FxSet<String> = FxSet::default();
    let mut syms: FxSet<String> = FxSet::default();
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
fn sdk_tbd_for_install(sdk: &Path, install: &str) -> Option<std::path::PathBuf> {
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

type TbdEntry = (Option<String>, FxSet<String>, Vec<String>);
type TbdCache = concorde_cpu::FxMap<std::path::PathBuf, TbdEntry>;

fn is_libsystem_install(install: &str) -> bool {
    install == "/usr/lib/libSystem.B.dylib" || install.starts_with("/usr/lib/system/libsystem_")
}

fn tbd_get(path: &Path, want_target: &str, cache: &mut TbdCache) -> Option<TbdEntry> {
    if let Some(hit) = cache.get(path) {
        return Some(hit.clone());
    }
    let text = std::fs::read_to_string(path).ok()?;
    let parsed = parse_tbd(&text, want_target);
    cache.insert(path.to_path_buf(), parsed.clone());
    Some(parsed)
}

fn load_tbd_exports_cached(
    path: &Path,
    sdk: &Path,
    want_target: &str,
    cache: &mut TbdCache,
) -> Option<(Option<String>, FxSet<String>)> {
    let (install, mut syms, mut queue) = tbd_get(path, want_target, cache)?;
    let skip_libsystem = install.as_deref() != Some("/usr/lib/libSystem.B.dylib");
    let mut visited: FxSet<String> = install.iter().cloned().collect();
    while let Some(reexp) = queue.pop() {
        if (skip_libsystem && is_libsystem_install(&reexp)) || !visited.insert(reexp.clone()) || visited.len() > 64 {
            continue;
        }
        if let Some(p) = sdk_tbd_for_install(sdk, &reexp)
            && let Some((_, more_syms, more_re)) = tbd_get(&p, want_target, cache)
        {
            syms.extend(more_syms);
            queue.extend(more_re);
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

/// Finds all distinct canonical static archives (`lib<name>.a`) across `dirs` (only when no on-disk `.dylib` of the
/// same name matches in `dirs`). Collecting every matching directory preserves distinct per-crate archives that share
/// a library name (e.g. `tree-sitter-gleam` and `tree-sitter-nix` both emitting `-l static=parser`).
fn find_static_archives(name: &str, dirs: &[String]) -> Vec<std::path::PathBuf> {
    let dylib = if name.ends_with(".dylib") { name.to_string() } else { format!("lib{name}.dylib") };
    if dirs.iter().any(|d| Path::new(d).join(&dylib).is_file()) {
        return Vec::new();
    }
    let archive = if name.ends_with(".a") { name.to_string() } else { format!("lib{name}.a") };
    let mut out = Vec::new();
    for p in dirs.iter().map(|d| Path::new(d).join(&archive)).filter(|p| p.is_file()) {
        let canon = p.canonicalize().unwrap_or(p);
        if !out.contains(&canon) {
            out.push(canon);
        }
    }
    out
}

/// Whether `name` resolves in `dirs` to one or more static archives (`lib<name>.a`) rather than an on-disk `.dylib`.
fn is_static_archive_only(name: &str, dirs: &[String]) -> bool {
    !find_static_archives(name, dirs).is_empty()
}

/// Reads only the raw export-trie bytes (`LC_DYLD_EXPORTS_TRIE` or `LC_DYLD_INFO(_ONLY)`) of a 64-bit Mach-O dylib
/// (thin or universal slice matching `cpu`), avoiding reading the full binary (e.g. 143 MB `libLLVM.dylib`).
fn read_export_trie_for_cpu(path: &str, cpu: u32) -> Result<Vec<u8>, String> {
    use std::io::{Read, Seek, SeekFrom};
    let mut f = std::fs::File::open(path).map_err(|e| format!("reading {path}: {e}"))?;
    let mut magic = [0u8; 8];
    f.read_exact(&mut magic).map_err(|e| format!("{path}: {e}"))?;
    let slice_off: u64 = if &magic[..4] == b"\xCA\xFE\xBA\xBE" {
        let n = u32::from_be_bytes(magic[4..8].try_into().unwrap()) as usize;
        let mut archs = vec![0u8; n.min(16) * 20];
        f.read_exact(&mut archs).map_err(|e| format!("truncated universal header: {e}"))?;
        let mut found = None;
        for i in 0..n.min(16) {
            let a = i * 20;
            if u32::from_be_bytes(archs[a..a + 4].try_into().unwrap()) == cpu {
                found = Some(u32::from_be_bytes(archs[a + 8..a + 12].try_into().unwrap()) as u64);
                break;
            }
        }
        found.ok_or_else(|| "no matching arch slice".to_string())?
    } else {
        0
    };
    f.seek(SeekFrom::Start(slice_off)).map_err(|e| format!("seeking {path}: {e}"))?;
    let mut hdr = [0u8; 32];
    f.read_exact(&mut hdr).map_err(|e| format!("truncated Mach-O: {e}"))?;
    if u32::from_le_bytes(hdr[0..4].try_into().unwrap()) != 0xFEED_FACF {
        return Err("not a 64-bit Mach-O file".into());
    }
    let ncmds = u32::from_le_bytes(hdr[16..20].try_into().unwrap());
    let sizeofcmds = u32::from_le_bytes(hdr[20..24].try_into().unwrap()) as usize;
    if sizeofcmds > 16 * 1024 * 1024 {
        return Err("malformed load commands".into());
    }
    let mut cmds = vec![0u8; sizeofcmds];
    f.read_exact(&mut cmds).map_err(|e| format!("truncated load commands: {e}"))?;
    let (mut at, mut trie) = (0usize, None);
    for _ in 0..ncmds.min(4096) {
        if at + 8 > cmds.len() {
            break;
        }
        let (cmd, size) = (u32_at(&cmds, at)?, u32_at(&cmds, at + 4)? as usize);
        if size < 8 || at + size > cmds.len() {
            return Err("malformed load command".into());
        }
        match cmd {
            // LC_DYLD_EXPORTS_TRIE: linkedit_data_command {dataoff, datasize}.
            0x8000_0033 if size >= 16 => trie = Some((u32_at(&cmds, at + 8)? as u64, u32_at(&cmds, at + 12)? as usize)),
            // LC_DYLD_INFO(_ONLY): export_off, export_size at the end.
            0x22 | 0x8000_0022 if size >= 48 => {
                trie = Some((u32_at(&cmds, at + 40)? as u64, u32_at(&cmds, at + 44)? as usize))
            }
            _ => {}
        }
        at += size;
    }
    let (off, len) = trie.ok_or_else(|| "no export trie".to_string())?;
    if len == 0 {
        return Ok(Vec::new());
    }
    let mut buf = vec![0u8; len];
    f.seek(SeekFrom::Start(slice_off + off)).map_err(|e| format!("seeking export trie: {e}"))?;
    f.read_exact(&mut buf).map_err(|e| format!("export trie out of the file: {e}"))?;
    Ok(buf)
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
        for (i, sym) in [
            "_objc_msgSend", "_inflate", "_iconv_open", "_res_9_init", "_MTLCreateSystemDefaultDevice", "_CFRelease",
            "_NSApplicationMain", "_OBJC_CLASS_$_CAMetalLayer", "_AudioObjectGetPropertyData", "_CGMainDisplayID",
        ]
        .iter()
        .enumerate()
        {
            assert_eq!(libs.ordinal_of(sym), Some(i as u8 + 2), "sym={sym}");
        }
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
        let (c_file, o_file, a_file) = (d.join("test_static.c"), d.join("test_static.o"), d.join("libconcorde_test_static.a"));
        std::fs::write(&c_file, "extern int rust_cb(int);\nint concorde_static_add(int a, int b) { return rust_cb(a) + b; }\n").unwrap();
        assert!(std::process::Command::new("/usr/bin/clang").args(["-arch", "arm64", "-c"]).arg(&c_file).arg("-o").arg(&o_file).status().expect("clang -c").success());
        assert!(std::process::Command::new("/usr/bin/ar").args(["rcs"]).arg(&a_file).arg(&o_file).status().expect("ar rcs").success());
        let dir = d.to_string_lossy().into_owned();
        let libs = NativeLibs::find(&toks(&["concorde_test_static"]), &toks(&[&dir]), &[], &[]).expect("static archive linked into dylib");
        assert_eq!(libs.paths.len(), 1);
        assert!(libs.paths[0].ends_with(".concorde.dylib"), "unexpected path: {}", libs.paths[0]);
        assert_eq!(libs.ordinal_of("_concorde_static_add"), Some(2));
        let libs2 = NativeLibs::find(&toks(&["concorde_test_static"]), &toks(&[&dir]), &[], &[]).expect("cached static archive dylib");
        assert_eq!(libs2.paths, libs.paths);
        assert_eq!(libs2.ordinal_of("_concorde_static_add"), Some(2));
        // Archives built with `-fvisibility=hidden` (like `zstd-sys`'s `libzstd.a`) mark symbols `N_PEXT`;
        // `static_archive_to_dylib` must unhide defined external symbols so the wrapper dylib exports them.
        let (hc, ho, ha) = (d.join("hidden.c"), d.join("hidden.o"), d.join("libconcorde_hidden_static.a"));
        std::fs::write(&hc, "int concorde_hidden_fn(int x) { return x + 7; }\n").unwrap();
        assert!(std::process::Command::new("/usr/bin/clang")
            .args(["-arch", "arm64", "-fvisibility=hidden", "-c"])
            .arg(&hc)
            .arg("-o")
            .arg(&ho)
            .status()
            .expect("clang -fvisibility=hidden -c")
            .success());
        assert!(std::process::Command::new("/usr/bin/ar").args(["rcs"]).arg(&ha).arg(&ho).status().expect("ar rcs").success());
        let hlibs = NativeLibs::find(&toks(&["concorde_hidden_static"]), &toks(&[&dir]), &[], &[]).expect("hidden static archive dylib");
        assert_eq!(hlibs.ordinal_of("_concorde_hidden_fn"), Some(2));
        // Shared dylibs (`z`, `c++`) must precede static-archive wrappers in `paths` even when listed after the archive.
        let ordered = NativeLibs::find(&toks(&["concorde_hidden_static", "z", "c++"]), &toks(&[&dir]), &[], &[])
            .expect("shared dylibs before static archive wrapper");
        assert_eq!(ordered.paths.len(), 3);
        assert!(ordered.paths[0].contains("libz"), "got {}", ordered.paths[0]);
        assert!(ordered.paths[1].contains("libc++"), "got {}", ordered.paths[1]);
        assert!(ordered.paths[2].ends_with(".concorde.dylib"), "got {}", ordered.paths[2]);
        assert_eq!(ordered.ordinal_of("_inflate"), Some(2));
        assert_eq!(ordered.ordinal_of("_concorde_hidden_fn"), Some(4));
        // Sibling hidden-visibility archives in the same dir cross-referencing data via direct `arm64_adrp_lo12`
        // (like Luau's `libluaucodegen.a` -> `_luaO_nilobject_` in `libluauvm.a`) must bundle into one dylib.
        let grp = d.join("sibling_group");
        std::fs::create_dir_all(&grp).unwrap();
        let (c1, o1, a1) = (grp.join("def.c"), grp.join("def.o"), grp.join("libconcorde_grp_def.a"));
        let (c2, o2, a2) = (grp.join("use.c"), grp.join("use.o"), grp.join("libconcorde_grp_use.a"));
        std::fs::write(&c1, "const int concorde_grp_tbl[4] = {10, 20, 30, 40};\n").unwrap();
        std::fs::write(&c2, "extern const int concorde_grp_tbl[4];\nint concorde_grp_read(int i) { return concorde_grp_tbl[i & 3]; }\n").unwrap();
        for (c, o, a) in [(&c1, &o1, &a1), (&c2, &o2, &a2)] {
            assert!(std::process::Command::new("/usr/bin/clang")
                .args(["-arch", "arm64", "-fvisibility=hidden", "-O2", "-c"])
                .arg(c).arg("-o").arg(o)
                .status().expect("clang -fvisibility=hidden").success());
            assert!(std::process::Command::new("/usr/bin/ar").args(["rcs"]).arg(a).arg(o).status().expect("ar rcs").success());
        }
        let grp_dir = grp.to_string_lossy().into_owned();
        let bundled = NativeLibs::find(&toks(&["concorde_grp_use", "concorde_grp_def"]), &toks(&[&grp_dir]), &[], &[])
            .expect("sibling hidden archives bundled into one dylib");
        assert_eq!(bundled.paths.len(), 1);
        assert!(bundled.paths[0].contains("_bundle.") && bundled.paths[0].ends_with(".concorde.dylib"), "got {}", bundled.paths[0]);
        assert_eq!(bundled.ordinal_of("_concorde_grp_read"), Some(2));
        assert_eq!(bundled.ordinal_of("_concorde_grp_tbl"), Some(2));
        // Two separate dirs both containing `libparser.a` (like `tree-sitter-gleam` and `tree-sitter-nix`) must
        // both be resolved and loaded into separate wrapper dylibs when `-l parser` is requested.
        let (pdir1, pdir2) = (d.join("parser_a"), d.join("parser_b"));
        std::fs::create_dir_all(&pdir1).unwrap();
        std::fs::create_dir_all(&pdir2).unwrap();
        for (dir_p, sym) in [(&pdir1, "concorde_parser_gleam"), (&pdir2, "concorde_parser_nix")] {
            let (cf, of, af) = (dir_p.join("p.c"), dir_p.join("p.o"), dir_p.join("libparser.a"));
            std::fs::write(&cf, format!("int {sym}(void) {{ return 1; }}\n")).unwrap();
            assert!(std::process::Command::new("/usr/bin/clang")
                .args(["-arch", "arm64", "-c"]).arg(&cf).arg("-o").arg(&of)
                .status().expect("clang -c").success());
            assert!(std::process::Command::new("/usr/bin/ar").args(["rcs"]).arg(&af).arg(&of).status().expect("ar rcs").success());
        }
        let (ps1, ps2) = (pdir1.to_string_lossy().into_owned(), pdir2.to_string_lossy().into_owned());
        let both = NativeLibs::find(&toks(&["parser"]), &toks(&[&ps1, &ps2]), &[], &[])
            .expect("both same-named libparser.a archives resolved");
        assert_eq!(both.paths.len(), 2);
        assert_eq!(both.ordinal_of("_concorde_parser_gleam"), Some(2));
        assert_eq!(both.ordinal_of("_concorde_parser_nix"), Some(3));
        let _ = std::fs::remove_dir_all(&d);
    }

    #[cfg(target_vendor = "apple")]
    #[test]
    fn resolves_x86_64_darwin_sdk_tbd_libraries_and_frameworks() {
        let sys = libsystem_tbd_exports(concorde_load::Arch::X86_64).expect("macOS SDK libSystem.B.tbd");
        assert!(sys.contains("_malloc"), "libSystem.B.tbd missing _malloc");
        assert!(sys.contains("__Unwind_Resume"), "libSystem.B.tbd missing __Unwind_Resume");
        assert!(sys.contains("_stat$INODE64"), "libSystem.B.tbd missing x86_64 _stat$INODE64");
        assert!(!sys.contains("__concorde_nonexistent_sym_xyz"));

        let libs = NativeLibs::find_for_target(
            concorde_load::TargetSpec::X86_64_APPLE_DARWIN,
            &toks(&["z", "objc", "iconv"]),
            &[],
            &toks(&["CoreFoundation", "Security"]),
            &[],
        )
        .expect("x86_64-apple-darwin SDK .tbd resolution");
        assert_eq!(libs.paths.len(), 5);
        assert_eq!(libs.paths[0], "/usr/lib/libz.1.dylib");
        assert_eq!(libs.ordinal_of("_inflate"), Some(2));
        assert_eq!(libs.ordinal_of("_objc_msgSend"), Some(3));
        assert_eq!(libs.ordinal_of("_iconv_open"), Some(4));
        assert_eq!(libs.ordinal_of("_CFRelease"), Some(5));
        assert_eq!(libs.ordinal_of("_SecRandomCopyBytes"), Some(6));
    }

    #[test]
    fn finds_elf_static_archives_in_search_dirs() {
        let d = std::env::temp_dir().join(format!("concorde-elf-archives-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        let a1 = d.join("libfoo.a");
        let a2 = d.join("libbar.a");
        std::fs::write(&a1, b"!<arch>\n").unwrap();
        std::fs::write(&a2, b"!<arch>\n").unwrap();
        let dir = d.to_string_lossy().into_owned();
        let found = find_elf_static_archives(&toks(&["c", "m", "foo", "bar", "foo", "missing"]), &toks(&[&dir]));
        assert_eq!(found, vec![a1.canonicalize().unwrap(), a2.canonicalize().unwrap()]);
        let _ = std::fs::remove_dir_all(&d);
    }
}
