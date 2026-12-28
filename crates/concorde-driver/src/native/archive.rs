//! Static archive discovery (`.a`) for ELF & Mach-O, `N_PEXT` unhiding for hidden-visibility Mach-O archives,
//! and cached wrapper dylib generation via `/usr/bin/clang`.

use concorde_codegen::elf::ElfArch;
use concorde_cpu::FxSet;
use concorde_load::{Arch, Env, Os, TargetSpec};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

/// Libraries that every Linux program of ours has without asking: what is in them comes with libc, libm and libgcc.
const ELF_SYSTEM_LIBS: &[&str] = &["c", "m", "dl", "pthread", "rt", "util", "gcc_s", "gcc", "gcc_eh", "unwind"];
/// The same on musl, whose `libc.so` holds these too.
const MUSL_SYSTEM_LIBS: &[&str] = &["crypt", "resolv", "xnet"];
/// Libraries of glibc and GCC under the names that programs load them by, which never changed: they need no file here.
const LINUX_SONAMES: &[(&str, &str)] =
    &[("resolv", "libresolv.so.2"), ("anl", "libanl.so.1"), ("stdc++", "libstdc++.so.6")];
/// Standard Android NDK / Bionic dynamic libraries present on every API 24+ arm64-v8a device.
const ANDROID_SONAMES: &[(&str, &str)] = &[
    ("log", "liblog.so"),
    ("android", "libandroid.so"),
    ("EGL", "libEGL.so"),
    ("GLESv2", "libGLESv2.so"),
    ("GLESv3", "libGLESv3.so"),
    ("vulkan", "libvulkan.so"),
    ("z", "libz.so"),
    ("c++_shared", "libc++_shared.so"),
    ("aaudio", "libaaudio.so"),
    ("OpenSLES", "libOpenSLES.so"),
    ("camera2ndk", "libcamera2ndk.so"),
    ("mediandk", "libmediandk.so"),
    ("jnigraphics", "libjnigraphics.so"),
];

/// The library a `-l` or `#[link]` asks for (`static=NAME` where it has to be an archive), without the kind.
pub fn lib_name(lib: &str) -> &str {
    lib.strip_prefix("static=").unwrap_or(lib)
}

/// What an ELF image is linked with because of `-l` and `#[link]`.
#[derive(Debug, Default, PartialEq)]
pub struct ElfLibs {
    /// Archives, objects and shared libraries (`ModuleBuf::link_files`).
    pub files: Vec<PathBuf>,
    /// Libraries known by name only, to be loaded at run time (`ModuleBuf::dylibs`).
    pub sonames: Vec<String>,
}

/// Finds the libraries `libs` in `dirs` as a linker does: the first folder with a `lib<name>.so` or `lib<name>.a` for
/// this target has it, and the shared one is taken where both are. An archive only for `static=NAME`, and first of all
/// with `prefer_static`. Of an archive every copy in `dirs` counts: crates may have different ones of one name
/// (`tree-sitter-gleam` and `tree-sitter-nix` both have a `libparser.a`). An error names every library that is missing.
pub fn find_elf_libs(
    target: TargetSpec,
    libs: &[String],
    dirs: &[String],
    prefer_static: bool,
) -> Result<ElfLibs, String> {
    let machine = if target.arch == Arch::Aarch64 { ElfArch::Aarch64 } else { ElfArch::X86_64 }.machine();
    let mut out = ElfLibs::default();
    let (mut seen, mut missing) = (FxSet::default(), Vec::new());
    for name in libs.iter().map(|l| lib_name(l)) {
        if !seen.insert(name) {
            continue;
        }
        let system = ELF_SYSTEM_LIBS.contains(&name) || (target.env == Env::Musl && MUSL_SYSTEM_LIBS.contains(&name));
        if system {
            // (A copy of glibc's says what a newer one than we know has. In a system's folder `libc.so` is a script.)
            if target.env == Env::Gnu
                && matches!(name, "c" | "m")
                && let Some(p) = dirs
                    .iter()
                    .map(|d| Path::new(d).join(format!("lib{name}.so")))
                    .find(|p| p.is_file() && fits(p, machine).is_ok())
            {
                let p = p.canonicalize().unwrap_or(p);
                if !out.files.contains(&p) {
                    out.files.push(p);
                }
            }
            continue;
        }
        let only_static = libs.iter().any(|l| l.strip_prefix("static=") == Some(name));
        // `-l static:+verbatim=libfoo.a` or `-l +verbatim=libbar.so.1` gives the file's name.
        let verbatim_a = name.ends_with(".a");
        let verbatim_so = !verbatim_a && (name.ends_with(".so") || name.contains(".so."));
        let verbatim = verbatim_a || verbatim_so;
        let mut unfit = Vec::new();
        // (The folder's position, the file.)
        let mut find = |filename: String| -> Vec<(usize, PathBuf)> {
            let mut found = Vec::new();
            for (i, p) in dirs.iter().map(|d| Path::new(d).join(&filename)).enumerate().filter(|(_, p)| p.is_file()) {
                match fits(&p, machine) {
                    Ok(()) => found.push((i, p)),
                    Err(why) => unfit.push(format!("{} {why}", p.display())),
                }
            }
            found
        };
        let files = if verbatim_a {
            find(name.to_string())
        } else if verbatim_so {
            if only_static { Vec::new() } else { find(name.to_string()).into_iter().take(1).collect() }
        } else {
            let mut files = find(format!("lib{name}.a"));
            if !only_static
                && !(prefer_static && !files.is_empty())
                && let Some(shared) = find(format!("lib{name}.so")).into_iter().next()
                && files.first().is_none_or(|a| shared.0 <= a.0)
            {
                files = vec![shared];
            }
            files
        };
        for (_, p) in &files {
            let p = p.canonicalize().unwrap_or_else(|_| p.clone());
            if !out.files.contains(&p) {
                out.files.push(p);
            }
        }
        if !files.is_empty() {
            continue;
        }
        let soname = match target.os {
            Os::Linux if !only_static => LINUX_SONAMES.iter().find(|s| s.0 == name),
            Os::Android if !only_static => ANDROID_SONAMES.iter().find(|s| s.0 == name),
            _ => None,
        };
        if let Some((_, soname)) = soname {
            out.sonames.push(soname.to_string());
            continue;
        }
        let wanted = match (verbatim, only_static) {
            (true, _) => name.to_string(),
            (_, true) => format!("{name} (lib{name}.a)"),
            _ => format!("{name} (lib{name}.so or lib{name}.a)"),
        };
        missing.push(std::iter::once(wanted).chain(unfit).collect::<Vec<_>>().join("; "));
    }
    if missing.is_empty() {
        return Ok(out);
    }
    let dirs = if dirs.is_empty() { "no folder was given with -L".into() } else { format!("looked in {}", dirs.join(", ")) };
    Err(format!(
        "native libraries of the program (`#[link]`, `-l`) not found for {}: {}\n{dirs}; copy them from a system of this \
         kind and give their folder with -L",
        target.triple,
        missing.join(", "),
    ))
}

/// Validates a 64-bit little-endian ELF header (`EI_CLASS == ELFCLASS64`, `EI_DATA == ELFDATA2LSB`, `e_machine`).
fn fits_elf_header(head: &[u8], machine: u16) -> Result<(), String> {
    if head.len() < 20 || !head.starts_with(b"\x7fELF") {
        return Err("is not a library (a linker script? link what it names)".into());
    }
    if head[4] != 2 || head[5] != 1 || u16::from_le_bytes([head[18], head[19]]) != machine {
        return Err("is for another processor".into());
    }
    Ok(())
}

/// Validates the first object member of a standard `!<arch>\n` archive against `machine` (empty archives pass).
fn fits_archive(file: &mut std::fs::File, machine: u16) -> Result<(), String> {
    let file_len = file.metadata().map_err(|e| format!("cannot be read ({e})"))?.len();
    let mut pos = 8u64;
    let mut hdr = [0u8; 60];
    let mut mhead = [0u8; 20];
    while pos + 60 <= file_len {
        file.seek(SeekFrom::Start(pos)).map_err(|e| format!("cannot be read ({e})"))?;
        file.read_exact(&mut hdr).map_err(|e| format!("cannot be read ({e})"))?;
        if &hdr[58..60] != b"`\n" {
            return Err("is not a valid archive".into());
        }
        let size_str = std::str::from_utf8(&hdr[48..58]).unwrap_or("").trim();
        let Ok(size) = size_str.parse::<u64>() else {
            return Err("is not a valid archive".into());
        };
        let data_pos = pos + 60;
        let Some(next) = data_pos.checked_add(size).and_then(|end| end.checked_add(size & 1)) else {
            return Err("is not a valid archive".into());
        };
        let name = std::str::from_utf8(&hdr[0..16]).unwrap_or("").trim_end();
        let is_meta = matches!(name, "/" | "//" | "/SYM64/") || name.starts_with("__.SYMDEF");
        if !is_meta {
            let bsd_ext = name.strip_prefix("#1/").and_then(|s| s.parse::<u64>().ok()).unwrap_or(0);
            let obj_pos = data_pos.saturating_add(bsd_ext);
            let obj_len = size.saturating_sub(bsd_ext);
            if obj_len >= 4 && obj_pos + 4 <= file_len {
                let to_read = obj_len.min(20) as usize;
                file.seek(SeekFrom::Start(obj_pos)).map_err(|e| format!("cannot be read ({e})"))?;
                file.read_exact(&mut mhead[..to_read]).map_err(|e| format!("cannot be read ({e})"))?;
                if mhead[..4] == *b"\x7fELF" {
                    return fits_elf_header(&mhead[..to_read], machine);
                }
                if matches!(
                    &mhead[..4],
                    b"\xCF\xFA\xED\xFE" | b"\xFE\xED\xFA\xCF" | b"\xCE\xFA\xED\xFE" | b"\xCA\xFE\xBA\xBE"
                ) {
                    return Err("is for another processor".into());
                }
            }
        }
        pos = next;
    }
    Ok(())
}

/// Whether the file `p` can be linked into an image for `machine`, and why not.
fn fits(p: &Path, machine: u16) -> Result<(), String> {
    let mut file = std::fs::File::open(p).map_err(|e| format!("cannot be read ({e})"))?;
    let mut buf = [0u8; 20];
    let mut n = 0usize;
    while n < buf.len() {
        match file.read(&mut buf[n..]) {
            Ok(0) => break,
            Ok(k) => n += k,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(format!("cannot be read ({e})")),
        }
    }
    let head = &buf[..n];
    if head.starts_with(b"!<arch>\n") {
        return fits_archive(&mut file, machine);
    }
    if head.starts_with(b"!<thin>\n") {
        return Err("is a thin archive (not supported; rebuild without `ar T`)".into());
    }
    if head.starts_with(b"\x7fELF") {
        return fits_elf_header(head, machine);
    }
    // (A Linux `libncurses.so` is the text `INPUT(libncurses.so.6 -ltinfo)`.)
    Err("is not a library (a linker script? link what it names)".into())
}

/// Finds all distinct canonical static archives (`lib<name>.a`) across `dirs` (only when no on-disk `.dylib` of the
/// same name matches in `dirs`). Collecting every matching directory preserves distinct per-crate archives that share
/// a library name (e.g. `tree-sitter-gleam` and `tree-sitter-nix` both emitting `-l static=parser`).
pub(super) fn find_static_archives(name: &str, dirs: &[String]) -> Vec<PathBuf> {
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
pub(super) fn static_archives_to_dylib(archives: &[PathBuf], arch: &str) -> Result<String, String> {
    let mut canons: Vec<PathBuf> = archives.iter().map(|a| a.canonicalize().unwrap_or_else(|_| a.clone())).collect();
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
    let mut patched_archives: Vec<PathBuf> = Vec::new();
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
