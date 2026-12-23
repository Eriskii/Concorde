//! Static archive discovery (`.a`) for ELF & Mach-O, `N_PEXT` unhiding for hidden-visibility Mach-O archives,
//! and cached wrapper dylib generation via `/usr/bin/clang`.

use concorde_cpu::FxSet;
use std::path::{Path, PathBuf};

/// Standard POSIX/Linux system libraries provided by libc/libm/libgcc (not static `.a` archives to embed).
const ELF_SYSTEM_LIBS: &[&str] = &["c", "m", "dl", "pthread", "rt", "util", "gcc_s", "gcc", "unwind"];

/// Resolves `-l [static=]NAME` static archives (`lib<name>.a`) in `dirs` for ELF targets, skipping standard system
/// libraries and deduplicating resolved canonical paths.
pub fn find_elf_static_archives(names: &[String], dirs: &[String]) -> Vec<PathBuf> {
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
