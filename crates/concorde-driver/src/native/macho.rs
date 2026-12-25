//! Mach-O export-trie readers (both on-disk thin/universal dylibs and in-memory macOS dyld shared cache images).

use super::Exports;
#[cfg(target_vendor = "apple")]
use concorde_cpu::FxSet;
#[cfg(target_vendor = "apple")]
use std::ffi::CStr;
use std::ffi::CString;

const CPU_TYPE_X86_64: u32 = 0x0100_0007;
const CPU_TYPE_ARM64: u32 = 0x0100_000c;

pub(super) fn mach_cpu_type(arch: concorde_load::Arch) -> u32 {
    match arch {
        concorde_load::Arch::Aarch64 => CPU_TYPE_ARM64,
        concorde_load::Arch::X86_64 => CPU_TYPE_X86_64,
    }
}

/// Probes `path` via `dlopen(RTLD_LAZY | RTLD_LOCAL)` without checking `Path::exists()` (required for macOS 11+
/// dyld-shared-cache frameworks and system dylibs). Returns `(canonical_install_path, Exports::Shared)` on success.
pub(super) fn dlopen_shared(path: &str) -> Result<Option<(String, Exports)>, String> {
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
pub(super) fn image_matches(req: &str, loaded: &str) -> bool {
    if req == loaded {
        return true;
    }
    // Framework symlink: `<dir>/<Name>.framework/<Name>` -> `<dir>/<Name>.framework/Versions/<V>/<Name>`.
    if let Some((prefix, tail)) = req.rsplit_once(".framework/") {
        return loaded.strip_prefix(prefix).is_some_and(|s| s.starts_with(".framework/"))
            && loaded.strip_suffix(tail).is_some_and(|s| s.ends_with('/'));
    }
    // Versioned system dylib: `/usr/lib/libfoo.dylib` -> `/usr/lib/libfoo.A.dylib` or `/usr/lib/libfoo.1.dylib`.
    if let Some(stem) = req.strip_suffix(".dylib") {
        return loaded.strip_prefix(stem).is_some_and(|s| s.starts_with('.')) && loaded.ends_with(".dylib");
    }
    false
}

#[cfg(target_vendor = "apple")]
pub(super) fn dladdr_matches(ptr: *const libc::c_void, path: &str) -> bool {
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
pub(super) fn dladdr_matches(_ptr: *const libc::c_void, _path: &str) -> bool {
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
            if let Some(j) = images.iter().position(|(n, _, _)| image_matches(target, n)) {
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
fn parse_in_memory_macho(hdr: *const u8, slide: isize) -> (Option<(usize, usize)>, Vec<&'static str>) {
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
                    // SAFETY: dyld guarantees a process-lifetime NUL-terminated path inside the load command.
                    let s = unsafe { CStr::from_ptr(hdr.add(at + name_off) as *const libc::c_char) };
                    if let Ok(path) = s.to_str() {
                        reexports.push(path);
                    }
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
pub(super) fn trie_contains(t: &[u8], sym: &[u8]) -> bool {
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

/// Reads only the raw export-trie bytes (`LC_DYLD_EXPORTS_TRIE` or `LC_DYLD_INFO(_ONLY)`) of a 64-bit Mach-O dylib
/// (thin or universal slice matching `cpu`), avoiding reading the full binary (e.g. 143 MB `libLLVM.dylib`).
pub(super) fn read_export_trie_for_cpu(path: &str, cpu: u32) -> Result<Vec<u8>, String> {
    use std::io::{Read, Seek, SeekFrom};
    let mut f = std::fs::File::open(path).map_err(|e| format!("reading {path}: {e}"))?;
    let mut magic = [0u8; 8];
    f.read_exact(&mut magic).map_err(|e| format!("{path}: {e}"))?;
    let slice_off: u64 = if &magic[..4] == b"\xCA\xFE\xBA\xBE" {
        let count = (u32::from_be_bytes(magic[4..8].try_into().unwrap()) as usize).min(16);
        let mut archs = [0u8; 16 * 20];
        f.read_exact(&mut archs[..count * 20]).map_err(|e| format!("truncated universal header: {e}"))?;
        let mut found = None;
        for i in 0..count {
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
