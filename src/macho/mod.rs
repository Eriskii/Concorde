//! Zero-linker standalone macOS Apple Silicon ARM64 Mach-O executable emitter (Track 3C).
//!
//! Emits ready-to-run 64-bit macOS `aarch64-apple-darwin` Mach-O executables directly from
//! an `Arm64Binary` with ZERO external linker (`ld`), ZERO Xcode/SDK dependency, and ZERO
//! external tool invocations:
//!   - 16 KB page-aligned `__PAGEZERO`, `__TEXT` (`__text`), and `__LINKEDIT` segments
//!   - Unified 8-entry builtin dispatch stub table + inline `rodata` (identical layout to `MAP_JIT`)
//!   - Pure-ARM64 embedded Darwin `SVC #0x80` syscall runtime (`write`, `mmap`, `exit`)
//!   - Built-in FIPS 180-4 SHA-256 ad-hoc `LC_CODE_SIGNATURE` (`CodeDirectory v=0x20400`) accepted
//!     immediately by Apple Silicon XNU kernel & `dyld` without calling `/usr/bin/codesign`.

use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::Path;
use std::time::Instant;

use crate::arm64::{Arm64Binary, RT_NUM_BUILTINS, RT_STUB_WORDS, enc, rodata_word, rt_table_word};

mod codesign;
mod runtime_stubs;
#[cfg(test)]
mod tests;

use codesign::build_adhoc_code_signature;
pub(crate) use codesign::sha256;
use runtime_stubs::build_darwin_runtime;

const PAGE_SIZE: usize = 0x4000; // 16 KB Apple Silicon page size
pub(super) const CS_PAGE_SIZE: usize = 0x1000; // 4 KB Apple CodeDirectory hash page size
pub(super) const CS_PAGE_SHIFT: u8 = 12;

const VM_TEXT_BASE: u64 = 0x0000_0001_0000_0000;

// Mach-O header constants
const MH_MAGIC_64: u32 = 0xFEED_FACF;
const CPU_TYPE_ARM64: u32 = 0x0100_000C;
const CPU_SUBTYPE_ARM64_ALL: u32 = 0;
const MH_EXECUTE: u32 = 2;
const MH_NOUNDEFS: u32 = 0x0000_0001;
const MH_DYLDLINK: u32 = 0x0000_0004;
const MH_TWOLEVEL: u32 = 0x0000_0080;
const MH_PIE: u32 = 0x0020_0000;

// Load command constants
const LC_SYMTAB: u32 = 0x0000_0002;
const LC_DYSYMTAB: u32 = 0x0000_000B;
const LC_LOAD_DYLIB: u32 = 0x0000_000C;
const LC_LOAD_DYLINKER: u32 = 0x0000_000E;
const LC_SEGMENT_64: u32 = 0x0000_0019;
const LC_UUID: u32 = 0x0000_001B;
const LC_CODE_SIGNATURE: u32 = 0x0000_001D;
const LC_BUILD_VERSION: u32 = 0x0000_0032;
const LC_DYLD_INFO_ONLY: u32 = 0x8000_0022;
const LC_MAIN: u32 = 0x8000_0028;

// Section flags & VM protection
const S_ATTR_PURE_INSTRUCTIONS: u32 = 0x8000_0000;
const S_ATTR_SOME_INSTRUCTIONS: u32 = 0x0000_0400;
const VM_PROT_READ: u32 = 1;
const VM_PROT_EXEC: u32 = 4;

// Platform / SDK versions
const PLATFORM_MACOS: u32 = 1;
const MACOS_14_0_0: u32 = (14 << 16) | (0 << 8);

// Code signature constants
pub(super) const CSMAGIC_EMBEDDED_SIGNATURE: u32 = 0xFADE_0CC0;
pub(super) const CSMAGIC_CODEDIRECTORY: u32 = 0xFADE_0C02;
pub(super) const CSSLOT_CODEDIRECTORY: u32 = 0;
pub(super) const CS_VERSION: u32 = 0x0002_0400;
pub(super) const CS_ADHOC: u32 = 0x0000_0002;
pub(super) const CS_LINKER_SIGNED: u32 = 0x0002_0000;
pub(super) const CS_HASHTYPE_SHA256: u8 = 2;
pub(super) const CS_EXECSEG_MAIN_BINARY: u64 = 1;

// Darwin ARM64 BSD syscall numbers (XNU)
pub(super) const SYS_EXIT: u32 = 1;
pub(super) const SYS_WRITE: u32 = 4;
pub(super) const SYS_MMAP: u32 = 197;

// Signed 26-bit branch reach in 32-bit words (±128 MB)
pub(super) const MAX_BRANCH26_REL: i64 = (1 << 25) - 1;
pub(super) const MIN_BRANCH26_REL: i64 = -(1 << 25);

/// Summary metrics for an emitted standalone macOS ARM64 Mach-O executable.
#[derive(Debug, Clone)]
pub struct MachoStats {
    pub total_bytes: usize,
    pub text_bytes: usize,
    pub code_words: usize,
    pub runtime_words: usize,
    pub rodata_bytes: usize,
    pub sig_bytes: usize,
    pub entry_offset: u64,
    pub emit_ms: f64,
}

#[inline]
pub(super) const fn align_up(val: usize, align: usize) -> usize {
    (val + align - 1) & !(align - 1)
}

/// Emit a standalone, ad-hoc signed macOS ARM64 Mach-O executable to `out_path` (`chmod 0755`).
pub fn emit_macho_executable(bin: &Arm64Binary, entry_fn: &str, out_path: &Path) -> Result<MachoStats, String> {
    let ident = out_path.file_name().and_then(|s| s.to_str()).filter(|s| !s.is_empty()).unwrap_or("eris_out");

    let (bytes, stats) = build_macho_with_stats(bin, entry_fn, ident)?;

    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("Failed to create output directory '{}': {}", parent.display(), e))?;
        }
    }

    // Remove any existing file first so macOS Apple Silicon allocates a fresh inode/vnode
    // (overwriting an executed Mach-O in-place hits the kernel's cached CS_ADHOC vnode blob).
    let _ = fs::remove_file(out_path);
    fs::write(out_path, &bytes).map_err(|e| format!("Failed to write Mach-O '{}': {}", out_path.display(), e))?;

    let mut perms = fs::metadata(out_path)
        .map_err(|e| format!("Failed to stat Mach-O '{}': {}", out_path.display(), e))?
        .permissions();
    perms.set_mode(0o755);
    fs::set_permissions(out_path, perms).map_err(|e| format!("Failed to chmod +x '{}': {}", out_path.display(), e))?;

    Ok(stats)
}

/// Build a complete, ready-to-execute macOS ARM64 Mach-O executable in memory.
pub fn build_macho_bytes(bin: &Arm64Binary, entry_fn: &str) -> Result<Vec<u8>, String> {
    let (bytes, _stats) = build_macho_with_stats(bin, entry_fn, "eris_out")?;
    Ok(bytes)
}

/// Build Mach-O executable bytes together with detailed layout & timing statistics.
pub fn build_macho_with_stats(
    bin: &Arm64Binary,
    entry_fn: &str,
    identifier: &str,
) -> Result<(Vec<u8>, MachoStats), String> {
    let t0 = Instant::now();

    let entry = bin
        .functions
        .get(entry_fn)
        .ok_or_else(|| format!("Entry function '{}' not found in ARM64 binary", entry_fn))?;
    if bin.words.is_empty() {
        return Err("Cannot emit Mach-O executable from empty ARM64 binary".to_string());
    }
    if (entry.word_offset as usize) >= bin.words.len() {
        return Err(format!(
            "Entry function '{}' word offset {} out of range (code_words={})",
            entry_fn,
            entry.word_offset,
            bin.words.len()
        ));
    }

    let user_words = bin.words.len();
    let stub_table_w = rt_table_word(user_words as u32) as usize;
    let rodata_start_w = rodata_word(user_words as u32) as usize;
    let rodata_padded_bytes = align_up(bin.rodata.len(), 16);
    let runtime_base_w = rodata_start_w + rodata_padded_bytes / 4;

    // Build pure-ARM64 Darwin syscall runtime + `_start` trampoline.
    let rt = build_darwin_runtime(runtime_base_w, entry.word_offset as usize)?;

    // Assemble __TEXT,__text payload:
    //   [0..user_words]                   : compiled user ARM64 words
    //   [user_words..stub_table_w]        : 0..3 NOP words (16B align)
    //   [stub_table_w..stub_table_w + 32] : 8 builtin B stubs (16B each)
    //   [rodata_start_w..runtime_base_w]  : rodata bytes (zero-padded to 16B)
    //   [runtime_base_w..total_words]     : _start + pure-ARM64 Darwin runtime
    let total_text_words = runtime_base_w + rt.words.len();
    let text_sect_size = total_text_words * 4;
    let mut text_bytes = vec![0u8; text_sect_size];

    for (i, &w) in bin.words.iter().enumerate() {
        text_bytes[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
    }
    for i in user_words..stub_table_w {
        text_bytes[i * 4..i * 4 + 4].copy_from_slice(&enc::nop().to_le_bytes());
    }
    for id in 0..(RT_NUM_BUILTINS as usize) {
        let stub_w = stub_table_w + id * (RT_STUB_WORDS as usize);
        let target_w = runtime_base_w + rt.builtin_words[id];
        let rel = (target_w as i64) - (stub_w as i64);
        if !(MIN_BRANCH26_REL..=MAX_BRANCH26_REL).contains(&rel) {
            return Err(format!(
                "Builtin {} stub branch delta {} exceeds 26-bit ARM64 reach (rodata too large)",
                id, rel
            ));
        }
        let stub = [enc::b(rel as i32), enc::nop(), enc::nop(), enc::nop()];
        let base = stub_w * 4;
        for (k, &sw) in stub.iter().enumerate() {
            text_bytes[base + k * 4..base + k * 4 + 4].copy_from_slice(&sw.to_le_bytes());
        }
    }
    if !bin.rodata.is_empty() {
        let ro_off = rodata_start_w * 4;
        text_bytes[ro_off..ro_off + bin.rodata.len()].copy_from_slice(&bin.rodata);
    }
    for (i, &rw) in rt.words.iter().enumerate() {
        let off = (runtime_base_w + i) * 4;
        text_bytes[off..off + 4].copy_from_slice(&rw.to_le_bytes());
    }

    // Load command table sizes (fixed layout, 12 commands, 624 bytes).
    let dylinker_cmd_size = align_up(12 + b"/usr/lib/dyld\0".len(), 8); // 32
    let dylib_cmd_size = align_up(24 + b"/usr/lib/libSystem.B.dylib\0".len(), 8); // 56
    let ncmds: u32 = 12;
    let sizeofcmds: usize = 72 // __PAGEZERO
        + (72 + 80) // __TEXT + __text
        + 72 // __LINKEDIT
        + 48 // LC_DYLD_INFO_ONLY
        + 24 // LC_SYMTAB
        + 80 // LC_DYSYMTAB
        + dylinker_cmd_size
        + 24 // LC_UUID
        + 24 // LC_BUILD_VERSION
        + 24 // LC_MAIN
        + dylib_cmd_size
        + 16; // LC_CODE_SIGNATURE

    let text_sect_off = align_up(32 + sizeofcmds, 16);
    let text_seg_size = align_up(text_sect_off + text_sect_size, PAGE_SIZE);
    let entry_file_off = (text_sect_off + (runtime_base_w + rt.start_word) * 4) as u64;

    // __LINKEDIT layout:
    //   [text_seg_size .. text_seg_size + 16]  : minimal 4-byte empty string table + 12B align pad
    //   [sig_off .. sig_off + sig_datasize]    : ad-hoc SHA-256 SuperBlob + CodeDirectory (16B padded)
    let linkedit_prefix_len: usize = 16;
    let sig_off = text_seg_size + linkedit_prefix_len;

    let ident = if identifier.is_empty() { "eris_out" } else { identifier };
    let n_code_slots = sig_off.div_ceil(CS_PAGE_SIZE);
    let cd_header_len = 88usize; // CS_CodeDirectory v=0x20400
    let ident_len_nul = ident.len() + 1;
    let cd_len = cd_header_len + ident_len_nul + n_code_slots * 32;
    let superblob_len = 20 + cd_len;
    let sig_datasize = align_up(superblob_len, 16);

    let linkedit_filesize = linkedit_prefix_len + sig_datasize;
    let linkedit_vmsize = align_up(linkedit_filesize, PAGE_SIZE);
    let total_file_size = sig_off + sig_datasize;

    // Deterministic UUID derived from SHA-256 of the __text payload & entry offset.
    let mut uuid_seed = Vec::with_capacity(text_bytes.len() + 8);
    uuid_seed.extend_from_slice(&entry_file_off.to_le_bytes());
    uuid_seed.extend_from_slice(&text_bytes);
    let uuid_digest = sha256(&uuid_seed);
    let mut uuid = [0u8; 16];
    uuid.copy_from_slice(&uuid_digest[..16]);
    uuid[6] = (uuid[6] & 0x0F) | 0x40; // RFC 4122 version 4 bits
    uuid[8] = (uuid[8] & 0x3F) | 0x80; // RFC 4122 variant bits

    // Serialize Mach-O file up to `sig_off`.
    let mut out = Vec::with_capacity(total_file_size);

    // 0. Mach-O 64-bit Header (32 bytes)
    push_u32(&mut out, MH_MAGIC_64);
    push_u32(&mut out, CPU_TYPE_ARM64);
    push_u32(&mut out, CPU_SUBTYPE_ARM64_ALL);
    push_u32(&mut out, MH_EXECUTE);
    push_u32(&mut out, ncmds);
    push_u32(&mut out, sizeofcmds as u32);
    push_u32(&mut out, MH_NOUNDEFS | MH_DYLDLINK | MH_TWOLEVEL | MH_PIE);
    push_u32(&mut out, 0); // reserved

    let cmds_start = out.len();

    // 1. LC_SEGMENT_64 __PAGEZERO
    push_segment64(&mut out, "__PAGEZERO", 0, VM_TEXT_BASE, 0, 0, 0, 0, 0, 0);

    // 2. LC_SEGMENT_64 __TEXT + Section __text
    push_segment64(
        &mut out,
        "__TEXT",
        VM_TEXT_BASE,
        text_seg_size as u64,
        0,
        text_seg_size as u64,
        VM_PROT_READ | VM_PROT_EXEC,
        VM_PROT_READ | VM_PROT_EXEC,
        1,
        0,
    );
    push_section64(
        &mut out,
        "__text",
        "__TEXT",
        VM_TEXT_BASE + text_sect_off as u64,
        text_sect_size as u64,
        text_sect_off as u32,
        4, // 2^4 = 16-byte alignment
        S_ATTR_PURE_INSTRUCTIONS | S_ATTR_SOME_INSTRUCTIONS,
    );

    // 3. LC_SEGMENT_64 __LINKEDIT
    push_segment64(
        &mut out,
        "__LINKEDIT",
        VM_TEXT_BASE + text_seg_size as u64,
        linkedit_vmsize as u64,
        text_seg_size as u64,
        linkedit_filesize as u64,
        VM_PROT_READ,
        VM_PROT_READ,
        0,
        0,
    );

    // 4. LC_DYLD_INFO_ONLY (empty: zero rebases, zero binds, zero exports)
    push_u32(&mut out, LC_DYLD_INFO_ONLY);
    push_u32(&mut out, 48);
    for _ in 0..10 {
        push_u32(&mut out, 0);
    }

    // 5. LC_SYMTAB (minimal empty table pointing to 4 zero bytes in __LINKEDIT)
    push_u32(&mut out, LC_SYMTAB);
    push_u32(&mut out, 24);
    push_u32(&mut out, text_seg_size as u32); // symoff
    push_u32(&mut out, 0); // nsyms
    push_u32(&mut out, text_seg_size as u32); // stroff
    push_u32(&mut out, 4); // strsize

    // 6. LC_DYSYMTAB (empty)
    push_u32(&mut out, LC_DYSYMTAB);
    push_u32(&mut out, 80);
    for _ in 0..18 {
        push_u32(&mut out, 0);
    }

    // 7. LC_LOAD_DYLINKER (/usr/lib/dyld)
    push_u32(&mut out, LC_LOAD_DYLINKER);
    push_u32(&mut out, dylinker_cmd_size as u32);
    push_u32(&mut out, 12); // name offset
    push_padded_cstr(&mut out, b"/usr/lib/dyld", dylinker_cmd_size - 12);

    // 8. LC_UUID
    push_u32(&mut out, LC_UUID);
    push_u32(&mut out, 24);
    out.extend_from_slice(&uuid);

    // 9. LC_BUILD_VERSION (macOS 14.0.0)
    push_u32(&mut out, LC_BUILD_VERSION);
    push_u32(&mut out, 24);
    push_u32(&mut out, PLATFORM_MACOS);
    push_u32(&mut out, MACOS_14_0_0);
    push_u32(&mut out, MACOS_14_0_0);
    push_u32(&mut out, 0); // ntools

    // 10. LC_MAIN
    push_u32(&mut out, LC_MAIN);
    push_u32(&mut out, 24);
    push_u64(&mut out, entry_file_off);
    push_u64(&mut out, 0); // default stack size

    // 11. LC_LOAD_DYLIB (/usr/lib/libSystem.B.dylib)
    push_u32(&mut out, LC_LOAD_DYLIB);
    push_u32(&mut out, dylib_cmd_size as u32);
    push_u32(&mut out, 24); // name offset
    push_u32(&mut out, 2); // timestamp
    push_u32(&mut out, (1356 << 16) | 0); // current_version 1356.0.0
    push_u32(&mut out, 1 << 16); // compatibility_version 1.0.0
    push_padded_cstr(&mut out, b"/usr/lib/libSystem.B.dylib", dylib_cmd_size - 24);

    // 12. LC_CODE_SIGNATURE
    push_u32(&mut out, LC_CODE_SIGNATURE);
    push_u32(&mut out, 16);
    push_u32(&mut out, sig_off as u32);
    push_u32(&mut out, sig_datasize as u32);

    debug_assert_eq!(out.len() - cmds_start, sizeofcmds);

    // Pad header up to `text_sect_off`, write __text, then pad __TEXT to 16 KB boundary.
    out.resize(text_sect_off, 0);
    out.extend_from_slice(&text_bytes);
    out.resize(text_seg_size, 0);

    // Write __LINKEDIT prefix (minimal empty string table, padded to 16B).
    out.resize(sig_off, 0);
    debug_assert_eq!(out.len(), sig_off);

    // Compute and append ad-hoc SHA-256 SuperBlob + CodeDirectory (v=0x20400).
    let sig_blob = build_adhoc_code_signature(&out, ident, text_seg_size as u64, sig_datasize);
    debug_assert_eq!(sig_blob.len(), sig_datasize);
    out.extend_from_slice(&sig_blob);
    debug_assert_eq!(out.len(), total_file_size);

    let stats = MachoStats {
        total_bytes: out.len(),
        text_bytes: text_sect_size,
        code_words: user_words,
        runtime_words: rt.words.len(),
        rodata_bytes: bin.rodata.len(),
        sig_bytes: sig_datasize,
        entry_offset: entry_file_off,
        emit_ms: t0.elapsed().as_secs_f64() * 1000.0,
    };

    Ok((out, stats))
}

// --- Binary Serialization Helpers ---

#[inline]
pub(super) fn push_u32(buf: &mut Vec<u8>, v: u32) {
    buf.extend_from_slice(&v.to_le_bytes());
}

#[inline]
pub(super) fn push_u64(buf: &mut Vec<u8>, v: u64) {
    buf.extend_from_slice(&v.to_le_bytes());
}

#[inline]
pub(super) fn push_u32_be(buf: &mut Vec<u8>, v: u32) {
    buf.extend_from_slice(&v.to_be_bytes());
}

#[inline]
pub(super) fn push_u64_be(buf: &mut Vec<u8>, v: u64) {
    buf.extend_from_slice(&v.to_be_bytes());
}

fn push_fixed_name16(buf: &mut Vec<u8>, name: &str) {
    let mut fixed = [0u8; 16];
    let bytes = name.as_bytes();
    let n = bytes.len().min(16);
    fixed[..n].copy_from_slice(&bytes[..n]);
    buf.extend_from_slice(&fixed);
}

fn push_padded_cstr(buf: &mut Vec<u8>, s: &[u8], total_len: usize) {
    debug_assert!(s.len() + 1 <= total_len);
    buf.extend_from_slice(s);
    buf.push(0);
    buf.resize(buf.len() + (total_len - s.len() - 1), 0);
}

#[allow(clippy::too_many_arguments)]
fn push_segment64(
    buf: &mut Vec<u8>,
    name: &str,
    vmaddr: u64,
    vmsize: u64,
    fileoff: u64,
    filesize: u64,
    maxprot: u32,
    initprot: u32,
    nsects: u32,
    flags: u32,
) {
    let cmdsize = 72 + nsects * 80;
    push_u32(buf, LC_SEGMENT_64);
    push_u32(buf, cmdsize);
    push_fixed_name16(buf, name);
    push_u64(buf, vmaddr);
    push_u64(buf, vmsize);
    push_u64(buf, fileoff);
    push_u64(buf, filesize);
    push_u32(buf, maxprot);
    push_u32(buf, initprot);
    push_u32(buf, nsects);
    push_u32(buf, flags);
}

#[allow(clippy::too_many_arguments)]
fn push_section64(
    buf: &mut Vec<u8>,
    sectname: &str,
    segname: &str,
    addr: u64,
    size: u64,
    offset: u32,
    align: u32,
    flags: u32,
) {
    push_fixed_name16(buf, sectname);
    push_fixed_name16(buf, segname);
    push_u64(buf, addr);
    push_u64(buf, size);
    push_u32(buf, offset);
    push_u32(buf, align);
    push_u32(buf, 0); // reloff
    push_u32(buf, 0); // nreloc
    push_u32(buf, flags);
    push_u32(buf, 0); // reserved1
    push_u32(buf, 0); // reserved2
    push_u32(buf, 0); // reserved3
}
