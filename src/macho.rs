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

const PAGE_SIZE: usize = 0x4000; // 16 KB Apple Silicon page size
const CS_PAGE_SIZE: usize = 0x1000; // 4 KB Apple CodeDirectory hash page size
const CS_PAGE_SHIFT: u8 = 12;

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
const CSMAGIC_EMBEDDED_SIGNATURE: u32 = 0xFADE_0CC0;
const CSMAGIC_CODEDIRECTORY: u32 = 0xFADE_0C02;
const CSSLOT_CODEDIRECTORY: u32 = 0;
const CS_VERSION: u32 = 0x0002_0400;
const CS_ADHOC: u32 = 0x0000_0002;
const CS_LINKER_SIGNED: u32 = 0x0002_0000;
const CS_HASHTYPE_SHA256: u8 = 2;
const CS_EXECSEG_MAIN_BINARY: u64 = 1;

// Darwin ARM64 BSD syscall numbers (XNU)
const SYS_EXIT: u32 = 1;
const SYS_WRITE: u32 = 4;
const SYS_MMAP: u32 = 197;

// Signed 26-bit branch reach in 32-bit words (±128 MB)
const MAX_BRANCH26_REL: i64 = (1 << 25) - 1;
const MIN_BRANCH26_REL: i64 = -(1 << 25);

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
const fn align_up(val: usize, align: usize) -> usize {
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
fn push_u32(buf: &mut Vec<u8>, v: u32) {
    buf.extend_from_slice(&v.to_le_bytes());
}

#[inline]
fn push_u64(buf: &mut Vec<u8>, v: u64) {
    buf.extend_from_slice(&v.to_le_bytes());
}

#[inline]
fn push_u32_be(buf: &mut Vec<u8>, v: u32) {
    buf.extend_from_slice(&v.to_be_bytes());
}

#[inline]
fn push_u64_be(buf: &mut Vec<u8>, v: u64) {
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

// --- Pure-ARM64 Embedded Darwin Runtime (`SVC #0x80`) ---

struct DarwinRuntime {
    words: Vec<u32>,
    start_word: usize,
    builtin_words: [usize; RT_NUM_BUILTINS as usize],
}

enum FixupKind {
    B,
    Bl,
    BCond(u32),
    Cbz(u32),
    Cbnz(u32),
}

struct AsmFixup {
    pos: usize,
    label: usize,
    kind: FixupKind,
}

struct AsmBuf {
    words: Vec<u32>,
    labels: Vec<Option<usize>>,
    fixups: Vec<AsmFixup>,
}

impl AsmBuf {
    fn new() -> Self {
        Self { words: Vec::with_capacity(128), labels: Vec::new(), fixups: Vec::new() }
    }

    fn label(&mut self) -> usize {
        let id = self.labels.len();
        self.labels.push(None);
        id
    }

    fn bind(&mut self, label: usize) {
        debug_assert!(self.labels[label].is_none());
        self.labels[label] = Some(self.words.len());
    }

    fn emit(&mut self, word: u32) {
        self.words.push(word);
    }

    fn b(&mut self, label: usize) {
        let pos = self.words.len();
        self.words.push(enc::nop());
        self.fixups.push(AsmFixup { pos, label, kind: FixupKind::B });
    }

    fn bl(&mut self, label: usize) {
        let pos = self.words.len();
        self.words.push(enc::nop());
        self.fixups.push(AsmFixup { pos, label, kind: FixupKind::Bl });
    }

    fn b_cond(&mut self, cond: u32, label: usize) {
        let pos = self.words.len();
        self.words.push(enc::nop());
        self.fixups.push(AsmFixup { pos, label, kind: FixupKind::BCond(cond) });
    }

    fn cbz(&mut self, rt: u32, label: usize) {
        let pos = self.words.len();
        self.words.push(enc::nop());
        self.fixups.push(AsmFixup { pos, label, kind: FixupKind::Cbz(rt) });
    }

    fn cbnz(&mut self, rt: u32, label: usize) {
        let pos = self.words.len();
        self.words.push(enc::nop());
        self.fixups.push(AsmFixup { pos, label, kind: FixupKind::Cbnz(rt) });
    }

    fn finish(mut self) -> (Vec<u32>, Vec<usize>) {
        let resolved: Vec<usize> = self.labels.iter().map(|l| l.expect("unbound runtime label")).collect();
        for f in &self.fixups {
            let target = resolved[f.label];
            let rel = (target as i32) - (f.pos as i32);
            self.words[f.pos] = match f.kind {
                FixupKind::B => enc::b(rel),
                FixupKind::Bl => enc::bl(rel),
                FixupKind::BCond(cond) => enc::b_cond(cond, rel),
                FixupKind::Cbz(rt) => enc::cbz(rt, rel),
                FixupKind::Cbnz(rt) => enc::cbnz(rt, rel),
            };
        }
        (self.words, resolved)
    }
}

fn build_darwin_runtime(runtime_base_w: usize, entry_word_offset: usize) -> Result<DarwinRuntime, String> {
    let mut asm = AsmBuf::new();

    // _start: calls user entry function (preserving x0..x7 if main takes args), then SYS_exit(x0).
    let start_word = asm.words.len();
    let bl_abs_w = runtime_base_w + start_word;
    let rel_entry = (entry_word_offset as i64) - (bl_abs_w as i64);
    if !(MIN_BRANCH26_REL..=MAX_BRANCH26_REL).contains(&rel_entry) {
        return Err(format!("_start -> entry branch delta {} exceeds 26-bit ARM64 reach", rel_entry));
    }
    asm.emit(enc::bl(rel_entry as i32));
    asm.emit(enc::movz(16, SYS_EXIT, 0));
    asm.emit(enc::svc(0x80));
    asm.emit(enc::brk(0));

    let lbl_print_i64 = asm.label();
    let lbl_write_i64 = asm.label();
    let lbl_fmt_i64 = asm.label();
    let lbl_write_str = asm.label();
    let lbl_write_nl = asm.label();
    let lbl_alloc = asm.label();
    let lbl_realloc = asm.label();
    let lbl_dealloc = asm.label();
    let lbl_exit = asm.label();
    let lbl_write_u64 = asm.label();

    // Builtin 0: BUILTIN_PRINT_I64(x0 = val) -> 0 (decimal + '\n')
    asm.bind(lbl_print_i64);
    asm.emit(enc::movz(1, 1, 0));
    asm.emit(enc::movz(2, 0, 0));
    asm.b(lbl_fmt_i64);

    // Builtin 1: BUILTIN_WRITE_I64(x0 = val) -> 0 (decimal, no newline)
    asm.bind(lbl_write_i64);
    asm.emit(enc::movz(1, 0, 0));
    asm.emit(enc::movz(2, 0, 0));
    asm.b(lbl_fmt_i64);

    // Builtin 8: BUILTIN_WRITE_U64(x0 = val) -> 0 (unsigned decimal, no newline)
    asm.bind(lbl_write_u64);
    asm.emit(enc::movz(1, 0, 0));
    asm.emit(enc::movz(2, 1, 0));

    // Shared 64-bit decimal formatter: __rt_fmt_i64(x0 = val, x1 = append_nl, x2 = is_unsigned) -> 0
    // Handles 0, negative integers, i64::MIN, and full 0..=u64::MAX cleanly via unsigned UDIV.
    asm.bind(lbl_fmt_i64);
    {
        let lbl_no_nl = asm.label();
        let lbl_non_neg = asm.label();
        let lbl_digit_loop = asm.label();
        let lbl_do_write = asm.label();

        asm.emit(enc::sub_imm(31, 31, 32, 0)); // sub sp, sp, #32 (16B aligned)
        asm.emit(enc::add_imm(9, 31, 32, 0)); // x9 = write cursor (end of buf)
        asm.emit(enc::mov_reg(14, 9)); // x14 = end pointer
        asm.cbz(1, lbl_no_nl);
        asm.emit(enc::sub_imm(9, 9, 1, 0));
        asm.emit(enc::movz(10, b'\n' as u32, 0));
        asm.emit(enc::strb_uoff(10, 9, 0));
        asm.bind(lbl_no_nl);

        asm.emit(enc::movz(11, 0, 0)); // x11 = is_neg = 0
        asm.cbnz(2, lbl_non_neg); // unsigned -> skip sign check
        asm.emit(enc::cmp_imm(0, 0));
        asm.b_cond(enc::COND_GE, lbl_non_neg);
        asm.emit(enc::movz(11, 1, 0)); // is_neg = 1
        asm.emit(enc::neg_reg(0, 0)); // x0 = unsigned magnitude (works for i64::MIN!)
        asm.bind(lbl_non_neg);

        asm.emit(enc::movz(12, 10, 0)); // divisor = 10
        asm.bind(lbl_digit_loop);
        asm.emit(enc::udiv(13, 0, 12)); // q = u / 10 (unsigned)
        asm.emit(enc::msub(10, 13, 12, 0)); // rem = u - q * 10
        asm.emit(enc::add_imm(10, 10, b'0' as u32, 0)); // '0' + rem
        asm.emit(enc::sub_imm(9, 9, 1, 0));
        asm.emit(enc::strb_uoff(10, 9, 0));
        asm.emit(enc::mov_reg(0, 13));
        asm.cbnz(0, lbl_digit_loop);

        asm.cbz(11, lbl_do_write);
        asm.emit(enc::sub_imm(9, 9, 1, 0));
        asm.emit(enc::movz(10, b'-' as u32, 0));
        asm.emit(enc::strb_uoff(10, 9, 0));

        asm.bind(lbl_do_write);
        asm.emit(enc::movz(0, 1, 0)); // fd = 1 (stdout)
        asm.emit(enc::mov_reg(1, 9)); // buf = x9
        asm.emit(enc::sub_reg(2, 14, 9)); // len = end - buf
        asm.emit(enc::movz(16, SYS_WRITE, 0));
        asm.emit(enc::svc(0x80));
        asm.emit(enc::add_imm(31, 31, 32, 0));
        asm.emit(enc::movz(0, 0, 0));
        asm.emit(enc::ret());
    }

    // Builtin 2: BUILTIN_WRITE_STR(x0 = ptr, x1 = len) -> bytes_written
    asm.bind(lbl_write_str);
    {
        let lbl_zero = asm.label();
        asm.cbz(0, lbl_zero);
        asm.emit(enc::cmp_imm(1, 0));
        asm.b_cond(enc::COND_LE, lbl_zero);
        asm.emit(enc::mov_reg(2, 1)); // x2 = len
        asm.emit(enc::mov_reg(1, 0)); // x1 = ptr
        asm.emit(enc::movz(0, 1, 0)); // x0 = fd 1 (stdout)
        asm.emit(enc::movz(16, SYS_WRITE, 0));
        asm.emit(enc::svc(0x80));
        asm.b_cond(enc::COND_CS, lbl_zero);
        asm.emit(enc::ret());
        asm.bind(lbl_zero);
        asm.emit(enc::movz(0, 0, 0));
        asm.emit(enc::ret());
    }

    // Builtin 3: BUILTIN_WRITE_NL() -> 0
    asm.bind(lbl_write_nl);
    asm.emit(enc::sub_imm(31, 31, 16, 0));
    asm.emit(enc::movz(9, b'\n' as u32, 0));
    asm.emit(enc::strb_uoff(9, 31, 0));
    asm.emit(enc::movz(0, 1, 0));
    asm.emit(enc::mov_sp(1, 31));
    asm.emit(enc::movz(2, 1, 0));
    asm.emit(enc::movz(16, SYS_WRITE, 0));
    asm.emit(enc::svc(0x80));
    asm.emit(enc::add_imm(31, 31, 16, 0));
    asm.emit(enc::movz(0, 0, 0));
    asm.emit(enc::ret());

    // Builtin 4: BUILTIN_ALLOC(x0 = bytes) -> 16KB-aligned zeroed heap ptr via Darwin SYS_mmap
    asm.bind(lbl_alloc);
    {
        let lbl_pos = asm.label();
        let lbl_fail = asm.label();
        asm.emit(enc::cmp_imm(0, 0));
        asm.b_cond(enc::COND_GT, lbl_pos);
        asm.emit(enc::movz(0, 0x4000, 0)); // minimum 16 KB
        asm.bind(lbl_pos);
        asm.emit(enc::movz(9, 0x3FFF, 0));
        asm.emit(enc::add_reg(1, 0, 9));
        asm.emit(enc::bic_reg(1, 1, 9)); // x1 = align_up(bytes, 16384)
        asm.emit(enc::movz(0, 0, 0)); // addr = NULL
        asm.emit(enc::movz(2, 3, 0)); // prot = PROT_READ | PROT_WRITE
        asm.emit(enc::movz(3, 0x1002, 0)); // flags = MAP_PRIVATE | MAP_ANON
        asm.emit(enc::movn(4, 0, 0)); // fd = -1
        asm.emit(enc::movz(5, 0, 0)); // offset = 0
        asm.emit(enc::movz(16, SYS_MMAP, 0));
        asm.emit(enc::svc(0x80));
        asm.b_cond(enc::COND_CS, lbl_fail);
        asm.emit(enc::ret());
        asm.bind(lbl_fail);
        asm.emit(enc::movz(0, 0, 0));
        asm.emit(enc::ret());
    }

    // Builtin 5: BUILTIN_REALLOC(x0 = old_ptr, x1 = old_bytes, x2 = new_bytes) -> new_ptr
    asm.bind(lbl_realloc);
    {
        let lbl_copy_init = asm.label();
        let lbl_copy_loop = asm.label();
        let lbl_done = asm.label();

        asm.emit(enc::sub_imm(31, 31, 32, 0));
        asm.emit(enc::stp_off(0, 1, 31, 0)); // save old_ptr, old_bytes
        asm.emit(enc::stp_off(2, 30, 31, 2)); // save new_bytes, lr
        asm.emit(enc::mov_reg(0, 2));
        asm.bl(lbl_alloc); // x0 = new_ptr
        asm.emit(enc::ldp_off(9, 10, 31, 0)); // x9 = old_ptr, x10 = old_bytes
        asm.emit(enc::ldp_off(11, 30, 31, 2)); // x11 = new_bytes, x30 = lr
        asm.emit(enc::add_imm(31, 31, 32, 0));

        asm.cbz(0, lbl_done);
        asm.cbz(9, lbl_done);
        asm.emit(enc::cmp_imm(10, 0));
        asm.b_cond(enc::COND_LE, lbl_done);
        asm.emit(enc::cmp_imm(11, 0));
        asm.b_cond(enc::COND_LE, lbl_done);

        asm.emit(enc::cmp_reg(10, 11));
        asm.b_cond(enc::COND_LE, lbl_copy_init);
        asm.emit(enc::mov_reg(10, 11)); // x10 = min(old_bytes, new_bytes)

        asm.bind(lbl_copy_init);
        asm.emit(enc::mov_reg(12, 9)); // src = old_ptr
        asm.emit(enc::mov_reg(13, 0)); // dst = new_ptr
        asm.bind(lbl_copy_loop);
        asm.emit(enc::ldrb_uoff(14, 12, 0));
        asm.emit(enc::strb_uoff(14, 13, 0));
        asm.emit(enc::add_imm(12, 12, 1, 0));
        asm.emit(enc::add_imm(13, 13, 1, 0));
        asm.emit(enc::sub_imm(10, 10, 1, 0));
        asm.cbnz(10, lbl_copy_loop);

        asm.bind(lbl_done);
        asm.emit(enc::ret());
    }

    // Builtin 6: BUILTIN_DEALLOC(x0 = ptr) -> 0
    asm.bind(lbl_dealloc);
    asm.emit(enc::movz(0, 0, 0));
    asm.emit(enc::ret());

    // Builtin 7: BUILTIN_EXIT(x0 = code) -> !
    asm.bind(lbl_exit);
    asm.emit(enc::movz(16, SYS_EXIT, 0));
    asm.emit(enc::svc(0x80));
    asm.emit(enc::brk(0));

    let (words, resolved) = asm.finish();
    let builtin_words = [
        resolved[lbl_print_i64],
        resolved[lbl_write_i64],
        resolved[lbl_write_str],
        resolved[lbl_write_nl],
        resolved[lbl_alloc],
        resolved[lbl_realloc],
        resolved[lbl_dealloc],
        resolved[lbl_exit],
        resolved[lbl_write_u64],
    ];

    Ok(DarwinRuntime { words, start_word, builtin_words })
}

// --- Apple Ad-Hoc Linker-Signed SHA-256 `LC_CODE_SIGNATURE` ---

fn build_adhoc_code_signature(binary_prefix: &[u8], ident: &str, exec_seg_limit: u64, padded_size: usize) -> Vec<u8> {
    let code_limit = binary_prefix.len();
    let n_code_slots = code_limit.div_ceil(CS_PAGE_SIZE);
    let cd_header_len: u32 = 88; // CS_CodeDirectory v=0x20400 (through execSegFlags)
    let ident_len_nul = (ident.len() + 1) as u32;
    let hash_offset = cd_header_len + ident_len_nul;
    let cd_len = hash_offset + (n_code_slots as u32) * 32;
    let superblob_len = 20 + cd_len;

    let mut blob = Vec::with_capacity(padded_size);

    // CS_SuperBlob (big-endian)
    push_u32_be(&mut blob, CSMAGIC_EMBEDDED_SIGNATURE);
    push_u32_be(&mut blob, superblob_len);
    push_u32_be(&mut blob, 1); // count = 1 blob
    // CS_BlobIndex[0]
    push_u32_be(&mut blob, CSSLOT_CODEDIRECTORY);
    push_u32_be(&mut blob, 20); // offset to CodeDirectory

    // CS_CodeDirectory v=0x20400 (88-byte header, big-endian)
    push_u32_be(&mut blob, CSMAGIC_CODEDIRECTORY);
    push_u32_be(&mut blob, cd_len);
    push_u32_be(&mut blob, CS_VERSION);
    push_u32_be(&mut blob, CS_ADHOC | CS_LINKER_SIGNED);
    push_u32_be(&mut blob, hash_offset);
    push_u32_be(&mut blob, cd_header_len); // identOffset = 88
    push_u32_be(&mut blob, 0); // nSpecialSlots
    push_u32_be(&mut blob, n_code_slots as u32);
    push_u32_be(&mut blob, code_limit as u32);
    blob.push(32); // hashSize = 32 bytes (SHA-256)
    blob.push(CS_HASHTYPE_SHA256);
    blob.push(0); // platform
    blob.push(CS_PAGE_SHIFT); // pageSize = 12 (4096 bytes)
    push_u32_be(&mut blob, 0); // spare2
    push_u32_be(&mut blob, 0); // scatterOffset (v20100)
    push_u32_be(&mut blob, 0); // teamOffset (v20200)
    push_u32_be(&mut blob, 0); // spare3 (v20300)
    push_u64_be(&mut blob, 0); // codeLimit64 (v20300)
    push_u64_be(&mut blob, 0); // execSegBase (v20400)
    push_u64_be(&mut blob, exec_seg_limit); // execSegLimit (v20400)
    push_u64_be(&mut blob, CS_EXECSEG_MAIN_BINARY); // execSegFlags (v20400)

    // Identifier C-string
    blob.extend_from_slice(ident.as_bytes());
    blob.push(0);

    // Per-4KB-page SHA-256 digests over [0..code_limit]
    for page in 0..n_code_slots {
        let start = page * CS_PAGE_SIZE;
        let end = (start + CS_PAGE_SIZE).min(code_limit);
        let digest = sha256(&binary_prefix[start..end]);
        blob.extend_from_slice(&digest);
    }

    debug_assert_eq!(blob.len(), superblob_len as usize);
    blob.resize(padded_size, 0);
    blob
}

// --- Pure-Rust FIPS 180-4 SHA-256 (zero external crates) ---

const SHA256_K: [u32; 64] = [
    0x428a_2f98,
    0x7137_4491,
    0xb5c0_fbcf,
    0xe9b5_dba5,
    0x3956_c25b,
    0x59f1_11f1,
    0x923f_82a4,
    0xab1c_5ed5,
    0xd807_aa98,
    0x1283_5b01,
    0x2431_85be,
    0x550c_7dc3,
    0x72be_5d74,
    0x80de_b1fe,
    0x9bdc_06a7,
    0xc19b_f174,
    0xe49b_69c1,
    0xefbe_4786,
    0x0fc1_9dc6,
    0x240c_a1cc,
    0x2de9_2c6f,
    0x4a74_84aa,
    0x5cb0_a9dc,
    0x76f9_88da,
    0x983e_5152,
    0xa831_c66d,
    0xb003_27c8,
    0xbf59_7fc7,
    0xc6e0_0bf3,
    0xd5a7_9147,
    0x06ca_6351,
    0x1429_2967,
    0x27b7_0a85,
    0x2e1b_2138,
    0x4d2c_6dfc,
    0x5338_0d13,
    0x650a_7354,
    0x766a_0abb,
    0x81c2_c92e,
    0x9272_2c85,
    0xa2bf_e8a1,
    0xa81a_664b,
    0xc24b_8b70,
    0xc76c_51a3,
    0xd192_e819,
    0xd699_0624,
    0xf40e_3585,
    0x106a_a070,
    0x19a4_c116,
    0x1e37_6c08,
    0x2748_774c,
    0x34b0_bcb5,
    0x391c_0cb3,
    0x4ed8_aa4a,
    0x5b9c_ca4f,
    0x682e_6ff3,
    0x748f_82ee,
    0x78a5_636f,
    0x84c8_7814,
    0x8cc7_0208,
    0x90be_fffa,
    0xa450_6ceb,
    0xbef9_a3f7,
    0xc671_78f2,
];

const SHA256_H0: [u32; 8] =
    [0x6a09_e667, 0xbb67_ae85, 0x3c6e_f372, 0xa54f_f53a, 0x510e_527f, 0x9b05_688c, 0x1f83_d9ab, 0x5be0_cd19];

#[inline]
fn sha256_compress(state: &mut [u32; 8], block: &[u8; 64]) {
    let mut w = [0u32; 64];
    for i in 0..16 {
        let j = i * 4;
        w[i] = u32::from_be_bytes([block[j], block[j + 1], block[j + 2], block[j + 3]]);
    }
    for i in 16..64 {
        let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
        let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
    }

    let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
    for i in 0..64 {
        let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
        let ch = (e & f) ^ ((!e) & g);
        let temp1 = h.wrapping_add(s1).wrapping_add(ch).wrapping_add(SHA256_K[i]).wrapping_add(w[i]);
        let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
        let maj = (a & b) ^ (a & c) ^ (b & c);
        let temp2 = s0.wrapping_add(maj);

        h = g;
        g = f;
        f = e;
        e = d.wrapping_add(temp1);
        d = c;
        c = b;
        b = a;
        a = temp1.wrapping_add(temp2);
    }

    state[0] = state[0].wrapping_add(a);
    state[1] = state[1].wrapping_add(b);
    state[2] = state[2].wrapping_add(c);
    state[3] = state[3].wrapping_add(d);
    state[4] = state[4].wrapping_add(e);
    state[5] = state[5].wrapping_add(f);
    state[6] = state[6].wrapping_add(g);
    state[7] = state[7].wrapping_add(h);
}

pub(crate) fn sha256(data: &[u8]) -> [u8; 32] {
    let mut state = SHA256_H0;
    let mut chunks = data.chunks_exact(64);
    for chunk in &mut chunks {
        let block: &[u8; 64] = chunk.try_into().unwrap();
        sha256_compress(&mut state, block);
    }

    let rem = chunks.remainder();
    let mut tail = [0u8; 128];
    tail[..rem.len()].copy_from_slice(rem);
    tail[rem.len()] = 0x80;

    let bit_len = (data.len() as u64).wrapping_mul(8);
    let total_tail_len = if rem.len() < 56 { 64 } else { 128 };
    tail[total_tail_len - 8..total_tail_len].copy_from_slice(&bit_len.to_be_bytes());

    let b0: &[u8; 64] = tail[..64].try_into().unwrap();
    sha256_compress(&mut state, b0);
    if total_tail_len == 128 {
        let b1: &[u8; 64] = tail[64..128].try_into().unwrap();
        sha256_compress(&mut state, b1);
    }

    let mut out = [0u8; 32];
    for (i, &word) in state.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::path::PathBuf;
    use std::process::Command;

    use super::*;
    use crate::arm64::Arm64Backend;
    use crate::bytecode::*;
    use crate::compiler::{CompileTimings, CompiledFn, CompiledProgram};
    use crate::vm;

    fn hex_digest(d: [u8; 32]) -> String {
        let mut s = String::with_capacity(64);
        for b in d {
            s.push_str(&format!("{:02x}", b));
        }
        s
    }

    fn make_program_with_rodata(fns: Vec<(&str, u32, u32, Vec<u64>)>, rodata: Vec<u8>) -> CompiledProgram {
        let mut code = Vec::new();
        let mut functions = Vec::new();
        let mut fn_by_name = HashMap::new();
        for (id, (name, params, max_regs, insns)) in fns.into_iter().enumerate() {
            let pc = code.len() as u32;
            let code_len = insns.len() as u32;
            code.extend(insns);
            fn_by_name.insert(name.to_string(), functions.len());
            functions.push(CompiledFn {
                name: name.to_string(),
                fn_id: id as u32,
                pc,
                code_len,
                param_count: params,
                max_regs,
            });
        }
        CompiledProgram {
            rodata,
            timings: CompileTimings {
                upload_ms: 0.0,
                lex_gpu_ms: 0.0,
                lex_wall_ms: 0.0,
                index_gpu_ms: 0.0,
                index_wall_ms: 0.0,
                codegen_gpu_ms: 0.0,
                codegen_wall_ms: 0.0,
                pack_gpu_ms: 0.0,
                pack_wall_ms: 0.0,
                total_gpu_ms: 0.0,
                total_wall_ms: 0.0,
                src_bytes: 0,
                num_tokens: 0,
                num_fns: functions.len(),
                total_insns: code.len(),
            },
            code,
            functions,
            fn_by_name,
        }
    }

    fn test_out_path(name: &str) -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("target").join("agent_arm64_m3").join(name)
    }

    #[test]
    fn test_sha256_nist_vectors() {
        assert_eq!(hex_digest(sha256(b"")), "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
        assert_eq!(hex_digest(sha256(b"abc")), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
        assert_eq!(
            hex_digest(sha256(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq")),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
        // 56-byte message boundary (triggers 2-block tail padding)
        let msg56 = b"0123456789abcdef0123456789abcdef0123456789abcdef01234567";
        assert_eq!(msg56.len(), 56);
        assert_eq!(hex_digest(sha256(msg56)), "67e4026bfbe6f1cd3f40518f324bcdf4426ae00faf5a0cddeae67a0e60ecf665");
    }

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    #[test]
    fn test_emit_and_execute_standalone_macho_hello_heap_bytes_and_fib() {
        // Complete end-to-end MIR program exercising ALL 4 new Milestone 3 opcodes + recursion:
        //   1. OP_RODATA_ADDR + BUILTIN_WRITE_STR -> "Hello from ErisRustCompiler!\n"
        //   2. BUILTIN_PRINT_I64 -> 42
        //   3. BUILTIN_ALLOC + OP_STORE64/OP_LOAD64 + OP_STORE8/OP_LOAD8 + BUILTIN_REALLOC + BUILTIN_DEALLOC
        //   4. Recursive fib(20) = 6765 -> BUILTIN_PRINT_I64
        //   5. Edge-case integer formatting: 0, -123456789, i64::MIN, i64::MAX
        //   6. BUILTIN_WRITE_I64 + BUILTIN_WRITE_NL
        //   7. Exit code 0
        let msg = b"Hello from ErisRustCompiler!\n";
        let sep = b"sum=";
        let mut rodata = Vec::new();
        let msg_off = rodata.len() as i32;
        rodata.extend_from_slice(msg);
        let sep_off = rodata.len() as i32;
        rodata.extend_from_slice(sep);

        // fn fib(n) at pc 0:
        let fib_pc = 0i32;
        let fib_insns = vec![
            encode_insn(OP_LOAD_IMM, 1, 0, 0, 2),
            encode_insn(OP_LT, 2, 0, 1, 0),
            encode_insn(OP_JZ, 2, 0, 0, 2),
            encode_insn(OP_RET, 0, 0, 0, 0),
            encode_insn(OP_ADD_IMM, 3, 0, 0, -1),
            encode_insn(OP_CALL, 4, 3, 1, fib_pc),
            encode_insn(OP_ADD_IMM, 5, 0, 0, -2),
            encode_insn(OP_CALL, 6, 5, 1, fib_pc),
            encode_insn(OP_ADD, 7, 4, 6, 0),
            encode_insn(OP_RET, 7, 0, 0, 0),
        ];

        let main_insns = vec![
            // 1. Print "Hello from ErisRustCompiler!\n" from rodata
            encode_insn(OP_RODATA_ADDR, 0, 0, 0, msg_off),
            encode_insn(OP_LOAD_IMM, 1, 0, 0, msg.len() as i32),
            encode_insn(OP_EXTERN_CALL, 2, 0, 2, BUILTIN_WRITE_STR),
            // 2. Print 42
            encode_insn(OP_LOAD_IMM, 3, 0, 0, 42),
            encode_insn(OP_EXTERN_CALL, 2, 3, 1, BUILTIN_PRINT_I64),
            // 3. Allocate 64 bytes on heap, test OP_STORE64/OP_LOAD64 + OP_STORE8/OP_LOAD8
            encode_insn(OP_LOAD_IMM, 4, 0, 0, 64),
            encode_insn(OP_EXTERN_CALL, 5, 4, 1, BUILTIN_ALLOC), // r5 = heap ptr
            encode_insn(OP_LOAD_IMM, 6, 0, 0, 1000),
            encode_insn(OP_STORE64, 5, 6, 0, 0), // *(i64*)(r5 + 0) = 1000
            encode_insn(OP_LOAD_IMM, 7, 0, 0, 0xAB),
            encode_insn(OP_STORE8, 5, 7, 0, 8), // *(u8*)(r5 + 8) = 0xAB (171)
            encode_insn(OP_LOAD_IMM, 8, 0, 0, 0xFF),
            encode_insn(OP_STORE8, 5, 8, 0, 9), // *(u8*)(r5 + 9) = 0xFF (255, zero-extended!)
            // Realloc 64 -> 128 bytes and verify preserved bytes + zeroed tail
            encode_insn(OP_MOV, 10, 5, 0, 0),
            encode_insn(OP_LOAD_IMM, 11, 0, 0, 64),
            encode_insn(OP_LOAD_IMM, 12, 0, 0, 128),
            encode_insn(OP_EXTERN_CALL, 5, 10, 3, BUILTIN_REALLOC), // r5 = new ptr
            encode_insn(OP_LOAD64, 13, 5, 0, 0),                    // 1000
            encode_insn(OP_LOAD8, 14, 5, 0, 8),                     // 171
            encode_insn(OP_LOAD8, 15, 5, 0, 9),                     // 255
            encode_insn(OP_LOAD8, 16, 5, 0, 100),                   // 0 (zero-initialized!)
            encode_insn(OP_ADD, 13, 13, 14, 0),
            encode_insn(OP_ADD, 13, 13, 15, 0),
            encode_insn(OP_ADD, 13, 13, 16, 0), // 1000 + 171 + 255 + 0 = 1426
            // Also read first byte of rodata ('H' = 72) via OP_LOAD8 and add -> 1498
            encode_insn(OP_LOAD8, 17, 0, 0, 0),
            encode_insn(OP_ADD, 13, 13, 17, 0),
            // Dealloc heap ptr
            encode_insn(OP_EXTERN_CALL, 2, 5, 1, BUILTIN_DEALLOC),
            // Print "sum=1498\n" via WRITE_STR + WRITE_I64 + WRITE_NL
            encode_insn(OP_RODATA_ADDR, 18, 0, 0, sep_off),
            encode_insn(OP_LOAD_IMM, 19, 0, 0, sep.len() as i32),
            encode_insn(OP_EXTERN_CALL, 2, 18, 2, BUILTIN_WRITE_STR),
            encode_insn(OP_EXTERN_CALL, 2, 13, 1, BUILTIN_WRITE_I64),
            encode_insn(OP_EXTERN_CALL, 2, 0, 0, BUILTIN_WRITE_NL),
            // 4. Recursive fib(20) = 6765
            encode_insn(OP_LOAD_IMM, 20, 0, 0, 20),
            encode_insn(OP_CALL, 21, 20, 1, fib_pc),
            encode_insn(OP_EXTERN_CALL, 2, 21, 1, BUILTIN_PRINT_I64),
            // 5. Formatting edge cases: 0, -123456789, i64::MIN, i64::MAX
            encode_insn(OP_LOAD_IMM, 22, 0, 0, 0),
            encode_insn(OP_EXTERN_CALL, 2, 22, 1, BUILTIN_PRINT_I64),
            encode_insn(OP_LOAD_IMM, 22, 0, 0, -123456789),
            encode_insn(OP_EXTERN_CALL, 2, 22, 1, BUILTIN_PRINT_I64),
            encode_insn(OP_LOAD_IMM, 22, 0, 0, 0),
            encode_insn(OP_LOAD_HI32, 22, 0, 0, i32::MIN), // 0x8000_0000_0000_0000 = i64::MIN
            encode_insn(OP_EXTERN_CALL, 2, 22, 1, BUILTIN_PRINT_I64),
            encode_insn(OP_LOAD_IMM, 22, 0, 0, -1),
            encode_insn(OP_LOAD_HI32, 22, 0, 0, i32::MAX), // 0x7FFF_FFFF_FFFF_FFFF = i64::MAX
            encode_insn(OP_EXTERN_CALL, 2, 22, 1, BUILTIN_PRINT_I64),
            // Return 0 (exit status 0)
            encode_insn(OP_LOAD_IMM, 23, 0, 0, 0),
            encode_insn(OP_RET, 23, 0, 0, 0),
        ];

        let prog = make_program_with_rodata(vec![("fib", 1, 8, fib_insns), ("main", 0, 26, main_insns)], rodata);

        // 1. Reference VM execution
        let (vm_ret, vm_stdout) = vm::execute_with_io(&prog, "main", &[]).expect("VM execution must succeed");
        let expected_stdout =
            format!("Hello from ErisRustCompiler!\n42\nsum=1498\n6765\n0\n-123456789\n{}\n{}\n", i64::MIN, i64::MAX);
        assert_eq!(vm_ret, 0);
        assert_eq!(vm_stdout, expected_stdout);

        // 2. Compile to ARM64 machine code (exact same Arm64Binary feeds BOTH MAP_JIT and Mach-O!)
        let arm_bin = Arm64Backend::compile_cpu_reference(&prog).expect("ARM64 compile must succeed");

        // 3. MAP_JIT in-process execution with stdout capture
        let jit = arm_bin.clone().into_jit().expect("MAP_JIT load must succeed");
        let (jit_ret, jit_stdout) = jit.call_with_io("main", &[]).expect("MAP_JIT call_with_io must succeed");
        assert_eq!(jit_ret, 0);
        assert_eq!(jit_stdout, expected_stdout);

        // 4. Emit standalone zero-linker Mach-O executable and ACTUALLY RUN IT!
        let out_path = test_out_path("test_hello");
        let stats = emit_macho_executable(&arm_bin, "main", &out_path).expect("Mach-O emission must succeed");
        assert!(stats.total_bytes >= PAGE_SIZE);
        assert_eq!(stats.rodata_bytes, prog.rodata.len());

        let output = Command::new(&out_path).output().expect("Failed to execute emitted Mach-O binary");
        assert_eq!(
            output.status.code(),
            Some(0),
            "Standalone Mach-O exited with {:?}, stderr: {}",
            output.status,
            String::from_utf8_lossy(&output.stderr)
        );
        assert_eq!(String::from_utf8_lossy(&output.stdout), expected_stdout);
        assert!(output.stderr.is_empty());

        // 5. Verify Apple's `codesign --verify` accepts our pure-Rust ad-hoc signature!
        let cs = Command::new("/usr/bin/codesign")
            .args(["--verify", "--strict"])
            .arg(&out_path)
            .output()
            .expect("Failed to run codesign --verify");
        assert!(cs.status.success(), "codesign --verify failed: {}", String::from_utf8_lossy(&cs.stderr));
    }

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    #[test]
    fn test_standalone_macho_exit_codes_and_builtin_exit() {
        // Test 1: return 42 from main -> process exits with code 42.
        let prog_ret = make_program_with_rodata(
            vec![("main", 0, 2, vec![encode_insn(OP_LOAD_IMM, 0, 0, 0, 42), encode_insn(OP_RET, 0, 0, 0, 0)])],
            Vec::new(),
        );
        let bin_ret = Arm64Backend::compile_cpu_reference(&prog_ret).unwrap();
        let path_ret = test_out_path("test_exit_ret42");
        emit_macho_executable(&bin_ret, "main", &path_ret).unwrap();
        let out_ret = Command::new(&path_ret).output().unwrap();
        assert_eq!(out_ret.status.code(), Some(42));

        // Test 2: explicit BUILTIN_EXIT(7) mid-function after printing "early\n"
        // (unreachable print after exit must NOT execute!)
        let mut rodata = Vec::new();
        let early_off = rodata.len() as i32;
        rodata.extend_from_slice(b"early\n");
        let after_off = rodata.len() as i32;
        rodata.extend_from_slice(b"NEVER\n");

        let prog_exit = make_program_with_rodata(
            vec![(
                "main",
                0,
                6,
                vec![
                    encode_insn(OP_RODATA_ADDR, 0, 0, 0, early_off),
                    encode_insn(OP_LOAD_IMM, 1, 0, 0, 6),
                    encode_insn(OP_EXTERN_CALL, 2, 0, 2, BUILTIN_WRITE_STR),
                    encode_insn(OP_LOAD_IMM, 3, 0, 0, 7),
                    encode_insn(OP_EXTERN_CALL, 2, 3, 1, BUILTIN_EXIT),
                    encode_insn(OP_RODATA_ADDR, 0, 0, 0, after_off),
                    encode_insn(OP_LOAD_IMM, 1, 0, 0, 6),
                    encode_insn(OP_EXTERN_CALL, 2, 0, 2, BUILTIN_WRITE_STR),
                    encode_insn(OP_RET_VOID, 0, 0, 0, 0),
                ],
            )],
            rodata,
        );

        let (vm_code, vm_io) = vm::execute_with_io(&prog_exit, "main", &[]).unwrap();
        assert_eq!(vm_code, 7);
        assert_eq!(vm_io, "early\n");

        let bin_exit = Arm64Backend::compile_cpu_reference(&prog_exit).unwrap();
        // Verify MAP_JIT captures BUILTIN_EXIT(7) cleanly without killing test process!
        let jit = bin_exit.clone().into_jit().unwrap();
        let (jit_code, jit_io) = jit.call_with_io("main", &[]).unwrap();
        assert_eq!(jit_code, 7);
        assert_eq!(jit_io, "early\n");

        // Verify standalone Mach-O exits with code 7 and exact stdout "early\n"!
        let path_exit = test_out_path("test_exit_builtin7");
        emit_macho_executable(&bin_exit, "main", &path_exit).unwrap();
        let out_exit = Command::new(&path_exit).output().unwrap();
        assert_eq!(out_exit.status.code(), Some(7));
        assert_eq!(String::from_utf8_lossy(&out_exit.stdout), "early\n");
    }

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    #[test]
    fn test_standalone_macho_large_rodata_multi_page_signing() {
        // Test > 32 KB rodata (forces multi-page __TEXT and multi-slot SHA-256 CodeDirectory!)
        // + slow-path OP_LOAD8/OP_STORE8 with offsets >= 4096 and negative offsets.
        let mut rodata = vec![b'.'; 40_000];
        let marker = b"TAIL_MARKER_40KB!\n";
        let tail_off = 39_500usize;
        rodata[tail_off..tail_off + marker.len()].copy_from_slice(marker);

        let main_insns = vec![
            // Read tail marker from rodata via OP_RODATA_ADDR(0) + slow-path OP_LOAD8(39500)
            encode_insn(OP_RODATA_ADDR, 0, 0, 0, 0),
            encode_insn(OP_LOAD8, 1, 0, 0, tail_off as i32), // 'T' = 84
            encode_insn(OP_EXTERN_CALL, 2, 1, 1, BUILTIN_PRINT_I64),
            // Write marker directly from OP_RODATA_ADDR(tail_off)
            encode_insn(OP_RODATA_ADDR, 3, 0, 0, tail_off as i32),
            encode_insn(OP_LOAD_IMM, 4, 0, 0, marker.len() as i32),
            encode_insn(OP_EXTERN_CALL, 2, 3, 2, BUILTIN_WRITE_STR),
            // Allocate 20 KB heap, test slow-path OP_STORE8/OP_LOAD8 at +5000 and negative -100
            encode_insn(OP_LOAD_IMM, 5, 0, 0, 20_000),
            encode_insn(OP_EXTERN_CALL, 6, 5, 1, BUILTIN_ALLOC),
            encode_insn(OP_LOAD_IMM, 7, 0, 0, 200),
            encode_insn(OP_STORE8, 6, 7, 0, 5000), // slow path (>= 4096)
            encode_insn(OP_ADD_IMM, 8, 6, 0, 5100),
            encode_insn(OP_LOAD8, 9, 8, 0, -100), // slow path (negative offset -> byte 5000 = 200)
            encode_insn(OP_STORE8, 8, 9, 0, -50), // store 200 at byte 5050
            encode_insn(OP_LOAD8, 10, 6, 0, 5050), // load 200 from byte 5050
            encode_insn(OP_EXTERN_CALL, 2, 10, 1, BUILTIN_PRINT_I64),
            encode_insn(OP_LOAD_IMM, 11, 0, 0, 0),
            encode_insn(OP_RET, 11, 0, 0, 0),
        ];

        let prog = make_program_with_rodata(vec![("main", 0, 14, main_insns)], rodata);
        let expected_io = "84\nTAIL_MARKER_40KB!\n200\n";
        let (vm_ret, vm_io) = vm::execute_with_io(&prog, "main", &[]).unwrap();
        assert_eq!(vm_ret, 0);
        assert_eq!(vm_io, expected_io);

        let bin = Arm64Backend::compile_cpu_reference(&prog).unwrap();
        let jit = bin.clone().into_jit().unwrap();
        let (jit_ret, jit_io) = jit.call_with_io("main", &[]).unwrap();
        assert_eq!(jit_ret, 0);
        assert_eq!(jit_io, expected_io);

        let out_path = test_out_path("test_large_rodata");
        let stats = emit_macho_executable(&bin, "main", &out_path).unwrap();
        assert!(stats.total_bytes >= 3 * PAGE_SIZE);

        let output = Command::new(&out_path).output().unwrap();
        assert_eq!(output.status.code(), Some(0));
        assert_eq!(String::from_utf8_lossy(&output.stdout), expected_io);
    }

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    #[test]
    fn test_standalone_macho_alignment_remainders_and_realloc_edge_cases() {
        let rodata = b"ALIGN_OK!\n".to_vec();
        for nops in 0..4usize {
            let mut insns = vec![encode_insn(OP_NOP, 0, 0, 0, 0); nops];
            insns.extend_from_slice(&[
                // Empty write (len=0) must be a no-op returning 0
                encode_insn(OP_RODATA_ADDR, 0, 0, 0, 0),
                encode_insn(OP_LOAD_IMM, 1, 0, 0, 0),
                encode_insn(OP_EXTERN_CALL, 2, 0, 2, BUILTIN_WRITE_STR),
                // Actual rodata write
                encode_insn(OP_LOAD_IMM, 1, 0, 0, rodata.len() as i32),
                encode_insn(OP_EXTERN_CALL, 3, 0, 2, BUILTIN_WRITE_STR),
                // Realloc from null ptr (0, 0, 48) -> fresh zeroed buffer
                encode_insn(OP_LOAD_IMM, 4, 0, 0, 0),
                encode_insn(OP_LOAD_IMM, 5, 0, 0, 0),
                encode_insn(OP_LOAD_IMM, 6, 0, 0, 48),
                encode_insn(OP_EXTERN_CALL, 7, 4, 3, BUILTIN_REALLOC),
                encode_insn(OP_LOAD_IMM, 8, 0, 0, 77),
                encode_insn(OP_STORE8, 7, 8, 0, 5),
                // Shrink realloc (ptr, 48, 16) -> preserves byte 5 = 77
                encode_insn(OP_MOV, 9, 7, 0, 0),
                encode_insn(OP_LOAD_IMM, 10, 0, 0, 48),
                encode_insn(OP_LOAD_IMM, 11, 0, 0, 16),
                encode_insn(OP_EXTERN_CALL, 7, 9, 3, BUILTIN_REALLOC),
                encode_insn(OP_LOAD8, 12, 7, 0, 5),
                // Add bytes_written(10) + empty_write(0) + byte5(77) = 87
                encode_insn(OP_ADD, 12, 12, 3, 0),
                encode_insn(OP_ADD, 12, 12, 2, 0),
                encode_insn(OP_EXTERN_CALL, 2, 12, 1, BUILTIN_PRINT_I64),
                encode_insn(OP_LOAD_IMM, 13, 0, 0, 0),
                encode_insn(OP_RET, 13, 0, 0, 0),
            ]);

            let prog = make_program_with_rodata(vec![("main", 0, 16, insns)], rodata.clone());
            let bin = Arm64Backend::compile_cpu_reference(&prog).unwrap();
            let expected_io = "ALIGN_OK!\n87\n";

            let (jit_ret, jit_io) = bin.clone().into_jit().unwrap().call_with_io("main", &[]).unwrap();
            assert_eq!(jit_ret, 0);
            assert_eq!(jit_io, expected_io, "JIT failed for nops={}", nops);

            let out_path = test_out_path(&format!("test_align_{}", nops));
            emit_macho_executable(&bin, "main", &out_path).unwrap();
            let output = Command::new(&out_path).output().unwrap();
            assert_eq!(output.status.code(), Some(0), "Mach-O failed for nops={}", nops);
            assert_eq!(
                String::from_utf8_lossy(&output.stdout),
                expected_io,
                "Mach-O stdout mismatch for nops={}",
                nops
            );
        }
    }

    #[test]
    fn test_build_macho_bytes_errors() {
        let prog = make_program_with_rodata(vec![("foo", 0, 1, vec![encode_insn(OP_RET_VOID, 0, 0, 0, 0)])], vec![]);
        let bin = Arm64Backend::compile_cpu_reference(&prog).unwrap();
        assert!(build_macho_bytes(&bin, "missing_entry").is_err());
        let bytes = build_macho_bytes(&bin, "foo").unwrap();
        assert_eq!(u32::from_le_bytes(bytes[0..4].try_into().unwrap()), MH_MAGIC_64);
        assert_eq!(u32::from_le_bytes(bytes[4..8].try_into().unwrap()), CPU_TYPE_ARM64);
    }
}
