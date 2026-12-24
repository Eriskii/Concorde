//! In-memory ELF64 static archive (`.a`) and relocatable object (`.o`) linker for `EM_AARCH64` & `EM_X86_64`, and what
//! an image has to know of a shared library (`read_shared_lib`).
//!
//! Zero-cost when `ModuleBuf::link_files` is empty: never invoked on normal builds. When static archives or
//! objects are supplied (`-l static=...`), parses GNU/SysV/BSD `!<arch>\n` archives and ELF64 `ET_REL` `.o` files,
//! transitively pulls only members satisfying unresolved symbols, merges `.text*`/`.rodata*`/`.data*`/`.bss*`,
//! synthesizes tiny GOT-indirect PLT thunks if a linked `.o` calls a remaining dynamic import, and applies static
//! AArch64 and x86_64 relocations once final virtual addresses are assigned by `elf.rs`. The functions that the members
//! list for the loader (`.init_array`, `.fini_array`: constructors and destructors) are collected in its order.

use std::path::{Path, PathBuf};

use concorde_cpu::{FxMap, FxSet};

use crate::elf::ElfArch;

const ET_REL: u16 = 1;
const ET_DYN: u16 = 3;
const SHT_SYMTAB: u32 = 2;
const SHT_RELA: u32 = 4;
const SHT_DYNAMIC: u32 = 6;
const SHT_NOBITS: u32 = 8;
const SHT_DYNSYM: u32 = 11;
const SHT_INIT_ARRAY: u32 = 14;
const SHT_FINI_ARRAY: u32 = 15;

const DT_SONAME: u64 = 14;

const SHF_WRITE: u64 = 1;
const SHF_ALLOC: u64 = 2;
const SHF_EXECINSTR: u64 = 4;
const SHF_TLS: u64 = 0x400;

const SHN_UNDEF: u16 = 0;
const SHN_ABS: u16 = 0xFFF1;
const SHN_COMMON: u16 = 0xFFF2;

const STB_GLOBAL: u8 = 1;
const STB_WEAK: u8 = 2;
const STB_GNU_UNIQUE: u8 = 10;

// AArch64 relocation types.
const R_AARCH64_NONE: u32 = 0;
const R_AARCH64_ABS64: u32 = 257;
const R_AARCH64_PREL64: u32 = 260;
const R_AARCH64_PREL32: u32 = 261;
const R_AARCH64_ADR_PREL_PG_HI21: u32 = 275;
const R_AARCH64_ADD_ABS_LO12_NC: u32 = 277;
const R_AARCH64_LDST8_ABS_LO12_NC: u32 = 278;
const R_AARCH64_JUMP26: u32 = 282;
const R_AARCH64_CALL26: u32 = 283;
const R_AARCH64_LDST16_ABS_LO12_NC: u32 = 284;
const R_AARCH64_LDST32_ABS_LO12_NC: u32 = 285;
const R_AARCH64_LDST64_ABS_LO12_NC: u32 = 286;
const R_AARCH64_LDST128_ABS_LO12_NC: u32 = 299;
const R_AARCH64_ADR_GOT_PAGE: u32 = 311;
const R_AARCH64_LD64_GOT_LO12_NC: u32 = 312;

// x86_64 relocation types.
const R_X86_64_NONE: u32 = 0;
const R_X86_64_64: u32 = 1;
const R_X86_64_PC32: u32 = 2;
const R_X86_64_PLT32: u32 = 4;
const R_X86_64_GOTPCREL: u32 = 9;
const R_X86_64_32: u32 = 10;
const R_X86_64_32S: u32 = 11;
const R_X86_64_PC64: u32 = 24;
const R_X86_64_GOTPCRELX: u32 = 41;
const R_X86_64_REX_GOTPCRELX: u32 = 42;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutSec {
    Text,
    Rodata,
    Data,
    Bss,
}

#[derive(Clone, Copy, Debug)]
struct ObjSec {
    sh_type: u32,
    sh_flags: u64,
    sh_offset: usize,
    sh_size: usize,
    sh_link: u32,
    sh_info: u32,
    sh_addralign: u64,
}

#[derive(Clone, Debug)]
struct ObjSym {
    name: String,
    bind: u8,
    shndx: u16,
    value: u64,
    size: u64,
}

#[derive(Clone, Copy, Debug)]
struct ObjRela {
    offset: u64,
    sym: u32,
    rtype: u32,
    addend: i64,
}

struct ParsedObj {
    label: String,
    bytes: Vec<u8>,
    secs: Vec<ObjSec>,
    /// The constructors' and destructors' sections: `(section, whether they are destructors, their priority)`.
    lists: Vec<(usize, bool, u32)>,
    syms: Vec<ObjSym>,
    relas: Vec<(usize, Vec<ObjRela>)>, // (target_shndx, relas)
}

#[derive(Clone, Debug)]
enum RelocSymTarget {
    LocalSec { sec: OutSec, off: u64 },
    Abs(u64),
    Named(String),
}

#[derive(Clone, Debug)]
struct PendingReloc {
    sec: OutSec,
    off: u64,
    rtype: u32,
    addend: i64,
    target: RelocSymTarget,
}

/// A function that the loader calls: a constructor or destructor of a pulled member.
struct LoaderFn {
    /// Its place among the others: the priority (`u32::MAX` without one), the member, the section and the offset there.
    order: (u32, usize, usize, u64),
    target: RelocSymTarget,
    addend: i64,
}

/// Output of in-memory static linking of `.a`/`.o` inputs before final virtual addresses are assigned.
#[derive(Default)]
pub struct LinkedArchives {
    pub arch: Option<ElfArch>,
    pub text: Vec<u8>,
    pub rodata: Vec<u8>,
    pub data: Vec<u8>,
    pub bss_size: u64,
    /// Symbols defined by pulled `.o` members: `name -> (OutSec, offset_in_sec)`.
    pub defined: FxMap<String, (OutSec, u64)>,
    /// Symbols referenced through GOT by pulled `.o` members or synthesized PLT thunks (need a GOT slot).
    pub got_syms: Vec<String>,
    /// Symbols still unresolved after linking (need to be dynamic imports in `.dynsym` + `.got`).
    pub dyn_imports: Vec<String>,
    /// Those of the undefined symbols that some object cannot do without (the others are weak: they may be missing).
    pub required: FxSet<String>,
    /// PLT thunks appended to the end of `text`: `(symbol_name, offset_in_text)`.
    plt_thunks: FxMap<String, u64>,
    pending: Vec<PendingReloc>,
    /// Count of `R_*_RELATIVE` entries needed for `ABS64`/`R_X86_64_64` relocs inside `data`.
    pub n_data_relatives: usize,
    /// The constructors, in the order in which they run, and the destructors, which run in reverse.
    init: Vec<LoaderFn>,
    fini: Vec<LoaderFn>,
}

/// Final virtual addresses passed into [`LinkedArchives::apply_relocs`].
pub struct LinkLayout<'a> {
    pub text_vaddr: u64,
    pub rodata_vaddr: u64,
    pub data_vaddr: u64,
    pub bss_vaddr: u64,
    pub got_vaddr: u64,
    pub is_dyn: bool,
    /// Concorde-defined symbols (`m.exports`, `m.data_exports`, `main`) -> final virtual address.
    pub concorde_syms: &'a FxMap<String, u64>,
    /// Symbol name -> GOT slot index (for every symbol in `got_syms` and `dyn_imports`).
    pub got_slot_of: &'a FxMap<String, usize>,
}

fn align_up(v: u64, a: u64) -> u64 {
    let a = a.max(1).next_power_of_two();
    v.saturating_add(a - 1) & !(a - 1)
}

fn u16_le(b: &[u8], o: usize) -> u16 {
    u16::from_le_bytes([b[o], b[o + 1]])
}
fn u32_le(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])
}
fn u64_le(b: &[u8], o: usize) -> u64 {
    u64::from_le_bytes(b[o..o + 8].try_into().unwrap())
}
fn i64_le(b: &[u8], o: usize) -> i64 {
    i64::from_le_bytes(b[o..o + 8].try_into().unwrap())
}

fn cstr(tab: &[u8], off: usize) -> String {
    if off >= tab.len() {
        return String::new();
    }
    let end = tab[off..].iter().position(|&c| c == 0).unwrap_or(tab.len() - off);
    String::from_utf8_lossy(&tab[off..off + end]).into_owned()
}

/// Checks that `bytes` is an ELF file of the type `e_type` for `arch` and reads its section table.
fn read_sections(bytes: &[u8], label: &str, arch: ElfArch, e_type: u16) -> Result<Vec<ObjSec>, String> {
    if bytes.len() < 64 || &bytes[0..4] != b"\x7fELF" {
        return Err(format!("elf_link: `{label}` is not an ELF file"));
    }
    if bytes[4] != 2 || bytes[5] != 1 {
        return Err(format!("elf_link: `{label}` is not ELF64 little-endian"));
    }
    let got_type = u16_le(bytes, 16);
    if got_type != e_type {
        return Err(format!("elf_link: `{label}` has e_type={got_type}, expected {e_type}"));
    }
    let (e_machine, want_machine) = (u16_le(bytes, 18), arch.machine());
    if e_machine != want_machine {
        return Err(format!("elf_link: `{label}` machine {e_machine} != target {want_machine}"));
    }
    let e_shoff = u64_le(bytes, 40) as usize;
    let e_shentsize = u16_le(bytes, 58) as usize;
    let e_shnum = u16_le(bytes, 60) as usize;
    let sh_table_end = e_shnum
        .checked_mul(e_shentsize)
        .and_then(|sz| e_shoff.checked_add(sz));
    if e_shentsize < 64 || sh_table_end.is_none_or(|end| end > bytes.len()) {
        return Err(format!("elf_link: `{label}` section header table out of bounds"));
    }

    let mut secs = Vec::with_capacity(e_shnum);
    for i in 0..e_shnum {
        let s = e_shoff + i * e_shentsize;
        let sh_type = u32_le(bytes, s + 4);
        let sh_flags = u64_le(bytes, s + 8);
        let sh_offset = u64_le(bytes, s + 24) as usize;
        let sh_size = u64_le(bytes, s + 32) as usize;
        let sh_link = u32_le(bytes, s + 40);
        let sh_info = u32_le(bytes, s + 44);
        let sh_addralign = u64_le(bytes, s + 48).max(1);
        if sh_type != SHT_NOBITS && sh_offset.checked_add(sh_size).is_none_or(|end| end > bytes.len()) {
            return Err(format!("elf_link: `{label}` section {i} out of bounds"));
        }
        secs.push(ObjSec { sh_type, sh_flags, sh_offset, sh_size, sh_link, sh_info, sh_addralign });
    }
    Ok(secs)
}

/// The string table that the section `s` refers to.
fn linked_strings<'a>(bytes: &'a [u8], secs: &[ObjSec], s: &ObjSec, label: &str) -> Result<&'a [u8], String> {
    let t = secs.get(s.sh_link as usize).ok_or_else(|| format!("elf_link: `{label}` bad strtab"))?;
    if t.sh_type == SHT_NOBITS || t.sh_offset.checked_add(t.sh_size).is_none_or(|end| end > bytes.len()) {
        return Err(format!("elf_link: `{label}` strtab out of bounds"));
    }
    Ok(&bytes[t.sh_offset..t.sh_offset + t.sh_size])
}

/// The symbols of the first section of type `sh_type` (`SHT_SYMTAB`, `SHT_DYNSYM`).
fn read_symbols(bytes: &[u8], secs: &[ObjSec], sh_type: u32, label: &str) -> Result<Vec<ObjSym>, String> {
    let mut syms = Vec::new();
    if let Some(sym_sec) = secs.iter().find(|s| s.sh_type == sh_type) {
        let strtab = linked_strings(bytes, secs, sym_sec, label)?;
        let n_syms = sym_sec.sh_size / 24;
        syms.reserve(n_syms);
        for i in 0..n_syms {
            let at = sym_sec.sh_offset + i * 24;
            let st_name = u32_le(bytes, at) as usize;
            let st_info = bytes[at + 4];
            let shndx = u16_le(bytes, at + 6);
            let value = u64_le(bytes, at + 8);
            let size = u64_le(bytes, at + 16);
            syms.push(ObjSym { name: cstr(strtab, st_name), bind: st_info >> 4, shndx, value, size });
        }
    }
    Ok(syms)
}

/// What an image has to know of a shared library it is linked with.
#[derive(Debug, PartialEq)]
pub struct SharedLib {
    /// The name the image asks the loader for (`DT_SONAME`, else the file's name).
    pub soname: String,
    /// The symbols it defines.
    pub defined: FxSet<String>,
}

/// Reads the file at `path` as a shared library; `None` if it is something else (an archive, an object).
pub fn read_shared_lib(path: &Path, arch: ElfArch) -> Result<Option<SharedLib>, String> {
    let label = path.display().to_string();
    let bytes = std::fs::read(path).map_err(|e| format!("elf_link: cannot read `{label}`: {e}"))?;
    if bytes.len() < 18 || !bytes.starts_with(b"\x7fELF") || u16_le(&bytes, 16) != ET_DYN {
        return Ok(None);
    }
    let secs = read_sections(&bytes, &label, arch, ET_DYN)?;
    if !secs.iter().any(|s| s.sh_type == SHT_DYNSYM) {
        return Err(format!("elf_link: `{label}` has no table of dynamic symbols"));
    }
    let mut soname = None;
    if let Some(d) = secs.iter().find(|s| s.sh_type == SHT_DYNAMIC) {
        let strings = linked_strings(&bytes, &secs, d, &label)?;
        let entries = bytes[d.sh_offset..d.sh_offset + d.sh_size].chunks_exact(16);
        soname = entries.filter(|e| u64_le(e, 0) == DT_SONAME).map(|e| cstr(strings, u64_le(e, 8) as usize)).next();
    }
    let soname = soname
        .filter(|n| !n.is_empty())
        .or_else(|| Some(path.file_name()?.to_str()?.to_string()))
        .ok_or_else(|| format!("elf_link: `{label}` has no name to load it by"))?;
    let syms = read_symbols(&bytes, &secs, SHT_DYNSYM, &label)?;
    let defined = syms
        .into_iter()
        .filter(|s| s.shndx != SHN_UNDEF && matches!(s.bind, STB_GLOBAL | STB_WEAK | STB_GNU_UNIQUE) && !s.name.is_empty())
        .map(|s| s.name)
        .collect();
    Ok(Some(SharedLib { soname, defined }))
}

/// The sections of an object that hold constructors or destructors (see `ParsedObj::lists`).
fn read_loader_lists(bytes: &[u8], secs: &[ObjSec], label: &str) -> Result<Vec<(usize, bool, u32)>, String> {
    let e_shoff = u64_le(bytes, 40) as usize;
    let e_shentsize = u16_le(bytes, 58) as usize;
    let names = secs.get(u16_le(bytes, 62) as usize).filter(|s| s.sh_type != SHT_NOBITS);
    let names = names.map_or(&[][..], |s| &bytes[s.sh_offset..s.sh_offset + s.sh_size]);
    let mut lists = Vec::new();
    for (i, s) in secs.iter().enumerate() {
        if (s.sh_flags & SHF_ALLOC) == 0 || s.sh_size == 0 {
            continue;
        }
        let name = cstr(names, u32_le(bytes, e_shoff + i * e_shentsize) as usize);
        // `.init_array.00101` has the priority 101.
        let mut parts = name.trim_start_matches('.').splitn(2, '.');
        let kind = parts.next().unwrap_or("");
        let priority = parts.next().and_then(|n| n.parse().ok()).unwrap_or(u32::MAX);
        match (kind, s.sh_type) {
            ("init_array", _) | (_, SHT_INIT_ARRAY) => lists.push((i, false, priority)),
            ("fini_array", _) | (_, SHT_FINI_ARRAY) => lists.push((i, true, priority)),
            ("ctors" | "dtors" | "preinit_array" | "init" | "fini", _) => {
                return Err(format!(
                    "elf_link: `{label}` has code to run at the start or the end in a section `{name}`, which Concorde \
                     does not support (only `.init_array` and `.fini_array`, which C compilers use today)"
                ));
            }
            _ => {}
        }
    }
    Ok(lists)
}

fn parse_elf_rel(bytes: Vec<u8>, label: String, arch: ElfArch) -> Result<ParsedObj, String> {
    let secs = read_sections(&bytes, &label, arch, ET_REL)?;
    let lists = read_loader_lists(&bytes, &secs, &label)?;
    let syms = read_symbols(&bytes, &secs, SHT_SYMTAB, &label)?;
    let mut relas = Vec::new();
    for s in &secs {
        if s.sh_type != SHT_RELA {
            continue;
        }
        let target_shndx = s.sh_info as usize;
        if secs.get(target_shndx).is_none_or(|t| (t.sh_flags & SHF_ALLOC) == 0) {
            continue;
        }
        let n = s.sh_size / 24;
        let mut list = Vec::with_capacity(n);
        for i in 0..n {
            let at = s.sh_offset + i * 24;
            let offset = u64_le(&bytes, at);
            let info = u64_le(&bytes, at + 8);
            let addend = i64_le(&bytes, at + 16);
            list.push(ObjRela { offset, sym: (info >> 32) as u32, rtype: (info & 0xFFFF_FFFF) as u32, addend });
        }
        if !list.is_empty() {
            relas.push((target_shndx, list));
        }
    }

    Ok(ParsedObj { label, bytes, secs, lists, syms, relas })
}

struct InputMember {
    obj: ParsedObj,
    /// True for standalone `.o` files (always pulled); false for `.a` archive members (pulled on demand).
    always_pull: bool,
    pulled: bool,
}

fn parse_archive_into(
    bytes: &[u8],
    path_label: &str,
    arch: ElfArch,
    members: &mut Vec<InputMember>,
) -> Result<(), String> {
    if bytes.starts_with(b"\x7fELF") {
        let obj = parse_elf_rel(bytes.to_vec(), path_label.to_string(), arch)?;
        members.push(InputMember { obj, always_pull: true, pulled: false });
        return Ok(());
    }
    if !bytes.starts_with(b"!<arch>\n") {
        return Err(format!("elf_link: `{path_label}` is neither an `!<arch>` archive nor an ELF `.o`"));
    }
    let mut pos = 8usize;
    let mut gnu_long_names: &[u8] = &[];
    while pos + 60 <= bytes.len() {
        let hdr = &bytes[pos..pos + 60];
        if &hdr[58..60] != b"`\n" {
            return Err(format!("elf_link: corrupt ar member header at offset {pos} in `{path_label}`"));
        }
        let raw_name = std::str::from_utf8(&hdr[0..16]).unwrap_or("").trim_end();
        let size_str = std::str::from_utf8(&hdr[48..58]).unwrap_or("").trim();
        let size: usize = size_str
            .parse()
            .map_err(|_| format!("elf_link: invalid member size `{size_str}` in `{path_label}`"))?;
        let data_start = pos + 60;
        let Some(data_end) = data_start.checked_add(size) else {
            return Err(format!("elf_link: member size overflow in `{path_label}`"));
        };
        if data_end > bytes.len() {
            return Err(format!("elf_link: truncated member in `{path_label}`"));
        }
        let mut payload = &bytes[data_start..data_end];
        pos = data_end.saturating_add(size & 1);

        // Skip symbol tables (`/` or `/SYM64/` or `__.SYMDEF*`) and record `//` long-name table.
        if raw_name == "/" || raw_name == "/SYM64/" || raw_name.starts_with("__.SYMDEF") {
            continue;
        }
        if raw_name == "//" {
            gnu_long_names = payload;
            continue;
        }
        let member_name = if let Some(rest) = raw_name.strip_prefix("#1/") {
            let nlen: usize = rest.trim().parse().unwrap_or(0);
            if nlen <= payload.len() {
                let nm = std::str::from_utf8(&payload[..nlen]).unwrap_or("obj").trim_end_matches('\0').to_string();
                payload = &payload[nlen..];
                nm
            } else {
                raw_name.to_string()
            }
        } else if let Some(off_s) = raw_name.strip_prefix('/') {
            let off: usize = off_s.trim().parse().unwrap_or(usize::MAX);
            if off < gnu_long_names.len() {
                let end = gnu_long_names[off..]
                    .iter()
                    .position(|&c| c == b'/' || c == b'\n' || c == 0)
                    .unwrap_or(gnu_long_names.len() - off);
                String::from_utf8_lossy(&gnu_long_names[off..off + end]).into_owned()
            } else {
                raw_name.to_string()
            }
        } else {
            raw_name.trim_end_matches('/').to_string()
        };

        if member_name.starts_with("__.SYMDEF") || !payload.starts_with(b"\x7fELF") {
            continue;
        }
        let obj = parse_elf_rel(payload.to_vec(), format!("{path_label}({member_name})"), arch)?;
        members.push(InputMember { obj, always_pull: false, pulled: false });
    }
    Ok(())
}

fn is_got_reloc(arch: ElfArch, rtype: u32) -> bool {
    match arch {
        ElfArch::Aarch64 => matches!(rtype, R_AARCH64_ADR_GOT_PAGE | R_AARCH64_LD64_GOT_LO12_NC),
        ElfArch::X86_64 => matches!(rtype, R_X86_64_GOTPCREL | R_X86_64_GOTPCRELX | R_X86_64_REX_GOTPCRELX),
    }
}

fn is_abs64_reloc(arch: ElfArch, rtype: u32) -> bool {
    match arch {
        ElfArch::Aarch64 => rtype == R_AARCH64_ABS64,
        ElfArch::X86_64 => rtype == R_X86_64_64,
    }
}

fn is_call_or_pc32_reloc(arch: ElfArch, rtype: u32) -> bool {
    match arch {
        ElfArch::Aarch64 => matches!(rtype, R_AARCH64_CALL26 | R_AARCH64_JUMP26),
        ElfArch::X86_64 => matches!(rtype, R_X86_64_PLT32 | R_X86_64_PC32),
    }
}

fn classify_section(s: &ObjSec) -> Result<Option<OutSec>, String> {
    if (s.sh_flags & SHF_ALLOC) == 0 {
        return Ok(None);
    }
    if (s.sh_flags & SHF_TLS) != 0 {
        return Err("elf_link: SHF_TLS sections in static archives are not supported yet".to_string());
    }
    if (s.sh_flags & SHF_EXECINSTR) != 0 {
        Ok(Some(OutSec::Text))
    } else if s.sh_type == SHT_NOBITS {
        Ok(Some(OutSec::Bss))
    } else if (s.sh_flags & SHF_WRITE) != 0 {
        Ok(Some(OutSec::Data))
    } else {
        Ok(Some(OutSec::Rodata))
    }
}

/// Parse all static `.a`/`.o` inputs and transitively link every member needed to satisfy `initial_needs`.
pub fn link_archives(
    paths: &[PathBuf],
    arch: ElfArch,
    initial_needs: &[String],
    concorde_defined: &FxSet<String>,
) -> Result<LinkedArchives, String> {
    if paths.is_empty() {
        return Ok(LinkedArchives::default());
    }
    let mut members: Vec<InputMember> = Vec::new();
    for p in paths {
        let bytes = std::fs::read(p).map_err(|e| format!("elf_link: cannot read `{}`: {e}", p.display()))?;
        parse_archive_into(&bytes, &p.display().to_string(), arch, &mut members)?;
    }

    // Index defined symbols across all members (`STB_GLOBAL` wins over `STB_WEAK`).
    let mut sym_provider: FxMap<String, (usize, bool)> = FxMap::default(); // name -> (member_idx, is_strong)
    for (mi, m) in members.iter().enumerate() {
        for sym in &m.obj.syms {
            if sym.name.is_empty() || sym.shndx == SHN_UNDEF || (sym.bind != STB_GLOBAL && sym.bind != STB_WEAK) {
                continue;
            }
            let strong = sym.bind == STB_GLOBAL;
            match sym_provider.get(&sym.name) {
                Some(&(_, true)) => {}
                _ => {
                    sym_provider.insert(sym.name.clone(), (mi, strong));
                }
            }
        }
    }

    let mut out = LinkedArchives { arch: Some(arch), ..Default::default() };
    let mut worklist: Vec<String> = initial_needs.to_vec();
    let mut seen_needs: FxSet<String> = initial_needs.iter().cloned().collect();

    let pull_member = |mi: usize,
                       members: &mut [InputMember],
                       out: &mut LinkedArchives,
                       worklist: &mut Vec<String>,
                       seen_needs: &mut FxSet<String>|
     -> Result<(), String> {
        if members[mi].pulled {
            return Ok(());
        }
        members[mi].pulled = true;
        let obj = &members[mi].obj;
        let mut sec_place: Vec<Option<(OutSec, u64)>> = vec![None; obj.secs.len()];
        let append_sec = |dst: &mut Vec<u8>, s: &ObjSec, align: u64, pad: u8| -> u64 {
            let o = align_up(dst.len() as u64, align);
            dst.resize(o as usize, pad);
            if s.sh_type != SHT_NOBITS {
                dst.extend_from_slice(&obj.bytes[s.sh_offset..s.sh_offset + s.sh_size]);
            } else {
                dst.resize(o as usize + s.sh_size, 0);
            }
            o
        };
        for (si, s) in obj.secs.iter().enumerate() {
            if obj.lists.iter().any(|l| l.0 == si) {
                continue;
            }
            let Some(kind) = classify_section(s)? else { continue };
            let align = s.sh_addralign.max(1);
            let off = match kind {
                OutSec::Text => append_sec(&mut out.text, s, align.max(4), if arch == ElfArch::X86_64 { 0x90 } else { 0 }),
                OutSec::Rodata => append_sec(&mut out.rodata, s, align, 0),
                OutSec::Data => append_sec(&mut out.data, s, align, 0),
                OutSec::Bss => {
                    let o = align_up(out.bss_size, align);
                    out.bss_size = o + s.sh_size as u64;
                    o
                }
            };
            sec_place[si] = Some((kind, off));
        }

        // Allocate `SHN_COMMON` symbols into `.bss` and record all defined global/weak symbols.
        let mut sym_common_off: Vec<Option<u64>> = vec![None; obj.syms.len()];
        for (si, sym) in obj.syms.iter().enumerate() {
            if sym.shndx == SHN_COMMON && !sym.name.is_empty() {
                if !out.defined.contains_key(&sym.name) {
                    let align = sym.value.max(1).next_power_of_two();
                    let o = align_up(out.bss_size, align);
                    out.bss_size = o + sym.size.max(1);
                    sym_common_off[si] = Some(o);
                    out.defined.insert(sym.name.clone(), (OutSec::Bss, o));
                } else if let Some(&(OutSec::Bss, o)) = out.defined.get(&sym.name) {
                    sym_common_off[si] = Some(o);
                }
                continue;
            }
            if sym.name.is_empty() || sym.shndx == SHN_UNDEF || (sym.bind != STB_GLOBAL && sym.bind != STB_WEAK) {
                continue;
            }
            if let Some(Some((sec, base))) = sec_place.get(sym.shndx as usize) {
                if sym.bind == STB_GLOBAL || !out.defined.contains_key(&sym.name) {
                    out.defined.insert(sym.name.clone(), (*sec, base + sym.value));
                }
            }
        }

        // Convert relocations to pending records and enqueue undefined symbol dependencies.
        for (target_shndx, relas) in &obj.relas {
            let list = obj.lists.iter().find(|l| l.0 == *target_shndx);
            let place = match (list, sec_place.get(*target_shndx)) {
                (Some(_), _) => (OutSec::Data, 0),
                (None, Some(Some(place))) => *place,
                _ => continue,
            };
            let (out_sec, sec_base) = (&place.0, &place.1);
            for r in relas {
                if r.rtype == 0 {
                    continue;
                }
                let Some(sym) = obj.syms.get(r.sym as usize) else { continue };
                let target = if sym.shndx == SHN_UNDEF {
                    if sym.bind != STB_WEAK && !out.required.contains(&sym.name) {
                        out.required.insert(sym.name.clone());
                    }
                    if !sym.name.is_empty() && seen_needs.insert(sym.name.clone()) {
                        worklist.push(sym.name.clone());
                    }
                    RelocSymTarget::Named(sym.name.clone())
                } else if sym.shndx == SHN_ABS {
                    RelocSymTarget::Abs(sym.value)
                } else if sym.shndx == SHN_COMMON {
                    let o = sym_common_off[r.sym as usize].unwrap_or(0);
                    RelocSymTarget::LocalSec { sec: OutSec::Bss, off: o }
                } else if sym.bind == STB_GLOBAL || sym.bind == STB_WEAK {
                    RelocSymTarget::Named(sym.name.clone())
                } else if let Some(Some((s_sec, s_base))) = sec_place.get(sym.shndx as usize) {
                    RelocSymTarget::LocalSec { sec: *s_sec, off: s_base + sym.value }
                } else {
                    continue;
                };
                if let Some(&(section, is_fini, priority)) = list {
                    if !is_abs64_reloc(arch, r.rtype) {
                        return Err(format!("elf_link: `{}`: a constructor's address of type {}", obj.label, r.rtype));
                    }
                    let of = if is_fini { &mut out.fini } else { &mut out.init };
                    of.push(LoaderFn { order: (priority, mi, section, r.offset), target, addend: r.addend });
                    continue;
                }
                out.pending.push(PendingReloc {
                    sec: *out_sec,
                    off: sec_base + r.offset,
                    rtype: r.rtype,
                    addend: r.addend,
                    target,
                });
            }
        }
        // (An entry that is no function's address, such as 0, has no relocation. The loader would call it.)
        for &(section, is_fini, _) in &obj.lists {
            let found = if is_fini { &out.fini } else { &out.init };
            let found = found.iter().filter(|f| f.order.1 == mi && f.order.2 == section).count();
            if 8 * found != obj.secs[section].sh_size {
                return Err(format!("elf_link: `{}`: a list of constructors that is not made of functions", obj.label));
            }
        }
        Ok(())
    };

    // Always pull standalone `.o` files first.
    for mi in 0..members.len() {
        if members[mi].always_pull {
            pull_member(mi, &mut members, &mut out, &mut worklist, &mut seen_needs)?;
        }
    }
    // Pull `.a` archive members transitively on demand.
    let mut wi = 0usize;
    while wi < worklist.len() {
        let sym = worklist[wi].clone();
        wi += 1;
        if out.defined.contains_key(&sym) || concorde_defined.contains(&sym) {
            continue;
        }
        if let Some(&(mi, _)) = sym_provider.get(&sym) {
            pull_member(mi, &mut members, &mut out, &mut worklist, &mut seen_needs)?;
        }
    }

    // As linkers do: those with a number first, in its order, then in the order of the files and members.
    out.init.sort_by_key(|f| f.order);
    out.fini.sort_by_key(|f| f.order);

    // Collect GOT slots, remaining dynamic imports, synthesized PLT thunks, and `ext_data` relative reloc count.
    let mut got_set: FxSet<String> = FxSet::default();
    let mut dyn_set: FxSet<String> = FxSet::default();
    let mut plt_needed: Vec<String> = Vec::new();
    for pr in &out.pending {
        if pr.sec == OutSec::Data && is_abs64_reloc(arch, pr.rtype) && !matches!(pr.target, RelocSymTarget::Abs(_)) {
            out.n_data_relatives += 1;
        }
        if let RelocSymTarget::Named(name) = &pr.target {
            let is_local = out.defined.contains_key(name) || concorde_defined.contains(name);
            if !is_local && dyn_set.insert(name.clone()) {
                out.dyn_imports.push(name.clone());
            }
            if is_got_reloc(arch, pr.rtype) && got_set.insert(name.clone()) {
                out.got_syms.push(name.clone());
            }
            if !is_local && is_call_or_pc32_reloc(arch, pr.rtype) {
                if !out.plt_thunks.contains_key(name) {
                    out.plt_thunks.insert(name.clone(), 0);
                    plt_needed.push(name.clone());
                }
                if got_set.insert(name.clone()) {
                    out.got_syms.push(name.clone());
                }
            }
        }
    }

    // Reserve space for synthesized GOT-indirect PLT thunks at the end of `out.text`.
    if !plt_needed.is_empty() {
        let align = if arch == ElfArch::Aarch64 { 4 } else { 16 };
        let thunk_sz: usize = if arch == ElfArch::Aarch64 { 12 } else { 8 };
        let start = align_up(out.text.len() as u64, align);
        out.text.resize(start as usize, if arch == ElfArch::X86_64 { 0x90 } else { 0 });
        for name in plt_needed {
            let off = out.text.len() as u64;
            out.plt_thunks.insert(name, off);
            out.text.resize(out.text.len() + thunk_sz, if arch == ElfArch::X86_64 { 0x90 } else { 0 });
        }
    }

    Ok(out)
}

impl LinkedArchives {
    pub fn is_empty(&self) -> bool {
        self.text.is_empty() && self.rodata.is_empty() && self.data.is_empty() && self.bss_size == 0
    }

    /// How many constructors and destructors there are.
    pub fn n_loader_fns(&self) -> (usize, usize) {
        (self.init.len(), self.fini.len())
    }

    /// How many destructors have a number, which places them before a linker's own.
    pub fn n_numbered_fini(&self) -> usize {
        self.fini.iter().filter(|f| f.order.0 != u32::MAX).count()
    }

    /// The addresses of the constructors and of the destructors, in the order of the loader's lists.
    pub fn loader_fns(&self, lay: &LinkLayout<'_>) -> Result<(Vec<u64>, Vec<u64>), String> {
        let of = |f: &LoaderFn| Ok(self.target_vaddr(lay, &f.target, false)?.wrapping_add(f.addend as u64));
        let all = |l: &[LoaderFn]| l.iter().map(of).collect::<Result<Vec<u64>, String>>();
        Ok((all(&self.init)?, all(&self.fini)?))
    }

    /// The address of what a relocation refers to; with `allow_plt` it may be the code here that jumps to an import.
    fn target_vaddr(&self, lay: &LinkLayout<'_>, target: &RelocSymTarget, allow_plt: bool) -> Result<u64, String> {
        let name = match target {
            RelocSymTarget::LocalSec { sec, off } => {
                return Ok(off + match sec {
                    OutSec::Text => lay.text_vaddr,
                    OutSec::Rodata => lay.rodata_vaddr,
                    OutSec::Data => lay.data_vaddr,
                    OutSec::Bss => lay.bss_vaddr,
                });
            }
            RelocSymTarget::Abs(v) => return Ok(*v),
            RelocSymTarget::Named(name) => name,
        };
        self.symbol_vaddr(name, lay.text_vaddr, lay.rodata_vaddr, lay.data_vaddr, lay.bss_vaddr)
            .or_else(|| lay.concorde_syms.get(name).copied())
            .or_else(|| self.plt_thunks.get(name).filter(|_| allow_plt).map(|&off| lay.text_vaddr + off))
            .ok_or_else(|| format!("elf_link: unresolved symbol `{name}` in static archive"))
    }

    pub fn symbol_vaddr(&self, name: &str, text_vaddr: u64, rodata_vaddr: u64, data_vaddr: u64, bss_vaddr: u64) -> Option<u64> {
        let &(sec, off) = self.defined.get(name)?;
        Some(match sec {
            OutSec::Text => text_vaddr + off,
            OutSec::Rodata => rodata_vaddr + off,
            OutSec::Data => data_vaddr + off,
            OutSec::Bss => bss_vaddr + off,
        })
    }

    /// Apply all static relocations into the final ELF buffers (`text`, `rodata`, `data` slices already populated with
    /// `self.text`, `self.rodata`, `self.data`). Returns `(slot_vaddr, target_vaddr)` pairs for `R_*_RELATIVE` in `data`.
    pub fn apply_relocs(
        &self,
        lay: &LinkLayout<'_>,
        text_out: &mut [u8],
        rodata_out: &mut [u8],
        data_out: &mut [u8],
    ) -> Result<Vec<(u64, u64)>, String> {
        let Some(arch) = self.arch else { return Ok(Vec::new()) };

        // Emit synthesized PLT thunks for dynamic imports called from linked `.o` members.
        for (name, &off) in &self.plt_thunks {
            let slot = *lay.got_slot_of.get(name).ok_or_else(|| format!("elf_link: missing GOT slot for `{name}`"))?;
            let got_va = lay.got_vaddr + 8 * slot as u64;
            let pc = lay.text_vaddr + off;
            let dst = &mut text_out[off as usize..];
            match arch {
                ElfArch::Aarch64 => {
                    let pg = ((got_va >> 12) as i64).wrapping_sub((pc >> 12) as i64);
                    if !(-(1 << 20)..(1 << 20)).contains(&pg) {
                        return Err(format!("elf_link: PLT adrp out of range for `{name}`"));
                    }
                    let adrp = 0x9000_0010u32 | (((pg & 3) as u32) << 29) | ((((pg >> 2) & 0x7FFFF) as u32) << 5);
                    let ldr = 0xF940_0210u32 | ((((got_va & 0xFFF) >> 3) as u32) << 10);
                    let br = 0xD61F_0200u32; // br x16
                    dst[0..4].copy_from_slice(&adrp.to_le_bytes());
                    dst[4..8].copy_from_slice(&ldr.to_le_bytes());
                    dst[8..12].copy_from_slice(&br.to_le_bytes());
                }
                ElfArch::X86_64 => {
                    let rel = (got_va as i64).wrapping_sub((pc + 6) as i64);
                    if rel < i32::MIN as i64 || rel > i32::MAX as i64 {
                        return Err(format!("elf_link: PLT jmp rel32 out of range for `{name}`"));
                    }
                    dst[0] = 0xFF;
                    dst[1] = 0x25;
                    dst[2..6].copy_from_slice(&(rel as i32).to_le_bytes());
                }
            }
        }

        let sec_vaddr = |sec: OutSec| -> u64 {
            match sec {
                OutSec::Text => lay.text_vaddr,
                OutSec::Rodata => lay.rodata_vaddr,
                OutSec::Data => lay.data_vaddr,
                OutSec::Bss => lay.bss_vaddr,
            }
        };

        let mut relatives = Vec::with_capacity(self.n_data_relatives);
        for pr in &self.pending {
            let p_va = sec_vaddr(pr.sec) + pr.off;
            let buf: &mut [u8] = match pr.sec {
                OutSec::Text => text_out,
                OutSec::Rodata => rodata_out,
                OutSec::Data => data_out,
                OutSec::Bss => continue,
            };
            let loc = pr.off as usize;
            let sym_vaddr = |allow_plt: bool| self.target_vaddr(lay, &pr.target, allow_plt);
            let got_entry_vaddr = || -> Result<u64, String> {
                match &pr.target {
                    RelocSymTarget::Named(name) => {
                        let slot = *lay
                            .got_slot_of
                            .get(name)
                            .ok_or_else(|| format!("elf_link: missing GOT slot for `{name}`"))?;
                        Ok(lay.got_vaddr + 8 * slot as u64)
                    }
                    _ => Err("elf_link: GOT relocation against non-named symbol".into()),
                }
            };

            let check_bounds = |buf: &[u8], width: usize| -> Result<(), String> {
                if loc.checked_add(width).is_none_or(|end| end > buf.len()) {
                    return Err(format!(
                        "elf_link: relocation offset {loc:#x}..+{width} out of bounds for section len {:#x}",
                        buf.len()
                    ));
                }
                Ok(())
            };
            let patch_i32 = |buf: &mut [u8], val: i64, what: &str| -> Result<(), String> {
                check_bounds(buf, 4)?;
                if val < i32::MIN as i64 || val > i32::MAX as i64 {
                    return Err(format!("elf_link: {what} overflow ({val})"));
                }
                buf[loc..loc + 4].copy_from_slice(&(val as i32).to_le_bytes());
                Ok(())
            };
            let patch_abs64 = |buf: &mut [u8], s: u64, relatives: &mut Vec<(u64, u64)>| -> Result<(), String> {
                check_bounds(buf, 8)?;
                let val = (s as i64).wrapping_add(pr.addend) as u64;
                buf[loc..loc + 8].copy_from_slice(&val.to_le_bytes());
                if lay.is_dyn && pr.sec == OutSec::Data && !matches!(pr.target, RelocSymTarget::Abs(_)) {
                    relatives.push((p_va, val));
                }
                Ok(())
            };

            match arch {
                ElfArch::Aarch64 => match pr.rtype {
                    R_AARCH64_NONE => {}
                    R_AARCH64_ABS64 => patch_abs64(buf, sym_vaddr(true)?, &mut relatives)?,
                    R_AARCH64_PREL64 => {
                        check_bounds(buf, 8)?;
                        let val = (sym_vaddr(true)? as i64).wrapping_add(pr.addend).wrapping_sub(p_va as i64);
                        buf[loc..loc + 8].copy_from_slice(&val.to_le_bytes());
                    }
                    R_AARCH64_PREL32 => {
                        let val = (sym_vaddr(true)? as i64).wrapping_add(pr.addend).wrapping_sub(p_va as i64);
                        patch_i32(buf, val, "R_AARCH64_PREL32")?;
                    }
                    R_AARCH64_CALL26 | R_AARCH64_JUMP26 => {
                        check_bounds(buf, 4)?;
                        let diff = (sym_vaddr(true)? as i64).wrapping_add(pr.addend).wrapping_sub(p_va as i64);
                        let imm26 = diff >> 2;
                        if !(-(1 << 25)..(1 << 25)).contains(&imm26) {
                            return Err(format!("elf_link: R_AARCH64_CALL26/JUMP26 out of range ({diff})"));
                        }
                        let patched = (u32_le(buf, loc) & 0xFC00_0000) | ((imm26 as u32) & 0x03FF_FFFF);
                        buf[loc..loc + 4].copy_from_slice(&patched.to_le_bytes());
                    }
                    R_AARCH64_ADR_PREL_PG_HI21 | R_AARCH64_ADR_GOT_PAGE => {
                        check_bounds(buf, 4)?;
                        let target = if pr.rtype == R_AARCH64_ADR_GOT_PAGE {
                            got_entry_vaddr()?
                        } else {
                            (sym_vaddr(true)? as i64).wrapping_add(pr.addend) as u64
                        };
                        let pg = ((target >> 12) as i64).wrapping_sub((p_va >> 12) as i64);
                        if !(-(1 << 20)..(1 << 20)).contains(&pg) {
                            return Err(format!("elf_link: AArch64 ADRP out of range ({pg})"));
                        }
                        let patched = (u32_le(buf, loc) & 0x9F00_001F)
                            | (((pg & 3) as u32) << 29)
                            | ((((pg >> 2) & 0x7FFFF) as u32) << 5);
                        buf[loc..loc + 4].copy_from_slice(&patched.to_le_bytes());
                    }
                    R_AARCH64_ADD_ABS_LO12_NC
                    | R_AARCH64_LDST8_ABS_LO12_NC
                    | R_AARCH64_LDST16_ABS_LO12_NC
                    | R_AARCH64_LDST32_ABS_LO12_NC
                    | R_AARCH64_LDST64_ABS_LO12_NC
                    | R_AARCH64_LDST128_ABS_LO12_NC
                    | R_AARCH64_LD64_GOT_LO12_NC => {
                        check_bounds(buf, 4)?;
                        let target = if pr.rtype == R_AARCH64_LD64_GOT_LO12_NC {
                            got_entry_vaddr()?
                        } else {
                            (sym_vaddr(true)? as i64).wrapping_add(pr.addend) as u64
                        };
                        let shift = match pr.rtype {
                            R_AARCH64_LDST16_ABS_LO12_NC => 1,
                            R_AARCH64_LDST32_ABS_LO12_NC => 2,
                            R_AARCH64_LDST64_ABS_LO12_NC | R_AARCH64_LD64_GOT_LO12_NC => 3,
                            R_AARCH64_LDST128_ABS_LO12_NC => 4,
                            _ => 0,
                        };
                        let patched = (u32_le(buf, loc) & 0xFFC0_03FF) | (((((target & 0xFFF) >> shift) as u32) & 0xFFF) << 10);
                        buf[loc..loc + 4].copy_from_slice(&patched.to_le_bytes());
                    }
                    other => return Err(format!("elf_link: unsupported AArch64 relocation type {other}")),
                },
                ElfArch::X86_64 => match pr.rtype {
                    R_X86_64_NONE => {}
                    R_X86_64_64 => patch_abs64(buf, sym_vaddr(true)?, &mut relatives)?,
                    R_X86_64_PC32 | R_X86_64_PLT32 => {
                        let val = (sym_vaddr(true)? as i64).wrapping_add(pr.addend).wrapping_sub(p_va as i64);
                        patch_i32(buf, val, "R_X86_64_PC32/PLT32")?;
                    }
                    R_X86_64_GOTPCREL | R_X86_64_GOTPCRELX | R_X86_64_REX_GOTPCRELX => {
                        let val = (got_entry_vaddr()? as i64).wrapping_add(pr.addend).wrapping_sub(p_va as i64);
                        patch_i32(buf, val, "R_X86_64_GOTPCREL")?;
                    }
                    R_X86_64_32 => {
                        check_bounds(buf, 4)?;
                        let val = (sym_vaddr(true)? as i64).wrapping_add(pr.addend) as u64;
                        if val > u32::MAX as u64 {
                            return Err(format!("elf_link: R_X86_64_32 overflow ({val:#x})"));
                        }
                        buf[loc..loc + 4].copy_from_slice(&(val as u32).to_le_bytes());
                    }
                    R_X86_64_32S => {
                        let val = (sym_vaddr(true)? as i64).wrapping_add(pr.addend);
                        patch_i32(buf, val, "R_X86_64_32S")?;
                    }
                    R_X86_64_PC64 => {
                        check_bounds(buf, 8)?;
                        let val = (sym_vaddr(true)? as i64).wrapping_add(pr.addend).wrapping_sub(p_va as i64);
                        buf[loc..loc + 8].copy_from_slice(&val.to_le_bytes());
                    }
                    other => return Err(format!("elf_link: unsupported x86_64 relocation type {other}")),
                },
            }
        }
        Ok(relatives)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn minimal_rel_elf(arch: ElfArch, sections: &[(u32, u64, usize, usize, u32, u32, u64)], payload: &[u8]) -> Vec<u8> {
        let shoff = 64 + payload.len();
        let mut b = vec![0u8; shoff + sections.len() * 64];
        b[0..7].copy_from_slice(&[0x7f, b'E', b'L', b'F', 2, 1, 1]);
        b[16..18].copy_from_slice(&ET_REL.to_le_bytes());
        let mach: u16 = match arch {
            ElfArch::Aarch64 => 183,
            ElfArch::X86_64 => 62,
        };
        b[18..20].copy_from_slice(&mach.to_le_bytes());
        b[20..24].copy_from_slice(&1u32.to_le_bytes());
        b[40..48].copy_from_slice(&(shoff as u64).to_le_bytes());
        b[52..54].copy_from_slice(&64u16.to_le_bytes());
        b[58..60].copy_from_slice(&64u16.to_le_bytes());
        b[60..62].copy_from_slice(&(sections.len() as u16).to_le_bytes());
        b[64..64 + payload.len()].copy_from_slice(payload);
        for (i, &(ty, fl, off, sz, lnk, inf, al)) in sections.iter().enumerate() {
            let s = shoff + i * 64;
            b[s + 4..s + 8].copy_from_slice(&ty.to_le_bytes());
            b[s + 8..s + 16].copy_from_slice(&fl.to_le_bytes());
            b[s + 24..s + 32].copy_from_slice(&(off as u64).to_le_bytes());
            b[s + 32..s + 40].copy_from_slice(&(sz as u64).to_le_bytes());
            b[s + 40..s + 44].copy_from_slice(&lnk.to_le_bytes());
            b[s + 44..s + 48].copy_from_slice(&inf.to_le_bytes());
            b[s + 48..s + 56].copy_from_slice(&al.to_le_bytes());
        }
        b
    }

    #[test]
    fn rejects_nobits_strtab_and_shoff_overflow() {
        // SHT_SYMTAB pointing sh_link to an SHT_NOBITS section with huge sh_offset must return Err, not panic.
        let mut sym_bytes = [0u8; 24];
        sym_bytes[4] = STB_GLOBAL << 4;
        let obj = minimal_rel_elf(
            ElfArch::Aarch64,
            &[
                (0, 0, 0, 0, 0, 0, 0),
                (SHT_SYMTAB, 0, 64, 24, 2, 0, 8),
                (SHT_NOBITS, 0, usize::MAX / 2, 4096, 0, 0, 1),
            ],
            &sym_bytes,
        );
        let err = parse_elf_rel(obj, "bad_strtab.o".into(), ElfArch::Aarch64).err().expect("must reject");
        assert!(err.contains("strtab"), "{err}");

        // e_shoff overflow must return Err, not panic.
        let mut bad_hdr = vec![0u8; 64];
        bad_hdr[0..7].copy_from_slice(&[0x7f, b'E', b'L', b'F', 2, 1, 1]);
        bad_hdr[16..18].copy_from_slice(&ET_REL.to_le_bytes());
        bad_hdr[18..20].copy_from_slice(&183u16.to_le_bytes());
        bad_hdr[40..48].copy_from_slice(&(u64::MAX - 16).to_le_bytes());
        bad_hdr[58..60].copy_from_slice(&64u16.to_le_bytes());
        bad_hdr[60..62].copy_from_slice(&2u16.to_le_bytes());
        assert!(parse_elf_rel(bad_hdr, "overflow.o".into(), ElfArch::Aarch64).is_err());
    }

    #[test]
    fn rejects_shf_tls_and_oob_reloc_and_skips_relative_for_shn_abs() {
        let tls_sec = ObjSec {
            sh_type: 1,
            sh_flags: SHF_ALLOC | SHF_WRITE | SHF_TLS,
            sh_offset: 0,
            sh_size: 8,
            sh_link: 0,
            sh_info: 0,
            sh_addralign: 8,
        };
        assert!(classify_section(&tls_sec).is_err());

        // SHN_ABS target in OutSec::Data must NOT produce an R_*_RELATIVE entry, and OOB offset returns Err.
        let linked = LinkedArchives {
            arch: Some(ElfArch::Aarch64),
            data: vec![0u8; 8],
            pending: vec![PendingReloc {
                sec: OutSec::Data,
                off: 0,
                rtype: R_AARCH64_ABS64,
                addend: 5,
                target: RelocSymTarget::Abs(0x1000),
            }],
            n_data_relatives: 0,
            ..Default::default()
        };
        let empty = FxMap::default();
        let empty_slots = FxMap::default();
        let lay = LinkLayout {
            text_vaddr: 0x10000,
            rodata_vaddr: 0x20000,
            data_vaddr: 0x30000,
            bss_vaddr: 0x40000,
            got_vaddr: 0x50000,
            is_dyn: true,
            concorde_syms: &empty,
            got_slot_of: &empty_slots,
        };
        let mut data_out = vec![0u8; 8];
        let rels = linked.apply_relocs(&lay, &mut [], &mut [], &mut data_out).unwrap();
        assert!(rels.is_empty(), "SHN_ABS must not emit R_*_RELATIVE");
        assert_eq!(u64::from_le_bytes(data_out.try_into().unwrap()), 0x1005);

        let oob = LinkedArchives {
            arch: Some(ElfArch::Aarch64),
            data: vec![0u8; 8],
            pending: vec![PendingReloc {
                sec: OutSec::Data,
                off: 4,
                rtype: R_AARCH64_ABS64,
                addend: 0,
                target: RelocSymTarget::Abs(1),
            }],
            ..Default::default()
        };
        let mut data_out2 = vec![0u8; 8];
        let err = oob.apply_relocs(&lay, &mut [], &mut [], &mut data_out2).unwrap_err();
        assert!(err.contains("out of bounds"), "{err}");
    }
}
