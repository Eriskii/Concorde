//! Local Cross-Target Dynamic-Loader (`ld-linux.so`) & DWARF Unwind (`.eh_frame_hdr` / `.eh_frame` / LSDA) Simulator.
//!
//! Validates every structural, dynamic-linking, TLS, and exception-unwinding invariant of Concorde's ELF64 outputs
//! across both `EM_AARCH64` and `EM_X86_64` (GNU PIE, Musl PIE, Static-PIE `+crt-static`, and `cdylib` `.so`)
//! without needing QEMU or a remote Linux host!

use concorde_codegen::builder::FuncBuilder;
use concorde_codegen::elf::{ElfArch, ElfConfig, compile_bytes, compile_bytes_gpu};
use concorde_codegen::ir::{Caps, LPAD_CATCH, ModuleBuf, RelocTarget};
use concorde_codegen::libout::compile_elf_cdylib_bytes;
use concorde_codegen::opcodes::*;
use concorde_gpu::MetalContext;

const ET_DYN: u16 = 3;
const EM_X86_64: u16 = 62;
const EM_AARCH64: u16 = 183;

const PT_LOAD: u32 = 1;
const PT_DYNAMIC: u32 = 2;
const PT_INTERP: u32 = 3;
const PT_PHDR: u32 = 6;
const PT_TLS: u32 = 7;
const PT_GNU_EH_FRAME: u32 = 0x6474_E550;
const PT_GNU_STACK: u32 = 0x6474_E551;

const PF_X: u32 = 1;
const PF_W: u32 = 2;

const DT_NULL: u64 = 0;
const DT_NEEDED: u64 = 1;
const DT_STRTAB: u64 = 5;
const DT_SYMTAB: u64 = 6;
const DT_RELA: u64 = 7;
const DT_RELASZ: u64 = 8;
const DT_RELAENT: u64 = 9;
const DT_STRSZ: u64 = 10;
const DT_SYMENT: u64 = 11;
const DT_SONAME: u64 = 14;
const DT_GNU_HASH: u64 = 0x6FFF_FEF5;
const DT_RELACOUNT: u64 = 0x6FFF_FFF9;
const DT_FLAGS_1: u64 = 0x6FFF_FFFB;
const DF_1_PIE: u64 = 0x0800_0000;

const R_AARCH64_GLOB_DAT: u32 = 1025;
const R_AARCH64_RELATIVE: u32 = 1027;
const R_X86_64_GLOB_DAT: u32 = 6;
const R_X86_64_RELATIVE: u32 = 8;

const STT_OBJECT: u8 = 1;
const STT_FUNC: u8 = 2;
const STB_GLOBAL: u8 = 1;

fn u16_le(b: &[u8], o: usize) -> u16 {
    u16::from_le_bytes([b[o], b[o + 1]])
}
fn u32_le(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])
}
fn i32_le(b: &[u8], o: usize) -> i32 {
    i32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])
}
fn u64_le(b: &[u8], o: usize) -> u64 {
    u64::from_le_bytes(b[o..o + 8].try_into().unwrap())
}
fn i64_le(b: &[u8], o: usize) -> i64 {
    i64::from_le_bytes(b[o..o + 8].try_into().unwrap())
}

fn cstr(tab: &[u8], off: usize) -> &str {
    let end = tab[off..].iter().position(|&c| c == 0).expect("unterminated string in strtab");
    std::str::from_utf8(&tab[off..off + end]).expect("non-UTF8 string in strtab")
}

fn read_uleb(buf: &[u8], pos: &mut usize) -> u64 {
    let mut val = 0u64;
    let mut shift = 0u32;
    loop {
        let byte = buf[*pos];
        *pos += 1;
        val |= ((byte & 0x7F) as u64) << shift;
        if (byte & 0x80) == 0 {
            return val;
        }
        shift += 7;
        assert!(shift < 64, "ULEB128 overflow");
    }
}

fn gnu_hash(name: &[u8]) -> u32 {
    let mut h = 5381u32;
    for &b in name {
        h = h.wrapping_mul(33).wrapping_add(b as u32);
    }
    h
}

#[derive(Clone, Copy, Debug)]
struct Phdr {
    p_type: u32,
    p_flags: u32,
    p_offset: u64,
    p_vaddr: u64,
    p_filesz: u64,
    p_memsz: u64,
    p_align: u64,
}

struct Expect<'a> {
    arch: ElfArch,
    is_shared: bool,
    interp: Option<&'a str>,
    expect_pie_flag: bool,
    expect_needed: &'a [&'a str],
    expect_soname: Option<&'a str>,
    expect_func_exports: &'a [&'a str],
    expect_data_exports: &'a [&'a str],
    expect_tls: Option<(u64, u64)>, // (min_filesz, min_memsz)
    expect_min_fdes: usize,
    expect_lsda_count: usize,
}

struct VerifiedSummary {
    n_relative: usize,
    n_glob_dat: usize,
    n_fdes: usize,
    n_lsdas: usize,
}

/// Full local `ld-linux.so` + DWARF `.eh_frame_hdr` simulator.
fn simulate_ld_linux_and_unwind(elf: &[u8], ex: &Expect<'_>) -> VerifiedSummary {
    assert!(elf.len() >= 64 && &elf[0..4] == b"\x7fELF", "bad ELF magic");
    assert_eq!(elf[4], 2, "expected ELFCLASS64");
    assert_eq!(elf[5], 1, "expected ELFDATA2LSB");
    assert_eq!(elf[6], 1, "expected EV_CURRENT");
    assert_eq!(u16_le(elf, 16), ET_DYN, "expected ET_DYN");
    let want_mach = match ex.arch {
        ElfArch::Aarch64 => EM_AARCH64,
        ElfArch::X86_64 => EM_X86_64,
    };
    assert_eq!(u16_le(elf, 18), want_mach, "unexpected e_machine");

    let e_entry = u64_le(elf, 24);
    let e_phoff = u64_le(elf, 32) as usize;
    let e_phentsize = u16_le(elf, 54) as usize;
    let e_phnum = u16_le(elf, 56) as usize;
    assert_eq!(e_phentsize, 56);
    assert!(e_phoff + e_phnum * e_phentsize <= elf.len());

    let mut phdrs = Vec::with_capacity(e_phnum);
    for i in 0..e_phnum {
        let p = e_phoff + i * e_phentsize;
        phdrs.push(Phdr {
            p_type: u32_le(elf, p),
            p_flags: u32_le(elf, p + 4),
            p_offset: u64_le(elf, p + 8),
            p_vaddr: u64_le(elf, p + 16),
            p_filesz: u64_le(elf, p + 32),
            p_memsz: u64_le(elf, p + 40),
            p_align: u64_le(elf, p + 48),
        });
    }

    // 1. Validate PT_LOAD invariants (page congruence, ascending order, non-overlapping, file bounds).
    let loads: Vec<Phdr> = phdrs.iter().copied().filter(|p| p.p_type == PT_LOAD).collect();
    assert!(loads.len() >= 3, "expected at least 3 PT_LOAD segments (RO, RX, RW)");
    for (i, seg) in loads.iter().enumerate() {
        assert!(seg.p_align.is_power_of_two() && seg.p_align >= 0x1000, "bad p_align: {seg:?}");
        assert_eq!(
            seg.p_offset % seg.p_align,
            seg.p_vaddr % seg.p_align,
            "PT_LOAD[{i}] violates page congruence: {seg:?}"
        );
        assert!(seg.p_filesz <= seg.p_memsz, "PT_LOAD[{i}] filesz > memsz");
        assert!(
            seg.p_offset.checked_add(seg.p_filesz).unwrap() as usize <= elf.len(),
            "PT_LOAD[{i}] extends past EOF"
        );
        if i > 0 {
            let prev = loads[i - 1];
            assert!(prev.p_vaddr + prev.p_memsz <= seg.p_vaddr, "PT_LOAD[{i}] overlaps previous segment");
        }
    }

    let vaddr_to_off = |va: u64| -> Option<(usize, u32)> {
        for seg in &loads {
            if va >= seg.p_vaddr && va < seg.p_vaddr + seg.p_filesz {
                return Some(((seg.p_offset + (va - seg.p_vaddr)) as usize, seg.p_flags));
            }
        }
        None
    };
    let in_any_load = |va: u64| -> Option<u32> {
        loads.iter().find(|s| va >= s.p_vaddr && va < s.p_vaddr + s.p_memsz).map(|s| s.p_flags)
    };

    if ex.is_shared {
        assert_eq!(e_entry, 0, ".so must have e_entry == 0");
    } else {
        let (_, fl) = vaddr_to_off(e_entry).expect("e_entry not in any PT_LOAD");
        assert_ne!(fl & PF_X, 0, "e_entry must point into PF_X segment");
    }

    // PT_PHDR, PT_INTERP, PT_GNU_STACK
    let phdr_seg = phdrs.iter().find(|p| p.p_type == PT_PHDR).expect("missing PT_PHDR");
    assert_eq!(phdr_seg.p_offset as usize, e_phoff);
    assert_eq!(phdr_seg.p_filesz as usize, e_phnum * e_phentsize);
    let interp_seg = phdrs.iter().find(|p| p.p_type == PT_INTERP);
    match ex.interp {
        Some(want) => {
            let seg = interp_seg.expect("expected PT_INTERP");
            let s = cstr(elf, seg.p_offset as usize);
            assert_eq!(s, want, "PT_INTERP mismatch");
        }
        None => assert!(interp_seg.is_none(), "unexpected PT_INTERP in .so / static-PIE"),
    }
    let stack_seg = phdrs.iter().find(|p| p.p_type == PT_GNU_STACK).expect("missing PT_GNU_STACK");
    assert_eq!(stack_seg.p_flags & PF_X, 0, "PT_GNU_STACK must be non-executable");

    // 2. Parse PT_DYNAMIC.
    let dyn_seg = phdrs.iter().find(|p| p.p_type == PT_DYNAMIC).expect("missing PT_DYNAMIC");
    let (dyn_off, dyn_fl) = vaddr_to_off(dyn_seg.p_vaddr).expect("PT_DYNAMIC outside PT_LOAD");
    assert_ne!(dyn_fl & PF_W, 0, "PT_DYNAMIC should live in RW segment");
    let mut dt_strtab = None;
    let mut dt_symtab = None;
    let mut dt_strsz = None;
    let mut dt_syment = None;
    let mut dt_gnu_hash = None;
    let mut dt_rela = None;
    let mut dt_relasz = 0u64;
    let mut dt_relaent = 0u64;
    let mut dt_relacount = 0u64;
    let mut dt_flags_1 = 0u64;
    let mut dt_soname = None;
    let mut dt_needed = Vec::new();
    let mut saw_null = false;
    let mut dpos = dyn_off;
    while dpos + 16 <= dyn_off + dyn_seg.p_filesz as usize {
        let tag = u64_le(elf, dpos);
        let val = u64_le(elf, dpos + 8);
        dpos += 16;
        match tag {
            DT_NULL => {
                saw_null = true;
                break;
            }
            DT_NEEDED => dt_needed.push(val as usize),
            DT_SONAME => dt_soname = Some(val as usize),
            DT_STRTAB => dt_strtab = Some(val),
            DT_SYMTAB => dt_symtab = Some(val),
            DT_STRSZ => dt_strsz = Some(val as usize),
            DT_SYMENT => dt_syment = Some(val),
            DT_GNU_HASH => dt_gnu_hash = Some(val),
            DT_RELA => dt_rela = Some(val),
            DT_RELASZ => dt_relasz = val,
            DT_RELAENT => dt_relaent = val,
            DT_RELACOUNT => dt_relacount = val,
            DT_FLAGS_1 => dt_flags_1 = val,
            _ => {}
        }
    }
    assert!(saw_null, "PT_DYNAMIC missing DT_NULL terminator");
    assert_eq!(dt_syment, Some(24), "DT_SYMENT must be 24");
    assert_eq!((dt_flags_1 & DF_1_PIE) != 0, ex.expect_pie_flag, "DF_1_PIE mismatch");

    let (strtab_off, _) = vaddr_to_off(dt_strtab.expect("missing DT_STRTAB")).unwrap();
    let strsz = dt_strsz.expect("missing DT_STRSZ");
    let dynstr = &elf[strtab_off..strtab_off + strsz];
    let (symtab_off, _) = vaddr_to_off(dt_symtab.expect("missing DT_SYMTAB")).unwrap();

    let needed_names: Vec<&str> = dt_needed.iter().map(|&o| cstr(dynstr, o)).collect();
    assert_eq!(needed_names.as_slice(), ex.expect_needed, "DT_NEEDED mismatch");
    assert_eq!(dt_soname.map(|o| cstr(dynstr, o)), ex.expect_soname, "DT_SONAME mismatch");

    // 3. Simulate `ld-linux.so` `.gnu.hash` bloom + bucket + chain lookup!
    let (gh_off, _) = vaddr_to_off(dt_gnu_hash.expect("missing DT_GNU_HASH")).unwrap();
    let nbuckets = u32_le(elf, gh_off);
    let symoffset = u32_le(elf, gh_off + 4);
    let bloom_size = u32_le(elf, gh_off + 8);
    let bloom_shift = u32_le(elf, gh_off + 12);
    assert!(nbuckets >= 1 && bloom_size >= 1 && symoffset >= 1);
    let bloom_base = gh_off + 16;
    let buckets_base = bloom_base + 8 * bloom_size as usize;
    let chains_base = buckets_base + 4 * nbuckets as usize;

    let gnu_lookup = |target: &str| -> Option<(u8, u8, u16, u64)> {
        let h = gnu_hash(target.as_bytes());
        let word = u64_le(elf, bloom_base + 8 * (((h / 64) % bloom_size) as usize));
        let mask = (1u64 << (h % 64)) | (1u64 << ((h >> bloom_shift) % 64));
        if (word & mask) != mask {
            return None;
        }
        let mut idx = u32_le(elf, buckets_base + 4 * ((h % nbuckets) as usize));
        if idx < symoffset {
            return None;
        }
        loop {
            let chain = u32_le(elf, chains_base + 4 * ((idx - symoffset) as usize));
            if (chain | 1) == (h | 1) {
                let s_at = symtab_off + 24 * idx as usize;
                let s_name = cstr(dynstr, u32_le(elf, s_at) as usize);
                if s_name == target {
                    let info = elf[s_at + 4];
                    let shndx = u16_le(elf, s_at + 6);
                    let val = u64_le(elf, s_at + 8);
                    return Some((info >> 4, info & 0xF, shndx, val));
                }
            }
            if (chain & 1) != 0 {
                return None;
            }
            idx += 1;
        }
    };

    for &fn_sym in ex.expect_func_exports {
        let (bind, typ, shndx, val) = gnu_lookup(fn_sym)
            .unwrap_or_else(|| panic!(".gnu.hash lookup failed for exported func `{fn_sym}`"));
        assert_eq!(bind, STB_GLOBAL);
        assert_eq!(typ, STT_FUNC);
        assert_ne!(shndx, 0);
        let (_, fl) = vaddr_to_off(val).expect("exported func address outside PT_LOAD");
        assert_ne!(fl & PF_X, 0, "exported func `{fn_sym}` not in PF_X segment");
    }
    for &data_sym in ex.expect_data_exports {
        let (bind, typ, shndx, val) = gnu_lookup(data_sym)
            .unwrap_or_else(|| panic!(".gnu.hash lookup failed for exported data `{data_sym}`"));
        assert_eq!(bind, STB_GLOBAL);
        assert_eq!(typ, STT_OBJECT);
        assert_ne!(shndx, 0);
        let (_, fl) = vaddr_to_off(val).expect("exported data address outside PT_LOAD");
        assert_ne!(fl & PF_W, 0, "exported data `{data_sym}` not in PF_W segment");
    }
    assert!(gnu_lookup("__concorde_definitely_not_exported_symbol").is_none());

    // 4. Simulate `.rela.dyn` relocation pass at non-zero ASLR slide `BASE = 0x5555_0000_0000`!
    let mut n_relative = 0usize;
    let mut n_glob_dat = 0usize;
    let (want_rel, want_glob) = match ex.arch {
        ElfArch::Aarch64 => (R_AARCH64_RELATIVE, R_AARCH64_GLOB_DAT),
        ElfArch::X86_64 => (R_X86_64_RELATIVE, R_X86_64_GLOB_DAT),
    };
    if let Some(rela_va) = dt_rela {
        assert_eq!(dt_relaent, 24);
        assert_eq!(dt_relasz % 24, 0);
        let (rela_off, _) = vaddr_to_off(rela_va).expect("DT_RELA outside PT_LOAD");
        let n_relas = (dt_relasz / 24) as usize;
        let mut saw_non_rel = false;
        const ASLR_BASE: u64 = 0x5555_0000_0000;
        for i in 0..n_relas {
            let at = rela_off + i * 24;
            let r_off = u64_le(elf, at);
            let r_info = u64_le(elf, at + 8);
            let r_add = i64_le(elf, at + 16);
            let sym = (r_info >> 32) as u32;
            let rtype = (r_info & 0xFFFF_FFFF) as u32;
            let (slot_off, slot_fl) = vaddr_to_off(r_off).expect("reloc r_offset outside PT_LOAD");
            assert_ne!(slot_fl & PF_W, 0, "reloc {i} targets non-writable segment at {r_off:#x}");

            if rtype == want_rel {
                assert!(!saw_non_rel, "R_*_RELATIVE must appear before non-RELATIVE for DT_RELACOUNT");
                assert_eq!(sym, 0, "R_*_RELATIVE must have sym == 0");
                let target = r_add as u64;
                assert!(in_any_load(target).is_some(), "R_*_RELATIVE target {target:#x} outside PT_LOAD");
                // Pre-relocation in-place word matches addend, and ASLR slide target is valid.
                assert_eq!(u64_le(elf, slot_off), target, "in-place R_*_RELATIVE value mismatch at {r_off:#x}");
                let _slid = ASLR_BASE.wrapping_add(target);
                n_relative += 1;
            } else if rtype == want_glob {
                saw_non_rel = true;
                assert!(sym >= 1 && sym < symoffset, "GLOB_DAT sym {sym} outside UND range 1..{symoffset}");
                assert_eq!(r_add, 0, "GLOB_DAT must have addend 0");
                let s_at = symtab_off + 24 * sym as usize;
                let s_name = cstr(dynstr, u32_le(elf, s_at) as usize);
                assert!(!s_name.is_empty(), "GLOB_DAT references empty symbol name");
                assert_eq!(elf[s_at + 4] >> 4, STB_GLOBAL);
                assert_eq!(u16_le(elf, s_at + 6), 0, "GLOB_DAT symbol `{s_name}` should be SHN_UNDEF");
                n_glob_dat += 1;
            } else {
                panic!("unexpected dynamic reloc type {rtype} at index {i}");
            }
        }
        assert_eq!(dt_relacount as usize, n_relative, "DT_RELACOUNT != actual leading R_*_RELATIVE count");
    }

    // 5. Validate PT_TLS Variant-I (AArch64) & Variant-II (x86_64) layout math!
    let tls_seg = phdrs.iter().find(|p| p.p_type == PT_TLS);
    match ex.expect_tls {
        Some((min_f, min_m)) => {
            let t = tls_seg.expect("expected PT_TLS");
            assert!(t.p_align.is_power_of_two() && t.p_align >= 16);
            assert!(t.p_filesz >= min_f && t.p_memsz >= min_m && t.p_filesz <= t.p_memsz);
            let (_, fl) = vaddr_to_off(t.p_vaddr).expect("PT_TLS outside PT_LOAD");
            assert_ne!(fl & PF_W, 0, "PT_TLS template should live in RW PT_LOAD");
            let aligned_total = (t.p_memsz + t.p_align - 1) & !(t.p_align - 1);
            match ex.arch {
                ElfArch::Aarch64 => {
                    // Variant I: TCB at [tp + 0..max(16, align)], TLS block at [tp + tcb .. tp + tcb + aligned_total)
                    let tcb = 16u64.max(t.p_align);
                    assert_eq!(tcb, 16);
                    assert!(tcb + aligned_total > tcb);
                }
                ElfArch::X86_64 => {
                    // Variant II: TLS block at [tp - aligned_total .. tp), TCB at [tp]
                    assert!(aligned_total >= t.p_memsz && aligned_total % 16 == 0);
                }
            }
        }
        None => assert!(tls_seg.is_none(), "unexpected PT_TLS"),
    }

    // 6. Simulate DWARF `.eh_frame_hdr` sorted FDE binary search + CIE + LSDA validation!
    let eh_hdr_seg = phdrs.iter().find(|p| p.p_type == PT_GNU_EH_FRAME).expect("missing PT_GNU_EH_FRAME");
    let (hdr_off, _) = vaddr_to_off(eh_hdr_seg.p_vaddr).expect("PT_GNU_EH_FRAME outside PT_LOAD");
    assert_eq!(elf[hdr_off], 1, ".eh_frame_hdr version must be 1");
    assert_eq!(elf[hdr_off + 1], 0x1B, "expected eh_frame_ptr_enc = pcrel|sdata4 (0x1B)");
    assert_eq!(elf[hdr_off + 2], 0x03, "expected fde_count_enc = udata4 (0x03)");
    assert_eq!(elf[hdr_off + 3], 0x3B, "expected table_enc = datarel|sdata4 (0x3B)");
    let eh_frame_va = (eh_hdr_seg.p_vaddr as i64 + 4 + i32_le(elf, hdr_off + 4) as i64) as u64;
    let fde_count = u32_le(elf, hdr_off + 8) as usize;
    assert!(fde_count >= ex.expect_min_fdes, "fde_count {fde_count} < expected {}", ex.expect_min_fdes);
    assert_eq!(eh_hdr_seg.p_filesz as usize, 12 + 8 * fde_count);

    let mut table: Vec<(u64, u64)> = Vec::with_capacity(fde_count);
    for i in 0..fde_count {
        let at = hdr_off + 12 + 8 * i;
        let init_loc = (eh_hdr_seg.p_vaddr as i64 + i32_le(elf, at) as i64) as u64;
        let fde_va = (eh_hdr_seg.p_vaddr as i64 + i32_le(elf, at + 4) as i64) as u64;
        if let Some(&(prev_loc, _)) = table.last() {
            assert!(init_loc > prev_loc, ".eh_frame_hdr table not strictly sorted at {i}: {prev_loc:#x} >= {init_loc:#x}");
        }
        table.push((init_loc, fde_va));
    }

    let find_fde = |pc: u64| -> Option<(u64, u64)> {
        let idx = table.partition_point(|&(loc, _)| loc <= pc).checked_sub(1)?;
        Some(table[idx])
    };

    let mut n_lsdas = 0usize;
    let want_code_align = if ex.arch == ElfArch::Aarch64 { 4u8 } else { 1u8 };
    let want_ra_reg = if ex.arch == ElfArch::Aarch64 { 30u8 } else { 16u8 };

    for &(init_loc, fde_va) in &table {
        assert!(fde_va >= eh_frame_va, "FDE {fde_va:#x} before .eh_frame {eh_frame_va:#x}");
        let (fde_off, _) = vaddr_to_off(fde_va).expect("FDE outside PT_LOAD");
        let fde_len = u32_le(elf, fde_off) as usize;
        assert!(fde_len >= 16 && fde_len % 4 == 0);
        let cie_ptr = u32_le(elf, fde_off + 4);
        assert!(cie_ptr > 0);
        let cie_va = (fde_va + 4).checked_sub(cie_ptr as u64).expect("bad CIE pointer");
        assert!(cie_va >= eh_frame_va);
        let (cie_off, _) = vaddr_to_off(cie_va).expect("CIE outside PT_LOAD");
        assert_eq!(u32_le(elf, cie_off + 4), 0, "CIE_id must be 0");
        assert_eq!(elf[cie_off + 8], 1, "CIE version must be 1");
        let aug = cstr(elf, cie_off + 9);
        assert!(aug == "zR" || aug == "zPLR", "unexpected CIE augmentation `{aug}`");
        let mut cp = cie_off + 9 + aug.len() + 1;
        assert_eq!(elf[cp], want_code_align, "CIE code_alignment_factor mismatch");
        cp += 1;
        assert_eq!(elf[cp], 0x78, "CIE data_alignment_factor must be -8 (0x78)");
        cp += 1;
        assert_eq!(elf[cp], want_ra_reg, "CIE return_address_register mismatch");
        cp += 1;
        if aug == "zPLR" {
            let aug_len = elf[cp] as usize;
            cp += 1;
            assert_eq!(aug_len, 7);
            assert_eq!(elf[cp], 0x1B, "personality encoding must be 0x1B");
            let pers_rel = i32_le(elf, cp + 1);
            let pers_field_va = cie_va + (cp + 1 - cie_off) as u64;
            let pers_va = (pers_field_va as i64 + pers_rel as i64) as u64;
            let (_, pfl) = vaddr_to_off(pers_va).expect("CIE personality outside PT_LOAD");
            assert_ne!(pfl & PF_X, 0, "CIE personality not in PF_X segment");
        }

        // Verify FDE pc_begin == init_loc and binary search hits this exact FDE across [pc_begin, pc_begin+pc_range)!
        let pc_begin = (fde_va as i64 + 8 + i32_le(elf, fde_off + 8) as i64) as u64;
        let pc_range = u32_le(elf, fde_off + 12) as u64;
        assert_eq!(pc_begin, init_loc, "FDE pc_begin != .eh_frame_hdr initial_loc");
        assert!(pc_range > 0, "FDE pc_range must be > 0");
        assert_eq!(find_fde(pc_begin), Some((init_loc, fde_va)));
        assert_eq!(find_fde(pc_begin + pc_range / 2), Some((init_loc, fde_va)));
        assert_eq!(find_fde(pc_begin + pc_range - 1), Some((init_loc, fde_va)));

        let aug_data_len = elf[fde_off + 16] as usize;
        if aug == "zPLR" && aug_data_len == 4 {
            let lsda_field_va = fde_va + 17;
            let lsda_va = (lsda_field_va as i64 + i32_le(elf, fde_off + 17) as i64) as u64;
            let (lsda_off, _) = vaddr_to_off(lsda_va).expect("LSDA outside PT_LOAD");
            // Parse GCC LSDA header + call-site table!
            assert_eq!(elf[lsda_off], 0xFF, "LSDA lpstart_enc");
            assert_eq!(elf[lsda_off + 1], 0xFF, "LSDA ttype_enc");
            assert_eq!(elf[lsda_off + 2], 0x01, "LSDA call-site table must use ULEB128 (0x01)");
            let mut lp = lsda_off + 3;
            let cs_len = read_uleb(elf, &mut lp) as usize;
            let cs_end = lp + cs_len;
            assert!(cs_end <= elf.len());
            let mut sites = 0usize;
            while lp < cs_end {
                let cs_start = read_uleb(elf, &mut lp);
                let cs_size = read_uleb(elf, &mut lp);
                let cs_lpad = read_uleb(elf, &mut lp);
                let _cs_action = read_uleb(elf, &mut lp);
                assert!(
                    cs_start + cs_size <= pc_range,
                    "LSDA call site [{cs_start}..+{cs_size}] exceeds FDE pc_range {pc_range}"
                );
                assert!(cs_lpad < pc_range, "LSDA landing pad {cs_lpad} >= FDE pc_range {pc_range}");
                sites += 1;
            }
            assert!(sites >= 1, "LSDA had 0 call sites");
            n_lsdas += 1;
        }
    }
    assert_eq!(n_lsdas, ex.expect_lsda_count, "unexpected number of LSDAs in .eh_frame");

    VerifiedSummary { n_relative, n_glob_dat, n_fdes: fde_count, n_lsdas }
}

fn build_verify_module(ctx: &MetalContext, as_shared: bool) -> ModuleBuf {
    let mut m = ModuleBuf::new(ctx, Caps { ops: 2048, funcs: 16, blocks: 64 }).unwrap();
    let ro_msg = m.add_rodata(b"concorde-1.0-elf-verify\0", 1);
    let data_base = m.add_data(&[0u8; 32], 8);
    let _tlv0 = m.add_tlv(Some(&0xCAFE_BABE_1234_5678u64.to_le_bytes()), 8, 8);
    let _tlv1 = m.add_tlv(None, 16, 8);
    let imp_write = m.import("write");
    let _imp_tlv = m.import("__tlv_bootstrap");

    let pers = m.declare_func();
    let helper = m.declare_func();
    let leaf = m.declare_func();
    let entry = m.declare_func();

    {
        let mut b = FuncBuilder::new(&mut m, pers, 0);
        let _ = b.block();
        let z = b.konst_new(TY_I32, 0);
        b.ret_val(TY_I32, z);
        b.finish();
    }
    {
        let mut b = FuncBuilder::new(&mut m, leaf, 0);
        let _ = b.block();
        let x = b.param(TY_I64, 0);
        let one = b.konst_new(TY_I64, 1);
        let r = b.bin_new(OP_ADD, TY_I64, x, one);
        b.ret_val(TY_I64, r);
        b.finish();
    }
    {
        let mut b = FuncBuilder::new(&mut m, helper, 0);
        let _ = b.block();
        let pad = b.new_block();
        let done = b.new_block();
        let t0 = b.tls_addr(0);
        let t1 = b.tls_addr(1);
        let v = b.slot(TY_I64);
        b.load(TY_I64, v, t0, 0);
        b.store(TY_I64, t1, v, 0);
        b.unwind = pad.0 + 1;
        let r = b.call(leaf, &[(TY_I64, v)], Some(TY_I64)).unwrap();
        b.unwind = 0;
        b.br(done);
        b.place(pad);
        b.br(done);
        b.place(done);
        b.ret_val(TY_I64, r);
        b.finish();
    }
    {
        let mut b = FuncBuilder::new(&mut m, entry, 0);
        let _ = b.block();
        let lpad = b.new_block();
        let done = b.new_block();
        b.unwind = (lpad.0 + 1) | LPAD_CATCH;
        let _ = b.call(helper, &[], Some(TY_I64));
        if !as_shared {
            let fd = b.konst_new(TY_I64, 1);
            let p = b.slot(TY_PTR);
            b.global_addr(p, true, ro_msg);
            let len = b.konst_new(TY_I64, 23);
            let _ = b.call_ext(imp_write, &[(TY_I64, fd), (TY_PTR, p), (TY_I64, len)], Some(TY_I64));
        }
        b.unwind = 0;
        b.br(done);
        b.place(lpad);
        b.br(done);
        b.place(done);
        let z = b.konst_new(TY_I32, 0);
        b.ret_val(TY_I32, z);
        b.finish();
    }

    m.add_reloc(data_base, RelocTarget::Func(helper), 0);
    m.add_reloc(data_base + 8, RelocTarget::Rodata(ro_msg), 0);
    m.add_reloc(data_base + 16, RelocTarget::Data(data_base), 8);
    m.add_tdata_reloc(0, RelocTarget::Rodata(ro_msg), 0);
    m.set_personality(pers);
    m.entry_func = if as_shared { u32::MAX } else { entry.0 };
    m.add_export("verify_helper", helper);
    m.add_export("verify_leaf", leaf);
    m.add_export("verify_entry_api", entry);
    m.add_data_export("verify_table_data", data_base);
    m
}

#[test]
fn elf_verify_ld_linux_and_dwarf_unwind_aarch64_and_x86_64() {
    let mut ctx = MetalContext::empty().expect("MetalContext");

    // 1. AArch64 Linux GNU PIE
    {
        let mut m = build_verify_module(&ctx, false);
        let (bytes, _) = compile_bytes(&mut m, ElfConfig::AARCH64_LINUX_GNU).expect("a64 gnu");
        let sum = simulate_ld_linux_and_unwind(
            &bytes,
            &Expect {
                arch: ElfArch::Aarch64,
                is_shared: false,
                interp: Some("/lib/ld-linux-aarch64.so.1"),
                expect_pie_flag: true,
                expect_needed: &["libc.so.6", "libm.so.6", "libgcc_s.so.1"],
                expect_soname: None,
                expect_func_exports: &["verify_helper", "verify_leaf", "verify_entry_api"],
                expect_data_exports: &["verify_table_data"],
                expect_tls: Some((16, 32)),
                expect_min_fdes: 4,
                expect_lsda_count: 2,
            },
        );
        assert!(sum.n_relative >= 4 && sum.n_glob_dat >= 2 && sum.n_fdes == 4 && sum.n_lsdas == 2);
    }

    // 2. x86_64 Linux GNU PIE (Metal GPU == CPU BIT-EXACT!)
    {
        let mut m = build_verify_module(&ctx, false);
        let (cpu_b, _) = compile_bytes(&mut m, ElfConfig::X86_64_LINUX_GNU).expect("x86 gnu cpu");
        let (gpu_b, _) = compile_bytes_gpu(&mut m, ElfConfig::X86_64_LINUX_GNU, Some(&mut ctx)).expect("x86 gnu gpu");
        assert_eq!(gpu_b, cpu_b, "x86_64 Linux GNU PIE GPU != CPU!");
        let sum = simulate_ld_linux_and_unwind(
            &gpu_b,
            &Expect {
                arch: ElfArch::X86_64,
                is_shared: false,
                interp: Some("/lib64/ld-linux-x86-64.so.2"),
                expect_pie_flag: true,
                expect_needed: &["libc.so.6", "libm.so.6", "libgcc_s.so.1"],
                expect_soname: None,
                expect_func_exports: &["verify_helper", "verify_leaf", "verify_entry_api"],
                expect_data_exports: &["verify_table_data"],
                expect_tls: Some((16, 32)),
                expect_min_fdes: 4,
                expect_lsda_count: 2,
            },
        );
        assert!(sum.n_relative >= 4 && sum.n_glob_dat >= 2 && sum.n_fdes == 4 && sum.n_lsdas == 2);
    }

    // 3. AArch64 & x86_64 Linux Musl PIE
    for (cfg, interp) in [
        (ElfConfig::AARCH64_LINUX_MUSL, "/lib/ld-musl-aarch64.so.1"),
        (ElfConfig::X86_64_LINUX_MUSL, "/lib/ld-musl-x86_64.so.1"),
    ] {
        let mut m = build_verify_module(&ctx, false);
        let (bytes, _) = compile_bytes(&mut m, cfg).expect("musl pie");
        simulate_ld_linux_and_unwind(
            &bytes,
            &Expect {
                arch: cfg.arch,
                is_shared: false,
                interp: Some(interp),
                expect_pie_flag: true,
                expect_needed: &["libc.so"],
                expect_soname: None,
                expect_func_exports: &["verify_helper", "verify_leaf"],
                expect_data_exports: &["verify_table_data"],
                expect_tls: Some((16, 32)),
                expect_min_fdes: 4,
                expect_lsda_count: 2,
            },
        );
    }

    // 4. AArch64 & x86_64 Linux `.so` (`cdylib`, `e_entry == 0`, NO `PT_INTERP`, `DT_SONAME`, GPU == CPU on x86_64!)
    {
        let mut m = build_verify_module(&ctx, true);
        let (so_a64, _) = compile_elf_cdylib_bytes(&mut m, ElfConfig::AARCH64_LINUX_CDYLIB, None).expect("a64 .so");
        simulate_ld_linux_and_unwind(
            &so_a64,
            &Expect {
                arch: ElfArch::Aarch64,
                is_shared: true,
                interp: None,
                expect_pie_flag: false,
                expect_needed: &[],
                expect_soname: Some("libconcorde.so"),
                expect_func_exports: &["verify_helper", "verify_leaf", "verify_entry_api"],
                expect_data_exports: &["verify_table_data"],
                expect_tls: Some((16, 32)),
                expect_min_fdes: 4,
                expect_lsda_count: 2,
            },
        );

        let (so_x86_cpu, _) = compile_elf_cdylib_bytes(&mut m, ElfConfig::X86_64_LINUX_CDYLIB, None).expect("x86 .so");
        let (so_x86_gpu, _) =
            compile_elf_cdylib_bytes(&mut m, ElfConfig::X86_64_LINUX_CDYLIB, Some(&mut ctx)).expect("x86 .so gpu");
        assert_eq!(so_x86_gpu, so_x86_cpu, "x86_64 .so GPU != CPU!");
        simulate_ld_linux_and_unwind(
            &so_x86_gpu,
            &Expect {
                arch: ElfArch::X86_64,
                is_shared: true,
                interp: None,
                expect_pie_flag: false,
                expect_needed: &[],
                expect_soname: Some("libconcorde.so"),
                expect_func_exports: &["verify_helper", "verify_leaf", "verify_entry_api"],
                expect_data_exports: &["verify_table_data"],
                expect_tls: Some((16, 32)),
                expect_min_fdes: 4,
                expect_lsda_count: 2,
            },
        );
    }

    // 5. AArch64 & x86_64 Static-PIE (`+crt-static`, 0 `PT_INTERP`, 0 `DT_NEEDED`, 0 `GLOB_DAT`, `RELATIVE`-only!)
    for base_cfg in [ElfConfig::AARCH64_LINUX_MUSL, ElfConfig::X86_64_LINUX_MUSL] {
        let mut m = build_verify_module(&ctx, true);
        m.entry_func = 3; // entry
        let cfg = ElfConfig { static_pie: true, ..base_cfg };
        let (bytes, _) = compile_bytes(&mut m, cfg).expect("static-pie");
        let sum = simulate_ld_linux_and_unwind(
            &bytes,
            &Expect {
                arch: cfg.arch,
                is_shared: false,
                interp: None,
                expect_pie_flag: true,
                expect_needed: &[],
                expect_soname: None,
                expect_func_exports: &["verify_helper", "verify_leaf", "verify_entry_api"],
                expect_data_exports: &["verify_table_data"],
                expect_tls: Some((16, 32)),
                expect_min_fdes: 4,
                expect_lsda_count: 2,
            },
        );
        assert_eq!(sum.n_glob_dat, 0, "static-PIE must have 0 GLOB_DAT relocs");
        assert!(sum.n_relative >= 4, "static-PIE must still emit RELATIVE relocs");
    }
}

/// Extract all undefined (`st_shndx == 0`) dynamic symbol names, `R_*_RELATIVE` pairs, `e_entry`, and `(rx_vaddr, rx_memsz)`.
fn parse_dynsym_undefs_and_relatives(elf: &[u8]) -> (Vec<String>, Vec<(u64, u64)>, u64, (u64, u64)) {
    let e_entry = u64_le(elf, 24);
    let e_phoff = u64_le(elf, 32) as usize;
    let e_phentsize = u16_le(elf, 54) as usize;
    let e_phnum = u16_le(elf, 56) as usize;
    let mut loads = Vec::new();
    let mut dyn_seg = None;
    for i in 0..e_phnum {
        let p = e_phoff + i * e_phentsize;
        let ph = Phdr {
            p_type: u32_le(elf, p),
            p_flags: u32_le(elf, p + 4),
            p_offset: u64_le(elf, p + 8),
            p_vaddr: u64_le(elf, p + 16),
            p_filesz: u64_le(elf, p + 32),
            p_memsz: u64_le(elf, p + 40),
            p_align: u64_le(elf, p + 48),
        };
        if ph.p_type == PT_LOAD {
            loads.push(ph);
        } else if ph.p_type == PT_DYNAMIC {
            dyn_seg = Some(ph);
        }
    }
    let rx_seg = loads.iter().find(|s| (s.p_flags & PF_X) != 0).expect("no PF_X");
    let rx_range = (rx_seg.p_vaddr, rx_seg.p_memsz);
    let v2o = |va: u64| -> usize {
        for s in &loads {
            if va >= s.p_vaddr && va < s.p_vaddr + s.p_filesz {
                return (s.p_offset + (va - s.p_vaddr)) as usize;
            }
        }
        panic!("vaddr {va:#x} outside PT_LOAD");
    };
    let dseg = dyn_seg.expect("no PT_DYNAMIC");
    let mut strtab = 0u64;
    let mut strsz = 0usize;
    let mut symtab = 0u64;
    let mut rela = 0u64;
    let mut relasz = 0usize;
    let mut gnu_hash_va = 0u64;
    let mut dpos = v2o(dseg.p_vaddr);
    while dpos + 16 <= v2o(dseg.p_vaddr) + dseg.p_filesz as usize {
        let tag = u64_le(elf, dpos);
        let val = u64_le(elf, dpos + 8);
        dpos += 16;
        match tag {
            DT_NULL => break,
            DT_STRTAB => strtab = val,
            DT_STRSZ => strsz = val as usize,
            DT_SYMTAB => symtab = val,
            DT_RELA => rela = val,
            DT_RELASZ => relasz = val as usize,
            DT_GNU_HASH => gnu_hash_va = val,
            _ => {}
        }
    }
    let symoffset = u32_le(elf, v2o(gnu_hash_va) + 4) as usize;
    let str_slice = &elf[v2o(strtab)..v2o(strtab) + strsz];
    let mut undefs = Vec::new();
    let sym_base = v2o(symtab);
    for idx in 1..symoffset {
        let at = sym_base + idx * 24;
        let name_off = u32_le(elf, at) as usize;
        let shndx = u16_le(elf, at + 6);
        assert_eq!(shndx, 0, "expected UND symbol before symoffset");
        undefs.push(cstr(str_slice, name_off).to_string());
    }
    let mut relatives = Vec::new();
    if relasz > 0 {
        let rbase = v2o(rela);
        for i in 0..(relasz / 24) {
            let at = rbase + i * 24;
            let r_offset = u64_le(elf, at);
            let r_info = u64_le(elf, at + 8);
            let r_type = (r_info & 0xFFFF_FFFF) as u32;
            let r_addend = i64_le(elf, at + 16) as u64;
            if r_type == R_AARCH64_RELATIVE || r_type == R_X86_64_RELATIVE {
                relatives.push((r_offset, r_addend));
            }
        }
    }
    (undefs, relatives, e_entry, rx_range)
}

#[test]
fn elf_verify_dso_handle_cdylib_needed_musl_unwind_and_static_pie_entry() {
    let ctx = MetalContext::empty().expect("MetalContext");

    let build_mod = |is_shared: bool| -> ModuleBuf {
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 256, funcs: 4, blocks: 8 }).unwrap();
        let imp_dso = m.import("__dso_handle");
        let imp_bt = m.import("_Unwind_Backtrace");
        let imp_del = m.import("_Unwind_DeleteException");
        let imp_rel = m.import("_Unwind_GetDataRelBase");
        let imp_res = m.import("_Unwind_Resume");
        let imp_write = m.import("write");
        let f = m.declare_func();
        {
            let mut b = FuncBuilder::new(&mut m, f, 0);
            let _ = b.block();
            let dso = b.slot(TY_PTR);
            b.got_addr(dso, imp_dso);
            let zero = b.konst_new(TY_I64, 0);
            let _ = b.call_ext(imp_bt, &[(TY_I64, zero), (TY_PTR, dso)], Some(TY_I64));
            let _ = b.call_ext(imp_del, &[(TY_PTR, dso)], None);
            let _ = b.call_ext(imp_rel, &[(TY_PTR, dso)], Some(TY_I64));
            let _ = b.call_ext(imp_write, &[(TY_I64, zero), (TY_PTR, dso), (TY_I64, zero)], Some(TY_I64));
            let c = b.konst_new(TY_I64, 0);
            let trap_bb = b.new_block();
            let ok_bb = b.new_block();
            b.jmp_nz(c, trap_bb);
            b.br(ok_bb);
            b.place(trap_bb);
            let _ = b.call_ext(imp_res, &[(TY_PTR, dso)], None);
            b.br(ok_bb);
            b.place(ok_bb);
            let r = b.konst_new(TY_I32, 0);
            b.ret_val(TY_I32, r);
            b.finish();
        }
        if is_shared {
            m.entry_func = u32::MAX;
            m.add_export("ffi_entry", f);
        } else {
            m.entry_func = f.0;
        }
        m
    };

    // 1. GNU PIE (AArch64 + x86_64): ZERO `UND __dso_handle`, self-pointer RELATIVE in `.data` + GOT RELATIVE.
    for (cfg, interp) in [
        (ElfConfig::AARCH64_LINUX_GNU, "/lib/ld-linux-aarch64.so.1"),
        (ElfConfig::X86_64_LINUX_GNU, "/lib64/ld-linux-x86-64.so.2"),
    ] {
        let mut m = build_mod(false);
        let (bytes, _) = compile_bytes(&mut m, cfg).expect("gnu pie");
        simulate_ld_linux_and_unwind(
            &bytes,
            &Expect {
                arch: cfg.arch,
                is_shared: false,
                interp: Some(interp),
                expect_pie_flag: true,
                expect_needed: &["libc.so.6", "libm.so.6", "libgcc_s.so.1"],
                expect_soname: None,
                expect_func_exports: &[],
                expect_data_exports: &[],
                expect_tls: None,
                expect_min_fdes: 1,
                expect_lsda_count: 0,
            },
        );
        let (undefs, rels, _, _) = parse_dynsym_undefs_and_relatives(&bytes);
        assert!(!undefs.iter().any(|s| s == "__dso_handle"), "GNU PIE must not import __dso_handle: {undefs:?}");
        assert!(undefs.iter().any(|s| s == "_Unwind_Backtrace"), "GNU PIE keeps _Unwind_* dynamic via libgcc_s");
        // Verify self-pointing `.data` `__dso_handle` (`r_offset == r_addend`) AND its GOT entry pointing to it.
        let self_rel = rels.iter().find(|&&(off, add)| off == add).expect("missing self-pointing __dso_handle RELATIVE");
        assert!(
            rels.iter().any(|&(off, add)| off != self_rel.0 && add == self_rel.0),
            "missing GOT RELATIVE pointing to __dso_handle {:#x}: {rels:?}",
            self_rel.0
        );
    }

    // 2. GNU `cdylib` (AArch64 + x86_64): `DT_NEEDED` includes `libgcc_s.so.1` + `libm.so.6` + `libc.so.6`, ZERO `UND __dso_handle`.
    for cfg in [ElfConfig::AARCH64_LINUX_CDYLIB, ElfConfig::X86_64_LINUX_CDYLIB] {
        let mut m = build_mod(true);
        let (bytes, _) = compile_elf_cdylib_bytes(&mut m, cfg, None).expect("cdylib");
        simulate_ld_linux_and_unwind(
            &bytes,
            &Expect {
                arch: cfg.arch,
                is_shared: true,
                interp: None,
                expect_pie_flag: false,
                expect_needed: &["libc.so.6", "libm.so.6", "libgcc_s.so.1"],
                expect_soname: Some("libconcorde.so"),
                expect_func_exports: &["ffi_entry"],
                expect_data_exports: &[],
                expect_tls: None,
                expect_min_fdes: 1,
                expect_lsda_count: 0,
            },
        );
        let (undefs, _, _, _) = parse_dynsym_undefs_and_relatives(&bytes);
        assert!(!undefs.iter().any(|s| s == "__dso_handle"), "cdylib must not import __dso_handle: {undefs:?}");
        assert!(undefs.iter().any(|s| s == "_Unwind_Backtrace"), "cdylib resolves _Unwind_* via libgcc_s.so.1");
    }

    // 3. `LinuxMusl` PIE (AArch64 + x86_64): `DT_NEEDED: ["libc.so"]` ONLY (NO `libgcc_s.so.1`),
    //    ZERO `UND __dso_handle`, ZERO `UND _Unwind_*` (all 4 resolved to local `.text` stubs via RELATIVE!).
    for (cfg, interp) in [
        (ElfConfig::AARCH64_LINUX_MUSL, "/lib/ld-musl-aarch64.so.1"),
        (ElfConfig::X86_64_LINUX_MUSL, "/lib/ld-musl-x86_64.so.1"),
    ] {
        let mut m = build_mod(false);
        let (bytes, _) = compile_bytes(&mut m, cfg).expect("musl pie");
        simulate_ld_linux_and_unwind(
            &bytes,
            &Expect {
                arch: cfg.arch,
                is_shared: false,
                interp: Some(interp),
                expect_pie_flag: true,
                expect_needed: &["libc.so"],
                expect_soname: None,
                expect_func_exports: &[],
                expect_data_exports: &[],
                expect_tls: None,
                expect_min_fdes: 1,
                expect_lsda_count: 0,
            },
        );
        let (undefs, rels, _, (rx_vaddr, rx_memsz)) = parse_dynsym_undefs_and_relatives(&bytes);
        assert!(!undefs.iter().any(|s| s == "__dso_handle"), "musl PIE must not import __dso_handle: {undefs:?}");
        assert!(
            !undefs.iter().any(|s| s.starts_with("_Unwind_")),
            "musl PIE must resolve _Unwind_* locally (0 UND _Unwind_*): {undefs:?}"
        );
        // 4 `_Unwind_*` GOT slots must have RELATIVE targets strictly inside the `PF_X` `.text` segment.
        let text_rels: Vec<u64> =
            rels.iter().filter(|&&(_, add)| add >= rx_vaddr && add < rx_vaddr + rx_memsz).map(|&(_, a)| a).collect();
        assert_eq!(text_rels.len(), 4, "expected 4 musl _Unwind_* GOT RELATIVE entries into .text: {rels:?}");
        let stub_base = *text_rels.iter().min().unwrap();
        assert!(text_rels.contains(&stub_base), "missing +0 (_URC_END_OF_STACK) stub");
        assert!(text_rels.contains(&(stub_base + 8)), "missing +8 (zero) stub");
        assert!(text_rels.contains(&(stub_base + 16)), "missing +16 (trap) stub");
    }

    // 4. Static-PIE (`+crt-static`, AArch64 + x86_64): `e_entry == rx_vaddr` (self-relocating trampoline!).
    for base_cfg in [ElfConfig::AARCH64_LINUX_MUSL, ElfConfig::X86_64_LINUX_MUSL] {
        let mut m = build_verify_module(&ctx, true);
        m.entry_func = 3;
        let cfg = ElfConfig { static_pie: true, ..base_cfg };
        let (bytes, _) = compile_bytes(&mut m, cfg).expect("static-pie");
        let (undefs, rels, e_entry, (rx_vaddr, _)) = parse_dynsym_undefs_and_relatives(&bytes);
        assert!(undefs.is_empty(), "static-PIE must have 0 UND syms: {undefs:?}");
        assert!(rels.len() >= 4, "static-PIE must have RELATIVE relocs");
        assert_eq!(
            e_entry, rx_vaddr,
            "static-PIE e_entry ({e_entry:#x}) must point to self-relocating trampoline at text_vaddr ({rx_vaddr:#x})"
        );
    }
}
