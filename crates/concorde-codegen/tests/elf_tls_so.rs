//! Regression tests for Linux ELF64 `SharedLib` (`.so`) TLSDESC TLS on AArch64 & x86_64,
//! Local-Exec preservation on executables, GPU == CPU byte identity, and empty-`.text` PT_LOAD non-overlap.

use concorde_codegen::builder::FuncBuilder;
use concorde_codegen::compile::Backend;
use concorde_codegen::cpu::CpuBackend;
use concorde_codegen::elf::{ElfArch, ElfConfig, compile_bytes, compile_bytes_gpu};
use concorde_codegen::ir::{Caps, ModuleBuf, Op, RelocTarget, op_bound};
use concorde_codegen::opcodes::*;
use concorde_gpu::MetalContext;

const PT_LOAD: u32 = 1;
const PT_DYNAMIC: u32 = 2;
const PT_TLS: u32 = 7;

const DT_NULL: u64 = 0;
const DT_RELA: u64 = 7;
const DT_RELASZ: u64 = 8;
const DT_RELAENT: u64 = 9;
const DT_RELACOUNT: u64 = 0x6FFF_FFF9;

const R_AARCH64_GLOB_DAT: u32 = 1025;
const R_AARCH64_RELATIVE: u32 = 1027;
const R_AARCH64_TLSDESC: u32 = 1031;

const R_X86_64_GLOB_DAT: u32 = 6;
const R_X86_64_RELATIVE: u32 = 8;
const R_X86_64_TLSDESC: u32 = 36;

fn u16_le(b: &[u8], at: usize) -> u16 {
    u16::from_le_bytes(b[at..at + 2].try_into().unwrap())
}
fn u32_le(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(b[at..at + 4].try_into().unwrap())
}
fn u64_le(b: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(b[at..at + 8].try_into().unwrap())
}
fn i64_le(b: &[u8], at: usize) -> i64 {
    i64::from_le_bytes(b[at..at + 8].try_into().unwrap())
}

struct Phdr {
    p_type: u32,
    p_flags: u32,
    p_offset: u64,
    p_vaddr: u64,
    p_filesz: u64,
    p_memsz: u64,
    p_align: u64,
}

struct Shdr {
    name: String,
    sh_addr: u64,
    sh_offset: u64,
    sh_size: u64,
}

struct Rela {
    r_offset: u64,
    r_sym: u32,
    r_type: u32,
    r_addend: i64,
}

fn parse_phdrs(elf: &[u8]) -> Vec<Phdr> {
    let phoff = u64_le(elf, 32) as usize;
    let phent = u16_le(elf, 54) as usize;
    let phnum = u16_le(elf, 56) as usize;
    (0..phnum)
        .map(|i| {
            let at = phoff + i * phent;
            Phdr {
                p_type: u32_le(elf, at),
                p_flags: u32_le(elf, at + 4),
                p_offset: u64_le(elf, at + 8),
                p_vaddr: u64_le(elf, at + 16),
                p_filesz: u64_le(elf, at + 32),
                p_memsz: u64_le(elf, at + 40),
                p_align: u64_le(elf, at + 48),
            }
        })
        .collect()
}

fn parse_shdrs(elf: &[u8]) -> Vec<Shdr> {
    let shoff = u64_le(elf, 40) as usize;
    let shent = u16_le(elf, 58) as usize;
    let shnum = u16_le(elf, 60) as usize;
    let shstrndx = u16_le(elf, 62) as usize;
    let str_at = shoff + shstrndx * shent;
    let str_off = u64_le(elf, str_at + 24) as usize;
    let str_sz = u64_le(elf, str_at + 32) as usize;
    let shstrtab = &elf[str_off..str_off + str_sz];
    (0..shnum)
        .map(|i| {
            let at = shoff + i * shent;
            let name_off = u32_le(elf, at) as usize;
            let end = shstrtab[name_off..].iter().position(|&c| c == 0).unwrap_or(0);
            let name = String::from_utf8_lossy(&shstrtab[name_off..name_off + end]).into_owned();
            Shdr {
                name,
                sh_addr: u64_le(elf, at + 16),
                sh_offset: u64_le(elf, at + 24),
                sh_size: u64_le(elf, at + 32),
            }
        })
        .collect()
}

fn parse_dynamic_relas(elf: &[u8], phdrs: &[Phdr]) -> (Vec<Rela>, Option<u64>, Option<u64>) {
    let dyn_ph = phdrs.iter().find(|p| p.p_type == PT_DYNAMIC).expect("missing PT_DYNAMIC");
    let mut dt_rela = None;
    let mut dt_relasz = None;
    let mut dt_relaent = None;
    let mut dt_relacount = None;
    let mut at = dyn_ph.p_offset as usize;
    let end = at + dyn_ph.p_filesz as usize;
    while at + 16 <= end {
        let tag = u64_le(elf, at);
        let val = u64_le(elf, at + 8);
        at += 16;
        match tag {
            DT_NULL => break,
            DT_RELA => dt_rela = Some(val),
            DT_RELASZ => dt_relasz = Some(val),
            DT_RELAENT => dt_relaent = Some(val),
            DT_RELACOUNT => dt_relacount = Some(val),
            _ => {}
        }
    }
    let Some(rela_va) = dt_rela else {
        return (Vec::new(), dt_relasz, dt_relacount);
    };
    assert_eq!(dt_relaent, Some(24), "DT_RELAENT must be 24");
    let relasz = dt_relasz.expect("DT_RELA without DT_RELASZ");
    assert_eq!(relasz % 24, 0);
    let rela_off = phdrs
        .iter()
        .find(|p| p.p_type == PT_LOAD && rela_va >= p.p_vaddr && rela_va < p.p_vaddr + p.p_filesz)
        .map(|p| (p.p_offset + (rela_va - p.p_vaddr)) as usize)
        .expect("DT_RELA outside PT_LOAD");
    let mut out = Vec::with_capacity((relasz / 24) as usize);
    for i in 0..(relasz / 24) as usize {
        let o = rela_off + i * 24;
        let info = u64_le(elf, o + 8);
        out.push(Rela {
            r_offset: u64_le(elf, o),
            r_sym: (info >> 32) as u32,
            r_type: (info & 0xFFFF_FFFF) as u32,
            r_addend: i64_le(elf, o + 16),
        });
    }
    (out, dt_relasz, dt_relacount)
}

fn find_llvm_tool(tool: &str) -> Option<std::path::PathBuf> {
    let sysroot = std::process::Command::new("rustc").args(["--print", "sysroot"]).output().ok()?;
    let sr = String::from_utf8(sysroot.stdout).ok()?.trim().to_owned();
    let lib_dir = std::path::Path::new(&sr).join("lib/rustlib");
    for entry in std::fs::read_dir(&lib_dir).ok()?.flatten() {
        let p = entry.path().join("bin").join(tool);
        if p.exists() {
            return Some(p);
        }
    }
    None
}

fn disassemble(elf: &[u8], tag: &str) -> Option<String> {
    let tool = find_llvm_tool("llvm-objdump")?;
    let path = std::env::temp_dir().join(format!("concorde_elf_tls_{tag}_{}.elf", std::process::id()));
    std::fs::write(&path, elf).unwrap();
    let out = std::process::Command::new(tool).args(["-d", path.to_str().unwrap()]).output().ok()?;
    let _ = std::fs::remove_file(&path);
    assert!(out.status.success(), "llvm-objdump failed: {}", String::from_utf8_lossy(&out.stderr));
    Some(String::from_utf8_lossy(&out.stdout).into_owned())
}

fn decode_adrp(word: u32, pc: u64) -> Option<u64> {
    if (word & 0x9F00_0000) != 0x9000_0000 {
        return None;
    }
    let immlo = ((word >> 29) & 3) as i64;
    let immhi = ((word >> 5) & 0x7_FFFF) as i64;
    let raw = (immhi << 2) | immlo;
    let sext = (raw << 43) >> 43;
    Some(((pc & !0xFFF) as i64).wrapping_add(sext << 12) as u64)
}

/// Build a module with:
/// - 2 live `.tdata` TLVs (offsets 0 and 8), 1 live `.tbss` TLV (offset 0 -> module TLS block offset 16),
///   and 1 dead `.tbss` TLV (unreachable function; must be dead-stripped when `dead_strip: true`).
/// - 1 live `.data` pointer relocation (`R_*_RELATIVE`) and 1 live extern import (`R_*_GLOB_DAT`) so all
///   3 dynamic relocation kinds (`RELATIVE`, `GLOB_DAT`, `TLSDESC`) coexist and test `DT_RELACOUNT` ordering.
/// - Exported `tls_read_sum` (used for `.so`) and `main` (used for executables).
fn build_tls_module(ctx: &MetalContext) -> ModuleBuf {
    let mut m = ModuleBuf::new(ctx, Caps { ops: 256, funcs: 8, blocks: 16 }).unwrap();
    let tlv_init0 = m.add_tlv(Some(&0x1122_3344_5566_7788u64.to_le_bytes()), 8, 8); // off 0 in .tdata
    let tlv_init1 = m.add_tlv(Some(&0xAABB_CCDD_EEFF_0011u64.to_le_bytes()), 8, 8); // off 8 in .tdata
    let tlv_zero_live = m.add_tlv(None, 8, 8); // off 0 in .tbss -> 16 in TLS block
    let tlv_zero_dead = m.add_tlv(None, 8, 8); // off 8 in .tbss -> 24 in TLS block (dead!)
    let ext_sink = m.import("concorde_ext_sink");

    let f_read = m.declare_func();
    let f_dead = m.declare_func();
    let f_main = m.declare_func();

    {
        let mut fb = FuncBuilder::new(&mut m, f_read, 0);
        let _ = fb.block();
        let p0 = fb.tls_addr(tlv_init0);
        let p0_again = fb.tls_addr(tlv_init0); // duplicate access must reuse same GOT descriptor
        let p1 = fb.tls_addr(tlv_init1);
        let p2 = fb.tls_addr(tlv_zero_live);
        let v0 = fb.slot(TY_I64);
        let v0b = fb.slot(TY_I64);
        let v1 = fb.slot(TY_I64);
        let v2 = fb.slot(TY_I64);
        fb.load(TY_I64, v0, p0, 0);
        fb.load(TY_I64, v0b, p0_again, 0);
        fb.load(TY_I64, v1, p1, 0);
        fb.load(TY_I64, v2, p2, 0);
        let s01 = fb.bin_new(OP_ADD, TY_I64, v0, v1);
        let s012 = fb.bin_new(OP_ADD, TY_I64, s01, v2);
        let sum = fb.bin_new(OP_ADD, TY_I64, s012, v0b);
        let _ = fb.call_ext(ext_sink, &[(TY_I64, sum)], None);
        fb.ret_val(TY_I64, sum);
        fb.finish();
    }

    {
        let mut fb = FuncBuilder::new(&mut m, f_dead, 0);
        let _ = fb.block();
        let pd = fb.tls_addr(tlv_zero_dead);
        let vd = fb.slot(TY_I64);
        fb.load(TY_I64, vd, pd, 0);
        fb.ret_val(TY_I64, vd);
        fb.finish();
    }

    {
        let mut fb = FuncBuilder::new(&mut m, f_main, 0);
        let _ = fb.block();
        let r = fb.call(f_read, &[], Some(TY_I64)).unwrap();
        fb.ret_val(TY_I64, r);
        fb.finish();
    }

    m.entry_func = f_main.0;
    m.names = vec!["tls_read_sum".into(), "tls_dead_fn".into(), "main".into()];
    m.exports.push(("tls_read_sum".to_string(), f_read.0));
    let ptr_slot = m.add_data(&[0u8; 8], 8);
    m.add_reloc(ptr_slot, RelocTarget::Func(f_read), 0);
    m.data_exports.push(("tls_fn_ptr".to_string(), ptr_slot));
    m
}

#[test]
fn shared_lib_uses_tlsdesc_both_arches_and_gpu_matches_cpu() {
    let mut ctx = MetalContext::empty().expect("MetalContext");
    let mut m = build_tls_module(&ctx);

    // Snapshot original ops so we verify `TlsRestoreGuard` restores `ModuleBuf` cleanly.
    let orig_ops: Vec<Op> = m.ops().to_vec();

    for (cfg, tag) in [
        (ElfConfig::AARCH64_LINUX_CDYLIB, "a64_so"),
        (ElfConfig::X86_64_LINUX_CDYLIB, "x86_so"),
    ] {
        let (so_cpu, _) = compile_bytes(&mut m, cfg).expect("compile .so cpu");
        assert_eq!(m.ops(), orig_ops.as_slice(), "TlsRestoreGuard failed to restore ops ({tag})");

        if cfg.arch == ElfArch::X86_64 {
            let (so_gpu, _) = compile_bytes_gpu(&mut m, cfg, Some(&mut ctx)).expect("compile .so gpu");
            assert_eq!(so_gpu, so_cpu, "x86_64 .so TLSDESC GPU != CPU!");
            assert_eq!(m.ops(), orig_ops.as_slice(), "TlsRestoreGuard failed after GPU emit");
        }

        let phdrs = parse_phdrs(&so_cpu);
        let shdrs = parse_shdrs(&so_cpu);
        let (relas, dt_relasz, dt_relacount) = parse_dynamic_relas(&so_cpu, &phdrs);

        // 1. PT_TLS present and matches `.tdata` (16 B) + `.tbss` (16 B).
        let pt_tls = phdrs.iter().find(|p| p.p_type == PT_TLS).expect("missing PT_TLS in .so");
        assert_eq!(pt_tls.p_filesz, 16, "{tag}: PT_TLS p_filesz");
        assert_eq!(pt_tls.p_memsz, 32, "{tag}: PT_TLS p_memsz");
        assert_eq!(pt_tls.p_align, 16, "{tag}: PT_TLS p_align");
        assert_eq!(u64_le(&so_cpu, pt_tls.p_offset as usize), 0x1122_3344_5566_7788);
        assert_eq!(u64_le(&so_cpu, pt_tls.p_offset as usize + 8), 0xAABB_CCDD_EEFF_0011);

        // 2. `.got` contains `m.imports.len()` slots (including Darwin's unused `__tlv_bootstrap`) + 3 * 2 TLSDESC slots (dead TLV stripped!).
        let n_imp_slots = m.imports.len() as u64;
        let got = shdrs.iter().find(|s| s.name == ".got").expect("missing .got");
        assert_eq!(got.sh_size, (n_imp_slots + 3 * 2) * 8, "{tag}: .got size (imports + 3 live 16B TLSDESCs)");

        // 3. `.rela.dyn` ordering: leading R_*_RELATIVE, then R_*_GLOB_DAT, then R_*_TLSDESC.
        let (want_rel, want_glob, want_tlsdesc) = match cfg.arch {
            ElfArch::Aarch64 => (R_AARCH64_RELATIVE, R_AARCH64_GLOB_DAT, R_AARCH64_TLSDESC),
            ElfArch::X86_64 => (R_X86_64_RELATIVE, R_X86_64_GLOB_DAT, R_X86_64_TLSDESC),
        };
        let mut n_rel = 0usize;
        let mut n_glob = 0usize;
        let mut tlsdescs: Vec<(u64, i64)> = Vec::new();
        let mut saw_non_rel = false;
        for r in &relas {
            if r.r_type == want_rel {
                assert!(!saw_non_rel, "{tag}: RELATIVE must precede non-RELATIVE relocs");
                assert_eq!(r.r_sym, 0);
                n_rel += 1;
            } else if r.r_type == want_glob {
                saw_non_rel = true;
                assert_ne!(r.r_sym, 0);
                assert_eq!(r.r_addend, 0);
                n_glob += 1;
            } else if r.r_type == want_tlsdesc {
                saw_non_rel = true;
                assert_eq!(r.r_sym, 0, "{tag}: TLSDESC sym must be 0 (local module TLS)");
                assert!(
                    r.r_offset >= got.sh_addr && r.r_offset + 16 <= got.sh_addr + got.sh_size,
                    "{tag}: TLSDESC r_offset {:#x} outside .got [{:#x}..{:#x})",
                    r.r_offset,
                    got.sh_addr,
                    got.sh_addr + got.sh_size
                );
                // The 16-byte descriptor slot must be zero-initialized in the file.
                let foff = (got.sh_offset + (r.r_offset - got.sh_addr)) as usize;
                assert_eq!(&so_cpu[foff..foff + 16], &[0u8; 16], "{tag}: TLSDESC GOT slot not zeroed");
                tlsdescs.push((r.r_offset, r.r_addend));
            } else {
                panic!("{tag}: unexpected reloc type {}", r.r_type);
            }
        }
        assert_eq!(n_rel, 1, "{tag}: expected 1 R_*_RELATIVE");
        assert_eq!(n_glob, 1, "{tag}: expected 1 R_*_GLOB_DAT");
        assert_eq!(dt_relacount, Some(n_rel as u64), "{tag}: DT_RELACOUNT must count ONLY R_*_RELATIVE");
        assert_eq!(dt_relasz, Some((relas.len() * 24) as u64), "{tag}: DT_RELASZ");

        // 3 live TLVs at offsets 0, 8 (.tdata), 16 (.tbss); NO TCB bias, NO negation, dead TLV omitted!
        let desc0 = got.sh_addr + n_imp_slots * 8;
        let desc1 = desc0 + 16;
        let desc2 = desc0 + 32;
        assert_eq!(
            tlsdescs,
            vec![(desc0, 0), (desc1, 8), (desc2, 16)],
            "{tag}: unexpected TLSDESC GOT addresses or module TLS block addends"
        );

        // 4. Verify emitted machine code in `.text` points to exact TLSDESC GOT slots & has NO Local-Exec!
        let text = shdrs.iter().find(|s| s.name == ".text").expect("missing .text");
        let code = &so_cpu[text.sh_offset as usize..text.sh_offset as usize + text.sh_size as usize];

        match cfg.arch {
            ElfArch::Aarch64 => {
                let words: Vec<u32> = code.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
                // Must NEVER contain `mrs x0, tpidr_el0` (Local-Exec)!
                assert!(!words.contains(&0xD53B_D040), "AArch64 .so emitted Local-Exec `mrs x0, tpidr_el0`!");

                // Decode every TLSDESC sequence:
                // adrp x0, pg; ldr x1, [x0, #lo12]; add x0, x0, #lo12; blr x1; mrs x1, tpidr_el0; add x0, x1, x0
                let mut found_targets = Vec::new();
                for i in 0..words.len().saturating_sub(5) {
                    if words[i + 3] == 0xD63F_0020 // blr x1
                        && words[i + 4] == 0xD53B_D041 // mrs x1, tpidr_el0
                        && words[i + 5] == 0x8B00_0020 // add x0, x1, x0
                    {
                        let pc = text.sh_addr + 4 * i as u64;
                        let pg = decode_adrp(words[i], pc).expect("word 0 must be ADRP x0");
                        assert_eq!(words[i] & 31, 0, "ADRP must target x0");
                        let ldr = words[i + 1];
                        assert_eq!(ldr & 0xFFC0_03FF, 0xF940_0001, "word 1 must be `ldr x1, [x0, #lo12]`");
                        let ldr_off = (((ldr >> 10) & 0xFFF) as u64) << 3;
                        let add = words[i + 2];
                        assert_eq!(add & 0xFFC0_03FF, 0x9100_0000, "word 2 must be `add x0, x0, #lo12`");
                        let add_off = ((add >> 10) & 0xFFF) as u64;
                        assert_eq!(ldr_off, add_off, "ldr and add lo12 offsets must match");
                        found_targets.push(pg + add_off);
                    }
                }
                // tls_read_sum accesses tlv0, tlv0 (reused!), tlv1, tlv2
                assert_eq!(
                    found_targets,
                    vec![desc0, desc0, desc1, desc2],
                    "AArch64 .so TLSDESC call targets mismatch"
                );
            }
            ElfArch::X86_64 => {
                // Must NEVER contain `mov rax, qword ptr fs:[0]` (Local-Exec: 64 48 8B 04 25 00 00 00 00)!
                let le_pat = [0x64u8, 0x48, 0x8B, 0x04, 0x25, 0, 0, 0, 0];
                assert!(
                    !code.windows(le_pat.len()).any(|w| w == le_pat),
                    "x86_64 .so emitted Local-Exec `mov rax, fs:[0]`!"
                );

                // Decode every GNU2 TLSDESC sequence:
                // 48 8D 05 <rel32> (lea rax, [rip+rel32]) | FF 10 (call [rax]) | 64 48 03 04 25 00 00 00 00 (add rax, fs:[0])
                let tail = [0xFFu8, 0x10, 0x64, 0x48, 0x03, 0x04, 0x25, 0, 0, 0, 0];
                let mut found_targets = Vec::new();
                for i in 0..code.len().saturating_sub(7 + tail.len() - 1) {
                    if code[i..i + 3] == [0x48, 0x8D, 0x05] && code[i + 7..i + 7 + tail.len()] == tail {
                        let rel32 = i32::from_le_bytes(code[i + 3..i + 7].try_into().unwrap()) as i64;
                        let target = (text.sh_addr + i as u64 + 7).wrapping_add_signed(rel32);
                        found_targets.push(target);
                    }
                }
                assert_eq!(
                    found_targets,
                    vec![desc0, desc0, desc1, desc2],
                    "x86_64 .so TLSDESC call targets mismatch"
                );
            }
        }

        if let Some(dis) = disassemble(&so_cpu, tag) {
            assert!(!dis.contains("<unknown>") && !dis.contains("(bad)"), "{tag} bad insn:\n{dis}");
            if cfg.arch == ElfArch::Aarch64 {
                assert!(dis.contains("blr\tx1"), "{tag} missing `blr x1`:\n{dis}");
                assert!(dis.contains("mrs\tx1, TPIDR_EL0"), "{tag} missing `mrs x1, TPIDR_EL0`:\n{dis}");
                assert!(!dis.contains("mrs\tx0, TPIDR_EL0"), "{tag} leaked Local-Exec `mrs x0`:\n{dis}");
            } else {
                assert!(dis.contains("callq\t*(%rax)"), "{tag} missing `callq *(%rax)`:\n{dis}");
                assert!(dis.contains("addq\t%fs:0x0, %rax"), "{tag} missing `addq %fs:0x0, %rax`:\n{dis}");
                assert!(!dis.contains("movq\t%fs:0x0, %rax"), "{tag} leaked Local-Exec `movq %fs:0x0`:\n{dis}");
            }
        }
        if let Some(tool) = find_llvm_tool("llvm-readobj") {
            let path = std::env::temp_dir().join(format!("concorde_elf_tls_ro_{tag}_{}.so", std::process::id()));
            std::fs::write(&path, &so_cpu).unwrap();
            let out = std::process::Command::new(tool).args(["--relocations", "--dynamic-table", path.to_str().unwrap()]).output().unwrap();
            let _ = std::fs::remove_file(&path);
            assert!(out.status.success(), "llvm-readobj failed: {}", String::from_utf8_lossy(&out.stderr));
            let ro = String::from_utf8_lossy(&out.stdout);
            let want_name = if cfg.arch == ElfArch::Aarch64 { "R_AARCH64_TLSDESC" } else { "R_X86_64_TLSDESC" };
            assert_eq!(ro.matches(want_name).count(), 3, "{tag}: expected 3 {want_name} in llvm-readobj:\n{ro}");
        }
    }
}

#[test]
fn shared_lib_tbss_only_tlsdesc_and_dead_strip_false() {
    let mut ctx = MetalContext::empty().expect("MetalContext");
    let mut m = ModuleBuf::new(&ctx, Caps { ops: 64, funcs: 4, blocks: 4 }).unwrap();
    let t0 = m.add_tlv(None, 8, 8); // .tbss off 0
    let t1 = m.add_tlv(None, 8, 8); // .tbss off 8
    let f = m.declare_func();
    {
        let mut b = FuncBuilder::new(&mut m, f, 0);
        let _ = b.block();
        let p0 = b.tls_addr(t0);
        let p1 = b.tls_addr(t1);
        let v0 = b.slot(TY_I64);
        let v1 = b.slot(TY_I64);
        b.load(TY_I64, v0, p0, 0);
        b.load(TY_I64, v1, p1, 0);
        let s = b.bin_new(OP_ADD, TY_I64, v0, v1);
        b.ret_val(TY_I64, s);
        b.finish();
    }
    m.exports.push(("tbss_sum".to_string(), f.0));

    for mut cfg in [ElfConfig::AARCH64_LINUX_CDYLIB, ElfConfig::X86_64_LINUX_CDYLIB] {
        cfg.dead_strip = false;
        let (so_cpu, _) = compile_bytes(&mut m, cfg).expect("tbss-only .so cpu");
        if cfg.arch == ElfArch::X86_64 {
            let (so_gpu, _) = compile_bytes_gpu(&mut m, cfg, Some(&mut ctx)).expect("tbss-only .so gpu");
            assert_eq!(so_gpu, so_cpu);
        }
        let phdrs = parse_phdrs(&so_cpu);
        let pt_tls = phdrs.iter().find(|p| p.p_type == PT_TLS).expect("missing PT_TLS");
        assert_eq!(pt_tls.p_filesz, 0);
        assert_eq!(pt_tls.p_memsz, 16);
        let (relas, dt_relasz, dt_relacount) = parse_dynamic_relas(&so_cpu, &phdrs);
        assert_eq!(dt_relacount, None, "DT_RELACOUNT must be omitted when n_relative == 0");
        assert_eq!(dt_relasz, Some(2 * 24));
        assert_eq!(relas.len(), 2);
        let want_type = if cfg.arch == ElfArch::Aarch64 { R_AARCH64_TLSDESC } else { R_X86_64_TLSDESC };
        assert_eq!(relas[0].r_type, want_type);
        assert_eq!(relas[0].r_sym, 0);
        assert_eq!(relas[0].r_addend, 0);
        assert_eq!(relas[1].r_type, want_type);
        assert_eq!(relas[1].r_sym, 0);
        assert_eq!(relas[1].r_addend, 8);
    }
}

#[test]
fn executables_retain_local_exec_tls_unchanged() {
    let mut ctx = MetalContext::empty().expect("MetalContext");
    let mut m = build_tls_module(&ctx);

    // `op_bound` for OP_TLSADDR sub 0..=2 remains 5 words (zero executable bound/LSDA drift), sub 3 is 7 words.
    for sub in 0..=2u16 {
        assert_eq!(op_bound(&Op { code: OP_TLSADDR, ty: TY_PTR, flags: sub, d: 0, a: 0, b: 0 }), 5);
    }
    assert_eq!(op_bound(&Op { code: OP_TLSADDR, ty: TY_PTR, flags: 3, d: 0, a: 0, b: 0 }), 7);

    for (cfg, tag) in [
        (ElfConfig::AARCH64_LINUX_GNU, "a64_gnu"),
        (ElfConfig::AARCH64_LINUX_MUSL, "a64_musl"),
        (ElfConfig::AARCH64_NONE, "a64_none"),
        (ElfConfig::X86_64_LINUX_GNU, "x86_gnu"),
        (ElfConfig::X86_64_LINUX_MUSL, "x86_musl"),
    ] {
        let (exe_cpu, _) = compile_bytes(&mut m, cfg).expect("compile exe cpu");
        if cfg.arch == ElfArch::X86_64 {
            let (exe_gpu, _) = compile_bytes_gpu(&mut m, cfg, Some(&mut ctx)).expect("compile exe gpu");
            assert_eq!(exe_gpu, exe_cpu, "{tag}: x86_64 exe GPU != CPU");
        }

        let phdrs = parse_phdrs(&exe_cpu);
        let shdrs = parse_shdrs(&exe_cpu);
        assert!(phdrs.iter().any(|p| p.p_type == PT_TLS), "{tag}: missing PT_TLS");

        // Dynamic executables must emit ZERO R_*_TLSDESC relocations.
        if phdrs.iter().any(|p| p.p_type == PT_DYNAMIC) {
            let (relas, _, _) = parse_dynamic_relas(&exe_cpu, &phdrs);
            assert!(
                !relas.iter().any(|r| r.r_type == R_AARCH64_TLSDESC || r.r_type == R_X86_64_TLSDESC),
                "{tag}: executable must not emit TLSDESC relocs"
            );
        }

        let text = shdrs.iter().find(|s| s.name == ".text").expect("missing .text");
        let code = &exe_cpu[text.sh_offset as usize..text.sh_offset as usize + text.sh_size as usize];
        match cfg.arch {
            ElfArch::Aarch64 => {
                let words: Vec<u32> = code.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
                assert!(words.contains(&0xD53B_D040), "{tag}: missing Local-Exec `mrs x0, tpidr_el0`");
                assert!(!words.contains(&0xD53B_D041), "{tag}: unexpected TLSDESC `mrs x1, tpidr_el0`");
            }
            ElfArch::X86_64 => {
                let le_pat = [0x64u8, 0x48, 0x8B, 0x04, 0x25, 0, 0, 0, 0];
                let td_pat = [0x64u8, 0x48, 0x03, 0x04, 0x25, 0, 0, 0, 0];
                assert!(code.windows(le_pat.len()).any(|w| w == le_pat), "{tag}: missing Local-Exec `mov rax, fs:[0]`");
                assert!(!code.windows(td_pat.len()).any(|w| w == td_pat), "{tag}: unexpected TLSDESC `add rax, fs:[0]`");
            }
        }
    }
}

#[test]
fn arm64_and_x86_tlsdesc_sub3_gpu_cpu_twin_and_regcache() {
    let mut ctx = MetalContext::empty().expect("MetalContext");

    // 1. AArch64 GPU == CPU byte-identical for OP_TLSADDR sub 3 (with and without register-cache `fd` tag).
    {
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 64, funcs: 4, blocks: 4 }).unwrap();
        let _imp0 = m.import("_dummy0");
        let _imp1 = m.import("_dummy1");
        let f = m.declare_func();
        {
            let mut b = FuncBuilder::new(&mut m, f, 0);
            let _ = b.block();
            let s0 = b.slot(TY_PTR);
            let s1 = b.slot(TY_PTR);
            b.op(OP_TLSADDR, TY_PTR, 3, s0, 0, 0);
            // Tag `fd = 1` (cache reg x12) to verify register-cache mirroring works with sub 3 on both CPU & GPU.
            b.op(OP_TLSADDR, TY_PTR, 3 | (1 << FLAG_FD_SHIFT), s1, 1, 0);
            b.ret_val(TY_I64, s0);
            b.finish();
        }
        m.entry_func = f.0;

        let tmp = std::env::temp_dir().join(format!("concorde_tlsdesc_sub3_gpu_{}.bin", std::process::id()));
        let ident = tmp.file_name().unwrap().to_str().unwrap();
        let cpu = CpuBackend::new();
        let (img_cpu, _) = cpu.compile_bytes(&m, ident).expect("arm64 cpu");
        let (gpu, _) = Backend::new(&mut ctx, None).expect("arm64 gpu");
        gpu.compile(&ctx, &m, tmp.to_str().unwrap(), false).expect("arm64 gpu emit");
        let gpu_bytes = std::fs::read(&tmp).unwrap();
        let _ = std::fs::remove_file(&tmp);
        assert_eq!(gpu_bytes, img_cpu.bytes(), "AArch64 OP_TLSADDR sub 3 GPU != CPU!");
    }

    // 2. x86_64 `.so` with register-cache `fd` tag (`r8`) on `OP_TLSADDR` -> GPU == CPU and preserves r8 mirror.
    {
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 64, funcs: 4, blocks: 4 }).unwrap();
        let tlv0 = m.add_tlv(Some(&42u64.to_le_bytes()), 8, 8);
        let f = m.declare_func();
        {
            let mut b = FuncBuilder::new(&mut m, f, 0);
            let _ = b.block();
            let s0 = b.slot(TY_PTR);
            b.op(OP_TLSADDR, TY_PTR, 1 << FLAG_FD_SHIFT, s0, tlv0, 0);
            b.ret_val(TY_I64, s0);
            b.finish();
        }
        m.exports.push(("tls_cached".to_string(), f.0));

        let (so_cpu, _) = compile_bytes(&mut m, ElfConfig::X86_64_LINUX_CDYLIB).expect("x86 regcache cpu");
        let (so_gpu, _) =
            compile_bytes_gpu(&mut m, ElfConfig::X86_64_LINUX_CDYLIB, Some(&mut ctx)).expect("x86 regcache gpu");
        assert_eq!(so_gpu, so_cpu, "x86_64 .so TLSDESC + regcache GPU != CPU!");
    }
}

#[test]
fn empty_text_shared_lib_pt_load_segments_do_not_overlap() {
    let ctx = MetalContext::empty().expect("MetalContext");
    for (cfg, tag) in [
        (ElfConfig::AARCH64_LINUX_CDYLIB, "a64_empty_text"),
        (ElfConfig::X86_64_LINUX_CDYLIB, "x86_empty_text"),
    ] {
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 8, funcs: 2, blocks: 2 }).unwrap();
        let off = m.add_data(&0xDEAD_BEEF_CAFE_BABEu64.to_le_bytes(), 8);
        m.data_exports.push(("exported_const".to_string(), off));

        let (so, _) = compile_bytes(&mut m, cfg).expect("compile data-only .so");
        let loads: Vec<Phdr> = parse_phdrs(&so).into_iter().filter(|p| p.p_type == PT_LOAD).collect();
        assert_eq!(loads.len(), 3, "{tag}: expected 3 PT_LOAD segments");

        // Strictly ascending, non-overlapping vaddr & file offset ranges (including RX with p_memsz = max(0, 4)).
        for w in loads.windows(2) {
            assert!(
                w[0].p_vaddr + w[0].p_memsz <= w[1].p_vaddr,
                "{tag}: overlapping PT_LOAD vaddrs: [{:#x}..{:#x}) vs [{:#x}..{:#x})",
                w[0].p_vaddr,
                w[0].p_vaddr + w[0].p_memsz,
                w[1].p_vaddr,
                w[1].p_vaddr + w[1].p_memsz
            );
            assert!(
                w[0].p_offset + w[0].p_filesz <= w[1].p_offset,
                "{tag}: overlapping PT_LOAD file ranges: [{:#x}..{:#x}) vs [{:#x}..{:#x})",
                w[0].p_offset,
                w[0].p_offset + w[0].p_filesz,
                w[1].p_offset,
                w[1].p_offset + w[1].p_filesz
            );
            assert_eq!(w[0].p_flags & 7, w[0].p_flags);
        }
    }
}
