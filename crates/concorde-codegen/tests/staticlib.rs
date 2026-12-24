//! Regression tests for Mach-O and ELF64 `staticlib` (`.a` wrapping `MH_OBJECT` / `ET_REL`) writers:
//! - ARM64 far `OP_CALL`/`OP_TAILCALL` (`sub == 1`) `ADRP`+`ADD` relocation pairs (and x86_64 confirmation)
//! - ELF64 `ET_REL` TLS (`.tdata`, `.tbss`, `.rela.tdata`, `STT_TLS`, TLSDESC relocations & `lld` relaxation)
//! - Live-only data & `tdata` relocations via `collect_live_relocs` (no relocs to dead-stripped functions/items)
//! - Mach-O ARM64 `ARM64_RELOC_ADDEND` signed 24-bit overflow returns `CompileError::Other`

mod common;

use std::process::Command;

use common::{llvm_tool, run_tool};
use concorde_codegen::builder::FuncBuilder;
use concorde_codegen::cpu::CompileError;
use concorde_codegen::elf::ElfConfig;
use concorde_codegen::ir::{Caps, ModuleBuf, NativeFn, NativeReloc, NativeUnwind, RelocTarget};
use concorde_codegen::libout::{
    compile_elf_staticlib_bytes, compile_macho_arm64_staticlib_collect, compile_macho_x86_staticlib_bytes,
};
use concorde_codegen::opcodes::*;
use concorde_codegen::strip::Funcs;
use concorde_gpu::MetalContext;

/// Extract a named object member (e.g. `"concorde.o"`) from a GNU or BSD `ar` archive.
fn extract_ar_member(ar: &[u8], target: &str) -> Vec<u8> {
    assert!(ar.starts_with(b"!<arch>\n"), "not an ar archive");
    let mut pos = 8usize;
    while pos + 60 <= ar.len() {
        let hdr = &ar[pos..pos + 60];
        assert_eq!(&hdr[58..60], b"`\n", "bad ar member header at {pos}");
        let raw_name = std::str::from_utf8(&hdr[0..16]).unwrap().trim_end();
        let size: usize = std::str::from_utf8(&hdr[48..58]).unwrap().trim().parse().unwrap();
        let data_start = pos + 60;
        let data_end = data_start + size;
        assert!(data_end <= ar.len(), "ar member truncated");
        let (name, payload) = if let Some(rest) = raw_name.strip_prefix("#1/") {
            let nlen: usize = rest.trim().parse().unwrap();
            let n = std::str::from_utf8(&ar[data_start..data_start + nlen])
                .unwrap()
                .trim_end_matches('\0');
            (n, &ar[data_start + nlen..data_end])
        } else {
            (raw_name.trim_end_matches('/'), &ar[data_start..data_end])
        };
        if name == target {
            return payload.to_vec();
        }
        pos = data_end + (data_end & 1);
    }
    panic!("archive member `{target}` not found");
}

struct ElfSec {
    name: String,
    sh_type: u32,
    flags: u64,
    offset: u64,
    size: u64,
    link: u32,
    info: u32,
}

struct ElfSymRec {
    name: String,
    bind: u8,
    sym_type: u8,
    shndx: u16,
    value: u64,
    size: u64,
}

struct ElfRelaRec {
    offset: u64,
    sym: u32,
    rtype: u32,
    addend: i64,
}

struct ParsedElf {
    secs: Vec<ElfSec>,
    syms: Vec<ElfSymRec>,
    symtab_first_global: u32,
}

fn rd_u16(b: &[u8], o: usize) -> u16 {
    u16::from_le_bytes(b[o..o + 2].try_into().unwrap())
}
fn rd_u32(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes(b[o..o + 4].try_into().unwrap())
}
fn rd_i32(b: &[u8], o: usize) -> i32 {
    i32::from_le_bytes(b[o..o + 4].try_into().unwrap())
}
fn rd_u64(b: &[u8], o: usize) -> u64 {
    u64::from_le_bytes(b[o..o + 8].try_into().unwrap())
}
fn rd_i64(b: &[u8], o: usize) -> i64 {
    i64::from_le_bytes(b[o..o + 8].try_into().unwrap())
}
fn cstr_at(tab: &[u8], off: usize) -> String {
    let end = tab[off..].iter().position(|&c| c == 0).unwrap_or(tab.len() - off);
    String::from_utf8_lossy(&tab[off..off + end]).into_owned()
}

fn parse_elf(obj: &[u8]) -> ParsedElf {
    assert_eq!(&obj[0..4], b"\x7FELF");
    assert_eq!(rd_u16(obj, 16), 1, "expected ET_REL");
    let shoff = rd_u64(obj, 40) as usize;
    let shnum = rd_u16(obj, 60) as usize;
    let shstrndx = rd_u16(obj, 62) as usize;
    let shstr_hdr = shoff + shstrndx * 64;
    let shstr_off = rd_u64(obj, shstr_hdr + 24) as usize;
    let shstr_sz = rd_u64(obj, shstr_hdr + 32) as usize;
    let shstr = &obj[shstr_off..shstr_off + shstr_sz];

    let mut secs = Vec::with_capacity(shnum);
    for i in 0..shnum {
        let h = shoff + i * 64;
        secs.push(ElfSec {
            name: cstr_at(shstr, rd_u32(obj, h) as usize),
            sh_type: rd_u32(obj, h + 4),
            flags: rd_u64(obj, h + 8),
            offset: rd_u64(obj, h + 24),
            size: rd_u64(obj, h + 32),
            link: rd_u32(obj, h + 40),
            info: rd_u32(obj, h + 44),
        });
    }

    let symtab = secs.iter().find(|s| s.sh_type == 2).expect(".symtab missing");
    let symtab_first_global = symtab.info;
    let strtab_sec = &secs[symtab.link as usize];
    let strtab = &obj[strtab_sec.offset as usize..(strtab_sec.offset + strtab_sec.size) as usize];
    let n_syms = (symtab.size / 24) as usize;
    let mut syms = Vec::with_capacity(n_syms);
    for i in 0..n_syms {
        let at = symtab.offset as usize + i * 24;
        let info = obj[at + 4];
        syms.push(ElfSymRec {
            name: cstr_at(strtab, rd_u32(obj, at) as usize),
            bind: info >> 4,
            sym_type: info & 0xF,
            shndx: rd_u16(obj, at + 6),
            value: rd_u64(obj, at + 8),
            size: rd_u64(obj, at + 16),
        });
    }
    ParsedElf { secs, syms, symtab_first_global }
}

impl ParsedElf {
    fn sec_idx(&self, name: &str) -> Option<usize> {
        self.secs.iter().position(|s| s.name == name)
    }
    fn relas(&self, obj: &[u8], name: &str) -> Vec<ElfRelaRec> {
        let sec = self.secs.iter().find(|s| s.name == name).unwrap_or_else(|| panic!("missing section {name}"));
        assert_eq!(sec.sh_type, 4, "{name} not SHT_RELA");
        let n = (sec.size / 24) as usize;
        (0..n)
            .map(|i| {
                let at = sec.offset as usize + i * 24;
                let info = rd_u64(obj, at + 8);
                ElfRelaRec {
                    offset: rd_u64(obj, at),
                    sym: (info >> 32) as u32,
                    rtype: (info & 0xFFFF_FFFF) as u32,
                    addend: rd_i64(obj, at + 16),
                }
            })
            .collect()
    }
}

struct MachoReloc {
    addr: i32,
    sym: u32,
    pcrel: bool,
    length: u32,
    r_extern: bool,
    rtype: u32,
}

struct MachoSec {
    name: String,
    relocs: Vec<MachoReloc>,
}

fn parse_macho_sections(obj: &[u8]) -> Vec<MachoSec> {
    assert_eq!(rd_u32(obj, 0), 0xFEED_FACF, "expected MH_MAGIC_64");
    assert_eq!(rd_u32(obj, 12), 1, "expected MH_OBJECT");
    let ncmds = rd_u32(obj, 16) as usize;
    let mut off = 32usize;
    let mut out = Vec::new();
    for _ in 0..ncmds {
        let cmd = rd_u32(obj, off);
        let cmdsize = rd_u32(obj, off + 4) as usize;
        if cmd == 0x19 {
            // LC_SEGMENT_64
            let nsects = rd_u32(obj, off + 64) as usize;
            for s in 0..nsects {
                let sh = off + 72 + s * 80;
                let name = cstr_at(&obj[sh..sh + 16], 0);
                let reloff = rd_u32(obj, sh + 56) as usize;
                let nreloc = rd_u32(obj, sh + 60) as usize;
                let mut relocs = Vec::with_capacity(nreloc);
                for r in 0..nreloc {
                    let at = reloff + r * 8;
                    let addr = rd_i32(obj, at);
                    let info = rd_u32(obj, at + 4);
                    relocs.push(MachoReloc {
                        addr,
                        sym: info & 0x00FF_FFFF,
                        pcrel: ((info >> 24) & 1) != 0,
                        length: (info >> 25) & 3,
                        r_extern: ((info >> 27) & 1) != 0,
                        rtype: (info >> 28) & 0xF,
                    });
                }
                out.push(MachoSec { name, relocs });
            }
        }
        off += cmdsize;
    }
    out
}

fn lld_link_elf(ar_path: &std::path::Path, out_path: &std::path::Path, extra_args: &[&str]) {
    let lld = llvm_tool("rust-lld");
    let st = Command::new(&lld)
        .args(["-flavor", "gnu"])
        .args(extra_args)
        .arg("--whole-archive")
        .arg(ar_path)
        .arg("--no-whole-archive")
        .arg("-o")
        .arg(out_path)
        .output()
        .unwrap_or_else(|e| panic!("failed to run {}: {e}", lld.display()));
    assert!(
        st.status.success(),
        "rust-lld {:?} failed:\nstdout:\n{}\nstderr:\n{}",
        extra_args,
        String::from_utf8_lossy(&st.stdout),
        String::from_utf8_lossy(&st.stderr),
    );
}

#[test]
fn elf_staticlib_far_tailcall_and_dead_strip_both_arches() {
    let ctx = MetalContext::empty().expect("MetalContext");
    let mut m = ModuleBuf::new(&ctx, Caps { ops: 512, funcs: 8, blocks: 16 }).unwrap();

    let f_dead = m.declare_func();
    let f_target = m.declare_func();
    let f_mid = m.declare_func();
    let f_entry = m.declare_func();

    let live_item = m.add_data(&[0u8; 8], 8);
    let dead_item = m.add_data(&[0u8; 8], 8);
    m.data_items = vec![(live_item, 8), (dead_item, 8)];
    m.add_reloc(live_item, RelocTarget::Func(f_mid), 0);
    // Dead item is the ONLY reference to `f_dead` -> both must be pruned!
    m.add_reloc(dead_item, RelocTarget::Func(f_dead), 0);

    // Dead function (must be stripped).
    {
        let mut b = FuncBuilder::new(&mut m, f_dead, 0);
        let _ = b.block();
        let bad = b.konst_new(TY_I64, 0xDEAD);
        b.ret_val(TY_I64, bad);
        b.finish();
    }
    // Target: `x + 41`
    {
        let mut b = FuncBuilder::new(&mut m, f_target, 0);
        let _ = b.block();
        let x = b.param(TY_I64, 0);
        let c = b.konst_new(TY_I64, 41);
        let s = b.bin_new(OP_ADD, TY_I64, x, c);
        b.ret_val(TY_I64, s);
        b.finish();
    }
    // Mid: far direct `OP_CALL` (sub == 1) to `f_target(x + 1)`
    {
        let mut b = FuncBuilder::new(&mut m, f_mid, 0);
        let _ = b.block();
        let x = b.param(TY_I64, 0);
        let one = b.konst_new(TY_I64, 1);
        let xp1 = b.bin_new(OP_ADD, TY_I64, x, one);
        let r = b.call(f_target, &[(TY_I64, xp1)], Some(TY_I64)).unwrap();
        b.ret_val(TY_I64, r);
        b.finish();
    }
    // Entry: touches `live_item`, calls `f_mid`, then performs a far `OP_TAILCALL` (`sub == 1`) to `f_target`.
    {
        let mut b = FuncBuilder::new(&mut m, f_entry, 0);
        let _ = b.block();
        let x = b.param(TY_I64, 0);
        let p = b.slot(TY_PTR);
        b.global_addr(p, false, live_item);
        let fptr = b.slot(TY_PTR);
        b.load(TY_PTR, fptr, p, 0);
        let v = b.call_ind(fptr, &[(TY_I64, x)], Some(TY_I64)).unwrap();
        b.tail_call(f_target, &[(TY_I64, v)]);
        b.finish();
    }

    // Force `sub == 1` (far call & far tailcall) on every `OP_CALL` and `OP_TAILCALL`.
    let n_ops = m.n_ops;
    for op in &mut m.ops.as_mut_slice()[..n_ops] {
        if matches!(op.code, OP_CALL | OP_TAILCALL) {
            op.flags = (op.flags & !7) | 1;
        }
    }
    m.entry_func = u32::MAX;
    m.add_export("entry_fn", f_entry);

    let dir = std::env::temp_dir().join(format!("concorde_staticlib_far_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    for (cfg, tag, abs64_rt) in [
        (ElfConfig { dead_strip: true, ..ElfConfig::AARCH64_LINUX_GNU }, "a64", 257u32),
        (ElfConfig { dead_strip: true, ..ElfConfig::X86_64_LINUX_GNU }, "x86", 1u32),
    ] {
        let (ar, _) = compile_elf_staticlib_bytes(&mut m, cfg).expect("compile ELF staticlib");
        let obj = extract_ar_member(&ar, "concorde.o");
        let elf = parse_elf(&obj);

        // No TLS sections when no TLVs exist.
        assert!(elf.sec_idx(".tdata").is_none(), "{tag}: unexpected .tdata");
        assert!(elf.sec_idx(".tbss").is_none(), "{tag}: unexpected .tbss");

        // `.rela.data` must have ONLY the live item's reloc (dead_item -> f_dead must be pruned!).
        let rela_data = elf.relas(&obj, ".rela.data");
        assert_eq!(rela_data.len(), 1, "{tag}: expected exactly 1 live data reloc, got {}", rela_data.len());
        assert_eq!(rela_data[0].offset, live_item as u64);
        assert_eq!(rela_data[0].rtype, abs64_rt);
        assert_eq!(rela_data[0].sym, 1, "{tag}: live_item reloc must target .text section sym");

        let rela_text = elf.relas(&obj, ".rela.text");
        if tag == "a64" {
            let text_sec = &elf.secs[elf.sec_idx(".text").unwrap()];
            let text = &obj[text_sec.offset as usize..(text_sec.offset + text_sec.size) as usize];

            // Expect TWO pairs of (275, 277) targeting SYM_TEXT (1): one for OP_CALL sub==1 and one for OP_TAILCALL sub==1.
            let text_pairs: Vec<_> = rela_text
                .windows(2)
                .filter(|w| w[0].sym == 1 && w[1].sym == 1 && w[0].rtype == 275 && w[1].rtype == 277)
                .collect();
            assert_eq!(
                text_pairs.len(),
                2,
                "a64: expected 2 SYM_TEXT ADRP+ADD pairs (far call + far tailcall), got {}",
                text_pairs.len()
            );

            let mut saw_blr = false;
            let mut saw_br_tail = false;
            for pair in text_pairs {
                assert_eq!(pair[1].offset, pair[0].offset + 4);
                assert_eq!(pair[0].addend, pair[1].addend, "adrp and add addends must match");
                let o = pair[0].offset as usize;
                let w_adrp = rd_u32(text, o);
                let w_add = rd_u32(text, o + 4);
                let w_branch = rd_u32(text, o + 8);
                assert_eq!(w_adrp & 0x9F00_0000, 0x9000_0000, "expected ADRP at {o:#x}, got {w_adrp:#x}");
                assert_eq!(w_adrp & 0x60FF_FFE0, 0, "ADRP immediate must be cleared");
                assert_eq!(w_add & 0xFFC0_0000, 0x9100_0000, "expected ADD at {:#x}, got {w_add:#x}", o + 4);
                assert_eq!(w_add & 0x003F_FC00, 0, "ADD imm12 must be cleared");
                if w_branch == 0xD63F_0200 {
                    // `blr x16` (OP_CALL sub == 1)
                    saw_blr = true;
                } else if w_branch == 0xD61F_0200 {
                    // `br x16` (OP_TAILCALL sub == 1), preceded by `mov sp, x29; ldp x29, x30, [sp], #16`
                    assert!(o >= 8, "tailcall adrp must follow 8-byte epilogue");
                    assert_eq!(rd_u32(text, o - 8), 0x9100_03BF, "expected `mov sp, x29` before far tailcall");
                    assert_eq!(rd_u32(text, o - 4), 0xA8C1_7BFD, "expected `ldp x29, x30, [sp], #16` before far tailcall");
                    saw_br_tail = true;
                } else {
                    panic!("unexpected branch after ADRP+ADD at {:#x}: {w_branch:#x}", o + 8);
                }
            }
            assert!(saw_blr && saw_br_tail, "missing far call ({saw_blr}) or far tailcall ({saw_br_tail})");
        } else {
            // x86_64: direct `call rel32` and `jmp rel32` are resolved within `.text`; only `live_item` global_addr needs a text reloc.
            assert_eq!(rela_text.len(), 1, "x86: expected only OP_GLOBALADDR reloc in .rela.text");
            assert_eq!(rela_text[0].rtype, 2, "x86: expected R_X86_64_PC32");
            assert_eq!(rela_text[0].sym, 3, "x86: expected SYM_DATA");
        }

        // Verify with llvm-objdump AND link cleanly with `rust-lld -flavor gnu -shared`!
        let obj_path = dir.join(format!("far_{tag}.o"));
        let ar_path = dir.join(format!("libfar_{tag}.a"));
        let so_path = dir.join(format!("libfar_{tag}.so"));
        std::fs::write(&obj_path, &obj).unwrap();
        std::fs::write(&ar_path, &ar).unwrap();
        let dis = run_tool("llvm-objdump", &["-d", "-r"], &obj_path);
        assert!(!dis.contains("<unknown>") && !dis.contains("(bad)"), "{tag} bad disasm:\n{dis}");
        lld_link_elf(&ar_path, &so_path, &["-shared"]);
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn macho_staticlib_far_tailcall_tlvs_dead_strip_and_live_link() {
    let ctx = MetalContext::empty().expect("MetalContext");
    let mut m = ModuleBuf::new(&ctx, Caps { ops: 1024, funcs: 8, blocks: 16 }).unwrap();

    let f_dead = m.declare_func();
    let f_dead_tlv = m.declare_func();
    let f_add10 = m.declare_func();
    let f_target = m.declare_func();
    let f_entry = m.declare_func();

    let live_item = m.add_data(&[0u8; 8], 8);
    let dead_item = m.add_data(&[0u8; 8], 8);
    m.data_items = vec![(live_item, 8), (dead_item, 8)];
    m.add_reloc(live_item, RelocTarget::Func(f_add10), 0);
    m.add_reloc(dead_item, RelocTarget::Func(f_dead), 0);

    // TLVs: tlv0 = init 7, tlv1 = init fnptr(f_add10), tlv2 = tbss (0), tlv_dead = init fnptr(f_dead_tlv)
    let tlv0 = m.add_tlv(Some(&7u64.to_le_bytes()), 8, 8);
    let tlv1 = m.add_tlv(Some(&[0u8; 8]), 8, 8);
    let tlv1_off = m.tlvs[tlv1 as usize].off;
    m.add_tdata_reloc(tlv1_off, RelocTarget::Func(f_add10), 0);
    let tlv2 = m.add_tlv(None, 8, 8);
    let tlv_dead = m.add_tlv(Some(&[0u8; 8]), 8, 8);
    let tlv_dead_off = m.tlvs[tlv_dead as usize].off;
    m.add_tdata_reloc(tlv_dead_off, RelocTarget::Func(f_dead_tlv), 0);

    for (f, val) in [(f_dead, 0xBAD1u64), (f_dead_tlv, 0xBAD2u64)] {
        let mut b = FuncBuilder::new(&mut m, f, 0);
        let _ = b.block();
        let c = b.konst_new(TY_I64, val);
        b.ret_val(TY_I64, c);
        b.finish();
    }
    // f_add10(x) = x + 10
    {
        let mut b = FuncBuilder::new(&mut m, f_add10, 0);
        let _ = b.block();
        let x = b.param(TY_I64, 0);
        let ten = b.konst_new(TY_I64, 10);
        let r = b.bin_new(OP_ADD, TY_I64, x, ten);
        b.ret_val(TY_I64, r);
        b.finish();
    }
    // f_target(x) = x * 2
    {
        let mut b = FuncBuilder::new(&mut m, f_target, 0);
        let _ = b.block();
        let x = b.param(TY_I64, 0);
        let two = b.konst_new(TY_I64, 2);
        let r = b.bin_new(OP_MUL, TY_I64, x, two);
        b.ret_val(TY_I64, r);
        b.finish();
    }
    // f_entry(x): reads tlv0 (=7), calls *tlv1(x) (=x+10), increments & reads tlv2 (0,1,..),
    // reads *live_item(0) (=10), then far-tailcalls f_target(sum).
    {
        let mut b = FuncBuilder::new(&mut m, f_entry, 0);
        let _ = b.block();
        let x = b.param(TY_I64, 0);
        let p0 = b.tls_addr(tlv0);
        let v0 = b.slot(TY_I64);
        b.load(TY_I64, v0, p0, 0);
        let p1 = b.tls_addr(tlv1);
        let fp1 = b.slot(TY_PTR);
        b.load(TY_PTR, fp1, p1, 0);
        let r1 = b.call_ind(fp1, &[(TY_I64, x)], Some(TY_I64)).unwrap();
        let p2 = b.tls_addr(tlv2);
        let v2 = b.slot(TY_I64);
        b.load(TY_I64, v2, p2, 0);
        let one = b.konst_new(TY_I64, 1);
        let v2n = b.bin_new(OP_ADD, TY_I64, v2, one);
        b.store(TY_I64, p2, v2n, 0);
        let dp = b.slot(TY_PTR);
        b.global_addr(dp, false, live_item);
        let fp2 = b.slot(TY_PTR);
        b.load(TY_PTR, fp2, dp, 0);
        let zero = b.konst_new(TY_I64, 0);
        let r2 = b.call_ind(fp2, &[(TY_I64, zero)], Some(TY_I64)).unwrap();
        let s1 = b.bin_new(OP_ADD, TY_I64, v0, r1);
        let s2 = b.bin_new(OP_ADD, TY_I64, s1, v2);
        let s3 = b.bin_new(OP_ADD, TY_I64, s2, r2);
        b.tail_call(f_target, &[(TY_I64, s3)]);
        b.finish();
    }

    // Force `sub == 1` on `OP_TAILCALL`.
    let n_ops = m.n_ops;
    for op in &mut m.ops.as_mut_slice()[..n_ops] {
        if op.code == OP_TAILCALL {
            op.flags = (op.flags & !7) | 1;
        }
    }
    m.entry_func = u32::MAX;
    m.add_export("_macho_static_entry", f_entry);

    let dir = std::env::temp_dir().join(format!("concorde_macho_static_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    // 1. ARM64 Mach-O staticlib: verify relocs + live clang link & execution!
    let a64_ar_path = dir.join("libmacho_a64.a");
    compile_macho_arm64_staticlib_collect(&m, a64_ar_path.to_str().unwrap(), true).expect("ARM64 Mach-O staticlib");
    let a64_ar = std::fs::read(&a64_ar_path).unwrap();
    let a64_obj = extract_ar_member(&a64_ar, "concorde.o");
    let a64_secs = parse_macho_sections(&a64_obj);

    let data_sec = a64_secs.iter().find(|s| s.name == "__data").expect("__data");
    assert_eq!(data_sec.relocs.len(), 1, "ARM64 __data must only have live reloc (dead_item pruned)");
    assert_eq!(data_sec.relocs[0].addr, live_item as i32);

    let tdata_sec = a64_secs.iter().find(|s| s.name == "__thread_data").expect("__thread_data");
    assert_eq!(tdata_sec.relocs.len(), 1, "ARM64 __thread_data must only have live tdata reloc (tlv_dead pruned)");
    assert_eq!(tdata_sec.relocs[0].addr, tlv1_off as i32);

    // Live link & execute on host macOS ARM64!
    let main_c = dir.join("main.c");
    let bin = dir.join("run_bin");
    std::fs::write(
        &main_c,
        r#"
#include <stdint.h>
#include <stdio.h>
extern int64_t macho_static_entry(int64_t x);
int main(void) {
    // Call 1: (7 + (5+10) + 0 + 10) * 2 = 64
    // Call 2: (7 + (8+10) + 1 + 10) * 2 = 72
    int64_t r1 = macho_static_entry(5);
    int64_t r2 = macho_static_entry(8);
    printf("%lld,%lld\n", (long long)r1, (long long)r2);
    return (r1 == 64 && r2 == 72) ? 0 : 1;
}
"#,
    )
    .unwrap();
    let lk = Command::new("/usr/bin/clang").args([&main_c, &a64_ar_path]).arg("-o").arg(&bin).output().unwrap();
    assert!(lk.status.success(), "clang link failed:\n{}", String::from_utf8_lossy(&lk.stderr));
    let run = Command::new(&bin).output().unwrap();
    assert!(run.status.success(), "run failed: stdout={} stderr={}", String::from_utf8_lossy(&run.stdout), String::from_utf8_lossy(&run.stderr));
    assert_eq!(String::from_utf8_lossy(&run.stdout).trim(), "64,72");

    // 2. x86_64 Mach-O staticlib: verify dead relocs pruned too.
    let (x86_ar, _) = compile_macho_x86_staticlib_bytes(&m, true, None).expect("x86_64 Mach-O staticlib");
    let x86_obj = extract_ar_member(&x86_ar, "concorde.o");
    let x86_secs = parse_macho_sections(&x86_obj);
    let x86_data = x86_secs.iter().find(|s| s.name == "__data").expect("x86 __data");
    assert_eq!(x86_data.relocs.len(), 1, "x86 __data must prune dead_item reloc");
    assert_eq!(x86_data.relocs[0].addr, live_item as i32);
    let x86_tdata = x86_secs.iter().find(|s| s.name == "__thread_data").expect("x86 __thread_data");
    assert_eq!(x86_tdata.relocs.len(), 1, "x86 __thread_data must prune dead tlv reloc");
    assert_eq!(x86_tdata.relocs[0].addr, tlv1_off as i32);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn macho_arm64_staticlib_large_sections_and_fn_anchors_avoid_addend_overflow() {
    let ctx = MetalContext::empty().expect("MetalContext");
    let dir = std::env::temp_dir().join(format!("concorde_addend_ovf_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    // 1. Out-of-bounds addend >= 1<<23 past the last 4 MiB chunk must still return CompileError::Other!
    {
        let mut m_ovf = ModuleBuf::new(&ctx, Caps { ops: 64, funcs: 2, blocks: 4 }).unwrap();
        m_ovf.rodata = vec![0u8; 16];
        let f = m_ovf.declare_func();
        {
            let mut b = FuncBuilder::new(&mut m_ovf, f, 0);
            let _ = b.block();
            let p = b.slot(TY_PTR);
            b.global_addr(p, true, 1 << 23);
            b.ret_val(TY_I64, p);
            b.finish();
        }
        m_ovf.entry_func = u32::MAX;
        m_ovf.add_export("_get_ro", f);
        let bad_path = dir.join("overflow.a");
        let err = compile_macho_arm64_staticlib_collect(&m_ovf, bad_path.to_str().unwrap(), false)
            .expect_err("addend >= 1<<23 past last chunk must fail instead of silently overflowing");
        match err {
            CompileError::Other(msg) => assert!(msg.contains("ARM64_RELOC_ADDEND"), "unexpected error: {msg}"),
            CompileError::Ops(ops) => panic!("expected CompileError::Other, got Ops({ops:?})"),
        }
        assert!(!bad_path.exists(), "failed output file must not be left behind");
    }

    // 2. Valid > 8 MiB `__rodata` (`0x812a6c`), > 8 MiB `__data` (`0x820010`), and `OP_FUNCADDR` to a local helper:
    // chunk anchors keep every `ARM64_RELOC_ADDEND` < 4 MiB and `OP_FUNCADDR` uses the function's atom (`add = 0`).
    let ro_off: usize = 0x812a68; // 8-byte aligned > 8 MiB (mirrors rustls-ffi `--fast` offset)
    let data_off: usize = 0x820010;
    let ro_magic: u64 = 0x1122_3344_5566_7788;
    let data_magic: u64 = 0xAABB_CCDD_EEFF_0011;
    let mut m = ModuleBuf::new(&ctx, Caps { ops: 128, funcs: 6, blocks: 8 }).unwrap();
    m.rodata = vec![0u8; ro_off + 16];
    m.rodata[ro_off..ro_off + 8].copy_from_slice(&ro_magic.to_le_bytes());
    m.data = vec![0u8; data_off + 16];
    m.data[data_off..data_off + 8].copy_from_slice(&data_magic.to_le_bytes());

    let f_helper = m.declare_func();
    {
        let mut b = FuncBuilder::new(&mut m, f_helper, 0);
        let _ = b.block();
        let v = b.slot(TY_I64);
        b.konst(TY_I64, v, 42);
        b.ret_val(TY_I64, v);
        b.finish();
    }
    let f_ro = m.declare_func();
    {
        let mut b = FuncBuilder::new(&mut m, f_ro, 0);
        let _ = b.block();
        let p = b.slot(TY_PTR);
        b.global_addr(p, true, ro_off as u32);
        b.ret_val(TY_I64, p);
        b.finish();
    }
    let f_data = m.declare_func();
    {
        let mut b = FuncBuilder::new(&mut m, f_data, 0);
        let _ = b.block();
        let p = b.slot(TY_PTR);
        b.global_addr(p, false, data_off as u32);
        b.ret_val(TY_I64, p);
        b.finish();
    }
    let f_fnptr = m.declare_func();
    {
        let mut b = FuncBuilder::new(&mut m, f_fnptr, 0);
        let _ = b.block();
        let p = b.slot(TY_PTR);
        b.func_addr(p, f_helper);
        b.ret_val(TY_I64, p);
        b.finish();
    }
    m.entry_func = u32::MAX;
    m.add_export("_get_ro", f_ro);
    m.add_export("_get_data", f_data);
    m.add_export("_get_helper", f_fnptr);

    let ok_path = dir.join("large_ok.a");
    compile_macho_arm64_staticlib_collect(&m, ok_path.to_str().unwrap(), false)
        .expect("> 8 MiB rodata/data and OP_FUNCADDR must compile cleanly with chunk/atom anchors");
    let ar = std::fs::read(&ok_path).unwrap();
    let obj = extract_ar_member(&ar, "concorde.o");
    let secs = parse_macho_sections(&obj);
    let text = secs.iter().find(|s| s.name == "__text").expect("__text");
    let addends: Vec<_> = text.relocs.iter().filter(|r| r.rtype == 10 && !r.r_extern).collect();
    // 2 for ro_off (`0x12a68`), 2 for data_off (`0x20010`), 0 for OP_FUNCADDR (anchored directly to `l_concorde_fn_0`).
    assert_eq!(addends.len(), 4, "expected 4 ARM64_RELOC_ADDEND entries (0 for OP_FUNCADDR)");
    for r in &addends {
        assert!(r.sym < (1 << 22), "chunked addend {:#x} must stay < 4 MiB", r.sym);
        assert!(!r.pcrel && r.length == 2);
    }

    // End-to-end Apple `ld` link + execute proof on host macOS arm64.
    if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
        let c_path = dir.join("harness.c");
        let exe_path = dir.join("harness");
        std::fs::write(
            &c_path,
            r#"#include <stdint.h>
#include <stdio.h>
extern const uint64_t *get_ro(void);
extern const uint64_t *get_data(void);
typedef uint64_t (*helper_fn)(void);
extern helper_fn get_helper(void);
int main(void) {
    uint64_t r = *get_ro();
    uint64_t d = *get_data();
    uint64_t h = get_helper()();
    if (r != 0x1122334455667788ULL || d != 0xAABBCCDDEEFF0011ULL || h != 42ULL) {
        fprintf(stderr, "mismatch: r=%llx d=%llx h=%llu\n",
                (unsigned long long)r, (unsigned long long)d, (unsigned long long)h);
        return 1;
    }
    return 0;
}
"#,
        )
        .unwrap();
        let st = Command::new("cc").args([c_path.to_str().unwrap(), ok_path.to_str().unwrap(), "-o", exe_path.to_str().unwrap()]).status().unwrap();
        assert!(st.success(), "cc link of >8 MiB staticlib failed: {st}");
        let run = Command::new(&exe_path).status().unwrap();
        assert!(run.success(), "linked >8 MiB staticlib binary failed: {run}");
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn elf_staticlib_tls_tdata_tbss_relocs_and_lld_link() {
    let ctx = MetalContext::empty().expect("MetalContext");
    let mut m = ModuleBuf::new(&ctx, Caps { ops: 512, funcs: 8, blocks: 16 }).unwrap();

    let f_dead = m.declare_func();
    let f_helper = m.declare_func();
    let f_entry = m.declare_func();

    // TLVs:
    // tlv0: .tdata initialized u64 = 42
    // tlv1: .tdata initialized fnptr -> f_helper (live tdata_reloc)
    // tlv2: .tbss zero-initialized u64
    // tlv_dead: .tdata initialized fnptr -> f_dead (dead TLV -> tdata_reloc must be pruned!)
    let tlv0 = m.add_tlv(Some(&42u64.to_le_bytes()), 8, 8);
    let tlv1 = m.add_tlv(Some(&[0u8; 8]), 8, 8);
    let tlv1_off = m.tlvs[tlv1 as usize].off;
    m.add_tdata_reloc(tlv1_off, RelocTarget::Func(f_helper), 0);
    let tlv2 = m.add_tlv(None, 8, 8);
    let tlv_dead = m.add_tlv(Some(&[0u8; 8]), 8, 8);
    let tlv_dead_off = m.tlvs[tlv_dead as usize].off;
    m.add_tdata_reloc(tlv_dead_off, RelocTarget::Func(f_dead), 0);

    {
        let mut b = FuncBuilder::new(&mut m, f_dead, 0);
        let _ = b.block();
        let bad = b.konst_new(TY_I64, 0xDEAD);
        b.ret_val(TY_I64, bad);
        b.finish();
    }
    {
        let mut b = FuncBuilder::new(&mut m, f_helper, 0);
        let _ = b.block();
        let x = b.param(TY_I64, 0);
        let c = b.konst_new(TY_I64, 3);
        let r = b.bin_new(OP_ADD, TY_I64, x, c);
        b.ret_val(TY_I64, r);
        b.finish();
    }
    {
        let mut b = FuncBuilder::new(&mut m, f_entry, 0);
        let _ = b.block();
        let x = b.param(TY_I64, 0);
        let p0 = b.tls_addr(tlv0);
        let v0 = b.slot(TY_I64);
        b.load(TY_I64, v0, p0, 0);
        let p1 = b.tls_addr(tlv1);
        let fp = b.slot(TY_PTR);
        b.load(TY_PTR, fp, p1, 0);
        let v1 = b.call_ind(fp, &[(TY_I64, x)], Some(TY_I64)).unwrap();
        let p2 = b.tls_addr(tlv2);
        let v2 = b.slot(TY_I64);
        b.load(TY_I64, v2, p2, 0);
        let one = b.konst_new(TY_I64, 1);
        let v2n = b.bin_new(OP_ADD, TY_I64, v2, one);
        b.store(TY_I64, p2, v2n, 0);
        let s1 = b.bin_new(OP_ADD, TY_I64, v0, v1);
        let s2 = b.bin_new(OP_ADD, TY_I64, s1, v2);
        b.ret_val(TY_I64, s2);
        b.finish();
    }

    m.entry_func = u32::MAX;
    m.add_export("tls_compute", f_entry);

    let dir = std::env::temp_dir().join(format!("concorde_elf_tls_static_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    for (cfg, tag, abs64_rt) in [
        (ElfConfig { dead_strip: true, ..ElfConfig::AARCH64_LINUX_GNU }, "a64", 257u32),
        (ElfConfig { dead_strip: true, ..ElfConfig::X86_64_LINUX_GNU }, "x86", 1u32),
    ] {
        let (ar, _) = compile_elf_staticlib_bytes(&mut m, cfg).expect("compile ELF TLS staticlib");

        // Verify RAII guard restored all OP_TLSADDR ops back to sub == 0!
        for op in m.ops() {
            if op.code == OP_TLSADDR {
                assert_eq!(op.flags & 7, 0, "{tag}: OP_TLSADDR flags not restored after compile");
            }
        }

        let obj = extract_ar_member(&ar, "concorde.o");
        let elf = parse_elf(&obj);

        // 1. `.tdata` and `.tbss` sections exist with SHF_ALLOC | SHF_WRITE | SHF_TLS (0x403).
        let sh_tdata = elf.sec_idx(".tdata").expect(".tdata missing");
        let sh_tbss = elf.sec_idx(".tbss").expect(".tbss missing");
        assert_eq!(elf.secs[sh_tdata].sh_type, 1, "{tag}: .tdata must be SHT_PROGBITS");
        assert_eq!(elf.secs[sh_tdata].flags, 0x403, "{tag}: .tdata flags");
        assert_eq!(elf.secs[sh_tbss].sh_type, 8, "{tag}: .tbss must be SHT_NOBITS");
        assert_eq!(elf.secs[sh_tbss].flags, 0x403, "{tag}: .tbss flags");
        assert!(elf.secs[sh_tbss].size >= 8, "{tag}: .tbss size");

        // Verify initial value 42u64 sits at tlv0 offset inside `.tdata`.
        let td_off = elf.secs[sh_tdata].offset as usize + m.tlvs[tlv0 as usize].off as usize;
        assert_eq!(rd_u64(&obj, td_off), 42, "{tag}: .tdata tlv0 init bytes");

        // 2. `.rela.tdata` must contain ONLY tlv1's live reloc (tlv_dead -> f_dead must be pruned!).
        let sh_rela_tdata = elf.sec_idx(".rela.tdata").expect(".rela.tdata missing");
        assert_eq!(elf.secs[sh_rela_tdata].info, sh_tdata as u32);
        let rela_tdata = elf.relas(&obj, ".rela.tdata");
        assert_eq!(rela_tdata.len(), 1, "{tag}: expected 1 live tdata reloc, got {}", rela_tdata.len());
        assert_eq!(rela_tdata[0].offset, tlv1_off as u64);
        assert_eq!(rela_tdata[0].rtype, abs64_rt);
        assert_eq!(rela_tdata[0].sym, 1, "{tag}: tdata reloc must target .text sym");

        // 3. Local STT_TLS symbols exist for each TLV, placed before `symtab_first_global`.
        let tls_syms: Vec<(usize, &ElfSymRec)> = elf
            .syms
            .iter()
            .enumerate()
            .filter(|(_, s)| s.sym_type == 6)
            .collect();
        assert_eq!(tls_syms.len(), m.tlvs.len(), "{tag}: expected STT_TLS sym per TLV");
        for (k, (idx, s)) in tls_syms.iter().enumerate() {
            assert_eq!(s.bind, 0, "{tag}: STT_TLS sym {} must be STB_LOCAL", s.name);
            assert!((*idx as u32) < elf.symtab_first_global, "{tag}: local STT_TLS sym must precede first_global");
            let expected_sh = if m.tlvs[k].zero { sh_tbss as u16 } else { sh_tdata as u16 };
            assert_eq!(s.shndx, expected_sh, "{tag}: STT_TLS sym {} in wrong section", s.name);
            assert_eq!(s.value, m.tlvs[k].off as u64, "{tag}: STT_TLS sym {} value mismatch", s.name);
            assert!(s.size >= 8, "{tag}: STT_TLS sym {} size", s.name);
        }

        // 4. `.rela.text` has exact TLSDESC relocations against STT_TLS symbols for tlv0, tlv1, tlv2.
        let rela_text = elf.relas(&obj, ".rela.text");
        if tag == "a64" {
            assert_eq!(rela_text.len(), 12, "a64: 3 live OP_TLSADDR * 4 TLSDESC relocs = 12");
            for (k, chunk) in rela_text.chunks_exact(4).enumerate() {
                let sym = chunk[0].sym;
                assert_eq!(elf.syms[sym as usize].sym_type, 6, "a64: reloc {k} target must be STT_TLS");
                let base = chunk[0].offset;
                assert_eq!((chunk[0].rtype, chunk[0].offset, chunk[0].addend), (562, base, 0));
                assert_eq!((chunk[1].rtype, chunk[1].offset, chunk[1].addend, chunk[1].sym), (563, base + 4, 0, sym));
                assert_eq!((chunk[2].rtype, chunk[2].offset, chunk[2].addend, chunk[2].sym), (564, base + 8, 0, sym));
                assert_eq!((chunk[3].rtype, chunk[3].offset, chunk[3].addend, chunk[3].sym), (569, base + 12, 0, sym));
            }
        } else {
            assert_eq!(rela_text.len(), 6, "x86: 3 live OP_TLSADDR * 2 TLSDESC relocs = 6");
            for (k, chunk) in rela_text.chunks_exact(2).enumerate() {
                let sym = chunk[0].sym;
                assert_eq!(elf.syms[sym as usize].sym_type, 6, "x86: reloc {k} target must be STT_TLS");
                assert_eq!((chunk[0].rtype, chunk[0].addend), (34, -4));
                assert_eq!((chunk[1].rtype, chunk[1].offset, chunk[1].addend, chunk[1].sym), (35, chunk[0].offset + 4, 0, sym));
            }
        }

        // 5. Disassemble + cross-link with `rust-lld -flavor gnu` into BOTH `.so` (TLSDESC kept) and exec (TLSDESC -> LE relaxation)!
        let obj_path = dir.join(format!("tls_{tag}.o"));
        let ar_path = dir.join(format!("libtls_{tag}.a"));
        let so_path = dir.join(format!("libtls_{tag}.so"));
        let exe_path = dir.join(format!("tls_{tag}.elf"));
        std::fs::write(&obj_path, &obj).unwrap();
        std::fs::write(&ar_path, &ar).unwrap();

        let dis = run_tool("llvm-objdump", &["-d", "-r"], &obj_path);
        assert!(!dis.contains("<unknown>") && !dis.contains("(bad)"), "{tag} bad obj disasm:\n{dis}");

        lld_link_elf(&ar_path, &so_path, &["-shared"]);
        lld_link_elf(&ar_path, &exe_path, &["-e", "tls_compute"]);

        let ro_so = run_tool("llvm-readobj", &["--all"], &so_path);
        assert!(ro_so.contains("PT_TLS"), "{tag} linked .so missing PT_TLS:\n{ro_so}");
        assert!(ro_so.contains("TLSDESC"), "{tag} linked .so missing dynamic TLSDESC reloc:\n{ro_so}");
        let dis_so = run_tool("llvm-objdump", &["-d"], &so_path);
        assert!(!dis_so.contains("<unknown>") && !dis_so.contains("(bad)"), "{tag} bad .so disasm:\n{dis_so}");

        let ro_exe = run_tool("llvm-readobj", &["--all"], &exe_path);
        assert!(ro_exe.contains("PT_TLS"), "{tag} linked exe missing PT_TLS:\n{ro_exe}");
        assert!(!ro_exe.contains("TLSDESC"), "{tag} linked exe should have relaxed TLSDESC to LE:\n{ro_exe}");
        let dis_exe = run_tool("llvm-objdump", &["-d"], &exe_path);
        assert!(!dis_exe.contains("<unknown>") && !dis_exe.contains("(bad)"), "{tag} bad exe disasm:\n{dis_exe}");
    }

    let _ = std::fs::remove_dir_all(&dir);
}

/// Optimized functions (`ModuleBuf::native_fns`) of an ELF static library: they are in the file (not their stencils),
/// with a relocation for everything outside the code, next to a function that only has a stencil.
#[test]
fn elf_staticlib_holds_the_optimized_functions() {
    let ctx = MetalContext::empty().expect("MetalContext");
    let dir = std::env::temp_dir().join(format!("concorde_elf_native_static_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    for (cfg, tag) in [(ElfConfig::AARCH64_LINUX_GNU, "a64"), (ElfConfig::X86_64_LINUX_GNU, "x86")] {
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 512, funcs: 8, blocks: 16 }).unwrap();
        let (f_dead, f_stencil, f_entry) = (m.declare_func(), m.declare_func(), m.declare_func());
        for f in [f_dead, f_stencil, f_entry] {
            let mut b = FuncBuilder::new(&mut m, f, 0);
            let _ = b.block();
            let x = b.konst_new(TY_I64, 0x1234_5678);
            b.ret_val(TY_I64, x);
            b.finish();
        }
        // (Names are used as they are: `_Unwind_Resume` keeps its underscore.)
        m.imports = vec!["_Unwind_Resume".into()];
        m.rodata = vec![7; 32];
        m.data = vec![9; 48];
        let tlv = m.add_tlv(Some(&42u64.to_le_bytes()), 8, 8);
        m.entry_func = u32::MAX;
        m.add_export("run", f_entry);

        let (stencil, dead) = (f_stencil.0, f_dead.0);
        let unwind = NativeUnwind { has_fp_lr: true, ..Default::default() };
        let (code, len) = if tag == "a64" {
            let words = vec![
                0xA9BF_7BFD, // stp x29, x30, [sp, #-16]!
                0x9100_03FD, // mov x29, sp
                0x9400_0000, // [2] bl stencil
                0x9000_0000, // [3] adrp x0, stencil
                0x9100_0000, //     add x0, x0, #lo
                0x9000_0001, // [5] adrp x1, rodata + 16
                0x9100_0021, //     add x1, x1, #lo
                0x9000_0002, // [7] adrp x2, data + 40
                0x9100_0042, //     add x2, x2, #lo
                0x9000_0000, // [9] adrp x0, descriptor
                0xF940_0001, //     ldr x1, [x0, #lo]
                0x9100_0000, //     add x0, x0, #lo
                0xD63F_0020, //     blr x1
                0x9000_0010, // [13] adrp x16, _Unwind_Resume@GOT
                0xF940_0210, //      ldr x16, [x16, #lo]
                0xD63F_0200, //      blr x16
                0xA8C1_7BFD, // ldp x29, x30, [sp], #16
                0xD65F_03C0, // ret
            ];
            let relocs = vec![
                NativeReloc::CallFunc { word: 2, func: stencil, is_tail: false },
                NativeReloc::FuncAddr { word: 3, func: stencil },
                NativeReloc::RodataAddr { word: 5, off: 16 },
                NativeReloc::DataAddr { word: 7, off: 40 },
                NativeReloc::Arm64TlsDescGot { word: 9, tlv },
                NativeReloc::CallExt { word: 13, import: 0, is_tail: false },
            ];
            let len = 4 * words.len();
            (NativeFn { words, bytes: vec![], relocs, unwind, call_sites: vec![] }, len)
        } else {
            let bytes = vec![
                0x55, 0x48, 0x89, 0xE5, // push rbp; mov rbp, rsp
                0xE8, 0, 0, 0, 0, // [5] call stencil
                0x48, 0x8D, 0x05, 0, 0, 0, 0, // [12] lea rax, [rip + stencil]
                0x48, 0x8D, 0x35, 0, 0, 0, 0, // [19] lea rsi, [rip + rodata + 16]
                0x48, 0x8D, 0x15, 0, 0, 0, 0, // [26] lea rdx, [rip + data + 40]
                0x48, 0x8D, 0x05, 0, 0, 0, 0, // [33] lea rax, [rip + descriptor]
                0xFF, 0x10, // [37] call [rax]
                0xFF, 0x15, 0, 0, 0, 0, // [41] call [rip + _Unwind_Resume@GOT]
                0x5D, 0xC3, // pop rbp; ret
            ];
            let relocs = vec![
                NativeReloc::X64Rel32Func { off: 5, func: stencil, is_tail: false },
                NativeReloc::X64Rel32Func { off: 12, func: stencil, is_tail: false },
                NativeReloc::X64Rel32Rodata { off: 19, ro_off: 16 },
                NativeReloc::X64Rel32Data { off: 26, data_off: 40 },
                NativeReloc::X64TlsDescGot { off: 33, tlv },
                NativeReloc::X64GotRel32Ext { off: 41, import: 0, is_tail: false },
            ];
            let len = bytes.len();
            (NativeFn { words: vec![], bytes, relocs, unwind, call_sites: vec![] }, len)
        };
        let mut unused = code.clone();
        unused.relocs.clear();
        m.native_fns = vec![None; 3];
        m.native_fns[dead as usize] = Some(unused);
        m.native_fns[f_entry.0 as usize] = Some(code);
        m.func_order = vec![f_entry.0, stencil, dead];

        let (ar, _) = compile_elf_staticlib_bytes(&mut m, cfg).expect("compile ELF staticlib");
        let obj = extract_ar_member(&ar, "concorde.o");
        let elf = parse_elf(&obj);
        let text = &elf.secs[elf.sec_idx(".text").unwrap()];
        let at = |o: usize| text.offset as usize + o;
        let run = elf.syms.iter().find(|s| s.name == "run").expect("the exported function");
        assert_eq!(run.value, 0, "{tag}: first in `func_order`");
        // The stencil function follows the optimized one, and nothing follows it: `f_dead` is not in the file.
        let stencil_at = if tag == "a64" {
            let bl = rd_u32(&obj, at(8));
            assert_eq!(bl >> 26, 0x25, "{tag}: bl");
            8 + 4 * (bl & 0x03FF_FFFF) as usize
        } else {
            9 + rd_i32(&obj, at(5)) as usize
        };
        assert!(stencil_at >= len && stencil_at < len + 16, "{tag}: the stencil function at {stencil_at}");
        assert!((text.size as usize) < stencil_at + len, "{tag}: {} bytes of code", text.size);

        let import = elf.syms.iter().position(|s| s.name == "_Unwind_Resume").expect("the import") as u32;
        let tls = elf.syms.iter().position(|s| s.sym_type == 6).expect("the thread-local") as u32;
        let (text_sym, ro_sym, data_sym) = (1, 2, 3);
        let got: Vec<(u64, u32, u32, i64)> =
            elf.relas(&obj, ".rela.text").iter().map(|r| (r.offset, r.sym, r.rtype, r.addend)).collect();
        let want = if tag == "a64" {
            vec![
                (12, text_sym, 275, stencil_at as i64),
                (16, text_sym, 277, stencil_at as i64),
                (20, ro_sym, 275, 16),
                (24, ro_sym, 277, 16),
                (28, data_sym, 275, 40),
                (32, data_sym, 277, 40),
                (36, tls, 562, 0),
                (40, tls, 563, 0),
                (44, tls, 564, 0),
                (48, tls, 569, 0),
                (52, import, 311, 0),
                (56, import, 312, 0),
            ]
        } else {
            // (The address of a function in the same section needs no relocation.)
            assert_eq!(16 + rd_i32(&obj, at(12)) as usize, stencil_at);
            vec![
                (19, ro_sym, 2, 16 - 4),
                (26, data_sym, 2, 40 - 4),
                (33, tls, 34, -4),
                (37, tls, 35, 0),
                (41, import, 9, -4),
            ]
        };
        assert_eq!(got, want, "{tag}: .rela.text");
        assert_eq!(elf.relas(&obj, ".rela.eh_frame").len(), 2, "{tag}: one unwind entry per function");

        let ar_path = dir.join(format!("libnative_{tag}.a"));
        std::fs::write(&ar_path, &ar).unwrap();
        for (out, args) in [("so", &["-shared"][..]), ("elf", &["-e", "run", "--unresolved-symbols=ignore-all"])] {
            lld_link_elf(&ar_path, &dir.join(format!("native_{tag}.{out}")), args);
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// A pointer to a function that dead-stripping left out by mistake: an error that names it, not a pointer to whatever is
/// first in `.text`.
#[test]
fn elf_staticlib_pointer_to_a_stripped_function_is_an_error() {
    let ctx = MetalContext::empty().expect("MetalContext");
    for cfg in [ElfConfig::AARCH64_LINUX_GNU, ElfConfig::X86_64_LINUX_GNU] {
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 64, funcs: 4, blocks: 8 }).unwrap();
        let (f_run, f_gone) = (m.declare_func(), m.declare_func());
        for f in [f_run, f_gone] {
            let mut b = FuncBuilder::new(&mut m, f, 0);
            let _ = b.block();
            let x = b.konst_new(TY_I64, 1);
            b.ret_val(TY_I64, x);
            b.finish();
        }
        m.names = vec!["run".into(), "gone".into()];
        m.data = vec![0; 16];
        m.entry_func = u32::MAX;
        m.add_export("run", f_run);
        m.strip_plan = Some(Box::new(Funcs::reachable(&m)));
        m.add_reloc(8, RelocTarget::Func(f_gone), 0);
        let err = compile_elf_staticlib_bytes(&mut m, cfg).map(|_| ()).expect_err("a pointer to nothing");
        assert!(err.contains("function 1 (gone)"), "{err}");
    }
}
