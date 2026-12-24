//! Live Apple Silicon tests for `concorde-codegen`'s native ARM64 linker (`NativeFn`, `NativeReloc`, `NativeUnwind`,
//! `NativeCallSite`, `ModuleBuf::func_order`, far-call veneers, Mach-O exec, `JitImage`, staticlib & cdylib).

use std::ffi::{CString, c_char, c_int, c_void};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use concorde_codegen::builder::FuncBuilder;
use concorde_codegen::cpu::CpuBackend;
use concorde_codegen::ir::{
    Caps, FuncId, ModuleBuf, NativeCallSite, NativeFn, NativeReloc, NativeUnwind, Reloc, RelocTarget, Tlv,
};
use concorde_codegen::jit::{JitConfig, JitImage};
use concorde_codegen::libout::{compile_macho_arm64_cdylib_collect, compile_macho_arm64_staticlib_collect};
use concorde_codegen::opcodes::{OP_MUL, TY_I64};
use concorde_gpu::MetalContext;

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn tmp_path(tag: &str, ext: &str) -> String {
    let n = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    format!("/tmp/concorde_native_test_{tag}_{pid}_{n}{ext}")
}

fn run_bin(path: &str) -> i32 {
    let out = Command::new(path).output().expect("execute compiled Mach-O binary");
    let _ = std::fs::remove_file(path);
    assert!(
        out.status.code().is_some(),
        "binary terminated by signal: {:?}\nstderr: {}",
        out.status,
        String::from_utf8_lossy(&out.stderr)
    );
    out.status.code().unwrap()
}

// --- Tiny ARM64 instruction encoders for self-contained tests ---
const NOP: u32 = 0xD503_201F;
const RET: u32 = 0xD65F_03C0;
const BL: u32 = 0x9400_0000;
const B: u32 = 0x1400_0000;
const STP_FP_LR_PRE: u32 = 0xA9BF_7BFD; // stp x29, x30, [sp, #-16]!
const LDP_FP_LR_POST: u32 = 0xA8C1_7BFD; // ldp x29, x30, [sp], #16
const MOV_FP_SP: u32 = 0x9100_03FD; // mov x29, sp

const fn movz(rd: u32, imm16: u16) -> u32 {
    0xD280_0000 | ((imm16 as u32) << 5) | rd
}
const fn mov_reg(rd: u32, rm: u32) -> u32 {
    0xAA00_03E0 | (rm << 16) | rd
}
const fn add_reg(rd: u32, rn: u32, rm: u32) -> u32 {
    0x8B00_0000 | (rm << 16) | (rn << 5) | rd
}
const fn add_imm(rd: u32, rn: u32, imm12: u32) -> u32 {
    0x9100_0000 | ((imm12 & 0xFFF) << 10) | (rn << 5) | rd
}
const fn sub_sp(imm12: u32) -> u32 {
    0xD100_03FF | ((imm12 & 0xFFF) << 10)
}
const fn add_sp(imm12: u32) -> u32 {
    0x9100_03FF | ((imm12 & 0xFFF) << 10)
}
const fn mul_reg(rd: u32, rn: u32, rm: u32) -> u32 {
    0x9B00_7C00 | (rm << 16) | (rn << 5) | rd
}
const fn adrp(rd: u32) -> u32 {
    0x9000_0000 | rd
}
const fn ldr_uoff(rd: u32, rn: u32, byte_off: u32) -> u32 {
    0xF940_0000 | ((byte_off / 8) << 10) | (rn << 5) | rd
}
const fn str_uoff(rt: u32, rn: u32, byte_off: u32) -> u32 {
    0xF900_0000 | ((byte_off / 8) << 10) | (rn << 5) | rt
}
const fn ldr_reg_lsl3(rt: u32, rn: u32, rm: u32) -> u32 {
    0xF860_7800 | (rm << 16) | (rn << 5) | rt
}
const fn stp_fp(rt1: u32, rt2: u32, signed_off: i32) -> u32 {
    let imm7 = ((signed_off / 8) as u32) & 0x7F;
    0xA900_03A0 | (imm7 << 15) | (rt2 << 10) | rt1
}
const fn ldp_fp(rt1: u32, rt2: u32, signed_off: i32) -> u32 {
    let imm7 = ((signed_off / 8) as u32) & 0x7F;
    0xA940_03A0 | (imm7 << 15) | (rt2 << 10) | rt1
}
const fn stp_sp(rt1: u32, rt2: u32, off: u32) -> u32 {
    0xA900_03E0 | (((off / 8) & 0x7F) << 15) | (rt2 << 10) | rt1
}
const fn ldp_sp(rt1: u32, rt2: u32, off: u32) -> u32 {
    0xA940_03E0 | (((off / 8) & 0x7F) << 15) | (rt2 << 10) | rt1
}
const fn blr(rn: u32) -> u32 {
    0xD63F_0000 | (rn << 5)
}
const fn br(rn: u32) -> u32 {
    0xD61F_0000 | (rn << 5)
}
const fn adr_here(rd: u32) -> u32 {
    0x1000_0000 | rd
}
const fn tbz(rt: u32, bit: u32, imm14_words: i32) -> u32 {
    0x3600_0000 | ((bit & 31) << 19) | (((imm14_words as u32) & 0x3FFF) << 5) | rt
}
const fn tbnz(rt: u32, bit: u32, imm14_words: i32) -> u32 {
    0x3700_0000 | ((bit & 31) << 19) | (((imm14_words as u32) & 0x3FFF) << 5) | rt
}

fn u32_at(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes(b[o..o + 4].try_into().unwrap())
}

fn macho_section(b: &[u8], name: &str) -> Option<(usize, usize)> {
    let ncmds = u32_at(b, 16) as usize;
    let mut lc = 32;
    for _ in 0..ncmds {
        let (cmd, size) = (u32_at(b, lc), u32_at(b, lc + 4) as usize);
        if cmd == 0x19 {
            let nsects = u32_at(b, lc + 64) as usize;
            for s in 0..nsects {
                let h = lc + 72 + 80 * s;
                let sect = std::str::from_utf8(&b[h..h + 16]).unwrap().trim_end_matches('\0');
                if sect == name {
                    let sz = u64::from_le_bytes(b[h + 40..h + 48].try_into().unwrap()) as usize;
                    return Some((u32_at(b, h + 48) as usize, sz));
                }
            }
        }
        lc += size;
    }
    None
}

fn macho_symtab(b: &[u8]) -> Vec<(String, u64)> {
    let ncmds = u32_at(b, 16) as usize;
    let mut lc = 32;
    for _ in 0..ncmds {
        let (cmd, size) = (u32_at(b, lc), u32_at(b, lc + 4) as usize);
        if cmd == 2 {
            // LC_SYMTAB
            let symoff = u32_at(b, lc + 8) as usize;
            let nsyms = u32_at(b, lc + 12) as usize;
            let stroff = u32_at(b, lc + 16) as usize;
            let mut out = Vec::with_capacity(nsyms);
            for i in 0..nsyms {
                let e = symoff + 16 * i;
                let strx = u32_at(b, e) as usize;
                let val = u64::from_le_bytes(b[e + 8..e + 16].try_into().unwrap());
                let start = stroff + strx;
                let end = b[start..].iter().position(|&c| c == 0).map_or(b.len(), |p| start + p);
                out.push((String::from_utf8_lossy(&b[start..end]).into_owned(), val));
            }
            return out;
        }
        lc += size;
    }
    Vec::new()
}

fn uleb(b: &[u8], p: &mut usize) -> u64 {
    let (mut v, mut s) = (0u64, 0);
    loop {
        let x = b[*p];
        *p += 1;
        v |= ((x & 0x7F) as u64) << s;
        s += 7;
        if x & 0x80 == 0 {
            return v;
        }
    }
}

fn unwind_entries(b: &[u8]) -> (Vec<(u32, u32)>, Vec<(u32, u32)>) {
    let (ui, _) = macho_section(b, "__unwind_info").expect("no __unwind_info");
    let (idx, n) = (u32_at(b, ui + 20) as usize, u32_at(b, ui + 24) as usize);
    let (mut ents, mut lsda) = (vec![], vec![]);
    for i in 0..n - 1 {
        let e = ui + idx + 12 * i;
        let page = ui + u32_at(b, e + 4) as usize;
        let (l0, l1) = (u32_at(b, e + 8) as usize, u32_at(b, e + 20) as usize);
        assert_eq!(u32_at(b, page), 2);
        let cnt = u16::from_le_bytes([b[page + 6], b[page + 7]]) as usize;
        for k in 0..cnt {
            ents.push((u32_at(b, page + 8 + 8 * k), u32_at(b, page + 12 + 8 * k)));
        }
        for o in (l0..l1).step_by(8) {
            lsda.push((u32_at(b, ui + o), u32_at(b, ui + o + 4)));
        }
    }
    (ents, lsda)
}

fn parse_lsda_sites(b: &[u8], mut p: usize) -> Vec<(u64, u64, u64, u64)> {
    assert_eq!(&b[p..p + 3], &[0xFF, 0xFF, 0x01]);
    p += 3;
    let len = uleb(b, &mut p) as usize;
    let end = p + len;
    let mut v = vec![];
    while p < end {
        let (s, l, pad, act) = (uleb(b, &mut p), uleb(b, &mut p), uleb(b, &mut p), uleb(b, &mut p));
        v.push((s, l, pad, act));
    }
    v
}

/// 1. Mixed `NativeFn` + stencil-fallback calls in BOTH directions, plus dead-strip pruning of unreachable functions,
///    executed LIVE as both a signed Mach-O binary and an in-memory `JitImage`.
#[test]
fn mixed_native_and_stencil_exec_and_jit() {
    let ctx = MetalContext::empty().unwrap();
    let mut m = ModuleBuf::new(&ctx, Caps { ops: 256, funcs: 8, blocks: 16 }).unwrap();

    let f_main = m.declare_func();
    let f_native_add_mul = m.declare_func();
    let f_stencil_triple = m.declare_func();
    let f_native_inc = m.declare_func();
    let f_dead_native = m.declare_func();

    // Stencil `main()`: calls native `add_mul(5, 7)` -> `triple(5 + 7) + 1 = 37`, returns 37.
    {
        let mut fb = FuncBuilder::new(&mut m, f_main, 64);
        let a = fb.konst_new(TY_I64, 5);
        let b = fb.konst_new(TY_I64, 7);
        let r = fb.call(f_native_add_mul, &[(TY_I64, a), (TY_I64, b)], Some(TY_I64)).unwrap();
        fb.ret_val(TY_I64, r);
        fb.finish();
    }
    // Stencil `triple(x)`: returns `x * 3` (then calls native `inc`).
    {
        let mut fb = FuncBuilder::new(&mut m, f_stencil_triple, 64);
        let x = fb.params(&[TY_I64])[0];
        let three = fb.konst_new(TY_I64, 3);
        let t = fb.bin_new(OP_MUL, TY_I64, x, three);
        let r = fb.call(f_native_inc, &[(TY_I64, t)], Some(TY_I64)).unwrap();
        fb.ret_val(TY_I64, r);
        fb.finish();
    }

    // Native `add_mul(x0, x1)`: computes `x0 = x0 + x1`, then tail-calls stencil `triple(x0)`!
    // Native `inc(x0)`: frameless `add x0, x0, #1; ret`.
    // Dead native function referencing nothing -> should be stripped cleanly under `dead_strip(true)`.
    m.native_fns = vec![None; m.n_funcs];
    m.native_fns[f_native_add_mul.0 as usize] = Some(NativeFn {
        bytes: vec![],
        words: vec![add_reg(0, 0, 1), B],
        relocs: vec![NativeReloc::CallFunc { word: 1, func: f_stencil_triple.0, is_tail: true }],
        unwind: NativeUnwind { frameless: true, has_fp_lr: false, ..Default::default() },
        call_sites: Vec::new(),
    });
    m.native_fns[f_native_inc.0 as usize] = Some(NativeFn {
        bytes: vec![],
        words: vec![add_imm(0, 0, 1), RET],
        relocs: Vec::new(),
        unwind: NativeUnwind { frameless: true, has_fp_lr: false, ..Default::default() },
        call_sites: Vec::new(),
    });
    m.native_fns[f_dead_native.0 as usize] = Some(NativeFn {
        bytes: vec![],
        words: vec![movz(0, 99), RET],
        relocs: Vec::new(),
        unwind: NativeUnwind { frameless: true, has_fp_lr: false, ..Default::default() },
        call_sites: Vec::new(),
    });
    m.entry_func = f_main.0;
    m.names = vec![
        "_main".into(),
        "_native_add_mul".into(),
        "_stencil_triple".into(),
        "_native_inc".into(),
        "_dead_native".into(),
    ];

    // Live Mach-O binary execution (with dead-stripping enabled!)
    let bin = tmp_path("mixed", "");
    let tm = CpuBackend::new().dead_strip(true).compile(&m, &bin).unwrap();
    assert_eq!(tm.kept_funcs, 4, "dead native function should be stripped");
    assert_eq!(run_bin(&bin), 37);

    // Live `JitImage` in-memory execution (0 disk writes!)
    let mut jit = JitImage::load(&m, JitConfig { dead_strip: true, ..Default::default() }).unwrap();
    assert_eq!(jit.run(&[]).unwrap(), 37);
}

/// 2. All 8 `NativeReloc` variants (`CallFunc`, `CallExt`, `FuncAddr`, `RodataAddr`, `DataAddr`, `ExtDataGot`,
///    `TlsAddr`, `JumpTable`) executing LIVE on Apple Silicon (Mach-O exec + `JitImage`).
#[test]
fn all_native_reloc_kinds_exec_and_jit() {
    let ctx = MetalContext::empty().unwrap();
    let mut m = ModuleBuf::new(&ctx, Caps { ops: 8, funcs: 4, blocks: 4 }).unwrap();

    let f_main = m.declare_func();
    let f_double = m.declare_func();
    let f_tail_add = m.declare_func();

    // Imports: 0 = `_strlen`, 1 = `___stdoutp`
    m.imports = vec!["_strlen".into(), "___stdoutp".into()];

    // Rodata:
    //   off 0..8:  "concorde" (len = 8, NUL at 8) -> pad to 16
    //   off 16..40: jump table of 3 x i64 byte offsets (relative to `adr x10, .` at switch dispatch)
    m.rodata.extend_from_slice(b"concorde\0\0\0\0\0\0\0\0");
    assert_eq!(m.rodata.len(), 16);
    // Jump table entries: arm 0 -> +12 bytes (3 words after `adr`), arm 1 -> +20 bytes (5 words), arm 2 -> +28 bytes (7 words)
    let jmptab_off = m.rodata.len() as u32;
    for byte_delta in [12i64, 20i64, 28i64] {
        m.rodata.extend_from_slice(&byte_delta.to_le_bytes());
    }

    // Writable data: u64 = 10 at offset 0.
    m.data.extend_from_slice(&10u64.to_le_bytes());

    // Thread-local variable: initialized to u64 = 7 in `m.tdata`.
    m.tdata.extend_from_slice(&7u64.to_le_bytes());
    m.tlvs.push(Tlv { off: 0, zero: false });

    // `f_double(x0)`: `add x0, x0, x0; ret`
    let nf_double = NativeFn {
        bytes: vec![],
        words: vec![add_reg(0, 0, 0), RET],
        relocs: Vec::new(),
        unwind: NativeUnwind { frameless: true, has_fp_lr: false, ..Default::default() },
        call_sites: Vec::new(),
    };
    // `f_tail_add(x0, x1)`: `add x0, x0, x1; ret`
    let nf_tail_add = NativeFn {
        bytes: vec![],
        words: vec![add_reg(0, 0, 1), RET],
        relocs: Vec::new(),
        unwind: NativeUnwind { frameless: true, has_fp_lr: false, ..Default::default() },
        call_sites: Vec::new(),
    };

    // `main()`: pure-`NativeFn` (`m.n_ops == 0`!) exercising ALL 8 `NativeReloc` kinds:
    //   1) RodataAddr + CallExt(`_strlen("concorde")`) -> 8
    //   2) DataAddr: load `data[0]` (10), store `data[0] + 3` (13), reload -> 13  (sum = 21)
    //   3) FuncAddr(`f_double`) + indirect `blr`: `double(6)` -> 12               (sum = 33)
    //   4) ExtDataGot(`___stdoutp`): load GOT slot, check non-zero -> +1          (sum = 34)
    //   5) TlsAddr(tlv 0): load TLV desc, call thunk, read `7`, write `11`, read `11` -> +11 (sum = 45)
    //   6) JumpTable(case 1): dispatches to arm 1 -> +9                           (sum = 54)
    //   7) CallFunc(normal `f_double(5)` -> 10)                                   (sum = 64)
    //   8) CallFunc(tail `f_tail_add(sum, 2)`) -> returns `66`!
    let mut w = Vec::new();
    let mut rels = Vec::new();
    // Prologue: save fp/lr + x19/x20 (accumulator in x19)
    w.push(sub_sp(32));
    w.push(stp_sp(29, 30, 16));
    w.push(add_imm(29, 31, 16));
    w.push(stp_fp(20, 19, -16));
    w.push(movz(19, 0));

    // (1) RodataAddr(0) + CallExt(0 = _strlen)
    let w_ro = w.len() as u32;
    w.push(adrp(0));
    w.push(add_imm(0, 0, 0));
    rels.push(NativeReloc::RodataAddr { word: w_ro, off: 0 });
    let w_ext = w.len() as u32;
    w.push(adrp(16));
    w.push(ldr_uoff(16, 16, 0));
    w.push(blr(16));
    rels.push(NativeReloc::CallExt { word: w_ext, import: 0, is_tail: false });
    w.push(add_reg(19, 19, 0)); // x19 = 8

    // (2) DataAddr(0): load 10, add 3, store, reload -> 13
    let w_data = w.len() as u32;
    w.push(adrp(9));
    w.push(add_imm(9, 9, 0));
    rels.push(NativeReloc::DataAddr { word: w_data, off: 0 });
    w.push(ldr_uoff(10, 9, 0));
    w.push(add_imm(10, 10, 3));
    w.push(str_uoff(10, 9, 0));
    w.push(ldr_uoff(10, 9, 0));
    w.push(add_reg(19, 19, 10)); // x19 = 21

    // (3) FuncAddr(f_double): indirect call `double(6) = 12`
    let w_fa = w.len() as u32;
    w.push(adrp(9));
    w.push(add_imm(9, 9, 0));
    rels.push(NativeReloc::FuncAddr { word: w_fa, func: f_double.0 });
    w.push(movz(0, 6));
    w.push(blr(9));
    w.push(add_reg(19, 19, 0)); // x19 = 33

    // (4) ExtDataGot(1 = ___stdoutp): load GOT ptr, verify non-null -> +1
    let w_got = w.len() as u32;
    w.push(adrp(9));
    w.push(ldr_uoff(9, 9, 0));
    rels.push(NativeReloc::ExtDataGot { word: w_got, import: 1 });
    w.push(ldr_uoff(9, 9, 0)); // deref `FILE*` stdout
    w.push(tbz(9, 0, 2)); // even if bit 0 is 0, check non-zero via cbz:
    // Actually use `cbz x9, +2` (`0xB400_0049`) so any non-null pointer adds 1!
    w.pop();
    w.push(0xB400_0049); // cbz x9, +2 words
    w.push(add_imm(19, 19, 1)); // x19 = 34

    // (5) TlsAddr(0): Darwin TLV protocol `adrp/add x0, tlv_desc; ldr x16, [x0]; blr x16` -> x0 = &tlv
    let w_tls = w.len() as u32;
    w.push(adrp(0));
    w.push(add_imm(0, 0, 0));
    rels.push(NativeReloc::TlsAddr { word: w_tls, tlv: 0 });
    w.push(ldr_uoff(16, 0, 0));
    w.push(blr(16));
    w.push(ldr_uoff(10, 0, 0)); // initial value = 7
    w.push(add_imm(10, 10, 4)); // 11
    w.push(str_uoff(10, 0, 0));
    w.push(ldr_uoff(10, 0, 0)); // 11
    w.push(add_reg(19, 19, 10)); // x19 = 45

    // (6) JumpTable(jmptab_off): switch on index 1 -> arm 1 adds 9
    let w_jt = w.len() as u32;
    w.push(adrp(9));
    w.push(add_imm(9, 9, 0));
    rels.push(NativeReloc::JumpTable { word: w_jt, jmptab: jmptab_off });
    w.push(movz(10, 1)); // case index = 1
    w.push(ldr_reg_lsl3(11, 9, 10)); // x11 = jmptab[1] = 20 bytes
    w.push(adr_here(12)); // +0
    w.push(add_reg(12, 12, 11)); // +4
    w.push(br(12)); // +8
    // arm 0 (+12):
    w.push(add_imm(19, 19, 100)); // +12
    w.push(0x1400_0005); // +16: b done (+20 bytes -> +36)
    // arm 1 (+20):
    w.push(add_imm(19, 19, 9)); // +20 -> x19 = 54
    w.push(0x1400_0003); // +24: b done (+12 bytes -> +36)
    // arm 2 (+28):
    w.push(add_imm(19, 19, 200)); // +28
    w.push(0x1400_0001); // +32: b done (+4 bytes -> +36)
    // done (+36):

    // (7) CallFunc(normal `f_double(5)` -> 10)
    w.push(movz(0, 5));
    let w_cf = w.len() as u32;
    w.push(BL);
    rels.push(NativeReloc::CallFunc { word: w_cf, func: f_double.0, is_tail: false });
    w.push(add_reg(19, 19, 0)); // x19 = 64

    // Epilogue + (8) CallFunc(tail `f_tail_add(64, 2)` -> 66)
    w.push(mov_reg(0, 19));
    w.push(movz(1, 2));
    w.push(ldp_fp(20, 19, -16));
    w.push(ldp_sp(29, 30, 16));
    w.push(add_sp(32));
    let w_tc = w.len() as u32;
    w.push(B);
    rels.push(NativeReloc::CallFunc { word: w_tc, func: f_tail_add.0, is_tail: true });

    let nf_main = NativeFn {
        bytes: vec![],
        words: w,
        relocs: rels,
        unwind: NativeUnwind { frame_bytes: 32, saved_gpr_mask: 0b11, saved_fpr_mask: 0, has_fp_lr: true, frameless: false },
        call_sites: Vec::new(),
    };

    m.native_fns = vec![Some(nf_main), Some(nf_double), Some(nf_tail_add)];
    m.entry_func = f_main.0;
    m.names = vec!["_main".into(), "_double".into(), "_tail_add".into()];

    let bin = tmp_path("all_relocs", "");
    CpuBackend::new().dead_strip(true).compile(&m, &bin).unwrap();
    assert_eq!(run_bin(&bin), 66);

    // Also run LIVE inside `JitImage::load` (twice to prove `.data` + TLS reset cleanly!)
    let mut jit = JitImage::load(&m, JitConfig { dead_strip: true, ..Default::default() }).unwrap();
    assert_eq!(jit.run(&[]).unwrap(), 66);
    assert_eq!(jit.run(&[]).unwrap(), 66);
}

/// 3. `ModuleBuf::func_order` BOLT-style hot/cold `__TEXT.__text` placement order verified via `LC_SYMTAB` + live exec.
#[test]
fn func_order_bolt_layout() {
    let ctx = MetalContext::empty().unwrap();
    let mut m = ModuleBuf::new(&ctx, Caps { ops: 8, funcs: 4, blocks: 4 }).unwrap();
    let f_cold = m.declare_func(); // 0
    let f_main = m.declare_func(); // 1
    let f_hot = m.declare_func(); // 2

    m.native_fns = vec![
        Some(NativeFn { words: vec![movz(0, 1), RET], ..Default::default() }),
        Some(NativeFn {
            bytes: vec![],
            words: vec![STP_FP_LR_PRE, MOV_FP_SP, BL, BL, add_reg(0, 0, 1), LDP_FP_LR_POST, RET],
            relocs: vec![
                NativeReloc::CallFunc { word: 2, func: f_hot.0, is_tail: false },
                NativeReloc::CallFunc { word: 3, func: f_cold.0, is_tail: false },
            ],
            unwind: NativeUnwind { frame_bytes: 16, has_fp_lr: true, ..Default::default() },
            call_sites: Vec::new(),
        }),
        Some(NativeFn { words: vec![movz(1, 41), RET], ..Default::default() }),
    ];
    // Place hot -> main -> cold (completely different from FuncId order 0, 1, 2!).
    m.func_order = vec![f_hot.0, f_main.0, f_cold.0];
    m.entry_func = f_main.0;
    m.names = vec!["_cold_fn".into(), "_main".into(), "_hot_fn".into()];

    let (img, _) = CpuBackend::new().dead_strip(true).compile_bytes(&m, "bolt_order").unwrap();
    let syms = macho_symtab(img.bytes());
    let addr = |name: &str| syms.iter().find(|(n, _)| n == name).map(|x| x.1).expect(name);
    let a_hot = addr("_hot_fn");
    let a_main = addr("_main");
    let a_cold = addr("_cold_fn");
    assert!(a_hot < a_main && a_main < a_cold, "expected hot < main < cold, got {a_hot:#x}, {a_main:#x}, {a_cold:#x}");

    let bin = tmp_path("bolt_order", "");
    CpuBackend::new().dead_strip(true).compile(&m, &bin).unwrap();
    assert_eq!(run_bin(&bin), 42);
}

/// 4. Far-call veneer synthesis (`adrp x16; add x16; br x16`) verified both structurally and via live execution.
#[test]
fn far_call_veneers_synthesize_and_execute() {
    let ctx = MetalContext::empty().unwrap();
    let mut m = ModuleBuf::new(&ctx, Caps { ops: 8, funcs: 4, blocks: 4 }).unwrap();
    let f_main = m.declare_func();
    let _f_pad = m.declare_func();
    let f_target = m.declare_func();

    // `main` calls `f_target` across `f_pad` (16 NOPs); with `far_call_threshold(8)` a 3-word veneer is synthesized!
    let mut pad_words = vec![NOP; 16];
    pad_words.push(RET);

    m.native_fns = vec![
        Some(NativeFn {
            bytes: vec![],
            words: vec![STP_FP_LR_PRE, MOV_FP_SP, BL, LDP_FP_LR_POST, RET],
            relocs: vec![NativeReloc::CallFunc { word: 2, func: f_target.0, is_tail: false }],
            unwind: NativeUnwind { frame_bytes: 16, has_fp_lr: true, ..Default::default() },
            call_sites: Vec::new(),
        }),
        Some(NativeFn { words: pad_words, ..Default::default() }),
        Some(NativeFn { words: vec![movz(0, 77), RET], ..Default::default() }),
    ];
    m.entry_func = f_main.0;
    m.names = vec!["_main".into(), "_pad".into(), "_target".into()];

    // Inspect generated Mach-O text for the synthesized 3-word `adrp x16; add x16; br x16` veneer!
    let (img, _) = CpuBackend::new().far_call_threshold(8).compile_bytes(&m, "veneer").unwrap();
    let b = img.bytes();
    let (text_off, text_sz) = macho_section(b, "__text").unwrap();
    let words: Vec<u32> = (0..text_sz).step_by(4).map(|o| u32_at(b, text_off + o)).collect();
    let has_veneer = words.windows(3).any(|win| {
        (win[0] & 0x9F00_001F) == 0x9000_0010 // adrp x16, ...
            && (win[1] & 0xFFC0_03FF) == 0x9100_0210 // add x16, x16, #...
            && win[2] == 0xD61F_0200 // br x16
    });
    assert!(has_veneer, "expected synthesized 3-word `adrp x16; add x16; br x16` veneer in __text");

    let bin = tmp_path("veneer", "");
    CpuBackend::new().far_call_threshold(8).compile(&m, &bin).unwrap();
    assert_eq!(run_bin(&bin), 77);
}

/// 5. Exact Apple `__unwind_info` (`x19..=x28` + `d8..=d15` + frameless) & gap-free GCC LSDA + LIVE Apple Silicon
///    `_Unwind_RaiseException` unwinding through a `NativeFn` saving ALL 10 callee-saved GPRs `x19..=x28`
///    (verified BOTH as a signed Mach-O binary AND live inside `JitImage` via DWARF `.eh_frame`!).
#[test]
fn native_unwind_tables_and_live_catch_x19_x28() {
    let ctx = MetalContext::empty().unwrap();
    let mut m = ModuleBuf::new(&ctx, Caps { ops: 8, funcs: 8, blocks: 8 }).unwrap();

    let f_pers = m.declare_func();
    let f_main = m.declare_func();
    let f_catcher = m.declare_func();
    let f_thrower = m.declare_func();
    let _f_simd_saved = m.declare_func();
    let _f_frameless_stack = m.declare_func();

    // Imports:
    //   0 = __Unwind_RaiseException
    //   1 = __Unwind_GetLanguageSpecificData
    //   2 = __Unwind_GetRegionStart
    //   3 = __Unwind_SetGR
    //   4 = __Unwind_SetIP
    //   5 = __Unwind_Resume
    //   6 = _calloc
    m.imports = vec![
        "__Unwind_RaiseException".into(),
        "__Unwind_GetLanguageSpecificData".into(),
        "__Unwind_GetRegionStart".into(),
        "__Unwind_SetGR".into(),
        "__Unwind_SetIP".into(),
        "__Unwind_Resume".into(),
        "_calloc".into(),
    ];

    // Personality pointer in `.data[0..8]` (relocated to `f_pers`).
    m.data.extend_from_slice(&0u64.to_le_bytes());
    m.relocs.push(Reloc { at: 0, target: RelocTarget::Func(f_pers), addend: 0 });
    m.personality = Some((f_pers, 0));

    // Helper to append an external GOT call (`adrp x16; ldr x16; blr x16`).
    let push_ext = |w: &mut Vec<u32>, rels: &mut Vec<NativeReloc>, imp: u32| {
        let at = w.len() as u32;
        w.push(adrp(16));
        w.push(ldr_uoff(16, 16, 0));
        w.push(blr(16));
        rels.push(NativeReloc::CallExt { word: at, import: imp, is_tail: false });
    };

    // Build `f_catcher` first so we know its exact landing-pad byte offset for our tiny personality!
    // `f_catcher`:
    //   - Saves ALL 10 callee-saved GPRs `x19..=x28` in exact Apple `UNWIND_ARM64_MODE_FRAME` order below `x29`!
    //   - Sets `x19 = 1, x20 = 2, ..., x28 = 10` (sum = 55).
    //   - Calls `f_thrower()` (which saves & clobbers `x19..=x28` with 0xDEAD, then calls `_Unwind_RaiseException`).
    //   - Normal fallthrough returns 99 (unreachable).
    //   - Landing pad sums `x19 + x20 + ... + x28` -> `55`, restores `x19..=x28`, returns `55`!
    //   - Trailing unreachable `_Unwind_Resume` call (verifying gap-free LSDA covers it with lp=0, action=0).
    let (nf_catcher, lpad_byte_off) = {
        let mut w = Vec::new();
        let mut rels = Vec::new();
        // Frame: 96 bytes (`x29/x30` at `[sp, #80]`, `x29 = sp + 80`, `x19..=x28` at `[x29, #-16..-80]`).
        w.push(sub_sp(96));
        w.push(stp_sp(29, 30, 80));
        w.push(add_imm(29, 31, 80));
        w.push(stp_fp(20, 19, -16));
        w.push(stp_fp(22, 21, -32));
        w.push(stp_fp(24, 23, -48));
        w.push(stp_fp(26, 25, -64));
        w.push(stp_fp(28, 27, -80));
        // Load sentinel values 1..=10 into x19..=x28.
        for r in 0..10u32 {
            w.push(movz(19 + r, (r + 1) as u16));
        }
        let call_w = w.len() as u32;
        w.push(BL);
        rels.push(NativeReloc::CallFunc { word: call_w, func: f_thrower.0, is_tail: false });
        // Normal fallthrough: return 99.
        w.push(movz(0, 99));
        let b_epilogue_idx = w.len();
        w.push(B); // patched below

        // Landing pad: sum x19..=x28 into x0!
        let lpad_w = w.len() as u32;
        w.push(movz(0, 0));
        for r in 19..=28u32 {
            w.push(add_reg(0, 0, r));
        }
        // Epilogue:
        let epilogue_w = w.len();
        let delta = (epilogue_w as i32 - b_epilogue_idx as i32) as u32 & 0x03FF_FFFF;
        w[b_epilogue_idx] = B | delta;
        w.push(ldp_fp(28, 27, -80));
        w.push(ldp_fp(26, 25, -64));
        w.push(ldp_fp(24, 23, -48));
        w.push(ldp_fp(22, 21, -32));
        w.push(ldp_fp(20, 19, -16));
        w.push(ldp_sp(29, 30, 80));
        w.push(add_sp(96));
        w.push(RET);
        // Unreachable `_Unwind_Resume` gap-coverage check:
        push_ext(&mut w, &mut rels, 5);
        w.push(RET);

        let nf = NativeFn {
            bytes: vec![],
            words: w,
            relocs: rels,
            unwind: NativeUnwind {
                frame_bytes: 96,
                saved_gpr_mask: 0x03FF, // all 10: x19..=x28
                saved_fpr_mask: 0,
                has_fp_lr: true,
                frameless: false,
            },
            call_sites: vec![NativeCallSite { call_word: call_w, lpad_word: lpad_w, is_catch: true }],
        };
        (nf, lpad_w * 4)
    };

    // Personality `f_pers(version, actions, ex_class, ex_obj, ctx)`:
    //   - Checks `_Unwind_GetLanguageSpecificData(ctx)` != 0 (else returns `_URC_CONTINUE_UNWIND = 8`).
    //   - If `actions & 1 != 0` (`_UA_SEARCH_PHASE`): returns `_URC_HANDLER_FOUND = 6`.
    //   - Else (`_UA_CLEANUP_PHASE`): calls `_Unwind_SetGR(ctx, 0, ex_obj)`,
    //     `_Unwind_SetIP(ctx, _Unwind_GetRegionStart(ctx) + lpad_byte_off)`, returns `_URC_INSTALL_CONTEXT = 7`.
    let nf_pers = {
        let mut w = Vec::new();
        let mut rels = Vec::new();
        w.push(sub_sp(48));
        w.push(stp_sp(29, 30, 32));
        w.push(add_imm(29, 31, 32));
        w.push(stp_fp(20, 19, -16));
        w.push(stp_fp(22, 21, -32));
        w.push(mov_reg(19, 1)); // x19 = actions
        w.push(mov_reg(20, 3)); // x20 = ex_obj
        w.push(mov_reg(21, 4)); // x21 = ctx

        // Call `_Unwind_GetLanguageSpecificData(ctx)`
        w.push(mov_reg(0, 21));
        push_ext(&mut w, &mut rels, 1);
        let cbz_no_lsda = w.len();
        w.push(0xB400_0000); // cbz x0, no_lsda (patched)

        // If `actions & 1 != 0` (`_UA_SEARCH_PHASE`), return 6 (`_URC_HANDLER_FOUND`).
        let tbnz_search = w.len();
        w.push(tbnz(19, 0, 0)); // patched

        // `_UA_CLEANUP_PHASE`: set GR0 = ex_obj, IP = region_start + lpad_byte_off, return 7 (`_URC_INSTALL_CONTEXT`).
        w.push(mov_reg(0, 21));
        w.push(movz(1, 0));
        w.push(mov_reg(2, 20));
        push_ext(&mut w, &mut rels, 3); // _Unwind_SetGR(ctx, 0, ex_obj)

        w.push(mov_reg(0, 21));
        push_ext(&mut w, &mut rels, 2); // x0 = _Unwind_GetRegionStart(ctx)
        w.push(add_imm(1, 0, lpad_byte_off));
        w.push(mov_reg(0, 21));
        push_ext(&mut w, &mut rels, 4); // _Unwind_SetIP(ctx, region_start + lpad_byte_off)
        w.push(movz(0, 7)); // _URC_INSTALL_CONTEXT
        let b_ret1 = w.len();
        w.push(B);

        // search_phase:
        let search_lbl = w.len();
        w[tbnz_search] = tbnz(19, 0, (search_lbl as i32) - (tbnz_search as i32));
        w.push(movz(0, 6)); // _URC_HANDLER_FOUND
        let b_ret2 = w.len();
        w.push(B);

        // no_lsda:
        let no_lsda_lbl = w.len();
        let cbz_delta = ((no_lsda_lbl as i32 - cbz_no_lsda as i32) as u32) & 0x7_FFFF;
        w[cbz_no_lsda] = 0xB400_0000 | (cbz_delta << 5);
        w.push(movz(0, 8)); // _URC_CONTINUE_UNWIND

        let ret_lbl = w.len();
        w[b_ret1] = B | (((ret_lbl as i32 - b_ret1 as i32) as u32) & 0x03FF_FFFF);
        w[b_ret2] = B | (((ret_lbl as i32 - b_ret2 as i32) as u32) & 0x03FF_FFFF);
        w.push(ldp_fp(22, 21, -32));
        w.push(ldp_fp(20, 19, -16));
        w.push(ldp_sp(29, 30, 32));
        w.push(add_sp(48));
        w.push(RET);

        NativeFn {
            bytes: vec![],
            words: w,
            relocs: rels,
            unwind: NativeUnwind {
                frame_bytes: 48,
                saved_gpr_mask: 0b1111,
                saved_fpr_mask: 0,
                has_fp_lr: true,
                frameless: false,
            },
            call_sites: Vec::new(),
        }
    };

    // `f_thrower`: saves ALL `x19..=x28` (in Apple compact-unwind order!), clobbers ALL `x19..=x28` with `0xDEAD`,
    // allocates a zeroed 64-byte `_Unwind_Exception` via `calloc(1, 64)`, sets `exception_class = 0x434F4E43`,
    // and calls `_Unwind_RaiseException(ex)`!
    let nf_thrower = {
        let mut w = Vec::new();
        let mut rels = Vec::new();
        w.push(sub_sp(96));
        w.push(stp_sp(29, 30, 80));
        w.push(add_imm(29, 31, 80));
        w.push(stp_fp(20, 19, -16));
        w.push(stp_fp(22, 21, -32));
        w.push(stp_fp(24, 23, -48));
        w.push(stp_fp(26, 25, -64));
        w.push(stp_fp(28, 27, -80));
        // Clobber every callee-saved GPR x19..=x28 with garbage!
        for r in 19..=28u32 {
            w.push(movz(r, 0xDEAD));
        }
        w.push(movz(0, 1));
        w.push(movz(1, 64));
        push_ext(&mut w, &mut rels, 6); // calloc(1, 64)
        w.push(movz(9, 0x434F));
        w.push(str_uoff(9, 0, 0)); // ex->exception_class
        push_ext(&mut w, &mut rels, 0); // _Unwind_RaiseException(ex)
        // Unreachable epilogue:
        w.push(ldp_fp(28, 27, -80));
        w.push(ldp_fp(26, 25, -64));
        w.push(ldp_fp(24, 23, -48));
        w.push(ldp_fp(22, 21, -32));
        w.push(ldp_fp(20, 19, -16));
        w.push(ldp_sp(29, 30, 80));
        w.push(add_sp(96));
        w.push(RET);

        NativeFn {
            bytes: vec![],
            words: w,
            relocs: rels,
            unwind: NativeUnwind {
                frame_bytes: 96,
                saved_gpr_mask: 0x03FF, // x19..=x28!
                saved_fpr_mask: 0,
                has_fp_lr: true,
                frameless: false,
            },
            call_sites: Vec::new(),
        }
    };

    // `f_main`: calls `f_catcher()` and returns its result (55).
    let nf_main = NativeFn {
        bytes: vec![],
        words: vec![STP_FP_LR_PRE, MOV_FP_SP, BL, LDP_FP_LR_POST, RET],
        relocs: vec![NativeReloc::CallFunc { word: 2, func: f_catcher.0, is_tail: false }],
        unwind: NativeUnwind { frame_bytes: 16, has_fp_lr: true, ..Default::default() },
        call_sites: Vec::new(),
    };

    // Extra metadata-only functions (kept via `dead_strip(false)` for `__unwind_info` encoding check):
    //   - `f_simd_saved`: all GPRs `x19..=x28` + all FPRs `d8..=d15` + LSDA -> `0x5400_0F1F`!
    //   - `f_frameless_stack`: frameless with 64-byte stack -> `0x0200_4000` (`64/16 = 4 << 12`)!
    let nf_simd_saved = NativeFn {
        bytes: vec![],
        words: vec![STP_FP_LR_PRE, MOV_FP_SP, NOP, LDP_FP_LR_POST, RET],
        relocs: Vec::new(),
        unwind: NativeUnwind {
            frame_bytes: 160,
            saved_gpr_mask: 0x03FF,
            saved_fpr_mask: 0x00FF,
            has_fp_lr: true,
            frameless: false,
        },
        call_sites: vec![NativeCallSite { call_word: 2, lpad_word: 3, is_catch: false }],
    };
    let nf_frameless_stack = NativeFn {
        bytes: vec![],
        words: vec![sub_sp(64), add_sp(64), RET],
        relocs: Vec::new(),
        unwind: NativeUnwind {
            frame_bytes: 64,
            saved_gpr_mask: 0,
            saved_fpr_mask: 0,
            has_fp_lr: false,
            frameless: true,
        },
        call_sites: Vec::new(),
    };

    m.native_fns = vec![
        Some(nf_pers),
        Some(nf_main),
        Some(nf_catcher),
        Some(nf_thrower),
        Some(nf_simd_saved),
        Some(nf_frameless_stack),
    ];
    m.entry_func = f_main.0;
    m.names = vec![
        "_pers".into(),
        "_main".into(),
        "_catcher".into(),
        "_thrower".into(),
        "_simd_saved".into(),
        "_frameless_stack".into(),
    ];

    // Part A: Verify exact Apple `__unwind_info` encodings & gap-free LSDA in Mach-O bytes!
    let (img, _) = CpuBackend::new().compile_bytes(&m, "native_unwind").unwrap();
    let b = img.bytes();
    let (ents, lsda_idx) = unwind_entries(b);
    let encs: Vec<u32> = ents.iter().map(|e| e.1).collect();
    assert!(encs.contains(&0x5400_001F), "missing catcher encoding x19..=x28+LSDA in {encs:#x?}");
    assert!(encs.contains(&0x0400_001F), "missing thrower encoding x19..=x28 in {encs:#x?}");
    assert!(encs.contains(&0x5400_0F1F), "missing simd_saved encoding x19..=x28+d8..=d15+LSDA in {encs:#x?}");
    assert!(encs.contains(&0x0200_4000), "missing frameless 64B stack encoding in {encs:#x?}");
    assert_eq!(lsda_idx.len(), 2, "expected 2 LSDA entries (catcher + simd_saved)");
    // Verify catcher LSDA is completely gap-free from 0..fn_bytes and covers `_Unwind_Resume` with lp=0!
    let catcher_sites = parse_lsda_sites(b, lsda_idx[0].1 as usize);
    let catcher_fn_bytes = 4 * m.native_fns[f_catcher.0 as usize].as_ref().unwrap().words.len() as u64;
    assert_eq!(catcher_sites.first().unwrap().0, 0, "LSDA must start at 0");
    for pair in catcher_sites.windows(2) {
        assert_eq!(pair[0].0 + pair[0].1, pair[1].0, "LSDA must have zero gaps: {catcher_sites:?}");
    }
    let last = catcher_sites.last().unwrap();
    assert_eq!(last.0 + last.1, catcher_fn_bytes, "LSDA must reach end of function");
    assert_eq!(last.2, 0, "trailing _Unwind_Resume region must have lp = 0");
    assert!(catcher_sites.iter().any(|s| s.2 == lpad_byte_off as u64 && s.3 == 1), "missing catch site");

    // Part B: LIVE Apple Silicon Mach-O binary execution with REAL `_Unwind_RaiseException`!
    let bin = tmp_path("native_unwind", "");
    CpuBackend::new().dead_strip(true).compile(&m, &bin).unwrap();
    assert_eq!(run_bin(&bin), 55, "Apple libunwind must restore all 10 registers x19..=x28 (sum 1..=10 = 55)!");

    // Part C: LIVE `JitImage` in-memory execution with REAL DWARF `.eh_frame` + `__register_frame`!
    let mut jit = JitImage::load(&m, JitConfig { dead_strip: true, register_unwind: true, ..Default::default() })
        .unwrap();
    assert!(jit.stats.registered_fdes >= 4);
    assert_eq!(
        jit.run(&[]).unwrap(),
        55,
        "JitImage DWARF .eh_frame must restore all 10 registers x19..=x28 (sum 1..=10 = 55)!"
    );
}

/// 6. `libout` Mach-O staticlib (`.a` with `ARM64_RELOC_BRANCH26` + GOT + rodata + compact unwind) AND
///    Mach-O cdylib (`.dylib` loaded live via `dlopen` + `dlsym` and called in-process!).
#[test]
fn native_staticlib_and_cdylib() {
    let ctx = MetalContext::empty().unwrap();
    let mut m = ModuleBuf::new(&ctx, Caps { ops: 8, funcs: 4, blocks: 4 }).unwrap();
    let f_api = m.declare_func();
    let f_helper = m.declare_func();

    m.imports = vec!["_strlen".into()];
    m.rodata.extend_from_slice(b"hello_native\0\0\0\0"); // len = 12

    // `api(x0)`: returns `helper(x0) + strlen("hello_native")` = `(x0 * 3) + 12`.
    let mut w = Vec::new();
    let mut rels = Vec::new();
    w.push(sub_sp(32));
    w.push(stp_sp(29, 30, 16));
    w.push(add_imm(29, 31, 16));
    w.push(stp_fp(20, 19, -16));
    let w_call = w.len() as u32;
    w.push(BL);
    rels.push(NativeReloc::CallFunc { word: w_call, func: f_helper.0, is_tail: false });
    w.push(mov_reg(19, 0));
    let w_ro = w.len() as u32;
    w.push(adrp(0));
    w.push(add_imm(0, 0, 0));
    rels.push(NativeReloc::RodataAddr { word: w_ro, off: 0 });
    let w_ext = w.len() as u32;
    w.push(adrp(16));
    w.push(ldr_uoff(16, 16, 0));
    w.push(blr(16));
    rels.push(NativeReloc::CallExt { word: w_ext, import: 0, is_tail: false });
    w.push(add_reg(0, 0, 19));
    w.push(ldp_fp(20, 19, -16));
    w.push(ldp_sp(29, 30, 16));
    w.push(add_sp(32));
    w.push(RET);

    let nf_api = NativeFn {
        bytes: vec![],
        words: w,
        relocs: rels,
        unwind: NativeUnwind { frame_bytes: 32, saved_gpr_mask: 0b11, has_fp_lr: true, ..Default::default() },
        call_sites: Vec::new(),
    };
    let nf_helper = NativeFn {
        bytes: vec![],
        words: vec![movz(9, 3), mul_reg(0, 0, 9), RET],
        relocs: Vec::new(),
        unwind: NativeUnwind { frameless: true, has_fp_lr: false, ..Default::default() },
        call_sites: Vec::new(),
    };

    m.native_fns = vec![Some(nf_api), Some(nf_helper)];
    m.entry_func = FuncId(0).0;
    m.exports = vec![("concorde_native_api".into(), f_api.0)];
    m.names = vec!["_concorde_native_api".into(), "_concorde_native_helper".into()];

    // Part A: Staticlib `.a` (verify valid BSD archive wrapping `MH_OBJECT` with `_concorde_native_api` symbol).
    let ar_path = tmp_path("native_staticlib", ".a");
    compile_macho_arm64_staticlib_collect(&m, &ar_path, true).unwrap();
    let ar = std::fs::read(&ar_path).unwrap();
    let _ = std::fs::remove_file(&ar_path);
    assert!(ar.starts_with(b"!<arch>\n"), "expected BSD archive");
    assert!(ar.windows(20).any(|w| w == b"_concorde_native_api"), "missing exported symbol in staticlib .a");

    // Part B: Cdylib `.dylib` loaded LIVE via `dlopen` + `dlsym` and executed in-process!
    unsafe extern "C" {
        fn dlopen(path: *const c_char, mode: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
        fn dlclose(handle: *mut c_void) -> c_int;
    }
    let dylib = tmp_path("native_cdylib", ".dylib");
    // Once more with thread-locals that take more pages in memory than in the file: what follows them has to move.
    for zeroed in [0, 40_000] {
        if zeroed > 0 {
            m.add_tlv(None, zeroed, 16);
        }
        compile_macho_arm64_cdylib_collect(&m, &dylib, true).unwrap();
        let cpath = CString::new(dylib.as_str()).unwrap();
        let csym = CString::new("concorde_native_api").unwrap();
        // SAFETY: valid signed arm64 Mach-O dylib exporting `extern "C" fn(u64) -> u64`.
        let res = unsafe {
            let h = dlopen(cpath.as_ptr(), 1);
            assert!(!h.is_null(), "dlopen({dylib}) failed");
            let p = dlsym(h, csym.as_ptr());
            assert!(!p.is_null(), "dlsym(concorde_native_api) failed");
            let f: extern "C" fn(u64) -> u64 = std::mem::transmute(p);
            let r = f(10);
            dlclose(h);
            r
        };
        let _ = std::fs::remove_file(&dylib);
        assert_eq!(res, 42, "10 * 3 + strlen(\"hello_native\") == 42");
    }
}

/// 7. Regression for Wave 63B Bug #1: ICF-aliased `FuncId`s sharing one `OP_PROLOGUE` where one alias is a
///    `NativeFn` (having inlined `f_helper` away!) and the other alias is a stencil fallback (`None`) whose IR ops
///    still call `f_helper`, PLUS a stale pre-opt `m.strip_plan` (`native_live == []`).
#[test]
fn icf_aliased_native_and_stencil_fallback_with_inlined_callee_and_stale_strip_plan() {
    use concorde_codegen::strip::Funcs;

    let ctx = MetalContext::empty().unwrap();
    let mut m = ModuleBuf::new(&ctx, Caps { ops: 256, funcs: 8, blocks: 16 }).unwrap();
    let f_main = m.declare_func();
    let f_helper = m.declare_func();
    let f_icf_stencil = m.declare_func();
    let f_icf_native = m.declare_func();

    // `f_helper(x) = x + 10` (stencil IR)
    {
        let mut fb = FuncBuilder::new(&mut m, f_helper, 32);
        let x = fb.params(&[TY_I64])[0];
        let ten = fb.konst_new(TY_I64, 10);
        let r = fb.bin_new(concorde_codegen::opcodes::OP_ADD, TY_I64, x, ten);
        fb.ret_val(TY_I64, r);
        fb.finish();
    }
    // `f_icf_stencil(x) = f_helper(x)` (stencil IR), and `f_icf_native` shares the exact same `func_first_op` (ICF)!
    {
        let mut fb = FuncBuilder::new(&mut m, f_icf_stencil, 32);
        let x = fb.params(&[TY_I64])[0];
        let r = fb.call(f_helper, &[(TY_I64, x)], Some(TY_I64)).unwrap();
        fb.ret_val(TY_I64, r);
        fb.finish();
    }
    let shared_op0 = m.func_first_op.as_slice()[f_icf_stencil.0 as usize];
    m.func_first_op.as_mut_slice()[f_icf_native.0 as usize] = shared_op0;

    // `f_main()` calls ONLY `f_icf_native(32)` -> 42.
    {
        let mut fb = FuncBuilder::new(&mut m, f_main, 32);
        let v = fb.konst_new(TY_I64, 32);
        let r = fb.call(f_icf_native, &[(TY_I64, v)], Some(TY_I64)).unwrap();
        fb.ret_val(TY_I64, r);
        fb.finish();
    }
    m.entry_func = f_main.0;
    m.names = vec!["_main".into(), "_helper".into(), "_icf_stencil".into(), "_icf_native".into()];

    // Attach a STALE pre-opt `strip_plan` computed BEFORE `m.native_fns` is populated (`native_live.is_empty()`!).
    m.strip_plan = Some(Box::new(Funcs::reachable(&m)));

    // Now `concorde-opt` compiles `f_icf_native` to a `NativeFn` that INLINED `f_helper` (no `CallFunc(f_helper)`!),
    // while `f_icf_stencil` stays `None` (stencil fallback whose IR ops still call `f_helper`!).
    m.native_fns = vec![None; m.n_funcs];
    m.native_fns[f_icf_native.0 as usize] = Some(NativeFn {
        bytes: vec![],
        words: vec![add_imm(0, 0, 10), RET],
        relocs: Vec::new(),
        unwind: NativeUnwind { frameless: true, has_fp_lr: false, ..Default::default() },
        call_sites: Vec::new(),
    });

    // Case A: `f_main` calls ONLY `f_icf_native` -> `f_icf_stencil` & `f_helper` are dead-stripped cleanly (no `bad: true`!).
    let bin_a = tmp_path("icf_only_native", "");
    let tm_a = CpuBackend::new().dead_strip(true).compile(&m, &bin_a).unwrap();
    assert_eq!(tm_a.kept_funcs, 2, "only _main and _icf_native should be kept");
    assert_eq!(run_bin(&bin_a), 42);
    let mut jit_a = JitImage::load(&m, JitConfig { dead_strip: true, ..Default::default() }).unwrap();
    assert_eq!(jit_a.run(&[]).unwrap(), 42);

    // Case B: `f_main2` calls BOTH `f_icf_native(12)` AND `f_icf_stencil(20)` -> `f_icf_stencil` (sharing `shared_op0`
    // with canonical `NativeFn` `f_icf_native`) redirects straight to `f_icf_native` with zero duplicate stencil code,
    // so `f_helper` (inlined away by `f_icf_native`) is cleanly dead-stripped too!
    let f_main2 = m.declare_func();
    {
        let mut fb = FuncBuilder::new(&mut m, f_main2, 32);
        let a = fb.konst_new(TY_I64, 12);
        let r1 = fb.call(f_icf_native, &[(TY_I64, a)], Some(TY_I64)).unwrap();
        let b = fb.konst_new(TY_I64, 20);
        let r2 = fb.call(f_icf_stencil, &[(TY_I64, b)], Some(TY_I64)).unwrap();
        let sum = fb.bin_new(concorde_codegen::opcodes::OP_ADD, TY_I64, r1, r2);
        fb.ret_val(TY_I64, sum);
        fb.finish();
    }
    m.native_fns.push(None);
    m.names.push("_main2".into());
    m.entry_func = f_main2.0;

    let bin_b = tmp_path("icf_both_native_and_stencil", "");
    let tm_b = CpuBackend::new().dead_strip(true).compile(&m, &bin_b).unwrap();
    assert_eq!(tm_b.kept_funcs, 2, "only _main2 and canonical _icf_native should be kept (zero duplicate stencil)");
    assert_eq!(run_bin(&bin_b), 52); // (12 + 10) + (20 + 10) = 52
    let mut jit_b = JitImage::load(&m, JitConfig { dead_strip: true, ..Default::default() }).unwrap();
    assert_eq!(jit_b.run(&[]).unwrap(), 52);
}

/// 8. Regression for Wave 64 Bug B (`#1856`/`#1857`): ICF-aliased `fid_1` (lower ID, `native_fns == None`) sharing
///    non-zero `OP_PROLOGUE` with `fid_2` (higher ID, `native_fns == Some(nf)`):
///    - Calling ONLY `fid_1` redirects to `fid_2`, keeps `fid_2`'s `NativeReloc` callees live, emits ONLY ONE native
///      copy (0 stencil bytes for `fid_1`), gives both symbols the exact same `__TEXT.__text` address, and executes
///      `fid_2`'s native body live in both Mach-O and `JitImage` (under both `dead_strip(true)` and `dead_strip(false)`
///      and with `m.func_order` listing `fid_1` before `fid_2`).
#[test]
fn icf_stencil_alias_redirects_to_canonical_native_fn_zero_duplicate_bytes() {
    let ctx = MetalContext::empty().unwrap();
    let mut m = ModuleBuf::new(&ctx, Caps { ops: 256, funcs: 8, blocks: 16 }).unwrap();
    let f_stencil_only = m.declare_func(); // fid 0 (placed at op0 = 0, called only by stencil IR of fid_1)
    let f_icf_alias = m.declare_func();    // fid 1 (`native_fns == None`, lower ID, placed at shared_op0 > 0)
    let f_icf_native = m.declare_func();   // fid 2 (`native_fns == Some`, higher ID, shares shared_op0 > 0)
    let f_native_dep = m.declare_func();   // fid 3 (`native_fns == Some`, called ONLY by fid 2 via NativeReloc)
    let f_main = m.declare_func();         // fid 4 (calls ONLY fid 1!)

    // `f_stencil_only(x) = x + 99` (occupies op 0 so `f_icf_alias` gets `shared_op0 > 0`; would return 114 if called!)
    {
        let mut fb = FuncBuilder::new(&mut m, f_stencil_only, 32);
        let x = fb.params(&[TY_I64])[0];
        let c = fb.konst_new(TY_I64, 99);
        let r = fb.bin_new(concorde_codegen::opcodes::OP_ADD, TY_I64, x, c);
        fb.ret_val(TY_I64, r);
        fb.finish();
    }
    // `f_icf_alias(x)` stencil IR calls `f_stencil_only(x)` (different observable result than `f_icf_native` so the
    // test proves at runtime that `fid_1` genuinely executed `fid_2`'s native code rather than stencil IR!).
    {
        let mut fb = FuncBuilder::new(&mut m, f_icf_alias, 32);
        let x = fb.params(&[TY_I64])[0];
        let r = fb.call(f_stencil_only, &[(TY_I64, x)], Some(TY_I64)).unwrap();
        fb.ret_val(TY_I64, r);
        fb.finish();
    }
    let shared_op0 = m.func_first_op.as_slice()[f_icf_alias.0 as usize];
    assert!(shared_op0 > 0, "shared ICF prologue offset must be > 0");
    m.func_first_op.as_mut_slice()[f_icf_native.0 as usize] = shared_op0;

    // `f_main()` calls ONLY `f_icf_alias(15)` -> expects `f_icf_native(15) = f_native_dep(15) + 1 = 31`!
    {
        let mut fb = FuncBuilder::new(&mut m, f_main, 32);
        let v = fb.konst_new(TY_I64, 15);
        let r = fb.call(f_icf_alias, &[(TY_I64, v)], Some(TY_I64)).unwrap();
        fb.ret_val(TY_I64, r);
        fb.finish();
    }

    // `f_icf_native(x0)`: saves fp/lr, calls `f_native_dep(x0)`, adds 1, returns.
    let nf_icf = NativeFn {
        bytes: vec![],
        words: vec![STP_FP_LR_PRE, MOV_FP_SP, BL, add_imm(0, 0, 1), LDP_FP_LR_POST, RET],
        relocs: vec![NativeReloc::CallFunc { word: 2, func: f_native_dep.0, is_tail: false }],
        unwind: NativeUnwind { frame_bytes: 16, has_fp_lr: true, ..Default::default() },
        call_sites: Vec::new(),
    };
    // `f_native_dep(x0)`: frameless `add x0, x0, x0; ret` (`x * 2`).
    let nf_dep = NativeFn {
        bytes: vec![],
        words: vec![add_reg(0, 0, 0), RET],
        relocs: Vec::new(),
        unwind: NativeUnwind { frameless: true, has_fp_lr: false, ..Default::default() },
        call_sites: Vec::new(),
    };

    m.native_fns = vec![None; m.n_funcs];
    m.native_fns[f_icf_native.0 as usize] = Some(nf_icf);
    m.native_fns[f_native_dep.0 as usize] = Some(nf_dep);
    m.entry_func = f_main.0;
    m.names = vec![
        "_stencil_only".into(),
        "_icf_alias".into(),
        "_icf_native".into(),
        "_native_dep".into(),
        "_main".into(),
    ];
    // Put `f_icf_alias` BEFORE `f_icf_native` in `func_order` to prove ordering never emits a stencil first!
    m.func_order = vec![f_main.0, f_icf_alias.0, f_native_dep.0];

    // 1. `dead_strip(true)`: ONLY `_main`, `_icf_native`, and `_native_dep` kept (3 funcs, 0 stencil copy of alias!).
    let bin_strip = tmp_path("icf_alias_redir_strip", "");
    let tm_strip = CpuBackend::new().dead_strip(true).compile(&m, &bin_strip).unwrap();
    assert_eq!(tm_strip.kept_funcs, 3, "expected only _main, _icf_native, and _native_dep");
    let bytes = std::fs::read(&bin_strip).unwrap();
    let syms = macho_symtab(&bytes);
    let addr = |name: &str| syms.iter().find(|(n, _)| n == name).map(|&(_, v)| v);
    // `LC_SYMTAB` deduplicates symbols sharing the exact same `__TEXT.__text` word offset (keeping lowest fid), so
    // seeing `_icf_alias` present, `_icf_native` deduped away, and `syms.len() == 3` proves both map to the exact
    // same single emitted `NativeFn` entry point!
    assert_eq!(syms.len(), 3, "expected 3 deduplicated symbols (_main, _icf_alias/_icf_native, _native_dep): {syms:?}");
    assert!(addr("_icf_alias").is_some(), "_icf_alias symbol missing");
    assert_eq!(addr("_icf_native"), None, "_icf_native should share word_off with _icf_alias and dedup in LC_SYMTAB");
    assert_eq!(addr("_stencil_only"), None, "dead stencil-only callee must be stripped");
    assert_eq!(run_bin(&bin_strip), 31, "calling fid_1 must execute fid_2 native body (15 * 2 + 1 = 31)");

    // 2. `JitImage` with `dead_strip(true)` and `dead_strip(false)`.
    let mut jit_s = JitImage::load(&m, JitConfig { dead_strip: true, ..Default::default() }).unwrap();
    assert_eq!(jit_s.run(&[]).unwrap(), 31);
    let mut jit_ns = JitImage::load(&m, JitConfig { dead_strip: false, ..Default::default() }).unwrap();
    assert_eq!(jit_ns.run(&[]).unwrap(), 31);

    // 3. `dead_strip(false)`: `_icf_alias` STILL deduplicates onto `_icf_native` (4 funcs, not 5!).
    let bin_nostrip = tmp_path("icf_alias_redir_nostrip", "");
    let tm_nostrip = CpuBackend::new().dead_strip(false).compile(&m, &bin_nostrip).unwrap();
    assert_eq!(tm_nostrip.kept_funcs, 4, "even without dead_strip, _icf_alias must alias _icf_native (not emit 5th fn)");
    assert_eq!(run_bin(&bin_nostrip), 31);
}

/// 9. Post-Opt Native ARM64 Machine-Code ICF (`plan_native_layout`):
///    - Folds identical non-recursive `NativeFn`s (`f_leaf_a`, `f_leaf_b`) -> 1 copy.
///    - Folds identical self-recursive `NativeFn`s (`f_rec_a`, `f_rec_b`) via `SELF` normalization -> 1 copy.
///    - Transitive multi-round ICF folds identical wrappers calling folded callees (`f_wrap_a`, `f_wrap_b`) -> 1 copy.
///    - Preserves pointer identity for address-taken `NativeReloc::FuncAddr` functions (`&f_pin_a != &f_pin_b`),
///      while still folding an identical unpinned duplicate (`f_unpinned_same_as_pin`) into the pinned canonical!
///    - Verifies exact `kept_funcs`, exact `__text` byte size (0 duplicate bytes), and LIVE Mach-O + `JitImage` exec.
#[test]
fn post_opt_native_icf_folds_identical_recursive_and_transitive_preserves_pinned_identity() {
    let ctx = MetalContext::empty().unwrap();
    let mut m = ModuleBuf::new(&ctx, Caps { ops: 8, funcs: 16, blocks: 8 }).unwrap();

    let f_main = m.declare_func();              // 0 (pinned: entry_func)
    let f_leaf_a = m.declare_func();            // 1 (unpinned: x + 3)
    let f_leaf_b = m.declare_func();            // 2 (unpinned duplicate of 1 -> folds into 1)
    let f_wrap_a = m.declare_func();            // 3 (unpinned: calls f_leaf_a)
    let f_wrap_b = m.declare_func();            // 4 (unpinned: calls f_leaf_b -> transitive round 2 folds into 3)
    let f_rec_a = m.declare_func();             // 5 (unpinned self-recursive: sum(n) = n*(n+1)/2)
    let f_rec_b = m.declare_func();             // 6 (unpinned self-recursive duplicate -> folds into 5)
    let f_unpinned_dup = m.declare_func();      // 7 (unpinned, appears BEFORE f_pin_a; identical to f_pin_a -> promotes f_pin_a!)
    let f_pin_a = m.declare_func();             // 8 (pinned via FuncAddr: x + 7)
    let f_pin_b = m.declare_func();             // 9 (pinned via FuncAddr: x + 7 -> MUST keep distinct address from f_pin_a!)

    let make_leaf = |k: u32| NativeFn {
        bytes: vec![],
        words: vec![add_imm(0, 0, k), RET],
        relocs: Vec::new(),
        unwind: NativeUnwind { frameless: true, has_fp_lr: false, ..Default::default() },
        call_sites: Vec::new(),
    };
    let make_wrap = |callee: u32| NativeFn {
        bytes: vec![],
        words: vec![STP_FP_LR_PRE, MOV_FP_SP, BL, add_imm(0, 0, 1), LDP_FP_LR_POST, RET],
        relocs: vec![NativeReloc::CallFunc { word: 2, func: callee, is_tail: false }],
        unwind: NativeUnwind { frame_bytes: 16, has_fp_lr: true, ..Default::default() },
        call_sites: Vec::new(),
    };
    // Self-recursive `sum(n)`:
    //   0: cbz x0, +7 (returns 0)
    //   1: sub sp, sp, #32
    //   2: stp x29, x30, [sp, #16]
    //   3: add x29, sp, #16
    //   4: stp x20, x19, [x29, #-16]
    //   5: mov x19, x0
    //   6: sub x0, x0, #1 (`0xD100_0400`)
    //   7: bl self
    //   8: add x0, x0, x19
    //   9: ldp x20, x19, [x29, #-16]
    //  10: ldp x29, x30, [sp, #16]
    //  11: add sp, sp, #32
    //  12: ret
    let make_rec_sum = |self_fid: u32| {
        let w = vec![
            0xB400_0180, // cbz x0, +12 words (word 12 = ret; x0 is already 0!)
            sub_sp(32),
            stp_sp(29, 30, 16),
            add_imm(29, 31, 16),
            stp_fp(20, 19, -16),
            mov_reg(19, 0),
            0xD100_0400, // sub x0, x0, #1
            BL,          // word 7: CallFunc(self_fid)
            add_reg(0, 0, 19),
            ldp_fp(20, 19, -16),
            ldp_sp(29, 30, 16),
            add_sp(32),
            RET,
        ];
        NativeFn {
            bytes: vec![],
            words: w,
            relocs: vec![NativeReloc::CallFunc { word: 7, func: self_fid, is_tail: false }],
            unwind: NativeUnwind { frame_bytes: 32, saved_gpr_mask: 0b11, has_fp_lr: true, ..Default::default() },
            call_sites: Vec::new(),
        }
    };

    // `main()`:
    //   sum = wrap_a(1)       // (1 + 3) + 1 = 5
    //       + wrap_b(2)       // (2 + 3) + 1 = 6   (sum = 11)
    //       + rec_a(4)        // 4+3+2+1     = 10  (sum = 21)
    //       + rec_b(5)        // 5+4+3+2+1   = 15  (sum = 36)
    //       + unpinned_dup(3) // 3 + 7       = 10  (sum = 46)
    //       + (&pin_a != &pin_b ? 10 : 0)          (sum = 56)
    //       + indirect_call(pin_a, 1) // 1+7 = 8   (sum = 64)
    //       + indirect_call(pin_b, 2) // 2+7 = 9   (sum = 73)
    let nf_main = {
        let mut w = Vec::new();
        let mut rels = Vec::new();
        w.push(sub_sp(48));
        w.push(stp_sp(29, 30, 32));
        w.push(add_imm(29, 31, 32));
        w.push(stp_fp(20, 19, -16));
        w.push(stp_fp(22, 21, -32));
        w.push(movz(19, 0));

        let call_add = |w: &mut Vec<u32>, rels: &mut Vec<NativeReloc>, arg: u16, fid: u32| {
            w.push(movz(0, arg));
            let cw = w.len() as u32;
            w.push(BL);
            rels.push(NativeReloc::CallFunc { word: cw, func: fid, is_tail: false });
            w.push(add_reg(19, 19, 0));
        };
        call_add(&mut w, &mut rels, 1, f_wrap_a.0);
        call_add(&mut w, &mut rels, 2, f_wrap_b.0);
        call_add(&mut w, &mut rels, 4, f_rec_a.0);
        call_add(&mut w, &mut rels, 5, f_rec_b.0);
        call_add(&mut w, &mut rels, 3, f_unpinned_dup.0);

        // Take addresses of `f_pin_a` (x20) and `f_pin_b` (x21), assert `x20 != x21` -> add 10!
        let fa_a = w.len() as u32;
        w.push(adrp(20));
        w.push(add_imm(20, 20, 0));
        rels.push(NativeReloc::FuncAddr { word: fa_a, func: f_pin_a.0 });

        let fa_b = w.len() as u32;
        w.push(adrp(21));
        w.push(add_imm(21, 21, 0));
        rels.push(NativeReloc::FuncAddr { word: fa_b, func: f_pin_b.0 });

        // `subs x9, x20, x21; cbz x9, +2; add x19, x19, #10`
        w.push(0xEB15_0289); // subs x9, x20, x21
        w.push(0xB400_0049); // cbz x9, +2 words
        w.push(add_imm(19, 19, 10));

        // Indirect calls through `x20` (`pin_a(1) = 8`) and `x21` (`pin_b(2) = 9`).
        w.push(movz(0, 1));
        w.push(blr(20));
        w.push(add_reg(19, 19, 0));
        w.push(movz(0, 2));
        w.push(blr(21));
        w.push(add_reg(19, 19, 0));

        w.push(mov_reg(0, 19));
        w.push(ldp_fp(22, 21, -32));
        w.push(ldp_fp(20, 19, -16));
        w.push(ldp_sp(29, 30, 32));
        w.push(add_sp(48));
        w.push(RET);

        NativeFn {
            bytes: vec![],
            words: w,
            relocs: rels,
            unwind: NativeUnwind { frame_bytes: 48, saved_gpr_mask: 0b1111, has_fp_lr: true, ..Default::default() },
            call_sites: Vec::new(),
        }
    };

    let main_words = nf_main.words.len();
    let rec_start = ((main_words + 2 + 6) + 3) & !3; // `f_rec_a` is 13 words (>= 12) -> 16B-aligned!
    let expected_unique_words = rec_start + 13 + 2 + 2; // main + leaf + wrap + pad + rec + pin_a + pin_b

    m.native_fns = vec![
        Some(nf_main),
        Some(make_leaf(3)),
        Some(make_leaf(3)),
        Some(make_wrap(f_leaf_a.0)),
        Some(make_wrap(f_leaf_b.0)),
        Some(make_rec_sum(f_rec_a.0)),
        Some(make_rec_sum(f_rec_b.0)),
        Some(make_leaf(7)),
        Some(make_leaf(7)),
        Some(make_leaf(7)),
    ];
    m.entry_func = f_main.0;
    m.names = vec![
        "_main".into(),
        "_leaf_a".into(),
        "_leaf_b".into(),
        "_wrap_a".into(),
        "_wrap_b".into(),
        "_rec_a".into(),
        "_rec_b".into(),
        "_unpinned_dup".into(),
        "_pin_a".into(),
        "_pin_b".into(),
    ];

    // 1. Live signed Mach-O binary: 10 declared functions -> 6 unique emitted functions (4 duplicates eliminated!).
    let bin = tmp_path("post_opt_native_icf", "");
    let tm = CpuBackend::new().dead_strip(true).compile(&m, &bin).unwrap();
    assert_eq!(tm.kept_funcs, 6, "expected 6 unique emitted NativeFns (4 folded duplicates), got {}", tm.kept_funcs);
    assert_eq!(
        tm.text_bytes,
        expected_unique_words * 4,
        "expected zero duplicate code bytes ({} B), got {} B",
        expected_unique_words * 4,
        tm.text_bytes
    );
    assert_eq!(run_bin(&bin), 73, "Mach-O execution with folded leaf, recursive, transitive & pinned funcs must return 73");

    // 2. Live in-memory `JitImage`: exact same result & zero duplicate bytes!
    let mut jit = JitImage::load(&m, JitConfig { dead_strip: true, ..Default::default() }).unwrap();
    assert_eq!(jit.run(&[]).unwrap(), 73, "JitImage execution must return 73");
}

/// 10. Wave 68 Lane 3: True 16-byte (`0 mod 16`) hardware alignment for all `>= 12`-word `NativeFn`s in BOTH
///     Mach-O (`LC_SYMTAB` virtual addresses + ARM64 `nop` gap words in `__text`) AND live `JitImage`!
#[test]
fn native_fn_16_byte_alignment_macho_and_jit() {
    use concorde_codegen::patch::sym_hash;

    let ctx = MetalContext::empty().unwrap();
    let mut m = ModuleBuf::new(&ctx, Caps { ops: 8, funcs: 8, blocks: 8 }).unwrap();

    let f_main = m.declare_func();  // 0: 7 words (< 12, leaves cursor at 7 -> 1 mod 4!)
    let f_big1 = m.declare_func();  // 1: 13 words (>= 12 -> must align to 16B with 1 NOP!)
    let f_tiny = m.declare_func();  // 2: 2 words (< 12, leaves cursor at 23 -> 3 mod 4!)
    let f_big2 = m.declare_func();  // 3: 14 words (>= 12 -> must align to 16B with 1 NOP!)

    // `f_big1`: 13 words (`12` add_imm #1 + `ret`) -> returns `x0 + 12`.
    let mut big1_w = vec![add_imm(0, 0, 1); 12];
    big1_w.push(RET);
    // `f_big2`: 14 words (`13` add_imm #2 + `ret`) -> returns `x0 + 26`.
    let mut big2_w = vec![add_imm(0, 0, 2); 13];
    big2_w.push(RET);
    // `f_tiny`: 2 words -> returns `x0 + 3`.
    let tiny_w = vec![add_imm(0, 0, 3), RET];
    // `f_main`: 9 words (< 12) calling `f_big1(0)` -> `f_tiny(...)` -> `f_big2(...)` -> `12 + 3 + 26 = 41`.
    let main_w = vec![
        STP_FP_LR_PRE,
        MOV_FP_SP,
        movz(0, 0),
        BL, // f_big1
        BL, // f_tiny
        BL, // f_big2
        LDP_FP_LR_POST,
        RET,
        NOP, // 9 words total (1 mod 4 -> forces 3 NOP alignment pad before f_big1!)
    ];

    m.native_fns = vec![
        Some(NativeFn {
            bytes: vec![],
            words: main_w,
            relocs: vec![
                NativeReloc::CallFunc { word: 3, func: f_big1.0, is_tail: false },
                NativeReloc::CallFunc { word: 4, func: f_tiny.0, is_tail: false },
                NativeReloc::CallFunc { word: 5, func: f_big2.0, is_tail: false },
            ],
            unwind: NativeUnwind { frame_bytes: 16, has_fp_lr: true, ..Default::default() },
            call_sites: Vec::new(),
        }),
        Some(NativeFn { words: big1_w, ..Default::default() }),
        Some(NativeFn { words: tiny_w, ..Default::default() }),
        Some(NativeFn { words: big2_w, ..Default::default() }),
    ];
    m.entry_func = f_main.0;
    m.names = vec!["_main".into(), "_big1".into(), "_tiny".into(), "_big2".into()];

    // 1. Mach-O binary: verify `LC_SYMTAB` addresses for `_big1` and `_big2` are `0 mod 16`, gap words are `NOP`, and exec = 41!
    let (img, _) = CpuBackend::new().dead_strip(true).compile_bytes(&m, "align16").unwrap();
    let b = img.bytes();
    let syms = macho_symtab(b);
    let addr = |name: &str| syms.iter().find(|(n, _)| n == name).map(|x| x.1).expect(name);
    let a_main = addr("_main");
    let a_big1 = addr("_big1");
    let a_big2 = addr("_big2");
    assert_eq!(a_main % 16, 0, "__text base / _main must be 16-byte aligned, got {a_main:#x}");
    assert_eq!(a_big1 % 16, 0, "_big1 (13 words >= 12) must be 16-byte aligned, got {a_big1:#x}");
    assert_eq!(a_big2 % 16, 0, "_big2 (14 words >= 12) must be 16-byte aligned, got {a_big2:#x}");

    // Verify padding words immediately preceding `_big1` in `__text` are ARM64 `NOP` (`0xD503_201F`)!
    let (text_off, _) = macho_section(b, "__text").unwrap();
    for pad_w in 9..12usize {
        assert_eq!(u32_at(b, text_off + pad_w * 4), NOP, "expected ARM64 NOP at alignment pad word {pad_w}");
    }

    let bin = tmp_path("align16", "");
    CpuBackend::new().dead_strip(true).compile(&m, &bin).unwrap();
    assert_eq!(run_bin(&bin), 41);

    // 2. Live `JitImage`: verify live `MAP_JIT` addresses of `_big1` and `_big2` are `0 mod 16` AND execution = 41!
    let mut jit = JitImage::load(&m, JitConfig { dead_strip: true, ..Default::default() }).unwrap();
    let j_big1 = jit.fn_addr(sym_hash("_big1")).expect("jit _big1");
    let j_big2 = jit.fn_addr(sym_hash("_big2")).expect("jit _big2");
    assert_eq!(j_big1 % 16, 0, "JitImage _big1 must be 16-byte aligned, got {j_big1:#x}");
    assert_eq!(j_big2 % 16, 0, "JitImage _big2 must be 16-byte aligned, got {j_big2:#x}");
    assert_eq!(jit.run(&[]).unwrap(), 41);
}
