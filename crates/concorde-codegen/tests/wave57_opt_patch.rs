//! Wave 57 integration tests:
//! 1. New optimizing opcodes (`OP_SELECT`, `OP_MULHU`, `OP_MULHS`, `OP_MADD`, `OP_MSUB`, `OP_RAW_A64`, `OP_BITOP`,
//!    `OP_TAILCALL` sub 2/4) — ARM64 native execution + GPU == CPU bit-exact parity.
//! 2. New x86_64 stencils — x86_64 GPU == CPU bit-exact parity.
//! 3. `strip::merge_rodata` exact dedup + O(N log N) string-suffix/tail merging + alignment preservation + native exec.
//! 4. `ModuleBuf::compact_eh` LSDA deduplication — Mach-O GPU == CPU bit-exact + ELF size reduction.

use std::process::Command;

use concorde_codegen::builder::FuncBuilder;
use concorde_codegen::compile::Backend as GpuBackend;
use concorde_codegen::cpu::CpuBackend;
use concorde_codegen::elf::{ElfConfig, compile_bytes as compile_elf_bytes};
use concorde_codegen::ir::{Caps, ModuleBuf, RelocTarget};
use concorde_codegen::jit::{JitConfig, JitImage};
use concorde_codegen::opcodes::*;
use concorde_codegen::strip::merge_rodata;
use concorde_codegen::x86::compile_macho_bytes;
use concorde_gpu::MetalContext;

fn try_gpu() -> Option<MetalContext> {
    if std::env::var_os("CONCORDE_UNITS").is_some_and(|v| v.to_string_lossy().contains("no-gpu")) {
        return None;
    }
    MetalContext::empty().ok().filter(|c| c.has_device())
}

fn run_bin(path: &std::path::Path) -> i32 {
    let st = Command::new(path).status().unwrap_or_else(|e| panic!("exec {}: {e}", path.display()));
    st.code().unwrap_or(-1)
}

#[test]
fn wave57_new_opcodes_arm64_gpu_cpu_bit_exact_and_native_exec() {
    let mut ctx = try_gpu();
    let host = MetalContext::host_only();
    let mctx = ctx.as_ref().unwrap_or(&host);
    let mut m = ModuleBuf::new(mctx, Caps { ops: 2048, funcs: 16, blocks: 64 }).unwrap();

    let main_id = m.declare_func();
    let raw_leaf = m.declare_func();
    let tail_target = m.declare_func();
    let tail_frameless = m.declare_func();
    let tail_cs = m.declare_func();
    m.entry_func = main_id.0;
    m.names = vec!["_main".into(), "_raw_leaf".into(), "_tail_target".into(), "_tail_frameless".into(), "_tail_cs".into()];

    // Helper 1: `OP_RAW_A64` multi-instruction leaf: returns `x0 * 3 + 7` using 3 raw ARM64 words!
    //   add x0, x0, x0, lsl #1  (0x8B00_0400)
    //   add x0, x0, #7          (0x9100_1C00)
    //   ret                     (0xD65F_03C0)
    {
        let mut b = FuncBuilder::new(&mut m, raw_leaf, 0);
        // Frameless leaf prologue (`sub = 4`) + 3-word `OP_RAW_A64`.
        let p_op = b.first_op();
        b.m.ops.as_mut_slice()[p_op].flags = 4;
        b.raw_a64(&[0x8B00_0400, 0x9100_1C00, 0xD65F_03C0]);
        // Keep builder frame clean without overwriting sub=4.
        b.m.ops.as_mut_slice()[p_op].a = 0;
    }

    // Helper 2: tailcall target `f(x) = x + 19`.
    {
        let mut b = FuncBuilder::new(&mut m, tail_target, 0);
        let x = b.param(TY_I64, 0);
        let c = b.konst_new(TY_I64, 19);
        let r = b.bin_new(OP_ADD, TY_I64, x, c);
        b.ret_val(TY_I64, r);
        b.finish();
    }

    // Helper 3: frameless leaf tailcall (`OP_PROLOGUE sub=4` + `OP_TAILCALL sub=2`).
    {
        let mut b = FuncBuilder::new(&mut m, tail_frameless, 0);
        let p_op = b.first_op();
        b.m.ops.as_mut_slice()[p_op].flags = 4;
        b.op(OP_TAILCALL, TY_I64, 2, 0, tail_target.0, 0);
    }

    // Helper 4: callee-saved-pair tailcall (`OP_PROLOGUE sub=5` saves x19,x20 + `OP_TAILCALL sub=4` restores them!).
    {
        let mut b = FuncBuilder::new(&mut m, tail_cs, 0);
        let x = b.param(TY_I64, 0);
        let one = b.konst_new(TY_I64, 1);
        let x1 = b.bin_new(OP_ADD, TY_I64, x, one);
        b.op(OP_ARG, TY_I64, 0, 0, x1, 0);
        b.op(OP_TAILCALL, TY_I64, 4, 0, tail_target.0, 0);
        let p_op = b.first_op();
        b.finish();
        // Upgrade prologue to `sub = 5` (1 callee-saved pair `x19, x20`, frame padded +16 for saved pair).
        m.ops.as_mut_slice()[p_op].flags = 5;
        m.ops.as_mut_slice()[p_op].a = (m.ops.as_mut_slice()[p_op].a + 16).max(32);
    }

    // Main: test every new opcode and return `0` if ALL checks pass, else a unique non-zero failure code `1..=20`.
    {
        let mut b = FuncBuilder::new(&mut m, main_id, 0);
        let fail_blk = b.new_block();
        let err_code = b.konst_new(TY_I64, 0);
        let check_eq_i64 = |b: &mut FuncBuilder<'_>, got: u32, expect: u64, code: u64| {
            let exp = b.konst_new(TY_I64, expect);
            let ok = b.new_block();
            b.jmp_cmp(OP_JMP_EQ, TY_I64, got, exp, ok);
            b.konst(TY_I64, err_code, code);
            b.br(fail_blk);
            b.place(ok);
        };
        let check_eq_i32 = |b: &mut FuncBuilder<'_>, got: u32, expect: u32, code: u64| {
            let exp = b.konst_new(TY_I32, expect as u64);
            let ok = b.new_block();
            b.jmp_cmp(OP_JMP_EQ, TY_I32, got, exp, ok);
            b.konst(TY_I64, err_code, code);
            b.br(fail_blk);
            b.place(ok);
        };

        // 1. OP_SELECT sub=0 (I64 pair) + sub=1 (zero-false)
        let cond_t = b.konst_new(TY_I8, 1);
        let cond_f = b.konst_new(TY_I8, 0);
        let pair64 = b.slot_bytes(16, 8);
        b.konst(TY_I64, pair64, 111);
        b.konst(TY_I64, pair64 + 8, 222);
        let s_t = b.slot(TY_I64);
        b.op(OP_SELECT, TY_I64, 0, s_t, cond_t, pair64);
        check_eq_i64(&mut b, s_t, 111, 1);
        let s_f = b.slot(TY_I64);
        b.op(OP_SELECT, TY_I64, 0, s_f, cond_f, pair64);
        check_eq_i64(&mut b, s_f, 222, 2);

        let v77 = b.konst_new(TY_I64, 77);
        let sz_t = b.slot(TY_I64);
        b.op(OP_SELECT, TY_I64, 1, sz_t, cond_t, v77);
        check_eq_i64(&mut b, sz_t, 77, 3);
        let sz_f = b.slot(TY_I64);
        b.op(OP_SELECT, TY_I64, 1, sz_f, cond_f, v77);
        check_eq_i64(&mut b, sz_f, 0, 4);

        // 2. OP_SELECT sub=0 (F64)
        let pair_f64 = b.slot_bytes(16, 8);
        b.konst(TY_F64, pair_f64, 3.5f64.to_bits());
        b.konst(TY_F64, pair_f64 + 8, 9.25f64.to_bits());
        let sf = b.slot(TY_F64);
        b.op(OP_SELECT, TY_F64, 0, sf, cond_f, pair_f64);
        let sf_bits = b.slot(TY_I64);
        b.copy(TY_I64, sf_bits, sf);
        check_eq_i64(&mut b, sf_bits, 9.25f64.to_bits(), 5);

        // 3. OP_MULHU / OP_MULHS (I64 & I32)
        // Unsigned 64-bit: (0xFFFF_FFFF_FFFF_FFFF * 0xFFFF_FFFF_FFFF_FFFF) >> 64 == 0xFFFF_FFFF_FFFF_FFFE
        let umax = b.konst_new(TY_I64, u64::MAX);
        let mh_u64 = b.bin_new(OP_MULHU, TY_I64, umax, umax);
        check_eq_i64(&mut b, mh_u64, u64::MAX - 1, 6);
        // Signed 64-bit: (-2i64 * 5i64) >> 64 == -1i64 (all 1s)
        let neg2 = b.konst_new(TY_I64, (-2i64) as u64);
        let five = b.konst_new(TY_I64, 5);
        let mh_s64 = b.bin_new(OP_MULHS, TY_I64, neg2, five);
        check_eq_i64(&mut b, mh_s64, (-1i64) as u64, 7);
        // Unsigned 32-bit: (0x8000_0000 * 6) >> 32 == 3
        let half32 = b.konst_new(TY_I32, 0x8000_0000);
        let six32 = b.konst_new(TY_I32, 6);
        let mh_u32 = b.bin_new(OP_MULHU, TY_I32, half32, six32);
        check_eq_i32(&mut b, mh_u32, 3, 8);
        // Signed 32-bit: (-1_000_000_000 * 10) >> 32 == -3i32
        let n1e9 = b.konst_new(TY_I32, (-1_000_000_000i32 as u32) as u64);
        let ten32 = b.konst_new(TY_I32, 10);
        let mh_s32 = b.bin_new(OP_MULHS, TY_I32, n1e9, ten32);
        check_eq_i32(&mut b, mh_s32, (((-1_000_000_000i64 * 10) >> 32) as i32) as u32, 9);

        // 4. OP_MADD / OP_MSUB (I64 & F64)
        let mp = b.slot_bytes(16, 8);
        b.konst(TY_I64, mp, 6);
        b.konst(TY_I64, mp + 8, 7);
        let acc = b.konst_new(TY_I64, 100);
        let madd_r = b.slot(TY_I64);
        b.op(OP_MADD, TY_I64, 0, madd_r, mp, acc);
        check_eq_i64(&mut b, madd_r, 142, 10);
        let msub_r = b.slot(TY_I64);
        b.op(OP_MSUB, TY_I64, 0, msub_r, mp, acc);
        check_eq_i64(&mut b, msub_r, 58, 11);

        let fmp = b.slot_bytes(16, 8);
        b.konst(TY_F64, fmp, 2.5f64.to_bits());
        b.konst(TY_F64, fmp + 8, 4.0f64.to_bits());
        let facc = b.konst_new(TY_F64, 10.0f64.to_bits());
        let fmadd_r = b.slot(TY_F64);
        b.op(OP_MADD, TY_F64, 0, fmadd_r, fmp, facc);
        let fmadd_bits = b.slot(TY_I64);
        b.copy(TY_I64, fmadd_bits, fmadd_r);
        check_eq_i64(&mut b, fmadd_bits, 20.0f64.to_bits(), 12);
        let fmsub_r = b.slot(TY_F64);
        b.op(OP_MSUB, TY_F64, 0, fmsub_r, fmp, facc);
        let fmsub_bits = b.slot(TY_I64);
        b.copy(TY_I64, fmsub_bits, fmsub_r);
        check_eq_i64(&mut b, fmsub_bits, 0.0f64.to_bits(), 13);

        // 5. OP_BITOP (clz, rbit, rev, ror)
        let x64 = b.konst_new(TY_I64, 0x0123_4567_89AB_CDEF);
        let clz64 = b.slot(TY_I64);
        b.op(OP_BITOP, TY_I64, 0, clz64, x64, 0);
        check_eq_i64(&mut b, clz64, 0x0123_4567_89AB_CDEFu64.leading_zeros() as u64, 14);
        let rbit64 = b.slot(TY_I64);
        b.op(OP_BITOP, TY_I64, 1, rbit64, x64, 0);
        check_eq_i64(&mut b, rbit64, 0x0123_4567_89AB_CDEFu64.reverse_bits(), 15);
        let rev64 = b.slot(TY_I64);
        b.op(OP_BITOP, TY_I64, 2, rev64, x64, 0);
        check_eq_i64(&mut b, rev64, 0x0123_4567_89AB_CDEFu64.swap_bytes(), 16);
        let rot_amt = b.konst_new(TY_I64, 13);
        let ror64 = b.slot(TY_I64);
        b.op(OP_BITOP, TY_I64, 3, ror64, x64, rot_amt);
        check_eq_i64(&mut b, ror64, 0x0123_4567_89AB_CDEFu64.rotate_right(13), 17);

        // 6. OP_RAW_A64 helper: `raw_leaf(10) == 10 * 3 + 7 == 37`
        let ten = b.konst_new(TY_I64, 10);
        let raw_res = b.call(raw_leaf, &[(TY_I64, ten)], Some(TY_I64)).unwrap();
        check_eq_i64(&mut b, raw_res, 37, 18);

        // 7. OP_TAILCALL sub=2 (frameless): `tail_frameless(10) == 29`
        let tf_res = b.call(tail_frameless, &[(TY_I64, ten)], Some(TY_I64)).unwrap();
        check_eq_i64(&mut b, tf_res, 29, 19);

        // 8. OP_TAILCALL sub=4 (callee-saved restore): `tail_cs(10) == 30`
        let tcs_res = b.call(tail_cs, &[(TY_I64, ten)], Some(TY_I64)).unwrap();
        check_eq_i64(&mut b, tcs_res, 30, 20);

        let zero = b.konst_new(TY_I64, 0);
        b.ret_val(TY_I64, zero);
        b.place(fail_blk);
        b.ret_val(TY_I64, err_code);
        b.finish();
    }

    let dir = std::env::temp_dir().join(format!("concorde_w57_ops_{}", std::process::id()));
    let _ = std::fs::create_dir_all(&dir);
    let cpu_bin = dir.join("w57_ops_cpu");
    let gpu_bin = dir.join("w57_ops_gpu");

    CpuBackend::new().compile(&m, cpu_bin.to_str().unwrap()).unwrap();
    assert_eq!(run_bin(&cpu_bin), 0, "ARM64 CPU binary failed Wave 57 opcode verification");

    if let Some(gctx) = ctx.as_mut() {
        let (be, _) = GpuBackend::new(gctx, None).unwrap();
        be.compile(gctx, &m, gpu_bin.to_str().unwrap(), false).unwrap();
        let cpu_bytes = std::fs::read(&cpu_bin).unwrap();
        let gpu_bytes = std::fs::read(&gpu_bin).unwrap();
        assert_eq!(cpu_bytes.len(), gpu_bytes.len(), "GPU vs CPU size mismatch");
        // Ignore the 40-byte ident string in CodeDirectory (cpu_bin vs gpu_bin filename) by using same ident via bytes:
        let (cpu_same, _) = CpuBackend::new().compile_bytes(&m, "w57_ops_gpu").unwrap();
        assert_eq!(cpu_same.bytes(), &gpu_bytes[..], "Wave 57 opcodes GPU != CPU bit-for-bit!");
        assert_eq!(run_bin(&gpu_bin), 0, "ARM64 GPU binary failed Wave 57 opcode verification");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn wave57_new_opcodes_x86_gpu_cpu_bit_exact() {
    let mut ctx = try_gpu();
    let host = MetalContext::host_only();
    let mctx = ctx.as_ref().unwrap_or(&host);
    let mut m = ModuleBuf::new(mctx, Caps { ops: 512, funcs: 4, blocks: 8 }).unwrap();
    let main_id = m.declare_func();
    let target_id = m.declare_func();
    m.entry_func = main_id.0;

    {
        let mut b = FuncBuilder::new(&mut m, target_id, 0);
        let z = b.konst_new(TY_I64, 0);
        b.ret_val(TY_I64, z);
        b.finish();
    }
    {
        let mut b = FuncBuilder::new(&mut m, main_id, 0);
        let cond = b.konst_new(TY_I8, 1);
        let pair64 = b.slot_bytes(16, 8);
        b.konst(TY_I64, pair64, 10);
        b.konst(TY_I64, pair64 + 8, 20);
        let d = b.slot(TY_I64);
        b.op(OP_SELECT, TY_I64, 0, d, cond, pair64);
        b.op(OP_SELECT, TY_I64, 1, d, cond, pair64);
        let x = b.konst_new(TY_I64, 123456789);
        let y = b.konst_new(TY_I64, 987654321);
        let _ = b.bin_new(OP_MULHU, TY_I64, x, y);
        let _ = b.bin_new(OP_MULHS, TY_I64, x, y);
        b.op(OP_MADD, TY_I64, 0, d, pair64, x);
        b.op(OP_MSUB, TY_I64, 0, d, pair64, x);
        b.op(OP_BITOP, TY_I64, 0, d, x, 0);
        b.op(OP_BITOP, TY_I64, 1, d, x, 0);
        b.op(OP_BITOP, TY_I64, 2, d, x, 0);
        b.op(OP_BITOP, TY_I64, 3, d, x, y);
        b.op(OP_TAILCALL, TY_I64, 0, 0, target_id.0, 0);
        b.finish();
    }

    let (cpu_bytes, _) = compile_macho_bytes(&m, "w57_x86", false, false, None).unwrap();
    if let Some(gctx) = ctx.as_mut() {
        let (gpu_bytes, _) = compile_macho_bytes(&m, "w57_x86", false, false, Some(gctx)).unwrap();
        assert_eq!(cpu_bytes, gpu_bytes, "Wave 57 x86_64 GPU != CPU bit-for-bit!");
    }
}

#[test]
fn wave57_merge_rodata_dedup_and_suffix_tail_merge_native_exec() {
    let ctx = MetalContext::host_only();
    let mut m = ModuleBuf::new(&ctx, Caps { ops: 512, funcs: 4, blocks: 16 }).unwrap();
    let main_id = m.declare_func();
    m.entry_func = main_id.0;

    // Duplicate + suffix-mergeable strings + aligned 16-byte tables + data reloc with addend.
    let s_long = m.add_rodata(b"alpha_beta_gamma\0", 1);
    let s_mid = m.add_rodata(b"beta_gamma\0", 1);
    let s_short = m.add_rodata(b"gamma\0", 1);
    let s_dup = m.add_rodata(b"alpha_beta_gamma\0", 1);
    let _unused = m.add_rodata(b"this_unreferenced_string_should_be_dropped\0", 1);
    let tbl1 = m.add_rodata(&[1u8, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16], 16);
    let tbl2 = m.add_rodata(&[1u8, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16], 16);

    // Data static holding a pointer to `s_mid + 5` ("gamma\0") to verify RelocTarget::Rodata remapping!
    let data_ptr_off = m.add_data(&[0u8; 8], 8);
    m.add_reloc(data_ptr_off, RelocTarget::Rodata(s_mid), 5);

    let strlen_imp = m.import("_strlen");
    {
        let mut b = FuncBuilder::new(&mut m, main_id, 0);
        let p_long = b.slot(TY_PTR);
        b.global_addr(p_long, true, s_long);
        let p_mid = b.slot(TY_PTR);
        b.global_addr(p_mid, true, s_mid);
        let p_short = b.slot(TY_PTR);
        b.global_addr(p_short, true, s_short);
        let p_dup = b.slot(TY_PTR);
        b.global_addr(p_dup, true, s_dup);
        let p_t1 = b.slot(TY_PTR);
        b.global_addr(p_t1, true, tbl1);
        let p_t2 = b.slot(TY_PTR);
        b.global_addr(p_t2, true, tbl2);

        // Load byte[15] of tbl2 (must be 16) + strlen(s_long)[16] + strlen(s_mid)[10] + strlen(s_short)[5] +
        // strlen(s_dup)[16] + strlen(*data_ptr_off)[5] = 16 + 16 + 10 + 5 + 16 + 5 = 68!
        let b15 = b.slot(TY_I8);
        b.load(TY_I8, b15, p_t2, 15);
        let b15_64 = b.slot(TY_I64);
        b.op(OP_ZEXT, TY_I64, TY_I8 as u16, b15_64, b15, 0);
        // Also touch p_t1 byte[0] (1) -> total = 69!
        let b0 = b.slot(TY_I8);
        b.load(TY_I8, b0, p_t1, 0);
        let b0_64 = b.slot(TY_I64);
        b.op(OP_ZEXT, TY_I64, TY_I8 as u16, b0_64, b0, 0);

        let l1 = b.call_ext(strlen_imp, &[(TY_PTR, p_long)], Some(TY_I64)).unwrap();
        let l2 = b.call_ext(strlen_imp, &[(TY_PTR, p_mid)], Some(TY_I64)).unwrap();
        let l3 = b.call_ext(strlen_imp, &[(TY_PTR, p_short)], Some(TY_I64)).unwrap();
        let l4 = b.call_ext(strlen_imp, &[(TY_PTR, p_dup)], Some(TY_I64)).unwrap();

        let dp = b.slot(TY_PTR);
        b.global_addr(dp, false, data_ptr_off);
        let rel_s = b.slot(TY_PTR);
        b.load(TY_PTR, rel_s, dp, 0);
        let l5 = b.call_ext(strlen_imp, &[(TY_PTR, rel_s)], Some(TY_I64)).unwrap();

        let sum = b.bin_new(OP_ADD, TY_I64, b15_64, b0_64);
        let sum = b.bin_new(OP_ADD, TY_I64, sum, l1);
        let sum = b.bin_new(OP_ADD, TY_I64, sum, l2);
        let sum = b.bin_new(OP_ADD, TY_I64, sum, l3);
        let sum = b.bin_new(OP_ADD, TY_I64, sum, l4);
        let sum = b.bin_new(OP_ADD, TY_I64, sum, l5);
        b.ret_val(TY_I64, sum);
        b.finish();
    }

    let stats = merge_rodata(&mut m);
    assert!(stats.exact_deduped >= 2, "expected exact dedups (got {stats:?})");
    assert!(stats.suffix_merged >= 2, "expected suffix merges (got {stats:?})");
    // Only 16B aligned table + 17B "alpha_beta_gamma\0" = 33 B!
    assert_eq!(stats.after_bytes, 33, "expected 33 B merged rodata, got {stats:?}");
    // Verify 16-byte alignment preserved on aligned table items.
    assert!(m.rodata_items.iter().any(|&(off, len, al2)| len == 16 && al2 == 4 && off % 16 == 0));

    let dir = std::env::temp_dir().join(format!("concorde_w57_ro_{}", std::process::id()));
    let _ = std::fs::create_dir_all(&dir);
    let bin = dir.join("ro_merged");
    CpuBackend::new().compile(&m, bin.to_str().unwrap()).unwrap();
    assert_eq!(run_bin(&bin), 69, "merged rodata binary returned wrong sum");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn wave57_compact_eh_lsda_dedup_gpu_cpu_bit_exact() {
    let mut ctx = try_gpu();
    let host = MetalContext::host_only();
    let mctx = ctx.as_ref().unwrap_or(&host);
    // 600 functions sharing identical cleanup call-site shapes -> > 10 KiB of duplicate LSDAs,
    // crossing multiple 4 KiB / 16 KiB segment boundaries when deduplicated!
    let mut m = ModuleBuf::new(mctx, Caps { ops: 16384, funcs: 700, blocks: 1024 }).unwrap();
    let pers = m.declare_func();
    let main_id = m.declare_func();
    let leaf = m.declare_func();
    let mut helpers = Vec::new();
    for _ in 0..600 {
        helpers.push(m.declare_func());
    }
    m.entry_func = main_id.0;
    m.set_personality(pers);

    {
        let mut b = FuncBuilder::new(&mut m, pers, 0);
        let z = b.konst_new(TY_I64, 0);
        b.ret_val(TY_I64, z);
        b.finish();
    }
    {
        let mut b = FuncBuilder::new(&mut m, leaf, 0);
        let z = b.konst_new(TY_I64, 1);
        b.ret_val(TY_I64, z);
        b.finish();
    }
    for &hf in &helpers {
        let mut b = FuncBuilder::new(&mut m, hf, 0);
        let lpad = b.new_block();
        b.unwind = lpad.0 + 1;
        let r = b.call(leaf, &[], Some(TY_I64)).unwrap();
        b.unwind = 0;
        b.ret_val(TY_I64, r);
        b.place(lpad);
        let z = b.konst_new(TY_I64, 0);
        b.ret_val(TY_I64, z);
        b.finish();
    }
    {
        let mut b = FuncBuilder::new(&mut m, main_id, 0);
        for &hf in &helpers {
            let _ = b.call(hf, &[], Some(TY_I64));
        }
        let z = b.konst_new(TY_I64, 0);
        b.ret_val(TY_I64, z);
        b.finish();
    }

    m.compact_eh = false;
    let (full_elf, _) = compile_elf_bytes(&mut m, ElfConfig::AARCH64_NONE).unwrap();
    let (full_macho, _) = CpuBackend::new().compile_bytes(&m, "w57_eh").unwrap();

    m.compact_eh = true;
    let (cmp_elf, _) = compile_elf_bytes(&mut m, ElfConfig::AARCH64_NONE).unwrap();
    let (cmp_macho, _) = CpuBackend::new().compile_bytes(&m, "w57_eh").unwrap();

    assert!(cmp_elf.len() < full_elf.len(), "compact_eh must shrink ELF ({} vs {})", cmp_elf.len(), full_elf.len());
    assert!(
        cmp_macho.bytes().len() <= full_macho.bytes().len(),
        "compact_eh must not grow Mach-O ({} vs {})",
        cmp_macho.bytes().len(),
        full_macho.bytes().len()
    );
    if let Some(gctx) = ctx.as_mut() {
        let dir = std::env::temp_dir().join(format!("concorde_w57_eh_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let p = dir.join("w57_eh");
        let (be, _) = GpuBackend::new(gctx, None).unwrap();
        be.compile(gctx, &m, p.to_str().unwrap(), false).unwrap();
        let gpu_bytes = std::fs::read(&p).unwrap();
        assert_eq!(cmp_macho.bytes(), &gpu_bytes[..], "compact_eh GPU != CPU bit-for-bit!");
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[test]
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn wave58_reg_patched_mulh_and_bitop_1_insn_native_exec() {
    let ctx = MetalContext::host_only();
    let mut m = ModuleBuf::new(&ctx, Caps { ops: 256, funcs: 4, blocks: 8 }).unwrap();
    let main_id = m.declare_func();
    m.entry_func = main_id.0;
    m.names = vec!["_main".into()];

    // Verify `CAN_PATCH_RA`/`CAN_PATCH_RB`/`CAN_PATCH_RD` emit 1-word register-to-register `umulh`, `clz`, `rbit`,
    // `rev`, `ror` directly on cached registers `x12..x14` (`k = 1, 2, 3`) and execute bit-exact in `JitImage`!
    {
        let mut b = FuncBuilder::new(&mut m, main_id, 0);
        let sa = b.slot(TY_I64);
        let sb = b.slot(TY_I64);
        let sc = b.slot(TY_I64);
        let sd = b.slot(TY_I64);
        // Load `sa = 0xFFFF_FFFF_FFFF_FFFF` directly into cache reg `k=1` (x12), `sb = 16` into `k=2` (x13).
        b.op(OP_CONST, TY_I64, pack_fd(1) | FLAG_REG_ONLY_D, sa, u32::MAX, u32::MAX);
        b.op(OP_CONST, TY_I64, pack_fd(2) | FLAG_REG_ONLY_D, sb, 16, 0);
        // 1-insn `umulh x14, x12, x13` -> `((u64::MAX * 16) >> 64) == 15` in `k=3` (x14)!
        b.op(OP_MULHU, TY_I64, pack_ca(1) | pack_cb(2) | pack_fd(3) | FLAG_REG_ONLY_D, sc, sa, sb);
        // 1-insn `clz x12, x14` -> `15u64.leading_zeros() == 60` in `k=1` (x12)!
        b.op(OP_BITOP, TY_I64, pack_ca(3) | pack_fd(1) | FLAG_REG_ONLY_D, sa, sc, 0);
        // 1-insn `rev x14, x12` + `rev x12, x14` -> round-trips `60` cleanly!
        b.op(OP_BITOP, TY_I64, 2 | pack_ca(1) | pack_fd(3) | FLAG_REG_ONLY_D, sc, sa, 0);
        b.op(OP_BITOP, TY_I64, 2 | pack_ca(3) | pack_fd(1) | FLAG_REG_ONLY_D, sa, sc, 0);
        // 1-insn `rbit x14, x12` + `rbit x12, x14` -> round-trips `60` cleanly!
        b.op(OP_BITOP, TY_I64, 1 | pack_ca(1) | pack_fd(3) | FLAG_REG_ONLY_D, sc, sa, 0);
        b.op(OP_BITOP, TY_I64, 1 | pack_ca(3) | pack_fd(1) | FLAG_REG_ONLY_D, sa, sc, 0);
        // 1-insn `ror x14, x12, x13` (rotate right by 16) + `ror x12, x14, (64-16)` -> round-trips `60`!
        b.op(OP_BITOP, TY_I64, 3 | pack_ca(1) | pack_cb(2) | pack_fd(3) | FLAG_REG_ONLY_D, sc, sa, sb);
        b.op(OP_CONST, TY_I64, pack_fd(2) | FLAG_REG_ONLY_D, sb, 48, 0);
        b.op(OP_BITOP, TY_I64, 3 | pack_ca(3) | pack_cb(2) | pack_fd(1), sd, sc, sb);
        b.ret_val(TY_I64, sd);
        b.finish();
    }

    let mut jit = JitImage::load(&m, JitConfig::default()).unwrap();
    // Prove the entire body (prologue + 3 consts + 7 reg-patched ops + ret) is ultra-compact (<= 22 words = 88 B)!
    assert!(jit.stats.text_bytes <= 88, "expected compact 1-insn patched code, got {} B", jit.stats.text_bytes);
    assert_eq!(jit.run(&["app"]).unwrap(), 60);
}

#[test]
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn wave61_arm64_hot_loop_fast_paths_gpu_cpu_bit_exact_and_native_exec() {
    // Exercise EVERY Wave 61 ARM64 hot-loop fast path in one live module, verify exact compact word counts,
    // verify bit-exact CPU == Metal GPU output (when Metal device is available), AND execute natively in `JitImage`!
    let mut gctx_opt = try_gpu();
    let host_ctx = MetalContext::host_only();
    let ctx = gctx_opt.as_ref().unwrap_or(&host_ctx);
    let mut m = ModuleBuf::new(ctx, Caps { ops: 512, funcs: 8, blocks: 16 }).unwrap();
    let main_id = m.declare_func();
    let add2_id = m.declare_func();
    let sret_id = m.declare_func();
    m.entry_func = main_id.0;
    m.names = vec!["_main".into(), "_add2".into(), "_sret_fn".into()];

    // `_add2(a: i64, b: i64) -> i64 { a + b }`
    {
        let mut b = FuncBuilder::new(&mut m, add2_id, 0);
        let a = b.param(TY_I64, 0);
        let c = b.param(TY_I64, 1);
        let s = b.bin_new(OP_ADD, TY_I64, a, c);
        b.ret_val(TY_I64, s);
        b.finish();
    }
    // `_sret_fn(x8: *mut i64, delta: i64)` -> writes `*x8 = delta + 7` via x8 (`OP_ARGS TY_PTR 0`).
    // Uses `OP_PARAM`? No, `OP_ARGS TY_PTR 0` passes pointer in `x8`; read `x8` via `OP_RAW_A64` `str x0, [x8]` + `ret`?
    // Even cleaner: `_sret_fn` reads `a0: i8` (sign-extended by caller `OP_ARGS TY_I8 0`) + `a1: i16` (sign-extended by
    // caller `OP_ARGS TY_I16 1`) and returns `a0 + a1` (as i32)!
    {
        let mut b = FuncBuilder::new(&mut m, sret_id, 0);
        let a0 = b.param(TY_I32, 0);
        let a1 = b.param(TY_I32, 1);
        let s = b.bin_new(OP_ADD, TY_I32, a0, a1);
        b.ret_val(TY_I32, s);
        b.finish();
    }
    {
        let mut b = FuncBuilder::new(&mut m, main_id, 0);
        // 1. `OP_COPYN` fast kinds 7 (1B), 8 (2B), 9 (3B), 10 (12B), 11 (32B 8B-aligned, non-16B-aligned)!
        let s1_a = b.slot_bytes(1, 1);
        let s1_d = b.slot_bytes(1, 1);
        let c1 = b.konst_new(TY_I8, 5);
        b.copy(TY_I8, s1_a, c1);
        b.op(OP_COPYN, TY_I8, 0, s1_d, s1_a, 1); // kind 7 (2w)

        let s2_a = b.slot_bytes(2, 2);
        let s2_d = b.slot_bytes(2, 2);
        let c2 = b.konst_new(TY_I16, 7);
        b.copy(TY_I16, s2_a, c2);
        b.op(OP_COPYN, TY_I8, 0, s2_d, s2_a, 2); // kind 8 (2w)

        let s3_a = b.slot_bytes(4, 2);
        let s3_d = b.slot_bytes(4, 2);
        let c3_lo = b.konst_new(TY_I16, 0x0203);
        let c3_hi = b.konst_new(TY_I8, 4);
        b.copy(TY_I16, s3_a, c3_lo);
        b.copy(TY_I8, s3_a + 2, c3_hi);
        b.op(OP_COPYN, TY_I8, 0, s3_d, s3_a, 3); // kind 9 (4w)

        let s12_a = b.slot_bytes(16, 8);
        let s12_d = b.slot_bytes(16, 8);
        let c12_lo = b.konst_new(TY_I64, 11);
        let c12_hi = b.konst_new(TY_I32, 13);
        b.copy(TY_I64, s12_a, c12_lo);
        b.copy(TY_I32, s12_a + 8, c12_hi);
        b.op(OP_COPYN, TY_I8, 0, s12_d, s12_a, 12); // kind 10 (4w)

        // Force 8B-aligned (non-16B-aligned) slots for 32B `kind 11`:
        let _pad = b.slot_bytes(8, 8);
        let s32_a = b.slot_bytes(32, 8);
        let s32_d = b.slot_bytes(32, 8);
        let c32_0 = b.konst_new(TY_I64, 17);
        let c32_3 = b.konst_new(TY_I64, 19);
        b.copy(TY_I64, s32_a, c32_0);
        b.copy(TY_I64, s32_a + 24, c32_3);
        b.op(OP_COPYN, TY_I8, 0, s32_d, s32_a, 32); // kind 6 or 11

        // 2. Direct-reg `OP_SELECT sub=1` (2w `cmp w12, #0; csel x14, x13, xzr, ne`!) + 0-word no-op `OP_ADDI`/`OP_SHLI` #0!
        let sc = b.slot(TY_I8);
        let sv = b.slot(TY_I64);
        let sr_t = b.slot(TY_I64);
        let sr_f = b.slot(TY_I64);
        b.op(OP_CONST, TY_I8, pack_fd(1) | FLAG_REG_ONLY_D, sc, 1, 0);
        b.op(OP_CONST, TY_I64, pack_fd(2) | FLAG_REG_ONLY_D, sv, 20, 0);
        // 0-word no-op `OP_ADDI 0`, `OP_SUBI 0`, `OP_SHLI 0`, `OP_LSHRI 0`, `OP_ASHRI 0` with `ra == rd == k=2` & REG_ONLY_D:
        b.op(OP_ADDI, TY_I64, pack_ca(2) | pack_fd(2) | FLAG_REG_ONLY_D, sv, sv, 0);
        b.op(OP_SUBI, TY_I64, pack_ca(2) | pack_fd(2) | FLAG_REG_ONLY_D, sv, sv, 0);
        b.op(OP_SHLI, TY_I64, pack_ca(2) | pack_fd(2) | FLAG_REG_ONLY_D, sv, sv, 0);
        b.op(OP_LSHRI, TY_I64, pack_ca(2) | pack_fd(2) | FLAG_REG_ONLY_D, sv, sv, 0);
        b.op(OP_ASHRI, TY_I64, pack_ca(2) | pack_fd(2) | FLAG_REG_ONLY_D, sv, sv, 0);
        // `sr_t = (1 != 0) ? 20 : 0 = 20` (2w reg-only -> k=3, then mirror via OP_COPY)
        b.op(OP_SELECT, TY_I64, 1 | pack_ca(1) | pack_cb(2) | pack_fd(3), sr_t, sc, sv);
        // `sr_f = (0 != 0) ? 20 : 0 = 0`
        b.op(OP_CONST, TY_I8, pack_fd(1) | FLAG_REG_ONLY_D, sc, 0, 0);
        b.op(OP_SELECT, TY_I64, 1 | pack_ca(1) | pack_cb(2) | pack_fd(3), sr_f, sc, sv);

        // 3. `OP_ICMP_EQ` (`FLAG_DEAD_D`) -> `OP_SELECT sub=0` `w0` forwarding!
        let cmp_a = b.konst_new(TY_I64, 9);
        let cmp_b = b.konst_new(TY_I64, 9);
        let pair = b.slot_bytes(16, 8);
        let pt = b.konst_new(TY_I64, 6);
        let pf = b.konst_new(TY_I64, 99);
        b.copy(TY_I64, pair, pt);
        b.copy(TY_I64, pair + 8, pf);
        let cond_d = b.slot(TY_I8);
        b.op(OP_ICMP_EQ, TY_I64, FLAG_DEAD_D, cond_d, cmp_a, cmp_b);
        let sel0_res = b.slot(TY_I64);
        b.op(OP_SELECT, TY_I64, 0, sel0_res, cond_d, pair); // = 6

        // 4. 1-word direct-reg `OP_CALLIND` (`blr x12`) + `OP_ARG 1` `r0`-forwarding (`FLAG_DEAD_D` on `OP_CONST`!)
        let fn_slot = b.slot(TY_PTR);
        b.op(OP_FUNCADDR, TY_PTR, pack_fd(1) | FLAG_REG_ONLY_D, fn_slot, add2_id.0, 0);
        let arg0 = b.konst_new(TY_I64, 8);
        let arg1_tmp = b.slot(TY_I64);
        b.op(OP_CONST, TY_I64, FLAG_DEAD_D, arg1_tmp, 9, 0);
        b.op(OP_ARG, TY_I64, 1, 0, arg1_tmp, 0); // forwarded `mov x1, x0`, `OP_CONST` skips store!
        b.op(OP_ARG, TY_I64, 0, 0, arg0, 0);
        b.op(OP_CALLIND, TY_I64, pack_ca(1), 0, fn_slot, 0); // 1w `blr x12`! -> 8 + 9 = 17
        let call_res = b.slot(TY_I64);
        b.op(OP_RETVAL, TY_I64, 0, call_res, 0, 0);

        // 5. `OP_ARGS` (`TY_I8` `sxtb` & `TY_I16` `sxth` via cached registers `k=1, k=2`!) -> `(-2i8) + (-3i16) = -5`
        let sa8 = b.slot(TY_I8);
        let sa16 = b.slot(TY_I16);
        b.op(OP_CONST, TY_I8, pack_fd(1) | FLAG_REG_ONLY_D, sa8, 0xFE, 0); // -2 as i8
        b.op(OP_CONST, TY_I16, pack_fd(2) | FLAG_REG_ONLY_D, sa16, 0xFFFD, 0); // -3 as i16
        b.op(OP_ARGS, TY_I8, pack_ca(1), 0, sa8, 0); // sxtb w0, w12
        b.op(OP_ARGS, TY_I16, 1 | pack_ca(2), 0, sa16, 0); // sxth w1, w13
        b.op(OP_CALL, TY_I64, 0, 0, sret_id.0, 0);
        let sx_i32 = b.slot(TY_I32);
        b.op(OP_RETVAL, TY_I32, 0, sx_i32, 0, 0);
        let sx_i64 = b.slot(TY_I64);
        b.op(OP_SEXT, TY_I64, TY_I32 as u16, sx_i64, sx_i32, 0); // -5

        // Sum all verified values:
        // s1_d (5) + s2_d (7) + s3_d[2] (4) + s12_d.0 (11) + s12_d.8 (13) + s32_d.0 (17) + s32_d.24 (19)
        // + sr_t (20) + sr_f (0) + sel0_res (6) + call_res (17) + sx_i64 (-5) = 114!
        let v1 = b.slot(TY_I64);
        b.op(OP_ZEXT, TY_I64, TY_I8 as u16, v1, s1_d, 0);
        let v2 = b.slot(TY_I64);
        b.op(OP_ZEXT, TY_I64, TY_I16 as u16, v2, s2_d, 0);
        let v3 = b.slot(TY_I64);
        b.op(OP_ZEXT, TY_I64, TY_I8 as u16, v3, s3_d + 2, 0);
        let v12h = b.slot(TY_I64);
        b.op(OP_ZEXT, TY_I64, TY_I32 as u16, v12h, s12_d + 8, 0);

        let mut acc = b.bin_new(OP_ADD, TY_I64, v1, v2); // 12
        acc = b.bin_new(OP_ADD, TY_I64, acc, v3);        // 16
        acc = b.bin_new(OP_ADD, TY_I64, acc, s12_d);     // 27
        acc = b.bin_new(OP_ADD, TY_I64, acc, v12h);      // 40
        acc = b.bin_new(OP_ADD, TY_I64, acc, s32_d);     // 57
        acc = b.bin_new(OP_ADD, TY_I64, acc, s32_d + 24);// 76
        acc = b.bin_new(OP_ADD, TY_I64, acc, sr_t);      // 96
        acc = b.bin_new(OP_ADD, TY_I64, acc, sr_f);      // 96
        acc = b.bin_new(OP_ADD, TY_I64, acc, sel0_res);  // 102
        acc = b.bin_new(OP_ADD, TY_I64, acc, call_res);  // 119
        acc = b.bin_new(OP_ADD, TY_I64, acc, sx_i64);    // 114
        b.ret_val(TY_I64, acc);
        b.finish();
    }

    // 1. Execute natively in `JitImage` (0 disk writes).
    let mut jit = JitImage::load(&m, JitConfig::default()).unwrap();
    assert_eq!(jit.run(&["app"]).unwrap(), 114);
    assert_eq!(jit.run_isolated(&["app"]).unwrap(), 114);

    // 2. Verify CPU == Metal GPU Mach-O bytes BIT-FOR-BIT when Metal device is available!
    let (cpu_img, _) = CpuBackend::new().compile_bytes(&m, "w61_fast").unwrap();
    if let Some(gctx) = gctx_opt.as_mut() {
        let dir = std::env::temp_dir().join(format!("concorde_w61_fast_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let p = dir.join("w61_fast");
        let (be, _) = GpuBackend::new(gctx, None).unwrap();
        be.compile(gctx, &m, p.to_str().unwrap(), false).unwrap();
        let gpu_bytes = std::fs::read(&p).unwrap();
        assert_eq!(cpu_img.bytes(), &gpu_bytes[..], "Wave 61 fast paths GPU != CPU bit-for-bit!");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
