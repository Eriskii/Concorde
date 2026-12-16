//! Structural and disassembly validation of direct zero-`ld` ELF64 executables (`concorde_codegen::elf`)
//! using LLVM's `llvm-readobj --all` and `llvm-objdump -d --dwarf=frames`.

use std::path::PathBuf;
use std::process::Command;

use concorde_codegen::builder::FuncBuilder;
use concorde_codegen::elf::{ElfConfig, compile_bytes};
use concorde_codegen::ir::{Caps, LPAD_CATCH, ModuleBuf, RelocTarget};
use concorde_codegen::opcodes::*;
use concorde_gpu::MetalContext;

fn llvm_tool(name: &str) -> PathBuf {
    let nightly = PathBuf::from(
        "/Users/eris/.rustup/toolchains/nightly-2026-11-02-aarch64-apple-darwin/lib/rustlib/aarch64-apple-darwin/bin",
    )
    .join(name);
    if nightly.exists() {
        return nightly;
    }
    PathBuf::from(name)
}

fn run_tool(name: &str, args: &[&str], file: &PathBuf) -> String {
    let tool = llvm_tool(name);
    let out = Command::new(&tool)
        .args(args)
        .arg(file)
        .output()
        .unwrap_or_else(|e| panic!("failed to run {}: {e}", tool.display()));
    assert!(
        out.status.success(),
        "{} {:?} failed (rc={:?}):\nstdout:\n{}\nstderr:\n{}",
        tool.display(),
        args,
        out.status.code(),
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr),
    );
    String::from_utf8_lossy(&out.stdout).into_owned()
}

fn build_rich_module(ctx: &MetalContext) -> ModuleBuf {
    let mut m = ModuleBuf::new(ctx, Caps { ops: 2048, funcs: 16, blocks: 64 }).unwrap();
    let ro_msg = m.add_rodata(b"hello from concorde elf64\n\0", 1);
    let data_ptr_fn = m.add_data(&[0u8; 24], 8);
    let _tlv_init = m.add_tlv(Some(&0x1122_3344_5566_7788u64.to_le_bytes()), 8, 8);
    let _tlv_bss = m.add_tlv(None, 16, 8);
    let imp_write = m.import("write");
    let imp_dead = m.import("should_be_stripped_dead_import");
    let _imp_tlv = m.import("__tlv_bootstrap");

    let pers = m.declare_func();
    let dead = m.declare_func();
    let helper = m.declare_func();
    let leaf = m.declare_func();
    let main_fn = m.declare_func();

    // Func 0: personality routine
    {
        let mut b = FuncBuilder::new(&mut m, pers, 0);
        let _ = b.block();
        let z = b.konst_new(TY_I32, 0);
        b.ret_val(TY_I32, z);
        b.finish();
    }

    // Func 1: dead function (must be stripped out of `.text`, `.eh_frame`, `.symtab`, and its import dropped!)
    {
        let mut b = FuncBuilder::new(&mut m, dead, 0);
        let _ = b.block();
        let _ = b.call_ext(imp_dead, &[], None);
        b.ret();
        b.finish();
    }

    // Func 2: live helper (uses TLS + callee-saved prologue variant + landing pad + exported)
    {
        let mut b = FuncBuilder::new(&mut m, helper, 0);
        let _ = b.block();
        let pad = b.new_block();
        let ret_blk = b.new_block();
        let t0 = b.tls_addr(0); // tdata off 0 -> TPREL = 16
        let t1 = b.tls_addr(1); // tbss off 0 -> TPREL = 16 + 16 = 32
        let v0 = b.slot(TY_I64);
        b.load(TY_I64, v0, t0, 0);
        b.store(TY_I64, t1, v0, 0);
        // Exercise a 2nd function with landing pads in `.gcc_except_table` (regression check for multi-LSDA offsets).
        b.unwind = pad.0 + 1;
        let _ = b.call(leaf, &[], None);
        b.unwind = 0;
        b.br(ret_blk);
        b.place(pad);
        b.br(ret_blk);
        b.place(ret_blk);
        b.ret_val(TY_I64, v0);
        b.finish();
    }
    // Mark helper with callee-saved x19..x22 prologue (variant 6, +32 B frame) so DWARF CFI encodes x19..x22.
    let helper_pro = m.func_first_op.as_slice()[helper.0 as usize] as usize;
    {
        let p = &mut m.ops.as_mut_slice()[helper_pro];
        p.flags = 6;
        p.a += 32;
    }

    // Func 3: frameless leaf
    {
        let mut b = FuncBuilder::new(&mut m, leaf, 0);
        let _ = b.block();
        b.op(OP_RET, TY_I8, 1, 0, 0, 0);
        b.finish();
    }
    let leaf_pro = m.func_first_op.as_slice()[leaf.0 as usize] as usize;
    m.ops.as_mut_slice()[leaf_pro].flags = 4;

    // Func 4: entry `main` (calls `helper`, `leaf`, `write` with a catching landing pad + reads data/rodata)
    {
        let mut b = FuncBuilder::new(&mut m, main_fn, 0);
        let _ = b.block();
        let lpad = b.new_block();
        let done = b.new_block();
        b.unwind = (lpad.0 + 1) | LPAD_CATCH;
        let _ = b.call(helper, &[], Some(TY_I64));
        let _ = b.call(leaf, &[], None);
        let fd = b.konst_new(TY_I64, 1);
        let msg_p = b.slot(TY_PTR);
        b.global_addr(msg_p, true, ro_msg);
        let len = b.konst_new(TY_I64, 26);
        let _ = b.call_ext(imp_write, &[(TY_I64, fd), (TY_PTR, msg_p), (TY_I64, len)], Some(TY_I64));
        b.unwind = 0;
        let dp = b.slot(TY_PTR);
        b.global_addr(dp, false, data_ptr_fn);
        b.br(done);

        b.place(lpad);
        b.br(done);

        b.place(done);
        let z = b.konst_new(TY_I32, 0);
        b.ret_val(TY_I32, z);
        b.finish();
    }

    m.add_reloc(data_ptr_fn, RelocTarget::Func(helper), 0);
    m.add_reloc(data_ptr_fn + 8, RelocTarget::Rodata(ro_msg), 0);
    m.add_reloc(data_ptr_fn + 16, RelocTarget::Data(data_ptr_fn), 8);
    m.add_tdata_reloc(0, RelocTarget::Rodata(ro_msg), 0);
    m.set_personality(pers);
    m.entry_func = main_fn.0;
    m.names = vec![
        "rust_eh_personality".into(),
        "dead_fn".into(),
        "live_helper".into(),
        "frameless_leaf".into(),
        "main".into(),
    ];
    m.exports.push(("exported_helper".into(), helper.0));
    m
}

#[test]
fn elf64_linux_gnu_full_structure_and_disasm() {
    let ctx = MetalContext::empty().expect("MetalContext");
    let mut m = build_rich_module(&ctx);
    let orig_ops = m.ops().to_vec();

    let (bytes, tm) = compile_bytes(&mut m, ElfConfig::AARCH64_LINUX_GNU).expect("compile ELF64 GNU");
    assert_eq!(m.ops(), orig_ops.as_slice(), "ModuleBuf ops must be restored after ELF emission");
    assert!(tm.kept_funcs == 4 && tm.funcs == 5, "dead_fn must be stripped: {tm:?}");

    let tmp = std::env::temp_dir().join(format!("concorde_elf_gnu_{}.elf", std::process::id()));
    std::fs::write(&tmp, &bytes).unwrap();

    let ro = run_tool("llvm-readobj", &["--all"], &tmp);
    let dis = run_tool("llvm-objdump", &["-d", "--dwarf=frames"], &tmp);
    let _ = std::fs::remove_file(&tmp);

    // Header & program headers
    assert!(ro.contains("Format: elf64-littleaarch64"), "unexpected format:\n{ro}");
    assert!(ro.contains("Type: SharedObject (0x3)"), "expected ET_DYN PIE:\n{ro}");
    assert!(ro.contains("Machine: EM_AARCH64 (0xB7)"), "expected EM_AARCH64:\n{ro}");
    assert!(ro.contains("Type: PT_PHDR"), "missing PT_PHDR");
    assert!(ro.contains("Type: PT_INTERP"), "missing PT_INTERP");
    assert!(ro.contains("Type: PT_DYNAMIC"), "missing PT_DYNAMIC");
    assert!(ro.contains("Type: PT_TLS"), "missing PT_TLS");
    assert!(ro.contains("Type: PT_GNU_EH_FRAME"), "missing PT_GNU_EH_FRAME");
    assert!(ro.contains("Type: PT_GNU_STACK"), "missing PT_GNU_STACK");

    // Dynamic table & relocations
    assert!(ro.contains("Shared library: [libc.so.6]"), "missing libc.so.6:\n{ro}");
    assert!(ro.contains("Shared library: [libm.so.6]"), "missing libm.so.6:\n{ro}");
    assert!(ro.contains("Shared library: [libgcc_s.so.1]"), "missing libgcc_s.so.1:\n{ro}");
    assert!(ro.contains("GNU_HASH"), "missing DT_GNU_HASH");
    assert!(ro.contains("FLAGS_1"), "missing DT_FLAGS_1");
    assert!(ro.contains("PIE"), "missing DF_1_PIE");
    assert!(ro.contains("R_AARCH64_RELATIVE"), "missing R_AARCH64_RELATIVE:\n{ro}");
    assert!(ro.contains("R_AARCH64_GLOB_DAT"), "missing R_AARCH64_GLOB_DAT:\n{ro}");

    // Symbols: live kept, dead & Darwin-only stripped
    assert!(ro.contains("__libc_start_main"), "missing __libc_start_main in dynsym");
    assert!(ro.contains("write"), "missing write import");
    assert!(ro.contains("exported_helper"), "missing exported_helper in dynsym/symtab");
    assert!(ro.contains("_start"), "missing _start symbol");
    assert!(ro.contains("live_helper"), "missing live_helper symbol");
    assert!(!ro.contains("dead_fn"), "dead_fn should have been dead-stripped");
    assert!(!ro.contains("should_be_stripped_dead_import"), "dead import should not appear in dynsym");
    assert!(!ro.contains("__tlv_bootstrap"), "__tlv_bootstrap must not appear in Linux ELF dynsym");

    // Disassembly: built-in `_start` CRT stub + Linux Local-Exec `mrs x0, TPIDR_EL0` + DWARF CFI!
    assert!(dis.contains("<_start>:"), "missing _start disassembly:\n{dis}");
    assert!(dis.contains("mov\tx29, #0x0"), "missing mov x29, #0 in _start:\n{dis}");
    assert!(dis.contains("mov\tx30, #0x0"), "missing mov x30, #0 in _start:\n{dis}");
    assert!(dis.contains("ldr\tx1, [sp]"), "missing argc load in _start:\n{dis}");
    assert!(dis.contains("add\tx2, sp, #0x8"), "missing argv compute in _start:\n{dis}");
    assert!(dis.contains("blr\tx16"), "missing __libc_start_main call in _start:\n{dis}");
    assert!(dis.contains("mrs\tx0, TPIDR_EL0"), "missing Linux Local-Exec TLS `mrs x0, TPIDR_EL0`:\n{dis}");
    assert!(dis.contains("add\tx0, x0, #0x10"), "missing TPREL +16 offset:\n{dis}");
    assert!(dis.contains("add\tx0, x0, #0x20"), "missing TPREL +32 offset for tbss:\n{dis}");
    assert!(dis.contains("CIE"), "missing DWARF CIE in .eh_frame:\n{dis}");
    assert!(dis.contains("FDE"), "missing DWARF FDE in .eh_frame:\n{dis}");
    assert!(dis.contains("zPLR"), "missing personality CIE augmentation zPLR:\n{dis}");
    assert!(dis.contains("DW_CFA_def_cfa: reg29 +16"), "missing standard frame CFA rule:\n{dis}");
    assert!(dis.contains("DW_CFA_offset: reg19 -24"), "missing callee-saved x19 CFA rule:\n{dis}");
    assert!(dis.contains("DW_CFA_offset: reg22 -48"), "missing callee-saved x22 CFA rule:\n{dis}");
}

#[test]
fn elf64_linux_musl_interp_and_needed() {
    let ctx = MetalContext::empty().expect("MetalContext");
    let mut m = build_rich_module(&ctx);
    let (bytes, _) = compile_bytes(&mut m, ElfConfig::AARCH64_LINUX_MUSL).expect("compile ELF64 musl");

    let tmp = std::env::temp_dir().join(format!("concorde_elf_musl_{}.elf", std::process::id()));
    std::fs::write(&tmp, &bytes).unwrap();
    let ro = run_tool("llvm-readobj", &["--all"], &tmp);
    let _ = std::fs::remove_file(&tmp);

    assert!(ro.contains("Type: SharedObject (0x3)"), "expected ET_DYN PIE");
    assert!(ro.contains("Shared library: [libc.so]"), "expected musl libc.so:\n{ro}");
    assert!(!ro.contains("libc.so.6"), "musl should not depend on glibc libc.so.6");
    assert!(
        bytes.windows(24).any(|w| w == b"/lib/ld-musl-aarch64.so."),
        "missing musl PT_INTERP string"
    );
}

#[test]
fn elf64_bare_metal_aarch64_none() {
    let ctx = MetalContext::empty().expect("MetalContext");
    let mut m = ModuleBuf::new(&ctx, Caps { ops: 256, funcs: 4, blocks: 8 }).unwrap();
    let ro = m.add_rodata(b"bare-metal\0", 1);
    let dat = m.add_data(&[0u8; 8], 8);
    let id = m.declare_func();
    {
        let mut b = FuncBuilder::new(&mut m, id, 0);
        let _ = b.block();
        let p = b.slot(TY_PTR);
        b.global_addr(p, false, dat);
        let v = b.konst_new(TY_I64, 42);
        b.ret_val(TY_I64, v);
        b.finish();
    }
    m.add_reloc(dat, RelocTarget::Rodata(ro), 0);
    m.entry_func = id.0;
    m.names = vec!["_start".into()];

    let (bytes, _) = compile_bytes(&mut m, ElfConfig::AARCH64_NONE).expect("compile bare-metal ELF64");
    let tmp = std::env::temp_dir().join(format!("concorde_elf_none_{}.elf", std::process::id()));
    std::fs::write(&tmp, &bytes).unwrap();
    let ro_out = run_tool("llvm-readobj", &["--all"], &tmp);
    let dis = run_tool("llvm-objdump", &["-d"], &tmp);
    let _ = std::fs::remove_file(&tmp);

    assert!(ro_out.contains("Type: Executable (0x2)"), "expected ET_EXEC:\n{ro_out}");
    assert!(ro_out.contains("Machine: EM_AARCH64 (0xB7)"));
    assert!(ro_out.contains("Entry: 0x40001000"), "expected e_entry directly at 0x40001000:\n{ro_out}");
    assert!(!ro_out.contains("PT_INTERP"), "bare-metal must not have PT_INTERP");
    assert!(!ro_out.contains("PT_DYNAMIC"), "bare-metal must not have PT_DYNAMIC");
    assert!(!ro_out.contains(".rela.dyn"), "bare-metal must not have .rela.dyn");
    assert!(dis.contains("<_start>:"), "missing user _start in disassembly:\n{dis}");
    assert!(dis.contains("mov\tx0, #0x2a"), "missing return 42 in bare-metal _start:\n{dis}");
}
