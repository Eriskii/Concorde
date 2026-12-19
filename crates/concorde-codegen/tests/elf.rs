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
    let rel = format!("lib/rustlib/aarch64-apple-darwin/bin/{name}");
    // 1. Active `rustc --print sysroot` (e.g. CI `components: llvm-tools`).
    if let Ok(out) = Command::new("rustc").args(["--print", "sysroot"]).output()
        && out.status.success()
    {
        let p = PathBuf::from(String::from_utf8_lossy(&out.stdout).trim()).join(&rel);
        if p.exists() {
            return p;
        }
    }
    // 2. Scan `$RUSTUP_HOME` / `$HOME/.rustup/toolchains/*` (local fallback if default lacks `llvm-tools`).
    let rustup = std::env::var_os("RUSTUP_HOME")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").filter(|v| !v.is_empty()).map(|h| PathBuf::from(h).join(".rustup")));
    if let Some(rh) = rustup
        && let Ok(entries) = std::fs::read_dir(rh.join("toolchains"))
    {
        let mut cands: Vec<PathBuf> = entries
            .filter_map(|e| e.ok().map(|e| e.path().join(&rel)))
            .filter(|p| p.exists())
            .collect();
        cands.sort();
        if let Some(p) = cands.into_iter().next() {
            return p;
        }
    }
    // 3. Search `$PATH`, else bare tool name.
    if let Some(path) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&path) {
            let p = dir.join(name);
            if p.exists() {
                return p;
            }
        }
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

fn compile_c_archive(target: &str, tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("concorde_ar_test_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    // Member 1: `c_outer` calls `c_inner` (in member 2) + reads `.rodata` + mutates `.data` + `.bss` + fn ptr table!
    let c1 = dir.join("outer.c");
    std::fs::write(
        &c1,
        r#"
extern long c_inner(long x);
static const long RO_BIAS[4] = { 10, 20, 30, 40 };
static long DATA_ACC = 5;
static long BSS_SLOTS[4];
typedef long (*fn_t)(long);
static fn_t DISPATCH[1] = { c_inner };
long c_outer(long a, long b) {
    long v = DISPATCH[0](a) + RO_BIAS[b & 3] + DATA_ACC + BSS_SLOTS[b & 3];
    DATA_ACC += 1;
    BSS_SLOTS[b & 3] = v;
    return v;
}
"#,
    )
    .unwrap();
    // Member 2: transitive dependency pulled only when `c_outer` is pulled.
    let c2 = dir.join("inner.c");
    std::fs::write(&c2, "long c_inner(long x) { return x * 3 + 7; }\n").unwrap();
    // Member 3: unreferenced dead member (must NOT be pulled into the output!).
    let c3 = dir.join("unused.c");
    std::fs::write(&c3, "long c_should_not_be_pulled(void) { return 0xDEAD; }\n").unwrap();

    let o1 = dir.join("outer.o");
    let o2 = dir.join("inner.o");
    let o3 = dir.join("unused.o");
    for (src, obj) in [(&c1, &o1), (&c2, &o2), (&c3, &o3)] {
        let st = Command::new("/usr/bin/clang")
            .args(["-target", target, "-O2", "-fPIC", "-fno-asynchronous-unwind-tables", "-c"])
            .arg(src)
            .arg("-o")
            .arg(obj)
            .output()
            .expect("run clang cross -c");
        assert!(
            st.status.success(),
            "clang --target {target} failed:\n{}",
            String::from_utf8_lossy(&st.stderr)
        );
    }

    let ar = dir.join("libctest.a");
    let st = Command::new(llvm_tool("llvm-ar"))
        .args(["rcs"])
        .arg(&ar)
        .args([&o1, &o2, &o3])
        .output()
        .expect("run llvm-ar");
    assert!(st.status.success(), "llvm-ar failed:\n{}", String::from_utf8_lossy(&st.stderr));
    ar
}

#[test]
fn elf64_static_archive_link_aarch64_and_x86_64_and_static_pie() {
    use concorde_codegen::libout::compile_elf_staticlib_bytes;

    let ctx = MetalContext::empty().expect("MetalContext");

    for (target, cfg_dyn, cfg_spie, tag) in [
        (
            "aarch64-unknown-linux-gnu",
            ElfConfig::AARCH64_LINUX_GNU,
            ElfConfig { static_pie: true, ..ElfConfig::AARCH64_LINUX_MUSL },
            "a64",
        ),
        (
            "x86_64-unknown-linux-gnu",
            ElfConfig::X86_64_LINUX_GNU,
            ElfConfig { static_pie: true, ..ElfConfig::X86_64_LINUX_MUSL },
            "x86",
        ),
    ] {
        let ar_path = compile_c_archive(target, tag);

        // Build a Concorde module calling `c_outer(10, 2)` with ZERO other external imports.
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 256, funcs: 4, blocks: 8 }).unwrap();
        let imp_outer = m.import("c_outer");
        let main_fn = m.declare_func();
        {
            let mut b = FuncBuilder::new(&mut m, main_fn, 0);
            let _ = b.block();
            let a = b.konst_new(TY_I64, 10);
            let k = b.konst_new(TY_I64, 2);
            let r = b.call_ext(imp_outer, &[(TY_I64, a), (TY_I64, k)], Some(TY_I64)).unwrap();
            b.ret_val(TY_I64, r);
            b.finish();
        }
        m.entry_func = main_fn.0;
        m.names = vec!["main".into()];
        m.static_archives.push(ar_path.clone());

        // 1. Dynamic PIE with `.a` statically linked in: `c_outer` must NOT appear in `.dynsym`!
        let (dyn_bytes, _) = compile_bytes(&mut m, cfg_dyn).expect("compile ELF64 with .a");
        let dyn_tmp = std::env::temp_dir().join(format!("concorde_ar_dyn_{tag}_{}.elf", std::process::id()));
        std::fs::write(&dyn_tmp, &dyn_bytes).unwrap();
        let ro = run_tool("llvm-readobj", &["--all"], &dyn_tmp);
        let dis = run_tool("llvm-objdump", &["-d"], &dyn_tmp);
        let _ = std::fs::remove_file(&dyn_tmp);
        assert!(!ro.contains("c_outer"), "c_outer should be statically linked, not a dynamic import:\n{ro}");
        assert!(!ro.contains("c_inner"), "c_inner should be statically linked:\n{ro}");
        assert!(!dis.contains("<unknown>") && !dis.contains("(bad)"), "bad insn after static link:\n{dis}");

        // 2. Static-PIE (`+crt-static`): ZERO `PT_INTERP`, ZERO `DT_NEEDED`, `ET_DYN` + `DF_1_PIE`, `RELATIVE`-only!
        let (spie_bytes, _) = compile_bytes(&mut m, cfg_spie).expect("compile static-PIE ELF64 with .a");
        let spie_tmp = std::env::temp_dir().join(format!("concorde_ar_spie_{tag}_{}.elf", std::process::id()));
        std::fs::write(&spie_tmp, &spie_bytes).unwrap();
        let ro_spie = run_tool("llvm-readobj", &["--all"], &spie_tmp);
        let dis_spie = run_tool("llvm-objdump", &["-d"], &spie_tmp);
        let _ = std::fs::remove_file(&spie_tmp);
        assert!(ro_spie.contains("Type: SharedObject (0x3)"), "static-PIE must be ET_DYN:\n{ro_spie}");
        assert!(!ro_spie.contains("PT_INTERP"), "static-PIE must NOT have PT_INTERP:\n{ro_spie}");
        assert!(!ro_spie.contains("NEEDED"), "static-PIE with 0 dyn imports must have 0 DT_NEEDED:\n{ro_spie}");
        assert!(ro_spie.contains("PIE"), "static-PIE must set DF_1_PIE:\n{ro_spie}");
        assert!(!ro_spie.contains("GLOB_DAT"), "static-PIE with 0 dyn imports must have 0 GLOB_DAT:\n{ro_spie}");
        assert!(ro_spie.contains("RELATIVE"), "static-PIE must have RELATIVE relocs for linked GOT/data:\n{ro_spie}");
        assert!(!dis_spie.contains("<unknown>") && !dis_spie.contains("(bad)"), "bad insn in static-PIE:\n{dis_spie}");
        if tag == "a64" {
            assert!(
                dis_spie.contains("adrp\tx9") && dis_spie.contains("br\tx10"),
                "missing AArch64 static-PIE self-reloc trampoline:\n{dis_spie}"
            );
        } else {
            assert!(
                dis_spie.contains("leaq") && dis_spie.contains("(%rip), %r9") && dis_spie.contains("addq\t$0x18, %r10"),
                "missing x86_64 static-PIE self-reloc trampoline:\n{dis_spie}"
            );
        }

        // 3. Round-trip: compile a Concorde ELF64 `staticlib` `.a` and link IT into another Concorde ELF64 binary!
        let mut lib_m = ModuleBuf::new(&ctx, Caps { ops: 256, funcs: 4, blocks: 8 }).unwrap();
        let f_add = lib_m.declare_func();
        {
            let mut b = FuncBuilder::new(&mut lib_m, f_add, 0);
            let _ = b.block();
            let p0 = b.param(TY_I64, 0);
            let p1 = b.param(TY_I64, 1);
            let sum = b.bin_new(OP_ADD, TY_I64, p0, p1);
            b.ret_val(TY_I64, sum);
            b.finish();
        }
        lib_m.entry_func = u32::MAX;
        lib_m.add_export("concorde_lib_add", f_add);
        let (lib_ar, _) = compile_elf_staticlib_bytes(&mut lib_m, cfg_dyn).expect("ELF64 staticlib");
        let lib_ar_path = ar_path.parent().unwrap().join("libconcorde_add.a");
        std::fs::write(&lib_ar_path, &lib_ar).unwrap();

        let mut app_m = ModuleBuf::new(&ctx, Caps { ops: 256, funcs: 4, blocks: 8 }).unwrap();
        let imp_add = app_m.import("concorde_lib_add");
        let app_main = app_m.declare_func();
        {
            let mut b = FuncBuilder::new(&mut app_m, app_main, 0);
            let _ = b.block();
            let x = b.konst_new(TY_I64, 19);
            let y = b.konst_new(TY_I64, 23);
            let r = b.call_ext(imp_add, &[(TY_I64, x), (TY_I64, y)], Some(TY_I64)).unwrap();
            b.ret_val(TY_I64, r);
            b.finish();
        }
        app_m.entry_func = app_main.0;
        app_m.static_archives.push(lib_ar_path);
        let (rt_bytes, _) = compile_bytes(&mut app_m, cfg_spie).expect("round-trip static-PIE link");
        let rt_tmp = std::env::temp_dir().join(format!("concorde_rt_{tag}_{}.elf", std::process::id()));
        std::fs::write(&rt_tmp, &rt_bytes).unwrap();
        let ro_rt = run_tool("llvm-readobj", &["--all"], &rt_tmp);
        let _ = std::fs::remove_file(&rt_tmp);
        assert!(!ro_rt.contains("PT_INTERP"), "round-trip static-PIE must have 0 PT_INTERP");
        assert!(!ro_rt.contains("concorde_lib_add"), "concorde_lib_add must be statically resolved");

        let _ = std::fs::remove_dir_all(ar_path.parent().unwrap());
    }
}

fn build_ffi_lib_module(ctx: &MetalContext, macho: bool) -> ModuleBuf {
    let mut m = ModuleBuf::new(ctx, Caps { ops: 1024, funcs: 8, blocks: 32 }).unwrap();
    let sym = |s: &str| if macho { format!("_{s}") } else { s.to_string() };
    let ro_str = m.add_rodata(b"concorde10\0", 1); // strlen = 10
    let counter_off = m.add_data(&100u64.to_le_bytes(), 8);
    let _tlv0 = m.add_tlv(Some(&7u64.to_le_bytes()), 8, 8);
    let _tlv1 = m.add_tlv(None, 8, 8);
    let imp_strlen = m.import(&sym("strlen"));

    let helper = m.declare_func();
    let exported = m.declare_func();
    let dead = m.declare_func();

    // Dead function (must be stripped even when `entry_func == u32::MAX`!).
    {
        let mut b = FuncBuilder::new(&mut m, dead, 0);
        let _ = b.block();
        let z = b.konst_new(TY_I64, 0xBAD);
        b.ret_val(TY_I64, z);
        b.finish();
    }
    // Internal helper: `x * 2 + strlen("concorde10") + tlv0(=7) + tlv1(0,1,...)` while incrementing `tlv1`
    {
        let mut b = FuncBuilder::new(&mut m, helper, 0);
        let _ = b.block();
        let x = b.param(TY_I64, 0);
        let two = b.konst_new(TY_I64, 2);
        let prod = b.bin_new(OP_MUL, TY_I64, x, two);
        let sp = b.slot(TY_PTR);
        b.global_addr(sp, true, ro_str);
        let slen = b.call_ext(imp_strlen, &[(TY_PTR, sp)], Some(TY_I64)).unwrap();
        let sum = b.bin_new(OP_ADD, TY_I64, prod, slen);
        let t0p = b.tls_addr(0);
        let t1p = b.tls_addr(1);
        let t0v = b.slot(TY_I64);
        let t1v = b.slot(TY_I64);
        b.load(TY_I64, t0v, t0p, 0);
        b.load(TY_I64, t1v, t1p, 0);
        let one = b.konst_new(TY_I64, 1);
        let t1n = b.bin_new(OP_ADD, TY_I64, t1v, one);
        b.store(TY_I64, t1p, t1n, 0);
        let s2 = b.bin_new(OP_ADD, TY_I64, sum, t0v);
        let s3 = b.bin_new(OP_ADD, TY_I64, s2, t1v);
        b.ret_val(TY_I64, s3);
        b.finish();
    }
    // Exported FFI function `concorde_ffi_compute(a, b)`:
    // increments `concorde_ffi_counter` by 1 and returns `helper(a) + b + new_counter` = `(2*a + 10) + b + counter`!
    {
        let mut b = FuncBuilder::new(&mut m, exported, 0);
        let _ = b.block();
        let a = b.param(TY_I64, 0);
        let bv = b.param(TY_I64, 1);
        let h = b.call(helper, &[(TY_I64, a)], Some(TY_I64)).unwrap();
        let cp = b.slot(TY_PTR);
        b.global_addr(cp, false, counter_off);
        let cur = b.slot(TY_I64);
        b.load(TY_I64, cur, cp, 0);
        let one = b.konst_new(TY_I64, 1);
        let next = b.bin_new(OP_ADD, TY_I64, cur, one);
        b.store(TY_I64, cp, next, 0);
        let s1 = b.bin_new(OP_ADD, TY_I64, h, bv);
        let s2 = b.bin_new(OP_ADD, TY_I64, s1, next);
        b.ret_val(TY_I64, s2);
        b.finish();
    }

    m.entry_func = u32::MAX; // Library crate — NO `fn main()`!
    m.add_export(&sym("concorde_ffi_compute"), exported);
    m.add_data_export(&sym("concorde_ffi_counter"), counter_off);
    m
}

#[test]
fn libout_cdylib_and_staticlib_live_ffi_execution_arm64_and_cross() {
    use concorde_codegen::libout::*;
    use std::ffi::{CStr, CString, c_char, c_int, c_void};

    unsafe extern "C" {
        fn dlopen(path: *const c_char, mode: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, sym: *const c_char) -> *mut c_void;
        fn dlclose(handle: *mut c_void) -> c_int;
        fn dlerror() -> *const c_char;
    }

    let mut ctx = MetalContext::empty().expect("MetalContext");
    let dir = std::env::temp_dir().join(format!("concorde_libout_ffi_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    // --- 1. Host ARM64 Mach-O `cdylib` (`.dylib`) -> LIVE `dlopen` + `dlsym` + call! ---
    let m_mac = build_ffi_lib_module(&ctx, true);
    let dylib_path = dir.join("libconcorde_ffi.dylib");
    compile_macho_arm64_cdylib_collect(&m_mac, dylib_path.to_str().unwrap(), true).expect("ARM64 cdylib");

    let ot = Command::new("/usr/bin/otool").args(["-hvL"]).arg(&dylib_path).output().unwrap();
    assert!(ot.status.success());
    let ot_s = String::from_utf8_lossy(&ot.stdout);
    assert!(ot_s.contains("DYLIB") && ot_s.contains("@rpath/libconcorde_ffi.dylib"), "otool:\n{ot_s}");

    let cs = Command::new("/usr/bin/codesign").args(["--verify", "--strict"]).arg(&dylib_path).output().unwrap();
    assert!(cs.status.success(), "codesign verify failed: {}", String::from_utf8_lossy(&cs.stderr));

    // SAFETY: `dylib_path` is a freshly signed ARM64 Mach-O dylib exporting `concorde_ffi_compute` and `concorde_ffi_counter`.
    unsafe {
        let cpath = CString::new(dylib_path.to_str().unwrap()).unwrap();
        let h = dlopen(cpath.as_ptr(), 2 /* RTLD_NOW */);
        if h.is_null() {
            let err = dlerror();
            let msg = if err.is_null() { "unknown" } else { CStr::from_ptr(err).to_str().unwrap_or("?") };
            panic!("dlopen({}) failed: {msg}", dylib_path.display());
        }
        let fn_ptr = dlsym(h, c"concorde_ffi_compute".as_ptr());
        assert!(!fn_ptr.is_null(), "dlsym(concorde_ffi_compute) returned NULL");
        let cnt_ptr = dlsym(h, c"concorde_ffi_counter".as_ptr()) as *const u64;
        assert!(!cnt_ptr.is_null(), "dlsym(concorde_ffi_counter) returned NULL");
        assert_eq!(*cnt_ptr, 100);

        let f: extern "C" fn(i64, i64) -> i64 = std::mem::transmute(fn_ptr);
        // Call 1: counter 100 -> 101; (2*15 + 10 + tlv0(7) + tlv1(0)) + 5 + 101 = 153
        assert_eq!(f(15, 5), 153);
        assert_eq!(*cnt_ptr, 101);
        // Call 2: counter 101 -> 102; (2*20 + 10 + tlv0(7) + tlv1(1)) + 7 + 102 = 167
        assert_eq!(f(20, 7), 167);
        assert_eq!(*cnt_ptr, 102);
        assert_eq!(dlclose(h), 0);
    }

    // --- 2. Host ARM64 Mach-O `staticlib` (`.a`) -> LIVE `clang main.c libfoo.a -o ffi_bin && ./ffi_bin`! ---
    let ar_path = dir.join("libconcorde_ffi.a");
    compile_macho_arm64_staticlib_collect(&m_mac, ar_path.to_str().unwrap(), true).expect("ARM64 staticlib");
    let main_c = dir.join("main.c");
    let ffi_bin = dir.join("ffi_bin");
    std::fs::write(
        &main_c,
        r#"
#include <stdint.h>
#include <stdio.h>
extern int64_t concorde_ffi_compute(int64_t a, int64_t b);
extern uint64_t concorde_ffi_counter;
int main(void) {
    int64_t r1 = concorde_ffi_compute(15, 5);
    int64_t r2 = concorde_ffi_compute(20, 7);
    printf("%lld,%lld,%llu\n", (long long)r1, (long long)r2, (unsigned long long)concorde_ffi_counter);
    return (r1 == 153 && r2 == 167 && concorde_ffi_counter == 102) ? 0 : 1;
}
"#,
    )
    .unwrap();
    let link_out = Command::new("/usr/bin/clang")
        .arg(&main_c)
        .arg(&ar_path)
        .arg("-o")
        .arg(&ffi_bin)
        .output()
        .expect("clang link staticlib");
    assert!(
        link_out.status.success(),
        "clang link with Concorde staticlib failed:\n{}",
        String::from_utf8_lossy(&link_out.stderr)
    );
    let run_out = Command::new(&ffi_bin).output().expect("execute clang-linked staticlib binary");
    assert!(
        run_out.status.success(),
        "ffi_bin failed (rc={:?}): stdout={} stderr={}",
        run_out.status.code(),
        String::from_utf8_lossy(&run_out.stdout),
        String::from_utf8_lossy(&run_out.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&run_out.stdout).trim(), "153,167,102");

    // --- 3. Cross-target `x86_64-apple-darwin` `cdylib` (GPU == CPU!) & `staticlib` ---
    let (x86_dy_cpu, _) =
        compile_macho_x86_cdylib_bytes(&m_mac, "@rpath/libx86_ffi.dylib", true, None).expect("x86 dylib cpu");
    let (x86_dy_gpu, _) =
        compile_macho_x86_cdylib_bytes(&m_mac, "@rpath/libx86_ffi.dylib", true, Some(&mut ctx)).expect("x86 dylib gpu");
    assert_eq!(x86_dy_gpu, x86_dy_cpu, "x86_64 Mach-O cdylib GPU != CPU!");
    let x86_dy_path = dir.join("libx86_ffi.dylib");
    std::fs::write(&x86_dy_path, &x86_dy_gpu).unwrap();
    let dis_x86 = run_tool("llvm-objdump", &["-d"], &x86_dy_path);
    assert!(!dis_x86.contains("<unknown>") && !dis_x86.contains("(bad)"), "bad insn in x86 dylib:\n{dis_x86}");
    let nm_x86 = run_tool("llvm-nm", &["-gU"], &x86_dy_path);
    assert!(nm_x86.contains("_concorde_ffi_compute") && nm_x86.contains("_concorde_ffi_counter"), "nm:\n{nm_x86}");

    let (x86_ar_cpu, _) = compile_macho_x86_staticlib_bytes(&m_mac, true, None).expect("x86 staticlib cpu");
    let (x86_ar_gpu, _) = compile_macho_x86_staticlib_bytes(&m_mac, true, Some(&mut ctx)).expect("x86 staticlib gpu");
    assert_eq!(x86_ar_gpu, x86_ar_cpu, "x86_64 Mach-O staticlib GPU != CPU!");
    assert!(x86_ar_gpu.starts_with(b"!<arch>\n"));

    // --- 4. Cross-target Linux ELF64 `.so` (`cdylib`, AArch64 & x86_64 GPU == CPU!) & `.a` (`staticlib`) ---
    let mut m_elf = build_ffi_lib_module(&ctx, false);
    let (so_a64, _) = compile_elf_cdylib_bytes(&mut m_elf, ElfConfig::AARCH64_LINUX_CDYLIB, None).expect("a64 .so");
    let so_a64_path = dir.join("libffi_a64.so");
    std::fs::write(&so_a64_path, &so_a64).unwrap();
    let ro_a64 = run_tool("llvm-readobj", &["--all"], &so_a64_path);
    assert!(ro_a64.contains("Type: SharedObject (0x3)"));
    assert!(ro_a64.contains("Entry: 0x0"));
    assert!(!ro_a64.contains("PT_INTERP"));
    assert!(ro_a64.contains("SONAME"));
    assert!(ro_a64.contains("concorde_ffi_compute") && ro_a64.contains("concorde_ffi_counter"));

    let (so_x86_cpu, _) =
        compile_elf_cdylib_bytes(&mut m_elf, ElfConfig::X86_64_LINUX_CDYLIB, None).expect("x86 .so cpu");
    let (so_x86_gpu, _) =
        compile_elf_cdylib_bytes(&mut m_elf, ElfConfig::X86_64_LINUX_CDYLIB, Some(&mut ctx)).expect("x86 .so gpu");
    assert_eq!(so_x86_gpu, so_x86_cpu, "x86_64 ELF64 .so GPU != CPU!");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn elf64_musl_unwind_stubs_dso_handle_and_cdylib_needed_disasm() {
    use concorde_codegen::libout::compile_elf_cdylib_bytes;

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
            let z = b.konst_new(TY_I64, 0);
            let _ = b.call_ext(imp_bt, &[(TY_I64, z), (TY_PTR, dso)], Some(TY_I64));
            let _ = b.call_ext(imp_del, &[(TY_PTR, dso)], None);
            let _ = b.call_ext(imp_rel, &[(TY_PTR, dso)], Some(TY_I64));
            let _ = b.call_ext(imp_write, &[(TY_I64, z), (TY_PTR, dso), (TY_I64, z)], Some(TY_I64));
            let c = b.konst_new(TY_I64, 0);
            let bb_trap = b.new_block();
            let bb_ok = b.new_block();
            b.jmp_nz(c, bb_trap);
            b.br(bb_ok);
            b.place(bb_trap);
            let _ = b.call_ext(imp_res, &[(TY_PTR, dso)], None);
            b.br(bb_ok);
            b.place(bb_ok);
            let r = b.konst_new(TY_I32, 0);
            b.ret_val(TY_I32, r);
            b.finish();
        }
        if is_shared {
            m.entry_func = u32::MAX;
            m.add_export("ci_ffi_fn", f);
        } else {
            m.entry_func = f.0;
        }
        m
    };

    for (musl_cfg, cdylib_cfg, tag) in [
        (ElfConfig::AARCH64_LINUX_MUSL, ElfConfig::AARCH64_LINUX_CDYLIB, "a64"),
        (ElfConfig::X86_64_LINUX_MUSL, ElfConfig::X86_64_LINUX_CDYLIB, "x86"),
    ] {
        // 1. Dynamic `LinuxMusl`: ONLY `libc.so`, ZERO `libgcc_s.so.1`, ZERO `UND __dso_handle`, ZERO `UND _Unwind_*`.
        let mut m_musl = build_mod(false);
        let (musl_bytes, _) = compile_bytes(&mut m_musl, musl_cfg).expect("musl elf");
        let p_musl = std::env::temp_dir().join(format!("concorde_musl_uw_{tag}_{}.elf", std::process::id()));
        std::fs::write(&p_musl, &musl_bytes).unwrap();
        let ro_m = run_tool("llvm-readobj", &["--all"], &p_musl);
        let dis_m = run_tool("llvm-objdump", &["-d"], &p_musl);
        let _ = std::fs::remove_file(&p_musl);
        assert!(ro_m.contains("Shared library: [libc.so]"), "musl must need libc.so:\n{ro_m}");
        assert!(!ro_m.contains("libgcc_s.so.1"), "musl must NEVER load glibc libgcc_s.so.1:\n{ro_m}");
        assert!(!ro_m.contains("libc.so.6"), "musl must NEVER load glibc libc.so.6:\n{ro_m}");
        assert!(!ro_m.contains("__dso_handle"), "musl must not have UND __dso_handle:\n{ro_m}");
        assert!(!ro_m.contains("_Unwind_"), "musl must not have UND _Unwind_*:\n{ro_m}");
        assert!(!dis_m.contains("<unknown>") && !dis_m.contains("(bad)"), "bad insn in musl:\n{dis_m}");
        if tag == "a64" {
            assert!(dis_m.contains("mov\tw0, #0x5") && dis_m.contains("brk\t#0x1"), "missing a64 unwind stubs:\n{dis_m}");
        } else {
            assert!(dis_m.contains("movl\t$0x5, %eax") && dis_m.contains("ud2"), "missing x86 unwind stubs:\n{dis_m}");
        }

        // 2. GNU `cdylib`: `DT_NEEDED` includes `libc.so.6`, `libm.so.6`, `libgcc_s.so.1`; ZERO `UND __dso_handle`.
        let mut m_so = build_mod(true);
        let (so_bytes, _) = compile_elf_cdylib_bytes(&mut m_so, cdylib_cfg, None).expect("cdylib elf");
        let p_so = std::env::temp_dir().join(format!("concorde_cdylib_uw_{tag}_{}.so", std::process::id()));
        std::fs::write(&p_so, &so_bytes).unwrap();
        let ro_s = run_tool("llvm-readobj", &["--all"], &p_so);
        let dis_s = run_tool("llvm-objdump", &["-d"], &p_so);
        let _ = std::fs::remove_file(&p_so);
        assert!(ro_s.contains("Shared library: [libc.so.6]"), "cdylib missing libc.so.6:\n{ro_s}");
        assert!(ro_s.contains("Shared library: [libm.so.6]"), "cdylib missing libm.so.6:\n{ro_s}");
        assert!(ro_s.contains("Shared library: [libgcc_s.so.1]"), "cdylib missing libgcc_s.so.1:\n{ro_s}");
        assert!(!ro_s.contains("__dso_handle"), "cdylib must not have UND __dso_handle:\n{ro_s}");
        assert!(ro_s.contains("_Unwind_Backtrace"), "cdylib resolves _Unwind_Backtrace from libgcc_s.so.1:\n{ro_s}");
        assert!(!dis_s.contains("<unknown>") && !dis_s.contains("(bad)"), "bad insn in cdylib:\n{dis_s}");
    }
}
