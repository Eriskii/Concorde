//! Structural and disassembly validation of direct zero-`ld` ELF64 executables (`concorde_codegen::elf`)
//! using LLVM's `llvm-readobj --all` and `llvm-objdump -d --dwarf=frames`.

mod common;

use std::path::PathBuf;
use std::process::Command;

use common::{assert_has_all, assert_has_none, build_dso_unwind_module, inspect_elf, llvm_tool, run_tool};
use concorde_codegen::builder::FuncBuilder;
use concorde_codegen::elf::{ElfArch, ElfConfig, compile_bytes};
use concorde_codegen::ir::{Caps, LPAD_CATCH, ModuleBuf, RelocTarget};
use concorde_codegen::opcodes::*;
use concorde_gpu::MetalContext;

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

    let (ro, dis) = inspect_elf(&bytes, "elf_gnu", &["-d", "--dwarf=frames"]);

    assert_has_all(
        &ro,
        &[
            "Format: elf64-littleaarch64",
            "Type: SharedObject (0x3)",
            "Machine: EM_AARCH64 (0xB7)",
            "Type: PT_PHDR",
            "Type: PT_INTERP",
            "Type: PT_DYNAMIC",
            "Type: PT_TLS",
            "Type: PT_GNU_EH_FRAME",
            "Type: PT_GNU_STACK",
            "Shared library: [libc.so.6]",
            "Shared library: [libm.so.6]",
            "Shared library: [libgcc_s.so.1]",
            "GNU_HASH",
            "FLAGS_1",
            "PIE",
            "R_AARCH64_RELATIVE",
            "R_AARCH64_GLOB_DAT",
            "__libc_start_main",
            "write",
            "exported_helper",
            "_start",
            "live_helper",
        ],
        "elf_gnu readobj",
    );
    assert_has_none(&ro, &["dead_fn", "should_be_stripped_dead_import", "__tlv_bootstrap"], "elf_gnu readobj");

    assert_has_all(
        &dis,
        &[
            "<_start>:",
            "mov\tx29, #0x0",
            "mov\tx30, #0x0",
            "ldr\tx1, [sp]",
            "add\tx2, sp, #0x8",
            "blr\tx16",
            "mrs\tx0, TPIDR_EL0",
            "add\tx0, x0, #0x10",
            "add\tx0, x0, #0x20",
            "CIE",
            "FDE",
            "zPLR",
            "DW_CFA_def_cfa: reg29 +16",
            "DW_CFA_offset: reg19 -24",
            "DW_CFA_offset: reg22 -48",
        ],
        "elf_gnu objdump",
    );
}

#[test]
fn elf64_linux_musl_interp_and_needed() {
    let ctx = MetalContext::empty().expect("MetalContext");
    let mut m = build_rich_module(&ctx);
    let (bytes, _) = compile_bytes(&mut m, ElfConfig::AARCH64_LINUX_MUSL).expect("compile ELF64 musl");

    let (ro, _) = inspect_elf(&bytes, "elf_musl", &[]);
    assert_has_all(&ro, &["Type: SharedObject (0x3)", "Shared library: [libc.so]"], "elf_musl");
    assert_has_none(&ro, &["libc.so.6"], "elf_musl");
    assert!(bytes.windows(24).any(|w| w == b"/lib/ld-musl-aarch64.so."), "missing musl PT_INTERP string");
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
    let (ro_out, dis) = inspect_elf(&bytes, "elf_none", &["-d"]);
    assert_has_all(&ro_out, &["Type: Executable (0x2)", "Machine: EM_AARCH64 (0xB7)", "Entry: 0x40001000"], "elf_none");
    assert_has_none(&ro_out, &["PT_INTERP", "PT_DYNAMIC", ".rela.dyn"], "elf_none");
    assert_has_all(&dis, &["<_start>:", "mov\tx0, #0x2a"], "elf_none disasm");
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
        m.link_files.push(ar_path.clone());

        // 1. Dynamic PIE with `.a` statically linked in: `c_outer` must NOT appear in `.dynsym`!
        let (dyn_bytes, _) = compile_bytes(&mut m, cfg_dyn).expect("compile ELF64 with .a");
        let (ro, dis) = inspect_elf(&dyn_bytes, &format!("ar_dyn_{tag}"), &["-d"]);
        assert_has_none(&ro, &["c_outer", "c_inner"], "ar_dyn");
        assert_has_none(&dis, &["<unknown>", "(bad)"], "ar_dyn dis");

        // 2. Static-PIE (`+crt-static`): ZERO `PT_INTERP`, ZERO `DT_NEEDED`, `ET_DYN` + `DF_1_PIE`, `RELATIVE`-only!
        let (spie_bytes, _) = compile_bytes(&mut m, cfg_spie).expect("compile static-PIE ELF64 with .a");
        let (ro_spie, dis_spie) = inspect_elf(&spie_bytes, &format!("ar_spie_{tag}"), &["-d"]);
        assert_has_all(&ro_spie, &["Type: SharedObject (0x3)", "PIE", "RELATIVE"], "ar_spie");
        assert_has_none(&ro_spie, &["PT_INTERP", "NEEDED", "GLOB_DAT"], "ar_spie");
        assert_has_none(&dis_spie, &["<unknown>", "(bad)"], "ar_spie dis");
        if tag == "a64" {
            assert_has_all(&dis_spie, &["adrp\tx9", "br\tx10"], "a64 static-PIE trampoline");
        } else {
            assert_has_all(&dis_spie, &["leaq", "(%rip), %r9", "addq\t$0x18, %r10"], "x86 static-PIE trampoline");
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
        app_m.link_files.push(lib_ar_path);
        let (rt_bytes, _) = compile_bytes(&mut app_m, cfg_spie).expect("round-trip static-PIE link");
        let (ro_rt, _) = inspect_elf(&rt_bytes, &format!("rt_{tag}"), &[]);
        assert_has_none(&ro_rt, &["PT_INTERP", "concorde_lib_add"], "round-trip static-PIE");

        let _ = std::fs::remove_dir_all(ar_path.parent().unwrap());
    }
}

/// Shared libraries among `link_files`: the program asks for one if it uses something of it, before the system's.
#[test]
fn elf64_shared_libraries_are_needed_where_used() {
    use concorde_codegen::libout::compile_elf_cdylib_collect;
    let ctx = MetalContext::empty().expect("MetalContext");
    let dir = std::env::temp_dir().join(format!("concorde_elf_needed_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    for (lib_cfg, cfg, bare, tag) in [
        (ElfConfig::AARCH64_LINUX_CDYLIB, ElfConfig::AARCH64_LINUX_GNU, ElfConfig::AARCH64_NONE, "a64"),
        (ElfConfig::X86_64_LINUX_CDYLIB, ElfConfig::X86_64_LINUX_GNU, ElfConfig { arch: ElfArch::X86_64, ..ElfConfig::AARCH64_NONE }, "x86"),
    ] {
        let dir = dir.join(tag);
        std::fs::create_dir_all(&dir).unwrap();
        // One function without arguments that returns what `import` does, or a number.
        let module = |export: Option<&str>, import: Option<&str>| {
            let mut m = ModuleBuf::new(&ctx, Caps { ops: 64, funcs: 2, blocks: 4 }).unwrap();
            let f = m.declare_func();
            let imp = import.map(|n| m.import(n));
            let mut b = FuncBuilder::new(&mut m, f, 0);
            let _ = b.block();
            let v = match imp {
                Some(imp) => b.call_ext(imp, &[], Some(TY_I64)).unwrap(),
                None => b.konst_new(TY_I64, 7),
            };
            b.ret_val(TY_I64, v);
            b.finish();
            m.entry_func = if export.is_some() { u32::MAX } else { f.0 };
            if let Some(name) = export {
                m.add_export(name, f);
            }
            m
        };
        let mut files = vec![];
        for (file, export) in [("libused.so", "from_used"), ("libidle.so", "from_idle"), ("libuser.so", "from_user")] {
            // (The last one uses the first: an undefined symbol there is not a definition.)
            let mut m = module(Some(export), (file == "libuser.so").then_some("from_used"));
            let path = dir.join(file);
            compile_elf_cdylib_collect(&mut m, lib_cfg, path.to_str().unwrap(), None).expect("a library");
            files.push(path);
        }
        let mut m = module(None, Some("from_used"));
        m.link_files = vec![files[1].clone(), files[2].clone(), files[0].clone()];
        m.dylibs = vec!["libresolv.so.2".into()];
        let (exe, _) = compile_bytes(&mut m, cfg).expect("a program");
        let (ro, _) = inspect_elf(&exe, &format!("needed_{tag}"), &[]);
        let needed: Vec<&str> =
            ro.lines().filter_map(|l| l.split_once("Shared library: [")?.1.split(']').next()).collect();
        assert_eq!(needed, ["libused.so", "libresolv.so.2", "libc.so.6", "libm.so.6", "libgcc_s.so.1"]);

        // A name that nothing defines: in our code (unless it is weak), and in C code.
        let undefined =
            |m: &mut ModuleBuf| compile_bytes(m, cfg).map(drop).map_err(|e| e.contains("undefined symbols: "));
        let mut lone = module(None, Some("from_used"));
        lone.link_files = files[1..].to_vec();
        assert_eq!(undefined(&mut lone), Err(true));
        lone.weak_imports.push("from_used".into());
        assert_eq!(undefined(&mut lone), Ok(()));
        for (weak, want) in [("", Err(true)), ("__attribute__((weak))", Ok(()))] {
            let (src, obj) = (dir.join("undefined.c"), dir.join("undefined.o"));
            let code = format!("long gone(void) {weak}; long in_c(void) {{ return gone ? gone() : 7; }}");
            std::fs::write(&src, code).unwrap();
            let triple = if tag == "a64" { "aarch64-unknown-linux-gnu" } else { "x86_64-unknown-linux-gnu" };
            let mut cc = Command::new("/usr/bin/clang");
            cc.args(["-target", triple, "-O2", "-w", "-fPIC", "-c"]).arg(&src).arg("-o").arg(&obj);
            assert!(cc.status().expect("run clang").success());
            let mut m = module(None, Some("in_c"));
            m.link_files = vec![obj];
            assert_eq!(undefined(&mut m), want, "{tag}: `gone` {weak}");
        }

        let other = if tag == "a64" { ElfConfig::X86_64_LINUX_GNU } else { ElfConfig::AARCH64_LINUX_GNU };
        assert!(compile_bytes(&mut m, other).is_err(), "a library for another processor");
        assert!(compile_bytes(&mut m, bare).unwrap_err().contains("no shared libraries"));
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// Constructors and destructors of C code are in the loader's lists, in a linker's order, or fail the build; what glibc
/// leaves to every program (`atexit`) is in the image.
#[test]
fn elf64_constructors_of_c_code_and_atexit() {
    use concorde_codegen::libout::compile_elf_cdylib_bytes;
    let ctx = MetalContext::empty().expect("MetalContext");
    let dir = std::env::temp_dir().join(format!("concorde_elf_ctors_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let source = "int atexit(void (*)(void)); volatile long done;
        __attribute__((constructor)) static void c3(void) { done = done * 10 + 3; }
        __attribute__((constructor(300))) static void c2(void) { done = done * 10 + 2; }
        __attribute__((constructor(200))) static void c1(void) { done = done * 10 + 1; }
        __attribute__((destructor)) static void end(void) { done = 0; }
        long in_c(void) { return done; }
        long with_atexit(void) { return atexit(end); }";
    std::fs::write(dir.join("c.c"), source).unwrap();
    for (triple, cfg) in [
        ("aarch64-unknown-linux-gnu", ElfConfig::AARCH64_LINUX_GNU),
        ("x86_64-unknown-linux-gnu", ElfConfig::X86_64_LINUX_GNU),
    ] {
        let object = |name: &str, flags: &[&str]| {
            let obj = dir.join(format!("{name}-{triple}.o"));
            let mut cc = Command::new("/usr/bin/clang");
            cc.args(["-target", triple, "-O1", "-fPIC", "-c"]).args(flags).arg(dir.join("c.c")).arg("-o").arg(&obj);
            assert!(cc.status().expect("run clang").success());
            obj
        };
        let module = |import: &str, obj: Option<&PathBuf>, is_lib: bool| {
            let mut m = ModuleBuf::new(&ctx, Caps { ops: 64, funcs: 2, blocks: 4 }).unwrap();
            let f = m.declare_func();
            let imp = m.import(import);
            let mut b = FuncBuilder::new(&mut m, f, 0);
            let _ = b.block();
            let v = b.call_ext(imp, &[], Some(TY_I64)).unwrap();
            b.ret_val(TY_I64, v);
            b.finish();
            m.entry_func = if is_lib { u32::MAX } else { f.0 };
            if is_lib {
                m.add_export("exported", f);
            }
            m.link_files = obj.into_iter().cloned().collect();
            m
        };
        // The tags of the dynamic table with their values, and the image's words by address (offset = address here).
        let dynamic = |b: &[u8]| -> Vec<(u64, u64)> {
            let word = |o: usize| u64::from_le_bytes(b[o..o + 8].try_into().unwrap());
            let phdrs = (0..b[56] as usize).map(|i| 64 + 56 * i);
            let at = phdrs.into_iter().find(|&p| b[p..p + 4] == [2, 0, 0, 0]).map(|p| word(p + 8) as usize).unwrap();
            (0..).map(|i| (word(at + 16 * i), word(at + 16 * i + 8))).take_while(|d| d.0 != 0).collect()
        };
        let list = |b: &[u8], tag: u64, size_tag: u64| -> Vec<u64> {
            let d = dynamic(b);
            let get = |t: u64| d.iter().find(|x| x.0 == t).map_or(0, |x| x.1 as usize);
            b[get(tag)..get(tag) + get(size_tag)].chunks(8).map(|w| u64::from_le_bytes(w.try_into().unwrap())).collect()
        };
        let has = |b: &[u8], name: &str| b.windows(name.len() + 2).any(|w| w == format!("\0{name}\0").as_bytes());
        let (init, fini) = ((25, 27), (26, 28));

        let obj = object("c", &[]);
        let exe = compile_bytes(&mut module("in_c", Some(&obj), false), cfg).expect("a program").0;
        let ctors = list(&exe, init.0, init.1);
        // (clang puts them into the text in the order of the source: 3, 2, 1.)
        assert!(ctors.len() == 3 && ctors[0] > ctors[1] && ctors[1] > ctors[2], "{ctors:x?}");
        assert_eq!(list(&exe, fini.0, fini.1).len(), 1);
        assert!(has(&exe, "__cxa_atexit"));

        // Without C code there are no lists, and a shared library drops its handlers when it is unloaded if it has some.
        let exe = compile_bytes(&mut module("atexit", None, false), cfg).expect("a program").0;
        assert!(has(&exe, "__cxa_atexit") && !has(&exe, "__cxa_finalize"));
        assert!(list(&exe, init.0, init.1).is_empty() && list(&exe, fini.0, fini.1).is_empty());
        for (import, handlers) in [("atexit", true), ("pthread_atfork", true), ("getpid", false)] {
            let so = compile_elf_cdylib_bytes(&mut module(import, None, true), cfg, None).expect("a library").0;
            assert_eq!((has(&so, "__cxa_finalize"), list(&so, fini.0, fini.1).len()), (handlers, handlers as usize));
        }
        // musl has these functions itself.
        let musl = if cfg.arch == ElfArch::Aarch64 { ElfConfig::AARCH64_LINUX_MUSL } else { ElfConfig::X86_64_LINUX_MUSL };
        let exe = compile_bytes(&mut module("atexit", None, false), musl).expect("a musl program").0;
        assert!(has(&exe, "atexit") && !has(&exe, "__cxa_atexit"));

        // What nobody would call is an error: lists of an older kind, and a program without a loader.
        let old = object("old", &["-fno-use-init-array"]);
        let e = compile_bytes(&mut module("in_c", Some(&old), false), cfg).unwrap_err();
        assert!(e.contains(".ctors"), "{e}");
        let bare = ElfConfig { arch: cfg.arch, ..ElfConfig::AARCH64_NONE };
        let e = compile_bytes(&mut module("in_c", Some(&obj), false), bare).unwrap_err();
        assert!(e.contains("constructors"), "{e}");
    }
    let _ = std::fs::remove_dir_all(&dir);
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
    for (musl_cfg, cdylib_cfg, tag) in [
        (ElfConfig::AARCH64_LINUX_MUSL, ElfConfig::AARCH64_LINUX_CDYLIB, "a64"),
        (ElfConfig::X86_64_LINUX_MUSL, ElfConfig::X86_64_LINUX_CDYLIB, "x86"),
    ] {
        let mut m_musl = build_dso_unwind_module(&ctx, false, "ci_ffi_fn");
        let (musl_bytes, _) = compile_bytes(&mut m_musl, musl_cfg).expect("musl elf");
        let (ro_m, dis_m) = inspect_elf(&musl_bytes, &format!("musl_uw_{tag}"), &["-d"]);
        assert_has_all(&ro_m, &["Shared library: [libc.so]"], "musl");
        assert_has_none(&ro_m, &["libgcc_s.so.1", "libc.so.6", "__dso_handle", "_Unwind_"], "musl");
        assert_has_none(&dis_m, &["<unknown>", "(bad)"], "musl dis");
        if tag == "a64" {
            assert_has_all(&dis_m, &["mov\tw0, #0x5", "brk\t#0x1"], "a64 unwind stubs");
        } else {
            assert_has_all(&dis_m, &["movl\t$0x5, %eax", "ud2"], "x86 unwind stubs");
        }

        let mut m_so = build_dso_unwind_module(&ctx, true, "ci_ffi_fn");
        let (so_bytes, _) = compile_elf_cdylib_bytes(&mut m_so, cdylib_cfg, None).expect("cdylib elf");
        let (ro_s, dis_s) = inspect_elf(&so_bytes, &format!("cdylib_uw_{tag}"), &["-d"]);
        assert_has_all(
            &ro_s,
            &["Shared library: [libc.so.6]", "Shared library: [libm.so.6]", "Shared library: [libgcc_s.so.1]", "_Unwind_Backtrace"],
            "cdylib",
        );
        assert_has_none(&ro_s, &["__dso_handle"], "cdylib");
        assert_has_none(&dis_s, &["<unknown>", "(bad)"], "cdylib dis");
    }
}
