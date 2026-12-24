//! Live C-linked `cdylib` and `staticlib` unwinding (`catch_unwind` / `_Unwind_RaiseException`) tests for:
//! - ARM64 Mach-O `cdylib` (`__TEXT,__unwind_info` + `__TEXT,__gcc_except_tab`, live `dlopen` + `dlsym`)
//! - ARM64 Mach-O `staticlib` (`__LD,__compact_unwind` + `__TEXT,__gcc_except_tab`, live `clang` link + execute)
//! - x86_64 Mach-O `cdylib` (`__TEXT,__unwind_info` + `__TEXT,__gcc_except_tab`, live Rosetta 2 `dlopen` + `dlsym`)
//! - x86_64 Mach-O `staticlib` (`__LD,__compact_unwind` + `__TEXT,__gcc_except_tab`, live Rosetta 2 `clang` link + execute)
//! - ELF64 AArch64 & x86_64 `staticlib` (`.eh_frame` + `.rela.eh_frame` + `.gcc_except_table`, `rust-lld` link + `llvm-dwarfdump --eh-frame`)

use std::path::{Path, PathBuf};
use std::process::Command;

use concorde_codegen::builder::FuncBuilder;
use concorde_codegen::elf::ElfConfig;
use concorde_codegen::ir::{Caps, LPAD_CATCH, ModuleBuf};
use concorde_codegen::libout::{
    compile_elf_staticlib_bytes, compile_macho_arm64_cdylib_collect, compile_macho_arm64_staticlib_collect,
    compile_macho_x86_cdylib_collect, compile_macho_x86_staticlib_collect,
};
use concorde_codegen::opcodes::*;
use concorde_gpu::MetalContext;

fn tmp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("concorde_libout_unwind_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn rosetta_available() -> bool {
    Command::new("/usr/bin/arch")
        .args(["-x86_64", "/usr/bin/true"])
        .output()
        .is_ok_and(|o| o.status.success())
}

fn find_rust_lld() -> Option<PathBuf> {
    let sysroot = Command::new("rustc").args(["--print", "sysroot"]).output().ok()?;
    if !sysroot.status.success() {
        return None;
    }
    let root = PathBuf::from(String::from_utf8_lossy(&sysroot.stdout).trim());
    let lib_rustlib = root.join("lib/rustlib");
    for entry in std::fs::read_dir(&lib_rustlib).ok()?.flatten() {
        let cand = entry.path().join("bin/rust-lld");
        if cand.is_file() {
            return Some(cand);
        }
    }
    None
}

fn find_llvm_tool(name: &str) -> Option<PathBuf> {
    if let Ok(out) = Command::new("xcrun").args(["--find", name]).output()
        && out.status.success()
    {
        let p = PathBuf::from(String::from_utf8_lossy(&out.stdout).trim());
        if p.is_file() {
            return Some(p);
        }
    }
    let sysroot = Command::new("rustc").args(["--print", "sysroot"]).output().ok()?;
    let root = PathBuf::from(String::from_utf8_lossy(&sysroot.stdout).trim());
    for entry in std::fs::read_dir(root.join("lib/rustlib")).ok()?.flatten() {
        let cand = entry.path().join("bin").join(name);
        if cand.is_file() {
            return Some(cand);
        }
    }
    None
}

/// Emit a small ULEB128 decoder advancing `ptr_slot` (`TY_PTR`) and returning the decoded `TY_I64` value.
fn emit_read_uleb(b: &mut FuncBuilder<'_>, ptr_slot: u32) -> u32 {
    let res = b.konst_new(TY_I64, 0);
    let shift = b.konst_new(TY_I64, 0);
    let zero = b.konst_new(TY_I64, 0);
    let one = b.konst_new(TY_I64, 1);
    let seven = b.konst_new(TY_I64, 7);
    let mask7f = b.konst_new(TY_I64, 0x7F);
    let mask80 = b.konst_new(TY_I64, 0x80);

    let loop_bb = b.new_block();
    let done_bb = b.new_block();
    b.br(loop_bb);

    b.place(loop_bb);
    let cur_p = b.slot(TY_PTR);
    b.copy(TY_PTR, cur_p, ptr_slot);
    let byte8 = b.slot(TY_I8);
    b.load(TY_I8, byte8, cur_p, 0);
    let byte64 = b.slot(TY_I64);
    b.op(OP_ZEXT, TY_I64, 0, byte64, byte8, 0);
    let next_p = b.bin_new(OP_ADD, TY_I64, cur_p, one);
    b.copy(TY_PTR, ptr_slot, next_p);

    let low = b.bin_new(OP_AND, TY_I64, byte64, mask7f);
    let shifted = b.bin_new(OP_SHL, TY_I64, low, shift);
    let new_res = b.bin_new(OP_OR, TY_I64, res, shifted);
    b.copy(TY_I64, res, new_res);

    let new_shift = b.bin_new(OP_ADD, TY_I64, shift, seven);
    b.copy(TY_I64, shift, new_shift);

    let cont_bits = b.bin_new(OP_AND, TY_I64, byte64, mask80);
    let cont_b = b.cmp_new(OP_ICMP_NE, TY_I64, cont_bits, zero);
    b.jmp_nz(cont_b, loop_bb);
    b.br(done_bb);

    b.place(done_bb);
    res
}

/// Build a library module (`entry_func == u32::MAX`) that throws via real `_Unwind_RaiseException` inside an
/// internal function, unwinds through an intermediate frame, and catches it at `ffi_catch_unwind(tag) -> i64`
/// using `m.set_personality(pers)` and a real LSDA-parsing personality routine.
fn build_catch_unwind_lib_module(ctx: &MetalContext) -> ModuleBuf {
    let mut m = ModuleBuf::new(ctx, Caps { ops: 2048, funcs: 16, blocks: 64 }).unwrap();
    m.entry_func = u32::MAX;

    let imp_raise = m.import("__Unwind_RaiseException");
    let imp_get_lsda = m.import("__Unwind_GetLanguageSpecificData");
    let imp_get_region = m.import("__Unwind_GetRegionStart");
    let imp_set_gr = m.import("__Unwind_SetGR");
    let imp_set_ip = m.import("__Unwind_SetIP");
    let imp_malloc = m.import("_malloc");
    let imp_free = m.import("_free");

    let pers = m.declare_func();
    let inner_throw = m.declare_func();
    let mid_frame = m.declare_func();
    let ffi_catch = m.declare_func();
    let ffi_no_panic = m.declare_func();

    m.set_personality(pers);
    m.add_export("ffi_catch_unwind", ffi_catch);
    m.add_export("ffi_no_panic", ffi_no_panic);

    // 1. Real Itanium ABI personality routine:
    //    `pers(version: i32, actions: i32, exc_class: u64, exc_obj: *mut u8, ctx: *mut u8) -> i32`
    {
        let mut b = FuncBuilder::new(&mut m, pers, 0);
        let _ver = b.param(TY_I32, 0);
        let actions = b.param(TY_I32, 1);
        let _exc_class = b.param(TY_I64, 2);
        let exc_obj = b.param(TY_PTR, 3);
        let uctx = b.param(TY_PTR, 4);

        let continue_bb = b.new_block();
        let search_bb = b.new_block();
        let cleanup_bb = b.new_block();
        let got_lsda_bb = b.new_block();

        let lsda = b.call_ext(imp_get_lsda, &[(TY_PTR, uctx)], Some(TY_PTR)).unwrap();
        let null_p = b.konst_new(TY_I64, 0);
        let is_null = b.cmp_new(OP_ICMP_EQ, TY_I64, lsda, null_p);
        b.jmp_nz(is_null, continue_bb);
        b.br(got_lsda_bb);

        b.place(got_lsda_bb);
        // Advance past 3-byte LSDA header (`0xFF, 0xFF, 0x01`) and read `cs_table_len`, `cs_start`, `cs_len`, `cs_lpad`, `cs_action`.
        let three = b.konst_new(TY_I64, 3);
        let p = b.bin_new(OP_ADD, TY_I64, lsda, three);
        let _cs_table_len = emit_read_uleb(&mut b, p);
        let _cs_start = emit_read_uleb(&mut b, p);
        let _cs_len = emit_read_uleb(&mut b, p);
        let cs_lpad = emit_read_uleb(&mut b, p);
        let cs_action = b.slot(TY_I8);
        b.load(TY_I8, cs_action, p, 0);

        // Must have a non-zero landing pad and catch action (`1`).
        let zero64 = b.konst_new(TY_I64, 0);
        let no_lpad = b.cmp_new(OP_ICMP_EQ, TY_I64, cs_lpad, zero64);
        b.jmp_nz(no_lpad, continue_bb);
        let zero8 = b.konst_new(TY_I8, 0);
        let no_act = b.cmp_new(OP_ICMP_EQ, TY_I8, cs_action, zero8);
        b.jmp_nz(no_act, continue_bb);

        let zero32 = b.konst_new(TY_I32, 0);
        let one32 = b.konst_new(TY_I32, 1);
        let is_search_bits = b.bin_new(OP_AND, TY_I32, actions, one32);
        let is_search = b.cmp_new(OP_ICMP_NE, TY_I32, is_search_bits, zero32);
        b.jmp_nz(is_search, search_bb);
        b.br(cleanup_bb);

        // _UA_SEARCH_PHASE -> _URC_HANDLER_FOUND (6)
        b.place(search_bb);
        let found = b.konst_new(TY_I32, 6);
        b.ret_val(TY_I32, found);

        // _UA_CLEANUP_PHASE -> install landing pad (reg 0 = exc_obj, IP = region_start + cs_lpad), return _URC_INSTALL_CONTEXT (7)
        b.place(cleanup_bb);
        let region = b.call_ext(imp_get_region, &[(TY_PTR, uctx)], Some(TY_PTR)).unwrap();
        let lp_addr = b.bin_new(OP_ADD, TY_I64, region, cs_lpad);
        let reg0 = b.konst_new(TY_I32, 0);
        b.call_ext(imp_set_gr, &[(TY_PTR, uctx), (TY_I32, reg0), (TY_PTR, exc_obj)], None);
        b.call_ext(imp_set_ip, &[(TY_PTR, uctx), (TY_PTR, lp_addr)], None);
        let install = b.konst_new(TY_I32, 7);
        b.ret_val(TY_I32, install);

        // _URC_CONTINUE_UNWIND (8)
        b.place(continue_bb);
        let cont = b.konst_new(TY_I32, 8);
        b.ret_val(TY_I32, cont);
        b.finish();
    }

    // 2. Internal (non-exported) thrower: allocates 64-byte `_Unwind_Exception` and calls `_Unwind_RaiseException`.
    {
        let mut b = FuncBuilder::new(&mut m, inner_throw, 0);
        let tag = b.param(TY_I64, 0);
        let sz = b.konst_new(TY_I64, 64);
        let exc = b.call_ext(imp_malloc, &[(TY_I64, sz)], Some(TY_PTR)).unwrap();
        let magic = b.konst_new(TY_I64, 0x5255_5354_0000_0000u64);
        let class = b.bin_new(OP_OR, TY_I64, magic, tag);
        let zero = b.konst_new(TY_I64, 0);
        b.store(TY_I64, exc, class, 0); // exception_class
        b.store(TY_I64, exc, zero, 8);  // exception_cleanup = NULL
        b.store(TY_I64, exc, zero, 16); // private_1 = 0
        b.store(TY_I64, exc, zero, 24); // private_2 = 0
        let _rc = b.call_ext(imp_raise, &[(TY_PTR, exc)], Some(TY_I32));
        // Only reached if unwinding failed (e.g. _URC_END_OF_STACK = 5)!
        let fail = b.konst_new(TY_I64, (-999i64) as u64);
        b.ret_val(TY_I64, fail);
        b.finish();
    }

    // 3. Intermediate non-exported frame with callee-saved registers (`TY_I64 sub 6`: x19..x22 on ARM64,
    //    rbx/r12/r13/r14 on x86_64) and no landing pad — tests live unwinding + callee-saved restoration!
    {
        let pro = m.n_ops;
        let mut b = FuncBuilder::new(&mut m, mid_frame, 0);
        let tag = b.param(TY_I64, 0);
        let _pad = b.slot_bytes(64, 16);
        let r = b.call(inner_throw, &[(TY_I64, tag)], Some(TY_I64)).unwrap();
        let one = b.konst_new(TY_I64, 1);
        let out = b.bin_new(OP_ADD, TY_I64, r, one);
        b.op(OP_RETI, TY_I64, 3, 0, out, 0);
        b.finish();
        m.ops.as_mut_slice()[pro].flags = 6;
        m.ops.as_mut_slice()[pro].a += 32;
    }

    // 4. Exported FFI boundary catching the unwind cleanly (`ffi_catch_unwind(tag) -> tag + 1000`).
    {
        let mut b = FuncBuilder::new(&mut m, ffi_catch, 0);
        let tag = b.param(TY_I64, 0);
        let catch_pad = b.new_block();
        b.unwind = (catch_pad.0 + 1) | LPAD_CATCH;
        let _res = b.call(mid_frame, &[(TY_I64, tag)], Some(TY_I64));
        b.unwind = 0;
        let not_caught = b.konst_new(TY_I64, (-1i64) as u64);
        b.ret_val(TY_I64, not_caught);

        b.place(catch_pad);
        let exc = b.slot(TY_PTR);
        b.op(OP_RETVAL, TY_PTR, 0, exc, 0, 0);
        let cls = b.slot(TY_I64);
        b.load(TY_I64, cls, exc, 0);
        let mask = b.konst_new(TY_I64, 0xFFFF);
        let got_tag = b.bin_new(OP_AND, TY_I64, cls, mask);
        b.call_ext(imp_free, &[(TY_PTR, exc)], None);
        let base = b.konst_new(TY_I64, 1000);
        let ans = b.bin_new(OP_ADD, TY_I64, got_tag, base);
        b.ret_val(TY_I64, ans);
        b.finish();
    }

    // 5. Simple non-throwing exported function (verifies mixed non-LSDA + LSDA entries coexist).
    {
        let mut b = FuncBuilder::new(&mut m, ffi_no_panic, 0);
        let x = b.param(TY_I64, 0);
        let seven = b.konst_new(TY_I64, 7);
        let out = b.bin_new(OP_ADD, TY_I64, x, seven);
        b.ret_val(TY_I64, out);
        b.finish();
    }

    m
}

fn assert_has_lsda_descriptor(dump_s: &str, what: &str) {
    let after = dump_s
        .split("LSDA descriptors:")
        .nth(1)
        .unwrap_or_else(|| panic!("missing `LSDA descriptors:` section in {what}:\n{dump_s}"));
    let lsda_section = after.split("Second level indices:").next().unwrap_or(after);
    assert!(
        lsda_section.contains("[0]:") && lsda_section.contains("LSDA offset="),
        "empty LSDA descriptors in {what}:\n{dump_s}"
    );
}

fn run_macho_cdylib_live_test(dir: &Path, arch: &str, dylib_path: &Path) {
    // 1. Inspect `__TEXT,__unwind_info` via `llvm-objdump`.
    let objdump = find_llvm_tool("llvm-objdump").expect("llvm-objdump");
    let dump = Command::new(&objdump)
        .args(["--macho", "--unwind-info", dylib_path.to_str().unwrap()])
        .output()
        .expect("llvm-objdump --unwind-info");
    let dump_s = format!("{}{}", String::from_utf8_lossy(&dump.stdout), String::from_utf8_lossy(&dump.stderr));
    assert!(dump.status.success(), "llvm-objdump failed for {arch} cdylib:\n{dump_s}");
    assert!(
        dump_s.contains("Contents of __unwind_info section:") && dump_s.contains("Personality functions: (count = 1)"),
        "expected __unwind_info with personality in {arch} cdylib:\n{dump_s}"
    );
    assert_has_lsda_descriptor(&dump_s, &format!("{arch} cdylib"));
    // rbx, r12, r13 and r14 pushed below rbp: the encoding lists them from the lowest address up (r14 first).
    let expect_saved_enc = if arch == "x86_64" { "0x0104029c" } else { "0x04000003" };
    assert!(
        dump_s.contains(expect_saved_enc),
        "expected callee-saved encoding {expect_saved_enc} for mid_frame in {arch} cdylib:\n{dump_s}"
    );

    // 2. Compile and run a live C `dlopen` + `dlsym` harness invoking `ffi_catch_unwind` twice.
    let c_src = dir.join(format!("dlopen_{arch}.c"));
    let exe = dir.join(format!("dlopen_{arch}"));
    std::fs::write(
        &c_src,
        r#"
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>

typedef int64_t (*fn_t)(int64_t);

int main(int argc, char **argv) {
    void *h = dlopen(argv[1], RTLD_NOW);
    if (!h) { fprintf(stderr, "dlopen: %s\n", dlerror()); return 10; }
    fn_t catch_fn = (fn_t)dlsym(h, "ffi_catch_unwind");
    fn_t ok_fn = (fn_t)dlsym(h, "ffi_no_panic");
    if (!catch_fn || !ok_fn) { fprintf(stderr, "dlsym failed\n"); return 11; }
    int64_t a = ok_fn(35);
    // Alive across the calls, so in callee-saved registers: the unwinder has to restore each to its own place.
    int64_t k1 = a * 3, k2 = a * 5, k3 = a * 7, k4 = a * 11, k5 = a * 13;
    int64_t b = catch_fn(42);
    int64_t c = catch_fn(99);
    if (k1 != 126 || k2 != 210 || k3 != 294 || k4 != 462 || k5 != 546) return 13;
    printf("ok=%lld c1=%lld c2=%lld\n", (long long)a, (long long)b, (long long)c);
    if (a != 42 || b != 1042 || c != 1099) return 12;
    dlclose(h);
    return 0;
}
"#,
    )
    .unwrap();
    let cc = Command::new("clang")
        .args(["-O1", "-arch", arch, c_src.to_str().unwrap(), "-o", exe.to_str().unwrap()])
        .output()
        .expect("clang dlopen harness");
    assert!(cc.status.success(), "clang failed for {arch}: {}", String::from_utf8_lossy(&cc.stderr));

    if arch == "x86_64" && !rosetta_available() {
        return;
    }
    let mut cmd = if arch == "x86_64" {
        let mut c = Command::new("/usr/bin/arch");
        c.args(["-x86_64", exe.to_str().unwrap(), dylib_path.to_str().unwrap()]);
        c
    } else {
        let mut c = Command::new(&exe);
        c.arg(dylib_path);
        c
    };
    let out = cmd.output().expect("run dlopen harness");
    assert!(
        out.status.success(),
        "{arch} cdylib catch_unwind failed ({:?}):\nstdout: {}\nstderr: {}",
        out.status,
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "ok=42 c1=1042 c2=1099");
}

fn run_macho_staticlib_live_test(dir: &Path, arch: &str, ar_path: &Path) {
    let c_src = dir.join(format!("static_{arch}.c"));
    let exe = dir.join(format!("static_{arch}"));
    std::fs::write(
        &c_src,
        r#"
#include <stdint.h>
#include <stdio.h>

extern int64_t ffi_catch_unwind(int64_t tag);
extern int64_t ffi_no_panic(int64_t x);

int main(void) {
    int64_t a = ffi_no_panic(35);
    int64_t k1 = a * 3, k2 = a * 5, k3 = a * 7, k4 = a * 11, k5 = a * 13;
    int64_t b = ffi_catch_unwind(42);
    int64_t c = ffi_catch_unwind(77);
    if (k1 != 126 || k2 != 210 || k3 != 294 || k4 != 462 || k5 != 546) return 13;
    printf("ok=%lld c1=%lld c2=%lld\n", (long long)a, (long long)b, (long long)c);
    if (a != 42 || b != 1042 || c != 1077) return 12;
    return 0;
}
"#,
    )
    .unwrap();
    let cc = Command::new("clang")
        .args(["-O1", "-arch", arch, c_src.to_str().unwrap(), ar_path.to_str().unwrap(), "-o", exe.to_str().unwrap()])
        .output()
        .expect("clang link staticlib");
    assert!(
        cc.status.success(),
        "clang link {arch} staticlib failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&cc.stdout),
        String::from_utf8_lossy(&cc.stderr)
    );

    // Verify Apple `ld` synthesized `__TEXT,__unwind_info` with LSDA from our `__LD,__compact_unwind`!
    let objdump = find_llvm_tool("llvm-objdump").expect("llvm-objdump");
    let dump = Command::new(&objdump)
        .args(["--macho", "--unwind-info", exe.to_str().unwrap()])
        .output()
        .expect("llvm-objdump linked staticlib");
    let dump_s = format!("{}{}", String::from_utf8_lossy(&dump.stdout), String::from_utf8_lossy(&dump.stderr));
    assert!(dump.status.success(), "llvm-objdump failed for {arch} linked exe:\n{dump_s}");
    assert_has_lsda_descriptor(&dump_s, &format!("{arch} linked staticlib exe"));

    if arch == "x86_64" && !rosetta_available() {
        return;
    }
    let mut cmd = if arch == "x86_64" {
        let mut c = Command::new("/usr/bin/arch");
        c.args(["-x86_64", exe.to_str().unwrap()]);
        c
    } else {
        Command::new(&exe)
    };
    let out = cmd.output().expect("run linked staticlib exe");
    assert!(
        out.status.success(),
        "{arch} staticlib catch_unwind failed ({:?}):\nstdout: {}\nstderr: {}",
        out.status,
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "ok=42 c1=1042 c2=1077");
}

#[test]
fn macho_arm64_cdylib_and_staticlib_live_catch_unwind() {
    let dir = tmp_dir("arm64");
    let ctx = MetalContext::empty().unwrap();
    let m = build_catch_unwind_lib_module(&ctx);

    for (dead_strip, tag) in [(true, "strip"), (false, "nostrip")] {
        let dylib_path = dir.join(format!("libcatch_arm64_{tag}.dylib"));
        compile_macho_arm64_cdylib_collect(&m, dylib_path.to_str().unwrap(), dead_strip).expect("ARM64 cdylib");
        run_macho_cdylib_live_test(&dir, "arm64", &dylib_path);

        let ar_path = dir.join(format!("libcatch_arm64_{tag}.a"));
        compile_macho_arm64_staticlib_collect(&m, ar_path.to_str().unwrap(), dead_strip).expect("ARM64 staticlib");
        run_macho_staticlib_live_test(&dir, "arm64", &ar_path);
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn macho_x86_64_cdylib_and_staticlib_live_catch_unwind() {
    let dir = tmp_dir("x86_64");
    let mut ctx = MetalContext::empty().unwrap();
    let m = build_catch_unwind_lib_module(&ctx);

    let dylib_path = dir.join("libcatch_x86.dylib");
    compile_macho_x86_cdylib_collect(&m, dylib_path.to_str().unwrap(), true, Some(&mut ctx)).expect("x86_64 cdylib");
    run_macho_cdylib_live_test(&dir, "x86_64", &dylib_path);

    let ar_path = dir.join("libcatch_x86.a");
    compile_macho_x86_staticlib_collect(&m, ar_path.to_str().unwrap(), true, Some(&mut ctx)).expect("x86_64 staticlib");
    run_macho_staticlib_live_test(&dir, "x86_64", &ar_path);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn elf_staticlib_eh_frame_and_lsda_both_arches_link_cleanly() {
    let dir = tmp_dir("elf");
    let ctx = MetalContext::empty().unwrap();
    let lld = find_rust_lld();
    let dwarfdump = find_llvm_tool("llvm-dwarfdump");
    let readobj = find_llvm_tool("llvm-readobj");

    for (cfg, tag, expect_rel) in [
        (ElfConfig { dead_strip: true, ..ElfConfig::AARCH64_LINUX_GNU }, "aarch64_strip", "R_AARCH64_PREL32"),
        (ElfConfig { dead_strip: false, ..ElfConfig::AARCH64_LINUX_GNU }, "aarch64_nostrip", "R_AARCH64_PREL32"),
        (ElfConfig { dead_strip: true, ..ElfConfig::X86_64_LINUX_GNU }, "x86_64_strip", "R_X86_64_PC32"),
        (ElfConfig { dead_strip: false, ..ElfConfig::X86_64_LINUX_GNU }, "x86_64_nostrip", "R_X86_64_PC32"),
    ] {
        let mut m = build_catch_unwind_lib_module(&ctx);
        let (ar_bytes, _) = compile_elf_staticlib_bytes(&mut m, cfg).expect("compile ELF staticlib");

        let ar_path = dir.join(format!("libcatch_{tag}.a"));
        std::fs::write(&ar_path, &ar_bytes).unwrap();

        // Extract `concorde.o` from GNU `.a` and inspect `.eh_frame`, `.rela.eh_frame`, `.gcc_except_table`.
        let mut pos = 8usize;
        let mut obj_bytes = None;
        while pos + 60 <= ar_bytes.len() {
            let name = std::str::from_utf8(&ar_bytes[pos..pos + 16]).unwrap_or("").trim();
            let sz: usize = std::str::from_utf8(&ar_bytes[pos + 48..pos + 58]).unwrap_or("").trim().parse().unwrap();
            let body = &ar_bytes[pos + 60..pos + 60 + sz];
            if name.starts_with("concorde.o") {
                obj_bytes = Some(body.to_vec());
                break;
            }
            pos += 60 + sz + (sz & 1);
        }
        let obj_bytes = obj_bytes.expect("concorde.o member in archive");
        let obj_path = dir.join(format!("concorde_{tag}.o"));
        std::fs::write(&obj_path, &obj_bytes).unwrap();

        if let Some(ro) = &readobj {
            let out = Command::new(ro)
                .args(["--sections", "--relocations", obj_path.to_str().unwrap()])
                .output()
                .expect("llvm-readobj");
            let s = String::from_utf8_lossy(&out.stdout);
            assert!(out.status.success(), "llvm-readobj failed for {tag}: {}", String::from_utf8_lossy(&out.stderr));
            assert!(s.contains(".eh_frame"), "missing .eh_frame in {tag} ET_REL:\n{s}");
            assert!(s.contains(".gcc_except_table"), "missing .gcc_except_table in {tag} ET_REL:\n{s}");
            assert!(s.contains(".rela.eh_frame"), "missing .rela.eh_frame in {tag} ET_REL:\n{s}");
            assert!(s.contains(expect_rel), "missing {expect_rel} in {tag} .rela.eh_frame:\n{s}");
        }

        // Cross-link with `rust-lld -flavor gnu -shared` and verify merged `.eh_frame` with `llvm-dwarfdump`.
        if let Some(lld_bin) = &lld {
            let so_path = dir.join(format!("libcatch_{tag}.so"));
            let link = Command::new(lld_bin)
                .args([
                    "-flavor",
                    "gnu",
                    "-shared",
                    "--eh-frame-hdr",
                    "--allow-shlib-undefined",
                    "--whole-archive",
                    ar_path.to_str().unwrap(),
                    "--no-whole-archive",
                    "-o",
                    so_path.to_str().unwrap(),
                ])
                .output()
                .expect("rust-lld link ELF staticlib");
            assert!(
                link.status.success(),
                "rust-lld failed linking {tag} staticlib with .eh_frame:\n{}",
                String::from_utf8_lossy(&link.stderr)
            );
            if let Some(dd) = &dwarfdump {
                let dump = Command::new(dd)
                    .args(["--eh-frame", so_path.to_str().unwrap()])
                    .output()
                    .expect("llvm-dwarfdump --eh-frame");
                let ds = format!("{}{}", String::from_utf8_lossy(&dump.stdout), String::from_utf8_lossy(&dump.stderr));
                assert!(dump.status.success(), "llvm-dwarfdump failed for {tag}:\n{ds}");
                assert!(ds.contains("Augmentation:          \"zPLR\""), "missing zPLR CIE in {tag} linked .so:\n{ds}");
                assert!(ds.contains("Personality Address:"), "missing personality in {tag} linked .so:\n{ds}");
                assert!(ds.contains("LSDA Address:"), "missing LSDA address in {tag} linked .so:\n{ds}");
                assert!(!ds.contains("error:"), "DWARF error in {tag} linked .so:\n{ds}");
            }
        }
    }

    let _ = std::fs::remove_dir_all(&dir);
}
