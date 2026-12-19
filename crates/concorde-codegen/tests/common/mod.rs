#![allow(dead_code)]

use std::path::{Path, PathBuf};
use std::process::Command;

use concorde_codegen::builder::FuncBuilder;
use concorde_codegen::ir::{Caps, ModuleBuf};
use concorde_codegen::opcodes::*;
use concorde_gpu::MetalContext;

pub fn llvm_tool(name: &str) -> PathBuf {
    let rel = format!("lib/rustlib/aarch64-apple-darwin/bin/{name}");
    if let Ok(out) = Command::new("rustc").args(["--print", "sysroot"]).output()
        && out.status.success()
    {
        let p = PathBuf::from(String::from_utf8_lossy(&out.stdout).trim()).join(&rel);
        if p.exists() {
            return p;
        }
    }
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

pub fn run_tool(name: &str, args: &[&str], file: &Path) -> String {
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

pub fn inspect_elf(bytes: &[u8], tag: &str, dis_args: &[&str]) -> (String, String) {
    let tmp = std::env::temp_dir().join(format!("concorde_{tag}_{}.elf", std::process::id()));
    std::fs::write(&tmp, bytes).unwrap();
    let ro = run_tool("llvm-readobj", &["--all"], &tmp);
    let dis = if dis_args.is_empty() { String::new() } else { run_tool("llvm-objdump", dis_args, &tmp) };
    let _ = std::fs::remove_file(&tmp);
    (ro, dis)
}

pub fn assert_has_all(haystack: &str, needles: &[&str], label: &str) {
    for &n in needles {
        assert!(haystack.contains(n), "{label}: missing `{n}`:\n{haystack}");
    }
}

pub fn assert_has_none(haystack: &str, needles: &[&str], label: &str) {
    for &n in needles {
        assert!(!haystack.contains(n), "{label}: unexpected `{n}`:\n{haystack}");
    }
}

pub fn build_dso_unwind_module(ctx: &MetalContext, is_shared: bool, export_name: &str) -> ModuleBuf {
    let mut m = ModuleBuf::new(ctx, Caps { ops: 256, funcs: 4, blocks: 8 }).unwrap();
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
        m.add_export(export_name, f);
    } else {
        m.entry_func = f.0;
    }
    m
}
