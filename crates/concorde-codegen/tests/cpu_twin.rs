//! The CPU twin must produce byte-identical executables to the GPU path. Run with `--test-threads=1` (GPU safety).

use std::process::Command;

use concorde_codegen::builder::FuncBuilder;
use concorde_codegen::compile::Backend;
use concorde_codegen::cpu::{CpuBackend, StencilCheck};
use concorde_codegen::ir::{Block, Caps, FuncId, Import, LPAD_CATCH, ModuleBuf, Op, RelocTarget, op_bound};
use concorde_codegen::opcodes::*;
use concorde_codegen::randir::{Params, random_module};
use concorde_codegen::{demos, opcheck};
use concorde_gpu::MetalContext;

fn dirs() -> (String, String) {
    let base = format!("{}/concorde-codegen-twin", env!("CARGO_TARGET_TMPDIR"));
    let (g, c) = (format!("{base}/gpu"), format!("{base}/cpu"));
    std::fs::create_dir_all(&g).unwrap();
    std::fs::create_dir_all(&c).unwrap();
    (g, c)
}

fn codesign_ok(path: &str) -> bool {
    Command::new("codesign").args(["-v", "--strict", path]).output().unwrap().status.success()
}

fn assert_files_eq(gp: &str, cp: &str, name: &str) -> Vec<u8> {
    let (a, b) = (std::fs::read(gp).unwrap(), std::fs::read(cp).unwrap());
    assert_eq!(a.len(), b.len(), "{name}: file sizes differ");
    if let Some(i) = a.iter().zip(&b).position(|(x, y)| x != y) {
        panic!("{name}: first differing byte at {i:#x} of {:#x}", a.len());
    }
    b
}

/// Compile with both back ends under the same file name; assert identical bytes (or identical errors).
fn both(ctx: &MetalContext, be: &Backend, cpu: &CpuBackend, m: &ModuleBuf, name: &str) -> Option<(String, Vec<u8>)> {
    let (g, c) = dirs();
    let (gp, cp) = (format!("{g}/{name}"), format!("{c}/{name}"));
    match (be.compile(ctx, m, &gp, true), cpu.compile(m, &cp)) {
        (Ok(_), Ok(_)) => Some((cp.clone(), assert_files_eq(&gp, &cp, name))),
        (Err(a), Err(b)) => {
            assert_eq!(a, b, "{name}: error messages differ");
            None
        }
        (a, b) => panic!("{name}: GPU ok={} CPU ok={}", a.is_ok(), b.is_ok()),
    }
}

fn run(path: &str) -> (bool, String) {
    let out = Command::new(path).output().unwrap();
    (out.status.success(), String::from_utf8_lossy(&out.stdout).to_string())
}

struct Twin {
    ctx: MetalContext,
    be: Backend,
    cpu: CpuBackend,
    cpu_strip: CpuBackend,
}

impl Twin {
    fn new() -> Self {
        let mut ctx = MetalContext::empty().expect("Metal");
        let (be, _) = Backend::new(&mut ctx, None).expect("build shaders");
        Self { ctx, be, cpu: CpuBackend::new(), cpu_strip: CpuBackend::new().dead_strip(true) }
    }

    fn both(&self, m: &ModuleBuf, name: &str) -> Option<(String, Vec<u8>)> {
        both(&self.ctx, &self.be, &self.cpu, m, name)
    }

    fn strip_eq(&self, m: &ModuleBuf, name: &str) -> String {
        let (g, c) = dirs();
        let (gp, cp) = (format!("{g}/{name}"), format!("{c}/{name}"));
        self.be.compile_stripped(&self.ctx, m, &gp, true).unwrap();
        self.cpu_strip.compile(m, &cp).unwrap();
        assert_files_eq(&gp, &cp, name);
        assert!(codesign_ok(&cp), "{name}: codesign");
        cp
    }

    fn exec(&self, m: &ModuleBuf, name: &str, expect: &str) -> Vec<u8> {
        let (path, bytes) = self.both(m, name).unwrap_or_else(|| panic!("{name} compiles"));
        assert!(codesign_ok(&path), "{name}: codesign");
        let (ok, out) = run(&path);
        assert!(ok && out == expect, "{name}: ok={ok} out={out:?}");
        bytes
    }

    fn exec_both(&self, m: &ModuleBuf, name: &str, expect: &str) -> Vec<u8> {
        let bytes = self.exec(m, &format!("{name}_whole"), expect);
        let cp = self.strip_eq(m, &format!("{name}_strip"));
        let (ok, out) = run(&cp);
        assert!(ok && out == expect, "{name}_strip: ok={ok} out={out:?}");
        bytes
    }

    fn exact_words(&self, m: &ModuleBuf, name: &str, words: usize) {
        let (_, c) = dirs();
        let tm = self.cpu.compile(m, &format!("{c}/{name}_size")).unwrap();
        assert_eq!(tm.text_bytes, words * 4, "{name}: expected {words} words, got {}", tm.text_bytes / 4);
        assert!(self.both(m, &format!("{name}_exact")).is_some(), "{name}_exact compiles");
    }

    fn assert_elided(&self, m: &ModuleBuf, name: &str, min_saved: u32) {
        let sc = StencilCheck::new();
        let raw: u32 = m.ops().iter().map(|op| sc.op_words(op)).sum();
        let (_, c) = dirs();
        let actual = (self.cpu.compile(m, &format!("{c}/{name}_ref")).unwrap().text_bytes / 4) as u32;
        assert!(actual + min_saved <= raw, "{name}: expected >= {min_saved} words elided, raw={raw} actual={actual}");
    }
}

fn jmp_ok(b: &mut FuncBuilder, code: u8, ty: u8, flags: u16, lhs: u32, rhs: u32, trap: Block) {
    let ok = b.new_block();
    b.op(code, ty, flags, ok.0, lhs, rhs);
    b.br(trap);
    b.place(ok);
}

fn eq_imm(b: &mut FuncBuilder, ty: u8, flags: u16, lhs: u32, imm: u32, trap: Block) {
    jmp_ok(b, OP_JMP_EQ, ty, 1 | flags, lhs, imm, trap);
}

fn eq_slot(b: &mut FuncBuilder, ty: u8, lhs: u32, rhs: u32, trap: Block) {
    jmp_ok(b, OP_JMP_EQ, ty, 0, lhs, rhs, trap);
}

fn eq_const(b: &mut FuncBuilder, ty: u8, got: u32, expect: u64, trap: Block) {
    let exp = b.konst_new(ty, expect);
    eq_slot(b, ty, got, exp, trap);
}

fn check_reg(b: &mut FuncBuilder, k: u16, expect: u64, trap: Block) {
    let (tmp, dummy) = (b.slot(TY_I64), b.slot(TY_I64));
    b.op(OP_ADDI, TY_I64, pack_ca(k), tmp, dummy, 0);
    eq_const(b, TY_I64, tmp, expect, trap);
}

fn write_ret(mut b: FuncBuilder, write: Import, msg: u32, len: u64, reti_sub: u16, trap: Option<Block>) {
    let fd = b.konst_new(TY_I32, 1);
    let ptr = b.slot(TY_PTR);
    b.global_addr(ptr, true, msg);
    let n = b.konst_new(TY_I64, len);
    b.call_ext(write, &[(TY_I32, fd), (TY_PTR, ptr), (TY_I64, n)], None);
    let rc = b.konst_new(TY_I32, 0);
    if reti_sub == 0 {
        b.ret_val(TY_I32, rc);
    } else {
        b.op(OP_RETI, TY_I32, reti_sub, 0, rc, 0);
    }
    if let Some(t) = trap {
        b.place(t);
        b.trap();
    }
    b.finish();
}

fn ro(k: u16) -> u16 {
    pack_fd(k) | FLAG_REG_ONLY_D
}

fn ro_k(b: &mut FuncBuilder, ty: u8, k: u16, dst: u32, val: u64) {
    b.op(OP_CONST, ty, ro(k), dst, val as u32, (val >> 32) as u32);
}

fn exact_leaf(t: &Twin, name: &str, words: usize, pro: (Option<u8>, u16, u32), build: impl FnOnce(&mut FuncBuilder)) {
    let mut ms = ModuleBuf::new(&t.ctx, Caps { ops: 64, funcs: 2, blocks: 8 }).unwrap();
    let f = ms.declare_func();
    ms.entry_func = f.0;
    let start = ms.n_ops;
    let mut b = FuncBuilder::new(&mut ms, f, 0);
    build(&mut b);
    b.finish();
    set_pro(&mut ms, start, pro.0, pro.1, pro.2);
    t.exact_words(&ms, name, words);
}

fn set_pro(m: &mut ModuleBuf, start: usize, ty: Option<u8>, flags: u16, pad: u32) {
    let op = &mut m.ops.as_mut_slice()[start];
    if let Some(t) = ty {
        op.ty = t;
    }
    op.flags = flags;
    if flags == 4 && ty.is_none() {
        op.a = 0;
    } else {
        op.a += pad;
    }
}

fn clang_dylib(stem: &str, src: &str) -> String {
    let _ = dirs();
    let base = format!("{}/concorde-codegen-twin", env!("CARGO_TARGET_TMPDIR"));
    let (c_src, dylib) = (format!("{base}/{stem}.c"), format!("{base}/lib{stem}.dylib"));
    std::fs::write(&c_src, src).unwrap();
    let cc = Command::new("/usr/bin/clang")
        .args(["-dynamiclib", "-arch", "arm64", "-Wl,-undefined,dynamic_lookup", "-install_name", &dylib, "-o", &dylib, &c_src])
        .output()
        .unwrap();
    assert!(cc.status.success(), "clang dylib failed: {}", String::from_utf8_lossy(&cc.stderr));
    dylib
}

fn emit_dead_pad(m: &mut ModuleBuf, fns: &[FuncId], fill: u64) {
    for &df in fns {
        let mut b = FuncBuilder::new(m, df, 0);
        for _ in 0..24 {
            let _ = b.konst_new(TY_I64, fill);
        }
        b.ret();
        b.finish();
    }
}

fn clear_call_pads(m: &mut ModuleBuf) {
    for op in &mut m.ops.as_mut_slice()[..m.n_ops] {
        if matches!(op.code, OP_CALL | OP_CALLIND | OP_CALLEXT) {
            op.b = 0;
        }
    }
}

#[test]
fn demos_and_opcheck_identical_and_run() {
    let t = Twin::new();
    type Mk = Box<dyn Fn(&MetalContext) -> Result<ModuleBuf, String>>;
    let progs: Vec<(&str, Mk, String)> = vec![
        ("hello", Box::new(demos::hello), "Hello, world!\n".into()),
        ("fib_sum", Box::new(demos::fib_sum), demos::fib_expected()),
        ("tree300", Box::new(|g| demos::tree(g, 300)), demos::tree_expected(300)),
        ("tree50k", Box::new(|g| demos::tree(g, 50_000)), demos::tree_expected(50_000)),
        ("opcheck", Box::new(|g| opcheck::build(g).map(|r| r.0)), "0\n".into()),
    ];
    for (name, mk, expect) in progs {
        let m = mk(&t.ctx).unwrap();
        t.exec(&m, name, &expect);
    }
}

#[test]
fn random_ir_identical() {
    let t = Twin::new();
    let mut compiled = 0;
    for seed in 0..24u64 {
        let p = Params {
            funcs: 3 + (seed as usize % 7) * 20,
            ops_per_func: 40 + (seed as usize % 5) * 120,
            blocks_per_func: 6,
            wild_one_in: 0,
        };
        let m = random_module(&t.ctx, seed, &p).unwrap();
        assert!(t.both(&m, &format!("rand{seed}")).is_some(), "seed {seed} should compile");
        compiled += 1;
    }
    let mut errors = 0;
    for seed in 100..160u64 {
        let p = Params { funcs: 6, ops_per_func: 200, blocks_per_func: 4, wild_one_in: 1500 };
        let m = random_module(&t.ctx, seed, &p).unwrap();
        if t.both(&m, &format!("wild{seed}")).is_none() {
            errors += 1;
        }
    }
    eprintln!("random IR: {compiled} identical executables, {errors} identical errors");
    assert!(errors > 0, "wild mode should provoke some errors");
}

#[test]
fn unwind_tables_identical() {
    let t = Twin::new();
    let m = demos::landing_pads(&t.ctx).unwrap();
    assert!(t.both(&m, "landing_pads").is_some());
    for seed in 0..12u64 {
        let p = Params {
            funcs: 3 + (seed as usize % 5) * 12,
            ops_per_func: 60 + (seed as usize % 4) * 90,
            blocks_per_func: 6,
            wild_one_in: 0,
        };
        let mut m = random_module(&t.ctx, seed, &p).unwrap();
        let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        let n_blocks = m.n_blocks as u64;
        for op in &mut m.ops.as_mut_slice()[..m.n_ops] {
            if matches!(op.code, OP_CALL | OP_CALLIND | OP_CALLEXT) {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                op.b = match x % 4 {
                    0 | 1 => 0,
                    2 => (x >> 8) as u32 % n_blocks as u32 + 1,
                    _ => ((x >> 8) as u32 % n_blocks as u32 + 1) | LPAD_CATCH,
                };
            }
        }
        m.set_personality(FuncId(0));
        assert!(t.both(&m, &format!("unwind{seed}")).is_some(), "seed {seed} should compile");
    }
}

#[test]
fn symbol_table_identical() {
    let t = Twin::new();
    for seed in 0..6u64 {
        let p = Params { funcs: 5 + seed as usize * 9, ops_per_func: 80, blocks_per_func: 4, wild_one_in: 0 };
        let mut m = random_module(&t.ctx, seed, &p).unwrap();
        m.names = (0..m.n_funcs).map(|f| if f % 3 == 1 { "".into() } else { format!("_f{f}_{seed}").into() }).collect();
        if seed % 2 == 1 {
            clear_call_pads(&mut m);
            m.set_personality(FuncId(0));
        }
        let (path, _) = t.both(&m, &format!("syms{seed}")).expect("compiles");
        assert!(codesign_ok(&path), "syms{seed}: signature");
        let out = Command::new("nm").args(["-n", &path]).output().unwrap();
        let listed: Vec<String> = String::from_utf8_lossy(&out.stdout)
            .lines()
            .filter_map(|l| l.split_whitespace().nth(2).map(str::to_string))
            .collect();
        let want: Vec<String> = m.names.iter().filter(|n| !n.is_empty()).map(|n| n.to_string()).collect();
        assert_eq!(listed, want, "syms{seed}: nm's symbols in address order");
    }
}

#[test]
fn bad_ids_fail_cleanly() {
    let t = Twin::new();
    let p = Params { funcs: 6, ops_per_func: 200, blocks_per_func: 4, wild_one_in: 0 };
    type Break = Box<dyn Fn(&mut ModuleBuf)>;
    let first_op = |m: &mut ModuleBuf, code: u8| m.ops().iter().position(|o| o.code == code).unwrap();
    let cases: Vec<(&str, Break)> = vec![
        ("call", Box::new(move |m| { let i = first_op(m, OP_CALL); m.ops.as_mut_slice()[i].a = m.n_funcs as u32 + 7; })),
        ("br", Box::new(move |m| { let i = first_op(m, OP_BR); m.ops.as_mut_slice()[i].a = m.n_blocks as u32 + 3; })),
        ("entry", Box::new(|m| m.entry_func = m.n_funcs as u32 + 1)),
        ("reloc", Box::new(|m| m.relocs.push(concorde_codegen::ir::Reloc { at: 64, target: RelocTarget::Func(FuncId(m.n_funcs as u32 + 2)), addend: 0 }))),
        ("pad", Box::new(move |m| {
            clear_call_pads(m);
            let i = first_op(m, OP_CALL);
            m.ops.as_mut_slice()[i].b = m.n_blocks as u32 + 5;
            m.set_personality(FuncId(0));
        })),
    ];
    for (name, brk) in cases {
        let mut m = (7..64u64)
            .map(|seed| random_module(&t.ctx, seed, &p).unwrap())
            .find(|m| [OP_CALL, OP_BR].iter().all(|&c| m.ops().iter().any(|o| o.code == c)))
            .unwrap();
        brk(&mut m);
        assert!(t.both(&m, &format!("bad_{name}")).is_none(), "bad_{name} should fail on both paths");
        let (_, c) = dirs();
        let r = t.cpu_strip.compile(&m, &format!("{c}/bad_{name}_stripped"));
        assert!(r.is_err() || name == "pad", "bad_{name}: the stripping twin fails");
    }
}

#[test]
fn cpu_output_is_independent_of_thread_count() {
    let ctx = MetalContext::empty().unwrap();
    let m = demos::tree(&ctx, 20_000).unwrap();
    let one = Box::leak(Box::new(concorde_cpu::Pool::new(1)));
    let many = Box::leak(Box::new(concorde_cpu::Pool::new(7)));
    let a = CpuBackend::with_pool(one).compile_bytes(&m, "t").unwrap().0;
    let b = CpuBackend::with_pool(many).compile_bytes(&m, "t").unwrap().0;
    assert!(a.bytes() == b.bytes());
}

#[test]
fn opcheck_runs_on_cpu_path() {
    let ctx = MetalContext::empty().unwrap();
    let (m, names) = opcheck::build(&ctx).unwrap();
    let (_, c) = dirs();
    let path = format!("{c}/opcheck_cpu_only");
    CpuBackend::new().compile(&m, &path).unwrap();
    assert!(names.iter().any(|n| n.starts_with("cas ty4")) && names.iter().any(|n| n.starts_with("nand ty4")));
    assert!(codesign_ok(&path));
    let (ok, out) = run(&path);
    let fails: Vec<String> =
        out.lines().filter_map(|l| l.parse::<usize>().ok().and_then(|i| names.get(i)).cloned()).take(10).collect();
    assert!(ok, "exit status");
    assert_eq!(out, "0\n", "{} tests; failing: {fails:?}", names.len());
}

#[test]
fn atomics_across_threads_cpu() {
    let ctx = MetalContext::empty().unwrap();
    let (_, c) = dirs();
    let path = format!("{c}/atomics_mt");
    CpuBackend::new().compile(&concorde_codegen::demos_mt::atomics(&ctx).unwrap(), &path).unwrap();
    assert!(codesign_ok(&path));
    for _ in 0..5 {
        let (ok, out) = run(&path);
        assert!(ok && out == concorde_codegen::demos_mt::atomics_expected());
    }
}

#[test]
fn statics_and_tls_cpu() {
    use concorde_codegen::demos_dyn::*;
    let ctx = MetalContext::empty().unwrap();
    let (_, c) = dirs();
    let cpu = CpuBackend::new();
    let path = format!("{c}/statics");
    cpu.compile(&statics(&ctx).unwrap(), &path).unwrap();
    assert!(codesign_ok(&path));
    let mut addrs = std::collections::HashSet::new();
    for _ in 0..8 {
        let (ok, out) = run(&path);
        assert!(ok, "statics exit");
        let (head, last) = out.trim_end().rsplit_once('\n').unwrap();
        assert_eq!(format!("{head}\n"), statics_expected());
        addrs.insert(last.to_string());
    }
    assert!(addrs.len() > 1, "ASLR should move the image between runs: {addrs:?}");
    let path = format!("{c}/tls");
    cpu.compile(&tls(&ctx).unwrap(), &path).unwrap();
    assert!(codesign_ok(&path));
    for _ in 0..5 {
        let (ok, out) = run(&path);
        assert!(ok && out == tls_expected());
    }
}

#[test]
fn tiny_gpu_smoke_dyn_features() {
    use concorde_codegen::demos_dyn::*;
    let t = Twin::new();
    let (path, _) = t.both(&statics(&t.ctx).unwrap(), "statics").unwrap();
    assert!(codesign_ok(&path));
    let (ok, out) = run(&path);
    assert!(ok && out.starts_with(&statics_expected()), "{out}");
    t.exec(&tls(&t.ctx).unwrap(), "tls", &tls_expected());
    t.exec(&concorde_codegen::demos_mt::atomics(&t.ctx).unwrap(), "atomics_mt", &concorde_codegen::demos_mt::atomics_expected());
    t.exec(&concorde_codegen::demos_call::program(&t.ctx).unwrap(), "calls", &concorde_codegen::demos_call::expected());
}

#[test]
fn variadic_and_stack_args_cpu() {
    let ctx = MetalContext::empty().unwrap();
    let (_, c) = dirs();
    let path = format!("{c}/calls");
    CpuBackend::new().compile(&concorde_codegen::demos_call::program(&ctx).unwrap(), &path).unwrap();
    assert!(codesign_ok(&path));
    let (ok, out) = run(&path);
    assert!(ok && out == concorde_codegen::demos_call::expected());
}

fn chained_imports_count(file: &[u8]) -> u32 {
    let rd = |o: usize| u32::from_le_bytes(file[o..o + 4].try_into().unwrap());
    let mut off = 32;
    for _ in 0..rd(16) {
        if rd(off) == 0x8000_0034 {
            return rd(rd(off + 8) as usize + 16);
        }
        off += rd(off + 4) as usize;
    }
    panic!("no LC_DYLD_CHAINED_FIXUPS");
}

#[test]
fn duplicate_import_names_bound_once() {
    let t = Twin::new();
    let mut m = demos::hello(&t.ctx).unwrap();
    assert_eq!(m.imports, ["_write"]);
    m.imports[0] = "_abort".into();
    for i in 0..3000 {
        m.imports.push(if i == 2500 { "_write".into() } else { "_abort".into() });
    }
    let call = m.ops().iter().position(|op| op.code == OP_CALLEXT).unwrap();
    m.ops.as_mut_slice()[call].a = 2501;
    let bytes = t.exec(&m, "dup_imports", "Hello, world!\n");
    assert_eq!(chained_imports_count(&bytes), 2);
}

#[test]
fn dead_strip_gpu_matches_cpu_twin() {
    let t = Twin::new();
    let (g, c) = dirs();
    let check_eq = |m: &ModuleBuf, name: &str, expect_out: Option<&str>| {
        let (gp, cp) = (format!("{g}/strip_{name}"), format!("{c}/strip_{name}"));
        t.be.compile_stripped(&t.ctx, m, &gp, true).unwrap_or_else(|e| panic!("{name}: GPU stripped failed: {e}"));
        t.cpu_strip.compile_collect(m, &cp).unwrap_or_else(|e| panic!("{name}: CPU stripped failed: {e:?}"));
        assert_files_eq(&gp, &cp, &format!("strip_{name}"));
        assert!(codesign_ok(&gp), "strip_{name}: codesign");
        if let Some(want) = expect_out {
            let (ok, out) = run(&gp);
            assert!(ok && out == want, "strip_{name}: ok={ok} out={out:?}");
        }
    };
    type Mk = Box<dyn Fn(&MetalContext) -> Result<ModuleBuf, String>>;
    let progs: Vec<(&str, Mk, Option<&str>)> = vec![
        ("hello", Box::new(demos::hello), Some("Hello, world!\n")),
        ("tree300", Box::new(|g| demos::tree(g, 300)), None),
        ("landing_pads", Box::new(demos::landing_pads), None),
        ("statics", Box::new(concorde_codegen::demos_dyn::statics), None),
        ("tls", Box::new(concorde_codegen::demos_dyn::tls), None),
        ("calls", Box::new(concorde_codegen::demos_call::program), None),
    ];
    for (name, mk, want) in progs {
        check_eq(&mk(&t.ctx).unwrap(), name, want);
    }
    for seed in 0..8u64 {
        let p = Params { funcs: 12 + seed as usize * 6, ops_per_func: 80, blocks_per_func: 4, wild_one_in: 0 };
        let mut m = random_module(&t.ctx, seed, &p).unwrap();
        clear_call_pads(&mut m);
        m.names = (0..m.n_funcs).map(|f| if f % 2 == 0 { format!("_sf{f}_{seed}").into() } else { "".into() }).collect();
        check_eq(&m, &format!("rand{seed}"), None);
    }
    // Dead data item + unemittable op in unreachable function.
    let mut m = ModuleBuf::new(&t.ctx, Caps { ops: 256, funcs: 4, blocks: 8 }).unwrap();
    let (write, msg) = (m.import("_write"), m.add_rodata(b"ok\n", 1));
    let (main, dead_via_y, dead_bad) = (m.declare_func(), m.declare_func(), m.declare_func());
    m.entry_func = main.0;
    let y = m.add_data(&[0; 16], 8);
    m.add_reloc(y + 8, RelocTarget::Func(dead_via_y), 0);
    m.data_items = vec![(y, 16)];
    let mut b = FuncBuilder::new(&mut m, dead_via_y, 0);
    b.ret();
    b.finish();
    let mut b = FuncBuilder::new(&mut m, dead_bad, 0);
    let (p, v) = (b.slot(TY_PTR), b.slot(TY_I64));
    b.load(TY_I64, v, p, 5);
    b.ret();
    b.finish();
    let b = FuncBuilder::new(&mut m, main, 0);
    write_ret(b, write, msg, 3, 0, None);
    check_eq(&m, "dead_bad", Some("ok\n"));

    // Sparse (< 50% live -> live-op compaction fast-path) with leading/trailing dead fns, unwind, symbols.
    let mut m = ModuleBuf::new(&t.ctx, Caps { ops: 2048, funcs: 32, blocks: 64 }).unwrap();
    let (write, resume, msg) = (m.import("_write"), m.import("__Unwind_Resume"), m.add_rodata(b"compact\n", 1));
    let pers = m.declare_func();
    let dead_lead: Vec<_> = (0..8).map(|_| m.declare_func()).collect();
    let (live_leaf, main) = (m.declare_func(), m.declare_func());
    let dead_tail: Vec<_> = (0..8).map(|_| m.declare_func()).collect();
    m.entry_func = main.0;
    let y = m.add_data(&[0; 24], 8);
    m.add_reloc(y, RelocTarget::Func(dead_lead[0]), 0);
    m.add_reloc(y + 8, RelocTarget::Func(dead_tail[7]), 0);
    m.data_items = vec![(y, 24)];
    let mut b = FuncBuilder::new(&mut m, pers, 0);
    b.ret();
    b.finish();
    emit_dead_pad(&mut m, &dead_lead, 0x1234_5678);
    let mut b = FuncBuilder::new(&mut m, live_leaf, 0);
    let (mid, done) = (b.new_block(), b.new_block());
    let cond = b.konst_new(TY_I8, 1);
    b.jmp_nz(cond, mid);
    b.trap();
    b.place(mid);
    let (x, yv) = (b.konst_new(TY_I32, 7), b.konst_new(TY_I32, 7));
    b.jmp_cmp(OP_JMP_EQ, TY_I32, x, yv, done);
    b.trap();
    b.place(done);
    b.ret();
    b.finish();
    let mut b = FuncBuilder::new(&mut m, main, 0);
    let (cleanup, skip) = (b.new_block(), b.new_block());
    b.unwind = cleanup.0 + 1;
    b.call(live_leaf, &[], None);
    b.unwind = 0;
    b.br(skip);
    b.place(cleanup);
    let exc = b.slot(TY_PTR);
    b.op(OP_RETVAL, TY_PTR, 0, exc, 0, 0);
    b.call_ext(resume, &[(TY_PTR, exc)], None);
    b.trap();
    b.place(skip);
    write_ret(b, write, msg, 8, 0, None);
    emit_dead_pad(&mut m, &dead_tail, 0xdead_beef);
    m.set_personality(pers);
    m.names = (0..m.n_funcs).map(|f| format!("_cf{f}").into()).collect();
    check_eq(&m, "sparse_compact", Some("compact\n"));
    assert!(t.both(&m, "sparse_full").is_some());
    check_eq(&m, "sparse_compact_reuse", Some("compact\n"));
}

#[test]
fn export_trie_and_dylib_callback() {
    let dylib = clang_dylib(
        "cb_test",
        "#include <stdint.h>\n\
         extern int64_t rust_cb(int64_t a, int64_t b);\n\
         extern int64_t rust_cb_extra(int64_t x);\n\
         extern int64_t rust_number;\n\
         int64_t call_back(int64_t a, int64_t b) {\n\
             return rust_cb(a, b) + rust_cb_extra(a) + rust_number++;\n\
         }\n",
    );
    let t = Twin::new();
    let mut m = ModuleBuf::new(&t.ctx, Caps { ops: 2048, funcs: 32, blocks: 32 }).unwrap();
    m.dylibs.push(dylib);
    m.import_lib.insert("_call_back".into(), 2);
    // (Not at the start of the data, and further in than there are ops.)
    m.add_data(&[0xEE; 5000], 8);
    let number = m.add_data(&1000u64.to_le_bytes(), 8);
    let (call_back, write, msg) = (m.import("_call_back"), m.import("_write"), m.add_rodata(b"ok\n", 1));
    let dead_lead: Vec<_> = (0..8).map(|_| m.declare_func()).collect();
    let (cb, cb_extra, other_exp, main) = (m.declare_func(), m.declare_func(), m.declare_func(), m.declare_func());
    let dead_tail: Vec<_> = (0..8).map(|_| m.declare_func()).collect();
    m.entry_func = main.0;

    emit_dead_pad(&mut m, &dead_lead, 0x1111_2222);
    {
        let mut b = FuncBuilder::new(&mut m, cb, 0);
        let (a, bv) = (b.param(TY_I64, 0), b.param(TY_I64, 1));
        let sum = b.bin_new(OP_ADD, TY_I64, a, bv);
        b.ret_val(TY_I64, sum);
        b.finish();
    }
    {
        let mut b = FuncBuilder::new(&mut m, cb_extra, 0);
        let x = b.param(TY_I64, 0);
        let dbl = b.bin_new(OP_ADD, TY_I64, x, x);
        let five = b.konst_new(TY_I64, 5);
        let res = b.bin_new(OP_ADD, TY_I64, dbl, five);
        b.ret_val(TY_I64, res);
        b.finish();
    }
    {
        let mut b = FuncBuilder::new(&mut m, other_exp, 0);
        let z = b.konst_new(TY_I64, 99);
        b.ret_val(TY_I64, z);
        b.finish();
    }
    {
        let mut b = FuncBuilder::new(&mut m, main, 0);
        let trap = b.new_block();
        let (a, bv) = (b.konst_new(TY_I64, 10), b.konst_new(TY_I64, 7));
        let got = b.call_ext(call_back, &[(TY_I64, a), (TY_I64, bv)], Some(TY_I64)).unwrap();
        eq_const(&mut b, TY_I64, got, 1042, trap);
        // The library changed the static.
        let (p, now) = (b.slot(TY_PTR), b.slot(TY_I64));
        b.global_addr(p, false, number);
        b.load(TY_I64, now, p, 0);
        eq_const(&mut b, TY_I64, now, 1001, trap);
        write_ret(b, write, msg, 3, 0, Some(trap));
    }
    emit_dead_pad(&mut m, &dead_tail, 0x3333_4444);
    m.add_data_export("_rust_number", number);
    m.add_export("_rust_cb", cb);
    m.add_export("_rust_cb_extra", cb_extra);
    m.add_export("_other_exp", other_exp);
    m.names = (0..m.n_funcs).map(|f| format!("_ef{f}").into()).collect();

    t.exec(&m, "exports_full", "ok\n");
    let cp = t.strip_eq(&m, "exports_stripped");
    let (ok, out) = run(&cp);
    assert!(ok && out == "ok\n", "exports_stripped: ok={ok} out={out:?}");
    let info = Command::new("/usr/bin/dyld_info").args(["-exports", &cp]).output().unwrap();
    assert!(info.status.success(), "dyld_info failed: {}", String::from_utf8_lossy(&info.stderr));
    let txt = String::from_utf8_lossy(&info.stdout);
    for sym in ["_rust_cb", "_rust_cb_extra", "_other_exp", "_rust_number"] {
        assert!(txt.contains(sym), "dyld_info missing {sym}:\n{txt}");
    }
}

#[test]
fn apple_arm64_packed_c_stack_args() {
    let dylib = clang_dylib(
        "packed_cabi",
        "#include <stdint.h>\n\
         struct Big { uint64_t a, b, c; };\n\
         extern uint64_t rust_packed_cb(\n\
             uint64_t r0, uint64_t r1, uint64_t r2, uint64_t r3,\n\
             uint64_t r4, uint64_t r5, uint64_t r6, uint64_t r7,\n\
             uint8_t s0, uint16_t s1, uint32_t s2, uint64_t s3);\n\
         uint64_t c_packed_args(\n\
             uint64_t r0, uint64_t r1, uint64_t r2, uint64_t r3,\n\
             uint64_t r4, uint64_t r5, uint64_t r6, uint64_t r7,\n\
             uint8_t s0, int16_t s1, uint32_t s2, uint64_t s3) {\n\
             uint64_t sum = r0 + r1 + r2 + r3 + r4 + r5 + r6 + r7;\n\
             uint64_t cb = rust_packed_cb(r0, r1, r2, r3, r4, r5, r6, r7, s0, (uint16_t)s1, s2, s3);\n\
             return sum + (uint64_t)s0 * 10 + (uint64_t)(int64_t)s1 * 100 + (uint64_t)s2 * 1000 + s3 * 10000 + cb;\n\
         }\n\
         struct Big c_packed_sret(\n\
             uint64_t r0, uint64_t r1, uint64_t r2, uint64_t r3,\n\
             uint64_t r4, uint64_t r5, uint64_t r6, uint64_t r7,\n\
             uint8_t s0) {\n\
             struct Big out = { r0 + r7, r1 + r6, (uint64_t)s0 + r2 + r3 + r4 + r5 };\n\
             return out;\n\
         }\n",
    );
    let t = Twin::new();
    let mut m = ModuleBuf::new(&t.ctx, Caps { ops: 1024, funcs: 8, blocks: 16 }).unwrap();
    m.dylibs.push(dylib);
    m.import_lib.insert("_c_packed_args".into(), 2);
    m.import_lib.insert("_c_packed_sret".into(), 2);
    let (c_packed_args, c_packed_sret) = (m.import("_c_packed_args"), m.import("_c_packed_sret"));
    let (write, msg) = (m.import("_write"), m.add_rodata(b"ok\n", 1));
    let (cb, main) = (m.declare_func(), m.declare_func());
    m.entry_func = main.0;

    {
        let mut b = FuncBuilder::new(&mut m, cb, 0);
        let (r0, r7) = (b.param(TY_I64, 0), b.param(TY_I64, 7));
        let (s0, s1, s2, s3) = (b.slot(TY_I8), b.slot(TY_I16), b.slot(TY_I32), b.slot(TY_I64));
        b.op(OP_PARAMSTK, TY_I8, 1, s0, 16, 0);
        b.op(OP_PARAMSTK, TY_I16, 1, s1, 18, 0);
        b.op(OP_PARAMSTK, TY_I32, 1, s2, 20, 0);
        b.op(OP_PARAMSTK, TY_I64, 1, s3, 24, 0);
        let (z0, z1, z2) = (b.slot(TY_I64), b.slot(TY_I64), b.slot(TY_I64));
        b.op(OP_ZEXT, TY_I64, TY_I8 as u16, z0, s0, 0);
        b.op(OP_ZEXT, TY_I64, TY_I16 as u16, z1, s1, 0);
        b.op(OP_ZEXT, TY_I64, TY_I32 as u16, z2, s2, 0);
        let mut acc = b.bin_new(OP_ADD, TY_I64, r0, r7);
        for v in [z0, z1, z2, s3] {
            acc = b.bin_new(OP_ADD, TY_I64, acc, v);
        }
        b.ret_val(TY_I64, acc);
        b.finish();
    }
    {
        let mut b = FuncBuilder::new(&mut m, main, 32);
        let trap = b.new_block();
        let regs: Vec<_> = (1..=8u64).map(|v| b.konst_new(TY_I64, v)).collect();
        let (s0, s1, s2, s3) = (
            b.konst_new(TY_I8, 0xAB),
            b.konst_new(TY_I16, (-3i16) as u16 as u64),
            b.konst_new(TY_I32, 0x0001_0002),
            b.konst_new(TY_I64, 7),
        );
        for (k, &r) in regs.iter().enumerate() {
            b.op(OP_ARG, TY_I64, k as u16, 0, r, 0);
        }
        b.op(OP_ARGSTK, TY_I8, 1, 0, s0, 0);
        b.op(OP_ARGSTK, TY_I16, 1, 0, s1, 2);
        b.op(OP_ARGSTK, TY_I32, 1, 0, s2, 4);
        b.op(OP_ARGSTK, TY_I64, 1, 0, s3, 8);
        b.op(OP_CALLEXT, TY_I64, 0, 0, c_packed_args.0, 0);
        let got1 = b.slot(TY_I64);
        b.op(OP_RETVAL, TY_I64, 0, got1, 0, 0);
        eq_const(&mut b, TY_I64, got1, 65_740_704, trap);

        let (big, big_p) = (b.slot_bytes(24, 8), b.slot(TY_PTR));
        b.frame_addr(big_p, big);
        let s99 = b.konst_new(TY_I8, 99);
        for (k, &r) in regs.iter().enumerate() {
            b.op(OP_ARG, TY_I64, k as u16, 0, r, 0);
        }
        b.op(OP_ARGSTK, TY_I8, 1, 0, s99, 0);
        b.op(OP_ARGS, TY_PTR, 0, 0, big_p, 0);
        b.op(OP_CALLEXT, TY_I64, 0, 0, c_packed_sret.0, 0);
        let (f0, f1, f2) = (b.slot(TY_I64), b.slot(TY_I64), b.slot(TY_I64));
        b.load(TY_I64, f0, big_p, 0);
        b.load(TY_I64, f1, big_p, 8);
        b.load(TY_I64, f2, big_p, 16);
        let sum = b.bin_new(OP_ADD, TY_I64, f0, f1);
        let sum = b.bin_new(OP_ADD, TY_I64, sum, f2);
        eq_const(&mut b, TY_I64, sum, 135, trap);
        write_ret(b, write, msg, 3, 0, Some(trap));
    }
    m.add_export("_rust_packed_cb", cb);
    t.exec(&m, "packed_cabi", "ok\n");
}

#[test]
fn far_calls_and_threshold_promotion_identical_and_run() {
    let mut ctx = MetalContext::empty().unwrap();
    let (be_near, _) = Backend::new(&mut ctx, None).unwrap();
    let (be_far, _) = Backend::new(&mut ctx, None).unwrap();
    let be_far = be_far.far_call_threshold(10);
    let cpu_near = CpuBackend::new();
    let cpu_far = CpuBackend::new().far_call_threshold(10);
    let cpu_far_strip = CpuBackend::new().dead_strip(true).far_call_threshold(10);

    let build_mod = |explicit_far: bool| -> ModuleBuf {
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 512, funcs: 8, blocks: 16 }).unwrap();
        let (write, msg) = (m.import("_write"), m.add_rodata(b"ok\n", 1));
        let (leaf, tramp, dead, main) = (m.declare_func(), m.declare_func(), m.declare_func(), m.declare_func());
        m.entry_func = main.0;
        let call_flag = u16::from(explicit_far);
        {
            let mut b = FuncBuilder::new(&mut m, leaf, 0);
            let (a, c) = (b.param(TY_I64, 0), b.param(TY_I64, 1));
            let sum = b.bin_new(OP_ADD, TY_I64, a, c);
            b.ret_val(TY_I64, sum);
            b.finish();
        }
        {
            let mut b = FuncBuilder::new(&mut m, tramp, 0);
            let (a, c) = (b.param(TY_I64, 0), b.param(TY_I64, 1));
            b.op(OP_ARG, TY_I64, 0, 0, a, 0);
            b.op(OP_ARG, TY_I64, 1, 0, c, 0);
            b.op(OP_TAILCALL, TY_I64, call_flag, 0, leaf.0, 0);
            b.finish();
        }
        {
            let mut b = FuncBuilder::new(&mut m, dead, 0);
            let x = b.konst_new(TY_I64, 1);
            b.op(OP_ARG, TY_I64, 0, 0, x, 0);
            b.op(OP_ARG, TY_I64, 1, 0, x, 0);
            b.op(OP_CALL, TY_I64, call_flag, 0, leaf.0, 0);
            let r = b.slot(TY_I64);
            b.op(OP_RETVAL, TY_I64, 0, r, 0, 0);
            b.ret_val(TY_I64, r);
            b.finish();
        }
        {
            let mut b = FuncBuilder::new(&mut m, main, 0);
            let trap = b.new_block();
            let (x, y) = (b.konst_new(TY_I64, 19), b.konst_new(TY_I64, 23));
            b.op(OP_ARG, TY_I64, 0, 0, x, 0);
            b.op(OP_ARG, TY_I64, 1, 0, y, 0);
            b.op(OP_CALL, TY_I64, call_flag, 0, tramp.0, 0);
            let got = b.slot(TY_I64);
            b.op(OP_RETVAL, TY_I64, 0, got, 0, 0);
            eq_const(&mut b, TY_I64, got, 42, trap);
            write_ret(b, write, msg, 3, 0, Some(trap));
        }
        m
    };

    let (g, c) = dirs();
    let m_explicit = build_mod(true);
    let (path, _) = both(&ctx, &be_near, &cpu_near, &m_explicit, "far_explicit").expect("far_explicit compiles");
    assert!(codesign_ok(&path) && run(&path) == (true, "ok\n".into()));

    let m_near = build_mod(false);
    let near_tm = cpu_near.compile(&m_near, &format!("{c}/far_auto_near_ref")).unwrap();
    let far_tm = cpu_far.compile(&m_near, &format!("{c}/far_auto_far_ref")).unwrap();
    assert_eq!(far_tm.text_bytes, near_tm.text_bytes + 3 * 8, "far promotion should widen all 3 direct calls");
    let (path, _) = both(&ctx, &be_far, &cpu_far, &m_near, "far_auto_whole").expect("far_auto_whole compiles");
    assert!(codesign_ok(&path) && run(&path) == (true, "ok\n".into()));

    let (gp, cp) = (format!("{g}/far_auto_strip"), format!("{c}/far_auto_strip"));
    let gtm = be_far.compile_stripped(&ctx, &m_near, &gp, true).unwrap();
    let ctm = cpu_far_strip.compile(&m_near, &cp).unwrap();
    assert_eq!(gtm.text_bytes, ctm.text_bytes);
    assert_files_eq(&gp, &cp, "far_auto_strip");
    assert!(codesign_ok(&cp) && run(&cp) == (true, "ok\n".into()));

    let fib = demos::fib_sum(&ctx).unwrap();
    let fib_near = cpu_near.compile(&fib, &format!("{c}/far_fib_near")).unwrap();
    let actual_words = (fib_near.text_bytes / 4) as u32;
    assert!(fib.bound_words > actual_words as u64);
    let (be_mid, _) = Backend::new(&mut ctx, None).unwrap();
    let be_mid = be_mid.far_call_threshold(actual_words + 1);
    let cpu_mid = CpuBackend::new().far_call_threshold(actual_words + 1);
    let (path, _) = both(&ctx, &be_mid, &cpu_mid, &fib, "far_fib_mid").expect("far_fib_mid compiles");
    assert!(codesign_ok(&path) && run(&path) == (true, demos::fib_expected()));
    assert_eq!(cpu_mid.compile(&fib, &format!("{c}/far_fib_mid_ref")).unwrap().text_bytes, fib_near.text_bytes);

    let lp = demos::landing_pads(&ctx).unwrap();
    assert!(both(&ctx, &be_far, &cpu_far, &lp, "far_lpad_whole").is_some());
    let (gp, cp) = (format!("{g}/far_lpad_strip"), format!("{c}/far_lpad_strip"));
    be_far.compile_stripped(&ctx, &lp, &gp, true).unwrap();
    cpu_far_strip.compile(&lp, &cp).unwrap();
    assert_files_eq(&gp, &cp, "far_lpad_strip");
}

#[test]
fn store_to_load_forwarding_shrinks_text_and_matches_cpu_twin() {
    let t = Twin::new();
    let mut m = ModuleBuf::new(&t.ctx, Caps { ops: 512, funcs: 8, blocks: 16 }).unwrap();
    let (write, msg) = (m.import("_write"), m.add_rodata(b"ok\n", 1));
    let (helper, main) = (m.declare_func(), m.declare_func());
    m.entry_func = main.0;

    {
        let mut b = FuncBuilder::new(&mut m, helper, 0);
        let x = b.param(TY_I64, 0);
        let (y, z) = (b.slot(TY_I64), b.slot(TY_I64));
        b.op(OP_ADDI, TY_I64, 0, y, x, 5);
        b.op(OP_COPY, TY_I64, 0, z, y, 0);
        let sum = b.bin_new(OP_ADD, TY_I64, z, y);
        b.ret_val(TY_I64, sum);
        b.finish();
    }
    {
        let mut b = FuncBuilder::new(&mut m, main, 0);
        let trap = b.new_block();
        let c16 = b.konst_new(TY_I64, 16);
        let c16_copy = b.slot(TY_I64);
        b.op(OP_COPY, TY_I64, 0, c16_copy, c16, 0);
        b.op(OP_ARG, TY_I64, 0, 0, c16_copy, 0);
        b.op(OP_CALL, TY_I64, 0, 0, helper.0, 0);
        let got = b.slot(TY_I64);
        b.op(OP_RETVAL, TY_I64, 0, got, 0, 0);
        eq_const(&mut b, TY_I64, got, 42, trap);

        // Block-head guard: dead write to `slot_v` before `target` must not forward across label.
        let slot_v = b.konst_new(TY_I64, 7);
        let target = b.new_block();
        b.br(target);
        let clobber = b.konst_new(TY_I64, 999);
        b.op(OP_ADDI, TY_I64, 0, slot_v, clobber, 0);
        b.place(target);
        let read_v = b.slot(TY_I64);
        b.op(OP_ADDI, TY_I64, 0, read_v, slot_v, 0);
        eq_const(&mut b, TY_I64, read_v, 7, trap);

        // 32-bit `OP_NOT` (`orn x0, xzr, x0`) -> `OP_ZEXT` to `u64`: upper 32 bits must be 0.
        let z32 = b.konst_new(TY_I32, 0);
        let (n32, z64) = (b.slot(TY_I32), b.slot(TY_I64));
        b.op(OP_NOT, TY_I32, 0, n32, z32, 0);
        b.op(OP_ZEXT, TY_I64, TY_I32 as u16, z64, n32, 0);
        eq_const(&mut b, TY_I64, z64, u32::MAX as u64, trap);
        write_ret(b, write, msg, 3, 0, Some(trap));
    }
    t.assert_elided(&m, "fwd", 6);
    t.exec_both(&m, "fwd", "ok\n");
}

#[test]
fn extended_forwarding_and_sb_mov_match_cpu_twin() {
    let t = Twin::new();
    let mut m = ModuleBuf::new(&t.ctx, Caps { ops: 512, funcs: 4, blocks: 32 }).unwrap();
    let (write, msg) = (m.import("_write"), m.add_rodata(b"ok\n", 1));
    let (dead, main) = (m.declare_func(), m.declare_func());
    m.entry_func = main.0;

    {
        let mut b = FuncBuilder::new(&mut m, dead, 0);
        let x = b.konst_new(TY_I64, 1);
        b.ret_val(TY_I64, x);
        b.finish();
    }
    {
        let mut b = FuncBuilder::new(&mut m, main, 0);
        let trap = b.new_block();

        let (neg5, three, ten) = (b.konst_new(TY_I64, (-5i64) as u64), b.konst_new(TY_I64, 3), b.konst_new(TY_I64, 10));
        let c_true = b.cmp_new(OP_ICMP_SLT, TY_I64, neg5, three);
        b.jmp_z(c_true, trap);
        let c_false = b.cmp_new(OP_ICMP_SLT, TY_I64, ten, three);
        b.jmp_nz(c_false, trap);

        // `TY_I8` clean forwarding + overflow non-clean guard.
        let b_aa = b.konst_new(TY_I8, 0xAA);
        let (b_cp, b_ext) = (b.slot(TY_I8), b.slot(TY_I64));
        b.copy(TY_I8, b_cp, b_aa);
        b.op(OP_ZEXT, TY_I64, TY_I8 as u16, b_ext, b_cp, 0);
        eq_const(&mut b, TY_I64, b_ext, 0xAA, trap);

        let (b_ff, b_two) = (b.konst_new(TY_I8, 0xFF), b.konst_new(TY_I8, 2));
        let b_ovf = b.bin_new(OP_ADD, TY_I8, b_ff, b_two);
        let b_ovf_ext = b.slot(TY_I64);
        b.op(OP_ZEXT, TY_I64, TY_I8 as u16, b_ovf_ext, b_ovf, 0);
        eq_const(&mut b, TY_I64, b_ovf_ext, 1, trap);

        // `TY_I16` clean forwarding + overflow non-clean guard.
        let h_ff = b.konst_new(TY_I16, 0xFFFF);
        let (h_cp, h_ext) = (b.slot(TY_I16), b.slot(TY_I64));
        b.copy(TY_I16, h_cp, h_ff);
        b.op(OP_ZEXT, TY_I64, TY_I16 as u16, h_ext, h_cp, 0);
        eq_const(&mut b, TY_I64, h_ext, 0xFFFF, trap);

        let h_two = b.konst_new(TY_I16, 2);
        let h_ovf = b.bin_new(OP_ADD, TY_I16, h_ff, h_two);
        let h_ovf_ext = b.slot(TY_I64);
        b.op(OP_ZEXT, TY_I64, TY_I16 as u16, h_ovf_ext, h_ovf, 0);
        eq_const(&mut b, TY_I64, h_ovf_ext, 1, trap);

        // `TY_F32` S_A + S_B (`fmov s1, s0`) + `OP_FCMP_LT` -> `OP_JMPZ`.
        let (fa, fb, fc) = (
            b.konst_new(TY_F32, 1.5f32.to_bits() as u64),
            b.konst_new(TY_F32, 2.5f32.to_bits() as u64),
            b.konst_new(TY_F32, 3.0f32.to_bits() as u64),
        );
        let fab = b.bin_new(OP_FADD, TY_F32, fa, fb);
        let fmul = b.bin_new(OP_FMUL, TY_F32, fab, fc);
        let fsub = b.bin_new(OP_FSUB, TY_F32, fc, fmul);
        let flt = b.cmp_new(OP_FCMP_LT, TY_F32, fsub, fa);
        b.jmp_z(flt, trap);
        let fsub_i = b.slot(TY_I64);
        b.op(OP_FPTOSI, TY_I64, 0, fsub_i, fsub, 0);
        eq_const(&mut b, TY_I64, fsub_i, (-9i64) as u64, trap);

        // `TY_F64` S_B (`fmov d1, d0`) + S_A.
        let (da, db, dc) = (
            b.konst_new(TY_F64, 1.5f64.to_bits()),
            b.konst_new(TY_F64, 2.5f64.to_bits()),
            b.konst_new(TY_F64, 10.0f64.to_bits()),
        );
        let dab = b.bin_new(OP_FADD, TY_F64, da, db);
        let dsub = b.bin_new(OP_FSUB, TY_F64, dc, dab);
        let dmul = b.bin_new(OP_FMUL, TY_F64, dsub, da);
        let dmul_i = b.slot(TY_I64);
        b.op(OP_FPTOSI, TY_I64, 1, dmul_i, dmul, 0);
        eq_const(&mut b, TY_I64, dmul_i, 9, trap);

        // Integer S_B forwarding (`mov x1, x0` & `mov w1, w0`) + `a == b`.
        let (lhs64, rhs64) = (b.konst_new(TY_I64, 100), b.konst_new(TY_I64, 58));
        let diff64 = b.bin_new(OP_SUB, TY_I64, lhs64, rhs64);
        eq_const(&mut b, TY_I64, diff64, 42, trap);

        let (lhs32, rhs32) = (b.konst_new(TY_I32, 50), b.konst_new(TY_I32, 8));
        let diff32 = b.bin_new(OP_SUB, TY_I32, lhs32, rhs32);
        eq_const(&mut b, TY_I32, diff32, 42, trap);

        let (arr, base_p, elem_p, loaded) = (b.slot_bytes(32, 8), b.slot(TY_PTR), b.slot(TY_PTR), b.slot(TY_I64));
        b.frame_addr(base_p, arr);
        let v777 = b.konst_new(TY_I64, 777);
        b.store(TY_I64, base_p, v777, 24);
        let idx3 = b.konst_new(TY_I64, 3);
        b.op(OP_PTRIDX, TY_I64, 3, elem_p, base_p, idx3);
        b.load(TY_I64, loaded, elem_p, 0);
        eq_slot(&mut b, TY_I64, loaded, v777, trap);

        let k21 = b.konst_new(TY_I64, 21);
        let dbl = b.bin_new(OP_ADD, TY_I64, k21, k21);
        eq_const(&mut b, TY_I64, dbl, 42, trap);
        write_ret(b, write, msg, 3, 0, Some(trap));
    }

    t.assert_elided(&m, "fwd_ext", 12);
    let bin = t.exec_both(&m, "fwd_ext", "ok\n");
    let has_word = |w: u32| bin.chunks_exact(4).any(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]) == w);
    assert!(has_word(0xAA00_03E1), "expected `mov x1, x0`");
    assert!(has_word(0x2A00_03E1), "expected `mov w1, w0`");
    assert!(has_word(0x1E20_4001), "expected `fmov s1, s0`");
    assert!(has_word(0x1E60_4001), "expected `fmov d1, d0`");
}

#[test]
fn pointer_x9_forwarding_and_short_prologue_match_cpu_twin() {
    let sc = StencilCheck::new();
    let pro = |a: u32| Op { code: OP_PROLOGUE, ty: TY_I64, flags: 0, d: 0, a, b: 0 };
    assert_eq!((sc.op_words(&pro(0)), sc.op_words(&pro(64)), sc.op_words(&pro(4080)), sc.op_words(&pro(4096))), (2, 3, 3, 4));

    let t = Twin::new();
    let mut m = ModuleBuf::new(&t.ctx, Caps { ops: 256, funcs: 6, blocks: 16 }).unwrap();
    let (write, msg) = (m.import("_write"), m.add_rodata(b"ok\n", 1));
    let (zero_frame, big_frame, dead, main) = (m.declare_func(), m.declare_func(), m.declare_func(), m.declare_func());
    m.entry_func = main.0;

    for f in [zero_frame, dead] {
        let mut b = FuncBuilder::new(&mut m, f, 0);
        b.ret();
        b.finish();
    }
    {
        let mut b = FuncBuilder::new(&mut m, big_frame, 0);
        let (pad, p, out) = (b.slot_bytes(4096, 16), b.slot(TY_PTR), b.slot(TY_I64));
        b.frame_addr(p, pad);
        let v = b.konst_new(TY_I64, 55);
        b.store(TY_I64, p, v, 0);
        b.load(TY_I64, out, p, 0);
        b.ret_val(TY_I64, out);
        b.finish();
    }
    {
        let mut b = FuncBuilder::new(&mut m, main, 0);
        let trap = b.new_block();
        b.call(zero_frame, &[], None);
        let from_big = b.call(big_frame, &[], Some(TY_I64)).unwrap();
        eq_const(&mut b, TY_I64, from_big, 55, trap);

        let (arr, base_p, elem_p, elem_p2, got2) =
            (b.slot_bytes(32, 8), b.slot(TY_PTR), b.slot(TY_PTR), b.slot(TY_PTR), b.slot(TY_I64));
        let (val, idx2, val2) = (b.konst_new(TY_I64, 12345), b.konst_new(TY_I64, 2), b.konst_new(TY_I64, 98765));
        b.frame_addr(base_p, arr);
        b.store(TY_I64, base_p, val, 0);
        b.op(OP_PTRIDX, TY_I64, 3, elem_p, base_p, idx2);
        b.store(TY_I64, elem_p, val2, 0);
        b.op(OP_PTRIDX, TY_I64, 3, elem_p2, base_p, idx2);
        b.load(TY_I64, got2, elem_p2, 0);
        eq_slot(&mut b, TY_I64, got2, val2, trap);

        let (pp_slot, pp_addr, p_deref, got3) = (b.slot(TY_PTR), b.slot(TY_PTR), b.slot(TY_PTR), b.slot(TY_I64));
        b.frame_addr(pp_addr, pp_slot);
        b.store(TY_PTR, pp_addr, elem_p2, 0);
        b.load(TY_PTR, p_deref, pp_addr, 0);
        b.load(TY_I64, got3, p_deref, 0);
        eq_slot(&mut b, TY_I64, got3, val2, trap);
        write_ret(b, write, msg, 3, 0, Some(trap));
    }

    let bin = t.exec_both(&m, "fwd_x9", "ok\n");
    let mov_x9_count = bin.chunks_exact(4).filter(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]) == 0xAA00_03E9).count();
    assert_eq!(mov_x9_count, 0, "scalar OP_LOAD/OP_STORE must address [x0] directly with 0 `mov x9, x0`");
    let direct_x0_mem = bin
        .chunks_exact(4)
        .filter(|c| matches!(u32::from_le_bytes([c[0], c[1], c[2], c[3]]), 0xF940_0000 | 0xF900_0001))
        .count();
    assert!(direct_x0_mem >= 5, "expected >= 5 direct [x0] ldr/str words, got {direct_x0_mem}");
}

#[test]
fn trailing_dead_store_elision_matches_cpu_twin() {
    let t = Twin::new();
    let mut m = ModuleBuf::new(&t.ctx, Caps { ops: 256, funcs: 8, blocks: 16 }).unwrap();
    let (write, msg) = (m.import("_write"), m.add_rodata(b"ok\n", 1));
    let (f_add_ret, f_chain, f_self_add, f_narrow_guard, main) =
        (m.declare_func(), m.declare_func(), m.declare_func(), m.declare_func(), m.declare_func());
    m.entry_func = main.0;

    {
        let mut b = FuncBuilder::new(&mut m, f_add_ret, 0);
        let (a, c) = (b.param(TY_I64, 0), b.param(TY_I64, 1));
        let s = b.bin_new(OP_ADD, TY_I64, a, c);
        b.ret_val(TY_I64, s);
        b.finish();
    }
    {
        let mut b = FuncBuilder::new(&mut m, f_chain, 0);
        let (x, y) = (b.param(TY_I64, 0), b.param(TY_I64, 1));
        b.imm(OP_ADDI, TY_I64, x, x, 1);
        b.imm(OP_ADDI, TY_I64, x, x, 2);
        b.bin(OP_ADD, TY_I64, x, x, y);
        b.ret_val(TY_I64, x);
        b.finish();
    }
    {
        let mut b = FuncBuilder::new(&mut m, f_self_add, 0);
        let (a, c) = (b.param(TY_I64, 0), b.param(TY_I64, 1));
        let x = b.konst_new(TY_I64, 999);
        b.bin(OP_ADD, TY_I64, x, a, c);
        b.bin(OP_ADD, TY_I64, x, x, x);
        b.ret_val(TY_I64, x);
        b.finish();
    }
    {
        let mut b = FuncBuilder::new(&mut m, f_narrow_guard, 0);
        let (a, c) = (b.param(TY_I64, 0), b.param(TY_I64, 1));
        let x = b.konst_new(TY_I64, 0);
        b.bin(OP_ADD, TY_I64, x, a, c);
        b.op(OP_ICMP_EQ, TY_I64, 0, x, x, c);
        b.ret_val(TY_I64, x);
        b.finish();
    }
    {
        let mut b = FuncBuilder::new(&mut m, main, 0);
        let trap = b.new_block();
        let (a, c, k256, k0) = (b.konst_new(TY_I64, 10), b.konst_new(TY_I64, 5), b.konst_new(TY_I64, 256), b.konst_new(TY_I64, 0));
        for (f, args, want) in [
            (f_add_ret, [(TY_I64, a), (TY_I64, c)], 15u64),
            (f_chain, [(TY_I64, a), (TY_I64, c)], 18),
            (f_self_add, [(TY_I64, a), (TY_I64, c)], 30),
            (f_narrow_guard, [(TY_I64, k256), (TY_I64, k0)], 256),
        ] {
            let r = b.call(f, &args, Some(TY_I64)).unwrap();
            eq_const(&mut b, TY_I64, r, want, trap);
        }
        write_ret(b, write, msg, 3, 0, Some(trap));
    }

    t.assert_elided(&m, "dead_store", 14);
    t.exec_both(&m, "dead_store", "ok\n");
}

#[test]
fn multi_command_buffer_chunked_gpu_matches_cpu_twin() {
    let mut ctx = MetalContext::empty().unwrap();
    let (be_single, _) = Backend::new(&mut ctx, None).unwrap();
    let (be, _) = Backend::new(&mut ctx, None).unwrap();
    let be = be.chunk_budget_ms(1.5);
    let (cpu, cpu_strip) = (CpuBackend::new(), CpuBackend::new().dead_strip(true));
    let (g, c) = dirs();

    let tree = demos::tree(&ctx, 50_000).unwrap();
    let single_tm = be_single.compile(&ctx, &tree, &format!("{g}/chunk_tree_single"), true).unwrap();
    assert!(single_tm.worst_ms > 3.5, "tree50k single-CB worst_ms should exceed 3.5 ms: {}", single_tm.worst_ms);
    let want = demos::tree_expected(50_000);
    for (name, stripped) in [("chunk_tree_whole", false), ("chunk_tree_strip", true)] {
        let (gp, cp) = (format!("{g}/{name}"), format!("{c}/{name}"));
        let gtm = if stripped { be.compile_stripped(&ctx, &tree, &gp, true) } else { be.compile(&ctx, &tree, &gp, true) }.unwrap();
        if stripped { cpu_strip.compile(&tree, &cp) } else { cpu.compile(&tree, &cp) }.unwrap();
        assert!(gtm.worst_ms <= 1.51 && gtm.worst_ms < single_tm.worst_ms / 2.0, "{name}: worst_ms={}", gtm.worst_ms);
        assert_files_eq(&gp, &cp, name);
        assert!(codesign_ok(&gp) && run(&gp) == (true, want.clone()), "{name}");
    }

    let (be_scan, _) = Backend::new(&mut ctx, None).unwrap();
    let be_scan = be_scan.chunk_budget_ms(0.25);
    let (gp, cp) = (format!("{g}/chunk_tree_scan"), format!("{c}/chunk_tree_scan"));
    let gtm = be_scan.compile(&ctx, &tree, &gp, true).unwrap();
    cpu.compile(&tree, &cp).unwrap();
    assert!(gtm.worst_ms <= 0.26, "chunk_tree_scan: worst_ms={}", gtm.worst_ms);
    assert_files_eq(&gp, &cp, "chunk_tree_scan");
    assert!(codesign_ok(&gp) && run(&gp) == (true, want));

    let (be_far, _) = Backend::new(&mut ctx, None).unwrap();
    let be_far = be_far.far_call_threshold(10).chunk_budget_ms(0.25);
    let cpu_far = CpuBackend::new().far_call_threshold(10);
    let lp = demos::landing_pads(&ctx).unwrap();
    let (gp, cp) = (format!("{g}/chunk_lp_far"), format!("{c}/chunk_lp_far"));
    be_far.compile(&ctx, &lp, &gp, true).unwrap();
    cpu_far.compile(&lp, &cp).unwrap();
    assert_files_eq(&gp, &cp, "chunk_lp_far");
}

#[test]
fn flag_dead_d_elides_stores_across_sa_sb_x9_and_matches_cpu_twin() {
    let t = Twin::new();
    let mut m = ModuleBuf::new(&t.ctx, Caps { ops: 256, funcs: 4, blocks: 16 }).unwrap();
    let (write, msg) = (m.import("_write"), m.add_rodata(b"ok\n", 1));
    let (f_load_inc, main) = (m.declare_func(), m.declare_func());
    m.entry_func = main.0;

    {
        let mut b = FuncBuilder::new(&mut m, f_load_inc, 0);
        let (base, idx) = (b.param(TY_PTR, 0), b.param(TY_I64, 1));
        let (p, v, out) = (b.slot(TY_PTR), b.slot(TY_I64), b.slot(TY_I64));
        b.op(OP_PTRIDX, TY_I64, 3 | FLAG_DEAD_D, p, base, idx);
        b.op(OP_LOAD, TY_I64, FLAG_DEAD_D, v, p, 0);
        b.op(OP_ADDI, TY_I64, FLAG_DEAD_D, out, v, 1);
        b.ret_val(TY_I64, out);
        b.finish();
    }
    {
        let mut b = FuncBuilder::new(&mut m, main, 0);
        let trap = b.new_block();
        let (a, c, cmp_s, k35) = (b.konst_new(TY_I64, 7), b.konst_new(TY_I64, 20), b.slot(TY_I8), b.slot(TY_I64));
        b.op(OP_ICMP_ULT, TY_I64, FLAG_DEAD_D, cmp_s, a, c);
        b.jmp_z(cmp_s, trap);
        b.op(OP_CONST, TY_I64, FLAG_DEAD_D, k35, 35, 0);
        let sum = b.bin_new(OP_ADD, TY_I64, a, k35);
        eq_const(&mut b, TY_I64, sum, 42, trap);

        let (arr, base_p, elem_p) = (b.slot_bytes(32, 8), b.slot(TY_PTR), b.slot(TY_PTR));
        b.frame_addr(base_p, arr);
        let idx2 = b.konst_new(TY_I64, 2);
        b.op(OP_PTRIDX, TY_I64, 3 | FLAG_DEAD_D, elem_p, base_p, idx2);
        b.store(TY_I64, elem_p, sum, 0);
        let got43 = b.call(f_load_inc, &[(TY_PTR, base_p), (TY_I64, idx2)], Some(TY_I64)).unwrap();
        eq_const(&mut b, TY_I64, got43, 43, trap);

        // Negative guards: `OP_ADD(x, x)` and `OP_STORE(d=p, a=p)` must keep their store.
        let x = b.konst_new(TY_I64, 999);
        b.op(OP_ADD, TY_I64, FLAG_DEAD_D, x, a, c);
        let x2 = b.bin_new(OP_ADD, TY_I64, x, x);
        eq_const(&mut b, TY_I64, x2, 54, trap);

        let (self_slot, self_p, loaded_p) = (b.slot(TY_PTR), b.konst_new(TY_PTR, 0), b.slot(TY_PTR));
        b.op(OP_FRAMEADDR, TY_PTR, FLAG_DEAD_D, self_p, self_slot, 0);
        b.store(TY_PTR, self_p, self_p, 0);
        b.load(TY_PTR, loaded_p, self_p, 0);
        eq_slot(&mut b, TY_I64, loaded_p, self_p, trap);
        write_ret(b, write, msg, 3, 0, Some(trap));
    }

    t.assert_elided(&m, "dead_d", 12);
    t.exec_both(&m, "dead_d", "ok\n");
}

#[test]
fn reg_cache_x12_x15_executes_and_matches_cpu_twin() {
    let t = Twin::new();
    let (ca, cb, fd) = (pack_ca, pack_cb, pack_fd);
    let mut m = ModuleBuf::new(&t.ctx, Caps { ops: 512, funcs: 4, blocks: 32 }).unwrap();
    let (write, msg) = (m.import("_write"), m.add_rodata(b"ok\n", 1));
    let (f_sum3, main) = (m.declare_func(), m.declare_func());
    m.entry_func = main.0;

    {
        let mut b = FuncBuilder::new(&mut m, f_sum3, 0);
        let (p0, p1, p2) = (b.param(TY_I64, 0), b.param(TY_I64, 1), b.param(TY_I64, 2));
        let s01 = b.bin_new(OP_ADD, TY_I64, p0, p1);
        let s012 = b.bin_new(OP_ADD, TY_I64, s01, p2);
        b.ret_val(TY_I64, s012);
        b.finish();
    }
    {
        let main_start = m.n_ops;
        let mut b = FuncBuilder::new(&mut m, main, 0);
        assert_eq!(b.first_block(), 0);
        assert!(!b.needs_far());
        let trap = b.new_block();

        let (s10, s32, s42) = (b.konst_new(TY_I64, 999), b.konst_new(TY_I64, 777), b.konst_new(TY_I64, 555));
        b.op(OP_CONST, TY_I64, fd(1) | FLAG_REG_ONLY_D, s10, 10, 0);
        b.op(OP_CONST, TY_I64, fd(2), s32, 32, 0);
        b.op(OP_ADD, TY_I64, ca(1) | cb(2) | fd(3) | FLAG_REG_ONLY_D, s42, s10, s32);

        let (s42_wt, s52, s94) = (b.slot(TY_I64), b.slot(TY_I64), b.slot(TY_I64));
        b.op(OP_ADD, TY_I64, ca(1) | cb(2), s42_wt, s10, s32);
        b.op(OP_ADD, TY_I64, cb(1), s52, s42_wt, s10);
        b.op(OP_ADD, TY_I64, ca(3), s94, s42, s52);
        eq_const(&mut b, TY_I64, s94, 94, trap);

        let (arr, p_arr, p_arr2, l0, l8, sum3) =
            (b.slot_bytes(16, 8), b.slot(TY_PTR), b.slot(TY_PTR), b.slot(TY_I64), b.slot(TY_I64), b.slot(TY_I64));
        b.op(OP_CONST, TY_I64, fd(1) | FLAG_REG_ONLY_D, s10, 10, 0);
        b.op(OP_CONST, TY_I64, fd(2), s32, 32, 0);
        b.op(OP_ADD, TY_I64, ca(1) | cb(2) | fd(3) | FLAG_REG_ONLY_D, s42, s10, s32);
        b.op(OP_FRAMEADDR, TY_PTR, fd(4) | FLAG_REG_ONLY_D, p_arr, arr, 0);
        b.op(OP_STORE, TY_I64, cb(4) | ca(3), p_arr, s42, 0);
        b.op(OP_FRAMEADDR, TY_PTR, FLAG_DEAD_D, p_arr2, arr, 0);
        b.op(OP_STORE, TY_I64, ca(1), p_arr2, s10, 8);
        b.op(OP_LOAD, TY_I64, ca(4), l0, p_arr, 0);
        b.op(OP_LOAD, TY_I64, ca(4), l8, p_arr, 8);
        b.op(OP_ARG, TY_I64, ca(1), 0, s10, 0);
        b.op(OP_ARG, TY_I64, 1 | ca(2), 0, s32, 0);
        b.op(OP_ARG, TY_I64, 2 | ca(3), 0, s42, 0);
        b.op(OP_CALL, TY_I64, 0, 0, f_sum3.0, 0);
        b.op(OP_RETVAL, TY_I64, 0, sum3, 0, 0);

        let t1 = b.bin_new(OP_ADD, TY_I64, l0, l8);
        let t2 = b.bin_new(OP_ADD, TY_I64, t1, sum3);
        let t3 = b.bin_new(OP_ADD, TY_I64, t2, s32);
        eq_const(&mut b, TY_I64, t3, 168, trap);

        for (ty, k1, k2, v1, v2, want) in [(TY_I8, 1, 2, 3u32, 5, 8u64), (TY_I16, 3, 4, 100, 200, 300), (TY_I32, 1, 2, 1000, 2000, 3000)] {
            let (s1, s2, s3) = (b.slot(ty), b.slot(ty), b.slot(ty));
            b.op(OP_CONST, ty, fd(k1) | FLAG_REG_ONLY_D, s1, v1, 0);
            b.op(OP_CONST, ty, fd(k2) | FLAG_REG_ONLY_D, s2, v2, 0);
            b.op(OP_ADD, ty, ca(k1) | cb(k2), s3, s1, s2);
            eq_const(&mut b, ty, s3, want, trap);
        }
        write_ret(b, write, msg, 3, 2, Some(trap));
        set_pro(&mut m, main_start, None, 5, 16);
    }
    t.exec_both(&m, "reg_cache", "ok\n");
}

#[test]
fn reg_cache_random_flags_gpu_matches_cpu_twin() {
    let t = Twin::new();
    let (mut m, _) = opcheck::build(&t.ctx).expect("opcheck build");
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let n_ops = m.n_ops;
    for op in &mut m.ops.as_mut_slice()[..n_ops] {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        let r = state;
        op.flags = (op.flags & 7)
            | pack_ca((r & 15) as u16)
            | pack_cb(((r >> 4) & 15) as u16)
            | pack_fd(((r >> 8) & 15) as u16)
            | if (r >> 12) & 1 != 0 { FLAG_REG_ONLY_D } else { 0 }
            | if (r >> 13) & 1 != 0 { FLAG_DEAD_D } else { 0 };
    }
    m.bound_words = m.ops().iter().map(|op| op_bound(op) as u64).sum();
    assert!(t.both(&m, "reg_cache_fuzz_whole").is_some(), "reg_cache_fuzz_whole compiles");
    t.strip_eq(&m, "reg_cache_fuzz_strip");
}

#[test]
fn frameless_leaf_and_icf_execute_and_match_cpu_twin() {
    use concorde_codegen::strip::{Funcs, fold_identical};
    use concorde_codegen::unwind::{ENC_FRAMELESS, plan_with_far as unwind_plan};

    let sc = StencilCheck::new();
    assert_eq!(sc.op_words(&Op { code: OP_PROLOGUE, ty: TY_I64, flags: 4, d: 0, a: 0, b: 0 }), 0);
    assert_eq!(sc.op_words(&Op { code: OP_RET, ty: TY_I8, flags: 1, d: 0, a: 0, b: 0 }), 1);
    assert_eq!(sc.op_words(&Op { code: OP_RETI, ty: TY_I64, flags: 1, d: 0, a: 0, b: 0 }), 2);

    let t = Twin::new();
    let (ca, cb, fd) = (pack_ca, pack_cb, pack_fd);
    let mut m = ModuleBuf::new(&t.ctx, Caps { ops: 512, funcs: 12, blocks: 32 }).unwrap();
    let (write, msg) = (m.import("_write"), m.add_rodata(b"ok\n", 1));
    let (pers, f_void, f_inc1, f_inc2, f_cached, main) =
        (m.declare_func(), m.declare_func(), m.declare_func(), m.declare_func(), m.declare_func(), m.declare_func());
    m.entry_func = main.0;
    m.set_personality(pers);

    {
        let mut b = FuncBuilder::new(&mut m, pers, 0);
        let rc = b.konst_new(TY_I32, 0);
        b.ret_val(TY_I32, rc);
        b.finish();
    }
    {
        let start = m.n_ops;
        let mut b = FuncBuilder::new(&mut m, f_void, 0);
        b.op(OP_RET, TY_I8, 1, 0, 0, 0);
        b.finish();
        set_pro(&mut m, start, None, 4, 0);
    }
    for f in [f_inc1, f_inc2] {
        let start = m.n_ops;
        let mut b = FuncBuilder::new(&mut m, f, 0);
        let (p0, out) = (b.slot(TY_I64), b.slot(TY_I64));
        b.op(OP_PARAM, TY_I64, FLAG_DEAD_D, p0, 0, 0);
        b.op(OP_ADDI, TY_I64, FLAG_DEAD_D, out, p0, 1);
        b.op(OP_RETI, TY_I64, 1, 0, out, 0);
        b.finish();
        set_pro(&mut m, start, None, 4, 0);
    }
    {
        let start = m.n_ops;
        let mut b = FuncBuilder::new(&mut m, f_cached, 0);
        let (p0, k10, out) = (b.slot(TY_I64), b.slot(TY_I64), b.slot(TY_I64));
        b.op(OP_PARAM, TY_I64, fd(1) | FLAG_REG_ONLY_D, p0, 0, 0);
        b.op(OP_CONST, TY_I64, fd(2) | FLAG_REG_ONLY_D, k10, 10, 0);
        b.op(OP_ADD, TY_I64, ca(1) | cb(2) | FLAG_DEAD_D, out, p0, k10);
        b.op(OP_RETI, TY_I64, 1, 0, out, 0);
        b.finish();
        set_pro(&mut m, start, None, 4, 0);
    }
    {
        let mut b = FuncBuilder::new(&mut m, main, 0);
        let trap = b.new_block();
        b.call(f_void, &[], None);
        let k40 = b.konst_new(TY_I64, 40);
        let v41 = b.call(f_inc1, &[(TY_I64, k40)], Some(TY_I64)).unwrap();
        let v42 = b.call(f_inc2, &[(TY_I64, v41)], Some(TY_I64)).unwrap();
        let v52 = b.call(f_cached, &[(TY_I64, v42)], Some(TY_I64)).unwrap();
        eq_const(&mut b, TY_I64, v52, 52, trap);
        write_ret(b, write, msg, 3, 0, Some(trap));
    }

    let up = unwind_plan(&m, 0, m.personality.unwrap().1, &Funcs::all(&m), false);
    assert!(up.bytes.chunks_exact(4).any(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]) == ENC_FRAMELESS));
    t.exec(&m, "frameless_whole", "ok\n");

    let mut plan = Funcs::reachable(&m);
    assert_eq!(fold_identical(&mut m, &mut plan), 1, "expected f_inc2 folded into f_inc1");
    m.strip_plan = Some(Box::new(plan));
    let cp = t.strip_eq(&m, "frameless_icf_strip");
    assert_eq!(run(&cp), (true, "ok\n".into()));
}

#[test]
fn multi_arg_frameless_and_callee_saved_x19_x22_match_cpu_twin() {
    let t = Twin::new();
    let (ca, cb, fd) = (pack_ca, pack_cb, pack_fd);
    let mut m = ModuleBuf::new(&t.ctx, Caps { ops: 1024, funcs: 12, blocks: 64 }).unwrap();
    let (write, msg) = (m.import("_write"), m.add_rodata(b"ok\n", 1));
    let (f_leaf3, f_narrow, f_inner, f_loop, f_pair1, f_large, main) = (
        m.declare_func(),
        m.declare_func(),
        m.declare_func(),
        m.declare_func(),
        m.declare_func(),
        m.declare_func(),
        m.declare_func(),
    );
    m.entry_func = main.0;

    {
        let start = m.n_ops;
        let mut b = FuncBuilder::new(&mut m, f_leaf3, 0);
        let (p0, p1, p2, t0, t1, t2) =
            (b.slot(TY_I64), b.slot(TY_I64), b.slot(TY_I32), b.slot(TY_I64), b.slot(TY_I64), b.slot(TY_I64));
        b.op(OP_PARAM, TY_I64, fd(1) | FLAG_REG_ONLY_D, p0, 0, 0);
        b.op(OP_PARAM, TY_I64, 1 | fd(2) | FLAG_REG_ONLY_D, p1, 0, 0);
        b.op(OP_PARAM, TY_I32, 2 | fd(3) | FLAG_REG_ONLY_D, p2, 0, 0);
        b.op(OP_ADD, TY_I64, ca(1) | cb(2) | fd(1) | FLAG_REG_ONLY_D, t0, p0, p1);
        b.op(OP_ZEXT, TY_I64, 2 | ca(3) | FLAG_DEAD_D, t1, p2, 0);
        b.op(OP_ADD, TY_I64, cb(1) | FLAG_DEAD_D, t2, t1, t0);
        b.op(OP_RETI, TY_I64, 1, 0, t2, 0);
        b.finish();
        set_pro(&mut m, start, None, 4, 0);
    }
    {
        let start = m.n_ops;
        let mut b = FuncBuilder::new(&mut m, f_narrow, 0);
        let (p0, p1, z0, z1, out) = (b.slot(TY_I8), b.slot(TY_I16), b.slot(TY_I32), b.slot(TY_I32), b.slot(TY_I32));
        b.op(OP_PARAM, TY_I8, fd(1) | FLAG_REG_ONLY_D, p0, 0, 0);
        b.op(OP_PARAM, TY_I16, 1 | fd(2) | FLAG_REG_ONLY_D, p1, 0, 0);
        b.op(OP_ZEXT, TY_I32, ca(1) | fd(1) | FLAG_REG_ONLY_D, z0, p0, 0);
        b.op(OP_ZEXT, TY_I32, 1 | ca(2) | FLAG_DEAD_D, z1, p1, 0);
        b.op(OP_ADD, TY_I32, cb(1) | FLAG_DEAD_D, out, z1, z0);
        b.op(OP_RETI, TY_I32, 1, 0, out, 0);
        b.finish();
        set_pro(&mut m, start, None, 4, 0);
    }
    {
        let start = m.n_ops;
        let mut b = FuncBuilder::new(&mut m, f_inner, 0);
        let (pv, c1, c2, c3, out) = (b.slot(TY_I64), b.slot(TY_I64), b.slot(TY_I64), b.slot(TY_I64), b.slot(TY_I64));
        b.op(OP_PARAM, TY_I64, fd(4) | FLAG_REG_ONLY_D, pv, 0, 0);
        b.op(OP_CONST, TY_I64, fd(5) | FLAG_REG_ONLY_D, c1, 0xDEAD, 0);
        b.op(OP_CONST, TY_I64, fd(6) | FLAG_REG_ONLY_D, c2, 0xBEEF, 0);
        b.op(OP_CONST, TY_I64, fd(7) | FLAG_REG_ONLY_D, c3, 0xCAFE, 0);
        b.op(OP_ADDI, TY_I64, ca(4) | FLAG_DEAD_D, out, pv, 1);
        b.op(OP_RETI, TY_I64, 3, 0, out, 0);
        b.finish();
        set_pro(&mut m, start, None, 6, 32);
    }
    {
        let start = m.n_ops;
        let mut b = FuncBuilder::new(&mut m, f_loop, 0);
        let (s_i, s_acc, s_n, s_step, s_tmp) =
            (b.slot(TY_I64), b.slot(TY_I64), b.slot(TY_I64), b.slot(TY_I64), b.slot(TY_I64));
        let (hdr, done) = (b.new_block(), b.new_block());
        b.op(OP_PARAM, TY_I64, fd(6) | FLAG_REG_ONLY_D, s_n, 0, 0);
        b.op(OP_PARAM, TY_I64, 1 | fd(7) | FLAG_REG_ONLY_D, s_step, 0, 0);
        b.op(OP_CONST, TY_I64, fd(4) | FLAG_REG_ONLY_D, s_i, 0, 0);
        b.op(OP_CONST, TY_I64, fd(5) | FLAG_REG_ONLY_D, s_acc, 0, 0);
        b.place(hdr);
        b.op(OP_JMP_ULE, TY_I64, ca(6) | cb(4), done.0, s_n, s_i);
        b.op(OP_ARG, TY_I64, ca(7), 0, s_step, 0);
        b.op(OP_CALL, TY_I64, 0, 0, f_inner.0, 0);
        b.op(OP_RETVAL, TY_I64, FLAG_DEAD_D, s_tmp, 0, 0);
        b.op(OP_ADD, TY_I64, cb(5) | fd(5) | FLAG_REG_ONLY_D, s_acc, s_tmp, s_acc);
        b.op(OP_ADDI, TY_I64, ca(4) | fd(4) | FLAG_REG_ONLY_D, s_i, s_i, 1);
        b.br(hdr);
        b.place(done);
        b.op(OP_RETI, TY_I64, 3 | ca(5), 0, s_acc, 0);
        b.finish();
        set_pro(&mut m, start, None, 6, 32);
    }
    {
        let start = m.n_ops;
        let mut b = FuncBuilder::new(&mut m, f_pair1, 0);
        let (sx, sy, out) = (b.slot(TY_I64), b.slot(TY_I64), b.slot(TY_I64));
        b.op(OP_PARAM, TY_I64, fd(4) | FLAG_REG_ONLY_D, sx, 0, 0);
        b.op(OP_PARAM, TY_I64, 1 | fd(5) | FLAG_REG_ONLY_D, sy, 0, 0);
        let zero = b.konst_new(TY_I64, 0);
        b.call(f_inner, &[(TY_I64, zero)], Some(TY_I64));
        b.op(OP_ADD, TY_I64, ca(4) | cb(5) | FLAG_DEAD_D, out, sx, sy);
        b.op(OP_RETI, TY_I64, 2, 0, out, 0);
        b.finish();
        set_pro(&mut m, start, None, 5, 16);
    }
    {
        let start = m.n_ops;
        let mut b = FuncBuilder::new(&mut m, f_large, 0);
        let _big = b.slot_bytes(4096, 16);
        let (sx, r, out) = (b.slot(TY_I64), b.slot(TY_I64), b.slot(TY_I64));
        b.op(OP_PARAM, TY_I64, fd(4) | FLAG_REG_ONLY_D, sx, 0, 0);
        b.op(OP_ARG, TY_I64, ca(4), 0, sx, 0);
        b.op(OP_CALL, TY_I64, 0, 0, f_inner.0, 0);
        b.op(OP_RETVAL, TY_I64, FLAG_DEAD_D, r, 0, 0);
        b.op(OP_ADD, TY_I64, cb(4) | FLAG_DEAD_D, out, r, sx);
        b.op(OP_RETI, TY_I64, 3, 0, out, 0);
        b.finish();
        set_pro(&mut m, start, None, 7, 32);
    }
    {
        let mut b = FuncBuilder::new(&mut m, main, 0);
        let trap = b.new_block();
        let (k10, k20, k12, k5) = (b.konst_new(TY_I64, 10), b.konst_new(TY_I64, 20), b.konst_new(TY_I32, 12), b.konst_new(TY_I64, 5));
        let r_leaf3 = b.call(f_leaf3, &[(TY_I64, k10), (TY_I64, k20), (TY_I32, k12)], Some(TY_I64)).unwrap();
        let (dirty0, dirty1) = (b.konst_new(TY_I64, 0xABCD_0005), b.konst_new(TY_I64, 0x1234_0010));
        let r_narrow = b.call(f_narrow, &[(TY_I64, dirty0), (TY_I64, dirty1)], Some(TY_I32)).unwrap();
        let r_narrow64 = b.slot(TY_I64);
        b.op(OP_ZEXT, TY_I64, 2, r_narrow64, r_narrow, 0);
        let r_loop = b.call(f_loop, &[(TY_I64, k5), (TY_I64, k10)], Some(TY_I64)).unwrap();
        let r_pair1 = b.call(f_pair1, &[(TY_I64, k10), (TY_I64, k20)], Some(TY_I64)).unwrap();
        let r_large = b.call(f_large, &[(TY_I64, k20)], Some(TY_I64)).unwrap();
        let mut total = b.bin_new(OP_ADD, TY_I64, r_leaf3, r_narrow64);
        for v in [r_loop, r_pair1, r_large] {
            total = b.bin_new(OP_ADD, TY_I64, total, v);
        }
        eq_const(&mut b, TY_I64, total, 189, trap);
        write_ret(b, write, msg, 3, 0, Some(trap));
    }
    t.exec_both(&m, "x19_x22", "ok\n");
}

#[test]
fn cmp_and_jmp_imm12_all_conds_widths_and_cache_match_cpu_twin() {
    let t = Twin::new();
    let (ca, fd) = (pack_ca, pack_fd);
    let mut m = ModuleBuf::new(&t.ctx, Caps { ops: 1024, funcs: 4, blocks: 128 }).unwrap();
    let (write, msg) = (m.import("_write"), m.add_rodata(b"ok\n", 1));
    let main = m.declare_func();
    m.entry_func = main.0;

    {
        let main_start = m.n_ops;
        let mut b = FuncBuilder::new(&mut m, main, 0);
        let trap = b.new_block();
        let assert_icmp = |b: &mut FuncBuilder, code: u8, ty: u8, flags: u16, lhs: u32, imm: u32, expect: bool| {
            let c = b.slot(TY_I8);
            b.op(code, ty, 1 | flags | FLAG_DEAD_D, c, lhs, imm);
            if expect { b.jmp_z(c, trap); } else { b.jmp_nz(c, trap); }
        };
        let assert_jmp = |b: &mut FuncBuilder, code: u8, ty: u8, flags: u16, lhs: u32, imm: u32, expect: bool| {
            let ok = b.new_block();
            if expect { b.op(code, ty, 1 | flags, ok.0, lhs, imm); b.br(trap); }
            else { b.op(code, ty, 1 | flags, trap.0, lhs, imm); b.br(ok); }
            b.place(ok);
        };

        let s_neg5 = b.slot(TY_I8);
        b.op(OP_CONST, TY_I8, fd(1), s_neg5, 0xFB, 0);
        for (c, imm, exp) in [(OP_ICMP_EQ, 251, true), (OP_ICMP_NE, 0, true), (OP_ICMP_ULT, 10, false), (OP_ICMP_ULE, 251, true), (OP_ICMP_SLT, 0, true), (OP_ICMP_SLE, 10, true)] {
            assert_icmp(&mut b, c, TY_I8, ca(1), s_neg5, imm, exp);
        }
        for (c, imm, exp) in [(OP_JMP_EQ, 251, true), (OP_JMP_NE, 251, false), (OP_JMP_ULT, 252, true), (OP_JMP_ULE, 250, false), (OP_JMP_SLT, 0, true), (OP_JMP_SLE, 0, true)] {
            assert_jmp(&mut b, c, TY_I8, ca(1), s_neg5, imm, exp);
        }

        let s_neg200 = b.konst_new(TY_I16, (-200i16) as u16 as u64);
        for (c, imm, exp) in [(OP_ICMP_SLT, 0, true), (OP_ICMP_SLE, 4095, true), (OP_ICMP_ULT, 4095, false)] {
            assert_icmp(&mut b, c, TY_I16, 0, s_neg200, imm, exp);
        }
        assert_jmp(&mut b, OP_JMP_SLT, TY_I16, 0, s_neg200, 1, true);
        assert_jmp(&mut b, OP_JMP_ULE, TY_I16, 0, s_neg200, 4095, false);

        let (s_m1, s_4095) = (b.slot(TY_I32), b.slot(TY_I32));
        b.op(OP_CONST, TY_I32, fd(4) | FLAG_REG_ONLY_D, s_m1, 0xFFFF_FFFF, 0);
        assert_icmp(&mut b, OP_ICMP_SLT, TY_I32, ca(4), s_m1, 0, true);
        assert_icmp(&mut b, OP_ICMP_ULT, TY_I32, ca(4), s_m1, 4095, false);
        assert_jmp(&mut b, OP_JMP_SLE, TY_I32, ca(4), s_m1, 0, true);
        b.op(OP_CONST, TY_I32, fd(4) | FLAG_REG_ONLY_D, s_4095, 4095, 0);
        assert_icmp(&mut b, OP_ICMP_EQ, TY_I32, ca(4), s_4095, 4095, true);
        assert_icmp(&mut b, OP_ICMP_ULT, TY_I32, ca(4), s_4095, 4095, false);
        assert_icmp(&mut b, OP_ICMP_ULE, TY_I32, ca(4), s_4095, 4095, true);
        assert_jmp(&mut b, OP_JMP_EQ, TY_I32, ca(4), s_4095, 4095, true);

        let (s_i64_m1, s_i64_42, s_null) = (b.slot(TY_I64), b.slot(TY_I64), b.slot(TY_PTR));
        b.op(OP_CONST, TY_I64, fd(4) | FLAG_REG_ONLY_D, s_i64_m1, 0xFFFF_FFFF, 0xFFFF_FFFF);
        assert_icmp(&mut b, OP_ICMP_SLT, TY_I64, ca(4), s_i64_m1, 0, true);
        assert_icmp(&mut b, OP_ICMP_ULT, TY_I64, ca(4), s_i64_m1, 1, false);
        assert_jmp(&mut b, OP_JMP_SLT, TY_I64, ca(4), s_i64_m1, 100, true);
        b.op(OP_CONST, TY_I64, fd(4) | FLAG_REG_ONLY_D, s_i64_42, 42, 0);
        assert_jmp(&mut b, OP_JMP_EQ, TY_I64, ca(4), s_i64_42, 42, true);
        assert_jmp(&mut b, OP_JMP_SLE, TY_I64, ca(4), s_i64_42, 42, true);
        assert_jmp(&mut b, OP_JMP_SLT, TY_I64, ca(4), s_i64_42, 42, false);
        b.op(OP_CONST, TY_PTR, fd(4) | FLAG_REG_ONLY_D, s_null, 0, 0);
        assert_icmp(&mut b, OP_ICMP_EQ, TY_PTR, ca(4), s_null, 0, true);
        assert_icmp(&mut b, OP_ICMP_NE, TY_PTR, ca(4), s_null, 0, false);
        assert_jmp(&mut b, OP_JMP_EQ, TY_PTR, ca(4), s_null, 0, true);
        assert_jmp(&mut b, OP_JMP_ULT, TY_PTR, ca(4), s_null, 1, true);
        assert_jmp(&mut b, OP_JMP_ULE, TY_PTR, ca(4), s_null, 0, true);
        write_ret(b, write, msg, 3, 2, Some(trap));
        set_pro(&mut m, main_start, None, 5, 16);
    }
    t.exec_both(&m, "cmp_imm12", "ok\n");
}

fn check_idx_stencil_words(code: u8) {
    let sc = StencilCheck::new();
    let w = |ty, sub| sc.op_words(&Op { code, ty, flags: sub, d: 0, a: 0, b: 0 });
    assert_eq!((w(TY_I8, 0), w(TY_I8, 1), w(TY_I8, 3)), (4, 5, 5));
    assert_eq!((w(TY_I16, 0), w(TY_I16, 1), w(TY_I16, 2)), (4, 4, 5));
    assert_eq!((w(TY_I32, 0), w(TY_I32, 2), w(TY_I32, 3)), (4, 4, 5));
    assert_eq!((w(TY_F32, 0), w(TY_F32, 2), w(TY_F32, 4)), (4, 4, 5));
    assert_eq!((w(TY_I64, 0), w(TY_I64, 3), w(TY_I64, 4)), (4, 4, 5));
    assert_eq!((w(TY_F64, 0), w(TY_F64, 3), w(TY_F64, 4)), (4, 4, 5));
    assert_eq!((w(TY_PTR, 0), w(TY_PTR, 3), w(TY_PTR, 4)), (4, 4, 5));
}

#[test]
fn load_idx_all_types_scales_forwarding_and_cache_match_cpu_twin() {
    check_idx_stencil_words(OP_LOAD_IDX);
    let t = Twin::new();
    let (ca, cb, fd) = (pack_ca, pack_cb, pack_fd);
    let mut m = ModuleBuf::new(&t.ctx, Caps { ops: 1024, funcs: 4, blocks: 64 }).unwrap();
    let (write, msg) = (m.import("_write"), m.add_rodata(b"ok\n", 1));
    let main = m.declare_func();
    m.entry_func = main.0;

    {
        let main_start = m.n_ops;
        let mut b = FuncBuilder::new(&mut m, main, 0);
        let trap = b.new_block();
        let (arr, base) = (b.slot_bytes(64, 16), b.slot(TY_PTR));
        b.op(OP_FRAMEADDR, TY_PTR, fd(4), base, arr, 0);

        let v_u8 = b.konst_new(TY_I8, 0x5A);
        let v_u16 = b.konst_new(TY_I16, 0x1234);
        let v_u32 = b.konst_new(TY_I32, 0x1122_3344);
        let v_f32 = b.konst_new(TY_F32, 3.5f32.to_bits() as u64);
        let v_u64 = b.konst_new(TY_I64, 0xAA00_0000_0000_0007);
        let v_f64 = b.konst_new(TY_F64, 6.25f64.to_bits());
        for (ty, v, off) in [(TY_I8, v_u8, 3), (TY_I16, v_u16, 10), (TY_I32, v_u32, 16), (TY_F32, v_f32, 24), (TY_I64, v_u64, 32), (TY_F64, v_f64, 40), (TY_PTR, base, 48)] {
            b.store(ty, base, v, off);
        }

        let (idx, r_u8, idx5, r_u16) = (b.slot(TY_I64), b.slot(TY_I8), b.slot(TY_I64), b.slot(TY_I16));
        b.op(OP_CONST, TY_I64, fd(1) | FLAG_REG_ONLY_D, idx, 3, 0);
        b.op(OP_LOAD_IDX, TY_I8, ca(4) | cb(1) | fd(2) | FLAG_REG_ONLY_D, r_u8, base, idx);
        eq_imm(&mut b, TY_I8, ca(2), r_u8, 0x5A, trap);

        b.op(OP_CONST, TY_I64, FLAG_DEAD_D, idx5, 5, 0);
        b.op(OP_LOAD_IDX, TY_I16, 1 | ca(4), r_u16, base, idx5);
        eq_slot(&mut b, TY_I16, r_u16, v_u16, trap);

        let (idx4, r_u32, r_u32_p1) = (b.konst_new(TY_I64, 4), b.slot(TY_I32), b.slot(TY_I32));
        b.op(OP_LOAD_IDX, TY_I32, 2 | ca(4) | FLAG_DEAD_D, r_u32, base, idx4);
        b.op(OP_ADDI, TY_I32, 0, r_u32_p1, r_u32, 1);
        eq_const(&mut b, TY_I32, r_u32_p1, 0x1122_3345, trap);

        let (idx3, r_f32, c_f32) = (b.konst_new(TY_I64, 3), b.slot(TY_F32), b.slot(TY_I8));
        b.op(OP_LOAD_IDX, TY_F32, 3 | ca(4), r_f32, base, idx3);
        b.op(OP_FCMP_EQ, TY_F32, FLAG_DEAD_D, c_f32, r_f32, v_f32);
        b.jmp_z(c_f32, trap);

        let (idx2, tmp_p, r_u64) = (b.slot(TY_I64), b.slot(TY_PTR), b.slot(TY_I64));
        b.op(OP_CONST, TY_I64, fd(1) | FLAG_REG_ONLY_D, idx2, 2, 0);
        b.op(OP_FRAMEADDR, TY_PTR, FLAG_DEAD_D, tmp_p, arr, 0);
        b.op(OP_LOAD_IDX, TY_I64, 4 | cb(1), r_u64, tmp_p, idx2);
        eq_slot(&mut b, TY_I64, r_u64, v_u64, trap);

        let (idx5_f64, r_f64, c_f64) = (b.konst_new(TY_I64, 5), b.slot(TY_F64), b.slot(TY_I8));
        b.op(OP_LOAD_IDX, TY_F64, 3 | ca(4), r_f64, base, idx5_f64);
        b.op(OP_FCMP_EQ, TY_F64, FLAG_DEAD_D, c_f64, r_f64, v_f64);
        b.jmp_z(c_f64, trap);

        let (idx6, r_ptr) = (b.konst_new(TY_I64, 6), b.slot(TY_PTR));
        b.op(OP_LOAD_IDX, TY_PTR, 3 | ca(4), r_ptr, base, idx6);
        eq_slot(&mut b, TY_I64, r_ptr, base, trap);
        write_ret(b, write, msg, 3, 2, Some(trap));
        set_pro(&mut m, main_start, None, 5, 16);
    }
    t.exec_both(&m, "load_idx", "ok\n");
}

#[test]
fn store_idx_all_types_scales_forwarding_and_cache_match_cpu_twin() {
    check_idx_stencil_words(OP_STORE_IDX);
    let t = Twin::new();
    let (ca, cb, fd) = (pack_ca, pack_cb, pack_fd);
    let mut m = ModuleBuf::new(&t.ctx, Caps { ops: 1024, funcs: 4, blocks: 64 }).unwrap();
    let (write, msg) = (m.import("_write"), m.add_rodata(b"ok\n", 1));
    let main = m.declare_func();
    m.entry_func = main.0;

    {
        let main_start = m.n_ops;
        let mut b = FuncBuilder::new(&mut m, main, 0);
        let trap = b.new_block();
        let (arr, base) = (b.slot_bytes(64, 16), b.slot(TY_PTR));
        b.op(OP_FRAMEADDR, TY_PTR, fd(4), base, arr, 0);

        let (v_u8, v_u16, v_u32, v_u64, tmp_p) =
            (b.slot(TY_I8), b.slot(TY_I16), b.slot(TY_I32), b.slot(TY_I64), b.slot(TY_PTR));
        let (idx2, idx3, idx4, idx5, idx6) =
            (b.konst_new(TY_I64, 2), b.konst_new(TY_I64, 3), b.konst_new(TY_I64, 4), b.konst_new(TY_I64, 5), b.konst_new(TY_I64, 6));
        b.op(OP_CONST, TY_I8, fd(1) | FLAG_REG_ONLY_D, v_u8, 0x5A, 0);
        b.op(OP_STORE_IDX, TY_I8, cb(4) | ca(1), base, v_u8, idx3);
        b.op(OP_CONST, TY_I16, fd(1), v_u16, 0x1234, 0);
        b.op(OP_STORE_IDX, TY_I16, 1 | cb(4) | ca(1), base, v_u16, idx5);
        b.op(OP_CONST, TY_I32, fd(1), v_u32, 0x1122_3344, 0);
        b.op(OP_FRAMEADDR, TY_PTR, FLAG_DEAD_D, tmp_p, arr, 0);
        b.op(OP_STORE_IDX, TY_I32, 2 | ca(1), tmp_p, v_u32, idx4);
        let v_f32 = b.konst_new(TY_F32, 3.5f32.to_bits() as u64);
        b.op(OP_STORE_IDX, TY_F32, 3 | cb(4), base, v_f32, idx3);
        b.op(OP_CONST, TY_I64, fd(1), v_u64, 0x0000_0007, 0xAA00_0000);
        b.op(OP_STORE_IDX, TY_I64, 4 | cb(4) | ca(1), base, v_u64, idx2);
        let v_f64 = b.konst_new(TY_F64, 6.25f64.to_bits());
        b.op(OP_STORE_IDX, TY_F64, 3 | cb(4), base, v_f64, idx5);
        b.op(OP_STORE_IDX, TY_PTR, 3 | cb(4) | ca(4), base, base, idx6);

        let r_u8 = b.slot(TY_I8);
        b.load(TY_I8, r_u8, base, 3);
        eq_imm(&mut b, TY_I8, 0, r_u8, 0x5A, trap);
        for (ty, off, want) in [(TY_I16, 10, v_u16), (TY_I32, 16, v_u32), (TY_I64, 32, v_u64)] {
            let r = b.slot(ty);
            b.load(ty, r, base, off);
            eq_slot(&mut b, ty, r, want, trap);
        }
        for (ty, off, want) in [(TY_F32, 24, v_f32), (TY_F64, 40, v_f64)] {
            let (r, c) = (b.slot(ty), b.slot(TY_I8));
            b.load(ty, r, base, off);
            b.op(OP_FCMP_EQ, ty, FLAG_DEAD_D, c, r, want);
            b.jmp_z(c, trap);
        }
        let r_ptr = b.slot(TY_PTR);
        b.load(TY_PTR, r_ptr, base, 48);
        eq_slot(&mut b, TY_I64, r_ptr, base, trap);
        write_ret(b, write, msg, 3, 2, Some(trap));
        set_pro(&mut m, main_start, None, 5, 16);
    }
    t.exec_both(&m, "store_idx", "ok\n");
}

#[test]
fn direct_reg_1w_ops_shrink_text_execute_and_match_cpu_twin() {
    let t = Twin::new();
    let (ca, cb, fd) = (pack_ca, pack_cb, pack_fd);
    let build_leaf = |m: &mut ModuleBuf, f: FuncId| {
        let start = m.n_ops;
        let mut b = FuncBuilder::new(m, f, 0);
        let (p0, p1, tmp) = (b.slot(TY_I64), b.slot(TY_I64), b.slot(TY_I64));
        b.op(OP_PARAM, TY_I64, fd(1) | FLAG_REG_ONLY_D, p0, 0, 0);
        b.op(OP_PARAM, TY_I64, 1 | fd(2) | FLAG_REG_ONLY_D, p1, 0, 0);
        b.op(OP_COPY, TY_I64, ca(1) | fd(1) | FLAG_REG_ONLY_D, p0, p0, 0);
        b.op(OP_COPY, TY_I64, ca(1) | fd(3) | FLAG_REG_ONLY_D, tmp, p0, 0);
        b.op(OP_ADD, TY_I64, ca(3) | cb(2) | fd(3) | FLAG_REG_ONLY_D, tmp, tmp, p1);
        b.op(OP_ADDI, TY_I64, ca(3) | fd(3) | FLAG_REG_ONLY_D, tmp, tmp, 5);
        b.op(OP_SHLI, TY_I64, ca(3) | fd(3) | FLAG_REG_ONLY_D, tmp, tmp, 1);
        b.op(OP_RETI, TY_I64, 1 | ca(3), 0, tmp, 0);
        b.finish();
        set_pro(m, start, None, 4, 0);
    };
    {
        let mut ms = ModuleBuf::new(&t.ctx, Caps { ops: 64, funcs: 2, blocks: 4 }).unwrap();
        let f = ms.declare_func();
        ms.entry_func = f.0;
        build_leaf(&mut ms, f);
        t.exact_words(&ms, "direct_leaf", 8);
    }

    let mut m = ModuleBuf::new(&t.ctx, Caps { ops: 1024, funcs: 8, blocks: 96 }).unwrap();
    let (write, msg) = (m.import("_write"), m.add_rodata(b"ok\n", 1));
    let (f_leaf, main) = (m.declare_func(), m.declare_func());
    m.entry_func = main.0;
    build_leaf(&mut m, f_leaf);

    {
        let main_start = m.n_ops;
        let mut b = FuncBuilder::new(&mut m, main, 0);
        let trap = b.new_block();

        let (k10, k6) = (b.konst_new(TY_I64, 10), b.konst_new(TY_I64, 6));
        let got42 = b.call(f_leaf, &[(TY_I64, k10), (TY_I64, k6)], Some(TY_I64)).unwrap();
        eq_imm(&mut b, TY_I64, 0, got42, 42, trap);

        let (r1, r2, r3, r4, r5) =
            (b.slot(TY_I64), b.slot(TY_I64), b.slot(TY_I64), b.slot(TY_I64), b.slot(TY_I64));
        b.op(OP_CONST, TY_I64, fd(1) | FLAG_REG_ONLY_D, r1, 100, 0);
        b.op(OP_CONST, TY_I64, fd(2) | FLAG_REG_ONLY_D, r2, 37, 0);
        b.op(OP_SUB, TY_I64, ca(1) | cb(2) | fd(3) | FLAG_REG_ONLY_D, r3, r1, r2);
        b.op(OP_MUL, TY_I64, ca(3) | cb(2) | fd(4) | FLAG_REG_ONLY_D, r4, r3, r2);
        b.op(OP_AND, TY_I64, ca(4) | cb(3) | fd(5) | FLAG_REG_ONLY_D, r5, r4, r3);
        b.op(OP_OR, TY_I64, ca(5) | cb(2) | fd(5) | FLAG_REG_ONLY_D, r5, r5, r2);
        b.op(OP_XOR, TY_I64, ca(5) | cb(1) | fd(5) | FLAG_REG_ONLY_D, r5, r5, r1);
        b.op(OP_SUBI, TY_I64, ca(5) | fd(5) | FLAG_REG_ONLY_D, r5, r5, 11);
        b.op(OP_ADDI, TY_I64, ca(5) | fd(5) | FLAG_REG_ONLY_D, r5, r5, 16);
        b.op(OP_CONST, TY_I64, fd(1) | FLAG_REG_ONLY_D, r1, 2, 0);
        b.op(OP_CONST, TY_I64, fd(2) | FLAG_REG_ONLY_D, r2, 3, 0);
        b.op(OP_SHL, TY_I64, ca(5) | cb(1) | fd(5) | FLAG_REG_ONLY_D, r5, r5, r1);
        b.op(OP_LSHR, TY_I64, ca(5) | cb(2) | fd(5) | FLAG_REG_ONLY_D, r5, r5, r2);
        for op in [OP_SHLI, OP_LSHRI, OP_ASHRI] {
            b.op(op, TY_I64, ca(5) | fd(5) | FLAG_REG_ONLY_D, r5, r5, 0);
        }
        eq_imm(&mut b, TY_I64, ca(5), r5, 48, trap);

        b.op(OP_CONST, TY_I64, fd(1) | FLAG_REG_ONLY_D, r1, (-16i64) as u32, ((-16i64) >> 32) as u32);
        b.op(OP_CONST, TY_I64, fd(2) | FLAG_REG_ONLY_D, r2, 2, 0);
        b.op(OP_ASHR, TY_I64, ca(1) | cb(2) | fd(3) | FLAG_REG_ONLY_D, r3, r1, r2);
        jmp_ok(&mut b, OP_JMP_SLT, TY_I64, 1 | ca(3), r3, 0, trap);
        b.op(OP_ASHRI, TY_I64, ca(3) | fd(4) | FLAG_REG_ONLY_D, r4, r3, 63);
        b.op(OP_SHLI, TY_I64, ca(4) | fd(5) | FLAG_REG_ONLY_D, r5, r4, 63);
        b.op(OP_LSHRI, TY_I64, ca(5) | fd(5) | FLAG_REG_ONLY_D, r5, r5, 63);
        eq_imm(&mut b, TY_I64, ca(5), r5, 1, trap);
        jmp_ok(&mut b, OP_JMP_SLE, TY_I64, ca(4) | cb(5), r4, r5, trap);

        let (w1, w2, w3) = (b.slot(TY_I32), b.slot(TY_I32), b.slot(TY_I32));
        b.op(OP_CONST, TY_I32, fd(1) | FLAG_REG_ONLY_D, w1, (-32i32) as u32, 0);
        b.op(OP_CONST, TY_I32, fd(2) | FLAG_REG_ONLY_D, w2, 3, 0);
        b.op(OP_ASHR, TY_I32, ca(1) | cb(2) | fd(3) | FLAG_REG_ONLY_D, w3, w1, w2);
        b.op(OP_COPY, TY_I32, ca(3) | fd(3) | FLAG_REG_ONLY_D, w3, w3, 0);
        b.op(OP_COPY, TY_I32, ca(3) | fd(4) | FLAG_REG_ONLY_D, w1, w3, 0);
        jmp_ok(&mut b, OP_JMP_SLT, TY_I32, ca(4) | cb(2), w1, w2, trap);
        b.op(OP_ASHRI, TY_I32, ca(4) | fd(4) | FLAG_REG_ONLY_D, w1, w1, 31);
        b.op(OP_SHLI, TY_I32, ca(4) | fd(5) | FLAG_REG_ONLY_D, w2, w1, 31);
        b.op(OP_LSHRI, TY_I32, ca(5) | fd(5) | FLAG_REG_ONLY_D, w2, w2, 31);
        b.op(OP_ADDI, TY_I32, ca(5) | fd(5) | FLAG_REG_ONLY_D, w2, w2, 41);
        b.op(OP_SUBI, TY_I32, ca(5) | fd(5) | FLAG_REG_ONLY_D, w2, w2, 2);
        eq_imm(&mut b, TY_I32, ca(5), w2, 40, trap);

        let (buf, p_buf, p_off, idx) = (b.slot_bytes(64, 16), b.slot(TY_PTR), b.slot(TY_PTR), b.slot(TY_I64));
        b.op(OP_FRAMEADDR, TY_PTR, fd(4) | FLAG_REG_ONLY_D, p_buf, buf, 0);
        let (s_u8, s_u16, s_u32, s_u64) = (b.slot(TY_I8), b.slot(TY_I16), b.slot(TY_I32), b.slot(TY_I64));
        b.op(OP_CONST, TY_I8, fd(1) | FLAG_REG_ONLY_D, s_u8, 0xAB, 0);
        b.op(OP_STORE, TY_I8, cb(4) | ca(1), p_buf, s_u8, 3);
        b.op(OP_CONST, TY_I16, fd(1) | FLAG_REG_ONLY_D, s_u16, 0xBEEF, 0);
        b.op(OP_STORE, TY_I16, cb(4) | ca(1), p_buf, s_u16, 6);
        b.op(OP_CONST, TY_I32, fd(1) | FLAG_REG_ONLY_D, s_u32, 0x1234_5678, 0);
        b.op(OP_STORE, TY_I32, cb(4) | ca(1), p_buf, s_u32, 12);
        b.op(OP_CONST, TY_I64, fd(1) | FLAG_REG_ONLY_D, s_u64, 0xCAFE_BABE, 0x0000_0007);
        b.op(OP_STORE, TY_I64, cb(4) | ca(1), p_buf, s_u64, 24);
        b.op(OP_STORE, TY_PTR, cb(4) | ca(4), p_buf, p_buf, 32);

        let (l_u8, l_u16, l_u32, l_u64, l_ptr) =
            (b.slot(TY_I8), b.slot(TY_I16), b.slot(TY_I32), b.slot(TY_I64), b.slot(TY_PTR));
        b.op(OP_LOAD, TY_I8, ca(4) | fd(1) | FLAG_REG_ONLY_D, l_u8, p_buf, 3);
        eq_imm(&mut b, TY_I8, ca(1), l_u8, 0xAB, trap);
        b.op(OP_CONST, TY_I64, fd(2) | FLAG_REG_ONLY_D, idx, 3, 0);
        b.op(OP_LOAD_IDX, TY_I16, 1 | ca(4) | cb(2) | fd(1) | FLAG_REG_ONLY_D, l_u16, p_buf, idx);
        b.op(OP_CONST, TY_I16, fd(3) | FLAG_REG_ONLY_D, s_u16, 0xBEEF, 0);
        jmp_ok(&mut b, OP_JMP_EQ, TY_I16, ca(1) | cb(3), l_u16, s_u16, trap);
        b.op(OP_LOAD_IDX, TY_I32, 2 | ca(4) | cb(2) | fd(1) | FLAG_REG_ONLY_D, l_u32, p_buf, idx);
        b.op(OP_CONST, TY_I32, fd(3) | FLAG_REG_ONLY_D, s_u32, 0x1234_5678, 0);
        jmp_ok(&mut b, OP_JMP_EQ, TY_I32, ca(1) | cb(3), l_u32, s_u32, trap);
        b.op(OP_PTRIDX, TY_I64, 3 | ca(4) | cb(2) | fd(5) | FLAG_REG_ONLY_D, p_off, p_buf, idx);
        b.op(OP_LOAD, TY_I64, ca(5) | fd(1) | FLAG_REG_ONLY_D, l_u64, p_off, 0);
        b.op(OP_CONST, TY_I64, fd(3) | FLAG_REG_ONLY_D, s_u64, 0xCAFE_BABE, 0x0000_0007);
        jmp_ok(&mut b, OP_JMP_EQ, TY_I64, ca(1) | cb(3), l_u64, s_u64, trap);
        b.op(OP_CONST, TY_I64, fd(2) | FLAG_REG_ONLY_D, idx, 32, 0);
        b.op(OP_LOAD_IDX, TY_PTR, ca(4) | cb(2) | fd(1) | FLAG_REG_ONLY_D, l_ptr, p_buf, idx);
        jmp_ok(&mut b, OP_JMP_NE, TY_PTR, 1 | ca(1), l_ptr, 0, trap);
        jmp_ok(&mut b, OP_JMP_EQ, TY_I64, ca(1) | cb(4), l_ptr, p_buf, trap);

        // Guards: `op_prod_kind == 0`, `can_skip_store == false` before direct-reg, narrow signed `OP_JMP_SLT`.
        let g_slot = b.konst_new(TY_I64, 77);
        let _poison_x0 = b.konst_new(TY_I64, 999);
        b.op(OP_CONST, TY_I64, fd(1) | FLAG_REG_ONLY_D, r1, 10, 0);
        b.op(OP_CONST, TY_I64, fd(2) | FLAG_REG_ONLY_D, r2, 20, 0);
        b.op(OP_ADD, TY_I64, ca(1) | cb(2) | fd(3) | FLAG_REG_ONLY_D, g_slot, r1, r2);
        let g_read = b.slot(TY_I64);
        b.op(OP_ADDI, TY_I64, 0, g_read, g_slot, 1);
        eq_imm(&mut b, TY_I64, 0, g_read, 78, trap);

        let g2 = b.konst_new(TY_I64, 555);
        b.op(OP_CONST, TY_I64, FLAG_DEAD_D, g2, 123, 0);
        b.op(OP_STORE, TY_I64, cb(4) | ca(1), p_buf, g2, 40);
        let g2_read = b.slot(TY_I64);
        b.op(OP_ADDI, TY_I64, 0, g2_read, g2, 0);
        eq_imm(&mut b, TY_I64, 0, g2_read, 123, trap);

        let neg_i8 = b.konst_new(TY_I8, 0xFF);
        jmp_ok(&mut b, OP_JMP_SLT, TY_I8, 1 | ca(1), neg_i8, 0, trap);
        write_ret(b, write, msg, 3, 2, Some(trap));
        set_pro(&mut m, main_start, None, 5, 16);
    }
    t.exec_both(&m, "direct_reg", "ok\n");
}

#[test]
fn direct_reg_casts_unary_icmp_ovf_execute_and_match_cpu_twin() {
    let t = Twin::new();
    let (ca, cb) = (pack_ca, pack_cb);
    exact_leaf(&t, "direct_w26", 16, (None, 4, 0), |b| {
        let (p0, s2, s3, s1, ovf) =
            (b.slot(TY_I8), b.slot(TY_I64), b.slot(TY_I64), b.slot(TY_I8), b.slot_bytes(16, 8));
        b.op(OP_PARAM, TY_I8, ro(1), p0, 0, 0);
        b.op(OP_ZEXT, TY_I64, ca(1) | ro(2), s2, p0, 0);
        b.op(OP_SEXT, TY_I64, ca(1) | ro(3), s3, p0, 0);
        b.op(OP_TRUNC, TY_I16, 3 | ca(2) | ro(2), s2, s2, 0);
        b.op(OP_TRUNC, TY_I64, 3 | ca(3) | ro(3), s3, s3, 0);
        for op in [OP_NEG, OP_NOT] {
            b.op(op, TY_I64, ca(3) | ro(3), s3, s3, 0);
        }
        for (op, imm) in [(OP_ANDI, 0xFFu32), (OP_ORI, 0x8000), (OP_ORI, 0)] {
            b.op(op, TY_I64, ca(3) | ro(3), s3, s3, imm);
        }
        b.op(OP_ICMP_EQ, TY_I64, 1 | ca(3) | ro(1), s1, s3, 0);
        b.op(OP_ADDOVF_U, TY_I64, ca(2) | cb(3), ovf, s2, s3);
        b.op(OP_RETI, TY_I8, 1 | ca(1), 0, s1, 0);
    });

    let mut m = ModuleBuf::new(&t.ctx, Caps { ops: 1024, funcs: 4, blocks: 128 }).unwrap();
    let (write, msg) = (m.import("_write"), m.add_rodata(b"ok\n", 1));
    let main = m.declare_func();
    m.entry_func = main.0;

    {
        let main_start = m.n_ops;
        let mut b = FuncBuilder::new(&mut m, main, 0);
        let trap = b.new_block();
        let (s8, s16, s32, s64, s64_b, s32_b, sb) = (
            b.slot(TY_I8),
            b.slot(TY_I16),
            b.slot(TY_I32),
            b.slot(TY_I64),
            b.slot(TY_I64),
            b.slot(TY_I32),
            b.slot(TY_I8),
        );

        // A. Casts (`OP_ZEXT`/`OP_SEXT`/`OP_TRUNC`).
        ro_k(&mut b, TY_I64, 1, s64, 0xABCD_0000_1234_FE80);
        b.op(OP_TRUNC, TY_I8, 3 | ca(1) | ro(2), s8, s64, 0);
        eq_imm(&mut b, TY_I8, ca(2), s8, 0x80, trap);
        b.op(OP_ZEXT, TY_I64, ca(2) | ro(3), s64_b, s8, 0);
        eq_imm(&mut b, TY_I64, ca(3), s64_b, 128, trap);
        b.op(OP_SEXT, TY_I32, ca(2) | ro(3), s32, s8, 0);
        b.op(OP_ADDI, TY_I32, ca(3) | ro(3), s32, s32, 128);
        eq_imm(&mut b, TY_I32, ca(3), s32, 0, trap);
        b.op(OP_SEXT, TY_I64, ca(2) | ro(3), s64_b, s8, 0);
        b.op(OP_ADDI, TY_I64, ca(3) | ro(3), s64_b, s64_b, 128);
        eq_imm(&mut b, TY_I64, ca(3), s64_b, 0, trap);
        b.op(OP_TRUNC, TY_I16, 3 | ca(1) | ro(2), s16, s64, 0);
        b.op(OP_ZEXT, TY_I32, 1 | ca(2) | ro(3), s32, s16, 0);
        b.op(OP_SEXT, TY_I64, 1 | ca(2) | ro(4), s64_b, s16, 0);
        b.op(OP_ADDI, TY_I64, ca(4) | ro(4), s64_b, s64_b, 384);
        eq_imm(&mut b, TY_I64, ca(4), s64_b, 0, trap);
        b.op(OP_TRUNC, TY_I32, 3 | ca(1) | ro(2), s32, s64, 0);
        b.op(OP_ZEXT, TY_I64, 2 | ca(2) | ro(3), s64_b, s32, 0);
        b.op(OP_LSHRI, TY_I64, ca(3) | ro(3), s64_b, s64_b, 32);
        eq_imm(&mut b, TY_I64, ca(3), s64_b, 0, trap);
        ro_k(&mut b, TY_I32, 2, s32, (-7i32) as u32 as u64);
        b.op(OP_SEXT, TY_I64, 2 | ca(2) | ro(3), s64_b, s32, 0);
        b.op(OP_TRUNC, TY_I64, 3 | ca(3) | ro(3), s64_b, s64_b, 0);
        b.op(OP_ADDI, TY_I64, ca(3) | ro(3), s64_b, s64_b, 7);
        eq_imm(&mut b, TY_I64, ca(3), s64_b, 0, trap);

        // B. Unary `OP_NEG`/`OP_NOT` + `OP_ANDI`/`OP_ORI`.
        ro_k(&mut b, TY_I32, 1, s32, 42);
        b.op(OP_NEG, TY_I32, ca(1) | ro(2), s32_b, s32, 0);
        b.op(OP_NOT, TY_I32, ca(2) | ro(2), s32_b, s32_b, 0);
        b.op(OP_ORI, TY_I32, ca(2) | ro(2), s32_b, s32_b, 0x8000);
        b.op(OP_ANDI, TY_I32, ca(2) | ro(3), s32, s32_b, 0x8000);
        b.op(OP_LSHRI, TY_I32, ca(3) | ro(3), s32, s32, 15);
        eq_imm(&mut b, TY_I32, ca(3), s32, 1, trap);
        b.op(OP_ANDI, TY_I32, ca(2) | ro(3), s32, s32_b, 0xFF);
        b.op(OP_ORI, TY_I32, ca(3) | ro(3), s32, s32, 0);
        b.op(OP_ANDI, TY_I32, ca(3) | ro(4), s32_b, s32, 5);
        eq_imm(&mut b, TY_I32, ca(4), s32_b, 1, trap);
        b.op(OP_ANDI, TY_I32, ca(3) | ro(3), s32, s32, 0);
        eq_imm(&mut b, TY_I32, ca(3), s32, 0, trap);

        ro_k(&mut b, TY_I64, 1, s64, 100);
        b.op(OP_NEG, TY_I64, ca(1) | ro(2), s64_b, s64, 0);
        b.op(OP_NOT, TY_I64, ca(2) | ro(2), s64_b, s64_b, 0);
        b.op(OP_ORI, TY_I64, ca(2) | ro(2), s64_b, s64_b, 0x8000);
        b.op(OP_ANDI, TY_I64, ca(2) | ro(2), s64_b, s64_b, 0x7F);
        eq_imm(&mut b, TY_I64, ca(2), s64_b, 99, trap);

        // C. 2w direct-reg `OP_ICMP_EQ..=OP_ICMP_SLE`.
        ro_k(&mut b, TY_I64, 1, s64, (-5i64) as u64);
        ro_k(&mut b, TY_I64, 2, s64_b, 3);
        for (code, flags, a, rhs, want) in [
            (OP_ICMP_EQ, ca(1) | cb(2), s64, s64_b, 0u32),
            (OP_ICMP_NE, ca(1) | cb(2), s64, s64_b, 1),
            (OP_ICMP_ULT, ca(1) | cb(2), s64, s64_b, 0),
            (OP_ICMP_ULE, ca(2) | cb(2), s64_b, s64_b, 1),
            (OP_ICMP_SLT, ca(1) | cb(2), s64, s64_b, 1),
            (OP_ICMP_SLE, ca(1) | cb(2), s64, s64_b, 1),
            (OP_ICMP_SLT, 1 | ca(1), s64, 0, 1),
            (OP_ICMP_EQ, 1 | ca(2), s64_b, 3, 1),
            (OP_ICMP_ULT, 1 | ca(2), s64_b, 4, 1),
            (OP_ICMP_ULE, 1 | ca(2), s64_b, 2, 0),
            (OP_ICMP_SLE, 1 | ca(2), s64_b, 3, 1),
        ] {
            b.op(code, TY_I64, flags | ro(4), sb, a, rhs);
            eq_imm(&mut b, TY_I8, ca(4), sb, want, trap);
        }

        // D. 4w direct-reg checked overflow (`TY_I32` & `TY_I64`).
        let (ovf32, ovf64, p_ovf32, p_ovf64) = (b.slot_bytes(8, 4), b.slot_bytes(16, 8), b.slot(TY_PTR), b.slot(TY_PTR));
        b.op(OP_FRAMEADDR, TY_PTR, ro(4), p_ovf32, ovf32, 0);
        b.op(OP_FRAMEADDR, TY_PTR, ro(5), p_ovf64, ovf64, 0);
        for (op, va, vb, exp_v, exp_ov) in [
            (OP_ADDOVF_U, u32::MAX - 1, 1u32, None, 0u32),
            (OP_ADDOVF_U, u32::MAX, 1, Some(0u32), 1),
            (OP_SUBOVF_U, 5, 3, Some(2), 0),
            (OP_SUBOVF_U, 3, 5, None, 1),
        ] {
            ro_k(&mut b, TY_I32, 1, s32, va as u64);
            ro_k(&mut b, TY_I32, 2, s32_b, vb as u64);
            b.op(op, TY_I32, ca(1) | cb(2), ovf32, s32, s32_b);
            b.op(OP_LOAD, TY_I8, ca(4) | ro(1), sb, p_ovf32, 4);
            eq_imm(&mut b, TY_I8, ca(1), sb, exp_ov, trap);
            if let Some(ev) = exp_v {
                b.op(OP_LOAD, TY_I32, ca(4) | ro(3), s32, p_ovf32, 0);
                eq_imm(&mut b, TY_I32, ca(3), s32, ev, trap);
            }
        }
        for (op, va, vb, exp_v, exp_ov) in [
            (OP_ADDOVF_S, i64::MAX as u64, 1u64, None, 1u32),
            (OP_SUBOVF_S, i64::MIN as u64, 1, None, 1),
            (OP_ADDOVF_S, 10, (-3i64) as u64, Some(7u32), 0),
        ] {
            ro_k(&mut b, TY_I64, 1, s64, va);
            ro_k(&mut b, TY_I64, 2, s64_b, vb);
            b.op(op, TY_I64, ca(1) | cb(2), ovf64, s64, s64_b);
            b.op(OP_LOAD, TY_I8, ca(5) | ro(3), sb, p_ovf64, 8);
            eq_imm(&mut b, TY_I8, ca(3), sb, exp_ov, trap);
            if let Some(ev) = exp_v {
                b.op(OP_LOAD, TY_I64, ca(5) | ro(1), s64, p_ovf64, 0);
                eq_imm(&mut b, TY_I64, ca(1), s64, ev, trap);
            }
        }

        // E. Guard: `OP_CONST | FLAG_DEAD_D` immediately before direct-reg `OP_ADDOVF_U` must keep its store.
        let (g_keep, g_rd) = (b.konst_new(TY_I64, 999), b.slot(TY_I64));
        b.op(OP_CONST, TY_I64, FLAG_DEAD_D, g_keep, 55, 0);
        b.op(OP_ADDOVF_U, TY_I64, ca(3) | cb(2), ovf64, g_keep, s64_b);
        b.op(OP_ADDI, TY_I64, 0, g_rd, g_keep, 0);
        eq_imm(&mut b, TY_I64, 0, g_rd, 55, trap);
        write_ret(b, write, msg, 3, 2, Some(trap));
        set_pro(&mut m, main_start, None, 5, 16);
    }
    t.exec_both(&m, "direct_w26", "ok\n");
}

#[test]
fn br_ovf_scalar_adds_subs_execute_and_match_cpu_twin() {
    let t = Twin::new();
    let (ca, cb, fd) = (pack_ca, pack_cb, pack_fd);
    exact_leaf(&t, "br_ovf_leaf", 6, (None, 4, 0), |b| {
        let (p0, ovf_blk) = (b.slot(TY_I64), b.new_block());
        b.op(OP_PARAM, TY_I64, ro(1), p0, 0, 0);
        b.op(OP_ADDOVF_U, TY_I64, 3 | ca(1) | ro(1), p0, p0, 1);
        b.op(OP_BR_OVF, TY_I8, 0, 0, 0, ovf_blk.0);
        b.op(OP_RETI, TY_I64, 1 | ca(1), 0, p0, 0);
        b.place(ovf_blk);
        b.trap();
    });

    let mut m = ModuleBuf::new(&t.ctx, Caps { ops: 1024, funcs: 4, blocks: 128 }).unwrap();
    let (write, msg) = (m.import("_write"), m.add_rodata(b"ok\n", 1));
    let main = m.declare_func();
    m.entry_func = main.0;

    {
        let main_start = m.n_ops;
        let mut b = FuncBuilder::new(&mut m, main, 0);
        let trap = b.new_block();
        let (s32, s32_b, s64, s64_b, s_i, s_sum) =
            (b.slot(TY_I32), b.slot(TY_I32), b.slot(TY_I64), b.slot(TY_I64), b.slot(TY_I64), b.slot(TY_I64));
        let check_br = |b: &mut FuncBuilder, sub: u16, taken: bool| {
            if taken {
                let ok = b.new_block();
                b.op(OP_BR_OVF, TY_I8, sub, 0, 0, ok.0);
                b.br(trap);
                b.place(ok);
            } else {
                b.op(OP_BR_OVF, TY_I8, sub, 0, 0, trap.0);
            }
        };

        let (hdr, done) = (b.new_block(), b.new_block());
        ro_k(&mut b, TY_I64, 4, s_i, 0);
        ro_k(&mut b, TY_I64, 5, s_sum, 0);
        b.place(hdr);
        b.op(OP_JMP_EQ, TY_I64, 1 | ca(4), done.0, s_i, 10);
        b.op(OP_ADDOVF_U, TY_I64, 2 | ca(5) | cb(4) | ro(5), s_sum, s_sum, s_i);
        b.op(OP_BR_OVF, TY_I8, 0, 0, 0, trap.0);
        b.op(OP_ADDOVF_U, TY_I64, 3 | ca(4) | ro(4), s_i, s_i, 1);
        b.op(OP_BR_OVF, TY_I8, 0, 0, 0, trap.0);
        b.br(hdr);
        b.place(done);
        eq_imm(&mut b, TY_I64, ca(5), s_sum, 45, trap);

        // `TY_I32` non-overflow + overflow boundaries.
        ro_k(&mut b, TY_I32, 2, s32_b, 1);
        for (init, op, use_reg, br_sub, taken) in [
            (u32::MAX - 1, OP_ADDOVF_U, false, 0u16, false),
            (u32::MAX, OP_ADDOVF_U, false, 0, true),
            (1, OP_SUBOVF_U, false, 1, false),
            (0, OP_SUBOVF_U, true, 1, true),
            ((-1i32) as u32, OP_ADDOVF_S, false, 2, false),
            (i32::MAX as u32, OP_ADDOVF_S, false, 2, true),
            (0, OP_SUBOVF_S, false, 2, false),
            (i32::MIN as u32, OP_SUBOVF_S, false, 2, true),
        ] {
            ro_k(&mut b, TY_I32, 1, s32, init as u64);
            let (fl, rhs) = if use_reg { (2 | ca(1) | cb(2) | ro(1), s32_b) } else { (3 | ca(1) | ro(1), 1) };
            b.op(op, TY_I32, fl, s32, s32, rhs);
            check_br(&mut b, br_sub, taken);
        }

        // `TY_I64` all 4 overflow boundaries.
        ro_k(&mut b, TY_I64, 2, s64_b, 1);
        for (init, op, use_reg, br_sub) in [
            (u64::MAX, OP_ADDOVF_U, false, 0u16),
            (0u64, OP_SUBOVF_U, true, 1),
            (i64::MAX as u64, OP_ADDOVF_S, false, 2),
            (i64::MIN as u64, OP_SUBOVF_S, false, 2),
        ] {
            ro_k(&mut b, TY_I64, 1, s64, init);
            let (fl, rhs) = if use_reg { (2 | ca(1) | cb(2) | ro(1), s64_b) } else { (3 | ca(1) | ro(1), 1) };
            b.op(op, TY_I64, fl, s64, s64, rhs);
            check_br(&mut b, br_sub, true);
        }

        // Stencil `sub = 2` & `sub = 3` (`NZCV` preserved across `str` + `mov`).
        let (st_a, st_b, st_d) = (b.konst_new(TY_I64, u64::MAX - 5), b.konst_new(TY_I64, 5), b.slot(TY_I64));
        b.op(OP_ADDOVF_U, TY_I64, 2 | fd(1), st_d, st_a, st_b);
        check_br(&mut b, 0, false);
        b.op(OP_ADDOVF_U, TY_I64, 3, st_d, st_d, 1);
        check_br(&mut b, 0, true);
        let (st_neg, st_res) = (b.konst_new(TY_I64, (-5i64) as u64), b.slot(TY_I64));
        b.op(OP_ADDOVF_S, TY_I64, 3, st_res, st_neg, 10);
        check_br(&mut b, 2, false);
        eq_imm(&mut b, TY_I64, 0, st_res, 5, trap);
        write_ret(b, write, msg, 3, 2, Some(trap));
        set_pro(&mut m, main_start, None, 5, 16);
    }
    t.exec_both(&m, "br_ovf", "ok\n");
}

#[test]
fn callee_saved_x19_x26_and_x15_ptridx_execute_and_match_cpu_twin() {
    let t = Twin::new();
    exact_leaf(&t, "w28_ptridx", 18, (Some(TY_PTR), 6, 64), |b| {
        let (p0, p1, out) = (b.slot(TY_PTR), b.slot(TY_I64), b.slot(TY_PTR));
        b.op(OP_PARAM, TY_PTR, ro(13), p0, 0, 0);
        b.op(OP_PARAM, TY_I64, 1 | ro(9), p1, 0, 0);
        b.op(OP_PTRIDX, TY_I64, 3 | pack_ca(13) | pack_cb(9) | ro(12), out, p0, p1);
        b.op(OP_RETI, TY_I64, 5 | pack_ca(12), 0, out, 0);
    });

    let mut m = ModuleBuf::new(&t.ctx, Caps { ops: 1024, funcs: 16, blocks: 64 }).unwrap();
    let (write, u_raise, u_get_ip, u_set_gr, u_set_ip) = (
        m.import("_write"),
        m.import("__Unwind_RaiseException"),
        m.import("__Unwind_GetIP"),
        m.import("__Unwind_SetGR"),
        m.import("__Unwind_SetIP"),
    );
    let msg = m.add_rodata(b"ok\n", 1);
    let (pers, f_clobber_4p, f_3p, f_big_1p, f_big_3p, f_big_4p, f_loop8, f_mid4, f_mid3, f_catcher, main) = (
        m.declare_func(),
        m.declare_func(),
        m.declare_func(),
        m.declare_func(),
        m.declare_func(),
        m.declare_func(),
        m.declare_func(),
        m.declare_func(),
        m.declare_func(),
        m.declare_func(),
        m.declare_func(),
    );
    m.entry_func = main.0;
    m.set_personality(pers);

    {
        let mut b = FuncBuilder::new(&mut m, pers, 0);
        let (actions, exc, uctx) = (b.param(TY_I32, 1), b.param(TY_PTR, 3), b.param(TY_PTR, 4));
        let one = b.konst_new(TY_I32, 1);
        let is_search = b.bin_new(OP_AND, TY_I32, actions, one);
        let cleanup = b.new_block();
        b.jmp_z(is_search, cleanup);
        let found = b.konst_new(TY_I32, 6);
        b.ret_val(TY_I32, found);
        b.place(cleanup);
        let ip = b.call_ext(u_get_ip, &[(TY_PTR, uctx)], Some(TY_I64)).unwrap();
        let lp = b.slot(TY_I64);
        b.op(OP_ADDI, TY_I64, 0, lp, ip, 4);
        let reg0 = b.konst_new(TY_I32, 0);
        b.call_ext(u_set_gr, &[(TY_PTR, uctx), (TY_I32, reg0), (TY_PTR, exc)], None);
        b.call_ext(u_set_ip, &[(TY_PTR, uctx), (TY_I64, lp)], None);
        let install = b.konst_new(TY_I32, 7);
        b.ret_val(TY_I32, install);
        b.finish();
    }
    let ks8 = [4u16, 5, 6, 7, 9, 10, 11, 12];
    {
        let start = m.n_ops;
        let mut b = FuncBuilder::new(&mut m, f_clobber_4p, 0);
        let (pv, tmp, out) = (b.slot(TY_I64), b.slot(TY_I64), b.slot(TY_I64));
        b.op(OP_PARAM, TY_I64, pack_fd(13) | FLAG_REG_ONLY_D, pv, 0, 0);
        for (i, k) in ks8.into_iter().enumerate() {
            b.op(OP_CONST, TY_I64, pack_fd(k) | FLAG_REG_ONLY_D, tmp, 0xDEAD_0000 + i as u32, 0);
        }
        b.op(OP_ADDI, TY_I64, pack_ca(13) | pack_fd(12) | FLAG_REG_ONLY_D, out, pv, 1);
        b.op(OP_RETI, TY_I64, 5 | pack_ca(12), 0, out, 0);
        b.finish();
        set_pro(&mut m, start, Some(TY_PTR), 6, 64);
    }
    {
        let start = m.n_ops;
        let mut b = FuncBuilder::new(&mut m, f_3p, 0);
        let s: Vec<u32> = (0..6).map(|_| b.slot(TY_I64)).collect();
        for (i, &k) in ks8[..6].iter().enumerate() {
            b.op(OP_CONST, TY_I64, pack_fd(k) | FLAG_REG_ONLY_D, s[i], (i + 1) as u32, 0);
        }
        let arg0 = b.konst_new(TY_I64, 9);
        let r = b.call(f_clobber_4p, &[(TY_I64, arg0)], Some(TY_I64)).unwrap();
        let acc = b.slot(TY_I64);
        for (i, &k) in ks8[1..6].iter().enumerate() {
            b.op(OP_ADD, TY_I64, pack_ca(4) | pack_cb(k) | pack_fd(4) | FLAG_REG_ONLY_D, s[0], s[0], s[i + 1]);
        }
        b.op(OP_ADD, TY_I64, pack_ca(4), acc, s[0], r);
        b.op(OP_RETI, TY_I64, 4, 0, acc, 0);
        b.finish();
        set_pro(&mut m, start, Some(TY_PTR), 5, 48);
    }
    for (f, pro_sub, ret_sub, pad_b, k_hi) in [(f_big_1p, 3u16, 2u16, 16u32, 5u16), (f_big_3p, 4, 4, 48, 10), (f_big_4p, 7, 5, 64, 12)] {
        let start = m.n_ops;
        let mut b = FuncBuilder::new(&mut m, f, 0);
        let (s, _big, out) = (b.slot(TY_I64), b.slot_bytes(4096, 16), b.slot(TY_I64));
        b.op(OP_CONST, TY_I64, pack_fd(k_hi) | FLAG_REG_ONLY_D, s, 40, 0);
        let arg = b.konst_new(TY_I64, 1);
        let r = b.call(f_clobber_4p, &[(TY_I64, arg)], Some(TY_I64)).unwrap();
        b.op(OP_ADD, TY_I64, pack_ca(k_hi), out, s, r);
        b.op(OP_RETI, TY_I64, ret_sub, 0, out, 0);
        b.finish();
        set_pro(&mut m, start, Some(TY_PTR), pro_sub, pad_b);
    }
    {
        let start = m.n_ops;
        let mut b = FuncBuilder::new(&mut m, f_loop8, 0);
        let arr = b.slot_bytes(32, 8);
        let (s_base, s_i, s_n, s_acc, s_c1, s_c2, s_c3, s_c4, s_elem_p, s_val) = (
            b.slot(TY_PTR),
            b.slot(TY_I64),
            b.slot(TY_I64),
            b.slot(TY_I64),
            b.slot(TY_I64),
            b.slot(TY_I64),
            b.slot(TY_I64),
            b.slot(TY_I64),
            b.slot(TY_PTR),
            b.slot(TY_I64),
        );
        let (hdr, done) = (b.new_block(), b.new_block());
        b.op(OP_PARAM, TY_I64, pack_fd(6) | FLAG_REG_ONLY_D, s_n, 0, 0);
        b.op(OP_FRAMEADDR, TY_PTR, pack_fd(4) | FLAG_REG_ONLY_D, s_base, arr, 0);
        for (idx, val) in [10u32, 20, 30, 40].into_iter().enumerate() {
            b.op(OP_CONST, TY_I64, pack_fd(1) | FLAG_REG_ONLY_D, s_val, val, 0);
            b.op(OP_STORE, TY_I64, pack_cb(4) | pack_ca(1), s_base, s_val, (idx * 8) as u32);
        }
        for (k, sl, v) in [(5, s_i, 0u32), (7, s_acc, 0), (9, s_c1, 1), (10, s_c2, 2), (11, s_c3, 3), (12, s_c4, 9)] {
            b.op(OP_CONST, TY_I64, pack_fd(k) | FLAG_REG_ONLY_D, sl, v, 0);
        }
        b.place(hdr);
        b.op(OP_JMP_ULE, TY_I64, pack_ca(6) | pack_cb(5), done.0, s_n, s_i);
        b.op(OP_PTRIDX, TY_I64, 3 | pack_ca(4) | pack_cb(5) | pack_fd(13) | FLAG_REG_ONLY_D, s_elem_p, s_base, s_i);
        b.op(OP_LOAD, TY_I64, pack_ca(13) | pack_fd(1) | FLAG_REG_ONLY_D, s_val, s_elem_p, 0);
        for (k, sl) in [(1, s_val), (9, s_c1), (10, s_c2), (11, s_c3), (12, s_c4)] {
            b.op(OP_ADD, TY_I64, pack_ca(7) | pack_cb(k) | pack_fd(7) | FLAG_REG_ONLY_D, s_acc, s_acc, sl);
        }
        b.op(OP_ARG, TY_I64, pack_ca(5), 0, s_i, 0);
        b.op(OP_CALL, TY_I64, 0, 0, f_clobber_4p.0, 0);
        b.op(OP_RETVAL, TY_I64, pack_fd(5) | FLAG_REG_ONLY_D, s_i, 0, 0);
        b.br(hdr);
        b.place(done);
        b.op(OP_RETI, TY_I64, 5 | pack_ca(7), 0, s_acc, 0);
        b.finish();
        set_pro(&mut m, start, Some(TY_PTR), 6, 64);
    }
    {
        let start = m.n_ops;
        let mut b = FuncBuilder::new(&mut m, f_mid4, 0);
        let (p_exc, tmp) = (b.param(TY_PTR, 0), b.slot(TY_I64));
        for (i, k) in ks8.into_iter().enumerate() {
            b.op(OP_CONST, TY_I64, pack_fd(k) | FLAG_REG_ONLY_D, tmp, 0xAAAA_0000 + i as u32, 0);
        }
        b.call_ext(u_raise, &[(TY_PTR, p_exc)], None);
        b.op(OP_RET, TY_I8, 5, 0, 0, 0);
        b.finish();
        set_pro(&mut m, start, Some(TY_PTR), 6, 64);
    }
    {
        let start = m.n_ops;
        let mut b = FuncBuilder::new(&mut m, f_mid3, 0);
        let (p_exc, tmp) = (b.param(TY_PTR, 0), b.slot(TY_I64));
        for (i, &k) in ks8[..6].iter().enumerate() {
            b.op(OP_CONST, TY_I64, pack_fd(k) | FLAG_REG_ONLY_D, tmp, 0xBBBB_0000 + i as u32, 0);
        }
        b.call(f_mid4, &[(TY_PTR, p_exc)], None);
        b.op(OP_RET, TY_I8, 4, 0, 0, 0);
        b.finish();
        set_pro(&mut m, start, Some(TY_PTR), 5, 48);
    }
    {
        let start = m.n_ops;
        let mut b = FuncBuilder::new(&mut m, f_catcher, 0);
        let (exc, p_exc) = (b.slot_bytes(32, 8), b.slot(TY_PTR));
        b.frame_addr(p_exc, exc);
        let (cls, zero) = (b.konst_new(TY_I64, 0x5255_5354_0000_0001), b.konst_new(TY_I64, 0));
        b.store(TY_I64, p_exc, cls, 0);
        for off in [8u32, 16, 24] {
            b.store(TY_I64, p_exc, zero, off);
        }
        let regs: Vec<u32> = (0..8).map(|_| b.slot(TY_I64)).collect();
        for (i, &k) in ks8.iter().enumerate() {
            b.op(OP_CONST, TY_I64, pack_fd(k) | FLAG_REG_ONLY_D, regs[i], ((i + 1) * 11) as u32, 0);
        }
        let (pad, trap) = (b.new_block(), b.new_block());
        b.op(OP_ARG, TY_PTR, 0, 0, p_exc, 0);
        b.op(OP_CALL, TY_I64, 0, 0, f_mid3.0, (pad.0 + 1) | LPAD_CATCH);
        b.br(trap);
        b.place(pad);
        for i in 1..8 {
            b.op(OP_ADD, TY_I64, pack_ca(4) | pack_cb(ks8[i]) | pack_fd(4) | FLAG_REG_ONLY_D, regs[0], regs[0], regs[i]);
        }
        b.op(OP_RETI, TY_I64, 5 | pack_ca(4), 0, regs[0], 0);
        b.place(trap);
        b.trap();
        b.finish();
        set_pro(&mut m, start, Some(TY_PTR), 6, 64);
    }
    {
        let start = m.n_ops;
        let mut b = FuncBuilder::new(&mut m, main, 0);
        let trap = b.new_block();
        let r_3p = b.call(f_3p, &[], Some(TY_I64)).unwrap();
        eq_imm(&mut b, TY_I64, 0, r_3p, 31, trap);
        for f in [f_big_1p, f_big_3p, f_big_4p] {
            let r = b.call(f, &[], Some(TY_I64)).unwrap();
            eq_imm(&mut b, TY_I64, 0, r, 42, trap);
        }
        let n4 = b.konst_new(TY_I64, 4);
        let r_l8 = b.call(f_loop8, &[(TY_I64, n4)], Some(TY_I64)).unwrap();
        eq_imm(&mut b, TY_I64, 0, r_l8, 160, trap);
        let r_uw = b.call(f_catcher, &[], Some(TY_I64)).unwrap();
        eq_imm(&mut b, TY_I64, 0, r_uw, 396, trap);

        // `has_dead_d` guard: `pack_fd(9)` has bit 15 (`FLAG_FD_HI`), must keep store.
        let (wt, wt2, wt_reload) = (b.konst_new(TY_I64, 999), b.slot(TY_I64), b.slot(TY_I64));
        b.op(OP_CONST, TY_I64, pack_fd(9), wt, 77, 0);
        b.op(OP_ADDI, TY_I64, 0, wt2, wt, 1);
        let _clobber_x0 = b.konst_new(TY_I64, 555);
        b.op(OP_ADDI, TY_I64, 0, wt_reload, wt, 0);
        eq_imm(&mut b, TY_I64, 0, wt_reload, 77, trap);
        write_ret(b, write, msg, 3, 4, Some(trap));
        set_pro(&mut m, start, Some(TY_PTR), 5, 48);
    }
    t.exec_both(&m, "w28_x19_x26", "ok\n");
}

/// 1-word short `K_B19` direct-register `OP_JMPZ`/`OP_JMPNZ` across low/high tags, taken/not-taken, `can_skip_store` guard.
#[test]
fn direct_reg_jmpz_jmpnz_execute_and_match_cpu_twin() {
    let t = Twin::new();
    exact_leaf(&t, "w29_jmpz", 5, (None, 4, 0), |b| {
        let (p, b_z, b_nz) = (b.slot(TY_I8), b.new_block(), b.new_block());
        b.op(OP_PARAM, TY_I8, ro(1), p, 0, 0);
        b.op(OP_JMPZ, TY_I8, pack_ca(1), 0, p, b_z.0);
        b.op(OP_JMPNZ, TY_I8, pack_ca(1), 0, p, b_nz.0);
        for blk in [b_z, b_nz] {
            b.place(blk);
            b.op(OP_RET, TY_I8, 1, 0, 0, 0);
        }
    });

    let mut m = ModuleBuf::new(&t.ctx, Caps { ops: 512, funcs: 8, blocks: 32 }).unwrap();
    let (write, msg) = (m.import("_write"), m.add_rodata(b"ok\n", 1));
    let (f_branch, main) = (m.declare_func(), m.declare_func());
    m.entry_func = main.0;

    {
        let start = m.n_ops;
        let mut b = FuncBuilder::new(&mut m, f_branch, 0);
        let (s1, s4, s11, s13) = (b.slot(TY_I8), b.slot(TY_I8), b.slot(TY_I8), b.slot(TY_I8));
        let (b_z1, b_nz1, ret_zero, ret_nz, trap) =
            (b.new_block(), b.new_block(), b.new_block(), b.new_block(), b.new_block());
        b.op(OP_PARAM, TY_I8, pack_fd(1) | FLAG_REG_ONLY_D, s1, 0, 0);
        for (k, sl) in [(4, s4), (11, s11), (13, s13)] {
            b.op(OP_COPY, TY_I8, pack_ca(1) | pack_fd(k) | FLAG_REG_ONLY_D, sl, s1, 0);
        }
        b.op(OP_JMPZ, TY_I8, pack_ca(1), 0, s1, b_z1.0);
        b.op(OP_JMPNZ, TY_I8, pack_ca(13), 0, s13, b_nz1.0);
        b.br(trap);

        b.place(b_z1);
        b.op(OP_JMPNZ, TY_I8, pack_ca(4), 0, s4, trap.0);
        b.op(OP_JMPNZ, TY_I8, pack_ca(13), 0, s13, trap.0);
        b.op(OP_JMPZ, TY_I8, pack_ca(11), 0, s11, ret_zero.0);
        b.br(trap);

        b.place(b_nz1);
        b.op(OP_JMPZ, TY_I8, pack_ca(4), 0, s4, trap.0);
        b.op(OP_JMPZ, TY_I8, pack_ca(13), 0, s13, trap.0);
        b.op(OP_JMPNZ, TY_I8, pack_ca(11), 0, s11, ret_nz.0);
        b.br(trap);

        for (blk, val) in [(ret_zero, 111u64), (ret_nz, 222)] {
            b.place(blk);
            let v = b.konst_new(TY_I64, val);
            b.op(OP_RETI, TY_I64, 5, 0, v, 0);
        }
        b.place(trap);
        b.trap();
        b.finish();
        set_pro(&mut m, start, Some(TY_PTR), 6, 64);
    }
    {
        let mut b = FuncBuilder::new(&mut m, main, 0);
        let trap = b.new_block();
        for (arg, expect) in [(0u64, 111u32), (1, 222), (0x80, 222)] {
            let a = b.konst_new(TY_I8, arg);
            let r = b.call(f_branch, &[(TY_I8, a)], Some(TY_I64)).unwrap();
            eq_imm(&mut b, TY_I64, 0, r, expect, trap);
        }
        // Negative `can_skip_store` guard before direct-reg `OP_JMPZ`.
        let (guard, zreg, after_g) = (b.konst_new(TY_I8, 99), b.slot(TY_I8), b.new_block());
        b.op(OP_CONST, TY_I8, pack_fd(1) | FLAG_REG_ONLY_D, zreg, 0, 0);
        b.op(OP_CONST, TY_I8, FLAG_DEAD_D, guard, 0, 0);
        b.op(OP_JMPZ, TY_I8, pack_ca(1), 0, guard, after_g.0);
        b.br(trap);
        b.place(after_g);
        let _clobber_w0 = b.konst_new(TY_I8, 55);
        let reloaded = b.slot(TY_I64);
        b.op(OP_ZEXT, TY_I64, 0, reloaded, guard, 0);
        eq_imm(&mut b, TY_I64, 0, reloaded, 0, trap);
        write_ret(b, write, msg, 3, 0, Some(trap));
    }
    t.exec_both(&m, "w29_jmpz", "ok\n");
}

/// 1-word direct-register `OP_STORE_IDX` across `TY_I8..TY_PTR` + poisoned-stack `rep_w2` fallback.
#[test]
fn direct_reg_store_idx_and_cached_index_fallback_match_cpu_twin() {
    let t = Twin::new();
    exact_leaf(&t, "w30_store_idx", 13, (None, 4, 0), |b| {
        let (p_base, p_idx, p_val) = (b.slot(TY_PTR), b.slot(TY_I64), b.slot(TY_I64));
        b.op(OP_PARAM, TY_PTR, ro(1), p_base, 0, 0);
        b.op(OP_PARAM, TY_I64, 1 | ro(2), p_idx, 0, 0);
        b.op(OP_PARAM, TY_I64, 2 | ro(13), p_val, 0, 0);
        let regs = pack_ca(13) | pack_cb(1) | pack_fd(2);
        for (ty, sub) in [(TY_I8, 0u16), (TY_I16, 0), (TY_I16, 1), (TY_I32, 0), (TY_I32, 2), (TY_I64, 0), (TY_I64, 3), (TY_PTR, 0), (TY_PTR, 3)] {
            b.op(OP_STORE_IDX, ty, sub | regs, p_base, p_val, p_idx);
        }
        b.op(OP_RET, TY_I8, 1, 0, 0, 0);
    });

    let mut m = ModuleBuf::new(&t.ctx, Caps { ops: 512, funcs: 8, blocks: 32 }).unwrap();
    let (write, msg) = (m.import("_write"), m.add_rodata(b"ok\n", 1));
    let (f_test, main) = (m.declare_func(), m.declare_func());
    m.entry_func = main.0;

    {
        let start = m.n_ops;
        let mut b = FuncBuilder::new(&mut m, f_test, 0);
        let (trap, buf, base_s) = (b.new_block(), b.slot_bytes(64, 8), b.slot(TY_PTR));
        b.frame_addr(base_s, buf);
        let z64 = b.konst_new(TY_I64, 0);
        for off in (0..64u32).step_by(8) {
            b.store(TY_I64, base_s, z64, off);
        }
        let (base_1, base_11, v_reg, i_reg) = (b.slot(TY_PTR), b.slot(TY_PTR), b.slot(TY_I64), b.slot(TY_I64));
        b.op(OP_COPY, TY_PTR, pack_fd(1) | FLAG_REG_ONLY_D, base_1, base_s, 0);
        b.op(OP_COPY, TY_PTR, pack_fd(11) | FLAG_REG_ONLY_D, base_11, base_s, 0);

        for (ty, sub, ca, cb, fd, base_sl, v_lo, v_hi, idx) in [
            (TY_I8, 0u16, 13u16, 11u16, 2u16, base_11, 0x5Au32, 0u32, 3u32),
            (TY_I16, 0, 4, 1, 12, base_1, 0x1234, 0, 4),
            (TY_I16, 1, 13, 11, 4, base_11, 0x5678, 0, 3),
            (TY_I32, 0, 2, 11, 13, base_11, 0x1122_3344, 0, 8),
            (TY_I32, 2, 12, 1, 3, base_1, 0x5566_7788, 0, 3),
            (TY_I64, 0, 4, 11, 13, base_11, 0x5566_7788, 0x1122_3344, 16),
            (TY_I64, 3, 13, 1, 12, base_1, 0x0506_0708, 0x0102_0304, 3),
        ] {
            b.op(OP_CONST, ty, pack_fd(ca) | FLAG_REG_ONLY_D, v_reg, v_lo, v_hi);
            b.op(OP_CONST, TY_I64, pack_fd(fd) | FLAG_REG_ONLY_D, i_reg, idx, 0);
            b.op(OP_STORE_IDX, ty, sub | pack_ca(ca) | pack_cb(cb) | pack_fd(fd), base_sl, v_reg, i_reg);
        }
        // `TY_PTR` scaled & unscaled.
        b.op(OP_CONST, TY_I64, pack_fd(4) | FLAG_REG_ONLY_D, i_reg, 4, 0);
        b.op(OP_STORE_IDX, TY_PTR, 3 | pack_ca(11) | pack_cb(1) | pack_fd(4), base_1, base_11, i_reg);
        b.op(OP_CONST, TY_I64, pack_fd(2) | FLAG_REG_ONLY_D, i_reg, 40, 0);
        b.op(OP_STORE_IDX, TY_PTR, pack_ca(1) | pack_cb(11) | pack_fd(2), base_11, base_1, i_reg);

        // Stencil-fallback `rep_w2` with poisoned stack index slot (`0x7FFF_0000`).
        let poison_idx = b.konst_new(TY_I64, 0x7FFF_0000);
        let v_b1 = b.konst_new(TY_I32, 0xABCD_1234);
        b.op(OP_CONST, TY_I64, pack_fd(12) | FLAG_REG_ONLY_D, poison_idx, 12, 0);
        b.op(OP_STORE_IDX, TY_I32, 2 | pack_fd(12), base_s, v_b1, poison_idx);

        let (v_b2, base_fwd) = (b.konst_new(TY_I32, 0xDEAD_BEEF), b.slot(TY_PTR));
        b.op(OP_CONST, TY_I64, pack_fd(13) | FLAG_REG_ONLY_D, poison_idx, 13, 0);
        b.op(OP_COPY, TY_PTR, 0, base_fwd, base_s, 0);
        b.op(OP_STORE_IDX, TY_I32, 2 | pack_fd(13), base_fwd, v_b2, poison_idx);

        b.op(OP_CONST, TY_I8, pack_fd(2) | FLAG_REG_ONLY_D, v_reg, 0x77, 0);
        b.op(OP_CONST, TY_I64, pack_fd(3) | FLAG_REG_ONLY_D, poison_idx, 7, 0);
        b.op(OP_STORE_IDX, TY_I8, 3 | pack_ca(2) | pack_cb(11) | pack_fd(3), base_11, v_reg, poison_idx);

        let v_b4 = b.konst_new(TY_I16, 0xBEEF);
        b.op(OP_CONST, TY_I64, pack_fd(4) | FLAG_REG_ONLY_D, poison_idx, 29, 0);
        b.op(OP_STORE_IDX, TY_I16, 1 | pack_cb(11) | pack_fd(4), base_11, v_b4, poison_idx);

        let v_b5 = b.konst_new(TY_F32, 0x3F80_0000);
        b.op(OP_CONST, TY_I64, pack_fd(12) | FLAG_REG_ONLY_D, poison_idx, 15, 0);
        b.op(OP_STORE_IDX, TY_F32, 2 | pack_fd(12), base_s, v_b5, poison_idx);

        for (ty, off, exp) in [
            (TY_I64, 0u32, 0x5678_1234_5A00_0000u64),
            (TY_I32, 8, 0x1122_3344),
            (TY_I32, 12, 0x5566_7788),
            (TY_I64, 16, 0x1122_3344_5566_7788),
            (TY_I64, 24, 0x0102_0304_0506_0708),
            (TY_I32, 48, 0xABCD_1234),
            (TY_I32, 52, 0xDEAD_BEEF),
            (TY_I64, 56, 0x3F80_0000_BEEF_0077),
        ] {
            let got = b.slot(ty);
            b.load(ty, got, base_s, off);
            eq_const(&mut b, ty, got, exp, trap);
        }
        for off in [32u32, 40] {
            let got = b.slot(TY_PTR);
            b.load(TY_PTR, got, base_s, off);
            eq_slot(&mut b, TY_I64, got, base_s, trap);
        }
        let ok_ret = b.konst_new(TY_I64, 0);
        b.op(OP_RETI, TY_I64, 5, 0, ok_ret, 0);
        b.place(trap);
        b.trap();
        b.finish();
        set_pro(&mut m, start, Some(TY_PTR), 6, 64);
    }
    {
        let mut b = FuncBuilder::new(&mut m, main, 0);
        let trap = b.new_block();
        let r = b.call(f_test, &[], Some(TY_I64)).unwrap();
        eq_imm(&mut b, TY_I64, 0, r, 0, trap);
        write_ret(b, write, msg, 3, 0, Some(trap));
    }
    t.exec_both(&m, "w30_store_idx", "ok\n");
}

/// `(OP_RETVAL, TY_I64, sub = 1)` high return word `x1`, 1-word register-only `OP_RETVAL`,
/// `op_prod_kind == 0` guard on `sub = 1`, and split `TY_I128` ABI roundtrips.
#[test]
fn retval_sub01_and_i128_pair_abi_match_cpu_twin() {
    let t = Twin::new();
    {
        let mut ms = ModuleBuf::new(&t.ctx, Caps { ops: 32, funcs: 4, blocks: 4 }).unwrap();
        let (f_noop, f_caller) = (ms.declare_func(), ms.declare_func());
        ms.entry_func = f_caller.0;
        let s0 = ms.n_ops;
        let mut b = FuncBuilder::new(&mut ms, f_noop, 0);
        b.op(OP_RET, TY_I8, 1, 0, 0, 0);
        b.finish();
        set_pro(&mut ms, s0, None, 4, 0);

        let s1 = ms.n_ops;
        let mut b = FuncBuilder::new(&mut ms, f_caller, 0);
        let s = b.slot(TY_I64);
        b.op(OP_CALL, TY_I64, 0, 0, f_noop.0, 0);
        for (ty, fl) in [
            (TY_I8, pack_fd(1)),
            (TY_I16, pack_fd(2)),
            (TY_I32, pack_fd(13)),
            (TY_I64, pack_fd(1)),
            (TY_PTR, pack_fd(2)),
            (TY_I64, 1 | pack_fd(13)),
        ] {
            b.op(OP_RETVAL, ty, fl | FLAG_REG_ONLY_D, s, 0, 0);
        }
        b.op(OP_RET, TY_I8, 1, 0, 0, 0);
        b.finish();
        set_pro(&mut ms, s1, None, 4, 0);
        t.exact_words(&ms, "w31_retval", 9);
    }

    let mut m = ModuleBuf::new(&t.ctx, Caps { ops: 512, funcs: 16, blocks: 32 }).unwrap();
    let (write, msg, data_bytes) =
        (m.import("_write"), m.add_rodata(b"ok\n", 1), m.add_rodata(&[10u8, 20, 30, 40, 50], 1));
    let (f_add128, f_stk128, f_make_slice, f_sum_slice, f_dirty, main) = (
        m.declare_func(),
        m.declare_func(),
        m.declare_func(),
        m.declare_func(),
        m.declare_func(),
        m.declare_func(),
    );
    m.entry_func = main.0;

    {
        let mut b = FuncBuilder::new(&mut m, f_add128, 0);
        let ps = b.params(&[TY_I128, TY_I128]);
        let sum = b.bin_new(OP_ADD, TY_I128, ps[0], ps[1]);
        b.ret_val(TY_I128, sum);
        b.finish();
    }
    {
        let mut b = FuncBuilder::new(&mut m, f_stk128, 0);
        let ps = b.params(&[TY_I64, TY_I64, TY_I64, TY_I64, TY_I64, TY_I64, TY_I64, TY_I128]);
        b.ret_val(TY_I128, ps[7]);
        b.finish();
    }
    {
        let mut b = FuncBuilder::new(&mut m, f_make_slice, 0);
        let ps = b.params(&[TY_PTR, TY_I64]);
        let pair = b.slot(TY_I128);
        b.copy(TY_PTR, pair, ps[0]);
        b.copy(TY_I64, pair + 8, ps[1]);
        b.ret_val(TY_I128, pair);
        b.finish();
    }
    {
        let mut b = FuncBuilder::new(&mut m, f_sum_slice, 0);
        let sl = b.param(TY_I128, 0);
        let (ptr, len, acc, idx) = (sl, sl + 8, b.konst_new(TY_I64, 0), b.konst_new(TY_I64, 0));
        let (hdr, body, done) = (b.new_block(), b.new_block(), b.new_block());
        b.br(hdr);
        b.place(hdr);
        b.op(OP_JMP_ULT, TY_I64, 0, body.0, idx, len);
        b.br(done);
        b.place(body);
        let (byte, ext) = (b.slot(TY_I8), b.slot(TY_I64));
        b.op(OP_LOAD_IDX, TY_I8, 0, byte, ptr, idx);
        b.op(OP_ZEXT, TY_I64, 0, ext, byte, 0);
        b.bin(OP_ADD, TY_I64, acc, acc, ext);
        b.op(OP_ADDI, TY_I64, 0, idx, idx, 1);
        b.br(hdr);
        b.place(done);
        b.ret_val(TY_I64, acc);
        b.finish();
    }
    {
        let mut b = FuncBuilder::new(&mut m, f_dirty, 0);
        let v = b.konst_new(TY_I64, 0xDEAD_BEEF_1234_5678);
        b.ret_val(TY_I64, v);
        b.finish();
    }
    {
        let start = m.n_ops;
        let mut b = FuncBuilder::new(&mut m, main, 32);
        let trap = b.new_block();

        let (a128, b128) = (b.slot(TY_I128), b.slot(TY_I128));
        for (sl, lo, hi) in [(a128, u64::MAX, 1u64), (b128, 2, 3)] {
            b.konst(TY_I64, sl, lo);
            b.konst(TY_I64, sl + 8, hi);
        }
        let r128 = b.call(f_add128, &[(TY_I128, a128), (TY_I128, b128)], Some(TY_I128)).unwrap();
        eq_const(&mut b, TY_I64, r128, 1, trap);
        eq_const(&mut b, TY_I64, r128 + 8, 5, trap);

        let (z, s128) = (b.konst_new(TY_I64, 0), b.slot(TY_I128));
        b.konst(TY_I64, s128, 0x1111_2222_3333_4444);
        b.konst(TY_I64, s128 + 8, 0x5555_6666_7777_8888);
        let args = [
            (TY_I64, z),
            (TY_I64, z),
            (TY_I64, z),
            (TY_I64, z),
            (TY_I64, z),
            (TY_I64, z),
            (TY_I64, z),
            (TY_I128, s128),
        ];
        let rs128 = b.call(f_stk128, &args, Some(TY_I128)).unwrap();
        eq_const(&mut b, TY_I64, rs128, 0x1111_2222_3333_4444, trap);
        eq_const(&mut b, TY_I64, rs128 + 8, 0x5555_6666_7777_8888, trap);

        let dp = b.slot(TY_PTR);
        b.global_addr(dp, true, data_bytes);
        let dlen = b.konst_new(TY_I64, 5);
        let sl = b.call(f_make_slice, &[(TY_PTR, dp), (TY_I64, dlen)], Some(TY_I128)).unwrap();
        let sum = b.call(f_sum_slice, &[(TY_I128, sl)], Some(TY_I64)).unwrap();
        eq_const(&mut b, TY_I64, sum, 150, trap);

        // Register-only narrow `OP_RETVAL` zero-extending dirty `x0`.
        for (ty, k, expect) in [(TY_I8, 1u16, 0x78u64), (TY_I16, 13, 0x5678), (TY_I32, 4, 0x1234_5678)] {
            let r = b.slot(TY_I64);
            b.op(OP_CALL, TY_I64, 0, 0, f_dirty.0, 0);
            b.op(OP_RETVAL, ty, pack_fd(k) | FLAG_REG_ONLY_D, r, 0, 0);
            check_reg(&mut b, k, expect, trap);
        }

        // Paired register-only `OP_RETVAL` `sub = 0` + `sub = 1`, then negative `op_prod_kind == 0` guard on `sub = 1`.
        let (p_lo, p_hi, hi_s, hi_plus10) = (b.slot(TY_I64), b.slot(TY_I64), b.slot(TY_I64), b.slot(TY_I64));
        for call_n in 0..2 {
            for (i, sl) in [a128, a128 + 8, b128, b128 + 8].into_iter().enumerate() {
                b.op(OP_ARG, TY_I64, i as u16, 0, sl, 0);
            }
            b.op(OP_CALL, TY_I64, 0, 0, f_add128.0, 0);
            if call_n == 0 {
                b.op(OP_RETVAL, TY_I64, pack_fd(4) | FLAG_REG_ONLY_D, p_lo, 0, 0);
                b.op(OP_RETVAL, TY_I64, 1 | pack_fd(11) | FLAG_REG_ONLY_D, p_hi, 0, 0);
                check_reg(&mut b, 4, 1, trap);
                check_reg(&mut b, 11, 5, trap);
            } else {
                b.op(OP_RETVAL, TY_I64, 1, hi_s, 0, 0);
                b.op(OP_ADDI, TY_I64, 0, hi_plus10, hi_s, 10);
                eq_const(&mut b, TY_I64, hi_plus10, 15, trap);
            }
        }
        write_ret(b, write, msg, 3, 5, Some(trap));
        set_pro(&mut m, start, Some(TY_PTR), 6, 64);
    }
    t.exec_both(&m, "w31_retval", "ok\n");
}

/// Direct-reg `movz/movn/movk` `OP_CONST` (`op_prod_kind == 0` guard), `1w` `TY_I8`/`TY_I16` bitwise & `OP_XORI`.
#[test]
fn direct_reg_const_and_narrow_bitwise_xori_twin_and_execute() {
    let t = Twin::new();
    exact_leaf(&t, "w37", 28, (None, 4, 0), |b| {
        let s = b.slot(TY_I64);
        for (ty, k, lo, hi) in [
            (TY_I8, 1u16, 0x55u32, 0u32),
            (TY_I16, 2, 0xBEEF, 0),
            (TY_I32, 13, 0, 0),
            (TY_I32, 4, 0xFFFF_FFFF, 0),
            (TY_I32, 5, 0x1234_5678, 0),
            (TY_I64, 11, 0x89AB_CDEF, 0x0123_4567),
        ] {
            b.op(OP_CONST, ty, ro(k), s, lo, hi);
        }
        let rf = pack_ca(1) | pack_cb(2) | ro(3);
        for ty in [TY_I8, TY_I16] {
            for op in [OP_AND, OP_OR, OP_XOR] {
                b.op(op, ty, rf, s, s, s);
            }
        }
        for (op, ty, ca, fd, imm) in [
            (OP_ANDI, TY_I8, 1u16, 3u16, 0x0Fu32),
            (OP_ORI, TY_I8, 1, 3, 0x80),
            (OP_XORI, TY_I8, 1, 1, 1),
            (OP_XORI, TY_I8, 1, 1, 0),
            (OP_XORI, TY_I8, 1, 3, 0),
            (OP_ANDI, TY_I16, 2, 3, 0),
            (OP_ORI, TY_I16, 2, 2, 0),
            (OP_XORI, TY_I16, 2, 3, 0x8000),
            (OP_XORI, TY_I32, 4, 5, 0xFF),
            (OP_XORI, TY_I64, 11, 11, 0xFFFF),
            (OP_LSHRI, TY_I8, 1, 3, 3),
            (OP_LSHRI, TY_I8, 1, 3, 7),
            (OP_LSHRI, TY_I16, 2, 3, 15),
        ] {
            b.op(op, ty, pack_ca(ca) | ro(fd), s, s, imm);
        }
        b.op(OP_RET, TY_I8, 1, 0, 0, 0);
    });

    let mut m = ModuleBuf::new(&t.ctx, Caps { ops: 512, funcs: 4, blocks: 64 }).unwrap();
    let (write, msg, main) = (m.import("_write"), m.add_rodata(b"ok\n", 1), m.declare_func());
    m.entry_func = main.0;

    {
        let start = m.n_ops;
        let mut b = FuncBuilder::new(&mut m, main, 0);
        let (trap, s) = (b.new_block(), b.slot(TY_I64));

        // Direct-reg `OP_CONST` across all integer/ptr types and widths.
        for (ty, k, lo, hi, exp) in [
            (TY_I8, 1u16, 0xFFFF_FFABu32, 0u32, 0xABu64),
            (TY_I16, 2, 0xDEAD_BEEF, 0, 0xBEEF),
            (TY_I32, 13, 0, 0, 0),
            (TY_I32, 4, 0xFFFF_FFFF, 0, 0xFFFF_FFFF),
            (TY_I32, 5, 0x1234_5678, 0, 0x1234_5678),
            (TY_I64, 11, 0xFFFF_FFFF, 0xFFFF_FFFF, u64::MAX),
            (TY_I64, 11, 0x89AB_CDEF, 0x0123_4567, 0x0123_4567_89AB_CDEF),
            (TY_PTR, 12, 0x5566_7788, 0x1122_3344, 0x1122_3344_5566_7788),
        ] {
            b.op(OP_CONST, ty, pack_fd(k) | FLAG_REG_ONLY_D, s, lo, hi);
            check_reg(&mut b, k, exp, trap);
        }

        // Negative `op_prod_kind == 0` guard on direct-reg `OP_CONST`.
        let (s_mem, s_other, s_res) = (b.slot(TY_I64), b.slot(TY_I64), b.slot(TY_I64));
        b.konst(TY_I64, s_mem, 0x1111_2222);
        b.konst(TY_I64, s_other, 0x9999);
        b.op(OP_CONST, TY_I64, pack_fd(4) | FLAG_REG_ONLY_D, s_mem, 0xDEAD_BEEF, 0);
        b.op(OP_ADDI, TY_I64, 0, s_res, s_mem, 1);
        eq_const(&mut b, TY_I64, s_res, 0x1111_2223, trap);
        check_reg(&mut b, 4, 0xDEAD_BEEF, trap);

        // `TY_I8` & `TY_I16` `1w` direct-reg bitwise + `OP_XORI` + `OP_LSHRI`.
        for (ty, a, b_val) in [(TY_I8, 0xA5u32, 0x3Cu32), (TY_I16, 0xBEEF, 0x0F0F)] {
            b.op(OP_CONST, ty, pack_fd(4) | FLAG_REG_ONLY_D, s, a, 0);
            b.op(OP_CONST, ty, pack_fd(5) | FLAG_REG_ONLY_D, s, b_val, 0);
            let rf = pack_ca(4) | pack_cb(5) | pack_fd(6) | FLAG_REG_ONLY_D;
            for (op, exp) in [(OP_AND, a & b_val), (OP_OR, a | b_val), (OP_XOR, a ^ b_val)] {
                b.op(op, ty, rf, s, s, s);
                check_reg(&mut b, 6, exp as u64, trap);
            }
        }
        b.op(OP_CONST, TY_I8, pack_fd(4) | FLAG_REG_ONLY_D, s, 0xA5, 0);
        for (op, imm, exp) in [
            (OP_ANDI, 0x0Fu32, 0x05u64),
            (OP_ANDI, 0, 0),
            (OP_ORI, 0x10, 0xB5),
            (OP_XORI, 0x80, 0x25),
            (OP_XORI, 0xFF, 0x5A),
            (OP_XORI, 0, 0xA5),
            (OP_LSHRI, 0, 0xA5),
            (OP_LSHRI, 3, 0xA5 >> 3),
            (OP_LSHRI, 7, 1),
        ] {
            b.op(op, TY_I8, pack_ca(4) | pack_fd(6) | FLAG_REG_ONLY_D, s, s, imm);
            check_reg(&mut b, 6, exp, trap);
        }
        b.op(OP_CONST, TY_I8, pack_fd(6) | FLAG_REG_ONLY_D, s, 0, 0);
        for exp in [1u64, 0] {
            b.op(OP_XORI, TY_I8, pack_ca(6) | pack_fd(6) | FLAG_REG_ONLY_D, s, s, 1);
            check_reg(&mut b, 6, exp, trap);
        }
        b.op(OP_CONST, TY_I16, pack_fd(4) | FLAG_REG_ONLY_D, s, 0xBEEF, 0);
        for (op, imm, exp) in [(OP_XORI, 0x8000u32, 0x3EEFu64), (OP_XORI, 0xFFFF, 0x4110), (OP_LSHRI, 15, 1)] {
            b.op(op, TY_I16, pack_ca(4) | pack_fd(6) | FLAG_REG_ONLY_D, s, s, imm);
            check_reg(&mut b, 6, exp, trap);
        }

        // `TY_I32`/`TY_I64` direct-reg `OP_XORI` + non-bitmask fallback stencils.
        b.op(OP_CONST, TY_I32, pack_fd(4) | FLAG_REG_ONLY_D, s, 0x1234_5678, 0);
        b.op(OP_XORI, TY_I32, pack_ca(4) | pack_fd(6) | FLAG_REG_ONLY_D, s, s, 0xFF);
        check_reg(&mut b, 6, 0x1234_5687, trap);
        b.op(OP_XORI, TY_I32, pack_ca(4) | pack_fd(4) | FLAG_REG_ONLY_D, s, s, 0);
        check_reg(&mut b, 4, 0x1234_5678, trap);

        b.op(OP_CONST, TY_I64, pack_fd(11) | FLAG_REG_ONLY_D, s, 0x89AB_CDEF, 0x0123_4567);
        for imm in [0x8000u32, 0xFFFF] {
            b.op(OP_XORI, TY_I64, pack_ca(11) | pack_fd(12) | FLAG_REG_ONLY_D, s, s, imm);
            check_reg(&mut b, 12, 0x0123_4567_89AB_CDEF ^ imm as u64, trap);
        }

        let (s_fb, s_fb_out) = (b.konst_new(TY_I64, 0x0123_4567_89AB_CDEF), b.slot(TY_I64));
        b.op(OP_XORI, TY_I64, 0, s_fb_out, s_fb, 0x5555);
        eq_const(&mut b, TY_I64, s_fb_out, 0x0123_4567_89AB_CDEF ^ 0x5555, trap);

        let (s_b8, s_b8_out, s_b8_ext) = (b.konst_new(TY_I8, 0xA5), b.slot(TY_I8), b.slot(TY_I64));
        b.op(OP_XORI, TY_I8, 0, s_b8_out, s_b8, 0x105);
        b.op(OP_ZEXT, TY_I64, 0, s_b8_ext, s_b8_out, 0);
        eq_const(&mut b, TY_I64, s_b8_ext, (0xA5 ^ 0x05) as u64, trap);

        write_ret(b, write, msg, 3, 5, Some(trap));
        set_pro(&mut m, start, Some(TY_PTR), 6, 64);
    }
    t.exec_both(&m, "w37_const_xori", "ok\n");
}

#[test]
fn tls_local_exec_identical() {
    // GPU Rule 0 proof: Linux ARM64 Local-Exec `OP_TLSADDR` variants 1 (< 16 MiB) & 2 (>= 16 MiB) emit byte-identical
    // machine code on both CPU and Metal GPU (and register-cache forwarding / spill works cleanly).
    let t = Twin::new();
    let mut m = ModuleBuf::new(&t.ctx, Caps { ops: 256, funcs: 4, blocks: 8 }).unwrap();
    let entry = m.declare_func();
    let mut b = FuncBuilder::new(&mut m, entry, 0);
    let _ = b.block();
    let s1 = b.slot(TY_PTR);
    let s2 = b.slot(TY_PTR);
    let s3 = b.slot(TY_PTR);
    b.op(OP_TLSADDR, TY_PTR, 1, s1, 0x10, 0);
    b.op(OP_TLSADDR, TY_PTR, 1, s2, 0x12_3450, 0);
    b.op(OP_TLSADDR, TY_PTR, 2, s3, 0x0234_5678, 0);
    let z = b.konst_new(TY_I32, 0);
    b.ret_val(TY_I32, z);
    b.finish();
    m.entry_func = 0;
    assert!(t.both(&m, "tls_local_exec").is_some(), "GPU == CPU byte-identical for OP_TLSADDR variants 1 & 2");
}

#[test]
fn far_composite_subfield_jmpnz_jmpz_and_long_branch_exec() {
    // Regression for Wave 52 (`cmake::{impl#0}::build`):
    // 1. A narrow sub-field (`TY_I8` tag / `TY_I16` field) inside a composite stack object at offset >= 22_616
    //    (with `allow_far()` + `reserve_small(3328)` so `slot_bytes` alone never flipped `far.1`) is legalized by
    //    `FuncBuilder::finish` -> `far::legalize`, emits GPU == CPU bit-identical Mach-O, and executes natively.
    // 2. `OP_JMPNZ` / `OP_JMPZ` / `OP_BR` branching across > 1 MiB of code (> ARM64's ±1 MiB 19-bit `cbz`/`cbnz`
    //    range) stays within `K_B26` (±128 MiB) on both GPU and CPU and executes natively.
    let t = Twin::new();
    let mut m = ModuleBuf::new(&t.ctx, Caps { ops: 120_000, funcs: 4, blocks: 16 }).unwrap();
    let (write, msg) = (m.import("_write"), m.add_rodata(b"ok\n", 1));
    let main = m.declare_func();
    m.entry_func = main.0;

    let mut b = FuncBuilder::new(&mut m, main, 0);
    b.allow_far();
    b.reserve_small(3328);
    let trap = b.new_block();
    let after_nz = b.new_block();
    let far_target = b.new_block();

    // Put a 24-byte composite object past 22_616 bytes (well past 4 KiB byte reach and 8 KiB halfword reach).
    let _pad = b.slot_bytes(20_000, 8);
    let obj = b.slot_bytes(24, 8);
    assert!(obj >= 22_616);

    // Store tag = 1 (byte) at `obj + 0` and 0 (byte) at `obj + 1` via `FRAMEADDR` + `STORE`.
    let (p_obj, one, zero) = (b.slot(TY_PTR), b.konst_new(TY_I8, 1), b.konst_new(TY_I8, 0));
    b.frame_addr(p_obj, obj);
    b.store(TY_I8, p_obj, one, 0);
    b.store(TY_I8, p_obj, zero, 1);

    // Branch directly on the far composite sub-fields: `OP_JMPNZ` (taken) and `OP_JMPZ` (taken across > 1 MiB!).
    b.jmp_nz(obj, after_nz);
    b.br(trap);

    b.place(after_nz);
    b.jmp_nz(obj + 1, trap);
    b.jmp_z(obj + 1, far_target);
    b.br(trap);

    // Pad > 1 MiB (~330,000 ARM64 words > 262,144 word `cbz`/`cbnz` 19-bit limit) of unreachable code between
    // `jmp_z` and `far_target`.
    let (s0, s1) = (b.konst_new(TY_I64, 1), b.konst_new(TY_I64, 2));
    for _ in 0..85_000 {
        b.bin(OP_ADD, TY_I64, s0, s0, s1);
    }

    b.place(far_target);
    write_ret(b, write, msg, 3, 5, Some(trap));

    t.exec_both(&m, "far_composite_jmpnz_long_branch", "ok\n");
}

#[test]
fn wave53a_copyn_loop_frameaddr_short_br_and_selective_far_calls() {
    let t = Twin::new();
    // 1. Exact word-count checks for Win #1 (`OP_COPYN` loop), Win #2 (`OP_FRAMEADDR` < 4096 & direct-reg),
    //    Win #3A (fallthrough `OP_BR` elision -> 0w), and Win #3B (`K_B19` short branches).
    // - `OP_COPYN` 512 B (16 chunks of 32 B): 2 setup + 1 movz + 4 loop = 7 words (+ 1w `ret` = 8w total, vs 35w unrolled).
    exact_leaf(&t, "w53_copyn_512", 8, (None, 4, 0), |b| {
        b.op(OP_COPYN, TY_I8, 0, 512, 0, 512);
        b.op(OP_RET, TY_I8, 1, 0, 0, 0);
    });
    // - `OP_FRAMEADDR` < 4096: direct-reg (`1w`), stencil (`2w`), and >= 4096 (`3w`) + `ret` (`1w`) = 7w total.
    exact_leaf(&t, "w53_frameaddr", 7, (None, 4, 0), |b| {
        let (s1, s2, s3) = (b.slot(TY_PTR), b.slot(TY_PTR), b.slot(TY_PTR));
        b.op(OP_FRAMEADDR, TY_PTR, ro(1), s1, 64, 0);    // 1w: add x12, sp, #64
        b.op(OP_FRAMEADDR, TY_PTR, 0, s2, 64, 0);        // 2w: add x0, sp, #64; str x0, [sp, #s2]
        b.op(OP_FRAMEADDR, TY_PTR, 0, s3, 4096, 0);      // 3w: add lo; add hi; str
        b.op(OP_RET, TY_I8, 1, 0, 0, 0);                 // 1w: ret
    });
    // - Fallthrough `OP_BR` elision (0w) + chained fallthrough + 2w direct-reg `OP_JMP_EQ` (`K_B19`):
    //   `OP_PARAM` (1w) + `OP_JMP_EQ` imm12 short direct-reg (2w) + fallthrough `OP_BR` (0w) + `OP_BR` (0w) + `OP_RET` (1w) = 4w.
    exact_leaf(&t, "w53_fallthrough_short_jmp", 4, (None, 4, 0), |b| {
        let (p, b1, b2) = (b.slot(TY_I64), b.new_block(), b.new_block());
        b.op(OP_PARAM, TY_I64, ro(1), p, 0, 0);
        b.op(OP_JMP_EQ, TY_I64, 1 | pack_ca(1), b2.0, p, 42);
        b.br(b1);
        b.place(b1);
        b.br(b2);
        b.place(b2);
        b.op(OP_RET, TY_I8, 1, 0, 0, 0);
    });

    // 2. End-to-end execution of `OP_COPYN` and `OP_MEMCPY` loop across aligned/unaligned sizes (96, 128, 131, 512, 1039 B),
    //    `OP_FRAMEADDR` direct-reg + short stencil + >= 4096, and fallthrough `OP_BR` + `K_B19` backward/forward loops.
    {
        let mut m = ModuleBuf::new(&t.ctx, Caps { ops: 2048, funcs: 4, blocks: 64 }).unwrap();
        let (write, msg) = (m.import("_write"), m.add_rodata(b"ok\n", 1));
        let main = m.declare_func();
        m.entry_func = main.0;
        let mut b = FuncBuilder::new(&mut m, main, 0);
        let trap = b.new_block();
        let src = b.slot_bytes(1056, 16);
        let dst = b.slot_bytes(1056, 16);
        // Use direct-reg `OP_FRAMEADDR` (< 4096) to get `src` and `dst` pointers.
        let (p_src, p_dst) = (b.slot(TY_PTR), b.slot(TY_PTR));
        b.op(OP_FRAMEADDR, TY_PTR, pack_fd(1), p_src, src, 0);
        b.op(OP_FRAMEADDR, TY_PTR, pack_fd(2), p_dst, dst, 0);
        // Fill `src[0..1039]` with byte `(i * 7 + 3) & 0xFF` using a backward `K_B19` loop.
        let (i, lim, val, tmp) = (b.konst_new(TY_I64, 0), b.konst_new(TY_I64, 1039), b.slot(TY_I8), b.slot(TY_I64));
        let (lp, lp_end) = (b.new_block(), b.new_block());
        b.br(lp); // fallthrough -> 0w
        b.place(lp);
        let seven = b.konst_new(TY_I64, 7);
        b.bin(OP_MUL, TY_I64, tmp, i, seven);
        b.op(OP_ADDI, TY_I64, 0, tmp, tmp, 3);
        b.op(OP_TRUNC, TY_I8, 0, val, tmp, 0);
        b.op(OP_STORE_IDX, TY_I8, 0, p_src, val, i);
        b.op(OP_ADDI, TY_I64, 0, i, i, 1);
        b.jmp_cmp(OP_JMP_ULT, TY_I64, i, lim, lp);
        b.br(lp_end); // fallthrough -> 0w
        b.place(lp_end);
        // Exercise both `OP_COPYN` (131 B, 512 B) and `OP_MEMCPY` (128 B, 1039 B) looped paths.
        b.op(OP_COPYN, TY_I8, 0, dst, src, 131);
        b.op(OP_MEMCPY, TY_I8, 0, p_dst, p_src, 1039);
        // Verify every copied byte in `dst[0..1039]` matches `src[0..1039]`.
        let (j, a_b, b_b) = (b.konst_new(TY_I64, 0), b.slot(TY_I8), b.slot(TY_I8));
        let vlp = b.new_block();
        b.br(vlp); // fallthrough -> 0w
        b.place(vlp);
        b.op(OP_LOAD_IDX, TY_I8, 0, a_b, p_src, j);
        b.op(OP_LOAD_IDX, TY_I8, 0, b_b, p_dst, j);
        b.jmp_cmp(OP_JMP_NE, TY_I8, a_b, b_b, trap);
        b.op(OP_ADDI, TY_I64, 0, j, j, 1);
        b.jmp_cmp(OP_JMP_ULT, TY_I64, j, lim, vlp);
        write_ret(b, write, msg, 3, 0, Some(trap));
        t.exec_both(&m, "w53_copyn_memcpy_exec", "ok\n");
    }

    // 3. Selective per-call `far_calls` (Win #4): with `far_threshold = 200` and 3 near calls (`safe_reach = 178`),
    //    a close call (`dist < 178`) stays 1-word `bl` while a distant call (`dist >= 178`) widens to 3-word
    //    `adrp+add+blr`, producing strictly fewer bytes than global all-far AND bit-exact GPU==CPU output!
    {
        let mut m = ModuleBuf::new(&t.ctx, Caps { ops: 2048, funcs: 8, blocks: 32 }).unwrap();
        let (write, msg) = (m.import("_write"), m.add_rodata(b"ok\n", 1));
        let (far_callee, pad_fn, close_callee, dead_fn, main) =
            (m.declare_func(), m.declare_func(), m.declare_func(), m.declare_func(), m.declare_func());
        m.entry_func = main.0;
        {
            let mut b = FuncBuilder::new(&mut m, far_callee, 0);
            let x = b.param(TY_I64, 0);
            let r = b.slot(TY_I64);
            b.op(OP_ADDI, TY_I64, 0, r, x, 1);
            b.ret_val(TY_I64, r);
            b.finish();
        }
        {
            // ~240 words of live padding separating `far_callee` (at start) from `close_callee` & `main` (at end).
            let mut b = FuncBuilder::new(&mut m, pad_fn, 0);
            let mut acc = b.param(TY_I64, 0);
            let one = b.konst_new(TY_I64, 1);
            for _ in 0..80 {
                acc = b.bin_new(OP_ADD, TY_I64, acc, one);
            }
            b.ret_val(TY_I64, acc);
            b.finish();
        }
        {
            let mut b = FuncBuilder::new(&mut m, close_callee, 0);
            let x = b.param(TY_I64, 0);
            let r = b.slot(TY_I64);
            b.op(OP_ADDI, TY_I64, 0, r, x, 2);
            b.ret_val(TY_I64, r);
            b.finish();
        }
        {
            let mut b = FuncBuilder::new(&mut m, dead_fn, 0);
            b.ret();
            b.finish();
        }
        {
            let mut b = FuncBuilder::new(&mut m, main, 0);
            let trap = b.new_block();
            let v10 = b.konst_new(TY_I64, 10);
            // Far call: `main` -> `far_callee` (distance > 250 words >= safe_reach).
            b.op(OP_ARG, TY_I64, 0, 0, v10, 0);
            b.op(OP_CALL, TY_I64, 0, 0, far_callee.0, 0);
            let r1 = b.slot(TY_I64);
            b.op(OP_RETVAL, TY_I64, 0, r1, 0, 0);
            // Keep `pad_fn` live (also far from `main` -> widens too).
            b.op(OP_ARG, TY_I64, 0, 0, r1, 0);
            b.op(OP_CALL, TY_I64, 0, 0, pad_fn.0, 0);
            let r2 = b.slot(TY_I64);
            b.op(OP_RETVAL, TY_I64, 0, r2, 0, 0);
            // Close call: `main` -> `close_callee` (distance ~25 words << safe_reach -> stays 1-word `bl`!).
            b.op(OP_ARG, TY_I64, 0, 0, r2, 0);
            b.op(OP_CALL, TY_I64, 0, 0, close_callee.0, 0);
            let r3 = b.slot(TY_I64);
            b.op(OP_RETVAL, TY_I64, 0, r3, 0, 0);
            eq_const(&mut b, TY_I64, r3, 93, trap);
            write_ret(b, write, msg, 3, 0, Some(trap));
        }
        let mut ctx = MetalContext::empty().unwrap();
        let (be_sel, _) = Backend::new(&mut ctx, None).unwrap();
        let cpu_near = CpuBackend::new();
        let near_tm = cpu_near.compile(&m, &format!("{}/w53_sel_near_ref", dirs().1)).unwrap();
        let total_w = (near_tm.text_bytes / 4) as u32;
        // Set threshold slightly below `total_w`: `main -> far_callee` and `main -> pad_fn` cross `safe_reach`
        // (+16 B total), while `main -> close_callee` stays 1-word `bl` (0 B extra)!
        let thresh = total_w - 40;
        let be_sel = be_sel.far_call_threshold(thresh);
        let cpu_sel = CpuBackend::new().far_call_threshold(thresh);
        let cpu_sel_strip = CpuBackend::new().dead_strip(true).far_call_threshold(thresh);
        let sel_tm = cpu_sel.compile(&m, &format!("{}/w53_sel_far_ref", dirs().1)).unwrap();
        assert_eq!(
            sel_tm.text_bytes,
            near_tm.text_bytes + 2 * 8,
            "selective far_calls should widen only the 2 distant calls and keep close_callee near (near={} sel={} total_w={total_w} thresh={thresh})",
            near_tm.text_bytes,
            sel_tm.text_bytes
        );
        let (path, _) = both(&ctx, &be_sel, &cpu_sel, &m, "w53_sel_far_whole").expect("sel_far compiles");
        assert!(codesign_ok(&path) && run(&path) == (true, "ok\n".into()));
        let (gp, cp) = (format!("{}/w53_sel_far_strip", dirs().0), format!("{}/w53_sel_far_strip", dirs().1));
        be_sel.compile_stripped(&ctx, &m, &gp, true).unwrap();
        cpu_sel_strip.compile(&m, &cp).unwrap();
        assert_files_eq(&gp, &cp, "w53_sel_far_strip");
        assert!(codesign_ok(&cp) && run(&cp) == (true, "ok\n".into()));
    }
}

#[test]
fn wave53b_x9_base_patch_rd_const0_copy_and_16b_copyn_exec_and_match_cpu_twin() {
    let t = Twin::new();
    // 1. Exact word-count checks for all 5 Wave 53B wins:
    // - `OP_COPYN` 16 B aligned <= 504: `2w` (`ldp/stp x0,x1,[sp]`) + `1w` `ret` = `3w` (was `7w`, -57%!).
    exact_leaf(&t, "w53b_copyn16_fast", 3, (None, 4, 0), |b| {
        b.op(OP_COPYN, TY_I8, 0, 16, 0, 16);
        b.op(OP_RET, TY_I8, 1, 0, 0, 0);
    });
    // - `OP_MEMCPY` 16 B: `2w` setup + `2w` `ldr/str q0` = `4w`, `OP_MEMCPY` 24 B: `6w` + `1w` `ret` = `11w` (was `15w`).
    exact_leaf(&t, "w53b_memcpy16_24", 11, (None, 4, 0), |b| {
        let (p0, p1) = (b.slot(TY_PTR), b.slot(TY_PTR));
        b.op(OP_MEMCPY, TY_I8, 0, p0, p1, 16);
        b.op(OP_MEMCPY, TY_I8, 0, p0, p1, 24);
        b.op(OP_RET, TY_I8, 1, 0, 0, 0);
    });
    // - `OP_CONST 0` (`1w` `str zr`), direct-reg `OP_COPY` `ra->stack` (`1w` `str r{ra}`), `CAN_PATCH_RD` `OP_COPY`
    //   `stack->rd` (`1w` `ldr r{rd}`), `skip_x9_base_reg` `OP_LOAD` (`2w` `ldr r0,[x{ra}]; str`) & `OP_STORE` (`1w`
    //   `str x0,[x{rb},#16]` via Wave 54B `skip=2` `r0` forwarding), multi-`OP_NOP` fallthrough `OP_BR` (`0w`), +
    //   `OP_PARAM` (`1w`) + `OP_RET` (`1w`) = `8w` total!
    exact_leaf(&t, "w53b_density_bundle", 8, (None, 4, 0), |b| {
        let (p, s0, s1, s2, blk) = (b.slot(TY_PTR), b.slot(TY_I64), b.slot(TY_I64), b.slot(TY_I64), b.new_block());
        b.op(OP_PARAM, TY_PTR, ro(1), p, 0, 0);           // 1w: mov x12, x0
        b.op(OP_CONST, TY_I64, 0, s0, 0, 0);              // 1w: str xzr, [sp, #s0]
        b.op(OP_COPY, TY_I64, pack_ca(1), s1, p, 0);      // 1w: str x12, [sp, #s1]
        b.op(OP_COPY, TY_I64, ro(2), s2, s0, 0);          // 1w: ldr x13, [sp, #s0]
        b.op(OP_LOAD, TY_I64, pack_ca(1), s2, p, 8);      // 2w: ldr x0, [x12, #8]; str x0, [sp, #s2]
        b.op(OP_STORE, TY_I64, pack_cb(1), p, s2, 16);    // 1w: str x0, [x12, #16] (skip=2!)
        b.br(blk);                                        // 0w: fallthrough across OP_NOP
        b.op(OP_NOP, TY_I8, 0, 0, 0, 0);                  // 0w
        b.op(OP_NOP, TY_I8, 0, 0, 0, 0);                  // 0w
        b.place(blk);
        b.op(OP_RET, TY_I8, 1, 0, 0, 0);                  // 1w: ret
    });

    // 2. End-to-end execution of all 5 Wave 53B wins (GPU==CPU whole & stripped, codesign, native run).
    let mut m = ModuleBuf::new(&t.ctx, Caps { ops: 2048, funcs: 4, blocks: 64 }).unwrap();
    let (write, msg) = (m.import("_write"), m.add_rodata(b"ok\n", 1));
    let ro_tag = m.add_rodata(b"W53B", 4);
    let main = m.declare_func();
    m.entry_func = main.0;
    {
        let start = m.n_ops;
        let mut b = FuncBuilder::new(&mut m, main, 0);
        let trap = b.new_block();
        let buf = b.slot_bytes(128, 16);
        let dst = b.slot_bytes(128, 16);
        // Zero-store `OP_CONST 0` across I8, I16, I32, I64, F64 (verify non-zero sentinel overwritten with 0).
        let (z8, z16, z32, z64) = (b.konst_new(TY_I8, 0x5A), b.konst_new(TY_I16, 0x5A5A), b.konst_new(TY_I32, 0x5A5A5A5A), b.konst_new(TY_I64, 0x123456789ABCDEF0));
        b.op(OP_CONST, TY_I8, 0, z8, 0, 0);
        b.op(OP_CONST, TY_I16, 0, z16, 0, 0);
        b.op(OP_CONST, TY_I32, 0, z32, 0, 0);
        b.op(OP_CONST, TY_I64, 0, z64, 0, 0);
        eq_const(&mut b, TY_I8, z8, 0, trap);
        eq_const(&mut b, TY_I16, z16, 0, trap);
        eq_const(&mut b, TY_I32, z32, 0, trap);
        eq_const(&mut b, TY_I64, z64, 0, trap);

        // Cache `p_buf` in `x19` (`pack_fd(4)`) via direct-reg `OP_FRAMEADDR`; `p_dst` in `x20` (`pack_fd(5)`).
        let (p_buf, p_dst) = (b.slot(TY_PTR), b.slot(TY_PTR));
        b.op(OP_FRAMEADDR, TY_PTR, pack_fd(4), p_buf, buf, 0);
        b.op(OP_FRAMEADDR, TY_PTR, pack_fd(5), p_dst, dst, 0);

        // `OP_STORE` with cached `rb = x19` and stack value (skip `mov x9, x19`, patch `rn = 19`!) + `I128` store/load!
        let (v0, v1, v128) = (b.konst_new(TY_I64, 0x1111_2222_3333_4444), b.konst_new(TY_I64, 0x5555_6666_7777_8888), b.slot(TY_I128));
        b.op(OP_STORE, TY_I64, pack_cb(4), p_buf, v0, 0);
        b.op(OP_STORE, TY_I64, pack_cb(4), p_buf, v1, 8);
        // `OP_LOAD` `TY_I128` with cached `ra = x19` -> `v128`, then `OP_STORE` `TY_I128` at `p_buf + 16`!
        b.op(OP_LOAD, TY_I128, pack_ca(4), v128, p_buf, 0);
        b.op(OP_STORE, TY_I128, pack_cb(4), p_buf, v128, 16);
        // `OP_LOAD_IDX` (both scale 3 and mismatched scale 1) + `OP_STORE_IDX` with cached ptr `x19` & `CAN_PATCH_RD`!
        let (idx2, idx16, ld_r, ld_s) = (b.konst_new(TY_I64, 2), b.konst_new(TY_I64, 12), b.slot(TY_I64), b.slot(TY_I64));
        b.op(OP_LOAD_IDX, TY_I64, 3 | pack_ca(4) | ro(1), ld_r, p_buf, idx2); // x12 = *(p_buf + 16) = v0
        b.op(OP_COPY, TY_I64, pack_ca(1), ld_s, ld_r, 0);                     // 1w `str x12, [sp, #ld_s]`
        eq_const(&mut b, TY_I64, ld_s, 0x1111_2222_3333_4444, trap);
        b.op(OP_STORE_IDX, TY_I64, 1 | pack_cb(4), p_buf, v1, idx16);         // *(p_buf + 24) = v1
        let ld_check = b.slot(TY_I64);
        b.op(OP_LOAD, TY_I64, pack_ca(4), ld_check, p_buf, 24);
        eq_const(&mut b, TY_I64, ld_check, 0x5555_6666_7777_8888, trap);

        // `CAN_PATCH_RD` on `OP_GLOBALADDR` (rodata), `OP_COPY` (stack -> reg_only), `OP_ADDI` (stack -> reg_only),
        // AND `OP_COPY` forwarded (`skip == 1, body_len == 0` -> must still emit `mov r{rd}, r0`!).
        let (p_ro, b0, b0_s) = (b.slot(TY_PTR), b.slot(TY_I8), b.slot(TY_I8));
        b.op(OP_GLOBALADDR, TY_PTR, 1 | ro(1), p_ro, ro_tag, 0);              // 2w: adrp x0; add x12, x0, #lo
        b.op(OP_LOAD, TY_I8, pack_ca(1) | ro(2), b0, p_ro, 0);                // 1w: ldrb w13, [x12] = 'W'
        b.op(OP_COPY, TY_I8, pack_ca(2), b0_s, b0, 0);                        // 1w: strb w13, [sp, #b0_s]
        eq_const(&mut b, TY_I8, b0_s, b'W' as u64, trap);
        // Forwarded `OP_COPY` (`skip == 1` + `FLAG_REG_ONLY_D`):
        let (f_src, f_dst, f_out) = (b.slot(TY_I64), b.slot(TY_I64), b.slot(TY_I64));
        b.op(OP_ADDI, TY_I64, 0, f_src, ld_s, 1);                             // writes x0 & [sp, #f_src]
        b.op(OP_COPY, TY_I64, ro(3), f_dst, f_src, 0);                        // skip=1, body_len=0 -> `mov x14, x0`!
        b.op(OP_COPY, TY_I64, pack_ca(3), f_out, f_dst, 0);
        eq_const(&mut b, TY_I64, f_out, 0x1111_2222_3333_4445, trap);

        // `OP_COPYN` 16 B fast (`ldp/stp`), `OP_MEMCPY` 24 B (`q0` + 8B), `OP_MEMCPY` 55 B (`32+16+4+2+1`)!
        b.op(OP_COPYN, TY_I8, 0, dst, buf, 16);
        let (d0, d1) = (b.slot(TY_I64), b.slot(TY_I64));
        b.op(OP_LOAD, TY_I64, pack_ca(5), d0, p_dst, 0);
        b.op(OP_LOAD, TY_I64, pack_ca(5), d1, p_dst, 8);
        eq_const(&mut b, TY_I64, d0, 0x1111_2222_3333_4444, trap);
        eq_const(&mut b, TY_I64, d1, 0x5555_6666_7777_8888, trap);
        b.op(OP_STORE, TY_I64, pack_cb(4), p_buf, v0, 48);
        b.op(OP_MEMCPY, TY_I8, 0, p_dst, p_buf, 55);
        let d54 = b.slot(TY_I8);
        b.op(OP_LOAD, TY_I8, pack_ca(5), d54, p_dst, 54);
        eq_const(&mut b, TY_I8, d54, 0x11, trap);

        // Multi-`OP_NOP` fallthrough `OP_BR` -> 0w!
        let done = b.new_block();
        b.br(done);
        b.op(OP_NOP, TY_I8, 0, 0, 0, 0);
        b.op(OP_NOP, TY_I8, 0, 0, 0, 0);
        b.place(done);
        write_ret(b, write, msg, 3, 2, Some(trap));
        set_pro(&mut m, start, None, 5, 32);
    }
    t.exec_both(&m, "w53b_all_wins", "ok\n");
}

#[test]
fn wave54b_cached_non_reg_only_direct_const_patch_rd_and_store_fwd_match_cpu_twin() {
    let t = Twin::new();
    // 1. Exact word-count verification for all 4 Wave 54B Round-3 ARM64 wins:
    //    - Cached `!reg_only` `OP_CONST` (`2w`: `mov rd,#; str rd,[sp]`, was `3w`),
    //    - Cached `!reg_only` direct-reg `OP_ADD` (`2w`: `add rd,ra,rb; str rd,[sp]`, was `5w`),
    //      `OP_COPY` (`ra==rd` -> `1w` `str rd,[sp]`, `ra!=rd` -> `2w`, was `3w`),
    //      `OP_ICMP_EQ` (`3w`: `cmp; cset; strb`, was `5w`),
    //    - `CAN_PATCH_RD` without `FLAG_REG_ONLY_D` (`OP_COPY` stack->rd `2w`: `ldr rd; str rd`, was `3w`),
    //    - `OP_STORE` with `skip_x9_base_reg` + `r0` forwarding + `FLAG_DEAD_D` (`OP_CONST` `1w` + `OP_STORE` `1w` = `2w`, was `4w`),
    //    - + `OP_PARAM` (`1w`) + `OP_RET` (`1w`) = `16w` total (was `27w`, -41%!).
    exact_leaf(&t, "w54b_density_bundle", 16, (None, 4, 0), |b| {
        let (p, a, b_s, c, d, cmp_s, tmp) = (
            b.slot(TY_PTR),
            b.slot(TY_I64),
            b.slot(TY_I64),
            b.slot(TY_I64),
            b.slot(TY_I64),
            b.slot(TY_I8),
            b.slot(TY_I64),
        );
        b.op(OP_PARAM, TY_PTR, ro(1), p, 0, 0);                                   // 1w: mov x12, x0
        b.op(OP_CONST, TY_I64, pack_fd(2), a, 7, 0);                              // 2w: mov x13, #7; str x13, [sp, #a]
        b.op(OP_CONST, TY_I64, pack_fd(3), b_s, 35, 0);                           // 2w: mov x14, #35; str x14, [sp, #b_s]
        b.op(OP_ADD, TY_I64, pack_ca(2) | pack_cb(3) | pack_fd(2), a, a, b_s);    // 2w: add x13, x13, x14; str x13, [sp, #a]
        b.op(OP_COPY, TY_I64, pack_ca(2) | pack_fd(2), c, a, 0);                  // 1w: str x13, [sp, #c] (ra == rd!)
        b.op(OP_COPY, TY_I64, pack_fd(3), d, c, 0);                               // 2w: ldr x14, [sp, #c]; str x14, [sp, #d] (CAN_PATCH_RD !reg_only)
        b.op(OP_ICMP_EQ, TY_I64, pack_ca(2) | pack_cb(3) | pack_fd(13), cmp_s, a, d); // 3w: cmp; cset w15, eq; strb w15, [sp, #cmp_s]
        b.op(OP_CONST, TY_I64, FLAG_DEAD_D, tmp, 99, 0);                          // 1w: mov x0, #99 (store elided!)
        b.op(OP_STORE, TY_I64, pack_cb(1), p, tmp, 0);                            // 1w: str x0, [x12] (skip=2!)
        b.op(OP_RET, TY_I8, 1, 0, 0, 0);                                          // 1w: ret
    });

    // 2. End-to-end execution verifying BOTH cached registers AND mirrored stack slots (GPU==CPU bit-exact).
    let mut m = ModuleBuf::new(&t.ctx, Caps { ops: 2048, funcs: 4, blocks: 64 }).unwrap();
    let (write, msg) = (m.import("_write"), m.add_rodata(b"ok\n", 1));
    let f = m.declare_func();
    m.entry_func = f.0;
    let start = m.n_ops;
    let mut b = FuncBuilder::new(&mut m, f, 0);
    let trap = b.new_block();
    let buf = b.slot_bytes(64, 16);
    let p_buf = b.slot(TY_PTR);
    // Win 3: direct-reg `!reg_only` `OP_FRAMEADDR` -> both `x19` and `[sp, #p_buf]`.
    b.op(OP_FRAMEADDR, TY_PTR, pack_fd(4), p_buf, buf, 0);

    // Win 2: cached `!reg_only` `OP_CONST` across I8/I16/I32/I64 -> verify stack slot AND register!
    let (s8, s32, s64a, s64b) = (b.slot(TY_I8), b.slot(TY_I32), b.slot(TY_I64), b.slot(TY_I64));
    b.op(OP_CONST, TY_I8, pack_fd(1), s8, 0xAB, 0);
    b.op(OP_CONST, TY_I32, pack_fd(2), s32, 0x1234_5678, 0);
    b.op(OP_CONST, TY_I64, pack_fd(5), s64a, 100, 0);
    b.op(OP_CONST, TY_I64, pack_fd(6), s64b, 23, 0);
    eq_const(&mut b, TY_I8, s8, 0xAB, trap);
    eq_const(&mut b, TY_I32, s32, 0x1234_5678, trap);
    eq_const(&mut b, TY_I64, s64a, 100, trap);
    eq_const(&mut b, TY_I64, s64b, 23, trap);

    // Win 3: direct-reg `!reg_only` ALU (`OP_ADD`, `OP_SUB`, `OP_ADDI`, `OP_SHLI`, `OP_COPY` ra==rd & ra!=rd, `OP_ICMP_EQ`).
    let (sum, diff, cp_same, cp_diff, eq_res) =
        (b.slot(TY_I64), b.slot(TY_I64), b.slot(TY_I64), b.slot(TY_I64), b.slot(TY_I8));
    b.op(OP_ADD, TY_I64, pack_ca(5) | pack_cb(6) | pack_fd(5), sum, s64a, s64b); // x20 & [sp,#sum] = 123
    eq_const(&mut b, TY_I64, sum, 123, trap);
    b.op(OP_SUB, TY_I64, pack_ca(5) | pack_cb(6) | pack_fd(6), diff, sum, s64b); // x21 & [sp,#diff] = 100
    eq_const(&mut b, TY_I64, diff, 100, trap);
    b.op(OP_COPY, TY_I64, pack_ca(5) | pack_fd(5), cp_same, sum, 0);            // 1w: str x20, [sp,#cp_same] = 123
    b.op(OP_COPY, TY_I64, pack_ca(5) | pack_fd(3), cp_diff, sum, 0);            // 2w: mov x14, x20; str x14, [sp,#cp_diff] = 123
    eq_const(&mut b, TY_I64, cp_same, 123, trap);
    eq_const(&mut b, TY_I64, cp_diff, 123, trap);
    b.op(OP_ICMP_EQ, TY_I64, pack_ca(5) | pack_cb(3) | pack_fd(1), eq_res, cp_same, cp_diff);
    eq_const(&mut b, TY_I8, eq_res, 1, trap);

    // Win 1: `CAN_PATCH_RD` without `FLAG_REG_ONLY_D` (`OP_UDIV` stack+reg -> rd + [sp], plus forwarded `OP_COPY` fallback!).
    let (div_q, fwd_a, fwd_b) = (b.slot(TY_I64), b.slot(TY_I64), b.slot(TY_I64));
    b.op(OP_UDIV, TY_I64, pack_fd(2), div_q, cp_same, diff); // 123 / 100 = 1 -> both x13 and [sp,#div_q]
    eq_const(&mut b, TY_I64, div_q, 1, trap);
    // Forwarded `OP_COPY` (`skip == 1, skip_st == 0, body_len == 1` -> must NOT patch_rd; emits `str r0; mov rd, r0`!):
    b.op(OP_ADDI, TY_I64, 0, fwd_a, cp_same, 7);             // x0 & [sp,#fwd_a] = 130
    b.op(OP_COPY, TY_I64, pack_fd(3), fwd_b, fwd_a, 0);      // x14 & [sp,#fwd_b] = 130
    let fwd_chk = b.slot(TY_I64);
    b.op(OP_COPY, TY_I64, pack_ca(3), fwd_chk, fwd_b, 0);    // reads x14 directly
    eq_const(&mut b, TY_I64, fwd_b, 130, trap);
    eq_const(&mut b, TY_I64, fwd_chk, 130, trap);

    // Win 4: `OP_STORE` with `skip_x9_base_reg` + `skip=2` `r0` forwarding + `FLAG_DEAD_D` across I8, I64, F64!
    let (st_i8, st_i64, st_f64, ld_i8, ld_i64, ld_f64) =
        (b.slot(TY_I8), b.slot(TY_I64), b.slot(TY_F64), b.slot(TY_I8), b.slot(TY_I64), b.slot(TY_F64));
    b.op(OP_CONST, TY_I8, FLAG_DEAD_D, st_i8, 0x5E, 0);
    b.op(OP_STORE, TY_I8, pack_cb(4), p_buf, st_i8, 0);
    b.op(OP_CONST, TY_I64, FLAG_DEAD_D, st_i64, 0xDEAD_BEEF, 0xCAFE_BABE);
    b.op(OP_STORE, TY_I64, pack_cb(4), p_buf, st_i64, 8);
    let f1_bits = 1.5f64.to_bits();
    let f2_bits = 2.0f64.to_bits();
    let fsum_bits = 3.5f64.to_bits();
    let f1 = b.konst_new(TY_F64, f1_bits);
    let f2 = b.konst_new(TY_F64, f2_bits);
    b.op(OP_FADD, TY_F64, FLAG_DEAD_D, st_f64, f1, f2);
    b.op(OP_STORE, TY_F64, pack_cb(4), p_buf, st_f64, 16);
    // Also test non-`FLAG_DEAD_D` `OP_ADD` -> `OP_STORE` (both `[sp, #st_i64]` AND `[x19, #24]` written!):
    let live_add = b.slot(TY_I64);
    b.op(OP_ADD, TY_I64, 0, live_add, cp_same, diff); // 223 -> x0 & [sp,#live_add]
    b.op(OP_STORE, TY_I64, pack_cb(4), p_buf, live_add, 24);
    b.op(OP_LOAD, TY_I8, pack_ca(4), ld_i8, p_buf, 0);
    b.op(OP_LOAD, TY_I64, pack_ca(4), ld_i64, p_buf, 8);
    b.op(OP_LOAD, TY_F64, pack_ca(4), ld_f64, p_buf, 16);
    let ld_live = b.slot(TY_I64);
    b.op(OP_LOAD, TY_I64, pack_ca(4), ld_live, p_buf, 24);
    eq_const(&mut b, TY_I8, ld_i8, 0x5E, trap);
    eq_const(&mut b, TY_I64, ld_i64, 0xCAFE_BABE_DEAD_BEEF, trap);
    eq_const(&mut b, TY_I64, ld_f64, fsum_bits, trap);
    eq_const(&mut b, TY_I64, live_add, 223, trap);
    eq_const(&mut b, TY_I64, ld_live, 223, trap);

    write_ret(b, write, msg, 3, 3, Some(trap));
    set_pro(&mut m, start, None, 6, 48);
    t.exec_both(&m, "w54b_all_wins", "ok\n");
}

#[test]
fn wave55a_patch_ra_rb_ovf_w3_and_memcpy_fwd_match_cpu_twin() {
    let t = Twin::new();
    // 1. Exact word-count verification for all 3 Wave 55A Round-4 ARM64 wins:
    //    - `CAN_PATCH_RA` / `CAN_PATCH_RB`: half-cached `OP_ADD` (`3w`, was `4w`), `OP_SUB` (`3w`, was `4w`),
    //      composed `can_forward + CAN_PATCH_RB` `OP_SUB` (`2w`, was `4w`), both-cached stack-dest `OP_UDIV`
    //      (`2w`, was `4w`), both-cached + `CAN_PATCH_RD + RO` `OP_UDIV` (`1w`, was `3w`), half-cached `OP_ICMP_EQ`
    //      (`4w`, was `5w`), half-cached `OP_ADDOVF_U(sub=0)` (`5w`, was `6w`),
    //    - `can_forward_ovf_w3`: `OP_ADDOVF_U(sub=0) -> OP_JMPNZ` short (`1w`: `cbnz w3`, was `2w`),
    //    - `can_forward_memcpy_mask` + `FLAG_DEAD_D`: `OP_FRAMEADDR` (`1w`, was `2w`) -> `OP_MEMCPY(16)` (`3w`, direct `[x0]`),
    //    - + `OP_PARAM(1w)` + `OP_CONST(1w)` + `OP_RET(1w)` = `28w` total (was `43w`, -35%!).
    exact_leaf(&t, "w55a_density_bundle", 28, (None, 4, 0), |b| {
        let (a, b_s, d1, d2, d3, q, cmp_s, ovf, buf, dst_p, src_p) = (
            b.slot(TY_I64),
            b.slot(TY_I64),
            b.slot(TY_I64),
            b.slot(TY_I64),
            b.slot(TY_I64),
            b.slot(TY_I64),
            b.slot(TY_I8),
            b.slot_bytes(16, 8),
            b.slot_bytes(16, 16),
            b.slot(TY_PTR),
            b.slot(TY_PTR),
        );
        let done = b.new_block();
        b.op(OP_PARAM, TY_I64, ro(1), a, 0, 0);                                       // 1w
        b.op(OP_CONST, TY_I64, ro(2), b_s, 10, 0);                                    // 1w
        b.op(OP_ADD, TY_I64, pack_ca(1), d1, a, d2);                                  // 3w (CAN_PATCH_RA)
        b.op(OP_SUB, TY_I64, pack_cb(2), d2, q, b_s);                                 // 3w (CAN_PATCH_RB)
        b.op(OP_SUB, TY_I64, pack_cb(2), d3, d2, b_s);                                // 2w (can_forward + CAN_PATCH_RB)
        b.op(OP_UDIV, TY_I64, pack_ca(1) | pack_cb(2), q, a, b_s);                    // 2w (CAN_PATCH_RA + RB)
        b.op(OP_UDIV, TY_I64, pack_ca(1) | pack_cb(2) | ro(3), d3, a, b_s);           // 1w (RA + RB + RD + RO)
        b.op(OP_ICMP_EQ, TY_I64, pack_ca(1), cmp_s, a, q);                            // 4w (CAN_PATCH_RA)
        b.op(OP_ADDOVF_U, TY_I64, pack_ca(1), ovf, a, q);                             // 5w (CAN_PATCH_RA)
        b.op(OP_JMPNZ, TY_I8, 0, 0, ovf + 8, done.0);                                 // 1w (can_forward_ovf_w3)
        b.op(OP_FRAMEADDR, TY_PTR, FLAG_DEAD_D, dst_p, buf, 0);                       // 1w (store elided -> memcpy)
        b.op(OP_MEMCPY, TY_I8, 0, dst_p, src_p, 16);                                  // 4w (mov x9, x0)
        b.place(done);
        b.op(OP_RET, TY_I8, 1, 0, 0, 0);                                              // 1w
    });

    // 2. End-to-end native execution with poisoned stack slots on cached operands (GPU==CPU bit-exact).
    let mut m = ModuleBuf::new(&t.ctx, Caps { ops: 2048, funcs: 4, blocks: 64 }).unwrap();
    let (write, msg) = (m.import("_write"), m.add_rodata(b"ok\n", 1));
    let f = m.declare_func();
    m.entry_func = f.0;
    let start = m.n_ops;
    let mut b = FuncBuilder::new(&mut m, f, 0);
    let trap = b.new_block();

    // Poison stack slots while putting real values in cache regs x19(4), x20(5), x21(6).
    let (s_ra, s_rb, s_stk, s_u8_a, s_u8_b) =
        (b.slot(TY_I64), b.slot(TY_I64), b.slot(TY_I64), b.slot(TY_I8), b.slot(TY_I8));
    b.op(OP_CONST, TY_I64, 0, s_ra, 0xBAD1, 0);
    b.op(OP_CONST, TY_I64, 0, s_rb, 0xBAD2, 0);
    b.op(OP_CONST, TY_I64, ro(4), s_ra, 100, 0);    // x19 = 100 (stack still 0xBAD1!)
    b.op(OP_CONST, TY_I64, ro(5), s_rb, 7, 0);      // x20 = 7   (stack still 0xBAD2!)
    b.op(OP_CONST, TY_I64, 0, s_stk, 25, 0);        // stack = 25
    b.op(OP_CONST, TY_I8, 0, s_u8_a, 0xFE, 0);
    b.op(OP_CONST, TY_I8, ro(6), s_u8_a, 200, 0);   // w21 = 200 (stack still 0xFE!)
    b.op(OP_CONST, TY_I8, 0, s_u8_b, 100, 0);       // stack = 100

    // Half-cached & both-cached stack-dest ALU (I64 + I8 + UDIV + SDIV + composed can_forward + RB + RD).
    let (r_add, r_sub1, r_sub2, r_div1, r_div2, r_u8, r_cmp) = (
        b.slot(TY_I64),
        b.slot(TY_I64),
        b.slot(TY_I64),
        b.slot(TY_I64),
        b.slot(TY_I64),
        b.slot(TY_I8),
        b.slot(TY_I8),
    );
    b.op(OP_ADD, TY_I64, pack_ca(4), r_add, s_ra, s_stk);                             // 100 + 25 = 125
    b.op(OP_SUB, TY_I64, pack_cb(5), r_sub1, s_stk, s_rb);                            // 25 - 7 = 18
    b.op(OP_SUB, TY_I64, pack_cb(5), r_sub2, r_sub1, s_rb);                           // fwd(18) - 7 = 11
    b.op(OP_UDIV, TY_I64, pack_ca(4) | pack_cb(5), r_div1, s_ra, s_rb);               // 100 / 7 = 14
    b.op(OP_UDIV, TY_I64, pack_ca(4) | pack_cb(5) | pack_fd(1), r_div2, s_ra, s_rb);  // 14 -> x12 + [sp]
    b.op(OP_ADD, TY_I8, pack_ca(6), r_u8, s_u8_a, s_u8_b);                            // (200 + 100) as u8 = 44
    b.op(OP_ICMP_EQ, TY_I64, pack_ca(1), r_cmp, r_div2, r_div1);                      // x12(14) == [sp](14) -> 1
    eq_const(&mut b, TY_I64, r_add, 125, trap);
    eq_const(&mut b, TY_I64, r_sub1, 18, trap);
    eq_const(&mut b, TY_I64, r_sub2, 11, trap);
    eq_const(&mut b, TY_I64, r_div1, 14, trap);
    eq_const(&mut b, TY_I64, r_div2, 14, trap);
    eq_const(&mut b, TY_I8, r_u8, 44, trap);
    eq_const(&mut b, TY_I8, r_cmp, 1, trap);

    // Half-cached `OP_JMP_EQ` (`ra` cached, `rb` stack -> taken; `rb` cached, `ra` stack -> not taken).
    let (b_jeq1, b_jeq2) = (b.new_block(), b.new_block());
    b.op(OP_JMP_EQ, TY_I64, pack_ca(1), b_jeq1.0, r_div2, r_div1); // 14 == 14 -> taken
    b.br(trap);
    b.place(b_jeq1);
    b.op(OP_JMP_EQ, TY_I64, pack_cb(5), trap.0, r_div1, s_rb);     // 14 == 7 -> not taken
    b.br(b_jeq2);
    b.place(b_jeq2);

    // Win 2: `OP_ADDOVF_U` & `OP_MULOVF_S` (`sub=0`) -> `OP_JMPNZ` / `OP_JMPZ` `w3` flag forwarding!
    let (ovf_u, ovf_m, c_max, c_one, c_big) = (
        b.slot_bytes(16, 8),
        b.slot_bytes(16, 8),
        b.konst_new(TY_I64, u64::MAX),
        b.konst_new(TY_I64, 1),
        b.konst_new(TY_I64, 1u64 << 40),
    );
    let (b_ovf1, b_ovf2, b_ovf3) = (b.new_block(), b.new_block(), b.new_block());
    // Overflow = true: u64::MAX + 1 wraps to 0, flag = 1 -> JMPNZ taken!
    b.op(OP_ADDOVF_U, TY_I64, 0, ovf_u, c_max, c_one);
    b.op(OP_JMPNZ, TY_I8, 0, 0, ovf_u + 8, b_ovf1.0);
    b.br(trap);
    b.place(b_ovf1);
    eq_const(&mut b, TY_I64, ovf_u, 0, trap);
    // Overflow = false: 100 + 25 = 125 (half-cached RA!), flag = 0 -> JMPZ taken!
    b.op(OP_ADDOVF_U, TY_I64, pack_ca(4), ovf_u, s_ra, s_stk);
    b.op(OP_JMPZ, TY_I8, 0, 0, ovf_u + 8, b_ovf2.0);
    b.br(trap);
    b.place(b_ovf2);
    eq_const(&mut b, TY_I64, ovf_u, 125, trap);
    // `OP_MULOVF_S`: (1<<40) * (1<<40) overflows i64 -> flag = 1 -> JMPNZ taken!
    b.op(OP_MULOVF_S, TY_I64, 0, ovf_m, c_big, c_big);
    b.op(OP_JMPNZ, TY_I8, 0, 0, ovf_m + 8, b_ovf3.0);
    b.br(trap);
    b.place(b_ovf3);

    // Win 3: `OP_FRAMEADDR(FLAG_DEAD_D)` -> `OP_MEMCPY` forwarding `x0 -> x9` (dst) AND `x0 -> x10` (src)!
    let (src_buf, mid_buf, dst_buf, p_src, p_mid, p_dst) = (
        b.slot_bytes(24, 16),
        b.slot_bytes(24, 16),
        b.slot_bytes(24, 16),
        b.slot(TY_PTR),
        b.slot(TY_PTR),
        b.slot(TY_PTR),
    );
    b.frame_addr(p_src, src_buf);
    b.frame_addr(p_dst, dst_buf);
    let (v0, v1, v2) = (
        b.konst_new(TY_I64, 0x1122_3344_5566_7788),
        b.konst_new(TY_I64, 0x99AA_BBCC_DDEE_FF00),
        b.konst_new(TY_I64, 0xCAFE_BABE_DEAD_BEEF),
    );
    b.store(TY_I64, p_src, v0, 0);
    b.store(TY_I64, p_src, v1, 8);
    b.store(TY_I64, p_src, v2, 16);
    // Case A: `prev.d == curr.d` (`x0 -> x9`, store elided): copy `src_buf -> mid_buf`
    b.op(OP_FRAMEADDR, TY_PTR, FLAG_DEAD_D, p_mid, mid_buf, 0);
    b.op(OP_MEMCPY, TY_I8, 0, p_mid, p_src, 24);
    // Case B: `prev.d == curr.a` (`x0 -> x10`, store elided): copy `mid_buf -> dst_buf`
    b.op(OP_FRAMEADDR, TY_PTR, FLAG_DEAD_D, p_mid, mid_buf, 0);
    b.op(OP_MEMCPY, TY_I8, 0, p_dst, p_mid, 24);
    for (off, exp) in [(0u32, 0x1122_3344_5566_7788u64), (8, 0x99AA_BBCC_DDEE_FF00), (16, 0xCAFE_BABE_DEAD_BEEF)] {
        let got = b.slot(TY_I64);
        b.load(TY_I64, got, p_dst, off);
        eq_const(&mut b, TY_I64, got, exp, trap);
    }

    write_ret(b, write, msg, 3, 3, Some(trap));
    set_pro(&mut m, start, None, 6, 48);
    t.exec_both(&m, "w55a_all_wins", "ok\n");
}

#[test]
fn wave56_x9_direct_memcpy_neg_copyn_and_imm_direct_match_cpu_twin() {
    let t = Twin::new();
    // 1. Exact word-count verification for all 4 Wave 56 Round-5 ARM64 wins:
    //    - `OP_PARAM(1w)` + `OP_CONST(1w)` = `2w`
    //    - `OP_FRAMEADDR(FLAG_DEAD_D)` (`1w`) -> `OP_STORE` cached `ra` (`1w`: `str x12, [x0]`, was `3w`!)
    //    - `OP_FRAMEADDR(FLAG_DEAD_D)` (`1w`) -> `OP_STORE` uncached (`2w`: `ldr x1; str x1, [x0]`, was `3w`!)
    //    - stack-base `OP_STORE` cached `ra` (`2w`: `ldr x9; str x12, [x9]`, was `3w`!)
    //    - `OP_FRAMEADDR(FLAG_DEAD_D)` (`1w`) -> `OP_LOAD` + `CAN_PATCH_RD|RO` (`1w`: `ldr x14, [x0]`, was `3w`!)
    //    - `OP_FRAMEADDR(FLAG_DEAD_D)` (`1w`) -> `OP_LOAD_IDX` cached `rb` (`2w`: `ldr x0, [x0, x13, lsl #3]; str x0`, was `4w`!)
    //    - `OP_FRAMEADDR(FLAG_DEAD_D)` (`1w`) -> `OP_STORE_IDX` cached `ra` + `ri` (`1w`: `str x12, [x0, x13, lsl #3]`, was `4w`!)
    //    - `OP_NEG` (`CAN_PATCH_RA` via `Rm`) (`2w`: `neg x0, x12; str x0`, was `3w`!)
    //    - `OP_SHLI` (`direct_reg` stack-dest `rd == 0`) (`2w`: `lsl x0, x12, #5; str x0`, was `4w`!)
    //    - `OP_COPYN` direct `[sp, #imm]`: `4B` (`2w`), `8B` (`2w`), `16B` (`2w`), `24B` (`4w`), `32B` (`2w`) = `12w` (was `22w`!)
    //    - `OP_FRAMEADDR(FLAG_DEAD_D)` (`1w`) -> `OP_MEMCPY(24)` direct `[x0]` (`5w`, was `6w`!)
    //    - `OP_RET` (`1w`)
    //    Total = `2 + 2 + 3 + 2 + 2 + 3 + 2 + 2 + 2 + 12 + 6 + 1 = 39w` (was `67w`, -42%!).
    exact_leaf(&t, "w56_density_bundle", 39, (None, 4, 0), |b| {
        let (a, idx, stk, out_s, neg_s, sh_s, p_stk) = (
            b.slot(TY_I64),
            b.slot(TY_I64),
            b.slot(TY_I64),
            b.slot(TY_I64),
            b.slot(TY_I64),
            b.slot(TY_I64),
            b.slot(TY_PTR),
        );
        let (buf32_a, buf32_b, p_tmp) = (b.slot_bytes(32, 16), b.slot_bytes(32, 16), b.slot(TY_PTR));
        b.op(OP_PARAM, TY_I64, ro(1), a, 0, 0);                                       // 1w
        b.op(OP_CONST, TY_I64, ro(2), idx, 1, 0);                                     // 1w
        b.op(OP_FRAMEADDR, TY_PTR, FLAG_DEAD_D, p_tmp, buf32_a, 0);                   // 1w
        b.op(OP_STORE, TY_I64, pack_ca(1), p_tmp, a, 0);                              // 1w: str x12, [x0]
        b.op(OP_FRAMEADDR, TY_PTR, FLAG_DEAD_D, p_tmp, buf32_a, 0);                   // 1w
        b.op(OP_STORE, TY_I64, 0, p_tmp, stk, 8);                                     // 2w: ldr x1; str x1, [x0, #8]
        b.op(OP_STORE, TY_I64, pack_ca(1), p_stk, a, 0);                              // 2w: ldr x9; str x12, [x9]
        b.op(OP_FRAMEADDR, TY_PTR, FLAG_DEAD_D, p_tmp, buf32_a, 0);                   // 1w
        b.op(OP_LOAD, TY_I64, ro(3), out_s, p_tmp, 0);                                // 1w: ldr x14, [x0]
        b.op(OP_FRAMEADDR, TY_PTR, FLAG_DEAD_D, p_tmp, buf32_a, 0);                   // 1w
        b.op(OP_LOAD_IDX, TY_I64, 3 | pack_cb(2), out_s, p_tmp, idx);                 // 2w: ldr x0, [x0, x13, lsl #3]; str x0
        b.op(OP_FRAMEADDR, TY_PTR, FLAG_DEAD_D, p_tmp, buf32_a, 0);                   // 1w
        b.op(OP_STORE_IDX, TY_I64, 3 | pack_ca(1) | pack_fd(2), p_tmp, a, idx);       // 1w: str x12, [x0, x13, lsl #3]
        b.op(OP_NEG, TY_I64, pack_ca(1), neg_s, a, 0);                                // 2w: neg x0, x12; str x0
        b.op(OP_SHLI, TY_I64, pack_ca(1), sh_s, a, 5);                                // 2w: lsl x0, x12, #5; str x0
        b.op(OP_COPYN, TY_I8, 0, buf32_b, buf32_a, 4);                                // 2w
        b.op(OP_COPYN, TY_I8, 0, buf32_b, buf32_a, 8);                                // 2w
        b.op(OP_COPYN, TY_I8, 0, buf32_b, buf32_a, 16);                               // 2w
        b.op(OP_COPYN, TY_I8, 0, buf32_b, buf32_a, 24);                               // 4w
        b.op(OP_COPYN, TY_I8, 0, buf32_b, buf32_a, 32);                               // 2w
        b.op(OP_FRAMEADDR, TY_PTR, FLAG_DEAD_D, p_tmp, buf32_b, 0);                   // 1w
        b.op(OP_MEMCPY, TY_I8, 0, p_tmp, p_stk, 24);                                  // 5w: ldr x10; ldr q0; str q0, [x0]; ldr x1; str x1, [x0, #16]
        b.op(OP_RET, TY_I8, 1, 0, 0, 0);                                              // 1w
    });

    // 2. End-to-end native execution with poisoned stack slots verifying every Round-5 transform (GPU==CPU bit-exact).
    let mut m = ModuleBuf::new(&t.ctx, Caps { ops: 2048, funcs: 4, blocks: 64 }).unwrap();
    let (write, msg) = (m.import("_write"), m.add_rodata(b"ok\n", 1));
    let f = m.declare_func();
    m.entry_func = f.0;
    let start = m.n_ops;
    let mut b = FuncBuilder::new(&mut m, f, 0);
    let trap = b.new_block();

    let (buf_a, buf_b, buf_c) = (b.slot_bytes(32, 16), b.slot_bytes(32, 16), b.slot_bytes(32, 16));
    let (p_a, p_b, p_c, p_tmp) = (b.slot(TY_PTR), b.slot(TY_PTR), b.slot(TY_PTR), b.slot(TY_PTR));
    b.frame_addr(p_a, buf_a);
    b.frame_addr(p_b, buf_b);
    b.frame_addr(p_c, buf_c);

    // Poison stack slots while putting real values in cache regs x19(4), x20(5), x21(6).
    let (s_val, s_idx, s_stk) = (b.slot(TY_I64), b.slot(TY_I64), b.slot(TY_I64));
    b.op(OP_CONST, TY_I64, 0, s_val, 0xBAD1, 0);
    b.op(OP_CONST, TY_I64, 0, s_idx, 0xBAD2, 0);
    b.op(OP_CONST, TY_I64, ro(4), s_val, 0x1122_3344, 0x5566_7788); // x19 = 0x5566_7788_1122_3344
    b.op(OP_CONST, TY_I64, ro(5), s_idx, 2, 0);                     // x20 = 2
    b.op(OP_CONST, TY_I64, 0, s_stk, 0xCAFE_BABE, 0xDEAD_BEEF);     // stack = 0xDEAD_BEEF_CAFE_BABE

    // Win 1a: `fwd_x9_direct` + `OP_STORE` cached `ra` (`str x19, [x0]`) & uncached (`ldr x1; str x1, [x0, #8]`)
    b.op(OP_FRAMEADDR, TY_PTR, FLAG_DEAD_D, p_tmp, buf_a, 0);
    b.op(OP_STORE, TY_I64, pack_ca(4), p_tmp, s_val, 0);
    b.op(OP_FRAMEADDR, TY_PTR, FLAG_DEAD_D, p_tmp, buf_a, 0);
    b.op(OP_STORE, TY_I64, 0, p_tmp, s_stk, 8);
    // Win 1b: `fwd_x9_direct` + `OP_STORE_IDX` cached `ra` + cached `ri` (matched scale=3 AND mismatched scale=4!)
    b.op(OP_FRAMEADDR, TY_PTR, FLAG_DEAD_D, p_tmp, buf_a, 0);
    b.op(OP_STORE_IDX, TY_I64, 3 | pack_ca(4) | pack_fd(5), p_tmp, s_val, s_idx); // buf_a[16] = x19
    b.op(OP_CONST, TY_I64, ro(6), s_idx, 1, 0);                                   // x21 = 1
    b.op(OP_FRAMEADDR, TY_PTR, FLAG_DEAD_D, p_tmp, buf_a, 0);
    b.op(OP_STORE_IDX, TY_I64, 4 | pack_fd(6), p_tmp, s_stk, s_idx);              // buf_a[16] overwritten? wait: offset 1<<4=16 -> use +8 at buf_a[24]!
    let s_idx3 = b.slot(TY_I64);
    b.op(OP_CONST, TY_I64, ro(6), s_idx3, 3, 0);
    b.op(OP_FRAMEADDR, TY_PTR, FLAG_DEAD_D, p_tmp, buf_a, 0);
    b.op(OP_STORE_IDX, TY_I64, 3 | pack_fd(6), p_tmp, s_stk, s_idx3);             // buf_a[24] = s_stk
    // Restore buf_a[16] via stack-base `OP_STORE` cached `ra`
    b.op(OP_STORE, TY_I64, pack_ca(4), p_a, s_val, 16);                           // buf_a[16] = x19

    // Win 1c: `fwd_x9_direct` + `OP_LOAD` + `CAN_PATCH_RD` AND `OP_LOAD_IDX` cached `rb`!
    let (ld0, ld1, ld2, ld3) = (b.slot(TY_I64), b.slot(TY_I64), b.slot(TY_I64), b.slot(TY_I64));
    b.op(OP_FRAMEADDR, TY_PTR, FLAG_DEAD_D, p_tmp, buf_a, 0);
    b.op(OP_LOAD, TY_I64, pack_fd(1), ld0, p_tmp, 0);
    b.op(OP_FRAMEADDR, TY_PTR, FLAG_DEAD_D, p_tmp, buf_a, 0);
    b.op(OP_LOAD, TY_I64, 0, ld1, p_tmp, 8);
    b.op(OP_FRAMEADDR, TY_PTR, FLAG_DEAD_D, p_tmp, buf_a, 0);
    b.op(OP_LOAD_IDX, TY_I64, 3 | pack_cb(5), ld2, p_tmp, s_idx);
    b.op(OP_LOAD_IDX, TY_I64, 3 | pack_cb(6), ld3, p_a, s_idx3);
    eq_const(&mut b, TY_I64, ld0, 0x5566_7788_1122_3344, trap);
    eq_const(&mut b, TY_I64, ld1, 0xDEAD_BEEF_CAFE_BABE, trap);
    eq_const(&mut b, TY_I64, ld2, 0x5566_7788_1122_3344, trap);
    eq_const(&mut b, TY_I64, ld3, 0xDEAD_BEEF_CAFE_BABE, trap);

    // Win 2: `OP_MEMCPY` direct `[x0]` for BOTH `dst` (`mc_mask == 1`, `n = 24` with scalar tail using `x1`!)
    // and `src` (`mc_mask == 2`, `n = 24`), verifying `x0` is never clobbered by scalar tail!
    b.op(OP_FRAMEADDR, TY_PTR, FLAG_DEAD_D, p_tmp, buf_b, 0);
    b.op(OP_MEMCPY, TY_I8, 0, p_tmp, p_a, 24);
    b.op(OP_FRAMEADDR, TY_PTR, FLAG_DEAD_D, p_tmp, buf_b, 0);
    b.op(OP_MEMCPY, TY_I8, 0, p_c, p_tmp, 24);
    for (off, exp) in [(0u32, 0x5566_7788_1122_3344u64), (8, 0xDEAD_BEEF_CAFE_BABE), (16, 0x5566_7788_1122_3344)] {
        let g = b.slot(TY_I64);
        b.load(TY_I64, g, p_c, off);
        eq_const(&mut b, TY_I64, g, exp, trap);
    }

    // Win 3: `OP_NEG`/`OP_NOT` `CAN_PATCH_RA` (`Rm`) + stack-dest `direct_reg` `OP_SHLI`/`OP_LSHRI`/`OP_ANDI`/`OP_ORI`/`OP_XORI`
    let (r_neg, r_not, r_shl, r_lsr, r_and, r_or, r_xor) = (
        b.slot(TY_I64),
        b.slot(TY_I64),
        b.slot(TY_I64),
        b.slot(TY_I64),
        b.slot(TY_I64),
        b.slot(TY_I64),
        b.slot(TY_I64),
    );
    let s_42 = b.slot(TY_I64);
    b.op(OP_CONST, TY_I64, 0, s_42, 0xBAD3, 0);
    b.op(OP_CONST, TY_I64, ro(2), s_42, 42, 0); // x13 = 42
    b.op(OP_NEG, TY_I64, pack_ca(2), r_neg, s_42, 0);
    b.op(OP_NOT, TY_I64, pack_ca(2), r_not, s_42, 0);
    b.op(OP_SHLI, TY_I64, pack_ca(2), r_shl, s_42, 3);
    b.op(OP_LSHRI, TY_I64, pack_ca(2), r_lsr, s_42, 1);
    b.op(OP_ANDI, TY_I64, pack_ca(2), r_and, s_42, 15);
    b.op(OP_ORI, TY_I64, pack_ca(2), r_or, s_42, 64);
    b.op(OP_XORI, TY_I64, pack_ca(2), r_xor, s_42, 3);
    eq_const(&mut b, TY_I64, r_neg, (-42i64) as u64, trap);
    eq_const(&mut b, TY_I64, r_not, !42u64, trap);
    eq_const(&mut b, TY_I64, r_shl, 42 << 3, trap);
    eq_const(&mut b, TY_I64, r_lsr, 42 >> 1, trap);
    eq_const(&mut b, TY_I64, r_and, 42 & 15, trap);
    eq_const(&mut b, TY_I64, r_or, 42 | 64, trap);
    eq_const(&mut b, TY_I64, r_xor, 42 ^ 3, trap);

    // Win 4: `OP_COPYN` direct `[sp, #imm]` for `32B`, `24B`, `16B` (16B-aligned), `8B`, `4B`!
    let (cp_dst32, cp_dst24, cp_dst8, cp_dst4) =
        (b.slot_bytes(32, 16), b.slot_bytes(24, 8), b.slot(TY_I64), b.slot(TY_I32));
    b.op(OP_COPYN, TY_I8, 0, cp_dst32, buf_a, 32);
    b.op(OP_COPYN, TY_I8, 0, cp_dst24, buf_a, 24);
    b.op(OP_COPYN, TY_I8, 0, cp_dst8, buf_a, 8);
    b.op(OP_COPYN, TY_I8, 0, cp_dst4, buf_a, 4);
    eq_const(&mut b, TY_I64, cp_dst32, 0x5566_7788_1122_3344, trap);
    eq_const(&mut b, TY_I64, cp_dst32 + 24, 0xDEAD_BEEF_CAFE_BABE, trap);
    eq_const(&mut b, TY_I64, cp_dst24 + 16, 0x5566_7788_1122_3344, trap);
    eq_const(&mut b, TY_I64, cp_dst8, 0x5566_7788_1122_3344, trap);
    eq_const(&mut b, TY_I32, cp_dst4, 0x1122_3344, trap);

    write_ret(b, write, msg, 3, 3, Some(trap));
    set_pro(&mut m, start, None, 6, 48);
    t.exec_both(&m, "w56_all_wins", "ok\n");
}
