//! The CPU twin must produce byte-identical executables to the GPU path. Run with `--test-threads=1` (GPU safety).

use std::process::Command;

use concorde_codegen::compile::Backend;
use concorde_codegen::cpu::CpuBackend;
use concorde_codegen::ir::ModuleBuf;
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

/// Compile with both back ends under the same file name; assert identical bytes (or identical errors).
fn both(ctx: &MetalContext, be: &Backend, cpu: &CpuBackend, m: &ModuleBuf, name: &str) -> Option<(String, Vec<u8>)> {
    let (g, c) = dirs();
    let (gp, cp) = (format!("{g}/{name}"), format!("{c}/{name}"));
    let rg = be.compile(ctx, m, &gp, true);
    let rc = cpu.compile(m, &cp);
    match (rg, rc) {
        (Ok(_), Ok(_)) => {
            let (a, b) = (std::fs::read(&gp).unwrap(), std::fs::read(&cp).unwrap());
            assert_eq!(a.len(), b.len(), "{name}: file sizes differ");
            if let Some(i) = a.iter().zip(&b).position(|(x, y)| x != y) {
                panic!("{name}: first differing byte at {i:#x} of {:#x}", a.len());
            }
            Some((cp, b))
        }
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

#[test]
fn demos_and_opcheck_identical_and_run() {
    let mut ctx = MetalContext::empty().unwrap();
    let (be, _) = Backend::new(&mut ctx, None).unwrap();
    let cpu = CpuBackend::new();
    type Mk = Box<dyn Fn(&MetalContext) -> Result<ModuleBuf, String>>;
    let progs: Vec<(&str, Mk, String)> = vec![
        ("hello", Box::new(demos::hello), "Hello, world!\n".into()),
        ("fib_sum", Box::new(demos::fib_sum), demos::fib_expected()),
        ("tree300", Box::new(|g| demos::tree(g, 300)), demos::tree_expected(300)),
        ("tree50k", Box::new(|g| demos::tree(g, 50_000)), demos::tree_expected(50_000)),
        ("opcheck", Box::new(|g| opcheck::build(g).map(|r| r.0)), "0\n".into()),
    ];
    for (name, mk, expect) in progs {
        let m = mk(&ctx).unwrap();
        let (path, _) = both(&ctx, &be, &cpu, &m, name).expect("compiles");
        assert!(codesign_ok(&path), "{name}: codesign");
        let (ok, out) = run(&path);
        assert!(ok, "{name}: exit");
        assert_eq!(out, expect, "{name}: output");
    }
}

#[test]
fn random_ir_identical() {
    let mut ctx = MetalContext::empty().unwrap();
    let (be, _) = Backend::new(&mut ctx, None).unwrap();
    let cpu = CpuBackend::new();
    let mut compiled = 0;
    for seed in 0..24u64 {
        let p = Params {
            funcs: 3 + (seed as usize % 7) * 20,
            ops_per_func: 40 + (seed as usize % 5) * 120,
            blocks_per_func: 6,
            wild_one_in: 0,
        };
        let m = random_module(&ctx, seed, &p).unwrap();
        assert!(both(&ctx, &be, &cpu, &m, &format!("rand{seed}")).is_some(), "seed {seed} should compile");
        compiled += 1;
    }
    // Wild fields: both must fail identically (same op index), or both succeed.
    let mut errors = 0;
    for seed in 100..160u64 {
        let p = Params { funcs: 6, ops_per_func: 200, blocks_per_func: 4, wild_one_in: 1500 };
        let m = random_module(&ctx, seed, &p).unwrap();
        if both(&ctx, &be, &cpu, &m, &format!("wild{seed}")).is_none() {
            errors += 1;
        }
    }
    eprintln!("random IR: {compiled} identical executables, {errors} identical errors");
    assert!(errors > 0, "wild mode should provoke some errors");
}

/// The unwind tables (`cg_unwind`): the landing-pad demo, then random modules given a personality and landing pads on
/// their calls (cleanup, catching or none).
#[test]
fn unwind_tables_identical() {
    let mut ctx = MetalContext::empty().unwrap();
    let (be, _) = Backend::new(&mut ctx, None).unwrap();
    let cpu = CpuBackend::new();
    let m = demos::landing_pads(&ctx).unwrap();
    assert!(both(&ctx, &be, &cpu, &m, "landing_pads").is_some());
    for seed in 0..12u64 {
        let p = Params {
            funcs: 3 + (seed as usize % 5) * 12,
            ops_per_func: 60 + (seed as usize % 4) * 90,
            blocks_per_func: 6,
            wild_one_in: 0,
        };
        let mut m = random_module(&ctx, seed, &p).unwrap();
        let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        let n_blocks = m.n_blocks as u64;
        for op in &mut m.ops.as_mut_slice()[..m.n_ops] {
            use concorde_codegen::opcodes::{OP_CALL, OP_CALLEXT, OP_CALLIND};
            if matches!(op.code, OP_CALL | OP_CALLIND | OP_CALLEXT) {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                op.b = match x % 4 {
                    0 | 1 => 0,
                    2 => (x >> 8) as u32 % n_blocks as u32 + 1,
                    _ => ((x >> 8) as u32 % n_blocks as u32 + 1) | concorde_codegen::ir::LPAD_CATCH,
                };
            }
        }
        m.set_personality(concorde_codegen::ir::FuncId(0));
        assert!(both(&ctx, &be, &cpu, &m, &format!("unwind{seed}")).is_some(), "seed {seed} should compile");
    }
}

/// The symbol table (`LC_SYMTAB`, `cg_unwind`'s symbol records): random modules with names on some of their functions,
/// with and without a personality; the symbols must be what `nm` lists, in code order, one per named function.
#[test]
fn symbol_table_identical() {
    let mut ctx = MetalContext::empty().unwrap();
    let (be, _) = Backend::new(&mut ctx, None).unwrap();
    let cpu = CpuBackend::new();
    for seed in 0..6u64 {
        let p = Params { funcs: 5 + seed as usize * 9, ops_per_func: 80, blocks_per_func: 4, wild_one_in: 0 };
        let mut m = random_module(&ctx, seed, &p).unwrap();
        m.names = (0..m.n_funcs).map(|f| if f % 3 == 1 { "".into() } else { format!("_f{f}_{seed}").into() }).collect();
        if seed % 2 == 1 {
            // No landing pads (random `b` fields are not block ids).
            for op in &mut m.ops.as_mut_slice()[..m.n_ops] {
                use concorde_codegen::opcodes::{OP_CALL, OP_CALLEXT, OP_CALLIND};
                if matches!(op.code, OP_CALL | OP_CALLIND | OP_CALLEXT) {
                    op.b = 0;
                }
            }
            m.set_personality(concorde_codegen::ir::FuncId(0));
        }
        let (path, _) = both(&ctx, &be, &cpu, &m, &format!("syms{seed}")).expect("compiles");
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

/// Ids past their tables (a function or block an op names, the entry function, a static's function, a landing pad):
/// both back ends fail with the same message, and neither reads past a table (the CPU twin would panic).
#[test]
fn bad_ids_fail_cleanly() {
    use concorde_codegen::ir::{FuncId, RelocTarget};
    use concorde_codegen::opcodes::{OP_BR, OP_CALL};
    let mut ctx = MetalContext::empty().unwrap();
    let (be, _) = Backend::new(&mut ctx, None).unwrap();
    let cpu = CpuBackend::new();
    let strip = CpuBackend::new().dead_strip(true);
    let p = Params { funcs: 6, ops_per_func: 200, blocks_per_func: 4, wild_one_in: 0 };
    type Break = Box<dyn Fn(&mut ModuleBuf)>;
    let first_op = |m: &mut ModuleBuf, code: u8| -> Option<usize> { m.ops().iter().position(|o| o.code == code) };
    let cases: Vec<(&str, Break)> = vec![
        (
            "call",
            Box::new(move |m| {
                let i = first_op(m, OP_CALL).unwrap();
                m.ops.as_mut_slice()[i].a = m.n_funcs as u32 + 7;
            }),
        ),
        (
            "br",
            Box::new(move |m| {
                let i = first_op(m, OP_BR).unwrap();
                m.ops.as_mut_slice()[i].a = m.n_blocks as u32 + 3;
            }),
        ),
        ("entry", Box::new(|m| m.entry_func = m.n_funcs as u32 + 1)),
        // (`add_reloc` refuses it; a frontend that writes the table itself might not.)
        (
            "reloc",
            Box::new(|m| {
                let target = RelocTarget::Func(FuncId(m.n_funcs as u32 + 2));
                m.relocs.push(concorde_codegen::ir::Reloc { at: 64, target, addend: 0 })
            }),
        ),
        (
            "pad",
            Box::new(move |m| {
                for op in &mut m.ops.as_mut_slice()[..m.n_ops] {
                    use concorde_codegen::opcodes::{OP_CALLEXT, OP_CALLIND};
                    if matches!(op.code, OP_CALL | OP_CALLIND | OP_CALLEXT) {
                        op.b = 0;
                    }
                }
                let i = first_op(m, OP_CALL).unwrap();
                m.ops.as_mut_slice()[i].b = m.n_blocks as u32 + 5;
                m.set_personality(FuncId(0));
            }),
        ),
    ];
    for (name, brk) in cases {
        // A module that has the ops the case breaks (a call, a branch).
        let mut m = (7..64u64)
            .map(|seed| random_module(&ctx, seed, &p).unwrap())
            .find(|m| [OP_CALL, OP_BR].iter().all(|&c| m.ops().iter().any(|o| o.code == c)))
            .unwrap();
        brk(&mut m);
        assert!(both(&ctx, &be, &cpu, &m, &format!("bad_{name}")).is_none(), "bad_{name} should fail on both paths");
        // The stripping twin fails too, or leaves the bad op out with its function (a landing pad of dead code).
        let (_, c) = dirs();
        let r = strip.compile(&m, &format!("{c}/bad_{name}_stripped"));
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

/// CPU path alone (no GPU kernels run): the self-checking op program must report zero failures.
#[test]
fn opcheck_runs_on_cpu_path() {
    let ctx = MetalContext::empty().unwrap();
    let (m, names) = opcheck::build(&ctx).unwrap();
    let (_, c) = dirs();
    let path = format!("{c}/opcheck_cpu_only");
    CpuBackend::new().compile(&m, &path).unwrap();
    eprintln!("opcheck: {} tests, {} ops", names.len(), m.n_ops);
    assert!(names.iter().any(|n| n.starts_with("cas ty4")) && names.iter().any(|n| n.starts_with("nand ty4")));
    assert!(codesign_ok(&path));
    let (ok, out) = run(&path);
    let fails: Vec<String> =
        out.lines().filter_map(|l| l.parse::<usize>().ok().and_then(|i| names.get(i)).cloned()).take(10).collect();
    assert!(ok, "exit status");
    assert_eq!(out, "0\n", "{} tests; failing: {fails:?}", names.len());
}

/// Atomics across four real threads, compiled by the CPU path.
#[test]
fn atomics_across_threads_cpu() {
    let ctx = MetalContext::empty().unwrap();
    let m = concorde_codegen::demos_mt::atomics(&ctx).unwrap();
    let (_, c) = dirs();
    let path = format!("{c}/atomics_mt");
    CpuBackend::new().compile(&m, &path).unwrap();
    assert!(codesign_ok(&path));
    for _ in 0..5 {
        let (ok, out) = run(&path);
        assert!(ok);
        assert_eq!(out, concorde_codegen::demos_mt::atomics_expected());
    }
}

/// Statics holding pointers (rebase fixups across three data pages) run under dyld with ASLR; thread-locals
/// give two threads separate values. CPU path only (no GPU kernels).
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
        let (head, last) = out.rsplit_once("\n").map(|_| out.trim_end().rsplit_once('\n').unwrap()).unwrap();
        assert_eq!(format!("{head}\n"), statics_expected());
        addrs.insert(last.to_string());
    }
    assert!(addrs.len() > 1, "ASLR should move the image between runs: {addrs:?}");
    let path = format!("{c}/tls");
    cpu.compile(&tls(&ctx).unwrap(), &path).unwrap();
    assert!(codesign_ok(&path));
    for _ in 0..5 {
        let (ok, out) = run(&path);
        assert!(ok, "tls exit");
        assert_eq!(out, tls_expected());
    }
}

/// First GPU run after the `cg_reloc` / `S_TVAR_A` kernel edits: tiny programs only. Run it alone with
/// `CONCORDE_GPU_MAX_MS=100`, then the rest. GPU output must equal the CPU twin's byte for byte, and run.
#[test]
fn tiny_gpu_smoke_dyn_features() {
    use concorde_codegen::demos_dyn::*;
    let mut ctx = MetalContext::empty().unwrap();
    let (be, _) = Backend::new(&mut ctx, None).unwrap();
    let cpu = CpuBackend::new();
    let m = statics(&ctx).unwrap();
    let (path, _) = both(&ctx, &be, &cpu, &m, "statics").unwrap();
    assert!(codesign_ok(&path));
    let (ok, out) = run(&path);
    assert!(ok && out.starts_with(&statics_expected()), "{out}");
    let m = tls(&ctx).unwrap();
    let (path, _) = both(&ctx, &be, &cpu, &m, "tls").unwrap();
    assert!(codesign_ok(&path));
    assert_eq!(run(&path).1, tls_expected());
    let m = concorde_codegen::demos_mt::atomics(&ctx).unwrap();
    let (path, _) = both(&ctx, &be, &cpu, &m, "atomics_mt").unwrap();
    assert!(codesign_ok(&path));
    assert_eq!(run(&path).1, concorde_codegen::demos_mt::atomics_expected());
    let m = concorde_codegen::demos_call::program(&ctx).unwrap();
    let (path, _) = both(&ctx, &be, &cpu, &m, "calls").unwrap();
    assert_eq!(run(&path).1, concorde_codegen::demos_call::expected());
}

/// C variadics (stack words) and a 12-argument internal call (I128 on the stack), CPU path.
#[test]
fn variadic_and_stack_args_cpu() {
    let ctx = MetalContext::empty().unwrap();
    let (_, c) = dirs();
    let path = format!("{c}/calls");
    CpuBackend::new().compile(&concorde_codegen::demos_call::program(&ctx).unwrap(), &path).unwrap();
    assert!(codesign_ok(&path));
    let (ok, out) = run(&path);
    assert!(ok);
    assert_eq!(out, concorde_codegen::demos_call::expected());
}

/// `imports_count` of the chained-fixups header in a Mach-O file.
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

/// Imports renamed after the fact to the same symbol (the driver binds every symbol libSystem lacks to `_abort`)
/// share one import-table entry: dyld looks up each entry at launch, so thousands of copies cost milliseconds of
/// startup. The GOT keeps one slot per import (two pages here) and the call through a renamed slot still works.
#[test]
fn duplicate_import_names_bound_once() {
    let mut ctx = MetalContext::empty().unwrap();
    let (be, _) = Backend::new(&mut ctx, None).unwrap();
    let cpu = CpuBackend::new();
    let mut m = demos::hello(&ctx).unwrap();
    assert_eq!(m.imports, ["_write"]);
    m.imports[0] = "_abort".into();
    for i in 0..3000 {
        m.imports.push(if i == 2500 { "_write".into() } else { "_abort".into() });
    }
    // The call goes through slot 2501, the second name of the table.
    let call = m.ops().iter().position(|op| op.code == concorde_codegen::opcodes::OP_CALLEXT).unwrap();
    m.ops.as_mut_slice()[call].a = 2501;
    let (path, bytes) = both(&ctx, &be, &cpu, &m, "dup_imports").expect("compiles");
    assert_eq!(chained_imports_count(&bytes), 2);
    assert!(codesign_ok(&path));
    let (ok, out) = run(&path);
    assert!(ok, "dup_imports: exit");
    assert_eq!(out, "Hello, world!\n");
}

/// GPU dead-stripping (`Backend::compile_stripped`) must produce byte-identical executables to
/// `CpuBackend::new().dead_strip(true)` (including unwind tables, symbols, dead data relocs, and ignored bad ops in
/// unreachable functions).
#[test]
fn dead_strip_gpu_matches_cpu_twin() {
    use concorde_codegen::builder::FuncBuilder;
    use concorde_codegen::ir::{Caps, RelocTarget};
    use concorde_codegen::opcodes::*;
    let mut ctx = MetalContext::empty().unwrap();
    let (be, _) = Backend::new(&mut ctx, None).unwrap();
    let cpu = CpuBackend::new().dead_strip(true);
    let (g, c) = dirs();
    let check_eq = |m: &ModuleBuf, name: &str, expect_out: Option<&str>| {
        let (gp, cp) = (format!("{g}/strip_{name}"), format!("{c}/strip_{name}"));
        be.compile_stripped(&ctx, m, &gp, true).unwrap_or_else(|e| panic!("{name}: GPU stripped failed: {e}"));
        cpu.compile_collect(m, &cp).unwrap_or_else(|e| panic!("{name}: CPU stripped failed: {e:?}"));
        let (a, b) = (std::fs::read(&gp).unwrap(), std::fs::read(&cp).unwrap());
        assert_eq!(a.len(), b.len(), "strip_{name}: file sizes differ");
        if let Some(i) = a.iter().zip(&b).position(|(x, y)| x != y) {
            panic!("strip_{name}: first differing byte at {i:#x} of {:#x}", a.len());
        }
        assert!(codesign_ok(&gp), "strip_{name}: codesign");
        if let Some(want) = expect_out {
            let (ok, out) = run(&gp);
            assert!(ok, "strip_{name}: exit");
            assert_eq!(out, want, "strip_{name}: output");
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
        let m = mk(&ctx).unwrap();
        check_eq(&m, name, want);
    }
    // Random modules with names (mix of live and dead functions; clear random call `b` fields so they aren't bogus
    // cross-function landing pad block ids).
    for seed in 0..8u64 {
        let p = Params { funcs: 12 + seed as usize * 6, ops_per_func: 80, blocks_per_func: 4, wild_one_in: 0 };
        let mut m = random_module(&ctx, seed, &p).unwrap();
        for op in &mut m.ops.as_mut_slice()[..m.n_ops] {
            if matches!(op.code, OP_CALL | OP_CALLIND | OP_CALLEXT) {
                op.b = 0;
            }
        }
        m.names = (0..m.n_funcs).map(|f| if f % 2 == 0 { format!("_sf{f}_{seed}").into() } else { "".into() }).collect();
        check_eq(&m, &format!("rand{seed}"), None);
    }
    // Dead data item pointing to a dead function + unemittable op in an unreachable function: GPU skips dead ops cleanly
    // and matches `CpuBackend::dead_strip(true).compile_collect` byte-for-byte.
    let mut m = ModuleBuf::new(&ctx, Caps { ops: 256, funcs: 4, blocks: 8 }).unwrap();
    let write = m.import("_write");
    let msg = m.add_rodata(b"ok\n", 1);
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
    b.load(TY_I64, v, p, 5); // unaligned offset: rejected if emitted, ignored because dead
    b.ret();
    b.finish();
    let mut b = FuncBuilder::new(&mut m, main, 0);
    let fd = b.konst_new(TY_I32, 1);
    let ptr = b.slot(TY_PTR);
    b.global_addr(ptr, true, msg);
    let n = b.konst_new(TY_I64, 3);
    b.call_ext(write, &[(TY_I32, fd), (TY_PTR, ptr), (TY_I64, n)], None);
    let rc = b.konst_new(TY_I32, 0);
    b.ret_val(TY_I32, rc);
    b.finish();
    check_eq(&m, "dead_bad", Some("ok\n"));

    // Sparse (< 50% live -> live-op compaction fast-path) with dead functions BEFORE and AFTER live functions, dead
    // data relocs pointing to both leading and trailing dead functions (`op_off[live_ops] == total[0]` in `cg_reloc`),
    // unwind tables + landing pads (`unwind_recs` remapping), branch blocks (`c_block_first`), and symbol names.
    let mut m = ModuleBuf::new(&ctx, Caps { ops: 2048, funcs: 32, blocks: 64 }).unwrap();
    let write = m.import("_write");
    let resume = m.import("__Unwind_Resume");
    let msg = m.add_rodata(b"compact\n", 1);
    let pers = m.declare_func();
    let dead_lead: Vec<_> = (0..8).map(|_| m.declare_func()).collect();
    let live_leaf = m.declare_func();
    let main = m.declare_func();
    let dead_tail: Vec<_> = (0..8).map(|_| m.declare_func()).collect();
    m.entry_func = main.0;
    let y = m.add_data(&[0; 24], 8);
    m.add_reloc(y, RelocTarget::Func(dead_lead[0]), 0);
    m.add_reloc(y + 8, RelocTarget::Func(dead_tail[7]), 0);
    m.data_items = vec![(y, 24)];
    let mut b = FuncBuilder::new(&mut m, pers, 0);
    b.ret();
    b.finish();
    for &df in &dead_lead {
        let mut b = FuncBuilder::new(&mut m, df, 0);
        for _ in 0..24 {
            let _ = b.konst_new(TY_I64, 0x1234_5678);
        }
        b.ret();
        b.finish();
    }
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
    let fd = b.konst_new(TY_I32, 1);
    let ptr = b.slot(TY_PTR);
    b.global_addr(ptr, true, msg);
    let n = b.konst_new(TY_I64, 8);
    b.call_ext(write, &[(TY_I32, fd), (TY_PTR, ptr), (TY_I64, n)], None);
    let rc = b.konst_new(TY_I32, 0);
    b.ret_val(TY_I32, rc);
    b.finish();
    for &df in &dead_tail {
        let mut b = FuncBuilder::new(&mut m, df, 0);
        for _ in 0..24 {
            let _ = b.konst_new(TY_I64, 0xdead_beef);
        }
        b.ret();
        b.finish();
    }
    m.set_personality(pers);
    m.names = (0..m.n_funcs).map(|f| format!("_cf{f}").into()).collect();
    check_eq(&m, "sparse_compact", Some("compact\n"));
    // Repeat on the same `Backend` (alternating unstripped and stripped) to verify persistent `Scratch` reuse & zeroing.
    let (gp, cp) = (format!("{g}/sparse_full"), format!("{c}/sparse_full"));
    be.compile(&ctx, &m, &gp, true).unwrap();
    CpuBackend::new().compile(&m, &cp).unwrap();
    assert_eq!(std::fs::read(&gp).unwrap(), std::fs::read(&cp).unwrap());
    check_eq(&m, "sparse_compact_reuse", Some("compact\n"));
}
