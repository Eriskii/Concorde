//! End-to-end cross-target lowering verification for Wave 40 (`aarch64-unknown-linux-gnu`,
//! `aarch64-unknown-linux-musl`, `aarch64-unknown-none`, and host `aarch64-apple-darwin`):
//!
//! - Verifies 0 errors and 0 reachable stubs when lowering the full 21-crate Linux `std` graph (`-gnu` & `-musl`)
//!   and `core` + `alloc` + `compiler_builtins` (`-none`).
//! - Verifies ELF unprefixed symbols (`main`, `rust_eh_personality`, `_R...`, `memcpy`, `_Unwind_Resume`, `syscall`,
//!   `_start`) vs Mach-O `_`-prefixed symbols (`_main`, `_rust_eh_personality`, `__R...`, `_memcpy`, `__Unwind_Resume`,
//!   `_syscall`).
//! - Verifies Standard AAPCS64 variadic calls (`OP_ARG` `x0..x7` / `OP_ARGF` `v0..v7` before 8-byte `OP_ARGSTK`) on
//!   Linux vs Darwin stack-only variadics (`OP_ARGSTK` for all variadic args) on macOS.
//!
//! Run serially (uses Metal GPU context for `ModuleBuf` allocation):
//! `cargo test --release -p concorde-lower --test cross_targets -- --test-threads=1`

use concorde_check::exec::{EnvLater, run_typed_beside};
use concorde_check::gpu::env;
use concorde_check::prep::{self, BodySrc, WorldRefs};
use concorde_check::session::{Provider, Session};
use concorde_codegen::ir::{Caps, ModuleBuf};
use concorde_codegen::opcodes::*;
use concorde_front::{Options, TargetSpec, run};
use concorde_load::UserCrate;
use concorde_lower::{Env, Opts, lower_all, opt_mode};
use concorde_resolve::consts::dk;
use std::path::PathBuf;
use std::time::Instant;

fn sysroot_library() -> (PathBuf, String) {
    let sysroot = std::env::var("CONCORDE_SYSROOT").unwrap_or_else(|_| {
        let out = std::process::Command::new("rustc")
            .args(["--print", "sysroot"])
            .output()
            .expect("rustc --print sysroot");
        assert!(out.status.success(), "rustc --print sysroot failed");
        String::from_utf8(out.stdout).expect("utf8 sysroot").trim().to_string()
    });
    (PathBuf::from(format!("{sysroot}/lib/rustlib/src/rust/library")), format!("{sysroot}/lib/rustlib/src/rust/"))
}

struct Lowered {
    m: ModuleBuf,
    st: concorde_lower::Stats,
}

fn lower_source(target: TargetSpec, src_code: &str, tag: &str) -> Lowered {
    let (library, strip) = sysroot_library();
    let dir = std::env::temp_dir().join(format!("concorde-lower-cross-{}-{tag}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp dir");
    let src_path = dir.join("main.rs");
    std::fs::write(&src_path, src_code).expect("write test source");

    let t0 = Instant::now();
    let threads = 8;
    let mut fopts = Options::new(&library);
    fopts.target = target;
    fopts.bodies = true;
    fopts.threads = threads;
    fopts.user = Some(UserCrate {
        name: "cross_probe".into(),
        root: src_path.clone(),
        edition: 2024,
        debug: true,
        features: vec![],
        cfgs: vec![],
    });
    let front = run(&fopts, t0).expect("front run");
    let mut world = front.into_world().expect("into_world");
    let user_krate = (world.corpus.specs.len() - 1) as u32;
    let dump = prep::dump_with_items(&world.corpus, &world.resolved, &world.lowered, &[]);
    let p = prep::prepare_world(&world, &dump, &[strip], threads);
    let mut bsrc = BodySrc::new(&world).expect("BodySrc::new");
    let refs = WorldRefs {
        corpus: &world.corpus,
        resolved: &world.resolved,
        ctx: &world.ctx,
        bodies: world.bodies.as_ref(),
        merged_old: &world.merged_old,
    };

    let all_defs: Vec<u32> = (0..p.sworld.defs.len() as u32)
        .filter(|&d| {
            matches!(p.sworld.kind(d), dk::FN | dk::ASSOC_FN | dk::CONST | dk::ASSOC_CONST | dk::STATIC)
                && p.sworld.kind(p.sworld.parent(d)) != dk::FOREIGN_MOD
        })
        .collect();
    let roots: Vec<u32> = all_defs.iter().copied().filter(|&d| p.sworld.gen_total[d as usize] == 0).collect();

    let batch = prep::prepare_batch(&mut world.ex, &refs, &dump, &mut bsrc, &p.facts, &p.sworld, &all_defs, threads)
        .expect("prepare_batch");
    let sig_consts = prep::prepare_sig_consts(&mut world.ex, &refs, &dump, &mut bsrc, &p.facts, &p.sworld, &|_| false)
        .expect("prepare_sig_consts");
    let body_defs: Vec<u32> = batch.bodies.iter().map(|b| b.def).collect();
    let later = EnvLater::new();
    let (typed_run, mut tcx) = std::thread::scope(|sc| {
        let (sw, tcx, defs_r, later_r) = (&p.sworld, &p.tcx, &body_defs, &later);
        sc.spawn(move || {
            env::build_beside_then(sw, tcx, defs_r, threads.clamp(1, 4), &|| false, &|t, e| {
                let _ = later_r.set(Some((t, e)));
            });
        });
        run_typed_beside(&p.facts, &p.sworld, &p.tcx, batch.bodies, threads, 4000, 64, Some(&later))
    });

    let mut sess = Session::new(&p.facts, &p.sworld);
    sess.fill_on(typed_run.typed, threads);
    sess.check_sig_consts(&mut tcx, sig_consts);
    let prov = Provider { ex: &world.ex, refs, dump: &dump, src: &bsrc };
    let adts = concorde_layout::AdtTable::build(&dump, &p.sworld);
    let m = ModuleBuf::new(&world.ctx, Caps { ops: 1 << 24, funcs: 1 << 18, blocks: 1 << 21 }).expect("ModuleBuf::new");
    let env = Env {
        facts: &p.facts,
        sworld: &p.sworld,
        dump: &dump,
        tcx,
        user_krate,
        user_file: src_path.display().to_string(),
        target,
        panic_abort: target.panic_abort_default,
        overflow_checks: true,
        libs: std::sync::Arc::from([]),
        ctx: Some(&world.ctx),
        adts: Some(adts),
        prior: None,
        ahead: None,
    };
    let opts = Opts {
        roots,
        keep_going: false,
        shards: 8,
        threads,
        import_check: None,
        keep: false,
        opt_mode: opt_mode::DEFAULT,
    };
    let (m, st) = lower_all(env, sess, prov, m, &opts).unwrap_or_else(|e| panic!("lower_all({}): {e}", target.triple));
    let _ = std::fs::remove_dir_all(&dir);
    Lowered { m, st }
}

const STD_AND_VARIADIC_SRC: &str = r#"
use std::collections::HashMap;
use std::cell::Cell;

thread_local! {
    static TLS_COUNTER: Cell<u64> = const { Cell::new(7) };
}

unsafe extern "C" {
    fn probe_variadic(fixed: i64, ...) -> i64;
}

#[unsafe(no_mangle)]
pub extern "C" fn call_variadic_regs(a: i64, b: i32, c: i8, d: f32) -> i64 {
    unsafe { probe_variadic(a, b, c, d) }
}

#[unsafe(no_mangle)]
pub extern "C" fn call_variadic_spill(x: i64) -> i64 {
    unsafe { probe_variadic(x, 1i64, 2i64, 3i64, 4i64, 5i64, 6i64, 7i64, 8i64, 9i64) }
}

fn main() {
    let mut map = HashMap::new();
    map.insert("hello", 42u64);
    let tls = TLS_COUNTER.with(|c| c.get());
    let mut v = vec![1u128, 2, 3];
    v.push(tls as u128 + map["hello"] as u128);
    let q = v[3] / 3;
    println!("sum={q}");
    if v.len() == 999 {
        let _ = call_variadic_regs(1, 2, -3, 4.5);
        let _ = call_variadic_spill(10);
    }
}
"#;

const BARE_METAL_SRC: &str = r#"
#![no_std]
#![no_main]

use core::panic::PanicInfo;

#[panic_handler]
fn panic(_info: &PanicInfo) -> ! {
    loop {}
}

#[unsafe(no_mangle)]
pub extern "C" fn helper_add(a: u64, b: u64) -> u64 {
    a.wrapping_add(b)
}

#[unsafe(no_mangle)]
pub extern "C" fn _start() -> ! {
    let mut acc = 0u64;
    let mut i = 0u64;
    while i < 10 {
        acc = helper_add(acc, i);
        i += 1;
    }
    let _ = core::hint::black_box(acc);
    loop {}
}
"#;

fn func_ops(m: &ModuleBuf, sym: &str) -> Vec<concorde_codegen::ir::Op> {
    let fid = m
        .names
        .iter()
        .position(|n| n.as_ref() == sym)
        .or_else(|| m.exports.iter().find(|(n, _)| n == sym).map(|&(_, f)| f as usize))
        .unwrap_or_else(|| panic!("function `{sym}` not found in module"));
    let plan = m.strip_plan.as_ref().expect("strip_plan populated by lower_all");
    let r = plan.of_id[fid] as usize;
    let start = plan.starts[r] as usize;
    let end = plan.starts.get(r + 1).copied().unwrap_or(m.n_ops as u32) as usize;
    m.ops()[start..end].to_vec()
}

fn assert_zero_reachable_stubs(target: TargetSpec, st: &concorde_lower::Stats) {
    let reachable: Vec<_> = st.stubs.iter().filter(|s| s.reachable).collect();
    assert!(
        reachable.is_empty(),
        "{}: expected 0 reachable stubs, got {}:\n{:#?}",
        target.triple,
        reachable.len(),
        &reachable[..reachable.len().min(10)]
    );
}

#[test]
fn linux_gnu_full_std_zero_stubs_elf_symbols_and_aapcs64_variadics() {
    let res = lower_source(TargetSpec::AARCH64_UNKNOWN_LINUX_GNU, STD_AND_VARIADIC_SRC, "linux_gnu");
    assert_zero_reachable_stubs(TargetSpec::AARCH64_UNKNOWN_LINUX_GNU, &res.st);

    // 1. Entry & personality & Rust v0 symbols are unprefixed on ELF.
    assert!(res.m.names.iter().any(|n| n.as_ref() == "main"), "ELF entry must be unprefixed `main`");
    assert!(!res.m.names.iter().any(|n| n.as_ref() == "_main"), "ELF must not emit `_main`");
    assert!(
        res.m.names.iter().any(|n| n.as_ref() == "rust_eh_personality"),
        "ELF personality must be unprefixed `rust_eh_personality`"
    );
    assert!(
        res.m.names.iter().any(|n| n.starts_with("_R") && !n.starts_with("__R")),
        "ELF v0 mangled symbols must start with `_R`, not `__R`"
    );
    assert!(
        !res.m.names.iter().any(|n| n.starts_with("__R")),
        "ELF must not emit Mach-O `__R` double-underscore Rust symbols"
    );
    assert!(res.m.exports.iter().any(|(s, _)| s == "call_variadic_regs"));
    assert!(!res.m.exports.iter().any(|(s, _)| s == "_call_variadic_regs"));

    // 2. Imported libc/compiler-rt symbols are unprefixed on ELF.
    assert!(res.m.imports.iter().any(|s| s == "probe_variadic"), "missing unprefixed `probe_variadic` import");
    assert!(!res.m.imports.iter().any(|s| s == "_probe_variadic"), "unexpected Mach-O `_probe_variadic` import");
    assert!(res.m.imports.iter().any(|s| s == "memcpy"), "missing unprefixed `memcpy` import");
    assert!(!res.m.imports.iter().any(|s| s == "_memcpy"), "unexpected Mach-O `_memcpy` import");
    assert!(res.m.imports.iter().any(|s| s == "_Unwind_Resume"), "missing unprefixed `_Unwind_Resume` import");
    assert!(!res.m.imports.iter().any(|s| s == "__Unwind_Resume"), "unexpected Mach-O `__Unwind_Resume` import");
    assert!(res.m.imports.iter().any(|s| s == "__udivti3"), "missing unprefixed `__udivti3` import");
    assert!(!res.m.imports.iter().any(|s| s == "___udivti3"), "unexpected Mach-O `___udivti3` import");

    // 3. Standard AAPCS64 variadics: `probe_variadic(a: i64, b: i32, c: i8, d: f32)` passes
    //    `a -> x0`, `b -> x1`, promoted `c: i32 -> x2`, promoted `d: f64 -> v0`, and ZERO `OP_ARGSTK`.
    //    (Note: `peephole` may stamp reg-cache bits above bit 2 in `o.flags`, so mask `o.flags & 7` for reg index.)
    let ops = func_ops(&res.m, "call_variadic_regs");
    let gpr_regs: Vec<u16> = ops.iter().filter(|o| o.code == OP_ARG).map(|o| o.flags & 7).collect();
    let fp_regs: Vec<(u8, u16)> = ops.iter().filter(|o| o.code == OP_ARGF).map(|o| (o.ty, o.flags & 7)).collect();
    let stk_ops: Vec<_> = ops.iter().filter(|o| o.code == OP_ARGSTK).collect();
    assert_eq!(gpr_regs, vec![0, 1, 2], "AAPCS64 variadic int args must go into x0, x1, x2");
    assert_eq!(fp_regs, vec![(TY_F64, 0)], "AAPCS64 variadic f32 must promote to f64 in v0");
    assert!(stk_ops.is_empty(), "AAPCS64 variadic args fitting in x0..x7/v0..v7 must not spill to stack");

    // 4. Standard AAPCS64 variadic spill (>8 int args): x0..x7 in regs, 9th & 10th on 8-byte stack slots (sub=0).
    let spill_ops = func_ops(&res.m, "call_variadic_spill");
    let spill_gprs: Vec<u16> = spill_ops.iter().filter(|o| o.code == OP_ARG).map(|o| o.flags & 7).collect();
    let spill_stk: Vec<(u16, u32)> =
        spill_ops.iter().filter(|o| o.code == OP_ARGSTK).map(|o| (o.flags & 7, o.b)).collect();
    assert_eq!(spill_gprs, vec![0, 1, 2, 3, 4, 5, 6, 7]);
    assert_eq!(spill_stk, vec![(0, 0), (0, 8)], "AAPCS64 variadic stack spill uses 8-byte words (sub=0)");
}

#[test]
fn linux_musl_full_std_zero_stubs_and_elf_symbols() {
    let res = lower_source(TargetSpec::AARCH64_UNKNOWN_LINUX_MUSL, STD_AND_VARIADIC_SRC, "linux_musl");
    assert_zero_reachable_stubs(TargetSpec::AARCH64_UNKNOWN_LINUX_MUSL, &res.st);
    assert!(res.m.names.iter().any(|n| n.as_ref() == "main"));
    assert!(!res.m.names.iter().any(|n| n.as_ref() == "_main"));
    assert!(res.m.imports.iter().any(|s| s == "probe_variadic"));
    assert!(!res.m.imports.iter().any(|s| s == "_probe_variadic"));
}

#[test]
fn bare_metal_aarch64_none_core_alloc_zero_stubs_and_start_entry() {
    let res = lower_source(TargetSpec::AARCH64_UNKNOWN_NONE, BARE_METAL_SRC, "bare_none");
    assert_zero_reachable_stubs(TargetSpec::AARCH64_UNKNOWN_NONE, &res.st);
    assert_eq!(
        res.m.names[res.m.entry_func as usize].as_ref(),
        "_start",
        "bare-metal entry_func must be named `_start`"
    );
    assert!(res.m.exports.iter().any(|(s, _)| s == "helper_add"), "ELF export must be unprefixed `helper_add`");
    assert!(!res.m.exports.iter().any(|(s, _)| s == "_helper_add"));
    assert!(res.m.personality.is_none(), "bare-metal no_std must not install a std EH personality");
    // Unreachable `core`/`alloc` roots may declare unprefixed libm/compiler-rt imports, but none may be `_`-prefixed
    // and `_start`'s reachable closure must have zero external calls.
    assert!(!res.m.imports.iter().any(|s| s == "_memcpy" || s == "___udivti3"), "unexpected Mach-O prefixed imports");
    let start_ops = func_ops(&res.m, "_start");
    assert!(!start_ops.iter().any(|o| o.code == OP_CALLEXT), "bare-metal `_start` must not emit external calls");
}

const X86_STD_SSE2_SYSV_SRC: &str = r#"
use std::arch::x86_64::*;
use std::cell::Cell;
use std::collections::HashMap;

thread_local! {
    static TLS_COUNTER: Cell<u64> = const { Cell::new(11) };
}

#[repr(C)]
pub struct BigRet {
    pub a: u64,
    pub b: u64,
    pub c: u64,
    pub d: u64,
}

unsafe extern "C" {
    fn probe_variadic(fixed: i64, ...) -> i64;
    fn probe_sret(x: i64, y: i64) -> BigRet;
}

#[unsafe(no_mangle)]
pub extern "C" fn call_variadic_regs(a: i64, b: i32, c: i8, d: f32) -> i64 {
    unsafe { probe_variadic(a, b, c, d) }
}

#[unsafe(no_mangle)]
pub extern "C" fn call_variadic_spill(x: i64) -> i64 {
    unsafe { probe_variadic(x, 1i64, 2i64, 3i64, 4i64, 5i64, 6i64, 7i64) }
}

#[unsafe(no_mangle)]
pub extern "C" fn call_sret_probe(x: i64, y: i64) -> u64 {
    let r = unsafe { probe_sret(x, y) };
    r.a.wrapping_add(r.d)
}

#[inline(never)]
fn eight_arg_internal(a: u64, b: u64, c: u64, d: u64, e: u64, f: u64, g: u64, h: u64) -> u64 {
    a.wrapping_add(b).wrapping_add(c).wrapping_add(d).wrapping_add(e).wrapping_add(f).wrapping_add(g).wrapping_add(h)
}

#[unsafe(no_mangle)]
pub extern "C" fn probe_sse2(buf: &[u8; 16], needle: i8) -> i32 {
    unsafe {
        let v = _mm_loadu_si128(buf.as_ptr() as *const __m128i);
        let n = _mm_set1_epi8(needle);
        let eq = _mm_cmpeq_epi8(v, n);
        let mx = _mm_max_epu8(v, n);
        let mn = _mm_min_epu8(v, n);
        let comb = _mm_or_si128(eq, _mm_and_si128(_mm_sub_epi8(mx, mn), _mm_srli_epi16(v, 1)));
        let _sh = _mm_slli_epi16(comb, 2);
        _mm_pause();
        let _id = __cpuid_count(0, 0);
        let _xcr = _xgetbv(0);
        _mm_movemask_epi8(comb)
    }
}

fn main() {
    let mut map = HashMap::new();
    map.insert("x86", 42u64);
    let tls = TLS_COUNTER.with(|c| c.get());
    let mut v = vec![1u128, 2, 3];
    v.push(tls as u128 + map["x86"] as u128);
    let q = v[3] / 3;
    let sum8 = eight_arg_internal(1, 2, 3, 4, 5, 6, 7, 8);
    let bytes = [1u8; 16];
    let mask = probe_sse2(&bytes, 1);
    println!("q={q} sum8={sum8} mask={mask}");
    if v.len() == 999 {
        let _ = call_variadic_regs(1, 2, -3, 4.5);
        let _ = call_variadic_spill(10);
        let _ = call_sret_probe(3, 4);
    }
}
"#;

fn assert_x86_module_invariants(target: TargetSpec, m: &ModuleBuf, sym_prefix: &str) {
    let plan = m.strip_plan.as_ref().expect("strip_plan");
    let ops = m.ops();
    for (r, &live) in plan.live.iter().enumerate() {
        if !live {
            continue;
        }
        let s = plan.starts[r] as usize;
        let e = plan.starts.get(r + 1).copied().unwrap_or(m.n_ops as u32) as usize;
        for o in &ops[s..e] {
            // Zero ARM64-only ops on x86_64.
            assert!(
                !matches!(o.code, OP_INSN | OP_VLD | OP_VST | OP_ZLD | OP_ZST),
                "{}: unexpected ARM64-only op code {} in live function",
                target.triple,
                o.code
            );
            // Strictly 6 GPR arg/param regs (`0..=5`) on SysV AMD64.
            if matches!(o.code, OP_ARG | OP_ARGS | OP_PARAM) {
                assert!(
                    (o.flags & 7) <= 5,
                    "{}: x86_64 op {} used GPR reg {} > 5",
                    target.triple,
                    o.code,
                    o.flags & 7
                );
            }
            // Callee-saved register-cache tags capped at 5 (`4, 5, 6, 7, 9`; never `10, 11, 12`).
            for t in [unpack_ca(o.flags), unpack_cb(o.flags), unpack_fd(o.flags)] {
                assert!(
                    !matches!(t, 10 | 11 | 12),
                    "{}: x86_64 peephole emitted ARM64-only callee-saved tag {t}",
                    target.triple
                );
            }
        }
    }

    // Check SysV AMD64 variadic `regs` call (`x0..x2`, `xmm0 f64`, `OP_CALLEXT.d == 1`, zero `OP_ARGSTK`).
    let regs_ops = func_ops(m, &format!("{sym_prefix}call_variadic_regs"));
    let gpr_regs: Vec<u16> = regs_ops.iter().filter(|o| o.code == OP_ARG).map(|o| o.flags & 7).collect();
    let fp_regs: Vec<(u8, u16)> = regs_ops.iter().filter(|o| o.code == OP_ARGF).map(|o| (o.ty, o.flags & 7)).collect();
    let stk_ops: Vec<_> = regs_ops.iter().filter(|o| o.code == OP_ARGSTK).collect();
    let callext = regs_ops.iter().find(|o| o.code == OP_CALLEXT).expect("OP_CALLEXT in call_variadic_regs");
    assert_eq!(gpr_regs, vec![0, 1, 2], "{}: SysV variadic ints must go into rdi, rsi, rdx", target.triple);
    assert_eq!(fp_regs, vec![(TY_F64, 0)], "{}: SysV variadic f32 must promote to f64 in xmm0", target.triple);
    assert!(stk_ops.is_empty(), "{}: SysV variadic args fitting in regs must not spill", target.triple);
    assert_eq!(callext.d, 1, "{}: SysV variadic OP_CALLEXT.d (al) must equal fp reg count (1)", target.triple);

    // Check SysV AMD64 variadic `spill` call (8 ints -> `0..=5` in regs, 7th & 8th on stack at 0, 8; `al == 0`).
    let spill_ops = func_ops(m, &format!("{sym_prefix}call_variadic_spill"));
    let spill_gprs: Vec<u16> = spill_ops.iter().filter(|o| o.code == OP_ARG).map(|o| o.flags & 7).collect();
    let spill_stk: Vec<u32> = spill_ops.iter().filter(|o| o.code == OP_ARGSTK).map(|o| o.b).collect();
    let spill_call = spill_ops.iter().find(|o| o.code == OP_CALLEXT).expect("OP_CALLEXT in call_variadic_spill");
    assert_eq!(spill_gprs, vec![0, 1, 2, 3, 4, 5], "{}: SysV uses 6 GPR arg regs", target.triple);
    assert_eq!(spill_stk, vec![0, 8], "{}: SysV 7th & 8th int args spill to stack[0, 8]", target.triple);
    assert_eq!(spill_call.d, 0, "{}: SysV variadic int-only call must set al=0", target.triple);

    // Check SysV AMD64 `sret` (`BigRet` 32B): hidden pointer in `rdi` (`0`), `x -> rsi` (`1`), `y -> rdx` (`2`).
    let sret_ops = func_ops(m, &format!("{sym_prefix}call_sret_probe"));
    let ce_idx = sret_ops.iter().position(|o| o.code == OP_CALLEXT).expect("OP_CALLEXT in call_sret_probe");
    let sret_gprs: Vec<u16> = sret_ops[..ce_idx].iter().filter(|o| o.code == OP_ARG).map(|o| o.flags & 7).collect();
    assert_eq!(sret_gprs, vec![0, 1, 2], "{}: SysV sret must take rdi (0) and shift args to rsi (1), rdx (2)", target.triple);
}

#[test]
fn x86_64_linux_gnu_full_std_sse2_sysv_zero_stubs() {
    let res = lower_source(TargetSpec::X86_64_UNKNOWN_LINUX_GNU, X86_STD_SSE2_SYSV_SRC, "x86_linux_gnu");
    assert_zero_reachable_stubs(TargetSpec::X86_64_UNKNOWN_LINUX_GNU, &res.st);
    assert!(res.m.names.iter().any(|n| n.as_ref() == "main"));
    assert!(!res.m.names.iter().any(|n| n.as_ref() == "_main"));
    assert!(res.m.names.iter().any(|n| n.as_ref() == "rust_eh_personality"));
    assert!(res.m.imports.iter().any(|s| s == "probe_variadic"));
    assert!(res.m.imports.iter().any(|s| s == "memcpy"));
    assert!(res.m.imports.iter().any(|s| s == "__udivti3"));
    assert_x86_module_invariants(TargetSpec::X86_64_UNKNOWN_LINUX_GNU, &res.m, "");
}

#[test]
fn x86_64_linux_musl_full_std_sse2_sysv_zero_stubs() {
    let res = lower_source(TargetSpec::X86_64_UNKNOWN_LINUX_MUSL, X86_STD_SSE2_SYSV_SRC, "x86_linux_musl");
    assert_zero_reachable_stubs(TargetSpec::X86_64_UNKNOWN_LINUX_MUSL, &res.st);
    assert!(res.m.names.iter().any(|n| n.as_ref() == "main"));
    assert!(!res.m.names.iter().any(|n| n.as_ref() == "_main"));
    assert_x86_module_invariants(TargetSpec::X86_64_UNKNOWN_LINUX_MUSL, &res.m, "");
}

#[test]
fn x86_64_apple_darwin_full_std_sse2_sysv_zero_stubs() {
    let res = lower_source(TargetSpec::X86_64_APPLE_DARWIN, X86_STD_SSE2_SYSV_SRC, "x86_darwin");
    assert_zero_reachable_stubs(TargetSpec::X86_64_APPLE_DARWIN, &res.st);
    assert!(res.m.names.iter().any(|n| n.as_ref() == "_main"));
    assert!(res.m.names.iter().any(|n| n.starts_with("__R")));
    assert!(res.m.imports.iter().any(|s| s == "_probe_variadic"));
    assert!(res.m.imports.iter().any(|s| s == "_memcpy"));
    assert!(res.m.imports.iter().any(|s| s == "___udivti3"));
    assert_x86_module_invariants(TargetSpec::X86_64_APPLE_DARWIN, &res.m, "_");
}

#[test]
fn darwin_host_preserves_macho_prefix_and_stack_only_variadics() {
    let res = lower_source(TargetSpec::HOST, STD_AND_VARIADIC_SRC, "darwin_host");
    assert_zero_reachable_stubs(TargetSpec::HOST, &res.st);

    // Mach-O `_` prefix preserved everywhere.
    assert!(res.m.names.iter().any(|n| n.as_ref() == "_main"));
    assert!(res.m.names.iter().any(|n| n.starts_with("__R")));
    assert!(res.m.exports.iter().any(|(s, _)| s == "_call_variadic_regs"));
    assert!(res.m.imports.iter().any(|s| s == "_probe_variadic"));
    assert!(res.m.imports.iter().any(|s| s == "_memcpy"));
    assert!(res.m.imports.iter().any(|s| s == "__Unwind_Resume"));
    assert!(res.m.imports.iter().any(|s| s == "___udivti3"));

    // Darwin ARM64 variadics: fixed `a -> x0`, all 3 variadic args on stack at offsets 0, 8, 16.
    let ops = func_ops(&res.m, "_call_variadic_regs");
    let gpr_regs: Vec<u16> = ops.iter().filter(|o| o.code == OP_ARG).map(|o| o.flags & 7).collect();
    let fp_regs: Vec<_> = ops.iter().filter(|o| o.code == OP_ARGF).collect();
    let stk_offs: Vec<u32> = ops.iter().filter(|o| o.code == OP_ARGSTK).map(|o| o.b).collect();
    assert_eq!(gpr_regs, vec![0], "Darwin variadics only pass fixed args in GPRs");
    assert!(fp_regs.is_empty(), "Darwin variadics must not pass variadic floats in v0..v7");
    assert_eq!(stk_offs, vec![0, 8, 16], "Darwin variadics pass all variadic args on 8-byte stack slots");
}
