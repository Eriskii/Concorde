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
use concorde_lower::{CrateKind, Env, Opts, lower_all, opt_mode};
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
    lower_source_with_kind(target, src_code, tag, false, CrateKind::Bin)
}

fn lower_source_inner(target: TargetSpec, src_code: &str, tag: &str, user_only_roots: bool) -> Lowered {
    lower_source_with_kind(target, src_code, tag, user_only_roots, CrateKind::Bin)
}

fn lower_source_with_kind(
    target: TargetSpec,
    src_code: &str,
    tag: &str,
    user_only_roots: bool,
    crate_kind: CrateKind,
) -> Lowered {
    try_lower_source_with_kind(target, src_code, tag, user_only_roots, crate_kind)
        .unwrap_or_else(|e| panic!("lower_all({}): {e}", target.triple))
}

fn try_lower_source_with_kind(
    target: TargetSpec,
    src_code: &str,
    tag: &str,
    user_only_roots: bool,
    crate_kind: CrateKind,
) -> Result<Lowered, String> {
    try_lower_source_with_mode(target, src_code, tag, user_only_roots, crate_kind, opt_mode::DEFAULT)
}

fn try_lower_source_with_mode(
    target: TargetSpec,
    src_code: &str,
    tag: &str,
    user_only_roots: bool,
    crate_kind: CrateKind,
    mode: u8,
) -> Result<Lowered, String> {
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
            (matches!(p.sworld.kind(d), dk::FN | dk::ASSOC_FN | dk::CONST | dk::ASSOC_CONST | dk::STATIC)
                || (p.sworld.kind(d) == dk::FIELD && p.facts.krate.get(d as usize) == Some(&user_krate)))
                && p.sworld.kind(p.sworld.parent(d)) != dk::FOREIGN_MOD
        })
        .collect();
    let roots: Vec<u32> = all_defs
        .iter()
        .copied()
        .filter(|&d| {
            p.sworld.kind(d) != dk::FIELD
                && p.sworld.gen_total[d as usize] == 0
                && (!user_only_roots || p.facts.krate.get(d as usize) == Some(&user_krate))
        })
        .collect();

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
        crate_kind,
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
        opt_mode: mode,
    };
    let res = lower_all(env, sess, prov, m, &opts);
    let _ = std::fs::remove_dir_all(&dir);
    res.map(|(m, st)| Lowered { m, st })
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

const WAVE42_FAST_PATHS_SRC: &str = r#"
use core::mem::ManuallyDrop;
use core::pin::Pin;
use core::ptr::{self, NonNull};

#[unsafe(no_mangle)]
pub extern "C" fn probe_zero_call_fast_paths(x: u32, y: u64, ptr_slice: &[u8]) -> u64 {
    let a = u32::from_be(u32::from_le(x.to_le()).swap_bytes().to_be());
    let b = u64::from_le_bytes(y.to_le_bytes()).to_le();
    let mut val = b.wrapping_add(a as u64);
    let mut p = Pin::new(&mut val);
    let r = *p.as_ref().get_ref();
    *p.as_mut().get_mut() = r.wrapping_add(1);
    let md = ManuallyDrop::new(val);
    let nn = NonNull::from_ref(&*md);
    let raw = nn.as_ptr();
    let back = unsafe { *raw };
    let mut sum = back;
    let mut it = ptr_slice.iter();
    while let Some(&byte) = it.next() {
        sum = sum.wrapping_add(byte as u64);
    }
    let _ = ManuallyDrop::into_inner(md);
    sum
}

fn main() {
    // 1. Endianness & byte-swap across all integer & float widths.
    assert_eq!(0x12u8.to_le(), 0x12);
    assert_eq!(u8::from_le(0x34), 0x34);
    assert_eq!(0x12u8.swap_bytes(), 0x12);
    assert_eq!(0x1234u16.to_le(), 0x1234);
    assert_eq!(u16::from_le(0x1234), 0x1234);
    assert_eq!(0x1234u16.swap_bytes(), 0x3412);
    assert_eq!(0x1234u16.to_be(), 0x3412);
    assert_eq!(u16::from_be(0x3412), 0x1234);
    assert_eq!(0x1234_5678u32.swap_bytes(), 0x7856_3412);
    assert_eq!(0x0102_0304_0506_0708u64.swap_bytes(), 0x0807_0605_0403_0201);
    assert_eq!(
        0x0102_0304_0506_0708_090a_0b0c_0d0e_0f10u128.swap_bytes(),
        0x100f_0e0d_0c0b_0a09_0807_0605_0403_0201u128
    );
    assert_eq!(u32::from_le_bytes(0x1122_3344u32.to_le_bytes()), 0x1122_3344);
    assert_eq!(u32::from_be_bytes(0x1122_3344u32.to_be_bytes()), 0x1122_3344);
    assert_eq!(0x1122_3344u32.to_be_bytes(), [0x11, 0x22, 0x33, 0x44]);
    assert_eq!(0x1122_3344u32.to_le_bytes(), [0x44, 0x33, 0x22, 0x11]);
    assert_eq!(f32::from_le_bytes(3.5f32.to_le_bytes()), 3.5f32);
    assert_eq!(f64::from_le_bytes((-42.25f64).to_le_bytes()), -42.25f64);

    // 2. Pin (thin &mut, Box<T>, and fat &mut dyn Display), ManuallyDrop, NonNull, core::ptr.
    let mut v = 7u64;
    let mut p = Pin::new(&mut v);
    assert_eq!(*p.as_ref().get_ref(), 7);
    *p.as_mut().get_mut() = 99;
    assert_eq!(*Pin::into_inner(p), 99);

    let mut boxed: Pin<Box<u64>> = Box::pin(123u64);
    assert_eq!(*boxed.as_ref().get_ref(), 123);
    *boxed.as_mut().get_mut() = 456;
    assert_eq!(*boxed, 456);

    let mut disp_val = 77u32;
    let disp_ref: &mut dyn core::fmt::Display = &mut disp_val;
    let mut fat_pin = unsafe { Pin::new_unchecked(disp_ref) };
    assert_eq!(format!("{}", fat_pin.as_ref().get_ref()), "77");
    assert_eq!(format!("{}", unsafe { fat_pin.as_mut().get_unchecked_mut() }), "77");

    let mut md = ManuallyDrop::new(String::from("hello"));
    md.push_str("!");
    assert_eq!(&*md, "hello!");
    assert_eq!(ManuallyDrop::into_inner(md), "hello!");

    let arr = [10u32, 20, 30, 40];
    let p0 = ptr::from_ref(&arr[0]);
    let p2 = unsafe { p0.add(2) };
    assert_eq!(unsafe { *p2 }, 30);
    assert_eq!(unsafe { *p2.sub(1) }, 20);
    assert_eq!(unsafe { *(p0.byte_add(12) as *const u32) }, 40);
    let nn = unsafe { NonNull::new_unchecked(p0 as *mut u32) };
    assert_eq!(unsafe { *nn.add(3).as_ptr() }, 40);
    assert_eq!(ptr::without_provenance::<u8>(0).addr(), 0);
    assert!(ptr::without_provenance_mut::<u8>(0).is_null());

    // 3. slice::Iter & slice::IterMut: empty, forward, backward, interleaved, and ZST!
    let empty: &[u32] = &[];
    let mut eit = empty.iter();
    assert_eq!(eit.next(), None);
    assert_eq!(eit.next_back(), None);
    assert_eq!(eit.next(), None);

    let mut nums = [1u32, 2, 3, 4, 5];
    for x in nums.iter_mut() {
        *x *= 10;
    }
    let mut it = nums.iter();
    assert_eq!(it.next(), Some(&10));
    assert_eq!(it.next_back(), Some(&50));
    assert_eq!(it.next(), Some(&20));
    assert_eq!(it.next_back(), Some(&40));
    assert_eq!(it.next(), Some(&30));
    assert_eq!(it.next(), None);
    assert_eq!(it.next_back(), None);

    let mut zsts = [(); 7];
    assert_eq!(zsts.iter().count(), 7);
    assert_eq!(zsts.iter().rev().count(), 7);
    assert_eq!(zsts.iter_mut().count(), 7);

    // 4. Vec::push growth, 16B pairs, ZST, needs_drop, Vec::extend_from_slice, String::push_str & push!
    let mut vb: Vec<u8> = Vec::new();
    for i in 0..500u32 {
        vb.push((i & 0xFF) as u8);
    }
    assert_eq!(vb.len(), 500);
    assert!(vb.capacity() >= 500);
    assert_eq!(vb[0], 0);
    assert_eq!(vb[255], 255);
    assert_eq!(vb[499], (499 & 0xFF) as u8);

    let mut vp: Vec<(u64, u64)> = Vec::with_capacity(2);
    for i in 0..25u64 {
        vp.push((i, i * 10));
    }
    assert_eq!(vp.len(), 25);
    assert_eq!(vp[24], (24, 240));

    let mut vz: Vec<()> = Vec::new();
    for _ in 0..1000 {
        vz.push(());
    }
    assert_eq!(vz.len(), 1000);
    assert_eq!(vz.capacity(), usize::MAX);

    let mut vs: Vec<String> = Vec::new();
    for i in 0..12 {
        vs.push(format!("s{i}"));
    }
    assert_eq!(vs.len(), 12);
    assert_eq!(vs[11], "s11");

    let mut buf: Vec<u8> = Vec::new();
    buf.extend_from_slice(&[]);
    assert_eq!(buf.capacity(), 0);
    buf.extend_from_slice(b"hello");
    buf.extend_from_slice(b" ");
    buf.extend_from_slice(b"world");
    for _ in 0..40 {
        buf.extend_from_slice(b"!");
    }
    assert_eq!(&buf[..11], b"hello world");
    assert_eq!(buf.len(), 51);

    let mut s = String::new();
    s.push_str("");
    assert_eq!(s.capacity(), 0);
    s.push_str("abc");
    s.push('!');
    s.push('é');
    s.push('🚀');
    for _ in 0..40 {
        s.push('x');
    }
    s.push_str("_end");
    assert!(s.starts_with("abc!é🚀"));
    assert!(s.ends_with("_end"));
    assert_eq!(s.len(), 3 + 1 + 2 + 4 + 40 + 4);

    let r = probe_zero_call_fast_paths(0x0102_0304, 10, &[1, 2, 3, 4]);
    assert_eq!(r, 10 + 0x0403_0201 + 1 + 10);
}
"#;

#[test]
fn wave42_fast_paths_growth_zst_and_wrappers_execute_exact() {
    let res = lower_source_inner(TargetSpec::HOST, WAVE42_FAST_PATHS_SRC, "w42_fast_paths", true);
    assert_zero_reachable_stubs(TargetSpec::HOST, &res.st);

    // Verify `probe_zero_call_fast_paths` emits ZERO `OP_CALL` ops (all endian, Pin, ManuallyDrop, NonNull,
    // and `slice::Iter::next` ops lowered inline without function calls).
    let probe_ops = func_ops(&res.m, "_probe_zero_call_fast_paths");
    let call_cnt = probe_ops.iter().filter(|o| o.code == OP_CALL || o.code == OP_CALLIND).count();
    assert_eq!(call_cnt, 0, "probe_zero_call_fast_paths should have 0 OP_CALL/OP_CALLIND, found {call_cnt}");

    // Compile & execute on host ARM64 to prove 100% runtime exactness (growth, ZST, UTF-8, Pin<Box>, fat Pin).
    let bin = std::env::temp_dir().join(format!("concorde-w42-fast-paths-{}", std::process::id()));
    let bin_s = bin.to_string_lossy().to_string();
    concorde_codegen::cpu::CpuBackend::new().dead_strip(true).compile(&res.m, &bin_s).expect("compile w42 fast paths binary");
    let out = std::process::Command::new(&bin).output().expect("run w42 fast paths binary");
    let _ = std::fs::remove_file(&bin);
    assert!(
        out.status.success(),
        "w42 fast paths binary failed ({:?}):\nstdout: {}\nstderr: {}",
        out.status,
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr),
    );
}

const X86_EXT_INTRINSICS_SRC: &str = r#"
use core::arch::x86_64::*;

#[target_feature(enable = "sse3,ssse3,sse4.1,sse4.2,avx2,aes,sha,pclmulqdq,vpclmulqdq,f16c,adx")]
unsafe fn exercise_all(a: __m128i, b: __m128i, p: *const __m128i, f1: __m128, f2: __m128) -> u64 {
    let cl = _mm_clmulepi64_si128(a, b, 0x11);
    let cl256 = _mm256_clmulepi64_epi128(_mm256_set1_epi64x(5), _mm256_set1_epi64x(7), 0x00);
    let ph = _mm_cvtps_ph::<0>(f1);
    let mut sum = 0u64;
    let c1 = _addcarry_u64(0, 123, 456, &mut sum);
    let mut diff = 0u64;
    let c2 = _subborrow_u64(c1, sum, 100, &mut diff);
    let ldu = _mm_lddqu_si128(p);
    let pm = _mm_maddubs_epi16(a, b);
    let hr = _mm_mulhrs_epi16(a, b);
    let sg = _mm_sign_epi8(a, b);
    let s2m1 = _mm_sha256msg1_epu32(a, b);
    let s2m2 = _mm_sha256msg2_epu32(s2m1, b);
    let s2r = _mm_sha256rnds2_epu32(a, b, s2m2);
    let s1m1 = _mm_sha1msg1_epu32(a, b);
    let s1m2 = _mm_sha1msg2_epu32(s1m1, b);
    let s1n = _mm_sha1nexte_epu32(a, s1m2);
    let s1r = _mm_sha1rnds4_epu32(a, s1n, 1);
    let ae1 = _mm_aesenc_si128(a, b);
    let ae2 = _mm_aesenclast_si128(ae1, b);
    let ad1 = _mm_aesdec_si128(ae2, b);
    let ad2 = _mm_aesdeclast_si128(ad1, b);
    let imc = _mm_aesimc_si128(ad2);
    let kg = _mm_aeskeygenassist_si128(imc, 0x01);
    let cmp = _mm_cmpeq_ps(f1, f2);
    let flr = _mm_floor_ps(f1);
    let ins = _mm_insert_ps(cmp, flr, 0x12);
    let dp = _mm_dp_ps(ins, f2, 0xFF);
    let crc = _mm_crc32_u64(diff, c2 as u64);
    let avx = _mm256_shuffle_epi8(_mm256_set1_epi8(3), _mm256_set1_epi8(1));
    let acc = _mm_xor_si128(
        _mm_xor_si128(_mm_xor_si128(cl, ldu), _mm_xor_si128(pm, hr)),
        _mm_xor_si128(_mm_xor_si128(sg, s2r), _mm_xor_si128(_mm_xor_si128(s1r, kg), ph)),
    );
    let lo = _mm_cvtsi128_si64(acc) as u64;
    let fbits = _mm_cvtss_f32(dp).to_bits() as u64;
    let a0 = _mm256_extract_epi64(_mm256_xor_si256(avx, cl256), 0) as u64;
    lo ^ fbits ^ crc ^ a0
}

fn main() {
    let buf = [1u64, 2u64];
    unsafe {
        let a = _mm_set_epi64x(1, 2);
        let b = _mm_set_epi64x(3, 4);
        let f1 = _mm_set1_ps(1.5);
        let f2 = _mm_set1_ps(2.5);
        let r = exercise_all(a, b, buf.as_ptr() as *const __m128i, f1, f2);
        std::hint::black_box(r);
    }
}
"#;

#[test]
fn x86_64_extended_crypto_ssse3_sse4_avx2_zero_stubs() {
    let res = lower_source_inner(TargetSpec::X86_64_UNKNOWN_LINUX_GNU, X86_EXT_INTRINSICS_SRC, "x86_ext", true);
    assert_zero_reachable_stubs(TargetSpec::X86_64_UNKNOWN_LINUX_GNU, &res.st);
    for op in res.m.ops() {
        assert!(
            !matches!(op.code, OP_INSN | OP_VLD | OP_VST | OP_ZLD | OP_ZST),
            "x86_64 extended intrinsics emitted ARM64 op {}",
            op.code
        );
    }
}

const LIB_EXPORT_SRC: &str = r#"
#[inline(never)]
fn private_helper(x: i32) -> i32 {
    x.wrapping_mul(3).wrapping_add(1)
}

#[unsafe(no_mangle)]
pub extern "C" fn c_add(a: i32, b: i32) -> i32 {
    private_helper(a).wrapping_add(b)
}

#[unsafe(export_name = "custom_mul")]
pub extern "C" fn internal_mul(a: i64, b: i64) -> i64 {
    a.wrapping_mul(b)
}

pub extern "C" fn pub_c_unmarked(x: u32) -> u32 {
    x ^ 0x55
}

#[unsafe(no_mangle)]
pub static MAGIC_NUM: u64 = 0xDEAD_BEEF_CAFE_BABEu64;
"#;

#[test]
fn cdylib_and_staticlib_lower_without_main_and_export_functions_and_statics() {
    for (target, kind, pfx, tag) in [
        (TargetSpec::HOST, CrateKind::Cdylib, "_", "cdylib_arm64"),
        (TargetSpec::X86_64_UNKNOWN_LINUX_GNU, CrateKind::Staticlib, "", "staticlib_x86_64"),
    ] {
        let res = lower_source_with_kind(target, LIB_EXPORT_SRC, tag, true, kind);
        assert_zero_reachable_stubs(target, &res.st);
        assert_eq!(res.m.entry_func, u32::MAX, "{tag}: library must have no entry_func");
        let add_sym = format!("{pfx}c_add");
        let mul_sym = format!("{pfx}custom_mul");
        let magic_sym = format!("{pfx}MAGIC_NUM");
        assert!(res.m.exports.iter().any(|(s, _)| s == &add_sym), "{tag}: missing {add_sym} in {:?}", res.m.exports);
        assert!(res.m.exports.iter().any(|(s, _)| s == &mul_sym), "{tag}: missing {mul_sym} in {:?}", res.m.exports);
        assert!(
            res.m.exports.iter().any(|(s, _)| s.contains("pub_c_unmarked")),
            "{tag}: missing pub extern \"C\" fn in {:?}",
            res.m.exports
        );
        let (_, magic_off) = res
            .m
            .data_exports
            .iter()
            .find(|(s, _)| s == &magic_sym)
            .unwrap_or_else(|| panic!("{tag}: missing {magic_sym} in {:?}", res.m.data_exports));
        let off = *magic_off as usize;
        let val = u64::from_le_bytes(res.m.data[off..off + 8].try_into().unwrap());
        assert_eq!(val, 0xDEAD_BEEF_CAFE_BABEu64, "{tag}: exported static data mismatch");
        let plan = res.m.strip_plan.as_ref().expect("strip_plan");
        for &(_, fid) in &res.m.exports {
            let r = plan.of_id[fid as usize] as usize;
            assert!(plan.live[r], "{tag}: exported fid {fid} must be live in strip_plan");
        }
        assert!(
            !res.m.names.iter().any(|n| n.as_ref() == format!("{pfx}main")),
            "{tag}: library must not stamp main entry symbol"
        );
    }
}

const C_ABI_FFI_SRC: &str = r#"
#[repr(C)]
#[derive(Copy, Clone)]
pub struct Vec2f {
    pub x: f32,
    pub y: f32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct Vec4d {
    pub a: f64,
    pub b: f64,
    pub c: f64,
    pub d: f64,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct PairIF {
    pub i: i64,
    pub f: f64,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct Big4 {
    pub a: u64,
    pub b: u64,
    pub c: u64,
    pub d: u64,
}

#[repr(transparent)]
#[derive(Copy, Clone)]
pub struct NegI8(pub i8);

#[repr(C)]
#[derive(Copy, Clone)]
pub struct MTLSize {
    pub width: usize,
    pub height: usize,
    pub depth: usize,
}

#[unsafe(no_mangle)]
pub extern "C" fn add_f64(a: f64, b: f64) -> f64 {
    a + b
}

#[unsafe(no_mangle)]
pub extern "C" fn mix_scalars(i: i32, a: f32, j: i64, b: f64) -> f64 {
    (i as f64) + (a as f64) + (j as f64) + b
}

#[unsafe(no_mangle)]
pub extern "C" fn add_vec2f(u: Vec2f, v: Vec2f) -> Vec2f {
    Vec2f { x: u.x + v.x, y: u.y + v.y }
}

#[unsafe(no_mangle)]
pub extern "C" fn scale_vec4d(v: Vec4d, s: f64) -> Vec4d {
    Vec4d { a: v.a * s, b: v.b * s, c: v.c * s, d: v.d * s }
}

#[unsafe(no_mangle)]
pub extern "C" fn make_pair_if(i: i64, f: f64) -> PairIF {
    PairIF { i: i + 10, f: f * 2.0 }
}

#[unsafe(no_mangle)]
pub extern "C" fn make_big(x: u64) -> Big4 {
    Big4 { a: x, b: x + 1, c: x + 2, d: x + 3 }
}

#[unsafe(no_mangle)]
pub extern "C" fn sum_big(b: Big4) -> u64 {
    b.a + b.b + b.c + b.d
}

#[unsafe(no_mangle)]
pub extern "C" fn apply_cb(cb: extern "C" fn(f64, f64) -> f64, a: f64, b: f64) -> f64 {
    cb(a, b)
}

#[unsafe(no_mangle)]
pub extern "C" fn call_local_c(a: f64, b: f64) -> f64 {
    let f: extern "C" fn(f64, f64) -> f64 = add_f64;
    add_f64(a, b) + apply_cb(f, a, b)
}

#[unsafe(no_mangle)]
pub extern "C" fn neg_i8_ext(x: NegI8) -> i32 {
    x.0 as i32
}

#[unsafe(no_mangle)]
pub extern "C" fn call_objc_msgsend_mtlsize(
    msg_send: unsafe extern "C" fn(*mut core::ffi::c_void, *mut core::ffi::c_void) -> MTLSize,
    obj: *mut core::ffi::c_void,
    sel: *mut core::ffi::c_void,
) -> usize {
    let sz = unsafe { msg_send(obj, sel) };
    sz.width.wrapping_mul(10000) + sz.height.wrapping_mul(100) + sz.depth
}

#[unsafe(no_mangle)]
pub extern "C" fn call_objc_msgsend_f64(
    msg_send: unsafe extern "C" fn(*mut core::ffi::c_void, *mut core::ffi::c_void) -> f64,
    obj: *mut core::ffi::c_void,
    sel: *mut core::ffi::c_void,
) -> f64 {
    unsafe { msg_send(obj, sel) }
}
"#;

#[test]
fn c_abi_live_ffi_floats_hfa_large_structs_and_callbacks() {
    // 1. Verify x86_64 SysV lowering emits OP_PARAMF / OP_ARGF with 0 stubs and 0 ARM64 ops.
    let x86 = lower_source_with_kind(
        TargetSpec::X86_64_UNKNOWN_LINUX_GNU,
        C_ABI_FFI_SRC,
        "c_abi_x86",
        true,
        CrateKind::Cdylib,
    );
    assert_zero_reachable_stubs(TargetSpec::X86_64_UNKNOWN_LINUX_GNU, &x86.st);
    assert!(x86.m.ops().iter().any(|o| o.code == OP_PARAMF), "x86_64 C ABI must emit OP_PARAMF");
    assert!(x86.m.ops().iter().any(|o| o.code == OP_ARGF), "x86_64 C ABI must emit OP_ARGF");
    for op in x86.m.ops() {
        assert!(!matches!(op.code, OP_INSN | OP_VLD | OP_VST | OP_ZLD | OP_ZST), "unexpected ARM64 op on x86_64");
    }

    // 2. Lower host ARM64 cdylib, emit real Mach-O dylib, compile & run live C FFI harness via `/usr/bin/cc`.
    let arm = lower_source_with_kind(TargetSpec::HOST, C_ABI_FFI_SRC, "c_abi_arm64", true, CrateKind::Cdylib);
    assert_zero_reachable_stubs(TargetSpec::HOST, &arm.st);
    assert!(arm.m.ops().iter().any(|o| o.code == OP_PARAMF), "ARM64 C ABI must emit OP_PARAMF");
    assert!(arm.m.ops().iter().any(|o| o.code == OP_ARGF), "ARM64 C ABI must emit OP_ARGF");
    assert!(
        arm.m.ops().iter().any(|o| o.code == OP_INSN && o.a == 0xAA08_03E0),
        "ARM64 C ABI `make_big` must capture `x8` sret via `mov x0, x8`"
    );

    let dir = std::env::temp_dir().join(format!("concorde-c-abi-ffi-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("mkdir");
    let dylib_path = dir.join("libffi_test.dylib");
    concorde_codegen::libout::compile_macho_arm64_cdylib_collect(
        &arm.m,
        dylib_path.to_str().unwrap(),
        true,
    )
    .expect("emit arm64 cdylib");

    let c_src = r#"
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <math.h>
#include <dlfcn.h>

typedef struct { float x, y; } Vec2f;
typedef struct { double a, b, c, d; } Vec4d;
typedef struct { int64_t i; double f; } PairIF;
typedef struct { uint64_t a, b, c, d; } Big4;
typedef struct { size_t width, height, depth; } MTLSize;

static double c_mul_cb(double a, double b) { return a * b + 1.0; }
static MTLSize fake_objc_msgsend_mtlsize(void *self, void *cmd) {
    return (MTLSize){ (size_t)(uintptr_t)self, (size_t)(uintptr_t)cmd, 7 };
}
static double fake_objc_msgsend_f64(void *self, void *cmd) {
    return (double)(uintptr_t)self + (double)(uintptr_t)cmd * 0.25;
}

int main(int argc, char **argv) {
    void *h = dlopen(argv[1], RTLD_NOW);
    if (!h) { fprintf(stderr, "dlopen: %s\n", dlerror()); return 1; }
    double (*add_f64)(double, double) = dlsym(h, "add_f64");
    double (*mix_scalars)(int32_t, float, int64_t, double) = dlsym(h, "mix_scalars");
    Vec2f (*add_vec2f)(Vec2f, Vec2f) = dlsym(h, "add_vec2f");
    Vec4d (*scale_vec4d)(Vec4d, double) = dlsym(h, "scale_vec4d");
    PairIF (*make_pair_if)(int64_t, double) = dlsym(h, "make_pair_if");
    Big4 (*make_big)(uint64_t) = dlsym(h, "make_big");
    uint64_t (*sum_big)(Big4) = dlsym(h, "sum_big");
    double (*apply_cb)(double (*)(double, double), double, double) = dlsym(h, "apply_cb");
    double (*call_local_c)(double, double) = dlsym(h, "call_local_c");
    int32_t (*neg_i8_ext)(int8_t) = dlsym(h, "neg_i8_ext");
    size_t (*call_objc_msgsend_mtlsize)(MTLSize (*)(void*, void*), void*, void*) = dlsym(h, "call_objc_msgsend_mtlsize");
    double (*call_objc_msgsend_f64)(double (*)(void*, void*), void*, void*) = dlsym(h, "call_objc_msgsend_f64");

    if (fabs(add_f64(1.25, 2.5) - 3.75) > 1e-12) return 2;
    if (fabs(mix_scalars(-3, 1.5f, 100, 0.25) - 98.75) > 1e-12) return 3;
    Vec2f v2 = add_vec2f((Vec2f){1.5f, -2.0f}, (Vec2f){0.25f, 5.5f});
    if (fabsf(v2.x - 1.75f) > 1e-6f || fabsf(v2.y - 3.5f) > 1e-6f) return 4;
    Vec4d v4 = scale_vec4d((Vec4d){1.0, 2.0, 3.0, 4.0}, 2.5);
    if (fabs(v4.a - 2.5) > 1e-12 || fabs(v4.b - 5.0) > 1e-12 || fabs(v4.c - 7.5) > 1e-12 || fabs(v4.d - 10.0) > 1e-12) return 5;
    PairIF pf = make_pair_if(32, 3.5);
    if (pf.i != 42 || fabs(pf.f - 7.0) > 1e-12) return 6;
    Big4 bg = make_big(100);
    if (bg.a != 100 || bg.b != 101 || bg.c != 102 || bg.d != 103) return 7;
    if (sum_big(bg) != 406) return 8;
    if (fabs(apply_cb(c_mul_cb, 3.0, 4.0) - 13.0) > 1e-12) return 9;
    if (fabs(call_local_c(2.0, 5.5) - 15.0) > 1e-12) return 10;
    if (neg_i8_ext(-5) != -5) return 11;
    if (call_objc_msgsend_mtlsize(fake_objc_msgsend_mtlsize, (void*)12, (void*)34) != 123407) return 12;
    if (fabs(call_objc_msgsend_f64(fake_objc_msgsend_f64, (void*)10, (void*)6) - 11.5) > 1e-12) return 13;
    return 0;
}
"#;
    let c_path = dir.join("harness.c");
    let exe_path = dir.join("harness");
    std::fs::write(&c_path, c_src).expect("write C harness");
    let cc = std::process::Command::new("/usr/bin/cc")
        .args([c_path.to_str().unwrap(), "-o", exe_path.to_str().unwrap()])
        .output()
        .expect("run cc");
    assert!(cc.status.success(), "cc failed: {}", String::from_utf8_lossy(&cc.stderr));
    let run = std::process::Command::new(&exe_path)
        .arg(&dylib_path)
        .output()
        .expect("run C FFI harness");
    let _ = std::fs::remove_dir_all(&dir);
    assert!(
        run.status.success(),
        "live C<->Rust FFI harness failed with {:?}: {}",
        run.status.code(),
        String::from_utf8_lossy(&run.stderr)
    );
}

#[test]
fn brotli_style_122kib_static_byte_array_lowers_without_op_overflow() {
    use std::fmt::Write as _;
    let mut src = String::with_capacity(600_000);
    src.push_str("#[unsafe(no_mangle)]\npub static K_DICT: [u8; 122784] = [\n");
    for i in 0..122_784usize {
        let b = ((i * 131 + 17) & 0xFF) as u8;
        let _ = write!(src, "{b},");
        if (i + 1) % 32 == 0 {
            src.push('\n');
        }
    }
    src.push_str("];\nfn main() { let x = K_DICT[0] as u32 + K_DICT[65535] as u32 + K_DICT[122783] as u32; std::hint::black_box(x); }\n");
    let res = lower_source_with_kind(TargetSpec::HOST, &src, "brotli_122k", true, CrateKind::Bin);
    assert_zero_reachable_stubs(TargetSpec::HOST, &res.st);
    let &(_, off) = res
        .m
        .data_exports
        .iter()
        .find(|(s, _)| s == "_K_DICT")
        .expect("Bin mode must export #[no_mangle] static _K_DICT");
    let slice = &res.m.data[off as usize..off as usize + 122_784];
    assert_eq!(slice[0], 17);
    assert_eq!(slice[65535], ((65535 * 131 + 17) & 0xFF) as u8);
    assert_eq!(slice[122783], ((122783 * 131 + 17) & 0xFF) as u8);
}

#[test]
fn invalid_layouts_and_const_eval_fail_even_when_unreferenced() {
    let cases = [
        ("infinite_struct", "struct Loop(Loop); fn main() {}"),
        ("const_div_zero", "const X: i32 = 1 / 0; fn main() {}"),
        ("bad_discr_i8", "#[repr(i8)] enum E { A = 200 } fn main() {}"),
        ("repr_packed_zero", "#[repr(packed(0))] struct S(u8); fn main() {}"),
        ("repr_align_non_pow2", "#[repr(align(3))] struct S(u8); fn main() {}"),
        ("repr_packed_and_align", "#[repr(packed, align(4))] struct S(u8); fn main() {}"),
    ];
    for (tag, src) in cases {
        let r = try_lower_source_with_kind(TargetSpec::HOST, src, tag, true, CrateKind::Bin);
        assert!(r.is_err(), "{tag}: expected clean compile error, got Ok");
    }
}

#[test]
fn packed_and_unaligned_coro_locals_compile_and_run_cleanly() {
    let src = r#"
use std::future::Future;
use std::pin::Pin;
use std::task::{Context, Poll, RawWaker, RawWakerVTable, Waker};

#[repr(packed)]
#[derive(Copy, Clone)]
struct PackedPair(u16, i32);

struct YieldOnce(bool);
impl Future for YieldOnce {
    type Output = ();
    fn poll(mut self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<()> {
        if self.0 { Poll::Ready(()) } else { self.0 = true; Poll::Pending }
    }
}

fn noop_waker() -> Waker {
    unsafe fn clone(_: *const ()) -> RawWaker { RawWaker::new(core::ptr::null(), &VTABLE) }
    unsafe fn noop(_: *const ()) {}
    static VTABLE: RawWakerVTable = RawWakerVTable::new(clone, noop, noop, noop);
    unsafe { Waker::from_raw(RawWaker::new(core::ptr::null(), &VTABLE)) }
}

fn block_on<F: Future>(fut: F) -> F::Output {
    let mut fut = Box::pin(fut);
    let w = noop_waker();
    let mut cx = Context::from_waker(&w);
    loop {
        if let Poll::Ready(v) = fut.as_mut().poll(&mut cx) {
            return v;
        }
    }
}

async fn coro_with_unaligned_locals(seed: i32) -> i32 {
    let pad_a: u8 = 7;
    let mut p = PackedPair(11, seed);
    let pad_b: u16 = 3;
    let bytes: [u8; 6] = [1, 2, 3, 4, 5, 6];
    YieldOnce(false).await;
    let x = { p.1 };
    p.1 = x + pad_a as i32 + pad_b as i32 + bytes[5] as i32;
    YieldOnce(false).await;
    let a = { p.0 };
    let b = { p.1 };
    a as i32 + b
}

#[unsafe(no_mangle)]
pub extern "C" fn run_packed_coro(seed: i32) -> i32 {
    let mut sync_p = PackedPair(5, seed);
    let sv = { sync_p.1 };
    sync_p.1 = sv + 1;
    let sync_res = { sync_p.0 } as i32 + { sync_p.1 };
    sync_res + block_on(coro_with_unaligned_locals(seed))
}
"#;
    let res = lower_source_with_kind(TargetSpec::HOST, src, "packed_coro", true, CrateKind::Cdylib);
    assert_zero_reachable_stubs(TargetSpec::HOST, &res.st);
    let dir = std::env::temp_dir().join(format!("concorde-packed-coro-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("mkdir");
    let dylib = dir.join("libpacked_coro.dylib");
    concorde_codegen::libout::compile_macho_arm64_cdylib_collect(&res.m, dylib.to_str().unwrap(), true)
        .expect("ARM64 codegen must succeed on unaligned/packed coroutine locals");
    let c_src = r#"
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
int main(int argc, char **argv) {
    void *h = dlopen(argv[1], RTLD_NOW);
    if (!h) { fprintf(stderr, "dlopen: %s\n", dlerror()); return 1; }
    int32_t (*run_packed_coro)(int32_t) = dlsym(h, "run_packed_coro");
    int32_t got = run_packed_coro(100);
    // sync: 5 + 101 = 106; coro: 11 + (100 + 7 + 3 + 6) = 127; total = 233
    if (got != 233) { fprintf(stderr, "got %d expected 233\n", got); return 2; }
    return 0;
}
"#;
    let c_path = dir.join("harness.c");
    let exe_path = dir.join("harness");
    std::fs::write(&c_path, c_src).expect("write C");
    let cc = std::process::Command::new("/usr/bin/cc")
        .args([c_path.to_str().unwrap(), "-o", exe_path.to_str().unwrap()])
        .output()
        .expect("cc");
    assert!(cc.status.success(), "cc failed: {}", String::from_utf8_lossy(&cc.stderr));
    let run = std::process::Command::new(&exe_path).arg(&dylib).output().expect("run");
    let _ = std::fs::remove_dir_all(&dir);
    assert!(run.status.success(), "packed_coro harness failed: {}", String::from_utf8_lossy(&run.stderr));
}

#[test]
fn extern_c_llvm_intrinsics_lower_without_libsystem_imports() {
    let arm_src = r#"
unsafe extern "C" {
    #[link_name = "llvm.aarch64.isb"]
    fn test_isb(x: i32);
}
#[unsafe(no_mangle)]
pub extern "C" fn do_isb() {
    unsafe { test_isb(15); }
}
fn main() { do_isb(); }
"#;
    let arm = lower_source_with_kind(TargetSpec::HOST, arm_src, "llvm_extern_c_arm", true, CrateKind::Bin);
    assert_zero_reachable_stubs(TargetSpec::HOST, &arm.st);
    assert!(
        !arm.m.imports.iter().any(|s| s.contains("llvm.")),
        "ARM64 extern \"C\" llvm.* intrinsic leaked as libSystem import: {:?}",
        arm.m.imports.iter().filter(|s| s.contains("llvm.")).collect::<Vec<_>>()
    );

    let x86_src = r#"
unsafe extern "C" {
    #[link_name = "llvm.x86.sse2.pause"]
    fn test_pause();
}
#[unsafe(no_mangle)]
pub extern "C" fn do_pause() {
    unsafe { test_pause(); }
}
fn main() { do_pause(); }
"#;
    let x86 = lower_source_with_kind(
        TargetSpec::X86_64_APPLE_DARWIN,
        x86_src,
        "llvm_extern_c_x86",
        true,
        CrateKind::Bin,
    );
    assert_zero_reachable_stubs(TargetSpec::X86_64_APPLE_DARWIN, &x86.st);
    assert!(
        !x86.m.imports.iter().any(|s| s.contains("llvm.")),
        "x86_64 extern \"C\" llvm.* intrinsic leaked as libSystem import: {:?}",
        x86.m.imports.iter().filter(|s| s.contains("llvm.")).collect::<Vec<_>>()
    );
}

#[test]
fn minijinja_style_oncelock_btreemap_value_clone_runs_cleanly() {
    let src = r#"
use std::borrow::Cow;
use std::collections::BTreeMap;
use std::sync::{Arc, OnceLock};

#[repr(packed)]
#[derive(Copy, Clone)]
struct Packed<T>(T);

#[derive(Copy, Clone)]
enum StringType { Normal, Safe }

#[derive(Copy, Clone)]
struct SmallStr { len: u8, buf: [u8; 22] }

struct ObjectVTable {
    incref: unsafe fn(*const ()),
    decref: unsafe fn(*const ()),
    call: unsafe fn(*const (), i64) -> i64,
}

struct DynObject {
    ptr: *const (),
    vtable: &'static ObjectVTable,
}

unsafe impl Send for DynObject {}
unsafe impl Sync for DynObject {}

impl DynObject {
    fn from_fn<F: Fn(i64) -> i64 + Send + Sync + 'static>(f: F) -> Self {
        unsafe fn incref<F>(p: *const ()) { unsafe { Arc::increment_strong_count(p as *const F); } }
        unsafe fn decref<F>(p: *const ()) { unsafe { Arc::decrement_strong_count(p as *const F); } }
        unsafe fn call<F: Fn(i64) -> i64>(p: *const (), x: i64) -> i64 { unsafe { (&*(p as *const F))(x) } }
        let vt: &'static ObjectVTable = &ObjectVTable {
            incref: incref::<F>,
            decref: decref::<F>,
            call: call::<F>,
        };
        let ptr = Arc::into_raw(Arc::new(f)) as *const ();
        Self { ptr, vtable: vt }
    }
    fn invoke(&self, x: i64) -> i64 {
        unsafe { (self.vtable.call)(self.ptr, x) }
    }
}

impl Clone for DynObject {
    fn clone(&self) -> Self {
        unsafe { (self.vtable.incref)(self.ptr) };
        Self { ptr: self.ptr, vtable: self.vtable }
    }
}

impl Drop for DynObject {
    fn drop(&mut self) {
        unsafe { (self.vtable.decref)(self.ptr) };
    }
}

#[derive(Clone)]
enum ValueRepr {
    Undefined,
    None,
    Bool(bool),
    U64(u64),
    I64(i64),
    F64(f64),
    U128(Packed<u128>),
    I128(Packed<i128>),
    String(Arc<str>, StringType),
    SmallStr(SmallStr),
    Bytes(Arc<Vec<u8>>),
    Object(DynObject),
}

#[derive(Clone)]
struct Value(ValueRepr);

impl Value {
    fn from_function<F: Fn(i64) -> i64 + Send + Sync + 'static>(f: F) -> Self {
        Value(ValueRepr::Object(DynObject::from_fn(f)))
    }
    fn invoke(&self, x: i64) -> i64 {
        match &self.0 {
            ValueRepr::Object(o) => o.invoke(x),
            _ => -1,
        }
    }
}

fn is_odd(x: i64) -> i64 { x & 1 }
fn is_even(x: i64) -> i64 { (x + 1) & 1 }
fn is_eq(x: i64) -> i64 { if x == 0 { 1 } else { 0 } }
fn is_ne(x: i64) -> i64 { if x != 0 { 1 } else { 0 } }
fn is_lt(x: i64) -> i64 { if x < 0 { 1 } else { 0 } }
fn is_gt(x: i64) -> i64 { if x > 0 { 1 } else { 0 } }

fn build_builtin_tests() -> BTreeMap<Cow<'static, str>, Value> {
    let mut rv = BTreeMap::new();
    rv.insert(Cow::Borrowed("odd"), Value::from_function(is_odd));
    rv.insert(Cow::Borrowed("even"), Value::from_function(is_even));
    let eq = Value::from_function(is_eq);
    rv.insert(Cow::Borrowed("eq"), eq.clone());
    rv.insert(Cow::Borrowed("equalto"), eq.clone());
    rv.insert(Cow::Borrowed("=="), eq);
    let ne = Value::from_function(is_ne);
    rv.insert(Cow::Borrowed("ne"), ne.clone());
    rv.insert(Cow::Borrowed("!="), ne);
    let lt = Value::from_function(is_lt);
    rv.insert(Cow::Borrowed("lt"), lt.clone());
    rv.insert(Cow::Borrowed("lessthan"), lt.clone());
    rv.insert(Cow::Borrowed("<"), lt);
    let gt = Value::from_function(is_gt);
    rv.insert(Cow::Borrowed("gt"), gt.clone());
    rv.insert(Cow::Borrowed("greaterthan"), gt.clone());
    rv.insert(Cow::Borrowed(">"), gt);
    for i in 0..24u64 {
        rv.insert(Cow::Owned(format!("k{i}")), Value::from_function(move |x| x + i as i64));
    }
    rv.insert(Cow::Borrowed("s1"), Value(ValueRepr::String(Arc::from("hello"), StringType::Normal)));
    rv.insert(Cow::Borrowed("u1"), Value(ValueRepr::U128(Packed(42))));
    rv.insert(Cow::Borrowed("b1"), Value(ValueRepr::Bool(true)));
    rv
}

static DEFAULT_TESTS: OnceLock<BTreeMap<Cow<'static, str>, Value>> = OnceLock::new();

#[unsafe(no_mangle)]
pub extern "C" fn run_minijinja_env() -> i64 {
    let map = DEFAULT_TESTS.get_or_init(build_builtin_tests).clone();
    let mut sum = map.len() as i64;
    sum += map.get("odd").unwrap().invoke(3);
    sum += map.get("==").unwrap().invoke(0);
    sum += map.get("equalto").unwrap().invoke(0);
    sum += map.get("k10").unwrap().invoke(5);
    sum
}
"#;
    let res = lower_source_with_kind(TargetSpec::HOST, src, "minijinja_env", true, CrateKind::Cdylib);
    assert_zero_reachable_stubs(TargetSpec::HOST, &res.st);
    let dir = std::env::temp_dir().join(format!("concorde-minijinja-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("mkdir");
    let dylib = dir.join("libminijinja_env.dylib");
    concorde_codegen::libout::compile_macho_arm64_cdylib_collect(&res.m, dylib.to_str().unwrap(), true)
        .expect("emit minijinja_env cdylib");
    let c_src = r#"
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
int main(int argc, char **argv) {
    void *h = dlopen(argv[1], RTLD_NOW);
    if (!h) { fprintf(stderr, "dlopen: %s\n", dlerror()); return 1; }
    int64_t (*run_minijinja_env)(void) = dlsym(h, "run_minijinja_env");
    int64_t got = run_minijinja_env();
    // 40 entries + 1 (odd(3)) + 1 (==(0)) + 1 (equalto(0)) + 15 (k10(5)) = 58
    if (got != 58) { fprintf(stderr, "got %lld expected 58\n", (long long)got); return 2; }
    return 0;
}
"#;
    let c_path = dir.join("harness.c");
    let exe_path = dir.join("harness");
    std::fs::write(&c_path, c_src).expect("write C");
    let cc = std::process::Command::new("/usr/bin/cc")
        .args([c_path.to_str().unwrap(), "-o", exe_path.to_str().unwrap()])
        .output()
        .expect("cc");
    assert!(cc.status.success(), "cc failed: {}", String::from_utf8_lossy(&cc.stderr));
    let run = std::process::Command::new(&exe_path).arg(&dylib).output().expect("run");
    let _ = std::fs::remove_dir_all(&dir);
    assert!(run.status.success(), "minijinja_env harness failed: {}", String::from_utf8_lossy(&run.stderr));
}

#[test]
fn offset_of_disambiguates_same_tail_types_across_modules_and_reexports() {
    let src = r#"
mod xcoff {
    #[repr(C)]
    pub struct AuxHeader64 {
        pub pad: u32,
        pub o_modtype: u16,
    }
}

mod coff {
    #[repr(C)]
    pub struct AuxHeader64 {
        pub o_modtype: u16,
        pub pad: u32,
    }
}

mod deep {
    pub mod inner {
        #[repr(C)]
        pub struct AuxHeader64 {
            pub a: u64,
            pub o_modtype: u16,
        }
    }
    pub use inner::AuxHeader64;
}

mod user {
    pub fn via_super() -> usize {
        core::mem::offset_of!(super::xcoff::AuxHeader64, o_modtype)
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn test_offset_of_paths() -> usize {
    let a = core::mem::offset_of!(crate::xcoff::AuxHeader64, o_modtype);
    let b = core::mem::offset_of!(coff::AuxHeader64, o_modtype);
    let c = core::mem::offset_of!(deep::AuxHeader64, o_modtype);
    let d = user::via_super();
    a * 1000 + b * 100 + c * 10 + d
}
"#;
    let res = lower_source_with_kind(TargetSpec::HOST, src, "offset_of_paths", true, CrateKind::Cdylib);
    assert_zero_reachable_stubs(TargetSpec::HOST, &res.st);
    let dir = std::env::temp_dir().join(format!("concorde-offset-of-paths-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("mkdir");
    let dylib = dir.join("liboffset_of_paths.dylib");
    concorde_codegen::libout::compile_macho_arm64_cdylib_collect(&res.m, dylib.to_str().unwrap(), true)
        .expect("emit offset_of_paths cdylib");
    let c_src = r#"
#include <dlfcn.h>
#include <stddef.h>
#include <stdio.h>
int main(int argc, char **argv) {
    void *h = dlopen(argv[1], RTLD_NOW);
    if (!h) { fprintf(stderr, "dlopen: %s\n", dlerror()); return 1; }
    size_t (*test_offset_of_paths)(void) = dlsym(h, "test_offset_of_paths");
    size_t got = test_offset_of_paths();
    // a = 4, b = 0, c = 8, d = 4 -> 4084
    if (got != 4084) { fprintf(stderr, "got %zu expected 4084\n", got); return 2; }
    return 0;
}
"#;
    let c_path = dir.join("harness.c");
    let exe_path = dir.join("harness");
    std::fs::write(&c_path, c_src).expect("write C");
    let cc = std::process::Command::new("/usr/bin/cc")
        .args([c_path.to_str().unwrap(), "-o", exe_path.to_str().unwrap()])
        .output()
        .expect("cc");
    assert!(cc.status.success(), "cc failed: {}", String::from_utf8_lossy(&cc.stderr));
    let run = std::process::Command::new(&exe_path).arg(&dylib).output().expect("run");
    let _ = std::fs::remove_dir_all(&dir);
    assert!(run.status.success(), "offset_of_paths harness failed: {}", String::from_utf8_lossy(&run.stderr));
}

#[test]
fn dyn_iterator_skip_scan_vtable_skips_unsatisfiable_tra_method_with_zero_stubs() {
    let src = r#"
fn make_iter(v: Vec<u32>) -> Box<dyn Iterator<Item = u32>> {
    let base: Box<dyn Iterator<Item = u32>> = Box::new(v.into_iter());
    let scanned = base.scan(0u32, |st, x| {
        *st += x;
        Some(*st)
    });
    Box::new(scanned.skip(1))
}

fn main() {
    let total: u32 = make_iter(vec![1, 2, 3, 4]).sum();
    std::hint::black_box(total);
}
"#;
    let res = lower_source_with_kind(TargetSpec::HOST, src, "dyn_skip_scan", true, CrateKind::Bin);
    assert_zero_reachable_stubs(TargetSpec::HOST, &res.st);
}

#[test]
fn tait_generic_field_defined_and_atpit_lower_and_run_cleanly() {
    let src = r#"
#![feature(type_alias_impl_trait)]
#![feature(impl_trait_in_assoc_type)]

use std::marker::PhantomData;
use std::mem::{MaybeUninit, transmute_copy};

// 1. Generic TAIT (`rustc_middle/src/query/erase.rs:65`: `Erased<T: Erasable> = ErasedData<impl Copy>`).
pub trait Erasable: Copy {
    type Storage: Copy;
}
impl Erasable for u32 {
    type Storage = [u8; 4];
}
impl Erasable for u64 {
    type Storage = [u8; 8];
}
pub struct ErasedData<S: Copy> {
    data: MaybeUninit<S>,
    _marker: PhantomData<*const ()>,
}
pub type Erased<T: Erasable> = ErasedData<impl Copy>;

#[define_opaque(Erased)]
pub fn erase_val<T: Erasable>(v: T) -> Erased<T> {
    ErasedData::<<T as Erasable>::Storage> {
        data: unsafe { transmute_copy(&v) },
        _marker: PhantomData,
    }
}

#[define_opaque(Erased)]
pub fn restore_val<T: Erasable>(e: Erased<T>) -> T {
    let ErasedData { data, .. }: ErasedData<<T as Erasable>::Storage> = e;
    unsafe { transmute_copy(&data) }
}

// 2. Field-defined TAIT (`rustc_data_structures/src/obligation_forest/mod.rs:316`).
pub struct Forest<O> {
    items: Vec<O>,
    id_gen: IdGen,
}
mod helper {
    use super::*;
    pub(super) type IdGen = impl Iterator<Item = usize>;
    impl<O> Forest<O> {
        #[define_opaque(IdGen)]
        pub fn new() -> Forest<O> {
            Forest {
                items: Vec::new(),
                id_gen: (10usize..).map(|x| x * 2),
            }
        }
    }
}
use helper::*;

impl<O> Forest<O> {
    pub fn next_id(&mut self, item: O) -> usize {
        self.items.push(item);
        self.id_gen.next().unwrap()
    }
}

// 3. ATPIT (`rustc_mir_transform/src/coverage/graph.rs:353`, `rustc_codegen_llvm/src/llvm_util.rs:215`).
struct Wrap<'a>(&'a [u32]);
impl<'a> IntoIterator for Wrap<'a> {
    type Item = u32;
    type IntoIter = impl DoubleEndedIterator<Item = u32> + 'a;
    fn into_iter(self) -> Self::IntoIter {
        self.0.iter().copied()
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn test_tait_atpit() -> u64 {
    let a = restore_val(erase_val(0x1234_5678u32)) as u64;
    let b = restore_val(erase_val(100u64));
    let mut f: Forest<u8> = Forest::new();
    let id1 = f.next_id(1) as u64; // 20
    let id2 = f.next_id(2) as u64; // 22
    let mut rev_sum = 0u64;
    for x in Wrap(&[1, 2, 3, 4]).into_iter().rev() {
        rev_sum = rev_sum * 10 + x as u64; // 4321
    }
    a + b + id1 + id2 + rev_sum
}
"#;
    let res = lower_source_with_kind(TargetSpec::HOST, src, "tait_atpit", true, CrateKind::Cdylib);
    assert_zero_reachable_stubs(TargetSpec::HOST, &res.st);
    let dir = std::env::temp_dir().join(format!("concorde-tait-atpit-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("mkdir");
    let dylib = dir.join("libtait_atpit.dylib");
    concorde_codegen::libout::compile_macho_arm64_cdylib_collect(&res.m, dylib.to_str().unwrap(), true)
        .expect("emit tait_atpit cdylib");
    let c_src = r#"
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
int main(int argc, char **argv) {
    void *h = dlopen(argv[1], RTLD_NOW);
    if (!h) { fprintf(stderr, "dlopen: %s\n", dlerror()); return 1; }
    uint64_t (*test_tait_atpit)(void) = dlsym(h, "test_tait_atpit");
    uint64_t got = test_tait_atpit();
    uint64_t want = 0x12345678ULL + 100ULL + 20ULL + 22ULL + 4321ULL;
    if (got != want) { fprintf(stderr, "got %llu expected %llu\n", got, want); return 2; }
    return 0;
}
"#;
    let c_path = dir.join("harness.c");
    let exe_path = dir.join("harness");
    std::fs::write(&c_path, c_src).expect("write C");
    let cc = std::process::Command::new("/usr/bin/cc")
        .args([c_path.to_str().unwrap(), "-o", exe_path.to_str().unwrap()])
        .output()
        .expect("cc");
    assert!(cc.status.success(), "cc failed: {}", String::from_utf8_lossy(&cc.stderr));
    let run = std::process::Command::new(&exe_path).arg(&dylib).output().expect("run");
    let _ = std::fs::remove_dir_all(&dir);
    assert!(run.status.success(), "tait_atpit harness failed: {}", String::from_utf8_lossy(&run.stderr));
}

#[test]
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn extern_type_unsized_struct_raw_list_lowers_and_runs_cleanly() {
    let src = r#"
#![feature(extern_types)]

use core::ops::Deref;
use core::ptr;
use core::slice;

unsafe extern "C" {
    type ExternTy;
}

#[repr(C)]
struct ListSkeleton<H, T> {
    header: H,
    len: usize,
    data: [T; 0],
}

#[repr(C)]
pub struct RawList<H, T> {
    skel: ListSkeleton<H, T>,
    _extern_ty: ExternTy,
}

#[repr(C)]
struct WrapRaw<H, T> {
    prefix: u64,
    inner: RawList<H, T>,
}

impl<H, T> Deref for RawList<H, T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        let data_ptr = (&raw const self.skel.data).cast::<T>();
        unsafe { slice::from_raw_parts(data_ptr, self.skel.len) }
    }
}

impl<T> RawList<(), T> {
    fn empty<'a>() -> &'a Self {
        #[repr(align(64))]
        struct MaxAlign;
        static EMPTY: ListSkeleton<(), MaxAlign> = ListSkeleton { header: (), len: 0, data: [] };
        unsafe { &*((&raw const EMPTY) as *const RawList<(), T>) }
    }
}

impl<H, T: Copy> RawList<H, T> {
    unsafe fn init_in<'a>(buf: *mut u8, header: H, elems: &[T]) -> &'a Self {
        let mem = buf as *mut RawList<H, T>;
        unsafe {
            (&raw mut (*mem).skel.header).write(header);
            (&raw mut (*mem).skel.len).write(elems.len());
            let data = (&raw mut (*mem).skel.data).cast::<T>();
            ptr::copy_nonoverlapping(elems.as_ptr(), data, elems.len());
            &*mem
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn test_extern_raw_list() -> u64 {
    assert_eq!(core::mem::size_of::<&ExternTy>(), 8);
    assert_eq!(core::mem::size_of::<&RawList<(), u32>>(), 8);
    assert_eq!(core::mem::size_of::<*mut RawList<u64, u32>>(), 8);
    assert_eq!(core::mem::size_of::<&WrapRaw<u64, u32>>(), 8);

    let empty = RawList::<(), u32>::empty();
    assert_eq!(empty.len(), 0);
    assert!(ptr::eq(empty, RawList::<(), u32>::empty()));

    let mut backing1 = [0u64; 16];
    let list1 = unsafe { RawList::<(), u32>::init_in(backing1.as_mut_ptr().cast::<u8>(), (), &[10, 20, 30, 40]) };
    assert!(!ptr::eq(empty, list1));
    assert_eq!(list1.len(), 4);

    let mut backing2 = [0u64; 16];
    let list2 = unsafe { RawList::<u64, u32>::init_in(backing2.as_mut_ptr().cast::<u8>(), 700, &[1, 2, 3]) };
    assert_eq!(list2.skel.header, 700);

    let mut sum = list2.skel.header;
    for &x in &**list1 {
        sum += x as u64;
    }
    for &x in &**list2 {
        sum += x as u64;
    }
    sum
}
"#;
    let res = lower_source_with_kind(TargetSpec::HOST, src, "extern_raw_list", true, CrateKind::Cdylib);
    assert_zero_reachable_stubs(TargetSpec::HOST, &res.st);
    let dir = std::env::temp_dir().join(format!("concorde-extern-raw-list-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("mkdir");
    let dylib = dir.join("libextern_raw_list.dylib");
    concorde_codegen::libout::compile_macho_arm64_cdylib_collect(&res.m, dylib.to_str().unwrap(), true)
        .expect("emit extern_raw_list cdylib");
    let c_src = r#"
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
int main(int argc, char **argv) {
    void *h = dlopen(argv[1], RTLD_NOW);
    if (!h) { fprintf(stderr, "dlopen: %s\n", dlerror()); return 1; }
    uint64_t (*test_extern_raw_list)(void) = dlsym(h, "test_extern_raw_list");
    uint64_t got = test_extern_raw_list();
    uint64_t want = 700ULL + 10ULL + 20ULL + 30ULL + 40ULL + 1ULL + 2ULL + 3ULL;
    if (got != want) { fprintf(stderr, "got %llu expected %llu\n", got, want); return 2; }
    return 0;
}
"#;
    let c_path = dir.join("harness.c");
    let exe_path = dir.join("harness");
    std::fs::write(&c_path, c_src).expect("write C");
    let cc = std::process::Command::new("/usr/bin/cc")
        .args([c_path.to_str().unwrap(), "-o", exe_path.to_str().unwrap()])
        .output()
        .expect("cc");
    assert!(cc.status.success(), "cc failed: {}", String::from_utf8_lossy(&cc.stderr));
    let run = std::process::Command::new(&exe_path).arg(&dylib).output().expect("run");
    let _ = std::fs::remove_dir_all(&dir);
    assert!(run.status.success(), "extern_raw_list harness failed: {}", String::from_utf8_lossy(&run.stderr));
}

#[test]
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn closure_double_mut_ref_dyn_fn_mut_callee_lowers_and_runs_cleanly() {
    // Mirrors `rustc_middle/src/ty/print/pretty.rs:2712,2747-2768`: `self.name` is `&mut dyn FnMut(...)`,
    // `let name = &mut self.name;` has type `&mut &mut dyn FnMut(...)`, and an inner closure calls `name(...)`,
    // which edition 2021 disjoint capture records as `**name` (`[Deref, Deref]`).
    let src = r#"
struct Folder<'a> {
    offset: u64,
    name: &'a mut (dyn FnMut(u64, u64) -> u64 + 'a),
}

fn call_once_fn<F: FnOnce() -> u64>(f: F) -> u64 {
    f()
}

impl<'a> Folder<'a> {
    fn fold_one(&mut self, x: u64) -> u64 {
        let name = &mut self.name;
        let off = self.offset;
        let a = call_once_fn(|| name(x, off));
        let b = call_once_fn(|| name(x + 1, off));
        a + b
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn test_double_ref_callee() -> u64 {
    let mut calls = 0u64;
    let mut cb = |x: u64, off: u64| -> u64 {
        calls += 1;
        x * 10 + off + calls
    };
    let mut folder = Folder { offset: 5, name: &mut cb };
    let r = folder.fold_one(3); // (30 + 5 + 1) + (40 + 5 + 2) = 36 + 47 = 83
    r * 10 + calls // 832
}
"#;
    let res = lower_source_with_kind(TargetSpec::HOST, src, "double_ref_callee", true, CrateKind::Cdylib);
    assert_zero_reachable_stubs(TargetSpec::HOST, &res.st);
    let dir = std::env::temp_dir().join(format!("concorde-double-ref-callee-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("mkdir");
    let dylib = dir.join("libdouble_ref_callee.dylib");
    concorde_codegen::libout::compile_macho_arm64_cdylib_collect(&res.m, dylib.to_str().unwrap(), true)
        .expect("emit double_ref_callee cdylib");
    let c_src = r#"
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
int main(int argc, char **argv) {
    void *h = dlopen(argv[1], RTLD_NOW);
    if (!h) { fprintf(stderr, "dlopen: %s\n", dlerror()); return 1; }
    uint64_t (*f)(void) = dlsym(h, "test_double_ref_callee");
    uint64_t got = f();
    if (got != 832ULL) { fprintf(stderr, "got %llu expected 832\n", got); return 2; }
    return 0;
}
"#;
    let c_path = dir.join("harness.c");
    let exe_path = dir.join("harness");
    std::fs::write(&c_path, c_src).expect("write C");
    let cc = std::process::Command::new("/usr/bin/cc")
        .args([c_path.to_str().unwrap(), "-o", exe_path.to_str().unwrap()])
        .output()
        .expect("cc");
    assert!(cc.status.success(), "cc failed: {}", String::from_utf8_lossy(&cc.stderr));
    let run = std::process::Command::new(&exe_path).arg(&dylib).output().expect("run");
    let _ = std::fs::remove_dir_all(&dir);
    assert!(run.status.success(), "double_ref_callee harness failed: {}", String::from_utf8_lossy(&run.stderr));
}

#[test]
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn coro_loop_if_let_conditional_move_drop_flag_narrows_cleanly() {
    // Mirrors `isahc-2.0.2/src/redirect.rs:71-156`: inside an `async` loop, an `if let Some(val)` binding that
    // needs drop is conditionally moved in the body; after `pop_scope()`'s `drop_ent` ends its storage and loops
    // back, the next iteration's `None` path must know the drop flag is 0 (via `OP_JMPZ` narrowing in `coro_live`).
    let src = r#"
use core::future::Future;
use core::pin::Pin;
use core::task::{Context, Poll, RawWaker, RawWakerVTable, Waker};

struct YieldOnce(bool);
impl Future for YieldOnce {
    type Output = ();
    fn poll(mut self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<()> {
        if self.0 {
            Poll::Ready(())
        } else {
            self.0 = true;
            Poll::Pending
        }
    }
}

struct DropCount<'a>(u64, &'a mut u64);
impl Drop for DropCount<'_> {
    fn drop(&mut self) {
        *self.1 += self.0;
    }
}

fn run_coro(drops: &mut u64) -> u64 {
    let mut fut = async move {
        let mut step = 0u64;
        let mut kept = 0u64;
        loop {
            YieldOnce(false).await;
            step += 1;
            let opt = if step <= 2 { Some(DropCount(step * 10, &mut *drops)) } else { None };
            if let Some(item) = opt {
                if step == 1 {
                    kept += item.0;
                    core::mem::forget(item);
                }
            } else {
                return kept + step;
            }
        }
    };
    fn noop(_: *const ()) {}
    fn clone_w(p: *const ()) -> RawWaker { RawWaker::new(p, &VT) }
    static VT: RawWakerVTable = RawWakerVTable::new(clone_w, noop, noop, noop);
    let waker = unsafe { Waker::from_raw(RawWaker::new(core::ptr::null(), &VT)) };
    let mut cx = Context::from_waker(&waker);
    let mut pinned = unsafe { Pin::new_unchecked(&mut fut) };
    loop {
        if let Poll::Ready(v) = pinned.as_mut().poll(&mut cx) {
            return v;
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn test_coro_if_let_loop() -> u64 {
    let mut drops = 0u64;
    let res = run_coro(&mut drops); // kept=10 (forgotten), step=2 dropped (+20), step=3 returns 10+3=13
    res * 100 + drops // 1320
}
"#;
    let res = lower_source_with_kind(TargetSpec::HOST, src, "coro_if_let_loop", true, CrateKind::Cdylib);
    assert_zero_reachable_stubs(TargetSpec::HOST, &res.st);
    let dir = std::env::temp_dir().join(format!("concorde-coro-if-let-loop-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("mkdir");
    let dylib = dir.join("libcoro_if_let_loop.dylib");
    concorde_codegen::libout::compile_macho_arm64_cdylib_collect(&res.m, dylib.to_str().unwrap(), true)
        .expect("emit coro_if_let_loop cdylib");
    let c_src = r#"
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
int main(int argc, char **argv) {
    void *h = dlopen(argv[1], RTLD_NOW);
    if (!h) { fprintf(stderr, "dlopen: %s\n", dlerror()); return 1; }
    uint64_t (*f)(void) = dlsym(h, "test_coro_if_let_loop");
    uint64_t got = f();
    if (got != 1320ULL) { fprintf(stderr, "got %llu expected 1320\n", got); return 2; }
    return 0;
}
"#;
    let c_path = dir.join("harness.c");
    let exe_path = dir.join("harness");
    std::fs::write(&c_path, c_src).expect("write C");
    let cc = std::process::Command::new("/usr/bin/cc")
        .args([c_path.to_str().unwrap(), "-o", exe_path.to_str().unwrap()])
        .output()
        .expect("cc");
    assert!(cc.status.success(), "cc failed: {}", String::from_utf8_lossy(&cc.stderr));
    let run = std::process::Command::new(&exe_path).arg(&dylib).output().expect("run");
    let _ = std::fs::remove_dir_all(&dir);
    assert!(run.status.success(), "coro_if_let_loop harness failed: {}", String::from_utf8_lossy(&run.stderr));
}

#[test]
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn offset_of_disambiguates_imported_generic_arg_via_module_scope() {
    // Mirrors `rustc_codegen_ssa/src/back/symbol_edit.rs:12,37`: `use object::{Endianness, elf};`
    // `mem::offset_of!(elf::Sym64<Endianness>, st_other)` when another module/crate also defines `Endianness`.
    let src = r#"
mod obj {
    #[repr(C)]
    pub struct Endianness(pub u16);

    pub mod elf {
        #[repr(C)]
        pub struct Sym64<E> {
            pub tag: E,
            pub st_other: u64,
        }
    }
}

mod gimli {
    #[repr(C)]
    pub struct Endianness(pub [u64; 2]);
}

mod user {
    use super::gimli::Endianness as WideEnd;
    use super::obj::{Endianness, elf};

    pub fn offsets() -> u64 {
        let a = core::mem::offset_of!(elf::Sym64<Endianness>, st_other) as u64; // 8 (u16 padded to align 8)
        let b = core::mem::offset_of!(elf::Sym64<WideEnd>, st_other) as u64; // 16 ([u64; 2] = 16 bytes)
        a * 100 + b
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn test_offset_of_scope() -> u64 {
    user::offsets() // 816
}
"#;
    let res = lower_source_with_kind(TargetSpec::HOST, src, "offset_of_scope", true, CrateKind::Cdylib);
    assert_zero_reachable_stubs(TargetSpec::HOST, &res.st);
    let dir = std::env::temp_dir().join(format!("concorde-offset-of-scope-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("mkdir");
    let dylib = dir.join("liboffset_of_scope.dylib");
    concorde_codegen::libout::compile_macho_arm64_cdylib_collect(&res.m, dylib.to_str().unwrap(), true)
        .expect("emit offset_of_scope cdylib");
    let c_src = r#"
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
int main(int argc, char **argv) {
    void *h = dlopen(argv[1], RTLD_NOW);
    if (!h) { fprintf(stderr, "dlopen: %s\n", dlerror()); return 1; }
    uint64_t (*f)(void) = dlsym(h, "test_offset_of_scope");
    uint64_t got = f();
    if (got != 816ULL) { fprintf(stderr, "got %llu expected 816\n", got); return 2; }
    return 0;
}
"#;
    let c_path = dir.join("harness.c");
    let exe_path = dir.join("harness");
    std::fs::write(&c_path, c_src).expect("write C");
    let cc = std::process::Command::new("/usr/bin/cc")
        .args([c_path.to_str().unwrap(), "-o", exe_path.to_str().unwrap()])
        .output()
        .expect("cc");
    assert!(cc.status.success(), "cc failed: {}", String::from_utf8_lossy(&cc.stderr));
    let run = std::process::Command::new(&exe_path).arg(&dylib).output().expect("run");
    let _ = std::fs::remove_dir_all(&dir);
    assert!(run.status.success(), "offset_of_scope harness failed: {}", String::from_utf8_lossy(&run.stderr));
}

#[test]
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn array_tuple_identity_cast_and_never_cast_lower_and_run_cleanly() {
    // Mirrors `http-0.2.12/src/header/value.rs:88` (`([] as [u8; 0])[0]`) plus `[1, 2] as [u8; 2]`,
    // `(1, 2) as (u8, u16)`, and diverging `(!) as [u8; 0]`.
    let src = r#"
const fn check_ascii(src: &'static str) -> usize {
    let bytes = src.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] < 32 {
            let _ = ([] as [u8; 0])[0];
        }
        i += 1;
    }
    bytes.len()
}

fn diverge_cast(flag: bool) -> u64 {
    if flag {
        let _ = (return 100) as [u8; 0];
    }
    0
}

#[unsafe(no_mangle)]
pub extern "C" fn test_array_tuple_cast() -> u64 {
    const N: usize = check_ascii("hello");
    let a = [1, 2] as [u8; 2];
    let t = (3, 4) as (u8, u16);
    N as u64 + a[0] as u64 + a[1] as u64 + t.0 as u64 + t.1 as u64 + diverge_cast(true) + check_ascii("ok") as u64
}
"#;
    let res = lower_source_with_kind(TargetSpec::HOST, src, "array_tuple_cast", true, CrateKind::Cdylib);
    assert_zero_reachable_stubs(TargetSpec::HOST, &res.st);
    let dir = std::env::temp_dir().join(format!("concorde-array-tuple-cast-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("mkdir");
    let dylib = dir.join("libarray_tuple_cast.dylib");
    concorde_codegen::libout::compile_macho_arm64_cdylib_collect(&res.m, dylib.to_str().unwrap(), true)
        .expect("emit array_tuple_cast cdylib");
    let c_src = r#"
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
int main(int argc, char **argv) {
    void *h = dlopen(argv[1], RTLD_NOW);
    if (!h) { fprintf(stderr, "dlopen: %s\n", dlerror()); return 1; }
    uint64_t (*f)(void) = dlsym(h, "test_array_tuple_cast");
    uint64_t got = f();
    if (got != 117ULL) { fprintf(stderr, "got %llu expected 117\n", got); return 2; }
    return 0;
}
"#;
    let c_path = dir.join("harness.c");
    let exe_path = dir.join("harness");
    std::fs::write(&c_path, c_src).expect("write C");
    let cc = std::process::Command::new("/usr/bin/cc")
        .args([c_path.to_str().unwrap(), "-o", exe_path.to_str().unwrap()])
        .output()
        .expect("cc");
    assert!(cc.status.success(), "cc failed: {}", String::from_utf8_lossy(&cc.stderr));
    let run = std::process::Command::new(&exe_path).arg(&dylib).output().expect("run");
    let _ = std::fs::remove_dir_all(&dir);
    assert!(run.status.success(), "array_tuple_cast harness failed: {}", String::from_utf8_lossy(&run.stderr));
}

#[test]
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn coro_loop_match_pat_or_binding_no_dead_fallthrough() {
    // Mirrors `rustc_hir_analysis/src/collect/resolve_bound_vars.rs:2406-2479`: inside a coroutine `loop`,
    // matching a multi-variant enum with a 7-alternative `PAT_OR` that binds `s` across a suspension point
    // must not leave an unreachable `sel != last` edge into `end` where `s`'s coroutine object stays dead.
    let src = r#"
use core::future::Future;
use core::pin::Pin;
use core::task::{Context, Poll, RawWaker, RawWakerVTable, Waker};

struct YieldOnce(bool);
impl Future for YieldOnce {
    type Output = ();
    fn poll(mut self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<()> {
        if self.0 { Poll::Ready(()) } else { self.0 = true; Poll::Pending }
    }
}

enum Scope<'a> {
    Binder { s: &'a Scope<'a>, v: u64 },
    Body { s: &'a Scope<'a>, _x: u64 },
    Obj { s: &'a Scope<'a> },
    Super { s: &'a Scope<'a> },
    Trait { s: &'a Scope<'a> },
    Late { s: &'a Scope<'a> },
    Opaque { s: &'a Scope<'a> },
    Root(u64),
}

fn walk_scopes(start: &Scope<'_>) -> u64 {
    let mut fut = async move {
        let mut scope = start;
        let mut acc = 0u64;
        loop {
            if let Scope::Binder { v, .. } = *scope {
                YieldOnce(false).await;
                acc += v;
            }
            match *scope {
                Scope::Binder { s, .. }
                | Scope::Body { s, .. }
                | Scope::Obj { s }
                | Scope::Super { s }
                | Scope::Trait { s }
                | Scope::Late { s }
                | Scope::Opaque { s } => {
                    scope = s;
                }
                Scope::Root(v) => {
                    acc += v;
                    break;
                }
            }
        }
        acc
    };
    fn noop(_: *const ()) {}
    fn clone_w(p: *const ()) -> RawWaker { RawWaker::new(p, &VT) }
    static VT: RawWakerVTable = RawWakerVTable::new(clone_w, noop, noop, noop);
    let waker = unsafe { Waker::from_raw(RawWaker::new(core::ptr::null(), &VT)) };
    let mut cx = Context::from_waker(&waker);
    let mut pinned = unsafe { Pin::new_unchecked(&mut fut) };
    loop {
        if let Poll::Ready(v) = pinned.as_mut().poll(&mut cx) {
            return v;
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn test_coro_pat_or_loop() -> u64 {
    let r = Scope::Root(7);
    let s1 = Scope::Opaque { s: &r };
    let s2 = Scope::Binder { s: &s1, v: 30 };
    let s3 = Scope::Body { s: &s2, _x: 1 };
    let s4 = Scope::Binder { s: &s3, v: 400 };
    walk_scopes(&s4) // 437
}
"#;
    let res = lower_source_with_kind(TargetSpec::HOST, src, "coro_pat_or_loop", true, CrateKind::Cdylib);
    assert_zero_reachable_stubs(TargetSpec::HOST, &res.st);
    let dir = std::env::temp_dir().join(format!("concorde-coro-pat-or-loop-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("mkdir");
    let dylib = dir.join("libcoro_pat_or_loop.dylib");
    concorde_codegen::libout::compile_macho_arm64_cdylib_collect(&res.m, dylib.to_str().unwrap(), true)
        .expect("emit coro_pat_or_loop cdylib");
    let c_src = r#"
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
int main(int argc, char **argv) {
    void *h = dlopen(argv[1], RTLD_NOW);
    if (!h) { fprintf(stderr, "dlopen: %s\n", dlerror()); return 1; }
    uint64_t (*f)(void) = dlsym(h, "test_coro_pat_or_loop");
    uint64_t got = f();
    if (got != 437ULL) { fprintf(stderr, "got %llu expected 437\n", got); return 2; }
    return 0;
}
"#;
    let c_path = dir.join("harness.c");
    let exe_path = dir.join("harness");
    std::fs::write(&c_path, c_src).expect("write C");
    let cc = std::process::Command::new("/usr/bin/cc")
        .args([c_path.to_str().unwrap(), "-o", exe_path.to_str().unwrap()])
        .output()
        .expect("cc");
    assert!(cc.status.success(), "cc failed: {}", String::from_utf8_lossy(&cc.stderr));
    let run = std::process::Command::new(&exe_path).arg(&dylib).output().expect("run");
    let _ = std::fs::remove_dir_all(&dir);
    assert!(run.status.success(), "coro_pat_or_loop harness failed: {}", String::from_utf8_lossy(&run.stderr));
}

#[test]
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn closure_shorthand_field_init_deref_coercion_captures_cleanly() {
    // Mirrors `fancy-regex-0.16.2/src/lib.rs:1426-1438`: `match &self.inner { Wrap { text, .. } => ... }`
    // binds `text: &&str`; inside `.map(|span| Match { text, start, end })`, shorthand `E_FIELD_INIT` `text`
    // has `ty[n] = &str` (coerced field type) while local `text` has `ty[d] = &&str` and `[Deref, Deref, Borrow]`.
    let src = r#"
struct Match<'t> {
    text: &'t str,
    start: usize,
    end: usize,
}

enum CapturesImpl<'t> {
    Wrap { text: &'t str, span: Option<(usize, usize)> },
    Empty,
}

struct Captures<'t> {
    inner: CapturesImpl<'t>,
}

impl<'t> Captures<'t> {
    fn get(&self) -> Option<Match<'t>> {
        match &self.inner {
            CapturesImpl::Wrap { text, span } => {
                span.map(|(start, end)| Match { text, start, end })
            }
            CapturesImpl::Empty => None,
        }
    }

    fn get_move(&self) -> Option<Match<'t>> {
        match &self.inner {
            CapturesImpl::Wrap { text, span } => {
                span.map(move |(start, end)| Match { text, start, end })
            }
            CapturesImpl::Empty => None,
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn test_shorthand_field_capture() -> u64 {
    let c = Captures {
        inner: CapturesImpl::Wrap { text: "hello world", span: Some((6, 11)) },
    };
    let m1 = c.get().unwrap();
    let m2 = c.get_move().unwrap();
    let s1 = &m1.text[m1.start..m1.end];
    let s2 = &m2.text[m2.start..m2.end];
    assert_eq!(s1, "world");
    assert_eq!(s2, "world");
    (s1.len() as u64) * 100 + (m1.start as u64) * 10 + (m2.end as u64) // 571
}
"#;
    let res = lower_source_with_kind(TargetSpec::HOST, src, "shorthand_field_cap", true, CrateKind::Cdylib);
    assert_zero_reachable_stubs(TargetSpec::HOST, &res.st);
    let dir = std::env::temp_dir().join(format!("concorde-shorthand-field-cap-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("mkdir");
    let dylib = dir.join("libshorthand_field_cap.dylib");
    concorde_codegen::libout::compile_macho_arm64_cdylib_collect(&res.m, dylib.to_str().unwrap(), true)
        .expect("emit shorthand_field_cap cdylib");
    let c_src = r#"
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
int main(int argc, char **argv) {
    void *h = dlopen(argv[1], RTLD_NOW);
    if (!h) { fprintf(stderr, "dlopen: %s\n", dlerror()); return 1; }
    uint64_t (*f)(void) = dlsym(h, "test_shorthand_field_capture");
    uint64_t got = f();
    if (got != 571ULL) { fprintf(stderr, "got %llu expected 571\n", got); return 2; }
    return 0;
}
"#;
    let c_path = dir.join("harness.c");
    let exe_path = dir.join("harness");
    std::fs::write(&c_path, c_src).expect("write C");
    let cc = std::process::Command::new("/usr/bin/cc")
        .args([c_path.to_str().unwrap(), "-o", exe_path.to_str().unwrap()])
        .output()
        .expect("cc");
    assert!(cc.status.success(), "cc failed: {}", String::from_utf8_lossy(&cc.stderr));
    let run = std::process::Command::new(&exe_path).arg(&dylib).output().expect("run");
    let _ = std::fs::remove_dir_all(&dir);
    assert!(run.status.success(), "shorthand_field_cap harness failed: {}", String::from_utf8_lossy(&run.stderr));
}

#[test]
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn rvalue_promotion_enum_active_variant_cow_none_and_non_promotable_drop_cell() {
    // Mirrors `rustc_target::spec::base::apple::base` (`cvs!["unix"]` = `Cow::Borrowed(&[Cow::Borrowed("unix")])`)
    // plus `&None::<String>`, `&None::<Cell<u32>>`, and verifies `&Some(Cell::new(0))` / `&HasDrop(0)` stay non-promoted.
    let src = r#"
use std::borrow::Cow;
use std::cell::Cell;

#[inline(never)]
fn make_families() -> Cow<'static, [Cow<'static, str>]> {
    Cow::Borrowed(&[Cow::Borrowed("unix"), Cow::Borrowed("darwin")])
}

#[inline(never)]
fn make_none_string() -> &'static Option<String> {
    &None
}

#[inline(never)]
fn make_none_cell() -> &'static Option<Cell<u32>> {
    &None
}

#[inline(never)]
fn clobber_stack() -> u64 {
    let mut buf = [0xAA55_AA55_AA55_AA55u64; 128];
    let p = core::hint::black_box(buf.as_mut_ptr());
    unsafe { core::ptr::read_volatile(p.add(63)) & 1 }
}

struct HasDrop(u32, &'static Cell<u32>);
impl Drop for HasDrop {
    fn drop(&mut self) {
        self.1.set(self.1.get() + self.0);
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn test_enum_rvalue_promotion() -> u64 {
    let f = make_families();
    let ns = make_none_string();
    let nc = make_none_cell();
    let cl = clobber_stack();
    assert_eq!(&*f[0], "unix");
    assert_eq!(&*f[1], "darwin");
    assert!(ns.is_none());
    assert!(nc.is_none());

    // Non-promotable interior-mutability: two calls to `&Some(Cell::new(0))` must NOT alias a shared static.
    let mut a = 0u32;
    for i in 0..2u32 {
        let r = &Some(Cell::new(10));
        let c = r.as_ref().unwrap();
        c.set(c.get() + i + 1);
        a += c.get(); // 11 + 12 = 23 (would be 11 + 13 = 24 if wrongly promoted!)
    }

    // Non-promotable `impl Drop`: `&HasDrop(5, ...)` MUST still run its destructor at end of statement!
    let drop_sum = Cell::new(0u32);
    let drop_ref: &'static Cell<u32> = unsafe { &*(&drop_sum as *const Cell<u32>) };
    {
        let _r = &HasDrop(5, drop_ref);
    }
    assert_eq!(drop_sum.get(), 5);

    (f[0].len() as u64) * 1000 + (f[1].len() as u64) * 100 + (a as u64) + (drop_sum.get() as u64) + cl // 4629
}
"#;
    let res = lower_source_with_kind(TargetSpec::HOST, src, "enum_rvalue_promo", true, CrateKind::Cdylib);
    assert_zero_reachable_stubs(TargetSpec::HOST, &res.st);
    let dir = std::env::temp_dir().join(format!("concorde-enum-rvalue-promo-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("mkdir");
    let dylib = dir.join("libenum_rvalue_promo.dylib");
    concorde_codegen::libout::compile_macho_arm64_cdylib_collect(&res.m, dylib.to_str().unwrap(), true)
        .expect("emit enum_rvalue_promo cdylib");
    let c_src = r#"
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
int main(int argc, char **argv) {
    void *h = dlopen(argv[1], RTLD_NOW);
    if (!h) { fprintf(stderr, "dlopen: %s\n", dlerror()); return 1; }
    uint64_t (*f)(void) = dlsym(h, "test_enum_rvalue_promotion");
    uint64_t got = f();
    if (got != 4629ULL) { fprintf(stderr, "got %llu expected 4629\n", got); return 2; }
    return 0;
}
"#;
    let c_path = dir.join("harness.c");
    let exe_path = dir.join("harness");
    std::fs::write(&c_path, c_src).expect("write C");
    let cc = std::process::Command::new("/usr/bin/cc")
        .args([c_path.to_str().unwrap(), "-o", exe_path.to_str().unwrap()])
        .output()
        .expect("cc");
    assert!(cc.status.success(), "cc failed: {}", String::from_utf8_lossy(&cc.stderr));
    let run = std::process::Command::new(&exe_path).arg(&dylib).output().expect("run");
    let _ = std::fs::remove_dir_all(&dir);
    assert!(run.status.success(), "enum_rvalue_promo harness failed: {}", String::from_utf8_lossy(&run.stderr));
}

#[test]
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn coro_loop_if_let_chain_and_while_let_chain_drop_order() {
    // Mirrors `makima-store-remote/src/client.rs:371-405`: inside an Edition 2024 `async` loop,
    // `if let Some(found) = rediscover() && found != *endpoint { *endpoint = found; }` has two failure
    // edges (before `found` is bound vs after `found` is bound); per-clause failure ladders keep `found`
    // out of the `None` edge and preserve exact reverse creation drop order across multi-clause `&&` chains.
    let src = r#"
use core::cell::RefCell;
use core::future::Future;
use core::pin::Pin;
use core::task::{Context, Poll, RawWaker, RawWakerVTable, Waker};

struct YieldOnce(bool);
impl Future for YieldOnce {
    type Output = ();
    fn poll(mut self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<()> {
        if self.0 { Poll::Ready(()) } else { self.0 = true; Poll::Pending }
    }
}

#[derive(PartialEq, Eq)]
struct Endpoint {
    url: String,
    token: String,
}

struct Track<'a>(u32, &'a RefCell<Vec<u32>>);
impl Drop for Track<'_> {
    fn drop(&mut self) {
        self.1.borrow_mut().push(self.0);
    }
}

fn block_on<F: Future>(mut fut: F) -> F::Output {
    fn noop(_: *const ()) {}
    fn clone_w(p: *const ()) -> RawWaker { RawWaker::new(p, &VT) }
    static VT: RawWakerVTable = RawWakerVTable::new(clone_w, noop, noop, noop);
    let waker = unsafe { Waker::from_raw(RawWaker::new(core::ptr::null(), &VT)) };
    let mut cx = Context::from_waker(&waker);
    let mut pinned = unsafe { Pin::new_unchecked(&mut fut) };
    loop {
        if let Poll::Ready(v) = pinned.as_mut().poll(&mut cx) {
            return v;
        }
    }
}

async fn reconnect_loop(endpoint: &mut Endpoint) -> u64 {
    let mut step = 0u64;
    let mut updates = 0u64;
    loop {
        step += 1;
        let rediscover = |s: u64| -> Option<Endpoint> {
            match s {
                1 => Some(Endpoint { url: String::from("a"), token: String::from("1") }),
                2 => None,
                3 => Some(Endpoint { url: String::from("a"), token: String::from("1") }), // equal -> fails 2nd clause
                4 => Some(Endpoint { url: String::from("b"), token: String::from("2") }), // diff -> moves `found`
                _ => None,
            }
        };
        if let Some(found) = rediscover(step)
            && found != *endpoint
        {
            *endpoint = found;
            updates += 1;
        }
        YieldOnce(false).await;
        if step >= 5 {
            return updates * 10 + endpoint.url.len() as u64;
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn test_coro_let_chain() -> u64 {
    let mut ep = Endpoint { url: String::from("init"), token: String::from("0") };
    let r = block_on(reconnect_loop(&mut ep)); // updates=2 (steps 1,4), url="b" (len 1) -> 21
    assert_eq!(ep.url, "b");
    assert_eq!(ep.token, "2");

    // Verify exact reverse creation drop order on a 3-clause `if let` chain failing at clause 3:
    let log = RefCell::new(Vec::new());
    let mk = |id: u32, ok: bool| -> (Track<'_>, Option<Track<'_>>) {
        (Track(id, &log), if ok { Some(Track(id + 1, &log)) } else { None })
    };
    if let (_, Some(a)) = mk(10, true)
        && let (_, Some(b)) = mk(20, true)
        && a.0 == 999
    {
        let _ = b.0;
    }
    // Clause 3 fails: drop order must be b(21), temp2(20), a(11), temp1(10)!
    assert_eq!(*log.borrow(), vec![21, 20, 11, 10]);

    r * 100 + (log.borrow().len() as u64) // 2104
}
"#;
    let res = lower_source_with_kind(TargetSpec::HOST, src, "coro_let_chain", true, CrateKind::Cdylib);
    assert_zero_reachable_stubs(TargetSpec::HOST, &res.st);
    let dir = std::env::temp_dir().join(format!("concorde-coro-let-chain-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("mkdir");
    let dylib = dir.join("libcoro_let_chain.dylib");
    concorde_codegen::libout::compile_macho_arm64_cdylib_collect(&res.m, dylib.to_str().unwrap(), true)
        .expect("emit coro_let_chain cdylib");
    let c_src = r#"
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
int main(int argc, char **argv) {
    void *h = dlopen(argv[1], RTLD_NOW);
    if (!h) { fprintf(stderr, "dlopen: %s\n", dlerror()); return 1; }
    uint64_t (*f)(void) = dlsym(h, "test_coro_let_chain");
    uint64_t got = f();
    if (got != 2104ULL) { fprintf(stderr, "got %llu expected 2104\n", got); return 2; }
    return 0;
}
"#;
    let c_path = dir.join("harness.c");
    let exe_path = dir.join("harness");
    std::fs::write(&c_path, c_src).expect("write C");
    let cc = std::process::Command::new("/usr/bin/cc")
        .args([c_path.to_str().unwrap(), "-o", exe_path.to_str().unwrap()])
        .output()
        .expect("cc");
    assert!(cc.status.success(), "cc failed: {}", String::from_utf8_lossy(&cc.stderr));
    let run = std::process::Command::new(&exe_path).arg(&dylib).output().expect("run");
    let _ = std::fs::remove_dir_all(&dir);
    assert!(run.status.success(), "coro_let_chain harness failed: {}", String::from_utf8_lossy(&run.stderr));
}

#[test]
fn default_field_values_const_fn_vec_generic_and_enum_lower_and_run_cleanly() {
    let src = r#"
#![feature(default_field_values)]
use std::marker::PhantomData;

#[derive(Clone, Copy, PartialEq, Eq)]
struct Token {
    kind: u16,
    span: u32,
}

impl Token {
    const fn dummy() -> Self {
        Self { kind: 7, span: 19 }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Recovery {
    Allowed,
    Forbidden,
}

#[derive(Clone, PartialEq, Eq)]
struct ParserLike {
    id: u64,
    token: Token = Token::dummy(),
    prev: Option<u64> = None,
    items: Vec<u32> = Vec::new(),
    recovery: Recovery = Recovery::Allowed,
    count: u32 = 42,
    marker: PhantomData<u8> = PhantomData,
}

struct Gen<T> {
    x: T,
    opt: Option<T> = None,
    items: Vec<T> = Vec::new(),
    tag: u32 = 17,
}

struct Pair {
    a: u32,
    b: u32 = 13,
}

const CONST_PAIR: Pair = Pair { a: 5, .. };

enum Ev<T> {
    V { x: T, tag: u32 = 77 },
}

#[unsafe(no_mangle)]
pub extern "C" fn test_default_field_values() -> u64 {
    let mut p1 = ParserLike { id: 3, .. };
    let mut p2 = ParserLike { id: 4, count: 99, .. };
    assert_eq!(p1.token.kind, 7);
    assert_eq!(p1.token.span, 19);
    assert_eq!(p1.prev, None);
    assert!(p1.items.is_empty());
    assert!(p1.recovery == Recovery::Allowed);
    assert_eq!(p1.count, 42);
    assert_eq!(p2.count, 99);
    assert!(p2.recovery == Recovery::Allowed);

    // Mutate each instance's default-initialized `Vec` independently (zero aliasing / clean drop).
    p1.items.push(10);
    p2.items.push(20);
    p2.items.push(30);
    assert_eq!(p1.items, vec![10]);
    assert_eq!(p2.items, vec![20, 30]);

    let mut g = Gen { x: 100u64, .. };
    assert_eq!(g.opt, None);
    assert_eq!(g.tag, 17);
    g.items.push(g.x + 1);
    assert_eq!(g.items, vec![101]);

    assert_eq!(CONST_PAIR.a, 5);
    assert_eq!(CONST_PAIR.b, 13);

    let ev = Ev::V { x: 11u32, .. };
    let ev_sum = match ev {
        Ev::V { x, tag } => (x + tag) as u64,
    };
    assert_eq!(ev_sum, 88);

    // Verify all-explicit with trailing `..` too.
    let p3 = ParserLike {
        id: 5,
        token: Token { kind: 1, span: 2 },
        prev: Some(9),
        items: vec![1],
        recovery: Recovery::Forbidden,
        count: 6,
        marker: PhantomData,
        ..
    };
    assert_eq!(p3.prev, Some(9));
    assert_eq!(p3.count, 6);

    (p1.count as u64) + (p2.count as u64) + g.items[0] + (CONST_PAIR.b as u64) + ev_sum // 42+99+101+13+88 = 343
}
"#;
    let res = lower_source_with_kind(TargetSpec::HOST, src, "default_field_values", true, CrateKind::Cdylib);
    assert_zero_reachable_stubs(TargetSpec::HOST, &res.st);
    let dir = std::env::temp_dir().join(format!("concorde-default-field-values-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("mkdir");
    let dylib = dir.join("libdefault_field_values.dylib");
    concorde_codegen::libout::compile_macho_arm64_cdylib_collect(&res.m, dylib.to_str().unwrap(), true)
        .expect("emit default_field_values cdylib");
    let c_src = r#"
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
int main(int argc, char **argv) {
    void *h = dlopen(argv[1], RTLD_NOW);
    if (!h) { fprintf(stderr, "dlopen: %s\n", dlerror()); return 1; }
    uint64_t (*f)(void) = dlsym(h, "test_default_field_values");
    uint64_t got = f();
    if (got != 343ULL) { fprintf(stderr, "got %llu expected 343\n", got); return 2; }
    return 0;
}
"#;
    let c_path = dir.join("harness.c");
    let exe_path = dir.join("harness");
    std::fs::write(&c_path, c_src).expect("write C");
    let cc = std::process::Command::new("/usr/bin/cc")
        .args([c_path.to_str().unwrap(), "-o", exe_path.to_str().unwrap()])
        .output()
        .expect("cc");
    assert!(cc.status.success(), "cc failed: {}", String::from_utf8_lossy(&cc.stderr));
    let run = std::process::Command::new(&exe_path).arg(&dylib).output().expect("run");
    let _ = std::fs::remove_dir_all(&dir);
    assert!(run.status.success(), "default_field_values harness failed: {}", String::from_utf8_lossy(&run.stderr));
}

#[test]
fn cond_jump_overloaded_not_ref_bool_and_custom_not_lower_and_run_cleanly() {
    let src = r#"
struct Inv(bool);

impl core::ops::Not for Inv {
    type Output = bool;
    fn not(self) -> bool {
        !self.0
    }
}

#[repr(align(8))]
struct Wrap {
    _tag: u8,
    flag_false: bool,
    _pad: u8,
    flag_true: bool,
}

enum PassMode {
    Direct,
    Indirect { extra: u8, on_stack: bool },
}

const REF_FALSE: &bool = &false;
const REF_TRUE: &bool = &true;

#[unsafe(no_mangle)]
pub extern "C" fn test_cond_jump_not() -> u64 {
    // `&bool` at an odd stack address: low byte of pointer is always non-zero,
    // so branching on the raw pointer instead of calling `<&bool as Not>::not` fails.
    let w = Wrap { _tag: 4, flag_false: false, _pad: 9, flag_true: true };
    let rf: &bool = &w.flag_false;
    let rt: &bool = &w.flag_true;
    assert!(!rf);
    assert!(!!rt);
    if !rt {
        panic!("!rt must be false");
    }

    // Exact `rustc_codegen_llvm/src/abi.rs:496` match-ergonomics pattern (`on_stack: &bool`).
    let m1 = PassMode::Indirect { extra: 1, on_stack: false };
    let m2 = PassMode::Indirect { extra: 2, on_stack: true };
    let mut acc = 0u64;
    match &m1 {
        PassMode::Indirect { on_stack, .. } => {
            assert!(!on_stack);
            if !on_stack {
                acc += 10;
            }
        }
        PassMode::Direct => panic!("unexpected"),
    }
    match &m2 {
        PassMode::Indirect { on_stack, .. } => {
            if !on_stack {
                panic!("!(&true) must be false");
            }
            if !!on_stack {
                acc += 20;
            }
        }
        PassMode::Direct => panic!("unexpected"),
    }

    // Custom `impl Not<Output = bool>` in `assert!`, `if`, `&&`, and `while`.
    assert!(!Inv(false));
    if !Inv(true) {
        panic!("!Inv(true) must be false");
    }
    if !Inv(false) && !rf && !REF_FALSE {
        acc += 30;
    }
    if !REF_TRUE {
        panic!("!REF_TRUE must be false");
    }
    let mut n = 0u64;
    while !Inv(n >= 3) {
        n += 1;
    }
    acc + n // 63
}
"#;
    let res = lower_source_with_kind(TargetSpec::HOST, src, "cond_jump_not", true, CrateKind::Cdylib);
    assert_zero_reachable_stubs(TargetSpec::HOST, &res.st);
    let dir = std::env::temp_dir().join(format!("concorde-cond-jump-not-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("mkdir");
    let dylib = dir.join("libcond_jump_not.dylib");
    concorde_codegen::libout::compile_macho_arm64_cdylib_collect(&res.m, dylib.to_str().unwrap(), true)
        .expect("emit cond_jump_not cdylib");
    let c_src = r#"
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
int main(int argc, char **argv) {
    void *h = dlopen(argv[1], RTLD_NOW);
    if (!h) { fprintf(stderr, "dlopen: %s\n", dlerror()); return 1; }
    uint64_t (*f)(void) = dlsym(h, "test_cond_jump_not");
    uint64_t got = f();
    if (got != 63ULL) { fprintf(stderr, "got %llu expected 63\n", got); return 2; }
    return 0;
}
"#;
    let c_path = dir.join("harness.c");
    let exe_path = dir.join("harness");
    std::fs::write(&c_path, c_src).expect("write C");
    let cc = std::process::Command::new("/usr/bin/cc")
        .args([c_path.to_str().unwrap(), "-o", exe_path.to_str().unwrap()])
        .output()
        .expect("cc");
    assert!(cc.status.success(), "cc failed: {}", String::from_utf8_lossy(&cc.stderr));
    let run = std::process::Command::new(&exe_path).arg(&dylib).output().expect("run");
    let _ = std::fs::remove_dir_all(&dir);
    assert!(run.status.success(), "cond_jump_not harness failed: {}", String::from_utf8_lossy(&run.stderr));
}

#[test]
fn diverging_call_in_sret_tuple_arm_never_pushes_sret() {
    let src = r#"
struct Big([u64; 8]);

#[inline(never)]
fn my_exit(code: i32) -> ! {
    std::process::exit(code);
}

#[inline(never)]
fn dispatch(x: Result<Option<i32>, i32>) -> (Big, Big) {
    match x {
        Ok(Some(code)) => my_exit(code),
        Ok(None) => (Big([1; 8]), Big([2; 8])),
        Err(e) => {
            std::process::exit(e);
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn test_dispatch_normal() -> u64 {
    let (a, b) = dispatch(Ok(None));
    a.0[0] + b.0[7] // 3
}

#[unsafe(no_mangle)]
pub extern "C" fn test_dispatch_exit(code: i32) -> u64 {
    let (a, _) = dispatch(Ok(Some(code)));
    a.0[0]
}
"#;
    let res = lower_source_with_kind(TargetSpec::HOST, src, "diverging_sret_tuple", true, CrateKind::Cdylib);
    assert_zero_reachable_stubs(TargetSpec::HOST, &res.st);
    let dir = std::env::temp_dir().join(format!("concorde-diverging-sret-tuple-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("mkdir");
    let dylib = dir.join("libdiverging_sret_tuple.dylib");
    concorde_codegen::libout::compile_macho_arm64_cdylib_collect(&res.m, dylib.to_str().unwrap(), true)
        .expect("emit diverging_sret_tuple cdylib");
    let c_src = r#"
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
int main(int argc, char **argv) {
    void *h = dlopen(argv[1], RTLD_NOW);
    if (!h) { fprintf(stderr, "dlopen: %s\n", dlerror()); return 1; }
    uint64_t (*fn_norm)(void) = dlsym(h, "test_dispatch_normal");
    uint64_t (*fn_exit)(int32_t) = dlsym(h, "test_dispatch_exit");
    uint64_t got = fn_norm();
    if (got != 3ULL) { fprintf(stderr, "normal got %llu expected 3\n", got); return 2; }
    int32_t code = atoi(argv[2]);
    fn_exit(code);
    return 99;
}
"#;
    let c_path = dir.join("harness.c");
    let exe_path = dir.join("harness");
    std::fs::write(&c_path, c_src).expect("write C");
    let cc = std::process::Command::new("/usr/bin/cc")
        .args([c_path.to_str().unwrap(), "-o", exe_path.to_str().unwrap()])
        .output()
        .expect("cc");
    assert!(cc.status.success(), "cc failed: {}", String::from_utf8_lossy(&cc.stderr));
    // Verify `my_exit(0)` exits with exact 0 (not low byte of stack sret) AND `my_exit(42)` exits with exact 42.
    let run0 = std::process::Command::new(&exe_path).args([dylib.to_str().unwrap(), "0"]).output().expect("run 0");
    let run42 = std::process::Command::new(&exe_path).args([dylib.to_str().unwrap(), "42"]).output().expect("run 42");
    let _ = std::fs::remove_dir_all(&dir);
    assert_eq!(run0.status.code(), Some(0), "exit(0) failed: {}", String::from_utf8_lossy(&run0.stderr));
    assert_eq!(run42.status.code(), Some(42), "exit(42) failed: {}", String::from_utf8_lossy(&run42.stderr));
}

#[test]
fn large_drop_glue_linear_and_tuple_array_const_pack_run_cleanly() {
    let src = r#"
use std::cell::RefCell;
use std::panic::{AssertUnwindSafe, catch_unwind};

struct Track<'a>(u32, bool, &'a RefCell<Vec<u32>>);

impl Drop for Track<'_> {
    fn drop(&mut self) {
        self.2.borrow_mut().push(self.0);
        if self.1 {
            panic!("boom at {}", self.0);
        }
    }
}

struct ManyDrop<'a> {
    f0: Track<'a>,  f1: Track<'a>,  f2: Track<'a>,  f3: Track<'a>,
    f4: Track<'a>,  f5: Track<'a>,  f6: Track<'a>,  f7: Track<'a>,
    f8: Track<'a>,  f9: Track<'a>,  f10: Track<'a>, f11: Track<'a>,
    f12: Track<'a>, f13: Track<'a>, f14: Track<'a>, f15: Track<'a>,
    f16: Track<'a>, f17: Track<'a>, f18: Track<'a>, f19: Track<'a>,
    f20: Track<'a>, f21: Track<'a>, f22: Track<'a>, f23: Track<'a>,
    f24: Track<'a>, f25: Track<'a>, f26: Track<'a>, f27: Track<'a>,
    f28: Track<'a>, f29: Track<'a>, f30: Track<'a>, f31: Track<'a>,
}

fn make_many<'a>(log: &'a RefCell<Vec<u32>>, panic_idx: u32) -> ManyDrop<'a> {
    let t = |i: u32| Track(i, i == panic_idx, log);
    ManyDrop {
        f0: t(0),   f1: t(1),   f2: t(2),   f3: t(3),
        f4: t(4),   f5: t(5),   f6: t(6),   f7: t(7),
        f8: t(8),   f9: t(9),   f10: t(10), f11: t(11),
        f12: t(12), f13: t(13), f14: t(14), f15: t(15),
        f16: t(16), f17: t(17), f18: t(18), f19: t(19),
        f20: t(20), f21: t(21), f22: t(22), f23: t(23),
        f24: t(24), f25: t(25), f26: t(26), f27: t(27),
        f28: t(28), f29: t(29), f30: t(30), f31: t(31),
    }
}

// Nested tuple-array and padded-tuple-array static tables (exercising `pack_const_into` `tk::TUPLE`).
static TUPLE_PAIRS: &'static [(u16, u16)] = &[
    (1, 10), (2, 20), (3, 30), (4, 40), (5, 50), (6, 60), (7, 70), (8, 80),
    (9, 90), (10, 100), (11, 110), (12, 120), (13, 130), (14, 140), (15, 150), (16, 160),
];
static PADDED_TUPLES: &'static [((u8, u16), i32)] = &[
    ((1, 258), -5), ((2, 515), 10), ((3, 772), -15), ((4, 1029), 20),
];

#[unsafe(no_mangle)]
pub extern "C" fn test_linear_drop_and_tuple_pack() -> u64 {
    let expected: Vec<u32> = (0..32).collect();
    let log1 = RefCell::new(Vec::new());
    {
        let _m = make_many(&log1, 999);
    }
    assert_eq!(*log1.borrow(), expected);

    let log2 = RefCell::new(Vec::new());
    let res = catch_unwind(AssertUnwindSafe(|| {
        let _m = make_many(&log2, 3);
    }));
    assert!(res.is_err());
    assert_eq!(*log2.borrow(), expected);

    let mut sum = 0i64;
    for &(a, b) in TUPLE_PAIRS {
        sum += (a as i64) + (b as i64);
    }
    for &((x, y), z) in PADDED_TUPLES {
        sum += (x as i64) + (y as i64) + (z as i64);
    }
    // TUPLE_PAIRS: 16*17/2 * 11 = 1496; PADDED_TUPLES: (1+2+3+4)+(258+515+772+1029)+(-5+10-15+20) = 10+2574+10 = 2594
    assert_eq!(sum, 4090);
    sum as u64
}
"#;
    let res = lower_source_with_kind(TargetSpec::HOST, src, "linear_drop_tuple_pack", true, CrateKind::Cdylib);
    assert_zero_reachable_stubs(TargetSpec::HOST, &res.st);
    // Verify `drop_glue::<ManyDrop>` is O(N), NOT O(N^2) (`drop.rs::drop_fields` using `drop_in_order`).
    let plan = res.m.strip_plan.as_ref().expect("strip_plan");
    let drop_fid = res
        .m
        .names
        .iter()
        .position(|n| n.contains("drop_glue") && n.contains("ManyDrop"))
        .expect("ManyDrop drop_glue symbol");
    let r = plan.of_id[drop_fid] as usize;
    let drop_ops = plan.end(r, res.m.n_ops) - plan.starts[r];
    assert!(drop_ops <= 2500, "ManyDrop drop_glue blew up to {drop_ops} ops (expected O(N) <= 2500)");

    let dir = std::env::temp_dir().join(format!("concorde-linear-drop-tuple-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("mkdir");
    let dylib = dir.join("liblinear_drop_tuple.dylib");
    concorde_codegen::libout::compile_macho_arm64_cdylib_collect(&res.m, dylib.to_str().unwrap(), true)
        .expect("emit linear_drop_tuple cdylib");
    let c_src = r#"
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
int main(int argc, char **argv) {
    void *h = dlopen(argv[1], RTLD_NOW);
    if (!h) { fprintf(stderr, "dlopen: %s\n", dlerror()); return 1; }
    uint64_t (*f)(void) = dlsym(h, "test_linear_drop_and_tuple_pack");
    uint64_t got = f();
    if (got != 4090ULL) { fprintf(stderr, "got %llu expected 4090\n", got); return 2; }
    return 0;
}
"#;
    let c_path = dir.join("harness.c");
    let exe_path = dir.join("harness");
    std::fs::write(&c_path, c_src).expect("write C");
    let cc = std::process::Command::new("/usr/bin/cc")
        .args([c_path.to_str().unwrap(), "-o", exe_path.to_str().unwrap()])
        .output()
        .expect("cc");
    assert!(cc.status.success(), "cc failed: {}", String::from_utf8_lossy(&cc.stderr));
    let run = std::process::Command::new(&exe_path).arg(&dylib).output().expect("run");
    let _ = std::fs::remove_dir_all(&dir);
    assert!(run.status.success(), "linear_drop_tuple harness failed: {}", String::from_utf8_lossy(&run.stderr));
}

#[test]
fn linux_cbrt_resolves_to_compiler_builtins_not_glibc_libm() {
    let src = r#"
#[unsafe(no_mangle)]
pub extern "C" fn probe_cbrt(x: f64, y: f32) -> f64 {
    x.cbrt() + (y.cbrt() as f64)
}
fn main() {
    let r = probe_cbrt(std::hint::black_box(-27.0f64), std::hint::black_box(-27.0f32));
    assert_eq!(r.to_bits(), (-6.0f64).to_bits());
}
"#;
    for (triple, tag) in [
        ("aarch64-unknown-linux-gnu", "linux_arm64_cbrt"),
        ("x86_64-unknown-linux-gnu", "linux_x86_cbrt"),
    ] {
        let target = TargetSpec::from_triple(triple).expect("linux target");
        let res = lower_source_inner(target, src, tag, true);
        assert_zero_reachable_stubs(target, &res.st);
        let imports: Vec<&str> = res.m.imports.iter().map(|s| s.as_str()).collect();
        assert!(
            !imports.iter().any(|&s| s == "cbrt" || s == "cbrtf"),
            "{triple}: cbrt/cbrtf must resolve to compiler_builtins (core-math) instead of glibc libm imports: {imports:?}"
        );
        assert!(
            res.m.names.iter().any(|n| n.contains("cbrt")),
            "{triple}: expected lowered compiler_builtins::math::full_availability::cbrt in module names"
        );
    }
}

#[test]
fn wave55a_f128_sat_cast_zst_copy_and_const_packing_execute_exact() {
    let src = r#"
#![feature(f128)]
#[derive(Copy, Clone)]
struct Pair { a: i32, b: u16 }
#[derive(Copy, Clone)]
struct Wrap(i16, u8);

const NEG_I8: i8 = -128;
const NEG_I64: i64 = -42;
const NEG_F64: f64 = -2.5;
const MSG: &str = "concorde";
const EMPTY: &str = "";
const BYTES: &[u8; 4] = b"w55a";
static PAIRS: [Pair; 4] = [
    Pair { b: 10, a: -1 },
    Pair { a: 2, b: 20 },
    Pair { a: -3, b: 30 },
    Pair { a: 4, b: 40 },
];
static WRAPS: [Wrap; 3] = [Wrap(-5, 1), Wrap(10, 2), Wrap(-15, 3)];

#[unsafe(no_mangle)]
pub extern "C" fn test_wave55a() -> u64 {
    // 1. Saturating `f128 as i8/u8/i16/u16` (previously truncated via `int_conv`!).
    let hi = std::hint::black_box(300.0f128);
    let neg = std::hint::black_box(-200.0f128);
    let inf = std::hint::black_box(f128::INFINITY);
    let ninf = std::hint::black_box(f128::NEG_INFINITY);
    let nan = std::hint::black_box(f128::NAN);
    assert_eq!(hi as u8, 255);
    assert_eq!(neg as i8, -128);
    assert_eq!(inf as i8, 127);
    assert_eq!(ninf as i8, -128);
    assert_eq!(inf as u8, 255);
    assert_eq!(ninf as u8, 0);
    assert_eq!(nan as i8, 0);
    assert_eq!(nan as u8, 0);
    assert_eq!(std::hint::black_box(100_000.0f128) as u16, 65535);
    assert_eq!(std::hint::black_box(-50_000.0f128) as i16, -32768);
    assert_eq!(inf as i16, 32767);
    assert_eq!(ninf as i16, -32768);

    // 2. ZST `ptr::copy` / `ptr::copy_nonoverlapping` / `ptr::write_bytes` (must be no-ops).
    let mut z = [(); 4];
    unsafe {
        std::ptr::copy_nonoverlapping(std::ptr::NonNull::<()>::dangling().as_ptr(), z.as_mut_ptr(), 4);
        std::ptr::copy(z.as_ptr(), z.as_mut_ptr(), 4);
        std::ptr::write_bytes(z.as_mut_ptr(), 0xAA, 4);
    }

    // 3. `literal_const` (negative int, float, `&str`, empty `&str`, `&[u8; 4]`) and struct/tuple-struct packing.
    assert_eq!(NEG_I8, -128);
    assert_eq!(NEG_I64, -42);
    assert_eq!(NEG_F64.to_bits(), (-2.5f64).to_bits());
    assert_eq!(MSG.len(), 8);
    assert_eq!(EMPTY.len(), 0);
    assert_eq!(BYTES, b"w55a");
    let mut sum: i64 = 0;
    for p in PAIRS {
        sum += p.a as i64 + p.b as i64;
    }
    for w in WRAPS {
        sum += w.0 as i64 + w.1 as i64;
    }
    // PAIRS: (-1+10)+(2+20)+(-3+30)+(4+40) = 9+22+27+44 = 102; WRAPS: (-5+1)+(10+2)+(-15+3) = -4+12-12 = -4 => 98
    assert_eq!(sum, 98);
    sum as u64
}
"#;
    let res = lower_source_with_kind(TargetSpec::HOST, src, "wave55a_semantics", true, CrateKind::Cdylib);
    assert_zero_reachable_stubs(TargetSpec::HOST, &res.st);

    let dir = std::env::temp_dir().join(format!("concorde-wave55a-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("mkdir");
    let dylib = dir.join("libwave55a.dylib");
    concorde_codegen::libout::compile_macho_arm64_cdylib_collect(&res.m, dylib.to_str().unwrap(), true)
        .expect("emit wave55a cdylib");
    let c_src = r#"
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
int main(int argc, char **argv) {
    void *h = dlopen(argv[1], RTLD_NOW);
    if (!h) { fprintf(stderr, "dlopen: %s\n", dlerror()); return 1; }
    uint64_t (*f)(void) = dlsym(h, "test_wave55a");
    uint64_t got = f();
    if (got != 98ULL) { fprintf(stderr, "got %llu expected 98\n", got); return 2; }
    return 0;
}
"#;
    let c_path = dir.join("harness.c");
    let exe_path = dir.join("harness");
    std::fs::write(&c_path, c_src).expect("write C");
    let cc = std::process::Command::new("/usr/bin/cc")
        .args([c_path.to_str().unwrap(), "-o", exe_path.to_str().unwrap()])
        .output()
        .expect("cc");
    assert!(cc.status.success(), "cc failed: {}", String::from_utf8_lossy(&cc.stderr));
    let run = std::process::Command::new(&exe_path).arg(&dylib).output().expect("run");
    let _ = std::fs::remove_dir_all(&dir);
    assert!(run.status.success(), "wave55a harness failed: {}", String::from_utf8_lossy(&run.stderr));
}

#[test]
fn wave56_drop_wrapper_peel_poly_shape_and_repr_i8_discr_execute_exact() {
    let src = r#"
use std::sync::atomic::{AtomicU64, Ordering};

static DROP_LOG: AtomicU64 = AtomicU64::new(0);

struct TagDrop(u64);
impl Drop for TagDrop {
    fn drop(&mut self) {
        DROP_LOG.fetch_add(self.0, Ordering::SeqCst);
    }
}

// Zero-offset single-drop-field wrapper (peeled in `func_id(DROP)` and vtables).
struct Wrap0(TagDrop, u64, std::marker::PhantomData<u32>);
// Non-zero-offset single-drop-field wrapper (peeled in `drop_value`).
#[repr(C)]
struct WrapOff { hdr: u64, inner: TagDrop }
// Multi-layer nested wrapper.
struct WrapNested(WrapOff);

trait Ping { fn id(&self) -> u64; }
impl Ping for Wrap0 { fn id(&self) -> u64 { self.1 } }

// `!Copy`, `!needs_drop`, `align(16)` POD types exercising widened `ShapeKey` polymorphization.
#[repr(align(16))]
struct Mat4Like([f32; 16]);
struct NonCopyPod { x: u64, y: u64 }

// `#[repr(i8)]` enum with 129 variants where variant 128 has discriminant `-128` (raw `0x80 == 128`).
#[repr(i8)]
#[derive(Copy, Clone)]
#[allow(dead_code)]
enum Signed129 {
    V0 = 0, V1, V2, V3, V4, V5, V6, V7, V8, V9,
    V10, V11, V12, V13, V14, V15, V16, V17, V18, V19,
    V20, V21, V22, V23, V24, V25, V26, V27, V28, V29,
    V30, V31, V32, V33, V34, V35, V36, V37, V38, V39,
    V40, V41, V42, V43, V44, V45, V46, V47, V48, V49,
    V50, V51, V52, V53, V54, V55, V56, V57, V58, V59,
    V60, V61, V62, V63, V64, V65, V66, V67, V68, V69,
    V70, V71, V72, V73, V74, V75, V76, V77, V78, V79,
    V80, V81, V82, V83, V84, V85, V86, V87, V88, V89,
    V90, V91, V92, V93, V94, V95, V96, V97, V98, V99,
    V100, V101, V102, V103, V104, V105, V106, V107, V108, V109,
    V110, V111, V112, V113, V114, V115, V116, V117, V118, V119,
    V120, V121, V122, V123, V124, V125, V126, V127,
    V128 = -128,
}

#[unsafe(no_mangle)]
pub extern "C" fn test_wave56() -> u64 {
    DROP_LOG.store(0, Ordering::SeqCst);
    {
        let _a = Wrap0(TagDrop(10), 1, std::marker::PhantomData);
        let _b = WrapOff { hdr: 99, inner: TagDrop(20) };
        let _c = WrapNested(WrapOff { hdr: 77, inner: TagDrop(30) });
        let bx: Box<dyn Ping> = Box::new(Wrap0(TagDrop(40), 7, std::marker::PhantomData));
        assert_eq!(bx.id(), 7);
    }
    assert_eq!(DROP_LOG.load(Ordering::SeqCst), 100);

    // Widened `ShapeKey` (`POLY_DROP_FREE`, `POLY_NICHE_FREE`, `!Copy`, `align(16)`):
    let mut vs: Vec<String> = Vec::new();
    vs.push(String::from("abc"));
    vs.push(String::from("defg"));
    assert_eq!(vs.len(), 2);
    assert_eq!(vs.as_slice()[1].len(), 4);

    let ob: Option<Box<u64>> = Some(Box::new(42));
    assert!(ob.is_some());
    assert_eq!(**ob.as_ref().unwrap(), 42);
    let nb: Option<Box<u64>> = None;
    assert!(nb.is_none());

    let os: Option<String> = Some(String::from("hi"));
    assert!(os.is_some());
    let ns: Option<String> = None;
    assert!(ns.is_none());

    let vm: Vec<Mat4Like> = vec![Mat4Like([1.0; 16]), Mat4Like([2.0; 16])];
    assert_eq!(vm.len(), 2);
    let vp: Vec<NonCopyPod> = vec![NonCopyPod { x: 3, y: 4 }];
    assert_eq!(vp.as_slice()[0].x + vp.as_slice()[0].y, 7);

    // `#[repr(i8)]` variant 128 == -128 must sign-extend to `-128i32`, NOT `+128i32`.
    let e0 = std::hint::black_box(Signed129::V0);
    let e127 = std::hint::black_box(Signed129::V127);
    let e128 = std::hint::black_box(Signed129::V128);
    assert_eq!(e0 as i32, 0);
    assert_eq!(e127 as i32, 127);
    assert_eq!(e128 as i32, -128);
    assert_eq!(e128 as i64, -128);

    100
}
"#;
    let res = lower_source_with_kind(TargetSpec::HOST, src, "wave56_semantics", true, CrateKind::Cdylib);
    assert_zero_reachable_stubs(TargetSpec::HOST, &res.st);

    let dir = std::env::temp_dir().join(format!("concorde-wave56-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("mkdir");
    let dylib = dir.join("libwave56.dylib");
    concorde_codegen::libout::compile_macho_arm64_cdylib_collect(&res.m, dylib.to_str().unwrap(), true)
        .expect("emit wave56 cdylib");
    let c_src = r#"
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
int main(int argc, char **argv) {
    void *h = dlopen(argv[1], RTLD_NOW);
    if (!h) { fprintf(stderr, "dlopen: %s\n", dlerror()); return 1; }
    uint64_t (*f)(void) = dlsym(h, "test_wave56");
    uint64_t got = f();
    if (got != 100ULL) { fprintf(stderr, "got %llu expected 100\n", got); return 2; }
    return 0;
}
"#;
    let c_path = dir.join("harness.c");
    let exe_path = dir.join("harness");
    std::fs::write(&c_path, c_src).expect("write C");
    let cc = std::process::Command::new("/usr/bin/cc")
        .args([c_path.to_str().unwrap(), "-o", exe_path.to_str().unwrap()])
        .output()
        .expect("cc");
    assert!(cc.status.success(), "cc failed: {}", String::from_utf8_lossy(&cc.stderr));
    let run = std::process::Command::new(&exe_path).arg(&dylib).output().expect("run");
    let _ = std::fs::remove_dir_all(&dir);
    assert!(run.status.success(), "wave56 harness failed: {}", String::from_utf8_lossy(&run.stderr));
}

#[test]
fn wave57_opt_tiers_execute_bit_exact_across_o0_o1_o2_o3_os_oz() {
    let src = r#"
use std::borrow::Cow;
use std::collections::BTreeMap;
use std::pin::Pin;
use std::sync::Arc;

#[derive(Clone, Debug, PartialEq)]
enum JsonVal {
    Null,
    Bool(bool),
    Number(i64),
    String(String),
    Array(Vec<JsonVal>),
    Object(BTreeMap<String, JsonVal>),
}

enum ValWrap {
    Owned(JsonVal),
    StaticRef(&'static JsonVal),
}

impl AsRef<JsonVal> for ValWrap {
    fn as_ref(&self) -> &JsonVal {
        match self {
            ValWrap::Owned(v) => v,
            ValWrap::StaticRef(v) => v,
        }
    }
}

struct ValErr<'a> {
    instance: Cow<'a, JsonVal>,
    code: u64,
    path: Arc<String>,
    schema: Arc<String>,
}

impl<'a> ValErr<'a> {
    fn to_owned(self) -> ValErr<'static> {
        ValErr {
            instance: Cow::Owned(self.instance.into_owned()),
            code: self.code,
            path: self.path,
            schema: self.schema,
        }
    }
}

#[allow(dead_code)]
struct BigOk {
    a: Vec<u64>,
    b: Vec<u64>,
    c: Arc<String>,
    d: Option<String>,
}

fn compile_like<'a>(v: &'a JsonVal, fail: bool) -> Result<BigOk, ValErr<'a>> {
    if fail {
        Err(ValErr {
            instance: Cow::Borrowed(v),
            code: 7,
            path: Arc::new(String::from("/p")),
            schema: Arc::new(String::from("/s")),
        })
    } else {
        Ok(BigOk { a: vec![1, 2], b: vec![3, 4], c: Arc::new(String::from("ok")), d: None })
    }
}

fn div_mod_check(x: u64, y: i64) -> u64 {
    let q10 = x / 10;
    let r10 = x % 10;
    let q7 = (y / 7) as u64;
    let r7 = (y % 7) as u64;
    q10.wrapping_add(r10).wrapping_add(q7).wrapping_add(r7)
}

fn sel_check(cond: bool, a: u64, b: u64) -> u64 {
    let x = if cond { a } else { 0 };
    let y = if !cond { a } else { b };
    x.wrapping_add(y)
}

fn loop_sum(xs: &[u64]) -> u64 {
    let mut acc = 0u64;
    let mut i = 0usize;
    while i < xs.len() {
        acc = acc.wrapping_add(xs[i].wrapping_mul(3).wrapping_add(1));
        i += 1;
    }
    acc
}

fn tco_sum(n: u64, acc: u64) -> u64 {
    if n == 0 { acc } else { tco_sum(n - 1, acc + n) }
}

#[unsafe(no_mangle)]
pub extern "C" fn test_wave57() -> u64 {
    let mut map = BTreeMap::new();
    map.insert(String::from("type"), JsonVal::String(String::from("object")));
    let root: &'static JsonVal = Box::leak(Box::new(JsonVal::Object(map)));
    let wrapped = Arc::pin(ValWrap::StaticRef(root));
    let rref: &JsonVal = (*wrapped).as_ref();
    let ok = compile_like(rref, false).map_err(ValErr::to_owned).is_ok();
    assert!(ok);
    let err = compile_like(rref, true).map_err(ValErr::to_owned).err().unwrap();
    assert_eq!(err.code, 7);
    assert!(matches!(&*err.instance, JsonVal::Object(_)));

    let dm = div_mod_check(std::hint::black_box(123456), std::hint::black_box(-95));
    let sc = sel_check(std::hint::black_box(true), 40, 2) + sel_check(std::hint::black_box(false), 40, 2);
    let ls = loop_sum(std::hint::black_box(&[1, 2, 3, 4, 5, 6, 7, 8]));
    let ts = tco_sum(std::hint::black_box(20), 0);
    dm.wrapping_add(sc).wrapping_add(ls).wrapping_add(ts)
}
"#;
    let modes = [
        ("o0", opt_mode::DEFAULT),
        ("o1", opt_mode::O1),
        ("o2", opt_mode::O2),
        ("o3", opt_mode::O3),
        ("os", opt_mode::OS),
        ("oz", opt_mode::OZ),
    ];
    let mut baseline: Option<String> = None;
    for (tag, mode) in modes {
        let mut res =
            try_lower_source_with_mode(TargetSpec::HOST, src, &format!("wave57_{tag}"), true, CrateKind::Cdylib, mode)
                .unwrap_or_else(|e| panic!("lower wave57_{tag}: {e}"));
        assert_zero_reachable_stubs(TargetSpec::HOST, &res.st);
        if res.m.has_nonnull {
            res.m.clear_nonnull(0..res.m.n_ops);
        }
        let dir = std::env::temp_dir().join(format!("concorde-wave57-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("mkdir");
        let dylib = dir.join(format!("libwave57_{tag}.dylib"));
        concorde_codegen::libout::compile_macho_arm64_cdylib_collect(&res.m, dylib.to_str().unwrap(), true)
            .expect("emit wave57 cdylib");
        let c_src = r#"
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
int main(int argc, char **argv) {
    void *h = dlopen(argv[1], RTLD_NOW);
    if (!h) { fprintf(stderr, "dlopen: %s\n", dlerror()); return 1; }
    uint64_t (*f)(void) = dlsym(h, "test_wave57");
    printf("%llu\n", (unsigned long long)f());
    return 0;
}
"#;
        let c_path = dir.join("harness.c");
        let exe_path = dir.join("harness");
        std::fs::write(&c_path, c_src).expect("write C");
        let cc = std::process::Command::new("/usr/bin/cc")
            .args([c_path.to_str().unwrap(), "-o", exe_path.to_str().unwrap()])
            .output()
            .expect("cc");
        assert!(cc.status.success(), "cc failed: {}", String::from_utf8_lossy(&cc.stderr));
        let run = std::process::Command::new(&exe_path).arg(&dylib).output().expect("run");
        let _ = std::fs::remove_dir_all(&dir);
        assert!(run.status.success(), "wave57_{tag} failed: {}", String::from_utf8_lossy(&run.stderr));
        let out = String::from_utf8(run.stdout).unwrap().trim().to_string();
        if let Some(ref base) = baseline {
            assert_eq!(&out, base, "wave57_{tag} output diverged from -O0 baseline");
        } else {
            baseline = Some(out);
        }
    }
}
