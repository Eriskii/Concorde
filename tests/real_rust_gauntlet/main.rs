//! End-to-end Real-Rust Hillclimb Gauntlet (100% sandboxed!).
//!
//! Compiles our VERBATIM `src/shaders/common.metal` + `src/shaders/frontend.metal` into a native
//! C++17 host shim (`libfe_shader_emu.dylib`) and runs real-world Rust programs through the FULL
//! 7-stage ErisRustCompiler pipeline:
//!   1. `modules::preprocess_crate` (multi-file crates, `mod`/`use`, macros, prelude)
//!   2. `lexer_fast::cpu_reference_lex` (bit-for-bit mirror of `lexer.metal`)
//!   3. `generics::cpu_reference_monomorphize` (bit-for-bit mirror of `generics.metal`)
//!   4. `borrowck::check_tokens_cpu_reference` (bit-for-bit mirror of `borrowck.metal`)
//!   5. **VERBATIM `src/shaders/frontend.metal`** (all 15 kernels + `extract_string_rodata` + `synthesize_trait_fns`)
//!   6. `Arm64Backend::compile_cpu_reference` (bit-for-bit mirror of `arm64.metal`)
//!   7. `macho::emit_macho_executable` (zero-linker ad-hoc SHA-256 signed macOS ARM64 Mach-O binary!)
//!
//! Then executes the program FOUR WAYS and asserts 100% bit-for-bit identical stdout & exit code:
//!   - Official `rustc`
//!   - `ErisRustCompiler` VM (`vm::execute_with_io`)
//!   - `ErisRustCompiler` Native ARM64 `MAP_JIT` (`Arm64Jit::call_with_io`)
//!   - `ErisRustCompiler` Standalone Zero-Linker Mach-O Executable (spawned OS process!)

mod bench;
mod pipeline;
mod shim;

use std::fs;
use std::path::PathBuf;

use erisrustcompiler::vm;

use pipeline::{compile_full_verbatim_pipeline, verify_example_against_rustc};

#[test]
fn gauntlet_01_hello_m3() {
    verify_example_against_rustc("examples/hello_m3.rs", "hello_m3");
}

#[test]
fn gauntlet_02_quicksort() {
    verify_example_against_rustc("examples/quicksort.rs", "quicksort");
}

#[test]
fn gauntlet_03_sieve() {
    verify_example_against_rustc("examples/sieve.rs", "sieve");
}

#[test]
fn gauntlet_04_sha256() {
    verify_example_against_rustc("examples/sha256.rs", "sha256");
}

#[test]
fn gauntlet_05_brainfuck() {
    verify_example_against_rustc("examples/brainfuck.rs", "brainfuck");
}

#[test]
fn gauntlet_06_multi_crate() {
    verify_example_against_rustc("examples/multi_crate/main.rs", "multi_crate");
}

#[test]
fn gauntlet_07_expr_eval() {
    verify_example_against_rustc("examples/expr_eval.rs", "expr_eval");
}

#[test]
fn gauntlet_08_generics_collections() {
    verify_example_against_rustc("examples/generics_collections.rs", "generics_collections");
}

#[test]
fn gauntlet_09_json_scanner() {
    verify_example_against_rustc("examples/json_scanner.rs", "json_scanner");
}

#[test]
fn gauntlet_10_crc32_base64() {
    verify_example_against_rustc("examples/crc32_base64.rs", "crc32_base64");
}

#[test]
fn gauntlet_11_raytracer_mandelbrot() {
    verify_example_against_rustc("examples/raytracer_mandelbrot.rs", "raytracer_mandelbrot");
}

#[test]
fn gauntlet_12_prng_siphash() {
    verify_example_against_rustc("examples/prng_siphash.rs", "prng_siphash");
}

#[test]
fn gauntlet_13_state_machine_and_iters() {
    verify_example_against_rustc("examples/state_machine_and_iters.rs", "state_machine_and_iters");
}

#[test]
fn gauntlet_14_patterns_tables_strings() {
    verify_example_against_rustc("examples/patterns_tables_strings.rs", "patterns_tables_strings");
}

#[test]
fn gauntlet_15_mini_lisp_eval() {
    verify_example_against_rustc("examples/mini_lisp_eval.rs", "mini_lisp_eval");
}

#[test]
fn gauntlet_16_dijkstra_and_lz77() {
    verify_example_against_rustc("examples/dijkstra_and_lz77.rs", "dijkstra_and_lz77");
}

#[test]
fn immutable_slice_swap_reverse_fill_errors() {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("target/debug/gauntlet_bins");
    fs::create_dir_all(&dir).unwrap();
    for (idx, body) in [
        "fn f(s: &[i64]) { s.swap(0, 1); } fn main() { let a = [1, 2]; f(&a[0..2]); }",
        "fn f(s: &[i64]) { s.reverse(); } fn main() { let a = [1, 2]; f(&a[0..2]); }",
        "fn f() { let a = [1, 2, 3]; a.fill(9); } fn main() { f(); }",
    ]
    .iter()
    .enumerate()
    {
        let bad = dir.join(format!("bad_imm_seq_{}.rs", idx));
        fs::write(&bad, body).unwrap();
        let res = compile_full_verbatim_pipeline(&bad, false);
        let _ = fs::remove_file(&bad);
        assert!(res.is_err(), "immutable sequence mutation case {} must fail compilation", idx);
    }
}

#[test]
fn gauntlet_17_http_regex_parser() {
    verify_example_against_rustc("examples/http_regex_parser.rs", "http_regex_parser");
}

#[test]
fn gauntlet_18_hashmap_wordcount() {
    verify_example_against_rustc("examples/hashmap_wordcount.rs", "hashmap_wordcount");
}

#[test]
fn gauntlet_19_matrix_fma_linalg() {
    verify_example_against_rustc("examples/matrix_fma_linalg.rs", "matrix_fma_linalg");
    // Also verify `OP_FMADD`, `OP_MADD`, and `OP_MSUB` were actually emitted in optimized MIR!
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let raw = compile_full_verbatim_pipeline(&root.join("examples/matrix_fma_linalg.rs"), true).unwrap();
    let opt = erisrustcompiler::opt::optimize_cpu_reference(&raw);
    let has_fmadd = opt.code.iter().any(|&w| (w & 0xFF) as u8 == erisrustcompiler::bytecode::OP_FMADD);
    let has_madd = opt.code.iter().any(|&w| (w & 0xFF) as u8 == erisrustcompiler::bytecode::OP_MADD);
    let has_msub = opt.code.iter().any(|&w| (w & 0xFF) as u8 == erisrustcompiler::bytecode::OP_MSUB);
    assert!(has_fmadd, "expected OP_FMADD in optimized MIR for matrix_fma_linalg.rs");
    assert!(has_madd, "expected auto-fused OP_MADD in optimized MIR for matrix_fma_linalg.rs");
    assert!(has_msub, "expected auto-fused OP_MSUB in optimized MIR for matrix_fma_linalg.rs");
}

#[test]
fn gauntlet_20_config_geometry_engine() {
    verify_example_against_rustc("examples/config_geometry_engine.rs", "config_geometry_engine");
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let raw = compile_full_verbatim_pipeline(&root.join("examples/config_geometry_engine.rs"), true).unwrap();
    let opt = erisrustcompiler::opt::optimize_cpu_reference(&raw);
    for (op, name) in [
        (erisrustcompiler::bytecode::OP_FFLOOR, "OP_FFLOOR"),
        (erisrustcompiler::bytecode::OP_FCEIL, "OP_FCEIL"),
        (erisrustcompiler::bytecode::OP_FROUND, "OP_FROUND"),
        (erisrustcompiler::bytecode::OP_FTRUNC, "OP_FTRUNC"),
    ] {
        assert!(
            opt.code.iter().any(|&w| (w & 0xFF) as u8 == op),
            "expected native 1-insn ARM64 {} in config_geometry_engine.rs",
            name
        );
    }
    // Verify immutable/aliased `extend_from_slice` is rejected by GPU Polonius borrowck
    let dir = root.join("target/debug/gauntlet_bins");
    fs::create_dir_all(&dir).unwrap();
    let bad = dir.join("bad_m17_ext.rs");
    fs::write(
        &bad,
        "fn main() { let mut v: Vec<i64> = vec![1, 2]; let r = &v; v.extend_from_slice(&[3, 4]); println!(\"{}\", r.len()); }\n",
    )
    .unwrap();
    let res = compile_full_verbatim_pipeline(&bad, true);
    let _ = fs::remove_file(&bad);
    assert!(res.is_err(), "extend_from_slice while borrowed must fail borrowck");
}

#[test]
fn gauntlet_21_text_analytics_csel() {
    verify_example_against_rustc("examples/text_analytics_csel.rs", "text_analytics_csel");
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let raw = compile_full_verbatim_pipeline(&root.join("examples/text_analytics_csel.rs"), true).unwrap();
    let opt = erisrustcompiler::opt::optimize_cpu_reference(&raw);
    let sel_cnt = opt
        .code
        .iter()
        .filter(|&&w| {
            matches!(
                (w & 0xFF) as u8,
                erisrustcompiler::bytecode::OP_SELECT | erisrustcompiler::bytecode::OP_CMP_SELECT
            )
        })
        .count();
    assert!(sel_cnt >= 4, "expected branchless OP_SELECT/OP_CMP_SELECT in text_analytics_csel.rs, got {}", sel_cnt);
    // Verify immutable `.chunks_mut(k)` is rejected!
    let dir = root.join("target/debug/gauntlet_bins");
    fs::create_dir_all(&dir).unwrap();
    let bad = dir.join("bad_m18_chunks_mut.rs");
    fs::write(&bad, "fn main() { let a = [1i64, 2, 3, 4]; for c in a.chunks_mut(2) { c[0] = 9; } }\n").unwrap();
    let res = compile_full_verbatim_pipeline(&bad, true);
    let _ = fs::remove_file(&bad);
    assert!(res.is_err(), "immutable chunks_mut must fail compilation");
}

#[test]
fn gauntlet_22_bfs_priority_format_parse() {
    verify_example_against_rustc("examples/bfs_priority_format_parse.rs", "bfs_priority_format_parse");
    // Verify borrowck catches mutating a VecDeque while borrowed!
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let dir = root.join("target/debug/gauntlet_bins");
    fs::create_dir_all(&dir).unwrap();
    let bad = dir.join("bad_m19_vecdeque.rs");
    fs::write(
        &bad,
        "use std::collections::VecDeque;\nfn main() { let mut q: VecDeque<i64> = VecDeque::new(); q.push_back(1); let r = &q; q.push_front(2); println!(\"{}\", r.len()); }\n",
    )
    .unwrap();
    let res = compile_full_verbatim_pipeline(&bad, true);
    let _ = fs::remove_file(&bad);
    assert!(res.is_err(), "push_front while VecDeque is borrowed must fail borrowck");
}

#[test]
fn gauntlet_23_sort_search_utf8_split_bits() {
    verify_example_against_rustc("examples/sort_search_utf8_split_bits.rs", "sort_search_utf8_split_bits");
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let raw = compile_full_verbatim_pipeline(&root.join("examples/sort_search_utf8_split_bits.rs"), true).unwrap();
    let opt = erisrustcompiler::opt::optimize_cpu_reference(&raw);
    for (op, name) in [
        (erisrustcompiler::bytecode::OP_CLZ, "OP_CLZ"),
        (erisrustcompiler::bytecode::OP_CTZ, "OP_CTZ"),
        (erisrustcompiler::bytecode::OP_BSWAP, "OP_BSWAP"),
        (erisrustcompiler::bytecode::OP_POPCNT, "OP_POPCNT"),
    ] {
        assert!(
            opt.code.iter().any(|&w| (w & 0xFF) as u8 == op),
            "expected hardware ARM64 bit intrinsic {} in sort_search_utf8_split_bits.rs",
            name
        );
    }
    // Verify immutable `.sort()` and aliased `.sort()` are both rejected!
    let dir = root.join("target/debug/gauntlet_bins");
    fs::create_dir_all(&dir).unwrap();
    for (idx, src) in [
        "fn main() { let a = [3i64, 1, 2]; a.sort(); }\n",
        "fn main() { let mut a = [3i64, 1, 2]; let r = &a[0]; a.sort(); println!(\"{}\", *r); }\n",
    ]
    .iter()
    .enumerate()
    {
        let bad = dir.join(format!("bad_m20_sort_{}.rs", idx));
        fs::write(&bad, src).unwrap();
        let res = compile_full_verbatim_pipeline(&bad, true);
        let _ = fs::remove_file(&bad);
        assert!(res.is_err(), "M20 sort safety case {} must fail compilation", idx);
    }
}

#[test]
fn gauntlet_24_rev_iter_strings_cmp_select() {
    verify_example_against_rustc("examples/rev_iter_strings_cmp_select.rs", "rev_iter_strings_cmp_select");
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let raw = compile_full_verbatim_pipeline(&root.join("examples/rev_iter_strings_cmp_select.rs"), true).unwrap();
    let opt = erisrustcompiler::opt::optimize_cpu_reference(&raw);
    let cmp_sel_cnt =
        opt.code.iter().filter(|&&w| (w & 0xFF) as u8 == erisrustcompiler::bytecode::OP_CMP_SELECT).count();
    assert!(cmp_sel_cnt >= 4, "expected fused OP_CMP_SELECT in rev_iter_strings_cmp_select.rs, got {}", cmp_sel_cnt);
    // Verify borrowck catches `String::pop()` while immutably borrowed!
    let dir = root.join("target/debug/gauntlet_bins");
    fs::create_dir_all(&dir).unwrap();
    let bad = dir.join("bad_m21_str_pop.rs");
    fs::write(
        &bad,
        "fn main() { let mut s = String::from(\"hi\"); let r = &s; let _ = s.pop(); println!(\"{}\", r.len()); }\n",
    )
    .unwrap();
    let res = compile_full_verbatim_pipeline(&bad, true);
    let _ = fs::remove_file(&bad);
    assert!(res.is_err(), "String::pop while borrowed must fail borrowck");
}

#[test]
fn gauntlet_25_functional_iter_pipelines() {
    verify_example_against_rustc("examples/functional_iter_pipelines.rs", "functional_iter_pipelines");
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let raw = compile_full_verbatim_pipeline(&root.join("examples/functional_iter_pipelines.rs"), true).unwrap();
    let opt = erisrustcompiler::opt::optimize_cpu_reference(&raw);
    // Verify tail-return if-conversion collapsed BOTH `max_i64` and `min_f64` to 2 MIR insns (`OP_CMP_SELECT; OP_RET`, 0 branches!)
    for fname in ["max_i64", "min_f64"] {
        let f = opt.functions.iter().find(|f| f.name == fname).unwrap_or_else(|| panic!("missing fn {}", fname));
        let sl = &opt.code[f.pc as usize..(f.pc + f.code_len) as usize];
        assert_eq!(
            sl.len(),
            2,
            "expected tail-return branchless 2-insn OP_CMP_SELECT; OP_RET in '{}':\n{}",
            fname,
            vm::disassemble(&opt)
        );
        assert_eq!((sl[0] & 0xFF) as u8, erisrustcompiler::bytecode::OP_CMP_SELECT);
        assert_eq!((sl[1] & 0xFF) as u8, erisrustcompiler::bytecode::OP_RET);
    }
    // Verify GPU Polonius borrowck rejects mutating a slice inside its own `.iter().for_each(...)`!
    let dir = root.join("target/debug/gauntlet_bins");
    fs::create_dir_all(&dir).unwrap();
    let bad = dir.join("bad_m22_iter_mut_alias.rs");
    fs::write(
        &bad,
        "fn main() { let mut a = [1i64, 2, 3]; a.iter().for_each(|&x| { a[0] = x; }); println!(\"{}\", a[0]); }\n",
    )
    .unwrap();
    let res = compile_full_verbatim_pipeline(&bad, true);
    let _ = fs::remove_file(&bad);
    assert!(res.is_err(), "mutating array inside its own .iter().for_each() must fail borrowck");
}

#[test]
fn gauntlet_26_float_fmt_combinators_generics() {
    verify_example_against_rustc("examples/float_fmt_combinators_generics.rs", "float_fmt_combinators_generics");
}

#[test]
fn gauntlet_27_zip_chain_and_opt_v5() {
    verify_example_against_rustc("examples/zip_chain_and_opt_v5.rs", "zip_chain_and_opt_v5");
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let raw = compile_full_verbatim_pipeline(&root.join("examples/zip_chain_and_opt_v5.rs"), true).unwrap();
    let opt = erisrustcompiler::opt::optimize_cpu_reference(&raw);

    // 1. Verify 24A promoted `[r0+0]` & `[r0+8]` in `slice_swap_and_sum` (and M33 fused them into 1 OP_LDP64!)
    //    AND 24B inverted its loop backedge (0 OP_JMP)!
    let f_sw = opt.functions.iter().find(|f| f.name == "slice_swap_and_sum").expect("missing slice_swap_and_sum");
    let sw_code = &opt.code[f_sw.pc as usize..(f_sw.pc + f_sw.code_len) as usize];
    let ld64_cnt = sw_code.iter().filter(|&&w| (w & 0xFF) as u8 == erisrustcompiler::bytecode::OP_LOAD64).count();
    let ldp64_cnt = sw_code.iter().filter(|&&w| (w & 0xFF) as u8 == erisrustcompiler::bytecode::OP_LDP64).count();
    assert_eq!(
        (ld64_cnt, ldp64_cnt),
        (0, 1),
        "expected 24A+M33 slice-header promotion + LDP64 fusion in slice_swap_and_sum:\n{}",
        vm::disassemble(&opt)
    );
    assert!(
        !sw_code.iter().any(|&w| (w & 0xFF) as u8 == erisrustcompiler::bytecode::OP_JMP),
        "expected 24B loop-backedge inversion to eliminate OP_JMP in slice_swap_and_sum:\n{}",
        vm::disassemble(&opt)
    );

    // 2. Verify 24B inverted the NaN-exact float loop backedge in `fp_step_count` (0 OP_JMP)!
    let f_fp = opt.functions.iter().find(|f| f.name == "fp_step_count").expect("missing fp_step_count");
    let fp_code = &opt.code[f_fp.pc as usize..(f_fp.pc + f_fp.code_len) as usize];
    assert!(
        !fp_code.iter().any(|&w| (w & 0xFF) as u8 == erisrustcompiler::bytecode::OP_JMP),
        "expected 24B loop-backedge inversion to eliminate OP_JMP in fp_step_count:\n{}",
        vm::disassemble(&opt)
    );

    // 3. Verify GPU Polonius borrowck catches aliasing `a.iter_mut().zip(a.iter())`!
    let dir = root.join("target/debug/gauntlet_bins");
    fs::create_dir_all(&dir).unwrap();
    let bad = dir.join("bad_m24_zip_mut_alias.rs");
    fs::write(
        &bad,
        "fn main() { let mut a = [1i64, 2, 3]; for (x, y) in a.iter_mut().zip(a.iter()) { *x += *y; } println!(\"{}\", a[0]); }\n",
    )
    .unwrap();
    let res = compile_full_verbatim_pipeline(&bad, true);
    let _ = fs::remove_file(&bad);
    assert!(res.is_err(), "aliasing a.iter_mut().zip(a.iter()) must fail borrowck");
}

#[test]
fn gauntlet_28_btree_flatmap_strings() {
    verify_example_against_rustc("examples/btree_flatmap_strings.rs", "btree_flatmap_strings");
    // Verify GPU Polonius borrowck catches use-after-move on `BTreeMap` and `Vec::retain` while borrowed!
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let dir = root.join("target/debug/gauntlet_bins");
    fs::create_dir_all(&dir).unwrap();
    for (idx, body) in [
        "use std::collections::BTreeMap; fn take(m: BTreeMap<i64, i64>) -> usize { m.len() } fn main() { let mut m: BTreeMap<i64, i64> = BTreeMap::new(); m.insert(1, 2); let _ = take(m); println!(\"{}\", m.len()); }\n",
        "fn main() { let mut v: Vec<i64> = vec![1, 2, 3]; let r = &v; v.retain(|&x| x > 1); println!(\"{}\", r.len()); }\n",
    ]
    .iter()
    .enumerate()
    {
        let bad = dir.join(format!("bad_m25_{}.rs", idx));
        fs::write(&bad, body).unwrap();
        let res = compile_full_verbatim_pipeline(&bad, true);
        let _ = fs::remove_file(&bad);
        assert!(res.is_err(), "M25 borrowck safety case {} must fail compilation", idx);
    }
}

#[test]
fn m15_hashmap_and_mem_swap_safety_errors() {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("target/debug/gauntlet_bins");
    fs::create_dir_all(&dir).unwrap();
    for (idx, body) in [
        // Immutable reference passed to `std::mem::swap` must fail with ERR_IMMUTABLE_ASSIGN
        "fn main() { let a = 1i64; let mut b = 2i64; std::mem::swap(&a, &mut b); }\n",
        // Immutable reference passed to `std::mem::replace` must fail with ERR_IMMUTABLE_ASSIGN
        "fn main() { let a = 1i64; let _ = std::mem::replace(&a, 2); }\n",
        // Use-after-move on non-Copy `HashMap` must be rejected by GPU Polonius borrowck
        "use std::collections::HashMap; fn take(m: HashMap<i64, i64>) -> usize { m.len() } fn main() { let mut m: HashMap<i64, i64> = HashMap::new(); m.insert(1, 2); let _ = take(m); println!(\"{}\", m.len()); }\n",
        // Calling `get_mut` while immutably borrowed must be rejected by GPU Polonius borrowck
        "use std::collections::HashMap; fn main() { let mut m: HashMap<i64, i64> = HashMap::new(); m.insert(1, 2); let r = &m; let _ = m.get_mut(&1); println!(\"{}\", r.len()); }\n",
    ]
    .iter()
    .enumerate()
    {
        let bad = dir.join(format!("bad_m15_{}.rs", idx));
        fs::write(&bad, body).unwrap();
        let res = compile_full_verbatim_pipeline(&bad, true);
        let _ = fs::remove_file(&bad);
        assert!(res.is_err(), "M15 safety error case {} must fail compilation", idx);
    }
}

#[test]
fn immutable_as_mut_slice_and_split_at_mut_errors() {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("target/debug/gauntlet_bins");
    fs::create_dir_all(&dir).unwrap();
    for (idx, body) in [
        "fn main() { let v: Vec<i64> = vec![1, 2, 3]; let s = v.as_mut_slice(); s[0] = 9; }\n",
        "fn main() { let a = [1i64, 2, 3, 4]; let (l, _) = a.split_at_mut(2); l[0] = 9; }\n",
        "fn main() { let v: Vec<i64> = vec![1, 2, 3]; let s = &mut v[0..2]; s[0] = 9; }\n",
        "fn main() { let mut v: Vec<i64> = vec![1, 2, 3]; let r = &v; let s = v.as_mut_slice(); println!(\"{} {}\", r.len(), s.len()); }\n",
    ]
    .iter()
    .enumerate()
    {
        let bad = dir.join(format!("bad_m14_mut_{}.rs", idx));
        fs::write(&bad, body).unwrap();
        let res = compile_full_verbatim_pipeline(&bad, true);
        let _ = fs::remove_file(&bad);
        assert!(res.is_err(), "immutable/aliasing M14 mutation case {} must fail compilation", idx);
    }
}

#[test]
fn struct_match_requires_exhaustive_fallback() {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("target/debug/gauntlet_bins");
    fs::create_dir_all(&dir).unwrap();
    let bad = dir.join("bad_struct_match.rs");
    fs::write(
        &bad,
        r#"
struct Pt { x: i64, y: i64 }
fn f(p: Pt) -> i64 {
    match p {
        Pt { x: 0, y } => y,
    }
}
fn main() { println!("{}", f(Pt { x: 0, y: 1 })); }
"#,
    )
    .unwrap();
    let res = compile_full_verbatim_pipeline(&bad, false);
    let _ = fs::remove_file(&bad);
    assert!(res.is_err(), "refutable-only struct match must return ERR_NON_EXHAUSTIVE");
}

#[test]
fn labeled_break_unknown_label_errors() {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("target/debug/gauntlet_bins");
    fs::create_dir_all(&dir).unwrap();
    let bad = dir.join("bad_label_break.rs");
    fs::write(
        &bad,
        r#"
fn main() {
    'a: loop {
        break 'missing;
    }
}
"#,
    )
    .unwrap();
    let res = compile_full_verbatim_pipeline(&bad, false);
    let _ = fs::remove_file(&bad);
    assert!(res.is_err(), "break to unknown label must fail compilation");
}

#[test]
fn guarded_match_requires_fallback_exhaustiveness() {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("target/debug/gauntlet_bins");
    fs::create_dir_all(&dir).unwrap();
    let bad = dir.join("bad_guarded_match.rs");
    fs::write(
        &bad,
        r#"
enum Flag { A = 100, B = 200 }
fn f(x: Flag) -> i64 {
    match x {
        Flag::A if true => 1,
        Flag::B => 2,
    }
}
fn main() { println!("{}", f(Flag::A)); }
"#,
    )
    .unwrap();
    let res = compile_full_verbatim_pipeline(&bad, false);
    let _ = fs::remove_file(&bad);
    assert!(res.is_err(), "guarded match arm must NOT satisfy exhaustiveness");
}

#[test]
fn gauntlet_29_aggregate_vec_and_slices() {
    verify_example_against_rustc("examples/aggregate_vec_and_slices.rs", "aggregate_vec_and_slices");
}

#[test]
fn gauntlet_30_char_strings_and_combinators() {
    verify_example_against_rustc("examples/char_strings_and_combinators.rs", "char_strings_and_combinators");
}

#[test]
fn gauntlet_31_entry_scan_windows_and_str() {
    verify_example_against_rustc("examples/entry_scan_windows_and_str.rs", "entry_scan_windows_and_str");
}

#[test]
fn immutable_m30_entry_borrowck_errors() {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("target/debug/gauntlet_bins");
    fs::create_dir_all(&dir).unwrap();
    for (tag, snippet) in [
        (
            "imm_hashmap_entry",
            "use std::collections::HashMap; fn main() { let m: HashMap<i64, i64> = HashMap::new(); *m.entry(1).or_insert(0) += 1; }",
        ),
        (
            "imm_btreemap_entry",
            "use std::collections::BTreeMap; fn main() { let m: BTreeMap<i64, i64> = BTreeMap::new(); *m.entry(1).or_default() += 1; }",
        ),
        (
            "aliased_hashmap_entry",
            "use std::collections::HashMap; fn main() { let mut m: HashMap<i64, i64> = HashMap::new(); m.insert(1, 2); let r = &m; *m.entry(3).or_insert(0) += 1; println!(\"{}\", r.len()); }",
        ),
    ] {
        let bad = dir.join(format!("bad_m30_{}.rs", tag));
        fs::write(&bad, snippet).unwrap();
        let res = compile_full_verbatim_pipeline(&bad, true);
        let _ = fs::remove_file(&bad);
        assert!(res.is_err(), "expected borrowck/mutability error for {}", tag);
    }
}

#[test]
fn immutable_m28_string_vec_mut_errors() {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("target/debug/gauntlet_bins");
    fs::create_dir_all(&dir).unwrap();
    for (tag, snippet) in [
        ("str_insert_str", "fn main() { let s = String::from(\"ab\"); s.insert_str(1, \"x\"); }"),
        ("str_split_off", "fn main() { let s = String::from(\"ab\"); let _ = s.split_off(1); }"),
        ("str_retain", "fn main() { let s = String::from(\"ab\"); s.retain(|c| c != 'a'); }"),
        ("vec_append_dst", "fn main() { let a = vec![1i64]; let mut b = vec![2i64]; a.append(&mut b); }"),
        ("vec_split_off", "fn main() { let a = vec![1i64, 2]; let _ = a.split_off(1); }"),
        (
            "str_aliased_insert",
            "fn main() { let mut s = String::from(\"ab\"); let r = &s; s.insert_str(1, \"x\"); println!(\"{}\", r.len()); }",
        ),
        (
            "vec_aliased_append",
            "fn main() { let mut a = vec![1i64]; let mut b = vec![2i64]; let r = &a; a.append(&mut b); println!(\"{}\", r.len()); }",
        ),
    ] {
        let bad = dir.join(format!("bad_m28_{}.rs", tag));
        fs::write(&bad, snippet).unwrap();
        let res = compile_full_verbatim_pipeline(&bad, true);
        let _ = fs::remove_file(&bad);
        assert!(res.is_err(), "expected borrowck/mutability error for {}", tag);
    }
}

#[test]
fn immutable_rotate_and_chunks_exact_mut_errors() {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("target/debug/gauntlet_bins");
    fs::create_dir_all(&dir).unwrap();
    for (tag, snippet) in [
        ("rot_l", "fn f(s: &[i64]) { s.rotate_left(1); } fn main() { let a = [1, 2]; f(&a); }"),
        ("rot_r", "fn main() { let a = [1, 2, 3]; a.rotate_right(1); }"),
        (
            "ce_mut",
            "fn f(s: &[i64]) { for c in s.chunks_exact_mut(2) { c[0] = 9; } } fn main() { let a = [1, 2]; f(&a); }",
        ),
    ] {
        let bad = dir.join(format!("bad_m26_{}.rs", tag));
        fs::write(&bad, snippet).unwrap();
        let res = compile_full_verbatim_pipeline(&bad, true);
        let _ = fs::remove_file(&bad);
        assert!(res.is_err(), "expected immutability error for {}", tag);
    }
}

#[test]
fn gauntlet_32_sort_by_ordering_option_mut() {
    verify_example_against_rustc("examples/sort_by_ordering_option_mut.rs", "sort_by_ordering_option_mut");
}

#[test]
fn immutable_m32_sort_and_option_mut_errors() {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("target/debug/gauntlet_bins");
    fs::create_dir_all(&dir).unwrap();
    for (tag, snippet) in [
        ("sort_by_immut", "fn main() { let v: Vec<i64> = vec![3, 1, 2]; v.sort_by(|a, b| a.cmp(b)); }"),
        ("sort_by_key_immut", "fn main() { let v: Vec<i64> = vec![3, 1, 2]; v.sort_by_key(|&x| -x); }"),
        ("opt_take_immut", "fn main() { let o: Option<i64> = Some(1); let _ = o.take(); }"),
        ("opt_replace_immut", "fn main() { let o: Option<i64> = Some(1); let _ = o.replace(2); }"),
        ("opt_get_or_ins_immut", "fn main() { let o: Option<i64> = None; let _ = o.get_or_insert(5); }"),
        ("opt_as_mut_immut", "fn main() { let o: Option<i64> = Some(1); let _ = o.as_mut(); }"),
    ] {
        let bad = dir.join(format!("bad_m32_{}.rs", tag));
        fs::write(&bad, snippet).unwrap();
        let res = compile_full_verbatim_pipeline(&bad, true);
        let _ = fs::remove_file(&bad);
        assert!(res.is_err(), "expected borrowck/immutability error for {}", tag);
    }
}

#[test]
fn gauntlet_33_try_fold_drain_zip_search() {
    verify_example_against_rustc("examples/try_fold_drain_zip_search.rs", "try_fold_drain_zip_search");
}

#[test]
fn immutable_m34_vec_mut_errors() {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("target/debug/gauntlet_bins");
    fs::create_dir_all(&dir).unwrap();
    for (tag, snippet) in [
        ("drain_immut", "fn main() { let v: Vec<i64> = vec![1, 2, 3]; let _: Vec<i64> = v.drain(0..1).collect(); }"),
        ("drain_stmt_immut", "fn main() { let v: Vec<i64> = vec![1, 2, 3]; v.drain(0..1); }"),
        ("resize_with_immut", "fn main() { let v: Vec<i64> = vec![1, 2]; v.resize_with(4, || 0); }"),
        ("dedup_by_immut", "fn main() { let v: Vec<i64> = vec![1, 1, 2]; v.dedup_by(|a, b| *a == *b); }"),
        ("dedup_by_key_immut", "fn main() { let v: Vec<i64> = vec![1, 1, 2]; v.dedup_by_key(|x| *x); }"),
        (
            "drain_aliased",
            "fn main() { let mut v: Vec<i64> = vec![1, 2, 3]; let r = &v; v.drain(0..1); println!(\"{}\", r.len()); }",
        ),
    ] {
        let bad = dir.join(format!("bad_m34_{}.rs", tag));
        fs::write(&bad, snippet).unwrap();
        let res = compile_full_verbatim_pipeline(&bad, true);
        let _ = fs::remove_file(&bad);
        assert!(res.is_err(), "expected borrowck/immutability error for {}", tag);
    }
}

#[test]
fn gauntlet_34_sets_retain_slice_match() {
    verify_example_against_rustc("examples/sets_retain_slice_match.rs", "sets_retain_slice_match");
}

#[test]
fn immutable_m36_mut_collection_errors() {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("target/debug/gauntlet_bins");
    fs::create_dir_all(&dir).unwrap();
    for (tag, snippet) in [
        (
            "hm_retain_immut",
            "use std::collections::HashMap; fn main() { let m: HashMap<i64, i64> = HashMap::new(); m.retain(|&_k, v| *v > 0); }",
        ),
        (
            "bm_retain_immut",
            "use std::collections::BTreeMap; fn main() { let m: BTreeMap<i64, i64> = BTreeMap::new(); m.retain(|&_k, v| *v > 0); }",
        ),
        (
            "hs_retain_immut",
            "use std::collections::HashSet; fn main() { let s: HashSet<i64> = HashSet::new(); s.retain(|&x| x > 0); }",
        ),
        (
            "bs_retain_immut",
            "use std::collections::BTreeSet; fn main() { let s: BTreeSet<i64> = BTreeSet::new(); s.retain(|&x| x > 0); }",
        ),
        ("str_drain_immut", "fn main() { let s = String::from(\"abc\"); let _: String = s.drain(0..1).collect(); }"),
        ("str_replace_range_immut", "fn main() { let s = String::from(\"abc\"); s.replace_range(0..1, \"z\"); }"),
        (
            "str_replace_range_aliased",
            "fn main() { let mut s = String::from(\"abc\"); let r = &s; s.replace_range(0..1, \"z\"); println!(\"{}\", r.len()); }",
        ),
    ] {
        let bad = dir.join(format!("bad_m36_{}.rs", tag));
        fs::write(&bad, snippet).unwrap();
        let res = compile_full_verbatim_pipeline(&bad, true);
        let _ = fs::remove_file(&bad);
        assert!(res.is_err(), "expected borrowck/immutability error for {}", tag);
    }
}

#[test]
fn gauntlet_35_let_else_generators_slices_deque() {
    verify_example_against_rustc("examples/let_else_generators_slices_deque.rs", "let_else_generators_slices_deque");
}

#[test]
fn immutable_m38_mut_errors() {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("target/debug/gauntlet_bins");
    fs::create_dir_all(&dir).unwrap();
    for (tag, snippet) in [
        (
            "copy_from_slice_immut",
            "fn main() { let dst = [0i64; 3]; let src = [1i64, 2, 3]; dst.copy_from_slice(&src); }",
        ),
        (
            "copy_from_slice_sub_immut",
            "fn main() { let dst = [0i64; 4]; let src = [1i64, 2]; dst[1..3].copy_from_slice(&src); }",
        ),
        (
            "clone_from_slice_immut",
            "fn main() { let dst = [0i64; 2]; let src = [1i64, 2]; dst.clone_from_slice(&src); }",
        ),
        (
            "copy_from_slice_aliased",
            "fn main() { let mut dst = [0i64; 2]; let r = &dst; let src = [1i64, 2]; dst.copy_from_slice(&src); println!(\"{}\", r[0]); }",
        ),
        (
            "deque_retain_immut",
            "use std::collections::VecDeque; fn main() { let dq: VecDeque<i64> = VecDeque::new(); dq.retain(|&x| x > 0); }",
        ),
        (
            "deque_rotate_left_immut",
            "use std::collections::VecDeque; fn main() { let dq: VecDeque<i64> = VecDeque::new(); dq.rotate_left(0); }",
        ),
        (
            "deque_rotate_right_immut",
            "use std::collections::VecDeque; fn main() { let dq: VecDeque<i64> = VecDeque::new(); dq.rotate_right(0); }",
        ),
    ] {
        let bad = dir.join(format!("bad_m38_{}.rs", tag));
        fs::write(&bad, snippet).unwrap();
        let res = compile_full_verbatim_pipeline(&bad, true);
        let _ = fs::remove_file(&bad);
        assert!(res.is_err(), "expected borrowck/immutability error for {}", tag);
    }
}

#[test]
fn gauntlet_36_derive_clone_float_transpose_slices() {
    verify_example_against_rustc(
        "examples/derive_clone_float_transpose_slices.rs",
        "derive_clone_float_transpose_slices",
    );
}

#[test]
fn immutable_m40_mut_and_drop_errors() {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("target/debug/gauntlet_bins");
    fs::create_dir_all(&dir).unwrap();
    for (tag, snippet) in [
        ("first_mut_immut", "fn main() { let a = [1i64, 2, 3]; let _ = a.first_mut(); }"),
        ("last_mut_immut", "fn main() { let a = [1i64, 2, 3]; let _ = a.last_mut(); }"),
        ("split_first_mut_immut", "fn main() { let a = [1i64, 2, 3]; let _ = a.split_first_mut(); }"),
        ("split_last_mut_immut", "fn main() { let a = [1i64, 2, 3]; let _ = a.split_last_mut(); }"),
        ("retain_mut_immut", "fn main() { let v: Vec<i64> = vec![1, 2]; v.retain_mut(|x| { *x += 1; true }); }"),
        (
            "retain_mut_aliased",
            "fn main() { let mut v: Vec<i64> = vec![1, 2]; let r = &v; v.retain_mut(|x| { *x += 1; true }); println!(\"{}\", r.len()); }",
        ),
        ("mem_take_immut", "fn main() { let s = String::from(\"a\"); let _ = std::mem::take(&s); }"),
        ("drop_use_after_move", "fn main() { let s = String::from(\"a\"); drop(s); println!(\"{}\", s.len()); }"),
        (
            "mem_drop_use_after_move",
            "fn main() { let v: Vec<i64> = vec![1, 2]; std::mem::drop(v); println!(\"{}\", v.len()); }",
        ),
    ] {
        let bad = dir.join(format!("bad_m40_{}.rs", tag));
        fs::write(&bad, snippet).unwrap();
        let res = compile_full_verbatim_pipeline(&bad, true);
        let _ = fs::remove_file(&bad);
        assert!(res.is_err(), "expected borrowck/immutability/move error for {}", tag);
    }
}

#[test]
fn gauntlet_37_derive_ord_math_inspect_slices() {
    verify_example_against_rustc("examples/derive_ord_math_inspect_slices.rs", "derive_ord_math_inspect_slices");
}

#[test]
fn immutable_m42_mut_and_move_errors() {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("target/debug/gauntlet_bins");
    fs::create_dir_all(&dir).unwrap();
    for (tag, snippet) in [
        ("get_mut_immut", "fn main() { let a = [1i64, 2, 3]; let _ = a.get_mut(0); }"),
        ("get_mut_vec_immut", "fn main() { let v: Vec<i64> = vec![1, 2]; let _ = v.get_mut(0); }"),
        ("pop_if_immut", "fn main() { let v: Vec<i64> = vec![1, 2]; let _ = v.pop_if(|x| *x > 0); }"),
        (
            "pop_if_aliased",
            "fn main() { let mut v: Vec<i64> = vec![1, 2]; let r = &v; let _ = v.pop_if(|x| *x > 0); println!(\"{}\", r.len()); }",
        ),
        (
            "btreemap_into_keys_use_after_move",
            "use std::collections::BTreeMap; fn main() { let mut m: BTreeMap<i64, i64> = BTreeMap::new(); m.insert(1, 2); let _: Vec<i64> = m.into_keys().collect(); println!(\"{}\", m.len()); }",
        ),
        (
            "hashmap_into_values_use_after_move",
            "use std::collections::HashMap; fn main() { let mut m: HashMap<i64, i64> = HashMap::new(); m.insert(1, 2); let _: i64 = m.into_values().sum(); println!(\"{}\", m.len()); }",
        ),
    ] {
        let bad = dir.join(format!("bad_m42_{}.rs", tag));
        fs::write(&bad, snippet).unwrap();
        let res = compile_full_verbatim_pipeline(&bad, true);
        let _ = fs::remove_file(&bad);
        assert!(res.is_err(), "expected borrowck/immutability/move error for {}", tag);
    }
}

#[test]
fn gauntlet_38_fmt_debug_extend_slices() {
    verify_example_against_rustc("examples/fmt_debug_extend_slices.rs", "fmt_debug_extend_slices");
}

#[test]
fn immutable_m44_mut_and_move_errors() {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("target/debug/gauntlet_bins");
    fs::create_dir_all(&dir).unwrap();
    for (tag, snippet) in [
        ("vec_extend_immut", "fn main() { let v: Vec<i64> = vec![1, 2]; v.extend(3..5); }"),
        ("str_extend_immut", "fn main() { let s = String::from(\"a\"); s.extend(['b']); }"),
        ("fill_with_immut", "fn main() { let a = [1i64, 2, 3]; a.fill_with(|| 0); }"),
        (
            "swap_with_slice_recv_immut",
            "fn main() { let a = [1i64, 2]; let mut b = [3i64, 4]; a.swap_with_slice(&mut b); }",
        ),
        (
            "swap_with_slice_arg_immut",
            "fn main() { let mut a = [1i64, 2]; let b = [3i64, 4]; a.swap_with_slice(&mut b); }",
        ),
        ("extend_from_within_immut", "fn main() { let v: Vec<i64> = vec![1, 2, 3]; v.extend_from_within(0..2); }"),
        (
            "extend_from_within_aliased",
            "fn main() { let mut v: Vec<i64> = vec![1, 2, 3]; let r = &v; v.extend_from_within(0..2); println!(\"{}\", r.len()); }",
        ),
    ] {
        let bad = dir.join(format!("bad_m44_{}.rs", tag));
        fs::write(&bad, snippet).unwrap();
        let res = compile_full_verbatim_pipeline(&bad, true);
        let _ = fs::remove_file(&bad);
        assert!(res.is_err(), "expected borrowck/immutability error for {}", tag);
    }
}

#[test]
fn gauntlet_39_sci_fmt_constfn_iter_cmp_splice() {
    verify_example_against_rustc("examples/sci_fmt_constfn_iter_cmp_splice.rs", "sci_fmt_constfn_iter_cmp_splice");
}

#[test]
fn immutable_m46_mut_errors() {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("target/debug/gauntlet_bins");
    fs::create_dir_all(&dir).unwrap();
    for (tag, snippet) in [
        (
            "btreemap_pop_first_immut",
            "use std::collections::BTreeMap; fn main() { let m: BTreeMap<i64, i64> = BTreeMap::new(); let _ = m.pop_first(); }",
        ),
        (
            "btreemap_pop_last_immut",
            "use std::collections::BTreeMap; fn main() { let m: BTreeMap<i64, i64> = BTreeMap::new(); let _ = m.pop_last(); }",
        ),
        ("vec_splice_immut", "fn main() { let v: Vec<i64> = vec![1, 2, 3]; v.splice(0..1, [9]); }"),
        (
            "vec_splice_aliased",
            "fn main() { let mut v: Vec<i64> = vec![1, 2, 3]; let r = &v; v.splice(0..1, [9]); println!(\"{}\", r.len()); }",
        ),
    ] {
        let bad = dir.join(format!("bad_m46_{}.rs", tag));
        fs::write(&bad, snippet).unwrap();
        let res = compile_full_verbatim_pipeline(&bad, true);
        let _ = fs::remove_file(&bad);
        assert!(res.is_err(), "expected borrowck/immutability error for {}", tag);
    }
}
