//! Offline Polonius unit tests, Metal shader parity tests, and AGX safety checks.

use super::*;
use crate::bytecode::{ERR_BORROW_CONFLICT, ERR_DANGLING_REF, ERR_USE_AFTER_MOVE, fnv1a_32};

const POLONIUS_CASES: &[(&str, &str, u32)] = &[
    // --- Required Polonius NLL & Borrow Conflict Cases ---
    ("valid_nll", "fn ok() -> i64 { let mut x = 1; let r = &x; let y = *r; x = 2; y + x }", ERR_NONE),
    ("conflict_mut_while_shared_live", "fn bad() -> i64 { let mut x = 1; let r = &x; x = 2; *r }", ERR_BORROW_CONFLICT),
    (
        "conflict_two_mut",
        "fn bad() -> i64 { let mut x = 1; let r1 = &mut x; let r2 = &mut x; *r1 + *r2 }",
        ERR_BORROW_CONFLICT,
    ),
    (
        "conflict_shared_and_mut",
        "fn bad() -> i64 { let mut x = 1; let r1 = &x; let r2 = &mut x; *r1 + *r2 }",
        ERR_BORROW_CONFLICT,
    ),
    (
        "conflict_mut_and_shared",
        "fn bad() -> i64 { let mut x = 1; let r1 = &mut x; let r2 = &x; *r1 + *r2 }",
        ERR_BORROW_CONFLICT,
    ),
    ("valid_two_shared", "fn ok() -> i64 { let x = 1; let r1 = &x; let r2 = &x; *r1 + *r2 }", ERR_NONE),
    (
        "valid_two_mut_sequential_nll",
        "fn ok() -> i64 { let mut x = 1; let r1 = &mut x; *r1 = 10; let r2 = &mut x; *r2 = 20; x }",
        ERR_NONE,
    ),
    (
        "valid_ref_rebind_nll",
        "fn ok() -> i64 { let mut x = 1; let y = 2; let mut r = &x; let a = *r; r = &y; x = 10; a + *r + x }",
        ERR_NONE,
    ),
    (
        "conflict_copied_ref_origin_subset",
        "fn bad() -> i64 { let mut x = 1; let r1 = &x; let r2 = r1; x = 2; *r2 }",
        ERR_BORROW_CONFLICT,
    ),
    (
        "conflict_read_during_mut_borrow",
        "fn bad() -> i64 { let mut x = 1; let r = &mut x; let y = x; *r = 5; y }",
        ERR_BORROW_CONFLICT,
    ),
    ("conflict_write_behind_shared_ref", "fn bad() -> i64 { let x = 1; let r = &x; *r = 5; *r }", ERR_BORROW_CONFLICT),
    (
        "conflict_same_call_two_mut",
        "fn f(a: &mut i64, b: &mut i64) -> i64 { *a + *b } fn bad() -> i64 { let mut x = 1; f(&mut x, &mut x) }",
        ERR_BORROW_CONFLICT,
    ),
    (
        "valid_same_call_two_shared",
        "fn f(a: &i64, b: &i64) -> i64 { *a + *b } fn ok() -> i64 { let x = 1; f(&x, &x) }",
        ERR_NONE,
    ),
    (
        "conflict_loop_carried_borrow",
        "fn bad() -> i64 { let mut x = 1; let r = &x; let mut i = 0; while i < 3 { let v = *r; x = v + 1; i += 1; } 0 }",
        ERR_BORROW_CONFLICT,
    ),
    ("valid_nll_rhs_before_lhs", "fn ok() -> i64 { let mut x = 1; let r = &x; x = *r; x }", ERR_NONE),
    (
        "conflict_rhs_still_live_after_assign",
        "fn bad() -> i64 { let mut x = 1; let r = &x; x = *r; *r }",
        ERR_BORROW_CONFLICT,
    ),
    // --- Move Semantics, Branches, Re-init, and Loop Back-Edges ---
    (
        "uam_struct_consume",
        "struct Point { x: i64, y: i64 } fn consume(p: Point) -> i64 { p.x } \
             fn bad() -> i64 { let p = Point { x: 1, y: 2 }; consume(p); p.x }",
        ERR_USE_AFTER_MOVE,
    ),
    (
        "uam_if_branch_move",
        "struct Point { x: i64, y: i64 } fn consume(p: Point) -> i64 { p.x } \
             fn bad(c: bool) -> i64 { let p = Point { x: 1, y: 2 }; if c { consume(p); } p.x }",
        ERR_USE_AFTER_MOVE,
    ),
    (
        "valid_move_then_reinit",
        "struct Point { x: i64, y: i64 } fn consume(p: Point) -> i64 { p.x } \
             fn ok() -> i64 { let mut p = Point { x: 1, y: 2 }; consume(p); p = Point { x: 3, y: 4 }; p.x }",
        ERR_NONE,
    ),
    (
        "uam_loop_backedge_move",
        "struct Point { x: i64, y: i64 } fn consume(p: Point) -> i64 { p.x } \
             fn bad() -> i64 { let p = Point { x: 1, y: 2 }; let mut i = 0; while i < 3 { consume(p); i += 1; } 0 }",
        ERR_USE_AFTER_MOVE,
    ),
    (
        "valid_loop_move_and_reinit",
        "struct Point { x: i64, y: i64 } fn consume(p: Point) -> i64 { p.x } \
             fn ok() -> i64 { let mut p = Point { x: 1, y: 2 }; let mut i = 0; \
             while i < 3 { consume(p); p = Point { x: i, y: i }; i += 1; } p.x }",
        ERR_NONE,
    ),
    (
        "valid_loop_move_then_break",
        "struct Point { x: i64, y: i64 } fn consume(p: Point) -> i64 { p.x } \
             fn ok() -> i64 { let p = Point { x: 1, y: 2 }; let mut i = 0; \
             while i < 3 { if i == 1 { consume(p); break; } i += 1; } 0 }",
        ERR_NONE,
    ),
    (
        "valid_copy_derive_struct",
        "#[derive(Copy, Clone)] struct Small { x: i64 } fn take(s: Small) -> i64 { s.x } \
             fn ok() -> i64 { let s = Small { x: 1 }; take(s); s.x }",
        ERR_NONE,
    ),
    (
        "uam_cross_fn_noncopy_return",
        "struct Point { x: i64, y: i64 } fn make_pt() -> Point { Point { x: 1, y: 2 } } \
             fn eat(p: Point) -> i64 { p.x } fn bad() -> i64 { let p = make_pt(); eat(p); p.x }",
        ERR_USE_AFTER_MOVE,
    ),
    (
        "uam_vec_move",
        "fn eat(v: Vec<i64>) -> i64 { 0 } fn bad() -> i64 { let v = Vec::new(); eat(v); v.len() }",
        ERR_USE_AFTER_MOVE,
    ),
    (
        "conflict_for_iterator_invalidation",
        "fn bad() -> i64 { let mut v = Vec::new(); for x in &v { v.push(1); } 0 }",
        ERR_BORROW_CONFLICT,
    ),
    ("valid_box_deref_multi_read", "fn ok() -> i64 { let b = Box::new(5); let x = *b; let y = *b; x + y }", ERR_NONE),
    (
        "uam_box_move_then_deref",
        "fn eat_box(b: Box<i64>) -> i64 { *b } fn bad() -> i64 { let b = Box::new(5); eat_box(b); *b }",
        ERR_USE_AFTER_MOVE,
    ),
    (
        "uam_borrow_after_move",
        "struct Point { x: i64, y: i64 } fn eat(p: Point) -> i64 { p.x } \
             fn bad() -> i64 { let p = Point { x: 1, y: 2 }; eat(p); let r = &p; r.x }",
        ERR_USE_AFTER_MOVE,
    ),
    (
        "conflict_move_while_borrowed",
        "struct Point { x: i64, y: i64 } fn eat(p: Point) -> i64 { p.x } \
             fn bad() -> i64 { let p = Point { x: 1, y: 2 }; let r = &p; eat(p); r.x }",
        ERR_BORROW_CONFLICT,
    ),
    (
        "uam_double_move_same_call",
        "struct Point { x: i64, y: i64 } fn two(a: Point, b: Point) -> i64 { a.x + b.x } \
             fn bad() -> i64 { let p = Point { x: 1, y: 2 }; two(p, p) }",
        ERR_USE_AFTER_MOVE,
    ),
    (
        "valid_reinit_both_branches",
        "struct Point { x: i64, y: i64 } fn eat(p: Point) -> i64 { p.x } \
             fn ok(c: bool) -> i64 { let mut p = Point { x: 1, y: 2 }; eat(p); \
             if c { p = Point { x: 3, y: 4 }; } else { p = Point { x: 5, y: 6 }; } p.x }",
        ERR_NONE,
    ),
    (
        "uam_reinit_only_one_branch",
        "struct Point { x: i64, y: i64 } fn eat(p: Point) -> i64 { p.x } \
             fn bad(c: bool) -> i64 { let mut p = Point { x: 1, y: 2 }; eat(p); \
             if c { p = Point { x: 3, y: 4 }; } p.x }",
        ERR_USE_AFTER_MOVE,
    ),
    // --- Dangling Reference Checks ---
    ("dangling_direct_return", "fn bad() -> &i64 { let x = 5; return &x; }", ERR_DANGLING_REF),
    ("dangling_indirect_tail", "fn bad() -> &i64 { let x = 5; let r = &x; r }", ERR_DANGLING_REF),
    ("dangling_chained_ref", "fn bad() -> &i64 { let x = 5; let r1 = &x; let r2 = r1; return r2; }", ERR_DANGLING_REF),
    (
        "dangling_conditional_branch",
        "fn bad(p: &i64, c: bool) -> &i64 { let x = 5; let r = if c { p } else { &x }; r }",
        ERR_DANGLING_REF,
    ),
    ("dangling_val_param_ref", "fn bad(x: i64) -> &i64 { &x }", ERR_DANGLING_REF),
    ("valid_return_param_ref", "fn ok(x: &i64) -> &i64 { x }", ERR_NONE),
    ("valid_return_param_ref_via_local", "fn ok(x: &i64) -> &i64 { let r = x; r }", ERR_NONE),
    ("valid_return_param_field_ref", "struct Point { x: i64, y: i64 } fn ok(p: &Point) -> &i64 { &p.x }", ERR_NONE),
    // --- Methods, Match Arms, Ref-Returning Callees, and Shadowing ---
    (
        "conflict_impl_mut_method_while_borrowed",
        "struct Point { x: i64, y: i64 } impl Point { fn bump(&mut self) { self.x += 1; } } \
             fn bad() -> i64 { let mut p = Point { x: 1, y: 2 }; let r = &p; p.bump(); r.x }",
        ERR_BORROW_CONFLICT,
    ),
    (
        "valid_impl_mut_method_nll",
        "struct Point { x: i64, y: i64 } impl Point { fn bump(&mut self) { self.x += 1; } } \
             fn ok() -> i64 { let mut p = Point { x: 1, y: 2 }; let r = &p; let a = r.x; p.bump(); a + p.x }",
        ERR_NONE,
    ),
    (
        "uam_impl_by_value_self_method",
        "struct Point { x: i64, y: i64 } impl Point { fn into_x(self) -> i64 { self.x } } \
             fn bad() -> i64 { let p = Point { x: 1, y: 2 }; let a = p.into_x(); a + p.y }",
        ERR_USE_AFTER_MOVE,
    ),
    (
        "valid_impl_ref_self_return_field",
        "struct Point { x: i64, y: i64 } impl Point { fn get_x(&self) -> &i64 { &self.x } }",
        ERR_NONE,
    ),
    (
        "dangling_impl_val_self_return_field",
        "struct Point { x: i64, y: i64 } impl Point { fn bad_x(self) -> &i64 { &self.x } }",
        ERR_DANGLING_REF,
    ),
    (
        "dangling_match_arm_local_ref",
        "fn bad(p: &i64, c: i64) -> &i64 { let x = 5; match c { 0 => p, _ => &x } }",
        ERR_DANGLING_REF,
    ),
    ("valid_match_arm_param_refs", "fn ok(p: &i64, q: &i64, c: i64) -> &i64 { match c { 0 => p, _ => q } }", ERR_NONE),
    (
        "uam_match_arm_move",
        "struct Point { x: i64, y: i64 } fn eat(p: Point) -> i64 { p.x } \
             fn bad(c: i64) -> i64 { let p = Point { x: 1, y: 2 }; match c { 0 => { eat(p); 1 }, _ => 2 }; p.x }",
        ERR_USE_AFTER_MOVE,
    ),
    (
        "valid_scalar_call_borrowing_does_not_escape",
        "fn sum(a: &i64) -> i64 { *a } fn ok() -> i64 { let mut x = 1; let n = sum(&x); x = 5; n + x }",
        ERR_NONE,
    ),
    (
        "conflict_ref_call_borrowing_propagates",
        "fn pick(a: &i64, b: &i64) -> &i64 { a } \
             fn bad() -> i64 { let mut x = 1; let y = 2; let r = pick(&x, &y); x = 5; *r }",
        ERR_BORROW_CONFLICT,
    ),
    (
        "valid_shadow_after_move",
        "struct Point { x: i64, y: i64 } fn eat(p: Point) -> i64 { p.x } \
             fn ok() -> i64 { let p = Point { x: 1, y: 2 }; eat(p); let p = 42; p + 1 }",
        ERR_NONE,
    ),
    (
        "conflict_array_return_type_fn",
        "fn bad_arr() -> [i64; 4] { let mut x = 1; let r = &x; x = 2; [*r, 0, 0, 0] }",
        ERR_BORROW_CONFLICT,
    ),
    (
        "conflict_chained_method_double_mut_arg",
        "struct A { b: B } struct B { v: i64 } impl B { fn take(&self, x: &mut i64, y: &mut i64) -> i64 { *x + *y } } \
             fn bad(a: A) -> i64 { let mut x = 1; a.b.take(&mut x, &mut x) }",
        ERR_BORROW_CONFLICT,
    ),
];

#[test]
fn test_fnv1a_hash_constants_match() {
    let pairs: &[(&[u8], u32)] = &[
        (b"Vec", BCK_HASH_VEC),
        (b"Box", BCK_HASH_BOX),
        (b"String", BCK_HASH_STRING),
        (b"Copy", BCK_HASH_COPY),
        (b"derive", BCK_HASH_DERIVE),
        (b"self", BCK_HASH_SELF),
        (b"Self", BCK_HASH_SELF_TY),
        (b"vec", BCK_HASH_VEC_MAC),
        (b"i64", BCK_HASH_I64),
        (b"u64", BCK_HASH_U64),
        (b"i32", BCK_HASH_I32),
        (b"u32", BCK_HASH_U32),
        (b"i16", BCK_HASH_I16),
        (b"u16", BCK_HASH_U16),
        (b"i8", BCK_HASH_I8),
        (b"u8", BCK_HASH_U8),
        (b"isize", BCK_HASH_ISIZE),
        (b"usize", BCK_HASH_USIZE),
        (b"f32", BCK_HASH_F32),
        (b"f64", BCK_HASH_F64),
        (b"bool", BCK_HASH_BOOL),
        (b"char", BCK_HASH_CHAR),
        (b"push", BCK_HASH_PUSH),
        (b"pop", BCK_HASH_POP),
        (b"clear", BCK_HASH_CLEAR),
        (b"insert", BCK_HASH_INSERT),
        (b"remove", BCK_HASH_REMOVE),
        (b"sort", BCK_HASH_SORT),
        (b"extend", BCK_HASH_EXTEND),
        (b"swap", BCK_HASH_SWAP),
        (b"reverse", BCK_HASH_REVERSE),
        (b"fill", BCK_HASH_FILL),
        (b"as_mut_slice", BCK_HASH_AS_MUT_SLICE),
        (b"split_at_mut", BCK_HASH_SPLIT_AT_MUT),
        (b"get_mut", BCK_HASH_GET_MUT),
        (b"extend_from_slice", BCK_HASH_EXTEND_FROM_SLICE),
        (b"chunks_mut", BCK_HASH_CHUNKS_MUT),
        (b"push_back", BCK_HASH_PUSH_BACK),
        (b"push_front", BCK_HASH_PUSH_FRONT),
        (b"pop_front", BCK_HASH_POP_FRONT),
        (b"pop_back", BCK_HASH_POP_BACK),
        (b"front_mut", BCK_HASH_FRONT_MUT),
        (b"back_mut", BCK_HASH_BACK_MUT),
        (b"iter", BCK_HASH_ITER),
        (b"iter_mut", BCK_HASH_ITER_MUT),
        (b"bytes", BCK_HASH_BYTES),
        (b"chars", BCK_HASH_CHARS),
        (b"lines", BCK_HASH_LINES),
        (b"split_whitespace", BCK_HASH_SPLIT_WHITESPACE),
        (b"split", BCK_HASH_SPLIT),
        (b"windows", BCK_HASH_WINDOWS),
        (b"chunks", BCK_HASH_CHUNKS),
        (b"chunks_exact", BCK_HASH_CHUNKS_EXACT),
        (b"chunks_exact_mut", BCK_HASH_CHUNKS_EXACT_MUT),
        (b"rotate_left", BCK_HASH_ROTATE_LEFT),
        (b"rotate_right", BCK_HASH_ROTATE_RIGHT),
        (b"swap_remove", BCK_HASH_SWAP_REMOVE),
        (b"dedup", BCK_HASH_DEDUP),
        (b"insert_str", BCK_HASH_INSERT_STR),
        (b"split_off", BCK_HASH_SPLIT_OFF),
        (b"append", BCK_HASH_APPEND),
        (b"push_str", BCK_HASH_PUSH_STR),
        (b"truncate", BCK_HASH_TRUNCATE),
        (b"reserve", BCK_HASH_RESERVE),
        (b"resize", BCK_HASH_RESIZE),
        (b"entry", BCK_HASH_ENTRY),
        (b"__eris_entry_get_mut", BCK_HASH_ENTRY_GET_MUT),
        (b"__eris_entry_insert_mut", BCK_HASH_ENTRY_INSERT_MUT),
        (b"__eris_fmt_push", BCK_HASH_ERIS_FMT_PUSH),
        (b"__eris_vec_stride", BCK_HASH_ERIS_VEC_STRIDE),
        (b"__eris_vec_load", BCK_HASH_ERIS_VEC_LOAD),
        (b"__eris_vec_store", BCK_HASH_ERIS_VEC_STORE),
        (b"HashMap", BCK_HASH_HASHMAP),
        (b"HashSet", BCK_HASH_HASHSET),
        (b"BTreeMap", BCK_HASH_BTREEMAP),
        (b"BTreeSet", BCK_HASH_BTREESET),
        (b"pop_first", BCK_HASH_POP_FIRST),
        (b"pop_last", BCK_HASH_POP_LAST),
        (b"retain", BCK_HASH_RETAIN),
        (b"println", BCK_HASH_PRINTLN),
        (b"eprintln", BCK_HASH_EPRINTLN),
        (b"print", BCK_HASH_PRINT),
        (b"eprint", BCK_HASH_EPRINT),
        (b"format", BCK_HASH_FORMAT),
        (b"assert", BCK_HASH_ASSERT),
        (b"assert_eq", BCK_HASH_ASSERT_EQ),
        (b"assert_ne", BCK_HASH_ASSERT_NE),
        (b"dbg", BCK_HASH_DBG),
        (b"__eris_write_i64", BCK_HASH_ERIS_WRITE_I64),
    ];
    for &(name, expected) in pairs {
        assert_eq!(fnv1a_32(name), expected, "FNV-1a mismatch for {:?}", std::str::from_utf8(name));
    }
}

#[test]
fn test_shader_kernel_exports_and_agx_safety() {
    let code_only: String =
        SHADER_BORROWCK.lines().map(|line| line.split("//").next().unwrap_or("")).collect::<Vec<_>>().join("\n");

    for &k in BORROWCK_KERNELS {
        let needle = format!("kernel void {}(", k);
        assert!(code_only.contains(&needle), "BORROWCK_KERNELS entry '{}' missing from borrowck.metal", k);
    }
    assert!(!code_only.contains("nullptr"), "AGX violation: nullptr found in borrowck.metal");
    assert!(!code_only.contains("switch"), "Avoid switch statements in borrowck.metal");
    assert!(!code_only.contains("uchar"), "No uchar allowed in borrowck.metal");
    assert!(!code_only.contains("for (int "), "All loops must be strictly forward uint loops");
    assert!(!code_only.contains("--"), "AGX violation: decrement operator found in borrowck.metal");
}

#[test]
fn test_cpu_reference_polonius_suite() {
    for &(name, src, expected_code) in POLONIUS_CASES {
        let errs = check_source_cpu_reference(src.as_bytes());
        if expected_code == ERR_NONE {
            assert!(errs.is_empty(), "[{}] expected 0 errors, got {:?}", name, errs);
        } else {
            assert!(
                errs.iter().any(|e| e.code == expected_code),
                "[{}] expected error code {}, got {:?}",
                name,
                expected_code,
                errs
            );
        }
    }
}

#[test]
fn test_multi_function_batch_cpu_reference() {
    let src = r#"
            struct Point { x: i64, y: i64 }
            fn consume(p: Point) -> i64 { p.x }
            fn ok_nll() -> i64 { let mut x = 1; let r = &x; let y = *r; x = 2; y + x }
            fn bad_uam() -> i64 { let p = Point { x: 1, y: 2 }; consume(p); p.x }
            fn bad_conflict() -> i64 { let mut x = 1; let r = &x; x = 2; *r }
            fn bad_dangling() -> &i64 { let x = 5; let r = &x; r }
            fn ok_param(x: &i64) -> &i64 { x }
        "#;
    let errs = check_source_cpu_reference(src.as_bytes());
    assert_eq!(errs.len(), 3, "expected exactly 3 errors across 6 functions, got {:?}", errs);
    assert_eq!(errs[0].fn_name, "bad_uam");
    assert_eq!(errs[0].code, ERR_USE_AFTER_MOVE);
    assert_eq!(errs[1].fn_name, "bad_conflict");
    assert_eq!(errs[1].code, ERR_BORROW_CONFLICT);
    assert_eq!(errs[2].fn_name, "bad_dangling");
    assert_eq!(errs[2].code, ERR_DANGLING_REF);
}

#[test]
fn test_gpu_metal_borrowck_parity_and_parallel_scale() {
    let checker = match GpuBorrowChecker::new() {
        Ok(c) => c,
        Err(e) if e.contains("No Apple Metal GPU device available") => {
            // Skip cleanly only when running inside a sandbox/headless environment without a Metal device.
            return;
        }
        Err(e) => panic!("GpuBorrowChecker Metal initialization/shader compilation failed: {}", e),
    };

    // 1. Verify bit-for-bit parity between Metal GPU and CPU reference across all 52 Polonius cases
    for &(name, src, expected_code) in POLONIUS_CASES {
        let cpu_errs = check_source_cpu_reference(src.as_bytes());
        let gpu_res =
            checker.check_source(src.as_bytes()).unwrap_or_else(|e| panic!("[{}] GPU borrowck failed: {}", name, e));

        let cpu_codes: Vec<u32> = cpu_errs.iter().map(|e| e.code).collect();
        let gpu_codes: Vec<u32> = gpu_res.errors.iter().map(|e| e.code).collect();
        assert_eq!(gpu_codes, cpu_codes, "[{}] GPU vs CPU error code mismatch", name);

        if expected_code == ERR_NONE {
            assert!(gpu_res.errors.is_empty(), "[{}] GPU expected 0 errors, got {:?}", name, gpu_res.errors);
        } else {
            assert!(
                gpu_res.errors.iter().any(|e| e.code == expected_code),
                "[{}] GPU expected error {}, got {:?}",
                name,
                expected_code,
                gpu_res.errors
            );
        }
    }

    // 2. Parallel multi-function stress test (200 functions checked simultaneously on Metal GPU)
    let mut big = String::from("struct Point { x: i64, y: i64 }\nfn consume(p: Point) -> i64 { p.x }\n");
    for i in 0..100 {
        big.push_str(&format!(
            "fn ok_fn_{i}() -> i64 {{ let mut x = {i}; let r = &x; let y = *r; x = {i} + 1; y + x }}\n"
        ));
        big.push_str(&format!("fn bad_fn_{i}() -> i64 {{ let p = Point {{ x: {i}, y: 2 }}; consume(p); p.x }}\n"));
    }
    let res = checker.check_source(big.as_bytes()).expect("GPU 201-fn batch check failed");
    assert_eq!(res.functions_checked, 201);
    assert_eq!(res.errors.len(), 100);
    for (i, err) in res.errors.iter().enumerate() {
        assert_eq!(err.fn_name, format!("bad_fn_{}", i));
        assert_eq!(err.code, ERR_USE_AFTER_MOVE);
    }
}

#[test]
fn test_m9_borrowck_copy_meta_write_borrow_and_labeled_destructure() {
    // 1. Extra Copy type hashes allow reusing stripped-attribute Copy structs after destructure/call
    let src_copy = r#"
            struct Pt { x: i64, y: i64 }
            fn take_pt(p: Pt) -> i64 { p.x + p.y }
            fn main() -> i64 {
                let p = Pt { x: 3, y: 4 };
                let Pt { x, y: mut py } = p;
                py += x;
                let a = take_pt(p);
                a + py + p.x
            }
        "#;
    let raw = lexer_fast::cpu_reference_lex(src_copy.as_bytes());
    let toks: Vec<Token> =
        raw.into_iter().map(|(kind, offset, len, data, _)| Token { kind, offset, len, data }).collect();
    let bd = cpu_compute_brace_depth(&toks);
    // Without extra Copy hash, Pt is non-Copy -> use after move
    let errs_nc = check_tokens_with_copy_types_cpu_reference(src_copy.as_bytes(), &toks, &bd, &[]);
    assert!(errs_nc.iter().any(|e| e.code == ERR_USE_AFTER_MOVE));
    // With extra Copy hash, Pt is Copy -> zero errors!
    let errs_cp = check_tokens_with_copy_types_cpu_reference(src_copy.as_bytes(), &toks, &bd, &[fnv1a_32(b"Pt")]);
    assert!(errs_cp.is_empty(), "expected 0 errors for Copy struct, got {:?}", errs_cp);

    // 2. `__eris_write_i64` (println! expansion) borrows non-Copy String rather than moving it,
    //    while real by-value call still moves and triggers ERR_USE_AFTER_MOVE!
    let src_ok = r#"
            struct String { ptr: i64, len: i64, cap: i64 }
            fn main() -> i64 {
                let s = String { ptr: 0, len: 0, cap: 0 };
                __eris_write_i64(s);
                let mut total = s.len;
                let found = 'outer: loop {
                    for &x in &[1, 2, 3] {
                        total += x;
                        if total > 2 { break 'outer total; }
                    }
                };
                found
            }
        "#;
    let errs_ok = check_source_cpu_reference(src_ok.as_bytes());
    assert!(errs_ok.is_empty(), "expected 0 errors, got {:?}", errs_ok);

    let src_bad = r#"
            struct String { ptr: i64, len: i64, cap: i64 }
            fn consume(s: String) -> i64 { s.len }
            fn main() -> i64 {
                let s = String { ptr: 0, len: 0, cap: 0 };
                let a = consume(s);
                a + s.len
            }
        "#;
    let errs_bad = check_source_cpu_reference(src_bad.as_bytes());
    assert!(errs_bad.iter().any(|e| e.code == ERR_USE_AFTER_MOVE));
}
