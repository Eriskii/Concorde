//! Live Metal GPU frontend verification suites (M2 + Track 3B).

use super::GpuFrontend;
use crate::bytecode::{
    ERR_IMMUTABLE_ASSIGN, ERR_NON_EXHAUSTIVE, ERR_TYPE_MISMATCH, ERR_UNKNOWN_FIELD, ERR_UNKNOWN_TRAIT,
    ERR_UNKNOWN_TYPE, ERR_UNKNOWN_VARIANT,
};
use crate::compiler::CompiledProgram;
use crate::vm;

fn assert_eq_vm(prog: &CompiledProgram, fn_name: &str, args: &[i64], expected: i64) -> Result<(), String> {
    let got = vm::execute(prog, fn_name, args)?;
    if got != expected {
        return Err(format!(
            "VM mismatch for `{}`({:?}): expected {}, got {}\nDisassembly:\n{}",
            fn_name,
            args,
            expected,
            got,
            vm::disassemble(prog)
        ));
    }
    Ok(())
}

/// Comprehensive Track 1 GPU frontend test suite covering structs, nested field access,
/// `&`/`&mut` references & deref, `impl` methods + `Self::new`, enums with payloads, `match`
/// (enum destructuring + integer + const + wildcard + `let x = match` + `return match`),
/// arrays (`[a,b,c]`, `[0; N]`, indexing, mutation, bounds-check traps), `for i in 0..10` and `0..=10`,
/// `const`, bitwise vs logical NOT, `as` casts, Union-Find type inference, and semantic diagnostics.
pub fn run_frontend_tests(fe: &GpuFrontend) -> Result<(), String> {
    println!("Running Track 1 GpuFrontend test suite on {}...", fe.device_name());

    let src = r#"
        const SCALE: i64 = 10;
        const ARR_LEN: i64 = 4 + 2;
        const NEG_BIAS: i64 = -5;

        pub struct Rect {
            pub tl: Point,
            pub br: Point,
        }

        pub struct Point {
            pub x: i64,
            pub y: i64,
        }

        impl Point {
            pub fn origin() -> Self {
                Self { x: 0, y: 0 }
            }
            pub fn new(x: i64, y: i64) -> Self {
                Self { x, y }
            }
            pub fn dist2(&self) -> i64 {
                self.x * self.x + self.y * self.y
            }
            pub fn scale(&mut self, k: i64) {
                self.x *= k;
                self.y *= k;
            }
            pub fn add(&self, other: &Self) -> Self {
                Self::new(self.x + other.x, self.y + other.y)
            }
        }

        impl Rect {
            pub fn area(&self) -> i64 {
                (self.br.x - self.tl.x) * (self.br.y - self.tl.y)
            }
        }

        pub enum Shape {
            Empty,
            Circle(i64),
            Box(i64, i64),
            At(Point, i64),
        }

        impl Shape {
            pub fn score(&self) -> i64 {
                match self {
                    Shape::Empty => 0,
                    Shape::Circle(r) => r * r * 3,
                    Shape::Box(w, h) => {
                        let a = w * h;
                        a * 2
                    }
                    Shape::At(p, bonus) => p.dist2() + bonus,
                }
            }
        }

        fn test_structs_and_methods() -> i64 {
            let mut p1 = Point::new(3, 4);
            let p2 = Point::new(1, 2);
            let p3 = p1.add(&p2); // (4, 6) -> dist2 = 52
            p1.scale(2);          // (6, 8) -> dist2 = 100
            let mut r = Rect { tl: Point::new(1, 1), br: Point::new(5, 6) };
            r.br.x += 2;          // br = (7, 6) -> area = 30
            let chained = Point::origin().add(&p2).add(&p3).dist2(); // (5, 8) -> 89
            p1.dist2() + p3.dist2() + r.area() + chained // 100 + 52 + 30 + 89 = 271
        }

        fn mutate_by_val(mut p: Point) -> i64 {
            p.x = 999;
            p.x
        }

        fn test_value_copy_isolation() -> i64 {
            let mut a = Point { x: 10, y: 20 };
            let b = a;
            a.x = 777;
            let mv = mutate_by_val(b);
            b.x + a.y + mv // 10 + 20 + 999 = 1029
        }

        fn test_enums_and_match(k: i64) -> i64 {
            let s1 = Shape::Circle(5);                // 75
            let s2 = Shape::Box(4, 7);                // 56
            let s3 = Shape::Empty;                    // 0
            let s4 = Shape::At(Point::new(2, 3), 10); // 23
            let bonus = match k {
                0 => 100,
                1 => 200,
                SCALE => 1000,
                -1 => -50,
                _ => k * 3,
            };
            s1.score() + s2.score() + s3.score() + s4.score() + bonus
        }

        fn test_return_match(x: i64) -> i64 {
            return match x {
                10 => 777,
                other => other + 1,
            };
        }

        fn bump(x: &mut i64, delta: i64) {
            *x += delta;
        }

        fn test_refs_and_deref() -> i64 {
            let mut x: i64 = 10;
            bump(&mut x, 7);       // 17
            let r = &mut x;
            *r = *r * 2;           // 34
            let mut p = Point::new(5, 8);
            bump(&mut p.x, 10);    // 15
            let mut arr = [1, 2, 3];
            bump(&mut arr[1], 40); // 42
            let mut y = if x > 0 { 5 } else { 9 };
            bump(&mut y, 3);       // 8
            x + p.x + arr[1] + y   // 34 + 15 + 42 + 8 = 99
        }

        fn sum_arr(a: &[i64; ARR_LEN]) -> i64 {
            let mut s = 0;
            for i in 0..a.len() {
                s += a[i];
            }
            s
        }

        fn test_arrays_and_for() -> i64 {
            let mut a: [i64; ARR_LEN] = [1; ARR_LEN];
            for i in 0..ARR_LEN {
                a[i] += i * 2;
            }
            // [1, 3, 5, 7, 9, 11] -> sum = 36
            let mut pts = [Point::new(1, 2), Point::new(3, 4)];
            pts[1].y += 6; // (3, 10) -> dist2 = 109
            let mut incl_sum = 0;
            for i in 1..=10 {
                if i == 5 { continue; }
                if i == 9 { break; }
                incl_sum += i;
            }
            // 1+2+3+4+6+7+8 = 31
            let big = [3; 20];
            let mut big_sum = 0;
            for i in 0..20 { big_sum += big[i]; } // 60
            sum_arr(&a) + incl_sum + big_sum + pts[1].dist2() + NEG_BIAS // 36 + 31 + 60 + 109 - 5 = 231
        }

        fn take_i32(v: i32) -> i32 {
            v + 1
        }

        fn test_not_casts_and_uf(x: i64) -> i64 {
            let b: bool = (x == 0);
            let lb: i64 = (!b) as i64;
            let bn: i64 = !0; // -1
            let tn: i64 = ~5; // -6
            let masked: u32 = (0x1_0000_002A as u32); // 42
            let inferred = 41; // Union-Find infers i32 from take_i32(inferred)
            let inc: i32 = take_i32(inferred);
            lb + bn + tn + (masked as i64) + (inc as i64) // lb - 1 - 6 + 42 + 42 = lb + 77
        }

        fn test_oob(i: i64) -> i64 {
            let arr = [10, 20, 30];
            arr[i]
        }

        fn fib(n: i64) -> i64 {
            if n <= 1 { n } else { fib(n - 1) + fib(n - 2) }
        }
    "#;

    let prog =
        fe.compile(src.as_bytes()).map_err(|errs| errs.iter().map(|e| e.to_string()).collect::<Vec<_>>().join("\n"))?;

    assert_eq_vm(&prog, "test_structs_and_methods", &[], 271)?;
    assert_eq_vm(&prog, "test_value_copy_isolation", &[], 1029)?;
    println!("  [PASS] Structs (incl. forward-declared nested), impl methods, Self::new, value-copy isolation");

    assert_eq_vm(&prog, "test_enums_and_match", &[0], 75 + 56 + 23 + 100)?;
    assert_eq_vm(&prog, "test_enums_and_match", &[10], 75 + 56 + 23 + 1000)?;
    assert_eq_vm(&prog, "test_enums_and_match", &[-1], 75 + 56 + 23 - 50)?;
    assert_eq_vm(&prog, "test_enums_and_match", &[7], 75 + 56 + 23 + 21)?;
    assert_eq_vm(&prog, "test_return_match", &[10], 777)?;
    assert_eq_vm(&prog, "test_return_match", &[41], 42)?;
    println!(
        "  [PASS] Enums with payloads, impl on enum, match destructuring / const / wildcard / let-match / return-match"
    );

    assert_eq_vm(&prog, "test_refs_and_deref", &[], 99)?;
    println!("  [PASS] References (&mut scalar, &mut struct field, &mut array elem) and deref mutation");

    assert_eq_vm(&prog, "test_arrays_and_for", &[], 231)?;
    assert_eq_vm(&prog, "test_oob", &[2], 30)?;
    match vm::execute(&prog, "test_oob", &[3]) {
        Err(msg) if msg.contains("index out of bounds") => {}
        other => return Err(format!("Expected bounds-check trap for arr[3], got {:?}", other)),
    }
    match vm::execute(&prog, "test_oob", &[-1]) {
        Err(msg) if msg.contains("index out of bounds") => {}
        other => return Err(format!("Expected bounds-check trap for arr[-1], got {:?}", other)),
    }
    println!("  [PASS] Arrays ([a,b,c], [val; N], [Point; 2], .len(), bounds-check traps) and for a..b / a..=b");

    assert_eq_vm(&prog, "test_not_casts_and_uf", &[0], 77)?;
    assert_eq_vm(&prog, "test_not_casts_and_uf", &[9], 78)?;
    assert_eq_vm(&prog, "fib", &[10], 55)?;
    println!("  [PASS] Bitwise vs logical NOT, `as` casts, Union-Find inference, and Milestone 1 recursion");

    // Semantic & type diagnostic checks
    let diag_cases: &[(&str, u32, &str)] = &[
        ("struct P { x: i64 } fn f() -> i64 { let p = P { x: 1 }; p.nope }", ERR_UNKNOWN_FIELD, "unknown field"),
        (
            "struct P { x: i64 } fn f() -> i64 { let x: i64 = P { x: 1 }; x }",
            ERR_TYPE_MISMATCH,
            "struct-to-i64 mismatch",
        ),
        (
            "struct P { x: i64 } fn f(c: i64) -> i64 { let v = if c > 0 { P { x: 1 } } else { 42 }; 0 }",
            ERR_TYPE_MISMATCH,
            "if/else branch type mismatch",
        ),
        ("fn f(a: i64, b: i32) -> i64 { a + b }", ERR_TYPE_MISMATCH, "i64 + i32 mismatch"),
        (
            "struct P { x: i64 } fn f() -> i64 { let p = P { x: 1 }; p.x = 2; p.x }",
            ERR_IMMUTABLE_ASSIGN,
            "immutable field assign",
        ),
        ("fn f() -> i64 { let x = 5; let r = &mut x; *r }", ERR_IMMUTABLE_ASSIGN, "&mut on immutable local"),
        (
            "struct P { x: i64 } impl P { fn bump(&mut self) { self.x += 1; } } fn f() -> i64 { let p = P { x: 1 }; p.bump(); p.x }",
            ERR_IMMUTABLE_ASSIGN,
            "&mut self on immutable struct",
        ),
        (
            "enum E { A, B } fn f(e: E) -> i64 { match e { E::A => 1 } }",
            ERR_NON_EXHAUSTIVE,
            "non-exhaustive enum match",
        ),
        ("enum E { A(i64), B } fn f() -> i64 { let e = E::Nope; 0 }", ERR_UNKNOWN_VARIANT, "unknown enum variant"),
        ("fn f(x: NoSuchType) -> i64 { 0 }", ERR_UNKNOWN_TYPE, "unknown parameter type"),
    ];

    for &(case_src, expected_code, label) in diag_cases {
        match fe.compile(case_src.as_bytes()) {
            Err(errs) if errs.iter().any(|e| e.code == expected_code) => {}
            other => {
                return Err(format!(
                    "Diagnostic test '{}' failed: expected error code {}, got {:?}",
                    label,
                    expected_code,
                    other.err()
                ));
            }
        }
    }
    println!("  [PASS] All {} GPU semantic & type-checker diagnostics verified", diag_cases.len());

    run_track3b_tests(fe)?;

    println!("\nAll GpuFrontend tests (Track 1 + Track 3B) PASSED!");
    Ok(())
}

fn assert_eq_vm_io(
    prog: &CompiledProgram,
    fn_name: &str,
    args: &[i64],
    expected_val: i64,
    expected_stdout: &str,
) -> Result<(), String> {
    let (got_val, got_stdout) = vm::execute_with_io(prog, fn_name, args)?;
    if got_val != expected_val || got_stdout != expected_stdout {
        return Err(format!(
            "VM IO mismatch for `{}`({:?}): expected ({}, {:?}), got ({}, {:?})\nDisassembly:\n{}",
            fn_name,
            args,
            expected_val,
            expected_stdout,
            got_val,
            got_stdout,
            vm::disassemble(prog)
        ));
    }
    Ok(())
}

/// Comprehensive Track 3B GPU frontend test suite covering:
/// - String literals + `.rodata` + `&str` fat pointers + `TOK_CHAR`
/// - All 13 runtime builtin intrinsics (`__eris_print_i64`, `__eris_write_str`, `__eris_alloc`, etc.)
/// - Traits (`trait` decls, `impl Trait for Type`, default trait method bodies, `ERR_UNKNOWN_TRAIT`)
/// - Tuples `(A, B, ...)` (up to 4 elems, `.0..3`, destructuring `let (x, y) = ...`, `sret`)
/// - Slices (`&[T]` / `&mut [T]`, `&arr` coercion, `&arr[a..b]` sub-slicing, bounds & mutability checks)
/// - `if let` / `while let` & `?` try operator on `Option` / `Result`
/// - Closures (expression & block bodies, capturing outer locals, mutable captures, nested calls)
pub fn run_track3b_tests(fe: &GpuFrontend) -> Result<(), String> {
    println!("Running Track 3B GpuFrontend test suite on {}...", fe.device_name());

    let src = r#"
        // --- 1. Strings, &str, rodata, char literals, and Runtime Builtin Intrinsics ---
        fn greet_str() -> &str {
            "Hello,\tEris!\n"
        }

        fn str_byte_sum(s: &str) -> i64 {
            let mut sum: i64 = 0;
            let bytes = s.as_bytes();
            for i in 0..bytes.len() {
                sum += bytes[i] as i64;
            }
            sum
        }

        fn test_strings_and_io() -> i64 {
            let s: &str = greet_str();
            let sub: &str = &s[0..5];
            __eris_write_str(sub.as_ptr(), sub.len());
            __eris_write_nl();
            __eris_write_i64(s.len());
            __eris_write_nl();
            __eris_print_i64(str_byte_sum("ABC"));
            let ch_a: i64 = 'A';
            let ch_nl: i64 = '\n';
            let b0: i64 = s[0] as i64;
            let empty = "";
            let emp_flag: i64 = if empty.is_empty() { 1 } else { 0 };
            let esc = "a\"b\\c\0";
            // 'A'=65, '\n'=10, 'H'=72, emp_flag=1, esc.len()=6, sub.len()=5 -> 159
            ch_a + ch_nl + b0 + emp_flag + esc.len() + sub.len()
        }

        fn test_str_oob(i: i64) -> i64 {
            let s = "abc";
            s[i] as i64
        }

        fn test_heap_intrinsics() -> i64 {
            let p = __eris_alloc(32);
            __eris_store64(p, 0, 111);
            __eris_store64(p, 8, 222);
            __eris_store8(p, 16, 77);
            let p2 = __eris_realloc(p, 32, 64);
            __eris_store64(p2, 24, 333);
            let sum = __eris_load64(p2, 0)
                    + __eris_load64(p2, 8)
                    + (__eris_load8(p2, 16) as i64)
                    + __eris_load64(p2, 24);
            __eris_dealloc(p2);
            sum // 111 + 222 + 77 + 333 = 743
        }

        fn test_builtin_trap() -> i64 {
            __eris_trap(42);
            0
        }

        fn test_builtin_exit(c: i64) -> i64 {
            __eris_write_i64(99);
            __eris_exit(c);
            999
        }

        // --- 2. Traits (declarations, impl Trait for Type, default method bodies) ---
        trait Measurable {
            fn weight(&self) -> i64;
            fn doubled(&self) -> i64 {
                self.weight() * 2
            }
            fn label_bonus(&self, extra: i64) -> i64 {
                self.weight() + extra
            }
        }

        struct BoxItem {
            w: i64,
            h: i64,
        }

        struct Coin {
            val: i64,
        }

        impl Measurable for BoxItem {
            fn weight(&self) -> i64 {
                self.w * self.h
            }
            // Inherits default `doubled(&self)` and `label_bonus(&self, extra)`!
        }

        impl Measurable for Coin {
            fn weight(&self) -> i64 {
                self.val
            }
            // Overrides default `doubled(&self)`!
            fn doubled(&self) -> i64 {
                self.val * 3
            }
        }

        impl Measurable for i64 {
            fn weight(&self) -> i64 {
                *self + 1
            }
        }

        fn test_traits() -> i64 {
            let b = BoxItem { w: 4, h: 5 };
            let c = Coin { val: 10 };
            let n: i64 = 7;
            // b.weight()=20, b.doubled()=40, b.label_bonus(3)=23, BoxItem::weight(&b)=20
            // c.weight()=10, c.doubled()=30 (overridden), c.label_bonus(5)=15
            // n.weight()=8, n.doubled()=16
            b.weight() + b.doubled() + b.label_bonus(3) + BoxItem::weight(&b)
                + c.weight() + c.doubled() + c.label_bonus(5)
                + n.weight() + n.doubled() // 20+40+23+20+10+30+15+8+16 = 182
        }

        // --- 3. Tuples (up to 4 elements, .0..3, destructuring, params, sret return) ---
        fn swap_pair(p: (i64, i64)) -> (i64, i64) {
            (p.1, p.0)
        }

        fn make_quad(a: i64, b: i64) -> (i64, i64, i64, i64) {
            (a, b, a + b, a * b)
        }

        fn test_tuples() -> i64 {
            let mut t = (10, 20);
            t.0 += 5; // (15, 20)
            let sw = swap_pair(t); // (20, 15)
            let (mut x, y) = sw;
            x += 100; // x=120, y=15
            let q = make_quad(3, 4); // (3, 4, 7, 12)
            let (q0, _, q2, q3) = q;
            let mixed = (BoxItem { w: 2, h: 3 }, "hi");
            let b_part = mixed.0;
            let s_part = mixed.1;
            // 120 + 15 + 3 + 7 + 12 + 6 + 2 = 165
            x + y + q0 + q2 + q3 + b_part.weight() + s_part.len()
        }

        // --- 4. Slices (&[T], &mut [T], &arr coercion, &arr[a..b] sub-slicing) ---
        fn sum_slice(s: &[i64]) -> i64 {
            let mut total = 0;
            for i in 0..s.len() {
                total += s[i];
            }
            total
        }

        fn bump_slice(s: &mut [i64], delta: i64) {
            for i in 0..s.len() {
                s[i] += delta;
            }
        }

        fn test_slices_ordered() -> i64 {
            let mut arr = [10, 20, 30, 40, 50];
            let s0 = sum_slice(&arr);         // 150
            let mid = &arr[1..4];             // [20, 30, 40]
            let smid = sum_slice(mid);        // 90
            let shead = sum_slice(&arr[..2]); // 30
            let stail = sum_slice(&arr[3..]); // 90
            let sincl = sum_slice(&arr[1..=2]); // 50
            let ssub = sum_slice(&mid[1..3]); // 70
            bump_slice(&mut arr[1..4], 5);    // [10, 25, 35, 45, 50]
            let ms: &mut [i64] = &mut arr;
            ms[0] = 100;                      // [100, 25, 35, 45, 50] -> 255
            s0 + smid + shead + stail + sincl + ssub + sum_slice(&arr)
            // 150 + 90 + 30 + 90 + 50 + 70 + 255 = 735
        }

        fn test_slice_oob(i: i64) -> i64 {
            let arr = [1, 2, 3, 4];
            let s = &arr[1..3];
            s[i]
        }

        fn test_subslice_oob(lo: i64, hi: i64) -> i64 {
            let arr = [1, 2, 3];
            let s = &arr[lo..hi];
            s.len()
        }

        // --- 5. if let, while let, and ? Try Operator ---
        enum Opt {
            None,
            Some(i64),
        }

        enum Res {
            Ok(i64),
            Err(i64),
        }

        struct Counter {
            cur: i64,
            limit: i64,
        }

        impl Counter {
            fn next(&mut self) -> Opt {
                if self.cur < self.limit {
                    let v = self.cur;
                    self.cur += 1;
                    Opt::Some(v)
                } else {
                    Opt::None
                }
            }
        }

        fn test_if_let_while_let() -> i64 {
            let a = Opt::Some(42);
            let b = Opt::None;
            let mut acc = 0;
            if let Opt::Some(v) = a {
                acc += v; // +42
            } else {
                acc += 1000;
            }
            let r = if let Opt::Some(v) = b {
                v
            } else if let Opt::Some(v) = a {
                v + 8 // 50
            } else {
                0
            };
            acc += r; // 92

            let mut c = Counter { cur: 1, limit: 6 };
            while let Opt::Some(x) = c.next() {
                acc += x; // +1+2+3+4+5 = +15
            }
            acc // 107
        }

        fn checked_div_res(a: i64, b: i64) -> Res {
            if b == 0 { Res::Err(-100) } else { Res::Ok(a / b) }
        }

        fn compute_res(a: i64, b: i64, c: i64) -> Res {
            let x = checked_div_res(a, b)?;
            let y = checked_div_res(x + 10, c)?;
            Res::Ok(y * 2)
        }

        fn checked_half_opt(a: i64) -> Opt {
            if a % 2 == 0 { Opt::Some(a / 2) } else { Opt::None }
        }

        fn compute_opt(a: i64) -> Opt {
            let h1 = checked_half_opt(a)?;
            let h2 = checked_half_opt(h1)?;
            Opt::Some(h2 + 1)
        }

        fn test_try_operator(mode: i64) -> i64 {
            if mode == 0 {
                match compute_res(20, 2, 5) { // 20/2=10, (10+10)/5=4, 4*2=8
                    Res::Ok(v) => v,
                    Res::Err(e) => e,
                }
            } else if mode == 1 {
                match compute_res(20, 0, 5) { // early Err(-100)
                    Res::Ok(v) => v,
                    Res::Err(e) => e,
                }
            } else if mode == 2 {
                match compute_opt(20) { // 20->10->5->6
                    Opt::Some(v) => v,
                    Opt::None => -1,
                }
            } else {
                match compute_opt(14) { // 14->7->None
                    Opt::Some(v) => v,
                    Opt::None => -1,
                }
            }
        }

        // --- 6. Closures (inline expr & block bodies, captures, mutable captures, nested calls) ---
        fn test_closures() -> i64 {
            let double = |x: i64| x * 2;
            let k = 10;
            let add_k = |x: i64| x + k;
            let zero_arg = || k * 3;
            let untyped = |a, b| a * 10 + b;
            let blk = |a: i64, b: i64| {
                let t = a + b;
                if t > 5 {
                    return t * k;
                }
                t + 1
            };
            let mut sum = 0;
            let accum = |v: i64| {
                sum += v;
                sum
            };
            let r1 = double(21);        // 42
            let r2 = add_k(double(5));  // 20 (nested closure call!)
            let r3 = zero_arg();        // 30
            let r4 = untyped(3, 4);     // 34
            let r5 = blk(4, 3);         // 70 (early return inside block closure)
            let r6 = blk(1, 2);         // 4
            accum(11);
            let r7 = accum(22);         // 33 (mutable capture!)
            // 42 + 20 + 30 + 34 + 70 + 4 + 33 + 33 = 266
            r1 + r2 + r3 + r4 + r5 + r6 + r7 + sum
        }
    "#;

    let prog =
        fe.compile(src.as_bytes()).map_err(|errs| errs.iter().map(|e| e.to_string()).collect::<Vec<_>>().join("\n"))?;

    // 1. Strings, &str, rodata, char literals, IO builtins
    assert_eq_vm_io(&prog, "test_strings_and_io", &[], 159, "Hello\n13\n198\n")?;
    assert_eq_vm(&prog, "test_str_oob", &[1], b'b' as i64)?;
    match vm::execute(&prog, "test_str_oob", &[3]) {
        Err(msg) if msg.contains("index out of bounds") => {}
        other => return Err(format!("Expected bounds trap for s[3], got {:?}", other)),
    }
    assert_eq_vm(&prog, "test_heap_intrinsics", &[], 743)?;
    match vm::execute(&prog, "test_builtin_trap", &[]) {
        Err(msg) if msg.contains("code 42") => {}
        other => return Err(format!("Expected trap code 42, got {:?}", other)),
    }
    assert_eq_vm_io(&prog, "test_builtin_exit", &[7], 7, "99")?;
    println!("  [PASS] Strings, &str, .rodata escapes, char literals, and all 13 builtin intrinsics");

    // 2. Traits
    assert_eq_vm(&prog, "test_traits", &[], 182)?;
    println!("  [PASS] Traits (declarations, impl Trait for Struct/i64, default & overridden methods)");

    // 3. Tuples
    assert_eq_vm(&prog, "test_tuples", &[], 165)?;
    println!("  [PASS] Tuples ((A,B), 4-tuples, .0..3, destructuring, params, sret return)");

    // 4. Slices
    assert_eq_vm(&prog, "test_slices_ordered", &[], 735)?;
    assert_eq_vm(&prog, "test_slice_oob", &[1], 3)?;
    match vm::execute(&prog, "test_slice_oob", &[2]) {
        Err(msg) if msg.contains("index out of bounds") => {}
        other => return Err(format!("Expected slice bounds trap for s[2], got {:?}", other)),
    }
    match vm::execute(&prog, "test_subslice_oob", &[2, 1]) {
        Err(msg) if msg.contains("index out of bounds") => {}
        other => return Err(format!("Expected subslice range trap for [2..1], got {:?}", other)),
    }
    match vm::execute(&prog, "test_subslice_oob", &[0, 5]) {
        Err(msg) if msg.contains("index out of bounds") => {}
        other => return Err(format!("Expected subslice range trap for [0..5], got {:?}", other)),
    }
    println!("  [PASS] Slices (&[T], &mut [T], &arr coercion, &arr[a..b] sub-slicing, bounds traps)");

    // 5. if let, while let, ? try operator
    assert_eq_vm(&prog, "test_if_let_while_let", &[], 107)?;
    assert_eq_vm(&prog, "test_try_operator", &[0], 8)?;
    assert_eq_vm(&prog, "test_try_operator", &[1], -100)?;
    assert_eq_vm(&prog, "test_try_operator", &[2], 6)?;
    assert_eq_vm(&prog, "test_try_operator", &[3], -1)?;
    println!("  [PASS] if let, else if let, while let, and ? try operator on Option & Result");

    // 6. Closures
    assert_eq_vm(&prog, "test_closures", &[], 266)?;
    println!("  [PASS] Closures (expr & block bodies, captures, mutable captures, early return, nested calls)");

    // 7. Track 3B semantic diagnostics
    let diag_cases: &[(&str, u32, &str)] = &[
        ("struct P { x: i64 } impl NoSuchTrait for P { fn f(&self) -> i64 { 0 } }", ERR_UNKNOWN_TRAIT, "unknown trait"),
        ("fn f(s: &[i64]) { s[0] = 5; }", ERR_IMMUTABLE_ASSIGN, "assign through immutable slice"),
        ("fn g(s: &mut [i64]) {} fn f() { let a = [1, 2]; g(&a); }", ERR_IMMUTABLE_ASSIGN, "&arr to &mut [i64]"),
    ];
    for &(case_src, expected_code, label) in diag_cases {
        match fe.compile(case_src.as_bytes()) {
            Err(errs) if errs.iter().any(|e| e.code == expected_code) => {}
            other => {
                return Err(format!(
                    "Track 3B diagnostic '{}' failed: expected error code {}, got {:?}",
                    label,
                    expected_code,
                    other.err()
                ));
            }
        }
    }
    println!("  [PASS] Track 3B semantic diagnostics (ERR_UNKNOWN_TRAIT, slice mutability)");

    Ok(())
}
