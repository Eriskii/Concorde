//! End-to-end Apple Metal GPU monomorphizer verification suite.

use std::collections::HashMap;

use super::{GpuMonomorphizer, cpu_reference_monomorphize, lex_rust_reference};
use crate::bytecode::{TOK_COLON_COLON, TOK_LBRACE, TOK_LT, TOK_RBRACE};

// --- End-to-End GPU Monomorphizer Test Suite ---

fn verify_gpu_case(
    mono: &GpuMonomorphizer,
    label: &str,
    src_str: &str,
    expected_defs: usize,
    expected_insts: usize,
    expected_names: &[&str],
) -> Result<(), String> {
    let src = src_str.as_bytes();
    let (toks, hi32, _cpu_depth) = lex_rust_reference(src);
    let tokens_buf = mono.ctx().upload_slice(&toks)?;
    let hi32_buf = mono.ctx().upload_slice(&hi32)?;
    let (depth_buf, _depth_ms) = GpuMonomorphizer::compute_brace_depth(mono.ctx(), &tokens_buf)?;

    let gpu_out = mono.monomorphize(src, &tokens_buf, &hi32_buf, &depth_buf)?;
    let cpu_out = cpu_reference_monomorphize(src, &toks, &hi32, depth_buf.as_slice())?;

    if gpu_out.num_generic_defs != expected_defs {
        return Err(format!("[{}] expected {} generic defs, got {}", label, expected_defs, gpu_out.num_generic_defs));
    }
    if gpu_out.num_instantiations != expected_insts {
        return Err(format!(
            "[{}] expected {} instantiations, got {}",
            label, expected_insts, gpu_out.num_instantiations
        ));
    }
    if gpu_out.num_tokens != cpu_out.tokens.len() {
        return Err(format!(
            "[{}] GPU token count ({}) != CPU reference ({})",
            label,
            gpu_out.num_tokens,
            cpu_out.tokens.len()
        ));
    }
    if gpu_out.iterations != cpu_out.iterations {
        return Err(format!(
            "[{}] GPU iterations ({}) != CPU reference ({})",
            label, gpu_out.iterations, cpu_out.iterations
        ));
    }

    // Verify all expected human-readable mangled names exist in `gpu_out.mangled_names`.
    for &exp_name in expected_names {
        if !gpu_out.mangled_names.values().any(|v| v == exp_name) {
            return Err(format!("[{}] missing mangled name '{}' in {:?}", label, exp_name, gpu_out.mangled_names));
        }
    }

    // Verify balanced braces and zero remaining turbofish `::<` in monomorphized output.
    let gpu_toks = gpu_out.tokens.as_slice();
    let mut depth = 0i32;
    for i in 0..gpu_toks.len() {
        if gpu_toks[i].kind == TOK_LBRACE {
            depth += 1;
        } else if gpu_toks[i].kind == TOK_RBRACE {
            depth -= 1;
        }
        if depth < 0 {
            return Err(format!("[{}] negative brace depth at token {}", label, i));
        }
        if i + 1 < gpu_toks.len() && gpu_toks[i].kind == TOK_COLON_COLON && gpu_toks[i + 1].kind == TOK_LT {
            return Err(format!("[{}] leftover turbofish `::<` at token {}", label, i));
        }
    }
    if depth != 0 {
        return Err(format!("[{}] unbalanced braces in output (final depth {})", label, depth));
    }

    // Check multiset of token `(kind, data)` parity against CPU reference (GPU atomic insertion
    // order within a single iteration can permute sibling expanded items, so compare per-token
    // frequencies + exact mangled_names map!).
    if gpu_out.mangled_names != cpu_out.mangled_names {
        return Err(format!(
            "[{}] GPU mangled_names {:?} != CPU {:?}",
            label, gpu_out.mangled_names, cpu_out.mangled_names
        ));
    }
    let mut gpu_counts: HashMap<(u32, u32, u32), usize> = HashMap::new();
    let gpu_hi = gpu_out.tok_hi32.as_slice();
    for i in 0..gpu_toks.len() {
        *gpu_counts.entry((gpu_toks[i].kind, gpu_toks[i].data, gpu_hi[i])).or_insert(0) += 1;
    }
    let mut cpu_counts: HashMap<(u32, u32, u32), usize> = HashMap::new();
    for i in 0..cpu_out.tokens.len() {
        *cpu_counts.entry((cpu_out.tokens[i].kind, cpu_out.tokens[i].data, cpu_out.tok_hi32[i])).or_insert(0) += 1;
    }
    if gpu_counts != cpu_counts {
        return Err(format!("[{}] GPU output token multiset differs from CPU reference", label));
    }

    Ok(())
}

/// Thorough end-to-end GPU test suite for `GpuMonomorphizer` (runs all compute kernels on Metal).
pub fn run_generics_tests(mono: &GpuMonomorphizer) -> Result<(), String> {
    // 1. Fast path: zero generics
    verify_gpu_case(
        mono,
        "fast_path_no_generics",
        "fn add(a: i64, b: i64) -> i64 { if a < b { b } else { a + b } }",
        0,
        0,
        &[],
    )?;

    // 2. Single-param generic fn + dedup of repeated calls
    verify_gpu_case(
        mono,
        "single_param_fn_dedup",
        r#"
        fn id<T>(x: T) -> T { x }
        fn main() -> i64 {
            let a = id::<i64>(42);
            let b = id::<i64>(99);
            let c = id::<bool>(true);
            if c { a + b } else { 0 }
        }
        "#,
        1,
        2,
        &["id__i64", "id__bool"],
    )?;

    // 3. Multi-param generic fn + order sensitivity
    verify_gpu_case(
        mono,
        "multi_param_fn",
        r#"
        pub fn pair_first<A, B>(a: A, b: B) -> A { a }
        fn main() -> i64 {
            let x = pair_first::<i64, bool>(10, true);
            let y = pair_first::<bool, i64>(false, 20);
            if y { x + 1 } else { x }
        }
        "#,
        1,
        2,
        &["pair_first__i64__bool", "pair_first__bool__i64"],
    )?;

    // 4. Generic structs (type annotations + turbofish struct literals)
    verify_gpu_case(
        mono,
        "generic_structs",
        r#"
        struct Boxed<T> { val: T }
        struct Pair<A, B> { first: A, second: B }
        fn main() -> i64 {
            let b: Boxed<i64> = Boxed::<i64> { val: 7 };
            let p: Pair<i64, bool> = Pair::<i64, bool> { first: b.val, second: true };
            let q = Pair::<i64, i64> { first: 1, second: 2 };
            if p.second { p.first + q.first + q.second } else { 0 }
        }
        "#,
        2,
        3,
        &["Boxed__i64", "Pair__i64__bool", "Pair__i64__i64"],
    )?;

    // 5. Generic enum + pattern match + generic helper fn
    verify_gpu_case(
        mono,
        "generic_enum_match",
        r#"
        enum Maybe<T> { Some(T), None }
        fn unwrap_or<T>(m: Maybe<T>, d: T) -> T {
            match m {
                Maybe::<T>::Some(v) => v,
                Maybe::<T>::None => d,
            }
        }
        fn main() -> i64 {
            let x = Maybe::<i64>::Some(42);
            unwrap_or::<i64>(x, 0)
        }
        "#,
        2,
        2,
        &["Maybe__i64", "unwrap_or__i64"],
    )?;

    // 6. Transitive multi-hop generic chain (3-iteration fixpoint)
    verify_gpu_case(
        mono,
        "transitive_chain",
        r#"
        fn leaf<U>(y: U) -> U { y }
        fn mid<T>(x: T) -> T { leaf::<T>(x) }
        fn top<W>(z: W) -> W { mid::<W>(z) }
        fn main() -> i64 { top::<i64>(123) }
        "#,
        3,
        3,
        &["top__i64", "mid__i64", "leaf__i64"],
    )?;

    // 7. Nested generic types with `>>` (TOK_SHR) splitting
    verify_gpu_case(
        mono,
        "nested_generics_shr",
        r#"
        struct Boxed<T> { val: T }
        struct Pair<A, B> { first: A, second: B }
        fn main() -> i64 {
            let inner: Boxed<i64> = Boxed::<i64> { val: 10 };
            let outer: Boxed<Boxed<i64>> = Boxed::<Boxed<i64>> { val: inner };
            let pair: Pair<Boxed<i64>, Boxed<bool>> = Pair::<Boxed<i64>, Boxed<bool>> {
                first: Boxed::<i64> { val: 1 },
                second: Boxed::<bool> { val: true },
            };
            outer.val.val + pair.first.val
        }
        "#,
        2,
        4,
        &["Boxed__i64", "Boxed__bool", "Boxed__Boxed__i64", "Pair__Boxed__i64__Boxed__bool"],
    )?;

    // 8. Recursive generic function (dedup prevents infinite loop)
    verify_gpu_case(
        mono,
        "recursive_generic_fn",
        r#"
        fn countdown<T>(n: i64, v: T) -> T {
            if n <= 0 { v } else { countdown::<T>(n - 1, v) }
        }
        fn main() -> i64 { countdown::<i64>(5, 42) }
        "#,
        1,
        1,
        &["countdown__i64"],
    )?;

    // 9. Generic `impl<T>`, `where` clause, tuple struct with array, and unused generic template
    verify_gpu_case(
        mono,
        "impl_where_tuple_unused",
        r#"
        struct Boxed<T> { val: T }
        impl<T> Boxed<T> {
            fn get(self) -> T { self.val }
        }
        struct Arr<T>([T; 4]);
        fn unused<Z>(z: Z) -> Z where Z: Copy { z }
        fn main() -> i64 {
            let b: Boxed<i64> = Boxed::<i64> { val: 55 };
            let a: Arr<i64> = Arr::<i64>([1, 2, 3, 4]);
            b.get()
        }
        "#,
        4,
        3, // Boxed__i64 (struct) + Boxed__i64 (impl) + Arr__i64 (struct); `unused` stripped
        &["Boxed__i64", "Arr__i64"],
    )?;

    Ok(())
}
