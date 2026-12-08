//! Offline CPU unit tests for generic parsing, mangling, skip-layout, and monomorphization.

use super::cpu_ref::cpu_def_skip_layout;
use super::*;
use crate::bytecode::*;

fn render_ident(tok: &Token, src: &[u8], names: &HashMap<u32, String>) -> String {
    if let Some(n) = names.get(&tok.data) {
        return n.clone();
    }
    slice_str(src, tok.offset, tok.len)
}

fn run_cpu(src_str: &str) -> CpuMonoResult {
    let src = src_str.as_bytes();
    let (toks, hi32, depth) = lex_rust_reference(src);
    cpu_reference_monomorphize(src, &toks, &hi32, &depth).expect("CPU reference monomorphization failed")
}

#[test]
fn test_repr_c_struct_layouts() {
    assert_eq!(std::mem::size_of::<Token>(), 16);
    assert_eq!(std::mem::size_of::<GenericDef>(), 64);
    assert_eq!(std::mem::align_of::<GenericDef>(), 4);
    assert_eq!(std::mem::size_of::<InstantiationRecord>(), 64);
    assert_eq!(std::mem::align_of::<InstantiationRecord>(), 4);
    assert_eq!(std::mem::size_of::<MonoDiscoverParams>(), 32);
    assert_eq!(std::mem::size_of::<MonoImplParams>(), 32);
    assert_eq!(std::mem::size_of::<MonoExpandParams>(), 16);
}

#[test]
fn test_mangling_determinism_and_order_sensitivity() {
    let (h1, n1) = mangle_name("id", &["i64"]);
    let (h2, n2) = mangle_name("id", &["i64"]);
    let (h3, n3) = mangle_name("id", &["bool"]);
    assert_eq!(h1, h2);
    assert_eq!(n1, "id__i64");
    assert_eq!(n2, "id__i64");
    assert_ne!(h1, h3);
    assert_eq!(n3, "id__bool");
    assert_ne!(h1, 0);
    assert_ne!(h3, 0);

    // Parameter order sensitivity: Pair<i64, bool> != Pair<bool, i64>
    let (p_ib, s_ib) = mangle_name("Pair", &["i64", "bool"]);
    let (p_bi, s_bi) = mangle_name("Pair", &["bool", "i64"]);
    assert_ne!(p_ib, p_bi);
    assert_eq!(s_ib, "Pair__i64__bool");
    assert_eq!(s_bi, "Pair__bool__i64");

    // Exact parity with chained fnv1a_combine
    let manual = fnv1a_combine(fnv1a_combine(fnv1a_32(b"Pair"), fnv1a_32(b"i64")), fnv1a_32(b"bool"));
    assert_eq!(p_ib, manual);
    assert_eq!(mangle_hash(fnv1a_32(b"Pair"), &[fnv1a_32(b"i64"), fnv1a_32(b"bool")]), manual);

    // Distinct dedup keys for struct vs impl with same mangled_hash
    let k_def = compute_dedup_key(h1, 0, false);
    let k_impl = compute_dedup_key(h1, 0, true);
    assert_ne!(k_def, 0);
    assert_ne!(k_impl, 0);
    assert_ne!(k_def, k_impl);
}

#[test]
fn test_skip_layout_inverse_index_mapping() {
    // Template of length 15: [start=10 .. end=25), skips [12..15), [16..19), [20..22)
    let d = GenericDef {
        start_tok: 10,
        end_tok: 25,
        name_tok: 11,
        name_hash: fnv1a_32(b"Boxed"),
        lt_tok: 12,
        gt_tok: 14,
        owner_lt_tok: 16,
        owner_gt_tok: 18,
        where_start: 20,
        where_end: 22,
        def_kind: GEN_KIND_IMPL,
        param_count: 1,
        param_hashes: [fnv1a_32(b"T"), 0, 0, 0],
    };
    let (raw_len, s0_beg, skip0, s1_beg, skip1, s2_beg, skip2) = cpu_def_skip_layout(&d);
    assert_eq!((raw_len, skip0, skip1, skip2), (15, 3, 3, 2));
    let spec_len = raw_len - (skip0 + skip1 + skip2);
    assert_eq!(spec_len, 7);

    let mut mapped = Vec::new();
    for out_idx in 0..spec_len {
        let mut rel = out_idx;
        if rel >= s0_beg {
            rel += skip0;
        }
        if rel >= s1_beg {
            rel += skip1;
        }
        if rel >= s2_beg {
            rel += skip2;
        }
        mapped.push(d.start_tok + rel);
    }
    assert_eq!(mapped, vec![10, 11, 15, 19, 22, 23, 24]);

    // Also test when owner_lt_tok is INVALID but where clause is present
    let d_fn = GenericDef {
        start_tok: 0,
        end_tok: 12,
        name_tok: 1,
        name_hash: fnv1a_32(b"id"),
        lt_tok: 2,
        gt_tok: 4,
        owner_lt_tok: MONO_INVALID_U32,
        owner_gt_tok: MONO_INVALID_U32,
        where_start: 8,
        where_end: 10,
        def_kind: GEN_KIND_FN,
        param_count: 1,
        param_hashes: [fnv1a_32(b"T"), 0, 0, 0],
    };
    let (raw_len, s0_beg, skip0, s1_beg, skip1, s2_beg, skip2) = cpu_def_skip_layout(&d_fn);
    assert_eq!((raw_len, skip0, skip1, skip2), (12, 3, 0, 2));
    let mut mapped_fn = Vec::new();
    for out_idx in 0..(raw_len - skip0 - skip1 - skip2) {
        let mut rel = out_idx;
        if rel >= s0_beg {
            rel += skip0;
        }
        if rel >= s1_beg {
            rel += skip1;
        }
        if rel >= s2_beg {
            rel += skip2;
        }
        mapped_fn.push(d_fn.start_tok + rel);
    }
    assert_eq!(mapped_fn, vec![0, 1, 5, 6, 7, 10, 11]);
}

#[test]
fn test_fast_path_no_generics_and_comparisons_untouched() {
    let src = "fn cmp(a: i64, b: i64) -> bool { a < b && b > 0 }";
    let res = run_cpu(src);
    assert_eq!(res.num_generic_defs, 0);
    assert_eq!(res.num_instantiations, 0);
    assert_eq!(res.iterations, 0);
    assert!(res.mangled_names.is_empty());
    assert!(res.tokens.iter().any(|t| t.kind == TOK_LT));
    assert!(res.tokens.iter().any(|t| t.kind == TOK_GT));
}

#[test]
fn test_single_and_multi_param_generic_fns() {
    let src = r#"
        fn id<T>(x: T) -> T { x }
        pub fn pair_first<A, B>(a: A, b: B) -> A { a }
        fn main() -> i64 {
            let x = id::<i64>(42);
            let y = id::<i64>(10);
            let z = pair_first::<i64, bool>(x + y, true);
            z
        }
    "#;
    let res = run_cpu(src);
    assert_eq!(res.num_generic_defs, 2);
    assert_eq!(res.num_instantiations, 2); // id__i64 deduplicated + pair_first__i64__bool
    assert_eq!(res.iterations, 1);

    let (h_id_i64, _) = mangle_name("id", &["i64"]);
    let (h_pf_ib, _) = mangle_name("pair_first", &["i64", "bool"]);
    assert_eq!(res.mangled_names.get(&h_id_i64).map(String::as_str), Some("id__i64"));
    assert_eq!(res.mangled_names.get(&h_pf_ib).map(String::as_str), Some("pair_first__i64__bool"));

    // Verify `id__i64` appears 3 times (2 calls in main + 1 specialized fn definition).
    let id_occurrences = res.tokens.iter().filter(|t| t.kind == TOK_IDENT && t.data == h_id_i64).count();
    assert_eq!(id_occurrences, 3);
    // Verify no `<T>` or `::<` remain.
    assert!(!res.tokens.windows(2).any(|w| w[0].kind == TOK_COLON_COLON && w[1].kind == TOK_LT));
    assert!(!res.tokens.iter().any(|t| t.kind == TOK_IDENT && t.data == fnv1a_32(b"T")));
    assert!(!res.tokens.iter().any(|t| t.kind == TOK_IDENT && t.data == fnv1a_32(b"A")));
    assert!(!res.tokens.iter().any(|t| t.kind == TOK_IDENT && t.data == fnv1a_32(b"B")));
}

#[test]
fn test_generic_structs_and_enums() {
    let src = r#"
        struct Pair<A, B> { first: A, second: B }
        enum Maybe<T> { Some(T), None }
        fn unwrap_or<T>(m: Maybe<T>, d: T) -> T {
            match m {
                Maybe::<T>::Some(v) => v,
                Maybe::<T>::None => d,
            }
        }
        fn main() -> i64 {
            let p: Pair<i64, bool> = Pair::<i64, bool> { first: 1, second: true };
            let m = Maybe::<i64>::Some(p.first);
            unwrap_or::<i64>(m, 0)
        }
    "#;
    let res = run_cpu(src);
    assert_eq!(res.num_generic_defs, 3);
    assert_eq!(res.num_instantiations, 3); // Pair__i64__bool, Maybe__i64, unwrap_or__i64
    // Iter 1: rewrites main & expands Pair__i64__bool, Maybe__i64, unwrap_or__i64 (which still has Maybe<i64> / Maybe::<i64>)
    // Iter 2: rewrites Maybe<i64> and Maybe::<i64> inside unwrap_or__i64 (0 new insts!)
    assert_eq!(res.iterations, 2);

    let (h_pair, _) = mangle_name("Pair", &["i64", "bool"]);
    let (h_maybe, _) = mangle_name("Maybe", &["i64"]);
    let (h_unwrap, _) = mangle_name("unwrap_or", &["i64"]);
    assert_eq!(res.mangled_names.get(&h_pair).map(String::as_str), Some("Pair__i64__bool"));
    assert_eq!(res.mangled_names.get(&h_maybe).map(String::as_str), Some("Maybe__i64"));
    assert_eq!(res.mangled_names.get(&h_unwrap).map(String::as_str), Some("unwrap_or__i64"));

    // Verify zero leftover generic `<` or `>` tokens anywhere in the output.
    assert!(!res.tokens.iter().any(|t| t.kind == TOK_LT || t.kind == TOK_GT));
}

#[test]
fn test_transitive_and_recursive_generics() {
    let src = r#"
        fn leaf<U>(y: U) -> U { y }
        fn mid<T>(x: T) -> T { leaf::<T>(x) }
        fn top<W>(z: W) -> W { mid::<W>(z) }
        fn rec<T>(n: i64, v: T) -> T { if n <= 0 { v } else { rec::<T>(n - 1, v) } }
        fn main() -> i64 { top::<i64>(rec::<i64>(5, 7)) }
    "#;
    let res = run_cpu(src);
    assert_eq!(res.num_generic_defs, 4);
    assert_eq!(res.num_instantiations, 4);
    assert_eq!(res.iterations, 3); // Iter 1: top+rec, Iter 2: mid+rewrite rec, Iter 3: leaf

    let names: Vec<&str> = res.mangled_names.values().map(String::as_str).collect();
    for expected in ["top__i64", "mid__i64", "leaf__i64", "rec__i64"] {
        assert!(names.contains(&expected), "missing {} in {:?}", expected, names);
    }
    assert!(!res.tokens.windows(2).any(|w| w[0].kind == TOK_COLON_COLON && w[1].kind == TOK_LT));
}

#[test]
fn test_nested_generics_and_shr_splitting() {
    let src = r#"
        struct Boxed<T> { val: T }
        struct Pair<A, B> { first: A, second: B }
        fn main() -> i64 {
            let a: Boxed<Boxed<Boxed<i64>>> = Boxed::<Boxed<Boxed<i64>>> {
                val: Boxed::<Boxed<i64>> { val: Boxed::<i64> { val: 42 } }
            };
            let p: Pair<Boxed<i64>, Boxed<bool>> = Pair::<Boxed<i64>, Boxed<bool>> {
                first: Boxed::<i64> { val: 1 },
                second: Boxed::<bool> { val: true },
            };
            a.val.val.val + p.first.val
        }
    "#;
    let res = run_cpu(src);
    assert_eq!(res.num_generic_defs, 2);
    // Boxed__i64, Boxed__bool, Boxed__Boxed__i64, Boxed__Boxed__Boxed__i64, Pair__Boxed__i64__Boxed__bool
    assert_eq!(res.num_instantiations, 5);
    assert_eq!(res.iterations, 3);

    let b_i64 = mangle_hash(fnv1a_32(b"Boxed"), &[fnv1a_32(b"i64")]);
    let b_bool = mangle_hash(fnv1a_32(b"Boxed"), &[fnv1a_32(b"bool")]);
    let b_b_i64 = mangle_hash(fnv1a_32(b"Boxed"), &[b_i64]);
    let b_b_b_i64 = mangle_hash(fnv1a_32(b"Boxed"), &[b_b_i64]);
    let pair_bb = mangle_hash(fnv1a_32(b"Pair"), &[b_i64, b_bool]);

    assert_eq!(res.mangled_names.get(&b_i64).map(String::as_str), Some("Boxed__i64"));
    assert_eq!(res.mangled_names.get(&b_bool).map(String::as_str), Some("Boxed__bool"));
    assert_eq!(res.mangled_names.get(&b_b_i64).map(String::as_str), Some("Boxed__Boxed__i64"));
    assert_eq!(res.mangled_names.get(&b_b_b_i64).map(String::as_str), Some("Boxed__Boxed__Boxed__i64"));
    assert_eq!(res.mangled_names.get(&pair_bb).map(String::as_str), Some("Pair__Boxed__i64__Boxed__bool"));

    // Zero leftover `<`, `>`, or `>>` tokens anywhere in the monomorphized stream!
    assert!(!res.tokens.iter().any(|t| t.kind == TOK_LT || t.kind == TOK_GT || t.kind == TOK_SHR));
}

#[test]
fn test_impl_where_tuple_struct_and_unused_elimination() {
    let src = r#"
        struct Boxed<T> { val: T }
        impl<T> Boxed<T> {
            fn get(self) -> T { self.val }
        }
        struct Arr<T>([T; 4]);
        fn unused<Z>(z: Z) -> Z where Z: Copy { z }
        fn main() -> i64 {
            let b: Boxed<i64> = Boxed::<i64> { val: 9 };
            let a: Arr<i64> = Arr::<i64>([1, 2, 3, 4]);
            b.get()
        }
    "#;
    let res = run_cpu(src);
    assert_eq!(res.num_generic_defs, 4);
    assert_eq!(res.num_instantiations, 3); // struct Boxed__i64, impl Boxed__i64, struct Arr__i64
    // `unused` should be completely absent
    assert!(!res.tokens.iter().any(|t| t.kind == TOK_IDENT && t.data == fnv1a_32(b"unused")));
    // `where` should be completely absent
    assert!(!res.tokens.iter().any(|t| t.kind == TOK_KW_WHERE));
    // `impl Boxed__i64` must appear in the output stream
    let (h_box_i64, _) = mangle_name("Boxed", &["i64"]);
    let has_impl_boxed_i64 =
        res.tokens.windows(2).any(|w| w[0].kind == TOK_KW_IMPL && w[1].kind == TOK_IDENT && w[1].data == h_box_i64);
    assert!(has_impl_boxed_i64, "expected `impl Boxed__i64` in monomorphized stream");

    // Verify `Arr__i64([i64; 4]);` kept its array length and substituted T -> i64.
    let (h_arr_i64, _) = mangle_name("Arr", &["i64"]);
    let arr_pos = res
        .tokens
        .iter()
        .position(|t| t.kind == TOK_KW_STRUCT)
        .and_then(|_| {
            res.tokens
                .windows(2)
                .position(|w| w[0].kind == TOK_KW_STRUCT && w[1].kind == TOK_IDENT && w[1].data == h_arr_i64)
        })
        .expect("expected `struct Arr__i64`");
    let snippet: Vec<String> = res.tokens[arr_pos..arr_pos + 8]
        .iter()
        .map(|t| {
            if t.kind == TOK_IDENT {
                render_ident(t, src.as_bytes(), &res.mangled_names)
            } else {
                slice_str(src.as_bytes(), t.offset, t.len)
            }
        })
        .collect();
    assert_eq!(snippet, vec!["struct", "Arr__i64", "(", "[", "i64", ";", "4", "]"]);
}

#[test]
fn test_four_type_params_substitution() {
    let src = r#"
        fn quad<A, B, C, D>(a: A, b: B, c: C, d: D) -> D { d }
        fn main() -> i64 { quad::<bool, u32, u64, i64>(true, 1, 2, 77) }
    "#;
    let res = run_cpu(src);
    assert_eq!(res.num_generic_defs, 1);
    assert_eq!(res.num_instantiations, 1);
    let (h_q, name_q) = mangle_name("quad", &["bool", "u32", "u64", "i64"]);
    assert_eq!(name_q, "quad__bool__u32__u64__i64");
    assert_eq!(res.mangled_names.get(&h_q).map(String::as_str), Some("quad__bool__u32__u64__i64"));
    // Verify parameter D was substituted to i64 in the return type of specialized `quad`
    let fn_pos = res
        .tokens
        .windows(2)
        .position(|w| w[0].kind == TOK_KW_FN && w[1].kind == TOK_IDENT && w[1].data == h_q)
        .expect("expected specialized quad fn");
    let ret_arrow_pos =
        res.tokens[fn_pos..].iter().position(|t| t.kind == TOK_ARROW).expect("expected return arrow") + fn_pos;
    let ret_ty = res.tokens[ret_arrow_pos + 1];
    assert_eq!(ret_ty.kind, TOK_IDENT);
    assert_eq!(ret_ty.data, fnv1a_32(b"i64"));
}

#[test]
fn test_mutual_recursion_trailing_comma_dot_field_and_pub() {
    let src = r#"
        pub struct Holder<T> { T: i64, val: T }
        pub fn even<T>(n: i64, v: T) -> T { if n == 0 { v } else { odd::<T,>(n - 1, v) } }
        pub fn odd<T>(n: i64, v: T) -> T { if n == 0 { v } else { even::<T>(n - 1, v) } }
        fn get_field<T>(h: Holder<T>) -> i64 { h.T }
        fn main() -> i64 {
            let h = Holder::<i64,> { T: 5, val: 9 };
            even::<i64,>(4, h.val) + get_field::<i64>(h)
        }
    "#;
    let res = run_cpu(src);
    assert_eq!(res.num_generic_defs, 4);
    assert_eq!(res.num_instantiations, 4);
    assert!(!res.tokens.windows(2).any(|w| w[0].kind == TOK_COLON_COLON && w[1].kind == TOK_LT));

    // Verify `h.T` preserved `.T` (did NOT substitute field name `T` to `i64`).
    let has_dot_t =
        res.tokens.windows(2).any(|w| w[0].kind == TOK_DOT && w[1].kind == TOK_IDENT && w[1].data == fnv1a_32(b"T"));
    assert!(has_dot_t, "expected field access `.T` to be preserved");

    // Verify no dangling `pub` followed by anything other than `fn`/`struct`/`enum`.
    for w in res.tokens.windows(2) {
        if w[0].kind == TOK_KW_PUB {
            assert!(
                w[1].kind == TOK_KW_FN || w[1].kind == TOK_KW_STRUCT || w[1].kind == TOK_KW_ENUM,
                "dangling `pub` before token kind {}",
                w[1].kind
            );
        }
    }
}

#[test]
fn test_templates_only_and_infinite_polymorphic_recursion_guard() {
    // File with ONLY generic templates and zero concrete code -> empty concrete output.
    let res = run_cpu("fn orphan<T>(x: T) -> T { x } struct Empty<A> { a: A }");
    assert_eq!(res.num_generic_defs, 2);
    assert_eq!(res.num_instantiations, 0);
    assert_eq!(res.tokens.len(), 0);

    // Infinite polymorphic recursion must return Err instead of looping forever.
    let boom = r#"
        struct Wrap<T> { v: T }
        fn boom<T>(x: T) -> i64 { boom::<Wrap<T>>(Wrap::<T> { v: x }) }
        fn main() -> i64 { boom::<i64>(1) }
    "#;
    let (toks, hi32, depth) = lex_rust_reference(boom.as_bytes());
    let err = cpu_reference_monomorphize(boom.as_bytes(), &toks, &hi32, &depth);
    assert!(err.is_err(), "expected non-convergence error on infinite polymorphic recursion");
}

#[test]
fn test_shader_kernel_exports_and_agx_safety() {
    // Strip single-line `//` comments so assertions inspect real MSL code only.
    let code_only: String =
        SHADER_GENERICS.lines().map(|line| line.split("//").next().unwrap_or("")).collect::<Vec<_>>().join("\n");

    // Every exported kernel name must exist verbatim as `kernel void <name>(` in generics.metal.
    for &k in GENERICS_KERNELS {
        let needle = format!("kernel void {}(", k);
        assert!(code_only.contains(&needle), "GENERICS_KERNELS entry '{}' missing from generics.metal", k);
    }
    // AGX safety invariants: no nullptr, no switch, no uchar, no backwards-decrementing loops.
    assert!(!code_only.contains("nullptr"), "AGX violation: nullptr found in generics.metal");
    assert!(!code_only.contains("switch"), "Avoid switch statements in generics.metal");
    assert!(!code_only.contains("uchar"), "No uchar needed in generics.metal");
    assert!(!code_only.contains("for (int "), "All loops must be strictly forward uint loops");
    assert!(
        !code_only.contains("k--") && !code_only.contains("i--") && !code_only.contains("p--"),
        "AGX violation: backwards-decrementing loop variable found in generics.metal"
    );
}

#[test]
fn test_generic_trait_impls_and_bounds() {
    let src = r#"
        trait Metric {
            fn score(&self) -> i64;
            fn doubled(&self) -> i64 { self.score() * 2 }
        }
        struct Pair<T> { a: T, b: T }
        impl<T> Pair<T> {
            fn new(a: T, b: T) -> Self { Self { a: a, b: b } }
        }
        impl<T: Copy> Metric for Pair<T> where T: Copy {
            fn score(&self) -> i64 { (self.a as i64) + (self.b as i64) }
        }
        fn eval<M: Metric>(m: &M) -> i64 { m.doubled() }
        fn main() -> i64 {
            let p: Pair<i64> = Pair::<i64>::new(10, 11);
            eval::<Pair<i64>>(&p)
        }
    "#;
    let res = run_cpu(src);
    assert_eq!(res.num_generic_defs, 4); // Pair, inherent impl, trait impl, eval
    let pair_i64_hash = mangle_name("Pair", &["i64"]).0;
    let metric_hash = fnv1a_32(b"Metric");
    // Verify concrete `impl Metric for Pair__i64` was emitted!
    let has_trait_impl = res.tokens.windows(4).any(|w| {
        w[0].kind == TOK_KW_IMPL
            && w[1].kind == TOK_IDENT
            && w[1].data == metric_hash
            && w[2].kind == TOK_KW_FOR
            && w[3].kind == TOK_IDENT
            && w[3].data == pair_i64_hash
    });
    assert!(has_trait_impl, "expected specialized `impl Metric for Pair__i64` in output tokens");
}
