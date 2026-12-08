//! Offline unit tests & Apple M5 AGX safety checks for the GPU frontend.

use super::*;
use crate::bytecode::{ERR_NONE, TOK_IDENT, TOK_KW_FN, TOK_KW_IMPL, TOK_KW_TRAIT, TOK_LBRACE, TOK_RBRACE, TOK_STRING};
use crate::ir::{ImplHeader, TY_STRUCT, TraitDef};
use crate::lexer_fast;

#[test]
fn test_extract_string_rodata_escapes_and_fast_path() {
    // Fast path: zero strings -> empty rodata and no allocations.
    let src_no_str = b"fn main() -> i64 { 42 }";
    let toks_no_str = [Token { kind: TOK_KW_FN, offset: 0, len: 2, data: 0 }];
    let (ro, tbl_no_str) = extract_string_rodata(src_no_str, &toks_no_str);
    assert!(ro.is_empty());
    assert!(tbl_no_str.is_none());

    // Escapes: \n \r \t \\ \" \' \0 \x41
    let src = br#"let s = "hi\n\r\t\\\"\'\0\x41!";"#;
    let start = src.iter().position(|&b| b == b'"').unwrap();
    let end = src.iter().rposition(|&b| b == b'"').unwrap() + 1;
    let toks = [Token { kind: TOK_STRING, offset: start as u32, len: (end - start) as u32, data: 0 }];
    let (ro, tbl) = extract_string_rodata(src, &toks);
    let (off, len) = tbl.expect("string table should be populated");
    assert_eq!(&ro, b"hi\n\r\t\\\"'\0A!");
    assert_eq!(off, vec![0]);
    assert_eq!(len, vec![11]);
}

#[test]
fn test_synthesize_trait_fns_defaults_and_overrides() {
    let src = r#"
            trait T {
                fn req(&self) -> i64;
                fn def(&self) -> i64 { self.req() * 2 }
            }
            struct A { x: i64 }
            struct B { x: i64 }
            impl T for A {
                fn req(&self) -> i64 { self.x }
            }
            impl T for B {
                fn req(&self) -> i64 { self.x }
                fn def(&self) -> i64 { self.x * 3 }
            }
            fn top() -> i64 { 0 }
        "#;
    let raw = lexer_fast::cpu_reference_lex(src.as_bytes());
    let tokens: Vec<Token> =
        raw.iter().map(|&(kind, offset, len, data, _)| Token { kind, offset, len, data }).collect();
    let mut brace_depth = Vec::with_capacity(tokens.len());
    let mut d = 0u32;
    for t in &tokens {
        brace_depth.push(d);
        if t.kind == TOK_LBRACE {
            d += 1;
        } else if t.kind == TOK_RBRACE {
            d = d.saturating_sub(1);
        }
    }
    let raw_fn_starts: Vec<u32> = tokens
        .iter()
        .enumerate()
        .filter(|&(i, t)| t.kind == TOK_KW_FN && brace_depth[i] <= 1)
        .map(|(i, _)| i as u32)
        .collect();
    // Locate trait T and impl A / impl B ranges.
    let trait_tok = tokens.iter().position(|t| t.kind == TOK_KW_TRAIT).unwrap() as u32;
    let trait_body = (trait_tok as usize..tokens.len()).find(|&i| tokens[i].kind == TOK_LBRACE).unwrap() as u32;
    let trait_end = ((trait_body as usize + 1)..tokens.len())
        .find(|&i| tokens[i].kind == TOK_RBRACE && brace_depth[i] == 1)
        .unwrap() as u32
        + 1;
    let traits = [TraitDef {
        name_tok: trait_tok + 1,
        name_hash: tokens[trait_tok as usize + 1].data,
        start_tok: trait_tok,
        body_tok: trait_body,
        end_tok: trait_end,
        error_code: ERR_NONE,
        pad0: 0,
        pad1: 0,
    }];
    let mut impls = Vec::new();
    for (i, t) in tokens.iter().enumerate() {
        if t.kind == TOK_KW_IMPL && brace_depth[i] == 0 {
            let body = (i..tokens.len()).find(|&j| tokens[j].kind == TOK_LBRACE).unwrap() as u32;
            let end = ((body as usize + 1)..tokens.len())
                .find(|&j| tokens[j].kind == TOK_RBRACE && brace_depth[j] == 1)
                .unwrap() as u32
                + 1;
            impls.push(ImplHeader {
                target_name_tok: i as u32 + 3,
                target_hash: tokens[i + 3].data,
                target_kind: TY_STRUCT,
                target_id: impls.len() as u32,
                start_tok: i as u32,
                body_tok: body,
                end_tok: end,
                error_code: ERR_NONE,
                trait_id: 0,
                trait_name_tok: i as u32 + 1,
                pad0: 0,
                pad1: 0,
            });
        }
    }
    let (final_starts, forced) = synthesize_trait_fns(&tokens, &brace_depth, &raw_fn_starts, &traits, &impls);
    // Raw fns had 6 (`T::req`, `T::def`, `A::req`, `B::req`, `B::def`, `top`).
    // Filtered out 2 trait decls -> 4; synthesized 1 default `T::def` for impl 0 (`A`), NOT for `B` (overridden) -> 5 total.
    assert_eq!(final_starts.len(), 5);
    assert_eq!(forced, vec![u32::MAX, u32::MAX, u32::MAX, u32::MAX, 0]);
}

#[test]
fn test_frontend_shader_agx_safety_and_buffer_limit() {
    let src = SHADER_FRONTEND;
    // Verify every kernel declared in FRONTEND_KERNELS exists in frontend.metal.
    for &k in FRONTEND_KERNELS {
        assert!(
            src.contains(&format!("kernel void {}(", k)),
            "Missing expected Metal kernel `{}` in frontend.metal",
            k
        );
    }
    // Verify max [[buffer(N)]] across all kernels is strictly <= 29 (<= 30 buffers; Metal hardware limit is 31).
    let mut max_buf: u32 = 0;
    for part in src.split("[[buffer(").skip(1) {
        if let Some(end) = part.find(")]]") {
            let n: u32 = part[..end].trim().parse().expect("valid buffer index");
            if n > max_buf {
                max_buf = n;
            }
        }
    }
    assert!(max_buf <= 29, "Metal buffer binding index {} exceeds safe limit (<= 29 -> 30 buffers)", max_buf);

    // Strip single-line comments before checking AGX safety patterns in code.
    let code_only: String = src.lines().map(|l| l.split("//").next().unwrap_or("")).collect::<Vec<_>>().join("\n");
    assert!(!code_only.contains("nullptr"), "frontend.metal code must never use nullptr");
    assert!(!code_only.contains("switch ("), "frontend.metal code should avoid switch statements for AGX safety");

    // Verify all large multi-call-site helpers carry `__attribute__((noinline))`.
    for helper in [
        "fe_parse_base_type",
        "fe_parse_type",
        "fe_emit_memcpy_qwords",
        "fe_unify_types",
        "fe_finish_builtin",
        "fe_coerce_to_slice",
        "fe_emit_try_op",
        "fe_finish_call",
        "fe_place_call_arg",
        "fe_apply_op",
        "fe_parse_expr",
        "fe_parse_cond_or_let",
        "fe_try_enter_block_closure",
        "fe_match_subpat",
        "fe_emit_pat_binds",
        "fe_emit_seq_eq",
        "fe_emit_aggregate_eq",
        "fe_emit_str_trim",
        "fe_emit_is_ascii",
        "fe_emit_split_at",
        "fe_emit_hash_key",
        "fe_emit_option_copied",
        "fe_emit_mem_swap_or_replace",
        "fe_emit_char_to_str_hdr",
        "fe_emit_int_pow",
        "fe_emit_str_find",
        "fe_emit_str_strip",
        "fe_emit_str_lines_step",
        "fe_emit_str_ws_step",
        "fe_emit_str_chars_step",
        "fe_emit_str_chars_rev_step",
        "fe_emit_str_split_step",
        "fe_emit_seq_sort",
        "fe_emit_seq_is_sorted",
        "fe_emit_binary_search",
        "fe_emit_str_repeat",
        "fe_emit_str_replace",
        "fe_emit_fmt_push",
        "fe_emit_str_parse_int",
        "fe_emit_seq_pred",
        "fe_emit_seq_swap",
        "fe_emit_seq_reverse",
        "fe_emit_seq_fill",
        "fe_emit_bit_intrinsic",
        "fe_emit_sat_arith",
    ] {
        let needle = format!("__attribute__((noinline))\nstatic ");
        let idx = src.find(&format!("{}(", helper)).expect("helper must exist");
        let prefix = &src[idx.saturating_sub(80)..idx];
        assert!(
            prefix.contains(&needle),
            "Large helper `{}` must be marked `__attribute__((noinline)) static` for Apple M5 AGX safety",
            helper
        );
    }
}

#[test]
fn test_extract_const_arrays_into_rodata() {
    let src = br#"
            const BASE: i64 = 5;
            const LUT: [u32; 4] = [0x10, 0x20, 0x30, 0x40];
            static BYTES: [u8; 4] = [b'a', b'b', 67, 0xff];
            const REP: [i64; 3] = [-BASE; 3];
            const FLOATS: [f64; 2] = [1.5, -2.25];
            const EXPR: [i64; 2] = [BASE * 2 + 1, (BASE - 1) << 2];
        "#;
    let raw = lexer_fast::cpu_reference_lex(src);
    let tokens: Vec<Token> =
        raw.into_iter().map(|(kind, offset, len, data, _)| Token { kind, offset, len, data }).collect();
    let (rodata, maps) = extract_string_rodata(src, &tokens);
    let (offs, lens) = maps.expect("const arrays must populate rodata");
    assert!(!rodata.is_empty());

    let find_name = |name: &[u8]| -> usize {
        let h = crate::bytecode::fnv1a_32(name);
        tokens.iter().position(|t| t.kind == TOK_IDENT && t.data == h).expect("ident token")
    };

    // LUT: 4 x 8-byte u64 LE
    let i_lut = find_name(b"LUT");
    assert_eq!(lens[i_lut], 32);
    let o_lut = offs[i_lut] as usize;
    for (idx, expected) in [0x10u64, 0x20, 0x30, 0x40].iter().enumerate() {
        let got = u64::from_le_bytes(rodata[o_lut + idx * 8..o_lut + (idx + 1) * 8].try_into().unwrap());
        assert_eq!(got, *expected);
    }

    // BYTES: 4 x 1-byte u8 (padded to 8-byte alignment in .rodata for safe qword memcpy)
    let i_bytes = find_name(b"BYTES");
    assert_eq!(lens[i_bytes], 8);
    let o_bytes = offs[i_bytes] as usize;
    assert_eq!(&rodata[o_bytes..o_bytes + 4], &[b'a', b'b', 67, 0xff]);

    // REP: [-5; 3]
    let i_rep = find_name(b"REP");
    assert_eq!(lens[i_rep], 24);
    let o_rep = offs[i_rep] as usize;
    for idx in 0..3 {
        let got = i64::from_le_bytes(rodata[o_rep + idx * 8..o_rep + (idx + 1) * 8].try_into().unwrap());
        assert_eq!(got, -5);
    }

    // FLOATS: [1.5, -2.25]
    let i_flt = find_name(b"FLOATS");
    assert_eq!(lens[i_flt], 16);
    let o_flt = offs[i_flt] as usize;
    let f0 = f64::from_bits(u64::from_le_bytes(rodata[o_flt..o_flt + 8].try_into().unwrap()));
    let f1 = f64::from_bits(u64::from_le_bytes(rodata[o_flt + 8..o_flt + 16].try_into().unwrap()));
    assert_eq!(f0, 1.5);
    assert_eq!(f1, -2.25);

    // EXPR: [11, 16]
    let i_expr = find_name(b"EXPR");
    assert_eq!(lens[i_expr], 16);
    let o_expr = offs[i_expr] as usize;
    let e0 = i64::from_le_bytes(rodata[o_expr..o_expr + 8].try_into().unwrap());
    let e1 = i64::from_le_bytes(rodata[o_expr + 8..o_expr + 16].try_into().unwrap());
    assert_eq!(e0, 11);
    assert_eq!(e1, 16);
}

#[test]
fn test_gpu_frontend_full_m2_and_track3b_suite() {
    let fe = match GpuFrontend::new() {
        Ok(fe) => fe,
        Err(e) if e.contains("No Apple Metal GPU device available") => {
            // Skip cleanly only when running inside a sandbox/headless environment without a Metal device.
            return;
        }
        Err(e) => panic!("GpuFrontend::new() Metal initialization/shader compilation failed: {}", e),
    };
    run_frontend_tests(&fe).expect("run_frontend_tests (M2 + Track 3B) should pass");
}
