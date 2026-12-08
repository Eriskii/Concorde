//! Full 7-stage verbatim pipeline runner and 4-way differential verifier against official `rustc`.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use erisrustcompiler::arm64::{Arm64Backend, build_fn_metas};
use erisrustcompiler::borrowck;
use erisrustcompiler::bytecode::{ERR_NONE, FnCompileResult, TOK_LBRACE, TOK_RBRACE, Token, error_name};
use erisrustcompiler::compiler::{CompileTimings, CompiledFn, CompiledProgram};
use erisrustcompiler::frontend::{extract_string_rodata, synthesize_trait_fns};
use erisrustcompiler::generics;
use erisrustcompiler::ir::{
    ConstDef, EnumDef, FE_MAX_ENUM_VARIANTS, FE_MAX_FN_PARAMS, FE_MAX_STRUCT_FIELDS, FN_FLAG_HAS_SRET, FeFnHeader,
    FeParams, FieldDef, ImplHeader, MethodInfo, StructDef, TraitDef, TypeDesc, VariantDef,
};
use erisrustcompiler::opt::OptFnMeta;
use erisrustcompiler::{lexer_fast, macho, modules, vm};

use crate::shim::load_fe_shader_lib;

fn scatter_flags(flags: &[u32]) -> Vec<u32> {
    let mut out = Vec::new();
    for (i, &f) in flags.iter().enumerate() {
        if f != 0 {
            out.push(i as u32);
        }
    }
    out
}

fn exclusive_scan(vals: &[u32]) -> (Vec<u32>, u32) {
    let mut out = Vec::with_capacity(vals.len());
    let mut acc = 0u32;
    for &v in vals {
        out.push(acc);
        acc = acc.wrapping_add(v);
    }
    (out, acc)
}

fn slice_str(src: &[u8], off: u32, len: u32) -> String {
    let s = (off as usize).min(src.len());
    let e = (s + len as usize).min(src.len());
    String::from_utf8_lossy(&src[s..e]).into_owned()
}

/// Compile a Rust file/crate through ALL 7 ErisRustCompiler stages using our verbatim `frontend.metal`!
pub(crate) fn compile_full_verbatim_pipeline(entry_rs: &Path, run_borrowck: bool) -> Result<CompiledProgram, String> {
    // 1. Multi-file crate loader + macros + module flattening + prelude
    let pre = modules::preprocess_crate(entry_rs)?;
    let src = pre.source.as_bytes();

    // 2. Lex (1:1 reference of lexer.metal)
    let raw_toks = lexer_fast::cpu_reference_lex(src);
    let mut tokens: Vec<Token> = Vec::with_capacity(raw_toks.len());
    let mut tok_hi32: Vec<u32> = Vec::with_capacity(raw_toks.len());
    for (kind, offset, len, data, hi) in raw_toks {
        tokens.push(Token { kind, offset, len, data });
        tok_hi32.push(hi);
    }

    // 3. Brace depth + Monomorphization (1:1 reference of generics.metal)
    let mut bd = vec![0u32; tokens.len()];
    let mut acc = 0u32;
    for (i, t) in tokens.iter().enumerate() {
        bd[i] = acc;
        if t.kind == TOK_LBRACE {
            acc = acc.wrapping_add(1);
        } else if t.kind == TOK_RBRACE {
            acc = acc.wrapping_sub(1);
        }
    }

    let mono = generics::cpu_reference_monomorphize(src, &tokens, &tok_hi32, &bd)?;
    let tokens = mono.tokens;
    let tok_hi32 = mono.tok_hi32;
    let mangled_names = mono.mangled_names;

    // 4. Polonius Borrow Checker (1:1 reference of borrowck.metal)
    let mut mono_bd = vec![0u32; tokens.len()];
    let mut macc = 0u32;
    for (i, t) in tokens.iter().enumerate() {
        mono_bd[i] = macc;
        if t.kind == TOK_LBRACE {
            macc = macc.wrapping_add(1);
        } else if t.kind == TOK_RBRACE {
            macc = macc.wrapping_sub(1);
        }
    }
    if run_borrowck {
        let bck_errs =
            borrowck::check_tokens_with_copy_types_cpu_reference(src, &tokens, &mono_bd, &pre.copy_type_hashes);
        if !bck_errs.is_empty() {
            return Err(format!(
                "Borrow checker rejected valid Rust:\n{}\n--- Preprocessed source ---\n{}",
                bck_errs.iter().map(|e| e.to_string()).collect::<Vec<_>>().join("\n"),
                pre.source
            ));
        }
    }

    // 5. VERBATIM `src/shaders/frontend.metal`
    let lib = load_fe_shader_lib();
    let num_tokens = tokens.len();
    let mut brace_depth = vec![0u32; num_tokens.max(1)];
    let mut struct_flags = vec![0u32; num_tokens.max(1)];
    let mut enum_flags = vec![0u32; num_tokens.max(1)];
    let mut const_flags = vec![0u32; num_tokens.max(1)];
    let mut impl_flags = vec![0u32; num_tokens.max(1)];
    let mut fn_flags = vec![0u32; num_tokens.max(1)];
    let mut trait_flags = vec![0u32; num_tokens.max(1)];

    unsafe {
        (lib.a0)(
            tokens.as_ptr(),
            num_tokens as u32,
            brace_depth.as_mut_ptr(),
            struct_flags.as_mut_ptr(),
            enum_flags.as_mut_ptr(),
            const_flags.as_mut_ptr(),
            impl_flags.as_mut_ptr(),
            fn_flags.as_mut_ptr(),
            trait_flags.as_mut_ptr(),
        );
    }

    let struct_starts = scatter_flags(&struct_flags[..num_tokens]);
    let enum_starts = scatter_flags(&enum_flags[..num_tokens]);
    let const_starts = scatter_flags(&const_flags[..num_tokens]);
    let impl_starts = scatter_flags(&impl_flags[..num_tokens]);
    let trait_starts = scatter_flags(&trait_flags[..num_tokens]);
    let raw_fn_starts = scatter_flags(&fn_flags[..num_tokens]);

    let num_structs = struct_starts.len();
    let num_enums = enum_starts.len();
    let num_consts = const_starts.len();
    let num_impls = impl_starts.len();
    let num_traits = trait_starts.len();

    let (rodata, rodata_maps) = extract_string_rodata(src, &tokens);
    let has_rodata = u32::from(rodata_maps.is_some());
    let (tok_rodata_off, tok_rodata_len) = rodata_maps.unwrap_or_else(|| (vec![0u32], vec![0u32]));

    let struct_sym_cap = (num_structs * 4).next_power_of_two().max(64);
    let enum_sym_cap = (num_enums * 4).next_power_of_two().max(64);
    let var_sym_cap = (num_enums * FE_MAX_ENUM_VARIANTS * 4).next_power_of_two().max(64);
    let const_sym_cap = (num_consts * 4).next_power_of_two().max(64);
    let trait_sym_cap = (num_traits * 4).next_power_of_two().max(64);

    let mut params = FeParams {
        num_tokens: num_tokens as u32,
        num_structs: num_structs as u32,
        num_enums: num_enums as u32,
        num_consts: num_consts as u32,
        num_impls: num_impls as u32,
        num_fns: raw_fn_starts.len() as u32,
        fn_sym_mask: 63,
        struct_sym_mask: (struct_sym_cap - 1) as u32,
        enum_sym_mask: (enum_sym_cap - 1) as u32,
        variant_sym_mask: (var_sym_cap - 1) as u32,
        const_sym_mask: (const_sym_cap - 1) as u32,
        num_traits: num_traits as u32,
        trait_sym_mask: (trait_sym_cap - 1) as u32,
        has_rodata,
        pad0: 0,
        pad1: 0,
    };

    let mut structs = vec![StructDef::default(); num_structs.max(1)];
    let mut fields = vec![FieldDef::default(); (num_structs * FE_MAX_STRUCT_FIELDS).max(1)];
    let mut struct_sym_h = vec![0u32; struct_sym_cap];
    let mut struct_sym_id = vec![0u32; struct_sym_cap];
    let mut enums = vec![EnumDef::default(); num_enums.max(1)];
    let mut variants = vec![VariantDef::default(); (num_enums * FE_MAX_ENUM_VARIANTS).max(1)];
    let mut enum_sym_h = vec![0u32; enum_sym_cap];
    let mut enum_sym_id = vec![0u32; enum_sym_cap];
    let mut var_sym_h = vec![0u32; var_sym_cap];
    let mut var_sym_id = vec![0u32; var_sym_cap];
    let mut consts = vec![ConstDef::default(); num_consts.max(1)];
    let mut const_sym_h = vec![0u32; const_sym_cap];
    let mut const_sym_id = vec![0u32; const_sym_cap];
    let mut traits = vec![TraitDef::default(); num_traits.max(1)];
    let mut trait_sym_h = vec![0u32; trait_sym_cap];
    let mut trait_sym_id = vec![0u32; trait_sym_cap];
    let mut impls = vec![ImplHeader::default(); num_impls.max(1)];

    let s_pad = if struct_starts.is_empty() { vec![0u32] } else { struct_starts };
    let e_pad = if enum_starts.is_empty() { vec![0u32] } else { enum_starts };
    let c_pad = if const_starts.is_empty() { vec![0u32] } else { const_starts };
    let i_pad = if impl_starts.is_empty() { vec![0u32] } else { impl_starts };
    let t_pad = if trait_starts.is_empty() { vec![0u32] } else { trait_starts };

    unsafe {
        (lib.a123)(
            tokens.as_ptr(),
            tok_hi32.as_ptr(),
            brace_depth.as_ptr(),
            s_pad.as_ptr(),
            e_pad.as_ptr(),
            c_pad.as_ptr(),
            i_pad.as_ptr(),
            t_pad.as_ptr(),
            structs.as_mut_ptr(),
            fields.as_mut_ptr(),
            struct_sym_h.as_mut_ptr(),
            struct_sym_id.as_mut_ptr(),
            enums.as_mut_ptr(),
            variants.as_mut_ptr(),
            enum_sym_h.as_mut_ptr(),
            enum_sym_id.as_mut_ptr(),
            var_sym_h.as_mut_ptr(),
            var_sym_id.as_mut_ptr(),
            consts.as_mut_ptr(),
            const_sym_h.as_mut_ptr(),
            const_sym_id.as_mut_ptr(),
            traits.as_mut_ptr(),
            trait_sym_h.as_mut_ptr(),
            trait_sym_id.as_mut_ptr(),
            impls.as_mut_ptr(),
            &params,
        );
    }

    let (final_fn_starts, final_forced_impls) = if num_traits > 0 {
        synthesize_trait_fns(
            &tokens,
            &brace_depth[..num_tokens],
            &raw_fn_starts,
            &traits[..num_traits],
            &impls[..num_impls],
        )
    } else {
        (raw_fn_starts, vec![u32::MAX; 1])
    };

    let num_fns = final_fn_starts.len();
    let fn_sym_cap = (num_fns * 4).next_power_of_two().max(64);
    params.num_fns = num_fns as u32;
    params.fn_sym_mask = (fn_sym_cap - 1) as u32;

    let mut fn_headers = vec![FeFnHeader::default(); num_fns.max(1)];
    let mut fn_param_tys = vec![TypeDesc::default(); (num_fns * FE_MAX_FN_PARAMS).max(1)];
    let mut methods = vec![MethodInfo::default(); num_fns.max(1)];
    let mut scratch_caps = vec![0u32; num_fns.max(1)];
    let mut fn_sym_h = vec![0u32; fn_sym_cap];
    let mut fn_sym_id = vec![0u32; fn_sym_cap];

    let f_pad = if final_fn_starts.is_empty() { vec![0u32] } else { final_fn_starts };
    let fi_pad = if final_forced_impls.is_empty() { vec![u32::MAX] } else { final_forced_impls };

    unsafe {
        (lib.a4)(
            tokens.as_ptr(),
            brace_depth.as_ptr(),
            f_pad.as_ptr(),
            impls.as_ptr(),
            structs.as_ptr(),
            enums.as_ptr(),
            struct_sym_h.as_ptr(),
            struct_sym_id.as_ptr(),
            enum_sym_h.as_ptr(),
            enum_sym_id.as_ptr(),
            consts.as_ptr(),
            const_sym_h.as_ptr(),
            const_sym_id.as_ptr(),
            fn_headers.as_mut_ptr(),
            fn_param_tys.as_mut_ptr(),
            methods.as_mut_ptr(),
            scratch_caps.as_mut_ptr(),
            fn_sym_h.as_mut_ptr(),
            fn_sym_id.as_mut_ptr(),
            fi_pad.as_ptr(),
            &params,
        );
    }

    // Check Stage A errors
    for s in &structs[..num_structs] {
        if s.error_code != ERR_NONE {
            return Err(format!("struct error {} ({})", s.error_code, error_name(s.error_code)));
        }
    }
    for e in &enums[..num_enums] {
        if e.error_code != ERR_NONE {
            return Err(format!("enum error {} ({})", e.error_code, error_name(e.error_code)));
        }
    }
    for c in &consts[..num_consts] {
        if c.error_code != ERR_NONE {
            return Err(format!("const error {} ({})", c.error_code, error_name(c.error_code)));
        }
    }
    for ih in &impls[..num_impls] {
        if ih.error_code != ERR_NONE {
            return Err(format!("impl error {} ({})", ih.error_code, error_name(ih.error_code)));
        }
    }

    let (scratch_offsets, total_scratch) = exclusive_scan(&scratch_caps[..num_fns]);
    let mut scratch_code = vec![0u64; (total_scratch as usize).max(1)];
    let mut results = vec![FnCompileResult::default(); num_fns.max(1)];

    unsafe {
        (lib.bc)(
            tokens.as_ptr(),
            tok_hi32.as_ptr(),
            fn_headers.as_ptr(),
            fn_param_tys.as_ptr(),
            scratch_offsets.as_ptr(),
            fn_sym_h.as_ptr(),
            fn_sym_id.as_ptr(),
            structs.as_ptr(),
            fields.as_ptr(),
            struct_sym_h.as_ptr(),
            struct_sym_id.as_ptr(),
            enums.as_ptr(),
            variants.as_ptr(),
            enum_sym_h.as_ptr(),
            enum_sym_id.as_ptr(),
            var_sym_h.as_ptr(),
            var_sym_id.as_ptr(),
            consts.as_ptr(),
            const_sym_h.as_ptr(),
            const_sym_id.as_ptr(),
            impls.as_ptr(),
            scratch_code.as_mut_ptr(),
            results.as_mut_ptr(),
            tok_rodata_off.as_ptr(),
            tok_rodata_len.as_ptr(),
            &params,
        );
    }

    for (fid, r) in results[..num_fns].iter().enumerate() {
        if r.error_code != ERR_NONE {
            let hdr = fn_headers[fid];
            let nt = tokens[hdr.name_tok as usize];
            let fn_name = mangled_names.get(&nt.data).cloned().unwrap_or_else(|| slice_str(src, nt.offset, nt.len));
            let err_tok_str = if (r.error_tok as usize) < tokens.len() {
                let ei = r.error_tok as usize;
                let et = tokens[ei];
                let lo = ei.saturating_sub(10);
                let hi = (ei + 8).min(tokens.len());
                let ctx: String = (lo..hi)
                    .map(|k| {
                        let s = slice_str(src, tokens[k].offset, tokens[k].len);
                        if k == ei { format!(">>>{}<<<", s) } else { s }
                    })
                    .collect::<Vec<_>>()
                    .join(" ");
                format!("tok#{} {:?} (kind={}) ctx: [{}]", r.error_tok, slice_str(src, et.offset, et.len), et.kind, ctx)
            } else {
                format!("tok#{}", r.error_tok)
            };
            return Err(format!(
                "frontend.metal compile error in `fn {}`: {} (code {}) at {}\n--- Preprocessed source ---\n{}",
                fn_name,
                error_name(r.error_code),
                r.error_code,
                err_tok_str,
                pre.source
            ));
        }
    }

    let code_lens: Vec<u32> = results[..num_fns].iter().map(|r| r.code_len).collect();
    let (fn_code_offsets, total_insns) = exclusive_scan(&code_lens);
    let mut final_code = vec![0u64; total_insns as usize];

    if total_insns > 0 {
        unsafe {
            (lib.pack)(
                fn_code_offsets.as_ptr(),
                scratch_offsets.as_ptr(),
                scratch_code.as_ptr(),
                final_code.as_mut_ptr(),
                num_fns as u32,
                total_insns,
            );
        }
    }

    let mut functions = Vec::with_capacity(num_fns);
    let mut fn_by_name = HashMap::with_capacity(num_fns);
    for fid in 0..num_fns {
        let hdr = fn_headers[fid];
        let nt = tokens[hdr.name_tok as usize];
        let raw_name = mangled_names.get(&nt.data).cloned().unwrap_or_else(|| slice_str(src, nt.offset, nt.len));
        let full_name = if hdr.impl_id != u32::MAX && (hdr.impl_id as usize) < num_impls {
            let ih = impls[hdr.impl_id as usize];
            let tt = tokens[ih.target_name_tok as usize];
            let tname = mangled_names.get(&tt.data).cloned().unwrap_or_else(|| slice_str(src, tt.offset, tt.len));
            format!("{}::{}", tname, raw_name)
        } else {
            raw_name
        };
        let abi_params = hdr.param_count + u32::from((hdr.flags & FN_FLAG_HAS_SRET) != 0);
        fn_by_name.insert(full_name.clone(), functions.len());
        functions.push(CompiledFn {
            name: full_name,
            fn_id: fid as u32,
            pc: fn_code_offsets[fid],
            code_len: results[fid].code_len,
            param_count: abi_params,
            max_regs: results[fid].max_regs.max(abi_params),
        });
    }

    Ok(CompiledProgram {
        code: final_code,
        rodata,
        functions,
        fn_by_name,
        timings: CompileTimings {
            upload_ms: 0.0,
            lex_gpu_ms: 0.0,
            lex_wall_ms: 0.0,
            index_gpu_ms: 0.0,
            index_wall_ms: 0.0,
            codegen_gpu_ms: 0.0,
            codegen_wall_ms: 0.0,
            pack_gpu_ms: 0.0,
            pack_wall_ms: 0.0,
            total_gpu_ms: 0.0,
            total_wall_ms: 0.0,
            src_bytes: src.len(),
            num_tokens,
            num_fns,
            total_insns: total_insns as usize,
        },
    })
}

/// Compile with official `rustc`, execute, and compare bit-for-bit against ErisRustCompiler's
/// VM, Native ARM64 `MAP_JIT`, AND Standalone Zero-Linker Mach-O Executable!
pub(crate) fn verify_example_against_rustc(rel_path: &str, bin_name: &str) {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let src_path = root.join(rel_path);
    let out_dir = root.join("target/debug/gauntlet_bins");
    fs::create_dir_all(&out_dir).unwrap();

    // 1. Official `rustc` reference build & run
    let rustc_bin = out_dir.join(format!("{}_rustc", bin_name));
    let _ = fs::remove_file(&rustc_bin);
    let rustc_compile = Command::new("/opt/homebrew/opt/rustup/bin/rustc")
        .args(["-A", "warnings", "--edition", "2024"])
        .arg(&src_path)
        .arg("-o")
        .arg(&rustc_bin)
        .output()
        .expect("failed to invoke rustc");
    assert!(
        rustc_compile.status.success(),
        "Official rustc rejected example '{}':\n{}",
        rel_path,
        String::from_utf8_lossy(&rustc_compile.stderr)
    );
    let rustc_run = Command::new(&rustc_bin).output().expect("failed to run rustc binary");
    assert!(rustc_run.status.success(), "rustc binary failed on '{}'", rel_path);
    let expected_stdout = String::from_utf8_lossy(&rustc_run.stdout).into_owned();
    let _ = fs::remove_file(&rustc_bin);

    // 2. Full ErisRustCompiler pipeline (verbatim frontend.metal + MIR Optimizer + ARM64 + Mach-O)
    let raw_prog = compile_full_verbatim_pipeline(&src_path, true)
        .unwrap_or_else(|e| panic!("ErisRustCompiler failed on '{}':\n{}", rel_path, e));
    let prog = erisrustcompiler::opt::optimize_cpu_reference(&raw_prog);

    // 2b. Assert 100% bit-for-bit parity between VERBATIM `opt.metal` shader and `opt::optimize_cpu_reference`
    {
        let lib = load_fe_shader_lib();
        let num_fns = raw_prog.functions.len();
        let mut order: Vec<usize> = (0..num_fns).collect();
        order.sort_by_key(|&i| raw_prog.functions[i].pc);
        let metas: Vec<OptFnMeta> = order
            .iter()
            .map(|&idx| {
                let f = &raw_prog.functions[idx];
                OptFnMeta { old_pc: f.pc, old_len: f.code_len, param_count: f.param_count, old_max_regs: f.max_regs }
            })
            .collect();
        let run_opt_round = |in_code: &[u64], in_metas: &[OptFnMeta]| -> (Vec<u64>, Vec<u32>, Vec<u32>, Vec<u32>) {
            let sh_cap = (prog.code.len().max(in_code.len()) * 2 + 512).max(1);
            let mut out_code = vec![0u64; sh_cap];
            let mut out_lens = vec![0u32; num_fns.max(1)];
            let mut out_max_regs = vec![0u32; num_fns.max(1)];
            let mut out_pcs = vec![0u32; num_fns.max(1)];
            let mut out_total = 0u32;
            unsafe {
                (lib.opt_run)(
                    in_code.as_ptr(),
                    in_code.len() as u32,
                    in_metas.as_ptr(),
                    num_fns as u32,
                    out_code.as_mut_ptr(),
                    sh_cap as u32,
                    out_lens.as_mut_ptr(),
                    out_max_regs.as_mut_ptr(),
                    out_pcs.as_mut_ptr(),
                    &mut out_total,
                );
            }
            out_code.truncate(out_total as usize);
            (out_code, out_lens, out_max_regs, out_pcs)
        };
        let (mut sh_code, mut sh_lens, mut sh_max_regs, mut sh_pcs) = run_opt_round(&raw_prog.code, &metas);
        for _round in 1..4 {
            let cur_metas: Vec<OptFnMeta> = (0..num_fns)
                .map(|rank| OptFnMeta {
                    old_pc: sh_pcs[rank],
                    old_len: sh_lens[rank],
                    param_count: metas[rank].param_count,
                    old_max_regs: sh_max_regs[rank],
                })
                .collect();
            if !erisrustcompiler::opt::has_inlineable_leaf_call(&sh_code, &cur_metas) {
                break;
            }
            (sh_code, sh_lens, sh_max_regs, sh_pcs) = run_opt_round(&sh_code, &cur_metas);
        }
        assert_eq!(
            sh_code, prog.code,
            "VERBATIM opt.metal bytecode diverged from opt::optimize_cpu_reference on '{}'",
            rel_path
        );
        for (rank, &orig_idx) in order.iter().enumerate() {
            let f = &prog.functions[orig_idx];
            assert_eq!(sh_pcs[rank], f.pc, "opt.metal pc mismatch on '{}' fn '{}'", rel_path, f.name);
            assert_eq!(sh_lens[rank], f.code_len, "opt.metal len mismatch on '{}' fn '{}'", rel_path, f.name);
            assert_eq!(sh_max_regs[rank], f.max_regs, "opt.metal max_regs mismatch on '{}' fn '{}'", rel_path, f.name);
        }
    }

    // 3. Verify BOTH unoptimized & optimized VM output == rustc output
    let (raw_vm_ret, raw_vm_out) = vm::execute_with_io(&raw_prog, "main", &[])
        .unwrap_or_else(|e| panic!("Unopt VM failed on '{}': {}\n{}", rel_path, e, vm::disassemble(&raw_prog)));
    assert_eq!(raw_vm_ret, 0, "Unopt VM exit code mismatch on '{}'", rel_path);
    assert_eq!(raw_vm_out, expected_stdout, "Unopt VM stdout != rustc stdout on '{}'", rel_path);

    let (vm_ret, vm_out) = vm::execute_with_io(&prog, "main", &[])
        .unwrap_or_else(|e| panic!("Opt VM failed on '{}': {}\n{}", rel_path, e, vm::disassemble(&prog)));
    assert_eq!(vm_ret, 0, "Opt VM exit code mismatch on '{}'", rel_path);
    assert_eq!(vm_out, expected_stdout, "Opt VM stdout != rustc stdout on '{}'", rel_path);

    // 4. Lower MIR -> Native Apple Silicon ARM64 machine code
    let arm_bin = Arm64Backend::compile_cpu_reference(&prog)
        .unwrap_or_else(|e| panic!("ARM64 backend failed on '{}': {}", rel_path, e));

    // 4b. Assert 100% bit-for-bit parity between VERBATIM `arm64.metal` shader and `Arm64Backend::compile_cpu_reference`
    {
        let lib = load_fe_shader_lib();
        let fn_metas = build_fn_metas(&prog).unwrap();
        let total_insns = prog.code.len();
        let mut counts = vec![0u32; total_insns.max(1)];
        unsafe {
            (lib.arm64_measure)(
                prog.code.as_ptr(),
                fn_metas.as_ptr(),
                counts.as_mut_ptr(),
                fn_metas.len() as u32,
                total_insns as u32,
            );
        }
        let (offsets, total_words) = exclusive_scan(&counts[..total_insns]);
        let mut sh_words = vec![0u32; (total_words as usize).max(1)];
        unsafe {
            (lib.arm64_emit)(
                prog.code.as_ptr(),
                fn_metas.as_ptr(),
                offsets.as_ptr(),
                sh_words.as_mut_ptr(),
                fn_metas.len() as u32,
                total_insns as u32,
                total_words,
            );
        }
        sh_words.truncate(total_words as usize);
        assert_eq!(
            sh_words, arm_bin.words,
            "VERBATIM arm64.metal machine words diverged from Arm64Backend::compile_cpu_reference on '{}'",
            rel_path
        );
    }

    // 5. Emit & execute Standalone Zero-Linker Mach-O Executable
    let eris_bin = out_dir.join(format!("{}_eris", bin_name));
    macho::emit_macho_executable(&arm_bin, "main", &eris_bin)
        .unwrap_or_else(|e| panic!("Mach-O emission failed on '{}': {}", rel_path, e));
    let eris_run = Command::new(&eris_bin).output().expect("failed to run Eris Mach-O binary");
    let _ = fs::remove_file(&eris_bin);
    assert_eq!(
        eris_run.status.code(),
        Some(0),
        "Eris Mach-O binary failed on '{}': status={:?}, stderr={}",
        rel_path,
        eris_run.status,
        String::from_utf8_lossy(&eris_run.stderr)
    );
    let macho_stdout = String::from_utf8_lossy(&eris_run.stdout);
    assert_eq!(macho_stdout, expected_stdout, "Mach-O stdout != rustc stdout on '{}'", rel_path);

    // 6. Verify Native ARM64 `MAP_JIT` output == rustc output
    let jit = arm_bin.into_jit().unwrap();
    let (jit_ret, jit_out) = jit.call_with_io("main", &[]).unwrap();
    assert_eq!(jit_ret, 0, "MAP_JIT exit code mismatch on '{}'", rel_path);
    assert_eq!(jit_out, expected_stdout, "MAP_JIT stdout != rustc stdout on '{}'", rel_path);
}
