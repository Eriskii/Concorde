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

use std::collections::HashMap;
use std::ffi::{CStr, CString, c_void};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;

use erisrustcompiler::arm64::{Arm64Backend, Arm64FnMeta, build_fn_metas};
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

// =============================================================================
// Verbatim C++17 Host Shim for `src/shaders/common.metal` + `frontend.metal`
// =============================================================================

const SHIM_CPP_PREFIX: &str = r#"
#include <atomic>
#include <cstdint>
#include <cstring>
#include <algorithm>
#include <vector>

using uint = uint32_t;
using ushort = uint16_t;
using uchar = uint8_t;
using ulong = uint64_t;
using atomic_uint = std::atomic<uint32_t>;

#define memory_order_relaxed std::memory_order_relaxed
#define device
#define thread
#define constant const
#define kernel
#define __METAL_EMU__ 1

template<typename T, typename U>
inline T as_type(U x) {
    static_assert(sizeof(T) == sizeof(U), "as_type size mismatch");
    T r;
    std::memcpy(&r, &x, sizeof(T));
    return r;
}

inline bool atomic_compare_exchange_weak_explicit(
    atomic_uint* obj, uint* expected, uint desired,
    std::memory_order succ, std::memory_order fail
) {
    return obj->compare_exchange_weak(*expected, desired, succ, fail);
}

using std::min;
using std::max;
"#;

const SHIM_CPP_EXPORTS: &str = r#"
extern "C" {

void shim_fe_stage_a0(
    const Token* tokens, uint num_tokens,
    uint* brace_depth,
    uint* struct_flags, uint* enum_flags, uint* const_flags,
    uint* impl_flags, uint* fn_flags, uint* trait_flags
) {
    std::vector<uint> deltas(num_tokens, 0u);
    for (uint i = 0; i < num_tokens; i++) fe_brace_depth_deltas(tokens, deltas.data(), num_tokens, i);
    uint acc = 0;
    for (uint i = 0; i < num_tokens; i++) { brace_depth[i] = acc; acc += deltas[i]; }
    for (uint i = 0; i < num_tokens; i++) {
        fe_mark_items(tokens, brace_depth, struct_flags, enum_flags, const_flags, impl_flags, fn_flags, trait_flags, num_tokens, i);
    }
}

void shim_fe_stage_a123(
    const Token* tokens, const uint* tok_hi32, const uint* brace_depth,
    const uint* struct_starts, const uint* enum_starts, const uint* const_starts,
    const uint* impl_starts, const uint* trait_starts,
    StructDef* structs, FieldDef* fields,
    uint* struct_sym_h, uint* struct_sym_id,
    EnumDef* enums, VariantDef* variants,
    uint* enum_sym_h, uint* enum_sym_id,
    uint* var_sym_h, uint* var_sym_id,
    ConstDef* consts, uint* const_sym_h, uint* const_sym_id,
    TraitDef* traits, uint* trait_sym_h, uint* trait_sym_id,
    ImplHeader* impls,
    const FeParams* params
) {
    const FeParams& P = *params;
    for (uint i = 0; i < P.num_structs; i++)
        fe_register_structs(tokens, brace_depth, struct_starts, structs, (atomic_uint*)struct_sym_h, struct_sym_id, P, i);
    for (uint i = 0; i < P.num_enums; i++)
        fe_register_enums(tokens, brace_depth, enum_starts, enums, (atomic_uint*)enum_sym_h, enum_sym_id, P, i);
    for (uint i = 0; i < P.num_traits; i++)
        fe_register_traits(tokens, brace_depth, trait_starts, traits, (atomic_uint*)trait_sym_h, trait_sym_id, P, i);
    for (uint i = 0; i < P.num_consts; i++)
        fe_extract_consts(tokens, tok_hi32, const_starts, consts, (atomic_uint*)const_sym_h, const_sym_id, P, i);
    for (uint i = 0; i < P.num_structs; i++)
        fe_extract_structs(tokens, structs, fields, struct_sym_h, struct_sym_id, enum_sym_h, enum_sym_id, consts, const_sym_h, const_sym_id, P, i);
    for (uint i = 0; i < P.num_enums; i++)
        fe_extract_enums(tokens, enums, variants, struct_sym_h, struct_sym_id, enum_sym_h, enum_sym_id, (atomic_uint*)var_sym_h, var_sym_id, consts, const_sym_h, const_sym_id, P, i);
    for (uint i = 0; i < P.num_impls; i++)
        fe_extract_impls(tokens, brace_depth, impl_starts, impls, struct_sym_h, struct_sym_id, enum_sym_h, enum_sym_id, trait_sym_h, trait_sym_id, P, i);
    uint lt = max(P.num_structs, P.num_enums);
    for (uint pass = 0; pass < 4; pass++)
        for (uint i = 0; i < lt; i++)
            fe_finalize_layouts(structs, fields, enums, variants, P, i);
}

void shim_fe_stage_a4_fns(
    const Token* tokens, const uint* brace_depth,
    const uint* fn_starts, const ImplHeader* impls,
    const StructDef* structs, const EnumDef* enums,
    const uint* struct_sym_h, const uint* struct_sym_id,
    const uint* enum_sym_h, const uint* enum_sym_id,
    const ConstDef* consts, const uint* const_sym_h, const uint* const_sym_id,
    FeFnHeader* fn_headers, TypeDesc* fn_param_tys, MethodInfo* methods,
    uint* scratch_caps, uint* fn_sym_h, uint* fn_sym_id,
    const uint* forced_impls, const FeParams* params
) {
    const FeParams& P = *params;
    for (uint i = 0; i < P.num_fns; i++) {
        fe_extract_fns(
            tokens, brace_depth, fn_starts, impls, structs, enums,
            struct_sym_h, struct_sym_id, enum_sym_h, enum_sym_id,
            consts, const_sym_h, const_sym_id,
            fn_headers, fn_param_tys, methods, scratch_caps,
            (atomic_uint*)fn_sym_h, fn_sym_id, forced_impls, P, i
        );
    }
}

void shim_fe_stage_bc(
    const Token* tokens, const uint* tok_hi32,
    const FeFnHeader* fn_headers, const TypeDesc* fn_param_tys,
    const uint* scratch_offsets,
    const uint* fn_sym_h, const uint* fn_sym_id,
    const StructDef* structs, const FieldDef* fields,
    const uint* struct_sym_h, const uint* struct_sym_id,
    const EnumDef* enums, const VariantDef* variants,
    const uint* enum_sym_h, const uint* enum_sym_id,
    const uint* var_sym_h, const uint* var_sym_id,
    const ConstDef* consts, const uint* const_sym_h, const uint* const_sym_id,
    const ImplHeader* impls,
    ulong* scratch_code, FnCompileResult* results,
    const uint* tok_rodata_off, const uint* tok_rodata_len,
    const FeParams* params
) {
    const FeParams& P = *params;
    for (uint i = 0; i < P.num_fns; i++) {
        fe_compile_functions(
            tokens, tok_hi32, fn_headers, fn_param_tys, scratch_offsets,
            fn_sym_h, fn_sym_id, structs, fields, struct_sym_h, struct_sym_id,
            enums, variants, enum_sym_h, enum_sym_id, var_sym_h, var_sym_id,
            consts, const_sym_h, const_sym_id, impls,
            scratch_code, results, tok_rodata_off, tok_rodata_len, P, i
        );
    }
}

void shim_fe_pack(
    const uint* fn_code_offsets, const uint* scratch_offsets,
    const ulong* scratch_code, ulong* final_code,
    uint num_fns, uint total_insns
) {
    for (uint i = 0; i < total_insns; i++) {
        fe_pack_and_relocate(fn_code_offsets, scratch_offsets, scratch_code, final_code, num_fns, total_insns, i);
    }
}

void shim_opt_run(
    const ulong* in_code, uint total_in,
    const OptFnMeta* fn_metas, uint num_fns,
    ulong* out_code, uint out_cap, uint* out_lens, uint* out_max_regs, uint* out_pcs,
    uint* out_total_len
) {
    (void)total_in;
    std::vector<uint> exp_lens(num_fns > 0 ? num_fns : 1, 0u);
    std::vector<uint> exp_caps(num_fns > 0 ? num_fns : 1, 0u);
    for (uint fid = 0; fid < num_fns; fid++) {
        opt_measure_inline(in_code, fn_metas, exp_lens.data(), exp_caps.data(), num_fns, fid);
    }
    std::vector<uint> exp_pcs(num_fns > 0 ? num_fns : 1, 0u);
    uint exp_acc = 0u;
    for (uint fid = 0; fid < num_fns; fid++) {
        exp_pcs[fid] = exp_acc;
        exp_acc += exp_caps[fid];
    }
    std::vector<ulong> exp_code(exp_acc > 0 ? exp_acc : 1, 0UL);
    std::vector<OptFnMeta> exp_metas(num_fns > 0 ? num_fns : 1);
    for (uint fid = 0; fid < num_fns; fid++) {
        opt_expand_inline(in_code, fn_metas, exp_lens.data(), exp_pcs.data(), exp_code.data(), exp_metas.data(), num_fns, fid);
    }
    std::vector<ulong> scratch(exp_acc > 0 ? exp_acc : 1, 0UL);
    for (uint fid = 0; fid < num_fns; fid++) {
        opt_optimize_functions(exp_code.data(), exp_metas.data(), scratch.data(), out_lens, out_max_regs, num_fns, fid);
    }
    uint acc = 0u;
    for (uint fid = 0; fid < num_fns; fid++) {
        out_pcs[fid] = acc;
        acc += out_lens[fid];
    }
    *out_total_len = acc;
    if (acc <= out_cap) {
        for (uint fid = 0; fid < num_fns; fid++) {
            opt_pack_and_patch_calls(scratch.data(), exp_metas.data(), out_lens, out_pcs, out_code, num_fns, fid);
        }
    }
}

void shim_arm64_measure(
    const ulong* mir_code, const Arm64FnMeta* fn_metas,
    uint* arm64_counts, uint num_fns, uint total_insns
) {
    for (uint gid = 0; gid < total_insns; gid++) {
        arm64_measure_insns(mir_code, fn_metas, arm64_counts, num_fns, total_insns, gid);
    }
}

void shim_arm64_emit(
    const ulong* mir_code, const Arm64FnMeta* fn_metas,
    const uint* arm64_offsets, uint* arm64_words,
    uint num_fns, uint total_insns, uint total_arm64_words
) {
    for (uint gid = 0; gid < total_insns; gid++) {
        arm64_emit_code(mir_code, fn_metas, arm64_offsets, arm64_words, num_fns, total_insns, total_arm64_words, gid);
    }
}

} // extern "C"
"#;

type FnStageA0 =
    unsafe extern "C" fn(*const Token, u32, *mut u32, *mut u32, *mut u32, *mut u32, *mut u32, *mut u32, *mut u32);
type FnStageA123 = unsafe extern "C" fn(
    *const Token,
    *const u32,
    *const u32,
    *const u32,
    *const u32,
    *const u32,
    *const u32,
    *const u32,
    *mut StructDef,
    *mut FieldDef,
    *mut u32,
    *mut u32,
    *mut EnumDef,
    *mut VariantDef,
    *mut u32,
    *mut u32,
    *mut u32,
    *mut u32,
    *mut ConstDef,
    *mut u32,
    *mut u32,
    *mut TraitDef,
    *mut u32,
    *mut u32,
    *mut ImplHeader,
    *const FeParams,
);
type FnStageA4 = unsafe extern "C" fn(
    *const Token,
    *const u32,
    *const u32,
    *const ImplHeader,
    *const StructDef,
    *const EnumDef,
    *const u32,
    *const u32,
    *const u32,
    *const u32,
    *const ConstDef,
    *const u32,
    *const u32,
    *mut FeFnHeader,
    *mut TypeDesc,
    *mut MethodInfo,
    *mut u32,
    *mut u32,
    *mut u32,
    *const u32,
    *const FeParams,
);
type FnStageBC = unsafe extern "C" fn(
    *const Token,
    *const u32,
    *const FeFnHeader,
    *const TypeDesc,
    *const u32,
    *const u32,
    *const u32,
    *const StructDef,
    *const FieldDef,
    *const u32,
    *const u32,
    *const EnumDef,
    *const VariantDef,
    *const u32,
    *const u32,
    *const u32,
    *const u32,
    *const ConstDef,
    *const u32,
    *const u32,
    *const ImplHeader,
    *mut u64,
    *mut FnCompileResult,
    *const u32,
    *const u32,
    *const FeParams,
);
type FnPack = unsafe extern "C" fn(*const u32, *const u32, *const u64, *mut u64, u32, u32);
type FnOptRun =
    unsafe extern "C" fn(*const u64, u32, *const OptFnMeta, u32, *mut u64, u32, *mut u32, *mut u32, *mut u32, *mut u32);
type FnArm64Measure = unsafe extern "C" fn(*const u64, *const Arm64FnMeta, *mut u32, u32, u32);
type FnArm64Emit = unsafe extern "C" fn(*const u64, *const Arm64FnMeta, *const u32, *mut u32, u32, u32, u32);

struct FeShaderLib {
    _handle: *mut c_void,
    a0: FnStageA0,
    a123: FnStageA123,
    a4: FnStageA4,
    bc: FnStageBC,
    pack: FnPack,
    opt_run: FnOptRun,
    arm64_measure: FnArm64Measure,
    arm64_emit: FnArm64Emit,
}

unsafe impl Send for FeShaderLib {}
unsafe impl Sync for FeShaderLib {}

fn strip_metal_attrs(src: &str) -> String {
    let mut out = String::with_capacity(src.len());
    let bytes = src.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if i + 22 <= bytes.len() && &bytes[i..i + 22] == b"#include <metal_stdlib" {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if i + 21 <= bytes.len() && &bytes[i..i + 21] == b"using namespace metal" {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if i + 2 <= bytes.len() && bytes[i] == b'[' && bytes[i + 1] == b'[' {
            let mut j = i + 2;
            while j + 1 < bytes.len() && !(bytes[j] == b']' && bytes[j + 1] == b']') {
                j += 1;
            }
            if j + 1 < bytes.len() {
                i = j + 2;
                continue;
            }
        }
        out.push(bytes[i] as char);
        i += 1;
    }
    out
}

fn load_fe_shader_lib() -> &'static FeShaderLib {
    static LIB: OnceLock<FeShaderLib> = OnceLock::new();
    LIB.get_or_init(|| {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let common_path = root.join("src/shaders/common.metal");
        let fe_path = root.join("src/shaders/frontend.metal");
        let opt_path = root.join("src/shaders/opt.metal");
        let arm64_path = root.join("src/shaders/arm64.metal");
        let out_dir = root.join("target/debug/gauntlet_cache");
        fs::create_dir_all(&out_dir).unwrap();

        let cpp_path = out_dir.join("fe_shader_emu.cpp");
        let dylib_path = out_dir.join("libfe_shader_emu.dylib");

        let common_src = strip_metal_attrs(&fs::read_to_string(&common_path).unwrap());
        let fe_src = strip_metal_attrs(&fs::read_to_string(&fe_path).unwrap());
        let opt_src = strip_metal_attrs(&fs::read_to_string(&opt_path).unwrap());
        let arm64_src = strip_metal_attrs(&fs::read_to_string(&arm64_path).unwrap());

        let mut full_cpp =
            String::with_capacity(common_src.len() + fe_src.len() + opt_src.len() + arm64_src.len() + 16384);
        full_cpp.push_str(SHIM_CPP_PREFIX);
        full_cpp.push_str(&common_src);
        full_cpp.push('\n');
        full_cpp.push_str(&fe_src);
        full_cpp.push('\n');
        full_cpp.push_str(&opt_src);
        full_cpp.push('\n');
        full_cpp.push_str(&arm64_src);
        full_cpp.push('\n');
        full_cpp.push_str(SHIM_CPP_EXPORTS);

        let need_rebuild = match fs::read_to_string(&cpp_path) {
            Ok(prev) => prev != full_cpp || !dylib_path.exists(),
            Err(_) => true,
        };
        if need_rebuild {
            fs::write(&cpp_path, &full_cpp).unwrap();
            let _ = fs::remove_file(&dylib_path);
            let res = Command::new("clang++")
                .args([
                    "-std=c++17",
                    "-O2",
                    "-shared",
                    "-fPIC",
                    "-Wall",
                    "-Wextra",
                    "-Wno-unused-function",
                    "-Wno-unused-parameter",
                ])
                .arg(&cpp_path)
                .arg("-o")
                .arg(&dylib_path)
                .output()
                .expect("failed to invoke clang++");
            assert!(
                res.status.success(),
                "clang++ failed compiling verbatim frontend.metal:\n{}",
                String::from_utf8_lossy(&res.stderr)
            );
        }

        let c_path = CString::new(dylib_path.to_str().unwrap()).unwrap();
        let handle = unsafe { libc::dlopen(c_path.as_ptr(), libc::RTLD_NOW) };
        assert!(!handle.is_null(), "dlopen failed: {:?}", unsafe { CStr::from_ptr(libc::dlerror()) });

        unsafe fn sym<T>(h: *mut c_void, name: &str) -> T {
            let cs = CString::new(name).unwrap();
            let p = unsafe { libc::dlsym(h, cs.as_ptr()) };
            assert!(!p.is_null(), "missing symbol {}", name);
            unsafe { std::mem::transmute_copy(&p) }
        }

        unsafe {
            FeShaderLib {
                _handle: handle,
                a0: sym(handle, "shim_fe_stage_a0"),
                a123: sym(handle, "shim_fe_stage_a123"),
                a4: sym(handle, "shim_fe_stage_a4_fns"),
                bc: sym(handle, "shim_fe_stage_bc"),
                pack: sym(handle, "shim_fe_pack"),
                opt_run: sym(handle, "shim_opt_run"),
                arm64_measure: sym(handle, "shim_arm64_measure"),
                arm64_emit: sym(handle, "shim_arm64_emit"),
            }
        }
    })
}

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
fn compile_full_verbatim_pipeline(entry_rs: &Path, run_borrowck: bool) -> Result<CompiledProgram, String> {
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
                let et = tokens[r.error_tok as usize];
                format!("tok#{} {:?} (kind={})", r.error_tok, slice_str(src, et.offset, et.len), et.kind)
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
fn verify_example_against_rustc(rel_path: &str, bin_name: &str) {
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
        let sh_cap = (prog.code.len().max(raw_prog.code.len()) + 256).max(1);
        let mut sh_code = vec![0u64; sh_cap];
        let mut sh_lens = vec![0u32; num_fns.max(1)];
        let mut sh_max_regs = vec![0u32; num_fns.max(1)];
        let mut sh_pcs = vec![0u32; num_fns.max(1)];
        let mut sh_total = 0u32;
        unsafe {
            (lib.opt_run)(
                raw_prog.code.as_ptr(),
                raw_prog.code.len() as u32,
                metas.as_ptr(),
                num_fns as u32,
                sh_code.as_mut_ptr(),
                sh_cap as u32,
                sh_lens.as_mut_ptr(),
                sh_max_regs.as_mut_ptr(),
                sh_pcs.as_mut_ptr(),
                &mut sh_total,
            );
        }
        sh_code.truncate(sh_total as usize);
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

    // 1. Verify 24A promoted `[r0+0]` & `[r0+8]` in `slice_swap_and_sum` (leaving <= 2 OP_LOAD64s)
    //    AND 24B inverted its loop backedge (0 OP_JMP)!
    let f_sw = opt.functions.iter().find(|f| f.name == "slice_swap_and_sum").expect("missing slice_swap_and_sum");
    let sw_code = &opt.code[f_sw.pc as usize..(f_sw.pc + f_sw.code_len) as usize];
    let ld64_cnt = sw_code.iter().filter(|&&w| (w & 0xFF) as u8 == erisrustcompiler::bytecode::OP_LOAD64).count();
    assert_eq!(
        ld64_cnt,
        2,
        "expected 24A slice-header promotion to leave 2 LOAD64s in slice_swap_and_sum:\n{}",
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
#[ignore]
fn bench_native_runtime_vs_rustc() {
    use std::time::Instant;
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let full = root.join("examples/bench_compute.rs");
    let out_dir = root.join("target/debug/gauntlet_bins");
    fs::create_dir_all(&out_dir).unwrap();

    // 1. Compile with rustc -O0 and rustc -O2
    let rustc_o0 = out_dir.join("bench_compute_rustc_o0");
    let rustc_o2 = out_dir.join("bench_compute_rustc_o2");
    for (opt, bin) in [("-Copt-level=0", &rustc_o0), ("-Copt-level=2", &rustc_o2)] {
        let _ = fs::remove_file(bin);
        let st = Command::new("/opt/homebrew/opt/rustup/bin/rustc")
            .args(["-A", "warnings", "--edition", "2024", opt])
            .arg(&full)
            .arg("-o")
            .arg(bin)
            .output()
            .expect("rustc failed");
        assert!(st.status.success(), "rustc {} failed: {}", opt, String::from_utf8_lossy(&st.stderr));
    }

    // 2. Compile with ErisRustCompiler (+ MIR Optimizer) -> standalone Mach-O + MAP_JIT
    let raw_prog = compile_full_verbatim_pipeline(&full, true).expect("ErisRustCompiler failed");
    let prog = erisrustcompiler::opt::optimize_cpu_reference(&raw_prog);
    if std::env::var("ERIS_DUMP_MIR").is_ok() {
        println!("{}", vm::disassemble(&prog));
        for m in build_fn_metas(&prog).unwrap() {
            println!(
                "Arm64FnMeta pc={} len={} params={} fp_mask=0x{:x} max_regs={} flags=0x{:x}",
                m.pc,
                m.code_len,
                m.param_count & 0x1FF,
                m.param_count >> 9,
                m.max_regs & 0xFFFF,
                m.max_regs >> 16
            );
        }
    }
    let arm_bin = Arm64Backend::compile_cpu_reference(&prog).expect("ARM64 backend failed");
    let eris_words = arm_bin.words.len();
    let eris_bin = out_dir.join("bench_compute_eris");
    macho::emit_macho_executable(&arm_bin, "main", &eris_bin).expect("Mach-O emit failed");

    // 3. Time standalone executables (best of 3 runs)
    let time_bin = |bin: &Path| -> (f64, String) {
        let mut best = f64::MAX;
        let mut out_s = String::new();
        for _ in 0..3 {
            let t0 = Instant::now();
            let res = Command::new(bin).output().expect("exec failed");
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            assert!(res.status.success(), "binary {:?} failed", bin);
            if ms < best {
                best = ms;
            }
            out_s = String::from_utf8_lossy(&res.stdout).into_owned();
        }
        (best, out_s)
    };

    let (o0_ms, o0_out) = time_bin(&rustc_o0);
    let (o2_ms, o2_out) = time_bin(&rustc_o2);
    let (eris_ms, eris_out) = time_bin(&eris_bin);
    let _ = fs::remove_file(&rustc_o0);
    let _ = fs::remove_file(&rustc_o2);
    let _ = fs::remove_file(&eris_bin);
    assert_eq!(o0_out, o2_out);
    assert_eq!(eris_out, o2_out, "Eris output != rustc output!");

    // 4. Per-kernel MAP_JIT breakdown
    let jit = arm_bin.into_jit().unwrap();
    let time_fn = |name: &str, args: &[i64]| -> (f64, i64) {
        let mut best = f64::MAX;
        let mut ret = 0;
        for _ in 0..3 {
            let t0 = Instant::now();
            ret = jit.call(name, args).unwrap();
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            if ms < best {
                best = ms;
            }
        }
        (best, ret)
    };
    let (fib_ms, fib_r) = time_fn("fib", &[35]);
    let (sieve_ms, sieve_r) = time_fn("run_sieve", &[500]);
    let (qsort_ms, qsort_r) = time_fn("run_qsort", &[200]);
    let (sha_ms, sha_r) = time_fn("run_sha256_bench", &[2000]);

    println!("\n=== NATIVE ARM64 RUNTIME BENCHMARK ===");
    println!(
        "MIR insns: {} | ARM64 words: {} ({:.1} KB)",
        prog.code.len(),
        eris_words,
        (eris_words * 4) as f64 / 1024.0
    );
    println!("Output: {}", eris_out.trim());
    println!("  Standalone Mach-O (Eris): {:7.2} ms", eris_ms);
    println!("  Standalone rustc -O0:     {:7.2} ms  (Eris vs -O0: {:.2}x)", o0_ms, o0_ms / eris_ms);
    println!("  Standalone rustc -O2:     {:7.2} ms  (Eris vs -O2: {:.2}x)", o2_ms, eris_ms / o2_ms);
    println!(
        "  Per-kernel MAP_JIT: fib(35)={:.2}ms ({}) | sieve={:.2}ms ({}) | qsort={:.2}ms ({}) | sha256={:.2}ms ({})",
        fib_ms, fib_r, sieve_ms, sieve_r, qsort_ms, qsort_r, sha_ms, sha_r
    );
    println!(
        "  Unopt MIR: {} -> Opt MIR: {} ({:.1}% reduction)",
        raw_prog.code.len(),
        prog.code.len(),
        (1.0 - prog.code.len() as f64 / raw_prog.code.len() as f64) * 100.0
    );

    // 5. Floating-Point Showcase Benchmark (`examples/raytracer_mandelbrot.rs`) — Hardware FP `d`-register allocator!
    let fp_full = root.join("examples/raytracer_mandelbrot.rs");
    let fp_o0 = out_dir.join("raytracer_rustc_o0");
    let fp_o2 = out_dir.join("raytracer_rustc_o2");
    for (opt, bin) in [("-Copt-level=0", &fp_o0), ("-Copt-level=2", &fp_o2)] {
        let _ = fs::remove_file(bin);
        let st = Command::new("/opt/homebrew/opt/rustup/bin/rustc")
            .args(["-A", "warnings", "--edition", "2024", opt])
            .arg(&fp_full)
            .arg("-o")
            .arg(bin)
            .output()
            .expect("rustc fp failed");
        assert!(st.status.success(), "rustc {} fp failed: {}", opt, String::from_utf8_lossy(&st.stderr));
    }
    let fp_raw = compile_full_verbatim_pipeline(&fp_full, true).expect("Eris fp failed");
    let fp_prog = erisrustcompiler::opt::optimize_cpu_reference(&fp_raw);
    let fp_metas = build_fn_metas(&fp_prog).unwrap();
    let fp_dregs: u32 = fp_metas.iter().map(|m| (m.param_count >> 9).count_ones()).sum();
    let fp_arm = Arm64Backend::compile_cpu_reference(&fp_prog).expect("ARM64 fp failed");
    let fp_words = fp_arm.words.len();
    let fp_eris = out_dir.join("raytracer_eris");
    macho::emit_macho_executable(&fp_arm, "main", &fp_eris).expect("Mach-O fp emit failed");
    let (fp_o0_ms, fp_o0_out) = time_bin(&fp_o0);
    let (fp_o2_ms, fp_o2_out) = time_bin(&fp_o2);
    let (fp_eris_ms, fp_eris_out) = time_bin(&fp_eris);
    let _ = fs::remove_file(&fp_o0);
    let _ = fs::remove_file(&fp_o2);
    let _ = fs::remove_file(&fp_eris);
    assert_eq!(fp_o0_out, fp_o2_out);
    assert_eq!(fp_eris_out, fp_o2_out, "Eris FP output != rustc output!");
    println!("\n=== FLOATING-POINT BENCHMARK (raytracer_mandelbrot.rs) ===");
    println!(
        "MIR insns: {} -> {} | ARM64 words: {} ({:.1} KB) | Promoted FP d-regs: {}",
        fp_raw.code.len(),
        fp_prog.code.len(),
        fp_words,
        (fp_words * 4) as f64 / 1024.0,
        fp_dregs
    );
    println!("  Standalone Mach-O (Eris): {:7.2} ms", fp_eris_ms);
    println!("  Standalone rustc -O0:     {:7.2} ms  (Eris vs -O0: {:.2}x)", fp_o0_ms, fp_o0_ms / fp_eris_ms);
    println!("  Standalone rustc -O2:     {:7.2} ms  (Eris vs -O2: {:.2}x)", fp_o2_ms, fp_eris_ms / fp_o2_ms);
}
