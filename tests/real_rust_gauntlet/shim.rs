//! Verbatim C++17 host shim compiling `common.metal`, `frontend/*.metal`, `opt/*.metal`, and `arm64/*.metal`.

use std::ffi::{CStr, CString, c_void};
use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::OnceLock;

use erisrustcompiler::SHADER_COMMON;
use erisrustcompiler::arm64::{Arm64FnMeta, SHADER_ARM64};
use erisrustcompiler::bytecode::{FnCompileResult, Token};
use erisrustcompiler::frontend::SHADER_FRONTEND;
use erisrustcompiler::ir::{
    ConstDef, EnumDef, FeFnHeader, FeParams, FieldDef, ImplHeader, MethodInfo, StructDef, TraitDef, TypeDesc,
    VariantDef,
};
use erisrustcompiler::opt::OPT_SHADER_SRC as SHADER_OPT;
use erisrustcompiler::opt::OptFnMeta;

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

pub(crate) struct FeShaderLib {
    _handle: *mut c_void,
    pub(crate) a0: FnStageA0,
    pub(crate) a123: FnStageA123,
    pub(crate) a4: FnStageA4,
    pub(crate) bc: FnStageBC,
    pub(crate) pack: FnPack,
    pub(crate) opt_run: FnOptRun,
    pub(crate) arm64_measure: FnArm64Measure,
    pub(crate) arm64_emit: FnArm64Emit,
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

pub(crate) fn load_fe_shader_lib() -> &'static FeShaderLib {
    static LIB: OnceLock<FeShaderLib> = OnceLock::new();
    LIB.get_or_init(|| {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let out_dir = root.join("target/debug/gauntlet_cache");
        fs::create_dir_all(&out_dir).unwrap();

        let cpp_path = out_dir.join("fe_shader_emu.cpp");
        let dylib_path = out_dir.join("libfe_shader_emu.dylib");

        let common_src = strip_metal_attrs(SHADER_COMMON);
        let fe_src = strip_metal_attrs(SHADER_FRONTEND);
        let opt_src = strip_metal_attrs(SHADER_OPT);
        let arm64_src = strip_metal_attrs(SHADER_ARM64);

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
