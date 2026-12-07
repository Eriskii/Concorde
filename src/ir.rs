//! Flat GPU IR, type system, struct/enum layouts, and parallel Union-Find schema (Track 1).
//!
//! Every `#[repr(C)]` struct and constant here mirrors `src/shaders/frontend.metal` 1:1.

#![allow(dead_code)]

use std::collections::HashMap;

use crate::compiler::{CompileTimings, CompiledFn, CompiledProgram};

// --- Fixed GPU Table Capacities (must match shaders/frontend.metal) ---

pub const FE_MAX_STRUCT_FIELDS: usize = 16;
pub const FE_MAX_ENUM_VARIANTS: usize = 16;
pub const FE_MAX_VARIANT_FIELDS: usize = 4;
pub const FE_MAX_FN_PARAMS: usize = 16;

// --- Type Kind Constants (mirrors frontend.metal) ---

pub const TY_UNKNOWN: u32 = 0;
pub const TY_I64: u32 = 1;
pub const TY_U64: u32 = 2;
pub const TY_I32: u32 = 3;
pub const TY_U32: u32 = 4;
pub const TY_BOOL: u32 = 5;
pub const TY_UNIT: u32 = 6;
pub const TY_STRUCT: u32 = 7;
pub const TY_ENUM: u32 = 8;
pub const TY_ARRAY: u32 = 9;
pub const TY_REF: u32 = 10;

/// Set on `TypeDesc::flags` when an integer literal hasn't yet unified to a specific int width.
pub const TY_FLAG_UNTYPED_INT: u32 = 1 << 24;
/// Set on `TypeDesc::flags` for mutable references (`&mut T`).
pub const TY_FLAG_REF_MUT: u32 = 1 << 16;

// --- Function Header Flags ---

pub const FN_FLAG_IS_METHOD: u32 = 1 << 0;
pub const FN_FLAG_HAS_SELF: u32 = 1 << 1;
pub const FN_FLAG_HAS_SRET: u32 = 1 << 2;

// --- Top-Level / Impl Item Kind Constants ---

pub const ITEM_NONE: u32 = 0;
pub const ITEM_FN: u32 = 1;
pub const ITEM_STRUCT: u32 = 2;
pub const ITEM_ENUM: u32 = 3;
pub const ITEM_IMPL: u32 = 4;
pub const ITEM_CONST: u32 = 5;
pub const ITEM_METHOD: u32 = 6;

// --- Compile-Time FNV-1a Hashes for Primitive Types & Special Identifiers ---

pub const fn fnv1a_32_const(bytes: &[u8]) -> u32 {
    let mut h: u32 = 2166136261;
    let mut i = 0;
    while i < bytes.len() {
        h ^= bytes[i] as u32;
        h = h.wrapping_mul(16777619);
        i += 1;
    }
    if h == 0 { 1 } else { h }
}

pub const FE_HASH_I64: u32 = 0xc69b_2266;
pub const FE_HASH_U64: u32 = 0x79fa_e712;
pub const FE_HASH_I32: u32 = 0xcaa7_f4a5;
pub const FE_HASH_U32: u32 = 0x05f3_74b1;
pub const FE_HASH_ISIZE: u32 = 0x298e_017d;
pub const FE_HASH_USIZE: u32 = 0x6b9c_7a61;
pub const FE_HASH_BOOL: u32 = 0xc894_953d;
pub const FE_HASH_UNDERSCORE: u32 = 0xda0c_196e;
pub const FE_HASH_SELF: u32 = 0x645b_a277;
pub const FE_HASH_SELF_TY: u32 = 0xe489_8197;
pub const FE_HASH_LEN: u32 = 0x366a_db0c;

/// High-level Rust enum view of `TypeDesc` for host-side inspection and testing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TypeKind {
    Unknown,
    I64,
    U64,
    I32,
    U32,
    Bool,
    Unit,
    Struct(u32),
    Enum(u32),
    Array { elem_kind: u32, elem_id: u32, len: u32 },
    Ref { inner_kind: u32, inner_id: u32, array_len: u32, elem_kind: u32, is_mut: bool },
}

/// High-level Rust enum view of `ItemHeader::kind`.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ItemKind {
    None = ITEM_NONE,
    Fn = ITEM_FN,
    Struct = ITEM_STRUCT,
    Enum = ITEM_ENUM,
    Impl = ITEM_IMPL,
    Const = ITEM_CONST,
    Method = ITEM_METHOD,
}

/// Flat 16-byte GPU type descriptor supporting primitives, structs, enums, fixed arrays `[T; N]`,
/// and references `&T` / `&mut T` (including `&[T; N]`, `&mut [Struct; N]`, `&mut Struct`).
///
/// Encoding:
/// - Primitives / Unknown: `kind = TY_*`, `id = 0`, `len = 0`, `flags = 0` (or `TY_FLAG_UNTYPED_INT`).
/// - Struct / Enum:        `kind = TY_STRUCT | TY_ENUM`, `id = struct_id | enum_id`, `len = 0`, `flags = 0`.
/// - Array `[T; N]`:       `kind = TY_ARRAY`, `id = elem_id`, `len = N`, `flags = elem_kind & 0xFF`.
/// - Ref `&[mut] T`:       `kind = TY_REF`, `id = inner_id (or array elem_id)`, `len = array_len`,
///                         `flags = (is_mut ? TY_FLAG_REF_MUT : 0) | (inner_kind & 0xFF) | ((elem_kind & 0xFF) << 8)`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TypeDesc {
    pub kind: u32,
    pub id: u32,
    pub len: u32,
    pub flags: u32,
}

impl TypeDesc {
    pub const UNKNOWN: Self = Self { kind: TY_UNKNOWN, id: 0, len: 0, flags: 0 };
    pub const I64: Self = Self { kind: TY_I64, id: 0, len: 0, flags: 0 };
    pub const U64: Self = Self { kind: TY_U64, id: 0, len: 0, flags: 0 };
    pub const I32: Self = Self { kind: TY_I32, id: 0, len: 0, flags: 0 };
    pub const U32: Self = Self { kind: TY_U32, id: 0, len: 0, flags: 0 };
    pub const BOOL: Self = Self { kind: TY_BOOL, id: 0, len: 0, flags: 0 };
    pub const UNIT: Self = Self { kind: TY_UNIT, id: 0, len: 0, flags: 0 };

    pub const fn struct_ty(struct_id: u32) -> Self {
        Self { kind: TY_STRUCT, id: struct_id, len: 0, flags: 0 }
    }

    pub const fn enum_ty(enum_id: u32) -> Self {
        Self { kind: TY_ENUM, id: enum_id, len: 0, flags: 0 }
    }

    pub const fn array_ty(elem: TypeDesc, len: u32) -> Self {
        Self { kind: TY_ARRAY, id: elem.id, len, flags: elem.kind & 0xFF }
    }

    pub const fn ref_ty(inner: TypeDesc, is_mut: bool) -> Self {
        let mut_bit = if is_mut { TY_FLAG_REF_MUT } else { 0 };
        if inner.kind == TY_ARRAY {
            Self { kind: TY_REF, id: inner.id, len: inner.len, flags: mut_bit | TY_ARRAY | ((inner.flags & 0xFF) << 8) }
        } else {
            Self { kind: TY_REF, id: inner.id, len: 0, flags: mut_bit | (inner.kind & 0xFF) }
        }
    }

    pub const fn is_mut_ref(&self) -> bool {
        self.kind == TY_REF && (self.flags & TY_FLAG_REF_MUT) != 0
    }

    pub const fn is_aggregate(&self) -> bool {
        self.kind == TY_STRUCT || self.kind == TY_ENUM || self.kind == TY_ARRAY
    }

    pub const fn is_int(&self) -> bool {
        self.kind == TY_I64 || self.kind == TY_U64 || self.kind == TY_I32 || self.kind == TY_U32
    }

    pub const fn deref_ty(&self) -> Self {
        if self.kind != TY_REF {
            return *self;
        }
        let inner_kind = self.flags & 0xFF;
        if inner_kind == TY_ARRAY {
            Self { kind: TY_ARRAY, id: self.id, len: self.len, flags: (self.flags >> 8) & 0xFF }
        } else {
            Self { kind: inner_kind, id: self.id, len: 0, flags: 0 }
        }
    }

    pub const fn elem_ty(&self) -> Self {
        if self.kind != TY_ARRAY {
            return Self::UNKNOWN;
        }
        Self { kind: self.flags & 0xFF, id: self.id, len: 0, flags: 0 }
    }

    pub const fn to_kind(&self) -> TypeKind {
        match self.kind {
            TY_I64 => TypeKind::I64,
            TY_U64 => TypeKind::U64,
            TY_I32 => TypeKind::I32,
            TY_U32 => TypeKind::U32,
            TY_BOOL => TypeKind::Bool,
            TY_UNIT => TypeKind::Unit,
            TY_STRUCT => TypeKind::Struct(self.id),
            TY_ENUM => TypeKind::Enum(self.id),
            TY_ARRAY => TypeKind::Array { elem_kind: self.flags & 0xFF, elem_id: self.id, len: self.len },
            TY_REF => TypeKind::Ref {
                inner_kind: self.flags & 0xFF,
                inner_id: self.id,
                array_len: self.len,
                elem_kind: (self.flags >> 8) & 0xFF,
                is_mut: (self.flags & TY_FLAG_REF_MUT) != 0,
            },
            _ => TypeKind::Unknown,
        }
    }
}

/// Discovered top-level or `impl`-nested item header (24 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct ItemHeader {
    pub kind: u32,
    pub start_tok: u32,
    pub end_tok: u32,
    pub name_tok: u32,
    pub name_hash: u32,
    pub parent_idx: u32,
}

/// Struct definition and computed memory layout (32 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct StructDef {
    pub name_tok: u32,
    pub name_hash: u32,
    pub start_tok: u32,
    pub end_tok: u32,
    pub field_start: u32,
    pub field_count: u32,
    pub byte_size: u32,
    pub error_code: u32,
}

/// Struct field descriptor with exact 8-byte-aligned byte offset (32 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct FieldDef {
    pub name_hash: u32,
    pub byte_offset: u32,
    pub field_idx: u32,
    pub pad: u32,
    pub ty: TypeDesc,
}

/// Enum definition and computed tagged-union byte size (32 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct EnumDef {
    pub name_tok: u32,
    pub name_hash: u32,
    pub start_tok: u32,
    pub end_tok: u32,
    pub variant_start: u32,
    pub variant_count: u32,
    pub byte_size: u32,
    pub error_code: u32,
}

/// Enum variant layout: discriminant `tag` lives at byte offset 0; payload fields at offsets 8, 16, ... (96 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct VariantDef {
    pub enum_id: u32,
    pub tag: u32,
    pub name_hash: u32,
    pub field_count: u32,
    pub field_offsets: [u32; FE_MAX_VARIANT_FIELDS],
    pub field_tys: [TypeDesc; FE_MAX_VARIANT_FIELDS],
}

/// Top-level `const NAME: T = <const_expr>;` definition (32 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct ConstDef {
    pub name_tok: u32,
    pub name_hash: u32,
    pub start_tok: u32,
    pub end_tok: u32,
    pub val_lo: u32,
    pub val_hi: u32,
    pub ty_kind: u32,
    pub error_code: u32,
}

/// `impl Type { ... }` block header (32 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct ImplHeader {
    pub start_tok: u32,
    pub end_tok: u32,
    pub body_tok: u32,
    pub target_name_tok: u32,
    pub target_hash: u32,
    pub target_kind: u32,
    pub target_id: u32,
    pub error_code: u32,
}

/// Method resolution metadata for `impl` methods & associated functions (32 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct MethodInfo {
    pub fn_id: u32,
    pub impl_id: u32,
    pub target_hash: u32,
    pub method_hash: u32,
    pub mangled_hash: u32,
    pub has_self: u32,
    pub self_is_ref: u32,
    pub self_is_mut: u32,
}

/// Enriched frontend function header supporting free functions, `impl` methods, and `sret` aggregates (64 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct FeFnHeader {
    pub start_tok: u32,
    pub end_tok: u32,
    pub body_tok: u32,
    pub name_tok: u32,
    pub name_hash: u32,
    pub raw_name_hash: u32,
    pub param_count: u32,
    pub flags: u32,
    pub impl_id: u32,
    pub scratch_offset: u32,
    pub scratch_cap: u32,
    pub ret_byte_size: u32,
    pub ret_ty: TypeDesc,
}

/// Parallel Union-Find type variable node schema (24 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct TypeVarNode {
    pub parent: u32,
    pub rank: u32,
    pub ty: TypeDesc,
}

/// Uniform launch parameters passed to frontend Metal compute kernels (48 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct FeParams {
    pub num_tokens: u32,
    pub num_structs: u32,
    pub num_enums: u32,
    pub num_consts: u32,
    pub num_impls: u32,
    pub num_fns: u32,
    pub fn_sym_mask: u32,
    pub struct_sym_mask: u32,
    pub enum_sym_mask: u32,
    pub variant_sym_mask: u32,
    pub const_sym_mask: u32,
    pub pad: u32,
}

/// Detailed GPU & wall-clock timing breakdown for the extensible multi-stage frontend.
#[derive(Debug, Clone, Default)]
pub struct FrontendTimings {
    pub upload_ms: f64,
    pub lex_gpu_ms: f64,
    pub lex_wall_ms: f64,
    pub index_gpu_ms: f64,
    pub index_wall_ms: f64,
    pub layout_gpu_ms: f64,
    pub codegen_gpu_ms: f64,
    pub codegen_wall_ms: f64,
    pub pack_gpu_ms: f64,
    pub pack_wall_ms: f64,
    pub total_gpu_ms: f64,
    pub total_wall_ms: f64,
    pub src_bytes: usize,
    pub num_tokens: usize,
    pub num_structs: usize,
    pub num_enums: usize,
    pub num_consts: usize,
    pub num_impls: usize,
    pub num_fns: usize,
    pub total_insns: usize,
}

impl FrontendTimings {
    pub fn to_compile_timings(&self) -> CompileTimings {
        CompileTimings {
            upload_ms: self.upload_ms,
            lex_gpu_ms: self.lex_gpu_ms,
            lex_wall_ms: self.lex_wall_ms,
            index_gpu_ms: self.index_gpu_ms + self.layout_gpu_ms,
            index_wall_ms: self.index_wall_ms,
            codegen_gpu_ms: self.codegen_gpu_ms,
            codegen_wall_ms: self.codegen_wall_ms,
            pack_gpu_ms: self.pack_gpu_ms,
            pack_wall_ms: self.pack_wall_ms,
            total_gpu_ms: self.total_gpu_ms,
            total_wall_ms: self.total_wall_ms,
            src_bytes: self.src_bytes,
            num_tokens: self.num_tokens,
            num_fns: self.num_fns,
            total_insns: self.total_insns,
        }
    }
}

/// Full output of `GpuFrontend`, directly convertible into `CompiledProgram` for both
/// `vm::execute` and the ARM64 native backend.
#[derive(Debug, Clone)]
pub struct FrontendOutput {
    pub code: Vec<u64>,
    pub functions: Vec<CompiledFn>,
    pub fn_by_name: HashMap<String, usize>,
    pub structs: Vec<StructDef>,
    pub enums: Vec<EnumDef>,
    pub consts: Vec<ConstDef>,
    pub timings: FrontendTimings,
}

impl FrontendOutput {
    pub fn into_compiled_program(self) -> CompiledProgram {
        let timings = self.timings.to_compile_timings();
        CompiledProgram { code: self.code, functions: self.functions, fn_by_name: self.fn_by_name, timings }
    }
}

/// Compile-time ABI & hash assertions guaranteeing exact parity with `src/shaders/frontend.metal`.
const _: () = {
    assert!(std::mem::size_of::<TypeDesc>() == 16);
    assert!(std::mem::size_of::<ItemHeader>() == 24);
    assert!(std::mem::size_of::<StructDef>() == 32);
    assert!(std::mem::size_of::<FieldDef>() == 32);
    assert!(std::mem::size_of::<EnumDef>() == 32);
    assert!(std::mem::size_of::<VariantDef>() == 96);
    assert!(std::mem::size_of::<ConstDef>() == 32);
    assert!(std::mem::size_of::<ImplHeader>() == 32);
    assert!(std::mem::size_of::<MethodInfo>() == 32);
    assert!(std::mem::size_of::<FeFnHeader>() == 64);
    assert!(std::mem::size_of::<TypeVarNode>() == 24);
    assert!(std::mem::size_of::<FeParams>() == 48);

    assert!(fnv1a_32_const(b"i64") == FE_HASH_I64);
    assert!(fnv1a_32_const(b"u64") == FE_HASH_U64);
    assert!(fnv1a_32_const(b"i32") == FE_HASH_I32);
    assert!(fnv1a_32_const(b"u32") == FE_HASH_U32);
    assert!(fnv1a_32_const(b"isize") == FE_HASH_ISIZE);
    assert!(fnv1a_32_const(b"usize") == FE_HASH_USIZE);
    assert!(fnv1a_32_const(b"bool") == FE_HASH_BOOL);
    assert!(fnv1a_32_const(b"_") == FE_HASH_UNDERSCORE);
    assert!(fnv1a_32_const(b"self") == FE_HASH_SELF);
    assert!(fnv1a_32_const(b"Self") == FE_HASH_SELF_TY);
    assert!(fnv1a_32_const(b"len") == FE_HASH_LEN);
};
