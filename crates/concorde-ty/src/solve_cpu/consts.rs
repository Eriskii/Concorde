//! Constants of the CPU solver: lang items by index, result codes, budgets.

/// Lang items the solver looks up by def: `World::lang[def]` is the index + 1 into `LANG` (0 for none).
pub const LANG: [&str; 45] = [
    "sized",
    "meta_sized",
    "pointee_sized",
    "copy",
    "clone",
    "fn",
    "fn_mut",
    "fn_once",
    "tuple_trait",
    "pointee_trait",
    "discriminant_kind",
    "destruct",
    "unsize",
    "coerce_unsized",
    "drop",
    "fn_once_output",
    "metadata_type",
    "discriminant_type",
    "dyn_metadata",
    "freeze",
    "unpin",
    "owned_box",
    "manually_drop",
    "phantom_data",
    "future_trait",
    "iterator",
    "deref",
    "dispatch_from_dyn",
    "fn_ptr_trait",
    "coroutine",
    "coroutine_yield",
    "coroutine_return",
    "future_output",
    "async_iterator",
    "async_fn",
    "async_fn_mut",
    "async_fn_once",
    "call_ref_future",
    "call_once_future",
    "async_fn_once_output",
    "field",
    "field_base",
    "field_type",
    "field_representing_type",
    "try_as_dyn",
];

/// Indices (+1) into `LANG`.
pub mod lk {
    pub const SIZED: u32 = 1;
    pub const META_SIZED: u32 = 2;
    pub const POINTEE_SIZED: u32 = 3;
    pub const COPY: u32 = 4;
    pub const CLONE: u32 = 5;
    pub const FN: u32 = 6;
    pub const FN_MUT: u32 = 7;
    pub const FN_ONCE: u32 = 8;
    pub const TUPLE: u32 = 9;
    pub const POINTEE: u32 = 10;
    pub const DISCR_KIND: u32 = 11;
    pub const DESTRUCT: u32 = 12;
    pub const UNSIZE: u32 = 13;
    pub const COERCE_UNSIZED: u32 = 14;
    pub const DROP: u32 = 15;
    pub const FN_ONCE_OUTPUT: u32 = 16;
    pub const METADATA_TYPE: u32 = 17;
    pub const DISCRIMINANT_TYPE: u32 = 18;
    pub const DYN_METADATA: u32 = 19;
    pub const PHANTOM_DATA: u32 = 24;
    pub const FUTURE: u32 = 25;
    pub const ITERATOR: u32 = 26;
    pub const FN_PTR_TRAIT: u32 = 29;
    pub const COROUTINE: u32 = 30;
    pub const COROUTINE_YIELD: u32 = 31;
    pub const COROUTINE_RETURN: u32 = 32;
    pub const FUTURE_OUTPUT: u32 = 33;
    pub const ASYNC_ITERATOR: u32 = 34;
    pub const ASYNC_FN: u32 = 35;
    pub const ASYNC_FN_MUT: u32 = 36;
    pub const ASYNC_FN_ONCE: u32 = 37;
    pub const CALL_REF_FUTURE: u32 = 38;
    pub const CALL_ONCE_FUTURE: u32 = 39;
    pub const ASYNC_FN_ONCE_OUTPUT: u32 = 40;
    /// `core::field::Field` and its `Base` and `Type`; `FieldRepresentingType` (docs/TYPES.md rule 520).
    pub const FIELD: u32 = 41;
    pub const FIELD_BASE: u32 = 42;
    pub const FIELD_TYPE: u32 = 43;
    pub const FRT: u32 = 44;
    /// `core::any::TryAsDynCompatible` (`#[lang = "try_as_dyn"]`).
    pub const TRY_AS_DYN: u32 = 45;
}

/// Per-def flags (`World::dflags`).
pub mod dyf {
    pub const AUTO: u32 = 1;
    pub const COINDUCTIVE: u32 = 2;
    pub const HAS_VALUE: u32 = 16;
}

/// Default budgets. Every root goal gets `STEP_BUDGET` steps; a goal nested deeper than `MAX_DEPTH` overflows.
pub const STEP_BUDGET: u32 = 200_000;
pub const MAX_DEPTH: usize = 256;
