//! `ReprOptions` (the `repr` attributes of an ADT) and the layout errors.

use crate::abi::IntegerType;

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct Repr {
    pub int: Option<IntegerType>,
    pub align: Option<u64>,
    pub pack: Option<u64>,
    pub c: bool,
    pub transparent: bool,
    pub simd: bool,
    /// `Box`: rustc keeps the declared field order (`ReprFlags::IS_LINEAR`, set from the `owned_box` lang item).
    pub linear: bool,
    /// `#[rustc_scalable_vector]` (SVE): a vector of the largest vector length, or a tuple of them (`scalable_type`).
    pub scalable: bool,
    /// `#[rustc_scalable_vector(N)]`: the lanes per 128 bits (0 for a tuple). A lane's container is `128 / N` bits.
    pub scalable_lanes: u8,
    /// Malformed `#[repr(align(...))]` or `#[repr(packed(...))]` (non-power-of-two, zero, or out of range).
    pub invalid: bool,
}

/// Rust's maximum valid `#[repr(align(N))]` / `#[repr(packed(N))]` (`2^29` bytes).
pub const MAX_REPR_ALIGN: u64 = 1 << 29;

impl Repr {
    pub fn validate(&self) -> R<()> {
        let valid_pow2 = |v: u64| v > 0 && v.is_power_of_two() && v <= MAX_REPR_ALIGN;
        if self.invalid
            || (self.pack.is_some() && self.align.is_some())
            || self.pack.is_some_and(|p| !valid_pow2(p))
            || self.align.is_some_and(|a| !valid_pow2(a))
        {
            return Err(LayoutError::ReprConflict);
        }
        Ok(())
    }

    pub fn packed(&self) -> bool {
        self.pack.is_some()
    }

    /// The typeck type of the discriminant: `repr(int)` or `isize`.
    pub fn discr_type(&self) -> IntegerType {
        self.int.unwrap_or(IntegerType::Pointer(true))
    }

    pub fn inhibit_enum_layout_opt(&self) -> bool {
        self.c || self.int.is_some()
    }

    pub fn inhibit_newtype_abi_optimization(&self) -> bool {
        self.c || self.simd
    }

    pub fn inhibit_struct_field_reordering(&self) -> bool {
        self.c || self.simd || self.linear || self.int.is_some()
    }

    pub fn inhibits_union_abi_opt(&self) -> bool {
        self.c
    }
}

/// Why a layout could not be computed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LayoutError {
    /// An unsized type where a sized one is required.
    UnexpectedUnsized,
    SizeOverflow,
    EmptyUnion,
    ReprConflict,
    InvalidSimd(&'static str),
    /// The type has a parameter, an unnormalized alias, an error or a construct the front end cannot lower yet.
    Unsupported(String),
    /// Nesting deeper than the recursion limit.
    TooDeep,
}

impl std::fmt::Display for LayoutError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            LayoutError::Unsupported(s) => write!(f, "unsupported: {s}"),
            e => write!(f, "{e:?}"),
        }
    }
}

pub type R<T> = Result<T, LayoutError>;
