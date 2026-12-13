//! Layout data (`rustc_abi::LayoutData` without the randomization seed, which only `-Zrandomize-layout` uses).

use crate::abi::*;

#[derive(Copy, Clone, PartialEq, Eq, Hash, Debug)]
pub enum BackendRepr {
    Scalar(Scalar),
    ScalarPair { a: Scalar, b: Scalar, b_offset: u64 },
    SimdVector { element: Scalar, count: u64 },
    Memory { sized: bool },
}

impl BackendRepr {
    pub fn is_unsized(&self) -> bool {
        matches!(self, BackendRepr::Memory { sized: false })
    }

    /// Discards validity ranges (`to_union`).
    pub fn to_union(self) -> BackendRepr {
        match self {
            BackendRepr::Scalar(s) => BackendRepr::Scalar(s.to_union()),
            BackendRepr::ScalarPair { a, b, b_offset } => {
                BackendRepr::ScalarPair { a: a.to_union(), b: b.to_union(), b_offset }
            }
            BackendRepr::SimdVector { element, count } => {
                BackendRepr::SimdVector { element: element.to_union(), count }
            }
            BackendRepr::Memory { .. } => BackendRepr::Memory { sized: true },
        }
    }

    /// The psABI alignment of a scalar or scalar pair.
    pub fn scalar_platform_align(&self) -> Option<u64> {
        match *self {
            BackendRepr::Scalar(s) => Some(s.align()),
            BackendRepr::ScalarPair { a, b, .. } => Some(a.align().max(b.align())),
            _ => None,
        }
    }
}

#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub enum FieldsShape {
    Primitive,
    Union(usize),
    Array { stride: u64, count: u64 },
    Arbitrary { offsets: Vec<u64>, in_memory_order: Vec<u32> },
}

impl FieldsShape {
    /// Field indices by increasing offset (`index_by_increasing_offset`).
    pub fn index_by_increasing_offset(&self) -> Vec<usize> {
        match self {
            FieldsShape::Arbitrary { in_memory_order, .. } => in_memory_order.iter().map(|&i| i as usize).collect(),
            FieldsShape::Primitive => vec![],
            FieldsShape::Union(n) => (0..*n).collect(),
            FieldsShape::Array { count, .. } => (0..*count as usize).collect(),
        }
    }
}

#[derive(Copy, Clone, PartialEq, Eq, Hash, Debug)]
pub enum TagEncoding {
    Direct,
    Niche { untagged_variant: usize, niche_variants: (usize, usize), niche_start: u128 },
}

#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct VariantLayout {
    pub size: u64,
    pub backend_repr: BackendRepr,
    pub field_offsets: Vec<u64>,
    pub fields_in_memory_order: Vec<u32>,
    pub largest_niche: Option<Niche>,
    pub uninhabited: bool,
}

impl VariantLayout {
    pub fn from_layout(l: Layout) -> VariantLayout {
        let FieldsShape::Arbitrary { offsets, in_memory_order } = l.fields else {
            panic!("fields of a variant are Arbitrary")
        };
        VariantLayout {
            size: l.size,
            backend_repr: l.backend_repr,
            field_offsets: offsets,
            fields_in_memory_order: in_memory_order,
            largest_niche: l.largest_niche,
            uninhabited: l.uninhabited,
        }
    }
}

#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub enum Variants {
    Empty,
    Single {
        index: usize,
    },
    /// The tag is field 0 of the enum's own (one field) shape.
    Multiple {
        tag: Scalar,
        tag_encoding: TagEncoding,
        variants: Vec<VariantLayout>,
    },
}

#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct Layout {
    pub variants: Variants,
    pub fields: FieldsShape,
    pub backend_repr: BackendRepr,
    pub largest_niche: Option<Niche>,
    pub uninhabited: bool,
    pub align: u64,
    pub size: u64,
    pub max_repr_align: Option<u64>,
    pub unadjusted_abi_align: u64,
}

/// A shared, immutable layout (what the cache hands out).
/// A computed layout, shared: by the cache of one context and, for the types every lowering shard has the same id
/// for, by every shard (`ty::LayoutTable`).
pub type L = std::sync::Arc<Layout>;

impl Layout {
    pub fn is_unsized(&self) -> bool {
        self.backend_repr.is_unsized()
    }

    pub fn is_sized(&self) -> bool {
        !self.is_unsized()
    }

    pub fn is_1zst(&self) -> bool {
        self.is_sized() && self.size == 0 && self.align == 1
    }

    pub fn is_zst(&self) -> bool {
        match self.backend_repr {
            BackendRepr::Memory { sized } => sized && self.size == 0,
            _ => false,
        }
    }

    pub fn unit(sized: bool) -> Layout {
        Layout {
            variants: Variants::Single { index: 0 },
            fields: FieldsShape::Arbitrary { offsets: vec![], in_memory_order: vec![] },
            backend_repr: BackendRepr::Memory { sized },
            largest_niche: None,
            uninhabited: false,
            align: 1,
            size: 0,
            max_repr_align: None,
            unadjusted_abi_align: 1,
        }
    }

    pub fn never_type() -> Layout {
        Layout {
            variants: Variants::Empty,
            fields: FieldsShape::Primitive,
            backend_repr: BackendRepr::Memory { sized: true },
            largest_niche: None,
            uninhabited: true,
            align: 1,
            size: 0,
            max_repr_align: None,
            unadjusted_abi_align: 1,
        }
    }

    pub fn scalar(s: Scalar) -> Layout {
        Layout {
            variants: Variants::Single { index: 0 },
            fields: FieldsShape::Primitive,
            backend_repr: BackendRepr::Scalar(s),
            largest_niche: Niche::from_scalar(0, s),
            uninhabited: false,
            size: s.size(),
            align: s.align(),
            max_repr_align: None,
            unadjusted_abi_align: s.align(),
        }
    }

    pub fn scalar_pair(a: Scalar, b: Scalar) -> Layout {
        let b_align = b.align();
        let align = a.align().max(b_align).max(AGGREGATE_ALIGN);
        let b_offset = align_to(a.size(), b_align);
        let size = align_to(b_offset + b.size(), align);
        // `max_by_key` returns the last maximum, and rustc iterates `b` first, then `a`.
        let largest_niche = [Niche::from_scalar(b_offset, b), Niche::from_scalar(0, a)].into_iter().flatten().fold(
            None::<Niche>,
            |best, n| match best {
                Some(x) if x.available() > n.available() => Some(x),
                _ => Some(n),
            },
        );
        Layout {
            variants: Variants::Single { index: 0 },
            fields: FieldsShape::Arbitrary { offsets: vec![0, b_offset], in_memory_order: vec![0, 1] },
            backend_repr: BackendRepr::ScalarPair { a, b, b_offset },
            largest_niche,
            uninhabited: false,
            align,
            size,
            max_repr_align: None,
            unadjusted_abi_align: align,
        }
    }

    pub fn array_like(element: &Layout, count_if_sized: Option<u64>) -> Option<Layout> {
        let count = count_if_sized.unwrap_or(0);
        let size = element.size.checked_mul(count)?;
        if size >= OBJ_SIZE_BOUND {
            return None;
        }
        Some(Layout {
            variants: Variants::Single { index: 0 },
            fields: FieldsShape::Array { stride: element.size, count },
            backend_repr: BackendRepr::Memory { sized: count_if_sized.is_some() },
            largest_niche: element.largest_niche.filter(|_| count != 0),
            uninhabited: element.uninhabited && count != 0,
            align: element.align,
            size,
            max_repr_align: None,
            unadjusted_abi_align: element.align,
        })
    }
}
