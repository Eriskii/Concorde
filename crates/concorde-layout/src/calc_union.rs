//! Unions and SIMD vectors (`layout_of_union`, `vector_type_layout` of rustc_abi/src/layout.rs).

use crate::abi::*;
use crate::data::*;
use crate::repr::*;

pub fn layout_of_union(repr: &Repr, fields: &[L]) -> R<Layout> {
    let mut align = if repr.pack.is_some() { 1 } else { AGGREGATE_ALIGN };
    let mut max_repr_align = repr.align;
    // `Err(())` once the non-ZST fields disagree on their representation (or repr(C) forbids the optimization).
    let mut common: Result<Option<(BackendRepr, u64)>, ()> =
        if repr.inhibits_union_abi_opt() { Err(()) } else { Ok(None) };
    let mut size = 0u64;
    for field in fields {
        if field.is_unsized() {
            return Err(LayoutError::UnexpectedUnsized);
        }
        align = align.max(field.align);
        max_repr_align = max_repr_align.max(field.max_repr_align);
        size = size.max(field.size);
        if field.is_zst() {
            continue;
        }
        if let Ok(c) = common {
            let field_abi = field.backend_repr.to_union();
            common = match c {
                Some((abi, _)) if abi != field_abi => Err(()),
                Some(_) => Ok(c),
                None => Ok(Some((field_abi, field.align))),
            };
        }
    }
    if let Some(pack) = repr.pack {
        align = align.min(pack);
    }
    let unadjusted_abi_align = align;
    if let Some(a) = repr.align {
        align = align.max(a);
    }
    let backend_repr = match common {
        Err(()) | Ok(None) => BackendRepr::Memory { sized: true },
        Ok(Some((r, _))) => match r {
            BackendRepr::Scalar(_) | BackendRepr::ScalarPair { .. } if r.scalar_platform_align().unwrap() != align => {
                BackendRepr::Memory { sized: true }
            }
            BackendRepr::SimdVector { element, .. } if element.align() > align => BackendRepr::Memory { sized: true },
            r => r,
        },
    };
    if fields.is_empty() {
        return Err(LayoutError::EmptyUnion);
    }
    Ok(Layout {
        variants: Variants::Single { index: 0 },
        fields: FieldsShape::Union(fields.len()),
        backend_repr,
        largest_niche: None,
        uninhabited: false,
        align,
        size: align_to(size, align),
        max_repr_align,
        unadjusted_abi_align,
    })
}

/// `simd_type`: a `repr(simd)` struct of one array field.
pub fn simd_type(element: &Layout, count: u64, repr_packed: bool) -> R<Layout> {
    if count == 0 {
        return Err(LayoutError::InvalidSimd("zero length"));
    }
    if count > 1 << 15 {
        return Err(LayoutError::InvalidSimd("too many lanes"));
    }
    let BackendRepr::Scalar(elt) = element.backend_repr else {
        return Err(LayoutError::InvalidSimd("non-primitive element"));
    };
    let size = element.size.checked_mul(count).ok_or(LayoutError::SizeOverflow)?;
    let rust_vector_align = |s: u64| if s == 8 || s == 16 { s } else { s.next_power_of_two() };
    let (repr, align) = if repr_packed && !count.is_power_of_two() {
        (BackendRepr::Memory { sized: true }, size.isolate_lowest_one().clamp(1, 1 << 29))
    } else {
        (BackendRepr::SimdVector { element: elt, count }, rust_vector_align(size))
    };
    Ok(Layout {
        variants: Variants::Single { index: 0 },
        fields: FieldsShape::Arbitrary { offsets: vec![0], in_memory_order: vec![0] },
        backend_repr: repr,
        largest_niche: element.largest_niche,
        uninhabited: false,
        size: align_to(size, align),
        align,
        max_repr_align: None,
        unadjusted_abi_align: element.align,
    })
}
