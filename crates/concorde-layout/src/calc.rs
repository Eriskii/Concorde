//! `univariant`: the layout of a struct-like sequence of fields, ported from `LayoutCalculator::univariant` and
//! `univariant_biased` (rustc_abi/src/layout.rs, rustc 1.99.1).

use crate::abi::*;
use crate::data::*;
use crate::repr::*;
use std::cmp::Reverse;

#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum StructKind {
    AlwaysSized,
    MaybeUnsized,
    /// Fields come after a prefix (the tag of an enum): its size and alignment.
    Prefixed(u64, u64),
}

#[derive(Copy, Clone, PartialEq, Eq)]
pub(crate) enum NicheBias {
    Start,
    End,
}

pub fn univariant(fields: &[L], repr: &Repr, kind: StructKind) -> R<Layout> {
    let layout = univariant_biased(fields, repr, kind, NicheBias::Start)?;
    // Enums prefer niches close to the beginning or the end of a variant: if the default order leaves the niche
    // away from both edges, try with the niche biased to the end and keep it when it is closer to an edge.
    if kind != StructKind::MaybeUnsized
        && let Some(niche) = layout.largest_niche
    {
        let head_space = niche.offset;
        let niche_len = niche.value.size();
        let tail_space = layout.size - head_space - niche_len;
        if fields.len() > 1 && head_space != 0 && tail_space > 0 {
            let alt = univariant_biased(fields, repr, kind, NicheBias::End).expect("alt layout should always work");
            let alt_niche = alt.largest_niche.expect("alt layout should have a niche like the regular one");
            let alt_head_space = alt_niche.offset;
            if alt_head_space > head_space && alt_head_space > tail_space {
                return Ok(alt);
            }
        }
    }
    Ok(layout)
}

fn univariant_biased(fields: &[L], repr: &Repr, kind: StructKind, bias: NicheBias) -> R<Layout> {
    repr.validate()?;
    let pack = repr.pack;
    let mut in_memory_order: Vec<u32> = (0..fields.len() as u32).collect();
    let optimize_field_order = !repr.inhibit_struct_field_reordering();
    let end = if kind == StructKind::MaybeUnsized { fields.len().saturating_sub(1) } else { fields.len() };
    let excluding_tail = &fields[..end];

    if optimize_field_order && fields.len() > 1 {
        let max_field_align = excluding_tail.iter().map(|f| f.align).max().unwrap_or(1);
        let largest_niche_size = excluding_tail.iter().filter_map(|f| f.largest_niche).map(|n| n.available()).max();
        let largest_niche_size = largest_niche_size.unwrap_or(0);
        let alignment_group_key = |l: &L| -> u64 {
            if let Some(pack) = pack {
                return l.align.min(pack);
            }
            let (align, size) = (l.align, l.size);
            let niche_size = l.largest_niche.map(|n| n.available()).unwrap_or(0);
            let size_as_align = align.max(size).trailing_zeros();
            let r = if largest_niche_size > 0 {
                match bias {
                    NicheBias::Start => max_field_align.trailing_zeros().min(size_as_align),
                    NicheBias::End if niche_size == largest_niche_size => align.trailing_zeros(),
                    NicheBias::End => size_as_align,
                }
            } else {
                size_as_align
            };
            r as u64
        };
        let optimizing = &mut in_memory_order[..end];
        match kind {
            StructKind::AlwaysSized | StructKind::MaybeUnsized => {
                optimizing.sort_by_key(|&x| {
                    let f = &fields[x as usize];
                    let niche_size = f.largest_niche.map_or(0, |n| n.available());
                    let niche_size_key = match bias {
                        NicheBias::Start => !niche_size,
                        NicheBias::End => niche_size,
                    };
                    let inner_niche_offset_key = match bias {
                        NicheBias::Start => f.largest_niche.map_or(0, |n| n.offset),
                        NicheBias::End => f.largest_niche.map_or(0, |n| !(f.size - n.value.size() - n.offset)),
                    };
                    (Reverse(alignment_group_key(f)), niche_size_key, inner_niche_offset_key)
                });
            }
            StructKind::Prefixed(..) => {
                optimizing.sort_by_key(|&x| {
                    let f = &fields[x as usize];
                    (alignment_group_key(f), f.largest_niche.map_or(0, |n| n.available()))
                });
            }
        }
    }

    finish_univariant(fields, repr, kind, in_memory_order, bias)
}

pub(crate) fn finish_univariant(
    fields: &[L],
    repr: &Repr,
    kind: StructKind,
    in_memory_order: Vec<u32>,
    bias: NicheBias,
) -> R<Layout> {
    repr.validate()?;
    let pack = repr.pack;
    let mut align = if pack.is_some() { 1 } else { AGGREGATE_ALIGN };
    let mut max_repr_align = repr.align;
    let mut unsized_field = false;
    let mut offsets = vec![0u64; fields.len()];
    let mut offset = 0u64;
    let mut largest_niche: Option<Niche> = None;
    let mut largest_niche_available = 0u128;
    if let StructKind::Prefixed(prefix_size, prefix_align) = kind {
        let prefix_align = pack.map_or(prefix_align, |p| prefix_align.min(p));
        align = align.max(prefix_align);
        offset = align_to(prefix_size, prefix_align);
    }
    for &i in &in_memory_order {
        let field = &fields[i as usize];
        if unsized_field {
            return Err(LayoutError::UnexpectedUnsized);
        }
        if field.is_unsized() {
            if kind == StructKind::MaybeUnsized {
                unsized_field = true;
            } else {
                return Err(LayoutError::UnexpectedUnsized);
            }
        }
        let field_align = pack.map_or(field.align, |p| field.align.min(p));
        offset = align_to(offset, field_align);
        align = align.max(field_align);
        max_repr_align = max_repr_align.max(field.max_repr_align);
        offsets[i as usize] = offset;
        if let Some(mut niche) = field.largest_niche {
            let available = niche.available();
            let prefer_new = match bias {
                NicheBias::Start => available > largest_niche_available,
                NicheBias::End => available >= largest_niche_available,
            };
            if prefer_new {
                largest_niche_available = available;
                niche.offset += offset;
                largest_niche = Some(niche);
            }
        }
        offset = offset.checked_add(field.size).filter(|&o| o < OBJ_SIZE_BOUND).ok_or(LayoutError::SizeOverflow)?;
    }

    let unadjusted_abi_align = align;
    if let Some(a) = repr.align {
        align = align.max(a);
    }
    let size = align_to(offset, align);
    if size >= OBJ_SIZE_BOUND {
        return Err(LayoutError::SizeOverflow);
    }
    let mut layout_of_single_non_zst_field: Option<&L> = None;
    let sized = !unsized_field;
    let mut abi = BackendRepr::Memory { sized };
    let optimize_abi = !repr.inhibit_newtype_abi_optimization();
    if sized && size > 0 {
        let mut non_zst = fields.iter().enumerate().filter(|(_, f)| !f.is_zst());
        match (non_zst.next(), non_zst.next(), non_zst.next()) {
            (Some((i, field)), None, None) => {
                layout_of_single_non_zst_field = Some(field);
                if offsets[i] == 0 && align == field.align && size == field.size {
                    match field.backend_repr {
                        BackendRepr::Scalar(_) | BackendRepr::SimdVector { .. } if optimize_abi => {
                            abi = field.backend_repr;
                        }
                        BackendRepr::ScalarPair { .. } => abi = field.backend_repr,
                        _ => {}
                    }
                }
            }
            (Some((i, a)), Some((j, b)), None) => {
                if let (BackendRepr::Scalar(sa), BackendRepr::Scalar(sb)) = (a.backend_repr, b.backend_repr) {
                    let ((i, sa), (j, sb)) =
                        if offsets[i] < offsets[j] { ((i, sa), (j, sb)) } else { ((j, sb), (i, sa)) };
                    let pair = Layout::scalar_pair(sa, sb);
                    let FieldsShape::Arbitrary { offsets: po, .. } = &pair.fields else { unreachable!() };
                    if offsets[i] == po[0] && offsets[j] == po[1] && align == pair.align && size == pair.size {
                        abi = pair.backend_repr;
                    }
                }
            }
            _ => {}
        }
    }
    let uninhabited = fields.iter().any(|f| f.uninhabited);
    let unadjusted_abi_align = if repr.transparent {
        layout_of_single_non_zst_field.map_or(align, |l| l.unadjusted_abi_align)
    } else {
        unadjusted_abi_align
    };
    Ok(Layout {
        variants: Variants::Single { index: 0 },
        fields: FieldsShape::Arbitrary { offsets, in_memory_order },
        backend_repr: abi,
        largest_niche,
        uninhabited,
        align,
        size,
        max_repr_align,
        unadjusted_abi_align,
    })
}
