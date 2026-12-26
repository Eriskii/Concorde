//! Struct-or-enum layout: `layout_of_struct_or_enum`, `layout_of_struct` and `layout_of_enum` (tagged and
//! niche-filling candidates, and the choice between them), ported from rustc_abi/src/layout.rs (rustc 1.99.1).

use crate::abi::*;
use crate::calc::{StructKind, univariant};
use crate::data::*;
use crate::optimize::{FieldHeat, LayoutPolicy, niche_filling_multi, univariant_hot_cold};
use crate::repr::*;

/// An enum or struct to lay out: variants as lists of field layouts.
pub struct Input<'a> {
    pub repr: &'a Repr,
    pub variants: &'a [Vec<L>],
    pub is_enum: bool,
    /// `UnsafeCell` / `UnsafePinned`: no niches are exposed.
    pub is_special_no_niche: bool,
    /// `(variant index, discriminant bits)` of the enum's variants.
    pub discriminants: &'a [(usize, u128)],
    pub always_sized: bool,
}

/// A variant is absent if it is uninhabited and has only 1-ZST fields.
fn absent(fields: &[L]) -> bool {
    fields.iter().any(|f| f.uninhabited) && fields.iter().all(|f| f.is_1zst())
}

pub fn layout_of_struct_or_enum_with_policy(
    i: &Input,
    policy: LayoutPolicy,
    field_heats: Option<&[FieldHeat]>,
    extra_niches: &[Vec<Niche>],
) -> R<Layout> {
    let repr = i.repr;
    let mut present = i
        .variants
        .iter()
        .enumerate()
        .filter_map(|(idx, v)| if !repr.inhibit_enum_layout_opt() && absent(v) { None } else { Some(idx) });
    let (first, second) = (present.next(), present.next());
    let first = match first {
        Some(f) => f,
        None if i.is_enum => return Ok(Layout::never_type()),
        None => 0,
    };
    if !i.is_enum || (second.is_none() && !repr.inhibit_enum_layout_opt()) {
        layout_of_struct(i, first, policy, field_heats)
    } else {
        layout_of_enum(i, policy, extra_niches)
    }
}

fn layout_of_struct(i: &Input, v: usize, policy: LayoutPolicy, field_heats: Option<&[FieldHeat]>) -> R<Layout> {
    let fields = &i.variants[v];
    let kind = if i.is_enum || fields.is_empty() || i.always_sized {
        StructKind::AlwaysSized
    } else {
        StructKind::MaybeUnsized
    };
    let mut st = match policy.opt_config() {
        Some(cfg) if cfg.hot_cold_reordering => univariant_hot_cold(fields, i.repr, kind, field_heats, cfg)?,
        _ => univariant(fields, i.repr, kind)?,
    };
    st.variants = Variants::Single { index: v };
    if i.is_special_no_niche {
        let hide = |s: &mut Scalar| {
            if let Scalar::Initialized { value, valid_range } = s {
                *valid_range = WrappingRange::full(value.size());
            }
        };
        match &mut st.backend_repr {
            BackendRepr::Scalar(s) => hide(s),
            BackendRepr::ScalarPair { a, b, .. } => {
                hide(a);
                hide(b);
            }
            BackendRepr::SimdVector { element, .. } => hide(element),
            BackendRepr::Memory { .. } => {}
        }
        st.largest_niche = None;
    }
    Ok(st)
}

/// `Integer::discr_range_of_repr`: the integer (and signedness) of the tag for the discriminant range.
fn discr_range_of_repr(repr: &Repr, min_negative: i128, max_positive: u128) -> R<(Integer, bool)> {
    let unsigned_fit = Integer::fit_unsigned((min_negative as u128).max(max_positive));
    let signed_fit = Integer::fit_signed(min_negative).max(Integer::fit_signed(max_positive as i128));
    if let Some(ity) = repr.int {
        let discr = ity.integer();
        let fit = if ity.is_signed() { signed_fit } else { unsigned_fit };
        if discr < fit {
            return Err(LayoutError::ReprConflict);
        }
        return Ok((discr, ity.is_signed()));
    }
    // `c_enum_min_size` is I32 on this target; repr(Rust) enums try to be as small as possible.
    let at_least = if repr.c { Integer::I32 } else { Integer::I8 };
    Ok(if unsigned_fit <= signed_fit { (unsigned_fit.max(at_least), false) } else { (signed_fit.max(at_least), true) })
}

fn layout_of_enum(i: &Input, policy: LayoutPolicy, extra_niches: &[Vec<Niche>]) -> R<Layout> {
    let (repr, variants) = (i.repr, i.variants);
    repr.validate()?;
    if repr.packed() {
        return Err(LayoutError::ReprConflict);
    }
    let (niche_filling, baseline_niche_size) = match policy.opt_config() {
        Some(cfg) if cfg.multi_niche_enum => {
            let baseline = niche_filling_layout(i);
            let b_size = baseline_size_hint(&baseline);
            let multi = niche_filling_multi(i, extra_niches, cfg);
            if let (Some(b), Some(m)) = (&baseline, &multi)
                && m.size < b.size
            {
                crate::optimize::record_enum_multi_niche_win(b.size - m.size);
            }
            (multi.or(baseline), b_size)
        }
        _ => (niche_filling_layout(i), None),
    };

    let discr_type = repr.discr_type();
    let discr_size = discr_type.integer().size();
    let necessary: Vec<u128> = i
        .discriminants
        .iter()
        .filter(|&&(v, _)| repr.c || variants[v].iter().all(|f| !f.uninhabited))
        .map(|&(_, val)| val)
        .collect();
    let (min_negative, max_positive): (i128, u128) = if discr_type.is_signed() {
        necessary.iter().map(|&v| sign_extend(v, discr_size)).fold((0i128, 0u128), |(min, max), v| {
            if let Ok(u) = u128::try_from(v) { (min, max.max(u)) } else { (min.min(v), max) }
        })
    } else {
        (0, necessary.iter().copied().max().unwrap_or(0))
    };
    let (min_ity, signed) = discr_range_of_repr(repr, min_negative, max_positive)?;

    let mut align = AGGREGATE_ALIGN;
    let mut max_repr_align = repr.align;
    let mut unadjusted_abi_align = align;
    let mut size = 0u64;
    let mut start_align = 256u64;
    let mut prefix_align = min_ity.align();
    if repr.c {
        for fields in variants {
            for f in fields {
                prefix_align = prefix_align.max(f.align);
            }
        }
    }
    let mut layout_variants = Vec::with_capacity(variants.len());
    let variant_opt_cfg = policy.opt_config().filter(|cfg| cfg.hot_cold_reordering && !repr.inhibit_struct_field_reordering());
    for field_layouts in variants {
        let variant_kind = StructKind::Prefixed(min_ity.size(), prefix_align);
        let st = match variant_opt_cfg {
            Some(cfg) if field_layouts.len() > 1 => univariant_hot_cold(field_layouts, repr, variant_kind, None, cfg)?,
            _ => univariant(field_layouts, repr, variant_kind)?,
        };
        let FieldsShape::Arbitrary { .. } = &st.fields else { unreachable!() };
        for fi in st.fields.index_by_increasing_offset() {
            let f = &field_layouts[fi];
            if !f.is_1zst() {
                start_align = start_align.min(f.align);
                break;
            }
        }
        size = size.max(st.size);
        align = align.max(st.align);
        max_repr_align = max_repr_align.max(st.max_repr_align);
        unadjusted_abi_align = unadjusted_abi_align.max(st.unadjusted_abi_align);
        layout_variants.push(VariantLayout::from_layout(st));
    }
    size = align_to(size, align);
    if size >= OBJ_SIZE_BOUND {
        return Err(LayoutError::SizeOverflow);
    }
    let typeck_ity = discr_type.integer();
    if typeck_ity < min_ity {
        return Err(LayoutError::ReprConflict);
    }

    // Use the initial field alignment as the tag size when that is larger, unless repr(C) / repr(int).
    let mut ity =
        if repr.c || repr.int.is_some() { min_ity } else { Integer::for_align(start_align).unwrap_or(min_ity) };
    if ity <= min_ity {
        ity = min_ity;
    } else {
        let (old, new) = (min_ity.size(), ity.size());
        for v in &mut layout_variants {
            for o in &mut v.field_offsets {
                if *o <= old {
                    assert_eq!(*o, old);
                    *o = new;
                }
            }
            if v.size <= old {
                v.size = new;
            }
        }
    }

    let tag_size = ity.size();
    let tags: Vec<u128> = necessary.iter().map(|&d| truncate(d, tag_size)).collect();
    let tag_valid_range =
        WrappingRange::smallest_containing(&tags, tag_size).unwrap_or(WrappingRange { start: 0, end: 0 });
    let tag = Scalar::Initialized { value: Primitive::Int(ity, signed), valid_range: tag_valid_range };
    let mut abi = BackendRepr::Memory { sized: true };
    let uninhabited = layout_variants.iter().all(|v| v.uninhabited);
    if tag.size() == size {
        abi = BackendRepr::Scalar(tag);
    } else if let Some(pair) = tagged_pair(variants, &layout_variants, tag, align, size) {
        abi = pair;
    }
    // A clever by-value ABI must hold for the variants too (a downcast is a no-op).
    if matches!(abi, BackendRepr::Scalar(..) | BackendRepr::ScalarPair { .. }) {
        for v in &mut layout_variants {
            if matches!(v.backend_repr, BackendRepr::Memory { .. }) && !v.field_offsets.is_empty() {
                v.backend_repr = abi;
                v.size = v.size.max(size);
            }
        }
    }
    let largest_niche = Niche::from_scalar(0, tag);
    let tagged = Layout {
        variants: Variants::Multiple { tag, tag_encoding: TagEncoding::Direct, variants: layout_variants },
        fields: FieldsShape::Arbitrary { offsets: vec![0], in_memory_order: vec![0] },
        largest_niche,
        uninhabited,
        backend_repr: abi,
        align,
        size,
        max_repr_align,
        unadjusted_abi_align,
    };
    // Pick the smaller layout; otherwise the one with the larger niche; otherwise tagged.
    Ok(match niche_filling {
        Some(nl) => {
            let niche_size = |l: &Layout| l.largest_niche.map_or(0, |n| n.available());
            if tagged.size > nl.size || (tagged.size == nl.size && niche_size(&tagged) < niche_size(&nl)) {
                if baseline_niche_size.is_none() && tagged.size > nl.size && policy.opt_config().is_some_and(|c| c.multi_niche_enum) {
                    crate::optimize::record_enum_multi_niche_win(tagged.size - nl.size);
                }
                nl
            } else {
                tagged
            }
        }
        None => tagged,
    })
}

#[inline]
fn baseline_size_hint(l: &Option<Layout>) -> Option<u64> {
    l.as_ref().map(|x| x.size)
}

/// A `ScalarPair` ABI for a tagged enum when all variants have one scalar field in a common primitive.
fn tagged_pair(variants: &[Vec<L>], lv: &[VariantLayout], tag: Scalar, align: u64, size: u64) -> Option<BackendRepr> {
    let mut common_prim: Option<(Primitive, u64)> = None;
    let mut common_init = true;
    for (field_layouts, lvar) in variants.iter().zip(lv) {
        let mut fields = field_layouts.iter().zip(&lvar.field_offsets).filter(|p| !p.0.is_zst());
        let (field, offset) = match (fields.next(), fields.next()) {
            (None, None) => {
                common_init = false;
                continue;
            }
            (Some(p), None) => p,
            _ => {
                common_prim = None;
                break;
            }
        };
        let prim = match field.backend_repr {
            BackendRepr::Scalar(s) => {
                common_init &= matches!(s, Scalar::Initialized { .. });
                s.primitive()
            }
            _ => {
                common_prim = None;
                break;
            }
        };
        if let Some((old, common_offset)) = common_prim {
            if *offset != common_offset {
                common_prim = None;
                break;
            }
            let new = match (old, prim) {
                (x, y) if x == y => x,
                (p @ Primitive::Int(x, _), Primitive::Int(y, _)) if x == y => p,
                (p @ Primitive::Pointer, i @ Primitive::Int(..)) | (i @ Primitive::Int(..), p @ Primitive::Pointer)
                    if p.size() == i.size() && p.align() == i.align() =>
                {
                    p
                }
                _ => {
                    common_prim = None;
                    break;
                }
            };
            common_prim = Some((new, common_offset));
        } else {
            common_prim = Some((prim, *offset));
        }
    }
    let (prim, offset) = common_prim?;
    let prim_scalar = if common_init { Scalar::unit(prim) } else { Scalar::Union { value: prim } };
    let pair = Layout::scalar_pair(tag, prim_scalar);
    let FieldsShape::Arbitrary { offsets, .. } = &pair.fields else { unreachable!() };
    (offsets[0] == 0 && offsets[1] == offset && align == pair.align && size == pair.size).then_some(pair.backend_repr)
}

fn niche_filling_layout(i: &Input) -> Option<Layout> {
    let (repr, variants) = (i.repr, i.variants);
    if repr.inhibit_enum_layout_opt() || variants.len() < 2 {
        return None;
    }
    let mut align = AGGREGATE_ALIGN;
    let mut max_repr_align = repr.align;
    let mut unadjusted_abi_align = align;
    let mut aligns = Vec::with_capacity(variants.len());
    let mut vls = Vec::with_capacity(variants.len());
    for v in variants {
        let st = univariant(v, repr, StructKind::AlwaysSized).ok()?;
        aligns.push(st.align);
        align = align.max(st.align);
        max_repr_align = max_repr_align.max(st.max_repr_align);
        unadjusted_abi_align = unadjusted_abi_align.max(st.unadjusted_abi_align);
        vls.push(VariantLayout::from_layout(st));
    }
    // `max_by_key` returns the last maximum.
    let largest = (0..vls.len()).fold(None::<usize>, |b, k| match b {
        Some(x) if vls[x].size > vls[k].size => Some(x),
        _ => Some(k),
    })?;
    let needs_disc = |k: usize| k != largest && !absent(&variants[k]);
    let first = (0..variants.len()).find(|&k| needs_disc(k)).unwrap();
    let last = (0..variants.len()).rev().find(|&k| needs_disc(k)).unwrap();
    let count = (last - first) as u128 + 1;
    let niche = vls[largest].largest_niche?;
    let (niche_start, niche_scalar) = niche.reserve(count)?;
    let (niche_offset, niche_size) = (niche.offset, niche.value.size());
    let size = align_to(vls[largest].size, align);
    for k in 0..vls.len() {
        if k == largest {
            continue;
        }
        let layout = &mut vls[k];
        layout.largest_niche = None;
        if layout.size <= niche_offset {
            continue;
        }
        let this_offset = align_to(niche_offset + niche_size, aligns[k]);
        if this_offset + layout.size > size {
            return None;
        }
        for o in &mut layout.field_offsets {
            *o += this_offset;
        }
        if !layout.uninhabited {
            layout.backend_repr = BackendRepr::Memory { sized: true };
        }
        layout.size += this_offset;
    }
    let largest_niche = Niche::from_scalar(niche_offset, niche_scalar);
    let others_zst = vls.iter().enumerate().all(|(k, l)| k == largest || l.size == 0);
    let same_size = size == vls[largest].size;
    let same_align = align == aligns[largest];
    let uninhabited = vls.iter().all(|v| v.uninhabited);
    let abi = if same_size && same_align && others_zst {
        match vls[largest].backend_repr {
            BackendRepr::Scalar(_) => BackendRepr::Scalar(niche_scalar),
            BackendRepr::ScalarPair { a, b, b_offset } => {
                if niche_offset == 0 {
                    BackendRepr::ScalarPair { a: niche_scalar, b: b.to_union(), b_offset }
                } else {
                    BackendRepr::ScalarPair { a: a.to_union(), b: niche_scalar, b_offset }
                }
            }
            _ => BackendRepr::Memory { sized: true },
        }
    } else {
        BackendRepr::Memory { sized: true }
    };
    Some(Layout {
        variants: Variants::Multiple {
            tag: niche_scalar,
            tag_encoding: TagEncoding::Niche { untagged_variant: largest, niche_variants: (first, last), niche_start },
            variants: vls,
        },
        fields: FieldsShape::Arbitrary { offsets: vec![niche_offset], in_memory_order: vec![0] },
        backend_repr: abi,
        largest_niche,
        uninhabited,
        size,
        align,
        max_repr_align,
        unadjusted_abi_align,
    })
}
