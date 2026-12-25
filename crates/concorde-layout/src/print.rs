//! The text of a layout, field by field exactly as `concorde-oracle --layout` prints rustc's (FORMAT.md, "layout").

use crate::abi::*;
use crate::data::*;

pub fn prim(p: Primitive) -> String {
    match p {
        Primitive::Int(i, s) => format!("{}{}", if s { 'i' } else { 'u' }, i.bits()),
        Primitive::Float(f) => format!("f{}", f.size() * 8),
        Primitive::Pointer => "ptr".into(),
    }
}

pub fn range(r: WrappingRange) -> String {
    format!("{}..={}", r.start, r.end)
}

pub fn scalar(s: Scalar) -> String {
    match s {
        Scalar::Initialized { value, valid_range } => format!("{}[{}]", prim(value), range(valid_range)),
        Scalar::Union { value } => format!("{}[union]", prim(value)),
    }
}

pub fn abi(r: &BackendRepr) -> (&'static str, String) {
    match r {
        BackendRepr::Scalar(s) => ("scalar", scalar(*s)),
        BackendRepr::ScalarPair { a, b, b_offset } => {
            ("scalar_pair", format!("{}|{}@{}", scalar(*a), scalar(*b), b_offset))
        }
        BackendRepr::SimdVector { element, count } => ("vector", format!("{}x{}", scalar(*element), count_dbg(*count))),
        BackendRepr::Memory { sized: true } => ("aggregate", "-".into()),
        BackendRepr::Memory { sized: false } => ("unsized", "-".into()),
    }
}

/// rustc prints `BackendLaneCount` with `{:?}`: `BackendLaneCount(4)`.
fn count_dbg(c: u64) -> String {
    format!("BackendLaneCount({c})")
}

pub fn fields(f: &FieldsShape) -> String {
    match f {
        FieldsShape::Primitive => "prim".into(),
        FieldsShape::Union(n) => format!("union({n})"),
        FieldsShape::Array { stride, count } => format!("array({stride},{count})"),
        FieldsShape::Arbitrary { offsets, in_memory_order } => {
            let v: Vec<String> = in_memory_order.iter().map(|&i| format!("{}@{}", offsets[i as usize], i)).collect();
            format!("[{}]", v.join(","))
        }
    }
}

pub fn niche(n: Option<Niche>) -> String {
    match n {
        None => "-".into(),
        Some(n) => format!("{}:{}[{}]", n.offset, prim(n.value), range(n.valid_range)),
    }
}

/// `size align abi prims uninhabited fields niche variants [tag enc]`, then `vl{i}` per variant of a multi-variant layout.
pub fn layout_fields(l: &Layout) -> Vec<(String, String)> {
    let (class, prims) = abi(&l.backend_repr);
    let mut v: Vec<(String, String)> = vec![
        ("size".into(), l.size.to_string()),
        ("align".into(), l.align.to_string()),
        ("abi".into(), class.into()),
        ("prims".into(), prims),
        ("uninhabited".into(), l.uninhabited.to_string()),
        ("fields".into(), fields(&l.fields)),
        ("niche".into(), niche(l.largest_niche)),
    ];
    match &l.variants {
        Variants::Empty => v.push(("variants".into(), "empty".into())),
        Variants::Single { index } => v.push(("variants".into(), format!("single({index})"))),
        Variants::Multiple { tag, tag_encoding, variants } => {
            v.push(("variants".into(), format!("multiple({})", variants.len())));
            let off = match &l.fields {
                FieldsShape::Arbitrary { offsets, .. } => offsets[0],
                _ => 0,
            };
            v.push(("tag".into(), format!("{}@{}", scalar(*tag), off)));
            v.push((
                "enc".into(),
                match tag_encoding {
                    TagEncoding::Direct => "direct".into(),
                    TagEncoding::Niche { untagged_variant, niche_variants, niche_start } => format!(
                        "niche(untagged={untagged_variant},variants={}..={},start={niche_start})",
                        niche_variants.0, niche_variants.1
                    ),
                    TagEncoding::LowBitPtr { tag_bits, tag_mask, ptr_variant_mask } => format!(
                        "lowbitptr(bits={tag_bits},mask=0x{tag_mask:x},ptrs=0x{ptr_variant_mask:x})"
                    ),
                },
            ));
            for (i, vl) in variants.iter().enumerate() {
                v.push((format!("vl{i}"), variant_text(vl)));
            }
        }
    }
    v
}

pub fn variant_text(v: &VariantLayout) -> String {
    let (class, prims) = abi(&v.backend_repr);
    let order: Vec<String> =
        v.fields_in_memory_order.iter().map(|&i| format!("{}@{}", v.field_offsets[i as usize], i)).collect();
    format!("{};{};{};[{}];{};{}", v.size, class, prims, order.join(","), niche(v.largest_niche), v.uninhabited)
}
