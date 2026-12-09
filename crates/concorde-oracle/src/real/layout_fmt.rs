//! `layout` records, part 2: the text of one layout (size, align, ABI, fields, variants, tag, niche). The grammar is in
//! FORMAT.md ("layout"); concorde-layout prints exactly the same text from its own layouts.

use rustc_abi::{
    BackendRepr, FieldIdx, FieldsShape, Float, Integer, LayoutData, Primitive, Scalar, TagEncoding, VariantIdx,
    Variants, WrappingRange,
};

type L = LayoutData<FieldIdx, VariantIdx>;

pub fn prim(p: Primitive) -> String {
    match p {
        Primitive::Int(i, s) => format!("{}{}", if s { 'i' } else { 'u' }, int_bits(i)),
        Primitive::Float(f) => match f {
            Float::F16 => "f16",
            Float::F32 => "f32",
            Float::F64 => "f64",
            Float::F128 => "f128",
        }
        .into(),
        Primitive::Pointer(_) => "ptr".into(),
    }
}

fn int_bits(i: Integer) -> u64 {
    i.size().bits()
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

/// `(class, scalars)` of a backend representation: `scalar`, `scalar_pair`, `vector`, `aggregate`, `unsized`.
pub fn abi(r: &BackendRepr) -> (&'static str, String) {
    match r {
        BackendRepr::Scalar(s) => ("scalar", scalar(*s)),
        BackendRepr::ScalarPair { a, b, b_offset } => {
            ("scalar_pair", format!("{}|{}@{}", scalar(*a), scalar(*b), b_offset.bytes()))
        }
        BackendRepr::SimdVector { element, count } => ("vector", format!("{}x{:?}", scalar(*element), count)),
        BackendRepr::SimdScalableVector { .. } => ("vector", "scalable".into()),
        BackendRepr::Memory { sized: true } => ("aggregate", "-".into()),
        BackendRepr::Memory { sized: false } => ("unsized", "-".into()),
    }
}

/// `off@idx` of the fields in memory order, comma separated, or `prim`, `union(N)`, `array(stride,count)`.
pub fn fields(f: &FieldsShape<FieldIdx>) -> String {
    match f {
        FieldsShape::Primitive => "prim".into(),
        FieldsShape::Union(n) => format!("union({n})"),
        FieldsShape::Array { stride, count } => format!("array({},{})", stride.bytes(), count),
        FieldsShape::Arbitrary { offsets, in_memory_order } => {
            let v: Vec<String> =
                in_memory_order.iter().map(|&i| format!("{}@{}", offsets[i].bytes(), i.as_usize())).collect();
            format!("[{}]", v.join(","))
        }
    }
}

/// `offset:scalar` of the largest niche, `-` if none.
pub fn niche(l: &L) -> String {
    match l.largest_niche {
        None => "-".into(),
        Some(n) => format!("{}:{}[{}]", n.offset.bytes(), prim(n.value), range(n.valid_range)),
    }
}

/// The fields of a `layout` record that come from the layout itself.
pub fn layout_fields(l: &L) -> Vec<(String, String)> {
    let (class, prims) = abi(&l.backend_repr);
    let mut v: Vec<(String, String)> = vec![
        ("size".into(), l.size.bytes().to_string()),
        ("align".into(), l.align.abi.bytes().to_string()),
        ("abi".into(), class.into()),
        ("prims".into(), prims),
        ("uninhabited".into(), l.is_uninhabited().to_string()),
        ("fields".into(), fields(&l.fields)),
        ("niche".into(), niche(l)),
    ];
    match &l.variants {
        Variants::Empty => v.push(("variants".into(), "empty".into())),
        Variants::Single { index } => v.push(("variants".into(), format!("single({})", index.as_usize()))),
        Variants::Multiple { tag, tag_encoding, tag_field, variants } => {
            v.push(("variants".into(), format!("multiple({})", variants.len())));
            let off = fields_offset(&l.fields, tag_field.as_usize());
            v.push(("tag".into(), format!("{}@{}", scalar(*tag), off)));
            v.push((
                "enc".into(),
                match tag_encoding {
                    TagEncoding::Direct => "direct".into(),
                    TagEncoding::Niche { untagged_variant, niche_variants, niche_start } => format!(
                        "niche(untagged={},variants={}..={},start={})",
                        untagged_variant.as_usize(),
                        niche_variants.start.as_usize(),
                        niche_variants.last.as_usize(),
                        niche_start
                    ),
                },
            ));
        }
    }
    v
}

fn fields_offset(f: &FieldsShape<FieldIdx>, i: usize) -> u64 {
    match f {
        FieldsShape::Arbitrary { offsets, .. } => offsets[FieldIdx::from_usize(i)].bytes(),
        _ => 0,
    }
}

/// `size;abi;fields;niche;uninhabited` of one variant of a multi-variant layout.
pub fn variant_text(v: &L) -> String {
    let (class, prims) = abi(&v.backend_repr);
    format!("{};{};{};{};{};{}", v.size.bytes(), class, prims, fields(&v.fields), niche(v), v.is_uninhabited())
}
