//! Hand-built types with known rustc answers (no oracle files, no GPU): the documented layout rules.

use concorde_layout::abi::{Integer, IntegerType};
use concorde_layout::data::{BackendRepr, FieldsShape, TagEncoding, Variants};
use concorde_layout::{Adt, AdtKind, Kind, LayoutCx, LayoutError, Repr, TyCx};
use std::rc::Rc;

#[derive(Default)]
struct Toy {
    kinds: Vec<Kind<usize>>,
}

impl Toy {
    fn add(&mut self, k: Kind<usize>) -> usize {
        self.kinds.push(k);
        self.kinds.len() - 1
    }
    fn int(&mut self, i: Integer) -> usize {
        self.add(Kind::Int(i, false))
    }
    fn adt(&mut self, kind: AdtKind, repr: Repr, variants: Vec<Vec<usize>>, discrs: Vec<u128>) -> usize {
        let a = Adt { kind, repr, variants, discrs, maybe_unsized: false, special_no_niche: false };
        self.add(Kind::Adt(Rc::new(a)))
    }
    fn structure(&mut self, repr: Repr, fields: Vec<usize>) -> usize {
        self.adt(AdtKind::Struct, repr, vec![fields], vec![])
    }
    fn dst_structure(&mut self, repr: Repr, fields: Vec<usize>) -> usize {
        let a = Adt {
            kind: AdtKind::Struct,
            repr,
            variants: vec![fields],
            discrs: vec![],
            maybe_unsized: true,
            special_no_niche: false,
        };
        self.add(Kind::Adt(Rc::new(a)))
    }
}

impl TyCx for Toy {
    type Ty = usize;
    fn kind(&mut self, t: usize) -> Kind<usize> {
        self.kinds[t].clone()
    }
    fn text(&mut self, t: usize) -> String {
        format!("#{t}")
    }
}

fn offsets(l: &concorde_layout::Layout) -> Vec<u64> {
    match &l.fields {
        FieldsShape::Arbitrary { offsets, .. } => offsets.clone(),
        _ => vec![],
    }
}

#[test]
fn struct_reordering_and_repr_c() {
    let mut t = Toy::default();
    let (u8_, u16_, u32_) = (t.int(Integer::I8), t.int(Integer::I16), t.int(Integer::I32));
    let rust = t.structure(Repr::default(), vec![u8_, u32_, u16_]);
    let c = t.structure(Repr { c: true, ..Repr::default() }, vec![u8_, u32_, u16_]);
    let packed = t.structure(Repr { pack: Some(1), ..Repr::default() }, vec![u8_, u32_, u16_]);
    let aligned = t.structure(Repr { align: Some(16), ..Repr::default() }, vec![u8_]);
    let mut cx = LayoutCx::new(t);
    let l = cx.layout_of(rust).unwrap();
    assert_eq!((l.size, l.align, offsets(&l)), (8, 4, vec![6, 0, 4]));
    let l = cx.layout_of(c).unwrap();
    assert_eq!((l.size, l.align, offsets(&l)), (12, 4, vec![0, 4, 8]));
    let l = cx.layout_of(packed).unwrap();
    assert_eq!((l.size, l.align), (7, 1));
    let l = cx.layout_of(aligned).unwrap();
    assert_eq!((l.size, l.align), (16, 16));
}

#[test]
fn niches_and_tags() {
    let mut t = Toy::default();
    let u8_ = t.int(Integer::I8);
    let r = t.add(Kind::Ref(u8_));
    let unit = t.add(Kind::Tuple(vec![]));
    let opt_ref = t.adt(AdtKind::Enum, Repr::default(), vec![vec![], vec![r]], vec![0, 1]);
    let abc = t.adt(AdtKind::Enum, Repr::default(), vec![vec![], vec![], vec![]], vec![0, 1, 2]);
    let ru32 = Repr { int: Some(IntegerType::Fixed(Integer::I32, false)), ..Repr::default() };
    let e32 = t.adt(AdtKind::Enum, ru32, vec![vec![], vec![]], vec![0, 1]);
    let neg = t.adt(AdtKind::Enum, Repr::default(), vec![vec![], vec![]], vec![(-1i64) as u64 as u128, 1]);
    let opt_u8 = t.adt(AdtKind::Enum, Repr::default(), vec![vec![], vec![u8_]], vec![0, 1]);
    let opt_unit = t.adt(AdtKind::Enum, Repr::default(), vec![vec![], vec![unit]], vec![0, 1]);
    let mut cx = LayoutCx::new(t);
    let l = cx.layout_of(opt_ref).unwrap();
    assert_eq!(l.size, 8);
    let Variants::Multiple { tag_encoding, .. } = &l.variants else { panic!() };
    assert!(matches!(tag_encoding, TagEncoding::Niche { untagged_variant: 1, niche_start: 0, .. }));
    let l = cx.layout_of(abc).unwrap();
    assert_eq!((l.size, l.align), (1, 1));
    assert!(matches!(l.backend_repr, BackendRepr::Scalar(_)));
    assert_eq!(cx.layout_of(e32).unwrap().size, 4);
    let Variants::Multiple { tag, .. } = &cx.layout_of(neg).unwrap().variants else { panic!() };
    assert_eq!((tag.size(), tag.valid_range().start, tag.valid_range().end), (1, 255, 1));
    // `Option<u8>`: a u8 tag and a u8 payload make a scalar pair of two bytes.
    let l = cx.layout_of(opt_u8).unwrap();
    assert_eq!((l.size, l.align), (2, 1));
    assert!(matches!(l.backend_repr, BackendRepr::ScalarPair { .. }));
    // `Option<()>`: a bool-like tag.
    assert_eq!(cx.layout_of(opt_unit).unwrap().size, 1);
}

#[test]
fn pointers_arrays_unions_and_zsts() {
    let mut t = Toy::default();
    let (u8_, u16_) = (t.int(Integer::I8), t.int(Integer::I16));
    let slice = t.add(Kind::Slice(u8_));
    let dynt = t.add(Kind::Dyn);
    let (rs, rd, rp) = (t.add(Kind::Ref(slice)), t.add(Kind::Ref(dynt)), t.add(Kind::RawPtr(u8_)));
    let arr = t.add(Kind::Array(u16_, Some(3)));
    let never = t.add(Kind::Never);
    let un = t.adt(AdtKind::Union, Repr::default(), vec![vec![u8_, arr]], vec![]);
    let unit = t.add(Kind::Tuple(vec![]));
    let zst = t.structure(Repr::default(), vec![unit, unit]);
    let uninh = t.structure(Repr::default(), vec![u8_, never]);
    let mut cx = LayoutCx::new(t);
    for (t, size) in [(rs, 16), (rd, 16), (rp, 8), (arr, 6), (un, 6), (zst, 0)] {
        assert_eq!(cx.layout_of(t).unwrap().size, size, "type {t}");
    }
    assert!(matches!(cx.layout_of(rs).unwrap().backend_repr, BackendRepr::ScalarPair { .. }));
    assert!(cx.layout_of(uninh).unwrap().uninhabited);
    assert!(cx.layout_of(never).unwrap().uninhabited);
    assert!(cx.layout_of(slice).is_ok_and(|l| l.is_unsized()));
}

#[test]
fn struct_dst_layouts() {
    let mut t = Toy::default();
    let (u8_, u32_) = (t.int(Integer::I8), t.int(Integer::I32));
    let unit = t.add(Kind::Tuple(vec![]));
    let slice_u8 = t.add(Kind::Slice(u8_));
    let dyn_t = t.add(Kind::Dyn);
    let md_slice = t.dst_structure(Repr { transparent: true, ..Repr::default() }, vec![slice_u8]);
    let wrap_rust = t.dst_structure(Repr::default(), vec![u8_, u32_, md_slice]);
    let wrap_c = t.dst_structure(Repr { c: true, ..Repr::default() }, vec![u8_, u32_, md_slice]);
    let wrap_dyn = t.dst_structure(Repr::default(), vec![u32_, dyn_t]);
    let ref_wrap_slice = t.add(Kind::Ref(wrap_rust));
    let ref_wrap_dyn = t.add(Kind::Ref(wrap_dyn));
    // Unsized field not in tail position (even followed only by a ZST) and unsized field in a Sized struct both error.
    let non_tail = t.dst_structure(Repr::default(), vec![md_slice, unit]);
    let always_sized = t.structure(Repr::default(), vec![u32_, md_slice]);

    let mut cx = LayoutCx::new(t);
    let l = cx.layout_of(md_slice).unwrap();
    assert!(l.is_unsized());
    assert_eq!((l.size, l.align, offsets(&l)), (0, 1, vec![0]));

    let l = cx.layout_of(wrap_rust).unwrap();
    assert!(l.is_unsized());
    assert_eq!((l.size, l.align, offsets(&l)), (8, 4, vec![4, 0, 5]));

    let l = cx.layout_of(wrap_c).unwrap();
    assert!(l.is_unsized());
    assert_eq!((l.size, l.align, offsets(&l)), (8, 4, vec![0, 4, 8]));

    for r in [ref_wrap_slice, ref_wrap_dyn] {
        let l = cx.layout_of(r).unwrap();
        assert_eq!((l.size, l.align), (16, 8));
        assert!(matches!(l.backend_repr, BackendRepr::ScalarPair { .. }));
    }

    assert_eq!(cx.layout_of(non_tail).unwrap_err(), LayoutError::UnexpectedUnsized);
    assert_eq!(cx.layout_of(always_sized).unwrap_err(), LayoutError::UnexpectedUnsized);
}

#[test]
fn nested_adt_error_context() {
    let mut t = Toy::default();
    let u32_ = t.int(Integer::I32);
    let bad = t.add(Kind::Bad("error type (error)".into()));
    let inner = t.structure(Repr::default(), vec![u32_, bad]);
    let outer = t.structure(Repr::default(), vec![u32_, inner]);
    let en = t.adt(AdtKind::Enum, Repr::default(), vec![vec![u32_], vec![u32_, bad]], vec![0, 1]);

    let mut cx = LayoutCx::new(t);
    assert_eq!(
        cx.layout_of(outer).unwrap_err(),
        LayoutError::Unsupported(format!("error type (error) in field 1 of #{inner}"))
    );
    assert_eq!(
        cx.layout_of(en).unwrap_err(),
        LayoutError::Unsupported(format!("error type (error) in field 1.1 of #{en}"))
    );
}

#[test]
fn foreign_tail_dst_layouts() {
    let mut t = Toy::default();
    let (u64_, u32_) = (t.int(Integer::I64), t.int(Integer::I32));
    let foreign = t.add(Kind::Foreign);
    let raw_list = t.dst_structure(Repr { c: true, ..Repr::default() }, vec![u64_, u32_, foreign]);
    let ref_raw = t.add(Kind::Ref(raw_list));
    let ptr_raw = t.add(Kind::RawPtr(raw_list));
    let non_tail = t.dst_structure(Repr { c: true, ..Repr::default() }, vec![foreign, u32_]);

    let mut cx = LayoutCx::new(t);
    let l = cx.layout_of(raw_list).unwrap();
    assert!(l.is_unsized());
    assert_eq!((l.size, l.align, offsets(&l)), (16, 8, vec![0, 8, 12]));

    for p in [ref_raw, ptr_raw] {
        let l = cx.layout_of(p).unwrap();
        assert!(l.is_sized());
        assert_eq!((l.size, l.align), (8, 8));
        assert!(matches!(l.backend_repr, BackendRepr::Scalar(_)));
    }
    assert_eq!(cx.layout_of(non_tail).unwrap_err(), LayoutError::UnexpectedUnsized);
}
