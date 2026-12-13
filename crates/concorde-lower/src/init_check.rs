//! `assert_inhabited`, `assert_zero_valid` and `assert_mem_uninitialized_valid` (what `MaybeUninit::assume_init`,
//! `mem::zeroed` and `mem::uninitialized` check first): rustc's `check_validity_requirement`, decided per instance
//! as rustc's codegen does, in its lax form (`might_permit_raw_init_lax`; `-Zstrict-init-checks` is not supported).
//! A type that fails calls `panic_nounwind` with rustc's message, which prints it and aborts.

use crate::R;
use crate::cx::Cx;
use crate::expr::V;
use crate::fx::Fx;
use concorde_codegen::opcodes::*;
use concorde_layout::abi::Scalar;
use concorde_layout::data::{BackendRepr, FieldsShape, Variants};
use concorde_layout::tycx::Kind;
use concorde_ty::consts::{tk, ty};

/// What the value must be valid as: inhabited, all zero bytes, or all bytes `0x01` (rustc's mitigation for
/// `mem::uninitialized`).
#[derive(Clone, Copy, PartialEq)]
enum Req {
    Inhabited,
    Zero,
    Fill01,
}

impl Fx<'_, '_, '_> {
    /// The intrinsic `name` for the type `t`: nothing when `t` passes, else the panic.
    pub fn init_check(&mut self, name: &str, t: u32) -> R<V> {
        let Some(msg) = self.cx.init_check_msg(name, t)? else { return Ok(V::Zst) };
        let off = self.cx.rodata(self.b.m, msg.as_bytes());
        let p = self.tmp(TY_PTR);
        self.b.global_addr(p, true, off);
        let n = self.konst(TY_I64, msg.len() as u64);
        let s = self.fat_v(p, n);
        let st = self.cx.tcx().mk(tk::REF, ty::STR, 0);
        let def = self.cx.f.def("core::panicking::panic_nounwind").ok_or("no core::panicking::panic_nounwind")?;
        self.call_def(def, vec![], vec![(s, st)], ty::NEVER)?;
        Ok(V::Zst)
    }
}

impl Cx<'_> {
    /// The message of rustc's panic when the check `name` fails for `t`, `None` when it passes.
    pub fn init_check_msg(&mut self, name: &str, t: u32) -> R<Option<String>> {
        let req = match name {
            "assert_inhabited" => Req::Inhabited,
            "assert_zero_valid" => Req::Zero,
            _ => Req::Fill01,
        };
        let uninhabited = self.tl(t)?.l.uninhabited;
        if !uninhabited && (req == Req::Inhabited || self.permits_raw_init(t, req, 0)?) {
            return Ok(None);
        }
        // (rustc prints the type with full paths, the local crate's without its name.)
        let krate = self.prov.refs.corpus.specs.get(self.user_krate as usize).map(|s| s.name.clone());
        let mut name = self.type_name(t);
        if let Some(k) = krate {
            name = strip_crate(&name, &k);
        }
        Ok(Some(if uninhabited {
            format!("attempted to instantiate uninhabited type `{name}`")
        } else if req == Req::Zero {
            format!("attempted to zero-initialize type `{name}`, which is invalid")
        } else {
            format!("attempted to leave type `{name}` uninitialized, which is invalid")
        }))
    }

    /// `might_permit_raw_init_lax`: the scalars of `t`'s representation accept the bytes, a reference or box points
    /// at nothing that needs alignment or size, and so do its fields (not an array's elements, a union's fields or
    /// the variants of an enum with several: only their tag).
    fn permits_raw_init(&mut self, t: u32, req: Req, depth: u32) -> R<bool> {
        if depth > 64 {
            return Ok(true);
        }
        let tl = self.tl(t)?;
        let l = &tl.l;
        let allows = |s: Scalar| {
            let v = match req {
                Req::Zero => 0u128,
                _ => (1..s.size()).fold(1u128, |v, _| (v << 8) | 1),
            };
            let r = s.valid_range();
            if r.start <= r.end { r.start <= v && v <= r.end } else { r.start <= v || v <= r.end }
        };
        if l.uninhabited {
            return Ok(false);
        }
        let ok = match l.backend_repr {
            BackendRepr::Scalar(s) => allows(s),
            BackendRepr::ScalarPair { a, b, .. } => allows(a) && allows(b),
            BackendRepr::SimdVector { element, count } => count == 0 || allows(element),
            BackendRepr::Memory { .. } => true,
        };
        if !ok {
            return Ok(false);
        }
        // A reference or box (rustc's `builtin_deref`): the fake pointer is neither aligned nor dereferenceable.
        let pointee = match self.tkind(t) {
            tk::REF | tk::REF_MUT => self.pointee(t),
            _ => self.box_inner(t),
        };
        if let Some(p) = pointee {
            let (size, align) = self.min_size_align(p);
            if align > 1 || size > 0 {
                return Ok(false);
            }
        }
        if matches!(self.tkind(t), tk::REF | tk::REF_MUT | tk::PTR_CONST | tk::PTR_MUT) {
            // A wide pointer's fields are its thin self and its metadata; a vtable is a `&[usize; N]`, which fails
            // the alignment check.
            let p = self.pointee(t);
            return Ok(!(self.is_fat(t) && p.is_some_and(|p| self.dyn_tail_of(p))));
        }
        let fields = match (&l.fields, &l.variants) {
            (FieldsShape::Arbitrary { .. }, Variants::Multiple { tag, .. }) => return Ok(allows(*tag)),
            (FieldsShape::Arbitrary { offsets, .. }, Variants::Single { index }) => {
                let n = offsets.len();
                let tys = match self.kind_of(t) {
                    Kind::Adt(a) => a.variants.get(*index).cloned().unwrap_or_default(),
                    Kind::Tuple(v) | Kind::Closure(v) => v,
                    _ => vec![],
                };
                tys.into_iter().take(n).collect()
            }
            (_, Variants::Empty) => return Ok(false),
            _ => vec![],
        };
        for f in fields {
            // A pattern-typed field (`NonZeroU32Inner`, `u32 is 1..`): its range, then its base type.
            if let Kind::Pat(_, r) = self.kind_of(f) {
                let base = self.lc.tcx.unpat(f);
                let s = self.tl(base)?.l.backend_repr;
                if let BackendRepr::Scalar(s) = s
                    && !allows(Scalar::Initialized { value: s.primitive(), valid_range: r })
                {
                    return Ok(false);
                }
                continue;
            }
            if !self.permits_raw_init(f, req, depth + 1)? {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// Whether the unsized tail of `t` is a trait object (`Fx::dyn_tail`).
    fn dyn_tail_of(&mut self, t: u32) -> bool {
        let mut t = t;
        for _ in 0..64 {
            match self.kind_of(t) {
                Kind::Dyn => return true,
                Kind::Adt(a) if a.variants.len() == 1 && !a.variants[0].is_empty() => {
                    t = *a.variants[0].last().unwrap()
                }
                Kind::Tuple(v) if !v.is_empty() => t = *v.last().unwrap(),
                _ => return false,
            }
        }
        false
    }

    /// Size and alignment of a pointee as rustc lays it out: an unsized one's sized part (a slice, `str` and a trait
    /// object are empty, the slice aligned as its element).
    fn min_size_align(&mut self, p: u32) -> (u64, u64) {
        match self.kind_of(p) {
            Kind::Dyn | Kind::Str => return (0, 1),
            Kind::Slice(e) => return (0, self.tl(e).map_or(1, |l| l.l.align)),
            _ => {}
        }
        match self.tl(p) {
            Ok(l) => (l.l.size, l.l.align),
            // (Not laid out here: taken as needing both.)
            Err(_) => (1, 1),
        }
    }
}

/// `name` with the paths of crate `krate` written from its root (`krate::Foo` as `Foo`).
fn strip_crate(name: &str, krate: &str) -> String {
    let pre = format!("{krate}::");
    let mut out = String::with_capacity(name.len());
    let mut i = 0;
    while i < name.len() {
        let rest = &name[i..];
        let boundary = i == 0 || !name[..i].ends_with(|c: char| c.is_alphanumeric() || c == '_' || c == ':');
        if boundary && rest.starts_with(&pre) {
            i += pre.len();
            continue;
        }
        let c = rest.chars().next().unwrap();
        out.push(c);
        i += c.len_utf8();
    }
    out
}
