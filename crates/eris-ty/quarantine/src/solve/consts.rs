//! Constants of the trait solver shared by the host code and the shaders (`msl_header` renders them as `#define`s).

/// Goal operations (bits 24.. of key word 0; the low 24 bits are a def where the operation has one).
pub mod op {
    /// Select a candidate for `Self: Trait<Args>`. Key `(TRAIT | trait, args list, env, 0)`.
    pub const TRAIT: u32 = 1;
    /// Normalize `<Self as Trait<Args>>::Name<Own>`. Key `(PROJ | item, args list, env, 0)`.
    pub const PROJ: u32 = 2;
    /// Normalize every alias inside a type. Key `(NORM_TY, type, env, 0)`.
    pub const NORM_TY: u32 = 3;
    /// Normalize every alias inside a list. Key `(NORM_LIST, list, env, layout)`.
    pub const NORM_LIST: u32 = 4;
    /// Substitute generic arguments into a type. Key `(SUBST_TY, type, args list, 0)`.
    pub const SUBST_TY: u32 = 5;
    /// Substitute into a list. Key `(SUBST_LIST, list, args list, layout)`.
    pub const SUBST_LIST: u32 = 6;
    /// Evaluate the nested obligations of one candidate of a goal. Key `(CANDEVAL, goal id, candidate, 0)`.
    pub const CANDEVAL: u32 = 7;
    /// Evaluate a trait goal completely (selection plus nested obligations). Key like `TRAIT`.
    pub const EVAL: u32 = 8;
    pub const NAMES: [&str; 9] = ["?", "trait", "proj", "norm_ty", "norm_list", "subst_ty", "subst_list", "candeval", "eval"];
}

/// Layouts of lists (key word 3 of list operations): which elements are types or consts.
pub mod layout {
    /// Every element is a type or a tagged const.
    pub const PLAIN: u32 = 0;
    /// `FN_PTR` list: element 0 is the header word.
    pub const FNPTR: u32 = 1;
    /// `DYN` list: `[principal, #autos, autos.., #args, args.., #bindings, (item, term)..]`.
    pub const DYN: u32 = 2;
}

/// Result status (low byte of `gres.x`).
pub mod rs {
    /// Not computed yet.
    pub const NONE: u32 = 0;
    /// Solved: a candidate was selected / the result term is valid.
    pub const OK: u32 = 1;
    /// Cannot be decided yet (inference variable involved, several candidates apply).
    pub const AMBIG: u32 = 2;
    /// No solution: no candidate applies.
    pub const NO: u32 = 3;
    /// This stage cannot answer (unsupported construct or a capacity was exceeded); `gres.w` says why.
    pub const ERR: u32 = 4;
    /// Projection with no impl to normalize through (a rigid alias, e.g. of a type parameter): the term is the
    /// alias itself.
    pub const RIGID: u32 = 5;
    pub const NAMES: [&str; 6] = ["none", "ok", "ambig", "no", "err", "rigid"];
}

/// Bits of `gres.x` above the status byte.
pub mod rf {
    /// Candidate kind in bits 8..12 (`cand::*`).
    pub const CAND_SHIFT: u32 = 8;
    /// An auto trait assumed to hold (never evaluated).
    pub const AUTO_ASSUMED: u32 = 1 << 12;
    /// The result depends on an unresolved inference variable (selection would bind variables).
    pub const BINDS_VARS: u32 = 1 << 13;
    /// Selected without evaluating nested obligations (single candidate shortcut).
    pub const LAZY: u32 = 1 << 14;
    /// The nested obligations of the selected candidate were evaluated and hold.
    pub const EVALUATED: u32 = 1 << 15;
    /// Reason of an `rs::ERR` in bits 16..: `why::*`.
    pub const WHY_SHIFT: u32 = 16;
}

/// Candidate kinds (`gres.x >> 8 & 15` of trait goals; high nibble of a candidate id).
pub mod cand {
    pub const NONE: u32 = 0;
    pub const IMPL: u32 = 1;
    pub const ENV: u32 = 2;
    pub const BUILTIN: u32 = 3;
    pub const OBJECT: u32 = 4;
    pub const AUTO: u32 = 5;
    pub const NAMES: [&str; 6] = ["none", "impl", "env", "builtin", "object", "auto"];
}

/// Reasons of `rs::ERR`.
pub mod why {
    pub const NONE: u32 = 0;
    /// More candidates than the per-goal slots, or a list longer than the element cap.
    pub const CAPACITY: u32 = 1;
    /// An impl with more than 16 parameters.
    pub const MANY_PARAMS: u32 = 2;
    /// A type this stage does not handle (error, unsupported, opaque, coroutine).
    pub const UNSUPPORTED_TY: u32 = 3;
    /// Impl parameters not bound by the header and not yet inferable (needs nested projection bindings).
    pub const UNBOUND: u32 = 4;
    /// A dependency finished with an error.
    pub const CHILD: u32 = 5;
    /// A builtin the solver does not implement.
    pub const BUILTIN: u32 = 6;
    /// Dependency cycle (no progress).
    pub const CYCLE: u32 = 7;
    pub const NAMES: [&str; 8] = ["none", "capacity", "many-params", "unsupported-ty", "unbound", "child", "builtin", "cycle"];
}

/// Lang items the solver looks up by def: `lang_kind[def]` is the index + 1 into `LANG` (0 for none).
pub const LANG: [&str; 28] = [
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
    pub const FREEZE: u32 = 20;
    pub const UNPIN: u32 = 21;
    pub const BOX: u32 = 22;
    pub const MANUALLY_DROP: u32 = 23;
    pub const PHANTOM_DATA: u32 = 24;
}

/// Layout of the per-def table `dx` (4 words): type_of, lang kind, first predicate row (sorted), predicate row count.
/// `dy`: generics total, own count, flags, spare.
pub mod dyf {
    /// Trait is an `auto trait`.
    pub const AUTO: u32 = 1;
    /// Trait has a `rustc_coinductive` attribute.
    pub const COINDUCTIVE: u32 = 2;
    /// Impl / assoc item sits in a trait (1) or in an impl (2) (assoc items).
    pub const IN_TRAIT: u32 = 4;
    pub const IN_IMPL: u32 = 8;
    /// Assoc fn with a `default` / trait item with a body or value.
    pub const HAS_VALUE: u32 = 16;
}

/// Per-goal child request slots per step (`R` in the shaders) and per-element caps.
pub const R: usize = 8;
/// Elements of a list one fold goal handles (`MAXE`).
pub const MAXE: usize = 40;
/// Candidates per trait goal (`MAXC`).
pub const MAXC: usize = 8;
/// Impl parameters (`MAXP`).
pub const MAXP: usize = 16;

/// The MSL header of the solver libraries: the crate header (`header::msl_header`) plus every constant above.
pub fn msl_header() -> String {
    let mut s = crate::header::msl_header();
    let mut def = |name: &str, v: u64| s.push_str(&format!("#define {name} {v}u\n"));
    for (i, n) in op::NAMES.iter().enumerate().skip(1) {
        def(&format!("OP_{}", n.to_uppercase()), i as u64);
    }
    for (i, n) in rs::NAMES.iter().enumerate() {
        def(&format!("RS_{}", n.to_uppercase()), i as u64);
    }
    for (n, v) in [
        ("RF_CAND_SHIFT", rf::CAND_SHIFT),
        ("RF_AUTO", rf::AUTO_ASSUMED),
        ("RF_BINDS", rf::BINDS_VARS),
        ("RF_LAZY", rf::LAZY),
        ("RF_EVAL", rf::EVALUATED),
        ("RF_WHY_SHIFT", rf::WHY_SHIFT),
    ] {
        def(n, v as u64);
    }
    for (i, n) in cand::NAMES.iter().enumerate().skip(1) {
        def(&format!("CAND_{}", n.to_uppercase()), i as u64);
    }
    for (i, n) in why::NAMES.iter().enumerate().skip(1) {
        def(&format!("WHY_{}", n.to_uppercase().replace('-', "_")), i as u64);
    }
    for (n, v) in [
        ("DYF_AUTO", dyf::AUTO),
        ("DYF_COINDUCTIVE", dyf::COINDUCTIVE),
        ("DYF_IN_TRAIT", dyf::IN_TRAIT),
        ("DYF_IN_IMPL", dyf::IN_IMPL),
        ("DYF_HAS_VALUE", dyf::HAS_VALUE),
        ("IF_NEG", crate::index::iflag::NEG),
        ("IF_ERROR", crate::index::iflag::ERROR),
        ("IF_DEFAULT_IMPL", crate::index::iflag::DEFAULT_IMPL),
        ("IF_DEFAULT_ITEMS", crate::index::iflag::DEFAULT_ITEMS),
    ] {
        def(n, v as u64);
    }
    for (n, v) in [("R_SLOTS", R), ("MAXE", MAXE), ("MAXC", MAXC), ("MAXP", MAXP)] {
        def(n, v as u64);
    }
    for (n, v) in [
        ("SIZED", lk::SIZED),
        ("META_SIZED", lk::META_SIZED),
        ("POINTEE_SIZED", lk::POINTEE_SIZED),
        ("COPY", lk::COPY),
        ("CLONE", lk::CLONE),
        ("FN", lk::FN),
        ("FN_MUT", lk::FN_MUT),
        ("FN_ONCE", lk::FN_ONCE),
        ("TUPLE", lk::TUPLE),
        ("POINTEE", lk::POINTEE),
        ("DISCR_KIND", lk::DISCR_KIND),
        ("DESTRUCT", lk::DESTRUCT),
        ("UNSIZE", lk::UNSIZE),
        ("COERCE_UNSIZED", lk::COERCE_UNSIZED),
        ("DROP", lk::DROP),
        ("FN_ONCE_OUTPUT", lk::FN_ONCE_OUTPUT),
        ("METADATA_TYPE", lk::METADATA_TYPE),
        ("DISCRIMINANT_TYPE", lk::DISCRIMINANT_TYPE),
        ("DYN_METADATA", lk::DYN_METADATA),
        ("FREEZE", lk::FREEZE),
        ("UNPIN", lk::UNPIN),
        ("BOX", lk::BOX),
        ("MANUALLY_DROP", lk::MANUALLY_DROP),
        ("PHANTOM_DATA", lk::PHANTOM_DATA),
    ] {
        def(&format!("LK_{n}"), v as u64);
    }
    let (mut text, mut off) = (Vec::new(), vec![0usize]);
    for n in LANG {
        text.extend_from_slice(n.as_bytes());
        off.push(text.len());
    }
    s.push_str(&format!(
        "constant uchar LANG2_TEXT[] = {{{}}};\nconstant uint LANG2_OFF[] = {{{}}};\n#define N_LANG2 {}u\n",
        text.iter().map(|b| b.to_string()).collect::<Vec<_>>().join(","),
        off.iter().map(|b| b.to_string()).collect::<Vec<_>>().join(","),
        LANG.len()
    ));
    s
}
