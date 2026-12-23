//! Pre-lowering `ShapeKey` polymorphization analysis (`compute_poly_param_mask`): detects generic functions whose
//! body depends strictly on physical layout (`size, align, Primitive, valid_range`) and never on reflection, trait
//! dispatch, or panics, plus `POLY_DROP_FREE` / `POLY_NICHE_FREE` flags for wider drop/niche-independent erasure.

use concorde_check::ast::k;
use concorde_check::cx::Adj;
use concorde_check::typed::TypedBody;
use concorde_resolve::consts::{dk, res};

use crate::shared::ab;

use super::{body_has_panic_or_backtrace, classify_body_info, is_panic_or_backtrace_path, is_syntax_only_kind};

/// Bit 30 of `Shared::poly_mask`: body never owns, drops, or assigns a `PARAM`-containing type and never queries
/// `needs_drop`, so `needs_drop(t) == true` type args (e.g. `Box<T>`, `Arc<T>`, `String`, `Vec<T>`) can canonicalize.
pub(crate) const POLY_DROP_FREE: u32 = 1 << 30;
/// Bit 29 of `Shared::poly_mask`: every `PARAM`-containing ADT in the body/signature is niche-independent (`&T`,
/// `*const T`, `NonNull<T>`, `Unique<T>`, `Vec<T>`, `RawVec<T>`, `Box<T>`, `PhantomData<T>`, `ManuallyDrop<T>`,
/// `MaybeUninit<T>`, `Pin<T>`, `slice::Iter<T>`, `Option<&T>`), so `largest_niche` of `T` is unobservable.
pub(crate) const POLY_NICHE_FREE: u32 = 1 << 29;
/// Bits `0..29` of `Shared::poly_mask`: erasable generic parameter indices (`0..=28`).
pub(crate) const POLY_PARAM_BITS: u32 = (1 << 29) - 1;

/// Known layout/pointer-only `core` helpers whose behavior depends strictly on physical `(size, align, Primitive,
/// valid_range, !needs_drop)` and never on `TypeId`/`type_name` or trait dispatch on `T`.
#[inline]
pub(super) fn is_safe_poly_ptr_builtin(path: &str) -> bool {
    const PTR_OPS: &[&str] = &[
        "add", "sub", "offset", "wrapping_add", "wrapping_sub", "wrapping_offset", "byte_add", "byte_sub",
        "byte_offset", "wrapping_byte_add", "wrapping_byte_sub", "wrapping_byte_offset", "is_null", "cast",
        "cast_const", "cast_mut", "addr", "with_addr", "read", "read_unaligned", "write", "write_unaligned",
        "copy_to", "copy_to_nonoverlapping", "copy_from", "copy_from_nonoverlapping", "sub_ptr", "offset_from",
        "byte_offset_from", "is_aligned", "align_offset",
    ];
    const TABLE: &[(&str, &[&str])] = &[
        ("core::ptr::non_null::", &[
            "as_ptr", "as_ref", "as_mut", "new_unchecked", "new", "cast", "dangling", "add", "sub", "offset",
            "byte_add", "byte_sub", "byte_offset", "addr", "from_ref", "from_mut", "read", "write",
            "copy_to", "copy_to_nonoverlapping", "copy_from", "copy_from_nonoverlapping", "offset_from",
            "sub_ptr", "as_slice_len", "as_non_null_ptr", "slice_from_raw_parts",
        ]),
        ("core::ptr::unique::", &["as_ptr", "as_non_null_ptr", "new_unchecked", "dangling", "cast"]),
        ("core::ptr::const_ptr::", PTR_OPS),
        ("core::ptr::mut_ptr::", PTR_OPS),
        ("core::ptr::", &[
            "null", "null_mut", "dangling", "dangling_mut", "from_ref", "from_mut", "addr_eq",
            "slice_from_raw_parts", "slice_from_raw_parts_mut", "read", "read_unaligned", "write",
            "write_unaligned", "copy", "copy_nonoverlapping", "swap", "swap_nonoverlapping", "write_bytes",
        ]),
        ("core::pin::", &["new_unchecked", "as_ref", "as_mut", "get_ref", "get_unchecked_mut"]),
        ("core::mem::manually_drop::", &["new", "into_inner"]),
        ("core::mem::maybe_uninit::", &[
            "new", "uninit", "as_ptr", "as_mut_ptr", "assume_init", "write", "assume_init_read",
            "assume_init_ref", "assume_init_mut",
        ]),
        ("core::mem::", &[
            "size_of", "align_of", "needs_drop", "forget", "replace", "swap", "transmute_copy",
            "size_of_val", "align_of_val",
        ]),
        ("core::slice::", &[
            "len", "is_empty", "as_ptr", "as_mut_ptr", "as_ptr_range", "as_mut_ptr_range", "from_raw_parts",
            "from_raw_parts_mut", "iter", "iter_mut", "first", "last", "get_unchecked", "get_unchecked_mut",
            "as_chunks_unchecked",
        ]),
        ("alloc::vec::", &["len", "is_empty", "capacity", "as_ptr", "as_mut_ptr", "as_slice", "as_mut_slice"]),
        ("alloc::raw_vec::", &["ptr", "capacity"]),
        ("alloc::boxed::", &["as_ptr", "as_mut_ptr", "into_raw"]),
        ("core::option::", &["is_some", "is_none", "as_ref", "as_mut", "take", "replace", "copied", "ok_or"]),
        ("core::result::", &["is_ok", "is_err", "as_ref", "as_mut", "ok", "err", "copied"]),
        ("core::hint::", &["likely", "unlikely", "cold_path", "unreachable_unchecked", "black_box"]),
        ("core::intrinsics::", &[
            "size_of", "min_align_of", "needs_drop", "copy", "copy_nonoverlapping", "write_bytes",
            "forget", "black_box", "likely", "unlikely", "cold_path", "unreachable", "assume", "offset",
            "arith_offset", "ptr_offset_from", "ptr_offset_from_unsigned", "read_via_copy", "write_via_move",
        ]),
    ];
    let name = path.rsplit("::").next().unwrap_or("");
    TABLE.iter().find(|&&(pre, _)| path.starts_with(pre)).is_some_and(|&(_, names)| names.contains(&name))
}

/// Pure marker traits whose satisfaction is preserved identically by physical-layout canonicalization (`ShapeKey`).
fn is_poly_marker_trait(cx: &crate::cx::Cx<'_>, trait_def: u32) -> bool {
    use concorde_ty::solve_cpu::consts::lk;
    if let Some(&l) = cx.w.lang.get(trait_def as usize) {
        if matches!(l as u32, lk::SIZED | lk::META_SIZED | lk::POINTEE_SIZED | lk::COPY | lk::DESTRUCT) {
            return true;
        }
    }
    matches!(
        cx.path_str(trait_def),
        "core::marker::Send" | "core::marker::Sync" | "core::marker::Unpin" | "core::marker::Freeze"
    )
}

/// Clears every `tk::PARAM(idx)` bit in `mask` reachable from type `t` (returns `false` on unwalkable/const terms).
fn clear_ty_params(tcx: &concorde_ty::solve_cpu::Tcx, t: u32, mask: &mut u32, depth: u32) -> bool {
    use concorde_ty::consts::{CONST_TAG, tk};
    if t == 0 || t == u32::MAX {
        return true;
    }
    if t & CONST_TAG != 0 {
        return false;
    }
    if depth > 16 || (t as usize) >= tcx.n_ents() {
        return false;
    }
    let e = tcx.ent(t);
    if e[0] == tk::PARAM {
        if e[1] < 29 {
            *mask &= !(1u32 << e[1]);
        }
        return true;
    }
    let mut kids = Vec::new();
    tcx.kids(t, &mut kids);
    for k in kids {
        if !clear_ty_params(tcx, k, mask, depth + 1) {
            return false;
        }
    }
    true
}

/// Computes the per-parameter erasability bitmask (`bits 0..29`) from `def`'s header, ABI, attributes, and predicates
/// (allowing `OUTLIVES` + pure marker traits; clearing any parameter constrained by a non-marker trait or projection).
fn def_poly_header_mask(cx: &mut crate::cx::Cx<'_>, def: u32) -> u32 {
    use concorde_ty::consts::pk;
    let n_gen = cx.w.gen_total.get(def as usize).copied().unwrap_or(0) as usize;
    if n_gen == 0 || n_gen > 29 || (def as usize) >= cx.w.defs.len() {
        return 0;
    }
    let path = cx.path_str(def);
    if path.starts_with("core::any::") || path.starts_with("core::intrinsics::") || path.contains("type_name") || path.contains("type_id") {
        return 0;
    }
    if !matches!(cx.abi_name(def), None | Some("Rust" | "rust-cold")) {
        return 0;
    }
    let parent = cx.w.parent(def);
    let pk_parent = cx.w.kind(parent);
    if pk_parent == dk::TRAIT {
        return 0;
    }
    if pk_parent == dk::IMPL {
        let tr = cx.w.impl_trait.get(parent as usize).copied().unwrap_or(concorde_ty::consts::NONE);
        if tr != concorde_ty::consts::NONE && cx.path_str(tr) == "core::any::Any" {
            return 0;
        }
    }
    let _ = cx.item_attr(def, "no_mangle");
    if cx.sh.bits(def) & (ab::H_NO_MANGLE | ab::H_EXPORT_NAME | ab::H_STD_INTERNAL | ab::H_INTRINSIC) != 0 {
        return 0;
    }
    let mut mask = (1u32 << n_gen) - 1;
    let owners = if pk_parent == dk::IMPL { [def, parent] } else { [def, u32::MAX] };
    for owner in owners {
        if owner == u32::MAX {
            continue;
        }
        let preds = cx.w.preds_of(owner);
        let tcx = &cx.lc.tcx.solver.tcx;
        for p in preds {
            match p.kind {
                pk::HOST => {}
                pk::TRAIT if !p.neg => {
                    if is_poly_marker_trait(cx, p.b) {
                        continue;
                    }
                    if p.a == 0 {
                        return 0;
                    }
                    for &arg in tcx.list(p.a) {
                        if !clear_ty_params(tcx, arg, &mut mask, 0) {
                            return 0;
                        }
                    }
                }
                pk::PROJ if !p.neg => {
                    if !clear_ty_params(tcx, p.a, &mut mask, 0) || !clear_ty_params(tcx, p.b, &mut mask, 0) {
                        return 0;
                    }
                }
                _ => return 0,
            }
            if mask == 0 {
                return 0;
            }
        }
    }
    mask
}

/// Checks def-level header & predicate preconditions shared by pure-getter and widened `POLY_PTR_LEAF` checks.
fn def_poly_ptr_header_ok(cx: &mut crate::cx::Cx<'_>, def: u32) -> bool {
    def_poly_header_mask(cx, def) != 0
}

/// Checks whether a `pure_getter` body satisfies `POLY_PTR_LEAF` (zero calls, zero `Adj::Unsize`, local/ctor paths).
fn body_is_poly_ptr_pure(cx: &mut crate::cx::Cx<'_>, def: u32, tb: &TypedBody) -> bool {
    if !def_poly_ptr_header_ok(cx, def) {
        return false;
    }
    if tb.adj.values().any(|adjs| adjs.iter().any(|a| matches!(a, Adj::Unsize))) {
        return false;
    }
    let body = &tb.body;
    for n in 0..body.len() {
        if body.kind[n] == k::E_PATH {
            let r = body.res[n];
            match res::class(r) {
                res::LOCAL => {}
                res::DEF if matches!(cx.w.kind(res::payload(r)), dk::STRUCT | dk::VARIANT) => {}
                _ => return false,
            }
        }
    }
    true
}

/// Deterministic bounded-depth (`<= 2` hops) check whether `cdef` is safe to call from a widened `POLY_PTR_LEAF` body
/// (no dependence on shard evaluation order -> 100% `CONCORDE_CHAOS` bit-identical).
fn is_safe_poly_callee(cx: &mut crate::cx::Cx<'_>, caller_def: u32, cdef: u32, depth: u8) -> bool {
    if cdef == caller_def || (cdef as usize) >= cx.w.defs.len() {
        return false;
    }
    if matches!(cx.w.kind(cdef), dk::STRUCT | dk::VARIANT) {
        return true;
    }
    let cpath = cx.path_str(cdef);
    if is_safe_poly_ptr_builtin(cpath) {
        return true;
    }
    if is_panic_or_backtrace_path(cpath)
        || cpath.contains("abort")
        || cpath.contains("fail")
        || cpath.contains("type_name")
        || cpath.contains("type_id")
    {
        return false;
    }
    // Any non-generic concrete function cannot observe caller type parameters `T` (guard against panic/backtrace frames).
    if cx.w.gen_total.get(cdef as usize).copied().unwrap_or(1) == 0 && !cx.track_caller(cdef) {
        if let Some(ctb) = cx.body_or_check(cdef) {
            return !body_has_panic_or_backtrace(cx, &ctb);
        }
        return false;
    }
    let Some(ctb) = cx.body_or_check(cdef) else {
        return false;
    };
    let (_, _, pure_getter, _) = classify_body_info(&ctb);
    if pure_getter && body_is_poly_ptr_pure(cx, cdef, &ctb) {
        return true;
    }
    depth < 2 && body_is_poly_ptr_leaf_depth(cx, cdef, &ctb, false, depth + 1)
}

/// Checks whether `def`'s body is eligible for pre-lowering physical `ShapeKey` polymorphization (`ab::POLY_PTR_LEAF`):
/// either a call-free `pure_getter` leaf OR a `<= 256`-node panic-free, non-reflecting helper whose calls only target
/// safe builtins, non-generic panic-free helpers, or bounded-depth `POLY_PTR_LEAF` functions.
pub(super) fn body_is_poly_ptr_leaf(cx: &mut crate::cx::Cx<'_>, def: u32, tb: &TypedBody, pure_getter: bool) -> bool {
    body_is_poly_ptr_leaf_depth(cx, def, tb, pure_getter, 0)
}

fn body_is_poly_ptr_leaf_depth(
    cx: &mut crate::cx::Cx<'_>,
    def: u32,
    tb: &TypedBody,
    pure_getter: bool,
    depth: u8,
) -> bool {
    if pure_getter {
        return body_is_poly_ptr_pure(cx, def, tb);
    }
    if tb.unsupported.is_some()
        || !tb.closures.is_empty()
        || tb.body.len() > 512
        || !def_poly_ptr_header_ok(cx, def)
        || body_has_panic_or_backtrace(cx, tb)
    {
        return false;
    }
    if tb.adj.values().any(|adjs| {
        adjs.iter()
            .any(|a| matches!(a, Adj::Unsize | Adj::Deref { overloaded: true }))
    }) {
        return false;
    }
    let body = &tb.body;
    let mut counted = 0usize;
    for n in 0..body.len() {
        let kd = body.kind[n];
        if !is_syntax_only_kind(kd) {
            counted += 1;
            if counted > 256 {
                return false;
            }
        }
        // Guard EVERY overloaded operator / index / method callee recorded by the type checker!
        if let Some(&(cdef, _)) = tb.callee.get(&(n as u32))
            && !is_safe_poly_callee(cx, def, cdef, depth)
        {
            return false;
        }
        match kd {
            k::E_CLOSURE
            | k::E_YIELD
            | k::E_AWAIT
            | k::E_TRY
            | k::E_FORMAT_ARGS
            | k::E_BUILTIN
            | k::E_BECOME
            | k::E_FOR => return false,
            k::E_BLOCK if body.flags[n] & (k::F_ASYNC | k::F_GEN | k::F_CONST | k::F_TRY) != 0 => return false,
            k::E_METHOD => {
                if !tb.callee.contains_key(&(n as u32)) {
                    return false;
                }
            }
            k::E_CALL => {
                let ks = body.kid_list(n as u32);
                let Some(&callee) = ks.first() else {
                    return false;
                };
                if body.kind[callee as usize] != k::E_PATH {
                    return false;
                }
                let r = body.res[callee as usize];
                if res::class(r) != res::DEF {
                    return false;
                }
                let cdef = res::payload(r);
                if !matches!(cx.w.kind(cdef), dk::STRUCT | dk::VARIANT) && !is_safe_poly_callee(cx, def, cdef, depth) {
                    return false;
                }
            }
            k::E_PATH => {
                let r = body.res[n];
                match res::class(r) {
                    res::LOCAL => {}
                    res::DEF if matches!(cx.w.kind(res::payload(r)), dk::STRUCT | dk::VARIANT) => {}
                    res::DEF if matches!(cx.w.kind(res::payload(r)), dk::CONST | dk::ASSOC_CONST) => {
                        let cdef = res::payload(r);
                        if cx.w.gen_total.get(cdef as usize).copied().unwrap_or(1) != 0
                            && !cx.path_str(cdef).starts_with("core::mem::SizedTypeProperties::")
                        {
                            return false;
                        }
                    }
                    res::DEF if matches!(cx.w.kind(res::payload(r)), dk::FN | dk::ASSOC_FN) => {
                        let p = body.parent[n];
                        if p == u32::MAX
                            || body.kind[p as usize] != k::E_CALL
                            || body.kid_list(p).first() != Some(&(n as u32))
                        {
                            return false;
                        }
                    }
                    _ => return false,
                }
            }
            _ => {}
        }
    }
    true
}

/// Whether ADT `adt_def` never drops its type parameters (either pointer/phantom/manually-dropped wrapper or
/// non-owning slice iterator).
fn is_non_owning_param_adt(path: &str) -> bool {
    matches!(
        path,
        "core::ptr::non_null::NonNull"
            | "core::ptr::unique::Unique"
            | "core::marker::PhantomData"
            | "core::mem::manually_drop::ManuallyDrop"
            | "core::mem::maybe_uninit::MaybeUninit"
            | "core::slice::iter::Iter"
            | "core::slice::iter::IterMut"
            | "core::pin::Pin"
    )
}

/// Whether ADT `adt_def` is a single-variant container whose own layout never depends on its type parameter's niche.
fn is_niche_independent_adt(path: &str) -> bool {
    is_non_owning_param_adt(path)
        || matches!(
            path,
            "core::cell::UnsafeCell"
                | "core::cell::Cell"
                | "alloc::vec::Vec"
                | "alloc::raw_vec::RawVec"
                | "alloc::raw_vec::RawVecInner"
                | "alloc::boxed::Box"
        )
}

/// Whether type `t` is guaranteed to have `!needs_drop(subst(t, args))` for ANY concrete substitution of `tk::PARAM`.
fn ty_is_non_owning_of_param(cx: &crate::cx::Cx<'_>, t: u32, depth: u32) -> bool {
    use concorde_ty::consts::{CONST_TAG, tf, tk};
    if t == 0 || t == u32::MAX || (t & CONST_TAG) != 0 {
        return true;
    }
    let tcx = &cx.lc.tcx.solver.tcx;
    if depth > 12 || (t as usize) >= tcx.n_ents() {
        return false;
    }
    if tcx.arg_flags(t) & tf::HAS_PARAM == 0 {
        return true;
    }
    let e = tcx.ent(t);
    match e[0] {
        tk::REF | tk::REF_MUT | tk::PTR_CONST | tk::PTR_MUT | tk::FN_PTR => true,
        tk::TUPLE => tcx.list(e[1]).iter().all(|&x| ty_is_non_owning_of_param(cx, x, depth + 1)),
        tk::ARRAY => ty_is_non_owning_of_param(cx, e[1], depth + 1),
        tk::ADT => {
            let p = cx.path_str(e[1]);
            if is_non_owning_param_adt(p) {
                return p != "core::pin::Pin"
                    || tcx.list(e[2]).iter().all(|&x| ty_is_non_owning_of_param(cx, x, depth + 1));
            }
            if matches!(p, "core::option::Option" | "core::result::Result") {
                return tcx.list(e[2]).iter().all(|&x| ty_is_non_owning_of_param(cx, x, depth + 1));
            }
            false
        }
        _ => false,
    }
}

/// Whether `t` is a direct pointer/ref/NonNull/Unique/Box whose niche is fixed (`1..=u64::MAX` or none) regardless of
/// its pointee's niche.
fn is_fixed_niche_ptr(cx: &crate::cx::Cx<'_>, t: u32) -> bool {
    use concorde_ty::consts::{CONST_TAG, tk};
    if t == 0 || (t & CONST_TAG) != 0 {
        return false;
    }
    let tcx = &cx.lc.tcx.solver.tcx;
    if (t as usize) >= tcx.n_ents() {
        return false;
    }
    let e = tcx.ent(t);
    match e[0] {
        tk::REF | tk::REF_MUT | tk::PTR_CONST | tk::PTR_MUT | tk::FN_PTR => true,
        tk::ADT => matches!(
            cx.path_str(e[1]),
            "core::ptr::non_null::NonNull" | "core::ptr::unique::Unique" | "alloc::boxed::Box"
        ),
        _ => false,
    }
}

/// Whether type `t` never places a `tk::PARAM` (directly or through a non-pointer wrapper) inside a multi-variant enum,
/// so `largest_niche` of any `tk::PARAM` is unobservable in `t`'s layout.
fn ty_is_niche_free_of_param(cx: &crate::cx::Cx<'_>, t: u32, depth: u32) -> bool {
    use concorde_ty::consts::{CONST_TAG, tf, tk};
    if t == 0 || t == u32::MAX || (t & CONST_TAG) != 0 {
        return true;
    }
    let tcx = &cx.lc.tcx.solver.tcx;
    if depth > 12 || (t as usize) >= tcx.n_ents() {
        return false;
    }
    if tcx.arg_flags(t) & tf::HAS_PARAM == 0 {
        return true;
    }
    let e = tcx.ent(t);
    match e[0] {
        tk::PARAM => true,
        tk::REF | tk::REF_MUT | tk::PTR_CONST | tk::PTR_MUT | tk::SLICE | tk::ARRAY => {
            ty_is_niche_free_of_param(cx, e[1], depth + 1)
        }
        tk::TUPLE => tcx.list(e[1]).iter().all(|&x| ty_is_niche_free_of_param(cx, x, depth + 1)),
        tk::FN_PTR => tcx.list(e[1]).iter().skip(1).all(|&x| ty_is_niche_free_of_param(cx, x, depth + 1)),
        tk::ADT => {
            let p = cx.path_str(e[1]);
            let args = tcx.list(e[2]);
            if is_niche_independent_adt(p) {
                args.iter().all(|&x| ty_is_niche_free_of_param(cx, x, depth + 1))
            } else if matches!(p, "core::option::Option" | "core::result::Result") {
                args.iter().all(|&x| {
                    (x & CONST_TAG != 0)
                        || (x as usize) >= tcx.n_ents()
                        || tcx.arg_flags(x) & tf::HAS_PARAM == 0
                        || (is_fixed_niche_ptr(cx, x) && ty_is_niche_free_of_param(cx, x, depth + 1))
                })
            } else {
                false
            }
        }
        _ => false,
    }
}

/// Computes `POLY_DROP_FREE | POLY_NICHE_FREE` extra flags for a body that already passed `body_is_poly_ptr_leaf`.
fn body_poly_extra_flags(cx: &crate::cx::Cx<'_>, tb: &TypedBody) -> u32 {
    let mut drop_free = tb.params.iter().all(|&t| ty_is_non_owning_of_param(cx, t, 0))
        && ty_is_non_owning_of_param(cx, tb.ret, 0);
    let mut niche_free = tb.params.iter().all(|&t| ty_is_niche_free_of_param(cx, t, 0))
        && ty_is_niche_free_of_param(cx, tb.ret, 0);
    if !drop_free && !niche_free {
        return 0;
    }
    let body = &tb.body;
    let check_callee = |cdef: u32, drop_free: &mut bool, niche_free: &mut bool| {
        if matches!(cx.w.kind(cdef), dk::STRUCT | dk::VARIANT) {
            return;
        }
        if cx.w.gen_total.get(cdef as usize).copied().unwrap_or(1) == 0 {
            return;
        }
        let cp = cx.path_str(cdef);
        if !is_safe_poly_ptr_builtin(cp) {
            *drop_free = false;
            *niche_free = false;
            return;
        }
        if cp.ends_with("::needs_drop") || cp.ends_with("::drop_in_place") {
            *drop_free = false;
        }
        if cp.starts_with("core::option::") || cp.starts_with("core::result::") {
            *niche_free = false;
        }
    };
    for n in 0..body.len() {
        let kd = body.kind[n];
        let ty = tb.ty.get(n).copied().unwrap_or(0);
        if niche_free && ty != 0 && !ty_is_niche_free_of_param(cx, ty, 0) {
            niche_free = false;
        }
        if let Some(&(cdef, _)) = tb.callee.get(&(n as u32)) {
            check_callee(cdef, &mut drop_free, &mut niche_free);
        }
        if drop_free {
            match kd {
                k::E_ASSIGN | k::E_ASSIGN_OP => drop_free = false,
                k::STMT_LET => {
                    let pty = tb.pexp.get(n).copied().filter(|&x| x != 0).unwrap_or(ty);
                    if !ty_is_non_owning_of_param(cx, pty, 0) {
                        drop_free = false;
                    }
                    if let Some(&pat) = body.kid_list(n as u32).first() {
                        let pty2 = tb.pexp.get(pat as usize).copied().filter(|&x| x != 0).unwrap_or_else(|| tb.ty.get(pat as usize).copied().unwrap_or(0));
                        if !ty_is_non_owning_of_param(cx, pty2, 0) {
                            drop_free = false;
                        }
                    }
                }
                k::E_CALL | k::E_METHOD | k::E_STRUCT | k::E_TUPLE | k::E_ARRAY => {
                    if !ty_is_non_owning_of_param(cx, ty, 0) {
                        drop_free = false;
                    }
                }
                _ => {}
            }
        }
        if kd == k::E_CALL
            && let Some(&callee) = body.kid_list(n as u32).first()
            && body.kind[callee as usize] == k::E_PATH
            && res::class(body.res[callee as usize]) == res::DEF
        {
            check_callee(res::payload(body.res[callee as usize]), &mut drop_free, &mut niche_free);
        }
        if !drop_free && !niche_free {
            return 0;
        }
    }
    (if drop_free { POLY_DROP_FREE } else { 0 }) | (if niche_free { POLY_NICHE_FREE } else { 0 })
}

/// Computes the full pre-lowering `ShapeKey` erasability bitmask (`bits 0..29` + `POLY_DROP_FREE` + `POLY_NICHE_FREE`)
/// for generic `def`: combines predicate-safe parameter bits with body reflection/panic/unsizing/drop/niche safety.
pub(crate) fn compute_poly_param_mask(cx: &mut crate::cx::Cx<'_>, def: u32) -> u32 {
    let mask = def_poly_header_mask(cx, def);
    if mask == 0 {
        return 0;
    }
    let Some(tb) = cx.body_or_check(def) else {
        return 0;
    };
    if !cx.inline_body_info(def, &tb).poly_ptr_leaf {
        return 0;
    }
    mask | body_poly_extra_flags(cx, &tb)
}

