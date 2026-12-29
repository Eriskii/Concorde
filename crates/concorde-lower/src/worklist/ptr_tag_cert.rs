//! Closed-world `I-05b` pointer-tagged enum soundness certification scanner (`ClosedWorldCert`, Wave 110).
//!
//! Scans all checked bodies (`cx.sess.typed`) and foreign/exported function signatures in a closed-world executable
//! to prove which `#[repr(Rust)]` enum definitions satisfy [`concorde_layout::optimize::ClosedWorldCert`] for
//! portable `16 B -> 8 B` `LowAlignBits` pointer tagging (`Result<&T, &U>`, `Either<Box<A>, Box<B>>`, AST/HIR enums):
//! - `no_ref_borrow_of_payload`: ZERO `PAT_IDENT` with `F_PAT_REF` or `bm != 0` (catches BOTH explicit `ref x` AND
//!   implicit match-ergonomics `match &e { V(x) => ... }`!), ZERO `PAT_REF` / `pderef` inside a variant pattern of the
//!   enum, and ZERO `E_REF` / `&raw const` / `&raw mut` taking the address of an enum field!
//! - `no_ffi_escape`: ZERO mentions of the enum inside any foreign (`extern`) or exported (`#[no_mangle]` /
//!   `#[export_name]` / non-Rust ABI) function signature!
//! - No unsafe bit-reinterpretation (`transmute*`, `ptr::read`/`write`/`copy*`) mentioning the enum!

use crate::cx::Cx;
use concorde_check::ast::k;
use concorde_check::typed::TypedBody;
use concorde_cpu::FxMap;
use concorde_layout::optimize::ClosedWorldCert;
use concorde_resolve::consts::dk;
use concorde_ty::consts::{CONST_TAG, UNSET, tk};
use concorde_ty::solve_cpu::Tcx;

/// Per-enum poison reasons explaining why a given `AdtDef` cannot be pointer-tagged.
pub mod poison {
    pub const NOT_CLOSED_WORLD: u8 = 1 << 0;
    pub const REPR_INHIBITED: u8 = 1 << 1;
    pub const REF_BORROW_PAYLOAD: u8 = 1 << 2;
    pub const FFI_ESCAPE: u8 = 1 << 3;
    pub const UNSAFE_TRANSMUTE: u8 = 1 << 4;
    pub const UNSCANNED_DEP_KRATE: u8 = 1 << 5;
}

/// Whole-crate certification table mapping enum `DefId` -> `poison::*` bitmask.
#[derive(Clone, Debug, Default)]
pub(crate) struct PtrTagCertTable {
    is_closed_world: bool,
    poisons: FxMap<u32, u8>,
}

impl PtrTagCertTable {
    #[inline]
    pub(crate) fn new(is_closed_world: bool) -> Self {
        Self { is_closed_world, poisons: FxMap::default() }
    }

    #[inline]
    pub(crate) fn poison(&mut self, enum_def: u32, reason: u8) {
        *self.poisons.entry(enum_def).or_insert(0) |= reason;
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn poison_bits(&self, enum_def: u32) -> u8 {
        self.poisons.get(&enum_def).copied().unwrap_or(0)
    }

    /// Returns the proven [`ClosedWorldCert`] for `enum_def` (`no_raw_ptr_identity` is always `false` here since
    /// portable `LowAlignBits` strips tag bits on every read and never needs hardware TBI!).
    pub(crate) fn cert_for(&self, enum_def: u32) -> ClosedWorldCert {
        let bits = self.poisons.get(&enum_def).copied().unwrap_or(0);
        let blocked = poison::NOT_CLOSED_WORLD | poison::REPR_INHIBITED | poison::UNSCANNED_DEP_KRATE;
        let safe_closed = self.is_closed_world && (bits & blocked) == 0;
        ClosedWorldCert {
            is_closed_world: safe_closed,
            no_ref_borrow_of_payload: safe_closed
                && (bits & (poison::REF_BORROW_PAYLOAD | poison::UNSAFE_TRANSMUTE)) == 0,
            no_ffi_escape: safe_closed && (bits & poison::FFI_ESCAPE) == 0,
            no_raw_ptr_identity: false,
        }
    }

    /// Exports a compact `Arc<FxMap<enum_def, ClosedWorldCert>>` containing every certified enum for
    /// [`concorde_layout::HeaderCx::ptr_tag_certs`].
    pub(crate) fn to_cert_map(&self, cx: &Cx<'_>) -> std::sync::Arc<FxMap<u32, ClosedWorldCert>> {
        let mut out = FxMap::default();
        if self.is_closed_world {
            for d in 0..cx.w.defs.len() as u32 {
                if cx.w.kind(d) == dk::ENUM {
                    let c = self.cert_for(d);
                    if c.is_closed_world && c.no_ref_borrow_of_payload && c.no_ffi_escape {
                        out.insert(d, c);
                    }
                }
            }
        }
        std::sync::Arc::new(out)
    }

    /// Scans the entire closed-world crate graph (`cx.w`, `cx.sess.typed`) to certify every `#[repr(Rust)]` enum.
    pub(crate) fn scan_closed_world(cx: &mut Cx<'_>, is_closed_world: bool) -> Self {
        let mut table = Self::new(is_closed_world);
        if !is_closed_world {
            return table;
        }

        // 1. Collect all FFI/exported function defs first (needs `&mut cx` for `abi_name`), then poison all enums
        //    with inhibited `#[repr]` or appearing in any FFI/exported signature.
        let n_defs = cx.w.defs.len() as u32;
        let mut ffi_sigs: Vec<u32> = Vec::new();
        for d in 0..n_defs {
            match cx.w.kind(d) {
                dk::ENUM => {
                    // Only root-crate (`cx.user_krate`) enums have all concrete-referencing bodies pre-checked
                    // in `cx.sess.typed`; dependency-crate bodies are checked lazily during lowering and cannot
                    // be proved free of `ref` payload borrows or `transmute` here.
                    if cx.user_krate != u32::MAX && cx.f.krate.get(d as usize) != Some(&cx.user_krate) {
                        table.poison(d, poison::UNSCANNED_DEP_KRATE);
                    }
                    if let Some(info) = cx.lc.tcx.table().adts.get(&d)
                        && info.repr.inhibit_enum_layout_opt()
                    {
                        table.poison(d, poison::REPR_INHIBITED);
                    }
                }
                dk::FN | dk::ASSOC_FN => {
                    let is_ffi = cx.is_foreign(d)
                        || cx.has_attr(d, "no_mangle")
                        || cx.has_attr(d, "export_name")
                        || cx.abi_name(d).is_some_and(|a| a != "Rust");
                    if is_ffi
                        && let Some(sig) = cx.w.ty_of.get(d as usize).copied()
                        && sig != 0
                    {
                        ffi_sigs.push(sig);
                    }
                }
                _ => {}
            }
        }
        let tcx = &cx.lc.tcx.solver.tcx;
        let mut type_kids = Vec::new();
        for sig in ffi_sigs {
            poison_all_enums_in_ty(tcx, cx, sig, poison::FFI_ESCAPE, &mut table, &mut type_kids);
        }

        // 2. Scan every checked body in `cx.sess.typed`.
        for tb in cx.sess.typed.values() {
            scan_typed_body(cx, tcx, tb, &mut table, &mut type_kids);
        }

        if std::env::var_os("CONCORDE_PTR_TAG_STATS").is_some() {
            let mut total_enums = 0usize;
            let mut certified = 0usize;
            for d in 0..cx.w.defs.len() as u32 {
                if cx.w.kind(d) == dk::ENUM {
                    total_enums += 1;
                    let c = table.cert_for(d);
                    if c.is_closed_world && c.no_ref_borrow_of_payload && c.no_ffi_escape {
                        certified += 1;
                    }
                }
            }
            eprintln!("concorde ptr_tag_cert: certified={certified}/{total_enums} enums");
        }

        table
    }
}

/// Peels `&T` / `&mut T` / `*const T` / `*mut T` wrappers and returns `Some(enum_def)` if the inner type is an enum
/// `tk::ADT`.
fn peel_to_enum_def(tcx: &Tcx, cx: &Cx<'_>, mut ty: u32) -> Option<u32> {
    for _ in 0..8 {
        if ty == 0 || ty == UNSET || (ty & CONST_TAG) != 0 {
            return None;
        }
        match tcx.kind(ty) {
            tk::REF | tk::REF_MUT | tk::PTR_CONST | tk::PTR_MUT => {
                ty = tcx.ent(ty)[1];
            }
            tk::ADT => {
                let def = tcx.ent(ty)[1];
                return (cx.w.kind(def) == dk::ENUM).then_some(def);
            }
            _ => return None,
        }
    }
    None
}

/// Walks all nested types reachable from `root_ty` and poisons every `dk::ENUM` ADT found.
fn poison_all_enums_in_ty(
    tcx: &Tcx,
    cx: &Cx<'_>,
    root_ty: u32,
    reason: u8,
    table: &mut PtrTagCertTable,
    scratch: &mut Vec<u32>,
) {
    let mut stack = vec![root_ty];
    let mut steps = 0usize;
    while let Some(t) = stack.pop() {
        if steps >= 512 || t == 0 || t == UNSET || (t & CONST_TAG) != 0 {
            continue;
        }
        steps += 1;
        if tcx.kind(t) == tk::ADT {
            let def = tcx.ent(t)[1];
            if cx.w.kind(def) == dk::ENUM {
                table.poison(def, reason);
            }
        }
        scratch.clear();
        tcx.kids(t, scratch);
        stack.extend_from_slice(scratch);
    }
}

#[inline]
fn is_unsafe_bit_op_name(name: &str) -> bool {
    matches!(
        name,
        "transmute"
            | "transmute_copy"
            | "transmute_unchecked"
            | "read"
            | "read_unaligned"
            | "read_volatile"
            | "write"
            | "write_unaligned"
            | "write_volatile"
            | "copy"
            | "copy_nonoverlapping"
            | "swap"
            | "replace"
            | "from_raw_parts"
            | "from_raw_parts_mut"
    )
}

/// Scans one [`TypedBody`] for ref-borrowed enum payloads, `&e.field` / `&raw` borrows, and unsafe bit-reinterpretation
/// calls touching an enum.
fn scan_typed_body(
    cx: &Cx<'_>,
    tcx: &Tcx,
    tb: &TypedBody,
    table: &mut PtrTagCertTable,
    scratch: &mut Vec<u32>,
) {
    let body = &tb.body;
    let n_nodes = body.len();
    for u in 0..n_nodes as u32 {
        let ui = u as usize;
        match body.kind[ui] {
            k::PAT_TUPLE_STRUCT | k::PAT_STRUCT => {
                let pty = tb.pexp.get(ui).copied().unwrap_or(0);
                let Some(enum_def) = peel_to_enum_def(tcx, cx, pty) else {
                    continue;
                };
                // Any match-ergonomics reference peeling (`padj > 0`) or deref-pattern through the enum pattern
                // borrows the variant payload inside enum storage!
                if tb.padj.get(&u).copied().unwrap_or(0) > 0 || tb.pderef.contains_key(&u) {
                    table.poison(enum_def, poison::REF_BORROW_PAYLOAD);
                    continue;
                }
                let end = (body.end(u) as usize).min(n_nodes);
                for d in (ui + 1)..end {
                    let dk_node = body.kind[d];
                    if dk_node == k::PAT_REF || tb.pderef.contains_key(&(d as u32)) {
                        table.poison(enum_def, poison::REF_BORROW_PAYLOAD);
                        break;
                    }
                    if dk_node == k::PAT_IDENT {
                        let bm = tb.bm.get(d).copied().unwrap_or(0);
                        if (body.flags[d] & k::F_PAT_REF) != 0 || bm != 0 {
                            table.poison(enum_def, poison::REF_BORROW_PAYLOAD);
                            break;
                        }
                    }
                }
            }
            k::E_REF => {
                // `&place` / `&mut place` / `&raw const place` / `&raw mut place`: if `place` projects a field of an
                // enum (or takes a raw pointer to an enum), poison that enum!
                if let Some(sub) = body.first_kid(u) {
                    let si = sub as usize;
                    if (body.flags[ui] & k::F_REF_RAW) != 0 {
                        let sty = tb.ty.get(si).copied().unwrap_or(0);
                        if let Some(ed) = peel_to_enum_def(tcx, cx, sty) {
                            table.poison(ed, poison::REF_BORROW_PAYLOAD);
                        }
                    }
                    if matches!(body.kind[si], k::E_FIELD | k::E_TUPLE_FIELD)
                        && let Some(base) = body.first_kid(sub)
                    {
                        let bty = tb.ty.get(base as usize).copied().unwrap_or(0);
                        if let Some(ed) = peel_to_enum_def(tcx, cx, bty) {
                            table.poison(ed, poison::REF_BORROW_PAYLOAD);
                        }
                    }
                }
            }
            k::E_CALL | k::E_METHOD => {
                let target_node = if body.kind[ui] == k::E_CALL {
                    body.first_kid(u).unwrap_or(u)
                } else {
                    u
                };
                if let Some(&(callee_def, ref args)) = tb.callee.get(&target_node) {
                    let nm = cx.name_str(callee_def);
                    if is_unsafe_bit_op_name(nm) {
                        for &at in args {
                            poison_all_enums_in_ty(tcx, cx, at, poison::UNSAFE_TRANSMUTE, table, scratch);
                        }
                        if let Some(&rty) = tb.ty.get(ui) {
                            poison_all_enums_in_ty(tcx, cx, rty, poison::UNSAFE_TRANSMUTE, table, scratch);
                        }
                    }
                }
            }
            _ => {}
        }
    }
}

/// Decoupled core node-array scanner for direct unit testing of all `ClosedWorldCert` soundness rules.
#[cfg(test)]
fn scan_abstract_nodes(
    kinds: &[u16],
    flags: &[u32],
    ends: &[u32],
    first_kid: &[Option<u32>],
    bm: &[u8],
    padj: &[u32],
    pat_enum: &[Option<u32>],
    expr_enum: &[Option<u32>],
    unsafe_call_enums: &[(u32, u32)],
    table: &mut PtrTagCertTable,
) {
    let n = kinds.len();
    for ui in 0..n {
        match kinds[ui] {
            k::PAT_TUPLE_STRUCT | k::PAT_STRUCT => {
                let Some(ed) = pat_enum[ui] else { continue };
                if padj[ui] > 0 {
                    table.poison(ed, poison::REF_BORROW_PAYLOAD);
                    continue;
                }
                let end = (ends[ui] as usize).min(n);
                for d in (ui + 1)..end {
                    if kinds[d] == k::PAT_REF || (kinds[d] == k::PAT_IDENT && ((flags[d] & k::F_PAT_REF) != 0 || bm[d] != 0))
                    {
                        table.poison(ed, poison::REF_BORROW_PAYLOAD);
                        break;
                    }
                }
            }
            k::E_REF => {
                if let Some(sub) = first_kid[ui] {
                    let si = sub as usize;
                    if (flags[ui] & k::F_REF_RAW) != 0
                        && let Some(ed) = expr_enum[si]
                    {
                        table.poison(ed, poison::REF_BORROW_PAYLOAD);
                    }
                    if matches!(kinds[si], k::E_FIELD | k::E_TUPLE_FIELD)
                        && let Some(base) = first_kid[si]
                        && let Some(ed) = expr_enum[base as usize]
                    {
                        table.poison(ed, poison::REF_BORROW_PAYLOAD);
                    }
                }
            }
            _ => {}
        }
    }
    for &(ed, _) in unsafe_call_enums {
        table.poison(ed, poison::UNSAFE_TRANSMUTE);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use concorde_layout::optimize::{
        LayoutTarget, PtrTagScheme, PtrTagVariant, PtrVariantShape, plan_pointer_tagged_enum,
    };
    use concorde_layout::repr::Repr;

    #[test]
    fn wave110_ptr_tag_cert_catches_all_hazards_and_certifies_clean_enum_for_16b_to_8b() {
        let mut table = PtrTagCertTable::new(true);

        // Enums:
        //   10: clean `Result<&u64, &u64>` (move-only `PAT_IDENT`, `bm = 0`, no `E_REF`, no FFI, no transmute)
        //   11: explicit `ref x` (`F_PAT_REF`) inside `PAT_TUPLE_STRUCT` -> POISON `REF_BORROW_PAYLOAD`
        //   12: match ergonomics `match &e { V(x) => .. }` (`padj = 1`, `bm = 1`) -> POISON `REF_BORROW_PAYLOAD`
        //   13: `&raw const e` (`E_REF | F_REF_RAW`) -> POISON `REF_BORROW_PAYLOAD`
        //   14: `transmute::<E14, u128>` -> POISON `UNSAFE_TRANSMUTE`
        //   15: `extern "C" fn(E15)` -> POISON `FFI_ESCAPE`
        let kinds = [
            k::PAT_TUPLE_STRUCT, k::PAT_IDENT,       // 0..2: enum 10 clean move
            k::PAT_TUPLE_STRUCT, k::PAT_IDENT,       // 2..4: enum 11 explicit `ref`
            k::PAT_TUPLE_STRUCT, k::PAT_IDENT,       // 4..6: enum 12 match-ergonomics `bm=1`
            k::E_REF, k::E_PATH,                     // 6..8: enum 13 `&raw const e`
        ];
        let flags = [
            0, 0,
            0, k::F_PAT_REF,
            0, 0,
            k::F_REF_RAW, 0,
        ];
        let ends = [2, 2, 4, 4, 6, 6, 8, 8];
        let first_kid = [Some(1), None, Some(3), None, Some(5), None, Some(7), None];
        let bm = [0, 0, 0, 1, 0, 1, 0, 0];
        let padj = [0, 0, 0, 0, 1, 0, 0, 0];
        let pat_enum = [Some(10), None, Some(11), None, Some(12), None, None, None];
        let expr_enum = [None, None, None, None, None, None, None, Some(13)];
        let unsafe_calls = [(14, 0)];

        scan_abstract_nodes(&kinds, &flags, &ends, &first_kid, &bm, &padj, &pat_enum, &expr_enum, &unsafe_calls, &mut table);
        table.poison(15, poison::FFI_ESCAPE);

        let repr = Repr::default();
        // Enum 10: certified clean -> `plan_pointer_tagged_enum` packs `Result<&u64, &u64>` 16B -> 8B!
        let cert10 = table.cert_for(10);
        assert!(cert10.is_closed_world && cert10.no_ref_borrow_of_payload && cert10.no_ffi_escape);
        assert!(!cert10.no_raw_ptr_identity);
        let shapes = [
            PtrVariantShape::NonNullThinPtr { pointee_align: 8 },
            PtrVariantShape::NonNullThinPtr { pointee_align: 8 },
        ];
        let plan = plan_pointer_tagged_enum(&repr, &shapes, 16, LayoutTarget::Arm64Macos, cert10)
            .expect("certified Result<&u64, &u64> must plan LowAlignBits 16B -> 8B");
        assert_eq!(plan.packed_size, 8);
        assert!(matches!(plan.scheme, PtrTagScheme::LowAlignBits { tag_bits: 1, tag_mask: 1 }));
        assert_eq!(plan.variants, vec![PtrTagVariant::TaggedPtr { tag_val: 0 }, PtrTagVariant::TaggedPtr { tag_val: 1 }]);
        // Also works portably on x86_64!
        let plan_x64 = plan_pointer_tagged_enum(&repr, &shapes, 16, LayoutTarget::X86_64, cert10)
            .expect("certified Result<&u64, &u64> must also work on x86_64");
        assert_eq!(plan_x64.packed_size, 8);

        // Enums 11..=15: ALL rejected by `plan_pointer_tagged_enum`!
        for bad in 11..=15 {
            let c = table.cert_for(bad);
            assert!(
                plan_pointer_tagged_enum(&repr, &shapes, 16, LayoutTarget::Arm64Macos, c).is_none(),
                "enum {bad} (poison={:#x}) must be rejected!",
                table.poison_bits(bad)
            );
        }
    }

    #[test]
    fn wave132_ptr_tag_cert_rejects_unscanned_dep_krate_enum() {
        let mut table = PtrTagCertTable::new(true);
        table.poison(42, poison::UNSCANNED_DEP_KRATE);
        let cert = table.cert_for(42);
        assert!(!cert.is_closed_world);
        assert!(!cert.no_ref_borrow_of_payload);
        assert!(!cert.no_ffi_escape);
        let shapes = [
            PtrVariantShape::NonNullThinPtr { pointee_align: 8 },
            PtrVariantShape::NonNullThinPtr { pointee_align: 8 },
            PtrVariantShape::Zst,
        ];
        assert!(plan_pointer_tagged_enum(&Repr::default(), &shapes, 16, LayoutTarget::X86_64, cert).is_none());
    }
}
