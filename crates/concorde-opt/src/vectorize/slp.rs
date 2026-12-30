//! Straight-line vectorization: where a block stores to neighbouring places, the values stored are computed as lanes of
//! vectors, if that takes fewer instructions.
//!
//! [`segment`] cuts a block into stretches without calls and finds out which instructions must stay in order. For a run
//! of neighbouring stores [`tree`] goes from the stored values back to what they are computed from: where all lanes do
//! the same operation it becomes one vector operation, and loads of neighbouring places become one vector load. It
//! ends at constants, at values that are the same in all lanes, and where lanes have to be put together one by one.
//! [`emit`] writes the vector instructions, in an order that keeps every value before its uses and every two accesses
//! that may touch the same byte as they were.
//!
//! [`fill`] does arrays with the same value everywhere.
mod emit;
mod fill;
mod segment;
mod tree;

use crate::OptTarget;
use crate::ir::{
    BlockId, DomTree, FCmpOp, FltBinOp, ICmpOp, Inst, IntBinOp, SsaFn, Terminator, Ty, Val, VecBinOp, VecElem,
};
use crate::loops::{LoopForest, NONE};
use crate::scev::{Atom, Defs, Lin};
use segment::{Segment, Values, View};
use tree::{Arg, OrdArg, OrdOp, Tree};

/// Vectorizes straight-line code where that pays. Returns how many runs of stores and filled arrays.
pub fn run(f: &mut SsaFn, target: OptTarget) -> usize {
    let filled = crate::check::pass(f, "vectorize.fill", |f| fill::run(f, target));
    filled + runs_of_stores(f, target)
}

/// Feature-gated [`run`]: skips `fill` unless both a copy and store exist in `f`.
pub fn run_with_features(f: &mut SsaFn, target: OptTarget, feats: crate::FnFeatures) -> usize {
    let filled = if feats.contains(crate::FnFeatures::HAS_COPY_OR_MEMCPY | crate::FnFeatures::HAS_STORE) {
        crate::check::pass(f, "vectorize.fill", |f| fill::run(f, target))
    } else {
        0
    };
    filled + runs_of_stores(f, target)
}

fn strip_copy_val(f: &SsaFn, defs: &Defs, mut v: Val) -> Val {
    for _ in 0..8 {
        if let Some(Inst::Copy { src, .. }) = defs.inst(f, v) {
            v = *src;
        } else {
            break;
        }
    }
    v
}

#[inline]
fn extract_half(f: &SsaFn, defs: &Defs, v: Val) -> Option<(Val, u8)> {
    match defs.inst(f, v) {
        Some(&Inst::VecExtract { elem, vec, lane, .. }) if elem.bits() == 64 && lane < 2 => {
            Some((strip_copy_val(f, defs, vec), lane))
        }
        _ => None,
    }
}

#[inline]
fn no_mem_write(insts: &[Inst]) -> bool {
    insts.iter().all(|i| {
        !matches!(
            i,
            Inst::Store { .. }
                | Inst::StoreIdx { .. }
                | Inst::VecStore { .. }
                | Inst::MemCpy { .. }
                | Inst::Call(_)
                | Inst::AtomicStore { .. }
                | Inst::AtomicRmw { .. }
                | Inst::AtomicCas { .. }
        )
    })
}

/// Checks whether `w` consists of identical `elem`-sized integer lanes, returning that lane value.
fn uniform_vec_lane(w: u64, elem: VecElem) -> Option<u64> {
    let bits = elem.bits();
    if elem.is_float() || bits > 64 {
        return None;
    }
    let lane = if bits == 64 { w } else { w & ((1u64 << bits) - 1) };
    let mut rep = 0u64;
    for i in 0..(64 / bits) {
        rep |= lane << (i * bits);
    }
    (rep == w).then_some(lane)
}

/// Promotes paired `(Phi<I64|F64>, Phi<I64|F64>)` and 4-way `(Phi<I32|F32>, ...)` in the same block into a single
/// `Phi<V128>` + top-of-block `VecExtract`, supporting `SelfLoop`, `VecExtract`, `Const`, and dominating loop-preheader
/// scalar packs (`adler2`, `glam`, `uuid-simd`, `base64-simd`, `encoding_rs`).
fn promote_vec_phis(f: &mut SsaFn, dom: &DomTree) -> usize {
    let defs = Defs::new(f);
    let ends_in_unwind =
        |f: &SsaFn, bb: BlockId| matches!(f.blocks[bb.index()].insts.last(), Some(Inst::Call(ci)) if ci.lpad.is_some());
    let extract_q64 = |f: &SsaFn, defs: &Defs, mut v: Val| -> Option<(Val, u8)> {
        v = strip_copy_val(f, defs, v);
        if let Some(&Inst::Bitcast { src, .. }) = defs.inst(f, v)
            && f.val_ty(src).bytes() == 8
        {
            v = strip_copy_val(f, defs, src);
        }
        extract_half(f, defs, v)
    };
    let mut phi_block: Vec<Option<(usize, usize)>> = vec![None; f.val_ty.len()];
    for (bi, b) in f.blocks.iter().enumerate() {
        for (pi, p) in b.phis.iter().enumerate() {
            if matches!(p.ty, Ty::I64 | Ty::F64) {
                phi_block[p.dst.index()] = Some((bi, pi));
            }
        }
    }
    let mut candidates: Vec<(usize, Val, Val, Ty)> = Vec::new();
    let mut seen: std::collections::HashSet<(Val, Val)> = std::collections::HashSet::new();
    for b in &f.blocks {
        for inst in &b.insts {
            if let Inst::VecInsert { elem: elem @ (VecElem::I64 | VecElem::F64), vec, lane: 1, val: hi_raw, .. } = *inst
            {
                let v_sp = strip_copy_val(f, &defs, vec);
                let lo_raw = match defs.inst(f, v_sp) {
                    Some(&Inst::VecSplat { elem: e0, src, .. }) if e0 == elem => src,
                    Some(&Inst::VecLow { elem: e0, val, .. }) if e0 == elem => val,
                    _ => continue,
                };
                let lo = strip_copy_val(f, &defs, lo_raw);
                let hi = strip_copy_val(f, &defs, hi_raw);
                if lo == hi {
                    continue;
                }
                if let (Some((b0, _)), Some((b1, _))) = (phi_block[lo.index()], phi_block[hi.index()])
                    && b0 == b1
                    && f.val_ty(lo) == f.val_ty(hi)
                    && seen.insert((lo, hi))
                {
                    candidates.push((b0, lo, hi, f.val_ty(lo)));
                }
            }
        }
    }
    // Also detect paired `(Phi<I64|F64>, Phi<I64|F64>)` in merge/loop-exit blocks whose incoming edges directly
    // extract lanes 0 and 1 of the same `V128` (even if the merge block only consumes scalar lanes).
    for (pb, b) in f.blocks.iter().enumerate() {
        if b.phis.len() < 2 {
            continue;
        }
        let mut lo_by_edge: Vec<(BlockId, Val, Val, Ty)> = Vec::new();
        for p in &b.phis {
            if !matches!(p.ty, Ty::I64 | Ty::F64) {
                continue;
            }
            for &(pred, arg) in &p.args {
                if let Some((rv, 0)) = extract_q64(f, &defs, arg) {
                    lo_by_edge.push((pred, rv, p.dst, p.ty));
                }
            }
        }
        if lo_by_edge.is_empty() {
            continue;
        }
        for p in &b.phis {
            if !matches!(p.ty, Ty::I64 | Ty::F64) {
                continue;
            }
            for &(pred, arg) in &p.args {
                if let Some((rv, 1)) = extract_q64(f, &defs, arg) {
                    for &(ep, ev, lo_dst, lty) in &lo_by_edge {
                        if ep == pred && ev == rv && lty == p.ty && lo_dst != p.dst && seen.insert((lo_dst, p.dst)) {
                            candidates.push((pb, lo_dst, p.dst, p.ty));
                        }
                    }
                }
            }
        }
    }
    let mut promoted = 0usize;
    let mut used_phi: Vec<bool> = if candidates.is_empty() { Vec::new() } else { vec![false; f.val_ty.len()] };
    for (pb, lo_val, hi_val, lane_ty) in candidates {
        if used_phi[lo_val.index()] || used_phi[hi_val.index()] {
            continue;
        }
        let Some(p_lo) = f.blocks[pb].phis.iter().find(|p| p.dst == lo_val).cloned() else {
            continue;
        };
        let Some(p_hi) = f.blocks[pb].phis.iter().find(|p| p.dst == hi_val).cloned() else {
            continue;
        };
        if p_lo.args.len() != p_hi.args.len() || p_lo.args.is_empty() {
            continue;
        }
        enum EdgeSrc {
            VecVal(Val),
            SelfLoop,
            ConstPair(u64, u64),
            PackPair(Val, Val),
        }
        let pb_id = BlockId(pb as u32);
        let mut edge_srcs: Vec<(BlockId, EdgeSrc)> = Vec::with_capacity(p_lo.args.len());
        let mut ok = true;
        for &(pred, alo) in &p_lo.args {
            let Some(&(_, ahi)) = p_hi.args.iter().find(|&&(pr, _)| pr == pred) else {
                ok = false;
                break;
            };
            let rlo = strip_copy_val(f, &defs, alo);
            let rhi = strip_copy_val(f, &defs, ahi);
            if rlo == lo_val && rhi == hi_val {
                edge_srcs.push((pred, EdgeSrc::SelfLoop));
                continue;
            }
            if let (Some((rv0, 0)), Some((rv1, 1))) = (extract_q64(f, &defs, rlo), extract_q64(f, &defs, rhi))
                && rv0 == rv1
            {
                edge_srcs.push((pred, EdgeSrc::VecVal(rv0)));
                continue;
            }
            if let (Some(&Inst::Const { val: c0, .. }), Some(&Inst::Const { val: c1, .. })) =
                (defs.inst(f, rlo), defs.inst(f, rhi))
            {
                edge_srcs.push((pred, EdgeSrc::ConstPair(c0, c1)));
                continue;
            }
            if pred != pb_id && dom.dominates(pred, pb_id) && !ends_in_unwind(f, pred) {
                edge_srcs.push((pred, EdgeSrc::PackPair(alo, ahi)));
                continue;
            }
            ok = false;
            break;
        }
        let has_vec = edge_srcs.iter().any(|(_, s)| matches!(s, EdgeSrc::VecVal(_)));
        let has_pack = edge_srcs.iter().any(|(_, s)| matches!(s, EdgeSrc::PackPair(..)));
        let has_back_vec = edge_srcs
            .iter()
            .any(|&(pr, ref s)| matches!(s, EdgeSrc::VecVal(_)) && (pr == pb_id || dom.dominates(pb_id, pr)));
        if !ok || !has_vec || (has_pack && !has_back_vec) {
            continue;
        }
        let elem = if lane_ty == Ty::F64 { VecElem::F64 } else { VecElem::I64 };
        let phi_vec = f.new_val(Ty::V128);
        let mut v_args: Vec<(BlockId, Val)> = Vec::with_capacity(edge_srcs.len());
        for (pred, src) in edge_srcs {
            let v = match src {
                EdgeSrc::VecVal(v) => v,
                EdgeSrc::SelfLoop => phi_vec,
                EdgeSrc::ConstPair(lo, hi) => {
                    let cv = f.new_val(Ty::V128);
                    let p_insts = &mut f.blocks[pred.index()].insts;
                    let ins = if matches!(p_insts.last(), Some(Inst::Call(ci)) if ci.lpad.is_some()) {
                        p_insts.len() - 1
                    } else {
                        p_insts.len()
                    };
                    p_insts.insert(ins, Inst::VecConst { dst: cv, lo, hi });
                    cv
                }
                EdgeSrc::PackPair(alo, ahi) => {
                    let sp = f.new_val(Ty::V128);
                    let pk = f.new_val(Ty::V128);
                    let p_insts = &mut f.blocks[pred.index()].insts;
                    p_insts.push(Inst::VecSplat { dst: sp, elem, src: alo });
                    p_insts.push(Inst::VecInsert { dst: pk, elem, vec: sp, lane: 1, val: ahi });
                    pk
                }
            };
            v_args.push((pred, v));
        }
        f.blocks[pb].phis.retain(|p| p.dst != lo_val && p.dst != hi_val);
        f.blocks[pb].phis.push(crate::ir::Phi { dst: phi_vec, ty: Ty::V128, args: v_args });
        f.blocks[pb].insts.splice(
            0..0,
            [
                Inst::VecExtract { dst: lo_val, dst_ty: lane_ty, elem, vec: phi_vec, lane: 0 },
                Inst::VecExtract { dst: hi_val, dst_ty: lane_ty, elem, vec: phi_vec, lane: 1 },
            ],
        );
        used_phi[lo_val.index()] = true;
        used_phi[hi_val.index()] = true;
        promoted += 1;
    }
    // Also promote 4-way `(Phi<I32|F32>, ...)` tuples in the same block whose incoming edges extract lanes
    // `0..=3` of a single `V128`, or supply 4 constants / self-loop (`glam` `bb5` `delta` Phis!).
    let defs = if promoted > 0 { Defs::new(f) } else { defs };
    let extract_q32 = |f: &SsaFn, defs: &Defs, mut v: Val| -> Option<(Val, u8)> {
        v = strip_copy_val(f, defs, v);
        if let Some(&Inst::Bitcast { src, .. }) = defs.inst(f, v)
            && f.val_ty(src).bytes() == 4
        {
            v = strip_copy_val(f, defs, src);
        }
        match defs.inst(f, v) {
            Some(&Inst::VecExtract { elem, vec, lane, .. }) if elem.bits() == 32 && lane < 4 => {
                Some((strip_copy_val(f, defs, vec), lane))
            }
            _ => None,
        }
    };
    let mut quad_cands: Vec<(usize, [Val; 4], [u8; 4], Ty)> = Vec::new();
    for (pb, b) in f.blocks.iter().enumerate() {
        if b.phis.len() < 4 {
            continue;
        }
        let mut by_edge_vec: std::collections::HashMap<(BlockId, Val), [Option<Val>; 4]> =
            std::collections::HashMap::new();
        for p in &b.phis {
            if !matches!(p.ty, Ty::I32 | Ty::F32) {
                continue;
            }
            for &(pred, arg) in &p.args {
                if let Some((rv, lane)) = extract_q32(f, &defs, arg) {
                    let slot = &mut by_edge_vec.entry((pred, rv)).or_default()[lane as usize];
                    if slot.is_none() {
                        *slot = Some(p.dst);
                    }
                }
            }
        }
        let mut seen_q: std::collections::HashSet<[Val; 4]> = std::collections::HashSet::new();
        for slots in by_edge_vec.into_values() {
            let (q, lmap) =
                match slots {
                    [Some(p0), Some(p1), Some(p2), Some(p3)] => ([p0, p1, p2, p3], [0u8, 1, 2, 3]),
                    [Some(p0), Some(p1), Some(p2), None] => {
                        // `Vec3A` `[x, y, z, z]`: 4th Phi duplicates `p2`'s incoming args -> extract lane 2 for both!
                        let Some(phi2) = b.phis.iter().find(|p| p.dst == p2) else { continue };
                        let Some(phi3) = b.phis.iter().find(|p| {
                            p.dst != p0 && p.dst != p1 && p.dst != p2 && p.ty == phi2.ty && p.args == phi2.args
                        }) else {
                            continue;
                        };
                        ([p0, p1, p2, phi3.dst], [0u8, 1, 2, 2])
                    }
                    _ => continue,
                };
            if q[0] != q[1]
                && q[0] != q[2]
                && q[0] != q[3]
                && q[1] != q[2]
                && q[1] != q[3]
                && q[2] != q[3]
                && f.val_ty(q[0]) == f.val_ty(q[1])
                && f.val_ty(q[0]) == f.val_ty(q[2])
                && f.val_ty(q[0]) == f.val_ty(q[3])
                && seen_q.insert(q)
            {
                quad_cands.push((pb, q, lmap, f.val_ty(q[0])));
            }
        }
    }
    let mut used_q = vec![false; f.val_ty.len()];
    for (pb, q, lmap, lane_ty) in quad_cands {
        if q.iter().any(|v| used_q[v.index()]) {
            continue;
        }
        let ps: Option<Vec<crate::ir::Phi>> =
            q.iter().map(|&qv| f.blocks[pb].phis.iter().find(|p| p.dst == qv).cloned()).collect();
        let Some(ps) = ps else { continue };
        let n_args = ps[0].args.len();
        if n_args == 0 || ps.iter().any(|p| p.args.len() != n_args) {
            continue;
        }
        enum QSrc {
            VecVal(Val),
            SelfLoop,
            Consts([u32; 4]),
            PackQuad([Val; 4]),
        }
        let pb_id = BlockId(pb as u32);
        let mut edge_srcs = Vec::with_capacity(n_args);
        let mut ok = true;
        for &(pred, a0) in &ps[0].args {
            let Some(&(_, a1)) = ps[1].args.iter().find(|&&(pr, _)| pr == pred) else {
                ok = false;
                break;
            };
            let Some(&(_, a2)) = ps[2].args.iter().find(|&&(pr, _)| pr == pred) else {
                ok = false;
                break;
            };
            let Some(&(_, a3)) = ps[3].args.iter().find(|&&(pr, _)| pr == pred) else {
                ok = false;
                break;
            };
            let ra = [a0, a1, a2, a3].map(|a| strip_copy_val(f, &defs, a));
            if ra == q {
                edge_srcs.push((pred, QSrc::SelfLoop));
                continue;
            }
            if let [Some((v0, l0)), Some((v1, l1)), Some((v2, l2)), Some((v3, l3))] =
                ra.map(|a| extract_q32(f, &defs, a))
                && v0 == v1
                && v0 == v2
                && v0 == v3
                && [l0, l1, l2, l3] == lmap
            {
                edge_srcs.push((pred, QSrc::VecVal(v0)));
                continue;
            }
            if let [
                Some(&Inst::Const { val: c0, .. }),
                Some(&Inst::Const { val: c1, .. }),
                Some(&Inst::Const { val: c2, .. }),
                Some(&Inst::Const { val: c3, .. }),
            ] = ra.map(|a| defs.inst(f, a))
            {
                edge_srcs.push((pred, QSrc::Consts([c0 as u32, c1 as u32, c2 as u32, c3 as u32])));
                continue;
            }
            if pred != pb_id && dom.dominates(pred, pb_id) && !ends_in_unwind(f, pred) {
                edge_srcs.push((pred, QSrc::PackQuad([a0, a1, a2, a3])));
                continue;
            }
            ok = false;
            break;
        }
        let has_vec = edge_srcs.iter().any(|(_, s)| matches!(s, QSrc::VecVal(_)));
        let has_pack = edge_srcs.iter().any(|(_, s)| matches!(s, QSrc::PackQuad(_)));
        let has_back_vec = edge_srcs
            .iter()
            .any(|&(pr, ref s)| matches!(s, QSrc::VecVal(_)) && (pr == pb_id || dom.dominates(pb_id, pr)));
        if !ok || !has_vec || (has_pack && !has_back_vec) {
            continue;
        }
        let elem = if lane_ty == Ty::F32 { VecElem::F32 } else { VecElem::I32 };
        let phi_vec = f.new_val(Ty::V128);
        let mut v_args = Vec::with_capacity(edge_srcs.len());
        for (pred, src) in edge_srcs {
            let v = match src {
                QSrc::VecVal(v) => v,
                QSrc::SelfLoop => phi_vec,
                QSrc::Consts(cs) => {
                    let lo = (cs[0] as u64) | ((cs[1] as u64) << 32);
                    let hi = (cs[2] as u64) | ((cs[3] as u64) << 32);
                    let cv = f.new_val(Ty::V128);
                    let p_insts = &mut f.blocks[pred.index()].insts;
                    let ins = if matches!(p_insts.last(), Some(Inst::Call(ci)) if ci.lpad.is_some()) {
                        p_insts.len() - 1
                    } else {
                        p_insts.len()
                    };
                    p_insts.insert(ins, Inst::VecConst { dst: cv, lo, hi });
                    cv
                }
                QSrc::PackQuad(vs) => {
                    let v0 = f.new_val(Ty::V128);
                    let v1 = f.new_val(Ty::V128);
                    let v2 = f.new_val(Ty::V128);
                    let v3 = f.new_val(Ty::V128);
                    let p_insts = &mut f.blocks[pred.index()].insts;
                    p_insts.push(Inst::VecSplat { dst: v0, elem, src: vs[0] });
                    p_insts.push(Inst::VecInsert { dst: v1, elem, vec: v0, lane: 1, val: vs[1] });
                    p_insts.push(Inst::VecInsert { dst: v2, elem, vec: v1, lane: 2, val: vs[2] });
                    p_insts.push(Inst::VecInsert { dst: v3, elem, vec: v2, lane: 3, val: vs[3] });
                    v3
                }
            };
            v_args.push((pred, v));
        }
        f.blocks[pb].phis.retain(|p| !q.contains(&p.dst));
        f.blocks[pb].phis.push(crate::ir::Phi { dst: phi_vec, ty: Ty::V128, args: v_args });
        f.blocks[pb].insts.splice(
            0..0,
            (0..4usize).map(|k| Inst::VecExtract { dst: q[k], dst_ty: lane_ty, elem, vec: phi_vec, lane: lmap[k] }),
        );
        for v in q {
            used_q[v.index()] = true;
        }
        promoted += 1;
    }
    promoted
}

/// Recognizes `glam`'s scalar-packed 32-bit lane broadcast (`Vec4::xxxx`/`yyyy`/`zzzz`/`wwww`):
/// - Low 32-bit lane of `x: I64`: `Or(ZExt(Trunc(I32, x)) | And(x, 0xFFFF_FFFF), Shl(x, 32))`
/// - High 32-bit lane of `x: I64`: `Or(And(x, 0xFFFF_FFFF_0000_0000), LShr(x, 32))`
/// Returns `Some((x, hi_half))` where `hi_half = false` for low 32 bits, `true` for high 32 bits.
fn match_i64_dup32(f: &SsaFn, defs: &Defs, v: Val) -> Option<(Val, bool)> {
    let rv = strip_copy_val(f, defs, v);
    let &Inst::IntBin { ty: Ty::I64, op: IntBinOp::Or, lhs, rhs, .. } = defs.inst(f, rv)? else {
        return None;
    };
    let (a, b) = (strip_copy_val(f, defs, lhs), strip_copy_val(f, defs, rhs));
    let is_zext32_of = |cand: Val, base: Val| -> bool {
        match defs.inst(f, cand) {
            Some(&Inst::ZExt { src_ty: Ty::I32, dst_ty: Ty::I64, src, .. }) => {
                let s = strip_copy_val(f, defs, src);
                match defs.inst(f, s) {
                    Some(&Inst::Trunc { dst_ty: Ty::I32, src: tsrc, .. }) => strip_copy_val(f, defs, tsrc) == base,
                    _ => false,
                }
            }
            Some(&Inst::IntBinImm { ty: Ty::I64, op: IntBinOp::And, lhs: al, imm: 0xFFFF_FFFF, .. }) => {
                strip_copy_val(f, defs, al) == base
            }
            _ => false,
        }
    };
    let is_hi32_mask_of = |cand: Val, base: Val| -> bool {
        match defs.inst(f, cand) {
            Some(&Inst::IntBinImm { ty: Ty::I64, op: IntBinOp::And, lhs: al, imm: 0xFFFF_FFFF_0000_0000, .. }) => {
                strip_copy_val(f, defs, al) == base
            }
            _ => false,
        }
    };
    for (p, q) in [(a, b), (b, a)] {
        if let Some(&Inst::IntBinImm { ty: Ty::I64, op: IntBinOp::Shl, lhs: base_raw, imm: 32, .. }) = defs.inst(f, p) {
            let base = strip_copy_val(f, defs, base_raw);
            if is_zext32_of(q, base) {
                return Some((base, false));
            }
            // Also handle `Or(z, Shl(z, 32))` where `z = ZExt(I32 -> I64, Trunc(I32, base))`!
            if base == q
                && let Some(&Inst::ZExt { src_ty: Ty::I32, dst_ty: Ty::I64, src, .. }) = defs.inst(f, q)
                && let Some(&Inst::Trunc { dst_ty: Ty::I32, src: tsrc, .. }) =
                    defs.inst(f, strip_copy_val(f, defs, src))
            {
                return Some((strip_copy_val(f, defs, tsrc), false));
            }
        }
        if let Some(&Inst::IntBinImm { ty: Ty::I64, op: IntBinOp::LShr, lhs: base_raw, imm: 32, .. }) = defs.inst(f, p)
        {
            let base = strip_copy_val(f, defs, base_raw);
            if is_hi32_mask_of(q, base) {
                return Some((base, true));
            }
        }
    }
    None
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum PureVecKey {
    Const(u64, u64),
    Bin(VecElem, VecBinOp, Val, Val),
    Un(VecElem, crate::ir::VecUnOp, Val),
    Tbl(Val, Val),
    Splat(VecElem, Val),
    Bsl(Val, Val, Val),
    Ext(Val, Val, u8),
    Extract(Ty, VecElem, Val, u8),
    Insert(VecElem, Val, u8, Val),
}

#[inline]
fn is_comm_vec_bin(op: VecBinOp) -> bool {
    matches!(
        op,
        VecBinOp::Add
            | VecBinOp::Mul
            | VecBinOp::And
            | VecBinOp::Or
            | VecBinOp::Xor
            | VecBinOp::CmEq
            | VecBinOp::MinS
            | VecBinOp::MaxS
            | VecBinOp::MinU
            | VecBinOp::MaxU
            | VecBinOp::FAdd
            | VecBinOp::FMul
            | VecBinOp::FMin
            | VecBinOp::FMax
            | VecBinOp::AddSatS
            | VecBinOp::AddSatU
            | VecBinOp::AvgU
            | VecBinOp::MaddWd
            | VecBinOp::MulHiU
    )
}

#[inline]
fn pure_vec_key(f: &SsaFn, defs: &Defs, inst: &Inst) -> Option<(Val, Ty, PureVecKey)> {
    let sc = |v: Val| strip_copy_val(f, defs, v);
    match *inst {
        Inst::VecConst { dst, lo, hi } => Some((dst, Ty::V128, PureVecKey::Const(lo, hi))),
        Inst::VecBin { dst, elem, op, lhs, rhs } => {
            let (mut a, mut b) = (sc(lhs), sc(rhs));
            if is_comm_vec_bin(op) && b.index() < a.index() {
                std::mem::swap(&mut a, &mut b);
            }
            Some((dst, Ty::V128, PureVecKey::Bin(elem, op, a, b)))
        }
        Inst::VecUn { dst, elem, op, src } => Some((dst, Ty::V128, PureVecKey::Un(elem, op, sc(src)))),
        Inst::VecTbl { dst, table, idx } => Some((dst, Ty::V128, PureVecKey::Tbl(sc(table), sc(idx)))),
        Inst::VecSplat { dst, elem, src } => Some((dst, Ty::V128, PureVecKey::Splat(elem, sc(src)))),
        Inst::VecBsl { dst, mask, tval, fval } => Some((dst, Ty::V128, PureVecKey::Bsl(sc(mask), sc(tval), sc(fval)))),
        Inst::VecExt { dst, lo, hi, amt } => Some((dst, Ty::V128, PureVecKey::Ext(sc(lo), sc(hi), amt))),
        Inst::VecExtract { dst, dst_ty, elem, vec, lane } => {
            Some((dst, dst_ty, PureVecKey::Extract(dst_ty, elem, sc(vec), lane)))
        }
        Inst::VecInsert { dst, elem, vec, lane, val } => {
            Some((dst, Ty::V128, PureVecKey::Insert(elem, sc(vec), lane, sc(val))))
        }
        _ => None,
    }
}

fn propagate_copies(f: &mut SsaFn, track: Option<&mut std::collections::HashMap<Val, (Val, u8, usize)>>) {
    let n = f.val_ty.len();
    let mut repl: Vec<Val> = (0..n).map(|i| Val(i as u32)).collect();
    let mut any = false;
    for b in &f.blocks {
        for inst in &b.insts {
            if let Inst::Copy { dst, src, .. } = *inst
                && dst != src
            {
                repl[dst.index()] = src;
                any = true;
            }
        }
    }
    if !any {
        return;
    }
    for i in 0..n {
        let mut cur = repl[i];
        for _ in 0..16 {
            let next = repl[cur.index()];
            if next == cur || next.index() == i {
                break;
            }
            cur = next;
        }
        repl[i] = cur;
    }
    for b in &mut f.blocks {
        for p in &mut b.phis {
            for (_, v) in &mut p.args {
                *v = repl[v.index()];
            }
        }
        for inst in &mut b.insts {
            inst.remap_uses(|v| *v = repl[v.index()]);
        }
        b.term.remap_uses(|v| *v = repl[v.index()]);
    }
    if let Some(map) = track {
        for (vec_v, _, _) in map.values_mut() {
            if vec_v.index() < n {
                *vec_v = repl[vec_v.index()];
            }
        }
    }
}

/// Matches a 64-bit SWAR uniform lane shift `((src >> k) & mask)` or `((src << k) & mask)` for `I16` or `I32` lanes
/// (both natively supported by ARM64 NEON and baseline x86_64 SSE2 `psrlw`/`psrld`/`psllw`/`pslld`!).
fn match_swar_const_shift64(f: &SsaFn, defs: &Defs, v: Val) -> Option<(Val, VecElem, crate::ir::VecUnOp)> {
    let v = strip_copy_val(f, defs, v);
    let (sh_v, mask) = match defs.inst(f, v) {
        Some(&Inst::IntBinImm { ty: Ty::I64, op: IntBinOp::And, lhs, imm, .. }) => (lhs, imm),
        Some(&Inst::IntBin { ty: Ty::I64, op: IntBinOp::And, lhs, rhs, .. }) => {
            if let Some(&Inst::Const { val, .. }) = defs.inst(f, strip_copy_val(f, defs, rhs)) {
                (lhs, val)
            } else if let Some(&Inst::Const { val, .. }) = defs.inst(f, strip_copy_val(f, defs, lhs)) {
                (rhs, val)
            } else {
                return None;
            }
        }
        _ => return None,
    };
    let (is_shl, src, k) = match defs.inst(f, strip_copy_val(f, defs, sh_v)) {
        Some(&Inst::IntBinImm { ty: Ty::I64, op: IntBinOp::LShr, lhs, imm, .. }) if imm > 0 && imm < 32 => {
            (false, strip_copy_val(f, defs, lhs), imm as u32)
        }
        Some(&Inst::IntBinImm { ty: Ty::I64, op: IntBinOp::Shl, lhs, imm, .. }) if imm > 0 && imm < 32 => {
            (true, strip_copy_val(f, defs, lhs), imm as u32)
        }
        _ => return None,
    };
    let mask32 = if is_shl { (0xFFFF_FFFFu64 << k) & 0xFFFF_FFFF } else { 0xFFFF_FFFFu64 >> k };
    if mask == (mask32 | (mask32 << 32)) {
        let uop = if is_shl { crate::ir::VecUnOp::ShlImm(k as u8) } else { crate::ir::VecUnOp::UShrImm(k as u8) };
        return Some((src, VecElem::I32, uop));
    }
    if k < 16 {
        let mask16 = if is_shl { (0xFFFFu64 << k) & 0xFFFF } else { 0xFFFFu64 >> k };
        if mask == mask16.wrapping_mul(0x0001_0001_0001_0001) {
            let uop = if is_shl { crate::ir::VecUnOp::ShlImm(k as u8) } else { crate::ir::VecUnOp::UShrImm(k as u8) };
            return Some((src, VecElem::I16, uop));
        }
    }
    None
}

/// Matches a 64-bit bitwise `And`/`Or`/`Xor` instruction and returns `(VecBinOp, lhs, rhs)`.
fn match_i64_bitwise(f: &SsaFn, defs: &Defs, v: Val) -> Option<(VecBinOp, Val, Val, Option<u64>)> {
    match defs.inst(f, strip_copy_val(f, defs, v)) {
        Some(&Inst::IntBin {
            ty: Ty::I64, op: op @ (IntBinOp::And | IntBinOp::Or | IntBinOp::Xor), lhs, rhs, ..
        }) => {
            let vop = match op {
                IntBinOp::And => VecBinOp::And,
                IntBinOp::Or => VecBinOp::Or,
                _ => VecBinOp::Xor,
            };
            Some((vop, strip_copy_val(f, defs, lhs), strip_copy_val(f, defs, rhs), None))
        }
        Some(&Inst::IntBinImm {
            ty: Ty::I64,
            op: op @ (IntBinOp::And | IntBinOp::Or | IntBinOp::Xor),
            lhs,
            imm,
            ..
        }) => {
            let vop = match op {
                IntBinOp::And => VecBinOp::And,
                IntBinOp::Or => VecBinOp::Or,
                _ => VecBinOp::Xor,
            };
            Some((vop, strip_copy_val(f, defs, lhs), Val::INVALID, Some(imm)))
        }
        _ => None,
    }
}

/// Hoists non-trivial (`lo != hi`) `VecConst` tables and loop-invariant `VecSplat`/`VecInsert` vector builds
/// out of call-free loops into `before_loops` (capped at 12 per preheader so SIMD register pressure stays low),
/// and clones call-crossing `VecConst`s used `>= 2` times inside call-free loops into their preheader so
/// `regalloc` never rematerializes `movi.16b` into a single scratch register on every in-loop use (`memchr`/`bstr`).
fn hoist_loop_vconsts(
    f: &mut SsaFn,
    dom: &DomTree,
    forest: &LoopForest,
    preds: &[Vec<BlockId>],
    loop_has_call: &[bool],
    fn_has_call: bool,
) -> usize {
    if forest.loops.is_empty() {
        return 0;
    }
    let defs = Defs::new(f);
    let mut pre_hoisted: std::collections::HashMap<usize, usize> = std::collections::HashMap::new();
    let mut hoisted_vals: std::collections::HashMap<usize, std::collections::HashSet<Val>> =
        std::collections::HashMap::new();
    let mut moved = 0usize;
    for bi in 0..f.blocks.len() {
        let l = forest.of_block[bi];
        if l == NONE || loop_has_call[l as usize] {
            continue;
        }
        let mut outer_l = l as usize;
        let mut any_call = loop_has_call[outer_l];
        while let Some(up) = forest.loops[outer_l].parent {
            outer_l = up as usize;
            any_call |= loop_has_call[outer_l];
        }
        if any_call {
            continue;
        }
        let Some(pre) = before_loops(f, forest, preds, bi) else {
            continue;
        };
        let pi = pre.index();
        let inv_val = |v: Val, hv: &std::collections::HashSet<Val>| -> bool {
            if hv.contains(&v) {
                return true;
            }
            let def_id = defs.block(v);
            if def_id.index() >= f.blocks.len() {
                return false;
            }
            !forest.contains(outer_l, def_id) && dom.dominates(def_id, pre)
        };
        let mut to_move: Vec<(usize, Inst)> = Vec::new();
        let hv = hoisted_vals.entry(pi).or_default();
        for (ii, inst) in f.blocks[bi].insts.iter().enumerate() {
            let can_hoist = match *inst {
                Inst::VecConst { lo, hi, .. } => lo != hi,
                Inst::VecSplat { src, .. } => inv_val(src, hv),
                Inst::VecInsert { vec, val, .. } => inv_val(vec, hv) && inv_val(val, hv),
                _ => false,
            };
            if can_hoist {
                let cnt = pre_hoisted.entry(pi).or_insert(0);
                if *cnt < 12 {
                    *cnt += 1;
                    if let Some(d) = inst.dst() {
                        hv.insert(d);
                    }
                    to_move.push((ii, inst.clone()));
                }
            }
        }
        if !to_move.is_empty() {
            for &(ii, _) in to_move.iter().rev() {
                f.blocks[bi].insts.remove(ii);
            }
            for (_, inst) in to_move {
                f.blocks[pi].insts.push(inst);
                moved += 1;
            }
        }
    }
    if fn_has_call {
        let defs = Defs::new(f);
        for (li, lp) in forest.loops.iter().enumerate() {
            if loop_has_call[li] {
                continue;
            }
            // Prefer the outermost call-free enclosing loop that has a non-unwinding preheader.
            if let Some(up) = lp.parent
                && !loop_has_call[up as usize]
                && let Some(p_up) = forest.preheader(f, preds, up as usize)
                && !f.blocks[p_up.index()].insts.iter().any(|i| matches!(i, Inst::Call(ci) if ci.lpad.is_some()))
            {
                continue;
            }
            let Some(pre) = forest.preheader(f, preds, li) else {
                continue;
            };
            let pi = pre.index();
            if f.blocks[pi].insts.iter().any(|i| matches!(i, Inst::Call(ci) if ci.lpad.is_some())) {
                continue;
            }
            let last_call_in_pre = f.blocks[pi].insts.iter().rposition(|i| matches!(i, Inst::Call(_)));
            let mut vc_uses: Vec<(Val, u32)> = Vec::new();
            let mut bump = |v: Val| {
                let Some((db, di)) = defs.pos(v) else {
                    return;
                };
                if forest.contains(li, BlockId(db as u32)) {
                    return;
                }
                if db == pi && last_call_in_pre.is_none_or(|ci| di > ci) {
                    return;
                }
                if !matches!(f.blocks[db].insts[di], Inst::VecConst { .. }) {
                    return;
                }
                if let Some(e) = vc_uses.iter_mut().find(|(x, _)| *x == v) {
                    e.1 += 1;
                } else {
                    vc_uses.push((v, 1));
                }
            };
            for &bb in &lp.blocks {
                let blk = &f.blocks[bb.index()];
                for phi in &blk.phis {
                    for &(_, v) in &phi.args {
                        bump(v);
                    }
                }
                for inst in &blk.insts {
                    inst.for_each_use(&mut bump);
                }
                blk.term.for_each_use(&mut bump);
            }
            vc_uses.retain(|&(_, c)| c >= 2);
            vc_uses.sort_by(|a, b| b.1.cmp(&a.1));
            vc_uses.truncate(4);
            if vc_uses.is_empty() {
                continue;
            }
            let mut remap: std::collections::HashMap<Val, Val> = std::collections::HashMap::new();
            for (vc, _) in vc_uses {
                let Some((db, di)) = defs.pos(vc) else {
                    continue;
                };
                if let Inst::VecConst { lo, hi, .. } = f.blocks[db].insts[di] {
                    let local_vc = f.new_val(Ty::V128);
                    f.blocks[pi].insts.push(Inst::VecConst { dst: local_vc, lo, hi });
                    remap.insert(vc, local_vc);
                    moved += 1;
                }
            }
            if !remap.is_empty() {
                for &bb in &lp.blocks {
                    let blk = &mut f.blocks[bb.index()];
                    for phi in &mut blk.phis {
                        for (_, v) in &mut phi.args {
                            if let Some(&nv) = remap.get(v) {
                                *v = nv;
                            }
                        }
                    }
                    for inst in &mut blk.insts {
                        inst.remap_uses(|v| {
                            if let Some(&nv) = remap.get(v) {
                                *v = nv;
                            }
                        });
                    }
                    blk.term.remap_uses(|v| {
                        if let Some(&nv) = remap.get(v) {
                            *v = nv;
                        }
                    });
                }
            }
        }
    }
    moved
}

/// Folds `extract_i64(MaxU(UnzipEven(a, b), UnzipOdd(a, b)), lane) ==/!= 0` (from ARM64 `vpmaxq_u8` in
/// `memchr`/`bstr`/`aho-corasick`) into `VecAnyTrue(lane == 0 ? a : b) ==/!= 0` (`uzp1+uzp2+umax+mov.d` ->
/// `umaxp.4s+fmov`, bit-exact for all `2^128` inputs on `I8`/`I16`/`I32` lanes!).
fn fold_pairwise_maxu_any_true(f: &mut SsaFn, dom: &DomTree) -> usize {
    let mut inst_hits: Vec<(usize, usize, Val)> = Vec::new();
    let mut term_hits: Vec<(usize, Val)> = Vec::new();
    {
        let defs = Defs::new(f);
        let match_src = |v: Val| -> Option<Val> {
            let v = strip_copy_val(f, &defs, v);
            let &Inst::VecExtract { elem: VecElem::I64, vec: mv, lane: lane @ (0 | 1), .. } = defs.inst(f, v)? else {
                return None;
            };
            let mv = strip_copy_val(f, &defs, mv);
            let &Inst::VecBin {
                elem: e @ (VecElem::I8 | VecElem::I16 | VecElem::I32),
                op: VecBinOp::MaxU,
                lhs,
                rhs,
                ..
            } = defs.inst(f, mv)?
            else {
                return None;
            };
            let (x, y) = (strip_copy_val(f, &defs, lhs), strip_copy_val(f, &defs, rhs));
            let (ix, iy) = (defs.inst(f, x)?, defs.inst(f, y)?);
            let pair = match (ix, iy) {
                (
                    &Inst::VecBin { elem: e1, op: VecBinOp::UnzipEven, lhs: a1, rhs: b1, .. },
                    &Inst::VecBin { elem: e2, op: VecBinOp::UnzipOdd, lhs: a2, rhs: b2, .. },
                )
                | (
                    &Inst::VecBin { elem: e2, op: VecBinOp::UnzipOdd, lhs: a2, rhs: b2, .. },
                    &Inst::VecBin { elem: e1, op: VecBinOp::UnzipEven, lhs: a1, rhs: b1, .. },
                ) if e1 == e && e2 == e => {
                    let (a1, b1) = (strip_copy_val(f, &defs, a1), strip_copy_val(f, &defs, b1));
                    let (a2, b2) = (strip_copy_val(f, &defs, a2), strip_copy_val(f, &defs, b2));
                    (a1 == a2 && b1 == b2).then_some((a1, b1))
                }
                _ => None,
            }?;
            Some(if lane == 0 { pair.0 } else { pair.1 })
        };
        for bi in 0..f.blocks.len() {
            let bb = BlockId(bi as u32);
            for (ii, inst) in f.blocks[bi].insts.iter().enumerate() {
                if let Inst::ICmpImm { ty: Ty::I64, op: ICmpOp::Eq | ICmpOp::Ne, lhs, imm: 0, .. } = *inst
                    && let Some(src_v) = match_src(lhs)
                    && defs.block(src_v).index() < f.blocks.len()
                    && dom.dominates(defs.block(src_v), bb)
                {
                    inst_hits.push((bi, ii, src_v));
                }
            }
            if let Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::Eq | ICmpOp::Ne, lhs, imm: 0, .. } =
                f.blocks[bi].term
                && !f.blocks[bi].insts.iter().any(|i| matches!(i, Inst::Call(ci) if ci.lpad.is_some()))
                && let Some(src_v) = match_src(lhs)
                && defs.block(src_v).index() < f.blocks.len()
                && dom.dominates(defs.block(src_v), bb)
            {
                term_hits.push((bi, src_v));
            }
        }
    }
    let mut done = 0usize;
    for (bi, ii, src_v) in inst_hits.into_iter().rev() {
        let any = f.new_val(Ty::I64);
        if let Inst::ICmpImm { lhs, .. } = &mut f.blocks[bi].insts[ii] {
            *lhs = any;
        }
        f.blocks[bi].insts.insert(ii, Inst::VecAnyTrue { dst: any, vec: src_v });
        done += 1;
    }
    for (bi, src_v) in term_hits {
        let any = f.new_val(Ty::I64);
        f.blocks[bi].insts.push(Inst::VecAnyTrue { dst: any, vec: src_v });
        if let Terminator::BrICmpImm { lhs, .. } = &mut f.blocks[bi].term {
            *lhs = any;
        }
        done += 1;
    }
    done
}

/// When `fold_vec_packs` folded `(Load(I64, p, off), Load(I64, p, off+8))` into a `VecLoad` in `def_bb`,
/// if either scalar `Load(I64)` is still live ONLY in strictly colder/exiting blocks dominated by `def_bb`
/// (e.g. `encoding_rs::utf_8::fast_utf8_valid_up_to`'s cold non-ASCII `check_block` path!), sink a pure
/// `VecExtract(I64, vec_v, lane)` into those cold blocks so the redundant `ldp` vanishes from the hot loop!
fn sink_cold_folded_load_uses(
    f: &mut SsaFn,
    dom: &DomTree,
    forest: &LoopForest,
    block_calls: &[u32],
    folded_load_vec: &std::collections::HashMap<Val, (Val, u8, usize)>,
) -> usize {
    if folded_load_vec.is_empty() {
        return 0;
    }
    let loop_depth_of = |bi: usize| -> u32 {
        let mut d = 0u32;
        let mut l = forest.of_block[bi];
        while l != NONE {
            d += 1;
            l = forest.loops[l as usize].parent.unwrap_or(NONE);
        }
        d
    };
    let defs = Defs::new(f);
    let mut uses = Vec::new();
    fill_uses(f, &mut uses);
    let mut candidates: Vec<(Val, Val, u8, usize)> = folded_load_vec
        .iter()
        .filter_map(|(&ld, &(vec_v, lane, def_bb))| {
            if ld.index() >= uses.len()
                || uses[ld.index()] == 0
                || vec_v.index() >= f.val_ty.len()
                || f.val_ty(vec_v) != Ty::V128
            {
                return None;
            }
            if defs.pos(ld).is_none_or(|(b, _)| b != def_bb) || defs.pos(vec_v).is_none_or(|(b, _)| b != def_bb) {
                return None;
            }
            Some((ld, vec_v, lane, def_bb))
        })
        .collect();
    candidates.sort_by_key(|c| c.0.0);
    let mut sunk = 0usize;
    for (ld, vec_v, lane, def_bb) in candidates {
        let def_id = BlockId(def_bb as u32);
        let def_depth = loop_depth_of(def_bb);
        let mut use_bbs: Vec<usize> = Vec::new();
        let mut ok = true;
        for (bi, blk) in f.blocks.iter().enumerate() {
            if blk.phis.iter().any(|p| p.args.iter().any(|&(_, v)| v == ld)) {
                ok = false;
                break;
            }
            let mut used_here = false;
            for inst in &blk.insts {
                inst.for_each_use(|v| {
                    if v == ld {
                        used_here = true;
                    }
                });
            }
            blk.term.for_each_use(|v| {
                if v == ld {
                    used_here = true;
                }
            });
            if used_here {
                let colder = loop_depth_of(bi) < def_depth || blk.is_cold || block_calls[bi] > 0;
                if bi == def_bb || !colder || !dom.dominates(def_id, BlockId(bi as u32)) {
                    ok = false;
                    break;
                }
                use_bbs.push(bi);
            }
        }
        if !ok || use_bbs.is_empty() {
            continue;
        }
        for u_bb in use_bbs {
            let ex = f.new_val(Ty::I64);
            let blk = &mut f.blocks[u_bb];
            for inst in &mut blk.insts {
                inst.remap_uses(|v| {
                    if *v == ld {
                        *v = ex;
                    }
                });
            }
            blk.term.remap_uses(|v| {
                if *v == ld {
                    *v = ex;
                }
            });
            blk.insts.insert(0, Inst::VecExtract { dst: ex, dst_ty: Ty::I64, elem: VecElem::I64, vec: vec_v, lane });
            sunk += 1;
        }
    }
    sunk
}

/// Sinks loop-internal `VecExtract` instructions (such as top-of-header extracts left behind after `promote_vec_phis`
/// eliminates every in-loop scalar use!) into strictly shallower loop-exit blocks dominated by their defining block.
fn sink_cold_vec_extracts(f: &mut SsaFn, dom: &DomTree, forest: &LoopForest) -> usize {
    if forest.loops.is_empty() {
        return 0;
    }
    let loop_depth_of = |bi: usize| -> u32 {
        let mut d = 0u32;
        let mut l = forest.of_block[bi];
        while l != NONE {
            d += 1;
            l = forest.loops[l as usize].parent.unwrap_or(NONE);
        }
        d
    };
    let mut cands: Vec<(usize, Val, Ty, VecElem, Val, u8)> = Vec::new();
    for (bi, blk) in f.blocks.iter().enumerate() {
        if forest.of_block[bi] == NONE {
            continue;
        }
        for inst in &blk.insts {
            if let Inst::VecExtract { dst, dst_ty, elem, vec, lane } = *inst {
                cands.push((bi, dst, dst_ty, elem, vec, lane));
            }
        }
    }
    if cands.is_empty() {
        return 0;
    }
    let mut sunk = 0usize;
    for (def_bb, dst, dst_ty, elem, vec_v, lane) in cands {
        let def_id = BlockId(def_bb as u32);
        let def_depth = loop_depth_of(def_bb);
        let mut use_bbs: Vec<usize> = Vec::new();
        let mut ok = true;
        for (bi, blk) in f.blocks.iter().enumerate() {
            if blk.phis.iter().any(|p| p.args.iter().any(|&(_, v)| v == dst)) {
                ok = false;
                break;
            }
            let mut used_here = false;
            for inst in &blk.insts {
                inst.for_each_use(|v| {
                    if v == dst {
                        used_here = true;
                    }
                });
            }
            blk.term.for_each_use(|v| {
                if v == dst {
                    used_here = true;
                }
            });
            if used_here {
                if bi == def_bb || loop_depth_of(bi) >= def_depth || !dom.dominates(def_id, BlockId(bi as u32)) {
                    ok = false;
                    break;
                }
                use_bbs.push(bi);
                if use_bbs.len() > 2 {
                    ok = false;
                    break;
                }
            }
        }
        if !ok || use_bbs.is_empty() {
            continue;
        }
        for u_bb in use_bbs {
            let ex = f.new_val(dst_ty);
            let blk = &mut f.blocks[u_bb];
            for inst in &mut blk.insts {
                inst.remap_uses(|v| {
                    if *v == dst {
                        *v = ex;
                    }
                });
            }
            blk.term.remap_uses(|v| {
                if *v == dst {
                    *v = ex;
                }
            });
            blk.insts.insert(0, Inst::VecExtract { dst: ex, dst_ty, elem, vec: vec_v, lane });
            sunk += 1;
        }
    }
    sunk
}

/// Fast O(N) `V128` pack/constant/splat/shift/load/store/CSE/hoist cleanup (zero cost when `f.val_ty` has no `V128`):
/// - Promotes paired `(Phi<I64|F64>, ...)` & 4-way `(Phi<I32|F32>, ...)` -> `Phi<V128>`
/// - Dominator-scoped pure `V128` CSE (`VecConst`/`VecBin`/`VecUn`/`VecTbl`/`VecSplat`/`VecBsl`/`VecExt`/`Extract`/`Insert`)
/// - Folds `Or(And(m, t), And(Not(m) | Xor(m, -1), f))` -> 1-insn `VecBsl` (`vbslq_*`!)
/// - Folds `Trunc(I8|I16|I32, [LShr] VecExtract(I64, v, h))` -> direct `VecExtract` (`umov.{b,h,s}` / `pextrw`!)
/// - `VecInsert(VecSplat(I64, Const(lo)), 1, Const(hi))` -> `VecConst { lo, hi }`
/// - `VecSplat(I64, Const(c))` -> `VecConst { lo: c, hi: c }`
/// - `VecSplat(I64, dup32(VecExtract(half, v) | Load(I64, p, off)))` -> `VecExtract/Load(F32)` + `VecSplat(F32)` (`glam`!)
/// - `VecInsert(VecSplat(I64, VecExtract(0, v)), 1, dup32(VecExtract(1, v)))` -> `VecExtract(F32)` + `VecInsert(F32)` (`glam` `Vec3A::from(t.truncate())`!)
/// - `VecInsert` identity chains (2-lane `I64`/`F64` and 4-lane `I32`/`F32`) -> `Copy(v)`
/// - `VecBin(Shl|LShr|AShr, lhs, uniform_const_k)` -> `VecUn(ShlImm|UShrImm|SShrImm, lhs)` (`vshrq_n_u16/u32`!)
/// - `VecInsert(VecSplat(I64, Load(I64, p, off)), 1, Load(I64, p, off + 8))` -> `VecLoad { ptr: p, off }`
/// - Adjacent `Store(I64, p, off, VecExtract(0, v))` + `Store(I64, p, off + 8, VecExtract(1, v))` -> `VecStore`
/// - Hoists non-trivial `VecConst` tables out of call-free loops and sinks cold loop-exit `VecExtract`s!
fn fold_vec_packs(f: &mut SsaFn, target: OptTarget) -> usize {
    if !f.val_ty.contains(&Ty::V128) {
        return 0;
    }
    let mut total = 0usize;
    let mut replaced_loads: std::collections::HashSet<Val> = std::collections::HashSet::new();
    let mut folded_load_vec: std::collections::HashMap<Val, (Val, u8, usize)> = std::collections::HashMap::new();
    let (dom, preds) = DomTree::compute_with_preds(f);
    let forest = LoopForest::build(f, &dom, &preds);
    let block_calls: Vec<u32> =
        f.blocks.iter().map(|b| b.insts.iter().filter(|i| matches!(i, Inst::Call(_))).count() as u32).collect();
    let fn_has_call = block_calls.iter().any(|&c| c > 0);
    let loop_has_call: Vec<bool> =
        forest.loops.iter().map(|lp| lp.blocks.iter().any(|&b| block_calls[b.index()] > 0)).collect();
    let mut ran_quads = false;
    let mut uses = Vec::new();
    for round in 0..6 {
        let allow_dup32 = round >= 1;
        let mut round_done = promote_vec_phis(f, &dom);
        let defs = Defs::new(f);
        fill_uses(f, &mut uses);
        let mut dead_stores: Vec<(usize, usize)> = Vec::new();
        let mut insert_before: Vec<(usize, usize, Inst)> = Vec::new();
        let mut seen_vec: std::collections::HashMap<PureVecKey, (Val, usize, u32)> = std::collections::HashMap::new();
        let mut undo_stack: Vec<Vec<PureVecKey>> = Vec::new();
        let mut dfs: Vec<(usize, bool)> = vec![(0, false)];
        while let Some((bi, exiting)) = dfs.pop() {
            if exiting {
                if let Some(keys) = undo_stack.pop() {
                    for k in keys {
                        seen_vec.remove(&k);
                    }
                }
                continue;
            }
            dfs.push((bi, true));
            for &kid in dom.children[bi].iter().rev() {
                dfs.push((kid.index(), false));
            }
            let mut local_keys: Vec<PureVecKey> = Vec::new();
            let mut seen_vloads: std::collections::HashMap<(Val, i32), (Val, u32)> = std::collections::HashMap::new();
            let mut cur_epoch = 0u32;
            let mut mem_epoch = 0u32;
            let n_insts = f.blocks[bi].insts.len();
            let mut skip_next = false;
            for ii in 0..n_insts {
                if skip_next {
                    skip_next = false;
                    continue;
                }
                let inst = f.blocks[bi].insts[ii].clone();
                if matches!(inst, Inst::Call(_)) {
                    cur_epoch += 1;
                    mem_epoch += 1;
                    continue;
                }
                if inst.may_write_mem() {
                    mem_epoch += 1;
                }
                let mut rewrote = false;
                match inst {
                    Inst::Bitcast { dst, dst_ty: Ty::F32, src } => {
                        let s = strip_copy_val(f, &defs, src);
                        if let Some(&Inst::VecExtract { elem: VecElem::I32, vec, lane, .. }) = defs.inst(f, s)
                            && lane < 4
                        {
                            f.blocks[bi].insts[ii] = Inst::VecExtract {
                                dst,
                                dst_ty: Ty::F32,
                                elem: VecElem::F32,
                                vec: strip_copy_val(f, &defs, vec),
                                lane,
                            };
                            round_done += 1;
                            rewrote = true;
                        } else if let Some(&Inst::Trunc { dst_ty: Ty::I32, src: tsrc, .. }) = defs.inst(f, s) {
                            let ts = strip_copy_val(f, &defs, tsrc);
                            let hit = if let Some((rv, half)) = extract_half(f, &defs, ts) {
                                Some((rv, half * 2))
                            } else if let Some(&Inst::IntBinImm {
                                ty: Ty::I64, op: IntBinOp::LShr, lhs, imm: 32, ..
                            }) = defs.inst(f, ts)
                            {
                                extract_half(f, &defs, strip_copy_val(f, &defs, lhs))
                                    .map(|(rv, half)| (rv, half * 2 + 1))
                            } else {
                                None
                            };
                            if let Some((rv, lane)) = hit {
                                f.blocks[bi].insts[ii] =
                                    Inst::VecExtract { dst, dst_ty: Ty::F32, elem: VecElem::F32, vec: rv, lane };
                                round_done += 1;
                                rewrote = true;
                            }
                        }
                    }
                    Inst::Bitcast { dst, dst_ty: Ty::F64, src } => {
                        let s = strip_copy_val(f, &defs, src);
                        if let Some(&Inst::VecExtract { elem: VecElem::I64, vec, lane, .. }) = defs.inst(f, s)
                            && lane < 2
                        {
                            f.blocks[bi].insts[ii] = Inst::VecExtract {
                                dst,
                                dst_ty: Ty::F64,
                                elem: VecElem::F64,
                                vec: strip_copy_val(f, &defs, vec),
                                lane,
                            };
                            round_done += 1;
                            rewrote = true;
                        }
                    }
                    Inst::VecSplat { dst, elem: VecElem::I64, src } => {
                        let s = strip_copy_val(f, &defs, src);
                        if let Some(&Inst::Const { val, .. }) = defs.inst(f, s) {
                            f.blocks[bi].insts[ii] = Inst::VecConst { dst, lo: val, hi: val };
                            round_done += 1;
                            rewrote = true;
                        } else if allow_dup32 && let Some((base, hi_half)) = match_i64_dup32(f, &defs, s) {
                            if let Some((rv, half)) = extract_half(f, &defs, base) {
                                let lane = half * 2 + u8::from(hi_half);
                                let sc = f.new_val(Ty::F32);
                                insert_before.push((
                                    bi,
                                    ii,
                                    Inst::VecExtract { dst: sc, dst_ty: Ty::F32, elem: VecElem::F32, vec: rv, lane },
                                ));
                                f.blocks[bi].insts[ii] = Inst::VecSplat { dst, elem: VecElem::F32, src: sc };
                                round_done += 1;
                                rewrote = true;
                            } else if let Some((b0, i0)) = defs.pos(base)
                                && b0 == bi
                                && i0 < ii
                                && let Inst::Load { ty: Ty::I64, ptr: p0, off: off0, .. } = f.blocks[bi].insts[i0]
                                && let Some(load_off) = off0.checked_add(if hi_half { 4 } else { 0 })
                                && no_mem_write(&f.blocks[bi].insts[i0 + 1..ii])
                            {
                                let sc = f.new_val(Ty::F32);
                                insert_before.push((
                                    bi,
                                    ii,
                                    Inst::Load { dst: sc, ty: Ty::F32, ptr: p0, off: load_off },
                                ));
                                f.blocks[bi].insts[ii] = Inst::VecSplat { dst, elem: VecElem::F32, src: sc };
                                replaced_loads.insert(base);
                                round_done += 1;
                                rewrote = true;
                            }
                        }
                    }
                    Inst::VecBin { dst, op: op @ (VecBinOp::And | VecBinOp::Or | VecBinOp::Xor), lhs, rhs, .. } => {
                        let (l, r) = (strip_copy_val(f, &defs, lhs), strip_copy_val(f, &defs, rhs));
                        if let (
                            Some(&Inst::VecConst { lo: a0, hi: a1, .. }),
                            Some(&Inst::VecConst { lo: b0, hi: b1, .. }),
                        ) = (defs.inst(f, l), defs.inst(f, r))
                        {
                            let (lo, hi) = match op {
                                VecBinOp::And => (a0 & b0, a1 & b1),
                                VecBinOp::Or => (a0 | b0, a1 | b1),
                                _ => (a0 ^ b0, a1 ^ b1),
                            };
                            f.blocks[bi].insts[ii] = Inst::VecConst { dst, lo, hi };
                            round_done += 1;
                            rewrote = true;
                        } else if op == VecBinOp::Or
                            && let (
                                Some(&Inst::VecBin { op: VecBinOp::And, lhs: a0, rhs: a1, .. }),
                                Some(&Inst::VecBin { op: VecBinOp::And, lhs: b0, rhs: b1, .. }),
                            ) = (defs.inst(f, l), defs.inst(f, r))
                        {
                            // Fuse Rust 1.99 `vbslq_*` (`(m & t) | ((m ^ -1) & f)` or `(m & t) | (~m & f)`) into
                            // 1-instruction `VecBsl` (`bsl.16b` / `bit.16b` / `bif.16b`)!
                            let is_all_ones = |v: Val| -> bool {
                                match defs.inst(f, strip_copy_val(f, &defs, v)) {
                                    Some(&Inst::VecConst { lo: u64::MAX, hi: u64::MAX, .. }) => true,
                                    Some(&Inst::VecSplat { elem, src, .. }) if !elem.is_float() => {
                                        let mask = elem.scalar_ty().mask_u64();
                                        matches!(
                                            defs.inst(f, strip_copy_val(f, &defs, src)),
                                            Some(&Inst::Const { val, .. }) if (val & mask) == mask
                                        )
                                    }
                                    _ => false,
                                }
                            };
                            let inv_of = |v: Val| -> Option<Val> {
                                match defs.inst(f, strip_copy_val(f, &defs, v)) {
                                    Some(&Inst::VecUn { op: crate::ir::VecUnOp::Not, src, .. }) => {
                                        Some(strip_copy_val(f, &defs, src))
                                    }
                                    Some(&Inst::VecBin { op: VecBinOp::Xor, lhs: xl, rhs: xr, .. }) => {
                                        if is_all_ones(xr) {
                                            Some(strip_copy_val(f, &defs, xl))
                                        } else if is_all_ones(xl) {
                                            Some(strip_copy_val(f, &defs, xr))
                                        } else {
                                            None
                                        }
                                    }
                                    _ => None,
                                }
                            };
                            let (a0, a1) = (strip_copy_val(f, &defs, a0), strip_copy_val(f, &defs, a1));
                            let (b0, b1) = (strip_copy_val(f, &defs, b0), strip_copy_val(f, &defs, b1));
                            let mut bsl = None;
                            for (m_cand, t_cand) in [(a0, a1), (a1, a0)] {
                                for (nm_cand, f_cand) in [(b0, b1), (b1, b0)] {
                                    if inv_of(nm_cand) == Some(m_cand) {
                                        bsl = Some((m_cand, t_cand, f_cand));
                                        break;
                                    }
                                    if inv_of(m_cand) == Some(nm_cand) {
                                        bsl = Some((nm_cand, f_cand, t_cand));
                                        break;
                                    }
                                }
                                if bsl.is_some() {
                                    break;
                                }
                            }
                            if let Some((mask, tval, fval)) = bsl {
                                f.blocks[bi].insts[ii] = Inst::VecBsl { dst, mask, tval, fval };
                                round_done += 1;
                                rewrote = true;
                            }
                        }
                    }
                    Inst::VecBin {
                        dst,
                        elem,
                        op: op @ (VecBinOp::Shl | VecBinOp::LShr | VecBinOp::AShr),
                        lhs,
                        rhs,
                    } if !elem.is_float() => {
                        let r = strip_copy_val(f, &defs, rhs);
                        let lane_k = match defs.inst(f, r).cloned() {
                            Some(Inst::VecConst { lo, hi, .. }) if lo == hi => uniform_vec_lane(lo, elem),
                            Some(Inst::VecSplat { elem: se, src, .. }) if se == elem => {
                                let sv = strip_copy_val(f, &defs, src);
                                match defs.inst(f, sv) {
                                    Some(&Inst::Const { val, .. }) => Some(val),
                                    _ => None,
                                }
                            }
                            _ => None,
                        };
                        if let Some(k) = lane_k {
                            let sh = ((k as u32) & (elem.bits() - 1)) as u8;
                            if sh == 0 {
                                f.blocks[bi].insts[ii] = Inst::Copy { dst, ty: Ty::V128, src: lhs };
                            } else {
                                let uop = match op {
                                    VecBinOp::Shl => crate::ir::VecUnOp::ShlImm(sh),
                                    VecBinOp::LShr => crate::ir::VecUnOp::UShrImm(sh),
                                    _ => crate::ir::VecUnOp::SShrImm(sh),
                                };
                                f.blocks[bi].insts[ii] = Inst::VecUn { dst, elem, op: uop, src: lhs };
                            }
                            round_done += 1;
                            rewrote = true;
                        }
                    }
                    Inst::VecExtract { dst, dst_ty: Ty::I64, elem: VecElem::I64, vec, lane } => {
                        let v = strip_copy_val(f, &defs, vec);
                        match defs.inst(f, v).cloned() {
                            Some(Inst::VecConst { lo, hi, .. }) => {
                                let val = if lane == 0 { lo } else { hi };
                                f.blocks[bi].insts[ii] = Inst::Const { dst, ty: Ty::I64, val };
                                round_done += 1;
                                rewrote = true;
                            }
                            Some(Inst::VecSplat { elem: VecElem::I64, src, .. }) => {
                                f.blocks[bi].insts[ii] = Inst::Copy { dst, ty: Ty::I64, src };
                                round_done += 1;
                                rewrote = true;
                            }
                            Some(Inst::VecInsert { elem: VecElem::I64, lane: 1, val, .. }) if lane == 1 => {
                                f.blocks[bi].insts[ii] = Inst::Copy { dst, ty: Ty::I64, src: val };
                                round_done += 1;
                                rewrote = true;
                            }
                            _ => {}
                        }
                    }
                    Inst::Trunc {
                        dst,
                        dst_ty: dst_ty @ (Ty::I8 | Ty::I16 | Ty::I32),
                        src_ty: Ty::I64,
                        src: src_raw,
                    } => {
                        // Simplify `glam` scalar-repacked `dup32` extracts:
                        // - `Trunc(I32, LShr(Or(ZExt(a), Shl(b, 32)), 32))` -> `a` or `Trunc(b)`
                        // - `Trunc(I32, Or(LShr(x, 32), And(_, 0xFFFF_FFFF_0000_0000)))` -> `Trunc(I32, LShr(x, 32))`
                        let s = strip_copy_val(f, &defs, src_raw);
                        if dst_ty == Ty::I32
                            && let Some(&Inst::IntBinImm {
                                ty: Ty::I64, op: IntBinOp::LShr, lhs: or_raw, imm: 32, ..
                            }) = defs.inst(f, s)
                            && let Some(&Inst::IntBin { ty: Ty::I64, op: IntBinOp::Or, lhs: ol, rhs: or_, .. }) =
                                defs.inst(f, strip_copy_val(f, &defs, or_raw))
                        {
                            let (a, b) = (strip_copy_val(f, &defs, ol), strip_copy_val(f, &defs, or_));
                            let mut repl_inst = None;
                            for (p, q) in [(a, b), (b, a)] {
                                if let Some(&Inst::IntBinImm {
                                    ty: Ty::I64,
                                    op: IntBinOp::Shl,
                                    lhs: y_raw,
                                    imm: 32,
                                    ..
                                }) = defs.inst(f, p)
                                    && let Some(&Inst::ZExt { src_ty: Ty::I32, dst_ty: Ty::I64, src: lo32_raw, .. }) =
                                        defs.inst(f, q)
                                {
                                    let y = strip_copy_val(f, &defs, y_raw);
                                    let lo32 = strip_copy_val(f, &defs, lo32_raw);
                                    let same_low = match defs.inst(f, lo32) {
                                        Some(&Inst::Trunc { dst_ty: Ty::I32, src: ts, .. })
                                            if strip_copy_val(f, &defs, ts) == y =>
                                        {
                                            true
                                        }
                                        _ => match defs.inst(f, y) {
                                            Some(&Inst::IntBin {
                                                ty: Ty::I64,
                                                op: IntBinOp::Or,
                                                lhs: yl,
                                                rhs: yr,
                                                ..
                                            }) => {
                                                let (yl, yr) =
                                                    (strip_copy_val(f, &defs, yl), strip_copy_val(f, &defs, yr));
                                                (yl == q
                                                    && matches!(
                                                        defs.inst(f, yr),
                                                        Some(&Inst::IntBinImm { op: IntBinOp::Shl, imm: 32, .. })
                                                    ))
                                                    || (yr == q
                                                        && matches!(
                                                            defs.inst(f, yl),
                                                            Some(&Inst::IntBinImm { op: IntBinOp::Shl, imm: 32, .. })
                                                        ))
                                            }
                                            _ => false,
                                        },
                                    };
                                    repl_inst = Some(if same_low {
                                        Inst::Copy { dst, ty: Ty::I32, src: lo32 }
                                    } else {
                                        Inst::Trunc { dst, dst_ty: Ty::I32, src_ty: Ty::I64, src: y }
                                    });
                                    break;
                                }
                            }
                            if let Some(ri) = repl_inst {
                                f.blocks[bi].insts[ii] = ri;
                                round_done += 1;
                                rewrote = true;
                            }
                        } else if dst_ty == Ty::I32
                            && let Some(&Inst::IntBin { ty: Ty::I64, op: IntBinOp::Or, lhs: ol, rhs: or_, .. }) =
                                defs.inst(f, s)
                        {
                            let (a, b) = (strip_copy_val(f, &defs, ol), strip_copy_val(f, &defs, or_));
                            for (p, q) in [(a, b), (b, a)] {
                                if matches!(
                                    defs.inst(f, p),
                                    Some(&Inst::IntBinImm { ty: Ty::I64, op: IntBinOp::LShr, imm: 32, .. })
                                ) && matches!(
                                    defs.inst(f, q),
                                    Some(&Inst::IntBinImm {
                                        ty: Ty::I64,
                                        op: IntBinOp::And,
                                        imm: 0xFFFF_FFFF_0000_0000,
                                        ..
                                    })
                                ) {
                                    f.blocks[bi].insts[ii] =
                                        Inst::Trunc { dst, dst_ty: Ty::I32, src_ty: Ty::I64, src: p };
                                    round_done += 1;
                                    rewrote = true;
                                    break;
                                }
                            }
                        }
                        // Fold `vgetq_lane_{u8,i8,u16,i16,u32,i32}` (`Trunc(I8|I16|I32, [LShr] VecExtract(I64, v, h))`)
                        // into 1-insn `VecExtract` (`umov.{b,h,s}` on ARM64; SSE2 `pextrw`/`movd` on x86_64) after
                        // `match_i64_dup32` & `half_dup` (`round >= 2`) when the 64-bit half has `<= 2` uses.
                        if !rewrote && round >= 2 {
                            let bits = dst_ty.bits();
                            let elem = match dst_ty {
                                Ty::I8 => VecElem::I8,
                                Ty::I16 => VecElem::I16,
                                _ => VecElem::I32,
                            };
                            let per_half = (64 / bits) as u8;
                            let hit = if let Some((rv, half)) = extract_half(f, &defs, s)
                                && uses.get(s.index()).copied().unwrap_or(0) <= 2
                            {
                                Some((rv, half * per_half))
                            } else if let Some(&Inst::IntBinImm { ty: Ty::I64, op: IntBinOp::LShr, lhs, imm, .. }) =
                                defs.inst(f, s)
                                && imm < 64
                                && imm.is_multiple_of(bits as u64)
                            {
                                let l = strip_copy_val(f, &defs, lhs);
                                if uses.get(l.index()).copied().unwrap_or(0) <= 2 {
                                    extract_half(f, &defs, l)
                                        .map(|(rv, half)| (rv, half * per_half + (imm as u32 / bits) as u8))
                                } else {
                                    None
                                }
                            } else {
                                None
                            };
                            if let Some((rv, lane)) = hit
                                && (!target.is_x86_64() || dst_ty == Ty::I16 || (dst_ty == Ty::I32 && lane == 0))
                            {
                                f.blocks[bi].insts[ii] = Inst::VecExtract { dst, dst_ty, elem, vec: rv, lane };
                                round_done += 1;
                                rewrote = true;
                            }
                        }
                    }
                    Inst::IntBin { dst, ty: Ty::I64, op: IntBinOp::Or, lhs: ol, rhs: or_ } => {
                        // Fold `sroa`-repacked 2x32-bit `VecExtract` into direct `VecExtract(I64, v, 0|1)`:
                        // `Or(ZExt(Extract(v, 2*h)), Shl(ZExt(Extract(v, 2*h+1)), 32))` -> `VecExtract(I64, v, h)`
                        let ext32_of = |x: Val| -> Option<(Val, u8)> {
                            let z = strip_copy_val(f, &defs, x);
                            let &Inst::ZExt { src_ty: Ty::I32, dst_ty: Ty::I64, src: s0, .. } = defs.inst(f, z)? else {
                                return None;
                            };
                            let mut s = strip_copy_val(f, &defs, s0);
                            if let Some(&Inst::Bitcast { src: bs, .. }) = defs.inst(f, s)
                                && f.val_ty(bs).bytes() == 4
                            {
                                s = strip_copy_val(f, &defs, bs);
                            }
                            match defs.inst(f, s) {
                                Some(&Inst::VecExtract { elem, vec, lane, .. }) if elem.bits() == 32 && lane < 4 => {
                                    Some((strip_copy_val(f, &defs, vec), lane))
                                }
                                _ => None,
                            }
                        };
                        let (a, b) = (strip_copy_val(f, &defs, ol), strip_copy_val(f, &defs, or_));
                        for (lo_p, hi_p) in [(a, b), (b, a)] {
                            if let Some(&Inst::IntBinImm { ty: Ty::I64, op: IntBinOp::Shl, lhs: hi_z, imm: 32, .. }) =
                                defs.inst(f, hi_p)
                                && let (Some((v0, l0)), Some((v1, l1))) = (ext32_of(lo_p), ext32_of(hi_z))
                                && v0 == v1
                                && (l0 == 0 || l0 == 2)
                                && l1 == l0 + 1
                            {
                                f.blocks[bi].insts[ii] = Inst::VecExtract {
                                    dst,
                                    dst_ty: Ty::I64,
                                    elem: VecElem::I64,
                                    vec: v0,
                                    lane: l0 / 2,
                                };
                                round_done += 1;
                                rewrote = true;
                                break;
                            }
                        }
                    }
                    Inst::VecInsert { dst, elem: elem @ (VecElem::I32 | VecElem::F32), vec, lane, val: val_raw } => {
                        let v_prev = strip_copy_val(f, &defs, vec);
                        let val = strip_copy_val(f, &defs, val_raw);
                        // Unwrap identical `Bitcast(F32, x)` / `Bitcast(I32, x)` to compare underlying scalar identity.
                        let same_val32 = |x: Val, y: Val| -> bool {
                            if x == y {
                                return true;
                            }
                            let key = |u: Val| -> Val {
                                match defs.inst(f, u) {
                                    Some(&Inst::Bitcast { src, .. }) if f.val_ty(src).bytes() == 4 => {
                                        strip_copy_val(f, &defs, src)
                                    }
                                    _ => u,
                                }
                            };
                            key(x) == key(y)
                        };
                        // 1. Elide redundant `VecInsert(elem, VecSplat(elem, s), _, s)` (`glam` `insertps` cleanup!).
                        let splat_base = {
                            let mut cur = v_prev;
                            let mut base = None;
                            for _ in 0..4 {
                                match defs.inst(f, cur) {
                                    Some(&Inst::VecSplat { elem: se, src, .. }) if se == elem => {
                                        let s = strip_copy_val(f, &defs, src);
                                        if base.is_none_or(|b| same_val32(b, s)) {
                                            base = Some(s);
                                        } else {
                                            base = None;
                                        }
                                        break;
                                    }
                                    Some(&Inst::VecInsert { elem: ie, vec: iv, val: ival, .. }) if ie == elem => {
                                        let ivv = strip_copy_val(f, &defs, ival);
                                        if base.is_none_or(|b| same_val32(b, ivv)) {
                                            base = Some(ivv);
                                            cur = strip_copy_val(f, &defs, iv);
                                        } else {
                                            base = None;
                                            break;
                                        }
                                    }
                                    _ => {
                                        base = None;
                                        break;
                                    }
                                }
                            }
                            base
                        };
                        if splat_base.is_some_and(|sb| same_val32(sb, val)) {
                            f.blocks[bi].insts[ii] = Inst::Copy { dst, ty: Ty::V128, src: v_prev };
                            round_done += 1;
                            rewrote = true;
                        } else if lane == 3
                            && let Some(&Inst::VecInsert { elem: e2, vec: v2, lane: 2, val: l2_raw, .. }) =
                                defs.inst(f, v_prev)
                            && e2 == elem
                            && let Some(&Inst::VecInsert { elem: e1, vec: v1, lane: 1, val: l1_raw, .. }) =
                                defs.inst(f, strip_copy_val(f, &defs, v2))
                            && e1 == elem
                            && let Some(l0_raw) = match defs.inst(f, strip_copy_val(f, &defs, v1)) {
                                Some(&Inst::VecSplat { elem: e0, src, .. }) if e0 == elem => Some(src),
                                Some(&Inst::VecLow { elem: e0, val, .. }) if e0 == elem => Some(val),
                                _ => None,
                            }
                        {
                            let ls = [l0_raw, l1_raw, l2_raw, val_raw].map(|x| strip_copy_val(f, &defs, x));
                            // 2a. 4 contiguous `Load(F32|I32, ptr, off + 0/4/8/12)` -> `1x VecLoad(ptr, off)`!
                            let load4 = (|| -> Option<(Val, i32)> {
                                let mut min_i = ii;
                                let mut ptr0 = Val::INVALID;
                                let mut off0 = 0i32;
                                for (k, &lv) in ls.iter().enumerate() {
                                    let (lb, li) = defs.pos(lv)?;
                                    if lb != bi || li >= ii {
                                        return None;
                                    }
                                    let Inst::Load { ty, ptr, off, .. } = f.blocks[bi].insts[li] else {
                                        return None;
                                    };
                                    if ty.bytes() != 4 {
                                        return None;
                                    }
                                    let pc = strip_copy_val(f, &defs, ptr);
                                    if k == 0 {
                                        ptr0 = pc;
                                        off0 = off;
                                    } else if pc != ptr0 || off0.checked_add((k * 4) as i32) != Some(off) {
                                        return None;
                                    }
                                    min_i = min_i.min(li);
                                }
                                no_mem_write(&f.blocks[bi].insts[min_i + 1..ii]).then_some((ptr0, off0))
                            })();
                            if let Some((ptr0, off0)) = load4 {
                                f.blocks[bi].insts[ii] = Inst::VecLoad { dst, ptr: ptr0, off: off0 };
                                for lv in ls {
                                    replaced_loads.insert(lv);
                                }
                                round_done += 1;
                                rewrote = true;
                            } else {
                                // 2b. 4 lanes extracted in order `0..=3` from the same `V128` -> `Copy(v)`!
                                let ext32_lane = |mut x: Val| -> Option<(Val, u8)> {
                                    if let Some(&Inst::Bitcast { src, .. }) = defs.inst(f, x)
                                        && f.val_ty(src).bytes() == 4
                                    {
                                        x = strip_copy_val(f, &defs, src);
                                    }
                                    match defs.inst(f, x) {
                                        Some(&Inst::VecExtract { elem: ex_e, vec: ev, lane: el, .. })
                                            if ex_e.bits() == 32 && el < 4 =>
                                        {
                                            Some((strip_copy_val(f, &defs, ev), el))
                                        }
                                        _ => None,
                                    }
                                };
                                if let [Some((rv0, 0)), Some((rv1, 1)), Some((rv2, 2)), Some((rv3, 3))] =
                                    ls.map(ext32_lane)
                                    && rv0 == rv1
                                    && rv0 == rv2
                                    && rv0 == rv3
                                {
                                    f.blocks[bi].insts[ii] = Inst::Copy { dst, ty: Ty::V128, src: rv0 };
                                    round_done += 1;
                                    rewrote = true;
                                } else {
                                    // 2c. 4 32-bit halves of `(lo, hi: I64)` -> `Copy(v)` if `extract_half(v, 0/1)`,
                                    // else `VecSplat(I64, lo) + VecInsert(I64, 1, hi)`!
                                    let half32_of = |mut x: Val| -> Option<(Val, bool)> {
                                        if let Some(&Inst::Bitcast { src, .. }) = defs.inst(f, x)
                                            && f.val_ty(src).bytes() == 4
                                        {
                                            x = strip_copy_val(f, &defs, src);
                                        }
                                        let &Inst::Trunc { dst_ty: Ty::I32, src_ty: Ty::I64, src, .. } =
                                            defs.inst(f, x)?
                                        else {
                                            return None;
                                        };
                                        let s = strip_copy_val(f, &defs, src);
                                        if let Some(&Inst::IntBinImm {
                                            ty: Ty::I64,
                                            op: IntBinOp::LShr,
                                            lhs,
                                            imm: 32,
                                            ..
                                        }) = defs.inst(f, s)
                                        {
                                            Some((strip_copy_val(f, &defs, lhs), true))
                                        } else {
                                            Some((s, false))
                                        }
                                    };
                                    if let [
                                        Some((lo0, false)),
                                        Some((lo1, true)),
                                        Some((hi0, false)),
                                        Some((hi1, true)),
                                    ] = ls.map(half32_of)
                                        && lo0 == lo1
                                        && hi0 == hi1
                                    {
                                        if let (Some((rv0, 0)), Some((rv1, 1))) =
                                            (extract_half(f, &defs, lo0), extract_half(f, &defs, hi0))
                                            && rv0 == rv1
                                        {
                                            f.blocks[bi].insts[ii] = Inst::Copy { dst, ty: Ty::V128, src: rv0 };
                                        } else {
                                            let sp64 = f.new_val(Ty::V128);
                                            insert_before.push((
                                                bi,
                                                ii,
                                                Inst::VecSplat { dst: sp64, elem: VecElem::I64, src: lo0 },
                                            ));
                                            f.blocks[bi].insts[ii] = Inst::VecInsert {
                                                dst,
                                                elem: VecElem::I64,
                                                vec: sp64,
                                                lane: 1,
                                                val: hi0,
                                            };
                                        }
                                        round_done += 1;
                                        rewrote = true;
                                    }
                                }
                            }
                        }
                    }
                    Inst::VecInsert { dst, elem: VecElem::F64, vec, lane: 1, val: hi_raw } => {
                        let v_sp = strip_copy_val(f, &defs, vec);
                        let hi = strip_copy_val(f, &defs, hi_raw);
                        if let Some(lo_raw) = match defs.inst(f, v_sp) {
                            Some(&Inst::VecSplat { elem: VecElem::F64, src, .. }) => Some(src),
                            Some(&Inst::VecLow { elem: VecElem::F64, val, .. }) => Some(val),
                            _ => None,
                        } {
                            let lo = strip_copy_val(f, &defs, lo_raw);
                            if let (Some((rv0, 0)), Some((rv1, 1))) =
                                (extract_half(f, &defs, lo), extract_half(f, &defs, hi))
                                && rv0 == rv1
                            {
                                f.blocks[bi].insts[ii] = Inst::Copy { dst, ty: Ty::V128, src: rv0 };
                                round_done += 1;
                                rewrote = true;
                            }
                        }
                    }
                    Inst::VecInsert { dst, elem: VecElem::I64, vec, lane: 1, val: hi_raw } => {
                        let v_sp = strip_copy_val(f, &defs, vec);
                        let hi = strip_copy_val(f, &defs, hi_raw);
                        if extract_half(f, &defs, hi) == Some((v_sp, 1)) {
                            f.blocks[bi].insts[ii] = Inst::Copy { dst, ty: Ty::V128, src: v_sp };
                            round_done += 1;
                            rewrote = true;
                        } else if let Some(lo) = match defs.inst(f, v_sp).cloned() {
                            Some(Inst::VecSplat { elem: VecElem::I64, src, .. }) => Some(strip_copy_val(f, &defs, src)),
                            Some(Inst::VecLow { elem: VecElem::I64, val, .. }) => Some(strip_copy_val(f, &defs, val)),
                            Some(Inst::VecSplat { .. }) => {
                                if extract_half(f, &defs, hi) == Some((v_sp, 0)) {
                                    f.blocks[bi].insts[ii] = Inst::Copy { dst, ty: Ty::V128, src: v_sp };
                                    round_done += 1;
                                    rewrote = true;
                                }
                                None
                            }
                            Some(Inst::VecConst { lo: c0, hi: c1, .. }) => {
                                if let Some(&Inst::Const { val: c_hi, .. }) = defs.inst(f, hi) {
                                    f.blocks[bi].insts[ii] = if c_hi == c1 {
                                        Inst::Copy { dst, ty: Ty::V128, src: v_sp }
                                    } else {
                                        Inst::VecConst { dst, lo: c0, hi: c_hi }
                                    };
                                    round_done += 1;
                                    rewrote = true;
                                } else if c0 == c1 && extract_half(f, &defs, hi) == Some((v_sp, 0)) {
                                    f.blocks[bi].insts[ii] = Inst::Copy { dst, ty: Ty::V128, src: v_sp };
                                    round_done += 1;
                                    rewrote = true;
                                }
                                None
                            }
                            _ => None,
                        } {
                            let half_dup = |f: &SsaFn, defs: &Defs, kept: Val, dup: Val, kept_lane: u8| {
                                let (rv0, kl) = extract_half(f, defs, kept)?;
                                if kl != kept_lane {
                                    return None;
                                }
                                let (base, hi_half) = match_i64_dup32(f, defs, dup)?;
                                let (rv1, dl) = extract_half(f, defs, base)?;
                                (rv0 == rv1 && dl == (1 - kept_lane)).then(|| {
                                    let off = dl * 2;
                                    if hi_half { (rv0, off + 1, off) } else { (rv0, off, off + 1) }
                                })
                            };
                            if let (Some(&Inst::Const { val: c0, .. }), Some(&Inst::Const { val: c1, .. })) =
                                (defs.inst(f, lo), defs.inst(f, hi))
                            {
                                f.blocks[bi].insts[ii] = Inst::VecConst { dst, lo: c0, hi: c1 };
                                round_done += 1;
                                rewrote = true;
                            } else if lo == hi {
                                let repl = match extract_half(f, &defs, lo) {
                                    Some((rsv, 0))
                                        if matches!(defs.inst(f, rsv), Some(Inst::VecSplat { .. }))
                                            || matches!(
                                                defs.inst(f, rsv),
                                                Some(&Inst::VecConst { lo: a, hi: b, .. }) if a == b
                                            ) =>
                                    {
                                        rsv
                                    }
                                    _ => v_sp,
                                };
                                f.blocks[bi].insts[ii] = Inst::Copy { dst, ty: Ty::V128, src: repl };
                                round_done += 1;
                                rewrote = true;
                            } else if let (Some((rv0, 0)), Some((rv1, 1))) =
                                (extract_half(f, &defs, lo), extract_half(f, &defs, hi))
                                && rv0 == rv1
                            {
                                f.blocks[bi].insts[ii] = Inst::Copy { dst, ty: Ty::V128, src: rv0 };
                                round_done += 1;
                                rewrote = true;
                            } else if let Some((rv, src_lane, dst_lane)) =
                                half_dup(f, &defs, lo, hi, 0).or_else(|| half_dup(f, &defs, hi, lo, 1))
                            {
                                // `[v.0, v.1, v.2, v.2]` (`Vec3A::from(t.truncate())` in `glam`!) / half-lane dup32:
                                // stay 100% in FP/SIMD regs (`VecExtract(F32)` + `VecInsert(F32)`, zero GPR bounce!).
                                let sc = f.new_val(Ty::F32);
                                insert_before.push((
                                    bi,
                                    ii,
                                    Inst::VecExtract {
                                        dst: sc,
                                        dst_ty: Ty::F32,
                                        elem: VecElem::F32,
                                        vec: rv,
                                        lane: src_lane,
                                    },
                                ));
                                f.blocks[bi].insts[ii] =
                                    Inst::VecInsert { dst, elem: VecElem::F32, vec: rv, lane: dst_lane, val: sc };
                                round_done += 1;
                                rewrote = true;
                            } else if let Some((b0, i0)) = defs.pos(lo)
                                && let Some((b1, i1)) = defs.pos(hi)
                                && b0 == bi
                                && b1 == bi
                                && i0 < ii
                                && i1 < ii
                                && let Inst::Load { ty: Ty::I64, ptr: p0, off: off0, .. } = f.blocks[bi].insts[i0]
                                && let Inst::Load { ty: Ty::I64, ptr: p1, off: off1, .. } = f.blocks[bi].insts[i1]
                                && strip_copy_val(f, &defs, p0) == strip_copy_val(f, &defs, p1)
                                && off0.checked_add(8) == Some(off1)
                                && no_mem_write(&f.blocks[bi].insts[i0.min(i1) + 1..ii])
                            {
                                // Never clobber `lo`/`hi` loads here: `v_sp` or `hi` may still be live in
                                // another block (e.g. `memchr::Two::find_raw` sharing `v_sp` across `bb0`/`bb10`)
                                // or newly forwarded by a same-round `VecExtract -> Copy`. Reclaim only loads
                                // whose fresh global use count drops to 0 AFTER `gvn::dce` runs below!
                                f.blocks[bi].insts[ii] = Inst::VecLoad { dst, ptr: p0, off: off0 };
                                replaced_loads.insert(lo);
                                replaced_loads.insert(hi);
                                folded_load_vec.entry(lo).or_insert((dst, 0, bi));
                                folded_load_vec.entry(hi).or_insert((dst, 1, bi));
                                round_done += 1;
                                rewrote = true;
                            } else if let (Some((s0, e0, u0)), Some((s1, e1, u1))) =
                                (match_swar_const_shift64(f, &defs, lo), match_swar_const_shift64(f, &defs, hi))
                                && e0 == e1
                                && u0 == u1
                            {
                                // Paired 64-bit SWAR const shift (`u32x4_shr::<3>` in `base64-simd`, `u16x8_shl/shr`)
                                // -> single native `VecUn(UShrImm | ShlImm)` (`psrld`/`psrlw`/`ushr`)!
                                let src_vec = if let (Some((rv0, 0)), Some((rv1, 1))) =
                                    (extract_half(f, &defs, s0), extract_half(f, &defs, s1))
                                    && rv0 == rv1
                                {
                                    Some(rv0)
                                } else if let Some((b0, i0)) = defs.pos(s0)
                                    && let Some((b1, i1)) = defs.pos(s1)
                                    && b0 == bi
                                    && b1 == bi
                                    && i0 < ii
                                    && i1 < ii
                                    && let Inst::Load { ty: Ty::I64, ptr: p0, off: off0, .. } = f.blocks[bi].insts[i0]
                                    && let Inst::Load { ty: Ty::I64, ptr: p1, off: off1, .. } = f.blocks[bi].insts[i1]
                                    && strip_copy_val(f, &defs, p0) == strip_copy_val(f, &defs, p1)
                                    && off0.checked_add(8) == Some(off1)
                                    && no_mem_write(&f.blocks[bi].insts[i0.min(i1) + 1..ii])
                                {
                                    let p_clean = strip_copy_val(f, &defs, p0);
                                    let vl = if let Some(&(prev, ep)) = seen_vloads.get(&(p_clean, off0))
                                        && ep == mem_epoch
                                    {
                                        prev
                                    } else {
                                        let v = f.new_val(Ty::V128);
                                        insert_before.push((bi, ii, Inst::VecLoad { dst: v, ptr: p0, off: off0 }));
                                        seen_vloads.insert((p_clean, off0), (v, mem_epoch));
                                        v
                                    };
                                    replaced_loads.insert(s0);
                                    replaced_loads.insert(s1);
                                    folded_load_vec.entry(s0).or_insert((vl, 0, bi));
                                    folded_load_vec.entry(s1).or_insert((vl, 1, bi));
                                    Some(vl)
                                } else {
                                    None
                                };
                                if let Some(sv) = src_vec {
                                    f.blocks[bi].insts[ii] = Inst::VecUn { dst, elem: e0, op: u0, src: sv };
                                    round_done += 1;
                                    rewrote = true;
                                }
                            } else if let (Some((op0, a0, b0, im0)), Some((op1, a1, b1, im1))) =
                                (match_i64_bitwise(f, &defs, lo), match_i64_bitwise(f, &defs, hi))
                                && op0 == op1
                            {
                                // Paired 64-bit `And`/`Or`/`Xor` over `V128` halves (`x0 & m1`, `x3 | x4` in
                                // `base64-simd`!) -> single native `VecBin(I64, And|Or|Xor)` (`pand`/`por`/`pxor`).
                                #[derive(Clone, Copy)]
                                enum BitSrc {
                                    Vec(Val),
                                    Const(u64, u64),
                                }
                                let resolve_pair =
                                    |x0: Val, x1: Val, i0: Option<u64>, i1: Option<u64>| -> Option<BitSrc> {
                                        if let (Some(c0), Some(c1)) = (i0, i1) {
                                            return Some(BitSrc::Const(c0, c1));
                                        }
                                        if x0.is_valid() && x1.is_valid() {
                                            if let (Some((rv0, 0)), Some((rv1, 1))) =
                                                (extract_half(f, &defs, x0), extract_half(f, &defs, x1))
                                                && rv0 == rv1
                                            {
                                                return Some(BitSrc::Vec(rv0));
                                            }
                                            if let (
                                                Some(&Inst::Const { val: c0, .. }),
                                                Some(&Inst::Const { val: c1, .. }),
                                            ) = (defs.inst(f, x0), defs.inst(f, x1))
                                            {
                                                return Some(BitSrc::Const(c0, c1));
                                            }
                                        }
                                        None
                                    };
                                let pair = resolve_pair(a0, a1, None, None)
                                    .and_then(|la| resolve_pair(b0, b1, im0, im1).map(|rb| (la, rb)))
                                    .or_else(|| {
                                        if im0.is_none() && im1.is_none() {
                                            resolve_pair(a0, b1, None, None)
                                                .and_then(|la| resolve_pair(b0, a1, None, None).map(|rb| (la, rb)))
                                        } else {
                                            None
                                        }
                                    });
                                if let Some((ls, rs)) = pair {
                                    let lv = match ls {
                                        BitSrc::Vec(v) => v,
                                        BitSrc::Const(c0, c1) => {
                                            let vc = f.new_val(Ty::V128);
                                            insert_before.push((bi, ii, Inst::VecConst { dst: vc, lo: c0, hi: c1 }));
                                            vc
                                        }
                                    };
                                    let rv = match rs {
                                        BitSrc::Vec(v) => v,
                                        BitSrc::Const(c0, c1) => {
                                            let vc = f.new_val(Ty::V128);
                                            insert_before.push((bi, ii, Inst::VecConst { dst: vc, lo: c0, hi: c1 }));
                                            vc
                                        }
                                    };
                                    f.blocks[bi].insts[ii] =
                                        Inst::VecBin { dst, elem: VecElem::I64, op: op0, lhs: lv, rhs: rv };
                                    round_done += 1;
                                    rewrote = true;
                                }
                            }
                        }
                    }
                    Inst::Store { ty: Ty::I64, ptr: p0, off: off0, val: v0_raw } if ii + 1 < n_insts => {
                        if let Some((vec0, 0)) = extract_half(f, &defs, strip_copy_val(f, &defs, v0_raw))
                            && let Inst::Store { ty: Ty::I64, ptr: p1, off: off1, val: v1_raw } =
                                f.blocks[bi].insts[ii + 1]
                            && strip_copy_val(f, &defs, p0) == strip_copy_val(f, &defs, p1)
                            && off0.checked_add(8) == Some(off1)
                            && extract_half(f, &defs, strip_copy_val(f, &defs, v1_raw)) == Some((vec0, 1))
                        {
                            f.blocks[bi].insts[ii] = Inst::VecStore { ptr: p0, off: off0, val: vec0 };
                            dead_stores.push((bi, ii + 1));
                            skip_next = true;
                            round_done += 1;
                            rewrote = true;
                        }
                    }
                    _ => {}
                }
                // Same-block store-free `VecLoad` CSE (eliminates duplicate `ldr`/`ldp`/`movdqu` created by
                // `VecInsert -> VecLoad` folding in `base64-simd::decode_simd` & `memchr::Three::find_raw`!).
                if let Inst::VecLoad { dst, ptr, off } = f.blocks[bi].insts[ii] {
                    let key = (strip_copy_val(f, &defs, ptr), off);
                    if let Some(&(prev, ep)) = seen_vloads.get(&key)
                        && ep == mem_epoch
                    {
                        f.blocks[bi].insts[ii] = Inst::Copy { dst, ty: Ty::V128, src: prev };
                        if !rewrote {
                            round_done += 1;
                        }
                    } else {
                        seen_vloads.insert(key, (dst, mem_epoch));
                    }
                }
                // Dominator-scoped pure `V128` CSE (catches newly-identical `VecConst`/`VecBin`/`VecTbl`/`VecExtract`
                // cascades both within a block and across call-free dominated child blocks — `uuid-simd` & `glam`!).
                if let Some((dst, ty, key)) = pure_vec_key(f, &defs, &f.blocks[bi].insts[ii]) {
                    let hit = seen_vec.get(&key).copied().filter(|&(prev, def_bb, def_ep)| {
                        if def_bb == bi {
                            def_ep == cur_epoch
                        } else if def_ep != block_calls[def_bb] || cur_epoch != 0 {
                            false
                        } else if matches!(key, PureVecKey::Extract(Ty::F32 | Ty::F64, ..))
                            && defs.pos(prev).is_some_and(|(pb, pi)| {
                                matches!(
                                    f.blocks[pb].insts.get(pi + 1),
                                    Some(Inst::VecSplat { src, .. }) if *src == prev
                                )
                            })
                        {
                            // Preserve single-use `VecExtract -> VecSplat -> FMul` for ARM64 by-element `fmul`.
                            false
                        } else {
                            let same_cf_loop = {
                                let l0 = forest.of_block[def_bb];
                                let l1 = forest.of_block[bi];
                                l0 != NONE && l0 == l1 && !loop_has_call[l0 as usize]
                            };
                            !fn_has_call || same_cf_loop || (preds[bi].len() == 1 && preds[bi][0].index() == def_bb)
                        }
                    });
                    if let Some((prev, _, _)) = hit {
                        f.blocks[bi].insts[ii] = Inst::Copy { dst, ty, src: prev };
                        if !rewrote {
                            round_done += 1;
                        }
                    } else if !seen_vec.contains_key(&key) {
                        seen_vec.insert(key, (dst, bi, cur_epoch));
                        local_keys.push(key);
                    }
                }
            }
            undo_stack.push(local_keys);
        }
        if !dead_stores.is_empty() || !insert_before.is_empty() {
            enum Edit {
                DeadStore(usize),
                Ins(usize, Inst),
            }
            let mut by_blk: std::collections::BTreeMap<usize, Vec<Edit>> = std::collections::BTreeMap::new();
            dead_stores.sort_unstable();
            dead_stores.dedup();
            for (bi, idx) in dead_stores {
                by_blk.entry(bi).or_default().push(Edit::DeadStore(idx));
            }
            for (bi, idx, inst) in insert_before {
                by_blk.entry(bi).or_default().push(Edit::Ins(idx, inst));
            }
            for (bi, mut edits) in by_blk {
                edits.sort_by_key(|e| match *e {
                    Edit::DeadStore(i) => (i, 1u8),
                    Edit::Ins(i, _) => (i, 0u8),
                });
                for e in edits.into_iter().rev() {
                    match e {
                        Edit::DeadStore(idx) => {
                            f.blocks[bi].insts.remove(idx);
                        }
                        Edit::Ins(idx, inst) => f.blocks[bi].insts.insert(idx, inst),
                    }
                }
            }
        }
        total += round_done;
        if round_done == 0 && !ran_quads {
            ran_quads = true;
            let q = fold_splat_load_quads_and_vec3_sq(f);
            if q > 0 {
                total += q;
                continue;
            }
        }
        if round_done == 0 && round >= 2 {
            break;
        }
    }
    total += fold_pairwise_maxu_any_true(f, &dom);
    if !ran_quads {
        total += fold_splat_load_quads_and_vec3_sq(f);
    }
    total += hoist_loop_vconsts(f, &dom, &forest, &preds, &loop_has_call, fn_has_call);
    if total > 0 {
        // Propagate every `Copy` created by `fold_vec_packs` so `isel_vec` sees direct `VecSplat(F32) -> FMul`
        // (unlocking ARM64 NEON by-element `fmul.4s v, v_m, v_s[0]` in `glam`!) and DCE drops dead copies/loads.
        propagate_copies(f, Some(&mut folded_load_vec));
        crate::gvn::dce(f);
        let sunk_ext = sink_cold_vec_extracts(f, &dom, &forest);
        if sunk_ext > 0 {
            total += sunk_ext;
            crate::gvn::dce(f);
        }
        if !replaced_loads.is_empty() {
            total += sink_cold_folded_load_uses(f, &dom, &forest, &block_calls, &folded_load_vec);
            let mut uses = Vec::new();
            fill_uses(f, &mut uses);
            for b in &mut f.blocks {
                b.insts.retain(|inst| {
                    !matches!(inst, Inst::Load { dst, .. } if replaced_loads.contains(dst) && uses[dst.index()] == 0)
                });
            }
        }
    }
    total
}

/// Folds two `glam`-style hot-loop scalar patterns into `V128` without changing semantics:
/// 1. 4 contiguous `Load(F32, p, off + 0/4/8/12)` in a block (0 intervening writes) whose uses are `VecSplat(F32)` ->
///    1 `VecLoad(p, off)` + 4 `VecExtract(F32, v, 0..3)` (eliminates `ldp s + fmov + ldp s + fmov` on ARM64!).
/// 2. 2 contiguous `Load(I64, p, off + 0/8)` in a block whose uses are 32-bit half extracts feeding `Bitcast(F32)` ->
///    1 `VecLoad(p, off)` + 4 `VecExtract(F32, v, 0..3)` (eliminates `movq+shrq+movd` on x86_64!).
/// 3. 3 same-block `FltBin(F32, FMul, x_k, x_k)` where `x_0..x_2` are `VecExtract(F32, v, 0..2)` from the same `v` ->
///    1 `sq = VecBin(F32, FMul, v, v)` + 3 `VecExtract(F32, sq, 0..2)` (saves 2 `fmul`s AND drops `x_0..x_1` to
///    single-use `VecSplat`, unlocking ARM64 by-element `fmul.4s v, v_col, v[k]`!).
fn fold_splat_load_quads_and_vec3_sq(f: &mut SsaFn) -> usize {
    let mut done = 0usize;
    let mut uses = Vec::new();
    fill_uses(f, &mut uses);
    let defs = Defs::new(f);
    let mut splat_fed = vec![false; f.val_ty.len()];
    for b in &f.blocks {
        for inst in &b.insts {
            if let Inst::VecSplat { elem: VecElem::F32 | VecElem::I32, src, .. } = *inst {
                splat_fed[strip_copy_val(f, &defs, src).index()] = true;
            }
        }
    }
    let mut f32_quads: Vec<(usize, [usize; 4], Val, i32)> = Vec::new();
    let mut i64_pairs: Vec<(usize, usize, usize, Val, i32, Vec<(usize, u8, Val, Ty)>)> = Vec::new();
    let mut vec3_sqs: Vec<(usize, Val, [usize; 3])> = Vec::new();
    for (bi, b) in f.blocks.iter().enumerate() {
        let insts = &b.insts;
        let mut used_idx = vec![false; insts.len()];
        // 1. 4 contiguous `Load(F32)` feeding `VecSplat(F32)`.
        for i0 in 0..insts.len() {
            if used_idx[i0] {
                continue;
            }
            let Inst::Load { dst: d0, ty: Ty::F32, ptr: p0_raw, off: off0 } = insts[i0] else {
                continue;
            };
            if uses[d0.index()] != 1 || !splat_fed[d0.index()] {
                continue;
            }
            let p0 = strip_copy_val(f, &defs, p0_raw);
            let mut lanes = [None; 4];
            lanes[0] = Some(i0);
            for (j, inst) in insts.iter().enumerate().skip(i0 + 1) {
                if !no_mem_write(std::slice::from_ref(inst)) {
                    break;
                }
                if let Inst::Load { dst: dj, ty: Ty::F32, ptr: pj_raw, off } = *inst
                    && !used_idx[j]
                    && uses[dj.index()] == 1
                    && splat_fed[dj.index()]
                    && strip_copy_val(f, &defs, pj_raw) == p0
                    && let Some(delta) = off.checked_sub(off0)
                    && matches!(delta, 4 | 8 | 12)
                {
                    let slot = (delta / 4) as usize;
                    if lanes[slot].is_none() {
                        lanes[slot] = Some(j);
                    }
                }
            }
            if let [Some(a), Some(b_), Some(c), Some(d)] = lanes {
                for x in [a, b_, c, d] {
                    used_idx[x] = true;
                }
                f32_quads.push((bi, [a, b_, c, d], p0, off0));
            }
        }
        // 2. 2 contiguous `Load(I64)` whose uses are all 32-bit half extracts -> `Bitcast(F32)` -> `VecSplat(F32)`.
        for i0 in 0..insts.len() {
            if used_idx[i0] {
                continue;
            }
            let Inst::Load { dst: d0, ty: Ty::I64, ptr: p0_raw, off: off0 } = insts[i0] else {
                continue;
            };
            let p0 = strip_copy_val(f, &defs, p0_raw);
            let mut found_i1 = None;
            for (j, inst) in insts.iter().enumerate().skip(i0 + 1) {
                if !no_mem_write(std::slice::from_ref(inst)) {
                    break;
                }
                if let Inst::Load { ty: Ty::I64, ptr: pj_raw, off, .. } = *inst
                    && !used_idx[j]
                    && strip_copy_val(f, &defs, pj_raw) == p0
                    && off0.checked_add(8) == Some(off)
                {
                    found_i1 = Some(j);
                    break;
                }
            }
            let Some(i1) = found_i1 else { continue };
            let Inst::Load { dst: d1, .. } = insts[i1] else { continue };
            let mut bcasts: Vec<(usize, u8, Val, Ty)> = Vec::new();
            let mut has_splat = false;
            let mut seen_lanes = 0u8;
            for (k, inst) in insts.iter().enumerate().skip(i0 + 1) {
                let (dst_v, dst_ty, ts_raw) = match *inst {
                    Inst::Bitcast { dst: bd, dst_ty: Ty::F32, src: bs } => {
                        let s = strip_copy_val(f, &defs, bs);
                        let Some(&Inst::Trunc { dst_ty: Ty::I32, src_ty: Ty::I64, src: ts, .. }) = defs.inst(f, s)
                        else {
                            continue;
                        };
                        (bd, Ty::F32, ts)
                    }
                    Inst::Trunc { dst: td, dst_ty: Ty::I32, src_ty: Ty::I64, src: ts } => (td, Ty::I32, ts),
                    _ => continue,
                };
                let ts = strip_copy_val(f, &defs, ts_raw);
                let lane = if ts == d0 {
                    Some(0u8)
                } else if ts == d1 {
                    Some(2u8)
                } else if let Some(&Inst::IntBinImm { ty: Ty::I64, op: IntBinOp::LShr, lhs, imm: 32, .. }) =
                    defs.inst(f, ts)
                {
                    let l = strip_copy_val(f, &defs, lhs);
                    if l == d0 {
                        Some(1u8)
                    } else if l == d1 {
                        Some(3u8)
                    } else {
                        None
                    }
                } else {
                    None
                };
                if let Some(ln) = lane {
                    if splat_fed[dst_v.index()] {
                        has_splat = true;
                    }
                    seen_lanes |= 1u8 << ln;
                    bcasts.push((k, ln, dst_v, dst_ty));
                }
            }
            if has_splat && seen_lanes == 0b1111 {
                used_idx[i0] = true;
                used_idx[i1] = true;
                i64_pairs.push((bi, i0, i1, p0, off0, bcasts));
            }
        }
        // 3. 3 same-block `FltBin(F32, FMul, x, x)` where `x` are `VecExtract(F32, v, 0/1/2)` of the same `v`.
        let mut by_vec: std::collections::HashMap<Val, [Option<usize>; 3]> = std::collections::HashMap::new();
        for (k, inst) in insts.iter().enumerate() {
            if let Inst::FltBin { ty: Ty::F32, op: FltBinOp::FMul, lhs, rhs, .. } = *inst
                && strip_copy_val(f, &defs, lhs) == strip_copy_val(f, &defs, rhs)
                && let Some(&Inst::VecExtract { elem: VecElem::F32, vec, lane, .. }) =
                    defs.inst(f, strip_copy_val(f, &defs, lhs))
                && lane < 3
            {
                let v = strip_copy_val(f, &defs, vec);
                let e = by_vec.entry(v).or_default();
                if e[lane as usize].is_none() {
                    e[lane as usize] = Some(k);
                }
            }
        }
        for (v, slots) in by_vec {
            if let [Some(a), Some(b_), Some(c)] = slots {
                vec3_sqs.push((bi, v, [a, b_, c]));
            }
        }
    }
    // Apply edits (insertions sorted descending per block).
    let mut ins_by_blk: std::collections::BTreeMap<usize, Vec<(usize, Inst)>> = std::collections::BTreeMap::new();
    for (bi, idxs, ptr, off) in f32_quads {
        let vl = f.new_val(Ty::V128);
        let first_i = idxs[0];
        ins_by_blk.entry(bi).or_default().push((first_i, Inst::VecLoad { dst: vl, ptr, off }));
        for (lane, &idx) in idxs.iter().enumerate() {
            let Some(dst) = f.blocks[bi].insts[idx].dst() else { continue };
            f.blocks[bi].insts[idx] =
                Inst::VecExtract { dst, dst_ty: Ty::F32, elem: VecElem::F32, vec: vl, lane: lane as u8 };
        }
        done += 1;
    }
    for (bi, i0, _i1, ptr, off, bcasts) in i64_pairs {
        let vl = f.new_val(Ty::V128);
        ins_by_blk.entry(bi).or_default().push((i0, Inst::VecLoad { dst: vl, ptr, off }));
        for (k, lane, dst, dst_ty) in bcasts {
            let elem = if dst_ty == Ty::F32 { VecElem::F32 } else { VecElem::I32 };
            f.blocks[bi].insts[k] = Inst::VecExtract { dst, dst_ty, elem, vec: vl, lane };
        }
        done += 1;
    }
    for (bi, v, idxs) in vec3_sqs {
        let sq = f.new_val(Ty::V128);
        let first_i = *idxs.iter().min().unwrap();
        ins_by_blk
            .entry(bi)
            .or_default()
            .push((first_i, Inst::VecBin { dst: sq, elem: VecElem::F32, op: VecBinOp::FMul, lhs: v, rhs: v }));
        for (lane, &idx) in idxs.iter().enumerate() {
            let Some(dst) = f.blocks[bi].insts[idx].dst() else { continue };
            f.blocks[bi].insts[idx] =
                Inst::VecExtract { dst, dst_ty: Ty::F32, elem: VecElem::F32, vec: sq, lane: lane as u8 };
        }
        done += 1;
    }
    for (bi, mut edits) in ins_by_blk {
        edits.sort_by_key(|(idx, _)| *idx);
        for (idx, inst) in edits.into_iter().rev() {
            f.blocks[bi].insts.insert(idx, inst);
        }
    }
    done
}

fn runs_of_stores(f: &mut SsaFn, target: OptTarget) -> usize {
    let has_v128 = f.val_ty.contains(&Ty::V128);
    if !has_v128 && !f.blocks.iter().any(|b| !b.is_cold && has_block_seed(f, b)) {
        return 0;
    }
    crate::check::pass(f, "vectorize.straight", |f| {
        let said = crate::dump::wanted().is_some_and(|w| f.name.contains(w));
        let pre = if has_v128 { fold_vec_packs(f, target) } else { 0 };
        let main = straight(f, target, 1, &mut |f, b, lanes, gain| {
            if said {
                eprintln!("straight {} bb{b}: {lanes} lanes, {gain:?}", f.name);
            }
        });
        let post = if main > 0 && f.val_ty.contains(&Ty::V128) { fold_vec_packs(f, target) } else { 0 };
        // If `post` promoted new `V128` Phis (e.g. `glam` `bb4 -> bb5` `Vec3A` delta), run one follow-up pass so
        // downstream blocks immediately pack their consumers into `V128` as well!
        let (main2, post2) = if post > 0 {
            let m2 = straight(f, target, 1, &mut |f, b, lanes, gain| {
                if said {
                    eprintln!("straight2 {} bb{b}: {lanes} lanes, {gain:?}", f.name);
                }
            });
            let p2 = if m2 > 0 { fold_vec_packs(f, target) } else { 0 };
            (m2, p2)
        } else {
            (0, 0)
        };
        let done = pre + main + post + main2 + post2;
        if done > 0 {
            crate::gvn::dce(f);
        }
        done
    })
}

fn is_store(i: &Inst) -> bool {
    matches!(i, Inst::Store { .. } | Inst::StoreIdx { .. } | Inst::SlotStore { .. })
}

/// How many instructions are looked at again after changes, in one function: in very large blocks the rest stays as it is.
const WORK: usize = 1 << 26;

/// How often every value is used, reusing `uses` buffer capacity.
fn fill_uses(f: &SsaFn, uses: &mut Vec<u32>) {
    uses.clear();
    uses.resize(f.val_ty.len(), 0);
    for b in &f.blocks {
        b.phis.iter().flat_map(|p| &p.args).for_each(|a| uses[a.1.index()] += 1);
        b.insts.iter().for_each(|i| i.for_each_use(|v| uses[v.index()] += 1));
        b.term.for_each_use(|v| uses[v.index()] += 1);
    }
}

struct SlpScratch {
    vals: Values,
    uses: Vec<u32>,
    reachable: Vec<bool>,
}

impl SlpScratch {
    fn new() -> Self {
        Self { vals: Values::default(), uses: Vec::new(), reachable: Vec::new() }
    }

    fn reset(&mut self) {
        self.vals.reset();
        if self.uses.capacity() > 16_384 {
            self.uses = Vec::new();
        } else {
            self.uses.clear();
        }
        if self.reachable.capacity() > 4096 {
            self.reachable = Vec::new();
        } else {
            self.reachable.clear();
        }
    }
}

thread_local! {
    static SLP_SCRATCH: std::cell::RefCell<SlpScratch> = std::cell::RefCell::new(SlpScratch::new());
}

fn is_load(i: &Inst) -> bool {
    matches!(i, Inst::Load { .. } | Inst::LoadIdx { .. } | Inst::SlotLoad { .. })
}

fn is_red_op(op: IntBinOp) -> Option<VecBinOp> {
    match op {
        IntBinOp::Add => Some(VecBinOp::Add),
        IntBinOp::Mul => Some(VecBinOp::Mul),
        IntBinOp::And => Some(VecBinOp::And),
        IntBinOp::Or => Some(VecBinOp::Or),
        IntBinOp::Xor => Some(VecBinOp::Xor),
        _ => None,
    }
}

/// Whether the block has a store run or a load-backed integer/float/comparison reduction tree worth scanning.
fn has_seed<'a>(insts: impl Iterator<Item = &'a Inst>) -> bool {
    let (mut n_stores, mut n_loads, mut has_red) = (0u32, 0u32, false);
    for i in insts {
        if is_store(i) {
            n_stores += 1;
            if n_stores >= 2 {
                return true;
            }
        } else if is_load(i) {
            n_loads += 1;
        } else if let Inst::IntBin { op, .. } = *i
            && is_red_op(op).is_some()
        {
            has_red = true;
        } else if matches!(i, Inst::Select { .. } | Inst::FltBin { op: FltBinOp::FAdd | FltBinOp::FMul, .. }) {
            has_red = true;
        } else if matches!(i, Inst::VecInsert { elem: VecElem::I64, lane: 1, .. }) {
            return true;
        }
        if has_red && n_loads >= 2 {
            return true;
        }
    }
    false
}

/// Whether the terminator of `b` (or its enclosing loop header's backedge phis) can seed a zero-store `Shape::TupleOut`.
fn has_tuple_term_seed(f: &SsaFn, b: &crate::ir::Block, loop_hdr: Option<BlockId>) -> bool {
    if b.insts.len() < 2 {
        return false;
    }
    if let Some(hdr) = loop_hdr
        && f.blocks[hdr.index()].phis.len() >= 2
    {
        return true;
    }
    match &b.term {
        Terminator::Ret(rets) => rets.len() >= 2,
        _ => {
            let mut has_phi_pair = false;
            b.term.for_each_succ(|s| {
                if f.blocks[s.index()].phis.len() >= 2 {
                    has_phi_pair = true;
                }
            });
            has_phi_pair
        }
    }
}

fn has_block_seed(f: &SsaFn, b: &crate::ir::Block) -> bool {
    has_seed(b.insts.iter()) || has_tuple_term_seed(f, b, None) || (b.phis.len() >= 2 && b.insts.len() >= 2)
}

/// What tells one place in a segment from the others while it changes.
type Seed = (Option<u32>, Vec<(Atom, u64)>, u64, usize);

/// Hears of each tree: the block, how many lanes, what it saves (`None`: there is no tree).
type Said<'a> = dyn FnMut(&SsaFn, usize, usize, Option<i32>) + 'a;

/// Reachable blocks from entry (`bb0`) via O(B) DFS, used when the CFG is acyclic and needs no `DomTree`.
fn fill_reachable_blocks(f: &SsaFn, seen: &mut Vec<bool>) {
    seen.clear();
    seen.resize(f.blocks.len(), false);
    if f.blocks.is_empty() {
        return;
    }
    let mut stack = vec![0usize];
    seen[0] = true;
    while let Some(b) = stack.pop() {
        f.blocks[b].for_each_succ(|s| {
            let idx = s.index();
            if !seen[idx] {
                seen[idx] = true;
                stack.push(idx);
            }
        });
    }
}

/// [`run`] with trees that save at least `least` half instructions.
fn straight(f: &mut SsaFn, target: OptTarget, least: i32, said: &mut Said) -> usize {
    SLP_SCRATCH.with(|cell| {
        if let Ok(mut sc) = cell.try_borrow_mut() {
            sc.reset();
            let done = straight_with(f, target, least, said, &mut sc);
            sc.reset();
            done
        } else {
            let mut sc = SlpScratch::new();
            straight_with(f, target, least, said, &mut sc)
        }
    })
}

fn straight_with(f: &mut SsaFn, target: OptTarget, least: i32, said: &mut Said, sc: &mut SlpScratch) -> usize {
    let has_loop = super::may_have_loop(f);
    let (dom_forest, preds, has_reach) = if has_loop {
        let (dom, preds) = DomTree::compute_with_preds(f);
        let forest = LoopForest::build(f, &dom, &preds);
        (Some((dom, forest)), preds, false)
    } else if f.blocks.len() <= 1 {
        (None, vec![Vec::new(); f.blocks.len()], false)
    } else {
        fill_reachable_blocks(f, &mut sc.reachable);
        (None, f.preds(), true)
    };
    let vals = &mut sc.vals;
    let uses = &mut sc.uses;
    // Both for the whole function: what a change makes different is corrected.
    let mut defs = Defs::new(f);
    fill_uses(f, uses);
    let (mut done, mut work) = (0, 0);
    for b in 0..f.blocks.len() {
        let is_reachable = match &dom_forest {
            Some((dom, _)) => dom.rpo_idx[b] != u32::MAX,
            None => !has_reach || sc.reachable[b],
        };
        if f.blocks[b].is_cold || !is_reachable {
            continue;
        }
        let loop_hdr = dom_forest.as_ref().and_then(|(_, forest)| {
            let li = forest.of_block[b];
            (li != NONE).then(|| forest.loops[li as usize].header)
        });
        let tuple_tail = has_tuple_term_seed(f, &f.blocks[b], loop_hdr);
        if !tuple_tail && !has_seed(f.blocks[b].insts.iter()) {
            continue;
        }
        let pre = dom_forest.as_ref().and_then(|(dom, forest)| before_loops(f, forest, &preds, b).map(|p| (p, dom)));
        let mut start = 0;
        while start < f.blocks[b].insts.len() {
            if start > 0 && !tuple_tail && !has_seed(f.blocks[b].insts[start..].iter()) {
                break;
            }
            // Exhaust full-width 16B (and 32B interleave / reduction) trees across rounds BEFORE allowing sub-16B
            // partial-vector stores to split a full-width store run whose inputs were just vectorized!
            let mut next = start + 1;
            let mut may_have_partial_runs = true;
            for full_only in [true, false] {
                if !full_only && !may_have_partial_runs {
                    break;
                }
                for _ in 0..4 {
                    let mut tried: Vec<Seed> = Vec::new();
                    let mut changed = false;
                    loop {
                        let w = View { f, defs: &defs, preds: &preds };
                        let mut seg = Segment::new(&w, vals, b, start);
                        next = seg.end.max(start) + 1;
                        let (plan, has_runs) =
                            pick(&w, uses, vals, &mut seg, target, pre, loop_hdr, least, full_only, &mut tried, said);
                        let Some(plan) = plan else {
                            if full_only && !has_runs {
                                may_have_partial_runs = false;
                            }
                            break;
                        };
                        let (from, len) = (seg.start, f.blocks[b].insts.len());
                        let pre_block = pre.map(|(p, _)| p);
                        let early = pre_block.map(|p| (p, f.blocks[p.index()].insts.len()));
                        let old = &f.blocks[b].insts[from..seg.end];
                        old.iter().for_each(|i| i.for_each_use(|v| uses[v.index()] -= 1));
                        let sunk_blocks = emit::write(f, (&defs, &preds), &seg, &plan, pre_block);
                        uses.resize(f.val_ty.len(), 0);
                        let end = seg.end + f.blocks[b].insts.len() - len;
                        let mut new = f.blocks[b].insts[from..end].iter().collect::<Vec<_>>();
                        defs.again(f, BlockId(b as u32), from);
                        if let Some((p, n)) = early {
                            new.extend(&f.blocks[p.index()].insts[n..]);
                            defs.again(f, p, n);
                        }
                        for &(sb, cnt) in &sunk_blocks {
                            new.extend(&f.blocks[sb.index()].insts[..cnt]);
                            defs.again(f, sb, 0);
                        }
                        new.into_iter().for_each(|i| i.for_each_use(|v| uses[v.index()] += 1));
                        // Sweep pure vector ops in `from..end` whose multi-use consumers (e.g. `memchr::Three`
                        // shared `VecSplat(I64)`s) all vanished into `Shape::Simd64Bin` bundles.
                        let mut dead_any = false;
                        let mut di = end;
                        while di > from {
                            di -= 1;
                            let inst = &f.blocks[b].insts[di];
                            if matches!(
                                inst,
                                Inst::VecSplat { .. }
                                    | Inst::VecBin { .. }
                                    | Inst::VecUn { .. }
                                    | Inst::VecExtract { .. }
                                    | Inst::VecInsert { .. }
                                    | Inst::VecConst { .. }
                            ) && let Some(d) = inst.dst()
                                && uses[d.index()] == 0
                            {
                                let rem = f.blocks[b].insts.remove(di);
                                rem.for_each_use(|v| uses[v.index()] -= 1);
                                dead_any = true;
                            }
                        }
                        if dead_any {
                            defs.again(f, BlockId(b as u32), from);
                        }
                        debug_assert!(
                            f.val_ty.len() > 4096 || {
                                let mut check = Vec::new();
                                fill_uses(f, &mut check);
                                *uses == check
                            }
                        );
                        work += len;
                        if work > WORK {
                            return done + 1;
                        }
                        debug_assert!(f.verify().is_ok(), "{:?}\n{}", f.verify(), crate::dump::text(f));
                        changed = true;
                        done += 1;
                    }
                    if !changed {
                        break;
                    }
                }
            }
            start = next;
        }
    }
    done
}

/// The next run of stores in `seg` whose tree pays, and whether `seg` contains any contiguous store runs at all.
#[allow(clippy::too_many_arguments)]
fn pick(
    w: &View,
    uses: &[u32],
    vals: &mut Values,
    seg: &mut Segment,
    target: OptTarget,
    pre: Option<(BlockId, &DomTree)>,
    loop_hdr: Option<BlockId>,
    least: i32,
    full_only: bool,
    tried: &mut Vec<Seed>,
    said: &mut Said,
) -> (Option<emit::Plan>, bool) {
    let runs = runs(w, seg);
    let has_runs = !runs.is_empty();
    let (reds, flt_reds, bool_reds, vec_packs, tuple_outs) = if full_only {
        (
            reduce_seeds(w, seg, uses),
            flt_reduce_seeds(w, seg, uses),
            bool_cmp_reduce_seeds(w, seg, uses),
            vec_pack_seeds(w, seg, uses),
            tuple_out_seeds(w, seg, loop_hdr),
        )
    } else {
        (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new())
    };
    if !has_runs
        && reds.is_empty()
        && flt_reds.is_empty()
        && bool_reds.is_empty()
        && vec_packs.is_empty()
        && tuple_outs.is_empty()
    {
        return (None, false);
    }
    seg.order(w, vals);
    let min_bytes = if full_only { 16 } else { 4 };
    for r in &runs {
        // The most lanes first, from every start.
        let one = 16 / r.size as usize;
        // For `2x V128` (32B: `4x f64/i64`, `8x f32/i32`, `16x i16`), try a unified dual-vector tree first so
        // shared splats/constants are amortized once and ARM64 pairs `ldp q / stp q` across both vectors!
        // When a `grow_wide2` tree had to fall back to `Gather`/`Perm` (e.g. AoS `Complex<f32>`), compare against
        // `grow_interleave2` and pick whichever saves strictly more!
        if full_only && matches!(one, 2 | 4 | 8) && r.at.len() >= 2 * one {
            let two = 2 * one;
            for s in 0..(r.at.len() + 1).saturating_sub(two) {
                let at = &r.at[s..s + two];
                let seed = (r.slot, r.lin.terms().to_vec(), at[0].0 as u64, 400 + two);
                if tried.contains(&seed) {
                    continue;
                }
                tried.push(seed);
                let mut t = Tree::new(w, seg, uses, target, pre);
                let gain = t.grow_wide2(at.iter().map(|x| x.1).collect()).map(|()| t.gain());
                said(w.f, seg.block, two, gain);
                if let Some(g) = gain.filter(|&g| g >= least) {
                    let messy =
                        one > 2 && t.nodes.iter().any(|n| matches!(n.kind, tree::Kind::Gather | tree::Kind::Perm(_)));
                    if messy {
                        let mut ti = Tree::new(w, seg, uses, target, pre);
                        if let Some(gi) = ti.grow_interleave2(at.iter().map(|x| x.1).collect()).map(|()| ti.gain())
                            && gi > g
                        {
                            return (Some(emit::plan(ti)), has_runs);
                        }
                    }
                    return (Some(emit::plan(t)), has_runs);
                }
            }
        }
        let mut lanes = one;
        while lanes >= 2 && lanes * r.size as usize >= min_bytes {
            for s in 0..(r.at.len() + 1).saturating_sub(lanes) {
                let at = &r.at[s..s + lanes];
                let seed = (r.slot, r.lin.terms().to_vec(), at[0].0 as u64, lanes);
                if tried.contains(&seed) {
                    continue;
                }
                tried.push(seed);
                let mut t = Tree::new(w, seg, uses, target, pre);
                let gain = t.grow(at.iter().map(|x| x.1).collect()).map(|()| t.gain());
                said(w.f, seg.block, lanes, gain);
                if gain.is_some_and(|g| g >= least) {
                    return (Some(emit::plan(t)), has_runs);
                }
            }
            // Right after full-width contiguous tries fail, try stride-2 (32B) & stride-4 (64B) AoS interleaved stores!
            if lanes == one && one >= 2 && r.at.len() >= 2 * one {
                let two = 2 * one;
                for s in 0..(r.at.len() + 1).saturating_sub(two) {
                    let at = &r.at[s..s + two];
                    let seed = (r.slot, r.lin.terms().to_vec(), at[0].0 as u64, two);
                    if tried.contains(&seed) {
                        continue;
                    }
                    tried.push(seed);
                    let mut t = Tree::new(w, seg, uses, target, pre);
                    let gain = t.grow_interleave2(at.iter().map(|x| x.1).collect()).map(|()| t.gain());
                    said(w.f, seg.block, two, gain);
                    if gain.is_some_and(|g| g >= least) {
                        return (Some(emit::plan(t)), has_runs);
                    }
                }
                let four = 4 * one;
                if r.at.len() >= four {
                    for s in 0..(r.at.len() + 1).saturating_sub(four) {
                        let at = &r.at[s..s + four];
                        let seed = (r.slot, r.lin.terms().to_vec(), at[0].0 as u64, four);
                        if tried.contains(&seed) {
                            continue;
                        }
                        tried.push(seed);
                        let mut t = Tree::new(w, seg, uses, target, pre);
                        let gain = t.grow_interleave4(at.iter().map(|x| x.1).collect()).map(|()| t.gain());
                        said(w.f, seg.block, four, gain);
                        if gain.is_some_and(|g| g >= least) {
                            return (Some(emit::plan(t)), has_runs);
                        }
                    }
                }
            }
            lanes /= 2;
        }
    }
    // Try `VecPack` (`VecInsert(VecSplat(I64, lo), 1, hi)`) BEFORE horizontal `reds` so 16B-aligned SIMD
    // chains (`memchr`/`bstr`/`base64-simd`/`uuid-simd`) pack contiguously (`4x VecLoad`) instead of stride-2!
    for vp in vec_packs {
        let seed = (Some(u32::MAX - 4), Vec::new(), vp.members[0] as u64, 2);
        if tried.contains(&seed) {
            continue;
        }
        tried.push(seed);
        let mut t = Tree::new(w, seg, uses, target, pre);
        let gain = t.grow_vec_pack(vp.members, vp.lanes).map(|()| t.gain());
        said(w.f, seg.block, 2, gain);
        if gain.is_some_and(|g| g >= least) {
            return (Some(emit::plan(t)), has_runs);
        }
    }
    for red in reds {
        let lanes = red.leaves.len();
        let seed = (Some(u32::MAX), Vec::new(), red.members[0] as u64, lanes);
        if tried.contains(&seed) {
            continue;
        }
        tried.push(seed);
        let mut t = Tree::new(w, seg, uses, target, pre);
        let gain = t.grow_reduce(red.op, red.elem, red.members, red.leaves).map(|()| t.gain());
        said(w.f, seg.block, lanes, gain);
        if gain.is_some_and(|g| g >= least) {
            return (Some(emit::plan(t)), has_runs);
        }
    }
    for red in flt_reds {
        let lanes = red.leaves.len();
        let seed = (Some(u32::MAX - 1), Vec::new(), red.members[0] as u64, lanes);
        if tried.contains(&seed) {
            continue;
        }
        tried.push(seed);
        let mut t = Tree::new(w, seg, uses, target, pre);
        let gain = t.grow_ordered_reduce(red.op, red.elem, red.members, red.leaves, red.steps).map(|()| t.gain());
        said(w.f, seg.block, lanes, gain);
        if gain.is_some_and(|g| g >= least) {
            return (Some(emit::plan(t)), has_runs);
        }
    }
    for red in bool_reds {
        let lanes = red.lhs.len();
        let seed = (Some(u32::MAX - 2), Vec::new(), red.members[0] as u64, lanes);
        if tried.contains(&seed) {
            continue;
        }
        tried.push(seed);
        let mut t = Tree::new(w, seg, uses, target, pre);
        let gain =
            t.grow_bool_cmp_reduce(red.is_and, red.is_eq, red.elem, red.members, red.lhs, red.rhs).map(|()| t.gain());
        said(w.f, seg.block, lanes, gain);
        if gain.is_some_and(|g| g >= least) {
            return (Some(emit::plan(t)), has_runs);
        }
    }
    for tup in tuple_outs {
        let lanes = tup.lanes.len();
        let key = match tup.lanes[0] {
            Arg::Val(v) => v.0 as u64,
            Arg::Imm(k) => k,
        };
        let seed = (Some(u32::MAX - 3), Vec::new(), key, lanes);
        if tried.contains(&seed) {
            continue;
        }
        tried.push(seed);
        let mut t = Tree::new(w, seg, uses, target, pre);
        let gain = t.grow_tuple_out(tup.elem, tup.lanes).map(|()| t.gain());
        said(w.f, seg.block, lanes, gain);
        if gain.is_some_and(|g| g >= least) {
            return (Some(emit::plan(t)), has_runs);
        }
    }
    (None, has_runs)
}

struct BoolCmpReduceSeed {
    is_and: bool,
    is_eq: bool,
    elem: VecElem,
    members: Vec<u32>,
    lhs: Vec<Arg>,
    rhs: Vec<Arg>,
}

struct TupleOutSeed {
    elem: VecElem,
    lanes: Vec<Arg>,
}

struct VecPackSeed {
    members: Vec<u32>,
    lanes: Vec<Arg>,
}

/// Finds `VecInsert(VecSplat(I64, lo), 1, hi)` 16B vector builds in `seg` (e.g. `sroa`-dissolved feeds into
/// lifted NEON `vpmaxq_u8`/`vqtbl1q_u8`/`vqtbl2q_u8` in `memchr`, `bstr`, `base64-simd`, and `uuid-simd`).
fn vec_pack_seeds(w: &View, seg: &Segment, uses: &[u32]) -> Vec<VecPackSeed> {
    let insts = &w.f.blocks[seg.block].insts[seg.start..seg.end];
    let mut out = Vec::new();
    for (idx, inst) in insts.iter().enumerate() {
        let Inst::VecInsert { elem: VecElem::I64, vec: v0, lane: 1, val: hi, .. } = *inst else {
            continue;
        };
        if uses[v0.index()] != 1 {
            continue;
        }
        let Some(splat_idx) = seg.find(w.defs, v0) else { continue };
        let Inst::VecSplat { elem: VecElem::I64, src: lo, .. } = insts[splat_idx as usize] else {
            continue;
        };
        let same_whole = matches!(
            (w.defs.inst(w.f, lo), w.defs.inst(w.f, hi)),
            (
                Some(Inst::VecExtract { elem: e0, vec: v0, lane: 0, .. }),
                Some(Inst::VecExtract { elem: e1, vec: v1, lane: 1, .. }),
            ) if e0.bits() == 64 && e1.bits() == 64 && v0 == v1
        );
        let both_const = matches!(
            (w.defs.inst(w.f, lo), w.defs.inst(w.f, hi)),
            (Some(Inst::Const { .. }), Some(Inst::Const { .. }))
        );
        if lo == hi || (!same_whole && !both_const && seg.find(w.defs, lo).is_none() && seg.find(w.defs, hi).is_none())
        {
            continue;
        }
        out.push(VecPackSeed { members: vec![idx as u32, splat_idx], lanes: vec![Arg::Val(lo), Arg::Val(hi)] });
    }
    out
}

/// Extracts a single-use equality/inequality comparison leaf (`ICmp`, `ICmpImm`, or `FCmp`) at segment index `idx`.
fn cmp_leaf(insts: &[Inst], idx: usize) -> Option<(VecElem, bool, Arg, Arg)> {
    match insts[idx] {
        Inst::ICmp { ty, op: op @ (ICmpOp::Eq | ICmpOp::Ne), lhs, rhs, .. } => {
            Some((VecElem::of(ty)?, op == ICmpOp::Eq, Arg::Val(lhs), Arg::Val(rhs)))
        }
        Inst::ICmpImm { ty, op: op @ (ICmpOp::Eq | ICmpOp::Ne), lhs, imm, .. } => {
            Some((VecElem::of(ty)?, op == ICmpOp::Eq, Arg::Val(lhs), Arg::Imm(imm & ty.mask_u64())))
        }
        Inst::FCmp { ty, op: op @ (FCmpOp::Eq | FCmpOp::Ne), lhs, rhs, .. } => {
            Some((VecElem::of(ty)?, op == FCmpOp::Eq, Arg::Val(lhs), Arg::Val(rhs)))
        }
        _ => None,
    }
}

/// Finds horizontal boolean comparison chains (`(a0 == b0) & (a1 == b1) & ...` or `!=` `|`) matching `1x` or `2x V128`
/// comparisons of any lane width (`I8`/`I16`/`I32`/`I64`/`Ptr`/`F32`/`F64`), e.g. `#[derive(PartialEq)]`.
fn bool_cmp_reduce_seeds(w: &View, seg: &Segment, uses: &[u32]) -> Vec<BoolCmpReduceSeed> {
    let insts = &w.f.blocks[seg.block].insts[seg.start..seg.end];
    if seg.accesses.iter().filter(|a| !a.store).nth(1).is_none() {
        return Vec::new();
    }
    let bool_bin = |idx: usize| -> Option<(bool, Val, Val)> {
        match insts[idx] {
            Inst::IntBin { ty: Ty::I8, op: op @ (IntBinOp::And | IntBinOp::Or), lhs, rhs, .. } => {
                Some((op == IntBinOp::And, lhs, rhs))
            }
            _ => None,
        }
    };
    let mut consumed = vec![false; insts.len()];
    for idx in 0..insts.len() {
        let Some((is_and, lhs, rhs)) = bool_bin(idx) else { continue };
        for v in [lhs, rhs] {
            if let Some(j) = seg.find(w.defs, v)
                && uses[v.index()] == 1
                && bool_bin(j as usize).is_some_and(|(a2, ..)| a2 == is_and)
            {
                consumed[j as usize] = true;
            }
        }
    }
    let load_place = |a: Arg| -> Option<(Option<u32>, Lin)> {
        let Arg::Val(v) = a else { return None };
        let j = seg.find(w.defs, v)?;
        let acc = seg.access(j)?;
        (!acc.store).then_some((acc.place.slot, acc.place.lin))
    };
    let same_base = |a: &Option<(Option<u32>, Lin)>, b: &Option<(Option<u32>, Lin)>| -> bool {
        match (a, b) {
            (Some((sa, la)), Some((sb, lb))) => sa == sb && la.terms() == lb.terms(),
            _ => false,
        }
    };
    let mut out = Vec::new();
    for idx in 0..insts.len() {
        if consumed[idx] {
            continue;
        }
        let Some((is_and, lhs, rhs)) = bool_bin(idx) else { continue };
        let mut members = vec![idx as u32];
        let mut leaves: Vec<(u32, VecElem, bool, Arg, Arg)> = Vec::new();
        let mut stack = vec![rhs, lhs];
        let mut ok = true;
        while let Some(v) = stack.pop() {
            if leaves.len() + stack.len() > 33 {
                ok = false;
                break;
            }
            let Some(j) = seg.find(w.defs, v) else {
                ok = false;
                break;
            };
            if members.contains(&j) || uses[v.index()] != 1 {
                ok = false;
                break;
            }
            if let Some((a2, l2, r2)) = bool_bin(j as usize)
                && a2 == is_and
            {
                members.push(j);
                stack.push(r2);
                stack.push(l2);
            } else if let Some((elem, is_eq, cl, cr)) = cmp_leaf(insts, j as usize) {
                members.push(j);
                leaves.push((j, elem, is_eq, cl, cr));
            } else {
                ok = false;
                break;
            }
        }
        if !ok || leaves.len() < 2 {
            continue;
        }
        let elem = leaves[0].1;
        let is_eq = leaves[0].2;
        if !leaves.iter().all(|x| x.1 == elem && x.2 == is_eq) {
            continue;
        }
        let one = 128 / elem.bits() as usize;
        if leaves.len() != one && leaves.len() != 2 * one {
            continue;
        }
        // Canonicalize symmetric `(lhs, rhs)` pairs so loads from the same base align on the same side, then sort by offset.
        let mut pairs: Vec<(Arg, Arg)> = leaves
            .iter()
            .map(|&(_, _, _, l, r)| if load_place(l).is_none() && load_place(r).is_some() { (r, l) } else { (l, r) })
            .collect();
        let ref_l = pairs.iter().find_map(|&(l, _)| load_place(l));
        if ref_l.is_some() {
            for (l, r) in &mut pairs {
                let kl = load_place(*l);
                let kr = load_place(*r);
                if !same_base(&kl, &ref_l) && same_base(&kr, &ref_l) {
                    std::mem::swap(l, r);
                }
            }
        }
        let l_places: Vec<Option<(Option<u32>, Lin)>> = pairs.iter().map(|&(l, _)| load_place(l)).collect();
        if let Some((s0, l0)) = l_places[0]
            && l_places.iter().all(|p| p.is_some_and(|(s, l)| s == s0 && l.terms() == l0.terms()))
        {
            let mut order: Vec<usize> = (0..pairs.len()).collect();
            order.sort_by_key(|&i| l_places[i].unwrap().1.c as i64);
            pairs = order.into_iter().map(|i| pairs[i]).collect();
        }
        let (lhs_v, rhs_v): (Vec<Arg>, Vec<Arg>) = pairs.into_iter().unzip();
        let in_seg_cnt =
            lhs_v.iter().chain(&rhs_v).filter(|a| matches!(**a, Arg::Val(v) if seg.find(w.defs, v).is_some())).count();
        if in_seg_cnt < 2 {
            continue;
        }
        out.push(BoolCmpReduceSeed { is_and, is_eq, elem, members, lhs: lhs_v, rhs: rhs_v });
    }
    out
}

/// Unwraps an `sroa`-packed 2x`F32`-in-`I64` pair (`Or(ZExt(Bitcast(I32, f0)), Shl(ZExt(Bitcast(I32, f1)), 32))`)
/// in either operand order so split-body loops with `I64`-packed `Vec4` phis (`glam_loop`) expose their 4x`F32` roots.
fn unpack_f32_pair(w: &View, seg: &Segment, v: Val) -> Option<(Val, Val)> {
    let insts = &w.f.blocks[seg.block].insts[seg.start..seg.end];
    let strip_copy = |mut x: Val| -> Val {
        for _ in 0..4 {
            if let Some(j) = seg.find(w.defs, x)
                && let Inst::Copy { src, .. } = insts[j as usize]
            {
                x = src;
            } else {
                break;
            }
        }
        x
    };
    let j = seg.find(w.defs, strip_copy(v))?;
    let Inst::IntBin { ty: Ty::I64, op: IntBinOp::Or, lhs, rhs, .. } = insts[j as usize] else {
        return None;
    };
    let as_zext_f32 = |x: Val| -> Option<Val> {
        let mut x = strip_copy(x);
        if let Some(idx) = seg.find(w.defs, x)
            && let Inst::IntBinImm { ty: Ty::I64, op: IntBinOp::And, lhs: inner, imm: 0xFFFF_FFFF, .. } =
                insts[idx as usize]
        {
            x = strip_copy(inner);
        }
        let idx = seg.find(w.defs, x)?;
        let Inst::ZExt { dst_ty: Ty::I64, src, .. } = insts[idx as usize] else { return None };
        let bidx = seg.find(w.defs, strip_copy(src))?;
        let Inst::Bitcast { dst_ty: Ty::I32, src: f, .. } = insts[bidx as usize] else { return None };
        let f = strip_copy(f);
        (w.f.val_ty(f) == Ty::F32).then_some(f)
    };
    let as_shl32_f32 = |x: Val| -> Option<Val> {
        let idx = seg.find(w.defs, strip_copy(x))?;
        let Inst::IntBinImm { ty: Ty::I64, op: IntBinOp::Shl, lhs: z, imm: 32, .. } = insts[idx as usize] else {
            return None;
        };
        as_zext_f32(z)
    };
    if let (Some(f0), Some(f1)) = (as_zext_f32(lhs), as_shl32_f32(rhs)) {
        return Some((f0, f1));
    }
    if let (Some(f0), Some(f1)) = (as_zext_f32(rhs), as_shl32_f32(lhs)) {
        return Some((f0, f1));
    }
    None
}

/// Finds zero-store straight-line tuple roots from multi-register `Terminator::Ret`, sibling successor `Phi` args,
/// enclosing loop-header backedge `Phi`s, or float `VecSplat` lane groups (e.g. `glam` `Mat4 * Vec4` chains where
/// intermediate `t = m * p` feeds 4x `VecSplat(F32, t.x..t.w)` into `r = m_inv * t`!).
fn tuple_out_seeds(w: &View, seg: &Segment, loop_hdr: Option<BlockId>) -> Vec<TupleOutSeed> {
    let blk = &w.f.blocks[seg.block];
    let mut out = Vec::new();
    let push_groups = |vals: &[Val], allow_wide2: bool, out: &mut Vec<TupleOutSeed>| {
        if vals.len() < 2 {
            return;
        }
        // Group consecutive same-`VecElem` distinct values defined inside `seg`, unwrapping `sroa`-packed
        // 2x`F32`-in-`I64` pairs into their underlying `F32` lanes.
        let mut by_elem: Vec<(VecElem, Vec<Val>)> = Vec::new();
        let mut push_one = |v: Val| {
            if seg.find(w.defs, v).is_none() {
                return;
            }
            let Some(elem) = VecElem::of(w.f.val_ty(v)) else { return };
            if let Some((_, list)) = by_elem.iter_mut().find(|(e, _)| *e == elem) {
                list.push(v);
            } else {
                by_elem.push((elem, vec![v]));
            }
        };
        for &v in vals {
            if w.f.val_ty(v) == Ty::I64
                && let Some((f0, f1)) = unpack_f32_pair(w, seg, v)
            {
                push_one(f0);
                push_one(f1);
            } else {
                push_one(v);
            }
        }
        for (elem, list) in by_elem {
            let one = 128 / elem.bits() as usize;
            if one < 2 || one > 8 || list.len() < one {
                continue;
            }
            let same_extract = |slice: &[Val]| -> bool {
                matches!(w.defs.inst(w.f, slice[0]), Some(Inst::VecExtract { vec: v0, .. })
                    if slice.iter().all(|&v| matches!(w.defs.inst(w.f, v), Some(Inst::VecExtract { vec, .. }) if vec == v0)))
            };
            let has_distinct = |slice: &[Val]| -> bool { slice.iter().any(|&v| v != slice[0]) };
            if allow_wide2 && list.len() >= 2 * one {
                let slice = &list[..2 * one];
                if has_distinct(slice) && !same_extract(slice) {
                    out.push(TupleOutSeed { elem, lanes: slice.iter().copied().map(Arg::Val).collect() });
                }
            }
            for chunk in list.chunks_exact(one) {
                if has_distinct(chunk) && !same_extract(chunk) {
                    out.push(TupleOutSeed { elem, lanes: chunk.iter().copied().map(Arg::Val).collect() });
                }
            }
            // If an unrelated scalar Phi misaligned the lane tuple, also try shifted `one`-wide windows.
            if list.len() > one && !list.len().is_multiple_of(one) && list.len() <= 24 {
                for (off, win) in list.windows(one).enumerate() {
                    if !off.is_multiple_of(one) && has_distinct(win) && !same_extract(win) {
                        out.push(TupleOutSeed { elem, lanes: win.iter().copied().map(Arg::Val).collect() });
                    }
                }
            }
        }
    };
    // Float `VecSplat` consumer groups anywhere in `blk` after `seg.start`: when an earlier SLP pass vectorizes
    // `r = m_inv * t`, it emits 4x `VecSplat(F32, t.x..t.w)` (or 2x `F64`); seeding those distinct isomorphic float
    // producers defined in `seg` lets the next SLP pass pack `t = m * p` into `V128` as well!
    let mut splat_groups: Vec<((VecElem, u8), Vec<Val>)> = Vec::new();
    for inst in &blk.insts[seg.start..] {
        let Inst::VecSplat { elem, src, .. } = *inst else {
            continue;
        };
        if !elem.is_float() || seg.find(w.defs, src).is_none() {
            continue;
        }
        let tag = match w.defs.inst(w.f, src) {
            Some(Inst::FltBin { op, .. }) => 1 + (*op as u8),
            Some(Inst::FltUn { op, .. }) => 16 + (*op as u8),
            Some(Inst::MAdd { .. }) => 32,
            Some(Inst::Load { .. } | Inst::LoadIdx { .. }) => 48,
            _ => continue,
        };
        let key = (elem, tag);
        if let Some((_, list)) = splat_groups.iter_mut().find(|(k, _)| *k == key) {
            if !list.contains(&src) {
                list.push(src);
            }
        } else {
            splat_groups.push((key, vec![src]));
        }
    }
    for ((elem, _), list) in splat_groups {
        let one = 128 / elem.bits() as usize;
        for chunk in list.chunks_exact(one) {
            out.push(TupleOutSeed { elem, lanes: chunk.iter().copied().map(Arg::Val).collect() });
        }
    }
    if seg.end != blk.insts.len() {
        return out;
    }
    match &blk.term {
        Terminator::Ret(rets) if rets.len() >= 2 => {
            let vals: Vec<Val> = rets.iter().map(|&(_, _, v)| v).collect();
            push_groups(&vals, true, &mut out);
        }
        _ => {
            let from = BlockId(seg.block as u32);
            let mut seen_succ = Vec::new();
            blk.term.for_each_succ(|s| {
                if !seen_succ.contains(&s) {
                    seen_succ.push(s);
                }
            });
            for &s in &seen_succ {
                let phis = &w.f.blocks[s.index()].phis;
                if phis.len() < 2 {
                    continue;
                }
                let vals: Vec<Val> =
                    phis.iter().filter_map(|p| p.args.iter().find(|&&(bb, _)| bb == from).map(|&(_, v)| v)).collect();
                push_groups(&vals, false, &mut out);
            }
            // Split-body loop: a block in a loop (e.g. `glam_loop` header before `if rcp > 0.0`) computes
            // updated 4-lane accumulator values fed back to `loop_hdr.phis` via the loop latch!
            if let Some(hdr) = loop_hdr
                && !seen_succ.contains(&hdr)
            {
                let phis = &w.f.blocks[hdr.index()].phis;
                if phis.len() >= 2 {
                    let vals: Vec<Val> = phis
                        .iter()
                        .filter_map(|p| p.args.iter().find_map(|&(_, v)| seg.find(w.defs, v).map(|_| v)))
                        .collect();
                    push_groups(&vals, false, &mut out);
                }
            }
        }
    }
    out
}

struct ReduceSeed {
    op: VecBinOp,
    elem: VecElem,
    members: Vec<u32>,
    leaves: Vec<Arg>,
}

/// Extracts a horizontal-reduction node (`IntBin` or `Select(ICmp)` `Min`/`Max`) at segment index `idx`.
fn red_node(
    w: &View,
    seg: &Segment,
    insts: &[Inst],
    uses: &[u32],
    idx: usize,
) -> Option<(Ty, VecBinOp, Val, Val, Option<u32>)> {
    match insts[idx] {
        Inst::IntBin { ty, op, lhs, rhs, .. } if ty != Ty::Ptr => Some((ty, is_red_op(op)?, lhs, rhs, None)),
        Inst::Select { ty, cond, tval, fval, .. } if ty != Ty::Ptr && ty != Ty::I64 && uses[cond.index()] == 1 => {
            let cj = seg.find(w.defs, cond)?;
            let Inst::ICmp { ty: cty, op, lhs, rhs, .. } = insts[cj as usize] else { return None };
            if cty != ty {
                return None;
            }
            let vop = match (op, tval == lhs && fval == rhs, fval == lhs && tval == rhs) {
                (ICmpOp::SLt | ICmpOp::SLe, true, _) | (ICmpOp::SGt | ICmpOp::SGe, _, true) => VecBinOp::MinS,
                (ICmpOp::SGt | ICmpOp::SGe, true, _) | (ICmpOp::SLt | ICmpOp::SLe, _, true) => VecBinOp::MaxS,
                (ICmpOp::ULt | ICmpOp::ULe, true, _) | (ICmpOp::UGt | ICmpOp::UGe, _, true) => VecBinOp::MinU,
                (ICmpOp::UGt | ICmpOp::UGe, true, _) | (ICmpOp::ULt | ICmpOp::ULe, _, true) => VecBinOp::MaxU,
                _ => return None,
            };
            Some((ty, vop, lhs, rhs, Some(cj)))
        }
        _ => None,
    }
}

/// Finds horizontal integer reduction trees (`Add`/`Mul`/`And`/`Or`/`Xor`/`Min`/`Max`) whose leaves fill `1x` or `2x V128`.
fn reduce_seeds(w: &View, seg: &Segment, uses: &[u32]) -> Vec<ReduceSeed> {
    let insts = &w.f.blocks[seg.block].insts[seg.start..seg.end];
    if seg.accesses.iter().filter(|a| !a.store).nth(1).is_none() {
        return Vec::new();
    }
    // Mark instructions already consumed as a child of a same-(ty, op) reduction node in this segment.
    let mut consumed = vec![false; insts.len()];
    for idx in 0..insts.len() {
        let Some((ty, vop, lhs, rhs, parent_cj)) = red_node(w, seg, insts, uses, idx) else { continue };
        let need_uses = if parent_cj.is_some() { 2 } else { 1 };
        if parent_cj.is_some() && lhs == rhs {
            continue;
        }
        for v in [lhs, rhs] {
            if let Some(j) = seg.find(w.defs, v)
                && uses[v.index()] == need_uses
                && red_node(w, seg, insts, uses, j as usize).is_some_and(|(t2, o2, ..)| t2 == ty && o2 == vop)
            {
                consumed[j as usize] = true;
            }
        }
    }
    let mut out = Vec::new();
    for idx in 0..insts.len() {
        if consumed[idx] {
            continue;
        }
        let Some((ty, vop, lhs, rhs, root_cj)) = red_node(w, seg, insts, uses, idx) else { continue };
        if root_cj.is_some() && lhs == rhs {
            continue;
        }
        let Some(elem) = VecElem::of(ty) else { continue };
        let one = 128 / elem.bits() as usize;
        let max_need = 2 * one;
        let mut members = vec![idx as u32];
        if let Some(cj) = root_cj {
            members.push(cj);
        }
        let need_uses = if root_cj.is_some() { 2 } else { 1 };
        let mut n_ops = 1usize;
        let mut leaves: Vec<Val> = Vec::new();
        let mut stack = vec![rhs, lhs];
        while let Some(v) = stack.pop() {
            if leaves.len() + stack.len() > max_need + 1 {
                break;
            }
            if let Some(j) = seg.find(w.defs, v)
                && !members.contains(&j)
                && uses[v.index()] == need_uses
                && let Some((t2, o2, l2, r2, cj)) = red_node(w, seg, insts, uses, j as usize)
                && t2 == ty
                && o2 == vop
                && (cj.is_none() || l2 != r2)
                && cj.is_none_or(|c| !members.contains(&c))
            {
                members.push(j);
                if let Some(c) = cj {
                    members.push(c);
                }
                n_ops += 1;
                stack.push(r2);
                stack.push(l2);
            } else {
                leaves.push(v);
            }
        }
        if (leaves.len() != one && leaves.len() != max_need) || n_ops != leaves.len() - 1 {
            continue;
        }
        // Require at least 2 leaves defined inside the segment so we don't try pure external gathers, and never
        // re-seed a reduction whose leaves are already `VecExtract`s of a single vector (avoids re-folding an extract fallback).
        if leaves.iter().filter(|&&v| seg.find(w.defs, v).is_some()).count() < 2 {
            continue;
        }
        if let Some(Inst::VecExtract { vec: v0, .. }) = w.defs.inst(w.f, leaves[0])
            && leaves.iter().all(|&v| matches!(w.defs.inst(w.f, v), Some(Inst::VecExtract { vec, .. }) if vec == v0))
        {
            continue;
        }
        // Sort leaves by their underlying load offset (checking both sides of commutative ops) so out-of-order sums
        // and 32B (`4x u64`) XOR-OR struct comparisons pack into contiguous `1x`/`2x V128` loads!
        fn load_key(w: &View, seg: &Segment, insts: &[Inst], v: Val, depth: u8) -> Option<(Option<u32>, i64)> {
            if depth == 0 {
                return None;
            }
            let j = seg.find(w.defs, v)?;
            match insts[j as usize] {
                Inst::Load { .. } | Inst::LoadIdx { .. } | Inst::SlotLoad { .. } => {
                    let a = seg.access(j)?;
                    Some((a.place.slot, a.place.lin.c as i64))
                }
                Inst::IntBin { op, lhs, rhs, .. } => {
                    let lk = load_key(w, seg, insts, lhs, depth - 1);
                    if matches!(op, IntBinOp::Add | IntBinOp::Mul | IntBinOp::And | IntBinOp::Or | IntBinOp::Xor) {
                        let rk = load_key(w, seg, insts, rhs, depth - 1);
                        match (lk, rk) {
                            (Some(a), Some(b)) => Some(a.min(b)),
                            (a, b) => a.or(b),
                        }
                    } else {
                        lk
                    }
                }
                Inst::IntBinImm { lhs, .. }
                | Inst::IntUn { src: lhs, .. }
                | Inst::ZExt { src: lhs, .. }
                | Inst::SExt { src: lhs, .. }
                | Inst::Trunc { src: lhs, .. }
                | Inst::Copy { src: lhs, .. }
                | Inst::Bitcast { src: lhs, .. } => load_key(w, seg, insts, lhs, depth - 1),
                _ => None,
            }
        }
        let keys: Vec<Option<(Option<u32>, i64)>> = leaves.iter().map(|&v| load_key(w, seg, insts, v, 4)).collect();
        if keys.iter().all(|k| k.is_some()) {
            let mut order: Vec<(usize, (Option<u32>, i64))> =
                keys.into_iter().enumerate().map(|(i, k)| (i, k.unwrap())).collect();
            order.sort_by_key(|x| x.1);
            leaves = order.into_iter().map(|(i, _)| leaves[i]).collect();
        }
        out.push(ReduceSeed { op: vop, elem, members, leaves: leaves.into_iter().map(Arg::Val).collect() });
    }
    out
}

struct FltReduceSeed {
    op: OrdOp,
    elem: VecElem,
    members: Vec<u32>,
    leaves: Vec<Arg>,
    steps: Vec<(OrdArg, OrdArg)>,
}

/// Finds horizontal floating-point `FAdd`/`FMul`/`FMin`/`FMax` reduction trees (`1x` or `2x V128` leaves, e.g. 4D dot
/// products and horizontal float min/max) while preserving the exact IEEE-754 binary tree topology and operand order!
fn flt_reduce_seeds(w: &View, seg: &Segment, uses: &[u32]) -> Vec<FltReduceSeed> {
    let insts = &w.f.blocks[seg.block].insts[seg.start..seg.end];
    if seg.accesses.iter().filter(|a| !a.store).nth(1).is_none() {
        return Vec::new();
    }
    let flt_node = |idx: usize| -> Option<(Ty, OrdOp, Val, Val, Option<u32>)> {
        match insts[idx] {
            Inst::FltBin {
                ty: ty @ (Ty::F32 | Ty::F64), op: op @ (FltBinOp::FAdd | FltBinOp::FMul), lhs, rhs, ..
            } => Some((ty, OrdOp::Flt(op), lhs, rhs, None)),
            Inst::Select { ty: ty @ (Ty::F32 | Ty::F64), cond, tval, fval, .. } if uses[cond.index()] == 1 => {
                let cj = seg.find(w.defs, cond)?;
                let Inst::FCmp {
                    ty: cty, op: cmp @ (FCmpOp::Lt | FCmpOp::Le | FCmpOp::Gt | FCmpOp::Ge), lhs, rhs, ..
                } = insts[cj as usize]
                else {
                    return None;
                };
                if cty != ty || lhs == rhs {
                    return None;
                }
                let swap = if tval == lhs && fval == rhs {
                    false
                } else if tval == rhs && fval == lhs {
                    true
                } else {
                    return None;
                };
                Some((ty, OrdOp::FMinMax(cmp, swap), lhs, rhs, Some(cj)))
            }
            _ => None,
        }
    };
    let mut consumed = vec![false; insts.len()];
    for idx in 0..insts.len() {
        let Some((ty, op, lhs, rhs, parent_cj)) = flt_node(idx) else { continue };
        let need_uses = if parent_cj.is_some() { 2 } else { 1 };
        for v in [lhs, rhs] {
            if let Some(j) = seg.find(w.defs, v)
                && uses[v.index()] == need_uses
                && flt_node(j as usize).is_some_and(|(t2, o2, ..)| t2 == ty && o2 == op)
            {
                consumed[j as usize] = true;
            }
        }
    }
    #[derive(Clone, Copy)]
    enum RawArg {
        Leaf(usize),
        Step(u8),
    }
    #[allow(clippy::too_many_arguments)]
    fn collect(
        w: &View,
        seg: &Segment,
        uses: &[u32],
        ty: Ty,
        op: OrdOp,
        need_uses: u32,
        v: Val,
        max_leaves: usize,
        members: &mut Vec<u32>,
        leaves: &mut Vec<Val>,
        steps: &mut Vec<(RawArg, RawArg)>,
        flt_node: &dyn Fn(usize) -> Option<(Ty, OrdOp, Val, Val, Option<u32>)>,
    ) -> Option<RawArg> {
        if leaves.len() > max_leaves {
            return None;
        }
        if let Some(j) = seg.find(w.defs, v)
            && !members.contains(&j)
            && uses[v.index()] == need_uses
            && let Some((t2, o2, lhs, rhs, cj)) = flt_node(j as usize)
            && t2 == ty
            && o2 == op
            && cj.is_none_or(|c| !members.contains(&c))
        {
            members.push(j);
            if let Some(c) = cj {
                members.push(c);
            }
            let l = collect(w, seg, uses, ty, op, need_uses, lhs, max_leaves, members, leaves, steps, flt_node)?;
            let r = collect(w, seg, uses, ty, op, need_uses, rhs, max_leaves, members, leaves, steps, flt_node)?;
            let s = steps.len() as u8;
            steps.push((l, r));
            return Some(RawArg::Step(s));
        }
        let idx = leaves.len();
        if idx >= max_leaves {
            return None;
        }
        leaves.push(v);
        Some(RawArg::Leaf(idx))
    }
    fn flt_load_key(w: &View, seg: &Segment, insts: &[Inst], v: Val, depth: u8) -> Option<(Option<u32>, i64)> {
        if depth == 0 {
            return None;
        }
        let j = seg.find(w.defs, v)?;
        match insts[j as usize] {
            Inst::Load { .. } | Inst::LoadIdx { .. } | Inst::SlotLoad { .. } => {
                let a = seg.access(j)?;
                Some((a.place.slot, a.place.lin.c as i64))
            }
            Inst::FltBin { op, lhs, rhs, .. } => {
                let lk = flt_load_key(w, seg, insts, lhs, depth - 1);
                if matches!(op, FltBinOp::FAdd | FltBinOp::FMul) {
                    let rk = flt_load_key(w, seg, insts, rhs, depth - 1);
                    match (lk, rk) {
                        (Some(a), Some(b)) => Some(a.min(b)),
                        (a, b) => a.or(b),
                    }
                } else {
                    lk
                }
            }
            Inst::FltUn { src: lhs, .. }
            | Inst::FpExt { src: lhs, .. }
            | Inst::FpTrunc { src: lhs, .. }
            | Inst::IntToFlt { src: lhs, .. }
            | Inst::Copy { src: lhs, .. }
            | Inst::Bitcast { src: lhs, .. } => flt_load_key(w, seg, insts, lhs, depth - 1),
            _ => None,
        }
    }
    let mut out = Vec::new();
    for idx in 0..insts.len() {
        if consumed[idx] {
            continue;
        }
        let Some((ty, op, lhs, rhs, root_cj)) = flt_node(idx) else { continue };
        let Some(elem) = VecElem::of(ty) else { continue };
        let one = 128 / elem.bits() as usize;
        let max_need = 2 * one;
        let need_uses = if root_cj.is_some() { 2 } else { 1 };
        let mut members = vec![idx as u32];
        if let Some(c) = root_cj {
            members.push(c);
        }
        let mut leaves: Vec<Val> = Vec::new();
        let mut raw_steps: Vec<(RawArg, RawArg)> = Vec::new();
        let Some(l) = collect(
            w,
            seg,
            uses,
            ty,
            op,
            need_uses,
            lhs,
            max_need,
            &mut members,
            &mut leaves,
            &mut raw_steps,
            &flt_node,
        ) else {
            continue;
        };
        let Some(r) = collect(
            w,
            seg,
            uses,
            ty,
            op,
            need_uses,
            rhs,
            max_need,
            &mut members,
            &mut leaves,
            &mut raw_steps,
            &flt_node,
        ) else {
            continue;
        };
        raw_steps.push((l, r));
        let expected_members = (leaves.len() - 1) * if root_cj.is_some() { 2 } else { 1 };
        if (leaves.len() != one && leaves.len() != max_need) || members.len() != expected_members {
            continue;
        }
        if leaves.iter().filter(|&&v| seg.find(w.defs, v).is_some()).count() < 2 {
            continue;
        }
        if let Some(Inst::VecExtract { vec: v0, .. }) = w.defs.inst(w.f, leaves[0])
            && leaves.iter().all(|&v| matches!(w.defs.inst(w.f, v), Some(Inst::VecExtract { vec, .. }) if vec == v0))
        {
            continue;
        }
        // Sort leaves by memory offset for contiguous `VecLoad`s while mapping every original leaf back to its exact
        // `(vec_idx, lane)` so `ord_steps` replays the 100% bit-exact IEEE-754 tree!
        let mut new_pos: Vec<usize> = (0..leaves.len()).collect();
        let keys: Vec<Option<(Option<u32>, i64)>> = leaves.iter().map(|&v| flt_load_key(w, seg, insts, v, 4)).collect();
        if keys.iter().all(|k| k.is_some()) {
            let mut order: Vec<(usize, (Option<u32>, i64))> =
                keys.into_iter().enumerate().map(|(i, k)| (i, k.unwrap())).collect();
            order.sort_by_key(|x| x.1);
            let sorted: Vec<Val> = order.iter().map(|&(i, _)| leaves[i]).collect();
            for (pos, &(old, _)) in order.iter().enumerate() {
                new_pos[old] = pos;
            }
            leaves = sorted;
        }
        let map_arg = |a: RawArg| match a {
            RawArg::Leaf(old) => {
                let p = new_pos[old];
                OrdArg::Lane((p / one) as u8, (p % one) as u8)
            }
            RawArg::Step(s) => OrdArg::Step(s),
        };
        let steps = raw_steps.into_iter().map(|(a, b)| (map_arg(a), map_arg(b))).collect();
        out.push(FltReduceSeed { op, elem, members, leaves: leaves.into_iter().map(Arg::Val).collect(), steps });
    }
    out
}

/// Stores of values of one size to places next to each other.
struct Run {
    slot: Option<u32>,
    lin: Lin,
    size: u32,
    /// Offset and instruction, in the order of the places.
    at: Vec<(i64, u32)>,
}

fn runs(w: &View, seg: &Segment) -> Vec<Run> {
    let insts = &w.f.blocks[seg.block].insts[seg.start..seg.end];
    let mut groups: Vec<(Run, VecElem)> = Vec::new();
    for a in seg.accesses.iter().filter(|a| a.store) {
        let (Inst::Store { ty, .. } | Inst::StoreIdx { ty, .. } | Inst::SlotStore { ty, .. }) = insts[a.at as usize]
        else {
            continue;
        };
        let Some(elem) = VecElem::of(if ty == Ty::Ptr { Ty::I64 } else { ty }) else { continue };
        let x = (a.place.lin.c as i64, a.at);
        let same = |r: &Run| r.slot == a.place.slot && r.lin.terms() == a.place.lin.terms();
        match groups.iter_mut().find(|(r, e)| *e == elem && same(r)) {
            Some((r, _)) => r.at.push(x),
            None => {
                let r = Run { slot: a.place.slot, lin: a.place.lin, size: ty.bytes(), at: vec![x] };
                groups.push((r, elem));
            }
        }
    }
    let mut out = Vec::new();
    for (mut r, _) in groups {
        // Of several stores to one place the last one.
        r.at.sort_unstable();
        r.at.reverse();
        r.at.dedup_by_key(|x| x.0);
        r.at.reverse();
        let size = r.size as i64;
        for part in r.at.chunk_by(|a, b| b.0 == a.0.wrapping_add(size)) {
            if part.len() >= 2 {
                out.push(Run { at: part.to_vec(), ..r });
            }
        }
    }
    out
}

/// The block that runs once before all loops around `b`, as far out as there is one.
fn before_loops(f: &SsaFn, forest: &LoopForest, preds: &[Vec<BlockId>], b: usize) -> Option<BlockId> {
    let mut l = Some(forest.of_block[b]).filter(|&l| l != NONE)? as usize;
    let mut found = None;
    loop {
        let Some(p) = forest.preheader(f, preds, l) else { return found };
        debug_assert!(matches!(f.blocks[p.index()].term, Terminator::Jump(_)));
        // Never hoist into a preheader whose trailing instruction is an unwinding `Call`: appending after it violates
        // `SsaFn::verify` (call-with-lpad must be last), and inserting before it could precede a call return value.
        if matches!(f.blocks[p.index()].insts.last(), Some(Inst::Call(ci)) if ci.lpad.is_some()) {
            return found;
        }
        found = Some(p);
        match forest.loops[l].parent {
            Some(up) => l = up as usize,
            None => return found,
        }
    }
}

#[cfg(test)]
mod tests;
