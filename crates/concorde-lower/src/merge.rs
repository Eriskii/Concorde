//! Merging the modules of the lowering shards (`shards.rs`) into one, by key. Every shard starts from a copy of the
//! module phase A built (the base) and only appends: functions, blocks, ops, rodata, data, imports, relocations. Which
//! shard lowered what depends on timing (shards take work from each other), so nothing in the merged module depends on
//! it: every function is placed by what it is, and every data item too (`merge_data.rs`).
//!
//! The merged functions are the base's, then the roots the shards lowered in the roots' order, then the claimed
//! instances in the order of their canonical forms (`canon.rs`), then the rare instances with no canonical form (each
//! shard that needs one lowers its own copy; these alone are placed by shard). Each function's ops and blocks follow in
//! the same order; base functions a shard lowered keep their ids and go first. Every reference in a shard's ops (a
//! function a shard lowered or only declared, a block, a data or rodata offset, an import) is rewritten to its merged
//! form while its ops are copied, on one thread per shard.

use crate::merge_data::Maps;
use concorde_codegen::ir::{LPAD_CATCH, Measured, MeasuredFn, ModuleBuf, Op, REF_DATA, REF_TLV};
use concorde_codegen::opcodes::*;
use concorde_ty::solve_cpu::tcx::FxMap;
use std::sync::OnceLock;

pub use crate::merge_data::{Item, ik, rodata};

/// Sizes of the base module (what every shard's module starts with).
#[derive(Clone, Copy, Debug)]
pub struct Base {
    pub ops: usize,
    pub funcs: usize,
    pub blocks: usize,
    pub rodata: usize,
    pub data: usize,
    pub imports: usize,
    pub relocs: usize,
    pub tlvs: usize,
    pub tdata: usize,
    pub tbss: u32,
    pub bound_words: u64,
}

impl Base {
    pub fn of(m: &ModuleBuf) -> Base {
        Base {
            ops: m.n_ops,
            funcs: m.n_funcs,
            blocks: m.n_blocks,
            rodata: m.rodata.len(),
            data: m.data.len(),
            imports: m.imports.len(),
            relocs: m.relocs.len(),
            tlvs: m.tlvs.len(),
            tdata: m.tdata.len(),
            tbss: m.tbss_len,
            bound_words: m.bound_words,
        }
    }
}

/// A shard's starting point from the base module `m`, in a module of capacity `caps`: the base's function ids are
/// taken (`n_funcs`), its images, imports, relocations and thread-locals copied, but none of its ops or blocks. A shard
/// only appends functions, and no function names a block of another, so the shard's ops and blocks start at 0 and the
/// merge places them after the base's (to the merge, a shard's base has no ops or blocks). A base of another build's
/// whole module (`prior.rs`) is not copied a function at a time per shard.
pub fn fork(
    ctx: &concorde_gpu::MetalContext,
    m: &ModuleBuf,
    caps: concorde_codegen::ir::Caps,
) -> Result<ModuleBuf, String> {
    Ok(fork_into(ModuleBuf::new(ctx, caps)?, m))
}

/// `fork` into `n`, a module as `ModuleBuf::new` makes it, of capacity enough for the copy and what will be added.
pub fn fork_into(mut n: ModuleBuf, m: &ModuleBuf) -> ModuleBuf {
    n.n_funcs = m.n_funcs;
    n.entry_func = m.entry_func;
    n.bound_words = m.bound_words;
    n.rodata = m.rodata.clone();
    n.data = m.data.clone();
    n.imports = m.imports.clone();
    n.weak_imports = m.weak_imports.clone();
    n.relocs = m.relocs.clone();
    n.tlvs = m.tlvs.clone();
    n.tdata = m.tdata.clone();
    n.tdata_relocs = m.tdata_relocs.clone();
    n.tbss_len = m.tbss_len;
    n.personality = m.personality;
    n.record_frame_objs = m.record_frame_objs;
    n
}

/// What a function of a shard is, the same in every shard.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ident {
    /// A function of the base (it keeps its id).
    Base,
    /// A root, by its index in the roots.
    Root(u32),
    /// A claimed instance, by its claim index (`shards::claim`).
    Claim(u32),
    /// An instance with no canonical form: the shard lowered its own copy.
    Local,
}

/// A function a shard lowered: its id there, its ops and blocks (`lo..hi` each), what it is, and whether it belongs
/// in the cold tail band (`#[cold]` or panic/oom/backtrace path) for deterministic hot/cold `__TEXT` page packing.
pub struct FnRec {
    pub fid: u32,
    pub ops: (u32, u32),
    pub blocks: (u32, u32),
    pub ident: Ident,
    pub is_cold: bool,
}

/// Deterministic cold-tail path classification for hot/cold `__TEXT` page packing (paired with `#[cold]`):
/// isolates panic, slice-index error, OOM, and backtrace machinery at the tail of `__TEXT,__text` so hot code packs
/// densely onto leading 16 KiB L1i/iTLB pages with 100% GPU == CPU byte-identity and `CONCORDE_CHAOS` determinism.
#[inline]
pub fn is_cold_def_path(path: &str) -> bool {
    path.starts_with("core::panicking::")
        || path.starts_with("std::panicking::")
        || path.starts_with("core::option::unwrap_failed")
        || path.starts_with("core::option::expect_failed")
        || path.starts_with("core::result::unwrap_failed")
        || path.starts_with("core::result::expect_failed")
        || path.starts_with("core::cell::panic_already_")
        || path.starts_with("alloc::raw_vec::handle_")
        || path.starts_with("alloc::raw_vec::capacity_overflow")
        || (path.starts_with("alloc::raw_vec::")
            && (path.ends_with("::grow_one")
                || path.ends_with("::grow_amortized")
                || path.ends_with("::finish_grow")
                || path.ends_with("::do_reserve_and_handle")))
        || (path.starts_with("smallvec::") && (path.ends_with("::grow") || path.ends_with("::try_grow")))
        || (path.starts_with("rustc_arena::") && path.ends_with("::grow"))
        || (path.starts_with("hashbrown::") && path.ends_with("::reserve_rehash"))
        || path.starts_with("core::slice::index::slice_")
        || path.starts_with("core::str::slice_error_")
        || path.starts_with("std::backtrace_rs::")
        || path.starts_with("std::sys::backtrace::")
        || path.starts_with("std::thread::local::panic_access_error")
        || path == "rustc_arena::outline"
        || path == "rustc_data_structures::outline"
        || path.ends_with("::MemDecoder::decoder_exhausted")
}

/// What a shard hands to the merge: its module, the functions it lowered (in the order of their ops), those it only
/// declared (id, what they are) and the data items it made, in order.
pub struct Appendix {
    pub m: ModuleBuf,
    pub funcs: Vec<FnRec>,
    pub decl: Vec<(u32, Ident)>,
    pub items: Vec<Item>,
    /// What the merge needs of the items, worked out by the shard (`merge_data::prepare`).
    pub prep: crate::merge_data::Prep,
}

/// The order of the functions the shards lowered: the position of each root (by index; `u32::MAX` for a root of the
/// base) among the roots the shards lowered, and of each claim (by index) among the claims.
pub struct Order<'a> {
    pub roots: &'a [u32],
    pub n_roots: usize,
    pub claims: &'a [u32],
}

/// Where a shard's functions went: the merged id of each function it added.
#[derive(Clone, Debug)]
pub struct Shift {
    pub base_funcs: u32,
    pub map: Vec<u32>,
}

impl Shift {
    /// The merged id of the shard's function `f`.
    pub fn func(&self, f: u32) -> u32 {
        if f < self.base_funcs { f } else { self.map[(f - self.base_funcs) as usize] }
    }
}

/// A shard function's place: merged id, first op and first block.
pub(crate) type Place = (u32, u32, u32);

/// Merges the shards' appendices into `out`, which holds the base and the merged rodata (`ro`: where each shard's
/// strings went, `merge_data::rodata`) and has room for everything. Returns where each shard's functions went and the
/// merged data offset of each static the shards gave room to, with what `beside` returned: it runs concurrently with
/// the op/block merge (on the Metal GPU when `ctx` is `Some` and `gpu_merge::enabled()`, else on CPU copy threads).
#[allow(clippy::too_many_arguments)]
pub fn merge<T: Send>(
    out: &mut ModuleBuf,
    ctx: Option<&concorde_gpu::MetalContext>,
    base: Base,
    shards: &[Appendix],
    order: &Order<'_>,
    ro: Vec<crate::merge_data::Spots>,
    import_check: Option<crate::worklist::ImportCheck>,
    beside: impl FnOnce(&[Shift], usize) -> T + Send,
) -> Result<(Merged, T), String> {
    merge_inner(out, ctx, crate::gpu_merge::enabled(), false, base, shards, order, ro, import_check, beside)
}

/// Like [`merge`], selecting the target architecture's stencil table (`is_x86`) for CPU op measurement.
#[allow(clippy::too_many_arguments)]
pub(crate) fn merge_for_arch<T: Send>(
    out: &mut ModuleBuf,
    ctx: Option<&concorde_gpu::MetalContext>,
    is_x86: bool,
    base: Base,
    shards: &[Appendix],
    order: &Order<'_>,
    ro: Vec<crate::merge_data::Spots>,
    import_check: Option<crate::worklist::ImportCheck>,
    beside: impl FnOnce(&[Shift], usize) -> T + Send,
) -> Result<(Merged, T), String> {
    merge_inner(out, ctx, crate::gpu_merge::enabled(), is_x86, base, shards, order, ro, import_check, beside)
}

/// Like [`merge`], unconditionally using the bounded Metal GPU merge kernel on `ctx` (for tests and parity checks).
#[allow(clippy::too_many_arguments)]
pub fn merge_gpu<T: Send>(
    out: &mut ModuleBuf,
    ctx: &concorde_gpu::MetalContext,
    base: Base,
    shards: &[Appendix],
    order: &Order<'_>,
    ro: Vec<crate::merge_data::Spots>,
    import_check: Option<crate::worklist::ImportCheck>,
    beside: impl FnOnce(&[Shift], usize) -> T + Send,
) -> Result<(Merged, T), String> {
    merge_inner(out, Some(ctx), true, false, base, shards, order, ro, import_check, beside)
}

#[allow(clippy::too_many_arguments)]
fn merge_inner<T: Send>(
    out: &mut ModuleBuf,
    ctx: Option<&concorde_gpu::MetalContext>,
    use_gpu: bool,
    is_x86: bool,
    base: Base,
    shards: &[Appendix],
    order: &Order<'_>,
    ro: Vec<crate::merge_data::Spots>,
    import_check: Option<crate::worklist::ImportCheck>,
    beside: impl FnOnce(&[Shift], usize) -> T + Send,
) -> Result<(Merged, T), String> {
    let span = concorde_cpu::trace::span("merge: places");
    let n_claims = order.claims.len();
    let mut slots: Vec<(u32, u32)> = vec![(u32::MAX, 0); order.n_roots + n_claims];
    let (mut base_lowered, mut locals) = (vec![], vec![]);
    for (s, sh) in shards.iter().enumerate() {
        for (r, rec) in sh.funcs.iter().enumerate() {
            let p = match rec.ident {
                Ident::Base => {
                    base_lowered.push((rec.fid, s as u32, r as u32));
                    continue;
                }
                Ident::Local => {
                    locals.push((s as u32, r as u32));
                    continue;
                }
                Ident::Root(i) => order.roots.get(i as usize).copied().unwrap_or(u32::MAX) as usize,
                Ident::Claim(g) => order.n_roots + order.claims.get(g as usize).copied().unwrap_or(u32::MAX) as usize,
            };
            match slots.get_mut(p) {
                Some(x) if x.0 == u32::MAX => *x = (s as u32, r as u32),
                Some(_) => return Err("lowering shards: a function was lowered twice".into()),
                None => return Err("lowering shards: a lowered function is neither a root nor claimed".into()),
            }
        }
    }
    if slots.iter().any(|x| x.0 == u32::MAX) {
        return Err("lowering shards: a root or claimed instance was not lowered".into());
    }
    base_lowered.sort_unstable();
    let mut place: Vec<Vec<Place>> = shards.iter().map(|sh| vec![(u32::MAX, 0, 0); sh.funcs.len()]).collect();
    let (mut o, mut b) = (out.n_ops as u32, out.n_blocks as u32);
    // Each shard function's position among the placed functions (in op order).
    let mut seq: Vec<Vec<u32>> = shards.iter().map(|sh| vec![0; sh.funcs.len()]).collect();
    let mut n_placed = 0u32;
    let mut put = |s: u32, r: u32, mf: u32| {
        let rec = &shards[s as usize].funcs[r as usize];
        place[s as usize][r as usize] = (mf, o, b);
        seq[s as usize][r as usize] = n_placed;
        n_placed += 1;
        o += rec.ops.1 - rec.ops.0;
        b += rec.blocks.1 - rec.blocks.0;
    };
    for &(fid, s, r) in &base_lowered {
        put(s, r, fid);
    }
    // Deterministic Hot/Cold `__TEXT` page packing: place all non-cold roots/claims/locals first in their exact
    // canonical order, followed by the cold tail band (`#[cold]` + panic/oom/backtrace paths) in exact canonical order.
    let mut slot_mf = vec![u32::MAX; slots.len()];
    let mut next_k = 0usize;
    for cold_band in [false, true] {
        for (p, &(s, r)) in slots.iter().enumerate() {
            if shards[s as usize].funcs[r as usize].is_cold == cold_band {
                let mf = (base.funcs + next_k) as u32;
                next_k += 1;
                slot_mf[p] = mf;
                put(s, r, mf);
            }
        }
        for &(s, r) in &locals {
            if shards[s as usize].funcs[r as usize].is_cold == cold_band {
                let mf = (base.funcs + next_k) as u32;
                next_k += 1;
                put(s, r, mf);
            }
        }
    }
    let n_funcs = base.funcs + slots.len() + locals.len();
    if o as usize > out.ops.len() || n_funcs > out.func_first_op.len() || b as usize > out.block_first_op.len() {
        let Some(ctx) = ctx else { return Err("merged module capacity exceeded".into()) };
        fn grow<T: Copy>(ctx: &concorde_gpu::MetalContext, buf: &mut concorde_gpu::GpuBuffer<T>, used: usize, need: usize, pad: usize) -> Result<(), String> {
            if need > buf.len() {
                // Exact post-merge sizing (aligned to 4096 elements) instead of `next_power_of_two()`:
                // avoids up to 512 MiB of dead trailing Metal buffer capacity on 18M–34M-op modules!
                let target = (need + pad).next_multiple_of(4096);
                let mut saved = Vec::new();
                if used <= 4096 {
                    if used > 0 {
                        saved.extend_from_slice(&buf.as_slice()[..used]);
                    }
                    // Release the old buffer BEFORE allocating the replacement so peak RAM doesn't double.
                    *buf = ctx.alloc_buffer::<T>(1)?;
                }
                let mut next = ctx.alloc_buffer::<T>(target)?;
                if !saved.is_empty() {
                    next.as_mut_slice()[..used].copy_from_slice(&saved);
                } else if used > 0 {
                    next.as_mut_slice()[..used].copy_from_slice(&buf.as_slice()[..used]);
                }
                *buf = next;
            }
            Ok(())
        }
        grow(ctx, &mut out.ops, out.n_ops, o as usize, 1 << 16)?;
        grow(ctx, &mut out.func_first_op, out.n_funcs, n_funcs, 1 << 12)?;
        grow(ctx, &mut out.block_first_op, out.n_blocks, b as usize, 1 << 14)?;
    }
    let root_id = |i: u32| order.roots.get(i as usize).filter(|&&p| p != u32::MAX).map(|&p| slot_mf[p as usize]);
    let claim_id = |g: u32| order.claims.get(g as usize).map(|&p| slot_mf[order.n_roots + p as usize]);
    let mut shifts = vec![];
    for (sh, pl) in shards.iter().zip(&place) {
        let mut map = vec![u32::MAX; sh.m.n_funcs - base.funcs];
        for (rec, p) in sh.funcs.iter().zip(pl) {
            if rec.fid as usize >= base.funcs {
                map[rec.fid as usize - base.funcs] = p.0;
            }
        }
        for &(f, id) in &sh.decl {
            let to = match id {
                Ident::Root(i) => root_id(i),
                Ident::Claim(g) => claim_id(g),
                Ident::Base | Ident::Local => None,
            };
            map[f as usize - base.funcs] = to.ok_or("lowering shards: a declared function no shard lowered")?;
        }
        if map.contains(&u32::MAX) {
            return Err("lowering shards: a shard's function is neither lowered nor resolved".into());
        }
        shifts.push(Shift { base_funcs: base.funcs as u32, map });
    }
    drop(span);
    for sh in shards {
        let m = &sh.m;
        if m.tlvs.len() != base.tlvs || m.tdata.len() != base.tdata || m.tbss_len != base.tbss {
            return Err("lowering shards: a shard added thread-locals (the merge does not place them)".into());
        }
    }
    let imports = crate::merge_data::imports(&mut out.imports, &base, shards);
    if shards.iter().any(|sh| sh.m.weak_imports.len() > out.weak_imports.len()) {
        out.weak_imports.extend(shards.iter().flat_map(|sh| sh.m.weak_imports.iter().cloned()));
        out.weak_imports.sort_unstable();
        out.weak_imports.dedup();
    }
    // The imports are final: whether the system has them is asked now, beside the rest of the merge.
    let missing = import_check.map(|f| {
        let names = out.imports.clone();
        std::thread::spawn(move || {
            let _span = concorde_cpu::trace::span("lower: imports the system lacks");
            f(&names)
        })
    });
    let (statics, misses, ext_calls, measured, aside) = if let Some(gpu_ctx) = ctx.filter(|_| use_gpu) {
        let _span = concorde_cpu::trace::span("merge: data and ops (gpu)");
        let (gpu_res, aside) = std::thread::scope(|sc| {
            let shifts_ref = &shifts;
            let aside = sc.spawn(move || beside(shifts_ref, n_funcs));
            let res = (|| -> Result<(FxMap<u32, u32>, usize, Vec<u32>, Option<Measured>), String> {
                let (laid, statics) = {
                    let _s = concorde_cpu::trace::span("merge: data layout");
                    crate::merge_data::layout(
                        &mut out.data,
                        &mut out.relocs,
                        &mut out.data_items,
                        &mut out.immut_data_items,
                        &mut out.pinned_data_items,
                        &mut out.vtable_method_relocs,
                        &mut out.vtable_method_sigs,
                        &base,
                        shards,
                        &shifts,
                        ro,
                    )?
                };
                let pending = {
                    let _s = concorde_cpu::trace::span("merge: gpu encode");
                    crate::gpu_merge::launch(gpu_ctx, out, &base, shards, &place, &shifts, &imports, &laid)?
                };
                if let Some(pending) = pending {
                    let (misses, ext_calls, overflow) = {
                        let _s = concorde_cpu::trace::span("merge: gpu wait");
                        pending.finish()?
                    };
                    if !overflow {
                        return Ok((statics, misses, ext_calls, None));
                    }
                }
                let (misses, ext_calls, measured) =
                    cpu_copy_and_point(out, is_x86, &base, shards, &place, &seq, &shifts, &imports, o, n_placed, || Some(&laid[..]), || {});
                Ok((statics, misses, ext_calls, Some(measured)))
            })();
            (res, aside.join())
        });
        let (statics, misses, ext_calls, measured) = gpu_res?;
        (statics, misses, ext_calls, measured, aside)
    } else {
        // CPU twin: copy ops on warm workers while laying out data, then point data addresses.
        let _span = concorde_cpu::trace::span("merge: data and ops");
        let maps: OnceLock<Option<Vec<Maps>>> = OnceLock::new();
        let (data, relocs, items, immut_items, pinned_items, vtable_method_relocs, vtable_method_sigs) = (
            &mut out.data,
            &mut out.relocs,
            &mut out.data_items,
            &mut out.immut_data_items,
            &mut out.pinned_data_items,
            &mut out.vtable_method_relocs,
            &mut out.vtable_method_sigs,
        );
        let (out_ops, out_ffo, out_bfo, lo) = (
            out.ops.as_mut_slice().as_mut_ptr(),
            out.func_first_op.as_mut_slice().as_mut_ptr(),
            out.block_first_op.as_mut_slice().as_mut_ptr(),
            out.n_ops as u32,
        );
        let (statics, misses, ext_calls, measured, aside) = std::thread::scope(|sc| {
            let shifts_ref = &shifts;
            let aside = sc.spawn(move || beside(shifts_ref, n_funcs));
            let mut statics: Result<FxMap<u32, u32>, String> = Ok(FxMap::default());
            let (misses, ext_calls, measured) = cpu_copy_raw(
                (out_ops, out_ffo, out_bfo), is_x86, lo, o, n_placed, &base, shards, &place, &seq, shifts_ref, &imports,
                || {
                    let _s = concorde_cpu::trace::span("merge: wait for the data layout");
                    maps.wait().as_deref()
                },
                || {
                    let laid = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        let _s = concorde_cpu::trace::span("merge: data layout");
                        crate::merge_data::layout(
                            data,
                            relocs,
                            items,
                            immut_items,
                            pinned_items,
                            vtable_method_relocs,
                            vtable_method_sigs,
                            &base,
                            shards,
                            shifts_ref,
                            ro,
                        )
                    }))
                    .unwrap_or_else(|_| Err("lowering shards: the data layout panicked".into()));
                    let (laid, st) = match laid {
                        Ok((m, st)) => (Some(m), Ok(st)),
                        Err(e) => (None, Err(e)),
                    };
                    statics = st;
                    let _ = maps.set(laid);
                },
            );
            (statics, misses, ext_calls, measured, aside.join())
        });
        (statics?, misses, ext_calls, Some(measured), aside)
    };
    let aside = aside.map_err(|_| "lowering shards: the work beside the merge panicked".to_string())?;
    if misses > 0 {
        return Err(format!("lowering shards: {misses} data addresses in no data item"));
    }
    out.n_ops = o as usize;
    out.n_funcs = n_funcs;
    out.n_blocks = b as usize;
    out.measured = measured.map(Box::new);
    out.bound_words = base.bound_words + shards.iter().map(|sh| sh.m.bound_words - base.bound_words).sum::<u64>();
    if shards.iter().any(|sh| !sh.m.func_frame_objs.is_empty()) {
        if out.func_frame_objs.len() < n_funcs {
            out.func_frame_objs.resize(n_funcs, (0, 0, 0));
        }
        let extra: usize = shards.iter().map(|sh| sh.m.frame_objs.len()).sum();
        out.frame_objs.reserve(extra);
        for (sh, pl) in shards.iter().zip(&place) {
            if sh.m.func_frame_objs.is_empty() || sh.m.frame_objs.is_empty() {
                continue;
            }
            let base_off = out.frame_objs.len() as u32;
            out.frame_objs.extend_from_slice(&sh.m.frame_objs);
            for (rec, &(mf, _, _)) in sh.funcs.iter().zip(pl) {
                if mf == u32::MAX {
                    continue;
                }
                if let Some(&(st, ln, fr)) = sh.m.func_frame_objs.get(rec.fid as usize)
                    && ln > 0
                {
                    out.func_frame_objs[mf as usize] = (base_off + st, ln, fr);
                }
            }
        }
    }
    out.has_nonnull |= shards.iter().any(|sh| sh.m.has_nonnull);
    if shards.iter().any(|sh| !sh.m.fn_hints.is_empty()) {
        if out.fn_hints.len() < n_funcs {
            out.fn_hints.resize(n_funcs, 0);
        }
        for (sh, pl) in shards.iter().zip(&place) {
            if sh.m.fn_hints.is_empty() {
                continue;
            }
            for (rec, &(mf, _, _)) in sh.funcs.iter().zip(pl) {
                if mf == u32::MAX {
                    continue;
                }
                if let Some(&h) = sh.m.fn_hints.get(rec.fid as usize)
                    && h != 0
                {
                    out.fn_hints[mf as usize] |= h;
                }
            }
        }
    }
    if shards.iter().any(|sh| !sh.m.param_noalias.is_empty()) {
        if out.param_noalias.len() < n_funcs {
            out.param_noalias.resize(n_funcs, 0);
        }
        for (sh, pl) in shards.iter().zip(&place) {
            if sh.m.param_noalias.is_empty() {
                continue;
            }
            for (rec, &(mf, _, _)) in sh.funcs.iter().zip(pl) {
                if mf == u32::MAX {
                    continue;
                }
                if let Some(&mask) = sh.m.param_noalias.get(rec.fid as usize)
                    && mask != 0
                {
                    out.param_noalias[mf as usize] |= mask;
                }
            }
        }
    }
    if shards.iter().any(|sh| !sh.m.param_readonly.is_empty()) {
        if out.param_readonly.len() < n_funcs {
            out.param_readonly.resize(n_funcs, 0);
        }
        for (sh, pl) in shards.iter().zip(&place) {
            if sh.m.param_readonly.is_empty() {
                continue;
            }
            for (rec, &(mf, _, _)) in sh.funcs.iter().zip(pl) {
                if mf == u32::MAX {
                    continue;
                }
                if let Some(&mask) = sh.m.param_readonly.get(rec.fid as usize)
                    && mask != 0
                {
                    out.param_readonly[mf as usize] |= mask;
                }
            }
        }
    }
    if shards.iter().any(|sh| !sh.m.param_word_freeze.is_empty()) {
        let mut fid_to_mf: Vec<u32> = Vec::new();
        for (sh, pl) in shards.iter().zip(&place) {
            if sh.m.param_word_freeze.is_empty() {
                continue;
            }
            fid_to_mf.clear();
            fid_to_mf.resize(sh.m.n_funcs, u32::MAX);
            for (rec, &(mf, _, _)) in sh.funcs.iter().zip(pl) {
                if mf != u32::MAX && (rec.fid as usize) < fid_to_mf.len() {
                    fid_to_mf[rec.fid as usize] = mf;
                }
            }
            for &(sfid, reg, mask) in &sh.m.param_word_freeze {
                if mask != 0
                    && let Some(&mf) = fid_to_mf.get(sfid as usize)
                    && mf != u32::MAX
                {
                    out.param_word_freeze.push((mf, reg, mask));
                }
            }
        }
        out.param_word_freeze.sort_unstable_by_key(|&(f, r, _)| (f, r));
        let mut w = 0usize;
        for i in 0..out.param_word_freeze.len() {
            let (f, r, m) = out.param_word_freeze[i];
            if w > 0 && out.param_word_freeze[w - 1].0 == f && out.param_word_freeze[w - 1].1 == r {
                out.param_word_freeze[w - 1].2 &= m;
            } else {
                out.param_word_freeze[w] = (f, r, m);
                w += 1;
            }
        }
        out.param_word_freeze.truncate(w);
        out.param_word_freeze.retain(|&(_, _, m)| m != 0);
    }
    if shards.iter().any(|sh| !sh.m.virt_call_sites.is_empty()) {
        for (sh, pl) in shards.iter().zip(&place) {
            if sh.m.virt_call_sites.is_empty() {
                continue;
            }
            for (rec, &(mf, dst_op, _)) in sh.funcs.iter().zip(pl) {
                if mf == u32::MAX {
                    continue;
                }
                let (src_lo, src_hi) = rec.ops;
                let start = sh.m.virt_call_sites.partition_point(|&(idx, _, _)| idx < src_lo);
                for &(idx, meth, sig_hash) in &sh.m.virt_call_sites[start..] {
                    if idx >= src_hi {
                        break;
                    }
                    out.virt_call_sites.push((dst_op + (idx - src_lo), meth, sig_hash));
                }
            }
        }
    }
    Ok((Merged { shifts, slot_mf, statics, missing, ext_calls }, aside))
}

#[allow(clippy::too_many_arguments)]
fn cpu_copy_and_point<'a>(
    out: &mut ModuleBuf,
    is_x86: bool,
    base: &Base,
    shards: &[Appendix],
    place: &[Vec<Place>],
    seq: &[Vec<u32>],
    shifts: &[Shift],
    imports: &[Vec<u32>],
    hi_op: u32,
    n_placed: u32,
    get_laid: impl Fn() -> Option<&'a [Maps]> + Sync,
    on_wait: impl FnOnce(),
) -> (usize, Vec<u32>, Measured) {
    let ptrs = (
        out.ops.as_mut_slice().as_mut_ptr(),
        out.func_first_op.as_mut_slice().as_mut_ptr(),
        out.block_first_op.as_mut_slice().as_mut_ptr(),
    );
    cpu_copy_raw(ptrs, is_x86, out.n_ops as u32, hi_op, n_placed, base, shards, place, seq, shifts, imports, get_laid, on_wait)
}

#[allow(clippy::too_many_arguments)]
fn cpu_copy_raw<'a>(
    (ops, funcs, blocks): (*mut Op, *mut u32, *mut u32),
    _is_x86: bool,
    lo: u32,
    hi_op: u32,
    n_placed: u32,
    base: &Base,
    shards: &[Appendix],
    place: &[Vec<Place>],
    seq: &[Vec<u32>],
    shifts: &[Shift],
    imports: &[Vec<u32>],
    get_laid: impl Fn() -> Option<&'a [Maps]> + Sync,
    on_wait: impl FnOnce(),
) -> (usize, Vec<u32>, Measured) {
    let mut measured = Measured { lo, hi: hi_op, funcs: Vec::with_capacity(n_placed as usize), refs: vec![] };
    let cols = Cols { ops, funcs, blocks, measured: measured.funcs.as_mut_ptr() };
    let srcs: Vec<(Src, &[u32])> = shards
        .iter()
        .map(|sh| {
            let m = &sh.m;
            ((&m.ops.as_slice()[..m.n_ops], &m.block_first_op.as_slice()[..m.n_blocks]), &m.func_first_op.as_slice()[..m.n_funcs])
        })
        .collect();
    let fns: Vec<&[FnRec]> = shards.iter().map(|sh| &sh.funcs[..]).collect();
    let results: Vec<std::sync::Mutex<Option<(usize, Vec<u32>, Vec<u32>)>>> =
        (0..fns.len()).map(|_| std::sync::Mutex::new(None)).collect();
    let body = |s: usize| {
        let sp = concorde_cpu::trace::span("merge: copy ops");
        let ctx = CopyCx {
            base, funcs: fns[s], pl: &place[s], sf: &shifts[s], imports: &imports[s],
            src: &srcs[s].0, ffo: srcs[s].1, seq: &seq[s][..], shard: s as u32,
        };
        let mut c = copy_ops(cols, &ctx);
        drop(sp);
        let laid = get_laid();
        let _sp = concorde_cpu::trace::span("merge: point data");
        let misses = match laid {
            Some(maps) => point_data(cols, base, &maps[s], &c.addrs, &c.addr_refs, &mut c.refs),
            None => 0,
        };
        *results[s].lock().unwrap_or_else(|e| e.into_inner()) = Some((misses, c.exts, c.refs));
    };
    crate::shards::run_workers(fns.len(), &body, on_wait);
    let (mut misses, mut exts) = (0, vec![]);
    for r in results {
        match r.into_inner().unwrap_or_else(|e| e.into_inner()) {
            Some((n, e, r)) => {
                misses += n;
                exts.extend(e);
                measured.refs.push(r);
            }
            None => misses += 1,
        }
    }
    exts.sort_unstable();
    // SAFETY: every shard thread wrote its disjoint slice of `measured.funcs` unless it panicked (counted in `misses`).
    if misses == 0 {
        unsafe { measured.funcs.set_len(n_placed as usize) };
    }
    (misses, exts, measured)
}

/// What `merge` gives back: where each shard's functions went, the merged data offset of each static the shards gave
/// room to, the import check under way (`Opts::import_check`) and the positions of the `CallExt` ops, in order.
pub struct Merged {
    pub shifts: Vec<Shift>,
    /// Merged `FuncId` for each ordered slot (`0..order.n_roots` roots, then `order.n_roots..` claims) after
    /// deterministic hot/cold `__TEXT` band packing.
    pub slot_mf: Vec<u32>,
    pub statics: FxMap<u32, u32>,
    pub missing: Option<std::thread::JoinHandle<Vec<bool>>>,
    pub ext_calls: Vec<u32>,
}

/// The merged module's columns, written by several threads at once at disjoint places, and what they measure
/// (`Measured`: functions by their position in op order).
#[derive(Clone, Copy)]
struct Cols {
    ops: *mut Op,
    funcs: *mut u32,
    blocks: *mut u32,
    measured: *mut MeasuredFn,
}

// SAFETY: each thread writes only the ops, function starts, block starts and measured functions of the functions its
// shard lowered, whose places (`merge`) do not overlap; nothing reads them until every thread is done.
unsafe impl Send for Cols {}
unsafe impl Sync for Cols {}

/// A shard's source columns as plain slices (the Metal buffers stay on the merging thread): the module's ops and block
/// starts.
type Src<'s> = (&'s [Op], &'s [u32]);

/// What `copy_ops` works on: one shard's functions (`funcs`) and their places (`pl`, and `seq`: their positions in op
/// order), the shard's function map and imports, and its source columns.
struct CopyCx<'a> {
    base: &'a Base,
    funcs: &'a [FnRec],
    pl: &'a [Place],
    sf: &'a Shift,
    imports: &'a [u32],
    src: &'a Src<'a>,
    ffo: &'a [u32],
    seq: &'a [u32],
    shard: u32,
}

/// What `copy_ops` gives back: where the shard's `GlobalAddr` ops went (for `point_data`) with, for each one of the data
/// image, the place of its reference in `refs` (`u32::MAX` for rodata); where its `CallExt` ops went; and the references
/// of its functions (`Measured::refs`).
struct Copied {
    addrs: Vec<u32>,
    addr_refs: Vec<u32>,
    exts: Vec<u32>,
    refs: Vec<u32>,
}

/// Copies and rewrites one shard's lowered functions' ops, function and block starts to their places, but for the data
/// addresses, recording each function's landing-pad flag and outgoing references (`Measured`).
fn copy_ops(cols: Cols, cx: &CopyCx<'_>) -> Copied {
    let CopyCx { base, funcs, pl, sf, imports, src, ffo, seq, shard } = *cx;
    let (mut addrs, mut addr_refs, mut exts, mut refs) = (
        Vec::with_capacity(funcs.len()),
        Vec::with_capacity(funcs.len()),
        Vec::new(),
        Vec::with_capacity(funcs.len().saturating_mul(2)),
    );
    // Each lowered function by its blocks, for references to a block outside the function being copied.
    let mut by_block: Vec<(u32, u32)> = funcs.iter().enumerate().map(|(r, f)| (f.blocks.0, r as u32)).collect();
    if !by_block.is_sorted_by_key(|x| x.0) {
        by_block.sort_unstable();
    }
    let block_of = |b: u32| -> u32 {
        let i = by_block.partition_point(|x| x.0 <= b);
        i.checked_sub(1)
            .map(|i| by_block[i])
            .filter(|x| b < funcs[x.1 as usize].blocks.1)
            .map_or(u32::MAX, |x| pl[x.1 as usize].2 + (b - funcs[x.1 as usize].blocks.0))
    };
    let (ops, bls) = *src;
    for (r, (rec, &(mf, new_op, new_block))) in funcs.iter().zip(pl).enumerate() {
        let block = |b: u32| -> u32 {
            if (b as usize) < base.blocks {
                b
            } else if (rec.blocks.0..rec.blocks.1).contains(&b) {
                new_block + (b - rec.blocks.0)
            } else {
                block_of(b)
            }
        };
        let shift = |p: u32| p.wrapping_sub(rec.ops.0).wrapping_add(new_op);
        let (refs0, mut pads) = (refs.len() as u32, false);
        let src_ops = &ops[rec.ops.0 as usize..rec.ops.1 as usize];
        // SAFETY: see `Cols`; each shard function owns a disjoint `[new_op..new_op + src_ops.len())` slice.
        let dst_ops = unsafe { std::slice::from_raw_parts_mut(cols.ops.add(new_op as usize), src_ops.len()) };
        for (k, (&s, dst)) in src_ops.iter().zip(dst_ops.iter_mut()).enumerate() {
            let mut op = s;
            match op.code {
                OP_CALL => {
                    if op.b & !LPAD_CATCH != 0 {
                        op.b = (block((op.b & !LPAD_CATCH) - 1) + 1) | (op.b & LPAD_CATCH);
                        pads = true;
                    }
                    op.a = sf.func(op.a);
                    refs.push(op.a);
                }
                OP_CALLIND => {
                    if op.b & !LPAD_CATCH != 0 {
                        op.b = (block((op.b & !LPAD_CATCH) - 1) + 1) | (op.b & LPAD_CATCH);
                        pads = true;
                    }
                }
                OP_CALLEXT => {
                    if op.b & !LPAD_CATCH != 0 {
                        op.b = (block((op.b & !LPAD_CATCH) - 1) + 1) | (op.b & LPAD_CATCH);
                        pads = true;
                    }
                    op.a = imports[op.a as usize];
                    exts.push(new_op + k as u32);
                }
                OP_TAILCALL | OP_FUNCADDR => {
                    op.a = sf.func(op.a);
                    refs.push(op.a);
                }
                OP_BR => op.a = block(op.a),
                OP_JMPNZ | OP_JMPZ => op.b = block(op.b),
                OP_JMP_EQ..=OP_JMP_SLE => op.d = block(op.d),
                // The address an import is bound to (an extern static): an import as a `CallExt`'s.
                OP_GLOBALADDR if op.flags & 7 == 2 => {
                    op.a = imports[op.a as usize];
                    exts.push(new_op + k as u32);
                }
                OP_GLOBALADDR => {
                    addrs.push(new_op + k as u32);
                    // A data address is a reference; its merged offset comes in `point_data`.
                    if op.flags & 1 == 0 {
                        addr_refs.push(refs.len() as u32);
                        refs.push(REF_DATA);
                    } else {
                        addr_refs.push(u32::MAX);
                    }
                }
                OP_TLSADDR => refs.push(REF_TLV | op.a),
                _ => {}
            }
            *dst = op;
        }
        // `words = 0` (`!= u32::MAX`) marks the function as measured; codegen measures exact stencil words per op.
        let mf_rec = MeasuredFn { first: new_op, id: mf, words: 0, pads, refs: (shard, refs0, refs.len() as u32) };
        // SAFETY: see `Cols`.
        unsafe { *cols.measured.add(seq[r] as usize) = mf_rec };
        for blk in rec.blocks.0..rec.blocks.1 {
            let raw = bls[blk as usize];
            let shifted = if raw < rec.ops.0 || raw > rec.ops.1 { u32::MAX } else { shift(raw) };
            // SAFETY: see `Cols`.
            unsafe { *cols.blocks.add((new_block + (blk - rec.blocks.0)) as usize) = shifted };
        }
        // SAFETY: see `Cols`.
        unsafe { *cols.funcs.add(mf as usize) = shift(ffo[rec.fid as usize]) };
    }
    Copied { addrs, addr_refs, exts, refs }
}

/// Points the shard's `GlobalAddr` ops (at `addrs` in the merged ops) at the merged rodata or data, and their references
/// (`addr_refs` into `refs`) at the merged data; returns how many name no item.
fn point_data(cols: Cols, base: &Base, mp: &Maps, addrs: &[u32], addr_refs: &[u32], refs: &mut [u32]) -> usize {
    let mut misses = 0;
    for (&at, &r) in addrs.iter().zip(addr_refs) {
        // SAFETY: see `Cols`: these are this shard's ops, written by this thread.
        let op = unsafe { &mut *cols.ops.add(at as usize) };
        op.a = if op.flags & 1 != 0 { mp.ro(base, op.a) } else { mp.data(base, op.a) };
        misses += (op.a == u32::MAX) as usize;
        if let Some(x) = refs.get_mut(r as usize) {
            *x = REF_DATA | op.a;
        }
    }
    misses
}

#[cfg(test)]
mod tests {
    use super::is_cold_def_path;
    use concorde_codegen::ir::{
        Caps, FN_HINT_COLD, FN_HINT_INLINE, FN_HINT_INLINE_ALWAYS, FN_HINT_INLINE_NEVER, FN_HINT_RET_BOOL,
        FN_HINT_SRET, ModuleBuf,
    };
    use concorde_gpu::MetalContext;

    #[test]
    fn module_fn_hints_round_trip_and_zero_overhead_when_unset() {
        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 8, funcs: 4, blocks: 4 }).unwrap();
        assert!(m.fn_hints.is_empty());
        m.set_fn_hint(2, 0);
        assert!(m.fn_hints.is_empty(), "setting 0 hints must not allocate");
        assert_eq!(m.fn_hint(2), 0);

        m.set_fn_hint(1, FN_HINT_INLINE_ALWAYS | FN_HINT_INLINE);
        m.set_fn_hint(1, FN_HINT_SRET);
        m.set_fn_hint(2, FN_HINT_RET_BOOL);
        m.set_fn_hint(3, FN_HINT_INLINE_NEVER | FN_HINT_COLD);
        assert_eq!(m.fn_hint(0), 0);
        assert_eq!(m.fn_hint(1), FN_HINT_INLINE_ALWAYS | FN_HINT_INLINE | FN_HINT_SRET);
        assert_eq!(m.fn_hint(2), FN_HINT_RET_BOOL);
        assert_eq!(m.fn_hint(3), FN_HINT_INLINE_NEVER | FN_HINT_COLD);
        assert_eq!(m.fn_hint(99), 0);
    }

    #[test]
    fn wave98_module_param_attrs_round_trip_and_zero_overhead_when_unset() {
        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 8, funcs: 4, blocks: 4 }).unwrap();
        assert!(m.param_noalias.is_empty());
        assert!(m.param_readonly.is_empty());
        assert!(m.param_word_freeze.is_empty());
        m.set_param_attrs(2, 0, 0);
        m.add_param_word_freeze(2, 0, 0);
        m.add_param_word_freeze(2, 8, 0b1001);
        assert!(m.param_noalias.is_empty(), "setting 0 masks must not allocate");
        assert!(m.param_readonly.is_empty(), "setting 0 masks must not allocate");
        assert!(m.param_word_freeze.is_empty(), "setting 0 or reg>=8 word_freeze must not allocate");
        assert_eq!((m.param_noalias_mask(2), m.param_readonly_mask(2), m.param_word_freeze_mask(2, 0)), (0, 0, 0));

        // `&T` freeze in GPR 0 (`noalias | readonly`) + `&mut U` in GPR 2 (`noalias` only) + `&!Freeze` in GPR 1.
        m.set_param_attrs(1, 1 << 0, 1 << 0);
        m.set_param_attrs(1, 1 << 2, 0);
        m.add_param_word_freeze(1, 1, 0b1001);
        m.add_param_word_freeze(3, 0, 0xFFFF);
        assert_eq!(m.param_noalias_mask(0), 0);
        assert_eq!(m.param_noalias_mask(1), (1 << 0) | (1 << 2));
        assert_eq!(m.param_readonly_mask(1), 1 << 0);
        assert_eq!(m.param_word_freeze_mask(1, 1), 0b1001);
        assert_eq!(m.param_word_freeze_mask(1, 0), 0);
        assert_eq!(m.param_word_freeze_mask(3, 0), 0xFFFF);
        assert_eq!(m.param_noalias_mask(99), 0);
        assert_eq!(m.param_readonly_mask(99), 0);
        assert_eq!(m.param_word_freeze_mask(99, 0), 0);
    }

    #[test]
    fn cold_def_path_classifies_panic_oom_and_backtrace_prefixes_only() {
        assert!(is_cold_def_path("core::panicking::panic_bounds_check"));
        assert!(is_cold_def_path("std::panicking::begin_panic_handler"));
        assert!(is_cold_def_path("alloc::raw_vec::handle_error"));
        assert!(is_cold_def_path("core::slice::index::slice_end_index_len_fail"));
        assert!(is_cold_def_path("core::str::slice_error_fail"));
        assert!(is_cold_def_path("std::backtrace_rs::symbolize::resolve"));
        assert!(is_cold_def_path("std::sys::backtrace::__rust_begin_short_backtrace"));
        assert!(is_cold_def_path("std::thread::local::panic_access_error"));
        assert!(is_cold_def_path("rustc_arena::outline"));
        assert!(is_cold_def_path("rustc_data_structures::outline"));
        assert!(is_cold_def_path("rustc_serialize::opaque::MemDecoder::decoder_exhausted"));
        assert!(is_cold_def_path("core::option::unwrap_failed"));
        assert!(is_cold_def_path("core::result::expect_failed"));
        assert!(is_cold_def_path("alloc::raw_vec::{impl#0}::grow_one"));
        assert!(is_cold_def_path("alloc::raw_vec::{impl#2}::do_reserve_and_handle"));
        assert!(is_cold_def_path("smallvec::{impl#1}::try_grow"));
        assert!(is_cold_def_path("rustc_arena::{impl#0}::grow"));
        assert!(is_cold_def_path("hashbrown::raw::{impl#3}::reserve_rehash"));
        assert!(!is_cold_def_path("alloc::vec::Vec::push"));
        assert!(!is_cold_def_path("core::slice::<impl [T]>::binary_search_by"));
        assert!(!is_cold_def_path("alloc::collections::btree::map::BTreeMap::get"));
        assert!(!is_cold_def_path("hashbrown::raw::RawTable::find"));
    }

    #[test]
    fn bulk_shard_frame_objs_merge_preserves_exact_slices_across_hot_cold_bands() {
        use super::{Appendix, Base, FnRec, Ident, Order, fork, merge};
        use concorde_codegen::builder::FuncBuilder;

        let ctx = MetalContext::host_only();
        let caps = Caps { ops: 64, funcs: 16, blocks: 16 };
        let mut out = ModuleBuf::new(&ctx, caps).unwrap();
        out.record_frame_objs = true;
        let base = Base::of(&out);

        let make_shard = |root_idx: u32, cold: bool, objs: &[(u32, u32)], frame: u32| {
            let mut m = fork(&ctx, &out, caps).unwrap();
            let f = m.declare_func();
            let op0 = m.n_ops as u32;
            let blk0 = m.n_blocks as u32;
            let mut b = FuncBuilder::new(&mut m, f, 192);
            b.ret();
            b.finish();
            m.set_func_frame_objs(f.0, objs, frame);
            let op1 = m.n_ops as u32;
            let blk1 = m.n_blocks as u32;
            let prep = crate::merge_data::prepare(&m, &base, &[]).unwrap();
            Appendix {
                m,
                funcs: vec![FnRec {
                    fid: f.0,
                    ops: (op0, op1),
                    blocks: (blk0, blk1),
                    ident: Ident::Root(root_idx),
                    is_cold: cold,
                }],
                decl: vec![],
                items: vec![],
                prep,
            }
        };

        let objs_cold = [(192u32, 16u32), (208, 32)];
        let objs_hot = [(192u32, 8u32), (200, 24), (224, 64)];
        let shards = vec![
            make_shard(0, true, &objs_cold, 256),
            make_shard(1, false, &objs_hot, 320),
        ];
        let ro = crate::merge_data::rodata(&mut out, &shards).unwrap();
        let order = Order { roots: &[0, 1], n_roots: 2, claims: &[] };
        let (merged, ()) = merge(&mut out, None, base, &shards, &order, ro, None, |_, _| ()).unwrap();

        // Hot root (index 1) packs before cold root (index 0).
        let hot_mf = merged.slot_mf[1] as usize;
        let cold_mf = merged.slot_mf[0] as usize;
        assert!(hot_mf < cold_mf);
        let (hst, hln, hfr) = out.func_frame_objs[hot_mf];
        assert_eq!((hln, hfr), (objs_hot.len() as u32, 320));
        assert_eq!(&out.frame_objs[hst as usize..(hst + hln) as usize], &objs_hot);
        let (cst, cln, cfr) = out.func_frame_objs[cold_mf];
        assert_eq!((cln, cfr), (objs_cold.len() as u32, 256));
        assert_eq!(&out.frame_objs[cst as usize..(cst + cln) as usize], &objs_cold);
    }

    #[test]
    fn bulk_shard_virt_call_sites_merge_remaps_op_indices_across_hot_cold_bands() {
        use super::{Appendix, Base, FnRec, Ident, Order, fork, merge};
        use concorde_codegen::builder::FuncBuilder;
        use concorde_codegen::opcodes::{OP_CALLIND, TY_I64, TY_PTR};

        let ctx = MetalContext::host_only();
        let caps = Caps { ops: 128, funcs: 16, blocks: 16 };
        let mut out = ModuleBuf::new(&ctx, caps).unwrap();
        let base = Base::of(&out);

        let make_shard = |root_idx: u32, cold: bool, meth: u32| {
            let mut m = fork(&ctx, &out, caps).unwrap();
            let f = m.declare_func();
            let op0 = m.n_ops as u32;
            let blk0 = m.n_blocks as u32;
            let mut b = FuncBuilder::new(&mut m, f, 192);
            let ps = b.params(&[TY_PTR, TY_I64]);
            let before = b.m.n_ops;
            let r = b.call_ind(ps[0], &[(TY_PTR, ps[0]), (TY_I64, ps[1])], Some(TY_I64)).unwrap();
            let ci = (before..b.m.n_ops).rev().find(|&i| b.m.ops.as_slice()[i].code == OP_CALLIND).unwrap() as u32;
            b.ret_val(TY_I64, r);
            b.finish();
            m.virt_call_sites.push((ci, meth, 0x1111_0000 + meth as u64));
            let op1 = m.n_ops as u32;
            let blk1 = m.n_blocks as u32;
            let prep = crate::merge_data::prepare(&m, &base, &[]).unwrap();
            Appendix {
                m,
                funcs: vec![FnRec {
                    fid: f.0,
                    ops: (op0, op1),
                    blocks: (blk0, blk1),
                    ident: Ident::Root(root_idx),
                    is_cold: cold,
                }],
                decl: vec![],
                items: vec![],
                prep,
            }
        };

        let shards = vec![make_shard(0, true, 101), make_shard(1, false, 202)];
        let ro = crate::merge_data::rodata(&mut out, &shards).unwrap();
        let order = Order { roots: &[0, 1], n_roots: 2, claims: &[] };
        let (_merged, ()) = merge(&mut out, None, base, &shards, &order, ro, None, |_, _| ()).unwrap();

        assert_eq!(out.virt_call_sites.len(), 2);
        for &(idx, meth, sig) in &out.virt_call_sites {
            assert_eq!(out.ops()[idx as usize].code, OP_CALLIND, "remapped op for meth {meth} must be OP_CALLIND");
            assert_eq!(sig, 0x1111_0000 + meth as u64);
        }
        assert!(out.virt_call_sites.iter().any(|&(_, m, _)| m == 101));
        assert!(out.virt_call_sites.iter().any(|&(_, m, _)| m == 202));
    }
}
