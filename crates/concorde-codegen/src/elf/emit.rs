//! Core ELF64 executable, static-PIE, and shared-library (`.so`) layout, code emission, and relocation writer.

use std::mem::MaybeUninit;
use std::path::Path;
use std::time::Instant;

use concorde_cpu::{FxMap, shared_pool};
use concorde_gpu::MetalContext;

use crate::cpu::{CompileError, CpuBackend, CpuTimes, par_chunks, write_file};
use crate::elf_link::{LinkLayout, LinkedArchives, SharedLib, link_archives, read_shared_lib};
use crate::ir::{FN_HINT_COLD, ModuleBuf, NativeCallSite, NativeFn, NativeReloc, RelocTarget};
use crate::macho::check_ids_opt;
use crate::macho_fixups::par_copy_bytes;
use crate::native::{
    NativeTlsMode, aarch64_cfi_for_native, build_native_lsda_bytes, build_stencil_lsda_bytes,
    emit_native_words_tls, emit_x64_native_bytes, plan_native_layout_impl, plan_x64_native_layout,
    stencil_op_range, x64_eh_tables,
};
use crate::strip::Funcs;
use crate::unwind::{lsda_shape_eq, lsda_shape_hash, push_lsda_bounded};
use crate::x86::gpu::{X86GpuBackend, emit_x86_cpu, plan_x86_cpu};
use crate::x86::macho_x86::x86_cfi_for_prologue;

use super::dwarf::{
    aarch64_cfi_for_prologue, build_dwarf_cies, fde_byte_len, patch_lsda_offsets, write_eh_frame_section,
    write_eh_frame_section_cfi,
};
use super::stubs::{
    DSO_CALL_BYTES, DSO_CALLS, DSO_FINALIZE, DsoCall, RUN_INIT_BYTES, emit_aarch64_musl_unwind_stubs,
    emit_aarch64_start_stub, emit_aarch64_static_pie_stub, emit_dso_call, emit_run_init,
    emit_x86_64_musl_unwind_stubs, emit_x86_64_start_stub, emit_x86_64_static_pie_stub,
    is_musl_unwind_stub, musl_unwind_stub_off,
};
use super::x64_split::{
    build_x64_split_eh_tables, emit_x64_split_bytes, parse_x64_cold_split, plan_x64_elf_split_layout,
};
use super::*;

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum DynExport {
    Func(u32),
    Data(u32),
}

/// Bit 31 marker on `fid` inside `native_eh` identifying an ARM64 basic-block split cold tail
/// placed in `.text.cold` (so `.symtab` emits `<name>.cold` in `.text.cold`).
const COLD_TAIL_FID_BIT: u32 = 0x8000_0000;

/// RAII guard restoring `m.func_order` after temporarily installing a C³-clustered x86_64 hot order.
struct FuncOrderRestoreGuard<'a> {
    m: &'a mut ModuleBuf,
    saved: Option<Vec<u32>>,
}

impl<'a> FuncOrderRestoreGuard<'a> {
    fn install(m: &'a mut ModuleBuf, new_order: Option<Vec<u32>>) -> Self {
        let saved = new_order.map(|ord| std::mem::replace(&mut m.func_order, ord));
        Self { m, saved }
    }
}

impl Drop for FuncOrderRestoreGuard<'_> {
    fn drop(&mut self) {
        if let Some(old) = self.saved.take() {
            self.m.func_order = old;
        }
    }
}

/// Truly-cold panic/abort/OOM/diagnostic/formatting symbol patterns kept at the cold tail of x86_64 ELF `.text`
/// so hot instruction pages stay compact in L1i/L2/iTLB (mirrors `native.rs::COLD_SECTION_NAME_PATTERNS`).
const X64_COLD_NAME_PATTERNS: &[&str] = &[
    "panic_cold_explicit",
    "panic_bounds_check",
    "panic_cannot_unwind",
    "panic_const_",
    "panic_explicit",
    "panic_fmt",
    "panic_in_cleanup",
    "panic_invalid_enum",
    "panic_misaligned",
    "panic_nounwind",
    "panic_null_pointer",
    "panic_str",
    "begin_panic",
    "rust_begin_unwind",
    "rust_panic",
    "rust_eh_personality",
    "handle_alloc_error",
    "capacity_overflow",
    "slice_index_order_fail",
    "slice_start_index_len_fail",
    "slice_end_index_len_fail",
    "slice_index_fail",
    "unwrap_failed",
    "expect_failed",
    "assert_failed",
    "cold_path",
    "10panicking",
    "9panicking",
    "fmt5Debug",
    "fmt7Display",
];

#[inline]
fn is_x64_cold_symbol_name(name: &str) -> bool {
    !name.is_empty()
        && (X64_COLD_NAME_PATTERNS.iter().any(|pat| name.contains(pat)) || name.ends_with("::outline"))
}

#[inline]
fn is_x64_trap_only_native(nf: &NativeFn) -> bool {
    nf.bytes.len() >= 2 && nf.bytes.ends_with(&[0x0F, 0x0B]) && !nf.bytes.contains(&0xC3)
}

#[inline]
fn is_x64_always_hot_allocator(name: &str) -> bool {
    name.contains("__rdl_")
        || name.contains("__rust_alloc")
        || name.contains("__rust_dealloc")
        || name.contains("__rust_realloc")
}

/// Post-ICF C³ call-chain hot function clustering + cold-tail segregation for x86_64 Linux ELF `.text`.
///
/// Mirrors `native.rs::cluster_hot_order_c3` + `partition_hot_cold_order` over `NativeReloc::X64Rel32Func`:
/// 1. Deduplicates identical byte-coded `NativeFn` bodies so post-ICF fan-in aggregates across folded aliases.
/// 2. Segregates `FN_HINT_COLD`, panic/unwind/fmt, and `ud2`-only trap functions (never dragging ICF-folded hot
///    aliases, entrypoints, exports, personality, or allocators cold) so `panic_bounds_check` never pollutes page 0.
/// 3. Computes intrinsic heat (`in_deg`, `in_sites`, hot-only dispatcher credit, and incoming `m.func_order` rank).
/// 4. Greedily merges each callee onto its dominant same-temperature caller in descending heat order subject to a
///    64 KiB cluster cap (16 x86_64 4 KiB iTLB pages), universal-kernel fan-in guard (`in_deg >= 16`), and 8×
///    density-dilution guard.
/// 5. Emits `[entry_cluster, hot_clusters..., cold_clusters..., folded_aliases...]` sorted by descending density.
pub(super) fn cluster_x64_hot_order_c3(m: &ModuleBuf, fr: Option<&Funcs>, strip: bool) -> Vec<u32> {
    const MAX_CLUSTER_BYTES: u64 = 65_536; // 64 KiB = 16 x86_64 4 KiB iTLB pages
    let n_funcs = m.n_funcs;
    if n_funcs < 3 || !m.has_native_fns() {
        return Vec::new();
    }

    // 1. Determine live canonical candidate list preserving any incoming `m.func_order` rank.
    let mut live_ids = vec![false; n_funcs];
    if m.n_ops == 0 {
        for (fid, slot) in live_ids.iter_mut().enumerate() {
            *slot = m.native_fns.get(fid).is_some_and(Option::is_some);
        }
    } else if strip && let Some(f) = fr {
        for (fid, slot) in live_ids.iter_mut().enumerate() {
            let nl = f.native_live.get(fid).copied().unwrap_or(false);
            let r = f.of_id.get(fid).copied().unwrap_or(u32::MAX);
            *slot = nl || (r != u32::MAX && f.live[r as usize]);
        }
    } else {
        let ffo = &m.func_first_op.as_slice()[..n_funcs];
        for (fid, slot) in live_ids.iter_mut().enumerate() {
            *slot = m.native_fns.get(fid).is_some_and(Option::is_some) || (ffo[fid] as usize) < m.n_ops;
        }
    }

    let mut base_order: Vec<u32> = Vec::with_capacity(n_funcs);
    let mut seen = vec![false; n_funcs];
    for &fid in &m.func_order {
        let i = fid as usize;
        if i < n_funcs && live_ids[i] && !seen[i] {
            seen[i] = true;
            base_order.push(fid);
        }
    }
    for fid in 0..n_funcs as u32 {
        let i = fid as usize;
        if live_ids[i] && !seen[i] {
            seen[i] = true;
            base_order.push(fid);
        }
    }
    if base_order.len() < 3 {
        return Vec::new();
    }

    // 2. Fast post-ICF body dedup across byte-coded `NativeFn`s so fan-in aggregates onto canonical bodies.
    let mut alias_of = vec![u32::MAX; n_funcs];
    let mut canon_order: Vec<u32> = Vec::with_capacity(base_order.len());
    let mut folded_aliases: Vec<u32> = Vec::new();
    let mut by_body: FxMap<(&[u8], usize), Vec<u32>> = FxMap::default();
    for &fid in &base_order {
        let i = fid as usize;
        if let Some(Some(nf)) = m.native_fns.get(i)
            && nf.is_byte_code()
            && fid != m.entry_func
        {
            let key = (nf.bytes.as_slice(), nf.relocs.len());
            if let Some(bucket) = by_body.get(&key)
                && let Some(&canon) = bucket.iter().find(|&&c| {
                    m.native_fns.get(c as usize).and_then(Option::as_ref).is_some_and(|cn| {
                        cn.relocs == nf.relocs && cn.call_sites == nf.call_sites && cn.unwind == nf.unwind
                    })
                })
            {
                alias_of[i] = canon;
                folded_aliases.push(fid);
                continue;
            }
            by_body.entry(key).or_default().push(fid);
        }
        canon_order.push(fid);
    }

    let n = canon_order.len();
    if n < 3 {
        return Vec::new();
    }

    let resolve = |fid: u32| -> u32 {
        let i = fid as usize;
        if i < n_funcs && alias_of[i] != u32::MAX {
            alias_of[i]
        } else {
            fid
        }
    };

    let mut local_of = vec![u32::MAX; n_funcs];
    for (idx, &fid) in canon_order.iter().enumerate() {
        local_of[fid as usize] = idx as u32;
    }

    let entry_canon = resolve(m.entry_func) as usize;
    let entry_idx = if entry_canon < n_funcs { local_of[entry_canon] } else { u32::MAX };

    // 2b. Classify cold canonical functions (`FN_HINT_COLD`, panic/fmt/unwind names, `ud2`-only traps) while
    //     pinning entrypoints, exports, personality, allocator entrypoints, and hot ICF aliases as strictly hot!
    let mut is_pinned_hot = vec![false; n_funcs];
    if entry_canon < n_funcs {
        is_pinned_hot[entry_canon] = true;
    }
    for &(_, ef) in &m.exports {
        let c = resolve(ef) as usize;
        if c < n_funcs {
            is_pinned_hot[c] = true;
        }
    }
    if let Some((pf, _)) = m.personality {
        let c = resolve(pf.0) as usize;
        if c < n_funcs {
            is_pinned_hot[c] = true;
        }
    }
    let fn_is_cold_raw = |fid: usize| -> bool {
        let name = m.names.get(fid).map(AsRef::as_ref).unwrap_or("");
        if is_x64_always_hot_allocator(name) {
            return false;
        }
        let hint_cold = (m.fn_hint(fid as u32) & FN_HINT_COLD) != 0;
        let name_cold = is_x64_cold_symbol_name(name);
        let trap_cold = m.native_fns.get(fid).and_then(Option::as_ref).is_some_and(is_x64_trap_only_native);
        hint_cold || name_cold || trap_cold
    };
    for &fid in &base_order {
        let i = fid as usize;
        if !fn_is_cold_raw(i) {
            let c = resolve(fid) as usize;
            if c < n_funcs {
                is_pinned_hot[c] = true;
            }
        }
    }
    let mut is_cold_local = vec![false; n];
    let mut any_cold = false;
    let mut any_hot = false;
    for (u_idx, &fid) in canon_order.iter().enumerate() {
        let c = fid as usize;
        let cold = !is_pinned_hot[c] && fn_is_cold_raw(c);
        is_cold_local[u_idx] = cold;
        any_cold |= cold;
        any_hot |= !cold;
    }

    // 3. Measure exact x86_64 code bytes and extract unique `(callee_idx, sites)` per caller.
    let mut fn_bytes = vec![128u64; n];
    let mut out_edges: Vec<Vec<(u32, u16)>> = vec![Vec::new(); n];
    let mut in_deg = vec![0u32; n];
    let mut in_sites = vec![0u32; n];
    let mut best_caller = vec![u32::MAX; n];
    let mut best_caller_sites = vec![0u16; n];
    let mut scratch_callees: Vec<u32> = Vec::new();
    let mut any_edge = false;

    for (u_idx, &fid) in canon_order.iter().enumerate() {
        let Some(Some(nf)) = m.native_fns.get(fid as usize) else { continue };
        if !nf.is_byte_code() {
            continue;
        }
        let split_hot_end = parse_x64_cold_split(&nf.bytes).map_or(nf.bytes.len(), |sp| sp.hot_end);
        fn_bytes[u_idx] = (split_hot_end as u64).max(1);
        scratch_callees.clear();
        for &r in &nf.relocs {
            if let NativeReloc::X64Rel32Func { off, func, .. } = r {
                // Ignore calls inside a split cold/panic tail so cold callees never pollute hot C³ clusters!
                if (off as usize) >= split_hot_end {
                    continue;
                }
                let c = resolve(func) as usize;
                if c < n_funcs {
                    let v = local_of[c];
                    if v != u32::MAX && v as usize != u_idx {
                        scratch_callees.push(v);
                    }
                }
            }
        }
        if scratch_callees.is_empty() {
            continue;
        }
        scratch_callees.sort_unstable();
        let mut edges = Vec::new();
        let mut p = 0usize;
        while p < scratch_callees.len() {
            let v = scratch_callees[p];
            let start = p;
            while p < scratch_callees.len() && scratch_callees[p] == v {
                p += 1;
            }
            let sites = ((p - start) as u32).min(4) as u16;
            let vi = v as usize;
            in_deg[vi] = in_deg[vi].saturating_add(1);
            in_sites[vi] = in_sites[vi].saturating_add(sites as u32);
            edges.push((v, sites));
            any_edge = true;
        }
        out_edges[u_idx] = edges;
    }

    if !any_edge {
        if any_cold && any_hot {
            let mut out: Vec<u32> = Vec::with_capacity(base_order.len());
            for (u_idx, &fid) in canon_order.iter().enumerate() {
                if !is_cold_local[u_idx] {
                    out.push(fid);
                }
            }
            for (u_idx, &fid) in canon_order.iter().enumerate() {
                if is_cold_local[u_idx] {
                    out.push(fid);
                }
            }
            out.extend_from_slice(&folded_aliases);
            return out;
        }
        return Vec::new();
    }

    // 4. Intrinsic post-ICF heat per function (fan-in + hot-only dispatcher credit + bounded layout rank).
    let mut heat = vec![1u64; n];
    for u in 0..n {
        let layout_bonus = (((n - u) as u64) * 8) / (n as u64);
        let mut out_hot: u64 = 0;
        for &(v, _) in &out_edges[u] {
            if is_cold_local[v as usize] {
                continue;
            }
            let d = in_deg[v as usize];
            if d >= 4 {
                out_hot += (d.min(32)) as u64;
            }
        }
        let dispatcher_credit = (out_hot / 2).min(512);
        let base = (in_deg[u] as u64) * 24 + (in_sites[u] as u64) * 8 + layout_bonus;
        heat[u] = (base + dispatcher_credit).max(1);
    }

    // 5. Dominant same-temperature caller per callee (never merge hot callers with cold callees!).
    for u in 0..n {
        if u as u32 == entry_idx {
            continue;
        }
        let hu = heat[u];
        let u_cold = is_cold_local[u];
        for &(v, sites) in &out_edges[u] {
            let vi = v as usize;
            if is_cold_local[vi] != u_cold {
                continue;
            }
            let prev = best_caller[vi];
            let prev_sites = best_caller_sites[vi];
            let better = prev == u32::MAX
                || sites > prev_sites
                || (sites == prev_sites && hu > heat[prev as usize]);
            if better {
                best_caller[vi] = u as u32;
                best_caller_sites[vi] = sites;
            }
        }
    }

    // 6. C³ Union-Find chain clustering in descending `heat[v]` order.
    let mut uf_parent: Vec<u32> = (0..n as u32).collect();
    let c_head: Vec<u32> = (0..n as u32).collect();
    let mut c_tail: Vec<u32> = (0..n as u32).collect();
    let mut next_in_c: Vec<u32> = vec![u32::MAX; n];
    let mut c_bytes: Vec<u64> = fn_bytes;
    let mut c_heat: Vec<u64> = heat.clone();
    let mut c_first_pos: Vec<u32> = (0..n as u32).collect();
    let mut c_alive: Vec<bool> = vec![true; n];

    let find_root = |parent: &mut [u32], mut x: u32| -> u32 {
        while parent[x as usize] != x {
            let gp = parent[parent[x as usize] as usize];
            parent[x as usize] = gp;
            x = gp;
        }
        x
    };

    let mut visit_order: Vec<u32> = (0..n as u32).collect();
    visit_order.sort_unstable_by(|&a, &b| heat[b as usize].cmp(&heat[a as usize]).then_with(|| a.cmp(&b)));

    for v in visit_order {
        if v == entry_idx {
            continue;
        }
        let vi = v as usize;
        let u = best_caller[vi];
        if u == u32::MAX || u == entry_idx {
            continue;
        }
        // Keep universal kernels (called from >= 16 distinct callers with no single dominant caller)
        // free to float to peak density in the front L1i/iTLB pages.
        if in_deg[vi] >= 16 && (best_caller_sites[vi] as u32) * 2 < in_sites[vi] {
            continue;
        }
        let ru = find_root(&mut uf_parent, u) as usize;
        let rv = find_root(&mut uf_parent, v) as usize;
        if ru == rv {
            continue;
        }
        let merged_bytes = c_bytes[ru] + c_bytes[rv];
        if merged_bytes > MAX_CLUSTER_BYTES {
            continue;
        }
        // C³ density-dilution guard: refuse merge if merged density drops > 8x below the hotter cluster.
        let bu = c_bytes[ru].max(64) as u128;
        let bv = c_bytes[rv].max(64) as u128;
        let bm = merged_bytes.max(64) as u128;
        let hm = (c_heat[ru] + c_heat[rv]) as u128;
        let hu = c_heat[ru] as u128;
        let hv = c_heat[rv] as u128;
        if hm * bu * 8 < hu * bm || hm * bv * 8 < hv * bm {
            continue;
        }

        let tail_u = c_tail[ru] as usize;
        next_in_c[tail_u] = c_head[rv];
        c_tail[ru] = c_tail[rv];
        c_bytes[ru] = merged_bytes;
        c_heat[ru] += c_heat[rv];
        if c_first_pos[rv] < c_first_pos[ru] {
            c_first_pos[ru] = c_first_pos[rv];
        }
        uf_parent[rv] = ru as u32;
        c_alive[rv] = false;
    }

    // 7. Sort surviving clusters by descending density `c_heat / (c_bytes + 256)`, emitting hot clusters first and
    //    segregating cold clusters strictly at the tail so panic/fmt/unwind code never pollutes hot L1i/iTLB pages!
    let mut hot_clusters: Vec<u32> = Vec::new();
    let mut cold_clusters: Vec<u32> = Vec::new();
    for (r, &alive) in c_alive.iter().enumerate() {
        if alive && r as u32 != entry_idx {
            if is_cold_local[r] {
                cold_clusters.push(r as u32);
            } else {
                hot_clusters.push(r as u32);
            }
        }
    }
    let sort_by_density = |list: &mut Vec<u32>| {
        list.sort_unstable_by(|&a, &b| {
            let ai = a as usize;
            let bi = b as usize;
            let lhs = (c_heat[bi] as u128) * ((c_bytes[ai] + 256) as u128);
            let rhs = (c_heat[ai] as u128) * ((c_bytes[bi] + 256) as u128);
            lhs.cmp(&rhs).then_with(|| c_first_pos[ai].cmp(&c_first_pos[bi]))
        });
    };
    sort_by_density(&mut hot_clusters);
    sort_by_density(&mut cold_clusters);

    let mut out: Vec<u32> = Vec::with_capacity(base_order.len());
    if entry_idx != u32::MAX && c_alive[entry_idx as usize] {
        let mut cur = c_head[entry_idx as usize];
        while cur != u32::MAX {
            out.push(canon_order[cur as usize]);
            cur = next_in_c[cur as usize];
        }
    }
    for r in hot_clusters.into_iter().chain(cold_clusters) {
        let mut cur = c_head[r as usize];
        while cur != u32::MAX {
            out.push(canon_order[cur as usize]);
            cur = next_in_c[cur as usize];
        }
    }
    out.extend_from_slice(&folded_aliases);
    out
}

pub(super) fn compile_inner(
    m: &mut ModuleBuf,
    cfg: ElfConfig,
    out_path: Option<&Path>,
    mut gpu: Option<&mut MetalContext>,
) -> Result<(Option<Vec<u8>>, CpuTimes), CompileError> {
    let is_shared = cfg.kind.is_shared();
    check_ids_opt(m, !is_shared).map_err(CompileError::Other)?;

    let t_all = Instant::now();
    let mut tm = CpuTimes::default();
    let pool = shared_pool();
    let is_dyn = cfg.kind.is_dynamic();
    let is_x86 = cfg.arch == ElfArch::X86_64;
    // 64 KiB segment alignment for ARM64 Linux PIE/SO (4K/16K/64K kernels); 4 KiB for x86_64 Linux & bare-metal.
    let seg_align: u64 = if is_dyn && !is_x86 { 0x1_0000 } else { 0x1000 };
    let base_vaddr: u64 = if is_dyn { 0 } else { cfg.base_vaddr };

    // 1. Dead-stripping (runs BEFORE OP_TLSADDR lowering so REF_TLV indices are intact).
    let t = Instant::now();
    let owned_funcs = (cfg.dead_strip && m.n_ops > 0 && m.strip_plan.is_none()).then(|| Funcs::reachable(m));
    tm.strip_ms = t.elapsed().as_secs_f64() * 1e3;

    let tdata_size = align16(m.tdata.len() as u32);
    let tbss_size = align16(m.tbss_len);
    let has_tls = !m.tlvs.is_empty() || tdata_size > 0 || tbss_size > 0;

    // 1b. Post-ICF C³ call-chain clustering for x86_64 native Linux ELF `.text` (runs when no small explicit
    //     test `func_order` is provided, or on real-sized modules >= 64 funcs). Restored on drop.
    let clustered_x64 = if is_x86 && m.has_native_fns() && (m.func_order.is_empty() || m.n_funcs >= 64) {
        let fr_pre = if cfg.dead_strip && m.n_ops > 0 {
            owned_funcs.as_ref().or(m.strip_plan.as_deref())
        } else {
            None
        };
        let ord = cluster_x64_hot_order_c3(m, fr_pre, cfg.dead_strip);
        (!ord.is_empty()).then_some(ord)
    } else {
        None
    };
    let func_order_guard = FuncOrderRestoreGuard::install(m, clustered_x64);

    // 2. Lower Darwin OP_TLSADDR (flags=0, a=tlv_idx) -> Linux Local-Exec (executables, flags=1/2, a=tpoff)
    //    or ELF TLSDESC (SharedLib `.so`, flags=3, a=got_slot of 16-byte descriptor).
    let (tls_guard, tlsdesc_entries) = if is_shared {
        let first_got_slot = func_order_guard.m.imports.len();
        TlsRestoreGuard::lower_tlsdesc(
            func_order_guard.m,
            owned_funcs.as_ref(),
            cfg.dead_strip,
            tdata_size,
            first_got_slot,
        )
    } else {
        (TlsRestoreGuard::lower_local_exec(func_order_guard.m, cfg.arch, tdata_size, tbss_size), Vec::new())
    };
    let tls_tpoffs = &tls_guard.tpoffs;
    let tlsdesc_slot_of = &tls_guard.tlsdesc_slot_of;
    let m: &ModuleBuf = tls_guard.m;
    let fr: Option<&Funcs> = if cfg.dead_strip && m.n_ops > 0 {
        owned_funcs.as_ref().or(m.strip_plan.as_deref())
    } else {
        None
    };
    if let Some(f) = fr {
        tm.funcs = f.starts.len();
        tm.kept_funcs = f.live.iter().filter(|&&l| l).count();
    }

    // 3. Measure & place code: unified NativeFn + stencil linker when `m.has_native_fns() || !m.func_order.is_empty()`,
    //    otherwise fast AArch64 `CpuBackend` or x86_64 Metal GPU / CPU twin.
    let use_native = m.has_native_fns() || !m.func_order.is_empty();
    let t = Instant::now();
    let be = CpuBackend::new().dead_strip(cfg.dead_strip);
    let arm_native = if use_native && !is_x86 {
        // Enable ARM64 basic-block `.text.cold` tail splitting (`COLD_SPLIT_MARKER`) on Linux ELF!
        let nl = plan_native_layout_impl(&be, m, cfg.dead_strip, fr, true).map_err(CompileError::Other)?;
        tm.funcs = m.n_funcs;
        tm.kept_funcs = nl.order.len();
        Some(nl)
    } else {
        None
    };
    let (x64_native, x64_split) = if use_native && is_x86 {
        let nl = plan_x64_native_layout(pool, m, cfg.dead_strip, fr).map_err(CompileError::Other)?;
        tm.funcs = m.n_funcs;
        tm.kept_funcs = nl.order.len();
        if let Some(sp) = plan_x64_elf_split_layout(m, fr, &nl).map_err(CompileError::Other)? {
            (None, Some(sp))
        } else {
            (Some(nl), None)
        }
    } else {
        (None, None)
    };
    let arm_plan = (!use_native && !is_x86).then(|| be.plan_code(m, fr));
    let x86_gpu = if !use_native && is_x86 {
        match gpu.as_deref_mut() {
            Some(ctx) => Some(X86GpuBackend::new(ctx).map_err(CompileError::Other)?),
            None => None,
        }
    } else {
        None
    };
    let x86_plan = if !use_native && is_x86 {
        Some(match (&x86_gpu, gpu.as_deref()) {
            (Some(g), Some(ctx)) => g.plan_x86_gpu(ctx, m, fr).map_err(CompileError::Other)?,
            _ => plan_x86_cpu(m, fr),
        })
    } else {
        None
    };
    let far_calls = arm_plan.as_ref().is_some_and(|p| p.any_far_calls());
    tm.measure_scan_ms = t.elapsed().as_secs_f64() * 1e3;

    let ops = m.ops();
    let n_ops = ops.len();
    let ffo = &m.func_first_op.as_slice()[..m.n_funcs];
    let blocks = &m.block_first_op.as_slice()[..m.n_blocks];

    // 4. Enumerate live functions in ascending code order + collect live imports & live exports.
    let mut live_fns: Vec<LiveFn> = Vec::new();
    // Native path per-function EH/sym metadata: `(byte_off, byte_len, cfi_bytes, lsda_off, fid)`.
    let mut native_eh: Vec<(u64, u64, Vec<u8>, u32, u32)> = Vec::new();
    let mut live_imp = vec![false; m.imports.len()];
    let mark_imports = |slice: &[Op], live_imp: &mut [bool]| {
        for op in slice {
            let is_imp = op.code == OP_CALLEXT || (op.code == OP_GLOBALADDR && (op.flags & 7) == 2);
            if is_imp && (op.a as usize) < live_imp.len() {
                live_imp[op.a as usize] = true;
            }
        }
    };
    let mark_native_imports = |relocs: &[NativeReloc], live_imp: &mut [bool]| {
        for &r in relocs {
            let imp = match r {
                NativeReloc::CallExt { import, .. }
                | NativeReloc::ExtDataGot { import, .. }
                | NativeReloc::X64GotRel32Ext { import, .. } => Some(import as usize),
                _ => None,
            };
            if let Some(ii) = imp
                && ii < live_imp.len()
            {
                live_imp[ii] = true;
            }
        }
    };

    // 5. Build GCC LSDAs (`.gcc_except_table`) + DWARF CIEs & FDE sizing (`.eh_frame` + `.eh_frame_hdr`).
    let t_img = Instant::now();
    let has_pers = m.personality.is_some();
    let mut gcc_except_tab: Vec<u8> = Vec::new();
    let mut lsda_recs: Vec<[u32; 4]> = Vec::new();

    if let Some(nl) = &arm_native {
        if let Some(fs) = fr {
            let pre = fs.starts.first().map_or(n_ops, |&s| (s as usize).min(n_ops));
            mark_imports(&ops[..pre], &mut live_imp);
        }
        let mut lsda_dedup: FxMap<Vec<u8>, u32> = FxMap::default();
        let mut push_lsda = |lsda_opt: Option<Vec<u8>>| -> u32 {
            let Some(bytes) = lsda_opt else { return u32::MAX };
            if m.compact_eh {
                if let Some(&existing) = lsda_dedup.get(&bytes) {
                    existing
                } else {
                    let pos = gcc_except_tab.len() as u32;
                    gcc_except_tab.extend_from_slice(&bytes);
                    lsda_dedup.insert(bytes, pos);
                    pos
                }
            } else {
                let pos = gcc_except_tab.len() as u32;
                gcc_except_tab.extend_from_slice(&bytes);
                pos
            }
        };
        native_eh.reserve(nl.order.len() + nl.split_tails.len());
        let mut hot_cs: Vec<NativeCallSite> = Vec::new();
        for &fid in &nl.order {
            let i = fid as usize;
            let w_off = nl.fn_word_off[i];
            let w_len = nl.fn_word_len[i];
            if w_len == 0 {
                continue;
            }
            let (cfi, lsda_opt) = if let Some(Some(nf)) = m.native_fns.get(i) {
                mark_native_imports(&nf.relocs, &mut live_imp);
                let st_idx = nl.fn_split_tail.get(i).copied().unwrap_or(u32::MAX);
                let lsda = if has_pers && !nf.call_sites.is_empty() {
                    if st_idx != u32::MAX {
                        let st = nl.split_tails[st_idx as usize];
                        let marker = st.marker;
                        let cold_start = marker + 1;
                        hot_cs.clear();
                        for &cs in &nf.call_sites {
                            if cs.call_word < marker {
                                let mapped_lpad = if cs.lpad_word >= cold_start {
                                    st.cold_word_off - w_off + (cs.lpad_word - cold_start)
                                } else {
                                    cs.lpad_word
                                };
                                hot_cs.push(NativeCallSite {
                                    call_word: cs.call_word,
                                    lpad_word: mapped_lpad,
                                    is_catch: cs.is_catch,
                                });
                            }
                        }
                        (!hot_cs.is_empty()).then(|| build_native_lsda_bytes(w_len, &hot_cs))
                    } else {
                        Some(build_native_lsda_bytes(w_len, &nf.call_sites))
                    }
                } else {
                    None
                };
                (aarch64_cfi_for_native(nf.unwind), lsda)
            } else if n_ops > 0
                && let Some((s, e)) = stencil_op_range(ffo, ops, n_ops, fr, i)
            {
                mark_imports(&ops[s..e], &mut live_imp);
                let lsda = if has_pers {
                    build_stencil_lsda_bytes(&be, m, nl, s, e, w_len).map_err(CompileError::Other)?
                } else {
                    None
                };
                (aarch64_cfi_for_prologue(ops[s]).to_vec(), lsda)
            } else {
                continue;
            };
            let lsda_off = push_lsda(lsda_opt);
            native_eh.push((4 * w_off as u64, 4 * w_len as u64, cfi, lsda_off, fid));
        }
        // Append DWARF FDE + LSDA entries for split ARM64 cold basic-block tails (strictly sorted after `nl.order`!).
        if !nl.split_tails.is_empty() {
            let mut cold_cs: Vec<NativeCallSite> = Vec::new();
            for st in &nl.split_tails {
                let Some(Some(nf)) = m.native_fns.get(st.fid as usize) else {
                    continue;
                };
                let cold_start = st.marker + 1;
                cold_cs.clear();
                if has_pers {
                    for &cs in &nf.call_sites {
                        if cs.call_word >= cold_start && cs.lpad_word >= cold_start {
                            cold_cs.push(NativeCallSite {
                                call_word: cs.call_word - cold_start,
                                lpad_word: cs.lpad_word - cold_start,
                                is_catch: cs.is_catch,
                            });
                        }
                    }
                }
                let lsda_opt = (!cold_cs.is_empty()).then(|| build_native_lsda_bytes(st.cold_word_len, &cold_cs));
                let lsda_off = push_lsda(lsda_opt);
                native_eh.push((
                    4 * st.cold_word_off as u64,
                    4 * st.cold_word_len as u64,
                    aarch64_cfi_for_native(nf.unwind),
                    lsda_off,
                    st.fid | COLD_TAIL_FID_BIT,
                ));
            }
        }
    } else if let Some(sp) = &x64_split {
        if let Some(fs) = fr {
            let pre = fs.starts.first().map_or(n_ops, |&s| (s as usize).min(n_ops));
            mark_imports(&ops[..pre], &mut live_imp);
        }
        let (fns, table) = build_x64_split_eh_tables(m, fr, sp, COLD_TAIL_FID_BIT, |f| match f {
            Ok(nf) => mark_native_imports(&nf.relocs, &mut live_imp),
            Err(ops) => mark_imports(ops, &mut live_imp),
        })
        .map_err(CompileError::Other)?;
        gcc_except_tab = table;
        native_eh = fns;
    } else if let Some(nl) = &x64_native {
        if let Some(fs) = fr {
            let pre = fs.starts.first().map_or(n_ops, |&s| (s as usize).min(n_ops));
            mark_imports(&ops[..pre], &mut live_imp);
        }
        let (fns, table) = x64_eh_tables(m, nl, fr, |f| match f {
            Ok(nf) => mark_native_imports(&nf.relocs, &mut live_imp),
            Err(ops) => mark_imports(ops, &mut live_imp),
        })
        .map_err(CompileError::Other)?;
        gcc_except_tab = table;
        native_eh.extend(fns.into_iter().map(|f| (f.off, f.len, f.cfi, f.lsda_off, f.fid)));
    } else if let Some(fs) = fr {
        let pre = fs.starts.first().map_or(n_ops, |&s| (s as usize).min(n_ops));
        mark_imports(&ops[..pre], &mut live_imp);
        for r in 0..fs.starts.len() {
            if !fs.live[r] {
                continue;
            }
            let s = fs.starts[r];
            let e = fs.end(r, n_ops);
            mark_imports(&ops[s as usize..e as usize], &mut live_imp);
            live_fns.push(LiveFn {
                start_op: s,
                end_op: e,
                has_pads: fs.pads[r],
                prologue: ops[s as usize],
                lsda_off: u32::MAX,
            });
        }
    } else {
        let (starts, pads) = crate::unwind::functions(ops);
        mark_imports(ops, &mut live_imp);
        for (r, &s) in starts.iter().enumerate() {
            let e = starts.get(r + 1).copied().unwrap_or(n_ops as u32);
            live_fns.push(LiveFn {
                start_op: s,
                end_op: e,
                has_pads: pads[r],
                prologue: ops[s as usize],
                lsda_off: u32::MAX,
            });
        }
    }

    if !use_native && has_pers {
        let mut sites = Vec::new();
        let dedup = m.compact_eh && !far_calls;
        let mut lsda_dedup: FxMap<(u64, u32), Vec<(u32, u32, u32)>> = FxMap::default();
        let n_live = live_fns.len();
        for idx in 0..n_live {
            if !live_fns[idx].has_pads {
                continue;
            }
            let start_op = live_fns[idx].start_op;
            let end_op = live_fns[idx].end_op;
            if dedup {
                let key = (lsda_shape_hash(ops, blocks, start_op, end_op), end_op - start_op);
                if let Some(cands) = lsda_dedup.get(&key)
                    && let Some(&(_, _, off)) =
                        cands.iter().find(|&&(s1, e1, _)| lsda_shape_eq(ops, blocks, s1, e1, start_op, end_op))
                {
                    live_fns[idx].lsda_off = off;
                    continue;
                }
            }
            let end_ref = live_fns.get(idx + 1).map_or(n_ops as u32, |next| next.start_op);
            let min_byte_bound = if let Some(p) = &x86_plan {
                let s_b = p.op_byte_off.get(start_op as usize).copied().unwrap_or(p.total_bytes);
                let e_b = p.op_byte_off.get(end_ref as usize).copied().unwrap_or(p.total_bytes);
                e_b.saturating_sub(s_b) as u64
            } else {
                0
            };
            let off = gcc_except_tab.len() as u32;
            live_fns[idx].lsda_off = off;
            if let Some(bad) = push_lsda_bounded(
                ops,
                blocks,
                start_op,
                end_op,
                end_ref,
                far_calls,
                min_byte_bound,
                &mut sites,
                &mut gcc_except_tab,
                &mut lsda_recs,
            ) {
                return Err(CompileError::Other(format!(
                    "codegen error at op {bad}: landing pad names a block that does not exist"
                )));
            }
            if dedup {
                let key = (lsda_shape_hash(ops, blocks, start_op, end_op), end_op - start_op);
                lsda_dedup.entry(key).or_default().push((start_op, end_op, off));
            }
        }
    }

    let omit_eh = !has_pers && (cfg.strip_unwind || cfg.strip_syms);
    let eh_count = if use_native { native_eh.len() } else { live_fns.len() };
    let (cie_bytes, cie1_off, pers_field_off, eh_frame_size, eh_frame_hdr_size, fde_offs) = if omit_eh {
        (Vec::new(), 0u32, 0u32, 0usize, 0usize, Vec::new())
    } else {
        let (cie_bytes, cie1_off, pers_field_off) = build_dwarf_cies(is_x86, has_pers);
        let mut eh_frame_size = cie_bytes.len();
        let mut fde_offs: Vec<u32> = Vec::with_capacity(eh_count);
        if use_native {
            for (_, _, cfi, lsda_off, _) in &native_eh {
                fde_offs.push(eh_frame_size as u32);
                eh_frame_size += fde_byte_len(cfi, has_pers && *lsda_off != u32::MAX);
            }
        } else {
            for lf in &live_fns {
                fde_offs.push(eh_frame_size as u32);
                let cfi = if is_x86 { x86_cfi_for_prologue(lf.prologue) } else { aarch64_cfi_for_prologue(lf.prologue) };
                eh_frame_size += fde_byte_len(cfi, has_pers && lf.lsda_off != u32::MAX);
            }
        }
        eh_frame_size += 4; // 0-length terminator
        let eh_frame_hdr_size = if eh_count == 0 { 0usize } else { 12 + 8 * eh_count };
        (cie_bytes, cie1_off, pers_field_off, eh_frame_size, eh_frame_hdr_size, fde_offs)
    };

    // 6. Optional in-memory `.a`/`.o` static archive linking (`0.00 ms` when `m.link_files` is empty)
    //    + dynamic tables (`.interp`, `.dynstr`, `.dynsym`, `.gnu.hash`, `.rela.dyn`, `.dynamic`, `.got`).
    let (data_relocs, tdata_relocs) = collect_live_relocs(m, fr);

    // Collect live exported functions & statics (used by `.dynsym`, `.gnu.hash`, `.symtab`, and `elf_link`).
    let (mut shared_libs, mut archives) = (Vec::new(), Vec::new());
    for p in &m.link_files {
        match read_shared_lib(p, cfg.arch).map_err(CompileError::Other)? {
            Some(_) if !is_dyn => {
                return Err(CompileError::Other(format!("`{}`: this target has no shared libraries", p.display())));
            }
            Some(lib) => shared_libs.push(lib),
            None => archives.push(p.clone()),
        }
    }
    let mut live_exports: Vec<(&str, DynExport)> = Vec::new();
    if is_dyn || !archives.is_empty() {
        for (name, f) in &m.exports {
            if name.is_empty() || name.contains('\0') {
                continue;
            }
            let live = if let Some(nl) = &arm_native {
                nl.live_ids.get(*f as usize).copied().unwrap_or(false)
            } else if let Some(sp) = &x64_split {
                sp.live_ids.get(*f as usize).copied().unwrap_or(false)
            } else if let Some(nl) = &x64_native {
                nl.live_ids.get(*f as usize).copied().unwrap_or(false)
            } else {
                ffo.get(*f as usize).is_some_and(|&first| is_func_live(fr, *f, first))
            };
            if live {
                live_exports.push((name.as_str(), DynExport::Func(*f)));
            }
        }
        for &(ref name, off) in &m.data_exports {
            if !name.is_empty() && !name.contains('\0') && (off as usize) <= m.data.len() {
                live_exports.push((name.as_str(), DynExport::Data(off)));
            }
        }
        live_exports.sort_unstable_by_key(|x| x.0);
        live_exports.dedup_by_key(|x| x.0);
    }

    let linked: LinkedArchives = if !archives.is_empty() {
        let mut init_needs: Vec<String> = Vec::new();
        for (i, name) in m.imports.iter().enumerate() {
            if live_imp[i]
                && !name.is_empty()
                && name != "__tlv_bootstrap"
                && m.weak_imports.binary_search(name).is_err()
            {
                init_needs.push(name.clone());
            }
        }
        if cfg.static_pie && !is_shared && is_dyn {
            init_needs.push("_start".to_string());
        }
        let mut concorde_def: FxSet<String> = live_exports.iter().map(|&(n, _)| n.to_string()).collect();
        if !is_shared && (m.entry_func as usize) < m.n_funcs {
            concorde_def.insert("main".to_string());
        }
        link_archives(&archives, cfg.arch, &init_needs, &concorde_def).map_err(CompileError::Other)?
    } else {
        LinkedArchives::default()
    };
    let has_linked = !linked.is_empty();

    let mut dynstr = StrTab::new();
    let mut got_slots: usize = m.imports.len() + 2 * tlsdesc_entries.len();
    // Map GOT slot index `i` -> dynsym index (`0` if unused/dead, TLSDESC descriptor, or statically resolved by `elf_link`).
    let mut got_dynsym: Vec<u32> = vec![0; got_slots];
    // GOT slots resolved statically to a linked `.a`, Concorde export, `__dso_handle`, or musl `_Unwind_*` stub.
    let mut got_static: Vec<(usize, String)> = Vec::new();
    let mut got_slot_of: FxMap<String, usize> = FxMap::default();
    let mut imp_sym_names: Vec<u32> = Vec::new(); // dynstr offsets for undefined dynsym entries `1..`
    let mut lsm_got_slot: usize = 0;
    let mut needed_offs: Vec<u32> = Vec::new();
    let mut soname_off: u32 = 0;
    let mut need_dso_handle = false;
    // Which of `DSO_CALLS` the program uses, and the slot with the address of the function each calls.
    let dso_call = |name: &str| DSO_CALLS.iter().position(|c| cfg.glibc && !name.is_empty() && c.name == name);
    let mut dso_calls = [false; DSO_CALLS.len()];
    let mut dso_call_slots = [0usize; DSO_CALLS.len()];
    let mut need_musl_unwind_stubs = false;
    let mut musl_unwind_linked_syms: Vec<String> = Vec::new();

    // Resolve `m.imports` against `linked`, local `__dso_handle`, and musl `_Unwind_*` stubs first
    // so locally-satisfied imports never enter `.dynsym`.
    let mut name_to_dynsym: FxMap<String, u32> = FxMap::default();
    let mut lsm_existing_slot: Option<usize> = None;
    for (i, name) in m.imports.iter().enumerate() {
        if !live_imp[i] || name.is_empty() || name == "__tlv_bootstrap" {
            continue;
        }
        got_slot_of.entry(name.clone()).or_insert(i);
        if linked.defined.contains_key(name) {
            got_static.push((i, name.clone()));
            continue;
        }
        if name == "__dso_handle" {
            need_dso_handle = true;
            got_static.push((i, name.clone()));
            continue;
        }
        if let Some(k) = dso_call(name) {
            dso_calls[k] = true;
            got_static.push((i, name.clone()));
            continue;
        }
        if is_musl_unwind_stub(cfg.kind, name) {
            need_musl_unwind_stubs = true;
            got_static.push((i, name.clone()));
            continue;
        }
        if is_dyn {
            if name == "__libc_start_main" && lsm_existing_slot.is_none() {
                lsm_existing_slot = Some(i);
            }
            let sym_idx = *name_to_dynsym.entry(name.clone()).or_insert_with(|| {
                let off = dynstr.add(name);
                imp_sym_names.push(off);
                imp_sym_names.len() as u32
            });
            got_dynsym[i] = sym_idx;
        }
    }
    // Allocate GOT slots for any symbols requested by linked `.o` members (`GOTPCREL` / `ADR_GOT_PAGE` / PLT).
    for name in &linked.got_syms {
        if got_slot_of.contains_key(name) {
            continue;
        }
        let slot = got_slots;
        got_slots += 1;
        got_dynsym.push(0);
        got_slot_of.insert(name.clone(), slot);
        if linked.defined.contains_key(name)
            || live_exports.binary_search_by_key(&name.as_str(), |x| x.0).is_ok()
        {
            got_static.push((slot, name.clone()));
        } else if name == "__dso_handle" {
            need_dso_handle = true;
            got_static.push((slot, name.clone()));
        } else if let Some(k) = dso_call(name) {
            dso_calls[k] = true;
            got_static.push((slot, name.clone()));
        } else if is_musl_unwind_stub(cfg.kind, name) {
            need_musl_unwind_stubs = true;
            got_static.push((slot, name.clone()));
        } else if is_dyn {
            let sym_idx = *name_to_dynsym.entry(name.clone()).or_insert_with(|| {
                let off = dynstr.add(name);
                imp_sym_names.push(off);
                imp_sym_names.len() as u32
            });
            got_dynsym[slot] = sym_idx;
        }
    }
    // Any remaining undefined symbols pulled in by linked `.o` members that did not already get a GOT slot.
    for name in &linked.dyn_imports {
        if name == "__dso_handle" {
            need_dso_handle = true;
            continue;
        }
        if let Some(k) = dso_call(name) {
            dso_calls[k] = true;
            continue;
        }
        if is_musl_unwind_stub(cfg.kind, name) {
            need_musl_unwind_stubs = true;
            musl_unwind_linked_syms.push(name.clone());
            continue;
        }
        if is_dyn && !name_to_dynsym.contains_key(name) {
            let off = dynstr.add(name);
            imp_sym_names.push(off);
            let sym_idx = imp_sym_names.len() as u32;
            name_to_dynsym.insert(name.clone(), sym_idx);
        }
    }

    for k in 0..DSO_CALLS.len() {
        if k == DSO_FINALIZE {
            let registers = |c: &DsoCall| !c.name.is_empty() && name_to_dynsym.contains_key(c.callee);
            dso_calls[k] = is_shared && cfg.glibc && DSO_CALLS.iter().any(registers);
        }
        if dso_calls[k] {
            need_dso_handle = true;
            let callee = DSO_CALLS[k].callee;
            let sym_idx = *name_to_dynsym.entry(callee.to_string()).or_insert_with(|| {
                imp_sym_names.push(dynstr.add(callee));
                imp_sym_names.len() as u32
            });
            dso_call_slots[k] = got_slots;
            got_slots += 1;
            got_dynsym.push(sym_idx);
        }
    }

    // What nothing defines fails the build, as with a linker, not the start of the program. (A library may count on the
    // program that loads it. Of libraries known by name only, `m.dylibs`, and of musl nobody knows here what they have.)
    if cfg.kind == ElfKind::LinuxGnu && m.dylibs.is_empty() {
        let required = |n: &str| {
            let ours = m.imports.iter().zip(&live_imp).any(|(i, &live)| live && i == n);
            (ours && !m.weak_imports.iter().any(|w| w == n)) || linked.required.contains(n)
        };
        let mut missing: Vec<&str> = name_to_dynsym
            .keys()
            .map(String::as_str)
            .filter(|n| !glibc::defines(n) && !shared_libs.iter().any(|l| l.defined.contains(*n)) && required(n))
            .collect();
        if !missing.is_empty() {
            missing.sort_unstable();
            return Err(CompileError::Other(format!(
                "undefined symbols: {} (not in the program, its libraries or glibc {}; the libc.so.6 of a newer glibc can be \
                 given as libc.so in a folder of -L, with -l c)",
                missing.join(", "),
                glibc::NEWEST
            )));
        }
    }

    // Static-PIE (`+crt-static`): emit zero-`PT_INTERP` `ET_DYN` when 0 dynamic imports remain.
    let effective_static_pie = is_dyn && !is_shared && cfg.static_pie && imp_sym_names.is_empty();
    let has_interp = is_dyn && !is_shared && !effective_static_pie;
    let has_crt_stub = has_interp;
    let has_got = is_dyn || has_linked || !got_static.is_empty();

    // What the loader calls at the start and at the end: the pointers follow `m.data`, whose own come first.
    let (n_init, n_fini) = linked.n_loader_fns();
    let n_fini = n_fini + usize::from(dso_calls[DSO_FINALIZE]);
    if n_init + n_fini > 0 && !is_shared && !has_interp {
        return Err(CompileError::Other(
            "a C library here has constructors or destructors, which nothing calls in a program without a loader".into(),
        ));
    }
    let has_init_array = m.init_array.is_some() || n_init > 0;
    let run_init = n_init > 0 && has_crt_stub && cfg.glibc;

    if is_dyn {
        if is_shared {
            let soname = out_path
                .and_then(|p| p.file_name())
                .and_then(|s| s.to_str())
                .unwrap_or("libconcorde.so");
            soname_off = dynstr.add(soname);
        }
        // The libraries the program names come before the system's, so that what they define wins, as with a linker.
        if !effective_static_pie {
            let used = |lib: &SharedLib| {
                let wanted = |n: &String| m.weak_imports.binary_search(n).is_err() && lib.defined.contains(n);
                name_to_dynsym.keys().any(wanted)
            };
            let named = m.dylibs.iter().filter(|d| !d.is_empty() && !d.ends_with(".dylib") && !d.contains("libSystem"));
            let mut needed: Vec<&str> = Vec::new();
            for lib in shared_libs.iter().filter(|l| used(l)).map(|l| &l.soname).chain(named).map(String::as_str) {
                if !needed.contains(&lib) {
                    needed.push(lib);
                }
            }
            let system = match cfg.kind {
                ElfKind::SharedLib if !imp_sym_names.is_empty() => ElfKind::LinuxGnu.default_needed(),
                ElfKind::SharedLib => &[],
                ElfKind::AndroidSharedLib if !imp_sym_names.is_empty() => ElfKind::Android.default_needed(),
                ElfKind::AndroidSharedLib => &[],
                _ => cfg.kind.default_needed(),
            };
            for &s in system {
                if !needed.contains(&s) && !shared_libs.iter().any(|l| used(l) && l.soname == s) {
                    needed.push(s);
                }
            }
            needed_offs.extend(needed.into_iter().map(|lib| dynstr.add(lib)));
        }
        // Ensure `__libc_start_main` has a GOT slot for our built-in `_start` CRT stub on dynamic executables.
        if has_crt_stub {
            if let Some(slot) = lsm_existing_slot {
                lsm_got_slot = slot;
            } else {
                lsm_got_slot = got_slots;
                got_slots += 1;
                let sym_idx = *name_to_dynsym.entry("__libc_start_main".to_string()).or_insert_with(|| {
                    let off = dynstr.add("__libc_start_main");
                    imp_sym_names.push(off);
                    imp_sym_names.len() as u32
                });
                got_dynsym.push(sym_idx);
            }
        }
    }

    // Build `.gnu.hash` structure (sorts `live_exports` by bucket).
    let symoffset = 1u32 + imp_sym_names.len() as u32;
    let gnu_nbuckets = if live_exports.is_empty() {
        1u32
    } else {
        (live_exports.len() as u32).next_power_of_two().max(1)
    };
    let mut export_entries: Vec<(u32, u32, u32, DynExport)> = Vec::with_capacity(live_exports.len());
    for &(name, kind) in &live_exports {
        let h = gnu_hash(name.as_bytes());
        let b = h % gnu_nbuckets;
        let off = dynstr.add(name);
        export_entries.push((b, h, off, kind));
    }
    export_entries.sort_by_key(|e| (e.0, e.3));

    let gnu_hash_size = if is_dyn {
        // header (16 B) + 1 u64 bloom (8 B) + nbuckets * 4 + chain * 4
        16 + 8 + 4 * gnu_nbuckets as usize + 4 * export_entries.len()
    } else {
        0
    };
    let n_dynsyms = if is_dyn { symoffset as usize + export_entries.len() } else { 0 };
    let dynsym_size = n_dynsyms * SYM_SIZE as usize;
    let dynstr_size = if is_dyn { dynstr.bytes.len() } else { 0 };

    let n_glob_dat = if is_dyn { got_dynsym.iter().filter(|&&s| s != 0).count() } else { 0 };
    let n_tlsdesc = if is_dyn { tlsdesc_entries.len() } else { 0 };
    let n_relative = if is_dyn {
        data_relocs.len()
            + tdata_relocs.len()
            + linked.n_data_relatives
            + usize::from(need_dso_handle)
            + got_static.len()
            + n_init
            + n_fini
    } else {
        0
    };
    let n_relas = n_relative + n_glob_dat + n_tlsdesc;
    let rela_size = n_relas * RELA_SIZE as usize;

    // Count dynamic entries for `.dynamic`.
    let n_dyn_entries = if is_dyn {
        needed_offs.len()
            + usize::from(soname_off != 0) // DT_SONAME
            + 5 // DT_GNU_HASH, DT_STRTAB, DT_SYMTAB, DT_STRSZ, DT_SYMENT
            + 2 * usize::from(has_init_array) // DT_INIT_ARRAY, DT_INIT_ARRAYSZ
            + 2 * usize::from(n_fini > 0) // DT_FINI_ARRAY, DT_FINI_ARRAYSZ
            + if n_relas > 0 { 3 } else { 0 } // DT_RELA, DT_RELASZ, DT_RELAENT
            + if n_relative > 0 { 1 } else { 0 } // DT_RELACOUNT
            + usize::from(!is_shared) // DT_FLAGS_1 (DF_1_PIE on executables only, never on `.so`!)
            + 1 // DT_NULL
    } else {
        0
    };
    let dynamic_size = n_dyn_entries * DYN_SIZE as usize;
    let got_size = if has_got { got_slots * 8 } else { 0 };

    // Count program headers ahead of time so Segment 0 offsets are exact.
    let n_phdrs: u64 = (if is_dyn { 1 } else { 0 }) // PT_PHDR
        + (if has_interp { 1 } else { 0 }) // PT_INTERP
        + 3 // PT_LOAD (RO, RX, RW)
        + (if is_dyn { 1 } else { 0 }) // PT_DYNAMIC
        + (if has_tls { 1 } else { 0 }) // PT_TLS
        + (if eh_frame_hdr_size > 0 { 1 } else { 0 }) // PT_GNU_EH_FRAME
        + 1; // PT_GNU_STACK

    // 7. Exact file & virtual address layout.
    // --- Segment 0 (PF_R): Ehdr + Phdr[] + dynamic RO metadata + .rodata (+ ext_rodata) + unwind tables ---
    let mut cur: u64 = EHDR_SIZE + n_phdrs * PHDR_SIZE;
    let interp_bytes = if has_interp { cfg.kind.interp(cfg.arch).unwrap_or(&[]) } else { &[] };
    let interp_off = cur;
    if !interp_bytes.is_empty() {
        cur += interp_bytes.len() as u64;
    }

    let gnu_hash_off = align_up(cur, 8);
    if is_dyn {
        cur = gnu_hash_off + gnu_hash_size as u64;
    }
    let dynsym_off = align_up(cur, 8);
    if is_dyn {
        cur = dynsym_off + dynsym_size as u64;
    }
    let dynstr_off = cur;
    if is_dyn {
        cur = dynstr_off + dynstr_size as u64;
    }
    let rela_off = align_up(cur, 8);
    if is_dyn && rela_size > 0 {
        cur = rela_off + rela_size as u64;
    }
    let rodata_off = align_up(cur, 16);
    let ext_rodata_off = align_up(rodata_off + m.rodata.len() as u64, 16);
    let rodata_size = if linked.rodata.is_empty() {
        m.rodata.len() as u64
    } else {
        (ext_rodata_off - rodata_off) + linked.rodata.len() as u64
    };
    cur = rodata_off + rodata_size;

    let eh_frame_hdr_off = align_up(cur, 4);
    cur = eh_frame_hdr_off + eh_frame_hdr_size as u64;

    let eh_frame_off = align_up(cur, 8);
    cur = eh_frame_off + eh_frame_size as u64;

    let gcc_except_off = align_up(cur, 4);
    let gcc_except_size = gcc_except_tab.len() as u64;
    cur = gcc_except_off + gcc_except_size;
    let seg0_filesz = cur;

    // --- Segment 1 (PF_R | PF_X): .text ([_start / static-PIE stub] + compiled code [+ musl unwind stubs]
    //     [+ `DSO_CALLS`] [+ the loop over the constructors] [+ ext_text]) ---
    let text_off = align_up(seg0_filesz, seg_align);
    let stub_bytes = if has_crt_stub {
        CRT_STUB_BYTES
    } else if effective_static_pie {
        STATIC_PIE_STUB_BYTES
    } else {
        0
    };
    let code_off = text_off + stub_bytes;
    let code_bytes = if let Some(p) = &arm_native {
        4 * p.total_words as u64
    } else if let Some(p) = &x64_split {
        p.total_bytes as u64
    } else if let Some(p) = &x64_native {
        p.total_bytes as u64
    } else if let Some(p) = &arm_plan {
        4 * p.total_words as u64
    } else if let Some(p) = &x86_plan {
        p.total_bytes as u64
    } else {
        0
    };
    let unwind_stubs_off = align_up(code_off + code_bytes, 16);
    let unwind_stubs_size = if need_musl_unwind_stubs { MUSL_UNWIND_STUB_BYTES } else { 0 };
    let glibc_stubs_off = unwind_stubs_off + unwind_stubs_size;
    let run_init_off = glibc_stubs_off + (DSO_CALL_BYTES * dso_calls.iter().filter(|&&c| c).count()) as u64;
    let stubs_end = run_init_off + if run_init { RUN_INIT_BYTES as u64 } else { 0 };
    let ext_text_off = align_up(stubs_end, 16);
    let text_size = if !linked.text.is_empty() {
        (ext_text_off - text_off) + linked.text.len() as u64
    } else if stubs_end > unwind_stubs_off {
        stubs_end - text_off
    } else {
        stub_bytes + code_bytes
    };

    // --- Segment 2 (PF_R | PF_W): .tdata + .dynamic + .got + .data (+ the loader's lists + ext_data [+ __dso_handle])
    //     [+ .bss] ---
    let rw_off = align_up(text_off + text_size.max(4), seg_align);
    let mut rw_cur = rw_off;

    let tdata_off = align_up(rw_cur, TLS_ALIGN as u64);
    if has_tls {
        rw_cur = tdata_off + tdata_size as u64;
    }
    let dynamic_off = align_up(rw_cur, 8);
    if is_dyn {
        rw_cur = dynamic_off + dynamic_size as u64;
    }
    let got_off = align_up(rw_cur, 8);
    if has_got {
        rw_cur = got_off + got_size as u64;
    }
    let data_off = align_up(rw_cur, 16);
    // (Offsets in the data. `m.init_array` goes to the end of `m.data`: its pointers and those of `linked` are one list.)
    let lists_at = align_up(m.data.len() as u64, 8);
    let init_array_at = m.init_array.map_or(lists_at, u64::from);
    let fini_array_at = lists_at + 8 * n_init as u64;
    let data_end = if n_init + n_fini > 0 { fini_array_at + 8 * n_fini as u64 } else { m.data.len() as u64 };
    let ext_data_off = align_up(data_off + data_end, 16);
    let data_base_size = if linked.data.is_empty() {
        data_end
    } else {
        (ext_data_off - data_off) + linked.data.len() as u64
    };
    let dso_handle_off = align_up(data_base_size, 8);
    let data_size = if need_dso_handle { dso_handle_off + 8 } else { data_base_size };
    rw_cur = data_off + data_size;
    let rw_filesz = (rw_cur - rw_off).max(1);
    let bss_off = align_up(rw_cur, 16);
    let rw_memsz = if linked.bss_size > 0 { (bss_off - rw_off) + linked.bss_size } else { rw_filesz };

    // Virtual addresses (for PIE/SO, base_vaddr == 0 so vaddr == file_off!).
    let text_vaddr = base_vaddr + text_off;
    let code_vaddr = base_vaddr + code_off;
    let unwind_stubs_vaddr = base_vaddr + unwind_stubs_off;
    let dso_call_vaddr = |k: usize| {
        let before = dso_calls[..k].iter().filter(|&&c| c).count();
        base_vaddr + glibc_stubs_off + (DSO_CALL_BYTES * before) as u64
    };
    let ext_text_vaddr = base_vaddr + ext_text_off;
    let rodata_vaddr = base_vaddr + rodata_off;
    let ext_rodata_vaddr = base_vaddr + ext_rodata_off;
    let got_vaddr = base_vaddr + got_off;
    let data_vaddr = base_vaddr + data_off;
    let ext_data_vaddr = base_vaddr + ext_data_off;
    let dso_handle_vaddr = data_vaddr + dso_handle_off;
    let bss_vaddr = base_vaddr + bss_off;
    let tdata_vaddr = base_vaddr + tdata_off;
    let dynamic_vaddr = base_vaddr + dynamic_off;
    let eh_frame_hdr_vaddr = base_vaddr + eh_frame_hdr_off;
    let eh_frame_vaddr = base_vaddr + eh_frame_off;
    let gcc_except_vaddr = base_vaddr + gcc_except_off;

    // 8. Non-alloc metadata at end of file (`.symtab`, `.strtab`, `.shstrtab`, `Shdr[]`).
    // Plan `.symtab` + `.strtab` before allocating `out` so we allocate once.
    let mut shstrtab = StrTab::new();
    let mut strtab = StrTab::new();
    // Local symbols (one per live named function in code order): `(strtab_off, live_fn_idx)`
    let mut local_syms: Vec<(u32, usize)> = Vec::new();
    let mut global_syms: Vec<(u32, u64, u64)> = Vec::new(); // (strtab_off, value, size)
    let mut sym_exports: Vec<(u32, DynExport)> = Vec::new(); // (strtab_off, DynExport)

    if !cfg.strip_syms {
        if use_native {
            for (idx, &(_, _, _, _, fid)) in native_eh.iter().enumerate() {
                let is_cold_tail = (fid & COLD_TAIL_FID_BIT) != 0;
                let real_fid = (fid & !COLD_TAIL_FID_BIT) as usize;
                if let Some(name) = m.names.get(real_fid)
                    && !name.is_empty()
                {
                    let off = if is_cold_tail {
                        let cold_name = format!("{name}.cold");
                        strtab.add(&cold_name)
                    } else {
                        strtab.add(name.as_ref())
                    };
                    local_syms.push((off, idx));
                }
            }
        } else {
            let mut first_name: Vec<Option<&str>> = vec![None; live_fns.len()];
            // Map op_start -> live_fn index for O(log N) lookup.
            for (fid, &first) in ffo.iter().enumerate() {
                let Some(name) = m.names.get(fid) else { break };
                if name.is_empty() {
                    continue;
                }
                if let Ok(idx) = live_fns.binary_search_by_key(&first, |lf| lf.start_op) {
                    if first_name[idx].is_none() {
                        first_name[idx] = Some(name.as_ref());
                    }
                }
            }
            for (idx, nm) in first_name.into_iter().enumerate() {
                if let Some(s) = nm {
                    let off = strtab.add(s);
                    local_syms.push((off, idx));
                }
            }
        }
        if has_crt_stub {
            let off = strtab.add("_start");
            global_syms.push((off, text_vaddr, CRT_STUB_BYTES));
        } else if effective_static_pie {
            let sym_name =
                if linked.defined.contains_key("_start") { "_concorde_static_pie_start" } else { "_start" };
            let off = strtab.add(sym_name);
            global_syms.push((off, text_vaddr, STATIC_PIE_STUB_BYTES));
        }
        for &(name, kind) in &live_exports {
            let off = strtab.add(name);
            sym_exports.push((off, kind));
        }
    }

    let n_symtab = if cfg.strip_syms { 0 } else { 1 + local_syms.len() + global_syms.len() + sym_exports.len() };
    let symtab_first_global = if cfg.strip_syms { 0 } else { 1 + local_syms.len() as u32 };
    let symtab_off = align_up(rw_off + rw_filesz, 8);
    let symtab_size = n_symtab as u64 * SYM_SIZE;
    let strtab_off = symtab_off + symtab_size;
    let strtab_size = if cfg.strip_syms { 0 } else { strtab.bytes.len() as u64 };

    // Pre-register section header names to know exact `.shstrtab` size & section indices.
    let mut shdrs: Vec<Shdr> = Vec::with_capacity(20);
    shdrs.push(Shdr::null()); // [0]
    let mut add_shdr = |shdrs: &mut Vec<Shdr>, name: &str, mut s: Shdr| -> u32 {
        s.sh_name = shstrtab.add(name);
        let idx = shdrs.len() as u32;
        shdrs.push(s);
        idx
    };

    if has_interp {
        add_shdr(&mut shdrs, ".interp", Shdr::new(SHT_PROGBITS, SHF_ALLOC, base_vaddr + interp_off, interp_off, interp_bytes.len() as u64, 1));
    }
    let gnu_hash_shndx = if is_dyn {
        add_shdr(&mut shdrs, ".gnu.hash", Shdr::new(SHT_GNU_HASH, SHF_ALLOC, base_vaddr + gnu_hash_off, gnu_hash_off, gnu_hash_size as u64, 8).link_info_ent(0, 0, 4))
    } else {
        0
    };
    let dynsym_shndx = if is_dyn {
        add_shdr(&mut shdrs, ".dynsym", Shdr::new(SHT_DYNSYM, SHF_ALLOC, base_vaddr + dynsym_off, dynsym_off, dynsym_size as u64, 8).link_info_ent(0, 1, SYM_SIZE))
    } else {
        0
    };
    let dynstr_shndx = if is_dyn {
        add_shdr(&mut shdrs, ".dynstr", Shdr::new(SHT_STRTAB, SHF_ALLOC, base_vaddr + dynstr_off, dynstr_off, dynstr_size as u64, 1))
    } else {
        0
    };
    if is_dyn && rela_size > 0 {
        add_shdr(&mut shdrs, ".rela.dyn", Shdr::new(SHT_RELA, SHF_ALLOC, base_vaddr + rela_off, rela_off, rela_size as u64, 8).link_info_ent(dynsym_shndx, 0, RELA_SIZE));
    }
    if is_dyn {
        shdrs[gnu_hash_shndx as usize].sh_link = dynsym_shndx;
        shdrs[dynsym_shndx as usize].sh_link = dynstr_shndx;
    }

    add_shdr(&mut shdrs, ".rodata", Shdr::new(SHT_PROGBITS, SHF_ALLOC, rodata_vaddr, rodata_off, rodata_size, 16));
    if eh_frame_hdr_size > 0 {
        add_shdr(&mut shdrs, ".eh_frame_hdr", Shdr::new(SHT_PROGBITS, SHF_ALLOC, eh_frame_hdr_vaddr, eh_frame_hdr_off, eh_frame_hdr_size as u64, 4));
    }
    if eh_frame_size > 0 {
        add_shdr(&mut shdrs, ".eh_frame", Shdr::new(SHT_PROGBITS, SHF_ALLOC, eh_frame_vaddr, eh_frame_off, eh_frame_size as u64, 8));
    }
    if gcc_except_size > 0 {
        add_shdr(&mut shdrs, ".gcc_except_table", Shdr::new(SHT_PROGBITS, SHF_ALLOC, gcc_except_vaddr, gcc_except_off, gcc_except_size, 4));
    }
    let text_cold_split: Option<(u64, u64)> = if let Some(p) = &arm_native {
        (p.cold_words > 0).then(|| (4 * (p.stub_start_word + p.stub_words) as u64, 4 * p.cold_start_word as u64))
    } else if let Some(p) = &x64_split {
        (p.cold_bytes > 0).then(|| (p.hot_bytes as u64, p.cold_start_byte as u64))
    } else if let Some(p) = &x64_native {
        (p.cold_bytes > 0).then(|| (p.hot_bytes as u64, p.cold_start_byte as u64))
    } else {
        None
    };
    let (text_shndx, text_cold_shndx, text_cold_vaddr) = if let Some((hot_end, cold_rel)) = text_cold_split {
        let hot_size = stub_bytes + hot_end;
        let cold_off = code_off + cold_rel;
        let cold_va = code_vaddr + cold_rel;
        let cold_size = (text_off + text_size).saturating_sub(cold_off);
        let t_idx = add_shdr(
            &mut shdrs,
            ".text",
            Shdr::new(SHT_PROGBITS, SHF_ALLOC | SHF_EXECINSTR, text_vaddr, text_off, hot_size, 16),
        );
        let tc_idx = add_shdr(
            &mut shdrs,
            ".text.cold",
            Shdr::new(SHT_PROGBITS, SHF_ALLOC | SHF_EXECINSTR, cold_va, cold_off, cold_size, 16),
        );
        (t_idx, tc_idx, cold_va)
    } else {
        let t_idx = add_shdr(
            &mut shdrs,
            ".text",
            Shdr::new(SHT_PROGBITS, SHF_ALLOC | SHF_EXECINSTR, text_vaddr, text_off, text_size, 16),
        );
        (t_idx, 0, u64::MAX)
    };
    let code_shndx = |va: u64| -> u16 {
        if text_cold_shndx != 0 && va >= text_cold_vaddr {
            text_cold_shndx as u16
        } else {
            text_shndx as u16
        }
    };
    if has_tls {
        add_shdr(&mut shdrs, ".tdata", Shdr::new(SHT_PROGBITS, SHF_ALLOC | SHF_WRITE | SHF_TLS, tdata_vaddr, tdata_off, tdata_size as u64, TLS_ALIGN as u64));
        if tbss_size > 0 {
            add_shdr(&mut shdrs, ".tbss", Shdr::new(SHT_NOBITS, SHF_ALLOC | SHF_WRITE | SHF_TLS, tdata_vaddr + tdata_size as u64, tdata_off + tdata_size as u64, tbss_size as u64, TLS_ALIGN as u64));
        }
    }
    if is_dyn {
        add_shdr(&mut shdrs, ".dynamic", Shdr::new(SHT_DYNAMIC, SHF_ALLOC | SHF_WRITE, dynamic_vaddr, dynamic_off, dynamic_size as u64, 8).link_info_ent(dynstr_shndx, 0, DYN_SIZE));
    }
    if has_got {
        add_shdr(&mut shdrs, ".got", Shdr::new(SHT_PROGBITS, SHF_ALLOC | SHF_WRITE, got_vaddr, got_off, got_size as u64, 8).link_info_ent(0, 0, 8));
    }
    let data_shndx = add_shdr(&mut shdrs, ".data", Shdr::new(SHT_PROGBITS, SHF_ALLOC | SHF_WRITE, data_vaddr, data_off, data_size, 16));
    if linked.bss_size > 0 {
        add_shdr(&mut shdrs, ".bss", Shdr::new(SHT_NOBITS, SHF_ALLOC | SHF_WRITE, bss_vaddr, bss_off, linked.bss_size, 16));
    }
    if !cfg.strip_syms {
        let symtab_shndx = add_shdr(&mut shdrs, ".symtab", Shdr::new(SHT_SYMTAB, 0, 0, symtab_off, symtab_size, 8).link_info_ent(0, symtab_first_global, SYM_SIZE));
        let strtab_shndx = add_shdr(&mut shdrs, ".strtab", Shdr::new(SHT_STRTAB, 0, 0, strtab_off, strtab_size, 1));
        shdrs[symtab_shndx as usize].sh_link = strtab_shndx;
    }

    let shstrtab_off = if cfg.strip_syms { symtab_off } else { strtab_off + strtab_size };
    let shstrtab_shndx = add_shdr(&mut shdrs, ".shstrtab", Shdr::new(SHT_STRTAB, 0, 0, shstrtab_off, 0, 1));
    let shstrtab_size = shstrtab.bytes.len() as u64;
    shdrs[shstrtab_shndx as usize].sh_size = shstrtab_size;
    let shdr_off = align_up(shstrtab_off + shstrtab_size, 8);
    let file_size = (shdr_off + shdrs.len() as u64 * SHDR_SIZE) as usize;
    tm.image_ms = t_img.elapsed().as_secs_f64() * 1e3;

    // 9. Allocate output word buffer & emit all compiled code (GPU or parallel CPU twin)!
    let t_emit = Instant::now();
    let mut out_words = vec![0u32; file_size.div_ceil(4)];
    let mut layout = [0u64; N_LAYOUT];
    layout[LF_TEXT_OFF as usize] = code_off;
    layout[LF_TEXT_WORDS as usize] = if let Some(p) = &arm_native {
        p.total_words as u64
    } else {
        arm_plan.as_ref().map_or(0, |p| p.total_words as u64)
    };
    layout[LF_TEXT_VM as usize] = code_vaddr;
    layout[LF_RODATA_VM as usize] = rodata_vaddr;
    layout[LF_GOT_VM as usize] = got_vaddr;
    layout[LF_DATA_VM as usize] = data_vaddr;
    layout[LF_TVARS_REL as usize] = 0;

    let mut kept_off: Vec<MaybeUninit<u32>> = Vec::new();
    let entry_byte_off: u64;
    if let Some(p) = &arm_native {
        let code_w0 = (code_off >> 2) as usize;
        let tls_mode = if is_shared {
            NativeTlsMode::ElfTlsDesc(tlsdesc_slot_of)
        } else {
            NativeTlsMode::ElfLocalExec(tls_tpoffs)
        };
        emit_native_words_tls(
            &be,
            m,
            fr,
            p,
            &layout,
            None,
            tls_mode,
            &mut out_words[code_w0..code_w0 + p.total_words as usize],
        )
        .map_err(CompileError::Other)?;
        entry_byte_off = 4 * p.entry_off as u64;
    } else if let Some(p) = &x64_split {
        // SAFETY: `out_words` is uniquely owned and covers at least `file_size` bytes.
        let out_bytes = unsafe { std::slice::from_raw_parts_mut(out_words.as_mut_ptr() as *mut u8, file_size) };
        let code_slice = &mut out_bytes[code_off as usize..code_off as usize + p.total_bytes as usize];
        emit_x64_split_bytes(pool, m, fr, p, &layout, tls_tpoffs, tlsdesc_slot_of, code_slice)?;
        entry_byte_off = p.entry_off as u64;
    } else if let Some(p) = &x64_native {
        // SAFETY: `out_words` is uniquely owned and covers at least `file_size` bytes.
        let out_bytes = unsafe { std::slice::from_raw_parts_mut(out_words.as_mut_ptr() as *mut u8, file_size) };
        let code_slice = &mut out_bytes[code_off as usize..code_off as usize + p.total_bytes as usize];
        emit_x64_native_bytes(pool, m, fr, p, &layout, tls_tpoffs, tlsdesc_slot_of, code_slice)?;
        entry_byte_off = p.entry_off as u64;
    } else if let Some(p) = &arm_plan {
        if fr.is_some() {
            kept_off.reserve_exact(n_ops);
            // SAFETY: `MaybeUninit<u32>` requires no initialization.
            unsafe { kept_off.set_len(n_ops) };
        }
        let dead_rejects = be.emit_code_words(m, fr, p, &layout, &mut out_words, &mut kept_off)?;
        tm.dead_rejects = dead_rejects;
        entry_byte_off = 4 * p.entry_off as u64;
    } else if let Some(p) = &x86_plan {
        // SAFETY: `out_words` is uniquely owned and covers at least `file_size` bytes.
        let out_bytes = unsafe { std::slice::from_raw_parts_mut(out_words.as_mut_ptr() as *mut u8, file_size) };
        let code_slice = &mut out_bytes[code_off as usize..code_off as usize + p.total_bytes as usize];
        match (&x86_gpu, gpu.as_deref()) {
            (Some(g), Some(ctx)) => g.emit_x86_gpu(ctx, m, p, &layout, code_slice)?,
            _ => emit_x86_cpu(m, p, &layout, code_slice)?,
        }
        entry_byte_off = p.entry_byte_off as u64;
    } else {
        unreachable!();
    }

    // Emit `_start` stub (dynamic PIE) or self-relocating `_start` trampoline (static-PIE) at `text_off`,
    // plus local `_Unwind_*` stubs at `unwind_stubs_off` when needed on `LinuxMusl`.
    let main_vaddr = code_vaddr + entry_byte_off;
    let static_pie_real_entry = if effective_static_pie {
        linked
            .symbol_vaddr("_start", ext_text_vaddr, ext_rodata_vaddr, ext_data_vaddr, bss_vaddr)
            .unwrap_or(main_vaddr)
    } else {
        0
    };
    if has_crt_stub {
        let lsm_got_vaddr = got_vaddr + 8 * lsm_got_slot as u64;
        let init = run_init.then_some(base_vaddr + run_init_off);
        if is_x86 {
            let stub = emit_x86_64_start_stub(text_vaddr, main_vaddr, lsm_got_vaddr, init);
            let stub = stub.map_err(CompileError::Other)?;
            let out_bytes = unsafe { std::slice::from_raw_parts_mut(out_words.as_mut_ptr() as *mut u8, file_size) };
            out_bytes[text_off as usize..text_off as usize + CRT_STUB_BYTES as usize].copy_from_slice(&stub);
        } else {
            let stub = emit_aarch64_start_stub(text_vaddr, main_vaddr, lsm_got_vaddr, init);
            let stub = stub.map_err(CompileError::Other)?;
            let w0 = (text_off >> 2) as usize;
            out_words[w0..w0 + 16].copy_from_slice(&stub);
        }
    } else if effective_static_pie {
        debug_assert_eq!(base_vaddr, 0);
        let rela_vaddr = base_vaddr + rela_off;
        if is_x86 {
            let stub = emit_x86_64_static_pie_stub(text_vaddr, rela_vaddr, n_relative as u64, static_pie_real_entry)
                .map_err(CompileError::Other)?;
            let out_bytes = unsafe { std::slice::from_raw_parts_mut(out_words.as_mut_ptr() as *mut u8, file_size) };
            out_bytes[text_off as usize..text_off as usize + STATIC_PIE_STUB_BYTES as usize].copy_from_slice(&stub);
        } else {
            let stub = emit_aarch64_static_pie_stub(text_vaddr, rela_vaddr, n_relative as u64, static_pie_real_entry)
                .map_err(CompileError::Other)?;
            let w0 = (text_off >> 2) as usize;
            out_words[w0..w0 + 20].copy_from_slice(&stub);
        }
    }
    if need_musl_unwind_stubs {
        let code_end = (code_off + code_bytes) as usize;
        let stubs_at = unwind_stubs_off as usize;
        if is_x86 {
            let stubs = emit_x86_64_musl_unwind_stubs();
            let out_bytes = unsafe { std::slice::from_raw_parts_mut(out_words.as_mut_ptr() as *mut u8, file_size) };
            out_bytes[code_end..stubs_at].fill(0x90);
            out_bytes[stubs_at..stubs_at + MUSL_UNWIND_STUB_BYTES as usize].copy_from_slice(&stubs);
        } else {
            let stubs = emit_aarch64_musl_unwind_stubs();
            out_words[(code_end >> 2)..(stubs_at >> 2)].fill(0xD503_201F);
            let w0 = stubs_at >> 2;
            out_words[w0..w0 + 8].copy_from_slice(&stubs);
        }
    }
    if stubs_end > glibc_stubs_off {
        // SAFETY: `out_words` is a uniquely owned `Vec<u32>` covering at least `file_size` bytes.
        let out = unsafe { std::slice::from_raw_parts_mut(out_words.as_mut_ptr() as *mut u8, file_size) };
        let gap = &mut out[(code_off + code_bytes) as usize..unwind_stubs_off as usize];
        if is_x86 {
            gap.fill(0x90);
        } else {
            gap.chunks_exact_mut(4).for_each(|w| w.copy_from_slice(&0xD503_201Fu32.to_le_bytes()));
        }
        for k in (0..DSO_CALLS.len()).filter(|&k| dso_calls[k]) {
            let (at, got) = (dso_call_vaddr(k), got_vaddr + 8 * dso_call_slots[k] as u64);
            let code = emit_dso_call(cfg.arch, &DSO_CALLS[k], at, dso_handle_vaddr, got).map_err(CompileError::Other)?;
            let to = (at - base_vaddr) as usize;
            out[to..to + code.len()].copy_from_slice(&code);
        }
        if run_init {
            let (from, to) = (data_vaddr + init_array_at, data_vaddr + fini_array_at);
            let code = emit_run_init(cfg.arch, base_vaddr + run_init_off, from, to).map_err(CompileError::Other)?;
            out[run_init_off as usize..run_init_off as usize + code.len()].copy_from_slice(&code);
        }
    }
    tm.emit_ms = t_emit.elapsed().as_secs_f64() * 1e3;

    // Resolve byte offset (relative to `code_vaddr`) of any live op `i` or function id `fid`.
    let op_byte = |i: u32| -> u64 {
        if let Some(p) = &x86_plan {
            p.op_byte_off.get(i as usize).copied().unwrap_or(p.total_bytes) as u64
        } else {
            let p = arm_plan.as_ref().unwrap();
            let w = match (fr, i as usize) {
                (_, idx) if idx >= n_ops => p.total_words,
                // SAFETY: every live op's word offset was written by `emit_code_words`.
                (Some(_), idx) => unsafe { kept_off[idx].assume_init() },
                (None, idx) => p.op_off[idx],
            };
            4 * w as u64
        }
    };
    let func_byte = |fid: u32| -> u64 {
        if let Some(p) = &arm_native {
            4 * p.reloc_func_off.get(fid as usize).copied().unwrap_or(0) as u64
        } else if let Some(p) = &x64_split {
            p.reloc_func_off.get(fid as usize).copied().unwrap_or(0) as u64
        } else if let Some(p) = &x64_native {
            p.reloc_func_off.get(fid as usize).copied().unwrap_or(0) as u64
        } else if let Some(p) = &x86_plan {
            p.func_byte_off.get(fid as usize).copied().unwrap_or(0) as u64
        } else {
            let p = arm_plan.as_ref().unwrap();
            let w = if let Some(pl) = &p.placed {
                pl.reloc_func_off.get(fid as usize).copied().unwrap_or(0)
            } else {
                ffo.get(fid as usize).and_then(|&o| p.op_off.get(o as usize)).copied().unwrap_or(0)
            };
            4 * w as u64
        }
    };
    let live_fn_bounds = |idx: usize| -> (u64, u64) {
        if use_native {
            let (b_off, b_len, _, _, _) = native_eh[idx];
            return (code_vaddr + b_off, b_len);
        }
        let lf = &live_fns[idx];
        let s_b = op_byte(lf.start_op);
        let e_b = if let Some(next) = live_fns.get(idx + 1) {
            op_byte(next.start_op)
        } else {
            code_bytes
        };
        (code_vaddr + s_b, e_b.saturating_sub(s_b))
    };

    // 10. Serialize ELF headers, program headers, data, rodata, dynamic tables, relocations, unwind tables, symbols.
    let t_lay = Instant::now();
    // SAFETY: `out_words` is a uniquely owned `Vec<u32>` covering at least `file_size` bytes.
    let out = unsafe { std::slice::from_raw_parts_mut(out_words.as_mut_ptr() as *mut u8, file_size) };

    // --- ELF64 Header ---
    out[0..4].copy_from_slice(&[0x7F, b'E', b'L', b'F']);
    out[4] = ELFCLASS64;
    out[5] = ELFDATA2LSB;
    out[6] = EV_CURRENT;
    out[7] = 0; // ELFOSABI_NONE
    out[16..18].copy_from_slice(&(if is_dyn { ET_DYN } else { ET_EXEC }).to_le_bytes());
    out[18..20].copy_from_slice(&cfg.arch.machine().to_le_bytes());
    out[20..24].copy_from_slice(&1u32.to_le_bytes());
    let e_entry = if is_shared {
        0
    } else if has_crt_stub || effective_static_pie {
        text_vaddr
    } else {
        main_vaddr
    };
    out[24..32].copy_from_slice(&e_entry.to_le_bytes());
    out[32..40].copy_from_slice(&EHDR_SIZE.to_le_bytes()); // e_phoff
    out[40..48].copy_from_slice(&shdr_off.to_le_bytes()); // e_shoff
    out[48..52].copy_from_slice(&0u32.to_le_bytes()); // e_flags
    out[52..54].copy_from_slice(&(EHDR_SIZE as u16).to_le_bytes());
    out[54..56].copy_from_slice(&(PHDR_SIZE as u16).to_le_bytes());
    out[56..58].copy_from_slice(&(n_phdrs as u16).to_le_bytes());
    out[58..60].copy_from_slice(&(SHDR_SIZE as u16).to_le_bytes());
    out[60..62].copy_from_slice(&(shdrs.len() as u16).to_le_bytes());
    out[62..64].copy_from_slice(&(shstrtab_shndx as u16).to_le_bytes());

    // --- Program Headers ---
    let mut phdrs: Vec<Phdr> = Vec::with_capacity(n_phdrs as usize);
    if is_dyn {
        phdrs.push(Phdr::new(PT_PHDR, PF_R, EHDR_SIZE, base_vaddr + EHDR_SIZE, n_phdrs * PHDR_SIZE, n_phdrs * PHDR_SIZE, 8));
    }
    if has_interp {
        phdrs.push(Phdr::new(PT_INTERP, PF_R, interp_off, base_vaddr + interp_off, interp_bytes.len() as u64, interp_bytes.len() as u64, 1));
    }
    // 3 PT_LOAD segments (RO, RX, RW) in strictly ascending vaddr order.
    phdrs.push(Phdr::new(PT_LOAD, PF_R, 0, base_vaddr, seg0_filesz, seg0_filesz, seg_align));
    phdrs.push(Phdr::new(PT_LOAD, PF_R | PF_X, text_off, text_vaddr, text_size.max(4), text_size.max(4), seg_align));
    phdrs.push(Phdr::new(PT_LOAD, PF_R | PF_W, rw_off, base_vaddr + rw_off, rw_filesz, rw_memsz, seg_align));
    if is_dyn {
        phdrs.push(Phdr::new(PT_DYNAMIC, PF_R | PF_W, dynamic_off, dynamic_vaddr, dynamic_size as u64, dynamic_size as u64, 8));
    }
    if has_tls {
        phdrs.push(Phdr::new(PT_TLS, PF_R, tdata_off, tdata_vaddr, tdata_size as u64, (tdata_size + tbss_size) as u64, TLS_ALIGN as u64));
    }
    if eh_frame_hdr_size > 0 {
        phdrs.push(Phdr::new(PT_GNU_EH_FRAME, PF_R, eh_frame_hdr_off, eh_frame_hdr_vaddr, eh_frame_hdr_size as u64, eh_frame_hdr_size as u64, 4));
    }
    phdrs.push(Phdr::new(PT_GNU_STACK, PF_R | PF_W, 0, 0, 0, 0, 16));
    debug_assert_eq!(phdrs.len() as u64, n_phdrs);
    for (i, p) in phdrs.iter().enumerate() {
        let at = EHDR_SIZE as usize + i * PHDR_SIZE as usize;
        p.write(&mut out[at..at + PHDR_SIZE as usize]);
    }

    // --- `.interp` ---
    if !interp_bytes.is_empty() {
        out[interp_off as usize..interp_off as usize + interp_bytes.len()].copy_from_slice(interp_bytes);
    }

    // --- `.gnu.hash`, `.dynsym`, `.dynstr`, `.dynamic` ---
    if is_dyn {
        // `.gnu.hash`
        let gh = &mut out[gnu_hash_off as usize..gnu_hash_off as usize + gnu_hash_size];
        let bloom_shift = 6u32;
        gh[0..4].copy_from_slice(&gnu_nbuckets.to_le_bytes());
        gh[4..8].copy_from_slice(&symoffset.to_le_bytes());
        gh[8..12].copy_from_slice(&1u32.to_le_bytes()); // bloom_size = 1
        gh[12..16].copy_from_slice(&bloom_shift.to_le_bytes());
        let mut bloom = 0u64;
        let buckets_base = 24usize;
        let chain_base = buckets_base + 4 * gnu_nbuckets as usize;
        for (i, &(bucket, h, _, _)) in export_entries.iter().enumerate() {
            bloom |= 1u64 << (h % 64);
            bloom |= 1u64 << ((h >> bloom_shift) % 64);
            let sym_idx = symoffset + i as u32;
            let bo = buckets_base + 4 * bucket as usize;
            if u32::from_le_bytes(gh[bo..bo + 4].try_into().unwrap()) == 0 {
                gh[bo..bo + 4].copy_from_slice(&sym_idx.to_le_bytes());
            }
            let is_last = export_entries.get(i + 1).is_none_or(|next| next.0 != bucket);
            let ch = (h & !1) | u32::from(is_last);
            let co = chain_base + 4 * i;
            gh[co..co + 4].copy_from_slice(&ch.to_le_bytes());
        }
        gh[16..24].copy_from_slice(&bloom.to_le_bytes());

        // `.dynsym`: [0] STN_UNDEF, [1..symoffset] UND imports, [symoffset..] defined exports
        let weak: FxSet<u32> = m
            .weak_imports
            .iter()
            .filter(|&n| !linked.dyn_imports.contains(n) && !linked.got_syms.contains(n))
            .filter_map(|n| name_to_dynsym.get(n).copied())
            .collect();
        for (i, &name_off) in imp_sym_names.iter().enumerate() {
            let at = dynsym_off as usize + (i + 1) * SYM_SIZE as usize;
            let bind = if weak.contains(&(i as u32 + 1)) { STB_WEAK } else { STB_GLOBAL };
            write_sym(&mut out[at..at + SYM_SIZE as usize], name_off, bind, STT_NOTYPE, 0, 0, 0);
        }
        for (i, &(_, _, name_off, kind)) in export_entries.iter().enumerate() {
            let sym_idx = symoffset as usize + i;
            let at = dynsym_off as usize + sym_idx * SYM_SIZE as usize;
            let (stt, shndx, addr) = match kind {
                DynExport::Func(fid) => {
                    let va = code_vaddr + func_byte(fid);
                    (STT_FUNC, code_shndx(va), va)
                }
                DynExport::Data(off) => (STT_OBJECT, data_shndx as u16, data_vaddr + off as u64),
            };
            write_sym(&mut out[at..at + SYM_SIZE as usize], name_off, STB_GLOBAL, stt, shndx, addr, 0);
        }

        // `.dynstr`
        out[dynstr_off as usize..dynstr_off as usize + dynstr.bytes.len()].copy_from_slice(&dynstr.bytes);

        // `.dynamic`
        let mut d_at = dynamic_off as usize;
        let mut push_dyn = |tag: u64, val: u64| {
            write_dyn(&mut out[d_at..d_at + DYN_SIZE as usize], tag, val);
            d_at += DYN_SIZE as usize;
        };
        for &n_off in &needed_offs {
            push_dyn(DT_NEEDED, n_off as u64);
        }
        if soname_off != 0 {
            push_dyn(DT_SONAME, soname_off as u64);
        }
        push_dyn(DT_GNU_HASH, base_vaddr + gnu_hash_off);
        push_dyn(DT_STRTAB, base_vaddr + dynstr_off);
        push_dyn(DT_SYMTAB, base_vaddr + dynsym_off);
        push_dyn(DT_STRSZ, dynstr_size as u64);
        push_dyn(DT_SYMENT, SYM_SIZE);
        if has_init_array {
            push_dyn(DT_INIT_ARRAY, data_vaddr + init_array_at);
            push_dyn(DT_INIT_ARRAYSZ, fini_array_at - init_array_at);
        }
        if n_fini > 0 {
            push_dyn(DT_FINI_ARRAY, data_vaddr + fini_array_at);
            push_dyn(DT_FINI_ARRAYSZ, 8 * n_fini as u64);
        }
        if n_relas > 0 {
            push_dyn(DT_RELA, base_vaddr + rela_off);
            push_dyn(DT_RELASZ, rela_size as u64);
            push_dyn(DT_RELAENT, RELA_SIZE);
        }
        if n_relative > 0 {
            push_dyn(DT_RELACOUNT, n_relative as u64);
        }
        if !is_shared {
            push_dyn(DT_FLAGS_1, DF_1_PIE);
        }
        push_dyn(DT_NULL, 0);
        debug_assert_eq!(d_at, dynamic_off as usize + dynamic_size);
    }

    // --- `.rodata`, `.data`, `.tdata`, plus linked `.a`/`.o` sections ---
    par_copy_bytes(&mut out[rodata_off as usize..rodata_off as usize + m.rodata.len()], &m.rodata);
    par_copy_bytes(&mut out[data_off as usize..data_off as usize + m.data.len()], &m.data);
    if !m.tdata.is_empty() {
        par_copy_bytes(&mut out[tdata_off as usize..tdata_off as usize + m.tdata.len()], &m.tdata);
    }
    // (The end's functions run in reverse: first those without a number, then what drops a library's handlers.)
    let mut loader_fns: Vec<u64> = Vec::with_capacity(n_init + n_fini);
    let finalize = dso_calls[DSO_FINALIZE].then(|| dso_call_vaddr(DSO_FINALIZE));
    let linked_data_relatives = if has_linked {
        if !linked.rodata.is_empty() {
            out[ext_rodata_off as usize..ext_rodata_off as usize + linked.rodata.len()].copy_from_slice(&linked.rodata);
        }
        if !linked.text.is_empty() {
            out[ext_text_off as usize..ext_text_off as usize + linked.text.len()].copy_from_slice(&linked.text);
        }
        if !linked.data.is_empty() {
            out[ext_data_off as usize..ext_data_off as usize + linked.data.len()].copy_from_slice(&linked.data);
        }
        let mut concorde_syms: FxMap<String, u64> = FxMap::default();
        for &(name, kind) in &live_exports {
            let va = match kind {
                DynExport::Func(fid) => code_vaddr + func_byte(fid),
                DynExport::Data(off) => data_vaddr + off as u64,
            };
            concorde_syms.insert(name.to_string(), va);
        }
        if !is_shared && (m.entry_func as usize) < m.n_funcs {
            concorde_syms.entry("main".to_string()).or_insert(main_vaddr);
        }
        if need_dso_handle {
            concorde_syms.entry("__dso_handle".to_string()).or_insert(dso_handle_vaddr);
        }
        for k in (0..DSO_CALLS.len()).filter(|&k| dso_calls[k] && k != DSO_FINALIZE) {
            concorde_syms.entry(DSO_CALLS[k].name.to_string()).or_insert(dso_call_vaddr(k));
        }
        if need_musl_unwind_stubs {
            for name in &musl_unwind_linked_syms {
                concorde_syms
                    .entry(name.clone())
                    .or_insert(unwind_stubs_vaddr + musl_unwind_stub_off(name));
            }
        }
        let lay = LinkLayout {
            text_vaddr: ext_text_vaddr,
            rodata_vaddr: ext_rodata_vaddr,
            data_vaddr: ext_data_vaddr,
            bss_vaddr,
            got_vaddr,
            is_dyn,
            concorde_syms: &concorde_syms,
            got_slot_of: &got_slot_of,
        };
        let (init, mut fini) = linked.loader_fns(&lay).map_err(CompileError::Other)?;
        let numbered = linked.n_numbered_fini();
        fini.splice(numbered..numbered, finalize);
        loader_fns.extend(init.into_iter().chain(fini));
        let mut ext_text_buf = out[ext_text_off as usize..ext_text_off as usize + linked.text.len()].to_vec();
        let mut ext_rodata_buf = out[ext_rodata_off as usize..ext_rodata_off as usize + linked.rodata.len()].to_vec();
        let mut ext_data_buf = out[ext_data_off as usize..ext_data_off as usize + linked.data.len()].to_vec();
        let rels = linked
            .apply_relocs(&lay, &mut ext_text_buf, &mut ext_rodata_buf, &mut ext_data_buf)
            .map_err(CompileError::Other)?;
        if !ext_text_buf.is_empty() {
            out[ext_text_off as usize..ext_text_off as usize + ext_text_buf.len()].copy_from_slice(&ext_text_buf);
        }
        if !ext_rodata_buf.is_empty() {
            out[ext_rodata_off as usize..ext_rodata_off as usize + ext_rodata_buf.len()].copy_from_slice(&ext_rodata_buf);
        }
        if !ext_data_buf.is_empty() {
            out[ext_data_off as usize..ext_data_off as usize + ext_data_buf.len()].copy_from_slice(&ext_data_buf);
        }
        rels
    } else {
        loader_fns.extend(finalize);
        Vec::new()
    };

    // --- Relocations (`.rela.dyn` for PIE/SO/static-PIE, direct static patching for `BareMetal`) ---
    let resolve_target = |r: &Reloc| -> u64 {
        let base = match r.target {
            RelocTarget::Func(f) => code_vaddr + func_byte(f.0),
            RelocTarget::Rodata(o) => rodata_vaddr + o as u64,
            RelocTarget::Data(o) => data_vaddr + o as u64,
        };
        base + r.addend as u64
    };
    let mut r_at = rela_off as usize;
    let push_rela = |out: &mut [u8], r_at: &mut usize, off: u64, sym: u32, rtype: u64, addend: i64| {
        if is_dyn {
            write_rela(&mut out[*r_at..*r_at + RELA_SIZE as usize], off, sym, rtype, addend);
            *r_at += RELA_SIZE as usize;
        }
    };
    let rel_relative = cfg.arch.rel_relative();
    let mut relative_relas: Vec<(u64, i64)> = if is_dyn { Vec::with_capacity(n_relative) } else { Vec::new() };
    for (relocs, base_file, base_va) in [(&data_relocs, data_off, data_vaddr), (&tdata_relocs, tdata_off, tdata_vaddr)] {
        for r in relocs {
            let target = resolve_target(r);
            let sf = base_file as usize + r.at as usize;
            out[sf..sf + 8].copy_from_slice(&target.to_le_bytes());
            if is_dyn {
                relative_relas.push((base_va + r.at as u64, target as i64));
            }
        }
    }
    if is_dyn {
        for &(slot_vaddr, target) in &linked_data_relatives {
            relative_relas.push((slot_vaddr, target as i64));
        }
    }
    for (i, &target) in loader_fns.iter().enumerate() {
        let at = lists_at + 8 * i as u64;
        let sf = (data_off + at) as usize;
        out[sf..sf + 8].copy_from_slice(&target.to_le_bytes());
        if is_dyn {
            relative_relas.push((data_vaddr + at, target as i64));
        }
    }
    if need_dso_handle {
        let sf = data_off as usize + dso_handle_off as usize;
        out[sf..sf + 8].copy_from_slice(&dso_handle_vaddr.to_le_bytes());
        if is_dyn {
            relative_relas.push((dso_handle_vaddr, dso_handle_vaddr as i64));
        }
    }
    // O(1) export lookup table for statically-resolved GOT slots (`got_static`).
    let live_export_map: FxMap<&str, DynExport> = if got_static.is_empty() {
        FxMap::default()
    } else {
        live_exports.iter().copied().collect()
    };
    // Populate statically-resolved GOT slots (`elf_link`, Concorde exports, `__dso_handle`, musl `_Unwind_*`)
    // and emit `R_*_RELATIVE` in `ET_DYN`.
    for (slot, name) in &got_static {
        let target = linked
            .symbol_vaddr(name, ext_text_vaddr, ext_rodata_vaddr, ext_data_vaddr, bss_vaddr)
            .or_else(|| {
                if need_dso_handle && name == "__dso_handle" {
                    Some(dso_handle_vaddr)
                } else if need_musl_unwind_stubs && name.starts_with("_Unwind_") {
                    Some(unwind_stubs_vaddr + musl_unwind_stub_off(name))
                } else if let Some(k) = dso_call(name) {
                    Some(dso_call_vaddr(k))
                } else {
                    live_export_map.get(name.as_str()).map(|&kind| match kind {
                        DynExport::Func(fid) => code_vaddr + func_byte(fid),
                        DynExport::Data(off) => data_vaddr + off as u64,
                    })
                }
            })
            .ok_or_else(|| CompileError::Other(format!("elf_link: static GOT target `{name}` vanished")))?;
        let gf = got_off as usize + 8 * *slot;
        out[gf..gf + 8].copy_from_slice(&target.to_le_bytes());
        if is_dyn {
            relative_relas.push((got_vaddr + 8 * *slot as u64, target as i64));
        }
    }
    if is_dyn {
        // Sort `R_*_RELATIVE` entries by ascending `r_offset` for sequential cache-line streaming in `ld.so` / `musl`!
        relative_relas.sort_unstable_by_key(|&(off, _)| off);
        for (off, addend) in relative_relas {
            push_rela(out, &mut r_at, off, 0, rel_relative, addend);
        }
        for (slot, &sym_idx) in got_dynsym.iter().enumerate() {
            if sym_idx != 0 {
                push_rela(out, &mut r_at, got_vaddr + 8 * slot as u64, sym_idx, cfg.arch.rel_glob_dat(), 0);
            }
        }
        let rel_tlsdesc = cfg.arch.rel_tlsdesc();
        for &(slot, tls_off) in &tlsdesc_entries {
            push_rela(out, &mut r_at, got_vaddr + 8 * slot as u64, 0, rel_tlsdesc, tls_off as i64);
        }
        debug_assert_eq!(r_at, rela_off as usize + rela_size);
    }

    // --- `.gcc_except_table` (patch LSDA ULEB128 offsets on stencil path; native path is pre-resolved) ---
    if !gcc_except_tab.is_empty() {
        if !use_native {
            patch_lsda_offsets(&mut gcc_except_tab, &lsda_recs, op_byte);
        }
        out[gcc_except_off as usize..gcc_except_off as usize + gcc_except_tab.len()].copy_from_slice(&gcc_except_tab);
    }

    // --- `.eh_frame` & `.eh_frame_hdr` ---
    if eh_frame_size > 0 {
        if use_native {
            write_eh_frame_section_cfi(
                &mut out[eh_frame_off as usize..eh_frame_off as usize + eh_frame_size],
                &cie_bytes,
                cie1_off,
                pers_field_off,
                m.personality.map(|(f, _)| code_vaddr + func_byte(f.0)),
                eh_frame_vaddr,
                gcc_except_vaddr,
                &fde_offs,
                native_eh
                    .iter()
                    .map(|(b_off, b_len, cfi, lsda_off, _)| (code_vaddr + *b_off, *b_len, cfi.as_slice(), *lsda_off)),
            );
        } else {
            write_eh_frame_section(
                &mut out[eh_frame_off as usize..eh_frame_off as usize + eh_frame_size],
                &cie_bytes,
                cie1_off,
                pers_field_off,
                m.personality.map(|(f, _)| code_vaddr + func_byte(f.0)),
                eh_frame_vaddr,
                gcc_except_vaddr,
                &fde_offs,
                live_fns.iter().enumerate().map(|(i, lf)| {
                    let (va, len) = live_fn_bounds(i);
                    (va, len, lf.prologue, lf.lsda_off)
                }),
                is_x86,
            );
        }
    }
    if eh_frame_hdr_size > 0 {
        let hdr = &mut out[eh_frame_hdr_off as usize..eh_frame_hdr_off as usize + eh_frame_hdr_size];
        hdr[0] = 1; // version
        hdr[1] = 0x1B; // eh_frame_ptr_enc: pcrel | sdata4
        hdr[2] = 0x03; // fde_count_enc: udata4
        hdr[3] = 0x3B; // table_enc: datarel | sdata4
        let eh_rel = (eh_frame_vaddr as i64 - (eh_frame_hdr_vaddr as i64 + 4)) as i32;
        hdr[4..8].copy_from_slice(&eh_rel.to_le_bytes());
        hdr[8..12].copy_from_slice(&(eh_count as u32).to_le_bytes());
        for (idx, &fde_off) in fde_offs.iter().enumerate() {
            let (fn_vaddr, _) = live_fn_bounds(idx);
            let fde_vaddr = eh_frame_vaddr + fde_off as u64;
            let loc_rel = (fn_vaddr as i64 - eh_frame_hdr_vaddr as i64) as i32;
            let fde_rel = (fde_vaddr as i64 - eh_frame_hdr_vaddr as i64) as i32;
            let at = 12 + 8 * idx;
            hdr[at..at + 4].copy_from_slice(&loc_rel.to_le_bytes());
            hdr[at + 4..at + 8].copy_from_slice(&fde_rel.to_le_bytes());
        }
    }

    // --- `.symtab` + `.strtab` ---
    if !cfg.strip_syms {
        let mut s_idx = 1usize; // [0] is STN_UNDEF
        if local_syms.len() >= 4096 {
            let sym_base = out.as_mut_ptr() as usize + symtab_off as usize;
            let live_fn_vaddrs: Vec<(u64, u64)> = (0..eh_count).map(live_fn_bounds).collect();
            par_chunks(pool, local_syms.len(), 2048, &|lo, hi| {
                for i in lo..hi {
                    let (name_off, fn_idx) = local_syms[i];
                    let (addr, sz) = live_fn_vaddrs[fn_idx];
                    // SAFETY: disjoint 24-byte slot inside `.symtab`.
                    let slot = unsafe {
                        std::slice::from_raw_parts_mut((sym_base as *mut u8).add((1 + i) * SYM_SIZE as usize), 24)
                    };
                    write_sym(slot, name_off, STB_LOCAL, STT_FUNC, code_shndx(addr), addr, sz);
                }
            });
            s_idx += local_syms.len();
        } else {
            for &(name_off, fn_idx) in &local_syms {
                let (addr, sz) = live_fn_bounds(fn_idx);
                let at = symtab_off as usize + s_idx * SYM_SIZE as usize;
                write_sym(&mut out[at..at + SYM_SIZE as usize], name_off, STB_LOCAL, STT_FUNC, code_shndx(addr), addr, sz);
                s_idx += 1;
            }
        }
        for &(name_off, addr, sz) in &global_syms {
            let at = symtab_off as usize + s_idx * SYM_SIZE as usize;
            write_sym(&mut out[at..at + SYM_SIZE as usize], name_off, STB_GLOBAL, STT_FUNC, text_shndx as u16, addr, sz);
            s_idx += 1;
        }
        for &(name_off, kind) in &sym_exports {
            let (stt, shndx, addr) = match kind {
                DynExport::Func(fid) => {
                    let va = code_vaddr + func_byte(fid);
                    (STT_FUNC, code_shndx(va), va)
                }
                DynExport::Data(off) => (STT_OBJECT, data_shndx as u16, data_vaddr + off as u64),
            };
            let at = symtab_off as usize + s_idx * SYM_SIZE as usize;
            write_sym(&mut out[at..at + SYM_SIZE as usize], name_off, STB_GLOBAL, stt, shndx, addr, 0);
            s_idx += 1;
        }
        debug_assert_eq!(s_idx, n_symtab);
        out[strtab_off as usize..strtab_off as usize + strtab.bytes.len()].copy_from_slice(&strtab.bytes);
    }

    // --- `.shstrtab` & `Shdr[]` ---
    out[shstrtab_off as usize..shstrtab_off as usize + shstrtab.bytes.len()].copy_from_slice(&shstrtab.bytes);
    for (i, sh) in shdrs.iter().enumerate() {
        let at = shdr_off as usize + i * SHDR_SIZE as usize;
        sh.write(&mut out[at..at + SHDR_SIZE as usize]);
    }
    tm.layout_image_ms = t_lay.elapsed().as_secs_f64() * 1e3;

    tm.file_bytes = file_size;
    tm.text_bytes = text_size as usize;
    let t_wr = Instant::now();
    let ret = match out_path {
        Some(p) => {
            write_file(pool, p, out).map_err(CompileError::Other)?;
            None
        }
        None => Some(out.to_vec()),
    };
    tm.write_ms = t_wr.elapsed().as_secs_f64() * 1e3;
    tm.total_ms = t_all.elapsed().as_secs_f64() * 1e3;
    drop(tls_guard);
    Ok((ret, tm))
}

