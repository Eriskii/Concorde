// Stage 6: the import fixpoint. One thread per import and round; results are written in place (relaxed atomics),
// which is safe because a lookup only acts on determined facts (see lookup.metal). Rounds are unrolled by the host;
// a lenient final pass resolves what is still blocked (cycles of invalid programs), resumable across command buffers.

// Looks the first segment of a single-segment path or import up in the scope of module m.
__attribute__((always_inline)) inline Look first_seg_lookup(
    thread const Tab& t, uint m, uint cr, bool is2015, uint ns, uint name, uint ignore_gp, uint3 own, thread RFuel& ovf
) {
    if (is2015) {
        uint root = t.croot[cr];
        Look r = look_in(t, root, ns, name, ignore_gp, own, root, ovf);
        if (r.status == LK_ABSENT && ns == NS_TYPE) {
            uint c2 = ext_find(t, cr, name, ovf);
            if (c2 != NONE) return look_make(LK_FOUND, res_make(RC_DEF, t.croot_def[c2]), PUBLIC, 0u);
        }
        return r;
    }
    return lex_lookup(t, m, cr, ns, name, ignore_gp, own, ovf);
}

// Whether an import changed something, and the thread's fuel after it (`process_import_ool`).
struct ImportF { bool changed; RFuel f; };

inline ImportF importf(bool changed, RFuel f) {
    ImportF r; r.changed = changed; r.f = f; return r;
}

// Runs one import as far as the facts allow, on the thread's fuel. Returns true if something changed. `lenient`:
// undetermined lookups count as absent (final pass only).
__attribute__((noinline)) ImportF process_import_ool(
    thread const Tab& t, device const uint4* imp0, device const uint4* imp1, device const uint* segw,
    device atomic_uint* istate, device const uint* epos, device const uint* gp_of_imp, device atomic_uint* status,
    uint ik, bool lenient, RFuel ovf
) {
    uint4 i0 = imp0[ik];
    uint4 i1 = imp1[ik];
    uint fl = i0.x, m = i0.y, name = i0.w;
    uint off = i1.x, nseg = i1.y, ebase = i1.z, cr = i1.w;
    bool glob = (fl & IMP_GLOB) != 0u;
    bool is2015 = (fl & IMP_EDITION_2015) != 0u;
    // `use crate as name;`, `use super as name;` (`pub use crate as properties;` in icu's baked data): the whole path
    // names a module.
    uint lw = (glob || nseg == 0u) ? 0u : segw[off + nseg - 1u];
    bool modpath = !glob && nseg > 0u
        && (lw == SEG_CRATE || lw == SEG_SUPER || lw == SEG_SELF_MOD || (lw & 0xFF000000u) == SEG_DOLLAR);
    uint plen = (glob || modpath) ? nseg : (nseg == 0u ? 0u : nseg - 1u);
    uint gp = (glob && (fl & IMP_PRELUDE) == 0u) ? gp_of_imp[ik] : NONE;
    uint3 own = uint3(NONE, NONE, NONE);
    if (!glob) for (uint ns = 0; ns < 3u; ns++) own[ns] = epos[ebase + ns];
    ovf.bits = 0u;
    Walk w = walk_prefix(t, segw, off, plen, m, cr, is2015, gp, own, ovf);
    if ((ovf.bits & OVF_DEPTH) != 0u) atomic_fetch_add_explicit(&status[ST_DEPTH_OVERFLOW], 1u, memory_order_relaxed);
    if ((ovf.bits & OVF_FUEL) != 0u) atomic_fetch_add_explicit(&status[ST_FUEL], 1u, memory_order_relaxed);
    ovf.bits = 0u;
    if (w.status == PW_INDET) {
        if (!lenient) return importf(false, ovf);
        w.status = PW_FAIL;
    }
    if (glob) {
        uint target = (w.status == PW_FAIL || w.cont == NONE) ? NONE : w.cont + 1u;
        if (target == NONE) atomic_fetch_add_explicit(&status[ST_UNRESOLVED], 1u, memory_order_relaxed);
        if ((fl & IMP_PRELUDE) != 0u) atomic_store_explicit(&t.cprelude[cr], target, memory_order_relaxed);
        else atomic_store_explicit(&t.gtarget[gp], target, memory_order_relaxed);
        atomic_store_explicit(&istate[ik], 1u, memory_order_relaxed);
        return importf(true, ovf);
    }
    if (nseg == 0u) {
        atomic_store_explicit(&istate[ik], 1u, memory_order_relaxed);
        return importf(true, ovf);
    }
    if (w.status == PW_FAIL) {
        for (uint ns = 0; ns < 3u; ns++) {
            if (load_u32(&t.eval[own[ns]]) == 0u) atomic_store_explicit(&t.eval[own[ns]], ABSENT, memory_order_relaxed);
        }
        atomic_fetch_add_explicit(&status[ST_UNRESOLVED], 1u, memory_order_relaxed);
        atomic_store_explicit(&istate[ik], 1u, memory_order_relaxed);
        return importf(true, ovf);
    }
    uint nm = segw[off + nseg - 1u];
    bool pending = false, found = false, changed = false;
    for (uint ns = 0; ns < 3u; ns++) {
        uint cur = load_u32(&t.eval[own[ns]]);
        if (cur != 0u) { if (cur != ABSENT) found = true; continue; }
        Look r;
        if (nm >= SEG_SPECIAL) {
            r = (modpath && ns == NS_TYPE && w.cont != NONE)
                ? look_make(LK_FOUND, res_make(RC_DEF, t.cinfo[w.cont].x), PUBLIC, 0u)
                : look_make(LK_ABSENT, 0u, 0u, 0u);
        } else if (w.cont == NONE) {
            r = first_seg_lookup(t, m, cr, is2015, ns, nm, NONE, own, ovf);
        } else {
            r = look_in(t, w.cont, ns, nm, NONE, own, m, ovf);
        }
        uint v = 0u;
        if (r.status == LK_FOUND) {
            if (w.cont == NONE || vis_accessible(t.cinfo, r.vis, m, ovf)) {
                v = r.res;
            } else {
                v = ABSENT;
                atomic_fetch_add_explicit(&status[ST_PRIVATE], 1u, memory_order_relaxed);
            }
        } else if (r.status == LK_ABSENT || lenient) {
            v = ABSENT;
        }
        if (r.flags != 0u && v != 0u) atomic_fetch_add_explicit(&status[ST_AMBIGUOUS], 1u, memory_order_relaxed);
        if (v != 0u) {
            // The binding is visible as far as both the import and the imported item are (rustc: `import`).
            if (r.status == LK_FOUND && v != ABSENT)
                atomic_store_explicit(&t.evis[own[ns]], vis_min(t.cinfo, r.vis, i0.z, ovf), memory_order_relaxed);
            atomic_store_explicit(&t.eval[own[ns]], v, memory_order_relaxed);
            changed = true;
            if (v != ABSENT) found = true;
        } else {
            pending = true;
        }
    }
    if ((ovf.bits & OVF_FUEL) != 0u) atomic_fetch_add_explicit(&status[ST_FUEL], 1u, memory_order_relaxed);
    if (!pending) {
        if (!found) atomic_fetch_add_explicit(&status[ST_UNRESOLVED], 1u, memory_order_relaxed);
        atomic_store_explicit(&istate[ik], 1u, memory_order_relaxed);
        changed = true;
    }
    return importf(changed, ovf);
}

// `process_import_ool` with the thread's fuel in and out.
__attribute__((always_inline)) inline bool process_import(
    thread const Tab& t, device const uint4* imp0, device const uint4* imp1, device const uint* segw,
    device atomic_uint* istate, device const uint* epos, device const uint* gp_of_imp, device atomic_uint* status,
    uint ik, bool lenient, thread RFuel& ovf
) {
    ImportF r = process_import_ool(t, imp0, imp1, segw, istate, epos, gp_of_imp, status, ik, lenient, ovf);
    ovf = r.f;
    return r.changed;
}

kernel void res_import_round(
    TAB_PARAMS,
    device const uint4* imp0      [[buffer(17)]],
    device const uint4* imp1      [[buffer(18)]],
    device const uint*  segw      [[buffer(19)]],
    device atomic_uint* istate    [[buffer(20)]],
    device const uint*  epos      [[buffer(21)]],
    device const uint*  gp_of_imp [[buffer(22)]],
    device atomic_uint* status    [[buffer(23)]],
    constant Params&    P         [[buffer(24)]],
    constant uint&      round     [[buffer(25)]],
    constant uint&      n         [[buffer(BUF_N)]],
    uint it [[thread_position_in_grid]]
) {
    // Part `P.part` of the dispatch (`part_range`; the threads past its share return).
    uint2 pr = part_range(n, P.part, P.parts);
    uint ik = pr.x + it;
    if (ik >= pr.y) return;
    if (load_u32(&istate[ik]) != 0u) return;
    if ((imp0[ik].x & IMP_INACTIVE) != 0u) { atomic_store_explicit(&istate[ik], 1u, memory_order_relaxed); return; }
    device atomic_uint* pool = &status[P.pool];
    RFuel ovf = rfuel(pool, RCAP(P, ROUND));
    Tab t = MAKE_TAB(P);
    if (process_import(t, imp0, imp1, segw, istate, epos, gp_of_imp, status, ik, false, ovf))
        atomic_fetch_add_explicit(&status[ST_CHANGED0 + round], 1u, memory_order_relaxed);
    if (load_u32(&istate[ik]) == 0u) atomic_fetch_add_explicit(&status[ST_PEND0 + round], 1u, memory_order_relaxed);
}

// Sequential lenient pass: what is still pending is blocked on itself (an invalid program); resolve it in index order,
// at most 64 passes over the imports, until a pass changes nothing. One thread, resumable: the pass, the next import and
// whether the pass changed something live in status words (ST_FIN_*), and the thread stops to resume in the next
// command buffer when fewer than RES_WIDE_ROUND steps of its cap are left, so one import never takes more than it may in
// a round; ST_FIN_DONE = 1 once the pass is over.
kernel void res_import_final(
    TAB_PARAMS,
    device const uint4* imp0      [[buffer(17)]],
    device const uint4* imp1      [[buffer(18)]],
    device const uint*  segw      [[buffer(19)]],
    device atomic_uint* istate    [[buffer(20)]],
    device const uint*  epos      [[buffer(21)]],
    device const uint*  gp_of_imp [[buffer(22)]],
    device atomic_uint* status    [[buffer(23)]],
    constant Params&    P         [[buffer(24)]],
    device const uint*  counts    [[buffer(26)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid != 0u) return;
    device atomic_uint* pool = &status[P.pool];
    if (!fuel_alive(pool) || load_u32(&status[ST_FIN_DONE]) != 0u) return;
    RFuel ovf = rfuel(pool, RES_CAP_FINAL);
    Tab t = MAKE_TAB(P);
    uint n = counts[SLOT_IMPORTS];
    uint pass = load_u32(&status[ST_FIN_PASS]);
    uint ik = load_u32(&status[ST_FIN_NEXT]);
    bool any = load_u32(&status[ST_FIN_ANY]) != 0u;
    bool done = false;
    while (pass < 64u) {
        if (ik >= n) {
            if (!any) { done = true; break; }
            pass++;
            ik = 0u;
            any = false;
            continue;
        }
        if (ovf.g.left + ovf.g.run < RES_WIDE_ROUND) break;   // resume in the next command buffer
        if (!rtake(ovf, false)) break;
        if (load_u32(&istate[ik]) == 0u) {
            if ((imp0[ik].x & IMP_INACTIVE) != 0u) atomic_store_explicit(&istate[ik], 1u, memory_order_relaxed);
            else any |= process_import(t, imp0, imp1, segw, istate, epos, gp_of_imp, status, ik, true, ovf);
        }
        ik++;
    }
    if (pass >= 64u) done = true;
    atomic_store_explicit(&status[ST_FIN_PASS], pass, memory_order_relaxed);
    atomic_store_explicit(&status[ST_FIN_NEXT], ik, memory_order_relaxed);
    atomic_store_explicit(&status[ST_FIN_ANY], any ? 1u : 0u, memory_order_relaxed);
    if (done) atomic_store_explicit(&status[ST_FIN_DONE], 1u, memory_order_relaxed);
}

// Synthetic prelude imports and the initial prelude state of every crate.
kernel void res_prelude_init(
    device const uint*  croot      [[buffer(0)]],
    device const uint4* synth      [[buffer(1)]],   // per crate: (flags, nseg, 0, 0), static
    device const uint4* crates     [[buffer(2)]],
    device atomic_uint* explicit_pre [[buffer(3)]],
    device uint4*       imp0       [[buffer(4)]],
    device uint4*       imp1       [[buffer(5)]],
    device atomic_uint* cprelude   [[buffer(6)]],
    constant Params&    P          [[buffer(7)]],
    uint c [[thread_position_in_grid]]
) {
    if (c >= P.n_crates) return;
    uint4 s = synth[c];
    bool has_explicit = atomic_load_explicit(&explicit_pre[c], memory_order_relaxed) != 0u;
    uint flags = s.x | IMP_GLOB | IMP_PRELUDE;
    if (has_explicit) flags |= IMP_INACTIVE;
    imp0[c] = uint4(flags, croot[c], PUBLIC, NONE);
    imp1[c] = uint4(c * 4u, s.y, NONE, c);
    bool none = (s.x & IMP_INACTIVE) != 0u && !has_explicit;
    atomic_store_explicit(&cprelude[c], none ? NONE : 0u, memory_order_relaxed);
}
