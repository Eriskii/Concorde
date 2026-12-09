// The goal table and the per-round plumbing (see solve_common.metal for the contract).
//
// Child requests of one round are written sparsely by the steps (`R_SLOTS` per active index), gathered densely by a
// scan, and inserted exactly like the interner does it: every request claims a slot with `atomic_min` of its dense
// position, the owner of a new slot gets the id `n_goals + rank`, so goal ids depend only on the deterministic order
// of the requests, never on timing.
// ctl: [0] n_goals, [1] n_active, [2] status bits, [3] requests this round, [8] steps (sum of active counts),
//      [9] requests, [10] requests that hit an existing goal, [11] goals created, [12] rounds, [13] not done,
//      [14] state changes this round.

kernel void sv_tab_init(
    device uint* gtab [[buffer(0)]],
    device uint* gmin [[buffer(1)]],
    constant SP& sp   [[buffer(2)]],
    uint i [[thread_position_in_grid]]
) {
    if (i <= sp.tab_mask) { gtab[i] = EMPTY_REF; gmin[i] = EMPTY_REF; }
}

kernel void sv_active_flag(
    device const uint* gst [[buffer(0)]],
    device uint* flags     [[buffer(1)]],
    constant uint& n       [[buffer(2)]],
    uint g [[thread_position_in_grid]]
) {
    if (g >= n) return;
    flags[g] = (gst[g] != ST_DONE) ? 1u : 0u;
}

kernel void sv_round_init(
    device const uint* act  [[buffer(0)]],
    device const uint* gst  [[buffer(1)]],
    device uint* gst2       [[buffer(2)]],
    device uint* nreq       [[buffer(3)]],
    device uint2* lreq      [[buffer(4)]],
    device uint4* treq      [[buffer(5)]],
    device uint* mode       [[buffer(6)]],
    device atomic_uint* ctl [[buffer(7)]],
    constant uint& n        [[buffer(8)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= n) return;
    uint g = act[i];
    gst2[g] = gst[g];
    nreq[i] = 0u;
    lreq[i] = uint2(0u, NO_REQ);
    treq[i] = uint4(0u, 0u, 0u, 0u);
    mode[i] = 0u;
    if (i == 0u) atomic_fetch_add_explicit(&ctl[12], 1u, memory_order_relaxed);
    atomic_fetch_add_explicit(&ctl[8], 1u, memory_order_relaxed);
}

kernel void sv_gather(
    device const uint* nreq [[buffer(0)]],
    device const uint* roff [[buffer(1)]],
    device const uint4* rq  [[buffer(2)]],
    device uint4* dreq      [[buffer(3)]],
    constant uint& n        [[buffer(4)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= n) return;
    uint c = nreq[i], o = roff[i];
    for (uint j = 0u; j < c; j++) dreq[o + j] = rq[i * R_SLOTS + j];
}

kernel void sv_ginsert(
    device const uint4* dreq  [[buffer(0)]],
    device uint* rslot        [[buffer(1)]],
    device const uint4* gk    [[buffer(2)]],
    device atomic_uint* gtab  [[buffer(3)]],
    device atomic_uint* gmin  [[buffer(4)]],
    device atomic_uint* ctl   [[buffer(5)]],
    constant SP& sp           [[buffer(6)]],
    constant uint& n          [[buffer(7)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= n) return;
    uint4 r = dreq[i];
    rslot[i] = EMPTY_REF;
    if (r.x == 0u) return;
    uint s = hash_key(r) & sp.tab_mask;
    uint spin = 0u;
    for (uint probe = 0u; probe < 256u; probe++) {
        uint cur = atomic_load_explicit(&gtab[s], memory_order_relaxed);
        if (cur == EMPTY_REF) {
            uint expected = EMPTY_REF;
            if (atomic_compare_exchange_weak_explicit(&gtab[s], &expected, NEWBIT | i, memory_order_relaxed, memory_order_relaxed)) {
                cur = NEWBIT | i;
            } else if (expected == EMPTY_REF) {
                if (++spin > 16u) break;  // spurious CAS failures are bounded: report below
                probe--;
                continue;
            } else {
                cur = expected;
            }
        }
        uint4 c = ((cur & NEWBIT) != 0u) ? dreq[cur & ~NEWBIT] : gk[cur];
        if (c.x == r.x && c.y == r.y && c.z == r.z && c.w == r.w) {
            rslot[i] = s;
            if ((cur & NEWBIT) != 0u) atomic_fetch_min_explicit(&gmin[s], i, memory_order_relaxed);
            else atomic_fetch_add_explicit(&ctl[10], 1u, memory_order_relaxed);
            return;
        }
        s = (s + 1u) & sp.tab_mask;
    }
    atomic_fetch_or_explicit(&ctl[2], CTL_PROBE, memory_order_relaxed);
}

kernel void sv_gflag(
    device const uint* rslot [[buffer(0)]],
    device const uint* gtab  [[buffer(1)]],
    device const uint* gmin  [[buffer(2)]],
    device uint* flags       [[buffer(3)]],
    constant uint& n         [[buffer(4)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= n) return;
    uint s = rslot[i];
    flags[i] = (s != EMPTY_REF && (gtab[s] & NEWBIT) != 0u && gmin[s] == i) ? 1u : 0u;
}

kernel void sv_gassign(
    device const uint4* dreq [[buffer(0)]],
    device const uint* rslot [[buffer(1)]],
    device const uint* flags [[buffer(2)]],
    device const uint* offs  [[buffer(3)]],
    device uint* gtab        [[buffer(4)]],
    device uint4* gk         [[buffer(5)]],
    device uint* gst         [[buffer(6)]],
    device uint4* gres       [[buffer(7)]],
    device uint4* gaux       [[buffer(8)]],
    device atomic_uint* ctl  [[buffer(9)]],
    constant SP& sp          [[buffer(10)]],
    constant uint& n         [[buffer(11)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= n || flags[i] == 0u) return;
    uint id = atomic_load_explicit(&ctl[0], memory_order_relaxed) + offs[i];
    if (id >= sp.goal_cap) return;
    gk[id] = dreq[i];
    gst[id] = ST_NEW;
    gres[id] = uint4(0u, 0u, 0u, 0u);
    gaux[id] = uint4(0u, 0u, 0u, 0u);
    gtab[rslot[i]] = id;
}

kernel void sv_gcommit(
    device uint* ctl         [[buffer(0)]],
    device const uint* total [[buffer(1)]],
    constant SP& sp          [[buffer(2)]],
    uint i [[thread_position_in_grid]]
) {
    if (i != 0u) return;
    uint next = ctl[0] + total[0];
    ctl[11] += total[0];
    ctl[14] += total[0];
    if (next > sp.goal_cap) { ctl[2] |= CTL_GOALS_FULL; next = sp.goal_cap; }
    ctl[0] = next;
}

// External submissions: the goal id of every request.
kernel void sv_gresolve(
    device const uint* rslot [[buffer(0)]],
    device const uint* gtab  [[buffer(1)]],
    device uint* gids        [[buffer(2)]],
    constant uint& n         [[buffer(3)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= n) return;
    uint s = rslot[i];
    gids[i] = (s == EMPTY_REF) ? NONE : gtab[s];
}

// Total requests of the round (the scan total) for the statistics.
kernel void sv_count_reqs(
    device uint* ctl         [[buffer(0)]],
    device const uint* total [[buffer(1)]],
    uint i [[thread_position_in_grid]]
) {
    if (i != 0u) return;
    ctl[3] = total[0];
    ctl[9] += total[0];
}

// Patches list ids into the type templates.
kernel void sv_mid(
    device const uint* mode  [[buffer(0)]],
    device const uint* lres  [[buffer(1)]],
    device uint4* treq       [[buffer(2)]],
    constant uint& n         [[buffer(3)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= n) return;
    uint m = mode[i];
    if ((m & M_TYPE) == 0u) return;
    uint4 t = treq[i];
    if ((m & M_PATCH_A) != 0u) t.y = lres[i];
    if ((m & M_PATCH_B) != 0u) t.z = lres[i];
    treq[i] = t;
}

// Writes the interned value into the goal's result word.
kernel void sv_fin(
    device const uint* act   [[buffer(0)]],
    device const uint* mode  [[buffer(1)]],
    device const uint* lres  [[buffer(2)]],
    device const uint* tres  [[buffer(3)]],
    device uint4* gres       [[buffer(4)]],
    constant uint& n         [[buffer(5)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= n) return;
    uint m = mode[i];
    if ((m & (M_LIST | M_TYPE)) == 0u) return;
    uint v = ((m & M_TYPE) != 0u) ? tres[i] : lres[i];
    device uint* r = (device uint*)&gres[act[i]];
    r[(m >> 8) & 3u] = v;
}

// Publishes the new states and counts.
kernel void sv_commit(
    device const uint* act  [[buffer(0)]],
    device uint* gst        [[buffer(1)]],
    device const uint* gst2 [[buffer(2)]],
    device atomic_uint* ctl [[buffer(3)]],
    constant uint& n        [[buffer(4)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= n) return;
    uint g = act[i];
    uint s = gst2[g];
    if (s != gst[g]) atomic_fetch_add_explicit(&ctl[14], 1u, memory_order_relaxed);
    gst[g] = s;
}

kernel void sv_ctl_zero(
    device uint* ctl [[buffer(0)]],
    uint i [[thread_position_in_grid]]
) {
    if (i != 0u) return;
    ctl[14] = 0u;
}

// Goals still not done after the last round become cycle errors (no progress is possible).
kernel void sv_cycle(
    device uint* gst        [[buffer(0)]],
    device uint4* gres      [[buffer(1)]],
    constant uint& n        [[buffer(2)]],
    uint g [[thread_position_in_grid]]
) {
    if (g >= n || gst[g] == ST_DONE) return;
    gres[g] = uint4(RS_ERR | (WHY_CYCLE << RF_WHY_SHIFT), 0u, 0u, 0u);
    gst[g] = ST_DONE;
}
