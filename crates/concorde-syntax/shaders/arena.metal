// Unit queue planning, relocation of the node pool into the pre-order arena, and the body table.

// Level 0 = files.
kernel void syn_init_units(
    device const uint*  file_tok [[buffer(0)]],
    device uint4*       uq       [[buffer(1)]],
    device atomic_uint* ctl      [[buffer(2)]],
    device uint*        lvl      [[buffer(3)]],
    device const uint*  file_err [[buffer(4)]],
    constant uint&      n_files  [[buffer(5)]],
    uint f [[thread_position_in_grid]]
) {
    // Files with delimiter errors are not parsed (their token trees are unusable): empty unit.
    if (f < n_files) uq[f] = uint4(file_tok[f], file_err[f] == NONE ? file_tok[f + 1] : file_tok[f], NONE, ENTRY_FILE);
    if (f == 0) {
        atomic_store_explicit(&ctl[CTL_QTAIL], n_files, memory_order_relaxed);
        atomic_store_explicit(&ctl[CTL_OVERFLOW], 0u, memory_order_relaxed);
        atomic_store_explicit(&ctl[CTL_FUEL], 0u, memory_order_relaxed);
        lvl[0] = 0;
    }
}

// Level 0 of a body pass: the selected body table entries (`sel[i]` = table index, or all of them when `sel` is
// null) become the first units.
kernel void syn_body_queue(
    device const uint4* units    [[buffer(0)]],
    device const uint*  sel      [[buffer(1)]],
    device uint4*       uq       [[buffer(2)]],
    device atomic_uint* ctl      [[buffer(3)]],
    device uint*        lvl      [[buffer(4)]],
    constant uint2&     p        [[buffer(5)]],   // (count, use_sel)
    uint i [[thread_position_in_grid]]
) {
    if (i < p.x) uq[i] = units[p.y != 0u ? sel[i] : i];
    if (i == 0) {
        atomic_store_explicit(&ctl[CTL_QTAIL], p.x, memory_order_relaxed);
        atomic_store_explicit(&ctl[CTL_OVERFLOW], 0u, memory_order_relaxed);
        atomic_store_explicit(&ctl[CTL_FUEL], 0u, memory_order_relaxed);
        lvl[0] = 0;
    }
}

// Level 0 of a fragment pass (deep.rs), straight from the token trees in the same batch: unit `f` from its first token
// to its end at entry `entries[f]`; a unit whose delimiters do not match is left empty, like a file of a header pass.
kernel void syn_frag_seeds(
    device const uint*  file_tok [[buffer(0)]],
    device const uint*  file_err [[buffer(1)]],
    device const uint*  entries  [[buffer(2)]],
    device uint4*       uq       [[buffer(3)]],
    device atomic_uint* ctl      [[buffer(4)]],
    device uint*        lvl      [[buffer(5)]],
    constant uint&      n_files  [[buffer(6)]],
    uint f [[thread_position_in_grid]]
) {
    if (f < n_files) uq[f] = uint4(file_tok[f], file_err[f] == NONE ? file_tok[f + 1] : file_tok[f], NONE, entries[f]);
    if (f == 0) {
        atomic_store_explicit(&ctl[CTL_QTAIL], n_files, memory_order_relaxed);
        atomic_store_explicit(&ctl[CTL_OVERFLOW], 0u, memory_order_relaxed);
        lvl[0] = 0;
    }
}

// Closes level `level - 1`: level `level` runs over everything queued since.
kernel void syn_parse_plan(
    device uint*        lvl   [[buffer(0)]],
    device atomic_uint* ctl   [[buffer(1)]],
    device uint*        args  [[buffer(2)]],
    constant uint2&     p     [[buffer(3)]]   // (level, unit_cap)
) {
    uint end = min(atomic_load_explicit(&ctl[CTL_QTAIL], memory_order_relaxed), p.y);
    // The path budget (docs/GPU-SAFETY.md): the longest unit of the level before is added to what the command buffer's
    // levels have taken in a row; the units of the next level may take only what is left (`syn_parse`).
    uint lvl_max = atomic_exchange_explicit(&ctl[CTL_LVLMAX], 0u, memory_order_relaxed);
    atomic_fetch_add_explicit(&ctl[CTL_PATH], min(lvl_max, PATH_MAX), memory_order_relaxed);
    uint start = lvl[p.x];
    lvl[p.x + 1] = end;
    args[3 * p.x] = (end - start + PARSE_TG - 1u) / PARSE_TG;
    args[3 * p.x + 1] = 1; args[3 * p.x + 2] = 1;
}

// Starts the fuel of the next command buffer of a deep batch (`deep.rs`): keeps what the buffer before took of its path
// budget and pool (`ctl[CTL_USED0 + 2k]`, `ctl[CTL_USED0 + 2k + 1]`, k = p.z, for `check_fuel`), then gives this one
// its pool (p.x) unless the one before emptied it (a drained pool stays drained) and a fresh path budget (p.y).
kernel void syn_fuel_arm(
    device atomic_uint* ctl [[buffer(0)]],
    constant uint4&     p   [[buffer(1)]],   // (pool, path budget, the buffer before's slot, 0)
    uint i [[thread_position_in_grid]]
) {
    if (i != 0u) return;
    uint path = atomic_load_explicit(&ctl[CTL_PATH], memory_order_relaxed);
    uint open = atomic_load_explicit(&ctl[CTL_LVLMAX], memory_order_relaxed);
    uint pool = atomic_load_explicit(&ctl[CTL_POOL], memory_order_relaxed);
    if (p.z < CTL_SLOTS) {
        atomic_store_explicit(&ctl[CTL_USED0 + 2u * p.z], min(path, PATH_MAX) + min(open, PATH_MAX), memory_order_relaxed);
        atomic_store_explicit(&ctl[CTL_USED0 + 2u * p.z + 1u], pool, memory_order_relaxed);
    }
    if (pool != 0u) atomic_store_explicit(&ctl[CTL_POOL], p.x, memory_order_relaxed);
    atomic_store_explicit(&ctl[CTL_PATH], PATH_MAX - min(p.y, PATH_MAX), memory_order_relaxed);
    atomic_store_explicit(&ctl[CTL_LVLMAX], 0u, memory_order_relaxed);
}

// Dispatch arguments for the relocation passes: one thread per pool record.
kernel void syn_arena_plan(
    device atomic_uint* ctl  [[buffer(0)]],
    device uint*        args [[buffer(1)]],
    constant uint&      pool_cap [[buffer(2)]]
) {
    uint used = min(atomic_load_explicit(&ctl[CTL_CHUNK], memory_order_relaxed) * CHUNK, pool_cap);
    args[0] = (used + 255u) / 256u; args[1] = 1; args[2] = 1;
}

// Nodes starting at each token: one atomic add per pool record from `first_rec` on (earlier records are already
// in `counts`).
kernel void syn_count_records(
    device const uint*  p_head [[buffer(0)]],
    device const uint*  p_tok  [[buffer(1)]],
    device atomic_uint* counts [[buffer(2)]],
    device atomic_uint* ctl    [[buffer(3)]],
    constant uint2&     p      [[buffer(4)]],   // (pool_cap, first_rec)
    uint r [[thread_position_in_grid]]
) {
    uint used = min(atomic_load_explicit(&ctl[CTL_CHUNK], memory_order_relaxed) * CHUNK, p.x);
    if (r >= used || r < p.y || p_head[r] == 0) return;
    atomic_fetch_add_explicit(&counts[p_tok[r]], 1u, memory_order_relaxed);
}

// Arena position of every record: S[first token] + number of ancestors that start at the same token. (Two nodes that
// start at one token are always nested, so they form a chain; the position is the rank in that chain.)
kernel void syn_rec_pos(
    device const uint*  p_head [[buffer(0)]],
    device const uint*  p_pref [[buffer(1)]],
    device const uint*  p_tok  [[buffer(2)]],
    device const uint*  S      [[buffer(3)]],
    device uint*        p_at   [[buffer(4)]],
    device atomic_uint* ctl    [[buffer(5)]],
    constant uint&      pool_cap [[buffer(6)]],
    uint r [[thread_position_in_grid]]
) {
    uint used = min(atomic_load_explicit(&ctl[CTL_CHUNK], memory_order_relaxed) * CHUNK, pool_cap);
    if (r >= used) return;
    if (p_head[r] == 0) { p_at[r] = NONE; return; }
    uint t = p_tok[r];
    uint j = 0;
    // Fuel (docs/GPU-SAFETY.md): an acyclic chain has fewer links than there are records, and legal input makes long
    // ones (the 6,000 terms of `a + b + ...` start at one token), at most REC_WALK_MAX; beyond WALK_FREE links a walk
    // prepays WALK_CHUNK at a time from the command buffer's pool. Running out sets ctl[CTL_FUEL] and empties the pool,
    // which fails the pass (`check_fuel`).
    GpuFuel gf = fuel_begin_chunk(&ctl[CTL_POOL], min(used, REC_WALK_MAX), WALK_FREE, WALK_CHUNK);
    for (uint q = p_pref[r]; q != NONE && p_tok[q] == t; q = p_pref[q]) {
        if (!fuel_take(gf)) { atomic_fetch_add_explicit(&ctl[CTL_FUEL], 1u, memory_order_relaxed); break; }
        j++;
    }
    if (j > 2u) atomic_fetch_max_explicit(&ctl[CTL_CHAIN], j, memory_order_relaxed);
    p_at[r] = S[t] + j;
}

// Final pre-order arena: size from S[end token], parent from the parent record's position.
kernel void syn_relocate(
    device const uint*  p_head [[buffer(0)]],
    device const uint*  p_pref [[buffer(1)]],
    device const uint*  p_tok  [[buffer(2)]],
    device const uint*  p_thi  [[buffer(3)]],
    device const uint*  p_pay  [[buffer(4)]],
    device const uint*  p_at   [[buffer(5)]],
    device const uint*  S      [[buffer(6)]],
    device uint*        o_head [[buffer(7)]],
    device uint*        o_par  [[buffer(8)]],
    device uint*        o_size [[buffer(9)]],
    device uint*        o_lo   [[buffer(10)]],
    device uint*        o_hi   [[buffer(11)]],
    device uint*        o_pay  [[buffer(12)]],
    device uint*        o_rec  [[buffer(13)]],
    device atomic_uint* ctl    [[buffer(14)]],
    constant uint2&     caps   [[buffer(15)]],   // (pool_cap, nodes_cap)
    uint r [[thread_position_in_grid]]
) {
    uint used = min(atomic_load_explicit(&ctl[CTL_CHUNK], memory_order_relaxed) * CHUNK, caps.x);
    if (r >= used) return;
    uint head = p_head[r];
    if (head == 0) return;
    uint at = p_at[r];
    if (at >= caps.y) return;   // arena too small: the host sees total > nodes_cap and re-runs this pass
    uint hi = p_thi[r];
    o_head[at] = head; o_lo[at] = p_tok[r]; o_hi[at] = hi; o_pay[at] = p_pay[r]; o_rec[at] = r;
    o_size[at] = S[hi] - at;
    uint pr = p_pref[r];
    o_par[at] = pr == NONE ? NONE : p_at[pr];
}

// ---- body table: the opaque nodes a later pass can expand on demand -----------------------------------------------

inline bool is_body_kind(uint kind) { return kind >= BODY_KIND_FIRST && kind <= BODY_KIND_LAST; }

// A body table entry is an opaque body leaf that has not been parsed yet (it has no children).
kernel void syn_body_flags(
    device const uint* head  [[buffer(0)]],
    device const uint* size  [[buffer(1)]],
    device uint*       flags [[buffer(2)]],
    constant uint&     n     [[buffer(3)]],
    uint i [[thread_position_in_grid]]
) {
    if (i < n) flags[i] = (is_body_kind(head[i] & 0xFFFFu) && size[i] == 1u) ? 1u : 0u;
}

// Unit descriptors for the selected body nodes: (tok_lo, tok_hi, owner record, entry). The owner is the body leaf;
// the body unit's root node becomes its child.
kernel void syn_body_units(
    device const uint*  sel    [[buffer(0)]],
    device const uint*  head   [[buffer(1)]],
    device const uint*  tok_lo [[buffer(2)]],
    device const uint*  tok_hi [[buffer(3)]],
    device const uint*  rec    [[buffer(4)]],
    device const uint*  count  [[buffer(5)]],
    device uint4*       units  [[buffer(6)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= count[0]) return;
    uint node = sel[i];
    uint kind = head[node] & 0xFFFFu;
    units[i] = uint4(tok_lo[node], tok_hi[node], rec[node], ENTRY_BODY_BASE + (kind - BODY_KIND_FIRST));
}

// ---- nested bodies in the batch of their pass (deep.rs) -----------------------------------------------------------

// Every pool record the relocated arena would show as an unparsed body leaf (a body kind whose subtree size,
// `S[tok_hi]` minus its position `S[tok_lo] + rank`, is 1: what `syn_body_flags` selects) becomes a unit of the next
// body pass (`p.z == 0`), or is only counted in `ctl[CTL_PROBE]` (`p.z == 1`). `S` is the scan of the node counts over
// the pool so far. The rank walk is `syn_rec_pos`'s, with at most `p.w` steps (`ctl[CTL_OVERFLOW]` = 1 beyond).
kernel void syn_deep_queue(
    device const uint*  p_head [[buffer(0)]],
    device const uint*  p_pref [[buffer(1)]],
    device const uint*  p_tok  [[buffer(2)]],
    device const uint*  p_thi  [[buffer(3)]],
    device const uint*  S      [[buffer(4)]],
    device uint4*       uq     [[buffer(5)]],
    device atomic_uint* ctl    [[buffer(6)]],
    constant uint4&     p      [[buffer(7)]],   // (pool_cap, unit_cap, count only, rank fuel)
    uint r [[thread_position_in_grid]]
) {
    uint used = min(atomic_load_explicit(&ctl[CTL_CHUNK], memory_order_relaxed) * CHUNK, p.x);
    if (r >= used) return;
    uint head = p_head[r];
    uint kind = head & 0xFFFFu;
    if (head == 0u || !is_body_kind(kind)) return;
    uint t = p_tok[r];
    uint j = 0u;
    uint q = p_pref[r];
    GpuFuel gf = fuel_begin_chunk(&ctl[CTL_POOL], 0xFFFFFFFFu, WALK_FREE, WALK_CHUNK);
    for (uint fuel = p.w; q != NONE && p_tok[q] == t; fuel--) {
        if (fuel == 0u) { atomic_store_explicit(&ctl[CTL_OVERFLOW], 1u, memory_order_relaxed); return; }
        if (!fuel_take(gf)) { atomic_fetch_add_explicit(&ctl[CTL_FUEL], 1u, memory_order_relaxed); return; }
        j++;
        q = p_pref[q];
    }
    uint hi = p_thi[r];
    if (S[hi] - (S[t] + j) != 1u) return;
    if (p.z != 0u) { atomic_fetch_add_explicit(&ctl[CTL_PROBE], 1u, memory_order_relaxed); return; }
    uint slot = atomic_fetch_add_explicit(&ctl[CTL_QTAIL], 1u, memory_order_relaxed);
    if (slot < p.y) uq[slot] = uint4(t, hi, r, ENTRY_BODY_BASE + (kind - BODY_KIND_FIRST));
}
