// Parameter types and identity argument lists: the two interning rounds of the generics stage.

// One request per parameter node (`plist`, compact): a type parameter is `PARAM(index, name)`, a const parameter is
// the const `[PARAM, index, name, 0]` (a one-element-wide list request, row q of `lsc`).
kernel void ty_param_req(
    device const uint* plist [[buffer(0)]],
    device const uint* head  [[buffer(1)]],
    device const uint* payload [[buffer(2)]],
    device const uint* pidx  [[buffer(3)]],
    device uint4* treq       [[buffer(4)]],
    device uint2* lreq       [[buffer(5)]],
    device uint* lsc         [[buffer(6)]],
    constant uint& n         [[buffer(7)]],
    uint q [[thread_position_in_grid]]
) {
    if (q >= n) return;
    uint node = plist[q];
    if (kind_of(head[node]) == K_TYPE_PARAM) {
        treq[q] = uint4(TK_PARAM, pidx[node], payload[node], TF_HAS_PARAM);
        lreq[q] = uint2(0u, NO_REQ);
    } else {
        treq[q] = uint4(0u, 0u, 0u, 0u);
        lsc[q * 4u + 0u] = CK_PARAM;
        lsc[q * 4u + 1u] = pidx[node];
        lsc[q * 4u + 2u] = payload[node];
        lsc[q * 4u + 3u] = 0u;
        lreq[q] = uint2(q * 4u, 4u);
    }
}

kernel void ty_param_fin(
    device const uint* plist [[buffer(0)]],
    device const uint* head  [[buffer(1)]],
    device const uint* tres  [[buffer(2)]],
    device const uint* lres  [[buffer(3)]],
    device uint* pout        [[buffer(4)]],
    constant uint& n         [[buffer(5)]],
    uint q [[thread_position_in_grid]]
) {
    if (q >= n) return;
    uint node = plist[q];
    pout[node] = (kind_of(head[node]) == K_TYPE_PARAM) ? tres[q] : (CONST_TAG | lres[q]);
}

TY_INLINE uint push_params(
    device const uint* head, device const uint* size, device const uint* pout, device uint* row, uint room,
    uint owner, uint count, thread TyFuel* fu
) {
    uint g = find_child(head, size, owner, K_GENERICS, fu);
    if (g == NONE) return count;
    uint c = g + 1u, end = g + size[g], f = 0u;
    while (c < end) {
        FUEL_STEP(fu, f, PUSH_PARAMS);
        uint ck = kind_of(head[c]);
        if (ck == K_TYPE_PARAM || ck == K_CONST_PARAM) {
            if (count < room) row[count] = pout[c];
            count++;
        }
        c += size[c];
    }
    return count;
}

// The length of every owner's identity argument list (`olist`, compact): its total parameter count (`ginfo.z`), which
// `ty_ident_req` pads to. Their scan places the lists in the scratch (measure, scan, emit: a list has no fixed width).
kernel void ty_ident_len(
    device const uint* olist [[buffer(0)]],
    device const uint4* ginfo [[buffer(1)]],
    device uint* len         [[buffer(2)]],
    constant uint& n         [[buffer(3)]],
    uint o [[thread_position_in_grid]]
) {
    if (o >= n) return;
    len[o] = ginfo[olist[o]].z;
}

// Identity argument list of every owner (`olist`, compact): the parent's parameters, then own: `Self`, explicit
// parameters, synthetic parameters (not lowered yet: errors). The list goes to `lsc` at `off[o]` (the scan of
// `ty_ident_len`); one that would end past `cap` sets status bit 1 (a retry with doubled limits).
kernel void ty_ident_req(
    device const uint* olist [[buffer(0)]],
    device const uint* head  [[buffer(1)]],
    device const uint* parent [[buffer(2)]],
    device const uint* size  [[buffer(3)]],
    device const uint* pout  [[buffer(4)]],
    device const uint4* ginfo [[buffer(5)]],
    device uint2* lreq       [[buffer(6)]],
    device uint* lsc         [[buffer(7)]],
    device atomic_uint* status [[buffer(8)]],
    constant uint& n         [[buffer(9)]],
    device const uint* off   [[buffer(10)]],
    constant uint& cap       [[buffer(11)]],
    device atomic_uint* fu_buf [[buffer(30)]],
    uint o [[thread_position_in_grid]]
) {
    if (o >= n) return;
    TyFuel tf = ty_fuel_begin(fu_buf, TY_K_ty_ident_req, TY_CAP_ty_ident_req);
    thread TyFuel* fu = &tf;
    uint node = olist[o];
    uint at = off[o];
    uint4 gi = ginfo[node];
    uint room = (at < cap) ? min(gi.z, cap - at) : 0u;
    device uint* row = lsc + at;
    uint count = 0u;
    if (gi.y != NONE) {
        if (kind_of(head[gi.y]) == K_TRAIT) { if (count < room) row[count] = TY_SELF_PARAM; count++; }
        count = push_params(head, size, pout, row, room, gi.y, count, fu);
    }
    if (kind_of(head[node]) == K_TRAIT) { if (count < room) row[count] = TY_SELF_PARAM; count++; }
    count = push_params(head, size, pout, row, room, node, count, fu);
    for (uint f = 0u; count < gi.z;) {
        FUEL_STEP(fu, f, IDENT_PAD);
        if (count < room) row[count] = TY_ERROR;
        count++;
    }
    if (count > room) { atomic_fetch_or_explicit(&status[0], 1u, memory_order_relaxed); count = room; }
    lreq[o] = uint2(room == 0u ? 0u : at, count);
}

kernel void ty_ident_fin(
    device const uint* olist [[buffer(0)]],
    device const uint* lres  [[buffer(1)]],
    device uint* gident      [[buffer(2)]],
    constant uint& n         [[buffer(3)]],
    uint o [[thread_position_in_grid]]
) {
    if (o >= n) return;
    gident[olist[o]] = lres[o];
}
