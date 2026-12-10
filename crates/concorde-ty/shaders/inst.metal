// Instances: a path to a type alias with parameters (`io::Result<T>`) gets a private copy of the alias body's W nodes,
// whose parameter paths read the arguments of the use site instead of the identity parameters. Sizes are static (the
// body's W range), so the copies are allocated by a scan and a copy kernel; a copy can contain further such uses, which
// the next round instantiates (a few rounds, then nothing is left).
//
// `wenv[w']` = use site + 1 for a copy (0 for static nodes), `inst_root[u]` = the copy of the body root made for use
// site `u` (NONE if none). The kids of a copy are the template's (relative distances are kept inside the range and
// rebased outside it).

struct InstCtx {
    device const uint* head;
    device const uint* size;
    device const uint* wpos;
    device const uint* ppos;
    device const uint* pres;
    device const uint4* d0;
    device const uint* wlist;
    device const uint* koff;
    device atomic_uint* fu;
};

// Template of use site `w`: first W node, number of W nodes, kid entries; false if `w` is not a use site.
inline bool inst_template(
    thread const InstCtx& c, device const uint4* wrec, device const uint4* winfo, uint w, uint n_static,
    uint static_kids, thread uint& wl, thread uint& sz, thread uint& kk
) {
    uint4 r = wrec[w];
    if (r.w != OP_PATH || winfo[w].z != 7u) return false;
    uint p = c.ppos[r.x];
    if (p == NONE || res_class(c.pres[p]) != RC_DEF) return false;
    uint dn = c.d0[res_payload(c.pres[p])].x;
    uint ch = dn + 1u, end = dn + c.size[dn], body = NONE, f = 0u;
    while (ch < end) {
        FUEL_STEP(c.fu, f, INST_BODY);
        if (is_ty_kind(kind_of(c.head[ch]))) body = ch;
        ch += c.size[ch];
    }
    if (body == NONE) return false;
    wl = c.wpos[body];
    if (wl == NONE) return false;
    uint key = body + c.size[body];
    uint lo = wl, hi = n_static;
    f = 0u;
    while (lo < hi) {
        FUEL_STEP(c.fu, f, INST_BIN);
        uint mid = (lo + hi) >> 1;
        if (c.wlist[mid] < key) lo = mid + 1u; else hi = mid;
    }
    sz = lo - wl;
    kk = ((lo < n_static) ? c.koff[lo] : static_kids) - c.koff[wl];
    return true;
}

#define INST_BINDINGS \
    device const uint* head [[buffer(0)]], device const uint* size [[buffer(1)]], \
    device const uint* wpos [[buffer(2)]], device const uint* ppos [[buffer(3)]], \
    device const uint* pres [[buffer(4)]], device const uint4* d0 [[buffer(5)]], \
    device const uint* wlist [[buffer(6)]], device const uint* koff [[buffer(7)]], \
    device const uint4* wrec [[buffer(8)]], device const uint4* winfo [[buffer(9)]], \
    device uint4* stp [[buffer(10)]], device atomic_uint* fu [[buffer(30)]]

// (x = static W count, y = static kid entries, z = first W node to examine, w unused)
kernel void ty_inst_size(
    INST_BINDINGS,
    device uint* isz [[buffer(11)]],
    device uint* ik  [[buffer(12)]],
    device const uint* cw [[buffer(13)]],
    uint w [[thread_position_in_grid]]
) {
    if (w >= cw[0]) return;
    uint4 st = stp[0];
    InstCtx c = {head, size, wpos, ppos, pres, d0, wlist, koff, fu};
    uint wl = 0u, sz = 0u, kk = 0u;
    bool use = (w >= st.z) && inst_template(c, wrec, winfo, w, st.x, st.y, wl, sz, kk);
    isz[w] = use ? sz : 0u;
    ik[w] = use ? kk : 0u;
}

kernel void ty_inst_copy(
    INST_BINDINGS,
    device const uint* ioff_s [[buffer(11)]],
    device const uint* ioff_k [[buffer(12)]],
    device const uint* cw     [[buffer(13)]],
    device const uint* ck     [[buffer(14)]],
    device uint4* wrec_rw     [[buffer(15)]],
    device uint4* winfo_rw    [[buffer(16)]],
    device uint4* wleaf       [[buffer(17)]],
    device uint* wkids        [[buffer(18)]],
    device uint* wenv         [[buffer(19)]],
    device uint* inst_root    [[buffer(20)]],
    device const uint* isz    [[buffer(21)]],
    constant uint4& caps      [[buffer(22)]],   // (W capacity, kid capacity, unused, unused)
    device atomic_uint* status [[buffer(23)]],
    device uint* wkaux        [[buffer(24)]],
    uint w [[thread_position_in_grid]]
) {
    if (w >= cw[0] || isz[w] == 0u) return;
    uint4 st = stp[0];
    InstCtx c = {head, size, wpos, ppos, pres, d0, wlist, koff, fu};
    uint wl = 0u, sz = 0u, kk = 0u;
    if (!inst_template(c, wrec, winfo, w, st.x, st.y, wl, sz, kk)) return;
    uint base = cw[0] + ioff_s[w];
    uint kb = ck[0] + ioff_k[w];
    if (base + sz > caps.x || kb + kk > caps.y) {
        atomic_fetch_or_explicit(status, 512u, memory_order_relaxed);
        return;
    }
    uint kid_rel0 = wrec_rw[wl].y;
    for (uint j = 0u, fj = 0u; j < sz; j++) {
        FUEL_STEP(fu, fj, INST_COPY);
        uint t = wl + j, nw = base + j;
        uint4 r = wrec_rw[t];
        uint k0 = kb + (r.y - kid_rel0);
        wrec_rw[nw] = uint4(r.x, k0, r.z, r.w);
        winfo_rw[nw] = winfo_rw[t];
        wleaf[nw] = wleaf[t];
        wenv[nw] = w + 1u;
        inst_root[nw] = NONE;
        for (uint i = 0u, fi = 0u; i < r.z; i++) {
            FUEL_STEP(fu, fi, INST_KIDS);
            int delta = int(wkids[r.y + i]);
            int target = int(t) + delta;
            bool inside = target >= int(wl) && target < int(wl + sz);
            wkids[k0 + i] = inside ? uint(delta) : uint(target - int(nw));
            wkaux[k0 + i] = wkaux[r.y + i];
        }
    }
    inst_root[w] = base;
}

// st = (static W count, static kid entries, first W node of the next round, 0).
kernel void ty_inst_init(
    device const uint* cw [[buffer(0)]],
    device const uint* ck [[buffer(1)]],
    device uint4* stp [[buffer(2)]],
    uint i [[thread_position_in_grid]]
) {
    if (i == 0u) stp[0] = uint4(cw[0], ck[0], 0u, 0u);
}

// The first node of the next round is the old W count; the counts grow by the totals of the round.
kernel void ty_inst_commit(
    device uint* cw [[buffer(0)]],
    device uint* ck [[buffer(1)]],
    device uint4* stp [[buffer(2)]],
    device const uint* ts [[buffer(3)]],
    device const uint* tk [[buffer(4)]],
    constant uint4& caps [[buffer(5)]],
    uint i [[thread_position_in_grid]]
) {
    if (i != 0u) return;
    stp[0].z = cw[0];
    uint nw = cw[0] + ts[0], nk = ck[0] + tk[0];
    if (nw <= caps.x && nk <= caps.y) { cw[0] = nw; ck[0] = nk; }
}
