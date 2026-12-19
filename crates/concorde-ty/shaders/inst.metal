// Instances: a use site gets a private copy of a template range of static W nodes, whose parameter paths read the
// arguments of the use site instead of the identity parameters (CPU twin `src/inst.rs`, which says which paths are use
// sites). Sizes are static (the template's W range), so the copies are allocated by a scan and a copy kernel; a copy
// can contain further use sites, which the next round instantiates (a few rounds, then nothing is left).
//
// `wenv[w']` = use site + 1 for a copy (0 for static nodes). `winst[u]` = (the copy of the alias body made for use site
// `u` | NONE, offset | NONE): with an offset, the use site's missing arguments are the copies of their defaults
// (`kid + offset`), which read the use site's arguments, instead of the static defaults. The kids of a copy are the
// template's (relative distances are kept inside the range and rebased outside it).

struct InstCtx {
    device const uint* head;
    device const uint* parent;
    device const uint* size;
    device const uint* wpos;
    device const uint* ppos;
    device const uint* pres;
    device const uint4* d0;
    device const uint* wlist;
    device const uint* koff;
    device const uint4* wleaf;
    thread TyFuel* fu;
};

// First static W node at or after `lo` whose arena node is at or after `key` (the end of a subtree).
TY_INLINE uint inst_w_end(thread const InstCtx& c, uint lo, uint n_static, uint key) {
    uint hi = n_static, f = 0u;
    while (lo < hi) {
        FUEL_STEP(c.fu, f, INST_BIN);
        uint mid = (lo + hi) >> 1;
        if (c.wlist[mid] < key) lo = mid + 1u; else hi = mid;
    }
    return lo;
}

// Kid entries of the static W nodes `wl..end`.
TY_INLINE uint inst_kids(thread const InstCtx& c, uint wl, uint end, uint n_static, uint static_kids) {
    return ((end < n_static) ? c.koff[end] : static_kids) - c.koff[wl];
}

// The W node of the default of parameter `an` of owner `dn` (`Self` not counted) and the end of the generics' W nodes,
// if `dn` has such a parameter (one the use site leaves out) and the defaults from it on mention a parameter or `Self`
// (not as a whole default: the lowering gives that the bound's self type) and no const expression. A const argument or
// array length that is a literal or a path is copied too: a path naming a const parameter reads the use site's argument
// in the copy (`T = [u8; N]`, `lower.metal`); an expression reads the item's own const parameters, so it is not.
TY_INLINE bool inst_defaults(
    thread const InstCtx& c, device const uint4* wrec, uint dn, uint an, uint n_static, thread uint& wl, thread uint& we
) {
    uint g = find_child(c.head, c.size, dn, K_GENERICS, c.fu);
    if (g == NONE) return false;
    uint ch = g + 1u, end = g + c.size[g], rank = 0u, dflt = NONE, f = 0u;
    while (ch < end) {
        FUEL_STEP(c.fu, f, INST_PARAMS);
        uint k = kind_of(c.head[ch]);
        if (k == K_TYPE_PARAM || k == K_CONST_PARAM) {
            if (rank == an) {
                if ((flags_of(c.head[ch]) & A_F_HAS_DEFAULT) != 0u) dflt = last_child(c.head, c.size, ch, c.fu);
                break;
            }
            rank++;
        }
        ch += c.size[ch];
    }
    if (dflt == NONE || c.wpos[dflt] == NONE) return false;
    wl = c.wpos[dflt];
    we = inst_w_end(c, wl, n_static, end);
    bool mention = false;
    f = 0u;
    for (uint x = wl; x < we; x++) {
        FUEL_STEP(c.fu, f, INST_SCAN);
        uint4 r = wrec[x];
        if (r.w == OP_ARRAY_LEN || r.w == OP_CONST_ARG) {
            uint lk = c.wleaf[x].x;  // 1, 4, 5: a literal; 2: a path (`const_leaf`)
            if (lk == 2u) mention = true;
            else if (lk != 1u && lk != 4u && lk != 5u) return false;
            continue;
        }
        if (r.w != OP_PATH) continue;
        uint p = c.ppos[r.x];
        if (p == NONE) continue;
        uint re = c.pres[p];
        if (res_class(re) == RC_SELF_TY_PARAM) {
            uint up = c.parent[r.x];
            if (up == NONE || kind_of(c.head[up]) != K_TYPE_PARAM) mention = true;
        } else if (res_class(re) == RC_DEF) {
            uint kind = c.d0[res_payload(re)].y & 0xFFu;
            if (kind == DK_TY_PARAM || kind == DK_CONST_PARAM) mention = true;
        }
    }
    return mention;
}

// Template of use site `w`: first W node, number of W nodes, kid entries, the alias body's W node (NONE for an ADT),
// whether it starts at a default; false if `w` is not a use site.
TY_INLINE bool inst_template(
    thread const InstCtx& c, device const uint4* wrec, device const uint4* winfo, uint w, uint n_static,
    uint static_kids, thread uint& wl, thread uint& sz, thread uint& kk, thread uint& root, thread bool& ext
) {
    uint4 r = wrec[w];
    uint4 info = winfo[w];
    uint dl = 0u, de = 0u;
    if (r.w == OP_BOUND || r.w == OP_TRAITREF) {
        // info = (first explicit arg in kids, explicit count, error, self code); the path resolves to the trait.
        uint p = c.ppos[r.x];
        if (info.z != 0u || p == NONE || res_class(c.pres[p]) != RC_DEF) return false;
        if (!inst_defaults(c, wrec, c.d0[res_payload(c.pres[p])].x, info.y, n_static, dl, de)) return false;
        wl = dl;
        sz = de - dl;
        kk = inst_kids(c, dl, de, n_static, static_kids);
        root = NONE;
        ext = true;
        return true;
    }
    if (r.w != OP_PATH) return false;
    bool alias = info.z == 7u;
    // A plain path (no qualified self, no unresolved tail) without an error has info (explicit args, 0, 0, 0).
    if (!alias && (info.z != 0u || (info.x >> 28) != 0u)) return false;
    uint p = c.ppos[r.x];
    if (p == NONE || res_class(c.pres[p]) != RC_DEF) return false;
    uint4 d = c.d0[res_payload(c.pres[p])];
    uint dn = d.x, kind = d.y & 0xFFu, an = info.x;
    if (alias) {
        uint ch = dn + 1u, end = dn + c.size[dn], body = NONE, f = 0u;
        while (ch < end) {
            FUEL_STEP(c.fu, f, INST_BODY);
            if (is_ty_kind(kind_of(c.head[ch]))) body = ch;
            ch += c.size[ch];
        }
        if (body == NONE || c.wpos[body] == NONE) return false;
        uint bw = c.wpos[body];
        uint be = inst_w_end(c, bw, n_static, body + c.size[body]);
        wl = inst_defaults(c, wrec, dn, an, n_static, dl, de) ? dl : bw;
        sz = be - wl;
        kk = inst_kids(c, wl, be, n_static, static_kids);
        root = bw;
        ext = wl != bw;
        return true;
    }
    if (kind != DK_STRUCT && kind != DK_UNION && kind != DK_ENUM) return false;
    if (!inst_defaults(c, wrec, dn, an, n_static, dl, de)) return false;
    wl = dl;
    sz = de - dl;
    kk = inst_kids(c, dl, de, n_static, static_kids);
    root = NONE;
    ext = true;
    return true;
}

#define INST_BINDINGS \
    device const uint* head [[buffer(0)]], device const uint* size [[buffer(1)]], \
    device const uint* wpos [[buffer(2)]], device const uint* ppos [[buffer(3)]], \
    device const uint* pres [[buffer(4)]], device const uint4* d0 [[buffer(5)]], \
    device const uint* wlist [[buffer(6)]], device const uint* koff [[buffer(7)]], \
    device const uint4* wrec [[buffer(8)]], device const uint4* winfo [[buffer(9)]], \
    device uint4* stp [[buffer(10)]], device const uint* parent [[buffer(25)]], \
    device atomic_uint* fu_buf [[buffer(30)]]

// Plans an instance round over the active slice `[st.z .. cw[0])` (`args` matches `ty_plan`'s 128-u32 layout).
kernel void ty_inst_plan(
    device const uint* cw    [[buffer(0)]],
    device const uint4* stp  [[buffer(1)]],
    device uint* inst_cnt    [[buffer(2)]],
    device uint* args        [[buffer(3)]],
    uint i [[thread_position_in_grid]]
) {
    if (i != 0u) return;
    uint base = stp[0].z;
    uint cur = cw[0];
    uint c = cur > base ? cur - base : 0u;
    inst_cnt[0] = c;
    uint tg256 = (c + 255u) / 256u;
    uint tg1024 = (c + 1023u) / 1024u;
    bool multi = c > 1024u;
    args[0] = tg256;
    args[1] = 1u;
    args[2] = 1u;
    args[3] = c;
    args[4] = tg1024;
    args[5] = 1u;
    args[6] = 1u;
    args[7] = 0u;
    args[8] = multi ? 1u : 0u;
    args[9] = 1u;
    args[10] = 1u;
    args[11] = 0u;
    args[12] = multi ? tg1024 : 0u;
    args[13] = 1u;
    args[14] = 1u;
    args[15] = 0u;
    args[64] = tg1024;
}

// (x = static W count, y = static kid entries, z = first W node to examine, w unused)
kernel void ty_inst_size(
    INST_BINDINGS,
    device uint* isz [[buffer(11)]],
    device uint* ik  [[buffer(12)]],
    device const uint* cw [[buffer(13)]],
    constant uint& cnt [[buffer(14)]],
    device const uint4* wleaf [[buffer(17)]],
    uint idx [[thread_position_in_grid]]
) {
    if (idx >= cnt) return;
    uint4 st = stp[0];
    uint w = st.z + idx;
    if (w >= cw[0]) { isz[idx] = 0u; ik[idx] = 0u; return; }
    TyFuel tf = ty_fuel_begin(fu_buf, TY_K_ty_inst_size, TY_CAP_ty_inst_size);
    thread TyFuel* fu = &tf;
    InstCtx c = {head, parent, size, wpos, ppos, pres, d0, wlist, koff, wleaf, fu};
    uint wl = 0u, sz = 0u, kk = 0u, root = NONE;
    bool ext = false;
    bool use = inst_template(c, wrec, winfo, w, st.x, st.y, wl, sz, kk, root, ext);
    isz[idx] = use ? sz : 0u;
    ik[idx] = use ? kk : 0u;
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
    device uint2* winst       [[buffer(20)]],
    device const uint* isz    [[buffer(21)]],
    constant uint4& caps      [[buffer(22)]],   // (W capacity, kid capacity, unused, unused)
    device atomic_uint* status [[buffer(23)]],
    device uint* wkaux        [[buffer(24)]],
    constant uint& cnt        [[buffer(26)]],
    uint idx [[thread_position_in_grid]]
) {
    if (idx >= cnt || isz[idx] == 0u) return;
    uint4 st = stp[0];
    uint w = st.z + idx;
    if (w >= cw[0]) return;
    TyFuel tf = ty_fuel_begin(fu_buf, TY_K_ty_inst_copy, TY_CAP_ty_inst_copy);
    thread TyFuel* fu = &tf;
    InstCtx c = {head, parent, size, wpos, ppos, pres, d0, wlist, koff, wleaf, fu};
    uint wl = 0u, sz = 0u, kk = 0u, root = NONE;
    bool ext = false;
    if (!inst_template(c, wrec, winfo, w, st.x, st.y, wl, sz, kk, root, ext)) return;
    uint base = cw[0] + ioff_s[idx];
    uint kb = ck[0] + ioff_k[idx];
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
        winst[nw] = uint2(NONE, NONE);
        for (uint i = 0u, fi = 0u; i < r.z; i++) {
            FUEL_STEP(fu, fi, INST_KIDS);
            int delta = int(wkids[r.y + i]);
            int target = int(t) + delta;
            bool inside = target >= int(wl) && target < int(wl + sz);
            wkids[k0 + i] = inside ? uint(delta) : uint(target - int(nw));
            wkaux[k0 + i] = wkaux[r.y + i];
        }
    }
    winst[w] = uint2(root == NONE ? NONE : base + (root - wl), ext ? base - wl : NONE);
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
