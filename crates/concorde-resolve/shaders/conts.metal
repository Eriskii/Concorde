// Stage 3b: containers (modules, enums, traits), the module of every def, and crate roots.

// d1[d] = (module, cidx, crate, 0); for containers also cont_def[cidx] and cinfo[cidx] = (def, module, kind, crate).
kernel void res_def_module(
    device const uint4* d0       [[buffer(0)]],
    device const uint*  s_cont   [[buffer(1)]],   // exclusive scan of the container flags
    device const uint4* crates   [[buffer(2)]],
    device uint4*       d1       [[buffer(3)]],
    device uint*        cont_def [[buffer(4)]],
    device uint4*       cinfo    [[buffer(5)]],
    constant Params&    P        [[buffer(6)]],
    device atomic_uint* status   [[buffer(7)]],
    device atomic_uint* pool     [[buffer(8)]],
    constant uint&      n        [[buffer(BUF_N)]],
    uint dt [[thread_position_in_grid]]
) {
    // Part `P.part` of the dispatch (`part_range`; the threads past its share return).
    uint2 pr = part_range(n, P.part, P.parts);
    uint d = pr.x + dt;
    if (d >= pr.y) return;
    if (!fuel_alive(pool)) return;
    RFuel ovf = rfuel(pool, RCAP(P, DEF_MODULE));
    uint4 info = d0[d];
    uint kd = def_kind_of(info);
    bool cont = (kd == DK_MOD || kd == DK_ENUM || kd == DK_TRAIT);
    uint module = NONE;
    uint p = info.w;
    for (uint f = 0u; p != NONE; f++) {
        if (!rtake(ovf, f >= FUEL_DEFS)) {
            atomic_fetch_add_explicit(&status[ST_FUEL], 1u, memory_order_relaxed);
            break;
        }
        uint4 pi = d0[p];
        if (def_kind_of(pi) == DK_MOD) { module = s_cont[p]; break; }
        p = pi.w;
    }
    uint crate = crate_of_node(crates, P.n_crates, info.x, ovf);
    uint c = cont ? s_cont[d] : NONE;
    d1[d] = uint4(module, c, crate, 0u);
    if (cont) {
        if (c >= P.conts_cap) { atomic_fetch_or_explicit(&status[ST_OVERFLOW], 8u, memory_order_relaxed); return; }
        cont_def[c] = d;
        cinfo[c] = uint4(d, module, kd, crate);
    }
}

// croot[c] = container index of crate c's root module; croot_def[c] = its DefId.
kernel void res_croot(
    device const uint*  dnode     [[buffer(0)]],
    device const uint4* d1        [[buffer(1)]],
    device const uint4* crates    [[buffer(2)]],
    device uint*        croot     [[buffer(3)]],
    device uint*        croot_def [[buffer(4)]],
    constant Params&    P         [[buffer(5)]],
    device atomic_uint* pool      [[buffer(6)]],
    constant uint&      n_defs    [[buffer(BUF_N)]],
    uint c [[thread_position_in_grid]]
) {
    if (c >= P.n_crates) return;
    if (!fuel_alive(pool)) return;
    RFuel ovf = rfuel(pool, RCAP(P, CROOT));
    uint d = def_of_node(dnode, n_defs, crates[c].x, ovf);
    croot_def[c] = d;
    croot[c] = (d == NONE) ? NONE : d1[d].y;
}
