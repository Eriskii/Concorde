// Stage 3c: visibility of every def, as the container index of the module it is restricted to (PUBLIC = `pub`).

kernel void res_def_vis(
    device const uint*  head    [[buffer(0)]],
    device const uint*  parent  [[buffer(1)]],
    device const uint*  size    [[buffer(2)]],
    device const uint*  payload [[buffer(3)]],
    device const uint4* d0      [[buffer(4)]],
    device const uint4* d1      [[buffer(5)]],
    device const uint4* cinfo   [[buffer(6)]],
    device const uint*  croot   [[buffer(7)]],
    device uint*        dvis    [[buffer(8)]],
    device atomic_uint* status  [[buffer(9)]],
    device atomic_uint* pool    [[buffer(10)]],
    constant uint&      n       [[buffer(BUF_N)]],
    uint d [[thread_position_in_grid]]
) {
    if (d >= n) return;
    if (!fuel_alive(pool)) return;
    RFuel ovf = rfuel(pool, RES_CAP_DEF_VIS);
    Arena a = { head, parent, size, head, payload };
    uint4 info = d0[d];
    uint kd = def_kind_of(info);
    uint module = d1[d].x;
    uint par = info.w;
    uint v;
    if (module == NONE) {
        v = PUBLIC;
    } else if (kd == DK_TY_PARAM || kd == DK_CONST_PARAM || kd == DK_IMPL || kd == DK_FOREIGN_MOD) {
        v = module;
    } else if (kd == DK_VARIANT && par != NONE) {
        v = node_vis(a, cinfo, croot, d0[par].x, d1[par].x, ovf);
    } else if (kd == DK_FIELD && par != NONE && def_kind_of(d0[par]) == DK_VARIANT) {
        uint en = d0[par].w;
        v = (en == NONE) ? module : node_vis(a, cinfo, croot, d0[en].x, d1[en].x, ovf);
    } else if ((kd == DK_ASSOC_FN || kd == DK_ASSOC_CONST || kd == DK_ASSOC_TY) && par != NONE
               && def_kind_of(d0[par]) == DK_TRAIT) {
        v = node_vis(a, cinfo, croot, d0[par].x, d1[par].x, ovf);
    } else if (kd == DK_MACRO && (def_attrs_of(info) & DA_MACRO_EXPORT) != 0u) {
        v = PUBLIC;
    } else {
        v = node_vis(a, cinfo, croot, info.x, module, ovf);
    }
    dvis[d] = v;
    if ((ovf.bits & OVF_FUEL) != 0u) atomic_fetch_add_explicit(&status[ST_FUEL], 1u, memory_order_relaxed);
}
