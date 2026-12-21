// @kernel res_plan
@compute @workgroup_size(32)
fn res_plan(@builtin(global_invocation_id) gid: vec3<u32>) {
    let s = gid.x;
    if (s >= ld_n_slots(0u)) { return; }
    let c = ld_counts(s);
    st_counts_aligned(s * SLOT_STRIDE, c);
    var groups = c;
    if (s != 1u) { groups = (c + 255u) / 256u; }
    st_args(4u * s + 0u, groups);
    st_args(4u * s + 1u, 1u);
    st_args(4u * s + 2u, 1u);
    st_args(4u * s + 3u, c);
}

// @kernel res_collect
@compute @workgroup_size(4)
fn res_collect(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= 4u) { return; }
    let sl = ld4_slots(0u);
    let ad = ld4_adds(0u);
    var s = sl.x;
    var addv = ad.x;
    if (i == 1u) { s = sl.y; addv = ad.y; }
    if (i == 2u) { s = sl.z; addv = ad.z; }
    if (i == 3u) { s = sl.w; addv = ad.w; }
    if (s == NONE) { return; }
    var v = ld_t0(0u);
    if (i == 1u) { v = ld_t1(0u); }
    if (i == 2u) { v = ld_t2(0u); }
    if (i == 3u) { v = ld_t3(0u); }
    let total = v + addv;
    st_counts(s, total);
    st_counts_aligned(s * SLOT_STRIDE, total);
}

// @kernel res_init
@compute @workgroup_size(1)
fn res_init(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x != 0u) { return; }
    if (ld_use_src(0u) != 0u) { st_counts(0u, ld_src(0u)); }
    let nodes = ld_counts(0u);
    let blocks = (nodes + 1023u) / 1024u;
    st_counts(1u, blocks);
    st_counts_aligned(SLOT_NODES * SLOT_STRIDE, nodes);
    st_counts_aligned(SLOT_BLOCKS * SLOT_STRIDE, blocks);
}

// @kernel res_arm
@compute @workgroup_size(1)
fn res_arm(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x != 0u) { return; }
    if (al_from(0u) != 0u) { as_to(0u, ld_value(0u)); }
}

// @kernel res_arm_same
@compute @workgroup_size(1)
fn res_arm_same(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x != 0u) { return; }
    if (al_cell(0u) != 0u) { as_cell(0u, ld_value(0u)); }
}

// @kernel res_zero_u2
@compute @workgroup_size(256)
fn res_zero_u2(@builtin(global_invocation_id) gid: vec3<u32>) {
    let c = gid.x;
    if (c >= ld_n(0u)) { return; }
    st2_a(c, vec2<u32>(0u, 0u));
    st2_b(c, vec2<u32>(0u, 0u));
}

// @kernel res_copy_u32
@compute @workgroup_size(1)
fn res_copy_u32(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x != 0u) { return; }
    let n = ld_n(0u);
    for (var i = 0u; i < n; i = i + 1u) { st_dst(i, ld_src(i)); }
}
