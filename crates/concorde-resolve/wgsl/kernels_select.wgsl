// @kernel res_sel_count
fn sel_node_alive(i: u32, has_dead: u32, ovf: ptr<function, RFuel>) -> bool {
    if (has_dead == 0u) { return true; }
    var n = i;
    for (var f = 0u; ; f = f + 1u) {
        if (!rtake(ovf, f >= FUEL_UP)) { return false; }
        if (ld_dead(n) != 0u) { return false; }
        let p = ld_parent(n);
        if (p == NONE) { return true; }
        n = p;
    }
    return true;
}

fn sel_class(i: u32, has_dead: u32, ovf: ptr<function, RFuel>) -> vec2<u32> {
    let h = ld_head(i);
    let item = is_item_node(h);
    let path = is_path_node(h);
    if ((item || path) && !sel_node_alive(i, has_dead, ovf)) { return vec2<u32>(0u, 0u); }
    return vec2<u32>(select(0u, 1u, item), select(0u, 1u, path));
}

var<workgroup> sel_cnt_a: array<u32, 256>;
var<workgroup> sel_cnt_b: array<u32, 256>;

@compute @workgroup_size(256)
fn res_sel_count(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
) {
    let blk = wg.x;
    if (blk >= ld_n_blocks(0u)) { return; }
    let sel = ld4_sel(0u);
    let has_dead = sel.x;
    let alive = rf_alive();
    var ovf = rfuel(select(RES_CAP_SEL, RES_WIDE_SEL, sel.w != 0u));
    var a = 0u;
    var b = 0u;
    let base = blk * 1024u + lid * 4u;
    let n_nodes = ld_n_nodes(0u);
    for (var j = 0u; j < 4u; j = j + 1u) {
        let i = base + j;
        if (i < n_nodes && alive) {
            let c = sel_class(i, has_dead, &ovf);
            a = a + c.x;
            b = b + c.y;
        }
    }
    sel_cnt_a[lid] = a;
    sel_cnt_b[lid] = b;
    workgroupBarrier();
    var off = 128u;
    for (var s = 0u; s < 8u; s = s + 1u) {
        if (lid < off) {
            sel_cnt_a[lid] = sel_cnt_a[lid] + sel_cnt_a[lid + off];
            sel_cnt_b[lid] = sel_cnt_b[lid] + sel_cnt_b[lid + off];
        }
        workgroupBarrier();
        off = off / 2u;
    }
    if (lid == 0u) {
        st_bc_items(blk, sel_cnt_a[0]);
        st_bc_paths(blk, sel_cnt_b[0]);
    }
}

// @kernel res_sel_emit
fn sel_node_alive(i: u32, has_dead: u32, ovf: ptr<function, RFuel>) -> bool {
    if (has_dead == 0u) { return true; }
    var n = i;
    for (var f = 0u; ; f = f + 1u) {
        if (!rtake(ovf, f >= FUEL_UP)) { return false; }
        if (ld_dead(n) != 0u) { return false; }
        let p = ld_parent(n);
        if (p == NONE) { return true; }
        n = p;
    }
    return true;
}

fn sel_class(i: u32, has_dead: u32, ovf: ptr<function, RFuel>) -> vec2<u32> {
    let h = ld_head(i);
    let item = is_item_node(h);
    let path = is_path_node(h);
    if ((item || path) && !sel_node_alive(i, has_dead, ovf)) { return vec2<u32>(0u, 0u); }
    return vec2<u32>(select(0u, 1u, item), select(0u, 1u, path));
}

var<workgroup> sel_scan_a: array<u32, 256>;
var<workgroup> sel_scan_b: array<u32, 256>;

@compute @workgroup_size(256)
fn res_sel_emit(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
) {
    let blk = wg.x;
    if (blk >= ld_n_blocks(0u)) { return; }
    let sel = ld4_sel(0u);
    let has_dead = sel.x;
    let alive = rf_alive();
    var ovf = rfuel(select(RES_CAP_SEL, RES_WIDE_SEL, sel.w != 0u));
    var cls: array<vec2<u32>, 4>;
    var a = 0u;
    var b = 0u;
    let base = blk * 1024u + lid * 4u;
    let n_nodes = ld_n_nodes(0u);
    for (var j = 0u; j < 4u; j = j + 1u) {
        let i = base + j;
        if (i < n_nodes && alive) {
            cls[j] = sel_class(i, has_dead, &ovf);
        } else {
            cls[j] = vec2<u32>(0u, 0u);
        }
        a = a + cls[j].x;
        b = b + cls[j].y;
    }
    if ((ovf.bits & OVF_FUEL) != 0u) { aa_status(ST_FUEL, 1u); }
    sel_scan_a[lid] = a;
    sel_scan_b[lid] = b;
    workgroupBarrier();
    var offset = 1u;
    loop {
        if (offset >= 256u) { break; }
        var va = sel_scan_a[lid];
        var vb = sel_scan_b[lid];
        if (lid >= offset) {
            va = va + sel_scan_a[lid - offset];
            vb = vb + sel_scan_b[lid - offset];
        }
        workgroupBarrier();
        sel_scan_a[lid] = va;
        sel_scan_b[lid] = vb;
        workgroupBarrier();
        offset = offset * 2u;
    }
    let pa = sel_scan_a[lid] - a;
    let pb = sel_scan_b[lid] - b;
    var ia = ld_off_items(blk) + pa;
    var ib = ld_off_paths(blk) + pb;
    for (var j = 0u; j < 4u; j = j + 1u) {
        let i = base + j;
        if (cls[j].x != 0u) {
            if (ia < sel.y) { st_inode(ia, i); } else { ao_status(ST_OVERFLOW, 1u); }
            ia = ia + 1u;
        }
        if (cls[j].y != 0u) {
            if (ib < sel.z) { st_pnode(ib, i); } else { ao_status(ST_OVERFLOW, 2u); }
            ib = ib + 1u;
        }
    }
}
