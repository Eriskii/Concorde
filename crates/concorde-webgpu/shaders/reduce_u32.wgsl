// WGSL ports of reduce_u32.metal: three entry points with the same bindings.

@group(0) @binding(0) var<storage, read> in_data: array<u32>;
@group(0) @binding(1) var<storage, read_write> out: array<u32>;
@group(0) @binding(2) var<storage, read> n_buf: array<u32>;

const TG_SIZE: u32 = 256u;
const ITEMS: u32 = 16u;
const TILE: u32 = 4096u;

var<workgroup> part: array<u32, 256>;

fn reduce_tree_sum(lid: u32) {
    var stride = TG_SIZE / 2u;
    loop {
        if (stride == 0u) {
            break;
        }
        if (lid < stride) {
            part[lid] = part[lid] + part[lid + stride];
        }
        workgroupBarrier();
        stride = stride / 2u;
    }
}

fn reduce_tree_max(lid: u32) {
    var stride = TG_SIZE / 2u;
    loop {
        if (stride == 0u) {
            break;
        }
        if (lid < stride) {
            part[lid] = max(part[lid], part[lid + stride]);
        }
        workgroupBarrier();
        stride = stride / 2u;
    }
}

fn reduce_tree_min(lid: u32) {
    var stride = TG_SIZE / 2u;
    loop {
        if (stride == 0u) {
            break;
        }
        if (lid < stride) {
            part[lid] = min(part[lid], part[lid + stride]);
        }
        workgroupBarrier();
        stride = stride / 2u;
    }
}

@compute @workgroup_size(256)
fn reduce_sum_u32(
    @builtin(local_invocation_index) lid: u32,
    @builtin(workgroup_id) wg: vec3<u32>,
) {
    let n = n_buf[0];
    var acc = 0u;
    let base = wg.x * TILE + lid;
    for (var k = 0u; k < ITEMS; k = k + 1u) {
        let i = base + k * TG_SIZE;
        if (i < n) {
            acc = acc + in_data[i];
        }
    }
    part[lid] = acc;
    workgroupBarrier();
    reduce_tree_sum(lid);
    if (lid == 0u) {
        out[wg.x] = part[0];
    }
}

@compute @workgroup_size(256)
fn reduce_max_u32(
    @builtin(local_invocation_index) lid: u32,
    @builtin(workgroup_id) wg: vec3<u32>,
) {
    let n = n_buf[0];
    var acc = 0u;
    let base = wg.x * TILE + lid;
    for (var k = 0u; k < ITEMS; k = k + 1u) {
        let i = base + k * TG_SIZE;
        if (i < n) {
            acc = max(acc, in_data[i]);
        }
    }
    part[lid] = acc;
    workgroupBarrier();
    reduce_tree_max(lid);
    if (lid == 0u) {
        out[wg.x] = part[0];
    }
}

@compute @workgroup_size(256)
fn reduce_min_u32(
    @builtin(local_invocation_index) lid: u32,
    @builtin(workgroup_id) wg: vec3<u32>,
) {
    let n = n_buf[0];
    var acc = 0xFFFFFFFFu;
    let base = wg.x * TILE + lid;
    for (var k = 0u; k < ITEMS; k = k + 1u) {
        let i = base + k * TG_SIZE;
        if (i < n) {
            acc = min(acc, in_data[i]);
        }
    }
    part[lid] = acc;
    workgroupBarrier();
    reduce_tree_min(lid);
    if (lid == 0u) {
        out[wg.x] = part[0];
    }
}
