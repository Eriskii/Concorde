// WGSL port of scan_u32.metal. WebGPU has no portable subgroup intrinsics, so the 256 per-thread sums are scanned in
// workgroup memory (Hillis-Steele, 8 rounds).

@group(0) @binding(0) var<storage, read> in_data: array<u32>;
@group(0) @binding(1) var<storage, read_write> out_data: array<u32>;
@group(0) @binding(2) var<storage, read_write> block_sums: array<u32>;
@group(0) @binding(3) var<storage, read> n_buf: array<u32>;

const TG_SIZE: u32 = 256u;
const BLOCK_ITEMS: u32 = 1024u;

var<workgroup> sums: array<u32, 256>;

@compute @workgroup_size(256)
fn scan_u32_blocks(
    @builtin(local_invocation_index) lid: u32,
    @builtin(workgroup_id) wg: vec3<u32>,
) {
    let n = n_buf[0];
    let base = wg.x * BLOCK_ITEMS + lid * 4u;
    var v0 = 0u;
    var v1 = 0u;
    var v2 = 0u;
    var v3 = 0u;
    if (base + 0u < n) {
        v0 = in_data[base + 0u];
    }
    if (base + 1u < n) {
        v1 = in_data[base + 1u];
    }
    if (base + 2u < n) {
        v2 = in_data[base + 2u];
    }
    if (base + 3u < n) {
        v3 = in_data[base + 3u];
    }
    let t_sum = v0 + v1 + v2 + v3;

    sums[lid] = t_sum;
    workgroupBarrier();

    // Hillis-Steele inclusive scan over 256 values.
    var offset = 1u;
    loop {
        if (offset >= TG_SIZE) {
            break;
        }
        var v = sums[lid];
        if (lid >= offset) {
            v = v + sums[lid - offset];
        }
        workgroupBarrier();
        sums[lid] = v;
        workgroupBarrier();
        offset = offset * 2u;
    }

    let inclusive = sums[lid];
    let exclusive = inclusive - t_sum;
    if (lid == TG_SIZE - 1u) {
        block_sums[wg.x] = inclusive;
    }
    if (base + 0u < n) {
        out_data[base + 0u] = exclusive;
    }
    if (base + 1u < n) {
        out_data[base + 1u] = exclusive + v0;
    }
    if (base + 2u < n) {
        out_data[base + 2u] = exclusive + v0 + v1;
    }
    if (base + 3u < n) {
        out_data[base + 3u] = exclusive + v0 + v1 + v2;
    }
}
