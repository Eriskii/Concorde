// WGSL port of radix.metal. Shared tile layout: 2048 items per workgroup of 256 threads (8 per thread), 8 KiB of
// workgroup memory for scatter (the Metal version uses 4096-item tiles and SIMD ballots).
// Histogram layout is unchanged: hist[digit * num_tiles + tile].

@group(0) @binding(0) var<storage, read> keys: array<u32>;
@group(0) @binding(1) var<storage, read_write> hist: array<u32>;
@group(0) @binding(2) var<storage, read> n_buf: array<u32>;
@group(0) @binding(3) var<storage, read> pass_info: array<u32>; // [shift, bits]

const TG_SIZE: u32 = 256u;
const TILE_ITEMS: u32 = 4096u;
const ITEMS_PER_THREAD: u32 = 16u;

var<workgroup> counts: array<atomic<u32>, 256>;

@compute @workgroup_size(256)
fn radix_hist_u32(
    @builtin(local_invocation_index) lid: u32,
    @builtin(workgroup_id) wg: vec3<u32>,
) {
    atomicStore(&counts[lid], 0u);
    workgroupBarrier();

    let n = n_buf[0];
    let shift = pass_info[0];
    let bits = pass_info[1];
    let mask = (1u << bits) - 1u;
    let num_tiles = (n + TILE_ITEMS - 1u) / TILE_ITEMS;
    let tile_base = wg.x * TILE_ITEMS;
    for (var k = 0u; k < ITEMS_PER_THREAD; k = k + 1u) {
        let i = tile_base + k * TG_SIZE + lid;
        if (i < n) {
            let d = (keys[i] >> shift) & mask;
            atomicAdd(&counts[d], 1u);
        }
    }
    workgroupBarrier();

    if (lid < (1u << bits)) {
        hist[lid * num_tiles + wg.x] = atomicLoad(&counts[lid]);
    }
}
