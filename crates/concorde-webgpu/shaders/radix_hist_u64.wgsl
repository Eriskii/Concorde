@group(0) @binding(0) var<storage, read> keys: array<vec2<u32>>;
@group(0) @binding(1) var<storage, read_write> hist: array<u32>;
@group(0) @binding(2) var<storage, read> n_buf: array<u32>;
@group(0) @binding(3) var<storage, read> pass_info: array<u32>;

const TG_SIZE: u32 = 256u;
const TILE_ITEMS: u32 = 4096u;
const ITEMS_PER_THREAD: u32 = 16u;

var<workgroup> counts: array<atomic<u32>, 256>;

fn radix_digit_u64(key: vec2<u32>, shift: u32, bits: u32) -> u32 {
    var w = 0u;
    if (shift < 32u) {
        w = key.x >> shift;
        if (shift + bits > 32u) {
            w = w | (key.y << (32u - shift));
        }
    } else {
        w = key.y >> (shift - 32u);
    }
    return w & ((1u << bits) - 1u);
}

@compute @workgroup_size(256)
fn radix_hist_u64(
    @builtin(local_invocation_index) lid: u32,
    @builtin(workgroup_id) wg: vec3<u32>,
) {
    atomicStore(&counts[lid], 0u);
    workgroupBarrier();

    let n = n_buf[0];
    let shift = pass_info[0];
    let bits = pass_info[1];
    let num_tiles = (n + TILE_ITEMS - 1u) / TILE_ITEMS;
    let tile_base = wg.x * TILE_ITEMS;
    for (var k = 0u; k < ITEMS_PER_THREAD; k = k + 1u) {
        let i = tile_base + k * TG_SIZE + lid;
        if (i < n) {
            let d = radix_digit_u64(keys[i], shift, bits);
            atomicAdd(&counts[d], 1u);
        }
    }
    workgroupBarrier();

    if (lid < (1u << bits)) {
        hist[lid * num_tiles + wg.x] = atomicLoad(&counts[lid]);
    }
}
