@group(0) @binding(0) var<storage, read> keys_in: array<vec2<u32>>;
@group(0) @binding(1) var<storage, read> vals_in: array<u32>;
@group(0) @binding(2) var<storage, read_write> keys_out: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read_write> vals_out: array<u32>;
@group(0) @binding(4) var<storage, read> offsets: array<u32>;
@group(0) @binding(5) var<storage, read> n_buf: array<u32>;
@group(0) @binding(6) var<storage, read> pass_info: array<u32>;

const TG_SIZE: u32 = 256u;
const TILE_ITEMS: u32 = 4096u;
const ITEMS_PER_THREAD: u32 = 16u;

var<workgroup> digits: array<u32, 4096>;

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
fn radix_scatter_u64(
    @builtin(local_invocation_index) lid: u32,
    @builtin(workgroup_id) wg: vec3<u32>,
) {
    let n = n_buf[0];
    let shift = pass_info[0];
    let bits = pass_info[1];
    let num_tiles = (n + TILE_ITEMS - 1u) / TILE_ITEMS;
    let tile_base = wg.x * TILE_ITEMS;
    let tile_len = min(TILE_ITEMS, n - tile_base);

    for (var k = 0u; k < ITEMS_PER_THREAD; k = k + 1u) {
        let j = k * TG_SIZE + lid;
        if (j < tile_len) {
            digits[j] = radix_digit_u64(keys_in[tile_base + j], shift, bits);
        } else {
            digits[j] = 0xFFFFFFFFu;
        }
    }
    workgroupBarrier();

    let d = lid;
    if (d < (1u << bits)) {
        let base = offsets[d * num_tiles + wg.x];
        var rank = 0u;
        for (var j = 0u; j < TILE_ITEMS; j = j + 1u) {
            if (j >= tile_len) {
                break;
            }
            if (digits[j] == d) {
                let idx = tile_base + j;
                let pos = base + rank;
                keys_out[pos] = keys_in[idx];
                vals_out[pos] = vals_in[idx];
                rank = rank + 1u;
            }
        }
    }
}
