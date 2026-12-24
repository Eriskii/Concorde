@group(0) @binding(0) var<storage, read_write> data: array<u32>;
@group(0) @binding(1) var<storage, read> block_offsets: array<u32>;
@group(0) @binding(2) var<storage, read> n_buf: array<u32>;

const BLOCK_ITEMS: u32 = 1024u;

@compute @workgroup_size(256)
fn scan_u32_add_offsets(
    @builtin(local_invocation_index) lid: u32,
    @builtin(workgroup_id) wg: vec3<u32>,
) {
    let add = block_offsets[wg.x];
    if (add == 0u) {
        return;
    }
    let n = n_buf[0];
    let base = wg.x * BLOCK_ITEMS + lid * 4u;
    if (base + 0u < n) {
        data[base + 0u] = data[base + 0u] + add;
    }
    if (base + 1u < n) {
        data[base + 1u] = data[base + 1u] + add;
    }
    if (base + 2u < n) {
        data[base + 2u] = data[base + 2u] + add;
    }
    if (base + 3u < n) {
        data[base + 3u] = data[base + 3u] + add;
    }
}
