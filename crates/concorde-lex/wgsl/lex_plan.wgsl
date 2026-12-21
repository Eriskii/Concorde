// Indirect dispatch planning. Port of lex_plan in shaders/lex_misc.metal.

@group(0) @binding(0) var<storage, read_write> n_tokens_buf: array<u32>;
@group(0) @binding(1) var<storage, read_write> args_buf: array<u32>;
@group(0) @binding(2) var<storage, read> range_buf: array<u32>;
@group(0) @binding(3) var<storage, read_write> status_buf: array<u32>;
@group(0) @binding(4) var<storage, read> cap_buf: array<u32>;
@group(0) @binding(31) var<storage, read> wgpu_off: array<u32>;

@compute @workgroup_size(1)
fn lex_plan(@builtin(global_invocation_id) gid3: vec3<u32>) {
    if (gid3.x != 0u) {
        return;
    }
    let nb = wgpu_off[0u] >> 2u;
    let ab = wgpu_off[1u] >> 2u;
    let range = range_buf[wgpu_off[2u] >> 2u];
    let sb = wgpu_off[3u] >> 2u;
    let cap = cap_buf[wgpu_off[4u] >> 2u];
    if ((status_buf[sb] & 4u) != 0u) {
        n_tokens_buf[nb] = 0u;
        args_buf[ab + 0u] = 0u;
        args_buf[ab + 1u] = 1u;
        args_buf[ab + 2u] = 1u;
        args_buf[ab + 3u] = 0u;
        args_buf[ab + 4u] = 1u;
        args_buf[ab + 5u] = 1u;
        return;
    }
    var n = n_tokens_buf[nb];
    if (n > cap) {
        status_buf[sb] = status_buf[sb] | 2u;
        status_buf[sb + 3u] = n;
        n = cap;
        n_tokens_buf[nb] = n;
    }
    let nr = (n + range - 1u) / range;
    args_buf[ab + 0u] = (n + 255u) / 256u;
    args_buf[ab + 1u] = 1u;
    args_buf[ab + 2u] = 1u;
    args_buf[ab + 3u] = (nr + 255u) / 256u;
    args_buf[ab + 4u] = 1u;
    args_buf[ab + 5u] = 1u;
}
