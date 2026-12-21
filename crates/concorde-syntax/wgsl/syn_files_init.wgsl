// WGSL port of tokens.metal `syn_files_init`.

@group(0) @binding(0) var<storage, read> lo_b: array<u32>;
@group(0) @binding(1) var<storage, read> file_start_b: array<u32>;
@group(0) @binding(2) var<storage, read_write> file_tok_b: array<u32>;
@group(0) @binding(3) var<storage, read_write> file_err_b: array<u32>;
@group(0) @binding(4) var<storage, read> n_buf: array<u32>;
@group(0) @binding(5) var<storage, read> nf_buf: array<u32>;
@group(0) @binding(31) var<storage, read> wgpu_off: array<u32>;

@compute @workgroup_size(64)
fn syn_files_init(@builtin(global_invocation_id) gid: vec3<u32>) {
    let f = gid.x;
    let n = n_buf[wgpu_off[4] >> 2u];
    let n_files = nf_buf[wgpu_off[5] >> 2u];
    if (f > n_files) { return; }
    let tok_target = file_start_b[(wgpu_off[1] >> 2u) + f];
    var a = 0u;
    var b = n;
    loop {
        if (a >= b) { break; }
        let mid = (a + b) >> 1u;
        if (lo_b[(wgpu_off[0] >> 2u) + mid] < tok_target) { a = mid + 1u; } else { b = mid; }
    }
    file_tok_b[(wgpu_off[2] >> 2u) + f] = a;
    if (f < n_files) { file_err_b[(wgpu_off[3] >> 2u) + f] = NONE; }
}
