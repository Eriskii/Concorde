// Control kernels (port of shaders/control.metal).

//=== ty_plan
// Multi-purpose indirect dispatch plan from the GPU count at binding 0 (`args` is 128 u32s = 512 bytes):
//   [0..3] (off 0): tg256 | [4..7] (off 16): tg1024 | [8..11] (off 32): tg_l1 | [12..15] (off 48): tg_add | [64] (off 256): tg1024
@group(0) @binding(0) var<storage, read> g_count: array<u32>;
@group(0) @binding(1) var<storage, read_write> g_args: array<u32>;

@compute @workgroup_size(1)
fn ty_plan(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x != 0u) {
        return;
    }
    let c = ld_g_count(0);
    let tg1024 = (c + 1023u) / 1024u;
    let multi = c > 1024u;
    st_g_args(0u, (c + 255u) / 256u);
    st_g_args(1u, 1u);
    st_g_args(2u, 1u);
    st_g_args(3u, c);
    st_g_args(4u, tg1024);
    st_g_args(5u, 1u);
    st_g_args(6u, 1u);
    st_g_args(7u, 0u);
    if (multi) {
        st_g_args(8u, 1u);
    } else {
        st_g_args(8u, 0u);
    }
    st_g_args(9u, 1u);
    st_g_args(10u, 1u);
    st_g_args(11u, 0u);
    if (multi) {
        st_g_args(12u, tg1024);
    } else {
        st_g_args(12u, 0u);
    }
    st_g_args(13u, 1u);
    st_g_args(14u, 1u);
    st_g_args(15u, 0u);
    st_g_args(64u, tg1024);
}

//=== ty_clamp1
// buf[0] = min(buf[0], lim); records `bit` in status[0] if it clamped.
@group(0) @binding(0) var<storage, read_write> g_buf: array<u32>;
@group(0) @binding(1) var<storage, read_write> g_status: array<u32>;
@group(0) @binding(2) var<storage, read> g_lim: array<u32>;
@group(0) @binding(3) var<storage, read> g_bit: array<u32>;

@compute @workgroup_size(256)
fn ty_clamp1(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x != 0u) {
        return;
    }
    let lim = ld_g_lim(0);
    if (ld_g_buf(0) > lim) {
        st_g_buf(0u, lim);
        st_g_status(0u, ld_g_status(0) | ld_g_bit(0));
    }
}

//=== ty_fuel_init
// Starts the fuel of a command buffer (Interner::begin_buffer) in its region of the fuel buffer, `at.x` words in.
@group(0) @binding(0) var<storage, read_write> g_fuel: array<u32>;
@group(0) @binding(1) var<storage, read> g_at: array<u32>;

@compute @workgroup_size(1)
fn ty_fuel_init(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x != 0u) {
        return;
    }
    let atx = ld_g_at(0);
    let aty = ld_g_at(1);
    let stop = aty != NONE && ld_g_fuel(aty + TY_FUEL_W_POOL) == 0u;
    let pool = min(ld_g_fuel(atx + TY_FUEL_W_POOLV), TY_POOL);
    if (stop) {
        st_g_fuel(atx + TY_FUEL_W_POOL, 0u);
    } else {
        st_g_fuel(atx + TY_FUEL_W_POOL, pool);
    }
    st_g_fuel(atx + TY_FUEL_W_POOL0, pool);
    if (stop) {
        st_g_fuel(atx + TY_FUEL_W_STOPPED, 1u);
    } else {
        st_g_fuel(atx + TY_FUEL_W_STOPPED, 0u);
    }
}
