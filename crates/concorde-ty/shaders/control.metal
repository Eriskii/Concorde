// Control kernels: indirect dispatch planning and tiny fills.

// args = { ceil(count / 256), 1, 1, count } from the GPU count at buffer(0).
kernel void ty_plan(
    device const uint* count [[buffer(0)]],
    device uint*       args  [[buffer(1)]],
    uint i [[thread_position_in_grid]]
) {
    if (i != 0u) return;
    uint c = count[0];
    args[0] = (c + 255u) / 256u;
    args[1] = 1u;
    args[2] = 1u;
    args[3] = c;
}

// buf[0] = value.
kernel void ty_zero1(
    device uint* buf [[buffer(0)]],
    constant uint& value [[buffer(1)]],
    uint i [[thread_position_in_grid]]
) {
    if (i != 0u) return;
    buf[1] = 0u;
    (void)value;
}

// buf[0] = min(buf[0], lim); records `bit` in status[0] if it clamped.
kernel void ty_clamp1(
    device uint* buf [[buffer(0)]],
    device uint* status [[buffer(1)]],
    constant uint& lim [[buffer(2)]],
    constant uint& bit [[buffer(3)]],
    uint i [[thread_position_in_grid]]
) {
    if (i != 0u) return;
    if (buf[0] > lim) { buf[0] = lim; status[0] |= bit; }
}

// Starts the fuel of a command buffer (`Interner::begin_buffer`) in its region of the fuel buffer, `at.x` words in:
// its pool gets the steps the host wrote (`W_POOLV`, at most TY_POOL), or none when the pool of the command buffer
// before it (region at `at.y`, NONE for the first) ran out, so a run stops at the first buffer that ran out (word
// TY_FUEL_W_STOPPED says so).
kernel void ty_fuel_init(
    device uint* fuel [[buffer(0)]],
    constant uint2& at [[buffer(1)]],
    uint i [[thread_position_in_grid]]
) {
    if (i != 0u) return;
    bool stop = at.y != NONE && fuel[at.y + TY_FUEL_W_POOL] == 0u;
    uint pool = min(fuel[at.x + TY_FUEL_W_POOLV], TY_POOL);
    fuel[at.x + TY_FUEL_W_POOL] = stop ? 0u : pool;
    fuel[at.x + TY_FUEL_W_POOL0] = pool;
    fuel[at.x + TY_FUEL_W_STOPPED] = stop ? 1u : 0u;
}
