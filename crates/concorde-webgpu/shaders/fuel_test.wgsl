// Test kernel for fuel.wgsl (concatenated after it). params = [cap, free, chunk, requested steps].

@group(0) @binding(0) var<storage, read_write> out: array<u32>;
@group(0) @binding(1) var<storage, read> params: array<u32>;

@compute @workgroup_size(1)
fn fuel_test() {
    let cap = params[0];
    let free_steps = params[1];
    let chunk = params[2];
    let steps = params[3];
    var f = fuel_begin_chunk(cap, free_steps, chunk);
    var taken = 0u;
    for (var i = 0u; i < steps; i = i + 1u) {
        if (!fuel_take(&f)) {
            break;
        }
        taken = taken + 1u;
    }
    out[0] = taken;
    out[1] = f.left;
    out[2] = f.run;
    out[3] = f.chunk;
    out[4] = select(0u, 1u, fuel_alive());
}
