// WGSL port of concorde-gpu/shaders/fuel.metal. Concatenate before a kernel module; the pool binding has the fixed
// index 15 so helper functions need no pointer-to-storage parameters.

const GPU_FUEL_CHUNK: u32 = 256u;

@group(0) @binding(15) var<storage, read_write> fuel_pool: atomic<u32>;

struct GpuFuel {
    left: u32,
    run: u32,
    chunk: u32,
    cmax: u32,
}

fn fuel_begin_chunk(pool_cap: u32, free_steps: u32, chunk: u32) -> GpuFuel {
    let run = min(pool_cap, free_steps);
    return GpuFuel(pool_cap - run, run, 1u, max(chunk, 1u));
}

fn fuel_begin(pool_cap: u32, free_steps: u32) -> GpuFuel {
    return fuel_begin_chunk(pool_cap, free_steps, GPU_FUEL_CHUNK);
}

fn fuel_alive() -> bool {
    return atomicLoad(&fuel_pool) != 0u;
}

fn fuel_drain(f: ptr<function, GpuFuel>) {
    atomicStore(&fuel_pool, 0u);
    (*f).left = 0u;
    (*f).run = 0u;
}

fn fuel_refill(f: ptr<function, GpuFuel>) -> bool {
    let c = min((*f).left, (*f).chunk);
    if (c == 0u) {
        fuel_drain(f);
        return false;
    }
    let old = atomicSub(&fuel_pool, c);
    if (old < c || old >= 0x80000000u) {
        fuel_drain(f);
        return false;
    }
    (*f).left = (*f).left - c;
    (*f).run = c - 1u;
    (*f).chunk = min((*f).chunk * 2u, (*f).cmax);
    return true;
}

fn fuel_take(f: ptr<function, GpuFuel>) -> bool {
    if ((*f).run != 0u) {
        (*f).run = (*f).run - 1u;
        return true;
    }
    return fuel_refill(f);
}
