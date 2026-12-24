// WGSL port of arena.metal `syn_deep_queue`.

@group(0) @binding(0) var<storage, read> p_head_b: array<u32>;
@group(0) @binding(1) var<storage, read> p_pref_b: array<u32>;
@group(0) @binding(2) var<storage, read> p_tok_b: array<u32>;
@group(0) @binding(3) var<storage, read> p_thi_b: array<u32>;
@group(0) @binding(4) var<storage, read> S_b: array<u32>;
@group(0) @binding(5) var<storage, read_write> uq_b: array<u32>;
@group(0) @binding(6) var<storage, read_write> ctl: array<atomic<u32>>;
@group(0) @binding(7) var<storage, read> p_b: array<u32>;
@group(0) @binding(31) var<storage, read> wgpu_off: array<u32>;

const CTL_SLOT: u32 = 6u;

fn ctl_pos(k: u32) -> u32 {
    return (wgpu_off[CTL_SLOT] >> 2u) + k;
}

struct GpuFuel {
    left: u32,
    run: u32,
    chunk: u32,
    cmax: u32,
}

fn fuel_begin_chunk(cap: u32, free_steps: u32, chunk: u32) -> GpuFuel {
    let run = min(cap, free_steps);
    return GpuFuel(cap - run, run, 1u, max(chunk, 1u));
}

fn fuel_drain(f: ptr<function, GpuFuel>) {
    atomicStore(&ctl[ctl_pos(CTL_POOL)], 0u);
    (*f).left = 0u;
    (*f).run = 0u;
}

fn fuel_refill(f: ptr<function, GpuFuel>) -> bool {
    let c = min((*f).left, (*f).chunk);
    if (c == 0u) {
        fuel_drain(f);
        return false;
    }
    let old = atomicSub(&ctl[ctl_pos(CTL_POOL)], c);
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

@compute @workgroup_size(256)
fn syn_deep_queue(@builtin(global_invocation_id) gid: vec3<u32>) {
    let r = gid.x;
    let po = wgpu_off[7] >> 2u;
    let pool_cap = p_b[po];
    let unit_cap = p_b[po + 1u];
    let count_only = p_b[po + 2u];
    let rank_fuel = p_b[po + 3u];
    let co = wgpu_off[6] >> 2u;
    let used = min(atomicLoad(&ctl[co + CTL_CHUNK]) * CHUNK, pool_cap);
    if (r >= used) { return; }
    let head = p_head_b[(wgpu_off[0] >> 2u) + r];
    let kind = head & 0xFFFFu;
    if (head == 0u || kind < BODY_KIND_FIRST || kind > BODY_KIND_LAST) { return; }
    let t = p_tok_b[(wgpu_off[2] >> 2u) + r];
    var j = 0u;
    var q = p_pref_b[(wgpu_off[1] >> 2u) + r];
    var gf = fuel_begin_chunk(0xFFFFFFFFu, WALK_FREE, WALK_CHUNK);
    var fuel = rank_fuel;
    loop {
        if (q == NONE) { break; }
        if (p_tok_b[(wgpu_off[2] >> 2u) + q] != t) { break; }
        if (fuel == 0u) {
            atomicStore(&ctl[co + CTL_OVERFLOW], 1u);
            return;
        }
        fuel = fuel - 1u;
        if (!fuel_take(&gf)) {
            atomicAdd(&ctl[co + CTL_FUEL], 1u);
            return;
        }
        j = j + 1u;
        q = p_pref_b[(wgpu_off[1] >> 2u) + q];
    }
    let hi = p_thi_b[(wgpu_off[3] >> 2u) + r];
    let so = wgpu_off[4] >> 2u;
    if (S_b[so + hi] - (S_b[so + t] + j) != 1u) { return; }
    if (count_only != 0u) {
        atomicAdd(&ctl[co + CTL_PROBE], 1u);
        return;
    }
    let slot = atomicAdd(&ctl[co + CTL_QTAIL], 1u);
    if (slot < unit_cap) {
        let u = (wgpu_off[5] >> 2u) + slot * 4u;
        uq_b[u] = t;
        uq_b[u + 1u] = hi;
        uq_b[u + 2u] = r;
        uq_b[u + 3u] = ENTRY_BODY_BASE + (kind - BODY_KIND_FIRST);
    }
}
