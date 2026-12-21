// Shared WGSL fuel helpers (port of shaders/fuel.metal and concorde-gpu/shaders/fuel.metal).
// A kernel module that loops with fuel declares @group(0) @binding(30) var<storage, read_write> g_fu: array<atomic<u32>>;
// before including this section.

//=== h:fuel
struct TyFuel {
    left: u32,
    run: u32,
    chunk: u32,
    cmax: u32,
    cap: u32,
    kix: u32,
}

fn fuel_out(site: u32) {
    aadd_g_fu(0u, 1u);
    amax_g_fu(1u, site + 1u);
}

fn fuel_note(fu: ptr<function, TyFuel>, site: u32, f: u32) {
    if (TY_FUEL_STATS != 0u) {
        let m = TY_FUEL_W_STATS + site;
        if (f > ald_g_fu(m)) {
            amax_g_fu(m, f);
        }
        let taken = (*fu).cap - ((*fu).left + (*fu).run);
        let k = TY_FUEL_W_KSTATS + (*fu).kix;
        if (taken > ald_g_fu(k)) {
            amax_g_fu(k, taken);
        }
    }
}

fn fuel_drain(fu: ptr<function, TyFuel>) {
    ast_g_fu(TY_FUEL_W_POOL, 0u);
    (*fu).left = 0u;
    (*fu).run = 0u;
}

fn fuel_refill(fu: ptr<function, TyFuel>) -> bool {
    let c = min((*fu).left, (*fu).chunk);
    if (c == 0u) {
        fuel_drain(fu);
        return false;
    }
    let old = asub_g_fu(TY_FUEL_W_POOL, c);
    if (old < c || old >= 0x80000000u) {
        fuel_drain(fu);
        return false;
    }
    (*fu).left = (*fu).left - c;
    (*fu).run = c - 1u;
    (*fu).chunk = min((*fu).chunk * 2u, (*fu).cmax);
    return true;
}

fn ty_fuel_take(fu: ptr<function, TyFuel>, spent: bool, site: u32) -> bool {
    if (!spent && (*fu).run != 0u) {
        (*fu).run = (*fu).run - 1u;
        return true;
    }
    if (spent || !fuel_refill(fu)) {
        fuel_out(site);
        return false;
    }
    return true;
}

// One loop step: f += 1, then the site budget and the thread's fuel (replaces FUEL_STEP(fu, f, S) in MSL).
fn fuel_step(fu: ptr<function, TyFuel>, f: ptr<function, u32>, site: u32, budget: u32) -> bool {
    *f = *f + 1u;
    if (!ty_fuel_take(fu, *f > budget, site)) {
        return false;
    }
    fuel_note(fu, site, *f);
    return true;
}

fn ty_fuel_begin(kix: u32, cap: u32) -> TyFuel {
    let c = min(cap, ald_g_fu(TY_FUEL_W_CAPS + kix));
    var t: TyFuel;
    t.left = c;
    t.run = 0u;
    t.chunk = 1u;
    t.cmax = max(TY_CHUNK, 1u);
    t.cap = c;
    t.kix = kix;
    return t;
}
