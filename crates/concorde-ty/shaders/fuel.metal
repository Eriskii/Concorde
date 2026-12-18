// Fuel (GPU safety rule 0; `src/fuel.rs`), in steps and in time. After `FUEL_MSL` (concorde-gpu's `GpuFuel`).
//
// Every looping kernel starts one `TyFuel` per thread (`ty_fuel_begin`, its cap in this run) and passes it to
// its helpers as `thread TyFuel* fu`; every loop step of every loop the thread runs charges it (`FUEL_STEP`), so the
// steps of nested loops and helper calls add up to at most the cap. There are no free steps: every step is prepaid in
// runs doubling up to TY_CHUNK from the pool of the command buffer, so all the threads of one command buffer together
// take at most its pool (the host's value, `W_POOLV`, at most TY_POOL), however many there are. A thread that runs out
// empties the pool: every later step of the buffer fails, so every loop of the threads that run after it ends at its
// first step, as if its site's budget were spent (they still write their outputs, in range: no later kernel reads a
// slot nobody wrote), and the next command buffer of the run starts with an empty pool too (`ty_fuel_init`).
//
// A loop also leaves when the budget of its site is spent (`FB_<SITE>`, from the site's class; `f` counts the site's
// steps). Either way the exit is counted in the command buffer's region of the fuel buffer (bound at buffer(30) with
// the region's offset): word 0 = loop exits that ran out, word 1 = the largest site id + 1 that ran out, word
// TY_FUEL_W_POOL = the pool. `lower_headers` fails when word 0 is nonzero or a pool is empty; the results of such a run
// are never used. With TY_FUEL_STATS (`CONCORDE_TY_FUEL_STATS=1`), word TY_FUEL_W_STATS + site holds the most steps one
// thread took at that site, and TY_FUEL_W_KSTATS + kernel the most steps one thread of that kernel took in all.
//
// Loops whose trip count is bounded by a compile-time constant (or by a thread-local count that is) carry a
// `// fuel: bounded` comment instead (checked by `tests/fuel.rs`).

// Every helper that writes caller `thread` memory (including `thread TyFuel*`) must be inlined:
// out-of-line calls writing caller `thread` memory trigger Apple Metal's calling-convention bug (docs/GPU-SAFETY.md).
#define TY_INLINE __attribute__((always_inline)) inline

struct TyFuel {
    GpuFuel g;
    device atomic_uint* buf;  // the command buffer's region of the fuel buffer
    uint cap;
    uint kix;  // the kernel's index in `fuel::KERNELS` (TY_K_<kernel>)
};

// The fuel of one thread of the kernel with index `kix` (`TY_K_<kernel>`): the run's cap of the kernel, which the host
// wrote into the command buffer's region (`W_CAPS`, tight or wide), and at most `cap` (`TY_CAP_<kernel>`).
TY_INLINE TyFuel ty_fuel_begin(device atomic_uint* buf, uint kix, uint cap) {
    cap = min(cap, atomic_load_explicit(&buf[TY_FUEL_W_CAPS + kix], memory_order_relaxed));
    TyFuel t;
    t.g = fuel_begin_chunk(&buf[TY_FUEL_W_POOL], cap, 0u, TY_CHUNK);
    t.buf = buf;
    t.cap = cap;
    t.kix = kix;
    return t;
}

TY_INLINE void fuel_out(device atomic_uint* buf, uint site) {
    atomic_fetch_add_explicit(&buf[0], 1u, memory_order_relaxed);
    atomic_fetch_max_explicit(&buf[1], site + 1u, memory_order_relaxed);
}

#if TY_FUEL_STATS
TY_INLINE void fuel_note(thread TyFuel* fu, uint site, uint f) {
    device atomic_uint* m = &fu->buf[TY_FUEL_W_STATS + site];
    if (f > atomic_load_explicit(m, memory_order_relaxed)) atomic_fetch_max_explicit(m, f, memory_order_relaxed);
    uint taken = fu->cap - (fu->g.left + fu->g.run);
    device atomic_uint* k = &fu->buf[TY_FUEL_W_KSTATS + fu->kix];
    if (taken > atomic_load_explicit(k, memory_order_relaxed))
        atomic_fetch_max_explicit(k, taken, memory_order_relaxed);
}
#else
TY_INLINE void fuel_note(thread TyFuel* fu, uint site, uint f) {}
#endif

struct TyTake {
    TyFuel tf;
    bool ok;
};

// Out-of-line slow path (refill from pool / exhaustion): takes and returns `TyFuel` by value (never a `thread`
// pointer/ref — docs/GPU-SAFETY.md), so every loop inlines only the 2-instruction fast path.
__attribute__((noinline)) TyTake ty_fuel_slow(TyFuel tf, bool spent, uint site) {
    TyTake r;
    r.tf = tf;
    r.ok = true;
    if (spent || !fuel_refill(r.tf.g)) {
        fuel_out(r.tf.buf, site);
        r.ok = false;
    }
    return r;
}

TY_INLINE bool ty_fuel_take(thread TyFuel* fu, bool spent, uint site) {
    if (!spent && fu->g.run != 0u) {
        fu->g.run--;
        return true;
    }
    TyTake r = ty_fuel_slow(*fu, spent, site);
    *fu = r.tf;
    return r.ok;
}

// The first statement of a loop body: one more step at site S (`f` counts them, starting at 0), charged to the
// thread's fuel `fu`; leaves the loop when the site's budget is spent or the thread's fuel is gone.
#define FUEL_STEP(fu, f, S)                                         \
    if (!ty_fuel_take((fu), ++(f) > FB_##S, FS_##S)) break;         \
    fuel_note((fu), FS_##S, (f))
