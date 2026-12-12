// Fuel in time, not just in steps (docs/GPU-SAFETY.md). Every loop step of a kernel thread goes through one
// `GpuFuel` that lives in the thread, so the steps of nested loops add up instead of multiplying:
// - `left`: the steps the thread may still take in all its loops together (its cap: the latency of one thread);
// - its first `free` steps are its own; after that it prepays steps from `pool`, a word of device memory shared by the
//   command buffer (the steps all threads take beyond their free ones: the throughput), in runs that double from 1 up
//   to its chunk (GPU_FUEL_CHUNK, or its own with `fuel_begin_chunk`): a thread that takes s steps beyond its free ones
//   prepays fewer than 2s (and s exactly for one or two), with about log2(s) atomics until runs reach the chunk. A
//   library that defines FUEL_FIXED_RUNS prepays the whole chunk every time instead (the resolver: its `cap::CHUNK`
//   says why). With no free steps every step is prepaid, so all the threads of a command buffer together take at most
//   the pool, however many there are;
// - a thread that runs out empties the pool, so every later charge stops at once, and so does every thread that
//   checks `fuel_alive` when it starts: one command buffer holds at most one dispatch of runaway threads.
// Running out always fails the stage (the host reads the pool and the stage's status words).

#define GPU_FUEL_CHUNK 256u

struct GpuFuel {
    device atomic_uint* pool;
    // Steps still to take after the current run (of the cap), and steps left in the current run (free or prepaid):
    // the common step is one decrement and one test.
    uint left;
    uint run;
    // The next run to prepay (doubling from 1) and the largest.
    uint chunk;
    uint cmax;
};

inline GpuFuel fuel_begin_chunk(device atomic_uint* pool, uint cap, uint free_steps, uint chunk) {
    GpuFuel f;
    f.pool = pool;
    f.run = min(cap, free_steps);
    f.left = cap - f.run;
#ifdef FUEL_FIXED_RUNS
    f.chunk = max(chunk, 1u);
#else
    f.chunk = 1u;
#endif
    f.cmax = max(chunk, 1u);
    return f;
}

inline GpuFuel fuel_begin(device atomic_uint* pool, uint cap, uint free_steps) {
    return fuel_begin_chunk(pool, cap, free_steps, GPU_FUEL_CHUNK);
}

// Whether the command buffer's pool still has fuel (an emptied pool means some thread ran out).
inline bool fuel_alive(device atomic_uint* pool) {
    return atomic_load_explicit(pool, memory_order_relaxed) != 0u;
}

// The thread ran out: empty the pool so the rest of the command buffer stops too.
inline void fuel_drain(thread GpuFuel& f) {
    atomic_store_explicit(f.pool, 0u, memory_order_relaxed);
    f.left = 0u;
    f.run = 0u;
}

// The current run is spent: prepay the next run from the pool (at most what the cap leaves), and double the one after
// (up to the chunk). Pools stay below 2^31, so an old value above that is a pool that some thread drained below zero
// just before it was emptied.
inline bool fuel_refill(thread GpuFuel& f) {
    uint c = min(f.left, f.chunk);
    if (c == 0u) {
        fuel_drain(f);
        return false;
    }
    uint old = atomic_fetch_sub_explicit(f.pool, c, memory_order_relaxed);
    if (old < c || old >= 0x80000000u) {
        fuel_drain(f);
        return false;
    }
    f.left -= c;
    f.run = c - 1u;
#ifndef FUEL_FIXED_RUNS
    f.chunk = min(f.chunk * 2u, f.cmax);
#endif
    return true;
}

// One more loop step: true while the thread may take it.
inline bool fuel_take(thread GpuFuel& f) {
    if (f.run != 0u) {
        f.run--;
        return true;
    }
    return fuel_refill(f);
}
