// Fuel (GPU safety rule 0; `src/fuel.rs`). Every loop of every kernel counts its steps against the budget of its site
// (`FB_<SITE>`, from the site's class) and leaves the loop when the budget is spent, counting the event in the fuel
// buffer `fu` (bound at buffer(30)): word 0 = loop exits that ran out, word 1 = the largest site id + 1 that ran out.
// `lower_headers` fails when word 0 is nonzero; the results of such a run are never used. With TY_FUEL_STATS
// (`CONCORDE_TY_FUEL_STATS=1`), word TY_FUEL_W_STATS + site holds the most steps one thread took at that site.
//
// Loops whose trip count is bounded by a compile-time constant (or by a thread-local count that is) carry a
// `// fuel: bounded` comment instead (checked by `tests/fuel.rs`).

inline void fuel_out(device atomic_uint* fu, uint site) {
    atomic_fetch_add_explicit(&fu[0], 1u, memory_order_relaxed);
    atomic_fetch_max_explicit(&fu[1], site + 1u, memory_order_relaxed);
}

#if TY_FUEL_STATS
inline void fuel_note(device atomic_uint* fu, uint site, uint f) {
    device atomic_uint* m = &fu[TY_FUEL_W_STATS + site];
    if (f > atomic_load_explicit(m, memory_order_relaxed)) atomic_fetch_max_explicit(m, f, memory_order_relaxed);
}
#else
inline void fuel_note(device atomic_uint* fu, uint site, uint f) {}
#endif

// The first statement of a loop body: one more step at site S (`f` counts them, starting at 0); leaves the loop when
// the site's budget is spent.
#define FUEL_STEP(fu, f, S)                                  \
    if (++(f) > FB_##S) { fuel_out((fu), FS_##S); break; } \
    fuel_note((fu), FS_##S, (f))
