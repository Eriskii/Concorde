// Kernels of the chunked lexer. A file is cut into chunks that start just after a newline, about `k` bytes apart;
// slots number them. Phases: starts -> count (each chunk, assuming a clean entry) -> chain (fixes the chunks that
// really start inside a string or comment) -> scan of the per-slot counts -> emit.

constant uint NONE = 0xFFFFFFFFu;
// Per-thread GPU safety caps (docs/GPU-SAFETY.md): a single chunk, prologue or serial chain exceeding these sets
// `LEX_STATUS_FUEL` in `status[0]` so the host falls back to the CPU twin instead of running an unbounded loop.
constant uint MAX_CHUNK_BYTES = 65536u;
constant uint MAX_PROLOGUE_BYTES = 16384u;
constant uint MAX_SKIP_SLOTS = 4096u;
constant uint MAX_CHAIN_BYTES = 65536u;
constant uint MAX_CHAIN_STEPS = 8192u;
constant uint LEX_STATUS_FUEL = 4u;

struct LexParams {
    uint n_files;
    uint n_slots;
    uint k;
    uint n_src;
    uint tok_cap;
};

// Largest file index f with slot_lo[f] <= slot.
inline uint file_of_slot(device const uint* slot_lo, uint n_files, uint slot) {
    uint lo = 0u, hi = n_files;
    while (lo + 1u < hi) {
        uint mid = (lo + hi) >> 1;
        if (slot_lo[mid] <= slot) lo = mid; else hi = mid;
    }
    return lo;
}

// Next non-empty slot start in [from, last), capped to `MAX_SKIP_SLOTS` slots. Returns `NONE` if the cap is hit
// before reaching `last`.
inline uint next_start(device const uint* slot_s, uint from, uint last, uint fallback) {
    uint lim = min(last, from + MAX_SKIP_SLOTS);
    for (uint k = from; k < lim; k++) {
        uint v = slot_s[k];
        if (v != NONE) return v;
    }
    return lim < last ? NONE : fallback;
}

// Smallest slot in [k, last) whose bit is set in the bitmap `bad`, or `last`. Charges each bitmap word read to
// `steps` so `LEX_CHAIN` stays bounded even across huge clean files.
__attribute__((always_inline)) inline uint next_bad(device const uint* bad, uint k, uint last, thread uint& steps) {
    while (k < last) {
        if (++steps > MAX_CHAIN_STEPS) return last;
        uint w = bad[k >> 5] >> (k & 31u);
        if (w != 0u) return min(k + ctz(w), last);
        k = (k | 31u) + 1u;
    }
    return last;
}

// The chunked lexer in one kernel (one pipeline compiles once), selected by `mode`:
//   LEX_STARTS  one thread per slot: where each chunk starts.
//   LEX_COUNT   one thread per slot: count each chunk's tokens assuming a clean entry, and note its exit state. A
//               chunk that ends inside a string or comment sets its bit in `bad`.
//   LEX_CHAIN   one thread per file: the chunks after a `bad` one really start inside that construct. Walk them
//               until the state is clean again, recounting each; everything else keeps its count from LEX_COUNT.
//   LEX_EMIT    one thread per slot: lex the chunk from its true entry state and write its tokens, starting at
//               `slot_cnt[slot]`, which by now holds the exclusive scan of the counts.
constant uint LEX_STARTS = 0u;
constant uint LEX_COUNT = 1u;
constant uint LEX_CHAIN = 2u;
constant uint LEX_EMIT = 3u;

kernel void lex_main(
    device const uchar* src [[buffer(0)]],
    device const uchar* ut [[buffer(1)]],
    device const uint* file_start [[buffer(2)]],
    device const uint* slot_lo [[buffer(3)]],
    device uint* slot_s [[buffer(4)]],
    device uint* slot_ce [[buffer(5)]],
    device uint* slot_cnt [[buffer(6)]],
    device uint4* p1_exit [[buffer(7)]],
    device uint4* entry [[buffer(8)]],
    device atomic_uint* bad [[buffer(9)]],
    device uchar* t_kind [[buffer(10)]],
    device uchar* t_flags [[buffer(11)]],
    device uint* t_lo [[buffer(12)]],
    device uint* t_hi [[buffer(13)]],
    device uint* t_aux [[buffer(14)]],
    constant LexParams& P [[buffer(15)]],
    constant uint& mode [[buffer(16)]],
    device atomic_uint* status [[buffer(17)]],
    uint gid [[thread_position_in_grid]]
) {
    bool per_file = mode == LEX_CHAIN;
    if (gid >= (per_file ? P.n_files : P.n_slots)) return;
    if (mode != LEX_STARTS && (atomic_load_explicit(&status[0], memory_order_relaxed) & LEX_STATUS_FUEL) != 0u) {
        return;
    }
    uint f = per_file ? gid : file_of_slot(slot_lo, P.n_files, gid);
    uint a = file_start[f], b = file_start[f + 1u];
    uint first = per_file ? slot_lo[f] : gid;
    uint last = per_file ? slot_lo[f + 1u] : gid + 1u;

    if (mode == LEX_STARTS) {
        uint j = gid - slot_lo[f];
        uint r = a;
        if (j != 0u) {
            uint wlo = a + j * P.k;
            uint whi = min(wlo + P.k, b);
            r = NONE;
            for (uint q = whi; q > wlo; q--) {
                if (src[q - 1u] == '\n') {
                    r = q < b ? q : NONE;
                    break;
                }
            }
        }
        slot_s[gid] = r;
        return;
    }

    uint chain_bytes = 0u;
    uint chain_steps = 0u;
    uint4 st = mode == LEX_EMIT ? entry[first] : uint4(0u);
    uint k = first;
    while (k < last) {
        if (per_file && (st.x & 0xFFu) == CLS_CLEAN) {
            // Slots up to the next `bad` one keep their counts. That slot itself entered clean, so its exit state
            // is the one LEX_COUNT found.
            uint nb = next_bad(reinterpret_cast<device const uint*>(bad), k, last, chain_steps);
            if (chain_steps > MAX_CHAIN_STEPS) {
                atomic_fetch_or_explicit(&status[0], LEX_STATUS_FUEL, memory_order_relaxed);
                break;
            }
            if (nb >= last) break;
            st = p1_exit[nb];
            k = nb + 1u;
            continue;
        }
        if (per_file && ++chain_steps > MAX_CHAIN_STEPS) {
            atomic_fetch_or_explicit(&status[0], LEX_STATUS_FUEL, memory_order_relaxed);
            break;
        }
        uint s0 = slot_s[k];
        if (s0 == NONE) {
            if (mode == LEX_COUNT) {
                slot_ce[k] = NONE;
                slot_cnt[k] = 0u;
                p1_exit[k] = uint4(0u);
                entry[k] = uint4(0u);
            }
            k++;
            continue;
        }
        uint ce;
        if (mode == LEX_COUNT) {
            ce = next_start(slot_s, k + 1u, slot_lo[f + 1u], b);
            if (ce == NONE) {
                slot_ce[k] = NONE;
                slot_cnt[k] = 0u;
                p1_exit[k] = uint4(0u);
                entry[k] = uint4(0u);
                atomic_fetch_or_explicit(&status[0], LEX_STATUS_FUEL, memory_order_relaxed);
                return;
            }
        } else {
            ce = slot_ce[k];
        }
        if (mode != LEX_CHAIN && k == slot_lo[f]) {
            Src whole = {src, ut, b, min(b, a + MAX_PROLOGUE_BYTES)};
            bool fuel_hit = false;
            s0 = file_prologue(whole, a, fuel_hit);
            if (fuel_hit) {
                if (mode == LEX_COUNT) {
                    slot_ce[k] = NONE;
                    slot_cnt[k] = 0u;
                    p1_exit[k] = uint4(0u);
                    entry[k] = uint4(0u);
                }
                atomic_fetch_or_explicit(&status[0], LEX_STATUS_FUEL, memory_order_relaxed);
                return;
            }
        }
        uint span = ce > s0 ? ce - s0 : 0u;
        if (span > MAX_CHUNK_BYTES) {
            if (mode == LEX_COUNT) {
                slot_ce[k] = ce;
                slot_cnt[k] = 0u;
                p1_exit[k] = uint4(0u);
                entry[k] = uint4(0u);
            }
            atomic_fetch_or_explicit(&status[0], LEX_STATUS_FUEL, memory_order_relaxed);
            return;
        }
        if (per_file) {
            chain_bytes += span;
            if (chain_bytes > MAX_CHAIN_BYTES) {
                atomic_fetch_or_explicit(&status[0], LEX_STATUS_FUEL, memory_order_relaxed);
                break;
            }
        }
        Src s = {src, ut, b, ce};
        Emit e;
        e.kind = t_kind;
        e.flags = t_flags;
        e.lo = t_lo;
        e.hi = t_hi;
        e.aux = t_aux;
        e.on = mode == LEX_EMIT;
        e.cap = P.tok_cap;
        e.base = e.on ? slot_cnt[k] : 0u;
        RangeResult r = lex_range(s, e, st, s0);
        if (mode == LEX_COUNT) {
            slot_ce[k] = ce;
            slot_cnt[k] = r.count;
            p1_exit[k] = r.exit;
            entry[k] = uint4(0u);
            if ((r.exit.x & 0xFFu) != CLS_CLEAN) atomic_fetch_or_explicit(&bad[k >> 5], 1u << (k & 31u), memory_order_relaxed);
        } else if (mode == LEX_CHAIN) {
            entry[k] = st;
            slot_cnt[k] = r.count;
            st = r.exit;
        }
        k++;
    }
}
