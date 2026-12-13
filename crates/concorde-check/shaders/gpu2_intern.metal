// K1, bulk hash-consing by levels (`src/gpu2/intern.rs` is the twin, pass for pass). One thread per request (or per
// base entry); every loop step of a thread is charged to its `GpuFuel` (no free steps, the command buffer's pool), and
// a thread that runs out sets `ST_FUEL` and still writes its outputs: the host then interns on the CPU twin.
// No out-of-line functions.

#define I_EMPTY 0xFFFFFFFFu
#define I_NEW 0x80000000u
#define I_LIST_BIT 0x40000000u
#define I_CONST_TAG 0x80000000u
#define WR_PLAIN 0u
#define WR_CONST 3u
#define KIND_TY 0u
#define KIND_LIST 1u
#define ST_FULL 1u
#define ST_LONG 2u
#define ST_FUEL 4u

struct IParams {
    uint mask;
    uint nt;        // base types
    uint nl;        // base lists
    uint level;
    uint n_req;
    uint cap;       // steps per thread
    uint max_words;
    uint max_probe;
    uint nt_new0;   // first new type id (the base's count)
    uint np_new0;   // the base pool's length
    uint n_levels;
    uint pad;
};

inline uint i_mix(uint h, uint w) {
    uint x = (h ^ w) * 0x9E3779B1u;
    return x ^ (x >> 15);
}

inline uint i_hash_start(uint kind, uint len) { return i_mix(0x811C9DC5u, (kind << 16) | len); }

inline uint i_hash_word(uint h, uint v, uint nw) { return i_mix(h, v + nw * 0x632BE5ABu); }

kernel void g2i_fill(device uint* table [[buffer(0)]], device uint* rep [[buffer(1)]],
                     constant uint& n [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < n) {
        table[i] = I_EMPTY;
        rep[i] = I_EMPTY;
    }
}

// Indirect arguments of every level's dispatches (groups of 64 threads), from the level offsets on the GPU.
kernel void g2i_plan(device const uint* lvl [[buffer(0)]], device uint* args [[buffer(1)]],
                     constant IParams& p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i != 0u) return;
    for (uint l = 0u; l < p.n_levels && l < 64u; l++) {
        uint n = lvl[l + 1u] - lvl[l];
        args[3u * l] = (n + 63u) / 64u;
        args[3u * l + 1u] = 1u;
        args[3u * l + 2u] = 1u;
    }
}

// The base's types and lists into the table; equal keys keep the smallest id.
kernel void g2i_base(device const uint* ents [[buffer(0)]], device const uint* pool [[buffer(1)]],
                     device const uint* lists [[buffer(2)]], device atomic_uint* table [[buffer(3)]],
                     device atomic_uint* status [[buffer(4)]], constant IParams& p [[buffer(5)]],
                     device atomic_uint* fpool [[buffer(30)]], uint k [[thread_position_in_grid]]) {
    if (k == 0u || k >= p.nt + p.nl) return;
    GpuFuel f = fuel_begin_chunk(fpool, p.cap, 0u, 16u);
    uint kind, len, val, at;
    bool is_list = k >= p.nt;
    if (!is_list) {
        kind = KIND_TY; len = 3u; val = k; at = 4u * k;
    } else {
        uint l = lists[k - p.nt];
        kind = KIND_LIST; len = pool[l - 1u]; val = I_LIST_BIT | l; at = l;
    }
    if (len > p.max_words) { atomic_fetch_or_explicit(status, ST_LONG, memory_order_relaxed); return; }
    device const uint* words = is_list ? (pool + at) : (ents + at);
    uint h = i_hash_start(kind, len);
    for (uint j = 0u; j < len; j++) {
        if (!fuel_take(f)) { atomic_fetch_or_explicit(status, ST_FUEL, memory_order_relaxed); return; }
        h = i_hash_word(h, words[j], 0u);
    }
    uint s = h & p.mask;
    for (uint probe = 0u; probe < p.max_probe; probe++) {
        if (!fuel_take(f)) { atomic_fetch_or_explicit(status, ST_FUEL, memory_order_relaxed); return; }
        uint cur = atomic_load_explicit(&table[s], memory_order_relaxed);
        if (cur == I_EMPTY) {
            uint expected = I_EMPTY;
            if (atomic_compare_exchange_weak_explicit(&table[s], &expected, val, memory_order_relaxed,
                                                      memory_order_relaxed)) {
                return;
            }
            if (expected == I_EMPTY) { probe--; continue; }  // a spurious failure: the same slot again
            cur = expected;
        }
        // Base slots only: compare with the occupant's words.
        bool eq;
        if ((cur & I_LIST_BIT) != 0u) {
            uint l2 = cur & ~I_LIST_BIT;
            eq = is_list && pool[l2 - 1u] == len;
            for (uint j = 0u; eq && j < len; j++) {
                if (!fuel_take(f)) { atomic_fetch_or_explicit(status, ST_FUEL, memory_order_relaxed); return; }
                eq = pool[l2 + j] == words[j];
            }
        } else {
            eq = !is_list;
            for (uint j = 0u; eq && j < 3u; j++) eq = ents[4u * cur + j] == words[j];
        }
        if (eq) {
            atomic_fetch_min_explicit(&table[s], val, memory_order_relaxed);
            return;
        }
        s = (s + 1u) & p.mask;
    }
    atomic_fetch_or_explicit(status, ST_FULL, memory_order_relaxed);
}

// Pass 1: each word becomes its key word (plain, base id, or new term) for the requests of `p.level`.
kernel void g2i_resolve(device const uint* off [[buffer(0)]], device const uint* len [[buffer(1)]],
                        device const uint* words [[buffer(2)]], device const uchar* wref [[buffer(3)]],
                        device const uint* order [[buffer(4)]], device const uint* lvl [[buffer(5)]],
                        device const uint* canon [[buffer(6)]], device uint* rw [[buffer(7)]],
                        device uchar* rnew [[buffer(8)]], device atomic_uint* status [[buffer(9)]],
                        constant IParams& p [[buffer(10)]], device atomic_uint* fpool [[buffer(30)]],
                        uint i [[thread_position_in_grid]]) {
    uint lo = lvl[p.level];
    if (i >= lvl[p.level + 1u] - lo) return;
    uint r = order[lo + i];
    uint o = off[r], n = len[r];
    if (n > p.max_words) { atomic_fetch_or_explicit(status, ST_LONG, memory_order_relaxed); return; }
    GpuFuel f = fuel_begin_chunk(fpool, p.cap, 0u, 16u);
    for (uint k = o; k < o + n; k++) {
        if (!fuel_take(f)) { atomic_fetch_or_explicit(status, ST_FUEL, memory_order_relaxed); return; }
        uint w = words[k];
        uint t = wref[k];
        uint v = w, nw = 0u;
        if (t != WR_PLAIN) {
            uint c = canon[w];
            if ((c & I_NEW) != 0u) {
                v = c & ~I_NEW;
                nw = t == WR_CONST ? 2u : 1u;
            } else {
                v = t == WR_CONST ? (I_CONST_TAG | c) : c;
            }
        }
        rw[k] = v;
        rnew[k] = uchar(nw);
    }
}

// Pass 2: hash, probe, insert; equal new terms keep the smallest request as the slot's representative.
kernel void g2i_insert(device const uchar* kind [[buffer(0)]], device const uint* off [[buffer(1)]],
                       device const uint* len [[buffer(2)]], device const uint* order [[buffer(3)]],
                       device const uint* lvl [[buffer(4)]], device const uint* rw [[buffer(5)]],
                       device const uchar* rnew [[buffer(6)]], device const uint* ents [[buffer(7)]],
                       device const uint* pool [[buffer(8)]], device atomic_uint* table [[buffer(9)]],
                       device atomic_uint* rep [[buffer(10)]], device uint* slot_of [[buffer(11)]],
                       device atomic_uint* status [[buffer(12)]], constant IParams& p [[buffer(13)]],
                       device atomic_uint* fpool [[buffer(30)]], uint i [[thread_position_in_grid]]) {
    uint lo = lvl[p.level];
    if (i >= lvl[p.level + 1u] - lo) return;
    uint r = order[lo + i];
    slot_of[r] = I_EMPTY;
    uint o = off[r], n = len[r], kd = kind[r];
    if (n > p.max_words) return;
    GpuFuel f = fuel_begin_chunk(fpool, p.cap, 0u, 16u);
    uint h = i_hash_start(kd, n);
    for (uint k = o; k < o + n; k++) {
        if (!fuel_take(f)) { atomic_fetch_or_explicit(status, ST_FUEL, memory_order_relaxed); return; }
        h = i_hash_word(h, rw[k], rnew[k]);
    }
    uint s = h & p.mask;
    uint me = I_NEW | r;
    for (uint probe = 0u; probe < p.max_probe; probe++) {
        if (!fuel_take(f)) { atomic_fetch_or_explicit(status, ST_FUEL, memory_order_relaxed); return; }
        uint cur = atomic_load_explicit(&table[s], memory_order_relaxed);
        if (cur == I_EMPTY) {
            uint expected = I_EMPTY;
            if (atomic_compare_exchange_weak_explicit(&table[s], &expected, me, memory_order_relaxed,
                                                      memory_order_relaxed)) {
                slot_of[r] = s;
                atomic_fetch_min_explicit(&rep[s], r, memory_order_relaxed);
                return;
            }
            if (expected == I_EMPTY) { probe--; continue; }
            cur = expected;
        }
        bool eq;
        if ((cur & I_NEW) != 0u) {
            uint q = cur & ~I_NEW;
            eq = kind[q] == kd && len[q] == n;
            uint qo = off[q];
            for (uint j = 0u; eq && j < n; j++) {
                if (!fuel_take(f)) { atomic_fetch_or_explicit(status, ST_FUEL, memory_order_relaxed); return; }
                eq = rw[o + j] == rw[qo + j] && rnew[o + j] == rnew[qo + j];
            }
        } else if ((cur & I_LIST_BIT) != 0u) {
            uint l = cur & ~I_LIST_BIT;
            eq = kd == KIND_LIST && pool[l - 1u] == n;
            for (uint j = 0u; eq && j < n; j++) {
                if (!fuel_take(f)) { atomic_fetch_or_explicit(status, ST_FUEL, memory_order_relaxed); return; }
                eq = rnew[o + j] == 0u && rw[o + j] == pool[l + j];
            }
        } else {
            eq = kd == KIND_TY && n == 3u;
            for (uint j = 0u; eq && j < 3u; j++) {
                if (!fuel_take(f)) { atomic_fetch_or_explicit(status, ST_FUEL, memory_order_relaxed); return; }
                eq = rnew[o + j] == 0u && rw[o + j] == ents[4u * cur + j];
            }
        }
        if (eq) {
            slot_of[r] = s;
            // A read first: most requests repeat a term, and an atomic on every one would serialize the hot slots.
            if ((cur & I_NEW) != 0u && r < atomic_load_explicit(&rep[s], memory_order_relaxed)) {
                atomic_fetch_min_explicit(&rep[s], r, memory_order_relaxed);
            }
            return;
        }
        s = (s + 1u) & p.mask;
    }
    atomic_fetch_or_explicit(status, ST_FULL, memory_order_relaxed);
}

// Pass 3: each request's canonical value.
kernel void g2i_canon(device const uint* order [[buffer(0)]], device const uint* lvl [[buffer(1)]],
                      device const uint* table [[buffer(2)]], device const uint* rep [[buffer(3)]],
                      device const uint* slot_of [[buffer(4)]], device uint* canon [[buffer(5)]],
                      constant IParams& p [[buffer(6)]], uint i [[thread_position_in_grid]]) {
    uint lo = lvl[p.level];
    if (i >= lvl[p.level + 1u] - lo) return;
    uint r = order[lo + i];
    uint s = slot_of[r];
    if (s == I_EMPTY) { canon[r] = I_EMPTY; return; }
    uint cur = table[s];
    canon[r] = (cur & I_NEW) != 0u ? (I_NEW | rep[s]) : (cur & ~I_LIST_BIT);
}

// Representatives: a type counts 1, a list its pool words (header and elements), for the two scans.
kernel void g2i_mark(device const uchar* kind [[buffer(0)]], device const uint* len [[buffer(1)]],
                     device const uint* canon [[buffer(2)]], device uint* tyrep [[buffer(3)]],
                     device uint* lwords [[buffer(4)]], constant IParams& p [[buffer(5)]],
                     uint r [[thread_position_in_grid]]) {
    if (r >= p.n_req) return;
    bool is_rep = canon[r] == (I_NEW | r);
    tyrep[r] = (is_rep && kind[r] == KIND_TY) ? 1u : 0u;
    lwords[r] = (is_rep && kind[r] == KIND_LIST) ? len[r] + 1u : 0u;
}

// Final ids: a base id, or the representative's number (types from the base's count, lists after the base pool).
kernel void g2i_ids(device const uchar* kind [[buffer(0)]], device const uint* canon [[buffer(1)]],
                    device const uint* tyrank [[buffer(2)]], device const uint* lpos [[buffer(3)]],
                    device uint* ids [[buffer(4)]], constant IParams& p [[buffer(5)]],
                    uint r [[thread_position_in_grid]]) {
    if (r >= p.n_req) return;
    uint c = canon[r];
    if (c == I_EMPTY) { ids[r] = I_EMPTY; return; }
    if ((c & I_NEW) == 0u) { ids[r] = c; return; }
    uint q = c & ~I_NEW;
    ids[r] = kind[q] == KIND_TY ? p.nt_new0 + tyrank[q] : p.np_new0 + lpos[q] + 1u;
}

// The new entries (`[kind, a, b]` at their rank) and pool records, every word in final ids.
kernel void g2i_emit(device const uchar* kind [[buffer(0)]], device const uint* off [[buffer(1)]],
                     device const uint* len [[buffer(2)]], device const uint* words [[buffer(3)]],
                     device const uchar* wref [[buffer(4)]], device const uint* canon [[buffer(5)]],
                     device const uint* tyrank [[buffer(6)]], device const uint* lpos [[buffer(7)]],
                     device const uint* ids [[buffer(8)]], device uint* out_ents [[buffer(9)]],
                     device uint* out_pool [[buffer(10)]], device atomic_uint* status [[buffer(11)]],
                     constant IParams& p [[buffer(12)]], device atomic_uint* fpool [[buffer(30)]],
                     uint r [[thread_position_in_grid]]) {
    if (r >= p.n_req || canon[r] != (I_NEW | r)) return;
    uint o = off[r], n = len[r];
    if (n > p.max_words) return;
    GpuFuel f = fuel_begin_chunk(fpool, p.cap, 0u, 16u);
    bool ty = kind[r] == KIND_TY;
    uint at = ty ? 3u * tyrank[r] : lpos[r];
    if (!ty) out_pool[at++] = n;
    for (uint k = o; k < o + n; k++) {
        if (!fuel_take(f)) { atomic_fetch_or_explicit(status, ST_FUEL, memory_order_relaxed); return; }
        uint w = words[k], t = wref[k];
        uint v = t == WR_PLAIN ? w : (t == WR_CONST ? (I_CONST_TAG | ids[w]) : ids[w]);
        if (ty) out_ents[at++] = v; else out_pool[at++] = v;
    }
}
