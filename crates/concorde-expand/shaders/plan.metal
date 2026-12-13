// The transcriber interpreter: a line-by-line mirror of src/plan.rs (tables.metal mirrors src/bindings.rs).

#define PLAN_CH 64u
#define PF_CONT (1u << 24)
#define PLAN_FUEL (1u << 24)
#define VF_PATH_PREFIX 1u
#define VF_EMPTY_GROUP 2u
#define VF_LT_AFTER 4u

struct PlanP {
    uint n_jobs;
    uint nthreads;
    uint log_cap;
    uint tab_cap;
    uint op_cap;
    uint scratch_words;
    uint pad0;
    uint pad1;
};

struct Emit {
    device uint4* ops;  // two uint4 per op
    uint n_ops;
    uint n_tok;
    uint cap;
    uint status;
};

inline bool e_push(thread Emit& e, uint w0, uint a, uint b, uint c, uint ctx, uint len) {
    if (e.n_ops >= e.cap) {
        e.status = PS_OVER_OPS;
        return false;
    }
    e.ops[2 * e.n_ops] = uint4(w0, a, b, c);
    e.ops[2 * e.n_ops + 1] = uint4(ctx, e.n_tok, 0u, 0u);
    e.n_ops++;
    e.n_tok += len;
    return true;
}

// `last`: `PF_ALONE` or 0, on the op that ends the run (`P::copy_with`).
inline bool e_copy_with(thread Emit& e, uint opc, uint lo, uint len, uint ctx, uint last) {
    while (len > 0) {
        uint n = min(len, PLAN_CH);
        uint cont = n < len ? PF_CONT : last;
        if (!e_push(e, opc | cont, lo, n, 0u, ctx, n)) return false;
        lo += n;
        len -= n;
    }
    return true;
}

inline bool e_copy(thread Emit& e, uint opc, uint lo, uint len, uint ctx) {
    return e_copy_with(e, opc, lo, len, ctx, 0u);
}

inline bool e_emit(thread Emit& e, uint k, uint fl, uint lo, uint hi, uint aux, uint ctx) {
    return e_push(e, P_EMIT | (k << 8) | (fl << 16), lo, hi, aux, ctx, 1);
}

// Whether tokens `lo..hi` are one block-like expression ending at `hi` (a block, also `unsafe`, `const`, labeled;
// `loop`, `while`, `for`, `match`, `if` with its `else` chain): such a fragment is not wrapped, as rustc decides
// statement boundaries looking through invisible delimiters. Twin of `plan::wrap::block_like`. Every loop advances an
// index toward `hi` (fuel: bounded by `hi - lo`).
inline bool bl_kw(device const uchar* kind, device const uint* aux, uint i, uint hi, uint k) {
    return i < hi && kind[i] == K_IDENT && aux[i] == k;
}
inline bool bl_last(thread const Rec& rec, device const uchar* kind, uint i, uint hi) {
    return i < hi && kind[i] == K_OPEN_BRACE && group_end(rec, i, hi) == hi - 1u;
}
inline uint bl_body(thread const Rec& rec, device const uchar* kind, uint i, uint hi) {
    while (i < hi) {  // fuel: `i` grows each step, bounded by hi
        if (kind[i] == K_OPEN_BRACE) return i;
        i = is_open_k(kind[i]) ? group_end(rec, i, hi) + 1u : i + 1u;
    }
    return hi;
}
inline bool block_like(thread const Rec& rec, device const uchar* kind, device const uint* aux, uint lo, uint hi) {
    uint i = lo;
    if (i + 1u < hi && kind[i] == K_LIFETIME && kind[i + 1u] == K_PUNCT && aux[i + 1u] == ':') i += 2u;
    if (i >= hi) return false;
    if (kind[i] == K_OPEN_BRACE) return bl_last(rec, kind, i, hi);
    if (bl_kw(kind, aux, i, hi, SYM_UNSAFE) || bl_kw(kind, aux, i, hi, SYM_CONST) || bl_kw(kind, aux, i, hi, SYM_LOOP))
        return bl_last(rec, kind, i + 1u, hi);
    bool binder = i + 1u < hi && kind[i + 1u] == K_PUNCT && aux[i + 1u] == '<';
    if (bl_kw(kind, aux, i, hi, SYM_WHILE) || bl_kw(kind, aux, i, hi, SYM_MATCH) ||
        (bl_kw(kind, aux, i, hi, SYM_FOR) && !binder))
        return bl_last(rec, kind, bl_body(rec, kind, i + 1u, hi), hi);
    if (bl_kw(kind, aux, i, hi, SYM_IF)) {
        uint j = i;
        for (uint r = lo; r < hi; r++) {  // fuel: each round passes an `if` and its block, at most hi - lo rounds
            uint b = bl_body(rec, kind, j + 1u, hi);
            if (b >= hi) return false;
            uint e = group_end(rec, b, hi);
            if (e + 1u == hi) return true;
            if (!bl_kw(kind, aux, e + 1u, hi, SYM_ELSE)) return false;
            if (!bl_kw(kind, aux, e + 2u, hi, SYM_IF)) return bl_last(rec, kind, e + 2u, hi);
            j = e + 2u;
        }
    }
    return false;
}

// 0 none, 1 invisible paren, 2 angle brackets
inline uint wrap_for(uint fk, uint flags_, device const uchar* kind, device const uchar* flg, device const uint* aux, uint lo,
                     uint hi) {
    uint n = hi - lo;
    Rec rec;
    rec.kind = kind;
    rec.flags = flg;
    rec.aux = aux;
    rec.end = hi;
    if (fk == FK_EXPR || fk == FK_EXPR_2021) {
        bool atomic = n <= 1;
        if (!atomic && is_open_k(kind[lo]) && kind[lo] != K_OPEN_BRACE && group_end(rec, lo, hi) == hi - 1) atomic = true;
        if (!atomic) {
            atomic = true;
            // A path: identifiers joined by `::` (two identifiers in a row, `x as f32`, are not one).
            for (uint i = lo; i < hi; i++) {  // fuel: bounded (hi - lo)
                if (!(kind[i] == K_IDENT || (kind[i] == K_PUNCT && aux[i] == ':')) ||
                    (i > lo && kind[i] == K_IDENT && kind[i - 1u] == K_IDENT)) {
                    atomic = false;
                    break;
                }
            }
        }
        return (atomic || block_like(rec, kind, aux, lo, hi)) ? 0u : 1u;
    }
    // `1 as $t << n`: the invisible group ends the type (CPU twin: `plan/wrap.rs`).
    if (fk == FK_TY && (flags_ & VF_LT_AFTER) != 0 && n > 0) return 1u;
    if (fk == FK_TY) {
        bool plain = n > 0 && kind[lo] == K_IDENT &&
                     !(aux[lo] == SYM_DYN || aux[lo] == SYM_IMPL || aux[lo] == SYM_FN || aux[lo] == SYM_FOR ||
                       aux[lo] == SYM_UNSAFE || aux[lo] == SYM_EXTERN) &&
                     skip_path_(rec, lo) == hi;
        bool generic = false;
        for (uint i = lo; i < hi; i++) {
            if (kind[i] == K_PUNCT && aux[i] == '<') {
                generic = true;
                break;
            }
        }
        bool group = n > 0 && is_open_k(kind[lo]) && group_end(rec, lo, hi) == hi - 1;
        if ((plain && !generic) || group) return 0u;
        if ((flags_ & VF_PATH_PREFIX) != 0) return 2u;
        if (plain) return 0u;
        if (n > 0 && (aux[lo] == SYM_DYN || aux[lo] == SYM_IMPL || aux[lo] == SYM_FOR) && kind[lo] == K_IDENT) return 1u;
        return 0u;
    }
    if (fk == FK_LITERAL && n == 2 && kind[lo] == K_PUNCT) return 1u;
    if (fk == FK_VIS && n == 0 && (flags_ & VF_EMPTY_GROUP) != 0) return 1u;
    return 0u;
}

// Whether tokens lo, lo + 1 are an empty invisible group (an empty `vis` passed on); CPU twin `wrap::empty_group`.
inline bool empty_group(device const uchar* kind, device const uchar* flg, uint lo) {
    return kind[lo] == K_OPEN_PAREN && (flg[lo] & F_INVIS) != 0 && kind[lo + 1u] == K_CLOSE_PAREN &&
           (flg[lo + 1u] & F_INVIS) != 0;
}

inline uint num_off(uint k) {
    if (k < 10) return k;
    if (k < 100) return 10 + (k - 10) * 2;
    if (k < 1000) return 190 + (k - 100) * 3;
    return 2890 + (k - 1000) * 4;
}
inline uint num_len(uint n) { return n < 10 ? 1u : (n < 100 ? 2u : (n < 1000 ? 3u : 4u)); }

inline uint plan_run(thread PCx& c, thread Emit& e, device const uchar* kind, device const uchar* flg, device const uint* lo,
                     device const uint* hi, device const uint* aux, uint ctx_base, uint total_toks) {
    uint pc = c.arms[c.arm].y;
    uint depth = 0;
    uint idx[MAX_DEPTH], cnt[MAX_DEPTH], rpc[MAX_DEPTH];
    for (uint q = 0; q < MAX_DEPTH; q++) {
        idx[q] = 0;
        cnt[q] = 0;
        rpc[q] = 0;
    }
    uint fuel = 0;
    while (true) {
        fuel++;
        if (fuel > PLAN_FUEL) return PS_FUEL;
        uint4 ins = c.code[pc];
        uint o = ins.x & 255u;
        uint fl = ins.x >> 8;
        if (o == T_COPY) {
            if (!e_copy(e, P_COPY_DEF, ins.y, ins.z, ctx_base + ins.w)) return PS_OVER_OPS;
        } else if (o == T_VAR) {
            uint2 r;
            if (t_lookup(c, ins.y, idx, depth, r) != 0) return PS_BAD_REPEAT;
            uint fk = bi_frag(c, ins.y);
            if (fk == FK_VIS && r.y == r.x + 2u && empty_group(kind, flg, r.x)) r.y = r.x;
            uint w = wrap_for(fk, fl, kind, flg, aux, r.x, r.y);
            uint at = min(r.x, total_toks - 1);
            if (w == 1u) {
                if (!e_emit(e, K_OPEN_PAREN, F_INVIS, lo[at], lo[at], '(', 0u)) return PS_OVER_OPS;
            } else if (w == 2u) {
                if (!e_emit(e, K_PUNCT, F_INVIS, lo[at], lo[at], '<', 0u)) return PS_OVER_OPS;
            }
            uint alone = (fk != FK_TT && w != 1u) ? PF_ALONE : 0u;
            if (!e_copy_with(e, P_COPY_ARG, r.x, r.y - r.x, 0u, alone)) return PS_OVER_OPS;
            if (w == 1u) {
                if (!e_emit(e, K_CLOSE_PAREN, F_INVIS, lo[at], lo[at], ')', 0u)) return PS_OVER_OPS;
            } else if (w == 2u) {
                if (!e_emit(e, K_PUNCT, F_INVIS, lo[at], lo[at], '>', 0u)) return PS_OVER_OPS;
            }
        } else if (o == T_REP) {
            if (depth >= MAX_DEPTH) return PS_DEPTH;
            uint nv = ins.w;
            bool have = false;
            uint n = 0;
            for (uint k = 0; k < nv; k++) {
                uint x = c.code[pc + 1 + k].y;
                bool has;
                uint cc = 0;
                if (t_iter_count(c, x, idx, depth, has, cc) != 0) return PS_BAD_REPEAT;
                if (has) {
                    if (!have) {
                        have = true;
                        n = cc;
                    } else if (n != cc) {
                        return PS_BAD_REPEAT;
                    }
                }
            }
            if (!have) return PS_BAD_REPEAT;
            if (n == 0) {
                pc += ins.y;
            } else {
                idx[depth] = 0;
                cnt[depth] = n;
                rpc[depth] = pc;
                depth++;
                pc += nv;
            }
        } else if (o == T_RV) {
        } else if (o == T_REPEND) {
            uint d = depth - 1;
            idx[d] += 1;
            if (idx[d] < cnt[d]) {
                uint4 rr = c.code[rpc[d]];
                if (rr.z != TK_NONE) {
                    uint sf = rr.x >> 8;
                    if (!e_copy(e, P_COPY_DEF, rr.z, sf >> 16, ctx_base + (sf & 0xFFFFu))) return PS_OVER_OPS;
                }
                pc -= ins.y;
                continue;
            }
            depth = d;
        } else if (o == T_CRATE) {
            if (!e_emit(e, K_IDENT, 0u, lo[ins.z], hi[ins.z], TK_DOLLAR_CRATE, ctx_base + ins.y)) return PS_OVER_OPS;
        } else if (o == T_IDX || o == T_LEN || o == T_COUNT) {
            uint v = 0;
            if (o == T_IDX || o == T_LEN) {
                if (ins.y >= depth) return PS_BAD_REPEAT;
                uint d = depth - 1 - ins.y;
                v = (o == T_IDX) ? idx[d] : cnt[d];
            } else {
                uint st = t_count(c, ins.y, ins.z, idx, depth, v);
                if (st == 2) return PS_NEEDS_HOST;
                if (st != 0) return PS_BAD_REPEAT;
            }
            if (v >= NUM_TEXTS) return PS_NEEDS_HOST;
            uint nlo = EXT_BASE + num_off(v);
            if (!e_emit(e, K_LIT_INT, 0u, nlo, nlo + num_len(v), NO_SYM, 0u)) return PS_OVER_OPS;
        } else if (o == T_CONCAT) {
            return PS_NEEDS_HOST;
        } else if (o == T_BODY) {
            // Deferrable region: the GPU always expands it in place.
        } else if (o == T_END) {
            return PS_OK;
        } else {
            return PS_BAD_REPEAT;
        }
        pc++;
    }
}

kernel void exp_plan(device const uint4* code [[buffer(0)]], device const uint4* arms [[buffer(1)]],
                     device const uint* meta [[buffer(2)]], device const uchar* kind [[buffer(3)]],
                     device const uchar* flg [[buffer(4)]], device const uint* lo [[buffer(5)]],
                     device const uint* hi [[buffer(6)]], device const uint* aux [[buffer(7)]],
                     device const uint4* results [[buffer(8)]], device const uint4* logbuf [[buffer(9)]],
                     device const uint* ctx_base [[buffer(10)]], device uint4* plan_out [[buffer(11)]],
                     device uint4* ops [[buffer(12)]], device uint* scratch [[buffer(13)]],
                     constant PlanP& P [[buffer(14)]], constant uint& n_tokens [[buffer(15)]],
                     uint tid [[thread_position_in_grid]]) {
    if (tid >= P.nthreads) return;
    device uint* sc = scratch + (ulong)tid * P.scratch_words;
    device uint* order = sc;
    device uint* nit = sc + P.log_cap;
    device uint* cbase = nit + MAX_REPS;
    device uint* bbase = cbase + MAX_REPS;
    device uint* cfirst = bbase + MAX_BINDINGS;
    device uint* ccount = cfirst + P.tab_cap;
    device uint2* bval = (device uint2*)(ccount + P.tab_cap);
    for (uint j = tid; j < P.n_jobs; j += P.nthreads) {
        uint4 mr = results[j];
        if (mr.x != MS_OK) {
            plan_out[j] = uint4(0xFFFFu, 0u, 0u, 0u);
            continue;
        }
        PCx c;
        c.code = code;
        c.arms = arms;
        c.meta = meta;
        c.arm = mr.y;
        uint4 am = arms[mr.y];
        c.meta_off = am.w;
        c.nb = am.z & 0xFFFFu;
        c.nr = am.z >> 16;
        c.nit = nit;
        c.cbase = cbase;
        c.bbase = bbase;
        c.cfirst = cfirst;
        c.ccount = ccount;
        c.bval = bval;
        uint ts = build_tables(c, logbuf + (ulong)j * P.log_cap, mr.z, order, P.tab_cap, P.log_cap);
        if (ts != 0) {
            plan_out[j] = uint4(ts, 0u, 0u, 0u);
            continue;
        }
        Emit e;
        e.ops = ops + (ulong)j * P.op_cap * 2;
        e.n_ops = 0;
        e.n_tok = 0;
        e.cap = P.op_cap;
        e.status = PS_OK;
        uint st = plan_run(c, e, kind, flg, lo, hi, aux, ctx_base[j], n_tokens);
        if (e.status != PS_OK) st = e.status;
        plan_out[j] = uint4(st, e.n_ops, e.n_tok, 0u);
    }
}
