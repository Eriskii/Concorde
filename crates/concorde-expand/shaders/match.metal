// The matcher interpreter: a line-by-line mirror of src/matcher.rs. One thread runs many jobs (persistent threads),
// each with its own scratch slice in device memory.

struct MatchP {
    uint n_jobs;
    uint nthreads;
    uint log_cap;
    uint thr_cap;
    uint stk_cap;
    uint scratch_words;
    uint pad0;
    uint pad1;
};

struct MCx {
    device const uint4* code;
    device uint4* log;
    uint log_len;
    uint log_cap;
    device uint* cur;
    uint n_cur;
    device uint* nxt;
    uint n_nxt;
    device uint* stk;
    uint thr_cap;
    uint stk_cap;
    device uint* stamp;
    uint epoch;
    uint base;
};

inline uint m_closure(thread MCx& m, uint pc0, uint link0, bool into_cur) {
    uint sp = 0;
    m.stk[0] = pc0;
    m.stk[1] = link0;
    sp = 1;
    while (sp > 0) {
        sp--;
        uint pc = m.stk[2 * sp], link = m.stk[2 * sp + 1];
        uint ix = pc - m.base;
        if (ix >= ARM_MAX_PC) return MS_BAD_PROGRAM;
        if (m.stamp[ix] == m.epoch) continue;
        m.stamp[ix] = m.epoch;
        uint4 ins = m.code[pc];
        uint o = ins.x & 255u;
        if (o == M_JMP) {
            m.stk[2 * sp] = ins.y;
            m.stk[2 * sp + 1] = link;
            sp++;
        } else if (o == M_SPLIT) {
            if (sp + 2 > m.stk_cap) return MS_OVER_THREADS;
            m.stk[2 * sp] = ins.z;
            m.stk[2 * sp + 1] = link;
            m.stk[2 * sp + 2] = ins.y;
            m.stk[2 * sp + 3] = link;
            sp += 2;
        } else if (o == M_ITER) {
            if (m.log_len >= m.log_cap) return MS_OVER_LOG;
            m.log[m.log_len] = uint4(link, (EV_ITER << 24) | ins.y, 0u, 0u);
            m.stk[2 * sp] = pc + 1;
            m.stk[2 * sp + 1] = m.log_len;
            m.log_len++;
            sp++;
        } else {
            if (into_cur) {
                if (m.n_cur >= m.thr_cap) return MS_OVER_THREADS;
                m.cur[2 * m.n_cur] = pc;
                m.cur[2 * m.n_cur + 1] = link;
                m.n_cur++;
            } else {
                if (m.n_nxt >= m.thr_cap) return MS_OVER_THREADS;
                m.nxt[2 * m.n_nxt] = pc;
                m.nxt[2 * m.n_nxt + 1] = link;
                m.n_nxt++;
            }
        }
    }
    return MS_OK;
}

inline bool m_token_matches(uint4 ins, thread const Text& tx, device const uchar* kind, device const uchar* flags,
                            device const uint* lo, device const uint* hi, device const uint* aux, uint pos, uint g) {
    uint k = kind[pos];
    uint o = ins.x & 255u;
    switch (o) {
        case M_TOKI: return k == K_IDENT && aux[pos] == ins.y && (((flags[pos] & F_RAW) != 0 ? 1u : 0u) == ins.z);
        case M_TOKLT: return k == K_LIFETIME && aux[pos] == ins.y;
        case M_TOKL: {
            uint d = ins.y;
            return k == uint(kind[d]) && text_eq(tx, lo[pos], hi[pos], lo[d], hi[d]);
        }
        case M_TOKP:
            return k == K_PUNCT && aux[pos] == ins.y && g == ins.z && (g < 2 || aux[pos + 1] == (ins.w & 0xFFu)) &&
                   (g < 3 || aux[pos + 2] == ((ins.w >> 8) & 0xFFu));
        case M_OPEN: return k == K_OPEN_PAREN + 2 * ins.y && (flags[pos] & F_INVIS) == 0;
        case M_CLOSE: return k == K_CLOSE_PAREN + 2 * ins.y && (flags[pos] & F_INVIS) == 0;
        default: return false;
    }
}

// Returns the status; `head` receives the last event of the winning thread.
inline uint m_match_arm(thread MCx& m, uint arm_pc, thread const Text& tx, device const uchar* kind, device const uchar* flags,
                        device const uint* lo, device const uint* hi, device const uint* aux, uint lo_pos, uint hi_pos,
                        thread uint& head) {
    m.base = arm_pc;
    m.log_len = 0;
    m.n_cur = 0;
    m.epoch += 1;
    head = LOG_NIL;
    uint st = m_closure(m, arm_pc, LOG_NIL, true);
    if (st != MS_OK) return st;
    Rec rec;
    rec.kind = kind;
    rec.flags = flags;
    rec.aux = aux;
    rec.end = hi_pos;
    uint pos = lo_pos;
    while (true) {
        while (pos < hi_pos && kind[pos] == K_DOC) pos++;
        bool at_end = pos == hi_pos;
        uint g = at_end ? 0u : glue_len(rec, pos, hi_pos);
        m.n_nxt = 0;
        m.epoch += 1;
        uint n_bb = 0, bb_pc = 0, bb_link = 0, n_eof = 0, eof_link = LOG_NIL;
        uint ncur = m.n_cur;
        for (uint ti = 0; ti < ncur; ti++) {
            uint pc = m.cur[2 * ti], link = m.cur[2 * ti + 1];
            uint4 ins = m.code[pc];
            uint o = ins.x & 255u;
            if (o == M_END) {
                if (at_end) {
                    n_eof++;
                    if (n_eof == 1) eof_link = link;
                }
            } else if (o == M_FRAG) {
                if (!at_end && may_begin(ins.z, rec, pos)) {
                    n_bb++;
                    if (n_bb == 1) {
                        bb_pc = pc;
                        bb_link = link;
                    }
                }
            } else if (o == M_TOKI || o == M_TOKL || o == M_TOKLT || o == M_TOKP || o == M_OPEN || o == M_CLOSE) {
                if (!at_end && m_token_matches(ins, tx, kind, flags, lo, hi, aux, pos, g)) {
                    uint s2 = m_closure(m, pc + 1, link, false);
                    if (s2 != MS_OK) return s2;
                }
            } else {
                return MS_BAD_PROGRAM;
            }
        }
        if (at_end) {
            if (n_eof == 0) return MS_FAIL;
            if (n_eof == 1) {
                head = eof_link;
                return MS_OK;
            }
            return MS_AMBIG;
        }
        if (n_bb > 1 || (n_bb == 1 && m.n_nxt > 0)) return MS_AMBIG;
        if (n_bb == 0) {
            if (m.n_nxt == 0) return MS_FAIL;
            for (uint q = 0; q < 2 * m.n_nxt; q++) m.cur[q] = m.nxt[q];
            m.n_cur = m.n_nxt;
            pos += g;
            continue;
        }
        uint4 ins = m.code[bb_pc];
        uint e = recognize(ins.z, rec, pos);
        if (e == NONE) return MS_FAIL;
        if (m.log_len >= m.log_cap) return MS_OVER_LOG;
        m.log[m.log_len] = uint4(bb_link, (EV_FRAG << 24) | ins.y, pos, e);
        uint l = m.log_len;
        m.log_len++;
        m.n_cur = 0;
        m.epoch += 1;
        uint s3 = m_closure(m, bb_pc + 1, l, true);
        if (s3 != MS_OK) return s3;
        pos = e;
    }
}

kernel void exp_match(device const uint4* code [[buffer(0)]], device const uint4* arms [[buffer(1)]],
                      device const uint4* macros [[buffer(2)]], device const uchar* kind [[buffer(3)]],
                      device const uchar* flags [[buffer(4)]], device const uint* lo [[buffer(5)]],
                      device const uint* hi [[buffer(6)]], device const uint* aux [[buffer(7)]],
                      device const uchar* src [[buffer(8)]], device const uchar* ext [[buffer(9)]],
                      device const uint4* jobs [[buffer(10)]], device uint4* results [[buffer(11)]],
                      device uint4* logbuf [[buffer(12)]], device uint* scratch [[buffer(13)]],
                      constant MatchP& P [[buffer(14)]], uint tid [[thread_position_in_grid]]) {
    if (tid >= P.nthreads) return;
    device uint* sc = scratch + (ulong)tid * P.scratch_words;
    MCx m;
    m.code = code;
    m.log_cap = P.log_cap;
    m.thr_cap = P.thr_cap;
    m.stk_cap = P.stk_cap;
    m.cur = sc;
    m.nxt = sc + 2 * P.thr_cap;
    m.stk = sc + 4 * P.thr_cap;
    m.stamp = sc + 4 * P.thr_cap + 2 * P.stk_cap;
    for (uint z = 0; z < ARM_MAX_PC; z++) m.stamp[z] = 0;
    m.epoch = 0;
    Text tx;
    tx.src = src;
    tx.ext = ext;
    for (uint j = tid; j < P.n_jobs; j += P.nthreads) {
        uint4 job = jobs[j];
        uint4 mac = macros[job.x];
        m.log = logbuf + (ulong)j * P.log_cap;
        uint result_status = MS_FAIL, result_arm = NONE, result_head = LOG_NIL;
        for (uint a = 0; a < mac.y; a++) {
            uint arm = mac.x + a;
            uint head;
            uint st = m_match_arm(m, arms[arm].x, tx, kind, flags, lo, hi, aux, job.y, job.z, head);
            if (st == MS_OK) {
                result_status = MS_OK;
                result_arm = arm;
                result_head = head;
                break;
            }
            if (st != MS_FAIL && st != MS_AMBIG) {
                result_status = st;
                break;
            }
        }
        results[j] = uint4(result_status, result_arm, result_head, 0u);
    }
}
