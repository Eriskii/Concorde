// Flat emission, second part: calls, returns, the instruction step, the loop and the kernels (after `flat.metal`).

// Calls.

inline uint word(thread Mach& m, uint4 v, uint size) {
    uint t = d_tag(v);
    if (t == DESC_SC && size == 8u && d_ty(v) != TY_I128) { return v.y; }
    if (t == DESC_SC || t == DESC_PL) {
        uint w = slot(m, TY_I64);
        uint z = konst(m, TY_I64, 0u, 0u);
        copy_op(m, TY_I64, w, z);
        if (t == DESC_SC) {
            st(m, pl_d(DESC_FR, w, 0u, FL_NONE), d_ty(v), v.y);
        } else {
            mcopy(m, pl_d(DESC_FR, w, 0u, FL_NONE), v, size);
        }
        return w;
    }
    m_fail(m, ST_BAD_OPERAND);
    return 0u;
}

inline uint dword(thread Mach& m, uint4 v, uint size) {
    if (d_tag(v) == DESC_SC && d_ty(v) == TY_I128) { return v.y; }
    uint w = slot(m, TY_I128);
    uint z = konst(m, TY_I64, 0u, 0u);
    copy_op(m, TY_I64, w, z);
    copy_op(m, TY_I64, w + 8u, z);
    uint4 dst = pl_d(DESC_FR, w, 0u, FL_NONE);
    uint t = d_tag(v);
    if (t == DESC_SC) {
        st(m, dst, d_ty(v), v.y);
    } else if (t == DESC_PL) {
        mcopy(m, dst, v, size);
    } else {
        m_fail(m, ST_BAD_OPERAND);
    }
    return w;
}

// `emit_call`: `w` points at the instruction's operands (fid, rsize, ralign, rsc, never, nargs, (v, size, align)*).
// The marshalled arguments go to `argv` (two words each: IR type, slot), device scratch of the thread.
inline uint4 emit_call(thread Mach& m, device const uint* w, device const uint4* vals, device uint* argv, bool ind,
                       uint target) {
    uint fid = w[0];
    uint rsize = w[1];
    uint ralign = w[2];
    uint rsc = w[3];
    uint never = w[4];
    uint nargs = min(w[5], FL_MAX_ARGS);
    uint rabi = abi_of(rsize);
    uint n = 0u;
    uint4 rpl = D_ZST;
    if (rabi == 3u) {
        rpl = obj(m, rsize, ralign);
        uint a = addr(m, rpl);
        argv[0] = TY_PTR;
        argv[1] = a;
        n = 1u;
    }
    for (uint i = 0u; i < nargs; i++) {
        if (!fuel_take(m.fuel)) { m_fail(m, ST_FUEL); return D_ZST; }
        uint vi = w[6u + 3u * i];
        uint size = w[7u + 3u * i];
        uint align = w[8u + 3u * i];
        uint4 v = vals[vi];
        uint ab = abi_of(size);
        if (ab == 1u) {
            argv[2u * n] = TY_I64;
            argv[2u * n + 1u] = word(m, v, size);
            n += 1u;
        } else if (ab == 2u) {
            argv[2u * n] = TY_I128;
            argv[2u * n + 1u] = dword(m, v, size);
            n += 1u;
        } else if (ab == 3u) {
            uint4 p = obj(m, size, align);
            store_v(m, p, v, size);
            argv[2u * n] = TY_PTR;
            argv[2u * n + 1u] = addr(m, p);
            n += 1u;
        }
    }
    for (uint i = 0u; i < n; i++) {
        uint ty = argv[2u * i];
        if (ty != TY_I8 && argv[2u * i + 1u] % min(tsize(ty), 8u) != 0u) { m_fail(m, ST_MISALIGNED_ARG); }
    }
    uint rty = rabi == 1u ? TY_I64 : rabi == 2u ? TY_I128 : FL_NONE;
    // `FuncBuilder::args` and `call`.
    uint k = 0u;
    uint off = 0u;
    for (uint i = 0u; i < n; i++) {
        if (!fuel_take(m.fuel)) { m_fail(m, ST_FUEL); return D_ZST; }
        uint ty = argv[2u * i];
        uint wd = ty == TY_I128 ? 2u : 1u;
        if (k + wd <= 8u) {
            m_op(m, OP_ARG, ty, k, 0u, argv[2u * i + 1u], 0u);
            k += wd;
        } else {
            k = 8u;
            m_op(m, OP_ARGSTK, ty, 0u, 0u, argv[2u * i + 1u], off);
            off += 8u * wd;
        }
    }
    if (off > FL_OUT_ARGS) { m_fail(m, ST_OUT_ARGS); }
    if (ind) {
        m_op(m, OP_CALLIND, TY_I64, 0u, 0u, target, 0u);
    } else {
        m_op(m, OP_CALL, TY_I64, 0u, 0u, fid, 0u);
    }
    uint r = FL_NONE;
    if (rty != FL_NONE) {
        r = slot(m, rty);
        m_op(m, OP_RETVAL, rty, 0u, r, 0u, 0u);
    }
    if (never != 0u) {
        m_op(m, OP_TRAP, TY_I8, 0u, 0u, 0u, 0u);
        block(m);
        return D_ZST;
    }
    if (rabi == 0u) { return D_ZST; }
    if (rabi == 3u) { return rpl; }
    if (rsc != FL_NO_SC && tsize(rsc) < 8u && r + tsize(rsc) > reach_of(rsc)) {
        return sc_d(ld(m, pl_d(DESC_FR, r, 0u, FL_NONE), rsc), rsc);
    }
    if (rsc != FL_NO_SC) { return sc_d(r, rsc); }
    return pl_d(DESC_FR, r, 0u, FL_NONE);
}

inline void emit_return(thread Mach& m, bool has_v, uint4 v, uint rsize, uint ralign) {
    uint abi = abi_of(rsize);
    uint staged = FL_NONE;
    uint sty = 0u;
    if (has_v) {
        if (abi == 1u || abi == 2u) {
            uint4 p = v_place(m, v, rsize, ralign);
            uint ty = abi == 1u ? TY_I64 : TY_I128;
            uint w = abi == 1u ? 8u : 16u;
            uint tmp = slot_bytes(m, w, w);
            uint z = konst(m, TY_I64, 0u, 0u);
            copy_op(m, TY_I64, tmp, z);
            if (w == 16u) { copy_op(m, TY_I64, tmp + 8u, z); }
            mcopy(m, pl_d(DESC_FR, tmp, 0u, FL_NONE), p, rsize);
            staged = tmp;
            sty = ty;
        } else if (abi == 3u) {
            if (m.sret == FL_NONE) { m_fail(m, ST_NO_SRET); return; }
            store_v(m, pl_d(DESC_PTR, m.sret, 0u, FL_NONE), v, rsize);
        }
    }
    if (staged != FL_NONE) {
        m_op(m, OP_RETI, sty, 0u, 0u, staged, 0u);
    } else {
        m_op(m, OP_RET, TY_I8, 0u, 0u, 0u, 0u);
    }
    block(m);
}

// `FuncBuilder::pair_slot`: `(value, flag)`, the flag within byte reach.
inline uint pair_slot(thread Mach& m, uint ty) {
    uint o = slot_bytes(m, tsize(ty) + 1u, tsize(ty));
    if (o + tsize(ty) + 1u > 4096u) { m_fail(m, ST_OUT_OF_REACH); }
    return o;
}

// `Fx::int_conv` of slot `s`.
inline uint int_conv(thread Mach& m, uint s, uint from, uint to, bool sgn) {
    if (from == to || (from == TY_I64 && to == TY_I64)) { return s; }
    if (tsize(to) < tsize(from) && s + tsize(to) > reach_of(to)) {
        return ld(m, pl_d(DESC_FR, s, 0u, FL_NONE), to);
    }
    uint d = slot(m, to);
    if (tsize(to) > tsize(from)) {
        m_op(m, sgn ? OP_SEXT : OP_ZEXT, to, from, d, s, 0u);
    } else {
        m_op(m, OP_TRUNC, to, 0u, d, s, 0u);
    }
    return d;
}

// One instruction (`twin::run::step`); `w` its operands, `i` its index.
inline uint4 step(thread Mach& m, uint opc, device const uint* w, uint len, device const uint4* vals, uint i,
                  device uint* argv) {
    // Operands name earlier instructions only.
#define V(k) (w[k] < i ? vals[w[k]] : D_EMPTY)
    switch (opc) {
    case I_PARAMS: {
        uint n = min(w[0], FL_MAX_PARAMS);
        for (uint k = 0u; k < n; k++) {
            if (!fuel_take(m.fuel)) { m_fail(m, ST_FUEL); return D_EMPTY; }
            m.pslots[k] = slot(m, w[2u + k]);
        }
        uint k8 = 0u;
        for (uint k = 0u; k < n; k++) {
            uint wd = w[2u + k] == TY_I128 ? 2u : 1u;
            if (k8 + wd <= 8u) {
                m_op(m, OP_PARAM, w[2u + k], k8, m.pslots[k], 0u, 0u);
                k8 += wd;
            } else {
                k8 = 8u;
            }
        }
        // The stack-passed ones, after every register (their offsets as `arg_places` gives them).
        k8 = 0u;
        uint off = 0u;
        for (uint k = 0u; k < n; k++) {
            uint wd = w[2u + k] == TY_I128 ? 2u : 1u;
            if (k8 + wd <= 8u) {
                k8 += wd;
            } else {
                k8 = 8u;
                m_op(m, OP_PARAMSTK, w[2u + k], 0u, m.pslots[k], 16u + off, 0u);
                off += 8u * wd;
            }
        }
        if (w[1] != 0u && n > 0u) { m.sret = m.pslots[0]; }
        return D_EMPTY;
    }
    case I_PARAM_PL: {
        uint s = m.pslots[min(w[0], FL_MAX_PARAMS - 1u)];
        if (w[1] == 0u) { return obj(m, 0u, 1u); }
        if (w[1] == 3u) { return pl_d(DESC_PTR, s, 0u, FL_NONE); }
        return pl_d(DESC_FR, s, 0u, FL_NONE);
    }
    case I_BEGIN:
        br(m, m.init_blk);
        place(m, m.body_blk);
        return D_EMPTY;
    case I_OBJ:
        return obj(m, w[0], w[1]);
    case I_CONST:
        return sc_d(konst(m, w[0], w[1], w[2]), w[0]);
    case I_LOAD_V:
        return load_v(m, V(0), w[1], w[2]);
    case I_STORE_V:
        store_v(m, V(0), V(1), w[2]);
        return D_EMPTY;
    case I_V_PLACE:
        return v_place(m, V(0), w[1], w[2]);
    case I_BORROW: {
        uint4 p = V(0);
        uint a = addr(m, p);
        if (d_has_meta(p)) {
            uint4 f = obj(m, 16u, 8u);
            st(m, f, TY_PTR, a);
            st(m, uint4(f.x, f.y, f.z + 8u, f.w), TY_I64, p.w);
            return f;
        }
        return sc_d(a, TY_PTR);
    }
    case I_DEREF: {
        uint4 x = V(0);
        if (w[1] != 0u) {
            if (d_tag(x) != DESC_PL) { m_fail(m, ST_BAD_OPERAND); return D_ZST; }
            uint d = ld(m, x, TY_PTR);
            uint mm = ld(m, uint4(x.x & ~DESC_META, x.y, x.z + 8u, FL_NONE), TY_I64);
            return pl_d(DESC_PTR, d, 0u, mm);
        }
        return pl_d(DESC_PTR, msc(m, x, TY_PTR), 0u, FL_NONE);
    }
    case I_UNDEF: {
        if (w[0] == 0u) { return D_ZST; }
        uint4 p = obj(m, w[0], w[1]);
        return load_v(m, p, w[0], w[2]);
    }
    case I_CALL:
    case I_CALL_IND: {
        if (len < 6u || len < 6u + 3u * w[5]) { m_fail(m, ST_BAD_OPERAND); return D_ZST; }
        uint na = min(w[5], FL_MAX_ARGS);
        for (uint k = 0u; k < na; k++) {
            if (w[6u + 3u * k] >= i) { m_fail(m, ST_BAD_OPERAND); return D_ZST; }
        }
        bool ind = opc == I_CALL_IND;
        if (ind && w[0] >= i) { m_fail(m, ST_BAD_OPERAND); return D_ZST; }
        return emit_call(m, w, vals, argv, ind, ind ? vals[w[0]].y : 0u);
    }
    case I_RET:
        emit_return(m, w[0] != FL_NONE, w[0] != FL_NONE ? V(0) : D_EMPTY, w[1], w[2]);
        return D_EMPTY;
    case I_ZST:
        return D_ZST;
    case I_NEW_BLOCK:
        new_block(m);
        return D_EMPTY;
    case I_FIN_TRAP:
        m_op(m, OP_TRAP, TY_I8, 0u, 0u, 0u, 0u);
        block(m);
        return D_EMPTY;
    // Micro-instructions (`twin/micro.rs`).
    case I_OP: {
        uint o0 = (w[6] & 1u) != 0u ? V(3).y : w[3];
        uint o1 = (w[6] & 2u) != 0u ? V(4).y : w[4];
        uint o2 = (w[6] & 4u) != 0u ? V(5).y : w[5];
        m_op(m, w[0], w[1], w[2], o0, o1, o2);
        return D_EMPTY;
    }
    case I_TMP:
        return sc_d(slot(m, w[0]), w[0]);
    case I_SC:
        return sc_d(msc(m, V(0), w[1]), w[1]);
    case I_LD:
        return sc_d(ld(m, V(0), w[1]), w[1]);
    case I_ST:
        st(m, V(0), w[1], V(2).y);
        return D_EMPTY;
    case I_BLK:
        return uint4(0u, new_block(m), 0u, 0u);
    case I_PLACE:
        place(m, V(0).y);
        return D_EMPTY;
    case I_BLOCK: {
        uint b = new_block(m);
        place(m, b);
        return uint4(0u, b, 0u, 0u);
    }
    case I_GOTO:
        br(m, V(0).y);
        block(m);
        return D_EMPTY;
    case I_ENTER: {
        uint b = V(0).y;
        br(m, b);
        place(m, b);
        return D_EMPTY;
    }
    case I_PAIR:
        return sc_d(pair_slot(m, w[0]), w[0]);
    case I_FLAG:
        return sc_d(V(0).y + tsize(w[1]), TY_I8);
    case I_INT_CONV: {
        uint4 x = V(0);
        if (d_tag(x) != DESC_SC) { m_fail(m, ST_BAD_OPERAND); return D_ZST; }
        return sc_d(int_conv(m, x.y, w[1], w[2], w[3] != 0u), w[2]);
    }
    case I_GADDR: {
        uint d = slot(m, TY_PTR);
        m_op(m, OP_GLOBALADDR, TY_PTR, w[1], d, w[0], 0u);
        return sc_d(d, TY_PTR);
    }
    case I_FIELD: {
        uint4 p = V(0);
        uint meta = (w[2] != 0u && d_has_meta(p)) ? p.w : FL_NONE;
        return pl_d(d_base(p), p.y, p.z + w[1], meta);
    }
    case I_FAT: {
        uint4 a = V(0);
        uint4 mm = V(1);
        uint4 f = obj(m, 16u, 8u);
        st(m, f, TY_PTR, a.y);
        st(m, uint4(f.x, f.y, f.z + 8u, f.w), TY_I64, mm.y);
        return f;
    }
    case I_META:
        return sc_d(V(0).w, TY_I64);
    case I_FIN_END: {
        place(m, m.init_blk);
        br(m, m.body_blk);
        block(m);
        if (m.far_size > 0u) { m.far_base = slot_bytes(m, max(m.far_size, 32u), m.far_align); }
        if (m.emit && m.op_lo - m.op_base < m.op_cap) { m.ops[m.op_lo - m.op_base].a = align_up(m.frame, 16u); }
        return D_EMPTY;
    }
    default:
        m_fail(m, ST_BAD_OPCODE);
        return D_ZST;
    }
#undef V
}

// The function's program (`words[lo..hi]`, `n` instructions) with its value table at `vals`.
inline void run(thread Mach& m, device const uint* words, uint lo, uint hi, uint n, device uint4* vals,
                device uint* argv) {
    m_op(m, OP_PROLOGUE, TY_I64, 0u, 0u, 0u, 0u);
    m.init_blk = new_block(m);
    m.body_blk = new_block(m);
    uint pc = lo;
    n = min(n, FL_MAX_INSTR);
    for (uint i = 0u; i < n; i++) {
        if (!fuel_take(m.fuel)) { m_fail(m, ST_FUEL); break; }
        if (pc >= hi || m.status != ST_OK) { m_fail(m, ST_BAD_OPERAND); break; }
        uint h = words[pc];
        uint len = h >> 8;
        if (len == 0u || pc + len > hi) { m_fail(m, ST_BAD_OPERAND); break; }
        device const uint* w = words + pc + 1u;
        pc += len;
        vals[i] = D_EMPTY;
        vals[i] = step(m, h & 0xFFu, w, len - 1u, vals, i, argv);
    }
}

inline Mach mach_new(device FlOp* ops, device uint* blocks, uint4 caps, bool emit, uint op_lo, uint blk_lo,
                     uint far_base, device atomic_uint* pool) {
    Mach m;
    m.ops = ops;
    m.blocks = blocks;
    m.op_base = caps.x;
    m.blk_base = caps.y;
    m.op_cap = caps.z;
    m.blk_cap = caps.w;
    m.emit = emit;
    m.op_lo = op_lo;
    m.blk_lo = blk_lo;
    m.far_base = far_base;
    m.n_ops = 0u;
    m.n_blocks = 0u;
    m.bound = 0u;
    m.frame = FL_OUT_ARGS;
    m.far_size = 0u;
    m.far_align = 16u;
    m.init_blk = 0u;
    m.body_blk = 0u;
    m.sret = FL_NONE;
    for (uint k = 0u; k < FL_MAX_PARAMS; k++) { m.pslots[k] = 0u; }
    m.status = ST_OK;
    m.fuel = fuel_begin(pool, FL_FUEL_CAP, FL_FUEL_FREE);
    return m;
}

// fns[f] = (first word, end word, instructions, first value-table entry); meta[f] = (bound, status, far base, steps).
kernel void fl_count(device const uint* words [[buffer(0)]], device const uint4* fns [[buffer(1)]],
                     device uint4* vals [[buffer(2)]], device uint* n_ops [[buffer(3)]],
                     device uint* n_blocks [[buffer(4)]], device uint4* meta [[buffer(5)]],
                     device atomic_uint* ctl [[buffer(6)]], constant uint& nfn [[buffer(7)]],
                     device uint* argv [[buffer(8)]], uint gid [[thread_position_in_grid]]) {
    if (gid >= nfn) { return; }
    uint4 f = fns[gid];
    Mach m = mach_new(nullptr, nullptr, uint4(0u), false, 0u, 0u, 0u, &ctl[0]);
    if (!fuel_alive(&ctl[0])) {
        m.status = ST_FUEL;
    } else {
        run(m, words, f.x, f.y, f.z, vals + f.w, argv + gid * (2u * FL_MAX_ARGS + 2u));
    }
    n_ops[gid] = m.status == ST_OK ? m.n_ops : 0u;
    n_blocks[gid] = m.status == ST_OK ? m.n_blocks : 0u;
    meta[gid] = uint4(m.bound, m.status, m.far_base, 0u);
}

kernel void fl_emit(device const uint* words [[buffer(0)]], device const uint4* fns [[buffer(1)]],
                    device uint4* vals [[buffer(2)]], device const uint* op_lo [[buffer(3)]],
                    device const uint* blk_lo [[buffer(4)]], device uint4* meta [[buffer(5)]],
                    device atomic_uint* ctl [[buffer(6)]], constant uint& nfn [[buffer(7)]],
                    device uint* argv [[buffer(8)]], device FlOp* ops [[buffer(9)]],
                    device uint* blocks [[buffer(10)]], constant uint4& caps [[buffer(11)]],
                    device const uint* n_ops [[buffer(12)]], device const uint* n_blocks [[buffer(13)]],
                    uint gid [[thread_position_in_grid]]) {
    if (gid >= nfn) { return; }
    uint4 mt = meta[gid];
    if (mt.y != ST_OK) { return; }
    uint4 f = fns[gid];
    Mach m = mach_new(ops, blocks, caps, true, op_lo[gid], blk_lo[gid], mt.z, &ctl[0]);
    if (!fuel_alive(&ctl[0])) {
        m.status = ST_FUEL;
    } else {
        run(m, words, f.x, f.y, f.z, vals + f.w, argv + gid * (2u * FL_MAX_ARGS + 2u));
    }
    if (m.status == ST_OK && (m.n_ops != n_ops[gid] || m.n_blocks != n_blocks[gid])) { m.status = ST_COUNT_MISMATCH; }
    meta[gid] = uint4(mt.x, m.status, mt.z, 0u);
}
