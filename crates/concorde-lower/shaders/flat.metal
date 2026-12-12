// Flat emission on the GPU: `src/flat/twin/` line by line (the CPU twin is the reference; tests/flat_gpu.rs and
// `CONCORDE_FLAT=gpucheck` compare the two). One thread per function: `fl_count` runs the function's program without
// writing (ops, blocks, code-size bound, far-area base), a scan of the counts gives each function its first op and
// block, and `fl_emit` runs it again and writes. Op indices and block ids are the batch's base plus the position. The constants (`OP_*`, `TY_*`, `I_*` opcodes of the program, `ST_*` statuses, `MAX_WORDS`) and
// the fuel helper are prepended by `gpu.rs`.
//
// Loops: the instruction loop (at most the function's count, itself at most FL_MAX_INSTR), the parameter loops (at most
// FL_MAX_PARAMS) and the argument loops (at most FL_MAX_ARGS) take one fuel step per iteration. The walk never makes a
// program longer than FL_MAX_FN_WORDS words, and a function takes at most two steps per word, so the cap is never
// reached by a program the walk made.

struct FlOp {
    uchar code;
    uchar ty;
    ushort flags;
    uint d;
    uint a;
    uint b;
};

struct Mach {
    device FlOp* ops;
    device uint* blocks;
    // The output's first op index and block id, and its lengths.
    uint op_base;
    uint blk_base;
    uint op_cap;
    uint blk_cap;
    bool emit;
    uint op_lo;
    uint blk_lo;
    uint far_base;
    uint n_ops;
    uint n_blocks;
    uint bound;
    uint frame;
    uint far_size;
    uint far_align;
    uint init_blk;
    uint body_blk;
    uint sret;
    uint pslots[FL_MAX_PARAMS];
    uint status;
    GpuFuel fuel;
};

#define D_EMPTY uint4(0u, 0u, 0u, 0u)
#define D_ZST uint4(DESC_ZST, 0u, 0u, 0u)

inline uint tsize(uint ty) { return 1u << TY_LOG2[ty & 7u]; }
inline uint reach_of(uint ty) {
    uint s = tsize(ty);
    return s == 1u ? 4096u : s == 2u ? 8192u : s == 4u ? 16384u : 32768u;
}
inline uint abi_of(uint size) { return size == 0u ? 0u : size <= 8u ? 1u : size <= 16u ? 2u : 3u; }
inline uint d_tag(uint4 d) { return d.x & 3u; }
inline uint d_ty(uint4 d) { return (d.x >> 4) & 15u; }
inline uint d_base(uint4 d) { return (d.x >> 8) & 3u; }
inline bool d_has_meta(uint4 d) { return (d.x & DESC_META) != 0u; }
inline uint4 sc_d(uint slot, uint ty) { return uint4(DESC_SC | (ty << 4), slot, 0u, 0u); }
inline uint4 pl_d(uint kind, uint base, uint off, uint meta) {
    uint m = meta != FL_NONE ? DESC_META : 0u;
    return uint4(DESC_PL | (kind << 8) | m, base, off, meta);
}
inline uint align_up(uint x, uint a) { return (x + a - 1u) & ~(a - 1u); }
// Bytes copied by CopyN / Memcpy in 32-byte and then 8/4/2/1-byte chunks (`concorde_codegen::ir::copy_chunks`).
inline uint copy_chunks(uint n) { return (n >> 5) + ((n >> 3) & 3u) + ((n >> 2) & 1u) + ((n >> 1) & 1u) + (n & 1u); }

inline void m_fail(thread Mach& m, uint s) {
    if (m.status == ST_OK) { m.status = s; }
}

// FuncBuilder.

inline void m_op(thread Mach& m, uint code, uint ty, uint flags, uint d, uint a, uint b) {
    uint w = code == OP_CONST ? 5u : (code == OP_COPYN || code == OP_MEMCPY) ? 2u + 2u * copy_chunks(b) : uint(MAX_WORDS[code]);
    m.bound += w;
    if (m.emit) {
        uint i = m.op_lo + m.n_ops - m.op_base;
        if (i < m.op_cap) {
            FlOp o;
            o.code = uchar(code);
            o.ty = uchar(ty);
            o.flags = ushort(flags);
            o.d = d;
            o.a = a;
            o.b = b;
            m.ops[i] = o;
        } else {
            m_fail(m, ST_COUNT_MISMATCH);
        }
    }
    m.n_ops += 1u;
}

inline uint slot_bytes(thread Mach& m, uint size, uint align) {
    uint off = align_up(m.frame, align);
    m.frame = off + size;
    uint r = size == 1u ? 4096u : size == 2u ? 8192u : size == 4u ? 16384u : 32768u;
    if (size <= 16u && off + size > r) { m_fail(m, ST_OUT_OF_REACH); }
    return off;
}

inline uint slot(thread Mach& m, uint ty) { return slot_bytes(m, tsize(ty), tsize(ty)); }

inline uint new_block(thread Mach& m) {
    uint b = m.blk_lo + m.n_blocks;
    m.n_blocks += 1u;
    return b;
}

inline void place(thread Mach& m, uint b) {
    if (m.emit) {
        uint i = b - m.blk_base;
        if (i < m.blk_cap) { m.blocks[i] = m.op_lo + m.n_ops; } else { m_fail(m, ST_COUNT_MISMATCH); }
    }
}

inline void block(thread Mach& m) { place(m, new_block(m)); }
inline void br(thread Mach& m, uint b) { m_op(m, OP_BR, TY_I8, 0u, 0u, b, 0u); }

inline uint konst(thread Mach& m, uint ty, uint lo, uint hi) {
    uint d = slot(m, ty);
    m_op(m, OP_CONST, ty, 0u, d, lo, hi);
    return d;
}

inline void copy_op(thread Mach& m, uint ty, uint d, uint a) { m_op(m, OP_COPY, ty, 0u, d, a, 0u); }

// Places and memory.

inline uint4 obj(thread Mach& m, uint size, uint align) {
    align = max(align, 1u);
    if (size > 16u) {
        uint a = max(align, 8u);
        uint o = align_up(m.far_size, a);
        m.far_size = o + size;
        m.far_align = max(m.far_align, a);
        return pl_d(DESC_FAR, o, 0u, FL_NONE);
    }
    uint o = slot_bytes(m, max(size, 1u), size >= 8u ? max(align, 8u) : align);
    return pl_d(DESC_FR, o, 0u, FL_NONE);
}

inline uint addr(thread Mach& m, uint4 p) {
    uint b = p.y;
    uint off = p.z;
    uint k = d_base(p);
    if (k == DESC_FR) {
        uint d = slot(m, TY_PTR);
        m_op(m, OP_FRAMEADDR, TY_PTR, 0u, d, b + off, 0u);
        return d;
    }
    if (k == DESC_FAR) {
        uint d = slot(m, TY_PTR);
        m_op(m, OP_FRAMEADDR, TY_PTR, 0u, d, m.far_base + b + off, 0u);
        return d;
    }
    if (off == 0u) { return b; }
    uint d = slot(m, TY_PTR);
    m_op(m, OP_ADDI, TY_I64, 0u, d, b, off);
    return d;
}

inline uint ld(thread Mach& m, uint4 p, uint ty) {
    uint sz = tsize(ty);
    uint d = slot(m, ty);
    uint b = p.y;
    uint off = p.z;
    uint k = d_base(p);
    if (k == DESC_FR && (b + off) % sz == 0u && b + off + sz <= reach_of(ty)) {
        copy_op(m, ty, d, b + off);
    } else if (k == DESC_PTR && off % sz == 0u && off / sz < 4096u) {
        m_op(m, OP_LOAD, ty, 0u, d, b, off);
    } else {
        uint a = addr(m, p);
        m_op(m, OP_LOAD, ty, 0u, d, a, 0u);
    }
    return d;
}

inline void st(thread Mach& m, uint4 p, uint ty, uint v) {
    uint sz = tsize(ty);
    uint b = p.y;
    uint off = p.z;
    uint k = d_base(p);
    if (k == DESC_FR && (b + off) % sz == 0u && b + off + sz <= reach_of(ty)) {
        copy_op(m, ty, b + off, v);
    } else if (k == DESC_PTR && off % sz == 0u && off / sz < 4096u) {
        m_op(m, OP_STORE, ty, 0u, b, v, off);
    } else {
        uint a = addr(m, p);
        m_op(m, OP_STORE, ty, 0u, a, v, 0u);
    }
}

inline void mcopy(thread Mach& m, uint4 dst, uint4 src, uint n) {
    if (n == 0u) { return; }
    if (d_base(dst) == DESC_FR && d_base(src) == DESC_FR) {
        uint a = dst.y + dst.z;
        uint b = src.y + src.z;
        if (a < 4096u && b < 4096u && n <= 32768u) {
            m_op(m, OP_COPYN, TY_I8, 0u, a, b, n);
            return;
        }
    }
    uint d = addr(m, dst);
    uint s = addr(m, src);
    m_op(m, OP_MEMCPY, TY_I8, 0u, d, s, n);
}

// Values.

inline uint4 load_v(thread Mach& m, uint4 p, uint size, uint sc) {
    if (size == 0u) { return D_ZST; }
    if (sc != FL_NO_SC) { return sc_d(ld(m, p, sc), sc); }
    return p;
}

inline void store_v(thread Mach& m, uint4 dst, uint4 v, uint size) {
    uint t = d_tag(v);
    if (t == DESC_SC) {
        st(m, dst, d_ty(v), v.y);
    } else if (t == DESC_PL) {
        bool same = d_base(dst) == d_base(v) && d_base(dst) != DESC_PTR && dst.y + dst.z == v.y + v.z;
        if (!same) { mcopy(m, dst, v, size); }
    }
}

inline uint4 v_place(thread Mach& m, uint4 v, uint size, uint align) {
    uint t = d_tag(v);
    if (t == DESC_PL) { return v; }
    if (t == DESC_SC) {
        uint4 p = obj(m, size, align);
        st(m, p, d_ty(v), v.y);
        return p;
    }
    return obj(m, 0u, 1u);
}

inline uint msc(thread Mach& m, uint4 v, uint ty) {
    uint t = d_tag(v);
    if (t == DESC_SC) { return v.y; }
    if (t == DESC_PL) { return ld(m, v, ty); }
    m_fail(m, ST_BAD_OPERAND);
    return 0u;
}

