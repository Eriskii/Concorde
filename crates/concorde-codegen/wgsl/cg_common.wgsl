// Shared helpers for `cg_measure` and `cg_emit` (port of shaders/cg_prelude.metal).
// Requires the including kernel module to provide `ops_word(idx)` (Op storage) and `blob_at(idx)` (stencil blob).

const NO_STENCIL: u32 = 0xFFFFu;
const NO_DIRECT: u32 = 0xFFu;

struct Op {
    code: u32,
    ty: u32,
    flags: u32,
    d: u32,
    a: u32,
    b: u32,
}

fn load_op(gid: u32) -> Op {
    let base = gid * 4u;
    let w0 = ops_word(base);
    return Op(w0 & 0xFFu, (w0 >> 8u) & 0xFFu, (w0 >> 16u) & 0xFFFFu,
              ops_word(base + 1u), ops_word(base + 2u), ops_word(base + 3u));
}

fn unpack_ca(flags: u32) -> u32 {
    let lo = (flags >> 3u) & 7u;
    if (lo == 0u) { return 0u; }
    return lo | ((flags >> 10u) & 8u);
}

fn unpack_cb(flags: u32) -> u32 {
    let lo = (flags >> 6u) & 7u;
    if (lo == 0u) { return 0u; }
    return lo | ((flags >> 11u) & 8u);
}

fn unpack_fd(flags: u32) -> u32 {
    let lo = (flags >> 9u) & 7u;
    if (lo == 0u) { return 0u; }
    return lo | ((flags >> 12u) & 8u);
}

fn has_dead_d(flags: u32) -> bool {
    return ((flags & 0x8000u) != 0u) && (((flags >> 9u) & 7u) == 0u);
}

fn cache_reg(k: u32) -> u32 {
    if (k >= 1u && k <= 3u) { return 11u + k; }
    if (k >= 4u && k <= 7u) { return 15u + k; }
    if (k >= 9u && k <= 12u) { return 14u + k; }
    if (k == 13u) { return 15u; }
    return 0u;
}

fn const_direct_reg(op: Op) -> u32 {
    if (op.code == OP_CONST && (op.flags & 0x1000u) != 0u && (op.ty <= 3u || op.ty == 7u)) {
        return cache_reg(unpack_fd(op.flags));
    }
    return 0u;
}

fn direct_reg_words(op: Op, id: u32) -> u32 {
    if (id == NO_STENCIL) { return NO_DIRECT; }
    let flags = op.flags;
    let ra = cache_reg(unpack_ca(flags));
    if (ra == 0u) { return NO_DIRECT; }
    let rb = cache_reg(unpack_cb(flags));
    let rd = cache_reg(unpack_fd(flags));
    let reg_only = (flags & 0x1000u) != 0u;
    let ty = op.ty;
    switch (op.code) {
        case OP_COPY: {
            if (rd != 0u && reg_only && (ty <= 3u || ty == 7u)) {
                if (ra == rd) { return 0u; }
                return 1u;
            }
            return NO_DIRECT;
        }
        case OP_ADD, OP_SUB, OP_MUL, OP_SHL, OP_LSHR, OP_ASHR: {
            if (rb != 0u && rd != 0u && reg_only && (ty == 2u || ty == 3u || ty == 7u)) { return 1u; }
            return NO_DIRECT;
        }
        case OP_AND, OP_OR, OP_XOR: {
            if (rb != 0u && rd != 0u && reg_only && (ty <= 3u || ty == 7u)) { return 1u; }
            return NO_DIRECT;
        }
        case OP_ADDI, OP_SUBI: {
            if (rd != 0u && reg_only && (ty == 2u || ty == 3u || ty == 7u) && op.b < 4096u) { return 1u; }
            return NO_DIRECT;
        }
        case OP_ANDI, OP_ORI, OP_XORI: {
            let b = op.b;
            let max_b = select(65536u, 256u, ty == 0u);
            let imm_ok = b < max_b && (b == 0u || (b & (b + 1u)) == 0u || (b & (b - 1u)) == 0u);
            if (rd != 0u && reg_only && (ty <= 3u || ty == 7u) && imm_ok) {
                if ((op.code == OP_ORI || op.code == OP_XORI) && b == 0u && ra == rd) { return 0u; }
                return 1u;
            }
            return NO_DIRECT;
        }
        case OP_SHLI, OP_ASHRI: {
            let width = select(32u, 64u, ty == 3u || ty == 7u);
            if (rd != 0u && reg_only && (ty == 2u || ty == 3u || ty == 7u) && op.b < width) { return 1u; }
            return NO_DIRECT;
        }
        case OP_LSHRI: {
            var max_sh2 = 0u;
            if (ty == 0u) { max_sh2 = 8u; }
            else if (ty == 1u) { max_sh2 = 16u; }
            else if (ty == 2u) { max_sh2 = 32u; }
            else if (ty == 3u || ty == 7u) { max_sh2 = 64u; }
            if (rd != 0u && reg_only && max_sh2 != 0u && op.b < max_sh2) { return 1u; }
            return NO_DIRECT;
        }
        case OP_NEG, OP_NOT: {
            if (rd != 0u && reg_only && (ty == 2u || ty == 3u)) { return 1u; }
            return NO_DIRECT;
        }
        case OP_ZEXT: {
            if (rd != 0u && reg_only && ty >= 1u && ty <= 3u) { return 1u; }
            return NO_DIRECT;
        }
        case OP_SEXT: {
            if (rd != 0u && reg_only && (ty == 2u || ty == 3u)) { return 1u; }
            return NO_DIRECT;
        }
        case OP_TRUNC: {
            if (rd != 0u && reg_only && ty <= 3u) {
                if (ty == 3u && ra == rd) { return 0u; }
                return 1u;
            }
            return NO_DIRECT;
        }
        case OP_LOAD: {
            if (rd != 0u && reg_only && (ty <= 3u || ty == 7u)) {
                let s = select(ty, 3u, ty == 7u);
                if ((op.b & ((1u << s) - 1u)) == 0u && (op.b >> s) < 4096u) { return 1u; }
            }
            return NO_DIRECT;
        }
        case OP_STORE: {
            if (rb != 0u && (ty <= 3u || ty == 7u)) {
                let s = select(ty, 3u, ty == 7u);
                if ((op.b & ((1u << s) - 1u)) == 0u && (op.b >> s) < 4096u) { return 1u; }
            }
            return NO_DIRECT;
        }
        case OP_LOAD_IDX: {
            if (rb != 0u && rd != 0u && reg_only && (ty <= 3u || ty == 7u)) {
                let s = select(ty, 3u, ty == 7u);
                let sub = flags & 7u;
                if (sub == 0u || sub == s) { return 1u; }
            }
            return NO_DIRECT;
        }
        case OP_STORE_IDX: {
            if (rb != 0u && rd != 0u && (ty <= 3u || ty == 7u)) {
                let s = select(ty, 3u, ty == 7u);
                let sub = flags & 7u;
                if (sub == 0u || sub == s) { return 1u; }
            }
            return NO_DIRECT;
        }
        case OP_PTRIDX: {
            if (rb != 0u && rd != 0u && reg_only && ty == 3u && (flags & 7u) <= 4u) { return 1u; }
            return NO_DIRECT;
        }
        case OP_ICMP_EQ, OP_ICMP_NE, OP_ICMP_ULT, OP_ICMP_ULE, OP_ICMP_SLT, OP_ICMP_SLE: {
            let is_signed = op.code >= OP_ICMP_SLT;
            let ty_ok = select(ty <= 3u || ty == 7u, ty == 2u || ty == 3u, is_signed);
            let sub = flags & 7u;
            if (rd != 0u && reg_only && ty_ok && ((sub == 0u && rb != 0u) || (sub == 1u && op.b < 4096u))) {
                return 2u;
            }
            return NO_DIRECT;
        }
        case OP_JMPNZ, OP_JMPZ: {
            if (ty == 0u) { return 2u; }
            return NO_DIRECT;
        }
        case OP_JMP_EQ, OP_JMP_NE, OP_JMP_ULT, OP_JMP_ULE, OP_JMP_SLT, OP_JMP_SLE: {
            let is_signed = op.code >= OP_JMP_SLT;
            let ty_ok = select(ty <= 3u || ty == 7u, ty == 2u || ty == 3u, is_signed);
            let sub = flags & 7u;
            if (ty_ok && ((sub == 0u && rb != 0u) || (sub == 1u && op.b < 4096u))) { return 3u; }
            return NO_DIRECT;
        }
        case OP_ADDOVF_U, OP_ADDOVF_S, OP_SUBOVF_U, OP_SUBOVF_S: {
            if (ty == 2u || ty == 3u) {
                let sub = flags & 7u;
                if (sub == 0u) {
                    let s = ty;
                    if (rb != 0u && (op.d & ((1u << s) - 1u)) == 0u && op.d < 4096u - (1u << s)) { return 4u; }
                } else if (sub == 2u) {
                    if (rb != 0u && rd != 0u && reg_only) { return 1u; }
                } else if (sub == 3u) {
                    if (rd != 0u && reg_only && op.b < 4096u) { return 1u; }
                }
            }
            return NO_DIRECT;
        }
        default: { return NO_DIRECT; }
    }
}

fn direct_reg_word0(op: Op) -> u32 {
    let flags = op.flags;
    let ra = cache_reg(unpack_ca(flags));
    let rb = cache_reg(unpack_cb(flags));
    let rd = cache_reg(unpack_fd(flags));
    let wide = (op.ty == 3u || op.ty == 7u);
    let sf = select(0u, 1u << 31u, wide);
    switch (op.code) {
        case OP_COPY: { return select(0x2A0003E0u, 0xAA0003E0u, wide) | (ra << 16u) | rd; }
        case OP_ADD: { return 0x0B000000u | sf | (rb << 16u) | (ra << 5u) | rd; }
        case OP_SUB: { return 0x4B000000u | sf | (rb << 16u) | (ra << 5u) | rd; }
        case OP_MUL: { return 0x1B007C00u | sf | (rb << 16u) | (ra << 5u) | rd; }
        case OP_AND: { return 0x0A000000u | sf | (rb << 16u) | (ra << 5u) | rd; }
        case OP_OR: { return 0x2A000000u | sf | (rb << 16u) | (ra << 5u) | rd; }
        case OP_XOR: { return 0x4A000000u | sf | (rb << 16u) | (ra << 5u) | rd; }
        case OP_SHL: { return 0x1AC02000u | sf | (rb << 16u) | (ra << 5u) | rd; }
        case OP_LSHR: { return 0x1AC02400u | sf | (rb << 16u) | (ra << 5u) | rd; }
        case OP_ASHR: { return 0x1AC02800u | sf | (rb << 16u) | (ra << 5u) | rd; }
        case OP_ADDI: { return 0x11000000u | sf | (op.b << 10u) | (ra << 5u) | rd; }
        case OP_SUBI: { return 0x51000000u | sf | (op.b << 10u) | (ra << 5u) | rd; }
        case OP_ANDI, OP_ORI, OP_XORI: {
            if (op.b == 0u) {
                if (op.code == OP_ANDI) { return 0x2A1F03E0u | sf | rd; }
                return select(0x2A0003E0u, 0xAA0003E0u, wide) | (ra << 16u) | rd;
            }
            var base = 0u;
            if (op.code == OP_ANDI) {
                base = select(0x12000000u, 0x92400000u, wide);
            } else if (op.code == OP_ORI) {
                base = select(0x32000000u, 0xB2400000u, wide);
            } else {
                base = select(0x52000000u, 0xD2400000u, wide);
            }
            if ((op.b & (op.b + 1u)) == 0u) {
                let imms = countOneBits(op.b) - 1u;
                return base | (imms << 10u) | (ra << 5u) | rd;
            }
            let width = select(32u, 64u, wide);
            let immr = (width - countTrailingZeros(op.b)) & (width - 1u);
            return base | (immr << 16u) | (ra << 5u) | rd;
        }
        case OP_SHLI: {
            let width = select(32u, 64u, wide);
            let immr = (width - op.b) & (width - 1u);
            let imms = width - 1u - op.b;
            return select(0x53000000u, 0xD3400000u, wide) | (immr << 16u) | (imms << 10u) | (ra << 5u) | rd;
        }
        case OP_LSHRI: {
            let imms = select(31u, 63u, wide);
            return select(0x53000000u, 0xD3400000u, wide) | (op.b << 16u) | (imms << 10u) | (ra << 5u) | rd;
        }
        case OP_ASHRI: {
            let imms = select(31u, 63u, wide);
            return select(0x13000000u, 0x93400000u, wide) | (op.b << 16u) | (imms << 10u) | (ra << 5u) | rd;
        }
        case OP_NEG: { return 0x4B0003E0u | sf | (ra << 16u) | rd; }
        case OP_NOT: { return 0x2A2003E0u | sf | (ra << 16u) | rd; }
        case OP_ZEXT: {
            let sub = flags & 7u;
            if (sub == 0u) { return 0x53001C00u | (ra << 5u) | rd; }
            if (sub == 1u) { return 0x53003C00u | (ra << 5u) | rd; }
            return 0x2A0003E0u | (ra << 16u) | rd;
        }
        case OP_SEXT: {
            let sub = flags & 7u;
            if (wide) {
                let imms = select(31u, select(15u, 7u, sub == 1u), sub == 0u);
                return 0x93400000u | (imms << 10u) | (ra << 5u) | rd;
            }
            let imms = select(15u, 7u, sub == 0u);
            return 0x13000000u | (imms << 10u) | (ra << 5u) | rd;
        }
        case OP_TRUNC: {
            if (op.ty == 0u) { return 0x53001C00u | (ra << 5u) | rd; }
            if (op.ty == 1u) { return 0x53003C00u | (ra << 5u) | rd; }
            if (op.ty == 2u) { return 0x2A0003E0u | (ra << 16u) | rd; }
            return 0xAA0003E0u | (ra << 16u) | rd;
        }
        case OP_LOAD: {
            let s = select(op.ty, 3u, op.ty == 7u);
            return 0x39400000u | (s << 30u) | ((op.b >> s) << 10u) | (ra << 5u) | rd;
        }
        case OP_STORE: {
            let s = select(op.ty, 3u, op.ty == 7u);
            return 0x39000000u | (s << 30u) | ((op.b >> s) << 10u) | (rb << 5u) | ra;
        }
        case OP_LOAD_IDX: {
            let s = select(op.ty, 3u, op.ty == 7u);
            let scaled = select(0u, 1u, (flags & 7u) != 0u);
            return 0x38606800u | (s << 30u) | (rb << 16u) | (scaled << 12u) | (ra << 5u) | rd;
        }
        case OP_STORE_IDX: {
            let s = select(op.ty, 3u, op.ty == 7u);
            let scaled = select(0u, 1u, (flags & 7u) != 0u);
            return 0x38206800u | (s << 30u) | (rd << 16u) | (scaled << 12u) | (rb << 5u) | ra;
        }
        case OP_PTRIDX: { return 0x8B000000u | (rb << 16u) | ((flags & 7u) << 10u) | (ra << 5u) | rd; }
        case OP_JMPNZ: { return 0x34000040u | ra; }
        case OP_JMPZ: { return 0x35000040u | ra; }
        case OP_ICMP_EQ, OP_ICMP_NE, OP_ICMP_ULT, OP_ICMP_ULE, OP_ICMP_SLT, OP_ICMP_SLE,
             OP_JMP_EQ, OP_JMP_NE, OP_JMP_ULT, OP_JMP_ULE, OP_JMP_SLT, OP_JMP_SLE: {
            if ((flags & 7u) == 0u) {
                return 0x6B00001Fu | sf | (rb << 16u) | (ra << 5u);
            }
            return 0x7100001Fu | sf | (op.b << 10u) | (ra << 5u);
        }
        case OP_ADDOVF_U, OP_ADDOVF_S: {
            let sub = flags & 7u;
            if (sub == 0u) { return 0x2B000000u | sf | (rb << 16u) | (ra << 5u); }
            if (sub == 2u) { return 0x2B000000u | sf | (rb << 16u) | (ra << 5u) | rd; }
            return 0x31000000u | sf | (op.b << 10u) | (ra << 5u) | rd;
        }
        case OP_SUBOVF_U, OP_SUBOVF_S: {
            let sub = flags & 7u;
            if (sub == 0u) { return 0x6B000000u | sf | (rb << 16u) | (ra << 5u); }
            if (sub == 2u) { return 0x6B000000u | sf | (rb << 16u) | (ra << 5u) | rd; }
            return 0x71000000u | sf | (op.b << 10u) | (ra << 5u) | rd;
        }
        default: { return 0u; }
    }
}

fn direct_reg_inv_cond(code: u32) -> u32 {
    let k = select(code - OP_ICMP_EQ, code - OP_JMP_EQ, code >= OP_JMP_EQ);
    if (k == 0u) { return 1u; }
    if (k == 1u) { return 0u; }
    if (k == 2u) { return 2u; }
    if (k == 3u) { return 8u; }
    if (k == 4u) { return 10u; }
    return 12u;
}

fn direct_reg_icmp_cset(op: Op) -> u32 {
    let rd = cache_reg(unpack_fd(op.flags));
    return 0x1A9F07E0u | (direct_reg_inv_cond(op.code) << 12u) | rd;
}

fn direct_reg_jmp_bcond(code: u32) -> u32 {
    return 0x54000040u | direct_reg_inv_cond(code);
}

fn direct_reg_ovf_cset(code: u32) -> u32 {
    if (code == OP_ADDOVF_U) { return 0x1A9F37E3u; }
    if (code == OP_SUBOVF_U) { return 0x1A9F27E3u; }
    return 0x1A9F77E3u;
}

fn blob_lut(idx: u32) -> u32 {
    let v = blob_at(blob_at(2u) + (idx >> 1u));
    if ((idx & 1u) != 0u) { return v >> 16u; }
    return v & 0xFFFFu;
}

fn stencil_id(op: Op) -> u32 {
    let code = op.code;
    var sub = op.flags & 7u;
    let rule = (blob_at(blob_at(6u) + (code >> 2u)) >> ((code & 3u) * 8u)) & 0xFFu;
    if (rule == RULE_B12) {
        sub = select(0u, 1u, op.b >= 4096u);
    } else if (code == OP_PROLOGUE && sub == 0u && op.a < 4096u) {
        sub = select(2u, 3u, op.a == 0u);
    }
    return blob_lut(((code * 8u) + op.ty) * 8u + sub);
}

fn stencil_words(id: u32) -> u32 {
    return (blob_at(blob_at(3u) + 2u * id) >> 16u) & 0xFFu;
}

fn copy_chunks(n: u32) -> u32 {
    return (n >> 5u) + ((n >> 3u) & 3u) + ((n >> 2u) & 1u) + ((n >> 1u) & 1u) + (n & 1u);
}

fn const_value(op: Op) -> U64 {
    let v = U64(op.a, op.b);
    if (op.ty == 0u) { return U64(v.lo & 0xFFu, 0u); }
    if (op.ty == 1u) { return U64(v.lo & 0xFFFFu, 0u); }
    if (op.ty == 2u || op.ty == 5u) { return U64(v.lo, 0u); }
    return v;
}

struct ConstPlan {
    count: u32,
    neg: bool,
    wide: bool,
}

fn const_plan(op: Op) -> ConstPlan {
    let v = const_value(op);
    let wide = (op.ty == 3u || op.ty == 6u || op.ty == 7u);
    let nch = select(2u, 4u, wide);
    var nz = 0u;
    var nf = 0u;
    for (var k = 0u; k < nch; k = k + 1u) {
        let c = u64_shr(v, 16u * k).lo & 0xFFFFu;
        nz = nz + select(0u, 1u, c != 0u);
        nf = nf + select(0u, 1u, c != 0xFFFFu);
    }
    let neg = nf < nz;
    let count = max(select(nz, nf, neg), 1u);
    return ConstPlan(count, neg, wide);
}

fn op_words(op: Op) -> u32 {
    if (op.code == OP_CONST) {
        let plan = const_plan(op);
        return plan.count + 1u;
    }
    if (op.code == OP_COPYN || op.code == OP_MEMCPY) {
        return 2u + 2u * copy_chunks(op.b);
    }
    let id = stencil_id(op);
    if (id == NO_STENCIL) { return 0u; }
    return stencil_words(id);
}

fn fwd_scale(kind: u32) -> u32 {
    if (kind <= 4u) { return kind - 1u; }
    return kind - 3u;
}

fn op_prod_kind(op: Op) -> u32 {
    if (op.code == OP_CONST) {
        if (const_direct_reg(op) != 0u) { return 0u; }
        if (op.ty == 0u) { return 1u; }
        if (op.ty == 1u) { return 2u; }
        if (op.ty == 2u || op.ty == 5u) { return 3u; }
        if (op.ty == 3u || op.ty == 6u || op.ty == 7u) { return 4u; }
        return 0u;
    }
    if (op.code == OP_COPYN || op.code == OP_MEMCPY) { return 0u; }
    if (op.code == OP_RETVAL && (op.flags & 7u) == 1u) { return 0u; }
    let id = stencil_id(op);
    if (id == NO_STENCIL || direct_reg_words(op, id) != NO_DIRECT) { return 0u; }
    return (blob_at(blob_at(3u) + 2u * id + 1u) >> 16u) & 7u;
}

fn can_forward(prev: Op, curr: Op, curr_id: u32) -> bool {
    if (curr_id == NO_STENCIL) { return false; }
    let cons = (blob_at(blob_at(3u) + 2u * curr_id + 1u) >> 19u) & 7u;
    if (cons == 0u) { return false; }
    let prod = op_prod_kind(prev);
    if (prod != cons || prev.d != curr.a) { return false; }
    let s = fwd_scale(cons);
    return (curr.a & ((1u << s) - 1u)) == 0u && (curr.a >> s) < 4096u;
}

fn forward_b_mov(prev: Op, curr: Op, curr_id: u32) -> u32 {
    if (curr_id == NO_STENCIL) { return 0u; }
    let cons_b = (blob_at(blob_at(3u) + 2u * curr_id + 1u) >> 22u) & 7u;
    if (cons_b == 0u) { return 0u; }
    let prod = op_prod_kind(prev);
    if (prod != cons_b || prev.d != curr.b || curr.a == curr.b) { return 0u; }
    let s = fwd_scale(cons_b);
    if ((curr.b & ((1u << s) - 1u)) != 0u || (curr.b >> s) >= 4096u) { return 0u; }
    if (cons_b <= 3u) { return 0x2A0003E1u; }
    if (cons_b == 4u) { return 0xAA0003E1u; }
    if (cons_b == 5u) { return 0x1E204001u; }
    return 0x1E604001u;
}

fn can_forward_x9(prev: Op, curr: Op, curr_id: u32) -> bool {
    if (curr_id == NO_STENCIL) { return false; }
    let cx9 = (blob_at(blob_at(3u) + 2u * curr_id + 1u) >> 25u) & 3u;
    if (cx9 == 0u) { return false; }
    if (op_prod_kind(prev) != 4u) { return false; }
    let slot = select(curr.a, curr.d, cx9 == 2u);
    return prev.d == slot && (slot & 7u) == 0u && (slot >> 3u) < 4096u;
}

fn can_skip_store(curr: Op, next: Op) -> bool {
    if (next.code == OP_CONST || next.code == OP_COPYN || next.code == OP_MEMCPY) { return false; }
    let next_id = stencil_id(next);
    if (next_id == NO_STENCIL || direct_reg_words(next, next_id) != NO_DIRECT) { return false; }
    let info1 = blob_at(blob_at(3u) + 2u * next_id + 1u);
    let dead_d = has_dead_d(curr.flags);
    if (can_forward(curr, next, next_id)) {
        if (dead_d) {
            let cons_b = (info1 >> 22u) & 7u;
            if (cons_b == 0u) { return true; }
            let sz = u64_shl(U64(1u, 0u), fwd_scale(cons_b));
            let nb = u64_from32(next.b);
            let cd = u64_from32(curr.d);
            return u64_le(u64_add(nb, sz), cd) || !u64_lt(nb, u64_add(cd, sz));
        }
        let ow = (info1 >> 27u) & 3u;
        if (ow == 0u) { return false; }
        if (ow == 3u) { return true; }
        if (next.d != curr.d) { return false; }
        if (ow == 1u) { return true; }
        let cons = (info1 >> 19u) & 7u;
        let sz = u64_shl(U64(1u, 0u), fwd_scale(cons));
        let nb = u64_from32(next.b);
        let cd = u64_from32(curr.d);
        return u64_le(u64_add(nb, sz), cd) || !u64_lt(nb, u64_add(cd, sz));
    }
    if (!dead_d) { return false; }
    if (forward_b_mov(curr, next, next_id) != 0u) {
        let cons_b = (info1 >> 22u) & 7u;
        let sz = u64_shl(U64(1u, 0u), fwd_scale(cons_b));
        var na_sz = sz;
        if (((info1 >> 25u) & 3u) == 3u) { na_sz = U64(8u, 0u); }
        let na = u64_from32(next.a);
        let cd = u64_from32(curr.d);
        return u64_le(u64_add(na, na_sz), cd) || !u64_lt(na, u64_add(cd, sz));
    }
    if (can_forward_x9(curr, next, next_id)) {
        let cx9 = (info1 >> 25u) & 3u;
        if (cx9 == 1u) { return true; }
        let cd = u64_from32(curr.d);
        if (cx9 == 2u) {
            let na = u64_from32(next.a);
            if (u64_lt(cd, u64_add(na, u64_from32(16u))) && u64_lt(na, u64_add(cd, u64_from32(8u)))) {
                return false;
            }
            if (next.code == OP_STORE_IDX) {
                let nb = u64_from32(next.b);
                if (u64_lt(cd, u64_add(nb, u64_from32(8u))) && u64_lt(nb, u64_add(cd, u64_from32(8u)))) {
                    return false;
                }
            }
            return true;
        }
        let nb = u64_from32(next.b);
        return u64_le(u64_add(nb, u64_from32(32u)), cd) || !u64_lt(nb, u64_add(cd, u64_from32(8u)));
    }
    return false;
}

fn fill_d_mov(op: Op) -> u32 {
    let rd = cache_reg(unpack_fd(op.flags));
    if (rd == 0u || op.code == OP_STORE_IDX) { return 0u; }
    if (op.code == OP_PARAM || op.code == OP_RETVAL) {
        let src = op.flags & 7u;
        if (op.code == OP_RETVAL) {
            if (src == 1u) {
                if (op.ty == 3u) { return 0xAA0103E0u | rd; }
                return 0u;
            }
            if (src != 0u) { return 0u; }
        }
        if (op.ty == 0u) { return 0x53001C00u | (src << 5u) | rd; }
        if (op.ty == 1u) { return 0x53003C00u | (src << 5u) | rd; }
        if (op.ty == 2u) { return 0x2A0003E0u | (src << 16u) | rd; }
        if (op.ty == 3u || op.ty == 7u) { return 0xAA0003E0u | (src << 16u) | rd; }
        return 0u;
    }
    let prod = op_prod_kind(op);
    if (prod < 1u || prod > 4u) { return 0u; }
    return select(0x2A0003E0u, 0xAA0003E0u, prod == 4u) | rd;
}

fn cache_replacements(op: Op, info1: u32) -> vec3<u32> {
    let flags = op.flags;
    let ra = cache_reg(unpack_ca(flags));
    let rb = cache_reg(unpack_cb(flags));
    let cons = (info1 >> 19u) & 7u;
    let cons_b = (info1 >> 22u) & 7u;
    let cons_x9 = (info1 >> 25u) & 3u;
    var rep_w0 = 0u;
    if (ra != 0u) {
        if (cons >= 1u && cons <= 4u) {
            let s = fwd_scale(cons);
            if ((op.a & ((1u << s) - 1u)) == 0u && (op.a >> s) < 4096u) {
                rep_w0 = select(0x2A0003E0u, 0xAA0003E0u, cons == 4u) | (ra << 16u);
            }
        } else if (cons_x9 == 1u || cons_x9 == 3u) {
            if ((op.a & 7u) == 0u && (op.a >> 3u) < 4096u) {
                rep_w0 = 0xAA0003E9u | (ra << 16u);
            }
        } else if (op.code == OP_ARG && (op.ty <= 3u || op.ty == 7u)) {
            let s = select(op.ty, 3u, op.ty == 3u || op.ty == 7u);
            if ((op.a & ((1u << s) - 1u)) == 0u && (op.a >> s) < 4096u) {
                rep_w0 = select(0x2A0003E0u, 0xAA0003E0u, s == 3u) | (ra << 16u) | (flags & 7u);
            }
        }
    }
    if (rep_w0 == 0u && rb != 0u && cons_x9 == 2u) {
        if ((op.d & 7u) == 0u && (op.d >> 3u) < 4096u) {
            rep_w0 = 0xAA0003E9u | (rb << 16u);
        }
    }
    var rep_w1 = 0u;
    if (rb != 0u && cons_b >= 1u && cons_b <= 4u) {
        let s = fwd_scale(cons_b);
        if ((op.b & ((1u << s) - 1u)) == 0u && (op.b >> s) < 4096u) {
            rep_w1 = select(0x2A0003E1u, 0xAA0003E1u, cons_b == 4u) | (rb << 16u);
        }
    } else if (ra != 0u && (op.code == OP_STORE || op.code == OP_ATOMIC_STORE || op.code == OP_STORE_IDX) && (op.ty <= 3u || op.ty == 7u)) {
        let s = select(op.ty, 3u, op.ty == 3u || op.ty == 7u);
        if ((op.a & ((1u << s) - 1u)) == 0u && (op.a >> s) < 4096u) {
            rep_w1 = select(0x2A0003E0u, 0xAA0003E0u, s == 3u) | (ra << 16u);
        }
    }
    var rep_w2 = 0u;
    if (op.code == OP_STORE_IDX) {
        let ri = cache_reg(unpack_fd(flags));
        if (ri != 0u && (op.b & 7u) == 0u && (op.b >> 3u) < 4096u) {
            rep_w2 = 0xAA0003F0u | (ri << 16u);
        }
    }
    return vec3<u32>(rep_w0, rep_w1, rep_w2);
}
