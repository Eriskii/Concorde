// Shared helpers for `cg_measure` and `cg_emit` (port of shaders/cg_prelude.metal).
// Requires the including kernel module to provide `ops_word(idx)` (Op storage), `blob_at(idx)` (stencil blob),
// `block_first_at(idx)`, and `live_word(idx)` (per-op liveness).

const NO_STENCIL: u32 = 0xFFFFu;
const NO_DIRECT: u32 = 0xFFu;
const SHORT_BR_OPS: u32 = 8192u;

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

// Whether `op` at `gid` is a redundant fallthrough `OP_BR` (skipping up to 3 `OP_NOP`s) to the next op in the same
// function (twin: `is_fallthrough_br` in `ir.rs`).
fn is_fallthrough_br(op: Op, gid: u32, end: u32, n_blocks: u32, strip: bool) -> bool {
    if (op.code != OP_BR || op.ty != 0u || (op.flags & 7u) != 0u || op.a >= n_blocks) {
        return false;
    }
    let t = block_first_at(op.a);
    if (t <= gid || t >= end || (t - gid) > 4u) {
        return false;
    }
    for (var j = gid + 1u; j < t; j = j + 1u) {
        if (strip && ((live_word(j >> 5u) >> (j & 31u)) & 1u) == 0u) {
            return false;
        }
        if (load_op(j).code != OP_NOP) {
            return false;
        }
    }
    if (strip && ((live_word(t >> 5u) >> (t & 31u)) & 1u) == 0u) {
        return false;
    }
    return load_op(t).code != OP_PROLOGUE;
}

// Promotes intra-function conditional branches within `SHORT_BR_OPS` ops to their 1-word `K_B19` variant (`sub |= 4`).
// Twin: `with_short_branch` in `ir.rs`.
fn with_short_branch(op_in: Op, gid: u32, end: u32, n_blocks: u32) -> Op {
    var op = op_in;
    let sub = op.flags & 7u;
    var tb = 0xFFFFFFFFu;
    if ((op.code == OP_JMPNZ || op.code == OP_JMPZ) && sub == 0u) {
        tb = op.b;
    } else if (op.code == OP_BR_OVF && sub <= 2u) {
        tb = op.b;
    } else if (op.code >= OP_JMP_EQ && op.code <= OP_JMP_SLE && sub <= 1u) {
        tb = op.d;
    }
    if (tb < n_blocks) {
        let tgt = block_first_at(tb);
        var dist = gid - tgt;
        if (tgt >= gid) {
            dist = tgt - gid;
        }
        if (tgt < end && dist < SHORT_BR_OPS) {
            op.flags = op.flags | 4u;
        }
    }
    return op;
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

// Cached pointer register when word 0 (`ldr x9, [sp, #ptr]`) of `OP_LOAD` / `OP_LOAD_IDX` / `OP_STORE` /
// `OP_STORE_IDX` can be skipped and `rn = 9` patched directly to `r` in the stencil's memory/address word(s).
// Twin: `skip_x9_base_reg` in `cpu/tables.rs`.
fn skip_x9_base_reg(op: Op) -> u32 {
    let flags = op.flags;
    if (op.code == OP_LOAD || op.code == OP_LOAD_IDX) {
        let ra = cache_reg(unpack_ca(flags));
        return select(0u, ra, ra != 0u && (op.a & 7u) == 0u && (op.a >> 3u) < 4096u);
    }
    if (op.code == OP_STORE || op.code == OP_STORE_IDX) {
        let rb = cache_reg(unpack_cb(flags));
        return select(0u, rb, rb != 0u && (op.d & 7u) == 0u && (op.d >> 3u) < 4096u);
    }
    return 0u;
}

// Cache register `rd` when `OP_CONST` writes directly into `w/x{rd}` via `movz`/`movn`/`movk` (zero `mov rd, r0`;
// the stack store is emitted separately unless `FLAG_REG_ONLY_D` is set), else `0`. Twin: `const_direct_reg`.
fn const_direct_reg(op: Op) -> u32 {
    if (op.code == OP_CONST && (op.ty <= 3u || op.ty == 7u)) {
        return cache_reg(unpack_fd(op.flags));
    }
    return 0u;
}

fn direct_store_ok(op: Op) -> bool {
    let s = select(select(op.ty, 3u, op.ty == 7u), 0u,
                   op.code >= OP_ICMP_EQ && op.code <= OP_ICMP_SLE);
    return s <= 3u && (op.d & ((1u << s) - 1u)) == 0u && (op.d >> s) < 4096u;
}

fn direct_reg_store(op: Op) -> u32 {
    let rd = cache_reg(unpack_fd(op.flags));
    let s = select(select(op.ty, 3u, op.ty == 7u), 0u,
                   op.code >= OP_ICMP_EQ && op.code <= OP_ICMP_SLE);
    return 0x390003E0u | (s << 30u) | ((op.d >> s) << 10u) | rd;
}

// Direct register-patched ARM64 instruction count (`0`, `1`, `2`, `3`, or `4` words, else `NO_DIRECT`) when all
// operands of `op` (with valid `id != NO_STENCIL`) already live in cached registers and any scalar output either is
// register-only (`FLAG_REG_ONLY_D = 0x1000`) or mirrors cleanly to `[sp, #op.d]`.
// Twin: `direct_reg_words` in `cpu/tables.rs`.
fn direct_reg_words(op: Op, id: u32) -> u32 {
    if (id == NO_STENCIL) { return NO_DIRECT; }
    let flags = op.flags;
    let rd = cache_reg(unpack_fd(flags));
    let reg_only = (flags & 0x1000u) != 0u;
    let d_ok = rd != 0u && (reg_only || direct_store_ok(op));
    let st_w = select(1u, 0u, reg_only);
    let ty = op.ty;
    if (op.code == OP_FRAMEADDR) {
        return select(NO_DIRECT, 1u + st_w,
                      (flags & 7u) == 0u && op.a < 4096u && ty == 7u && d_ok);
    }
    if (op.code == OP_PARAMADDR) {
        return select(NO_DIRECT, 1u + st_w,
                      (flags & 7u) == 0u && op.a < 4096u && ty == 7u && d_ok);
    }
    let ra = cache_reg(unpack_ca(flags));
    if (ra == 0u) { return NO_DIRECT; }
    let rb = cache_reg(unpack_cb(flags));
    switch (op.code) {
        case OP_COPY: {
            if (ty <= 3u || ty == 7u) {
                if (d_ok) {
                    return select(1u, 0u, ra == rd) + st_w;
                }
                if (rd == 0u && !has_dead_d(flags)) {
                    let s = select(ty, 3u, ty == 7u);
                    return select(NO_DIRECT, 1u,
                                  (op.d & ((1u << s) - 1u)) == 0u && (op.d >> s) < 4096u);
                }
            }
            return NO_DIRECT;
        }
        case OP_ADD, OP_SUB, OP_MUL, OP_SHL, OP_LSHR, OP_ASHR: {
            return select(NO_DIRECT, 1u + st_w,
                          rb != 0u && d_ok && (ty == 2u || ty == 3u || ty == 7u));
        }
        case OP_AND, OP_OR, OP_XOR: {
            return select(NO_DIRECT, 1u + st_w,
                          rb != 0u && d_ok && (ty <= 3u || ty == 7u));
        }
        case OP_ADDI, OP_SUBI: {
            if (d_ok && (ty == 2u || ty == 3u || ty == 7u) && op.b < 4096u) {
                return select(1u + st_w, st_w, op.b == 0u && ra == rd && (ty == 3u || ty == 7u));
            }
            return NO_DIRECT;
        }
        case OP_ANDI, OP_ORI, OP_XORI: {
            let b = op.b;
            let max_b = select(65536u, 256u, ty == 0u);
            let imm_ok = b < max_b && (b == 0u || (b & (b + 1u)) == 0u || (b & (b - 1u)) == 0u);
            let d_imm = d_ok || (rd == 0u && !reg_only && !has_dead_d(flags) && direct_store_ok(op));
            if (d_imm && (ty <= 3u || ty == 7u) && imm_ok) {
                return select(1u + st_w, st_w,
                              (op.code == OP_ORI || op.code == OP_XORI) && b == 0u && ra == rd);
            }
            return NO_DIRECT;
        }
        case OP_SHLI, OP_ASHRI: {
            let width = select(32u, 64u, ty == 3u || ty == 7u);
            let d_imm = d_ok || (rd == 0u && !reg_only && !has_dead_d(flags) && direct_store_ok(op));
            if (d_imm && (ty == 2u || ty == 3u || ty == 7u) && op.b < width) {
                return select(1u + st_w, st_w, op.b == 0u && ra == rd && (ty == 3u || ty == 7u));
            }
            return NO_DIRECT;
        }
        case OP_LSHRI: {
            var max_sh = 0u;
            if (ty == 0u) { max_sh = 8u; }
            else if (ty == 1u) { max_sh = 16u; }
            else if (ty == 2u) { max_sh = 32u; }
            else if (ty == 3u || ty == 7u) { max_sh = 64u; }
            let d_imm = d_ok || (rd == 0u && !reg_only && !has_dead_d(flags) && direct_store_ok(op));
            if (d_imm && max_sh != 0u && op.b < max_sh) {
                return select(1u + st_w, st_w, op.b == 0u && ra == rd && (ty == 3u || ty == 7u));
            }
            return NO_DIRECT;
        }
        case OP_NEG, OP_NOT: {
            return select(NO_DIRECT, 1u + st_w, d_ok && (ty == 2u || ty == 3u));
        }
        case OP_ZEXT: {
            return select(NO_DIRECT, 1u + st_w, d_ok && ty >= 1u && ty <= 3u);
        }
        case OP_SEXT: {
            return select(NO_DIRECT, 1u + st_w, d_ok && (ty == 2u || ty == 3u));
        }
        case OP_TRUNC: {
            if (d_ok && ty <= 3u) {
                return select(1u + st_w, st_w, ty == 3u && ra == rd);
            }
            return NO_DIRECT;
        }
        case OP_LOAD: {
            if (d_ok && (ty <= 3u || ty == 7u)) {
                let s = select(ty, 3u, ty == 7u);
                return select(NO_DIRECT, 1u + st_w,
                              (op.b & ((1u << s) - 1u)) == 0u && (op.b >> s) < 4096u);
            }
            return NO_DIRECT;
        }
        case OP_STORE: {
            if (rb != 0u && (ty <= 3u || ty == 7u)) {
                let s = select(ty, 3u, ty == 7u);
                return select(NO_DIRECT, 1u,
                              (op.b & ((1u << s) - 1u)) == 0u && (op.b >> s) < 4096u);
            }
            return NO_DIRECT;
        }
        case OP_LOAD_IDX: {
            if (rb != 0u && d_ok && (ty <= 3u || ty == 7u)) {
                let s = select(ty, 3u, ty == 7u);
                let sub = flags & 7u;
                return select(NO_DIRECT, 1u + st_w, sub == 0u || sub == s);
            }
            return NO_DIRECT;
        }
        case OP_STORE_IDX: {
            if (rb != 0u && rd != 0u && (ty <= 3u || ty == 7u)) {
                let s = select(ty, 3u, ty == 7u);
                let sub = flags & 7u;
                return select(NO_DIRECT, 1u, sub == 0u || sub == s);
            }
            return NO_DIRECT;
        }
        case OP_PTRIDX: {
            return select(NO_DIRECT, 1u + st_w,
                          rb != 0u && d_ok && ty == 3u && (flags & 7u) <= 4u);
        }
        case OP_ICMP_EQ, OP_ICMP_NE, OP_ICMP_ULT, OP_ICMP_ULE, OP_ICMP_SLT, OP_ICMP_SLE: {
            let is_signed = op.code >= OP_ICMP_SLT;
            let ty_ok = select(ty <= 3u || ty == 7u, ty == 2u || ty == 3u, is_signed);
            let sub = flags & 7u;
            return select(NO_DIRECT, 2u + st_w,
                          d_ok && ty_ok && ((sub == 0u && rb != 0u) || (sub == 1u && op.b < 4096u)));
        }
        case OP_JMPNZ, OP_JMPZ: {
            let sub = flags & 7u;
            return select(NO_DIRECT, select(2u, 1u, sub == 4u),
                          ty == 0u && (sub == 0u || sub == 4u));
        }
        case OP_JMP_EQ, OP_JMP_NE, OP_JMP_ULT, OP_JMP_ULE, OP_JMP_SLT, OP_JMP_SLE: {
            let is_signed = op.code >= OP_JMP_SLT;
            let ty_ok = select(ty <= 3u || ty == 7u, ty == 2u || ty == 3u, is_signed);
            let sub = flags & 7u;
            let base_sub = sub & 3u;
            let is_short = (sub & 4u) != 0u;
            return select(NO_DIRECT, select(3u, 2u, is_short),
                          ty_ok && ((base_sub == 0u && rb != 0u) || (base_sub == 1u && op.b < 4096u)));
        }
        case OP_ADDOVF_U, OP_ADDOVF_S, OP_SUBOVF_U, OP_SUBOVF_S: {
            if (ty == 2u || ty == 3u) {
                let sub = flags & 7u;
                if (sub == 0u) {
                    let s = ty;
                    return select(NO_DIRECT, 4u,
                                  rb != 0u && (op.d & ((1u << s) - 1u)) == 0u && op.d < 4096u - (1u << s));
                } else if (sub == 2u) {
                    return select(NO_DIRECT, 1u + st_w, rb != 0u && d_ok);
                } else if (sub == 3u) {
                    return select(NO_DIRECT, 1u + st_w, d_ok && op.b < 4096u);
                }
            }
            return NO_DIRECT;
        }
        case OP_SELECT: {
            return select(NO_DIRECT, 2u + st_w,
                          (flags & 7u) == 1u && rb != 0u && d_ok && (ty <= 3u || ty == 7u));
        }
        case OP_CALLIND: {
            return select(NO_DIRECT, 1u,
                          (flags & 7u) == 0u && (op.a & 7u) == 0u && (op.a >> 3u) < 4096u);
        }
        default: { return NO_DIRECT; }
    }
}

// Encodes word 0 of a direct-reg op (sole word for `drw == 1`, leading `cmp` for `drw == 2`/`3`, or `adds`/`subs`
// for `drw == 4`). Twin: `direct_reg_word0` in `cpu/tables.rs`.
fn direct_reg_word0(op: Op) -> u32 {
    let flags = op.flags;
    let ra = cache_reg(unpack_ca(flags));
    let rb = cache_reg(unpack_cb(flags));
    let rd = cache_reg(unpack_fd(flags));
    let wide = op.ty == 3u || op.ty == 7u;
    let sf = select(0u, 1u << 31u, wide);
    switch (op.code) {
        case OP_COPY: {
            if (rd != 0u) {
                return select(0x2A0003E0u, 0xAA0003E0u, wide) | (ra << 16u) | rd;
            }
            let s = select(op.ty, 3u, op.ty == 7u);
            return 0x390003E0u | (s << 30u) | ((op.d >> s) << 10u) | ra;
        }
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
        case OP_FRAMEADDR: {
            return 0x910003E0u | (op.a << 10u) | rd;
        }
        case OP_PARAMADDR: {
            return 0x910003A0u | (op.a << 10u) | rd;
        }
        case OP_PTRIDX: { return 0x8B000000u | (rb << 16u) | ((flags & 7u) << 10u) | (ra << 5u) | rd; }
        case OP_SELECT: { return 0x7100001Fu | (ra << 5u); }
        case OP_CALLIND: { return 0xD63F0000u | (ra << 5u); }
        case OP_JMPNZ: {
            return select(0x34000040u | ra, 0x35000000u | ra, (flags & 7u) == 4u);
        }
        case OP_JMPZ: {
            return select(0x35000040u | ra, 0x34000000u | ra, (flags & 7u) == 4u);
        }
        case OP_ICMP_EQ, OP_ICMP_NE, OP_ICMP_ULT, OP_ICMP_ULE, OP_ICMP_SLT, OP_ICMP_SLE,
             OP_JMP_EQ, OP_JMP_NE, OP_JMP_ULT, OP_JMP_ULE, OP_JMP_SLT, OP_JMP_SLE: {
            if ((flags & 3u) == 0u) {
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

fn direct_reg_select_csel(op: Op) -> u32 {
    let rb = cache_reg(unpack_cb(op.flags));
    let rd = cache_reg(unpack_fd(op.flags));
    let sf = select(0u, 1u << 31u, op.ty == 3u || op.ty == 7u);
    return 0x1A9F1000u | sf | (rb << 5u) | rd;
}

fn direct_reg_jmp_bcond(code: u32) -> u32 {
    return 0x54000040u | direct_reg_inv_cond(code);
}

fn direct_reg_jmp_bcond_short(code: u32) -> u32 {
    return 0x54000000u | (direct_reg_inv_cond(code) ^ 1u);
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
    } else if (code == OP_FRAMEADDR && sub == 0u && op.a < 4096u) {
        sub = 2u;
    }
    return blob_lut(((code * 8u) + op.ty) * 8u + sub);
}

fn stencil_words(id: u32) -> u32 {
    return (blob_at(blob_at(3u) + 2u * id) >> 16u) & 0xFFu;
}

fn copyn_fast_kind(op: Op) -> u32 {
    if (op.code != OP_COPYN || op.a >= 4096u || op.d >= 4096u) { return 0u; }
    if (op.b == 1u) { return 7u; }
    if (op.b == 2u && (op.a & 1u) == 0u && (op.d & 1u) == 0u) { return 8u; }
    if (op.b == 3u && (op.a & 1u) == 0u && (op.d & 1u) == 0u && op.a <= 4092u && op.d <= 4092u) { return 9u; }
    if (op.b == 4u && (op.a & 3u) == 0u && (op.d & 3u) == 0u) { return 1u; }
    if (op.b == 8u && (op.a & 7u) == 0u && (op.d & 7u) == 0u) { return 2u; }
    if (op.b == 12u && (op.a & 7u) == 0u && (op.d & 7u) == 0u && op.a <= 4088u && op.d <= 4088u) { return 10u; }
    if (op.b == 16u) {
        if ((op.a & 15u) == 0u && (op.d & 15u) == 0u) { return 3u; }
        if ((op.a & 7u) == 0u && (op.d & 7u) == 0u && op.a <= 504u && op.d <= 504u) { return 4u; }
    }
    if (op.b == 24u && (op.a & 7u) == 0u && (op.d & 7u) == 0u && op.a <= 504u && op.d <= 504u) { return 5u; }
    if (op.b == 32u) {
        if ((op.a & 15u) == 0u && (op.d & 15u) == 0u && op.a <= 1008u && op.d <= 1008u) { return 6u; }
        if ((op.a & 7u) == 0u && (op.d & 7u) == 0u && op.a <= 488u && op.d <= 488u) { return 11u; }
    }
    return 0u;
}

// Exact word count emitted by CopyN / Memcpy (unrolled < 128 B, compact 4-insn loop >= 128 B, 16 B q0 tail;
// twin: `copy_words`).
fn copy_words(n: u32) -> u32 {
    let q32 = n >> 5u;
    let has16 = (n >> 4u) & 1u;
    let tail = ((n >> 3u) & 1u) + ((n >> 2u) & 1u) + ((n >> 1u) & 1u) + (n & 1u);
    let body = select(2u * q32, 5u + select(0u, 1u, q32 >= 65536u), q32 >= 4u);
    return 2u + body + 2u * (has16 + tail);
}

fn const_value(op: Op) -> U64 {
    let v = U64(op.a, op.b);
    if (op.ty == 0u) { return U64(v.lo & 0xFFu, 0u); }
    if (op.ty == 1u) { return U64(v.lo & 0xFFFFu, 0u); }
    if (op.ty == 2u || op.ty == 5u) { return U64(v.lo, 0u); }
    return v;
}

// Whether `OP_CONST 0` emits a single `str{b,h,} wzr/xzr, [sp, #d]` (twin: `const_zero_store` in `cpu/tables.rs`).
fn const_zero_store(op: Op) -> bool {
    let v = const_value(op);
    return op.code == OP_CONST && v.lo == 0u && v.hi == 0u && const_direct_reg(op) == 0u
        && cache_reg(unpack_fd(op.flags)) == 0u && !has_dead_d(op.flags);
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
        let fk = copyn_fast_kind(op);
        if (fk == 0u) { return copy_words(op.b); }
        if (fk == 5u || fk == 9u || fk == 10u || fk == 11u) { return 4u; }
        return 2u;
    }
    if (op.code == OP_RAW_A64) { return op.b; }
    let id = stencil_id(op);
    if (id == NO_STENCIL) { return 0u; }
    return stencil_words(id);
}

fn fwd_scale(kind: u32) -> u32 {
    if (kind <= 4u) { return kind - 1u; }
    return kind - 3u;
}

fn op_prod_kind_ex(op: Op, for_fwd: bool) -> u32 {
    if (op.code == OP_CONST) {
        if (const_direct_reg(op) != 0u) { return 0u; }
        if (for_fwd && const_zero_store(op)) { return 0u; }
        if (op.ty == 0u) { return 1u; }
        if (op.ty == 1u) { return 2u; }
        if (op.ty == 2u || op.ty == 5u) { return 3u; }
        if (op.ty == 3u || op.ty == 6u || op.ty == 7u) { return 4u; }
        return 0u;
    }
    if (op.code == OP_COPYN || op.code == OP_MEMCPY || op.code == OP_RAW_A64) { return 0u; }
    if (op.code == OP_RETVAL && (op.flags & 7u) == 1u) { return 0u; }
    let id = stencil_id(op);
    if (id == NO_STENCIL || direct_reg_words(op, id) != NO_DIRECT) { return 0u; }
    let info1 = blob_at(blob_at(3u) + 2u * id + 1u);
    if (for_fwd && cache_reg(unpack_fd(op.flags)) != 0u && ((info1 >> 29u) & 1u) != 0u) {
        return 0u;
    }
    return (info1 >> 16u) & 7u;
}

fn op_prod_kind(op: Op) -> u32 {
    return op_prod_kind_ex(op, true);
}

fn patch_ra_reg(op: Op, info1: u32) -> u32 {
    if (((info1 >> 30u) & 1u) == 0u) { return 0u; }
    let ra = cache_reg(unpack_ca(op.flags));
    if (ra == 0u) { return 0u; }
    let cons = (info1 >> 19u) & 7u;
    if (cons < 1u || cons > 4u) { return 0u; }
    let s = cons - 1u;
    return select(0u, ra, (op.a & ((1u << s) - 1u)) == 0u && (op.a >> s) < 4096u);
}

fn patch_rb_reg(op: Op, info1: u32) -> u32 {
    if (((info1 >> 31u) & 1u) == 0u) { return 0u; }
    let rb = cache_reg(unpack_cb(op.flags));
    if (rb == 0u) { return 0u; }
    let cons_b = (info1 >> 22u) & 7u;
    if (cons_b < 1u || cons_b > 4u) { return 0u; }
    let s = cons_b - 1u;
    return select(0u, rb, (op.b & ((1u << s) - 1u)) == 0u && (op.b >> s) < 4096u);
}

fn can_forward_ovf_w3(prev: Op, curr: Op) -> bool {
    return prev.code >= OP_ADDOVF_U && prev.code <= OP_MULOVF_S
        && (prev.flags & 7u) == 0u
        && prev.ty <= 3u
        && (curr.code == OP_JMPNZ || curr.code == OP_JMPZ)
        && curr.ty == 0u
        && cache_reg(unpack_ca(curr.flags)) == 0u
        && curr.a < 4096u
        && curr.a == prev.d + (1u << prev.ty);
}

fn can_forward_memcpy_mask(prod: u32, prev: Op, curr: Op) -> u32 {
    if (curr.code != OP_MEMCPY || prod != 4u
        || (curr.d & 7u) != 0u || (curr.a & 7u) != 0u
        || curr.d >= 32768u || curr.a >= 32768u) {
        return 0u;
    }
    return select(0u, 1u, prev.d == curr.d) | select(0u, 2u, prev.d == curr.a);
}

fn can_forward_p(prod: u32, info1: u32, prev: Op, curr: Op) -> bool {
    if (patch_ra_reg(curr, info1) != 0u) { return false; }
    let cons = (info1 >> 19u) & 7u;
    if (cons == 0u || prod != cons || prev.d != curr.a) { return false; }
    let s = fwd_scale(cons);
    return (curr.a & ((1u << s) - 1u)) == 0u && (curr.a >> s) < 4096u;
}

fn arg_fwd_mov_p(prod: u32, prev: Op, curr: Op) -> u32 {
    if (prod == 0u || prev.d != curr.a || cache_reg(unpack_ca(curr.flags)) != 0u) { return 0u; }
    if (curr.code == OP_ARG && (curr.ty <= 3u || curr.ty == 7u)) {
        let k = curr.flags & 7u;
        if (k == 0u) { return 0u; }
        let want = select(curr.ty + 1u, 4u, curr.ty == 7u);
        if (prod != want) { return 0u; }
        let s = want - 1u;
        if ((curr.a & ((1u << s) - 1u)) == 0u && (curr.a >> s) < 4096u) {
            return select(0x2A0003E0u, 0xAA0003E0u, want == 4u) | k;
        }
    } else if (curr.code == OP_ARGS && curr.ty == 7u && (curr.flags & 7u) == 0u
               && prod == 4u && (curr.a & 7u) == 0u && (curr.a >> 3u) < 4096u) {
        return 0xAA0003E8u;
    }
    return 0u;
}

fn forward_b_mov_p(prod: u32, info1: u32, prev: Op, curr: Op) -> u32 {
    if (skip_x9_base_reg(curr) != 0u || patch_ra_reg(curr, info1) != 0u
        || patch_rb_reg(curr, info1) != 0u) {
        return 0u;
    }
    let cons_b = (info1 >> 22u) & 7u;
    if (cons_b == 0u) { return arg_fwd_mov_p(prod, prev, curr); }
    if (prod != cons_b || prev.d != curr.b || curr.a == curr.b) { return 0u; }
    let s = fwd_scale(cons_b);
    if ((curr.b & ((1u << s) - 1u)) != 0u || (curr.b >> s) >= 4096u) { return 0u; }
    if (cons_b <= 3u) { return 0x2A0003E1u; }
    if (cons_b == 4u) { return 0xAA0003E1u; }
    if (cons_b == 5u) { return 0x1E204001u; }
    return 0x1E604001u;
}

fn can_forward_x9_p(prod: u32, info1: u32, prev: Op, curr: Op) -> bool {
    if (prod != 4u || skip_x9_base_reg(curr) != 0u) { return false; }
    let cx9 = (info1 >> 25u) & 3u;
    if (cx9 == 0u) { return false; }
    let slot = select(curr.a, curr.d, cx9 == 2u);
    return prev.d == slot && (slot & 7u) == 0u && (slot >> 3u) < 4096u;
}

fn store_val_kind(ty: u32) -> u32 {
    if (ty == 0u) { return 1u; }
    if (ty == 1u) { return 2u; }
    if (ty == 2u || ty == 5u) { return 3u; }
    if (ty == 3u || ty == 6u || ty == 7u) { return 4u; }
    return 0u;
}

fn store_val_cache_reg(op: Op) -> u32 {
    if ((op.code == OP_STORE || op.code == OP_STORE_IDX) && (op.ty <= 3u || op.ty == 7u)) {
        let ra = cache_reg(unpack_ca(op.flags));
        let s = select(op.ty, 3u, op.ty == 7u);
        return select(0u, ra, ra != 0u && (op.a & ((1u << s) - 1u)) == 0u && (op.a >> s) < 4096u);
    }
    return 0u;
}

fn load_idx_cache_reg(op: Op) -> u32 {
    if (op.code == OP_LOAD_IDX && op.ty != 4u) {
        let rb = cache_reg(unpack_cb(op.flags));
        return select(0u, rb, rb != 0u && (op.b & 7u) == 0u && (op.b >> 3u) < 4096u);
    }
    return 0u;
}

fn store_idx_cache_reg(op: Op) -> u32 {
    if (op.code == OP_STORE_IDX && op.ty != 4u) {
        let ri = cache_reg(unpack_fd(op.flags));
        return select(0u, ri, ri != 0u && (op.b & 7u) == 0u && (op.b >> 3u) < 4096u);
    }
    return 0u;
}

fn can_fwd_x9_direct(op: Op) -> bool {
    return (op.code == OP_LOAD || op.code == OP_LOAD_IDX || op.code == OP_STORE || op.code == OP_STORE_IDX)
        && op.ty != 4u;
}

fn can_forward_store_val_p(prod: u32, prev: Op, curr: Op) -> bool {
    if (curr.code != OP_STORE || skip_x9_base_reg(curr) == 0u || store_val_cache_reg(curr) != 0u) {
        return false;
    }
    let vk = store_val_kind(curr.ty);
    if (vk == 0u || prod != vk || prev.d != curr.a) { return false; }
    let s = fwd_scale(vk);
    return (curr.a & ((1u << s) - 1u)) == 0u && (curr.a >> s) < 4096u;
}

// Trailing dead-store elision: whether `curr` can omit its final `str r0, [sp, #d]` because `next` immediately
// consumes `r0` via `can_forward_p` / forwarding, or `curr` carries `FLAG_DEAD_D = 0x8000` and `next` consumes `r0`
// without reading `[sp, #d]` elsewhere. Twin: `Tables::can_skip_store`.
fn can_skip_store(curr: Op, next: Op) -> bool {
    if (next.code == OP_CONST || next.code == OP_COPYN) { return false; }
    let prod = op_prod_kind(curr);
    if (prod == 0u) { return false; }
    if (next.code == OP_MEMCPY) {
        return has_dead_d(curr.flags) && can_forward_memcpy_mask(prod, curr, next) != 0u;
    }
    let next_id = stencil_id(next);
    if (next_id == NO_STENCIL || direct_reg_words(next, next_id) != NO_DIRECT) { return false; }
    let info1 = blob_at(blob_at(3u) + 2u * next_id + 1u);
    let dead_d = has_dead_d(curr.flags);
    if (can_forward_p(prod, info1, curr, next)) {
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
    if (can_forward_store_val_p(prod, curr, next)) { return true; }
    if (forward_b_mov_p(prod, info1, curr, next) != 0u) {
        let cons_b = (info1 >> 22u) & 7u;
        if (cons_b == 0u) { return true; }
        let sz = u64_shl(U64(1u, 0u), fwd_scale(cons_b));
        var na_sz = sz;
        if (((info1 >> 25u) & 3u) == 3u) { na_sz = U64(8u, 0u); }
        let na = u64_from32(next.a);
        let cd = u64_from32(curr.d);
        return u64_le(u64_add(na, na_sz), cd) || !u64_lt(na, u64_add(cd, sz));
    }
    if (can_forward_x9_p(prod, info1, curr, next)) {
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
    let prod = op_prod_kind_ex(op, false);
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
        } else if (op.code == OP_ARGS) {
            if (op.ty == 7u && (flags & 7u) == 0u && (op.a & 7u) == 0u && (op.a >> 3u) < 4096u) {
                rep_w0 = 0xAA0003E8u | (ra << 16u);
            } else if (op.ty == 0u && op.a < 4096u) {
                rep_w0 = 0x13001C00u | (ra << 5u) | (flags & 7u);
            } else if (op.ty == 1u && (op.a & 1u) == 0u && (op.a >> 1u) < 4096u) {
                rep_w0 = 0x13003C00u | (ra << 5u) | (flags & 7u);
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
