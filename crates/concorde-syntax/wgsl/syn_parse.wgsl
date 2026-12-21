// WGSL port of parse.metal, parse_look.metal and parse_split.metal (`syn_parse`). The program, class sets and
// jump tables stay in their storage buffers instead of threadgroup memory (WebGPU threadgroup storage is limited);
// class/flag byte buffers are read through the binding-31 offset table. Fuel helpers carry the Metal `GpuFuel`
// state in a function-local struct passed by function pointer.

@group(0) @binding(0) var<storage, read> cls_b: array<u32>;
@group(0) @binding(1) var<storage, read> aux_b: array<u32>;
@group(0) @binding(2) var<storage, read> tm_b: array<u32>;
@group(0) @binding(3) var<storage, read> prog_b: array<u32>;
@group(0) @binding(4) var<storage, read> sets_b: array<u32>;
@group(0) @binding(5) var<storage, read_write> uq_b: array<u32>;
@group(0) @binding(6) var<storage, read_write> ctl: array<atomic<u32>>;
@group(0) @binding(7) var<storage, read_write> stack_b: array<u32>;
@group(0) @binding(8) var<storage, read_write> p_head: array<u32>;
@group(0) @binding(9) var<storage, read_write> p_pref: array<u32>;
@group(0) @binding(10) var<storage, read_write> p_tok: array<u32>;
@group(0) @binding(11) var<storage, read_write> p_thi: array<u32>;
@group(0) @binding(12) var<storage, read_write> p_pay: array<u32>;
@group(0) @binding(13) var<storage, read_write> uerr_b: array<u32>;
@group(0) @binding(14) var<storage, read> lvl_b: array<u32>;
@group(0) @binding(15) var<storage, read> jt_b: array<u32>;
@group(0) @binding(16) var<storage, read_write> ustat_b: array<u32>;
@group(0) @binding(17) var<storage, read> params_b: array<u32>;
@group(0) @binding(18) var<storage, read> tf_b: array<u32>;
@group(0) @binding(31) var<storage, read> wgpu_off: array<u32>;

const CTL_SLOT: u32 = 6u;
const SPLIT_ABORT: u32 = 0xFFFFFFFFu;

fn ctl_pos(k: u32) -> u32 {
    return (wgpu_off[CTL_SLOT] >> 2u) + k;
}

struct GpuFuel {
    left: u32,
    run: u32,
    chunk: u32,
    cmax: u32,
}

fn fuel_begin_chunk(cap: u32, free_steps: u32, chunk: u32) -> GpuFuel {
    let run = min(cap, free_steps);
    return GpuFuel(cap - run, run, 1u, max(chunk, 1u));
}

fn fuel_alive() -> bool {
    return atomicLoad(&ctl[ctl_pos(CTL_POOL)]) != 0u;
}

fn fuel_drain(f: ptr<function, GpuFuel>) {
    atomicStore(&ctl[ctl_pos(CTL_POOL)], 0u);
    (*f).left = 0u;
    (*f).run = 0u;
}

fn fuel_refill(f: ptr<function, GpuFuel>) -> bool {
    let c = min((*f).left, (*f).chunk);
    if (c == 0u) {
        fuel_drain(f);
        return false;
    }
    let old = atomicSub(&ctl[ctl_pos(CTL_POOL)], c);
    if (old < c || old >= 0x80000000u) {
        fuel_drain(f);
        return false;
    }
    (*f).left = (*f).left - c;
    (*f).run = c - 1u;
    (*f).chunk = min((*f).chunk * 2u, (*f).cmax);
    return true;
}

fn fuel_take(f: ptr<function, GpuFuel>) -> bool {
    if ((*f).run != 0u) {
        (*f).run = (*f).run - 1u;
        return true;
    }
    return fuel_refill(f);
}

fn cls_byte(i: u32) -> u32 {
    let b = wgpu_off[0] + i;
    return (cls_b[b >> 2u] >> ((b & 3u) * 8u)) & 0xFFu;
}

fn cls_at(p: u32, end: u32) -> u32 {
    if (p >= end) { return C_EOF; }
    return cls_byte(p);
}

fn tf_byte(i: u32) -> u32 {
    let b = wgpu_off[18] + i;
    return (tf_b[b >> 2u] >> ((b & 3u) * 8u)) & 0xFFu;
}

fn aux_at(i: u32) -> u32 {
    return aux_b[(wgpu_off[1] >> 2u) + i];
}

fn tm_at(i: u32) -> u32 {
    return tm_b[(wgpu_off[2] >> 2u) + i];
}

fn prog_word(i: u32) -> u32 {
    return prog_b[(wgpu_off[3] >> 2u) + i];
}

fn lvl_at(i: u32) -> u32 {
    return lvl_b[(wgpu_off[14] >> 2u) + i];
}

fn jt_word(i: u32) -> u32 {
    return jt_b[(wgpu_off[15] >> 2u) + i];
}

fn param_word(i: u32) -> u32 {
    return params_b[(wgpu_off[17] >> 2u) + i];
}

fn in_set(s: u32, c: u32) -> bool {
    let off = wgpu_off[4] >> 2u;
    let word = sets_b[off + (s << 2u) + (c >> 5u)];
    return ((word >> (c & 31u)) & 1u) != 0u;
}

fn glue(c: u32) -> u32 {
    if (c < C_COLONCOLON || c > C_ELLIPSIS) { return 1u; }
    if (c >= C_DOTDOTEQ) { return 3u; }
    return 2u;
}

fn is_open_c(c: u32) -> bool {
    return c == C_LPAREN || c == C_LBRACK || c == C_LBRACE;
}

fn is_close_c(c: u32) -> bool {
    return c == C_RPAREN || c == C_RBRACK || c == C_RBRACE;
}

fn alloc_rec(cbase: ptr<function, u32>, cleft: ptr<function, u32>, rec: ptr<function, u32>) -> bool {
    if ((*cleft) == 0u) {
        let ch = atomicAdd(&ctl[ctl_pos(CTL_CHUNK)], 1u);
        if ((ch + 1u) * CHUNK > param_word(2u)) { return false; }
        (*cbase) = ch * CHUNK;
        (*cleft) = CHUNK;
    }
    (*rec) = (*cbase);
    (*cbase) = (*cbase) + 1u;
    (*cleft) = (*cleft) - 1u;
    return true;
}

fn queue_chunk(unit_cap: u32, lo: u32, hi: u32, par: u32, entry: u32) -> bool {
    let q = atomicAdd(&ctl[ctl_pos(CTL_QTAIL)], 1u);
    if (q >= unit_cap) { return false; }
    let u = (wgpu_off[5] >> 2u) + q * 4u;
    uq_b[u] = lo;
    uq_b[u + 1u] = hi;
    uq_b[u + 2u] = par;
    uq_b[u + 3u] = entry;
    return true;
}

fn skip_angles(p_in: u32, end: u32, gf: ptr<function, GpuFuel>) -> u32 {
    var p = p_in;
    var depth = 0u;
    loop {
        if (!fuel_take(gf)) { return p; }
        let c = cls_at(p, end);
        if (c == C_EOF || c == C_SEMI || is_close_c(c)) { return p; }
        if (c == C_LT) {
            depth = depth + 1u;
        } else if (c == C_GT) {
            depth = depth - 1u;
            if (depth == 0u) { return p + 1u; }
        } else if (is_open_c(c)) {
            p = tm_at(p);
        }
        p = p + glue(c);
    }
    return p;
}

fn path_end(p_in: u32, end: u32, gf: ptr<function, GpuFuel>) -> u32 {
    var p = p_in;
    let c = cls_at(p, end);
    if (c == C_LT) {
        p = skip_angles(p, end, gf);
        if (cls_at(p, end) != C_COLONCOLON) { return p; }
        p = p + 2u;
    } else if (c == C_COLONCOLON) {
        p = p + 2u;
    }
    loop {
        if (!fuel_take(gf)) { return p; }
        if (!in_set(SETID_PATHSEG, cls_at(p, end))) { return p; }
        p = p + 1u;
        if (cls_at(p, end) != C_COLONCOLON) { return p; }
        let c2 = cls_at(p + 2u, end);
        if (c2 == C_LT) {
            p = skip_angles(p + 2u, end, gf);
            if (cls_at(p, end) == C_COLONCOLON) {
                p = p + 2u;
                continue;
            }
            return p;
        }
        if (!in_set(SETID_PATHSEG, c2)) { return p; }
        p = p + 2u;
    }
    return p;
}

fn item_at(p: u32, end: u32) -> bool {
    let c0 = cls_at(p, end);
    let c1 = cls_at(p + 1u, end);
    if (c0 == C_KW_PUB || c0 == C_KW_FN || c0 == C_KW_STRUCT || c0 == C_KW_ENUM || c0 == C_KW_TRAIT ||
        c0 == C_KW_IMPL || c0 == C_KW_TYPE || c0 == C_KW_MOD || c0 == C_KW_EXTERN || c0 == C_KW_MACRO ||
        c0 == C_KW_FINAL) {
        return true;
    }
    if (c0 == C_KW_USE) {
        var d = c1;
        if (c1 == C_KW_MOVE || c1 == C_KW_ASYNC) { d = cls_at(p + 2u, end); }
        return d != C_PIPE;
    }
    if (c0 == C_REUSE) {
        return in_set(SETID_PATHSEG, c1) || c1 == C_LT || c1 == C_KW_IMPL;
    }
    if (c0 == C_KW_STATIC) {
        return c1 == C_KW_MUT || c1 == C_UNDERSCORE || in_set(SETID_PATHSEG, c1);
    }
    if (c0 == C_KW_UNION) { return in_set(SETID_PATHSEG, c1); }
    if (c0 == C_KW_AUTO) { return c1 == C_KW_TRAIT; }
    if (c0 == C_KW_DEFAULT) {
        return c1 == C_KW_FN || c1 == C_KW_UNSAFE || c1 == C_KW_IMPL || c1 == C_KW_CONST || c1 == C_KW_TYPE ||
               c1 == C_KW_ASYNC || c1 == C_KW_EXTERN || c1 == C_KW_STATIC;
    }
    if (c0 == C_KW_SAFE) {
        return c1 == C_KW_FN || c1 == C_KW_STATIC || c1 == C_KW_UNSAFE || c1 == C_KW_EXTERN;
    }
    if (c0 == C_KW_CONST) {
        if (c1 == C_LBRACE || c1 == C_KW_STATIC || c1 == C_KW_MOVE || c1 == C_PIPE) { return false; }
        if (c1 == C_KW_ASYNC) {
            let c2 = cls_at(p + 2u, end);
            return c2 == C_KW_UNSAFE || c2 == C_KW_EXTERN || c2 == C_KW_FN;
        }
        return true;
    }
    if (c0 == C_KW_UNSAFE) { return c1 != C_LBRACE; }
    if (c0 == C_KW_ASYNC) { return c1 == C_KW_UNSAFE || c1 == C_KW_EXTERN || c1 == C_KW_FN; }
    if (c0 == C_KW_GEN) {
        return c1 == C_KW_FN || c1 == C_KW_UNSAFE || c1 == C_KW_ASYNC || c1 == C_KW_EXTERN || c1 == C_KW_CONST;
    }
    return false;
}

fn stmt_kind(pos_in: u32, end: u32, gf: ptr<function, GpuFuel>) -> u32 {
    var p = pos_in;
    loop {
        if (!fuel_take(gf)) { return 0u; }
        let c = cls_at(p, end);
        if (c == C_DOC_OUTER) {
            p = p + 1u;
            continue;
        }
        if (c == C_HASH && cls_at(p + 1u, end) == C_LBRACK) {
            p = tm_at(p + 1u) + 1u;
            continue;
        }
        break;
    }
    let c0 = cls_at(p, end);
    if (c0 == C_SEMI) { return 3u; }
    if (c0 == C_KW_LET) { return 1u; }
    if (c0 == C_KW_SUPER && cls_at(p + 1u, end) == C_KW_LET) { return 5u; }
    if (item_at(p, end)) { return 2u; }
    if (in_set(SETID_PATHSEG, c0) || c0 == C_COLONCOLON) {
        let c1 = cls_at(p + 1u, end);
        if (c1 == C_BANG || c1 == C_COLONCOLON || c0 == C_COLONCOLON) {
            let q = path_end(p, end, gf);
            if (cls_at(q, end) == C_BANG) {
                let d = cls_at(q + 1u, end);
                if (in_set(SETID_PATHSEG, d) || d == C_KW_TRY) { return 2u; }
                if (is_open_c(d)) {
                    let a = tm_at(q + 1u) + 1u;
                    let ca = cls_at(a, end);
                    if (d == C_LBRACE) {
                        if (ca == C_DOT || ca == C_QUESTION) { return 0u; }
                        return 4u;
                    }
                    if (ca == C_SEMI) { return 4u; }
                    return 0u;
                }
            }
        }
    }
    return 0u;
}

fn path_kind(pos: u32, end: u32, ctx: u32, gf: ptr<function, GpuFuel>) -> u32 {
    let c0 = cls_at(pos, end);
    let c1 = cls_at(pos + 1u, end);
    if (in_set(SETID_PATHSEG, c0) && c1 != C_COLONCOLON && c1 != C_BANG && c1 != C_LBRACE) { return 0u; }
    let q = path_end(pos, end, gf);
    let c = cls_at(q, end);
    if (c == C_BANG && is_open_c(cls_at(q + 1u, end))) { return 1u; }
    if (c == C_LBRACE && (ctx & CTX_NOSTRUCT) == 0u) { return 2u; }
    return 0u;
}

fn lookahead(
    sub: u32,
    setid: u32,
    pos: u32,
    end: u32,
    ctx: u32,
    blkpos: u32,
    gf: ptr<function, GpuFuel>,
) -> bool {
    let c0 = cls_at(pos, end);
    if (sub == X_AFTER_PATH) {
        let q = path_end(pos, end, gf);
        return in_set(setid, cls_at(q, end));
    }
    if (sub == X_RANGE) {
        var p = pos;
        var c = c0;
        if (c == C_MINUS) {
            p = p + 1u;
            c = cls_at(p, end);
        }
        if (c >= C_LIT_INT && c <= C_LIT_OTHER) {
            p = p + 1u;
        } else if (c == C_LT || c == C_COLONCOLON || in_set(SETID_PATHSEG, c)) {
            let q = path_end(p, end, gf);
            if (q == p) { return false; }
            p = q;
        } else {
            return false;
        }
        return in_set(SETID_RANGE_OPS, cls_at(p, end));
    }
    if (sub == X_PIPE) {
        var p = pos;
        loop {
            if (p >= end) { return false; }
            if (!fuel_take(gf)) { return false; }
            let c = cls_byte(p);
            if (c == C_PIPE) { return true; }
            if (c == C_COMMA || c == C_EQ || c == C_FATARROW || c == C_KW_IF || c == C_COLON || c == C_SEMI ||
                c == C_KW_IN) {
                return false;
            }
            if (is_open_c(c)) { p = tm_at(p); }
            p = p + glue(c);
        }
        return false;
    }
    if (sub == X_ASSOC) {
        var p = pos + 1u;
        var c = cls_at(p, end);
        if (c == C_LT) {
            p = skip_angles(p, end, gf);
            c = cls_at(p, end);
        } else if (c == C_LPAREN) {
            if (cls_at(p + 1u, end) == C_DOTDOT && tm_at(p) == p + 3u) {
                return cls_at(p + 4u, end) == C_COLON;
            }
        }
        return c == C_EQ || c == C_COLON;
    }
    if (sub == X_SELF_PARAM) {
        var p = pos;
        if (c0 == C_AMP) {
            p = p + 1u;
            if (cls_at(p, end) == C_LIFETIME) { p = p + 1u; }
            let pn = cls_at(p + 1u, end);
            if (cls_at(p, end) == C_PIN && (pn == C_KW_MUT || pn == C_KW_CONST)) {
                p = p + 2u;
            } else if (cls_at(p, end) == C_KW_MUT) {
                p = p + 1u;
            }
        } else if (c0 == C_KW_MUT) {
            p = p + 1u;
        }
        if (cls_at(p, end) != C_KW_SELF_LOWER) { return false; }
        let c = cls_at(p + 1u, end);
        return c == C_COMMA || c == C_COLON || c == C_EOF;
    }
    if (sub == X_VIS_PAREN) {
        if (cls_at(pos + 1u, end) != C_LPAREN) { return false; }
        let m = tm_at(pos + 1u);
        let c1 = cls_at(pos + 2u, end);
        if (c1 == C_KW_IN) { return true; }
        return m == pos + 3u && (c1 == C_KW_CRATE || c1 == C_KW_SELF_LOWER || c1 == C_KW_SUPER);
    }
    if (sub == X_AFTER_FOR) {
        if (cls_at(pos + 1u, end) != C_LT) { return false; }
        let q = skip_angles(pos + 1u, end, gf);
        return in_set(setid, cls_at(q, end));
    }
    if (sub == X_RANGE_RHS) {
        return in_set(setid, c0) && !(((ctx & CTX_NOSTRUCT) != 0u) && c0 == C_LBRACE);
    }
    if (sub == X_BLKDONE) {
        return pos == blkpos;
    }
    if (sub == X_MACRO_PATH) {
        let q = path_end(pos, end, gf);
        if (cls_at(q, end) != C_BANG) { return false; }
        return is_open_c(cls_at(q + 1u, end));
    }
    if (sub == X_INLINE) {
        return (ctx & CTX_INLINE) != 0u;
    }
    return false;
}

struct BinOp {
    kind: u32,
    flags: u32,
    len: u32,
    lp: u32,
    rp: u32,
}

fn bop(kind: u32, flags: u32, len: u32, lp: u32, rp: u32) -> BinOp {
    return BinOp(kind, flags, len, lp, rp);
}

fn binop_decode(pos: u32, end: u32) -> BinOp {
    let c0 = cls_at(pos, end);
    if (c0 == C_EOF) { return bop(0u, 0u, 1u, 0u, 0u); }
    var c1 = C_EOF;
    if ((tf_byte(pos) & TF_JOINT) != 0u) { c1 = cls_at(pos + 1u, end); }
    if (c0 == C_PLUS) {
        if (c1 == C_EQ) { return bop(K_E_ASSIGN_OP, BIN_ADD, 2u, 2u, 2u); }
        return bop(K_E_BINARY, BIN_ADD, 1u, 11u, 12u);
    }
    if (c0 == C_MINUS) {
        if (c1 == C_EQ) { return bop(K_E_ASSIGN_OP, BIN_SUB, 2u, 2u, 2u); }
        return bop(K_E_BINARY, BIN_SUB, 1u, 11u, 12u);
    }
    if (c0 == C_STAR) {
        if (c1 == C_EQ) { return bop(K_E_ASSIGN_OP, BIN_MUL, 2u, 2u, 2u); }
        return bop(K_E_BINARY, BIN_MUL, 1u, 12u, 13u);
    }
    if (c0 == C_SLASH) {
        if (c1 == C_EQ) { return bop(K_E_ASSIGN_OP, BIN_DIV, 2u, 2u, 2u); }
        return bop(K_E_BINARY, BIN_DIV, 1u, 12u, 13u);
    }
    if (c0 == C_PERCENT) {
        if (c1 == C_EQ) { return bop(K_E_ASSIGN_OP, BIN_REM, 2u, 2u, 2u); }
        return bop(K_E_BINARY, BIN_REM, 1u, 12u, 13u);
    }
    if (c0 == C_CARET) {
        if (c1 == C_EQ) { return bop(K_E_ASSIGN_OP, BIN_BITXOR, 2u, 2u, 2u); }
        return bop(K_E_BINARY, BIN_BITXOR, 1u, 8u, 9u);
    }
    if (c0 == C_AMP) {
        if (c1 == C_AMP) { return bop(K_E_BINARY, BIN_AND, 2u, 5u, 6u); }
        if (c1 == C_EQ) { return bop(K_E_ASSIGN_OP, BIN_BITAND, 2u, 2u, 2u); }
        return bop(K_E_BINARY, BIN_BITAND, 1u, 9u, 10u);
    }
    if (c0 == C_PIPE) {
        if (c1 == C_PIPE) { return bop(K_E_BINARY, BIN_OR, 2u, 4u, 5u); }
        if (c1 == C_EQ) { return bop(K_E_ASSIGN_OP, BIN_BITOR, 2u, 2u, 2u); }
        return bop(K_E_BINARY, BIN_BITOR, 1u, 7u, 8u);
    }
    if (c0 == C_LT || c0 == C_GT) {
        let lt = c0 == C_LT;
        if (c1 == c0) {
            var c2 = C_EOF;
            if ((tf_byte(pos + 1u) & TF_JOINT) != 0u) { c2 = cls_at(pos + 2u, end); }
            if (c2 == C_EQ) {
                if (lt) { return bop(K_E_ASSIGN_OP, BIN_SHL, 3u, 2u, 2u); }
                return bop(K_E_ASSIGN_OP, BIN_SHR, 3u, 2u, 2u);
            }
            if (lt) { return bop(K_E_BINARY, BIN_SHL, 2u, 10u, 11u); }
            return bop(K_E_BINARY, BIN_SHR, 2u, 10u, 11u);
        }
        if (c1 == C_EQ) {
            if (lt) { return bop(K_E_BINARY, BIN_LE, 2u, 6u, 7u); }
            return bop(K_E_BINARY, BIN_GE, 2u, 6u, 7u);
        }
        if (lt) { return bop(K_E_BINARY, BIN_LT, 1u, 6u, 7u); }
        return bop(K_E_BINARY, BIN_GT, 1u, 6u, 7u);
    }
    if (c0 == C_EQ) {
        if (c1 == C_EQ) { return bop(K_E_BINARY, BIN_EQ, 2u, 6u, 7u); }
        return bop(K_E_ASSIGN, 0u, 1u, 2u, 2u);
    }
    if (c0 == C_BANG) {
        if (c1 == C_EQ) { return bop(K_E_BINARY, BIN_NE, 2u, 6u, 7u); }
        return bop(0u, 0u, 1u, 0u, 0u);
    }
    if (c0 == C_DOTDOT) { return bop(K_E_RANGE, F_RANGE_LO, 2u, 3u, 4u); }
    if (c0 == C_DOTDOTEQ) { return bop(K_E_RANGE, F_RANGE_LO | F_RANGE_INCL, 3u, 3u, 4u); }
    if (c0 == C_KW_AS) { return bop(K_E_CAST, 0u, 1u, 13u, 14u); }
    return bop(0u, 0u, 1u, 0u, 0u);
}

fn skip_cast_type(p_in: u32, end: u32, gf: ptr<function, GpuFuel>) -> u32 {
    var p = p_in;
    loop {
        loop {
            if (!fuel_take(gf)) { return p; }
            let c = cls_at(p, end);
            if (c == C_AMP || c == C_STAR || c == C_KW_MUT || c == C_KW_CONST || c == C_LIFETIME || c == C_KW_DYN) {
                p = p + 1u;
                continue;
            }
            if (c == C_DYN_2015) {
                let n = cls_at(p + 1u, end);
                if (in_set(SETID_PATHSEG, n) || n == C_LIFETIME || n == C_QUESTION || n == C_KW_FOR || n == C_LPAREN) {
                    p = p + 1u;
                    continue;
                }
            }
            break;
        }
        let c = cls_at(p, end);
        if (c == C_KW_FN) {
            p = p + 1u;
            if (cls_at(p, end) == C_LPAREN) { p = tm_at(p) + 1u; }
            if (cls_at(p, end) == C_ARROW) {
                p = p + 2u;
                continue;
            }
            return p;
        }
        if (c == C_LPAREN || c == C_LBRACK) { return tm_at(p) + 1u; }
        if (!in_set(SETID_PATHSEG, c)) { return p; }
        p = p + 1u;
        loop {
            if (!fuel_take(gf)) { return p; }
            let n = cls_at(p, end);
            if (n == C_LT) {
                p = skip_angles(p, end, gf);
                continue;
            }
            if (n == C_COLONCOLON) {
                let c2 = cls_at(p + 2u, end);
                if (c2 == C_LT) {
                    p = skip_angles(p + 2u, end, gf);
                    continue;
                }
                if (in_set(SETID_PATHSEG, c2)) {
                    p = p + 3u;
                    continue;
                }
            }
            return p;
        }
    }
    return p;
}

fn ends_operand(c: u32) -> bool {
    return c == C_IDENT || (c >= C_LIT_INT && c <= C_LIT_OTHER) || c == C_RPAREN || c == C_RBRACK ||
           c == C_RBRACE || c == C_QUESTION || c == C_KW_TRUE || c == C_KW_FALSE || c == C_KW_SELF_LOWER ||
           c == C_KW_SELF_UPPER || c == C_KW_AWAIT || c == C_UNDERSCORE || c == C_KW_CRATE || c == C_KW_SUPER ||
           c == C_MACRO_RULES || c == C_KW_RAW || c == C_KW_UNION || c == C_KW_SAFE || c == C_KW_AUTO ||
           c == C_KW_DEFAULT || c == C_KW_BUILTIN || c == C_DYN_2015 || c == C_REUSE || c == C_PIN;
}

fn scan_expr_item(p_in: u32, end: u32, prev_op: ptr<function, bool>, gf: ptr<function, GpuFuel>) -> u32 {
    let p = p_in;
    let c = cls_at(p, end);
    if (is_open_c(c)) {
        (*prev_op) = true;
        return tm_at(p) + 1u;
    }
    if (c == C_HASH && cls_at(p + 1u, end) == C_LBRACK) {
        (*prev_op) = false;
        return tm_at(p + 1u) + 1u;
    }
    if (c == C_COLONCOLON && cls_at(p + 2u, end) == C_LT) {
        (*prev_op) = true;
        return skip_angles(p + 2u, end, gf);
    }
    if (c == C_KW_AS) {
        (*prev_op) = true;
        return skip_cast_type(p + 1u, end, gf);
    }
    if (c == C_PIPE && !(*prev_op)) {
        var q = p + 1u;
        if (cls_at(q, end) != C_PIPE) {
            loop {
                if (q >= end) { break; }
                if (!fuel_take(gf)) { break; }
                let d = cls_at(q, end);
                if (d == C_PIPE) { break; }
                if (is_open_c(d)) { q = tm_at(q) + 1u; } else { q = q + glue(d); }
            }
        }
        q = q + 1u;
        if (cls_at(q, end) == C_ARROW) { q = skip_cast_type(q + 2u, end, gf); }
        (*prev_op) = false;
        return q;
    }
    if (c == C_LT && !(*prev_op)) {
        (*prev_op) = false;
        return skip_angles(p, end, gf);
    }
    (*prev_op) = ends_operand(c);
    return p + glue(c);
}

fn scan_cuts(
    kind: u32,
    pos: u32,
    end: u32,
    par: u32,
    chunk: u32,
    unit_cap: u32,
    emit: bool,
    overflow: ptr<function, bool>,
    gf: ptr<function, GpuFuel>,
) -> u32 {
    let entry = ENTRY_STMTS + kind;
    var cs = pos;
    var p = pos;
    var cuts = 0u;
    var prev_op = false;
    var in_pattern = true;
    loop {
        if (p >= end) { break; }
        if (!fuel_take(gf)) { return cuts; }
        let c = cls_byte(p);
        var pn = p;
        var cut = false;
        if (kind == 0u) {
            if (is_open_c(c)) {
                pn = tm_at(p) + 1u;
                if (c == C_LBRACE) { cut = in_set(SETID_STMT_AFTER_BRACE, cls_at(pn, end)); }
            } else {
                pn = p + glue(c);
                cut = c == C_SEMI;
            }
        } else if (kind == 2u && in_pattern) {
            if (c == C_FATARROW) {
                pn = p + 2u;
                let b = pn;
                if (cls_at(b, end) == C_LBRACE) {
                    let after = tm_at(b) + 1u;
                    let ca = cls_at(after, end);
                    if (ca == C_DOT || ca == C_QUESTION) {
                        in_pattern = false;
                        prev_op = false;
                    } else {
                        if (ca == C_COMMA) { pn = after + 1u; } else { pn = after; }
                        cut = true;
                    }
                } else {
                    in_pattern = false;
                    prev_op = false;
                }
            } else {
                if (is_open_c(c)) { pn = tm_at(p) + 1u; } else { pn = p + glue(c); }
            }
        } else {
            if (c == C_COMMA) {
                pn = p + 1u;
                cut = true;
                prev_op = false;
                if (kind == 2u) { in_pattern = true; }
            } else if (kind == 2u && c == C_FATARROW) {
                return SPLIT_ABORT;
            } else {
                pn = scan_expr_item(p, end, &prev_op, gf);
            }
        }
        p = pn;
        if (cut && p < end && p - cs >= chunk) {
            cuts = cuts + 1u;
            if (emit) {
                if (!queue_chunk(unit_cap, cs, p, par, entry)) {
                    (*overflow) = true;
                    return cuts;
                }
            }
            cs = p;
        }
    }
    if (cuts != 0u && emit) {
        if (!queue_chunk(unit_cap, cs, end, par, entry)) {
            (*overflow) = true;
        }
    }
    return cuts;
}

fn scan_else_chain(
    pos_in: u32,
    end: u32,
    par: u32,
    chunk: u32,
    unit_cap: u32,
    emit: bool,
    overflow: ptr<function, bool>,
    cuts: ptr<function, u32>,
    gf: ptr<function, GpuFuel>,
) -> u32 {
    var p = pos_in;
    var cs = pos_in;
    (*cuts) = 0u;
    loop {
        if (cls_at(p, end) != C_KW_ELSE) { break; }
        if (!fuel_take(gf)) { return pos_in; }
        var q = p + 1u;
        if (cls_at(q, end) == C_KW_IF) {
            q = q + 1u;
            loop {
                if (!fuel_take(gf)) { return pos_in; }
                let c = cls_at(q, end);
                if (c == C_LBRACE) { break; }
                if (c == C_EOF || c == C_SEMI || is_close_c(c) || c == C_KW_UNSAFE || c == C_KW_CONST ||
                    c == C_KW_ASYNC || c == C_KW_TRY || c == C_KW_MATCH || c == C_KW_LOOP || c == C_KW_WHILE ||
                    c == C_KW_FOR || c == C_KW_IF || c == C_LIFETIME || c == C_KW_GEN) {
                    return pos_in;
                }
                if (is_open_c(c)) { q = tm_at(q) + 1u; } else { q = q + glue(c); }
            }
        } else if (cls_at(q, end) != C_LBRACE) {
            return pos_in;
        }
        let after = tm_at(q) + 1u;
        let more = cls_at(after, end) == C_KW_ELSE;
        if (more && after - cs >= chunk) {
            (*cuts) = (*cuts) + 1u;
            if (emit) {
                if (!queue_chunk(unit_cap, cs, after, par, ENTRY_ELSE)) {
                    (*overflow) = true;
                    return pos_in;
                }
            }
            cs = after;
        }
        p = after;
    }
    if ((*cuts) != 0u && emit) {
        if (!queue_chunk(unit_cap, cs, p, par, ENTRY_ELSE)) { (*overflow) = true; }
    }
    return p;
}

@compute @workgroup_size(256)
fn syn_parse(@builtin(global_invocation_id) gid: vec3<u32>) {
    let p_off = wgpu_off[17] >> 2u;
    let level = param_word(5u);
    let start = lvl_at(level);
    let stop = lvl_at(level + 1u);
    let idx = start + gid.x;
    if (idx >= stop) { return; }

    let stack_words = param_word(3u);
    let cap = stack_words;
    let split_min = param_word(4u);
    let split_big = param_word(9u);
    let chunk = param_word(10u);
    let unit_cap = param_word(1u);

    let uq_off = wgpu_off[5] >> 2u;
    let u_off = uq_off + idx * 4u;
    let pos0 = uq_b[u_off];
    let end0 = uq_b[u_off + 1u];
    let par0 = uq_b[u_off + 2u];
    let entry0 = uq_b[u_off + 3u];

    var pos = pos0;
    var end = end0;
    var par = par0;
    let stk_base = (wgpu_off[7] >> 2u) + idx * stack_words;
    var sp = 0u;
    var fp = NONE;
    var maxsp = 0u;
    var pc = params_b[p_off + 12u + (entry0 & 0xFFu)];
    var lastrec = NONE;
    var lasttok = 0u;
    var ctx = 0u;
    var blkpos = NONE;
    var cbase = 0u;
    var cleft = 0u;
    var fail = 0u;
    var fail_pos = 0u;
    var halt = false;

    let fuel0 = UNIT_FUEL_BASE +
        UNIT_FUEL_PER_TOKEN * min(end - pos, (UNIT_FUEL_MAX - UNIT_FUEL_BASE) / UNIT_FUEL_PER_TOKEN);
    var fuel = fuel0;
    let path_cap = PATH_MAX - min(atomicLoad(&ctl[ctl_pos(CTL_PATH)]), PATH_MAX);
    var gf = fuel_begin_chunk(path_cap, UNIT_FUEL_FREE, UNIT_FUEL_CHUNK);
    if (!fuel_alive()) {
        fail = ERR_FUEL | pc;
        fail_pos = pos;
        halt = true;
    }

    loop {
        if (halt) { break; }
        if (fuel == 0u) {
            fuel = fuel - 1u;
            fail = ERR_FUEL | pc;
            fail_pos = pos;
            fuel_drain(&gf);
            halt = true;
            break;
        }
        fuel = fuel - 1u;
        if (!fuel_take(&gf)) {
            fail = ERR_FUEL | pc;
            fail_pos = pos;
            halt = true;
            break;
        }
        let ins0 = prog_word(pc * 2u);
        let ins1 = prog_word(pc * 2u + 1u);
        let op = ins0 & 0xFFu;
        let a = (ins0 >> 8u) & 0xFFFu;
        let b = ins0 >> 20u;
        let t = ins1 & 0xFFFFFu;
        let c3 = ins1 >> 20u;
        switch (op) {
            case OP_JMP: {
                pc = t;
                break;
            }
            case OP_CALL: {
                if (sp + 1u > cap) {
                    fail = ERR_STACK;
                    fail_pos = pos;
                    halt = true;
                    break;
                }
                stack_b[stk_base + sp] = (pc + 1u) | (ctx << 12u);
                sp = sp + 1u;
                if (sp > maxsp) { maxsp = sp; }
                pc = t;
                break;
            }
            case OP_CALLX: {
                if (sp + 1u > cap) {
                    fail = ERR_STACK;
                    fail_pos = pos;
                    halt = true;
                    break;
                }
                stack_b[stk_base + sp] = (pc + 1u) | (ctx << 12u);
                sp = sp + 1u;
                if (sp > maxsp) { maxsp = sp; }
                pc = t;
                ctx = (ctx & ~b) | (a & b);
                break;
            }
            case OP_RET: {
                if (sp == 0u) {
                    halt = true;
                    break;
                }
                sp = sp - 1u;
                let w = stack_b[stk_base + sp];
                pc = w & 0xFFFu;
                ctx = w >> 12u;
                break;
            }
            case OP_CTX: {
                ctx = (ctx & ~b) | (a & b);
                pc = pc + 1u;
                break;
            }
            case OP_BLKMARK: {
                if (a == 1u) {
                    blkpos = NONE;
                } else if (((ctx & CTX_STMT) != 0u) && (a == 0u || (ctx & CTX_ARM) == 0u)) {
                    blkpos = pos;
                }
                pc = pc + 1u;
                break;
            }
            case OP_IF, OP_IFN: {
                let c0 = cls_at(pos, end);
                var ok = in_set(a, c0);
                if (ok && b != 0u) {
                    let p1 = pos + glue(c0);
                    let c1 = cls_at(p1, end);
                    ok = in_set(b, c1);
                    if (ok && c3 != 0u) {
                        let p2 = p1 + glue(c1);
                        ok = in_set(c3, cls_at(p2, end));
                    }
                }
                let cond = ok == (op == OP_IF);
                if (cond) { pc = t; } else { pc = pc + 1u; }
                break;
            }
            case OP_EXP: {
                let c0 = cls_at(pos, end);
                if (!in_set(a, c0)) {
                    fail = pc;
                    fail_pos = pos;
                    halt = true;
                    break;
                }
                pos = pos + glue(c0);
                pc = pc + 1u;
                break;
            }
            case OP_ADV: {
                pos = pos + glue(cls_at(pos, end));
                pc = pc + 1u;
                break;
            }
            case OP_OPEN: {
                if (pos >= end) {
                    fail = ERR_EOF_NODE;
                    fail_pos = pos;
                    halt = true;
                    break;
                }
                if (sp + 4u > cap) {
                    fail = ERR_STACK;
                    fail_pos = pos;
                    halt = true;
                    break;
                }
                if (sp + 4u > maxsp) { maxsp = sp + 4u; }
                var rec = 0u;
                if (!alloc_rec(&cbase, &cleft, &rec)) {
                    fail = ERR_POOL;
                    fail_pos = pos;
                    halt = true;
                    break;
                }
                p_head[(wgpu_off[8] >> 2u) + rec] = a;
                p_pref[(wgpu_off[9] >> 2u) + rec] = par;
                p_tok[(wgpu_off[10] >> 2u) + rec] = pos;
                p_thi[(wgpu_off[11] >> 2u) + rec] = pos;
                p_pay[(wgpu_off[12] >> 2u) + rec] = NONE;
                stack_b[stk_base + sp] = pos;
                stack_b[stk_base + sp + 1u] = par;
                stack_b[stk_base + sp + 2u] = 0u;
                stack_b[stk_base + sp + 3u] = fp;
                fp = sp;
                sp = sp + 4u;
                par = rec;
                pc = pc + 1u;
                break;
            }
            case OP_WRAP: {
                if (lastrec == NONE) {
                    fail = ERR_WRAP;
                    fail_pos = pos;
                    halt = true;
                    break;
                }
                if (sp + 4u > cap) {
                    fail = ERR_STACK;
                    fail_pos = pos;
                    halt = true;
                    break;
                }
                if (sp + 4u > maxsp) { maxsp = sp + 4u; }
                var rec = 0u;
                if (!alloc_rec(&cbase, &cleft, &rec)) {
                    fail = ERR_POOL;
                    fail_pos = pos;
                    halt = true;
                    break;
                }
                let tok = lasttok;
                p_head[(wgpu_off[8] >> 2u) + rec] = a;
                p_pref[(wgpu_off[9] >> 2u) + rec] = par;
                p_tok[(wgpu_off[10] >> 2u) + rec] = tok;
                p_thi[(wgpu_off[11] >> 2u) + rec] = pos;
                p_pay[(wgpu_off[12] >> 2u) + rec] = NONE;
                p_pref[(wgpu_off[9] >> 2u) + lastrec] = rec;
                stack_b[stk_base + sp] = tok;
                stack_b[stk_base + sp + 1u] = par;
                stack_b[stk_base + sp + 2u] = 0u;
                stack_b[stk_base + sp + 3u] = fp;
                fp = sp;
                sp = sp + 4u;
                par = rec;
                pc = pc + 1u;
                break;
            }
            case OP_CLOSE: {
                let rec = par;
                let tok = stack_b[stk_base + fp];
                par = stack_b[stk_base + fp + 1u];
                let old_fp = fp;
                sp = old_fp;
                fp = stack_b[stk_base + old_fp + 3u];
                if (pos <= tok) {
                    fail = ERR_EMPTY_NODE;
                    fail_pos = pos;
                    halt = true;
                    break;
                }
                p_thi[(wgpu_off[11] >> 2u) + rec] = pos;
                lastrec = rec;
                lasttok = tok;
                pc = pc + 1u;
                break;
            }
            case OP_LEAF, OP_LEAFPOS: {
                if (pos >= end) {
                    fail = ERR_EOF_NODE;
                    fail_pos = pos;
                    halt = true;
                    break;
                }
                var rec = 0u;
                if (!alloc_rec(&cbase, &cleft, &rec)) {
                    fail = ERR_POOL;
                    fail_pos = pos;
                    halt = true;
                    break;
                }
                let g = glue(cls_at(pos, end));
                p_head[(wgpu_off[8] >> 2u) + rec] = a;
                p_pref[(wgpu_off[9] >> 2u) + rec] = par;
                p_tok[(wgpu_off[10] >> 2u) + rec] = pos;
                p_thi[(wgpu_off[11] >> 2u) + rec] = pos + g;
                if (op == OP_LEAF) {
                    p_pay[(wgpu_off[12] >> 2u) + rec] = aux_at(pos);
                } else {
                    p_pay[(wgpu_off[12] >> 2u) + rec] = pos;
                }
                lastrec = rec;
                lasttok = pos;
                pos = pos + g;
                pc = pc + 1u;
                break;
            }
            case OP_SETK: {
                let rec = par;
                let ho = (wgpu_off[8] >> 2u) + rec;
                p_head[ho] = (p_head[ho] & 0xFFFF0000u) | a;
                pc = pc + 1u;
                break;
            }
            case OP_FLAG: {
                let rec = par;
                let ho = (wgpu_off[8] >> 2u) + rec;
                p_head[ho] = p_head[ho] | (t << 16u);
                pc = pc + 1u;
                break;
            }
            case OP_PAYTOK: {
                let rec = par;
                var v = NONE;
                if (pos < end) { v = aux_at(pos); }
                p_pay[(wgpu_off[12] >> 2u) + rec] = v;
                pc = pc + 1u;
                break;
            }
            case OP_PAYIMM: {
                p_pay[(wgpu_off[12] >> 2u) + par] = t;
                pc = pc + 1u;
                break;
            }
            case OP_PAYPOS: {
                p_pay[(wgpu_off[12] >> 2u) + par] = pos - a;
                pc = pc + 1u;
                break;
            }
            case OP_CNTINC: {
                stack_b[stk_base + fp + 2u] = stack_b[stk_base + fp + 2u] + 1u;
                pc = pc + 1u;
                break;
            }
            case OP_PAYCNT: {
                p_pay[(wgpu_off[12] >> 2u) + par] = stack_b[stk_base + fp + 2u];
                pc = pc + 1u;
                break;
            }
            case OP_SKIPG: {
                if (!is_open_c(cls_at(pos, end))) {
                    fail = ERR_SKIPG;
                    fail_pos = pos;
                    halt = true;
                    break;
                }
                pos = tm_at(pos) + 1u;
                pc = pc + 1u;
                break;
            }
            case OP_SKIPX: {
                var p = pos;
                var ang = 0u;
                loop {
                    if (p >= end) { break; }
                    if (!fuel_take(&gf)) { break; }
                    let c = cls_byte(p);
                    if (is_open_c(c)) {
                        p = tm_at(p) + 1u;
                        continue;
                    }
                    if (is_close_c(c)) { break; }
                    if (ang == 0u && in_set(a, c)) { break; }
                    if ((b & 1u) != 0u) {
                        if (c == C_COLONCOLON && cls_at(p + 2u, end) == C_LT) {
                            ang = ang + 1u;
                            p = p + 3u;
                            continue;
                        }
                        if (ang > 0u) {
                            if (c == C_LT) { ang = ang + 1u; }
                            else if (c == C_GT) { ang = ang - 1u; }
                        }
                    }
                    p = p + glue(c);
                }
                if (p == pos) {
                    fail = ERR_SKIPX;
                    fail_pos = pos;
                    halt = true;
                    break;
                }
                pos = p;
                pc = pc + 1u;
                break;
            }
            case OP_SKIPSET: {
                loop {
                    if (pos >= end) { break; }
                    if (!fuel_take(&gf)) { break; }
                    let c = cls_byte(pos);
                    if (!in_set(a, c)) { break; }
                    pos = pos + glue(c);
                }
                pc = pc + 1u;
                break;
            }
            case OP_ENTER: {
                if (!is_open_c(cls_at(pos, end))) {
                    fail = ERR_ENTER;
                    fail_pos = pos;
                    halt = true;
                    break;
                }
                if (sp + 1u > cap) {
                    fail = ERR_STACK;
                    fail_pos = pos;
                    halt = true;
                    break;
                }
                stack_b[stk_base + sp] = end;
                sp = sp + 1u;
                end = tm_at(pos);
                pos = pos + 1u;
                pc = pc + 1u;
                break;
            }
            case OP_EXIT: {
                if (pos != end) {
                    fail = ERR_EXIT;
                    fail_pos = pos;
                    halt = true;
                    break;
                }
                pos = pos + 1u;
                sp = sp - 1u;
                end = stack_b[stk_base + sp];
                pc = pc + 1u;
                break;
            }
            case OP_TOEND: {
                pos = end;
                pc = pc + 1u;
                break;
            }
            case OP_SPAWN: {
                if (cls_at(pos, end) != C_LBRACE) {
                    fail = pc;
                    fail_pos = pos;
                    halt = true;
                    break;
                }
                let m = tm_at(pos);
                if (m - pos >= split_min) {
                    let q = atomicAdd(&ctl[ctl_pos(CTL_QTAIL)], 1u);
                    if (q >= unit_cap) {
                        fail = ERR_QUEUE;
                        fail_pos = pos;
                        halt = true;
                        break;
                    }
                    let u = (wgpu_off[5] >> 2u) + q * 4u;
                    uq_b[u] = pos + 1u;
                    uq_b[u + 1u] = m;
                    uq_b[u + 2u] = par;
                    uq_b[u + 3u] = ENTRY_ITEMS;
                    pos = m + 1u;
                    pc = t;
                } else {
                    pc = pc + 1u;
                }
                break;
            }
            case OP_ERR: {
                fail = pc;
                fail_pos = pos;
                halt = true;
                break;
            }
            case OP_IFX: {
                let ok = lookahead(a, b, pos, end, ctx, blkpos, &gf);
                let invert = (c3 & 1u) != 0u;
                let cond = ok != invert;
                if (cond) { pc = t; } else { pc = pc + 1u; }
                break;
            }
            case OP_SPLITIF: {
                if (end - pos < split_big) {
                    pc = pc + 1u;
                    break;
                }
                var cs = pos;
                var p = pos;
                var any_cut = false;
                var prev_sep = false;
                loop {
                    if (p >= end) { break; }
                    if (!fuel_take(&gf)) { break; }
                    let c = cls_byte(p);
                    if (prev_sep && p - cs >= chunk && in_set(SETID_ITEM_START, c)) {
                        let q = atomicAdd(&ctl[ctl_pos(CTL_QTAIL)], 1u);
                        if (q >= unit_cap) {
                            pos = p;
                            fail = ERR_QUEUE;
                            fail_pos = p;
                            halt = true;
                            break;
                        }
                        let u = (wgpu_off[5] >> 2u) + q * 4u;
                        uq_b[u] = cs;
                        uq_b[u + 1u] = p;
                        uq_b[u + 2u] = par;
                        uq_b[u + 3u] = ENTRY_ITEMS;
                        cs = p;
                        any_cut = true;
                    }
                    if (is_open_c(c)) {
                        prev_sep = c == C_LBRACE;
                        p = tm_at(p) + 1u;
                    } else {
                        prev_sep = c == C_SEMI;
                        p = p + glue(c);
                    }
                }
                if (halt) { break; }
                if (!any_cut) {
                    pc = pc + 1u;
                    break;
                }
                let q2 = atomicAdd(&ctl[ctl_pos(CTL_QTAIL)], 1u);
                if (q2 >= unit_cap) {
                    fail = ERR_QUEUE;
                    fail_pos = pos;
                    halt = true;
                    break;
                }
                let u2 = (wgpu_off[5] >> 2u) + q2 * 4u;
                uq_b[u2] = cs;
                uq_b[u2 + 1u] = end;
                uq_b[u2 + 2u] = par;
                uq_b[u2 + 3u] = ENTRY_ITEMS;
                pos = end;
                pc = t;
                break;
            }
            case OP_SPLITBODY: {
                if (a == 4u) {
                    var ovf = false;
                    var cuts = 0u;
                    let chain_end = scan_else_chain(pos, end, par, chunk, unit_cap, false, &ovf, &cuts, &gf);
                    if (chain_end - pos < split_big || cuts == 0u) {
                        pc = pc + 1u;
                        break;
                    }
                    scan_else_chain(pos, end, par, chunk, unit_cap, true, &ovf, &cuts, &gf);
                    if (ovf) {
                        fail = ERR_QUEUE;
                        fail_pos = pos;
                        halt = true;
                        break;
                    }
                    pos = chain_end;
                    pc = t;
                    break;
                }
                if (end - pos < split_big) {
                    pc = pc + 1u;
                    break;
                }
                var ovf2 = false;
                let n = scan_cuts(a, pos, end, par, chunk, unit_cap, false, &ovf2, &gf);
                if (n == 0u || n == SPLIT_ABORT) {
                    if (a == 0u && (ctx & CTX_TOP) == 0u) {
                        if (!queue_chunk(unit_cap, pos, end, par, ENTRY_STMTS)) {
                            fail = ERR_QUEUE;
                            fail_pos = pos;
                            halt = true;
                            break;
                        }
                        pos = end;
                        pc = t;
                        break;
                    }
                    pc = pc + 1u;
                    break;
                }
                scan_cuts(a, pos, end, par, chunk, unit_cap, true, &ovf2, &gf);
                if (ovf2) {
                    fail = ERR_QUEUE;
                    fail_pos = pos;
                    halt = true;
                    break;
                }
                pos = end;
                pc = t;
                break;
            }
            case OP_SWITCH, OP_SWITCHX: {
                var v = 0u;
                if (op == OP_SWITCH) {
                    v = cls_at(pos, end);
                } else if (b == X_STMT_KIND) {
                    v = stmt_kind(pos, end, &gf);
                } else if (b == X_PATH_KIND) {
                    v = path_kind(pos, end, ctx, &gf);
                }
                let np = jt_word((a << 7u) + v) & 0xFFFFu;
                if (np == JT_RET) {
                    if (sp == 0u) {
                        halt = true;
                    } else {
                        sp = sp - 1u;
                        let w = stack_b[stk_base + sp];
                        pc = w & 0xFFFu;
                        ctx = w >> 12u;
                    }
                } else {
                    pc = np;
                }
                break;
            }
            case OP_PATH: {
                var p = pos;
                let is_global = cls_at(p, end) == C_COLONCOLON;
                if (is_global) { p = p + 2u; }
                let first = p;
                var nseg = 0u;
                var ok = in_set(SETID_PATHSEG, cls_at(p, end));
                if (ok) {
                    nseg = 1u;
                    p = p + 1u;
                    loop {
                        if (cls_at(p, end) != C_COLONCOLON) { break; }
                        if (!fuel_take(&gf)) {
                            ok = false;
                            break;
                        }
                        if (!in_set(SETID_PATHSEG, cls_at(p + 2u, end))) {
                            ok = false;
                            break;
                        }
                        nseg = nseg + 1u;
                        p = p + 3u;
                    }
                }
                if (ok && b == 1u) {
                    let nc = cls_at(p, end);
                    ok = nc != C_LT && nc != C_LPAREN && nc != C_BANG;
                }
                if (!ok) {
                    pc = t;
                    break;
                }
                var node = 0u;
                if (!alloc_rec(&cbase, &cleft, &node)) {
                    fail = ERR_POOL;
                    fail_pos = pos;
                    halt = true;
                    break;
                }
                var headv = a;
                if (is_global) { headv = headv | (F_GLOBAL << 16u); }
                p_head[(wgpu_off[8] >> 2u) + node] = headv;
                p_pref[(wgpu_off[9] >> 2u) + node] = par;
                p_tok[(wgpu_off[10] >> 2u) + node] = pos;
                p_thi[(wgpu_off[11] >> 2u) + node] = p;
                p_pay[(wgpu_off[12] >> 2u) + node] = NONE;
                var s = first;
                var seg = 0u;
                loop {
                    if (seg >= nseg) { break; }
                    var rec = 0u;
                    if (!alloc_rec(&cbase, &cleft, &rec)) {
                        fail = ERR_POOL;
                        fail_pos = pos;
                        halt = true;
                        break;
                    }
                    p_head[(wgpu_off[8] >> 2u) + rec] = K_PATH_SEG;
                    p_pref[(wgpu_off[9] >> 2u) + rec] = node;
                    p_tok[(wgpu_off[10] >> 2u) + rec] = s;
                    p_thi[(wgpu_off[11] >> 2u) + rec] = s + 1u;
                    p_pay[(wgpu_off[12] >> 2u) + rec] = aux_at(s);
                    seg = seg + 1u;
                    s = s + 3u;
                }
                if (halt) { break; }
                lastrec = node;
                lasttok = pos;
                pos = p;
                pc = pc + 1u;
                break;
            }
            case OP_BINOP: {
                let o = binop_decode(pos, end);
                if (o.kind == 0u || o.lp < (ctx & CTX_MINP_MASK) || pos == blkpos) {
                    pc = t;
                    break;
                }
                if (lastrec == NONE) {
                    fail = ERR_WRAP;
                    fail_pos = pos;
                    halt = true;
                    break;
                }
                if (sp + 5u > cap) {
                    fail = ERR_STACK;
                    fail_pos = pos;
                    halt = true;
                    break;
                }
                if (sp + 5u > maxsp) { maxsp = sp + 5u; }
                var rec = 0u;
                if (!alloc_rec(&cbase, &cleft, &rec)) {
                    fail = ERR_POOL;
                    fail_pos = pos;
                    halt = true;
                    break;
                }
                let tok = lasttok;
                p_head[(wgpu_off[8] >> 2u) + rec] = o.kind | (o.flags << 16u);
                p_pref[(wgpu_off[9] >> 2u) + rec] = par;
                p_tok[(wgpu_off[10] >> 2u) + rec] = tok;
                p_thi[(wgpu_off[11] >> 2u) + rec] = pos;
                p_pay[(wgpu_off[12] >> 2u) + rec] = NONE;
                p_pref[(wgpu_off[9] >> 2u) + lastrec] = rec;
                stack_b[stk_base + sp] = tok;
                stack_b[stk_base + sp + 1u] = par;
                stack_b[stk_base + sp + 2u] = 0u;
                stack_b[stk_base + sp + 3u] = fp;
                fp = sp;
                sp = sp + 4u;
                par = rec;
                pos = pos + o.len;
                if (o.kind == K_E_CAST) {
                    pc = a;
                } else if (o.kind == K_E_RANGE) {
                    pc = b;
                } else {
                    stack_b[stk_base + sp] = (pc + 1u) | (ctx << 12u);
                    sp = sp + 1u;
                    ctx = (ctx & ~(CTX_MINP_MASK | CTX_STMT)) | o.rp;
                    pc = c3;
                }
                break;
            }
            case OP_ATTR: {
                if (pos >= end) {
                    fail = ERR_EOF_NODE;
                    fail_pos = pos;
                    halt = true;
                    break;
                }
                var lb = pos + 1u;
                if (cls_at(pos + 1u, end) == C_BANG) { lb = lb + 1u; }
                if (cls_at(lb, end) != C_LBRACK) {
                    fail = ERR_ENTER;
                    fail_pos = pos;
                    halt = true;
                    break;
                }
                let m = tm_at(lb);
                var rec = 0u;
                if (!alloc_rec(&cbase, &cleft, &rec)) {
                    fail = ERR_POOL;
                    fail_pos = pos;
                    halt = true;
                    break;
                }
                var headv = a;
                if (lb != pos + 1u) { headv = headv | 0x10000u; }
                p_head[(wgpu_off[8] >> 2u) + rec] = headv;
                p_pref[(wgpu_off[9] >> 2u) + rec] = par;
                p_tok[(wgpu_off[10] >> 2u) + rec] = pos;
                p_thi[(wgpu_off[11] >> 2u) + rec] = m + 1u;
                if (lb + 1u < m) {
                    p_pay[(wgpu_off[12] >> 2u) + rec] = aux_at(lb + 1u);
                } else {
                    p_pay[(wgpu_off[12] >> 2u) + rec] = NONE;
                }
                lastrec = rec;
                lasttok = pos;
                pos = m + 1u;
                pc = pc + 1u;
                break;
            }
            default: {
                fail = ERR_STACK;
                fail_pos = pos;
                halt = true;
                break;
            }
        }
    }

    var k = 0u;
    loop {
        if (k >= cleft) { break; }
        p_head[(wgpu_off[8] >> 2u) + cbase + k] = 0u;
        k = k + 1u;
    }
    atomicMax(&ctl[ctl_pos(CTL_LVLMAX)], path_cap - (gf.left + gf.run));
    var upos = NONE;
    if (fail != 0u) { upos = fail_pos; }
    let uo = (wgpu_off[13] >> 2u) + idx * 2u;
    uerr_b[uo] = upos;
    uerr_b[uo + 1u] = fail;
    let so = (wgpu_off[16] >> 2u) + idx * 2u;
    ustat_b[so] = fuel0 - fuel;
    ustat_b[so + 1u] = maxsp;
}
