// Lexes one chunk: resumes a token that crossed in from the previous chunk, then lexes tokens until the chunk end.
// Port of shaders/lex_range.metal.

struct RangeResult {
    count: u32,
    exit: vec4<u32>,
}

fn pack_state(cls: u32, ckind: u32, flags: u32, cnt: u32, lo: u32) -> vec4<u32> {
    return vec4<u32>(cls | (ckind << 8u) | (flags << 16u), cnt, lo, 0u);
}

fn emit_tok(idx: u32, lo: u32, t: Tok, base: u32, cap: u32, on: bool, fe: u32) {
    if (!on) {
        return;
    }
    var flags = t.flags;
    if (t.kind == TK_PUNCT) {
        if (punct_start(t.end_pos, fe)) {
            flags = flags | TF_JOINT;
        }
    }
    let j = base + idx;
    if (j >= cap) {
        return;
    }
    kind_set_byte(j, t.kind);
    flags_set_byte(j, flags);
    t_lo_buf[(wgpu_off[12u] >> 2u) + j] = lo;
    t_hi_buf[(wgpu_off[13u] >> 2u) + j] = t.end_pos;
    t_aux_buf[(wgpu_off[14u] >> 2u) + j] = t.aux;
}

fn lex_range(st: vec4<u32>, p_in: u32, fe: u32, ce: u32, base: u32, cap: u32, on: bool) -> RangeResult {
    var out = RangeResult(0u, vec4<u32>(0u, 0u, 0u, 0u));
    var cnt = 0u;
    var p = p_in;
    let cls = st.x & 0xFFu;
    if (cls != CLS_CLEAN) {
        let ckind = (st.x >> 8u) & 0xFFu;
        let flags = (st.x >> 16u) & 0xFFu;
        let r = scan_resume(cls, st.y, p, fe, ce);
        if (r.st == ST_CROSS) {
            out.exit = pack_state(cls, ckind, flags, r.cnt, st.z);
            return out;
        }
        let t = finish(cls, ckind, flags, r, fe, ce);
        if (t.kind != K_SKIP) {
            emit_tok(cnt, st.z, t, base, cap, on, fe);
            cnt = cnt + 1u;
        }
        p = t.end_pos;
    }
    while (p < ce) {
        let t = lex_one(p, fe, ce);
        if (t.kind == K_CROSS) {
            out.exit = pack_state(t.cls, t.ckind, t.flags, t.cnt, p);
            out.count = cnt;
            return out;
        }
        if (t.kind != K_SKIP) {
            emit_tok(cnt, p, t, base, cap, on, fe);
            cnt = cnt + 1u;
        }
        p = t.end_pos;
    }
    out.count = cnt;
    return out;
}

struct Prologue {
    p: u32,
    fuel: bool,
}

fn file_prologue(a: u32, fe: u32, ce: u32) -> Prologue {
    var p = a;
    if (a + 3u <= fe) {
        if (src_byte(a) == 0xEFu && src_byte(a + 1u) == 0xBBu && src_byte(a + 2u) == 0xBFu) {
            p = p + 3u;
        }
    }
    if (rd(p, fe) == 0x23u && rd(p + 1u, fe) == 0x21u) {
        var i = p + 2u;
        var bracket = false;
        while (i < ce) {
            let t = lex_one(i, fe, ce);
            if (t.kind == K_CROSS) {
                return Prologue(p, true);
            }
            if (t.kind == K_SKIP) {
                i = t.end_pos;
                continue;
            }
            bracket = t.kind == TK_OPEN_BRACKET;
            break;
        }
        if (i >= ce && ce < fe) {
            return Prologue(p, true);
        }
        if (!bracket) {
            p = find2(p + 2u, ce, 0x0Au, 0x0Au);
            if (p >= ce && ce < fe) {
                return Prologue(p, true);
            }
        }
    }
    return Prologue(p, false);
}
