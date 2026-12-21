// WGSL port of tokens.metal `syn_classify`. Byte buffers (kind, flags, class) are addressed through the
// binding-31 byte-offset table (`wgpu_off`); class bytes are written one whole 32-bit word per thread (four
// consecutive tokens) so no byte-granular store or atomic is needed.

@group(0) @binding(0) var<storage, read> kind_b: array<u32>;
@group(0) @binding(1) var<storage, read> flags_b: array<u32>;
@group(0) @binding(2) var<storage, read> aux_b: array<u32>;
@group(0) @binding(3) var<storage, read_write> cls_b: array<u32>;
@group(0) @binding(4) var<storage, read> n_buf: array<u32>;
@group(0) @binding(31) var<storage, read> wgpu_off: array<u32>;

fn kind_byte(i: u32) -> u32 {
    let b = wgpu_off[0] + i;
    return (kind_b[b >> 2u] >> ((b & 3u) * 8u)) & 0xFFu;
}

fn flag_byte(i: u32) -> u32 {
    let b = wgpu_off[1] + i;
    return (flags_b[b >> 2u] >> ((b & 3u) * 8u)) & 0xFFu;
}

fn aux_word(i: u32) -> u32 {
    return aux_b[(wgpu_off[2] >> 2u) + i];
}

fn joint_punct(i: u32) -> u32 {
    if (kind_byte(i) == TK_PUNCT && (flag_byte(i) & TF_JOINT) != 0u) {
        return aux_word(i);
    }
    return 0u;
}

fn punct_class(ch: u32) -> u32 {
    switch (ch) {
        case 43u: { return C_PLUS; }
        case 45u: { return C_MINUS; }
        case 42u: { return C_STAR; }
        case 47u: { return C_SLASH; }
        case 37u: { return C_PERCENT; }
        case 94u: { return C_CARET; }
        case 33u: { return C_BANG; }
        case 38u: { return C_AMP; }
        case 124u: { return C_PIPE; }
        case 61u: { return C_EQ; }
        case 60u: { return C_LT; }
        case 62u: { return C_GT; }
        case 64u: { return C_AT; }
        case 46u: { return C_DOT; }
        case 44u: { return C_COMMA; }
        case 59u: { return C_SEMI; }
        case 58u: { return C_COLON; }
        case 35u: { return C_HASH; }
        case 36u: { return C_DOLLAR; }
        case 63u: { return C_QUESTION; }
        case 126u: { return C_TILDE; }
        default: { return C_PUNCT_OTHER; }
    }
}

fn classify_one(i: u32, n: u32) -> u32 {
    let k = kind_byte(i);
    var c = C_ERROR;
    switch (k) {
        case TK_IDENT: {
            let a = aux_word(i);
            let f = flag_byte(i);
            let kw = a < C_FIRST_DYNAMIC_SYM && (f & TF_RAW) == 0u;
            if (!kw) {
                c = C_IDENT;
            } else if ((f & TF_WEAK) == 0u) {
                c = a;
            } else if (a == C_KW_DYN) {
                c = C_DYN_2015;
            } else {
                c = C_IDENT;
            }
            if ((f & TF_RAW) == 0u && a == SYM_S_REUSE) { c = C_REUSE; }
            if ((f & TF_RAW) == 0u && a == SYM_S_PIN) { c = C_PIN; }
            break;
        }
        case TK_LIFETIME: { c = C_LIFETIME; break; }
        case TK_LIT_INT: { c = C_LIT_INT; break; }
        case TK_LIT_FLOAT: { c = C_LIT_FLOAT; break; }
        case TK_LIT_CHAR: { c = C_LIT_CHAR; break; }
        case TK_LIT_BYTE: { c = C_LIT_BYTE; break; }
        case TK_LIT_STR, TK_LIT_RAW_STR: { c = C_LIT_STR; break; }
        case TK_LIT_BYTE_STR, TK_LIT_C_STR, TK_LIT_RAW_BYTE_STR, TK_LIT_RAW_C_STR: { c = C_LIT_OTHER; break; }
        case TK_OPEN_PAREN: { c = C_LPAREN; break; }
        case TK_CLOSE_PAREN: { c = C_RPAREN; break; }
        case TK_OPEN_BRACKET: { c = C_LBRACK; break; }
        case TK_CLOSE_BRACKET: { c = C_RBRACK; break; }
        case TK_OPEN_BRACE: { c = C_LBRACE; break; }
        case TK_CLOSE_BRACE: { c = C_RBRACE; break; }
        case TK_DOC_COMMENT: {
            c = select(C_DOC_OUTER, C_DOC_INNER, (flag_byte(i) & TF_DOC_INNER) != 0u);
            break;
        }
        case TK_PUNCT: {
            let ch = aux_word(i);
            c = punct_class(ch);
            var p1 = 0u;
            if (i >= 1u) { p1 = joint_punct(i - 1u); }
            var p2 = 0u;
            if (p1 != 0u && i >= 2u) { p2 = joint_punct(i - 2u); }
            var n1 = 0u;
            var n2 = 0u;
            if ((flag_byte(i) & TF_JOINT) != 0u && i + 1u < n) {
                if (kind_byte(i + 1u) == TK_PUNCT) {
                    n1 = aux_word(i + 1u);
                    if ((flag_byte(i + 1u) & TF_JOINT) != 0u && i + 2u < n) {
                        if (kind_byte(i + 2u) == TK_PUNCT) { n2 = aux_word(i + 2u); }
                    }
                }
            }
            if (ch == 58u) {
                var r = 0u;
                for (var t = 1u; t <= 3u && i >= t; t = t + 1u) {
                    if (joint_punct(i - t) == 58u) { r = r + 1u; } else { break; }
                }
                if ((r & 1u) != 0u) { c = C_GLUE2; }
                else if (n1 == 58u) { c = C_COLONCOLON; }
            } else if (ch == 45u) {
                if (n1 == 62u) { c = C_ARROW; }
            } else if (ch == 61u) {
                if (p1 == 46u && p2 == 46u) { c = C_GLUE2; }
                else if (n1 == 62u) { c = C_FATARROW; }
            } else if (ch == 62u) {
                if (p1 == 45u || p1 == 61u) { c = C_GLUE2; }
            } else if (ch == 46u) {
                if (p1 == 46u) { c = C_GLUE2; }
                else if (n1 == 46u) {
                    if (n2 == 46u) { c = C_ELLIPSIS; }
                    else if (n2 == 61u) { c = C_DOTDOTEQ; }
                    else { c = C_DOTDOT; }
                }
            }
            break;
        }
        default: { break; }
    }
    return c;
}

@compute @workgroup_size(256)
fn syn_classify(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = n_buf[wgpu_off[4] >> 2u];
    let base = gid.x * 4u;
    if (base >= n) { return; }
    var word = 0u;
    for (var k = 0u; k < 4u; k = k + 1u) {
        let i = base + k;
        if (i < n) {
            let c = classify_one(i, n);
            word = word | ((c & 0xFFu) << (k * 8u));
        }
    }
    cls_b[(wgpu_off[3] >> 2u) + gid.x] = word;
}
