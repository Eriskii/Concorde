// Byte access, UTF-8 decoding and character classes shared by the lexer kernels.
// Port of shaders/lex_util.metal; uses module-scope src_buf/ut_buf from lex_main_head.wgsl.

struct Dec {
    cp: u32,
    len: u32,
}

struct Eat {
    end_pos: u32,
    found: bool,
}

fn rd(i: u32, fe: u32) -> u32 {
    if (i < fe) {
        return src_byte(i);
    }
    return 0u;
}

fn ucls(cp: u32) -> u32 {
    let hi = cp >> 6u;
    let idx = ut_byte(hi * 2u) | (ut_byte(hi * 2u + 1u) << 8u);
    return ut_byte(UT_BLOCKS + idx * 64u + (cp & 63u));
}

fn dec(i: u32, fe: u32) -> Dec {
    let b0 = src_byte(i);
    if (b0 < 0x80u) {
        return Dec(b0, 1u);
    }
    var n = 1u;
    if (b0 >= 0xF0u) {
        n = 3u;
    } else if (b0 >= 0xE0u) {
        n = 2u;
    }
    if (b0 < 0xC2u || b0 > 0xF4u || i + n >= fe) {
        return Dec(0xFFFDu, 1u);
    }
    var cp = b0 & 0x07u;
    if (n == 1u) {
        cp = b0 & 0x1Fu;
    } else if (n == 2u) {
        cp = b0 & 0x0Fu;
    }
    for (var k = 1u; k <= n; k = k + 1u) {
        let c = src_byte(i + k);
        if ((c & 0xC0u) != 0x80u) {
            return Dec(0xFFFDu, 1u);
        }
        cp = (cp << 6u) | (c & 0x3Fu);
    }
    if (cp > 0x10FFFFu) {
        return Dec(0xFFFDu, 1u);
    }
    return Dec(cp, n + 1u);
}

fn id_start_ascii(c: u32) -> bool {
    return ((c | 32u) - 97u) < 26u || c == 0x5Fu;
}

fn id_cont_ascii(c: u32) -> bool {
    return id_start_ascii(c) || (c - 48u) < 10u;
}

fn is_digit(c: u32) -> bool {
    return (c - 48u) < 10u;
}

fn ws_ascii(c: u32) -> bool {
    return c == 0x20u || (c - 9u) < 5u;
}

fn ws_cp(cp: u32) -> bool {
    return cp == 0x85u || cp == 0x200Eu || cp == 0x200Fu || cp == 0x2028u || cp == 0x2029u;
}

fn clen(i: u32, fe: u32) -> u32 {
    if (i >= fe) {
        return 0u;
    }
    if (src_byte(i) < 0x80u) {
        return 1u;
    }
    return dec(i, fe).len;
}

fn id_start_at(i: u32, fe: u32) -> bool {
    if (i >= fe) {
        return false;
    }
    let c = src_byte(i);
    if (c < 0x80u) {
        return id_start_ascii(c);
    }
    return (ucls(dec(i, fe).cp) & 1u) != 0u;
}

fn emoji_at(i: u32, fe: u32) -> bool {
    if (i >= fe) {
        return false;
    }
    if (src_byte(i) < 0x80u) {
        return false;
    }
    return (ucls(dec(i, fe).cp) & 4u) != 0u;
}

fn eat_id_cont(i: u32, ce: u32, fe: u32) -> u32 {
    var p = i;
    while (p < ce) {
        let c = src_byte(p);
        if (c < 0x80u) {
            if (!id_cont_ascii(c)) {
                break;
            }
            p = p + 1u;
        } else {
            let d = dec(p, fe);
            if ((ucls(d.cp) & 2u) == 0u) {
                break;
            }
            p = p + d.len;
        }
    }
    return p;
}

fn eat_identifier(i: u32, ce: u32, fe: u32) -> u32 {
    if (!id_start_at(i, fe)) {
        return i;
    }
    return eat_id_cont(i + clen(i, fe), ce, fe);
}

fn eat_id_or_emoji(i: u32, ce: u32, fe: u32) -> u32 {
    var p = i;
    while (p < ce) {
        let c = src_byte(p);
        if (c < 0x80u) {
            if (!id_cont_ascii(c)) {
                break;
            }
            p = p + 1u;
        } else {
            let d = dec(p, fe);
            if (d.cp != 0x200Du) {
                if ((ucls(d.cp) & 6u) == 0u) {
                    break;
                }
            }
            p = p + d.len;
        }
    }
    return p;
}

fn punct_start(i: u32, fe: u32) -> bool {
    if (i >= fe) {
        return false;
    }
    let c = src_byte(i);
    if (
        c == 0x3Bu || c == 0x2Cu || c == 0x2Eu || c == 0x40u || c == 0x23u || c == 0x7Eu ||
        c == 0x3Fu || c == 0x3Au || c == 0x24u || c == 0x3Du || c == 0x21u || c == 0x3Cu ||
        c == 0x3Eu || c == 0x2Du || c == 0x26u || c == 0x7Cu || c == 0x2Bu || c == 0x2Au ||
        c == 0x5Eu || c == 0x25u
    ) {
        return true;
    }
    if (c == 0x2Fu) {
        let n = rd(i + 1u, fe);
        return n != 0x2Fu && n != 0x2Au;
    }
    return false;
}

fn find2(i: u32, lim: u32, n1: u32, n2: u32) -> u32 {
    var p = i;
    while (p < lim && (p & 3u) != 0u) {
        let c = src_byte(p);
        if (c == n1 || c == n2) {
            return p;
        }
        p = p + 1u;
    }
    let m1 = n1 * 0x01010101u;
    let m2 = n2 * 0x01010101u;
    while (p + 4u <= lim) {
        let x = src_buf[(wgpu_off[0u] + p) >> 2u];
        let a = x ^ m1;
        let b = x ^ m2;
        let hit = ((a - 0x01010101u) & (~a) & 0x80808080u) | ((b - 0x01010101u) & (~b) & 0x80808080u);
        if (hit != 0u) {
            return p + (countTrailingZeros(hit) >> 3u);
        }
        p = p + 4u;
    }
    while (p < lim) {
        let c = src_byte(p);
        if (c == n1 || c == n2) {
            return p;
        }
        p = p + 1u;
    }
    return lim;
}

fn eat_dec(i: u32, ce: u32) -> Eat {
    var p = i;
    var found = false;
    while (p < ce) {
        let c = src_byte(p);
        if (c == 0x5Fu) {
            p = p + 1u;
        } else if (is_digit(c)) {
            found = true;
            p = p + 1u;
        } else {
            return Eat(p, found);
        }
    }
    return Eat(p, found);
}

fn eat_hex(i: u32, ce: u32) -> Eat {
    var p = i;
    var found = false;
    while (p < ce) {
        let c = src_byte(p);
        if (c == 0x5Fu) {
            p = p + 1u;
        } else if (is_digit(c) || ((c | 32u) - 97u) < 6u) {
            found = true;
            p = p + 1u;
        } else {
            return Eat(p, found);
        }
    }
    return Eat(p, found);
}

fn eat_exponent(i: u32, ce: u32, fe: u32) -> Eat {
    var p = i;
    let c = rd(p, fe);
    if (c == 0x2Du || c == 0x2Bu) {
        p = p + 1u;
    }
    return eat_dec(p, ce);
}
