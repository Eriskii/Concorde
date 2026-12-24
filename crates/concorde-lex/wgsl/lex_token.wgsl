// One token of rustc_lexer's `advance_token`, starting in a clean state at byte `p`.
// Port of shaders/lex_token.metal.

struct Tok {
    kind: u32,
    end_pos: u32,
    flags: u32,
    aux: u32,
    cls: u32,
    cnt: u32,
    ckind: u32,
}

fn mk(kind: u32, end_pos: u32, flags: u32, aux: u32) -> Tok {
    return Tok(kind, end_pos, flags, aux, 0u, 0u, 0u);
}

fn mk_err(code: u32, end_pos: u32) -> Tok {
    return mk(TK_ERROR, end_pos, 0u, code);
}

fn mk_cross(cls: u32, cnt: u32, ckind: u32, flags: u32) -> Tok {
    var t = mk(K_CROSS, 0u, flags, 0u);
    t.cls = cls;
    t.cnt = cnt;
    t.ckind = ckind;
    return t;
}

fn lit_tok(kind: u32, qend: u32, fe: u32, ce: u32) -> Tok {
    let se = eat_identifier(qend, ce, fe);
    var aux = NO_SYM;
    if (se > qend) {
        aux = qend;
    }
    return mk(kind, se, 0u, aux);
}

fn finish(cls: u32, ckind: u32, flags: u32, r: Scan, fe: u32, ce: u32) -> Tok {
    let done = r.st == ST_DONE;
    if (cls == CLS_STR) {
        if (done) {
            return lit_tok(ckind, r.pos, fe, ce);
        }
        return mk_err(LEX_ERR_UNTERM_STR, r.pos);
    }
    if (cls == CLS_CHAR) {
        if (done) {
            return lit_tok(ckind, r.pos, fe, ce);
        }
        return mk_err(LEX_ERR_UNTERM_CHAR, r.pos);
    }
    if (cls == CLS_BLOCK) {
        if (!done) {
            return mk_err(LEX_ERR_UNTERM_BLOCK_COMMENT, r.pos);
        }
        if (ckind == K_SKIP) {
            return mk(K_SKIP, r.pos, 0u, 0u);
        }
        return mk(TK_DOC_COMMENT, r.pos, flags, 0u);
    }
    if (!done) {
        return mk_err(LEX_ERR_UNTERM_RAW_STR, r.pos);
    }
    if (r.cnt > 255u) {
        return mk_err(LEX_ERR_RAW_TOO_MANY_HASHES, r.pos);
    }
    return lit_tok(ckind, r.pos, fe, ce);
}

fn from_scan(cls: u32, ckind: u32, flags: u32, r: Scan, fe: u32, ce: u32) -> Tok {
    if (r.st == ST_CROSS) {
        return mk_cross(cls, r.cnt, ckind, flags);
    }
    return finish(cls, ckind, flags, r, fe, ce);
}

fn lex_ws(p: u32, fe: u32, ce: u32) -> Tok {
    var i = p;
    while (i < ce) {
        let c = src_byte(i);
        if (ws_ascii(c)) {
            i = i + 1u;
        } else if (c >= 0x80u) {
            let d = dec(i, fe);
            if (!ws_cp(d.cp)) {
                break;
            }
            i = i + d.len;
        } else {
            break;
        }
    }
    return mk(K_SKIP, i, 0u, 0u);
}

fn lex_ident(p: u32, name_lo: u32, flags: u32, fe: u32, ce: u32) -> Tok {
    let i = eat_id_cont(p + clen(p, fe), ce, fe);
    if (emoji_at(i, fe)) {
        return mk_err(LEX_ERR_BAD_IDENT, eat_id_or_emoji(i, ce, fe));
    }
    return mk(TK_IDENT, i, flags, name_lo);
}

fn lex_line_comment(p: u32, fe: u32, ce: u32) -> Tok {
    let c2 = rd(p + 2u, fe);
    var doc = false;
    if (c2 == 0x21u) {
        doc = true;
    } else if (c2 == 0x2Fu) {
        if (rd(p + 3u, fe) != 0x2Fu) {
            doc = true;
        }
    }
    var i = p + 2u;
    i = find2(i, ce, 0x0Au, 0x0Au);
    if (!doc) {
        return mk(K_SKIP, i, 0u, 0u);
    }
    var flags = 0u;
    if (c2 == 0x21u) {
        flags = TF_DOC_INNER;
    }
    return mk(TK_DOC_COMMENT, i, flags, 0u);
}

fn lex_block_comment(p: u32, fe: u32, ce: u32) -> Tok {
    let f = rd(p + 2u, fe);
    let f2 = rd(p + 3u, fe);
    var flags = 0u;
    var doc = false;
    if (f == 0x21u) {
        doc = true;
        flags = TF_DOC_INNER | TF_DOC_BLOCK;
    } else if (f == 0x2Au) {
        if (f2 != 0x2Au) {
            if (f2 != 0x2Fu) {
                doc = true;
                flags = TF_DOC_BLOCK;
            }
        }
    }
    var ckind = K_SKIP;
    if (doc) {
        ckind = TK_DOC_COMMENT;
    }
    return from_scan(CLS_BLOCK, ckind, flags, scan_block(p + 2u, 1u, fe, ce), fe, ce);
}

fn lex_raw_string(i0: u32, kind: u32, fe: u32, ce: u32) -> Tok {
    var i = i0;
    var n = 0u;
    while (i < ce) {
        if (src_byte(i) != 0x23u) {
            break;
        }
        n = n + 1u;
        i = i + 1u;
    }
    if (i < fe) {
        if (src_byte(i) == 0x22u) {
            return from_scan(CLS_RAW, kind, 0u, scan_raw(i + 1u, n, fe, ce), fe, ce);
        }
    }
    var err_end = fe;
    if (i < fe) {
        err_end = i + clen(i, fe);
    }
    return mk_err(LEX_ERR_RAW_BAD_START, err_end);
}

fn lex_number(p: u32, fe: u32, ce: u32) -> Tok {
    var i = p + 1u;
    var base = 10u;
    var fin = false;
    var is_float = false;
    var empty_int = false;
    var empty_exp = false;
    if (src_byte(p) == 0x30u) {
        let c = rd(i, fe);
        if (c == 0x62u || c == 0x6Fu) {
            if (c == 0x62u) {
                base = 2u;
            } else {
                base = 8u;
            }
            i = i + 1u;
            let e = eat_dec(i, ce);
            i = e.end_pos;
            if (!e.found) {
                empty_int = true;
                fin = true;
            }
        } else if (c == 0x78u) {
            base = 16u;
            i = i + 1u;
            let e = eat_hex(i, ce);
            i = e.end_pos;
            if (!e.found) {
                empty_int = true;
                fin = true;
            }
        } else if (is_digit(c) || c == 0x5Fu) {
            let e = eat_dec(i, ce);
            i = e.end_pos;
        } else if (c != 0x2Eu && c != 0x65u && c != 0x45u) {
            fin = true;
        }
    } else {
        let e = eat_dec(i, ce);
        i = e.end_pos;
    }
    if (!fin) {
        let c = rd(i, fe);
        if (c == 0x2Eu && rd(i + 1u, fe) != 0x2Eu && !id_start_at(i + 1u, fe)) {
            i = i + 1u;
            is_float = true;
            if (is_digit(rd(i, fe))) {
                let e = eat_dec(i, ce);
                i = e.end_pos;
                let e2 = rd(i, fe);
                if (e2 == 0x65u || e2 == 0x45u) {
                    i = i + 1u;
                    let x = eat_exponent(i, ce, fe);
                    i = x.end_pos;
                    empty_exp = !x.found;
                }
            }
        } else if (c == 0x65u || c == 0x45u) {
            i = i + 1u;
            is_float = true;
            let x = eat_exponent(i, ce, fe);
            i = x.end_pos;
            empty_exp = !x.found;
        }
    }
    let sstart = i;
    let se = eat_identifier(i, ce, fe);
    var code = 0u;
    if (is_float) {
        if (empty_exp) {
            code = LEX_ERR_EMPTY_EXPONENT;
        } else if (base != 10u) {
            code = LEX_ERR_NONDECIMAL_FLOAT;
        }
    } else if (empty_int) {
        code = LEX_ERR_EMPTY_INT;
    } else if (base == 2u || base == 8u) {
        var k = p + 2u;
        while (k < sstart) {
            let c = src_byte(k);
            if (c != 0x5Fu && c - 48u >= base) {
                code = LEX_ERR_BAD_DIGIT;
            }
            k = k + 1u;
        }
    }
    if (code != 0u) {
        return mk_err(code, se);
    }
    var aux = NO_SYM;
    if (se > sstart) {
        aux = sstart;
    }
    var kind = TK_LIT_INT;
    if (is_float) {
        kind = TK_LIT_FLOAT;
    }
    return mk(kind, se, 0u, aux);
}

fn lex_char_lit(kind: u32, i: u32, fe: u32, ce: u32) -> Tok {
    return from_scan(CLS_CHAR, kind, 0u, scan_char(i, fe, ce), fe, ce);
}

fn lex_quote(p: u32, fe: u32, ce: u32) -> Tok {
    let i = p + 1u;
    let l1 = clen(i, fe);
    var second_quote = false;
    if (i < fe) {
        if (rd(i + l1, fe) == 0x27u) {
            second_quote = true;
        }
    }
    var starts_with_number = false;
    if (i < fe) {
        if (is_digit(src_byte(i))) {
            starts_with_number = true;
        }
    }
    var can_be_lifetime = false;
    if (i < fe) {
        if (!second_quote) {
            if (id_start_at(i, fe)) {
                can_be_lifetime = true;
            } else if (starts_with_number) {
                can_be_lifetime = true;
            }
        }
    }
    if (!can_be_lifetime) {
        return lex_char_lit(TK_LIT_CHAR, i, fe, ce);
    }
    if (src_byte(i) == 0x72u) {
        if (rd(i + 1u, fe) == 0x23u) {
            if (id_start_at(i + 2u, fe)) {
                let e = eat_id_cont(i + 2u + clen(i + 2u, fe), ce, fe);
                return mk(TK_LIFETIME, e, TF_RAW, i + 2u);
            }
        }
    }
    let e = eat_id_cont(i + l1, ce, fe);
    if (rd(e, fe) == 0x27u) {
        return mk(TK_LIT_CHAR, e + 1u, 0u, NO_SYM);
    }
    if (starts_with_number) {
        return mk_err(LEX_ERR_BAD_LIFETIME, e);
    }
    return mk(TK_LIFETIME, e, 0u, i);
}

fn lex_nonascii(p: u32, fe: u32, ce: u32) -> Tok {
    let d = dec(p, fe);
    let k = ucls(d.cp);
    if (ws_cp(d.cp)) {
        return lex_ws(p, fe, ce);
    }
    if ((k & 1u) != 0u) {
        return lex_ident(p, p, 0u, fe, ce);
    }
    if ((k & 4u) != 0u) {
        return mk_err(LEX_ERR_BAD_IDENT, eat_id_or_emoji(p + d.len, ce, fe));
    }
    return mk_err(LEX_ERR_UNKNOWN_CHAR, p + d.len);
}

fn lex_punct(c: u32, p: u32) -> Tok {
    var kind = TK_PUNCT;
    if (c == 0x28u) {
        kind = TK_OPEN_PAREN;
    } else if (c == 0x29u) {
        kind = TK_CLOSE_PAREN;
    } else if (c == 0x5Bu) {
        kind = TK_OPEN_BRACKET;
    } else if (c == 0x5Du) {
        kind = TK_CLOSE_BRACKET;
    } else if (c == 0x7Bu) {
        kind = TK_OPEN_BRACE;
    } else if (c == 0x7Du) {
        kind = TK_CLOSE_BRACE;
    } else if (
        !(c == 0x3Bu || c == 0x2Cu || c == 0x2Eu || c == 0x40u || c == 0x23u || c == 0x7Eu ||
          c == 0x3Fu || c == 0x3Au || c == 0x24u || c == 0x3Du || c == 0x21u || c == 0x3Cu ||
          c == 0x3Eu || c == 0x2Du || c == 0x26u || c == 0x7Cu || c == 0x2Bu || c == 0x2Au ||
          c == 0x2Fu || c == 0x5Eu || c == 0x25u)
    ) {
        return mk_err(LEX_ERR_UNKNOWN_CHAR, p + 1u);
    }
    return mk(kind, p + 1u, 0u, c);
}

fn lex_one(p: u32, fe: u32, ce: u32) -> Tok {
    let c = src_byte(p);
    if (c >= 0x80u) {
        return lex_nonascii(p, fe, ce);
    }
    if (ws_ascii(c)) {
        return lex_ws(p, fe, ce);
    }
    let c1 = rd(p + 1u, fe);
    if (is_digit(c)) {
        return lex_number(p, fe, ce);
    }
    if (c == 0x2Fu) {
        if (c1 == 0x2Fu) {
            return lex_line_comment(p, fe, ce);
        }
        if (c1 == 0x2Au) {
            return lex_block_comment(p, fe, ce);
        }
        return mk(TK_PUNCT, p + 1u, 0u, c);
    }
    if (c == 0x22u) {
        return from_scan(CLS_STR, TK_LIT_STR, 0u, scan_dq(p + 1u, fe, ce), fe, ce);
    }
    if (c == 0x27u) {
        return lex_quote(p, fe, ce);
    }
    if (c == 0x72u) {
        if (c1 == 0x23u) {
            if (id_start_at(p + 2u, fe)) {
                let e = eat_id_cont(p + 2u + clen(p + 2u, fe), ce, fe);
                return mk(TK_IDENT, e, TF_RAW, p + 2u);
            }
        }
        if (c1 == 0x23u || c1 == 0x22u) {
            return lex_raw_string(p + 1u, TK_LIT_RAW_STR, fe, ce);
        }
    } else if (c == 0x62u) {
        if (c1 == 0x27u) {
            return lex_char_lit(TK_LIT_BYTE, p + 2u, fe, ce);
        }
        if (c1 == 0x22u) {
            return from_scan(CLS_STR, TK_LIT_BYTE_STR, 0u, scan_dq(p + 2u, fe, ce), fe, ce);
        }
        let c2 = rd(p + 2u, fe);
        if (c1 == 0x72u && (c2 == 0x22u || c2 == 0x23u)) {
            return lex_raw_string(p + 2u, TK_LIT_RAW_BYTE_STR, fe, ce);
        }
    } else if (c == 0x63u) {
        if (c1 == 0x22u) {
            return from_scan(CLS_STR, TK_LIT_C_STR, 0u, scan_dq(p + 2u, fe, ce), fe, ce);
        }
        let c2 = rd(p + 2u, fe);
        if (c1 == 0x72u && (c2 == 0x22u || c2 == 0x23u)) {
            return lex_raw_string(p + 2u, TK_LIT_RAW_C_STR, fe, ce);
        }
    }
    if (id_start_ascii(c)) {
        return lex_ident(p, p, 0u, fe, ce);
    }
    return lex_punct(c, p);
}
