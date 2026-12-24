// Scanners for constructs that can run past the end of a chunk: strings, block comments, raw strings and
// character literals. Port of shaders/lex_scan.metal.

struct Scan {
    st: u32,
    pos: u32,
    cnt: u32,
}

fn scan_done(pos: u32, cnt: u32) -> Scan {
    return Scan(ST_DONE, pos, cnt);
}

fn scan_stop(i: u32, cnt: u32, fe: u32, ce: u32) -> Scan {
    if (ce < fe) {
        return Scan(ST_CROSS, i, cnt);
    }
    return Scan(ST_UNTERM, fe, cnt);
}

fn scan_dq(i: u32, fe: u32, ce: u32) -> Scan {
    var p = i;
    loop {
        p = find2(p, ce, 0x22u, 0x5Cu);
        if (p >= ce) {
            return scan_stop(p, 0u, fe, ce);
        }
        let c = src_byte(p);
        p = p + 1u;
        if (c == 0x22u) {
            return scan_done(p, 0u);
        }
        let n = rd(p, fe);
        if (n == 0x5Cu || n == 0x22u) {
            p = p + 1u;
        }
    }
    return scan_done(0u, 0u);
}

fn scan_block(i: u32, depth: u32, fe: u32, ce: u32) -> Scan {
    var p = i;
    var d = depth;
    loop {
        p = find2(p, ce, 0x2Fu, 0x2Au);
        if (p >= ce) {
            return scan_stop(p, d, fe, ce);
        }
        let c = src_byte(p);
        p = p + 1u;
        if (c == 0x2Fu) {
            if (rd(p, fe) == 0x2Au) {
                p = p + 1u;
                d = d + 1u;
            }
        } else if (c == 0x2Au) {
            if (rd(p, fe) == 0x2Fu) {
                p = p + 1u;
                d = d - 1u;
                if (d == 0u) {
                    return scan_done(p, 0u);
                }
            }
        }
    }
    return scan_done(0u, 0u);
}

fn scan_raw(i: u32, n: u32, fe: u32, ce: u32) -> Scan {
    var p = i;
    loop {
        p = find2(p, ce, 0x22u, 0x22u);
        if (p >= ce) {
            return scan_stop(p, n, fe, ce);
        }
        p = p + 1u;
        var h = 0u;
        while (h < n) {
            if (p >= ce) {
                break;
            }
            if (src_byte(p) != 0x23u) {
                break;
            }
            h = h + 1u;
            p = p + 1u;
        }
        if (h == n) {
            return scan_done(p, n);
        }
    }
    return scan_done(0u, 0u);
}

fn scan_char_loop(i: u32, fe: u32, ce: u32) -> Scan {
    var p = i;
    loop {
        if (p >= ce) {
            return scan_stop(p, 0u, fe, ce);
        }
        let c = src_byte(p);
        if (c == 0x27u) {
            return scan_done(p + 1u, 0u);
        }
        if (c == 0x2Fu) {
            return Scan(ST_UNTERM, p, 0u);
        }
        if (c == 0x0Au && rd(p + 1u, fe) != 0x27u) {
            return Scan(ST_UNTERM, p, 0u);
        }
        if (c == 0x5Cu) {
            p = p + 2u;
        } else {
            p = p + 1u;
        }
    }
    return scan_done(0u, 0u);
}

fn scan_char(i: u32, fe: u32, ce: u32) -> Scan {
    if (i < fe) {
        let l = clen(i, fe);
        if (src_byte(i) != 0x5Cu && rd(i + l, fe) == 0x27u && i + l < ce) {
            return scan_done(i + l + 1u, 0u);
        }
    }
    return scan_char_loop(i, fe, ce);
}

fn scan_resume(cls: u32, cnt: u32, i: u32, fe: u32, ce: u32) -> Scan {
    if (cls == CLS_STR) {
        return scan_dq(i, fe, ce);
    }
    if (cls == CLS_BLOCK) {
        return scan_block(i, cnt, fe, ce);
    }
    if (cls == CLS_RAW) {
        return scan_raw(i, cnt, fe, ce);
    }
    return scan_char_loop(i, fe, ce);
}
