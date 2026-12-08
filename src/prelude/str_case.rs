pub fn __eris_str_to_lowercase(s: &str) -> String {
    let bs = s.as_bytes();
    let mut out = String::with_capacity(bs.len());
    for &b in bs {
        let c = if b >= 65u8 && b <= 90u8 { b + 32u8 } else { b };
        out.push_byte(c);
    }
    out
}

pub fn __eris_str_to_uppercase(s: &str) -> String {
    let bs = s.as_bytes();
    let mut out = String::with_capacity(bs.len());
    for &b in bs {
        let c = if b >= 97u8 && b <= 122u8 { b - 32u8 } else { b };
        out.push_byte(c);
    }
    out
}

pub fn __eris_str_eq_ignore_ascii_case(a: &str, b: &str) -> bool {
    let ab = a.as_bytes();
    let bb = b.as_bytes();
    if ab.len() != bb.len() {
        return false;
    }
    let mut i: usize = 0;
    while i < ab.len() {
        let mut x = ab[i];
        let mut y = bb[i];
        if x >= 65u8 && x <= 90u8 {
            x += 32u8;
        }
        if y >= 65u8 && y <= 90u8 {
            y += 32u8;
        }
        if x != y {
            return false;
        }
        i += 1;
    }
    true
}
