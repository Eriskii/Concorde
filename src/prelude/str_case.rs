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
