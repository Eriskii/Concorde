type __eris_str_pair = (&str, &str);

pub fn __eris_str_split_once(s: &str, pat: &str) -> Option<__eris_str_pair> {
    match s.find(pat) {
        Some(idx) => Option::<__eris_str_pair>::Some((&s[0..idx], &s[idx + pat.len()..s.len()])),
        None => Option::<__eris_str_pair>::None,
    }
}

pub fn __eris_str_rsplit_once(s: &str, pat: &str) -> Option<__eris_str_pair> {
    match s.rfind(pat) {
        Some(idx) => Option::<__eris_str_pair>::Some((&s[0..idx], &s[idx + pat.len()..s.len()])),
        None => Option::<__eris_str_pair>::None,
    }
}
