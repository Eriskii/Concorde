//! Library descriptions shared by the Metal backend and the host-only fallback.

/// Source text and kernel list of one library. `sources` are concatenated in order.
#[derive(Clone, Copy)]
pub struct LibrarySpec<'a> {
    pub label: &'a str,
    pub sources: &'a [(&'a str, &'a str)],
    pub kernels: &'a [&'a str],
}
