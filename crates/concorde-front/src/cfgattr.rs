//! `cfg_attr` on the merged arena: an `ATTR` node `#[cfg_attr(pred, a, b)]` whose predicate holds becomes the
//! attribute `a` in place (payload = its name, `tok_lo` = its first token), so `repr`, `target_feature`, `lang` and the
//! other `rustc_*` attributes the later stages look for show up as `ATTR` nodes. A false predicate leaves a nameless
//! attribute (`payload == NONE`). The second and later attributes of one `cfg_attr` have no node to live in (the
//! crates are contiguous ranges and nodes cannot be inserted here), they are counted in `CfgAttrStats::extra`.
//!
//! The splice applies it to each row it emits (`row`), on the worker that emits the row's file.

use concorde_expand::arena::{NONE, k};
use concorde_expand::cfg::CfgCx;
use concorde_expand::driver::Expander;
use concorde_expand::tok::{group_end, kind};
use concorde_lex::sym;

#[derive(Default, Debug, Clone, Copy)]
pub struct CfgAttrStats {
    pub seen: usize,
    pub applied: usize,
    pub dropped: usize,
    pub extra: usize,
}

impl CfgAttrStats {
    pub fn add(&mut self, o: &CfgAttrStats) {
        self.seen += o.seen;
        self.applied += o.applied;
        self.dropped += o.dropped;
        self.extra += o.extra;
    }
}

/// Token ranges of the attributes `cfg_attr` content `lo..hi` (`cfg_attr ( pred , attr , .. )`) stands for.
fn effective(
    ex: &Expander,
    cx: &CfgCx,
    cfg: &concorde_expand::cfg::CfgSet,
    lo: usize,
    hi: usize,
    out: &mut Vec<(usize, usize)>,
) {
    let t = &ex.toks;
    if hi > lo + 3
        && t.kind[lo] == kind::IDENT
        && t.flags[lo] & concorde_expand::tok::F_RAW == 0
        && t.aux[lo] == sym::S_CFG_ATTR
        && kind::is_open(t.kind[lo + 1])
    {
        let (a, b) = (lo + 2, hi - 1);
        let mut stack_parts = [(0usize, 0usize); 8];
        let mut n_stack = 0usize;
        let mut heap_parts: Vec<(usize, usize)> = Vec::new();
        let mut push_part = |p: (usize, usize)| {
            if n_stack < stack_parts.len() {
                stack_parts[n_stack] = p;
                n_stack += 1;
            } else {
                if heap_parts.is_empty() {
                    heap_parts.reserve(16);
                    heap_parts.extend_from_slice(&stack_parts);
                }
                heap_parts.push(p);
            }
        };
        let (mut start, mut i) = (a, a);
        while i < b {
            if kind::is_open(t.kind[i]) {
                i = group_end(&t.view(), i, b) + 1;
                continue;
            }
            if t.kind[i] == kind::PUNCT && t.aux[i] == b',' as u32 {
                if i > start {
                    push_part((start, i));
                }
                start = i + 1;
            }
            i += 1;
        }
        if start < b {
            push_part((start, b));
        }
        let parts: &[(usize, usize)] = if heap_parts.is_empty() { &stack_parts[..n_stack] } else { &heap_parts };
        if let Some(&(p0, p1)) = parts.first()
            && cx.eval(cfg, p0, p1).unwrap_or(false)
        {
            for &(x, y) in &parts[1..] {
                effective(ex, cx, cfg, x, y, out);
            }
        }
    } else if lo < hi {
        // `cfg(...)` sub-attributes emitted by `cfg_attr` were already evaluated and stripped in `Expander::scan_chunk`;
        // skip them here so `#[cfg_attr(all(), cfg(all()), repr(C))]` lowers to `#[repr(C)]`.
        if t.kind[lo] == kind::IDENT
            && t.flags[lo] & concorde_expand::tok::F_RAW == 0
            && t.aux[lo] == sym::S_CFG
            && lo + 1 < hi
            && kind::is_open(t.kind[lo + 1])
        {
            return;
        }
        out.push((lo, hi));
    }
}

/// Applies `cfg_attr` to one node of crate `c` (`head`, `tok_hi` read; `payload`, `tok_lo` rewritten).
#[inline(always)]
pub fn row(
    ex: &Expander,
    c: usize,
    head: u32,
    tok_hi: u32,
    payload: &mut u32,
    tok_lo: &mut u32,
    st: &mut CfgAttrStats,
) {
    if head & 0xFFFF != k::ATTR as u32 || *payload != sym::S_CFG_ATTR || (head >> 16) & 1 != 0 {
        return;
    }
    row_slow(ex, c, tok_hi, payload, tok_lo, st);
}

#[cold]
#[inline(never)]
fn row_slow(
    ex: &Expander,
    c: usize,
    tok_hi: u32,
    payload: &mut u32,
    tok_lo: &mut u32,
    st: &mut CfgAttrStats,
) {
    st.seen += 1;
    let cx = CfgCx { t: &ex.toks, src: &ex.src, syms: &ex.syms };
    let (lo, hi) = (*tok_lo as usize + 2, tok_hi as usize - 1);
    let mut list = vec![];
    effective(ex, &cx, &ex.crates[c].cfg, lo, hi, &mut list);
    let Some(&(a, b)) = list.first() else {
        *payload = NONE;
        st.dropped += 1;
        return;
    };
    let name_tok = if ex.toks.aux[a] == sym::KW_UNSAFE && b > a + 2 { a + 2 } else { a };
    *payload = ex.toks.aux[name_tok];
    *tok_lo = a as u32;
    // `tok_hi` stays (the closing `]` still ends the attribute: readers that skip attributes use it).
    st.applied += 1;
    st.extra += list.len() - 1;
}
