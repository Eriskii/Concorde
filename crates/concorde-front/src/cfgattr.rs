//! `cfg_attr` on the merged arena: an `ATTR` node `#[cfg_attr(pred, a, b)]` whose predicate holds becomes the
//! attribute `a` in place (payload = its name, `tok_lo` = its first token), so `repr`, `target_feature`, `lang` and the
//! other `rustc_*` attributes the later stages look for show up as `ATTR` nodes. A false predicate leaves a nameless
//! attribute (`payload == NONE`). The second and later attributes of one `cfg_attr` have no node to live in (the
//! crates are contiguous ranges and nodes cannot be inserted here), they are counted in `CfgAttrStats::extra`.

use crate::splice::{Cols, Merged};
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
    if hi > lo + 3 && t.kind[lo] == kind::IDENT && t.aux[lo] == sym::S_CFG_ATTR {
        let (a, b) = (lo + 2, hi - 1);
        let mut parts = vec![];
        let (mut start, mut i) = (a, a);
        while i < b {
            if kind::is_open(t.kind[i]) {
                i = group_end(&t.view(), i, b) + 1;
                continue;
            }
            if t.kind[i] == kind::PUNCT && t.aux[i] == b',' as u32 {
                parts.push((start, i));
                start = i + 1;
            }
            i += 1;
        }
        if start < b {
            parts.push((start, b));
        }
        if let Some(&(p0, p1)) = parts.first()
            && cx.eval(cfg, p0, p1).unwrap_or(false)
        {
            for &(x, y) in &parts[1..] {
                effective(ex, cx, cfg, x, y, out);
            }
        }
    } else if lo < hi {
        out.push((lo, hi));
    }
}

pub fn apply(ex: &Expander, m: &Merged, cols: &mut Cols) -> CfgAttrStats {
    let (head, tok_hi) = (cols.head.as_slice(), cols.tok_hi.as_slice());
    let (payload, tok_lo) = (cols.payload.as_mut_slice(), cols.tok_lo.as_mut_slice());
    let mut st = CfgAttrStats::default();
    let cx = CfgCx { t: &ex.toks, src: &ex.src, syms: &ex.syms };
    let mut c = 0;
    for i in 0..m.n {
        if head[i] & 0xFFFF != k::ATTR as u32 || payload[i] != sym::S_CFG_ATTR || (head[i] >> 16) & 1 != 0 {
            continue;
        }
        while c + 1 < m.range.len() && i as u32 >= m.range[c].1 {
            c += 1;
        }
        st.seen += 1;
        let (lo, hi) = (tok_lo[i] as usize + 2, tok_hi[i] as usize - 1);
        let mut list = vec![];
        effective(ex, &cx, &ex.crates[c].cfg, lo, hi, &mut list);
        let Some(&(a, b)) = list.first() else {
            payload[i] = NONE;
            st.dropped += 1;
            continue;
        };
        let name_tok = if ex.toks.aux[a] == sym::KW_UNSAFE && b > a + 2 { a + 2 } else { a };
        payload[i] = ex.toks.aux[name_tok];
        tok_lo[i] = a as u32;
        // `tok_hi` stays (the closing `]` still ends the attribute: readers that skip attributes use it).
        st.applied += 1;
        st.extra += list.len() - 1;
    }
    st
}
