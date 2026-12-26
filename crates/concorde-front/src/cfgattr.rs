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
pub(crate) fn effective(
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

/// Whether an attribute name is purely a lint/doc/stability annotation that downstream codegen/layout stages ignore,
/// so a multi-attribute `#[cfg_attr(pred, a, b)]` prefers semantic attributes (`inline`, `cold`, `repr`,
/// `target_feature`, `lang`, `no_mangle`, `track_caller`, etc.) over it.
fn is_inert_attr_name(name: &[u8]) -> bool {
    matches!(
        name,
        b"allow"
            | b"warn"
            | b"deny"
            | b"forbid"
            | b"expect"
            | b"doc"
            | b"deprecated"
            | b"must_use"
            | b"stable"
            | b"unstable"
            | b"rustc_const_stable"
            | b"rustc_const_unstable"
            | b"cfg_trace"
    )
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
    if list.is_empty() {
        *payload = NONE;
        st.dropped += 1;
        return;
    }
    let name_tok_of = |a: usize, b: usize| -> usize {
        if ex.toks.aux[a] == sym::KW_UNSAFE && b > a + 2 { a + 2 } else { a }
    };
    let (a, name_tok) = if list.len() == 1 {
        let (a, b) = list[0];
        (a, name_tok_of(a, b))
    } else {
        // When a single `#[cfg_attr(pred, a, b, ...)]` expands to multiple attributes, only one `ATTR` node slot
        // exists in the merged arena; pick the first non-inert semantic attribute so `inline`/`inline(always)`/
        // `cold`/`repr`/`target_feature`/`lang`/`track_caller` are never dropped behind `allow`/`doc`/`must_use`.
        let mut chosen = None;
        for &(a, b) in &list {
            let nt = name_tok_of(a, b);
            if !is_inert_attr_name(ex.syms.text(&ex.src, ex.toks.aux[nt])) {
                chosen = Some((a, nt));
                break;
            }
        }
        chosen.unwrap_or_else(|| {
            let (a, b) = list[0];
            (a, name_tok_of(a, b))
        })
    };
    *payload = ex.toks.aux[name_tok];
    *tok_lo = a as u32;
    // `tok_hi` stays (the closing `]` still ends the attribute: readers that skip attributes use it).
    st.applied += 1;
    st.extra += list.len() - 1;
}

#[cfg(test)]
mod tests {
    use super::*;
    use concorde_expand::cfg::CfgSet;
    use concorde_expand::driver::{CrateInfo, ExpandInput, Expander};
    use concorde_expand::syntax_glue::Syn;
    use concorde_expand::tok::{Source, Symbols, Toks};
    use concorde_lex::cpu::CpuLexer;

    fn eval_cfg_attr_name(src_code: &str, cfgs: &[&str]) -> Option<String> {
        let bytes = src_code.as_bytes();
        let lex = CpuLexer::new(1).lex_blocking(bytes, &[0, bytes.len() as u32]).unwrap();
        let mut toks = Toks {
            kind: lex.kind().to_vec(),
            flags: lex.flags().to_vec(),
            lo: lex.lo().to_vec().into(),
            hi: lex.hi().to_vec().into(),
            aux: lex.aux().to_vec(),
            ctx: vec![0; lex.kind().len()],
        };
        let src = Source::new(bytes.to_vec());
        let syms = Symbols::new(lex.sym_lo().to_vec(), lex.sym_hi().to_vec());
        let mut syn = Syn::new(1).unwrap();
        let parsed = syn.parse(&toks, 0, toks.len(), &[0]).unwrap();
        toks.ctx.resize(toks.len(), 0);
        let ex = Expander::new(ExpandInput {
            toks,
            src,
            syms,
            arena: parsed.arena.into_arena(),
            crates: vec![CrateInfo {
                name: "t".into(),
                edition: 2021,
                root: 0,
                cfg: CfgSet::from_lines(cfgs.iter().copied()),
                env: vec![],
                deps: vec![],
            }],
        });
        let attr = (0..ex.arena.len()).find(|&i| ex.arena.kind(i) == k::ATTR).expect("ATTR node");
        let mut pl = ex.arena.payload[attr];
        let mut tlo = ex.arena.tok_lo[attr];
        let mut st = CfgAttrStats::default();
        row(&ex, 0, ex.arena.head[attr], ex.arena.tok_hi[attr], &mut pl, &mut tlo, &mut st);
        (pl != NONE).then(|| String::from_utf8_lossy(ex.syms.text(&ex.src, pl)).into_owned())
    }

    #[test]
    fn multi_attr_cfg_attr_prefers_semantic_attrs_over_inert_lints() {
        assert_eq!(
            eval_cfg_attr_name("#[cfg_attr(all(), allow(dead_code), inline(always))] fn f() {}", &[]).as_deref(),
            Some("inline"),
        );
        assert_eq!(
            eval_cfg_attr_name("#[cfg_attr(all(), doc = \"x\", repr(C))] struct S;", &[]).as_deref(),
            Some("repr"),
        );
        assert_eq!(
            eval_cfg_attr_name("#[cfg_attr(all(), inline(always), allow(dead_code))] fn f() {}", &[]).as_deref(),
            Some("inline"),
        );
        assert_eq!(
            eval_cfg_attr_name("#[cfg_attr(all(), allow(dead_code), doc = \"x\")] fn f() {}", &[]).as_deref(),
            Some("allow"),
        );
        assert_eq!(
            eval_cfg_attr_name(
                "#[cfg_attr(all(target_arch = \"aarch64\", target_feature = \"neon\"), inline(always))] fn f() {}",
                &["target_arch=aarch64", "target_feature=neon"],
            )
            .as_deref(),
            Some("inline"),
        );
        assert_eq!(
            eval_cfg_attr_name(
                "#[cfg_attr(all(target_arch = \"aarch64\", target_feature = \"neon\"), inline(always))] fn f() {}",
                &["target_arch=x86_64", "target_feature=sse2"],
            ),
            None,
        );
    }
}
