//! The header pass of the body resolver (`res_head_count`, `res_head_paths`) on a small crate: the first, tiny GPU run
//! of its kernels (GPU safety rule 0), equal to the twin (`twin::resolve_heads`), and its records are the full pass's
//! for the same nodes. The splice's `NOT_HEADER` flags are computed here the way `concorde-front`'s `splice/body.rs`
//! sets them. Run with `CONCORDE_GPU_MAX_MS=100 cargo test --release -p concorde-resolve --test heads -- --test-threads=1`.

mod common;
use common::{corpus, node_text};
use concorde_resolve::bodies::BodyRes;
use concorde_resolve::harness::{Corpus, Stack};
use concorde_resolve::{resolve_headers, resolve_headers_begin, twin};
use concorde_syntax::ast as k;

const PRELUDE: &str = "pub mod m { pub fn free() {} }";

fn is_item(x: u16) -> bool {
    ((k::MOD..=k::MACRO2).contains(&x) && x != k::FILE) || x == k::MACRO_CALL
}

/// `NOT_HEADER` (bit 0) on every body node whose subtree holds no item; item header nodes are never flagged.
fn not_header(head: &[u32], parent: &[u32], size: &[u32], leaves: &[u32]) -> Vec<u32> {
    let n = head.len();
    let mut has_item = vec![false; n];
    for i in (0..n).rev() {
        has_item[i] |= is_item(k::kind_of(head[i]));
        if has_item[i] && parent[i] != u32::MAX {
            has_item[parent[i] as usize] = true;
        }
    }
    let mut flags = vec![0u32; n];
    fn mark(i: usize, in_body: bool, head: &[u32], size: &[u32], has: &[bool], flags: &mut [u32]) {
        let x = k::kind_of(head[i]);
        let end = i + size[i] as usize;
        let body = if is_item(x) {
            false
        } else if x == k::FN_BODY || x == k::CONST_INIT {
            true
        } else {
            if in_body && !has[i] {
                flags[i] = 1;
            }
            in_body
        };
        let mut c = i + 1;
        while c < end {
            mark(c, body, head, size, has, flags);
            c += size[c].max(1) as usize;
        }
    }
    for &b in leaves {
        mark(b as usize, false, head, size, &has_item, &mut flags);
    }
    flags
}

fn small_crate_src() -> String {
    format!(
        "{PRELUDE} pub struct Spec; pub mod u {{ pub trait W {{}} }}
        fn f(x: u8) -> u8 {{
            use crate::u::W;
            let y = x;
            trait Spec {{ fn s(&self); }}
            struct Local(u8);
            impl Spec for Local {{ fn s(&self) {{ struct Deep(Local); }} }}
            fn g<T: W>(l: Local, t: T) -> Local {{ l }}
            {{ struct Inner; impl W for Inner {{}} }}
            y
        }}
        fn h() {{ let z: Spec = Spec; }}"
    )
}

/// What `concorde-front`'s splice bounds the header pass's records by (`Merged::head_cap`): the type paths and trait
/// bounds under a leaf that are not flagged.
fn head_cap(head: &[u32], size: &[u32], flags: &[u32], leaves: &[u32]) -> usize {
    let mut under = vec![false; head.len()];
    for &b in leaves {
        under[b as usize + 1..(b + size[b as usize]) as usize].fill(true);
    }
    (0..head.len())
        .filter(|&i| under[i] && flags[i] & 1 == 0 && matches!(k::kind_of(head[i]), k::TY_PATH | k::TRAIT_BOUND))
        .count()
}

/// The header pass over the bodies of a crate of source `src`: its kernels' records, which equal the twin's (GPU safety
/// rule 0) and the full pass's on the same nodes (the header pass has the nested items' type paths); with the corpus
/// and the body leaves.
fn header_pass(src: &str) -> (Corpus, Vec<u32>, BodyRes) {
    let stack = Stack::new().unwrap();
    let corpus = corpus(&stack, src, true);
    let r = resolve_headers(&stack.ctx, &corpus.input()).unwrap();
    let nodes = corpus.body_nodes();
    let g = {
        let input = corpus.input();
        let a = &corpus.parsed.ast;
        let (head, size) = (&a.head.as_slice()[..a.n_nodes], &a.size.as_slice()[..a.n_nodes]);
        let flags = not_header(head, &a.parent.as_slice()[..a.n_nodes], size, &nodes);
        let fbuf = stack.ctx.upload_slice(&flags).unwrap();
        let g = r.resolve_body_heads(&stack.ctx, &input.arena, input.hygiene, &fbuf, &nodes).unwrap();
        let tw = twin::resolve_heads(&r, &twin::arena(&input.arena, input.hygiene), &flags, &nodes, 1);
        assert_eq!(g.off, tw.off);
        assert_eq!(g.recs, tw.recs);
        assert_eq!(g.status, tw.status);
        let full = r.resolve_bodies(&stack.ctx, &input.arena, input.hygiene, &nodes, false).unwrap();
        for rec in &g.recs {
            assert!(full.recs.contains(rec), "header record {rec:?} is not the full pass's");
        }
        g
    };
    (corpus, nodes, g)
}

#[test]
fn header_pass_kernels_equal_the_twin_on_a_small_crate() {
    let src = small_crate_src();
    let (corpus, nodes, g) = header_pass(&src);
    let text = |n: u32| node_text(&corpus, n);
    let mut got: Vec<String> = g.recs.iter().map(|r| text(r[0])).collect();
    got.sort();
    // `Spec`, `Local` (impl header), `Local` (Deep's field, inside a nested body: its own leaf), `W` (bound), `Local`
    // x2 (g's signature), `T`, `W` (impl in the inner block), `Inner`, `u8` (Local's field). Not `z: Spec` (a local's
    // type, in an item-free subtree).
    eprintln!("header records: {got:?}");
    assert_eq!(got.iter().filter(|t| *t == "Local").count(), 4);
    assert!(got.contains(&"Inner".to_string()) && got.contains(&"T".to_string()));
    assert!(!g.recs.iter().any(|r| text(r[0]) == "Spec" && r[0] > nodes[nodes.len() - 1]), "h's local type");
}

/// A module declared in a body (syn's `custom_keyword!` in thiserror's `mod kw` inside a fn): the headers of its items
/// resolve in it, not in the blocks around it; kernels equal the twin, records equal the full pass's (the first, tiny
/// GPU run of the changed kernel, GPU safety rule 0).
#[test]
fn header_pass_in_a_module_declared_in_a_body() {
    let src = format!(
        "{PRELUDE} pub struct Tp; fn f() {{
            struct Outer;
            mod kw {{
                pub struct Tp(pub u8);
                pub fn mk(x: Tp) -> self::Tp {{ x }}
                pub fn bad() -> Outer {{ loop {{}} }}
                pub mod deeper {{ pub fn up() -> super::Tp {{ loop {{}} }} }}
                const _: () = {{ impl Tp {{ pub fn get(&self) -> Tp {{ Tp(self.0) }} }} }};
            }}
            fn g() -> Tp {{ Tp }}
        }}"
    );
    let (corpus, _, g) = header_pass(&src);
    let text = |n: u32| node_text(&corpus, n);
    // The struct `kw::Tp` and the crate root's `Tp` are told apart by their defs' nodes: the module's is later.
    let tp_kw = g.recs.iter().filter(|r| text(r[0]) == "self::Tp").map(|r| r[1]).next().expect("self::Tp");
    let got: Vec<(String, bool)> = g
        .recs
        .iter()
        .filter(|r| ["Tp", "self::Tp", "super::Tp", "Outer"].contains(&text(r[0]).as_str()))
        .map(|r| (text(r[0]), r[1] == tp_kw))
        .collect();
    eprintln!("header records: {got:?}");
    let want = [
        ("Tp", true),
        ("self::Tp", true),
        ("Outer", false),
        ("super::Tp", true),
        ("Tp", false),
        ("Tp", true),
        ("Tp", true),
    ];
    let want: Vec<(String, bool)> = want.iter().map(|(a, b)| (a.to_string(), *b)).collect();
    assert_eq!(got, want);
    let outer = g.recs.iter().find(|r| text(r[0]) == "Outer").unwrap();
    assert!(outer[1] == 0 || concorde_resolve::consts::res::class(outer[1]) == concorde_resolve::consts::res::ERR);
}

/// The header pass in one command buffer committed right behind the resolver's first (`body_heads_begin`, as
/// `concorde-front`'s chain does) gives the records, status words and merged header path table of the two-buffer pass
/// after a finished resolution.
#[test]
fn the_chained_header_pass_equals_the_two_buffer_one() {
    let src = small_crate_src();
    let stack = Stack::new().unwrap();
    let corpus = corpus(&stack, &src, true);
    let nodes = corpus.body_nodes();
    let input = corpus.input();
    let a = &corpus.parsed.ast;
    let (head, size) = (&a.head.as_slice()[..a.n_nodes], &a.size.as_slice()[..a.n_nodes]);
    let flags = not_header(head, &a.parent.as_slice()[..a.n_nodes], size, &nodes);
    let cap = head_cap(head, size, &flags, &nodes);
    let fbuf = stack.ctx.upload_slice(&flags).unwrap();

    let (r1, begun) = resolve_headers_begin(&stack.ctx, &input).unwrap();
    let hb = r1.body_heads_begin(&stack.ctx, &input.arena, input.hygiene, &fbuf, &nodes, cap).unwrap();
    let (r1, valid) = begun.finish(&stack.ctx, &input, r1).unwrap();
    assert!(valid, "the small crate needs one resolver command buffer");
    let g1 = hb.finish(&r1, &input.arena, input.hygiene, &fbuf).unwrap();

    let r2 = resolve_headers(&stack.ctx, &input).unwrap();
    let g2 = r2.resolve_body_heads(&stack.ctx, &input.arena, input.hygiene, &fbuf, &nodes).unwrap();
    assert!(!g2.recs.is_empty() && g2.recs.len() <= cap, "{} records, bound {cap}", g2.recs.len());
    assert_eq!(g1.off, g2.off);
    assert_eq!(g1.recs, g2.recs);
    assert_eq!(g1.status, g2.status);
    let np = r2.n(concorde_resolve::consts::slot::PATHS);
    assert_eq!(r1.n(concorde_resolve::consts::slot::PATHS), np);
    assert_eq!(r1.pres.as_slice()[..np], r2.pres.as_slice()[..np]);
    assert_eq!(r1.pflags.as_slice()[..np], r2.pflags.as_slice()[..np]);
    // A bound of exactly the record count is enough.
    let (r3, begun) = resolve_headers_begin(&stack.ctx, &input).unwrap();
    let hb = r3.body_heads_begin(&stack.ctx, &input.arena, input.hygiene, &fbuf, &nodes, g2.recs.len()).unwrap();
    let (r3, valid) = begun.finish(&stack.ctx, &input, r3).unwrap();
    assert!(valid);
    assert_eq!(hb.finish(&r3, &input.arena, input.hygiene, &fbuf).unwrap().recs, g2.recs);
}

/// Unresolved and cyclic imports finish in CB #1 via inline `res_pend_collect` + `res_import_final`, keeping the
/// speculative chain valid (`valid == true`) and producing bit-exact header tables compared to two-buffer GPU and
/// CPU-twin `resolve_body_heads_cpu`.
#[test]
fn chained_inline_lenient_pass_keeps_chain_valid_with_unresolved_and_cyclic_imports() {
    let src = format!(
        "{}
        use nonexistent_mod::Missing;
        mod cyc_a {{ pub use super::cyc_b::LoopItem; }}
        mod cyc_b {{ pub use super::cyc_a::LoopItem; }}
        use cyc_a::LoopItem;",
        small_crate_src()
    );
    let stack = Stack::new().unwrap();
    let corpus = corpus(&stack, &src, true);
    let nodes = corpus.body_nodes();
    let input = corpus.input();
    let a = &corpus.parsed.ast;
    let (head, size) = (&a.head.as_slice()[..a.n_nodes], &a.size.as_slice()[..a.n_nodes]);
    let flags = not_header(head, &a.parent.as_slice()[..a.n_nodes], size, &nodes);
    let cap = head_cap(head, size, &flags, &nodes);
    let fbuf = stack.ctx.upload_slice(&flags).unwrap();

    let (r1, begun) = resolve_headers_begin(&stack.ctx, &input).unwrap();
    let hb = r1.body_heads_begin(&stack.ctx, &input.arena, input.hygiene, &fbuf, &nodes, cap).unwrap();
    let (r1, valid) = begun.finish(&stack.ctx, &input, r1).unwrap();
    assert!(valid, "inline res_pend_collect + res_import_final must keep chain valid on <=1024 cyclic/unresolved imports");
    let g1 = hb.finish(&r1, &input.arena, input.hygiene, &fbuf).unwrap();

    let r2 = resolve_headers(&stack.ctx, &input).unwrap();
    let g2 = r2.resolve_body_heads(&stack.ctx, &input.arena, input.hygiene, &fbuf, &nodes).unwrap();
    assert_eq!(g1.off, g2.off);
    assert_eq!(g1.recs, g2.recs);
    assert_eq!(g1.status, g2.status);
    let np = r2.n(concorde_resolve::consts::slot::PATHS);
    assert_eq!(r1.pres.as_slice()[..np], r2.pres.as_slice()[..np]);
    assert_eq!(r1.pflags.as_slice()[..np], r2.pflags.as_slice()[..np]);

    // CPU-twin header pass (`resolve_body_heads_cpu`) must match GPU `resolve_body_heads` bit-for-bit.
    let r3 = resolve_headers(&stack.ctx, &input).unwrap();
    r3.resolve_body_heads_cpu(&input.arena, input.hygiene, &fbuf, &nodes, 2).unwrap();
    assert_eq!(r3.pres.as_slice()[..np], r2.pres.as_slice()[..np]);
    assert_eq!(r3.pflags.as_slice()[..np], r2.pflags.as_slice()[..np]);
}
