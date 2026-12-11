//! The header pass of the body resolver (`res_head_count`, `res_head_paths`) on a small crate: the first, tiny GPU run
//! of its kernels (GPU safety rule 0), equal to the twin (`twin::resolve_heads`), and its records are the full pass's
//! for the same nodes. The splice's `NOT_HEADER` flags are computed here the way `concorde-front`'s `splice/body.rs`
//! sets them. Run with `CONCORDE_GPU_MAX_MS=100 cargo test --release -p concorde-resolve --test heads -- --test-threads=1`.

mod common;
use common::tmp_dir;
use concorde_resolve::harness::{Corpus, Stack, write_crate};
use concorde_resolve::{resolve_headers, twin};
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

#[test]
fn header_pass_kernels_equal_the_twin_on_a_small_crate() {
    let src = format!(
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
    );
    let stack = Stack::new().unwrap();
    let dir = tmp_dir("heads");
    let corpus =
        Corpus::build_opts(&stack, vec![write_crate(&dir, "t", &[("lib.rs", &src)], 2021, &[])], true).unwrap();
    let r = resolve_headers(&stack.ctx, &corpus.input()).unwrap();
    let nodes = corpus.body_nodes();
    let input = corpus.input();
    let a = &corpus.parsed.ast;
    let (head, size) = (&a.head.as_slice()[..a.n_nodes], &a.size.as_slice()[..a.n_nodes]);
    let flags = not_header(head, &a.parent.as_slice()[..a.n_nodes], size, &nodes);
    let fbuf = stack.ctx.upload_slice(&flags).unwrap();
    let ta = twin::arena(&input.arena, input.hygiene);
    let g = r.resolve_body_heads(&stack.ctx, &input.arena, input.hygiene, &fbuf, &nodes).unwrap();
    let tw = twin::resolve_heads(&r, &ta, &flags, &nodes, 1);
    assert_eq!(g.off, tw.off);
    assert_eq!(g.recs, tw.recs);
    assert_eq!(g.status, tw.status);
    // The full pass gives the same records to those nodes; the header pass has the nested items' type paths.
    let full = r.resolve_bodies(&stack.ctx, &input.arena, input.hygiene, &nodes, false).unwrap();
    for rec in &g.recs {
        assert!(full.recs.contains(rec), "header record {rec:?} is not the full pass's");
    }
    let text = |n: u32| {
        let (lo, hi) = (a.tok_lo.as_slice()[n as usize] as usize, a.tok_hi.as_slice()[n as usize] as usize);
        (lo..hi).map(|t| corpus.parsed.tok_text(t)).collect::<Vec<_>>().join("")
    };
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
