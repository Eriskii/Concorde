//! Binder signatures of fn pointer and trait object types (`binder.rs`, `shaders/binder.metal`): the walk on a tiny
//! crate against hand-written expectations, and on the std graph's headers (`--ignored`), each time with the kernel's
//! lists equal to the twin's (GPU safety rule 0). First runs: `CONCORDE_GPU_MAX_MS=100 cargo test --release -p
//! concorde-ty --test binder -- --test-threads=1`.

use concorde_resolve::harness::write_crate;
use concorde_ty::binder::{self, R, R_BOUND};
use concorde_ty::harness::World;

const SRC: &str = r#"
pub struct S<'a>(&'a ());
pub trait Tr<'a> {}
pub trait Fnish<A> { type Output; }
pub struct Bx<T: ?Sized>(*const T);
pub type A = fn(&'static u8);
pub type B = for<'a> fn(&'a u8);
pub type C = fn(&u8);
pub type D = for<'a, 'b> fn(&'a u8, &'b u8);
pub type E = for<'a, 'b> fn(&'b u8, &'a u8);
pub type F = for<'a> fn(fn(&'a u8) -> &'a u8);
pub type G = fn(for<'a> fn(&'a u8) -> &'a u8);
pub type H = for<'a> fn(&'a dyn Tr<'a>) -> S<'a>;
pub type I = for<'a> fn(&'a dyn Tr<'a>) -> S<'static>;
pub type J = fn(&u8) -> S;
pub type K = fn(&u8) -> S<'static>;
pub type L = Bx<dyn for<'a> Fnish<(&'static u8, &'a u8), Output = ()>>;
pub type M = Bx<dyn Fnish(&u8) -> &u8>;
pub type N = for<'a> fn(&'a u8, &'a u8) -> &'a u8;
pub type O = fn(S, &u16);
"#;

/// The signature of the alias `name`'s body (its holder W node), in the test crate.
fn sig_of(w: &World, l: &concorde_ty::Lowered, name: &str) -> Vec<u32> {
    let syms = w.corpus.symbols();
    let sym = *syms.get(name.as_bytes()).expect(name);
    let a = &w.corpus.parsed.ast;
    let (head, payload, size) = (a.head.as_slice(), a.payload.as_slice(), a.size.as_slice());
    let input = w.input();
    let sx = binder::ArenaSyntax::of(&input, l);
    for n in 0..a.n_nodes {
        if head[n] & 0xFFFF == concorde_syntax::ast::TYPE_ALIAS as u32 && payload[n] == sym {
            let (mut c, end) = (n as u32 + 1, n as u32 + size[n]);
            let mut body = u32::MAX;
            while c < end {
                let kd = (head[c as usize] & 0xFFFF) as u16;
                if (concorde_syntax::ast::TY_PATH..=concorde_syntax::ast::TY_TYPEOF).contains(&kd) {
                    body = c;
                }
                c += size[c as usize];
            }
            // An alias of `Bx<dyn ..>`: the trait object inside.
            if head[body as usize] & 0xFFFF == concorde_syntax::ast::TY_PATH as u32 {
                let mut x = body;
                while head[x as usize] & 0xFFFF != concorde_syntax::ast::TY_DYN as u32 {
                    x += 1;
                }
                body = x;
            }
            return binder::signature(&sx, body).0;
        }
    }
    panic!("no alias {name}");
}

/// Every holder W node's list from the GPU (`wleaf[w].w`, `binder.metal`) against the twin's (`binder::twin`).
fn gpu_equals_twin(w: &World, l: &concorde_ty::Lowered) -> usize {
    let input = w.input();
    let (sigs, _, holders) = binder::twin(&input, l);
    let want: std::collections::HashMap<u32, Vec<u32>> = sigs.into_iter().collect();
    let view = l.interner.view();
    let (wrec, winfo, wleaf) = (l.wrec.as_slice(), l.winfo.as_slice(), l.wleaf.as_slice());
    let mut bad = vec![];
    for i in 0..l.cw.as_slice()[0] as usize {
        let id = wleaf[i][3];
        let holder = binder::is_holder(wrec[i][3], winfo[i][2]);
        let got: Vec<u32> = if holder && id != 0 { view.list(id).to_vec() } else { vec![] };
        let w_ = want.get(&(i as u32)).cloned().unwrap_or_default();
        if got != w_ || (!holder && id != 0) {
            bad.push(format!("W {i} (node {}): gpu {got:x?} twin {w_:x?}", wrec[i][0]));
        }
    }
    assert!(bad.is_empty(), "{} of {holders} holders differ:\n{}", bad.len(), bad[..bad.len().min(20)].join("\n"));
    holders
}

#[test]
fn signatures_of_a_tiny_crate() {
    let dir = std::path::PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("concorde-ty-binder");
    let w = World::new(vec![write_crate(&dir, "binder", &[("lib.rs", SRC)], 2021, &[])]).unwrap();
    let l = w.lower().unwrap();
    let e = |len: u32, var: u32| len << 8 | var;
    let want: &[(&str, Vec<u32>)] = &[
        ("A", vec![]),
        ("B", vec![e(2, 0), 0, R]),
        ("C", vec![e(2, 0), 0, R]),
        ("D", vec![e(2, 0), 0, R, e(2, 1), 1, R]),
        ("E", vec![e(2, 0), 0, R, e(2, 1), 1, R]),
        ("F", vec![e(3, 0), 0, 0, R, e(3, 0), 0, 1, R]),
        ("G", vec![]),
        ("H", vec![e(3, 0), 0, 0, R, e(3, 0), 0, 0, R_BOUND, e(2, 0), 0, R, e(2, 0), 1, R]),
        ("I", vec![e(3, 0), 0, 0, R, e(3, 0), 0, 0, R_BOUND, e(2, 0), 0, R]),
        ("J", vec![e(2, 0), 0, R, e(2, 0), 1, R]),
        ("K", vec![e(2, 0), 0, R]),
        ("L", vec![e(3, 0), 0, 1, R]),
        ("M", vec![e(3, 0), 0, 0, R, e(2, 0), 1, R]),
        ("N", vec![e(2, 0), 0, R, e(2, 0), 1, R, e(2, 0), 2, R]),
        ("O", vec![e(2, 0), 0, R, e(2, 1), 1, R]),
    ];
    let mut bad = vec![];
    for (name, sig) in want {
        let got = sig_of(&w, &l, name);
        if &got != sig {
            bad.push(format!("{name}: got {got:x?}, want {sig:x?}"));
        }
    }
    assert!(bad.is_empty(), "{}", bad.join("\n"));
    let holders = gpu_equals_twin(&w, &l);
    assert!(holders >= want.len());
}

#[test]
#[ignore]
fn std_graph_statistics() {
    let w = World::std_all().unwrap();
    let l = w.lower().unwrap();
    let input = w.input();
    let (sigs, most, holders) = binder::twin(&input, &l);
    let over = sigs.iter().filter(|s| s.1 == [binder::OVERFLOW]).count();
    let words = sigs.iter().map(|s| s.1.len()).max().unwrap_or(0);
    eprintln!(
        "{holders} holder W nodes, {} with bound regions, {over} overflowing, longest {words} words, most steps {} (out {})",
        sigs.len(),
        most.steps,
        most.out
    );
    assert_eq!(over, 0);
    assert!(!most.out);
    gpu_equals_twin(&w, &l);
}
