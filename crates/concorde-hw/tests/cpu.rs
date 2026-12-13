//! The CPU probes' kernels against their scalar twins: NEON classification, scans and newlines; streaming SVE's scan
//! and loads; the three closures on random graphs.

use concorde_hw::cfg::{Bits, Cfg, closure_scc, closure_squarings, closure_walks, squarings_for};
use concorde_hw::util::Rng;
use concorde_hw::{neon, sme};

fn bytes(rng: &mut Rng, n: usize) -> Vec<u8> {
    let alphabet = b"ab_Z09 \t\n\"'/*\\{}()\x80\xff";
    (0..n).map(|_| alphabet[rng.below(alphabet.len() as u64) as usize]).collect()
}

#[test]
fn neon_equals_scalar() {
    let mut rng = Rng(1);
    let t = neon::class_table();
    for n in [0usize, 1, 15, 16, 17, 63, 64, 65, 1000, 4096] {
        let s = bytes(&mut rng, n);
        let (mut a, mut b) = (vec![0u8; n], vec![0u8; n]);
        neon::classify_scalar(&s, &mut a, &t);
        neon::classify_neon(&s, &mut b, &t);
        assert_eq!(a, b, "classify {n}");
        let (mut ma, mut mb) = (vec![0u64; n / 32 + 2], vec![0u64; n / 32 + 2]);
        neon::class_masks_scalar(&s, &mut ma);
        neon::class_masks_neon(&s, &mut mb);
        assert_eq!(ma, mb, "masks {n}");
        for (x, y) in [(b'"', b'\\'), (b'/', b'*'), (1, 2)] {
            let want = neon::find2_scalar(&s, x, y);
            assert_eq!(neon::find2_neon(&s, x, y), want);
            assert_eq!(neon::find2_neon64(&s, x, y), want);
        }
        assert_eq!(neon::count_newlines_neon(&s), neon::count_newlines_scalar(&s));
        let (mut la, mut lb) = (vec![], vec![]);
        neon::newlines_swar(&s, 7, &mut la);
        neon::newlines_neon(&s, 7, &mut lb);
        assert_eq!(la, lb, "newlines {n}");
    }
}

#[test]
fn streaming_equals_scalar() {
    let mut rng = Rng(2);
    for n in [64usize, 128, 1024, 4096] {
        let s = bytes(&mut rng, n);
        for (x, y) in [(b'"', b'\\'), (b'/', b'*'), (1, 2)] {
            assert_eq!(sme::ssve_find2(&s, x, y), neon::find2_scalar(&s, x, y), "ssve find2 {n}");
        }
    }
    let buf: Vec<u8> = (0..8192).map(|_| rng.next_u64() as u8).collect();
    assert_eq!(sme::ssve_load(&buf, 1), sme::xor64(&buf));
}

#[test]
fn closures_agree() {
    let mut rng = Rng(3);
    for n in [1usize, 2, 5, 31, 64, 65, 130, 300] {
        let mut g = Cfg { n, succ: vec![vec![]; n] };
        for i in 0..n {
            for _ in 0..rng.below(3) {
                let t = if rng.below(3) == 0 { rng.below(n as u64) as u32 } else { ((i + 1) % n) as u32 };
                g.succ[i].push(t);
            }
            g.succ[i].sort_unstable();
            g.succ[i].dedup();
        }
        let a = closure_walks(&g);
        let b = closure_scc(&g);
        let c = closure_squarings(&g, squarings_for(n));
        assert_eq!(a, b, "walks against components, n={n}");
        assert_eq!(a, c, "walks against squarings, n={n}");
        assert!((0..n).all(|i| a.get(i, i)));
        let _ = Bits::reflexive(&g);
    }
}

#[test]
fn sme_boolean_product_equals_twin() {
    let mut rng = Rng(8);
    for n in [1usize, 16, 31, 32, 33, 64, 100, 129, 257] {
        let mut g = Cfg { n, succ: vec![vec![]; n] };
        for i in 0..n {
            for _ in 0..rng.below(4) {
                g.succ[i].push(rng.below(n as u64) as u32);
            }
            g.succ[i].sort_unstable();
            g.succ[i].dedup();
        }
        let r = Bits::reflexive(&g);
        let p = concorde_hw::bitmat::product(
            &concorde_hw::bitmat::Panels::of(&r),
            &concorde_hw::bitmat::Panels::of(&concorde_hw::bitmat::transpose(&r)),
        );
        assert_eq!(p, r.square(), "one product, n={n}");
        let k = squarings_for(n);
        assert_eq!(concorde_hw::bitmat::squarings(&r, k), closure_scc(&g), "closure, n={n}");
    }
}
