//! Extended unit tests for Track 3A module/iter/combinator desugaring (Milestone 34+).

use super::*;

#[test]
fn test_m34_try_fold_drain_zip_search_desugar() {
    let src = r#"
        use std::cmp::Ordering;
        fn demo(mut v: Vec<i64>, a: Option<i64>, b: Option<i64>) -> bool {
            let _tf: Option<i64> = v.iter().copied().try_fold(0i64, |acc, x| Some(acc + x));
            let _tfe: Result<(), &str> = v.iter().copied().try_for_each(|x| if x < 0 { Err("neg") } else { Ok(()) });
            let _z = a.zip(b);
            let _d: Vec<i64> = v.drain(1..3).collect();
            v.drain(0..1);
            let mut k = 0i64;
            v.resize_with(4, || { k += 1; k });
            v.dedup_by(|x, y| *x == *y);
            v.dedup_by_key(|x| *x / 2);
            let _bs = v.binary_search_by_key(&2i64, |x| *x);
            let _rc: Vec<usize> = v.rchunks(2).map(|c| c.len()).collect();
            let _sp: usize = v.split(|&x| x == 0).count();
            let o: Option<Option<i64>> = Some(Some(1));
            let _f = o.flatten().unwrap_or_default();
            a.is_some_and(|x| x > 0)
        }
    "#;
    let out = preprocess_source(src).expect("M34 desugar must succeed");
    assert!(out.contains("__eris_drain_range("), "expected drain lowering:\n{}", out);
    assert!(out.contains("split_at_mut("), "expected dedup_by split_at_mut lowering:\n{}", out);
    assert!(out.contains("Ordering::Less"), "expected binary_search Ordering lowering:\n{}", out);
    assert!(out.contains("enum Ordering"), "expected Ordering prelude auto-injected:\n{}", out);
    assert!(out.contains("is_err()"), "expected try_for_each Result short-circuit:\n{}", out);
    assert!(out.contains("is_none()"), "expected try_fold Option short-circuit:\n{}", out);
    assert!(!out.contains(".try_fold("), "try_fold must be fully desugared:\n{}", out);
    assert!(!out.contains(".resize_with("), "resize_with must be fully desugared:\n{}", out);
    assert!(!out.contains(".dedup_by_key("), "dedup_by_key must be fully desugared:\n{}", out);
    assert!(!out.contains(".binary_search_by_key("), "binary_search_by_key must be fully desugared:\n{}", out);
    assert!(!out.contains(".rchunks("), "rchunks must be fully desugared:\n{}", out);
    assert!(!out.contains(".is_some_and("), "is_some_and must be fully desugared:\n{}", out);
    assert!(!out.contains(".unwrap_or_default("), "unwrap_or_default must be fully desugared:\n{}", out);
}

#[test]
fn test_m36_sets_retain_slice_match_desugar() {
    let src = r#"
        use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
        fn demo(mut hm: HashMap<i64, i64>, mut bm: BTreeMap<i64, i64>, mut hs: HashSet<i64>, mut bs: BTreeSet<i64>, mut s: String) -> bool {
            hm.retain(|&k, v| { *v += 1; k > 0 });
            bm.retain(|&k, v| { *v += 1; k > 0 });
            hs.retain(|&x| x > 0);
            bs.retain(|&x| x > 0);
            let _u: BTreeSet<i64> = bs.union(&bs).copied().collect();
            let _hs2: HashSet<i64> = hs.intersection(&hs).copied().collect();
            let _mi: usize = s.as_str().match_indices("ab").count();
            let _dr: String = s.drain(0..1).collect();
            s.replace_range(0..1, "z");
            let arr = [1i64, 2, 3];
            let _sp = arr.strip_prefix(&[1]).map(|r| r.len()).unwrap_or(0);
            let _rs = arr.rsplit(|&x| x == 2).count();
            let _si = arr.split_inclusive(|&x| x == 2).count();
            let _mb: Option<i64> = arr.iter().copied().min_by(|a, b| a.cmp(b));
            arr.starts_with(&[1, 2])
        }
    "#;
    let out = preprocess_source(src).expect("M36 desugar must succeed");
    assert!(out.contains(".__eris_tombstone("), "expected HashMap/HashSet retain tombstone:\n{}", out);
    assert!(out.contains(".__eris_compact_slot("), "expected BTreeMap/BTreeSet retain compact:\n{}", out);
    assert!(out.contains(".__eris_cmp_at("), "expected BTreeSet sorted union merge:\n{}", out);
    assert!(out.contains(".__eris_drain_range("), "expected String::drain lowering:\n{}", out);
    assert!(out.contains(".__eris_replace_range("), "expected String::replace_range lowering:\n{}", out);
    assert!(out.contains("Ordering::Less"), "expected min_by cmp lowering:\n{}", out);
    assert!(!out.contains(".retain("), "retain must be fully desugared:\n{}", out);
    assert!(!out.contains(".union("), "union must be fully desugared:\n{}", out);
    assert!(!out.contains(".match_indices("), "match_indices must be fully desugared:\n{}", out);
    assert!(!out.contains(".replace_range("), "replace_range must be fully desugared:\n{}", out);
    assert!(!out.contains(".rsplit("), "slice rsplit must be fully desugared:\n{}", out);
    assert!(!out.contains(".split_inclusive("), "split_inclusive must be fully desugared:\n{}", out);
    assert!(!out.contains(".min_by("), "min_by must be fully desugared:\n{}", out);
}
