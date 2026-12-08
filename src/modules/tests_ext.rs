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
