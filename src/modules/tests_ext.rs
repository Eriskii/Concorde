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

#[test]
fn test_m38_let_else_generators_slices_desugar() {
    let src = r#"
        use std::collections::{BinaryHeap, VecDeque};
        use std::iter::{empty, from_fn, once, repeat, successors};
        fn demo(mut dq: VecDeque<i64>, s: &str) -> i64 {
            let Some(i) = s.find(|c| c == ':') else { return -1; };
            let mut a = [0i64; 3];
            a.copy_from_slice(&[1i64, 2, 3]);
            let parts = ["a", "b"];
            let _j = parts.join(",");
            let _c = parts.concat();
            let _pp = a.partition_point(|&x| x < 2);
            let Some((h, _t)) = a.split_first() else { return 0; };
            let _rn = s.replacen("a", "b", 1);
            let _st: Vec<&str> = s.split_terminator(',').collect();
            let _g1: Vec<i64> = once(1i64).chain(empty::<i64>()).collect();
            let _g2: Vec<i64> = repeat(2i64).take(3).collect();
            let _g3: Vec<i64> = successors(Some(1i64), |&n| if n < 4 { Some(n + 1) } else { None }).collect();
            let mut k = 0i64;
            let _g4: Vec<i64> = from_fn(|| { k += 1; if k <= 2 { Some(k) } else { None } }).collect();
            dq.retain(|&x| x > 0);
            let _bh: BinaryHeap<i64> = dq.iter().copied().collect();
            (i as i64) + *h
        }
    "#;
    let out = preprocess_source(src).expect("M38 desugar must succeed");
    assert!(out.contains("match"), "expected let-else match lowering:\n{}", out);
    assert!(out.contains("as_mut_slice("), "expected copy_from_slice mut check:\n{}", out);
    assert!(out.contains(".__eris_copy_slot("), "expected VecDeque::retain compaction:\n{}", out);
    assert!(out.contains("into_sorted_vec"), "expected BinaryHeap prelude:\n{}", out);
    assert!(!out.contains(".copy_from_slice("), "copy_from_slice must be desugared:\n{}", out);
    assert!(!out.contains(".partition_point("), "partition_point must be desugared:\n{}", out);
    assert!(!out.contains(".split_first("), "split_first must be desugared:\n{}", out);
    assert!(!out.contains(".replacen("), "replacen must be desugared:\n{}", out);
    assert!(!out.contains(".split_terminator("), "split_terminator must be desugared:\n{}", out);
    assert!(!out.contains("__eris_iter_once"), "iter::once must be desugared:\n{}", out);
    assert!(!out.contains("__eris_iter_repeat"), "iter::repeat must be desugared:\n{}", out);
    assert!(!out.contains("__eris_iter_empty"), "iter::empty must be desugared:\n{}", out);
    assert!(!out.contains("__eris_iter_successors"), "iter::successors must be desugared:\n{}", out);
    assert!(!out.contains("__eris_iter_from_fn"), "iter::from_fn must be desugared:\n{}", out);
}

#[test]
fn test_m40_derive_clone_float_transpose_mem_and_str_desugar() {
    let src = r#"
        use std::f64::consts::{PI, TAU, E};
        use std::mem::{take, drop};
        #[derive(Clone, Default)]
        struct BoxedCfg { label: String, vals: Vec<i64>, note: Option<String> }
        #[derive(Clone)]
        enum Token { End = 9, Num(i64), Text(String) }
        fn demo(mut cfg: BoxedCfg, mut v: Vec<i64>, s: &str, x: f64) -> bool {
            let c2 = cfg.clone();
            let t = Token::Text(String::from("hi"));
            let _t2 = t.clone();
            let _old = take(&mut cfg);
            drop(c2);
            let _ang = PI.to_degrees() + TAU.to_radians() + E.fract() + x.powi(-2) + x.copysign(-1.0);
            let _ord = x.total_cmp(&1.0);
            let or: Option<Result<i64, i64>> = Some(Ok(7));
            let _tr = or.transpose();
            let ro: Result<Option<i64>, i64> = Ok(Some(9));
            let _tr2 = ro.transpose();
            let _f = v.first();
            let _l = v.last();
            let _fm = v.first_mut();
            let _lm = v.last_mut();
            let _sfm = v.split_first_mut();
            let _slm = v.split_last_mut();
            v.retain_mut(|e| { *e += 1; *e > 0 });
            let _sp = s.strip_prefix('a');
            let _ss = s.strip_suffix('z');
            let _si: Vec<&str> = s.split_inclusive(',').collect();
            let _aw: Vec<&str> = s.split_ascii_whitespace().collect();
            s.is_char_boundary(0) && x.is_finite()
        }
    "#;
    let out = preprocess_source(src).expect("M40 desugar must succeed");
    assert!(out.contains("impl BoxedCfg"), "expected synthesized BoxedCfg clone/default impl:\n{}", out);
    assert!(out.contains("impl Token"), "expected synthesized Token clone impl:\n{}", out);
    assert!(out.contains("__eris_mem_replace("), "expected std::mem::take -> __eris_mem_replace:\n{}", out);
    assert!(out.contains("__eris_drop_"), "expected std::mem::drop move binding:\n{}", out);
    assert!(out.contains("3.14159265358979323846"), "expected std::f64::consts::PI literal:\n{}", out);
    assert!(out.contains("enum Ordering"), "expected total_cmp to inject Ordering:\n{}", out);
    assert!(out.contains("split_at_mut("), "expected split_first_mut/split_last_mut lowering:\n{}", out);
    assert!(!out.contains(".transpose("), "transpose must be fully desugared:\n{}", out);
    assert!(!out.contains(".total_cmp("), "total_cmp must be fully desugared:\n{}", out);
    assert!(!out.contains(".powi("), "powi must be fully desugared:\n{}", out);
    assert!(!out.contains(".first_mut("), "first_mut must be fully desugared:\n{}", out);
    assert!(!out.contains(".split_last_mut("), "split_last_mut must be fully desugared:\n{}", out);
    assert!(!out.contains(".retain_mut("), "retain_mut must be fully desugared:\n{}", out);
    assert!(!out.contains(".is_char_boundary("), "is_char_boundary must be fully desugared:\n{}", out);
    assert!(!out.contains(".split_inclusive("), "str split_inclusive must be fully desugared:\n{}", out);
    assert!(!out.contains(".split_ascii_whitespace("), "split_ascii_whitespace must be fully desugared:\n{}", out);
}

#[test]
fn test_m42_derive_ord_transcendental_math_inspect_slice_and_iter_desugar() {
    let src = r#"
        use std::cmp::{min_by, max_by_key};
        use std::collections::{BTreeMap, HashMap};
        use std::iter::repeat_n;
        #[derive(PartialEq, Eq, PartialOrd, Ord, Clone)]
        struct Item { prio: i64, name: String }
        #[derive(PartialEq, Eq, PartialOrd, Ord, Copy, Clone)]
        enum Grade { A = 10, B = 2 }
        fn demo(mut items: Vec<Item>, mut nums: Vec<i64>, x: f64) -> i64 {
            items.sort();
            let _ord = Grade::A.cmp(&Grade::B);
            let _y = x.sin() + x.cos() + x.exp() + x.ln() + x.powf(2.5) + x.atan2(1.0) + x.hypot(2.0) + x.tanh();
            let o: Option<i64> = Some(5);
            let _o2 = o.inspect(|v| { let _ = *v; }).xor(None);
            let r: Result<&i64, i64> = Ok(&nums[0]);
            let _r2 = r.copied().inspect_err(|e| { let _ = *e; });
            let _mn = min_by(1i64, 2i64, |a, b| a.cmp(b));
            let _mx = max_by_key(1i64, 2i64, |v| -*v);
            let _g = nums.get(0);
            let _gr = nums.get(0..1);
            let _gm = nums.get_mut(0);
            let _sp = nums.split_at_checked(1);
            let _sb = nums.is_sorted_by(|a, b| a <= b);
            let _sk = nums.is_sorted_by_key(|v| *v);
            let _pf = nums.pop_if(|v| *v > 0);
            let _mw: Vec<i64> = nums.iter().copied().map_while(|v| if v > 0 { Some(v) } else { None }).collect();
            let _rn: i64 = repeat_n(3i64, 4).sum();
            let _cy: i64 = (0i64..3).cycle().take(5).sum();
            let bm: BTreeMap<i64, i64> = BTreeMap::new();
            let _bk: Vec<i64> = bm.into_keys().collect();
            let hm: HashMap<i64, i64> = HashMap::new();
            let _hv: i64 = hm.into_values().sum();
            _rn + _cy + _hv
        }
    "#;
    let out = preprocess_source(src).expect("M42 desugar must succeed");
    assert!(out.contains("impl Item"), "expected synthesized Item Ord impl:\n{}", out);
    assert!(out.contains("impl Grade"), "expected synthesized Grade Ord impl:\n{}", out);
    assert!(out.contains("__eris_f64_sin("), "expected transcendental sin helper:\n{}", out);
    assert!(out.contains("__eris_f64_tanh("), "expected transcendental tanh helper:\n{}", out);
    assert!(out.contains("enum Ordering"), "expected Ordering prelude:\n{}", out);
    assert!(!out.contains(".inspect_err("), "inspect_err must be desugared:\n{}", out);
    assert!(!out.contains(".xor("), "Option::xor must be desugared:\n{}", out);
    assert!(!out.contains(".split_at_checked("), "split_at_checked must be desugared:\n{}", out);
    assert!(!out.contains(".is_sorted_by("), "is_sorted_by must be desugared:\n{}", out);
    assert!(!out.contains(".pop_if("), "pop_if must be desugared:\n{}", out);
    assert!(!out.contains(".map_while("), "map_while must be desugared:\n{}", out);
    assert!(!out.contains(".cycle("), "cycle must be desugared:\n{}", out);
    assert!(!out.contains(".into_keys("), "into_keys must be desugared:\n{}", out);
    assert!(!out.contains(".into_values("), "into_values must be desugared:\n{}", out);
    assert!(!out.contains("__eris_iter_repeat_n"), "repeat_n must be desugared:\n{}", out);
}

#[test]
fn test_m44_fmt_specs_derive_debug_extend_and_slice_methods_desugar() {
    let src = r#"
        use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
        #[derive(Debug)]
        struct Pt { x: i64, y: i64 }
        #[derive(Debug)]
        enum Ev { Ping, Data(i64) }
        fn demo(mut v: Vec<i64>, mut s: String, mut dq: VecDeque<i64>, mut hs: HashSet<i64>, mut bs: BTreeSet<i64>, mut hm: HashMap<i64, i64>, mut bm: BTreeMap<i64, i64>) -> i64 {
            let p = Pt { x: 1, y: 2 };
            let e = Ev::Data(9);
            let _f = format!("{:.2} {:#06x} {:>8} {:?}", 3.14159f64, 255u64, "hi", p);
            println!("{:?}", e);
            v.extend(0i64..4);
            s.extend(['a', 'b']);
            s.extend("c,d".split(","));
            dq.extend([1i64, 2]);
            hs.extend([3i64, 4]);
            bs.extend([5i64, 6]);
            hm.extend([(1i64, 10i64)]);
            bm.extend([(2i64, 20i64)]);
            let mut a = [1i64, 2, 3, 4];
            let b = a.map(|x| x * 2);
            let mut c = [0i64; 4];
            c.fill_with(|| 7i64);
            a.swap_with_slice(&mut c);
            v.extend_from_within(0..2);
            let rem1 = b.chunks_exact(3).remainder();
            let rem2 = b.rchunks_exact(3).remainder();
            (rem1.len() + rem2.len() + v.len() + s.len()) as i64
        }
    "#;
    let out = preprocess_source(src).expect("M44 desugar must succeed");
    assert!(out.contains("fn __eris_fmt_debug"), "expected synthesized Debug impl:\n{}", out);
    assert!(out.contains("__eris_fmt_spec_f64_fixed("), "expected f64 fixed-prec helper:\n{}", out);
    assert!(out.contains("__eris_fmt_spec_radix("), "expected radix helper:\n{}", out);
    assert!(!out.contains("__eris_fmt_spec("), "fmt_spec placeholder must be lowered:\n{}", out);
    assert!(!out.contains("__eris_print_spec("), "print_spec placeholder must be lowered:\n{}", out);
    assert!(!out.contains(".extend("), "extend must be desugared:\n{}", out);
    assert!(!out.contains(".fill_with("), "fill_with must be desugared:\n{}", out);
    assert!(!out.contains(".swap_with_slice("), "swap_with_slice must be desugared:\n{}", out);
    assert!(!out.contains(".extend_from_within("), "extend_from_within must be desugared:\n{}", out);
    assert!(!out.contains(".remainder("), "remainder must be desugared:\n{}", out);
}

#[test]
fn test_m46_sci_fmt_constfn_iter_cmp_splice_desugar() {
    let src = r#"
        use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
        pub const fn add_c(a: i64, b: i64) -> i64 { a + b }
        fn demo(
            mut v: Vec<i64>,
            mut bm: BTreeMap<i64, i64>,
            hm: HashMap<&str, i64>,
            dq: VecDeque<i64>,
            bs: BTreeSet<i64>,
        ) -> i64 {
            let _s = format!("{:e} {:.2E} {:?} {:?} {:?}", 1234.5f64, 0.005f64, dq, bs, bm);
            let _o1 = (add_c(1, 2) > 0).then(|| 42i64);
            let _o2 = (false).then_some(7i64);
            let a = [1i64, 2, 3];
            let b = [1i64, 2, 4];
            let _eq = a.iter().eq(b.iter());
            let _ord = a.iter().cmp(b.iter());
            let _cb = a.chunk_by(|x, y| x <= y).count();
            let _sn = a.splitn(2, |&x| x == 2).count();
            let _rsn = a.rsplitn(2, |&x| x == 2).count();
            let _fk = bm.first_key_value();
            let _lk = bm.last_key_value();
            let _gk = bm.get_key_value(&1);
            let _hk = hm.get_key_value(&"k");
            let _pf = bm.pop_first();
            let _pl = bm.pop_last();
            let _rem: Vec<i64> = v.splice(0..1, [9i64, 10]).collect();
            v.len() as i64
        }
    "#;
    let out = preprocess_source(src).expect("M46 desugar must succeed");
    assert!(!out.contains("const fn"), "const fn qualifier must be normalized:\n{}", out);
    assert!(out.contains("__eris_fmt_spec_f64_exp("), "expected f64 scientific helper:\n{}", out);
    assert!(!out.contains(".then("), "bool::then must be lowered:\n{}", out);
    assert!(!out.contains(".then_some("), "bool::then_some must be lowered:\n{}", out);
    assert!(!out.contains(".chunk_by("), "slice::chunk_by must be lowered:\n{}", out);
    assert!(!out.contains(".splitn("), "slice::splitn must be lowered:\n{}", out);
    assert!(!out.contains(".rsplitn("), "slice::rsplitn must be lowered:\n{}", out);
    assert!(!out.contains(".first_key_value("), "first_key_value must be lowered:\n{}", out);
    assert!(!out.contains(".last_key_value("), "last_key_value must be lowered:\n{}", out);
    assert!(!out.contains(".get_key_value("), "get_key_value must be lowered:\n{}", out);
    assert!(!out.contains(".pop_first("), "BTreeMap::pop_first must be lowered:\n{}", out);
    assert!(!out.contains(".pop_last("), "BTreeMap::pop_last must be lowered:\n{}", out);
    assert!(!out.contains(".splice("), "Vec::splice must be lowered:\n{}", out);
    assert!(!out.contains("__eris_vec_splice("), "__eris_vec_splice helper must be lowered:\n{}", out);
}
