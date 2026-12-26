const fn only_positive(n: usize) -> usize {
    assert!(n > 0, "zero is invalid");
    n
}

const K: usize = only_positive(if cfg!(bad) { 0 } else { 7 });
fn main() { assert_eq!(K, 7); }
