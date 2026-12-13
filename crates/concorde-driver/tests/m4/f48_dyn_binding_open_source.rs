// Unsizing to a `dyn` with associated type bindings registers the source's projections when the source still has
// inference variables (TYPES.md rule 335): `Box::new(vec![1, 2, ..].into_iter())` as
// `Box<dyn DoubleEndedIterator<Item = isize>>` makes the literals `isize` (they fell back to `i32`).
fn pairwise_sub(mut t: Box<dyn DoubleEndedIterator<Item = isize>>) -> isize {
    let mut result = 0;
    loop {
        match (t.next(), t.next_back()) {
            (Some(f), Some(b)) => result += b - f,
            _ => return result,
        }
    }
}

fn sum_all(it: &mut dyn Iterator<Item = u64>) -> u64 {
    it.sum()
}

fn main() {
    let v = vec![1, 2, 3, 4, 5, 6];
    println!("{}", pairwise_sub(Box::new(v.into_iter())));
    let big = vec![4_000_000_000, 4_000_000_000];
    println!("{}", sum_all(&mut big.into_iter()));
}
