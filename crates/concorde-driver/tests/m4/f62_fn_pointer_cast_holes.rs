// `field_i as fn(_) -> _`: the cast's pointer type takes the item's signature where it has holes (serde_derive's
// `deserialize_seq`: "layout of RepInterp<_>").
fn field_i(i: usize) -> String { format!("__field{i}") }
fn main() {
    let n = 3usize;
    let vars = (0..n).map(field_i as fn(_) -> _);
    let names: Vec<String> = vars.clone().collect();
    println!("{names:?}");
    let mut it = vars.clone().zip(names.iter());
    while let Some((v, n)) = it.next() {
        println!("{v} {n}");
    }
    let f = field_i as fn(_) -> _;
    println!("{}", f(7usize));
}
