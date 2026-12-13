//@ edition: 2024
// A 2024-edition library: `gen` is a keyword (raw identifier), `impl Trait` capture rules, let chains.
pub fn r#gen(x: u32) -> u32 {
    x + 100
}

pub fn pick(a: Option<u32>, b: Option<u32>) -> u32 {
    if let Some(x) = a
        && let Some(y) = b
    {
        x + y
    } else {
        0
    }
}

pub fn evens(n: u32) -> impl Iterator<Item = u32> {
    (0..n).filter(|x| x % 2 == 0)
}
