// A crate with a type error: the oracle reports it and still dumps what exists.
fn main() {
    let x: u32 = "not a number";
    println!("{x}");
}
