// Release-build benchmark (docs/FLOOR.md): one of std's hot paths alone, against rustc's debug and -O builds.
use std::fmt::Write;
fn main() {
    let mut text = String::new();
    for i in 0..300_000u32 {
        let _ = writeln!(text, "key{}={}", i % 5_000, i.wrapping_mul(2_654_435_761) % 100_000);
    }
    println!("{}", text.len());
}
