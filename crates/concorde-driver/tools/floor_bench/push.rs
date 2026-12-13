// Release-build benchmark (docs/FLOOR.md): one of std's hot paths alone, against rustc's debug and -O builds.
fn main() {
    let mut text = String::new();
    for i in 0..3_000_000u32 {
        text.push(if i % 7 == 0 { '\n' } else { 'a' });
    }
    let mut n = 0usize;
    for line in text.lines() {
        n += line.len();
    }
    println!("{} {}", text.len(), n);
}
