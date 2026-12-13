fn main() {
    let mut b = itoa::Buffer::new();
    for x in [0i64, 1, -1, 42, 1000, i64::MAX, i64::MIN] {
        println!("{}", b.format(x));
    }
    println!("{}", b.format(u8::MAX));
    println!("{}", b.format(3u128.pow(70)));
    println!("{}", b.format(i128::MIN));
    let s: String = (0..20u32).map(|i| b.format(i * i).to_string()).collect::<Vec<_>>().join(",");
    println!("{s}");
}
