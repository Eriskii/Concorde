// Closures coerced to fn pointers, Box<dyn Fn*>, calls through &dyn Fn with deref-coerced arguments, opaque returns.
fn run<T>(s: &str, f: &dyn Fn(&str) -> Result<T, String>) -> Result<T, String> {
    let owned = s.to_string();
    f(&owned)
}

fn counter() -> impl FnMut() -> u32 {
    let mut c = 0;
    move || {
        c += 1;
        c
    }
}

fn maybe(x: u8) -> Option<impl std::fmt::Display> {
    if x > 0 { Some(x * 2) } else { None }
}

fn main() {
    let table: [fn(i64) -> i64; 3] = [|x| x + 1, |x| x * x, |x| -x];
    println!("{:?}", table.iter().map(|f| f(7)).collect::<Vec<_>>());
    let n = run("hello", &|s| Ok(s.len())).unwrap();
    let e = run("", &|s| if s.is_empty() { Err("empty".to_string()) } else { Ok(0) });
    println!("{} {:?}", n, e);
    let mut c = counter();
    println!("{} {} {}", c(), c(), c());
    let mut fs: Vec<Box<dyn FnMut() -> u32>> = vec![Box::new(counter()), Box::new(|| 100)];
    for f in fs.iter_mut() {
        println!("{} {}", f(), f());
    }
    if let Some(d) = maybe(21) {
        println!("{}", d);
    }
    println!("{}", maybe(0).is_none());
}
