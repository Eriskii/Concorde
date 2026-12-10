// A panic in main: the hook's message goes to stderr, stdout written before it is flushed, exit status 101.
fn check(v: &[i32], i: usize) -> i32 {
    v[i]
}

fn main() {
    print!("before ");
    println!("{}", check(&[1, 2, 3], 1));
    print!("partial line");
    let r: Result<i32, String> = Err("bad".to_string());
    let n = r.expect("value needed");
    println!("unreachable {}", n);
}
