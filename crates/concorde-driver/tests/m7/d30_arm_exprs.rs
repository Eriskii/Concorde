//@ editions: 2021 2024
// Match arms whose body is an expression, not a block: an arm is a terminating scope, so its temporaries are
// dropped at its end, before the rest of the enclosing statement.
struct D(&'static str);
impl Drop for D {
    fn drop(&mut self) {
        println!("drop {}", self.0);
    }
}
impl D {
    fn len(&self) -> usize {
        self.0.len()
    }
}
fn pick(o: Option<u32>) -> usize {
    let n = match o {
        Some(_) => D("arm temp").len(),
        None => 0,
    } + D("after match").len();
    println!("n {}", n);
    n
}

fn main() {
    pick(Some(1));
    pick(None);
    let v = vec![1, 2];
    let s: usize = v.iter().map(|x| match x {
        1 => D("closure arm").len(),
        _ => 2,
    }).sum();
    println!("s {}", s);
    let w = match 3 {
        3 => (D("tuple arm").len(), D("tuple arm 2").len()),
        _ => (0, 0),
    };
    println!("w {:?}", w);
    println!("end");
}
