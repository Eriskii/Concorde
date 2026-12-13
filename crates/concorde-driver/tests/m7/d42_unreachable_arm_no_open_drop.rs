//@ editions: 2021
// Arms after an unguarded `_` or binding are never lowered (rustc builds no code for them), so their bindings move
// nothing out of the scrutinee: `match [D(1), D(2)] { _ => .., [a, b] => .. }` drops the array's elements in order, not
// last first as an array some element of which may be moved. Found by the fuzzer (`tools/fuzz`, seed 7200).
#[derive(Debug)]
struct D(u32);

impl Drop for D {
    fn drop(&mut self) {
        println!("drop D({})", self.0);
    }
}

fn main() {
    match [D(1), D(2)] {
        _ => println!("wild"),
        [a, b] => println!("{:?} {:?}", a, b),
    }
    println!("--");
    match (Some(D(3)), [D(4), D(5), D(6)]) {
        _ => {}
        (Some(x), [y, ..]) => println!("{:?} {:?}", x, y),
        (None, _) => {}
    }
    println!("--");
    match [D(7), D(8)] {
        all => println!("{}", all.len()),
        #[allow(unreachable_patterns)]
        [p, _] => println!("{:?}", p),
    }
    println!("--");
    match [D(9), D(10)] {
        [D(9), _] => println!("nine"),
        [a, _] => println!("{:?}", a),
    }
    println!("end");
}
