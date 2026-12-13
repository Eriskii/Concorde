//! A program with a proc-macro dependency of its workspace: Cargo builds the macro crate (`--crate-type proc-macro`),
//! names it in the program's `--extern`, and the program's build builds and runs its macro host.
use p01_macros::{logged, squares, Named};

#[derive(Named, Debug)]
struct Config {
    depth: u32,
}

#[derive(Named)]
enum Mode {
    Fast,
}

#[logged]
fn total(v: &[u64]) -> u64 {
    v.iter().sum()
}

fn main() {
    let c = Config { depth: 3 };
    println!("{} {:?} {}", Config::type_name(), c, Mode::type_name());
    let _ = Mode::Fast;
    let s = squares!(5);
    println!("{:?} {}", s, total(&s));
}
