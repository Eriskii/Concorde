// `Backtrace::force_capture` printed by the program, from a closure inside generic and trait code.
use std::backtrace::Backtrace;

trait Shape {
    fn area(&self) -> f64;
}

struct Sq(f64);

impl Shape for Sq {
    #[inline(never)]
    fn area(&self) -> f64 {
        let bt = Backtrace::force_capture();
        let s = format!("{bt}");
        // The frames of this program, in order (std's own frames and their line numbers are left out).
        for l in s.lines().filter(|l| l.contains("b04_captured::")) {
            let l = l.trim();
            println!("{}", l.split_once(": ").map_or(l, |x| x.1));
        }
        self.0 * self.0
    }
}

#[inline(never)]
fn total(shapes: &[Box<dyn Shape>]) -> f64 {
    shapes.iter().map(|s| s.area()).sum()
}

fn main() {
    let v: Vec<Box<dyn Shape>> = vec![Box::new(Sq(2.0))];
    println!("{}", total(&v));
}
