// docs/SIZING.md "trait objects": Box<dyn Trait>, &dyn Trait, default methods, supertraits, dyn Fn.
use std::fmt;

trait Shape: fmt::Debug {
    fn area(&self) -> f64;
    fn name(&self) -> String {
        format!("shape with area {:.2}", self.area())
    }
}

#[derive(Debug)]
struct Circle(f64);
#[derive(Debug)]
struct Rect {
    w: f64,
    h: f64,
}

impl Shape for Circle {
    fn area(&self) -> f64 {
        3.14159 * self.0 * self.0
    }
}
impl Shape for Rect {
    fn area(&self) -> f64 {
        self.w * self.h
    }
    fn name(&self) -> String {
        format!("rect {}x{}", self.w, self.h)
    }
}

fn total(shapes: &[Box<dyn Shape>]) -> f64 {
    shapes.iter().map(|s| s.area()).sum()
}

fn apply(f: &dyn Fn(i32) -> i32, x: i32) -> i32 {
    f(x)
}

fn main() {
    let shapes: Vec<Box<dyn Shape>> = vec![Box::new(Circle(1.0)), Box::new(Rect { w: 2.0, h: 3.5 })];
    for s in &shapes {
        println!("{} / {:?}", s.name(), s);
    }
    println!("{:.3}", total(&shapes));
    let k = 10;
    let add: Box<dyn Fn(i32) -> i32> = Box::new(move |x| x + k);
    let fp: fn(i32) -> i32 = |x| x * 3;
    println!("{} {} {}", apply(&*add, 5), apply(&fp, 5), add(fp(2)));
    let mut log: Vec<String> = Vec::new();
    let mut push = |s: &str| log.push(s.to_string());
    push("a");
    push("b");
    println!("{:?}", log);
}
