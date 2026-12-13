// A library of plain items: structs, enums, traits with default methods, generics, statics, consts.
pub const SIDES: [u32; 3] = [3, 4, 5];
pub static GREETING: &str = "shapes says hi";

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Point {
    pub x: i64,
    pub y: i64,
}

#[derive(Debug)]
pub enum Shape {
    Circle { r: u32 },
    Rect(Point, Point),
    Dot,
}

pub trait Area {
    fn area(&self) -> f64;
    fn describe(&self) -> String {
        format!("area {:.2}", self.area())
    }
}

impl Area for Shape {
    fn area(&self) -> f64 {
        match self {
            Shape::Circle { r } => 3.0 * (*r as f64) * (*r as f64),
            Shape::Rect(a, b) => ((b.x - a.x) * (b.y - a.y)).abs() as f64,
            Shape::Dot => 0.0,
        }
    }
}

impl Point {
    pub fn new(x: i64, y: i64) -> Point {
        Point { x, y }
    }
    pub fn manhattan(&self) -> i64 {
        self.x.abs() + self.y.abs()
    }
}

pub fn largest<T: PartialOrd + Copy>(xs: &[T]) -> T {
    let mut m = xs[0];
    for &x in xs {
        if x > m {
            m = x;
        }
    }
    m
}

pub fn total_area(shapes: &[Box<dyn Area>]) -> f64 {
    shapes.iter().map(|s| s.area()).sum()
}

pub struct Counter {
    n: u32,
}

impl Counter {
    pub fn new() -> Counter {
        Counter { n: 0 }
    }
}

impl Iterator for Counter {
    type Item = u32;
    fn next(&mut self) -> Option<u32> {
        if self.n < 5 {
            self.n += 1;
            Some(self.n)
        } else {
            None
        }
    }
}
