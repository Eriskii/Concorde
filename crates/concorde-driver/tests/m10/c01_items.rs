//@ aux-build: shapes.rs
// Items of another crate: structs, enums, trait default methods, generic fns instantiated here, trait objects,
// statics and consts, an iterator; a trait of the library implemented for a type of this crate.
extern crate shapes;

use shapes::{Area, Point, Shape};

struct Tri(f64, f64);

impl Area for Tri {
    fn area(&self) -> f64 {
        self.0 * self.1 / 2.0
    }
}

fn main() {
    let p = Point::new(-3, 4);
    println!("{:?} {}", p, p.manhattan());
    let shapes: Vec<Box<dyn Area>> = vec![
        Box::new(Shape::Circle { r: 2 }),
        Box::new(Shape::Rect(Point::new(0, 0), Point::new(3, 5))),
        Box::new(Shape::Dot),
        Box::new(Tri(4.0, 3.0)),
    ];
    for s in &shapes {
        println!("{}", s.describe());
    }
    println!("total {}", shapes::total_area(&shapes));
    println!("{} {} {}", shapes::largest(&[3, 9, 2]), shapes::largest(&[1.5, -2.0]), shapes::largest(&['a', 'z', 'q']));
    println!("{:?} {}", shapes::SIDES, shapes::GREETING);
    let c: Vec<u32> = shapes::Counter::new().filter(|x| x % 2 == 1).collect();
    println!("{:?} {}", c, shapes::Counter::new().sum::<u32>());
    println!("{:?}", Shape::Rect(p, Point { x: 1, y: 1 }));
}
