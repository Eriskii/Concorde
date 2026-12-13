// A trait method of a `dyn Trait` as a fn pointer (`<dyn Tr>::m as fn(_)`, `ToString::to_string as fn(&dyn
// ToString) -> String`, `Trait::foo` with `Self = dyn Trait` in generic code): rustc's `Virtual` instance reified, a
// shim that calls the receiver's vtable slot ("fn pointer to Virtual", tests/ui `cast/codegen-object-shim.rs`,
// `const_prop/dont-propagate-generic-instance.rs` and `-2.rs`).
#![allow(dead_code)]

trait Shape {
    fn area(&self) -> u32;
    fn scaled(&self, k: u32, label: &str) -> String {
        format!("{label}: {}", self.area() * k)
    }
    fn into_name(self: Box<Self>) -> String;
}

struct Square(u32);
struct Rect(u32, u32);

impl Shape for Square {
    fn area(&self) -> u32 {
        self.0 * self.0
    }
    fn into_name(self: Box<Self>) -> String {
        format!("square {}", self.0)
    }
}

impl Shape for Rect {
    fn area(&self) -> u32 {
        self.0 * self.1
    }
    fn scaled(&self, k: u32, label: &str) -> String {
        format!("rect {label}: {}", self.area() * k)
    }
    fn into_name(self: Box<Self>) -> String {
        format!("rect {}x{}", self.0, self.1)
    }
}

trait Name {
    fn name(&self) -> &'static str;
}

impl<T: ?Sized> Name for T {
    fn name(&self) -> &'static str {
        std::any::type_name::<T>()
    }
}

const fn name_fn<T: ?Sized>() -> fn(&T) -> &'static str {
    Name::name
}

fn name_fn_const<T: ?Sized>() -> fn(&T) -> &'static str {
    const { Name::name as fn(&T) -> &'static str }
}

fn apply(f: fn(&(dyn Shape + 'static)) -> u32, shapes: &[&(dyn Shape + 'static)]) -> u32 {
    shapes.iter().map(|s| f(*s)).sum()
}

fn main() {
    let to_string = ToString::to_string as fn(&(dyn ToString + 'static)) -> String;
    println!("{}", to_string(&"foo"));
    println!("{}", to_string(&42u8));

    let area = <dyn Shape>::area as fn(&(dyn Shape + 'static)) -> u32;
    let (s, r) = (Square(3), Rect(2, 5));
    println!("{} {}", area(&s), area(&r));
    println!("sum {}", apply(<dyn Shape>::area, &[&s, &r, &Square(1)]));

    let scaled: fn(&(dyn Shape + 'static), u32, &str) -> String = <dyn Shape>::scaled;
    println!("{}", scaled(&s, 2, "twice"));
    println!("{}", scaled(&r, 3, "thrice"));

    let into_name: fn(Box<dyn Shape>) -> String = <dyn Shape>::into_name;
    println!("{}", into_name(Box::new(Rect(4, 7))));
    println!("{}", into_name(Box::new(Square(6))));

    println!("{}", name_fn::<dyn Name>()(&1i32));
    println!("{}", name_fn_const::<dyn Name>()(&"str"));
    println!("{}", name_fn::<u16>()(&1u16));
}
