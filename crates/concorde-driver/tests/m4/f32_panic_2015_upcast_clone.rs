//@ edition: 2015
// `panic!` before 2021 (`panic_2015`, expander): one argument is the payload itself (`panic!("{foo}")` panics with
// that text, `panic!(s)` with the `String`), `("{}", x)` is `panic_display`; a captured keyword identifier
// (`format!("{type}")`) is raw; a call's result coerced to an object type keeps the call's own type
// (`let b: Box<dyn Bar> = v.clone()`, TYPES.md rule 94).
use std::panic;
use std::rc::Rc;

trait Foo {
    fn a(&self) -> i32 {
        100
    }
}
trait Bar: Foo {
    fn b(&self) -> i32 {
        200
    }
}
impl Foo for i32 {}
impl Bar for i32 {}

fn main() {
    panic::set_hook(Box::new(|_| {}));
    let foo = "captured";
    let m = panic::catch_unwind(|| {
        #[allow(non_fmt_panics)]
        {
            panic!("{foo}");
        }
    })
    .unwrap_err();
    println!("{:?} {}", m.downcast_ref::<&str>(), foo);
    let s = String::from("owned payload");
    let m = panic::catch_unwind(move || panic!(s)).unwrap_err();
    println!("{:?}", m.downcast_ref::<String>());
    let m = panic::catch_unwind(|| panic!("{}", 42)).unwrap_err();
    println!("{:?}", m.downcast_ref::<String>());
    let m = panic::catch_unwind(|| panic!()).unwrap_err();
    println!("{:?}", m.downcast_ref::<&str>());

    let r#type = "apple";
    println!("{}", format!("{type}!"));

    let v = Box::new(1);
    let bar: Box<dyn Bar> = v.clone();
    let foo2: Box<dyn Foo> = bar;
    let r = Rc::new(5);
    let rb: Rc<dyn Bar> = r.clone();
    println!("{} {} {} {}", foo2.a(), rb.b(), Rc::strong_count(&r), v);
}
