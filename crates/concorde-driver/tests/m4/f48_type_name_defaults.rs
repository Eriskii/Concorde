// `std::any::type_name` as rustc spells it: trailing generic arguments equal to their defaults are left out
// (`alloc::vec::Vec<i32>`, was `Vec<i32, alloc::alloc::Global>`), the `Fn` traits of a `dyn` with their sugar
// (`dyn core::ops::function::Fn(u32) -> u32`, was `Fn<(u32,), Output = u32>`), a fn declared in a method of an impl
// under the impl's self type (`Bar<_>::foo::f`, was `{impl#0}::foo::f`), a trait's method named through the trait
// (`<Bar<u8> as Tr>::t`, was `Tr::t<Bar<u8>>`). And `impl dyn Trait + Send + Send` is an impl of `dyn Trait + Send`
// (auto traits are a set; its method was not found).
use std::any::type_name;
use std::collections::hash_map::DefaultHasher;
use std::collections::HashMap;
use std::hash::BuildHasherDefault;
struct Bar<M>(#[allow(dead_code)] M);
trait Tr {
    fn t(&self) -> &'static str;
}
impl<M> Bar<M> {
    fn foo(&self) {}
}
impl Tr for Bar<u8> {
    fn t(&self) -> &'static str {
        fn g<X>() {}
        type_name_of(g::<i8>)
    }
}
fn type_name_of<T>(_: T) -> &'static str {
    type_name::<T>()
}
struct Bar2<M>(#[allow(dead_code)] M);

impl<M> Bar2<M> {
    fn foo(&self) -> &'static str {
        fn f() {}
        type_name_of(f)
    }
}

trait Trait {}
struct Struct;
impl Trait for Struct {}

impl dyn Trait + Send + Send {
    fn do_nothing(&self) -> u8 {
        7
    }
}

struct Wrapper<const VALUE: usize>;

fn main() {
    println!("{}", Bar2(()).foo());
    println!("{}", type_name::<[u32; 0]>());
    println!("{}", type_name::<Wrapper<0>>());
    println!("{}", type_name::<dyn Fn(u32) -> u32>());
    let d = Box::new(Struct) as Box<dyn Trait + Send>;
    println!("{}", d.do_nothing());
    println!("{}", type_name_of(Bar::<u8>::foo));
    println!("{}", type_name_of(<Bar<u8> as Tr>::t));
    println!("{}", Bar(0u8).t());
    println!("{}", type_name::<Option<Vec<u8>>>());
    println!("{}", type_name::<std::rc::Rc<str>>());
    println!("{}", type_name::<HashMap<u8, u8, BuildHasherDefault<DefaultHasher>>>());
    println!("{}", type_name::<Box<dyn FnOnce()>>());
    let c = |x: u8| x;
    println!("{}", type_name_of(c));
    println!("{}", type_name_of(main));
}
