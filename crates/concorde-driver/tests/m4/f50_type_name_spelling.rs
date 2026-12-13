// `std::any::type_name` spells types as rustc does (TYPES.md, "Checker and solver items of the sweep", type names): trailing arguments equal to their
// defaults left out (`Vec<u32>`, not `Vec<u32, Global>`), `'_` per lifetime parameter (`Cow<'_, str>`, `dyn Tr<'_>`),
// `dyn Fn(A) -> R` sugar with `'_` on its references, and a fn item in an impl or inside an impl's fn through the
// impl's self type (`Bar<_>::foo::f`).
use std::any::type_name;
use std::borrow::Cow;
use std::collections::HashMap;

struct Bar<M>(#[allow(dead_code)] M);
impl<M> Bar<M> {
    fn foo(&self) -> &'static str {
        fn f() {}
        fn name_of<T>(_: T) -> &'static str {
            type_name::<T>()
        }
        name_of(f)
    }
    fn method() {}
}
trait Tr<'a> {}
struct Lt<'a, T>(&'a T);
struct Wrapper<const V: usize>;

fn name_of<T>(_: T) -> &'static str {
    type_name::<T>()
}

fn main() {
    println!("{}", Bar(()).foo());
    println!("{}", name_of(Bar::<u8>::method));
    println!("{}", type_name::<Vec<Vec<u32>>>());
    println!("{}", type_name::<Box<u8>>());
    println!("{}", type_name::<HashMap<u8, String>>());
    println!("{}", type_name::<Cow<'static, str>>());
    println!("{}", type_name::<Lt<'static, u8>>());
    println!("{}", type_name::<dyn Tr<'static>>());
    println!("{}", type_name::<Wrapper<3>>());
    println!("{}", type_name::<dyn Fn(u32) -> u32>());
    println!("{}", type_name::<Box<dyn FnMut(&str) + Send>>());
    println!("{}", type_name::<Option<&dyn FnOnce() -> String>>());
}
