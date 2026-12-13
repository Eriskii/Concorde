// `type_name` of a type declared in a method's body names it through the impl, as rustc's def path printer does
// (`krate::main::Wrap<&()>::get::Info`, not `{impl#1}`): the lowering's `impl_item_name`, used for fn items and
// closures before, now for ADTs too (tests/ui type-name-basic).
use std::any::{Any, type_name, type_name_of_val};

struct Wrap<T>(T);

impl Wrap<&()> {
    fn get(&self) -> impl Any {
        struct Info;
        Info
    }
}

impl<T> Wrap<T> {
    fn named(&self) -> &'static str {
        enum Kind {
            #[allow(dead_code)]
            A,
        }
        type_name::<Kind>()
    }
}

trait Tr {
    fn make(&self) -> String;
}

impl Tr for Wrap<u8> {
    fn make(&self) -> String {
        struct Made(#[allow(dead_code)] u8);
        type_name::<Option<Made>>().to_string()
    }
}

fn main() {
    let a = Wrap(&()).get();
    println!("{}", type_name_of_val(&a));
    println!("{}", Wrap(1u32).named());
    println!("{}", Wrap(1u8).make());
    struct Local;
    println!("{}", type_name::<Local>());
}
