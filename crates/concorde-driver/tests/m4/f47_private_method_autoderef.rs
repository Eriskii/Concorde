// A method not visible at the call is no candidate (rustc's private candidates, TYPES.md rule 329): outside `foo`,
// `bar.f()` goes on through `Deref` to `Bar2::f`; inside `foo` the private `Bar::f` is found first.
#![allow(unused)]

#[derive(Default)]
pub struct Bar2 {
    i: i32,
}

impl Bar2 {
    fn f(&self) -> &'static str {
        "Bar2::f"
    }
}

mod foo {
    #[derive(Default)]
    pub struct Bar {
        i: crate::Bar2,
    }

    impl Bar {
        fn f(&self) -> &'static str {
            "Bar::f"
        }
        pub fn g(&self) -> &'static str {
            "Bar::g"
        }
    }

    impl ::std::ops::Deref for Bar {
        type Target = crate::Bar2;
        fn deref(&self) -> &crate::Bar2 {
            &self.i
        }
    }

    pub fn inside(bar: &Bar) -> &'static str {
        bar.f()
    }

    pub mod nested {
        pub fn deeper(bar: &super::Bar) -> &'static str {
            bar.f()
        }
    }
}

fn main() {
    let bar = foo::Bar::default();
    println!("{} {} {} {}", bar.f(), bar.g(), foo::inside(&bar), foo::nested::deeper(&bar));
}
