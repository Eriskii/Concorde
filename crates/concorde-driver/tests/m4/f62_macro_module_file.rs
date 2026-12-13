// `mod name;` written by a macro (libc's `prelude!()` declares `mod types;`): the loader's module walk never saw it,
// so the file is read, parsed and linked when the macro's output is (as an inline module), here at
// `f62_macro_module_file/types.rs` and, nested, `f62_macro_module_file/types/deeper.rs`.
macro_rules! prelude {
    () => {
        mod types;
        mod prelude {
            pub(crate) use super::types::{cast, Padding};
        }
    };
}

mod f62_macro_module_file {
    prelude!();
    pub mod user {
        use super::prelude::*;
        #[derive(Debug)]
        pub struct S {
            pub p: Padding<[u8; 4]>,
            pub q: u32,
        }
        impl Default for S {
            fn default() -> Self {
                S { p: Padding::new([7; 4]), q: C }
            }
        }
        pub const C: u32 = cast(5);
    }
    pub fn deep() -> &'static str {
        types::deeper::NAME
    }
}

fn main() {
    println!("{:?} {} {}", f62_macro_module_file::user::S::default(), f62_macro_module_file::user::C,
        f62_macro_module_file::deep());
}
