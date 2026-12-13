// A path with a leading `::` in an item's signature names an extern crate, even beside a module of that name
// (miniz_oxide's `inflate` has `mod core;` and writes `f: &mut ::core::fmt::Formatter<'_>`): header paths dropped the
// `::` and found the module ("method not found: .write_str on &mut {error}").
mod inflate {
    pub mod core {
        pub mod inflate_flags {
            pub const A: u32 = 1;
        }
        pub struct X;
    }
    #[allow(unused_imports)]
    use self::core::*;
    pub struct E(pub u8);
    impl ::core::fmt::Display for E {
        fn fmt(&self, f: &mut ::core::fmt::Formatter<'_>) -> ::core::fmt::Result {
            f.write_str(if self.0 == 0 { "zero" } else { "other" })
        }
    }
    pub fn flag() -> u32 {
        core::inflate_flags::A
    }
}
mod inflate2 {
    pub mod core {
        pub struct X;
    }
    pub fn ty(_: &::core::primitive::u8) -> ::core::primitive::u8 {
        ::core::primitive::u8::MAX
    }
}
fn main() {
    println!("{} {} {} {}", inflate::E(0), inflate::E(1), inflate::flag(), inflate2::ty(&1));
}
