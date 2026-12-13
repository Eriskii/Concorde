// An import whose whole path names a module: `use crate as name;`, `use super as name;`, `use crate::{self as name}`
// (icu's baked data declares `pub mod icu { pub use crate as properties; }` in a `const _` block and its macros write
// `icu::properties::provider::..`): the last segment was looked up as a name and never found ("unresolved path").
mod provider {
    #[derive(Debug)]
    pub enum Set {
        Inv(u32),
        Empty,
    }
    #[derive(Debug)]
    pub struct Marker(pub u8);
}
use crate as root;
pub struct Baked;
macro_rules! imp {
    ($p:ty) => {
        impl $p {
            pub const S: &'static icu::properties::provider::Set = &icu::properties::provider::Set::Inv(5);
            pub const E: icu::properties::provider::Set = icu::properties::provider::Set::Empty;
            fn m() -> icu::sup::provider::Marker {
                icu::again::provider::Marker(7)
            }
        }
    };
}
const _: () = {
    pub mod icu {
        pub use crate as properties;
        pub use super as sup;
        pub use crate::{self as again};
    }
    imp!(Baked);
};
mod deep {
    pub mod inner {
        pub(crate) use super as parent;
        pub fn here() -> &'static str {
            "inner"
        }
    }
    pub fn there() -> &'static str {
        "deep"
    }
}
fn main() {
    match Baked::S {
        provider::Set::Inv(x) => println!("{x}"),
        _ => {}
    }
    println!("{:?} {:?}", Baked::m(), Baked::E);
    println!("{:?} {}", root::provider::Marker(3), root::deep::inner::parent::there());
    println!("{}", deep::inner::parent::inner::here());
}
