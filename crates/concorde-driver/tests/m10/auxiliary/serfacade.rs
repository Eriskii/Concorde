//@ edition: 2021
//@ aux-build: sercore.rs
// serde 1.0.229's shape: a facade whose root re-exports serde_core's modules and traits from a `macro_rules!`.
extern crate sercore;
macro_rules! crate_root {
    () => {
        mod lib {
            pub use std::string::String;
        }
        pub use sercore::{ser, Serialize, Serializer};
    };
}
crate_root!();
pub fn helper() -> lib::String {
    lib::String::from("facade")
}
