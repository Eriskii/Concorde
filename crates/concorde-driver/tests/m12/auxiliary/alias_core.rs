//@ edition: 2021
// The trait crate of `alias_json.rs` (as serde_core is serde_json's).
pub mod ser {
    pub trait Describe {
        fn describe(&self) -> String;
    }
}

pub const ONE: usize = 1;
