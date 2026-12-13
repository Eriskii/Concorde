//@ edition: 2021
//@ proc-macro: inner_pm.rs
// A library that derives with a proc macro, used by a proc-macro crate (`outer_pm.rs`): the macro host's build needs a
// host of its own.
#[derive(inner_pm::FieldNames)]
pub struct Options {
    pub verbose: bool,
    pub level: u8,
}

pub fn describe_options() -> String {
    Options::field_names().join("+")
}
