//@ proc-macro: outer_pm.rs
//@ edition: 2021
// A proc-macro crate that uses proc macros itself (directly and through a library): its host is built with a host of
// its own.
fn main() {
    println!("{}", outer_pm::settings_fields!());
}
