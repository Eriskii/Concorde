//@ edition: 2021
//@ aux-crate: macpath=macpath.rs
// Another crate's macro by a path that a `pub use .. as ..` there makes (icu_properties calls
// `icu_locale_core::subtags::script!("Zzzz")`, which is `pub use subtags_script as script;` in that crate): the
// renames were only looked for in the calling crate, and the call was left unexpanded.
use macpath::subtags::script as sc;

fn main() {
    let s = macpath::subtags::script!("Latn");
    let r = macpath::subtags::region!("US");
    println!("{} {} {} {}", s.0, r.0, macpath::zzzz().0, sc!("Arab").0);
}
