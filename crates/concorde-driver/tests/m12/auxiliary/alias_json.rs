//@ edition: 2021
//@ aux-build: alias_core.rs
// A library that reaches its trait crate only through `extern crate .. as ..` items of its root (as serde_json's
// `extern crate serde_core as serde;`), 41 of them: more than the 32 the resolver's own table of them held.
extern crate alias_core as text_core;
extern crate alias_core as a00;
extern crate alias_core as a01;
extern crate alias_core as a02;
extern crate alias_core as a03;
extern crate alias_core as a04;
extern crate alias_core as a05;
extern crate alias_core as a06;
extern crate alias_core as a07;
extern crate alias_core as a08;
extern crate alias_core as a09;
extern crate alias_core as a10;
extern crate alias_core as a11;
extern crate alias_core as a12;
extern crate alias_core as a13;
extern crate alias_core as a14;
extern crate alias_core as a15;
extern crate alias_core as a16;
extern crate alias_core as a17;
extern crate alias_core as a18;
extern crate alias_core as a19;
extern crate alias_core as a20;
extern crate alias_core as a21;
extern crate alias_core as a22;
extern crate alias_core as a23;
extern crate alias_core as a24;
extern crate alias_core as a25;
extern crate alias_core as a26;
extern crate alias_core as a27;
extern crate alias_core as a28;
extern crate alias_core as a29;
extern crate alias_core as a30;
extern crate alias_core as a31;
extern crate alias_core as a32;
extern crate alias_core as a33;
extern crate alias_core as a34;
extern crate alias_core as a35;
extern crate alias_core as a36;
extern crate alias_core as a37;
extern crate alias_core as a38;
extern crate alias_core as a39;

// Paths in a module other than the root find the aliases in the crate's extern prelude only.
mod inner {
    use text_core::ser::Describe;

    /// Checked through the bound: `v.describe()` is the trait's method only if `text_core` names the crate.
    pub fn to_text<T: Describe>(v: &T) -> String {
        format!("[{}]", v.describe())
    }

    pub fn aliases() -> usize {
        a00::ONE + a01::ONE + a02::ONE + a03::ONE + a04::ONE + a05::ONE + a06::ONE + a07::ONE
            + a08::ONE + a09::ONE + a10::ONE + a11::ONE + a12::ONE + a13::ONE + a14::ONE + a15::ONE
            + a16::ONE + a17::ONE + a18::ONE + a19::ONE + a20::ONE + a21::ONE + a22::ONE + a23::ONE
            + a24::ONE + a25::ONE + a26::ONE + a27::ONE + a28::ONE + a29::ONE + a30::ONE + a31::ONE
            + a32::ONE + a33::ONE + a34::ONE + a35::ONE + a36::ONE + a37::ONE + a38::ONE + a39::ONE
    }
}

pub use inner::{aliases, to_text};
