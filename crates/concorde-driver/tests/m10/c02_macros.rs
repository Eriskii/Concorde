//@ aux-build: macs.rs
// `#[macro_use] extern crate`: exported macros whose `$crate` paths reach items of the library (public and
// `#[doc(hidden)]`), a macro that calls another of its crate's macros, items a macro defines here, recursion through
// `$crate::count!`.
#[macro_use]
extern crate macs;

make_struct!(Config { name: String, level: u8 });

fn main() {
    println!("{}", secret!(3));
    println!("{}", twice_secret!(4));
    println!("{}", macs::uses_local());
    let c = Config { name: "x".into(), level: 3 };
    println!("{:?} {:?}", c, Config::fields());
    println!("{}", count!(a b c d e));
    println!("{:?}", vec_of_strings!["p", "q"]);
    println!("{}", macs::count!());
}
