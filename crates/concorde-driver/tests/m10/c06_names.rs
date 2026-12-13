//@ edition: 2021
//@ aux-crate: hexlib=bare.rs
//@ aux-crate: other=named.rs
// Crate names as programs see them: `type_name` and `module_path!` name a library by its crate name (`bare`,
// `renamed_lib`), not by the name it is imported under; a `#![no_std]` library used from a std program.
use hexlib::Hex;

struct Local;

fn main() {
    println!("{} {}", Hex(255), hexlib::name());
    println!("{:?} {:?}", hexlib::checked_sum(&[1, 2, 3]), hexlib::checked_sum(&[u32::MAX, 1]));
    println!("{}", other::path_of::<other::Thing>());
    println!("{}", other::path_of::<Local>());
    println!("{}", other::path_of::<Vec<Hex>>());
    println!("{} {}", other::module(), other::inner::module());
    println!("{}", std::any::type_name::<Option<other::Thing>>());
}
