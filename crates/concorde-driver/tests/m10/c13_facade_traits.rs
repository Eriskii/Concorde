//@ edition: 2021
//@ aux-build: serfacade.rs
// A trait re-exported by a facade crate (serde 1.0.229 re-exports serde_core's `ser` from a macro-made root):
// `value.serialize(..)` on `&T` with `T: ?Sized + Serialize` (serde_json's `to_writer`).
extern crate serfacade;
use serfacade::ser::{self, Serialize};

struct Out(String);
impl<'a> ser::Serializer for &'a mut Out {
    type Ok = usize;
    fn emit(self, s: &str) -> usize {
        self.0.push_str(s);
        self.0.len()
    }
}

fn to_writer<T>(out: &mut Out, value: &T) -> usize
where
    T: ?Sized + Serialize,
{
    value.serialize(out)
}

fn main() {
    let mut o = Out(String::new());
    println!("{}", to_writer(&mut o, &7u32));
    println!("{}", to_writer(&mut o, "abc"));
    println!("{}", to_writer(&mut o, &vec![5u32]));
    println!("{} {}", o.0, serfacade::helper());
}
