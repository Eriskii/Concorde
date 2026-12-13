// Resolving a method that a specializing impl leaves to its parent impl translates the arguments through the parent's
// where-clause projections (TYPES.md rule 336): `impl<T, U> Trait for T where T: WithAssoc<Item = U>` above an empty
// `impl Trait for u8 {}` gives `U = <u8 as WithAssoc>::Item`, also inside a term (`Item = &'a T`), and the parent is
// found when the index records none.
#![feature(specialization)]
#![allow(incomplete_features)]

trait Trait {
    fn to_u8(&self) -> u8;
}
trait WithAssoc {
    type Item;
    fn to_item(&self) -> Self::Item;
}

impl<T, U> Trait for T
where
    T: WithAssoc<Item = U>,
    U: Into<u8>,
{
    fn to_u8(&self) -> u8 {
        self.to_item().into()
    }
}

impl WithAssoc for u8 {
    type Item = u8;
    fn to_item(&self) -> u8 {
        *self + 1
    }
}

impl Trait for u8 {}

trait Next {
    fn next(&self) -> &'static str;
}
trait Assoc {
    type Item;
}
impl<'a> Assoc for &'a () {
    type Item = &'a u32;
}
struct Cloned<I>(#[allow(dead_code)] I);
impl<'a, I, T: 'a> Next for Cloned<I>
where
    I: Assoc<Item = &'a T>,
    T: Clone,
{
    fn next(&self) -> &'static str {
        "clone impl"
    }
}
impl<'a, I, T: 'a> Next for Cloned<I>
where
    I: Assoc<Item = &'a T>,
    T: Copy,
{
}

fn main() {
    println!("{}", 3u8.to_u8());
    println!("{}", Cloned(&()).next());
}
