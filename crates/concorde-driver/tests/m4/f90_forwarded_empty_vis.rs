// An empty `vis` one macro passes to another inside brackets (`inner! { [$vis] get }`), substituted there before an item:
// pin-project-lite's `$proj_vis fn project` of a private struct (futures-util's `OrderWrapper`) was "in `impl_head`:
// unexpected token" (the invisible group the inner `$v:vis` matched was copied into the output).
macro_rules! outer {
    ($vis:vis struct $name:ident) => {
        $vis struct $name(pub u8);
        impl $name {
            inner! { [$vis] get }
            inner! { [pub(crate)] get2 }
        }
    };
}
macro_rules! inner {
    ([$v:vis] $m:ident) => {
        $v fn $m(&self) -> u8 {
            self.0
        }
    };
}
outer!(struct Private);
outer!(pub struct Public);
mod m {
    outer!(pub(crate) struct Crate);
}
fn main() {
    println!("{} {} {} {}", Private(1).get(), Public(2).get(), m::Crate(3).get(), Private(4).get2());
}
