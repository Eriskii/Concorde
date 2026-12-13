// `any::try_as_dyn` / `try_as_dyn_mut`: the `#[rustc_comptime]` `trait_info_of_trait_type_id` never runs as code; the
// call `type_id::<T>().trait_info_of::<U>()` is the vtable of `T` as `U` when `T` is sized and implements `U`'s traits.
#![feature(try_as_dyn)]
use std::fmt::Debug;

trait Named {
    fn name(&self) -> String;
}
impl Named for u8 {
    fn name(&self) -> String {
        format!("u8 {self}")
    }
}

fn show<T: ?Sized + 'static>(t: &T) -> String {
    match std::any::try_as_dyn::<T, dyn Debug>(t) {
        Some(d) => format!("{d:?}"),
        None => "no Debug".to_string(),
    }
}

fn named<T: 'static>(t: &mut T) -> Option<String> {
    std::any::try_as_dyn_mut::<T, dyn Named + Send>(t).map(|n| n.name())
}

struct Opaque;

fn main() {
    println!("{} {} {}", show(&7u32), show(&Opaque), show("str"));
    println!("{:?} {:?}", named(&mut 3u8), named(&mut 3u16));
    let v = vec![1, 2];
    println!("{}", show(&v));
}
