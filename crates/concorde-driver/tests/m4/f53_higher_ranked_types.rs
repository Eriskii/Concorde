// Higher-ranked fn pointer and trait object types are types of their own (`for<'a> fn(&'a u8)` is not
// `fn(&'static u8)`): the binder signature of `FN_PTR` / `DYN` types (concorde-ty `binder.rs`, the header kernel
// `binder.metal`, bodies' `lower_ty.rs`). `TypeId` and `type_name` tell them apart, the same type written in a header and
// in a body is one type, impls for both are selected as rustc's leak check selects them, and a cast from one to the
// other (subtyping in rustc) keeps the value (tests/ui type-id-higher-rank, subtyping-impacts-selection-1,
// leak-check-in-selection-1, any-lifetime-escape-higher-rank, type-name-basic).
#![allow(coherence_leak_check)]
use std::any::{Any, TypeId, type_name};

struct Holder<'x> {
    hr: for<'a> fn(&'a u8) -> &'a u8,
    elided: fn(&u8) -> &u8,
    fixed: fn(&'x u8) -> &'x u8,
    obj: Box<dyn Fn(&u8) -> u8>,
}

trait Which {
    fn which(&self) -> &'static str;
}
impl Which for fn(&'static u8) {
    fn which(&self) -> &'static str {
        "static"
    }
}
impl Which for for<'a> fn(&'a u8) {
    fn which(&self) -> &'static str {
        "higher-ranked"
    }
}

struct Foo<T: 'static>(T);
trait GetInner {
    type Assoc;
    fn get(&mut self) -> Self::Assoc;
}
impl GetInner for Foo<fn(&'static u8)> {
    type Assoc = String;
    fn get(&mut self) -> String {
        String::from("from the static impl")
    }
}
impl GetInner for Foo<for<'a> fn(&'a u8)> {
    type Assoc = [usize; 3];
    fn get(&mut self) -> [usize; 3] {
        [7; 3]
    }
}

fn id_u8(x: &u8) -> &u8 {
    x
}
fn useful(_: &u8) {}

fn lower(hr: Box<Foo<for<'a> fn(&'a u8)>>) -> Box<dyn GetInner<Assoc = String>> {
    let lr = hr as Box<Foo<fn(&'static u8)>>;
    lr as Box<dyn GetInner<Assoc = String>>
}

fn id_of<T: Any + ?Sized>(_: &T) -> TypeId {
    TypeId::of::<T>()
}

trait Tr<'a> {}
struct St<'a>(#[allow(dead_code)] &'a ());

fn main() {
    // Bare fns: which positions the pointer's own binder binds, up to renaming.
    let a = TypeId::of::<fn(&'static isize, &'static isize)>();
    let b = TypeId::of::<for<'a> fn(&'static isize, &'a isize)>();
    let c = TypeId::of::<for<'a, 'b> fn(&'a isize, &'b isize)>();
    let d = TypeId::of::<for<'a, 'b> fn(&'b isize, &'a isize)>();
    println!("{} {} {} {} {}", a != b, a != c, b != c, c == d, c == TypeId::of::<fn(&isize, &isize)>());
    let e = TypeId::of::<for<'a> fn(fn(&'a isize) -> &'a isize)>();
    let f = TypeId::of::<fn(for<'a> fn(&'a isize) -> &'a isize)>();
    println!("{} {}", e != f, f == TypeId::of::<fn(fn(&isize) -> &isize)>());
    let g = TypeId::of::<for<'a> fn(&'a dyn Tr<'a>) -> St<'a>>();
    let h = TypeId::of::<for<'a> fn(&'a dyn Tr<'a>) -> St<'static>>();
    let i = TypeId::of::<for<'a, 'b> fn(&'a dyn Tr<'b>) -> St<'b>>();
    println!("{} {} {}", g != h, g != i, h != i);
    println!("{}", TypeId::of::<fn(&u8) -> St>() == TypeId::of::<for<'a> fn(&'a u8) -> St<'a>>());
    // Trait objects.
    let p = TypeId::of::<Box<dyn Fn(&'static isize)>>();
    let q = TypeId::of::<Box<dyn for<'a> Fn(&'a isize)>>();
    println!("{} {}", p != q, q == TypeId::of::<Box<dyn Fn(&isize)>>());
    // The same types written in a struct's fields (lowered on the GPU) and here.
    let x: &'static u8 = &5;
    let holder: Holder<'static> = Holder { hr: id_u8, elided: id_u8, fixed: id_u8, obj: Box::new(|v| *v + 1) };
    println!(
        "{} {} {} {}",
        id_of(&holder.hr) == TypeId::of::<fn(&u8) -> &u8>(),
        id_of(&holder.elided) == TypeId::of::<for<'a> fn(&'a u8) -> &'a u8>(),
        id_of(&holder.fixed) == TypeId::of::<fn(&'static u8) -> &'static u8>(),
        id_of(&holder.fixed) == TypeId::of::<fn(&u8) -> &u8>(),
    );
    println!("{} {} {} {}", (holder.hr)(x), (holder.elided)(x), (holder.fixed)(x), (holder.obj)(x));
    // `type_name` prints a bound region as `'_`.
    println!("{}", type_name::<fn(&'static u32)>());
    println!("{}", type_name::<for<'a> fn(&'a u32) -> &'a u32>());
    println!("{}", type_name::<for<'a> fn(for<'b> fn(&'a u32, &'b u32))>());
    // Selection: the impl whose self type has the same binder.
    let hr: for<'a> fn(&'a u8) = useful;
    let st: fn(&'static u8) = useful;
    println!("{} {}", hr.which(), st.which());
    // A cast to the other type (subtyping) selects the other impl.
    drop(Box::new(Foo(useful as fn(&'static u8))) as Box<dyn GetInner<Assoc = String>>);
    let mut arr = Box::new(Foo(useful as fn(&u8))) as Box<dyn GetInner<Assoc = [usize; 3]>>;
    println!("{:?}", arr.get());
    let mut s = lower(Box::new(Foo(useful)));
    println!("{}", s.get());
    // `Any` cannot launder a higher-ranked type into another.
    let boxed: Box<dyn Any> = Box::new(id_u8 as fn(&u8) -> &u8);
    println!(
        "{} {}",
        boxed.downcast_ref::<fn(&'static u8) -> &'static u8>().is_none(),
        boxed.downcast_ref::<for<'a> fn(&'a u8) -> &'a u8>().is_some()
    );
}
