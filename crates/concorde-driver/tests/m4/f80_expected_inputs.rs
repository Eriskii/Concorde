// A call's expected type gives the expected types of its arguments (rustc's `expected_inputs_for_expected_output`):
// each argument is checked and coerced against its expected input, then the callee's formal input is that type
// (`docs/TYPES.md` rule 720). anyhow's `object_ref` returns `Ref::from_raw(NonNull::new_unchecked(p as *mut E))` as
// `Ref<dyn StdError>`: the expected `Ref<dyn StdError>` gives `new_unchecked` the expected `*mut dyn StdError`, so the
// thin pointer unsizes there; the checker had made the `T` of `NonNull<T>` the argument's and the object's at once (a
// type mismatch it did not report) and passed the thin pointer as a fat one (SIGBUS at run time), and
// `Ref::from_raw(NonNull::from(x))` failed with "cannot resolve From::from <NonNull<dyn Display>, &u32>". The instance
// a call gets shows through `type_name`: `show(Box::new(5u32))` against `Box<dyn Display>` is `show::<Box<dyn
// Display>>`, through block tails, `if` / `match` arms, array and tuple elements, `vec!`, borrows, fields, returns,
// methods and constructors; an unsized expected input (`Box::new(x)` against `Box<dyn Display>`, `&show(5)` against
// `&dyn Display`) expects nothing, and an output that cannot meet the expectation (a turbofish, a receiver) gives none.
use std::any::type_name;
use std::fmt::{self, Debug, Display};
use std::ptr::{self, NonNull};

trait StdError: Display {}

struct Ref<T: ?Sized> {
    ptr: NonNull<T>,
}
impl<T: ?Sized> Ref<T> {
    fn from_raw(ptr: NonNull<T>) -> Self {
        println!("from_raw {}", type_name::<T>());
        Ref { ptr }
    }
    fn from_raw2(ptr: NonNull<T>) -> Ref<T> {
        Ref { ptr }
    }
}

#[repr(C)]
struct Imp<E = ()> {
    tag: usize,
    object: E,
}

fn object_ref<E: StdError + 'static>(p: NonNull<Imp>) -> Ref<dyn StdError> {
    let u = p.cast::<Imp<E>>();
    Ref::from_raw(unsafe { NonNull::new_unchecked(ptr::addr_of!((*u.as_ptr()).object) as *mut E) })
}

fn object_ref2<E: StdError + 'static>(p: NonNull<Imp>) -> Ref<dyn StdError> {
    let u = p.cast::<Imp<E>>();
    let q = unsafe { NonNull::new_unchecked(ptr::addr_of!((*u.as_ptr()).object) as *mut E) };
    Ref::from_raw(q)
}

struct Msg(String);
impl Display for Msg {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str(&self.0)
    }
}
impl StdError for Msg {}

fn from_ref(x: &u32) -> Ref<dyn Display> {
    Ref::from_raw2(NonNull::from(x))
}

fn show<T>(x: T) -> T {
    println!("show {}", type_name::<T>());
    x
}

fn opt<T>(x: T) -> Option<T> {
    println!("opt {}", type_name::<T>());
    Some(x)
}

fn pair<A, B>(a: A, b: B) -> (A, B) {
    println!("pair {} {}", type_name::<A>(), type_name::<B>());
    (a, b)
}

struct Holder<T: ?Sized>(Box<T>);
fn mk<T: ?Sized>(b: Box<T>) -> Holder<T> {
    println!("mk {}", type_name::<T>());
    Holder(b)
}

struct W;
impl W {
    fn id<T>(&self, x: T) -> T {
        println!("W::id {}", type_name::<T>());
        x
    }
}

struct S {
    b: Box<dyn Display>,
}

fn ret(c: bool) -> Box<dyn Display> {
    if c {
        return show(Box::new(7u16));
    }
    show(Box::new('r'))
}

fn tail_match(n: u8) -> Box<dyn Display> {
    match n {
        0 => show(Box::new(0u8)),
        1 => show(Box::new("one")),
        _ => Box::new(n),
    }
}

fn main() {
    let bx: Box<Imp<Msg>> = Box::new(Imp { tag: 7, object: Msg("hello".into()) });
    let raw: NonNull<Imp> = NonNull::from(Box::leak(bx)).cast();
    println!("tag {}", unsafe { raw.as_ref().tag });
    let d = object_ref2::<Msg>(raw);
    println!("{}", unsafe { d.ptr.as_ref() });
    let d = object_ref::<Msg>(raw);
    println!("{}", unsafe { d.ptr.as_ref() });
    let v = 5u32;
    let r = from_ref(&v);
    println!("{}", unsafe { r.ptr.as_ref() });

    let b: Box<dyn Display> = show(Box::new(5u32));
    println!("{b}");
    let b = show(Box::new(6u32));
    let c: Box<dyn Display> = b;
    println!("{c}");
    let b: Box<dyn Display> = Box::new(5u32);
    println!("{b}");
    let o: Option<Box<dyn Display>> = opt(Box::new(3i8));
    println!("{}", o.unwrap());
    let h: Holder<[u8]> = mk(Box::new([1, 2, 3]));
    println!("{:?}", h.0);
    let c = std::env::args().count() > 5;
    let b: Box<dyn Display> = if c { show(Box::new(1u8)) } else { show(Box::new("x")) };
    println!("{b}");
    let b: Box<dyn Display> = { show(Box::new(2i64)) };
    println!("{b}");
    let p: (Box<dyn Display>, Box<dyn Debug>) = pair(Box::new(1), Box::new(2));
    println!("{} {:?}", p.0, p.1);
    println!("{}", ret(true));
    println!("{}", ret(false));
    for n in 0..3 {
        println!("{}", tail_match(n));
    }
    let s = S { b: show(Box::new(1.5f32)) };
    println!("{}", s.b);
    let b: Box<dyn Display> = show::<Box<u8>>(Box::new(1));
    println!("{b}");
    let v = Some(Box::new(1u8));
    let x: Box<dyn Display> = v.unwrap_or(Box::new(2u8));
    println!("{x}");
    let w = W;
    let b: Box<dyn Display> = w.id(Box::new(9u64));
    println!("{b}");
    let x = 11u32;
    let r: Ref<dyn Display> = Ref::from_raw(NonNull::from(&x));
    println!("{}", unsafe { r.ptr.as_ref() });
    let r: Ref<dyn Debug> = Ref::from_raw(unsafe { NonNull::new_unchecked(&x as *const u32 as *mut u32) });
    println!("{:?}", unsafe { r.ptr.as_ref() });
    let v: Vec<Box<dyn Display>> = vec![show(Box::new(1u8)), Box::new(2u16)];
    for x in &v {
        println!("{x}");
    }
    let a: [Box<dyn Display>; 2] = [show(Box::new(3u8)), show(Box::new(4u16))];
    for x in &a {
        println!("{x}");
    }
    let r: Result<Box<dyn Display>, ()> = Ok(show(Box::new(5u8)));
    println!("{}", r.unwrap());
    let t: (Box<dyn Display>, u8) = (show(Box::new(1u16)), 2);
    println!("{} {}", t.0, t.1);
    let r: &dyn Display = &show(5u32);
    println!("{r}");
    let r: &Box<dyn Display> = &show(Box::new(6u8));
    println!("{r}");
    let r: &[u8] = &show([1u8, 2]);
    println!("{r:?}");
}
