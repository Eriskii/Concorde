// anyhow's type-erased error (`object_ref`): `Ref::from_raw(NonNull::new_unchecked(addr_of!((*p)._object).cast_mut()))`
// returned as a `Ref<dyn Display>`. rustc checks the argument first (a `*mut E`) and unsizes it; the checker met the
// raw pointer coercion before the field was typed (the base's type is a projection, `<Imp<E> as CastTo>::Target`) and
// unified both unknown pointees, so the object type later became the field's: a thin pointer read as a fat one, and a
// SIGSEGV when the error was printed. Raw pointer coercions with both pointees unknown now wait for the source.
use std::fmt::{self, Display};
use std::marker::PhantomData;
use std::ptr::{self, NonNull};

trait CastTo {
    type Target;
}

impl<T> CastTo for T {
    type Target = T;
}

#[repr(transparent)]
struct Ref<'a, T: ?Sized> {
    ptr: NonNull<T>,
    lifetime: PhantomData<&'a T>,
}

impl<T: ?Sized> Clone for Ref<'_, T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T: ?Sized> Copy for Ref<'_, T> {}

impl<'a, T: ?Sized> Ref<'a, T> {
    fn new(r: &'a T) -> Self {
        Ref { ptr: NonNull::from(r), lifetime: PhantomData }
    }
    fn from_raw(ptr: NonNull<T>) -> Self {
        Ref { ptr, lifetime: PhantomData }
    }
    fn cast<U: CastTo>(self) -> Ref<'a, U::Target> {
        Ref { ptr: self.ptr.cast(), lifetime: PhantomData }
    }
    fn as_ptr(self) -> *const T {
        self.ptr.as_ptr().cast_const()
    }
    unsafe fn deref(self) -> &'a T {
        unsafe { &*self.ptr.as_ptr() }
    }
}

struct VTable {
    object_ref: unsafe fn(Ref<Imp>) -> Ref<dyn Display>,
}

#[repr(C)]
struct Imp<E = ()> {
    vtable: &'static VTable,
    tag: u64,
    object: E,
}

unsafe fn object_ref<E: Display + 'static>(e: Ref<Imp>) -> Ref<dyn Display> {
    let unerased = e.cast::<Imp<E>>();
    Ref::from_raw(unsafe { NonNull::new_unchecked(ptr::addr_of!((*unerased.as_ptr()).object).cast_mut()) })
}

struct Context {
    what: String,
    code: u32,
}

impl Display for Context {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "{} (code {})", self.what, self.code)
    }
}

fn erase<E: Display + 'static>(e: E) -> Box<Imp<E>> {
    let vtable = &VTable { object_ref: object_ref::<E> };
    Box::new(Imp { vtable, tag: 7, object: e })
}

fn show(b: &Imp) -> String {
    let r = unsafe { (b.vtable.object_ref)(Ref::new(b)) };
    format!("{} [{}]", unsafe { r.deref() }, b.tag)
}

fn main() {
    let a = erase(Context { what: "parsing \"x\"".to_string(), code: 13 });
    let b = erase(String::from("plain 42"));
    let c = erase(3.5f64);
    for imp in [Ref::new(&*a).cast::<Imp>(), Ref::new(&*b).cast::<Imp>(), Ref::new(&*c).cast::<Imp>()] {
        println!("{}", show(unsafe { imp.deref() }));
    }
}
