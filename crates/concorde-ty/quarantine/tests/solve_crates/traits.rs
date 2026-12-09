// A crate for the solver tests: every kind of impl candidate in a few lines. Only headers are read, so bodies are
// stubs. Compare `tests/solve_*.rs`.
#![feature(specialization)]

pub trait Animal {
    fn name(&self) -> u32;
    fn legs(&self) -> u32 {
        4
    }
}
pub struct Dog;
pub struct Bird<T>(pub T);
impl Animal for Dog {
    fn name(&self) -> u32 {
        1
    }
}
impl<T> Animal for Bird<T> {
    fn name(&self) -> u32 {
        2
    }
    fn legs(&self) -> u32 {
        2
    }
}

pub trait Shape {
    type Out;
    fn area(&self) -> Self::Out;
}
pub struct Sq(pub i32);
pub struct Wrap<T>(pub T);
impl Shape for Sq {
    type Out = i32;
    fn area(&self) -> i32 {
        self.0
    }
}
impl<T: Shape> Shape for Wrap<T> {
    type Out = (T::Out, T::Out);
    fn area(&self) -> (T::Out, T::Out) {
        loop {}
    }
}
impl<T: Shape> Shape for &T {
    type Out = T::Out;
    fn area(&self) -> T::Out {
        loop {}
    }
}
impl Shape for () {
    type Out = ();
    fn area(&self) {}
}

// A blanket impl over another trait, with a where clause.
pub trait Describe {
    fn describe(&self) -> u32;
}
impl<T: Animal> Describe for T {
    fn describe(&self) -> u32 {
        self.name()
    }
}

// Specialization: a default impl for everything, a more specific one for u8 and one for Vec<T> with a bound.
pub trait Spec {
    type Tag;
    fn f(&self) -> u32 {
        0
    }
}
impl<T> Spec for T {
    default type Tag = ();
    default fn f(&self) -> u32 {
        1
    }
}
impl Spec for u8 {
    type Tag = u8;
    fn f(&self) -> u32 {
        2
    }
}
impl<T: Animal> Spec for Vec<T> {
    type Tag = Vec<T>;
    fn f(&self) -> u32 {
        3
    }
}

// Overlapping headers told apart by their where clauses (winnowing by nested obligations).
pub trait Pick {
    fn pick(&self) -> u32;
}
impl<T: Animal> Pick for T {
    fn pick(&self) -> u32 {
        1
    }
}
impl<T: Shape> Pick for Wrap<T> {
    fn pick(&self) -> u32 {
        2
    }
}

// Impl parameters bound only through a projection predicate.
pub trait Mapper<I> {
    type Mapped;
}
pub struct Fst;
impl<I: Shape, B> Mapper<I> for Fst
where
    I: Shape<Out = B>,
{
    type Mapped = B;
}

pub trait Marker {}
impl !Marker for Dog {}
