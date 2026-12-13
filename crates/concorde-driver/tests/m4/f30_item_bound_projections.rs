// Projections that item bounds normalize (TYPES.md rules 91-92), as in gimli's unwinder (`UnwindContext::reset`,
// `RegisterRuleMap::from_iter`): a field typed by a projection on a parameter (`ArrayVec<S::Stack>`) indexed through
// a `Deref` to `[A::Item]`, and a `for` loop over an adapter of `T::IntoIter` whose item is `T::Item`.
use std::ops::Deref;

pub trait Sealed {
    type Storage;
    fn new_storage() -> Self::Storage;
}
pub trait ArrayLike: Sealed {
    type Item;
    fn as_slice(s: &Self::Storage) -> &[Self::Item];
}
impl<T: Default + Copy, const N: usize> Sealed for [T; N] {
    type Storage = [T; N];
    fn new_storage() -> [T; N] {
        [T::default(); N]
    }
}
impl<T: Default + Copy, const N: usize> ArrayLike for [T; N] {
    type Item = T;
    fn as_slice(s: &[T; N]) -> &[T] {
        s
    }
}
pub struct ArrayVec<A: ArrayLike> {
    storage: A::Storage,
    len: usize,
}
impl<A: ArrayLike> Deref for ArrayVec<A> {
    type Target = [A::Item];
    fn deref(&self) -> &[A::Item] {
        &A::as_slice(&self.storage)[..self.len]
    }
}
pub trait Storage<T>: Sized {
    type Stack: ArrayLike<Item = Row<T, Self>>;
}
#[derive(Default, Clone, Copy)]
pub struct Row<T, S: Storage<T>> {
    v: Option<T>,
    s: Option<fn() -> S>,
}
impl<T: Copy, S: Storage<T>> Row<T, S> {
    fn is_default(&self) -> bool {
        self.v.is_none() && self.s.is_none()
    }
}
#[derive(Default, Clone, Copy)]
pub struct Heap;
impl Storage<u32> for Heap {
    type Stack = [Row<u32, Heap>; 4];
}
pub struct Ctx<T, S: Storage<T>> {
    stack: ArrayVec<S::Stack>,
}
impl<T: Copy, S: Storage<T>> Ctx<T, S> {
    fn first_is_default(&self) -> bool {
        self.stack[0].is_default()
    }
    fn count(&self) -> usize {
        self.stack.iter().filter(|r| r.is_default()).count()
    }
}

#[derive(Clone, Debug)]
struct Rule(u32);
impl Rule {
    fn ok(&self) -> bool {
        self.0 > 1
    }
}

fn weighted<'a, T>(iter: T) -> u32
where
    T: IntoIterator<Item = &'a (u8, Rule)>,
{
    let iter = iter.into_iter();
    let mut s = 0;
    for &(reg, ref rule) in iter.filter(|r| r.1.ok()) {
        s += reg as u32 * rule.0;
    }
    s
}

fn skipped<'a, T: IntoIterator<Item = &'a (u8, u32)>>(iter: T) -> u32 {
    let mut s = 0;
    for x in iter.into_iter().skip(1) {
        s += x.1;
    }
    s
}

fn main() {
    let c: Ctx<u32, Heap> = Ctx { stack: ArrayVec { storage: <[Row<u32, Heap>; 4] as Sealed>::new_storage(), len: 3 } };
    println!("{} {}", c.first_is_default(), c.count());
    let v = vec![(1u8, Rule(2)), (2, Rule(1)), (3, Rule(5))];
    println!("{}", weighted(&v));
    println!("{}", skipped(&[(1u8, 2u32), (2, 1), (3, 5)]));
}
