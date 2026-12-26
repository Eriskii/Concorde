use std::{ops::Sub, ptr::NonNull};

trait Left<T> { type Output: Dim; }
trait Right<T> { type Output: Dim; }
trait Dim: Sized + Sub<Self, Output = Self> + Left<D, Output = D>
    + Right<D, Output = D> + Right<Self::Other, Output = Self>
{
    type Other: Dim;
}
struct D;
impl Dim for D { type Other = D; }
impl Left<D> for D { type Output = D; }
impl Right<D> for D { type Output = D; }
impl Sub for D {
    type Output = D;
    fn sub(self, _: D) -> D { self }
}

#[cfg(not(invalid))]
fn at<T: Dim>(p: &NonNull<u8>) -> *mut u8 { unsafe { p.sub(0).as_ptr() } }

struct Other;
#[cfg(invalid)]
fn bad<T: Dim>(a: Other) -> D { a.sub(D) }

fn main() {}
