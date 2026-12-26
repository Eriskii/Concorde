use std::mem::size_of;

trait Convert { type Item; }
trait Has { type X; }
impl Has for () { type X = u32; }
impl Convert for u32 { type Item = [u8; 64]; }
impl Convert for usize { type Item = usize; }

fn width<T: Convert>() -> usize
where
    <() as Has>::X: Convert<Item = [u8; 64]>,
{
    size_of::<T::Item>()
}

#[cfg(invalid)]
fn bad<T: Convert>(v: T::Item) -> usize
where
    <() as Has>::X: Convert<Item = [u8; 64]>,
{
    v.len()
}

fn main() {
    assert_eq!(width::<u32>(), 64);
    assert_eq!(width::<usize>(), size_of::<usize>());
    println!("{}", width::<usize>());
}
