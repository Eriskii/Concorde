#[derive(Clone, Copy, Debug)]
pub(crate) struct Padding<T: Copy>(T);
impl<T: Copy> Padding<T> {
    pub(crate) const fn new(v: T) -> Self {
        Padding(v)
    }
}
pub(crate) const fn cast(x: u64) -> u32 {
    x as u32 + 1
}
pub mod deeper;
