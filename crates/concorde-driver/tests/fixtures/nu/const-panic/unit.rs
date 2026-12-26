fn nonempty<T>() {
    const { assert!(std::mem::size_of::<T>() != 0) };
}
fn main() {
    nonempty::<u8>();
    #[cfg(bad)]
    nonempty::<()>();
}
