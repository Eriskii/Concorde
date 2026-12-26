fn size<T>() -> usize {
    const {
        let n = std::mem::size_of::<T>();
        assert!(n > 0, "zero-sized type");
        n
    }
}
fn main() {
    assert_eq!(size::<u64>(), 8);
    #[cfg(bad)]
    let _ = size::<()>();
}
