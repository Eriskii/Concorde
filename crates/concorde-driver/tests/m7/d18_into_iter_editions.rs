//@ editions: 2024
// `array.into_iter()` iterates references before 2021 and values from 2021; `boxed_slice.into_iter()` references
// before 2024 and values in 2024. Either way the elements are dropped, at different times. (2018 and 2021 differ: the
// checker's method probe has no edition and always takes `IntoIterator` by value.)
#![allow(array_into_iter, boxed_slice_into_iter)]
struct D(&'static str);
impl Drop for D {
    fn drop(&mut self) {
        println!("drop {}", self.0);
    }
}

fn main() {
    println!("array");
    [D("a0"), D("a1")].into_iter().for_each(|d| println!("item {}", d.0));
    println!("after array");
    println!("boxed slice");
    let b: Box<[D]> = vec![D("b0"), D("b1")].into_boxed_slice();
    b.into_iter().for_each(|d| println!("item {}", d.0));
    println!("after boxed slice");
    println!("end");
}
