// The where-clauses of a selected impl are obligations too (rustc's nested obligations): comparing a `Vec<usize>`
// with an array literal selects `impl PartialEq<[U; N]> for Vec<T, A> where T: PartialEq<U>`, and `usize:
// PartialEq<{integer}>` decides the literal's type (it fell back to i32, and no `SlicePartialEq<i32>` for `usize`
// exists).
fn main() {
    let mut v = vec![0, 1, 2];
    v.push(v.len());
    println!("{}", v == [0, 1, 2, 3]);
    let w: Vec<u8> = vec![1, 2];
    println!("{} {}", w == [1, 2], w != [1, 3]);
    let x: Vec<_> = (0..5).collect();
    let expected: &[usize] = &[0, 1, 2, 3, 4];
    println!("{}", x == expected);
    let big: Vec<u64> = vec![1 << 40, 7];
    println!("{}", big[..] == [1 << 40, 7]);
    assert_eq!(v, [0, 1, 2, 3]);
}
