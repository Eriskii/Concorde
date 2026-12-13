// A false `#[cfg]` that an expression macro's expansion starts with removes the call where it stands (an array element,
// an argument), as rustc's optional expressions do: bitflags' `__bitflags_expr_safe_attrs!` expands to
// `#[cfg(..)] { Flag::new(..) }` in its `FLAGS` array (tempfile through rustix). The expansion hangs off the call, after
// the arena's other nodes: the removal's range ran backwards ("slice index starts at .. but ends at ..").
macro_rules! with_attrs {
    ($(#[$m:meta])* { $e:expr }) => { $(#[$m])* { $e } };
}
macro_rules! flag {
    ({ named: { $($n:tt)* } }) => { $($n)* };
}
const ALL: &[u32] = &[
    with_attrs!(#[cfg(any())] { 1 }),
    with_attrs!(#[cfg(all())] { 2 }),
    flag!({ named: { with_attrs!(#[cfg(any())] { 4 }) } }),
    flag!({ named: { with_attrs!(#[cfg(unix)] #[allow(unused)] { 8 }) } }),
    with_attrs!(#[allow(unused)] #[cfg(not(unix))] { 16 }),
];
fn sum(v: &[u32]) -> u32 {
    v.iter().sum()
}
fn main() {
    let v = [with_attrs!(#[cfg(any())] { 1 }), with_attrs!(#[cfg(all())] { 2 }), 3];
    let mut t = 0;
    with_attrs!(#[cfg(any())] { t += 100 });
    with_attrs!(#[cfg(all())] { t += 1000 });
    println!("{:?} {:?} {} {}", ALL, v, sum(&[with_attrs!(#[cfg(any())] { 5 }), 6]), t);
}
