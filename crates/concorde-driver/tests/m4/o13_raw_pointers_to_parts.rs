use std::hint::black_box as bb;
use std::mem::{MaybeUninit, offset_of};
#[repr(C)] #[derive(Clone, Copy, Debug, PartialEq)] struct In { a: u32, b: u32 }
#[repr(C)] #[derive(Clone, Copy, Debug, PartialEq)] struct S { x: u64, y: In, z: [u16; 4], w: f64 }
fn new(k: u64) -> S { S { x: k, y: In { a: k as u32 + 1, b: 2 }, z: [k as u16, 4, 5, 6], w: 1.5 } }
// The pointer comes from the whole object: moving around in it is allowed.
#[inline(never)] fn whole(k: u64) -> S { let mut s = new(k); let p = &raw mut s; unsafe { let q = (&raw mut (*p).y.b).cast::<u8>().sub(offset_of!(S, y) + 4).cast::<S>(); (*q).x += 10; (*q).w *= 2.0; } s }
// A raw pointer to a field of a local, moved to its neighbours.
#[inline(never)] fn field(k: u64) -> S { let mut s = new(k); let p = &raw mut s.y; unsafe { let q = p.byte_sub(offset_of!(S, y)).cast::<S>(); (*q).x = (*q).x * 3 + 1; (*q).z[1] = (*q).y.a as u16; } s }
#[inline(never)] fn array(k: usize) -> [u32; 8] { let mut a = [k as u32; 8]; let p = &raw mut a[3]; unsafe { for i in 0..4 { *p.add(i) += i as u32; *p.sub(i % 4) ^= 7; } } a }
#[inline(never)] fn tuple(k: u64) -> (u64, u64, u64) { let mut t = (k, k + 1, k + 2); let p = &raw mut t.1; let d = offset_of!((u64, u64, u64), 0) as isize - offset_of!((u64, u64, u64), 1) as isize; unsafe { *p.byte_offset(d) = 99; *p += 1 } t }
#[inline(never)] fn read(k: u64) -> u64 { let s = new(k); let p = &raw const s.z[2]; unsafe { let q = p.byte_sub(offset_of!(S, z) + 4).cast::<S>(); (*q).x + (*q).y.a as u64 + (*q).w as u64 } }
#[inline(never)] fn uninit(k: u64) -> S { let mut m = MaybeUninit::<S>::uninit(); let p = m.as_mut_ptr(); unsafe { (&raw mut (*p).x).write(k); (&raw mut (*p).y).write(In { a: 1, b: 2 }); (&raw mut (*p).z).write([9; 4]); (&raw mut (*p).w).write(0.5); m.assume_init() } }
#[inline(never)] fn escape(k: u64) -> S { let mut s = new(k); let p = bb(&raw mut s.y.b); unsafe { let q = p.byte_sub(offset_of!(S, y) + 4).cast::<S>(); (*q).x ^= 0xff; (*q).z = [1; 4]; } s }
#[inline(never)] fn copied(k: u64) -> (S, S) { let mut s = new(k); let p = &raw mut s.y; let t = s; unsafe { (*p.byte_sub(8).cast::<S>()).x = 5; *p.cast::<u32>().add(3) = 0x10002; } (s, t) }
#[inline] fn owner(l: *mut In) -> *mut S { unsafe { l.byte_sub(offset_of!(S, y)).cast() } }
#[inline(never)] fn inlined(k: u64) -> S { let mut s = new(k); let l = &raw mut s.y; for i in 0..k { unsafe { (*owner(l)).x += i; (*owner(l)).z[(i & 3) as usize] += 1; } } s }
fn main() { for k in [1u64, 7, 20] { println!("{:?}\n{:?}\n{:?} {:?} {}\n{:?}\n{:?}\n{:?}\n{:?}", whole(bb(k)), field(bb(k)), array(bb(k as usize)), tuple(bb(k)), read(bb(k)), uninit(bb(k)), escape(bb(k)), copied(bb(k)), inlined(bb(k))); } }
