// 128-bit niches (`Option<NonZero<u128>>`) and the integer logarithms built on them, at values whose low 64 bits are
// zero. Each line is compared with rustc's build.
use std::hint::black_box as bb;
use std::num::NonZero;

#[derive(Debug, Clone, Copy)]
enum Wide {
    A(NonZero<u128>),
    B,
    C,
}

#[derive(Debug, Clone, Copy, PartialEq)]
#[repr(u128)]
enum Big {
    A = 1 << 64,
    B = 5,
    C = (1 << 64) + 5,
}

#[derive(Debug, Clone, Copy)]
#[repr(i128)]
enum Signed {
    X(u8) = -1,
    Y = 1 << 70,
}

fn main() {
    for e in [Big::A, Big::B, Big::C] {
        let e = bb(e);
        println!("{:?} {} {}", e, e as u128, matches!(e, Big::C));
    }
    for s in [Signed::X(3), Signed::Y] {
        println!("{:?}", bb(s));
    }
    for v in [1u128, 1 << 64, (1 << 64) + 3, 1 << 100, u128::MAX] {
        let n = NonZero::new(bb(v));
        let m: Option<NonZero<i128>> = NonZero::new(bb(v as i128));
        println!("{:?} {} {:?}", n, n.is_some(), m.map(|x| x.get()));
        println!("{} {:?} {} {:?}", bb(v).ilog2(), bb(v).checked_ilog2(), bb(v).ilog10(), bb(v).checked_ilog(7));
        let w = match n {
            Some(x) => Wide::A(x),
            None => Wide::B,
        };
        println!("{:?} {}", w, std::mem::size_of::<Wide>());
    }
    let ws = [Wide::B, Wide::C, Wide::A(NonZero::new(bb(1u128 << 64)).unwrap())];
    for w in ws {
        println!("{:?}", bb(w));
    }
    let o: Option<NonZero<u128>> = bb(None);
    println!("{:?} {}", o, std::mem::size_of::<Option<NonZero<u128>>>());
}
