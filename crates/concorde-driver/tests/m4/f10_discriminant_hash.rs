// The discriminant type of an enum is its `repr` integer (`isize` without one): `mem::discriminant(..).hash()` and
// `#[derive(Hash)]` hash that many bytes, so hash values and the iteration order of hash maps keyed by such enums
// depend on it.
use std::cmp::Ordering;
use std::collections::HashMap;
use std::hash::{BuildHasherDefault, DefaultHasher, Hash, Hasher};
use std::mem;

#[derive(Hash, PartialEq, Eq, Clone, Copy, Debug, PartialOrd, Ord)]
#[repr(u8)]
enum Small {
    A = 1,
    B = 200,
    C,
}

#[derive(Hash, PartialEq, Eq, Clone, Copy, Debug, PartialOrd, Ord)]
#[repr(i16)]
enum Wide {
    Neg = -300,
    Zero = 0,
    Pos = 300,
}

#[derive(Hash, PartialEq, Eq, Clone, Copy, Debug)]
enum Plain {
    X,
    Y(u32),
    Z { a: u8 },
}

#[derive(Hash, PartialEq, Eq, Clone, Copy, Debug)]
#[repr(u64)]
enum Big {
    Lo = 1,
    Hi = 1 << 40,
}

#[derive(Hash, PartialEq, Eq, Clone, Copy, Debug)]
#[repr(C, u32)]
enum Tagged {
    One(u8),
    Two(u16),
}

#[derive(Hash, PartialEq, Eq, Clone, Copy, Debug)]
#[repr(C)]
enum CLike {
    P,
    Q,
}

fn h<T: Hash + ?Sized>(t: &T) -> u64 {
    let mut s = DefaultHasher::new();
    t.hash(&mut s);
    s.finish()
}

fn main() {
    for o in [Ordering::Less, Ordering::Equal, Ordering::Greater] {
        println!("{:?}: discriminant {:x}, value {:x}", o, h(&mem::discriminant(&o)), h(&o));
    }
    for s in [Small::A, Small::B, Small::C] {
        println!("{:?}: {:x} {:x} {}", s, h(&mem::discriminant(&s)), h(&s), s as u8);
    }
    for w in [Wide::Neg, Wide::Zero, Wide::Pos] {
        println!("{:?}: {:x} {:x}", w, h(&mem::discriminant(&w)), h(&w));
    }
    for p in [Plain::X, Plain::Y(7), Plain::Z { a: 3 }] {
        println!("{:?}: {:x} {:x}", p, h(&mem::discriminant(&p)), h(&p));
    }
    for b in [Big::Lo, Big::Hi] {
        println!("{:?}: {:x} {:x}", b, h(&mem::discriminant(&b)), h(&b));
    }
    for t in [Tagged::One(1), Tagged::Two(2)] {
        println!("{:?}: {:x} {:x}", t, h(&mem::discriminant(&t)), h(&t));
    }
    for c in [CLike::P, CLike::Q] {
        println!("{:?}: {:x} {:x}", c, h(&mem::discriminant(&c)), h(&c));
    }
    // Iteration order of a map with a fixed hasher follows the hashes.
    let mut m: HashMap<Small, u32, BuildHasherDefault<DefaultHasher>> = HashMap::default();
    let mut n: HashMap<(Ordering, Wide), u32, BuildHasherDefault<DefaultHasher>> = HashMap::default();
    for (i, s) in [Small::C, Small::A, Small::B].into_iter().enumerate() {
        m.insert(s, i as u32);
    }
    for (i, o) in [Ordering::Greater, Ordering::Less, Ordering::Equal].into_iter().enumerate() {
        for (j, w) in [Wide::Pos, Wide::Neg, Wide::Zero].into_iter().enumerate() {
            n.insert((o, w), (i * 3 + j) as u32);
        }
    }
    println!("{:?}", m.iter().collect::<Vec<_>>());
    println!("{:?}", n.iter().collect::<Vec<_>>());
    let mut v = vec![Small::C, Small::A, Small::B];
    v.sort();
    let mut w = vec![Wide::Pos, Wide::Neg, Wide::Zero];
    w.sort();
    println!("{:?} {:?} {:?}", v, w, Small::B.cmp(&Small::A));
}
