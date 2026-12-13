use bitflags::bitflags;

bitflags! {
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
    pub struct Perm: u32 {
        const READ = 0b0001;
        const WRITE = 0b0010;
        const EXEC = 0b0100;
        const RW = Self::READ.bits() | Self::WRITE.bits();
    }
}

bitflags! {
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    struct Small: u8 {
        const A = 1;
        const B = 1 << 7;
    }
}

fn main() {
    let p = Perm::READ | Perm::EXEC;
    println!("{:?} bits={} contains(READ)={} contains(RW)={}", p, p.bits(), p.contains(Perm::READ), p.contains(Perm::RW));
    let q = p ^ Perm::RW;
    println!("{:?} {:?} {:?}", q, !q, q & Perm::WRITE);
    println!("{:?}", Perm::from_bits(0b1000));
    println!("{:?}", Perm::from_bits_truncate(0b1111));
    println!("{:?}", Perm::from_name("WRITE"));
    for (name, f) in Perm::all().iter_names() {
        println!("{name} {}", f.bits());
    }
    let mut s = Small::empty();
    s.insert(Small::B);
    s.toggle(Small::A);
    println!("{:?} {} {}", s, s.is_all(), Small::all().bits());
    let mut text = String::new();
    bitflags::parser::to_writer(&(Perm::RW | Perm::EXEC), &mut text).unwrap();
    println!("{text} {:?}", bitflags::parser::from_str::<Perm>("READ | EXEC"));
}
