//@ edition: 2018
// A `macro_rules!` defined in a block is visible in that block only (url's `check_invariants` defines an `assert!` that
// returns an `Err`; its `restore_already_parsed_fragment` after it calls std's): the textual scope ended at the module, so
// the other method took the local macro ("layout of Result<_, String>: inference variable").
struct U {
    s: String,
    f: Option<u32>,
}
impl U {
    fn check(&self) -> Result<(), String> {
        macro_rules! assert {
            ($x: expr) => {
                if !$x {
                    return Err(format!("!( {} ) for {:?}", stringify!($x), self.s));
                }
            };
        }
        assert!(self.s.len() > 1);
        assert!(self.f.is_some());
        Ok(())
    }
    fn restore(&mut self, v: Option<u32>) {
        if let Some(v) = v {
            assert!(self.f.is_none());
            self.f = Some(v);
        }
    }
}
fn main() {
    let mut u = U { s: "x".into(), f: None };
    println!("{:?}", u.check());
    u.s.push('y');
    println!("{:?}", u.check());
    u.restore(Some(3));
    println!("{:?}", u.check());
    let r = std::panic::catch_unwind(move || {
        let mut u = u;
        u.restore(Some(4))
    });
    println!("{}", r.is_err());
}
