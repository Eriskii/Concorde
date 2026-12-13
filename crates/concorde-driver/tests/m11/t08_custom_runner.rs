// `#![test_runner]` and `#[test_case]` (custom test frameworks): the runner gets every test case, sorted by path, as
// the items themselves (fns and consts), and `#![reexport_test_harness_main]` names the harness's entry point.
#![feature(custom_test_frameworks)]
#![test_runner(crate::runner)]
#![reexport_test_harness_main = "harness_entry"]

pub trait Case {
    fn run(&self) -> u32;
    fn name(&self) -> &'static str;
}

impl Case for fn() -> u32 {
    fn run(&self) -> u32 {
        self()
    }
    fn name(&self) -> &'static str {
        "fn"
    }
}

pub struct Konst(&'static str, u32);

impl Case for Konst {
    fn run(&self) -> u32 {
        self.1
    }
    fn name(&self) -> &'static str {
        self.0
    }
}

fn runner(cases: &[&dyn Case]) {
    println!("{} cases", cases.len());
    let mut total = 0;
    for c in cases {
        let r = c.run();
        println!("{} -> {}", c.name(), r);
        total += r;
    }
    println!("total {total}");
}

#[test_case]
const SECOND: Konst = Konst("second", 20);

#[test_case]
const FIRST: Konst = Konst("first", 10);

mod more {
    #[test_case]
    pub const THIRD: crate::Konst = crate::Konst("third", 30);
}

#[allow(dead_code)]
fn calls_the_entry() {
    harness_entry();
}
