// Items in newer syntax the front lost or rejected (tests/ui: "no `main`"): `type const` associated and free consts
// (min_generic_const_args), contract clauses between a signature and its body (contracts_internals, checks off: rustc
// evaluates nothing of them), externally implementable items (an `#[eii]` fn or static, implemented by `#[name]` or
// `#[path::name]`, a default body, `#[track_caller]` taken by the implementation), and the entry point being the
// root module's `main`, not a `main` of a nested module or impl that comes first.
#![feature(min_generic_const_args, contracts_internals, extern_item_impls)]
#![allow(incomplete_features, dead_code, internal_features)]

use std::panic::Location;
use std::sync::atomic::{AtomicU32, Ordering};

mod first {
    pub fn main() {
        println!("not the entry point");
    }
}

struct Early;
impl Early {
    fn main() {
        println!("not the entry point either");
    }
}

trait Limits {
    type const MAX: u32;
    const MIN: u32 = 0;
}

struct Small;
impl Limits for Small {
    type const MAX: u32 = 10;
}

type const TOP: usize = 3;

fn span<L: Limits>() -> u32 {
    L::MAX - L::MIN
}

fn clamp(x: u32) -> u32
    contract_requires { x < 1000 }
    contract_ensures { |r| *r <= 10 }
{
    if x > 10 {
        return 10;
    }
    x
}

#[eii]
fn greet(x: u64);

#[greet]
fn greet_impl(x: u64) {
    println!("greet {x}");
}

pub mod a {
    #[eii(hook)]
    pub fn hook() -> u32;
}

pub mod b {
    #[eii(hook)]
    pub fn hook() -> u32;
}

#[a::hook]
fn hook_a() -> u32 {
    1
}

#[b::hook]
fn hook_b() -> u32 {
    2
}

#[eii(fallback)]
fn with_default(x: u32) -> u32 {
    x + 100
}

#[eii(counter)]
static COUNT: u32;

#[counter]
static COUNT_IMPL: u32 = 7;

static LAST_LINE: AtomicU32 = AtomicU32::new(0);

#[track_caller]
#[eii]
fn traced(_x: u64);

#[traced]
fn traced_impl(_x: u64) {
    LAST_LINE.store(Location::caller().line(), Ordering::SeqCst);
}

fn main() {
    println!("{} {}", span::<Small>(), TOP);
    println!("{} {}", clamp(4), clamp(40));
    greet(42);
    greet_impl(21);
    let f: fn(u64) = greet;
    f(7);
    println!("{} {}", a::hook(), b::hook());
    println!("{}", with_default(1));
    println!("{} {} {}", COUNT, COUNT_IMPL, std::ptr::eq(&COUNT, &COUNT_IMPL));
    traced(2);
    println!("{}", LAST_LINE.load(Ordering::SeqCst) == line!() - 1);
}
