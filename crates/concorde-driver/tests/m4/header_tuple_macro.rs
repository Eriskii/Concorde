//@ edition: 2024
// Type macros spawn more:finish 11 calls before tuple alias assoc fn lookup
macro_rules! chain {
    ($last:ty) => { $last };
    ($head:ty, $($tail:ty),+) => { ($head, chain!($($tail),+)) };
}

struct Step { next: u8 }
trait Rule {
    fn parse() -> Option<Step>;
}
struct Miss;
struct Hit;
impl Rule for Miss {
    fn parse() -> Option<Step> { None }
}
impl Rule for Hit {
    fn parse() -> Option<Step> { Some(Step { next: 7 }) }
}
impl<A: Rule, B: Rule> Rule for (A, B) {
    fn parse() -> Option<Step> { A::parse().or_else(B::parse) }
}

type Rules = chain!(Miss, Miss, Miss, Miss, Miss, Miss, Miss, Miss, Miss, Miss, Hit);

fn main() {
    let step = Rules::parse().unwrap_or_else(|| Step { next: 0 });
    assert_eq!(step.next, 7);
}
