// `let mut g = Default::default(); m.fill(&mut g); m.take(&g);`: the first argument decides `g` (`Vec<Id>`), as rustc
// checks in order; both sites waited for their source through phase 0 and the drain took the later pair first
// (`[Id]`; clap's `Command::_do_parse`).
#[derive(Debug, Clone, PartialEq)]
struct Id(u32);
struct M { v: Vec<Id> }
impl M {
    fn fill(&self, out: &mut Vec<Id>) { out.extend(self.v.iter().cloned()); }
    fn take(&mut self, ids: &[Id]) { self.v.extend_from_slice(ids); }
}
fn main() {
    let mut m = M { v: vec![Id(1), Id(2)] };
    let mut g = Default::default();
    m.fill(&mut g);
    m.take(&g);
    println!("{:?} {:?}", g, m.v);
}
