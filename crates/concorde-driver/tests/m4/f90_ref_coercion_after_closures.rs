// A reference coercion whose source is still unknown waits through the first half of phase 1, where closure bodies that
// waited for their return types decide them first (displaydoc's `display`: `joined` is known only after `|x| x`'s
// body met its return type; `&joined` to `&str` made it a `str`: "fat pointer value of type &str is Sc").
struct L(String);
impl L {
    fn value(&self) -> String {
        self.0.clone()
    }
}
fn take(s: &str) -> usize {
    s.len()
}
fn f(v: &[L]) -> usize {
    let lits = v.iter().map(|x| x);
    let strs = lits.map(|lit| {
        let d = lit.value();
        (!d.is_empty()).then_some(d)
    });
    let joined = strs.collect::<Option<Vec<_>>>().unwrap().join(" ");
    take(&joined)
}
fn main() {
    println!("{}", f(&[L("ab".into()), L("c".into())]));
}
