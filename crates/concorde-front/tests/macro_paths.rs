//! Path-based macro calls resolved by `concorde-resolve`'s `query` agree with the expander's own resolution.
//! Run with `--test-threads=1`.

mod common;

#[test]
fn query_agrees_with_the_expander() {
    use concorde_front::{Options, run};
    let mut o = Options::new(common::library_dir());
    o.lazy = false;
    let f = run(&o, std::time::Instant::now()).unwrap();
    let c = concorde_front::macros::check(&f.ctx, &f.ex, &f.merged, &f.staged, &f.resolved).unwrap();
    println!("{c:?}");
    assert!(c.path_calls >= 50, "{c:?}");
    assert_eq!(c.unresolved, 0, "{:?}", c.samples);
    assert_eq!(c.disagree, 0, "{:?}", c.samples);
}
