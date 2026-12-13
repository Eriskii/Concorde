//@ run-flags: outer --skip outer::two
// Command-line filters: a name substring selects tests, `--skip` leaves some out (the summary counts them as filtered
// out).

#[test]
fn top() {}

mod outer {
    #[test]
    fn one() {}

    #[test]
    fn two() {
        panic!("skipped");
    }

    #[test]
    fn three() {}
}
