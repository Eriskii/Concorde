//@ run-flags: --list --format json -Zunstable-options
// `--format json` listing (an unstable option: the run has `RUSTC_BOOTSTRAP=1`): each test's source file and the line
// and columns of its name, as the harness's `TestDesc` records them.

#[test]
fn first() {}

#[test]
#[ignore = "why"]
fn   spaced_name() {}

mod m {
    #[test]
    pub fn é_unicode() {}
}
