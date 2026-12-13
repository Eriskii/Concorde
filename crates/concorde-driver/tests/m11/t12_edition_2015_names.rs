//@ edition: 2015
// Test names that are keywords of later editions in a 2015 crate (tests/ui `macro-comma-support-rpass.rs`'s `fn try`):
// the harness names them plainly but calls them as raw identifiers (`crate::r#try`), since its own text is lexed as the
// latest edition (it failed to parse: "unbalanced or unexpected delimiter").
#![allow(deprecated)]

#[test]
fn try() {
    fn inner() -> Result<(), ()> {
        try!(Ok(()));
        try!(Ok(()),);
        Ok(())
    }
    inner().unwrap();
}

mod async {
    #[test]
    fn dyn() {}

    #[test]
    fn await() {}
}

#[test]
fn gen() {}
