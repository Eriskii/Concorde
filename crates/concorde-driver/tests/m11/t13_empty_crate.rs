// A crate with no tokens at all (only comments) built with `--test`: rustc's harness runs its zero tests. The loader
// makes no `FILE` node for a file without tokens; the front gives the user crate's root one (tests/ui
// `test-attrs/issue-16597-empty.rs`: "the crate under test is empty" before).
