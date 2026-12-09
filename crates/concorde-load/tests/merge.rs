//! The per-level placement against a one-shot lex and parse: the global columns must equal what lexing and parsing
//! all the loaded files in one batch gives, byte for byte (tokens, symbol numbering, symbol spans, token trees,
//! arena including every payload). This is the oracle for symbol unification, index relocation and the payload
//! table in `payload.rs`.

mod support;

use support::{assert_equals_one_shot, load};

#[test]
fn eager_columns_equal_one_shot_lex_and_parse() {
    assert_equals_one_shot(&load(0, |o| o.lazy = false));
}

#[test]
fn lazy_columns_equal_one_shot_lex_and_parse() {
    assert_equals_one_shot(&load(0, |o| o.lazy = true));
}
