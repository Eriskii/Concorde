//! Parse errors in the shape of the GPU path: the same list `Parser::collect_errors` builds from `file_err` and the
//! per-unit status words, with the same messages and order.

use super::CpuUnits;
use super::trees::NONE;
use crate::isa::*;
use crate::parse::ParseError;
use crate::program::Program;

pub fn collect_errors(
    program: &Program,
    units: &CpuUnits,
    file_tok: &[u32],
    file_err: &[u32],
    stack_words: u32,
    any_unit_failed: bool,
) -> Vec<ParseError> {
    let n_files = file_err.len();
    let file_of = |tok: u32| file_tok.partition_point(|&s| s <= tok).saturating_sub(1).min(n_files.saturating_sub(1));
    let mut errors = Vec::new();
    for (f, &e) in file_err.iter().enumerate() {
        if e != NONE {
            let what = if e & 0x8000_0000 != 0 { "unbalanced delimiters" } else { "unmatched or mismatched delimiter" };
            errors.push(ParseError {
                unit: usize::MAX,
                unit_range: (0, 0),
                file: f,
                token: e & 0x7FFF_FFFF,
                message: what.to_string(),
            });
        }
    }
    for unit in 0..if any_unit_failed { units.len() } else { 0 } {
        let u = units.get(unit);
        let (pos, code) = (u.result.err_pos, u.result.err_code);
        if pos == NONE {
            continue;
        }
        let message = unit_error_message(program, code, stack_words);
        let file = file_of(at_unit(pos, u.desc[0], u.desc[1]));
        errors.push(ParseError { unit, unit_range: (u.desc[0], u.desc[1]), file, token: pos, message });
    }
    errors.sort_by_key(|e| (e.file, e.token));
    errors
}

/// The token that names the file of an error at `pos` in the unit `[lo, hi)`: an error at the unit's end (the input
/// ended too early) is at the first token of the next file, but belongs to the unit's own (the last token's).
pub fn at_unit(pos: u32, lo: u32, hi: u32) -> u32 {
    if pos >= hi && hi > lo { hi - 1 } else { pos }
}

/// How the message of a unit out of its instruction budget (`ERR_FUEL`) starts.
pub const NO_PROGRESS: &str = "internal: parser made no progress";

/// The message of a unit that failed with `code` (what `collect_errors` reports for it).
pub fn unit_error_message(program: &Program, code: u32, stack_words: u32) -> String {
    match code {
        ERR_STACK => format!("parser stack limit of {stack_words} words exceeded"),
        ERR_WRAP => "internal: nothing to wrap".to_string(),
        ERR_EMPTY_NODE => "internal: node covers no token".to_string(),
        ERR_EOF_NODE => "unexpected end of input".to_string(),
        ERR_SKIPG | ERR_ENTER | ERR_EXIT => "unbalanced or unexpected delimiter".to_string(),
        ERR_SKIPX => "expected an expression".to_string(),
        ERR_POOL | ERR_QUEUE => "internal: capacity overflow".to_string(),
        f if f & 0xFFF0_0000 == ERR_FUEL => {
            format!("{NO_PROGRESS} {} (out of its instruction budget)", program.describe(f & 0xF_FFFF))
        }
        pc => program.describe(pc),
    }
}
