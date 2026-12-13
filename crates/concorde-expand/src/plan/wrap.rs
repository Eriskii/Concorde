//! How a substituted fragment is wrapped (invisible parentheses and angle brackets) and the text of `${concat}` pieces.

use super::VF_PATH_PREFIX;
use crate::frag::{Rec, ty};
use crate::isa::*;
use crate::tok::*;
use concorde_lex::sym::*;

/// How a substituted fragment is wrapped.
pub(super) enum Wrap {
    None,
    Paren,
    Angle,
}

pub(super) fn wrap_for(fk: u32, flags: u32, t: &Toks, lo: usize, hi: usize) -> Wrap {
    let n = hi - lo;
    let v = t.view();
    match fk {
        FK_EXPR | FK_EXPR_2021 => {
            // Atomic: one token, one delimited group, or a path (identifiers joined by `::`: two identifiers in a
            // row are not a path, `x as f32` is a cast that `&$e` must not split).
            let atomic = n <= 1
                || (kind::is_open(t.kind[lo]) && t.kind[lo] != kind::OPEN_BRACE && group_end(&v, lo, hi) == hi - 1)
                || ((lo..hi)
                    .all(|i| t.kind[i] == kind::IDENT || (t.kind[i] == kind::PUNCT && t.aux[i] == b':' as u32))
                    && (lo + 1..hi).all(|i| !(t.kind[i] == kind::IDENT && t.kind[i - 1] == kind::IDENT)));
            if atomic { Wrap::None } else { Wrap::Paren }
        }
        FK_TY => {
            let rec = Rec { v, end: hi };
            let plain = n > 0
                && t.kind[lo] == kind::IDENT
                && !matches!(t.aux[lo], KW_DYN | KW_IMPL | KW_FN | KW_FOR | KW_UNSAFE | KW_EXTERN)
                && ty::skip_path(&rec, lo) == hi as u32;
            let generic = (lo..hi).any(|i| t.kind[i] == kind::PUNCT && t.aux[i] == b'<' as u32);
            let group = n > 0 && kind::is_open(t.kind[lo]) && group_end(&v, lo, hi) == hi - 1;
            if plain && !generic || group {
                Wrap::None
            } else if flags & VF_PATH_PREFIX != 0 {
                Wrap::Angle
            } else if plain {
                Wrap::None
            } else if n > 0 && matches!(t.aux[lo], KW_DYN | KW_IMPL | KW_FOR) && t.kind[lo] == kind::IDENT {
                Wrap::Paren
            } else {
                Wrap::None
            }
        }
        FK_LITERAL if n == 2 && t.kind[lo] == kind::PUNCT => Wrap::Paren,
        _ => Wrap::None,
    }
}

pub(super) fn piece_text(t: &Toks, src: &Source, i: usize) -> String {
    let text = String::from_utf8_lossy(src.text(t.lo[i], t.hi[i])).to_string();
    match t.kind[i] {
        kind::LIT_STR => text.trim_matches('"').to_string(),
        _ => text.trim_start_matches("r#").to_string(),
    }
}
