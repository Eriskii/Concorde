//! Item-position builtins: `cfg_select!`, `include!`, and the ones that only record (`global_asm!`, `asm!`).

use super::emit::*;
use super::*;
use crate::cfg::CfgCx;

pub fn expand(ex: &mut Expander, m: u32, id: u32, call: &Call) -> Result<(), String> {
    let _ = m;
    let (lo, hi) = call.args;
    match id {
        BI_CFG_SELECT => {
            let t = &ex.toks;
            let cr = if call.node == NONE { 0 } else { ex.crate_of(call.node) as usize };
            let mut i = lo;
            while i < hi {
                // predicate `=>` { tokens }
                let mut j = i;
                while j < hi
                    && !(t.kind[j] == kind::PUNCT
                        && t.aux[j] == b'=' as u32
                        && j + 1 < hi
                        && t.aux[j + 1] == b'>' as u32)
                {
                    j = if kind::is_open(t.kind[j]) { group_end(&t.view(), j, hi) + 1 } else { j + 1 };
                }
                if j + 2 >= hi || !kind::is_open(t.kind[j + 2]) {
                    return Err("cfg_select!: expected `=> { .. }`".into());
                }
                let close = group_end(&t.view(), j + 2, hi);
                let wildcard = j == i + 1 && t.kind[i] == kind::IDENT && t.aux[i] == concorde_lex::sym::UNDERSCORE;
                let cx = CfgCx { t, src: &ex.src, syms: &ex.syms };
                let holds = wildcard || cx.eval(&ex.crates[cr].cfg, i, j).map_err(|e| e.0)?;
                if holds {
                    for k in j + 3..close {
                        ex.toks.copy_from(k, ex.toks.ctx[k]);
                    }
                    return Ok(());
                }
                i = close + 1;
            }
            Ok(())
        }
        BI_INCLUDE => {
            let parts = split_commas(&ex.toks, lo, hi);
            let rel = lit::arg_string(ex, call, parts[0].0, parts[0].1)?;
            let (path, bytes) = ex.read_relative(call.path_tok as usize, &rel)?;
            let (a, b) = ex.add_source(path, bytes)?;
            let _ = (a, b);
            Ok(())
        }
        // Recorded by the driver, no output.
        BI_GLOBAL_ASM | BI_ASM | BI_NAKED_ASM => Ok(()),
        _ => unreachable!(),
    }
}
