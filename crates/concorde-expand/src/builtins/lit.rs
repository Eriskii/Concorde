//! Builtins that evaluate to a literal or an identifier: `stringify!`, `concat!`, `cfg!`, `line!`, `column!`,
//! `file!`, `module_path!`, `env!`, `option_env!`, `include_str!`, `include_bytes!`, `concat_idents!`.

use super::emit::*;
use super::*;
use crate::cfg::CfgCx;
use crate::print::tokens_to_string;

fn strip_invis(ex: &Expander, mut lo: usize, mut hi: usize) -> (usize, usize) {
    while hi > lo + 1 && ex.toks.flags[lo] & F_INVIS != 0 && ex.toks.flags[hi - 1] & F_INVIS != 0 {
        lo += 1;
        hi -= 1;
    }
    (lo, hi)
}

fn int_text(text: &[u8]) -> String {
    // Value as rustc prints it: no suffix, no separators, decimal.
    let s: String = String::from_utf8_lossy(text).replace('_', "");
    let (digits, radix) = if let Some(r) = s.strip_prefix("0x") {
        (r.to_string(), 16)
    } else if let Some(r) = s.strip_prefix("0o") {
        (r.to_string(), 8)
    } else if let Some(r) = s.strip_prefix("0b") {
        (r.to_string(), 2)
    } else {
        (s.clone(), 10)
    };
    let end = digits.find(|c: char| !c.is_digit(radix)).unwrap_or(digits.len());
    u128::from_str_radix(&digits[..end], radix).map(|v| v.to_string()).unwrap_or(s)
}

/// The string `concat!` and friends make of one argument (a literal or a nested builtin call).
pub fn arg_string(ex: &Expander, call: &Call, lo: usize, hi: usize) -> Result<String, String> {
    let (lo, hi) = strip_invis(ex, lo, hi);
    if lo >= hi {
        return Err("expected a literal".into());
    }
    let t = &ex.toks;
    if hi == lo + 1 {
        let (k, text) = (t.kind[lo], ex.src.text(t.lo[lo], t.hi[lo]).to_vec());
        return match k {
            kind::LIT_STR | kind::LIT_RAW_STR => unquote(&text, k).ok_or_else(|| "bad string literal".into()),
            kind::LIT_CHAR => unquote(&text, kind::LIT_STR).ok_or_else(|| "bad char literal".into()),
            kind::LIT_INT => Ok(int_text(&text)),
            kind::LIT_FLOAT => {
                let s = String::from_utf8_lossy(&text).to_string();
                let end = s.find(|c: char| c == 'f' && s[s.find(c).unwrap()..].starts_with(['f'])).unwrap_or(s.len());
                Ok(s[..end].replace('_', ""))
            }
            kind::IDENT if ex.sym_text(t.aux[lo]) == "true" || ex.sym_text(t.aux[lo]) == "false" => {
                Ok(ex.sym_text(t.aux[lo]))
            }
            _ => Err("expected a literal".into()),
        };
    }
    if hi == lo + 2 && t.kind[lo] == kind::PUNCT && t.aux[lo] == b'-' as u32 {
        return Ok(format!("-{}", arg_string(ex, call, lo + 1, hi)?));
    }
    // A nested builtin call: `name ! ( .. )`.
    if t.kind[lo] == kind::IDENT
        && t.kind[lo + 1] == kind::PUNCT
        && t.aux[lo + 1] == b'!' as u32
        && kind::is_open(t.kind[lo + 2])
    {
        let name = ex.sym_text(t.aux[lo]);
        let (a, b) = (lo + 3, hi - 1);
        return match name.as_str() {
            "stringify" => Ok(tokens_to_string(&ex.toks, &ex.src, &ex.syms, a, b)),
            "concat" => concat_string(ex, call, a, b),
            "line" | "column" | "file" => position(ex, call, &name),
            "module_path" => Ok(ex.module_path(call.node)),
            "env" => env_value(ex, call, a, b),
            _ => Err(format!("expected a literal, found a call to `{name}!`")),
        };
    }
    Err("expected a literal".into())
}

fn concat_string(ex: &Expander, call: &Call, lo: usize, hi: usize) -> Result<String, String> {
    let mut s = String::new();
    for (a, b) in split_commas(&ex.toks, lo, hi) {
        s.push_str(&arg_string(ex, call, a, b)?);
    }
    Ok(s)
}

fn position(ex: &Expander, call: &Call, what: &str) -> Result<String, String> {
    let tok = ex.outer_tok(call.node, call.path_tok) as usize;
    let (path, line, col) = ex.locate(tok).ok_or("no source position")?;
    Ok(match what {
        "line" => line.to_string(),
        "column" => col.to_string(),
        _ => ex.display_path(&path),
    })
}

fn env_value(ex: &Expander, call: &Call, lo: usize, hi: usize) -> Result<String, String> {
    let parts = split_commas(&ex.toks, lo, hi);
    let name = arg_string(ex, call, parts[0].0, parts[0].1)?;
    let cr = if call.node == NONE { 0 } else { ex.crate_of(call.node) as usize };
    compile_env(ex, cr, &name).ok_or_else(|| format!("environment variable `{name}` not defined at compile time"))
}

/// The value of `name` in crate `cr`'s compile-time environment: its own (`CrateInfo::env`), then this process's
/// unless the crate's is sealed (`Expander::env_sealed`, a library built before).
fn compile_env(ex: &Expander, cr: usize, name: &str) -> Option<String> {
    ex.crates[cr]
        .env
        .iter()
        .find(|(k, _)| *k == name)
        .map(|(_, v)| v.clone())
        .or_else(|| if ex.env_sealed.contains(&(cr as u16)) { None } else { std::env::var(name).ok() })
}

pub fn expand(ex: &Expander, p: &mut BuiltinPlan, m: u32, id: u32, call: &Call) -> Result<(), String> {
    let (lo, hi) = call.args;
    match id {
        BI_STRINGIFY => {
            let s = tokens_to_string(&ex.toks, &ex.src, &ex.syms, lo, hi);
            Emit::new(ex, p, call, m).str_lit(&s);
        }
        BI_CONCAT => {
            let s = concat_string(ex, call, lo, hi)?;
            Emit::new(ex, p, call, m).str_lit(&s);
        }
        BI_CFG => {
            let cr = if call.node == NONE { 0 } else { ex.crate_of(call.node) as usize };
            let v = CfgCx { t: &ex.toks, src: &ex.src, syms: &ex.syms }
                .eval(&ex.crates[cr].cfg, lo, hi)
                .map_err(|e| e.0)?;
            Emit::new(ex, p, call, m).ident(if v { "true" } else { "false" });
        }
        BI_LINE | BI_COLUMN => {
            let n: u64 = position(ex, call, if id == BI_LINE { "line" } else { "column" })?.parse().unwrap();
            Emit::new(ex, p, call, m).int_lit(n);
        }
        BI_FILE => {
            let s = position(ex, call, "file")?;
            Emit::new(ex, p, call, m).str_lit(&s);
        }
        BI_MODULE_PATH => {
            let s = ex.module_path(call.node);
            Emit::new(ex, p, call, m).str_lit(&s);
        }
        BI_ENV => {
            let s = env_value(ex, call, lo, hi)?;
            Emit::new(ex, p, call, m).str_lit(&s);
        }
        BI_OPTION_ENV => {
            let parts = split_commas(&ex.toks, lo, hi);
            let name = arg_string(ex, call, parts[0].0, parts[0].1)?;
            let cr = if call.node == NONE { 0 } else { ex.crate_of(call.node) as usize };
            let v = compile_env(ex, cr, &name);
            let mut e = Emit::new(ex, p, call, m);
            e.crate_path(&["option", "Option"]);
            e.colons();
            match v {
                Some(v) => {
                    e.ident("Some");
                    e.open('(');
                    e.str_lit(&v);
                    e.close(')');
                }
                None => {
                    e.ident("None");
                    e.colons();
                    e.punct('<', false);
                    e.punct('&', false);
                    e.raw(kind::LIFETIME, 0, e.span.0, e.span.1, concorde_lex::sym::KW_STATIC, 0);
                    e.ident("str");
                    e.punct('>', false);
                }
            }
        }
        BI_INCLUDE_STR | BI_INCLUDE_BYTES => {
            let parts = split_commas(&ex.toks, lo, hi);
            let rel = arg_string(ex, call, parts[0].0, parts[0].1)?;
            let (_, bytes) = ex.read_relative(call.path_tok as usize, &rel)?;
            let mut e = Emit::new(ex, p, call, m);
            if id == BI_INCLUDE_STR {
                let s = String::from_utf8(bytes).map_err(|_| "file is not valid UTF-8".to_string())?;
                e.str_lit(&s);
            } else {
                e.punct('&', false);
                e.byte_str_lit(&bytes);
            }
        }
        BI_CONCAT_IDENTS => {
            let mut name = String::new();
            for (a, b) in split_commas(&ex.toks, lo, hi) {
                if b != a + 1 || ex.toks.kind[a] != kind::IDENT {
                    return Err("concat_idents! requires ident args".into());
                }
                name.push_str(&ex.sym_text(ex.toks.aux[a]));
            }
            let mut e = Emit::new(ex, p, call, m);
            let ctx = e.call_ctx;
            e.ident_in(&name, ctx);
        }
        BI_COMPILE_ERROR => {
            let parts = split_commas(&ex.toks, lo, hi);
            let msg = arg_string(ex, call, parts[0].0, parts[0].1)?;
            return Err(format!("compile_error!: {msg}"));
        }
        _ => unreachable!(),
    }
    Ok(())
}
