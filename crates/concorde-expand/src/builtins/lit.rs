//! Builtins that evaluate to a literal or an identifier: `stringify!`, `concat!`, `cfg!`, `line!`, `column!`,
//! `file!`, `module_path!`, `env!`, `option_env!`, `include_str!`, `include_bytes!`, `concat_idents!`.

use super::emit::*;
use super::*;
use crate::cfg::CfgCx;

fn int_text(text: &[u8]) -> String {
    // Value as rustc prints it: no suffix, no separators, decimal.
    let s: String = String::from_utf8_lossy(text).replace('_', "");
    let (digits, radix) = if let Some(r) = s.strip_prefix("0x") {
        (r, 16)
    } else if let Some(r) = s.strip_prefix("0o") {
        (r, 8)
    } else if let Some(r) = s.strip_prefix("0b") {
        (r, 2)
    } else {
        (s.as_str(), 10)
    };
    let end = digits.find(|c: char| !c.is_digit(radix)).unwrap_or(digits.len());
    u128::from_str_radix(&digits[..end], radix).map(|v| v.to_string()).unwrap_or(s)
}

/// The string `concat!` and friends make of one argument (a literal or a nested builtin call).
pub fn arg_string(ex: &Expander, call: &Call, lo: usize, hi: usize) -> Result<String, String> {
    let (lo, hi) = ex.strip_invis_parens(lo, hi);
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
            kind::IDENT
                if t.flags[lo] & F_RAW == 0
                    && (ex.sym_text(t.aux[lo]) == "true" || ex.sym_text(t.aux[lo]) == "false") =>
            {
                Ok(ex.sym_text(t.aux[lo]))
            }
            _ => Err("expected a literal".into()),
        };
    }
    if hi == lo + 2 && t.kind[lo] == kind::PUNCT && t.aux[lo] == b'-' as u32 {
        return Ok(format!("-{}", arg_string(ex, call, lo + 1, hi)?));
    }
    // A nested builtin call: `path ! ( .. )` (`stringify!(..)`, `$crate::__private::stringify!(..)` as syn's
    // `custom_keyword!` writes it, `::core::concat!(..)`), named by what its path resolves to.
    if let Some((segs, global, open)) = call_path(ex, lo, hi) {
        let m = if call.node == NONE { None } else { ex.resolve_path(call.node, &segs, global) };
        let name = match m {
            Some(m) if ex.macros[m as usize].builtin != 0 => super::builtin_name(ex.macros[m as usize].builtin).into(),
            Some(_) => return Err(format!("{EAGER}expected a literal, found a macro call")),
            None => ex.sym_text(segs.last().map_or(0, |s| s.0)),
        };
        let (a, b) = (open + 1, hi - 1);
        let nested_call = Call { path_tok: segs[0].1, ..*call };
        return match name.as_str() {
            "stringify" => Ok(crate::print::tts_to_string(&ex.toks, &ex.src, &ex.syms, a, b)),
            "concat" => concat_string(ex, &nested_call, a, b),
            "line" | "column" | "file" => position(ex, &nested_call, &name),
            "module_path" => Ok(ex.module_path(call.node)),
            "env" => env_value(ex, &nested_call, a, b),
            "include_str" => {
                let parts = split_commas(&ex.toks, a, b);
                if parts.is_empty() {
                    return Err("include_str! takes 1 argument".into());
                }
                let rel = arg_string(ex, &nested_call, parts[0].0, parts[0].1)?;
                let (_, bytes) = ex.read_relative(segs[0].1 as usize, &rel)?;
                String::from_utf8(bytes).map_err(|_| "file is not valid UTF-8".to_string())
            }
            "cfg" => {
                let cr = if call.node == NONE { 0 } else { ex.crate_of(call.node) as usize };
                let end =
                    if b > a + 1 && t.kind[b - 1] == kind::PUNCT && t.aux[b - 1] == b',' as u32 { b - 1 } else { b };
                let v = CfgCx { t: &ex.toks, src: &ex.src, syms: &ex.syms }
                    .eval(&ex.crates[cr].cfg, a, end)
                    .map_err(|e| e.0)?;
                Ok(if v { "true" } else { "false" }.to_string())
            }
            _ => Err(format!("{EAGER}expected a literal, found a call to `{name}!`")),
        };
    }
    Err("expected a literal".into())
}

/// A call's path segments `(name, token)`, whether it starts with `::`, and its opening delimiter.
type CallPath = (Vec<(u32, u32)>, bool, usize);

/// The call `[::] seg (:: seg)* ! (..)` that tokens `lo..hi` are: its path's `(name, token)` segments (`$crate`
/// included), whether it starts with `::`, and its opening delimiter.
pub(crate) fn call_path(ex: &Expander, lo: usize, hi: usize) -> Option<CallPath> {
    let t = &ex.toks;
    let colons =
        |i: usize| i + 1 < hi && t.kind[i] == kind::PUNCT && t.aux[i] == b':' as u32 && t.aux[i + 1] == b':' as u32;
    let global = colons(lo);
    let mut i = if global { lo + 2 } else { lo };
    let mut segs = vec![];
    while i < hi && t.kind[i] == kind::IDENT {
        segs.push((t.aux[i], i as u32));
        i += 1;
        if colons(i) {
            i += 2;
        } else {
            break;
        }
    }
    if segs.is_empty() || i + 2 >= hi || t.kind[i] != kind::PUNCT || t.aux[i] != b'!' as u32 {
        return None;
    }
    let open = i + 1;
    (kind::is_open(t.kind[open]) && group_end(&t.view(), open, hi) == hi - 1).then_some((segs, global, open))
}

/// The bytes `concat_bytes!` makes of one argument: a byte or byte string literal, an array of byte and integer
/// literals (`[68, b'E', 70]`, `[73u8; 3]`), or a nested `concat_bytes!` call.
fn arg_bytes(ex: &Expander, call: &Call, lo: usize, hi: usize, out: &mut Vec<u8>) -> Result<(), String> {
    let (lo, hi) = ex.strip_invis_parens(lo, hi);
    if lo >= hi {
        return Err("expected a byte literal".into());
    }
    let t = &ex.toks;
    let text = |i: usize| ex.src.text(t.lo[i], t.hi[i]).to_vec();
    let byte = |i: usize| -> Result<u8, String> {
        let k = t.kind[i];
        match k {
            kind::LIT_BYTE => unquote(&text(i), kind::LIT_STR)
                .and_then(|s| s.chars().next())
                .map(|c| c as u32 as u8)
                .ok_or_else(|| "bad byte literal".into()),
            kind::LIT_INT => {
                let s = int_text(&text(i));
                s.parse::<u8>().map_err(|_| format!("numeric literal `{s}` is out of bounds of a byte"))
            }
            _ => Err("expected a byte literal or an integer literal".into()),
        }
    };
    if hi == lo + 1 {
        let k = t.kind[lo];
        return match k {
            kind::LIT_BYTE => {
                out.push(byte(lo)?);
                Ok(())
            }
            kind::LIT_BYTE_STR | kind::LIT_RAW_BYTE_STR => {
                let s = unquote(&text(lo), k).ok_or("bad byte string literal")?;
                out.extend(s.chars().map(|c| c as u32 as u8));
                Ok(())
            }
            _ => Err("cannot concatenate this literal with `concat_bytes!`".into()),
        };
    }
    if t.kind[lo] == kind::OPEN_BRACKET && group_end(&t.view(), lo, hi) == hi - 1 {
        let parts = split_commas(t, lo + 1, hi - 1);
        // `[x; n]`
        if let Some(semi) = (lo + 1..hi - 1).find(|&i| t.kind[i] == kind::PUNCT && t.aux[i] == b';' as u32) {
            let (a, b) = ex.strip_invis_parens(lo + 1, semi);
            let (c, d) = ex.strip_invis_parens(semi + 1, hi - 1);
            if b != a + 1 || d != c + 1 || t.kind[c] != kind::LIT_INT {
                return Err("expected `[byte; count]`".into());
            }
            let v = byte(a)?;
            let n: usize = int_text(&text(c)).parse().map_err(|_| "bad repeat count")?;
            out.extend(std::iter::repeat_n(v, n));
            return Ok(());
        }
        for (a, b) in parts {
            let (a, b) = ex.strip_invis_parens(a, b);
            if b != a + 1 {
                return Err("expected a byte literal or an integer literal".into());
            }
            out.push(byte(a)?);
        }
        return Ok(());
    }
    if let Some((segs, global, open)) = call_path(ex, lo, hi) {
        let m = if call.node == NONE { None } else { ex.resolve_path(call.node, &segs, global) };
        let name = match m {
            Some(m) if ex.macros[m as usize].builtin != 0 => super::builtin_name(ex.macros[m as usize].builtin).into(),
            Some(_) => return Err(format!("{EAGER}expected a byte literal, found a macro call")),
            None => ex.sym_text(segs.last().map_or(0, |s| s.0)),
        };
        let (a, b) = (open + 1, hi - 1);
        let nested_call = Call { path_tok: segs[0].1, ..*call };
        return match name.as_str() {
            "concat_bytes" => {
                for (x, y) in split_commas(t, a, b) {
                    arg_bytes(ex, &nested_call, x, y, out)?;
                }
                Ok(())
            }
            "include_bytes" => {
                let parts = split_commas(&ex.toks, a, b);
                if parts.is_empty() {
                    return Err("include_bytes! takes 1 argument".into());
                }
                let rel = arg_string(ex, &nested_call, parts[0].0, parts[0].1)?;
                let (_, bytes) = ex.read_relative(segs[0].1 as usize, &rel)?;
                out.extend_from_slice(&bytes);
                Ok(())
            }
            _ => Err(format!("{EAGER}expected a byte literal, found a call to `{name}!`")),
        };
    }
    Err("expected a byte literal".into())
}

fn concat_string(ex: &Expander, call: &Call, lo: usize, hi: usize) -> Result<String, String> {
    let mut s = String::new();
    for (a, b) in split_commas(&ex.toks, lo, hi) {
        s.push_str(&arg_string(ex, call, a, b)?);
    }
    Ok(s)
}

fn position(ex: &Expander, call: &Call, what: &str) -> Result<String, String> {
    let tok = ex.expansion_cause(call.path_tok) as usize;
    let loc = ex.locate(tok).or_else(|| {
        // Fallback when a proc macro or synthetic expansion emitted a token with no recorded span: walk enclosing
        // AST nodes from `call.node` to the nearest real source token.
        let mut n = call.node;
        while n != crate::arena::NONE {
            if let Some(loc) = ex.locate(ex.arena.tok_lo[n as usize] as usize) {
                return Some(loc);
            }
            n = ex.arena.parent[n as usize];
        }
        None
    });
    let (path, line, col) = loc.ok_or("no source position")?;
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
            let s = crate::print::tts_to_string(&ex.toks, &ex.src, &ex.syms, lo, hi);
            Emit::new(ex, p, call, m).str_lit(&s);
        }
        BI_CONCAT => {
            let s = concat_string(ex, call, lo, hi)?;
            Emit::new(ex, p, call, m).str_lit(&s);
        }
        BI_CFG => {
            let cr = if call.node == NONE { 0 } else { ex.crate_of(call.node) as usize };
            // One trailing comma is allowed (`cfg!(unix,)`).
            let t = &ex.toks;
            let hi =
                if hi > lo + 1 && t.kind[hi - 1] == kind::PUNCT && t.aux[hi - 1] == b',' as u32 { hi - 1 } else { hi };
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
                e.byte_str_lit(&bytes);
            }
        }
        BI_CONCAT_BYTES => {
            let mut bytes = vec![];
            for (a, b) in split_commas(&ex.toks, lo, hi) {
                arg_bytes(ex, call, a, b, &mut bytes)?;
            }
            Emit::new(ex, p, call, m).byte_str_lit(&bytes);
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
