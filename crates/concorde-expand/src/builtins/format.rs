//! `format_args!`, `format_args_nl!`, `const_format_args!`: the template is parsed here into a `FormatArgs` record
//! (see `FORMAT.md`); the expansion's tokens are `[arg0, arg1, ..]`, an array of the argument expressions in
//! declaration order. After the body pass parses them, the array node becomes an `E_FORMAT_ARGS` node whose payload
//! is the index of the record in `Expander::formats`.

use super::emit::*;
use super::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FmtTrait {
    Display,
    Debug,
    LowerExp,
    UpperExp,
    Octal,
    Pointer,
    Binary,
    LowerHex,
    UpperHex,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Count {
    None,
    Lit(u32),
    /// The `usize` value of argument `i`.
    Arg(u32),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Placeholder {
    pub arg: u32,
    pub trait_: FmtTrait,
    pub fill: char,
    /// 0 none, 1 left, 2 center, 3 right.
    pub align: u8,
    /// Bit 0 `+`, 1 `-`, 2 `#`, 3 `0`, 4 `x?`, 5 `X?`.
    pub flags: u32,
    pub width: Count,
    pub precision: Count,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Piece {
    Lit(String),
    Arg(Placeholder),
}

#[derive(Clone, Debug, Default)]
pub struct FormatArgs {
    pub pieces: Vec<Piece>,
    /// Number of argument expressions (the children of the node).
    pub n_args: u32,
    /// `format_args_nl!`: a `\n` was appended to the last literal piece.
    pub newline: bool,
    pub is_const: bool,
}

fn parse_template(
    tpl: &str,
    n_explicit: usize,
    named: &[(String, usize)],
    captures: &mut Vec<String>,
) -> Result<Vec<Piece>, String> {
    let ch: Vec<char> = tpl.chars().collect();
    let (mut pieces, mut lit, mut i, mut next) = (vec![], String::new(), 0, 0u32);
    // Resolves an argument name to its index, adding an implicit capture if needed.
    let by_name = |n: &str, captures: &mut Vec<String>| -> u32 {
        if let Some((_, k)) = named.iter().find(|(x, _)| x == n) {
            return *k as u32;
        }
        let p = captures.iter().position(|c| c == n).unwrap_or_else(|| {
            captures.push(n.to_string());
            captures.len() - 1
        });
        (n_explicit + named.len() + p) as u32
    };
    while i < ch.len() {
        match ch[i] {
            '{' if ch.get(i + 1) == Some(&'{') => {
                lit.push('{');
                i += 2;
            }
            '}' if ch.get(i + 1) == Some(&'}') => {
                lit.push('}');
                i += 2;
            }
            '}' => return Err("invalid format string: unmatched `}` found".into()),
            '{' => {
                let end = ch[i..]
                    .iter()
                    .position(|&c| c == '}')
                    .ok_or("invalid format string: expected `}` but string was terminated")?
                    + i;
                let body: String = ch[i + 1..end].iter().collect();
                let (arg, spec) = body.split_once(':').unwrap_or((body.as_str(), ""));
                let arg = arg.trim();
                let mut s: Vec<char> = spec.chars().collect();
                let mut p = Placeholder {
                    arg: 0,
                    trait_: FmtTrait::Display,
                    fill: ' ',
                    align: 0,
                    flags: 0,
                    width: Count::None,
                    precision: Count::None,
                };
                let al = |c: char| match c {
                    '<' => 1,
                    '^' => 2,
                    '>' => 3,
                    _ => 0,
                };
                if s.len() >= 2 && al(s[1]) != 0 {
                    p.fill = s[0];
                    p.align = al(s[1]);
                    s.drain(..2);
                } else if !s.is_empty() && al(s[0]) != 0 {
                    p.align = al(s[0]);
                    s.remove(0);
                }
                for (c, bit) in [('+', 1), ('-', 2), ('#', 4)] {
                    if s.first() == Some(&c) {
                        p.flags |= bit;
                        s.remove(0);
                    }
                }
                if s.first() == Some(&'0') && s.get(1) != Some(&'$') {
                    p.flags |= 8;
                    s.remove(0);
                }
                // `count := integer | argument '$'`, `argument := integer | identifier`: `{:02x}` is width 2 then `x`.
                let count = |s: &mut Vec<char>, captures: &mut Vec<String>| -> Count {
                    let digits: String = s.iter().take_while(|c| c.is_ascii_digit()).collect();
                    if !digits.is_empty() {
                        let dollar = s.get(digits.len()) == Some(&'$');
                        s.drain(..digits.len() + dollar as usize);
                        let n = digits.parse().unwrap_or(u32::MAX);
                        return if dollar { Count::Arg(n) } else { Count::Lit(n) };
                    }
                    let word: String = s.iter().take_while(|c| c.is_alphanumeric() || **c == '_').collect();
                    if !word.is_empty() && s.get(word.len()) == Some(&'$') {
                        s.drain(..word.len() + 1);
                        return Count::Arg(by_name(&word, captures));
                    }
                    Count::None
                };
                p.width = count(&mut s, captures);
                if s.first() == Some(&'.') {
                    s.remove(0);
                    if s.first() == Some(&'*') {
                        s.remove(0);
                        p.precision = Count::Arg(next);
                        next += 1;
                    } else {
                        p.precision = count(&mut s, captures);
                    }
                }
                let ty: String = s.iter().collect();
                p.trait_ = match ty.as_str() {
                    "" => FmtTrait::Display,
                    "?" => FmtTrait::Debug,
                    "x?" => {
                        p.flags |= 16;
                        FmtTrait::Debug
                    }
                    "X?" => {
                        p.flags |= 32;
                        FmtTrait::Debug
                    }
                    "e" => FmtTrait::LowerExp,
                    "E" => FmtTrait::UpperExp,
                    "o" => FmtTrait::Octal,
                    "p" => FmtTrait::Pointer,
                    "b" => FmtTrait::Binary,
                    "x" => FmtTrait::LowerHex,
                    "X" => FmtTrait::UpperHex,
                    t => return Err(format!("unknown format trait `{t}`")),
                };
                p.arg = if arg.is_empty() {
                    next += 1;
                    next - 1
                } else if let Ok(n) = arg.parse::<u32>() {
                    n
                } else {
                    by_name(arg, captures)
                };
                if !lit.is_empty() {
                    pieces.push(Piece::Lit(std::mem::take(&mut lit)));
                }
                pieces.push(Piece::Arg(p));
                i = end + 1;
            }
            c => {
                lit.push(c);
                i += 1;
            }
        }
    }
    if !lit.is_empty() {
        pieces.push(Piece::Lit(lit));
    }
    Ok(pieces)
}

pub fn expand(ex: &mut Expander, m: u32, id: u32, call: &Call) -> Result<(), String> {
    let (lo, hi) = call.args;
    let parts = split_commas(&ex.toks, lo, hi);
    let first = *parts.first().ok_or("requires at least a format string argument")?;
    let tpl = lit::arg_string(ex, call, first.0, first.1)?;
    let tpl_tok = first.0;
    let tpl_tok = (first.0..first.1).find(|&i| ex.toks.flags[i] & F_INVIS == 0).unwrap_or(tpl_tok);
    // Arguments: positional first, then `name = expr`.
    let mut positional: Vec<(usize, usize)> = vec![];
    let mut named: Vec<(String, (usize, usize))> = vec![];
    for &(a, b) in &parts[1..] {
        if b > a + 2
            && ex.toks.kind[a] == kind::IDENT
            && ex.toks.kind[a + 1] == kind::PUNCT
            && ex.toks.aux[a + 1] == b'=' as u32
            && !(ex.toks.flags[a + 1] & F_JOINT != 0)
        {
            named.push((ex.sym_text(ex.toks.aux[a]), (a + 2, b)));
        } else {
            positional.push((a, b));
        }
    }
    let names: Vec<(String, usize)> =
        named.iter().enumerate().map(|(k, (n, _))| (n.clone(), positional.len() + k)).collect();
    let mut tpl_text = tpl;
    let newline = id == BI_FORMAT_ARGS_NL;
    if newline {
        tpl_text.push('\n');
    }
    let mut captures = vec![];
    let pieces = parse_template(&tpl_text, positional.len(), &names, &mut captures)?;
    let call_ctx = ex.toks.ctx[tpl_tok];
    let mut e = Emit::new(ex, call, m);
    e.open('[');
    let mut n = 0;
    for &(a, b) in positional.iter().chain(named.iter().map(|(_, r)| r)) {
        if n > 0 {
            e.punct(',', false);
        }
        e.copy(a, b);
        n += 1;
    }
    for c in &captures {
        if n > 0 {
            e.punct(',', false);
        }
        let sym = e.ex.syms.intern(&mut e.ex.src, c.as_bytes());
        e.raw(kind::IDENT, 0, e.span.0, e.span.1, sym, call_ctx);
        n += 1;
    }
    e.close(']');
    let idx = ex.formats.len() as u32;
    ex.formats.push(FormatArgs { pieces, n_args: n, newline, is_const: id == BI_CONST_FORMAT_ARGS });
    ex.last_format = Some(idx);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn templates() {
        let mut caps = vec![];
        let p = parse_template("a{}b{0:>8.3}{x:?}{{}}{:#x}", 2, &[], &mut caps).unwrap();
        assert_eq!(caps, ["x"]);
        assert_eq!(p.len(), 7);
        match &p[4] {
            Piece::Arg(a) => assert_eq!((a.arg, a.trait_), (2, FmtTrait::Debug)),
            _ => panic!(),
        }
        match &p[1] {
            Piece::Arg(a) => assert_eq!((a.arg, a.align, a.width, a.precision), (0, 0, Count::None, Count::None)),
            _ => panic!(),
        }
        match &p[3] {
            Piece::Arg(a) => assert_eq!((a.arg, a.align, a.width, a.precision), (0, 3, Count::Lit(8), Count::Lit(3))),
            _ => panic!(),
        }
        assert!(parse_template("{", 0, &[], &mut caps).is_err());
    }

    #[test]
    fn widths_before_the_trait() {
        let mut caps = vec![];
        let p = parse_template("{:02x}{:4X}{:#010b}{:1$}{:w$.2e}", 2, &[("w".into(), 1)], &mut caps).unwrap();
        let args: Vec<(u32, Count, Count, FmtTrait)> = p
            .iter()
            .map(|x| match x {
                Piece::Arg(a) => (a.flags, a.width, a.precision, a.trait_),
                _ => panic!(),
            })
            .collect();
        assert_eq!(args[0], (8, Count::Lit(2), Count::None, FmtTrait::LowerHex));
        assert_eq!(args[1], (0, Count::Lit(4), Count::None, FmtTrait::UpperHex));
        assert_eq!(args[2], (4 | 8, Count::Lit(10), Count::None, FmtTrait::Binary));
        assert_eq!(args[3], (0, Count::Arg(1), Count::None, FmtTrait::Display));
        assert_eq!(args[4], (0, Count::Arg(1), Count::Lit(2), FmtTrait::LowerExp));
    }
}
