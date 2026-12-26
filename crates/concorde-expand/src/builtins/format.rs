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
}

fn parse_template(
    tpl: &str,
    n_explicit: usize,
    named: &[(String, usize)],
    captures: &mut Vec<String>,
) -> Result<Vec<Piece>, String> {
    let bytes = tpl.as_bytes();
    let (mut pieces, mut lit, mut i, mut next) = (vec![], String::new(), 0usize, 0u32);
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
    while i < bytes.len() {
        let start = i;
        while i < bytes.len() && bytes[i] != b'{' && bytes[i] != b'}' {
            i += 1;
        }
        if i > start {
            lit.push_str(&tpl[start..i]);
        }
        if i >= bytes.len() {
            break;
        }
        match bytes[i] {
            b'{' if bytes.get(i + 1) == Some(&b'{') => {
                lit.push('{');
                i += 2;
            }
            b'}' if bytes.get(i + 1) == Some(&b'}') => {
                lit.push('}');
                i += 2;
            }
            b'}' => return Err("invalid format string: unmatched `}` found".into()),
            b'{' => {
                let rel_end = bytes[i + 1..]
                    .iter()
                    .position(|&b| b == b'}')
                    .ok_or("invalid format string: expected `}` but string was terminated")?;
                let end = i + 1 + rel_end;
                let body = &tpl[i + 1..end];
                let (arg, spec) = body.split_once(':').unwrap_or((body, ""));
                let arg = arg.trim();
                let mut p = Placeholder {
                    arg: 0,
                    trait_: FmtTrait::Display,
                    fill: ' ',
                    align: 0,
                    flags: 0,
                    width: Count::None,
                    precision: Count::None,
                };
                if spec == "?" {
                    p.trait_ = FmtTrait::Debug;
                } else if !spec.is_empty() {
                    let mut s = spec;
                    let al = |c: char| match c {
                        '<' => 1,
                        '^' => 2,
                        '>' => 3,
                        _ => 0,
                    };
                    let mut chars = s.chars();
                    let c0 = chars.next();
                    let c1 = chars.next();
                    if let (Some(fill), Some(align_c)) = (c0, c1)
                        && al(align_c) != 0
                    {
                        p.fill = fill;
                        p.align = al(align_c);
                        s = chars.as_str();
                    } else if let Some(align_c) = c0
                        && al(align_c) != 0
                    {
                        p.align = al(align_c);
                        s = &s[1..];
                    }
                    for (c, bit) in [('+', 1), ('-', 2), ('#', 4)] {
                        if let Some(rest) = s.strip_prefix(c) {
                            p.flags |= bit;
                            s = rest;
                        }
                    }
                    if let Some(rest) = s.strip_prefix('0')
                        && !rest.starts_with('$')
                    {
                        p.flags |= 8;
                        s = rest;
                    }
                    // `count := integer | argument '$'`, `argument := integer | identifier`: `{:02x}` is width 2 then `x`.
                    let count = |s: &mut &str, captures: &mut Vec<String>| -> Count {
                        let dig_end = s.bytes().take_while(u8::is_ascii_digit).count();
                        if dig_end > 0 {
                            let digits = &s[..dig_end];
                            let rest = &s[dig_end..];
                            let n = digits.parse().unwrap_or(u32::MAX);
                            return if let Some(after) = rest.strip_prefix('$') {
                                *s = after;
                                Count::Arg(n)
                            } else {
                                *s = rest;
                                Count::Lit(n)
                            };
                        }
                        let word_end = s
                            .char_indices()
                            .take_while(|&(_, c)| c.is_alphanumeric() || c == '_')
                            .last()
                            .map_or(0, |(idx, c)| idx + c.len_utf8());
                        if word_end > 0
                            && let Some(after) = s[word_end..].strip_prefix('$')
                        {
                            let word = &s[..word_end];
                            *s = after;
                            return Count::Arg(by_name(word, captures));
                        }
                        Count::None
                    };
                    p.width = count(&mut s, captures);
                    if let Some(rest) = s.strip_prefix('.') {
                        s = rest;
                        if let Some(rest) = s.strip_prefix('*') {
                            s = rest;
                            p.precision = Count::Arg(next);
                            next += 1;
                        } else {
                            p.precision = count(&mut s, captures);
                        }
                    }
                    p.trait_ = match s.trim_end() {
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
                }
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
            _ => unreachable!(),
        }
    }
    if !lit.is_empty() {
        pieces.push(Piece::Lit(lit));
    }
    Ok(pieces)
}

/// An argument of a `format_args!`: an expression's tokens, or an implicit capture (`{x}`: an identifier in the context
/// of the template's literal).
#[derive(Clone, Debug)]
enum Arg {
    Expr(usize, usize),
    Capture(String, u32),
}

/// The template and arguments of a `format_args!`-family call (builtin `id`) whose arguments are `lo..hi`: the pieces
/// and the arguments in rustc's order (positional, named, implicit captures).
fn parse_call(ex: &Expander, call: &Call, lo: usize, hi: usize, id: u32) -> Result<(Vec<Piece>, Vec<Arg>), String> {
    let parts = split_exprs(&ex.toks, lo, hi);
    let first = *parts.first().ok_or("requires at least a format string argument")?;
    let tpl = lit::arg_string(ex, call, first.0, first.1)?;
    let tpl_tok = (first.0..first.1).find(|&i| ex.toks.flags[i] & F_INVIS == 0).unwrap_or(first.0);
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
    let names: Vec<(String, usize)> = if named.is_empty() {
        Vec::new()
    } else {
        named.iter().enumerate().map(|(k, (n, _))| (n.clone(), positional.len() + k)).collect()
    };
    let mut tpl_text = tpl;
    if id == BI_FORMAT_ARGS_NL {
        tpl_text.push('\n');
    }
    let mut captures = vec![];
    let pieces = parse_template(&tpl_text, positional.len(), &names, &mut captures)?;
    let ctx = ex.toks.ctx[tpl_tok];
    let args = positional
        .iter()
        .chain(named.iter().map(|(_, r)| r))
        .map(|&(a, b)| Arg::Expr(a, b))
        .chain(captures.into_iter().map(|c| Arg::Capture(c, ctx)))
        .collect();
    Ok((pieces, args))
}

/// Output of planning a body `ENTRY_EXPR` `format_args!`/`format_args_nl!`/`const_format_args!` call:
/// zero-argument calls (including plain string literals and literal-inlined / flattened calls with 0 surviving args)
/// bypass `BuiltinPlan` allocation, token emission, `syn.parse_fragments`, `append_parsed_roots`, and `kill_scan`.
pub enum BodyFormatPlan {
    Direct(FormatArgs),
    Planned(Box<BuiltinPlan>, Result<(), String>),
}

/// Fast path for a single plain string literal format call (`format_args!("hello")` / `format_args_nl!("hello",)`)
/// with no `{` or `}` placeholders: avoids `split_exprs`, `flatten`, and `inline_literals` allocations entirely.
fn try_plain_literal_format(ex: &Expander, call: &Call, id: u32) -> Option<FormatArgs> {
    let (lo, mut hi) = call.args;
    let t = &ex.toks;
    if hi > lo + 1 && t.kind[hi - 1] == kind::PUNCT && t.aux[hi - 1] == b',' as u32 {
        hi -= 1;
    }
    if hi != lo + 1 {
        return None;
    }
    let kd = t.kind[lo];
    if !matches!(kd, kind::LIT_STR | kind::LIT_RAW_STR) {
        return None;
    }
    let raw = ex.src.text(t.lo[lo], t.hi[lo]);
    if raw.contains(&b'{') || raw.contains(&b'}') {
        return None;
    }
    let mut s = unquote(raw, kd)?;
    if id == BI_FORMAT_ARGS_NL {
        s.push('\n');
    }
    let pieces = if s.is_empty() { Vec::new() } else { vec![Piece::Lit(s)] };
    Some(FormatArgs { pieces, n_args: 0 })
}

pub fn plan_body_format(ex: &Expander, m: u32, id: u32, call: &Call, base: u32) -> BodyFormatPlan {
    if let Some(fmt) = try_plain_literal_format(ex, call, id) {
        return BodyFormatPlan::Direct(fmt);
    }
    let (lo, hi) = call.args;
    let parsed = (|| -> Result<(Vec<Piece>, Vec<Arg>, Vec<bool>), String> {
        let (pieces, mut args) = parse_call(ex, call, lo, hi, id)?;
        let pieces = flatten(ex, call, pieces, &mut args)?;
        let (pieces, keep) = inline_literals(ex, pieces, &args);
        Ok((pieces, args, keep))
    })();
    match parsed {
        Ok((pieces, args, keep)) => {
            if !keep.contains(&true) {
                return BodyFormatPlan::Direct(FormatArgs { pieces, n_args: 0 });
            }
            let mut p = Box::new(BuiltinPlan::new(base));
            emit_format_args(ex, &mut p, m, call, pieces, &args, &keep);
            BodyFormatPlan::Planned(p, Ok(()))
        }
        Err(err) => BodyFormatPlan::Planned(Box::new(BuiltinPlan::new(base)), Err(err)),
    }
}

fn emit_format_args(
    ex: &Expander,
    p: &mut BuiltinPlan,
    m: u32,
    call: &Call,
    pieces: Vec<Piece>,
    args: &[Arg],
    keep: &[bool],
) {
    let mut e = Emit::new(ex, p, call, m);
    e.open('[');
    let mut n = 0;
    for (arg, _) in args.iter().zip(keep).filter(|x| *x.1) {
        if n > 0 {
            e.punct(',', false);
        }
        match arg {
            Arg::Expr(a, b) => e.copy(*a, *b),
            Arg::Capture(c, ctx) => e.user_ident_in(c, *ctx),
        }
        n += 1;
    }
    e.close(']');
    e.plan.format = Some(FormatArgs { pieces, n_args: n });
}

pub fn expand(ex: &Expander, p: &mut BuiltinPlan, m: u32, id: u32, call: &Call) -> Result<(), String> {
    let (lo, hi) = call.args;
    let (pieces, mut args) = parse_call(ex, call, lo, hi, id)?;
    let pieces = flatten(ex, call, pieces, &mut args)?;
    let (pieces, keep) = inline_literals(ex, pieces, &args);
    emit_format_args(ex, p, m, call, pieces, &args, &keep);
    Ok(())
}

/// The argument index of every placeholder of `pieces` and of their widths and precisions taken from arguments.
fn for_all_indexes(pieces: &mut [Piece], mut f: impl FnMut(&mut u32)) {
    for piece in pieces {
        if let Piece::Arg(p) = piece {
            f(&mut p.arg);
            for c in [&mut p.width, &mut p.precision] {
                if let Count::Arg(a) = c {
                    f(a);
                }
            }
        }
    }
}

/// rustc's `flatten_format_args` (ast lowering): a `{}` or `{:?}` placeholder whose argument (through parentheses
/// and `&`) is itself a `format_args!` call, an argument no other placeholder uses, takes the inner call's pieces in
/// its place, and the inner arguments take the outer argument's place, in order. So `panic!("x: {}",
/// format_args!("y"))` (what `todo!("y")` and `unreachable!("y")` expand to) is the literal `"x: y"`: a `&str` panic
/// payload, not a `String`. The pieces added are looked at again (nested calls flatten too).
fn flatten(ex: &Expander, call: &Call, mut pieces: Vec<Piece>, args: &mut Vec<Arg>) -> Result<Vec<Piece>, String> {
    let mut i = 0;
    // Each round either moves `i` on or replaces a call by its pieces, consuming the call's tokens: bounded by them.
    let mut fuel = (call.args.1 - call.args.0) + pieces.len() + 1;
    while i < pieces.len() && fuel > 0 {
        fuel -= 1;
        let inner = match &pieces[i] {
            Piece::Arg(p) if matches!(p.trait_, FmtTrait::Display | FmtTrait::Debug) => {
                let k = p.arg as usize;
                let alone = pieces
                    .iter()
                    .enumerate()
                    .all(|(j, q)| j == i || !matches!(q, Piece::Arg(q) if q.arg as usize == k));
                match args.get(k) {
                    Some(&Arg::Expr(a, b)) if alone => inner_call(ex, call, a, b).map(|c| (k, c)),
                    _ => None,
                }
            }
            _ => None,
        };
        let Some((k, (ilo, ihi, iid))) = inner else {
            i += 1;
            continue;
        };
        let (mut ipieces, iargs) = parse_call(ex, call, ilo, ihi, iid)?;
        let n = iargs.len() as u32;
        // The arguments after the call move by the inner ones less the call; the inner pieces' by the call's place.
        for_all_indexes(&mut pieces, |a| {
            if *a > k as u32 {
                *a = *a + n - 1;
            }
        });
        for_all_indexes(&mut ipieces, |a| *a += k as u32);
        args.splice(k..=k, iargs);
        pieces.splice(i..=i, ipieces);
    }
    Ok(pieces)
}

/// Strips enclosing parentheses (including invisible groups) and leading `&` / `&mut` tokens from `a..b`.
fn unwrap_parens_and_refs(t: &Toks, mut a: usize, mut b: usize) -> (usize, usize) {
    loop {
        if b > a + 1 && t.kind[a] == kind::OPEN_PAREN && group_end(&t.view(), a, b) == b - 1 {
            (a, b) = (a + 1, b - 1);
        } else if b > a + 1 && t.kind[a] == kind::PUNCT && t.aux[a] == b'&' as u32 && t.flags[a] & F_JOINT == 0 {
            a += 1;
            if a + 1 < b && t.kind[a] == kind::IDENT && t.aux[a] == concorde_lex::sym::KW_MUT && t.flags[a] & F_RAW == 0
            {
                a += 1;
            }
        } else {
            return (a, b);
        }
    }
}

/// The arguments `lo..hi` and builtin of a `format_args!`, `format_args_nl!` or `const_format_args!` call that is
/// the whole expression `a..b` (through parentheses, invisible ones too, and `&`, `&mut`).
pub(super) fn inner_call(ex: &Expander, call: &Call, a: usize, b: usize) -> Option<(usize, usize, u32)> {
    let t = &ex.toks;
    let (a, b) = unwrap_parens_and_refs(t, a, b);
    // `[::] seg (:: seg)* ! ( .. )` needs at least 4 tokens and must end with a closing delimiter;
    // reject plain identifiers, field accesses, and literals before `pm_attr_path` allocates a path Vec.
    if b < a + 4 || !kind::is_close(t.kind[b - 1]) {
        return None;
    }
    let (segs, global, i) = ex.pm_attr_path(a, b);
    if segs.is_empty()
        || i + 1 >= b
        || !(t.kind[i] == kind::PUNCT && t.aux[i] == b'!' as u32)
        || !kind::is_open(t.kind[i + 1])
        || group_end(&t.view(), i + 1, b) != b - 1
    {
        return None;
    }
    let m = ex.resolve_path(call.node, &segs, global)?;
    let id = ex.macros[m as usize].builtin;
    matches!(id, BI_FORMAT_ARGS | BI_FORMAT_ARGS_NL | BI_CONST_FORMAT_ARGS).then_some((i + 2, b - 1, id))
}

/// rustc's `inline_literals` (ast lowering of `format_args!`): a `{}` placeholder with no options whose argument is a
/// string literal or an integer literal that fits its type (through parentheses and `&`) becomes literal text, and an
/// argument no placeholder uses any more is dropped; adjacent literal pieces are joined. Visible as
/// `Arguments::as_str` (`format_args!("x {}", 5)` is `"x 5"`) and so as a `&str` panic payload. Returns the pieces
/// and which arguments stay.
fn inline_literals(ex: &Expander, pieces: Vec<Piece>, args: &[Arg]) -> (Vec<Piece>, Vec<bool>) {
    let n = args.len();
    let mut out: Vec<Piece> = Vec::with_capacity(pieces.len());
    let mut inlined = vec![false; n];
    for piece in pieces {
        let text = match &piece {
            Piece::Arg(p)
                if p.trait_ == FmtTrait::Display
                    && p.fill == ' '
                    && p.align == 0
                    && p.flags == 0
                    && p.width == Count::None
                    && p.precision == Count::None =>
            {
                match args.get(p.arg as usize) {
                    Some(&Arg::Expr(a, b)) => literal_text(ex, a, b),
                    _ => None,
                }
                .inspect(|_| {
                    inlined[p.arg as usize] = true;
                })
            }
            _ => None,
        };
        match (text, out.last_mut()) {
            (Some(t), Some(Piece::Lit(l))) => l.push_str(&t),
            (Some(t), _) => out.push(Piece::Lit(t)),
            (None, Some(Piece::Lit(l))) if matches!(&piece, Piece::Lit(_)) => {
                if let Piece::Lit(s) = &piece {
                    l.push_str(s);
                }
            }
            (None, _) => out.push(piece),
        }
    }
    if !inlined.contains(&true) {
        return (out, vec![true; n]);
    }
    // An inlined argument another placeholder (or a width or precision) still uses stays.
    let mut keep: Vec<bool> = inlined.iter().map(|&i| !i).collect();
    for_all_indexes(&mut out, |a| {
        if let Some(k) = keep.get_mut(*a as usize) {
            *k = true;
        }
    });
    let mut map = vec![0u32; n];
    let mut next = 0;
    for (k, m) in map.iter_mut().enumerate() {
        *m = next;
        next += keep[k] as u32;
    }
    for_all_indexes(&mut out, |a| *a = map[*a as usize]);
    (out, keep)
}

/// The text a literal argument `a..b` is inlined as (`inline_literals`): a string literal's value, an integer
/// literal's decimal value if it fits its suffix's type (`i32` without one), through parentheses and `&`.
fn literal_text(ex: &Expander, a: usize, b: usize) -> Option<String> {
    let t = &ex.toks;
    let (a, b) = unwrap_parens_and_refs(t, a, b);
    if b != a + 1 {
        return None;
    }
    let kd = t.kind[a];
    match kd {
        kind::LIT_STR | kind::LIT_RAW_STR => unquote(ex.src.text(t.lo[a], t.hi[a]), kd),
        kind::LIT_INT => {
            let raw = ex.src.text(t.lo[a], t.hi[a]);
            let mut stack_buf = [0u8; 64];
            let owned;
            let digits: &str = if !raw.contains(&b'_') {
                std::str::from_utf8(raw).ok()?
            } else if raw.len() <= stack_buf.len() {
                let mut n = 0usize;
                for &ch in raw {
                    if ch != b'_' {
                        stack_buf[n] = ch;
                        n += 1;
                    }
                }
                std::str::from_utf8(&stack_buf[..n]).ok()?
            } else {
                owned = String::from_utf8_lossy(raw).replace('_', "");
                &owned
            };
            let (radix, body) = match digits.get(..2) {
                Some("0x") => (16, &digits[2..]),
                Some("0o") => (8, &digits[2..]),
                Some("0b") => (2, &digits[2..]),
                _ => (10, digits),
            };
            let split = body.find(|c: char| !c.is_digit(radix)).unwrap_or(body.len());
            let (num, suffix) = body.split_at(split);
            let v = u128::from_str_radix(num, radix).ok()?;
            let max: u128 = match suffix {
                "" | "i32" => i32::MAX as u128,
                "i8" => i8::MAX as u128,
                "i16" => i16::MAX as u128,
                "i64" | "isize" => i64::MAX as u128,
                "i128" => i128::MAX as u128,
                "u8" => u8::MAX as u128,
                "u16" => u16::MAX as u128,
                "u32" => u32::MAX as u128,
                "u64" | "usize" => u64::MAX as u128,
                "u128" => u128::MAX,
                _ => return None,
            };
            (v <= max).then(|| v.to_string())
        }
        _ => None,
    }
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

    #[test]
    fn trailing_whitespace_in_format_spec() {
        let mut caps = vec![];
        let p = parse_template("{:? } {:x } {: >5} {0 :? } {: }", 4, &[], &mut caps).unwrap();
        let args: Vec<(u32, char, u8, Count, FmtTrait)> = p
            .iter()
            .filter_map(|x| match x {
                Piece::Arg(a) => Some((a.arg, a.fill, a.align, a.width, a.trait_)),
                _ => None,
            })
            .collect();
        assert_eq!(
            args,
            vec![
                (0, ' ', 0, Count::None, FmtTrait::Debug),
                (1, ' ', 0, Count::None, FmtTrait::LowerHex),
                (2, ' ', 3, Count::Lit(5), FmtTrait::Display),
                (0, ' ', 0, Count::None, FmtTrait::Debug),
                (3, ' ', 0, Count::None, FmtTrait::Display),
            ]
        );
    }
}
