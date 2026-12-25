//! Helpers for builtins that synthesize tokens.

use super::{Call, FormatArgs};
use crate::driver::Expander;
use crate::tok::*;

/// What one builtin call does, recorded from a shared `&Expander` so that calls can be planned on any thread and
/// applied later in call order (`Expander::apply_builtin`): the expansion it begins (one context, at the base the
/// plan was made for), the texts it interns or adds to the source (in the order it asked for them), its output
/// tokens and its `format_args` record. Applying a plan made right before gives what expanding the call in place
/// gives: the same contexts, symbols, source text and tokens.
#[derive(Default)]
pub struct BuiltinPlan {
    /// Context base the tokens use (the expansion's context, `Emit::new`).
    pub base: u32,
    /// `Emit::new` began an expansion: macro, call token, call context.
    pub begin: Option<(u32, u32, u32)>,
    /// Texts to intern (`true`) or to add to the source (`false`), in order, as ranges of `bytes`.
    pub texts: Vec<(bool, u32, u32)>,
    pub bytes: Vec<u8>,
    pub toks: Vec<PTok>,
    /// Tokens `toks` stands for.
    pub n_tok: u32,
    pub format: Option<FormatArgs>,
}

/// Appends `bytes` as a Rust double-quoted string literal (`"..."` with standard escapes) into `out`.
pub(crate) fn push_quoted_str_bytes(bytes: &[u8], out: &mut Vec<u8>) {
    out.reserve(bytes.len() + 2);
    out.push(b'"');
    let mut run = 0usize;
    for (i, &b) in bytes.iter().enumerate() {
        let esc: &[u8] = match b {
            b'"' => b"\\\"",
            b'\\' => b"\\\\",
            b'\n' => b"\\n",
            b'\r' => b"\\r",
            b'\t' => b"\\t",
            b'\0' => b"\\0",
            _ => continue,
        };
        if run < i {
            out.extend_from_slice(&bytes[run..i]);
        }
        out.extend_from_slice(esc);
        run = i + 1;
    }
    if run < bytes.len() {
        out.extend_from_slice(&bytes[run..]);
    }
    out.push(b'"');
}

/// One entry of a builtin's output.
#[derive(Clone, Copy, Debug)]
pub enum PTok {
    /// A token: kind, flags, lo, hi, aux, context.
    Tok(u8, u8, u32, u32, u32, u32),
    /// A token whose `aux` is the symbol text `k` of `BuiltinPlan::texts` becomes.
    Sym(u8, u8, u32, u32, u32, u32),
    /// A literal whose `lo..hi` is where text `k` lands in the source: kind, text.
    Src(u8, u32),
    /// Tokens `a..b` of the buffer, with their contexts.
    Copy(u32, u32),
}

impl BuiltinPlan {
    pub fn new(base: u32) -> BuiltinPlan {
        BuiltinPlan { base, ..Default::default() }
    }

    /// Text `k` (an index into `texts`) for `bytes`.
    fn text(&mut self, intern: bool, bytes: &[u8]) -> u32 {
        let lo = self.bytes.len() as u32;
        self.bytes.extend_from_slice(bytes);
        self.finish_text(intern, lo)
    }

    #[inline]
    fn finish_text(&mut self, intern: bool, lo: u32) -> u32 {
        self.texts.push((intern, lo, self.bytes.len() as u32));
        self.texts.len() as u32 - 1
    }

    pub(crate) fn push_str_lit(&mut self, value: &str) {
        let lo = self.bytes.len() as u32;
        push_quoted_str_bytes(value.as_bytes(), &mut self.bytes);
        let k = self.finish_text(false, lo);
        self.push(PTok::Src(kind::LIT_STR, k));
    }

    pub(crate) fn push_byte_str_lit(&mut self, bytes: &[u8]) {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let lo = self.bytes.len() as u32;
        self.bytes.reserve(bytes.len() + 3);
        self.bytes.extend_from_slice(b"b\"");
        for &b in bytes {
            match b {
                b'"' => self.bytes.extend_from_slice(b"\\\""),
                b'\\' => self.bytes.extend_from_slice(b"\\\\"),
                0x20..=0x7e => self.bytes.push(b),
                _ => self.bytes.extend_from_slice(&[b'\\', b'x', HEX[(b >> 4) as usize], HEX[(b & 0xf) as usize]]),
            }
        }
        self.bytes.push(b'"');
        let k = self.finish_text(false, lo);
        self.push(PTok::Src(kind::LIT_BYTE_STR, k));
    }

    pub(crate) fn push_int_lit(&mut self, mut n: u64) {
        let mut buf = [0u8; 20];
        let mut i = buf.len();
        loop {
            i -= 1;
            buf[i] = b'0' + (n % 10) as u8;
            n /= 10;
            if n == 0 {
                break;
            }
        }
        let k = self.text(false, &buf[i..]);
        self.push(PTok::Src(kind::LIT_INT, k));
    }

    fn push(&mut self, t: PTok) {
        self.n_tok += match t {
            PTok::Copy(a, b) => b - a,
            _ => 1,
        };
        self.toks.push(t);
    }

    /// Appends a copy of existing tokens `a..b` (with their contexts), allocating no hygiene context.
    pub(crate) fn copy_range(&mut self, a: usize, b: usize) {
        if a < b {
            self.push(PTok::Copy(a as u32, b as u32));
        }
    }

    /// Appends a single literal token directly, allocating no hygiene context.
    pub(crate) fn push_tok(&mut self, k: u8, f: u8, lo: u32, hi: u32, aux: u32, ctx: u32) {
        self.push(PTok::Tok(k, f, lo, hi, aux, ctx));
    }

    /// Writes the output at token `at` of `dst`, shifting any token whose context equals `old_base` to `new_base`
    /// on the fly (so rebasing runs in parallel with writing).
    ///
    /// # Safety
    /// `at..at + n_tok` is in bounds of `dst`, written by this caller only, and every copied range is in `src`.
    pub(crate) unsafe fn write_raw_rebased(
        &self,
        res: &[(u32, u32)],
        src: crate::plan::SrcCols,
        dst: &crate::plan::Cols,
        at: usize,
        old_base: u32,
        new_base: u32,
    ) {
        let mut d = at;
        let remap = |c: u32| if old_base != new_base && c == old_base { new_base } else { c };
        let put = |d: &mut usize, kind_: u8, flags: u8, lo: u32, hi: u32, aux: u32, ctx: u32| {
            let idx = *d;
            // SAFETY: the caller's contract.
            unsafe {
                dst.kind.set(idx, kind_);
                dst.flags.set(idx, flags);
                dst.lo.set(idx, lo);
                dst.hi.set(idx, hi);
                dst.aux.set(idx, aux);
                dst.ctx.set(idx, ctx);
            }
            *d = idx + 1;
        };
        for &t in &self.toks {
            match t {
                PTok::Tok(k, f, lo, hi, aux, ctx) => put(&mut d, k, f, lo, hi, aux, remap(ctx)),
                PTok::Sym(k, f, lo, hi, text, ctx) => put(&mut d, k, f, lo, hi, res[text as usize].0, remap(ctx)),
                PTok::Src(k, text) => {
                    let (lo, hi) = res[text as usize];
                    put(&mut d, k, 0, lo, hi, NO_SYM, 0)
                }
                PTok::Copy(a, b) => {
                    let (a, b) = (a as usize, b as usize);
                    let c = b - a;
                    if c > 0 {
                        // SAFETY: `d..d + c` is within `at..at + n_tok`, owned exclusively by this call, and disjoint
                        // from `src[a..b]`.
                        unsafe { src.copy_to(dst, a, d, c) };
                        d += c;
                    }
                }
            }
        }
    }

    /// Writes the output at token `at` of `dst`, with `res[k]` what text `k` became (`(symbol, 0)` or `(lo, hi)`),
    /// copying from `src`.
    ///
    /// # Safety
    /// `at..at + n_tok` is in bounds of `dst`, written by this caller only, and every copied range is in `src`.
    pub(crate) unsafe fn write_raw(
        &self,
        res: &[(u32, u32)],
        src: crate::plan::SrcCols,
        dst: &crate::plan::Cols,
        at: usize,
    ) {
        // SAFETY: the caller's contract.
        unsafe { self.write_raw_rebased(res, src, dst, at, 0, 0) }
    }
}

impl Expander {
    /// Applies `p`'s effects in call order, appending each resolved text `(symbol, 0)` or `(lo, hi)` into `out` and
    /// returning the appended range `(rlo, rhi)`. Zero per-call `Vec` allocation on hot commit loops.
    pub(crate) fn apply_effects_into(&mut self, p: &mut BuiltinPlan, out: &mut Vec<(u32, u32)>) -> (u32, u32) {
        if let Some((m, tok, call_ctx)) = p.begin {
            let (_, base) = self.hyg.begin(m, crate::hygiene::TRANSP_SEMI, &[0], tok, call_ctx);
            debug_assert_eq!(base, p.base, "a builtin plan applied at another context base");
        }
        let rlo = out.len() as u32;
        if !p.texts.is_empty() {
            out.reserve(p.texts.len());
            for &(intern, lo, hi) in &p.texts {
                let text = &p.bytes[lo as usize..hi as usize];
                let entry = if intern { (self.syms.intern(&mut self.src, text), 0) } else { self.src.add(text) };
                out.push(entry);
            }
        }
        if let Some(f) = p.format.take() {
            self.last_format = Some(self.formats.len() as u32);
            self.formats.push(f);
        }
        (rlo, out.len() as u32)
    }

    /// The effects of `p`, in the order the call made them: the expansion it begins (its context lands at
    /// `p.base` when that is the expander's next context, which the caller sees to), its texts interned or added
    /// to the source, its format record (`last_format`). Returns what each text became: `(symbol, 0)` or `(lo, hi)`.
    pub(crate) fn apply_effects(&mut self, p: &mut BuiltinPlan) -> Vec<(u32, u32)> {
        let mut res = Vec::with_capacity(p.texts.len());
        self.apply_effects_into(p, &mut res);
        res
    }

    /// Applies `p` (made for the expander's next context base) in place: its effects, then its tokens at the end of
    /// the buffer. The same as expanding the call there.
    pub fn apply_builtin(&mut self, p: &mut BuiltinPlan) {
        let res = self.apply_effects(p);
        let (base, n) = (self.toks.len(), p.n_tok as usize);
        let (src, cols) = crate::plan::Cols::spare_with_src(&mut self.toks, n);
        // SAFETY: `n` tokens of spare capacity past `base` (`Cols::spare_with_src`), written by this call only; the
        // copied ranges are tokens below `base` read through `src`.
        unsafe {
            p.write_raw(&res, src, &cols, 0);
            self.toks.set_len(base + n);
        }
    }
}

/// Emits a builtin's output into its plan.
pub struct Emit<'a> {
    pub ex: &'a Expander,
    pub plan: &'a mut BuiltinPlan,
    /// Context of the tokens the builtin introduces (its expansion's mark), and the span they borrow.
    pub ctx: u32,
    pub span: (u32, u32),
    pub call_ctx: u32,
}

impl<'a> Emit<'a> {
    /// Begins the call's expansion (one context, semi-transparent).
    pub fn new(ex: &'a Expander, plan: &'a mut BuiltinPlan, call: &Call, macro_id: u32) -> Emit<'a> {
        let t = call.path_tok as usize;
        let call_ctx = ex.toks.ctx[t];
        plan.begin = Some((macro_id, call.path_tok, call_ctx));
        let span = (ex.toks.lo[t], ex.toks.hi[t]);
        Emit { ex, ctx: plan.base, span, call_ctx, plan }
    }

    pub fn raw(&mut self, kind_: u8, flags: u8, lo: u32, hi: u32, aux: u32, ctx: u32) {
        self.plan.push(PTok::Tok(kind_, flags, lo, hi, aux, ctx));
    }
    /// An identifier `name` (interned) in context `ctx`.
    pub fn ident_in(&mut self, name: &str, ctx: u32) {
        let (lo, hi) = self.span;
        match self.ex.syms.peek(&self.ex.src, name.as_bytes()) {
            Some(s) => self.raw(kind::IDENT, 0, lo, hi, s, ctx),
            None => {
                let k = self.plan.text(true, name.as_bytes());
                self.plan.push(PTok::Sym(kind::IDENT, 0, lo, hi, k, ctx));
            }
        }
    }
    pub fn ident(&mut self, name: &str) {
        self.ident_in(name, self.ctx);
    }
    /// A user's identifier `name` in context `ctx`, raw when it is a keyword (`format!("{type}")` with a local
    /// `r#type` captures `r#type`).
    pub fn user_ident_in(&mut self, name: &str, ctx: u32) {
        match self.ex.syms.peek(&self.ex.src, name.as_bytes()) {
            Some(s) if crate::frag::reserved(s) && !matches!(name, "self" | "Self" | "super" | "crate" | "_") => {
                let (lo, hi) = self.span;
                self.raw(kind::IDENT, crate::tok::F_RAW, lo, hi, s, ctx)
            }
            _ => self.ident_in(name, ctx),
        }
    }
    pub fn dollar_crate(&mut self) {
        self.raw(kind::IDENT, 0, self.span.0, self.span.1, DOLLAR_CRATE, self.ctx);
    }
    pub fn punct(&mut self, c: char, joint: bool) {
        self.raw(kind::PUNCT, if joint { F_JOINT } else { 0 }, self.span.0, self.span.1, c as u32, 0);
    }
    pub fn open(&mut self, c: char) {
        let k = match c {
            '(' => kind::OPEN_PAREN,
            '[' => kind::OPEN_BRACKET,
            _ => kind::OPEN_BRACE,
        };
        self.raw(k, 0, self.span.0, self.span.1, c as u32, 0);
    }
    pub fn close(&mut self, c: char) {
        let k = match c {
            ')' => kind::CLOSE_PAREN,
            ']' => kind::CLOSE_BRACKET,
            _ => kind::CLOSE_BRACE,
        };
        self.raw(k, 0, self.span.0, self.span.1, c as u32, 0);
    }
    /// `::` between path segments.
    pub fn colons(&mut self) {
        self.punct(':', true);
        self.punct(':', false);
    }
    /// `$crate::a::b` (the macro's own crate).
    pub fn crate_path(&mut self, segs: &[&str]) {
        self.dollar_crate();
        for s in segs {
            self.colons();
            self.ident(s);
        }
    }
    /// A literal of kind `kind_` whose text is added to the source.
    pub(crate) fn lit(&mut self, kind_: u8, text: &[u8]) {
        let k = self.plan.text(false, text);
        self.plan.push(PTok::Src(kind_, k));
    }
    pub fn str_lit(&mut self, value: &str) {
        self.plan.push_str_lit(value);
    }
    pub fn byte_str_lit(&mut self, bytes: &[u8]) {
        self.plan.push_byte_str_lit(bytes);
    }
    pub fn int_lit(&mut self, n: u64) {
        self.plan.push_int_lit(n);
    }
    /// Copies tokens `lo..hi` unchanged (contexts included).
    pub fn copy(&mut self, lo: usize, hi: usize) {
        if hi > lo {
            self.plan.push(PTok::Copy(lo as u32, hi as u32));
        }
    }
}

/// Copies tokens `lo..hi` into `plan` (contexts included) without beginning an expansion (`pattern_type!`).
pub fn copy_plain(plan: &mut BuiltinPlan, lo: usize, hi: usize) {
    if hi > lo {
        plan.push(PTok::Copy(lo as u32, hi as u32));
    }
}

/// Concise token-stream emitter over `&mut Emit` (`@crate`, `@str(s)`, `@id(s)`, `@copy(a, b)`, `@{ code }`).
macro_rules! emit {
    ($e:expr; $($toks:tt)*) => {{ $crate::builtins::emit!(@go $e; $($toks)*); }};
    (@go $e:expr;) => {};
    (@go $e:expr; @{ $($code:tt)* } $($rest:tt)*) => {{ $($code)* } $crate::builtins::emit!(@go $e; $($rest)*);};
    (@go $e:expr; @crate $($rest:tt)*) => { $e.dollar_crate(); $crate::builtins::emit!(@go $e; $($rest)*); };
    (@go $e:expr; @str($s:expr) $($rest:tt)*) => { $e.str_lit($s); $crate::builtins::emit!(@go $e; $($rest)*); };
    (@go $e:expr; @id($s:expr) $($rest:tt)*) => { $e.ident($s); $crate::builtins::emit!(@go $e; $($rest)*); };
    (@go $e:expr; @copy($a:expr, $b:expr) $($rest:tt)*) => { $e.copy($a, $b); $crate::builtins::emit!(@go $e; $($rest)*); };
    (@go $e:expr; ( $($inner:tt)* ) $($rest:tt)*) => { $e.open('('); $crate::builtins::emit!(@go $e; $($inner)*); $e.close(')'); $crate::builtins::emit!(@go $e; $($rest)*); };
    (@go $e:expr; [ $($inner:tt)* ] $($rest:tt)*) => { $e.open('['); $crate::builtins::emit!(@go $e; $($inner)*); $e.close(']'); $crate::builtins::emit!(@go $e; $($rest)*); };
    (@go $e:expr; { $($inner:tt)* } $($rest:tt)*) => { $e.open('{'); $crate::builtins::emit!(@go $e; $($inner)*); $e.close('}'); $crate::builtins::emit!(@go $e; $($rest)*); };
    (@go $e:expr; :: $($rest:tt)*) => { $e.colons(); $crate::builtins::emit!(@go $e; $($rest)*); };
    (@go $e:expr; => $($rest:tt)*) => { $e.punct('=', true); $e.punct('>', false); $crate::builtins::emit!(@go $e; $($rest)*); };
    (@go $e:expr; += $($rest:tt)*) => { $e.punct('+', true); $e.punct('=', false); $crate::builtins::emit!(@go $e; $($rest)*); };
    (@go $e:expr; _ $($rest:tt)*) => { $e.ident("_"); $crate::builtins::emit!(@go $e; $($rest)*); };
    (@go $e:expr; $id:ident $($rest:tt)*) => { $e.ident(stringify!($id)); $crate::builtins::emit!(@go $e; $($rest)*); };
    (@go $e:expr; $lit:literal $($rest:tt)*) => { $e.lit($crate::tok::kind::LIT_INT, stringify!($lit).as_bytes()); $crate::builtins::emit!(@go $e; $($rest)*); };
    (@go $e:expr; $p:tt $($rest:tt)*) => { $e.punct(stringify!($p).as_bytes()[0] as char, false); $crate::builtins::emit!(@go $e; $($rest)*); };
}
pub(crate) use emit;

/// Splits `lo..hi` at depth-0 commas.
pub fn split_commas(t: &Toks, lo: usize, hi: usize) -> Vec<(usize, usize)> {
    let mut v = vec![];
    let mut start = lo;
    let mut i = lo;
    while i < hi {
        if kind::is_open(t.kind[i]) {
            i = group_end(&t.view(), i, hi) + 1;
            continue;
        }
        if t.kind[i] == kind::PUNCT && t.aux[i] == b',' as u32 {
            v.push((start, i));
            start = i + 1;
        }
        i += 1;
    }
    if start < hi {
        v.push((start, hi));
    }
    v
}

/// Splits `lo..hi` into comma-separated expressions, as rustc's parser does for `assert!` and `format_args!`: a part
/// ends where the expression starting there ends (`frag::expr::skip_expr`), so the comma of `f::<A, B>()` stays
/// inside it. A part that is no expression, or does not end at a comma, ends at the next depth-0 comma instead.
pub fn split_exprs(t: &Toks, lo: usize, hi: usize) -> Vec<(usize, usize)> {
    let rec = crate::frag::Rec { v: t.view(), end: hi };
    let comma = |i: usize| t.kind[i] == kind::PUNCT && t.aux[i] == b',' as u32;
    let mut v = vec![];
    let mut i = lo;
    while i < hi {
        let e = crate::frag::expr::skip_expr(&rec, i) as usize;
        let end = if e != NONE as usize && e > i && (e == hi || comma(e)) {
            e
        } else {
            split_commas(t, i, hi).first().map_or(hi, |p| p.1)
        };
        v.push((i, end));
        i = end + 1;
    }
    v
}

/// Value of a string literal token (escapes resolved, raw strings unwrapped).
pub fn unquote(text: &[u8], kind_: u8) -> Option<String> {
    let s = std::str::from_utf8(text).ok()?;
    let s = s.trim_start_matches(['b', 'c']);
    if kind_ == kind::LIT_RAW_STR || kind_ == kind::LIT_RAW_BYTE_STR || kind_ == kind::LIT_RAW_C_STR {
        let s = s.trim_start_matches('r');
        let n = s.chars().take_while(|&c| c == '#').count();
        return Some(s[n + 1..s.len() - n - 1].replace("\r\n", "\n"));
    }
    let inner = &s[1..s.len() - 1];
    let mut out = String::new();
    let mut it = inner.chars().peekable();
    while let Some(c) = it.next() {
        // A `\r\n` line ending is `\n` (rustc normalizes source files).
        if c == '\r' && it.peek() == Some(&'\n') {
            continue;
        }
        if c != '\\' {
            out.push(c);
            continue;
        }
        match it.next()? {
            'n' => out.push('\n'),
            'r' => out.push('\r'),
            't' => out.push('\t'),
            '0' => out.push('\0'),
            '\\' => out.push('\\'),
            '\'' => out.push('\''),
            '"' => out.push('"'),
            'x' => {
                let h: String = [it.next()?, it.next()?].iter().collect();
                out.push(u8::from_str_radix(&h, 16).ok()? as char);
            }
            'u' => {
                it.next()?;
                let mut h = String::new();
                for c in it.by_ref() {
                    if c == '}' {
                        break;
                    }
                    h.push(c);
                }
                out.push(char::from_u32(u32::from_str_radix(&h.replace('_', ""), 16).ok()?)?);
            }
            '\n' | '\r' => {
                while it.peek().is_some_and(|c| c.is_whitespace()) {
                    it.next();
                }
            }
            _ => return None,
        }
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_alloc_lits_exact_bytes() {
        let mut plan = BuiltinPlan::new(0);
        plan.push_str_lit("");
        plan.push_str_lit("hello world");
        plan.push_str_lit("a\"b\\c\nd\re\tf\0λ🚀");
        plan.push_byte_str_lit(b"");
        plan.push_byte_str_lit(b"hi\"\\\x00\x0a\x1f ~\x7f\xff");
        plan.push_int_lit(0);
        plan.push_int_lit(42);
        plan.push_int_lit(u64::MAX);
        let out: Vec<&[u8]> =
            plan.texts.iter().map(|&(_, lo, hi)| &plan.bytes[lo as usize..hi as usize]).collect();
        assert_eq!(out[0], br#""""#);
        assert_eq!(out[1], br#""hello world""#);
        assert_eq!(out[2], "\"a\\\"b\\\\c\\nd\\re\\tf\\0λ🚀\"".as_bytes());
        assert_eq!(out[3], br#"b"""#);
        assert_eq!(out[4], br#"b"hi\"\\\x00\x0a\x1f ~\x7f\xff""#);
        assert_eq!(out[5], b"0");
        assert_eq!(out[6], b"42");
        assert_eq!(out[7], b"18446744073709551615");
    }
}
