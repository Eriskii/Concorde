//! Terminal classification on the CPU: the same function as `syn_classify` in `shaders/tokens.metal`.
//!
//! One class per token (`classes`), computed from the token's own kind/flags/aux and, for punctuation, from the
//! `JOINT` neighbours up to two tokens either side, which is where `::`, `->`, `=>`, `..`, `..=` and `...` are glued.

use crate::classes as c;
use concorde_lex::{TokenFlags, TokenKind};

/// The token contract buffers the parser reads (`hi` is not needed). All slices have at least `n` valid entries,
/// except `lo` may be empty when `file_start` already holds direct token indices in `0..=n`.
#[derive(Clone, Copy)]
pub struct Tokens<'a> {
    pub kind: &'a [u8],
    pub flags: &'a [u8],
    pub lo: &'a [u32],
    pub aux: &'a [u32],
    /// `n_files + 1` byte offsets into the shared source buffer (only compared with `lo`), or direct token indices in
    /// `0..=n` when `lo` is empty.
    pub file_start: &'a [u32],
}

impl Tokens<'_> {
    pub fn n(&self) -> usize {
        self.kind.len()
    }

    pub fn n_files(&self) -> usize {
        self.file_start.len().saturating_sub(1)
    }

    /// Checks the slices are consistent.
    pub fn validate(&self) -> Result<(), String> {
        let n = self.kind.len();
        if self.flags.len() != n || (!self.lo.is_empty() && self.lo.len() != n) || self.aux.len() != n {
            return Err("token buffers have different lengths".into());
        }
        if self.file_start.is_empty() || self.file_start.windows(2).any(|w| w[0] > w[1]) {
            return Err("file_start must be non-empty and non-decreasing".into());
        }
        if self.lo.is_empty() && n > 0 && (*self.file_start.last().unwrap() as usize) > n {
            return Err("file_start exceeds token count when lo is empty".into());
        }
        if n >= (1 << 28) {
            return Err("more than 2^28 tokens (node references are token << 3 | j)".into());
        }
        Ok(())
    }
}

const fn punct_table() -> [u8; 256] {
    let mut t = [c::PUNCT_OTHER; 256];
    let map: [(u8, u8); 21] = [
        (b'+', c::PLUS),
        (b'-', c::MINUS),
        (b'*', c::STAR),
        (b'/', c::SLASH),
        (b'%', c::PERCENT),
        (b'^', c::CARET),
        (b'!', c::BANG),
        (b'&', c::AMP),
        (b'|', c::PIPE),
        (b'=', c::EQ),
        (b'<', c::LT),
        (b'>', c::GT),
        (b'@', c::AT),
        (b'.', c::DOT),
        (b',', c::COMMA),
        (b';', c::SEMI),
        (b':', c::COLON),
        (b'#', c::HASH),
        (b'$', c::DOLLAR),
        (b'?', c::QUESTION),
        (b'~', c::TILDE),
    ];
    let mut i = 0;
    while i < map.len() {
        t[map[i].0 as usize] = map[i].1;
        i += 1;
    }
    t
}
pub(super) static PUNCT: [u8; 256] = punct_table();

/// How a token kind is classified: a constant class, from the identifier's symbol, from the punctuation character,
/// or from the doc-comment style.
pub(super) const CONST: u8 = 0;
pub(super) const IDENT_MODE: u8 = 1;
const PUNCT_MODE: u8 = 2;
const DOC_MODE: u8 = 3;

const fn kind_tables() -> ([u8; 32], [u8; 32]) {
    let mut class = [c::ERROR; 32];
    let mut mode = [CONST; 32];
    class[TokenKind::Lifetime as usize] = c::LIFETIME;
    class[TokenKind::LitInt as usize] = c::LIT_INT;
    class[TokenKind::LitFloat as usize] = c::LIT_FLOAT;
    class[TokenKind::LitChar as usize] = c::LIT_CHAR;
    class[TokenKind::LitByte as usize] = c::LIT_BYTE;
    class[TokenKind::LitStr as usize] = c::LIT_STR;
    class[TokenKind::LitRawStr as usize] = c::LIT_STR;
    class[TokenKind::LitByteStr as usize] = c::LIT_OTHER;
    class[TokenKind::LitCStr as usize] = c::LIT_OTHER;
    class[TokenKind::LitRawByteStr as usize] = c::LIT_OTHER;
    class[TokenKind::LitRawCStr as usize] = c::LIT_OTHER;
    class[TokenKind::OpenParen as usize] = c::LPAREN;
    class[TokenKind::CloseParen as usize] = c::RPAREN;
    class[TokenKind::OpenBracket as usize] = c::LBRACK;
    class[TokenKind::CloseBracket as usize] = c::RBRACK;
    class[TokenKind::OpenBrace as usize] = c::LBRACE;
    class[TokenKind::CloseBrace as usize] = c::RBRACE;
    mode[TokenKind::Ident as usize] = IDENT_MODE;
    mode[TokenKind::Punct as usize] = PUNCT_MODE;
    mode[TokenKind::DocComment as usize] = DOC_MODE;
    (class, mode)
}
pub(super) static KIND_TABLES: ([u8; 32], [u8; 32]) = kind_tables();

/// Classifies tokens `lo..hi` into `out` (`out[k]` is the class of token `lo + k`): NEON on aarch64 (16 tokens per
/// step), the portable loop elsewhere. Both give the same classes, which `tests` below checks.
pub fn classify_range(t: &Tokens, lo: usize, hi: usize, out: &mut [u8]) {
    #[cfg(target_arch = "aarch64")]
    if concorde_cpu::Capabilities::global().has_neon() {
        return super::classify_neon::classify_range(t, lo, hi, out);
    }
    classify_scalar(t, lo, hi, out);
}

/// The portable loop: all four candidate classes of a token are computed and one is selected by table; only tokens
/// that can take part in gluing (a joint punct, or one following a joint punct) go through the neighbour logic.
pub fn classify_scalar(t: &Tokens, lo: usize, hi: usize, out: &mut [u8]) {
    debug_assert_eq!(out.len(), hi - lo);
    let n = t.n();
    let (class_of, mode_of) = &KIND_TABLES;
    let (joint_flag, punct_kind) = (TokenFlags::JOINT, TokenKind::Punct as usize);
    let mut prev_joint = lo > 0 && t.kind[lo - 1] == punct_kind as u8 && t.flags[lo - 1] & joint_flag != 0;
    for i in lo..hi {
        let (k, f, a) = (t.kind[i].min(31) as usize, t.flags[i], t.aux[i]);
        let ident = ident_class(a, f);
        let punct = if a < 256 { PUNCT[a as usize] } else { c::PUNCT_OTHER };
        let doc = if f & TokenFlags::DOC_INNER != 0 { c::DOC_INNER } else { c::DOC_OUTER };
        let mut cl = class_of[k];
        cl = if mode_of[k] == IDENT_MODE { ident } else { cl };
        cl = if mode_of[k] == PUNCT_MODE { punct } else { cl };
        cl = if mode_of[k] == DOC_MODE { doc } else { cl };
        let is_punct = k == punct_kind;
        let is_joint = is_punct & (f & joint_flag != 0);
        if is_joint | (prev_joint & is_punct) {
            cl = classify_punct(t, i, n);
        }
        out[i - lo] = cl;
        prev_joint = is_joint;
    }
}

/// The class of a non-raw identifier whose symbol `a` is not a keyword: `REUSE`, `PIN`, and `BUILTIN` (for Rust
/// 1.101 `k#name`, sharing `builtin`'s grammar class while keeping its symbol for ordinary variable resolution),
/// else `IDENT`.
#[inline(always)]
pub(super) fn contextual_class(a: u32) -> u8 {
    use concorde_lex::sym;
    match a {
        sym::S_REUSE => c::REUSE,
        sym::S_PIN => c::PIN,
        sym::S_K => c::BUILTIN,
        _ => c::IDENT,
    }
}

/// The class of an identifier token with symbol `a` and flags `f`: its own class for a keyword symbol, unless it is
/// raw or an older edition's identifier (`WEAK`: `IDENT`, `dyn` is `DYN_2015`); `contextual_class` for the others.
#[inline(always)]
pub(super) fn ident_class(a: u32, f: u8) -> u8 {
    if f & TokenFlags::RAW != 0 {
        c::IDENT
    } else if a >= c::IDENT as u32 {
        contextual_class(a)
    } else if f & TokenFlags::WEAK == 0 {
        a as u8
    } else if a == concorde_lex::sym::KW_DYN {
        c::DYN_2015
    } else {
        c::IDENT
    }
}

/// The character of token `i` if it is a punct that is joint to the next token, else 0.
#[inline(always)]
fn joint(t: &Tokens, i: usize) -> u32 {
    if t.kind[i] == TokenKind::Punct as u8 && t.flags[i] & TokenFlags::JOINT != 0 { t.aux[i] } else { 0 }
}

#[inline(never)]
pub(super) fn classify_punct(t: &Tokens, i: usize, n: usize) -> u8 {
    let ch = t.aux[i];
    let base = if ch < 256 { PUNCT[ch as usize] } else { c::PUNCT_OTHER };
    // Only these five characters take part in gluing.
    if !matches!(ch, 0x3A | 0x2D | 0x3D | 0x3E | 0x2E) {
        return base;
    }
    let p1 = if i >= 1 { joint(t, i - 1) } else { 0 };
    let p2 = if p1 != 0 && i >= 2 { joint(t, i - 2) } else { 0 };
    let (mut n1, mut n2) = (0, 0);
    if t.flags[i] & TokenFlags::JOINT != 0 && i + 1 < n && t.kind[i + 1] == TokenKind::Punct as u8 {
        n1 = t.aux[i + 1];
        if t.flags[i + 1] & TokenFlags::JOINT != 0 && i + 2 < n && t.kind[i + 2] == TokenKind::Punct as u8 {
            n2 = t.aux[i + 2];
        }
    }
    let mut cl = base;
    match ch as u8 {
        b':' => {
            let mut r = 0;
            let mut d = 1;
            while d <= 3 && i >= d {
                if joint(t, i - d) == b':' as u32 {
                    r += 1;
                } else {
                    break;
                }
                d += 1;
            }
            if r & 1 != 0 {
                cl = c::GLUE2;
            } else if n1 == b':' as u32 {
                cl = c::COLONCOLON;
            }
        }
        b'-' => {
            if n1 == b'>' as u32 {
                cl = c::ARROW;
            }
        }
        b'=' => {
            if p1 == b'.' as u32 && p2 == b'.' as u32 {
                cl = c::GLUE2;
            } else if n1 == b'>' as u32 {
                cl = c::FATARROW;
            }
        }
        b'>' => {
            if p1 == b'-' as u32 || p1 == b'=' as u32 {
                cl = c::GLUE2;
            }
        }
        _ => {
            // '.'
            if p1 == b'.' as u32 {
                cl = c::GLUE2;
            } else if n1 == b'.' as u32 {
                cl = if n2 == b'.' as u32 {
                    c::ELLIPSIS
                } else if n2 == b'=' as u32 {
                    c::DOTDOTEQ
                } else {
                    c::DOTDOT
                };
            }
        }
    }
    cl
}
