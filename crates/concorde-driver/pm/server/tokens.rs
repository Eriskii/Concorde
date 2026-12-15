//! The server's token streams, as rustc keeps them (`rustc_ast::tokenstream`): operators glued (`::`, `=>`, `..=`), a
//! spacing per token (`Alone`, `Joint`, `JointHidden`: the source had no space after it), doc comments as comments,
//! lifetimes as one token, groups with their delimiter spans. The proc-macro API splits and joins them as rustc's
//! `proc_macro_server` does (`push_tree`, `push_internal`; `stream.rs` for the client's view).
//!
//! A token is `Copy`: its text lives in the expansion's text arena (`Txt`), an operator inline (`Op`), so copying a
//! stream allocates nothing per token (the host's code allocates about 25x slower than `malloc` itself).

use std::rc::Rc;

/// A span: byte range in the compiler's sources (global offsets), syntax context, file (`u32::MAX`: none).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Sp {
    pub lo: u32,
    pub hi: u32,
    pub ctx: u32,
    pub file: u32,
}

impl Sp {
    /// The span from `self`'s start to `b`'s end (rustc's `Span::to`, within one file).
    pub fn to(self, b: Sp) -> Sp {
        if self.file != b.file {
            return self;
        }
        Sp { lo: self.lo.min(b.lo), hi: self.hi.max(b.hi), ctx: self.ctx, file: self.file }
    }
}

pub const ALONE: u8 = 0;
pub const JOINT: u8 = 1;
pub const JOINT_HIDDEN: u8 = 2;

/// Delimiters as the bridge numbers them.
pub const PAREN: u8 = 0;
pub const BRACE: u8 = 1;
pub const BRACKET: u8 = 2;
pub const NO_DELIM: u8 = 3;

/// `bridge::LitKind` tags (the raw ones carry a hash count).
pub mod lit {
    pub const BYTE: u8 = 0;
    pub const CHAR: u8 = 1;
    pub const INTEGER: u8 = 2;
    pub const FLOAT: u8 = 3;
    pub const STR: u8 = 4;
    pub const STR_RAW: u8 = 5;
    pub const BYTE_STR: u8 = 6;
    pub const BYTE_STR_RAW: u8 = 7;
    pub const C_STR: u8 = 8;
    pub const C_STR_RAW: u8 = 9;
    pub const ERR: u8 = 10;

    pub fn is_raw(k: u8) -> bool {
        k == STR_RAW || k == BYTE_STR_RAW || k == C_STR_RAW
    }
}

unsafe extern "C" {
    fn malloc(n: usize) -> *mut u8;
    fn free(p: *mut u8);
}

/// The expansion's text: chunks that never move (a `Txt` points into one), up to `MAX_WARM_CHUNKS` (`1 MiB`) kept
/// warm across expansions and reused via `chunk_idx`, and texts too long for a chunk in allocations of their own.
struct Text {
    at: usize,
    left: usize,
    chunk_idx: usize,
    chunks: Vec<usize>,
    big: Vec<usize>,
}

const CHUNK: usize = 64 << 10;
const MAX_WARM_CHUNKS: usize = 16;

static mut TEXT: Text = Text { at: 0, left: 0, chunk_idx: 0, chunks: Vec::new(), big: Vec::new() };

/// The text arena (the server runs on one thread: the bridge's clients run on the thread that calls them).
fn text() -> &'static mut Text {
    // SAFETY: one thread, and the callers keep no reference across calls.
    unsafe { &mut *std::ptr::addr_of_mut!(TEXT) }
}

fn alloc(n: usize) -> usize {
    // SAFETY: a fresh allocation, freed by `reset_text`.
    let p = unsafe { malloc(n) } as usize;
    if p == 0 {
        panic!("proc-macro server: out of memory");
    }
    p
}

/// Frees the text of the last expansion (no stream outlives it), keeping up to `MAX_WARM_CHUNKS` (`1 MiB`) warm.
pub fn reset_text() {
    let t = text();
    let keep = MAX_WARM_CHUNKS.min(t.chunks.len());
    for p in t.big.drain(..).chain(t.chunks.drain(keep..)) {
        // SAFETY: allocations of `alloc` that no `Txt` uses any more.
        unsafe { free(p as *mut u8) };
    }
    if let Some(&p) = t.chunks.first() {
        t.at = p;
        t.left = CHUNK;
        t.chunk_idx = 1;
    } else {
        t.at = 0;
        t.left = 0;
        t.chunk_idx = 0;
    }
}

/// A token's text: `n` bytes of UTF-8 at address `p`, in the text arena or a constant's.
#[derive(Clone, Copy)]
pub struct Txt {
    p: usize,
    n: usize,
}

impl Txt {
    /// `s` copied into the text arena.
    pub fn new(s: &str) -> Txt {
        let n = s.len();
        if n == 0 {
            return Txt::of("");
        }
        let t = text();
        let a = if n > CHUNK / 4 {
            let p = alloc(n);
            t.big.push(p);
            p
        } else {
            if t.left < n {
                let p = if t.chunk_idx < t.chunks.len() {
                    let p = t.chunks[t.chunk_idx];
                    t.chunk_idx += 1;
                    p
                } else {
                    let p = alloc(CHUNK);
                    t.chunks.push(p);
                    t.chunk_idx = t.chunks.len();
                    p
                };
                t.at = p;
                t.left = CHUNK;
            }
            let a = t.at;
            t.at += n;
            t.left -= n;
            a
        };
        super::wire::copy(s.as_ptr() as usize, a, n);
        Txt { p: a, n }
    }

    /// A constant's text, not copied.
    pub fn of(s: &'static str) -> Txt {
        Txt { p: s.as_ptr() as usize, n: s.len() }
    }

    pub fn as_str(&self) -> &str {
        // SAFETY: `n` bytes of UTF-8 at `p`, alive for the expansion (`new`, `of`).
        unsafe { std::str::from_utf8_unchecked(&*std::ptr::slice_from_raw_parts(self.p as *const u8, self.n)) }
    }

    /// The text without its first byte (an ASCII `-`).
    pub fn tail(&self) -> Txt {
        Txt { p: self.p + 1, n: self.n - 1 }
    }

    /// The first byte, if any.
    pub fn first(&self) -> Option<u8> {
        // SAFETY: as `as_str`.
        (self.n > 0).then(|| unsafe { *(self.p as *const u8) })
    }
}

impl std::ops::Deref for Txt {
    type Target = str;
    fn deref(&self) -> &str {
        self.as_str()
    }
}

impl std::fmt::Display for Txt {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::fmt::Debug for Txt {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:?}", self.as_str())
    }
}

/// An operator, at most three characters (`..=`, `<<=`), inline.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Op {
    b: [u8; 3],
    n: u8,
}

impl Op {
    pub fn ch(c: u8) -> Op {
        Op { b: [c, 0, 0], n: 1 }
    }

    pub fn new(s: &[u8]) -> Op {
        let n = s.len();
        if n == 0 || n > 3 {
            panic!("proc-macro server: an operator of {n} characters");
        }
        let mut b = [0u8; 3];
        for (i, &c) in s.iter().enumerate() {
            b[i] = c;
        }
        Op { b, n: n as u8 }
    }

    pub fn len(&self) -> usize {
        self.n as usize
    }

    /// The `i`th character.
    pub fn at(&self, i: usize) -> u8 {
        self.b[i]
    }

    pub fn as_str(&self) -> &str {
        // SAFETY: `n` ASCII bytes.
        unsafe { std::str::from_utf8_unchecked(&*std::ptr::slice_from_raw_parts(self.b.as_ptr(), self.n as usize)) }
    }

    /// Whether this is the one-character operator `c`.
    pub fn is(&self, c: u8) -> bool {
        self.n == 1 && self.b[0] == c
    }
}

#[derive(Clone, Copy, Debug)]
pub enum Tok {
    Ident {
        sym: Txt,
        raw: bool,
    },
    /// The name without its quote.
    Lifetime {
        name: Txt,
        raw: bool,
    },
    Lit {
        kind: u8,
        hashes: u8,
        sym: Txt,
        suffix: Option<Txt>,
    },
    /// Punctuation, glued as rustc's lexer glues it.
    Op(Op),
    Doc {
        inner: bool,
        block: bool,
        text: Txt,
    },
}

#[derive(Clone, Debug)]
pub enum Tree {
    Token(Tok, u8, Sp),
    Group { delim: u8, open: Sp, close: Sp, open_spacing: u8, close_spacing: u8, stream: Ts },
}

pub type Ts = Rc<Vec<Tree>>;

const MAX_POOLED_TS: usize = 1024;
const MAX_POOLED_TS_CAP: usize = 512;

struct TsPool {
    free: Vec<Ts>,
}

static mut TS_POOL: TsPool = TsPool { free: Vec::new() };

fn ts_pool() -> &'static mut TsPool {
    // SAFETY: one thread, and callers keep no reference across calls.
    unsafe { &mut *std::ptr::addr_of_mut!(TS_POOL) }
}

/// Allocates an empty `Ts` with at least `cap` capacity, reusing a pooled `Rc<Vec<Tree>>` when available.
pub fn alloc_ts(cap: usize) -> Ts {
    let pool = ts_pool();
    if let Some(mut ts) = pool.free.pop() {
        if cap > 0 {
            if let Some(v) = Rc::get_mut(&mut ts) {
                v.reserve(cap);
            }
        }
        return ts;
    }
    Rc::new(if cap > 0 { Vec::with_capacity(cap) } else { Vec::new() })
}

/// Returns `ts` to the pool when uniquely owned (`strong_count == 1`) and `capacity <= 512`, reusing both the `RcBox`
/// and its `Vec<Tree>` capacity with zero `malloc`/`free`.
pub fn recycle_ts(mut ts: Ts) {
    if Rc::strong_count(&ts) == 1 && ts.capacity() <= MAX_POOLED_TS_CAP {
        if let Some(v) = Rc::get_mut(&mut ts) {
            v.clear();
            let pool = ts_pool();
            if pool.free.len() < MAX_POOLED_TS {
                pool.free.push(ts);
            }
        }
    }
}

pub fn empty() -> Ts {
    alloc_ts(0)
}

/// rustc's `Token::glue`: the token `a` followed jointly by `b` forms, if any.
pub fn glue(a: &Tok, b: &Tok) -> Option<Tok> {
    match (a, b) {
        (Tok::Op(x), Tok::Op(y)) => glue_ops(x, y).map(Tok::Op),
        (Tok::Op(x), Tok::Ident { sym, raw }) if x.is(b'\'') => Some(Tok::Lifetime { name: *sym, raw: *raw }),
        _ => None,
    }
}

/// The operators rustc's `glue` joins: two one-character ones into `==`, `=>`, `<=`, `<<`, `>=`, `>>`, `!=`, `+=`,
/// `-=`, `->`, `*=`, `/=`, `%=`, `^=`, `&=`, `&&`, `|=`, `||`, `..`, `::`; and `<` `<=`, `>` `>=`, `<<` `=`, `>>` `=`,
/// `..` `.`, `..` `=` into three-character ones.
fn glue_ops(x: &Op, y: &Op) -> Option<Op> {
    let (a, b) = (x.at(0), y.at(0));
    if x.len() == 1 && y.len() == 1 {
        let ok = match b {
            b'=' => matches!(a, b'=' | b'<' | b'>' | b'!' | b'+' | b'-' | b'*' | b'/' | b'%' | b'^' | b'&' | b'|'),
            b'>' => a == b'=' || a == b'-' || a == b'>',
            b'<' => a == b'<',
            b'&' => a == b'&',
            b'|' => a == b'|',
            b'.' => a == b'.',
            b':' => a == b':',
            _ => false,
        };
        return ok.then(|| Op { b: [a, b, 0], n: 2 });
    }
    let ok = if x.len() == 1 && y.len() == 2 {
        (a == b'<' || a == b'>') && y.at(0) == a && y.at(1) == b'='
    } else if x.len() == 2 && y.len() == 1 {
        let (a1, b1) = (a, x.at(1));
        ((a1 == b'<' || a1 == b'>') && b1 == a1 && b == b'=') || (a1 == b'.' && b1 == b'.' && (b == b'.' || b == b'='))
    } else {
        false
    };
    if !ok {
        return None;
    }
    let v = if x.len() == 1 { [a, y.at(0), y.at(1)] } else { [a, x.at(1), b] };
    Some(Op { b: v, n: 3 })
}

/// Whether `v`'s last tree and `first` form a glued token; if so, glues them in place on `v` and returns `true`.
fn try_glue_last(v: &mut Vec<Tree>, first: &Tree) -> bool {
    let n = v.len();
    if n > 0 {
        if let Tree::Token(tok, spacing, span) = first {
            // The last tree, by address (`Vec::last` is a chain of calls in the host's code).
            // SAFETY: `n - 1` is in `v`, which nothing else borrows.
            let last =
                unsafe { &mut *((v.as_mut_ptr() as usize + (n - 1) * std::mem::size_of::<Tree>()) as *mut Tree) };
            if let Tree::Token(l, sp, lspan) = last {
                if *sp == JOINT || *sp == JOINT_HIDDEN {
                    if let Some(g) = glue(l, tok) {
                        *last = Tree::Token(g, *spacing, lspan.to(*span));
                        return true;
                    }
                }
            }
        }
    }
    false
}

/// `TokenStream::push_tree`: a token after a joint one is glued to it when the two form one.
pub fn push_tree(v: &mut Vec<Tree>, t: Tree) {
    if !try_glue_last(v, &t) {
        v.push(t);
    }
}

/// `TokenStream::push_stream`.
pub fn push_stream(v: &mut Vec<Tree>, s: &Ts) {
    if s.is_empty() {
        return;
    }
    if try_glue_last(v, &s[0]) {
        v.extend_from_slice(&s[1..]);
    } else {
        v.extend_from_slice(s);
    }
}

/// `TokenStream::push_stream` of a stream nothing else may hold: its trees bulk-moved via `append` /
/// `copy_nonoverlapping` (zero element-by-element `Drain`), and its empty `Rc<Vec<Tree>>` returned to the pool.
pub fn push_owned(v: &mut Vec<Tree>, mut s: Ts) {
    if s.is_empty() {
        recycle_ts(s);
        return;
    }
    if let Some(sv) = Rc::get_mut(&mut s) {
        if try_glue_last(v, &sv[0]) {
            let rest = sv.len() - 1;
            if rest > 0 {
                v.reserve(rest);
                let dst_len = v.len();
                // SAFETY: `sv[0]` matched `Tree::Token` (all fields `Copy`, no `Drop` glue), and `sv[1..]` are
                // valid initialized `Tree`s moved into `v[dst_len..]` before setting `sv.len = 0`.
                unsafe {
                    std::ptr::copy_nonoverlapping(sv.as_ptr().add(1), v.as_mut_ptr().add(dst_len), rest);
                    v.set_len(dst_len + rest);
                    sv.set_len(0);
                }
            } else {
                sv.clear();
            }
        } else {
            v.append(sv);
        }
        recycle_ts(s);
    } else {
        push_stream(v, &s);
    }
}

/// A client tree, as decoded from the bridge (its stream already a server stream).
pub enum Client {
    Group { delim: u8, stream: Option<Ts>, open: Sp, close: Sp },
    Punct { ch: u8, joint: bool, span: Sp },
    Ident { sym: Txt, raw: bool, span: Sp },
    Lit { kind: u8, hashes: u8, sym: Txt, suffix: Option<Txt>, span: Sp },
}

/// rustc's `ToInternal` for a client tree, pushed onto `v` (`push_tree`): a negative number is `-` and the number.
pub fn push_internal(v: &mut Vec<Tree>, t: Client) {
    let t = match t {
        Client::Punct { ch, joint, span } => Tree::Token(Tok::Op(Op::ch(ch)), if joint { JOINT } else { ALONE }, span),
        Client::Group { delim, stream, open, close } => Tree::Group {
            delim,
            open,
            close,
            open_spacing: ALONE,
            close_spacing: ALONE,
            stream: stream.unwrap_or_else(empty),
        },
        Client::Ident { sym, raw, span } => Tree::Token(Tok::Ident { sym, raw }, ALONE, span),
        Client::Lit { kind, hashes, sym, suffix, span } => {
            if (kind == lit::INTEGER || kind == lit::FLOAT) && sym.first() == Some(b'-') {
                let n = Tok::Lit { kind, hashes, sym: sym.tail(), suffix };
                push_tree(v, Tree::Token(Tok::Op(Op::ch(b'-')), JOINT_HIDDEN, span));
                Tree::Token(n, ALONE, span)
            } else {
                Tree::Token(Tok::Lit { kind, hashes, sym, suffix }, ALONE, span)
            }
        }
    };
    push_tree(v, t);
}

/// How many client trees `put_client_trees` makes of a stream (rustc's `FromInternal`).
pub fn client_count(ts: &[Tree]) -> usize {
    let mut n = 0;
    for t in ts {
        n += match t {
            Tree::Token(Tok::Op(o), ..) => o.len(),
            Tree::Token(Tok::Lifetime { .. }, ..) => 2,
            Tree::Token(Tok::Doc { inner, .. }, ..) => 2 + *inner as usize,
            _ => 1,
        };
    }
    n
}
