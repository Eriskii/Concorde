//! The flat body AST the checker reads: one pre-order node array per body (the layout of `concorde-syntax/AST.md`, with
//! expression-position macro expansions spliced in), plus the per-node facts name resolution produced.

pub use concorde_syntax::ast as k;
pub use concorde_syntax::ast::{flags_of, kind_of};

pub const NONE: u32 = u32::MAX;

/// A `field_of!` `TY_MACRO` node's member (`payload`, and the low half of `litval`) given as a tuple index, not a
/// name symbol (`prep::flatten`, `lower_ty`).
pub const FIELD_INDEX: u32 = 1 << 31;

/// Flag on `PAT_IDENT` / `PAT_FIELD` / `PAT_REF` nodes (`Body::flags`) indicating the pattern came from a macro,
/// proc-macro, or `#[derive]` expansion (so Edition 2024 RFC 3627 skips cross-edition macro expansions like `derive_where`).
pub const F_PAT_MACRO: u32 = 1 << 30;

/// `Body::fmt_reqs` trait code for a dynamic width/precision argument (must be `usize`).
pub const FMT_USIZE: u8 = u8::MAX;

/// Literal classes (`Body::lit`).
pub mod lit {
    pub const INT: u8 = 1;
    pub const FLOAT: u8 = 2;
    pub const STR: u8 = 3;
    pub const BYTESTR: u8 = 4;
    pub const CHAR: u8 = 5;
    pub const BYTE: u8 = 6;
    pub const BOOL: u8 = 7;
    pub const CSTR: u8 = 8;
}

#[derive(Clone, Default)]
pub struct Body {
    /// The owner (a `FN`/`ASSOC_FN` def).
    pub def: u32,
    /// An anonymous const of `def`'s signature (`[u8; size_of::<Self>()]`): checked as `fn() -> ret_override` with
    /// `def`'s generics instead of as `def`'s body (0 = an ordinary body).
    pub ret_override: u32,
    /// The `ARRAY_LEN` header node of such a signature const (0 for other bodies).
    pub sig_len: u32,
    pub kind: Vec<u16>,
    pub flags: Vec<u32>,
    /// Symbol, or the literal's token index for `E_LIT`/`E_TUPLE_FIELD`.
    pub payload: Vec<u32>,
    pub size: Vec<u32>,
    pub parent: Vec<u32>,
    /// Global byte range of the node in the source, `[NONE, NONE]` if it has none.
    pub span: Vec<[u32; 2]>,
    /// First token of the node (for `$crate` hygiene and literals).
    pub tok: Vec<u32>,
    /// Resolution of path-bearing nodes: `concorde_resolve::consts::res` encoding, 0 = none. `LOCAL` payloads are body node ids.
    pub res: Vec<u32>,
    /// Unresolved trailing segments of a path (type-relative part).
    pub rest: Vec<u32>,
    /// Literal class and suffix symbol (`NONE` = none) per `E_LIT`.
    pub lit: Vec<u8>,
    pub suffix: Vec<u32>,
    /// Integer literal values (saturating).
    pub litval: Vec<u64>,
    /// For a binding that repeats the name of an earlier binding of the same or-pattern: that binding.
    pub alias: Vec<u32>,
    /// The expander arena node each node was made from (`NONE` for the synthetic root, parameter list and initializer
    /// block): the key to the front's body path records (`prep::bodies`).
    pub old: Vec<u32>,
    /// For `E_FORMAT_ARGS`: nothing extra yet. Items found in the body and macros that stayed unexpanded.
    pub n_items: u32,
    pub n_unexpanded: u32,
    /// Decoded bytes of string-like literals; `litval` of those nodes is `offset << 32 | len`. Floats: `litval` is the
    /// `f64` bit pattern; chars and bytes: the value; negative integer literal patterns: the wrapped negation.
    pub lits: Vec<u8>,
    /// Traits in scope in part of the body only (block `use`s): `[first node, end node, trait]`.
    pub block_traits: Vec<[u32; 3]>,
    /// Format-argument trait requirements from `Expanded::formats` (`(e_format_args_node, arg_idx, fmt_trait_code)`
    /// where `0..=8` maps `Lang::fmt_traits` and `FMT_USIZE` requires `usize`).
    pub fmt_reqs: Vec<(u32, u16, u8)>,
    /// Paths flattening made hold placeholders for well-known defs (`prep/for_await.rs`).
    pub wk: bool,
}

impl Body {
    pub fn len(&self) -> usize {
        self.kind.len()
    }
    pub fn is_empty(&self) -> bool {
        self.kind.is_empty()
    }
    pub fn push(&mut self, kind: u16, flags: u32, payload: u32, parent: u32, span: [u32; 2]) -> u32 {
        self.tok.push(NONE);
        let n = self.kind.len() as u32;
        self.kind.push(kind);
        self.flags.push(flags);
        self.payload.push(payload);
        self.size.push(1);
        self.parent.push(parent);
        self.span.push(span);
        self.res.push(0);
        self.rest.push(0);
        self.lit.push(0);
        self.suffix.push(NONE);
        self.litval.push(0);
        self.alias.push(NONE);
        self.old.push(NONE);
        n
    }
    pub fn truncate(&mut self, len: usize) {
        self.tok.truncate(len);
        self.kind.truncate(len);
        self.flags.truncate(len);
        self.payload.truncate(len);
        self.size.truncate(len);
        self.parent.truncate(len);
        self.span.truncate(len);
        self.res.truncate(len);
        self.rest.truncate(len);
        self.lit.truncate(len);
        self.suffix.truncate(len);
        self.litval.truncate(len);
        self.alias.truncate(len);
        self.old.truncate(len);
        if !self.fmt_reqs.is_empty() {
            self.fmt_reqs.retain(|&(n, _, _)| (n as usize) < len);
        }
    }
    pub fn end(&self, n: u32) -> u32 {
        n + self.size[n as usize]
    }
    pub fn children(&self, n: u32) -> Children<'_> {
        Children { b: self, c: n + 1, end: self.end(n) }
    }
    /// The position among `fields` (a struct's or variant's field defs, in order) of the field that the field init or
    /// pattern field `n` names: by number for a numeric name (`S { 1: x, 0: y }`, `S { 0: a, .. }`; flattening sets
    /// `litval` to the number plus one), else by name (`name_of` gives a field def's name symbol).
    pub fn field_pos(&self, n: u32, fields: &[u32], name_of: impl Fn(u32) -> u32) -> Option<usize> {
        match self.litval[n as usize] {
            0 => {
                let name = self.payload[n as usize];
                fields.iter().position(|&f| name_of(f) == name)
            }
            v => Some(v as usize - 1).filter(|&i| i < fields.len()),
        }
    }
    pub fn first_of(&self, n: u32, kind: u16) -> Option<u32> {
        self.children(n).find(|&c| self.kind[c as usize] == kind)
    }
    /// Children that are not attributes.
    pub fn kids(&self, n: u32) -> Vec<u32> {
        self.children(n).filter(|&c| self.kind[c as usize] != k::ATTR).collect()
    }
    /// `kids` without allocating for up to `Kids::INLINE` children (the checker asks for them once per node and per
    /// item attempt).
    pub fn kid_list(&self, n: u32) -> Kids {
        let mut out = Kids::default();
        for c in self.children(n) {
            if self.kind[c as usize] != k::ATTR {
                out.push(c);
            }
        }
        out
    }
    /// First non-attribute child of `n` without constructing a `Kids` buffer.
    #[inline]
    pub fn first_kid(&self, n: u32) -> Option<u32> {
        self.children(n).find(|&c| self.kind[c as usize] != k::ATTR)
    }
    /// Last non-attribute child of `n` without constructing a `Kids` buffer.
    #[inline]
    pub fn last_kid(&self, n: u32) -> Option<u32> {
        let mut last = None;
        for c in self.children(n) {
            if self.kind[c as usize] != k::ATTR {
                last = Some(c);
            }
        }
        last
    }
    /// Whether `n` has at least two non-attribute children, stopping at the second.
    #[inline]
    pub fn has_two_kids(&self, n: u32) -> bool {
        let mut seen = false;
        for c in self.children(n) {
            if self.kind[c as usize] != k::ATTR {
                if seen {
                    return true;
                }
                seen = true;
            }
        }
        false
    }
    pub fn fl(&self, n: u32) -> u32 {
        self.flags[n as usize]
    }
    /// `n` with the parentheses around it peeled: the expression they hold.
    #[inline]
    pub fn unparen(&self, mut n: u32) -> u32 {
        while self.kind[n as usize] == k::E_PAREN {
            let Some(c) = self.first_kid(n) else { break };
            n = c;
        }
        n
    }
}

/// The children of a node (`Body::kid_list`): a slice, inline up to `INLINE` elements.
#[derive(Clone, Default)]
pub struct Kids {
    n: u32,
    inline: [u32; Kids::INLINE],
    more: Vec<u32>,
}

impl Kids {
    pub const INLINE: usize = 8;

    fn push(&mut self, c: u32) {
        let n = self.n as usize;
        if n < Kids::INLINE {
            self.inline[n] = c;
        } else {
            if n == Kids::INLINE {
                self.more.reserve(2 * Kids::INLINE);
                self.more.extend_from_slice(&self.inline);
            }
            self.more.push(c);
        }
        self.n += 1;
    }
}

impl std::ops::Deref for Kids {
    type Target = [u32];
    #[inline]
    fn deref(&self) -> &[u32] {
        let n = self.n as usize;
        if n <= Kids::INLINE { &self.inline[..n] } else { &self.more }
    }
}

impl<'a> IntoIterator for &'a Kids {
    type Item = &'a u32;
    type IntoIter = std::slice::Iter<'a, u32>;
    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

impl IntoIterator for Kids {
    type Item = u32;
    type IntoIter = KidsIter;
    fn into_iter(self) -> KidsIter {
        let end = self.n as usize;
        KidsIter { k: self, i: 0, end }
    }
}

/// `Kids` by value.
pub struct KidsIter {
    k: Kids,
    i: usize,
    end: usize,
}

impl Iterator for KidsIter {
    type Item = u32;
    #[inline]
    fn next(&mut self) -> Option<u32> {
        if self.i >= self.end {
            return None;
        }
        self.i += 1;
        Some(self.k[self.i - 1])
    }
    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.end - self.i, Some(self.end - self.i))
    }
}

impl DoubleEndedIterator for KidsIter {
    fn next_back(&mut self) -> Option<u32> {
        if self.i >= self.end {
            return None;
        }
        self.end -= 1;
        Some(self.k[self.end])
    }
}

impl ExactSizeIterator for KidsIter {}

pub struct Children<'a> {
    b: &'a Body,
    c: u32,
    end: u32,
}

impl Iterator for Children<'_> {
    type Item = u32;
    fn next(&mut self) -> Option<u32> {
        if self.c >= self.end {
            return None;
        }
        let c = self.c;
        self.c += self.b.size[c as usize].max(1);
        Some(c)
    }
}

#[cfg(test)]
mod tests {
    use super::{Body, NONE, k};

    #[test]
    fn kid_helpers_skip_attrs_and_match_kid_list() {
        let mut b = Body::default();
        let blk = b.push(k::E_BLOCK, 0, 0, NONE, [0, 0]);
        let a0 = b.push(k::ATTR, 0, 0, blk, [0, 0]);
        b.size[a0 as usize] = 1;
        let mut reals = Vec::new();
        for i in 0..10u32 {
            let s = b.push(k::STMT_SEMI, 0, i, blk, [0, 0]);
            b.size[s as usize] = 1;
            reals.push(s);
        }
        let a_end = b.push(k::ATTR, 0, 0, blk, [0, 0]);
        b.size[a_end as usize] = 1;
        b.size[blk as usize] = b.len() as u32 - blk;

        let kl = b.kid_list(blk);
        assert_eq!(&*kl, reals.as_slice());
        assert_eq!(b.first_kid(blk), Some(reals[0]));
        assert_eq!(b.last_kid(blk), Some(*reals.last().unwrap()));
        assert!(b.has_two_kids(blk));

        // Paren wrapping a single expr with a leading attribute.
        let p0 = b.push(k::E_PAREN, 0, 0, NONE, [0, 0]);
        let pa = b.push(k::ATTR, 0, 0, p0, [0, 0]);
        b.size[pa as usize] = 1;
        let inner = b.push(k::E_LIT, 0, 7, p0, [0, 0]);
        b.size[inner as usize] = 1;
        b.size[p0 as usize] = b.len() as u32 - p0;
        assert_eq!(b.first_kid(p0), Some(inner));
        assert_eq!(b.last_kid(p0), Some(inner));
        assert!(!b.has_two_kids(p0));
        assert_eq!(b.unparen(p0), inner);
    }
}
