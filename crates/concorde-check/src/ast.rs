//! The flat body AST the checker reads: one pre-order node array per body (the layout of `concorde-syntax/AST.md`, with
//! expression-position macro expansions spliced in), plus the per-node facts name resolution produced.

pub use concorde_syntax::ast as k;
pub use concorde_syntax::ast::{flags_of, kind_of};

pub const NONE: u32 = u32::MAX;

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
    pub fn end(&self, n: u32) -> u32 {
        n + self.size[n as usize]
    }
    pub fn children(&self, n: u32) -> Children<'_> {
        Children { b: self, c: n + 1, end: self.end(n) }
    }
    pub fn nth_child(&self, n: u32, i: usize) -> Option<u32> {
        self.children(n).nth(i)
    }
    pub fn first_of(&self, n: u32, kind: u16) -> Option<u32> {
        self.children(n).find(|&c| self.kind[c as usize] == kind)
    }
    /// Children that are not attributes.
    pub fn kids(&self, n: u32) -> Vec<u32> {
        self.children(n).filter(|&c| self.kind[c as usize] != k::ATTR).collect()
    }
    pub fn fl(&self, n: u32) -> u32 {
        self.flags[n as usize]
    }
}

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
