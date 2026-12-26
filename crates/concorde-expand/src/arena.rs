//! The AST arena as owned vectors (the layout of `crates/concorde-syntax/AST.md`), with the few queries expansion needs,
//! and the kind numbers it reads (checked against `concorde_syntax::ast` by `tests/kinds.rs` when that feature is on).

pub mod k {
    pub const FILE: u16 = 1;
    pub const MOD: u16 = 2;
    pub const ITEM_LIST: u16 = 3;
    pub const EXTERN_CRATE: u16 = 4;
    pub const USE: u16 = 5;
    pub const FN: u16 = 7;
    pub const STRUCT: u16 = 8;
    pub const UNION: u16 = 9;
    pub const ENUM: u16 = 10;
    pub const TRAIT: u16 = 11;
    pub const IMPL: u16 = 12;
    pub const TYPE_ALIAS: u16 = 13;
    pub const CONST: u16 = 14;
    pub const STATIC: u16 = 15;
    pub const EXTERN_BLOCK: u16 = 16;
    pub const MACRO_CALL: u16 = 17;
    pub const MACRO_RULES: u16 = 18;
    pub const MACRO2: u16 = 19;
    pub const ATTR: u16 = 21;
    pub const VIS_PATH: u16 = 22;
    pub const ABI: u16 = 23;
    pub const FIELDS: u16 = 27;
    pub const FIELD: u16 = 28;
    pub const VARIANT: u16 = 29;
    pub const GENERICS: u16 = 30;
    pub const LIFETIME_PARAM: u16 = 31;
    pub const TYPE_PARAM: u16 = 32;
    pub const CONST_PARAM: u16 = 33;
    pub const WHERE: u16 = 34;
    pub const PATH_SEG: u16 = 40;
    pub const TY_MACRO: u16 = 62;
    pub const TY_PAREN: u16 = 56;
    pub const PAT_TUPLE: u16 = 78;
    pub const PAT_MACRO: u16 = 85;
    pub const FN_BODY: u16 = 90;
    pub const CONST_INIT: u16 = 91;
    pub const DELIM: u16 = 95;
    pub const STMT_LET: u16 = 100;
    pub const STMT_EXPR: u16 = 101;
    pub const STMT_SEMI: u16 = 102;
    pub const STMT_MACRO: u16 = 103;
    pub const E_LIT: u16 = 110;
    pub const E_BINARY: u16 = 113;
    pub const E_ASSIGN: u16 = 114;
    pub const E_ASSIGN_OP: u16 = 115;
    pub const E_CAST: u16 = 122;
    pub const E_CALL: u16 = 116;
    pub const E_METHOD: u16 = 117;
    pub const E_TUPLE_FIELD: u16 = 119;
    pub const E_BLOCK: u16 = 126;
    pub const E_CLOSURE: u16 = 134;
    pub const E_TUPLE: u16 = 143;
    pub const E_MACRO: u16 = 147;
    pub const E_ARRAY: u16 = 144;
    pub const E_PAREN: u16 = 146;
    /// Reserved by concorde-expand for `format_args!` (children: the argument expressions; payload: index into
    /// `Expander::formats`). Not produced by the parser.
    pub const E_FORMAT_ARGS: u16 = 150;
    pub const E_FIELD_INIT: u16 = 142;
    pub const ARM: u16 = 133;
    pub const E_USE: u16 = 151;
}

/// Whether `kd` is a non-macro statement or expression kind (`STMT_LET | STMT_EXPR | STMT_SEMI` or `E_LIT..=E_USE`
/// excluding `E_MACRO`). Only attribute macros targeting a statement or expression ever insert such a node into
/// `Expander::exp_of`.
#[inline]
pub(crate) fn is_non_macro_stmt_or_expr(kd: u16) -> bool {
    matches!(kd, k::STMT_LET | k::STMT_EXPR | k::STMT_SEMI)
        || ((k::E_LIT..=k::E_USE).contains(&kd) && kd != k::E_MACRO)
}

pub const NONE: u32 = u32::MAX;
/// Flag (bit 0, before `<< 16`) that concorde-expand sets on an `E_PAREN` / `TY_PAREN` made by an invisible group (the
/// `F_INVIS` parentheses around an interpolated `expr`/`ty`): the node only groups, consumers treat it as its child.
/// The parser has no terminal class for invisible delimiters, so it cannot do this itself.
pub const F_PAREN_INVISIBLE: u32 = 1;
/// Flag of nodes that start with a leading `::`.
pub const F_GLOBAL: u32 = 1 << 15;
/// `ast::F_GEN`, which concorde-expand also sets on the `E_CLOSURE` of an `iter!` (a coroutine-closure of the `gen`
/// kind: its parameters are moved into its body's `gen` block; `builtins/iter.rs`). The parser sets it on `gen`
/// blocks and items only.
pub const F_GEN: u32 = 1 << 9;

#[derive(Default, Clone)]
pub struct Arena {
    pub head: Vec<u32>,
    pub parent: Vec<u32>,
    pub size: Vec<u32>,
    pub tok_lo: Vec<u32>,
    pub tok_hi: Vec<u32>,
    pub payload: Vec<u32>,
}

impl Arena {
    #[inline]
    pub fn len(&self) -> usize {
        self.head.len()
    }
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.head.is_empty()
    }
    #[inline]
    pub fn kind(&self, i: usize) -> u16 {
        (self.head[i] & 0xFFFF) as u16
    }
    #[inline]
    pub fn flags(&self, i: usize) -> u32 {
        self.head[i] >> 16
    }
    #[inline]
    pub fn end(&self, i: usize) -> usize {
        i + self.size[i] as usize
    }
    #[inline]
    pub fn children(&self, i: usize) -> Children<'_> {
        Children { a: self, c: i + 1, end: self.end(i).min(self.len()) }
    }
    /// Only synthetic interpolated-expression groups (`F_PAREN_INVISIBLE`) transmit statement position.
    #[inline]
    pub(crate) fn invisible_expr(&self, i: usize) -> bool {
        self.kind(i) == k::E_PAREN && self.flags(i) & F_PAREN_INVISIBLE != 0
    }
    /// Parser turns direct `m!();`/`m!{}` into `STMT_MACRO`. Two statement `E_MACRO` forms need the same
    /// statement-list entry & splice rule:
    /// - `$e;` (`STMT_SEMI`) where `$e` itself is a macro call through synthetic invisible groups;
    /// - bare `m!()` (`STMT_EXPR`) ending an expanded statement list (appended outside its parent's original subtree,
    ///   not a normal block tail expression).
    #[inline]
    pub fn statement_macro(&self, mut i: usize) -> Option<usize> {
        let semi = match self.kind(i) {
            k::STMT_SEMI => true,
            k::STMT_EXPR if self.parent[i] != NONE && i >= self.end(self.parent[i] as usize) => false,
            _ => return None,
        };
        loop {
            i = self.children(i).find(|&c| self.kind(c) != k::ATTR)?;
            if !semi || !self.invisible_expr(i) {
                return (self.kind(i) == k::E_MACRO).then_some(i);
            }
        }
    }
    /// Does the node's payload hold a token index (rebased when a segment is merged)?
    #[inline(always)]
    pub fn payload_is_token_of(head: u32, payload: u32) -> bool {
        let kd = head & 0xFFFF;
        let is_lit_tup_abi = (kd == k::E_LIT as u32) | (kd == k::E_TUPLE_FIELD as u32) | (kd == k::ABI as u32);
        let is_fi = (kd == k::E_FIELD_INIT as u32) & ((head & (2 << 16)) != 0);
        (is_lit_tup_abi & (payload != NONE)) | is_fi
    }
    /// Appends `seg` (parsed from a token slice that starts at global token `tok_base`) and returns the index of
    /// its first node. Roots get `root_parent`.
    pub fn append(&mut self, seg: Seg<'_>, tok_base: u32, root_parent: u32) -> usize {
        let base = self.len() as u32;
        let n = seg.len();
        self.head.extend_from_slice(seg.head);
        self.size.extend_from_slice(seg.size);
        self.parent.reserve(n);
        self.parent.extend(seg.parent.iter().map(|&p| if p == NONE { root_parent } else { p.wrapping_add(base) }));
        self.tok_lo.reserve(n);
        self.tok_lo.extend(seg.tok_lo.iter().map(|&t| t.wrapping_add(tok_base)));
        self.tok_hi.reserve(n);
        self.tok_hi.extend(seg.tok_hi.iter().map(|&t| t.wrapping_add(tok_base)));
        if tok_base == 0 {
            self.payload.extend_from_slice(seg.payload);
        } else {
            self.payload.reserve(n);
            self.payload.extend(
                seg.head
                    .iter()
                    .zip(seg.payload)
                    .map(|(&h, &pl)| if Arena::payload_is_token_of(h, pl) { pl.wrapping_add(tok_base) } else { pl }),
            );
        }
        base as usize
    }

    /// The columns, borrowed.
    pub fn seg(&self) -> Seg<'_> {
        Seg {
            head: &self.head,
            parent: &self.parent,
            size: &self.size,
            tok_lo: &self.tok_lo,
            tok_hi: &self.tok_hi,
            payload: &self.payload,
        }
    }
}

/// The six columns of a run of nodes, borrowed from wherever they are (an `Arena`, a parser's own buffers).
#[derive(Clone, Copy)]
pub struct Seg<'a> {
    pub head: &'a [u32],
    pub parent: &'a [u32],
    pub size: &'a [u32],
    pub tok_lo: &'a [u32],
    pub tok_hi: &'a [u32],
    pub payload: &'a [u32],
}

impl Seg<'_> {
    pub fn len(&self) -> usize {
        self.head.len()
    }

    pub fn is_empty(&self) -> bool {
        self.head.is_empty()
    }

    /// A copy as an `Arena`.
    pub fn to_arena(&self) -> Arena {
        Arena {
            head: self.head.to_vec(),
            parent: self.parent.to_vec(),
            size: self.size.to_vec(),
            tok_lo: self.tok_lo.to_vec(),
            tok_hi: self.tok_hi.to_vec(),
            payload: self.payload.to_vec(),
        }
    }
}

pub struct Children<'a> {
    a: &'a Arena,
    c: usize,
    end: usize,
}

impl Iterator for Children<'_> {
    type Item = usize;
    #[inline]
    fn next(&mut self) -> Option<usize> {
        if self.c >= self.end {
            return None;
        }
        let c = self.c;
        self.c += (self.a.size[c] as usize).max(1);
        Some(c)
    }
}
