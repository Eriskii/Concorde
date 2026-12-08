//! Zero-allocation functional iterator pipeline desugaring (Section 6B):
//! `.iter()`/`.iter_mut()`/`.chars()`/`.bytes()`/`BTreeMap`/`BTreeSet`/ranges with `.zip()`,
//! `.chain()`, `.flat_map()`, `.flatten()`, `.map()`, `.filter()`, `.enumerate()`, `.take()`,
//! `.skip()`, `.rev()`, `.copied()`, `.collect()`, `.fold()`, `.sum()`, `.find()`, `.any()`, `.all()`,
//! plus in-place `Vec::retain`.

mod cmp_ext;
mod consumers;
mod gen_iter;
mod lower;
mod lower_ext;
mod lower_helpers;
mod parse;
mod walk;

use super::pretok::{PreTok, PreTokKind, lex_pre_tokens};

pub(crate) use lower::{emit_vec_drain_call, pat_as_str_toks};
pub(crate) use lower_helpers::{emit_closure_eval_block, emit_iter_pat_bind, is_simple_lvalue_toks};
pub(crate) use parse::{parse_iter_closure, parse_opt_turbofish};
pub(crate) use walk::desugar_iterator_chains;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum IterBaseKind {
    Range,
    Iter,
    IterMut,
    Bytes,
    Chars,
    CharIndices,
    Lines,
    SplitWhitespace,
    Split,
    RSplit,
    SplitN,
    RSplitN,
    MatchIndices,
    SliceSplit,
    SliceRSplit,
    SliceSplitInclusive,
    SliceChunkBy,
    SliceSplitN,
    SliceRSplitN,
    Drain,
    StrDrain,
    VecSplice,
    Windows,
    Chunks,
    ChunksMut,
    ChunksExact,
    ChunksExactMut,
    RChunks,
    RChunksExact,
    BTreeMapIter,
    BTreeMapKeys,
    BTreeMapValues,
    BTreeMapIntoKeys,
    BTreeMapIntoValues,
    BTreeSetIter,
    HashMapIter,
    HashMapKeys,
    HashMapValues,
    HashMapIntoKeys,
    HashMapIntoValues,
    HashSetIter,
    HashSetUnion,
    HashSetIntersection,
    HashSetDifference,
    HashSetSymDiff,
    BTreeSetUnion,
    BTreeSetIntersection,
    BTreeSetDifference,
    BTreeSetSymDiff,
    VecDequeIter,
    Once,
    Repeat,
    RepeatN,
    Empty,
    Successors,
    FromFn,
    SplitTerminator,
    RSplitTerminator,
    StrSplitInclusive,
    SplitAsciiWhitespace,
}

impl IterBaseKind {
    pub(super) fn is_ref_item(self) -> bool {
        matches!(
            self,
            IterBaseKind::Iter
                | IterBaseKind::IterMut
                | IterBaseKind::BTreeMapKeys
                | IterBaseKind::BTreeMapValues
                | IterBaseKind::BTreeSetIter
                | IterBaseKind::HashMapKeys
                | IterBaseKind::HashMapValues
                | IterBaseKind::HashSetIter
                | IterBaseKind::HashSetUnion
                | IterBaseKind::HashSetIntersection
                | IterBaseKind::HashSetDifference
                | IterBaseKind::HashSetSymDiff
                | IterBaseKind::BTreeSetUnion
                | IterBaseKind::BTreeSetIntersection
                | IterBaseKind::BTreeSetDifference
                | IterBaseKind::BTreeSetSymDiff
                | IterBaseKind::VecDequeIter
        )
    }
    pub(super) fn is_btree_kind(self) -> bool {
        matches!(
            self,
            IterBaseKind::BTreeMapIter
                | IterBaseKind::BTreeMapKeys
                | IterBaseKind::BTreeMapValues
                | IterBaseKind::BTreeMapIntoKeys
                | IterBaseKind::BTreeMapIntoValues
                | IterBaseKind::BTreeSetIter
        )
    }
    pub(super) fn is_desugared_src(self) -> bool {
        self.is_btree_kind()
            || matches!(
                self,
                IterBaseKind::CharIndices
                    | IterBaseKind::RSplit
                    | IterBaseKind::SplitN
                    | IterBaseKind::RSplitN
                    | IterBaseKind::MatchIndices
                    | IterBaseKind::SliceSplit
                    | IterBaseKind::SliceRSplit
                    | IterBaseKind::SliceSplitInclusive
                    | IterBaseKind::SliceChunkBy
                    | IterBaseKind::SliceSplitN
                    | IterBaseKind::SliceRSplitN
                    | IterBaseKind::Drain
                    | IterBaseKind::StrDrain
                    | IterBaseKind::VecSplice
                    | IterBaseKind::RChunks
                    | IterBaseKind::RChunksExact
                    | IterBaseKind::HashMapIter
                    | IterBaseKind::HashMapKeys
                    | IterBaseKind::HashMapValues
                    | IterBaseKind::HashMapIntoKeys
                    | IterBaseKind::HashMapIntoValues
                    | IterBaseKind::HashSetIter
                    | IterBaseKind::HashSetUnion
                    | IterBaseKind::HashSetIntersection
                    | IterBaseKind::HashSetDifference
                    | IterBaseKind::HashSetSymDiff
                    | IterBaseKind::BTreeSetUnion
                    | IterBaseKind::BTreeSetIntersection
                    | IterBaseKind::BTreeSetDifference
                    | IterBaseKind::BTreeSetSymDiff
                    | IterBaseKind::VecDequeIter
                    | IterBaseKind::Once
                    | IterBaseKind::Repeat
                    | IterBaseKind::RepeatN
                    | IterBaseKind::Empty
                    | IterBaseKind::Successors
                    | IterBaseKind::FromFn
                    | IterBaseKind::SplitTerminator
                    | IterBaseKind::RSplitTerminator
                    | IterBaseKind::StrSplitInclusive
                    | IterBaseKind::SplitAsciiWhitespace
            )
    }
    pub(super) fn supports_native_rev(self) -> bool {
        matches!(
            self,
            IterBaseKind::Range
                | IterBaseKind::Iter
                | IterBaseKind::IterMut
                | IterBaseKind::Drain
                | IterBaseKind::StrDrain
                | IterBaseKind::VecSplice
                | IterBaseKind::Bytes
                | IterBaseKind::Chars
                | IterBaseKind::CharIndices
                | IterBaseKind::BTreeMapIter
                | IterBaseKind::BTreeMapKeys
                | IterBaseKind::BTreeMapValues
                | IterBaseKind::BTreeMapIntoKeys
                | IterBaseKind::BTreeMapIntoValues
                | IterBaseKind::BTreeSetIter
                | IterBaseKind::VecDequeIter
                | IterBaseKind::RepeatN
        )
    }
    pub(super) fn default_elem_ty(self) -> &'static str {
        match self {
            IterBaseKind::Bytes => "u8",
            IterBaseKind::Chars | IterBaseKind::CharIndices | IterBaseKind::StrDrain => "char",
            IterBaseKind::Lines
            | IterBaseKind::SplitWhitespace
            | IterBaseKind::Split
            | IterBaseKind::RSplit
            | IterBaseKind::SplitN
            | IterBaseKind::RSplitN
            | IterBaseKind::SplitTerminator
            | IterBaseKind::RSplitTerminator
            | IterBaseKind::StrSplitInclusive
            | IterBaseKind::SplitAsciiWhitespace
            | IterBaseKind::MatchIndices => "&str",
            IterBaseKind::RChunks
            | IterBaseKind::RChunksExact
            | IterBaseKind::SliceSplit
            | IterBaseKind::SliceRSplit
            | IterBaseKind::SliceSplitInclusive
            | IterBaseKind::SliceChunkBy
            | IterBaseKind::SliceSplitN
            | IterBaseKind::SliceRSplitN => "&[i64]",
            _ => "i64",
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct IterClosure {
    pub(crate) params: Vec<Vec<PreTok>>,
    pub(crate) body: Vec<PreTok>,
}

#[derive(Clone, Debug)]
pub(crate) enum IterAdapter {
    Copied,
    Enumerate,
    Skip(Vec<PreTok>),
    Take(Vec<PreTok>),
    TakeWhile(IterClosure),
    SkipWhile(IterClosure),
    Inspect(IterClosure),
    Scan(Vec<PreTok>, IterClosure),
    StepBy(Vec<PreTok>),
    Filter(IterClosure),
    Map(IterClosure),
    FilterMap(IterClosure),
    MapWhile(IterClosure),
    FlatMap(IterClosure),
    Flatten,
}

#[derive(Clone, Debug)]
pub(crate) enum IterConsumer {
    Sum(Option<Vec<PreTok>>),
    Product(Option<Vec<PreTok>>),
    Count,
    Any(IterClosure),
    All(IterClosure),
    Position(IterClosure),
    RPosition(IterClosure),
    Find(IterClosure),
    RFind(IterClosure),
    FindMap(IterClosure),
    Fold(Vec<PreTok>, IterClosure),
    TryFold(Vec<PreTok>, IterClosure),
    TryForEach(IterClosure),
    Reduce(IterClosure),
    ForEach(IterClosure),
    Collect(Option<Vec<PreTok>>),
    Partition(Option<Vec<PreTok>>, IterClosure),
    Unzip(Option<Vec<PreTok>>),
    Min,
    Max,
    MinBy(IterClosure),
    MaxBy(IterClosure),
    MinByKey(IterClosure),
    MaxByKey(IterClosure),
    Nth(Vec<PreTok>),
    Last,
    IterCmp(cmp_ext::IterCmpKind, Vec<PreTok>),
}

#[derive(Clone, Debug)]
pub(crate) struct SimpleIterSrc {
    pub(super) source_toks: Vec<PreTok>,
    pub(super) kind: IterBaseKind,
    pub(super) recv_toks: Vec<PreTok>,
    pub(super) is_rev: bool,
    pub(super) is_copied: bool,
    pub(super) range_parts: Option<(Vec<PreTok>, Vec<PreTok>, bool)>,
    pub(super) extra_arg: Option<Vec<PreTok>>,
}

impl SimpleIterSrc {
    pub(super) fn supports_zip(&self) -> bool {
        match self.kind {
            IterBaseKind::Iter
            | IterBaseKind::IterMut
            | IterBaseKind::Bytes
            | IterBaseKind::Range
            | IterBaseKind::BTreeMapKeys
            | IterBaseKind::BTreeMapValues
            | IterBaseKind::BTreeMapIntoKeys
            | IterBaseKind::BTreeMapIntoValues
            | IterBaseKind::BTreeSetIter
            | IterBaseKind::VecDequeIter
            | IterBaseKind::Repeat
            | IterBaseKind::RepeatN => true,
            IterBaseKind::Chars => !self.is_rev,
            _ => false,
        }
    }

    pub(super) fn effective_is_ref(&self) -> bool {
        self.kind.is_ref_item() && !self.is_copied
    }

    pub(super) fn default_item_ty_toks(&self) -> Vec<PreTok> {
        if let Some(gt) = gen_iter::gen_default_elem_ty(self) {
            return gt;
        }
        let base = self.kind.default_elem_ty();
        if self.effective_is_ref() {
            lex_pre_tokens(&format!("&{}", base)).unwrap()
        } else {
            lex_pre_tokens(base).unwrap()
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) enum IterDriver {
    Single(SimpleIterSrc),
    Chain(Vec<SimpleIterSrc>),
    Zip(SimpleIterSrc, SimpleIterSrc),
    Cycled(Box<IterDriver>),
}

impl IterDriver {
    pub(super) fn base_kind(&self) -> IterBaseKind {
        match self {
            IterDriver::Single(s) => s.kind,
            IterDriver::Chain(v) => v[0].kind,
            IterDriver::Zip(a, _) => a.kind,
            IterDriver::Cycled(inner) => inner.base_kind(),
        }
    }
    pub(super) fn first_src(&self) -> Option<&SimpleIterSrc> {
        match self {
            IterDriver::Single(s) => Some(s),
            IterDriver::Chain(v) => v.first(),
            IterDriver::Zip(a, _) => Some(a),
            IterDriver::Cycled(inner) => inner.first_src(),
        }
    }
    pub(super) fn supports_cycle(&self) -> bool {
        match self {
            IterDriver::Single(s) => matches!(
                s.kind,
                IterBaseKind::Range
                    | IterBaseKind::Iter
                    | IterBaseKind::Bytes
                    | IterBaseKind::Chars
                    | IterBaseKind::BTreeMapIter
                    | IterBaseKind::BTreeMapKeys
                    | IterBaseKind::BTreeMapValues
                    | IterBaseKind::BTreeSetIter
                    | IterBaseKind::HashMapIter
                    | IterBaseKind::HashMapKeys
                    | IterBaseKind::HashMapValues
                    | IterBaseKind::HashSetIter
                    | IterBaseKind::VecDequeIter
                    | IterBaseKind::Once
                    | IterBaseKind::RepeatN
                    | IterBaseKind::Empty
            ),
            IterDriver::Chain(v) => v.iter().all(|s| IterDriver::Single(s.clone()).supports_cycle()),
            IterDriver::Zip(_, _) | IterDriver::Cycled(_) => false,
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) enum IterVal {
    Var(String, bool),
    Pair(Box<IterVal>, Box<IterVal>),
}

impl IterVal {
    pub(super) fn is_ref(&self) -> bool {
        match self {
            IterVal::Var(_, r) => *r,
            IterVal::Pair(_, _) => false,
        }
    }

    pub(super) fn var_name(&self) -> Option<&str> {
        match self {
            IterVal::Var(s, _) => Some(s.as_str()),
            IterVal::Pair(_, _) => None,
        }
    }

    pub(super) fn materialize_expr(&self) -> Vec<PreTok> {
        match self {
            IterVal::Var(name, _) => vec![PreTok::ident(name)],
            IterVal::Pair(a, b) => {
                let mut out = Vec::new();
                out.push(PreTok::synth(PreTokKind::LParen, "("));
                out.extend(a.materialize_expr());
                out.push(PreTok::punct(","));
                out.extend(b.materialize_expr());
                out.push(PreTok::synth(PreTokKind::RParen, ")"));
                out
            }
        }
    }

    pub(super) fn default_ty_toks(&self, driver: &IterDriver, was_mapped: bool) -> Vec<PreTok> {
        if was_mapped {
            return match self {
                IterVal::Var(_, is_ref) => {
                    if *is_ref {
                        lex_pre_tokens("&i64").unwrap()
                    } else {
                        lex_pre_tokens("i64").unwrap()
                    }
                }
                IterVal::Pair(a, b) => {
                    let mut out = vec![PreTok::synth(PreTokKind::LParen, "(")];
                    out.extend(a.default_ty_toks(driver, true));
                    out.push(PreTok::punct(","));
                    out.extend(b.default_ty_toks(driver, true));
                    out.push(PreTok::synth(PreTokKind::RParen, ")"));
                    out
                }
            };
        }
        match (self, driver) {
            (IterVal::Pair(a, b), IterDriver::Zip(sa, sb))
                if matches!(a.as_ref(), IterVal::Var(..)) && matches!(b.as_ref(), IterVal::Var(..)) =>
            {
                let mut out = vec![PreTok::synth(PreTokKind::LParen, "(")];
                out.extend(sa.default_item_ty_toks());
                out.push(PreTok::punct(","));
                out.extend(sb.default_item_ty_toks());
                out.push(PreTok::synth(PreTokKind::RParen, ")"));
                out
            }
            (IterVal::Pair(_, b), _) => {
                // `.enumerate()` outer pair: `(usize, inner)`
                let mut out = vec![PreTok::synth(PreTokKind::LParen, "("), PreTok::ident("usize"), PreTok::punct(",")];
                out.extend(b.default_ty_toks(driver, was_mapped));
                out.push(PreTok::synth(PreTokKind::RParen, ")"));
                out
            }
            (IterVal::Var(_, is_ref), _) => {
                if !*is_ref
                    && let Some(s) = driver.first_src()
                    && let Some(gt) = gen_iter::gen_default_elem_ty(s)
                {
                    return gt;
                }
                let base = driver.base_kind().default_elem_ty();
                if *is_ref { lex_pre_tokens(&format!("&{}", base)).unwrap() } else { lex_pre_tokens(base).unwrap() }
            }
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct ParsedIterChain {
    pub(super) end: usize,
    pub(super) driver: IterDriver,
    pub(super) adapters: Vec<IterAdapter>,
    pub(super) consumer: Option<IterConsumer>,
}
