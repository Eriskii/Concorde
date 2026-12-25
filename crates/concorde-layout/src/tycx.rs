//! What the layout engine needs to know about types: a structural view of a type (`Kind`), with ADT field types
//! already substituted and normalized. Two providers exist: `header::HeaderCx` (concorde-ty's interner, the
//! type-collection tables and the CPU solver) and `fed::FedCx` (types and definitions read from the oracle's
//! `layout` records, which tests the algorithm on exactly rustc's field types).

use crate::abi::*;
use crate::repr::Repr;
use std::fmt::Debug;
use std::hash::Hash;
use std::rc::Rc;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum AdtKind {
    Struct,
    Enum,
    Union,
}

/// An ADT instance: its variants' field types (substituted, normalized) and what the algorithm needs.
#[derive(Clone, Debug)]
pub struct Adt<T> {
    pub kind: AdtKind,
    pub repr: Repr,
    pub variants: Vec<Vec<T>>,
    /// Discriminant bits of each variant (enums), as `Discr::val`: the value truncated to the discriminant type.
    pub discrs: Vec<u128>,
    /// A struct whose last field's type, in the generic definition, is not known to be `Sized` (`T: ?Sized`).
    pub maybe_unsized: bool,
    /// `UnsafeCell` / `UnsafePinned`.
    pub special_no_niche: bool,
}

#[derive(Clone, Debug)]
pub enum Kind<T> {
    Bool,
    Char,
    Int(Integer, bool),
    Float(Float),
    Never,
    Str,
    FnPtr,
    FnDef,
    Dyn,
    Foreign,
    Ref(T),
    RawPtr(T),
    /// `len` is `None` when the length is not a plain integer.
    Array(T, Option<u64>),
    Slice(T),
    Tuple(Vec<T>),
    /// The types of the captures, in order.
    Closure(Vec<T>),
    /// A coroutine (`concorde_ty::consts::coro`): its captures in order, and what its body saves while suspended
    /// (`None` before lowering measures it; pointers/references to it are still `Sized` without measuring).
    Coroutine(Vec<T>, Option<std::rc::Rc<crate::calc_coro::CoroShape>>),
    Adt(Rc<Adt<T>>),
    /// A pattern type: the base type with its scalar's valid range replaced.
    Pat(T, WrappingRange),
    /// Anything without a layout here: parameters, unnormalized aliases, errors, unsupported constructs.
    Bad(String),
}

pub trait TyCx {
    type Ty: Copy + Eq + Hash + Debug;
    fn kind(&mut self, t: Self::Ty) -> Kind<Self::Ty>;
    /// Readable text of a type, for diagnostics.
    fn text(&mut self, t: Self::Ty) -> String;
    /// The place of `t` in a `LayoutTable` this context shares with others, if it has one there.
    fn shared_index(&self, _t: Self::Ty) -> Option<usize> {
        None
    }
    /// Optional per-field access heat hints for `I-04a` hot/cold reordering on struct `t`.
    fn field_heats(&mut self, _t: Self::Ty) -> Option<Vec<crate::optimize::FieldHeat>> {
        None
    }
    /// Optional closed-world soundness certificate for `I-05b` `TagEncoding::LowBitPtr` pointer tagging on enum `t`.
    fn ptr_tag_cert(&mut self, _t: Self::Ty) -> Option<crate::optimize::ClosedWorldCert> {
        None
    }
}
