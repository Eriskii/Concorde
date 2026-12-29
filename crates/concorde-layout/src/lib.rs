//! Type layouts for Concorde: size, alignment, ABI class, field offsets, enum tags and niches, computed with rustc
//! 1.99.1's algorithm for aarch64-apple-darwin. `FORMAT.md` describes the design and the oracle comparison.

pub mod abi;
mod calc;
pub mod calc_coro;
mod calc_enum;
mod calc_union;
pub mod compare;
use concorde_ty::const_expr;
pub mod data;
pub mod fed;
pub mod header;
mod header_adt;
mod known;
pub mod optimize;
pub mod print;
pub mod repr;
pub mod ty;
pub mod tycx;

pub use data::{L, Layout};
pub use header::HeaderCx;
pub use header_adt::{AdtTable, Field};
pub use optimize::{
    FieldHeat, LayoutPolicy, OptimizeConfig, PtrTagPolicy, PtrTagRejectReason, PtrTagRoi,
};
pub use repr::{LayoutError, Repr};
pub use ty::LayoutCx;
pub use tycx::{Adt, AdtKind, Kind, TyCx};
