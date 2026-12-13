//! GPU lexer: source bytes to the token stream and symbol table described in `docs/ARCHITECTURE.md`.
//!
//! Input is one concatenated byte buffer plus a `file_start` table; output is struct-of-arrays token buffers and
//! a symbol table (see [`LexOutput`]). The whole lexer, symbol interning included, is encoded into the caller's
//! `CommandBatch` with no CPU round trip: buffers are sized up front by [`LexLimits`] and an overflow is reported
//! through a status word ([`LexOutput::check`]) instead of a readback in the middle.
//!
//! [`cpu`] is a multithreaded CPU twin with byte-identical output, for the window while the Metal device is created.

mod auto;
pub mod cpu;
mod lexer;
mod output;
mod slots;
mod stages;
pub mod sym;
pub mod token;
mod unicode;

pub use auto::{AutoLexOutput, GPU_MIN_BYTES, lex_auto};
pub use lexer::{INTERN_KERNELS, LEX_KERNELS, LexLimits, Lexer, StageTime, specs};
pub use output::{ChunkStats, LexOutput};
pub use token::{TokenFlags, TokenKind, error_code, mark_edition};

/// Metal header with the token kind, flag, error code and pre-seeded symbol constants. Paste it in front of any
/// library that reads the lexer's output.
pub const TOKEN_DEFS_METAL: &str = include_str!("../shaders/token_defs.h");
