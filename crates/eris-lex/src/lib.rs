//! GPU lexer: source bytes to the token stream and symbol table described in `docs/ARCHITECTURE.md`.

pub mod sym;
pub mod token;

pub use token::{TokenFlags, TokenKind};
