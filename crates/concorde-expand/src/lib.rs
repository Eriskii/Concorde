//! Macro expansion. See `EXPAND.md` for the design and `FORMAT.md` for `format_args`.

pub mod arena;
mod bindings;
pub mod builtins;
pub mod cfg;
pub mod compile;
mod derive;
pub mod driver;
pub mod expand;
mod frag;
pub mod hygiene;
pub mod isa;
pub mod matcher;
pub mod parse;
pub mod plan;
mod pp;
pub mod print;
mod print_expr;
pub mod procmacro;
pub mod program;
pub mod syntax_glue;
pub mod tok;
