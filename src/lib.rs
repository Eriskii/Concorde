pub mod arm64;
pub mod bench;
pub mod borrowck;
pub mod bytecode;
pub mod compiler;
pub mod frontend;
pub mod generics;
pub mod ir;
pub mod lexer_fast;
pub mod macho;
pub mod metal;
pub mod modules;
pub mod opt;
pub mod scan;
pub mod vm;

pub const SHADER_COMMON: &str = include_str!("shaders/common.metal");
pub const SHADER_SCAN: &str = include_str!("shaders/scan.metal");
pub const SHADER_LEXER: &str = concat!(
    include_str!("shaders/lexer/dfa_and_scanners.metal"),
    "\n",
    include_str!("shaders/lexer/nums_and_sync.metal"),
    "\n",
    include_str!("shaders/lexer/kernels.metal"),
);
pub const SHADER_COMPILER: &str = concat!(
    include_str!("shaders/compiler/extract_and_expr.metal"),
    "\n",
    include_str!("shaders/compiler/compile_and_pack.metal"),
);
