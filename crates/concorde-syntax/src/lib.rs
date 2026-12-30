//! GPU syntax stage: token classes, token trees, the AST arena and the header parser.
//!
//! See `docs/ARCHITECTURE.md` ("Syntax") and `AST.md`. The GPU path is Metal kernels (`shaders/`, registered by
//! `register`) and their host orchestration; `cpu` is its CPU twin, with byte-identical output.
//!
//! Diagnostics: `CONCORDE_CPU_MARKS=1` prints the CPU parser's phase marks per call. Tests lower the token limit of a
//! deep batch on the GPU with `CONCORDE_DEEP_MAX_TOKENS`.

pub mod ast;
pub mod bodies;
pub mod brace_index;
pub mod classes;
pub mod cpu;
pub mod deep;
pub mod frags;
pub mod grammar;
pub mod isa;
pub mod parse;
mod pass;
pub mod program;
pub mod shaderdefs;
pub mod tree;

use std::sync::OnceLock;

use concorde_gpu::MetalContext;

/// Registers every concorde-syntax shader library and builds it now, one library at a time (each must compile in under
/// a second cold, `tests/compile_time.rs`), with the scan, ops and compaction libraries it uses declared. Idempotent.
pub fn register(ctx: &mut MetalContext) -> Result<(), String> {
    concorde_gpu::compact::register(ctx)?;
    concorde_gpu::radix::register(ctx)?;
    for spec in specs() {
        ctx.add_libraries(&[spec])?;
    }
    Ok(())
}

/// The libraries `register` builds, with `'static` sources, also for `concorde_gpu::boot_at_start!`: they compile on
/// boot threads while the front half runs, and `register` then adopts them. (The scan, ops and compaction libraries
/// come with `concorde_gpu::all_specs`.)
pub fn specs() -> Vec<concorde_gpu::LibrarySpec<'static>> {
    static SPECS: OnceLock<Vec<concorde_gpu::LibrarySpec<'static>>> = OnceLock::new();
    SPECS.get_or_init(build_specs).clone()
}

fn build_specs() -> Vec<concorde_gpu::LibrarySpec<'static>> {
    let leak = |s: String| -> &'static str { Box::leak(s.into_boxed_str()) };
    let header = leak(shaderdefs::header());
    let parse_header = leak(format!("{}{}{}", shaderdefs::header(), parse::msl_defs(), concorde_gpu::safety::FUEL_MSL));
    let src = |v: Vec<(&'static str, &'static str)>| -> &'static [(&'static str, &'static str)] {
        Box::leak(v.into_boxed_slice())
    };
    vec![
        concorde_gpu::LibrarySpec {
            label: "concorde-syntax/tokens",
            sources: src(vec![("header", header), ("tokens.metal", include_str!("../shaders/tokens.metal"))]),
            kernels: tree::KERNELS,
        },
        concorde_gpu::LibrarySpec {
            label: "concorde-syntax/brace_index",
            sources: src(vec![("header", header), ("brace_index.metal", include_str!("../shaders/brace_index.metal"))]),
            kernels: brace_index::KERNELS,
        },
        concorde_gpu::LibrarySpec {
            label: "concorde-syntax/parse",
            sources: src(vec![
                ("header", parse_header),
                ("parse_look.metal", include_str!("../shaders/parse_look.metal")),
                ("parse_split.metal", include_str!("../shaders/parse_split.metal")),
                ("parse.metal", include_str!("../shaders/parse.metal")),
            ]),
            kernels: parse::KERNELS_PARSE,
        },
        concorde_gpu::LibrarySpec {
            label: "concorde-syntax/arena",
            sources: src(vec![("header", parse_header), ("arena.metal", include_str!("../shaders/arena.metal"))]),
            kernels: parse::KERNELS_ARENA,
        },
    ]
}
