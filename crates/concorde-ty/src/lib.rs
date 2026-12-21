//! GPU type interner, item signature collection (T1) and impl index (T2) for Concorde.
//!
//! See `FORMAT.md` for the representation and the contracts with concorde-resolve and concorde-expand, and
//! `docs/TYPES.md` for the design.

pub mod binder;
pub mod classify;
pub mod const_expr;
pub mod consts;
pub mod dump;
pub mod fuel;
mod gpu;
pub mod harness;
mod header;
pub mod index;
pub mod input;
pub mod inst;
pub mod interner;
mod pipeline;
mod preds;
pub mod print;
mod reserve;
mod rounds;
pub mod shorthand;
pub mod solve_cpu;
mod submit;
pub mod tables;
mod wgsl;

use concorde_gpu::{LibrarySpec, MetalContext};

pub use fuel::FuelOpts;
pub use input::{TokenView, TyInput, TyWellKnown};
pub use interner::{Caps, Interner, TcxView, TyEntry, TyView};
pub use pipeline::{
    INST_ROUNDS, LowerBegun, lower_headers, lower_headers_begin, lower_headers_reserved, run as lower_once,
};
pub use reserve::Reserve;
pub use tables::{Limits, Lowered};

/// Width of one list row of the predicates (elements), and the identity lists' average room per owner (a list is placed
/// by a scan and may be longer); mirrors `LK` in `shaders/common.metal`.
pub const LK: usize = 32;
/// A W node's row of list elements holds its kid count plus this many (a shorthand path's more: `shorthand::row_pad`);
/// mirrors `ROW_SLACK` in `shaders/common.metal`.
pub const ROW_SLACK: usize = 8;

/// A shader library: sources after the generated header, and its kernels.
pub struct Lib {
    pub label: &'static str,
    pub shaders: &'static [(&'static str, &'static str)],
    pub kernels: &'static [&'static str],
}

const COMMON: &str = include_str!("../shaders/common.metal");
const FUEL: &str = include_str!("../shaders/fuel.metal");

macro_rules! lib {
    ($label:literal, raw [$($f:literal),+], [$($k:literal),+ $(,)?]) => {
        Lib {
            label: concat!("concorde-ty/", $label),
            shaders: &[("fuel.metal", FUEL), $(($f, include_str!(concat!("../shaders/", $f)))),+],
            kernels: &[$($k),+],
        }
    };
    ($label:literal, [$($f:literal),+], [$($k:literal),+ $(,)?]) => {
        Lib {
            label: concat!("concorde-ty/", $label),
            shaders: &[("fuel.metal", FUEL), ("common.metal", COMMON), $(($f, include_str!(concat!("../shaders/", $f)))),+],
            kernels: &[$($k),+],
        }
    };
}

/// Small libraries, each compiled on its own (ARCHITECTURE principle 8).
pub const LIBS: &[Lib] = &[
    lib!("intern", raw ["control.metal", "intern.metal"], [
        "ty_plan", "ty_fuel_init", "ty_clamp1", "ty_tab_init", "ty_seed",
        "ty_insert", "ty_flag", "ty_flag_scan", "ty_assign", "ty_resolve", "ty_resolve_finish",
        "ls_insert", "ls_flag", "ls_flag_scan", "ls_assign", "ls_resolve", "ls_resolve_step_b",
    ]),
    lib!("prep", ["prep.metal"], [
        "ty_fill_nodes", "ty_classify", "ty_pack4_blocks", "ty_pack4_scan", "ty_pack4_add", "ty_pack4_scatter",
        "ty_wscatter", "ty_pathmap", "ty_gen_owners", "ty_gen_params", "ty_defmap", "ty_clamp", "ty_clamp_kids",
    ]),
    lib!("kids", ["assoc.metal", "kids.metal"], ["ty_kids_count", "ty_kids_emit"]),
    lib!("inst", ["inst.metal"], ["ty_inst_init", "ty_inst_plan", "ty_inst_size", "ty_inst_copy", "ty_inst_commit"]),
    lib!("leaf", ["leaf.metal"], ["ty_leaf_info"]),
    lib!("preds", ["assoc.metal", "preds.metal"], [
        "ty_pred_count", "ty_pred_emit", "ty_pred_patch", "ty_pred_fin", "ty_lang_find",
    ]),
    lib!("index", ["index.metal"], ["ix_flag", "ix_rec", "ix_tkeys", "ix_hkeys", "ix_tbound", "ix_hbound", "ix_spec"]),
    lib!("attrs", ["attrs.metal"], ["ty_attrs"]),
    lib!("binder", ["binder.metal"], ["ty_binder", "ty_binder_fin"]),
    lib!("generics", ["generics.metal"], ["ty_param_req", "ty_param_fin", "ty_ident_len", "ty_ident_req", "ty_ident_fin"]),
    lib!("lower", ["assoc.metal", "lower.metal"], ["ty_step_a", "ty_unset_count"]),
];

/// Declares every concorde-ty library (lazily: nothing compiles yet) and the concorde-gpu primitives it uses, with the
/// fuel options of the environment (`FuelOpts::from_env`).
pub fn register(ctx: &mut MetalContext) -> Result<(), String> {
    register_with(ctx, &FuelOpts::from_env())
}

/// `register` with the given fuel options.
pub fn register_with(ctx: &mut MetalContext, opts: &FuelOpts) -> Result<(), String> {
    concorde_gpu::register_all(ctx)?;
    wgsl::register(ctx, opts)?;
    let header = header::msl_header_with(opts);
    for lib in LIBS {
        let mut sources: Vec<(&str, &str)> = vec![("header", &header)];
        sources.extend_from_slice(lib.shaders);
        ctx.declare_libraries(&[LibrarySpec { label: lib.label, sources: &sources, kernels: lib.kernels }])?;
    }
    Ok(())
}

/// The specs `register` declares, with `'static` sources (built once and leaked), for `boot_at_start!`: the libraries
/// are compiled and their pipelines created on boot threads as soon as the device exists. `skip` leaves out labels
/// the caller never runs.
pub fn specs(skip: &[&str]) -> Vec<LibrarySpec<'static>> {
    let h: &'static str = Box::leak(header::msl_header().into_boxed_str());
    LIBS.iter()
        .filter(|l| !skip.contains(&l.label))
        .map(|lib| {
            let mut sources: Vec<(&'static str, &'static str)> = vec![("header", h)];
            sources.extend_from_slice(lib.shaders);
            LibrarySpec { label: lib.label, sources: Box::leak(sources.into_boxed_slice()), kernels: lib.kernels }
        })
        .collect()
}

/// Names of every kernel, for prewarming.
pub fn kernel_names() -> Vec<&'static str> {
    LIBS.iter().flat_map(|l| l.kernels.iter().copied()).collect()
}
