//! WGSL ports of the concorde-syntax Metal shaders (`shaders/*.metal`).
//!
//! Each kernel is registered as its own module with the shared header constants generated from the same Rust
//! constants as the MSL header (`shaderdefs::header` / `parse::msl_defs`). On non-Apple hosts `register` installs
//! these sources into the WebGPU runtime; on Apple `MetalContext::register_wgsl` is a no-op and the Metal libraries
//! still build from `lib.rs::specs`.

use concorde_gpu::MetalContext;

use crate::parse;
use crate::shaderdefs;

const TREE_KERNELS: &[(&str, &str)] = &[
    ("syn_classify", include_str!("../wgsl/syn_classify.wgsl")),
    ("syn_tree_delta", include_str!("../wgsl/syn_tree_delta.wgsl")),
    ("syn_files_init", include_str!("../wgsl/syn_files_init.wgsl")),
    ("syn_files_balance", include_str!("../wgsl/syn_files_balance.wgsl")),
    ("syn_tree_leaf", include_str!("../wgsl/syn_tree_leaf.wgsl")),
    ("syn_tree_up", include_str!("../wgsl/syn_tree_up.wgsl")),
    ("syn_tree_match", include_str!("../wgsl/syn_tree_match.wgsl")),
    ("syn_tree_check", include_str!("../wgsl/syn_tree_check.wgsl")),
];

const PARSE_KERNELS: &[(&str, &str)] = &[
    ("syn_parse", include_str!("../wgsl/syn_parse.wgsl")),
    ("syn_init_units", include_str!("../wgsl/syn_init_units.wgsl")),
    ("syn_body_queue", include_str!("../wgsl/syn_body_queue.wgsl")),
    ("syn_frag_seeds", include_str!("../wgsl/syn_frag_seeds.wgsl")),
    ("syn_parse_plan", include_str!("../wgsl/syn_parse_plan.wgsl")),
    ("syn_fuel_arm", include_str!("../wgsl/syn_fuel_arm.wgsl")),
    ("syn_arena_plan", include_str!("../wgsl/syn_arena_plan.wgsl")),
    ("syn_count_records", include_str!("../wgsl/syn_count_records.wgsl")),
    ("syn_rec_pos", include_str!("../wgsl/syn_rec_pos.wgsl")),
    ("syn_relocate", include_str!("../wgsl/syn_relocate.wgsl")),
    ("syn_body_flags", include_str!("../wgsl/syn_body_flags.wgsl")),
    ("syn_body_units", include_str!("../wgsl/syn_body_units.wgsl")),
    ("syn_deep_queue", include_str!("../wgsl/syn_deep_queue.wgsl")),
];

/// Registers every ported syntax kernel with `ctx` (no-op source registration on the Metal backend).
pub(crate) fn register(ctx: &mut MetalContext) -> Result<(), String> {
    let header = shaderdefs::wgsl_header();
    let parse_header = format!("{}{}", header, parse::wgsl_defs());
    for (name, src) in TREE_KERNELS {
        ctx.register_wgsl(name, &format!("{header}{src}"))?;
    }
    for (name, src) in PARSE_KERNELS {
        ctx.register_wgsl(name, &format!("{parse_header}{src}"))?;
    }
    Ok(())
}
