//! Kernel name -> WGSL source registry.

const SCAN_BLOCKS: &str = include_str!("../shaders/scan_u32_blocks.wgsl");
const SCAN_BLOCKS_INPLACE: &str = include_str!("../shaders/scan_u32_blocks_inplace.wgsl");
const REDUCE: &str = include_str!("../shaders/reduce_u32.wgsl");
const FUEL_TEST: &str = concat!(include_str!("../shaders/fuel.wgsl"), "\n", include_str!("../shaders/fuel_test.wgsl"));

/// Every registered kernel name.
pub const ALL_KERNELS: &[&str] = &[
    "ops_plan_chain",
    "ops_fill_u32",
    "ops_iota_u32",
    "ops_copy_u32",
    "ops_copy_u64",
    "ops_gather_u32",
    "ops_scatter_u32",
    "ops_compact_indices",
    "ops_scatter_kept_u32",
    "scan_u32_blocks",
    "scan_u32_blocks_inplace",
    "scan_u32_add_offsets",
    "reduce_sum_u32",
    "reduce_max_u32",
    "reduce_min_u32",
    "radix_hist_u32",
    "radix_scatter_u32",
    "radix_hist_u64",
    "radix_scatter_u64",
    "fuel_test",
];

/// Returns the WGSL module source for kernel `name`, or `None` if it is not registered.
pub fn kernel_source(name: &str) -> Option<&'static str> {
    Some(match name {
        "ops_plan_chain" => include_str!("../shaders/ops_plan_chain.wgsl"),
        "ops_fill_u32" | "ops_iota_u32" => include_str!("../shaders/ops_elementwise.wgsl"),
        "ops_copy_u32" => include_str!("../shaders/ops_copy_u32.wgsl"),
        "ops_copy_u64" => include_str!("../shaders/ops_copy_u64.wgsl"),
        "ops_gather_u32" => include_str!("../shaders/ops_gather_u32.wgsl"),
        "ops_scatter_u32" => include_str!("../shaders/ops_scatter_u32.wgsl"),
        "ops_compact_indices" => include_str!("../shaders/ops_compact_indices.wgsl"),
        "ops_scatter_kept_u32" => include_str!("../shaders/ops_scatter_kept_u32.wgsl"),
        "scan_u32_blocks" => SCAN_BLOCKS,
        "scan_u32_blocks_inplace" => SCAN_BLOCKS_INPLACE,
        "scan_u32_add_offsets" => include_str!("../shaders/scan_u32_add_offsets.wgsl"),
        "reduce_sum_u32" | "reduce_max_u32" | "reduce_min_u32" => REDUCE,
        "radix_hist_u32" => include_str!("../shaders/radix_hist_u32.wgsl"),
        "radix_scatter_u32" => include_str!("../shaders/radix_scatter_u32.wgsl"),
        "radix_hist_u64" => include_str!("../shaders/radix_hist_u64.wgsl"),
        "radix_scatter_u64" => include_str!("../shaders/radix_scatter_u64.wgsl"),
        "fuel_test" => FUEL_TEST,
        _ => return None,
    })
}
