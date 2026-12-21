# concorde-webgpu

WebGPU (WGSL) port of `concorde-gpu`'s Metal compute runtime and shared primitive shaders, built on `wgpu`.

## Ported so far

| Metal (`crates/concorde-gpu`) | WebGPU (`crates/concorde-webgpu`) |
| --- | --- |
| `shaders/ops.metal` | `shaders/ops_plan_chain.wgsl`, `ops_elementwise.wgsl`, `ops_copy_u32.wgsl`, `ops_copy_u64.wgsl`, `ops_gather_u32.wgsl`, `ops_scatter_u32.wgsl` |
| `shaders/compact.metal` | `shaders/ops_compact_indices.wgsl`, `ops_scatter_kept_u32.wgsl` |
| `shaders/scan_u32.metal` | `shaders/scan_u32_blocks.wgsl`, `scan_u32_blocks_inplace.wgsl`, `scan_u32_add_offsets.wgsl` |
| `shaders/reduce_u32.metal` | `shaders/reduce_u32.wgsl` |
| `shaders/radix.metal` | `shaders/radix_hist_{u32,u64}.wgsl`, `radix_scatter_{u32,u64}.wgsl` |
| `shaders/fuel.metal` | `shaders/fuel.wgsl` (+ `fuel_test.wgsl` test kernel) |
| `context`, `buffer`, `len`, `build` | `context.rs`, `buffer.rs`, `len.rs`, `shaders.rs` |
| `ops`, `compact`, `scan`, `reduce`, `radix` | `ops.rs`, `compact.rs`, `scan.rs`, `reduce.rs`, `radix.rs` |

Tests (`tests/ops.rs`, `scan_reduce.rs`, `radix.rs`, `fuel.rs`) compare GPU results against CPU expectations for
host and GPU-resident (`Len::Device`) counts, including in-place scan/sort and boundary sizes.

## Wiring into `concorde-gpu`

On non-Apple hosts (`crates/concorde-gpu/src/context_host.rs`), `MetalContext` owns a `WebGpuContext` and
mirrors host `GpuBuffer` allocations into persistent WebGPU storage buffers keyed by host allocation, translating
the Metal-style binding slots to the WGSL kernels (splitting grids/counts for `ops_plan_chain`, remapping in-place
`scan_u32_blocks` to the one-binding kernel). A mirror uploads only when the host generation changes; GPU writes
are tracked from each kernel's `read_write` storage bindings and copied back lazily on the next CPU access, or
eagerly on `wait` when the CPU already holds a host slice. The existing `concorde-gpu` primitive integration tests
(`ops`, `scan`, `reduce`, `compact`, `radix`) compile for Linux and exercise this backend. Compiler-stage kernels
(`concorde-lex`, `syntax`, `resolve`, `ty`, `check`, `lower`, `codegen`) are also registered here from their crates'
`wgsl/` directories. `Capabilities::has_gpu()` is still false on Linux, so capability-gated paths stay conservative
while those WGSL stage paths run through this backend.

## Adapter selection

`WebGpuContext::new` picks the default high-performance adapter. To target a specific GPU (e.g. an integrated GPU
on a multi-GPU Linux machine), set one of:

- `CONCORDE_WGPU_ADAPTER_INDEX=<n>` — enumeration index (list them with `CONCORDE_WGPU_LIST=1`).
- `CONCORDE_WGPU_ADAPTER_TYPE=integrated|discrete|virtual|cpu|other`
- `CONCORDE_WGPU_ADAPTER=<substring>` (also `WGPU_ADAPTER_NAME`), case-insensitive adapter-name match; the
  keywords above select by type. Vulkan adapters win a tie.
- `WGPU_POWER_PREF=low` (or `CONCORDE_WGPU_POWER_PREF=low`) when no explicit selector is set.
- `CONCORDE_WGPU_TRACE=1` prints the chosen adapter.

On Linux, `VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json` plus
`CONCORDE_WGPU_ADAPTER=integrated` targets the AMD RADV integrated GPU without touching a wedged discrete GPU.

## WebGPU constraints found while porting

These are invariants for the remaining port of `concorde-lex`, `concorde-syntax`, `concorde-resolve`, `concorde-ty`,
`concorde-check`, `concorde-codegen`, etc.:

- **No 64-bit integers in WGSL.** `u64` buffers are bound as `array<vec2<u32>>` (same byte layout, stride 8).
- **Storage binding offsets are 256-byte aligned.** Metal's arbitrary 4-byte `set_buffer_offset` offsets must become
  parameters or 256-byte-aligned slices. `Len::Device` already enforces `at % 64 == 0`.
- **No `simdgroup` intrinsics.** Scans use workgroup memory (Hillis-Steele over 256 thread sums); radix histograms use
  workgroup atomics, and scatter ranks each digit stably in a workgroup with a 2048-item tile (8 KiB workgroup memory,
  8 items/thread). Correctness matches Metal; throughput is expected to be lower until optimized.
- **Indirect and storage bindings cannot alias in one dispatch.** `ops_plan_chain` writes grids into a dedicated
  `INDIRECT | STORAGE` buffer and counts into a separate storage buffer; `Chain` uses them separately.
- **Read-write storage cannot alias another binding of the same buffer in one dispatch.** In-place scan uses a
  single-binding kernel (`scan_u32_blocks_inplace`); same-buffer copy is skipped on the host.
- **All scalar parameters are storage bindings.** There is no `setBytes`; `CommandBatch::set_bytes` stages values in a
  per-batch arena of 256-byte-aligned slots.
- **No unified-memory CPU access.** Use `upload_slice`, `write_buffer`, and `read_buffer`; `GpuBuffer` has no
  `as_slice()`. Readback submits a separate copy to a `MAP_READ` staging buffer.
- **Workgroup dispatch limit.** `max_compute_workgroups_per_dimension` caps a single grid (typically 65535); the
  runtime returns an error above it. Large elementwise passes will need grid-stride loops or multi-dispatch before the
  full compiler runs on WebGPU.
- **Baseline storage-buffer limit is typically 8 per shader stage.** Some Metal stage kernels bind 10-12 buffers;
  those will need buffer packing (one storage buffer with offsets) or higher device limits where available.
- **Batches are one compute pass**, dispatches run in encode order; bindings are consumed per dispatch. Bind the
  pipeline and every buffer slot before each dispatch (unlike Metal's persistent encoder bindings).
- **No GPU timing.** `PendingBatch::wait` returns `0.0`; WebGPU timestamp queries are not enabled.
