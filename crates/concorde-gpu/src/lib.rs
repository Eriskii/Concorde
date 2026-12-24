//! Metal compute runtime and data-parallel primitives shared by every compiler stage.
//!
//! Start with `MetalContext::empty()` and `register_all`, then encode primitives into a `CommandBatch`.
//! Item counts may live on the GPU (`Len`), so many stages can share one command buffer with no CPU round trip.
//! Per-library compile times are available from `MetalContext::report`.
//!
//! Startup: a driver binary invokes `boot_at_start!` to create the device on a thread from a constructor, before
//! `main` (see `boot`); `MetalContext::wrap_pages` wraps CPU-written page-aligned memory without a copy.

#[cfg(target_vendor = "apple")]
pub mod awake;
#[cfg(not(target_vendor = "apple"))]
#[path = "awake_host.rs"]
pub mod awake;
#[cfg(target_vendor = "apple")]
pub mod boot;
#[cfg(not(target_vendor = "apple"))]
#[path = "boot_host.rs"]
pub mod boot;
mod buffer;
#[cfg(target_vendor = "apple")]
mod build;
mod library;
pub mod compact;
#[cfg(target_vendor = "apple")]
mod context;
#[cfg(not(target_vendor = "apple"))]
#[path = "context_host.rs"]
mod context;
// Keep the WebGPU host backend compiled under unit tests on Apple hosts so its bridge can be exercised locally.
#[cfg(all(test, target_vendor = "apple"))]
#[path = "context_host.rs"]
mod context_host_for_tests;
#[cfg(target_vendor = "apple")]
pub mod device;
#[cfg(not(target_vendor = "apple"))]
#[path = "device_host.rs"]
pub mod device;
#[cfg(target_vendor = "apple")]
mod flight;
#[cfg(not(target_vendor = "apple"))]
#[path = "flight_host.rs"]
mod flight;
mod guard;
pub mod len;
pub mod load;
pub mod mapped;
pub mod ops;
pub mod radix;
pub mod reduce;
mod registry;
pub mod safety;
pub mod scan;
mod scratch;
mod sendable;
mod wrap;

pub use buffer::{GpuBuffer, ensure_cap};
pub use library::LibrarySpec;
pub use context::{CommandBatch, MAX_IN_FLIGHT, MetalContext, PendingBatch, Pipeline, StartupReport};
pub use device::{DeviceDiagnostics, GpuCaps, all_device_diagnostics};
pub use guard::{WaitWatch, lock_wait_ms, quiet_lock_wait, release_lock_when_idle};
pub use len::Len;
pub use registry::{LibraryReport, PipelineReport, format_report};
pub use scratch::{IdleScratch, Scratch, ScratchStats};

/// Registers a command buffer made outside `CommandBatch` (e.g. [`awake::Awake`]) in the record of command buffers in
/// flight under `label`, right before its commit, so the watchdog's report names it. It counts against
/// `flight::MAX_LIVE` like any other (a commit beyond it waits for the oldest). Returns the id `WaitWatch::start` takes.
#[cfg(target_vendor = "apple")]
pub fn register_command_buffer(
    cmd: &objc2::runtime::ProtocolObject<dyn objc2_metal::MTLCommandBuffer>,
    label: &'static str,
) -> u64 {
    flight::register(cmd, Vec::new(), label, None)
}

/// Specs of every concorde-gpu library (ops, scan, reduce, radix u32 and u64).
pub fn all_specs() -> Vec<LibrarySpec<'static>> {
    vec![ops::SPEC, scan::SPEC, reduce::SPEC, radix::SPEC_U32, radix::SPEC_U64]
}

/// Registers every concorde-gpu library into `ctx`. Cheap and lazy: nothing compiles until a kernel is first used or
/// `MetalContext::prewarm` / `prewarm_all` is called. Idempotent.
pub fn register_all(ctx: &mut MetalContext) -> Result<(), String> {
    ctx.declare_libraries(&all_specs())
}

/// Starts GPU boot (see [`boot`]) from a constructor that runs right after dyld, before `main`. Invoke it once at
/// the top level of a binary crate; the optional argument is a `fn() -> Vec<LibrarySpec<'static>>` (for example
/// `concorde_gpu::all_specs`) whose libraries are built as soon as the device exists. `CONCORDE_BOOT=0` disables it at run
/// time, and so does a second argument, `if PRED` (a `fn() -> bool` that may read the command line, `std::env::args`,
/// before `main`), when it returns false: a run that will not use the GPU. Libraries and tests that do not invoke it are
/// unaffected.
#[macro_export]
macro_rules! boot_at_start {
    (@ctor $specs:expr) => {
        $crate::boot_at_start!(@ctor $specs, None);
    };
    (@ctor $specs:expr, $when:expr) => {
        #[cfg(target_vendor = "apple")]
        const _: () = {
            extern "C" fn __concorde_boot_ctor() {
                $crate::boot::__ctor($specs, $when);
            }
            #[used]
            #[unsafe(link_section = "__DATA,__mod_init_func")]
            static __CONCORDE_BOOT_CTOR: extern "C" fn() = __concorde_boot_ctor;
        };
        // Non-Apple hosts have no Metal boot thread yet; the WebGPU runtime will replace this stub.
        #[cfg(not(target_vendor = "apple"))]
        const _: () = ();
    };
    () => {
        $crate::boot_at_start!(@ctor None);
    };
    ($specs:path) => {
        $crate::boot_at_start!(@ctor Some($specs as $crate::boot::SpecsFn));
    };
    ($specs:path, if $when:path) => {
        $crate::boot_at_start!(@ctor Some($specs as $crate::boot::SpecsFn), Some($when as fn() -> bool));
    };
}
