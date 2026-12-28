//! CPU-side utilities shared by the compiler stages that run in the device-boot window (see "CPU exceptions" in
//! `docs/ARCHITECTURE.md`):
//!
//! - [`PageBuf`]: page-aligned zeroed memory in 1 MiB mapping pieces, with [`prefault`], ready to be wrapped as a
//!   Metal buffer without a copy (`concorde_gpu::MetalContext::wrap_pages`).
//! - [`Pool`]: a persistent spin-then-park thread pool with a spin barrier and QoS control, and [`shared_pool`]
//!   for one process-wide instance. Workers default to the utility class so they do not delay Metal device creation.
//! - [`UnitQueue`]: a lock-free ticket queue over a table of work-unit records.
//! - [`RawSlice`], [`Owned`]: unchecked views for data the threads of one job partition among themselves.
//! - [`trace`]: the whole-process timeline (`CONCORDE_TRACE=<file>`).
//! - [`crash`]: a crash report on stderr for fatal signals (fault address, thread, frames).
//! - [`chaos`]: random pauses where threads hand work over (`CONCORDE_CHAOS`), for determinism tests.
//! - [`digest`]: 128-bit digests of large outputs on the AES units.
//!
//! Environment (diagnostics; the defaults are what a build uses):
//!
//! - `CONCORDE_TRACE=<file>`: writes the whole-process timeline.
//! - `CONCORDE_CRASH_TRACE=1`: symbolizes the crash report and installs a Mach exception port before `main`.
//! - `CONCORDE_CHAOS=<us>`: random pauses at hand-overs (`tools/determinism.py`).

pub mod alloc;
mod barrier;
pub mod caps;
pub mod chaos;
pub mod crash;
pub mod digest;
mod fx;
mod pages;
mod pool;
pub mod qos;
mod queue;
mod raw;
mod recycle;
pub mod trace;

pub use alloc::{FastAlloc, purge_caches as purge_alloc_caches};
pub use barrier::{Barrier, idle_spin, spin_or_yield};
pub use caps::{Capabilities, LOW_MEMORY_BYTES, Units, host_memory_bytes, is_low_memory};
pub use fx::{Fx, FxMap, FxSet};
pub use pages::{PageBuf, page_size, prefault, purge_page_cache, round_up_page};
pub use pool::{Pool, PoolConfig, shared_pool};
pub use qos::{Qos, after_boot, boot_done, is_beside, lower_current_thread_priority, note_boot_done, set_beside};
pub use queue::{Row, UnitQueue};
pub use raw::{Owned, RawSlice};
pub use recycle::{recycle_start, recycle_stop};
