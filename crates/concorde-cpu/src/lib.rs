//! CPU-side utilities shared by the compiler stages that run in the device-boot window (see "CPU exceptions" in
//! `docs/ARCHITECTURE.md`):
//!
//! - [`PageBuf`]: page-aligned zeroed memory in 1 MiB mapping pieces, with [`prefault`], ready to be wrapped as a
//!   Metal buffer without a copy (`concorde_gpu::MetalContext::wrap_pages`).
//! - [`Pool`]: a persistent spin-then-park thread pool with a spin barrier and QoS control, and [`shared_pool`]
//!   for one process-wide instance. Workers default to the utility class, which keeps them from delaying Metal
//!   device creation (0.6 ms instead of 8 ms for 17 busy threads).
//! - [`UnitQueue`]: a lock-free ticket queue over a table of work-unit records.
//! - [`RawSlice`], [`Owned`]: unchecked views for data the threads of one job partition among themselves.
//! - [`mem::Counting`]: the process allocator the driver installs: small blocks from per-thread free lists
//!   ([`small`]), large blocks that grow in place and are reused within the build ([`big`]), the rest from the
//!   system allocator; with memory accounting for the trace (`CONCORDE_MEM=1`).
//! - [`trace`]: the whole-process timeline (`CONCORDE_TRACE=<file>`).
//! - [`crash`]: a crash report on stderr for fatal signals (fault address, thread, frames).
//! - [`exit`]: the end of the process, with the allocator's memory given back on several threads first.
//! - [`chaos`]: random pauses where threads hand work over (`CONCORDE_CHAOS`), for determinism tests.
//! - [`digest`]: 128-bit digests of large outputs on the AES units.
//!
//! Environment (diagnostics; the defaults are what a build uses):
//!
//! - `CONCORDE_TRACE=<file>`: the timeline; with `CONCORDE_MEM=1` (or `vm`) also memory accounting, which records
//!   every allocation of at least `CONCORDE_MEM_BIG` bytes (default 1 MiB) with its return addresses.
//! - `CONCORDE_ALLOC_POISON=1|2`: fresh and freed blocks hold a pattern (2: large blocks too), to catch reads of
//!   uninitialized or freed memory.
//! - `CONCORDE_SMALL_ALLOC=0`, `CONCORDE_BIG_ALLOC=0`: the allocator's small- or large-block layer off (the system
//!   allocator instead), to rule a layer out.
//! - `CONCORDE_CRASH_TRACE=1`: the crash report symbolized, and installed before `main` with a Mach exception port.
//! - `CONCORDE_CHAOS=<us>`: random pauses at hand-overs (`tools/determinism.py`).
//! - `CONCORDE_EXIT_RELEASE=0`: return from `main` instead of [`exit::release_and_exit`] (`tools/pgo.sh`);
//!   `CONCORDE_EXIT_STAMP=1` prints the exit's clock stamps; `CONCORDE_DETACH=1` is the launcher experiment
//!   (`docs/SPEED.md`, "Exit").

mod barrier;
pub mod big;
pub mod chaos;
pub mod crash;
pub mod digest;
pub mod exit;
mod fx;
mod lock;
pub mod mem;
mod pages;
mod pool;
pub mod qos;
mod queue;
mod raw;
mod recycle;
pub mod small;
pub mod trace;

pub use barrier::{Barrier, idle_spin, spin_or_yield};
pub use fx::{Fx, FxMap, FxSet};
pub use pages::{PageBuf, page_size, prefault, prefaulted_regions, round_up_page};
pub use pool::{Pool, PoolConfig, shared_pool};
pub use qos::{Qos, after_boot, boot_done, lower_current_thread_priority, note_boot_done, set_beside};
pub use queue::{Row, UnitQueue};
pub use raw::{Owned, RawSlice};
pub use recycle::{recycle_start, recycle_stop};
