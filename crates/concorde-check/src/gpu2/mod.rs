//! Bulk GPU-first checker building blocks (`docs/GPU-FIRST.md`):
//!
//! | module | role |
//! | --- | --- |
//! | `intern` | K1, bulk hash-consing by levels: today's interner on the stream (`replay`) and the kernel's twin |
//! | `intern_metal` | K1 on the GPU (`shaders/gpu2_intern.metal`) |
//! | `probe` | K2, method probing as a join: the twin (sorted tables, bounded matcher) and today's structures |
//! | `probe_src` | extracts `ProbeData` (method calls, traits in scope, sorted method & deref tables) from checked bodies |
//! | `probe_metal` | K2 on the GPU (`shaders/gpu2_probe.metal`) |
//! | `co_check` | capability-aware GPU + CPU co-checker over `gpu::punify_metal` wired into `typed_run` |
pub mod co_check;
pub mod intern;
pub mod intern_metal;
pub mod probe;
pub mod probe_metal;
pub mod probe_src;
