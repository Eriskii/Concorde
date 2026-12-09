//! Page-aligned memory and unchecked shared views, shared with the other CPU stages: see `eris_cpu`.

pub use eris_cpu::{PageBuf, RawSlice, page_size, prefault};
