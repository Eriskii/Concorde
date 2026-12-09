//! Page-aligned memory and unchecked shared views, shared with the other CPU stages: see `concorde_cpu`.

pub use concorde_cpu::{PageBuf, RawSlice, page_size, prefault};
