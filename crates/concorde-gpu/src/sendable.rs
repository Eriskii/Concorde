#![cfg_attr(not(target_vendor = "apple"), allow(dead_code))]
//! `Shared`: a Metal object handed to worker threads.

/// A Metal object moved to or shared with a worker thread. Sound because `MTLDevice`, `MTLCommandQueue`,
/// `MTLLibrary` and `MTLComputePipelineState` are documented thread-safe.
pub(crate) struct Shared<T>(pub T);
unsafe impl<T> Send for Shared<T> {}
unsafe impl<T> Sync for Shared<T> {}
