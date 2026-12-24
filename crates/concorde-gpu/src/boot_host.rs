//! Boot stub for hosts without the Metal backend: no device is ever created.

use crate::LibrarySpec;

pub type SpecsFn = fn() -> Vec<LibrarySpec<'static>>;

pub struct BootGpu;

impl BootGpu {
    pub fn device_ms(&self) -> f64 {
        0.0
    }
    pub fn queue_ms(&self) -> f64 {
        0.0
    }
    pub fn ready_ms(&self) -> f64 {
        0.0
    }
}

pub fn prewarm(_specs: &[LibrarySpec]) {}

pub fn is_started() -> bool {
    false
}

pub fn is_ready() -> bool {
    false
}

pub fn start() {}

pub fn main_entered() {}

#[doc(hidden)]
pub fn __ctor(_specs: Option<SpecsFn>, _when: Option<fn() -> bool>) {}

pub fn device() -> Result<&'static BootGpu, String> {
    Err("no GPU runtime is available on this host".to_string())
}

pub fn context() -> Result<crate::MetalContext, String> {
    Err("no GPU runtime is available on this host".to_string())
}
