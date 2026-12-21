#![allow(dead_code)]
//! Keep-awake stub for hosts without the Metal backend.

use crate::{LibrarySpec, MetalContext};

pub const MSL: &str = "";

pub const SPEC: LibrarySpec<'static> = LibrarySpec { label: "awake", sources: &[], kernels: &[] };

pub struct Awake;

impl Awake {
    pub fn start(_ctx: &mut MetalContext) -> Result<Self, String> {
        Err("no GPU runtime is available on this host".to_string())
    }

    pub fn finish(self) -> Result<usize, String> {
        Ok(0)
    }
}

pub(crate) fn pause_for_real_work() {}

pub(crate) fn pause_for_lock_release() {}

pub(crate) fn resume_when_idle() {}
