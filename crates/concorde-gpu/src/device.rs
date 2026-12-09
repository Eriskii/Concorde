//! Device selection.
//!
//! `MTLCreateSystemDefaultDevice` spends about 55% of its time in SkyLight (a `tccd` XPC round trip and the
//! WindowServer connection), which a compute-only process never uses. `MTLCopyAllDevices` skips all that: device
//! creation takes 5.8 ms instead of 20.4 ms in a warm process (13 ms instead of 38 ms on an idle machine).

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLCopyAllDevices, MTLCreateSystemDefaultDevice, MTLDevice};

pub type Device = Retained<ProtocolObject<dyn MTLDevice>>;

/// How well a device suits the compiler: unified memory counts most (the whole design shares buffers between CPU
/// and GPU), then a device that is not the low-power one. Apple Silicon has exactly one device, so this only
/// matters on Macs with several.
fn score(d: &ProtocolObject<dyn MTLDevice>) -> u32 {
    2 * d.hasUnifiedMemory() as u32 + (!d.isLowPower()) as u32
}

/// The best Metal device, from `MTLCopyAllDevices` (first of equals wins). Falls back to
/// `MTLCreateSystemDefaultDevice` if that lists none.
pub fn select_device() -> Result<Device, String> {
    let all = MTLCopyAllDevices();
    if all.count() == 1 {
        return Ok(all.objectAtIndex(0));
    }
    let mut best: Option<(u32, Device)> = None;
    for i in 0..all.count() {
        let d = all.objectAtIndex(i);
        let s = score(&d);
        if best.as_ref().is_none_or(|(b, _)| s > *b) {
            best = Some((s, d));
        }
    }
    match best {
        Some((_, d)) => Ok(d),
        None => MTLCreateSystemDefaultDevice().ok_or_else(|| "No Apple Metal GPU device available".to_string()),
    }
}
