//! What a cost model (docs/GPU-SAFETY.md) needs to know of the GPU and Metal does not say: its cores and its clock, from
//! the IORegistry. All prices were measured on one GPU; `cores` and `slower` scale them to the one that is there. The
//! registry's entries are not documented: without one, or with one that makes no sense, the smallest GPU known counts.

use std::ffi::{CStr, c_char, c_void};
use std::sync::OnceLock;

/// `kCFStringEncodingUTF8` and `kCFNumberSInt32Type`.
const UTF8: u32 = 0x0800_0100;
const SINT32: isize = 3;

#[link(name = "CoreFoundation", kind = "framework")]
unsafe extern "C" {
    fn CFStringCreateWithCString(alloc: *const c_void, s: *const c_char, encoding: u32) -> *const c_void;
    fn CFNumberGetTypeID() -> usize;
    fn CFNumberGetValue(n: *const c_void, kind: isize, out: *mut c_void) -> u8;
    fn CFDataGetTypeID() -> usize;
    fn CFDataGetLength(d: *const c_void) -> isize;
    fn CFDataGetBytePtr(d: *const c_void) -> *const u8;
    fn CFGetTypeID(cf: *const c_void) -> usize;
    fn CFRelease(cf: *const c_void);
}

#[link(name = "IOKit", kind = "framework")]
unsafe extern "C" {
    fn IOServiceMatching(name: *const c_char) -> *mut c_void;
    fn IOServiceNameMatching(name: *const c_char) -> *mut c_void;
    fn IOServiceGetMatchingService(main_port: u32, matching: *mut c_void) -> u32;
    fn IORegistryEntryCreateCFProperty(
        entry: u32,
        key: *const c_void,
        alloc: *const c_void,
        options: u32,
    ) -> *const c_void;
    fn IOObjectRelease(object: u32) -> i32;
}

/// The GPU the prices were measured on (Apple M5 Pro). One with more cores or a faster clock counts as this one.
pub const CORES_MEASURED: u32 = 20;
pub const MHZ_MEASURED: u32 = 1620;

/// The fewest cores (A18 Pro) and the slowest clock (M1) of a Mac's GPU, if the registry does not say.
pub const CORES_LEAST: u32 = 5;
pub const MHZ_LEAST: u32 = 1278;

/// SIMD groups (of 32 threads) a core runs at a time at least, however they are handed out (measured: 480 on 20 cores,
/// with little or no threadgroup memory).
pub const GROUPS_PER_CORE: u32 = 24;

/// The cores to count with. `CONCORDE_GPU_CORES` can only lower them (tests of what a smaller GPU does).
pub fn cores() -> u32 {
    let own = chip().cores.unwrap_or(CORES_LEAST).min(CORES_MEASURED);
    let set = std::env::var("CONCORDE_GPU_CORES").ok().and_then(|v| v.parse::<u32>().ok());
    set.map_or(own, |v| v.clamp(1, own))
}

/// How much longer a step takes on this GPU than on the one it was measured on, by their clocks: at least 1. (That is
/// all that is known of the other chips: none was measured.)
pub fn slower() -> f64 {
    slower_at(chip().mhz)
}

fn slower_at(mhz: Option<u32>) -> f64 {
    MHZ_MEASURED as f64 / mhz.unwrap_or(MHZ_LEAST).min(MHZ_MEASURED) as f64
}

/// The GPU's cores and its highest clock in MHz, each `None` if the registry does not say (a virtual machine).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Chip {
    pub cores: Option<u32>,
    pub mhz: Option<u32>,
}

/// This machine's, read once.
pub fn chip() -> Chip {
    static CHIP: OnceLock<Chip> = OnceLock::new();
    *CHIP.get_or_init(read)
}

fn read() -> Chip {
    // SAFETY: `property` gives an object of the type that is asked for, alive until its release.
    unsafe {
        let cores = property(IOServiceMatching(c"IOAccelerator".as_ptr()), c"gpu-core-count", |value| {
            let mut n = 0i32;
            let ok = CFGetTypeID(value) == CFNumberGetTypeID()
                && CFNumberGetValue(value, SINT32, (&raw mut n).cast::<c_void>()) != 0;
            u32::try_from(n).ok().filter(|n| ok && (1..=1024).contains(n))
        });
        // The GPU's states: pairs of a frequency in Hz and a voltage, 32 bits each.
        let mhz = property(IOServiceNameMatching(c"pmgr".as_ptr()), c"voltage-states9", |value| {
            if CFGetTypeID(value) != CFDataGetTypeID() {
                return None;
            }
            let len = CFDataGetLength(value);
            let ptr = CFDataGetBytePtr(value);
            if len <= 0 || ptr.is_null() {
                return None;
            }
            let bytes = std::slice::from_raw_parts(ptr, len as usize);
            highest_mhz(bytes)
        });
        Chip { cores, mhz }
    }
}

/// The highest frequency of a list of `(Hz, voltage)` pairs, if it can be a GPU's.
fn highest_mhz(bytes: &[u8]) -> Option<u32> {
    let hz = bytes.chunks_exact(8).map(|s| u32::from_le_bytes([s[0], s[1], s[2], s[3]])).max()?;
    Some(hz / 1_000_000).filter(|mhz| (300..=4000).contains(mhz))
}

/// `f` of the property `key` of the first service that matches (`matching` is consumed).
///
/// # Safety
/// `matching` is null or from one of the `IOService..Matching` functions; `f` does not keep the object it gets.
unsafe fn property<T>(matching: *mut c_void, key: &CStr, f: impl FnOnce(*const c_void) -> Option<T>) -> Option<T> {
    unsafe {
        if matching.is_null() {
            return None;
        }
        // 0 is kIOMainPortDefault.
        let service = IOServiceGetMatchingService(0, matching);
        if service == 0 {
            return None;
        }
        let key = CFStringCreateWithCString(std::ptr::null(), key.as_ptr(), UTF8);
        if key.is_null() {
            IOObjectRelease(service);
            return None;
        }
        let value = IORegistryEntryCreateCFProperty(service, key, std::ptr::null(), 0);
        IOObjectRelease(service);
        CFRelease(key);
        if value.is_null() {
            return None;
        }
        let out = f(value);
        CFRelease(value);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_registry_describes_the_gpu() {
        let t = std::time::Instant::now();
        let c = read();
        println!("{c:?}, read in {:?}", t.elapsed());
        assert!(c.cores.is_none_or(|n| n >= 4), "{c:?}");
    }

    #[test]
    fn a_smaller_or_unknown_gpu_is_never_cheaper() {
        assert!((1..=CORES_MEASURED).contains(&cores()) && slower() >= 1.0);
        assert_eq!((slower_at(Some(1620)), slower_at(Some(2000))), (1.0, 1.0));
        assert_eq!(slower_at(Some(810)), 2.0);
        assert!(slower_at(None) > 1.26);
    }

    #[test]
    fn a_list_of_states_that_makes_no_sense_is_no_clock() {
        let states = |hz: &[u32]| hz.iter().flat_map(|&h| [h, 700]).flat_map(u32::to_le_bytes).collect::<Vec<_>>();
        assert_eq!(highest_mhz(&states(&[0, 338_000_000, 1_620_000_000])), Some(1620));
        assert_eq!(highest_mhz(&states(&[1, 1, 1])), None);
        assert_eq!(highest_mhz(&[]), None);
    }
}
