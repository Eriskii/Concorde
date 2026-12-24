//! Four small tasks that device creation would otherwise do one after another on its own thread: each warms a
//! lazily initialized system service the device creation path touches. Started at process start next to the device
//! thread, they save about 1.7 ms of a warm 8 ms device boot and about 6 ms of an idle machine's 13 ms.
//!
//! - `getpwuid(getuid())`: Open Directory initialization (0.3 ms); then the GPU's cores and clock (`chip.rs`, 0.3 ms).
//! - `confstr(_CS_DARWIN_USER_CACHE_DIR)`: the per-user cache directory the shader cache lives in.
//! - `CFPreferencesCopyAppValue("foo", "com.apple.iosurface")`: the preferences domain IOSurface reads (0.7 ms).
//! - `dlopen` of the AGX driver bundle: loading it takes 0.7 ms and Metal loads it anyway. Its name comes from the
//!   `MetalPluginName` property of the `IOAccelerator` service, so this follows the GPU generation; if anything
//!   about it fails the task just ends.
//!
//! Every task ignores every failure: it only primes caches.

use std::ffi::{CStr, CString, c_char, c_void};

use super::threads::spawn;

const UTF8: u32 = 0x0800_0100;

#[link(name = "CoreFoundation", kind = "framework")]
unsafe extern "C" {
    fn CFStringCreateWithCString(alloc: *const c_void, s: *const c_char, encoding: u32) -> *const c_void;
    fn CFStringGetCString(s: *const c_void, buf: *mut c_char, size: isize, encoding: u32) -> u8;
    fn CFStringGetTypeID() -> usize;
    fn CFGetTypeID(cf: *const c_void) -> usize;
    fn CFPreferencesCopyAppValue(key: *const c_void, app: *const c_void) -> *const c_void;
    fn CFRelease(cf: *const c_void);
}

#[link(name = "IOKit", kind = "framework")]
unsafe extern "C" {
    fn IOServiceMatching(name: *const c_char) -> *mut c_void;
    fn IOServiceGetMatchingService(main_port: u32, matching: *mut c_void) -> u32;
    fn IORegistryEntryCreateCFProperty(
        entry: u32,
        key: *const c_void,
        alloc: *const c_void,
        options: u32,
    ) -> *const c_void;
    fn IOObjectRelease(object: u32) -> i32;
}

/// Starts the four tasks, one thread each. `then` runs on the driver-bundle thread after its `dlopen`.
pub(super) fn start(then: impl FnOnce() + Send + 'static) {
    spawn(move || {
        if let Some(path) = driver_bundle_path() {
            unsafe { libc::dlopen(path.as_ptr(), libc::RTLD_NOW) };
        }
        then();
    });
    spawn(|| {
        unsafe { libc::getpwuid(libc::getuid()) };
        crate::chip::chip();
    });
    spawn(|| {
        let mut buf = [0 as c_char; 1024];
        unsafe { libc::confstr(libc::_CS_DARWIN_USER_CACHE_DIR, buf.as_mut_ptr(), buf.len()) };
    });
    spawn(|| unsafe {
        let key = CFStringCreateWithCString(std::ptr::null(), c"foo".as_ptr(), UTF8);
        let app = CFStringCreateWithCString(std::ptr::null(), c"com.apple.iosurface".as_ptr(), UTF8);
        let value = CFPreferencesCopyAppValue(key, app);
        for cf in [key, app, value] {
            if !cf.is_null() {
                CFRelease(cf);
            }
        }
    });
}

/// `/System/Library/Extensions/<name>.bundle/Contents/MacOS/<name>` for the `MetalPluginName` of the first GPU
/// accelerator, or `None` if there is none or the name looks unsafe.
fn driver_bundle_path() -> Option<CString> {
    let name = unsafe { metal_plugin_name()? };
    if name.is_empty() || !name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_') {
        return None;
    }
    CString::new(format!("/System/Library/Extensions/{name}.bundle/Contents/MacOS/{name}")).ok()
}

unsafe fn metal_plugin_name() -> Option<String> {
    unsafe {
        let matching = IOServiceMatching(c"IOAccelerator".as_ptr());
        if matching.is_null() {
            return None;
        }
        // 0 is kIOMainPortDefault. The call consumes `matching`.
        let service = IOServiceGetMatchingService(0, matching);
        if service == 0 {
            return None;
        }
        let key = CFStringCreateWithCString(std::ptr::null(), c"MetalPluginName".as_ptr(), UTF8);
        let value = IORegistryEntryCreateCFProperty(service, key, std::ptr::null(), 0);
        IOObjectRelease(service);
        CFRelease(key);
        if value.is_null() {
            return None;
        }
        let mut buf = [0 as c_char; 256];
        let ok = CFGetTypeID(value) == CFStringGetTypeID()
            && CFStringGetCString(value, buf.as_mut_ptr(), buf.len() as isize, UTF8) != 0;
        CFRelease(value);
        ok.then(|| CStr::from_ptr(buf.as_ptr()).to_string_lossy().into_owned())
    }
}
