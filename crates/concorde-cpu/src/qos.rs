//! Thread quality-of-service classes.
//!
//! On Apple platforms the class decides which cores a thread may use and how it competes with other threads. It
//! matters in the device-boot window: seventeen busy workers at the default class delay Metal device creation from
//! 23.3 to 31.3 ms (the device's own threads wait for cores), while at `Utility` they cost 0.6 ms (measured on an
//! M5 Pro). Elsewhere every function here does nothing.

/// A scheduling class, highest priority first.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Qos {
    UserInteractive,
    UserInitiated,
    Default,
    Utility,
    Background,
}

#[cfg(target_vendor = "apple")]
impl Qos {
    fn to_raw(self) -> libc::qos_class_t {
        use libc::qos_class_t::*;
        match self {
            Qos::UserInteractive => QOS_CLASS_USER_INTERACTIVE,
            Qos::UserInitiated => QOS_CLASS_USER_INITIATED,
            Qos::Default => QOS_CLASS_DEFAULT,
            Qos::Utility => QOS_CLASS_UTILITY,
            Qos::Background => QOS_CLASS_BACKGROUND,
        }
    }

    fn from_raw(raw: u32) -> Option<Qos> {
        Some(match raw {
            0x21 => Qos::UserInteractive,
            0x19 => Qos::UserInitiated,
            0x15 => Qos::Default,
            0x11 => Qos::Utility,
            0x09 => Qos::Background,
            _ => return None,
        })
    }

    /// Puts the calling thread in this class and returns the class it was in (`None` if it had none).
    pub fn set_current(self) -> Option<Qos> {
        let before = Self::current();
        unsafe { libc::pthread_set_qos_class_self_np(self.to_raw(), 0) };
        before
    }

    /// The calling thread's class, or `None` when it is unspecified.
    pub fn current() -> Option<Qos> {
        let mut class = libc::qos_class_t::QOS_CLASS_UNSPECIFIED;
        let mut priority = 0;
        let rc = unsafe { libc::pthread_get_qos_class_np(libc::pthread_self(), &mut class, &mut priority) };
        if rc != 0 { None } else { Self::from_raw(class as u32) }
    }

    /// Sets the class of a thread that is about to be created (`pthread_attr_t` from `pthread_attr_init`).
    ///
    /// # Safety
    /// `attr` must point to an initialized attribute object.
    pub unsafe fn apply_to_attr(self, attr: *mut libc::pthread_attr_t) {
        unsafe { libc::pthread_attr_set_qos_class_np(attr, self.to_raw(), 0) };
    }
}

#[cfg(not(target_vendor = "apple"))]
impl Qos {
    pub fn set_current(self) -> Option<Qos> {
        None
    }

    pub fn current() -> Option<Qos> {
        None
    }

    /// # Safety
    /// `attr` must point to an initialized attribute object.
    pub unsafe fn apply_to_attr(self, _attr: *mut libc::pthread_attr_t) {}
}

/// Same as `Qos::Utility.set_current()`: the class to run boot-window workers in, and the one callers should put
/// the thread that calls into a pool in while the device boots.
pub fn lower_current_thread_priority() {
    Qos::Utility.set_current();
}

static BOOT_DONE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Notes that the Metal device and the libraries registered at process start are made (`concorde_gpu::boot`, or the
/// front once it has its context): workers kept at `Utility` so as not to delay them may go up to [`after_boot`]'s
/// class from now on. `CONCORDE_POOL_QOS=utility` keeps everything at `Utility` (it never notes).
pub fn note_boot_done() {
    use std::sync::atomic::Ordering;
    if BOOT_DONE.load(Ordering::Relaxed) {
        return;
    }
    if std::env::var_os("CONCORDE_POOL_QOS").is_none_or(|v| v != "utility") && !BOOT_DONE.swap(true, Ordering::AcqRel) {
        crate::trace::mark("boot done: pools leave the utility class");
    }
}

/// Whether `note_boot_done` was called.
pub fn boot_done() -> bool {
    BOOT_DONE.load(std::sync::atomic::Ordering::Acquire)
}

/// The class for pool workers: `Utility` while the device boots (busy workers at a higher class delay it, see the
/// module comment), `UserInitiated` after it, where at `Utility` other processes' threads take the cores first (the
/// front's stages measured 10-15 ms slower at load 14-18, docs/SPEED.md).
pub fn after_boot() -> Qos {
    if let Some(q) = BESIDE.with(|b| b.get()) {
        return q;
    }
    if boot_done() { Qos::UserInitiated } else { Qos::Utility }
}

std::thread_local! {
    /// The class `after_boot` gives on this thread instead (`set_beside`).
    static BESIDE: std::cell::Cell<Option<Qos>> = const { std::cell::Cell::new(None) };
}

/// Puts the calling thread in `Utility` (`Some`) or back in `after_boot`'s class (`None`), and makes the pools it starts
/// meanwhile take that class: for a build that runs beside another one which must not wait for cores (a program's front
/// beside its proc-macro host's build, `concorde-driver` `pm`).
pub fn set_beside(beside: bool) {
    BESIDE.with(|b| b.set(beside.then_some(Qos::Utility)));
    after_boot().set_current();
}
