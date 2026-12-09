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
