//! A lock that never allocates, for the process allocator (`crate::big`, `crate::small`): `std::sync::Mutex` on
//! macOS boxes its `pthread_mutex_t` on first use, an allocation that would re-enter the allocator that is taking
//! the lock. This is `os_unfair_lock`, statically initialized.

use std::cell::UnsafeCell;
use std::ops::{Deref, DerefMut};

pub struct RawLock<T> {
    lock: UnsafeCell<libc::os_unfair_lock>,
    value: UnsafeCell<T>,
}

// SAFETY: the value is only reached through a guard, which holds the lock.
unsafe impl<T: Send> Sync for RawLock<T> {}
unsafe impl<T: Send> Send for RawLock<T> {}

impl<T> RawLock<T> {
    pub const fn new(value: T) -> Self {
        Self { lock: UnsafeCell::new(libc::OS_UNFAIR_LOCK_INIT), value: UnsafeCell::new(value) }
    }

    /// The value without the lock, for a reader that knows no other thread runs (`crate::exit`, with every other
    /// thread suspended): a thread may have stopped in the middle of an update, so the value may be inconsistent.
    pub fn unlocked(&self) -> *const T {
        self.value.get()
    }

    pub fn lock(&self) -> RawGuard<'_, T> {
        // SAFETY: a valid lock, never moved while shared (it lives in a static or behind a reference).
        unsafe { libc::os_unfair_lock_lock(self.lock.get()) };
        RawGuard { l: self }
    }
}

pub struct RawGuard<'a, T> {
    l: &'a RawLock<T>,
}

impl<T> Deref for RawGuard<'_, T> {
    type Target = T;
    fn deref(&self) -> &T {
        // SAFETY: the guard holds the lock.
        unsafe { &*self.l.value.get() }
    }
}

impl<T> DerefMut for RawGuard<'_, T> {
    fn deref_mut(&mut self) -> &mut T {
        // SAFETY: the guard holds the lock.
        unsafe { &mut *self.l.value.get() }
    }
}

impl<T> Drop for RawGuard<'_, T> {
    fn drop(&mut self) {
        // SAFETY: this thread holds the lock.
        unsafe { libc::os_unfair_lock_unlock(self.l.lock.get()) };
    }
}
