//! Unchecked shared views for data that the threads of one job partition among themselves.

use std::cell::UnsafeCell;

/// A pointer and length that several threads may use at once: the caller promises that writes to one element never
/// race with other accesses to it (disjoint ranges, or ordering through a barrier or an acquire/release pair).
pub struct RawSlice<T> {
    ptr: *mut T,
    len: usize,
}

impl<T> Clone for RawSlice<T> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T> Copy for RawSlice<T> {}
// SAFETY: see the type docs; the type itself is just an address.
unsafe impl<T: Send> Send for RawSlice<T> {}
unsafe impl<T: Send> Sync for RawSlice<T> {}

impl<T: Copy> RawSlice<T> {
    /// A view of `len` elements at `ptr`. The memory must outlive every use of the view.
    pub fn new(ptr: *mut T, len: usize) -> Self {
        Self { ptr, len }
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn as_ptr(&self) -> *mut T {
        self.ptr
    }

    /// Reads element `i` (bounds-checked).
    ///
    /// # Safety
    /// No other thread writes element `i` concurrently.
    #[inline(always)]
    pub unsafe fn get(&self, i: usize) -> T {
        assert!(i < self.len);
        unsafe { *self.ptr.add(i) }
    }

    /// Writes element `i` (bounds-checked).
    ///
    /// # Safety
    /// No other thread accesses element `i` concurrently.
    #[inline(always)]
    pub unsafe fn set(&self, i: usize, v: T) {
        assert!(i < self.len);
        unsafe { *self.ptr.add(i) = v }
    }

    /// Reads element `i`, which the caller has checked to be in bounds.
    ///
    /// # Safety
    /// `i < len`, and no other thread writes element `i` concurrently.
    #[inline(always)]
    pub unsafe fn get_unchecked(&self, i: usize) -> T {
        debug_assert!(i < self.len);
        unsafe { *self.ptr.add(i) }
    }

    /// Writes element `i`, which the caller has checked to be in bounds.
    ///
    /// # Safety
    /// `i < len`, and no other thread accesses element `i` concurrently.
    #[inline(always)]
    pub unsafe fn set_unchecked(&self, i: usize, v: T) {
        debug_assert!(i < self.len);
        unsafe { *self.ptr.add(i) = v }
    }

    /// Elements `lo..hi` as a shared slice.
    ///
    /// # Safety
    /// No other thread writes the range while the slice is alive.
    #[inline(always)]
    pub unsafe fn slice<'a>(&self, lo: usize, hi: usize) -> &'a [T] {
        assert!(lo <= hi && hi <= self.len);
        unsafe { std::slice::from_raw_parts(self.ptr.add(lo), hi - lo) }
    }

    /// Elements `lo..hi` as a mutable slice.
    ///
    /// # Safety
    /// No other thread accesses the range while the slice is alive.
    #[inline(always)]
    pub unsafe fn slice_mut<'a>(&self, lo: usize, hi: usize) -> &'a mut [T] {
        assert!(lo <= hi && hi <= self.len);
        unsafe { std::slice::from_raw_parts_mut(self.ptr.add(lo), hi - lo) }
    }

    /// The whole range as a shared slice.
    ///
    /// # Safety
    /// No other thread writes anything while the slice is alive.
    pub unsafe fn all<'a>(&self) -> &'a [T] {
        unsafe { self.slice(0, self.len) }
    }
}

impl<const N: usize> RawSlice<[u32; N]> {
    /// Word `k` of record `i`.
    ///
    /// # Safety
    /// No other thread writes record `i` concurrently.
    #[inline(always)]
    pub unsafe fn word(&self, i: usize, k: usize) -> u32 {
        assert!(i < self.len && k < N);
        unsafe { *self.ptr.add(i).cast::<u32>().add(k) }
    }

    /// Sets word `k` of record `i`.
    ///
    /// # Safety
    /// No other thread accesses record `i` concurrently.
    #[inline(always)]
    pub unsafe fn set_word(&self, i: usize, k: usize, v: u32) {
        assert!(i < self.len && k < N);
        unsafe { *self.ptr.add(i).cast::<u32>().add(k) = v }
    }

    /// Word `k` of record `i` as an atomic, for words that another thread may write concurrently (a chunk unit
    /// sets flags and payload on the record of its owner).
    ///
    /// # Safety
    /// Every concurrent access to this word goes through this accessor.
    #[inline(always)]
    pub unsafe fn atomic_word(&self, i: usize, k: usize) -> &std::sync::atomic::AtomicU32 {
        assert!(i < self.len && k < N);
        unsafe { &*self.ptr.add(i).cast::<u32>().add(k).cast::<std::sync::atomic::AtomicU32>() }
    }
}

/// A value only its owner thread touches while jobs run in parallel; others read it after a barrier.
pub struct Owned<T>(UnsafeCell<T>);

// SAFETY: access is partitioned by the phase structure of the job (owner-only between barriers).
unsafe impl<T: Send> Sync for Owned<T> {}

impl<T> Owned<T> {
    pub fn new(v: T) -> Self {
        Self(UnsafeCell::new(v))
    }

    /// # Safety
    /// The caller must be the owner thread, or all owners must be waiting at a barrier.
    #[allow(clippy::mut_from_ref)]
    pub unsafe fn get(&self) -> &mut T {
        unsafe { &mut *self.0.get() }
    }
}
