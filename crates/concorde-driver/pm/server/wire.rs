//! Little-endian encoding shared by the bridge (`proc_macro::bridge::rpc`: `u8`, `u32`, `usize` as 8 bytes, `bool`
//! as a byte, `&str` as its length then its bytes, enums as a tag byte) and the pipe to the compiler, which uses the
//! same encoding with its own messages (`docs/ARCHITECTURE.md`, "Proc macros").
//!
//! Every bridge call goes through these, so they are written for the host's code generator: a buffer of their own
//! (pointer, length, capacity) written and read through raw addresses, bytes stored one by one, no `Vec` methods,
//! slice indexing or `copy_nonoverlapping` on the way (each a chain of calls in a debug build of std: 10-50x a store).

use std::marker::PhantomData;
use std::mem::ManuallyDrop;

/// A growing message.
pub struct W {
    p: *mut u8,
    len: usize,
    cap: usize,
}

impl Drop for W {
    fn drop(&mut self) {
        if self.cap > 0 {
            // SAFETY: `p` and `cap` are a `Vec<u8>`'s allocation (`with_capacity`, `grow`).
            unsafe { drop(Vec::from_raw_parts(self.p, 0, self.cap)) };
        }
    }
}

impl W {
    pub fn new() -> W {
        W::with_capacity(64)
    }

    pub fn with_capacity(n: usize) -> W {
        let mut v = ManuallyDrop::new(Vec::<u8>::with_capacity(n.max(64)));
        W { p: v.as_mut_ptr(), len: 0, cap: v.capacity() }
    }

    /// A message with no buffer yet (nothing allocated).
    pub fn none() -> W {
        W { p: std::ptr::NonNull::<u8>::dangling().as_ptr(), len: 0, cap: 0 }
    }

    pub fn len(&self) -> usize {
        self.len
    }

    /// Empty again, its buffer kept.
    pub fn clear(&mut self) {
        self.len = 0;
    }

    pub fn as_slice(&self) -> &[u8] {
        // SAFETY: `len` bytes are written at `p`.
        unsafe { std::slice::from_raw_parts(self.p, self.len) }
    }

    pub fn into_vec(self) -> Vec<u8> {
        if self.cap == 0 {
            return Vec::new();
        }
        let w = ManuallyDrop::new(self);
        // SAFETY: as `drop`, with the `len` bytes written.
        unsafe { Vec::from_raw_parts(w.p, w.len, w.cap) }
    }

    #[cold]
    fn grow(&mut self, n: usize) {
        let cap = (self.cap * 2).max(self.len + n).max(64);
        let mut v = ManuallyDrop::new(Vec::<u8>::with_capacity(cap));
        // SAFETY: both allocations hold at least `len` bytes; the old one (if any) is freed as the `Vec` it was.
        unsafe {
            std::ptr::copy_nonoverlapping(self.p, v.as_mut_ptr(), self.len);
            if self.cap > 0 {
                drop(Vec::from_raw_parts(self.p, 0, self.cap));
            }
        }
        self.p = v.as_mut_ptr();
        self.cap = v.capacity();
    }

    /// The address of the next `n` bytes, which the caller writes (`len` moves past them).
    fn room(&mut self, n: usize) -> usize {
        if self.cap - self.len < n {
            self.grow(n);
        }
        let a = self.p as usize + self.len;
        self.len += n;
        a
    }

    pub fn u8(&mut self, v: u8) {
        let a = self.room(1);
        // SAFETY: `room` made the byte.
        unsafe { *(a as *mut u8) = v };
    }

    pub fn bool(&mut self, v: bool) {
        self.u8(v as u8);
    }

    pub fn u32(&mut self, v: u32) {
        let a = self.room(4);
        // SAFETY: `room` made the bytes.
        unsafe {
            *(a as *mut u8) = v as u8;
            *((a + 1) as *mut u8) = (v >> 8) as u8;
            *((a + 2) as *mut u8) = (v >> 16) as u8;
            *((a + 3) as *mut u8) = (v >> 24) as u8;
        }
    }

    pub fn usize(&mut self, v: usize) {
        self.u32(v as u32);
        self.u32((v as u64 >> 32) as u32);
    }

    /// Bytes as they are, without a length.
    pub fn raw(&mut self, b: &[u8]) {
        let n = b.len();
        let a = self.room(n);
        copy(b.as_ptr() as usize, a, n);
    }

    /// Bytes as a string's are encoded: their length, then themselves.
    pub fn bytes(&mut self, b: &[u8]) {
        self.usize(b.len());
        self.raw(b);
    }

    pub fn str(&mut self, s: &str) {
        self.bytes(s.as_bytes());
    }

    /// `Option<&str>` as the bridge encodes it: `Some` is tag 0.
    pub fn opt_str(&mut self, s: Option<&str>) {
        match s {
            Some(s) => {
                self.u8(0);
                self.str(s);
            }
            None => self.u8(1),
        }
    }
}

/// Copies `n` bytes from address `src` to address `dst` (not overlapping): short runs one byte at a time.
pub fn copy(src: usize, dst: usize, n: usize) {
    if n > 64 {
        // SAFETY: the callers' ranges are valid and apart.
        unsafe { std::ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, n) };
        return;
    }
    let mut i = 0;
    while i < n {
        // SAFETY: as above.
        unsafe { *((dst + i) as *mut u8) = *((src + i) as *const u8) };
        i += 1;
    }
}

/// A message being read. Reading past its end panics (a malformed message is a bug of one side).
pub struct R<'a> {
    p: usize,
    pub pos: usize,
    n: usize,
    _b: PhantomData<&'a [u8]>,
}

impl<'a> R<'a> {
    pub fn new(b: &'a [u8]) -> R<'a> {
        R { p: b.as_ptr() as usize, pos: 0, n: b.len(), _b: PhantomData }
    }

    /// The address of the next `k` bytes (`pos` moves past them).
    fn take(&mut self, k: usize) -> usize {
        if self.n - self.pos < k {
            panic!("proc-macro bridge: a short message");
        }
        let a = self.p + self.pos;
        self.pos += k;
        a
    }

    pub fn u8(&mut self) -> u8 {
        let a = self.take(1);
        // SAFETY: `take` checked the byte is in the message.
        unsafe { *(a as *const u8) }
    }

    pub fn bool(&mut self) -> bool {
        self.u8() != 0
    }

    pub fn u32(&mut self) -> u32 {
        let a = self.take(4);
        // SAFETY: as `u8`.
        unsafe {
            *(a as *const u8) as u32
                | (*((a + 1) as *const u8) as u32) << 8
                | (*((a + 2) as *const u8) as u32) << 16
                | (*((a + 3) as *const u8) as u32) << 24
        }
    }

    pub fn usize(&mut self) -> usize {
        let lo = self.u32() as u64;
        let hi = self.u32() as u64;
        (lo | hi << 32) as usize
    }

    /// Bytes as a string's are encoded: their length, then themselves.
    pub fn bytes(&mut self) -> &'a [u8] {
        let n = self.usize();
        let a = self.take(n);
        // SAFETY: `take` checked the range is in the message, which lives for `'a`.
        unsafe { std::slice::from_raw_parts(a as *const u8, n) }
    }

    /// A string: the bridge's and the compiler's strings are Rust strings, so their bytes are UTF-8.
    pub fn str(&mut self) -> &'a str {
        // SAFETY: both sides encode `&str`s.
        unsafe { std::str::from_utf8_unchecked(self.bytes()) }
    }

    /// `Option<&str>` as the bridge encodes it.
    pub fn opt_str(&mut self) -> Option<&'a str> {
        if self.u8() == 0 {
            Some(self.str())
        } else {
            None
        }
    }
}
