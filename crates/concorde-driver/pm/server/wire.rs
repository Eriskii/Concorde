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

    /// Ensures room for at least `n` more bytes without reallocating on subsequent writes.
    pub fn reserve(&mut self, n: usize) {
        if self.cap - self.len < n {
            self.grow(n);
        }
    }

    /// Resets the buffer and reserves a 4-byte little-endian length prefix for a single-syscall framed write.
    pub fn begin_frame(&mut self) {
        self.len = 0;
        let _ = self.room(4);
    }

    /// Patches the 4-byte length prefix reserved by `begin_frame` with the payload byte length (`self.len - 4`).
    pub fn finish_frame(&mut self) {
        let n = (self.len - 4) as u32;
        let a = self.p as usize;
        // SAFETY: `begin_frame` reserved at least 4 bytes at `Vec`-aligned `self.p`.
        #[cfg(target_endian = "little")]
        if (a & 3) == 0 {
            unsafe { *(a as *mut u32) = n };
            return;
        }
        unsafe {
            *(a as *mut u8) = n as u8;
            *((a + 1) as *mut u8) = (n >> 8) as u8;
            *((a + 2) as *mut u8) = (n >> 16) as u8;
            *((a + 3) as *mut u8) = (n >> 24) as u8;
        }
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

    pub fn u32x4(&mut self, v0: u32, v1: u32, v2: u32, v3: u32) {
        let a = self.room(16);
        // SAFETY: `room` made 16 bytes.
        unsafe {
            *(a as *mut u8) = v0 as u8;
            *((a + 1) as *mut u8) = (v0 >> 8) as u8;
            *((a + 2) as *mut u8) = (v0 >> 16) as u8;
            *((a + 3) as *mut u8) = (v0 >> 24) as u8;
            *((a + 4) as *mut u8) = v1 as u8;
            *((a + 5) as *mut u8) = (v1 >> 8) as u8;
            *((a + 6) as *mut u8) = (v1 >> 16) as u8;
            *((a + 7) as *mut u8) = (v1 >> 24) as u8;
            *((a + 8) as *mut u8) = v2 as u8;
            *((a + 9) as *mut u8) = (v2 >> 8) as u8;
            *((a + 10) as *mut u8) = (v2 >> 16) as u8;
            *((a + 11) as *mut u8) = (v2 >> 24) as u8;
            *((a + 12) as *mut u8) = v3 as u8;
            *((a + 13) as *mut u8) = (v3 >> 8) as u8;
            *((a + 14) as *mut u8) = (v3 >> 16) as u8;
            *((a + 15) as *mut u8) = (v3 >> 24) as u8;
        }
    }

    pub fn usize(&mut self, v: usize) {
        let a = self.room(8);
        let v = v as u64;
        // SAFETY: `room` made 8 bytes.
        unsafe {
            *(a as *mut u8) = v as u8;
            *((a + 1) as *mut u8) = (v >> 8) as u8;
            *((a + 2) as *mut u8) = (v >> 16) as u8;
            *((a + 3) as *mut u8) = (v >> 24) as u8;
            *((a + 4) as *mut u8) = (v >> 32) as u8;
            *((a + 5) as *mut u8) = (v >> 40) as u8;
            *((a + 6) as *mut u8) = (v >> 48) as u8;
            *((a + 7) as *mut u8) = (v >> 56) as u8;
        }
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

    /// Encodes a client `Punct` tree (`tag=1, ch, joint, span_h`) in a single 7-byte `room(7)` write.
    pub fn put_punct_raw(&mut self, ch: u8, joint: bool, span_h: u32) {
        let a = self.room(7);
        // SAFETY: `room(7)` reserved 7 bytes at `a`.
        unsafe {
            *(a as *mut u8) = 1;
            *((a + 1) as *mut u8) = ch;
            *((a + 2) as *mut u8) = joint as u8;
            *((a + 3) as *mut u8) = span_h as u8;
            *((a + 4) as *mut u8) = (span_h >> 8) as u8;
            *((a + 5) as *mut u8) = (span_h >> 16) as u8;
            *((a + 6) as *mut u8) = (span_h >> 24) as u8;
        }
    }

    /// Encodes a client `Group` tree (`tag=0, delim, Some=0, stream_h, open, close, entire`) in a single `room(19)`.
    pub fn put_group_raw(&mut self, delim: u8, stream_h: u32, open: u32, close: u32, entire: u32) {
        let a = self.room(19);
        // SAFETY: `room(19)` reserved 19 bytes at `a`.
        unsafe {
            *(a as *mut u8) = 0;
            *((a + 1) as *mut u8) = delim;
            *((a + 2) as *mut u8) = 0;
            *((a + 3) as *mut u8) = stream_h as u8;
            *((a + 4) as *mut u8) = (stream_h >> 8) as u8;
            *((a + 5) as *mut u8) = (stream_h >> 16) as u8;
            *((a + 6) as *mut u8) = (stream_h >> 24) as u8;
            *((a + 7) as *mut u8) = open as u8;
            *((a + 8) as *mut u8) = (open >> 8) as u8;
            *((a + 9) as *mut u8) = (open >> 16) as u8;
            *((a + 10) as *mut u8) = (open >> 24) as u8;
            *((a + 11) as *mut u8) = close as u8;
            *((a + 12) as *mut u8) = (close >> 8) as u8;
            *((a + 13) as *mut u8) = (close >> 16) as u8;
            *((a + 14) as *mut u8) = (close >> 24) as u8;
            *((a + 15) as *mut u8) = entire as u8;
            *((a + 16) as *mut u8) = (entire >> 8) as u8;
            *((a + 17) as *mut u8) = (entire >> 16) as u8;
            *((a + 18) as *mut u8) = (entire >> 24) as u8;
        }
    }
}

/// Copies `n` bytes from address `src` to address `dst` (not overlapping): 8-byte words when both pointers are
/// 8-byte aligned (all `Buffer::rewrite` bridge replies), falling back to single-byte tail/unaligned copies.
pub fn copy(src: usize, dst: usize, n: usize) {
    if n > 64 {
        // SAFETY: the callers' ranges are valid and apart.
        unsafe { std::ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, n) };
        return;
    }
    let mut i = 0;
    if ((src | dst) & 7) == 0 {
        while i + 8 <= n {
            // SAFETY: both pointers are 8-byte aligned and in bounds.
            unsafe { *((dst + i) as *mut u64) = *((src + i) as *const u64) };
            i += 8;
        }
    }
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

    pub fn u32x4(&mut self) -> [u32; 4] {
        let a = self.take(16);
        // SAFETY: `take` checked 16 bytes are in the message.
        unsafe {
            let v0 = *(a as *const u8) as u32
                | (*((a + 1) as *const u8) as u32) << 8
                | (*((a + 2) as *const u8) as u32) << 16
                | (*((a + 3) as *const u8) as u32) << 24;
            let v1 = *((a + 4) as *const u8) as u32
                | (*((a + 5) as *const u8) as u32) << 8
                | (*((a + 6) as *const u8) as u32) << 16
                | (*((a + 7) as *const u8) as u32) << 24;
            let v2 = *((a + 8) as *const u8) as u32
                | (*((a + 9) as *const u8) as u32) << 8
                | (*((a + 10) as *const u8) as u32) << 16
                | (*((a + 11) as *const u8) as u32) << 24;
            let v3 = *((a + 12) as *const u8) as u32
                | (*((a + 13) as *const u8) as u32) << 8
                | (*((a + 14) as *const u8) as u32) << 16
                | (*((a + 15) as *const u8) as u32) << 24;
            [v0, v1, v2, v3]
        }
    }

    pub fn usize(&mut self) -> usize {
        let a = self.take(8);
        // SAFETY: `take` checked 8 bytes are in the message.
        unsafe {
            let lo = *(a as *const u8) as u64
                | (*((a + 1) as *const u8) as u64) << 8
                | (*((a + 2) as *const u8) as u64) << 16
                | (*((a + 3) as *const u8) as u64) << 24;
            let hi = *((a + 4) as *const u8) as u64
                | (*((a + 5) as *const u8) as u64) << 8
                | (*((a + 6) as *const u8) as u64) << 16
                | (*((a + 7) as *const u8) as u64) << 24;
            (lo | hi << 32) as usize
        }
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
