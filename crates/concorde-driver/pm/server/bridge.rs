//! The C-ABI side of `proc_macro::bridge` (1.99.1): `Buffer`, `Closure` and `BridgeConfig` laid out as the client's
//! `#[repr(C)]` types are, so the server calls a macro's `Client` (a `#[repr(C)]` struct holding one
//! `extern "C" fn(BridgeConfig) -> Buffer`) without `proc_macro::bridge::server`. The bridge is made for exactly this:
//! two sides that agree only on these layouts and the byte encoding (`proc_macro/src/bridge/mod.rs`).

use std::mem::{self, ManuallyDrop};

#[repr(C)]
pub struct Buffer {
    data: *mut u8,
    len: usize,
    capacity: usize,
    reserve: extern "C" fn(Buffer, usize) -> Buffer,
    drop: extern "C" fn(Buffer),
}

extern "C" fn reserve(b: Buffer, additional: usize) -> Buffer {
    let mut v = to_vec(b);
    v.reserve(additional);
    Buffer::from_vec(v)
}

extern "C" fn drop_buf(b: Buffer) {
    mem::drop(to_vec(b));
}

/// Only for a buffer made by `Buffer::from_vec` (this side's allocator and functions).
fn to_vec(b: Buffer) -> Vec<u8> {
    let b = ManuallyDrop::new(b);
    // SAFETY: `b` came from `from_vec`'s `Vec` and was not touched since but through `reserve`.
    unsafe { Vec::from_raw_parts(b.data, b.len, b.capacity) }
}

impl Buffer {
    pub fn from_vec(v: Vec<u8>) -> Buffer {
        let mut v = ManuallyDrop::new(v);
        Buffer { data: v.as_mut_ptr(), len: v.len(), capacity: v.capacity(), reserve, drop: drop_buf }
    }

    pub fn bytes(&self) -> &[u8] {
        // SAFETY: the owner keeps `len` bytes at `data`.
        unsafe { std::slice::from_raw_parts(self.data, self.len) }
    }

    /// `bytes` written over this buffer's contents with its own functions (the client's buffer stays the client's).
    pub fn rewrite(mut self, bytes: &[u8]) -> Buffer {
        self.len = 0;
        if bytes.len() > self.capacity {
            let b = mem::replace(&mut self, Buffer::from_vec(Vec::new()));
            let r = b.reserve;
            self = r(b, bytes.len());
        }
        super::wire::copy(bytes.as_ptr() as usize, self.data as usize, bytes.len());
        self.len = bytes.len();
        self
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        let b = mem::replace(self, Buffer { data: std::ptr::null_mut(), len: 0, capacity: 0, reserve, drop: noop });
        (b.drop)(b);
    }
}

extern "C" fn noop(b: Buffer) {
    mem::forget(b);
}

#[repr(C)]
pub struct Closure {
    call: extern "C" fn(*mut u8, Buffer) -> Buffer,
    env: *mut u8,
}

#[repr(C)]
pub struct BridgeConfig {
    input: Buffer,
    dispatch: Closure,
    force_show_panics: bool,
}

/// The `run` function of a `proc_macro::bridge::client::Client`.
pub type RunFn = extern "C" fn(BridgeConfig) -> Buffer;

/// What serves the client's requests: one encoded request in, one encoded `Result<_, PanicMessage>` out (valid until
/// the next request).
pub trait Dispatch {
    fn dispatch(&mut self, req: &[u8]) -> &[u8];
}

extern "C" fn call<D: Dispatch>(env: *mut u8, buf: Buffer) -> Buffer {
    // SAFETY: `env` is the `&mut D` `run` was given, alive for the whole call.
    let d = unsafe { &mut *(env as *mut D) };
    // Never unwind across `extern "C"` (which aborts with SIGABRT); encode any server panic as `Err(PanicMessage)`.
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
        let reply = d.dispatch(buf.bytes());
        buf.rewrite(reply)
    })) {
        Ok(out) => out,
        Err(p) => {
            let msg = if let Some(s) = p.downcast_ref::<&'static str>() {
                *s
            } else if let Some(s) = p.downcast_ref::<String>() {
                s.as_str()
            } else {
                "proc-macro server panicked"
            };
            let mut w = super::wire::W::with_capacity(16 + msg.len());
            w.u8(1);
            w.opt_str(Some(msg));
            Buffer::from_vec(w.into_vec())
        }
    }
}

/// Runs the client `run` on `input` (the encoded `(ExpnGlobals, inputs)`), serving its requests with `d`; returns the
/// encoded `Result<TokenStream, PanicMessage>` buffer directly (zero copy).
pub fn run<D: Dispatch>(run: RunFn, input: Vec<u8>, d: &mut D) -> Buffer {
    let cfg = BridgeConfig {
        input: Buffer::from_vec(input),
        dispatch: Closure { call: call::<D>, env: d as *mut D as *mut u8 },
        force_show_panics: false,
    };
    run(cfg)
}
