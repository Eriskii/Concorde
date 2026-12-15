//! The proc-macro server of a Concorde macro host (`docs/ARCHITECTURE.md`, "Proc macros"): compiled from source into
//! the host executable with `proc_macro` (the client side of its bridge) and the proc-macro crates, it owns the token
//! streams, spans and diagnostics of every expansion, and speaks rustc's 1.99.1 bridge to the macros. The compiler
//! sends each invocation over a pipe and gets the output back; only what needs the compiler (lexing text, span
//! positions) goes back over the pipe while a macro runs.

mod bridge;
mod lex;
mod methods;
mod print;
mod state;
mod stream;
mod tokens;
mod wire;

use state::{Cache, Scratch, Server};
use std::io::{ErrorKind, Read, Write};
use std::mem::ManuallyDrop;
use std::os::unix::io::FromRawFd;
use stream::{get_sp, get_stream, put_sp, put_stream};
use tokens::*;
use wire::{R, W};

/// Size of the reusable pipe read and write framing buffers (`64 KiB`).
const IO_BUF_CAP: usize = 64 << 10;

/// A macro of the host: proc-macro crate (index among the host's), kind (0 derive, 1 attribute, 2 function-like),
/// name, helper attributes of a derive, and its client.
pub struct Decl {
    pub krate: u32,
    pub kind: u8,
    pub name: &'static str,
    pub attrs: &'static [&'static str],
    pub run: bridge::RunFn,
}

/// The macros of one proc-macro crate, as its `__concorde_proc_macros` lists them.
pub fn add(
    decls: &mut Vec<Decl>,
    krate: u32,
) -> impl FnMut(u8, &'static str, &'static [&'static str], proc_macro::bridge::client::Client) + '_ {
    move |kind, name, attrs, client| {
        // SAFETY: `Client` is `#[repr(C)]` around its `extern "C" fn(BridgeConfig) -> Buffer`.
        let run: bridge::RunFn = unsafe { std::mem::transmute(client) };
        decls.push(Decl { krate, kind, name, attrs, run });
    }
}

/// The pipe to the compiler: requests on stdin (`fd 0`, buffered in 64 KiB chunks without `Stdin`'s 8 KiB mutex),
/// answers on the descriptor `CONCORDE_PM_OUT` names (stdout stays the macros' own, as rustc's).
struct Io {
    input: ManuallyDrop<std::fs::File>,
    out: std::fs::File,
    /// Reused 64 KiB framing buffer for single-syscall `write_all`.
    tx: W,
    /// 64 KiB read buffer for stdin so message headers and payloads share one `read` syscall.
    rx: Vec<u8>,
    rx_pos: usize,
    rx_len: usize,
    /// Reused reply buffer for `Server::ask_with`.
    ask_msg: Vec<u8>,
}

impl Io {
    fn send_frame(&mut self) {
        self.tx.finish_frame();
        self.out.write_all(self.tx.as_slice()).expect("proc-macro host: the compiler went away");
    }

    fn read_exact_buf(&mut self, dst: &mut [u8], eof_ok: bool) -> bool {
        let mut got = 0;
        while got < dst.len() {
            if self.rx_pos < self.rx_len {
                let take = (self.rx_len - self.rx_pos).min(dst.len() - got);
                wire::copy(self.rx.as_ptr() as usize + self.rx_pos, dst.as_mut_ptr() as usize + got, take);
                self.rx_pos += take;
                got += take;
                continue;
            }
            if dst.len() - got >= self.rx.len() {
                match self.input.read(&mut dst[got..]) {
                    Ok(0) => {
                        if eof_ok && got == 0 {
                            return false;
                        }
                        panic!("proc-macro host: a short message");
                    }
                    Ok(k) => got += k,
                    Err(e) if e.kind() == ErrorKind::Interrupted => {}
                    Err(_) => {
                        if eof_ok && got == 0 {
                            return false;
                        }
                        panic!("proc-macro host: a short message");
                    }
                }
            } else {
                match self.input.read(&mut self.rx) {
                    Ok(0) => {
                        if eof_ok && got == 0 {
                            return false;
                        }
                        panic!("proc-macro host: a short message");
                    }
                    Ok(k) => {
                        self.rx_pos = 0;
                        self.rx_len = k;
                    }
                    Err(e) if e.kind() == ErrorKind::Interrupted => {}
                    Err(_) => {
                        if eof_ok && got == 0 {
                            return false;
                        }
                        panic!("proc-macro host: a short message");
                    }
                }
            }
        }
        true
    }

    fn recv_into(&mut self, dst: &mut Vec<u8>) -> bool {
        let mut n = [0u8; 4];
        if !self.read_exact_buf(&mut n, true) {
            return false;
        }
        let len = u32::from_le_bytes(n) as usize;
        dst.resize(len, 0);
        self.read_exact_buf(dst, false);
        true
    }
}

/// Serves the compiler: says which macros there are, then expands what it asks for until it says to stop.
pub fn serve(decls: Vec<Decl>) {
    let fd: i32 = std::env::var("CONCORDE_PM_OUT").ok().and_then(|v| v.parse().ok()).unwrap_or(1);
    // SAFETY: fd 0 is stdin (never closed on drop thanks to `ManuallyDrop`), and `fd` was opened by the compiler.
    let input = ManuallyDrop::new(unsafe { std::fs::File::from_raw_fd(0) });
    let out = unsafe { std::fs::File::from_raw_fd(fd) };
    let mut io = Io {
        input,
        out,
        tx: W::with_capacity(IO_BUF_CAP),
        rx: vec![0u8; IO_BUF_CAP],
        rx_pos: 0,
        rx_len: 0,
        ask_msg: Vec::with_capacity(4096),
    };
    let mut cache = Cache::new();
    let mut scratch = Scratch::new();
    io.tx.begin_frame();
    io.tx.u8(b'D');
    io.tx.u32(decls.len() as u32);
    for d in &decls {
        io.tx.u32(d.krate);
        io.tx.u8(d.kind);
        io.tx.str(d.name);
        io.tx.u32(d.attrs.len() as u32);
        for a in d.attrs {
            io.tx.str(a);
        }
    }
    io.send_frame();
    let log = std::env::var_os("CONCORDE_PM_LOG").is_some();
    let mut env: Vec<(String, String)> = vec![];
    // Keys of the active crate's environment (`b'K'`), tracked so switching crates unsets stale keys.
    let mut crate_keys: Vec<String> = vec![];
    let mut msg: Vec<u8> = Vec::with_capacity(IO_BUF_CAP);
    while io.recv_into(&mut msg) {
        let mut r = R::new(&msg);
        match r.u8() {
            b'V' => {
                let n = r.u32();
                env = (0..n).map(|_| (r.str().to_string(), r.str().to_string())).collect();
            }
            b'K' => {
                let n = r.u32();
                let mut next: Vec<(String, String)> = Vec::with_capacity(n as usize);
                for _ in 0..n {
                    next.push((r.str().to_string(), r.str().to_string()));
                }
                for old in &crate_keys {
                    if !next.iter().any(|e| &e.0 == old) {
                        std::env::remove_var(old);
                    }
                }
                crate_keys.clear();
                for (k, v) in &next {
                    std::env::set_var(k, v);
                    crate_keys.push(k.clone());
                }
            }
            b'E' => {
                let d = &decls[r.u32() as usize];
                let t = std::time::Instant::now();
                reset_text();
                let (def, call, mixed) = (get_sp(&mut r), get_sp(&mut r), get_sp(&mut r));
                let attr = if r.bool() { Some(get_stream(&mut r)) } else { None };
                let input = get_stream(&mut r);
                let decode = t.elapsed();
                let sent_bytes = expand(&mut io, &env, &mut cache, &mut scratch, d.run, [def, call, mixed], attr, input, log);
                if log {
                    eprintln!(
                        "[host] input decoded {:.3} ms, output sent ({sent_bytes} bytes)",
                        decode.as_secs_f64() * 1e3,
                    );
                }
            }
            _ => return,
        }
    }
}

/// One expansion: runs the client on the inputs, encodes its answer (`O`: output stream or panic message, plus
/// diagnostics) directly into `io.tx`, and flushes in a single `write_all` syscall.
#[allow(clippy::too_many_arguments)]
fn expand(
    io: &mut Io,
    env: &[(String, String)],
    cache: &mut Cache,
    scratch: &mut Scratch,
    run: bridge::RunFn,
    g: [Sp; 3],
    attr: Option<Ts>,
    input: Ts,
    log: bool,
) -> usize {
    scratch.reset();
    let t0 = std::time::Instant::now();
    let out = {
        let mut s = Server::new(io, env, cache, scratch, g[1], log);
        let mut w = W::with_capacity(64);
        for x in g {
            let h = s.span(x);
            w.u32(h);
        }
        if let Some(a) = attr {
            let h = s.ts(a);
            w.u32(h);
        }
        let h = s.ts(input);
        w.u32(h);
        let out = bridge::run(run, w.into_vec(), &mut s);
        if let Some(st) = &s.stats {
            let (calls, ns): (u64, u64) = (st.calls.iter().sum(), st.ns.iter().sum());
            let mut top: Vec<usize> = (0..32).filter(|&m| st.calls[m] > 0).collect();
            top.sort_by_key(|&m| std::cmp::Reverse(st.ns[m]));
            let parts: Vec<String> = top
                .iter()
                .take(6)
                .map(|&m| format!("m{m} {}x {:.2} ms", st.calls[m], st.ns[m] as f64 / 1e6))
                .collect();
            eprintln!(
                "[host] {:.3} ms in the macro, {calls} bridge calls {:.3} ms in the server: {}",
                t0.elapsed().as_secs_f64() * 1e3,
                ns as f64 / 1e6,
                parts.join(", ")
            );
        }
        out
    };
    let t1 = std::time::Instant::now();
    let mut r = R::new(out.bytes());
    io.tx.begin_frame();
    io.tx.u8(b'O');
    if r.u8() == 0 {
        io.tx.u8(0);
        let ts = if r.u8() == 0 {
            let h = r.u32();
            scratch.try_take_stream(h).expect("proc-macro host: invalid output stream handle")
        } else {
            empty()
        };
        put_stream(&mut io.tx, &ts);
        recycle_ts(ts);
    } else {
        io.tx.u8(1);
        io.tx.opt_str(r.opt_str());
    }
    io.tx.u32(scratch.diags.len() as u32);
    for d in &scratch.diags {
        io.tx.u8(d.level);
        io.tx.str(&d.msg);
        io.tx.u32(d.spans.len() as u32);
        for sp in &d.spans {
            put_sp(&mut io.tx, *sp);
        }
    }
    let payload_len = io.tx.len() - 4;
    io.send_frame();
    if log {
        eprintln!("[host] output encoded+sent {:.3} ms", t1.elapsed().as_secs_f64() * 1e3);
    }
    payload_len
}
