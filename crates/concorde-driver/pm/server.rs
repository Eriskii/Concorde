//! The proc-macro server of a Concorde macro host (`docs/ARCHITECTURE.md`, "Proc macros"): compiled from source into
//! the host executable with `proc_macro` (the client side of its bridge) and the proc-macro crates, it owns the token
//! streams, spans and diagnostics of every expansion, and speaks rustc's 1.99.1 bridge to the macros. The compiler
//! sends each invocation over a pipe and gets the output back; only what needs the compiler (lexing text, span
//! positions) goes back over the pipe while a macro runs.

mod bridge;
mod methods;
mod print;
mod state;
mod stream;
mod tokens;
mod wire;

use state::{Cache, Server};
use std::io::{Read, Write};
use stream::{get_sp, get_stream, put_sp, put_stream};
use tokens::*;
use wire::{R, W};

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

/// The pipe to the compiler: requests on stdin, answers on the descriptor `CONCORDE_PM_OUT` names (stdout stays the
/// macros' own, as rustc's).
struct Io {
    input: std::io::Stdin,
    out: std::fs::File,
    /// Reused framing buffer for `send` / `send_tagged` (avoids allocating a fresh buffer per IPC message).
    tx: W,
}

impl Io {
    fn send(&mut self, w: &W) {
        self.tx.clear();
        self.tx.u32(w.len() as u32);
        self.tx.raw(w.as_slice());
        self.out.write_all(self.tx.as_slice()).expect("proc-macro host: the compiler went away");
    }

    fn send_tagged(&mut self, tag: u8, w: &W) {
        self.tx.clear();
        self.tx.u32((w.len() + 1) as u32);
        self.tx.u8(tag);
        self.tx.raw(w.as_slice());
        self.out.write_all(self.tx.as_slice()).expect("proc-macro host: the compiler went away");
    }

    fn recv(&mut self) -> Vec<u8> {
        let mut n = [0u8; 4];
        let mut inp = self.input.lock();
        if inp.read_exact(&mut n).is_err() {
            std::process::exit(0);
        }
        let mut b = vec![0u8; u32::from_le_bytes(n) as usize];
        inp.read_exact(&mut b).expect("proc-macro host: a short message");
        b
    }
}

/// Serves the compiler: says which macros there are, then expands what it asks for until it says to stop.
pub fn serve(decls: Vec<Decl>) {
    let fd: i32 = std::env::var("CONCORDE_PM_OUT").ok().and_then(|v| v.parse().ok()).unwrap_or(1);
    // SAFETY: the compiler opened `fd` for this process to write its answers to.
    let out = unsafe { <std::fs::File as std::os::unix::io::FromRawFd>::from_raw_fd(fd) };
    let mut io = Io { input: std::io::stdin(), out, tx: W::with_capacity(1 << 12) };
    let mut cache = Cache::new();
    let mut w = W::new();
    w.u8(b'D');
    w.u32(decls.len() as u32);
    for d in &decls {
        w.u32(d.krate);
        w.u8(d.kind);
        w.str(d.name);
        w.u32(d.attrs.len() as u32);
        for a in d.attrs {
            w.str(a);
        }
    }
    io.send(&w);
    let log = std::env::var_os("CONCORDE_PM_LOG").is_some();
    let mut env: Vec<(String, String)> = vec![];
    // Keys of the active crate's environment (`b'K'`), tracked so switching crates unsets stale keys.
    let mut crate_keys: Vec<String> = vec![];
    loop {
        let m = io.recv();
        let mut r = R::new(&m);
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
                let reply = expand(&mut io, &env, &mut cache, d.run, [def, call, mixed], attr, input);
                let t = std::time::Instant::now();
                io.send(&reply);
                if log {
                    eprintln!(
                        "[host] input decoded {:.3} ms, output sent {:.3} ms ({} bytes)",
                        decode.as_secs_f64() * 1e3,
                        t.elapsed().as_secs_f64() * 1e3,
                        reply.len()
                    );
                }
            }
            _ => return,
        }
    }
}

/// One expansion: the client run on the inputs, its answer for the compiler (`O`: the output stream or the panic's
/// message, then the diagnostics).
fn expand(
    io: &mut Io,
    env: &[(String, String)],
    cache: &mut Cache,
    run: bridge::RunFn,
    g: [Sp; 3],
    attr: Option<Ts>,
    input: Ts,
) -> W {
    let mut s = Server::new(io, env, cache, g[1]);
    let t0 = std::time::Instant::now();
    let mut w = W::new();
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
        let parts: Vec<String> =
            top.iter().take(6).map(|&m| format!("m{m} {}x {:.2} ms", st.calls[m], st.ns[m] as f64 / 1e6)).collect();
        eprintln!(
            "[host] {:.3} ms in the macro, {calls} bridge calls {:.3} ms in the server: {}",
            t0.elapsed().as_secs_f64() * 1e3,
            ns as f64 / 1e6,
            parts.join(", ")
        );
    }
    let t1 = std::time::Instant::now();
    let mut r = R::new(&out);
    let mut w = W::new();
    w.u8(b'O');
    if r.u8() == 0 {
        w.u8(0);
        let ts = if r.u8() == 0 {
            let h = r.u32();
            s.take(h)
        } else {
            empty()
        };
        put_stream(&mut w, &ts);
    } else {
        w.u8(1);
        w.opt_str(r.opt_str());
    }
    w.u32(s.diags.len() as u32);
    for d in &s.diags {
        w.u8(d.level);
        w.str(&d.msg);
        w.u32(d.spans.len() as u32);
        for sp in &d.spans {
            put_sp(&mut w, *sp);
        }
    }
    if s.stats.is_some() {
        eprintln!("[host] output encoded {:.3} ms", t1.elapsed().as_secs_f64() * 1e3);
    }
    w
}
