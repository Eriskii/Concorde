//! The running macro host: a child process (the executable the host build wrote) that the expander sends each
//! proc-macro invocation to (`concorde_expand::procmacro::PmHost`). Requests go to its stdin; its answers come on a
//! pipe of their own (`CONCORDE_PM_OUT`), so a macro's own printing reaches the compiler's stdout and stderr as with
//! rustc. While a macro runs, the host may ask the compiler something (lexing, span positions); every answer is
//! waited for with a deadline, so a macro that never ends fails the build instead of hanging it. The host never
//! touches the GPU: it is a plain program.

use concorde_expand::procmacro::{PmDecl, PmHost, PmJob, PmOut, PmServices, PmSpan, PmTok, tag};
use std::io::{Read, Write};
use std::os::fd::AsRawFd;
use std::os::fd::FromRawFd;
use std::process::{Child, ChildStdin, Command, Stdio};
use std::time::{Duration, Instant};

/// Wire encoding (the host's `server/wire.rs`): little-endian, strings as an 8-byte length and their bytes.
pub struct W(pub Vec<u8>);

impl W {
    fn u8(&mut self, v: u8) {
        self.0.push(v);
    }
    fn u32(&mut self, v: u32) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn str(&mut self, s: &str) {
        self.bytes(s.as_bytes());
    }
    fn bytes(&mut self, b: &[u8]) {
        self.0.extend_from_slice(&(b.len() as u64).to_le_bytes());
        self.0.extend_from_slice(b);
    }
    fn opt_str(&mut self, s: Option<&str>) {
        match s {
            Some(s) => {
                self.u8(0);
                self.str(s);
            }
            None => self.u8(1),
        }
    }
    fn span(&mut self, s: PmSpan) {
        self.u32(s.lo);
        self.u32(s.hi);
        self.u32(s.ctx);
        self.u32(s.file);
    }
    fn stream(&mut self, toks: &[PmTok]) {
        self.u32(toks.len() as u32);
        for t in toks {
            self.u8(t.tag);
            match t.tag {
                tag::IDENT | tag::LIFETIME => {
                    self.str(&t.text);
                    self.u8(t.raw as u8);
                }
                tag::LIT => {
                    self.u8(t.kind);
                    self.u8(t.hashes);
                    self.str(&t.text);
                    self.opt_str(t.suffix.as_deref());
                }
                tag::OP => self.str(&t.text),
                tag::OPEN => self.u8(t.kind),
                tag::CLOSE => {}
                _ => {
                    self.u8(t.raw as u8);
                    self.u8(t.block as u8);
                    self.str(&t.text);
                }
            }
            self.u8(t.spacing);
            self.span(t.span);
        }
    }
}

pub struct R<'a>(pub &'a [u8], pub usize);

impl R<'_> {
    fn u8(&mut self) -> Result<u8, String> {
        let v = *self.0.get(self.1).ok_or("proc-macro host: a short message")?;
        self.1 += 1;
        Ok(v)
    }
    fn u32(&mut self) -> Result<u32, String> {
        let b = self.0.get(self.1..self.1 + 4).ok_or("proc-macro host: a short message")?;
        self.1 += 4;
        Ok(u32::from_le_bytes(b.try_into().unwrap()))
    }
    fn str(&mut self) -> Result<String, String> {
        let b = self.0.get(self.1..self.1 + 8).ok_or("proc-macro host: a short message")?;
        let n = u64::from_le_bytes(b.try_into().unwrap()) as usize;
        self.1 += 8;
        let s = self.0.get(self.1..self.1 + n).ok_or("proc-macro host: a short message")?;
        self.1 += n;
        Ok(String::from_utf8_lossy(s).into_owned())
    }
    fn opt_str(&mut self) -> Result<Option<String>, String> {
        if self.u8()? == 0 { self.str().map(Some) } else { Ok(None) }
    }
    fn span(&mut self) -> Result<PmSpan, String> {
        Ok(PmSpan { lo: self.u32()?, hi: self.u32()?, ctx: self.u32()?, file: self.u32()? })
    }
    fn stream(&mut self) -> Result<Vec<PmTok>, String> {
        let n = self.u32()? as usize;
        let mut v = Vec::with_capacity(n);
        for _ in 0..n {
            let mut t = PmTok { tag: self.u8()?, ..Default::default() };
            match t.tag {
                tag::IDENT | tag::LIFETIME => {
                    t.text = self.str()?;
                    t.raw = self.u8()? != 0;
                }
                tag::LIT => {
                    t.kind = self.u8()?;
                    t.hashes = self.u8()?;
                    t.text = self.str()?;
                    t.suffix = self.opt_str()?;
                }
                tag::OP => t.text = self.str()?,
                tag::OPEN => {
                    t.kind = self.u8()?;
                }
                tag::CLOSE => {}
                _ => {
                    t.raw = self.u8()? != 0;
                    t.block = self.u8()? != 0;
                    t.text = self.str()?;
                }
            }
            t.spacing = self.u8()?;
            t.span = self.span()?;
            v.push(t);
        }
        Ok(v)
    }
}

/// The host process and its pipes.
pub struct Host {
    child: Child,
    stdin: ChildStdin,
    /// The host's answers (read on this thread, each wait bounded by `poll`).
    out: std::fs::File,
    /// Reused framing buffer for `send`.
    tx: Vec<u8>,
    /// Read buffer for `out` so a message's 4-byte length header and payload share one `poll` + `read`.
    rx: Vec<u8>,
    rx_pos: usize,
    rx_len: usize,
    /// Last crate environment index sent to this host (`b'K'`); `None` before the first invocation.
    last_crate: Option<usize>,
    timeout: Duration,
    /// `(proc-macro crate index, decl)` in the host's numbering.
    pub decls: Vec<(u32, PmDecl)>,
}

impl Host {
    /// Starts the host process at `exe`; it lists its macros once it is up (`handshake`).
    pub fn spawn(exe: &std::path::Path) -> Result<Host, String> {
        let mut fds = [0i32; 2];
        // SAFETY: `pipe` fills two descriptors.
        if unsafe { libc::pipe(fds.as_mut_ptr()) } != 0 {
            return Err("proc-macro host: no pipe".into());
        }
        // The read end stays here (not inherited by later children); the write end goes to the host.
        // SAFETY: valid descriptors from `pipe`.
        unsafe { libc::fcntl(fds[0], libc::F_SETFD, libc::FD_CLOEXEC) };
        let spawned = Command::new(exe)
            .env("CONCORDE_PM_OUT", fds[1].to_string())
            .stdin(Stdio::piped())
            .stdout(Stdio::inherit())
            .stderr(Stdio::inherit())
            .spawn();
        // SAFETY: the host has its copy; this process's is closed (once, here).
        unsafe { libc::close(fds[1]) };
        let mut child = spawned.map_err(|e| format!("proc-macro host {}: {e}", exe.display()))?;
        let stdin = child.stdin.take().ok_or("proc-macro host: no stdin")?;
        // SAFETY: the read end of the pipe, owned here from now on.
        let out = unsafe { std::fs::File::from_raw_fd(fds[0]) };
        let secs = std::env::var("CONCORDE_PROC_MACRO_TIMEOUT").ok().and_then(|v| v.parse().ok()).unwrap_or(120u64);
        Ok(Host {
            child,
            stdin,
            out,
            tx: Vec::with_capacity(1 << 12),
            rx: vec![0u8; 8192],
            rx_pos: 0,
            rx_len: 0,
            last_crate: None,
            timeout: Duration::from_secs(secs),
            decls: vec![],
        })
    }

    /// Reads the macros the started host lists, and sends it `env` (what `proc_macro::tracked::env_var` sees first:
    /// `--env-set`).
    pub fn handshake(&mut self, env: &[(String, String)]) -> Result<(), String> {
        let h = self;
        let m = h.recv(Instant::now() + h.timeout, "starting")?;
        let mut r = R(&m, 0);
        if r.u8()? != b'D' {
            return Err("proc-macro host: no macro list".into());
        }
        let n = r.u32()?;
        for index in 0..n {
            let krate = r.u32()?;
            let kind = r.u8()?;
            let name = r.str()?;
            let k = r.u32()?;
            let attrs = (0..k).map(|_| r.str()).collect::<Result<Vec<_>, _>>()?;
            h.decls.push((krate, PmDecl { name, kind, index, attrs }));
        }
        let mut w = W(vec![b'V']);
        w.u32(env.len() as u32);
        for (k, v) in env {
            w.str(k);
            w.str(v);
        }
        h.send(&w.0)
    }

    /// The descriptor the host's answers come on (`poll`).
    pub(super) fn fd(&self) -> i32 {
        self.out.as_raw_fd()
    }

    pub(super) fn timeout(&self) -> Duration {
        self.timeout
    }

    /// The name of macro `index`, for messages.
    pub(super) fn name(&self, index: u32) -> String {
        self.decls.get(index as usize).map_or(String::new(), |d| format!("`{}`", d.1.name))
    }

    /// Updates the host process's per-crate Cargo environment (`CARGO_MANIFEST_DIR`, `CARGO_PKG_*`, etc.) when the
    /// next invocation belongs to a different crate than the previous one on this host; no-op (zero IPC) otherwise.
    pub(super) fn set_crate_env(&mut self, crate_idx: usize, env: &[(String, String)]) -> Result<(), String> {
        if self.last_crate == Some(crate_idx) {
            return Ok(());
        }
        let mut w = W(vec![b'K']);
        w.u32(env.len() as u32);
        for (k, v) in env {
            w.str(k);
            w.str(v);
        }
        self.send(&w.0)?;
        self.last_crate = Some(crate_idx);
        Ok(())
    }

    /// Sends an invocation: macro `index`, the expansion's spans, an attribute's arguments, the input.
    pub(super) fn send_job(
        &mut self,
        index: u32,
        g: [PmSpan; 3],
        attr: Option<&[PmTok]>,
        input: &[PmTok],
    ) -> Result<(), String> {
        let mut w = W(vec![b'E']);
        w.u32(index);
        for s in g {
            w.span(s);
        }
        w.u8(attr.is_some() as u8);
        if let Some(a) = attr {
            w.stream(a);
        }
        w.stream(input);
        self.send(&w.0)
    }

    /// An answer the host sent (`recv`, its tag read): `Ok` an output (`O`), `Err` a request of the compiler (`C`),
    /// its tag in `r`.
    pub(super) fn reply(m: &[u8]) -> Result<Result<PmOut, ()>, String> {
        let mut r = R(m, 0);
        match r.u8()? {
            b'C' => Ok(Err(())),
            b'O' => {
                let tokens = if r.u8()? == 0 { Ok(r.stream()?) } else { Err(r.opt_str()?) };
                let n = r.u32()?;
                let mut diags = vec![];
                for _ in 0..n {
                    let level = r.u8()?;
                    let msg = r.str()?;
                    let k = r.u32()?;
                    let spans = (0..k).map(|_| r.span()).collect::<Result<Vec<_>, _>>()?;
                    diags.push((level, msg, spans));
                }
                Ok(Ok(PmOut { tokens, diags }))
            }
            t => Err(format!("proc-macro host: unexpected message {t}")),
        }
    }

    /// Answers the request `m` (`C`, its first byte) and sends the answer.
    pub(super) fn answer(&mut self, m: &[u8], cx: &mut dyn PmServices) -> Result<(), String> {
        let reply = self.serve(&mut R(m, 1), cx)?;
        self.send(&reply)
    }

    pub(super) fn has_buffered(&self) -> bool {
        self.rx_pos < self.rx_len
    }

    pub(super) fn send(&mut self, b: &[u8]) -> Result<(), String> {
        self.tx.clear();
        self.tx.extend_from_slice(&(b.len() as u32).to_le_bytes());
        self.tx.extend_from_slice(b);
        self.stdin.write_all(&self.tx).map_err(|_| self.died())
    }

    fn died(&mut self) -> String {
        let st = self.child.wait().map(|s| format!("{s}")).unwrap_or_default();
        format!("the proc-macro host stopped ({st})")
    }

    pub(super) fn recv(&mut self, deadline: Instant, what: &str) -> Result<Vec<u8>, String> {
        let mut n = [0u8; 4];
        self.read_exact(&mut n, deadline, what)?;
        let mut b = vec![0u8; u32::from_le_bytes(n) as usize];
        self.read_exact(&mut b, deadline, what)?;
        Ok(b)
    }

    /// Fills `buf` from the host's pipe, waiting at most until `deadline`.
    fn read_exact(&mut self, buf: &mut [u8], deadline: Instant, what: &str) -> Result<(), String> {
        let mut got = 0;
        while got < buf.len() {
            if self.rx_pos < self.rx_len {
                let take = (self.rx_len - self.rx_pos).min(buf.len() - got);
                buf[got..got + take].copy_from_slice(&self.rx[self.rx_pos..self.rx_pos + take]);
                self.rx_pos += take;
                got += take;
                continue;
            }
            let left = deadline.saturating_duration_since(Instant::now());
            let mut p = libc::pollfd { fd: self.out.as_raw_fd(), events: libc::POLLIN, revents: 0 };
            // SAFETY: one valid pollfd.
            let r = unsafe { libc::poll(&mut p, 1, left.as_millis().min(i32::MAX as u128) as i32) };
            if r == 0 {
                let _ = self.child.kill();
                let _ = self.child.wait();
                return Err(format!(
                    "proc macro {what}: no answer within {} s (an endless loop?); the host was stopped \
                     (CONCORDE_PROC_MACRO_TIMEOUT sets the limit)",
                    self.timeout.as_secs()
                ));
            }
            if r < 0 {
                if std::io::Error::last_os_error().kind() == std::io::ErrorKind::Interrupted {
                    continue;
                }
                return Err(self.died());
            }
            if buf.len() - got >= self.rx.len() {
                match self.out.read(&mut buf[got..]) {
                    Ok(0) => return Err(self.died()),
                    Ok(k) => got += k,
                    Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
                    Err(_) => return Err(self.died()),
                }
            } else {
                match self.out.read(&mut self.rx) {
                    Ok(0) => return Err(self.died()),
                    Ok(k) => {
                        self.rx_pos = 0;
                        self.rx_len = k;
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
                    Err(_) => return Err(self.died()),
                }
            }
        }
        Ok(())
    }

    /// Answers one request the host made while a macro runs.
    fn serve(&mut self, r: &mut R, cx: &mut dyn PmServices) -> Result<Vec<u8>, String> {
        let mut w = W(vec![]);
        match r.u8()? {
            0 => {
                let text = r.str()?;
                let span = r.span()?;
                match cx.lex(&text, span) {
                    Ok(t) => {
                        w.u8(0);
                        w.stream(&t);
                    }
                    Err(e) => {
                        w.u8(1);
                        w.str(&e);
                    }
                }
            }
            1 => match cx.literal(&r.str()?) {
                Ok((kind, hashes, sym, suffix)) => {
                    w.u8(0);
                    w.u8(kind);
                    w.u8(hashes);
                    w.str(&sym);
                    w.opt_str(suffix.as_deref());
                }
                Err(e) => {
                    w.u8(1);
                    w.str(&e);
                }
            },
            2 => {
                let i = cx.span_info(r.span()?);
                w.str(&i.file);
                w.opt_str(i.local.as_deref());
                w.u32(i.line);
                w.u32(i.col);
                w.u32(i.byte_lo);
                w.u32(i.byte_hi);
                w.opt_str(i.text.as_deref());
            }
            5 => {
                let toks = r.stream()?;
                match cx.expand_expr(&toks) {
                    Some(t) => {
                        w.u8(0);
                        w.stream(&t);
                    }
                    None => w.u8(1),
                }
            }
            4 => match cx.span_parent(r.span()?) {
                Some(s) => {
                    w.u8(0);
                    w.span(s);
                }
                None => w.u8(1),
            },
            _ => match cx.ident(&r.str()?) {
                Some(s) => {
                    w.u8(0);
                    w.str(&s);
                }
                None => w.u8(1),
            },
        }
        Ok(w.0)
    }
}

impl PmHost for Host {
    fn expand(
        &mut self,
        index: u32,
        g: [PmSpan; 3],
        attr: Option<&[PmTok]>,
        input: &[PmTok],
        cx: &mut dyn PmServices,
    ) -> Result<PmOut, String> {
        let name = self.name(index);
        // A dev aid: each invocation, its input, and (below) its time and the requests it made of the compiler.
        let log = std::env::var_os("CONCORDE_PM_LOG").is_some();
        if log {
            let text: Vec<&str> = input.iter().map(|t| t.text.as_str()).collect();
            eprintln!("[pm] {name} attr {:?} input {}", attr.map(|a| a.len()), text.join(" "));
        }
        let t0 = Instant::now();
        self.send_job(index, g, attr, input)?;
        let deadline = Instant::now() + self.timeout;
        let mut asks = 0;
        loop {
            let m = self.recv(deadline, &name)?;
            match Host::reply(&m)? {
                Err(()) => {
                    asks += 1;
                    self.answer(&m, cx)?;
                }
                Ok(out) => {
                    if log {
                        let n = out.tokens.as_ref().map_or(0, |t| t.len());
                        eprintln!(
                            "[pm] {name}: {:.3} ms, {asks} requests to the compiler, {} tokens in, {n} out",
                            t0.elapsed().as_secs_f64() * 1e3,
                            input.len()
                        );
                    }
                    return Ok(out);
                }
            }
        }
    }

    fn expand_many(&mut self, jobs: &[PmJob], cx: &mut dyn PmServices) -> Vec<Result<PmOut, String>> {
        jobs.iter()
            .map(|j| {
                cx.set_node(j.node);
                self.expand(j.index, j.globals, j.attr.as_deref(), &j.input, cx)
            })
            .collect()
    }
}

impl Drop for Host {
    fn drop(&mut self) {
        let _ = self.send(b"Q");
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}
