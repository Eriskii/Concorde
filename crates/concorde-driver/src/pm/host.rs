//! The running macro host: a child process (the executable the host build wrote) that the expander sends each
//! proc-macro invocation to (`concorde_expand::procmacro::PmHost`). Requests go to its stdin; its answers come on a
//! pipe of their own (`CONCORDE_PM_OUT`), so a macro's own printing reaches the compiler's stdout and stderr as with
//! rustc. While a macro runs, the host may ask the compiler something (lexing, span positions); every answer is
//! waited for with a deadline, so a macro that never ends fails the build instead of hanging it. The host never
//! touches the GPU: it is a plain program.

use concorde_expand::procmacro::{PmDecl, PmHost, PmJob, PmOut, PmServices, PmSpan, PmTok, tag};
use std::ffi::CString;
use std::io::{Read, Write};
use std::os::fd::AsRawFd;
use std::os::fd::FromRawFd;
use std::time::{Duration, Instant};

/// Fixed child descriptor for `CONCORDE_PM_OUT` (`dup2` target in `posix_spawn`): every parent pipe stays `FD_CLOEXEC`,
/// so parallel `Host::spawn` threads never leak write-ends into sibling children.
const CHILD_OUT_FD: i32 = 3;

fn set_cloexec(fd: i32) {
    // SAFETY: valid open file descriptor.
    unsafe { libc::fcntl(fd, libc::F_SETFD, libc::FD_CLOEXEC) };
}

fn pipe_cloexec() -> Result<[i32; 2], String> {
    let mut fds = [0i32; 2];
    // SAFETY: `pipe` fills two valid descriptors on success.
    if unsafe { libc::pipe(fds.as_mut_ptr()) } != 0 {
        return Err("proc-macro host: no pipe".into());
    }
    set_cloexec(fds[0]);
    set_cloexec(fds[1]);
    Ok(fds)
}

/// Ensures `fd != target` so `posix_spawn_file_actions_adddup2(fd, target)` always creates a fresh non-`CLOEXEC`
/// descriptor at `target` (POSIX `dup2(x, x)` is a no-op that preserves `FD_CLOEXEC`).
fn move_off_fd(fd: i32, target: i32) -> Result<i32, String> {
    if fd != target {
        return Ok(fd);
    }
    // SAFETY: `fd` is open; `F_DUPFD_CLOEXEC` returns a fresh fd `>= target + 1` with `FD_CLOEXEC`.
    let moved = unsafe { libc::fcntl(fd, libc::F_DUPFD_CLOEXEC, target + 1) };
    // SAFETY: close the original descriptor regardless of dup result.
    unsafe { libc::close(fd) };
    if moved < 0 {
        return Err("proc-macro host: fcntl(F_DUPFD_CLOEXEC) failed".into());
    }
    Ok(moved)
}

/// Builds a `posix_spawn` `envp` vector borrowing current `environ` pointers directly (zero `BTreeMap` / per-var
/// `CString` allocations) while replacing any inherited `CONCORDE_PM_OUT=...` with `CONCORDE_PM_OUT=3`.
fn spawn_envp() -> Vec<*mut libc::c_char> {
    const OUT_ENV: &std::ffi::CStr = c"CONCORDE_PM_OUT=3";
    const PREFIX: &[u8] = b"CONCORDE_PM_OUT=";
    let mut envp = Vec::with_capacity(96);
    // SAFETY: reading process `environ` pointers (no concurrent `setenv` once workers are running).
    unsafe {
        #[cfg(target_os = "macos")]
        let mut ptr = {
            unsafe extern "C" {
                fn _NSGetEnviron() -> *mut *mut *mut libc::c_char;
            }
            *_NSGetEnviron()
        };
        #[cfg(not(target_os = "macos"))]
        let mut ptr = {
            unsafe extern "C" {
                static environ: *mut *mut libc::c_char;
            }
            environ
        };
        if !ptr.is_null() {
            while !(*ptr).is_null() {
                let s = std::ffi::CStr::from_ptr(*ptr).to_bytes();
                if !s.starts_with(PREFIX) {
                    envp.push(*ptr);
                }
                ptr = ptr.add(1);
            }
        }
    }
    envp.push(OUT_ENV.as_ptr() as *mut libc::c_char);
    envp.push(std::ptr::null_mut());
    envp
}

fn format_wait_status(status: i32) -> String {
    if libc::WIFEXITED(status) {
        format!("exit status: {}", libc::WEXITSTATUS(status))
    } else if libc::WIFSIGNALED(status) {
        format!("signal: {}", libc::WTERMSIG(status))
    } else {
        format!("status: {status}")
    }
}

/// Size of the reusable pipe I/O and framing buffers (`64 KiB`, matching macOS pipe buffer capacity so large
/// proc-macro requests/replies fit in a single `read`/`write_all` syscall without reallocations).
const IO_BUF_CAP: usize = 64 << 10;

/// Wire encoding (the host's `server/wire.rs`): little-endian, strings as an 8-byte length and their bytes.
pub struct W<'a>(pub &'a mut Vec<u8>);

/// Appends one length-prefixed frame (`u32` byte length + payload written by `f`) directly into `buf` with zero
/// intermediate allocations or copies.
fn try_frame_into<E>(buf: &mut Vec<u8>, f: impl FnOnce(&mut W<'_>) -> Result<(), E>) -> Result<(), E> {
    let start = buf.len();
    buf.extend_from_slice(&[0u8; 4]);
    let mut w = W(buf);
    f(&mut w)?;
    let len = (buf.len() - start - 4) as u32;
    buf[start..start + 4].copy_from_slice(&len.to_le_bytes());
    Ok(())
}

fn frame_into(buf: &mut Vec<u8>, f: impl FnOnce(&mut W<'_>)) {
    let _ = try_frame_into(buf, |w| -> Result<(), ()> {
        f(w);
        Ok(())
    });
}

impl W<'_> {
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
        self.0.reserve(16);
        for v in [s.lo, s.hi, s.ctx, s.file] {
            self.u32(v);
        }
    }
    fn stream(&mut self, toks: &[PmTok]) {
        self.0.reserve(4 + toks.len().saturating_mul(28));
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

const SHORT_MSG: &str = "proc-macro host: a short message";

impl<'a> R<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let b = self.0.get(self.1..self.1 + n).ok_or(SHORT_MSG)?;
        self.1 += n;
        Ok(b)
    }
    fn u8(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }
    fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn str(&mut self) -> Result<String, String> {
        let n = u64::from_le_bytes(self.take(8)?.try_into().unwrap()) as usize;
        Ok(String::from_utf8_lossy(self.take(n)?).into_owned())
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
    pid: libc::pid_t,
    stdin: std::fs::File,
    /// The host's answers (read on this thread, each wait bounded by `poll`).
    out: std::fs::File,
    /// Reused 64 KiB framing buffer for single-syscall `write_all`.
    tx: Vec<u8>,
    /// 64 KiB read buffer for `out` so a message's 4-byte length header and payload share one `poll` + `read`.
    rx: Vec<u8>,
    rx_pos: usize,
    rx_len: usize,
    /// Reused message payload buffer for `handshake` / single-host `expand`.
    rx_msg: Vec<u8>,
    /// Last crate environment index sent to this host (`b'K'`); `None` before the first invocation.
    last_crate: Option<usize>,
    killed: bool,
    reaped: bool,
    timeout: Duration,
    /// `(proc-macro crate index, decl)` in the host's numbering.
    pub decls: Vec<(u32, PmDecl)>,
}

impl Host {
    /// Starts the host process at `exe` via `posix_spawn` with `FD_CLOEXEC` on all parent pipe ends (safe for parallel
    /// spawning without leaking write-ends into sibling hosts); it lists its macros once it is up (`handshake`).
    pub fn spawn(exe: &std::path::Path) -> Result<Host, String> {
        let exe_c = CString::new(exe.as_os_str().as_encoded_bytes())
            .map_err(|e| format!("proc-macro host {}: {e}", exe.display()))?;
        let mut in_fds = pipe_cloexec()?;
        let mut out_fds = match pipe_cloexec() {
            Ok(f) => f,
            Err(e) => {
                // SAFETY: valid descriptors from `pipe_cloexec`.
                unsafe {
                    libc::close(in_fds[0]);
                    libc::close(in_fds[1]);
                }
                return Err(e);
            }
        };
        in_fds[0] = match move_off_fd(in_fds[0], 0) {
            Ok(fd) => fd,
            Err(e) => {
                unsafe {
                    libc::close(in_fds[1]);
                    libc::close(out_fds[0]);
                    libc::close(out_fds[1]);
                }
                return Err(e);
            }
        };
        out_fds[1] = match move_off_fd(out_fds[1], CHILD_OUT_FD) {
            Ok(fd) => fd,
            Err(e) => {
                unsafe {
                    libc::close(in_fds[0]);
                    libc::close(in_fds[1]);
                    libc::close(out_fds[0]);
                }
                return Err(e);
            }
        };
        let argv = [exe_c.as_ptr() as *mut libc::c_char, std::ptr::null_mut()];
        let envp = spawn_envp();
        let mut pid: libc::pid_t = 0;
        let rc = unsafe {
            let mut actions: libc::posix_spawn_file_actions_t = std::mem::zeroed();
            let mut err = libc::posix_spawn_file_actions_init(&mut actions);
            if err == 0 {
                err = libc::posix_spawn_file_actions_adddup2(&mut actions, in_fds[0], 0);
                if err == 0 {
                    err = libc::posix_spawn_file_actions_adddup2(&mut actions, out_fds[1], CHILD_OUT_FD);
                }
                if err == 0 {
                    err = libc::posix_spawn(
                        &mut pid,
                        exe_c.as_ptr(),
                        &actions,
                        std::ptr::null(),
                        argv.as_ptr(),
                        envp.as_ptr(),
                    );
                }
                libc::posix_spawn_file_actions_destroy(&mut actions);
            }
            libc::close(in_fds[0]);
            libc::close(out_fds[1]);
            err
        };
        if rc != 0 {
            // SAFETY: remaining parent ends are open and not yet wrapped in `File`.
            unsafe {
                libc::close(in_fds[1]);
                libc::close(out_fds[0]);
            }
            return Err(format!("proc-macro host {}: {}", exe.display(), std::io::Error::from_raw_os_error(rc)));
        }
        // SAFETY: parent pipe ends, owned here from now on.
        let stdin = unsafe { std::fs::File::from_raw_fd(in_fds[1]) };
        let out = unsafe { std::fs::File::from_raw_fd(out_fds[0]) };
        let secs = std::env::var("CONCORDE_PROC_MACRO_TIMEOUT").ok().and_then(|v| v.parse().ok()).unwrap_or(120u64);
        Ok(Host {
            pid,
            stdin,
            out,
            tx: Vec::with_capacity(IO_BUF_CAP),
            rx: vec![0u8; IO_BUF_CAP],
            rx_pos: 0,
            rx_len: 0,
            rx_msg: Vec::with_capacity(IO_BUF_CAP),
            last_crate: None,
            killed: false,
            reaped: false,
            timeout: Duration::from_secs(secs),
            decls: vec![],
        })
    }

    /// Reads the macros the started host lists, and sends it `env` (what `proc_macro::tracked::env_var` sees first:
    /// `--env-set`).
    pub fn handshake(&mut self, env: &[(String, String)]) -> Result<(), String> {
        let mut msg = std::mem::take(&mut self.rx_msg);
        let res = self.recv_into(&mut msg, Instant::now() + self.timeout, "starting");
        if let Err(e) = res {
            self.rx_msg = msg;
            return Err(e);
        }
        let parsed: Result<(), String> = (|| {
            let mut r = R(&msg, 0);
            if r.u8()? != b'D' {
                return Err("proc-macro host: no macro list".into());
            }
            let n = r.u32()?;
            self.decls.reserve(n as usize);
            for index in 0..n {
                let krate = r.u32()?;
                let kind = r.u8()?;
                let name = r.str()?;
                let k = r.u32()?;
                let attrs = (0..k).map(|_| r.str()).collect::<Result<Vec<_>, _>>()?;
                self.decls.push((krate, PmDecl { name, kind, index, attrs }));
            }
            Ok(())
        })();
        self.rx_msg = msg;
        parsed?;
        if !env.is_empty() {
            self.tx.clear();
            Self::encode_env(&mut self.tx, b'V', env);
            self.flush_tx()?;
        }
        Ok(())
    }

    pub(super) fn fd(&self) -> i32 {
        self.out.as_raw_fd()
    }

    pub(super) fn timeout(&self) -> Duration {
        self.timeout
    }

    pub(super) fn name(&self, index: u32) -> String {
        self.decls.get(index as usize).map_or(String::new(), |d| format!("`{}`", d.1.name))
    }

    fn encode_env(buf: &mut Vec<u8>, tag: u8, env: &[(String, String)]) {
        frame_into(buf, |w| {
            w.u8(tag);
            w.u32(env.len() as u32);
            for (k, v) in env {
                w.str(k);
                w.str(v);
            }
        });
    }

    fn encode_job(buf: &mut Vec<u8>, index: u32, g: [PmSpan; 3], attr: Option<&[PmTok]>, input: &[PmTok]) {
        frame_into(buf, |w| {
            w.u8(b'E');
            w.u32(index);
            for s in g {
                w.span(s);
            }
            w.u8(attr.is_some() as u8);
            if let Some(a) = attr {
                w.stream(a);
            }
            w.stream(input);
        });
    }

    /// Sends an optional per-crate Cargo environment update (`b'K'`, only when switching crates) and the macro
    /// invocation (`b'E'`) in a single framed `write_all` syscall.
    pub(super) fn send_job_with_env(
        &mut self,
        crate_idx: usize,
        env: &[(String, String)],
        index: u32,
        g: [PmSpan; 3],
        attr: Option<&[PmTok]>,
        input: &[PmTok],
    ) -> Result<(), String> {
        self.send_job(Some((crate_idx, env)), index, g, attr, input)
    }

    fn send_job(
        &mut self,
        crate_env: Option<(usize, &[(String, String)])>,
        index: u32,
        g: [PmSpan; 3],
        attr: Option<&[PmTok]>,
        input: &[PmTok],
    ) -> Result<(), String> {
        self.tx.clear();
        let switched = crate_env.filter(|&(c, _)| self.last_crate != Some(c));
        if let Some((_, env)) = switched {
            Self::encode_env(&mut self.tx, b'K', env);
        }
        Self::encode_job(&mut self.tx, index, g, attr, input);
        self.flush_tx()?;
        if let Some((c, _)) = switched {
            self.last_crate = Some(c);
        }
        Ok(())
    }

    /// An answer the host sent (`recv_into`, its tag read): `Ok` an output (`O`), `Err` a request of the compiler
    /// (`C`), its tag in `r`.
    pub(super) fn reply(m: &[u8]) -> Result<Result<PmOut, ()>, String> {
        let mut r = R(m, 0);
        match r.u8()? {
            b'C' => Ok(Err(())),
            b'O' => {
                let tokens = if r.u8()? == 0 { Ok(r.stream()?) } else { Err(r.opt_str()?) };
                let n = r.u32()?;
                let mut diags = Vec::with_capacity(n as usize);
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

    /// Answers the request `m` (`C`, its first byte) directly into `self.tx` and flushes in one `write_all`.
    pub(super) fn answer(&mut self, m: &[u8], cx: &mut dyn PmServices) -> Result<(), String> {
        self.tx.clear();
        try_frame_into(&mut self.tx, |w| Self::serve(&mut R(m, 1), w, cx))?;
        self.flush_tx()
    }

    pub(super) fn has_buffered(&self) -> bool {
        self.rx_pos < self.rx_len
    }

    fn flush_tx(&mut self) -> Result<(), String> {
        self.stdin.write_all(&self.tx).map_err(|_| self.died())
    }

    fn send(&mut self, b: &[u8]) -> Result<(), String> {
        self.tx.clear();
        frame_into(&mut self.tx, |w| w.0.extend_from_slice(b));
        self.flush_tx()
    }

    fn wait_pid(&mut self) -> Option<i32> {
        if self.reaped {
            return None;
        }
        let mut status: libc::c_int = 0;
        loop {
            // SAFETY: `self.pid` is a live child spawned by `Host::spawn`.
            let r = unsafe { libc::waitpid(self.pid, &mut status, 0) };
            if r >= 0 {
                self.reaped = true;
                return Some(status);
            }
            if std::io::Error::last_os_error().kind() != std::io::ErrorKind::Interrupted {
                self.reaped = true;
                return None;
            }
        }
    }

    fn died(&mut self) -> String {
        let st = self.wait_pid().map(format_wait_status).unwrap_or_default();
        format!("the proc-macro host stopped ({st})")
    }

    /// Receives one length-prefixed message into `dst` (reusing its allocation across turns).
    pub(super) fn recv_into(&mut self, dst: &mut Vec<u8>, deadline: Instant, what: &str) -> Result<(), String> {
        let mut n = [0u8; 4];
        self.read_exact(&mut n, deadline, what)?;
        let len = u32::from_le_bytes(n) as usize;
        dst.resize(len, 0);
        self.read_exact(dst, deadline, what)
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
                self.kill_now();
                let _ = self.wait_pid();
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
            let direct = buf.len() - got >= self.rx.len();
            let res = if direct { self.out.read(&mut buf[got..]) } else { self.out.read(&mut self.rx) };
            match res {
                Ok(0) => return Err(self.died()),
                Ok(k) if direct => got += k,
                Ok(k) => {
                    self.rx_pos = 0;
                    self.rx_len = k;
                }
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
                Err(_) => return Err(self.died()),
            }
        }
        Ok(())
    }

    /// Answers one request the host made while a macro runs, writing directly into `w`.
    fn serve(r: &mut R, w: &mut W<'_>, cx: &mut dyn PmServices) -> Result<(), String> {
        match r.u8()? {
            0 => match cx.lex(&r.str()?, r.span()?) {
                Ok(t) => { w.u8(0); w.stream(&t); }
                Err(e) => { w.u8(1); w.str(&e); }
            },
            1 => match cx.literal(&r.str()?) {
                Ok((kind, hashes, sym, suffix)) => {
                    w.u8(0); w.u8(kind); w.u8(hashes); w.str(&sym); w.opt_str(suffix.as_deref());
                }
                Err(e) => { w.u8(1); w.str(&e); }
            },
            2 => {
                let i = cx.span_info(r.span()?);
                w.str(&i.file); w.opt_str(i.local.as_deref());
                for v in [i.line, i.col, i.byte_lo, i.byte_hi] {
                    w.u32(v);
                }
                w.opt_str(i.text.as_deref());
            }
            4 => match cx.span_parent(r.span()?) {
                Some(s) => { w.u8(0); w.span(s); }
                None => w.u8(1),
            },
            5 => match cx.expand_expr(&r.stream()?) {
                Some(t) => { w.u8(0); w.stream(&t); }
                None => w.u8(1),
            },
            _ => match cx.ident(&r.str()?) {
                Some(s) => { w.u8(0); w.str(&s); }
                None => w.u8(1),
            },
        }
        Ok(())
    }

    /// Runs one expansion on this host, coalescing any crate-env switch (`b'K'`) and invocation (`b'E'`) into one
    /// `write_all` syscall and reusing `self.rx_msg` across RPC replies.
    pub(super) fn expand_with_env(
        &mut self,
        crate_idx: usize,
        env: &[(String, String)],
        index: u32,
        g: [PmSpan; 3],
        attr: Option<&[PmTok]>,
        input: &[PmTok],
        cx: &mut dyn PmServices,
    ) -> Result<PmOut, String> {
        self.expand_inner(Some((crate_idx, env)), index, g, attr, input, cx)
    }

    fn expand_inner(
        &mut self,
        crate_env: Option<(usize, &[(String, String)])>,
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
        self.send_job(crate_env, index, g, attr, input)?;
        let deadline = Instant::now() + self.timeout;
        let mut asks = 0;
        let mut msg = std::mem::take(&mut self.rx_msg);
        let res = loop {
            if let Err(e) = self.recv_into(&mut msg, deadline, &name) {
                break Err(e);
            }
            match Host::reply(&msg) {
                Err(e) => break Err(e),
                Ok(Err(())) => {
                    asks += 1;
                    if let Err(e) = self.answer(&msg, cx) {
                        break Err(e);
                    }
                }
                Ok(Ok(out)) => {
                    if log {
                        let n = out.tokens.as_ref().map_or(0, |t| t.len());
                        eprintln!(
                            "[pm] {name}: {:.3} ms, {asks} requests to the compiler, {} tokens in, {n} out",
                            t0.elapsed().as_secs_f64() * 1e3,
                            input.len()
                        );
                    }
                    break Ok(out);
                }
            }
        };
        self.rx_msg = msg;
        res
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
        self.expand_inner(None, index, g, attr, input, cx)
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

impl Host {
    /// Signals shutdown and kills the child process immediately without waiting, so `Hosts::drop` can terminate all
    /// host processes in parallel before reaping them.
    pub(crate) fn kill_now(&mut self) {
        if !self.killed {
            self.killed = true;
            let _ = self.send(b"Q");
            if !self.reaped {
                // SAFETY: `self.pid` has not been reaped yet.
                unsafe { libc::kill(self.pid, libc::SIGKILL) };
            }
        }
    }
}

impl Drop for Host {
    fn drop(&mut self) {
        self.kill_now();
        let _ = self.wait_pid();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frame_into_coalesces_env_and_job_streams_roundtrip() {
        let sp = PmSpan { lo: 10, hi: 20, ctx: 1, file: 2 };
        let toks = vec![
            PmTok { tag: tag::IDENT, text: "derive".into(), raw: false, spacing: 0, span: sp, ..Default::default() },
            PmTok { tag: tag::OPEN, kind: 1, spacing: 0, span: sp, ..Default::default() },
            PmTok {
                tag: tag::LIT,
                kind: 4,
                hashes: 0,
                text: "hello".into(),
                suffix: Some("u32".into()),
                spacing: 0,
                span: sp,
                ..Default::default()
            },
            PmTok { tag: tag::CLOSE, spacing: 0, span: sp, ..Default::default() },
        ];
        let env = vec![("CARGO_PKG_NAME".into(), "demo".into())];
        let mut buf = Vec::with_capacity(IO_BUF_CAP);
        Host::encode_env(&mut buf, b'K', &env);
        Host::encode_job(&mut buf, 7, [sp, sp, sp], None, &toks);

        // Decode frame 1 (`b'K'`).
        let len1 = u32::from_le_bytes(buf[0..4].try_into().unwrap()) as usize;
        let mut r1 = R(&buf[4..4 + len1], 0);
        assert_eq!(r1.u8().unwrap(), b'K');
        assert_eq!(r1.u32().unwrap(), 1);
        assert_eq!(r1.str().unwrap(), "CARGO_PKG_NAME");
        assert_eq!(r1.str().unwrap(), "demo");
        assert_eq!(r1.1, len1);

        // Decode frame 2 (`b'E'`) immediately following in the same single-write buffer.
        let off2 = 4 + len1;
        let len2 = u32::from_le_bytes(buf[off2..off2 + 4].try_into().unwrap()) as usize;
        assert_eq!(off2 + 4 + len2, buf.len());
        let mut r2 = R(&buf[off2 + 4..], 0);
        assert_eq!(r2.u8().unwrap(), b'E');
        assert_eq!(r2.u32().unwrap(), 7);
        for _ in 0..3 {
            assert_eq!(r2.span().unwrap().lo, 10);
        }
        assert_eq!(r2.u8().unwrap(), 0);
        let decoded = r2.stream().unwrap();
        assert_eq!(decoded.len(), toks.len());
        assert_eq!(decoded[0].text, "derive");
        assert_eq!(decoded[2].text, "hello");
        assert_eq!(decoded[2].suffix.as_deref(), Some("u32"));
        assert_eq!(r2.1, len2);
    }

    #[test]
    fn spawn_envp_sets_fixed_child_out_fd_and_pipes_are_cloexec() {
        let envp = spawn_envp();
        assert!(envp.last().is_some_and(|p| p.is_null()));
        let entries: Vec<&[u8]> = envp[..envp.len() - 1]
            .iter()
            .map(|&p| unsafe { std::ffi::CStr::from_ptr(p) }.to_bytes())
            .collect();
        let pm_outs: Vec<&[u8]> = entries.into_iter().filter(|e| e.starts_with(b"CONCORDE_PM_OUT=")).collect();
        assert_eq!(pm_outs, vec![&b"CONCORDE_PM_OUT=3"[..]]);
        let fds = pipe_cloexec().unwrap();
        for fd in fds {
            let flags = unsafe { libc::fcntl(fd, libc::F_GETFD) };
            assert_ne!(flags & libc::FD_CLOEXEC, 0, "pipe fd must have FD_CLOEXEC");
        }
        let moved = move_off_fd(fds[1], fds[1]).unwrap();
        assert_ne!(moved, fds[1]);
        assert_ne!(unsafe { libc::fcntl(moved, libc::F_GETFD) } & libc::FD_CLOEXEC, 0);
        unsafe {
            libc::close(fds[0]);
            libc::close(moved);
        }
    }
}
