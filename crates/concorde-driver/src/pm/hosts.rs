//! The macro hosts of a build: the first, started once the host is built, and more processes of the same executable,
//! started for a proc-macro turn with several invocations (`PmHost::expand_many`), so the turn takes about its longest
//! host's share instead of the sum of its invocations.
//!
//! The turn's invocations are dealt in order, each to the host with the least input so far, so a host runs its share in
//! invocation order and the dealing depends only on the turn. The requests a macro makes of the compiler are answered
//! as they come, but those that change the compiler's state (`changes_state`: `expand_expr`) wait until every earlier
//! invocation has its output: they are answered in invocation order, whatever the hosts' timing. The lowest
//! invocation without an output never waits, so the turn ends. A macro that keeps state between invocations (a counter
//! in a `static`) sees only its host's share of them: `CONCORDE_PM_HOSTS=1` runs every invocation on one host, in
//! order.

use super::host::Host;
use concorde_expand::procmacro::{PmDecl, PmHost, PmJob, PmOut, PmServices, PmSpan, PmTok, changes_state};
use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::mpsc::{Receiver, TryRecvError};
use std::time::{Duration, Instant};

pub struct Hosts {
    hosts: Vec<Host>,
    /// Per host: it has listed its macros (`Host::handshake`); a host started for a turn begins its share once it
    /// has, while the others run theirs.
    ready: Vec<bool>,
    /// Hosts being started on a thread of their own (spawning one costs the caller about 0.7 ms), in order: the
    /// turn runs on those it has while the rest come.
    arriving: Option<Receiver<Result<Host, String>>>,
    /// How many hosts there will be once all have come.
    planned: usize,
    exe: PathBuf,
    env: Vec<(String, String)>,
    /// The most hosts a turn runs on.
    size: usize,
}

/// The most hosts a turn runs on: `CONCORDE_PM_HOSTS`, else half the cores the machine reports (the other half for
/// the compiler's own work beside the turn: the macro host's lowering of the rest, `back::Handoff`).
fn size() -> usize {
    match std::env::var("CONCORDE_PM_HOSTS").ok().and_then(|v| v.parse::<usize>().ok()) {
        Some(n) => n.max(1),
        None => (concorde_cpu::Capabilities::global().cpu_threads / 2).max(1),
    }
}

impl Hosts {
    /// Starts the hosts of `exe` and waits for the first: the others start on a thread of their own meanwhile, so
    /// they are up when the first turn needs them (a host's start costs 2-5 ms: exec, its code signature, its list).
    /// `env` is what `proc_macro::tracked::env_var` sees first (`--env-set`).
    pub fn start(exe: &std::path::Path, env: &[(String, String)]) -> Result<Hosts, String> {
        let first = Host::spawn(exe)?;
        let (exe, env, size) = (exe.to_path_buf(), env.to_vec(), size());
        let mut h = Hosts { hosts: vec![first], ready: vec![false], arriving: None, planned: 1, exe, env, size };
        h.handshake(0)?;
        Ok(h)
    }

    /// `(proc-macro crate index, decl)` in the hosts' numbering.
    pub fn decls(&self) -> &[(u32, PmDecl)] {
        &self.hosts[0].decls
    }

    /// At least `n` hosts: the missing ones spawned on a thread of their own, handed over as each is made
    /// (`arrivals`); each lists its macros when it is up (`handshake`).
    fn grow(&mut self, n: usize) {
        if self.planned >= n {
            return;
        }
        // A spawner of an earlier turn is let finish first (its hosts keep their numbers).
        while self.arriving.is_some() {
            self.arrivals(Some(Duration::from_secs(60)));
        }
        let (tx, rx) = std::sync::mpsc::channel();
        let (exe, k) = (self.exe.clone(), n - self.hosts.len());
        let spawner = std::thread::Builder::new().name("proc-macro hosts".into()).spawn(move || {
            let t = Instant::now();
            for _ in 0..k {
                if tx.send(Host::spawn(&exe)).is_err() {
                    return;
                }
            }
            if std::env::var_os("CONCORDE_PM_LOG").is_some() {
                eprintln!("[pm] {k} more hosts spawned in {:.3} ms", t.elapsed().as_secs_f64() * 1e3);
            }
        });
        if spawner.is_ok() {
            self.arriving = Some(rx);
            self.planned = n;
        }
    }

    /// The hosts that came (waiting up to `wait` for one when given); an error if one could not be started.
    fn arrivals(&mut self, wait: Option<Duration>) -> Option<String> {
        let rx = self.arriving.as_ref()?;
        let mut first = wait.map(|w| {
            rx.recv_timeout(w).map_err(|e| match e {
                std::sync::mpsc::RecvTimeoutError::Timeout => TryRecvError::Empty,
                std::sync::mpsc::RecvTimeoutError::Disconnected => TryRecvError::Disconnected,
            })
        });
        loop {
            match first.take().unwrap_or_else(|| rx.try_recv()) {
                Ok(Ok(h)) => {
                    self.hosts.push(h);
                    self.ready.push(false);
                }
                Ok(Err(e)) => {
                    self.arriving = None;
                    self.planned = self.hosts.len();
                    return Some(e);
                }
                Err(TryRecvError::Empty) => return None,
                Err(TryRecvError::Disconnected) => {
                    self.arriving = None;
                    let missing = self.planned > self.hosts.len();
                    self.planned = self.hosts.len();
                    return missing.then(|| "proc-macro hosts: could not start them all".into());
                }
            }
        }
    }

    /// Host `h`, just up: its list read (the same macros as the first's) and the environment sent.
    fn handshake(&mut self, h: usize) -> Result<(), String> {
        let (first, rest) = self.hosts.split_at_mut(h);
        let host = &mut rest[0];
        host.handshake(&self.env)?;
        if let Some(f) = first.first() {
            let same = host.decls.len() == f.decls.len()
                && host.decls.iter().zip(&f.decls).all(|(a, b)| a.0 == b.0 && a.1.name == b.1.name);
            if !same {
                return Err("the proc-macro hosts list other macros than the first".into());
            }
        }
        self.ready[h] = true;
        Ok(())
    }
}

impl PmHost for Hosts {
    fn expand(
        &mut self,
        index: u32,
        g: [PmSpan; 3],
        attr: Option<&[PmTok]>,
        input: &[PmTok],
        cx: &mut dyn PmServices,
    ) -> Result<PmOut, String> {
        self.hosts[0].expand(index, g, attr, input, cx)
    }

    fn expand_many(&mut self, jobs: &[PmJob], cx: &mut dyn PmServices) -> Vec<Result<PmOut, String>> {
        let n = self.size.min(jobs.len());
        if n <= 1 {
            return self.hosts[0].expand_many(jobs, cx);
        }
        self.grow(n);
        let n = n.min(self.planned);
        if n <= 1 {
            return self.hosts[0].expand_many(jobs, cx);
        }
        Turn::new(jobs, n).run(self, cx)
    }
}

/// A host's invocation in flight.
struct Run {
    job: usize,
    deadline: Instant,
    t0: Instant,
}

/// One turn on `n` hosts.
struct Turn<'a> {
    jobs: &'a [PmJob],
    /// Per host: its share of the jobs not sent yet, in order.
    queue: Vec<VecDeque<usize>>,
    cur: Vec<Option<Run>>,
    /// Per host: a request that changes the compiler's state, waiting until every earlier job has its output.
    parked: Vec<Option<Vec<u8>>>,
    res: Vec<Option<Result<PmOut, String>>>,
    /// Jobs `0..prefix` have their outputs.
    prefix: usize,
    log: bool,
    /// The invocations' time summed (`CONCORDE_PM_LOG`).
    busy: f64,
}

impl<'a> Turn<'a> {
    fn new(jobs: &'a [PmJob], n: usize) -> Turn<'a> {
        let mut load = vec![0usize; n];
        let mut queue: Vec<VecDeque<usize>> = (0..n).map(|_| VecDeque::new()).collect();
        for (j, job) in jobs.iter().enumerate() {
            let h = (0..n).min_by_key(|&h| (load[h], h)).unwrap_or(0);
            load[h] += 64 + job.input.len() + job.attr.as_ref().map_or(0, Vec::len);
            queue[h].push_back(j);
        }
        Turn {
            jobs,
            queue,
            cur: (0..n).map(|_| None).collect(),
            parked: vec![None; n],
            res: (0..jobs.len()).map(|_| None).collect(),
            prefix: 0,
            log: std::env::var_os("CONCORDE_PM_LOG").is_some(),
            busy: 0.0,
        }
    }

    fn run(mut self, all: &mut Hosts, cx: &mut dyn PmServices) -> Vec<Result<PmOut, String>> {
        let n = self.cur.len();
        let t0 = Instant::now();
        // A host still starting is waited for as long as an invocation may take.
        let start_by = t0 + all.hosts[0].timeout();
        for h in 0..n.min(all.hosts.len()) {
            if all.ready[h] {
                self.next(h, &mut all.hosts[h]);
            }
        }
        while self.prefix < self.jobs.len() {
            if let Some(e) = all.arrivals(None) {
                self.unstarted(all, n, &e);
            }
            // The state-changing request of the lowest job without an output (its host is running it).
            for h in 0..n.min(all.hosts.len()) {
                if self.parked[h].is_some() && self.cur[h].as_ref().map(|r| r.job) == Some(self.prefix) {
                    let m = self.parked[h].take().unwrap();
                    self.answer(h, &mut all.hosts[h], &m, cx);
                }
            }
            // The hosts running a job (but those waiting for their turn), and those starting with a share.
            let who: Vec<usize> = (0..n.min(all.hosts.len()))
                .filter(|&h| {
                    (self.cur[h].is_some() && self.parked[h].is_none()) || (!all.ready[h] && !self.queue[h].is_empty())
                })
                .collect();
            let coming = all.hosts.len() < n && all.arriving.is_some();
            if who.is_empty() {
                if !coming {
                    break;
                }
                if let Some(e) = all.arrivals(Some(start_by.saturating_duration_since(Instant::now()))) {
                    self.unstarted(all, n, &e);
                }
                continue;
            }
            let mut fds: Vec<libc::pollfd> =
                who.iter().map(|&h| libc::pollfd { fd: all.hosts[h].fd(), events: libc::POLLIN, revents: 0 }).collect();
            let deadline = |t: &Turn, h: usize| t.cur[h].as_ref().map_or(start_by, |r| r.deadline);
            let soonest = who.iter().map(|&h| deadline(&self, h)).min().unwrap();
            let mut wait = if who.iter().any(|&h| all.hosts[h].has_buffered()) {
                0
            } else {
                soonest.saturating_duration_since(Instant::now()).as_millis().min(i32::MAX as u128) as i32
            };
            if coming {
                // Hosts still to come: look for them every millisecond.
                wait = wait.min(1);
            }
            // SAFETY: `fds` are valid pollfds.
            let r = unsafe { libc::poll(fds.as_mut_ptr(), fds.len() as libc::nfds_t, wait) };
            if r < 0 {
                if std::io::Error::last_os_error().kind() == std::io::ErrorKind::Interrupted {
                    continue;
                }
                for &h in &who {
                    self.fail(h, "proc-macro hosts: poll failed".into());
                }
                continue;
            }
            for (k, &h) in who.iter().enumerate() {
                let late = deadline(&self, h) <= Instant::now();
                if fds[k].revents == 0 && !late && !all.hosts[h].has_buffered() {
                    continue;
                }
                if !all.ready[h] {
                    // Up (or late: the handshake reports the timeout).
                    match all.handshake(h) {
                        Ok(()) => {
                            if self.log {
                                let ms = t0.elapsed().as_secs_f64() * 1e3;
                                eprintln!("[pm] host {h} up after {ms:.3} ms of the turn");
                            }
                            self.next(h, &mut all.hosts[h]);
                        }
                        Err(e) => {
                            self.to_first(h, &mut all.hosts[0], &e);
                        }
                    }
                    continue;
                }
                let hosts = &mut all.hosts;
                // Readable (or late: `recv` reports the timeout and stops the host).
                let (j, deadline) = self.cur[h].as_ref().map(|r| (r.job, r.deadline)).unwrap();
                let name = hosts[h].name(self.jobs[j].index);
                let got = hosts[h].recv(deadline, &name).and_then(|m| Host::reply(&m).map(|r| (m, r)));
                match got {
                    Err(e) => self.fail(h, e),
                    Ok((m, Err(()))) => {
                        if changes_state(m.get(1).copied().unwrap_or(0)) && j != self.prefix {
                            self.parked[h] = Some(m);
                        } else {
                            self.answer(h, &mut hosts[h], &m, cx);
                        }
                    }
                    Ok((_, Ok(out))) => {
                        let run = self.cur[h].take().unwrap();
                        if self.log {
                            let ms = run.t0.elapsed().as_secs_f64() * 1e3;
                            self.busy += ms;
                            eprintln!("[pm] {name} (invocation {j} of {}) on host {h}: {ms:.3} ms", self.jobs.len());
                        }
                        self.res[j] = Some(Ok(out));
                        self.next(h, &mut hosts[h]);
                    }
                }
            }
            while self.prefix < self.jobs.len() && self.res[self.prefix].is_some() {
                self.prefix += 1;
            }
        }
        if self.log {
            let (ms, k) = (t0.elapsed().as_secs_f64() * 1e3, self.jobs.len());
            eprintln!("[pm] turn: {k} invocations on {n} hosts in {ms:.3} ms ({:.3} ms of invocations)", self.busy);
        }
        self.res.into_iter().map(|r| r.unwrap_or_else(|| Err("proc-macro host: no output".into()))).collect()
    }

    /// Sends host `h` its next job.
    fn next(&mut self, h: usize, host: &mut Host) {
        let Some(j) = self.queue[h].pop_front() else { return };
        let job = &self.jobs[j];
        let t0 = Instant::now();
        match host.send_job(job.index, job.globals, job.attr.as_deref(), &job.input) {
            Ok(()) => {
                self.cur[h] = Some(Run { job: j, deadline: t0 + host.timeout(), t0 });
            }
            Err(e) => {
                self.res[j] = Some(Err(e.clone()));
                self.fail(h, e);
            }
        }
    }

    /// Answers host `h`'s request `m` for its job.
    fn answer(&mut self, h: usize, host: &mut Host, m: &[u8], cx: &mut dyn PmServices) {
        let j = self.cur[h].as_ref().map(|r| r.job).unwrap();
        cx.set_node(self.jobs[j].node);
        if let Err(e) = host.answer(m, cx) {
            self.fail(h, e);
        }
    }

    /// The hosts `all` could not start (`e`): their shares go to the first host.
    fn unstarted(&mut self, all: &mut Hosts, n: usize, e: &str) {
        for h in all.hosts.len()..n {
            self.to_first(h, &mut all.hosts[0], e);
        }
    }

    /// Host `h` did not start (`e`): its share goes to the first host, merged in invocation order (a host's share
    /// stays in order, so the turn still ends).
    fn to_first(&mut self, h: usize, first: &mut Host, e: &str) {
        if self.log {
            eprintln!("[pm] host {h} did not start ({e}): its share goes to host 0");
        }
        let mut q: Vec<usize> = std::mem::take(&mut self.queue[h]).into_iter().chain(self.queue[0].drain(..)).collect();
        q.sort_unstable();
        self.queue[0] = q.into();
        if self.cur[0].is_none() {
            self.next(0, first);
        }
    }

    /// Host `h` failed (`e`): its job and the rest of its share fail with it.
    fn fail(&mut self, h: usize, e: String) {
        self.parked[h] = None;
        for j in self.cur[h].take().map(|r| r.job).into_iter().chain(self.queue[h].drain(..)) {
            self.res[j] = Some(Err(e.clone()));
        }
    }
}
