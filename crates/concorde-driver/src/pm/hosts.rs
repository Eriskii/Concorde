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
use crate::libs::Graph;
use crate::pipeline::Cfg;
use concorde_cpu::{FxMap, FxSet};
use concorde_expand::procmacro::{NO_FILE, PmDecl, PmHost, PmJob, PmOut, PmServices, PmSpan, PmTok, changes_state};
use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{Receiver, TryRecvError};
use std::time::{Duration, Instant};

/// Whether `k` is a per-crate Cargo environment variable that proc macros (e.g. `bevy_macro_utils::BevyManifest`)
/// read via `std::env::var` / `std::env::var_os`.
fn is_crate_env_key(k: &str) -> bool {
    matches!(
        k,
        "CARGO_MANIFEST_DIR" | "CARGO_MANIFEST_PATH" | "CARGO_CRATE_NAME" | "CARGO_PRIMARY_PACKAGE" | "OUT_DIR"
    ) || k.starts_with("CARGO_PKG_")
        || k.starts_with("CARGO_FEATURE_")
}

/// Walks ancestors of `path` to find the nearest directory containing `Cargo.toml` (fallback for `CARGO_MANIFEST_DIR`).
pub(crate) fn find_cargo_manifest_dir(path: &Path) -> Option<PathBuf> {
    let start = if path.is_dir() { path } else { path.parent()? };
    start.ancestors().find(|d| d.join("Cargo.toml").is_file()).map(Path::to_path_buf)
}

#[derive(Clone, Debug)]
struct CrateEntry {
    /// Canonical crate directory prefix (matched longest-prefix-first against invocation source files).
    dir: PathBuf,
    /// Per-crate Cargo environment variables (`CARGO_MANIFEST_DIR`, `CARGO_PKG_*`, `CARGO_FEATURE_*`, `OUT_DIR`, ...).
    env: Vec<(String, String)>,
}

/// Per-crate Cargo environments for a shared proc-macro host, indexed by crate directory prefix with O(1) span-file
/// and hygiene-context caches so consecutive macros in the same crate incur zero IPC overhead.
#[derive(Default)]
pub struct CrateEnvs {
    entries: Vec<CrateEntry>,
    default_idx: usize,
    file_crate: FxMap<u32, usize>,
    ctx_file: FxMap<u32, u32>,
}

impl CrateEnvs {
    fn build_entry(
        root: &Path,
        raw_env: &[(String, String)],
        extra: &[(String, String)],
        canon_cache: &mut FxMap<PathBuf, PathBuf>,
    ) -> CrateEntry {
        let mut env: Vec<(String, String)> =
            raw_env.iter().filter(|(k, _)| is_crate_env_key(k)).cloned().collect();
        for (k, v) in extra {
            if let Some(slot) = env.iter_mut().find(|(ek, _)| ek == k) {
                slot.1 = v.clone();
            } else {
                env.push((k.clone(), v.clone()));
            }
        }
        let manifest_dir = env
            .iter()
            .find(|(k, _)| k == "CARGO_MANIFEST_DIR")
            .map(|(_, v)| PathBuf::from(v))
            .or_else(|| {
                let found = find_cargo_manifest_dir(root)?;
                env.push(("CARGO_MANIFEST_DIR".into(), found.to_string_lossy().into_owned()));
                Some(found)
            });
        let raw_dir = manifest_dir.unwrap_or_else(|| root.parent().unwrap_or(root).to_path_buf());
        let dir = if let Some(cached) = canon_cache.get(&raw_dir) {
            cached.clone()
        } else {
            let c = std::fs::canonicalize(&raw_dir).unwrap_or_else(|_| raw_dir.clone());
            canon_cache.insert(raw_dir, c.clone());
            c
        };
        CrateEntry { dir, env }
    }

    /// Builds the per-crate environment table for the user crate (`user_root`) and every library in `graph`.
    pub fn from_graph(cfg: &Cfg, user_root: &Path, graph: &Graph) -> CrateEnvs {
        let mut canon_cache: FxMap<PathBuf, PathBuf> =
            FxMap::with_capacity_and_hasher(graph.libs.len() + 1, Default::default());
        let user_env: Vec<(String, String)> = std::env::vars().collect();
        let user_entry = Self::build_entry(user_root, &user_env, &cfg.env_set, &mut canon_cache);
        let user_dir = user_entry.dir.clone();
        let mut seen_dirs: FxSet<PathBuf> =
            FxSet::with_capacity_and_hasher(graph.libs.len() + 1, Default::default());
        seen_dirs.insert(user_dir.clone());
        let mut entries = Vec::with_capacity(graph.libs.len() + 1);
        entries.push(user_entry);
        for m in &graph.libs {
            if !cfg.pm_host && super::is_pm(m) {
                continue;
            }
            let e = Self::build_entry(&m.root, &m.env, &[], &mut canon_cache);
            if seen_dirs.insert(e.dir.clone()) {
                entries.push(e);
            }
        }
        // Longest directory prefix first so workspace member crates match before their parent workspace root.
        entries.sort_by(|a, b| b.dir.as_os_str().len().cmp(&a.dir.as_os_str().len()));
        let default_idx = entries.iter().position(|e| e.dir == user_dir).unwrap_or(0);
        CrateEnvs { entries, default_idx, file_crate: FxMap::default(), ctx_file: FxMap::default() }
    }

    /// Resolves the crate entry index for a proc-macro invocation's `call_site` span (walking out of `macro_rules!`
    /// expansions to the outermost call site so derives emitted by macros in another crate get the calling crate's env).
    pub(crate) fn crate_for_span(&mut self, call_site: PmSpan, cx: &mut dyn PmServices) -> usize {
        if self.entries.is_empty() {
            return 0;
        }
        let mut sp = call_site;
        if sp.ctx != 0 {
            if let Some(&file) = self.ctx_file.get(&sp.ctx) {
                sp.file = file;
            } else {
                for _ in 0..256 {
                    match cx.span_parent(sp) {
                        Some(p) => sp = p,
                        None => break,
                    }
                }
                self.ctx_file.insert(call_site.ctx, sp.file);
            }
        }
        if sp.file == NO_FILE {
            return self.default_idx;
        }
        if let Some(&idx) = self.file_crate.get(&sp.file) {
            return idx;
        }
        let info = cx.span_info(sp);
        let raw = info.local.as_deref().unwrap_or(&info.file);
        let idx = self.match_path(Path::new(raw));
        self.file_crate.insert(sp.file, idx);
        idx
    }

    fn match_path(&mut self, path: &Path) -> usize {
        if let Some(i) = self.entries.iter().position(|e| path.starts_with(&e.dir)) {
            return i;
        }
        let canon = std::fs::canonicalize(path).ok();
        if let Some(c) = canon.as_deref()
            && let Some(i) = self.entries.iter().position(|e| c.starts_with(&e.dir))
        {
            return i;
        }
        let probe = canon.as_deref().unwrap_or(path);
        if let Some(dir) = find_cargo_manifest_dir(probe) {
            let cdir = std::fs::canonicalize(&dir).unwrap_or(dir);
            if let Some(i) = self.entries.iter().position(|e| e.dir == cdir) {
                return i;
            }
            let env = vec![("CARGO_MANIFEST_DIR".into(), cdir.to_string_lossy().into_owned())];
            let idx = self.entries.len();
            self.entries.push(CrateEntry { dir: cdir, env });
            return idx;
        }
        self.default_idx
    }

    pub(crate) fn env_of(&self, idx: usize) -> &[(String, String)] {
        self.entries.get(idx).map_or(&[], |e| e.env.as_slice())
    }
}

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
    crates: CrateEnvs,
    /// The most hosts a turn runs on.
    size: usize,
}

/// The most hosts a turn runs on: `CONCORDE_PM_HOSTS`, else up to 16 parallel hosts matching the machine's CPU thread
/// count so large proc-macro turns (e.g. 4,389 derives in Bevy) saturate all cores while the driver waits.
fn size() -> usize {
    match std::env::var("CONCORDE_PM_HOSTS").ok().and_then(|v| v.parse::<usize>().ok()) {
        Some(n) => n.max(1),
        None => concorde_cpu::Capabilities::global().cpu_threads.clamp(1, 16),
    }
}

/// Relative runtime multiplier for known heavy derive/attribute proc macros so they dispatch at `t = 0` (LPT).
fn macro_weight(name: &str) -> usize {
    match name {
        "Logos" => 32,
        "ShaderType" | "Reflect" | "FromBytes" | "IntoBytes" | "TryFromBytes" | "Pod" | "Deserialize" | "Serialize"
        | "Bundle" | "Component" => 8,
        _ => 1,
    }
}

/// Estimated cost of a proc-macro job (`PmTok` is already a flat stream including all nested group tokens).
fn job_weight(job: &PmJob, decls: &[(u32, PmDecl)]) -> usize {
    let base = 64 + job.input.len() + job.attr.as_ref().map_or(0, Vec::len);
    let mult = decls.get(job.index as usize).map_or(1, |(_, d)| macro_weight(&d.name));
    base.saturating_mul(mult)
}

/// Number of hosts pre-spawned at `Hosts::start`: keeps small turns (`1..=4` invocations, e.g. unit tests and
/// single-macro crates) from spawning 16 OS processes while large turns lazily grow up to `size()` on demand.
fn initial_hosts(size: usize) -> usize {
    size.min(4)
}

impl Hosts {
    /// Starts the hosts of `exe` and waits for the first: up to `initial_hosts(size)` hosts warm up immediately on a
    /// background thread, and `expand_many` grows lazily up to `size` whenever a turn has more jobs.
    /// `env` is what `proc_macro::tracked::env_var` sees first (`--env-set`); `crates` holds per-crate Cargo envs.
    pub fn start(exe: &std::path::Path, env: &[(String, String)], crates: CrateEnvs) -> Result<Hosts, String> {
        let first = Host::spawn(exe)?;
        let (exe, env, size) = (exe.to_path_buf(), env.to_vec(), size());
        let mut h = Hosts { hosts: vec![first], ready: vec![false], arriving: None, planned: 1, exe, env, crates, size };
        h.handshake(0)?;
        let warm = initial_hosts(size);
        if warm > 1 {
            h.grow(warm);
        }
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

impl Drop for Hosts {
    fn drop(&mut self) {
        if let Some(rx) = self.arriving.take() {
            while let Ok(r) = rx.try_recv() {
                if let Ok(h) = r {
                    self.hosts.push(h);
                }
            }
        }
        for h in &mut self.hosts {
            h.kill_now();
        }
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
        let c = self.crates.crate_for_span(g[1], cx);
        self.hosts[0].expand_with_env(c, self.crates.env_of(c), index, g, attr, input, cx)
    }

    fn expand_many(&mut self, jobs: &[PmJob], cx: &mut dyn PmServices) -> Vec<Result<PmOut, String>> {
        let job_crates: Vec<usize> = jobs.iter().map(|j| self.crates.crate_for_span(j.globals[1], cx)).collect();
        let n = self.size.min(jobs.len());
        if n <= 1 {
            return self.expand_many_single(jobs, &job_crates, cx);
        }
        self.grow(n);
        let n = n.min(self.planned);
        if n <= 1 {
            return self.expand_many_single(jobs, &job_crates, cx);
        }
        let decls = &self.hosts[0].decls;
        Turn::new(jobs, &job_crates, decls, n).run(self, cx)
    }
}

impl Hosts {
    fn expand_many_single(
        &mut self,
        jobs: &[PmJob],
        job_crates: &[usize],
        cx: &mut dyn PmServices,
    ) -> Vec<Result<PmOut, String>> {
        jobs.iter()
            .zip(job_crates)
            .map(|(j, &c)| {
                cx.set_node(j.node);
                self.hosts[0].expand_with_env(
                    c,
                    self.crates.env_of(c),
                    j.index,
                    j.globals,
                    j.attr.as_deref(),
                    &j.input,
                    cx,
                )
            })
            .collect()
    }
}

/// A host's invocation in flight.
struct Run {
    job: usize,
    deadline: Instant,
    t0: Instant,
}

/// One turn on `n` hosts using dynamic 1-at-a-time LPT (heaviest job first) work-stealing dispatch.
struct Turn<'a> {
    jobs: &'a [PmJob],
    /// Per job: crate index into `Hosts::crates`.
    job_crates: &'a [usize],
    /// Shared priority queue of remaining job indices, sorted descending by `job_weight` (LPT). Entries lazily skipped
    /// via `in_pending` when `prefix` is pulled early for `changes_state` deadlock-freedom.
    pending: VecDeque<usize>,
    in_pending: Vec<bool>,
    cur: Vec<Option<Run>>,
    /// Per host: a request that changes the compiler's state, waiting until every earlier job has its output.
    parked: Vec<Option<Vec<u8>>>,
    /// Per host: failed to start or died mid-turn (never dispatched to again).
    dead: Vec<bool>,
    /// Number of non-dead host slots (`0..n`).
    live: usize,
    res: Vec<Option<Result<PmOut, String>>>,
    /// Jobs `0..prefix` have their outputs.
    prefix: usize,
    log: bool,
    /// The invocations' time summed (`CONCORDE_PM_LOG`).
    busy: f64,
}

impl<'a> Turn<'a> {
    fn new(jobs: &'a [PmJob], job_crates: &'a [usize], decls: &[(u32, PmDecl)], n: usize) -> Turn<'a> {
        let mut order: Vec<(usize, usize)> =
            jobs.iter().enumerate().map(|(j, job)| (job_weight(job, decls), j)).collect();
        // Descending weight, tie-break by ascending original index for deterministic dispatch order.
        order.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        let pending: VecDeque<usize> = order.into_iter().map(|(_, j)| j).collect();
        Turn {
            jobs,
            job_crates,
            pending,
            in_pending: vec![true; jobs.len()],
            cur: (0..n).map(|_| None).collect(),
            parked: vec![None; n],
            dead: vec![false; n],
            live: n,
            res: (0..jobs.len()).map(|_| None).collect(),
            prefix: 0,
            log: std::env::var_os("CONCORDE_PM_LOG").is_some(),
            busy: 0.0,
        }
    }

    /// Removes stale tombstones from the front of `pending` and reports whether any undispatched jobs remain.
    fn has_pending(&mut self) -> bool {
        while let Some(&j) = self.pending.front() {
            if self.in_pending[j] {
                return true;
            }
            self.pending.pop_front();
        }
        false
    }

    /// Pops the next job for an idle host: heaviest remaining job (LPT), except pulls `self.prefix` in O(1) whenever
    /// any host is parked on `changes_state` or this is the last unbusy live host (guaranteeing `self.prefix` always
    /// makes forward progress and `changes_state` can never deadlock).
    fn take_next(&mut self) -> Option<usize> {
        let running = self.cur.iter().filter(|c| c.is_some()).count();
        let any_parked = self.parked.iter().any(Option::is_some);
        if self.prefix < self.jobs.len()
            && self.in_pending[self.prefix]
            && (any_parked || running + 1 >= self.live)
        {
            self.in_pending[self.prefix] = false;
            return Some(self.prefix);
        }
        while let Some(j) = self.pending.pop_front() {
            if std::mem::replace(&mut self.in_pending[j], false) {
                return Some(j);
            }
        }
        None
    }

    fn run(mut self, all: &mut Hosts, cx: &mut dyn PmServices) -> Vec<Result<PmOut, String>> {
        let n = self.cur.len();
        let t0 = Instant::now();
        let mut msg = Vec::with_capacity(64 << 10);
        // A host still starting is waited for as long as an invocation may take.
        let start_by = t0 + all.hosts[0].timeout();
        if let Some(e) = all.arrivals(None) {
            self.unstarted(all, n, &e);
        }
        for h in 0..n.min(all.hosts.len()) {
            if !self.dead[h] && all.ready[h] {
                self.next(h, &mut all.hosts[h], &all.crates);
            }
        }
        while self.prefix < self.jobs.len() {
            if let Some(e) = all.arrivals(None) {
                self.unstarted(all, n, &e);
            }
            // Feed any idle ready host (e.g. if `arrivals` reduced `live` or another host failed).
            if self.has_pending() {
                for h in 0..n.min(all.hosts.len()) {
                    if !self.dead[h] && all.ready[h] && self.cur[h].is_none() {
                        self.next(h, &mut all.hosts[h], &all.crates);
                    }
                }
            }
            // The state-changing request of the lowest job without an output (its host is running it).
            for h in 0..n.min(all.hosts.len()) {
                if self.parked[h].is_some() && self.cur[h].as_ref().map(|r| r.job) == Some(self.prefix) {
                    let m = self.parked[h].take().unwrap();
                    self.answer(h, &mut all.hosts[h], &m, cx);
                }
            }
            let more = self.has_pending();
            // The hosts running a job (but those waiting for their turn), and those starting while work remains.
            let who: Vec<usize> = (0..n.min(all.hosts.len()))
                .filter(|&h| {
                    !self.dead[h]
                        && ((self.cur[h].is_some() && self.parked[h].is_none()) || (!all.ready[h] && more))
                })
                .collect();
            let coming = more && all.hosts.len() < n && all.arriving.is_some();
            if who.is_empty() {
                if !coming {
                    // Fallback: if all other hosts died leaving a single parked host, unpark the lowest-job one.
                    if let Some(h) = (0..n.min(all.hosts.len()))
                        .filter(|&h| !self.dead[h] && self.parked[h].is_some())
                        .min_by_key(|&h| self.cur[h].as_ref().map_or(usize::MAX, |r| r.job))
                    {
                        let m = self.parked[h].take().unwrap();
                        self.answer(h, &mut all.hosts[h], &m, cx);
                        continue;
                    }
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
                            self.next(h, &mut all.hosts[h], &all.crates);
                        }
                        Err(e) => {
                            self.mark_dead(h, &e);
                        }
                    }
                    continue;
                }
                let (hosts, crates) = (&mut all.hosts, &all.crates);
                // Readable (or late: `recv` reports the timeout and stops the host).
                let (j, deadline) = self.cur[h].as_ref().map(|r| (r.job, r.deadline)).unwrap();
                let name = hosts[h].name(self.jobs[j].index);
                let got = hosts[h].recv_into(&mut msg, deadline, &name).and_then(|()| Host::reply(&msg));
                match got {
                    Err(e) => self.fail(h, e),
                    Ok(Err(())) => {
                        if changes_state(msg.get(1).copied().unwrap_or(0)) && j != self.prefix {
                            self.parked[h] = Some(std::mem::replace(&mut msg, Vec::with_capacity(64 << 10)));
                        } else {
                            self.answer(h, &mut hosts[h], &msg, cx);
                        }
                    }
                    Ok(Ok(out)) => {
                        let run = self.cur[h].take().unwrap();
                        if self.log {
                            let ms = run.t0.elapsed().as_secs_f64() * 1e3;
                            self.busy += ms;
                            eprintln!("[pm] {name} (invocation {j} of {}) on host {h}: {ms:.3} ms", self.jobs.len());
                        }
                        self.res[j] = Some(Ok(out));
                        while self.prefix < self.jobs.len() && self.res[self.prefix].is_some() {
                            self.prefix += 1;
                        }
                        self.next(h, &mut hosts[h], crates);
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

    /// Sends host `h` its next dynamically-claimed LPT job (updating its per-crate Cargo env if the crate changed).
    fn next(&mut self, h: usize, host: &mut Host, crates: &CrateEnvs) {
        let Some(j) = self.take_next() else { return };
        let job = &self.jobs[j];
        let c = self.job_crates[j];
        let t0 = Instant::now();
        match host.send_job_with_env(c, crates.env_of(c), job.index, job.globals, job.attr.as_deref(), &job.input) {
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

    /// Marks host slot `h` dead so remaining live hosts continue pulling from the shared `pending` queue.
    fn mark_dead(&mut self, h: usize, e: &str) {
        if !std::mem::replace(&mut self.dead[h], true) {
            self.live = self.live.saturating_sub(1);
            if self.log {
                eprintln!("[pm] host {h} unavailable ({e}): remaining {live} hosts continue", live = self.live);
            }
        }
    }

    /// Marks any host slots `all` could not start as dead so live hosts take all remaining work.
    fn unstarted(&mut self, all: &mut Hosts, n: usize, e: &str) {
        for h in all.hosts.len()..n {
            self.mark_dead(h, e);
        }
    }

    /// Host `h` failed (`e`): fail its in-flight job, mark `h` dead, and if no live hosts remain fail pending jobs.
    fn fail(&mut self, h: usize, e: String) {
        self.parked[h] = None;
        if let Some(run) = self.cur[h].take() {
            self.res[run.job] = Some(Err(e.clone()));
        }
        self.mark_dead(h, &e);
        if self.live == 0 {
            while let Some(j) = self.pending.pop_front() {
                if std::mem::replace(&mut self.in_pending[j], false) {
                    self.res[j] = Some(Err(e.clone()));
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::libs::Manifest;
    use concorde_expand::procmacro::PmSpanInfo;

    struct FakeServices {
        files: Vec<String>,
        parents: FxMap<u32, PmSpan>,
    }

    impl PmServices for FakeServices {
        fn lex(&mut self, _: &str, _: PmSpan) -> Result<Vec<PmTok>, String> {
            Ok(vec![])
        }
        fn literal(&mut self, _: &str) -> Result<(u8, u8, String, Option<String>), String> {
            Err("unused".into())
        }
        fn span_info(&mut self, s: PmSpan) -> PmSpanInfo {
            let p = self.files[s.file as usize].clone();
            PmSpanInfo { file: p.clone(), local: Some(p), ..Default::default() }
        }
        fn ident(&mut self, _: &str) -> Option<String> {
            None
        }
        fn span_parent(&mut self, s: PmSpan) -> Option<PmSpan> {
            self.parents.get(&s.ctx).copied()
        }
        fn expand_expr(&mut self, _: &[PmTok]) -> Option<Vec<PmTok>> {
            None
        }
    }

    #[test]
    fn resolves_per_crate_cargo_manifest_dir() {
        let tmp = std::env::temp_dir().join(format!("concorde-pm-env-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let ws_root = tmp.join("ws");
        let app_dir = ws_root.join("crates/bevy_app");
        let fallback_dir = tmp.join("ext_crate");
        std::fs::create_dir_all(ws_root.join("src")).unwrap();
        std::fs::create_dir_all(app_dir.join("src")).unwrap();
        std::fs::create_dir_all(fallback_dir.join("src/nested")).unwrap();
        std::fs::write(ws_root.join("Cargo.toml"), "[package]\nname=\"probe_b\"\n").unwrap();
        std::fs::write(app_dir.join("Cargo.toml"), "[package]\nname=\"bevy_app\"\n").unwrap();
        std::fs::write(fallback_dir.join("Cargo.toml"), "[package]\nname=\"ext_crate\"\n").unwrap();
        let user_src = ws_root.join("src/main.rs");
        let app_lib = app_dir.join("src/lib.rs");
        let app_sched = app_dir.join("src/main_schedule.rs");
        let ext_file = fallback_dir.join("src/nested/mod.rs");
        for f in [&user_src, &app_lib, &app_sched, &ext_file] {
            std::fs::write(f, "").unwrap();
        }
        // Ancestor Cargo.toml discovery from nested source file.
        assert_eq!(find_cargo_manifest_dir(&ext_file).unwrap(), fallback_dir);

        let mut graph = Graph::default();
        graph.libs.push(Manifest {
            name: "bevy_app".into(),
            crate_type: "lib".into(),
            root: app_lib.clone(),
            env: vec![
                ("CARGO_MANIFEST_DIR".into(), app_dir.to_string_lossy().into_owned()),
                ("CARGO_PKG_NAME".into(), "bevy_app".into()),
                ("UNRELATED_ENV".into(), "ignored".into()),
            ],
            ..Default::default()
        });
        let cfg = Cfg {
            env_set: vec![("CARGO_MANIFEST_DIR".into(), ws_root.to_string_lossy().into_owned())],
            ..Default::default()
        };
        let mut envs = CrateEnvs::from_graph(&cfg, &user_src, &graph);
        let mut parents = FxMap::default();
        // Macro expansion context 7 inside `bevy_ecs` (file 2) whose call site is `app_sched` (file 1).
        parents.insert(7, PmSpan { lo: 0, hi: 1, ctx: 0, file: 1 });
        let mut cx = FakeServices {
            files: vec![
                user_src.to_string_lossy().into_owned(),
                app_sched.to_string_lossy().into_owned(),
                ext_file.to_string_lossy().into_owned(),
            ],
            parents,
        };
        let i_user = envs.crate_for_span(PmSpan { lo: 0, hi: 1, ctx: 0, file: 0 }, &mut cx);
        let i_app = envs.crate_for_span(PmSpan { lo: 0, hi: 1, ctx: 0, file: 1 }, &mut cx);
        let i_macro_in_app = envs.crate_for_span(PmSpan { lo: 0, hi: 1, ctx: 7, file: 2 }, &mut cx);
        let i_ext = envs.crate_for_span(PmSpan { lo: 0, hi: 1, ctx: 0, file: 2 }, &mut cx);
        assert_ne!(i_user, i_app);
        assert_eq!(i_app, i_macro_in_app);
        let get = |idx: usize, key: &str| {
            envs.env_of(idx).iter().find(|(k, _)| k == key).map(|(_, v)| v.as_str())
        };
        assert_eq!(get(i_app, "CARGO_PKG_NAME"), Some("bevy_app"));
        assert_eq!(get(i_app, "CARGO_MANIFEST_DIR"), Some(app_dir.to_string_lossy().as_ref()));
        assert_eq!(get(i_app, "UNRELATED_ENV"), None);
        assert_eq!(get(i_user, "CARGO_MANIFEST_DIR"), Some(ws_root.to_string_lossy().as_ref()));
        assert_eq!(
            get(i_ext, "CARGO_MANIFEST_DIR"),
            Some(std::fs::canonicalize(&fallback_dir).unwrap().to_string_lossy().as_ref())
        );
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn dynamic_lpt_dispatches_logos_first_and_prevents_prefix_deadlock() {
        let decl = |index: u32, name: &str| {
            (0u32, PmDecl { name: name.into(), kind: 0, index, attrs: vec![] })
        };
        let decls = vec![decl(0, "Debug"), decl(1, "Reflect"), decl(2, "Logos")];
        let mk_job = |index: u32, n_toks: usize| PmJob {
            index,
            globals: [PmSpan::default(); 3],
            attr: None,
            input: vec![PmTok::default(); n_toks],
            node: 0,
        };
        // Job 0: tiny Debug, Job 1: medium Reflect, Job 2: big Logos, Job 3: small Debug.
        let jobs = vec![mk_job(0, 10), mk_job(1, 50), mk_job(2, 200), mk_job(3, 20)];
        let crates = vec![0; jobs.len()];
        let mut turn = Turn::new(&jobs, &crates, &decls, 3);
        let now = Instant::now();
        // Host 0 gets Logos (job 2) immediately at t = 0!
        let j0 = turn.take_next().unwrap();
        assert_eq!(j0, 2);
        turn.cur[0] = Some(Run { job: j0, deadline: now, t0: now });
        // Host 1 gets Reflect (job 1).
        let j1 = turn.take_next().unwrap();
        assert_eq!(j1, 1);
        turn.cur[1] = Some(Run { job: j1, deadline: now, t0: now });
        // Host 2 is the last live host (running + 1 == live == 3): must pull prefix (job 0) so `changes_state` cannot
        // deadlock even if jobs 2 and 1 both call `expand_expr`.
        let j2 = turn.take_next().unwrap();
        assert_eq!(j2, 0);
        turn.cur[2] = Some(Run { job: j2, deadline: now, t0: now });
        // Once a host finishes, it picks up the remaining job 3 (skipping tombstoned job 0).
        turn.cur[2] = None;
        assert_eq!(turn.take_next(), Some(3));
        assert_eq!(turn.take_next(), None);
        assert!(!turn.has_pending());
    }

    #[test]
    fn initial_hosts_caps_eager_prewarm_at_four() {
        assert_eq!(initial_hosts(1), 1);
        assert_eq!(initial_hosts(2), 2);
        assert_eq!(initial_hosts(4), 4);
        assert_eq!(initial_hosts(8), 4);
        assert_eq!(initial_hosts(16), 4);
    }
}
