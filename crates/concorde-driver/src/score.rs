//! The scoreboard: wall time per stage, how many bodies got through each stage, the most common failure reasons per
//! stage, and what was emitted. Printed by `--timings` and by `concorde scoreboard`.

use concorde_lower::{Stats, class};
use concorde_ty::dump::DefPaths;
use std::collections::HashMap;

/// Failure stages, in pipeline order.
pub const STAGES: [&str; 4] = ["parse", "prepare", "check", "lower"];
const TOP: usize = 10;

#[derive(Default)]
pub struct Score {
    pub crates: Vec<String>,
    pub threads: usize,
    pub total_ms: f64,
    /// `(name, ms, is a sub-stage)`.
    pub stages: Vec<(String, f64, bool)>,
    pub notes: Vec<String>,
    pub with_body: usize,
    pub with_body_consts: usize,
    pub no_body: usize,
    pub parsed: usize,
    pub prepared: usize,
    pub invocations: usize,
    pub expand_failed: usize,
    pub queries: usize,
    pub unresolved: usize,
    pub inner_items: usize,
    pub bodies_with_items: usize,
    pub unexpanded: usize,
    pub checked: usize,
    pub clean: usize,
    pub roots: usize,
    pub roots_consts: usize,
    /// Function id of each root -> whether it is a const/static initializer.
    pub root_kind: HashMap<u32, bool>,
    /// Roots that ended up stubbed (lowering or back end): fns, initializers.
    pub roots_stubbed: [usize; 2],
    pub ok: [usize; class::N],
    pub stubbed: [usize; class::N],
    pub reach_stubs: usize,
    /// First reachable stub (`"{name}: {reason}"`) for zero-cost 1-line warnings when `reach_stubs > 0`.
    pub first_reach_stub: Option<String>,
    /// Reachable stubs belonging to user (`own`) crates: hard compile error on normal builds.
    pub reach_user_stubs: usize,
    pub first_reach_user_stub: Option<String>,
    /// Functions lowered fine but rejected by the back end (stubbed in place).
    pub codegen_stubs: usize,
    pub user_stubs: usize,
    pub reach_funcs: usize,
    pub reach_statics: usize,
    pub all_statics: usize,
    /// Of the statics `main` reaches, those whose value is data (no initializer runs before `main`).
    pub data_statics: usize,
    /// Failure reasons per stage (normalized), with counts.
    pub fails: [HashMap<String, usize>; 4],
    pub reach_examples: Vec<String>,
    pub funcs: usize,
    pub ops: usize,
    pub blocks: usize,
    pub code_bound_words: u64,
    pub out_bytes: u64,
}

/// A reason with the specifics that would split one cause into many lines removed: def paths and numbers.
pub fn reason_key(s: &str) -> String {
    let mut out: Vec<String> = vec![];
    for w in s.split_whitespace() {
        let w = if w.contains("::") && !w.starts_with('`') {
            "<path>".to_string()
        } else {
            let mut o = String::new();
            let mut digit = false;
            for c in w.chars() {
                if c.is_ascii_digit() {
                    if !digit {
                        o.push('N');
                    }
                    digit = true;
                } else {
                    o.push(c);
                    digit = false;
                }
            }
            o
        };
        if out.last() != Some(&w) || w != "<path>" {
            out.push(w);
        }
    }
    let mut r = out.join(" ");
    if r.len() > 110 {
        let mut cut = 107;
        while !r.is_char_boundary(cut) {
            cut -= 1;
        }
        r.truncate(cut);
        r.push_str("...");
    }
    r
}

/// The cause a normalized reason belongs to: without the leading def path, the trailing `[in NODE at byte ..]`, the
/// details after a second `: `, and names in backticks. The histograms are printed by cause (`CONCORDE_FAIL_LIST`
/// lists every failure).
pub fn cause_key(r: &str) -> String {
    let mut s = r.trim_start_matches("<path> ").to_string();
    if let Some(i) = s.find(" [in ") {
        s.truncate(i);
    }
    if let Some(i) = s.find(": ").and_then(|a| s[a + 2..].find(": ").map(|b| a + 2 + b)) {
        s.truncate(i);
    }
    let mut out = String::new();
    let mut in_tick = false;
    for c in s.chars() {
        if c == '`' {
            if !in_tick {
                out.push_str("`..");
            }
            in_tick = !in_tick;
        }
        if !in_tick {
            out.push(c);
        }
    }
    out
}

/// `CONCORDE_FAIL_LIST=<file>` (a dev aid): every failure, one line each, `stage<TAB>name<TAB>reason`, unnormalized.
/// The check's lines create the file, lowering's are appended.
pub fn fail_list(lines: &[String], create: bool) {
    let Some(path) = std::env::var_os("CONCORDE_FAIL_LIST") else { return };
    use std::io::Write;
    let f = std::fs::OpenOptions::new().create(true).write(true).append(!create).truncate(create).open(path);
    if let Ok(mut f) = f {
        for l in lines {
            let _ = writeln!(f, "{l}");
        }
    }
}

fn pct(a: usize, b: usize) -> String {
    if b == 0 { "-".into() } else { format!("{:.1}%", a as f64 * 100.0 / b as f64) }
}

impl Score {
    /// A body's verdict of the type check.
    pub fn verdict(&mut self, v: &concorde_check::exec::Verdict) {
        use concorde_check::exec::Verdict;
        match v {
            Verdict::Clean => self.clean += 1,
            Verdict::Unsupported(u) => self.fail(2, format!("unsupported: {u}")),
            Verdict::TypeError(m) => self.fail(2, format!("type error: {m}")),
            Verdict::ErrorType(k) => self.fail(2, format!("error type at {k}")),
            Verdict::InferLeft(k) => self.fail(2, format!("inference variable left at {k}")),
        }
    }

    /// What the bodies' preparation counted.
    pub fn take_batch(&mut self, batch: &concorde_check::prep::BodyBatch) {
        self.with_body = batch.with_body;
        self.no_body = batch.no_body;
        self.parsed = batch.parsed;
        self.invocations = batch.invocations;
        self.expand_failed = batch.expand_failed;
        self.queries = batch.queries;
        self.unresolved = batch.unresolved;
        self.notes.push(format!(
            "body paths: {} bodies from the front's GPU resolver, {} resolved on the CPU",
            batch.gpu_resolved, batch.cpu_resolved
        ));
        self.inner_items = batch.inner_items;
        self.bodies_with_items = batch.bodies_with_items;
        self.unexpanded = batch.unexpanded;
    }

    pub fn stage(&mut self, name: &str, ms: f64) {
        if std::env::var_os("CONCORDE_PROGRESS").is_some() {
            eprintln!("[progress] {name}: {ms:.1} ms (rss {} MiB)", crate::rss::max_rss() >> 20);
        }
        self.stages.push((name.to_string(), ms, false));
    }

    pub fn stage_sub(&mut self, name: &str, ms: f64) {
        self.stages.push((name.to_string(), ms, true));
    }

    pub fn fail(&mut self, stage: usize, why: String) {
        *self.fails[stage].entry(reason_key(&why)).or_insert(0) += 1;
    }

    fn note_reach(&mut self, full: bool, user: bool, entry: impl FnOnce() -> String) {
        self.reach_stubs += 1;
        if user {
            self.reach_user_stubs += 1;
        }
        let want_ex = full && self.reach_examples.len() < 8;
        let need_user = user && self.first_reach_user_stub.is_none();
        if self.first_reach_stub.is_none() || need_user || want_ex {
            let s = entry();
            if self.first_reach_stub.is_none() {
                self.first_reach_stub = Some(s.clone());
            }
            if need_user {
                self.first_reach_user_stub = Some(s.clone());
            }
            if want_ex {
                self.reach_examples.push(s);
            }
        }
    }

    /// What lowering's stats `ls` add to the scoreboard, built beside codegen and merged via `take_lowering`.
    pub fn of_lowering(ls: &Stats, root_const: Vec<bool>) -> Score {
        let mut s = Score {
            root_kind: ls.root_fids.iter().copied().zip(root_const).collect(),
            ok: ls.ok,
            stubbed: ls.stubbed,
            reach_funcs: ls.reach_funcs,
            reach_statics: ls.reach_statics,
            all_statics: ls.all_statics,
            data_statics: ls.data_statics,
            reach_examples: ls.tls_zeroed.iter().map(|z| format!("thread-local starts zeroed: {z}")).collect(),
            ..Default::default()
        };
        if std::env::var_os("CONCORDE_FAIL_LIST").is_some() {
            let v: Vec<String> = ls.stubs.iter().map(|st| format!("lower\t{}\t{}", st.name, st.reason)).collect();
            fail_list(&v, false);
        }
        for st in &ls.stubs {
            s.fail(3, st.reason.clone());
            if let Some(&c) = s.root_kind.get(&st.fid) {
                s.roots_stubbed[c as usize] += 1;
            }
            if st.reachable {
                s.note_reach(true, st.user, || format!("{}: {}", st.name, st.reason));
            }
            s.user_stubs += st.user as usize;
        }
        s
    }

    /// Takes what `of_lowering` recorded (before `take_rejected`).
    pub fn take_lowering(&mut self, l: Score) {
        self.root_kind = l.root_kind;
        self.ok = l.ok;
        self.stubbed = l.stubbed;
        self.reach_funcs = l.reach_funcs;
        self.reach_statics = l.reach_statics;
        self.all_statics = l.all_statics;
        self.data_statics = l.data_statics;
        let [.., lf] = l.fails;
        for (k, v) in lf {
            *self.fails[3].entry(k).or_insert(0) += v;
        }
        for i in 0..2 {
            self.roots_stubbed[i] += l.roots_stubbed[i];
        }
        self.reach_stubs += l.reach_stubs;
        if self.first_reach_stub.is_none() {
            self.first_reach_stub = l.first_reach_stub;
        }
        self.reach_user_stubs += l.reach_user_stubs;
        if self.first_reach_user_stub.is_none() {
            self.first_reach_user_stub = l.first_reach_user_stub;
        }
        self.reach_examples.extend(l.reach_examples);
        self.user_stubs += l.user_stubs;
    }

    /// Fast path when no scoreboard is printed: counts only reachable lowering stubs and records the first.
    pub fn take_lowering_reach(&mut self, ls: &Stats) {
        for st in ls.stubs.iter().filter(|st| st.reachable) {
            self.note_reach(false, st.user, || format!("{}: {}", st.name, st.reason));
        }
    }

    /// Fast path when no scoreboard is printed: counts only reachable back-end rejections and records the first.
    pub fn take_rejected_reach(&mut self, rj: &[crate::codegen::Rejected], ls: &Stats, paths: &DefPaths) {
        for r in rj.iter().filter(|r| ls.reachable.get(r.func) == Some(&true)) {
            let user = ls.user.get(r.func) == Some(&true);
            self.note_reach(false, user, || format!("{}: {}", ls.name(r.func, paths), r.reason));
        }
    }

    /// One-line warning emitted when `reach_stubs > 0` without `--timings`, naming the first reachable stub.
    pub fn reach_stub_warning(&self, host: bool) -> Option<String> {
        if self.reach_stubs == 0 {
            return None;
        }
        let who = if host { "the proc-macro host reaches" } else { "reachable from main" };
        let tail = match (host, self.first_reach_stub.as_deref()) {
            (true, Some(first)) => format!(" (first: {first})"),
            (true, None) => String::new(),
            (false, Some(first)) => format!(" (first: {first}; --timings lists all)"),
            (false, None) => " (--timings lists why)".into(),
        };
        Some(format!(
            "concorde: warning: {} functions {who} failed to compile and abort if called{tail}",
            self.reach_stubs
        ))
    }

    /// Hard compile error message when `reach_user_stubs > 0` on a normal build (`CONCORDE_ALLOW_STUBS!=1`).
    pub fn reach_stub_error(&self) -> Option<String> {
        if self.reach_user_stubs == 0 {
            return None;
        }
        let s = if self.reach_user_stubs == 1 { "" } else { "s" };
        let first = self.first_reach_user_stub.as_deref().or(self.first_reach_stub.as_deref());
        let tail = match first {
            Some(first) => format!(" (first: {first}; pass --timings for all or CONCORDE_ALLOW_STUBS=1 to emit stubs)"),
            None => " (pass --timings for details or CONCORDE_ALLOW_STUBS=1 to emit stubs)".into(),
        };
        Some(format!("{} user function{s} reachable from main failed to compile{tail}", self.reach_user_stubs))
    }

    /// Functions the back end rejected (stubbed in place): counted as lowering failures of their class.
    pub fn take_rejected(&mut self, rj: &[crate::codegen::Rejected], ls: &Stats, paths: &DefPaths) {
        if std::env::var_os("CONCORDE_FAIL_LIST").is_some() {
            let v: Vec<String> =
                rj.iter().map(|r| format!("codegen\t{}\t{}", ls.name(r.func, paths), r.reason)).collect();
            fail_list(&v, false);
        }
        for r in rj {
            self.fail(3, r.reason.clone());
            if let Some(&c) = self.root_kind.get(&(r.func as u32)) {
                self.roots_stubbed[c as usize] += 1;
            }
            self.codegen_stubs += 1;
            let user = ls.user.get(r.func) == Some(&true);
            if ls.reachable.get(r.func) == Some(&true) {
                self.note_reach(true, user, || format!("{}: {}", ls.name(r.func, paths), r.reason));
            }
            self.user_stubs += user as usize;
        }
    }

    pub fn print(&self, file: &str, err: Option<&String>) {
        eprintln!("concorde build {file}: total {:.1} ms", self.total_ms);
        eprintln!("  crates: {} ({} threads)", self.crates.join(", "), self.threads);
        for (name, v, sub) in &self.stages {
            if *sub { eprintln!("    {name:<36} {v:8.2} ms"); } else { eprintln!("  {name:<38} {v:8.2} ms"); }
        }
        for n in &self.notes {
            eprintln!("  {n}");
        }
        let (fns, roots_fns) =
            (self.with_body.saturating_sub(self.with_body_consts), self.roots.saturating_sub(self.roots_consts));
        let (ok_fns, ok_consts) = (
            roots_fns.saturating_sub(self.roots_stubbed[0]),
            self.roots_consts.saturating_sub(self.roots_stubbed[1]),
        );
        let stubbed: usize = self.stubbed.iter().sum::<usize>() + self.codegen_stubs;
        eprintln!("  bodies (every def with a body in the linked crates)");
        eprintln!("    total          {:>7}   (fns {fns}, const/static initializers {}; {} more declared without a body)", self.with_body, self.with_body_consts, self.no_body);
        eprintln!("    parsed         {:>7}   {}", self.parsed, pct(self.parsed, self.with_body));
        eprintln!("    prepared       {:>7}   {}   ({} macro calls expanded, {} bodies with a failed expansion; {} path queries, {} unresolved)", self.prepared, pct(self.prepared, self.with_body), self.invocations, self.expand_failed, self.queries, self.unresolved);
        eprintln!("    inner items    {:>7}   items declared inside {} bodies (defs of their own: their bodies are counted above); {} macro calls left unexpanded", self.inner_items, self.bodies_with_items, self.unexpanded);
        eprintln!("    type-checked   {:>7}   clean {} = {} of all bodies ({} of checked)", self.checked, self.clean, pct(self.clean, self.with_body), pct(self.clean, self.checked));
        eprintln!("    lowered        {:>7}   of {} non-generic ({}): fns {ok_fns}/{roots_fns}, const/static initializers {ok_consts}/{}", ok_fns + ok_consts, self.roots, pct(ok_fns + ok_consts, self.roots), self.roots_consts);
        eprintln!("    stubbed        {:>7}   functions (all kinds) that trap if called; reachable from main {}, in the user crate {}", stubbed, self.reach_stubs, self.user_stubs);
        eprintln!("  instances (lowered ok / stubbed)");
        for c in 0..class::N {
            eprintln!("    {:<28} {:>7} / {}", class::NAMES[c], self.ok[c], self.stubbed[c]);
        }
        eprintln!("    rejected by the back end     {:>7}   (lowered, then stubbed in place)", self.codegen_stubs);
        eprintln!("    main reaches {} functions and {} of {} statics; {} of those are data, {} initialized before main", self.reach_funcs, self.reach_statics, self.all_statics, self.data_statics, self.reach_statics.saturating_sub(self.data_statics));
        for (i, st) in STAGES.iter().enumerate() {
            let n: usize = self.fails[i].values().sum();
            eprintln!("  failures: {st} ({n})");
            let mut by: HashMap<String, usize> = HashMap::new();
            for (r, c) in &self.fails[i] {
                *by.entry(cause_key(r)).or_insert(0) += c;
            }
            let mut v: Vec<(String, usize)> = by.into_iter().collect();
            v.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
            for (r, c) in v.iter().take(TOP) {
                eprintln!("    {c:>7}  {r}");
            }
            if v.len() > TOP {
                let rest: usize = v[TOP..].iter().map(|x| x.1).sum();
                eprintln!("    {rest:>7}  ({} other causes; CONCORDE_FAIL_LIST=<file> lists every failure)", v.len() - TOP);
            }
        }
        for x in &self.reach_examples {
            eprintln!("  reachable stub: {x}");
        }
        eprintln!(
            "  output: {} functions, {} ops, {} blocks, code bound {} KiB, executable {} bytes",
            self.funcs, self.ops, self.blocks, self.code_bound_words * 4 / 1024, self.out_bytes
        );
        let runnable = match err {
            Some(e) => format!("no (build failed: {})", e.strip_prefix(crate::errors::ALREADY_REPORTED_PREFIX).unwrap_or(e)),
            None if self.user_stubs > 0 => format!("no ({} user functions are stubs)", self.user_stubs),
            None if self.reach_stubs > 0 => format!("not reliably ({} reachable functions are stubs)", self.reach_stubs),
            None => "yes".into(),
        };
        eprintln!("  runnable: {runnable}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codegen::Rejected;
    use concorde_lower::{Stub, worklist::What};

    fn stub(name: &str, reason: &str, reachable: bool, fid: u32) -> Stub {
        Stub { class: class::FN, reason: reason.into(), reachable, user: false, name: name.into(), fid }
    }

    #[test]
    fn first_reach_stub_zero_when_only_unreachable_stubs() {
        let ls = Stats {
            stubs: vec![stub("dead::a", "unsupported op", false, 0)],
            reachable: vec![false, false],
            what: vec![What::NONE, What::NONE],
            ..Default::default()
        };
        let paths = DefPaths::default();
        let mut sc = Score::default();
        sc.take_lowering_reach(&ls);
        sc.take_rejected_reach(&[Rejected { func: 1, reason: "bad imm".into() }], &ls, &paths);
        assert_eq!(sc.reach_stubs, 0);
        assert_eq!(sc.first_reach_stub, None);
        assert_eq!(sc.reach_stub_warning(false), None);
        assert_eq!(sc.reach_stub_warning(true), None);
    }

    #[test]
    fn first_reach_stub_fast_path_captures_first_lowering_and_rejection() {
        let mut paths = DefPaths::default();
        paths.push_child(u32::MAX, "core::array::try_from_fn");
        let ls = Stats {
            stubs: vec![
                stub("dead::ignored", "never reached", false, 0),
                stub("core::array::try_from_fn", "unresolved try output", true, 1),
                stub("core::ops::second", "second stub", true, 2),
            ],
            reachable: vec![false, true, true],
            what: vec![What::NONE, What { kind: 0, def: 0, owner: u32::MAX }, What::NONE],
            ..Default::default()
        };
        let mut sc = Score::default();
        sc.take_lowering_reach(&ls);
        assert_eq!(sc.reach_stubs, 2);
        assert_eq!(sc.first_reach_stub.as_deref(), Some("core::array::try_from_fn: unresolved try output"));
        let w_prog = sc.reach_stub_warning(false).unwrap();
        assert!(w_prog.contains("2 functions reachable from main"));
        assert!(w_prog.contains("(first: core::array::try_from_fn: unresolved try output; --timings lists all)"));
        let w_host = sc.reach_stub_warning(true).unwrap();
        assert!(w_host.contains("2 functions the proc-macro host reaches"));
        assert!(w_host.contains("(first: core::array::try_from_fn: unresolved try output)"));

        // When lowering had zero reachable stubs, a reachable codegen rejection populates `first_reach_stub`.
        let ls_rej = Stats {
            reachable: vec![false, true],
            what: vec![What::NONE, What { kind: 0, def: 0, owner: u32::MAX }],
            ..Default::default()
        };
        let mut sc2 = Score::default();
        sc2.take_lowering_reach(&ls_rej);
        sc2.take_rejected_reach(
            &[
                Rejected { func: 0, reason: "unreachable".into() },
                Rejected { func: 1, reason: "stencil missing".into() },
            ],
            &ls_rej,
            &paths,
        );
        assert_eq!(sc2.reach_stubs, 1);
        assert_eq!(sc2.first_reach_stub.as_deref(), Some("core::array::try_from_fn: stencil missing"));
    }

    #[test]
    fn first_reach_stub_full_path_skips_tls_zeroed_notes() {
        let ls = Stats {
            tls_zeroed: vec!["std::tls::FOO: non-const init".into()],
            stubs: vec![stub("std::ops::try_fold", "missing proj", true, 3)],
            ..Default::default()
        };
        let l = Score::of_lowering(&ls, vec![]);
        let mut sc = Score::default();
        sc.take_lowering(l);
        assert_eq!(sc.reach_stubs, 1);
        assert_eq!(sc.first_reach_stub.as_deref(), Some("std::ops::try_fold: missing proj"));
        assert_eq!(sc.reach_examples[0], "thread-local starts zeroed: std::tls::FOO: non-const init");
        // Non-user std reachable stubs warn without triggering hard user-stub errors (e.g. macOS 14 weak libSystem).
        assert_eq!(sc.reach_user_stubs, 0);
        assert_eq!(sc.reach_stub_error(), None);

        // User reachable stubs produce a hard compile error naming the first user stub.
        let mut user_stub = stub("my_crate::bad_fn", "unsupported inline asm", true, 5);
        user_stub.user = true;
        let ls_user = Stats { stubs: vec![stub("std::weak::foo", "missing sym", true, 4), user_stub], ..Default::default() };
        let mut sc_u = Score::default();
        sc_u.take_lowering_reach(&ls_user);
        assert_eq!(sc_u.reach_stubs, 2);
        assert_eq!(sc_u.reach_user_stubs, 1);
        let err = sc_u.reach_stub_error().expect("user reachable stub must error");
        assert!(err.contains("my_crate::bad_fn: unsupported inline asm"), "{err}");
    }
}
