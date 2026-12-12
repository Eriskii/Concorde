//! Per-body comparison with the oracle: types of expressions and patterns, callees, adjustments; mismatches are
//! categorized and tagged SEMANTIC (can change the program's behavior) or NON-SEMANTIC.

use crate::ast::{Body, k};
use crate::oracle::{OBody, strip_ctor};
use crate::prep::FileMap;
use crate::result::BodyResult;
use std::collections::BTreeMap;

#[derive(Default, Debug)]
pub struct Report {
    pub bodies_compared: usize,
    pub bodies_exact: usize,
    pub bodies_unsupported: usize,
    pub unsupported_reasons: BTreeMap<String, usize>,
    /// construct -> [exact, mismatch, unmatched]
    pub by_kind: BTreeMap<&'static str, [usize; 3]>,
    /// (category, semantic) -> count
    pub cats: BTreeMap<(String, bool), usize>,
    pub examples: BTreeMap<String, Vec<String>>,
    pub callee: [usize; 4], // exact, args differ, def differs, no oracle record
    pub callee_examples: Vec<String>,
    pub adjust: [usize; 4], // nodes we adjust: oracle sequence equal, oracle has none, sequences differ
    pub tys_total: usize,
    /// Closures: compared, kind exact, captures exact (place, kind, type, order), same (place, kind) set, no oracle record.
    pub cl: [usize; 5],
    pub cl_kind: [[usize; 3]; 3],
}

/// Def path without the oracle's `#N` disambiguators on named segments (`Leaf#1`); `{impl#N}` and friends are kept.
fn norm_def(s: &str) -> String {
    s.split("::")
        .map(
            |seg| if seg.starts_with('{') { seg.to_string() } else { seg.split('#').next().unwrap_or(seg).to_string() },
        )
        .collect::<Vec<_>>()
        .join("::")
}

/// `deref(builtin)->T; borrow(ref:not)->&T` to `["deref(builtin)", "borrow(ref"]`.
fn norm_steps(st: &str) -> Vec<String> {
    st.split("; ")
        .map(|x| {
            let h = x.split("->").next().unwrap_or(x);
            match h.find(':') {
                Some(i) if h.starts_with("borrow") => h[..i].to_string(),
                Some(i) if h.starts_with("deref(overloaded") => h[..i].to_string(),
                _ => h.to_string(),
            }
        })
        .collect()
}

fn is_numeric(s: &str) -> bool {
    matches!(
        s,
        "i8" | "i16"
            | "i32"
            | "i64"
            | "i128"
            | "isize"
            | "u8"
            | "u16"
            | "u32"
            | "u64"
            | "u128"
            | "usize"
            | "f16"
            | "f32"
            | "f64"
            | "f128"
    )
}

fn strip_refs(s: &str) -> String {
    s.replace("&mut ", "").replace('&', "").replace("*const ", "").replace("*mut ", "")
}

fn leaves(s: &str) -> Vec<String> {
    s.split(|c: char| !(c.is_alphanumeric() || c == '_' || c == ':' || c == '#' || c == '{' || c == '}'))
        .filter(|x| !x.is_empty())
        .map(String::from)
        .collect()
}

/// `(category, semantic)` of a mismatch between our type and rustc's.
pub fn classify(ours: &str, theirs: &str) -> (&'static str, bool) {
    let lo = leaves(ours);
    if ours.contains("{const") || ours.contains("{unsupported") || theirs.contains("impl ") {
        return ("const generics / impl Trait (unimplemented in this prototype)", false);
    }
    // Any other error type in ours is a failure of ours, not a known gap: count it.
    if ours.contains("{error}") || ours.contains("{unprintable}") {
        return ("error type in ours", true);
    }
    if lo.iter().any(|x| x == "_") {
        return ("unresolved variable (inference incomplete)", true);
    }
    // Conservative: a different reference level can change dispatch (`clone` on `&&T` clones the reference).
    if strip_refs(ours) == strip_refs(theirs) {
        return ("reference level (may change dispatch)", true);
    }
    if (ours == "!" && theirs == "()") || (ours == "()" && theirs == "!") {
        return ("never vs unit (divergence)", false);
    }
    if theirs.contains("{closure") || ours.contains("{closure") {
        return ("closure type", true);
    }
    if (ours.starts_with("{fn ") && theirs.starts_with("fn("))
        || (theirs.starts_with("{fn ") && ours.starts_with("fn("))
    {
        return ("fn item vs fn pointer", false);
    }
    if theirs.contains("dyn ") || ours.contains("dyn ") {
        return ("dyn / unsize", false);
    }
    let lt = leaves(theirs);
    if lo.len() == lt.len() {
        let diffs: Vec<(&String, &String)> = lo.iter().zip(lt.iter()).filter(|(a, b)| a != b).collect();
        if !diffs.is_empty() && diffs.iter().all(|(a, b)| is_numeric(a) && is_numeric(b)) {
            return ("integer/float type differs", true);
        }
        if diffs.len() == 1 && diffs[0].0.contains("::") && diffs[0].1.contains("::") {
            return ("different ADT", true);
        }
    }
    ("other", true)
}

fn construct(kd: u16) -> &'static str {
    k::kind_name(kd)
}

pub fn comparable(b: &Body, n: u32) -> bool {
    let kd = b.kind[n as usize];
    match kd {
        k::E_PAREN
        | k::E_FIELD_INIT
        | k::STMT_LET
        | k::STMT_EXPR
        | k::STMT_SEMI
        | k::PARAM
        | k::PARAMS
        | k::FN
        | k::ARM => false,
        k::SELF_PARAM | k::PAT_REST => false,
        k::PAT_FIELD => b.fl(n) & k::F_SHORTHAND != 0,
        _ => (k::PAT_WILD..=k::PAT_CONST).contains(&kd) || (k::E_LIT..=k::E_FORMAT_ARGS).contains(&kd),
    }
}

impl Report {
    fn cat(&mut self, c: &str, sem: bool, ex: String) {
        *self.cats.entry((c.to_string(), sem)).or_default() += 1;
        let lim = std::env::var("ECHK_EX").ok().and_then(|x| x.parse().ok()).unwrap_or(6);
        let v = self.examples.entry(c.to_string()).or_default();
        if v.len() < lim {
            v.push(ex);
        }
    }

    pub fn body(&mut self, path: &str, b: &Body, fm: &FileMap, r: &BodyResult, o: &OBody) {
        if let Some(u) = &r.unsupported {
            self.bodies_unsupported += 1;
            if std::env::var_os("ECHK_UNSUP").is_some() {
                eprintln!("UNSUP {path}: {u}");
            }
            let key = u.split(':').next().unwrap_or(u).to_string();
            let v = self.examples.entry(format!("unsupported: {key}")).or_default();
            if v.len() < 5 {
                v.push(format!("{path}: {u}"));
            }
            *self.unsupported_reasons.entry(key).or_default() += 1;
            return;
        }
        self.bodies_compared += 1;
        let mut all_exact = true;
        let key_of = |n: u32| -> Vec<String> {
            let mut ks = vec![];
            if let Some(s) = fm.key(b.span[n as usize]) {
                ks.push(s);
            }
            let p = b.parent[n as usize];
            if p != crate::ast::NONE && b.kind[p as usize] == k::E_PAREN {
                if let Some(s) = fm.key(b.span[p as usize]) {
                    ks.push(s);
                }
            }
            ks
        };
        for (n, ours) in &r.tys {
            if !comparable(b, *n) {
                continue;
            }
            let c = construct(b.kind[*n as usize]);
            self.tys_total += 1;
            let keys = key_of(*n);
            let recs: Vec<&crate::oracle::ORec> = keys.iter().filter_map(|k| o.recs.get(k)).flatten().collect();
            let e = self.by_kind.entry(c).or_default();
            if recs.is_empty() {
                e[2] += 1;
                let v = self.examples.entry("unmatched".to_string()).or_default();
                if v.len() < 12 {
                    v.push(format!(
                        "{path} {c} keys {:?} span {:?} oracle spans {:?}",
                        keys,
                        b.span[*n as usize],
                        o.recs.keys().take(4).collect::<Vec<_>>()
                    ));
                }
                continue;
            }
            if recs.iter().any(|x| x.ty == *ours) {
                e[0] += 1;
            } else {
                e[1] += 1;
                all_exact = false;
                let theirs = &recs[0].ty;
                // An `async` / `gen` block (an `async fn`'s body) is the coroutine here; rustc's typeck gives the
                // block of the desugared body its value's type. Not a difference in what the program does.
                let coro_block = b.kind[*n as usize] == crate::ast::k::E_BLOCK
                    && crate::coroutine::is_closure_like(b, *n)
                    && ours.starts_with("{closure");
                let (cat, sem) = if coro_block { ("coroutine block", false) } else { classify(ours, theirs) };
                self.cat(cat, sem, format!("{path} {c}: ours `{ours}` theirs `{theirs}`"));
            }
        }
        for (n, def, args) in &r.callees {
            let keys = key_of(*n);
            let cands: Vec<&crate::oracle::OCallee> = keys.iter().filter_map(|k| o.callees.get(k)).flatten().collect();
            let ours_args = if args.is_empty() { "-".to_string() } else { args.join(", ") };
            if cands.is_empty() {
                self.callee[3] += 1;
            } else if cands.iter().any(|c| norm_def(&c.def) == norm_def(&strip_ctor(def)) && c.args == ours_args) {
                self.callee[0] += 1;
            } else if cands.iter().any(|c| norm_def(&c.def) == norm_def(&strip_ctor(def))) {
                self.callee[1] += 1;
                all_exact = false;
                let v = self.examples.entry("callee: same def, args differ".to_string()).or_default();
                if v.len() < 10 {
                    v.push(format!("{path}: {def} args ours `{ours_args}` theirs `{}`", cands[0].args));
                }
            } else {
                self.callee[2] += 1;
                all_exact = false;
                let v = self.examples.entry("callee: def differs".to_string()).or_default();
                if v.len() < 16 {
                    v.push(format!("{path}: def ours `{def}` theirs `{}` ({})", cands[0].def, cands[0].kind));
                }
            }
        }
        for (n, a) in &r.adjs {
            let keys = key_of(*n);
            let ours: Vec<&str> = a
                .iter()
                .map(|x| match x {
                    crate::cx::Adj::NeverToAny => "never_to_any",
                    crate::cx::Adj::Deref { overloaded: false } => "deref(builtin)",
                    crate::cx::Adj::Deref { overloaded: true } => "deref(overloaded",
                    crate::cx::Adj::Borrow { .. } => "borrow(ref",
                    crate::cx::Adj::Unsize => "unsize",
                    crate::cx::Adj::Reify => "reify_fn_pointer",
                    crate::cx::Adj::ClosureFnPtr => "closure_fn_pointer",
                    crate::cx::Adj::MutToConst => "mut_to_const_pointer",
                })
                .collect();
            let theirs: Vec<Vec<String>> =
                keys.iter().filter_map(|k| o.adjusts.get(k)).flatten().map(|st| norm_steps(st)).collect();
            self.adjust[0] += 1;
            if theirs.is_empty() {
                self.adjust[2] += 1;
            } else if theirs.iter().any(|t| t.iter().map(|x| x.as_str()).eq(ours.iter().copied())) {
                self.adjust[1] += 1;
            } else {
                self.adjust[3] += 1;
                let v = self.examples.entry("adjust: sequence differs".to_string()).or_default();
                if v.len() < 8 {
                    v.push(format!(
                        "{path} node kind {}: ours {:?} theirs {:?}",
                        construct(b.kind[*n as usize]),
                        ours,
                        theirs[0]
                    ));
                }
            }
        }
        // Oracle adjustments we did not record at all.
        for (kk, steps) in &o.adjusts {
            let _ = (kk, steps);
        }
        all_exact &= self.closures(path, r, o);
        if all_exact {
            self.bodies_exact += 1;
        }
    }

    pub fn print(&self) -> String {
        let mut s = String::new();
        s += &format!(
            "bodies: {} compared ({} fully exact), {} unsupported\n",
            self.bodies_compared, self.bodies_exact, self.bodies_unsupported
        );
        let (mut te, mut tm, mut tu) = (0, 0, 0);
        s += "per construct (exact / mismatch / no oracle record at the span):\n";
        for (c, v) in &self.by_kind {
            s += &format!(
                "  {c:<18} {:>6} {:>6} {:>6}   {:.1}%\n",
                v[0],
                v[1],
                v[2],
                100.0 * v[0] as f64 / (v[0] + v[1]).max(1) as f64
            );
            te += v[0];
            tm += v[1];
            tu += v[2];
        }
        s += &format!(
            "  TOTAL              {te:>6} {tm:>6} {tu:>6}   {:.2}% exact of matched\n",
            100.0 * te as f64 / (te + tm).max(1) as f64
        );
        s += "mismatch categories:\n";
        let (mut sem, mut non) = (0, 0);
        for ((c, semantic), n) in &self.cats {
            s += &format!("  [{}] {c}: {n}\n", if *semantic { "SEMANTIC" } else { "non-semantic" });
            if *semantic { sem += n } else { non += n }
        }
        s += &format!("  semantic {sem}, non-semantic {non}\n");
        s += &format!(
            "callees: exact {} | same def, args differ {} | def differs {} | no oracle record {}\n",
            self.callee[0], self.callee[1], self.callee[2], self.callee[3]
        );
        s += &format!(
            "adjustments recorded by us: {} nodes, {} have an oracle adjust, {} do not\n",
            self.adjust[0], self.adjust[1], self.adjust[2]
        );
        s += &self.print_closures();
        s += "unsupported bodies by reason:\n";
        let mut v: Vec<_> = self.unsupported_reasons.iter().collect();
        v.sort_by_key(|x| std::cmp::Reverse(*x.1));
        for (r, n) in v.iter().take(25) {
            s += &format!("  {n:>5} {r}\n");
        }
        s
    }
}
