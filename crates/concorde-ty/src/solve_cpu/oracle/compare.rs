//! Parsing of the harvested records into goals, solving them, and the record-by-record comparison.

use super::parse::{Ast, Parser, Paths};
use super::{Harness, Rec, Report};
use crate::solve_cpu::goal::{CandKind, Status, Why};
use crate::solve_cpu::{Instance, Solution};
use std::collections::HashMap;

#[derive(Clone, Copy)]
struct Pending {
    rec: usize,
    kind: u8,
    def: u32,
    at: usize,
    n: usize,
}

fn static_tag(t: &str) -> &'static str {
    match t {
        "call" => "call",
        "sel" => "sel",
        _ => "proj",
    }
}

/// Timings of a run.
#[derive(Default, Debug, Clone, Copy)]
pub struct Timing {
    pub parse_s: f64,
    pub solve_s: f64,
    pub goals: usize,
}

impl Harness<'_> {
    fn parse_inst(&self, text: &str, ast: &mut Ast) -> Result<(Option<u32>, Vec<usize>), String> {
        let mut p = Parser::new(text, &self.paths, ast);
        let path = p.path()?;
        let args = p.args_pub()?;
        Ok((self.paths.def(&path), args))
    }

    /// Category label: a mismatch whose dependency tree answered `No` for a trait with macro-made impls is
    /// probably caused by the missing impls.
    fn lab(&self, taint: u32, cat: String) -> String {
        if taint != crate::consts::NONE && self.macro_traits.contains(&taint) {
            format!("[macro-made dependency] {cat}")
        } else {
            cat
        }
    }

    fn why_cat(&self, s: Status, why: Why) -> String {
        match s {
            Status::Ambig => "ours: ambiguous".into(),
            Status::No => "ours: no candidate".into(),
            Status::Err => format!("ours: error ({why:?})"),
            Status::Rigid => "ours: rigid".into(),
            s => format!("ours: status {s:?}"),
        }
    }

    /// Runs the comparison over `recs` (deduplicated).
    pub fn run(&mut self, recs: &[Rec]) -> Result<(Report, Timing), String> {
        let t0 = std::time::Instant::now();
        self.paths.add_closures(recs);
        let mut rep = Report::default();
        let mut ast = Ast::default();
        self.sel_macro =
            recs.iter().filter(|r| r.tag == "sel" && self.oracle_impl_macro(r)).map(|r| r.key.clone()).collect();
        let mut pend: Vec<Pending> = Vec::new();
        let mut roots: Vec<usize> = Vec::new();
        for (ri, r) in recs.iter().enumerate() {
            let tag = match r.tag.as_str() {
                "call" | "sel" | "proj" => static_tag(&r.tag),
                _ => continue,
            };
            let parsed = match tag {
                "call" => self.parse_inst(&r.key, &mut ast).map(|(d, a)| (d, a, 0u8)),
                _ => Parser::new(&r.key, &self.paths, &mut ast)
                    .proj_parts()
                    .map(|(d, a)| (d, a, if tag == "sel" { 1 } else { 2 })),
            };
            match parsed {
                Ok((Some(def), nodes, kind)) => {
                    pend.push(Pending { rec: ri, kind, def, at: roots.len(), n: nodes.len() });
                    roots.extend(nodes);
                }
                Ok((None, ..)) => rep.fail(tag, "unknown def path (user crate / body-local item)", || r.key.clone()),
                Err(e) => rep.fail(tag, "parse error", || format!("{} ({e})", r.key)),
            }
        }
        self.missing = ast.missing.clone();
        let mt: Vec<u32> = recs
            .iter()
            .filter(|r| r.tag == "sel" && self.oracle_impl_macro(r))
            .filter_map(|r| {
                let t = r.key.rsplit_once(" as ")?.1.trim_end_matches('>');
                self.paths.def(&t[..t.find('<').unwrap_or(t.len())])
            })
            .collect();
        self.macro_traits.extend(mt);
        let ids = ast.build(&mut self.s.tcx, &roots)?;
        let mut memo = HashMap::new();
        let mut usable: Vec<(Pending, Vec<u32>)> = Vec::new();
        for p in pend {
            let bad = roots[p.at..p.at + p.n].iter().find_map(|&n| ast.bad(n, &mut memo));
            if let Some(w) = bad {
                let r = &recs[p.rec];
                rep.fail(static_tag(&r.tag), format!("unsupported type in oracle text ({w})"), || r.key.clone());
                continue;
            }
            usable.push((p, ids[p.at..p.at + p.n].to_vec()));
        }
        self.solved = usable.iter().map(|(p, a)| (p.kind, p.def, a.clone())).collect();
        let parse_s = t0.elapsed().as_secs_f64();
        // Solve and compare.
        let t1 = std::time::Instant::now();
        let mut solve_s = 0.0;
        for (p, args) in &usable {
            let r = &recs[p.rec];
            let t = std::time::Instant::now();
            match p.kind {
                1 => {
                    let sol = self.s.select(p.def, args, 0);
                    solve_s += t.elapsed().as_secs_f64();
                    self.cmp_sel(&mut rep, r, &sol);
                }
                2 => {
                    let sol = self.s.project(p.def, args, 0);
                    solve_s += t.elapsed().as_secs_f64();
                    self.cmp_proj(&mut rep, r, &sol);
                }
                _ => {
                    let inst = self.s.resolve_instance(p.def, args, 0);
                    solve_s += t.elapsed().as_secs_f64();
                    self.cmp_call(&mut rep, r, &inst, args);
                }
            }
        }
        let _ = t1;
        Ok((rep, Timing { parse_s, solve_s, goals: usable.len() }))
    }

    fn cmp_sel(&mut self, rep: &mut Report, r: &Rec, sol: &Solution) {
        let a = sol.ans;
        let src = r.field("src");
        if a.status != Status::Ok {
            let cat = if self.oracle_impl_macro(r) {
                "oracle impl is macro-made (absent from our headers)".to_string()
            } else {
                format!("{} (oracle: {src})", self.why_cat(a.status, a.why))
            };
            let cat = self.lab(sol.taint, cat);
            return rep.fail("sel", cat, || format!("{} -> {}", r.key, src));
        }
        match (a.cand, src) {
            (CandKind::Impl, "impl") => {
                let imp = self.path_of(self.w.impls[a.rec as usize].def);
                let args = self.list_text(a.args);
                let macro_made = self.oracle_impl_macro(r);
                if imp != r.field("impl") && macro_made {
                    rep.fail("sel", "oracle impl is macro-made, ours picked another impl", || {
                        format!("{} ours {imp} oracle {}", r.key, r.field("impl"))
                    })
                } else if imp != r.field("impl") {
                    let cat = self.lab(sol.taint, "different impl".into());
                    rep.fail("sel", cat, || format!("{} ours {imp} oracle {}", r.key, r.field("impl")))
                } else if args != r.field("impl_args") {
                    let cat = self.lab(sol.taint, "same impl, different impl args".into());
                    rep.fail("sel", cat, || format!("{} ours [{args}] oracle [{}]", r.key, r.field("impl_args")))
                } else {
                    rep.ok("sel")
                }
            }
            (CandKind::Builtin, s) if s.starts_with("builtin") => rep.ok("sel"),
            (CandKind::Object, "object") => rep.ok("sel"),
            (CandKind::Env, "param") => rep.ok("sel"),
            (c, s) => {
                let cat = if self.oracle_impl_macro(r) {
                    "oracle impl is macro-made, ours builtin".to_string()
                } else {
                    format!("different source (ours {c:?}, oracle {s})")
                };
                rep.fail("sel", cat, || r.key.clone())
            }
        }
    }

    fn cmp_proj(&mut self, rep: &mut Report, r: &Rec, sol: &Solution) {
        let a = sol.ans;
        if a.status != Status::Ok && a.status != Status::Rigid {
            let sel_key = r.key.rsplit_once(">::").map(|(h, _)| format!("{h}>")).unwrap_or_default();
            if self.sel_macro.contains(&sel_key) {
                return rep.fail("proj", "oracle impl is macro-made (absent from our headers)", || r.key.clone());
            }
            let cat = self.lab(sol.taint, self.why_cat(a.status, a.why));
            return rep.fail("proj", cat, || r.key.clone());
        }
        let ours = {
            let n = self.names();
            self.printer(&n).ty(a.term)
        };
        if ours == r.field("ty") {
            rep.ok("proj")
        } else {
            let cat = self.lab(sol.taint, "different type".into());
            rep.fail("proj", cat, || format!("{} ours {ours} oracle {}", r.key, r.field("ty")))
        }
    }

    fn cmp_call(&mut self, rep: &mut Report, r: &Rec, inst: &Instance, args: &[u32]) {
        let (want, wkind) = (r.field("inst"), r.field("kind"));
        let macro_made = self.oracle_impl_macro(r);
        let taint = self.s.last_taint;
        let tag = |m: bool, s: &str| {
            if m { "oracle impl is macro-made, ours differs".to_string() } else { self.lab(taint, s.to_string()) }
        };
        match inst {
            Instance::Item { def, args: a } => {
                let ours = self.instance_text(*def, a);
                let default_chosen = self.w.parent(*def) != crate::consts::NONE
                    && self.w.kind(self.w.parent(*def)) == concorde_resolve::consts::dk::TRAIT;
                if ours == want && wkind == "item" {
                    rep.ok("call")
                } else if default_chosen && r.field("impl") != "-" {
                    rep.fail(
                        "call",
                        tag(
                            macro_made,
                            "trait default chosen, oracle uses an impl item (item missing in our headers?)",
                        ),
                        || format!("{} ours {ours} oracle {want}", r.key),
                    )
                } else {
                    rep.fail("call", tag(macro_made, "different instance"), || {
                        format!("{} ours {ours} oracle {want} ({wkind})", r.key)
                    })
                }
            }
            Instance::Virtual { slot, .. } => {
                if wkind == format!("virtual#{slot}") {
                    rep.ok("call")
                } else {
                    rep.fail("call", "different virtual slot", || {
                        format!("{} ours virtual#{slot} oracle {wkind}", r.key)
                    })
                }
            }
            Instance::Shim { method, args: a, builtin } => {
                let ours = format!("{}({})", self.instance_text(*method, a), {
                    let n = self.names();
                    self.printer(&n).ty(a[0])
                });
                if *builtin == "fn_ptr" && wkind == "shim:fn_ptr" {
                    if ours == want {
                        rep.ok("call")
                    } else {
                        rep.fail("call", "different shim text", || format!("{} ours {ours} oracle {want}", r.key))
                    }
                } else {
                    rep.fail("call", format!("builtin shim not modelled ({builtin} vs oracle {wkind})"), || {
                        r.key.clone()
                    })
                }
            }
            Instance::Unresolved(s, why) => {
                let cat = if macro_made {
                    "oracle impl is macro-made (absent from our headers)".to_string()
                } else {
                    self.lab(taint, format!("{} (oracle kind {wkind})", self.why_cat(*s, *why)))
                };
                let _ = args;
                rep.fail("call", cat, || r.key.clone())
            }
        }
    }
}
