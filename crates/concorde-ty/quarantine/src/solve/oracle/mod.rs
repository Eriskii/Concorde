//! The comparison of the solver with rustc: harvested `instances` records (`concorde-oracle --instances`) are parsed into
//! goals, solved in one batch, and compared line by line; every disagreement lands in a category with examples.
//! See `crates/concorde-oracle/FORMAT.md` ("instances") for the records.

pub mod parse;

use crate::dump::{Dump, OracleItems};
use crate::solve::consts::{cand, rs, why};
use crate::solve::host::TyMaker;
use crate::solve::{Answer, Goal, Solver, proj_goal, trait_goal};
use concorde_resolve::consts::dk;
use parse::{Ast, Parser, Paths};
use std::collections::{BTreeMap, HashMap, HashSet};

/// One `instances` record.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Rec {
    pub tag: String,
    pub key: String,
    pub fields: Vec<(String, String)>,
}

impl Rec {
    pub fn field(&self, n: &str) -> &str {
        self.fields.iter().find(|(k, _)| k == n).map(|(_, v)| v.as_str()).unwrap_or("-")
    }
}

pub fn parse_records(text: &str) -> Vec<Rec> {
    text.lines()
        .filter_map(|l| {
            let mut it = l.split('\t');
            let (tag, key) = (it.next()?, it.next()?);
            let fields = it.filter_map(|f| f.split_once('=')).map(|(a, b)| (a.to_string(), b.to_string())).collect();
            Some(Rec { tag: tag.into(), key: key.into(), fields })
        })
        .collect()
}

/// Def paths of the world in the oracle's spelling.
pub struct PathMap {
    names: HashMap<String, Vec<u32>>,
    kinds: Vec<u32>,
}

impl PathMap {
    pub fn new(d: &Dump<'_>) -> PathMap {
        let mut names: HashMap<String, Vec<u32>> = HashMap::new();
        let mut kinds = vec![0; d.defs.len()];
        for def in &d.defs {
            kinds[def.id as usize] = def.kind;
            if def.node != u32::MAX && def.kind != dk::MACRO && def.kind != dk::MOD {
                names.entry(d.path(def.id)).or_default().push(def.id);
            }
        }
        PathMap { names, kinds }
    }
}

impl Paths for PathMap {
    fn adt(&self, path: &str) -> Option<(u32, bool)> {
        let v = self.names.get(path)?;
        v.iter()
            .find(|&&d| matches!(self.kinds[d as usize], dk::STRUCT | dk::ENUM | dk::UNION))
            .map(|&d| (d, false))
            .or_else(|| v.iter().find(|&&d| self.kinds[d as usize] == dk::FOREIGN_TY).map(|&d| (d, true)))
    }

    fn def(&self, path: &str) -> Option<u32> {
        let v = self.names.get(path)?;
        let rank = |k: u32| match k {
            dk::TRAIT => 0,
            dk::ASSOC_TY | dk::ASSOC_FN | dk::ASSOC_CONST => 1,
            dk::FN => 2,
            _ => 3,
        };
        v.iter().copied().min_by_key(|&d| rank(self.kinds[d as usize]))
    }
}

/// Counts and examples per category.
#[derive(Default)]
pub struct Report {
    pub total: BTreeMap<&'static str, usize>,
    pub exact: BTreeMap<&'static str, usize>,
    pub cats: BTreeMap<(&'static str, String), (usize, Vec<String>)>,
}

impl Report {
    fn ok(&mut self, tag: &'static str) {
        *self.total.entry(tag).or_default() += 1;
        *self.exact.entry(tag).or_default() += 1;
    }

    fn fail(&mut self, tag: &'static str, cat: impl Into<String>, example: impl FnOnce() -> String) {
        *self.total.entry(tag).or_default() += 1;
        let e = self.cats.entry((tag, cat.into())).or_default();
        e.0 += 1;
        if e.1.len() < 4 {
            e.1.push(example());
        }
    }

    pub fn print(&self) -> String {
        let mut s = String::new();
        for (tag, n) in &self.total {
            let ex = self.exact.get(tag).copied().unwrap_or(0);
            s += &format!("{tag}: {ex}/{n} exact ({:.1}%)\n", 100.0 * ex as f64 / (*n).max(1) as f64);
        }
        let mut cats: Vec<_> = self.cats.iter().collect();
        cats.sort_by(|a, b| a.0.0.cmp(b.0.0).then(b.1.0.cmp(&a.1.0)));
        for ((tag, cat), (n, ex)) in cats {
            s += &format!("  {tag} / {cat}: {n}\n");
            for e in ex {
                s += &format!("      {e}\n");
            }
        }
        s
    }
}

/// What the harness needs from the world: the dump (names, printer), a type maker, a solver.
pub struct Harness<'a> {
    pub d: &'a Dump<'a>,
    pub paths: PathMap,
    pub m: TyMaker<'a>,
    pub s: Solver<'a>,
    pub macro_made: HashSet<String>,
    sel_macro: HashSet<String>,
    pub missing: HashMap<String, usize>,
    ctx: &'a concorde_gpu::MetalContext,
    assoc: HashMap<(u32, u32), u32>,
}

/// A parsed record: goal and what to compare it with.
struct Item {
    rec: usize,
    goal: Goal,
    trait_goal: Goal,
    method: Option<(u32, usize)>,
}

impl<'a> Harness<'a> {
    pub fn new(
        ctx: &'a concorde_gpu::MetalContext,
        d: &'a Dump<'a>,
        l: &'a crate::tables::Lowered,
        input: &crate::input::TyInput,
        items: &OracleItems,
    ) -> Result<Self, String> {
        let s = Solver::new(ctx, input, l)?;
        let mut assoc = HashMap::new();
        for e in &s.t.aent.as_slice()[..s.t.n_aent] {
            assoc.insert((e[0], e[1]), e[2]);
        }
        Ok(Harness {
            d,
            paths: PathMap::new(d),
            m: TyMaker::new(ctx, l),
            s,
            macro_made: items.macro_made.clone(),
            sel_macro: HashSet::new(),
            missing: HashMap::new(),
            ctx,
            assoc,
        })
    }

    fn path_of(&self, def: u32) -> String {
        self.d.path(def)
    }

    fn list_text(&self, list: u32) -> String {
        let p = self.d.printer();
        let mut s = String::new();
        for (i, &e) in self.d.l.interner.view().list(list).iter().enumerate() {
            if i > 0 {
                s += ", ";
            }
            p.arg(e, &mut s);
        }
        if s.is_empty() { "-".into() } else { s }
    }

    fn instance_text(&self, def: u32, args: &[u32]) -> String {
        let p = self.d.printer();
        let mut s = self.path_of(def);
        if !args.is_empty() {
            s += "<";
            for (i, &e) in args.iter().enumerate() {
                if i > 0 {
                    s += ", ";
                }
                p.arg(e, &mut s);
            }
            s += ">";
        }
        s
    }

    /// Parses `PATH<ARGS>` (a call key or an `inst=` value) into (def, arg nodes).
    fn parse_inst(&self, text: &str, ast: &mut Ast) -> Result<(Option<u32>, Vec<usize>), String> {
        let mut p = Parser::new(text, &self.paths, ast);
        let path = p.path()?;
        let args = p.args_pub()?;
        Ok((self.paths.def(&path), args))
    }

    /// Runs the comparison over `recs` (deduplicated).
    pub fn run(&mut self, recs: &[Rec]) -> Result<Report, String> {
        let mut rep = Report::default();
        let mut ast = Ast::default();
        self.sel_macro = recs.iter().filter(|r| r.tag == "sel" && self.oracle_impl_macro(r)).map(|r| r.key.clone()).collect();
        // 1. parse every record into goals (as AST nodes)
        struct Pending {
            rec: usize,
            kind: u8,
            def: u32,
            nodes: Vec<usize>,
            method: Option<(u32, usize)>,
        }
        let mut pend: Vec<Pending> = Vec::new();
        for (ri, r) in recs.iter().enumerate() {
            let tag: &'static str = match r.tag.as_str() {
                "call" => "call",
                "sel" => "sel",
                "proj" => "proj",
                _ => continue,
            };
            let parsed = match tag {
                "call" => self.parse_inst(&r.key, &mut ast).map(|(d, a)| (d, a, 0u8)),
                _ => {
                    let mut p = Parser::new(&r.key, &self.paths, &mut ast);
                    p.proj_parts().map(|(d, a)| (d, a, if tag == "sel" { 1 } else { 2 }))
                }
            };
            let (def, nodes, kind) = match parsed {
                Ok((Some(d), n, k)) => (d, n, k),
                Ok((None, ..)) => {
                    rep.fail(static_tag(tag), "unknown def path (user crate / body-local item)", || r.key.clone());
                    continue;
                }
                Err(e) => {
                    rep.fail(static_tag(tag), "parse error", || format!("{} ({e})", r.key));
                    continue;
                }
            };
            pend.push(Pending { rec: ri, kind, def, nodes, method: None });
        }
        self.missing = ast.missing.clone();
        // 2. intern all argument types
        let roots: Vec<usize> = pend.iter().flat_map(|p| p.nodes.iter().copied()).collect();
        dbg_stage("parsed");
        let ids = ast.build(&mut self.m, &roots)?;
        dbg_stage("types built");
        let mut memo = HashMap::new();
        let mut at = 0;
        let mut items: Vec<Item> = Vec::new();
        let mut lists: Vec<Vec<u32>> = Vec::new();
        let mut usable: Vec<(Pending, Vec<u32>)> = Vec::new();
        for p in pend {
            let args: Vec<u32> = ids[at..at + p.nodes.len()].to_vec();
            let bad = p.nodes.iter().find_map(|&n| ast.bad(n, &mut memo));
            at += p.nodes.len();
            if let Some(w) = bad {
                let r = &recs[p.rec];
                rep.fail(static_tag(&r.tag), format!("unsupported type in oracle text ({w})"), || r.key.clone());
                continue;
            }
            lists.push(args.clone());
            usable.push((p, args));
        }
        // 3. goals: trait goals for sel/call, projection goals for proj
        let mut trait_lists: Vec<Vec<u32>> = Vec::new();
        for (p, args) in &usable {
            let tdef = match p.kind {
                0 => self.d.defs[p.def as usize].parent,
                1 => p.def,
                _ => self.d.defs[p.def as usize].parent,
            };
            let ntr = self.generics_total(tdef);
            trait_lists.push(args[..ntr.min(args.len())].to_vec());
        }
        let tl = self.m.lists(&trait_lists)?;
        dbg_stage("trait lists");
        let al = self.m.lists(&lists)?;
        dbg_stage("arg lists");
        for (j, (p, _)) in usable.iter().enumerate() {
            let tdef = match p.kind {
                1 => p.def,
                _ => self.d.defs[p.def as usize].parent,
            };
            let tg = trait_goal(tdef, tl[j], 0);
            let goal = if p.kind == 2 { proj_goal(p.def, al[j], 0) } else { tg };
            items.push(Item { rec: p.rec, goal, trait_goal: tg, method: (p.kind == 0).then_some((p.def, tl[j] as usize)) });
        }
        // 4. solve everything at once
        let mut goals: Vec<Goal> = items.iter().map(|i| i.goal).collect();
        goals.extend(items.iter().filter(|i| i.method.is_some()).map(|i| i.trait_goal));
        let gids = self.s.solve(self.ctx, &goals)?;
        self.m.refresh();
        // 5. compare
        let mut extra = items.len();
        for (j, it) in items.iter().enumerate() {
            let r = &recs[it.rec];
            let a = self.s.answer(gids[j]);
            match r.tag.as_str() {
                "sel" => self.cmp_sel(&mut rep, r, &a),
                "proj" => self.cmp_proj(&mut rep, r, &a),
                _ => {
                    let ta = self.s.answer(gids[extra]);
                    extra += 1;
                    self.cmp_call(&mut rep, r, &ta, &usable[j].1)
                }
            }
        }
        Ok(rep)
    }

    fn generics_total(&self, def: u32) -> usize {
        self.s.t.dy.as_slice()[def as usize][0] as usize
    }

    fn why_cat(&self, a: &Answer) -> String {
        match a.status {
            rs::AMBIG => "ours: ambiguous".into(),
            rs::NO => "ours: no candidate".into(),
            rs::ERR => format!("ours: error ({})", why::NAMES[(a.why as usize).min(why::NAMES.len() - 1)]),
            rs::RIGID => "ours: rigid".into(),
            s => format!("ours: status {s}"),
        }
    }

    fn oracle_impl_macro(&self, r: &Rec) -> bool {
        let imp = r.field("impl");
        imp != "-" && self.macro_made.contains(imp)
    }

    fn cmp_sel(&self, rep: &mut Report, r: &Rec, a: &Answer) {
        let src = r.field("src");
        let key = || r.key.clone();
        if !a.ok() {
            let cat = if self.oracle_impl_macro(r) { "oracle impl is macro-made (absent from our headers)".to_string() } else { format!("{} (oracle: {src})", self.why_cat(a)) };
            return rep.fail("sel", cat, || format!("{} -> {}", r.key, src));
        }
        match (a.cand, src) {
            (cand::IMPL, "impl") => {
                let rec = a.words[0] as usize;
                let imp = self.path_of(self.d.l.index.irec0.as_slice()[rec][0]);
                let args = self.list_text(a.words[1]);
                if imp != r.field("impl") && self.oracle_impl_macro(r) {
                    rep.fail("sel", "oracle impl is macro-made, ours picked another impl", || format!("{} ours {imp} oracle {}", key(), r.field("impl")))
                } else if imp != r.field("impl") {
                    rep.fail("sel", "different impl", || format!("{} ours {imp} oracle {}", key(), r.field("impl")))
                } else if args != r.field("impl_args") {
                    rep.fail("sel", "same impl, different impl args", || format!("{} ours [{args}] oracle [{}]", key(), r.field("impl_args")))
                } else {
                    rep.ok("sel")
                }
            }
            (cand::BUILTIN, s) if s.starts_with("builtin") => rep.ok("sel"),
            (cand::OBJECT, "object") => rep.ok("sel"),
            (c, s) => {
                let cat = if self.oracle_impl_macro(r) { "oracle impl is macro-made, ours builtin".to_string() } else { format!("different source (ours {}, oracle {s})", cand::NAMES[c as usize]) };
                rep.fail("sel", cat, key)
            }
        }
    }

    fn cmp_proj(&self, rep: &mut Report, r: &Rec, a: &Answer) {
        if !a.ok() {
            let sel_key = r.key.rsplit_once(">::").map(|(h, _)| format!("{h}>")).unwrap_or_default();
            if self.sel_macro.contains(&sel_key) {
                return rep.fail("proj", "oracle impl is macro-made (absent from our headers)", || r.key.clone());
            }
            return rep.fail("proj", self.why_cat(a), || r.key.clone());
        }
        let ours = self.d.printer().ty(a.words[0]);
        if ours == r.field("ty") {
            rep.ok("proj")
        } else {
            rep.fail("proj", "different type", || format!("{} ours {ours} oracle {}", r.key, r.field("ty")))
        }
    }

    fn cmp_call(&self, rep: &mut Report, r: &Rec, ta: &Answer, args: &[u32]) {
        let want = r.field("inst");
        if !ta.ok() {
            let cat = if self.oracle_impl_macro(r) { "oracle impl is macro-made (absent from our headers)".to_string() } else { format!("{} (oracle kind {})", self.why_cat(ta), r.field("kind")) };
            return rep.fail("call", cat, || r.key.clone());
        }
        let Some((m_def, _)) = self.parse_method(r) else { return rep.fail("call", "unknown method", || r.key.clone()) };
        let v = self.d.l.interner.view();
        let ntr = self.generics_total(self.d.defs[m_def as usize].parent);
        let own = &args[ntr.min(args.len())..];
        let ours = match ta.cand {
            cand::IMPL => {
                let rec = ta.words[0] as usize;
                let imp = self.d.l.index.irec0.as_slice()[rec][0];
                let name = self.d.defs[m_def as usize].name;
                let key = (imp, name & 0x7FFF_FFFF | if self.d.defs[m_def as usize].kind == dk::ASSOC_TY { 0 } else { 1 << 31 });
                match self.assoc.get(&key) {
                    Some(&item) => {
                        let mut a: Vec<u32> = v.list(ta.words[1]).to_vec();
                        a.extend_from_slice(own);
                        self.instance_text(item, &a)
                    }
                    None => self.instance_text(m_def, args),
                }
            }
            cand::BUILTIN => return rep.fail("call", "builtin (shim) resolution not modelled", || r.key.clone()),
            _ => return rep.fail("call", "object / env resolution not modelled", || r.key.clone()),
        };
        if ours == want {
            rep.ok("call")
        } else if self.oracle_impl_macro(r) {
            rep.fail("call", "oracle impl is macro-made, ours differs", || format!("{} ours {ours} oracle {want}", r.key))
        } else {
            rep.fail("call", "different instance", || format!("{} ours {ours} oracle {want}", r.key))
        }
    }

    fn parse_method(&self, r: &Rec) -> Option<(u32, ())> {
        let path = &r.key[..r.key.find('<').unwrap_or(r.key.len())];
        self.paths.def(path).map(|d| (d, ()))
    }
}

fn dbg_stage(s: &str) {
    if std::env::var_os("CONCORDE_SOLVE_DEBUG").is_some() {
        eprintln!("stage: {s}");
    }
}

fn static_tag(t: &str) -> &'static str {
    match t {
        "call" => "call",
        "sel" => "sel",
        _ => "proj",
    }
}
