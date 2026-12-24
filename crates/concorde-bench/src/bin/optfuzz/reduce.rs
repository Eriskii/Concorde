//! Cuts a failing program down: fewer calls, then fewer statements, then smaller expressions, as long as rustc still
//! accepts it and Concorde still gets it wrong.
use std::path::Path;

use super::tree::*;
use super::{Tools, Way, parallel, read};

struct Reducer<'a> {
    tools: &'a Tools,
    way: &'a Way,
    case: &'a Path,
    /// How the whole program failed: a build error stays one, a wrong result stays a wrong result.
    build: bool,
    runs: usize,
    tried: usize,
}

/// One change to the program: at a path in an item, a node or nothing.
#[derive(Clone)]
struct Edit {
    item: usize,
    path: Vec<usize>,
    with: Option<Node>,
}

/// Tries at most this many programs.
const MOST: usize = 1500;

pub fn reduce(tools: &Tools, program: Program, way: &Way, case: &Path) -> String {
    let info = read(&case.join("info.txt"));
    let mut r = Reducer {
        tools,
        way,
        case,
        build: info.contains(": build ["),
        runs: if info.contains(": differs [") { 16 } else { tools.runs },
        tried: 0,
    };
    let mut p = r.calls(program);
    loop {
        let before = p.text().len();
        p = r.statements(p);
        p = r.expressions(p);
        if p.text().len() == before || r.tried > MOST {
            break;
        }
    }
    let text = p.text();
    let file = case.join("reduced.rs");
    std::fs::write(&file, &text).expect("the reduced program");
    let mut c = std::process::Command::new("rustfmt");
    c.env("PATH", &tools.path).args(["--edition", "2024"]).arg(&file);
    let _ = super::run(&mut c);
    text
}

impl Reducer<'_> {
    fn fails(&self, p: &Program, id: usize) -> bool {
        let dir = self.case.join(format!("try{id}"));
        std::fs::create_dir_all(&dir).expect("a work directory");
        std::fs::write(dir.join("p.rs"), p.text()).expect("a program");
        let bad = match self.tools.rustc(&dir, 0) {
            Ok(want) => match self.tools.check(&dir, self.way, &vec![], &want, self.runs) {
                Err(f) => (f.kind == "build") == self.build,
                Ok(()) => false,
            },
            Err(_) => false,
        };
        // (Code that is only wrong because a guard was cut out differs between rustc's levels too.)
        let bad = bad && matches!((self.tools.rustc(&dir, 0), self.tools.rustc(&dir, 3)), (Ok(a), Ok(b)) if a == b);
        let _ = std::fs::remove_dir_all(&dir);
        bad
    }

    /// The first of `of` that still fails; several are tried at once.
    fn first(&mut self, of: Vec<Program>) -> Option<Program> {
        for some in of.chunks(self.tools.jobs) {
            let at = self.tried;
            self.tried += some.len();
            let ids: Vec<usize> = (0..some.len()).collect();
            let bad = parallel(self.tools.jobs, &ids, |&i| self.fails(&some[i], at + i));
            if let Some(i) = bad.iter().position(|b| *b) {
                return Some(some[i].clone());
            }
            if self.tried > MOST {
                return None;
            }
        }
        None
    }

    /// Fewer calls in `main`.
    fn calls(&mut self, mut p: Program) -> Program {
        // The function named by the first difference, alone.
        let info = read(&self.case.join("info.txt"));
        let name = info.lines().nth(1).and_then(|l| l.split(": got").next()?.split(' ').next_back());
        if let Some((f, k)) = name.and_then(|n| n.strip_prefix('f')?.split_once('.')) {
            let one = format!("t{f}({k});");
            let alone = |keep: &dyn Fn(&str) -> bool| Program {
                items: p.items.clone(),
                tests: p.tests.iter().filter(|t| keep(&t.text())).cloned().collect(),
            };
            let start = format!("t{f}(");
            let tries = vec![alone(&|t| t.trim() == one), alone(&|t| t.starts_with(&start))];
            if let Some(q) = self.first(tries) {
                p = q;
            }
        }
        let mut size = p.tests.len() / 2;
        while size > 0 {
            let mut at = 0;
            while at < p.tests.len() {
                let mut q = p.clone();
                q.tests.drain(at..(at + size).min(p.tests.len()));
                match self.first(vec![q]) {
                    Some(q) => p = q,
                    None => at += size,
                }
            }
            size /= 2;
        }
        p
    }

    fn apply(p: &Program, edits: &[Edit]) -> Program {
        let mut q = p.clone();
        for e in edits {
            let n = q.items[e.item].node.at_mut(&e.path);
            *n = e.with.clone().unwrap_or(Node { kind: Kind::Fixed, parts: vec![] });
        }
        q
    }

    /// Every node that is still there, with its item and path.
    fn nodes(p: &Program) -> Vec<(usize, Vec<usize>, Node)> {
        let mut out = vec![];
        for i in p.used() {
            for path in p.items[i].node.paths() {
                let mut item = p.items[i].node.clone();
                let node = item.at_mut(&path).clone();
                out.push((i, path, node));
            }
        }
        out
    }

    /// Takes statements out, many at once first.
    fn statements(&mut self, mut p: Program) -> Program {
        let all = |p: &Program| -> Vec<Edit> {
            let of = Self::nodes(p).into_iter().filter(|n| n.2.kind == Kind::Stmt);
            of.map(|(item, path, _)| Edit { item, path, with: None }).collect()
        };
        let mut size = all(&p).len().div_ceil(2);
        while size > 0 && self.tried <= MOST {
            // (From the back: what a statement declares is used behind it.)
            let mut end = all(&p).len();
            while end > 0 && self.tried <= MOST {
                let edits = all(&p);
                end = end.min(edits.len());
                let start = end.saturating_sub(size);
                // Without those inside another one that goes.
                let some: Vec<Edit> = edits[start..end].to_vec();
                let outer = |e: &Edit| {
                    !some.iter().any(|o| o.item == e.item && o.path.len() < e.path.len() && e.path.starts_with(&o.path))
                };
                let some: Vec<Edit> = some.iter().filter(|e| outer(e)).cloned().collect();
                if let Some(q) = self.first(vec![Self::apply(&p, &some)]) {
                    p = q;
                }
                end = start;
            }
            size /= 2;
        }
        // A block in place of the `if` or loop around it.
        let mut again = true;
        while again && self.tried <= MOST {
            again = false;
            let mut tries = vec![];
            for (item, path, n) in Self::nodes(&p) {
                if n.kind == Kind::Stmt {
                    let blocks = n.kids().filter(|k| k.kind == Kind::Block);
                    tries.extend(blocks.map(|b| {
                        Self::apply(
                            &p,
                            &[Edit {
                                item,
                                path: path.clone(),
                                with: Some(Node { kind: Kind::Stmt, parts: vec![Part::Node(b.clone())] }),
                            }],
                        )
                    }));
                }
            }
            if let Some(q) = self.first(tries) {
                p = q;
                again = true;
            }
        }
        p
    }

    /// Puts a literal or a part of the same type in place of every expression.
    fn expressions(&mut self, mut p: Program) -> Program {
        let mut at = 0;
        while self.tried <= MOST {
            let of: Vec<_> = Self::nodes(&p)
                .into_iter()
                .filter(|n| matches!(n.2.kind, Kind::Expr(_)) && n.2.text().len() > 4)
                .collect();
            let Some((item, path, n)) = of.get(at) else { break };
            let Kind::Expr(t) = n.kind else { unreachable!() };
            let edit = |with: Node| Self::apply(&p, &[Edit { item: *item, path: path.clone(), with: Some(with) }]);
            let text = |s: &str| Node { kind: n.kind, parts: vec![Part::Text(s.into())] };
            let mut tries = vec![];
            let size = n.text().len();
            let literals: Vec<String> = match t {
                T::Bool => vec!["true".into(), "false".into()],
                _ if t.float() => vec![format!("1.0{}", t.name())],
                _ => vec![format!("0{}", t.name()), format!("1{}", t.name())],
            };
            tries.extend(literals.iter().filter(|l| l.len() < size).map(|l| edit(text(l))));
            for path in n.paths().iter().skip(1) {
                let kid = n.clone().at_mut(path).clone();
                if kid.kind == n.kind {
                    tries.push(edit(kid));
                }
            }
            match self.first(tries) {
                Some(q) => p = q,
                None => at += 1,
            }
        }
        p
    }
}
