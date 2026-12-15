//! Local-variable scoping over a flat body, and the list of global paths left for `Resolved::query`.

use crate::ast::{Body, NONE, k};
use concorde_resolve::consts::{NS_TYPE, NS_VALUE, res, seg};

/// One path for the batched query.
#[derive(Clone, Debug)]
pub struct PathQ {
    pub node: u32,
    pub segs: Vec<u32>,
    pub ns: u32,
}

/// Segment words of a path node (`E_PATH`, `TY_PATH`, `PAT_PATH`), `None` for qualified paths.
pub fn path_words(b: &Body, n: u32) -> Option<Vec<u32>> {
    // A qualified path queries its trait path (the first `payload` segments), if it has one.
    let qself = b.fl(n) & k::F_QSELF != 0;
    let take = if qself { b.payload[n as usize] as usize } else { usize::MAX };
    if qself && take == 0 {
        return None;
    }
    let mut w = vec![];
    if b.fl(n) & k::F_GLOBAL != 0 {
        w.push(seg::ROOT);
    }
    for c in b.children(n).filter(|&c| b.kind[c as usize] == k::PATH_SEG).take(take) {
        let p = b.payload[c as usize];
        w.push(match p {
            x if x == concorde_lex::sym::KW_CRATE => seg::CRATE,
            x if x == concorde_lex::sym::KW_SELF_LOWER => seg::SELF_MOD,
            x if x == concorde_lex::sym::KW_SUPER => seg::SUPER,
            x if x == concorde_lex::sym::KW_SELF_UPPER => seg::SELF_TY,
            x => x,
        });
    }
    Some(w)
}

pub struct Walker<'a> {
    pub b: &'a mut Body,
    scope: Vec<(u32, u32)>,
    pat_names: Vec<(u32, u32)>,
    pub queries: Vec<PathQ>,
    /// Ident patterns that name a constant or unit item (decided by the first query batch).
    pub path_idents: &'a dyn Fn(u32) -> bool,
}

impl<'a> Walker<'a> {
    pub fn new(b: &'a mut Body, path_idents: &'a dyn Fn(u32) -> bool) -> Self {
        Walker { b, scope: vec![], pat_names: vec![], queries: vec![], path_idents }
    }

    pub fn run(&mut self) {
        self.node(0);
    }

    fn lookup(&self, sym: u32) -> Option<u32> {
        self.scope.iter().rev().find(|(s, _)| *s == sym).map(|&(_, n)| n)
    }

    fn query(&mut self, n: u32, ns: u32) {
        if let Some(segs) = path_words(self.b, n) {
            let ns = if self.b.fl(n) & k::F_QSELF != 0 { NS_TYPE } else { ns };
            self.queries.push(PathQ { node: n, segs, ns });
        }
    }

    fn single_seg(&self, n: u32) -> Option<u32> {
        if self.b.fl(n) & (k::F_GLOBAL | k::F_QSELF) != 0 {
            return None;
        }
        let mut it = self.b.children(n).filter(|&c| self.b.kind[c as usize] == k::PATH_SEG);
        let s = it.next()?;
        if it.next().is_some() || self.b.fl(s) & (k::F_ANGLE | k::F_PAREN_ARGS) != 0 {
            return None;
        }
        Some(self.b.payload[s as usize])
    }

    fn declare(&mut self, sym: u32, node: u32) {
        if let Some(&(_, first)) = self.pat_names.iter().find(|(s, _)| *s == sym) {
            self.b.alias[node as usize] = first;
            return;
        }
        self.pat_names.push((sym, node));
        self.scope.push((sym, node));
    }

    fn cond(&mut self, n: u32) {
        self.node(n)
    }

    fn kids_all(&mut self, n: u32) {
        let mut c = n + 1;
        let end = self.b.end(n);
        while c < end {
            let next = c + self.b.size[c as usize].max(1);
            self.node(c);
            c = next;
        }
    }

    fn pattern(&mut self, p: u32) {
        self.pat_names.clear();
        self.pat(p);
    }

    fn pat(&mut self, n: u32) {
        let kd = self.b.kind[n as usize];
        match kd {
            k::PAT_IDENT => {
                let f = self.b.fl(n);
                if f & (k::F_PAT_REF | k::F_PAT_MUT | k::F_HAS_SUB) == 0 && (self.path_idents)(n) {
                    return; // names a constant or unit item: the query batch resolved it
                }
                self.declare(self.b.payload[n as usize], n);
                let mut c = n + 1;
                let end = self.b.end(n);
                while c < end {
                    let next = c + self.b.size[c as usize].max(1);
                    self.pat(c);
                    c = next;
                }
            }
            k::PAT_FIELD => {
                if self.b.fl(n) & k::F_SHORTHAND != 0 {
                    self.declare(self.b.payload[n as usize], n);
                }
                let mut c = n + 1;
                let end = self.b.end(n);
                while c < end {
                    let next = c + self.b.size[c as usize].max(1);
                    self.pat(c);
                    c = next;
                }
            }
            k::PAT_PATH => {
                let ns = NS_VALUE;
                self.query(n, ns);
                self.kids_all(n);
            }
            k::PAT_STRUCT | k::PAT_TUPLE_STRUCT => {
                let mut c = n + 1;
                let end = self.b.end(n);
                while c < end {
                    let next = c + self.b.size[c as usize].max(1);
                    if self.b.kind[c as usize] == k::PAT_PATH {
                        self.query(c, if kd == k::PAT_STRUCT { NS_TYPE } else { NS_VALUE });
                        self.kids_all(c);
                    } else {
                        self.pat(c);
                    }
                    c = next;
                }
            }
            k::PAT_OR => {
                let mut c = n + 1;
                let end = self.b.end(n);
                while c < end {
                    let next = c + self.b.size[c as usize].max(1);
                    self.pat(c);
                    c = next;
                }
            }
            _ if (k::PAT_WILD..=k::PAT_CONST).contains(&kd) => {
                let mut c = n + 1;
                let end = self.b.end(n);
                while c < end {
                    let next = c + self.b.size[c as usize].max(1);
                    if (k::PAT_WILD..=k::PAT_CONST).contains(&self.b.kind[c as usize]) {
                        self.pat(c);
                    } else {
                        self.node(c);
                    }
                    c = next;
                }
            }
            _ => self.node(n),
        }
    }

    pub fn node(&mut self, n: u32) {
        let kd = self.b.kind[n as usize];
        match kd {
            k::FN => self.kids_all(n),
            k::PARAMS => {
                let mut c = n + 1;
                let end = self.b.end(n);
                while c < end {
                    let next = c + self.b.size[c as usize].max(1);
                    if self.b.kind[c as usize] == k::SELF_PARAM {
                        self.scope.push((concorde_lex::sym::KW_SELF_LOWER, c));
                    } else if let Some(p) = self.b.children(c).next() {
                        self.pattern(p);
                    }
                    c = next;
                }
            }
            k::E_BLOCK => {
                let m = self.scope.len();
                self.kids_all(n);
                self.scope.truncate(m);
            }
            k::STMT_LET => {
                let kids = self.b.kid_list(n);
                let pat =
                    kids.iter().copied().find(|&c| (k::PAT_WILD..=k::PAT_CONST).contains(&self.b.kind[c as usize]));
                for &c in &kids {
                    if Some(c) != pat {
                        self.node(c);
                    }
                }
                if let Some(p) = pat {
                    self.pattern(p);
                }
            }
            k::E_LET => {
                let kids = self.b.kid_list(n);
                if kids.len() == 2 {
                    self.node(kids[1]);
                    self.pattern(kids[0]);
                }
            }
            k::E_PATH => {
                if let Some(s) = self.single_seg(n)
                    && let Some(l) = self.lookup(s)
                {
                    self.b.res[n as usize] = res::make(res::LOCAL, l);
                } else {
                    self.query(n, NS_VALUE);
                }
                self.kids_all(n);
            }
            k::TY_PATH | k::TRAIT_BOUND => {
                self.query(n, NS_TYPE);
                self.kids_all(n);
            }
            k::E_STRUCT => {
                // The first child is the struct's path; a path after it is the `..base` expression.
                let mut c = n + 1;
                let end = self.b.end(n);
                while c < end {
                    let next = c + self.b.size[c as usize].max(1);
                    match self.b.kind[c as usize] {
                        k::E_PATH if c == n + 1 => {
                            self.query(c, NS_TYPE);
                            self.kids_all(c);
                        }
                        k::E_FIELD_INIT => {
                            if self.b.fl(c) & k::F_FI_SHORTHAND != 0 {
                                let s = self.b.payload[c as usize];
                                if let Some(l) = self.lookup(s) {
                                    self.b.res[c as usize] = res::make(res::LOCAL, l)
                                }
                            } else {
                                self.kids_all(c);
                            }
                        }
                        _ => self.node(c),
                    }
                    c = next;
                }
            }
            k::E_MATCH => {
                let mut c = n + 1;
                let end = self.b.end(n);
                while c < end {
                    let next = c + self.b.size[c as usize].max(1);
                    let kc = self.b.kind[c as usize];
                    if kc == k::ATTR {
                        c = next;
                        continue;
                    }
                    if kc == k::ARM {
                        let m = self.scope.len();
                        let mut a = c + 1;
                        let a_end = self.b.end(c);
                        let mut first_done = false;
                        while a < a_end {
                            let a_next = a + self.b.size[a as usize].max(1);
                            if self.b.kind[a as usize] != k::ATTR {
                                if !first_done {
                                    self.pattern(a);
                                    first_done = true;
                                } else {
                                    self.node(a);
                                }
                            }
                            a = a_next;
                        }
                        self.scope.truncate(m);
                    } else {
                        self.node(c);
                    }
                    c = next;
                }
            }
            k::E_IF => {
                let cs = self.b.kid_list(n);
                let has_else = self.b.fl(n) & k::F_HAS_ELSE != 0;
                let npairs = (cs.len() - has_else as usize) / 2;
                for i in 0..npairs {
                    let m = self.scope.len();
                    self.cond(cs[2 * i]);
                    self.node(cs[2 * i + 1]);
                    self.scope.truncate(m);
                }
                if has_else {
                    self.node(*cs.last().unwrap());
                }
            }
            k::E_WHILE => {
                let m = self.scope.len();
                self.kids_all(n);
                self.scope.truncate(m);
            }
            k::E_FOR => {
                let cs = self.b.kid_list(n);
                let (lab, rest) = if self.b.fl(n) & k::F_LABEL != 0 { (1, &cs[1..]) } else { (0, &cs[..]) };
                let _ = lab;
                if rest.len() == 3 {
                    self.node(rest[1]);
                    let m = self.scope.len();
                    self.pattern(rest[0]);
                    self.node(rest[2]);
                    self.scope.truncate(m);
                }
            }
            k::E_CLOSURE => {
                let m = self.scope.len();
                let mut c = n + 1;
                let end = self.b.end(n);
                while c < end {
                    let next = c + self.b.size[c as usize].max(1);
                    let kc = self.b.kind[c as usize];
                    if kc == k::ATTR {
                        c = next;
                        continue;
                    }
                    if kc == k::PARAM {
                        let mut x = c + 1;
                        let x_end = self.b.end(c);
                        while x < x_end {
                            let x_next = x + self.b.size[x as usize].max(1);
                            let kx = self.b.kind[x as usize];
                            if kx != k::ATTR {
                                if (k::PAT_WILD..=k::PAT_CONST).contains(&kx) {
                                    self.pattern(x);
                                } else {
                                    self.node(x);
                                }
                            }
                            x = x_next;
                        }
                    } else {
                        self.node(c);
                    }
                    c = next;
                }
                self.scope.truncate(m);
            }
            _ if (k::PAT_WILD..=k::PAT_CONST).contains(&kd) => self.pat(n),
            _ => self.kids_all(n),
        }
    }
}

pub const fn unused() -> u32 {
    NONE
}
