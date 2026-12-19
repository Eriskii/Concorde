//! Local-variable scoping over a flat body, and the list of global paths left for `Resolved::query`.

use crate::ast::{Body, k};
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

    #[inline]
    fn for_kids(&mut self, n: u32, mut f: impl FnMut(&mut Self, u32)) {
        let mut c = n + 1;
        let end = self.b.end(n);
        while c < end {
            let next = c + self.b.size[c as usize].max(1);
            f(self, c);
            c = next;
        }
    }

    fn kids_all(&mut self, n: u32) {
        self.for_kids(n, Self::node);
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
                self.for_kids(n, Self::pat);
            }
            k::PAT_FIELD => {
                if self.b.fl(n) & k::F_SHORTHAND != 0 {
                    self.declare(self.b.payload[n as usize], n);
                }
                self.for_kids(n, Self::pat);
            }
            k::PAT_PATH => {
                self.query(n, NS_VALUE);
                self.kids_all(n);
            }
            k::PAT_STRUCT | k::PAT_TUPLE_STRUCT => {
                let ns = if kd == k::PAT_STRUCT { NS_TYPE } else { NS_VALUE };
                self.for_kids(n, |s, c| {
                    if s.b.kind[c as usize] == k::PAT_PATH {
                        s.query(c, ns);
                        s.kids_all(c);
                    } else {
                        s.pat(c);
                    }
                });
            }
            k::PAT_OR => self.for_kids(n, Self::pat),
            _ if (k::PAT_WILD..=k::PAT_CONST).contains(&kd) => {
                self.for_kids(n, |s, c| {
                    if (k::PAT_WILD..=k::PAT_CONST).contains(&s.b.kind[c as usize]) {
                        s.pat(c);
                    } else {
                        s.node(c);
                    }
                });
            }
            _ => self.node(n),
        }
    }

    pub fn node(&mut self, n: u32) {
        let kd = self.b.kind[n as usize];
        match kd {
            k::FN => self.kids_all(n),
            k::PARAMS => self.for_kids(n, |s, c| {
                if s.b.kind[c as usize] == k::SELF_PARAM {
                    s.scope.push((concorde_lex::sym::KW_SELF_LOWER, c));
                } else if let Some(p) = s.b.children(c).next() {
                    s.pattern(p);
                }
            }),
            k::E_BLOCK | k::E_WHILE => {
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
            k::E_STRUCT => self.for_kids(n, |s, c| match s.b.kind[c as usize] {
                k::E_PATH if c == n + 1 => {
                    s.query(c, NS_TYPE);
                    s.kids_all(c);
                }
                k::E_FIELD_INIT if s.b.fl(c) & k::F_FI_SHORTHAND != 0 => {
                    let sym = s.b.payload[c as usize];
                    if let Some(l) = s.lookup(sym) {
                        s.b.res[c as usize] = res::make(res::LOCAL, l);
                    }
                }
                k::E_FIELD_INIT => s.kids_all(c),
                _ => s.node(c),
            }),
            k::E_MATCH => self.for_kids(n, |s, c| match s.b.kind[c as usize] {
                k::ATTR => {}
                k::ARM => {
                    let m = s.scope.len();
                    let mut first_done = false;
                    s.for_kids(c, |s, a| {
                        if s.b.kind[a as usize] != k::ATTR {
                            if !first_done {
                                s.pattern(a);
                                first_done = true;
                            } else {
                                s.node(a);
                            }
                        }
                    });
                    s.scope.truncate(m);
                }
                _ => s.node(c),
            }),
            k::E_IF => {
                let cs = self.b.kid_list(n);
                let has_else = self.b.fl(n) & k::F_HAS_ELSE != 0;
                let npairs = (cs.len() - has_else as usize) / 2;
                for i in 0..npairs {
                    let m = self.scope.len();
                    self.node(cs[2 * i]);
                    self.node(cs[2 * i + 1]);
                    self.scope.truncate(m);
                }
                if has_else {
                    self.node(*cs.last().unwrap());
                }
            }
            k::E_FOR => {
                let cs = self.b.kid_list(n);
                let rest = if self.b.fl(n) & k::F_LABEL != 0 { &cs[1..] } else { &cs[..] };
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
                self.for_kids(n, |s, c| match s.b.kind[c as usize] {
                    k::ATTR => {}
                    k::PARAM => s.for_kids(c, |s, x| {
                        let kx = s.b.kind[x as usize];
                        if kx != k::ATTR {
                            if (k::PAT_WILD..=k::PAT_CONST).contains(&kx) {
                                s.pattern(x);
                            } else {
                                s.node(x);
                            }
                        }
                    }),
                    _ => s.node(c),
                });
                self.scope.truncate(m);
            }
            _ if (k::PAT_WILD..=k::PAT_CONST).contains(&kd) => self.pat(n),
            _ => self.kids_all(n),
        }
    }
}
