//! Local-variable scoping over a flat body, and the list of global paths left for `Resolved::query`.

use crate::ast::{Body, k};
use concorde_resolve::consts::{NONE, NS_TYPE, NS_VALUE, QUERY_GENERIC_ARG, res, seg};

/// One path for the batched query.
#[derive(Clone, Debug)]
pub struct PathQ {
    pub node: u32,
    pub segs: Vec<u32>,
    pub ns: u32,
}

/// Preserves type-vs-const generic argument ambiguity in deferred body queries, matching the full body resolver.
pub(crate) fn type_query_mode(b: &Body, n: u32) -> u32 {
    let parent = b.parent[n as usize];
    if b.size[n as usize] == 2
        && b.fl(n) & (k::F_QSELF | k::F_GLOBAL) == 0
        && parent != NONE
        && concorde_resolve::query::may_be_const(b.kind[parent as usize], b.fl(parent), b.fl(n + 1))
    {
        QUERY_GENERIC_ARG
    } else {
        NS_TYPE
    }
}

/// Segment words of a path node (`E_PATH`, `TY_PATH`, `PAT_PATH`), `None` for qualified paths.
pub fn path_words(b: &Body, n: u32) -> Option<Vec<u32>> {
    // A qualified path queries its trait path (the first `payload` segments), if it has one.
    let qself = b.fl(n) & k::F_QSELF != 0;
    let take = if qself { b.payload[n as usize] as usize } else { usize::MAX };
    if qself && take == 0 {
        return None;
    }
    let mut w = Vec::with_capacity(4);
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
                let pat = self
                    .b
                    .children(n)
                    .find(|&c| (k::PAT_WILD..=k::PAT_CONST).contains(&self.b.kind[c as usize]));
                self.for_kids(n, |s, c| {
                    if Some(c) != pat {
                        s.node(c);
                    }
                });
                if let Some(p) = pat {
                    self.pattern(p);
                }
            }
            k::E_LET => {
                let mut it = self.b.children(n);
                if let (Some(c0), Some(c1), None) = (it.next(), it.next(), it.next()) {
                    self.node(c1);
                    self.pattern(c0);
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
                self.query(n, if kd == k::TY_PATH { type_query_mode(self.b, n) } else { NS_TYPE });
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
                    } else if sym != NONE {
                        s.queries.push(PathQ { node: c, segs: vec![sym], ns: NS_VALUE });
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
                let mut stack = [0u32; 8];
                let mut len = 0usize;
                let mut heap: Option<Vec<u32>> = None;
                for c in self.b.children(n) {
                    if let Some(v) = heap.as_mut() {
                        v.push(c);
                    } else if len < stack.len() {
                        stack[len] = c;
                        len += 1;
                    } else {
                        let mut v = Vec::with_capacity(16);
                        v.extend_from_slice(&stack);
                        v.push(c);
                        heap = Some(v);
                    }
                }
                let cs: &[u32] = match heap.as_deref() {
                    Some(v) => v,
                    None => &stack[..len],
                };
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
                let mut it = self.b.children(n);
                if self.b.fl(n) & k::F_LABEL != 0 {
                    let _ = it.next();
                }
                if let (Some(c0), Some(c1), Some(c2), None) = (it.next(), it.next(), it.next(), it.next()) {
                    self.node(c1);
                    let m = self.scope.len();
                    self.pattern(c0);
                    self.node(c2);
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ast::NONE;

    fn add_path(b: &mut Body, par: u32, sym: u32) -> u32 {
        let p = b.push(k::E_PATH, 0, NONE, par, [0, 0]);
        let s = b.push(k::PATH_SEG, 0, sym, p, [0, 0]);
        b.size[s as usize] = 1;
        b.size[p as usize] = 2;
        p
    }

    #[test]
    fn wave123_walker_zero_alloc_let_if_for_matches_scoping() {
        const SYM_X: u32 = 10;
        const SYM_Y: u32 = 11;
        const SYM_I: u32 = 12;

        let mut b = Body::default();
        let blk = b.push(k::E_BLOCK, 0, NONE, NONE, [0, 0]);

        // `let x = x_outer;` -> initializer runs BEFORE `x` is bound!
        let st_let = b.push(k::STMT_LET, 0, NONE, blk, [0, 0]);
        let pat_x = b.push(k::PAT_IDENT, 0, SYM_X, st_let, [0, 0]);
        b.size[pat_x as usize] = 1;
        let init_x = add_path(&mut b, st_let, SYM_X);
        b.size[st_let as usize] = b.len() as u32 - st_let;

        // `if let y = x { y } else if ... (5 branches = 10 + 1 else = 11 kids > 8 stack spill!)`
        let e_if = b.push(k::E_IF, k::F_HAS_ELSE, NONE, blk, [0, 0]);
        let mut if_let_inits = Vec::new();
        let mut if_let_uses = Vec::new();
        let mut if_let_pats = Vec::new();
        for _ in 0..5 {
            let cond = b.push(k::E_LET, 0, NONE, e_if, [0, 0]);
            let py = b.push(k::PAT_IDENT, 0, SYM_Y, cond, [0, 0]);
            b.size[py as usize] = 1;
            let rhs = add_path(&mut b, cond, SYM_X);
            b.size[cond as usize] = b.len() as u32 - cond;
            let body = b.push(k::E_BLOCK, 0, NONE, e_if, [0, 0]);
            let use_y = add_path(&mut b, body, SYM_Y);
            b.size[body as usize] = b.len() as u32 - body;
            if_let_pats.push(py);
            if_let_inits.push(rhs);
            if_let_uses.push(use_y);
        }
        let else_blk = b.push(k::E_BLOCK, 0, NONE, e_if, [0, 0]);
        let else_y = add_path(&mut b, else_blk, SYM_Y); // `y` out of scope in `else`!
        let else_x = add_path(&mut b, else_blk, SYM_X); // `x` in scope in `else`!
        b.size[else_blk as usize] = b.len() as u32 - else_blk;
        b.size[e_if as usize] = b.len() as u32 - e_if;

        // `'lbl: for i in x { i }` -> iter runs BEFORE `i` is bound, body sees `i`!
        let e_for = b.push(k::E_FOR, k::F_LABEL, NONE, blk, [0, 0]);
        let lbl = b.push(k::LIFETIME, 0, 99, e_for, [0, 0]);
        b.size[lbl as usize] = 1;
        let pat_i = b.push(k::PAT_IDENT, 0, SYM_I, e_for, [0, 0]);
        b.size[pat_i as usize] = 1;
        let iter_i = add_path(&mut b, e_for, SYM_I); // `i` NOT yet bound in iter expr!
        let for_blk = b.push(k::E_BLOCK, 0, NONE, e_for, [0, 0]);
        let for_use_i = add_path(&mut b, for_blk, SYM_I);
        b.size[for_blk as usize] = b.len() as u32 - for_blk;
        b.size[e_for as usize] = b.len() as u32 - e_for;

        b.size[blk as usize] = b.len() as u32 - blk;

        let no_consts = |_: u32| false;
        let mut w = Walker::new(&mut b, &no_consts);
        w.run();

        assert_eq!(w.b.res[init_x as usize], 0, "let initializer must not see its own binding");
        assert!(w.queries.iter().any(|q| q.node == init_x));
        for k in 0..5 {
            assert_eq!(w.b.res[if_let_inits[k] as usize], res::make(res::LOCAL, pat_x));
            assert_eq!(w.b.res[if_let_uses[k] as usize], res::make(res::LOCAL, if_let_pats[k]));
        }
        assert_eq!(w.b.res[else_y as usize], 0, "if-let binding must not leak into else");
        assert_eq!(w.b.res[else_x as usize], res::make(res::LOCAL, pat_x));
        assert_eq!(w.b.res[iter_i as usize], 0, "for-loop iter must not see loop variable");
        assert_eq!(w.b.res[for_use_i as usize], res::make(res::LOCAL, pat_i));
    }

    #[test]
    fn wave127_shorthand_field_init_nonlocal_emits_value_query() {
        const SYM_LOCAL: u32 = 20;
        const SYM_FN_ITEM: u32 = 21;
        const SYM_STRUCT: u32 = 22;

        let mut b = Body::default();
        let blk = b.push(k::E_BLOCK, 0, NONE, NONE, [0, 0]);
        let st_let = b.push(k::STMT_LET, 0, NONE, blk, [0, 0]);
        let pat_l = b.push(k::PAT_IDENT, 0, SYM_LOCAL, st_let, [0, 0]);
        b.size[pat_l as usize] = 1;
        b.size[st_let as usize] = b.len() as u32 - st_let;

        // `S { local_var, module_fn_item }`
        let e_struct = b.push(k::E_STRUCT, 0, NONE, blk, [0, 0]);
        let _p_struct = add_path(&mut b, e_struct, SYM_STRUCT);
        let fi_local = b.push(k::E_FIELD_INIT, k::F_FI_SHORTHAND, SYM_LOCAL, e_struct, [0, 0]);
        b.size[fi_local as usize] = 1;
        let fi_item = b.push(k::E_FIELD_INIT, k::F_FI_SHORTHAND, SYM_FN_ITEM, e_struct, [0, 0]);
        b.size[fi_item as usize] = 1;
        b.size[e_struct as usize] = b.len() as u32 - e_struct;
        b.size[blk as usize] = b.len() as u32 - blk;

        let no_consts = |_: u32| false;
        let mut w = Walker::new(&mut b, &no_consts);
        w.run();

        assert_eq!(w.b.res[fi_local as usize], res::make(res::LOCAL, pat_l));
        assert_eq!(w.b.res[fi_item as usize], 0);
        assert!(
            w.queries.iter().any(|q| q.node == fi_item && q.segs == [SYM_FN_ITEM] && q.ns == NS_VALUE),
            "non-local shorthand E_FIELD_INIT must emit NS_VALUE query, got {:?}",
            w.queries
        );
    }
}
