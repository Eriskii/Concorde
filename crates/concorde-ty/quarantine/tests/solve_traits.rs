//! TRAIT and PROJ goals on a user crate with every impl shape, plus std.

mod solve;

use concorde_ty::consts::ty;
use concorde_ty::dump::Dump;
use concorde_ty::solve::consts::{cand, rs};
use concorde_ty::solve::host::TyMaker;
use concorde_ty::solve::{Answer, Solver, proj_goal, trait_goal};
use std::collections::HashMap;

struct T<'a> {
    names: HashMap<String, Vec<u32>>,
    m: TyMaker<'a>,
    d: Dump<'a>,
}

impl T<'_> {
    fn def(&self, p: &str) -> u32 {
        solve::def(&self.names, p)
    }
    fn adt(&mut self, p: &str, args: &[u32]) -> u32 {
        let d = self.def(p);
        self.m.adt(d, args).unwrap()
    }
    fn tg(&mut self, tr: &str, tys: &[u32]) -> [u32; 4] {
        let l = self.m.list(tys).unwrap();
        trait_goal(self.def(tr), l, 0)
    }
    fn pg(&mut self, item: &str, tys: &[u32]) -> [u32; 4] {
        let l = self.m.list(tys).unwrap();
        proj_goal(self.def(item), l, 0)
    }
    fn ty(&self, t: u32) -> String {
        self.d.printer().ty(t)
    }
    /// `impl path` of a trait answer.
    fn imp(&self, a: &Answer) -> String {
        let rec = a.words[0] as usize;
        let l = self.d.l;
        self.d.path(l.index.irec0.as_slice()[rec][0])
    }
}

#[test]
fn trait_and_projection_goals() {
    let w = solve::user_world("traits.rs");
    let l = w.lower().unwrap();
    let ctx = &w.stack.ctx;
    let names = solve::Fixture::paths(&w, &l);
    let d = Dump::new(&w.corpus, &w.r, &l, Default::default());
    let mut t = T { names, m: TyMaker::new(ctx, &l), d };
    let mut s = Solver::new(ctx, &w.input(), &l).unwrap();
    let (i32_, u8_, u16_) = (ty::INT0 + 2, ty::UINT0, ty::UINT0 + 1);
    let dog = t.adt("user::Dog", &[]);
    let bird = t.adt("user::Bird", &[u8_]);
    let sq = t.adt("user::Sq", &[]);
    let wsq = t.adt("user::Wrap", &[sq]);
    let rsq = t.m.reference(sq, false).unwrap();
    let vec_i32 = {
        let g = t.adt("alloc::alloc::Global", &[]);
        t.adt("alloc::vec::Vec", &[i32_, g])
    };
    let goals = vec![
        t.tg("user::Animal", &[dog]),                      // 0 impl
        t.tg("user::Animal", &[bird]),                     // 1 generic impl, args [u8]
        t.tg("user::Animal", &[u16_]),                     // 2 none
        t.tg("user::Describe", &[dog]),                    // 3 blanket impl
        t.tg("core::marker::Sized", &[i32_]),              // 4 builtin
        t.tg("core::marker::Sized", &[ty::STR]),           // 5 none
        t.pg("user::Shape::Out", &[sq]),                   // 6 i32
        t.pg("user::Shape::Out", &[wsq]),                  // 7 (i32, i32)
        t.pg("user::Shape::Out", &[rsq]),                  // 8 i32
        t.tg("core::clone::Clone", &[vec_i32]),            // 9 Vec impl
        t.tg("core::marker::Send", &[dog]),                // 10 auto
        t.tg("user::Shape", &[u8_]),                       // 11 none
    ];
    let ans = s.answers(ctx, &goals).unwrap();
    for (g, a) in goals.iter().zip(&ans) {
        println!("{g:?} -> {a:?}");
    }
    println!("{:?}", s.stats);
    assert_eq!(s.status(), 0);
    assert!(ans[0].ok() && ans[0].cand == cand::IMPL);
    assert_eq!(t.imp(&ans[0]), "user::{impl#0}");
    assert!(ans[1].ok() && ans[1].cand == cand::IMPL);
    assert_eq!(t.imp(&ans[1]), "user::{impl#1}");
    assert_eq!(l.interner.view().list(ans[1].words[1]), &[u8_]);
    assert_eq!(ans[2].status, rs::NO);
    assert!(ans[3].ok() && ans[3].cand == cand::IMPL);
    assert!(ans[4].ok() && ans[4].cand == cand::BUILTIN);
    assert_eq!(ans[5].status, rs::NO);
    assert!(ans[6].ok());
    assert_eq!(ans[6].words[0], i32_);
    let want = t.m.tuple(&[i32_, i32_]).unwrap();
    assert_eq!(t.ty(ans[7].words[0]), "(i32, i32)");
    assert_eq!(ans[7].words[0], want);
    assert_eq!(ans[8].words[0], i32_);
    assert!(ans[9].ok() && ans[9].cand == cand::IMPL);
    println!("vec clone impl: {}", t.imp(&ans[9]));
    assert!(ans[10].ok() && ans[10].cand == cand::AUTO);
    assert_eq!(ans[11].status, rs::NO);
}
