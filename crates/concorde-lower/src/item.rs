//! Fn instances (entry ABI, parameters), constructor functions, consts and statics.

use crate::R;
use crate::abi::Abi;
use crate::cx::Cx;
use crate::expr::V;
use crate::fx::{Base, Fx, Pl};
use crate::inst::Key;
use concorde_check::ast::k;
use concorde_codegen::ir::{FuncId, ModuleBuf};
use concorde_codegen::opcodes::*;
use concorde_resolve::consts::dk;

impl Cx<'_> {
    pub fn static_ty(&mut self, def: u32) -> R<u32> {
        let t = self.w.ty_of[def as usize];
        self.mono(t, &[])
    }

    /// The data-image offset of static `def` (zero-initialized; its initializer is not evaluated yet).
    pub fn static_data(&mut self, m: &mut ModuleBuf, def: u32, t: u32) -> R<u32> {
        if let Some(&o) = self.statics.get(&def) {
            return Ok(o);
        }
        let tl = self.tl(t)?;
        let o = m.add_data(&vec![0u8; tl.size.max(1) as usize], tl.align.max(8) as usize);
        self.statics.insert(def, o);
        self.static_list.push((def, o, t));
        Ok(o)
    }
}

impl Fx<'_, '_, '_> {
    pub fn abi_of_ty(&mut self, t: u32) -> R<Abi> {
        let tl = self.tl(t)?;
        Ok(Abi::of(&tl))
    }

    /// Reads the incoming parameters of the given types (after an optional sret pointer), as places.
    pub fn incoming(&mut self, tys: &[u32], ret: u32) -> R<Vec<Pl>> {
        let rabi = self.abi_of_ty(ret)?;
        let mut irtys = vec![];
        if rabi == Abi::Ind {
            irtys.push(TY_PTR);
        }
        let mut abis = vec![];
        for &t in tys {
            let a = self.abi_of_ty(t)?;
            abis.push(a);
            match a {
                Abi::Zst => {}
                Abi::W8 => irtys.push(TY_I64),
                Abi::W16 => irtys.push(TY_I128),
                Abi::Ind => irtys.push(TY_PTR),
            }
        }
        let slots = self.b.params(&irtys);
        let mut si = 0;
        if rabi == Abi::Ind {
            self.sret = Some(slots[0]);
            si = 1;
        }
        let mut out = vec![];
        for (i, a) in abis.iter().enumerate() {
            let pl = match a {
                Abi::Zst => self.obj(0, 1),
                Abi::Ind => Pl { b: Base::Ptr(slots[si]), off: 0, meta: None },
                _ => Pl { b: Base::Fr(slots[si]), off: 0, meta: None },
            };
            if *a != Abi::Zst {
                si += 1;
            }
            let _ = i;
            out.push(pl);
        }
        Ok(out)
    }

    pub fn lower_item(cx: &mut Cx<'_>, m: &mut ModuleBuf, key: Key, fid: FuncId) -> R<()> {
        let def = key.def;
        let tb = cx.body_of(def)?;
        let mut fx = Fx::new(cx, m, fid, tb.clone(), key.args.clone());
        let ret = fx.mono(tb.ret)?;
        fx.ret_ty = ret;
        let mut pts = tb.params.iter().map(|&p| fx.mono(p)).collect::<R<Vec<_>>>()?;
        // `#[track_caller]`: the caller's `&'static Location` comes last.
        let tracks = key.kind == crate::inst::kind::ITEM && fx.cx.track_caller(def);
        if tracks {
            pts.push(fx.cx.loc_ref_ty()?);
        }
        let pls = fx.incoming(&pts, ret)?;
        if tracks {
            let p = fx.ld(pls[pls.len() - 1], TY_PTR);
            fx.caller_loc = Some(p);
        }
        fx.begin_body();
        let body = &tb.body;
        let params_node = body.first_of(0, k::PARAMS);
        let mut idx = 0;
        if let Some(pn) = params_node {
            for c in body.kids(pn) {
                let (pl, t) = (pls[idx], pts[idx]);
                idx += 1;
                if fx.nk(c) == k::SELF_PARAM {
                    fx.bind_param(c, pl, t)?;
                } else {
                    let pat = fx.kids(c)[0];
                    fx.bind_param(pat, pl, t)?;
                }
            }
        }
        let block =
            body.kids(0).into_iter().rev().find(|&c| fx.nk(c) == k::E_BLOCK).ok_or("function without a body block")?;
        let (v, vt) = fx.expr_t(block)?;
        fx.emit_return(Some((v, vt)))?;
        fx.finish()?;
        Ok(())
    }

    pub fn lower_ctor(cx: &mut Cx<'_>, m: &mut ModuleBuf, key: Key, fid: FuncId) -> R<()> {
        let def = key.def;
        let adt = if cx.w.kind(def) == dk::VARIANT { cx.w.parent(def) } else { def };
        let t = cx.tcx().adt(adt, &key.args);
        let tb = std::sync::Arc::new(concorde_check::typed::TypedBody::default());
        let mut fx = Fx::new(cx, m, fid, tb, key.args.clone());
        fx.ret_ty = t;
        let vi = fx.variant_of_def(def);
        let ftys = fx.field_tys(t, vi)?;
        let pls = fx.incoming(&ftys, t)?;
        fx.begin_body();
        let vals: Vec<(V, u32)> = {
            let mut v = vec![];
            for (pl, &ft) in pls.iter().zip(&ftys) {
                let tl = fx.tl(ft)?;
                v.push((fx.load_v(*pl, &tl), ft));
            }
            v
        };
        let r = fx.build_ctor(def, t, &vals)?;
        fx.emit_return(Some((r, t)))?;
        fx.finish()?;
        Ok(())
    }

    /// A function returning the value of an anonymous const: expression `args[0]` of the owner's body, or (with
    /// `SIG_BIT`) the array length at that header node of its signature.
    pub fn lower_anon_const(cx: &mut Cx<'_>, m: &mut ModuleBuf, key: Key, fid: FuncId) -> R<()> {
        let (tb, node) = if key.args[0] & crate::ceval::SIG_BIT != 0 {
            let tb = cx.sig_const_body(key.def, key.args[0] & !crate::ceval::SIG_BIT)?;
            let blk = tb.body.kids(0).into_iter().rev().find(|&c| tb.body.kind[c as usize] == k::E_BLOCK);
            (tb.clone(), blk.ok_or("signature const without a body")?)
        } else {
            (cx.body_of(key.def)?, key.args[0])
        };
        let mut fx = Fx::new(cx, m, fid, tb, key.args[1..].to_vec());
        let ret = fx.nty(node)?;
        fx.ret_ty = ret;
        fx.incoming(&[], ret)?;
        fx.begin_body();
        let (v, vt) = fx.expr_t(node)?;
        fx.emit_return(Some((v, vt)))?;
        fx.finish()
    }

    pub fn lower_once_shim(_cx: &mut Cx<'_>, _m: &mut ModuleBuf, key: Key, _fid: FuncId) -> R<()> {
        Err(format!("call_once shim for #{} is not supported yet", key.def))
    }

    pub fn const_value(&mut self, def: u32, n: u32, t: u32) -> R<V> {
        let args = match self.tb.callee.get(&n).cloned() {
            Some((_, a)) => a.iter().map(|&x| self.mono(x)).collect::<R<Vec<_>>>()?,
            None => vec![],
        };
        self.const_inst(def, args, t)
    }

    /// A use of a const: the value of a call of its (argument-less) initializer instance.
    pub fn const_inst(&mut self, def: u32, args: Vec<u32>, t: u32) -> R<V> {
        use concorde_ty::solve_cpu::Instance;
        let (d, a) = match self.cx.lc.tcx.solver.resolve_instance(def, &args, 0) {
            Instance::Item { def, args } => (def, args),
            other => return Err(format!("const {} resolves to {other:?}", self.cx.path(def))),
        };
        let f = self.cx.func_id(self.b.m, Key::item(d, a));
        self.emit_call(crate::call::Target::Direct(f), &[], t)
    }

    pub fn special_item(&mut self, _def: u32, _args: &[u32], _vals: &[(V, u32)], _ret: u32) -> R<Option<V>> {
        Ok(None)
    }
}

impl Fx<'_, '_, '_> {
    /// The program entry when there are statics: run their initializers (in discovery order), then the user's `main`.
    pub fn build_entry(cx: &mut Cx<'_>, m: &mut ModuleBuf, fid: FuncId, main: FuncId) -> R<()> {
        let tb = std::sync::Arc::new(concorde_check::typed::TypedBody::default());
        let mut fx = Fx::new(cx, m, fid, tb, vec![]);
        let ps = fx.b.params(&[TY_I64, TY_I64]);
        fx.begin_body();
        let list = fx.cx.static_list.clone();
        for (def, off, t) in list {
            let f = fx.cx.func_id(fx.b.m, Key::item(def, vec![]));
            let v = fx.emit_call(crate::call::Target::Direct(f), &[], t)?;
            let tl = fx.tl(t)?;
            let p = fx.tmp(TY_PTR);
            fx.b.global_addr(p, false, off);
            fx.store_v(Pl { b: Base::Ptr(p), off: 0, meta: None }, v, &tl);
        }
        let r = fx.b.call(main, &[(TY_I64, ps[0]), (TY_I64, ps[1])], Some(TY_I64)).unwrap();
        fx.b.ret_val(TY_I64, r);
        fx.b.block();
        fx.finish()?;
        Ok(())
    }
}
