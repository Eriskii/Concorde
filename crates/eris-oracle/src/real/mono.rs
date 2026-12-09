//! `mono`: the monomorphized items of the crate (what `-Zprint-mono-items` lists), with exact substitutions.

use std::collections::BTreeMap;

use rustc_middle::mono::MonoItem;
use rustc_middle::ty::{Instance, InstanceKind, ShimKind};

use super::ctx::Cx;
use super::defpath::def_path;
use super::out::Sink;

/// `(tag, instance text, kind)` -> fields.
type Items = BTreeMap<(&'static str, String, String), Vec<(&'static str, String)>>;

impl<'tcx> Cx<'tcx> {
    /// `(kind, text)` of an instance: `item`/`intrinsic`/`virtual`/`shim:...`, and `path<args>` (full arg list,
    /// parent args first, regions erased).
    pub fn instance_str(&self, inst: Instance<'tcx>) -> (String, String) {
        let tcx = self.tcx;
        // A closure's own args (kind, signature, upvar types) are implied by its parent args; only those print.
        let with_args = |d| {
            let mut p = self.printer(false);
            let n = if tcx.is_closure_like(d) { tcx.generics_of(d).parent_count } else { inst.args.len() };
            p.def_args(d, &inst.args[..n.min(inst.args.len())]);
            p.out
        };
        match inst.def {
            InstanceKind::Item(d) => ("item".into(), with_args(d)),
            InstanceKind::Intrinsic(d) => ("intrinsic".into(), with_args(d)),
            InstanceKind::LlvmIntrinsic(d) => ("llvm_intrinsic".into(), with_args(d)),
            InstanceKind::Virtual(d, i) => (format!("virtual#{i}"), with_args(d)),
            InstanceKind::Shim(k) => {
                let (name, d, ty) = match k {
                    ShimKind::VTable(d) => ("vtable", Some(d), None),
                    ShimKind::Reify(d, _) => ("reify", Some(d), None),
                    ShimKind::FnPtr(d, t) => ("fn_ptr", Some(d), Some(t)),
                    ShimKind::ClosureOnce { call_once, .. } => ("closure_once", Some(call_once), None),
                    ShimKind::DropGlue(d, t) => ("drop_glue", Some(d), t),
                    ShimKind::Clone(d, t) => ("clone", Some(d), Some(t)),
                    ShimKind::FnPtrAddr(d, t) => ("fn_ptr_addr", Some(d), Some(t)),
                    ShimKind::ThreadLocal(d) => ("thread_local", Some(d), None),
                    other => {
                        let name = format!("{other:?}");
                        return (format!("shim:{}", name.split(['(', ' ']).next().unwrap_or("?").to_lowercase()), name);
                    }
                };
                let mut text = d.map(with_args).unwrap_or_default();
                if let Some(t) = ty {
                    text.push_str(&format!("({})", self.ty(t)));
                }
                (format!("shim:{name}"), text)
            }
        }
    }
}

pub fn dump(cx: &Cx<'_>) -> Sink {
    let tcx = cx.tcx;
    tcx.ensure_ok().analysis(());
    let parts = tcx.collect_and_partition_mono_items(());
    // Items that are local copies appear in every CGU that uses them; the set is what matters.
    let mut items: Items = BTreeMap::new();
    for cgu in parts.codegen_units {
        for (item, data) in cgu.items() {
            let (tag, kind, text) = match item {
                MonoItem::Fn(inst) => {
                    let (k, t) = cx.instance_str(*inst);
                    ("fn", k, t)
                }
                MonoItem::Static(d) => ("static", "item".to_string(), def_path(tcx, *d)),
                MonoItem::GlobalAsm(_) => ("asm", "item".to_string(), "global_asm".to_string()),
            };
            if !cx.keep(text.trim_start_matches(|c: char| !c.is_alphanumeric())) {
                continue;
            }
            let linkage = format!("{:?}", data.linkage).to_lowercase();
            let fields = vec![("kind", kind.clone()), ("linkage", linkage), ("local_copy", data.inlined.to_string())];
            items.entry((tag, text, kind)).or_insert(fields);
        }
    }
    let mut s = Sink::default();
    for ((tag, text, _), f) in items {
        let f: Vec<(&str, &str)> = f.iter().map(|(a, b)| (*a, b.as_str())).collect();
        s.rec(tag, &text, &f);
    }
    s
}
