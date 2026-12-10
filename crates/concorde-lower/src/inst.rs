//! Instances: keys, the worklist driver, roots and the entry point of the lowerer.

use crate::R;
use crate::cx::Cx;
use crate::fx::Fx;
use concorde_check::facts::Facts;
use concorde_check::session::{Provider, Session};
use concorde_codegen::ir::ModuleBuf;
use concorde_layout::{HeaderCx, LayoutCx};
use concorde_resolve::consts::dk;
use concorde_ty::dump::Dump;
use concorde_ty::solve_cpu::tcx::FxMap;
use concorde_ty::solve_cpu::{Tcx, World};
use std::collections::HashMap;

/// An instance to lower: what the function is (`kind`), its def (or type for drop glue) and generic arguments.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct Key {
    pub kind: u8,
    pub def: u32,
    pub args: Vec<u32>,
}

pub mod kind {
    /// A fn or assoc fn body.
    pub const ITEM: u8 = 0;
    /// A closure body (`def` = the closure's stand-in def, `args` = the closure type's arguments).
    pub const CLOSURE: u8 = 1;
    /// Drop glue (`def` = the type).
    pub const DROP: u8 = 2;
    /// A tuple struct / variant constructor used as a function value.
    pub const CTOR: u8 = 3;
    /// `FnOnce::call_once` of a fn pointer / fn item / closure by pointer (shims for vtables).
    pub const ONCE: u8 = 4;
    /// An anonymous const (`[x; size_of::<usize>()]`): `def` = the owner fn, `args` = `[node, owner's args..]`.
    pub const ANON_CONST: u8 = 5;
}

impl Key {
    pub fn item(def: u32, args: Vec<u32>) -> Key {
        Key { kind: kind::ITEM, def, args }
    }
}

pub struct Env<'a> {
    pub facts: &'a Facts,
    pub sworld: &'a World,
    pub dump: &'a Dump<'a>,
    pub tcx: Tcx,
    pub user_krate: u32,
    /// The user's root file as named on the command line.
    pub user_file: String,
}

#[derive(Default)]
pub struct Stats {
    pub stages: Vec<(&'static str, f64)>,
    pub bodies: usize,
    /// Function id -> readable name (for diagnostics).
    pub names: Vec<String>,
}

fn user_fn(cx: &Cx, name: &str) -> Option<u32> {
    (0..cx.w.defs.len() as u32).find(|&d| {
        cx.w.kind(d) == dk::FN && cx.f.krate.get(d as usize) == Some(&cx.user_krate) && cx.name_of(d) == name
    })
}

pub fn lower_program<'a>(
    env: Env<'a>,
    sess: Session<'a>,
    prov: Provider<'a>,
    mut m: ModuleBuf,
) -> R<(ModuleBuf, Stats)> {
    let t_h = std::time::Instant::now();
    let hcx = HeaderCx::with_tcx(env.dump, env.sworld, env.tcx);
    let hcx_ms = t_h.elapsed().as_secs_f64() * 1e3;
    let mut cx = Cx {
        f: env.facts,
        w: env.sworld,
        sess,
        prov,
        lc: LayoutCx::new(hcx),
        tls: FxMap::default(),
        nd: FxMap::default(),
        fids: FxMap::default(),
        queue: vec![],
        strs: HashMap::new(),
        vtables: FxMap::default(),
        statics: FxMap::default(),
        static_list: vec![],
        user_krate: env.user_krate,
        small_reserve: 0,
        user_file: env.user_file,
        panic_handler: None,
        tc: FxMap::default(),
        impl_trait: FxMap::default(),
        locs: HashMap::new(),
        line_starts: FxMap::default(),
        const_vals: HashMap::new(),
        const_active: vec![],
        evald: FxMap::default(),
        sig_consts: FxMap::default(),
        shapes_seen: Default::default(),
        bodies: 0,
        check_ms: 0.0,
    };
    let t0 = std::time::Instant::now();
    let main = user_fn(&cx, "main").ok_or("no `main` function in the user crate")?;
    let ph = (0..cx.w.defs.len() as u32).find(|&d| {
        cx.w.kind(d) == dk::FN && cx.f.krate.get(d as usize) == Some(&cx.user_krate) && cx.has_attr(d, "panic_handler")
    });
    cx.panic_handler = ph;
    let entry = cx.func_id(&mut m, Key::item(main, vec![]));
    m.entry_func = entry.0;
    let mut qi = 0;
    let mut statics_done = 0;
    loop {
        while qi < cx.queue.len() {
            let key = cx.queue[qi].clone();
            qi += 1;
            let fid = cx.fids[&key];
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                Fx::lower_key(&mut cx, &mut m, key.clone(), fid)
            }));
            match r {
                Ok(Ok(())) => {}
                Ok(Err(e)) => return Err(format!("lowering {}: {e}", describe(&cx, &key))),
                Err(p) => {
                    let msg =
                        p.downcast_ref::<String>().cloned().or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string()));
                    return Err(format!("lowering {} panicked: {}", describe(&cx, &key), msg.unwrap_or_default()));
                }
            }
        }
        if statics_done == cx.static_list.len() {
            break;
        }
        for i in statics_done..cx.static_list.len() {
            let def = cx.static_list[i].0;
            cx.func_id(&mut m, Key::item(def, vec![]));
        }
        statics_done = cx.static_list.len();
    }
    if !cx.static_list.is_empty() {
        let user_main = entry;
        let wrapper = m.declare_func();
        Fx::build_entry(&mut cx, &mut m, wrapper, user_main)?;
        m.entry_func = wrapper.0;
    }
    let total = t0.elapsed().as_secs_f64() * 1e3;
    let st = Stats {
        stages: vec![
            ("  of which: prepare (parse, resolve)", cx.sess.prep_ms),
            ("  of which: type check", cx.sess.ms),
            ("  of which: layout tables (ADT table)", hcx_ms),
            ("  of which: lowering proper", total - cx.sess.ms - cx.sess.prep_ms),
        ],
        bodies: cx.bodies,
        names: {
            let mut v = vec![String::new(); m.n_funcs];
            let keys: Vec<(crate::inst::Key, u32)> = cx.fids.iter().map(|(k, f)| (k.clone(), f.0)).collect();
            for (k, f) in keys {
                v[f as usize] = describe(&cx, &k);
            }
            v
        },
    };
    Ok((m, st))
}

fn describe(cx: &Cx, key: &Key) -> String {
    match key.kind {
        kind::DROP => format!("drop glue #{}", key.def),
        kind::CLOSURE => match cx.sess.closures.get(&key.def) {
            Some(&(owner, _)) => format!("closure #{} in {}", key.def, cx.path(owner)),
            None => format!("closure #{}", key.def),
        },
        _ => cx.path(key.def),
    }
}
