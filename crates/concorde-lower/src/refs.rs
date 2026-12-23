//! What `main` reaches, without lowering it a second time. Sharded lowering (`shards.rs`) lowers every function once,
//! by whichever shard claims it, so nothing walks the program from `main` as serial lowering's phase A does. Instead every shard logs, per
//! function it lowers, the references the lowering makes, in the order it makes them: each `Cx::func_id` call (hit or
//! miss), each static whose data it addresses (`Cx::static_data`) and each vtable it uses (`Cx::vtable`; the functions a
//! vtable names are logged once, with the vtable, when the shard makes it). `replay` then walks those logs from the
//! entry over the merged module exactly as phase A's worklist walked the program: functions in first-reference order,
//! the functions of a vtable when the vtable is first used, statics in first-reference order, and once no function is
//! left, the initializers of the statics found since the last time. That gives phase A's set of reached functions (the
//! stubs among them abort `main`) and its static list (the statics initialized before `main`, in that order) for the
//! merged ids, whichever shard lowered what. A reference made by a function whose lowering then failed counts, as it
//! did for phase A (its key was queued before the failure).

use crate::cx::Cx;
use concorde_codegen::ir::FuncId;
use concorde_ty::solve_cpu::tcx::FxMap;

/// One logged reference.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ev {
    /// A function id of the shard (`Cx::func_id`).
    Func(u32),
    /// A static, by def (`Cx::static_data`).
    Static(u32),
    /// A vtable, by its data offset in the shard's module (`Cx::vtable`).
    Vtable(u32),
}

/// A shard's log: every event, the functions of each vtable it made (by data offset, in the order of their relocations:
/// drop glue, then the slots), and while a vtable is being made, its functions so far.
#[derive(Default, Clone)]
pub struct Refs {
    pub log: Vec<Ev>,
    pub vt: FxMap<u32, Vec<u32>>,
    making: Option<Vec<u32>>,
}

impl Refs {
    pub(crate) fn from_parts(log: Vec<Ev>, vt: FxMap<u32, Vec<u32>>) -> Self {
        Self { log, vt, making: None }
    }
}

impl Cx<'_> {
    /// Logs a `func_id` result (into the vtable being made, if any).
    #[inline]
    pub(crate) fn log_func(&mut self, f: FuncId) {
        if let Some(r) = self.refs.as_deref_mut() {
            match r.making.as_mut() {
                Some(v) => v.push(f.0),
                None => r.log.push(Ev::Func(f.0)),
            }
        }
    }

    #[inline]
    pub(crate) fn log_static(&mut self, def: u32) {
        match self.refs.as_deref_mut() {
            Some(r) => r.log.push(Ev::Static(def)),
            None => self.static_refs.push((self.cur_fn, def)),
        }
    }

    /// The use of the vtable at `off` (already made).
    #[inline]
    pub(crate) fn log_vtable(&mut self, off: u32) {
        if let Some(r) = self.refs.as_deref_mut() {
            r.log.push(Ev::Vtable(off));
        }
    }

    /// A vtable is being made: the `func_id` calls until `vtable_made` are its functions.
    #[inline]
    pub(crate) fn vtable_making(&mut self) {
        if let Some(r) = self.refs.as_deref_mut() {
            r.making = Some(vec![]);
        }
    }

    /// The vtable being made is at `off`; logs its use.
    #[inline]
    pub(crate) fn vtable_made(&mut self, off: u32) {
        if let Some(r) = self.refs.as_deref_mut() {
            let fs = r.making.take().unwrap_or_default();
            r.vt.insert(off, fs);
            r.log.push(Ev::Vtable(off));
        }
    }
}

/// One shard's logs as the replay reads them.
pub struct ShardLog<'a> {
    pub refs: &'a Refs,
    /// The shard's function id -> merged id.
    pub func: &'a dyn Fn(u32) -> u32,
}

/// Phase A's walk over the logs (see the module comment). `start`: the functions phase A's worklist started with
/// (merged ids, in order); `base_statics`: statics already referenced in the base module (`build_start`, rooted
/// `#[used]`/`#[link_section]` statics); `lowered[f]`: which shard lowered merged function `f` and its range in that
/// shard's log; `init(def)`: the merged id of static `def`'s initializer. Returns whether each merged function is
/// reached and the reached statics in order.
pub fn replay(
    n_funcs: usize,
    start: &[u32],
    base_statics: &[u32],
    lowered: &[Option<(u32, u32, u32)>],
    logs: &[ShardLog<'_>],
    init: impl Fn(u32) -> Option<u32>,
) -> (Vec<bool>, Vec<u32>) {
    let mut seen = vec![false; n_funcs];
    let mut queue: Vec<u32> = vec![];
    let mut statics: Vec<u32> = vec![];
    let mut seen_static: FxMap<u32, ()> = FxMap::default();
    let mut seen_vt: Vec<FxMap<u32, ()>> = logs.iter().map(|_| FxMap::default()).collect();
    let reach = |f: u32, seen: &mut Vec<bool>, queue: &mut Vec<u32>| {
        if let Some(s) = seen.get_mut(f as usize).filter(|s| !**s) {
            *s = true;
            queue.push(f);
        }
    };
    for &f in start {
        reach(f, &mut seen, &mut queue);
    }
    for &def in base_statics {
        if seen_static.insert(def, ()).is_none() {
            statics.push(def);
        }
    }
    let (mut qi, mut statics_done) = (0, 0);
    loop {
        while qi < queue.len() {
            let f = queue[qi];
            qi += 1;
            let Some((s, lo, hi)) = lowered.get(f as usize).copied().flatten() else { continue };
            let sl = &logs[s as usize];
            for &ev in &sl.refs.log[lo as usize..hi as usize] {
                match ev {
                    Ev::Func(lf) => reach((sl.func)(lf), &mut seen, &mut queue),
                    Ev::Static(def) => {
                        if seen_static.insert(def, ()).is_none() {
                            statics.push(def);
                        }
                    }
                    Ev::Vtable(off) => {
                        if seen_vt[s as usize].insert(off, ()).is_none() {
                            for &lf in sl.refs.vt.get(&off).map_or(&[][..], |v| v.as_slice()) {
                                reach((sl.func)(lf), &mut seen, &mut queue);
                            }
                        }
                    }
                }
            }
        }
        if statics_done == statics.len() {
            break;
        }
        for &def in &statics[statics_done..] {
            if let Some(f) = init(def) {
                reach(f, &mut seen, &mut queue);
            }
        }
        statics_done = statics.len();
    }
    // A static's initializer reads the statics it names (`static B: usize = A;`): those go first.
    let statics = init_order(&statics, |def| {
        let Some((s, lo, hi)) = init(def).and_then(|f| lowered.get(f as usize).copied().flatten()) else {
            return vec![];
        };
        let log = &logs[s as usize].refs.log[lo as usize..hi as usize];
        log.iter().filter_map(|ev| if let Ev::Static(d) = *ev { Some(d) } else { None }).collect()
    });
    (seen, statics)
}

/// The statics in the order their initializers run before `main`: each after the statics its initializer names
/// (`deps`, in the order named), otherwise in the order of `statics` (first reference). rustc evaluates them at compile
/// time, so a static reading another sees its value; here the initializers run in this order. Cycles (statics that
/// take each other's addresses) keep the first-reference order.
pub fn init_order(statics: &[u32], deps: impl Fn(u32) -> Vec<u32>) -> Vec<u32> {
    let known: FxMap<u32, ()> = statics.iter().map(|&d| (d, ())).collect();
    let mut done: FxMap<u32, ()> = FxMap::default();
    let mut out = Vec::with_capacity(statics.len());
    for &root in statics {
        if done.insert(root, ()).is_some() {
            continue;
        }
        // Post-order, iteratively: (static, its dependencies, the next one to visit).
        let mut stack: Vec<(u32, Vec<u32>, usize)> = vec![(root, deps(root), 0)];
        while let Some(top) = stack.last_mut() {
            if let Some(&d) = top.1.get(top.2) {
                top.2 += 1;
                if known.contains_key(&d) && done.insert(d, ()).is_none() {
                    let dd = deps(d);
                    stack.push((d, dd, 0));
                }
            } else {
                out.push(top.0);
                stack.pop();
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::{Ev, Refs, ShardLog, replay};

    #[test]
    fn replay_seeds_base_statics_and_orders_transitive_initializer_deps() {
        // Function 0 = main (does not touch base static 10 directly);
        // Function 1 = initializer of base static 10 (reads static 20 and calls fn 3);
        // Function 2 = initializer of static 20; Function 3 = helper called by static 10's init.
        let mut refs = Refs::default();
        refs.log.extend([Ev::Static(20), Ev::Func(3)]);
        let id = |f: u32| f;
        let logs = [ShardLog { refs: &refs, func: &id }];
        let lowered = [
            Some((0, 0, 0)), // main
            Some((0, 0, 2)), // init(10) -> Static(20), Func(3)
            Some((0, 0, 0)), // init(20)
            Some((0, 0, 0)), // helper
        ];
        let init = |d: u32| match d {
            10 => Some(1),
            20 => Some(2),
            _ => None,
        };
        let (reached, statics) = replay(4, &[0], &[10], &lowered, &logs, init);
        assert_eq!(reached, vec![true, true, true, true]);
        // Static 20 must initialize before base static 10 because 10's initializer reads 20.
        assert_eq!(statics, vec![20, 10]);
    }
}
