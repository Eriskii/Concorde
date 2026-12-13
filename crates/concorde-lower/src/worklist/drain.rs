//! Lowering what is queued (`Drain`), with the trap stubs of what fails.

use super::{Opts, Span, Stats, Stub, class_of, describe, is_user};
use crate::R;
use crate::cx::Cx;
use crate::fx::Fx;
use crate::inst::Key;
use concorde_codegen::builder::FuncBuilder;
use concorde_codegen::cpu::StencilCheck;
use concorde_codegen::ir::{FuncId, ModuleBuf};
use std::time::Instant;

/// `Prologue; Trap` (plus the empty trailing block every function ends with). With `CONCORDE_STUB_TRACE=1` (a debugging
/// aid, off by default) the stub first writes `concorde stub: <name>` to stderr.
fn stub(cx: &mut Cx, m: &mut ModuleBuf, fid: FuncId, name: &str) {
    static TRACE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let trace = *TRACE.get_or_init(|| std::env::var_os("CONCORDE_STUB_TRACE").is_some_and(|v| v == "1"));
    let msg = format!("concorde stub: {name}\n");
    let off = if trace { Some(cx.rodata(m, msg.as_bytes())) } else { None };
    let imp = if trace { Some(m.import("_write")) } else { None };
    let mut b = FuncBuilder::new(m, fid, 0);
    if let (Some(off), Some(imp)) = (off, imp) {
        use concorde_codegen::opcodes::*;
        let fd = b.konst_new(TY_I64, 2);
        let p = b.slot(TY_PTR);
        b.global_addr(p, true, off);
        let n = b.konst_new(TY_I64, msg.len() as u64);
        b.op(OP_ARG, TY_I64, 0, 0, fd, 0);
        b.op(OP_ARG, TY_PTR, 1, 0, p, 0);
        b.op(OP_ARG, TY_I64, 2, 0, n, 0);
        b.op(OP_CALLEXT, TY_I64, 0, 0, imp.0, 0);
    }
    b.trap();
    b.block();
    b.finish();
}

pub(crate) struct Drain {
    /// The slowest function lowered so far (ms, name), with `CONCORDE_LOWER_TRACE` set.
    pub slow: (f64, String),
    pub qi: usize,
    pub statics_done: usize,
    pub phase_a: bool,
    pub stencils: StencilCheck,
    /// The flat path of a shard of the rounds (`flat`), when `CONCORDE_FLAT` asks for it.
    pub flat: Option<Box<crate::flat::Shard>>,
}

impl Drain {
    /// Lowers queued instances (and the initializers of newly referenced statics) until the queue is empty.
    pub(crate) fn run(&mut self, cx: &mut Cx<'_>, m: &mut ModuleBuf, opts: &Opts, st: &mut Stats) -> R<()> {
        loop {
            while self.qi < cx.queue.len() {
                let key = cx.queue[self.qi].clone();
                self.qi += 1;
                let fid = cx.fids[&key];
                cx.cur_fn = fid.0;
                let saved = (m.n_ops, m.n_blocks, m.bound_words);
                let log_at = |cx: &Cx| cx.refs.as_ref().map_or(0, |r| r.log.len() as u32);
                let log0 = log_at(cx);
                let data0 = m.data.len();
                if let Some(fl) = self.flat.as_mut().filter(|f| f.mode.emits())
                    && let Some(i) = fl.try_build(cx, m, &key, fid.0)
                {
                    let c = class_of(cx, &key);
                    st.ok[c] += 1;
                    let (ops, blocks) = ((i, i), (0, 0));
                    let log = (log0, log_at(cx));
                    st.spans.push(Span { fid: fid.0, ops, blocks, class: c as u8, stubbed: false, log, flat: true });
                    continue;
                }
                let t_fn = Instant::now();
                let psp = crate::prof::span(crate::prof::sp::FN);
                let r =
                    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| Fx::lower_key(cx, m, key.clone(), fid)));
                drop(psp);
                let fn_ms = t_fn.elapsed().as_secs_f64() * 1e3;
                if fn_ms > self.slow.0 && trace_on() {
                    self.slow = (fn_ms, describe(cx, &key));
                }
                let psp = crate::prof::span(crate::prof::sp::STENCIL);
                let err = match r {
                    Ok(Ok(())) => self.stencils.first_missing(&m.ops()[saved.0..]).map(|i| {
                        let op = m.ops()[saved.0 + i];
                        format!("no stencil for op code {} type {} variant {}", op.code, op.ty, op.flags & 7)
                    }),
                    Ok(Err(e)) => Some(e),
                    Err(p) => {
                        let msg = p
                            .downcast_ref::<String>()
                            .cloned()
                            .or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string()));
                        Some(format!("lowerer panicked: {}", msg.unwrap_or_default()))
                    }
                };
                drop(psp);
                let c = class_of(cx, &key);
                let log = (log0, log_at(cx));
                let span = |m: &ModuleBuf, stubbed| Span {
                    fid: fid.0,
                    ops: (saved.0 as u32, m.n_ops as u32),
                    blocks: (saved.1 as u32, m.n_blocks as u32),
                    class: c as u8,
                    stubbed,
                    log,
                    flat: false,
                };
                let Some(e) = err else {
                    if let Some(fl) = self.flat.as_mut().filter(|f| f.mode == crate::flat::Mode::Check) {
                        fl.check(cx, m, &key, saved.0, saved.1, saved.2, data0, (fn_ms * 1e6) as u64);
                    }
                    st.ok[c] += 1;
                    st.spans.push(span(m, false));
                    continue;
                };
                let user = is_user(cx, &key);
                if user && !opts.keep_going {
                    return Err(format!("lowering {}: {e}", describe(cx, &key)));
                }
                (m.n_ops, m.n_blocks, m.bound_words) = saved;
                let name = describe(cx, &key);
                stub(cx, m, fid, &name);
                st.spans.push(span(m, true));
                st.stubbed[c] += 1;
                st.stubs.push(Stub {
                    class: c,
                    reason: e,
                    reachable: self.phase_a,
                    user,
                    name: describe(cx, &key),
                    fid: fid.0,
                });
            }
            if self.statics_done == cx.static_list.len() {
                return Ok(());
            }
            for i in self.statics_done..cx.static_list.len() {
                let def = cx.static_list[i].0;
                cx.func_id(m, Key::item(def, vec![]));
            }
            self.statics_done = cx.static_list.len();
        }
    }
}

/// `CONCORDE_LOWER_TRACE` is set.
pub(crate) fn trace_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("CONCORDE_LOWER_TRACE").is_some())
}
